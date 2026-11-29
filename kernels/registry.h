#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

// =============================================================================
// kernels/registry.h: the table of kernels a compute engine can run
// =============================================================================
//
//  ┌──────────────────────────────────────────────────────────────────────┐
//  │ host program        examples/*.cpp, examples/*.tks                   │
//  └──────────────────────────────────┬───────────────────────────────────┘
//                                     │ simMalloc, simMemcpyAsync, simLaunchKernel ...
//  ┌──────────────────────────────────▼───────────────────────────────────┐
//  │ runtime/            streams, events, memory allocator                │
//  └──────┬──────────────────────────────────────────────────────▲────────┘
//         │ (1) write a command packet into the stream's ring    │ (6) interrupt:
//         │ (2) write the doorbell register                      │     "fence moved"
//  ┌──────▼──────────────────────────────────────────────────────┴────────┐
//  │ hw/   host memory:  [ring q0][ring q1] ... [arg blocks][pinned heap] │
//  │       registers:    doorbell  rptr  fence  semaphore  status  irq    │
//  └──────┬──────────────────────────────────────────────────────▲────────┘
//         │ (3) read the packet                                  │ (5) fence = seq,
//         │                                                      │     raise irq
//  ┌──────▼──────────────────────────────────────────────────────┴────────┐
//  │ sim/  Device                                          device memory  │
//  │   command processor ──(4) Launch──────► compute engine ─► kernels/ ▼ │
//  │   (or does Signal/  ──(4) Copy, Fill──► DMA engines                  │
//  │    Wait/Nop itself)                                                  │
//  └───────────────────────────────────────────┬────────▲─────────────────┘
//   (4a) at dispatch: find the kernel by       │        │ (4b) at completion: the
//        id, price it with cost(), call        │        │      held writes land in
//        run() (inputs are read now)           │        │      device memory, then (5)
//  ┌───────────────────────────────────────────▼────────┴─────────────────┐
//  │ kernels/  registry.h = every box but ref::  ◄── you are here         │
//  │                                                                      │
//  │  KernelRegistry      at(id)    KernelDesc                            │
//  │  ┌──────────────────────┐     ┌──────────────────────────────┐       │
//  │  │ 0 fill     3 relu    ├────►│ name, arg_names              │       │
//  │  │ 1 add      4 matmul  │     │ cost(args) -> flops, bytes   │       │
//  │  │ 2 bias_add 5 softmax │     │ default_grid(words)          │       │
//  │  └──────────────────────┘     │ run(memory, args)            │       │
//  │                               └──────┬───────────────┬───────┘       │
//  │  KernelArgs: one launch's            │ does the math │ reads and     │
//  │  argument words + grid_blocks        │ with          │ writes floats │
//  │                               ┌──────▼──────┐ ┌──────▼───────┐       │
//  │                               │ ref::       │ │ KernelMemory │       │
//  │                               │ plain CPU   │ │ readFloats   │       │
//  │                               │ math        │ │ writeFloats  │       │
//  │                               └─────────────┘ └──────────────┘       │
//  │  KernelMemory: sim/ backs it with device memory, the tests with      │
//  │  plain arrays. The tests also check each run() against ref::.        │
//  └──────────────────────────────────────────────────────────────────────┘
//   sim/machine.h: the Machine owns the host and every Device and moves the clock.
//   trace/ ◄── sim/ records each launch's begin and end; kernels/ writes no trace.
//   gui/ ── reads, never writes.
//
// What each layer does:
//   host program  Says what to compute: allocate, copy, launch, wait.
//   runtime/      The C API (sim_runtime.h) and its bookkeeping: streams, events,
//                 allocations. Copies, fills, launches and event records/waits
//                 become command packets, sent to the device only through hw/.
//   hw/           The contract between host and device: rings in host memory and
//                 memory-mapped registers. Pure data, no behavior.
//   sim/          The hardware itself, advanced one clock cycle at a time.
//   kernels/      The math a compute engine runs (relu, matmul ...): each kernel's
//                 name, arguments, cost and the code that computes its result.
//   trace/, gui/  Observers. They never change simulation state.
//
// This file: the kernel table and the small types around it. A Launch packet names a
// kernel by its id (its position in the table); KernelRegistry::at(id) returns its
// KernelDesc. At dispatch the compute engine (sim/device.cpp) calls cost() to learn
// how many cycles the launch takes and run() to compute the real result through a
// KernelMemory. Before that, the runtime (simLaunchKernel) checks the argument count
// against arg_names, and the script parser (script/) uses find(), arg_names and
// default_grid to check a launch line and fill in a missing grid. The math lives in
// reference.h; matmul uses Accelerate's cblas_sgemm instead when it is built in.
//
// Intuition: a recipe book. Each page (KernelDesc) has a dish name, a list of
// ingredients (arg_names), a price tag (cost) and the steps (run). The cook (compute
// engine) opens the book at page `id`, gathers every ingredient first, cooks at once
// on your real CPU, and keeps the dish under a cover (the job's held writes). The
// price tag, not the real cooking time, sets how many simulated cycles the cook looks
// busy. When they are up, the dish is served: the writes land in device memory.
//
// Reading order: KernelDesc -> KernelArgs -> KernelMemory -> KernelRegistry -> Cost
// and packFloat -> reference.h.
// =============================================================================

namespace tickrt {

// Work a kernel launch performs, fed into the roofline timing model. flops counts arithmetic
// operations, bytes counts bytes moved to and from device memory. kernelCycles() in sim/timing.h
// turns both into cycles, keeps the larger (the kernel is limited by math or by memory, whichever
// is slower) and adds a fixed launch overhead.
struct Cost {
  double flops = 0;
  double bytes = 0;
};

// Kernel arguments are 64-bit words; a float argument occupies the low 32 bits of its word.
uint64_t packFloat(float f);
float unpackFloat(uint64_t w);

// The arguments of one launch. words is the launch's argument block, which the command processor
// copies out of host memory: argument i is words[i], in the order of KernelDesc::arg_names, and
// holds an address, a count or a packed float. grid_blocks is the launch's grid size; the builtin
// kernels ignore it, the timing model uses it.
struct KernelArgs {
  std::span<const uint64_t> words;
  uint32_t grid_blocks = 1;

  // u(i) reads argument i as an integer, f(i) as a packed float. Both throw
  // DeviceFault{IllegalKernel} when i is past the end of words.
  uint64_t u(size_t i) const;
  float f(size_t i) const;
};

// The view of device memory a kernel runs against. Addresses are byte addresses (in the simulator,
// tagged device addresses). It is an interface, so the same kernel code runs in two places:
//   - sim/device.cpp backs it with the device's memory. Reads see memory as it is at dispatch;
//     writes are held in the job and applied when the job completes.
//   - tests/support/vector_kernel_memory.h backs it with plain arrays; writes apply at once.
class KernelMemory {
 public:
  virtual ~KernelMemory() = default;
  // Throws DeviceFault on a bad access. Implementations check the range before allocating, so a
  // huge count faults instead of exhausting host memory.
  virtual std::vector<float> readFloats(uint64_t addr, size_t count) = 0;
  virtual void writeFloats(uint64_t addr, std::span<const float> values) = 0;
};

// Everything the simulator knows about one kernel. cost and default_grid only look at the
// argument words; run does the real math through KernelMemory.
struct KernelDesc {
  std::string name;
  std::vector<std::string> arg_names;
  std::function<Cost(const KernelArgs&)> cost;
  // Grid used when a launch gives none; always at least 1.
  std::function<uint32_t(std::span<const uint64_t>)> default_grid;
  // Contract: reads every input before writing any output, so outputs may alias inputs.
  std::function<void(KernelMemory&, const KernelArgs&)> run;
};

// Immutable kernel table; a kernel's id is its registration index.
class KernelRegistry {
 public:
  // fill, add, bias_add, relu, matmul, softmax (ids 0..5).
  static const KernelRegistry& builtin();

  std::optional<uint32_t> find(std::string_view name) const;
  // Throws std::out_of_range for an unknown id.
  const KernelDesc& at(uint32_t id) const;
  size_t size() const;

 private:
  explicit KernelRegistry(std::vector<KernelDesc> kernels);

  std::vector<KernelDesc> kernels_;
};

}  // namespace tickrt
