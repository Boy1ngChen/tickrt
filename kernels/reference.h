#pragma once

#include <cstddef>
#include <span>
#include <vector>

// =============================================================================
// kernels/reference.h: plain CPU math for every builtin kernel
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
//  │ kernels/  reference.h = the ref:: box  ◄── you are here              │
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
// This file: one plain function per builtin kernel (fill, add, bias_add, relu, matmul,
// softmax). Each takes ordinary float arrays and returns a new array with the answer;
// it knows nothing about addresses, devices or cycles. Two kinds of callers:
//   - KernelDesc::run in registry.cpp reads the inputs through KernelMemory, calls the
//     ref:: function and writes the result back. (matmul calls Accelerate's
//     cblas_sgemm instead when it is built in.)
//   - tests/test_kernels.cpp checks each kernel's run() against these functions.
//
// Intuition: the answer key. The functions are written as simply as possible, with
// plain loops, so that they are easy to trust. Anything faster (like Accelerate's
// matmul) must give the same answers within a small tolerance.
//
// Reading order: relu and add (the simplest) -> biasAdd -> matmul -> softmax.
// =============================================================================

// Plain CPU reference implementations of the builtin kernels. Matrices are row-major: element
// (r, c) of a rows x cols matrix sits at index r * cols + c.
namespace tickrt::ref {

std::vector<float> fill(size_t n, float value);
// a and b have the same size (if not, the result is as long as the shorter one).
std::vector<float> add(std::span<const float> a, std::span<const float> b);
// x is rows x cols, bias has cols elements and is added to every row.
std::vector<float> biasAdd(std::span<const float> x, std::span<const float> bias, size_t rows, size_t cols);
// max(x, 0) for every element.
std::vector<float> relu(std::span<const float> x);
// a is M x K, b is K x N, the result is M x N.
std::vector<float> matmul(std::span<const float> a, std::span<const float> b, size_t M, size_t N, size_t K);
// Row-wise softmax of a rows x cols matrix: each row becomes numbers in [0, 1] that sum to 1
// (up to float rounding).
// Subtracts each row's max first for stability, so exp() never overflows.
std::vector<float> softmax(std::span<const float> x, size_t rows, size_t cols);

}  // namespace tickrt::ref
