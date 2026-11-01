#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "hw/layout.h"
#include "kernels/registry.h"
#include "sim/config.h"
#include "sim/device.h"
#include "sim/paged_memory.h"
#include "trace/trace.h"
#include "util/hash.h"

// =============================================================================
// sim/host_driver.h: the plug for the host program
// =============================================================================
//
//  ┌──────────────────────────────────────────────────────────────────────┐
//  │ host program        examples/*.cpp, script/*.tks                     │
//  └──────────────────────────────────┬───────────────────────────────────┘
//                                     │ simMalloc, simMemcpyAsync, simLaunchKernel ...
//  ┌──────────────────────────────────▼───────────────────────────────────┐
//  │ runtime/            CUDA-like C API (sim_runtime.h) + Runtime:       │
//  │                     streams, events, allocator, atomic submit        │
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
//  │ sim/  Machine: one virtual clock; each step() = host phase, devices  │
//  │                                                                      │
//  │  ┌─ host phase ──────────────────────────┐   ┌─ devices ───────────┐ │
//  │  │ a. runtime.serviceInterrupts()        │   │ Device 0, 1 ...     │ │
//  │  │ b. driver->hostTick(ctx, runtime)     ├──►│ (sim/device.h)      │ │
//  │  │    HostDriver  ◄── you are here       │   └─────────────────────┘ │
//  │  │    HostContext = what it may touch    │                           │
//  │  └───────────────────────────────────────┘                           │
//  │  A script (GUI mode, planned) plugs in here: its driver implements   │
//  │  HostDriver and the Machine calls it once per cycle, like hardware.  │
//  │  Direct mode (examples/) uses no HostDriver: runDirect() makes each  │
//  │  call and then steps the Machine from outside.                       │
//  │  (4) in each Device the command processor hands Launch to the        │
//  │      compute engine, Copy/Fill to a DMA engine, and does             │
//  │      Signal/Wait/Nop itself                                          │
//  └──────────────────────────────────────────────────────────────────────┘
//   kernels/ ── beside the compute engine: the math it runs (relu, matmul ...).
//   trace/ ◄── every box records what it does.
//   gui/   ── shows state and trace; its only writes are run, step and rewind (panels planned).
//
// What each layer does:
//   host program  Says what to compute: allocate, copy, launch, wait. examples/*.cpp
//                 call the C API directly; script/ parses .tks scripts (running them
//                 is planned).
//   runtime/      The CUDA-like C API and the Runtime behind it. Turns each call that
//                 needs the device into command packets (a batch lands in the ring
//                 all at once or not at all) and keeps the bookkeeping (streams,
//                 events, allocations). It reaches the device only through hw/.
//   hw/           The contract between host and device: rings in host memory and
//                 memory-mapped registers. Pure data, no simulation behavior.
//   sim/          The hardware itself, advanced one clock cycle at a time.
//   kernels/      The math a compute engine runs (relu, matmul ...).
//   trace/        A log every layer appends to. Nothing reads it to decide what to do.
//   gui/          Draws the state and the trace; it never changes them directly.
//
// This file: the interface a host program implements so the Machine can run it one cycle at a
// time, which is what makes snapshots and rewind possible: the script driver (planned), later a
// mini framework or a trace replayer. A plain C++ program in direct mode does not use it.
//
// Intuition: the host program is treated like one more piece of hardware on the clock. Each
// cycle the Machine taps it on the shoulder (hostTick); it may make runtime calls, or say it is
// still busy (a call costs host cycles) or blocked (waiting for the device). Because its whole
// state can be copied (clone), a snapshot can capture "where the program was", just like it
// captures registers and memory.
//
// Reading order: HostDriver -> HostContext -> HostStatus.
// =============================================================================

namespace tickrt {

class Runtime;

// Everything the host side (runtime and host driver) may touch during the host phase of a cycle.
struct HostContext {
  uint64_t cycle;
  PagedMemory& host_mem;
  const HostLayout& layout;
  std::vector<Device>& devices;
  TraceLog& trace;
  const KernelRegistry& kernels;
  const MachineConfig& config;
};

// Ready: can make its next call now. Busy: paying the host cycles of a call it made. Blocked:
// waiting for the device (a synchronize, or ring space). Finished and Failed: done for good.
enum class HostStatus : uint8_t { Ready, Busy, Blocked, Finished, Failed };

// The host program: something that issues runtime calls over simulated time (the script driver,
// later a framework or a trace replayer). Its state must be copyable through clone() so that
// snapshots can capture it.
class HostDriver {
 public:
  virtual ~HostDriver() = default;
  // Called once per cycle in the host phase, after the runtime has serviced interrupts.
  virtual void hostTick(HostContext& ctx, Runtime& rt) = 0;
  virtual HostStatus status() const = 0;
  // The earliest cycle at which hostTick does something, or kNever.
  virtual uint64_t nextEventCycle(const HostContext& ctx, const Runtime& rt) const = 0;
  virtual std::unique_ptr<HostDriver> clone() const = 0;
  virtual void hashInto(Fnv1a& h) const = 0;
};

}  // namespace tickrt
