#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "hw/layout.h"
#include "runtime/runtime.h"
#include "sim/config.h"
#include "sim/device.h"
#include "sim/host_driver.h"
#include "sim/paged_memory.h"
#include "trace/trace.h"

// =============================================================================
// sim/machine.h: the whole simulated computer and its clock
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
//  │ sim/  Machine  ◄── you are here                                      │
//  │       one virtual clock; each step() = host phase, devices, cycle++  │
//  │                                                                      │
//  │  ┌─ host phase ───────────────────┐   ┌─ devices, in index order ─┐  │
//  │  │ a. runtime.serviceInterrupts() │   │ Device 0: command proc.,  │  │
//  │  │ b. driver->hostTick()          ├──►│ compute and DMA engines,  │  │
//  │  │    (when a HostDriver is set)  │   │ paged device memory       │  │
//  │  └────────────────────────────────┘   │ Device 1 ...              │  │
//  │                                       └───────────────────────────┘  │
//  │  Direct mode (examples/) sets no driver: runDirect() makes the call, │
//  │  then steps the Machine until the call's wait is met.                │
//  │  nextEventCycle(): the next cycle where anything happens, so idle    │
//  │                    cycles are skipped (same result as ticking)       │
//  │  MachineCore: config, layout, cycle, host memory, devices, runtime.  │
//  │               saveCore() copies it: that copy is a snapshot.         │
//  │  stateHash(): one number for the whole state (util/hash.h)           │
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
// This file: the Machine owns everything: host memory, the runtime, the host driver, every
// Device and the trace. It moves the one clock all of them share.
//
// Intuition: a conductor with a metronome. On every beat (cycle) the host plays first: it
// answers interrupts, then the host program takes its turn. Then every GPU plays, in a fixed
// order. Because the order never changes and nothing is random, the same program always gives
// the same result. When nobody has anything to do for a while, the conductor skips straight to
// the next beat where somebody does; skipping gives exactly the same state as beating every
// cycle. Everything that can be copied (MachineCore) is copied for a snapshot, and cheaply,
// because memory pages are shared until written.
//
// Reading order: Machine -> step() -> nextEventCycle() and advanceToNextEvent() -> runUntil()
// -> MachineCore and saveCore() / restoreCore() -> stateHash().
// =============================================================================

namespace tickrt {

// Every piece of copyable machine state except the host driver and the trace. Copying it copies
// only page tables (memory is copy-on-write), so snapshots are cheap.
struct MachineCore {
  MachineConfig config;
  HostLayout layout;
  uint64_t cycle = 0;
  PagedMemory host_mem;
  std::vector<Device> devices;
  Runtime runtime;
};

// The host plus config.num_devices GPUs on one virtual clock. Each cycle runs the host phase
// (interrupt service, then the host driver) and then every device in index order.
class Machine {
 public:
  // Throws std::invalid_argument when the configuration has no valid host layout.
  explicit Machine(MachineConfig cfg = {});

  uint64_t cycle() const { return core_.cycle; }

  // Executes the current cycle: host phase (runtime.serviceInterrupts, then driver->hostTick),
  // then each device tick, then cycle++.
  void step();
  // The earliest cycle >= cycle() at which step() does something: the minimum of the driver's
  // next event, cycle() while any device has irq raised, and every device's next event.
  // kNever when nothing is pending.
  uint64_t nextEventCycle() const;
  // false when nothing is pending; otherwise jumps to the next event cycle and executes it.
  bool advanceToNextEvent();
  // Executes every cycle below target, skipping idle cycles; ends with cycle() == target.
  // Does nothing when target <= cycle().
  void runUntil(uint64_t target);
  // Advances event by event until done(*this) holds (true) or no event remains (false).
  bool runUntilCondition(const std::function<bool(const Machine&)>& done);

  HostContext hostContext();

  Runtime& runtime() { return core_.runtime; }
  const Runtime& runtime() const { return core_.runtime; }
  std::vector<Device>& devices() { return core_.devices; }
  const std::vector<Device>& devices() const { return core_.devices; }
  PagedMemory& hostMemory() { return core_.host_mem; }
  const PagedMemory& hostMemory() const { return core_.host_mem; }
  const HostLayout& layout() const { return core_.layout; }
  const MachineConfig& config() const { return core_.config; }
  TraceLog& trace() { return trace_; }
  const TraceLog& trace() const { return trace_; }

  void setDriver(std::unique_ptr<HostDriver> d) { driver_ = std::move(d); }
  HostDriver* driver() { return driver_.get(); }
  const HostDriver* driver() const { return driver_.get(); }

  // The driver and the trace are not part of the core: snapshots clone the driver and record the
  // trace length separately.
  MachineCore saveCore() const { return core_; }
  void restoreCore(const MachineCore& core) { core_ = core; }

  // FNV-1a over the core (config, layout, cycle, memory contents, registers and engines, runtime)
  // and the driver. Excludes the trace, which has its own TraceLog::hash().
  uint64_t stateHash() const;

 private:
  TickContext tickContext();

  MachineCore core_;
  TraceLog trace_;
  std::unique_ptr<HostDriver> driver_;
};

}  // namespace tickrt
