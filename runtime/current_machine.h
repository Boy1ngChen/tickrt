#pragma once

#include <functional>
#include <string_view>

#include "runtime/host_op.h"
#include "runtime/sim_runtime.h"
#include "sim/host_driver.h"

// =============================================================================
// runtime/current_machine.h: the Machine the C API runs on, and runDirect
// =============================================================================
//
//  ┌──────────────────────────────────────────────────────────────────────┐
//  │ host program        examples/*.cpp, examples/*.tks                   │
//  └──────────────────────────────────┬───────────────────────────────────┘
//                                     │ simMalloc, simMemcpyAsync, simLaunchKernel ...
//  ┌──────────────────────────────────▼───────────────────────────────────┐
//  │ runtime/                                                             │
//  │  ┌─────────────────────────────────────────────────────────────────┐ │
//  │  │ C API (sim_runtime.h): CUDA-like simMalloc, simLaunchKernel ... │ │
//  │  │ runDirect (current_machine.h): in direct mode, runs each call   │ │ ◄── you are here
//  │  │ to the end on the current Machine: issue, pay the cost, wait    │ │
//  │  └───────┬──────────────────────────────────▲──────────────────────┘ │
//  │          │ call a Runtime method            │ HostOp, the receipt:   │
//  │          │                                  │ error, cost_cycles,    │
//  │          │                                  │ wait, retry            │
//  │  ┌───────▼──────────────────────────────────┴──────────────────────┐ │
//  │  │ Runtime (runtime.h): the bookkeeping behind every call          │ │
//  │  │ memory     RangeAllocator: device memory, pinned host heap      │ │
//  │  │ streams    default stream = queue 0; created streams take       │ │
//  │  │            queues 1, 2, 3, 0, 1 ... (round-robin)               │ │
//  │  │ events     each one owns a semaphore slot: record = Signal      │ │
//  │  │            packet, streamWaitEvent = Wait packet                │ │
//  │  │ legacy     the default stream and the other streams wait for    │ │
//  │  │ default    each other: implicit Wait packets                    │ │
//  │  │ submit()   packets + kernel args into the ring, then one        │ │
//  │  │            doorbell; ring full: write nothing, retry later      │ │
//  │  │ serviceInterrupts()  clear irq; a device fault becomes sticky   │ │
//  │  └───────┬───────────────────────────────────────────────▲─────────┘ │
//  └──────────┼───────────────────────────────────────────────┼───────────┘
//             │ (1) write packets into the stream's ring      │ (6) interrupt:
//             │ (2) write the doorbell register               │     "fence moved"
//  ┌──────────▼───────────────────────────────────────────────┴───────────┐
//  │ hw/   host memory:  [ring q0][ring q1] ... [arg blocks][pinned heap] │
//  │       registers:    doorbell  rptr  fence  semaphore  status  irq    │
//  └──────┬──────────────────────────────────────────────────────▲────────┘
//         │ (3) read the packet                                  │ (5) fence = seq,
//         │                                                      │     raise irq
//  ┌──────▼──────────────────────────────────────────────────────┴────────┐
//  │ sim/  Device: command processor, compute engine, DMA engines         │
//  │       (4) Launch -> compute engine (kernels/); Copy, Fill -> DMA     │
//  │           engines; Signal, Wait, Nop: the command processor itself   │
//  └──────────────────────────────────────────────────────────────────────┘
//   sim/machine.h: the Machine owns the host and every Device and moves the clock.
//   trace/ ◄── every box records what it does.     gui/ ── reads, never writes.
//
// What each layer does:
//   host program  Says what to compute: allocate, copy, launch, wait.
//   runtime/      The C API (sim_runtime.h) and its bookkeeping: streams, events,
//                 allocations. Copies, fills, launches and event records/waits
//                 become command packets, sent to the device only through hw/.
//   hw/           The contract between host and device: rings in host memory and
//                 memory-mapped registers. Pure data, no behavior.
//   sim/          The hardware itself, advanced one clock cycle at a time.
//   kernels/      The math a compute engine runs (relu, matmul ...).
//   trace/, gui/  Observers. They never change simulation state.
//
// This file: the glue between the C API and a Machine. Like CUDA, the C API
// takes no machine argument, so there is one current Machine: currentMachine()
// returns it (a default Machine created on first use), and ScopedCurrentMachine
// swaps in another one for a scope; tests use it to get a fresh machine with
// their own config. runDirect is direct mode: it turns one HostOp receipt into
// elapsed simulated time.
//
// Intuition: runDirect is a patient customer. It places the order. If the
// receipt says retry, it lets the machine run until there is room and orders
// again. Then it lets cost_cycles pass, lets the machine run until the receipt's
// wait is met, and reports the error. If the machine runs out of events first,
// nothing can ever change, so it gives up with simErrorHang instead of spinning
// forever.
//
// Reading order: runDirect() -> currentMachine() -> ScopedCurrentMachine.
// =============================================================================

namespace tickrt {

class Machine;

// The machine the C API runs against. Lazily creates a default global Machine when none is set.
Machine& currentMachine();

// Makes m the current machine for the lifetime of this object; restores the previous one after.
class ScopedCurrentMachine {
 public:
  explicit ScopedCurrentMachine(Machine& m);
  ~ScopedCurrentMachine();
  ScopedCurrentMachine(const ScopedCurrentMachine&) = delete;
  ScopedCurrentMachine& operator=(const ScopedCurrentMachine&) = delete;

 private:
  Machine* previous_;
};

// Runs one public call to completion in direct mode (the host is the calling C++ code):
//   call op; while it returns retry, run until its wait is met and call it again; then record the
//   HostApi event (after op's own events, at the call cycle), run until cycle + cost, and run
//   until the wait is met (simErrorHang when no event is left). Returns op.error when it failed,
//   otherwise errorAfterWait.
simError_t runDirect(Machine& m, std::string_view api_name, const std::function<HostOp(HostContext&)>& op);

}  // namespace tickrt
