#pragma once

#include <cstdint>
#include <vector>

#include "runtime/sim_runtime.h"
#include "sim/host_driver.h"

// =============================================================================
// runtime/host_op.h: HostOp, the receipt every Runtime call returns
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
//  │  │ runDirect (current_machine.h): in direct mode, runs each call   │ │
//  │  │ to the end on the current Machine: issue, pay the cost, wait    │ │
//  │  └───────┬──────────────────────────────────▲──────────────────────┘ │
//  │          │ call a Runtime method            │ HostOp, the receipt:   │ ◄── you are here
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
// This file: Runtime methods never block and never run the clock. Every method
// that can take time returns a HostOp (pure queries such as eventQuery return
// only an error): how the call went (error), how long the host spent on it
// (cost_cycles), what must happen on the device before the call counts as
// finished (wait), and whether nothing happened and the call must be issued
// again (retry). Whoever drives the host reads the receipt and lets the Machine
// run: runDirect (current_machine.h) in direct mode, a HostDriver
// (sim/host_driver.h, such as the planned script driver) in GUI mode.
//
// Intuition: ordering at a counter. The clerk (Runtime) takes the order at once
// and hands back a receipt: "that took 500 cycles; your order is ready when the
// fence of queue 1 reaches 7". When the kitchen has no room (the ring is full)
// the receipt says "nothing was ordered, come back when 3 slots are free"
// (retry). A WaitCondition is the "ready when" line: a list of fences,
// semaphores or free ring slots to wait for. An empty one means "ready now".
//
// Reading order: HostOp -> WaitCondition and its three kinds (Fence, Sem,
// RingSpace) -> waitSatisfied().
// =============================================================================

namespace tickrt {

class Machine;
class Runtime;

// What a host driver has to wait for after a runtime call (or before re-issuing it).
struct WaitCondition {
  struct Fence {
    int device;
    uint32_t queue;
    uint64_t seq;  // met when fence[queue] >= seq
  };
  struct Sem {
    int device;
    uint32_t index;
    uint64_t value;  // met when semaphore[index] >= value
  };
  struct RingSpace {
    int device;
    uint32_t queue;
    uint32_t slots;  // met when ring_capacity - (wptr - rptr) >= slots
  };

  std::vector<Fence> fences;
  std::vector<Sem> sems;
  std::vector<RingSpace> ring_space;

  bool empty() const { return fences.empty() && sems.empty() && ring_space.empty(); }
  // Every condition is met, or any involved device is Halted (it will never make progress).
  // Conditions on unknown devices or registers count as met.
  bool satisfied(const HostContext& ctx, const Runtime& rt) const;
};

// The result of one runtime call. The host driver spends cost_cycles, then waits for `wait`.
// retry means nothing happened: wait for `wait`, then issue the same call again.
struct HostOp {
  simError_t error = simSuccess;
  uint64_t cost_cycles = 0;
  WaitCondition wait;
  bool retry = false;
};

// w.satisfied against the machine's current state.
bool waitSatisfied(const Machine& m, const WaitCondition& w);

}  // namespace tickrt
