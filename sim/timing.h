#pragma once

#include <cstdint>
#include <string>

#include "kernels/registry.h"
#include "sim/config.h"

// =============================================================================
// sim/timing.h: how many cycles a job takes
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
//  │ sim/  Machine -> Device                                              │
//  │                                                                      │
//  │  ┌───────────────────┐ (4) ┌────────────────┐                        │
//  │  │ command processor ├────►│ compute engine │ "how many cycles       │
//  │  │ (its own decode   │     │ DMA engines    │  does this job take?"  │
//  │  │ time is fixed)    │     └───────┬────────┘                        │
//  │  └───────────────────┘             │ asked once, when the job starts │
//  │                          ┌─────────▼───────────────────────────────┐ │
//  │                          │ timing model  ◄── you are here          │ │
//  │                          │ kernelCycles  copyCycles  fillCycles    │ │
//  │                          │ (formulas fed by DeviceConfig)          │ │
//  │                          └─────────────────────────────────────────┘ │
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
// This file: the timing model of a Device: small formulas that turn the size of a job into a
// number of cycles. The engines ask once, when a job starts, and then simply wait that long.
//
// Intuition: a kernel is limited either by math or by memory, whichever is slower (the roofline
// model). A kernel with few thread blocks cannot fill every SM (one of the GPU's processor
// cores), so it runs at a fraction u of full speed. A copy over PCIe (to or from the host) pays
// a fixed latency and then moves 16 bytes per cycle by default; a copy inside the GPU reads and
// writes its own fast memory.
//
// Reading order: kernelCycles() -> copyCycles() -> fillCycles() -> kNever and addSaturating().
// =============================================================================

namespace tickrt {

// "No event pending" for every nextEventCycle in the simulator.
constexpr uint64_t kNever = UINT64_MAX;

// Roofline kernel time with a utilization correction, u = min(1, grid_blocks / num_sms):
//   kernel_overhead_cycles + ceil(max(flops / (flops_per_cycle * u), bytes / (mem_bytes_per_cycle * u)))
// A grid of 0 blocks counts as 1. Results that do not fit in 64 bits saturate to UINT64_MAX.
uint64_t kernelCycles(const DeviceConfig& c, const Cost& cost, uint32_t grid_blocks);

// Copy time. Either end on the host: pcie_latency_cycles + ceil(bytes / pcie_bytes_per_cycle);
// device-internal: ceil(2 * bytes / mem_bytes_per_cycle) (read plus write).
uint64_t copyCycles(const DeviceConfig& c, uint64_t dst, uint64_t src, uint64_t bytes);

// Fill time: ceil(bytes / mem_bytes_per_cycle).
uint64_t fillCycles(const DeviceConfig& c, uint64_t bytes);

// "H2D 3136B", "D2H 3136B", "D2D 64B" (and "H2H ..." for a host-to-host copy).
std::string copyName(uint64_t dst, uint64_t src, uint64_t bytes);

// a + b, saturating at UINT64_MAX.
constexpr uint64_t addSaturating(uint64_t a, uint64_t b) { return a > UINT64_MAX - b ? UINT64_MAX : a + b; }

}  // namespace tickrt
