#pragma once

#include <cstdint>

// =============================================================================
// sim/device_error.h: what a GPU reports when a command goes wrong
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
//  │  ┌───────────────────┐   ┌────────────────┐  runs a kernel;          │
//  │  │ command processor │   │ compute engine │  a bad access or a       │
//  │  │ decodes a packet  │   └───────┬────────┘  missing argument        │
//  │  └─────────┬─────────┘           │           throws DeviceFault      │
//  │            │ bad packet          │ caught     ◄── you are here       │
//  │  ┌─────────▼─────────────────────▼─────────────────────────┐         │
//  │  │ fault: status = Halted, error = DeviceError, irq raised │         │
//  │  │        DeviceError ◄── you are here; the device stops   │         │
//  │  └─────────────────────────────────────────────────────────┘         │
//  │  The runtime then reads the error register as a sticky error.        │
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
// This file: the error codes a Device writes to its error register (DeviceError) and the
// exception a kernel's memory access throws to report one (DeviceFault).
//
// Intuition: a factory machine hits something it cannot do, such as an address outside memory.
// It does not crash the whole simulator; it pulls the emergency stop. The device halts, writes
// why into its error register and rings the bell (irq), and the host finds out the next time it
// looks.
//
// Reading order: DeviceError -> DeviceFault.
// =============================================================================

namespace tickrt {

// Error codes a device writes to its error register before halting.
enum class DeviceError : uint8_t { None, IllegalAddress, IllegalOpcode, IllegalKernel };

// Thrown while a kernel runs: by a kernel memory adapter on a bad access (IllegalAddress) and by
// KernelArgs on a missing argument (IllegalKernel). The device catches it and halts.
struct DeviceFault {
  DeviceError error;
};

}  // namespace tickrt
