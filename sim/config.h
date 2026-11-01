#pragma once

#include <cstdint>

// =============================================================================
// sim/config.h: the knobs of the simulated machine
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
//  │ sim/  Machine        MachineConfig  ◄── you are here                 │
//  │                      how many devices, host memory size, ring size,  │
//  │                      max kernel arguments                            │
//  │  ┌─ Device 0 ─────────────────────┐  ┌─ Device 1 ... ─────────────┐  │
//  │  │ command processor, compute     │  │ the same DeviceConfig      │  │
//  │  │ engine, DMA engines, memory    │  │ (all devices are equal)    │  │
//  │  │ DeviceConfig ◄── you are here  │  └────────────────────────────┘  │
//  │  │ speeds, sizes, queue count,    │                                  │
//  │  │ engine count                   │                                  │
//  │  └────────────────────────────────┘                                  │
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
// This file: the two plain structs that size and time everything: MachineConfig for the whole
// machine, DeviceConfig for each GPU. Nothing here does anything; other parts read these
// numbers.
//
// Intuition: the spec sheet on the box. How fast is a GPU (flops and bytes per cycle), how much
// memory does it have, how many mailboxes (hardware queues) and copy machines (DMA engines)?
// Change a speed here and a correctly synchronized program runs faster or slower but computes
// the same result; shrink a size and it may run out of memory or queue space.
//
// Reading order: DeviceConfig -> MachineConfig.
// =============================================================================

namespace tickrt {

// Parameters of one simulated GPU. Cycle counts are device clock cycles.
struct DeviceConfig {
  double clock_ghz = 1.0;
  uint32_t num_sms = 100;
  double flops_per_cycle = 10000;
  double mem_bytes_per_cycle = 1000;
  uint64_t kernel_overhead_cycles = 2000;
  double pcie_bytes_per_cycle = 16;
  uint64_t pcie_latency_cycles = 1000;
  uint64_t host_launch_cycles = 3000;  // host-side cost of a kernel launch
  uint64_t host_api_cycles = 500;      // host-side cost of every API except launch, async copy and memset
  uint64_t device_memory_bytes = 8ull << 20;
  uint32_t num_hw_queues = 4;
  uint32_t num_copy_engines = 1;
  uint32_t cp_decode_cycles = 100;  // command processor time to decode one packet
  uint32_t num_semaphores = 256;
};

// Parameters of the whole simulated machine: the host plus num_devices identical GPUs.
struct MachineConfig {
  int num_devices = 1;
  DeviceConfig device;
  uint64_t host_memory_bytes = 16ull << 20;
  uint32_t ring_capacity = 64;  // packets per hardware queue; must be >= device.num_hw_queues
  uint32_t max_kernel_args = 14;
};

}  // namespace tickrt
