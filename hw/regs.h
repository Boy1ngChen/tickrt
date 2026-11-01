#pragma once

#include <cstdint>
#include <vector>

#include "sim/config.h"
#include "sim/device_error.h"
#include "util/hash.h"

// =============================================================================
// hw/regs.h: the registers of one device
// =============================================================================
//
//  ┌──────────────────────────────────────────────────────────────────────┐
//  │ host program        examples/*.cpp, script/*.tks                     │
//  └──────────────────────────────────┬───────────────────────────────────┘
//                                     │ simMalloc, simMemcpyAsync, simLaunchKernel ...
//  ┌──────────────────────────────────▼───────────────────────────────────┐
//  │ runtime/            streams, events, memory allocator                │
//  └──────┬──────────────────────────────────────────────────────▲────────┘
//         │ (1) write a command packet into the stream's ring    │ (6) interrupt:
//         │ (2) write the doorbell register                      │     "fence moved"
//  ┌──────▼──────────────────────────────────────────────────────┴────────┐
//  │ hw/   the host <-> device contract: pure data, no behavior           │
//  │                                                                      │
//  │  host memory, from offset 0 up (layout.h)                            │
//  │  ┌────────────────────────────────────────────────────────────────┐  │
//  │  │ [gpu0 q0 ring][gpu0 q1 ring] ... [arg blocks] [pinned heap]    │  │
//  │  │ region       holds                    written by  read by      │  │
//  │  │ rings        64-byte command packets  runtime (1) device (3)   │  │
//  │  │ arg blocks   arguments of a Launch    runtime (1) device (3)   │  │
//  │  │ pinned heap  simMallocHost buffers    host, DMA   host, DMA    │  │
//  │  └────────────────────────────────────────────────────────────────┘  │
//  │  one ring slot = one command packet (packet.h)                       │
//  │  ┌────────────────────────────────────────────────────────────────┐  │
//  │  │ opcode | queue_seq | task_id | args[0] ... args[5]  = 64 bytes │  │
//  │  │ Nop  Copy  Fill  Launch  Signal  Wait                          │  │
//  │  └────────────────────────────────────────────────────────────────┘  │
//  │  registers of one device (regs.h)  ◄── you are here                  │
//  │  ┌────────────────────────────────────────────────────────────────┐  │
//  │  │ register     one per written by         read by                │  │
//  │  │ doorbell     queue   runtime (2)        device                 │  │
//  │  │ rptr         queue   device (3)         runtime*               │  │
//  │  │ fence        queue   device (5)         runtime*, Wait packets │  │
//  │  │ semaphore    slot    device (Signal)    runtime*, Wait packets │  │
//  │  │ status/error device  device (on fault)  runtime                │  │
//  │  │ irq          device  device raises (5)  runtime clears (6)     │  │
//  │  └────────────────────────────────────────────────────────────────┘  │
//  │  * the full runtime (planned); on main runtime/ only services irq    │
//  └──────┬──────────────────────────────────────────────────────▲────────┘
//         │ (3) read the packet                                  │ (5) fence = seq,
//         │                                                      │     raise irq
//  ┌──────▼──────────────────────────────────────────────────────┴────────┐
//  │ sim/  Device: command processor, compute engine, DMA engines         │
//  │       (4) the command processor hands Launch to the compute engine,  │
//  │           Copy and Fill to a DMA engine, and does Signal/Wait/Nop    │
//  │           itself. kernels/ holds the math the compute engine runs.   │
//  └──────────────────────────────────────────────────────────────────────┘
//   trace/ ◄── every box records what it does.     gui/ ── reads, never writes.
//
// What each layer does:
//   host program  Says what to compute: allocate, copy, launch, wait.
//   runtime/      Turns each call into command packets and keeps the bookkeeping
//                 (streams, events, allocations). It reaches the device only
//                 through hw/. On main it is still a skeleton that services
//                 interrupts; the full runtime is planned.
//   hw/           The contract between host and device: rings in host memory and
//                 memory-mapped registers. Pure data, no behavior.
//   sim/          The hardware itself, advanced one clock cycle at a time.
//   kernels/      The math a compute engine runs (relu, matmul ...).
//   trace/, gui/  Observers. They never change simulation state.
//
// This file: the memory-mapped registers of one device, a handful of numbers
// that the host and the device can both see. The runtime writes the doorbell
// and clears irq; the device writes everything else.
//
// Intuition: the order rail in a restaurant kitchen. The waiter (runtime)
// hangs tickets (packets) on the rail and bumps the doorbell count. The cook
// (command processor) takes the next ticket and bumps rptr. When a dish is
// served, its ticket number goes into fence and the cook rings the bell (irq).
// doorbell - rptr = tickets still waiting. A queue runs one command at a time,
// so its commands finish in order: fence >= s means command s and every
// earlier command of that queue are done. Semaphores are whiteboard counters:
// a Signal packet writes one, a Wait packet blocks its queue until one is big
// enough. After a fault the device puts up a "closed" sign (status = Halted,
// error says why) and stops for good.
//
// Reading order: doorbell / rptr / fence -> semaphore / sem_timestamp ->
// status, error, irq -> hashInto().
// =============================================================================

namespace tickrt {

// Halted is final: after a fault the device ignores its queues from then on.
enum class DeviceStatus : uint8_t { Ok, Halted };

// The memory-mapped registers of one device, shared by the runtime (host side) and the device.
struct DeviceRegs {
  // One per hardware queue. doorbell = write index published by the host, rptr = next packet the
  // command processor reads, fence = last completed queue_seq (0 when nothing has completed yet).
  std::vector<uint64_t> doorbell, rptr, fence;
  // One per semaphore: current value and the cycle of the last Signal that wrote it.
  std::vector<uint64_t> semaphore, sem_timestamp;
  DeviceStatus status = DeviceStatus::Ok;
  DeviceError error = DeviceError::None;
  bool irq = false;  // raised by the device, cleared by the host's completion handling

  DeviceRegs() = default;
  explicit DeviceRegs(const DeviceConfig& c);

  // Adds every field to the machine's state hash, so two runs can be checked for identical state.
  void hashInto(Fnv1a& h) const;
};

}  // namespace tickrt
