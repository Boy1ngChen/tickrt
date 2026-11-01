#pragma once

#include <cstdint>

#include "sim/config.h"

// =============================================================================
// hw/layout.h: where everything lives in host memory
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
//  │  host memory, from offset 0 up (layout.h)  ◄── you are here          │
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
//  │  registers of one device (regs.h)                                    │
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
// This file: the map of host memory. HostLayout is computed once from the
// MachineConfig and turns "device d, queue q, slot i" into a byte offset.
// Nothing here moves data; it only says where things are.
//
// Intuition: one long street of host memory. At the front stands a row of
// mailboxes (the rings): ring_capacity slots for every queue of every device,
// one 64-byte packet per slot. Behind them stands a row of lockers (the
// argument blocks), one per mailbox, for kernel arguments that do not fit into
// a packet; a Launch packet uses the locker picked by its queue_seq. The rest
// of the street is the pinned heap that simMallocHost hands out. A ring is
// circular: the slot is index % ring_capacity, so after the last slot comes
// the first one again. The device reads a packet and its arguments at the same
// moment, so once rptr has moved past a packet, the host may reuse its slot
// and its locker.
//
// Reading order: HostLayout's fields -> make() -> ringOffset() ->
// argBlockOffset().
// =============================================================================

namespace tickrt {

// Fixed layout of simulated host memory (offsets, not tagged addresses):
//
//   [rings_begin, args_begin)  ring buffers: per device, per hardware queue, ring_capacity 64-byte packets
//   [args_begin, ...)          kernel argument blocks: one arg_block_bytes block per ring slot, same order
//   [heap_begin, heap_end)     pinned host heap for simMallocHost; heap_begin is 4096-aligned
//
// Example with the default MachineConfig (1 device, 4 queues, 64 slots, 16 MiB): 256 ring slots,
// so rings take 16 KiB from offset 0, the 128-byte argument blocks take the next 32 KiB, and the
// pinned heap runs from 48 KiB to 16 MiB.
struct HostLayout {
  uint32_t num_queues = 0;       // hardware queues per device
  uint32_t ring_capacity = 0;    // packets per hardware queue
  uint32_t arg_block_bytes = 0;  // max_kernel_args * 8, rounded up to a multiple of 128
  uint64_t rings_begin = 0;
  uint64_t args_begin = 0;
  uint64_t heap_begin = 0;
  uint64_t heap_end = 0;  // == host_memory_bytes

  // Throws std::invalid_argument when the configuration is unusable: num_devices outside [1, 16],
  // no hardware queues, ring_capacity < num_hw_queues, or a pinned heap smaller than 1 MiB.
  static HostLayout make(const MachineConfig& c);

  // Host offset of ring slot index % ring_capacity of queue `queue` on device `dev`.
  uint64_t ringOffset(int dev, uint32_t queue, uint64_t index) const;
  // Host offset of the argument block that belongs to the packet with this queue_seq (slot seq % ring_capacity).
  uint64_t argBlockOffset(int dev, uint32_t queue, uint64_t seq) const;
};

}  // namespace tickrt
