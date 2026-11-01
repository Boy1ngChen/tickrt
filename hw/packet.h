#pragma once

#include <array>
#include <cstdint>

#include "sim/paged_memory.h"

// =============================================================================
// hw/packet.h: the command packet, one order for a device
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
//  │  one ring slot = one command packet (packet.h)  ◄── you are here     │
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
// This file: the command packet, the only message the host uses to tell a
// device what to do. It is always 64 bytes, so it fills exactly one ring slot.
// writePacket() and readPacket() copy it into and out of host memory byte for
// byte.
//
// Intuition: a paper order form with fixed boxes. The opcode says which kind of
// order it is. The six args boxes mean something different for each kind (see
// the table above CommandPacket). queue_seq is the order number within its
// queue; when the device finishes the order it stamps that number into the
// queue's fence register. task_id links the packet back to the runtime's task,
// so the trace and the gui can show which call it came from.
//
// Reading order: Opcode -> CommandPacket (and its argument table) -> WaitKind
// -> writePacket / readPacket.
// =============================================================================

namespace tickrt {

// What the device should do. Launch goes to the compute engine, Copy and Fill to a DMA engine;
// the command processor does Signal, Wait and Nop itself. Any other value faults the device.
enum class Opcode : uint32_t { Nop = 0, Copy = 1, Fill = 2, Launch = 3, Signal = 4, Wait = 5 };

// What a Wait packet waits on: semaphore[index] >= value, or fence[index] >= value.
enum class WaitKind : uint64_t { Semaphore = 0, QueueFence = 1 };

// A fixed-size command written into a hardware queue's ring buffer in host memory.
//
// Argument layout (args[i]):
//   Copy   = {dst, src, bytes}
//   Fill   = {dst, bytes, byte_value}
//   Launch = {kernel_id, arg_block_host_addr, num_args, grid_blocks}
//   Signal = {sem_index, value}
//   Wait   = {WaitKind, index, value}
// queue_seq is the queue's write index + 1, so the first packet of a queue has seq 1.
// Launch's arg_block_host_addr is a tagged host address (makeHostAddr) of the packet's argument
// block, which holds num_args 64-bit values.
struct CommandPacket {
  Opcode opcode;
  uint32_t queue_seq;
  uint64_t task_id;
  std::array<uint64_t, 6> args;
};
static_assert(sizeof(CommandPacket) == 64);

constexpr uint32_t kPacketBytes = sizeof(CommandPacket);

// Precondition: host.inBounds(off, kPacketBytes).
void writePacket(PagedMemory& host, uint64_t off, const CommandPacket& p);
CommandPacket readPacket(const PagedMemory& host, uint64_t off);

}  // namespace tickrt
