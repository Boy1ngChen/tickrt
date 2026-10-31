#pragma once

#include <array>
#include <cstdint>

#include "sim/paged_memory.h"

namespace tickrt {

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
