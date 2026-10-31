#pragma once

#include <cstdint>

#include "sim/config.h"

namespace tickrt {

// Fixed layout of simulated host memory (offsets, not tagged addresses):
//
//   [rings_begin, args_begin)  ring buffers: per device, per hardware queue, ring_capacity 64-byte packets
//   [args_begin, ...)          kernel argument blocks: one arg_block_bytes block per ring slot, same order
//   [heap_begin, heap_end)     pinned host heap for simMallocHost; heap_begin is 4096-aligned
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
