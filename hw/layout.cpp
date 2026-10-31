#include "hw/layout.h"

#include <cassert>
#include <stdexcept>

#include "hw/packet.h"
#include "sim/address.h"

namespace tickrt {

namespace {

constexpr uint64_t kArgBlockAlign = 128;
constexpr uint64_t kHeapAlign = 4096;
constexpr uint64_t kMinHeapBytes = 1ull << 20;

uint64_t checkedMul(uint64_t a, uint64_t b) {
  uint64_t r;
  if (__builtin_mul_overflow(a, b, &r)) throw std::invalid_argument("host layout: ring buffers do not fit in host memory");
  return r;
}

uint64_t checkedAdd(uint64_t a, uint64_t b) {
  uint64_t r;
  if (__builtin_add_overflow(a, b, &r)) throw std::invalid_argument("host layout: ring buffers do not fit in host memory");
  return r;
}

uint64_t alignUp(uint64_t v, uint64_t align) { return checkedAdd(v, align - 1) / align * align; }

}  // namespace

HostLayout HostLayout::make(const MachineConfig& c) {
  if (c.num_devices < 1 || c.num_devices > kMaxDevices) {
    throw std::invalid_argument("host layout: num_devices must be between 1 and 16");
  }
  if (c.device.num_hw_queues == 0) throw std::invalid_argument("host layout: num_hw_queues must be at least 1");
  if (c.ring_capacity < c.device.num_hw_queues) {
    throw std::invalid_argument("host layout: ring_capacity must be at least num_hw_queues");
  }
  const uint64_t arg_block_bytes = alignUp(checkedMul(c.max_kernel_args, 8), kArgBlockAlign);
  if (arg_block_bytes > UINT32_MAX) throw std::invalid_argument("host layout: max_kernel_args is too large");

  HostLayout L;
  L.num_queues = c.device.num_hw_queues;
  L.ring_capacity = c.ring_capacity;
  L.arg_block_bytes = static_cast<uint32_t>(arg_block_bytes);

  const uint64_t slots =
      checkedMul(checkedMul(static_cast<uint64_t>(c.num_devices), L.num_queues), L.ring_capacity);
  L.rings_begin = 0;
  L.args_begin = checkedAdd(L.rings_begin, checkedMul(slots, kPacketBytes));
  const uint64_t args_end = checkedAdd(L.args_begin, checkedMul(slots, arg_block_bytes));
  L.heap_begin = alignUp(args_end, kHeapAlign);
  L.heap_end = c.host_memory_bytes;
  if (L.heap_end < L.heap_begin || L.heap_end - L.heap_begin < kMinHeapBytes) {
    throw std::invalid_argument("host layout: host memory leaves less than 1 MiB for the pinned heap");
  }
  return L;
}

uint64_t HostLayout::ringOffset(int dev, uint32_t queue, uint64_t index) const {
  assert(dev >= 0 && queue < num_queues);
  const uint64_t slot = (static_cast<uint64_t>(dev) * num_queues + queue) * ring_capacity + index % ring_capacity;
  assert(rings_begin + slot * kPacketBytes < args_begin);
  return rings_begin + slot * kPacketBytes;
}

uint64_t HostLayout::argBlockOffset(int dev, uint32_t queue, uint64_t seq) const {
  assert(dev >= 0 && queue < num_queues);
  const uint64_t slot = (static_cast<uint64_t>(dev) * num_queues + queue) * ring_capacity + seq % ring_capacity;
  assert(args_begin + slot * arg_block_bytes + arg_block_bytes <= heap_begin);
  return args_begin + slot * arg_block_bytes;
}

}  // namespace tickrt
