// Tests for the hw/ layer (hw/packet.h, hw/layout.h, hw/regs.h) plus the defaults of
// sim/config.h. They prove that a command packet is exactly 64 bytes and survives a trip through
// host memory, that the host layout gives every ring slot and argument block its own place and
// rejects unusable configurations, and that the registers are sized from the config and every
// field changes the state hash.
//
// Run only these: ./build/tickrt_tests --gtest_filter='Config.*:Packet.*:HostLayout.*:DeviceRegs.*'

#include <cstdint>
#include <stdexcept>

#include <gtest/gtest.h>

#include "hw/layout.h"
#include "hw/packet.h"
#include "hw/regs.h"
#include "sim/address.h"
#include "sim/config.h"
#include "sim/paged_memory.h"
#include "util/hash.h"

using namespace tickrt;

namespace {

uint64_t hashOf(const DeviceRegs& r) {
  Fnv1a h;
  r.hashInto(h);
  return h.value();
}

}  // namespace

TEST(Config, Defaults) {
  const MachineConfig m{};
  EXPECT_EQ(m.num_devices, 1);
  EXPECT_EQ(m.host_memory_bytes, 16ull << 20);
  EXPECT_EQ(m.ring_capacity, 64u);
  EXPECT_EQ(m.max_kernel_args, 14u);
  const DeviceConfig& d = m.device;
  EXPECT_EQ(d.clock_ghz, 1.0);
  EXPECT_EQ(d.num_sms, 100u);
  EXPECT_EQ(d.flops_per_cycle, 10000.0);
  EXPECT_EQ(d.mem_bytes_per_cycle, 1000.0);
  EXPECT_EQ(d.kernel_overhead_cycles, 2000u);
  EXPECT_EQ(d.pcie_bytes_per_cycle, 16.0);
  EXPECT_EQ(d.pcie_latency_cycles, 1000u);
  EXPECT_EQ(d.host_launch_cycles, 3000u);
  EXPECT_EQ(d.host_api_cycles, 500u);
  EXPECT_EQ(d.device_memory_bytes, 8ull << 20);
  EXPECT_EQ(d.num_hw_queues, 4u);
  EXPECT_EQ(d.num_copy_engines, 1u);
  EXPECT_EQ(d.cp_decode_cycles, 100u);
  EXPECT_EQ(d.num_semaphores, 256u);
}

TEST(Packet, RoundTripThroughHostMemory) {
  PagedMemory host(16384);
  CommandPacket p{};
  p.opcode = Opcode::Launch;
  p.queue_seq = 0xDEADBEEFu;
  p.task_id = 0x0123456789ABCDEFull;
  p.args = {makeDeviceAddr(0, 0x40), makeHostAddr(0x1000), 3, 0xFFFFFFFFFFFFFFFFull, 5, 6};
  // Straddles a page boundary.
  const uint64_t off = 4096 - 24;
  writePacket(host, off, p);
  const CommandPacket q = readPacket(host, off);
  EXPECT_EQ(q.opcode, p.opcode);
  EXPECT_EQ(q.queue_seq, p.queue_seq);
  EXPECT_EQ(q.task_id, p.task_id);
  EXPECT_EQ(q.args, p.args);
}

TEST(Packet, OccupiesExactly64Bytes) {
  PagedMemory host(4096);
  host.fill(0, 4096, 0xCC);
  CommandPacket p{};
  p.opcode = Opcode::Wait;
  p.args = {static_cast<uint64_t>(WaitKind::QueueFence), 2, 7, 0, 0, 0};
  writePacket(host, 64, p);
  uint8_t before = 0, after = 0;
  host.read(63, {&before, 1});
  host.read(128, {&after, 1});
  EXPECT_EQ(before, 0xCC);
  EXPECT_EQ(after, 0xCC);
  const CommandPacket q = readPacket(host, 64);
  EXPECT_EQ(q.opcode, Opcode::Wait);
  EXPECT_EQ(static_cast<WaitKind>(q.args[0]), WaitKind::QueueFence);
}

TEST(HostLayout, RegionsDoNotOverlap) {
  auto L = HostLayout::make(MachineConfig{});
  EXPECT_LE(L.ringOffset(0, 3, 63) + 64, L.args_begin);
  EXPECT_LE(L.argBlockOffset(0, 3, 63) + L.arg_block_bytes, L.heap_begin);
  EXPECT_EQ(L.heap_begin % 4096, 0u);
  EXPECT_EQ(L.heap_end, 16ull << 20);
  EXPECT_EQ(L.ringOffset(0, 1, 64), L.ringOffset(0, 1, 0));  // wraps
}

TEST(HostLayout, DefaultShape) {
  auto L = HostLayout::make(MachineConfig{});
  EXPECT_EQ(L.num_queues, 4u);
  EXPECT_EQ(L.ring_capacity, 64u);
  EXPECT_EQ(L.arg_block_bytes, 128u);  // 14 * 8 = 112, rounded up to 128
  EXPECT_LE(L.rings_begin, L.ringOffset(0, 0, 0));
  EXPECT_LE(L.args_begin, L.argBlockOffset(0, 0, 0));
  EXPECT_EQ(L.argBlockOffset(0, 2, 65), L.argBlockOffset(0, 2, 1));  // wraps
}

TEST(HostLayout, EverySlotIsDistinct) {
  MachineConfig c{};
  c.num_devices = 2;
  c.ring_capacity = 8;
  auto L = HostLayout::make(c);
  uint64_t prev_ring = 0, prev_arg = 0;
  bool first = true;
  for (int d = 0; d < 2; ++d) {
    for (uint32_t q = 0; q < 4; ++q) {
      for (uint64_t i = 0; i < 8; ++i) {
        const uint64_t r = L.ringOffset(d, q, i);
        const uint64_t a = L.argBlockOffset(d, q, i);
        if (!first) {
          EXPECT_EQ(r, prev_ring + 64);
          EXPECT_EQ(a, prev_arg + L.arg_block_bytes);
        }
        first = false;
        prev_ring = r;
        prev_arg = a;
      }
    }
  }
  EXPECT_LE(prev_ring + 64, L.args_begin);
  EXPECT_LE(prev_arg + L.arg_block_bytes, L.heap_begin);
}

TEST(HostLayout, ArgBlockRoundsUpTo128) {
  MachineConfig c{};
  c.max_kernel_args = 17;  // 136 bytes
  EXPECT_EQ(HostLayout::make(c).arg_block_bytes, 256u);
  c.max_kernel_args = 16;  // exactly 128
  EXPECT_EQ(HostLayout::make(c).arg_block_bytes, 128u);
}

TEST(HostLayout, RejectsTinyHostMemory) {
  MachineConfig c{};
  c.host_memory_bytes = 64ull << 10;
  EXPECT_THROW(HostLayout::make(c), std::invalid_argument);
}

TEST(HostLayout, AcceptsExactlyOneMiBHeap) {
  MachineConfig c{};
  const uint64_t heap_begin = HostLayout::make(c).heap_begin;
  c.host_memory_bytes = heap_begin + (1ull << 20);
  EXPECT_EQ(HostLayout::make(c).heap_end - HostLayout::make(c).heap_begin, 1ull << 20);
  c.host_memory_bytes -= 1;
  EXPECT_THROW(HostLayout::make(c), std::invalid_argument);
}

TEST(HostLayout, RejectsRingSmallerThanQueues) {
  MachineConfig c{};
  c.ring_capacity = 2;
  c.device.num_hw_queues = 4;
  EXPECT_THROW(HostLayout::make(c), std::invalid_argument);
}

TEST(HostLayout, RejectsDegenerateShapes) {
  MachineConfig no_queues{};
  no_queues.device.num_hw_queues = 0;
  EXPECT_THROW(HostLayout::make(no_queues), std::invalid_argument);

  MachineConfig no_devices{};
  no_devices.num_devices = 0;
  EXPECT_THROW(HostLayout::make(no_devices), std::invalid_argument);

  MachineConfig too_many_devices{};
  too_many_devices.num_devices = 17;  // the address tag encodes at most 16 GPUs
  EXPECT_THROW(HostLayout::make(too_many_devices), std::invalid_argument);

  MachineConfig huge_rings{};
  huge_rings.device.num_hw_queues = 0xFFFFFFFFu;
  huge_rings.ring_capacity = 0xFFFFFFFFu;
  EXPECT_THROW(HostLayout::make(huge_rings), std::invalid_argument);
}

TEST(DeviceRegs, SizedFromConfig) {
  DeviceRegs r(DeviceConfig{});
  EXPECT_EQ(r.doorbell.size(), 4u);
  EXPECT_EQ(r.rptr.size(), 4u);
  EXPECT_EQ(r.fence.size(), 4u);
  EXPECT_EQ(r.semaphore.size(), 256u);
  EXPECT_EQ(r.sem_timestamp.size(), 256u);
  for (uint64_t v : r.fence) EXPECT_EQ(v, 0u);
  EXPECT_EQ(r.status, DeviceStatus::Ok);
  EXPECT_EQ(r.error, DeviceError::None);
  EXPECT_FALSE(r.irq);
}

TEST(DeviceRegs, HashSeesEveryField) {
  const DeviceRegs base(DeviceConfig{});
  const uint64_t h0 = hashOf(base);
  EXPECT_EQ(hashOf(DeviceRegs(DeviceConfig{})), h0);

  auto changed = [&](auto mutate) {
    DeviceRegs r = base;
    mutate(r);
    return hashOf(r) != h0;
  };
  EXPECT_TRUE(changed([](DeviceRegs& r) { r.doorbell[1] = 1; }));
  EXPECT_TRUE(changed([](DeviceRegs& r) { r.rptr[1] = 1; }));
  EXPECT_TRUE(changed([](DeviceRegs& r) { r.fence[1] = 1; }));
  EXPECT_TRUE(changed([](DeviceRegs& r) { r.semaphore[7] = 1; }));
  EXPECT_TRUE(changed([](DeviceRegs& r) { r.sem_timestamp[7] = 1; }));
  EXPECT_TRUE(changed([](DeviceRegs& r) { r.status = DeviceStatus::Halted; }));
  EXPECT_TRUE(changed([](DeviceRegs& r) { r.error = DeviceError::IllegalAddress; }));
  EXPECT_TRUE(changed([](DeviceRegs& r) { r.irq = true; }));
  // A value moved from one vector to the next must not hash the same.
  DeviceRegs a = base, b = base;
  a.doorbell.push_back(0);
  b.rptr.push_back(0);
  EXPECT_NE(hashOf(a), hashOf(b));
}
