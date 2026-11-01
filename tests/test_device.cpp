// Tests for one simulated GPU (sim/device.h) and its timing model (sim/timing.h), driven
// directly through hw/ rings and registers, with no runtime. They prove the tick order, that
// engines read at start and write at completion, that Wait blocks until its condition holds,
// that bad commands halt the device, and that event skipping matches cycle-by-cycle ticking.
// Run only these: ./build/tickrt_tests --gtest_filter='Device.*:Timing.*'

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

#include "hw/layout.h"
#include "hw/packet.h"
#include "kernels/registry.h"
#include "sim/address.h"
#include "sim/config.h"
#include "sim/device.h"
#include "sim/paged_memory.h"
#include "sim/timing.h"
#include "support/hw_submit.h"
#include "trace/trace.h"

namespace tickrt {
namespace {

// One device, its host memory and a trace, advanced either cycle by cycle or event by event.
struct Harness {
  MachineConfig mc;
  HostLayout L;
  PagedMemory host;
  TraceLog trace;
  Device dev;
  uint64_t cycle = 0;

  explicit Harness(MachineConfig c = {})
      : mc(c), L(HostLayout::make(c)), host(c.host_memory_bytes), dev(0, c.device) {}

  TickContext ctx() { return {cycle, host, L, trace, KernelRegistry::builtin()}; }

  uint64_t next() {
    TickContext c = ctx();
    return dev.nextEventCycle(c);
  }

  void tick() {
    TickContext c = ctx();
    dev.tick(c);
  }

  // Event skipping: jump to the next event, execute it, repeat until nothing is pending.
  void runUntilIdle() {
    for (int guard = 0; guard < 1'000'000; ++guard) {
      const uint64_t c = next();
      if (c == kNever) return;
      cycle = std::max(cycle, c);
      tick();
      ++cycle;
    }
    FAIL() << "device never became idle";
  }

  // Executes every cycle up to and including t.
  void runThrough(uint64_t t) {
    while (cycle <= t) {
      tick();
      ++cycle;
    }
  }

  uint64_t heapAddr(uint64_t off) const { return makeHostAddr(L.heap_begin + off); }

  uint32_t submit(uint32_t queue, CommandPacket p) { return submitPacket(host, L, dev, queue, p); }

  std::vector<TraceEvent> events(TraceComp comp, TraceKind kind) const {
    std::vector<TraceEvent> out;
    for (const auto& e : trace.events()) {
      if (e.comp == comp && e.kind == kind) out.push_back(e);
    }
    return out;
  }

  std::optional<TraceEvent> event(TraceComp comp, TraceKind kind, uint64_t task_id) const {
    for (const auto& e : trace.events()) {
      if (e.comp == comp && e.kind == kind && e.task_id == task_id) return e;
    }
    return std::nullopt;
  }
};

void writeFloats(PagedMemory& m, uint64_t off, const std::vector<float>& v) {
  std::vector<uint8_t> bytes(v.size() * sizeof(float));
  std::memcpy(bytes.data(), v.data(), bytes.size());
  m.write(off, bytes);
}

std::vector<float> readFloats(const PagedMemory& m, uint64_t off, size_t n) {
  std::vector<uint8_t> bytes(n * sizeof(float));
  m.read(off, bytes);
  std::vector<float> v(n);
  std::memcpy(v.data(), bytes.data(), bytes.size());
  return v;
}

uint32_t reluId() { return *KernelRegistry::builtin().find("relu"); }

CommandPacket copy(uint64_t task, uint64_t dst, uint64_t src, uint64_t bytes) {
  return {Opcode::Copy, 0, task, {dst, src, bytes, 0, 0, 0}};
}

CommandPacket signal(uint64_t task, uint64_t index, uint64_t value) {
  return {Opcode::Signal, 0, task, {index, value, 0, 0, 0, 0}};
}

CommandPacket waitSem(uint64_t task, uint64_t index, uint64_t value) {
  return {Opcode::Wait, 0, task, {static_cast<uint64_t>(WaitKind::Semaphore), index, value, 0, 0, 0}};
}

TEST(Timing, UtilizationScalesKernelTime) {
  DeviceConfig c;
  EXPECT_EQ(kernelCycles(c, {1e6, 0}, 100), 2100u);
  EXPECT_EQ(kernelCycles(c, {1e6, 0}, 10), 3000u);
  EXPECT_EQ(kernelCycles(c, {1e6, 0}, 200), 2100u);
  EXPECT_EQ(copyCycles(c, makeDeviceAddr(0, 0), makeHostAddr(0), 256), 1016u);
}

TEST(Timing, CopyFillAndNames) {
  DeviceConfig c;
  EXPECT_EQ(copyCycles(c, makeHostAddr(0), makeDeviceAddr(0, 0), 17), 1002u);
  EXPECT_EQ(copyCycles(c, makeDeviceAddr(0, 0), makeDeviceAddr(0, 64), 1000), 2u);
  EXPECT_EQ(fillCycles(c, 1001), 2u);
  EXPECT_EQ(kernelCycles(c, {0, 4096}, 4), 2103u);
  EXPECT_EQ(copyName(makeDeviceAddr(0, 0), makeHostAddr(0), 3136), "H2D 3136B");
  EXPECT_EQ(copyName(makeHostAddr(0), makeDeviceAddr(0, 0), 3136), "D2H 3136B");
  EXPECT_EQ(copyName(makeDeviceAddr(0, 64), makeDeviceAddr(0, 0), 64), "D2D 64B");
}

TEST(Device, IdleDeviceHasNoEvent) {
  Harness h;
  EXPECT_EQ(h.next(), kNever);
}

TEST(Device, H2DThenD2HRoundTrip) {
  Harness h;
  std::vector<uint8_t> src(256);
  for (int i = 0; i < 256; ++i) src[i] = static_cast<uint8_t>(i);
  h.host.write(h.L.heap_begin, src);

  h.submit(0, copy(1, makeDeviceAddr(0, 0), h.heapAddr(0), 256));
  h.submit(0, copy(2, h.heapAddr(4096), makeDeviceAddr(0, 0), 256));
  h.runUntilIdle();

  std::vector<uint8_t> dst(256);
  h.host.read(h.L.heap_begin + 4096, dst);
  EXPECT_EQ(dst, src);
  EXPECT_EQ(h.dev.regs().fence[0], 2u);
  EXPECT_TRUE(h.dev.regs().irq);

  const auto cp2 = h.event(TraceComp::CommandProcessor, TraceKind::Begin, 2);
  ASSERT_TRUE(cp2);
  EXPECT_EQ(cp2->cycle, 1117u);
  const auto end1 = h.event(TraceComp::Dma, TraceKind::End, 1);
  ASSERT_TRUE(end1);
  EXPECT_EQ(end1->cycle, 1116u);
  EXPECT_EQ(end1->name, "H2D 256B");
  const auto end2 = h.event(TraceComp::Dma, TraceKind::End, 2);
  ASSERT_TRUE(end2);
  EXPECT_EQ(end2->cycle, 2233u);
  EXPECT_EQ(end2->name, "D2H 256B");
  EXPECT_EQ(end2->device, 0);
  EXPECT_EQ(end2->lane, 0u);

  // Every completion writes the fence register.
  const auto fences = h.events(TraceComp::Regs, TraceKind::Instant);
  ASSERT_EQ(fences.size(), 2u);
  EXPECT_EQ(fences[0].name, "fence 1");
  EXPECT_EQ(fences[1].name, "fence 2");
  EXPECT_EQ(fences[1].cycle, 2233u);
}

TEST(Device, ComputeAndDmaOverlapAcrossQueues) {
  Harness h;
  const std::vector<uint64_t> args = {makeDeviceAddr(0, 0), makeDeviceAddr(0, 4096), 1024};
  submitLaunch(h.host, h.L, h.dev, 0, 1, reluId(), args, 4);
  h.submit(1, copy(2, makeDeviceAddr(0, 8192), h.heapAddr(0), 4096));
  h.runUntilIdle();

  const auto cb = h.event(TraceComp::Compute, TraceKind::Begin, 1);
  const auto ce = h.event(TraceComp::Compute, TraceKind::End, 1);
  const auto db = h.event(TraceComp::Dma, TraceKind::Begin, 2);
  const auto de = h.event(TraceComp::Dma, TraceKind::End, 2);
  ASSERT_TRUE(cb && ce && db && de);
  EXPECT_EQ(cb->name, "relu");
  EXPECT_LT(cb->cycle, de->cycle);
  EXPECT_LT(db->cycle, ce->cycle);
  EXPECT_EQ(h.dev.regs().fence[0], 1u);
  EXPECT_EQ(h.dev.regs().fence[1], 1u);
}

TEST(Device, KernelReadsAtStartWritesAtEnd) {
  Harness h;
  const std::vector<float> in = {-1.0f, 2.0f, -3.0f, 4.0f};
  writeFloats(h.dev.memory(), 0, in);
  writeFloats(h.dev.memory(), 4096, {7.0f, 7.0f, 7.0f, 7.0f});
  const std::vector<uint64_t> args = {makeDeviceAddr(0, 0), makeDeviceAddr(0, 4096), 4};
  submitLaunch(h.host, h.L, h.dev, 0, 1, reluId(), args, 1);

  h.runThrough(100);  // decode finishes at 100 and the kernel is dispatched
  ASSERT_TRUE(h.dev.computeJob());
  const uint64_t finish = h.dev.computeJob()->finish_cycle;
  EXPECT_EQ(h.dev.computeJob()->start_cycle, 100u);
  ASSERT_GT(finish, 101u);

  // The kernel already read its input: changing it now does not change the result.
  writeFloats(h.dev.memory(), 0, {5.0f, 5.0f, 5.0f, 5.0f});

  h.runThrough(finish - 1);
  EXPECT_EQ(readFloats(h.dev.memory(), 4096, 4), std::vector<float>({7.0f, 7.0f, 7.0f, 7.0f}));
  EXPECT_EQ(h.dev.regs().fence[0], 0u);
  h.runThrough(finish);
  EXPECT_EQ(readFloats(h.dev.memory(), 4096, 4), std::vector<float>({0.0f, 2.0f, 0.0f, 4.0f}));
  EXPECT_EQ(h.dev.regs().fence[0], 1u);
  EXPECT_FALSE(h.dev.computeJob());
}

TEST(Device, WaitBlocksUntilSignal) {
  Harness h;
  h.submit(1, waitSem(10, 3, 1));
  h.submit(1, copy(11, makeDeviceAddr(0, 4096), h.heapAddr(0), 64));
  h.submit(0, copy(20, makeDeviceAddr(0, 0), h.heapAddr(0), 64));
  h.submit(0, signal(21, 3, 1));
  h.runUntilIdle();

  std::optional<TraceEvent> sem;
  for (const auto& e : h.events(TraceComp::Regs, TraceKind::Instant)) {
    if (e.name == "sem 3 = 1") sem = e;
  }
  ASSERT_TRUE(sem);
  EXPECT_EQ(sem->task_id, 21u);
  const auto wait_begin = h.event(TraceComp::CommandProcessor, TraceKind::Begin, 10);
  const auto copy_begin = h.event(TraceComp::Dma, TraceKind::Begin, 11);
  ASSERT_TRUE(wait_begin && copy_begin);
  EXPECT_GE(wait_begin->cycle, sem->cycle);
  EXPECT_GE(copy_begin->cycle, sem->cycle);
  EXPECT_EQ(h.dev.regs().fence[0], 2u);
  EXPECT_EQ(h.dev.regs().fence[1], 2u);
}

TEST(Device, WaitOnQueueFenceBlocksUntilCompletion) {
  Harness h;
  h.submit(1, {Opcode::Wait, 0, 10, {static_cast<uint64_t>(WaitKind::QueueFence), 0, 2, 0, 0, 0}});
  h.submit(1, signal(11, 7, 1));
  h.submit(0, copy(20, makeDeviceAddr(0, 0), h.heapAddr(0), 64));
  h.submit(0, copy(21, makeDeviceAddr(0, 64), h.heapAddr(0), 64));

  // Tick by tick: queue 1 must not be fetched before queue 0's second copy completes.
  Harness s;
  s.submit(1, {Opcode::Wait, 0, 10, {static_cast<uint64_t>(WaitKind::QueueFence), 0, 2, 0, 0, 0}});
  s.submit(1, signal(11, 7, 1));
  s.submit(0, copy(20, makeDeviceAddr(0, 0), s.heapAddr(0), 64));
  s.submit(0, copy(21, makeDeviceAddr(0, 64), s.heapAddr(0), 64));
  for (int i = 0; i < 10000 && s.next() != kNever; ++i) {
    if (s.dev.regs().fence[0] < 2) EXPECT_EQ(s.dev.regs().rptr[1], 0u) << "cycle " << s.cycle;
    s.tick();
    ++s.cycle;
  }

  h.runUntilIdle();
  const auto end21 = h.event(TraceComp::Dma, TraceKind::End, 21);
  const auto wait_begin = h.event(TraceComp::CommandProcessor, TraceKind::Begin, 10);
  ASSERT_TRUE(end21 && wait_begin);
  EXPECT_EQ(wait_begin->cycle, end21->cycle + 1);  // completions land after the selection step
  EXPECT_EQ(h.dev.regs().fence[1], 2u);
  EXPECT_EQ(h.dev.regs().semaphore[7], 1u);
  EXPECT_EQ(h.trace.hash(), s.trace.hash());  // event skipping gives the same trace as ticking
}

TEST(Device, CopyReadsAtStartWritesAtEnd) {
  Harness h;
  h.host.write(h.L.heap_begin, std::vector<uint8_t>(16, 0x11));
  h.dev.memory().write(0, std::vector<uint8_t>(16, 0x22));
  h.submit(0, copy(1, makeDeviceAddr(0, 0), h.heapAddr(0), 16));

  h.runThrough(100);
  ASSERT_TRUE(h.dev.dmaJobs()[0]);
  const uint64_t finish = h.dev.dmaJobs()[0]->finish_cycle;
  EXPECT_EQ(finish, 100u + 1001u);
  h.host.write(h.L.heap_begin, std::vector<uint8_t>(16, 0x33));  // the source was already read

  std::vector<uint8_t> dst(16);
  h.runThrough(finish - 1);
  h.dev.memory().read(0, dst);
  EXPECT_EQ(dst, std::vector<uint8_t>(16, 0x22));
  EXPECT_EQ(h.dev.regs().fence[0], 0u);
  h.runThrough(finish);
  h.dev.memory().read(0, dst);
  EXPECT_EQ(dst, std::vector<uint8_t>(16, 0x11));
  EXPECT_EQ(h.dev.regs().fence[0], 1u);
}

TEST(Device, IllegalAddressHalts) {
  Harness h;
  const uint64_t end = h.mc.device.device_memory_bytes;
  h.submit(0, copy(1, h.heapAddr(0), makeDeviceAddr(0, end - 16), 64));
  h.submit(0, copy(2, h.heapAddr(0), makeDeviceAddr(0, 0), 64));
  h.runUntilIdle();

  EXPECT_EQ(h.dev.regs().status, DeviceStatus::Halted);
  EXPECT_EQ(h.dev.regs().error, DeviceError::IllegalAddress);
  EXPECT_TRUE(h.dev.regs().irq);
  EXPECT_EQ(h.dev.regs().fence[0], 0u);
  EXPECT_EQ(h.dev.regs().rptr[0], 1u);
  EXPECT_FALSE(h.event(TraceComp::Dma, TraceKind::Begin, 2));

  const auto faults = h.events(TraceComp::Regs, TraceKind::Instant);
  ASSERT_EQ(faults.size(), 1u);
  EXPECT_EQ(faults[0].name, "fault");
  EXPECT_EQ(faults[0].detail, "IllegalAddress");
  EXPECT_EQ(faults[0].cycle, 100u);
  EXPECT_EQ(h.next(), kNever);
}

TEST(Device, ForeignDeviceAddressHalts) {
  MachineConfig mc;
  mc.num_devices = 2;
  Harness h(mc);
  h.submit(0, copy(1, makeDeviceAddr(1, 0), h.heapAddr(0), 64));
  h.runUntilIdle();
  EXPECT_EQ(h.dev.regs().error, DeviceError::IllegalAddress);
}

TEST(Device, InvalidKernelHalts) {
  Harness h;
  const std::vector<uint64_t> args = {makeDeviceAddr(0, 0), makeDeviceAddr(0, 4096), 4};
  submitLaunch(h.host, h.L, h.dev, 0, 1, 99, args, 1);
  h.runUntilIdle();
  EXPECT_EQ(h.dev.regs().status, DeviceStatus::Halted);
  EXPECT_EQ(h.dev.regs().error, DeviceError::IllegalKernel);
  EXPECT_TRUE(h.dev.regs().irq);
  EXPECT_FALSE(h.dev.computeJob());
}

TEST(Device, KernelHugeCountFaultsWithoutAllocating) {
  Harness h;
  const std::vector<uint64_t> args = {makeDeviceAddr(0, 0), makeDeviceAddr(0, 4096), 1ull << 60};
  submitLaunch(h.host, h.L, h.dev, 0, 1, reluId(), args, 100);
  h.runUntilIdle();
  EXPECT_EQ(h.dev.regs().error, DeviceError::IllegalAddress);
}

TEST(Device, KernelOutOfBoundsWriteFaults) {
  Harness h;
  const uint64_t end = h.mc.device.device_memory_bytes;
  const std::vector<uint64_t> args = {makeDeviceAddr(0, 0), makeDeviceAddr(0, end - 8), 4};
  submitLaunch(h.host, h.L, h.dev, 0, 1, reluId(), args, 1);
  h.runUntilIdle();
  EXPECT_EQ(h.dev.regs().error, DeviceError::IllegalAddress);
}

TEST(Device, IllegalOpcodeHalts) {
  Harness h;
  h.submit(0, {static_cast<Opcode>(77), 0, 1, {}});
  h.submit(0, signal(2, 0, 1));
  h.runUntilIdle();
  EXPECT_EQ(h.dev.regs().rptr[0], 1u);
  EXPECT_EQ(h.dev.regs().status, DeviceStatus::Halted);
  EXPECT_EQ(h.dev.regs().error, DeviceError::IllegalOpcode);
  const auto faults = h.events(TraceComp::Regs, TraceKind::Instant);
  ASSERT_EQ(faults.size(), 1u);
  EXPECT_EQ(faults[0].cycle, 100u);
  EXPECT_EQ(faults[0].detail, "IllegalOpcode");
  EXPECT_EQ(h.next(), kNever);
}

TEST(Device, SignalAssigns) {
  Harness h;
  h.submit(0, signal(1, 5, 2));
  h.submit(1, signal(2, 5, 1));
  h.runUntilIdle();
  EXPECT_EQ(h.dev.regs().semaphore[5], 1u);

  std::optional<TraceEvent> second;
  for (const auto& e : h.events(TraceComp::Regs, TraceKind::Instant)) {
    if (e.name == "sem 5 = 1") second = e;
  }
  ASSERT_TRUE(second);
  EXPECT_EQ(second->cycle, 200u);
  EXPECT_EQ(h.dev.regs().sem_timestamp[5], second->cycle);
  EXPECT_EQ(h.dev.regs().fence[0], 1u);
  EXPECT_EQ(h.dev.regs().fence[1], 1u);
}

TEST(Device, RepeatedSignalIsTraced) {
  Harness h;
  h.submit(0, signal(1, 5, 3));
  h.submit(0, signal(2, 5, 3));
  h.runUntilIdle();

  std::vector<TraceEvent> sems;
  for (const auto& e : h.events(TraceComp::Regs, TraceKind::Instant)) {
    if (e.name == "sem 5 = 3") sems.push_back(e);
  }
  ASSERT_EQ(sems.size(), 2u);
  EXPECT_EQ(sems[0].cycle, 100u);  // an immediate completion frees the queue for the same cycle's selection
  EXPECT_EQ(sems[1].cycle, 200u);
  EXPECT_EQ(h.dev.regs().sem_timestamp[5], sems[1].cycle);
  EXPECT_EQ(h.dev.regs().semaphore[5], 3u);
}

TEST(Device, FillWritesBytesAtCompletion) {
  Harness h;
  h.submit(0, {Opcode::Fill, 0, 1, {makeDeviceAddr(0, 16), 3000, 0xAB, 0, 0, 0}});
  h.runThrough(100);
  ASSERT_TRUE(h.dev.dmaJobs()[0]);
  const uint64_t finish = h.dev.dmaJobs()[0]->finish_cycle;
  EXPECT_EQ(finish, 103u);  // ceil(3000 / 1000) cycles after dispatch at 100

  std::vector<uint8_t> bytes(3016);
  h.runThrough(finish - 1);
  h.dev.memory().read(0, bytes);
  EXPECT_EQ(bytes, std::vector<uint8_t>(3016, 0));
  EXPECT_EQ(h.dev.regs().fence[0], 0u);

  h.runThrough(finish);
  h.dev.memory().read(0, bytes);
  for (size_t i = 0; i < bytes.size(); ++i) EXPECT_EQ(bytes[i], i >= 16 ? 0xAB : 0) << i;
  EXPECT_EQ(h.dev.regs().fence[0], 1u);
  const auto end = h.event(TraceComp::Dma, TraceKind::End, 1);
  ASSERT_TRUE(end);
  EXPECT_EQ(end->name, "memset 3000B");
  EXPECT_EQ(end->cycle, finish);
}

TEST(Device, HashChangesWithState) {
  Harness a, b;
  Fnv1a ha, hb;
  a.dev.hashInto(ha);
  b.dev.hashInto(hb);
  EXPECT_EQ(ha.value(), hb.value());
  b.submit(0, signal(1, 0, 1));
  b.tick();  // the command is now being decoded
  Fnv1a hb2;
  b.dev.hashInto(hb2);
  EXPECT_NE(ha.value(), hb2.value());
}

}  // namespace
}  // namespace tickrt
