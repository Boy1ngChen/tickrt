// Tests for the whole simulated machine (sim/machine.h): the host phase, devices in index
// order, event skipping that gives the same state as stepping every cycle, snapshots through
// MachineCore, the state hash, interrupt service and sticky device errors.
// Run only these: ./build/tickrt_tests --gtest_filter='Machine.*'

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "hw/packet.h"
#include "kernels/registry.h"
#include "runtime/runtime.h"
#include "runtime/sim_runtime.h"
#include "sim/address.h"
#include "sim/host_driver.h"
#include "sim/machine.h"
#include "sim/timing.h"
#include "support/hw_submit.h"
#include "trace/trace.h"

namespace tickrt {
namespace {

uint64_t heapAddr(const Machine& m, uint64_t off) { return makeHostAddr(m.layout().heap_begin + off); }

CommandPacket copy(uint64_t task, uint64_t dst, uint64_t src, uint64_t bytes) {
  return {Opcode::Copy, 0, task, {dst, src, bytes, 0, 0, 0}};
}

// 2 queues, 3 copies and 1 launch.
void submitWork(Machine& m) {
  std::vector<uint8_t> pattern(4096);
  for (size_t i = 0; i < pattern.size(); ++i) pattern[i] = static_cast<uint8_t>(i * 7);
  m.hostMemory().write(m.layout().heap_begin, pattern);
  submitPacket(m, 0, 0, copy(1, makeDeviceAddr(0, 0), heapAddr(m, 0), 4096));
  const std::vector<uint64_t> args = {makeDeviceAddr(0, 0), makeDeviceAddr(0, 8192), 1024};
  submitLaunch(m, 0, 0, 2, *KernelRegistry::builtin().find("relu"), args, 4);
  submitPacket(m, 0, 0, copy(3, heapAddr(m, 8192), makeDeviceAddr(0, 8192), 4096));
  submitPacket(m, 0, 1, copy(4, makeDeviceAddr(0, 65536), heapAddr(m, 0), 2048));
}

void finish(Machine& m) {
  while (m.advanceToNextEvent()) {
  }
}

std::optional<TraceEvent> findEvent(const Machine& m, TraceComp comp, TraceKind kind, uint64_t task_id) {
  for (const auto& e : m.trace().events()) {
    if (e.comp == comp && e.kind == kind && e.task_id == task_id) return e;
  }
  return std::nullopt;
}

// Writes one Copy into queue 0 when the machine reaches `at`, then finishes.
class CopyAtDriver : public HostDriver {
 public:
  explicit CopyAtDriver(uint64_t at) : at_(at) {}

  void hostTick(HostContext& ctx, Runtime&) override {
    ++ticks_;
    if (done_ || ctx.cycle < at_) return;
    Device& d = ctx.devices[0];
    submitPacket(ctx.host_mem, ctx.layout, d, 0,
                 copy(9, makeDeviceAddr(0, 0), makeHostAddr(ctx.layout.heap_begin), 512));
    done_ = true;
  }
  HostStatus status() const override { return done_ ? HostStatus::Finished : HostStatus::Busy; }
  uint64_t nextEventCycle(const HostContext& ctx, const Runtime&) const override {
    if (done_) return kNever;
    return ctx.cycle > at_ ? ctx.cycle : at_;
  }
  std::unique_ptr<HostDriver> clone() const override { return std::make_unique<CopyAtDriver>(*this); }
  void hashInto(Fnv1a& h) const override {
    h.add(at_);
    h.add(done_);
  }

  uint64_t ticks() const { return ticks_; }

 private:
  uint64_t at_;
  bool done_ = false;
  uint64_t ticks_ = 0;  // diagnostic only, not hashed
};

TEST(Machine, StepAdvancesCycle) {
  Machine m;
  m.step();
  m.step();
  m.step();
  EXPECT_EQ(m.cycle(), 3u);
}

TEST(Machine, SkipEqualsTick) {
  Machine a, b;
  submitWork(a);
  submitWork(b);
  while (a.nextEventCycle() != kNever) a.step();
  while (b.advanceToNextEvent()) {
  }
  EXPECT_GT(a.cycle(), 1000u);
  EXPECT_EQ(a.cycle(), b.cycle());
  EXPECT_EQ(a.stateHash(), b.stateHash());
  EXPECT_EQ(a.trace().hash(), b.trace().hash());
  EXPECT_EQ(a.trace().size(), b.trace().size());
  EXPECT_EQ(a.devices()[0].regs().fence[0], 3u);
  EXPECT_EQ(a.devices()[0].regs().fence[1], 1u);
}

TEST(Machine, SkipEqualsTickWithDriver) {
  Machine a, b;
  a.setDriver(std::make_unique<CopyAtDriver>(777));
  b.setDriver(std::make_unique<CopyAtDriver>(777));
  while (a.nextEventCycle() != kNever) a.step();
  finish(b);
  EXPECT_EQ(a.cycle(), b.cycle());
  EXPECT_EQ(a.stateHash(), b.stateHash());
  EXPECT_EQ(a.trace().hash(), b.trace().hash());
  // The driver ran in the host phase of cycle 777, before the device tick of the same cycle.
  const auto begin = findEvent(b, TraceComp::CommandProcessor, TraceKind::Begin, 9);
  ASSERT_TRUE(begin);
  EXPECT_EQ(begin->cycle, 777u);
  EXPECT_EQ(b.driver()->status(), HostStatus::Finished);
}

TEST(Machine, RunUntilStopsExactly) {
  Machine m;
  m.runUntil(1234);
  EXPECT_EQ(m.cycle(), 1234u);
}

TEST(Machine, RunUntilStopsInsideWork) {
  Machine a, b;
  submitWork(a);
  submitWork(b);
  a.runUntil(1500);
  EXPECT_EQ(a.cycle(), 1500u);
  while (b.cycle() < 1500) b.step();
  EXPECT_EQ(a.stateHash(), b.stateHash());
  EXPECT_EQ(a.trace().hash(), b.trace().hash());
}

TEST(Machine, SaveRestoreCore) {
  Machine m;
  m.setDriver(std::make_unique<CopyAtDriver>(3000));
  submitWork(m);
  m.runUntil(1500);
  const MachineCore core = m.saveCore();
  const auto driver = m.driver()->clone();
  const size_t trace_len = m.trace().size();
  finish(m);
  const uint64_t h1 = m.stateHash(), c1 = m.cycle(), t1 = m.trace().hash();

  m.restoreCore(core);
  m.setDriver(driver->clone());
  m.trace().truncate(trace_len);
  EXPECT_EQ(m.cycle(), 1500u);
  EXPECT_NE(m.stateHash(), h1);
  finish(m);
  EXPECT_EQ(m.stateHash(), h1);
  EXPECT_EQ(m.cycle(), c1);
  EXPECT_EQ(m.trace().hash(), t1);
}

TEST(Machine, StateHashCoversMemoryAndDriver) {
  Machine a, b;
  EXPECT_EQ(a.stateHash(), b.stateHash());
  b.hostMemory().write(b.layout().heap_begin, std::vector<uint8_t>{1});
  EXPECT_NE(a.stateHash(), b.stateHash());
  Machine c;
  c.setDriver(std::make_unique<CopyAtDriver>(5));
  EXPECT_NE(a.stateHash(), c.stateHash());
  // The trace is not part of the state.
  Machine d;
  d.trace().add({.cycle = 0, .device = -1, .comp = TraceComp::HostApi, .lane = 0, .kind = TraceKind::Instant});
  EXPECT_EQ(a.stateHash(), d.stateHash());
}

TEST(Machine, StateHashCoversConfig) {
  Machine base;
  MachineConfig decode;
  decode.device.cp_decode_cycles = 101;
  EXPECT_NE(Machine(decode).stateHash(), base.stateHash());
  MachineConfig ring;
  ring.ring_capacity = 32;
  EXPECT_NE(Machine(ring).stateHash(), base.stateHash());
  MachineConfig args;
  args.max_kernel_args = 30;  // changes the argument block size and so the layout
  EXPECT_NE(Machine(args).stateHash(), base.stateHash());
}

TEST(Machine, IrqServicedNextCycle) {
  Machine m;
  submitPacket(m, 0, 0, copy(1, makeDeviceAddr(0, 0), heapAddr(m, 0), 256));
  // Selected at 0, dispatched at 100, completes at 100 + 1016 = 1116.
  m.runUntil(1117);
  const auto end = findEvent(m, TraceComp::Dma, TraceKind::End, 1);
  ASSERT_TRUE(end);
  EXPECT_EQ(end->cycle, 1116u);
  EXPECT_TRUE(m.devices()[0].regs().irq);
  EXPECT_EQ(m.nextEventCycle(), 1117u);

  m.step();
  EXPECT_FALSE(m.devices()[0].regs().irq);
  const TraceEvent& irq = m.trace().events().back();
  EXPECT_EQ(irq.comp, TraceComp::HostIrq);
  EXPECT_EQ(irq.kind, TraceKind::Instant);
  EXPECT_EQ(irq.cycle, 1117u);
  EXPECT_EQ(irq.device, -1);
  EXPECT_EQ(irq.lane, 0u);
  EXPECT_EQ(irq.name, "irq gpu0");
  EXPECT_EQ(m.nextEventCycle(), kNever);
  EXPECT_EQ(m.runtime().stickyError(0), simSuccess);
}

TEST(Machine, StickyErrorFromHaltedDevice) {
  Machine m;
  const uint64_t end = m.config().device.device_memory_bytes;
  submitPacket(m, 0, 0, copy(1, heapAddr(m, 0), makeDeviceAddr(0, end - 8), 64));
  finish(m);
  EXPECT_EQ(m.devices()[0].regs().status, DeviceStatus::Halted);
  EXPECT_FALSE(m.devices()[0].regs().irq);
  EXPECT_EQ(m.runtime().stickyError(0), simErrorIllegalAddress);
  EXPECT_EQ(m.nextEventCycle(), kNever);
}

TEST(Machine, StickyErrorMapsLaunchFaults) {
  Machine m;
  submitPacket(m, 0, 0, {static_cast<Opcode>(77), 0, 1, {}});
  finish(m);
  EXPECT_EQ(m.runtime().stickyError(0), simErrorLaunchFailure);

  Machine k;
  const std::vector<uint64_t> args = {makeDeviceAddr(0, 0), makeDeviceAddr(0, 4096), 4};
  submitLaunch(k, 0, 0, 1, 99, args, 1);
  finish(k);
  EXPECT_EQ(k.runtime().stickyError(0), simErrorLaunchFailure);
}

TEST(Machine, StickyErrorPerDevice) {
  MachineConfig cfg;
  cfg.num_devices = 2;
  Machine m(cfg);
  ASSERT_EQ(m.devices().size(), 2u);
  EXPECT_EQ(m.devices()[1].id(), 1);
  submitPacket(m, 1, 0, copy(1, heapAddr(m, 0), makeDeviceAddr(0, 0), 64));  // device 0's memory, on device 1
  finish(m);
  EXPECT_EQ(m.runtime().stickyError(0), simSuccess);
  EXPECT_EQ(m.runtime().stickyError(1), simErrorIllegalAddress);
  const TraceEvent& irq = m.trace().events().back();
  EXPECT_EQ(irq.name, "irq gpu1");
  EXPECT_EQ(irq.lane, 1u);
}

TEST(Machine, RunUntilConditionDetectsHang) {
  Machine m;
  EXPECT_FALSE(m.runUntilCondition([](const Machine&) { return false; }));
}

TEST(Machine, RunUntilConditionStopsWhenMet) {
  Machine m;
  submitPacket(m, 0, 0, copy(1, makeDeviceAddr(0, 0), heapAddr(m, 0), 256));
  EXPECT_TRUE(m.runUntilCondition([](const Machine& x) { return x.devices()[0].regs().fence[0] >= 1; }));
  EXPECT_EQ(m.cycle(), 1117u);  // the state at the start of the cycle after the completion
}

}  // namespace
}  // namespace tickrt
