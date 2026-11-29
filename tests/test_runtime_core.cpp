// Proves the core of the Runtime class (runtime/ layer, runtime/runtime.h): device and pinned
// memory, copies and launches written into the rings, the retry when a ring is full, argument
// checks, streams mapped round-robin onto hardware queues (and overlapping only across queues),
// sticky device errors, the trace events of a call and the state hash. The tests call Runtime
// methods directly, not the C API, and run the Machine themselves or with finish()
// (tests/support/finish.h).
// Run only these tests: ./build/tickrt_tests --gtest_filter='RuntimeCore.*'

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "kernels/registry.h"
#include "runtime/host_op.h"
#include "runtime/runtime.h"
#include "runtime/sim_runtime.h"
#include "sim/address.h"
#include "sim/machine.h"
#include "support/finish.h"
#include "trace/trace.h"
#include "util/hash.h"

namespace tickrt {
namespace {

constexpr uint64_t kMiB = 1ull << 20;

uint32_t kernelId(const char* name) { return *KernelRegistry::builtin().find(name); }

uint64_t mallocOk(Machine& m, uint64_t bytes, const char* label = "") {
  uint64_t p = 0;
  EXPECT_EQ(finish(m, [&](HostContext& c) { return m.runtime().malloc(c, bytes, &p, label); }), simSuccess);
  return p;
}

uint64_t mallocHostOk(Machine& m, uint64_t bytes, const char* label = "") {
  uint64_t p = 0;
  EXPECT_EQ(finish(m, [&](HostContext& c) { return m.runtime().mallocHost(c, bytes, &p, label); }), simSuccess);
  return p;
}

int streamOk(Machine& m) {
  int s = -1;
  EXPECT_EQ(finish(m, [&](HostContext& c) { return m.runtime().streamCreate(c, &s); }), simSuccess);
  return s;
}

// Calls op at the current cycle without advancing time.
template <class F>
HostOp now(Machine& m, F op) {
  HostContext ctx = m.hostContext();
  return op(ctx);
}

void drain(Machine& m) {
  while (m.advanceToNextEvent()) {
  }
}

std::optional<TraceEvent> findEvent(const Machine& m, TraceComp comp, TraceKind kind, uint64_t task_id) {
  for (const auto& e : m.trace().events()) {
    if (e.comp == comp && e.kind == kind && e.task_id == task_id) return e;
  }
  return std::nullopt;
}

struct Interval {
  uint64_t begin, end;
};

// The engine interval (Begin to End on Compute or Dma) of a task.
Interval engineInterval(const Machine& m, uint64_t task_id) {
  for (TraceComp comp : {TraceComp::Compute, TraceComp::Dma}) {
    const auto b = findEvent(m, comp, TraceKind::Begin, task_id);
    const auto e = findEvent(m, comp, TraceKind::End, task_id);
    if (b && e) return {b->cycle, e->cycle};
  }
  ADD_FAILURE() << "no engine interval for task " << task_id;
  return {0, 0};
}

void writeFloats(Machine& m, uint64_t host_addr, const std::vector<float>& v) {
  m.hostMemory().write(addrOffset(host_addr),
                       std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(v.data()), v.size() * sizeof(float)));
}

std::vector<float> readFloats(const Machine& m, uint64_t host_addr, size_t n) {
  std::vector<float> v(n);
  m.hostMemory().read(addrOffset(host_addr), std::span<uint8_t>(reinterpret_cast<uint8_t*>(v.data()), n * sizeof(float)));
  return v;
}

TEST(RuntimeCore, MallocAndExhaustion) {
  Machine m;
  Runtime& rt = m.runtime();
  HostContext ctx = m.hostContext();
  uint64_t p = 0;
  const HostOp big = rt.malloc(ctx, 8 * kMiB + 1, &p);
  EXPECT_EQ(big.error, simErrorMemoryAllocation);
  EXPECT_EQ(big.cost_cycles, 500u);
  EXPECT_FALSE(big.retry);

  const HostOp ok = rt.malloc(ctx, 1024, &p, "x");
  ASSERT_EQ(ok.error, simSuccess);
  EXPECT_EQ(ok.cost_cycles, 500u);
  EXPECT_EQ(addrDevice(p), 0);
  ASSERT_EQ(rt.allocations(0).size(), 1u);
  EXPECT_EQ(rt.allocations(0)[0].addr, p);
  EXPECT_EQ(rt.allocations(0)[0].bytes, 1024u);
  EXPECT_EQ(rt.allocations(0)[0].label, "x");

  EXPECT_EQ(rt.malloc(ctx, 0, &p).error, simErrorInvalidValue);
  EXPECT_EQ(rt.malloc(ctx, 64, nullptr).error, simErrorInvalidValue);

  EXPECT_EQ(rt.free(ctx, p).error, simSuccess);
  const HostOp again = rt.free(ctx, p);
  EXPECT_EQ(again.error, simErrorInvalidValue);
  EXPECT_EQ(again.cost_cycles, 500u);
  EXPECT_TRUE(rt.allocations(0).empty());
}

TEST(RuntimeCore, MemcpyRoundTrip) {
  Machine m;
  Runtime& rt = m.runtime();
  const uint64_t h = mallocHostOk(m, 4096);
  const uint64_t r = mallocHostOk(m, 4096);
  const uint64_t d = mallocOk(m, 4096);
  std::vector<float> pattern(1024);
  for (size_t i = 0; i < pattern.size(); ++i) pattern[i] = static_cast<float>(i) * 0.5f - 7.0f;
  writeFloats(m, h, pattern);
  const int s = rt.defaultStream(0);

  const HostOp h2d = now(m, [&](HostContext& c) { return rt.memcpyAsync(c, d, h, 4096, s); });
  EXPECT_EQ(h2d.error, simSuccess);
  EXPECT_EQ(h2d.cost_cycles, 3000u);
  EXPECT_TRUE(h2d.wait.empty());
  m.runUntil(m.cycle() + h2d.cost_cycles);
  ASSERT_EQ(finish(m, [&](HostContext& c) { return rt.memcpyAsync(c, r, d, 4096, s); }), simSuccess);
  const HostOp sync = now(m, [&](HostContext& c) { return rt.streamSynchronize(c, s); });
  EXPECT_EQ(sync.cost_cycles, 500u);
  EXPECT_FALSE(sync.wait.empty());
  ASSERT_EQ(finish(m, [&](HostContext& c) { return rt.streamSynchronize(c, s); }), simSuccess);
  EXPECT_EQ(rt.streamQuery(m.hostContext(), s), simSuccess);
  EXPECT_EQ(readFloats(m, r, pattern.size()), pattern);
}

TEST(RuntimeCore, FreeWaitsForIdleDevice) {
  Machine m;
  Runtime& rt = m.runtime();
  const uint64_t x = mallocOk(m, 4096);
  const int s = streamOk(m);
  const std::vector<uint64_t> args = {x, x, 1024};
  ASSERT_EQ(now(m, [&](HostContext& c) { return rt.launch(c, kernelId("relu"), 4, args, s); }).error, simSuccess);
  EXPECT_EQ(rt.streamQuery(m.hostContext(), s), simErrorNotReady);

  // An invalid pointer fails right away, without waiting.
  const HostOp bad = now(m, [&](HostContext& c) { return rt.free(c, x + 8); });
  EXPECT_EQ(bad.error, simErrorInvalidValue);
  EXPECT_FALSE(bad.retry);

  const HostOp f = now(m, [&](HostContext& c) { return rt.free(c, x); });
  EXPECT_EQ(f.error, simErrorNotReady);
  EXPECT_TRUE(f.retry);
  EXPECT_EQ(f.cost_cycles, 0u);
  EXPECT_FALSE(f.wait.fences.empty());
  EXPECT_EQ(rt.allocations(0).size(), 1u);

  ASSERT_TRUE(m.runUntilCondition([&](const Machine& mm) { return waitSatisfied(mm, f.wait); }));
  const HostOp f2 = now(m, [&](HostContext& c) { return rt.free(c, x); });
  EXPECT_EQ(f2.error, simSuccess);
  EXPECT_FALSE(f2.retry);
  EXPECT_EQ(f2.cost_cycles, 500u);
  EXPECT_TRUE(rt.allocations(0).empty());
}

TEST(RuntimeCore, RingFullRequestsRetry) {
  Machine m;
  Runtime& rt = m.runtime();
  const uint64_t x = mallocOk(m, 4096);
  const int s = streamOk(m);
  const uint32_t q = rt.streams()[static_cast<size_t>(s)].queue;
  HostContext ctx = m.hostContext();
  for (int i = 0; i < 64; ++i) ASSERT_EQ(rt.memsetAsync(ctx, x, 0, 64, s).error, simSuccess) << i;
  const size_t tasks_before = rt.tasks().size();
  const uint64_t trace_before = m.trace().size();
  const HostOp full = rt.memsetAsync(ctx, x, 0, 64, s);
  EXPECT_EQ(full.error, simErrorNotReady);
  EXPECT_TRUE(full.retry);
  EXPECT_EQ(full.cost_cycles, 0u);
  ASSERT_EQ(full.wait.ring_space.size(), 1u);
  EXPECT_EQ(full.wait.ring_space[0].queue, q);
  EXPECT_EQ(full.wait.ring_space[0].slots, 1u);
  EXPECT_EQ(rt.tasks().size(), tasks_before);
  EXPECT_EQ(m.trace().size(), trace_before);
  EXPECT_EQ(rt.wptr(0, q), 64u);
  EXPECT_FALSE(waitSatisfied(m, full.wait));

  ASSERT_TRUE(m.runUntilCondition([&](const Machine& mm) { return waitSatisfied(mm, full.wait); }));
  EXPECT_EQ(now(m, [&](HostContext& c) { return rt.memsetAsync(c, x, 0, 64, s); }).error, simSuccess);
  drain(m);
  EXPECT_EQ(m.devices()[0].regs().fence[q], 65u);
  size_t dma_ends = 0;
  for (const auto& e : m.trace().events()) dma_ends += e.comp == TraceComp::Dma && e.kind == TraceKind::End;
  EXPECT_EQ(dma_ends, 65u);
}

TEST(RuntimeCore, RejectsInvalidPointers) {
  Machine m;
  Runtime& rt = m.runtime();
  const uint64_t d = mallocOk(m, 1024);
  const uint64_t h = mallocHostOk(m, 1024);
  const uint64_t h2 = mallocHostOk(m, 1024);
  const int s = rt.defaultStream(0);
  HostContext ctx = m.hostContext();
  const HostOp bad_tag = rt.memcpyAsync(ctx, 0x1234, h, 64, s);
  EXPECT_EQ(bad_tag.error, simErrorInvalidValue);
  EXPECT_EQ(bad_tag.cost_cycles, 500u);
  EXPECT_EQ(rt.memcpyAsync(ctx, d, 0x1234, 64, s).error, simErrorInvalidValue);
  EXPECT_EQ(rt.memcpyAsync(ctx, h2, h, 64, s).error, simErrorInvalidValue);
  EXPECT_EQ(rt.memcpyAsync(ctx, makeDeviceAddr(0, 8 * kMiB - 32), h, 64, s).error, simErrorInvalidValue);
  EXPECT_EQ(rt.memcpyAsync(ctx, makeDeviceAddr(0, UINT64_MAX >> 8), h, 64, s).error, simErrorInvalidValue);
  EXPECT_EQ(rt.memcpyAsync(ctx, makeDeviceAddr(1, 0), h, 64, s).error, simErrorInvalidValue);
  EXPECT_EQ(rt.memcpyAsync(ctx, d, h, 0, s).error, simErrorInvalidValue);
  EXPECT_EQ(rt.memcpyAsync(ctx, d, h, 64, 99).error, simErrorInvalidResourceHandle);
  EXPECT_EQ(rt.memsetAsync(ctx, makeDeviceAddr(0, 8 * kMiB - 32), 0, 64, s).error, simErrorInvalidValue);
  EXPECT_EQ(rt.memsetAsync(ctx, d, 0, 0, s).error, simErrorInvalidValue);
  EXPECT_TRUE(rt.tasks().empty());
  // D2D inside device memory is fine.
  EXPECT_EQ(rt.memcpyAsync(ctx, d + 512, d, 512, s).error, simSuccess);
}

TEST(RuntimeCore, HostRangeMustBeLivePinned) {
  Machine m;
  Runtime& rt = m.runtime();
  const uint64_t d = mallocOk(m, 8192);
  const uint64_t h = mallocHostOk(m, 4096);
  const int s = rt.defaultStream(0);
  HostContext ctx = m.hostContext();
  EXPECT_EQ(rt.memcpyAsync(ctx, d, makeHostAddr(0), 64, s).error, simErrorInvalidValue);  // ring region
  EXPECT_EQ(rt.memcpyAsync(ctx, d, makeHostAddr(m.layout().args_begin), 64, s).error, simErrorInvalidValue);
  EXPECT_EQ(rt.memcpyAsync(ctx, d, h + 4000, 200, s).error, simErrorInvalidValue);  // crosses the end
  EXPECT_EQ(rt.memcpyAsync(ctx, h + 4000, d, 200, s).error, simErrorInvalidValue);
  EXPECT_EQ(rt.memsetAsync(ctx, h, 0, 64, s).error, simErrorInvalidValue);
  EXPECT_EQ(rt.memcpyAsync(ctx, d, h + 4000, 96, s).error, simSuccess);  // ends exactly at the end
  EXPECT_TRUE(rt.isPinnedRange(h, 4096));
  EXPECT_FALSE(rt.isPinnedRange(h, 4097));
  ASSERT_EQ(finish(m, [&](HostContext& c) { return rt.freeHost(c, h); }), simSuccess);
  HostContext later = m.hostContext();
  EXPECT_EQ(rt.memcpyAsync(later, d, h, 64, s).error, simErrorInvalidValue);
  EXPECT_FALSE(rt.isPinnedRange(h, 1));
  EXPECT_EQ(rt.freeHost(later, h).error, simErrorInvalidValue);
}

TEST(RuntimeCore, LaunchValidation) {
  Machine m;
  Runtime& rt = m.runtime();
  const uint64_t x = mallocOk(m, 4096);
  const int s = rt.defaultStream(0);
  HostContext ctx = m.hostContext();
  const std::vector<uint64_t> three = {x, x, 1024};
  const std::vector<uint64_t> two = {x, x};
  const HostOp unknown = rt.launch(ctx, 99, 4, three, s);
  EXPECT_EQ(unknown.error, simErrorInvalidValue);
  EXPECT_EQ(unknown.cost_cycles, 500u);
  EXPECT_EQ(rt.launch(ctx, kernelId("relu"), 4, two, s).error, simErrorInvalidValue);
  EXPECT_EQ(rt.launch(ctx, kernelId("relu"), 0, three, s).error, simErrorInvalidValue);
  EXPECT_EQ(rt.launch(ctx, kernelId("relu"), 4, three, 42).error, simErrorInvalidResourceHandle);
  EXPECT_TRUE(rt.tasks().empty());
  EXPECT_EQ(m.devices()[0].regs().doorbell[0], 0u);

  const HostOp ok = rt.launch(ctx, kernelId("relu"), 4, three, s);
  EXPECT_EQ(ok.error, simSuccess);
  EXPECT_EQ(ok.cost_cycles, 3000u);
  ASSERT_EQ(rt.tasks().size(), 1u);
  EXPECT_EQ(rt.tasks()[0].name, "relu");
  EXPECT_EQ(rt.tasks()[0].opcode, Opcode::Launch);
}

TEST(RuntimeCore, TraceSequence) {
  Machine m;
  Runtime& rt = m.runtime();
  auto issue = [&](auto op) {
    HostContext ctx = m.hostContext();
    const HostOp r = op(ctx);
    EXPECT_EQ(r.error, simSuccess);
    m.runUntil(m.cycle() + r.cost_cycles);
    return r;
  };
  uint64_t d = 0, h = 0;
  int s = -1;
  issue([&](HostContext& c) { return rt.malloc(c, 65536, &d, "d"); });
  issue([&](HostContext& c) { return rt.mallocHost(c, 65536, &h, "h"); });
  issue([&](HostContext& c) { return rt.streamCreate(c, &s); });
  issue([&](HostContext& c) { return rt.memcpyAsync(c, d, h, 65536, s); });
  const HostOp sync = issue([&](HostContext& c) { return rt.streamSynchronize(c, s); });
  ASSERT_TRUE(m.runUntilCondition([&](const Machine& mm) { return waitSatisfied(mm, sync.wait); }));
  drain(m);

  using Row = std::tuple<TraceComp, TraceKind, std::string>;
  std::vector<Row> got;
  for (const auto& e : m.trace().events()) got.emplace_back(e.comp, e.kind, e.name);
  const std::vector<Row> want = {
      {TraceComp::Alloc, TraceKind::Instant, "alloc d 65536B"},
      {TraceComp::Alloc, TraceKind::Instant, "alloc h 65536B"},
      {TraceComp::Ring, TraceKind::Instant, "H2D 65536B"},
      {TraceComp::Mmio, TraceKind::Instant, "doorbell"},
      {TraceComp::CommandProcessor, TraceKind::Begin, "H2D 65536B"},
      {TraceComp::CommandProcessor, TraceKind::End, "H2D 65536B"},
      {TraceComp::Dma, TraceKind::Begin, "H2D 65536B"},
      {TraceComp::Dma, TraceKind::End, "H2D 65536B"},
      {TraceComp::Regs, TraceKind::Instant, "fence 1"},
      {TraceComp::HostIrq, TraceKind::Instant, "irq gpu0"},
  };
  EXPECT_EQ(got, want);

  const auto& ev = m.trace().events();
  ASSERT_EQ(ev.size(), want.size());
  EXPECT_EQ(ev[0].device, 0);
  EXPECT_EQ(ev[1].device, -1);
  EXPECT_EQ(ev[2].stream_id, s);
  EXPECT_EQ(ev[2].lane, 1u);
  EXPECT_EQ(ev[2].device, 0);
  EXPECT_EQ(ev[2].task_id, rt.tasks()[0].id);
  EXPECT_EQ(ev[2].cycle, 1500u);
  EXPECT_EQ(ev[3].stream_id, s);
  EXPECT_EQ(ev[3].lane, 1u);
  ASSERT_EQ(rt.tasks().size(), 1u);
  EXPECT_EQ(rt.tasks()[0].stream, s);
  EXPECT_EQ(rt.tasks()[0].queue_seq, 1u);
  EXPECT_EQ(rt.tasks()[0].submit_cycle, 1500u);
  EXPECT_TRUE(rt.taskCompleted(m.hostContext(), rt.tasks()[0]));
}

TEST(RuntimeCore, StreamsRoundRobinQueues) {
  Machine m;
  Runtime& rt = m.runtime();
  std::vector<uint32_t> queues;
  for (int i = 0; i < 4; ++i) {
    const int s = streamOk(m);
    EXPECT_EQ(s, 1 + i);
    queues.push_back(rt.streams()[static_cast<size_t>(s)].queue);
  }
  EXPECT_EQ(queues, (std::vector<uint32_t>{1, 2, 3, 0}));
  EXPECT_EQ(rt.defaultStream(0), 0);
  EXPECT_TRUE(rt.streams()[0].legacy_default);
  EXPECT_EQ(rt.streams()[0].queue, 0u);
  EXPECT_FALSE(rt.streams()[1].legacy_default);

  ASSERT_EQ(finish(m, [&](HostContext& c) { return rt.streamDestroy(c, 2); }), simSuccess);
  EXPECT_FALSE(rt.streams()[2].alive);
  HostContext ctx = m.hostContext();
  EXPECT_EQ(rt.streamDestroy(ctx, 2).error, simErrorInvalidResourceHandle);
  EXPECT_EQ(rt.streamSynchronize(ctx, 2).error, simErrorInvalidResourceHandle);
  EXPECT_EQ(rt.streamQuery(ctx, 2), simErrorInvalidResourceHandle);
  EXPECT_EQ(rt.streamCreate(ctx, nullptr).error, simErrorInvalidValue);
}

TEST(RuntimeCore, StreamsOverlap) {
  Machine m;
  Runtime& rt = m.runtime();
  const uint64_t h = mallocHostOk(m, 65536);
  const uint64_t d = mallocOk(m, 65536);
  const uint64_t x = mallocOk(m, 4096);
  const int s1 = streamOk(m), s2 = streamOk(m);
  const std::vector<uint64_t> args = {x, x, 1024};
  HostContext ctx = m.hostContext();
  ASSERT_EQ(rt.memcpyAsync(ctx, d, h, 65536, s1).error, simSuccess);
  ASSERT_EQ(rt.launch(ctx, kernelId("relu"), 4, args, s2).error, simSuccess);
  drain(m);
  const Interval copy = engineInterval(m, rt.tasks()[0].id);
  const Interval relu = engineInterval(m, rt.tasks()[1].id);
  EXPECT_LT(relu.begin, copy.end);
}

TEST(RuntimeCore, SameStreamNeverOverlaps) {
  Machine m;
  Runtime& rt = m.runtime();
  const uint64_t h = mallocHostOk(m, 4096);
  const uint64_t d = mallocOk(m, 4096);
  const int s = streamOk(m);
  const std::vector<uint64_t> args = {d, d, 1024};
  HostContext ctx = m.hostContext();
  ASSERT_EQ(rt.memcpyAsync(ctx, d, h, 4096, s).error, simSuccess);
  ASSERT_EQ(rt.launch(ctx, kernelId("relu"), 4, args, s).error, simSuccess);
  ASSERT_EQ(rt.memcpyAsync(ctx, h, d, 4096, s).error, simSuccess);
  drain(m);
  ASSERT_EQ(rt.tasks().size(), 3u);
  EXPECT_EQ(rt.tasks()[0].name, "H2D 4096B");
  EXPECT_EQ(rt.tasks()[2].name, "D2H 4096B");
  const Interval a = engineInterval(m, rt.tasks()[0].id);
  const Interval b = engineInterval(m, rt.tasks()[1].id);
  const Interval c = engineInterval(m, rt.tasks()[2].id);
  EXPECT_LT(a.end, b.begin);
  EXPECT_LT(b.end, c.begin);
}

TEST(RuntimeCore, StickyErrorAfterIllegalAddress) {
  Machine m;
  Runtime& rt = m.runtime();
  const uint64_t x = mallocOk(m, 4096);
  const std::vector<uint64_t> args = {makeDeviceAddr(0, 8 * kMiB - 4), x, 1024};
  ASSERT_EQ(now(m, [&](HostContext& c) { return rt.launch(c, kernelId("relu"), 4, args, rt.defaultStream(0)); }).error,
            simSuccess);
  const HostOp sync = now(m, [&](HostContext& c) { return rt.deviceSynchronize(c); });
  EXPECT_EQ(sync.error, simSuccess);
  EXPECT_FALSE(sync.wait.empty());
  m.runUntil(m.cycle() + sync.cost_cycles);
  ASSERT_TRUE(m.runUntilCondition([&](const Machine& mm) { return waitSatisfied(mm, sync.wait); }));
  EXPECT_EQ(rt.errorAfterWait(m.hostContext(), sync.wait), simErrorIllegalAddress);

  uint64_t p = 0;
  const HostOp later = now(m, [&](HostContext& c) { return rt.malloc(c, 64, &p); });
  EXPECT_EQ(later.error, simErrorIllegalAddress);
  EXPECT_EQ(later.cost_cycles, 500u);
  EXPECT_EQ(finish(m, [&](HostContext& c) { return rt.malloc(c, 64, &p); }), simErrorIllegalAddress);
  EXPECT_EQ(rt.streamQuery(m.hostContext(), rt.defaultStream(0)), simErrorIllegalAddress);
}

TEST(RuntimeCore, DeviceErrorSeenBeforeInterrupt) {
  Machine m;
  Runtime& rt = m.runtime();
  const uint64_t x = mallocOk(m, 4096);
  const std::vector<uint64_t> args = {makeDeviceAddr(0, 8 * kMiB - 4), x, 1024};
  ASSERT_EQ(now(m, [&](HostContext& c) { return rt.launch(c, kernelId("relu"), 4, args, rt.defaultStream(0)); }).error,
            simSuccess);
  ASSERT_TRUE(m.runUntilCondition(
      [](const Machine& mm) { return mm.devices()[0].regs().status == DeviceStatus::Halted; }));
  EXPECT_TRUE(m.devices()[0].regs().irq);  // not serviced yet
  EXPECT_EQ(rt.stickyError(0), simSuccess);
  EXPECT_EQ(rt.deviceError(m.hostContext(), 0), simErrorIllegalAddress);
  EXPECT_EQ(rt.deviceError(m.hostContext(), 5), simErrorInvalidDevice);
}

TEST(RuntimeCore, FreeHostReportsFaultOnAnyDevice) {
  MachineConfig cfg;
  cfg.num_devices = 2;
  Machine m(cfg);
  Runtime& rt = m.runtime();
  const uint64_t h = mallocHostOk(m, 4096);
  ASSERT_EQ(rt.setDevice(1), simSuccess);
  const uint64_t x = mallocOk(m, 4096);
  const int s = streamOk(m);  // device 1, queue 1
  // A faulting launch followed by more work leaves device 1 Halted with incomplete tasks.
  const std::vector<uint64_t> args = {makeDeviceAddr(1, 8 * kMiB - 4), x, 1024};
  ASSERT_EQ(now(m, [&](HostContext& c) { return rt.launch(c, kernelId("relu"), 4, args, s); }).error, simSuccess);
  ASSERT_EQ(now(m, [&](HostContext& c) { return rt.memsetAsync(c, x, 0, 64, s); }).error, simSuccess);
  ASSERT_TRUE(m.runUntilCondition(
      [](const Machine& mm) { return mm.devices()[1].regs().status == DeviceStatus::Halted; }));
  ASSERT_EQ(rt.setDevice(0), simSuccess);
  const HostOp f = now(m, [&](HostContext& c) { return rt.freeHost(c, h); });
  EXPECT_FALSE(f.retry);
  EXPECT_EQ(f.error, simErrorIllegalAddress);
  EXPECT_EQ(finish(m, [&](HostContext& c) { return rt.freeHost(c, h); }), simErrorIllegalAddress);
}

TEST(RuntimeCore, Devices) {
  MachineConfig cfg;
  cfg.num_devices = 2;
  Machine m(cfg);
  Runtime& rt = m.runtime();
  EXPECT_EQ(rt.deviceCount(), 2);
  EXPECT_EQ(rt.currentDevice(), 0);
  EXPECT_EQ(rt.setDevice(2), simErrorInvalidDevice);
  EXPECT_EQ(rt.setDevice(-1), simErrorInvalidDevice);
  EXPECT_EQ(rt.setDevice(1), simSuccess);
  EXPECT_EQ(rt.currentDevice(), 1);
  EXPECT_EQ(rt.defaultStream(1), 1);
  const uint64_t p = mallocOk(m, 64);
  EXPECT_EQ(addrDevice(p), 1);
  const int s = streamOk(m);
  EXPECT_EQ(s, 2);  // created streams start at num_devices
  EXPECT_EQ(rt.streams()[static_cast<size_t>(s)].device, 1);
  EXPECT_EQ(rt.allocations(1).size(), 1u);
  EXPECT_TRUE(rt.allocations(0).empty());
  // A device-0 address on a device-1 stream is rejected.
  const uint64_t h = mallocHostOk(m, 64);
  EXPECT_EQ(now(m, [&](HostContext& c) { return rt.memcpyAsync(c, makeDeviceAddr(0, 0), h, 64, s); }).error,
            simErrorInvalidValue);
}

TEST(RuntimeCore, HashCoversRuntimeState) {
  MachineConfig cfg;
  cfg.num_devices = 2;
  Machine m(cfg);
  Runtime& rt = m.runtime();
  auto hashOf = [](const Runtime& r) {
    Fnv1a h;
    r.hashInto(h);
    return h.value();
  };
  std::vector<uint64_t> hashes = {hashOf(rt)};
  const Runtime copy = rt;  // the runtime is a copyable value
  EXPECT_EQ(hashOf(copy), hashes[0]);

  HostContext ctx = m.hostContext();
  uint64_t d = 0, h = 0;
  int s = -1;
  ASSERT_EQ(rt.malloc(ctx, 64, &d).error, simSuccess);
  hashes.push_back(hashOf(rt));
  ASSERT_EQ(rt.mallocHost(ctx, 64, &h, "h").error, simSuccess);
  hashes.push_back(hashOf(rt));
  ASSERT_EQ(rt.streamCreate(ctx, &s).error, simSuccess);
  hashes.push_back(hashOf(rt));
  ASSERT_EQ(rt.memsetAsync(ctx, d, 1, 64, s).error, simSuccess);
  hashes.push_back(hashOf(rt));
  ASSERT_EQ(rt.setDevice(1), simSuccess);
  hashes.push_back(hashOf(rt));
  ASSERT_EQ(rt.streamDestroy(ctx, s).error, simSuccess);
  hashes.push_back(hashOf(rt));
  for (size_t i = 1; i < hashes.size(); ++i) EXPECT_NE(hashes[i], hashes[i - 1]) << i;
  EXPECT_NE(hashOf(copy), hashOf(rt));
}

}  // namespace
}  // namespace tickrt
