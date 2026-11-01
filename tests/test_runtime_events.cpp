// Proves events and the legacy default stream (runtime/ layer, runtime/runtime.h): record and
// wait order work across streams on the device, query and synchronize, exact elapsed times,
// semaphore slots (exhaustion, moving to a fresh slot, no reuse while a packet is pending), the
// implicit waits of the default stream, and that a batch that must retry changes nothing. The
// tests call Runtime methods directly, not the C API, and run the Machine themselves or with
// finish() (tests/support/finish.h).
// Run only these tests: ./build/tickrt_tests --gtest_filter='RuntimeEvents.*'

#include <gtest/gtest.h>

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "hw/packet.h"
#include "kernels/reference.h"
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

uint32_t kernelId(const char* name) { return *KernelRegistry::builtin().find(name); }

uint64_t mallocOk(Machine& m, uint64_t bytes) {
  uint64_t p = 0;
  EXPECT_EQ(finish(m, [&](HostContext& c) { return m.runtime().malloc(c, bytes, &p); }), simSuccess);
  return p;
}

uint64_t mallocHostOk(Machine& m, uint64_t bytes) {
  uint64_t p = 0;
  EXPECT_EQ(finish(m, [&](HostContext& c) { return m.runtime().mallocHost(c, bytes, &p); }), simSuccess);
  return p;
}

int streamOk(Machine& m) {
  int s = -1;
  EXPECT_EQ(finish(m, [&](HostContext& c) { return m.runtime().streamCreate(c, &s); }), simSuccess);
  return s;
}

int eventOk(Machine& m) {
  int e = -1;
  EXPECT_EQ(finish(m, [&](HostContext& c) { return m.runtime().eventCreate(c, &e); }), simSuccess);
  return e;
}

const EventRec& eventRec(const Runtime& rt, int e) { return rt.events()[static_cast<size_t>(e - 1)]; }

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

// The TaskRec of the n-th task named `name` (0-based).
const TaskRec& taskNamed(const Runtime& rt, const std::string& name, size_t n = 0) {
  for (const auto& t : rt.tasks()) {
    if (t.name == name && n-- == 0) return t;
  }
  static const TaskRec none{};
  ADD_FAILURE() << "no task named " << name;
  return none;
}

size_t countTasks(const Runtime& rt, const std::string& name) {
  size_t n = 0;
  for (const auto& t : rt.tasks()) n += t.name == name;
  return n;
}

uint64_t beginOf(const Machine& m, uint64_t task) {
  for (TraceComp c : {TraceComp::Compute, TraceComp::Dma}) {
    if (const auto e = findEvent(m, c, TraceKind::Begin, task)) return e->cycle;
  }
  ADD_FAILURE() << "no Begin for task " << task;
  return 0;
}

uint64_t endOf(const Machine& m, uint64_t task) {
  for (TraceComp c : {TraceComp::Compute, TraceComp::Dma}) {
    if (const auto e = findEvent(m, c, TraceKind::End, task)) return e->cycle;
  }
  ADD_FAILURE() << "no End for task " << task;
  return 0;
}

std::vector<float> deviceFloats(const Machine& m, uint64_t addr, size_t n) {
  std::vector<float> v(n);
  m.devices()[static_cast<size_t>(addrDevice(addr))].memory().read(
      addrOffset(addr), std::span<uint8_t>(reinterpret_cast<uint8_t*>(v.data()), n * sizeof(float)));
  return v;
}

// 128 x 128 x 128 matmul buffers.
struct Matmul {
  uint64_t a, b, c;
  std::vector<uint64_t> args() const { return {a, b, c, 128, 128, 128}; }
};

Matmul matmulBuffers(Machine& m) { return {mallocOk(m, 65536), mallocOk(m, 65536), mallocOk(m, 65536)}; }

// Host pattern of n floats with negative and positive values, copied into a pinned buffer.
uint64_t pinnedPattern(Machine& m, size_t n, std::vector<float>* values) {
  const uint64_t h = mallocHostOk(m, n * sizeof(float));
  values->resize(n);
  for (size_t i = 0; i < n; ++i) (*values)[i] = static_cast<float>(i % 17) - 5.0f;
  m.hostMemory().write(addrOffset(h), std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(values->data()),
                                                                 n * sizeof(float)));
  return h;
}

void runCrossStream(bool with_wait) {
  Machine m;
  Runtime& rt = m.runtime();
  constexpr size_t n = 16384;
  std::vector<float> values;
  const uint64_t h = pinnedPattern(m, n, &values);
  const uint64_t d = mallocOk(m, n * 4), out = mallocOk(m, n * 4);
  const int s1 = streamOk(m), s2 = streamOk(m);
  const int e = eventOk(m);
  const std::vector<uint64_t> args = {d, out, n};
  HostContext ctx = m.hostContext();
  ASSERT_EQ(rt.memcpyAsync(ctx, d, h, n * 4, s1).error, simSuccess);
  const HostOp rec = rt.eventRecord(ctx, e, s1);
  ASSERT_EQ(rec.error, simSuccess);
  EXPECT_EQ(rec.cost_cycles, 500u);
  if (with_wait) {
    const HostOp w = rt.streamWaitEvent(ctx, s2, e);
    ASSERT_EQ(w.error, simSuccess);
    EXPECT_EQ(w.cost_cycles, 500u);
  }
  ASSERT_EQ(rt.launch(ctx, kernelId("relu"), 64, args, s2).error, simSuccess);
  drain(m);
  const uint64_t copy = taskNamed(rt, "H2D 65536B").id, relu = taskNamed(rt, "relu").id;
  if (with_wait) {
    EXPECT_GE(beginOf(m, relu), endOf(m, copy));
    EXPECT_EQ(deviceFloats(m, out, n), ref::relu(values));
    EXPECT_EQ(countTasks(rt, "wait event " + std::to_string(e)), 1u);
  } else {
    EXPECT_LT(beginOf(m, relu), endOf(m, copy));
    EXPECT_EQ(deviceFloats(m, out, n), std::vector<float>(n, 0.0f));
  }
}

TEST(RuntimeEvents, RecordWaitOrdersAcrossStreams) { runCrossStream(true); }

TEST(RuntimeEvents, WithoutWaitKernelSeesStaleData) { runCrossStream(false); }

TEST(RuntimeEvents, QueryAndSynchronize) {
  Machine m;
  Runtime& rt = m.runtime();
  const Matmul mm = matmulBuffers(m);
  const int s = streamOk(m);
  const int e = eventOk(m);
  // Never recorded: complete, and waits succeed without doing anything.
  EXPECT_EQ(rt.eventQuery(m.hostContext(), e), simSuccess);
  HostContext ctx = m.hostContext();
  const HostOp sync0 = rt.eventSynchronize(ctx, e);
  EXPECT_EQ(sync0.error, simSuccess);
  EXPECT_TRUE(sync0.wait.empty());
  EXPECT_EQ(rt.streamWaitEvent(ctx, s, e).error, simSuccess);
  EXPECT_TRUE(rt.tasks().empty());

  ASSERT_EQ(rt.launch(ctx, kernelId("matmul"), 64, mm.args(), s).error, simSuccess);
  ASSERT_EQ(rt.eventRecord(ctx, e, s).error, simSuccess);
  EXPECT_EQ(rt.eventQuery(m.hostContext(), e), simErrorNotReady);
  const HostOp sync = rt.eventSynchronize(ctx, e);
  EXPECT_EQ(sync.cost_cycles, 500u);
  ASSERT_EQ(sync.wait.sems.size(), 1u);
  EXPECT_EQ(sync.wait.sems[0].value, 1u);
  ASSERT_EQ(finish(m, [&](HostContext& c) { return rt.eventSynchronize(c, e); }), simSuccess);
  EXPECT_EQ(rt.eventQuery(m.hostContext(), e), simSuccess);
  EXPECT_EQ(taskNamed(rt, "record event " + std::to_string(e)).opcode, Opcode::Signal);
}

TEST(RuntimeEvents, ElapsedTimeExact) {
  Machine m;
  Runtime& rt = m.runtime();
  const uint64_t out = mallocOk(m, 4096);
  const int s1 = streamOk(m);
  const int start = eventOk(m), end = eventOk(m);
  const std::vector<uint64_t> args = {out, 1024, packFloat(1.0f)};
  HostContext ctx = m.hostContext();
  const uint64_t t0 = m.cycle();
  float ms = -1;
  EXPECT_EQ(rt.eventElapsedMs(ctx, start, end, &ms), simErrorInvalidResourceHandle);  // never recorded
  ASSERT_EQ(rt.eventRecord(ctx, start, s1).error, simSuccess);
  ASSERT_EQ(rt.launch(ctx, kernelId("fill"), 4, args, s1).error, simSuccess);
  ASSERT_EQ(rt.eventRecord(ctx, end, s1).error, simSuccess);
  EXPECT_EQ(rt.eventElapsedMs(ctx, start, end, &ms), simErrorNotReady);
  EXPECT_EQ(rt.eventElapsedMs(ctx, start, end, nullptr), simErrorInvalidValue);
  drain(m);
  const uint32_t start_sem = eventRec(rt, start).sem, end_sem = eventRec(rt, end).sem;
  EXPECT_EQ(m.devices()[0].regs().sem_timestamp[start_sem], t0 + 100);
  EXPECT_EQ(m.devices()[0].regs().sem_timestamp[end_sem], t0 + 2404);
  ASSERT_EQ(rt.eventElapsedMs(m.hostContext(), start, end, &ms), simSuccess);
  EXPECT_NEAR(ms, 0.002304f, 1e-9);
}

TEST(RuntimeEvents, LegacyDefaultStreamSerializes) {
  Machine m;
  Runtime& rt = m.runtime();
  const Matmul mm = matmulBuffers(m);
  const uint64_t x = mallocOk(m, 4096);
  const int s1 = streamOk(m), s2 = streamOk(m);
  const std::vector<uint64_t> relu_args = {x, x, 1024};
  HostContext ctx = m.hostContext();
  ASSERT_EQ(rt.launch(ctx, kernelId("matmul"), 64, mm.args(), s1).error, simSuccess);
  ASSERT_EQ(rt.memsetAsync(ctx, x, 0, 4096, rt.defaultStream(0)).error, simSuccess);
  ASSERT_EQ(rt.launch(ctx, kernelId("relu"), 4, relu_args, s2).error, simSuccess);
  // The memset waits for queue 1; the relu waits for the memset on queue 0.
  EXPECT_EQ(countTasks(rt, "implicit wait"), 2u);
  EXPECT_EQ(taskNamed(rt, "implicit wait", 0).queue, 0u);
  EXPECT_EQ(taskNamed(rt, "implicit wait", 1).queue, 2u);
  EXPECT_EQ(rt.legacyWaited(0, 1), 1u);
  EXPECT_EQ(rt.legacyBarrier(0), 2u);  // the memset's seq on queue 0
  EXPECT_EQ(rt.streams()[static_cast<size_t>(s2)].synced_barrier, 2u);
  drain(m);
  const uint64_t matmul = taskNamed(rt, "matmul").id, memset = taskNamed(rt, "memset 4096B").id,
                 relu = taskNamed(rt, "relu").id;
  EXPECT_GE(beginOf(m, memset), endOf(m, matmul));
  EXPECT_GE(beginOf(m, relu), endOf(m, memset));

  // Once everything completed, no more implicit waits are needed.
  HostContext later = m.hostContext();
  ASSERT_EQ(rt.memsetAsync(later, x, 0, 4096, rt.defaultStream(0)).error, simSuccess);
  ASSERT_EQ(rt.launch(later, kernelId("relu"), 4, relu_args, s1).error, simSuccess);
  EXPECT_EQ(countTasks(rt, "implicit wait"), 3u);  // s1 still has to order itself after the new memset
}

TEST(RuntimeEvents, InvalidHandles) {
  Machine m;
  Runtime& rt = m.runtime();
  const int s = streamOk(m);
  const int e = eventOk(m);
  ASSERT_EQ(finish(m, [&](HostContext& c) { return rt.eventDestroy(c, e); }), simSuccess);
  HostContext ctx = m.hostContext();
  EXPECT_EQ(rt.eventRecord(ctx, e, s).error, simErrorInvalidResourceHandle);
  EXPECT_EQ(rt.eventDestroy(ctx, e).error, simErrorInvalidResourceHandle);
  EXPECT_EQ(rt.streamWaitEvent(ctx, s, e).error, simErrorInvalidResourceHandle);
  EXPECT_EQ(rt.eventSynchronize(ctx, e).error, simErrorInvalidResourceHandle);
  EXPECT_EQ(rt.eventQuery(ctx, e), simErrorInvalidResourceHandle);
  EXPECT_EQ(rt.eventQuery(ctx, 0), simErrorInvalidResourceHandle);
  EXPECT_EQ(rt.eventQuery(ctx, 77), simErrorInvalidResourceHandle);
  float ms = 0;
  EXPECT_EQ(rt.eventElapsedMs(ctx, e, e, &ms), simErrorInvalidResourceHandle);
  const int e2 = eventOk(m);
  HostContext ctx2 = m.hostContext();
  EXPECT_EQ(rt.eventRecord(ctx2, e2, 99).error, simErrorInvalidResourceHandle);
  EXPECT_EQ(rt.streamWaitEvent(ctx2, 99, e2).error, simErrorInvalidResourceHandle);
  const HostOp bad = rt.streamDestroy(ctx2, rt.defaultStream(0));
  EXPECT_EQ(bad.error, simErrorInvalidResourceHandle);
  EXPECT_EQ(bad.cost_cycles, 500u);
  EXPECT_EQ(rt.eventCreate(ctx2, nullptr).error, simErrorInvalidValue);
}

TEST(RuntimeEvents, EventAndStreamMustShareADevice) {
  MachineConfig cfg;
  cfg.num_devices = 2;
  Machine m(cfg);
  Runtime& rt = m.runtime();
  const int e = eventOk(m);  // device 0
  ASSERT_EQ(rt.setDevice(1), simSuccess);
  const int s = streamOk(m);  // device 1
  HostContext ctx = m.hostContext();
  EXPECT_EQ(rt.eventRecord(ctx, e, s).error, simErrorInvalidResourceHandle);
  EXPECT_EQ(rt.streamWaitEvent(ctx, s, e).error, simErrorInvalidResourceHandle);
  EXPECT_EQ(eventRec(rt, e).device, 0);
}

TEST(RuntimeEvents, SemaphoreExhaustion) {
  Machine m;
  Runtime& rt = m.runtime();
  HostContext ctx = m.hostContext();
  int e = 0;
  for (int i = 0; i < 256; ++i) {
    ASSERT_EQ(rt.eventCreate(ctx, &e).error, simSuccess) << i;
    EXPECT_EQ(e, i + 1);
    EXPECT_EQ(eventRec(rt, e).sem, static_cast<uint32_t>(i));
  }
  const HostOp full = rt.eventCreate(ctx, &e);
  EXPECT_EQ(full.error, simErrorMemoryAllocation);
  EXPECT_EQ(full.cost_cycles, 500u);
  EXPECT_EQ(rt.events().size(), 256u);
  // Destroying an event that was never recorded frees its slot at once.
  ASSERT_EQ(rt.eventDestroy(ctx, 10).error, simSuccess);
  ASSERT_EQ(rt.eventCreate(ctx, &e).error, simSuccess);
  EXPECT_EQ(e, 257);
  EXPECT_EQ(eventRec(rt, e).sem, 9u);
}

TEST(RuntimeEvents, ReRecordOnAnotherQueue) {
  Machine m;
  Runtime& rt = m.runtime();
  const Matmul mm = matmulBuffers(m);
  const uint64_t x = mallocOk(m, 4096);
  const int s1 = streamOk(m), s2 = streamOk(m), s3 = streamOk(m);
  const int e = eventOk(m);
  HostContext ctx = m.hostContext();
  ASSERT_EQ(rt.launch(ctx, kernelId("matmul"), 64, mm.args(), s1).error, simSuccess);
  ASSERT_EQ(rt.eventRecord(ctx, e, s1).error, simSuccess);
  const uint32_t first_sem = eventRec(rt, e).sem;
  EXPECT_EQ(eventRec(rt, e).value, 1u);
  ASSERT_EQ(rt.streamWaitEvent(ctx, s3, e).error, simSuccess);
  ASSERT_EQ(rt.memsetAsync(ctx, x, 0, 4096, s3).error, simSuccess);

  ASSERT_EQ(rt.eventRecord(ctx, e, s2).error, simSuccess);
  const EventRec moved = eventRec(rt, e);
  EXPECT_NE(moved.sem, first_sem);
  EXPECT_EQ(moved.record_queue, rt.streams()[static_cast<size_t>(s2)].queue);
  EXPECT_EQ(rt.semSlots(0)[first_sem].owner_event, 0);
  EXPECT_EQ(rt.semSlots(0)[moved.sem].owner_event, e);
  EXPECT_FALSE(rt.semSlots(0)[first_sem].refs.empty());  // the pending Signal and Wait keep it busy

  const TaskRec second = taskNamed(rt, "record event " + std::to_string(e), 1);
  ASSERT_TRUE(m.runUntilCondition(
      [&](const Machine& mm2) { return mm2.devices()[0].regs().fence[second.queue] >= second.queue_seq; }));
  const uint64_t matmul = taskNamed(rt, "matmul").id;
  EXPECT_FALSE(findEvent(m, TraceComp::Compute, TraceKind::End, matmul).has_value());  // still running
  EXPECT_EQ(rt.eventQuery(m.hostContext(), e), simSuccess);
  drain(m);
  EXPECT_GE(beginOf(m, taskNamed(rt, "memset 4096B").id), endOf(m, matmul));

  // Re-recording on the same queue keeps the slot.
  HostContext later = m.hostContext();
  ASSERT_EQ(rt.eventRecord(later, e, s2).error, simSuccess);
  EXPECT_EQ(eventRec(rt, e).sem, moved.sem);
  EXPECT_EQ(eventRec(rt, e).value, 2u);
}

TEST(RuntimeEvents, DestroyedSlotNotReusedWhilePending) {
  Machine m;
  Runtime& rt = m.runtime();
  const Matmul mm = matmulBuffers(m);
  const int s1 = streamOk(m);
  HostContext ctx = m.hostContext();
  std::vector<int> events;
  for (int i = 0; i < 256; ++i) {
    int e = 0;
    ASSERT_EQ(rt.eventCreate(ctx, &e).error, simSuccess);
    events.push_back(e);
  }
  const int e0 = events[0];
  const uint32_t sem0 = eventRec(rt, e0).sem;
  ASSERT_EQ(rt.launch(ctx, kernelId("matmul"), 64, mm.args(), s1).error, simSuccess);
  ASSERT_EQ(rt.eventRecord(ctx, e0, s1).error, simSuccess);
  ASSERT_EQ(rt.eventDestroy(ctx, e0).error, simSuccess);
  EXPECT_EQ(rt.semSlots(0)[sem0].owner_event, 0);
  int e = 0;
  EXPECT_EQ(rt.eventCreate(ctx, &e).error, simErrorMemoryAllocation);

  ASSERT_EQ(finish(m, [&](HostContext& c) { return rt.deviceSynchronize(c); }), simSuccess);
  HostContext later = m.hostContext();
  ASSERT_EQ(rt.eventCreate(later, &e).error, simSuccess);
  EXPECT_EQ(eventRec(rt, e).sem, sem0);
  EXPECT_EQ(rt.semSlots(0)[sem0].owner_event, e);
  EXPECT_TRUE(rt.semSlots(0)[sem0].refs.empty());  // pruned when the slot was taken
  // Slots are never reset: the new owner keeps counting from the old value.
  EXPECT_EQ(rt.semSlots(0)[sem0].issued, 1u);
  ASSERT_EQ(rt.eventRecord(later, e, s1).error, simSuccess);
  EXPECT_EQ(eventRec(rt, e).value, 2u);
}

TEST(RuntimeEvents, RecordRetryIsAtomic) {
  Machine m;
  Runtime& rt = m.runtime();
  const uint64_t x = mallocOk(m, 4096);
  const int s1 = streamOk(m);
  const int e = eventOk(m);
  HostContext ctx = m.hostContext();
  for (int i = 0; i < 64; ++i) ASSERT_EQ(rt.memsetAsync(ctx, x, 0, 64, s1).error, simSuccess);
  const uint32_t sem = eventRec(rt, e).sem;
  Fnv1a before;
  rt.hashInto(before);
  const HostOp r = rt.eventRecord(ctx, e, s1);
  EXPECT_TRUE(r.retry);
  EXPECT_EQ(r.error, simErrorNotReady);
  EXPECT_FALSE(eventRec(rt, e).recorded);
  EXPECT_EQ(rt.semSlots(0)[sem].issued, 0u);
  Fnv1a after;
  rt.hashInto(after);
  EXPECT_EQ(before.value(), after.value());

  ASSERT_EQ(finish(m, [&](HostContext& c) { return rt.eventRecord(c, e, s1); }), simSuccess);
  EXPECT_TRUE(eventRec(rt, e).recorded);
  EXPECT_EQ(eventRec(rt, e).value, 1u);
  EXPECT_EQ(rt.semSlots(0)[sem].issued, 1u);
  size_t signals = 0;
  for (const auto& t : rt.tasks()) signals += t.opcode == Opcode::Signal;
  EXPECT_EQ(signals, 1u);
}

TEST(RuntimeEvents, SingleQueueOneSlotRing) {
  MachineConfig cfg;
  cfg.device.num_hw_queues = 1;
  cfg.ring_capacity = 1;
  Machine m(cfg);
  Runtime& rt = m.runtime();
  const uint64_t x = mallocOk(m, 4096);
  const int s = streamOk(m);
  EXPECT_EQ(rt.streams()[static_cast<size_t>(s)].queue, 0u);
  for (int i = 0; i < 6; ++i) {
    const int stream = i % 2 == 0 ? rt.defaultStream(0) : s;
    ASSERT_EQ(finish(m, [&](HostContext& c) { return rt.memsetAsync(c, x, 1, 4096, stream); }), simSuccess) << i;
  }
  drain(m);
  EXPECT_EQ(countTasks(rt, "implicit wait"), 0u);
  EXPECT_EQ(m.devices()[0].regs().fence[0], 6u);
}

TEST(RuntimeEvents, DefaultStreamBatchIsAtomic) {
  Machine m;
  Runtime& rt = m.runtime();
  const Matmul mm = matmulBuffers(m);
  const uint64_t x = mallocOk(m, 4096);
  const int s1 = streamOk(m), s2 = streamOk(m);
  HostContext ctx = m.hostContext();
  ASSERT_EQ(rt.launch(ctx, kernelId("matmul"), 64, mm.args(), s1).error, simSuccess);
  ASSERT_EQ(rt.launch(ctx, kernelId("matmul"), 64, mm.args(), s2).error, simSuccess);
  const int def = rt.defaultStream(0);
  for (int i = 0; i < 61; ++i) ASSERT_EQ(rt.memsetAsync(ctx, x, 0, 64, def).error, simSuccess) << i;
  EXPECT_EQ(rt.wptr(0, 0), 63u);
  EXPECT_EQ(countTasks(rt, "implicit wait"), 2u);
  // s1 now has to wait for the default stream, so queue 1 gets an implicit wait and the launch.
  ASSERT_EQ(rt.launch(ctx, kernelId("matmul"), 64, mm.args(), s1).error, simSuccess);
  EXPECT_EQ(rt.wptr(0, 1), 3u);

  const size_t tasks_before = rt.tasks().size();
  const uint64_t waited1 = rt.legacyWaited(0, 1), waited2 = rt.legacyWaited(0, 2);
  const uint64_t barrier = rt.legacyBarrier(0);
  const HostOp r = rt.memsetAsync(ctx, x, 0, 64, def);
  EXPECT_TRUE(r.retry);
  ASSERT_EQ(r.wait.ring_space.size(), 1u);
  EXPECT_EQ(r.wait.ring_space[0].slots, 2u);
  EXPECT_EQ(rt.wptr(0, 0), 63u);
  EXPECT_EQ(rt.tasks().size(), tasks_before);
  EXPECT_EQ(rt.legacyWaited(0, 1), waited1);
  EXPECT_EQ(rt.legacyWaited(0, 2), waited2);
  EXPECT_EQ(rt.legacyBarrier(0), barrier);

  ASSERT_EQ(finish(m, [&](HostContext& c) { return rt.memsetAsync(c, x, 0, 64, def); }), simSuccess);
  ASSERT_EQ(rt.tasks().size(), tasks_before + 2);
  const TaskRec& wait = rt.tasks()[tasks_before];
  EXPECT_EQ(wait.name, "implicit wait");
  EXPECT_EQ(wait.queue, 0u);
  EXPECT_EQ(rt.tasks()[tasks_before + 1].name, "memset 64B");
  EXPECT_EQ(rt.legacyWaited(0, 1), 3u);
  drain(m);
  EXPECT_EQ(m.devices()[0].regs().fence[0], 65u);
}

TEST(RuntimeEvents, HashCoversEventState) {
  Machine m;
  Runtime& rt = m.runtime();
  const uint64_t x = mallocOk(m, 4096);
  const int s = streamOk(m);
  auto hashOf = [&] {
    Fnv1a h;
    rt.hashInto(h);
    return h.value();
  };
  std::vector<uint64_t> hashes = {hashOf()};
  HostContext ctx = m.hostContext();
  int e = 0;
  ASSERT_EQ(rt.eventCreate(ctx, &e).error, simSuccess);
  hashes.push_back(hashOf());
  ASSERT_EQ(rt.memsetAsync(ctx, x, 0, 64, s).error, simSuccess);  // queue_submitted
  hashes.push_back(hashOf());
  ASSERT_EQ(rt.memsetAsync(ctx, x, 0, 64, rt.defaultStream(0)).error, simSuccess);  // legacy state
  hashes.push_back(hashOf());
  ASSERT_EQ(rt.memsetAsync(ctx, x, 0, 64, s).error, simSuccess);  // synced_barrier
  hashes.push_back(hashOf());
  ASSERT_EQ(rt.eventRecord(ctx, e, s).error, simSuccess);
  hashes.push_back(hashOf());
  ASSERT_EQ(rt.eventDestroy(ctx, e).error, simSuccess);
  hashes.push_back(hashOf());
  for (size_t i = 1; i < hashes.size(); ++i) EXPECT_NE(hashes[i], hashes[i - 1]) << i;
}

}  // namespace
}  // namespace tickrt
