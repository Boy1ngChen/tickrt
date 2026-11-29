// The session layer saves exact cycle boundaries and replays the same machine and trace.
// Run this file alone with: ctest --test-dir build -R 'SnapshotStore|SimSession'

#include <gtest/gtest.h>

#include <span>
#include <utility>

#include "script/run.h"
#include "session/sim_session.h"
#include "session/snapshot_store.h"

namespace tickrt {
namespace {

TEST(SnapshotStore, CapacityEvictionKeepsInitial) {
  Machine m;
  SnapshotStore store(4, 2);
  store.reset(m);
  for (uint64_t cycle : {4, 8, 12}) {
    m.runUntil(cycle);
    store.capture(m);
  }
  EXPECT_EQ(store.count(), 2u);
  EXPECT_EQ(store.cycles(), (std::vector<uint64_t>{8, 12}));
  EXPECT_EQ(store.latestAtOrBefore(4).cycle, 0u);
}

TEST(SnapshotStore, LatestAtOrBeforeFallsBackToInitial) {
  Machine m;
  SnapshotStore store(10);
  store.reset(m);
  m.runUntil(10);
  store.capture(m);
  EXPECT_EQ(store.latestAtOrBefore(9).cycle, 0u);
  EXPECT_EQ(store.latestAtOrBefore(10).cycle, 10u);
  EXPECT_EQ(store.latestAtOrBefore(15).cycle, 10u);
}

TEST(SnapshotStore, DiscardAfterKeepsTarget) {
  Machine m;
  SnapshotStore store(4);
  store.reset(m);
  for (uint64_t cycle : {4, 8, 12}) {
    m.runUntil(cycle);
    store.capture(m);
  }
  store.discardAfter(8);
  EXPECT_EQ(store.cycles(), (std::vector<uint64_t>{4, 8}));
  store.discardAfter(0);
  EXPECT_EQ(store.count(), 0u);
  EXPECT_EQ(store.latestAtOrBefore(8).cycle, 0u);
}

TEST(SnapshotStore, ResyncAfterKeepsSnapshots) {
  Machine m;
  SnapshotStore store(4);
  store.reset(m);
  m.runUntil(4);
  store.capture(m);
  store.resyncAfter(13);
  EXPECT_EQ(store.nextCaptureCycle(), 16u);
  store.resyncAfter(16);
  EXPECT_EQ(store.nextCaptureCycle(), 20u);
  EXPECT_EQ(store.cycles(), (std::vector<uint64_t>{4}));
}

std::string example(const std::string& name) {
  auto source = readScriptFile(std::string(TICKRT_SOURCE_DIR "/examples/") + name);
  EXPECT_TRUE(source.has_value()) << name;
  return source.value_or("");
}

TEST(SimSession, ParseErrorKeepsOldProgram) {
  SimSession session;
  const auto hello = example("hello.tks");
  ASSERT_FALSE(session.loadScript(hello));
  const auto* driver = session.script();
  ASSERT_NE(driver, nullptr);
  const auto hash = session.machine().stateHash();
  const auto error = session.loadScript("unknown instruction");
  ASSERT_TRUE(error);
  EXPECT_EQ(error->line, 1);
  EXPECT_EQ(session.source(), hello);
  EXPECT_EQ(session.script(), driver);
  EXPECT_EQ(session.machine().stateHash(), hash);
}

TEST(SimSession, Deterministic) {
  SimSession a, b;
  const auto hello = example("hello.tks");
  for (auto* session : {&a, &b}) {
    ASSERT_FALSE(session->loadScript(hello));
    while (session->script()->status() != HostStatus::Finished) {
      ASSERT_NE(session->script()->status(), HostStatus::Failed);
      const auto before = session->machine().cycle();
      session->stepEvent();
      ASSERT_GT(session->machine().cycle(), before);
    }
  }
  EXPECT_EQ(a.machine().trace().hash(), b.machine().trace().hash());
  EXPECT_EQ(a.machine().stateHash(), b.machine().stateHash());
}

TEST(SimSession, StepLineAdvancesOneInstruction) {
  SimSession session;
  ASSERT_FALSE(session.loadScript(example("two_streams.tks")));
  session.stepLine();
  EXPECT_EQ(session.script()->pc(), 1u);
}

TEST(SimSession, CycleAndEventAgreeAcrossCaptureBoundary) {
  MachineConfig cfg;
  cfg.device.host_api_cycles = 256;
  SimSession cycles(cfg), events(cfg);
  const auto hello = example("hello.tks");
  ASSERT_FALSE(cycles.loadScript(hello));
  ASSERT_FALSE(events.loadScript(hello));
  for (int i = 0; i < 257; ++i) cycles.stepCycle();
  events.stepEvent();
  events.stepEvent();
  ASSERT_EQ(events.machine().cycle(), 257u);
  EXPECT_EQ(cycles.machine().stateHash(), events.machine().stateHash());
  EXPECT_EQ(events.snapshotCycles(), (std::vector<uint64_t>{256}));
  events.reset();
  EXPECT_TRUE(events.snapshotCycles().empty());
  EXPECT_EQ(events.machine().cycle(), 0u);
  EXPECT_EQ(events.script()->pc(), 0u);
  EXPECT_EQ(events.machine().trace().size(), 0u);
  EXPECT_EQ(events.source(), hello);
}

TEST(SimSession, RewindEqualsDirect) {
  const auto two_streams = example("two_streams.tks");
  for (auto [n, k] : {std::pair{777ull, 1ull}, {4000, 3000}, {10, 20000}}) {
    SCOPED_TRACE(n);
    SimSession a, b;
    ASSERT_FALSE(a.loadScript(two_streams));
    ASSERT_FALSE(b.loadScript(two_streams));
    a.seek(n);
    b.seek(n + k);
    ASSERT_EQ(b.machine().cycle(), n + k);
    b.seek(n);
    ASSERT_EQ(a.machine().cycle(), n);
    EXPECT_EQ(a.machine().cycle(), b.machine().cycle());
    EXPECT_EQ(a.machine().stateHash(), b.machine().stateHash());
    EXPECT_EQ(a.machine().trace().hash(), b.machine().trace().hash());
  }
}

TEST(SimSession, RewindAtZeroIsNoop) {
  SimSession session;
  ASSERT_FALSE(session.loadScript(example("hello.tks")));
  const auto initial = session.machine().stateHash();
  session.rewindCycle();
  session.rewindEvent();
  EXPECT_EQ(session.machine().cycle(), 0u);
  EXPECT_EQ(session.machine().stateHash(), initial);
  session.stepCycle();
  session.rewindCycle();
  EXPECT_EQ(session.machine().stateHash(), initial);
}

TEST(SimSession, RewindEventGoesToPreviousEvent) {
  SimSession session;
  ASSERT_FALSE(session.loadScript(example("hello.tks")));
  session.stepEvent();
  const auto c1 = session.machine().cycle();
  const auto first_hash = session.machine().stateHash();
  session.stepEvent();
  ASSERT_GT(session.machine().cycle(), c1);
  session.rewindEvent();
  EXPECT_EQ(session.machine().cycle(), c1);
  EXPECT_EQ(session.machine().stateHash(), first_hash);
  session.rewindEvent();
  EXPECT_EQ(session.machine().cycle(), 0u);
}

TEST(SimSession, FastModeOffResyncsCursor) {
  SimSession session, direct;
  const auto hello = example("hello.tks");
  ASSERT_FALSE(session.loadScript(hello));
  ASSERT_FALSE(direct.loadScript(hello));
  session.setFastMode(true);
  session.seek(1000);
  EXPECT_TRUE(session.snapshotCycles().empty());
  session.setFastMode(false);
  session.seek(1200);
  EXPECT_EQ(session.snapshotCycles(), (std::vector<uint64_t>{1024}));
  session.seek(1100);
  direct.seek(1100);
  EXPECT_EQ(session.machine().stateHash(), direct.machine().stateHash());
  EXPECT_EQ(session.machine().trace().hash(), direct.machine().trace().hash());
}

TEST(SimSession, ReloadClearsSnapshots) {
  SimSession session, direct;
  ASSERT_FALSE(session.loadScript(example("two_streams.tks")));
  session.seek(10000);
  ASSERT_FALSE(session.snapshotCycles().empty());
  EXPECT_EQ(session.snapshotCycles().back(), 9984u);
  const auto hello = example("hello.tks");
  ASSERT_FALSE(session.loadScript(hello));
  EXPECT_TRUE(session.snapshotCycles().empty());
  session.setFastMode(true);
  session.seek(12000);
  session.setFastMode(false);
  session.seek(5000);
  ASSERT_FALSE(direct.loadScript(hello));
  direct.seek(5000);
  EXPECT_EQ(session.source(), direct.source());
  EXPECT_EQ(session.machine().stateHash(), direct.machine().stateHash());
  EXPECT_EQ(session.machine().trace().hash(), direct.machine().trace().hash());
}

TEST(SimSession, SnapshotsEveryIntervalUnderSkipping) {
  SimSession session;
  ASSERT_FALSE(session.loadScript(example("two_streams.tks")));
  const auto initial = session.machine().stateHash();
  session.seek(20000);
  std::vector<uint64_t> expected;
  for (uint64_t i = 15; i <= 78; ++i) expected.push_back(256 * i);
  EXPECT_EQ(session.snapshotCycles(), expected);
  session.setFastMode(true);
  ASSERT_TRUE(session.fastMode());
  session.seek(30000);
  EXPECT_EQ(session.snapshotCycles(), expected);
  session.seek(0);
  EXPECT_EQ(session.machine().stateHash(), initial);
}

TEST(SimSession, FrameStopsWhenFinished) {
  SimSession session;
  ASSERT_FALSE(session.loadScript(example("hello.tks")));
  session.frame(10);
  EXPECT_EQ(session.machine().cycle(), 0u);
  session.setRunning(true);
  session.frame(1);
  EXPECT_EQ(session.machine().cycle(), 1u);
  EXPECT_EQ(session.mode(), RunMode::Running);
  session.frame(1000000);
  EXPECT_EQ(session.mode(), RunMode::Paused);
  EXPECT_EQ(session.script()->status(), HostStatus::Finished);
}

TEST(SimSession, FrameStopsWhenFailed) {
  SimSession session;
  ASSERT_FALSE(session.loadScript("alloc over_budget, 16777216"));
  session.setRunning(true);
  session.frame(100);
  EXPECT_EQ(session.mode(), RunMode::Paused);
  EXPECT_EQ(session.script()->status(), HostStatus::Failed);
}

TEST(SimSession, FrameCyclesAdvancesSmoothlyAndStopsAtFinish) {
  SimSession direct, paced;
  const std::string src = example("hello.tks");
  ASSERT_FALSE(direct.loadScript(src));
  ASSERT_FALSE(paced.loadScript(src));
  direct.setRunning(true);
  direct.frame(1000000);
  const uint64_t end_cycle = direct.machine().cycle();

  paced.frameCycles(500);
  EXPECT_EQ(paced.machine().cycle(), 0u);
  paced.setRunning(true);
  paced.frameCycles(300);
  EXPECT_EQ(paced.machine().cycle(), 300u);
  EXPECT_EQ(paced.snapshotCycles(), (std::vector<uint64_t>{256}));
  EXPECT_EQ(paced.mode(), RunMode::Running);
  paced.frameCycles(1000000);
  EXPECT_EQ(paced.mode(), RunMode::Paused);
  EXPECT_EQ(paced.script()->status(), HostStatus::Finished);
  EXPECT_EQ(paced.machine().cycle(), end_cycle);
  EXPECT_EQ(paced.machine().stateHash(), direct.machine().stateHash());
}

TEST(SimSession, AlreadyDueDecodeStillAdvances) {
  MachineConfig cfg;
  cfg.device.cp_decode_cycles = 0;
  SimSession session(cfg);
  ASSERT_FALSE(session.loadScript(example("hello.tks")));
  for (size_t pc = 1; pc <= 4; ++pc) {
    session.stepLine();
    ASSERT_EQ(session.script()->pc(), pc);
  }
  const auto before = session.machine().cycle();
  ASSERT_LT(session.machine().nextEventCycle(), before);
  session.stepEvent();
  ASSERT_EQ(session.machine().cycle(), before + 1);
  session.stepLine();
  EXPECT_GT(session.script()->pc(), 4u);
}

TEST(SnapshotStore, BackwardResyncReplacesOrInsertsInOrder) {
  Machine m;
  SnapshotStore store(4);
  store.reset(m);
  m.runUntil(4);
  store.capture(m);
  store.resyncAfter(8);
  m.runUntil(12);
  store.capture(m);
  restoreSnapshot(m, store.latestAtOrBefore(4));
  store.resyncAfter(4);
  m.runUntil(8);
  store.capture(m);
  m.runUntil(12);
  m.hostMemory().fill(0, 1, 42);
  store.capture(m);
  EXPECT_EQ(store.cycles(), (std::vector<uint64_t>{4, 8, 12}));
  EXPECT_EQ(store.latestAtOrBefore(10).cycle, 8u);
  EXPECT_EQ(store.latestAtOrBefore(12).cycle, 12u);
  uint8_t byte = 0;
  store.latestAtOrBefore(12).core.host_mem.read(0, std::span(&byte, 1));
  EXPECT_EQ(byte, 42u);
  store.discardAfter(8);
  EXPECT_EQ(store.cycles(), (std::vector<uint64_t>{4, 8}));
}

}  // namespace
}  // namespace tickrt
