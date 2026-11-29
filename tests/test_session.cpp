// The session layer saves exact cycle boundaries and replays the same machine and trace.
// Run this file alone with: ctest --test-dir build -R 'SnapshotStore|SimSession'
#include <gtest/gtest.h>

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

}  // namespace
}  // namespace tickrt
