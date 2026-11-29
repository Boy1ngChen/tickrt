// The session layer saves exact cycle boundaries and replays the same machine and trace.
// Run this file alone with: ctest --test-dir build -R 'SnapshotStore|SimSession'
#include <gtest/gtest.h>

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

}  // namespace
}  // namespace tickrt
