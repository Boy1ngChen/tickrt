// Proves the session views describe live machine state and trace history without advancing time.
// Layer: session/ view models over sim/, runtime/, script/ and trace/.
// Run only these tests: ctest --test-dir build -R Views

#include <gtest/gtest.h>

#include "session/views.h"
#include "sim/machine.h"

namespace tickrt {
namespace {

TEST(Views, RingShowsPendingSlots) {
  Machine m;
  auto ctx = m.hostContext();
  uint64_t addr;
  ASSERT_EQ(m.runtime().malloc(ctx, 4, &addr).error, simSuccess);
  for (int i = 0; i < 3; ++i)
    ASSERT_EQ(m.runtime().memsetAsync(ctx, addr, i, 4, 0).error, simSuccess);
  const auto view = buildDatapathView(m, 0);
  ASSERT_EQ(view.rings.size(), m.layout().num_queues);
  const auto& ring = view.rings[0];
  EXPECT_EQ(ring.wptr - ring.rptr, 3u);
  ASSERT_EQ(ring.slot_task_ids.size(), m.layout().ring_capacity);
  ASSERT_EQ(view.packets.size(), 3u);
  for (size_t i = 0; i < ring.slot_task_ids.size(); ++i) {
    const auto id = i < 3 ? m.runtime().tasks()[i].id : 0;
    EXPECT_EQ(ring.slot_task_ids[i], id);
    if (i < 3) {
      EXPECT_EQ(view.packets[i].task_id, id);
      EXPECT_EQ(view.packets[i].stage, PacketMarker::Stage::InRing);
      EXPECT_EQ(view.packets[i].progress, 0);
    }
  }
  m.step();
  const auto next = buildDatapathView(m, 0);
  EXPECT_EQ(next.rings[0].slot_task_ids[0], 0u);
  EXPECT_EQ(next.encoder, UnitState::Busy);
  m.step();
  EXPECT_EQ(buildDatapathView(m, 0).encoder, UnitState::Idle);
}

}  // namespace
}  // namespace tickrt
