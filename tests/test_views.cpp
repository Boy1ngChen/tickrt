// Proves the session views describe live machine state and trace history without advancing time.
// Layer: session/ view models over sim/, runtime/, script/ and trace/.
// Run only these tests: ctest --test-dir build -R Views

#include <gtest/gtest.h>

#include <algorithm>
#include <fstream>
#include <sstream>

#include "script/driver.h"
#include "session/views.h"
#include "sim/machine.h"

namespace tickrt {
namespace {

std::string helloScript() {
  std::ifstream in(TICKRT_SOURCE_DIR "/examples/hello.tks");
  EXPECT_TRUE(in.good());
  std::ostringstream source;
  source << in.rdbuf();
  return source.str();
}

ScriptDriver& install(Machine& m, const std::string& source) {
  auto program = std::get<Program>(parseScript(source, KernelRegistry::builtin()));
  auto driver = std::make_unique<ScriptDriver>(std::make_shared<const Program>(std::move(program)));
  auto& script = *driver;
  m.setDriver(std::move(driver));
  return script;
}

TEST(Views, ExecutingKernelHasProgress) {
  Machine m;
  install(m, helloScript());
  ASSERT_TRUE(m.runUntilCondition([](const Machine& machine) { return machine.devices()[0].computeJob().has_value(); }));
  const auto& job = *m.devices()[0].computeJob();
  m.runUntil(job.start_cycle + (job.finish_cycle - job.start_cycle) / 2);
  const auto hash = m.stateHash();
  const auto trace = m.trace().hash();
  const auto view = buildDatapathView(m, 0);
  EXPECT_EQ(view.compute, UnitState::Busy);
  const auto marker = std::ranges::find(view.packets, job.task_id, &PacketMarker::task_id);
  ASSERT_NE(marker, view.packets.end());
  EXPECT_EQ(marker->stage, PacketMarker::Stage::Executing);
  EXPECT_EQ(marker->name, "relu");
  EXPECT_EQ(marker->engine, EngineKind::Compute);
  EXPECT_GT(marker->progress, 0.4f);
  EXPECT_LT(marker->progress, 0.6f);
  EXPECT_EQ(m.stateHash(), hash);
  EXPECT_EQ(m.trace().hash(), trace);
}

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
  EXPECT_EQ(next.cp, UnitState::Busy);
  const auto decoding = std::ranges::find(next.packets, ring.slot_task_ids[0], &PacketMarker::task_id);
  ASSERT_NE(decoding, next.packets.end());
  EXPECT_EQ(decoding->stage, PacketMarker::Stage::Decoding);
  EXPECT_EQ(decoding->engine, EngineKind::Dma);
  EXPECT_EQ(next.encoder, UnitState::Busy);
  m.step();
  EXPECT_EQ(buildDatapathView(m, 0).encoder, UnitState::Idle);
}

}  // namespace
}  // namespace tickrt
