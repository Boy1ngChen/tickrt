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

TEST(Views, MemoryMapLabels) {
  Machine m;
  install(m, "alloc x, 4");
  m.step();
  const auto blocks = buildMemoryMap(m, 0);
  ASSERT_EQ(blocks.size(), 2u);
  EXPECT_TRUE(blocks[0].used);
  EXPECT_EQ(blocks[0].label, "x");
  EXPECT_EQ(blocks[0].offset, 0u);
  EXPECT_EQ(blocks[0].size, 256u);
  EXPECT_FALSE(blocks[1].used);
  EXPECT_TRUE(blocks[1].label.empty());
  EXPECT_EQ(blocks[1].offset, blocks[0].size);
  EXPECT_EQ(blocks[1].offset + blocks[1].size, m.devices()[0].memory().size());
}

TEST(Views, StreamRowsMarkCompletion) {
  Machine m;
  std::string source = "event collision\nstream work\nalloc x, 4096\n";
  for (int i = 0; i < 10; ++i) source += "memset x, 1, work\n";
  const auto& script = install(m, source + "sync device");
  ASSERT_TRUE(m.runUntilCondition([](const Machine& machine) { return machine.devices()[0].dmaJobs()[0].has_value(); }));
  const auto active = buildStreamRows(m, &script);
  ASSERT_EQ(active.size(), 2u);
  EXPECT_EQ(active[0].name, "default");
  EXPECT_EQ(active[1].name, "work");
  ASSERT_EQ(active[1].tasks.size(), 1u);
  EXPECT_TRUE(active[1].tasks[0].executing);
  EXPECT_FALSE(active[1].tasks[0].completed);
  ASSERT_TRUE(m.runUntilCondition([](const Machine& machine) { return machine.driver()->status() == HostStatus::Finished; }));
  const auto rows = buildStreamRows(m, nullptr);
  ASSERT_EQ(rows.size(), 2u);
  EXPECT_EQ(rows[1].name, "stream 1");
  EXPECT_EQ(rows[1].queue, 1u);
  ASSERT_EQ(rows[1].tasks.size(), 8u);
  ASSERT_EQ(m.runtime().tasks().size(), 10u);
  for (size_t i = 0; i < 8; ++i) {
    EXPECT_EQ(rows[1].tasks[i].task_id, m.runtime().tasks()[i + 2].id);
    EXPECT_TRUE(rows[1].tasks[i].completed);
    EXPECT_FALSE(rows[1].tasks[i].executing);
  }
}

TEST(Views, StreamKeepsActiveCommandUntilItsFenceAdvances) {
  Machine m;
  int stream, event;
  auto ctx = m.hostContext();
  ASSERT_EQ(m.runtime().streamCreate(ctx, &stream).error, simSuccess);
  ASSERT_EQ(m.runtime().eventCreate(ctx, &event).error, simSuccess);
  ASSERT_EQ(m.runtime().eventRecord(ctx, event, stream).error, simSuccess);
  auto rows = buildStreamRows(m, nullptr);
  ASSERT_EQ(rows.size(), 2u);
  ASSERT_EQ(rows[1].tasks.size(), 1u);
  EXPECT_FALSE(rows[1].tasks[0].executing);
  m.step();
  rows = buildStreamRows(m, nullptr);
  ASSERT_EQ(rows.size(), 2u);
  ASSERT_EQ(rows[1].tasks.size(), 1u);
  EXPECT_TRUE(rows[1].tasks[0].executing);
  EXPECT_FALSE(rows[1].tasks[0].completed);
  auto during = m.hostContext();
  ASSERT_EQ(m.runtime().streamDestroy(during, stream).error, simSuccess);
  rows = buildStreamRows(m, nullptr);
  ASSERT_EQ(rows.size(), 2u);
  EXPECT_EQ(rows[1].id, stream);
  ASSERT_TRUE(m.advanceToNextEvent());
  EXPECT_EQ(buildStreamRows(m, nullptr).size(), 1u);
}

TEST(Views, HaltFreezesEngineProgressAndClearsStreamActivity) {
  MachineConfig cfg;
  cfg.device.pcie_latency_cycles = 100000;
  Machine m(cfg);
  install(m, "host h, 4\nalloc x, 4\nstream copywork\nstream bad\n"
             "copy x <- h, copywork\nlaunch relu(x, x, 4194304), bad\nsync device");
  ASSERT_TRUE(m.runUntilCondition([](const Machine& machine) {
    return machine.devices()[0].regs().status == DeviceStatus::Halted;
  }));
  const auto stopped = buildDatapathView(m, 0);
  ASSERT_EQ(stopped.dma.size(), 1u);
  EXPECT_EQ(stopped.dma[0], UnitState::Stalled);
  ASSERT_EQ(stopped.packets.size(), 1u);
  const float progress = stopped.packets[0].progress;
  EXPECT_GT(progress, 0);
  EXPECT_LT(progress, 1);
  m.runUntil(m.cycle() + cfg.device.pcie_latency_cycles);
  const auto later = buildDatapathView(m, 0);
  ASSERT_EQ(later.packets.size(), 1u);
  EXPECT_EQ(later.packets[0].progress, progress);
  const auto rows = buildStreamRows(m, nullptr);
  ASSERT_EQ(rows.size(), 3u);
  ASSERT_EQ(rows[1].tasks.size(), 1u);
  EXPECT_FALSE(rows[1].tasks[0].executing);
  EXPECT_FALSE(rows[1].tasks[0].completed);
  const auto fault = std::ranges::find_if(m.trace().events(), [](const TraceEvent& e) {
    return e.comp == TraceComp::Regs && e.name == "fault";
  });
  ASSERT_NE(fault, m.trace().events().end());
  const auto lanes = buildTimeline(m.trace(), m.cycle());
  ASSERT_GE(lanes.size(), 4u);
  ASSERT_EQ(lanes[3].bars.size(), 1u);
  EXPECT_FALSE(lanes[3].bars[0].open);
  EXPECT_TRUE(lanes[3].bars[0].interrupted);
  EXPECT_EQ(lanes[3].bars[0].end, fault->cycle);
}

TEST(Views, HostFailureStallsRuntimeApi) {
  Machine m;
  install(m, "alloc over_budget, 16777216");
  ASSERT_TRUE(m.runUntilCondition([](const Machine& machine) {
    return machine.driver()->status() == HostStatus::Failed;
  }));
  EXPECT_EQ(buildDatapathView(m, 0).host_api, UnitState::Stalled);
}

TEST(Views, TimelineShowsIdleConfiguredDmaLanes) {
  TraceLog empty;
  const auto zero = buildTimeline(empty, 0, 0);
  ASSERT_EQ(zero.size(), 3u);
  EXPECT_EQ(zero[0].name, "Host API");
  EXPECT_EQ(zero[1].name, "gpu0 CP");
  EXPECT_EQ(zero[2].name, "gpu0 Compute");
  const auto lanes = buildTimeline(empty, 0, 2);
  ASSERT_EQ(lanes.size(), 5u);
  EXPECT_EQ(lanes[0].name, "Host API");
  EXPECT_EQ(lanes[1].name, "gpu0 CP");
  EXPECT_EQ(lanes[2].name, "gpu0 Compute");
  EXPECT_EQ(lanes[3].name, "gpu0 DMA0");
  EXPECT_EQ(lanes[4].name, "gpu0 DMA1");
}

TEST(Views, TimelinePairsBeginEnd) {
  Machine m;
  install(m, helloScript());
  ASSERT_TRUE(m.runUntilCondition([](const Machine& machine) { return machine.driver()->status() == HostStatus::Finished; }));
  const auto lanes = buildTimeline(m.trace(), m.cycle());
  ASSERT_EQ(lanes.size(), 4u);
  EXPECT_EQ(lanes[0].name, "Host API");
  EXPECT_EQ(lanes[1].name, "gpu0 CP");
  EXPECT_EQ(lanes[2].name, "gpu0 Compute");
  EXPECT_EQ(lanes[3].name, "gpu0 DMA0");
  size_t api = 0;
  for (const auto& event : m.trace().events()) {
    if (event.comp != TraceComp::HostApi) continue;
    ASSERT_LT(api, lanes[0].bars.size());
    const auto& bar = lanes[0].bars[api++];
    EXPECT_EQ(bar.name, event.name);
    EXPECT_EQ(bar.begin, event.cycle);
    EXPECT_EQ(bar.end, event.cycle + event.duration);
    EXPECT_FALSE(bar.open);
  }
  EXPECT_EQ(api, 8u);
  EXPECT_EQ(lanes[0].bars.size(), api);
  ASSERT_EQ(lanes[2].bars.size(), 1u);
  const auto& relu = lanes[2].bars[0];
  EXPECT_EQ(relu.name, "relu");
  EXPECT_EQ(relu.stream_id, 0);
  EXPECT_FALSE(relu.open);
  EXPECT_GT(relu.end, relu.begin);
  const auto decode = std::ranges::find(lanes[1].bars, relu.task_id, &TimelineBar::task_id);
  ASSERT_NE(decode, lanes[1].bars.end());
  EXPECT_EQ(decode->end, relu.begin);
}

TEST(Views, OpenBarEndsAtNow) {
  Machine m;
  install(m, helloScript());
  ASSERT_TRUE(m.runUntilCondition([](const Machine& machine) { return machine.devices()[0].computeJob().has_value(); }));
  const auto lanes = buildTimeline(m.trace(), m.cycle());
  ASSERT_GE(lanes.size(), 3u);
  ASSERT_FALSE(lanes[0].bars.empty());
  const auto& call = lanes[0].bars.back();
  EXPECT_EQ(call.name, "simLaunchKernel");
  EXPECT_TRUE(call.open);
  EXPECT_EQ(call.end, m.cycle());
  ASSERT_EQ(lanes[2].bars.size(), 1u);
  const auto& bar = lanes[2].bars[0];
  EXPECT_TRUE(bar.open);
  EXPECT_EQ(bar.begin, m.devices()[0].computeJob()->start_cycle);
  EXPECT_EQ(bar.end, m.cycle());
}

}  // namespace
}  // namespace tickrt
