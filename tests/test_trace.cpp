// Tests for the trace layer (trace/trace.h, trace/chrome_export.h).
// They prove that TraceLog keeps events in order, truncates correctly and hashes every field,
// and that toChromeTraceJson writes valid JSON with the right pids, tids, thread names, time
// units and escaping. The JSON is parsed back with nlohmann::json to check it.
// Run only these: ./build/tickrt_tests --gtest_filter='TraceLog.*:ChromeExport.*'

#include <gtest/gtest.h>

#include <functional>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

#include "trace/chrome_export.h"
#include "trace/trace.h"

using tickrt::TraceComp;
using tickrt::TraceEvent;
using tickrt::TraceKind;
using tickrt::TraceLog;
using tickrt::toChromeTraceJson;

namespace {

TraceEvent sampleEvent() {
  return {.cycle = 100,
          .device = 0,
          .comp = TraceComp::Dma,
          .lane = 1,
          .kind = TraceKind::Complete,
          .duration = 50,
          .task_id = 3,
          .stream_id = 2,
          .name = "copy",
          .detail = "h2d"};
}

uint64_t hashOf(const std::vector<TraceEvent>& events) {
  TraceLog log;
  for (const TraceEvent& e : events) log.add(e);
  return log.hash();
}

// Returns the first non-metadata event matching pred, or a null json.
nlohmann::json findEvent(const nlohmann::json& j, const std::function<bool(const nlohmann::json&)>& pred) {
  for (const auto& e : j.at("traceEvents")) {
    if (pred(e)) return e;
  }
  return nullptr;
}

}  // namespace

TEST(TraceLog, TruncateAndHash) {
  TraceLog log;
  EXPECT_EQ(log.size(), 0u);
  for (int i = 0; i < 3; ++i) {
    TraceEvent e = sampleEvent();
    e.cycle = 100 + i;
    log.add(e);
  }
  ASSERT_EQ(log.size(), 3u);
  ASSERT_EQ(log.events().size(), 3u);
  EXPECT_EQ(log.events()[2].cycle, 102u);

  TraceLog copy = log;
  EXPECT_EQ(copy.hash(), log.hash());

  log.truncate(5);  // longer than the log: no change
  EXPECT_EQ(log.size(), 3u);
  log.truncate(1);
  ASSERT_EQ(log.size(), 1u);
  EXPECT_EQ(log.events()[0].cycle, 100u);
  EXPECT_NE(log.hash(), copy.hash());
  EXPECT_EQ(log.hash(), hashOf({copy.events()[0]}));

  // Identical sequences hash equal; changing any single field changes the hash.
  const TraceEvent base = sampleEvent();
  const uint64_t h = hashOf({base, base});
  EXPECT_EQ(hashOf({base, base}), h);
  EXPECT_NE(hashOf({base}), h);
  EXPECT_NE(hashOf({}), hashOf({base}));

  const std::vector<std::function<void(TraceEvent&)>> mutations = {
      [](TraceEvent& e) { e.cycle += 1; },
      [](TraceEvent& e) { e.device = -1; },
      [](TraceEvent& e) { e.comp = TraceComp::Compute; },
      [](TraceEvent& e) { e.lane = 0; },
      [](TraceEvent& e) { e.kind = TraceKind::Instant; },
      [](TraceEvent& e) { e.duration += 1; },
      [](TraceEvent& e) { e.task_id += 1; },
      [](TraceEvent& e) { e.stream_id = -1; },
      [](TraceEvent& e) { e.name = "copz"; },
      [](TraceEvent& e) { e.detail = "d2h"; },
  };
  for (size_t i = 0; i < mutations.size(); ++i) {
    TraceEvent changed = base;
    mutations[i](changed);
    EXPECT_NE(hashOf({base, changed}), h) << "mutation " << i;
  }

  // Field boundaries are part of the hash: moving characters between name and detail changes it.
  TraceEvent a = base, b = base;
  a.name = "ab";
  a.detail = "c";
  b.name = "a";
  b.detail = "bc";
  EXPECT_NE(hashOf({a}), hashOf({b}));
}

TEST(ChromeExport, ParsesAsJson) {
  TraceLog log;
  log.add({.cycle = 2000, .device = 0, .comp = TraceComp::Compute, .lane = 0, .kind = TraceKind::Begin,
           .task_id = 7, .name = "relu", .detail = "say \"hi\"\n"});
  log.add({.cycle = 3000, .device = 0, .comp = TraceComp::Compute, .lane = 0, .kind = TraceKind::End,
           .task_id = 7, .name = "relu"});
  log.add({.cycle = 0, .device = -1, .comp = TraceComp::HostApi, .lane = 0, .kind = TraceKind::Complete,
           .duration = 500, .name = "simMalloc"});
  auto j = nlohmann::json::parse(toChromeTraceJson(log, 1.0));

  auto begin = findEvent(j, [](const auto& e) { return e.at("ph") == "B"; });
  ASSERT_FALSE(begin.is_null());
  EXPECT_DOUBLE_EQ(begin.at("ts").get<double>(), 2.0);
  EXPECT_EQ(begin.at("pid"), 1);
  EXPECT_EQ(begin.at("tid"), int(TraceComp::Compute) * 16);
  EXPECT_EQ(begin.at("name"), "relu");
  EXPECT_EQ(begin.at("args").at("task_id"), 7);
  EXPECT_EQ(begin.at("args").at("stream"), -1);
  EXPECT_EQ(begin.at("args").at("detail"), "say \"hi\"\n");

  auto end = findEvent(j, [](const auto& e) { return e.at("ph") == "E"; });
  ASSERT_FALSE(end.is_null());
  EXPECT_DOUBLE_EQ(end.at("ts").get<double>(), 3.0);

  auto complete = findEvent(j, [](const auto& e) { return e.at("ph") == "X"; });
  ASSERT_FALSE(complete.is_null());
  EXPECT_DOUBLE_EQ(complete.at("dur").get<double>(), 0.5);
  EXPECT_DOUBLE_EQ(complete.at("ts").get<double>(), 0.0);
  EXPECT_EQ(complete.at("pid"), 0);
  EXPECT_EQ(complete.at("tid"), 0);

  auto gpu0 = findEvent(j, [](const auto& e) {
    return e.at("ph") == "M" && e.at("name") == "process_name" && e.at("args").at("name") == "gpu0";
  });
  ASSERT_FALSE(gpu0.is_null());
  EXPECT_EQ(gpu0.at("pid"), 1);
  auto host = findEvent(j, [](const auto& e) {
    return e.at("ph") == "M" && e.at("name") == "process_name" && e.at("args").at("name") == "host";
  });
  ASSERT_FALSE(host.is_null());
  EXPECT_EQ(host.at("pid"), 0);
}

TEST(ChromeExport, ThreadNamesAndInstants) {
  TraceLog log;
  const auto add = [&](int device, TraceComp comp, uint32_t lane, TraceKind kind) {
    log.add({.cycle = 1500, .device = device, .comp = comp, .lane = lane, .kind = kind, .name = "x"});
  };
  add(-1, TraceComp::HostApi, 0, TraceKind::Complete);
  add(-1, TraceComp::HostIrq, 0, TraceKind::Instant);
  add(-1, TraceComp::Mmio, 2, TraceKind::Instant);
  add(-1, TraceComp::Ring, 0, TraceKind::Instant);
  add(-1, TraceComp::Alloc, 0, TraceKind::Instant);
  add(1, TraceComp::CommandProcessor, 3, TraceKind::Begin);
  add(1, TraceComp::Compute, 0, TraceKind::Begin);
  add(1, TraceComp::Dma, 0, TraceKind::Begin);
  add(1, TraceComp::Regs, 0, TraceKind::Instant);
  // Nonzero lanes on components whose plan names carry no lane suffix.
  add(1, TraceComp::Regs, 2, TraceKind::Instant);
  add(-1, TraceComp::HostIrq, 1, TraceKind::Instant);
  add(-1, TraceComp::Alloc, 1, TraceKind::Instant);
  // Clock 2 GHz: 1500 cycles are 0.75 us.
  auto j = nlohmann::json::parse(toChromeTraceJson(log, 2.0));

  const auto threadName = [&](int pid, int tid) -> std::string {
    auto m = findEvent(j, [&](const auto& e) {
      return e.at("ph") == "M" && e.at("name") == "thread_name" && e.at("pid") == pid && e.at("tid") == tid;
    });
    return m.is_null() ? std::string("<missing>") : m.at("args").at("name").template get<std::string>();
  };
  EXPECT_EQ(threadName(0, 0 * 16), "api");
  EXPECT_EQ(threadName(0, 1 * 16), "irq");
  EXPECT_EQ(threadName(0, 2 * 16 + 2), "mmio.q2");
  EXPECT_EQ(threadName(0, 3 * 16), "ring.q0");
  EXPECT_EQ(threadName(0, 4 * 16), "alloc");
  EXPECT_EQ(threadName(2, 5 * 16 + 3), "cp.q3");
  EXPECT_EQ(threadName(2, 6 * 16), "compute");
  EXPECT_EQ(threadName(2, 7 * 16), "dma0");
  EXPECT_EQ(threadName(2, 8 * 16), "regs");
  EXPECT_EQ(threadName(2, 8 * 16 + 2), "regs.q2");
  EXPECT_EQ(threadName(0, 1 * 16 + 1), "irq.gpu1");
  EXPECT_EQ(threadName(0, 4 * 16 + 1), "alloc.1");

  auto gpu1 = findEvent(j, [](const auto& e) {
    return e.at("ph") == "M" && e.at("name") == "process_name" && e.at("pid") == 2;
  });
  ASSERT_FALSE(gpu1.is_null());
  EXPECT_EQ(gpu1.at("args").at("name"), "gpu1");

  auto instant = findEvent(j, [](const auto& e) { return e.at("ph") == "i"; });
  ASSERT_FALSE(instant.is_null());
  EXPECT_DOUBLE_EQ(instant.at("ts").get<double>(), 0.75);
  EXPECT_FALSE(instant.contains("dur"));
}

TEST(ChromeExport, EscapesControlAndInvalidUtf8) {
  TraceLog log;
  log.add({.cycle = 0, .device = 0, .comp = TraceComp::Regs, .lane = 0, .kind = TraceKind::Instant,
           .name = "fault \xE4\xB8\xAD", .detail = std::string("tab\tnul") + '\0' + "\x01\\ bad\xFF"});
  auto j = nlohmann::json::parse(toChromeTraceJson(log, 1.0));
  auto e = findEvent(j, [](const auto& ev) { return ev.at("ph") == "i"; });
  ASSERT_FALSE(e.is_null());
  EXPECT_EQ(e.at("name"), "fault \xE4\xB8\xAD");  // valid UTF-8 passes through
  EXPECT_EQ(e.at("args").at("detail"), std::string("tab\tnul") + '\0' + "\x01\\ bad\xEF\xBF\xBD");
}

TEST(ChromeExport, EmptyLogIsValidJson) {
  auto j = nlohmann::json::parse(toChromeTraceJson(TraceLog{}, 1.0));
  EXPECT_TRUE(j.at("traceEvents").is_array());
  EXPECT_TRUE(j.at("traceEvents").empty());
}

TEST(ChromeExport, RejectsNonPositiveClock) {
  EXPECT_THROW(toChromeTraceJson(TraceLog{}, 0.0), std::invalid_argument);
  EXPECT_THROW(toChromeTraceJson(TraceLog{}, -1.0), std::invalid_argument);
}
