// Exercises the examples end to end, including stale reads and shared-queue ordering.
// Layer: script/ (runScript) on top of runtime/ and sim/.
// Run only these tests: ctest --test-dir build -R Examples

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>

#include "script/run.h"

namespace tickrt {
namespace {

std::optional<std::string> exampleSource(const char* file) {
  return readScriptFile(std::string(TICKRT_SOURCE_DIR "/examples/") + file);
}

TEST(Examples, OutcomesMatchExpectations) {
  struct Case {
    const char* file;
    size_t check_count;
    bool expect_pass;
  };
  for (const auto& c : {Case{"hello.tks", 1, true}, {"two_streams.tks", 2, true},
                         {"mlp_inference.tks", 1, true}, {"bug_missing_sync.tks", 1, false},
                         {"bug_missing_wait.tks", 1, false}, {"false_dependency.tks", 1, true}}) {
    SCOPED_TRACE(c.file);
    const auto source = exampleSource(c.file);
    ASSERT_TRUE(source);
    const auto r = runScript(*source);
    ASSERT_FALSE(r.error) << r.error->message;
    EXPECT_FALSE(r.hung);
    ASSERT_EQ(r.checks.size(), c.check_count);
    EXPECT_EQ(std::ranges::all_of(r.checks, &CheckResult::passed), c.expect_pass);
  }
}

TEST(Examples, FalseDependencySerializes) {
  const auto source = exampleSource("false_dependency.tks");
  ASSERT_TRUE(source);
  const auto r = runScript(*source);
  ASSERT_FALSE(r.error) << r.error->message;
  const auto& events = r.trace.events();
  const auto find = [&](TraceComp comp, TraceKind kind, std::string_view name) {
    return std::ranges::find_if(events, [&](const TraceEvent& e) {
      return e.comp == comp && e.kind == kind && e.name == name;
    });
  };
  const auto kernel_submit = find(TraceComp::Ring, TraceKind::Instant, "matmul");
  const auto copy_submit = find(TraceComp::Ring, TraceKind::Instant, "H2D 256B");
  const auto kernel_end = find(TraceComp::Compute, TraceKind::End, "matmul");
  const auto copy_begin = find(TraceComp::Dma, TraceKind::Begin, "H2D 256B");
  ASSERT_NE(kernel_submit, events.end());
  ASSERT_NE(copy_submit, events.end());
  ASSERT_NE(kernel_end, events.end());
  ASSERT_NE(copy_begin, events.end());
  EXPECT_NE(kernel_submit->stream_id, copy_submit->stream_id);
  EXPECT_EQ(kernel_submit->lane, copy_submit->lane);
  EXPECT_LT(copy_submit->cycle, kernel_end->cycle);
  EXPECT_GE(copy_begin->cycle, kernel_end->cycle);
}

TEST(Examples, BugDemosReadStaleZeros) {
  struct Case {
    const char* file;
    const char* before;
    const char* correction;
  };
  for (const auto& c : {Case{"bug_missing_sync.tks", "check", "sync s1\n"},
                         {"bug_missing_wait.tks", "launch", "event uploaded\nrecord uploaded, s1\nwait s2, uploaded\n"}}) {
    SCOPED_TRACE(c.file);
    const auto source = exampleSource(c.file);
    ASSERT_TRUE(source);
    const auto r = runScript(*source);
    ASSERT_FALSE(r.error) << r.error->message;
    ASSERT_EQ(r.checks.size(), 1u);
    EXPECT_FALSE(r.checks.front().passed);
    // rand is seeded by the buffer name. xh[0..3] are negative and xh[4] is positive.
    EXPECT_EQ(r.checks.front().message, "element 4 differs: got 0, expected 0.19623077");

    // Restoring only the missing dependency must recover the whole output.
    std::string corrected;
    std::istringstream lines(*source);
    for (std::string line; std::getline(lines, line);) {
      std::string keyword;
      std::istringstream(line) >> keyword;
      if (keyword == c.before) corrected += c.correction;
      corrected += line + '\n';
    }
    const auto fixed = runScript(corrected);
    ASSERT_FALSE(fixed.error) << fixed.error->message;
    ASSERT_EQ(fixed.checks.size(), 1u);
    EXPECT_TRUE(fixed.checks.front().passed) << fixed.checks.front().message;
  }
}

}  // namespace
}  // namespace tickrt
