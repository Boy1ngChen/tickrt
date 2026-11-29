// Exercises the example scripts end to end and checks their advertised outcomes.
// Layer: script/ (runScript) on top of runtime/ and sim/.
// Run only these tests: ctest --test-dir build -R Examples

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <optional>
#include <string>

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
                         {"mlp_inference.tks", 1, true}}) {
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

}  // namespace
}  // namespace tickrt
