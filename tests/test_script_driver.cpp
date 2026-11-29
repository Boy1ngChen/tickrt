// Proves that a .tks script runs on the simulated machine exactly like the equivalent C API calls:
// same results, same timing (also on failures and retries), the same host-side trace, and a driver
// that clones and event-skips deterministically. Also covers the check helpers.
// Layer: script/ (ScriptDriver, checks, runScript) on top of runtime/ and sim/.
// Run only these tests: ctest --test-dir build -R ScriptDriver

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <tuple>
#include <variant>
#include <vector>

#include "kernels/registry.h"
#include "runtime/current_machine.h"
#include "runtime/sim_runtime.h"
#include "script/check.h"
#include "script/driver.h"
#include "script/program.h"
#include "script/run.h"
#include "sim/host_driver.h"
#include "sim/machine.h"
#include "sim/timing.h"
#include "trace/trace.h"

namespace tickrt {
namespace {

std::string readFile(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  EXPECT_TRUE(in.good()) << "cannot open " << path;
  std::stringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

std::string example(const std::string& name) { return readFile(std::string(TICKRT_SOURCE_DIR "/examples/") + name); }

std::shared_ptr<const Program> parse(const std::string& source) {
  auto r = parseScript(source, KernelRegistry::builtin());
  if (const auto* e = std::get_if<ScriptError>(&r)) {
    ADD_FAILURE() << "parse error at line " << e->line << ": " << e->message;
    return std::make_shared<const Program>();
  }
  return std::make_shared<const Program>(std::move(std::get<Program>(r)));
}

ScriptDriver& install(Machine& m, const std::string& source) {
  m.setDriver(std::make_unique<ScriptDriver>(parse(source)));
  return static_cast<ScriptDriver&>(*m.driver());
}

bool done(HostStatus s) { return s == HostStatus::Finished || s == HostStatus::Failed; }

void runToEnd(Machine& m) {
  while (!done(m.driver()->status())) {
    if (!m.advanceToNextEvent()) break;
  }
}

void drain(Machine& m) {
  while (m.advanceToNextEvent()) {
  }
}

uint32_t kernelId(const char* name) { return *KernelRegistry::builtin().find(name); }

uint32_t defaultGrid(const char* name, std::vector<uint64_t> words) {
  return KernelRegistry::builtin().at(kernelId(name)).default_grid(words);
}

uint64_t word(const void* p) { return reinterpret_cast<uintptr_t>(p); }

// hello.tks through the C API: the same calls in the same order, simHostWrite instead of init.
void helloThroughCApi() {
  constexpr size_t n = 1024, bytes = n * sizeof(float);
  const std::vector<float> input(n, 0.5f);
  void *xh = nullptr, *yh = nullptr, *x = nullptr, *y = nullptr;
  ASSERT_EQ(simMallocHost(&xh, bytes), simSuccess);
  ASSERT_EQ(simHostWrite(xh, input.data(), bytes), simSuccess);
  ASSERT_EQ(simMallocHost(&yh, bytes), simSuccess);
  ASSERT_EQ(simMalloc(&x, bytes), simSuccess);
  ASSERT_EQ(simMalloc(&y, bytes), simSuccess);
  ASSERT_EQ(simMemcpyAsync(x, xh, bytes, simMemcpyHostToDevice, nullptr), simSuccess);
  const uint64_t args[] = {word(x), word(y), n};
  const uint32_t grid = defaultGrid("relu", {0, 0, n});
  ASSERT_EQ(simLaunchKernel(kernelId("relu"), {grid, 1, 1}, args, 3, nullptr), simSuccess);
  ASSERT_EQ(simMemcpyAsync(yh, y, bytes, simMemcpyDeviceToHost, nullptr), simSuccess);
  ASSERT_EQ(simDeviceSynchronize(), simSuccess);
}

std::vector<std::string> apiNames(const TraceLog& t) {
  std::vector<std::string> out;
  for (const auto& e : t.events()) {
    if (e.comp == TraceComp::HostApi) out.push_back(e.name);
  }
  return out;
}

size_t countApi(const TraceLog& t, const std::string& name) {
  size_t n = 0;
  for (const auto& e : t.events()) n += e.comp == TraceComp::HostApi && e.name == name;
  return n;
}

// The host-side events (HostApi, Alloc, Ring, Mmio) in order. Alloc names carry the label, which
// is the script name for scripts and the address for the C API, so they are compared by kind only.
using HostEvent = std::tuple<uint64_t, TraceComp, int, uint32_t, int, std::string>;
std::vector<HostEvent> hostEvents(const TraceLog& t) {
  std::vector<HostEvent> out;
  for (const auto& e : t.events()) {
    if (e.comp != TraceComp::HostApi && e.comp != TraceComp::Alloc && e.comp != TraceComp::Ring &&
        e.comp != TraceComp::Mmio) {
      continue;
    }
    out.emplace_back(e.cycle, e.comp, e.device, e.lane, e.stream_id, e.comp == TraceComp::Alloc ? "" : e.name);
  }
  return out;
}

struct Interval {
  uint64_t begin = 0, end = 0;
};

// Begin/End intervals of one component's jobs, keyed by task id.
std::map<uint64_t, Interval> intervals(const TraceLog& t, TraceComp comp, const std::string& name) {
  std::map<uint64_t, Interval> out;
  for (const auto& e : t.events()) {
    if (e.comp != comp || e.name != name) continue;
    if (e.kind == TraceKind::Begin) out[e.task_id].begin = e.cycle;
    if (e.kind == TraceKind::End) out[e.task_id].end = e.cycle;
  }
  return out;
}

TEST(ScriptDriver, HelloPasses) {
  const RunResult r = runScript(example("hello.tks"));
  ASSERT_FALSE(r.error) << r.error->message;
  EXPECT_FALSE(r.hung);
  ASSERT_EQ(r.checks.size(), 1u);
  for (const auto& c : r.checks) EXPECT_TRUE(c.passed) << "line " << c.line << ": " << c.message;
  EXPECT_GT(r.final_cycle, 0u);
}

TEST(ScriptDriver, MatchesCApiTiming) {
  const RunResult r = runScript(example("hello.tks"));
  ASSERT_FALSE(r.error);
  Machine m;
  ScopedCurrentMachine g(m);
  helloThroughCApi();
  EXPECT_EQ(r.final_cycle, currentMachine().cycle());
}

TEST(ScriptDriver, RuntimeErrorReportsLine) {
  Machine m;
  ScriptDriver& d = install(m, "alloc big, 16777216");
  runToEnd(m);
  EXPECT_EQ(d.status(), HostStatus::Failed);
  ASSERT_TRUE(d.error());
  EXPECT_EQ(d.error()->line, 1);
  EXPECT_NE(d.error()->message.find("simErrorMemoryAllocation"), std::string::npos) << d.error()->message;
  EXPECT_EQ(d.error()->message, "line 1: simMalloc failed: simErrorMemoryAllocation: out of memory");
  EXPECT_EQ(d.pc(), 0u);
  EXPECT_EQ(d.currentLine(), 1);
}

TEST(ScriptDriver, FaultDuringRetryMatchesCApi) {
  MachineConfig cfg;
  cfg.device.host_launch_cycles = 1;
  const std::string source = "alloc x, 1024\nstream s\nlaunch relu(x, x, 4194304), s\nfree x\n";

  Machine ms(cfg);
  ScriptDriver& d = install(ms, source);
  runToEnd(ms);
  ASSERT_EQ(d.status(), HostStatus::Failed);
  ASSERT_TRUE(d.error());
  EXPECT_EQ(d.error()->line, 4);
  EXPECT_NE(d.error()->message.find("simFree failed: simErrorIllegalAddress"), std::string::npos)
      << d.error()->message;
  EXPECT_GT(d.retryCount(), 0u);
  EXPECT_EQ(d.pc(), 3u);
  EXPECT_EQ(countApi(ms.trace(), "simFree"), 1u);

  Machine mc(cfg);
  ScopedCurrentMachine g(mc);
  void* x = nullptr;
  simStream_t s = nullptr;
  ASSERT_EQ(simMalloc(&x, 1024), simSuccess);
  ASSERT_EQ(simStreamCreate(&s), simSuccess);
  const uint64_t args[] = {word(x), word(x), 4194304};
  const uint32_t grid = defaultGrid("relu", {0, 0, 4194304});
  ASSERT_EQ(simLaunchKernel(kernelId("relu"), {grid, 1, 1}, args, 3, s), simSuccess);
  EXPECT_EQ(simFree(x), simErrorIllegalAddress);
  EXPECT_EQ(countApi(mc.trace(), "simFree"), 1u);

  ASSERT_TRUE(d.finishedCycle());
  EXPECT_EQ(*d.finishedCycle(), mc.cycle());
}

TEST(ScriptDriver, FailureMatchesCApiTiming) {
  Machine m;
  ScriptDriver& d = install(m, "alloc a, 1024\nalloc big, 16777216\nstream s");
  m.runUntil(601);  // executes cycle 600
  EXPECT_EQ(d.status(), HostStatus::Busy);
  EXPECT_FALSE(d.error());
  runToEnd(m);
  EXPECT_EQ(d.status(), HostStatus::Failed);
  ASSERT_TRUE(d.error());
  EXPECT_EQ(d.error()->line, 2);
  EXPECT_EQ(d.pc(), 1u);
  ASSERT_TRUE(d.finishedCycle());
  EXPECT_EQ(*d.finishedCycle(), 1000u);

  const RunResult r = runScript("alloc a, 1024\nalloc big, 16777216\nstream s");
  EXPECT_EQ(r.final_cycle, 1000u);
  ASSERT_TRUE(r.error);
  EXPECT_EQ(r.error->line, 2);

  Machine mc;
  ScopedCurrentMachine g(mc);
  void *a = nullptr, *big = nullptr;
  ASSERT_EQ(simMalloc(&a, 1024), simSuccess);
  EXPECT_EQ(simMalloc(&big, 16777216), simErrorMemoryAllocation);
  EXPECT_EQ(currentMachine().cycle(), 1000u);
}

TEST(ScriptDriver, CheckFailureIsReported) {
  const RunResult r = runScript("host a, 16, seq\nhost b, 16\ncheck b == relu_ref(a)\n");
  ASSERT_FALSE(r.error);
  ASSERT_EQ(r.checks.size(), 1u);
  EXPECT_EQ(r.checks[0].line, 3);
  EXPECT_FALSE(r.checks[0].passed);
  EXPECT_NE(r.checks[0].message.find("differs"), std::string::npos) << r.checks[0].message;
  EXPECT_EQ(r.checks[0].message, "element 1 differs: got 0, expected 1");
}

TEST(ScriptDriver, TwoStreamsOverlap) {
  Machine m;
  ScriptDriver& d = install(m, example("two_streams.tks"));
  runToEnd(m);
  ASSERT_EQ(d.status(), HostStatus::Finished);
  for (const auto& c : d.checks()) EXPECT_TRUE(c.passed) << "line " << c.line << ": " << c.message;
  const int s1 = static_cast<int>(d.bindings().at("s1"));
  const int s2 = static_cast<int>(d.bindings().at("s2"));

  std::map<uint64_t, int> stream_of;
  for (const auto& t : m.runtime().tasks()) stream_of[t.id] = t.stream;
  std::optional<Interval> relu_a, h2d_b;
  for (const auto& [task, iv] : intervals(m.trace(), TraceComp::Compute, "relu")) {
    if (stream_of[task] == s1) relu_a = iv;
  }
  for (const auto& [task, iv] : intervals(m.trace(), TraceComp::Dma, "H2D 65536B")) {
    if (stream_of[task] == s2) h2d_b = iv;
  }
  ASSERT_TRUE(relu_a);
  ASSERT_TRUE(h2d_b);
  EXPECT_LT(relu_a->begin, h2d_b->end);
  EXPECT_LT(h2d_b->begin, relu_a->end);
}

TEST(ScriptDriver, RingRetrySkipEqualsTick) {
  MachineConfig cfg;
  cfg.device.host_launch_cycles = 1;
  std::string source = "alloc x, 4096\nstream s\n";
  for (int i = 0; i < 70; ++i) source += "memset x, 0, s\n";

  Machine skip(cfg);
  ScriptDriver& ds = install(skip, source);
  runToEnd(skip);
  drain(skip);

  Machine tick(cfg);
  ScriptDriver& dt = install(tick, source);
  while (!done(dt.status())) tick.step();
  while (tick.nextEventCycle() != kNever) tick.step();

  ASSERT_EQ(ds.status(), HostStatus::Finished);
  ASSERT_EQ(dt.status(), HostStatus::Finished);
  EXPECT_GT(ds.retryCount(), 0u);
  EXPECT_EQ(ds.retryCount(), dt.retryCount());
  EXPECT_EQ(ds.finishedCycle(), dt.finishedCycle());
  EXPECT_EQ(skip.cycle(), tick.cycle());
  EXPECT_EQ(skip.stateHash(), tick.stateHash());
  EXPECT_EQ(skip.trace().hash(), tick.trace().hash());
}

TEST(ScriptDriver, OneApiEventPerStatement) {
  const std::string source = example("hello.tks");
  const auto program = parse(source);
  std::vector<std::string> want;
  for (const auto& ins : program->instructions) {
    if (ins.op == ScriptOp::Check) continue;
    const std::string cpp = cppEquivalent(*program, ins);
    want.push_back(cpp.substr(0, cpp.find('(')));
  }
  const RunResult r = runScript(source);
  ASSERT_FALSE(r.error);
  EXPECT_EQ(apiNames(r.trace), want);

  Machine m;
  ScopedCurrentMachine g(m);
  helloThroughCApi();
  EXPECT_EQ(hostEvents(r.trace), hostEvents(m.trace()));
}

TEST(ScriptDriver, CloneContinuesIdentically) {
  const std::string source = example("hello.tks");
  Machine a;
  install(a, source);
  a.runUntil(4000);
  ASSERT_FALSE(done(a.driver()->status()));

  Machine b;
  b.restoreCore(a.saveCore());
  b.setDriver(a.driver()->clone());
  EXPECT_EQ(a.stateHash(), b.stateHash());
  runToEnd(a);
  runToEnd(b);
  const auto& da = static_cast<const ScriptDriver&>(*a.driver());
  const auto& db = static_cast<const ScriptDriver&>(*b.driver());
  EXPECT_EQ(da.status(), HostStatus::Finished);
  EXPECT_EQ(da.finishedCycle(), db.finishedCycle());
  EXPECT_EQ(a.stateHash(), b.stateHash());
}

TEST(ScriptDriver, InitValues) {
  Machine m;
  ScriptDriver& d = install(m, "host r, 4096, rand\nhost r2, 4096, rand\nhost q, 16, seq\nhost z, 8, zero");
  runToEnd(m);
  ASSERT_EQ(d.status(), HostStatus::Finished);
  auto floats = [&](const std::string& name, size_t n) {
    std::vector<float> v(n);
    m.hostMemory().read(d.bindings().at(name) & ((1ull << 56) - 1),
                        std::span<uint8_t>(reinterpret_cast<uint8_t*>(v.data()), n * sizeof(float)));
    return v;
  };
  const auto r = floats("r", 1024);
  bool neg = false, pos = false;
  for (float f : r) {
    EXPECT_GE(f, -1.0f);
    EXPECT_LT(f, 1.0f);
    neg |= f < 0;
    pos |= f > 0;
  }
  EXPECT_TRUE(neg && pos);
  EXPECT_NE(r, floats("r2", 1024));  // seeded by the name
  EXPECT_EQ(floats("q", 4), (std::vector<float>{0, 1, 2, 3}));
  EXPECT_EQ(floats("z", 2), (std::vector<float>{0, 0}));

  // The same name gives the same values in another run.
  Machine m2;
  ScriptDriver& d2 = install(m2, "host r, 4096, rand");
  runToEnd(m2);
  std::vector<float> again(1024);
  m2.hostMemory().read(d2.bindings().at("r") & ((1ull << 56) - 1),
                       std::span<uint8_t>(reinterpret_cast<uint8_t*>(again.data()), 4096));
  EXPECT_EQ(again, r);
}

TEST(ScriptDriver, FloatsClose) {
  std::string why;
  const std::vector<float> a{1.0f, 2.0f, 100.0f};
  EXPECT_TRUE(floatsClose(a, std::vector<float>{1.00005f, 2.0f, 100.009f}, &why)) << why;
  EXPECT_FALSE(floatsClose(a, std::vector<float>{1.0f, 2.001f, 100.0f}, &why));
  EXPECT_EQ(why, "element 1 differs: got 2, expected 2.001");
  EXPECT_FALSE(floatsClose(a, std::vector<float>{1.0f}, &why));
  EXPECT_EQ(why, "length differs: got 3, expected 1");
  const float nan = std::numeric_limits<float>::quiet_NaN();
  EXPECT_FALSE(floatsClose(std::vector<float>{nan}, std::vector<float>{0.0f}, nullptr));
}

TEST(ScriptDriver, FloatsCloseNonFinite) {
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  std::string why;
  EXPECT_FALSE(floatsClose(std::vector<float>{0.0f}, std::vector<float>{inf}, &why));
  EXPECT_EQ(why, "element 0 differs: got 0, expected inf");
  EXPECT_FALSE(floatsClose(std::vector<float>{-inf}, std::vector<float>{inf}, nullptr));
  EXPECT_FALSE(floatsClose(std::vector<float>{1.0f}, std::vector<float>{nan}, nullptr));
  EXPECT_FALSE(floatsClose(std::vector<float>{inf}, std::vector<float>{1e38f}, nullptr));
  EXPECT_TRUE(floatsClose(std::vector<float>{inf, -inf}, std::vector<float>{inf, -inf}, &why)) << why;
}

TEST(ScriptDriver, ReadScriptFile) {
  const auto hello = readScriptFile(TICKRT_SOURCE_DIR "/examples/hello.tks");
  ASSERT_TRUE(hello);
  EXPECT_EQ(*hello, example("hello.tks"));
  EXPECT_FALSE(readScriptFile(TICKRT_SOURCE_DIR "/examples"));
  EXPECT_FALSE(readScriptFile(TICKRT_SOURCE_DIR "/examples/does_not_exist.tks"));

  // An empty file is an empty script, not an unreadable one.
  const std::string empty = ::testing::TempDir() + "tickrt_empty_script.tks";
  std::ofstream(empty, std::ios::binary | std::ios::trunc).close();
  const auto e = readScriptFile(empty);
  ASSERT_TRUE(e);
  EXPECT_EQ(*e, "");
}

TEST(ScriptDriver, EvalCheckExpr) {
  const auto read = [](const std::string& name) {
    if (name == "x") return std::vector<float>{-1.0f, 2.0f, -3.0f, 4.0f};
    return std::vector<float>{10.0f, 20.0f};
  };
  Expr x{Expr::Kind::Name, "x", 0, 0, {}};
  Expr relu{Expr::Kind::Call, "relu_ref", 0, 0, {x}};
  const auto r = evalCheckExpr(relu, read);
  ASSERT_TRUE(std::holds_alternative<std::vector<float>>(r));
  EXPECT_EQ(std::get<std::vector<float>>(r), (std::vector<float>{0.0f, 2.0f, 0.0f, 4.0f}));

  Expr b{Expr::Kind::Name, "b", 0, 0, {}};
  Expr two{Expr::Kind::Int, "2", 2, 0, {}};
  Expr bias{Expr::Kind::Call, "bias_add_ref", 0, 0, {x, b, two, two}};
  const auto rb = evalCheckExpr(bias, read);
  ASSERT_TRUE(std::holds_alternative<std::vector<float>>(rb));
  EXPECT_EQ(std::get<std::vector<float>>(rb), (std::vector<float>{9.0f, 22.0f, 7.0f, 24.0f}));

  Expr bad{Expr::Kind::Call, "add_ref", 0, 0, {x, b}};
  const auto e = evalCheckExpr(bad, read);
  ASSERT_TRUE(std::holds_alternative<std::string>(e));
  EXPECT_NE(std::get<std::string>(e).find("size mismatch"), std::string::npos);

  Expr unknown{Expr::Kind::Call, "nope_ref", 0, 0, {x}};
  EXPECT_TRUE(std::holds_alternative<std::string>(evalCheckExpr(unknown, read)));
}

TEST(ScriptDriver, ParseErrorOnlySetsError) {
  const RunResult r = runScript("alloc x, 64\nfrobnicate x\n");
  ASSERT_TRUE(r.error);
  EXPECT_EQ(r.error->line, 2);
  EXPECT_TRUE(r.checks.empty());
  EXPECT_EQ(r.final_cycle, 0u);
  EXPECT_FALSE(r.hung);
  EXPECT_EQ(r.trace.size(), 0u);
}

}  // namespace
}  // namespace tickrt
