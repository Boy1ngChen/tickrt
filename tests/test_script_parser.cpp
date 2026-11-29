// Tests for the script layer's parser (script/program.h).
//
// Proves that parseScript turns .tks text into the right Program (the spec example, byte
// products, default grids, CRLF and trailing spaces, an empty script), that a bad line is
// rejected with its line number and the expected message (undefined or redeclared names,
// wrong kinds, kernel argument counts, copy sizes, reference expressions), that comments and
// blank lines keep line numbers, and that cppEquivalent prints the expected C++ call for
// every statement.
//
// Run only these: ./build/tickrt_tests --gtest_filter='ScriptParser.*'

#include <string>
#include <variant>
#include <vector>

#include <gtest/gtest.h>

#include "kernels/registry.h"
#include "script/program.h"

using namespace tickrt;

namespace {

std::variant<Program, ScriptError> parse(std::string_view src) {
  return parseScript(src, KernelRegistry::builtin());
}

Program parseOk(std::string_view src) {
  auto r = parse(src);
  if (auto* e = std::get_if<ScriptError>(&r)) {
    ADD_FAILURE() << "unexpected error at line " << e->line << ": " << e->message;
    return {};
  }
  return std::get<Program>(std::move(r));
}

ScriptError parseErr(std::string_view src) {
  auto r = parse(src);
  if (auto* e = std::get_if<ScriptError>(&r)) return *e;
  ADD_FAILURE() << "expected a parse error for:\n" << src;
  return {};
}

void expectError(std::string_view src, int line, const std::string& fragment) {
  const ScriptError e = parseErr(src);
  EXPECT_EQ(e.line, line) << src;
  EXPECT_NE(e.message.find(fragment), std::string::npos) << "message: " << e.message << "\nwanted: " << fragment;
}

constexpr const char* kSpecExample = R"(host   xh, 3136, rand       # pinned host memory, random init
host   yh, 3136, zero
alloc  x, 3136              # device memory
stream s1
stream s2
event  e0
copy   x <- xh, s1          # async copy
record e0, s1
wait   s2, e0               # s2 waits for s1's copy
launch relu(x, x, 784), s2
copy   yh <- x, s2
sync   s2                   # or: sync device
check  yh == relu_ref(xh)   # compare with the CPU reference
)";

}  // namespace

TEST(ScriptParser, ParsesSpecExample) {
  const Program p = parseOk(kSpecExample);
  ASSERT_EQ(p.instructions.size(), 13u);
  const std::vector<ScriptOp> ops = {
      ScriptOp::Host,   ScriptOp::Host, ScriptOp::Alloc,  ScriptOp::Stream, ScriptOp::Stream,
      ScriptOp::Event,  ScriptOp::Copy, ScriptOp::Record, ScriptOp::Wait,   ScriptOp::Launch,
      ScriptOp::Copy,   ScriptOp::Sync, ScriptOp::Check,
  };
  for (size_t i = 0; i < ops.size(); ++i) {
    EXPECT_EQ(p.instructions[i].op, ops[i]) << "instruction " << i;
    EXPECT_EQ(p.instructions[i].line, static_cast<int>(i) + 1);
  }
  const Instruction& host = p.instructions[0];
  EXPECT_EQ(host.names, std::vector<std::string>{"xh"});
  EXPECT_EQ(host.bytes, 3136u);
  EXPECT_EQ(host.init, "rand");
  EXPECT_EQ(host.source, "host   xh, 3136, rand");
  EXPECT_EQ(p.instructions[1].init, "zero");

  const Instruction& copy = p.instructions[6];
  EXPECT_EQ(copy.names, (std::vector<std::string>{"x", "xh"}));
  EXPECT_EQ(copy.bytes, 3136u);
  EXPECT_EQ(copy.stream, "s1");

  EXPECT_EQ(p.instructions[7].names, std::vector<std::string>{"e0"});
  EXPECT_EQ(p.instructions[7].stream, "s1");
  EXPECT_EQ(p.instructions[8].names, std::vector<std::string>{"e0"});
  EXPECT_EQ(p.instructions[8].stream, "s2");

  const Instruction& launch = p.instructions[9];
  EXPECT_EQ(launch.kernel, "relu");
  EXPECT_EQ(launch.grid, 4u);
  EXPECT_EQ(launch.stream, "s2");
  EXPECT_TRUE(launch.names.empty());
  ASSERT_EQ(launch.args.size(), 3u);
  EXPECT_EQ(launch.args[0].kind, Expr::Kind::Name);
  EXPECT_EQ(launch.args[0].text, "x");
  EXPECT_EQ(launch.args[2].kind, Expr::Kind::Int);
  EXPECT_EQ(launch.args[2].i, 784);

  EXPECT_EQ(p.instructions[11].names, std::vector<std::string>{"s2"});
  EXPECT_EQ(p.instructions[11].stream, "s2");

  const Instruction& check = p.instructions[12];
  EXPECT_EQ(check.names, std::vector<std::string>{"yh"});
  ASSERT_EQ(check.args.size(), 1u);
  EXPECT_EQ(check.args[0].kind, Expr::Kind::Call);
  EXPECT_EQ(check.args[0].text, "relu_ref");
  ASSERT_EQ(check.args[0].args.size(), 1u);
  EXPECT_EQ(check.args[0].args[0].text, "xh");

  ASSERT_EQ(p.symbols.size(), 6u);
  EXPECT_EQ(p.symbols.at("xh").kind, Symbol::Kind::HostBuffer);
  EXPECT_EQ(p.symbols.at("x").kind, Symbol::Kind::DeviceBuffer);
  EXPECT_EQ(p.symbols.at("x").bytes, 3136u);
  EXPECT_EQ(p.symbols.at("x").decl_line, 3);
  EXPECT_EQ(p.symbols.at("s1").kind, Symbol::Kind::Stream);
  EXPECT_EQ(p.symbols.at("e0").kind, Symbol::Kind::Event);
}

TEST(ScriptParser, BytesProduct) {
  const Program p = parseOk("alloc w, 784*128*4");
  ASSERT_EQ(p.instructions.size(), 1u);
  EXPECT_EQ(p.instructions[0].bytes, 401408u);
  EXPECT_EQ(p.symbols.at("w").bytes, 401408u);
}

TEST(ScriptParser, UndefinedName) { expectError("copy x <- nope", 1, "undefined name: nope"); }

TEST(ScriptParser, CopySizeMismatchIsError) {
  const ScriptError e = parseErr("host a, 16\nalloc b, 8\ncopy b <- a");
  EXPECT_EQ(e.line, 3);
  EXPECT_NE(e.message.find("size mismatch"), std::string::npos) << e.message;
  EXPECT_EQ(e.message, "size mismatch: b is 8 bytes, a is 16 bytes");
}

TEST(ScriptParser, KernelArgCount) {
  const ScriptError e = parseErr("alloc x, 16\nlaunch relu(x)");
  EXPECT_EQ(e.line, 2);
  EXPECT_EQ(e.message, "argument count mismatch: relu takes 3, got 1");
}

TEST(ScriptParser, Redeclare) {
  const ScriptError e = parseErr("stream s\nstream s");
  EXPECT_EQ(e.line, 2);
  EXPECT_EQ(e.message, "redeclared: s");
}

TEST(ScriptParser, ReferenceExprChecked) {
  const std::string decls = "host a, 24\nhost b, 24\nhost y, 16\n";
  expectError(decls + "check y == matmul_ref(a, b, 2, 2)", 4,
              "reference argument count mismatch: matmul_ref takes 5, got 4");
  expectError(decls + "check y == matmul_ref(a, 2, 2, 2, 2)", 4, "expected a host buffer or reference call");
  expectError(decls + "check y == matmul_ref(a, b, 2, 2, 2)", 4,
              "size mismatch: matmul_ref a has 6 floats, expected M*K = 4");
  expectError(decls + "check y == relu_ref(a)", 4, "size mismatch: check y has 4 floats, expression has 6");
  expectError(decls + "check y == matmul_ref(a, b, 4294967296, 4294967296, 1)", 4, "size overflow");
  expectError(decls + "check y == softmax_ref(a, 0, 6)", 4, "expected a positive integer");
}

TEST(ScriptParser, CommentsAndBlankLinesKeepLineNumbers) {
  const ScriptError e = parseErr("# a comment\n\nbogus x");
  EXPECT_EQ(e.line, 3);
  EXPECT_EQ(e.message, "unknown statement: bogus");
}

TEST(ScriptParser, CppEquivalent) {
  const Program p = parseOk("host xh, 3136\nalloc x, 3136\nstream s1\ncopy x <- xh, s1\nlaunch relu(x, x, 784), s1");
  ASSERT_EQ(p.instructions.size(), 5u);
  EXPECT_EQ(cppEquivalent(p, p.instructions[3]), "simMemcpyAsync(x, xh, 3136, simMemcpyHostToDevice, s1);");
  EXPECT_NE(cppEquivalent(p, p.instructions[4]).find("{4, 1, 1}"), std::string::npos);
}

// Beyond the plan's list: the remaining statement forms and error messages.

TEST(ScriptParser, CppEquivalentEveryStatement) {
  const Program p = parseOk(
      "host h, 64, seq\n"         // 0
      "alloc d, 64\n"             // 1
      "alloc d2, 64\n"            // 2
      "stream s\n"                // 3
      "event e\n"                 // 4
      "copy h <- d\n"             // 5
      "copy d2 <- d, default\n"   // 6
      "memset d, 255, s\n"        // 7
      "launch fill(d, 16, -1.5), grid=7\n"  // 8
      "record e\n"                // 9
      "wait s, e\n"               // 10
      "sync s\n"                  // 11
      "sync e\n"                  // 12
      "sync device\n"             // 13
      "sync default\n"            // 14
      "check h == relu_ref(h)\n"  // 15
      "free d\n"                  // 16
      "free h\n");                // 17
  ASSERT_EQ(p.instructions.size(), 18u);
  const std::vector<std::string> want = {
      "simMallocHost(&h, 64);",
      "simMalloc(&d, 64);",
      "simMalloc(&d2, 64);",
      "simStreamCreate(&s);",
      "simEventCreate(&e);",
      "simMemcpyAsync(h, d, 64, simMemcpyDeviceToHost, nullptr);",
      "simMemcpyAsync(d2, d, 64, simMemcpyDeviceToDevice, nullptr);",
      "simMemsetAsync(d, 255, 64, s);",
      "simLaunchKernel(k_fill, {7, 1, 1}, args, 3, nullptr);  // args: d, 16, -1.5",
      "simEventRecord(e, nullptr);",
      "simStreamWaitEvent(s, e);",
      "simStreamSynchronize(s);",
      "simEventSynchronize(e);",
      "simDeviceSynchronize();",
      "simStreamSynchronize(nullptr);",
      "// check: h matches the reference",
      "simFree(d);",
      "simFreeHost(h);",
  };
  for (size_t i = 0; i < want.size(); ++i) {
    EXPECT_EQ(cppEquivalent(p, p.instructions[i]), want[i]) << "instruction " << i;
  }

  EXPECT_EQ(p.instructions[0].init, "seq");
  EXPECT_EQ(p.instructions[6].stream, "");
  EXPECT_EQ(p.instructions[7].byte_value, 255);
  EXPECT_EQ(p.instructions[7].bytes, 64u);
  EXPECT_EQ(p.instructions[8].grid, 7u);
  ASSERT_EQ(p.instructions[8].args.size(), 3u);
  EXPECT_EQ(p.instructions[8].args[2].kind, Expr::Kind::Float);
  EXPECT_DOUBLE_EQ(p.instructions[8].args[2].f, -1.5);
  EXPECT_EQ(p.instructions[13].names, std::vector<std::string>{"device"});
  EXPECT_EQ(p.instructions[14].names, std::vector<std::string>{"default"});
  EXPECT_EQ(p.instructions[14].stream, "");
}

TEST(ScriptParser, DefaultGridFollowsKernel) {
  const Program p = parseOk(
      "alloc a, 4096\nalloc b, 4096\nalloc c, 4096\n"
      "launch matmul(a, b, c, 32, 32, 1)\n"
      "launch softmax(a, c, 8, 128), grid=1\n"
      "launch softmax(a, c, 8, 128)\n");
  EXPECT_EQ(p.instructions[3].grid, 4u);  // ceil(32/16) * ceil(32/16)
  EXPECT_EQ(p.instructions[4].grid, 1u);
  EXPECT_EQ(p.instructions[5].grid, 8u);  // one block per row
}

TEST(ScriptParser, ReferenceExprNested) {
  const Program p = parseOk(
      "host x, 8*784*4\nhost w, 784*128*4\nhost bias, 128*4\nhost y, 8*128*4\n"
      "check y == relu_ref(bias_add_ref(matmul_ref(x, w, 8, 128, 784), bias, 8, 128))\n"
      "check y == softmax_ref(add_ref(y, y), 8, 128)\n");
  ASSERT_EQ(p.instructions.size(), 6u);
  const Expr& e = p.instructions[4].args[0];
  EXPECT_EQ(e.text, "relu_ref");
  ASSERT_EQ(e.args.size(), 1u);
  EXPECT_EQ(e.args[0].text, "bias_add_ref");
  ASSERT_EQ(e.args[0].args.size(), 4u);
  EXPECT_EQ(e.args[0].args[0].text, "matmul_ref");
  EXPECT_EQ(e.args[0].args[0].args[4].kind, Expr::Kind::Int);
  EXPECT_EQ(e.args[0].args[0].args[4].i, 784);
}

TEST(ScriptParser, ReferenceExprErrors) {
  const std::string decls = "host a, 24\nhost b, 16\nalloc d, 24\nstream s\nhost odd, 6\n";
  expectError(decls + "check a == add_ref(a, b)", 6, "size mismatch: add_ref b has 4 floats, expected 6");
  expectError(decls + "check a == bias_add_ref(a, b, 2, 3)", 6,
              "size mismatch: bias_add_ref b has 4 floats, expected cols = 3");
  expectError(decls + "check a == bias_add_ref(b, b, 2, 3)", 6,
              "size mismatch: bias_add_ref x has 4 floats, expected rows*cols = 6");
  expectError(decls + "check a == softmax_ref(a, 2, 2)", 6,
              "size mismatch: softmax_ref x has 6 floats, expected rows*cols = 4");
  expectError(decls + "check a == gelu_ref(a)", 6, "unknown reference function: gelu_ref");
  expectError(decls + "check a == relu_ref(d)", 6, "d is a device buffer, expected a host buffer");
  expectError(decls + "check d == relu_ref(a)", 6, "d is a device buffer, expected a host buffer");
  expectError(decls + "check a == relu_ref(nope)", 6, "undefined name: nope");
  expectError(decls + "check a == softmax_ref(a, 2.0, 3)", 6, "expected a positive integer");
  expectError(decls + "check a == softmax_ref(a, rows, 3)", 6, "expected a positive integer");
  expectError(decls + "check a == relu_ref(1.5)", 6, "expected a host buffer or reference call");
  expectError(decls + "check a == 3", 6, "expected a host buffer or reference call");
  expectError(decls + "check odd == odd", 6, "odd is 6 bytes, not a multiple of 4");
  expectError(decls + "check a == relu_ref(s)", 6, "s is a stream, expected a host buffer");
}

TEST(ScriptParser, StatementErrors) {
  expectError("stream s\nalloc x, 16\ncopy x <- s", 3, "s is a stream, expected a buffer");
  expectError("event e\nalloc x, 16\nrecord x", 3, "x is a device buffer, expected an event");
  expectError("event e\nrecord e, e", 2, "e is an event, expected a stream");
  expectError("stream s\nwait s, s", 2, "s is a stream, expected an event");
  expectError("alloc x, 16\nsync x", 2, "x is a device buffer, expected a stream or an event");
  expectError("alloc x, 16\nlaunch gelu(x, x, 4)", 2, "unknown kernel: gelu");
  expectError("stream s\nlaunch relu(s, s, 4)", 2, "s is a stream, expected a buffer");
  expectError("host h, 16, ones", 1, "unknown init: ones");
  expectError("alloc x, 0", 1, "expected a positive integer");
  expectError("alloc x, 4294967296*4294967296", 1, "size overflow");
  expectError("alloc x, 99999999999999999999", 1, "size overflow");
  expectError("alloc x, 16\nmemset x, 256", 2, "expected a byte value (0-255)");
  expectError("alloc x, 16\nlaunch relu(x, x, 4), grid=0", 2, "expected a positive integer");
  expectError("alloc x, 16\nlaunch relu(x, x, 4), grid=4294967296", 2, "size overflow");
  expectError("stream default", 1, "reserved name: default");
  expectError("alloc device, 4", 1, "reserved name: device");
  expectError("host x, 16\nalloc x, 16", 2, "redeclared: x");
  expectError("alloc x, 16 extra", 1, "unexpected 'extra'");
  expectError("alloc x 16", 1, "expected ','");
  expectError("alloc x, 16\ncopy x x", 2, "expected '<-'");
  expectError("alloc", 1, "expected a name");
  expectError("alloc x, 16\nlaunch relu(x, x, 4", 2, "expected ')'");
  expectError("alloc x, 16 $", 1, "unexpected character: $");
}

TEST(ScriptParser, CrLfAndTrailingSpaces) {
  const Program p = parseOk("  alloc x, 16   \r\n\r\n   # only a comment\r\nstream s\t\r\n");
  ASSERT_EQ(p.instructions.size(), 2u);
  EXPECT_EQ(p.instructions[0].source, "alloc x, 16");
  EXPECT_EQ(p.instructions[1].line, 4);
  EXPECT_EQ(p.instructions[1].source, "stream s");
}

TEST(ScriptParser, EmptySource) {
  const Program p = parseOk("");
  EXPECT_TRUE(p.instructions.empty());
  EXPECT_TRUE(p.symbols.empty());
}

TEST(ScriptParser, HostToHostCopyUsesDefaultKind) {
  // simMemcpyKind has no host-to-host value; the runtime infers and rejects the direction.
  const Program p = parseOk("host a, 16\nhost b, 16\ncopy b <- a");
  EXPECT_EQ(cppEquivalent(p, p.instructions[2]), "simMemcpyAsync(b, a, 16, simMemcpyDefault, nullptr);");
}
