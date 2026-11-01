#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "kernels/registry.h"

namespace tickrt {

enum class ScriptOp : uint8_t { Host, Alloc, Free, Stream, Event, Copy, Memset, Launch, Record, Wait, Sync, Check };

// A launch argument or a check expression.
//   Name:  text = the name.
//   Int:   text = the literal, i = its value.
//   Float: text = the literal, f = its value (a literal with a decimal point).
//   Call:  text = the reference function (relu_ref, add_ref, ...), args = its arguments.
struct Expr {
  enum class Kind : uint8_t { Name, Int, Float, Call } kind = Kind::Name;
  std::string text;
  int64_t i = 0;
  double f = 0;
  std::vector<Expr> args;
};

struct Symbol {
  enum class Kind : uint8_t { HostBuffer, DeviceBuffer, Stream, Event } kind = Kind::HostBuffer;
  uint64_t bytes = 0;  // buffers only
  int decl_line = 0;
};

// One script statement. Per op:
//   Host    names {N}, bytes, init ("zero", "rand" or "seq")
//   Alloc   names {N}, bytes
//   Free    names {N} (a host or device buffer)
//   Stream  names {N}            Event  names {N}
//   Copy    names {D, S}, bytes = size of S, stream
//   Memset  names {N}, bytes = size of N, byte_value, stream
//   Launch  names {}, kernel, args (Name / Int / Float), grid (explicit or the kernel's default_grid), stream
//   Record  names {E}, stream
//   Wait    names {E}, stream = the waiting stream
//   Sync    names {target as written}: "device" for a device sync, otherwise a stream (also stored in
//           stream, empty for "default") or an event
//   Check   names {H}, args[0] = the reference expression
// stream is the stream's name; empty means the default stream.
struct Instruction {
  int line = 0;  // 1-based source line
  ScriptOp op = ScriptOp::Host;
  std::string source;  // the line without its comment
  std::vector<std::string> names;
  std::vector<Expr> args;
  std::string stream;
  std::string kernel;
  uint32_t grid = 0;
  uint64_t bytes = 0;
  uint8_t byte_value = 0;
  std::string init;
};

struct Program {
  std::vector<Instruction> instructions;
  std::map<std::string, Symbol> symbols;
};

struct ScriptError {
  int line = 0;
  std::string message;
};

// Parses and fully checks a script: names, kinds, kernel arity, copy sizes and reference expressions.
std::variant<Program, ScriptError> parseScript(std::string_view source, const KernelRegistry& kernels);

// The C++ runtime call(s) a statement stands for, as one line of text.
std::string cppEquivalent(const Program& p, const Instruction& ins);

}  // namespace tickrt
