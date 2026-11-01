#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "kernels/registry.h"

// =============================================================================
// script/program.h: a parsed mini script and its C++ equivalents
// =============================================================================
//
//  ┌──────────────────────────────────────────────────────────────────────┐
//  │ host program        examples/*.cpp, script/*.tks                     │
//  │                                                                      │
//  │ script/  ◄── you are here                                            │
//  │  ┌──────────────────┐                                                │
//  │  │ .tks text        │  host   xh, 3136, rand                         │
//  │  │ one statement    │  copy   x <- xh, s1                            │
//  │  │ per line         │  launch relu(x, x, 784), s1                    │
//  │  └────────┬─────────┘                                                │
//  │  ┌────────▼─────────┐  first bad line  ┌───────────────────────┐     │
//  │  │ parseScript      ├─────────────────►│ ScriptError           │     │
//  │  │ reads and checks │                  │ line number + message │     │
//  │  │ every line       │                  └───────────────────────┘     │
//  │  └────────┬─────────┘                                                │
//  │           │ every line ok                                            │
//  │  ┌────────▼─────────┐  cppEquivalent   ┌───────────────────────┐     │
//  │  │ Program          ├─────────────────►│ one line of C++ per   │     │
//  │  │ instructions     │                  │ instruction, for the  │     │
//  │  │ + name table     │                  │ GUI to show next to   │     │
//  │  └────────┬─────────┘                  │ the script (planned)  │     │
//  │           │                            └───────────────────────┘     │
//  │  ┌────────▼─────────┐                                                │
//  │  │ script driver    │  runs the instructions in order as the host    │
//  │  │ (planned)        │  clock ticks, through the runtime C API        │
//  │  └────────┬─────────┘                                                │
//  └───────────┼──────────────────────────────────────────────────────────┘
//              │ simMalloc, simMemcpyAsync, simLaunchKernel ...
//  ┌───────────▼──────────────────────────────────────────────────────────┐
//  │ runtime/   CUDA-like C API + Runtime: streams, events, allocator,    │
//  │            atomic submit: a call's packets enter the ring all or none│
//  └──────┬──────────────────────────────────────────────────────▲────────┘
//         │ (1) write a command packet into the stream's ring    │ (6) interrupt:
//         │ (2) write the doorbell register                      │     "fence moved"
//  ┌──────▼──────────────────────────────────────────────────────┴────────┐
//  │ hw/   host memory:  [ring q0][ring q1] ... [arg blocks][pinned heap] │
//  │       registers:    doorbell  rptr  fence  semaphore  status  irq    │
//  └──────┬──────────────────────────────────────────────────────▲────────┘
//         │ (3) read the packet                                  │ (5) fence = seq,
//         │                                                      │     raise irq
//  ┌──────▼──────────────────────────────────────────────────────┴────────┐
//  │ sim/  Machine and Devices: each Device's command processor picks     │
//  │       up packets and (4) hands a Launch to the compute engine        │
//  │       (kernels/), a Copy or Fill to a DMA engine, or does            │
//  │       Signal/Wait/Nop itself                                         │
//  └──────────────────────────────────────────────────────────────────────┘
//   trace/ ◄── every box records what it does.     gui/ ── reads, never writes.
//
// What each layer does:
//   host program  Says what to compute: allocate, copy, launch, wait. Either a C++
//                 program or a script run by the script driver.
//   runtime/      Turns each call into command packets and keeps the bookkeeping
//                 (streams, events, allocations). It reaches the device only
//                 through hw/. The C API (runtime/sim_runtime.h) is what a
//                 C++ program or the script driver calls.
//   hw/           The contract between host and device: rings in host memory and
//                 memory-mapped registers. Pure data, no behavior.
//   sim/          The hardware itself, advanced one clock cycle at a time.
//   kernels/      The math a compute engine runs (relu, matmul ...).
//   trace/, gui/  Observers. They never change simulation state. (The gui/
//                 panels are planned: on main it is only a docking shell.)
//
// This file: the data side of the script layer. parseScript turns the text of a
// .tks script into a Program (a list of Instructions plus a table of the names the
// script declares), or into a ScriptError for the first bad line. cppEquivalent
// prints the CUDA-style C++ call each Instruction stands for. The script driver
// (planned) will run a Program; nothing here touches the runtime or the device.
//
// Intuition: a recipe card and a proofreader. The script is the recipe, one step
// per line. Before any cooking starts, the proofreader (parseScript) reads every
// line from top to bottom: is each ingredient (name) declared before it is used,
// is it the right kind, do the sizes match, does the kernel get the right number
// of arguments? At the first mistake it stops and points at that line. A clean
// recipe becomes a Program, and next to every step sits its translation into
// "real" C++ (cppEquivalent), so you can see which runtime call a line means.
//
// Reading order: Instruction (the table of what each op stores) -> ScriptOp ->
// Program and Symbol -> parseScript and ScriptError -> cppEquivalent -> Expr
// (only needed for launch arguments and check expressions).
// =============================================================================

namespace tickrt {

// One value per statement keyword: "host" -> Host, "alloc" -> Alloc, ... "check" -> Check.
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

// One entry of the name table: what a declared name is (a buffer, a stream or an event), how
// big it is and on which line it was declared. A name must be declared before it is used.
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

// A script that passed every check: its statements in source order (blank and comment-only
// lines are dropped, but each Instruction keeps its real line number) and the name table.
struct Program {
  std::vector<Instruction> instructions;
  std::map<std::string, Symbol> symbols;
};

// Why a script was rejected. Parsing stops at the first bad line; line is that line's number.
struct ScriptError {
  int line = 0;
  std::string message;
};

// Parses and fully checks a script: names, kinds, kernel arity, copy sizes and reference expressions.
std::variant<Program, ScriptError> parseScript(std::string_view source, const KernelRegistry& kernels);

// The C++ runtime call(s) a statement stands for, as one line of text.
// Example: "copy x <- xh, s1" -> "simMemcpyAsync(x, xh, 3136, simMemcpyHostToDevice, s1);".
std::string cppEquivalent(const Program& p, const Instruction& ins);

}  // namespace tickrt
