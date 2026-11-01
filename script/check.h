#pragma once

#include <functional>
#include <span>
#include <string>
#include <variant>
#include <vector>

#include "script/program.h"

// =============================================================================
// script/check.h: how a `check` statement decides pass or fail
// =============================================================================
//
//  ┌──────────────────────────────────────────────────────────────────────┐
//  │ script/  runs the host program written in examples/*.tks             │
//  │                                                                      │
//  │ runScript (run.h), called by tickrt_cli run FILE                     │
//  │    │                                          ▲                      │
//  │    │ (1) .tks text                            │ (8) checks, error,   │
//  │ ┌──▼───────────────────────────────────────┐  │     cycle, trace     │
//  │ │ parseScript ──► Program (immutable)      │  │                      │
//  │ └──┬───────────────────────────────────────┘  │                      │
//  │    │ (2) one instruction at a time            │                      │
//  │ ┌──▼──────────────────────────────────────────┴───────────────────┐  │
//  │ │ ScriptDriver: a HostDriver                                      │  │
//  │ │   hostTick once per cycle; each instruction                     │  │
//  │ │   is micro-ops: runtime call | init write | check               │  │
//  │ │   Ready ──► Busy ──► BlockedWait / BlockedRetry                 │  │
//  │ │   checks: evalCheckExpr, floatsClose  ◄── you are here          │  │
//  │ └──┬──────────────────────────────────────────▲───────────────────┘  │
//  └────┼──────────────────────────────────────────┼──────────────────────┘
//       │ (3) Runtime calls,                       │ (7) HostOp: cost, wait,
//       │     one HostApi event each               │     retry or error
//  ┌────▼──────────────────────────────────────────┴──────────────────────┐
//  │ runtime/   streams, events, memory allocator                         │
//  └────┬──────────────────────────────────────────▲──────────────────────┘
//       │ (4) packets into rings, doorbell         │ (6) irq: "fence moved"
//  ┌────▼──────────────────────────────────────────┴──────────────────────┐
//  │ hw/   rings in host memory, memory-mapped registers                  │
//  └────┬──────────────────────────────────────────▲──────────────────────┘
//       │ (5) fetch, execute                       │     done: fence = seq, raise irq
//  ┌────▼──────────────────────────────────────────┴──────────────────────┐
//  │ sim/  Machine: one clock, host phase, every Device ──► kernels/      │
//  └──────────────────────────────────────────────────────────────────────┘
//   trace/ ◄── every box records what it does.     gui/ ── reads, never writes.
//
// What each layer does:
//   script/       Runs a host program written as text (examples/*.tks; the C++
//                 ones, examples/*.cpp, call the C API directly): parsed once
//                 into a Program, then run by the ScriptDriver micro-op by micro-op.
//   runtime/      The C API (sim_runtime.h) and its bookkeeping: streams, events,
//                 allocations. Copies, fills, launches and event records/waits
//                 become command packets, sent to the device only through hw/.
//   hw/           The contract between host and device: rings and registers.
//   sim/          The hardware itself, advanced one clock cycle at a time.
//   kernels/      The math a compute engine runs (relu, matmul ...).
//   trace/, gui/  Observers. They never change simulation state.
//
// This file: the two pure helpers behind a `check` micro-op. They know nothing
// about time or the machine; the driver hands them a way to read host buffers.
//
// Intuition: a teacher grading homework. evalCheckExpr works the problem out on
// the CPU (relu_ref, matmul_ref ...); floatsClose compares the answer sheet with
// the student's numbers, allowing tiny rounding differences.
//
// Reading order: floatsClose -> evalCheckExpr.
// =============================================================================

namespace tickrt {

// The outcome of one check statement; message is empty when it passed.
struct CheckResult {
  int line = 0;
  bool passed = false;
  std::string message;
};

// Evaluates a check expression (a host buffer name or a reference call) on the CPU.
// readHostFloats returns a host buffer's contents as floats. Errors return a message.
std::variant<std::vector<float>, std::string> evalCheckExpr(
    const Expr& e, const std::function<std::vector<float>(const std::string&)>& readHostFloats);

// |a-b| <= 1e-4 + 1e-4·|b| for every element; a NaN or infinity matches only an equal value
// (NaN never). On failure why (when not null) is
// "element i differs: got a, expected b" or "length differs: got m, expected n".
bool floatsClose(std::span<const float> got, std::span<const float> want, std::string* why);

}  // namespace tickrt
