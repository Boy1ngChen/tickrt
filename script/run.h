#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "script/check.h"
#include "script/program.h"
#include "sim/config.h"
#include "trace/trace.h"

// =============================================================================
// script/run.h: run a whole .tks script from text to results in one call
// =============================================================================
//
//  ┌──────────────────────────────────────────────────────────────────────┐
//  │ script/  runs the host program written in examples/*.tks             │
//  │                                                                      │
//  │ runScript (run.h), called by tickrt_cli run FILE  ◄── you are here   │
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
//  │ │   checks: evalCheckExpr, floatsClose                            │  │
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
// This file: the batch entry point used by the CLI and the tests. It parses the
// text, builds a fresh Machine, installs a ScriptDriver and skips from event to
// event until the script finishes, fails or can make no more progress.
//
// Intuition: the "run" button with no pauses. The GUI steps the same Machine
// and driver one cycle or one event at a time; runScript just never stops.
//
// Reading order: RunResult -> runScript -> readScriptFile.
// =============================================================================

namespace tickrt {

struct RunResult {
  std::optional<ScriptError> error;  // parse or runtime error (a hang is reported here too)
  std::vector<CheckResult> checks;
  uint64_t final_cycle = 0;  // = finishedCycle(); on failure or hang the cycle at that point
  bool hung = false;         // the driver was still Blocked when no event remained
  TraceLog trace;
};

// The contents of a script file, or nullopt when path is not a readable regular file.
std::optional<std::string> readScriptFile(const std::string& path);

// On a parse error only `error` is set. Throws std::invalid_argument for an invalid cfg.
RunResult runScript(std::string_view source, const MachineConfig& cfg = {});

}  // namespace tickrt
