#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "runtime/host_op.h"
#include "runtime/sim_runtime.h"
#include "script/check.h"
#include "script/program.h"
#include "sim/host_driver.h"

// =============================================================================
// script/driver.h: the host program that runs a parsed .tks script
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
//  │ │ ScriptDriver: a HostDriver  ◄── you are here                    │  │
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
//   hw/           The contract between host and device: rings in host memory and
//                 memory-mapped registers. Pure data, no behavior.
//   sim/          The hardware itself, advanced one clock cycle at a time.
//   kernels/      The math a compute engine runs (relu, matmul ...).
//   trace/, gui/  Observers. They never change simulation state.
//
// This file: the ScriptDriver, the HostDriver the Machine ticks in its host
// phase. Each instruction becomes micro-ops: `host` = [simMallocHost, write the
// init values]; `check` = [compare]; every other statement = one runtime call.
// It times every call exactly like the C API's runDirect, so a script and the
// equivalent C++ program end at the same cycle with the same host-side trace.
//
// Intuition: a person working through a to-do list with a stopwatch. A call
// takes some host time (Busy). Some calls then make them wait for the GPU
// (BlockedWait: "sync"); some cannot start yet and must be tried again later
// (BlockedRetry: "the ring is full"). Free steps (writing init values, grading
// a check) happen instantly, back to back, in the same cycle.
//
// Init values (the `host` init micro-op, 0 cycles): zero; rand = xorshift64* seeded with the
// FNV-1a hash of the buffer name, each float k / 2^23 - 1 from 24 random bits, so in [-1, 1);
// seq = 0, 1, 2, ... A trailing partial float stays zero.
//
// Reading order: ScriptDriver -> hostTick() -> State (the private stopwatch
// states) -> nextEventCycle().
// =============================================================================

namespace tickrt {

class ScriptDriver : public HostDriver {
 public:
  explicit ScriptDriver(std::shared_ptr<const Program> program);

  void hostTick(HostContext& ctx, Runtime& rt) override;
  HostStatus status() const override;
  // busy_until while Busy, ctx.cycle while Ready, ctx.cycle while Blocked on a wait that is
  // already met (it may have raised no interrupt), kNever otherwise.
  uint64_t nextEventCycle(const HostContext& ctx, const Runtime& rt) const override;
  std::unique_ptr<HostDriver> clone() const override;
  void hashInto(Fnv1a& h) const override;

  size_t pc() const { return pc_; }  // index of the current instruction; equals the count when finished
  uint64_t retryCount() const { return retry_count_; }  // how many runtime calls returned retry
  std::optional<int> currentLine() const;
  const std::vector<CheckResult>& checks() const { return checks_; }
  const std::optional<ScriptError>& error() const { return error_; }  // runtime error
  const Program& program() const { return *program_; }
  const std::map<std::string, uint64_t>& bindings() const { return bindings_; }  // name -> address or handle
  std::optional<uint64_t> finishedCycle() const { return finished_cycle_; }  // became Finished or Failed

 private:
  // Ready: about to execute the next micro-op. Busy: spending a call's cost. BlockedWait: the cost
  // is spent, waiting for the call's wait (an empty wait is met at once). BlockedRetry: the call returned retry; it is issued
  // again once its wait is met.
  enum class State : uint8_t { Ready, Busy, BlockedWait, BlockedRetry, Finished, Failed };

  const Instruction& current() const { return program_->instructions[pc_]; }
  // Executes the current micro-op; leaves Ready only for a runtime call (Busy or BlockedRetry).
  // A name without a binding (impossible for a parsed program) maps to an invalid handle.
  void execute(HostContext& ctx, Runtime& rt);
  HostOp call(HostContext& ctx, Runtime& rt, const Instruction& ins);
  void finishMicroOp();
  void fail(uint64_t cycle, simError_t e);
  std::vector<float> readHostFloats(const HostContext& ctx, const std::string& name) const;

  std::shared_ptr<const Program> program_;
  State state_ = State::Ready;
  size_t pc_ = 0;
  uint32_t micro_ = 0;  // micro-op index within the current instruction
  uint64_t busy_until_ = 0;
  WaitCondition wait_;
  simError_t pending_ = simSuccess;  // the error of the call in flight, reported when its time is spent
  uint64_t retry_count_ = 0;
  std::vector<CheckResult> checks_;
  std::optional<ScriptError> error_;
  std::map<std::string, uint64_t> bindings_;
  std::optional<uint64_t> finished_cycle_;
};

// The C API function a statement's runtime call stands for (simMallocHost for `host`, ...).
std::string apiName(const Program& p, const Instruction& ins);

}  // namespace tickrt
