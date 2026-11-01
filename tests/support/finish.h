#pragma once

#include <functional>

#include "runtime/host_op.h"
#include "runtime/runtime.h"
#include "runtime/sim_runtime.h"
#include "sim/host_driver.h"
#include "sim/machine.h"

// =============================================================================
// tests/support/finish.h: run one Runtime call to the end inside a test
// =============================================================================
//
//   test body (tests/test_runtime_*.cpp)
//      │ finish(m, [&](HostContext& c) { return m.runtime().malloc(c, ...); })
//   ┌──▼────────────────────────────────────────────────────────┐
//   │ finish()  ◄── you are here                                │
//   │  call op -> HostOp; retry? run until the wait, call again │
//   │  then run the cost, then run until the wait is met        │
//   └──┬──────────────────────────────────────────────▲─────────┘
//      │ one Runtime method                           │ HostOp
//   ┌──▼──────────────────────────────────────────────┴─────────┐
//   │ runtime/ Runtime ──► hw/ rings, registers ──► sim/ Device │
//   │ (all owned by the test's Machine m)                       │
//   └───────────────────────────────────────────────────────────┘
//
// What it is for: tests of the Runtime class call its methods directly, without
// the C API and without a current machine. finish() is the same loop as
// runDirect (runtime/current_machine.h) with two differences: it records no
// HostApi trace event, so a test sees only the runtime's own events, and the
// test passes its own Machine.
// =============================================================================

namespace tickrt {

// Runs one runtime call to completion the way a host driver would: re-issues it while it returns
// retry (after waiting for its condition), then lets its cost elapse, then waits for its wait
// condition. Returns the call's error, or the device error seen after the wait, or simErrorHang
// when the machine runs out of events before a condition is met.
inline simError_t finish(Machine& m, std::function<HostOp(HostContext&)> op) {
  HostOp r;
  for (;;) {
    HostContext ctx = m.hostContext();
    r = op(ctx);
    if (!r.retry) break;
    if (!m.runUntilCondition([&r](const Machine& mm) { return waitSatisfied(mm, r.wait); })) return simErrorHang;
  }
  m.runUntil(m.cycle() + r.cost_cycles);
  if (!m.runUntilCondition([&r](const Machine& mm) { return waitSatisfied(mm, r.wait); })) return simErrorHang;
  if (r.error != simSuccess) return r.error;
  const HostContext ctx = m.hostContext();
  return m.runtime().errorAfterWait(ctx, r.wait);
}

}  // namespace tickrt
