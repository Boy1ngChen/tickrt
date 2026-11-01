#pragma once

#include <functional>

#include "runtime/host_op.h"
#include "runtime/runtime.h"
#include "runtime/sim_runtime.h"
#include "sim/host_driver.h"
#include "sim/machine.h"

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
