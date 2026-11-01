#include "runtime/current_machine.h"


#include "runtime/runtime.h"
#include "sim/machine.h"
#include "sim/timing.h"

namespace tickrt {

namespace {

// Process-wide C API state. Direct mode is single-threaded like the rest of the simulator.
Machine* g_current = nullptr;

Machine& defaultMachine() {
  static Machine machine;
  return machine;
}

}  // namespace

Machine& currentMachine() { return g_current != nullptr ? *g_current : defaultMachine(); }

ScopedCurrentMachine::ScopedCurrentMachine(Machine& m) : previous_(g_current) { g_current = &m; }

ScopedCurrentMachine::~ScopedCurrentMachine() { g_current = previous_; }

simError_t runDirect(Machine& m, std::string_view api_name, const std::function<HostOp(HostContext&)>& op) {
  auto satisfied = [](const WaitCondition& w) {
    return [&w](const Machine& mm) { return waitSatisfied(mm, w); };
  };
  HostOp r;
  for (;;) {
    HostContext ctx = m.hostContext();
    r = op(ctx);
    if (!r.retry) {
      m.runtime().traceApi(ctx, api_name, r.cost_cycles);
      break;
    }
    if (!m.runUntilCondition(satisfied(r.wait))) return simErrorHang;
  }
  m.runUntil(addSaturating(m.cycle(), r.cost_cycles));
  if (!m.runUntilCondition(satisfied(r.wait))) return simErrorHang;
  if (r.error != simSuccess) return r.error;
  const HostContext ctx = m.hostContext();
  return m.runtime().errorAfterWait(ctx, r.wait);
}

}  // namespace tickrt
