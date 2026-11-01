#pragma once

#include <functional>
#include <string_view>

#include "runtime/host_op.h"
#include "runtime/sim_runtime.h"
#include "sim/host_driver.h"

namespace tickrt {

class Machine;

// The machine the C API runs against. Lazily creates a default global Machine when none is set.
Machine& currentMachine();

// Makes m the current machine for the lifetime of this object; restores the previous one after.
class ScopedCurrentMachine {
 public:
  explicit ScopedCurrentMachine(Machine& m);
  ~ScopedCurrentMachine();
  ScopedCurrentMachine(const ScopedCurrentMachine&) = delete;
  ScopedCurrentMachine& operator=(const ScopedCurrentMachine&) = delete;

 private:
  Machine* previous_;
};

// Runs one public call to completion in direct mode (the host is the calling C++ code):
//   call op; while it returns retry, run until its wait is met and call it again; then record the
//   HostApi event (after op's own events, at the call cycle), run until cycle + cost, and run
//   until the wait is met (simErrorHang when no event is left). Returns op.error when it failed,
//   otherwise errorAfterWait.
simError_t runDirect(Machine& m, std::string_view api_name, const std::function<HostOp(HostContext&)>& op);

}  // namespace tickrt
