#pragma once

#include <vector>

#include "hw/layout.h"
#include "runtime/sim_runtime.h"
#include "sim/config.h"
#include "sim/host_driver.h"
#include "util/hash.h"

namespace tickrt {

// The host-side runtime behind the C API. Its state is a copyable value, so it is part of every
// snapshot. This is the skeleton: interrupt service and sticky device errors.
class Runtime {
 public:
  Runtime(const MachineConfig& c, const HostLayout& L);

  // For each device with irq raised, in device order: clear irq and trace the HostIrq event. A
  // Halted device also records its sticky error (the first one sticks).
  void serviceInterrupts(HostContext& ctx);

  // The sticky error recorded for a device: simErrorIllegalAddress for an IllegalAddress fault,
  // simErrorLaunchFailure for IllegalOpcode / IllegalKernel, simSuccess when none (and
  // simErrorInvalidDevice for an unknown device index).
  simError_t stickyError(int device) const;

  void hashInto(Fnv1a& h) const;

 private:
  std::vector<simError_t> sticky_;  // one per device
};

}  // namespace tickrt
