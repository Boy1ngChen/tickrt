#include "runtime/runtime.h"

#include <string>

#include "hw/regs.h"
#include "sim/device_error.h"
#include "trace/trace.h"

namespace tickrt {

namespace {

simError_t toSimError(DeviceError e) {
  switch (e) {
    case DeviceError::None:
      return simSuccess;
    case DeviceError::IllegalAddress:
      return simErrorIllegalAddress;
    case DeviceError::IllegalOpcode:
    case DeviceError::IllegalKernel:
      return simErrorLaunchFailure;
  }
  return simErrorLaunchFailure;
}

}  // namespace

Runtime::Runtime(const MachineConfig& c, const HostLayout& /*L*/)
    : sticky_(static_cast<size_t>(c.num_devices > 0 ? c.num_devices : 0), simSuccess) {}

void Runtime::serviceInterrupts(HostContext& ctx) {
  for (size_t d = 0; d < ctx.devices.size(); ++d) {
    DeviceRegs& regs = ctx.devices[d].regs();
    if (!regs.irq) continue;
    regs.irq = false;
    ctx.trace.add({.cycle = ctx.cycle,
                   .device = -1,
                   .comp = TraceComp::HostIrq,
                   .lane = static_cast<uint32_t>(d),
                   .kind = TraceKind::Instant,
                   .name = "irq gpu" + std::to_string(d)});
    if (regs.status == DeviceStatus::Halted && d < sticky_.size() && sticky_[d] == simSuccess) {
      sticky_[d] = toSimError(regs.error);
    }
  }
}

simError_t Runtime::stickyError(int device) const {
  if (device < 0 || static_cast<size_t>(device) >= sticky_.size()) return simErrorInvalidDevice;
  return sticky_[static_cast<size_t>(device)];
}

void Runtime::hashInto(Fnv1a& h) const {
  h.add(static_cast<uint64_t>(sticky_.size()));
  for (simError_t e : sticky_) h.add(static_cast<int32_t>(e));
}

}  // namespace tickrt
