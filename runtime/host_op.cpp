#include "runtime/host_op.h"

#include "hw/regs.h"
#include "runtime/runtime.h"
#include "sim/machine.h"

namespace tickrt {

namespace {

const DeviceRegs* regsOf(const HostContext& ctx, int device) {
  if (device < 0 || static_cast<size_t>(device) >= ctx.devices.size()) return nullptr;
  return &ctx.devices[static_cast<size_t>(device)].regs();
}

bool halted(const HostContext& ctx, int device) {
  const DeviceRegs* r = regsOf(ctx, device);
  return r != nullptr && r->status == DeviceStatus::Halted;
}

}  // namespace

bool WaitCondition::satisfied(const HostContext& ctx, const Runtime& rt) const {
  for (const auto& f : fences) {
    if (halted(ctx, f.device)) return true;
  }
  for (const auto& s : sems) {
    if (halted(ctx, s.device)) return true;
  }
  for (const auto& r : ring_space) {
    if (halted(ctx, r.device)) return true;
  }
  for (const auto& f : fences) {
    const DeviceRegs* r = regsOf(ctx, f.device);
    if (r != nullptr && f.queue < r->fence.size() && r->fence[f.queue] < f.seq) return false;
  }
  for (const auto& s : sems) {
    const DeviceRegs* r = regsOf(ctx, s.device);
    if (r != nullptr && s.index < r->semaphore.size() && r->semaphore[s.index] < s.value) return false;
  }
  for (const auto& rs : ring_space) {
    const DeviceRegs* r = regsOf(ctx, rs.device);
    if (r == nullptr || rs.queue >= r->rptr.size()) continue;
    const uint64_t used = rt.wptr(rs.device, rs.queue) - r->rptr[rs.queue];
    const uint64_t capacity = ctx.config.ring_capacity;
    if (used > capacity || capacity - used < rs.slots) return false;
  }
  return true;
}

bool waitSatisfied(const Machine& m, const WaitCondition& w) {
  // hostContext() hands out mutable references, but satisfied() only reads through them.
  const HostContext ctx = const_cast<Machine&>(m).hostContext();
  return w.satisfied(ctx, m.runtime());
}

}  // namespace tickrt
