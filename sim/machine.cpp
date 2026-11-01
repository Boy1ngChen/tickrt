#include "sim/machine.h"

#include <algorithm>
#include <utility>

#include "kernels/registry.h"
#include "sim/timing.h"
#include "util/hash.h"

namespace tickrt {

namespace {

MachineCore makeCore(const MachineConfig& cfg) {
  const HostLayout layout = HostLayout::make(cfg);  // validates the configuration first
  std::vector<Device> devices;
  devices.reserve(static_cast<size_t>(cfg.num_devices));
  for (int d = 0; d < cfg.num_devices; ++d) devices.emplace_back(d, cfg.device);
  return MachineCore{cfg, layout, 0, PagedMemory(cfg.host_memory_bytes), std::move(devices), Runtime(cfg, layout)};
}

}  // namespace

Machine::Machine(MachineConfig cfg) : core_(makeCore(cfg)) {}

HostContext Machine::hostContext() {
  return {core_.cycle, core_.host_mem, core_.layout, core_.devices, trace_, KernelRegistry::builtin(), core_.config};
}

TickContext Machine::tickContext() {
  return {core_.cycle, core_.host_mem, core_.layout, trace_, KernelRegistry::builtin()};
}

void Machine::step() {
  HostContext host = hostContext();
  core_.runtime.serviceInterrupts(host);
  if (driver_) driver_->hostTick(host, core_.runtime);
  TickContext tick = tickContext();
  for (Device& d : core_.devices) d.tick(tick);
  ++core_.cycle;
}

uint64_t Machine::nextEventCycle() const {
  // The contexts hold mutable references, but the nextEventCycle functions only read through them.
  Machine& self = const_cast<Machine&>(*this);
  uint64_t next = kNever;
  if (driver_) next = std::min(next, driver_->nextEventCycle(self.hostContext(), core_.runtime));
  const TickContext tick = self.tickContext();
  for (const Device& d : core_.devices) {
    if (d.regs().irq) next = std::min(next, core_.cycle);
    next = std::min(next, d.nextEventCycle(tick));
  }
  return next;
}

bool Machine::advanceToNextEvent() {
  const uint64_t next = nextEventCycle();
  if (next == kNever) return false;
  core_.cycle = std::max(core_.cycle, next);
  step();
  return true;
}

void Machine::runUntil(uint64_t target) {
  while (core_.cycle < target) {
    const uint64_t next = nextEventCycle();
    if (next >= target) {
      core_.cycle = target;
      return;
    }
    core_.cycle = std::max(core_.cycle, next);
    step();
  }
}

bool Machine::runUntilCondition(const std::function<bool(const Machine&)>& done) {
  while (!done(*this)) {
    if (!advanceToNextEvent()) return false;
  }
  return true;
}

uint64_t Machine::stateHash() const {
  Fnv1a h;
  // The device part of the config is hashed by each device.
  const MachineConfig& c = core_.config;
  h.add(c.num_devices);
  h.add(c.host_memory_bytes);
  h.add(c.ring_capacity);
  h.add(c.max_kernel_args);
  const HostLayout& L = core_.layout;
  h.add(L.num_queues);
  h.add(L.ring_capacity);
  h.add(L.arg_block_bytes);
  h.add(L.rings_begin);
  h.add(L.args_begin);
  h.add(L.heap_begin);
  h.add(L.heap_end);
  h.add(core_.cycle);
  core_.host_mem.hashInto(h);
  h.add(static_cast<uint64_t>(core_.devices.size()));
  for (const Device& d : core_.devices) d.hashInto(h);
  core_.runtime.hashInto(h);
  h.add(driver_ != nullptr);
  if (driver_) driver_->hashInto(h);
  return h.value();
}

}  // namespace tickrt
