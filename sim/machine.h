#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "hw/layout.h"
#include "runtime/runtime.h"
#include "sim/config.h"
#include "sim/device.h"
#include "sim/host_driver.h"
#include "sim/paged_memory.h"
#include "trace/trace.h"

namespace tickrt {

// Every piece of copyable machine state except the host driver and the trace. Copying it copies
// only page tables (memory is copy-on-write), so snapshots are cheap.
struct MachineCore {
  MachineConfig config;
  HostLayout layout;
  uint64_t cycle = 0;
  PagedMemory host_mem;
  std::vector<Device> devices;
  Runtime runtime;
};

// The host plus config.num_devices GPUs on one virtual clock. Each cycle runs the host phase
// (interrupt service, then the host driver) and then every device in index order.
class Machine {
 public:
  // Throws std::invalid_argument when the configuration has no valid host layout.
  explicit Machine(MachineConfig cfg = {});

  uint64_t cycle() const { return core_.cycle; }

  // Executes the current cycle: host phase (runtime.serviceInterrupts, then driver->hostTick),
  // then each device tick, then cycle++.
  void step();
  // The earliest cycle >= cycle() at which step() does something: the minimum of the driver's
  // next event, cycle() while any device has irq raised, and every device's next event.
  // kNever when nothing is pending.
  uint64_t nextEventCycle() const;
  // false when nothing is pending; otherwise jumps to the next event cycle and executes it.
  bool advanceToNextEvent();
  // Executes every cycle below target, skipping idle cycles; ends with cycle() == target.
  // Does nothing when target <= cycle().
  void runUntil(uint64_t target);
  // Advances event by event until done(*this) holds (true) or no event remains (false).
  bool runUntilCondition(const std::function<bool(const Machine&)>& done);

  HostContext hostContext();

  Runtime& runtime() { return core_.runtime; }
  const Runtime& runtime() const { return core_.runtime; }
  std::vector<Device>& devices() { return core_.devices; }
  const std::vector<Device>& devices() const { return core_.devices; }
  PagedMemory& hostMemory() { return core_.host_mem; }
  const PagedMemory& hostMemory() const { return core_.host_mem; }
  const HostLayout& layout() const { return core_.layout; }
  const MachineConfig& config() const { return core_.config; }
  TraceLog& trace() { return trace_; }
  const TraceLog& trace() const { return trace_; }

  void setDriver(std::unique_ptr<HostDriver> d) { driver_ = std::move(d); }
  HostDriver* driver() { return driver_.get(); }
  const HostDriver* driver() const { return driver_.get(); }

  // The driver and the trace are not part of the core: snapshots clone the driver and record the
  // trace length separately.
  MachineCore saveCore() const { return core_; }
  void restoreCore(const MachineCore& core) { core_ = core; }

  // FNV-1a over the core (config, layout, cycle, memory contents, registers and engines, runtime)
  // and the driver.
  // Excludes the trace.
  uint64_t stateHash() const;

 private:
  TickContext tickContext();

  MachineCore core_;
  TraceLog trace_;
  std::unique_ptr<HostDriver> driver_;
};

}  // namespace tickrt
