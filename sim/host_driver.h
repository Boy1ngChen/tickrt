#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "hw/layout.h"
#include "kernels/registry.h"
#include "sim/config.h"
#include "sim/device.h"
#include "sim/paged_memory.h"
#include "trace/trace.h"
#include "util/hash.h"

namespace tickrt {

class Runtime;

// Everything the host side (runtime and host driver) may touch during the host phase of a cycle.
struct HostContext {
  uint64_t cycle;
  PagedMemory& host_mem;
  const HostLayout& layout;
  std::vector<Device>& devices;
  TraceLog& trace;
  const KernelRegistry& kernels;
  const MachineConfig& config;
};

enum class HostStatus : uint8_t { Ready, Busy, Blocked, Finished, Failed };

// The host program: something that issues runtime calls over simulated time (the script driver,
// later a framework or a trace replayer). Its state must be copyable through clone() so that
// snapshots can capture it.
class HostDriver {
 public:
  virtual ~HostDriver() = default;
  // Called once per cycle in the host phase, after the runtime has serviced interrupts.
  virtual void hostTick(HostContext& ctx, Runtime& rt) = 0;
  virtual HostStatus status() const = 0;
  // The earliest cycle at which hostTick does something, or kNever.
  virtual uint64_t nextEventCycle(const HostContext& ctx, const Runtime& rt) const = 0;
  virtual std::unique_ptr<HostDriver> clone() const = 0;
  virtual void hashInto(Fnv1a& h) const = 0;
};

}  // namespace tickrt
