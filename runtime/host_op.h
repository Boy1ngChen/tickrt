#pragma once

#include <cstdint>
#include <vector>

#include "runtime/sim_runtime.h"
#include "sim/host_driver.h"

namespace tickrt {

class Machine;
class Runtime;

// What a host driver has to wait for after a runtime call (or before re-issuing it).
struct WaitCondition {
  struct Fence {
    int device;
    uint32_t queue;
    uint64_t seq;  // met when fence[queue] >= seq
  };
  struct Sem {
    int device;
    uint32_t index;
    uint64_t value;  // met when semaphore[index] >= value
  };
  struct RingSpace {
    int device;
    uint32_t queue;
    uint32_t slots;  // met when ring_capacity - (wptr - rptr) >= slots
  };

  std::vector<Fence> fences;
  std::vector<Sem> sems;
  std::vector<RingSpace> ring_space;

  bool empty() const { return fences.empty() && sems.empty() && ring_space.empty(); }
  // Every condition is met, or any involved device is Halted (it will never make progress).
  // Conditions on unknown devices or registers count as met.
  bool satisfied(const HostContext& ctx, const Runtime& rt) const;
};

// The result of one runtime call. The host driver spends cost_cycles, then waits for `wait`.
// retry means nothing happened: wait for `wait`, then issue the same call again.
struct HostOp {
  simError_t error = simSuccess;
  uint64_t cost_cycles = 0;
  WaitCondition wait;
  bool retry = false;
};

// w.satisfied against the machine's current state.
bool waitSatisfied(const Machine& m, const WaitCondition& w);

}  // namespace tickrt
