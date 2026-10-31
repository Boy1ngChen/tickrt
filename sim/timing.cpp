#include "sim/timing.h"

#include <algorithm>
#include <cmath>

#include "sim/address.h"

namespace tickrt {

namespace {

// 2^64 as a double: every value at or above it saturates.
constexpr double kTwoPow64 = 18446744073709551616.0;

// ceil(x) as a cycle count; NaN and non-positive values become 0, huge values saturate.
uint64_t ceilCycles(double x) {
  if (!(x > 0)) return 0;
  const double c = std::ceil(x);
  if (c >= kTwoPow64) return UINT64_MAX;
  return static_cast<uint64_t>(c);
}

}  // namespace

uint64_t kernelCycles(const DeviceConfig& c, const Cost& cost, uint32_t grid_blocks) {
  // rate * u = rate * blocks / sms. Multiplying the work by sms and dividing by rate * blocks
  // avoids rounding u itself, so exact inputs give exact cycle counts.
  const double blocks = static_cast<double>(std::max<uint32_t>(grid_blocks, 1));
  const double sms = static_cast<double>(std::max<uint32_t>(c.num_sms, 1));
  const double num = blocks >= sms ? 1.0 : sms;
  const double den = blocks >= sms ? 1.0 : blocks;
  const double compute = cost.flops * num / (c.flops_per_cycle * den);
  const double memory = cost.bytes * num / (c.mem_bytes_per_cycle * den);
  return addSaturating(c.kernel_overhead_cycles, ceilCycles(std::max(compute, memory)));
}

uint64_t copyCycles(const DeviceConfig& c, uint64_t dst, uint64_t src, uint64_t bytes) {
  const double n = static_cast<double>(bytes);
  if (isHostAddr(dst) || isHostAddr(src)) {
    return addSaturating(c.pcie_latency_cycles, ceilCycles(n / c.pcie_bytes_per_cycle));
  }
  return ceilCycles(2 * n / c.mem_bytes_per_cycle);
}

uint64_t fillCycles(const DeviceConfig& c, uint64_t bytes) {
  return ceilCycles(static_cast<double>(bytes) / c.mem_bytes_per_cycle);
}

std::string copyName(uint64_t dst, uint64_t src, uint64_t bytes) {
  std::string name;
  name += isHostAddr(src) ? 'H' : 'D';
  name += "2";
  name += isHostAddr(dst) ? 'H' : 'D';
  return name + " " + std::to_string(bytes) + "B";
}

}  // namespace tickrt
