#pragma once

#include <cstdint>
#include <string>

#include "kernels/registry.h"
#include "sim/config.h"

namespace tickrt {

// "No event pending" for every nextEventCycle in the simulator.
constexpr uint64_t kNever = UINT64_MAX;

// Roofline kernel time with a utilization correction, u = min(1, grid_blocks / num_sms):
//   kernel_overhead_cycles + ceil(max(flops / (flops_per_cycle * u), bytes / (mem_bytes_per_cycle * u)))
// A grid of 0 blocks counts as 1. Results that do not fit in 64 bits saturate to UINT64_MAX.
uint64_t kernelCycles(const DeviceConfig& c, const Cost& cost, uint32_t grid_blocks);

// Copy time. Either end on the host: pcie_latency_cycles + ceil(bytes / pcie_bytes_per_cycle);
// device-internal: ceil(2 * bytes / mem_bytes_per_cycle) (read plus write).
uint64_t copyCycles(const DeviceConfig& c, uint64_t dst, uint64_t src, uint64_t bytes);

// Fill time: ceil(bytes / mem_bytes_per_cycle).
uint64_t fillCycles(const DeviceConfig& c, uint64_t bytes);

// "H2D 3136B", "D2H 3136B", "D2D 64B" (and "H2H ..." for a host-to-host copy).
std::string copyName(uint64_t dst, uint64_t src, uint64_t bytes);

// a + b, saturating at UINT64_MAX.
constexpr uint64_t addSaturating(uint64_t a, uint64_t b) { return a > UINT64_MAX - b ? UINT64_MAX : a + b; }

}  // namespace tickrt
