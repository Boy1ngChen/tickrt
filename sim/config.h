#pragma once

#include <cstdint>

namespace tickrt {

// Parameters of one simulated GPU. Cycle counts are device clock cycles.
struct DeviceConfig {
  double clock_ghz = 1.0;
  uint32_t num_sms = 100;
  double flops_per_cycle = 10000;
  double mem_bytes_per_cycle = 1000;
  uint64_t kernel_overhead_cycles = 2000;
  double pcie_bytes_per_cycle = 16;
  uint64_t pcie_latency_cycles = 1000;
  uint64_t host_launch_cycles = 3000;  // host-side cost of a kernel launch
  uint64_t host_api_cycles = 500;      // host-side cost of every API except launch, async copy and memset
  uint64_t device_memory_bytes = 8ull << 20;
  uint32_t num_hw_queues = 4;
  uint32_t num_copy_engines = 1;
  uint32_t cp_decode_cycles = 100;  // command processor time to decode one packet
  uint32_t num_semaphores = 256;
};

// Parameters of the whole simulated machine: the host plus num_devices identical GPUs.
struct MachineConfig {
  int num_devices = 1;
  DeviceConfig device;
  uint64_t host_memory_bytes = 16ull << 20;
  uint32_t ring_capacity = 64;  // packets per hardware queue; must be >= device.num_hw_queues
  uint32_t max_kernel_args = 14;
};

}  // namespace tickrt
