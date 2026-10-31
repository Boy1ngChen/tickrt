#pragma once

#include <cstdint>
#include <vector>

#include "sim/config.h"
#include "sim/device_error.h"
#include "util/hash.h"

namespace tickrt {

enum class DeviceStatus : uint8_t { Ok, Halted };

// The memory-mapped registers of one device, shared by the runtime (host side) and the device.
struct DeviceRegs {
  // One per hardware queue. doorbell = write index published by the host, rptr = next packet the
  // command processor reads, fence = last completed queue_seq (0 when nothing has completed yet).
  std::vector<uint64_t> doorbell, rptr, fence;
  // One per semaphore: current value and the cycle of the last Signal that wrote it.
  std::vector<uint64_t> semaphore, sem_timestamp;
  DeviceStatus status = DeviceStatus::Ok;
  DeviceError error = DeviceError::None;
  bool irq = false;  // raised by the device, cleared by the host's completion handling

  DeviceRegs() = default;
  explicit DeviceRegs(const DeviceConfig& c);

  void hashInto(Fnv1a& h) const;
};

}  // namespace tickrt
