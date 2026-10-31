#pragma once

#include <cstdint>

namespace tickrt {

// Error codes a device writes to its error register before halting.
enum class DeviceError : uint8_t { None, IllegalAddress, IllegalOpcode, IllegalKernel };

// Thrown by kernel memory adapters on a bad access; the device turns it into a halt.
struct DeviceFault {
  DeviceError error;
};

}  // namespace tickrt
