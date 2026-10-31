#pragma once

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <map>
#include <span>
#include <vector>

#include "kernels/registry.h"
#include "sim/device_error.h"

namespace tickrt {

// KernelMemory over separate float arrays keyed by their start byte address. An access must lie
// entirely inside one array; anything else throws DeviceFault{IllegalAddress}.
class VectorKernelMemory : public KernelMemory {
 public:
  std::map<uint64_t, std::vector<float>> arrays;

  std::vector<float> readFloats(uint64_t addr, size_t count) override {
    const auto [array, offset] = locate(addr, count);
    return {array->begin() + static_cast<std::ptrdiff_t>(offset),
            array->begin() + static_cast<std::ptrdiff_t>(offset + count)};
  }

  void writeFloats(uint64_t addr, std::span<const float> values) override {
    const auto [array, offset] = locate(addr, values.size());
    for (size_t i = 0; i < values.size(); ++i) (*array)[offset + i] = values[i];
  }

 private:
  struct Location {
    std::vector<float>* array;
    size_t offset;  // in floats
  };

  Location locate(uint64_t addr, size_t count) {
    auto it = arrays.upper_bound(addr);
    if (it == arrays.begin()) throw DeviceFault{DeviceError::IllegalAddress};
    --it;
    const uint64_t delta = addr - it->first;
    if (delta % sizeof(float) != 0) throw DeviceFault{DeviceError::IllegalAddress};
    const uint64_t offset = delta / sizeof(float);
    const uint64_t size = it->second.size();
    if (offset > size || count > size - offset) throw DeviceFault{DeviceError::IllegalAddress};
    return {&it->second, static_cast<size_t>(offset)};
  }
};

}  // namespace tickrt
