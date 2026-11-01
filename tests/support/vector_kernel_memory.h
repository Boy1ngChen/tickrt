#pragma once

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <map>
#include <span>
#include <vector>

#include "kernels/registry.h"
#include "sim/device_error.h"

// =============================================================================
// tests/support/vector_kernel_memory.h: fake device memory for kernel tests
// =============================================================================
//
// A kernel never touches memory directly; it goes through the KernelMemory
// interface (kernels/registry.h). That lets the kernel tests run a kernel without
// building a whole Device: this helper plays the memory with a few plain arrays.
//
//                    KernelDesc::run(memory, args)
//                                  │ readFloats / writeFloats
//                     ┌────────────▼───────────┐
//                     │ KernelMemory interface │  kernels/registry.h
//                     └──────┬───────────┬─────┘
//          in the simulator  │           │  in the tests
//   ┌────────────────────────▼─────┐  ┌──▼──────────────────────────────┐
//   │ DeviceKernelMemory           │  │ VectorKernelMemory              │
//   │ sim/device.cpp               │  │ ◄── you are here                │
//   │ reads device memory now,     │  │ arrays: start address -> floats │
//   │ holds writes until the job   │  │ reads and writes happen at once │
//   │ completes                    │  └─────────────────────────────────┘
//   └──────────────────────────────┘
//
// Intuition: a desk with labelled trays. A test puts a tray of floats at an
// address (mem.arrays[kA] = {...}), runs the kernel, then looks in the output
// tray. Writes land at once, so a kernel that wrote an output before reading all
// its inputs would give a wrong answer when they share a tray; the in-place tests
// rely on that to check KernelDesc::run's "read first" contract.
//
// Used by: tests/test_kernels.cpp.
// =============================================================================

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

  // Picks the array that starts at or just before addr, then checks the access fits inside it.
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
