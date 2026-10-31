#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tickrt {

// Work a kernel launch performs, fed into the roofline timing model.
struct Cost {
  double flops = 0;
  double bytes = 0;
};

// Kernel arguments are 64-bit words; a float argument occupies the low 32 bits of its word.
uint64_t packFloat(float f);
float unpackFloat(uint64_t w);

struct KernelArgs {
  std::span<const uint64_t> words;
  uint32_t grid_blocks = 1;

  // Both throw DeviceFault{IllegalKernel} when i is past the end of words.
  uint64_t u(size_t i) const;
  float f(size_t i) const;
};

// The view of device memory a kernel runs against. Addresses are byte addresses.
class KernelMemory {
 public:
  virtual ~KernelMemory() = default;
  // Throws DeviceFault on a bad access. Implementations check the range before allocating, so a
  // huge count faults instead of exhausting host memory.
  virtual std::vector<float> readFloats(uint64_t addr, size_t count) = 0;
  virtual void writeFloats(uint64_t addr, std::span<const float> values) = 0;
};

struct KernelDesc {
  std::string name;
  std::vector<std::string> arg_names;
  std::function<Cost(const KernelArgs&)> cost;
  // Grid used when a launch gives none; always at least 1.
  std::function<uint32_t(std::span<const uint64_t>)> default_grid;
  // Contract: reads every input before writing any output, so outputs may alias inputs.
  std::function<void(KernelMemory&, const KernelArgs&)> run;
};

// Immutable kernel table; a kernel's id is its registration index.
class KernelRegistry {
 public:
  // fill, add, bias_add, relu, matmul, softmax (ids 0..5).
  static const KernelRegistry& builtin();

  std::optional<uint32_t> find(std::string_view name) const;
  // Throws std::out_of_range for an unknown id.
  const KernelDesc& at(uint32_t id) const;
  size_t size() const;

 private:
  explicit KernelRegistry(std::vector<KernelDesc> kernels);

  std::vector<KernelDesc> kernels_;
};

}  // namespace tickrt
