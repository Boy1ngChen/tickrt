// tests/test_kernels.cpp: tests for the kernels/ layer.
//
// Proves that the builtin kernel table is right (ids in registration order, argument names, cost
// formulas, default grids), that kernel arguments pack and unpack correctly, that the ref::
// functions compute the right math, and that each kernel's run() matches its ref:: function. It
// also checks the edge cases: outputs that alias inputs, and bad addresses, oversized counts or
// missing arguments, which must fault with the right DeviceError (and, for a bad read or an
// oversized output, leave the output untouched).
// Kernels run against VectorKernelMemory (tests/support/), not a real Device.
//
// Run only this file: ./build/tickrt_tests --gtest_filter='Kernels.*:Reference.*'

#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <set>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "kernels/reference.h"
#include "kernels/registry.h"
#include "sim/device_error.h"
#include "tests/support/vector_kernel_memory.h"

using namespace tickrt;

namespace {

constexpr uint64_t kA = 0x100000;
constexpr uint64_t kB = 0x200000;
constexpr uint64_t kC = 0x300000;

const KernelDesc& kernel(std::string_view name) {
  const auto& reg = KernelRegistry::builtin();
  const auto id = reg.find(name);
  if (!id) throw std::runtime_error("missing kernel " + std::string(name));
  return reg.at(*id);
}

// Runs the kernel with its default grid, as a launch without an explicit grid would.
void runKernel(const KernelDesc& k, KernelMemory& mem, const std::vector<uint64_t>& words) {
  k.run(mem, {words, k.default_grid(words)});
}

std::vector<float> ramp(size_t n, float start, float step) {
  std::vector<float> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = start + step * static_cast<float>(i);
  return v;
}

// Deterministic values in [-1, 1) without relying on implementation-defined distributions.
std::vector<float> randomFloats(size_t n, std::mt19937& rng) {
  std::vector<float> v(n);
  for (auto& x : v) x = static_cast<float>(rng() % 2000) / 1000.0f - 1.0f;
  return v;
}

void expectNear(const std::vector<float>& actual, const std::vector<float>& expected, float tol) {
  ASSERT_EQ(actual.size(), expected.size());
  for (size_t i = 0; i < actual.size(); ++i) EXPECT_NEAR(actual[i], expected[i], tol) << "index " << i;
}

}  // namespace

TEST(Kernels, FindByName) {
  const auto& reg = KernelRegistry::builtin();
  EXPECT_TRUE(reg.find("matmul").has_value());
  EXPECT_EQ(reg.find("nope"), std::nullopt);
  EXPECT_EQ(reg.size(), 6u);
}

TEST(Kernels, RegistrationOrderIsId) {
  const auto& reg = KernelRegistry::builtin();
  const std::array<const char*, 6> names{"fill", "add", "bias_add", "relu", "matmul", "softmax"};
  ASSERT_EQ(reg.size(), names.size());
  for (uint32_t id = 0; id < names.size(); ++id) {
    EXPECT_EQ(reg.at(id).name, names[id]);
    EXPECT_EQ(reg.find(names[id]), id);
  }
}

TEST(Kernels, ArityFitsArgBlock) {
  const auto& reg = KernelRegistry::builtin();
  ASSERT_EQ(reg.size(), 6u);
  for (uint32_t id = 0; id < reg.size(); ++id) {
    EXPECT_LE(reg.at(id).arg_names.size(), 14u) << reg.at(id).name;
  }
}

TEST(Kernels, ArgNames) {
  using Names = std::vector<std::string>;
  EXPECT_EQ(kernel("fill").arg_names, (Names{"out", "n", "value"}));
  EXPECT_EQ(kernel("add").arg_names, (Names{"a", "b", "out", "n"}));
  EXPECT_EQ(kernel("bias_add").arg_names, (Names{"x", "bias", "out", "rows", "cols"}));
  EXPECT_EQ(kernel("relu").arg_names, (Names{"in", "out", "n"}));
  EXPECT_EQ(kernel("matmul").arg_names, (Names{"a", "b", "c", "M", "N", "K"}));
  EXPECT_EQ(kernel("softmax").arg_names, (Names{"in", "out", "rows", "cols"}));
}

TEST(Kernels, MatmulCost) {
  auto& k = KernelRegistry::builtin().at(*KernelRegistry::builtin().find("matmul"));
  std::array<uint64_t, 6> w{0, 0, 0, 64, 32, 16};
  EXPECT_DOUBLE_EQ(k.cost({w, 1}).flops, 65536.0);
  EXPECT_DOUBLE_EQ(k.cost({w, 1}).bytes, 4.0 * (64 * 16 + 16 * 32 + 64 * 32));
  EXPECT_EQ(k.default_grid(w), 8u);  // ceil(64/16) * ceil(32/16)
}

TEST(Kernels, CostTable) {
  const std::array<uint64_t, 3> fill{0, 1000, packFloat(1.0f)};
  EXPECT_DOUBLE_EQ(kernel("fill").cost({fill, 1}).flops, 0.0);
  EXPECT_DOUBLE_EQ(kernel("fill").cost({fill, 1}).bytes, 4000.0);

  const std::array<uint64_t, 4> add{0, 0, 0, 1000};
  EXPECT_DOUBLE_EQ(kernel("add").cost({add, 1}).flops, 1000.0);
  EXPECT_DOUBLE_EQ(kernel("add").cost({add, 1}).bytes, 12000.0);

  const std::array<uint64_t, 5> bias{0, 0, 0, 10, 30};
  EXPECT_DOUBLE_EQ(kernel("bias_add").cost({bias, 1}).flops, 300.0);
  EXPECT_DOUBLE_EQ(kernel("bias_add").cost({bias, 1}).bytes, 4.0 * (2 * 300 + 30));

  const std::array<uint64_t, 3> relu{0, 0, 1000};
  EXPECT_DOUBLE_EQ(kernel("relu").cost({relu, 1}).flops, 1000.0);
  EXPECT_DOUBLE_EQ(kernel("relu").cost({relu, 1}).bytes, 8000.0);

  const std::array<uint64_t, 4> softmax{0, 0, 10, 30};
  EXPECT_DOUBLE_EQ(kernel("softmax").cost({softmax, 1}).flops, 1500.0);
  EXPECT_DOUBLE_EQ(kernel("softmax").cost({softmax, 1}).bytes, 2400.0);
}

TEST(Kernels, DefaultGrid) {
  const std::array<uint64_t, 3> fill257{0, 257, 0};
  EXPECT_EQ(kernel("fill").default_grid(fill257), 2u);
  const std::array<uint64_t, 4> add256{0, 0, 0, 256};
  EXPECT_EQ(kernel("add").default_grid(add256), 1u);
  const std::array<uint64_t, 5> bias{0, 0, 0, 3, 100};
  EXPECT_EQ(kernel("bias_add").default_grid(bias), 2u);  // ceil(300/256)
  const std::array<uint64_t, 3> relu513{0, 0, 513};
  EXPECT_EQ(kernel("relu").default_grid(relu513), 3u);
  const std::array<uint64_t, 6> mm{0, 0, 0, 17, 1, 5};
  EXPECT_EQ(kernel("matmul").default_grid(mm), 2u);  // ceil(17/16) * ceil(1/16)
  const std::array<uint64_t, 4> softmax{0, 0, 7, 3};
  EXPECT_EQ(kernel("softmax").default_grid(softmax), 7u);
}

TEST(Kernels, DefaultGridIsAtLeastOne) {
  const std::array<uint64_t, 3> fill{0, 0, 0};
  EXPECT_EQ(kernel("fill").default_grid(fill), 1u);
  const std::array<uint64_t, 4> add{0, 0, 0, 0};
  EXPECT_EQ(kernel("add").default_grid(add), 1u);
  const std::array<uint64_t, 5> bias{0, 0, 0, 0, 0};
  EXPECT_EQ(kernel("bias_add").default_grid(bias), 1u);
  const std::array<uint64_t, 3> relu{0, 0, 0};
  EXPECT_EQ(kernel("relu").default_grid(relu), 1u);
  const std::array<uint64_t, 6> mm{0, 0, 0, 0, 0, 0};
  EXPECT_EQ(kernel("matmul").default_grid(mm), 1u);
  const std::array<uint64_t, 4> softmax{0, 0, 0, 0};
  EXPECT_EQ(kernel("softmax").default_grid(softmax), 1u);
}

TEST(Kernels, DefaultGridSaturates) {
  const std::array<uint64_t, 6> mm{0, 0, 0, UINT64_MAX, UINT64_MAX, 1};
  EXPECT_EQ(kernel("matmul").default_grid(mm), UINT32_MAX);
  const std::array<uint64_t, 4> softmax{0, 0, UINT64_MAX, 1};
  EXPECT_EQ(kernel("softmax").default_grid(softmax), UINT32_MAX);
  const std::array<uint64_t, 5> bias{0, 0, 0, UINT64_MAX, UINT64_MAX};
  EXPECT_EQ(kernel("bias_add").default_grid(bias), UINT32_MAX);
}

TEST(Kernels, PackFloatUsesLowBits) {
  EXPECT_EQ(packFloat(1.0f), 0x3f800000ull);
  EXPECT_EQ(packFloat(-2.5f), 0xc0200000ull);
  EXPECT_EQ(unpackFloat(0x3f800000ull), 1.0f);
  EXPECT_EQ(unpackFloat(0xffffffff3f800000ull), 1.0f);  // high bits are ignored
  EXPECT_EQ(unpackFloat(packFloat(-0.15625f)), -0.15625f);
}

TEST(Kernels, ArgAccessors) {
  const std::array<uint64_t, 2> w{42, packFloat(3.5f)};
  const KernelArgs args{w, 1};
  EXPECT_EQ(args.u(0), 42u);
  EXPECT_EQ(args.f(1), 3.5f);
  EXPECT_THROW(args.u(2), DeviceFault);
  EXPECT_THROW(args.f(2), DeviceFault);
}

TEST(Reference, Elementwise) {
  EXPECT_EQ(ref::fill(3, 2.5f), (std::vector<float>{2.5f, 2.5f, 2.5f}));
  EXPECT_EQ(ref::add(std::vector<float>{1, 2}, std::vector<float>{10, 20}), (std::vector<float>{11, 22}));
  EXPECT_EQ(ref::relu(std::vector<float>{-1, 0, 2}), (std::vector<float>{0, 0, 2}));
  EXPECT_EQ(ref::biasAdd(std::vector<float>{1, 2, 3, 4, 5, 6}, std::vector<float>{10, 20, 30}, 2, 3),
            (std::vector<float>{11, 22, 33, 14, 25, 36}));
}

TEST(Reference, MatmulSmall) {
  const std::vector<float> a{1, 2, 3, 4, 5, 6};
  const std::vector<float> b{7, 8, 9, 10, 11, 12};
  EXPECT_EQ(ref::matmul(a, b, 2, 2, 3), (std::vector<float>{58, 64, 139, 154}));
}

TEST(Reference, MatmulEmptyInnerDimensionIsZero) {
  EXPECT_EQ(ref::matmul({}, {}, 2, 3, 0), (std::vector<float>(6, 0.0f)));
}

TEST(Reference, SoftmaxStableAndNormalized) {
  const auto y = ref::softmax(std::vector<float>{1000, 1001}, 1, 2);
  ASSERT_EQ(y.size(), 2u);
  EXPECT_FALSE(std::isnan(y[0]));
  EXPECT_FALSE(std::isnan(y[1]));
  EXPECT_NEAR(y[0] + y[1], 1.0f, 1e-6f);
  EXPECT_NEAR(y[1], 0.731059f, 1e-5f);
}

TEST(Reference, SoftmaxIsRowWise) {
  const auto y = ref::softmax(std::vector<float>{0, 0, 5, 5}, 2, 2);
  expectNear(y, {0.5f, 0.5f, 0.5f, 0.5f}, 1e-6f);
}

TEST(Kernels, EachRunMatchesReference) {
  std::set<std::string> covered;
  const size_t n = 300;
  const auto a = ramp(n, -150.0f, 1.0f);
  const auto b = ramp(n, 7.0f, 0.5f);

  {
    VectorKernelMemory mem;
    mem.arrays[kC] = std::vector<float>(n, -9.0f);
    runKernel(kernel("fill"), mem, {kC, n, packFloat(2.25f)});
    EXPECT_EQ(mem.arrays[kC], ref::fill(n, 2.25f));
    covered.insert("fill");
  }
  {
    VectorKernelMemory mem;
    mem.arrays[kA] = a;
    mem.arrays[kB] = b;
    mem.arrays[kC] = std::vector<float>(n);
    runKernel(kernel("add"), mem, {kA, kB, kC, n});
    EXPECT_EQ(mem.arrays[kC], ref::add(a, b));
    covered.insert("add");
  }
  {
    const size_t rows = 20, cols = 15;
    const auto bias = ramp(cols, -3.0f, 0.25f);
    VectorKernelMemory mem;
    mem.arrays[kA] = a;
    mem.arrays[kB] = bias;
    mem.arrays[kC] = std::vector<float>(n);
    runKernel(kernel("bias_add"), mem, {kA, kB, kC, rows, cols});
    EXPECT_EQ(mem.arrays[kC], ref::biasAdd(a, bias, rows, cols));
    covered.insert("bias_add");
  }
  {
    VectorKernelMemory mem;
    mem.arrays[kA] = a;
    mem.arrays[kC] = std::vector<float>(n, 5.0f);
    runKernel(kernel("relu"), mem, {kA, kC, n});
    EXPECT_EQ(mem.arrays[kC], ref::relu(a));
    covered.insert("relu");
  }
  {
    const size_t M = 5, N = 4, K = 3;
    const auto ma = ramp(M * K, -2.0f, 0.5f);
    const auto mb = ramp(K * N, 1.0f, -0.25f);
    VectorKernelMemory mem;
    mem.arrays[kA] = ma;
    mem.arrays[kB] = mb;
    mem.arrays[kC] = std::vector<float>(M * N, 99.0f);
    runKernel(kernel("matmul"), mem, {kA, kB, kC, M, N, K});
    expectNear(mem.arrays[kC], ref::matmul(ma, mb, M, N, K), 1e-5f);
    covered.insert("matmul");
  }
  {
    const size_t rows = 3, cols = 100;
    const auto x = ramp(rows * cols, -4.0f, 0.03f);
    VectorKernelMemory mem;
    mem.arrays[kA] = x;
    mem.arrays[kC] = std::vector<float>(rows * cols);
    runKernel(kernel("softmax"), mem, {kA, kC, rows, cols});
    EXPECT_EQ(mem.arrays[kC], ref::softmax(x, rows, cols));
    covered.insert("softmax");
  }

  const auto& reg = KernelRegistry::builtin();
  for (uint32_t id = 0; id < reg.size(); ++id) EXPECT_TRUE(covered.count(reg.at(id).name)) << reg.at(id).name;
}

TEST(Kernels, MatmulAccelerateMatchesReference) {
  const size_t M = 37, N = 29, K = 53;
  std::mt19937 rng(1234);
  const auto a = randomFloats(M * K, rng);
  const auto b = randomFloats(K * N, rng);
  VectorKernelMemory mem;
  mem.arrays[kA] = a;
  mem.arrays[kB] = b;
  mem.arrays[kC] = std::vector<float>(M * N);
  runKernel(kernel("matmul"), mem, {kA, kB, kC, M, N, K});
  expectNear(mem.arrays[kC], ref::matmul(a, b, M, N, K), 1e-4f);
}

TEST(Kernels, InPlaceRunReadsInputsFirst) {
  // Output aliases an input: correct only if every input is read before any output is written.
  const auto x = ramp(8, -4.0f, 1.0f);
  {
    VectorKernelMemory mem;
    mem.arrays[kA] = x;
    runKernel(kernel("relu"), mem, {kA, kA, 8});
    EXPECT_EQ(mem.arrays[kA], ref::relu(x));
  }
  {
    VectorKernelMemory mem;
    mem.arrays[kA] = x;
    runKernel(kernel("add"), mem, {kA, kA, kA, 8});
    EXPECT_EQ(mem.arrays[kA], ref::add(x, x));
  }
  {
    // 2x2 times 2x2 written over a.
    const std::vector<float> a{1, 2, 3, 4};
    const std::vector<float> b{5, 6, 7, 8};
    VectorKernelMemory mem;
    mem.arrays[kA] = a;
    mem.arrays[kB] = b;
    runKernel(kernel("matmul"), mem, {kA, kB, kA, 2, 2, 2});
    expectNear(mem.arrays[kA], ref::matmul(a, b, 2, 2, 2), 1e-5f);
  }
}

TEST(Kernels, BadAccessThrowsDeviceFault) {
  VectorKernelMemory mem;
  mem.arrays[kA] = std::vector<float>(4);
  mem.arrays[kC] = std::vector<float>(8);
  const std::vector<uint64_t> words{kA, kC, 8};  // reads 8 floats from a 4-float array
  try {
    runKernel(kernel("relu"), mem, words);
    FAIL() << "expected DeviceFault";
  } catch (const DeviceFault& f) {
    EXPECT_EQ(f.error, DeviceError::IllegalAddress);
  }
  EXPECT_EQ(mem.arrays[kC], std::vector<float>(8));  // nothing written
}

TEST(Kernels, OverflowingSizesFault) {
  VectorKernelMemory mem;
  mem.arrays[kA] = std::vector<float>(4);
  const std::vector<uint64_t> mm{kA, kA, kA, uint64_t{1} << 32, uint64_t{1} << 32, 1};  // M*N overflows bytes
  try {
    kernel("matmul").run(mem, {mm, 1});
    FAIL() << "expected DeviceFault";
  } catch (const DeviceFault& f) {
    EXPECT_EQ(f.error, DeviceError::IllegalAddress);
  }
}

TEST(Kernels, MissingArgumentFaults) {
  VectorKernelMemory mem;
  mem.arrays[kA] = std::vector<float>(4);
  const std::vector<uint64_t> words{kA, kA};  // relu takes 3 arguments
  try {
    kernel("relu").run(mem, {words, 1});
    FAIL() << "expected DeviceFault";
  } catch (const DeviceFault& f) {
    EXPECT_EQ(f.error, DeviceError::IllegalKernel);
  }
}

TEST(Kernels, OversizedFillOutputFaultsBeforeAllocating) {
  VectorKernelMemory mem;
  mem.arrays[kC] = std::vector<float>(4);
  const std::vector<uint64_t> words{kC, uint64_t{1} << 61, packFloat(1.0f)};
  try {
    kernel("fill").run(mem, {words, 1});
    FAIL() << "expected DeviceFault";
  } catch (const DeviceFault& f) {
    EXPECT_EQ(f.error, DeviceError::IllegalAddress);
  }
  EXPECT_EQ(mem.arrays[kC], std::vector<float>(4));
}

TEST(Kernels, OversizedMatmulOutputFaultsBeforeAllocating) {
  // K = 0 makes both inputs empty, so only the M x N output can be out of range.
  VectorKernelMemory mem;
  mem.arrays[kA] = std::vector<float>(4);
  mem.arrays[kC] = std::vector<float>(4);
  const std::vector<uint64_t> words{kA, kA, kC, uint64_t{1} << 30, uint64_t{1} << 30, 0};
  try {
    kernel("matmul").run(mem, {words, 1});
    FAIL() << "expected DeviceFault";
  } catch (const DeviceFault& f) {
    EXPECT_EQ(f.error, DeviceError::IllegalAddress);
  }
  EXPECT_EQ(mem.arrays[kC], std::vector<float>(4));
}
