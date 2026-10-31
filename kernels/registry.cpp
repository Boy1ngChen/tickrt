#include "kernels/registry.h"

#include <bit>
#include <climits>
#include <cstdint>
#include <utility>

#include "kernels/reference.h"
#include "sim/device_error.h"

#ifdef TICKRT_HAVE_ACCELERATE
#include <Accelerate/Accelerate.h>
#endif

namespace tickrt {

uint64_t packFloat(float f) { return std::bit_cast<uint32_t>(f); }

float unpackFloat(uint64_t w) { return std::bit_cast<float>(static_cast<uint32_t>(w)); }

uint64_t KernelArgs::u(size_t i) const {
  if (i >= words.size()) throw DeviceFault{DeviceError::IllegalKernel};
  return words[i];
}

float KernelArgs::f(size_t i) const { return unpackFloat(u(i)); }

namespace {

constexpr uint64_t kMaxFloats = UINT64_MAX / sizeof(float);

// Element count of an access. A count whose byte size does not fit in 64 bits cannot lie inside
// any memory, so it faults before anything is allocated or read.
size_t floatCount(uint64_t n) {
  if (n > kMaxFloats || n > SIZE_MAX) throw DeviceFault{DeviceError::IllegalAddress};
  return static_cast<size_t>(n);
}

size_t floatCount(uint64_t a, uint64_t b) {
  uint64_t n = 0;
  if (__builtin_mul_overflow(a, b, &n)) throw DeviceFault{DeviceError::IllegalAddress};
  return floatCount(n);
}

// Faults unless [addr, addr + 4 * count) is accessible. Used before allocating an output that no
// input bounds already: a valid range lies in device memory, so the probe read stays small.
void checkRange(KernelMemory& mem, uint64_t addr, size_t count) { static_cast<void>(mem.readFloats(addr, count)); }

uint64_t mulSaturating(uint64_t a, uint64_t b) {
  uint64_t n = 0;
  return __builtin_mul_overflow(a, b, &n) ? UINT64_MAX : n;
}

uint64_t ceilDiv(uint64_t n, uint64_t d) { return n / d + (n % d != 0 ? 1 : 0); }

// Clamps a block count to [1, UINT32_MAX].
uint32_t gridBlocks(uint64_t blocks) {
  if (blocks == 0) return 1;
  return blocks > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(blocks);
}

uint64_t word(std::span<const uint64_t> words, size_t i) { return KernelArgs{words}.u(i); }

double d(uint64_t v) { return static_cast<double>(v); }

constexpr uint64_t kBlockThreads = 256;  // elements per block for elementwise kernels
constexpr uint64_t kMatmulTile = 16;     // output tile edge per block

KernelDesc fillKernel() {
  return {
      "fill",
      {"out", "n", "value"},
      [](const KernelArgs& a) { return Cost{0, 4 * d(a.u(1))}; },
      [](std::span<const uint64_t> w) { return gridBlocks(ceilDiv(word(w, 1), kBlockThreads)); },
      [](KernelMemory& mem, const KernelArgs& a) {
        const size_t n = floatCount(a.u(1));
        checkRange(mem, a.u(0), n);
        mem.writeFloats(a.u(0), ref::fill(n, a.f(2)));
      },
  };
}

KernelDesc addKernel() {
  return {
      "add",
      {"a", "b", "out", "n"},
      [](const KernelArgs& a) { return Cost{d(a.u(3)), 12 * d(a.u(3))}; },
      [](std::span<const uint64_t> w) { return gridBlocks(ceilDiv(word(w, 3), kBlockThreads)); },
      [](KernelMemory& mem, const KernelArgs& a) {
        const size_t n = floatCount(a.u(3));
        const auto x = mem.readFloats(a.u(0), n);
        const auto y = mem.readFloats(a.u(1), n);
        mem.writeFloats(a.u(2), ref::add(x, y));
      },
  };
}

KernelDesc biasAddKernel() {
  return {
      "bias_add",
      {"x", "bias", "out", "rows", "cols"},
      [](const KernelArgs& a) {
        const double elems = d(a.u(3)) * d(a.u(4));
        return Cost{elems, 4 * (2 * elems + d(a.u(4)))};
      },
      [](std::span<const uint64_t> w) {
        return gridBlocks(ceilDiv(mulSaturating(word(w, 3), word(w, 4)), kBlockThreads));
      },
      [](KernelMemory& mem, const KernelArgs& a) {
        const uint64_t rows = a.u(3), cols = a.u(4);
        const size_t elems = floatCount(rows, cols);
        const auto x = mem.readFloats(a.u(0), elems);
        const auto bias = mem.readFloats(a.u(1), floatCount(cols));
        mem.writeFloats(a.u(2), ref::biasAdd(x, bias, static_cast<size_t>(rows), static_cast<size_t>(cols)));
      },
  };
}

KernelDesc reluKernel() {
  return {
      "relu",
      {"in", "out", "n"},
      [](const KernelArgs& a) { return Cost{d(a.u(2)), 8 * d(a.u(2))}; },
      [](std::span<const uint64_t> w) { return gridBlocks(ceilDiv(word(w, 2), kBlockThreads)); },
      [](KernelMemory& mem, const KernelArgs& a) {
        const auto x = mem.readFloats(a.u(0), floatCount(a.u(2)));
        mem.writeFloats(a.u(1), ref::relu(x));
      },
  };
}

std::vector<float> runMatmul(std::span<const float> a, std::span<const float> b, size_t M, size_t N, size_t K) {
#ifdef TICKRT_HAVE_ACCELERATE
  // sgemm needs int dimensions and leading dimensions of at least 1; the reference covers the rest.
  if (M > 0 && N > 0 && K > 0 && M <= INT_MAX && N <= INT_MAX && K <= INT_MAX) {
    std::vector<float> c(M * N);
    const int m = static_cast<int>(M), n = static_cast<int>(N), k = static_cast<int>(K);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1.0f, a.data(), k, b.data(), n, 0.0f,
                c.data(), n);
    return c;
  }
#endif
  return ref::matmul(a, b, M, N, K);
}

KernelDesc matmulKernel() {
  return {
      "matmul",
      {"a", "b", "c", "M", "N", "K"},
      [](const KernelArgs& a) {
        const double M = d(a.u(3)), N = d(a.u(4)), K = d(a.u(5));
        return Cost{2 * M * N * K, 4 * (M * K + K * N + M * N)};
      },
      [](std::span<const uint64_t> w) {
        return gridBlocks(mulSaturating(ceilDiv(word(w, 3), kMatmulTile), ceilDiv(word(w, 4), kMatmulTile)));
      },
      [](KernelMemory& mem, const KernelArgs& a) {
        const uint64_t M = a.u(3), N = a.u(4), K = a.u(5);
        const size_t a_count = floatCount(M, K), b_count = floatCount(K, N), c_count = floatCount(M, N);
        const auto x = mem.readFloats(a.u(0), a_count);
        const auto y = mem.readFloats(a.u(1), b_count);
        checkRange(mem, a.u(2), c_count);  // M x N is not bounded by the inputs (e.g. K = 0)
        mem.writeFloats(a.u(2), runMatmul(x, y, static_cast<size_t>(M), static_cast<size_t>(N),
                                          static_cast<size_t>(K)));
      },
  };
}

KernelDesc softmaxKernel() {
  return {
      "softmax",
      {"in", "out", "rows", "cols"},
      [](const KernelArgs& a) {
        const double elems = d(a.u(2)) * d(a.u(3));
        return Cost{5 * elems, 8 * elems};
      },
      [](std::span<const uint64_t> w) { return gridBlocks(word(w, 2)); },
      [](KernelMemory& mem, const KernelArgs& a) {
        const uint64_t rows = a.u(2), cols = a.u(3);
        const auto x = mem.readFloats(a.u(0), floatCount(rows, cols));
        mem.writeFloats(a.u(1), ref::softmax(x, static_cast<size_t>(rows), static_cast<size_t>(cols)));
      },
  };
}

}  // namespace

KernelRegistry::KernelRegistry(std::vector<KernelDesc> kernels) : kernels_(std::move(kernels)) {}

const KernelRegistry& KernelRegistry::builtin() {
  static const KernelRegistry registry({fillKernel(), addKernel(), biasAddKernel(), reluKernel(), matmulKernel(),
                                        softmaxKernel()});
  return registry;
}

std::optional<uint32_t> KernelRegistry::find(std::string_view name) const {
  for (size_t i = 0; i < kernels_.size(); ++i) {
    if (kernels_[i].name == name) return static_cast<uint32_t>(i);
  }
  return std::nullopt;
}

const KernelDesc& KernelRegistry::at(uint32_t id) const { return kernels_.at(id); }

size_t KernelRegistry::size() const { return kernels_.size(); }

}  // namespace tickrt
