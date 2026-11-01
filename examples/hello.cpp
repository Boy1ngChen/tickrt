// hello.cpp: the smallest TickRT program. It runs relu on 1024 floats through the CUDA-like C API
// and compares the result with the CPU reference.

#include <cstdint>
#include <cstdio>
#include <vector>

#include "kernels/reference.h"
#include "runtime/sim_runtime.h"

namespace {

bool check(simError_t e, const char* what) {
  if (e == simSuccess) return true;
  std::fprintf(stderr, "%s failed: %s\n", what, simGetErrorString(e));
  return false;
}

}  // namespace

int main() {
  constexpr size_t n = 1024;
  constexpr size_t bytes = n * sizeof(float);
  std::vector<float> input(n);
  for (size_t i = 0; i < n; ++i) input[i] = static_cast<float>(i) - 512.0f;  // -512 .. 511

  // Pinned host buffers and device buffers are simulated addresses.
  void *h_in = nullptr, *h_out = nullptr, *d_in = nullptr, *d_out = nullptr;
  if (!check(simMallocHost(&h_in, bytes), "simMallocHost") || !check(simMallocHost(&h_out, bytes), "simMallocHost") ||
      !check(simHostWrite(h_in, input.data(), bytes), "simHostWrite") ||
      !check(simMalloc(&d_in, bytes), "simMalloc") || !check(simMalloc(&d_out, bytes), "simMalloc")) {
    return 1;
  }

  simKernel_t relu = 0;
  const uint64_t args[] = {reinterpret_cast<uintptr_t>(d_in), reinterpret_cast<uintptr_t>(d_out), n};
  if (!check(simMemcpyAsync(d_in, h_in, bytes, simMemcpyHostToDevice, nullptr), "simMemcpyAsync") ||
      !check(simGetKernel(&relu, "relu"), "simGetKernel") ||
      !check(simLaunchKernel(relu, {4, 1, 1}, args, 3, nullptr), "simLaunchKernel") ||
      !check(simMemcpyAsync(h_out, d_out, bytes, simMemcpyDeviceToHost, nullptr), "simMemcpyAsync") ||
      !check(simDeviceSynchronize(), "simDeviceSynchronize")) {
    return 1;
  }

  std::vector<float> output(n);
  if (!check(simHostRead(output.data(), h_out, bytes), "simHostRead")) return 1;
  const std::vector<float> want = tickrt::ref::relu(input);
  for (size_t i = 0; i < n; ++i) {
    if (output[i] != want[i]) {
      std::printf("mismatch at %zu: got %g, expected %g\n", i, static_cast<double>(output[i]),
                  static_cast<double>(want[i]));
      return 1;
    }
  }
  std::printf("hello: relu of %zu floats matches the reference\n", n);
  return 0;
}
