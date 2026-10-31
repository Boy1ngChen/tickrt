#include "kernels/reference.h"

#include <algorithm>
#include <cmath>

namespace tickrt::ref {

std::vector<float> fill(size_t n, float value) { return std::vector<float>(n, value); }

std::vector<float> add(std::span<const float> a, std::span<const float> b) {
  const size_t n = std::min(a.size(), b.size());
  std::vector<float> out(n);
  for (size_t i = 0; i < n; ++i) out[i] = a[i] + b[i];
  return out;
}

std::vector<float> biasAdd(std::span<const float> x, std::span<const float> bias, size_t rows, size_t cols) {
  std::vector<float> out(rows * cols);
  if (out.empty()) return out;  // also avoids spinning over rows when cols == 0
  for (size_t r = 0; r < rows; ++r) {
    for (size_t c = 0; c < cols; ++c) out[r * cols + c] = x[r * cols + c] + bias[c];
  }
  return out;
}

std::vector<float> relu(std::span<const float> x) {
  std::vector<float> out(x.size());
  for (size_t i = 0; i < x.size(); ++i) out[i] = x[i] > 0.0f ? x[i] : 0.0f;
  return out;
}

std::vector<float> matmul(std::span<const float> a, std::span<const float> b, size_t M, size_t N, size_t K) {
  std::vector<float> c(M * N, 0.0f);
  if (c.empty()) return c;
  for (size_t i = 0; i < M; ++i) {
    for (size_t j = 0; j < N; ++j) {
      float sum = 0.0f;
      for (size_t k = 0; k < K; ++k) sum += a[i * K + k] * b[k * N + j];
      c[i * N + j] = sum;
    }
  }
  return c;
}

std::vector<float> softmax(std::span<const float> x, size_t rows, size_t cols) {
  std::vector<float> out(rows * cols);
  if (out.empty()) return out;
  for (size_t r = 0; r < rows; ++r) {
    const float* in = x.data() + r * cols;
    float* y = out.data() + r * cols;
    float max = in[0];
    for (size_t c = 1; c < cols; ++c) max = std::max(max, in[c]);
    float sum = 0.0f;
    for (size_t c = 0; c < cols; ++c) {
      y[c] = std::exp(in[c] - max);
      sum += y[c];
    }
    for (size_t c = 0; c < cols; ++c) y[c] /= sum;
  }
  return out;
}

}  // namespace tickrt::ref
