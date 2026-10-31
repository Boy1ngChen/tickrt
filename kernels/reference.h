#pragma once

#include <cstddef>
#include <span>
#include <vector>

// Plain CPU reference implementations of the builtin kernels. Matrices are row-major.
namespace tickrt::ref {

std::vector<float> fill(size_t n, float value);
// a and b have the same size.
std::vector<float> add(std::span<const float> a, std::span<const float> b);
// x is rows x cols, bias has cols elements and is added to every row.
std::vector<float> biasAdd(std::span<const float> x, std::span<const float> bias, size_t rows, size_t cols);
std::vector<float> relu(std::span<const float> x);
// a is M x K, b is K x N, the result is M x N.
std::vector<float> matmul(std::span<const float> a, std::span<const float> b, size_t M, size_t N, size_t K);
// Row-wise softmax of a rows x cols matrix; subtracts each row's max first for stability.
std::vector<float> softmax(std::span<const float> x, size_t rows, size_t cols);

}  // namespace tickrt::ref
