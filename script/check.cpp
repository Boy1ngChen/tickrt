#include "script/check.h"

#include <charconv>
#include <cmath>
#include <string>
#include <variant>
#include <vector>

#include "kernels/reference.h"

namespace tickrt {

namespace {

using Value = std::variant<std::vector<float>, std::string>;

std::string fmt(float f) {
  char buf[64];
  const auto r = std::to_chars(buf, buf + sizeof buf, f);
  return std::string(buf, r.ptr);
}

std::string mismatch(const std::string& fn, const char* param, size_t got, size_t want) {
  return "size mismatch: " + fn + " " + param + " has " + std::to_string(got) + " floats, expected " +
         std::to_string(want);
}

}  // namespace

std::variant<std::vector<float>, std::string> evalCheckExpr(
    const Expr& e, const std::function<std::vector<float>(const std::string&)>& readHostFloats) {
  if (e.kind == Expr::Kind::Name) return readHostFloats(e.text);
  if (e.kind != Expr::Kind::Call) return std::string("expected a host buffer or reference call");

  struct Arity {
    const char* name;
    size_t tensors, dims;
  };
  static constexpr Arity kFuncs[] = {
      {"relu_ref", 1, 0}, {"add_ref", 2, 0}, {"bias_add_ref", 2, 2}, {"matmul_ref", 2, 3}, {"softmax_ref", 1, 2}};
  const Arity* f = nullptr;
  for (const Arity& a : kFuncs) {
    if (e.text == a.name) f = &a;
  }
  if (f == nullptr) return "unknown reference function: " + e.text;
  if (e.args.size() != f->tensors + f->dims) {
    return "reference argument count mismatch: " + e.text + " takes " + std::to_string(f->tensors + f->dims) +
           ", got " + std::to_string(e.args.size());
  }
  std::vector<std::vector<float>> t;
  for (size_t i = 0; i < f->tensors; ++i) {
    Value v = evalCheckExpr(e.args[i], readHostFloats);
    if (auto* err = std::get_if<std::string>(&v)) return *err;
    t.push_back(std::move(std::get<std::vector<float>>(v)));
  }
  std::vector<size_t> d;
  for (size_t i = f->tensors; i < e.args.size(); ++i) {
    if (e.args[i].kind != Expr::Kind::Int || e.args[i].i <= 0) return std::string("expected a positive integer");
    d.push_back(static_cast<size_t>(e.args[i].i));
  }
  auto product = [](size_t a, size_t b, size_t* out) { return !__builtin_mul_overflow(a, b, out); };

  if (e.text == "relu_ref") return ref::relu(t[0]);
  if (e.text == "add_ref") {
    if (t[1].size() != t[0].size()) return mismatch(e.text, "b", t[1].size(), t[0].size());
    return ref::add(t[0], t[1]);
  }
  if (e.text == "bias_add_ref") {
    size_t n = 0;
    if (!product(d[0], d[1], &n)) return std::string("size overflow");
    if (t[0].size() != n) return mismatch(e.text, "x", t[0].size(), n);
    if (t[1].size() != d[1]) return mismatch(e.text, "b", t[1].size(), d[1]);
    return ref::biasAdd(t[0], t[1], d[0], d[1]);
  }
  if (e.text == "matmul_ref") {
    size_t mk = 0, kn = 0, mn = 0;
    if (!product(d[0], d[2], &mk) || !product(d[2], d[1], &kn) || !product(d[0], d[1], &mn)) {
      return std::string("size overflow");
    }
    if (t[0].size() != mk) return mismatch(e.text, "a", t[0].size(), mk);
    if (t[1].size() != kn) return mismatch(e.text, "b", t[1].size(), kn);
    return ref::matmul(t[0], t[1], d[0], d[1], d[2]);
  }
  size_t n = 0;
  if (!product(d[0], d[1], &n)) return std::string("size overflow");
  if (t[0].size() != n) return mismatch(e.text, "x", t[0].size(), n);
  return ref::softmax(t[0], d[0], d[1]);
}

bool floatsClose(std::span<const float> got, std::span<const float> want, std::string* why) {
  if (got.size() != want.size()) {
    if (why) *why = "length differs: got " + std::to_string(got.size()) + ", expected " + std::to_string(want.size());
    return false;
  }
  for (size_t i = 0; i < got.size(); ++i) {
    const float a = got[i], b = want[i];
    if (a == b) continue;
    if (std::isfinite(a) && std::isfinite(b) && std::fabs(static_cast<double>(a) - b) <= 1e-4 + 1e-4 * std::fabs(static_cast<double>(b))) continue;
    if (why) *why = "element " + std::to_string(i) + " differs: got " + fmt(a) + ", expected " + fmt(b);
    return false;
  }
  return true;
}

}  // namespace tickrt
