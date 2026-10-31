#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <type_traits>

namespace tickrt {

// 64-bit FNV-1a, used for state hashes and trace hashes.
class Fnv1a {
 public:
  void addBytes(const void* data, size_t n);

  // Hashes the object representation of v. Only pass types without padding bytes: padding is
  // indeterminate and would make hashes nondeterministic. Hash padded structs field by field.
  template <class T>
    requires std::is_trivially_copyable_v<T>
  void add(const T& v) {
    addBytes(&v, sizeof v);
  }

  // Length first, then content, so ("ab", "c") and ("a", "bc") hash differently.
  void addString(std::string_view s);

  uint64_t value() const;

 private:
  static constexpr uint64_t kOffsetBasis = 14695981039346656037ull;
  static constexpr uint64_t kPrime = 1099511628211ull;
  uint64_t state_ = kOffsetBasis;
};

}  // namespace tickrt
