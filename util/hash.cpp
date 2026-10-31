#include "util/hash.h"

namespace tickrt {

void Fnv1a::addBytes(const void* data, size_t n) {
  const auto* bytes = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < n; ++i) {
    state_ ^= bytes[i];
    state_ *= kPrime;
  }
}

void Fnv1a::addString(std::string_view s) {
  add(static_cast<uint64_t>(s.size()));
  addBytes(s.data(), s.size());
}

uint64_t Fnv1a::value() const { return state_; }

}  // namespace tickrt
