// Tests for the FNV-1a hash in util/hash.h, the utility behind every state hash and trace hash.
// They prove known reference values, length-prefixed strings and that add() hashes an object's
// bytes.
// Run only these: ./build/tickrt_tests --gtest_filter='Fnv1a.*'

#include <cstdint>

#include <gtest/gtest.h>

#include "util/hash.h"

TEST(Fnv1a, KnownVectors) {
  EXPECT_EQ(tickrt::Fnv1a{}.value(), 0xcbf29ce484222325ull);
  tickrt::Fnv1a h;
  h.addBytes("a", 1);
  EXPECT_EQ(h.value(), 0xaf63dc4c8601ec8cull);
}

TEST(Fnv1a, StringIsLengthPrefixed) {
  tickrt::Fnv1a a, b;
  a.addString("ab");
  a.addString("c");
  b.addString("a");
  b.addString("bc");
  EXPECT_NE(a.value(), b.value());
}

TEST(Fnv1a, AddHashesObjectBytes) {
  const uint32_t v = 0x01020304u;
  tickrt::Fnv1a a, b;
  a.add(v);
  b.addBytes(&v, sizeof v);
  EXPECT_EQ(a.value(), b.value());
}

namespace {
struct FloatBox {
  float value;
};
}  // namespace

TEST(Fnv1a, AddAcceptsTriviallyCopyableAggregates) {
  const FloatBox box{1.5f};
  tickrt::Fnv1a a, b;
  a.add(box);
  b.addBytes(&box, sizeof box);
  EXPECT_EQ(a.value(), b.value());
}
