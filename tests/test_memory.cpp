// Tests for the sim layer's memory building blocks: tagged addresses (sim/address.h) and
// copy-on-write paged memory (sim/paged_memory.h). They prove that addresses round-trip, that
// copies share pages until written, that untouched pages read as zeros and that the hash depends
// only on content.
// Run only these: ./build/tickrt_tests --gtest_filter='Address.*:PagedMemory.*'

#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "sim/address.h"
#include "sim/paged_memory.h"
#include "util/hash.h"

using namespace tickrt;

namespace {

uint64_t hashOf(const PagedMemory& m) {
  Fnv1a h;
  m.hashInto(h);
  return h.value();
}

}  // namespace

TEST(Address, RoundTrip) {
  EXPECT_EQ(makeDeviceAddr(1, 0x40), 0x1100000000000040ull);
  EXPECT_EQ(addrDevice(makeDeviceAddr(3, 7)), 3);
  EXPECT_EQ(addrOffset(makeDeviceAddr(3, 7)), 7u);
  EXPECT_TRUE(isHostAddr(makeHostAddr(5)));
  EXPECT_EQ(addrDevice(makeHostAddr(5)), -1);
  EXPECT_FALSE(isHostAddr(0));
  EXPECT_FALSE(isDeviceAddr(0x1234));
}

TEST(Address, SpacesAreDisjoint) {
  EXPECT_EQ(makeHostAddr(5), 0x0100000000000005ull);
  EXPECT_FALSE(isDeviceAddr(makeHostAddr(5)));
  EXPECT_FALSE(isHostAddr(makeDeviceAddr(0, 5)));
  EXPECT_TRUE(isDeviceAddr(makeDeviceAddr(0, 0)));
  EXPECT_TRUE(isDeviceAddr(makeDeviceAddr(15, kOffsetMask)));
  EXPECT_EQ(addrDevice(makeDeviceAddr(15, kOffsetMask)), 15);
  EXPECT_EQ(addrOffset(makeDeviceAddr(15, kOffsetMask)), kOffsetMask);
  EXPECT_EQ(addrOffset(makeHostAddr(kOffsetMask)), kOffsetMask);
  // Tag 32 would be "GPU 16", which does not exist.
  EXPECT_FALSE(isDeviceAddr(32ull << 56));
  EXPECT_EQ(addrDevice(32ull << 56), -1);
  EXPECT_EQ(addrDevice(0), -1);
  static_assert(makeDeviceAddr(2, 9) == 0x1200000000000009ull);
}

TEST(PagedMemory, FreshReadsZeroWithoutPages) {
  PagedMemory m(8192);
  EXPECT_EQ(m.size(), 8192u);
  std::array<uint8_t, 16> buf;
  buf.fill(0xAB);
  m.read(100, buf);
  for (uint8_t b : buf) EXPECT_EQ(b, 0);
  EXPECT_EQ(m.materializedPages(), 0u);
}

TEST(PagedMemory, WriteAcrossPageBoundary) {
  PagedMemory m(8192);
  const std::array<uint8_t, 4> src{1, 2, 3, 4};
  m.write(4094, src);
  std::array<uint8_t, 4> dst{};
  m.read(4094, dst);
  EXPECT_EQ(dst, src);
  EXPECT_EQ(m.materializedPages(), 2u);
}

TEST(PagedMemory, CopyOnWrite) {
  PagedMemory a(8192);
  uint8_t one = 1;
  a.write(0, {&one, 1});
  PagedMemory b = a;
  uint8_t two = 2;
  b.write(0, {&two, 1});
  uint8_t x;
  a.read(0, {&x, 1});
  EXPECT_EQ(x, 1);
  b.read(0, {&x, 1});
  EXPECT_EQ(x, 2);
}

TEST(PagedMemory, FillSpansPages) {
  PagedMemory m(3 * PagedMemory::kPageSize);
  m.fill(4000, 5000, 0x7F);
  std::vector<uint8_t> buf(3 * PagedMemory::kPageSize);
  m.read(0, buf);
  for (size_t i = 0; i < buf.size(); ++i) {
    const uint8_t expected = (i >= 4000 && i < 9000) ? 0x7F : 0;
    ASSERT_EQ(buf[i], expected) << "byte " << i;
  }
  EXPECT_EQ(m.materializedPages(), 3u);
}

TEST(PagedMemory, FillDoesNotLeakIntoCopies) {
  PagedMemory a(8192);
  a.fill(0, 8192, 1);
  PagedMemory b = a;
  b.fill(10, 1, 9);
  uint8_t x;
  a.read(10, {&x, 1});
  EXPECT_EQ(x, 1);
}

TEST(PagedMemory, HashIgnoresMaterialization) {
  PagedMemory fresh(8192);
  PagedMemory zeroed(8192);
  zeroed.fill(0, 8192, 0);
  EXPECT_EQ(hashOf(fresh), hashOf(zeroed));

  // A page that was written and then zeroed again is materialized but hashes like a fresh one.
  PagedMemory rewritten(8192);
  uint8_t v = 5;
  rewritten.write(4100, {&v, 1});
  v = 0;
  rewritten.write(4100, {&v, 1});
  EXPECT_EQ(rewritten.materializedPages(), 1u);
  EXPECT_EQ(hashOf(fresh), hashOf(rewritten));

  PagedMemory changed(8192);
  v = 1;
  changed.write(8191, {&v, 1});
  EXPECT_NE(hashOf(fresh), hashOf(changed));
}

TEST(PagedMemory, HashCoversSize) {
  EXPECT_NE(hashOf(PagedMemory(4096)), hashOf(PagedMemory(8192)));
}

TEST(PagedMemory, PartialLastPage) {
  PagedMemory m(5000);
  EXPECT_TRUE(m.inBounds(4999, 1));
  EXPECT_FALSE(m.inBounds(4999, 2));
  uint8_t v = 3;
  m.write(4999, {&v, 1});
  uint8_t x = 0;
  m.read(4999, {&x, 1});
  EXPECT_EQ(x, 3);
}

TEST(PagedMemory, RejectsSizeBeyondAddressSpace) {
  // Offsets are 56 bits, so the largest memory is kOffsetMask + 1 bytes. Larger sizes used to
  // overflow the page count and leave an empty page table behind a huge size().
  EXPECT_THROW(PagedMemory(UINT64_MAX), std::invalid_argument);
  EXPECT_THROW(PagedMemory(kOffsetMask + 2), std::invalid_argument);
}

TEST(PagedMemory, InBounds) {
  PagedMemory m(4096);
  EXPECT_TRUE(m.inBounds(4095, 1));
  EXPECT_FALSE(m.inBounds(4096, 1));
  EXPECT_FALSE(m.inBounds(UINT64_MAX, 2));
  EXPECT_TRUE(m.inBounds(0, 4096));
  EXPECT_TRUE(m.inBounds(4096, 0));
  EXPECT_FALSE(m.inBounds(4097, 0));
  EXPECT_FALSE(m.inBounds(1, UINT64_MAX));
}
