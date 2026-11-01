// Proves RangeAllocator (runtime/ layer, runtime/range_allocator.h): first-fit placement with
// alignment, merging of free neighbors on release, exhaustion and double free, ranges that do not
// start at 0, the empty default allocator, and that the hash covers every block.
// Run only these tests: ./build/tickrt_tests --gtest_filter='RangeAllocator.*'

#include <gtest/gtest.h>

#include <cstdint>
#include <optional>

#include "runtime/range_allocator.h"
#include "util/hash.h"

namespace tickrt {
namespace {

using Block = RangeAllocator::Block;

TEST(RangeAllocator, FirstFitAndCoalesce) {
  RangeAllocator a(0, 4096, 256);
  const auto x = a.allocate(100);
  const auto y = a.allocate(300);
  const auto z = a.allocate(10);
  ASSERT_EQ(x, std::optional<uint64_t>(0));
  ASSERT_EQ(y, std::optional<uint64_t>(256));
  ASSERT_EQ(z, std::optional<uint64_t>(768));
  EXPECT_EQ(a.bytesInUse(), 1024u);

  EXPECT_TRUE(a.release(*y));
  EXPECT_TRUE(a.release(*x));
  const auto blocks = a.blocks();
  ASSERT_EQ(blocks.size(), 3u);
  EXPECT_EQ(blocks[0], (Block{0, 768, false}));
  EXPECT_EQ(blocks[1], (Block{768, 256, true}));
  EXPECT_EQ(blocks[2], (Block{1024, 3072, false}));
  EXPECT_EQ(a.bytesInUse(), 256u);

  // First fit reuses the merged hole at the start.
  EXPECT_EQ(a.allocate(600), std::optional<uint64_t>(0));
  EXPECT_TRUE(a.release(0));
  EXPECT_TRUE(a.release(768));
  EXPECT_EQ(a.blocks(), (std::vector<Block>{{0, 4096, false}}));
  EXPECT_EQ(a.bytesInUse(), 0u);
}

TEST(RangeAllocator, ExhaustionAndDoubleFree) {
  RangeAllocator a(0, 4096, 256);
  EXPECT_EQ(a.allocate(5000), std::nullopt);
  EXPECT_EQ(a.allocate(0), std::nullopt);
  EXPECT_EQ(a.allocate(UINT64_MAX), std::nullopt);
  ASSERT_EQ(a.allocate(4096), std::optional<uint64_t>(0));
  EXPECT_EQ(a.allocate(1), std::nullopt);
  EXPECT_TRUE(a.release(0));
  EXPECT_FALSE(a.release(0));
  EXPECT_FALSE(a.release(256));  // not the start of a block
}

TEST(RangeAllocator, NonZeroBeginAndOffsetsInsideBlocks) {
  RangeAllocator a(8192, 8192 + 2048, 256);
  ASSERT_EQ(a.allocate(512), std::optional<uint64_t>(8192));
  EXPECT_FALSE(a.release(8192 + 256));  // inside the block, not its start
  EXPECT_FALSE(a.release(0));           // outside the range
  EXPECT_TRUE(a.release(8192));
}

TEST(RangeAllocator, DefaultIsEmpty) {
  RangeAllocator a;
  EXPECT_EQ(a.allocate(1), std::nullopt);
  EXPECT_TRUE(a.blocks().empty());
}

TEST(RangeAllocator, HashCoversBlocks) {
  RangeAllocator a(0, 4096, 256), b(0, 4096, 256);
  Fnv1a ha, hb;
  a.hashInto(ha);
  b.hashInto(hb);
  EXPECT_EQ(ha.value(), hb.value());
  ASSERT_TRUE(b.allocate(1).has_value());
  Fnv1a hc;
  b.hashInto(hc);
  EXPECT_NE(ha.value(), hc.value());
}

}  // namespace
}  // namespace tickrt
