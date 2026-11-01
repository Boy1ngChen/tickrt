#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "util/hash.h"

namespace tickrt {

// First-fit allocator over the offset range [begin, end). Every block size is a multiple of the
// alignment; releasing a block merges it with free neighbors.
class RangeAllocator {
 public:
  struct Block {
    uint64_t offset, size;
    bool used;
    bool operator==(const Block&) const = default;
  };

  RangeAllocator() = default;
  // Precondition: begin <= end and alignment > 0. begin should be aligned.
  RangeAllocator(uint64_t begin, uint64_t end, uint64_t alignment = 256);

  // The lowest-addressed free block that fits bytes rounded up to the alignment; nullopt when
  // bytes == 0 or nothing fits.
  std::optional<uint64_t> allocate(uint64_t bytes);
  // false unless offset starts an allocated block.
  bool release(uint64_t offset);

  // Sorted by address, adjacent free blocks merged.
  std::vector<Block> blocks() const { return blocks_; }
  // Sum of the (aligned) sizes of the used blocks.
  uint64_t bytesInUse() const;

  void hashInto(Fnv1a& h) const;

 private:
  uint64_t alignment_ = 1;
  std::vector<Block> blocks_;
};

}  // namespace tickrt
