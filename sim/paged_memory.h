#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "util/hash.h"

namespace tickrt {

// Byte-addressable memory made of 4 KiB copy-on-write pages. Copying a PagedMemory copies only
// the page table; pages are shared until one side writes to them. A null page reads as zeros,
// so memory that was never written costs nothing.
class PagedMemory {
 public:
  static constexpr uint32_t kPageSize = 4096;

  // Throws std::invalid_argument when bytes exceeds the 56-bit address space (kOffsetMask + 1).
  explicit PagedMemory(uint64_t bytes = 0);

  uint64_t size() const { return size_; }

  // True when [off, off + n) lies inside the memory. Never overflows.
  bool inBounds(uint64_t off, uint64_t n) const { return off <= size_ && n <= size_ - off; }

  // Precondition for read, write and fill: inBounds(off, length).
  void read(uint64_t off, std::span<uint8_t> dst) const;
  void write(uint64_t off, std::span<const uint8_t> src);
  void fill(uint64_t off, uint64_t n, uint8_t v);

  // Number of pages that hold their own storage.
  size_t materializedPages() const;

  // Hashes the size and the content; a null page hashes exactly like a page of zeros.
  void hashInto(Fnv1a& h) const;

 private:
  using Page = std::array<uint8_t, kPageSize>;

  static uint64_t checkedPageCount(uint64_t bytes);

  // Returns a page that this memory owns exclusively, allocating or copying it if needed.
  Page& writablePage(size_t index);

  uint64_t size_ = 0;
  std::vector<std::shared_ptr<Page>> pages_;
};

}  // namespace tickrt
