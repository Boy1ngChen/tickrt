#include "sim/paged_memory.h"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <stdexcept>

#include "sim/address.h"

namespace tickrt {

namespace {

constexpr std::array<uint8_t, PagedMemory::kPageSize> kZeroPage{};

}  // namespace

// Validates before anything is allocated, so a bad size can never leave a page table that is
// smaller than size() (inBounds would then admit accesses past the end of pages_).
uint64_t PagedMemory::checkedPageCount(uint64_t bytes) {
  if (bytes > kOffsetMask + 1) {
    throw std::invalid_argument("paged memory: size exceeds the 56-bit address space");
  }
  return bytes / kPageSize + (bytes % kPageSize != 0 ? 1 : 0);
}

PagedMemory::PagedMemory(uint64_t bytes) : size_(bytes), pages_(static_cast<size_t>(checkedPageCount(bytes))) {}

PagedMemory::Page& PagedMemory::writablePage(size_t index) {
  std::shared_ptr<Page>& page = pages_[index];
  if (!page) {
    page = std::make_shared<Page>();  // value-initialized: all zeros
  } else if (page.use_count() > 1) {
    page = std::make_shared<Page>(*page);
  }
  return *page;
}

void PagedMemory::read(uint64_t off, std::span<uint8_t> dst) const {
  assert(inBounds(off, dst.size()));
  size_t done = 0;
  while (done < dst.size()) {
    const uint64_t pos = off + done;
    const size_t index = static_cast<size_t>(pos / kPageSize);
    const size_t in_page = static_cast<size_t>(pos % kPageSize);
    const size_t chunk = std::min<size_t>(kPageSize - in_page, dst.size() - done);
    const std::shared_ptr<Page>& page = pages_[index];
    if (page) {
      std::memcpy(dst.data() + done, page->data() + in_page, chunk);
    } else {
      std::memset(dst.data() + done, 0, chunk);
    }
    done += chunk;
  }
}

void PagedMemory::write(uint64_t off, std::span<const uint8_t> src) {
  assert(inBounds(off, src.size()));
  size_t done = 0;
  while (done < src.size()) {
    const uint64_t pos = off + done;
    const size_t index = static_cast<size_t>(pos / kPageSize);
    const size_t in_page = static_cast<size_t>(pos % kPageSize);
    const size_t chunk = std::min<size_t>(kPageSize - in_page, src.size() - done);
    std::memcpy(writablePage(index).data() + in_page, src.data() + done, chunk);
    done += chunk;
  }
}

void PagedMemory::fill(uint64_t off, uint64_t n, uint8_t v) {
  assert(inBounds(off, n));
  uint64_t done = 0;
  while (done < n) {
    const uint64_t pos = off + done;
    const size_t index = static_cast<size_t>(pos / kPageSize);
    const size_t in_page = static_cast<size_t>(pos % kPageSize);
    const size_t chunk = static_cast<size_t>(std::min<uint64_t>(kPageSize - in_page, n - done));
    if (v == 0 && chunk == kPageSize) {
      pages_[index].reset();  // a whole page of zeros needs no storage
    } else if (!(v == 0 && !pages_[index])) {
      std::memset(writablePage(index).data() + in_page, v, chunk);
    }
    done += chunk;
  }
}

size_t PagedMemory::materializedPages() const {
  return static_cast<size_t>(std::count_if(pages_.begin(), pages_.end(),
                                           [](const std::shared_ptr<Page>& p) { return p != nullptr; }));
}

void PagedMemory::hashInto(Fnv1a& h) const {
  h.add(size_);
  uint64_t remaining = size_;
  for (const std::shared_ptr<Page>& page : pages_) {
    // Bytes past size_ in the last page are never written, but hash only the addressable part anyway.
    const size_t len = static_cast<size_t>(std::min<uint64_t>(kPageSize, remaining));
    h.addBytes(page ? page->data() : kZeroPage.data(), len);
    remaining -= len;
  }
}

}  // namespace tickrt
