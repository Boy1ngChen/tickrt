#include "runtime/range_allocator.h"

#include <algorithm>

namespace tickrt {

RangeAllocator::RangeAllocator(uint64_t begin, uint64_t end, uint64_t alignment)
    : alignment_(alignment == 0 ? 1 : alignment) {
  if (end > begin) blocks_.push_back({begin, end - begin, false});
}

std::optional<uint64_t> RangeAllocator::allocate(uint64_t bytes) {
  if (bytes == 0 || bytes > UINT64_MAX - (alignment_ - 1)) return std::nullopt;
  const uint64_t need = (bytes + alignment_ - 1) / alignment_ * alignment_;
  for (size_t i = 0; i < blocks_.size(); ++i) {
    Block& b = blocks_[i];
    if (b.used || b.size < need) continue;
    const uint64_t offset = b.offset;
    if (b.size > need) {
      const Block rest{b.offset + need, b.size - need, false};
      b.size = need;
      b.used = true;
      blocks_.insert(blocks_.begin() + static_cast<std::ptrdiff_t>(i) + 1, rest);
    } else {
      b.used = true;
    }
    return offset;
  }
  return std::nullopt;
}

bool RangeAllocator::release(uint64_t offset) {
  const auto it = std::find_if(blocks_.begin(), blocks_.end(), [&](const Block& b) { return b.offset == offset; });
  if (it == blocks_.end() || !it->used) return false;
  it->used = false;
  auto i = static_cast<size_t>(it - blocks_.begin());
  if (i + 1 < blocks_.size() && !blocks_[i + 1].used) {
    blocks_[i].size += blocks_[i + 1].size;
    blocks_.erase(blocks_.begin() + static_cast<std::ptrdiff_t>(i) + 1);
  }
  if (i > 0 && !blocks_[i - 1].used) {
    blocks_[i - 1].size += blocks_[i].size;
    blocks_.erase(blocks_.begin() + static_cast<std::ptrdiff_t>(i));
  }
  return true;
}

uint64_t RangeAllocator::bytesInUse() const {
  uint64_t n = 0;
  for (const Block& b : blocks_) n += b.used ? b.size : 0;
  return n;
}

void RangeAllocator::hashInto(Fnv1a& h) const {
  h.add(alignment_);
  h.add(static_cast<uint64_t>(blocks_.size()));
  for (const Block& b : blocks_) {
    h.add(b.offset);
    h.add(b.size);
    h.add(b.used);
  }
}

}  // namespace tickrt
