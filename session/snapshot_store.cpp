#include "session/snapshot_store.h"

#include <cassert>
#include <iterator>
#include <stdexcept>

#include "sim/timing.h"

namespace tickrt {
namespace {

Snapshot save(const Machine& m) {
  return {m.cycle(), m.saveCore(), m.driver() ? m.driver()->clone() : nullptr, m.trace().size()};
}

}  // namespace

SnapshotStore::SnapshotStore(uint64_t interval, size_t capacity)
    : interval_(interval), next_(interval), capacity_(capacity) {
  if (interval == 0) throw std::invalid_argument("snapshot interval must be positive");
}

void SnapshotStore::reset(const Machine& initial) {
  initial_ = save(initial);
  recent_.clear();
  resyncAfter(initial.cycle());
}

void SnapshotStore::resyncAfter(uint64_t cycle) {
  next_ = addSaturating(cycle, interval_ - cycle % interval_);
}

void SnapshotStore::capture(const Machine& m) {
  assert(m.cycle() == next_);
  recent_.insert_or_assign(m.cycle(), save(m));
  if (recent_.size() > capacity_) recent_.erase(recent_.begin());
  resyncAfter(m.cycle());
}

const Snapshot& SnapshotStore::latestAtOrBefore(uint64_t cycle) const {
  const auto later = recent_.upper_bound(cycle);
  return later == recent_.begin() ? initial_.value() : std::prev(later)->second;
}

void SnapshotStore::discardAfter(uint64_t cycle) {
  recent_.erase(recent_.upper_bound(cycle), recent_.end());
}

std::vector<uint64_t> SnapshotStore::cycles() const {
  std::vector<uint64_t> result;
  for (const auto& [cycle, snapshot] : recent_) result.push_back(cycle);
  return result;
}

void restoreSnapshot(Machine& m, const Snapshot& s) {
  m.restoreCore(s.core);
  m.setDriver(s.driver ? s.driver->clone() : nullptr);
  m.trace().truncate(s.trace_len);
}

}  // namespace tickrt
