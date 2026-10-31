#include "trace/trace.h"

#include <utility>

#include "util/hash.h"

namespace tickrt {

void TraceLog::add(TraceEvent e) { events_.push_back(std::move(e)); }

const std::vector<TraceEvent>& TraceLog::events() const { return events_; }

size_t TraceLog::size() const { return events_.size(); }

void TraceLog::truncate(size_t n) {
  if (n < events_.size()) events_.resize(n);
}

uint64_t TraceLog::hash() const {
  // TraceEvent has padding, so hash it field by field.
  Fnv1a h;
  h.add(static_cast<uint64_t>(events_.size()));
  for (const TraceEvent& e : events_) {
    h.add(e.cycle);
    h.add(e.device);
    h.add(static_cast<uint8_t>(e.comp));
    h.add(e.lane);
    h.add(static_cast<uint8_t>(e.kind));
    h.add(e.duration);
    h.add(e.task_id);
    h.add(e.stream_id);
    h.addString(e.name);
    h.addString(e.detail);
  }
  return h.value();
}

}  // namespace tickrt
