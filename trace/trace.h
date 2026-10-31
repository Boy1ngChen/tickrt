#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace tickrt {

enum class TraceKind : uint8_t { Begin, End, Instant, Complete };

// Component that recorded an event. The order is part of the Perfetto export (tid = comp * 16 + lane).
enum class TraceComp : uint8_t { HostApi, HostIrq, Mmio, Ring, Alloc, CommandProcessor, Compute, Dma, Regs };

struct TraceEvent {
  uint64_t cycle;
  int device;  // -1 for host
  TraceComp comp;
  uint32_t lane;  // DMA engine index or hardware queue index (device index for HostIrq), else 0
  TraceKind kind;
  uint64_t duration = 0;  // Complete only
  uint64_t task_id = 0;
  int stream_id = -1;
  std::string name, detail;
};

// Append-only event log shared by every layer. Rewinding truncates it to a recorded length.
class TraceLog {
 public:
  void add(TraceEvent e);
  const std::vector<TraceEvent>& events() const;
  size_t size() const;
  void truncate(size_t n);  // keeps the first n events; no-op when n >= size()
  uint64_t hash() const;    // FNV-1a over every field of every event, in order

 private:
  std::vector<TraceEvent> events_;
};

}  // namespace tickrt
