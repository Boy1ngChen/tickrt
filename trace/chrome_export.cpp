#include "trace/chrome_export.h"

#include <charconv>
#include <cmath>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace tickrt {
namespace {

constexpr uint32_t kLanesPerComp = 16;

int pidOf(int device) { return device + 1; }

int tidOf(TraceComp comp, uint32_t lane) {
  return static_cast<int>(static_cast<uint32_t>(comp) * kLanesPerComp + lane);
}

std::string processName(int device) { return device < 0 ? "host" : "gpu" + std::to_string(device); }

// Thread names: lane 0 uses the plain names (api, irq, mmio.q0, ring.q0, alloc, cp.q0, compute,
// dma0, regs). Queue and engine lanes always carry their index (mmio.q<n>, ring.q<n>, cp.q<n>,
// dma<n>); for lane n > 0, Regs (lane = queue) is regs.q<n>, HostIrq (lane = device) is irq.gpu<n>,
// and any other component is <base>.<n>.
std::string threadName(TraceComp comp, uint32_t lane) {
  const std::string n = std::to_string(lane);
  switch (comp) {
    case TraceComp::Mmio: return "mmio.q" + n;
    case TraceComp::Ring: return "ring.q" + n;
    case TraceComp::CommandProcessor: return "cp.q" + n;
    case TraceComp::Dma: return "dma" + n;
    case TraceComp::Regs: return lane == 0 ? "regs" : "regs.q" + n;
    case TraceComp::HostIrq: return lane == 0 ? "irq" : "irq.gpu" + n;
    case TraceComp::HostApi: return lane == 0 ? "api" : "api." + n;
    case TraceComp::Alloc: return lane == 0 ? "alloc" : "alloc." + n;
    case TraceComp::Compute: return lane == 0 ? "compute" : "compute." + n;
  }
  return "comp" + std::to_string(static_cast<int>(comp)) + "." + n;
}

char phaseOf(TraceKind kind) {
  switch (kind) {
    case TraceKind::Begin: return 'B';
    case TraceKind::End: return 'E';
    case TraceKind::Instant: return 'i';
    case TraceKind::Complete: return 'X';
  }
  return 'i';
}

// Length of the valid UTF-8 sequence starting at s[i], or 0 if it is invalid
// (bad lead byte, truncated, overlong, surrogate, or above U+10FFFF).
size_t utf8SequenceLength(std::string_view s, size_t i) {
  const auto byte = [&](size_t k) { return static_cast<unsigned char>(s[k]); };
  const unsigned char c = byte(i);
  size_t len;
  uint32_t cp;
  if (c < 0x80) return 1;
  if ((c & 0xE0) == 0xC0) {
    len = 2;
    cp = c & 0x1F;
  } else if ((c & 0xF0) == 0xE0) {
    len = 3;
    cp = c & 0x0F;
  } else if ((c & 0xF8) == 0xF0) {
    len = 4;
    cp = c & 0x07;
  } else {
    return 0;
  }
  if (i + len > s.size()) return 0;
  for (size_t k = 1; k < len; ++k) {
    if ((byte(i + k) & 0xC0) != 0x80) return 0;
    cp = (cp << 6) | (byte(i + k) & 0x3F);
  }
  static constexpr uint32_t kMinForLength[] = {0, 0, 0x80, 0x800, 0x10000};
  if (cp < kMinForLength[len] || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) return 0;
  return len;
}

// Appends s as a JSON string literal. Invalid UTF-8 bytes become U+FFFD so the output always parses.
void appendString(std::string& out, std::string_view s) {
  static constexpr char kHex[] = "0123456789abcdef";
  out += '"';
  for (size_t i = 0; i < s.size();) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c >= 0x80) {
      const size_t len = utf8SequenceLength(s, i);
      if (len == 0) {
        out += "\\ufffd";
        ++i;
      } else {
        out.append(s.substr(i, len));
        i += len;
      }
      continue;
    }
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          out += "\\u00";
          out += kHex[c >> 4];
          out += kHex[c & 0xF];
        } else {
          out += static_cast<char>(c);
        }
    }
    ++i;
  }
  out += '"';
}

// Shortest representation that round-trips, so 2000 cycles at 1 GHz export as exactly 2.
void appendDouble(std::string& out, double v) {
  char buf[64];
  auto [end, ec] = std::to_chars(buf, buf + sizeof buf, v);
  out.append(buf, end);
}

template <class Int>
void appendInt(std::string& out, Int v) {
  char buf[32];
  auto [end, ec] = std::to_chars(buf, buf + sizeof buf, v);
  out.append(buf, end);
}

void appendMetadata(std::string& out, std::string_view name, int pid, int tid, std::string_view value) {
  out += "{\"name\":";
  appendString(out, name);
  out += ",\"ph\":\"M\",\"pid\":";
  appendInt(out, pid);
  out += ",\"tid\":";
  appendInt(out, tid);
  out += ",\"args\":{\"name\":";
  appendString(out, value);
  out += "}}";
}

}  // namespace

std::string toChromeTraceJson(const TraceLog& log, double clock_ghz) {
  if (!(clock_ghz > 0) || !std::isfinite(clock_ghz)) {
    throw std::invalid_argument("toChromeTraceJson: clock_ghz must be a positive finite number");
  }
  const double cycles_per_us = clock_ghz * 1000;

  // Ordered maps keep the metadata order deterministic.
  std::map<int, int> processes;                        // pid -> device
  std::map<std::pair<int, int>, std::string> threads;  // (pid, tid) -> name
  for (const TraceEvent& e : log.events()) {
    processes.emplace(pidOf(e.device), e.device);
    threads.emplace(std::pair{pidOf(e.device), tidOf(e.comp, e.lane)}, threadName(e.comp, e.lane));
  }

  std::string out = "{\"traceEvents\":[";
  bool first = true;
  const auto separator = [&] {
    if (!first) out += ",\n";
    first = false;
  };
  for (const auto& [pid, device] : processes) {
    separator();
    appendMetadata(out, "process_name", pid, 0, processName(device));
  }
  for (const auto& [key, name] : threads) {
    separator();
    appendMetadata(out, "thread_name", key.first, key.second, name);
  }
  for (const TraceEvent& e : log.events()) {
    separator();
    const char ph = phaseOf(e.kind);
    out += "{\"name\":";
    appendString(out, e.name);
    out += ",\"ph\":\"";
    out += ph;
    out += "\",\"ts\":";
    appendDouble(out, static_cast<double>(e.cycle) / cycles_per_us);
    if (e.kind == TraceKind::Complete) {
      out += ",\"dur\":";
      appendDouble(out, static_cast<double>(e.duration) / cycles_per_us);
    }
    if (e.kind == TraceKind::Instant) out += ",\"s\":\"t\"";  // thread-scoped instant
    out += ",\"pid\":";
    appendInt(out, pidOf(e.device));
    out += ",\"tid\":";
    appendInt(out, tidOf(e.comp, e.lane));
    out += ",\"args\":{\"task_id\":";
    appendInt(out, e.task_id);
    out += ",\"stream\":";
    appendInt(out, e.stream_id);
    out += ",\"detail\":";
    appendString(out, e.detail);
    out += "}}";
  }
  out += "]}\n";
  return out;
}

}  // namespace tickrt
