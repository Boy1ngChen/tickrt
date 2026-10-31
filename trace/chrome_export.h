#pragma once

#include <string>

#include "trace/trace.h"

namespace tickrt {

// Serializes the log as Chrome Trace Event JSON, viewable in ui.perfetto.dev.
// pid = device + 1 (host is 0), tid = int(comp) * 16 + lane, ts and dur in microseconds.
// Throws std::invalid_argument when clock_ghz is not a positive finite number.
std::string toChromeTraceJson(const TraceLog& log, double clock_ghz);

}  // namespace tickrt
