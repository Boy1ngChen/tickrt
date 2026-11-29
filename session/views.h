#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "sim/device.h"

// =============================================================================
// session/views.h: read the machine state that each GUI panel draws
// =============================================================================
//
//  ┌──────────────────────────────────────────────────────────────────┐
//  │ Host program: C++ examples or script/ driving runtime calls      │
//  └────────────────────────────────┬─────────────────────────────────┘
//  ┌────────────────────────────────▼─────────────────────────────────┐
//  │ runtime/ tracks allocations, streams and submitted tasks         │
//  └────┬──────────────────────────────────────────────────▲──────────┘
//       │ (1) write packet, (2) ring doorbell              │ (6) interrupt
//  ┌────▼──────────────────────────────────────────────────┴──────────┐
//  │ hw/ holds the rings in host memory and the device registers      │
//  └────┬──────────────────────────────────────────────────▲──────────┘
//       │ (3) fetch packet                                 │ (5) fence, IRQ
//  ┌────▼──────────────────────────────────────────────────┴──────────┐
//  │ sim/ command processor ─(4)─► compute (kernels/) or DMA engine   │
//  └──────────────────────────────────────────────────────────────────┘
//  ┌──────────────────────────────────────────────────────────────────┐
//  │ session/ views ◄── you are here                                  │
//  │   machine + script state ─► unit states, slots, tasks and blocks │
//  │   trace/ event log       ─► timeline lanes and bars              │
//  └────────────────────────────────┬─────────────────────────────────┘
//                                   ▼
//                 gui/ panels draw these values each frame
//
// What each layer does:
//   script/ issues the host program's calls. runtime/ assigns work to queues.
//   hw/ defines the packets and registers shared by the runtime and device.
//   sim/ advances the engines; kernels/ computes a launch's output.
//   trace/ records events as they happen. session/ reads live state and
//   history into values that gui/ can draw.
//
// This file: the read-only side of session/. Each builder returns ordinary
// values describing the supplied machine or log at its current cycle.
// Intuition: read a scoreboard. The ring says which commands await pickup,
// the engines say who is working, and the queue fences say who finished.
// Reading order: follow a packet in DatapathView, find its stream in StreamRow,
// inspect its buffers in MemoryBlockView, then its history in TimelineLane.
// =============================================================================

namespace tickrt {

class Machine;
class ScriptDriver;

enum class UnitState : uint8_t { Idle, Busy, Stalled };

struct RingView {
  uint32_t queue;
  uint64_t wptr, rptr;
  uint32_t capacity;
  std::vector<uint64_t> slot_task_ids;  // Physical slot order, zero for empty.
};

struct PacketMarker {
  uint64_t task_id;
  std::string name;
  enum class Stage : uint8_t { InRing, Decoding, Executing } stage;
  EngineKind engine;
  int lane;  // Queue for InRing, destination engine index for Executing.
  float progress;
};

struct DatapathView {
  UnitState host_api, encoder, cp, compute;
  std::vector<UnitState> dma;
  std::vector<RingView> rings;
  std::vector<PacketMarker> packets;
};

DatapathView buildDatapathView(const Machine& m, int device);

struct TaskChip {
  uint64_t task_id;
  std::string name;
  bool completed, executing;
};

struct StreamRow {
  int id;
  std::string name;
  uint32_t queue;
  std::vector<TaskChip> tasks;  // Up to eight most recent submissions, oldest first.
};

struct MemoryBlockView {
  uint64_t offset, size;
  bool used;
  std::string label;
};

std::vector<StreamRow> buildStreamRows(const Machine& m, const ScriptDriver* script);
std::vector<MemoryBlockView> buildMemoryMap(const Machine& m, int device);

struct TimelineBar {
  uint64_t begin, end;
  std::string name;
  uint64_t task_id;
  int stream_id;
  bool open;
  bool interrupted = false;
};

struct TimelineLane {
  std::string name;
  std::vector<TimelineBar> bars;
};

std::vector<TimelineLane> buildTimeline(const TraceLog& log, uint64_t now, uint32_t num_copy_engines = 1);

}  // namespace tickrt
