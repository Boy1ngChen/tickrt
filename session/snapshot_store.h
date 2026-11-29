#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <vector>

#include "sim/machine.h"

// =============================================================================
// session/snapshot_store.h: keep the starting point and recent checkpoints
// =============================================================================
//
//  ┌─ gui/ (panels planned) ───────────────────────────────────────────────┐
//  └─────────┬────────────────────────────────────────────────────────────┘
//            ▼ step / rewind
//  ┌─ session/ ───────────────────────────────────────────────────────────┐
//  │ SimSession ──► SnapshotStore  ◄── you are here                      │
//  │                initial | recent cycles, oldest to newest            │
//  │ capture ◄── core, driver clone, trace length ──► restoreSnapshot    │
//  └─────────┬───────────────────────────────────────────────────────────┘
//            ▼ control the Machine running the host program
//  ┌─ script/    execute the parsed host instructions                    ┐
//  └─────────┬───────────────────────────────────────────────────────────┘
//  ┌─ runtime/   translate calls into ordered work                       ┐
//  └─────────┬──── (1) ring packet, (2) doorbell ────────────────────────┘
//  ┌─ hw/        host memory rings and device registers                  ┐
//  └─────────┬──── (3) fetch packet ─────────────────────────────────────┘
//  ┌─ sim/       (4) dispatch to engines; kernels/ supplies the math     ┐
//  └────────────── (5) write fence, (6) raise interrupt for runtime ─────┘
//   trace/ records events from all layers; the GUI reads the log.
//
// This file: a Snapshot holds the state at the start of one cycle. The store
// keeps the initial one for the entire run and evicts older periodic captures.
// Intuition: bookmarks in a logbook. A bookmark saves the machine and the
// reader's place in the script. Returning to it tears off the later log entries.
// Reading order: Snapshot -> reset and capture -> latestAtOrBefore -> restoreSnapshot.
// =============================================================================

namespace tickrt {

struct Snapshot {
  uint64_t cycle;
  MachineCore core;
  std::unique_ptr<HostDriver> driver;
  size_t trace_len;
};

class SnapshotStore {
 public:
  explicit SnapshotStore(uint64_t interval = 256, size_t capacity = 64);
  void reset(const Machine& initial);
  uint64_t nextCaptureCycle() const { return next_; }
  void resyncAfter(uint64_t cycle);
  void capture(const Machine& m);
  const Snapshot& latestAtOrBefore(uint64_t cycle) const;
  void discardAfter(uint64_t cycle);
  size_t count() const { return recent_.size(); }
  std::vector<uint64_t> cycles() const;

 private:
  uint64_t interval_, next_;
  size_t capacity_;
  std::optional<Snapshot> initial_;
  std::map<uint64_t, Snapshot> recent_;
};

void restoreSnapshot(Machine& m, const Snapshot& s);

}  // namespace tickrt
