#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "script/driver.h"
#include "session/snapshot_store.h"

// =============================================================================
// session/sim_session.h: control an interactive run of one script
// =============================================================================
//
//  ┌─ gui/  docked panels driven by App::frame ──────────────────────────┐
//  └────────┬────────────────────────────────────────────────────────────┘
//           ▼ load / step / seek                ▲ read machine and trace
//  ┌─ session/ ──────────────────────────────────────────────────────────┐
//  │ SimSession  ◄── you are here                                        │
//  │   source ──► Program ──► ScriptDriver on the Machine                │
//  │   SnapshotStore ◄── save at boundaries; restore before replay       │
//  └────────┬────────────────────────────────────────────────────────────┘
//           ▼ run the host program
//  ┌─ script/    interpret instructions and issue runtime calls          ┐
//  └────────┬────────────────────────────────────────────────────────────┘
//  ┌─ runtime/   maintain streams and order their work                   ┐
//  └────────┬───── (1) write packet, (2) ring doorbell ──────────────────┘
//  ┌─ hw/        host memory rings and device registers                  ┐
//  └────────┬───── (3) fetch packet ─────────────────────────────────────┘
//  ┌─ sim/       (4) dispatch to engines; kernels/ supplies the math     ┐
//  └────────────── (5) write fence, (6) raise interrupt for runtime ─────┘
//   trace/ records the events the GUI displays.
//
// This file: the session owns the running machine and its rewind history.
// It keeps the immutable Program so reset can start a fresh driver.
// Intuition: the playback controls on a recording. To go back to a cycle,
// return to a saved position, then run forward until the clock reaches it.
// Reading order: loadScript and reset -> step controls -> machine and script.
// =============================================================================

namespace tickrt {

enum class RunMode : uint8_t { Paused, Running };

class SimSession {
 public:
  explicit SimSession(MachineConfig cfg = {});
  std::optional<ScriptError> loadScript(std::string source);
  void reset();
  void stepCycle();
  void stepEvent();
  void stepLine();
  void seek(uint64_t cycle);
  void rewindCycle();
  void rewindEvent();
  void setRunning(bool on);
  RunMode mode() const { return mode_; }
  void frame(uint32_t events_per_frame);
  void frameCycles(uint64_t cycles);
  void setFastMode(bool on);
  bool fastMode() const { return fast_; }

  const Machine& machine() const { return machine_; }
  const ScriptDriver* script() const;
  const std::string& source() const { return source_; }
  std::vector<uint64_t> snapshotCycles() const { return snapshots_.cycles(); }

 private:
  void advance(uint64_t limit);
  bool advanceEvent();
  bool scriptActive() const;

  Machine machine_;
  SnapshotStore snapshots_;
  std::string source_;
  std::shared_ptr<const Program> program_;
  RunMode mode_ = RunMode::Paused;
  bool fast_ = false;
};

}  // namespace tickrt
