#include "session/sim_session.h"

#include <algorithm>
#include <utility>
#include <variant>

#include "kernels/registry.h"
#include "sim/timing.h"

namespace tickrt {

SimSession::SimSession(MachineConfig cfg) : machine_(cfg) {
  snapshots_.reset(machine_);
}

std::optional<ScriptError> SimSession::loadScript(std::string source) {
  auto parsed = parseScript(source, KernelRegistry::builtin());
  if (auto* error = std::get_if<ScriptError>(&parsed)) return std::move(*error);
  program_ = std::make_shared<const Program>(std::move(std::get<Program>(parsed)));
  source_ = std::move(source);
  reset();
  return std::nullopt;
}

void SimSession::reset() {
  machine_ = Machine(machine_.config());
  if (program_) machine_.setDriver(std::make_unique<ScriptDriver>(program_));
  snapshots_.reset(machine_);
  mode_ = RunMode::Paused;
}

const ScriptDriver* SimSession::script() const {
  return static_cast<const ScriptDriver*>(machine_.driver());
}

void SimSession::advance(uint64_t limit) {
  uint64_t boundary = snapshots_.nextCaptureCycle();
  while (!fast_ && boundary != kNever && boundary <= limit) {
    machine_.runUntil(boundary);
    snapshots_.capture(machine_);
    boundary = snapshots_.nextCaptureCycle();
  }
  machine_.runUntil(limit);
}

void SimSession::stepCycle() {
  advance(addSaturating(machine_.cycle(), 1));
}

bool SimSession::advanceEvent() {
  const uint64_t next = std::max(machine_.cycle(), machine_.nextEventCycle());
  if (next == kNever) return false;
  advance(next + 1);
  return true;
}

void SimSession::stepEvent() { advanceEvent(); }

bool SimSession::scriptActive() const {
  if (!script()) return false;
  const auto status = script()->status();
  return status != HostStatus::Finished && status != HostStatus::Failed;
}

void SimSession::stepLine() {
  if (!script()) return;
  const size_t pc = script()->pc();
  while (scriptActive() && script()->pc() == pc) {
    if (!advanceEvent()) break;
  }
}

void SimSession::seek(uint64_t cycle) {
  if (cycle < machine_.cycle()) {
    snapshots_.discardAfter(cycle);
    const Snapshot& snapshot = snapshots_.latestAtOrBefore(cycle);
    restoreSnapshot(machine_, snapshot);
    snapshots_.resyncAfter(snapshot.cycle);
  }
  advance(cycle);
}

void SimSession::rewindCycle() {
  if (machine_.cycle() > 0) seek(machine_.cycle() - 1);
}

void SimSession::rewindEvent() {
  if (machine_.cycle() == 0) return;
  const auto& events = machine_.trace().events();
  for (auto it = events.rbegin(); it != events.rend(); ++it) {
    if (it->cycle < machine_.cycle() - 1) {
      seek(it->cycle + 1);
      return;
    }
  }
  seek(0);
}

void SimSession::setRunning(bool on) {
  mode_ = on ? RunMode::Running : RunMode::Paused;
}

void SimSession::frame(uint32_t events_per_frame) {
  if (mode_ == RunMode::Paused) return;
  for (uint32_t i = 0; i < events_per_frame && scriptActive(); ++i) {
    if (!advanceEvent()) {
      mode_ = RunMode::Paused;
      return;
    }
  }
  if (!scriptActive()) mode_ = RunMode::Paused;
}

void SimSession::frameCycles(uint64_t cycles) {
  if (mode_ == RunMode::Paused) return;
  if (!scriptActive()) {
    mode_ = RunMode::Paused;
    return;
  }
  const uint64_t target = addSaturating(machine_.cycle(), cycles);
  while (scriptActive() && machine_.cycle() < target) {
    const uint64_t next = std::max(machine_.cycle(), machine_.nextEventCycle());
    if (next == kNever) {
      mode_ = RunMode::Paused;
      return;
    }
    if (next >= target) {
      advance(target);
      return;
    }
    advance(next + 1);
  }
  if (!scriptActive()) mode_ = RunMode::Paused;
}

void SimSession::setFastMode(bool on) {
  if (fast_ && !on) snapshots_.resyncAfter(machine_.cycle());
  fast_ = on;
}

}  // namespace tickrt
