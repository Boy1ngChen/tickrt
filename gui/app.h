#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include "gui/fonts.h"
#include "session/sim_session.h"

// =============================================================================
// gui/app.h: the interactive script and its simulation controls
// =============================================================================
//  ┌─ gui/ ───────────────────────────────────────────────────────────────┐
//  │ GLFW events → main loop → App::frame  ◄── you are here               │
//  │                              ├── toolbar, script editor → controls   │
//  │                              └── simulation views → docked panels    │
//  └────────────────────────────────┬─────────────────────────────────────┘
//                                   ▼ load / run / pause / step / rewind
//  ┌─ session/ ───────────────────────────────────────────────────────────┐
//  │ SimSession advances or restores the machine and its script driver.   │
//  └────────────────────────────────┬─────────────────────────────────────┘
//                                   ▼ host program
//  ┌─ script/  executes .tks instructions through runtime operations ─────┐
//  └────────────────────────────────┬─────────────────────────────────────┘
//  ┌─ runtime/ manages streams, events and allocations ───────────────────┐
//  └────┬── (1) write packet, (2) ring doorbell ────────────────────▲─────┘
//  ┌────▼─ hw/  host-memory queue rings and GPU registers ───────────┴─────┐
//  └────┬── (3) fetch packet ───────────────────────────────────────▲─────┘
//  ┌────▼─ sim/  (4) dispatch to engines, kernels/ does the math ────┴─────┐
//  └─────── (5) update fence, (6) raise interrupt for the runtime ────────┘
//   trace/ records events from these layers for inspection and replay.
//
// This file: App holds the editable text and owns one session. Each frame it
// advances simulation time before the panels read the resulting state.
// Intuition: the desk of a simulator operator. The draft on the desk can
// change while the session still holds the last program that parsed.
// Reading order: loadFile → loadEditor → frame → checksPassed.
// =============================================================================

namespace tickrt::gui {

struct TimelineState {
  double start = 0.0;
  double span = 12000.0;
  bool follow = true;
};

class App {
 public:
  App(Fonts fonts, std::string examples_dir);
  bool loadFile(const std::string& path);
  bool loadEditor();
  void stepLine();
  int highlightedLine() const;
  size_t visibleChecks() const;
  void frame();
  bool checksPassed() const;

  Fonts fonts;
  SimSession session;
  int speed = 3;
  double cycle_budget = 0.0;
  TimelineState timeline;
  bool editing = true;
  std::optional<size_t> step_check_cursor;
  std::string editor;
  std::string filename;
  std::optional<ScriptError> load_error;
  std::vector<std::filesystem::path> examples;
};

}  // namespace tickrt::gui
