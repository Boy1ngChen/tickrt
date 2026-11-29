#pragma once

#include "gui/app.h"

// =============================================================================
// gui/panels/panels.h: the contents of the docked windows
// =============================================================================
//  ┌─ gui/ ───────────────────────────────────────────────────────────────┐
//  │ App → panel drawing functions  ◄── you are here                      │
//  │ Toolbar and Script issue commands. Datapath, Streams, Registers,     │
//  │ Device memory, Timeline and Log read state at the displayed cycle.   │
//  └────────────────────────────────┬─────────────────────────────────────┘
//                                   ▼ controls     ▲ state and views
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
// This file: entry points for drawing one frame inside each panel window.
// Intuition: like gauges on an instrument panel, each view takes a fresh
// reading. A rewind changes their common input, the session's machine.
// Reading order: toolbar and script (inputs), datapath and state (current
// readings), timeline and log (history).
// =============================================================================

namespace tickrt::gui {

void drawToolbar(App& app, SimSession& session);
void drawScriptPanel(App& app, SimSession& session);
void drawDeviceFault(const SimSession& session);
void drawDatapathPanel(const SimSession& session);
void drawStreamsPanel(const SimSession& session);
void drawRegistersPanel(const SimSession& session);
void drawMemoryPanel(const SimSession& session);
void drawTimelinePanel(const SimSession& session, TimelineState& view);
void drawLogPanel(const SimSession& session, std::optional<size_t> max_checks = std::nullopt);

}  // namespace tickrt::gui
