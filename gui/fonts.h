#pragma once

#include <imgui.h>

// =============================================================================
// gui/fonts.h: the two fonts every GUI window draws with
// =============================================================================
//
//  ┌──────────────────────────────────────────────────────────────────────┐
//  │ host program        examples/*.cpp, examples/*.tks                   │
//  └──────────────────────────────────┬───────────────────────────────────┘
//                                     │ simMalloc, simMemcpyAsync, simLaunchKernel ...
//  ┌──────────────────────────────────▼───────────────────────────────────┐
//  │ runtime/            CUDA-like C API + Runtime: streams, events,      │
//  │                     allocator, atomic submit                         │
//  └──────┬──────────────────────────────────────────────────────▲────────┘
//         │ (1) write a command packet into the stream's ring    │ (6) interrupt:
//         │ (2) write the doorbell register                      │     "fence moved"
//  ┌──────▼──────────────────────────────────────────────────────┴────────┐
//  │ hw/                 rings in host memory, registers                  │
//  └──────┬──────────────────────────────────────────────────────▲────────┘
//         │ (3) read the packet                                  │ (5) fence = seq,
//         │                                                      │     raise irq
//  ┌──────▼──────────────────────────────────────────────────────┴────────┐
//  │ sim/                Machine, Devices. (4) the command processor      │
//  │                     hands a Launch to the compute engine (kernels/), │
//  │                     a Copy/Fill to a DMA engine, and does            │
//  │                     Signal/Wait/Nop itself                           │
//  └──────────────────────────────────────────────────────────────────────┘
//   trace/ ◄── every box above records what it does in one shared event log.
//
//         simulator state      runtime state       trace events
//               │                    │                   │   read only (planned)
//  ┌────────────▼────────────────────▼───────────────────▼────────────────┐
//  │ gui/  ◄── you are here       tickrt_gui, a program of its own        │
//  │                                                                      │
//  │  ┌──────────────────────────────────┐   ┌──────────────────────────┐ │
//  │  │ main.cpp: the docking shell      │   │ fonts.h: loadFonts()     │ │
//  │  │ a GLFW window drawn with OpenGL. ├──►│ called once at startup   │ │
//  │  │ One loop, once per frame:        │   │ ui   SFNS or Helvetica   │ │
//  │  │   poll input (mouse, keys)       │   │ mono Menlo               │ │
//  │  │   build the windows              │   │ both + Hiragino Sans GB  │ │
//  │  │   render them                    │   │ merged in for CJK text   │ │
//  │  └─────────────────┬────────────────┘   └──────────────────────────┘ │
//  │                    │ builds every window, every frame                │
//  │  ┌─────────────────▼──────────────────────────────────────────────┐  │
//  │  │ windows: "About" (today). Panels (planned): toolbar, script,   │  │
//  │  │ datapath, streams, registers, device memory, timeline, log     │  │
//  │  └────────────────────────────────────────────────────────────────┘  │
//  └────────────┬─────────────────────────────────────────────────────────┘
//               │ the only writes: control commands (planned)
//               ▼ run, pause, step, step back (rewind), reset
//   They move the simulator clock. The GUI never edits device, runtime or trace data itself.
//
// What each layer does:
//   host program  Says what to compute: allocate, copy, launch, wait.
//   runtime/      The C API (sim_runtime.h) and its bookkeeping: streams, events,
//                 allocations. Copies, fills, launches and event records/waits
//                 become command packets, sent to the device only through hw/.
//   hw/           The contract between host and device: rings in host memory and
//                 memory-mapped registers. Pure data, no behavior.
//   sim/          The hardware itself, advanced one clock cycle at a time.
//   kernels/      The math a compute engine runs (relu, matmul ...).
//   trace/        A log of everything that happened, written by every layer.
//                 It never changes simulation state.
//   gui/          Shows all of it on screen. It only reads simulator, runtime and
//                 trace state; its only writes are control commands.
//
// This file: the font part of gui/. main.cpp calls loadFonts() once, after the
// ImGui context exists and before the first frame. Windows then pick a font with
// ImGui::PushFont(): ui for labels and buttons, mono for script text and numbers
// so that columns line up. Today only the "About" window uses them; the panels
// (planned) will too. The smoke test `ctest --test-dir build -R gui_smoke` opens
// the GUI for 30 frames, so it also runs loadFonts().
//
// Intuition: ImGui draws text by copying small letter pictures from one shared
// sheet (the font atlas). loadFonts() tells ImGui which font files to cut those
// pictures from. The UI and Menlo files have no Chinese letters, so a third file
// (Hiragino Sans GB) is merged in: its letters join the same font, and a script
// comment like "# 中文注释" shows as characters instead of empty boxes. Missing
// files are not fatal. If SFNS is missing, Helvetica is used. Only when no file of
// a role loads do you get a warning on stderr and ImGui's small built-in font. A
// missing CJK file only warns: the font still works, but Chinese shows as boxes.
//
// Reading order: Fonts (two handles, one per role) -> loadFonts(). Then, if you
// want the fallbacks, addFirstAvailable() and mergeCjk() in gui/fonts.cpp, and
// the call site in gui/main.cpp.
// =============================================================================

namespace tickrt::gui {

// The two fonts, one per role. ImGui owns them (they live in io.Fonts); these are only
// handles, valid until the ImGui context is destroyed. ui is also the default font.
struct Fonts {
  ImFont* ui = nullptr;
  ImFont* mono = nullptr;
};

// Loads the UI and monospace fonts from the macOS system font directory and merges a CJK font
// into both. Missing fonts are reported on stderr; a font that cannot be found falls back to
// ImGui's built-in default font.
Fonts loadFonts(ImGuiIO& io, float ui_size = 16.f, float mono_size = 15.f);

}  // namespace tickrt::gui
