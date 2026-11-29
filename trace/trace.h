#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// =============================================================================
// trace/trace.h: the event log every layer writes to
// =============================================================================
//
//  ┌──────────────────────────────────────────────────────────────────────┐
//  │ host program        examples/*.cpp, examples/*.tks                   │
//  └──────────────────────────────────┬───────────────────────────────────┘
//                                     │ simMalloc, simMemcpyAsync, simLaunchKernel ...
//  ┌──────────────────────────────────▼───────────────────────────────────┐
//  │ runtime/   CUDA-like C API + Runtime: streams, events, allocator,    ├──(A)─────┐
//  │            atomic submit, interrupt service                          │          │
//  └──────┬──────────────────────────────────────────────────────▲────────┘          │
//         │ (1) write a command packet into the stream's ring    │ (6) the host      │
//         │ (2) write the doorbell register                      │ services the      │
//         │                                                      │ interrupt         │
//  ┌──────▼──────────────────────────────────────────────────────┴────────┐          │
//  │ hw/   rings in host memory, registers (pure data, records nothing)   │          │
//  └──────┬──────────────────────────────────────────────────────▲────────┘          │
//         │ (3) read the packet                                  │ (5) fence = seq,  │
//         │                                                      │     raise irq     │
//  ┌──────▼──────────────────────────────────────────────────────┴────────┐          │
//  │ sim/  Device: the command processor does Signal/Wait/Nop itself      ├──(B)─────┤
//  │    ├─(4) Launch ─────► compute engine (kernels/) ─┐                  │          │
//  │    └─(4) Copy, Fill ─► DMA engines ───────────────┴─► device memory  │          │
//  └──────────────────────────────────────────────────────────────────────┘          │
//                                              every event: TraceLog::add()          │
//  ┌─────────────────────────────────────────────────────────────────────────────────▼────────┐
//  │ trace/   trace.h ◄── you are here                                                        │
//  │                                                                                          │
//  │  who records what (comp = which part, lane = which queue or engine):                     │
//  │   (A) runtime/  HostApi           one public API call (Complete, lasts its cost)         │
//  │                 HostIrq           an interrupt was serviced                              │
//  │                 Ring              a packet was written into a ring                       │
//  │                 Mmio              the doorbell was written                               │
//  │                 Alloc             device or pinned memory allocated or freed             │
//  │   (B) sim/      CommandProcessor  a command is fetched and decoded   (Begin .. End)      │
//  │                 Compute, Dma      an engine is busy with a job       (Begin .. End)      │
//  │                 Regs              fence write, semaphore write, device fault             │
//  │                                                                                          │
//  │   TraceEvent = { cycle, device, comp, lane, kind, duration,                              │
//  │                  task_id, stream_id, name, detail }                                      │
//  │        │ add()                                                                           │
//  │   ┌────▼────────────────────────────────┐ hash()   ┌─────────────────────────────┐       │
//  │   │ TraceLog  ◄──                       ├─────────►│ one 64-bit number: the same │       │
//  │   │ one append-only list of events, in  │          │ run always gives the same   │       │
//  │   │ the order they were recorded; the   │          │ hash (determinism tests)    │       │
//  │   │ Machine owns it                     │          └─────────────────────────────┘       │
//  │   └──┬────────────────┬─────────────▲───┘                                                │
//  │      │ events()       │             │ truncate(n): rewinding cuts the log back           │
//  │      │                │             │ to the length it had then (planned)                │
//  │      │                ▼                                                                  │
//  │      │             toChromeTraceJson()                                                   │
//  │      │             chrome_export.h: one JSON text, open it in ui.perfetto.dev            │
//  └──────┬───────────────────────────────────────────────────────────────────────────────────┘
//         │ events(): the timeline panel (planned)
//  ┌──────▼───────────────────────────────────────────────────────────────┐
//  │ gui/  a docking shell today. Planned: show the log and the machine   │
//  │       state, read only; its only writes are control commands (run,   │
//  │       step, rewind, reset).                                          │
//  └──────────────────────────────────────────────────────────────────────┘
//   sim/machine.h: the Machine owns the one TraceLog; each layer reaches it through the
//   TickContext or HostContext it is handed.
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
//   trace/        An observer: it only records what the other layers report.
//   gui/          Shows the state and the log (planned). Its only writes are control
//                 commands: run, step, rewind, reset.
//
// This file: the data side of trace/. TraceEvent is one line of the log, TraceLog
// is the log itself. chrome_export.h turns a finished log into a file you can view.
//
// Intuition: a ship's logbook. Every crew member (layer) writes one line whenever
// something happens: when (cycle), where (device, comp, lane), what (kind, name,
// detail) and for which order (task_id, stream_id). Lines are only ever added at the
// end, never edited or reordered; rewinding time (planned) tears out the pages written
// after that moment. Reading the book later tells the whole story of the run, and a run
// replayed exactly writes exactly the same book, so its hash() matches.
//
// Reading order: TraceEvent -> TraceComp and TraceKind (what its fields mean) ->
// TraceLog.
// =============================================================================

namespace tickrt {

// The shape of an event in time. Begin and End come in pairs on the same comp and lane and mark
// a span (an engine busy with a job). Instant is a single moment (a doorbell, a fence write).
// Complete is a whole span in one event: it starts at cycle and lasts duration cycles (one API
// call).
enum class TraceKind : uint8_t { Begin, End, Instant, Complete };

// Component that recorded an event. The order is part of the Perfetto export (tid = comp * 16 + lane).
enum class TraceComp : uint8_t { HostApi, HostIrq, Mmio, Ring, Alloc, CommandProcessor, Compute, Dma, Regs };

// One line of the log. Example: {cycle 2000, device 0, Compute, lane 0, Begin, task 7, "relu"}
// says "at cycle 2000 the compute engine of gpu0 started task 7, a relu kernel".
struct TraceEvent {
  uint64_t cycle;
  int device;  // -1 for host
  TraceComp comp;
  uint32_t lane;  // DMA engine index or hardware queue index (device index for HostIrq), else 0
  TraceKind kind;
  uint64_t duration = 0;  // Complete only
  uint64_t task_id = 0;
  int stream_id = -1;
  // name says what happened ("relu", "doorbell", "fence 3"); detail is optional extra text,
  // such as the error name of a fault.
  std::string name, detail;
};

// Append-only event log shared by every layer. Rewinding truncates it to a recorded length.
// In a run the Machine owns the log (Machine::trace()). It is not part of the copyable machine
// core and stateHash() skips it, so the log has its own hash().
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
