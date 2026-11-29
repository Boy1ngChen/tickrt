#pragma once

#include <string>

#include "trace/trace.h"

// =============================================================================
// trace/chrome_export.h: turn the trace log into a file Perfetto can show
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
//  │ trace/   chrome_export.h ◄── you are here                                                │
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
//  │   │ TraceLog                            ├─────────►│ one 64-bit number: the same │       │
//  │   │ one append-only list of events, in  │          │ run always gives the same   │       │
//  │   │ the order they were recorded; the   │          │ hash (determinism tests)    │       │
//  │   │ Machine owns it                     │          └─────────────────────────────┘       │
//  │   └──┬────────────────┬─────────────▲───┘                                                │
//  │      │ events()       │             │ truncate(n): rewinding cuts the log back           │
//  │      │                │             │ to the length it had then (planned)                │
//  │      │                ▼                                                                  │
//  │      │             toChromeTraceJson()  ◄──                                              │
//  │      │             chrome_export.h: one JSON text, open it in ui.perfetto.dev            │
//  └──────┬───────────────────────────────────────────────────────────────────────────────────┘
//         │ events(): the timeline panel (planned)
//  ┌──────▼───────────────────────────────────────────────────────────────┐
//  │ gui/  a docking shell today. Planned: show the log and the machine   │
//  │       state, read only; its only writes are control commands (run,   │
//  │       step, rewind, reset).                                          │
//  └──────────────────────────────────────────────────────────────────────┘
//   sim/machine.h: the Machine owns the one TraceLog.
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
// This file: the export side of trace/. It reads a TraceLog (trace.h) and writes it
// as Chrome Trace Event JSON, the format ui.perfetto.dev and chrome://tracing open.
//
// Intuition: a translator. The log speaks in cycles, devices and components; the
// viewer speaks in microseconds, processes and threads. So each device becomes a
// process (host, gpu0, gpu1 ...), each comp and lane becomes a thread row (api, irq,
// mmio.q0, ring.q0, alloc, cp.q0, compute, dma0, regs ...), and each event becomes
// one bar or tick on that row:
//
//   TraceLog event                      JSON event
//   device -1 (host), 0, 1 ...     ──►  pid 0, 1, 2 ...  pid = device + 1
//   comp, lane                     ──►  tid              tid = int(comp) * 16 + lane
//   cycle, duration                ──►  ts, dur          microseconds = cycle / (clock_ghz * 1000)
//   Begin, End, Instant, Complete  ──►  ph B, E, i, X    X also carries dur
//   task_id, stream_id, detail     ──►  args             task_id, stream, detail
//   name                           ──►  name
//
// Reading order: toChromeTraceJson, the only function here.
// =============================================================================

namespace tickrt {

// Serializes the log as Chrome Trace Event JSON, viewable in ui.perfetto.dev.
// pid = device + 1 (host is 0), tid = int(comp) * 16 + lane, ts and dur in microseconds.
// Throws std::invalid_argument when clock_ghz is not a positive finite number.
//
// The output starts with metadata events that name every process and thread row seen in the
// log, then has one JSON event per log event, in log order. Strings are escaped, and invalid
// UTF-8 bytes become U+FFFD, so the text always parses as JSON. The same log and clock_ghz
// always give the same text.
std::string toChromeTraceJson(const TraceLog& log, double clock_ghz);

}  // namespace tickrt
