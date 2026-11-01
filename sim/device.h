#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "hw/layout.h"
#include "hw/packet.h"
#include "hw/regs.h"
#include "kernels/registry.h"
#include "sim/config.h"
#include "sim/device_error.h"
#include "sim/paged_memory.h"
#include "sim/timing.h"
#include "trace/trace.h"
#include "util/hash.h"

// =============================================================================
// sim/device.h: one simulated GPU
// =============================================================================
//
//  ┌──────────────────────────────────────────────────────────────────────┐
//  │ host program        examples/*.cpp, script/*.tks                     │
//  └──────────────────────────────────┬───────────────────────────────────┘
//                                     │ simMalloc, simMemcpyAsync, simLaunchKernel ...
//  ┌──────────────────────────────────▼───────────────────────────────────┐
//  │ runtime/            CUDA-like C API (sim_runtime.h) + Runtime:       │
//  │                     streams, events, allocator, atomic submit        │
//  └──────┬──────────────────────────────────────────────────────▲────────┘
//         │ (1) write a command packet into the stream's ring    │ (6) interrupt:
//         │ (2) write the doorbell register                      │     "fence moved"
//  ┌──────▼──────────────────────────────────────────────────────┴────────┐
//  │ hw/   host memory:  [ring q0][ring q1] ... [arg blocks][pinned heap] │
//  │       registers:    doorbell  rptr  fence  semaphore  status  irq    │
//  └──────┬──────────────────────────────────────────────────────▲────────┘
//         │ (3) read the packet                                  │ (5) fence = seq,
//         │                                                      │     raise irq
//  ┌──────▼──────────────────────────────────────────────────────┴────────┐
//  │ sim/  Device  ◄── you are here   (one per GPU, owned by the Machine) │
//  │                                                                      │
//  │  ┌───────────────────┐ (4) Launch  ┌────────────────┐                │
//  │  │ command processor ├────────────►│ compute engine ├──┐ (kernels/)  │
//  │  │ picks a queue,    │             └────────────────┘  │             │
//  │  │ decodes, hands    │ (4) Copy,   ┌────────────────┐  ├──► device   │
//  │  │ off (or does      ├────────────►│ DMA engines    ├──┘    memory   │
//  │  │ Signal/Wait/Nop)  │     Fill    └────────────────┘                │
//  │  └───────────────────┘      (DMA also reads and writes host memory)  │
//  │                                                                      │
//  │  device memory: copy-on-write pages (sim/paged_memory.h)             │
//  │  how long each job runs: the timing model (sim/timing.h)             │
//  └──────────────────────────────────────────────────────────────────────┘
//   trace/ ◄── every box records what it does.
//   gui/   ── shows state and trace; its only writes are run, step and rewind (panels planned).
//
// What each layer does:
//   host program  Says what to compute: allocate, copy, launch, wait. examples/*.cpp
//                 call the C API directly; script/ parses .tks scripts (running them
//                 is planned).
//   runtime/      The CUDA-like C API and the Runtime behind it. Turns each call that
//                 needs the device into command packets (a batch lands in the ring
//                 all at once or not at all) and keeps the bookkeeping (streams,
//                 events, allocations). It reaches the device only through hw/.
//   hw/           The contract between host and device: rings in host memory and
//                 memory-mapped registers. Pure data, no simulation behavior.
//   sim/          The hardware itself, advanced one clock cycle at a time.
//   kernels/      The math a compute engine runs (relu, matmul ...).
//   trace/        A log every layer appends to. Nothing reads it to decide what to do.
//   gui/          Draws the state and the trace; it never changes them directly.
//
// This file: one Device = a command processor, one compute engine, a few DMA engines and its
// own memory. The numbers (1)-(6) follow one command from the host program down and back up
// again.
//
// Intuition: a small factory. Orders (packets) wait in mailboxes (rings), one mailbox per
// hardware queue. The foreman (command processor) looks through the mailboxes in turn, reads
// the next order (decoding takes a few cycles) and hands it to a free machine; Signal, Wait and
// Nop orders the foreman handles directly. The machines (engines) work for a fixed number of
// cycles. A machine reads its inputs when a job starts and delivers its output only when the
// job finishes; then the order is stamped done (fence) and a bell rings (irq). One mailbox's
// orders run strictly one after another; different mailboxes can run at the same time.
//
// Reading order: Device (bottom of the file) -> tick() -> CpDecode (the order the foreman is
// reading) -> EngineJob (the order a machine is working on) -> TickContext (what a tick may
// touch outside the device).
// =============================================================================

namespace tickrt {

// Everything outside the device that one device tick may touch.
struct TickContext {
  uint64_t cycle;
  PagedMemory& host_mem;
  const HostLayout& layout;
  TraceLog& trace;
  const KernelRegistry& kernels;
};

// A write an engine applies when its job completes. addr is a tagged host or device address.
struct PendingWrite {
  uint64_t addr;
  std::vector<uint8_t> bytes;
};

// The job an engine is executing. Inputs were read at dispatch; writes are applied at completion.
struct EngineJob {
  uint64_t task_id = 0;
  uint32_t queue = 0;
  uint32_t queue_seq = 0;
  Opcode opcode = Opcode::Nop;
  std::string name;
  uint64_t start_cycle = 0, finish_cycle = 0;
  std::vector<PendingWrite> writes;
};

enum class EngineKind : uint8_t { None, Compute, Dma };

// The command the command processor is fetching and decoding.
struct CpDecode {
  uint32_t queue = 0;
  CommandPacket packet{};
  std::vector<uint64_t> launch_args;  // Launch only: the argument block, read at selection
  uint64_t finish_cycle = 0;
  EngineKind target = EngineKind::None;
  int engine_index = -1;  // DMA engine reserved at selection, -1 otherwise
};

// A hardware queue runs one command at a time: the command processor picks the next packet of a
// queue only after the previous one has completed. Different queues run side by side.
struct QueueState {
  bool in_flight = false;  // a command of this queue is being decoded or executed
};

// One simulated GPU: a command processor polling its hardware queues, one compute engine and
// num_copy_engines DMA engines. Each tick runs, in this order (spec section 4.1):
//   1. the command processor finishes a decode and dispatches it (or completes Signal/Wait/Nop),
//   2. the command processor selects the next command round-robin,
//   3. the compute engine completes its job, 4. each DMA engine by index completes its job.
// A faulting command halts the device: status = Halted, the error is set, irq is raised and the
// device does nothing from then on.
//
// Launch packets carry the argument block as a tagged host address (makeHostAddr(offset)).
class Device {
 public:
  Device(int id, const DeviceConfig& c);

  void tick(TickContext& ctx);
  // The earliest cycle >= ctx.cycle at which tick does something, or kNever when idle.
  uint64_t nextEventCycle(const TickContext& ctx) const;

  int id() const { return id_; }
  const DeviceConfig& config() const { return config_; }
  DeviceRegs& regs() { return regs_; }
  const DeviceRegs& regs() const { return regs_; }
  PagedMemory& memory() { return memory_; }
  const PagedMemory& memory() const { return memory_; }
  const std::optional<EngineJob>& computeJob() const { return compute_; }
  const std::vector<std::optional<EngineJob>>& dmaJobs() const { return dma_; }
  const std::optional<CpDecode>& decoding() const { return decoding_; }
  const std::vector<QueueState>& queues() const { return queues_; }

  void hashInto(Fnv1a& h) const;

 private:
  struct Selection {
    uint32_t queue;
    CommandPacket packet;
    EngineKind target;
    int engine_index;
  };

  std::optional<Selection> findSelectable(const TickContext& ctx) const;
  bool finishDecode(TickContext& ctx);  // false when the device faulted
  void selectNext(TickContext& ctx);
  void completeJob(TickContext& ctx, EngineJob& job, TraceComp comp, uint32_t lane);
  void completeCommand(TickContext& ctx, uint32_t queue, uint32_t queue_seq, uint64_t task_id);
  void fault(TickContext& ctx, DeviceError error, uint64_t task_id);
  void record(TickContext& ctx, TraceComp comp, uint32_t lane, TraceKind kind, uint64_t task_id, std::string name,
              std::string detail = {}) const;

  bool validRange(const TickContext& ctx, uint64_t addr, uint64_t bytes) const;
  void readBytes(const TickContext& ctx, uint64_t addr, std::span<uint8_t> dst) const;
  void writeBytes(TickContext& ctx, uint64_t addr, std::span<const uint8_t> src);

  int id_;
  DeviceConfig config_;
  DeviceRegs regs_;
  PagedMemory memory_;
  std::optional<EngineJob> compute_;
  std::vector<std::optional<EngineJob>> dma_;
  std::optional<CpDecode> decoding_;
  std::vector<QueueState> queues_;
  uint32_t rr_next_ = 0;  // queue the next round-robin poll starts at
};

}  // namespace tickrt
