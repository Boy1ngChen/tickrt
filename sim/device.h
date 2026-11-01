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
