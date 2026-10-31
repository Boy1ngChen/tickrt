#include "sim/device.h"

#include <algorithm>
#include <cstring>
#include <utility>

#include "sim/address.h"

namespace tickrt {

namespace {

const char* errorName(DeviceError e) {
  switch (e) {
    case DeviceError::None:
      return "None";
    case DeviceError::IllegalAddress:
      return "IllegalAddress";
    case DeviceError::IllegalOpcode:
      return "IllegalOpcode";
    case DeviceError::IllegalKernel:
      return "IllegalKernel";
  }
  return "Unknown";
}

// The name of a command in the command processor and engine traces. Copy, Fill and Launch use the
// job names the runtime also gives its tasks.
std::string commandName(const CommandPacket& p, const KernelRegistry& kernels) {
  const auto& a = p.args;
  switch (p.opcode) {
    case Opcode::Copy:
      return copyName(a[0], a[1], a[2]);
    case Opcode::Fill:
      return "memset " + std::to_string(a[1]) + "B";
    case Opcode::Launch:
      return a[0] < kernels.size() ? kernels.at(static_cast<uint32_t>(a[0])).name : "kernel " + std::to_string(a[0]);
    case Opcode::Signal:
      return "signal sem " + std::to_string(a[0]) + " = " + std::to_string(a[1]);
    case Opcode::Wait:
      if (a[0] == static_cast<uint64_t>(WaitKind::QueueFence)) {
        return "wait fence q" + std::to_string(a[1]) + " >= " + std::to_string(a[2]);
      }
      return "wait sem " + std::to_string(a[1]) + " >= " + std::to_string(a[2]);
    case Opcode::Nop:
      return "nop";
  }
  return "opcode " + std::to_string(static_cast<uint32_t>(p.opcode));
}

// A Launch packet's argument block: args[1] is a tagged host address, args[2] the word count.
bool argBlockValid(const PagedMemory& host, const CommandPacket& p) {
  const uint64_t addr = p.args[1], words = p.args[2];
  return isHostAddr(addr) && words <= host.size() / sizeof(uint64_t) &&
         host.inBounds(addrOffset(addr), words * sizeof(uint64_t));
}

// The kernels' view of this device's memory. Reads see the memory as it is at dispatch; writes are
// collected and applied when the job completes. Every range is checked before anything is
// allocated, so a huge count faults instead of exhausting host memory.
class DeviceKernelMemory final : public KernelMemory {
 public:
  DeviceKernelMemory(int device, const PagedMemory& mem, std::vector<PendingWrite>& writes)
      : device_(device), mem_(mem), writes_(writes) {}

  std::vector<float> readFloats(uint64_t addr, size_t count) override {
    const uint64_t off = check(addr, count);
    std::vector<float> v(count);
    mem_.read(off, std::span<uint8_t>(reinterpret_cast<uint8_t*>(v.data()), count * sizeof(float)));
    return v;
  }

  void writeFloats(uint64_t addr, std::span<const float> values) override {
    check(addr, values.size());
    std::vector<uint8_t> bytes(values.size() * sizeof(float));
    if (!bytes.empty()) std::memcpy(bytes.data(), values.data(), bytes.size());
    writes_.push_back({addr, std::move(bytes)});
  }

 private:
  uint64_t check(uint64_t addr, size_t count) const {
    if (addrDevice(addr) != device_ || count > mem_.size() / sizeof(float) ||
        !mem_.inBounds(addrOffset(addr), count * sizeof(float))) {
      throw DeviceFault{DeviceError::IllegalAddress};
    }
    return addrOffset(addr);
  }

  int device_;
  const PagedMemory& mem_;
  std::vector<PendingWrite>& writes_;
};

bool waitMet(const DeviceRegs& r, const CommandPacket& p) {
  const uint64_t kind = p.args[0], index = p.args[1], value = p.args[2];
  if (kind == static_cast<uint64_t>(WaitKind::Semaphore)) return index >= r.semaphore.size() || r.semaphore[index] >= value;
  if (kind == static_cast<uint64_t>(WaitKind::QueueFence)) return index >= r.fence.size() || r.fence[index] >= value;
  return true;  // malformed: executable, so it faults at decode instead of stalling the queue
}

void hashJob(Fnv1a& h, const std::optional<EngineJob>& job) {
  h.add(job.has_value());
  if (!job) return;
  h.add(job->task_id);
  h.add(job->queue);
  h.add(job->queue_seq);
  h.add(job->opcode);
  h.addString(job->name);
  h.add(job->start_cycle);
  h.add(job->finish_cycle);
  h.add(static_cast<uint64_t>(job->writes.size()));
  for (const auto& w : job->writes) {
    h.add(w.addr);
    h.add(static_cast<uint64_t>(w.bytes.size()));
    h.addBytes(w.bytes.data(), w.bytes.size());
  }
}

void hashConfig(Fnv1a& h, const DeviceConfig& c) {
  h.add(c.clock_ghz);
  h.add(c.num_sms);
  h.add(c.flops_per_cycle);
  h.add(c.mem_bytes_per_cycle);
  h.add(c.kernel_overhead_cycles);
  h.add(c.pcie_bytes_per_cycle);
  h.add(c.pcie_latency_cycles);
  h.add(c.host_launch_cycles);
  h.add(c.host_api_cycles);
  h.add(c.device_memory_bytes);
  h.add(c.num_hw_queues);
  h.add(c.num_copy_engines);
  h.add(c.cp_decode_cycles);
  h.add(c.num_semaphores);
}

}  // namespace

Device::Device(int id, const DeviceConfig& c)
    : id_(id),
      config_(c),
      regs_(c),
      memory_(c.device_memory_bytes),
      dma_(c.num_copy_engines),
      queues_(c.num_hw_queues) {}

void Device::tick(TickContext& ctx) {
  if (regs_.status == DeviceStatus::Halted) return;

  // 1. Command processor: finish the decode and dispatch.
  if (decoding_ && decoding_->finish_cycle <= ctx.cycle && !finishDecode(ctx)) return;

  // 2. Command processor: select the next command.
  selectNext(ctx);

  // 3. Compute engine completion, 4. DMA engine completions by index.
  if (compute_ && compute_->finish_cycle <= ctx.cycle) {
    EngineJob job = std::move(*compute_);
    compute_.reset();
    completeJob(ctx, job, TraceComp::Compute, 0);
  }
  for (size_t i = 0; i < dma_.size(); ++i) {
    if (dma_[i] && dma_[i]->finish_cycle <= ctx.cycle) {
      EngineJob job = std::move(*dma_[i]);
      dma_[i].reset();
      completeJob(ctx, job, TraceComp::Dma, static_cast<uint32_t>(i));
    }
  }
}

uint64_t Device::nextEventCycle(const TickContext& ctx) const {
  if (regs_.status == DeviceStatus::Halted) return kNever;
  uint64_t next = kNever;
  if (decoding_) next = std::min(next, decoding_->finish_cycle);
  if (compute_) next = std::min(next, compute_->finish_cycle);
  for (const auto& job : dma_) {
    if (job) next = std::min(next, job->finish_cycle);
  }
  if (!decoding_ && findSelectable(ctx)) next = std::min(next, ctx.cycle);
  return next;
}

std::optional<Device::Selection> Device::findSelectable(const TickContext& ctx) const {
  if (decoding_) return std::nullopt;
  const auto nq = static_cast<uint32_t>(queues_.size());
  for (uint32_t k = 0; k < nq; ++k) {
    const uint32_t q = (rr_next_ + k) % nq;
    if (regs_.doorbell[q] <= regs_.rptr[q] || queues_[q].in_flight) continue;
    const CommandPacket p = readPacket(ctx.host_mem, ctx.layout.ringOffset(id_, q, regs_.rptr[q]));
    switch (p.opcode) {
      case Opcode::Copy:
      case Opcode::Fill: {
        const auto free = std::find_if(dma_.begin(), dma_.end(), [](const auto& j) { return !j.has_value(); });
        if (free == dma_.end()) continue;
        return Selection{q, p, EngineKind::Dma, static_cast<int>(free - dma_.begin())};
      }
      case Opcode::Launch:
        if (compute_) continue;
        return Selection{q, p, EngineKind::Compute, -1};
      case Opcode::Wait:
        if (!waitMet(regs_, p)) continue;
        return Selection{q, p, EngineKind::None, -1};
      case Opcode::Signal:
      case Opcode::Nop:
        return Selection{q, p, EngineKind::None, -1};
    }
    // An unknown opcode is fetched and faults at decode instead of stalling the queue.
    return Selection{q, p, EngineKind::None, -1};
  }
  return std::nullopt;
}

void Device::selectNext(TickContext& ctx) {
  const auto s = findSelectable(ctx);
  if (!s) return;
  CpDecode d;
  d.queue = s->queue;
  d.packet = s->packet;
  d.finish_cycle = addSaturating(ctx.cycle, config_.cp_decode_cycles);
  d.target = s->target;
  d.engine_index = s->engine_index;
  if (d.packet.opcode == Opcode::Launch && argBlockValid(ctx.host_mem, d.packet)) {
    const uint64_t block = addrOffset(d.packet.args[1]);
    d.launch_args.resize(d.packet.args[2]);
    ctx.host_mem.read(block, std::span<uint8_t>(reinterpret_cast<uint8_t*>(d.launch_args.data()),
                                                d.launch_args.size() * sizeof(uint64_t)));
  }
  ++regs_.rptr[d.queue];
  queues_[d.queue].in_flight = true;
  record(ctx, TraceComp::CommandProcessor, d.queue, TraceKind::Begin, d.packet.task_id,
         commandName(d.packet, ctx.kernels));
  rr_next_ = (d.queue + 1) % static_cast<uint32_t>(queues_.size());
  decoding_ = std::move(d);
}

bool Device::finishDecode(TickContext& ctx) {
  CpDecode d = std::move(*decoding_);
  decoding_.reset();
  const CommandPacket& p = d.packet;
  const auto& a = p.args;
  const std::string name = commandName(p, ctx.kernels);
  record(ctx, TraceComp::CommandProcessor, d.queue, TraceKind::End, p.task_id, name);

  EngineJob job;
  job.task_id = p.task_id;
  job.queue = d.queue;
  job.queue_seq = p.queue_seq;
  job.opcode = p.opcode;
  job.name = name;
  job.start_cycle = ctx.cycle;

  switch (p.opcode) {
    case Opcode::Copy: {
      const uint64_t dst = a[0], src = a[1], bytes = a[2];
      if (!validRange(ctx, dst, bytes) || !validRange(ctx, src, bytes)) {
        fault(ctx, DeviceError::IllegalAddress, p.task_id);
        return false;
      }
      std::vector<uint8_t> data(bytes);
      readBytes(ctx, src, data);
      job.writes.push_back({dst, std::move(data)});
      job.finish_cycle = addSaturating(ctx.cycle, copyCycles(config_, dst, src, bytes));
      const auto lane = static_cast<uint32_t>(d.engine_index);
      dma_[lane] = std::move(job);
      record(ctx, TraceComp::Dma, lane, TraceKind::Begin, p.task_id, name);
      return true;
    }
    case Opcode::Fill: {
      const uint64_t dst = a[0], bytes = a[1];
      if (!validRange(ctx, dst, bytes)) {
        fault(ctx, DeviceError::IllegalAddress, p.task_id);
        return false;
      }
      job.writes.push_back({dst, std::vector<uint8_t>(bytes, static_cast<uint8_t>(a[2]))});
      job.finish_cycle = addSaturating(ctx.cycle, fillCycles(config_, bytes));
      const auto lane = static_cast<uint32_t>(d.engine_index);
      dma_[lane] = std::move(job);
      record(ctx, TraceComp::Dma, lane, TraceKind::Begin, p.task_id, name);
      return true;
    }
    case Opcode::Launch: {
      if (a[0] >= ctx.kernels.size()) {
        fault(ctx, DeviceError::IllegalKernel, p.task_id);
        return false;
      }
      if (!argBlockValid(ctx.host_mem, p)) {
        fault(ctx, DeviceError::IllegalAddress, p.task_id);
        return false;
      }
      if (a[3] == 0 || a[3] > UINT32_MAX) {
        fault(ctx, DeviceError::IllegalKernel, p.task_id);
        return false;
      }
      const KernelDesc& kernel = ctx.kernels.at(static_cast<uint32_t>(a[0]));
      const KernelArgs args{d.launch_args, static_cast<uint32_t>(a[3])};
      try {
        const uint64_t cycles = kernelCycles(config_, kernel.cost(args), args.grid_blocks);
        DeviceKernelMemory mem(id_, memory_, job.writes);
        kernel.run(mem, args);
        job.finish_cycle = addSaturating(ctx.cycle, cycles);
      } catch (const DeviceFault& f) {
        fault(ctx, f.error, p.task_id);
        return false;
      }
      compute_ = std::move(job);
      record(ctx, TraceComp::Compute, 0, TraceKind::Begin, p.task_id, name);
      return true;
    }
    case Opcode::Signal: {
      const uint64_t index = a[0], value = a[1];
      if (index >= regs_.semaphore.size()) {
        fault(ctx, DeviceError::IllegalAddress, p.task_id);
        return false;
      }
      regs_.semaphore[index] = value;
      regs_.sem_timestamp[index] = ctx.cycle;
      record(ctx, TraceComp::Regs, 0, TraceKind::Instant, p.task_id,
             "sem " + std::to_string(index) + " = " + std::to_string(value));
      completeCommand(ctx, d.queue, p.queue_seq, p.task_id);
      return true;
    }
    case Opcode::Wait: {
      const bool on_sem = a[0] == static_cast<uint64_t>(WaitKind::Semaphore);
      const bool on_fence = a[0] == static_cast<uint64_t>(WaitKind::QueueFence);
      if (!on_sem && !on_fence) {
        fault(ctx, DeviceError::IllegalOpcode, p.task_id);
        return false;
      }
      if (a[1] >= (on_sem ? regs_.semaphore.size() : regs_.fence.size())) {
        fault(ctx, DeviceError::IllegalAddress, p.task_id);
        return false;
      }
      completeCommand(ctx, d.queue, p.queue_seq, p.task_id);
      return true;
    }
    case Opcode::Nop:
      completeCommand(ctx, d.queue, p.queue_seq, p.task_id);
      return true;
  }
  fault(ctx, DeviceError::IllegalOpcode, p.task_id);
  return false;
}

void Device::completeJob(TickContext& ctx, EngineJob& job, TraceComp comp, uint32_t lane) {
  record(ctx, comp, lane, TraceKind::End, job.task_id, job.name);
  for (const auto& w : job.writes) writeBytes(ctx, w.addr, w.bytes);
  completeCommand(ctx, job.queue, job.queue_seq, job.task_id);
}

void Device::completeCommand(TickContext& ctx, uint32_t queue, uint32_t queue_seq, uint64_t task_id) {
  regs_.fence[queue] = queue_seq;
  record(ctx, TraceComp::Regs, queue, TraceKind::Instant, task_id, "fence " + std::to_string(queue_seq));
  queues_[queue].in_flight = false;
  regs_.irq = true;
}

void Device::fault(TickContext& ctx, DeviceError error, uint64_t task_id) {
  regs_.status = DeviceStatus::Halted;
  regs_.error = error;
  regs_.irq = true;
  record(ctx, TraceComp::Regs, 0, TraceKind::Instant, task_id, "fault", errorName(error));
}

void Device::record(TickContext& ctx, TraceComp comp, uint32_t lane, TraceKind kind, uint64_t task_id,
                    std::string name, std::string detail) const {
  ctx.trace.add({.cycle = ctx.cycle,
                 .device = id_,
                 .comp = comp,
                 .lane = lane,
                 .kind = kind,
                 .task_id = task_id,
                 .name = std::move(name),
                 .detail = std::move(detail)});
}

bool Device::validRange(const TickContext& ctx, uint64_t addr, uint64_t bytes) const {
  if (isHostAddr(addr)) return ctx.host_mem.inBounds(addrOffset(addr), bytes);
  if (addrDevice(addr) == id_) return memory_.inBounds(addrOffset(addr), bytes);
  return false;
}

void Device::readBytes(const TickContext& ctx, uint64_t addr, std::span<uint8_t> dst) const {
  if (isHostAddr(addr)) {
    ctx.host_mem.read(addrOffset(addr), dst);
  } else {
    memory_.read(addrOffset(addr), dst);
  }
}

void Device::writeBytes(TickContext& ctx, uint64_t addr, std::span<const uint8_t> src) {
  if (isHostAddr(addr)) {
    ctx.host_mem.write(addrOffset(addr), src);
  } else {
    memory_.write(addrOffset(addr), src);
  }
}

void Device::hashInto(Fnv1a& h) const {
  h.add(id_);
  hashConfig(h, config_);
  regs_.hashInto(h);
  memory_.hashInto(h);
  h.add(static_cast<uint64_t>(queues_.size()));
  for (const auto& q : queues_) h.add(q.in_flight);
  h.add(rr_next_);
  h.add(decoding_.has_value());
  if (decoding_) {
    const CpDecode& d = *decoding_;
    h.add(d.queue);
    h.add(d.packet.opcode);
    h.add(d.packet.queue_seq);
    h.add(d.packet.task_id);
    for (uint64_t w : d.packet.args) h.add(w);
    h.add(static_cast<uint64_t>(d.launch_args.size()));
    for (uint64_t w : d.launch_args) h.add(w);
    h.add(d.finish_cycle);
    h.add(d.target);
    h.add(d.engine_index);
  }
  hashJob(h, compute_);
  h.add(static_cast<uint64_t>(dma_.size()));
  for (const auto& job : dma_) hashJob(h, job);
}

}  // namespace tickrt
