#include "runtime/runtime.h"

#include <cstdio>
#include <iterator>
#include <string>
#include <utility>

#include "hw/regs.h"
#include "kernels/registry.h"
#include "sim/address.h"
#include "sim/device_error.h"
#include "sim/timing.h"
#include "trace/trace.h"

namespace tickrt {

namespace {

simError_t toSimError(DeviceError e) {
  switch (e) {
    case DeviceError::None:
      return simSuccess;
    case DeviceError::IllegalAddress:
      return simErrorIllegalAddress;
    case DeviceError::IllegalOpcode:
    case DeviceError::IllegalKernel:
      return simErrorLaunchFailure;
  }
  return simErrorLaunchFailure;
}

std::string hexAddr(uint64_t a) {
  char buf[32];
  std::snprintf(buf, sizeof buf, "0x%016llx", static_cast<unsigned long long>(a));
  return buf;
}

// The label an allocation shows in trace names: its label, or its address when it has none.
std::string displayName(const AllocRec& a) { return a.label.empty() ? hexAddr(a.addr) : a.label; }

void hashAlloc(Fnv1a& h, const AllocRec& a) {
  h.add(a.addr);
  h.add(a.bytes);
  h.addString(a.label);
}

void hashU64s(Fnv1a& h, const std::vector<uint64_t>& v) {
  h.add(static_cast<uint64_t>(v.size()));
  for (uint64_t x : v) h.add(x);
}

}  // namespace

Runtime::Runtime(const MachineConfig& c, const HostLayout& L)
    : sticky_(static_cast<size_t>(c.num_devices > 0 ? c.num_devices : 0), simSuccess),
      host_heap_(L.heap_begin, L.heap_end) {
  const int n = c.num_devices > 0 ? c.num_devices : 0;
  devices_.resize(static_cast<size_t>(n));
  for (int d = 0; d < n; ++d) {
    DeviceState& ds = devices_[static_cast<size_t>(d)];
    ds.memory = RangeAllocator(0, c.device.device_memory_bytes);
    ds.wptr.assign(c.device.num_hw_queues, 0);
    ds.queue_submitted.assign(c.device.num_hw_queues, 0);
    ds.legacy_waited.assign(c.device.num_hw_queues, 0);
    ds.slots.resize(c.device.num_semaphores);
    streams_.push_back({.id = d, .device = d, .queue = 0, .legacy_default = true, .alive = true});
  }
}

void Runtime::serviceInterrupts(HostContext& ctx) {
  for (size_t d = 0; d < ctx.devices.size(); ++d) {
    DeviceRegs& regs = ctx.devices[d].regs();
    if (!regs.irq) continue;
    regs.irq = false;
    ctx.trace.add({.cycle = ctx.cycle,
                   .device = -1,
                   .comp = TraceComp::HostIrq,
                   .lane = static_cast<uint32_t>(d),
                   .kind = TraceKind::Instant,
                   .name = "irq gpu" + std::to_string(d)});
    if (regs.status == DeviceStatus::Halted && d < sticky_.size() && sticky_[d] == simSuccess) {
      sticky_[d] = toSimError(regs.error);
    }
  }
}

simError_t Runtime::stickyError(int device) const {
  if (device < 0 || static_cast<size_t>(device) >= sticky_.size()) return simErrorInvalidDevice;
  return sticky_[static_cast<size_t>(device)];
}

void Runtime::traceApi(HostContext& ctx, std::string_view name, uint64_t cost) const {
  ctx.trace.add({.cycle = ctx.cycle,
                 .device = -1,
                 .comp = TraceComp::HostApi,
                 .lane = 0,
                 .kind = TraceKind::Complete,
                 .duration = cost,
                 .name = std::string(name)});
}

simError_t Runtime::setDevice(int d) {
  if (!validDevice(d)) return simErrorInvalidDevice;
  current_device_ = d;
  return simSuccess;
}

// ---------------------------------------------------------------------------------------------
// Helpers

bool Runtime::validStream(int s) const {
  return s >= 0 && static_cast<size_t>(s) < streams_.size() && streams_[static_cast<size_t>(s)].alive;
}

int Runtime::streamDevice(int s) const {
  return validStream(s) ? streams_[static_cast<size_t>(s)].device : current_device_;
}

HostOp Runtime::fail(const HostContext& ctx, simError_t e) const {
  return {.error = e, .cost_cycles = ctx.config.device.host_api_cycles};
}

bool Runtime::deviceRangeValid(const HostContext& ctx, int device, uint64_t addr, uint64_t bytes) const {
  if (!validDevice(device) || addrDevice(addr) != device || static_cast<size_t>(device) >= ctx.devices.size()) {
    return false;
  }
  return ctx.devices[static_cast<size_t>(device)].memory().inBounds(addrOffset(addr), bytes);
}

bool Runtime::isPinnedRange(uint64_t addr, uint64_t bytes) const {
  if (bytes == 0 || !isHostAddr(addr)) return false;
  auto it = host_allocs_.upper_bound(addr);
  if (it == host_allocs_.begin()) return false;
  --it;
  const AllocRec& a = it->second;
  const uint64_t off = addr - a.addr;
  return off < a.bytes && bytes <= a.bytes - off;
}

void Runtime::addPendingFences(const HostContext& ctx, int device, WaitCondition& w) const {
  const DeviceRegs& regs = ctx.devices[static_cast<size_t>(device)].regs();
  const DeviceState& ds = devices_[static_cast<size_t>(device)];
  for (uint32_t q = 0; q < ds.wptr.size(); ++q) {
    if (regs.fence[q] < ds.wptr[q]) w.fences.push_back({device, q, ds.wptr[q]});
  }
}

void Runtime::traceAlloc(HostContext& ctx, int device, std::string name) const {
  ctx.trace.add({.cycle = ctx.cycle,
                 .device = device,
                 .comp = TraceComp::Alloc,
                 .lane = 0,
                 .kind = TraceKind::Instant,
                 .name = std::move(name)});
}

// ---------------------------------------------------------------------------------------------
// Errors and completion

simError_t Runtime::deviceError(const HostContext& ctx, int device) const {
  if (!validDevice(device) || static_cast<size_t>(device) >= ctx.devices.size()) return simErrorInvalidDevice;
  if (const simError_t e = sticky_[static_cast<size_t>(device)]; e != simSuccess) return e;
  const DeviceRegs& regs = ctx.devices[static_cast<size_t>(device)].regs();
  if (regs.status == DeviceStatus::Halted) {
    const simError_t e = toSimError(regs.error);
    return e == simSuccess ? simErrorLaunchFailure : e;
  }
  return simSuccess;
}

simError_t Runtime::errorAfterWait(const HostContext& ctx, const WaitCondition& w) const {
  auto check = [&](int device) {
    return validDevice(device) && static_cast<size_t>(device) < ctx.devices.size() ? deviceError(ctx, device)
                                                                                     : simSuccess;
  };
  for (const auto& f : w.fences) {
    if (const simError_t e = check(f.device); e != simSuccess) return e;
  }
  for (const auto& s : w.sems) {
    if (const simError_t e = check(s.device); e != simSuccess) return e;
  }
  for (const auto& r : w.ring_space) {
    if (const simError_t e = check(r.device); e != simSuccess) return e;
  }
  return simSuccess;
}

bool Runtime::taskCompleted(const HostContext& ctx, const TaskRec& t) const {
  if (t.device < 0 || static_cast<size_t>(t.device) >= ctx.devices.size()) return false;
  const DeviceRegs& regs = ctx.devices[static_cast<size_t>(t.device)].regs();
  return t.queue < regs.fence.size() && regs.fence[t.queue] >= t.queue_seq;
}

uint64_t Runtime::wptr(int device, uint32_t queue) const {
  if (!validDevice(device)) return 0;
  const DeviceState& ds = devices_[static_cast<size_t>(device)];
  return queue < ds.wptr.size() ? ds.wptr[queue] : 0;
}

uint64_t Runtime::queueSubmitted(int device, uint32_t queue) const {
  if (!validDevice(device)) return 0;
  const DeviceState& ds = devices_[static_cast<size_t>(device)];
  return queue < ds.queue_submitted.size() ? ds.queue_submitted[queue] : 0;
}

uint64_t Runtime::legacyWaited(int device, uint32_t queue) const {
  if (!validDevice(device)) return 0;
  const DeviceState& ds = devices_[static_cast<size_t>(device)];
  return queue < ds.legacy_waited.size() ? ds.legacy_waited[queue] : 0;
}

uint64_t Runtime::legacyBarrier(int device) const {
  return validDevice(device) ? devices_[static_cast<size_t>(device)].legacy_barrier : 0;
}

const std::vector<SemSlot>& Runtime::semSlots(int device) const {
  static const std::vector<SemSlot> kNone;
  return validDevice(device) ? devices_[static_cast<size_t>(device)].slots : kNone;
}

// ---------------------------------------------------------------------------------------------
// Memory

HostOp Runtime::malloc(HostContext& ctx, uint64_t bytes, uint64_t* out, std::string_view label) {
  const int d = current_device_;
  if (const simError_t e = deviceError(ctx, d); e != simSuccess) return fail(ctx, e);
  if (out == nullptr || bytes == 0) return fail(ctx, simErrorInvalidValue);
  DeviceState& ds = devices_[static_cast<size_t>(d)];
  const auto off = ds.memory.allocate(bytes);
  if (!off) return fail(ctx, simErrorMemoryAllocation);
  const uint64_t addr = makeDeviceAddr(d, *off);
  const AllocRec rec{addr, bytes, std::string(label)};
  traceAlloc(ctx, d, "alloc " + displayName(rec) + " " + std::to_string(bytes) + "B");
  ds.allocs.emplace(addr, rec);
  *out = addr;
  return {.error = simSuccess, .cost_cycles = ctx.config.device.host_api_cycles};
}

HostOp Runtime::free(HostContext& ctx, uint64_t addr) {
  const int d = addrDevice(addr);
  if (const simError_t e = deviceError(ctx, validDevice(d) ? d : current_device_); e != simSuccess) return fail(ctx, e);
  if (!validDevice(d)) return fail(ctx, simErrorInvalidValue);
  DeviceState& ds = devices_[static_cast<size_t>(d)];
  const auto it = ds.allocs.find(addr);
  if (it == ds.allocs.end()) return fail(ctx, simErrorInvalidValue);
  WaitCondition w;
  addPendingFences(ctx, d, w);
  if (!w.empty()) return {.error = simErrorNotReady, .cost_cycles = 0, .wait = std::move(w), .retry = true};
  traceAlloc(ctx, d, "free " + displayName(it->second));
  ds.memory.release(addrOffset(addr));
  ds.allocs.erase(it);
  return {.error = simSuccess, .cost_cycles = ctx.config.device.host_api_cycles};
}

HostOp Runtime::mallocHost(HostContext& ctx, uint64_t bytes, uint64_t* out, std::string_view label) {
  if (const simError_t e = deviceError(ctx, current_device_); e != simSuccess) return fail(ctx, e);
  if (out == nullptr || bytes == 0) return fail(ctx, simErrorInvalidValue);
  const auto off = host_heap_.allocate(bytes);
  if (!off) return fail(ctx, simErrorMemoryAllocation);
  const uint64_t addr = makeHostAddr(*off);
  const AllocRec rec{addr, bytes, std::string(label)};
  traceAlloc(ctx, -1, "alloc " + displayName(rec) + " " + std::to_string(bytes) + "B");
  host_allocs_.emplace(addr, rec);
  *out = addr;
  return {.error = simSuccess, .cost_cycles = ctx.config.device.host_api_cycles};
}

HostOp Runtime::freeHost(HostContext& ctx, uint64_t addr) {
  // freeHost synchronizes every device, so a fault on any of them is its error (a Halted device
  // never completes its work, and retrying would never end).
  for (int d = 0; d < deviceCount(); ++d) {
    if (const simError_t e = deviceError(ctx, d); e != simSuccess) return fail(ctx, e);
  }
  const auto it = host_allocs_.find(addr);
  if (!isHostAddr(addr) || it == host_allocs_.end()) return fail(ctx, simErrorInvalidValue);
  // Any device may still be copying from or to pinned memory.
  WaitCondition w;
  for (int d = 0; d < deviceCount(); ++d) addPendingFences(ctx, d, w);
  if (!w.empty()) return {.error = simErrorNotReady, .cost_cycles = 0, .wait = std::move(w), .retry = true};
  traceAlloc(ctx, -1, "free " + displayName(it->second));
  host_heap_.release(addrOffset(addr));
  host_allocs_.erase(it);
  return {.error = simSuccess, .cost_cycles = ctx.config.device.host_api_cycles};
}

std::vector<AllocRec> Runtime::allocations(int device) const {
  const std::map<uint64_t, AllocRec>* allocs = nullptr;
  if (device == -1) {
    allocs = &host_allocs_;
  } else if (validDevice(device)) {
    allocs = &devices_[static_cast<size_t>(device)].allocs;
  } else {
    return {};
  }
  std::vector<AllocRec> out;
  out.reserve(allocs->size());
  for (const auto& [addr, rec] : *allocs) out.push_back(rec);
  return out;
}

std::vector<RangeAllocator::Block> Runtime::memoryBlocks(int device) const {
  if (device == -1) return host_heap_.blocks();
  if (!validDevice(device)) return {};
  return devices_[static_cast<size_t>(device)].memory.blocks();
}

// ---------------------------------------------------------------------------------------------
// Streams

HostOp Runtime::streamCreate(HostContext& ctx, int* out) {
  const int d = current_device_;
  if (const simError_t e = deviceError(ctx, d); e != simSuccess) return fail(ctx, e);
  if (out == nullptr) return fail(ctx, simErrorInvalidValue);
  DeviceState& ds = devices_[static_cast<size_t>(d)];
  const auto nq = static_cast<uint32_t>(ds.wptr.size());
  // Created streams round-robin over the queues starting at queue 1; queue 0 is the default
  // stream's, so every nq-th created stream shares it.
  const uint32_t queue = (1 + ds.streams_created) % nq;
  ++ds.streams_created;
  const int id = static_cast<int>(streams_.size());
  streams_.push_back({.id = id, .device = d, .queue = queue, .legacy_default = false, .alive = true});
  *out = id;
  return {.error = simSuccess, .cost_cycles = ctx.config.device.host_api_cycles};
}

HostOp Runtime::streamDestroy(HostContext& ctx, int stream) {
  if (const simError_t e = deviceError(ctx, streamDevice(stream)); e != simSuccess) return fail(ctx, e);
  if (!validStream(stream) || streams_[static_cast<size_t>(stream)].legacy_default) {
    return fail(ctx, simErrorInvalidResourceHandle);
  }
  // Work already submitted still runs; the handle just becomes invalid.
  streams_[static_cast<size_t>(stream)].alive = false;
  return {.error = simSuccess, .cost_cycles = ctx.config.device.host_api_cycles};
}

// ---------------------------------------------------------------------------------------------
// Asynchronous work

HostOp Runtime::memcpyAsync(HostContext& ctx, uint64_t dst, uint64_t src, uint64_t bytes, int stream) {
  const int d = streamDevice(stream);
  if (const simError_t e = deviceError(ctx, d); e != simSuccess) return fail(ctx, e);
  if (!validStream(stream)) return fail(ctx, simErrorInvalidResourceHandle);
  const bool dst_host = isHostAddr(dst), src_host = isHostAddr(src);
  const bool dst_dev = isDeviceAddr(dst), src_dev = isDeviceAddr(src);
  if (bytes == 0 || !(dst_host || dst_dev) || !(src_host || src_dev) || (dst_host && src_host)) {
    return fail(ctx, simErrorInvalidValue);
  }
  if ((dst_dev && !deviceRangeValid(ctx, d, dst, bytes)) || (src_dev && !deviceRangeValid(ctx, d, src, bytes)) ||
      (dst_host && !isPinnedRange(dst, bytes)) || (src_host && !isPinnedRange(src, bytes))) {
    return fail(ctx, simErrorInvalidValue);
  }
  Submitted s = submit(ctx, stream, {{Opcode::Copy, {dst, src, bytes, 0, 0, 0}, copyName(dst, src, bytes), {}}});
  if (!s.ok) return s.retry;
  return {.error = simSuccess, .cost_cycles = ctx.config.device.host_launch_cycles};
}

HostOp Runtime::memsetAsync(HostContext& ctx, uint64_t dst, uint8_t value, uint64_t bytes, int stream) {
  const int d = streamDevice(stream);
  if (const simError_t e = deviceError(ctx, d); e != simSuccess) return fail(ctx, e);
  if (!validStream(stream)) return fail(ctx, simErrorInvalidResourceHandle);
  if (bytes == 0 || !deviceRangeValid(ctx, d, dst, bytes)) return fail(ctx, simErrorInvalidValue);
  Submitted s =
      submit(ctx, stream, {{Opcode::Fill, {dst, bytes, value, 0, 0, 0}, "memset " + std::to_string(bytes) + "B", {}}});
  if (!s.ok) return s.retry;
  return {.error = simSuccess, .cost_cycles = ctx.config.device.host_launch_cycles};
}

HostOp Runtime::launch(HostContext& ctx, uint32_t kernel, uint32_t grid_blocks, std::span<const uint64_t> args,
                       int stream) {
  const int d = streamDevice(stream);
  if (const simError_t e = deviceError(ctx, d); e != simSuccess) return fail(ctx, e);
  if (!validStream(stream)) return fail(ctx, simErrorInvalidResourceHandle);
  if (kernel >= ctx.kernels.size() || grid_blocks == 0) return fail(ctx, simErrorInvalidValue);
  const KernelDesc& desc = ctx.kernels.at(kernel);
  if (args.size() != desc.arg_names.size() || args.size() > ctx.config.max_kernel_args) {
    return fail(ctx, simErrorInvalidValue);
  }
  Command c{Opcode::Launch, {kernel, 0, args.size(), grid_blocks, 0, 0}, desc.name, {args.begin(), args.end()}};
  Submitted s = submit(ctx, stream, {std::move(c)});
  if (!s.ok) return s.retry;
  return {.error = simSuccess, .cost_cycles = ctx.config.device.host_launch_cycles};
}

// ---------------------------------------------------------------------------------------------
// Events

bool Runtime::validEvent(int e) const {
  return e >= 1 && static_cast<size_t>(e) <= events_.size() && eventAt(e).alive;
}

int Runtime::eventDevice(int e) const { return validEvent(e) ? eventAt(e).device : current_device_; }

bool Runtime::refCompleted(const HostContext& ctx, const SemRef& r) const {
  const DeviceRegs& regs = ctx.devices[static_cast<size_t>(r.device)].regs();
  return regs.fence[r.queue] >= r.queue_seq;
}

std::optional<uint32_t> Runtime::findFreeSlot(const HostContext& ctx, int device) const {
  const auto& slots = devices_[static_cast<size_t>(device)].slots;
  for (uint32_t i = 0; i < slots.size(); ++i) {
    if (slots[i].owner_event != 0) continue;
    bool pending = false;
    for (const SemRef& r : slots[i].refs) pending = pending || !refCompleted(ctx, r);
    if (!pending) return i;
  }
  return std::nullopt;
}

void Runtime::pruneSlot(const HostContext& ctx, int device, uint32_t sem) {
  auto& refs = devices_[static_cast<size_t>(device)].slots[sem].refs;
  std::erase_if(refs, [&](const SemRef& r) { return refCompleted(ctx, r); });
}

HostOp Runtime::eventCreate(HostContext& ctx, int* out) {
  const int d = current_device_;
  if (const simError_t e = deviceError(ctx, d); e != simSuccess) return fail(ctx, e);
  if (out == nullptr) return fail(ctx, simErrorInvalidValue);
  const auto sem = findFreeSlot(ctx, d);
  if (!sem) return fail(ctx, simErrorMemoryAllocation);
  const int id = static_cast<int>(events_.size()) + 1;
  pruneSlot(ctx, d, *sem);
  devices_[static_cast<size_t>(d)].slots[*sem].owner_event = id;
  events_.push_back({.id = id, .device = d, .sem = *sem});
  *out = id;
  return {.error = simSuccess, .cost_cycles = ctx.config.device.host_api_cycles};
}

HostOp Runtime::eventDestroy(HostContext& ctx, int event) {
  if (const simError_t e = deviceError(ctx, eventDevice(event)); e != simSuccess) return fail(ctx, e);
  if (!validEvent(event)) return fail(ctx, simErrorInvalidResourceHandle);
  EventRec& ev = eventAt(event);
  ev.alive = false;
  // The slot returns to the pool once its pending Signals and Waits have completed.
  SemSlot& slot = devices_[static_cast<size_t>(ev.device)].slots[ev.sem];
  if (slot.owner_event == event) slot.owner_event = 0;
  return {.error = simSuccess, .cost_cycles = ctx.config.device.host_api_cycles};
}

HostOp Runtime::eventRecord(HostContext& ctx, int event, int stream) {
  if (const simError_t e = deviceError(ctx, streamDevice(stream)); e != simSuccess) return fail(ctx, e);
  if (!validStream(stream) || !validEvent(event)) return fail(ctx, simErrorInvalidResourceHandle);
  EventRec& ev = eventAt(event);
  const StreamRec& s = streams_[static_cast<size_t>(stream)];
  if (ev.device != s.device) return fail(ctx, simErrorInvalidResourceHandle);
  const int d = s.device;
  const uint32_t queue = s.queue;

  // Signal assigns the semaphore, so all pending Signals of a slot must stay on one queue: a
  // record on another queue while the latest one is pending moves the event to a fresh slot.
  uint32_t sem = ev.sem;
  const bool pending = ev.recorded && !refCompleted(ctx, {d, ev.record_queue, ev.record_seq});
  const bool move = pending && ev.record_queue != queue;
  if (move) {
    const auto fresh = findFreeSlot(ctx, d);
    if (!fresh) return fail(ctx, simErrorMemoryAllocation);
    sem = *fresh;
  }
  const uint64_t value = devices_[static_cast<size_t>(d)].slots[sem].issued + 1;
  Submitted r = submit(ctx, stream,
                       {{Opcode::Signal, {sem, value, 0, 0, 0, 0}, "record event " + std::to_string(event), {}}});
  if (!r.ok) return r.retry;

  auto& slots = devices_[static_cast<size_t>(d)].slots;
  if (move) {
    slots[ev.sem].owner_event = 0;
    pruneSlot(ctx, d, sem);
    slots[sem].owner_event = event;
    ev.sem = sem;
  }
  slots[sem].issued = value;
  slots[sem].refs.push_back({d, queue, r.last_seq});
  ev.value = value;
  ev.recorded = true;
  ev.record_queue = queue;
  ev.record_seq = r.last_seq;
  return {.error = simSuccess, .cost_cycles = ctx.config.device.host_api_cycles};
}

HostOp Runtime::streamWaitEvent(HostContext& ctx, int stream, int event) {
  if (const simError_t e = deviceError(ctx, streamDevice(stream)); e != simSuccess) return fail(ctx, e);
  if (!validStream(stream) || !validEvent(event)) return fail(ctx, simErrorInvalidResourceHandle);
  const EventRec& ev = eventAt(event);
  const StreamRec& s = streams_[static_cast<size_t>(stream)];
  if (ev.device != s.device) return fail(ctx, simErrorInvalidResourceHandle);
  const HostOp ok{.error = simSuccess, .cost_cycles = ctx.config.device.host_api_cycles};
  if (!ev.recorded) return ok;  // CUDA: waiting on a never-recorded event does nothing
  const int d = s.device;
  const uint32_t queue = s.queue, sem = ev.sem;
  Submitted r = submit(ctx, stream,
                       {{Opcode::Wait,
                         {static_cast<uint64_t>(WaitKind::Semaphore), sem, ev.value, 0, 0, 0},
                         "wait event " + std::to_string(event),
                         {}}});
  if (!r.ok) return r.retry;
  devices_[static_cast<size_t>(d)].slots[sem].refs.push_back({d, queue, r.last_seq});
  return ok;
}

HostOp Runtime::eventSynchronize(HostContext& ctx, int event) {
  if (const simError_t e = deviceError(ctx, eventDevice(event)); e != simSuccess) return fail(ctx, e);
  if (!validEvent(event)) return fail(ctx, simErrorInvalidResourceHandle);
  const EventRec& ev = eventAt(event);
  HostOp op{.error = simSuccess, .cost_cycles = ctx.config.device.host_api_cycles};
  if (ev.recorded) op.wait.sems.push_back({ev.device, ev.sem, ev.value});
  return op;
}

simError_t Runtime::eventQuery(const HostContext& ctx, int event) const {
  if (const simError_t e = deviceError(ctx, eventDevice(event)); e != simSuccess) return e;
  if (!validEvent(event)) return simErrorInvalidResourceHandle;
  const EventRec& ev = eventAt(event);
  if (!ev.recorded) return simSuccess;
  return ctx.devices[static_cast<size_t>(ev.device)].regs().semaphore[ev.sem] >= ev.value ? simSuccess
                                                                                         : simErrorNotReady;
}

simError_t Runtime::eventElapsedMs(const HostContext& ctx, int start, int end, float* ms) const {
  if (const simError_t e = deviceError(ctx, eventDevice(start)); e != simSuccess) return e;
  if (ms == nullptr) return simErrorInvalidValue;
  if (!validEvent(start) || !validEvent(end)) return simErrorInvalidResourceHandle;
  const EventRec& a = eventAt(start);
  const EventRec& b = eventAt(end);
  if (!a.recorded || !b.recorded || a.device != b.device) return simErrorInvalidResourceHandle;
  const DeviceRegs& regs = ctx.devices[static_cast<size_t>(a.device)].regs();
  if (regs.semaphore[a.sem] < a.value || regs.semaphore[b.sem] < b.value) return simErrorNotReady;
  const double cycles = static_cast<double>(regs.sem_timestamp[b.sem]) - static_cast<double>(regs.sem_timestamp[a.sem]);
  *ms = static_cast<float>(cycles / (ctx.config.device.clock_ghz * 1e6));
  return simSuccess;
}

// ---------------------------------------------------------------------------------------------
// Synchronization

HostOp Runtime::streamSynchronize(HostContext& ctx, int stream) {
  if (const simError_t e = deviceError(ctx, streamDevice(stream)); e != simSuccess) return fail(ctx, e);
  if (!validStream(stream)) return fail(ctx, simErrorInvalidResourceHandle);
  const StreamRec& s = streams_[static_cast<size_t>(stream)];
  HostOp op{.error = simSuccess, .cost_cycles = ctx.config.device.host_api_cycles};
  if (s.last_seq > 0) op.wait.fences.push_back({s.device, s.queue, s.last_seq});
  return op;
}

HostOp Runtime::deviceSynchronize(HostContext& ctx) {
  const int d = current_device_;
  if (const simError_t e = deviceError(ctx, d); e != simSuccess) return fail(ctx, e);
  HostOp op{.error = simSuccess, .cost_cycles = ctx.config.device.host_api_cycles};
  const DeviceState& ds = devices_[static_cast<size_t>(d)];
  for (uint32_t q = 0; q < ds.wptr.size(); ++q) {
    if (ds.wptr[q] > 0) op.wait.fences.push_back({d, q, ds.wptr[q]});
  }
  return op;
}

simError_t Runtime::streamQuery(const HostContext& ctx, int stream) const {
  if (const simError_t e = deviceError(ctx, streamDevice(stream)); e != simSuccess) return e;
  if (!validStream(stream)) return simErrorInvalidResourceHandle;
  const StreamRec& s = streams_[static_cast<size_t>(stream)];
  return ctx.devices[static_cast<size_t>(s.device)].regs().fence[s.queue] >= s.last_seq ? simSuccess
                                                                                          : simErrorNotReady;
}

// ---------------------------------------------------------------------------------------------
// Submission

Runtime::Submitted Runtime::submit(HostContext& ctx, int stream, std::vector<Command> batch) {
  StreamRec& s = streams_[static_cast<size_t>(stream)];
  const int dev = s.device;
  const uint32_t q = s.queue;
  DeviceState& ds = devices_[static_cast<size_t>(dev)];
  DeviceRegs& regs = ctx.devices[static_cast<size_t>(dev)].regs();
  const auto nq = static_cast<uint32_t>(ds.wptr.size());

  // Legacy default stream semantics. The default stream waits for the work created streams
  // submitted to the other queues; a created stream on another queue than 0 waits for the default
  // stream's last command. Waits that are already met are left out.
  std::vector<Command> waits;
  auto fenceWait = [](uint32_t queue, uint64_t seq) {
    return Command{Opcode::Wait, {static_cast<uint64_t>(WaitKind::QueueFence), queue, seq, 0, 0, 0}, "implicit wait", {}};
  };
  if (s.legacy_default) {
    for (uint32_t other = 0; other < nq; ++other) {
      if (other == q) continue;
      const uint64_t submitted = ds.queue_submitted[other];
      if (submitted > ds.legacy_waited[other] && regs.fence[other] < submitted) {
        waits.push_back(fenceWait(other, submitted));
      }
    }
  } else if (q != 0 && ds.legacy_barrier > s.synced_barrier && regs.fence[0] < ds.legacy_barrier) {
    waits.push_back(fenceWait(0, ds.legacy_barrier));
  }
  batch.insert(batch.begin(), std::make_move_iterator(waits.begin()), std::make_move_iterator(waits.end()));

  // Atomic: either the whole batch fits into the ring or nothing changes.
  const uint64_t used = ds.wptr[q] - regs.rptr[q];
  if (used + batch.size() > ctx.config.ring_capacity) {
    HostOp retry{.error = simErrorNotReady, .cost_cycles = 0, .retry = true};
    retry.wait.ring_space.push_back({dev, q, static_cast<uint32_t>(batch.size())});
    return {.ok = false, .retry = std::move(retry)};
  }

  uint32_t seq = 0;
  for (Command& c : batch) {
    seq = static_cast<uint32_t>(ds.wptr[q] + 1);
    CommandPacket p{c.opcode, seq, next_task_id_++, c.args};
    if (c.opcode == Opcode::Launch) {
      const uint64_t block = ctx.layout.argBlockOffset(dev, q, seq);
      ctx.host_mem.write(block, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(c.launch_args.data()),
                                                         c.launch_args.size() * sizeof(uint64_t)));
      p.args[1] = makeHostAddr(block);
    }
    writePacket(ctx.host_mem, ctx.layout.ringOffset(dev, q, ds.wptr[q]), p);
    ++ds.wptr[q];
    ctx.trace.add({.cycle = ctx.cycle,
                   .device = dev,
                   .comp = TraceComp::Ring,
                   .lane = q,
                   .kind = TraceKind::Instant,
                   .task_id = p.task_id,
                   .stream_id = stream,
                   .name = c.name});
    tasks_.push_back({.id = p.task_id,
                      .stream = stream,
                      .device = dev,
                      .queue = q,
                      .queue_seq = seq,
                      .opcode = c.opcode,
                      .name = std::move(c.name),
                      .submit_cycle = ctx.cycle});
  }
  regs.doorbell[q] = ds.wptr[q];
  ctx.trace.add({.cycle = ctx.cycle,
                 .device = dev,
                 .comp = TraceComp::Mmio,
                 .lane = q,
                 .kind = TraceKind::Instant,
                 .stream_id = stream,
                 .name = "doorbell"});

  // Commit the stream state only now that the batch is in the ring.
  s.last_seq = seq;
  if (s.legacy_default) {
    for (uint32_t other = 0; other < nq; ++other) {
      if (other != q) ds.legacy_waited[other] = ds.queue_submitted[other];
    }
    ds.legacy_barrier = seq;
  } else {
    ds.queue_submitted[q] = seq;
    if (q != 0) s.synced_barrier = ds.legacy_barrier;
  }
  return {.ok = true, .last_seq = seq};
}

// ---------------------------------------------------------------------------------------------
// Hash

void Runtime::hashInto(Fnv1a& h) const {
  h.add(static_cast<uint64_t>(sticky_.size()));
  for (simError_t e : sticky_) h.add(static_cast<int32_t>(e));
  h.add(current_device_);
  h.add(static_cast<uint64_t>(devices_.size()));
  for (const DeviceState& ds : devices_) {
    ds.memory.hashInto(h);
    h.add(static_cast<uint64_t>(ds.allocs.size()));
    for (const auto& [addr, rec] : ds.allocs) hashAlloc(h, rec);
    hashU64s(h, ds.wptr);
    h.add(ds.streams_created);
    hashU64s(h, ds.queue_submitted);
    hashU64s(h, ds.legacy_waited);
    h.add(ds.legacy_barrier);
    h.add(static_cast<uint64_t>(ds.slots.size()));
    for (const SemSlot& slot : ds.slots) {
      h.add(slot.owner_event);
      h.add(slot.issued);
      h.add(static_cast<uint64_t>(slot.refs.size()));
      for (const SemRef& r : slot.refs) {
        h.add(r.device);
        h.add(r.queue);
        h.add(r.queue_seq);
      }
    }
  }
  host_heap_.hashInto(h);
  h.add(static_cast<uint64_t>(host_allocs_.size()));
  for (const auto& [addr, rec] : host_allocs_) hashAlloc(h, rec);
  h.add(static_cast<uint64_t>(streams_.size()));
  for (const StreamRec& s : streams_) {
    h.add(s.id);
    h.add(s.device);
    h.add(s.queue);
    h.add(s.legacy_default);
    h.add(s.alive);
    h.add(s.last_seq);
    h.add(s.synced_barrier);
  }
  h.add(static_cast<uint64_t>(tasks_.size()));
  for (const TaskRec& t : tasks_) {
    h.add(t.id);
    h.add(t.stream);
    h.add(t.device);
    h.add(t.queue);
    h.add(t.queue_seq);
    h.add(t.opcode);
    h.addString(t.name);
    h.add(t.submit_cycle);
  }
  h.add(static_cast<uint64_t>(events_.size()));
  for (const EventRec& e : events_) {
    h.add(e.id);
    h.add(e.device);
    h.add(e.sem);
    h.add(e.value);
    h.add(e.recorded);
    h.add(e.alive);
    h.add(e.record_queue);
    h.add(e.record_seq);
  }
  h.add(next_task_id_);
}

}  // namespace tickrt
