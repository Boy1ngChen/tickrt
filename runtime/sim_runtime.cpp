#include "runtime/sim_runtime.h"

#include <climits>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string_view>

#include "runtime/current_machine.h"
#include "runtime/host_op.h"
#include "runtime/runtime.h"
#include "sim/address.h"
#include "sim/host_driver.h"
#include "sim/machine.h"

namespace {

using tickrt::HostContext;
using tickrt::HostOp;
using tickrt::Machine;
using tickrt::Runtime;

static_assert(sizeof(void*) == sizeof(uint64_t), "simulated addresses travel in pointers");

uint64_t addrOf(const void* p) { return reinterpret_cast<uintptr_t>(p); }
void* ptrOf(uint64_t a) { return reinterpret_cast<void*>(static_cast<uintptr_t>(a)); }

// nullptr = the current device's default stream; otherwise stream id + 1. -1 for handles that
// cannot be a stream id (the runtime rejects them as invalid handles).
int streamId(const Runtime& rt, simStream_t s) {
  if (s == nullptr) return rt.defaultStream(rt.currentDevice());
  const uintptr_t v = reinterpret_cast<uintptr_t>(s) - 1;
  return v > static_cast<uintptr_t>(INT_MAX) ? -1 : static_cast<int>(v);
}

simStream_t streamHandle(int id) { return reinterpret_cast<simStream_t>(static_cast<uintptr_t>(id) + 1); }

// The event id, or 0 (never a valid id) for handles that cannot be one.
int eventId(simEvent_t e) {
  const uintptr_t v = reinterpret_cast<uintptr_t>(e);
  return v > static_cast<uintptr_t>(INT_MAX) ? 0 : static_cast<int>(v);
}

simEvent_t eventHandle(int id) { return reinterpret_cast<simEvent_t>(static_cast<uintptr_t>(id)); }

HostOp status(const HostContext& ctx, simError_t e) { return {.error = e, .cost_cycles = ctx.config.device.host_api_cycles}; }
HostOp invalid(const HostContext& ctx) { return status(ctx, simErrorInvalidValue); }

// The sticky error of the current device, for calls that do not go through a Runtime method that
// checks it (spec section 11: after a device fault every call returns the error).
simError_t stickyGate(const Runtime& rt, const HostContext& ctx) { return rt.deviceError(ctx, rt.currentDevice()); }

// The same for calls on a stream: the device that owns the stream, or the current device when the
// handle is invalid (the Runtime method then reports the bad handle).
simError_t streamGate(const Runtime& rt, const HostContext& ctx, int stream) {
  const auto& streams = rt.streams();
  const bool valid = stream >= 0 && static_cast<size_t>(stream) < streams.size() && streams[static_cast<size_t>(stream)].alive;
  return rt.deviceError(ctx, valid ? streams[static_cast<size_t>(stream)].device : rt.currentDevice());
}

// One public call: exactly one runDirect on the current machine.
simError_t direct(std::string_view name, const std::function<HostOp(Runtime&, HostContext&)>& f) {
  Machine& m = tickrt::currentMachine();
  return tickrt::runDirect(m, name, [&](HostContext& ctx) { return f(m.runtime(), ctx); });
}

// The direction the address tags imply, or nullopt for anything that is not a valid copy.
std::optional<simMemcpyKind> inferKind(uint64_t dst, uint64_t src) {
  using tickrt::isDeviceAddr;
  using tickrt::isHostAddr;
  if (isHostAddr(src) && isDeviceAddr(dst)) return simMemcpyHostToDevice;
  if (isDeviceAddr(src) && isHostAddr(dst)) return simMemcpyDeviceToHost;
  if (isDeviceAddr(src) && isDeviceAddr(dst)) return simMemcpyDeviceToDevice;
  return std::nullopt;
}

HostOp memcpyOp(Runtime& rt, HostContext& ctx, void* dst, const void* src, size_t n, simMemcpyKind k, int stream) {
  if (k < simMemcpyHostToDevice || k > simMemcpyDefault) return invalid(ctx);
  if (k != simMemcpyDefault && inferKind(addrOf(dst), addrOf(src)) != k) return invalid(ctx);
  return rt.memcpyAsync(ctx, addrOf(dst), addrOf(src), n, stream);
}

// Copies between process memory and simulated pinned memory (0 cycles, no trace).
bool pinnedRangeOk(const Runtime& rt, const void* sim_host, const void* real, size_t n) {
  return real != nullptr && rt.isPinnedRange(addrOf(sim_host), n);
}

}  // namespace

extern "C" {

const char* simGetErrorString(simError_t e) {
  switch (e) {
    case simSuccess:
      return "simSuccess: no error";
    case simErrorInvalidValue:
      return "simErrorInvalidValue: invalid argument";
    case simErrorMemoryAllocation:
      return "simErrorMemoryAllocation: out of memory";
    case simErrorInvalidDevice:
      return "simErrorInvalidDevice: invalid device ordinal";
    case simErrorInvalidResourceHandle:
      return "simErrorInvalidResourceHandle: invalid resource handle";
    case simErrorNotReady:
      return "simErrorNotReady: device not ready";
    case simErrorIllegalAddress:
      return "simErrorIllegalAddress: an illegal memory access was encountered";
    case simErrorLaunchFailure:
      return "simErrorLaunchFailure: unspecified launch failure";
    case simErrorHang:
      return "simErrorHang: the simulation cannot make progress";
  }
  return "simErrorUnknown: unrecognized error code";
}

simError_t simGetDeviceCount(int* n) {
  return direct("simGetDeviceCount", [&](Runtime& rt, HostContext& ctx) {
    if (const simError_t e = stickyGate(rt, ctx); e != simSuccess) return status(ctx, e);
    if (n == nullptr) return invalid(ctx);
    *n = rt.deviceCount();
    return status(ctx, simSuccess);
  });
}

simError_t simSetDevice(int d) {
  return direct("simSetDevice", [&](Runtime& rt, HostContext& ctx) {
    if (const simError_t e = stickyGate(rt, ctx); e != simSuccess) return status(ctx, e);
    return status(ctx, rt.setDevice(d));
  });
}

simError_t simGetDevice(int* d) {
  return direct("simGetDevice", [&](Runtime& rt, HostContext& ctx) {
    if (const simError_t e = stickyGate(rt, ctx); e != simSuccess) return status(ctx, e);
    if (d == nullptr) return invalid(ctx);
    *d = rt.currentDevice();
    return status(ctx, simSuccess);
  });
}

simError_t simDeviceSynchronize(void) {
  return direct("simDeviceSynchronize", [&](Runtime& rt, HostContext& ctx) { return rt.deviceSynchronize(ctx); });
}

simError_t simMalloc(void** p, size_t n) {
  return direct("simMalloc", [&](Runtime& rt, HostContext& ctx) {
    if (const simError_t err = stickyGate(rt, ctx); err != simSuccess) return status(ctx, err);
    if (p == nullptr) return invalid(ctx);
    uint64_t a = 0;
    HostOp op = rt.malloc(ctx, n, &a);
    if (op.error == simSuccess) *p = ptrOf(a);
    return op;
  });
}

simError_t simFree(void* p) {
  return direct("simFree", [&](Runtime& rt, HostContext& ctx) { return rt.free(ctx, addrOf(p)); });
}

simError_t simMallocHost(void** p, size_t n) {
  return direct("simMallocHost", [&](Runtime& rt, HostContext& ctx) {
    if (const simError_t err = stickyGate(rt, ctx); err != simSuccess) return status(ctx, err);
    if (p == nullptr) return invalid(ctx);
    uint64_t a = 0;
    HostOp op = rt.mallocHost(ctx, n, &a);
    if (op.error == simSuccess) *p = ptrOf(a);
    return op;
  });
}

simError_t simFreeHost(void* p) {
  return direct("simFreeHost", [&](Runtime& rt, HostContext& ctx) { return rt.freeHost(ctx, addrOf(p)); });
}

simError_t simHostWrite(void* dst_host, const void* src, size_t n) {
  Machine& m = tickrt::currentMachine();
  if (!pinnedRangeOk(m.runtime(), dst_host, src, n)) return simErrorInvalidValue;
  m.hostMemory().write(tickrt::addrOffset(addrOf(dst_host)), std::span<const uint8_t>(static_cast<const uint8_t*>(src), n));
  return simSuccess;
}

simError_t simHostRead(void* dst, const void* src_host, size_t n) {
  const Machine& m = tickrt::currentMachine();
  if (!pinnedRangeOk(m.runtime(), src_host, dst, n)) return simErrorInvalidValue;
  m.hostMemory().read(tickrt::addrOffset(addrOf(src_host)), std::span<uint8_t>(static_cast<uint8_t*>(dst), n));
  return simSuccess;
}

simError_t simMemcpyAsync(void* dst, const void* src, size_t n, simMemcpyKind k, simStream_t s) {
  return direct("simMemcpyAsync", [&](Runtime& rt, HostContext& ctx) {
    const int stream = streamId(rt, s);
    if (const simError_t e = streamGate(rt, ctx, stream); e != simSuccess) return status(ctx, e);
    return memcpyOp(rt, ctx, dst, src, n, k, stream);
  });
}

simError_t simMemcpy(void* dst, const void* src, size_t n, simMemcpyKind k) {
  return direct("simMemcpy", [&](Runtime& rt, HostContext& ctx) {
    const int stream = streamId(rt, nullptr);
    if (const simError_t e = streamGate(rt, ctx, stream); e != simSuccess) return status(ctx, e);
    HostOp op = memcpyOp(rt, ctx, dst, src, n, k, stream);
    if (op.retry || op.error != simSuccess) return op;
    // Costs the copy's host time, then waits for the copy like simStreamSynchronize.
    op.wait = rt.streamSynchronize(ctx, stream).wait;
    return op;
  });
}

simError_t simMemsetAsync(void* p, int value, size_t n, simStream_t s) {
  return direct("simMemsetAsync", [&](Runtime& rt, HostContext& ctx) {
    return rt.memsetAsync(ctx, addrOf(p), static_cast<uint8_t>(value), n, streamId(rt, s));
  });
}

simError_t simStreamCreate(simStream_t* s) {
  return direct("simStreamCreate", [&](Runtime& rt, HostContext& ctx) {
    if (const simError_t err = stickyGate(rt, ctx); err != simSuccess) return status(ctx, err);
    if (s == nullptr) return invalid(ctx);
    int id = -1;
    HostOp op = rt.streamCreate(ctx, &id);
    if (op.error == simSuccess) *s = streamHandle(id);
    return op;
  });
}

simError_t simStreamDestroy(simStream_t s) {
  return direct("simStreamDestroy",
                [&](Runtime& rt, HostContext& ctx) { return rt.streamDestroy(ctx, streamId(rt, s)); });
}

simError_t simStreamSynchronize(simStream_t s) {
  return direct("simStreamSynchronize",
                [&](Runtime& rt, HostContext& ctx) { return rt.streamSynchronize(ctx, streamId(rt, s)); });
}

simError_t simStreamQuery(simStream_t s) {
  return direct("simStreamQuery",
                [&](Runtime& rt, HostContext& ctx) { return status(ctx, rt.streamQuery(ctx, streamId(rt, s))); });
}

simError_t simEventCreate(simEvent_t* e) {
  return direct("simEventCreate", [&](Runtime& rt, HostContext& ctx) {
    if (const simError_t err = stickyGate(rt, ctx); err != simSuccess) return status(ctx, err);
    if (e == nullptr) return invalid(ctx);
    int id = 0;
    HostOp op = rt.eventCreate(ctx, &id);
    if (op.error == simSuccess) *e = eventHandle(id);
    return op;
  });
}

simError_t simEventDestroy(simEvent_t e) {
  return direct("simEventDestroy", [&](Runtime& rt, HostContext& ctx) { return rt.eventDestroy(ctx, eventId(e)); });
}

simError_t simEventRecord(simEvent_t e, simStream_t s) {
  return direct("simEventRecord",
                [&](Runtime& rt, HostContext& ctx) { return rt.eventRecord(ctx, eventId(e), streamId(rt, s)); });
}

simError_t simStreamWaitEvent(simStream_t s, simEvent_t e) {
  return direct("simStreamWaitEvent",
                [&](Runtime& rt, HostContext& ctx) { return rt.streamWaitEvent(ctx, streamId(rt, s), eventId(e)); });
}

simError_t simEventSynchronize(simEvent_t e) {
  return direct("simEventSynchronize",
                [&](Runtime& rt, HostContext& ctx) { return rt.eventSynchronize(ctx, eventId(e)); });
}

simError_t simEventQuery(simEvent_t e) {
  return direct("simEventQuery",
                [&](Runtime& rt, HostContext& ctx) { return status(ctx, rt.eventQuery(ctx, eventId(e))); });
}

simError_t simEventElapsedTime(float* ms, simEvent_t start, simEvent_t end) {
  return direct("simEventElapsedTime", [&](Runtime& rt, HostContext& ctx) {
    return status(ctx, rt.eventElapsedMs(ctx, eventId(start), eventId(end), ms));
  });
}

simError_t simGetKernel(simKernel_t* k, const char* name) {
  return direct("simGetKernel", [&](Runtime& rt, HostContext& ctx) {
    if (const simError_t e = stickyGate(rt, ctx); e != simSuccess) return status(ctx, e);
    if (k == nullptr || name == nullptr) return invalid(ctx);
    const auto id = ctx.kernels.find(name);
    if (!id) return invalid(ctx);
    *k = *id;
    return status(ctx, simSuccess);
  });
}

simError_t simLaunchKernel(simKernel_t k, simDim3 grid, const uint64_t* args, uint32_t num_args, simStream_t s) {
  return direct("simLaunchKernel", [&](Runtime& rt, HostContext& ctx) {
    const int stream = streamId(rt, s);
    if (const simError_t e = streamGate(rt, ctx, stream); e != simSuccess) return status(ctx, e);
    if (grid.x == 0 || grid.y == 0 || grid.z == 0) return invalid(ctx);
    // Checked after each multiplication, so the 64-bit product never wraps.
    uint64_t blocks = grid.x;
    blocks *= grid.y;
    if (blocks > UINT32_MAX) return invalid(ctx);
    blocks *= grid.z;
    if (blocks > UINT32_MAX) return invalid(ctx);
    if (args == nullptr && num_args > 0) return invalid(ctx);
    if (num_args > ctx.config.max_kernel_args) return invalid(ctx);
    const std::span<const uint64_t> words(args, args == nullptr ? 0 : num_args);
    return rt.launch(ctx, k, static_cast<uint32_t>(blocks), words, stream);
  });
}

}  // extern "C"
