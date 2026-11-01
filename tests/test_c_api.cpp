// Proves the public C API (runtime/ layer, runtime/sim_runtime.h and runtime/current_machine.h)
// end to end: the tests install their own Machine with ScopedCurrentMachine (ErrorStrings needs
// none) and call sim* functions like a CUDA program would. Covers the hello round trip, memcpy
// kind and pointer checks, timing, sticky errors that never hang, one HostApi trace event per
// call, ring-full retries, error strings, and devices, streams and events through their handles.
// Run only these tests: ./build/tickrt_tests --gtest_filter='CApi.*'

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <tuple>
#include <vector>

#include "kernels/reference.h"
#include "kernels/registry.h"
#include "runtime/current_machine.h"
#include "runtime/sim_runtime.h"
#include "sim/address.h"
#include "sim/machine.h"
#include "trace/trace.h"

namespace tickrt {
namespace {

constexpr uint64_t kMiB = 1ull << 20;

uint64_t word(const void* p) { return reinterpret_cast<uintptr_t>(p); }
void* ptr(uint64_t a) { return reinterpret_cast<void*>(static_cast<uintptr_t>(a)); }

simKernel_t kernel(const char* name) {
  simKernel_t k = 0;
  EXPECT_EQ(simGetKernel(&k, name), simSuccess);
  return k;
}

uint32_t kernelId(const char* name) { return *KernelRegistry::builtin().find(name); }

void drain(Machine& m) {
  while (m.advanceToNextEvent()) {
  }
}

size_t countApi(const Machine& m, const std::string& name) {
  size_t n = 0;
  for (const auto& e : m.trace().events()) n += e.comp == TraceComp::HostApi && e.name == name;
  return n;
}

size_t countApi(const Machine& m) {
  size_t n = 0;
  for (const auto& e : m.trace().events()) n += e.comp == TraceComp::HostApi;
  return n;
}

TEST(CApi, HelloRoundTrip) {
  Machine m;
  ScopedCurrentMachine g(m);
  constexpr size_t n = 1024;
  std::vector<float> in(n);
  for (size_t i = 0; i < n; ++i) in[i] = static_cast<float>(i) - 512.0f;
  void *h_in = nullptr, *h_out = nullptr, *d_in = nullptr, *d_out = nullptr;
  ASSERT_EQ(simMallocHost(&h_in, n * 4), simSuccess);
  ASSERT_EQ(simMallocHost(&h_out, n * 4), simSuccess);
  ASSERT_EQ(simHostWrite(h_in, in.data(), n * 4), simSuccess);
  ASSERT_EQ(simMalloc(&d_in, n * 4), simSuccess);
  ASSERT_EQ(simMalloc(&d_out, n * 4), simSuccess);
  ASSERT_EQ(simMemcpyAsync(d_in, h_in, n * 4, simMemcpyHostToDevice, nullptr), simSuccess);
  const uint64_t args[] = {word(d_in), word(d_out), n};
  ASSERT_EQ(simLaunchKernel(kernel("relu"), {4, 1, 1}, args, 3, nullptr), simSuccess);
  ASSERT_EQ(simMemcpyAsync(h_out, d_out, n * 4, simMemcpyDeviceToHost, nullptr), simSuccess);
  ASSERT_EQ(simDeviceSynchronize(), simSuccess);
  std::vector<float> out(n);
  ASSERT_EQ(simHostRead(out.data(), h_out, n * 4), simSuccess);
  EXPECT_EQ(out, ref::relu(in));
  EXPECT_EQ(&currentMachine(), &m);
}

TEST(CApi, MemcpyKindMismatch) {
  Machine m;
  ScopedCurrentMachine g(m);
  void *d = nullptr, *h = nullptr;
  ASSERT_EQ(simMalloc(&d, 64), simSuccess);
  ASSERT_EQ(simMallocHost(&h, 64), simSuccess);
  EXPECT_EQ(simMemcpyAsync(h, d, 64, simMemcpyHostToDevice, nullptr), simErrorInvalidValue);
  EXPECT_EQ(simMemcpyAsync(d, h, 64, simMemcpyDeviceToHost, nullptr), simErrorInvalidValue);
  EXPECT_EQ(simMemcpyAsync(d, h, 64, simMemcpyDeviceToDevice, nullptr), simErrorInvalidValue);
  EXPECT_TRUE(m.runtime().tasks().empty());
  EXPECT_EQ(simMemcpyAsync(h, d, 64, simMemcpyDeviceToHost, nullptr), simSuccess);
  EXPECT_EQ(simMemcpyAsync(d, h, 64, simMemcpyDefault, nullptr), simSuccess);
  // simMemcpy waits for the copy.
  EXPECT_EQ(simMemcpy(h, d, 64, simMemcpyDefault), simSuccess);
  EXPECT_EQ(simStreamQuery(nullptr), simSuccess);
}

TEST(CApi, RealHostPointerRejected) {
  Machine m;
  ScopedCurrentMachine g(m);
  void* dev = nullptr;
  ASSERT_EQ(simMalloc(&dev, 64), simSuccess);
  std::vector<float> v(16);
  EXPECT_EQ(simMemcpyAsync(dev, v.data(), 64, simMemcpyHostToDevice, nullptr), simErrorInvalidValue);
  EXPECT_EQ(simMemcpyAsync(v.data(), dev, 64, simMemcpyDefault, nullptr), simErrorInvalidValue);
  EXPECT_EQ(simMemcpy(dev, v.data(), 64, simMemcpyHostToDevice), simErrorInvalidValue);
  EXPECT_EQ(simHostWrite(v.data(), v.data(), 64), simErrorInvalidValue);
}

TEST(CApi, ElapsedTimeIncludesHostGaps) {
  Machine m;
  ScopedCurrentMachine g(m);
  simEvent_t start = nullptr, end = nullptr;
  ASSERT_EQ(simEventCreate(&start), simSuccess);
  ASSERT_EQ(simEventCreate(&end), simSuccess);
  void* out = nullptr;
  ASSERT_EQ(simMalloc(&out, 4096), simSuccess);
  const simKernel_t fill = kernel("fill");
  const uint64_t args[] = {word(out), 1024, packFloat(1.0f)};
  const uint64_t t = m.cycle();
  ASSERT_EQ(simEventRecord(start, nullptr), simSuccess);
  EXPECT_EQ(m.cycle(), t + 500);
  ASSERT_EQ(simLaunchKernel(fill, {4, 1, 1}, args, 3, nullptr), simSuccess);
  EXPECT_EQ(m.cycle(), t + 3500);
  ASSERT_EQ(simEventRecord(end, nullptr), simSuccess);  // its Signal runs at t + 3600, before the call returns
  float ms = 0;
  ASSERT_EQ(simEventSynchronize(end), simSuccess);
  EXPECT_EQ(simEventQuery(end), simSuccess);
  EXPECT_EQ(simEventElapsedTime(&ms, start, end), simSuccess);
  EXPECT_NEAR(ms, 0.0035f, 1e-6);
  EXPECT_EQ(simEventElapsedTime(nullptr, start, end), simErrorInvalidValue);
}

TEST(CApi, DeviceErrorDoesNotHang) {
  Machine m;
  ScopedCurrentMachine g(m);
  void* x = nullptr;
  ASSERT_EQ(simMalloc(&x, 4096), simSuccess);
  const uint64_t args[] = {makeDeviceAddr(0, 8 * kMiB - 4), word(x), 1024};
  ASSERT_EQ(simLaunchKernel(kernel("relu"), {4, 1, 1}, args, 3, nullptr), simSuccess);
  EXPECT_EQ(simDeviceSynchronize(), simErrorIllegalAddress);
  void* y = nullptr;
  EXPECT_EQ(simMalloc(&y, 64), simErrorIllegalAddress);
  EXPECT_EQ(simStreamSynchronize(nullptr), simErrorIllegalAddress);
  EXPECT_EQ(simFree(x), simErrorIllegalAddress);
}

TEST(CApi, QueriesReturnStickyError) {
  Machine m;
  ScopedCurrentMachine g(m);
  void* x = nullptr;
  ASSERT_EQ(simMalloc(&x, 4096), simSuccess);
  const uint64_t args[] = {makeDeviceAddr(0, 8 * kMiB - 4), word(x), 1024};
  ASSERT_EQ(simLaunchKernel(kernel("relu"), {4, 1, 1}, args, 3, nullptr), simSuccess);
  ASSERT_EQ(simDeviceSynchronize(), simErrorIllegalAddress);
  int n = 0, d = 0;
  simKernel_t k = 0;
  simStream_t s = nullptr;
  simEvent_t e = nullptr;
  EXPECT_EQ(simGetDeviceCount(&n), simErrorIllegalAddress);
  EXPECT_EQ(simGetDevice(&d), simErrorIllegalAddress);
  EXPECT_EQ(simSetDevice(0), simErrorIllegalAddress);
  EXPECT_EQ(simGetKernel(&k, "relu"), simErrorIllegalAddress);
  EXPECT_EQ(simStreamCreate(&s), simErrorIllegalAddress);
  EXPECT_EQ(simEventCreate(&e), simErrorIllegalAddress);
  EXPECT_EQ(simStreamQuery(nullptr), simErrorIllegalAddress);
  EXPECT_EQ(simMemcpyAsync(x, x, 64, simMemcpyDefault, nullptr), simErrorIllegalAddress);
  // The device error comes before argument checks.
  EXPECT_EQ(simMalloc(nullptr, 64), simErrorIllegalAddress);
  EXPECT_EQ(simMallocHost(nullptr, 64), simErrorIllegalAddress);
  EXPECT_EQ(simStreamCreate(nullptr), simErrorIllegalAddress);
  EXPECT_EQ(simEventCreate(nullptr), simErrorIllegalAddress);
  EXPECT_EQ(simGetDeviceCount(nullptr), simErrorIllegalAddress);
  EXPECT_EQ(simGetKernel(nullptr, nullptr), simErrorIllegalAddress);
  EXPECT_EQ(simLaunchKernel(kernelId("relu"), {0, 1, 1}, nullptr, 3, nullptr), simErrorIllegalAddress);
}

TEST(CApi, StreamCallsCheckTheStreamsDevice) {
  MachineConfig cfg;
  cfg.num_devices = 2;
  Machine m(cfg);
  ScopedCurrentMachine g(m);
  ASSERT_EQ(simSetDevice(1), simSuccess);
  void *d1 = nullptr, *h = nullptr;
  ASSERT_EQ(simMalloc(&d1, 4096), simSuccess);
  ASSERT_EQ(simMallocHost(&h, 4096), simSuccess);
  simStream_t s1 = nullptr;
  ASSERT_EQ(simStreamCreate(&s1), simSuccess);
  ASSERT_EQ(simSetDevice(0), simSuccess);
  void* x = nullptr;
  ASSERT_EQ(simMalloc(&x, 4096), simSuccess);
  const uint64_t bad[] = {makeDeviceAddr(0, 8 * kMiB - 4), word(x), 1024};
  ASSERT_EQ(simLaunchKernel(kernel("relu"), {4, 1, 1}, bad, 3, nullptr), simSuccess);
  ASSERT_EQ(simDeviceSynchronize(), simErrorIllegalAddress);  // device 0 is Halted and current
  // Device 1 is healthy: work on its stream still runs.
  const uint64_t ok[] = {word(d1), 1024, packFloat(1.0f)};
  EXPECT_EQ(simMemcpyAsync(d1, h, 4096, simMemcpyHostToDevice, s1), simSuccess);
  EXPECT_EQ(simMemsetAsync(d1, 0, 4096, s1), simSuccess);
  EXPECT_EQ(simLaunchKernel(kernelId("fill"), {4, 1, 1}, ok, 3, s1), simSuccess);
  EXPECT_EQ(simStreamSynchronize(s1), simSuccess);
  // The default stream of the current device reports device 0's error.
  EXPECT_EQ(simMemcpyAsync(x, h, 64, simMemcpyHostToDevice, nullptr), simErrorIllegalAddress);
}

TEST(CApi, ErrorStrings) {
  EXPECT_STREQ(simGetErrorString(simErrorMemoryAllocation), "simErrorMemoryAllocation: out of memory");
  const std::vector<std::pair<simError_t, std::string>> names = {
      {simSuccess, "simSuccess: "},
      {simErrorInvalidValue, "simErrorInvalidValue: "},
      {simErrorMemoryAllocation, "simErrorMemoryAllocation: "},
      {simErrorInvalidDevice, "simErrorInvalidDevice: "},
      {simErrorInvalidResourceHandle, "simErrorInvalidResourceHandle: "},
      {simErrorNotReady, "simErrorNotReady: "},
      {simErrorIllegalAddress, "simErrorIllegalAddress: "},
      {simErrorLaunchFailure, "simErrorLaunchFailure: "},
      {simErrorHang, "simErrorHang: "},
  };
  for (const auto& [e, prefix] : names) {
    const std::string s = simGetErrorString(e);
    EXPECT_EQ(s.rfind(prefix, 0), 0u) << s;
    EXPECT_GT(s.size(), prefix.size()) << s;
  }
}

TEST(CApi, LaunchValidation) {
  Machine m;
  ScopedCurrentMachine g(m);
  void* x = nullptr;
  ASSERT_EQ(simMalloc(&x, 4096), simSuccess);
  const simKernel_t relu = kernel("relu");
  const uint64_t args[15] = {word(x), word(x), 1024};
  const size_t tasks = m.runtime().tasks().size();
  EXPECT_EQ(simLaunchKernel(relu, {0, 1, 1}, args, 3, nullptr), simErrorInvalidValue);
  EXPECT_EQ(simLaunchKernel(relu, {1, 0, 1}, args, 3, nullptr), simErrorInvalidValue);
  EXPECT_EQ(simLaunchKernel(relu, {1, 1, 0}, args, 3, nullptr), simErrorInvalidValue);
  EXPECT_EQ(simLaunchKernel(relu, {65536, 65536, 2}, args, 3, nullptr), simErrorInvalidValue);
  EXPECT_EQ(simLaunchKernel(relu, {4294967295u, 2147483648u, 4294967295u}, args, 3, nullptr), simErrorInvalidValue);
  EXPECT_EQ(simLaunchKernel(relu, {4, 1, 1}, nullptr, 3, nullptr), simErrorInvalidValue);
  EXPECT_EQ(simLaunchKernel(relu, {4, 1, 1}, args, 15, nullptr), simErrorInvalidValue);
  EXPECT_EQ(simLaunchKernel(99, {4, 1, 1}, args, 3, nullptr), simErrorInvalidValue);
  EXPECT_EQ(simLaunchKernel(relu, {4, 1, 1}, args, 2, nullptr), simErrorInvalidValue);
  EXPECT_EQ(m.runtime().tasks().size(), tasks);
  // A 3-D grid multiplies out: 2 * 2 * 1 = 4 blocks.
  EXPECT_EQ(simLaunchKernel(relu, {2, 2, 1}, args, 3, nullptr), simSuccess);
  EXPECT_EQ(simLaunchKernel(relu, {65536, 65535, 1}, args, 3, nullptr), simSuccess);  // < 2^32 blocks
  EXPECT_EQ(m.runtime().tasks().size(), tasks + 2);
}

TEST(CApi, OneApiEventPerCall) {
  MachineConfig cfg;
  cfg.device.host_launch_cycles = 1;  // so the relu is still running when simFree is called
  Machine m(cfg);
  ScopedCurrentMachine g(m);
  void* x = nullptr;
  ASSERT_EQ(simMalloc(&x, 4096), simSuccess);
  simStream_t s = nullptr;
  ASSERT_EQ(simStreamCreate(&s), simSuccess);
  const uint64_t args[] = {word(x), word(x), 1024};
  const simKernel_t relu = kernel("relu");

  auto expectOne = [&](const char* name, auto call) {
    const size_t before = countApi(m), named = countApi(m, name);
    const uint64_t cycle = m.cycle();
    call();
    EXPECT_EQ(countApi(m), before + 1) << name;
    EXPECT_EQ(countApi(m, name), named + 1) << name;
    const TraceEvent& e = m.trace().events().back().comp == TraceComp::HostApi
                              ? m.trace().events().back()
                              : *std::find_if(m.trace().events().rbegin(), m.trace().events().rend(),
                                              [](const TraceEvent& ev) { return ev.comp == TraceComp::HostApi; });
    EXPECT_EQ(e.name, name);
    EXPECT_EQ(e.kind, TraceKind::Complete);
    EXPECT_GE(e.cycle, cycle);
  };

  expectOne("simLaunchKernel", [&] {
    const uint64_t t = m.cycle();
    EXPECT_EQ(simLaunchKernel(relu, {0, 1, 1}, args, 3, nullptr), simErrorInvalidValue);
    EXPECT_EQ(m.cycle(), t + 500);  // a failed call still costs host_api_cycles
  });
  ASSERT_EQ(simLaunchKernel(relu, {4, 1, 1}, args, 3, s), simSuccess);
  ASSERT_EQ(simStreamQuery(s), simErrorNotReady);
  const uint64_t free_called = m.cycle();
  expectOne("simFree", [&] { EXPECT_EQ(simFree(x), simSuccess); });
  EXPECT_EQ(countApi(m, "simDeviceSynchronize"), 0u);
  // The free retried until the relu completed; its one HostApi event is at the successful retry.
  const TraceEvent& free_event = *std::find_if(m.trace().events().rbegin(), m.trace().events().rend(),
                                               [](const TraceEvent& ev) { return ev.name == "simFree"; });
  EXPECT_GT(free_event.cycle, free_called + 1000);
  expectOne("simStreamQuery", [&] { EXPECT_EQ(simStreamQuery(s), simSuccess); });
  simEvent_t e = nullptr;
  ASSERT_EQ(simEventCreate(&e), simSuccess);
  float ms = 0;
  expectOne("simEventElapsedTime", [&] { EXPECT_EQ(simEventElapsedTime(&ms, e, e), simErrorInvalidResourceHandle); });
  expectOne("simGetKernel", [&] {
    simKernel_t k = 0;
    EXPECT_EQ(simGetKernel(&k, "nope"), simErrorInvalidValue);
  });
  expectOne("simGetKernel", [&] { EXPECT_EQ(simGetKernel(nullptr, "relu"), simErrorInvalidValue); });

  // simHostWrite, simHostRead and simGetErrorString record nothing and take no time.
  void* h = nullptr;
  ASSERT_EQ(simMallocHost(&h, 64), simSuccess);
  const size_t before = countApi(m);
  const uint64_t cycle = m.cycle();
  const char buf[64] = {};
  char back[64];
  EXPECT_EQ(simHostWrite(h, buf, 64), simSuccess);
  EXPECT_EQ(simHostRead(back, h, 64), simSuccess);
  static_cast<void>(simGetErrorString(simSuccess));
  EXPECT_EQ(countApi(m), before);
  EXPECT_EQ(m.cycle(), cycle);
}

TEST(CApi, TraceSequence) {
  Machine m;
  ScopedCurrentMachine g(m);
  void *d = nullptr, *h = nullptr;
  simStream_t s = nullptr;
  ASSERT_EQ(simMalloc(&d, 65536), simSuccess);
  ASSERT_EQ(simMallocHost(&h, 65536), simSuccess);
  ASSERT_EQ(simStreamCreate(&s), simSuccess);
  ASSERT_EQ(simMemcpyAsync(d, h, 65536, simMemcpyHostToDevice, s), simSuccess);
  ASSERT_EQ(simStreamSynchronize(s), simSuccess);
  drain(m);

  using Row = std::tuple<TraceComp, TraceKind, std::string>;
  std::vector<Row> got;
  for (const auto& e : m.trace().events()) {
    got.emplace_back(e.comp, e.kind, e.comp == TraceComp::Alloc ? std::string() : e.name);
  }
  const std::vector<Row> want = {
      {TraceComp::Alloc, TraceKind::Instant, ""},
      {TraceComp::HostApi, TraceKind::Complete, "simMalloc"},
      {TraceComp::Alloc, TraceKind::Instant, ""},
      {TraceComp::HostApi, TraceKind::Complete, "simMallocHost"},
      {TraceComp::HostApi, TraceKind::Complete, "simStreamCreate"},
      {TraceComp::Ring, TraceKind::Instant, "H2D 65536B"},
      {TraceComp::Mmio, TraceKind::Instant, "doorbell"},
      {TraceComp::HostApi, TraceKind::Complete, "simMemcpyAsync"},
      {TraceComp::CommandProcessor, TraceKind::Begin, "H2D 65536B"},
      {TraceComp::CommandProcessor, TraceKind::End, "H2D 65536B"},
      {TraceComp::Dma, TraceKind::Begin, "H2D 65536B"},
      {TraceComp::HostApi, TraceKind::Complete, "simStreamSynchronize"},
      {TraceComp::Dma, TraceKind::End, "H2D 65536B"},
      {TraceComp::Regs, TraceKind::Instant, "fence 1"},
      {TraceComp::HostIrq, TraceKind::Instant, "irq gpu0"},
  };
  EXPECT_EQ(got, want);
  std::vector<std::pair<uint64_t, uint64_t>> api;  // (cycle, duration)
  for (const auto& e : m.trace().events()) {
    if (e.comp == TraceComp::HostApi) api.emplace_back(e.cycle, e.duration);
  }
  EXPECT_EQ(api, (std::vector<std::pair<uint64_t, uint64_t>>{{0, 500}, {500, 500}, {1000, 500}, {1500, 3000},
                                                             {4500, 500}}));
}

TEST(CApi, MultiSlotRetryProgresses) {
  MachineConfig cfg;
  cfg.ring_capacity = 4;
  cfg.device.host_launch_cycles = 1;
  Machine m(cfg);
  ScopedCurrentMachine g(m);
  void *a = nullptr, *b = nullptr, *c = nullptr, *x = nullptr;
  for (void** p : {&a, &b, &c}) ASSERT_EQ(simMalloc(p, 65536), simSuccess);
  ASSERT_EQ(simMalloc(&x, 4096), simSuccess);
  simStream_t s1 = nullptr;
  ASSERT_EQ(simStreamCreate(&s1), simSuccess);
  const uint64_t mm[] = {word(a), word(b), word(c), 128, 128, 128};
  const uint64_t relu[] = {word(x), word(x), 1024};
  ASSERT_EQ(simLaunchKernel(kernel("matmul"), {64, 1, 1}, mm, 6, s1), simSuccess);
  ASSERT_EQ(simMemsetAsync(x, 0, 4096, nullptr), simSuccess);
  ASSERT_EQ(simMemsetAsync(x, 0, 4096, nullptr), simSuccess);
  EXPECT_EQ(m.runtime().wptr(0, 0), 3u);  // implicit wait + 2 memsets, stuck behind the wait
  ASSERT_EQ(simLaunchKernel(kernel("relu"), {4, 1, 1}, relu, 3, s1), simSuccess);
  const uint64_t before = m.cycle();
  ASSERT_EQ(simMemsetAsync(x, 0, 4096, nullptr), simSuccess);
  // The memset only went into the ring once two slots were free, long after the call started.
  const TraceEvent& ring = *std::find_if(m.trace().events().rbegin(), m.trace().events().rend(),
                                         [](const TraceEvent& e) { return e.comp == TraceComp::Ring; });
  EXPECT_EQ(ring.name, "memset 4096B");
  EXPECT_GT(ring.cycle, before + 1000);
  EXPECT_EQ(countApi(m, "simMemsetAsync"), 3u);
  EXPECT_EQ(simDeviceSynchronize(), simSuccess);
}

TEST(CApi, HostWriteNeedsPinnedRange) {
  Machine m;
  ScopedCurrentMachine g(m);
  void* h = nullptr;
  ASSERT_EQ(simMallocHost(&h, 64), simSuccess);
  std::vector<uint8_t> buf(65, 7);
  EXPECT_EQ(simHostWrite(h, buf.data(), 65), simErrorInvalidValue);
  EXPECT_EQ(simHostRead(buf.data(), h, 65), simErrorInvalidValue);
  EXPECT_EQ(simHostWrite(h, nullptr, 64), simErrorInvalidValue);
  EXPECT_EQ(simHostRead(nullptr, h, 64), simErrorInvalidValue);
  EXPECT_EQ(simHostWrite(ptr(makeHostAddr(0)), buf.data(), 64), simErrorInvalidValue);  // ring region
  ASSERT_EQ(simHostWrite(h, buf.data(), 64), simSuccess);
  std::vector<uint8_t> back(64, 0);
  ASSERT_EQ(simHostRead(back.data(), h, 64), simSuccess);
  EXPECT_EQ(back, std::vector<uint8_t>(64, 7));
  ASSERT_EQ(simFreeHost(h), simSuccess);
  EXPECT_EQ(simHostWrite(h, buf.data(), 64), simErrorInvalidValue);
}

TEST(CApi, DevicesStreamsAndEvents) {
  MachineConfig cfg;
  cfg.num_devices = 2;
  Machine m(cfg);
  ScopedCurrentMachine g(m);
  int n = 0, d = -1;
  ASSERT_EQ(simGetDeviceCount(&n), simSuccess);
  EXPECT_EQ(n, 2);
  EXPECT_EQ(simGetDeviceCount(nullptr), simErrorInvalidValue);
  EXPECT_EQ(simSetDevice(2), simErrorInvalidDevice);
  ASSERT_EQ(simSetDevice(1), simSuccess);
  ASSERT_EQ(simGetDevice(&d), simSuccess);
  EXPECT_EQ(d, 1);
  EXPECT_EQ(simGetDevice(nullptr), simErrorInvalidValue);
  void* p = nullptr;
  ASSERT_EQ(simMalloc(&p, 64), simSuccess);
  EXPECT_EQ(addrDevice(word(p)), 1);
  EXPECT_EQ(simMalloc(nullptr, 64), simErrorInvalidValue);

  simStream_t s = nullptr;
  ASSERT_EQ(simStreamCreate(&s), simSuccess);
  EXPECT_NE(s, nullptr);
  EXPECT_EQ(simStreamCreate(nullptr), simErrorInvalidValue);
  EXPECT_EQ(simMemsetAsync(p, 0x1ff, 64, s), simSuccess);  // the value is truncated to a byte
  EXPECT_EQ(simStreamSynchronize(s), simSuccess);
  uint8_t byte = 0;
  m.devices()[1].memory().read(addrOffset(word(p)), std::span<uint8_t>(&byte, 1));
  EXPECT_EQ(byte, 0xff);
  simEvent_t e = nullptr;
  ASSERT_EQ(simEventCreate(&e), simSuccess);
  EXPECT_EQ(simEventCreate(nullptr), simErrorInvalidValue);
  EXPECT_EQ(simEventRecord(e, s), simSuccess);
  EXPECT_EQ(simStreamWaitEvent(nullptr, e), simSuccess);
  EXPECT_EQ(simEventSynchronize(e), simSuccess);
  EXPECT_EQ(simEventDestroy(e), simSuccess);
  EXPECT_EQ(simEventRecord(e, s), simErrorInvalidResourceHandle);
  EXPECT_EQ(simStreamDestroy(nullptr), simErrorInvalidResourceHandle);  // the default stream
  EXPECT_EQ(simStreamDestroy(s), simSuccess);
  EXPECT_EQ(simStreamQuery(s), simErrorInvalidResourceHandle);
  EXPECT_EQ(simStreamQuery(reinterpret_cast<simStream_t>(uintptr_t{1} << 40)), simErrorInvalidResourceHandle);
  EXPECT_EQ(simFree(p), simSuccess);
  EXPECT_EQ(simFree(p), simErrorInvalidValue);
}

TEST(CApi, ScopedCurrentMachineRestores) {
  Machine& global = currentMachine();
  EXPECT_EQ(&currentMachine(), &global);
  {
    Machine a;
    ScopedCurrentMachine ga(a);
    EXPECT_EQ(&currentMachine(), &a);
    {
      Machine b;
      ScopedCurrentMachine gb(b);
      EXPECT_EQ(&currentMachine(), &b);
    }
    EXPECT_EQ(&currentMachine(), &a);
  }
  EXPECT_EQ(&currentMachine(), &global);
}

}  // namespace
}  // namespace tickrt
