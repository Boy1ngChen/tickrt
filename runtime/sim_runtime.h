#pragma once

#include <stddef.h>
#include <stdint.h>

// =============================================================================
// runtime/sim_runtime.h: the public C API, modeled on the CUDA Runtime API
// =============================================================================
//
//  ┌──────────────────────────────────────────────────────────────────────┐
//  │ host program        examples/*.cpp, examples/*.tks                   │
//  └──────────────────────────────────┬───────────────────────────────────┘
//                                     │ simMalloc, simMemcpyAsync, simLaunchKernel ...
//  ┌──────────────────────────────────▼───────────────────────────────────┐
//  │ runtime/                                                             │
//  │  ┌─────────────────────────────────────────────────────────────────┐ │
//  │  │ C API (sim_runtime.h): CUDA-like simMalloc, simLaunchKernel ... │ │ ◄── you are here
//  │  │ runDirect (current_machine.h): in direct mode, runs each call   │ │
//  │  │ to the end on the current Machine: issue, pay the cost, wait    │ │
//  │  └───────┬──────────────────────────────────▲──────────────────────┘ │
//  │          │ call a Runtime method            │ HostOp, the receipt:   │
//  │          │                                  │ error, cost_cycles,    │
//  │          │                                  │ wait, retry            │
//  │  ┌───────▼──────────────────────────────────┴──────────────────────┐ │
//  │  │ Runtime (runtime.h): the bookkeeping behind every call          │ │
//  │  │ memory     RangeAllocator: device memory, pinned host heap      │ │
//  │  │ streams    default stream = queue 0; created streams take       │ │
//  │  │            queues 1, 2, 3, 0, 1 ... (round-robin)               │ │
//  │  │ events     each one owns a semaphore slot: record = Signal      │ │
//  │  │            packet, streamWaitEvent = Wait packet                │ │
//  │  │ legacy     the default stream and the other streams wait for    │ │
//  │  │ default    each other: implicit Wait packets                    │ │
//  │  │ submit()   packets + kernel args into the ring, then one        │ │
//  │  │            doorbell; ring full: write nothing, retry later      │ │
//  │  │ serviceInterrupts()  clear irq; a device fault becomes sticky   │ │
//  │  └───────┬───────────────────────────────────────────────▲─────────┘ │
//  └──────────┼───────────────────────────────────────────────┼───────────┘
//             │ (1) write packets into the stream's ring      │ (6) interrupt:
//             │ (2) write the doorbell register               │     "fence moved"
//  ┌──────────▼───────────────────────────────────────────────┴───────────┐
//  │ hw/   host memory:  [ring q0][ring q1] ... [arg blocks][pinned heap] │
//  │       registers:    doorbell  rptr  fence  semaphore  status  irq    │
//  └──────┬──────────────────────────────────────────────────────▲────────┘
//         │ (3) read the packet                                  │ (5) fence = seq,
//         │                                                      │     raise irq
//  ┌──────▼──────────────────────────────────────────────────────┴────────┐
//  │ sim/  Device: command processor, compute engine, DMA engines         │
//  │       (4) Launch -> compute engine (kernels/); Copy, Fill -> DMA     │
//  │           engines; Signal, Wait, Nop: the command processor itself   │
//  └──────────────────────────────────────────────────────────────────────┘
//   sim/machine.h: the Machine owns the host and every Device and moves the clock.
//   trace/ ◄── every box records what it does.     gui/ ── reads, never writes.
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
//   trace/, gui/  Observers. They never change simulation state.
//
// This file: the public C API of TickRT, modeled on the CUDA Runtime API
// (simMalloc is like cudaMalloc, simLaunchKernel like cudaLaunchKernel ...).
// Pointers are simulated tagged addresses (see sim/address.h), not process
// memory: only simHostWrite / simHostRead move data between real process memory
// and simulated pinned memory. Every call except simGetErrorString, simHostWrite
// and simHostRead runs against the current machine (current_machine.h) as
// exactly one runDirect around a small function that calls the Runtime (usually
// one method; simMemcpy uses two) and returns a HostOp. The call advances the clock
// by its host cost (plus any wait). After a device fault, calls that involve
// that device return its sticky error.
//
// Intuition: a shop window. A C program sees only plain functions and error
// codes. Behind each one the Runtime does the work, and the simulated clock
// moves as if a real GPU were attached. Async calls (simMemcpyAsync,
// simLaunchKernel) do not wait for their work to finish: when the ring is full
// they first wait for free slots, then they pay their host cost. The device
// starts working during that cost and may still be busy when the call returns.
// Waiting calls (simMemcpy, simDeviceSynchronize ...) run the clock
// until the device is done.
//
// Reading order: simError_t -> simMallocHost, simHostWrite, simMalloc,
// simMemcpyAsync, simLaunchKernel, simDeviceSynchronize, simHostRead (the path
// examples/hello.cpp takes) -> streams -> events.
// =============================================================================

#ifdef __cplusplus
extern "C" {
#endif

typedef enum simError_t {
  simSuccess = 0,
  simErrorInvalidValue = 1,
  simErrorMemoryAllocation = 2,
  simErrorInvalidDevice = 3,
  simErrorInvalidResourceHandle = 4,
  simErrorNotReady = 5,
  simErrorIllegalAddress = 6,
  simErrorLaunchFailure = 7,
  simErrorHang = 8,
} simError_t;

typedef enum simMemcpyKind {
  simMemcpyHostToDevice,
  simMemcpyDeviceToHost,
  simMemcpyDeviceToDevice,
  simMemcpyDefault,  // inferred from the address tags
} simMemcpyKind;

typedef struct simStream_st* simStream_t;  // NULL = the current device's default stream; otherwise stream id + 1
typedef struct simEvent_st* simEvent_t;    // the event id
typedef uint32_t simKernel_t;
typedef struct simDim3 {
  uint32_t x, y, z;
} simDim3;  // blocks = x * y * z

// "simErrorXxx: description", e.g. "simErrorMemoryAllocation: out of memory".
const char* simGetErrorString(simError_t e);

simError_t simGetDeviceCount(int* n);
simError_t simSetDevice(int d);
simError_t simGetDevice(int* d);
simError_t simDeviceSynchronize(void);

simError_t simMalloc(void** p, size_t n);
simError_t simFree(void* p);  // synchronizes the device first
simError_t simMallocHost(void** p, size_t n);
simError_t simFreeHost(void* p);  // synchronizes every device first
// Copies real process memory into simulated pinned memory and back, in 0 cycles. The simulated
// range must lie inside one live simMallocHost allocation.
simError_t simHostWrite(void* dst_host, const void* src, size_t n);
simError_t simHostRead(void* dst, const void* src_host, size_t n);
simError_t simMemcpyAsync(void* dst, const void* src, size_t n, simMemcpyKind k, simStream_t s);
simError_t simMemcpy(void* dst, const void* src, size_t n, simMemcpyKind k);  // default stream + synchronize
simError_t simMemsetAsync(void* p, int value, size_t n, simStream_t s);

simError_t simStreamCreate(simStream_t* s);
simError_t simStreamDestroy(simStream_t s);
simError_t simStreamSynchronize(simStream_t s);
simError_t simStreamQuery(simStream_t s);

simError_t simEventCreate(simEvent_t* e);
simError_t simEventDestroy(simEvent_t e);
simError_t simEventRecord(simEvent_t e, simStream_t s);
simError_t simStreamWaitEvent(simStream_t s, simEvent_t e);
simError_t simEventSynchronize(simEvent_t e);
simError_t simEventQuery(simEvent_t e);
simError_t simEventElapsedTime(float* ms, simEvent_t start, simEvent_t end);

simError_t simGetKernel(simKernel_t* k, const char* name);
simError_t simLaunchKernel(simKernel_t k, simDim3 grid, const uint64_t* args, uint32_t num_args, simStream_t s);

#ifdef __cplusplus
}
#endif
