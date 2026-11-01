#pragma once

// The public C API of TickRT, modeled on the CUDA Runtime API. Pointers are simulated tagged
// addresses (see sim/address.h), not process memory: only simHostWrite / simHostRead move data
// between real process memory and simulated pinned memory. Every call except simGetErrorString,
// simHostWrite and simHostRead runs against the current machine and advances its clock by the
// call's host cost (plus any wait).

#include <stddef.h>
#include <stdint.h>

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
simError_t simFreeHost(void* p);  // synchronizes the device first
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
