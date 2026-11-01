#pragma once

// The public C API of TickRT, modeled on the CUDA Runtime API.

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

#ifdef __cplusplus
}
#endif
