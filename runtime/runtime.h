#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "hw/layout.h"
#include "hw/packet.h"
#include "runtime/host_op.h"
#include "runtime/range_allocator.h"
#include "runtime/sim_runtime.h"
#include "sim/config.h"
#include "sim/host_driver.h"
#include "util/hash.h"

namespace tickrt {

// A stream. Ids 0..num_devices-1 are the legacy default streams of the devices; created streams
// start at num_devices. Destroyed streams stay in the table with alive = false.
struct StreamRec {
  int id;
  int device;
  uint32_t queue;  // hardware queue the stream submits to
  bool legacy_default;
  bool alive;
  uint64_t last_seq = 0;        // queue_seq of the stream's last submitted command, 0 when none
  uint64_t synced_barrier = 0;  // the device's legacy barrier this stream already ordered itself after
};

// One packet the runtime wrote into a ring.
struct TaskRec {
  uint64_t id;
  int stream;
  int device;
  uint32_t queue;
  uint32_t queue_seq;
  Opcode opcode;
  std::string name;
  uint64_t submit_cycle;
};

// A live allocation. addr is a tagged address; bytes is the requested size.
struct AllocRec {
  uint64_t addr;
  uint64_t bytes;
  std::string label;
};

// The host-side runtime behind the C API. Its state is a copyable value, so it is part of every
// snapshot. Calls return a HostOp: the host driver spends its cost, then waits for its condition
// (or re-issues the call when it says retry). Runtime methods never record HostApi events; the
// host drivers do, through traceApi.
class Runtime {
 public:
  Runtime(const MachineConfig& c, const HostLayout& L);

  // For each device with irq raised, in device order: clear irq and trace the HostIrq event. A
  // Halted device also records its sticky error (the first one sticks).
  void serviceInterrupts(HostContext& ctx);

  // The sticky error recorded for a device: simErrorIllegalAddress for an IllegalAddress fault,
  // simErrorLaunchFailure for IllegalOpcode / IllegalKernel, simSuccess when none (and
  // simErrorInvalidDevice for an unknown device index).
  simError_t stickyError(int device) const;

  // The HostApi trace event of one public call: Complete at ctx.cycle with duration = cost.
  void traceApi(HostContext& ctx, std::string_view name, uint64_t cost) const;

  // Devices.
  int deviceCount() const { return static_cast<int>(devices_.size()); }
  simError_t setDevice(int d);
  int currentDevice() const { return current_device_; }

  // Memory. Device memory comes from the current device.
  HostOp malloc(HostContext& ctx, uint64_t bytes, uint64_t* out, std::string_view label = {});
  HostOp free(HostContext& ctx, uint64_t addr);  // synchronizes the device first through retry
  HostOp mallocHost(HostContext& ctx, uint64_t bytes, uint64_t* out, std::string_view label = {});
  HostOp freeHost(HostContext& ctx, uint64_t addr);  // synchronizes every device first through retry

  // Streams. Created streams belong to the current device.
  HostOp streamCreate(HostContext& ctx, int* out);
  HostOp streamDestroy(HostContext& ctx, int stream);

  // Asynchronous work.
  HostOp memcpyAsync(HostContext& ctx, uint64_t dst, uint64_t src, uint64_t bytes, int stream);
  HostOp memsetAsync(HostContext& ctx, uint64_t dst, uint8_t value, uint64_t bytes, int stream);
  HostOp launch(HostContext& ctx, uint32_t kernel, uint32_t grid_blocks, std::span<const uint64_t> args, int stream);

  // Synchronization.
  HostOp streamSynchronize(HostContext& ctx, int stream);
  HostOp deviceSynchronize(HostContext& ctx);  // the current device
  simError_t streamQuery(const HostContext& ctx, int stream) const;

  // The recorded sticky error, or the error the registers show when the device is Halted (seen
  // even before the interrupt is serviced). simErrorInvalidDevice for an unknown device.
  simError_t deviceError(const HostContext& ctx, int device) const;
  // The first non-success deviceError of the devices w involves, else simSuccess.
  simError_t errorAfterWait(const HostContext& ctx, const WaitCondition& w) const;
  // fence[queue] >= queue_seq.
  bool taskCompleted(const HostContext& ctx, const TaskRec& t) const;

  // True when [addr, addr + bytes) is non-empty and lies inside one live mallocHost allocation.
  bool isPinnedRange(uint64_t addr, uint64_t bytes) const;

  const std::vector<StreamRec>& streams() const { return streams_; }
  const std::vector<TaskRec>& tasks() const { return tasks_; }
  // Live allocations by address; device = -1 for pinned host memory.
  std::vector<AllocRec> allocations(int device) const;
  // The allocator blocks of a device's memory (offsets), or of the pinned heap for device = -1.
  std::vector<RangeAllocator::Block> memoryBlocks(int device) const;
  int defaultStream(int device) const { return device; }
  // The runtime's write index of a hardware queue (packets ever written), 0 for unknown queues.
  uint64_t wptr(int device, uint32_t queue) const;

  void hashInto(Fnv1a& h) const;

 private:
  // Per-device runtime state.
  struct DeviceState {
    RangeAllocator memory;
    std::map<uint64_t, AllocRec> allocs;  // by tagged address
    std::vector<uint64_t> wptr;           // per hardware queue
    uint32_t streams_created = 0;         // for the round-robin queue assignment
  };

  // A command before submission. Launch carries its argument words; submit writes them into the
  // packet's argument block and fills args[1].
  struct Command {
    Opcode opcode;
    std::array<uint64_t, 6> args;
    std::string name;
    std::vector<uint64_t> launch_args;
  };

  // The result of submit: on success the queue_seq of the batch's last packet; otherwise a retry.
  struct Submitted {
    bool ok;
    uint32_t last_seq = 0;
    HostOp retry;
  };

  bool validDevice(int d) const { return d >= 0 && static_cast<size_t>(d) < devices_.size(); }
  bool validStream(int s) const;
  // The device a stream call reports errors for: the stream's device, or the current device when
  // the stream handle is invalid.
  int streamDevice(int s) const;
  HostOp fail(const HostContext& ctx, simError_t e) const;
  // A device range [addr, addr + bytes) inside device memory of `device`.
  bool deviceRangeValid(const HostContext& ctx, int device, uint64_t addr, uint64_t bytes) const;
  // Fences of every queue of `device` with incomplete work.
  void addPendingFences(const HostContext& ctx, int device, WaitCondition& w) const;
  void traceAlloc(HostContext& ctx, int device, std::string name) const;

  // Writes the batch atomically into the stream's ring, rings the doorbell once and records the
  // tasks; or, when the ring lacks space, changes nothing and returns a retry.
  Submitted submit(HostContext& ctx, int stream, std::vector<Command> batch);

  std::vector<simError_t> sticky_;  // one per device
  std::vector<DeviceState> devices_;
  int current_device_ = 0;
  RangeAllocator host_heap_;
  std::map<uint64_t, AllocRec> host_allocs_;  // by tagged address
  std::vector<StreamRec> streams_;
  std::vector<TaskRec> tasks_;
  uint64_t next_task_id_ = 1;
};

}  // namespace tickrt
