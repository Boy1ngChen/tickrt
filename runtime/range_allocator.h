#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "util/hash.h"

// =============================================================================
// runtime/range_allocator.h: a first-fit allocator over a range of offsets
// =============================================================================
//
//  ┌──────────────────────────────────────────────────────────────────────┐
//  │ host program        examples/*.cpp, examples/*.tks                   │
//  └──────────────────────────────────┬───────────────────────────────────┘
//                                     │ simMalloc, simMemcpyAsync, simLaunchKernel ...
//  ┌──────────────────────────────────▼───────────────────────────────────┐
//  │ runtime/                                                             │
//  │  ┌─────────────────────────────────────────────────────────────────┐ │
//  │  │ C API (sim_runtime.h): CUDA-like simMalloc, simLaunchKernel ... │ │
//  │  │ runDirect (current_machine.h): in direct mode, runs each call   │ │
//  │  │ to the end on the current Machine: issue, pay the cost, wait    │ │
//  │  └───────┬──────────────────────────────────▲──────────────────────┘ │
//  │          │ call a Runtime method            │ HostOp, the receipt:   │
//  │          │                                  │ error, cost_cycles,    │
//  │          │                                  │ wait, retry            │
//  │  ┌───────▼──────────────────────────────────┴──────────────────────┐ │
//  │  │ Runtime (runtime.h): the bookkeeping behind every call          │ │
//  │  │ memory     RangeAllocator: device memory, pinned host heap      │ │ ◄── you are here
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
// This file: The allocator the Runtime uses twice: once per device for device
// memory (simMalloc), and once for the pinned host heap (simMallocHost). It only
// hands out offsets. The Runtime turns an offset into a tagged address
// (sim/address.h) and remembers the allocation; nobody reads or writes memory
// here.
//
// Intuition: a long shelf split into sections. To allocate, walk from the left
// and take the first empty section that is big enough, cutting off only what you
// need (rounded up to the alignment, 256 bytes by default). To free, mark the
// section empty again and glue it to any empty neighbor, so the shelf does not
// crumble into many small gaps.
//
// Reading order: allocate() -> release() -> Block and blocks() (the list a
// memory view draws).
// =============================================================================

namespace tickrt {

// First-fit allocator over the offset range [begin, end). Every block size is a multiple of the
// alignment; releasing a block merges it with free neighbors.
class RangeAllocator {
 public:
  struct Block {
    uint64_t offset, size;
    bool used;
    bool operator==(const Block&) const = default;
  };

  RangeAllocator() = default;
  // Precondition: begin <= end and alignment > 0. begin should be aligned.
  RangeAllocator(uint64_t begin, uint64_t end, uint64_t alignment = 256);

  // The lowest-addressed free block that fits bytes rounded up to the alignment; nullopt when
  // bytes == 0 or nothing fits.
  std::optional<uint64_t> allocate(uint64_t bytes);
  // false unless offset starts an allocated block.
  bool release(uint64_t offset);

  // Sorted by address, adjacent free blocks merged.
  std::vector<Block> blocks() const { return blocks_; }
  // Sum of the (aligned) sizes of the used blocks.
  uint64_t bytesInUse() const;

  void hashInto(Fnv1a& h) const;

 private:
  uint64_t alignment_ = 1;
  std::vector<Block> blocks_;
};

}  // namespace tickrt
