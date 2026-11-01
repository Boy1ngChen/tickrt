#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "util/hash.h"

// =============================================================================
// sim/paged_memory.h: memory that is cheap to copy
// =============================================================================
//
//  ┌──────────────────────────────────────────────────────────────────────┐
//  │ host program        examples/*.cpp, script/*.tks                     │
//  └──────────────────────────────────┬───────────────────────────────────┘
//                                     │ simMalloc, simMemcpyAsync, simLaunchKernel ...
//  ┌──────────────────────────────────▼───────────────────────────────────┐
//  │ runtime/            CUDA-like C API (sim_runtime.h) + Runtime:       │
//  │                     streams, events, allocator, atomic submit        │
//  └──────┬──────────────────────────────────────────────────────▲────────┘
//         │ (1) write a command packet into the stream's ring    │ (6) interrupt:
//         │ (2) write the doorbell register                      │     "fence moved"
//  ┌──────▼──────────────────────────────────────────────────────┴────────┐
//  │ hw/   host memory:  [ring q0][ring q1] ... [arg blocks][pinned heap] │
//  │       registers:    doorbell  rptr  fence  semaphore  status  irq    │
//  └──────┬──────────────────────────────────────────────────────▲────────┘
//         │ (3) read the packet                                  │ (5) fence = seq,
//         │                                                      │     raise irq
//  ┌──────▼──────────────────────────────────────────────────────┴────────┐
//  │ sim/  Machine: host memory and every Device's memory are PagedMemory │
//  │                                                                      │
//  │  PagedMemory  ◄── you are here                                       │
//  │  page table   [ 0 ][ 1 ][ 2 ][ 3 ] ...  one slot per 4 KiB page      │
//  │                 │    │  null   │         null = all zeros with no    │
//  │                 ▼    ▼         ▼         storage (never written, or  │
//  │  pages          [p0] [p1]      [p3]      zero-filled whole)          │
//  │                                                                      │
//  │  Copy a PagedMemory (a snapshot): only the table is copied, both     │
//  │  copies point at the same pages.                                     │
//  │  Write to a shared page: copy that one page first (copy-on-write).   │
//  │  (4) in each Device the command processor hands Launch to the        │
//  │      compute engine, Copy/Fill to a DMA engine, and does             │
//  │      Signal/Wait/Nop itself                                          │
//  └──────────────────────────────────────────────────────────────────────┘
//   kernels/ ── beside the compute engine: the math it runs (relu, matmul ...).
//   trace/ ◄── every box records what it does.
//   gui/   ── shows state and trace; its only writes are run, step and rewind (panels planned).
//
// What each layer does:
//   host program  Says what to compute: allocate, copy, launch, wait. examples/*.cpp
//                 call the C API directly; script/ parses .tks scripts (running them
//                 is planned).
//   runtime/      The CUDA-like C API and the Runtime behind it. Turns each call that
//                 needs the device into command packets (a batch lands in the ring
//                 all at once or not at all) and keeps the bookkeeping (streams,
//                 events, allocations). It reaches the device only through hw/.
//   hw/           The contract between host and device: rings in host memory and
//                 memory-mapped registers. Pure data, no simulation behavior.
//   sim/          The hardware itself, advanced one clock cycle at a time.
//   kernels/      The math a compute engine runs (relu, matmul ...).
//   trace/        A log every layer appends to. Nothing reads it to decide what to do.
//   gui/          Draws the state and the trace; it never changes them directly.
//
// This file: the byte array behind host memory and every device memory. It is cut into 4 KiB
// pages so that a snapshot copies only a table of page pointers.
//
// Intuition: a binder of pages. Copying the binder (a snapshot) does not photocopy every page;
// both binders point at the same sheets. Only when one side wants to write on a shared sheet
// does it get its own photocopy of that one sheet first. A page nobody ever wrote is not even
// printed: it reads as zeros.
//
// Reading order: PagedMemory -> inBounds() -> read() / write() / fill() -> hashInto().
// =============================================================================

namespace tickrt {

// Byte-addressable memory made of 4 KiB copy-on-write pages. Copying a PagedMemory copies only
// the page table; pages are shared until one side writes to them. A null page reads as zeros,
// so memory that was never written costs nothing.
class PagedMemory {
 public:
  static constexpr uint32_t kPageSize = 4096;

  // Throws std::invalid_argument when bytes exceeds the 56-bit address space (kOffsetMask + 1).
  explicit PagedMemory(uint64_t bytes = 0);

  uint64_t size() const { return size_; }

  // True when [off, off + n) lies inside the memory. Never overflows.
  bool inBounds(uint64_t off, uint64_t n) const { return off <= size_ && n <= size_ - off; }

  // Precondition for read, write and fill: inBounds(off, length).
  void read(uint64_t off, std::span<uint8_t> dst) const;
  void write(uint64_t off, std::span<const uint8_t> src);
  void fill(uint64_t off, uint64_t n, uint8_t v);

  // Number of pages that hold their own storage.
  size_t materializedPages() const;

  // Hashes the size and the content; a null page hashes exactly like a page of zeros.
  void hashInto(Fnv1a& h) const;

 private:
  using Page = std::array<uint8_t, kPageSize>;

  static uint64_t checkedPageCount(uint64_t bytes);

  // Returns a page that this memory owns exclusively, allocating or copying it if needed.
  Page& writablePage(size_t index);

  uint64_t size_ = 0;
  std::vector<std::shared_ptr<Page>> pages_;
};

}  // namespace tickrt
