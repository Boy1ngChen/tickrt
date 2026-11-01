#pragma once

#include <cstdint>

// =============================================================================
// sim/address.h: one address format for every memory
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
//  │ sim/  Machine -> Device: engines read and write through addresses    │
//  │                                                                      │
//  │  one simulated address (64 bits)  ◄── you are here                   │
//  │   bit 63     56 55                                         0         │
//  │  ┌────────────┬─────────────────────────────────────────────┐        │
//  │  │ tag        │ offset into that memory                     │        │
//  │  └────────────┴─────────────────────────────────────────────┘        │
//  │    tag 1      -> host memory (rings, arg blocks, pinned heap)        │
//  │    tag 16 + d -> memory of Device d, d < 16                          │
//  │    other tags -> invalid (0 never names a memory)                    │
//  │  A device accepts host addresses and its own device addresses;       │
//  │  anything else halts it with IllegalAddress.                         │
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
// This file: the tagged address format. Packets, kernel arguments and the runtime all pass
// memory locations as one 64-bit number whose top 8 bits say which memory it is in.
//
// Intuition: like a postal address with the city written first. The tag (the top 8 bits) is the
// city: the host's memory or one particular GPU. The offset (the low 56 bits) is the street
// address inside that city. A DMA engine reads the tag to decide whether a copy goes over PCIe
// or stays inside the GPU.
//
// Reading order: makeHostAddr() / makeDeviceAddr() -> isHostAddr() / isDeviceAddr() ->
// addrDevice() / addrOffset().
// =============================================================================

namespace tickrt {

// A simulated address is 64 bits. The top 8 bits are the address space tag:
// 1 = host memory, 16 + d = memory of GPU d (d < 16), 0 = invalid. The low 56 bits are the offset.
constexpr uint64_t kOffsetMask = (1ull << 56) - 1;
constexpr int kMaxDevices = 16;

namespace address_detail {
constexpr uint64_t kHostTag = 1;
constexpr uint64_t kDeviceTagBase = 16;
constexpr uint64_t tagOf(uint64_t a) { return a >> 56; }
}  // namespace address_detail

// Precondition: off <= kOffsetMask.
constexpr uint64_t makeHostAddr(uint64_t off) {
  return (address_detail::kHostTag << 56) | (off & kOffsetMask);
}

// Precondition: 0 <= dev < kMaxDevices and off <= kOffsetMask.
constexpr uint64_t makeDeviceAddr(int dev, uint64_t off) {
  return ((address_detail::kDeviceTagBase + static_cast<uint64_t>(dev)) << 56) | (off & kOffsetMask);
}

constexpr bool isHostAddr(uint64_t a) { return address_detail::tagOf(a) == address_detail::kHostTag; }

constexpr bool isDeviceAddr(uint64_t a) {
  const uint64_t tag = address_detail::tagOf(a);
  return tag >= address_detail::kDeviceTagBase && tag < address_detail::kDeviceTagBase + kMaxDevices;
}

// The GPU index of a device address, or -1 when a is not a device address.
constexpr int addrDevice(uint64_t a) {
  return isDeviceAddr(a) ? static_cast<int>(address_detail::tagOf(a) - address_detail::kDeviceTagBase) : -1;
}

constexpr uint64_t addrOffset(uint64_t a) { return a & kOffsetMask; }

}  // namespace tickrt
