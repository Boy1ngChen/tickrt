#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <type_traits>

// =============================================================================
// util/hash.h: one fingerprint function for state and trace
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
//  │ sim/  Machine, Devices (no detail here: util/hash.h is a utility)    │
//  │                                                                      │
//  │  Who uses util/hash.h (Fnv1a):                                       │
//  │  Machine::stateHash() ──┐  feeds config, layout, cycle, then         │
//  │  PagedMemory::hashInto  │  each part's hashInto, in a fixed order    │
//  │  Device::hashInto       ├──► state hash: same state, same number     │
//  │  DeviceRegs (hw/)       │                                            │
//  │  Runtime (runtime/)     │                                            │
//  │  HostDriver::hashInto ──┘                                            │
//  │  TraceLog::hash() (trace/) ──► trace hash: same events, same number  │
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
// This file: the 64-bit FNV-1a hash every layer uses to turn its state into one number. It is a
// utility: it belongs to no layer and knows nothing about the simulator.
//
// Intuition: a fingerprint. Feed it the same bytes in the same order and you always get the
// same number; change one byte and the number changes. Tests use it to prove determinism: two
// runs of the same program, or a run that skips idle cycles and one that does not, must end
// with the same state hash and the same trace hash.
//
// Reading order: Fnv1a -> addBytes() -> add() -> addString() -> value().
// =============================================================================

namespace tickrt {

// 64-bit FNV-1a, used for state hashes and trace hashes.
class Fnv1a {
 public:
  void addBytes(const void* data, size_t n);

  // Hashes the object representation of v. Only pass types without padding bytes: padding is
  // indeterminate and would make hashes nondeterministic. Hash padded structs field by field.
  template <class T>
    requires std::is_trivially_copyable_v<T>
  void add(const T& v) {
    addBytes(&v, sizeof v);
  }

  // Length first, then content, so ("ab", "c") and ("a", "bc") hash differently.
  void addString(std::string_view s);

  uint64_t value() const;

 private:
  static constexpr uint64_t kOffsetBasis = 14695981039346656037ull;
  static constexpr uint64_t kPrime = 1099511628211ull;
  uint64_t state_ = kOffsetBasis;
};

}  // namespace tickrt
