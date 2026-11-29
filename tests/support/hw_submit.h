#pragma once

#include <cstdint>
#include <span>

#include "hw/layout.h"
#include "hw/packet.h"
#include "sim/address.h"
#include "sim/device.h"
#include "sim/machine.h"
#include "sim/paged_memory.h"

// =============================================================================
// tests/support/hw_submit.h: submit packets without a runtime
// =============================================================================
//
//   normal path:   host program -> runtime/ --(1) packet, (2) doorbell--> hw/ -> sim/ Device
//   in tests:      test code -> submitPacket() / submitLaunch() --(1), (2)--> hw/ -> sim/ Device
//                                ◄── this file
//
// What it is for: device and machine tests feed a Device commands without going through the
// runtime, so a failing sim test points at sim/ alone. These helpers do exactly steps (1) and (2):
// write a CommandPacket into the queue's ring in host memory, then bump the doorbell register.
// The device then picks the packet up as if a real runtime had written it.
//
// Reading order: submitPacket() -> submitLaunch() -> the Machine overloads.
// =============================================================================

namespace tickrt {

// Writes p into the next ring slot of `queue` on device d and rings the doorbell, bypassing the
// runtime. Sets p.queue_seq = doorbell[queue] + 1 and returns that seq.
inline uint32_t submitPacket(PagedMemory& host, const HostLayout& L, Device& d, uint32_t queue, CommandPacket p) {
  uint64_t& doorbell = d.regs().doorbell[queue];
  p.queue_seq = static_cast<uint32_t>(doorbell + 1);
  writePacket(host, L.ringOffset(d.id(), queue, doorbell), p);
  ++doorbell;
  return p.queue_seq;
}

// Submits a Launch packet: writes `args` into the argument block of the packet's slot, then submits
// {kernel_id, tagged host address of the block, args.size(), grid_blocks}. Returns the queue_seq.
inline uint32_t submitLaunch(PagedMemory& host, const HostLayout& L, Device& d, uint32_t queue, uint64_t task_id,
                             uint32_t kernel_id, std::span<const uint64_t> args, uint32_t grid_blocks) {
  const uint64_t seq = d.regs().doorbell[queue] + 1;
  const uint64_t block = L.argBlockOffset(d.id(), queue, seq);
  for (size_t i = 0; i < args.size(); ++i) {
    host.write(block + 8 * i, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(&args[i]), 8));
  }
  return submitPacket(host, L, d, queue,
                      {Opcode::Launch, 0, task_id, {kernel_id, makeHostAddr(block), args.size(), grid_blocks, 0, 0}});
}

// The same helpers for device `device` of a Machine.
inline uint32_t submitPacket(Machine& m, int device, uint32_t queue, CommandPacket p) {
  return submitPacket(m.hostMemory(), m.layout(), m.devices()[static_cast<size_t>(device)], queue, p);
}

inline uint32_t submitLaunch(Machine& m, int device, uint32_t queue, uint64_t task_id, uint32_t kernel_id,
                             std::span<const uint64_t> args, uint32_t grid_blocks) {
  return submitLaunch(m.hostMemory(), m.layout(), m.devices()[static_cast<size_t>(device)], queue, task_id, kernel_id,
                      args, grid_blocks);
}

}  // namespace tickrt
