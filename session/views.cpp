#include "session/views.h"

#include <algorithm>

#include "sim/machine.h"

namespace tickrt {
namespace {

std::string taskName(const Runtime& rt, uint64_t id) {
  const auto& tasks = rt.tasks();
  const auto it = std::ranges::lower_bound(tasks, id, {}, &TaskRec::id);
  return it != tasks.end() && it->id == id ? it->name : "task " + std::to_string(id);
}

}  // namespace

DatapathView buildDatapathView(const Machine& m, int device) {
  DatapathView view{};
  const Device& gpu = m.devices().at(device);
  const auto& regs = gpu.regs();
  const auto& layout = m.layout();
  const auto& events = m.trace().events();
  for (auto it = events.rbegin(); m.cycle() > 0 && it != events.rend() && it->cycle >= m.cycle() - 1; ++it) {
    if (it->cycle == m.cycle() - 1 && it->device == device && it->comp == TraceComp::Mmio && it->name == "doorbell") {
      view.encoder = UnitState::Busy;
      break;
    }
  }
  for (uint32_t q = 0; q < regs.doorbell.size(); ++q) {
    RingView ring{q, regs.doorbell[q], regs.rptr[q], layout.ring_capacity, std::vector<uint64_t>(layout.ring_capacity)};
    for (uint64_t pos = ring.rptr; pos < ring.wptr; ++pos) {
      const auto p = readPacket(m.hostMemory(), layout.ringOffset(device, q, pos));
      ring.slot_task_ids[pos % ring.capacity] = p.task_id;
      view.packets.push_back({p.task_id, taskName(m.runtime(), p.task_id), PacketMarker::Stage::InRing,
                              EngineKind::None, static_cast<int>(q), 0});
    }
    view.rings.push_back(std::move(ring));
  }
  return view;
}

}  // namespace tickrt
