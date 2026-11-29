#include "session/views.h"

#include <algorithm>
#include <map>
#include <utility>

#include "script/driver.h"
#include "sim/machine.h"

namespace tickrt {
namespace {

std::string taskName(const Runtime& rt, uint64_t id) {
  const auto& tasks = rt.tasks();
  const auto it = std::ranges::lower_bound(tasks, id, {}, &TaskRec::id);
  return it != tasks.end() && it->id == id ? it->name : "task " + std::to_string(id);
}

float progress(uint64_t now, uint64_t finish, uint64_t duration) {
  if (now >= finish || duration == 0) return 1;
  const uint64_t elapsed = duration - std::min(finish - now, duration);
  return static_cast<float>(elapsed) / static_cast<float>(duration);
}

}  // namespace

DatapathView buildDatapathView(const Machine& m, int device) {
  DatapathView view{};
  const Device& gpu = m.devices().at(device);
  const auto& regs = gpu.regs();
  const auto& layout = m.layout();
  if (const auto* driver = m.driver()) {
    if (driver->status() == HostStatus::Busy) view.host_api = UnitState::Busy;
    if (driver->status() == HostStatus::Blocked) view.host_api = UnitState::Stalled;
  }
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
  const auto unitState = [&](bool busy) {
    if (regs.status == DeviceStatus::Halted) return UnitState::Stalled;
    return busy ? UnitState::Busy : UnitState::Idle;
  };
  const auto& decode = gpu.decoding();
  view.cp = unitState(decode.has_value());
  if (decode) {
    const auto id = decode->packet.task_id;
    view.packets.push_back({id, taskName(m.runtime(), id), PacketMarker::Stage::Decoding,
                            decode->target, decode->engine_index,
                            progress(m.cycle(), decode->finish_cycle, gpu.config().cp_decode_cycles)});
  }
  const auto engineState = [&](const std::optional<EngineJob>& job, EngineKind engine, int lane) {
    if (job) {
      view.packets.push_back({job->task_id, job->name, PacketMarker::Stage::Executing, engine, lane,
                              progress(m.cycle(), job->finish_cycle, job->finish_cycle - job->start_cycle)});
    }
    return unitState(job.has_value());
  };
  view.compute = engineState(gpu.computeJob(), EngineKind::Compute, 0);
  for (size_t lane = 0; lane < gpu.dmaJobs().size(); ++lane)
    view.dma.push_back(engineState(gpu.dmaJobs()[lane], EngineKind::Dma, static_cast<int>(lane)));
  return view;
}

std::vector<StreamRow> buildStreamRows(const Machine& m, const ScriptDriver* script) {
  std::map<uint64_t, std::string> names;
  if (script) {
    for (const auto& [name, handle] : script->bindings()) {
      if (script->program().symbols.at(name).kind == Symbol::Kind::Stream) names.emplace(handle, name);
    }
  }
  std::vector<StreamRow> rows;
  const auto& tasks = m.runtime().tasks();
  for (const auto& stream : m.runtime().streams()) {
    if (!stream.alive) continue;
    std::string name = "default";
    if (!stream.legacy_default) {
      const auto it = names.find(stream.id);
      name = it != names.end() ? it->second : "stream " + std::to_string(stream.id);
    }
    StreamRow row{stream.id, std::move(name), stream.queue, {}};
    const auto& gpu = m.devices()[stream.device];
    for (auto it = tasks.rbegin(); it != tasks.rend() && row.tasks.size() < 8; ++it) {
      if (it->stream != stream.id) continue;
      const auto hasTask = [&](const auto& job) { return job && job->task_id == it->id; };
      const bool executing = hasTask(gpu.computeJob()) || std::ranges::any_of(gpu.dmaJobs(), hasTask);
      row.tasks.push_back({it->id, it->name, gpu.regs().fence[stream.queue] >= it->queue_seq, executing});
    }
    std::ranges::reverse(row.tasks);
    rows.push_back(std::move(row));
  }
  return rows;
}

std::vector<MemoryBlockView> buildMemoryMap(const Machine& m, int device) {
  std::vector<MemoryBlockView> blocks;
  const auto allocations = m.runtime().allocations(device);
  auto allocation = allocations.begin();
  for (const auto& block : m.runtime().memoryBlocks(device)) {
    // Both tables are in address order, with one live allocation per used block.
    blocks.push_back({block.offset, block.size, block.used, {}});
    if (block.used) {
      blocks.back().label = allocation->label;
      ++allocation;
    }
  }
  return blocks;
}

}  // namespace tickrt
