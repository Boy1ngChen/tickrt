#include "session/views.h"

#include <algorithm>
#include <map>
#include <optional>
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

bool taskActive(const Device& gpu, uint64_t id) {
  if (gpu.regs().status == DeviceStatus::Halted) return false;
  if (gpu.decoding() && gpu.decoding()->packet.task_id == id) return true;
  const auto hasTask = [id](const auto& job) { return job && job->task_id == id; };
  return hasTask(gpu.computeJob()) || std::ranges::any_of(gpu.dmaJobs(), hasTask);
}

}  // namespace

DatapathView buildDatapathView(const Machine& m, int device) {
  DatapathView view{};
  const Device& gpu = m.devices().at(device);
  const auto& regs = gpu.regs();
  const auto& layout = m.layout();
  if (const auto* driver = m.driver()) {
    if (driver->status() == HostStatus::Busy) view.host_api = UnitState::Busy;
    if (driver->status() == HostStatus::Blocked || driver->status() == HostStatus::Failed)
      view.host_api = UnitState::Stalled;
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
  uint64_t device_cycle = m.cycle();
  if (regs.status == DeviceStatus::Halted) {
    const auto fault = std::find_if(events.rbegin(), events.rend(), [device](const TraceEvent& e) {
      return e.device == device && e.comp == TraceComp::Regs && e.name == "fault";
    });
    if (fault != events.rend()) device_cycle = fault->cycle;
  }
  const auto& decode = gpu.decoding();
  view.cp = unitState(decode.has_value());
  if (decode) {
    const auto id = decode->packet.task_id;
    view.packets.push_back({id, taskName(m.runtime(), id), PacketMarker::Stage::Decoding,
                            decode->target, decode->engine_index,
                            progress(device_cycle, decode->finish_cycle, gpu.config().cp_decode_cycles)});
  }
  const auto engineState = [&](const std::optional<EngineJob>& job, EngineKind engine, int lane) {
    if (job) {
      view.packets.push_back({job->task_id, job->name, PacketMarker::Stage::Executing, engine, lane,
                              progress(device_cycle, job->finish_cycle, job->finish_cycle - job->start_cycle)});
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
  const auto& streams = m.runtime().streams();
  std::vector<std::optional<size_t>> row_index(streams.size());
  size_t rows_needing_tasks = 0;
  for (const auto& stream : streams) {
    const auto& regs = m.devices()[stream.device].regs();
    if (!stream.alive && regs.fence[stream.queue] >= stream.last_seq) continue;
    std::string name = "default";
    if (!stream.legacy_default) {
      const auto it = names.find(stream.id);
      name = it != names.end() ? it->second : "stream " + std::to_string(stream.id);
    }
    row_index[stream.id] = rows.size();
    rows.push_back({stream.id, std::move(name), stream.queue, {}});
    if (stream.last_seq != 0) ++rows_needing_tasks;
  }
  const auto& tasks = m.runtime().tasks();
  for (auto it = tasks.rbegin(); it != tasks.rend() && rows_needing_tasks != 0; ++it) {
    if (!row_index[it->stream]) continue;
    auto& chips = rows[*row_index[it->stream]].tasks;
    if (chips.size() == 8) continue;
    const auto& gpu = m.devices()[it->device];
    chips.push_back({it->id, it->name, gpu.regs().fence[it->queue] >= it->queue_seq, taskActive(gpu, it->id)});
    if (chips.size() == 8) --rows_needing_tasks;
  }
  for (auto& row : rows) std::ranges::reverse(row.tasks);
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

namespace {

struct Track {
  std::vector<TimelineBar> bars;
  std::map<uint64_t, size_t> pending;

  void record(const TraceEvent& e, uint64_t now, int stream) {
    if (e.kind == TraceKind::Begin) {
      pending[e.task_id] = bars.size();
      bars.push_back({e.cycle, now, e.name, e.task_id, stream, true});
    } else if (e.kind == TraceKind::End) {
      const auto it = pending.find(e.task_id);
      if (it == pending.end()) return;
      auto& bar = bars[it->second];
      bar.end = e.cycle;
      bar.open = false;
      pending.erase(it);
    } else if (e.kind == TraceKind::Complete) {
      const bool open = e.duration > now - e.cycle;
      bars.push_back({e.cycle, open ? now : e.cycle + e.duration, e.name, e.task_id, stream, open});
    }
  }

  void interruptAt(uint64_t cycle) {
    for (const auto& [task_id, index] : pending) {
      auto& bar = bars[index];
      bar.end = cycle;
      bar.open = false;
      bar.interrupted = true;
    }
    pending.clear();
  }
};

struct DeviceTracks {
  Track cp, compute;
  std::map<uint32_t, Track> dma{{0, {}}};
};

}  // namespace

std::vector<TimelineLane> buildTimeline(const TraceLog& log, uint64_t now, uint32_t num_copy_engines) {
  Track host;
  std::map<int, DeviceTracks> devices{{0, {}}};
  for (uint32_t lane = 0; lane < std::max(1u, num_copy_engines); ++lane) devices[0].dma[lane];
  std::map<uint64_t, int> streams;
  for (const auto& e : log.events()) {
    if (e.cycle > now) continue;
    if (e.comp == TraceComp::Ring) streams.emplace(e.task_id, e.stream_id);
    if (e.comp == TraceComp::Regs && e.name == "fault") {
      auto& gpu = devices[e.device];
      gpu.cp.interruptAt(e.cycle);
      gpu.compute.interruptAt(e.cycle);
      for (auto& [lane, track] : gpu.dma) track.interruptAt(e.cycle);
      continue;
    }
    if (e.kind == TraceKind::Instant) continue;
    const auto it = streams.find(e.task_id);
    const int stream = e.stream_id < 0 && it != streams.end() ? it->second : e.stream_id;
    switch (e.comp) {
      case TraceComp::HostApi: host.record(e, now, stream); break;
      case TraceComp::CommandProcessor: devices[e.device].cp.record(e, now, stream); break;
      case TraceComp::Compute: devices[e.device].compute.record(e, now, stream); break;
      case TraceComp::Dma: devices[e.device].dma[e.lane].record(e, now, stream); break;
      default: break;
    }
  }
  std::vector<TimelineLane> lanes;
  lanes.push_back({"Host API", std::move(host.bars)});
  for (auto& [id, gpu] : devices) {
    const std::string prefix = "gpu" + std::to_string(id);
    lanes.push_back({prefix + " CP", std::move(gpu.cp.bars)});
    lanes.push_back({prefix + " Compute", std::move(gpu.compute.bars)});
    for (auto& [lane, track] : gpu.dma)
      lanes.push_back({prefix + " DMA" + std::to_string(lane), std::move(track.bars)});
  }
  return lanes;
}

}  // namespace tickrt
