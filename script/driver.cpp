#include "script/driver.h"

#include <algorithm>
#include <cstring>
#include <span>
#include <string>
#include <utility>
#include <variant>

#include "kernels/registry.h"
#include "runtime/runtime.h"
#include "sim/address.h"
#include "sim/timing.h"
#include "util/hash.h"

namespace tickrt {

namespace {

bool isHostBuffer(const Program& p, const std::string& name) {
  const auto it = p.symbols.find(name);
  return it != p.symbols.end() && it->second.kind == Symbol::Kind::HostBuffer;
}

bool isEvent(const Program& p, const std::string& name) {
  const auto it = p.symbols.find(name);
  return it != p.symbols.end() && it->second.kind == Symbol::Kind::Event;
}

uint32_t microOpCount(const Instruction& ins) { return ins.op == ScriptOp::Host ? 2 : 1; }

// xorshift64*.
uint64_t nextRandom(uint64_t& x) {
  x ^= x >> 12;
  x ^= x << 25;
  x ^= x >> 27;
  return x * 0x2545F4914F6CDD1Dull;
}

// The init values of a host buffer: zero, rand (xorshift64* seeded with the FNV-1a hash of the
// name, floats in [-1, 1)) or seq (0, 1, 2, ...). A trailing partial float stays zero.
std::vector<uint8_t> initBytes(const std::string& name, const std::string& init, uint64_t bytes) {
  std::vector<uint8_t> out(bytes, 0);
  if (init == "zero") return out;
  Fnv1a h;
  h.addBytes(name.data(), name.size());
  uint64_t state = h.value() != 0 ? h.value() : 1;
  for (uint64_t k = 0; (k + 1) * sizeof(float) <= bytes; ++k) {
    float f = 0;
    if (init == "rand") {
      // 24 random bits: k / 2^23 - 1 is exact in a float and lies in [-1, 1).
      f = static_cast<float>(nextRandom(state) >> 40) / 8388608.0f - 1.0f;
    } else {
      f = static_cast<float>(k);
    }
    std::memcpy(out.data() + k * sizeof(float), &f, sizeof f);
  }
  return out;
}

void hashWait(Fnv1a& h, const WaitCondition& w) {
  h.add(static_cast<uint64_t>(w.fences.size()));
  for (const auto& f : w.fences) {
    h.add(f.device);
    h.add(f.queue);
    h.add(f.seq);
  }
  h.add(static_cast<uint64_t>(w.sems.size()));
  for (const auto& s : w.sems) {
    h.add(s.device);
    h.add(s.index);
    h.add(s.value);
  }
  h.add(static_cast<uint64_t>(w.ring_space.size()));
  for (const auto& r : w.ring_space) {
    h.add(r.device);
    h.add(r.queue);
    h.add(r.slots);
  }
}

}  // namespace

std::string apiName(const Program& p, const Instruction& ins) {
  switch (ins.op) {
    case ScriptOp::Host: return "simMallocHost";
    case ScriptOp::Alloc: return "simMalloc";
    case ScriptOp::Free: return isHostBuffer(p, ins.names.at(0)) ? "simFreeHost" : "simFree";
    case ScriptOp::Stream: return "simStreamCreate";
    case ScriptOp::Event: return "simEventCreate";
    case ScriptOp::Copy: return "simMemcpyAsync";
    case ScriptOp::Memset: return "simMemsetAsync";
    case ScriptOp::Launch: return "simLaunchKernel";
    case ScriptOp::Record: return "simEventRecord";
    case ScriptOp::Wait: return "simStreamWaitEvent";
    case ScriptOp::Sync:
      if (ins.names.at(0) == "device") return "simDeviceSynchronize";
      return isEvent(p, ins.names.at(0)) ? "simEventSynchronize" : "simStreamSynchronize";
    case ScriptOp::Check: return "";
  }
  return "";
}

ScriptDriver::ScriptDriver(std::shared_ptr<const Program> program) : program_(std::move(program)) {}

HostStatus ScriptDriver::status() const {
  switch (state_) {
    case State::Ready: return HostStatus::Ready;
    case State::Busy: return HostStatus::Busy;
    case State::BlockedWait:
    case State::BlockedRetry: return HostStatus::Blocked;
    case State::Finished: return HostStatus::Finished;
    case State::Failed: return HostStatus::Failed;
  }
  return HostStatus::Failed;
}

uint64_t ScriptDriver::nextEventCycle(const HostContext& ctx, const Runtime& rt) const {
  switch (state_) {
    case State::Ready: return ctx.cycle;
    case State::Busy: return std::max(busy_until_, ctx.cycle);
    case State::BlockedWait:
    case State::BlockedRetry: return wait_.satisfied(ctx, rt) ? ctx.cycle : kNever;
    case State::Finished:
    case State::Failed: return kNever;
  }
  return kNever;
}

std::unique_ptr<HostDriver> ScriptDriver::clone() const { return std::make_unique<ScriptDriver>(*this); }

std::optional<int> ScriptDriver::currentLine() const {
  if (pc_ >= program_->instructions.size()) return std::nullopt;
  return current().line;
}

void ScriptDriver::hostTick(HostContext& ctx, Runtime& rt) {
  for (;;) {
    switch (state_) {
      case State::Finished:
      case State::Failed: return;
      case State::Busy:
        if (ctx.cycle < busy_until_) return;
        state_ = State::BlockedWait;  // an empty wait is met at once
        break;
      case State::BlockedWait: {
        if (!wait_.satisfied(ctx, rt)) return;
        const simError_t e = pending_ != simSuccess ? pending_ : rt.errorAfterWait(ctx, wait_);
        wait_ = {};
        pending_ = simSuccess;
        if (e != simSuccess) {
          fail(ctx.cycle, e);
          return;
        }
        finishMicroOp();
        break;
      }
      case State::BlockedRetry:
        if (!wait_.satisfied(ctx, rt)) return;
        wait_ = {};
        state_ = State::Ready;  // re-executes the same micro-op below
        break;
      case State::Ready:
        if (pc_ >= program_->instructions.size()) {
          state_ = State::Finished;
          finished_cycle_ = ctx.cycle;
          return;
        }
        execute(ctx, rt);
        break;
    }
  }
}

void ScriptDriver::execute(HostContext& ctx, Runtime& rt) {
  const Instruction& ins = current();
  if (ins.op == ScriptOp::Host && micro_ == 1) {
    const uint64_t addr = bindings_.at(ins.names.at(0));
    const std::vector<uint8_t> bytes = initBytes(ins.names.at(0), ins.init, ins.bytes);
    ctx.host_mem.write(addrOffset(addr), bytes);
    finishMicroOp();
    return;
  }
  if (ins.op == ScriptOp::Check) {
    const auto read = [&](const std::string& name) { return readHostFloats(ctx, name); };
    const auto want = evalCheckExpr(ins.args.at(0), read);
    CheckResult r{ins.line, false, ""};
    if (const auto* msg = std::get_if<std::string>(&want)) {
      r.message = *msg;
    } else {
      r.passed = floatsClose(read(ins.names.at(0)), std::get<std::vector<float>>(want), &r.message);
    }
    checks_.push_back(std::move(r));
    finishMicroOp();
    return;
  }

  HostOp op = call(ctx, rt, ins);
  if (op.retry) {
    ++retry_count_;
    wait_ = std::move(op.wait);
    state_ = State::BlockedRetry;
    return;
  }
  rt.traceApi(ctx, apiName(*program_, ins), op.cost_cycles);
  pending_ = op.error;
  wait_ = std::move(op.wait);
  busy_until_ = addSaturating(ctx.cycle, op.cost_cycles);
  state_ = State::Busy;
}

HostOp ScriptDriver::call(HostContext& ctx, Runtime& rt, const Instruction& ins) {
  const auto bound = [&](const std::string& name, uint64_t missing) {
    const auto it = bindings_.find(name);
    return it == bindings_.end() ? missing : it->second;
  };
  // Missing bindings cannot occur for parsed programs; they map to invalid handles.
  const auto addr = [&](const std::string& name) { return bound(name, 0); };
  const auto stream = [&](const std::string& name) {
    if (name.empty()) return rt.defaultStream(rt.currentDevice());
    return static_cast<int>(bound(name, static_cast<uint64_t>(-1)));
  };
  const auto event = [&](const std::string& name) { return static_cast<int>(bound(name, 0)); };
  const std::string& first = ins.names.empty() ? ins.stream : ins.names[0];

  switch (ins.op) {
    case ScriptOp::Host:
    case ScriptOp::Alloc: {
      uint64_t a = 0;
      HostOp op = ins.op == ScriptOp::Host ? rt.mallocHost(ctx, ins.bytes, &a, first) : rt.malloc(ctx, ins.bytes, &a, first);
      if (!op.retry && op.error == simSuccess) bindings_[first] = a;
      return op;
    }
    case ScriptOp::Free:
      return isHostBuffer(*program_, first) ? rt.freeHost(ctx, addr(first)) : rt.free(ctx, addr(first));
    case ScriptOp::Stream:
    case ScriptOp::Event: {
      int id = 0;
      HostOp op = ins.op == ScriptOp::Stream ? rt.streamCreate(ctx, &id) : rt.eventCreate(ctx, &id);
      if (!op.retry && op.error == simSuccess) bindings_[first] = static_cast<uint64_t>(id);
      return op;
    }
    case ScriptOp::Copy:
      return rt.memcpyAsync(ctx, addr(ins.names.at(0)), addr(ins.names.at(1)), ins.bytes, stream(ins.stream));
    case ScriptOp::Memset: return rt.memsetAsync(ctx, addr(first), ins.byte_value, ins.bytes, stream(ins.stream));
    case ScriptOp::Launch: {
      std::vector<uint64_t> words;
      for (const Expr& a : ins.args) {
        if (a.kind == Expr::Kind::Name) {
          words.push_back(addr(a.text));
        } else if (a.kind == Expr::Kind::Float) {
          words.push_back(packFloat(static_cast<float>(a.f)));
        } else {
          words.push_back(static_cast<uint64_t>(a.i));
        }
      }
      const auto id = ctx.kernels.find(ins.kernel);
      return rt.launch(ctx, id ? *id : static_cast<uint32_t>(ctx.kernels.size()), ins.grid, words, stream(ins.stream));
    }
    case ScriptOp::Record: return rt.eventRecord(ctx, event(first), stream(ins.stream));
    case ScriptOp::Wait: return rt.streamWaitEvent(ctx, stream(ins.stream), event(first));
    case ScriptOp::Sync:
      if (first == "device") return rt.deviceSynchronize(ctx);
      if (isEvent(*program_, first)) return rt.eventSynchronize(ctx, event(first));
      return rt.streamSynchronize(ctx, stream(ins.stream));
    case ScriptOp::Check: break;
  }
  return {.error = simErrorInvalidValue, .cost_cycles = ctx.config.device.host_api_cycles};
}

void ScriptDriver::finishMicroOp() {
  state_ = State::Ready;
  if (++micro_ >= microOpCount(current())) {
    micro_ = 0;
    ++pc_;
  }
}

void ScriptDriver::fail(uint64_t cycle, simError_t e) {
  const Instruction& ins = current();
  error_ = ScriptError{ins.line, "line " + std::to_string(ins.line) + ": " + apiName(*program_, ins) +
                                     " failed: " + simGetErrorString(e)};
  state_ = State::Failed;
  finished_cycle_ = cycle;
}

std::vector<float> ScriptDriver::readHostFloats(const HostContext& ctx, const std::string& name) const {
  const auto sym = program_->symbols.find(name);
  const auto it = bindings_.find(name);
  if (sym == program_->symbols.end() || it == bindings_.end()) return {};
  std::vector<float> out(sym->second.bytes / sizeof(float));
  const uint64_t off = addrOffset(it->second);
  if (out.empty() || !ctx.host_mem.inBounds(off, out.size() * sizeof(float))) return {};
  ctx.host_mem.read(off, std::span<uint8_t>(reinterpret_cast<uint8_t*>(out.data()), out.size() * sizeof(float)));
  return out;
}

void ScriptDriver::hashInto(Fnv1a& h) const {
  h.add(static_cast<uint64_t>(program_->instructions.size()));
  for (const Instruction& ins : program_->instructions) {
    h.add(ins.line);
    h.addString(ins.source);
  }
  h.add(static_cast<uint8_t>(state_));
  h.add(static_cast<uint64_t>(pc_));
  h.add(micro_);
  h.add(busy_until_);
  hashWait(h, wait_);
  h.add(pending_);
  h.add(retry_count_);
  h.add(static_cast<uint64_t>(checks_.size()));
  for (const CheckResult& c : checks_) {
    h.add(c.line);
    h.add(c.passed);
    h.addString(c.message);
  }
  h.add(error_.has_value());
  if (error_) {
    h.add(error_->line);
    h.addString(error_->message);
  }
  h.add(static_cast<uint64_t>(bindings_.size()));
  for (const auto& [name, value] : bindings_) {
    h.addString(name);
    h.add(value);
  }
  h.add(finished_cycle_.has_value());
  if (finished_cycle_) h.add(*finished_cycle_);
}

}  // namespace tickrt
