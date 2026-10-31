#include <string>

#include "script/program.h"

namespace tickrt {

namespace {

std::string streamArg(const std::string& stream) { return stream.empty() ? "nullptr" : stream; }

bool isHost(const Program& p, const std::string& name) {
  const auto it = p.symbols.find(name);
  return it != p.symbols.end() && it->second.kind == Symbol::Kind::HostBuffer;
}

// simMemcpyKind has no host-to-host value; such a copy is written with simMemcpyDefault and the
// runtime rejects the direction it infers.
const char* copyKind(bool dst_host, bool src_host) {
  if (src_host) return dst_host ? "simMemcpyDefault" : "simMemcpyHostToDevice";
  return dst_host ? "simMemcpyDeviceToHost" : "simMemcpyDeviceToDevice";
}

}  // namespace

std::string cppEquivalent(const Program& p, const Instruction& ins) {
  const std::string first = ins.names.empty() ? std::string() : ins.names[0];
  const std::string bytes = std::to_string(ins.bytes);
  switch (ins.op) {
    case ScriptOp::Host: return "simMallocHost(&" + first + ", " + bytes + ");";
    case ScriptOp::Alloc: return "simMalloc(&" + first + ", " + bytes + ");";
    case ScriptOp::Free: return (isHost(p, first) ? "simFreeHost(" : "simFree(") + first + ");";
    case ScriptOp::Stream: return "simStreamCreate(&" + first + ");";
    case ScriptOp::Event: return "simEventCreate(&" + first + ");";
    case ScriptOp::Copy: {
      const std::string src = ins.names.size() > 1 ? ins.names[1] : std::string();
      return "simMemcpyAsync(" + first + ", " + src + ", " + bytes + ", " + copyKind(isHost(p, first), isHost(p, src)) +
             ", " + streamArg(ins.stream) + ");";
    }
    case ScriptOp::Memset:
      return "simMemsetAsync(" + first + ", " + std::to_string(ins.byte_value) + ", " + bytes + ", " +
             streamArg(ins.stream) + ");";
    case ScriptOp::Launch: {
      std::string out = "simLaunchKernel(k_" + ins.kernel + ", {" + std::to_string(ins.grid) + ", 1, 1}, ";
      out += ins.args.empty() ? "nullptr" : "args";
      out += ", " + std::to_string(ins.args.size()) + ", " + streamArg(ins.stream) + ");";
      if (!ins.args.empty()) {
        out += "  // args: ";
        for (size_t i = 0; i < ins.args.size(); ++i) out += (i ? ", " : "") + ins.args[i].text;
      }
      return out;
    }
    case ScriptOp::Record: return "simEventRecord(" + first + ", " + streamArg(ins.stream) + ");";
    case ScriptOp::Wait: return "simStreamWaitEvent(" + streamArg(ins.stream) + ", " + first + ");";
    case ScriptOp::Sync: {
      if (first == "device") return "simDeviceSynchronize();";
      const auto it = p.symbols.find(first);
      if (it != p.symbols.end() && it->second.kind == Symbol::Kind::Event) return "simEventSynchronize(" + first + ");";
      return "simStreamSynchronize(" + streamArg(ins.stream) + ");";
    }
    case ScriptOp::Check: return "// check: " + first + " matches the reference";
  }
  return "";
}

}  // namespace tickrt
