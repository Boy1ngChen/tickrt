#include "script/run.h"

#include <filesystem>
#include <fstream>
#include <memory>
#include <iterator>
#include <string>
#include <utility>
#include <variant>

#include "kernels/registry.h"
#include "runtime/sim_runtime.h"
#include "script/driver.h"
#include "sim/host_driver.h"
#include "sim/machine.h"

namespace tickrt {

std::optional<std::string> readScriptFile(const std::string& path) {
  std::error_code ec;
  if (!std::filesystem::is_regular_file(path, ec)) return std::nullopt;
  std::ifstream in(path, std::ios::binary);
  if (!in) return std::nullopt;
  std::string out{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  if (in.bad()) return std::nullopt;
  return out;
}

RunResult runScript(std::string_view source, const MachineConfig& cfg) {
  RunResult r;
  auto parsed = parseScript(source, KernelRegistry::builtin());
  if (auto* e = std::get_if<ScriptError>(&parsed)) {
    r.error = std::move(*e);
    return r;
  }
  Machine m(cfg);
  m.setDriver(std::make_unique<ScriptDriver>(std::make_shared<const Program>(std::move(std::get<Program>(parsed)))));
  const auto& d = static_cast<const ScriptDriver&>(*m.driver());
  const auto done = [&] { return d.status() == HostStatus::Finished || d.status() == HostStatus::Failed; };
  while (!done()) {
    if (!m.advanceToNextEvent()) break;
  }
  r.checks = d.checks();
  r.error = d.error();
  r.final_cycle = d.finishedCycle().value_or(m.cycle());
  r.hung = !done() && d.status() == HostStatus::Blocked;
  if (r.hung && !r.error) {
    const int line = d.currentLine().value_or(0);
    r.error = ScriptError{line, "line " + std::to_string(line) + ": " + apiName(d.program(), d.program().instructions[d.pc()]) +
                                    " failed: " + simGetErrorString(simErrorHang)};
  }
  r.trace = m.trace();
  return r;
}

}  // namespace tickrt
