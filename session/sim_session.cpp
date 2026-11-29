#include "session/sim_session.h"

#include <utility>
#include <variant>

#include "kernels/registry.h"

namespace tickrt {

SimSession::SimSession(MachineConfig cfg) : machine_(cfg) {
  snapshots_.reset(machine_);
}

std::optional<ScriptError> SimSession::loadScript(std::string source) {
  auto parsed = parseScript(source, KernelRegistry::builtin());
  if (auto* error = std::get_if<ScriptError>(&parsed)) return std::move(*error);
  program_ = std::make_shared<const Program>(std::move(std::get<Program>(parsed)));
  source_ = std::move(source);
  reset();
  return std::nullopt;
}

void SimSession::reset() {
  machine_ = Machine(machine_.config());
  if (program_) machine_.setDriver(std::make_unique<ScriptDriver>(program_));
  snapshots_.reset(machine_);
}

const ScriptDriver* SimSession::script() const {
  return static_cast<const ScriptDriver*>(machine_.driver());
}

}  // namespace tickrt
