#include <cstdio>
#include <exception>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>

#include "script/run.h"
#include "sim/config.h"
#include "trace/chrome_export.h"

namespace {

int usage() {
  std::fputs("usage: tickrt_cli run <script.tks> [--trace out.json]\n", stderr);
  return 2;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3 || std::string_view(argv[1]) != "run") return usage();
  std::optional<std::string> file, trace_out;
  for (int i = 2; i < argc; ++i) {
    const std::string_view a = argv[i];
    if (a == "--trace") {
      if (i + 1 >= argc || trace_out) return usage();
      trace_out = argv[++i];
    } else if (!a.empty() && a.front() == '-') {
      return usage();
    } else {
      if (file) return usage();
      file = std::string(a);
    }
  }
  if (!file) return usage();

  std::ifstream in(*file, std::ios::binary);
  if (!in) {
    std::fprintf(stderr, "cannot read %s\n", file->c_str());
    return 2;
  }
  std::stringstream ss;
  ss << in.rdbuf();

  const tickrt::MachineConfig cfg;
  tickrt::RunResult r;
  try {
    r = tickrt::runScript(ss.str(), cfg);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 2;
  }
  // A parse error runs nothing; a runtime error always leaves at least the failed call's HostApi event.
  if (r.error && r.trace.size() == 0) {
    std::fprintf(stderr, "%s:%d: %s\n", file->c_str(), r.error->line, r.error->message.c_str());
    return 2;
  }

  bool ok = !r.error;
  for (const auto& c : r.checks) {
    if (c.passed) {
      std::printf("line %d: pass\n", c.line);
    } else {
      std::printf("line %d: FAIL: %s\n", c.line, c.message.c_str());
      ok = false;
    }
  }
  if (r.error) std::printf("%s\n", r.error->message.c_str());
  std::printf("finished at cycle %llu\n", static_cast<unsigned long long>(r.final_cycle));

  if (trace_out) {
    std::ofstream out(*trace_out, std::ios::binary);
    out << tickrt::toChromeTraceJson(r.trace, cfg.device.clock_ghz);
    if (!out) {
      std::fprintf(stderr, "cannot write %s\n", trace_out->c_str());
      return 2;
    }
  }
  return ok ? 0 : 1;
}
