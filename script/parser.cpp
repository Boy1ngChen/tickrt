#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "kernels/registry.h"
#include "script/program.h"

namespace tickrt {

namespace {

// Thrown inside the parser for the line being parsed; parseScript turns it into a ScriptError.
struct LineError {
  std::string message;
};

[[noreturn]] void fail(std::string message) { throw LineError{std::move(message)}; }

enum class Tok : uint8_t { Ident, Int, Float, Comma, LParen, RParen, Star, Arrow, EqEq, Assign, End };

struct Token {
  Tok kind = Tok::End;
  std::string text;
};

bool isSpace(char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\v' || c == '\f'; }
bool isDigit(char c) { return c >= '0' && c <= '9'; }
bool isIdentStart(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'; }
bool isIdentChar(char c) { return isIdentStart(c) || isDigit(c); }

std::string_view trim(std::string_view s) {
  while (!s.empty() && isSpace(s.front())) s.remove_prefix(1);
  while (!s.empty() && isSpace(s.back())) s.remove_suffix(1);
  return s;
}

std::vector<Token> tokenize(std::string_view s) {
  std::vector<Token> out;
  size_t i = 0;
  auto add = [&](Tok kind, size_t len) {
    out.push_back({kind, std::string(s.substr(i, len))});
    i += len;
  };
  while (i < s.size()) {
    const char c = s[i];
    if (isSpace(c)) {
      ++i;
    } else if (isIdentStart(c)) {
      size_t j = i + 1;
      while (j < s.size() && isIdentChar(s[j])) ++j;
      add(Tok::Ident, j - i);
    } else if (isDigit(c) || (c == '-' && i + 1 < s.size() && isDigit(s[i + 1]))) {
      // [-]digits[.digits*[(e|E)[+|-]digits]]; a decimal point makes it a float.
      size_t j = i + 1;
      while (j < s.size() && isDigit(s[j])) ++j;
      bool is_float = false;
      if (j < s.size() && s[j] == '.') {
        is_float = true;
        ++j;
        while (j < s.size() && isDigit(s[j])) ++j;
        if (j < s.size() && (s[j] == 'e' || s[j] == 'E')) {
          size_t k = j + 1;
          if (k < s.size() && (s[k] == '+' || s[k] == '-')) ++k;
          if (k < s.size() && isDigit(s[k])) {
            while (k < s.size() && isDigit(s[k])) ++k;
            j = k;
          }
        }
      }
      add(is_float ? Tok::Float : Tok::Int, j - i);
    } else if (c == ',') {
      add(Tok::Comma, 1);
    } else if (c == '(') {
      add(Tok::LParen, 1);
    } else if (c == ')') {
      add(Tok::RParen, 1);
    } else if (c == '*') {
      add(Tok::Star, 1);
    } else if (c == '<' && i + 1 < s.size() && s[i + 1] == '-') {
      add(Tok::Arrow, 2);
    } else if (c == '=' && i + 1 < s.size() && s[i + 1] == '=') {
      add(Tok::EqEq, 2);
    } else if (c == '=') {
      add(Tok::Assign, 1);
    } else {
      // Report the whole UTF-8 sequence, not a lone lead byte.
      size_t j = i + 1;
      while (j < s.size() && (static_cast<unsigned char>(s[j]) & 0xC0) == 0x80) ++j;
      fail("unexpected character: " + std::string(s.substr(i, j - i)));
    }
  }
  out.push_back({Tok::End, ""});
  return out;
}

// Decimal digits to uint64; nullopt on overflow.
std::optional<uint64_t> parseUnsigned(std::string_view digits) {
  uint64_t v = 0;
  for (char c : digits) {
    if (__builtin_mul_overflow(v, uint64_t{10}, &v)) return std::nullopt;
    if (__builtin_add_overflow(v, static_cast<uint64_t>(c - '0'), &v)) return std::nullopt;
  }
  return v;
}

uint64_t mulChecked(uint64_t a, uint64_t b) {
  uint64_t r = 0;
  if (__builtin_mul_overflow(a, b, &r)) fail("size overflow");
  return r;
}

// A float count whose byte size does not fit in 64 bits is an overflow too.
uint64_t floatsChecked(uint64_t n) {
  static_cast<void>(mulChecked(n, sizeof(float)));
  return n;
}

const char* kindNoun(Symbol::Kind k) {
  switch (k) {
    case Symbol::Kind::HostBuffer: return "a host buffer";
    case Symbol::Kind::DeviceBuffer: return "a device buffer";
    case Symbol::Kind::Stream: return "a stream";
    case Symbol::Kind::Event: return "an event";
  }
  return "a name";
}

std::string describe(const Token& t) { return t.kind == Tok::End ? "end of line" : "'" + t.text + "'"; }

// Reference functions usable in a check expression: tensor parameters first, then dimensions.
struct RefFunc {
  std::string_view name;
  std::vector<std::string_view> tensors;
  std::vector<std::string_view> dims;
};

const std::array<RefFunc, 5>& refFuncs() {
  static const std::array<RefFunc, 5> funcs = {{
      {"relu_ref", {"x"}, {}},
      {"add_ref", {"a", "b"}, {}},
      {"bias_add_ref", {"x", "b"}, {"rows", "cols"}},
      {"matmul_ref", {"a", "b"}, {"M", "N", "K"}},
      {"softmax_ref", {"x"}, {"rows", "cols"}},
  }};
  return funcs;
}

class LineParser {
 public:
  LineParser(std::vector<Token> tokens, Program& program, const KernelRegistry& kernels, int line)
      : toks_(std::move(tokens)), prog_(program), kernels_(kernels), line_(line) {}

  void parse(Instruction& ins) {
    const Token& head = next();
    const std::string& kw = head.text;
    if (head.kind != Tok::Ident) fail("unknown statement: " + head.text);
    if (kw == "host") {
      parseHost(ins);
    } else if (kw == "alloc") {
      ins.op = ScriptOp::Alloc;
      const std::string n = declName();
      expect(Tok::Comma, "','");
      ins.bytes = sizeExpr();
      declare(n, Symbol::Kind::DeviceBuffer, ins.bytes);
      ins.names = {n};
    } else if (kw == "free") {
      ins.op = ScriptOp::Free;
      ins.names = {buffer().first};
    } else if (kw == "stream" || kw == "event") {
      ins.op = kw == "stream" ? ScriptOp::Stream : ScriptOp::Event;
      const std::string n = declName();
      declare(n, kw == "stream" ? Symbol::Kind::Stream : Symbol::Kind::Event, 0);
      ins.names = {n};
    } else if (kw == "copy") {
      parseCopy(ins);
    } else if (kw == "memset") {
      parseMemset(ins);
    } else if (kw == "launch") {
      parseLaunch(ins);
    } else if (kw == "record") {
      ins.op = ScriptOp::Record;
      ins.names = {resolve(name(), {Symbol::Kind::Event}, "an event").first};
      if (accept(Tok::Comma)) ins.stream = stream();
    } else if (kw == "wait") {
      ins.op = ScriptOp::Wait;
      ins.stream = stream();
      expect(Tok::Comma, "','");
      ins.names = {resolve(name(), {Symbol::Kind::Event}, "an event").first};
    } else if (kw == "sync") {
      parseSync(ins);
    } else if (kw == "check") {
      parseCheck(ins);
    } else {
      fail("unknown statement: " + kw);
    }
    if (peek().kind != Tok::End) fail("unexpected " + describe(peek()));
  }

 private:
  const Token& peek(size_t ahead = 0) const { return toks_[std::min(pos_ + ahead, toks_.size() - 1)]; }
  const Token& next() {
    const Token& t = peek();
    if (pos_ < toks_.size() - 1) ++pos_;
    return t;
  }
  bool accept(Tok k) {
    if (peek().kind != k) return false;
    next();
    return true;
  }
  const Token& expect(Tok k, std::string_view what) {
    if (peek().kind != k) fail("expected " + std::string(what) + ", got " + describe(peek()));
    return next();
  }
  std::string name() { return expect(Tok::Ident, "a name").text; }

  static bool reserved(std::string_view n) { return n == "default" || n == "device"; }

  std::string declName() {
    std::string n = name();
    if (reserved(n)) fail("reserved name: " + n);
    if (prog_.symbols.contains(n)) fail("redeclared: " + n);
    return n;
  }

  void declare(const std::string& n, Symbol::Kind kind, uint64_t bytes) {
    prog_.symbols.emplace(n, Symbol{kind, bytes, line_});
  }

  std::pair<std::string, const Symbol*> resolve(const std::string& n, std::initializer_list<Symbol::Kind> kinds,
                                                std::string_view expected) const {
    const auto it = prog_.symbols.find(n);
    if (it == prog_.symbols.end()) fail("undefined name: " + n);
    for (Symbol::Kind k : kinds) {
      if (it->second.kind == k) return {n, &it->second};
    }
    fail(n + " is " + kindNoun(it->second.kind) + ", expected " + std::string(expected));
  }

  std::pair<std::string, const Symbol*> resolveBuffer(const std::string& n) const {
    return resolve(n, {Symbol::Kind::HostBuffer, Symbol::Kind::DeviceBuffer}, "a buffer");
  }
  std::pair<std::string, const Symbol*> buffer() { return resolveBuffer(name()); }

  // A stream reference; "default" is the default stream, returned as "".
  std::string stream() {
    const std::string n = name();
    if (n == "default") return "";
    return resolve(n, {Symbol::Kind::Stream}, "a stream").first;
  }

  // An integer literal that must be positive; overflow and zero are errors.
  uint64_t positiveLiteral() {
    const Token& t = peek();
    if (t.kind != Tok::Int || t.text.front() == '-') fail("expected a positive integer");
    next();
    const auto v = parseUnsigned(t.text);
    if (!v) fail("size overflow");
    if (*v == 0) fail("expected a positive integer");
    return *v;
  }

  // BYTES: a product of positive integer literals.
  uint64_t sizeExpr() {
    uint64_t v = positiveLiteral();
    while (accept(Tok::Star)) v = mulChecked(v, positiveLiteral());
    return v;
  }

  void parseHost(Instruction& ins) {
    ins.op = ScriptOp::Host;
    const std::string n = declName();
    expect(Tok::Comma, "','");
    ins.bytes = sizeExpr();
    ins.init = "zero";
    if (accept(Tok::Comma)) {
      const Token& t = next();
      if (t.kind == Tok::End) fail("expected an init (zero, rand or seq)");
      if (t.kind != Tok::Ident || (t.text != "zero" && t.text != "rand" && t.text != "seq")) {
        fail("unknown init: " + t.text);
      }
      ins.init = t.text;
    }
    declare(n, Symbol::Kind::HostBuffer, ins.bytes);
    ins.names = {n};
  }

  void parseCopy(Instruction& ins) {
    ins.op = ScriptOp::Copy;
    const std::string dst_name = name();
    expect(Tok::Arrow, "'<-'");
    const std::string src_name = name();
    // The source is resolved first: its size is the copy size.
    const auto src = resolveBuffer(src_name);
    const auto dst = resolveBuffer(dst_name);
    if (dst.second->bytes < src.second->bytes) {
      fail("size mismatch: " + dst_name + " is " + std::to_string(dst.second->bytes) + " bytes, " + src_name + " is " +
           std::to_string(src.second->bytes) + " bytes");
    }
    if (accept(Tok::Comma)) ins.stream = stream();
    ins.names = {dst_name, src_name};
    ins.bytes = src.second->bytes;
  }

  void parseMemset(Instruction& ins) {
    ins.op = ScriptOp::Memset;
    const auto buf = buffer();
    expect(Tok::Comma, "','");
    const Token& t = peek();
    const auto v = t.kind == Tok::Int && t.text.front() != '-' ? parseUnsigned(t.text) : std::nullopt;
    if (!v || *v > 255) fail("expected a byte value (0-255)");
    next();
    if (accept(Tok::Comma)) ins.stream = stream();
    ins.names = {buf.first};
    ins.bytes = buf.second->bytes;
    ins.byte_value = static_cast<uint8_t>(*v);
  }

  static Expr intExpr(const Token& t) {
    const bool neg = t.text.front() == '-';
    const auto mag = parseUnsigned(std::string_view(t.text).substr(neg ? 1 : 0));
    constexpr uint64_t kMaxPos = static_cast<uint64_t>(INT64_MAX);
    if (!mag || *mag > kMaxPos + (neg ? 1 : 0)) fail("integer out of range: " + t.text);
    Expr e{Expr::Kind::Int, t.text, 0, 0, {}};
    e.i = neg ? static_cast<int64_t>(0 - *mag) : static_cast<int64_t>(*mag);
    return e;
  }

  static Expr floatExpr(const Token& t) {
    return Expr{Expr::Kind::Float, t.text, 0, std::strtod(t.text.c_str(), nullptr), {}};
  }

  void parseLaunch(Instruction& ins) {
    ins.op = ScriptOp::Launch;
    const std::string k = name();
    const auto id = kernels_.find(k);
    if (!id) fail("unknown kernel: " + k);
    const KernelDesc& desc = kernels_.at(*id);
    expect(Tok::LParen, "'('");
    if (peek().kind != Tok::RParen) {
      do {
        const Token& t = next();
        if (t.kind == Tok::Ident) {
          ins.args.push_back(Expr{Expr::Kind::Name, resolveBuffer(t.text).first, 0, 0, {}});
        } else if (t.kind == Tok::Int) {
          ins.args.push_back(intExpr(t));
        } else if (t.kind == Tok::Float) {
          ins.args.push_back(floatExpr(t));
        } else {
          fail("expected a kernel argument, got " + describe(t));
        }
      } while (accept(Tok::Comma));
    }
    expect(Tok::RParen, "')'");
    if (ins.args.size() != desc.arg_names.size()) {
      fail("argument count mismatch: " + k + " takes " + std::to_string(desc.arg_names.size()) + ", got " +
           std::to_string(ins.args.size()));
    }
    ins.kernel = k;

    std::optional<uint32_t> grid;
    bool have_stream = false;
    while (accept(Tok::Comma)) {
      if (!grid && peek().kind == Tok::Ident && peek().text == "grid" && peek(1).kind == Tok::Assign) {
        next();
        next();
        const uint64_t g = positiveLiteral();
        if (g > UINT32_MAX) fail("size overflow");
        grid = static_cast<uint32_t>(g);
      } else if (!grid && !have_stream) {
        ins.stream = stream();
        have_stream = true;
      } else {
        fail("unexpected " + describe(peek()));
      }
    }
    if (grid) {
      ins.grid = *grid;
    } else {
      // Buffer addresses are unknown before execution; default grids depend only on the size arguments.
      std::vector<uint64_t> words;
      for (const Expr& a : ins.args) {
        if (a.kind == Expr::Kind::Int) {
          words.push_back(static_cast<uint64_t>(a.i));
        } else if (a.kind == Expr::Kind::Float) {
          words.push_back(packFloat(static_cast<float>(a.f)));
        } else {
          words.push_back(0);
        }
      }
      ins.grid = desc.default_grid(words);
    }
  }

  void parseSync(Instruction& ins) {
    ins.op = ScriptOp::Sync;
    const std::string n = name();
    if (n != "device" && n != "default") {
      const auto sym = resolve(n, {Symbol::Kind::Stream, Symbol::Kind::Event}, "a stream or an event");
      if (sym.second->kind == Symbol::Kind::Stream) ins.stream = n;
    }
    ins.names = {n};
  }

  // Check expressions: parsed first, then given a static float count.
  Expr expr() {
    const Token& t = next();
    if (t.kind == Tok::Ident && peek().kind == Tok::LParen) {
      next();
      Expr call{Expr::Kind::Call, t.text, 0, 0, {}};
      if (peek().kind != Tok::RParen) {
        do {
          call.args.push_back(expr());
        } while (accept(Tok::Comma));
      }
      expect(Tok::RParen, "')'");
      return call;
    }
    if (t.kind == Tok::Ident) return Expr{Expr::Kind::Name, t.text, 0, 0, {}};
    if (t.kind == Tok::Int) return intExpr(t);
    if (t.kind == Tok::Float) return floatExpr(t);
    fail("expected a host buffer or reference call");
  }

  uint64_t hostFloats(const std::string& n) const {
    const Symbol* s = resolve(n, {Symbol::Kind::HostBuffer}, "a host buffer").second;
    if (s->bytes % sizeof(float) != 0) {
      fail("size mismatch: " + n + " is " + std::to_string(s->bytes) + " bytes, not a multiple of 4");
    }
    return s->bytes / sizeof(float);
  }

  static uint64_t dim(const Expr& e) {
    if (e.kind != Expr::Kind::Int || e.i <= 0) fail("expected a positive integer");
    return static_cast<uint64_t>(e.i);
  }

  static void expectCount(std::string_view fn, std::string_view param, uint64_t got, std::string_view formula,
                          uint64_t want) {
    if (got == want) return;
    std::string msg = "size mismatch: " + std::string(fn) + " " + std::string(param) + " has " + std::to_string(got) +
                      " floats, expected ";
    if (!formula.empty()) msg += std::string(formula) + " = ";
    fail(msg + std::to_string(want));
  }

  // The number of floats an expression yields; every size relation is checked here.
  uint64_t count(const Expr& e) const {
    if (e.kind == Expr::Kind::Name) return hostFloats(e.text);
    if (e.kind != Expr::Kind::Call) fail("expected a host buffer or reference call");

    const RefFunc* f = nullptr;
    for (const RefFunc& r : refFuncs()) {
      if (r.name == e.text) f = &r;
    }
    if (!f) fail("unknown reference function: " + e.text);
    const size_t arity = f->tensors.size() + f->dims.size();
    if (e.args.size() != arity) {
      fail("reference argument count mismatch: " + e.text + " takes " + std::to_string(arity) + ", got " +
           std::to_string(e.args.size()));
    }
    std::vector<uint64_t> t, d;
    for (size_t i = 0; i < f->tensors.size(); ++i) t.push_back(count(e.args[i]));
    for (size_t i = f->tensors.size(); i < arity; ++i) d.push_back(dim(e.args[i]));

    const std::string_view fn = f->name;
    if (fn == "relu_ref") return t[0];
    if (fn == "add_ref") {
      expectCount(fn, "b", t[1], "", t[0]);
      return t[0];
    }
    if (fn == "bias_add_ref") {
      const uint64_t elems = floatsChecked(mulChecked(d[0], d[1]));
      expectCount(fn, "x", t[0], "rows*cols", elems);
      expectCount(fn, "b", t[1], "cols", d[1]);
      return elems;
    }
    if (fn == "matmul_ref") {
      // All products first, so an overflow is reported even when a size also mismatches.
      const uint64_t M = d[0], N = d[1], K = d[2];
      const uint64_t mk = floatsChecked(mulChecked(M, K));
      const uint64_t kn = floatsChecked(mulChecked(K, N));
      const uint64_t mn = floatsChecked(mulChecked(M, N));
      expectCount(fn, "a", t[0], "M*K", mk);
      expectCount(fn, "b", t[1], "K*N", kn);
      return mn;
    }
    // softmax_ref
    const uint64_t elems = floatsChecked(mulChecked(d[0], d[1]));
    expectCount(fn, "x", t[0], "rows*cols", elems);
    return elems;
  }

  void parseCheck(Instruction& ins) {
    ins.op = ScriptOp::Check;
    const std::string h = name();
    expect(Tok::EqEq, "'=='");
    Expr rhs = expr();
    if (peek().kind != Tok::End) fail("unexpected " + describe(peek()));
    const uint64_t lhs_count = hostFloats(h);
    const uint64_t rhs_count = count(rhs);
    if (lhs_count != rhs_count) {
      fail("size mismatch: check " + h + " has " + std::to_string(lhs_count) + " floats, expression has " +
           std::to_string(rhs_count));
    }
    ins.names = {h};
    ins.args.push_back(std::move(rhs));
  }

  std::vector<Token> toks_;
  size_t pos_ = 0;
  Program& prog_;
  const KernelRegistry& kernels_;
  int line_;
};

}  // namespace

std::variant<Program, ScriptError> parseScript(std::string_view source, const KernelRegistry& kernels) {
  Program program;
  int line = 0;
  size_t start = 0;
  while (start <= source.size()) {
    const size_t nl = source.find('\n', start);
    const size_t end = nl == std::string_view::npos ? source.size() : nl;
    std::string_view text = source.substr(start, end - start);
    start = end + 1;
    ++line;

    if (const size_t hash = text.find('#'); hash != std::string_view::npos) text = text.substr(0, hash);
    text = trim(text);
    if (text.empty()) continue;

    Instruction ins;
    ins.line = line;
    ins.source = std::string(text);
    try {
      LineParser(tokenize(text), program, kernels, line).parse(ins);
    } catch (const LineError& e) {
      return ScriptError{line, e.message};
    }
    program.instructions.push_back(std::move(ins));
  }
  return program;
}

}  // namespace tickrt
