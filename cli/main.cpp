#include <cstdio>

int main() {
  std::fputs("usage: tickrt_cli run <script.tks> [--trace out.json]\n", stderr);
  return 2;
}
