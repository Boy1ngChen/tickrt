<p align="center">
  <img src="assets/tickrt-logo.svg" width="220" alt="TickRT: a minimalist woodpecker tapping a column of GPU command blocks">
</p>

<p align="center"><strong>A GPU runtime simulator, one tick at a time.</strong></p>

TickRT is a small, executable model of a GPU runtime, written in C++20. It makes the path from a host API call to a completed device operation explicit: streams submit commands, queues impose order, engines overlap work, and results become visible when the simulated clock says they are ready.

The goal is to make GPU computing something you can take apart and understand. Why did a copy overlap a kernel? Why did another stream have to wait? What happens to the numbers when a dependency is missing? TickRT gives those questions concrete state and an execution trace to investigate. Start with the [hello program](examples/hello.cpp) or explore the mechanisms in [architecture.md](architecture.md).

## What you can explore

- **Ordering and overlap:** CUDA-like streams and events, finite hardware queues, default-stream barriers, and separate compute and copy engines. More streams do not necessarily mean more parallel work.
- **Real results on a virtual clock:** kernels calculate on the CPU; the device model controls when their output becomes visible. A missing wait can therefore produce stale data, not just a suspicious timeline.
- **The host/device boundary:** explicit memory transfers, command rings, doorbells, completion fences and interrupts connect the runtime to the simulated hardware.
- **Reproducible execution:** deterministic stepping, jumps to the next event, and state save/restore hooks provide the foundation for inspecting and replaying a run.

TickRT models ordering, overlap and resource limits. Its timing model is deliberately simplified: it does not simulate individual GPU instructions, warps or caches, and it is not a calibrated predictor of a particular GPU's performance. The numerical work runs on the CPU, so the example does not require a physical GPU or CUDA toolkit. See the [architecture](architecture.md) for the model's boundaries and supporting tests.

## Current state and direction

The working core includes the runtime and C API, simulated host/device memory, command processing, compute and copy engines, streams/events, numerical kernels, and Chrome Trace/Perfetto JSON export through a library function. The direct C++ [hello example](examples/hello.cpp) uploads input, runs ReLU, downloads the result and compares it with a CPU reference.

Phase 1 runs single-GPU inference scripts in the CLI and GUI. In the GUI you can step by cycle, event or script line, rewind, and compare copy and compute activity in the Timeline. Training and multi-GPU communication are longer-term goals. [Implementation map and status](architecture.md).

## Build and run

The locally exercised development environment is macOS with Apple Clang. You need a C++20 compiler, **CMake 3.24 or newer**, and Git. The default build includes a GLFW/OpenGL GUI and needs a graphical session to run it. CMake downloads dependencies from GitHub at pinned versions on the first configure, so that step needs network access. [Build options](CMakeLists.txt), [dependency versions](cmake/Dependencies.cmake).

```bash
git clone https://github.com/Boy1ngChen/tickrt.git
cd tickrt

cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build -j
./build/tickrt_example_hello
```

On success, the example prints:

```text
hello: relu of 1024 floats matches the reference
```

The [example source](examples/hello.cpp) is the best starting point for writing a program against the C API. Its buffers are simulated addresses: use `simHostWrite` and `simHostRead` to move data between ordinary C++ memory and simulated host memory, and synchronize device work before reading its result.

For the core, CLI and tests without GUI dependencies, configure a separate build directory:

```bash
cmake -S . -B build-core -DCMAKE_BUILD_TYPE=Debug -DTICKRT_BUILD_GUI=OFF
cmake --build build-core -j
./build-core/tickrt_example_hello
ctest --test-dir build-core --output-on-failure
```

On macOS, `TICKRT_USE_ACCELERATE` defaults to `ON` to speed up CPU matrix multiplication. Set it to `OFF` at configure time to use the portable implementation. This changes the numerical backend's execution speed, not the simulated GPU timing formula. [Backend selection](kernels/registry.cpp), [timing model](sim/timing.cpp).

### Run a script

Start the GUI with `./build/tickrt_gui` and select an example, or pass a file to start running it immediately.

```bash
./build/tickrt_gui --script examples/two_streams.tks
```

Use **Run** or **Pause** for continuous execution, **Step** for one cycle, and **Next event** or **Next line** to skip ahead. **Step back** and **Prev event** rewind, and **Reset** returns to the start. Follow the highlighted line in **Script** and watch its commands move through **Datapath**. **Streams**, **Registers** and **Device memory** show the state at that cycle. **Timeline** shows when engines overlap, and **Log** lists recent events.

The CLI accepts `./build/tickrt_cli run FILE [--trace OUT]`. It prints each check and the final simulated cycle. Exit code `0` means the run and its checks passed, `1` means a failed check or runtime error, and `2` means a usage, file or parse error. [CLI](cli/main.cpp).

```bash
./build/tickrt_cli run examples/two_streams.tks --trace build/two_streams.json
```

At [ui.perfetto.dev](https://ui.perfetto.dev), choose **Open trace file** and select `build/two_streams.json`. Under `gpu0`, compare the first `relu` on `compute` with the overlapping host-to-device copy on `dma0`. [Perfetto viewer guide](https://perfetto.dev/docs/visualization/perfetto-ui).

## Examples

| Script | What to look for |
| --- | --- |
| [hello.tks](examples/hello.tks) | Upload, ReLU and download execute in order on the default stream. |
| [two_streams.tks](examples/two_streams.tks) | One batch's ReLU overlaps the other batch's upload. |
| [mlp_inference.tks](examples/mlp_inference.tks) | Two streams coordinate weight and input uploads for an eight-input batch through a 784 → 128 → 10 network. |
| [bug_missing_sync.tks](examples/bug_missing_sync.tks) | The check intentionally fails because the host reads zeros before the download finishes. |
| [bug_missing_wait.tks](examples/bug_missing_wait.tks) | The check intentionally fails because the kernel reads zeros before the other stream's upload finishes. |
| [false_dependency.tks](examples/false_dependency.tks) | Independent work on the first and fifth streams runs in order because they share a hardware queue. |

## Script syntax

Write one statement per line. `#` starts a comment. Declare names before use. Brackets below mark optional arguments. Omitting a stream selects `default`. Buffer sizes are in bytes and accept products such as `8*784*4`. [Script parser](script/parser.cpp), [C++ equivalents](script/cpp_equivalent.cpp).

| Statement | What it does | Runtime call |
| --- | --- | --- |
| `host N, BYTES[, INIT]` | Allocate pinned host memory. Use `zero` (default), `rand` for reproducible random floats, or `seq` for 0, 1, 2, … | `simMallocHost` |
| `alloc N, BYTES` | Allocate device memory. | `simMalloc` |
| `free N` | Release a device or host buffer. | `simFree` or `simFreeHost` |
| `stream S` | Create a stream. | `simStreamCreate` |
| `event E` | Create an event. | `simEventCreate` |
| `copy D <- S[, STREAM]` | Copy the full source into the destination. Buffer locations determine direction. | `simMemcpyAsync` |
| `memset N, BYTE[, STREAM]` | Fill a device buffer with one repeated byte (0–255). | `simMemsetAsync` |
| `launch K(ARGS)[, STREAM][, grid=G]` | Launch a kernel with buffer names, integers or decimal floats. Each kernel supplies its default grid. | `simLaunchKernel` |
| `record E[, STREAM]` | Signal the event after earlier work in the stream finishes. | `simEventRecord` |
| `wait STREAM, E` | Hold later work in the stream until the recorded event completes. | `simStreamWaitEvent` |
| `sync TARGET` | Wait on the host for a stream, an event or `device`. | `simStreamSynchronize`, `simEventSynchronize` or `simDeviceSynchronize` |
| `check H == EXPR` | Compare floats in host buffer H with a reference expression at the current cycle. | Host-side check |

A reference expression can be another host buffer or a nested call to `relu_ref(x)`, `add_ref(a, b)`, `bias_add_ref(x, b, rows, cols)`, `matmul_ref(a, b, M, N, K)` or `softmax_ref(x, rows, cols)`. For example, `check yh == relu_ref(xh)` compares a downloaded result with ReLU applied to the original host input. [Reference checks](script/check.cpp).

## Run the tests

```bash
ctest --test-dir build --output-on-failure
```

Debug builds enable AddressSanitizer and UndefinedBehaviorSanitizer. The suite checks numerical results, data visibility, queue and event ordering, overlap, allocator behavior, stepping versus event skipping, restored state, script parsing and execution, and trace export. The default build also runs the hello example and a GUI smoke test. [Test targets](CMakeLists.txt), [test sources](tests/).

## Read further

- [Architecture](architecture.md): the full data path, design rationale, state ownership and implemented/planned boundaries.
- [Hello](examples/hello.cpp): a complete copy, compute and readback program.
- [C API](runtime/sim_runtime.h): the interface used by host programs.

The woodpecker and its column of command blocks mark the idea behind the name: a small machine whose work advances one tick at a time.
