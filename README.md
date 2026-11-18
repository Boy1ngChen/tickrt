<p align="center">
  <img src="assets/tickrt-logo.png" width="360" alt="TickRT: a green woodpecker peeking out of a wooden clock with a leaf-shaped pendulum">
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

The interface layers are still being built. Script parsing and static checks exist, but script execution is not yet wired up; `tickrt_cli` currently only prints usage. The GUI is a docking shell, and automatic snapshots, interactive inspection and rewind remain future work. The longer-term direction is an explorable runtime workbench that can train a small model and show how computation and communication interact across simulated GPUs. These are goals, not current features. [Implementation map and status](architecture.md).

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

To open the current GUI shell:

```bash
./build/tickrt_gui
```

For the core, CLI and tests without GUI dependencies, configure a separate build directory:

```bash
cmake -S . -B build-core -DCMAKE_BUILD_TYPE=Debug -DTICKRT_BUILD_GUI=OFF
cmake --build build-core -j
./build-core/tickrt_example_hello
ctest --test-dir build-core --output-on-failure
```

On macOS, `TICKRT_USE_ACCELERATE` defaults to `ON` to speed up CPU matrix multiplication. Set it to `OFF` at configure time to use the portable implementation. This changes the numerical backend's execution speed, not the simulated GPU timing formula. [Backend selection](kernels/registry.cpp), [timing model](sim/timing.cpp).

## Run the tests

```bash
ctest --test-dir build --output-on-failure
```

Debug builds enable AddressSanitizer and UndefinedBehaviorSanitizer. The suite checks numerical results, data visibility, queue and event ordering, overlap, allocator behavior, stepping versus event skipping, restored state, script parsing and trace export. The default build also runs the hello example and a GUI smoke test that opens the existing shell. [Test targets](CMakeLists.txt), [test sources](tests/).

## Read further

- [Architecture](architecture.md): the full data path, design rationale, state ownership and implemented/planned boundaries.
- [Hello](examples/hello.cpp): a complete copy, compute and readback program.
- [C API](runtime/sim_runtime.h): the interface used by host programs.

The woodland clock and its woodpecker mark the idea behind the name: a small machine whose work unfolds one tick at a time.
