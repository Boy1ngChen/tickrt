# TickRT architecture

TickRT is a C++20 GPU runtime simulator for studying CUDA-like host/device interactions. Kernels compute on the CPU while a virtual clock models device execution time; the Dear ImGui frontend uses GLFW and OpenGL. The core library stays independent of the GUI. Sources: [device execution](sim/device.cpp), [timing](sim/timing.cpp), [build targets](CMakeLists.txt).

## Layers, bottom to top

`sim/hw → kernels → runtime → trace → script → session → gui` describes responsibilities; trace records events across the simulator and runtime.

| Layer | Responsibility and current boundary | Source |
|---|---|---|
| `sim/`, `hw/` | Virtual clock, devices, paged memory, command processors, compute/DMA engines, command packets and registers. | [Machine](sim/machine.cpp), [Device](sim/device.cpp), [packets](hw/packet.h) |
| `kernels/` | Built-in kernel descriptors, CPU computations and operation-cost estimates. | [registry](kernels/registry.cpp) |
| `runtime/` | C API, allocations, streams, events, command submission and completion/error queries. | [C API](runtime/sim_runtime.cpp), [runtime](runtime/runtime.cpp) |
| `trace/` | Ordered event log, hashing, truncation and Chrome Trace/Perfetto JSON export. | [log](trace/trace.cpp), [exporter](trace/chrome_export.cpp) |
| `script/` | Parsing, static checks and equivalent C++ text. Script execution is not implemented in this checkout. | [parser](script/parser.cpp), [C++ text](script/cpp_equivalent.cpp), [CLI stub](cli/main.cpp) |
| `session/` (planned) | Run/step control, snapshots, rewind and read-only GUI views. No session implementation exists yet; the machine and driver expose the required save/restore/clone hooks. | [machine hooks](sim/machine.h), [driver interface](sim/host_driver.h) |
| `gui/` | Dear ImGui docking frontend; currently a window with an About panel. Simulation controls and state panels remain planned. | [GUI entry point](gui/main.cpp) |

## Host-to-device round trip

1. A host program calls the C API against the current `Machine`; simulated host buffers bridge to process memory through `simHostWrite` and `simHostRead`. [Example](examples/hello.cpp), [C API](runtime/sim_runtime.cpp).
2. The C API invokes the runtime through `runDirect`. A `HostOp` describes host cost and waits; a full command ring causes a retry while the machine advances. [Direct mode](runtime/current_machine.cpp), [wait predicates](runtime/host_op.cpp).
3. The runtime writes 64-byte command packets and launch arguments into simulated host memory, then updates the queue's doorbell register. Streams and events become queue ordering and SIGNAL/WAIT commands. [Submission](runtime/runtime.cpp), [packet layout](hw/packet.h).
4. The device command processor fetches and decodes packets, then dispatches work to compute or DMA engines. Inputs are read at dispatch; output writes are held until the modeled finish cycle. [Device execution](sim/device.cpp).
5. At completion, the device commits output writes, updates the queue fence and raises an interrupt. SIGNAL commands update semaphore values and timestamps. [Completion](sim/device.cpp).
6. Host-side waits inspect fences and semaphores; the next host phase services pending interrupts. Asynchronous submissions need not wait for device completion, while synchronization calls do. `simHostRead` copies the simulated host result back to process memory. Runtime and device events remain available in the trace. [Runtime](runtime/runtime.cpp), [direct mode](runtime/current_machine.cpp), [C API](runtime/sim_runtime.cpp).

## Design constraints

- **Deterministic scheduling:** use one virtual clock and single-threaded simulation scheduling. Each cycle services host interrupts, advances the host driver, then ticks devices by index; each device handles command processing before compute and DMA completions. Event skipping must preserve state and trace compared with individual ticks. [Scheduler](sim/machine.cpp), [device order](sim/device.cpp), [equivalence tests](tests/test_machine.cpp).
- **Copyable state:** persistent cross-component references use IDs or tagged addresses; context references are temporary. `MachineCore` is copied by value, with copy-on-write memory pages. A complete snapshot also needs a cloned host driver and the trace length; restoring truncates the trace before replay. [State](sim/machine.h), [contexts and cloning](sim/host_driver.h), [memory](sim/paged_memory.cpp), [restore test](tests/test_machine.cpp).
- **Explicit hardware boundary:** runtime work reaches devices through packets, rings and registers. Simulated addresses are tagged 64-bit values carried through C API pointer types, not dereferenceable process pointers. [Submission](runtime/runtime.cpp), [address encoding](sim/address.h), [C API conversions](runtime/sim_runtime.cpp).
- **Completion controls visibility:** compute and DMA output becomes visible at completion, not dispatch. Commands in one hardware queue execute in order; different queues may overlap. [Device](sim/device.cpp), [device tests](tests/test_device.cpp).

Snapshot-driven rewind is designed for a restorable host driver; direct C++ callers' process stacks are outside saved machine state. Automated session-level rewind remains planned. The existing core save/restore behavior is exercised in [machine tests](tests/test_machine.cpp).

## Build and test

From the repository or worktree root:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build -j
ctest --test-dir build --output-on-failure
```

CMake requires version 3.24 or later; dependencies are fetched at pinned tags. The default build includes the GUI and its CTest smoke test. [Targets and options](CMakeLists.txt), [dependencies](cmake/Dependencies.cmake).

Debug builds enable AddressSanitizer and UBSan with `-fno-sanitize-recover=undefined`. Do not construct or pass out-of-range C enum values in C++ tests, such as `static_cast<simError_t>(99)`: UBSan checks invalid enum loads, and this build exits on a detected violation. [Compiler flags](CMakeLists.txt), [C enums](runtime/sim_runtime.h), [Clang UBSan documentation](https://clang.llvm.org/docs/UndefinedBehaviorSanitizer.html).
