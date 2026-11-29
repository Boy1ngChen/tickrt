# TickRT architecture

TickRT is an executable model of a GPU runtime: a small machine in which a host program submits work, queues impose ordering, engines consume virtual time, and memory changes become visible at defined completion points. Its purpose is to make those relationships understandable. A correct result matters, but so does being able to explain why a copy overlapped a kernel, why a stream waited, or why a missing dependency produced stale data. The existing [hello program](examples/hello.cpp), [device execution](sim/device.cpp) and [dependency tests](tests/test_runtime_events.cpp) make these questions concrete.

The design spec imagines a Ripes-style workbench for GPU computing: follow a line of host code into a command ring, watch the engines work, stop at a cycle, inspect memory and registers, and move backward to understand what happened. The same machine would eventually train a small ResNet on shapes or handwritten digits, then recognize a drawing made in its GUI. With two simulated GPUs, it would expose how gradient communication overlaps computation, consumes shared resources and changes the training step. Those are concrete experiences to build toward, described in the external TickRT design spec, `2026-10-27-tickrt-design.md`, whose location is recorded in the project notes. Phase 1 now implements the single-GPU interactive workbench: the script driver, simulation session with snapshot-based rewind, read-only view builders and docked GUI panels, CLI runner, and six runnable examples. The training framework, drawing-board inference, multi-GPU interconnect, SM resource pool and trace replay remain future layers.

The central choice is to model **causality explicitly**. Numerical kernels execute on the CPU, while a separate clock determines when simulated hardware starts and finishes work. Commands cross a visible runtime/device boundary, and the state required to continue execution can be copied. These choices connect the runtime directly to the interactive teaching interface. [Kernel dispatch](sim/device.cpp), [timing model](sim/timing.cpp), [machine state](sim/machine.h).

The layers answer successive questions: `runtime/` turns application intent into ordered work; `hw/` makes the host/device boundary explicit; `sim/` and `kernels/` determine what happens and when; `trace/` preserves the evidence; `script/` parses and drives `.tks` programs; `session/` paces execution, manages snapshots/rewind and builds read-only view models; and `gui/` draws those views and issues playback controls. The account below follows a result through these layers, then explains the clock and state ownership that let the whole system be inspected. The linked implementations establish the current boundaries; the spec supplies the remaining phases.

## The whole machine

A `Machine` owns the simulated host memory, devices and runtime, together with a trace log and an optional host driver. It is the unit that advances time. The runtime translates API semantics into commands; devices consume those commands and report completion. Trace records transitions across this path rather than forming another execution stage. [Machine implementation](sim/machine.cpp), [runtime submission](runtime/runtime.cpp), [device implementation](sim/device.cpp).

```text
                   HOST PROGRAM
       ordinary C++                 restorable HostDriver
       C API + runDirect            ScriptDriver (.tks scripts)
                \                   /
                 v                 v
              Runtime: allocations, streams, events, submission
                         |                        ^
                         | packets + doorbell     | fences, semaphores,
                         v                        | interrupts, faults
       +---------------- simulated machine ------------------+
       | Host memory: command rings | argument blocks | heap |
       |                         |                           |
       |                         v                           |
       | GPU: command processor ---> compute engine          |
       |              |              |                       |
       |              +----------> DMA engines               |
       |                             |                       |
       |                 reads at dispatch; writes at finish |
       |                             v                       |
       |                     device memory                   |
       +-----------------------------------------------------+
             Machine advances host and devices on one clock
             Trace observes runtime and device transitions

       Session (session/): pacing, snapshots, seek/rewind, read-only views
       GUI (gui/): docked panels controlling the session and drawing views
```

The diagram shows command flow, not C++ inheritance. `hw/` defines packets, register state and the host-memory layout; it is the shared protocol between runtime and device. `kernels/` supplies numerical operations and their work estimates to the compute engine. The core library (`tickrt_core`) contains the simulator, runtime, trace, script and session layers without linking the GUI; `tickrt_gui` builds Dear ImGui panels on GLFW/OpenGL on top of `SimSession` and `session/views.h`. [Hardware layout](hw/layout.cpp), [kernel registry](kernels/registry.cpp), [session](session/sim_session.h), [views](session/views.h), [build targets](CMakeLists.txt), [GUI app](gui/app.cpp).

## Runtime and hardware: follow one result through the machine

The [hello program](examples/hello.cpp) runs ReLU on a vector: upload input, launch the kernel, download output, synchronize, then compare with a CPU reference. Following this one operation exposes the boundaries that every larger workload will use.

### Three places where bytes can live

The calling process, simulated host memory and simulated device memory are distinct. A `std::vector<float>` belongs to the real process. `simMallocHost` allocates inside the simulated host heap, while `simMalloc` allocates inside a device's memory. The returned pointer-shaped values encode a 64-bit address containing an 8-bit address-space tag and a 56-bit offset; they are not process addresses the caller may dereference. `simHostWrite` and `simHostRead` explicitly bridge process buffers and simulated host buffers. These bridge helpers neither advance time nor synchronize queued device work. [Address encoding](sim/address.h), [C API implementation](runtime/sim_runtime.cpp), [allocation](runtime/runtime.cpp).

```text
process input --simHostWrite--> simulated host input
                                      |
                                  COPY H2D
                                      v
                               simulated device input
                                      |
                                LAUNCH relu
                                      v
                               simulated device output
                                      |
                                  COPY D2H
                                      v
process output <--simHostRead-- simulated host output
                 only read the result after synchronization
```

This explicit separation lets the simulator expose transfers and stale data. Passing a real vector's pointer directly to `simMemcpyAsync` is rejected. Host/device copies require a range inside a live simulated pinned-host allocation; “pinned” is part of this model's allocation contract, not a request to pin the process's physical pages. The runtime allocators use first-fit placement and merge neighboring free ranges. [Pointer and pinned-range checks](runtime/sim_runtime.cpp), [runtime validation](runtime/runtime.cpp), [allocator](runtime/range_allocator.cpp), [C API tests](tests/test_c_api.cpp).

Allocation lifetime also imposes ordering. Before returning a device allocation to its free list, `simFree` waits for that device's submitted work; `simFreeHost` waits across all devices because any of them may still be transferring host data. The synchronization is deliberately broader than tracking each allocation's individual users. [Free operations](runtime/runtime.cpp).

### Submission makes work available; completion makes its result available

A copy or launch first reaches `Runtime`. Submission assigns a task ID and queue sequence, writes a fixed-size command packet into the stream's hardware queue, and advances its doorbell register. A launch also writes its argument words into a reserved block in simulated host memory. `HostLayout` keeps rings, argument blocks and the user heap separate. The runtime does not call the numerical kernel to fulfill a launch; execution begins when the device consumes the command. [Submission](runtime/runtime.cpp), [packet representation](hw/packet.h), [layout](hw/layout.cpp).

Three positions describe different stages of a queue:

| Position | Who advances it | What it establishes |
| --- | --- | --- |
| Runtime write pointer / device doorbell | Runtime, after writing the submission batch | Commands are available for the device to fetch. |
| Device read pointer, `rptr` | Command processor, when it fetches a packet | The ring slot has been consumed and can be reused. The command may still be decoding or executing. |
| Device completion fence | Device, after finishing a command | Commands through that queue sequence have completed. Host waits and task queries use this progress. |

These distinctions are implemented in [runtime submission](runtime/runtime.cpp) and [device selection/completion](sim/device.cpp). A free ring slot is therefore not evidence of a finished operation. The command processor copies launch arguments when fetching the packet, so later reuse of the host argument block does not change the decoded launch.

The command processor selects an eligible queue in round-robin order, spends modeled decode cycles, and dispatches to the required engine. Copies and byte fills use DMA engines; launches use the compute engine. Each queue keeps at most one command in flight, so the upload, ReLU and download in hello's default stream execute in order. Other queues can make progress when their required engine is available. [Selection and dispatch](sim/device.cpp), [same-stream ordering test](tests/test_runtime_core.cpp).

At dispatch, a copy captures its source bytes and a kernel reads its inputs and computes its output on the CPU. The output is stored in the engine job as **pending writes**. It is applied to simulated memory only at the modeled finish cycle. Completion also advances the queue fence, releases the queue and raises an interrupt; the next host phase services that interrupt. This makes “work has been calculated by the simulator” and “work has completed on the simulated device” separate events. [Pending writes and completion](sim/device.cpp), [visibility tests](tests/test_device.cpp), [interrupt-order test](tests/test_machine.cpp).

`simDeviceSynchronize` waits for the current device's submitted queue sequences. Once it succeeds, hello's download has made the output available in simulated host memory, and `simHostRead` can copy it into a real vector. Completion is read from fences and semaphores; it does not require a separate task-completion flag to be updated by an interrupt handler. [Synchronization and task queries](runtime/runtime.cpp), [direct execution](runtime/current_machine.cpp), [hello round-trip test](tests/test_c_api.cpp).

## Runtime: why streams, queues and engines are separate

A **stream** is the application's ordered sequence of work. A **hardware queue** holds encoded commands. An **engine** is the modeled resource that executes them. The runtime maps newly created streams round-robin onto a finite set of queues, starting after the default stream's queue. Consequently, two streams can share a queue and become serialized even when the program expresses no dependency between them. This is an intentional architectural consequence of finite queues, visible in the mapping and in-order device execution. [Stream assignment](runtime/runtime.cpp), [queue execution](sim/device.cpp).

Different queues permit overlap, but do not create unlimited resources. The current device has one compute engine and a configurable number of DMA engines. A copy and a kernel can overlap across queues; two kernels still share one compute engine. Increasing the stream count cannot remove that limit. The [device overlap test](tests/test_device.cpp) and [runtime overlap test](tests/test_runtime_core.cpp) check intersecting compute/DMA intervals, not simultaneous CPU threads.

### Dependencies are executable commands

An event lets one stream depend on work in another. Recording an event appends `SIGNAL` to the producer queue. Waiting on it appends `WAIT` to the consumer queue, which cannot advance past that command until the captured semaphore value is reached. This is a device-side ordering constraint. `simEventSynchronize`, by contrast, holds the host caller until its wait condition is met. [Event operations](runtime/runtime.cpp), [device wait selection](sim/device.cpp).

```text
producer queue:  COPY input ----> SIGNAL event
                                      |
consumer queue:                   WAIT event ----> LAUNCH relu
                                  blocks here      reads uploaded input
```

The [cross-stream tests](tests/test_runtime_events.cpp) run both versions of this dependency. With the wait, ReLU starts after the copy completes and produces the reference result. Without it, ReLU starts while the copy is still in flight and reads the old zero-filled input. Pending writes make this error observable in the numbers, not only in a timeline. The result depends on that test's workload and scheduling; omitting a wait is not a promise that every workload will fail in the same way.

Events also have lifetime and re-recording semantics. A queued wait captures a semaphore slot and value, so a later event record must not silently retarget it. The runtime tracks outstanding signal/wait references, retains slots until those commands finish, and can move a re-recorded event to a fresh slot when its previous signal is pending on another queue. [Event implementation](runtime/runtime.cpp), [re-recording and slot-reuse tests](tests/test_runtime_events.cpp).

The legacy default stream adds another source of ordering: its submissions wait for prior work on other queues, and later submissions on other queues wait for its barrier. The current implementation inserts `WAIT` packets on **queue fences**, with shared-queue order handling the cases already serialized. These implicit dependencies consume ring space too. Submission checks space for the entire batch before changing state; a full ring returns a retry condition instead of partially publishing the work. [Default-stream barriers and atomic submission](runtime/runtime.cpp), [barrier and retry tests](tests/test_runtime_events.cpp).

## Device and kernels: values and time are separate

The simulator must answer both “what values result?” and “when are they available?” `KernelDesc` separates a CPU implementation from a cost function that estimates floating-point operations and memory traffic. The built-in registry contains `fill`, `add`, `bias_add`, `relu`, `matmul` and `softmax`. Their grid describes modeled utilization; no warp or GPU instruction stream is executed. macOS can use Accelerate for CPU matrix multiplication, while the virtual duration still comes from the same cost model. [Kernel implementations](kernels/registry.cpp), [reference calculations](kernels/reference.cpp), [timing](sim/timing.cpp).

For a valid positive grid and device configuration, the kernel timing rule is:

```text
u = min(1, grid_blocks / num_sms)
kernel cycles = launch overhead
              + ceil(max(flops / (compute_rate * u),
                         bytes / (memory_bandwidth * u)))
```

This roofline-style rule chooses the slower of computation and memory traffic, then adds overhead. A smaller grid reduces modeled utilization and can lengthen execution without changing the numerical operation. Host/device copies use PCIe latency plus bytes divided by bandwidth; device-local copies account for both reading and writing device memory. Host API overhead and command decoding are separate costs, so kernel duration alone does not describe the whole host-to-device round trip. [Timing formulas](sim/timing.cpp), [configuration](sim/config.h), [host costs](runtime/runtime.cpp).

The design uses these simplified costs to study ordering, overlap and bottlenecks. It does not claim calibrated predictions for a particular GPU. `clock_ghz` converts cycles to elapsed-time units in events and trace export; it is not a measurement of the computer running TickRT. Changing a CPU numerical backend changes how quickly the simulator can calculate, not the device-cycle formula. [Event timing](runtime/runtime.cpp), [trace conversion](trace/chrome_export.cpp), [kernel backend](kernels/registry.cpp).

## Machine: one scheduler gives every transition a defined place

`Machine::step()` executes the current cycle in a fixed order: service device interrupts, advance the optional host driver, tick devices by index, then increment the cycle. Inside a device, command decode/selection runs before compute completion and then DMA completion by engine index. A resource freed by the completion phase is therefore considered by command selection on a subsequent cycle. Equal-cycle ordering is part of the machine's behavior, not an accident of operating-system thread scheduling. [Machine scheduler](sim/machine.cpp), [device tick](sim/device.cpp).

When nothing can change for a while, `advanceToNextEvent()` jumps to the earliest relevant driver, device or interrupt event and executes that cycle. `runUntil(target)` can stop at the start of a requested cycle without executing it. Skipping is an optimization of the same transition rules: the [machine tests](tests/test_machine.cpp) compare both state and trace hashes against single-cycle stepping, including runs with a host driver. This is the foundation for moving between slow inspection and faster execution without changing the experiment.

## Host drivers: waiting belongs to the caller that drives time

Runtime methods return a `HostOp`: an error/status, modeled host cost, a wait condition and a retry flag. They describe what the caller must wait for rather than owning a loop that blocks the simulator. Conditions refer to queue fences, semaphore values or free ring slots. [Operation representation](runtime/host_op.h), [condition evaluation](runtime/host_op.cpp), [runtime methods](runtime/runtime.cpp).

In direct C++ mode, `runDirect` issues the operation, advances `Machine` while spending host cost, and continues advancing until the wait is satisfied. A ring-space retry waits and reissues the uncommitted operation. Devices keep advancing during host API overhead and synchronization. Thus “asynchronous” permits overlap; it does not guarantee that a short device command is still unfinished when the API returns. [Direct adapter](runtime/current_machine.cpp), [C API retry tests](tests/test_c_api.cpp).

The `HostDriver` interface provides the other scheduling boundary: the machine calls `hostTick`, and the driver reports its next possible event and can clone its own state. `ScriptDriver` implements this interface for parsed `.tks` programs: it stores its instruction index, bindings, pending micro-op and check results as copyable state, yields while busy or waiting on device fences/rings, and matches the C API timing cycle for cycle. [Driver interface](sim/host_driver.h), [script driver](script/driver.cpp), [script program](script/program.h), [driver tests](tests/test_script_driver.cpp).

## Machine state: ownership makes replay possible

Going backward requires enough information to continue forward again: not just memory, but also in-flight work, queue positions, pending writes, allocations, stream/event bookkeeping and the host program's position. The current ownership boundary is explicit:

| State | Owner and restoration boundary |
| --- | --- |
| Cycle, configuration, layout, simulated host memory, devices and runtime | `MachineCore`, copied by `saveCore()` and restored by `restoreCore()`. Device state includes decode state, engine jobs and pending writes. |
| Restorable host-program state | `HostDriver`, saved separately through `clone()` and replaced separately on restore. |
| History already observed | `TraceLog`, retained separately; record its length and truncate to that length before replay. |
| Real caller's vectors and C++ stack | Outside `Machine`; not captured by its save/restore hooks. |

These boundaries are defined in [Machine](sim/machine.h), [driver](sim/host_driver.h), [device state](sim/device.h) and [trace](trace/trace.cpp). `HostContext` and `TickContext` are temporary views assembled for execution; their references are not the persistent snapshot representation. Simulated addresses, IDs and queue sequences identify relationships in the saved model.

`PagedMemory` makes copies share pages until a write needs a private page. Copying a machine therefore avoids eagerly copying every memory byte; runtime containers and other value state still copy normally. Untouched pages read as zero, and memory hashing uses byte contents rather than page-allocation identity. These are storage mechanics for snapshots, not a simulation of GPU virtual-memory translation. [Paged-memory implementation](sim/paged_memory.cpp), [copy-on-write tests](tests/test_memory.cpp).

The [save/restore test](tests/test_machine.cpp) saves the core, clones a driver, records trace length, runs forward, then restores all three and runs again. Final cycle, state hash and trace hash agree. `stateHash()` excludes the trace, so both hashes are checked. This demonstrates replay of the tested modeled state; it does not establish bit-identical floating-point results across different machines or numerical backends.

Automatic snapshot retention and arbitrary-cycle seeking live in `session/`. `SnapshotStore` always keeps the initial snapshot and retains periodic checkpoints at fixed intervals (256 cycles by default, up to 64 recent entries), evicting the oldest periodic entry beyond capacity. `SimSession` splits every forward advance across capture boundaries so snapshots land at exact interval multiples even under event skipping, and pauses capture in fast mode until resumed. Seeking backward restores the nearest retained snapshot, clones its driver, truncates `TraceLog`, and replays to the requested cycle. Direct C++ execution still has a firm limit: TickRT cannot restore an external caller's stack, so interactive rewind belongs to restorable host drivers. [Snapshot store](session/snapshot_store.cpp), [simulation session](session/sim_session.cpp), [session tests](tests/test_session.cpp).

## Trace and errors: make causes observable

The runtime records allocation, packet submission and doorbell events; devices record command decoding, engine intervals, fences, semaphore updates and faults; host interrupt service records its response. A task ID follows a submitted command into device events, while submission/task records retain its stream and queue association. This lets a reader follow a cause across layers rather than see unrelated messages. The [trace-sequence tests](tests/test_runtime_core.cpp) assert that progression and its identifiers against the [runtime](runtime/runtime.cpp) and [device](sim/device.cpp) implementations.

The log preserves insertion order and supports truncation and hashing. `toChromeTraceJson` exports component lanes and converts cycles to microseconds for Chrome Trace/Perfetto-compatible viewing. An API trace interval records modeled host cost; it is not a wall-clock measurement or the entire time subsequently spent waiting for a dependency. `tickrt_cli run FILE [--trace OUT]` runs a `.tks` script to completion, reports check outcomes and final cycle, and exports Perfetto JSON when requested; the GUI Timeline panel reads `TraceLog` through `session/views.h` (`buildTimeline`), while the Log panel reads `TraceLog::events()` directly. [Trace log](trace/trace.cpp), [exporter](trace/chrome_export.cpp), [API tracing](runtime/current_machine.cpp), [CLI](cli/main.cpp), [timeline view](session/views.cpp), [log panel](gui/panels/log_panel.cpp).

Errors also cross defined boundaries. The runtime checks API arguments such as handles, address spaces and copy ranges before submission; faults discovered during device execution follow a separate path. A device fault halts that device and raises its interrupt; the runtime exposes a sticky per-device error. Wait evaluation recognizes a halted device so the caller can report the fault instead of waiting forever for its fence. If a direct-mode condition remains unsatisfied and the machine has no next event, the adapter returns `simErrorHang`. These outcomes are distinct from successful completion. [Fault handling](sim/device.cpp), [runtime errors](runtime/runtime.cpp), [wait evaluation](runtime/host_op.cpp), [direct adapter](runtime/current_machine.cpp), [error tests](tests/test_c_api.cpp).

## Where the architecture is headed

Phase 1 is complete in this tree: the machine, hardware protocol, numerical kernels, runtime/C API, trace export, script parser and driver, `tickrt_cli`, `SimSession` with snapshots and rewind, read-only view builders, docked GUI panels, and six `.tks` examples (hello, two-stream overlap, two-layer MLP, two stale-read bug demos, and shared-queue false dependency). [Hello](examples/hello.cpp), [script driver](script/driver.cpp), [session](session/sim_session.cpp), [views](session/views.cpp), [GUI app](gui/app.cpp), [CLI](cli/main.cpp).

The external design spec extends this foundation through two remaining architectural boundaries:

- **Training workloads (phase 2):** a small autograd framework and its host driver translate tensor operations and training steps into runtime work, with forward and backward numerical kernels underneath, plus training curves and drawing-board inference in the GUI.
- **Communication and replay (phases 3–5):** an interconnect graph and shared SM-resource pool add competition between compute and communication, supporting collective-communication kernels and data-parallel gradient bucketing. A later trace-replay driver may use modeled costs without numerical execution; current device dispatch always calls the kernel implementation.

These are future directions, not claims that the corresponding modules exist. A `Machine` can already hold multiple separately modeled devices, but peer copies, cross-device event dependencies and distributed training are not supplied by that fact. Current runtime copy/event validation restricts work to the relevant device; there is no modeled interconnect in the tree. [Machine construction](sim/machine.cpp), [runtime validation](runtime/runtime.cpp), [kernel dispatch](sim/device.cpp).

## Reading and verifying the implementation

For the numerical and ordering story, start with [hello.cpp](examples/hello.cpp), follow the [C API](runtime/sim_runtime.cpp) into [Runtime::submit](runtime/runtime.cpp), then read [Device](sim/device.cpp) and [Machine::step](sim/machine.cpp). The remaining files answer narrower architectural questions:

| Question | Source to read |
| --- | --- |
| How are addresses, packets and register state represented? | [address helpers](sim/address.h), [packets](hw/packet.h), [register initialization](hw/regs.cpp), [host layout](hw/layout.cpp) |
| What determines numerical results and modeled duration? | [kernel registry](kernels/registry.cpp), [reference functions](kernels/reference.cpp), [timing](sim/timing.cpp), [configuration](sim/config.h) |
| How can a host pause without stopping device progress? | [HostOp](runtime/host_op.h), [direct adapter](runtime/current_machine.cpp), [HostDriver](sim/host_driver.h), [ScriptDriver](script/driver.cpp) |
| What must survive a save/restore and rewind? | [MachineCore](sim/machine.h), [device state](sim/device.h), [paged memory](sim/paged_memory.cpp), [SnapshotStore](session/snapshot_store.cpp), [SimSession](session/sim_session.cpp) |
| How does source text become a checked, runnable program? | [script parser](script/parser.cpp), [program representation](script/program.h), [equivalent C++ text](script/cpp_equivalent.cpp), [checks](script/check.cpp) |
| How does the GUI read state without mutating it? | [view builders](session/views.cpp), [GUI app](gui/app.cpp), [panels](gui/panels/panels.h) |

The tests check the architecture at every boundary: [kernel tests](tests/test_kernels.cpp) compare numerical output with reference calculations; [device tests](tests/test_device.cpp) check delayed visibility and engine overlap; [runtime tests](tests/test_runtime_core.cpp) and [event tests](tests/test_runtime_events.cpp) check ordering, atomic retry and dependencies; [machine tests](tests/test_machine.cpp) compare stepping, event skipping and restored replay; [trace tests](tests/test_trace.cpp) parse and inspect exported JSON; [script driver tests](tests/test_script_driver.cpp) and [example tests](tests/test_examples.cpp) check script timing, stale reads and queue serialization; [session tests](tests/test_session.cpp) verify snapshot boundaries and rewind equivalence; and [view tests](tests/test_views.cpp) check datapath markers, stream chips, memory labels and timeline bars.

The project uses C++20 and CMake 3.24 or newer. Dependencies are fetched at pinned tags, and Debug builds enable AddressSanitizer and UBSan, with undefined-behavior failures stopping execution. The default build includes the GUI; `TICKRT_BUILD_GUI=OFF` provides a core/CLI/test build without it. `TICKRT_USE_ACCELERATE` controls CPU matmul acceleration on macOS. [Build definition](CMakeLists.txt), [dependency pins](cmake/Dependencies.cmake).

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/tickrt_example_hello
./build/tickrt_cli run examples/two_streams.tks --trace build/two_streams.json
./build/tickrt_gui --script examples/two_streams.tks
```

The hello executable checks the direct C++ path, `cli_hello` runs `examples/hello.tks` through the CLI, and `gui_smoke` launches `tickrt_gui` on `examples/two_streams.tks` with `--expect-checks-pass` to confirm the GUI drives the session to completion with all checks passing and no device faults. [Hello assertions](examples/hello.cpp), [CTest targets](CMakeLists.txt), [GUI entry point](gui/main.cpp).
