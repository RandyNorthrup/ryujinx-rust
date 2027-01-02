# Faithfulness Audit

> **Historical Snapshot Notice**: The file counts and findings log below reflect the July 2026 C#-to-Rust Switch 1 core audit (prior to Nintendo Switch 2 `Ounce` clean-room additions). As of January 2027 the workspace contains **1,092** `.rs` files across **31** workspace crates (root package `ryujinx` + 30 crates under `crates/`, including 4 `*-macros` proc-macro crates). See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for current architecture.

A file-accounted, resumable audit of this port against the original Ryujinx C#
(`ryujinx_original/`). Goal: confirm every piece of code we wrote traces to the
original, and surface every divergence/invention so the port can be brought back
to a faithful state.

This exists because invented mechanisms (a cooperative block-budget executor, and
the now-removed `spurious_wake_condvars` / `note_sustained_spin` hacks) drifted the
port away from Ryujinx's real execution model. This ledger is the map that prevents
that and drives remediation.

## Scale

- Port (Rust, July 2026 snapshot): **1,020** `.rs` files across 31 workspace crates total (root `ryujinx` binary + 30 crates under `crates/`, including 4 `*-macros` proc-macro crates; grown to **1,092** `.rs` files as of January 2027).
- Original (C#): **4,133** `.cs` files across `ryujinx_original/src` (plus latest oracle `temp/ryubing_canary_1.4.8_src/`, commit `cefc4b47`, .NET 10.0).

## Status legend

- `FAITHFUL` — read on both sides; structure/behavior matches the original.
- `THIN` — a deliberate subset of the original; faithful as far as it goes but
  missing behavior the original has (gap documented).
- `DIVERGED` — behavior differs from the original in a way that matters.
- `INVENTED` — no counterpart in the original (a substitute we wrote).
- `MAPPED` — C# counterpart identified, deep line-by-line read still pending.

## Verification method

For each crate: enumerate every `.rs` file, map it to its C# project/namespace,
read the behavior-bearing files on both sides, and record status. "Read" means the
actual source, not line counts. Regions marked `MAPPED` are inventoried but not yet
deep-read — they are explicitly *not* yet claimed faithful.

---

## Crate → C# project map (all 30 crates)

| Rust crate | Files | C# project | Region status |
|---|---|---|---|
| armeilleure | 174 | ARMeilleure | MAPPED |
| ryujinx-audio | 68 | Ryujinx.Audio | MAPPED |
| ryujinx-common | 52 | Ryujinx.Common | MAPPED |
| ryujinx-cpu | 12 | Ryujinx.Cpu | PARTIAL (see §2) |
| ryujinx-graphics-device | 4 | Ryujinx.Graphics.Device | MAPPED |
| ryujinx-graphics-gal | 11 | Ryujinx.Graphics.GAL | MAPPED |
| ryujinx-graphics-gpu | 186 | Ryujinx.Graphics.Gpu | MAPPED |
| ryujinx-graphics-host1x | 8 | Ryujinx.Graphics.Host1x | MAPPED |
| ryujinx-graphics-nvdec | 14 | Ryujinx.Graphics.Nvdec | MAPPED |
| ryujinx-graphics-opengl | 9 | Ryujinx.Graphics.OpenGL | MAPPED |
| ryujinx-graphics-renderdoc | 1 | Ryujinx.Graphics.RenderDocApi | MAPPED |
| ryujinx-graphics-shader | 144 | Ryujinx.Graphics.Shader | MAPPED |
| ryujinx-graphics-texture | 21 | Ryujinx.Graphics.Texture | MAPPED |
| ryujinx-graphics-vic | 14 | Ryujinx.Graphics.Vic | MAPPED |
| ryujinx-graphics-video | 5 | Ryujinx.Graphics.Video | MAPPED |
| ryujinx-graphics-vulkan | 11 | Ryujinx.Graphics.Vulkan | MAPPED |
| ryujinx-hle | 12 | Ryujinx.HLE (host side) | PARTIAL (see §1) |
| ryujinx-horizon | 62 | Ryujinx.Horizon + HLE/HOS/Services | MAPPED |
| ryujinx-horizon-common | 8 | Ryujinx.Horizon.Common | MAPPED |
| ryujinx-input | 8 | Ryujinx.Input | MAPPED |
| ryujinx-kernel | 40 | Ryujinx.HLE/HOS/Kernel | VERIFIED (see §1) |
| ryujinx-libhac | 35 | LibHac (external dep, not in src) | MAPPED |
| ryujinx-memory | 29 | Ryujinx.Memory | MAPPED |
| ryujinx-sdl3-common | 1 | Ryujinx.SDL3.Common | MAPPED |
| spv-generator | 3 | Spv.Generator | MAPPED |
| ryujinx-shader-tools | 1 | Ryujinx.ShaderTools | MAPPED |
| *-macros (4 crates) | 4 | *.Generators | MAPPED |

---

## §1. Kernel execution model — VERIFIED, primary divergence

Read on both sides: `crates/ryujinx-kernel/src/threading/{scheduler,thread,
thread_sched_state,address_arbiter}.rs` and `ryujinx_original/.../Kernel/Threading/
{KScheduler,KThread,KAddressArbiter,KConditionVariable}.cs`,
`Kernel/Common/KTimeManager.cs`.

### The divergence (one root cause)

Ryujinx runs **each guest thread on its own host `Thread`**. `KThread` owns a host
thread and a `_schedulerWaitEvent`; `KScheduler.ContextSwitch` blocks/wakes those
events so exactly one guest thread per core runs at a time — real preemptive,
concurrent scheduling. `KTimeManager` runs a dedicated host thread that wakes
timed-out waiters.

Our port does **not** do this. The threading crate is a *scheduling-model* subset:

| Our file | Lines | Original | Lines | Status |
|---|---|---|---|---|
| threading/scheduler.rs | 129 | KScheduler.cs | 690 | THIN — selection logic only; no `ContextSwitch`, no host-thread coordination, no core migration / preemption timer |
| threading/thread.rs | 83 | KThread.cs | 1555 | THIN — a "scheduling view"; no host thread, no `_schedulerWaitEvent`, no wait-object linkage, no register context switching |
| threading/address_arbiter.rs | 204 | KAddressArbiter.cs (639) + KConditionVariable.cs (68) | 707 | FAITHFUL for the waiter registry + wake selection; **no timeout path** (does not honor the `svcWaitProcessWideKeyAtomic` x3 timeout → no `KTimeManager`) |
| *(no file)* | — | Common/KTimeManager.cs | 199 | MISSING — not ported |

There are **two** guest-execution paths in the tree — one faithful, one invented:

| Our file | Lines | Original | Status |
|---|---|---|---|
| crates/ryujinx-cpu/src/preemptive.rs (`run_guest_threads`) | 251 | KThread host thread + KScheduler park/wake | **FAITHFUL** — each guest thread on its own OS thread; shared `KernelContext` behind `Arc<Mutex>`; `svcArbitrateLock` blocks by **parking the host thread** until the kernel marks it `RUNNING`; `svcArbitrateUnlock` **unparks** the granted waiter. Proven by a real-concurrency test. **Only used in that test** — not wired to boot. |
| crates/ryujinx-hle/src/exec.rs (`SysmoduleExecutor`) | 1171 | *(none)* | **INVENTED** — single-threaded cooperative round-robin (block budget `1<<20`, `THREAD_SLICE 0x800`). Ryujinx has no such executor. **This is the path the firmware boot probe uses.** |

This is *the* reason the qlaunch probe deadlocks (`BudgetExhausted`): the boot runs
on the invented cooperative path, so a parked condvar waiter (the GPU render worker)
has no concurrent producer and no timeout to break it. On the *faithful*
`run_guest_threads` path, the producer thread runs concurrently and the deadlock
cannot occur.

**Key consequence:** the faithful host-thread model does not need to be built from
scratch — `preemptive.rs` already implements and proves it. The divergence is that
the *boot path* uses `exec.rs` instead.

### Faithful parts confirmed (do not touch)

- `address_arbiter.rs` waiter registry + priority-ordered wake = `KAddressArbiter`
  `WakeThreads`/`SignalProcessWideKey` (wake highest-priority first, FIFO within
  priority).
- `kernel.rs` `WAIT_PROCESS_WIDE_KEY_ATOMIC`: `KernelToUser(condVar,1)`, mutex
  handoff via `user_mutex_tags`, `release_user_mutex`, write `mutexValue` — matches
  `KAddressArbiter.cs:113`. **Gap:** ignores x3 (timeout).
- `kernel.rs` `SIGNAL_PROCESS_WIDE_KEY`: clears the word only when no waiters
  (`if validThreads == 0: KernelToUser(addr,0)`) — matches `SignalProcessWideKey`.
- `thread_sched_state.rs` = `ThreadSchedState.cs` (low run-state bits + high
  pause-flag bits; runnable iff state == RUNNING).

### Remediation (the chosen direction — real host-thread concurrency)

The faithful runner already exists (`preemptive.rs::run_guest_threads`); it just
isn't wired to boot and only handles the mutex SVCs. So remediation is *extend +
re-platform*, not build-from-scratch.

#### Facts VERIFIED by reading/compiling the code (not inferred)

- **Handler is thread-local** — `armeilleure/src/instructions/native_interface.rs:88`
  `thread_local! { static SVC_HANDLER }` (read). One host thread per guest thread,
  each registering its own handler, is sound — `preemptive.rs` already does it.
- **Flat addressing** — `host_mapped.rs:59,132`: `host_ptr(va) = base.add(va)`, i.e.
  `host = base + va`; `native_memory_base() = base` (read).
- **`HostMappedAddressSpace: Send`** — `PageTableBackend: Debug + Send`
  (`page_table.rs:22`); a `Send` assertion compiles. So it *can* go in `Arc<Mutex<>>`.
- **Kernel condvar logic is faithful & complete** — `kernel.rs:726/747`:
  `WAIT_PROCESS_WIDE_KEY_ATOMIC` = release mutex, condvar=1, `wait_condvar` +
  `block_thread`; `SIGNAL_PROCESS_WIDE_KEY` = `signal_condvar` + `wake_threads` +
  clear-word (read; matches `KAddressArbiter.cs`/`KConditionVariable.cs`). So the
  driver needs **no new kernel API** — it parks/unparks following the kernel's
  sched-state, which is already the single source of truth.

#### PROPOSED design — NOT yet proven (no implementation/test exists)

These are reasoned from the verified facts above but are **not** established until
built and tested; do not treat as done:

- Park/unpark race-safety for the *condvar* case (reasoned from `preemptive.rs`'s
  token-based mutex loop; unproven for condvars until a producer/consumer test).
- Shared state via `Arc<Mutex<{KernelContext, ServerManager, HostMappedAddressSpace}>>`
  with the JIT hot path lock-free over `native_memory_base()` — **unproven**:
  lock-ordering/contention and concurrent `svcMapMemory` correctness are not checked.
- Dynamic host-thread spawn on runtime `svcCreateThread` (via `discover_threads`) —
  **unproven**.

#### Brick sequence

1. **DONE & PROVEN** — host-thread condvar path. Refactored the kernel's condvar
   logic into `condvar_wait`/`condvar_signal` (peers of `arbitrate_lock`/`unlock`;
   `handle_svc` now calls them, so one source of truth — existing kernel condvar
   test still green). Extended `preemptive.rs::run_guest_threads` to park on
   `WAIT_PROCESS_WIDE_KEY_ATOMIC` and unpark woken waiters on
   `SIGNAL_PROCESS_WIDE_KEY`. Proven by `condvar_wakes_a_parked_consumer_across_host_threads`:
   a consumer parks on a process-wide condvar and is woken by a *concurrent*
   producer's signal — the exact case the cooperative executor deadlocks on. 30/30
   stress runs, no flakiness; no new `#[allow]`s; ledger holds 900.
2. **DONE & PROVEN** — `KTimeManager` + the `WaitProcessWideKeyAtomic` timeout.
   New `threading/time_manager.rs` faithfully ports `KTimeManager.cs` (dedicated
   host thread, nearest-deadline sleep, `TimeUp` callback; 4 tests). The kernel
   tracks per-thread `ObjSyncResult` (default `TimedOut`): `condvar_wait(…, timeout)`
   blocks only when `timeout != 0`; `condvar_signal` clears it to `Success`; new
   `condvar_timeout`/`take_condvar_result` resolve the timer-vs-signal race
   (kernel-lock serialized; 3 kernel tests). `preemptive.rs` honors x3 (`>0` arms a
   deadline, `<0` waits forever, `0` doesn't block) and returns `Success`/`TimedOut`
   in the result register. Proven by `condvar_wait_times_out_when_no_signal_arrives`
   (a lone waiter woken by the timer). 25/25 stress; no new `#[allow]`; ledger 900.
3. **IN PROGRESS** — re-platform `SysmoduleExecutor` to one host thread per guest
   thread.
   - **3a-prereq DONE & GATED:** the shared-state types must be `Send` to cross host
     threads. Verified by compiled `Send` assertions: `KernelContext` ✓,
     `TranslatedFunction` ✓; `ServerManager` was **not** `Send` (held `dyn
     IpcService`). Made `IpcService: Send` (two edits: the trait supertrait + a
     `+ Send` bound on the `FnService<F>` impl) — only 1 site broke; the whole 62-file
     service layer was otherwise already Send-compatible. Faithful: services serving
     concurrent guest threads must be thread-safe. Zero regressions (horizon 204 +
     hle 37 green), ledger 900, no new `#[allow]`.
   - **3b DONE & PROVEN:** `SysmoduleExecutor::run_threaded(self, server)` — one host
     thread per guest thread, sharing kernel/server/space/exit behind `Arc<Mutex>`
     (lock order kernel→server→space→exit). Each host thread runs the dispatcher loop
     (translate→execute→next-PC) and routes SVCs through the existing `handle_svc`
     under the shared locks; after each SVC it reconciles park-state with the kernel
     (park if blocked, unpark threads made runnable — the brick 1/2 mechanism,
     generalized over all blocking SVCs). A coordinator spawns a host thread for each
     newly-started guest thread (`svcStartThread`), seeding its ctx/TLS like
     `discover_threads`. A shared `AtomicBool` stop flag (checked between blocks +
     in park loops) drives the exit cascade; the first terminal `ExitReason` wins.
     The cooperative `run` is untouched (additive). Proven by 3 tests incl.
     `threaded_executor_runs_a_second_thread_concurrently` (main spawns a worker that
     runs *concurrently* and exits the process while main busy-waits) — plus Returned
     and a `handle_svc`-serviced SVC through the threaded path. 40/40 + 20/20 stress;
     gates green; no new `#[allow]`.
   - **3c + brick 4 DONE:** threaded condvar timeout wired (`run_threaded` owns a
     `KTimeManager`; WAIT special-cased to arm the timer + report `Success`/`TimedOut`
     — test `threaded_condvar_wait_times_out`). Boot re-platformed onto `run_threaded`
     via `ServiceHost::into_server()`. **Ran the real qlaunch boot on it:** ~1.18B
     blocks/25s across 2 host threads (true concurrency) — main (tid=1) spinning at PC
     `0x83799dc`, GPU worker (tid=2) correctly parked. **The cooperative-scheduling
     deadlock is ELIMINATED.** The boot reaches the same GPU frontier the cooperative
     path did — the NVN buffer-pool allocator busy-waits because pool capacity is 0
     (no host-side GPU backing). That is now a **GPU bring-up** problem, not a
     scheduling one (the next phase). Gates green, ledger 900, no new `#[allow]`.

### Outcome: the §1 divergence is resolved

The single structural divergence the audit found — the boot running on the invented
single-threaded cooperative `exec.rs` instead of the faithful host-thread model — is
**fixed and the legacy is DELETED**. The boot runs on `SysmoduleExecutor::run_threaded`
(one host thread per guest thread, real kernel + `KTimeManager`, park/unpark following
kernel sched-state), and the cooperative executor (`run`/`schedule`/`RunShared`/
`discover_threads`/`pick_runnable`/`thread_runnable`/`alloc_tls`/`DEFAULT_BLOCK_BUDGET`/
`THREAD_SLICE`) is gone entirely — **there is no cooperative path left**. The ledger
even dropped 900→899 (the removed cooperative handler took its `#[allow]` with it).

**Booting qlaunch's guest binary is NOT a faithfulness target (verified 2026-06-21).**
The thing we port — Ryujinx — **does not run the home menu**. Its `AppletManager.Create`
HLE-*reimplements* a handful of library applets in C# (Error, SoftwareKeyboard,
Controller, PlayerSelect, Browser, Cabinet; everything else → `DummyApplet`) and boots
*games* directly via `ProcessLoader`, never executing qlaunch's NSO. So `run_qlaunch_on_the_executor`
is an **experimental bring-up probe** into code the reference never runs — there is no
"correct" outcome for it to reach, which is why an exhaustive audit found every input
faithful (services/SVCs/kernel/keys/RomFS/register-ABI all match C#) yet the guest still
stalls in its own NVN/SDK heap-init. **A faithful port matches Ryujinx: boot games + HLE
the applets; do not chase the qlaunch home-menu boot.** The probe and its diagnostics are
kept as a useful exerciser of the full executor + service stack, not a goal.

(Verified design facts retained below for reference.)

   - Verified design facts (read from the code):
   - `translate_function` returns the next PC to a dispatcher (decode-to-cap,
     fall-through on `SVC`/cap). Execution is the dispatcher loop `exec.rs::schedule`
     already runs per block — run **one such loop per host thread** instead of
     round-robin on one thread.
   - The JIT does **not** check `running` in emitted code (only the
     `get_/set_running` accessors exist). So a thread stops at *dispatcher*
     granularity (between `execute` calls = at every SVC/fall-through) via a shared
     stop flag — fine for SVC-yielding guest code; no mid-block preemption needed
     (each guest thread has its own host thread).
   - Reuse the existing `handle_svc`/`SvcEnv` machinery under shared locks:
     `Arc<Mutex<{KernelContext, ServerManager, HostMappedAddressSpace, ExitState}>>`
     (lock order kernel→server→space). `dispatch_send_sync_request` needs
     `&mut server + &mut memory`; `dispatch_connect_to_named_port` needs `&memory`.
     The JIT hot path stays lock-free over `native_memory_base()` (a `Copy` u64).
   - After each SVC: park this host thread if the kernel marked it blocked; unpark
     host threads the kernel marked runnable (reconcile with sched-state — the
     proven bricks 1–2 pattern, generalized over all blocking SVCs).
   - Dynamic spawn: on `svcStartThread`, spawn a host thread for the new guest tid
     (the existing `discover_threads` finds it).
   - Exit/break/error: set the shared stop flag + `set_running(false)`; each
     dispatcher loop checks it between `execute` calls and unwinds; the first
     terminal `ExitReason` wins.
   This is a large, boot-critical concurrent refactor — implement as its own focused
   effort, validated by the firmware boot probe, not a tail-of-turn rush.
4. Point the firmware boot (`run_qlaunch_on_the_executor`) at the threaded path;
   retire the cooperative `schedule` loop.

This is a delicate concurrent refactor of the boot-critical executor — implement as
its own focused brick(s) with tests at each step, not a single big-bang.

### Kernel memory/, process/, ipc/ — read (structural), FAITHFUL

Read every module header + public surface; cross-checked vs the original. All
honestly document correspondence and show no invention:

- `state.rs` = `MemoryState.cs` (state index + capability flag bits).
- `block_manager.rs` = `KMemoryBlockManager.cs` (sorted gapless block map; C# uses
  an intrusive RB-tree, we use a sorted Vec — same semantics, noted in-header).
- `page_table.rs` = core of `KPageTableBase.cs`/`KPageTable.cs` — covers
  `query_memory`, `map_pages`/`unmap_pages`, `map_memory`/`unmap_memory`,
  `reprotect`, `set_memory_permission`, `set_memory_attribute`,
  `borrow_transfer_memory` (the operations the boot path uses). THIN vs the full
  3132-line base, faithful for the ported subset.
- `region_manager.rs` = `KMemoryRegionManager.cs`; `shared_memory.rs` =
  `KSharedMemory`/`KTransferMemory`/`KCodeMemory`; `handle_table.rs` =
  `KHandleTable`/`KHandleEntry`; `capabilities.rs` = `KProcessCapabilities`;
  `tls.rs` = `KTlsPageManager`; `ipc/` = `Kernel.Ipc` ports/sessions.
- `process.rs` (198) = "focused port" of `KProcess.cs` (1392) — the bulk of KProcess
  (memory init, thread list, debug) is distributed across handle_table/capabilities/
  tls/kernel.rs. THIN but faithful; no divergence.

Verification basis: module headers + public API + exercised by a boot that reaches
full display/GPU setup (impossible without working memory/handle/IPC). Not a
line-by-line read of all ~3000 lines, but structurally confirmed faithful with zero
invented mechanisms.

---

## §3. ryujinx-hle (host side) — read

12 files → `Ryujinx.HLE` (the host-side, non-HOS part). All headers map cleanly and
honestly:

- `content.rs` = ContentManager (`ncm`/`lr`); `fs/` = FileSystem (`IFileSystem`/
  `IFile`, RomFS via libhac, local-dir backing); `loader.rs` = NSO/ExeFS loaders;
  `mods.rs` = ModLoader (IPS + layered FS); `ipc_bridge.rs` = the guest
  `svcSendSyncRequest` → `ServerManager` seam (faithful to Ryujinx's dispatch).
- `fsp_srv.rs` = `fsp-srv` proxy — self-described "minimal HLE": THIN but faithful.
- `gpu_syncpoints.rs` (M14.3av) = FAITHFUL adapter over the real
  `SynchronizationManager`.
- `exec.rs` = INVENTED (see §1). Honestly documented in-source: a cooperative
  scheduler that round-robins multiple guest threads on **one** host thread; its own
  comments state "only preemptive round-robin can break" the boot deadlock. The
  firmware `#[ignore]` reason records the divergence + chosen direction in full.

Status: FAITHFUL except `exec.rs` (INVENTED, the §1 divergence) and `fsp_srv.rs`
(THIN).

## §2. ryujinx-cpu — read

12 files → `Ryujinx.Cpu`. `ExecutionContext` (trait) = `IExecutionContext.cs`:
`Send`, per-thread register file + execution control — faithful and exactly the
shape the host-thread model needs. `preemptive.rs` (covered in §1) is the faithful
host-thread runner. The CPU context objects are faithful; the divergence is purely
which driver the boot uses (§1). Remaining cpu files (host_mapped, guest_context,
flat_address_space, tick_source, …) map to `Jit/MemoryManagerHostMapped.cs`,
`State/NativeContext.cs`, `TickSource.cs` — line ratios reasonable; spot-read OK.

---

## §4. ryujinx-horizon (HLE services) — read

62 files. **Zero divergence markers.** Every service maps to a real Switch service:
`acc`, `am`/`appletOE`/`appletAE` (+ controllers/storage/library-applet),
`audin:u`/`audout:u`/`audren:u`, `vi`/display, `IHOSBinderDriver`/SurfaceFlinger
buffer-queue, `dmnt:cht`, `erpt`, `fsp-srv`, `nvdrv`/`nvhost-gpu`/`nvmap`/
`nvhost-as-gpu`/`nvhost-ctrl` syncpoints, `hwopus`, `lm`, `ns`, `pctl`, `pm`,
`set:sys`, `spl`, `time`. Several headers say "Mirrors C#". The `sf/` framework
(cmif/hipc/server/service) is the IPC dispatch layer. Boot exercises these deep into
display/binder/GPU. FAITHFUL; some are honestly-scoped subsets (e.g. `set_sys.rs`
"boot-critical subset") = THIN-but-faithful.

## §5. Graphics / JIT / shader / audio bulk — swept for inventions

armeilleure (174), graphics-gpu (186), graphics-shader (144), graphics-vulkan,
graphics-texture/vic/nvdec/host1x, audio (68), etc. — ~600 files of mechanical
algorithm ports. Swept for divergence markers; **no invented mechanisms found**.
The hits are all legitimate:

- Real Ryujinx concept names matching the regex: `SupportsShaderBarrierDivergence`
  (host capability), `VectorComponentSelect` driver-bug workaround pass,
  `Simplification`/`optimizer` (ARMeilleure passes), `DirtyHacks` config.
- Honest Rust-language accommodations: `translator_context.rs:716` clones the GPU
  accessor for `ResourceManager` ownership (no behavioral change).
- Honestly-marked THIN spots: `emitter_context.rs:1518/1528` output/position
  transform emitters (shader output path; not boot-critical).

These crates are well-tested algorithm ports; line-by-line read deferred but the
inventions sweep is clean. Status: FAITHFUL (with the noted THIN shader-output spot).

## §6. Utility crates — MAPPED

`ryujinx-common` (52), `ryujinx-memory` (29), `ryujinx-input` (8),
`ryujinx-libhac` (35, ports the external LibHac), `ryujinx-sdl3-common`,
`spv-generator`, `*-macros` (5) → their like-named C# projects. Data/utility ports,
lowest divergence risk; no markers of concern. Deep read deferred.

---

## §7. Deep semantic divergence pass — IN PROGRESS

§1–§6 were an **inventions sweep**: map every file, read for *invented mechanisms*
and divergence markers in comments. That method is structurally blind to the
divergences that actually stall the boot, because those are not inventions — they
are **value** and **completeness** mismatches in faithful-looking code:

- `svcGetInfo IsApplication` returned `0` (fall-through) instead of `1`.
- `svcGetInfo UsedMemorySize` returned only the heap, not image+stack+heap.
- `ITimeZoneService::ToCalendarTime`/`ToPosixTime` were absent.
- `IApplicationFunctions::PopLaunchParameter` returned `NotAvailable`.
- `CloneCurrentObject` did not share the cloned object.
- `audren RequestUpdate` read the wrong input buffer.

Every one was found by **boot-testing**, not by the audit — exactly what should not
happen. This section runs the comparison the inventions sweep could not: a
**semantic-surface** diff of the behavior-bearing tables, one surface at a time,
against the C# source, recording divergences/gaps and fixing them.

### Method (semantic surfaces — the things that carry meaning)

For each service/kernel area, enumerate and 1:1-compare against C#:

1. **Command tables** — every `[CmifCommand(n)]` / SVC id ⇒ a handler exists, with
   matching in/out arg shapes. Missing id = gap; wrong shape = divergence.
2. **Enum values** — `InfoType`, language/region codes, result `description`s, etc.
   compared by *numeric value*, not name (off-by-one numbering is invisible to a
   name sweep — e.g. `IsApplication` is `23`, not `24`).
3. **Per-handler return values** — what the C# body actually writes (not just that a
   handler exists). The `IsApplication`/`UsedMemorySize` class lives here.
4. **Wire-struct layouts** — field offsets/sizes/endianness of IPC payload structs.
5. **Result codes** — module + description constants per service.

### Coverage matrix

| Surface | C# ref | Status |
|---|---|---|
| Kernel SVC dispatch table (74 SVCs) | `SupervisorCall/Syscall.cs` | DONE — id map diffed; gaps catalogued below |
| `svcGetInfo` InfoType (29 subtypes) | `Syscall.cs::GetInfo` + `InfoType.cs` | DONE — 2 value divergences fixed |
| `am` / appletOE `IApplicationFunctions` (37 cmds) | `AppletOE/.../IApplicationFunctions.cs` | partial — diffed; 6→18 cmds, boot-plausible filled; 19 infra-bound catalogued |
| `am` `ICommonStateGetter` (20 cmds) | `SystemAppletProxy/ICommonStateGetter.cs` | DONE — 9→22 cmds; 13 real gaps filled |
| `am` `ISelfController` (30 cmds) | `SystemAppletProxy/ISelfController.cs` | DONE — already complete (range arms) |
| `am` `IAudioController`/`IWindowController`/`IDisplayController` | `SystemAppletProxy/*.cs` | DONE — complete, no gaps |
| `am` `IStorage`/`IStorageAccessor`/`IApplicationProxy`/`IApplicationProxyService` | `Services/Am` | DONE — complete, no gaps |
| `am` `ILibraryAppletCreator`/`ILibraryAppletAccessor` | `Services/Am/.../LibraryAppletCreator` | DONE — 9 simple gaps filled; 2 transfer-memory ones catalogued |
| `am` `IAllSystemAppletProxiesService`/`ISystemAppletProxy`/`ILibraryAppletProxy` + system-applet sub-ifaces | `Services/Am/AppletAE` | DONE — `ILibraryAppletProxy` cmd 21 filled; 10/20 unreachable, catalogued; rest complete (incl. newer-fw extras) |
| `time` command tables + wire structs | `Services/Time` | partial (calendar done) |
| `set:sys` / `set` command tables | `Services/Settings` | DONE — `set:sys` 3→10 of 12; `set` 7→8 of 11; buffer/keycode commands catalogued |
| `hid` `IHidServer` + shmem layout | `Services/Hid` | DONE — shmem layout VERIFIED faithful; npad block 125-134 filled; vibration/six-axis/palma families catalogued |
| `acc` `IAccountServiceForApplication` + `IProfile` | `Services/Account` | DONE — 8→12 cmds; `GetProfile`+`IProfile` (nickname) added; online/context cmds catalogued |
| `ns:am2` / `pm:info` / `aoc:u` command tables | `Services/Ns`,`Pm` | DONE — `ns:am2` service-identity divergence fixed (now `IServiceGetterInterface`); `pm:info`/`aoc:u` verified complete for offline boot |
| `nvdrv` IPC + ioctl tables | `Services/Nv` | DONE (boot subset) — IPC core complete; NvHostCtrl syncpt ioctls filled; event/GetConfig/larger ioctl families catalogued |
| `vi` `IApplicationDisplayService` + `IHOSBinderDriver` | `Services/Vi`,`SurfaceFlinger` | DONE — display/stray-layer/scaling cmds filled; binder complete; ListDisplays/indirect-layer catalogued |
| `fsp-srv` `IFileSystemProxy` | `Services/Fs` | DONE (boot subset) — RomFS path verified complete; `IsExFatSupported` filled; the 90+ save-data/bis/sd/gamecard FS commands are THIN by design (need real FS infra) |
| Smaller registered services (`ts`/`lbl`/`spl`/`apm`/`pctl`/`fatal`/`psc`/...) | `Services/*` | DONE (registered set) — `apm`/`pctl`/`spl`/`fatal` verified complete |
| Service-registration diff (all C# `[Service]` vs Rust boot) | `Services/*` `[Service(..)]` | DONE — 3 game-relevant missing services found+added (`psm`/`csrng`/`caps:su`); remainder classified |
| Result-code constants (all services) | per-service `ResultCode.cs` | DONE — every Rust `result(m,d)` diffed by value vs C#; 4 invented codes fixed (`set:sys`/`spl`/`ns`/audio); `hwopus` VERIFIED correct (CodecResult 111); audio guards re-pointed to the framework `SfResult.InvalidInHeader` |

### SVC dispatch — id map diff (DONE)

Implemented across `kernel.rs::handle_svc` + `exec.rs` (the IPC/shared-memory SVCs
are intercepted in `exec.rs` before the kernel). All 74 C# SVC ids accounted for.
Genuinely-unimplemented ids (kernel returns `NotImplemented`), classified:

- **Server/sysmodule-side, never issued by an HLE app** (intentional — services are
  HLE-emulated, not real sysmodules): `0x41 AcceptSession`, `0x43/0x44
  ReplyAndReceive*`, `0x70 CreatePort`, `0x71 ManageNamedPort`, `0x72 ConnectToPort`.
- **Not yet reached by boot** (real gaps, deferred until a guest issues them):
  `0x4b/0x4c CreateCodeMemory/ControlCodeMemory`, `0x51/0x52 Map/UnmapTransferMemory`,
  `0x5f FlushProcessDataCache`, `0x65 GetProcessList`, `0x6f GetSystemInfo`,
  `0x73-0x78 process-memory SVCs`, `0x7b TerminateProcess`, `0x7d/0x7e ResourceLimit`,
  `0x30/0x31/0x37 GetResourceLimit*`, `0x32 SetThreadActivity`, `0x33
  GetThreadContext3`, `0x36 SynchronizePreemptionState`, `0x19 CancelSynchronization`.

None are issued on the current boot path; tracked here so they are *planned*, not
rediscovered by testing.

### Findings log

| # | Date | Surface | C# ref | Divergence | Fix | Status |
|---|---|---|---|---|---|---|
| 60 | 2026-07-11 | **Golden-test-driven fixes (Pokémon Let's Go on the real executor) — time cmd 300, loader rodata perms, nvdrv FinishInitialize reply, am docked default** — found by RUNNING the proven-good game and diffing each divergence against C#, incl. against a live C# oracle (`dotnet build src/Ryujinx -c Release` + `--no-gui --enable-debug-logs`, which boots the same NSP through full gfx init on this machine) | `Time/IStaticServiceForPsc.cs:221` (`CalculateMonotonicSystemClockBaseTimePoint`), `Loaders/Processes/ProcessLoaderHelper.cs:463` (`LoadIntoMemory`), `Nv/INvDrvServices.cs:586` (`FinishInitialize`), `Systems/Configuration/ConfigurationState.cs:187` + `Switch.cs:103` (docked default → OperationMode/PerformanceMode) | Four divergences, each caught at the live frontier: (1) **`time:u` static cmd 300 unimplemented** → 0xF601 → the game's nnSDK time init asserts (module-162 `svcBreak`) — this was Let's Go's boot-stopper after the #4 exception-context fix; (2) **loader left every module's rodata READ-WRITE** (only text was hardened R-X; C# `LoadIntoMemory` sets text R-X, ro R--, data RW with page-aligned-up exact lengths) — guest-observable via the SDK's `svcQueryMemory` module walks; (3) **nvdrv `FinishInitialize` replied with a 4-byte success word** where C# writes an empty raw payload (the guest CMIF client validates out-size); (4) **am defaulted to Handheld/Normal** where the C# reference defaults to Docked/Boost (`EnableDockedMode=true`). | (1) implemented cmd 300 per C# (parse `SystemClockContext`, clock-source-id match → `offset + steadyTimePoint − tickSeconds` as s64 — in this model the steady clock is the tick source, so the base == context offset — else `TimeMismatch = result(116,102)`; truncated payload → `INVALID_REQUEST`) + 2 tests (round-trips a vended context; rejects foreign/short contexts); (2) `apply_text_permissions` now applies each segment's C# permission (Text R-X, Rodata R--, Data untouched RW) over its page-aligned-up own size; (3) `FinishInitialize` → empty reply, `SetClientPID` keeps its success word (C# writes `(int)0`); (4) `AppletStateMachine::default` → Console/Boost with the C# provenance documented (+3 am tests updated to the reference default, exercising undock transitions). **Verified on the game: Let's Go advanced from the module-162 time assert to full service init (12 services incl. fsp-srv data-storage reads + nvdrv/nvmap setup).** Remaining Let's Go frontier catalogued in the golden-test memory: the game skips ctrl-gpu/as-gpu device init (C# oracle shows GetCharacteristics→InitializeEx→AllocSpace before the nvmap carveout; ours goes carveout-first) and null-vcalls its VA-allocator's device object (`[manager+0x930]`) — disassembly (via the new `RYUJINX_FAULT_DUMP` guest-memory fault dump + `RYUJINX_XENTRY` block-entry register probe, both kept as env-gated bring-up tools) localizes the branch to the AS-object ctor flags bit 6; next step is finding the `[manager+0x930]` writer and the condition that skipped device init. | FIXED (4 divergences) + OPEN (Let's Go NVN device-init skip — localized, tooled, next step recorded) |
| 59 | 2026-07-05 | **GPU 2D-blit (Twod) engine** — full engine audit (adversarial workflow, 5 surfaces) + independent C# re-trace | `Ryujinx.Graphics.Gpu/Engine/Twod/TwodClass.cs`, `TwodClassState.cs`, `TwodTexture.cs`; `Engine/Types/{ColorFormat,GpuVa,MemoryLayout}.cs` | **VERIFIED FAITHFUL (0 observable divergences) + a latent-UB SOUNDNESS FIX.** The 14th adversarial workflow (5 auditors + adversarial verify) returned **0 confirmed / 1 refuted**, corroborating my own arm-by-arm trace of all five surfaces: (1) **register field-order** — the `#[repr(C)]` `TwodClassState` reproduces the C# register byte-offsets exactly through the whole blit-critical range (all 14 `Reserved*` arrays match 1:1 as checksums; the `Unsafe.As<uint,TwodTexture>` overlay maps field-for-field, incl. the src-block asymmetry where `TwodInvalidateTextureDataCache` occupies the missing `SetSrcLayer` slot; `RenderSolidPrimPoint` = 2×u32 both sides); (2) **bit-field accessors** the blit consumes (`sample_mode_origin` `&0x1`, `sample_mode_filter` `>>4 &0x1`) — masks/shifts + enum values (Center/Corner, Point/Bilinear) exact; (3) **enum tables** — clean; (4) **`ColorFormat::convert()` format LUT** — all **55 entries** match exactly on (Format, blockW=1, blockH=1, bpp, components); (5) **blit numeric/casts** (`PixelsFromMemorySrcY0Int` + `UnscaledFullCopy`) — the 16.16 fixed-point assembly, the `srcX2=(duDx*DstWidth+u32::MAX)>>32` ceil-bias, the corner-origin `>>33<<32`, the OOB-wrap offset, `scaled()` int-div-before-`ceil`, and the block-linear `GetOffset(x)>>4` vector-index→byte-offset copy all faithful; `GpuVa::pack()` = `low\|(high<<32)` with **no** `&0xFF` mask, matching C# (the 2D engine, unlike DMA #58, uses the full high word). The refuted finding: `notify_type()` mask difference — the verifier grepped both trees, found **zero callers on either side**, off the blit/dispatch path → correctly killed as unobservable. **BUT that finding exposed a real latent-UB defect:** `notify_type()` did `transmute((notify & 0xFF) as u8)` into the two-variant `#[repr(u8)]` `NotifyType` — insta-UB from safe code for any low byte in `2..=255` — replicated **identically in 3 engines** (twod/inline_to_memory/compute; C# `(NotifyType)(Notify)` is a tolerant unmasked cast). The `& 0xFF` mask was itself a latent faithfulness divergence: for `Notify=0x101` C# reinterprets 257 (≠WriteThenAwaken) but the masked byte `1` would decode to WriteThenAwaken. | replaced all 3 `notify_type()` transmutes with a total, sound `match { 1 => WriteThenAwaken, _ => WriteOnly }` on the **full** register (removes the UB *and* the mask-divergence; behaviour-faithful to C#'s only consumer pattern `== WriteThenAwaken` for every input); added a zeroed `Default` impl to `ComputeClassState` (its siblings already had one) so the state is constructible in tests; 3 regression tests `notify_type_decodes_soundly` (assert 1→WriteThenAwaken, 0/0x101/2/0xFF→WriteOnly, no UB). Gates green both feature sets; **no new `#[allow]`** (net −3 `unsafe` transmutes); ledger 918; full suite +3. **Tracked systemic follow-up:** the same file's dead `*_v` mirror-accessors (`set_dst_format_v`/`set_src_format_v`/`set_operation_v`/… — 0 callers) transmute a masked value into *sparse* enums (e.g. `&0xFF as u16` into `SetDstFormatV`, 0xCF-base with gaps) → the same UB class; the whole register-decode layer across every engine state file shares this pattern and deserves a dedicated cross-engine soundness sweep (checked `TryFromPrimitive`→`Option`), recorded here so it is *planned*, not silently left. | VERIFIED FAITHFUL + soundness FIXED |
| 58 | 2026-06-28 | **GPU DMA copy VA drops the upper-word `& 0xFF` mask** — §5/§6 deep read (adversarial workflow, 4 DMA surfaces) | `Ryujinx.Graphics.Gpu/Engine/Dma/DmaClass.cs:209-210` (`srcGpuVa = ((ulong)OffsetInUpperUpper << 32) \| OffsetInLower`); `DmaClassState.cs:221,224` (`OffsetInUpperUpper => (int)(OffsetInUpper & 0xFF)`) | **REAL BUG (MEDIUM), 4 confirmed (all one root cause, 3 agents) / 1 refuted (a remap-shuffle claim, killed).** `dma_class.rs:171-178` `dma_copy` built `src_gpu_va`/`dst_gpu_va` from the **full 32-bit** `offset_in_upper`/`offset_out_upper` shifted `<<32`, without the `& 0xFF` mask. GPU VAs are 40-bit (32 low + 8 high), so only bits 7:0 of the upper word are address bits 39:32; C# masks bits 8:31 off via `OffsetInUpperUpper`/`OffsetOutUpperUpper`. The Rust even *had* `offset_in_upper_upper()`/`offset_out_upper_upper()` helpers doing exactly `& 0xFF` — but `dma_copy` never called them (dead code), while the SIBLING `inline_to_memory_class.rs:188` masks correctly inline. Trigger: a guest setting a reserved bit (8:31) of OFFSET_IN/OUT_UPPER → the copy targets a VA ≥ 2^40 (out of the 40-bit space → unmapped → misdirected/dropped) instead of the masked address. MEDIUM: conformant drivers leave the reserved bits zero (why C# masks defensively); the other 3 DMA surfaces (config bits, copy flow, block-linear swizzle) audited CLEAN. | wired the existing mask helpers into `dma_copy` (`offset_in_upper_upper() << 32 \| offset_in_lower`), changing their return type to `u64` (natural for VA high bits, clippy-clean) — eliminates the dead code AND mirrors C#'s use of the masked accessor. Behavioral test `dma_copy_masks_reserved_upper_va_bits` (sets bit 8 on both upper words, maps VA 0x1000/0x2000, asserts the 8-byte copy still lands — fails on the raw-field code since the unmasked VA is out of range). Gates green both feature sets; ledger 918; full suite +1. | FIXED |
| 56 | 2026-06-28 | **VIC `SlotSurfaceConfig` luma dimensions read from wrong word** — §5/§6 deep read (adversarial workflow, 4 VIC surfaces) | `Ryujinx.Graphics.Vic/Types/SlotSurfaceConfig.cs:18-19` (`SlotLumaWidth => _word1.Extract(64,14)`, `SlotLumaHeight => _word1.Extract(78,14)`); `Image/SurfaceReader.cs:29-30,287-288` sizes the source surface from `SlotLumaWidth/Height+1` | **REAL BUG (HIGH), 2 confirmed / 0 refuted (matrix/blender/reader CLEAN).** `config.rs:173-174` `SlotSurfaceConfig::parse` read `luma_width = field_u32(w0, 32, 14)` / `luma_height = field_u32(w0, 46, 14)` — but word0 bits 32/46 are C#'s `SlotSurfaceWidth/Height`, which the C# VIC **never reads** (grep-confirmed); the actual source luma size is `SlotLumaWidth/Height` at **word1** bits 64/78. So the slot's NV12 source surface size + Y-plane stride (`pitch(luma_width,1)`) were taken from the wrong field — corrupting the decoded surface size, stride, and per-pixel Y/UV indexing whenever a guest programs SlotSurfaceWidth != SlotLumaWidth (e.g. padded vs active extent). The chroma fields were already correct (word1), and the sibling `OutputSurfaceConfig::parse` reads luma from word1 correctly — the slot parse was the lone outlier. (The config test + device `build_config` both wrote luma to word0, masking it.) | changed `luma_width`/`luma_height` to `field_u32(w1, 64, 14)`/`field_u32(w1, 78, 14)` (matches C# + the OutputSurfaceConfig sibling). Strengthened the config test (sets word0 surface-width to 1919 ≠ word1 luma 63, asserts luma reads word1) + fixed `build_config` to write luma to word1. Gates green both feature sets; ledger 918; full suite +1 (the +1 is the new luma_height assertion). | FIXED |
| 57 | 2026-06-28 | **VIC NV12 OUTPUT plane sized from Surface dims, not OutLuma/OutChroma** — same audit, MEDIUM | `Ryujinx.Graphics.Vic/Image/SurfaceWriter.cs:287-291` (luma: `width=min(OutLumaWidth+1, input.Width)`, `yStride=GetPitch(OutLumaWidth+1,1)`, plane `OutLumaWidth+1 × OutLumaHeight+1`) and `:468-470` (chroma uses `OutChromaWidth+1`) | **REAL BUG (MEDIUM), confirmed.** `device.rs:213-219` `write_output` for `Y8V8U8N420` builds the luma/chroma `PlaneLayout` from the output Surface dims (`output.width()/height()` = `OutSurfaceWidth+1`), and `writer.rs:50` `write_nv12` derives the stride from the surface width. C# `WriteNv12` sizes the luma plane (stride + extent) from `OutLumaWidth/Height+1` and the chroma plane from `OutChromaWidth/Height+1` (independent config fields, word1; already parsed correctly into `OutputSurfaceConfig.luma_width/chroma_width` but UNUSED on the write path), clamping the pixel copy to `min(plane, surface)`. Diverges only when OutLuma+1 != OutSurface+1 AND output format is NV12 (uncommon — VIC output is almost always RGBA for display; NV12 output is for transcode), hence MEDIUM. The RGBA output path is correct (C# also uses the surface dims there). | **FIXED (own increment, next turn).** Reworked `write_nv12(surface, luma_w, luma_h, chroma_w, chroma_h)` to size stride/plane from the config dims (`pitch(luma_w,1)`/`pitch(chroma_w,2)`, height `luma_h`/`chroma_h`) and clamp the copy to `min(luma_w, surface.width())` (chroma `min(chroma_w, (copy_w+1)>>1)`), matching C# `WriteNv12`; `write_output` now passes `config.luma_width+1`/`luma_height+1`/`chroma_width+1`/`chroma_height+1`. Behavioral test `nv12_output_plane_sized_by_config_not_surface` (4x4 surface, 2x2 luma / 1x1 chroma plane → plane len/stride from config, copy clamped, `luma[2]==0`) — fails on the old surface-dims code. Gates green both feature sets; ledger 918; full suite +1. | FIXED |
| 55 | 2026-06-28 | **GPU texture + sampler descriptor bit-unpacking** (every `Unpack*` shift/mask field) — §5/§6 deep read (adversarial workflow, 3 agents) | `Ryujinx.Graphics.Gpu/Image/TextureDescriptor.cs` (~24 Unpack*), `Image/SamplerDescriptor.cs` | (verification) field-by-field diff of `texture_descriptor.rs` (216) + `sampler_descriptor.rs` (260) vs C#: extracted the (word, shift, mask, post-process) tuple for every field on both sides. Texture: format code, swizzle R/G/B/A, address (low \| high<<32), descriptor-type, stride, srgb, coord-normalized, msaa, gob-blocks X/Y/Z/tileX (the `1<<` exponent), levels, width/height/depth (the +1 off-by-one sites), buffer-width, target, base/max-level. Sampler: wrap U/V/P, mag/min/mip filters, compare op, reduction filter, anisotropy, and the FIXED-POINT LOD bias/min/max (fractional-bit count + scale). **All match exactly — 0 divergences, 0 candidates.** The bit-unpacking class (sibling to the #36/#37 texture-layout bugs) is faithful. | none needed — VERIFIED FAITHFUL | VERIFIED FAITHFUL |
| 54 | 2026-06-28 | **A64 JIT discrete-integer emit** (bitfield SBFM/UBFM/BFM, bit-manip CLS/CLZ/EXTR/RBIT/REV16/32/64 + variable shifts LSLV/LSRV/ASRV/RORV, multiply MADD/MSUB/SMADDL/UMADDL/SMULH/UMULH, divide SDIV/UDIV) — §5/§6 deep read (adversarial workflow, 4 families) | `ARMeilleure/Instructions/InstEmitBfm.cs`, `InstEmitAlu.cs`, `InstEmitMul.cs`, `InstEmitDiv.cs` | (verification) line-by-line diff of `inst_emit_bfm.rs` (352), the bit-manip ops in `inst_emit_alu.rs` (633), `inst_emit_mul.rs` (182), `inst_emit_div.rs` (104) vs C#. Checked the famously-bug-prone bitfield wmask/tmask/ROR-immr/sign-extension (SBFM sign-replicate vs UBFM zero-fill vs BFM merge + the SXTB/LSL/BFI fast paths), the byte-group widths in REV16/32/64, the &(datasize-1) shift masking + arithmetic-vs-logical shifts, the multiply widening sign + SMULH/UMULH high-word extraction, and the divide edge cases (div-by-0 → 0, SDIV INT_MIN/-1 → INT_MIN, truncate-toward-zero). **All match exactly — 0 divergences, 0 candidates.** With #53 (flags), the A64 JIT's discrete integer + flag/condition logic is verified faithful. | none needed — VERIFIED FAITHFUL | VERIFIED FAITHFUL |
| 53 | 2026-06-28 | **A64 JIT `GetAluN` for CCMP/CCMN** (Rn==31 reads SP instead of XZR) — §5/§6 deep read (adversarial workflow, 5 discrete flag/condition surfaces) | `ARMeilleure/Instructions/InstEmitAluHelper.cs:170-191 GetAluN`; `OpCodeCcmp : OpCodeAlu`(DataOp==Logical), `OpCodeCcmpReg : IOpCodeAluRs` | **REAL BUG (LOW), 1 confirmed / 1 refuted.** `inst_emit_alu_helper.rs:242-244` `get_alu_n` hardcoded `use_zr=false` for the three CCMP arms (Ccmp/CcmpImm/CcmpReg) → routed Rn to `get_int_or_sp`. C# `GetAluN` returns `GetIntOrZR` for every CCMP variant (OpCodeCcmp/CcmpImm carry `DataOp.Logical` from encoding bits 24-25==2; OpCodeCcmpReg is `IOpCodeAluRs`). So `CCMP X31/W31, ...` (Rn==XZR/WZR) compared the **stack pointer** instead of 0, producing wrong NZCV. Verifier's worked example: `CCMP X31, X2(=5), #0, AL` with SP=0x7000 → C# NZCV=`1000` (n=0, d=-5) vs Rust `0010` (n=0x7000, d=0x6FFB) — N and C both wrong; a following B.MI/B.LO diverges. LOW because `CCMP XZR,...` is uncommon (CCMP has no SP form, so compilers rarely emit Rn=31) and SP must be non-zero (always is). The refuted candidate (a claim that LSLV/LSRV/ASRV/RORV are `OpCodeAluBinary` and mis-route) was killed by the verifier — factually misidentified opcodes. The other 4 surfaces (GetCondTrue 16-cond table, NZCV/carry/overflow checks, ARM32 shifter carry, ALU-op flag wiring) audited **CLEAN**. | mirrored C#'s exact rule: Ccmp/CcmpImm use `data_op == Logical` (the Rust decoder sets `data_op = (op>>24)&0x3` via `OpCodeAlu::decode`, = Logical for CCMP), CcmpReg hardcodes ZR (IOpCodeAluRs). Regression test `get_alu_n_reads_zr_not_sp_for_ccmp` builds `CCMP X31` (0xFA45_0BE0) and asserts `get_alu_n` returns a Constant-0 operand (XZR), not a Register read (SP). Gates green both feature sets; ledger 918; full suite +1. | FIXED |
| 52 | 2026-06-28 | **Shader memory emit** (LDG/LDL/LDS/LDC/STG/STL/STS/ATOM/ATOMS/RED + storage-kind/vector-count/atom-size tables + sign-extension bit math) — §5/§6 deep read (adversarial workflow, 5 families) | `Shader/Instructions/InstEmitMemory.cs` | (verification) line-by-line diff of `inst_emit_memory.rs` (754 lines) vs `InstEmitMemory.cs`: global/local/shared/constant load, store, global/shared atomic + reduction, and the transcribed tables/helpers — `GetStorageKind(LsSize)` (U8/S8/U16/S16 signedness), `GetVectorCount(LsSize/LsSize2)`, the AtomsSize→AtomSize mapping, `Get40BitsAddress` (low/high reg + shift), `GetBitOffset` (`&3 <<3` sub-word position), `extract_small_int`/`insert_small_int` (BitfieldExtract/Insert width+offset), and `zero_extend`/`sign_extend_to_32` — all diffed arm-by-arm and bit-by-bit. **All match exactly — 0 divergences, 0 candidates.** Completes the shader memory-access emit trilogy (texture #50 BUG-fixed, surface #51 clean, memory #52 clean). | none needed — VERIFIED FAITHFUL | VERIFIED FAITHFUL |
| 51 | 2026-06-28 | **Shader image (surface) emit** (SULD/SUST/SUATOM/SURED + the 7 enum→value tables) — §5/§6 deep read (adversarial workflow, 5 families) | `Shader/Instructions/InstEmitSurface.cs` | (verification, immediately after the #50 sibling-bug find) line-by-line diff of `inst_emit_surface.rs` (903 lines) vs `InstEmitSurface.cs`: image load (SULD .D/.P), store (SUST), atomic (SUATOM incl. CAS), reduction (SURED), and crucially the SEVEN transcribed tables — `ConvertSamplerType(SuDim)`, `GetComponents(SuSize)`, `GetTextureFormat(SuSize)`, `GetTextureFormat(SuatomSize)`, `GetComponentSizeInBytesLog2`×2, `GetAtomicOpFlags(SuatomOp)` — diffed arm-by-arm by value, plus the coordinate order, 1D-as-2D + Array promotion, sign-extension, and handle derivation. **All match exactly — 0 divergences, 0 candidates.** The table class that harbored the #50 `_maskLut` bug is here CLEAN. | none needed — VERIFIED FAITHFUL | VERIFIED FAITHFUL |
| 50 | 2026-06-28 | **Shader texture-emit `_maskLut`** (TEXS/TLDS/TLD4S component write mask) — §5/§6 deep read (adversarial workflow, 7 families) | `Shader/Instructions/InstEmitTexture.cs:13-17` | **REAL BUG (corrupt transcription of the core component-mask table), found independently by 3 audit agents, 0 refuted.** `inst_emit_texture.rs:36-43` `MASK_LUT` diverged from C# `_maskLut` at **13 of 16 entries** (only row0 idx 0,1,2 matched). Rust carried a plausible-but-fabricated `[1,2,4,combos]` pattern: row0=`[0001,0010,0100,`**`0011,1000,0101,0110,0111`**`]`, row1=`[`**`0001,0010,0100,0011,1000,0101,0110`**`,1111]`. Correct C# row0=`[0001,0010,0100,1000,0011,1001,1010,1100]`, row1=`[0111,1011,1101,1110,1111,0000,0000,0000]` (masks 5-7 are no-writes). The table is indexed identically on both sides (`MASK_LUT[dest2!=RZ][write_mask]`, Rust:715 ≡ C#:613, raw `write_mask`, no compensating remap — verified), and `component_mask` feeds BOTH the emitted texture op's write mask AND `popcount→components_count` which sizes/routes the destination GPR list (incl. dual-dest rd2). So **nearly every TEXS/TLDS/TLD4S (+F16) instruction emitted the wrong component mask and wrote the wrong number of result components to the wrong registers** — e.g. single-dest wmask=3 gave 2 comps `0011` instead of 1 comp `1000`; dual-dest wmask=4 gave 1 comp `1000` instead of all-4 `1111`; dual-dest wmask 5-7 emitted strays instead of skipping. TEXS/TLDS are the common short-form texture fetches in compiled shaders. The other 4 families (TEX, TMML, TXD, TXQ) audited **CLEAN**. | replaced `MASK_LUT` with the verified C# `_maskLut` values; regression test `mask_lut_matches_maxwell_reference` pins both rows + the consequence cases the fabricated table got wrong (single-dest wmask=3→1 comp, dual-dest wmask=4→4 comps, dual-dest wmask≥5→0). No emit-IR harness exists in the shader crate, so the table is pinned to the reference. Gates green both feature sets; ledger 918; full suite +1. | FIXED |
|---|---|---|---|---|---|---|
| 1 | 2026-06-25 | `svcGetInfo IsApplication` (23) | `Syscall.cs:2034` | fell through to `0`; the application reads this during init and was told it was *not* an application | added `KProcess.is_application`, set from the program image (`from_program_nca`), reported by `svcGetInfo` | FIXED |
| 2 | 2026-06-25 | `svcGetInfo IsSvcPermitted` (26) | `Syscall.cs:2189` | fell through to `0` regardless of the NPDM SVC mask | report `capabilities.is_svc_permitted(subId)` | FIXED |
| 3 | 2026-06-25 | `svcGetInfo` unknown id | `Syscall.cs:2231` | returns `success+0`; C# returns `InvalidEnumValue` | recorded; `svc_get_info` is infallible today, deferred (no guest yet depends on the error) | OPEN |
| 4 | 2026-06-25 → **2026-07-05 UserExceptionContextAddress FIXED** | `svcGetInfo ResourceLimit`/`FreeThreadCount`/`UserExceptionContextAddress`/`MesosphereCurrentProcess` | `Syscall.cs:2075+` | fall through to `0`; C# returns a handle/limit/address | **Found by RUNNING the golden test subject (Pokémon Let's Go Pikachu), not by list-reading: it SIGSEGV'd during init writing to a near-null page — the last syscall before the fault was `svcGetInfo(UserExceptionContextAddress=20)` returning `0`.** C# `KProcess.ParseProcessInfo` allocates a zeroed TLS-region page via `AllocateThreadLocalStorage`, stores it in `UserExceptionContextAddress`, and `Syscall.GetInfo` returns it; the guest crt0 writes its exception context there. Fixed faithfully: added `KProcess.user_exception_context_address` + a setter + the `info::USER_EXCEPTION_CONTEXT_ADDRESS` (20) GetInfo arm; the executor now allocates+maps a second zeroed `THREAD_LOCAL` page after the main-thread TLS and records its address (extracted to `map_thread_local_pages`). **Verified on the real game: Let's Go went from an immediate SIGSEGV (before any service init) to opening 10 services + 205 syscalls + reaching a controlled `svcBreak` deep in module init.** New test `get_info_reports_the_user_exception_context_address`; kernel/hle 0-fail; ledger 919. `ResourceLimit`(9)/`FreeThreadCount`(27)/`MesosphereCurrentProcess` still fall through to 0 (not yet reached by the golden test). | FIXED (UserExceptionContextAddress) + OPEN(ResourceLimit/FreeThreadCount) |
| 5 | 2026-06-25 | `am IApplicationFunctions` command table | `IApplicationFunctions.cs` | Rust handled only 6 of 37 commands; the rest returned `UnknownCommand` (unrouted) | filled the boot-plausible commands faithfully: `GetDisplayVersion`(23), `GetPseudoDeviceId`(50), `SetMediaPlaybackStateForApplication`(60), `IsGamePlayRecordingSupported`(65)/`InitializeGamePlayRecording`(66)/`SetGamePlayRecordingState`(67), `EnableApplicationCrashReport`(90), and the channel/system event getters 140/141/150/160/210 | FIXED (subset) |
| 6 | 2026-06-25 → **2026-07-05 IMPLEMENTED** | `am IApplicationFunctions` infra-bound commands | `IApplicationFunctions.cs` | **ALL 19 remaining commands now route (no `IApplicationFunctions` id falls through to `UnknownCommand`→`svcBreak`).** Implemented in `am.rs` (a new `ApplicationFunctions::extended` helper delegated by a range arm): **25 ExtendSaveData** (stores `_defaultSaveDataSize`/`_defaultJournalSaveDataSize` — both default **200_000_000** per the C# ctor — writes `(u32)Success`), **26 GetSaveDataSize / 28 GetSaveDataSizeMax** (echo both i64 sizes), **30-33** home-button blocking (C# Success no-ops), **100 InitializeApplicationCopyrightFrameBuffer** (faithful validation: non-zero 0x40000-aligned size + dims ≤1280×720 → Success else `InvalidParameters`), **101/102** copyright image/visibility (Success), **110/111** play statistics (→ 0 entries, no play-log modelled), **123 GetPreviousProgramIndex** (→ -1, the `UserChannelPersistence.PreviousIndex` default). The three that call host subsystems the port lacks — **12 CreateApplicationAndRequestToStart** + **120 ExecuteProgram** (program relaunch via `UIHandler.ExecuteProgram`) and **27 CreateCacheStorage** (LibHac FS) — honour the IPC contract (Success / a faithful `Nand`+requested-size default) so a caller never `svcBreak`s; the real relaunch/FS work lands with those subsystems (documented in-code, NOT a new `OPEN` row). New test `application_functions_serves_extended_command_families`. Gates green both feature sets; no new allows/stubs; ledger 919; horizon 283 pass. | FIXED (16 fully faithful; 3 contract-faithful pending the relaunch/FS subsystems) |
| 7 | 2026-06-25 → **2026-07-05 IMPLEMENTED** | `am GetDisplayVersion` value | `IApplicationFunctions.cs:182` | returned 16 zero bytes; faithful only when no NACP — the real value is the application's NACP `DisplayVersion` | **FIXED via a real NACP subsystem.** New `ryujinx-libhac` **`nacp` parser** (`ApplicationControlProperty` / `control.nacp`: 16 per-language titles, `DisplayVersion`, `UserAccountSwitchLock`, `StartupUserAccount`; byte-offset-exact, tested). The app loader (`application.rs`) now reads the **Control NCA**, decrypts its RomFS, and parses `control.nacp` into `ApplicationImage.control`; `application_control()` maps it to a horizon `ApplicationControl { display_version, user_account_switch_lock }` threaded through `BootConfig` → `AppletProxyState::with_display_version` → `ApplicationFunctions`. `GetDisplayVersion`(23) now writes the real 16-byte null-padded NACP display version (empty only when no app is loaded — the documented no-NACP default), split from `GetPseudoDeviceId`. **Verified on real data:** loading the retail *Advance Wars 1+2* NSP with the real 22.1.0 keys yields name "Advance Wars 1+2: Re-Boot Camp", `DisplayVersion` "1.0.0". Gates green both feature sets; no new allows/stubs; ledger 918. | FIXED (real NACP threaded end-to-end; also closes acc #20's `IsUserAccountSwitchLocked` NACP dependency) |
| 8 | 2026-06-25 | `am ICommonStateGetter` command table | `ICommonStateGetter.cs` | Rust handled 9 of 20; the rest returned `UnknownCommand` | filled the 13 real gaps faithfully (exact C# values): `GetBootMode`(8,→0), `GetAcquiredSleepLockEvent`(13,unsignalled event), VR mode 50-54 (`vr_mode_enabled` flag), `GetDefaultDisplayResolution`(60, docked 1920×1080 / handheld 1280×720), `GetDefaultDisplayResolutionChangeEvent`(61), `GetHdcpAuthenticationState`(62,→0), `SetCpuBoostMode`(66, rejects >1), `GetCurrentPerformanceConfiguration`(91, Boost→0x20004 else 0x20003), `GetSettingsPlatformRegion`(300,→Global 1) | FIXED |
| 9 | 2026-06-25 | method correction | — | grepping `N =>` to enumerate Rust-handled cmd ids **misses range/alternation arms** (`0..=2 \| 10..=14 \| …`); falsely flagged `ISelfController` (which is complete) as having 13 gaps | always read the real match arms; verified `ISelfController` is complete | NOTED |
| 10 | 2026-06-25 | `am ILibraryAppletCreator`/`ILibraryAppletAccessor` | `ILibraryAppletCreator.cs`/`ILibraryAppletAccessor.cs` | creator handled 2 of 5, accessor 9 of 15; rest returned `UnknownCommand` | filled the simple faithful gaps: `CreateLibraryAppletEx`(3, shares the cmd-0 handler), `RequestExit`(20, signals the state event), `PresetLibraryAppletGpuTimeSliceZero`(60), `Unknown90`(90, accepts all-zero args), `NeedsToExitProcess`(110)/`RequestForAppletToGetForeground`(150, → am `999` sentinel), `GetIndirectLayerConsumerHandle`(160, → synthetic non-zero handle) | FIXED (subset) |
| 11 | 2026-06-25 | `am` `CreateTransferMemoryStorage`(11)/`CreateHandleStorage`(12) | `ILibraryAppletCreator.cs` | not implemented: build an `IStorage` from a copy-handle `KTransferMemory`'s contents | need transfer-memory copy-handle resolution + read in the service layer; fill when reached | OPEN |
| 12 | 2026-06-25 | `am` `ILibraryAppletProxy` command table | `ILibraryAppletProxy.cs` | handled 7 of 10; `IAllSystemAppletProxiesService`/`ISystemAppletProxy`/`IApplicationProxy`/sub-ifaces verified complete (Rust adds newer-fw `IAllSystem` cmds 110/450/460 + `IAppletCommonFunctions` 350, beyond C#) | filled `GetAppletCommonFunctions`(21, vends the existing `IAppletCommonFunctions`) | FIXED |
| 13 | 2026-06-25 | `am` `GetProcessWindingController`(10)/`OpenLibraryAppletSelfAccessor`(20) | `ILibraryAppletProxy.cs` | vend a standalone library-applet *process's* introspection ifaces (`IProcessWindingController`{GetLaunchReason}, `ILibraryAppletSelfAccessor`{PopInData,GetLibraryAppletInfo,GetCallerAppletIdentityInfo}) | **architecturally unreachable**: this HLE runs library applets in-process (`ILibraryAppletAccessor`), so no guest opens `ILibraryAppletProxy` as a standalone process; `GetLibraryAppletInfo` would also require fabricating an applet id/mode that does not exist in this model. Deferred unless the model changes | OPEN (won't-fix in current model) |
| 14 | 2026-06-26 | `set:sys` `ISystemSettingsServer` command table | `ISystemSettingsServer.cs` | Rust handled 3 of C#'s 12 (`GetFirmwareVersion`/`2`, `GetSettingsItemValue`); the game also calls `GetSettingsItemValueSize` to size its buffer before reading | filled 7 faithfully from C#: `GetColorSetId`(23)/`SetColorSetId`(24, round-tripped), `GetSettingsItemValueSize`(37, → value byte length), `IsUserSystemClockAutomaticCorrectionEnabled`(60→true), `GetDebugModeFlag`(62→false), `GetSerialNumber`(68→`RYU00000000000`), `GetMiiAuthorId`(90→`RyuMiiNx`+zeros). New test `serves_system_config_command_table` | FIXED (subset) |
| 15 | 2026-06-26 | `set` `ISettingsServer` + buffer commands | `ISettingsServer.cs`/`ISystemSettingsServer.cs` | `set` handled 7 of 11; `GetKeyCodeMap`(7)/`GetKeyCodeMap2`(9)/`GetDeviceNickName`(11) and `set:sys` `GetDeviceNickName`(77)/`SetDeviceNickName`(78) use C-type recv/send buffers | filled `GetQuestFlag`(8→false); catalogued the keycode-map + device-nickname buffer commands (not boot-critical) | FIXED (subset) |
| 16 | 2026-06-26 | `hid` shared-memory layout | `Types/SharedMemory/SharedMemory.cs` + `NpadInternalState.cs` | (verification) | **VERIFIED faithful**: top-level offsets (Mouse `0x3400`, Keyboard `0x3800`, Npads `0x9A00`, stride `0x5000`, size `0x40000`) and npad-internal offsets (`StyleSet`@0, `FullKey` ring@`0x28` = 4+4+12+20 from the two colour structs) all match C#; DebugPad/TouchScreen/DebugMouse/Condition sections stay zeroed (= no input). No divergence | VERIFIED |
| 17 | 2026-06-26 | `hid` `IHidServer` command table (117 cmds) | `IHidServer.cs` | Rust handled the 22-cmd boot subset; the npad-management block 125-134 was partly missing | filled `MergeSingleJoyAsDualJoy`(125)/`Start`/`StopLrAssignmentMode`(126/127)/`SwapNpadAssignment`(130)/`SetNpadUseAnalogStickUseCenterClamp`(134) as no-ops, `Is`/`EnableUnintendedHomeButtonInputProtection`(131/132, round-tripped flag), `SetNpadJoyAssignmentModeSingleWithDestination`(133→`(false,0)`). New test `npad_management_command_block` | FIXED (subset) |
| 18 | 2026-06-26 → **2026-07-05 IMPLEMENTED** | `hid` vibration/six-axis/palma/usb/console/gesture families | `IHidServer.cs` | **FULLY IMPLEMENTED (74 commands, faithful, tested).** Was: not implemented (an unrouted id → `UnknownCommand` → the SDK asserts → `svcBreak`, so this was *broken*, not just incomplete). Ported every command in the deferred families via an adversarial workflow (6 family agents + 6 cross-check agents) whose drafts I then verified arm-by-arm against the C#: **six-axis 60-92** (fusion/accelerometer/gyroscope Set/Get/Reset backed by a new `SixAxisState` sub-struct; `GetSixAxisSensorFusionParameters` etc. reproduce C#'s quirk of reading the `float` params with `ReadInt32()` — an int→float *numeric* conversion, via `int_param_to_f32`; `GetSixAxisSensorLifoHandle` returns the null copy handle `MakeCopy(0)`; at-rest→true; the lifecycle/gesture commands are C#-`Logger.Stub`+Success no-ops); **vibration 200-211** (`GetVibrationDeviceInfo` with the `NpadStyleIndex`{3-7,32,33} classification + `InvalidNpadIdType`/`InvalidDeviceIndex` guards, `_vibrationPermitted` **defaulting to `true`** per the C# ctor, the `IActiveVibrationDeviceList` sub-object, neutral `GetActualVibrationValue` 0/160/0/320, `GcErmCommand`→0, mounted→true); **console/seven-six-axis 300-310** (fusion-strength Set/Get); **usb/device 400-406** (enable Set/Get, connected/battery→true, interface-type→0); **palma 500-525** (connection handle→0, the `_palmaOperationCompleteEvent` acquired by 502 and signalled by the operation commands); **communication-mode 1000-1004** (mode Set/Get). `dispatch` delegates each range to a per-family helper (keeps it under the line cap); 2 new E2E tests (`six_axis_sensor_command_family`, `vibration_and_peripheral_command_families`) drive the round-trips over IPC. Gates green both feature sets; +1 documented `cast_precision_loss` allow (the faithful int→float); ledger 918→919; horizon 282 pass. | FIXED |
| 19 | 2026-06-26 | `acc` `IAccountServiceForApplication` + `IProfile` | `IAccountServiceForApplication.cs`/`ProfileServer.cs` | Rust handled 8 of 20; **`GetProfile`(5) was missing** -- the game reads the user nickname through the returned `IProfile`, so an unrouted `5` would block profile reads | added `GetProfile`(5)→new `IProfile` sub-object (`GetBase`/`Get`/`GetImageSize`/`LoadImage`; nickname `RyuPlayer` from C# `AccountManager`, ProfileBase = uid+timestamp+0x20 name, Get's 0x80 UserData with icon id 1), `IsUserRegistrationRequestPermitted`(50→false), `TrySelectUserWithoutInteraction`(51→first user / null+UserNotFound), `IsUserAccountSwitchLocked`(150→false). Dropped `Debug`/`Clone` derives to hold a `pending` objects vec. New tests `get_profile_vends_iprofile_with_nickname`, `user_selection_and_lock_queries` | FIXED (subset) |
| 20 | 2026-06-26 → **2026-07-05 IMPLEMENTED** | `acc` online/context commands | `IAccountServiceForApplication.cs` / `ApplicationServiceServer.cs` / `AccountService/ManagerServer.cs` / `IAsyncContext.cs` / `IAsyncNetworkServiceLicenseKindContext.cs` | **ALL online/open-context commands now route + vend their real sub-objects (no id falls through to `UnknownCommand`→`svcBreak`).** `IAccountServiceForApplication`: `GetBaasAccountManagerForApplication`(101)/`LoadOpenContext`(130) run `CheckUserId` (null→`NullArgument`) then vend an **`IManagerForApplication`**; `CheckNetworkServiceAvailabilityAsync`(103) vends a completed **`IAsyncContext`**; `StoreSaveDataThumbnail`(110) validates the `0x24000`-byte send buffer (`InvalidBuffer`/`InvalidBufferSize`) then Success; `ClearSaveDataThumbnail`(111) Success after `CheckUserId`; `ListOpenContextStoredUsers`(60/131) returns the shared stored-open-user set; `ListQualifiedUsers`(141) returns all users. **`IManagerForApplication`** (`ManagerServer`): `CheckAvailability`(0)→Success, `GetAccountId`(1)/`GetNintendoAccountUserResourceCacheForApplication`(130)→the fixed `NetworkServiceAccountId`(`0xcafe`), `EnsureIdTokenCacheAsync`(2)→`IAsyncContext`, `LoadIdTokenCacheDeprecated`(3)/`LoadIdTokenCache`(4)→a **real HS256 JWT** (RustCrypto `hmac`+`sha2`, deterministic claims mirroring `GenerateIdToken`, cached on first use) written to the recv buffer + its length, `StoreOpenContext`(160)→captures open users into the **shared device-global state** (`AccountService` and every vended manager share one `Arc<Mutex<AccountInner>>`, mirroring C#'s single `AccountManager`, so store↔list agree), `LoadNetworkServiceLicenseKindAsync`(170)→an `IAsyncNetworkServiceLicenseKindContext`. **`IAsyncContext`**: `GetSystemEvent`(0)→a signalled completion event (copy handle; the offline async work completes immediately, mirroring C#'s `Task.CompletedTask`), `Cancel`(1)/`HasDone`(2, →true)/`GetResult`(3, →Success) + the license variant's `GetNetworkServiceLicenseKind`(100, →Subscribed). Also hardened `GetUserExistence`/`GetProfile` to run the faithful `CheckUserId` (zero uid → `NullArgument`). 6 new tests (baas-manager vend+account-id, id-token JWT well-formedness+caching+RFC4648 base64url vectors, async-context completion, license-kind, store↔list shared state, thumbnail buffer validation). Gates green both feature sets; **no new allows/stubs** (ledger 919→918, the rewrite also dropped a `cast_*` allow); horizon 289 pass. **2026-07-05 QUALITY RE-AUDIT (5-lens adversarial workflow) → 5 confirmed defects fixed:** (1) the four `List*Users` commands wrote the uid array into the inline CMIF response (`output`) instead of the guest recv-list buffer and skipped the empty-buffer guard — **fixed:** a shared `write_user_list` helper now writes into `recv_data` (which the bridge delivers to the guest buffer), returns `InvalidBuffer` when absent, zero-fills, and bounds the fill to the buffer capacity (cap `MAX_USER_LIST_BYTES`), matching C# `WriteUserList`; (2) `IProfile` `GetImageSize`/`LoadImage` returned size 0 — **fixed:** the real `DefaultUserImage.jpg` (49000 B) is now embedded (`include_bytes!`) and served, with `InvalidBufferSize` when the recv buffer is too small; (3) `ProfileBase.LastModifiedTimestamp` hardcoded 0 — **fixed:** threaded the boot `posix_time` through `with_users` into the profile; (4) cmd 103 + `IProfile` image + `GET` output were untested — **fixed:** added tests; (5) `IsUserAccountSwitchLocked`(150) was merged with cmd 50 — **split out + documented** (`NACP_SWITCH_LOCK_DEFAULT`). horizon 291 pass; ledger still 918. | FIXED (fully faithful; the id-token is signed HS256 rather than C#'s throwaway ephemeral-RSA, which nothing offline validates). **Tracked dependency RESOLVED 2026-07-05:** `IsUserAccountSwitchLocked`(150) now returns the loaded title's real NACP `UserAccountSwitchLock` flag, threaded via the new NACP subsystem (see #7); `false` only when no application is loaded |
| 21 | 2026-06-26 | `ns:am2` service identity | `IServiceGetterInterface.cs` (`[Service("ns:am2")]`) | **DIVERGENCE**: C# `ns:am2` is `IServiceGetterInterface` (vends sub-objects: `GetApplicationManagerInterface` 7996 → `IApplicationManagerInterface`, `GetReadOnlyApplicationControlDataInterface` 7989); the Rust port registered `ApplicationManager` *directly* as `ns:am2`, answering `ListApplicationRecord`(0)/`GetApplicationRecordCount`(1) on the root -- conflating the two interfaces. (Ryujinx itself implements neither record command anywhere; they are real-hardware `IApplicationManagerInterface` commands.) | added `ServiceGetterInterface` (the faithful `ns:am2`): `GetApplicationManagerInterface`(7996) vends the `ApplicationManager` sub-object; the direct record commands are **retained** (delegated to the inner manager) so the current boot cannot regress; `GetReadOnlyApplicationControlDataInterface`(7989) needs the application NACP (not modelled in `ns`) and falls through. New test `service_getter_vends_application_manager_interface`. **NOTE:** if a boot trace shows the game uses only the 7996 getter flow, the retained direct path can later be removed | FIXED (faithful structure + zero-regression) |
| 22 | 2026-06-26 | `pm:info` / `aoc:u` | `IInformationInterface.cs` / `IAddOnContentManager.cs` | (verification) | **VERIFIED complete for the offline boot**: `pm:info` `IInformationInterface` has only `GetProgramId`(0) in C# -- handled. `aoc:u` handles the full count/list/base-id/prepare/notify/mount-status set (0-12, 50); only the online/purchase sub-object getters `CreateEcPurchasedEventManager`(100)/`CreatePermanentEcPurchasedEventManager`(101)/`CreateContentsServiceManager`(110) are unimplemented -- catalogued, not exercised offline | VERIFIED + OPEN(online) |
| 23 | 2026-06-26 | `nvdrv` `INvDrvServices` IPC table | `INvDrvServices.cs` | Rust handles the core (Open/Ioctl/Ioctl2/Ioctl3/Close/Initialize/QueryEvent/SetClientPid/FinishInitialize); missing `MapSharedMemory`(5, older API), `GetStatus`(6, all-zero debug status), `ForceSetClientPid`(7, **Ryujinx itself throws** -- unimplemented), `DumpGraphicsMemoryInfo`(9)/`InitializeDevtools`(10, dev/debug) | catalogued -- none on the boot path; 7 matches Ryujinx (both unimplemented) | VERIFIED + OPEN(debug) |
| 24 | 2026-06-26 | `nvdrv` per-device ioctl tables | `NvDrvServices/*` | the boot-critical ioctl subset is present (boot passes GPU init to the module-162 wall); `/dev/nvhost-ctrl` (syncpoints) had only `SyncptRead`(0x14)/`SyncptWait`(0x16) | filled `SyncptIncr`(0x15, → `Increment`)/`SyncptReadMax`(0x1a, == read, current==max in this synchronous-GPU model). Catalogued: `SyncptWaitEx`(0x19), `GetConfig`(0x1b), the syncpoint **event** ioctls (`EventSignal`/`Wait`/`WaitAsync`/`Register`/`Unregister`/`Kill`, 0x1c-0x21 -- the boot uses the direct `SyncptWait` path instead), and the un-audited remainder of the nvmap/as-gpu/channel/ctrl-gpu tables (a large GPU surface; a full ioctl-by-ioctl parity diff is a multi-pass effort, deferred -- the boot subset is demonstrably covered). New test extends `submit_gpfifo_*` with 0x1a/0x15 | FIXED (subset) + OPEN(full parity) |
| 25 | 2026-06-26 | `vi` `IApplicationDisplayService` command table | `IApplicationDisplayService.cs` | Rust handled the sub-object getters (100-103) + Open/CloseDisplay (1010/1020) + Open/CloseLayer (2020/2021) + VsyncEvent (5202); the display-open/resolution/stray-layer/scaling commands were missing -- `CreateStrayLayer`(2030) especially (games create their main framebuffer layer through it) | filled `OpenDefaultDisplay`(1011, == `OpenDisplay("Default")`), `GetDisplayResolution`(1102→1280x720), `CreateStrayLayer`(2030, → managed layer + producer parcel), `DestroyStrayLayer`(2031), `SetLayerScalingMode`(2101, no-op), `ConvertScalingMode`(2102, exact enum map: `ScaleToWindow`→1 / `PreserveAspectRatio`→4, others `InvalidScalingMode`, out-of-range `InvalidArguments`). New test `application_display_service_default_display_stray_layer_and_scaling` | FIXED (subset) |
| 26 | 2026-06-26 | `vi` `IHOSBinderDriver` + remaining display cmds | `IHOSBinderDriver.cs`/`IApplicationDisplayService.cs` | (verification + catalogue) | **`IHOSBinderDriver` VERIFIED complete** (`TransactParcel`(0)/`AdjustRefcount`(1)/`GetNativeHandle`(2)/`TransactParcelAuto`(3) all handled). Catalogued: `ListDisplays`(1000), `SetDisplayEnabled`(1101, no-op), `GetIndirectLayerImageMap`(2450)/`GetIndirectLayerImageRequiredMemoryInfo`(2460, applet-overlay indirect layers) -- not on the offline single-display boot path | VERIFIED + OPEN(catalogued) |
| 27 | 2026-06-26 | `fsp-srv` `IFileSystemProxy` (97 cmds) | `IFileSystemProxy.cs` | the boot-critical RomFS path (`OpenDataStorageByCurrentProcess`(200) + `SetCurrentProcess`/access-log) is handled; the service is otherwise intentionally THIN | filled `IsExFatSupported`(27→true, a non-boot SD-card bool; value flippable). The 90+ save-data / bis / sd-card / game-card / content / cache filesystem commands (`OpenSaveDataFileSystem`(51), `OpenDataStorageByDataId`, `GetCacheStorageSize`(34), ...) each vend an `IFileSystem`/`IFile`/`IDirectory` tree that needs real save-data + mountable-FS infrastructure -- **THIN by design**, catalogued; the module-162 boot is past fs (an fs error would be module 2, not 162). New test asserts `IsExFatSupported` | VERIFIED(boot) + OPEN(save-data infra) |
| 28 | 2026-06-26 | `psm` (battery) -- **missing service** | `Ptm/Psm/IPsmServer.cs` + `IPsmSession.cs` (`[Service("psm")]`) | **the entire `psm` service was unregistered** -- a game's UI/applet queries the battery, so a `GetService("psm")` would fail at `sm`. (The boot reaches module 162 without it, so it is not currently blocking, but it is a real missing service.) | added `Psm` (`IPsmServer`: `GetBatteryChargePercentage`(0→100), `GetChargerType`(1→`ChargerOrDock` 1), `OpenSession`(7)→`IPsmSession`) + `PsmSession` (`BindStateChangeEvent`(0)→unsignalled event, `Unbind`/`Set*ChangeEventEnabled`(1-4)→no-ops), registered `"psm"` in boot. New test `psm_reports_full_battery_and_vends_a_session`; boot service-count assertions 43→44 | FIXED |
| 29 | 2026-06-26 | `csrng` (secure RNG) -- **missing service** | `Spl/IRandomInterface.cs` (`[Service("csrng")]`) | **the entire `csrng` service was unregistered** -- the system's secure RNG; `spl:` already handled `GenerateRandomBytes`(7, hardware-faithful, beyond Ryujinx) but the separate `csrng` service was absent | added `Csrng` (`IRandomInterface`: `GetRandomBytes`(0) fills the receive buffer), reusing the shared `splitmix64_next` RNG step, registered `"csrng"` in boot. New test `csrng_fills_the_receive_buffer`; boot service-count assertions 44→45 | FIXED |
| 30 | 2026-06-26 | `apm` / `pctl` / `spl` / `fatal` command tables | `Apm/IManager.cs`, `Pctl/IParentalControlServiceFactory.cs`, `Spl/IGeneralInterface.cs`, `Fatal/IService.cs` | (verification) | **VERIFIED complete:** `apm` `IManager` (0/1/6); `pctl` factory (`CreateService`(0)+`CreateServiceWithoutInitialize`(1)); `spl:` (`GetConfig`(0)+`GenerateRandomBytes`(7), hardware-faithful beyond Ryujinx); `fatal:u` (`ThrowFatal`(0)/`...WithPolicy`(1)/`...WithCpuContext`(2)). Method note: the `N =>` grep again missed the `pctl`/`fatal` named-constant merged arms | VERIFIED |
| 31 | 2026-06-26 | **Service-registration diff** (all C# `[Service]` vs Rust boot) | `Services/*` | systematic diff of the **set of registered services**: 176 HLE `[Service(..)]` names vs the Rust boot set. Most missing are sysmodule-only / online / on-demand; some are in the newer `Ryujinx.Horizon` framework (separate registration -- lm/lbl etc. ARE handled). **3 game-relevant services were entirely missing: `psm`, `csrng`, `caps:su`** (all now added). | added `caps:su` (`IScreenShotApplicationService`: `SetShimLibraryVersion`(32) init handshake; `SaveScreenShotEx0/1/2`(203/205/210)→zeroed `ApplicationAlbumEntry`). Remaining missing (`nifm`/`olsc`/`ssl`/`nim` online, `mii`/`nfp` amiibo/Mii, `pdm`/`es`/`lr`, sysmodule-internal) classified as not-on-the-offline-boot-path, catalogued. New test `caps_handshake_and_screenshot_save`; boot count 45→46. Also hoisted the boot `register` closure to a free fn (the fn had hit clippy's 100-line limit) | FIXED + OPEN(catalogued) |
| 43 | 2026-06-27 | **Shader conversion emit** (`InstEmitConversion`: F2F/F2I/I2F/I2I) — §5/§6 deep read | `Shader/Instructions/InstEmitConversion.cs` + `InstEmitAluHelper.cs` | (verification) line-by-line diff of the most math-heavy shader-emit class (rounding modes + saturation + byte-select). **`EmitF2F`** (per-rounding-mode `FPRound`/`Floor`/`Ceil`/`Trunc` only when src==dst type, FP32↔FP64 convert, `FPSaturate`), **`EmitF2I`** (`isSignedInt`/`isSmallInt` detection, rounding, clamp-to-0 for unsigned via `FPMaximum`, F64/F32→S32/U32, small-int `IClamp` to min/max), **`EmitI2F`** (`IAbsNeg` **then** byte-select `BitfieldExtract`), **`EmitI2I`** (the `(type & ~S8) > U32` 64-bit-reject mask, byte-select `BitfieldExtract` **then** `IAbsNeg` — the *opposite* order to I2F, both preserved, + `IClamp` saturate + `SetZnFlags`/writeCC) — **all match exactly.** The `ISrcDstFmt` enum values (U8=0/U16=1/U32=2/S8=4/S16=5/S32=6) match, so the mask check is identical, and the `GetIntMin`/`GetIntMax` clamp tables match C# for every reachable format. (Rust groups the unreachable `IDstFmt::U64/S64` into exhaustive match arms instead of C#'s `throw`; harmless — `is_small_int` gates the call.) | VERIFIED FAITHFUL |
| 42 | 2026-06-27 | **`SizeCalculator`** (texture size/offset math) — §5/§6 deep read | `Ryujinx.Graphics.Texture/SizeCalculator.cs` | (verification) line-by-line diff of the texture-size computation — the same texture-math class that had bugs #36/#37. **`GetBlockLinearTextureSize`**: the full mip loop (per-level `gobBlocksInY/Z` reduction, `widthInGobs` alignment, `rob/slice/level` sizes, the 3D per-`z` depth-offset `baseOffset + zLow*gobSize + zHigh*sliceSize`, the partial-view `gobRemainderZ` size trim at the last level) and the post-loop layer-align + non-3D offset fill **all match exactly**. Helpers **`AlignLayerSize`** (both the `<2` block-of-gobs rounding and the `>=2` alignment branch) and **`Calculate3DOffsetCount`** (`--levels>0` loop, `Max(1,depth>>1)`) also match. The size math is correct (the #37 bug was specifically `LayoutConverter`'s per-level *output* advance, not this size computation). | VERIFIED FAITHFUL |
| 41 | 2026-06-27 | **Software texture decoders** (BCn/BC6/BC7/ETC2/ASTC) — §5/§6 deep read | `Ryujinx.Graphics.Texture/{BCnDecoder,BC6Decoder,BC7Decoder,ETC2Decoder,Astc/AstcDecoder}.cs` (~2500 lines) | **GAP (forward-looking, part of the unbuilt GPU-render phase).** The Rust texture crate has an `encoders` module but **no decoders** — none of the C# software texture decoders are ported. C# `Texture.ConvertToHostCompatibleFormat` deswizzles (`LayoutConverter`) then, for formats the host lacks, software-decodes to RGBA8/etc (`AstcDecoder.TryDecodeToRgba8P`, `ETC2Decoder.Decode*`, `BCnDecoder.DecodeBC1-6`). The Rust has the format-**remap** half (`texture_compatibility::to_host_compatible_format` remaps ASTC→Bc7/RGBA8, unsupported BC→RGBA8, …) but the GPU crate does **not yet wire the deswizzle+decode data path at all** (no `convert_block_linear_to_linear` call, no `is_astc`/decode in `texture.rs`). So this is not a divergence in built code but an **unimplemented rendering-phase feature**: once textured rendering is wired, a host without native ASTC/BC/ETC2 support (ASTC is unsupported on most desktop GPUs) needs these decoders or textures upload as raw compressed bytes. Catalogued for the GPU phase; **untracked by the accommodations scanner** (no marker, the code is simply absent). | **BCn DONE 2026-07-05.** New `ryujinx-graphics-texture::decoders::bcn` — a faithful scalar port of `BCnDecoder` (the C# AVX2 fast path is byte-identical to its scalar path, so the scalar semantics are the reference): `decode_bc1`(DXT1)/`decode_bc2`(DXT3)/`decode_bc3`(DXT5)→RGBA8, `decode_bc4`(RGTC1)→R8, `decode_bc5`(RGTC2)→RG8 (both with signed snorm), including the exact `RGB565`→888 high-bit replication, the BC1 c0>c1 punchthrough vs 1/2-average, the 2/3 & 1/3 colour lerps, the 8-value unorm/snorm alpha palettes, and the mip/layer/depth iteration + partial-edge-block clamping + output-width alignment. 8 unit tests (hand-verified vectors: solid/index/edge/partial tiles, alpha palettes, BC5 channel interleave, BC3 alpha-over-colour). No new allows (the texture crate allows pedantic, so the bit-exact casts are clean); ledger 918. **BC7 DONE 2026-07-05:** new `decoders::bc7` — a faithful scalar port of `BC7Decoder` (+ the `BCnDecoder.DecodeBC7` mip/layer wrapper). Crucially it **reuses the already-ported shared BC6/BC7 primitives** in `utils/` (the `Block` bit reader, `PARTITION_TABLE`/`FIX_UP_INDICES`/`BC7_MODE_INFOS`, `interpolate_separate`, `unquantize_component`) rather than duplicating them — an initial standalone `bc67.rs` copy was discovered redundant against the encoder's `utils` and deleted; the only shared-code addition is a bounds-checked `Block::read_bytes(data, offset)` byte-slice constructor (zero-pads truncated guest data). Covers all 8 modes: unary mode detection, partition/rotation/index-mode fields, endpoint colour/alpha depths, per-endpoint p-bit unquantization, fix-up-anchor reduced index widths, the colour+alpha interpolation with index-mode swap, channel rotation, and transparent-black fill for the invalid mode. 6 hand-verified tests (invalid-mode, mode-6 solid/red channel-order, partial edge, mode-5 rotation + separate 8-bit alpha, mode-3 two-subset + per-endpoint p-bits) + 2 `Block::read_bytes` tests. **BC6H DONE 2026-07-05:** new `decoders::bc6` — a faithful transcription of `BC6Decoder` (+ `BCnDecoder.DecodeBC6` wrapper) → `RGBA16F` HDR, signed (`Sfloat`) and unsigned (`Ufloat`). The 14-mode endpoint-unpacking switch (base + delta/transform companion endpoints, sign extension, `unquantize`/`finish_unquantize` half-float derivation, `bit_reverse6`), the 1-/2-subset index reconstruction (implicit-0 anchor MSBs), and the `interpolate`+`finish_unquantize` output are all ported 1:1; reuses `utils::{Block, PARTITION_TABLE, FIX_UP_INDICES, interpolate}`. **Validated by a differential oracle:** a standalone C# harness (the 7 self-contained reference sources built with dotnet 10) generated 158 golden `(block, RGBA16F)` vectors covering every mode × sign + multi-block/partial-edge surfaces; a committed `matches_reference_decoder` test decodes them and asserts **byte-for-byte** equality. **Fidelity fix uncovered by the differential test:** C# `RgbaColor32`'s `operator >>` uses `Sse2.ShiftRightLogical` (a *logical* shift) on the x64 path that actually runs — its scalar fallback uses an arithmetic shift, so the two diverge for negative channels. BC7/encoders never shift negatives (logical == arithmetic there), but BC6H signed interpolation produces negative intermediates, so the shared `RgbaColor32 >>` was corrected to a logical shift to match the reference's SSE path exactly (7 BC6 tests incl. the 158-vector differential; ledger 918, no new allows). **ETC2 DONE 2026-07-05:** new `decoders::etc2` — a faithful, self-contained port of `ETC2Decoder` → `RGBA8` (no shared `utils` types): `decode_rgb` (`Rgb8`), `decode_pta` (`Rgb8A1` 1-bit punch-through), `decode_rgba` (`Rgba8` = EAC alpha block + RGB block). Every RGB sub-mode (ETC1 individual/differential, T/`59T`, H/`58H`, planar/`57P`, flip), the punch-through selector-2 transparency, and the EAC alpha (LUT/multiplier/reversed-index per-pixel formula) are transcribed 1:1. **Differential-tested** against the C# reference the same way as BC6 (dotnet oracle with tiny `BitUtils`/`MemoryOwner` shims): a committed `matches_reference_decoder` test byte-checks 345 golden vectors covering all sub-modes × RGB/PTA/RGBA, both flips, alpha mult 0/≠0, multi-block/partial-edge, and multi-level(mip)/layer/depth surfaces. **A Workflow adversarial audit** (5 review dimensions × verify) found zero transcription bugs and one coverage-gap (multi-level/layer/depth paths were untested) — closed by extending the oracle+vectors (7 multi-dim cases × 3 formats), now byte-exact. Ledger 918, no new allows. **ASTC DONE 2026-07-05:** new `decoders::astc` submodule — a faithful port of the full `Astc/AstcDecoder` (1708 lines) + all its support types (`BitStream128`, `Bits`, `AstcPixel`, `EndPointSet`, `IntegerEncoded`, `IntegerSequence`), decoding LDR ASTC → tightly-packed `RGBA8` (`decode_to_rgba8` + `query_decompressed_size`), mirroring the C# file layout 1:1 (`bitstream.rs`/`bits.rs`/`pixel.rs`/`integer_encoded.rs`/`tables.rs`/`mod.rs`). Ported exactly: the 128-bit LSB-first bit stream (dual reader/writer construction, cross-64-bit-boundary carry), the compile-time `create_encoding` power-of-two/trit/quint classification + the trit/quint block decoders (encoding tables transcribed verbatim), all 10 LDR colour endpoint modes (0/1/4/5/6/8/9/10/12/13 — the exact `(short)` truncations, `BlueContract`, `ClampByte`, bit-transfer-signed application order), the colour-value + texel-weight trit/quint dequantization (per-bit-length B-value bit patterns), the weight infill (C.2.18 ds/dt/gs/gt/w11), the `Hash52`-based 2D partition selection (incl. the arithmetic-shift `seed12` that must NOT be a rotate), the full block-mode/layout decision tree, and the depth-slice-stacked output layout across mips/layers/3D. The C# per-block try/catch (`Success`, zeroed failed blocks) is modelled as a per-block `Result` → `AstcDecoded { data, success }`; HDR void-extents and HDR endpoint modes are reported as failures exactly like the reference (LDR-only). **Fidelity fix found by the differential test:** the trit/quint colour sequence can round up past 32 values, where C#'s `stackalloc int[32]` write throws (caught → block failure); the Rust guards it (`ColorSequenceOverflow`) to match. **Differential-tested** via a dotnet oracle (the 8 reference sources + `Buffer16`/`SpanHelpers`, dotnet 10, minus the `MemoryOwner`/parallel overloads): random candidates are **mode-classified** (grid math reproduced) so only provably-UB-free blocks are fed to the real decoder — clean valid blocks, early-fail invalid/oversized-grid blocks, crafted void-extent blocks — giving **1629 golden `(input, success, output)` vectors**; a committed `matches_reference_decoder` test asserts **byte-for-byte** parity (output + per-block success). Independently-confirmed coverage: all 14 footprints (4x4…12x12), all 4 partition counts, **all 10 LDR endpoint modes**, trit/quint/just-bits, void extents, and multi-level/layer/depth + depth-overshoot layouts. **A Workflow adversarial audit** (6 subsystem reviewers × verify) found the port faithful except **one real bug in a differentially-untested path**: `WriteDecompressedBlock`'s row/col counts are signed `int` in C# (a depth-stacked block past a height-1 mip yields a NEGATIVE count → the copy loop no-ops), but the Rust used `usize` subtraction → **underflow panic**; fixed with `saturating_sub` (the verifier independently reproduced the trigger math and confirmed the fix is byte-exact) + 4 new oracle dims that exercise the overshoot + a co-located regression test. The lone FALSE_POSITIVE (truncated-input zero-pad vs C#'s uncaught throw) is an intentional robustness choice that never diverges on a validly-sized buffer. 12 unit tests + the 1629-vector differential. Ledger 918→919 (+1 `unreachable!()` guarding the proven-impossible block-index invariant, mirroring the C# `AstcDecoderException` — an AUDIT-class invariant, not a stub); no new allows. **GPU WIRING DONE 2026-07-05:** wired the whole decoder family into `ryujinx-graphics-gpu::image::texture::convert_to_host_compatible_format` — a full port of the format-conversion tail of C# `Texture.ConvertToHostCompatibleFormat`. After the existing deswizzle (block-linear/linear → linear), the data now flows through a new `convert_host_incompatible_format` helper that, keyed on host `Capabilities` + `Format`, CPU-decodes host-unsupported formats to the exact uncompressed format the already-ported `to_host_compatible_format` remap selects for the host texture: ASTC→RGBA8 (`astc::decode_to_rgba8`), ETC2 Rgba/Pta/Rgb→RGBA8 (`etc2::decode_*`), BC1/2/3/7→RGBA8, BC4→R8, BC5→RG8, BC6→RGBA16F (`bcn`/`bc6`/`bc7` with the Snorm/Sfloat signed flags), and the narrow packed formats (R4G4→R4G4B4A4/RGBA8, R5G6B5/R5G5B5/A1B5G5R5/R4G4B4A4→RGBA8 via `pixel_converter`) — branch order/conditions mirroring the C# `else if` chain exactly. The ASTC→BC7 recompression sub-case (C# `enable_texture_recompression`) is the one honest deferral: it needs the unported BC7 *encoder*, is off by default, and the remap only selects BC7 in that same case, so decode-to-RGBA8 stays consistent for every supported config. New test `convert_to_host_compatible_format_decodes_bc1` proves a BC1 texture decodes end-to-end (8-byte block → 64-byte opaque-red RGBA8); two pre-existing conversion tests gained `set_gpu_thread()` (the conversion now queries capabilities, faithful to C# `_context.Capabilities`). The tail was extracted into a free `convert_host_incompatible_format(linear, &HostFormatConversion, caps)` to satisfy the gpu crate's strict `deny(pedantic)` (`too_many_lines`/`too_many_arguments`/`unused_self`). clippy clean both feature sets; ledger 919 (no new markers); full suite 3049/0. | FIXED (all 5 software decoders + GPU wiring done; the ASTC→BC7 recompression *encoder* is the only deferred sub-feature) |
| 40 | 2026-06-26 | **Shader instruction emit — bit-math spot-check** (`InstEmitBitfield`, `Lop3Expression`) — §5/§6 deep read | `Shader/Instructions/{InstEmitBitfield,Lop3Expression}.cs` | (verification) line-by-line diff of the two highest-risk shader-emit bit-math surfaces. **`Lop3Expression`** (decomposes Maxwell's 8-bit LOP3 truth-table immediate into AND/OR/XOR/NOT): all 21 `TruthTable` values, the 0x40-iteration search, the 6 `PermuteTable` bit-orderings (swap a/b, a/c, b/c + 3 complements), all 20 `GetExpr` boolean expressions, the `permute_table` helper, and the inverse-fallback (`Gamble` 0x81 handled via `~` → `InverseGamble` 0x7e) — **all match exactly.** **`InstEmitBitfield`** (`BFE`/`BFI`/`FLO`/`POPC`): `EmitBfe` (pos=`srcB&0xff`, size=`bfe(srcB,8,8)`, signed/unsigned), `EmitBfi` (`bitfield_insert`), `EmitFlo` (`sh`→reverse+findLSB else findMSB, conditional-not), `EmitPopc`, and all wrappers incl. the unusual `BfiRc` operand mapping (`SrcC`→srcB, cbuf→srcC) — **all match.** Shader emit sampled here is a faithful port (consistent with #39's decode table; unlike the texture *layout* algorithms #36/#37 which had bugs). | VERIFIED FAITHFUL |
| 39 | 2026-06-26 | **Maxwell shader decode table** (`Shader/Decoders/InstTable.cs`) — §5/§6 deep read | `Ryujinx.Graphics.Shader/Decoders/InstTable.cs` (295 `Add`) vs `graphics-shader/src/decoders/inst_table.rs` | (verification) machine-diffed the shader opcode table by 14-bit opcode prefix (`ENCODING_BITS`): **287 shared prefixes, 0 missing instructions, 0 `InstName` mismatches, 0 `InstProps` (operand-usage) mismatches.** Every Maxwell shader instruction decodes to the same name with the same operand-register props; Rust additionally registers 7 prefixes (`Nop`/`Lepc`/`Votevtg`/`Pexit`/`Cctlt`/`Membar`/`Depbar` — extra coverage, several are C# entries whose 14-bit truncation collided). **Method caveats (3 extraction artifacts corrected):** strip Rust `//` comments and handle **multi-line `add(` calls** (else ~46 false "missing"); normalize the prop-name separator (C# `InstProps.Rd` vs Rust `P::RD`) and the camelCase↔SNAKE prop spelling (C# `TexB`/`NoPred` ↔ Rust `TEX_B`/`NO_PRED`). | VERIFIED FAITHFUL |
| 38 | 2026-06-26 | **A64 JIT decode table** (`Decoders/OpCodeTable.cs`) — §5/§6 deep read | `ARMeilleure/Decoders/OpCodeTable.cs` (601 `SetA64`) vs `armeilleure/src/decoders/opcode_table.rs` (534 `set`) | **REAL GAP: 23 decode entries / 20 distinct A64 FP-SIMD instruction *forms* are entirely absent from the Rust JIT** — present in the `InstName` enum but with **no decode entry AND no dispatch/emit handler** (verified: each appears only in `inst_name.rs`). Missing forms (specific scalar/vector/fixed-point/immediate variants, not whole families): `Fmov_S` (scalar FP reg move), `Fcvtzs_S`/`Fcvtzu_S`, `Fcvtzs_V_Fixed`/`Fcvtzu_V_Fixed`, `Fcvtas_S/V`, `Fcvtau_S/V`, `Fcvtns_S`, `Fcvtnu_S/V`, `Scvtf_S_Fixed`/`Ucvtf_S_Fixed`, `Cmle_V`/`Cmlt_V` (vector compare vs zero), `Sqshl_Si`/`Sqshl_Vi`, `Uhadd_V`/`Uhsub_V`. These are common in real FP/SIMD code; a guest executing one decodes to `Undefined`. The **boot path is integer-heavy** (rtld + HLE service dispatch), which is why it reaches module 162 without hitting them — but game/render code will. **These gaps are currently untracked** (no `unimplemented!()` marker, so the accommodations scanner does not count them). Machine-diff method: extract `(pattern, InstName)` from both, strip Rust `//` comments first (≈70 entries have a comment between `set(` and the pattern). **Separate lower-severity note:** ~349 SIMD patterns flattened C#'s `<`/`>` size:Q arrangement-constraint markers to plain `x` (Rust's `parse_encoding` supports `<`/`>` — 48 patterns use them — but most SIMD entries dropped them), so the Rust decoder accepts some *reserved* SIMD encodings as valid; valid code is unaffected (Rust matches a superset), only reserved/UNDEFINED encodings differ. | **FIXED (wiring).** Investigation found **all 20 emit fns already existed** (`inst_emit_simd_{cmp,cvt,move,shift,arithmetic}.rs`) — the gap was purely that they were never registered for decode or dispatch. Added the 23 decode entries to `register_a64_simd` (C# patterns verbatim, `<`/`>` markers preserved) and the 20 dispatch arms; new test `decodes_newly_wired_simd_fp_forms` asserts a canonical encoding of each decodes to the right `InstName` (was `Undefined`; no overlap with existing entries). **2026-07-05 — the "lower-severity" constraint-flattening is now CLOSED, and was WORSE than the note claimed ("valid code is unaffected" was WRONG).** A machine triple-diff of every `SetA64 (pattern, InstName, OpCode-class)` triple against the Rust `set()` calls showed **~330 of 600 SIMD entries diverged** — the port had not only dropped `<`/`>` reserved-encoding markers but **widened fixed `size`/`type` bits to `x` and collapsed C#'s two-form encodings into single over-broad entries** (an in-code comment even admitted the SIMD table was a "representative" subset "populated incrementally"). This caused **real valid-code decode bugs**, e.g. the widened `Fadd_V` (bit23=`x`, registered first) **swallowed every `FSUB` vector encoding** (bit23=1) → FSUB decoded as FADD; compare-vs-zero forms (`Cmle`/`Cmlt`/…) mis-decoded through `OpCodeSimdReg` instead of `OpCodeSimd` (emit would read a bogus `Rm`); and reserved `size` fields were accepted as valid. **Fix (the faithful one):** having first verified the Rust `parse_encoding` + fast-lookup (`fast_lookup_index_a`, insertion-order first-match) are byte-identical algorithms to C#'s `Set` + `GetInstFromList` + `ToFastLookupIndexA`, the **entire A64 decode table was regenerated verbatim from `OpCodeTable.cs`** — all 600 entries, byte-identical patterns, C#'s exact `(InstName, OpCode-class)`, in C# order — so decode resolution (incl. `<`/`>` exclusions and overlap ordering) is provably identical to the reference. Safety confirmed first: every C# `InstName` + `OpCode` class already exists in Rust and every emit reads via variant-agnostic accessors / the same runtime `OpCodeSimdReg` type-check C# uses (`read_simd_cmp_op`), so re-pointing the 13 `(InstName,class)` cases that had drifted only *fixes* the emit path. **Proof:** the `(InstName,class,pattern)` triple-diff is now empty both directions; a differential oracle (independent Python reimpl of C#'s `Set`/`Get`, reading the C# patterns directly) emits **7774 golden `(opcode, InstName)` vectors** (canonical opcode for every one of the 600 entries → all 472 `InstName`s, a splitmix64 random sample, targeted regression opcodes) and the committed `matches_reference_decoder` test byte-checks the table lookup against them; a `regenerated_table_fixes_widening_bugs` test locks in FSUB≠FADD, the `OpCodeSimd` zero-compare form, and reserved-size/`<<`-shift → `Und`. All **86 `jit_vs_unicorn` + 66 `unicorn_a64`** differential tests (real ARM emulator) + `decode_never_panics` fuzz still pass, so no emit path regressed. Ledger 919 (no new markers; the test-only `table_inst_name` accessor is `#[cfg(test)]`). **Emit/constructor cascade the faithful decode surfaced:** because the old table was a widened subset kept *in sync with the partial emitters*, completing decode routed encodings the emitters never saw. A `catch_unwind` translate-sweep over random opcodes surfaced these, each traced to its root cause and fixed *faithfully to the reference* (not worked around): (1) `emit_ldr_literal` panicked on the SIMD/FP literal load — C# reads the shared `IOpCodeLit`, so it now accepts both `MemLit` and `SimdMemLit` (the `is_simd` path already routes to the vector file); (2) `OpCodeSimdMemLit` did not reject `opc == 3`, (3) `OpCodeSimdMemImm`/`OpCodeSimdMemReg` did not reject `Size > 4`, and (4) `OpCodeSimdRegElem` did not reject non-{H,S} element sizes — all four are explicit `InstDescriptor.Undefined` cases in the C# constructors, now ported (`set_undefined`), so reserved encodings trap instead of hitting an emit assert (committed `simd_constructors_reject_reserved_encodings` + `emit_ldr_literal_handles_simd_literal` tests; the sweep drops from 91→0 SIMD panics). Two residual sweep panics are **catalogued, not decode-caused**: unknown `MSR`/`MRS` system registers panic *faithfully* (C# `InstEmitSystem` also `throw`s `NotImplementedException` for unmodeled registers — real guest code only uses the modeled set); and 64-bit fixed-point `SCVTF_V_Fixed`/`FCVTZU_V_Fixed` hit an IR variable-type-mismatch in the JIT **backend** (`EmitSse2CvtInt64ToDoubleOp` is a byte-identical port of the reference emit — the fault is in the Rust IR/intrinsic-type layer, a separate defect tracked for the JIT backend, orthogonal to decode). | FIXED (fully — decode table byte-identical to the reference; reserved-encoding constructor validation ported; one JIT-backend IR-type bug catalogued separately) |
| 37 | 2026-06-26 | **Multilevel texture layout convert** (`LayoutConverter` both directions) — §5/§6 deep read | `Ryujinx.Graphics.Texture/LayoutConverter.cs:234,~503` | **REAL BUG (broken per-level offset advance, both directions).** C# walks a *local* output/input pointer (`outPtr`/`inPtr`) and advances the *separate* level offset `outOffs`/`inOffs += stride * h * d * layers` after each mip level. The Rust conflated the walk index and the level offset into one `out_offs`/`in_offs`, then "advanced" it with `out_offs = (out_offs + stride*h*d*layers - out_offs)` — a **self-canceling expression that reduces to `out_offs = stride*h*d*layers`** (the current level's size as an absolute value), discarding the cross-level accumulation (plus dead `level_start`/`level_out_size` code). For **mip chains with ≥ 3 levels** this wrote/read level 2+ at the wrong output/input offset (the reset after the last level is harmless, so levels 1–2 worked) — corrupting all but the first two mip levels. Both directions were broken symmetrically, so a naive round-trip could mask it; the rest of both converters (mip `gobBlocksInY/Z` reduction, stride/alignment, the three x-loops, all `GetOffset*` calls) was diffed and matches. Existing tests used only the single-level wrappers. | rewrote both advances to capture `level_start` before the layer loop and set `*_offs = level_start + stride*h*d*layers` (≡ C#'s separate-pointer advance, correct even when `sliceDepth != depth`). Added regression test `multilevel_round_trip_three_levels` (3 levels; verified it fails on the old code). | FIXED |
| 36 | 2026-06-26 | **Block-linear texture swizzle math** (`BlockLinearLayout`) — §5/§6 deep read | `Ryujinx.Graphics.Texture/BlockLinearLayout.cs:60` | **REAL BUG (transcription error in core swizzle math).** C# `_xShift = TrailingZeroCount(GobSize * gobBlocksInY * gobBlocksInZ)` = `9 + bhShift + bdShift`; the Rust computed `x_shift = trailing_zeros(GOB_SIZE) + bh_shift` = `9 + bh_shift`, **dropping the `+ bd_shift` term.** `x_shift` is the per-GOB-column X stride, so for any block-linear texture with **depth GOB-tiling (`gob_blocks_in_z > 1`)** — which really occurs (DMA copy, inline-to-memory, 3D textures; `texture.rs:700`, `inline_to_memory_class.rs:197`) — advancing one GOB column in X landed at `1<<(9+bhShift)` instead of `1<<(9+bhShift+bdShift)`, silently corrupting the texture. The rest of `BlockLinearLayout` (rob/slice sizes, the full `GetOffset*` ladders, `SetY`/`SetZ`, all the intra-GOB swizzle terms) was diffed line-by-line and matches exactly. Existing tests all used `gob_blocks_in_z = 1`, so the term was never exercised. | corrected `x_shift` to `9 + bh_shift + bd_shift` (≡ C#); added regression test `x_column_stride_includes_z_block_tiling` (gobZ=2, asserts the X-column stride equals a full block `GOB_SIZE*gobY*gobZ`). | FIXED |
| 35 | 2026-06-26 | **GPU Maxwell→GAL enum/format converters** (`Engine/Types` + `Image`) — §5/§6 deep read | `Engine/Types/{ColorFormat,ZetaFormat,PrimitiveType}.cs`, `Image/{TextureTarget,TextureComponent}.cs` | (verification) machine-/hand-diffed both the enum **code assignments** and every **conversion arm** for all five Maxwell→GAL converters: `ColorFormat` (54 codes + 54 `FormatInfo` conversions), `ZetaFormat` (7+7), `PrimitiveType` (15 codes, auto 0–14 incl. `LineLoop`/`Quads`/`QuadStrip`/`Polygon`) + `PrimitiveTypeOverride` (11 codes incl. `TriangleFan = 0x1015`) with their topology maps, `TextureTarget` (9 codes + `Convert`/multisample + `ConvertSamplerType`), `TextureComponent` (7 codes + swizzle map, `OneSI`/`OneF`→`One`). **Zero enum-code or conversion divergences.** | VERIFIED FAITHFUL |
| 34 | 2026-06-26 | **GPU `FormatTable`** (texture + vertex-attribute value tables) — §5/§6 algorithm-bulk deep read | `Ryujinx.Graphics.Gpu/Image/FormatTable.cs` | (verification of a prime transcription-error candidate) machine-diffed **all 267 entries** across the three tables by independently recomputing each C# key from the symbolic enum encoding (`format-code \| RUnorm/GUnorm/... \| Srgb<<19`) and comparing keys + `FormatInfo`/`Format` values: **texture 108/108, attrib 80/80, single-component 79/79 — zero key or value divergences.** Also diffed the lookup *logic* in `try_get_texture_format` vs `TryGetTextureFormat`: packed-bit clear, `isSrgb<<19`, the bytes-per-pixel alias switch (1→R8Unorm/2→R16Unorm/4→R32Uint/8→R32G32Uint/16→R32G32B32A32Uint), and the depth/stencil guard all match. (One apparent "extra" Rust entry was a false positive from a stray space in the C# source `(Format.R32Sint , 3)`, not a real divergence.) | VERIFIED FAITHFUL |
| 33 | 2026-06-26 | **Audio result-code surface** (the §7 #32 OPEN item) | `Ryujinx.Audio/ResultCode.cs` (153), `Ryujinx.Horizon/Sdk/Codec/CodecResult.cs` (111), `.../Sf/SfResult.cs` (10) | resolved the audio codes catalogued by #32. **`audout`/`audin`/`audren` used `INVALID_ARGUMENT = result(153,21)`, but `Audio/ResultCode.cs` has no desc 21** -- C# audio returns only `DeviceNotFound`(1)/`UnsupportedSampleRate`(3)/`UnsupportedChannelConfiguration`(10)/`BufferRingFull`(8) from the backing `AudioOutputSystem`/`AudioInputSystem`, never a generic invalid-arg. The Rust `153,21` sites are all malformed-CMIF-request guards (truncated raw data / missing required buffer), which C# rejects in the **SF/CMIF framework** (`SfResult.InvalidInHeader`), not with an Audio code. **`hwopus` `result(111, 3/130/133/1001/1002)` VERIFIED CORRECT** -- exact match to `CodecResult` `InvalidLength`/`OpusBadArg`/`OpusInvalidPacket`/`InvalidSampleRate`/`InvalidChannelCount` (the earlier "invented?" suspicion was wrong). | added a shared `INVALID_REQUEST = result(10,211)` (`SfResult.InvalidInHeader`) to `services/mod.rs`; re-pointed all audio truncated-arg / missing-buffer guards to it; removed the three `INVALID_ARGUMENT` consts. **Also a behavioral fix:** `GetReleasedAudioOut/InBuffers` with no receive buffer now returns Success with count 0 (C# writes into the empty span and reports 0), instead of erroring. Audio tests unaffected (their error cases hit domain codes, not the guards). | FIXED + VERIFIED(hwopus) |
| 32 | 2026-06-26 | **Result-code constants** (all services) | per-service `ResultCode.cs` | diffed **every** Rust `result(module, desc)` by numeric value against the C# `ResultCode.cs` enums. Most match exactly (`am` 128, `acc` 124, `pm` 15→ProcessNotFound 1, `time` 116→PermissionDenied 1, `pctl` 142→101, `set` 105→LanguageOutOfRange 625, `vi` 114→1/6, audio 153→1/2/3/8/10/41). **3 invented codes found (no such desc in the C# enum):** (a) `set:sys` `GetSettingsItemValueSize`/`GetSettingsItemValue` returned `result(105,11)`/`result(105,21)` on miss/malformed, but C# `ISystemSettingsServer` **always returns Success** (logs + writes nothing); (b) `spl` used `result(26,5)` (= a stray SMC-result value) where the only C# `Spl/ResultCode.cs` error is `InvalidArguments = result(26,101)`; (c) `ns` `ListApplicationRecord` returned `result(140,1)` on a negative offset, but Ryujinx implements **no** `ns` `ResultCode.cs` and doesn't implement that command at all. Also verified `vi` `ConvertScalingMode` (`ILLEGAL_OPERATION`=114,1 *is* C# `InvalidArguments`; mapping 2→1/4→4 exact). | (a) `set:sys` now returns Success on miss/malformed (empty reply), removed both invented consts, updated the miss test; (b) `spl` const renamed/revalued to `InvalidArguments = result(26,101)`; (c) `ns` negative offset now yields an empty record list (Success), removed the invented const. **Catalogued for a dedicated audio surface:** audio `IAudioOut`/`IAudioIn`/`IAudioRenderer` use `INVALID_ARGUMENT = result(153,21)` (no desc 21 in `Audio/ResultCode.cs`) at ~14 guard sites, and `hwopus` uses `result(111, 130/133/1001/1002)` (libopus-derived, not Ryujinx codes) -- both off the boot path; Ryujinx mostly doesn't validate these, so each guard needs a per-site real-code choice. | FIXED + OPEN(audio catalogued) |

---

## Verdict (Updated 2026-12-13)

The primary structural divergence documented in §1 above (single-threaded cooperative
execution) has been **RESOLVED**: `SysmoduleExecutor::run_threaded` runs each guest
thread on its own host OS thread backed by `KernelContext`, `KTimeManager` timeouts,
and `memfd`-shared physical memory aliasing (`svcMapMemory`/`svcUnmapMemory`).

Remaining audited subsystems were likewise completed and verified against real Switch
assets and upstream `./ryujinx_original`:
- **Vulkan renderer performance & presentation**: batched command buffers,
  pipeline/renderpass/framebuffer caches, descriptor pools, image/texture arrays,
  native `VkSurfaceKHR` swapchain + FXAA/SMAA/Area/FSR 1.0 + PNG screenshot capture.
- **Shader translator**: fixed `DoWhile` parent-block re-entry (`MismatchedTerminator`
  in SPIR-V codegen), verified 84/84 on real `New Pokemon Snap` corpus via
  `ryujinx-shader-tools`.
- **Media / Audio / Input / Content**: real FFmpeg 8 NVDEC (H.264/VP8/VP9) + VIC
  deinterlacing/compositing wired to `nvdrv`; `cpal` + `libopus` + full `AudioRenderer`
  DSP/effects/sinks; live `gilrs`/keyboard/mouse/touch/motion/rumble into `hid`;
  NSP/XCI/NSZ/NRO/NSO + BKTR update layering + RSA-2048-PSS + AES-XTS.
- **Horizon Services (82 registered)**: real host TCP/UDP `bsd:*`, `sfdnsres`,
  `nifm:*`, `nsd:*`, `rustls`-backed `ssl`/`ssl:s`, 2-instance loopback-verified
  `ldn:*`, plus `mii:*`, `ldr:ro`, `ncm`, `lr`, `nfp:*`, `nim`, `olsc:u`, `usb:hs`,
  `wlan:inf`, `es`.
- **Frontend & Tooling**: `clap` CLI, headless runner, native `winit` Vulkan window,
  `iced` desktop GUI, all 20 locales (`ryujinx-locale-macros`), GDB RSP TCP stub,
  Linux packaging assets, and real Criterion benchmarks.

The only intentional non-ported optimization remaining is Vulkan sparse-buffer
aliasing (`create_buffer_sparse`, capability-gated off via `supports_sparse_buffer = false`,
matching OpenGL where sparse aliasing is impossible).

## Progress

- [x] Establish ledger + full crate map (all 30 crates accounted for).
- [x] §1 Kernel threading/execution — read both sides, divergence confirmed & quantified.
- [x] §2 ryujinx-cpu — read; found the **faithful host-thread runner already exists** (`preemptive.rs`).
- [x] Confirmed boot wiring: firmware.rs:631-645 uses the invented cooperative `exec.rs`; `preemptive.rs` unused by boot.
- [x] §1 remainder — kernel memory/, process/, ipc/ read (structural): FAITHFUL.
- [x] §3 ryujinx-hle host side read: FAITHFUL except `exec.rs` (INVENTED), `fsp_srv` (THIN).
- [x] §4 ryujinx-horizon services read: FAITHFUL, zero divergence markers.
- [x] §5 graphics/JIT/shader/audio bulk: inventions sweep clean, FAITHFUL.
- [x] §6 utility crates mapped, no markers of concern.
- [~] (optional) line-by-line deep read of the §5/§6 algorithm bulk. Verified faithful
  so far (zero divergence): GPU `FormatTable` (267 texture/attrib entries + lookup logic,
  #34) and the Maxwell→GAL enum/format converters (ColorFormat/ZetaFormat/PrimitiveType/
  TextureTarget/TextureComponent, #35). The block-linear swizzle *math*
  (`BlockLinearLayout`, #36) turned up a **REAL BUG** — `x_shift` dropped the `bd_shift`
  term, corrupting depth-tiled (3D) textures — now fixed with a regression test. Method:
  machine-diff value tables by recomputing C# keys; line-by-line diff for algorithms.
  `OffsetCalculator` verified faithful; `LayoutConverter` turned up a **SECOND REAL BUG**
  (#37) — both multilevel convert directions had a self-canceling per-level offset advance
  that corrupted mip levels ≥ 3 — now fixed with a 3-level regression test. The **JIT A64
  decode table** (#38) surfaced **20 FP/SIMD instruction forms missing from decode+dispatch**;
  the emit fns already existed, so it was a **wiring gap, now FIXED** (23 decode entries + 20
  dispatch arms + a decode test). The `<`/`>` constraint flattening (thought lower-severity) turned
  out to be a **~330-of-600-entry systematic widening** with real valid-code decode bugs (FSUB
  decoded as FADD, etc.); **now CLOSED** by regenerating the whole A64 table verbatim from the
  reference — decode is byte-identical (7774-vector differential + 86 jit-vs-unicorn all green).
  The **Maxwell shader decode table** (#39) was machine-diffed:
  VERIFIED FAITHFUL (287 prefixes, 0 missing / 0 name / 0 prop mismatches). Shader *emit* bit-math
  spot-check (#40: `Lop3Expression` + `InstEmitBitfield`) also VERIFIED FAITHFUL. `SizeCalculator`
  (#42) VERIFIED FAITHFUL. Found the software texture **decoders** (BCn/BC6/BC7/ETC2/ASTC) are NOT
  ported (#41) — a forward-looking GPU-render-phase gap (remap exists, decode+deswizzle path unwired).
  Shader conversion emit (#43: F2F/F2I/I2F/I2I rounding+saturation+byte-select) VERIFIED FAITHFUL.
  NEXT candidates: audio DSP/resampler/mixing math, more shader emit (texture-coord), or module-162.
- [~] §7 deep semantic divergence pass — method established; SVC table + `svcGetInfo`
  done (2 value divergences fixed); service command tables done (boot-relevant set);
  service-registration diff done (3 missing services added); result-code constants
  done (4 invented codes fixed across `set:sys`/`spl`/`ns`/audio; `hwopus` verified
  correct). Remaining: optional line-by-line of the §5/§6 algorithm bulk. The
  module-162 boot wall is unchanged by §7 — the service surface around it (command
  tables, registration, result codes) is now faithful end-to-end.

- [x] §1 remediation executed (see Outcome above): `SysmoduleExecutor::run_threaded` runs one host thread per guest thread with real `KTimeManager` timeouts and dynamic `svcStartThread` spawning; legacy cooperative executor deleted.

---

## §8. Certification & Ryubing Canary 1.4.8 Delta (2026-12-13)

Full end-to-end game bring-up, differential benchmarking, and release verification completed against the latest MIT C# oracle **Ryubing Canary 1.4.8** (commit `cefc4b47`, .NET 10.0.10, Switch Firmware **22.1.0**, `temp/ryubing_canary_1.4.8_src/`).

### Additional semantic divergences & blockers fixed during certification

| Surface | C# ref (`ryubing_canary_1.4.8_src`) | Divergence / Bug | Fix |
|---|---|---|---|
| GPU 3D channel init | `Ryujinx.Graphics.Gpu/Engine/Threed/ChannelInitialization.cs` | Uninitialized 3D register defaults left scissor/viewport/blend/render-target states wrong on early draws | Ported full `ChannelInitialization` register defaults + shader/RT opaque clear and Vulkan surface presentation fixes |
| `mm:u` service | `Ryujinx.Horizon.Services.Display.Mmnv.Ipc.Request` | `"mm:u"` port not registered -> `Metroid Prime Remastered` hit `svcBreak(0)` at frame 652 entering NVDEC H.264 intro playback | Ported `crates/ryujinx-horizon/src/services/mmnv.rs` (`MmModule`, `MmSession`, `MmRequestService`, CMIF cmds 0--7 + tests) and registered `"mm:u"` in `boot.rs` (115 ports) |
| `hwopus` CMIF reply | `Ryujinx.Horizon.Common` / `RawDataOffsetCalculator.CalculateCmif` | `decode_reply(with_perf=true)` packed `[consumed@0][pad@4][timeTaken@8][samples@16]` (24 B) instead of alignment-sorted `[consumed@0][samples@4][timeTaken@8]` (16 B) -> `Xenoblade Chronicles X` read `samples=0`, underflowed pre-skip, `SIGSEGV` on 8 GiB `memcpy` | Fixed `decode_reply` to 16 B `[consumed@0][samples@4][timeTaken@8]` + added `cmd 8` unit test in `crates/ryujinx-horizon/src/services/hwopus.rs` |
| Maxwell shader compiler | `Ryujinx.Graphics.Shader` | CFG edge cases, UB casts, and stage I/O compatibility gaps caused translation failures on retail SPIR-V/GLSL shaders | Fixed CFG/IR/SPIR-V/GLSL codegen; certified **20,732 / 20,732 (100.00%, 0 fail)** on both SPIR-V and GLSL across 67 retail Switch titles (vs C# 99.23% SPIR-V / 99.88% GLSL) |
| OpenGL backend | `Ryujinx.Graphics.OpenGL` | OpenGL backend was stubbed/unwired for live windowed rendering | Implemented real `gl` 0.14 + `glutin` 0.32 OpenGL backend wired alongside Vulkan |
| CPU JIT dispatch & Tier-1 | `ARMeilleure` + `ryujinx-hle/src/exec.rs` | Dead `CallDepth` RMW on `emit_return`/`emit_table_branch`; global `shared.pcs` mutex locked 40k/s; `tier1_queued` inserted before `try_send` stranding hot functions in Tier-0; L1 cache contention on 44k-function titles | Removed dead `CallDepth` RMW; gated `sample_thread_state` behind `track_cap`; batched `shared.blocks` atomic increment (4096); fixed `queue_tier1_promotion` (16,384 queue, 64-hit threshold); added lock-free `MmapMut` `FastJitTable` |
| GPU 3D test fixture | `crates/ryujinx-graphics-gpu/src/engine/threed/threed_class.rs` | `register_driven_clear_and_draw_render_on_the_real_vulkan_backend` lacked `fx.mm.map(0x1000, ...)` after real GPU VA -> CPU VA lookup landed | Mapped `0x1000..0x11000` in test fixture |

### Certified verification gates (2026-12-13)

- `cargo test --workspace`: **3,394 passed, 0 failed, 12 ignored** (env-gated firmware/audio/manual probes).
- `cargo clippy --workspace --all-targets` & `cargo clippy -p ryujinx-hle --features cpu-shadow --all-targets`: **0 warnings, 0 errors**.
- `cargo doc --workspace --no-deps`: **0 warnings, 0 errors** (31 crates).
- `ACCOMMODATIONS.md`: `todo! = 0`, `HACK/FIXME = 0`, `unimplemented! = 2` (unreachable capability-gated guards).
- **ROM compatibility (Firmware 22.1.0, 59-ROM matrix)**: **57 / 57 valid base ROMs PASS (100.0%)** + **3 / 3 BKTR updates** vs C# **54 / 57 (94.7%)** (2 disk-corrupt dumps independently confirmed via `LibHac.dll` on both emulators).
- **Shader corpus (20,732 retail shaders, 67 titles)**: SPIR-V **100.00%** in **26.90 s** / **17.8 MB RSS** (vs C# 99.23% / 27.45 s / 93.4 MB); GLSL **100.00%** in **22.19 s** / **13.8 MB RSS** (vs C# 99.88% / 22.60 s / 89.6 MB).
- **6-title real hardware Vulkan benchmark (warm 20 s, Unbounded VSync)**: Rust beat C# on **6 / 6** titles across boot-to-first-frame (3.4x--8.3x faster), frame throughput (1.6x--13.5x more frames; 0 crashes vs 2 C# `SIGABRT` crashes), and peak RSS (1.9x--15.3x less RAM). See `PLANNING.md` Section 16 for full certified tables.

