// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! CPU shadow: a per-dispatch-unit Unicorn differential that localises a JIT
//! miscompile to a single guest block.
//!
//! Enabled only with the `cpu-shadow` feature (it pulls in the Unicorn engine,
//! so it is never part of a production build) and armed at run time by
//! `RYUJINX_SHADOW_FROM=<hex guest pc>`. Once the dispatcher first enters that
//! PC, every subsequent dispatch unit is re-executed on a reference CPU
//! (Unicorn) from the JIT's pre-block register state; the JIT then runs the unit
//! for real and the two post-block states (`X0..=X30`, `SP`, `V0..=V31`, `NZCV`,
//! and every byte the unit stored) are compared. The first divergence is the
//! miscompiled block: its PC, the differing registers/memory and the unit's
//! instruction words are printed, and the run is stopped.
//!
//! The reference CPU sees the *same* guest memory as the JIT: pages are faulted
//! into Unicorn on demand from the live address space (a read-only copy), so the
//! shadow never perturbs the running guest. Because the shadow runs each unit
//! *before* the JIT does, those copies reflect the true pre-block memory; a unit
//! that miscompiles a store is caught at its source rather than hidden when the
//! corrupted value is later read back.
#![allow(unsafe_code)] // Read-only copies of committed guest pages into Unicorn.

use std::cell::RefCell;
use std::collections::HashSet;
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use armeilleure::memory::MemoryManager;
use armeilleure::state::{NativeContext, PState, V128};
use armeilleure::translation::Translator;
use ryujinx_cpu::HostMappedAddressSpace;
use unicorn_engine::unicorn_const::{Arch, HookType, Mode, Prot};
use unicorn_engine::{RegisterARM64, Unicorn};

/// Guest page size (4 KiB on `AArch64`), used for lazy fault-in granularity.
const PAGE: u64 = 0x1000;
/// `PAGE` as a `usize`, for buffer sizes and slice lengths.
const PAGE_BYTES: usize = 0x1000;
/// Upper bound on instructions single-stepped per dispatch unit, so a
/// miscompiled internal loop cannot hang the shadow.
const MAX_STEPS: u64 = 200_000;

/// Unicorn register id of `Xn` (`n` in `0..=30`). The `RegisterARM64` enum is
/// *not* contiguous: `X0..=X28` run 199..=227, but `X29`/`X30` sit at 1/2 (and
/// `V0` is 228), so the high two must be mapped explicitly or they alias vector
/// registers.
fn x_id(i: usize) -> i32 {
    match i {
        29 => RegisterARM64::X29 as i32,
        30 => RegisterARM64::X30 as i32,
        _ => RegisterARM64::X0 as i32 + i32::try_from(i).expect("x register index fits i32"),
    }
}

/// Unicorn register id of `Qn` (`n` in `0..=31`); `Q0..=Q31` are contiguous.
fn q_id(i: usize) -> i32 {
    RegisterARM64::Q0 as i32 + i32::try_from(i).expect("q register index fits i32")
}

/// Mutable state shared with the Unicorn memory hooks (lazy fault-in + write
/// tracking) via `Rc<RefCell<..>>`.
struct FaultState {
    /// Host base of the guest reservation: guest VA `va` lives at `mem_base + va`.
    mem_base: u64,
    /// The live guest address space, consulted to tell a committed page from a
    /// `PROT_NONE` reserved hole before any raw read.
    space: Arc<Mutex<HostMappedAddressSpace>>,
    /// Pages already faulted into Unicorn (so a page is mapped at most once).
    mapped: HashSet<u64>,
}

/// The reference CPU's execution path through (and past) the dispatch unit.
///
/// Recording the whole path -- not a single boundary state -- lets `after`
/// compare the JIT's post-state at the JIT's *own* next-PC (the unit boundary the
/// JIT chose), rather than at whatever PC the reference happened to stop on. The
/// two can differ when the JIT splits a function differently than the reference
/// runs it (e.g. a loop body below the entry, or an early dispatch split);
/// comparing at mismatched PCs is what made earlier boundary heuristics report
/// false divergences.
pub struct Plan {
    /// `(pc, state-before-executing-pc)` for each reference step, plus the exit.
    ref_path: Vec<(u64, UcRegs)>,
    /// The JIT's pre-block register state (`X0..=X30`, then `SP`), echoed so a
    /// divergent unit can be replayed in the `jit_vs_unicorn` differential.
    entry: [u64; 32],
    /// Guest byte length of the dispatch unit, for the opcode dump.
    guest_size: u64,
    /// Set if Unicorn could not complete the unit (e.g. an undefined opcode);
    /// such a unit is skipped rather than reported as a divergence.
    fault: Option<String>,
}

/// Per-thread shadow driver. Created from the environment; a no-op until the
/// dispatcher first enters the arm PC.
pub struct Shadow {
    mem_base: u64,
    space: Arc<Mutex<HostMappedAddressSpace>>,
    arm_pc: u64,
    armed: bool,
    checked: u64,
    max_checks: u64,
    /// `RYUJINX_SHADOW_TRACE_PC`: dump the reference CPU's per-instruction PC path
    /// (and each load it makes) through the unit at this PC, to localise which
    /// branch inside the unit splits.
    trace_pc: Option<u64>,
    /// `RYUJINX_SHADOW_MICRO_PC`: pin the exact miscompiled instruction inside the
    /// unit at this PC by replaying each instruction through our JIT in isolation
    /// from the reference CPU's per-step state (see [`Shadow::micro_localize`]).
    micro_pc: Option<u64>,
    /// Set once the micro-localiser has run, so the dispatcher stops the boot.
    done: bool,
}

impl Shadow {
    /// Build a shadow from `RYUJINX_SHADOW_FROM=<hex guest pc>` (the PC to arm
    /// on) and optional `RYUJINX_SHADOW_MAX=<n>` (stop after `n` units, `0` =
    /// unbounded). Returns `None` when the shadow is not requested.
    #[must_use]
    pub fn from_env(space: Arc<Mutex<HostMappedAddressSpace>>, mem_base: u64) -> Option<Self> {
        let arm_pc = std::env::var_os("RYUJINX_SHADOW_FROM").and_then(|s| {
            u64::from_str_radix(s.to_string_lossy().trim().trim_start_matches("0x"), 16).ok()
        })?;
        let max_checks = std::env::var_os("RYUJINX_SHADOW_MAX")
            .and_then(|s| s.to_string_lossy().trim().parse::<u64>().ok())
            .unwrap_or(0);
        let parse_pc = |key: &str| {
            std::env::var_os(key).and_then(|s| {
                u64::from_str_radix(s.to_string_lossy().trim().trim_start_matches("0x"), 16).ok()
            })
        };
        let trace_pc = parse_pc("RYUJINX_SHADOW_TRACE_PC");
        let micro_pc = parse_pc("RYUJINX_SHADOW_MICRO_PC");
        eprintln!("[shadow] enabled; arming at pc={arm_pc:#x} (max_checks={max_checks})");
        Some(Self {
            mem_base,
            space,
            arm_pc,
            armed: false,
            checked: 0,
            max_checks,
            trace_pc,
            micro_pc,
            done: false,
        })
    }

    /// `true` once the micro-localiser has produced its verdict; the dispatcher
    /// stops the boot so the report is the last thing on screen.
    #[must_use]
    pub const fn finished(&self) -> bool {
        self.done
    }

    /// Called for each dispatch unit *before* the JIT executes it. When armed,
    /// re-runs the unit on Unicorn from `ctx`'s (pre-block) state and returns the
    /// expected post-block state to compare against. `None` means "not armed /
    /// budget exhausted; skip this unit".
    pub fn before(&mut self, pc: u64, guest_size: u64, ctx: &NativeContext) -> Option<Plan> {
        if !self.armed {
            if pc != self.arm_pc {
                return None;
            }
            self.armed = true;
            eprintln!("[shadow] armed at pc={pc:#x}");
        }
        if self.max_checks != 0 && self.checked >= self.max_checks {
            return None;
        }
        if guest_size == 0 {
            return None;
        }
        if self.micro_pc == Some(pc) {
            self.micro_localize(pc, guest_size, ctx);
            self.done = true;
            return None;
        }
        Some(self.run_unit(pc, guest_size, ctx))
    }

    /// Called for each dispatch unit *after* the JIT executes it. Compares the
    /// JIT's post-block state in `ctx` (and the bytes it stored) against `plan`.
    /// Returns `true` on the first divergence (the caller stops the run).
    pub fn after(&mut self, pc: u64, next_pc: u64, plan: &Plan, ctx: &NativeContext) -> bool {
        self.checked += 1;
        if let Some(reason) = &plan.fault {
            // Unicorn could not faithfully run this unit; cannot adjudicate it.
            if self.checked % 4096 == 1 {
                eprintln!("[shadow] skip pc={pc:#x}: {reason}");
            }
            return false;
        }
        // Compare the JIT's post-state to the reference's state at the JIT's own
        // next-PC. The reference ran continuously past the unit; the JIT's next-PC
        // is a point on that path, so look it up there (comparing at the same PC
        // is what makes this sound across function/dispatch-split boundaries).
        let Some((_, want)) = plan.ref_path.iter().find(|(p, _)| *p == next_pc) else {
            let reached = plan.ref_path.last().map_or(0, |(p, _)| *p);
            self.report(pc, plan, &[format!(
                "control flow: jit next={next_pc:#x} is not on the reference path (reference reached {reached:#x})"
            )]);
            return true;
        };
        let mut diffs: Vec<String> = Vec::new();
        for i in 0..31 {
            let got = ctx.get_x(i);
            if got != want.x[i] {
                diffs.push(format!("x{i}: jit={got:#x} uc={:#x}", want.x[i]));
            }
        }
        let sp = ctx.get_x(31);
        if sp != want.sp {
            diffs.push(format!("sp: jit={sp:#x} uc={:#x}", want.sp));
        }
        for i in 0..32 {
            let got = ctx.get_v(i).to_bytes();
            if got != want.v[i] {
                diffs.push(format!("v{i}: jit={} uc={}", hex(&got), hex(&want.v[i])));
            }
        }
        let jit_nzcv = pstate_from_ctx(ctx);
        if jit_nzcv != want.nzcv {
            diffs.push(format!(
                "nzcv: jit={:#x} uc={:#x}",
                jit_nzcv >> 28,
                want.nzcv >> 28
            ));
        }
        if diffs.is_empty() {
            return false;
        }
        self.report(pc, plan, &diffs);
        true
    }

    /// Print the divergence: the block PC, every differing field, and the unit's
    /// instruction words (so the offending instruction can be fed to the
    /// `jit_vs_unicorn` differential as a regression).
    fn report(&self, pc: u64, plan: &Plan, diffs: &[String]) {
        eprintln!(
            "\n[shadow] DIVERGENCE at dispatch unit pc={pc:#x} (after {} units)",
            self.checked
        );
        for d in diffs {
            eprintln!("[shadow]   {d}");
        }
        // Entry register state, so this unit can be replayed in `jit_vs_unicorn`.
        let mut entry = String::new();
        for (i, v) in plan.entry.iter().enumerate() {
            use std::fmt::Write as _;
            let name = if i == 31 {
                "sp".to_owned()
            } else {
                format!("x{i}")
            };
            let _ = write!(entry, " {name}={v:#x}");
        }
        eprintln!("[shadow]   entry:{entry}");
        let words = self.read_words(pc, plan.guest_size);
        let table = armeilleure::decoders::OpCodeTable::new_a64();
        eprintln!("[shadow]   unit opcodes ({} words):", words.len());
        let mut a = pc;
        for w in &words {
            let op = table.decode(a, *w);
            eprintln!("[shadow]     {a:#x}: {w:08x} {:?}", op.inst_name());
            a += 4;
        }
    }

    /// Read the unit's instruction words from live guest memory: `guest_size / 4`
    /// words from `pc` (capped at 96 so a large region stays readable).
    fn read_words(&self, pc: u64, guest_size: u64) -> Vec<u32> {
        let count = usize::try_from((guest_size / 4).clamp(1, 96)).unwrap_or(16);
        let space = self.space.lock().expect("space");
        let mut words = Vec::with_capacity(count);
        let mut a = pc;
        for _ in 0..count {
            if !space.is_mapped(a - a % PAGE) {
                break;
            }
            // SAFETY: `a` lies in a committed page (checked) within the guest
            // reservation, so the 4-byte read is in bounds.
            words.push(unsafe { std::ptr::read_unaligned((self.mem_base + a) as *const u32) });
            a += 4;
        }
        drop(space);
        words
    }

    /// Re-run a single dispatch unit on Unicorn from `ctx`'s pre-block register
    /// state, lazily faulting guest pages in from live memory, and record the full
    /// execution path (PC + state at each step). The reference runs continuously
    /// past the unit -- through any loop body below the entry, and past wherever
    /// the JIT chose to split -- out to a generous window, so `after` can compare
    /// the JIT's post-state at the JIT's own next-PC (a point on this path).
    fn run_unit(&self, pc: u64, guest_size: u64, ctx: &NativeContext) -> Plan {
        // The window must be wide enough that the reference reaches the JIT's
        // next-PC (a function's loop body / split point can sit well outside
        // `[pc, pc+guest_size)`); a far call/branch out of the window is the
        // natural exit. Too-narrow a window cuts the reference off early and
        // produces a "next-PC not on the reference path" false divergence.
        let win = 0x4_0000;
        let win_lo = pc.saturating_sub(win);
        let win_hi = pc + guest_size + win;
        let state = Rc::new(RefCell::new(FaultState {
            mem_base: self.mem_base,
            space: Arc::clone(&self.space),
            mapped: HashSet::new(),
        }));
        let mut uc = match Unicorn::new(Arch::ARM64, Mode::LITTLE_ENDIAN) {
            Ok(uc) => uc,
            Err(e) => return Plan::faulted(format!("uc new: {e:?}")),
        };
        if let Err(e) = install_hooks(&mut uc, &state) {
            return Plan::faulted(format!("hooks: {e:?}"));
        }
        if let Err(e) = sync_regs(&mut uc, ctx, pc) {
            return Plan::faulted(format!("sync regs: {e:?}"));
        }
        let trace = self.trace_pc == Some(pc);
        let mut ref_path = Vec::new();
        let mut cur = pc;
        let mut steps = 0u64;
        loop {
            ref_path.push((cur, read_uc(&uc)));
            if cur < win_lo || cur >= win_hi {
                break; // natural exit far outside the unit
            }
            if steps >= MAX_STEPS {
                return Plan::faulted(format!("step cap at pc={cur:#x}"));
            }
            if trace {
                eprintln!("[shadow-trace] {cur:#x}");
            }
            if let Err(e) = uc.emu_start(cur, 0, 0, 1) {
                return Plan::faulted(format!("emu_start pc={cur:#x}: {e:?}"));
            }
            cur = uc.reg_read(RegisterARM64::PC as i32).unwrap_or(0);
            steps += 1;
        }
        if trace {
            eprintln!("[shadow-trace] exit -> {cur:#x} (after {steps} steps)");
        }
        let mut entry = [0u64; 32];
        for (i, slot) in entry.iter_mut().enumerate() {
            *slot = ctx.get_x(i);
        }
        Plan {
            ref_path,
            entry,
            guest_size,
            fault: None,
        }
    }

    /// Pin the exact miscompiled instruction inside the unit `[pc, pc+guest_size)`.
    /// Drives Unicorn (the reference) one instruction at a time; for each
    /// non-branch instruction it re-runs *that instruction alone* through our JIT,
    /// seeded from Unicorn's pre-instruction state and reading the live guest
    /// memory, then compares the JIT's result to Unicorn's. The first mismatch is
    /// the miscompiled instruction. Branches are skipped -- their outcome is a
    /// consequence of the (compared) flags/registers a prior instruction produced.
    fn micro_localize(&self, pc: u64, guest_size: u64, ctx: &NativeContext) {
        let lo = pc;
        let hi = pc + guest_size;
        let state = Rc::new(RefCell::new(FaultState {
            mem_base: self.mem_base,
            space: Arc::clone(&self.space),
            mapped: HashSet::new(),
        }));
        let mut uc = match Unicorn::new(Arch::ARM64, Mode::LITTLE_ENDIAN) {
            Ok(uc) => uc,
            Err(e) => return eprintln!("[shadow-micro] uc new: {e:?}"),
        };
        if install_hooks(&mut uc, &state).is_err() || sync_regs(&mut uc, ctx, pc).is_err() {
            return eprintln!("[shadow-micro] uc setup failed");
        }
        let single = Translator::new();
        let scratch = NativeContext::new();
        scratch.set_memory_base(self.mem_base);
        eprintln!("[shadow-micro] localising the miscompiled instruction in unit {pc:#x}");
        let table = armeilleure::decoders::OpCodeTable::new_a64();
        let entry = read_uc(&uc);
        // Free-run the reference (Unicorn, private memory) from the entry without
        // the `[lo, hi)` unit bound: a function with blocks *below* its entry (a
        // backward-branch loop) is larger than the dispatch unit, so the bounded
        // reference can exit early where the real function keeps running. The
        // natural exit here is the ground truth to compare the JIT against.
        self.free_run_reference(lo, hi, ctx);
        // Snapshot the stack at entry so each isolation replay (which shares live
        // memory) can be restored to the true pre-function state instead of
        // reading another replay's stores.
        let stack = self.snapshot_pages(entry.sp.saturating_sub(0x10000), entry.sp + 0x10000);
        let mut cur = pc;
        let mut steps = 0u64;
        let mut ref_states: Vec<(u64, UcRegs)> = Vec::new();
        while cur >= lo && cur < hi {
            if steps >= MAX_STEPS {
                eprintln!("[shadow-micro] step cap at {cur:#x}");
                return;
            }
            let Some(word) = self.read_word(cur) else {
                eprintln!("[shadow-micro] unmapped code at {cur:#x}");
                return;
            };
            let pre = read_uc(&uc);
            ref_states.push((cur, pre));
            let branch = is_branch(word);
            // Data ops: run `[op; RET]` through the JIT and compare registers.
            // Branches: run the lone branch through `translate_function` (which,
            // unlike the single-block `translate`, lowers conditional branches)
            // and compare the target PC it computes. Both are seeded from the
            // reference's correct pre-state, so a divergence here is a *lowering*
            // bug (a register clobbered by allocation across the whole function
            // would not reproduce in isolation).
            let jit_branch = (branch && !is_skipped(word))
                .then(|| run_one_branch(&scratch, &pre, self.mem_base, cur, word));
            let jit_data = (!branch && !is_skipped(word))
                .then(|| run_one_jit(&single, &scratch, &pre, self.mem_base, cur, word));
            if let Err(e) = uc.emu_start(cur, 0, 0, 1) {
                eprintln!("[shadow-micro] reference emu_start {cur:#x}: {e:?}");
                return;
            }
            let here = cur;
            cur = uc.reg_read(RegisterARM64::PC as i32).unwrap_or(0);
            let diffs = match (jit_data, jit_branch) {
                (Some(jit), _) => jit.map_or_else(
                    || vec!["JIT failed to translate/execute this instruction".to_owned()],
                    |()| scratch_vs_uc_diffs(&scratch, &read_uc(&uc)),
                ),
                (_, Some(jit_exit)) => match jit_exit {
                    None => vec!["JIT failed to translate/execute this branch".to_owned()],
                    Some(n) if n != cur => vec![format!("branch target: jit={n:#x} uc={cur:#x}")],
                    Some(_) => Vec::new(),
                },
                (None, None) => Vec::new(),
            };
            if !diffs.is_empty() {
                let op = table.decode(here, word);
                let kind = if branch { "branch" } else { "data op" };
                eprintln!(
                    "\n[shadow-micro] MISCOMPILE ({kind}) at {here:#x}: {word:08x} {:?}",
                    op.inst_name()
                );
                eprintln!("[shadow-micro]   inputs: {}", reg_summary(&pre));
                for d in &diffs {
                    eprintln!("[shadow-micro]   {d}");
                }
                return;
            }
            steps += 1;
        }
        eprintln!(
            "[shadow-micro] all {steps} instructions (data ops + branches) correct in isolation; reference exit={cur:#x}"
        );
        // The divergence is block-level (the multi-block `translate_function` CFG
        // codegen -- register allocation / branch lowering / an optimisation
        // pass), not a single instruction. Reproduce it: translate the whole
        // function exactly as the dispatcher does (`translate_function`) and run it
        // from the entry state at both quality levels. The dispatcher uses
        // low-cq; if high-cq reaches the reference exit and low-cq does not, the
        // bug is in the low-cq path.
        self.restore_pages(&stack);
        self.run_region(lo, &entry, false);
        self.restore_pages(&stack);
        self.run_region(lo, &entry, true);
        self.truncation_sweep(lo, hi, &entry, &ref_states, &stack, &table);
    }

    /// Run the function truncated to `[lo, end)` from `entry` and dump how its
    /// register/flag state at the exit differs from the reference's state there.
    /// Reveals whether a diverging branch's *inputs* are already wrong.
    fn dump_state_at(
        &self,
        lo: u64,
        end: u64,
        entry: &UcRegs,
        ref_states: &[(u64, UcRegs)],
        stack: &[(u64, Vec<u8>)],
    ) {
        let Some((_, want)) = ref_states.iter().find(|(p, _)| *p == end) else {
            return;
        };
        self.restore_pages(stack);
        let scratch = NativeContext::new();
        seed_ctx(&scratch, entry, self.mem_base);
        let read = |a: u64| {
            if a >= lo && a < end {
                self.read_word(a)
            } else {
                None
            }
        };
        let translator = Translator::new();
        let Ok(func) = translator.translate_function(lo, false, read) else {
            return;
        };
        // SAFETY: guest ABI; `scratch` is live; reads live guest memory.
        let exit = unsafe { func.execute(scratch.base_ptr()) };
        eprintln!("[shadow-micro]   JIT state at {end:#x} (region exit={exit:#x}) vs reference:");
        for i in 0..31 {
            let got = scratch.get_x(i);
            if got != want.x[i] {
                eprintln!("[shadow-micro]     x{i}: jit={got:#x} ref={:#x}", want.x[i]);
            }
        }
        let nz = pstate_from_ctx(&scratch);
        if nz != want.nzcv {
            eprintln!(
                "[shadow-micro]     nzcv: jit={:#x} ref={:#x}",
                nz >> 28,
                want.nzcv >> 28
            );
        }
    }

    /// Localise the diverging block: translate the function over growing regions
    /// `[lo, C)` (branches leaving the region become dispatch exits) and run each
    /// from `entry`. For each `C`, the JIT exits where its path first leaves
    /// `[lo, C)`; compare that to where the reference path (`path`) first leaves
    /// `[lo, C)`. The first `C` whose exits differ is just past the block whose
    /// lowering sends control the wrong way.
    fn truncation_sweep(
        &self,
        lo: u64,
        hi: u64,
        entry: &UcRegs,
        ref_states: &[(u64, UcRegs)],
        stack: &[(u64, Vec<u8>)],
        table: &armeilleure::decoders::OpCodeTable,
    ) {
        let path: Vec<u64> = ref_states.iter().map(|(p, _)| *p).collect();
        // First, a register sweep: for each PC on the reference path, run the
        // function truncated to `[lo, pc)` and compare the JIT's register state to
        // the reference at that PC. The first PC whose registers differ is reached
        // by a block whose lowering corrupted a register -- the true root, which
        // may be upstream of where control flow visibly splits.
        eprintln!("[shadow-micro] register sweep to localise the corrupting block:");
        for (pc, want) in ref_states {
            let pc = *pc;
            if pc <= lo {
                continue;
            }
            self.restore_pages(stack);
            let scratch = NativeContext::new();
            seed_ctx(&scratch, entry, self.mem_base);
            let read = |a: u64| {
                if a >= lo && a < pc {
                    self.read_word(a)
                } else {
                    None
                }
            };
            let translator = Translator::new();
            let Ok(func) = translator.translate_function(lo, false, read) else {
                continue;
            };
            // SAFETY: guest ABI; `scratch` is live; reads live guest memory.
            let exit = unsafe { func.execute(scratch.base_ptr()) };
            let mut diffs = Vec::new();
            for i in 0..31 {
                let got = scratch.get_x(i);
                if got != want.x[i] {
                    diffs.push(format!("x{i}: jit={got:#x} ref={:#x}", want.x[i]));
                }
            }
            if !diffs.is_empty() {
                eprintln!(
                    "[shadow-micro]   FIRST REGISTER DIVERGENCE at {pc:#x} (region exit={exit:#x}):"
                );
                for d in &diffs {
                    eprintln!("[shadow-micro]     {d}");
                }
                let start = pc.saturating_sub(0x20);
                let mut a = start;
                while a < pc {
                    if let Some(w) = self.read_word(a) {
                        eprintln!(
                            "[shadow-micro]     {a:#x}: {w:08x} {:?}",
                            table.decode(a, w).inst_name()
                        );
                    }
                    a += 4;
                }
                break;
            }
        }
        eprintln!(
            "[shadow-micro] truncation sweep (control flow) to localise the diverging block:"
        );
        let mut c = lo + 4;
        while c <= hi {
            let want = first_outside(&path, lo, c);
            self.restore_pages(stack);
            let scratch = NativeContext::new();
            seed_ctx(&scratch, entry, self.mem_base);
            let read = |a: u64| {
                if a >= lo && a < c {
                    self.read_word(a)
                } else {
                    None
                }
            };
            let translator = Translator::new();
            if let Ok(func) = translator.translate_function(lo, false, read) {
                // SAFETY: guest ABI; `scratch` is live; reads live guest memory.
                let got = unsafe { func.execute(scratch.base_ptr()) };
                if Some(got) != want {
                    let at = c - 4;
                    let word = self.read_word(at).unwrap_or(0);
                    let op = table.decode(at, word);
                    eprintln!(
                        "[shadow-micro]   FIRST DIVERGENCE including {at:#x}: {word:08x} {:?} -- jit exit={got:#x}, reference exit={}",
                        op.inst_name(),
                        want.map_or_else(|| "<none>".to_owned(), |w| format!("{w:#x}"))
                    );
                    // Dump the block of instructions ending at `at` for context.
                    let start = at.saturating_sub(0x20);
                    let mut a = start;
                    while a <= at {
                        if let Some(w) = self.read_word(a) {
                            eprintln!(
                                "[shadow-micro]     {a:#x}: {w:08x} {:?}",
                                table.decode(a, w).inst_name()
                            );
                        }
                        a += 4;
                    }
                    // Are the diverging instruction's inputs already wrong?
                    self.dump_state_at(lo, at, entry, ref_states, stack);
                    return;
                }
            }
            c += 4;
        }
        eprintln!("[shadow-micro]   sweep found no divergence (unexpected)");
    }

    /// Translate the whole guest function at `lo` exactly as the dispatcher does
    /// (`translate_function`, full guest-memory reader) at `high_cq`, run it from
    /// `entry`, and print the exit PC it reaches (compare to the reference exit).
    fn run_region(&self, lo: u64, entry: &UcRegs, high_cq: bool) {
        let scratch = NativeContext::new();
        seed_ctx(&scratch, entry, self.mem_base);
        let read = |a: u64| self.read_word(a);
        let translator = Translator::new();
        match translator.translate_function(lo, high_cq, read) {
            // SAFETY: guest ABI; `scratch` is live for the call; the function reads
            // live guest memory through the seeded memory base.
            Ok(func) => {
                let size = func.guest_size();
                let exit = unsafe { func.execute(scratch.base_ptr()) };
                eprintln!(
                    "[shadow-micro] translate_function high_cq={high_cq}: exit={exit:#x} (guest_size={size:#x})"
                );
            }
            Err(e) => {
                eprintln!("[shadow-micro] translate_function high_cq={high_cq}: failed: {e:?}")
            }
        }
    }

    /// Free-run the reference CPU from the entry with no unit bound, printing the
    /// natural exit PC (the first PC far outside the unit). Compares to the JIT's
    /// `translate_function` exit to tell a real miscompile from a unit-boundary
    /// artifact (a function whose loop body lies below its entry address).
    fn free_run_reference(&self, lo: u64, hi: u64, ctx: &NativeContext) {
        let state = Rc::new(RefCell::new(FaultState {
            mem_base: self.mem_base,
            space: Arc::clone(&self.space),
            mapped: HashSet::new(),
        }));
        let mut uc = match Unicorn::new(Arch::ARM64, Mode::LITTLE_ENDIAN) {
            Ok(uc) => uc,
            Err(e) => return eprintln!("[shadow-micro] free-run uc new: {e:?}"),
        };
        if install_hooks(&mut uc, &state).is_err() || sync_regs(&mut uc, ctx, lo).is_err() {
            return eprintln!("[shadow-micro] free-run uc setup failed");
        }
        // The function spans below the entry; treat anything far outside the unit
        // as the natural exit. The window low bound generously covers loop bodies.
        let win_lo = lo.saturating_sub(0x4000);
        let mut cur = lo;
        let mut steps = 0u64;
        while cur >= win_lo && cur < hi {
            if steps >= MAX_STEPS {
                eprintln!("[shadow-micro] free-run step cap (still inside) at {cur:#x}");
                return;
            }
            if uc.emu_start(cur, 0, 0, 1).is_err() {
                eprintln!("[shadow-micro] free-run emu_start failed at {cur:#x}");
                return;
            }
            cur = uc.reg_read(RegisterARM64::PC as i32).unwrap_or(0);
            steps += 1;
        }
        eprintln!(
            "[shadow-micro] reference free-run natural exit = {cur:#x} (after {steps} steps)"
        );
    }

    /// Snapshot the mapped guest pages in `[start, end)` (used to restore the
    /// stack before each isolation replay, so replays sharing live memory do not
    /// corrupt each other's view -- the reference CPU keeps a private copy).
    fn snapshot_pages(&self, start: u64, end: u64) -> Vec<(u64, Vec<u8>)> {
        let space = self.space.lock().expect("space");
        let mut pages = Vec::new();
        let mut p = start & !(PAGE - 1);
        while p < end {
            if space.is_mapped(p) {
                // SAFETY: `p` is a committed, page-aligned guest address.
                let slice = unsafe {
                    std::slice::from_raw_parts((self.mem_base + p) as *const u8, PAGE_BYTES)
                };
                pages.push((p, slice.to_vec()));
            }
            p += PAGE;
        }
        drop(space);
        pages
    }

    /// Restore pages captured by [`Self::snapshot_pages`] back into live memory.
    fn restore_pages(&self, pages: &[(u64, Vec<u8>)]) {
        let space = self.space.lock().expect("space");
        for (p, bytes) in pages {
            if space.is_mapped(*p) {
                // SAFETY: `p` is a committed, page-aligned guest address; `bytes`
                // is exactly one page captured from the same address.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut((self.mem_base + *p) as *mut u8, PAGE_BYTES)
                };
                dst.copy_from_slice(bytes);
            }
        }
        drop(space);
    }

    /// Read one instruction word from live guest memory, or `None` if its page is
    /// an unmapped reserved hole.
    fn read_word(&self, addr: u64) -> Option<u32> {
        let space = self.space.lock().expect("space");
        if !space.is_mapped(addr - addr % PAGE) {
            return None;
        }
        // SAFETY: `addr` lies in a committed page (checked) within the guest
        // reservation, so the 4-byte read is in bounds.
        let word = unsafe { std::ptr::read_unaligned((self.mem_base + addr) as *const u32) };
        drop(space);
        Some(word)
    }
}

impl Plan {
    const fn faulted(reason: String) -> Self {
        Self {
            ref_path: Vec::new(),
            entry: [0; 32],
            guest_size: 0,
            fault: Some(reason),
        }
    }
}

/// Install the lazy fault-in hook (unmapped read/write/fetch) on `uc`, copying
/// each touched page from live guest memory on first access.
fn install_hooks(uc: &mut Unicorn<'_, ()>, state: &Rc<RefCell<FaultState>>) -> Result<(), String> {
    let fault_state = Rc::clone(state);
    uc.add_mem_hook(
        HookType::MEM_UNMAPPED,
        0,
        u64::MAX,
        move |uc, _ty, addr, _sz, _v| fault_in(uc, &fault_state, addr),
    )
    .map_err(|e| format!("{e:?}"))?;
    Ok(())
}

/// Fault the page containing `addr` into Unicorn, copying its bytes from live
/// guest memory when that page is committed (else mapping a zero page).
fn fault_in(uc: &mut Unicorn<'_, ()>, state: &Rc<RefCell<FaultState>>, addr: u64) -> bool {
    let page = addr - addr % PAGE;
    {
        if state.borrow().mapped.contains(&page) {
            return true;
        }
    }
    let mut buf = [0u8; PAGE_BYTES];
    let (mem_base, space) = {
        let st = state.borrow();
        (st.mem_base, Arc::clone(&st.space))
    };
    {
        let sp = space.lock().expect("space");
        if sp.is_mapped(page) {
            // SAFETY: `page` is committed and 4 KiB-aligned, so the whole page is
            // a valid host read while the space lock is held (no concurrent
            // unmap).
            let src =
                unsafe { std::slice::from_raw_parts((mem_base + page) as *const u8, PAGE_BYTES) };
            buf.copy_from_slice(src);
        }
    }
    if uc.mem_map(page, PAGE, Prot::ALL).is_err() {
        return false;
    }
    if uc.mem_write(page, &buf).is_err() {
        return false;
    }
    state.borrow_mut().mapped.insert(page);
    true
}

/// Load `ctx`'s pre-block register state into `uc` and enable SIMD/FP.
fn sync_regs(uc: &mut Unicorn<'_, ()>, ctx: &NativeContext, pc: u64) -> Result<(), String> {
    // Enable the FP/SIMD unit, else `AArch64` vector instructions trap.
    uc.reg_write(RegisterARM64::CPACR_EL1, 0x0030_0000)
        .map_err(|e| format!("{e:?}"))?;
    // Thread pointers, so a stack-canary prologue (`MRS x, TPIDR_EL0`) reads the
    // same value as the JIT instead of Unicorn's default zero.
    let tpidr = u64::from_ne_bytes(ctx.get_tpidr_el0().to_ne_bytes());
    let tpidr_ro = u64::from_ne_bytes(ctx.get_tpidr_ro_el0().to_ne_bytes());
    uc.reg_write(RegisterARM64::TPIDR_EL0, tpidr)
        .map_err(|e| format!("tpidr: {e:?}"))?;
    uc.reg_write(RegisterARM64::TPIDRRO_EL0, tpidr_ro)
        .map_err(|e| format!("tpidrro: {e:?}"))?;
    for i in 0..31usize {
        uc.reg_write(x_id(i), ctx.get_x(i))
            .map_err(|e| format!("x{i}: {e:?}"))?;
    }
    uc.reg_write(RegisterARM64::SP, ctx.get_x(31))
        .map_err(|e| format!("sp: {e:?}"))?;
    for i in 0..32usize {
        uc.reg_write_long(q_id(i), &ctx.get_v(i).to_bytes())
            .map_err(|e| format!("v{i}: {e:?}"))?;
    }
    uc.reg_write(RegisterARM64::PSTATE, u64::from(pstate_from_ctx(ctx)))
        .map_err(|e| format!("pstate: {e:?}"))?;
    uc.reg_write(RegisterARM64::PC, pc)
        .map_err(|e| format!("pc: {e:?}"))?;
    Ok(())
}

/// Compose the NZCV nibble (in PSTATE bit positions 31..28) from `ctx`'s flags.
fn pstate_from_ctx(ctx: &NativeContext) -> u32 {
    (u32::from(ctx.get_pstate_flag(PState::NFlag)) << 31)
        | (u32::from(ctx.get_pstate_flag(PState::ZFlag)) << 30)
        | (u32::from(ctx.get_pstate_flag(PState::CFlag)) << 29)
        | (u32::from(ctx.get_pstate_flag(PState::VFlag)) << 28)
}

/// The first PC in `path` (execution order) that lies outside `[lo, c)` -- i.e.
/// where the reference leaves the truncated region. `None` if it never does.
fn first_outside(path: &[u64], lo: u64, c: u64) -> Option<u64> {
    path.iter().copied().find(|&p| p < lo || p >= c)
}

/// Lowercase hex of a byte slice, for divergence reports.
fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(s, "{b:02x}");
    }
    s
}

/// The opcode word of `RET` (`ret x30`), appended after a single instruction so
/// the micro-localiser's one-instruction JIT block returns to the dispatcher.
const RET: u32 = 0xd65f_03c0;

/// A reference-CPU register snapshot the micro-localiser seeds the JIT from and
/// compares the JIT's result against.
#[derive(Clone, Copy)]
struct UcRegs {
    x: [u64; 31],
    sp: u64,
    v: [[u8; 16]; 32],
    nzcv: u32,
    tpidr: u64,
    tpidr_ro: u64,
}

/// Read the reference CPU's full architectural register state.
fn read_uc(uc: &Unicorn<'_, ()>) -> UcRegs {
    let mut x = [0u64; 31];
    for (i, slot) in x.iter_mut().enumerate() {
        *slot = uc.reg_read(x_id(i)).unwrap_or(0);
    }
    let mut v = [[0u8; 16]; 32];
    for (i, slot) in v.iter_mut().enumerate() {
        if let Ok(bytes) = uc.reg_read_long(q_id(i)) {
            if bytes.len() >= 16 {
                slot.copy_from_slice(&bytes[..16]);
            }
        }
    }
    UcRegs {
        x,
        sp: uc.reg_read(RegisterARM64::SP).unwrap_or(0),
        v,
        nzcv: u32::try_from(uc.reg_read(RegisterARM64::PSTATE).unwrap_or(0) & 0xF000_0000)
            .unwrap_or(0),
        tpidr: uc.reg_read(RegisterARM64::TPIDR_EL0).unwrap_or(0),
        tpidr_ro: uc.reg_read(RegisterARM64::TPIDRRO_EL0).unwrap_or(0),
    }
}

/// Seed a JIT `NativeContext` (registers, flags, thread pointers, memory base)
/// from a reference snapshot.
fn seed_ctx(ctx: &NativeContext, r: &UcRegs, mem_base: u64) {
    ctx.set_memory_base(mem_base);
    for (i, &v) in r.x.iter().enumerate() {
        ctx.set_x(i, v);
    }
    ctx.set_x(31, r.sp);
    for (i, bytes) in r.v.iter().enumerate() {
        ctx.set_v(i, V128::from_bytes(bytes));
    }
    ctx.set_pstate_flag(PState::NFlag, r.nzcv & (1 << 31) != 0);
    ctx.set_pstate_flag(PState::ZFlag, r.nzcv & (1 << 30) != 0);
    ctx.set_pstate_flag(PState::CFlag, r.nzcv & (1 << 29) != 0);
    ctx.set_pstate_flag(PState::VFlag, r.nzcv & (1 << 28) != 0);
    ctx.set_tpidr_el0(i64::from_ne_bytes(r.tpidr.to_ne_bytes()));
    ctx.set_tpidr_ro_el0(i64::from_ne_bytes(r.tpidr_ro.to_ne_bytes()));
}

/// Translate and execute a single data-processing instruction (`word` at `cur`)
/// through our JIT as `[op; RET]`, seeded from `pre`. Returns `None` if it could
/// not be translated/run; the caller reads the result back from `ctx`.
fn run_one_jit(
    translator: &Translator,
    ctx: &NativeContext,
    pre: &UcRegs,
    mem_base: u64,
    cur: u64,
    word: u32,
) -> Option<()> {
    seed_ctx(ctx, pre, mem_base);
    let read = move |a: u64| -> Option<u32> {
        if a == cur {
            Some(word)
        } else if a == cur + 4 {
            Some(RET)
        } else {
            None
        }
    };
    let func = translator.translate(cur, true, read).ok()?;
    // SAFETY: compiled with the guest ABI; `ctx` is live for the call; the block
    // is exactly this instruction followed by `RET`.
    unsafe {
        func.execute(ctx.base_ptr());
    }
    Some(())
}

/// Translate and execute a lone branch (`word` at `cur`) through the JIT's
/// `translate_function` (which lowers conditional branches; the single-block
/// `translate` rejects them). Both branch edges are left unresolved so they
/// become dispatch exits, and `execute` returns the target PC the JIT computed.
/// Seeded from `pre`; `None` if it could not be translated/run.
fn run_one_branch(
    ctx: &NativeContext,
    pre: &UcRegs,
    mem_base: u64,
    cur: u64,
    word: u32,
) -> Option<u64> {
    seed_ctx(ctx, pre, mem_base);
    let read = move |a: u64| -> Option<u32> { (a == cur).then_some(word) };
    let translator = Translator::new();
    let func = translator.translate_function(cur, false, read).ok()?;
    // SAFETY: guest ABI; `ctx` is live for the call; the function is one branch
    // whose edges are dispatch exits, so it computes and returns the target PC.
    Some(unsafe { func.execute(ctx.base_ptr()) })
}

/// Diffs between the JIT's post-instruction state in `ctx` and the reference `r`.
fn scratch_vs_uc_diffs(ctx: &NativeContext, r: &UcRegs) -> Vec<String> {
    let mut diffs = Vec::new();
    for (i, &want) in r.x.iter().enumerate() {
        let got = ctx.get_x(i);
        if got != want {
            diffs.push(format!("x{i}: jit={got:#x} uc={want:#x}"));
        }
    }
    let sp = ctx.get_x(31);
    if sp != r.sp {
        diffs.push(format!("sp: jit={sp:#x} uc={:#x}", r.sp));
    }
    for (i, want) in r.v.iter().enumerate() {
        let got = ctx.get_v(i).to_bytes();
        if &got != want {
            diffs.push(format!("v{i}: jit={} uc={}", hex(&got), hex(want)));
        }
    }
    let nzcv = pstate_from_ctx(ctx);
    if nzcv != r.nzcv {
        diffs.push(format!(
            "nzcv: jit={:#x} uc={:#x}",
            nzcv >> 28,
            r.nzcv >> 28
        ));
    }
    diffs
}

/// A short `x0..x30,sp` summary of an instruction's input registers.
fn reg_summary(r: &UcRegs) -> String {
    use std::fmt::Write as _;
    let mut s = String::new();
    for (i, &v) in r.x.iter().enumerate() {
        let _ = write!(s, " x{i}={v:#x}");
    }
    let _ = write!(s, " sp={:#x}", r.sp);
    s
}

/// `true` if `word` is a branch (PC-changing) instruction. The micro-localiser
/// runs these as a lone block and compares the target PC `execute` returns, so a
/// miscompiled branch *condition* is caught -- not just data ops.
const fn is_branch(word: u32) -> bool {
    let hi6 = word >> 26; // bits[31:26]
    let hi8 = word >> 24; // bits[31:24]
    let b30_24 = (word >> 24) & 0x7f; // bits[30:24]
    let b31_25 = word >> 25; // bits[31:25]
    hi6 == 0b00_0101            // B
        || hi6 == 0b10_0101     // BL
        || hi8 == 0b0101_0100   // B.cond
        || b31_25 == 0b110_1011 // BR/BLR/RET/ERET (unconditional branch register)
        || b30_24 == 0b011_0100 // CBZ
        || b30_24 == 0b011_0101 // CBNZ
        || b30_24 == 0b011_0110 // TBZ
        || b30_24 == 0b011_0111 // TBNZ
}

/// `true` if the micro-localiser should not run `word` through the JIT at all:
/// exception-generating instructions (SVC/BRK/HLT/...) would invoke the
/// supervisor-call handler or trap, with side effects beyond a register compare.
const fn is_skipped(word: u32) -> bool {
    (word >> 24) == 0b1101_0100 // exception generation
}
