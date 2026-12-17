// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! HLE `jit:u` (`nn::jit` / `IJitEnvironment`) service.
//!
//! Titles that bundle a dynamic recompiler plugin NRO (such as *Super Mario 3D
//! All-Stars*'s N64/GC/Wii emulators) request `"jit:u"` from `sm:`, create an
//! `IJitEnvironment` backed by two `KCodeMemory` handles (`RX` + `RO`), load
//! their plugin NRO via `LoadPlugin`, configure it via `Control`, and emit
//! dynamically compiled `AArch64` machine code via `GenerateCode`.
//!
//! Instead of spawning the firmware `jit` sysmodule process, this HLE
//! implementation maps the owner `RX`/`RO` views and writable `RW` aliases over
//! the same backing physical pages inside the process's host-mapped address
//! space, maps the plugin NRO + stack + scratch heap into an isolated sandbox
//! range, and executes the plugin's `AArch64` callbacks directly on `armeilleure`
//! at native JIT speed.

#![allow(unsafe_code)] // Native JIT invocation and direct guest sandbox memory access.

use std::collections::HashMap;

use armeilleure::instructions::{
    JitResolveHandler, SynchronizationHandler, swap_jit_resolve_handler,
    swap_synchronization_handler,
};
use armeilleure::state::NativeContext;
use armeilleure::translation::{GuestFunction, TranslatedFunction, Translator};
use ryujinx_horizon::sf::service::{IpcService, RequestMemory, ServiceContext, ServiceReply};

/// Generic Horizon `Result` error returned when a `jit:u` call fails validation
/// or a plugin callback reports an error.
const RESULT_JIT_ERROR: u32 = 0x0000_D801;

/// Alignment of stack frames and scratch-heap allocations (`AArch64` `AAPCS64`).
const STACK_ALIGN: u64 = 16;

/// Plugin stack size (128 KiB).
const PLUGIN_STACK_SIZE: u64 = 0x2_0000;

/// Plugin scratch-heap capacity for marshalling `LoadPlugin`/`Control`/`GenerateCode`
/// arguments and I/O buffers (4 MiB).
const PLUGIN_SCRATCH_SIZE: u64 = 0x40_0000;

/// Helper function names exposed to JIT plugins via `_resolve`.
const HELPER_NAMES: [&str; 7] = [
    "_stop", "_resolve", "_panic", "memcpy", "memmove", "memset", "memcmp",
];

/// `AArch64` `SVC #0; RET` placeholder words written into each 8-byte helper slot.
const HELPER_STUB_WORDS: [u32; 2] = [0xD400_0001, 0xD65F_03C0];

/// `NRO0` magic (`"NRO0"` little-endian).
const NRO0_MAGIC: u32 = 0x304F_524E;
/// `MOD0` magic (`"MOD0"` little-endian).
const MOD0_MAGIC: u32 = 0x3044_4F4D;

/// ELF dynamic table tags.
const DT_NULL: u64 = 0;
const DT_STRTAB: u64 = 5;
const DT_SYMTAB: u64 = 6;
const DT_RELA: u64 = 7;
const DT_RELASZ: u64 = 8;
const DT_SYMENT: u64 = 11;
const DT_RELRSZ: u64 = 35;
const DT_RELR: u64 = 36;

/// ELF `AArch64` relocation types.
const R_AARCH64_ABS64: u32 = 257;
const R_AARCH64_GLOB_DAT: u32 = 1025;
const R_AARCH64_JUMP_SLOT: u32 = 1026;
const R_AARCH64_RELATIVE: u32 = 1027;

/// CMIF command IDs for `jit:u`.
mod jit_cmd {
    pub const CREATE_JIT_ENVIRONMENT: u32 = 0;
}

/// CMIF command IDs for `IJitEnvironment`.
mod env_cmd {
    pub const GENERATE_CODE: u32 = 0;
    pub const CONTROL: u32 = 1;
    pub const LOAD_PLUGIN: u32 = 1000;
    pub const GET_CODE_ADDRESS: u32 = 1001;
}

/// Address + byte length range exchanged with `nn::jit` plugin callbacks.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct CodeRange {
    offset: u64,
    size: u64,
}

impl CodeRange {
    fn from_le_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 16 {
            return None;
        }
        Some(Self {
            offset: u64::from_le_bytes(bytes[0..8].try_into().ok()?),
            size: u64::from_le_bytes(bytes[8..16].try_into().ok()?),
        })
    }

    fn write_le_bytes(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.offset.to_le_bytes());
        out.extend_from_slice(&self.size.to_le_bytes());
    }
}

/// Plugin memory configuration struct passed to `nnjitpluginOnPrepared`,
/// `nnjitpluginControl`, and `nnjitpluginGenerateCode`.
#[allow(clippy::struct_field_names)]
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct JitConfiguration {
    user_rx_memory: CodeRange,
    user_ro_memory: CodeRange,
    transfer_memory: CodeRange,
    sys_rx_memory: CodeRange,
    sys_ro_memory: CodeRange,
}

impl JitConfiguration {
    fn to_le_bytes(self) -> [u8; 80] {
        let mut buf = [0u8; 80];
        let fields = [
            self.user_rx_memory.offset,
            self.user_rx_memory.size,
            self.user_ro_memory.offset,
            self.user_ro_memory.size,
            self.transfer_memory.offset,
            self.transfer_memory.size,
            self.sys_rx_memory.offset,
            self.sys_rx_memory.size,
            self.sys_ro_memory.offset,
            self.sys_ro_memory.size,
        ];
        for (i, v) in fields.into_iter().enumerate() {
            buf[i * 8..(i + 1) * 8].copy_from_slice(&v.to_le_bytes());
        }
        buf
    }
}

/// Exported callback virtual addresses resolved from a loaded JIT plugin NRO.
#[derive(Clone, Copy, Debug, Default)]
struct PluginCallbacks {
    rtld_init: u64,
    control: u64,
    resolve_basic_symbols: u64,
    setup_diagnostics: u64,
    configure: u64,
    generate_code: u64,
    get_version: u64,
    on_prepared: u64,
}

/// Parsed ELF metadata from a JIT plugin NRO's `MOD0` header.
#[derive(Debug, Default)]
struct ParsedNroElf {
    symbols: HashMap<String, u64>,
    symtab_values: Vec<u64>,
    rela_offset: usize,
    rela_count: usize,
    relr_offset: usize,
    relr_count: usize,
    bss_end: usize,
}

fn read_u32_le(bytes: &[u8], off: usize) -> Option<u32> {
    Some(u32::from_le_bytes(
        bytes.get(off..off + 4)?.try_into().ok()?,
    ))
}

fn read_i32_le(bytes: &[u8], off: usize) -> Option<i32> {
    Some(i32::from_le_bytes(
        bytes.get(off..off + 4)?.try_into().ok()?,
    ))
}

fn read_u64_le(bytes: &[u8], off: usize) -> Option<u64> {
    Some(u64::from_le_bytes(
        bytes.get(off..off + 8)?.try_into().ok()?,
    ))
}

fn read_i64_le(bytes: &[u8], off: usize) -> Option<i64> {
    Some(i64::from_le_bytes(
        bytes.get(off..off + 8)?.try_into().ok()?,
    ))
}

/// Parse exported ELF symbols and dynamic relocation table bounds from an
/// `AArch64` Switch NRO image via its `MOD0` header.
fn parse_nro_elf(nro: &[u8]) -> Option<ParsedNroElf> {
    let mod_offset = usize::try_from(read_u32_le(nro, 4)?).ok()?;
    if read_u32_le(nro, mod_offset)? != MOD0_MAGIC {
        return None;
    }
    let dyn_rel = read_i32_le(nro, mod_offset + 4)?;
    let bss_end_rel = read_i32_le(nro, mod_offset + 12)?;
    let dyn_start = usize::try_from(isize::try_from(mod_offset).ok()? + dyn_rel as isize).ok()?;
    let bss_end = usize::try_from(isize::try_from(mod_offset).ok()? + bss_end_rel as isize)
        .unwrap_or(nro.len());

    let mut strtab = 0usize;
    let mut symtab = 0usize;
    let mut syment = 24usize;
    let mut rela_offset = 0usize;
    let mut rela_sz = 0usize;
    let mut relr_offset = 0usize;
    let mut relr_bytes = 0usize;

    let mut pos = dyn_start;
    while pos + 16 <= nro.len() {
        let tag = read_u64_le(nro, pos)?;
        let val = read_u64_le(nro, pos + 8)?;
        pos += 16;
        match tag {
            DT_NULL => break,
            DT_STRTAB => strtab = usize::try_from(val).ok()?,
            DT_SYMTAB => symtab = usize::try_from(val).ok()?,
            DT_SYMENT => syment = usize::try_from(val).ok()?,
            DT_RELA => rela_offset = usize::try_from(val).ok()?,
            DT_RELASZ => rela_sz = usize::try_from(val).ok()?,
            DT_RELR => relr_offset = usize::try_from(val).ok()?,
            DT_RELRSZ => relr_bytes = usize::try_from(val).ok()?,
            _ => {}
        }
    }

    let mut symbols = HashMap::new();
    let mut symtab_values = Vec::new();
    if symtab > 0 && strtab > symtab && syment >= 24 && strtab <= nro.len() {
        let mut sym_pos = symtab;
        while sym_pos + syment <= strtab {
            let st_name = usize::try_from(read_u32_le(nro, sym_pos)?).ok()?;
            let st_value = read_u64_le(nro, sym_pos + 8)?;
            symtab_values.push(st_value);
            if st_value != 0 {
                let name_start = strtab.saturating_add(st_name);
                if name_start < nro.len() {
                    let name_end = nro[name_start..]
                        .iter()
                        .position(|&b| b == 0)
                        .map_or(nro.len(), |p| name_start + p);
                    if let Ok(name) = std::str::from_utf8(&nro[name_start..name_end]) {
                        symbols.insert(name.to_owned(), st_value);
                    }
                }
            }
            sym_pos += syment;
        }
    }

    Some(ParsedNroElf {
        symbols,
        symtab_values,
        rela_offset,
        rela_count: rela_sz / 24,
        relr_offset,
        relr_count: relr_bytes / 8,
        bss_end,
    })
}

/// Apply ELF `DT_RELA` and `DT_RELR` relocations to a loaded NRO image mapped
/// at `reloc_base` in guest memory (`host_ptr = memory_base + reloc_base`).
///
/// # Safety
///
/// `image_ptr` must point to a writable slice of at least `image_len` bytes.
unsafe fn apply_nro_relocations(
    image_ptr: *mut u8,
    image_len: usize,
    reloc_base: u64,
    nro: &[u8],
    parsed: &ParsedNroElf,
) {
    let write_u64 = |offset: usize, value: u64| {
        if offset + 8 <= image_len {
            // SAFETY: bounds checked above against writable `image_len`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    value.to_le_bytes().as_ptr(),
                    image_ptr.add(offset),
                    8,
                );
            }
        }
    };
    let read_u64 = |offset: usize| -> u64 {
        if offset + 8 <= image_len {
            let mut bytes = [0u8; 8];
            // SAFETY: bounds checked above against readable `image_len`.
            unsafe {
                std::ptr::copy_nonoverlapping(image_ptr.add(offset), bytes.as_mut_ptr(), 8);
            }
            u64::from_le_bytes(bytes)
        } else {
            0
        }
    };

    for i in 0..parsed.rela_count {
        let entry_off = parsed.rela_offset.saturating_add(i * 24);
        let Some(r_offset) = read_u64_le(nro, entry_off) else {
            break;
        };
        let Some(r_info) = read_u64_le(nro, entry_off + 8) else {
            break;
        };
        let Some(r_addend) = read_i64_le(nro, entry_off + 16) else {
            break;
        };
        let Ok(target_off) = usize::try_from(r_offset) else {
            continue;
        };
        #[allow(clippy::cast_possible_truncation)]
        let r_type = (r_info & 0xFFFF_FFFF) as u32;
        let r_sym = usize::try_from(r_info >> 32).unwrap_or(usize::MAX);
        match r_type {
            R_AARCH64_RELATIVE => {
                write_u64(target_off, reloc_base.wrapping_add_signed(r_addend));
            }
            R_AARCH64_ABS64 | R_AARCH64_GLOB_DAT | R_AARCH64_JUMP_SLOT => {
                if let Some(&sym_val) = parsed.symtab_values.get(r_sym) {
                    if sym_val != 0 {
                        let resolved = reloc_base
                            .wrapping_add(sym_val)
                            .wrapping_add_signed(r_addend);
                        write_u64(target_off, resolved);
                    }
                }
            }
            _ => {}
        }
    }

    let mut relr_where = 0usize;
    for i in 0..parsed.relr_count {
        let entry_off = parsed.relr_offset.saturating_add(i * 8);
        let Some(relr) = read_u64_le(nro, entry_off) else {
            break;
        };
        if (relr & 1) == 0 {
            if let Ok(off) = usize::try_from(relr) {
                relr_where = off;
                let cur = read_u64(relr_where);
                write_u64(relr_where, cur.wrapping_add(reloc_base));
                relr_where = relr_where.saturating_add(8);
            }
        } else {
            for bit in 1..64usize {
                if (relr & (1u64 << bit)) != 0 {
                    let target = relr_where.saturating_add((bit - 1) * 8);
                    let cur = read_u64(target);
                    write_u64(target, cur.wrapping_add(reloc_base));
                }
            }
            relr_where = relr_where.saturating_add(63 * 8);
        }
    }
}

/// RAII guard that suspends the calling guest thread's synchronization handler
/// while synchronous `jit:u` plugin code executes on this host thread.
struct SuspendSyncGuard {
    prev_sync: Option<SynchronizationHandler>,
    prev_resolve: Option<JitResolveHandler>,
}

impl SuspendSyncGuard {
    fn new() -> Self {
        Self {
            prev_sync: swap_synchronization_handler(None),
            prev_resolve: swap_jit_resolve_handler(None),
        }
    }
}

impl Drop for SuspendSyncGuard {
    fn drop(&mut self) {
        let _ = swap_jit_resolve_handler(self.prev_resolve.take());
        let _ = swap_synchronization_handler(self.prev_sync.take());
    }
}

/// Executes a loaded `AArch64` JIT plugin NRO synchronously inside the guest's
/// host-mapped address space using `armeilleure`.
struct JitPluginRunner {
    memory_base: u64,
    code_start: u64,
    code_end: u64,
    top_of_stack: u64,
    scratch_base: u64,
    scratch_limit: u64,
    scratch_cursor: u64,
    stop_va: u64,
    panic_va: u64,
    resolve_va: u64,
    memcpy_va: u64,
    memmove_va: u64,
    memset_va: u64,
    memcmp_va: u64,
    helpers_by_name: HashMap<String, u64>,
    translator: Translator,
    cache: HashMap<u64, TranslatedFunction>,
    ctx: NativeContext,
}

impl JitPluginRunner {
    /// Load `nro` into the allocated writable sandbox `[sandbox_va, sandbox_va + sandbox_size)`,
    /// apply ELF relocations, write helper stubs, and return the runner + resolved callbacks.
    fn load(
        memory_base: u64,
        sandbox_va: u64,
        sandbox_size: u64,
        nro: &[u8],
        parsed: &ParsedNroElf,
        image_len: usize,
    ) -> Result<(Self, PluginCallbacks), u32> {
        let helpers_off = u64::try_from(image_len)
            .map_err(|_| RESULT_JIT_ERROR)?
            .next_multiple_of(STACK_ALIGN);
        let helpers_size = (HELPER_NAMES.len() as u64) * 8;
        let stack_base = sandbox_va + (helpers_off + helpers_size).next_multiple_of(STACK_ALIGN);
        let top_of_stack = stack_base + PLUGIN_STACK_SIZE;
        let scratch_base = top_of_stack;
        let scratch_limit = sandbox_va + sandbox_size;
        if scratch_base >= scratch_limit {
            return Err(RESULT_JIT_ERROR);
        }

        // Copy NRO into sandbox and zero trailing BSS + helpers + stack.
        let sandbox_host = (memory_base.wrapping_add(sandbox_va)) as *mut u8;
        // SAFETY: `sandbox_va..sandbox_va + sandbox_size` was just allocated and
        // mapped `PAGE_READWRITE` in this process's host-mapped reservation.
        unsafe {
            std::ptr::write_bytes(sandbox_host, 0, usize::try_from(sandbox_size).unwrap_or(0));
            std::ptr::copy_nonoverlapping(nro.as_ptr(), sandbox_host, nro.len());
            apply_nro_relocations(sandbox_host, image_len, sandbox_va, nro, parsed);
        }

        let mut helpers_by_name = HashMap::with_capacity(HELPER_NAMES.len());
        for (idx, name) in HELPER_NAMES.iter().enumerate() {
            let va = sandbox_va + helpers_off + (idx as u64) * 8;
            helpers_by_name.insert((*name).to_owned(), va);
            let slot_ptr = (memory_base.wrapping_add(va)) as *mut u8;
            // SAFETY: `va..va + 8` lies within `[sandbox_va, stack_base)`.
            unsafe {
                let mut stub = [0u8; 8];
                stub[0..4].copy_from_slice(&HELPER_STUB_WORDS[0].to_le_bytes());
                stub[4..8].copy_from_slice(&HELPER_STUB_WORDS[1].to_le_bytes());
                std::ptr::copy_nonoverlapping(stub.as_ptr(), slot_ptr, 8);
            }
        }

        let sym = |name: &str| -> u64 {
            parsed
                .symbols
                .get(name)
                .copied()
                .map_or(0, |off| sandbox_va.wrapping_add(off))
        };
        let callbacks = PluginCallbacks {
            rtld_init: sym("_init"),
            control: sym("nnjitpluginControl"),
            resolve_basic_symbols: sym("nnjitpluginResolveBasicSymbols"),
            setup_diagnostics: sym("nnjitpluginSetupDiagnostics"),
            configure: sym("nnjitpluginConfigure"),
            generate_code: sym("nnjitpluginGenerateCode"),
            get_version: sym("nnjitpluginGetVersion"),
            on_prepared: sym("nnjitpluginOnPrepared"),
        };

        let ctx = NativeContext::new();
        ctx.set_memory_base(memory_base);

        let runner = Self {
            memory_base,
            code_start: sandbox_va,
            code_end: sandbox_va + helpers_off + helpers_size,
            top_of_stack,
            scratch_base,
            scratch_limit,
            scratch_cursor: scratch_base,
            stop_va: helpers_by_name["_stop"],
            panic_va: helpers_by_name["_panic"],
            resolve_va: helpers_by_name["_resolve"],
            memcpy_va: helpers_by_name["memcpy"],
            memmove_va: helpers_by_name["memmove"],
            memset_va: helpers_by_name["memset"],
            memcmp_va: helpers_by_name["memcmp"],
            helpers_by_name,
            translator: Translator::new(),
            cache: HashMap::new(),
            ctx,
        };
        Ok((runner, callbacks))
    }

    const fn reset_scratch(&mut self) {
        self.scratch_cursor = self.scratch_base;
    }

    fn alloc_scratch(&mut self, bytes: &[u8]) -> Result<u64, u32> {
        let aligned_len = (bytes.len() as u64).max(1).next_multiple_of(STACK_ALIGN);
        let addr = self.scratch_cursor;
        let next = addr.checked_add(aligned_len).ok_or(RESULT_JIT_ERROR)?;
        if next > self.scratch_limit {
            tracing::error!(
                needed = aligned_len,
                avail = self.scratch_limit.saturating_sub(addr),
                "jit:u plugin scratch heap exhausted"
            );
            return Err(RESULT_JIT_ERROR);
        }
        self.scratch_cursor = next;
        if !bytes.is_empty() {
            self.write_bytes(addr, bytes);
        }
        Ok(addr)
    }

    fn alloc_scratch_zeroed(&mut self, len: usize) -> Result<u64, u32> {
        let aligned_len = (len as u64).max(1).next_multiple_of(STACK_ALIGN);
        let addr = self.scratch_cursor;
        let next = addr.checked_add(aligned_len).ok_or(RESULT_JIT_ERROR)?;
        if next > self.scratch_limit {
            return Err(RESULT_JIT_ERROR);
        }
        self.scratch_cursor = next;
        if len > 0 {
            let ptr = (self.memory_base.wrapping_add(addr)) as *mut u8;
            // SAFETY: `[addr, next)` lies within the writable scratch heap.
            unsafe {
                std::ptr::write_bytes(ptr, 0, len);
            }
        }
        Ok(addr)
    }

    const fn write_bytes(&self, va: u64, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        let ptr = (self.memory_base.wrapping_add(va)) as *mut u8;
        // SAFETY: callers only write to allocated RW sandbox / scratch ranges.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len());
        }
    }

    const fn read_bytes(&self, va: u64, out: &mut [u8]) {
        if out.is_empty() {
            return;
        }
        let ptr = (self.memory_base.wrapping_add(va)) as *const u8;
        // SAFETY: callers only read from allocated sandbox / scratch ranges.
        unsafe {
            std::ptr::copy_nonoverlapping(ptr, out.as_mut_ptr(), out.len());
        }
    }

    const fn read_i32(&self, va: u64) -> i32 {
        let mut buf = [0u8; 4];
        self.read_bytes(va, &mut buf);
        i32::from_le_bytes(buf)
    }

    fn read_code_range(&self, va: u64) -> CodeRange {
        let mut buf = [0u8; 16];
        self.read_bytes(va, &mut buf);
        CodeRange::from_le_bytes(&buf).unwrap_or_default()
    }

    fn read_c_string(&self, va: u64) -> String {
        let mut bytes = Vec::with_capacity(32);
        for off in 0..256u64 {
            let ptr = (self.memory_base.wrapping_add(va.wrapping_add(off))) as *const u8;
            // SAFETY: `va` points to a null-terminated constant string inside the plugin NRO.
            let b = unsafe { ptr.read() };
            if b == 0 {
                break;
            }
            bytes.push(b);
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn get_or_translate(&mut self, pc: u64) -> Result<GuestFunction, u32> {
        if let Some(func) = self.cache.get(&pc) {
            return Ok(func.func());
        }
        let mem_base = self.memory_base;
        let code_start = self.code_start;
        let code_end = self.code_end;
        let reader = |addr: u64| -> Option<u32> {
            if addr < code_start || addr.saturating_add(4) > code_end || (addr & 3) != 0 {
                return None;
            }
            let ptr = (mem_base.wrapping_add(addr)) as *const u8;
            let mut bytes = [0u8; 4];
            // SAFETY: `addr..addr + 4` is within `[code_start, code_end)` of the mapped NRO.
            unsafe {
                std::ptr::copy_nonoverlapping(ptr, bytes.as_mut_ptr(), 4);
            }
            Some(u32::from_le_bytes(bytes))
        };
        let translated = self
            .translator
            .translate_function(pc, false, reader)
            .map_err(|err| {
                tracing::error!(pc = format_args!("{pc:#x}"), %err, "jit:u plugin translation failed");
                RESULT_JIT_ERROR
            })?;
        let fn_ptr = translated.func();
        self.cache.insert(pc, translated);
        Ok(fn_ptr)
    }

    /// Execute one `AArch64` helper stub (`_resolve`, `memcpy`, `memmove`, `memset`, `memcmp`, `_panic`)
    /// directly in Rust and return `Some(next_pc)` (`None` to stop execution).
    fn handle_helper(&self, pc: u64) -> Option<u64> {
        let lr = self.ctx.get_x(30);
        if pc == self.memcpy_va || pc == self.memmove_va {
            let dst = self.ctx.get_x(0);
            let src = self.ctx.get_x(1);
            let len = usize::try_from(self.ctx.get_x(2)).unwrap_or(0);
            if len > 0 {
                let dst_ptr = (self.memory_base.wrapping_add(dst)) as *mut u8;
                let src_ptr = (self.memory_base.wrapping_add(src)) as *const u8;
                // SAFETY: plugin passes valid mapped source and destination buffers.
                unsafe {
                    std::ptr::copy(src_ptr, dst_ptr, len);
                }
            }
            return Some(lr);
        }
        if pc == self.memset_va {
            let dst = self.ctx.get_x(0);
            #[allow(clippy::cast_possible_truncation)]
            let byte = (self.ctx.get_x(1) & 0xFF) as u8;
            let len = usize::try_from(self.ctx.get_x(2)).unwrap_or(0);
            if len > 0 {
                let dst_ptr = (self.memory_base.wrapping_add(dst)) as *mut u8;
                // SAFETY: plugin passes valid mapped destination buffer.
                unsafe {
                    std::ptr::write_bytes(dst_ptr, byte, len);
                }
            }
            return Some(lr);
        }
        if pc == self.memcmp_va {
            let a = self.ctx.get_x(0);
            let b = self.ctx.get_x(1);
            let len = usize::try_from(self.ctx.get_x(2)).unwrap_or(0);
            let cmp = if len > 0 {
                let a_ptr = (self.memory_base.wrapping_add(a)) as *const u8;
                let b_ptr = (self.memory_base.wrapping_add(b)) as *const u8;
                // SAFETY: plugin passes valid mapped buffers.
                let (sa, sb) = unsafe {
                    (
                        std::slice::from_raw_parts(a_ptr, len),
                        std::slice::from_raw_parts(b_ptr, len),
                    )
                };
                match sa.cmp(sb) {
                    std::cmp::Ordering::Less => -1i32,
                    std::cmp::Ordering::Equal => 0,
                    std::cmp::Ordering::Greater => 1,
                }
            } else {
                0i32
            };
            self.ctx
                .set_x(0, u64::from(u32::from_ne_bytes(cmp.to_ne_bytes())));
            return Some(lr);
        }
        if pc == self.resolve_va {
            let name_ptr = self.ctx.get_x(0);
            let name = self.read_c_string(name_ptr);
            let target = if let Some(&addr) = self.helpers_by_name.get(&name) {
                addr
            } else {
                tracing::warn!(symbol = %name, "jit:u plugin requested unknown basic symbol");
                self.panic_va
            };
            self.ctx.set_x(0, target);
            return Some(lr);
        }
        if pc == self.panic_va {
            tracing::error!(lr = format_args!("{lr:#x}"), "jit:u plugin invoked _panic");
            return None;
        }
        Some(pc)
    }

    /// Invoke an exported `AArch64` plugin callback following `AAPCS64` (first 8
    /// integer args in `X0..X7`, remaining args spilled onto the 16-byte-aligned
    /// stack in ascending order).
    fn call_function(&mut self, func_va: u64, args: &[u64]) -> Result<u64, u32> {
        if func_va == 0 {
            return Err(RESULT_JIT_ERROR);
        }
        let _sync_guard = SuspendSyncGuard::new();

        for reg in 0..8 {
            self.ctx.set_x(reg, args.get(reg).copied().unwrap_or(0));
        }
        let sp = if args.len() > 8 {
            let extra_bytes = ((args.len() - 8) as u64) * 8;
            let aligned_sp = (self.top_of_stack - extra_bytes) & !(STACK_ALIGN - 1);
            for (idx, &val) in args[8..].iter().enumerate() {
                self.write_bytes(aligned_sp + (idx as u64) * 8, &val.to_le_bytes());
            }
            aligned_sp
        } else {
            self.top_of_stack
        };
        self.ctx.set_x(31, sp);
        self.ctx.set_x(30, self.stop_va);
        self.ctx.set_memory_base(self.memory_base);

        let ctx_ptr = self.ctx.base_ptr();
        let mut pc = func_va;
        while pc != self.stop_va {
            if pc == self.memcpy_va
                || pc == self.memmove_va
                || pc == self.memset_va
                || pc == self.memcmp_va
                || pc == self.resolve_va
                || pc == self.panic_va
            {
                let Some(next_pc) = self.handle_helper(pc) else {
                    return Err(RESULT_JIT_ERROR);
                };
                pc = next_pc;
                continue;
            }
            let guest_fn = self.get_or_translate(pc)?;
            // SAFETY: `guest_fn` is a valid AArch64->x86_64 block compiled for
            // this plugin NRO; `ctx_ptr` points to our live `NativeContext`.
            pc = unsafe { guest_fn(ctx_ptr) };
            if !self.ctx.get_running() {
                break;
            }
        }
        Ok(self.ctx.get_x(0))
    }
}

/// Top-level `jit:u` service registered with `sm:`.
pub struct JitService {
    memory_base: u64,
    pending_objects: Vec<Box<dyn IpcService>>,
}

impl JitService {
    /// Create a `jit:u` service bound to the guest process's host memory base.
    #[must_use]
    pub const fn new(memory_base: u64) -> Self {
        Self {
            memory_base,
            pending_objects: Vec::new(),
        }
    }
}

impl IpcService for JitService {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        self.dispatch_with_memory(ctx, &[], None)
    }

    fn dispatch_with_memory(
        &mut self,
        ctx: &ServiceContext,
        _in_objects: &[&dyn IpcService],
        memory: Option<&dyn RequestMemory>,
    ) -> ServiceReply {
        match ctx.command_id {
            jit_cmd::CREATE_JIT_ENVIRONMENT => {
                if ctx.input.len() < 16 || ctx.request.copy_handles.len() < 3 {
                    return ServiceReply::err(RESULT_JIT_ERROR);
                }
                let Some(mem) = memory else {
                    return ServiceReply::err(RESULT_JIT_ERROR);
                };
                let rx_size = read_u64_le(ctx.input, 0).unwrap_or(0);
                let rodata_size = read_u64_le(ctx.input, 8).unwrap_or(0);
                let rx_handle = i32::from_ne_bytes(ctx.request.copy_handles[1].to_ne_bytes());
                let rodata_handle = i32::from_ne_bytes(ctx.request.copy_handles[2].to_ne_bytes());

                let (user_rx_va, sys_rx_va) =
                    match mem.map_jit_code_memory(rx_handle, rx_size, true) {
                        Ok(pair) => pair,
                        Err(code) => return ServiceReply::err(code),
                    };
                let (user_rodata_va, sys_rodata_va) =
                    match mem.map_jit_code_memory(rodata_handle, rodata_size, false) {
                        Ok(pair) => pair,
                        Err(code) => return ServiceReply::err(code),
                    };

                tracing::info!(
                    user_rx = format_args!("{user_rx_va:#x}"),
                    sys_rx = format_args!("{sys_rx_va:#x}"),
                    rx_size = format_args!("{rx_size:#x}"),
                    user_ro = format_args!("{user_rodata_va:#x}"),
                    sys_ro = format_args!("{sys_rodata_va:#x}"),
                    ro_size = format_args!("{rodata_size:#x}"),
                    "jit:u CreateJitEnvironment mapped RX/RO views"
                );

                let env = JitEnvironment::new(
                    self.memory_base,
                    CodeRange {
                        offset: user_rx_va,
                        size: rx_size,
                    },
                    CodeRange {
                        offset: user_rodata_va,
                        size: rodata_size,
                    },
                    CodeRange {
                        offset: sys_rx_va,
                        size: rx_size,
                    },
                    CodeRange {
                        offset: sys_rodata_va,
                        size: rodata_size,
                    },
                );
                self.pending_objects.push(Box::new(env));
                ServiceReply::ok(Vec::new())
            }
            cmd => {
                tracing::warn!(cmd, "jit:u: unhandled command");
                ServiceReply::err(RESULT_JIT_ERROR)
            }
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending_objects)
    }
}

/// Per-session `IJitEnvironment` instance returned by `jit:u::CreateJitEnvironment`.
struct JitEnvironment {
    memory_base: u64,
    config: JitConfiguration,
    callbacks: PluginCallbacks,
    runner: Option<JitPluginRunner>,
}

impl JitEnvironment {
    const fn new(
        memory_base: u64,
        user_rx: CodeRange,
        user_rodata: CodeRange,
        sys_rx: CodeRange,
        sys_rodata: CodeRange,
    ) -> Self {
        Self {
            memory_base,
            config: JitConfiguration {
                user_rx_memory: user_rx,
                user_ro_memory: user_rodata,
                transfer_memory: CodeRange { offset: 0, size: 0 },
                sys_rx_memory: sys_rx,
                sys_ro_memory: sys_rodata,
            },
            callbacks: PluginCallbacks {
                rtld_init: 0,
                control: 0,
                resolve_basic_symbols: 0,
                setup_diagnostics: 0,
                configure: 0,
                generate_code: 0,
                get_version: 0,
                on_prepared: 0,
            },
            runner: None,
        }
    }

    fn cmd_load_plugin(
        &mut self,
        ctx: &ServiceContext,
        memory: Option<&dyn RequestMemory>,
    ) -> ServiceReply {
        let Some(mem) = memory else {
            return ServiceReply::err(RESULT_JIT_ERROR);
        };
        if ctx.input.len() < 8
            || ctx.request.copy_handles.is_empty()
            || ctx.request.send_data.len() < 2
        {
            return ServiceReply::err(RESULT_JIT_ERROR);
        }
        let tmem_size = read_u64_le(ctx.input, 0).unwrap_or(0);
        let tmem_handle = i32::from_ne_bytes(ctx.request.copy_handles[0].to_ne_bytes());
        let nro = &ctx.request.send_data[1];

        let tmem_va = match mem.map_jit_transfer_memory(tmem_handle, tmem_size) {
            Ok(va) => va,
            Err(code) => {
                tracing::error!(
                    tmem_handle,
                    tmem_size,
                    code = format_args!("{code:#x}"),
                    "jit:u LoadPlugin: failed to map transfer memory"
                );
                return ServiceReply::err(code);
            }
        };
        self.config.transfer_memory = CodeRange {
            offset: tmem_va,
            size: tmem_size,
        };

        let Some(parsed) = parse_nro_elf(nro) else {
            tracing::error!(nro_len = nro.len(), "jit:u LoadPlugin: invalid MOD0 NRO");
            return ServiceReply::err(RESULT_JIT_ERROR);
        };

        let nro_total = if nro.len() >= 0x40 && read_u32_le(nro, 0x10) == Some(NRO0_MAGIC) {
            let file_sz = usize::try_from(read_u32_le(nro, 0x18).unwrap_or(0)).unwrap_or(0);
            let bss_sz = usize::try_from(read_u32_le(nro, 0x38).unwrap_or(0)).unwrap_or(0);
            nro.len().max(file_sz.saturating_add(bss_sz))
        } else {
            nro.len()
        };
        let image_len = nro_total.max(parsed.bss_end);
        let sandbox_size = (u64::try_from(image_len).unwrap_or(0)
            + (HELPER_NAMES.len() as u64) * 8
            + PLUGIN_STACK_SIZE
            + PLUGIN_SCRATCH_SIZE
            + 0x1000)
            .next_multiple_of(0x1000);

        let sandbox_va = match mem.alloc_jit_sandbox(sandbox_size) {
            Ok(va) => va,
            Err(code) => return ServiceReply::err(code),
        };

        let (mut runner, callbacks) = match JitPluginRunner::load(
            self.memory_base,
            sandbox_va,
            sandbox_size,
            nro,
            &parsed,
            image_len,
        ) {
            Ok(loaded) => loaded,
            Err(code) => return ServiceReply::err(code),
        };

        if callbacks.get_version == 0
            || callbacks.configure == 0
            || callbacks.generate_code == 0
            || callbacks.on_prepared == 0
        {
            tracing::error!("jit:u LoadPlugin: plugin missing required nnjitplugin* exports");
            return ServiceReply::err(RESULT_JIT_ERROR);
        }

        // 1. Optional ELF constructors.
        if callbacks.rtld_init != 0 && runner.call_function(callbacks.rtld_init, &[]).is_err() {
            return ServiceReply::err(RESULT_JIT_ERROR);
        }
        // 2. nnjitpluginGetVersion() -> must return 1.
        let Ok(version) = runner.call_function(callbacks.get_version, &[]) else {
            return ServiceReply::err(RESULT_JIT_ERROR);
        };
        if version != 1 {
            tracing::error!(version, "jit:u LoadPlugin: unsupported plugin version");
            return ServiceReply::err(RESULT_JIT_ERROR);
        }
        // 3. nnjitpluginResolveBasicSymbols(_resolve).
        if callbacks.resolve_basic_symbols != 0
            && runner
                .call_function(callbacks.resolve_basic_symbols, &[runner.resolve_va])
                .is_err()
        {
            return ServiceReply::err(RESULT_JIT_ERROR);
        }
        // 4. nnjitpluginSetupDiagnostics(0, &_resolve).
        if callbacks.setup_diagnostics != 0 {
            runner.reset_scratch();
            let Ok(resolve_ptr) = runner.alloc_scratch(&runner.resolve_va.to_le_bytes()) else {
                return ServiceReply::err(RESULT_JIT_ERROR);
            };
            if runner
                .call_function(callbacks.setup_diagnostics, &[0, resolve_ptr])
                .is_err()
            {
                return ServiceReply::err(RESULT_JIT_ERROR);
            }
        }
        // 5. nnjitpluginConfigure(NULL).
        if runner.call_function(callbacks.configure, &[0]).is_err() {
            return ServiceReply::err(RESULT_JIT_ERROR);
        }
        // 6. nnjitpluginOnPrepared(&config).
        runner.reset_scratch();
        let Ok(cfg_ptr) = runner.alloc_scratch(&self.config.to_le_bytes()) else {
            return ServiceReply::err(RESULT_JIT_ERROR);
        };
        if runner
            .call_function(callbacks.on_prepared, &[cfg_ptr])
            .is_err()
        {
            return ServiceReply::err(RESULT_JIT_ERROR);
        }

        tracing::info!(
            sandbox_va = format_args!("{sandbox_va:#x}"),
            nro_len = nro.len(),
            tmem_va = format_args!("{tmem_va:#x}"),
            "jit:u LoadPlugin initialized plugin NRO successfully"
        );
        self.callbacks = callbacks;
        self.runner = Some(runner);
        ServiceReply::ok(Vec::new())
    }

    fn cmd_control(&mut self, ctx: &ServiceContext) -> ServiceReply {
        let Some(runner) = self.runner.as_mut() else {
            return ServiceReply::err(RESULT_JIT_ERROR);
        };
        if ctx.input.len() < 8 || self.callbacks.control == 0 {
            return ServiceReply::err(RESULT_JIT_ERROR);
        }
        let command = read_u64_le(ctx.input, 0).unwrap_or(0);
        let in_buf_desc = ctx.request.in_buffer(0);
        let out_buf_desc = ctx.request.out_buffer(0);

        runner.reset_scratch();
        let (Ok(ret_ptr), Ok(cfg_ptr)) = (
            runner.alloc_scratch(&0i32.to_le_bytes()),
            runner.alloc_scratch(&self.config.to_le_bytes()),
        ) else {
            return ServiceReply::err(RESULT_JIT_ERROR);
        };
        let (in_ptr, in_len) = match in_buf_desc {
            Some((va, sz)) if va != 0 && sz > 0 => (va, sz),
            _ => {
                let in_data = ctx.request.send_data.first().map_or(&[][..], Vec::as_slice);
                let Ok(ptr) = runner.alloc_scratch(in_data) else {
                    return ServiceReply::err(RESULT_JIT_ERROR);
                };
                (ptr, in_data.len() as u64)
            }
        };
        let (out_ptr, out_len, direct_out) = match out_buf_desc {
            Some((va, sz)) if va != 0 && sz > 0x10_0000 => (va, sz, true),
            Some((_, sz)) if sz > 0 => {
                let len = usize::try_from(sz).unwrap_or(0);
                let Ok(ptr) = runner.alloc_scratch_zeroed(len) else {
                    return ServiceReply::err(RESULT_JIT_ERROR);
                };
                (ptr, sz, false)
            }
            _ => {
                let Ok(ptr) = runner.alloc_scratch_zeroed(0) else {
                    return ServiceReply::err(RESULT_JIT_ERROR);
                };
                (ptr, 0, false)
            }
        };

        let Ok(wrapper_ret) = runner.call_function(
            self.callbacks.control,
            &[ret_ptr, cfg_ptr, command, in_ptr, in_len, out_ptr, out_len],
        ) else {
            return ServiceReply::err(RESULT_JIT_ERROR);
        };

        let out_return_value = runner.read_i32(ret_ptr);
        let recv_data = if !direct_out && out_len > 0 {
            let mut buf = vec![0u8; usize::try_from(out_len).unwrap_or(0)];
            runner.read_bytes(out_ptr, &mut buf);
            buf
        } else {
            Vec::new()
        };

        if wrapper_ret != 0 || out_return_value != 0 {
            tracing::warn!(
                wrapper_ret,
                out_return_value,
                command,
                "jit:u Control callback failed"
            );
            return ServiceReply::err(RESULT_JIT_ERROR);
        }

        ServiceReply {
            result: 0,
            output: out_return_value.to_le_bytes().to_vec(),
            recv_data,
            ..ServiceReply::default()
        }
    }

    fn cmd_generate_code(
        &mut self,
        ctx: &ServiceContext,
        memory: Option<&dyn RequestMemory>,
    ) -> ServiceReply {
        let Some(runner) = self.runner.as_mut() else {
            return ServiceReply::err(RESULT_JIT_ERROR);
        };
        if ctx.input.len() < 80 || self.callbacks.generate_code == 0 {
            return ServiceReply::err(RESULT_JIT_ERROR);
        }
        let data_size = u64::from(read_u32_le(ctx.input, 0).unwrap_or(0));
        let command = read_u64_le(ctx.input, 8).unwrap_or(0);
        let range0 = CodeRange::from_le_bytes(&ctx.input[16..32]).unwrap_or_default();
        let range1 = CodeRange::from_le_bytes(&ctx.input[32..48]).unwrap_or_default();
        let data_32 = &ctx.input[48..80];

        let in_buf_desc = ctx.request.in_buffer(0);
        let out_buf_desc = ctx.request.out_buffer(0);

        let mut c0_in_bytes = Vec::with_capacity(16);
        range0.write_le_bytes(&mut c0_in_bytes);
        let mut c1_in_bytes = Vec::with_capacity(16);
        range1.write_le_bytes(&mut c1_in_bytes);
        let mut c0_out_bytes = Vec::with_capacity(16);
        CodeRange {
            offset: range0.offset,
            size: 0,
        }
        .write_le_bytes(&mut c0_out_bytes);
        let mut c1_out_bytes = Vec::with_capacity(16);
        CodeRange {
            offset: range1.offset,
            size: 0,
        }
        .write_le_bytes(&mut c1_out_bytes);

        runner.reset_scratch();
        let (
            Ok(ret_ptr),
            Ok(c0_in_ptr),
            Ok(c1_in_ptr),
            Ok(c0_out_ptr),
            Ok(c1_out_ptr),
            Ok(data_ptr),
            Ok(cfg_ptr),
        ) = (
            runner.alloc_scratch(&0i32.to_le_bytes()),
            runner.alloc_scratch(&c0_in_bytes),
            runner.alloc_scratch(&c1_in_bytes),
            runner.alloc_scratch(&c0_out_bytes),
            runner.alloc_scratch(&c1_out_bytes),
            runner.alloc_scratch(data_32),
            runner.alloc_scratch(&self.config.to_le_bytes()),
        )
        else {
            return ServiceReply::err(RESULT_JIT_ERROR);
        };
        let (in_ptr, in_len) = match in_buf_desc {
            Some((va, sz)) if va != 0 && sz > 0 => (va, sz),
            _ => {
                let in_buf = ctx.request.send_data.first().map_or(&[][..], Vec::as_slice);
                let Ok(ptr) = runner.alloc_scratch(in_buf) else {
                    return ServiceReply::err(RESULT_JIT_ERROR);
                };
                (ptr, in_buf.len() as u64)
            }
        };
        let (out_ptr, out_len, direct_out) = match out_buf_desc {
            Some((va, sz)) if va != 0 && sz > 0x10_0000 => (va, sz, true),
            Some((_, sz)) if sz > 0 => {
                let len = usize::try_from(sz).unwrap_or(0);
                let Ok(ptr) = runner.alloc_scratch_zeroed(len) else {
                    return ServiceReply::err(RESULT_JIT_ERROR);
                };
                (ptr, sz, false)
            }
            _ => {
                let Ok(ptr) = runner.alloc_scratch_zeroed(0) else {
                    return ServiceReply::err(RESULT_JIT_ERROR);
                };
                (ptr, 0, false)
            }
        };

        if runner
            .call_function(
                self.callbacks.generate_code,
                &[
                    ret_ptr, c0_out_ptr, c1_out_ptr, cfg_ptr, command, in_ptr, in_len, c0_in_ptr,
                    c1_in_ptr, data_ptr, data_size, out_ptr, out_len,
                ],
            )
            .is_err()
        {
            return ServiceReply::err(RESULT_JIT_ERROR);
        }

        let out_return_value = runner.read_i32(ret_ptr);
        let out_range0 = runner.read_code_range(c0_out_ptr);
        let out_range1 = runner.read_code_range(c1_out_ptr);
        let recv_data = if !direct_out && out_len > 0 {
            let mut buf = vec![0u8; usize::try_from(out_len).unwrap_or(0)];
            runner.read_bytes(out_ptr, &mut buf);
            buf
        } else {
            Vec::new()
        };

        // Invalidate any stale host JIT blocks covering the newly emitted RX code.
        if let Some(mem) = memory {
            let rx_start = self.config.user_rx_memory.offset;
            let rx_end = rx_start.saturating_add(self.config.user_rx_memory.size);
            if out_range0.size > 0 {
                let start = if out_range0.offset >= rx_start && out_range0.offset < rx_end {
                    out_range0.offset
                } else {
                    rx_start.saturating_add(out_range0.offset)
                };
                mem.invalidate_jit_range(start, start.saturating_add(out_range0.size));
            } else if range0.size > 0 {
                let start = if range0.offset >= rx_start && range0.offset < rx_end {
                    range0.offset
                } else {
                    rx_start.saturating_add(range0.offset)
                };
                mem.invalidate_jit_range(start, start.saturating_add(range0.size));
            }
        }

        if out_return_value != 0 {
            tracing::warn!(
                out_return_value,
                command,
                "jit:u GenerateCode callback returned error"
            );
            return ServiceReply::err(RESULT_JIT_ERROR);
        }

        let mut output = Vec::with_capacity(40);
        output.extend_from_slice(&out_return_value.to_le_bytes());
        output.extend_from_slice(&0u32.to_le_bytes()); // natural alignment pad before u64 CodeRange
        out_range0.write_le_bytes(&mut output);
        out_range1.write_le_bytes(&mut output);

        ServiceReply {
            result: 0,
            output,
            recv_data,
            ..ServiceReply::default()
        }
    }

    fn cmd_get_code_address(&self) -> ServiceReply {
        let mut output = Vec::with_capacity(16);
        output.extend_from_slice(&self.config.user_rx_memory.offset.to_le_bytes());
        output.extend_from_slice(&self.config.user_ro_memory.offset.to_le_bytes());
        ServiceReply::ok(output)
    }
}

impl IpcService for JitEnvironment {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        self.dispatch_with_memory(ctx, &[], None)
    }

    fn dispatch_with_memory(
        &mut self,
        ctx: &ServiceContext,
        _in_objects: &[&dyn IpcService],
        memory: Option<&dyn RequestMemory>,
    ) -> ServiceReply {
        match ctx.command_id {
            env_cmd::GENERATE_CODE => self.cmd_generate_code(ctx, memory),
            env_cmd::CONTROL => self.cmd_control(ctx),
            env_cmd::LOAD_PLUGIN => self.cmd_load_plugin(ctx, memory),
            env_cmd::GET_CODE_ADDRESS => self.cmd_get_code_address(),
            cmd => {
                tracing::warn!(cmd, "IJitEnvironment: unhandled command");
                ServiceReply::err(RESULT_JIT_ERROR)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a minimal synthetic NRO with `MOD0`, `DT_SYMTAB`, `DT_STRTAB`,
    /// `DT_RELA` (`R_AARCH64_RELATIVE`), and one exported `AArch64` function
    /// `nnjitpluginGetVersion` (`mov w0, #1; ret`).
    fn build_synthetic_plugin_nro() -> Vec<u8> {
        let mut buf = vec![0u8; 0x300];
        // Offset 4: MOD0 offset = 0x80.
        buf[4..8].copy_from_slice(&0x80u32.to_le_bytes());
        // NRO0 header at 0x10.
        buf[0x10..0x14].copy_from_slice(&NRO0_MAGIC.to_le_bytes());
        buf[0x18..0x1C].copy_from_slice(&0x300u32.to_le_bytes());
        buf[0x38..0x3C].copy_from_slice(&0x40u32.to_le_bytes()); // bss_size

        // Code at 0x40: `mov w0, #1` (0x52800020); `ret` (0xd65f03c0).
        buf[0x40..0x44].copy_from_slice(&0x5280_0020u32.to_le_bytes());
        buf[0x44..0x48].copy_from_slice(&0xD65F_03C0u32.to_le_bytes());

        // Code at 0x50: calls `_resolve("memcpy")` (x0 = &name, blr x1) then returns target.
        // Function at 0x50: `stp x29, x30, [sp, #-16]!`; `mov x2, x0`; `adr x0, +0x10`;
        // `blr x2`; `ldp x29, x30, [sp], #16`; `ret`.
        let resolve_caller: [u32; 6] = [
            0xA9BF_7BFD, // stp x29, x30, [sp, #-16]!
            0xAA00_03E2, // mov x2, x0
            0x1000_00C0, // adr x0, +0x18 (0x58 + 0x18 = 0x70 -> "memcpy\0")
            0xD63F_0040, // blr x2
            0xA8C1_7BFD, // ldp x29, x30, [sp], #16
            0xD65F_03C0, // ret
        ];
        for (i, w) in resolve_caller.iter().enumerate() {
            buf[0x50 + i * 4..0x54 + i * 4].copy_from_slice(&w.to_le_bytes());
        }
        buf[0x70..0x77].copy_from_slice(b"memcpy\0");

        // MOD0 at 0x80: magic, dynamic_rel (+0x20 -> 0xA0), bss_start, bss_end (+0x2C0 -> 0x340).
        buf[0x80..0x84].copy_from_slice(&MOD0_MAGIC.to_le_bytes());
        buf[0x84..0x88].copy_from_slice(&0x20i32.to_le_bytes());
        buf[0x88..0x8C].copy_from_slice(&0x280i32.to_le_bytes());
        buf[0x8C..0x90].copy_from_slice(&0x2C0i32.to_le_bytes());

        // Dynamic table at 0xA0.
        let dyn_entries: [(u64, u64); 6] = [
            (DT_SYMTAB, 0x120),
            (DT_STRTAB, 0x180),
            (DT_SYMENT, 24),
            (DT_RELA, 0x200),
            (DT_RELASZ, 24),
            (DT_NULL, 0),
        ];
        for (i, (tag, val)) in dyn_entries.iter().enumerate() {
            let off = 0xA0 + i * 16;
            buf[off..off + 8].copy_from_slice(&tag.to_le_bytes());
            buf[off + 8..off + 16].copy_from_slice(&val.to_le_bytes());
        }

        // Strtab at 0x180: "\0nnjitpluginGetVersion\0nnjitpluginResolveBasicSymbols\0"
        let strtab_bytes = b"\0nnjitpluginGetVersion\0nnjitpluginResolveBasicSymbols\0";
        buf[0x180..0x180 + strtab_bytes.len()].copy_from_slice(strtab_bytes);

        // Symtab at 0x120 (3 entries * 24 = 72 bytes, ends at 0x168 <= 0x180):
        // Entry 0: null sym.
        // Entry 1: nnjitpluginGetVersion (st_name = 1, st_value = 0x40).
        buf[0x138..0x13C].copy_from_slice(&1u32.to_le_bytes());
        buf[0x140..0x148].copy_from_slice(&0x40u64.to_le_bytes());
        // Entry 2: nnjitpluginResolveBasicSymbols (st_name = 23, st_value = 0x50).
        buf[0x150..0x154].copy_from_slice(&23u32.to_le_bytes());
        buf[0x158..0x160].copy_from_slice(&0x50u64.to_le_bytes());

        // Rela at 0x200: R_AARCH64_RELATIVE at offset 0x240, addend 0x40.
        buf[0x200..0x208].copy_from_slice(&0x240u64.to_le_bytes());
        buf[0x208..0x210].copy_from_slice(&u64::from(R_AARCH64_RELATIVE).to_le_bytes());
        buf[0x210..0x218].copy_from_slice(&0x40i64.to_le_bytes());

        buf
    }

    #[test]
    fn nro_elf_parser_and_plugin_runner_execute_callbacks_and_resolve_helpers() {
        let nro = build_synthetic_plugin_nro();
        let parsed = parse_nro_elf(&nro).expect("parse synthetic NRO");
        assert_eq!(parsed.symbols.get("nnjitpluginGetVersion"), Some(&0x40));
        assert_eq!(
            parsed.symbols.get("nnjitpluginResolveBasicSymbols"),
            Some(&0x50)
        );

        let sandbox_size =
            usize::try_from(PLUGIN_STACK_SIZE + PLUGIN_SCRATCH_SIZE + 0x2000).unwrap();
        let mut backing = vec![0u8; sandbox_size + 0x1000];
        let base_ptr = backing.as_mut_ptr() as u64;
        let sandbox_va = 0x1000u64;
        let memory_base = base_ptr.wrapping_sub(sandbox_va);

        let (mut runner, callbacks) = JitPluginRunner::load(
            memory_base,
            sandbox_va,
            sandbox_size as u64,
            &nro,
            &parsed,
            0x340,
        )
        .expect("load synthetic plugin");

        // Verify R_AARCH64_RELATIVE wrote sandbox_va + 0x40 at offset 0x240.
        let mut reloc_bytes = [0u8; 8];
        runner.read_bytes(sandbox_va + 0x240, &mut reloc_bytes);
        assert_eq!(u64::from_le_bytes(reloc_bytes), sandbox_va + 0x40);

        // Execute `nnjitpluginGetVersion` -> returns 1.
        let version = runner
            .call_function(callbacks.get_version, &[])
            .expect("call GetVersion");
        assert_eq!(version, 1);

        // Execute `nnjitpluginResolveBasicSymbols(_resolve)` -> resolves "memcpy".
        let resolved_memcpy = runner
            .call_function(callbacks.resolve_basic_symbols, &[runner.resolve_va])
            .expect("call ResolveBasicSymbols");
        assert_eq!(resolved_memcpy, runner.memcpy_va);
    }
}
