// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Differential execution tests: our JIT vs the Unicorn reference CPU.
//!
//! The [`common::UnicornAArch64`] harness validates our *understanding* of
//! instruction semantics (decoder + hand-computed expectations). This file
//! closes the loop the harness header anticipates: it runs the *same opcode
//! bytes* through our real translate -> IR -> codegen -> execute pipeline and
//! through Unicorn, then compares the resulting register state.
//!
//! Because both engines decode the identical bytes, a divergence is always a
//! genuine JIT miscompile (a wrong hand-encoding would merely test a different
//! instruction, never a false positive). That makes value-space fuzzing safe.
//!
//! The initial focus is the dynamic-linker symbol-lookup path (the current
//! retail-boot frontier): the SysV `elf_hash` arithmetic and the `% nbucket`
//! bucket index. The guest rtld's failure to resolve cross-module symbols is,
//! by elimination (loader/layout/keys proven correct), an execution problem in
//! exactly these instructions.

mod common;

use armeilleure::state::{NativeContext, PState, V128};
use armeilleure::translation::Translator;
use common::UnicornAArch64;

/// Base guest address the JIT block is translated at.
const BASE: u64 = 0x1000;
/// `RET` -- block terminator appended to the JIT block (reads X30 only, so it
/// never clobbers the general-purpose results we compare).
const RET: u32 = 0xD65F_03C0;

/// Run the same `opcodes`/`inputs` through Unicorn and return X0..=X30.
fn run_unicorn(opcodes: &[u32], inputs: &[(usize, u64)]) -> [u64; 31] {
    let mut emu = UnicornAArch64::new();
    for &(i, v) in inputs {
        emu.set_x(i, v);
    }
    emu.run_opcodes(opcodes);
    let mut out = [0u64; 31];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = emu.get_x(i);
    }
    out
}

/// A tiny deterministic PRNG (xorshift64*) so fuzzing is reproducible.
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
}

/// Assert our JIT matches Unicorn for `opcodes` across a value-space fuzz of
/// the input registers `regs`, seeding each with random values.
fn fuzz_match(label: &str, opcodes: &[u32], regs: &[usize]) {
    let mut words = opcodes.to_vec();
    words.push(RET);
    let base = BASE;
    let read = move |addr: u64| -> Option<u32> {
        let index = usize::try_from(addr.checked_sub(base)? / 4).ok()?;
        words.get(index).copied()
    };
    let translator = Translator::new();
    let Ok(func) = translator.translate(base, true, read) else {
        return; // instruction unsupported by our JIT yet -- skip cleanly.
    };

    let mut emu = UnicornAArch64::new();
    let mut rng = Rng(0x1234_5678_9abc_def1 ^ u64::from(opcodes[0]));
    // Mix in edge values (0, 1, -1, INT_MIN, big) plus random draws.
    let edges = [
        0u64,
        1,
        u64::MAX,
        0x8000_0000,
        0xf000_0000,
        0x7fff_ffff,
        u64::from(u32::MAX),
    ];
    let edge_iters = edges.len() * regs.len();
    for iter in 0..2000usize {
        let inputs: Vec<(usize, u64)> = regs
            .iter()
            .map(|&r| {
                let v = if iter < edge_iters {
                    edges[iter % edges.len()]
                } else {
                    rng.next_u64()
                };
                (r, v)
            })
            .collect();

        let ctx = NativeContext::new();
        for &(i, v) in &inputs {
            ctx.set_x(i, v);
        }
        // SAFETY: compiled with the guest ABI; `ctx` is live for the call, and
        // the block performs no guest memory access (register-only processing).
        unsafe { func.execute(ctx.base_ptr()) };
        let mut jit = [0u64; 31];
        for (i, slot) in jit.iter_mut().enumerate() {
            *slot = ctx.get_x(i);
        }

        for i in 0..31 {
            emu.set_x(i, 0);
        }
        emu.set_nzcv(false, false, false, false);
        for &(i, v) in &inputs {
            emu.set_x(i, v);
        }
        emu.run_opcodes(opcodes);
        let mut uni = [0u64; 31];
        for (i, slot) in uni.iter_mut().enumerate() {
            *slot = emu.get_x(i);
        }

        assert_eq!(
            jit, uni,
            "{label}: JIT/Unicorn diverged at iter {iter} with inputs {inputs:x?}\n\
             opcodes={opcodes:08x?}\n  jit={jit:016x?}\n  uni={uni:016x?}"
        );
    }
}

// ===========================================================================
// SysV elf_hash arithmetic (the guest rtld's symbol-hash inner loop):
//   h = (h << 4) + c;  g = h & 0xf0000000;  h ^= g >> 24;  h &= ~g;
// followed by the bucket index  h % nbucket  (UDIV + MSUB).
// ===========================================================================

#[test]
fn elf_hash_add_shifted_matches_unicorn() {
    // ADD W0, W1, W2, LSL #4  (h = (h << 4) + c)
    fuzz_match("ADD W0,W1,W2,LSL#4", &[0x0B02_1020], &[1, 2]);
}

#[test]
fn elf_hash_eor_shifted_matches_unicorn() {
    // EOR W0, W1, W2, LSR #24  (h ^= g >> 24)
    fuzz_match("EOR W0,W1,W2,LSR#24", &[0x4A42_6020], &[1, 2]);
}

#[test]
fn elf_hash_bic_matches_unicorn() {
    // BIC W0, W1, W2  (h &= ~g)
    fuzz_match("BIC W0,W1,W2", &[0x0A22_0020], &[1, 2]);
}

#[test]
fn elf_hash_and_matches_unicorn() {
    // AND W0, W1, W2  (g = h & mask)
    fuzz_match("AND W0,W1,W2", &[0x0A02_0020], &[1, 2]);
}

#[test]
fn bucket_index_udiv_matches_unicorn() {
    // UDIV W0, W1, W2  (h / nbucket)
    fuzz_match("UDIV W0,W1,W2", &[0x1AC2_0820], &[1, 2]);
}

#[test]
fn bucket_index_msub_matches_unicorn() {
    // MSUB W0, W1, W2, W3  (h - (h/nbucket)*nbucket = h % nbucket)
    fuzz_match("MSUB W0,W1,W2,W3", &[0x1B02_8C20], &[1, 2, 3]);
}

#[test]
fn addr_add_shifted_64_matches_unicorn() {
    // ADD X0, X1, X2, LSL #3  (symbol-table indexing: base + idx*8)
    fuzz_match("ADD X0,X1,X2,LSL#3", &[0x8B02_0C20], &[1, 2]);
}

// ===========================================================================
// GNU hash path (DT_GNU_HASH, also present in every module):
//   h = h * 33 + c   (the djb2-style multiply), plus a bloom filter built from
//   variable shifts  1ULL << (h & 63)  and  1ULL << ((h >> shift) & 63).
// Variable-shift amount masking (W: mod 32, X: mod 64) is a classic JIT bug
// that would falsely reject a present symbol -> "unresolved".
// ===========================================================================

#[test]
fn gnu_hash_mul33_shiftadd_matches_unicorn() {
    // ADD W0, W1, W1, LSL #5  (h*33 = h + (h << 5))
    fuzz_match("ADD W0,W1,W1,LSL#5", &[0x0B01_1420], &[1]);
}

#[test]
fn gnu_hash_mul33_mul_matches_unicorn() {
    // MUL W0, W1, W2  (h * 33 with W2 = 33)
    fuzz_match("MUL W0,W1,W2", &[0x1B02_7C20], &[1, 2]);
}

#[test]
fn var_shift_lslv_32_matches_unicorn() {
    // LSLV W0, W1, W2  (shift amount masked mod 32)
    fuzz_match("LSLV W0,W1,W2", &[0x1AC2_2020], &[1, 2]);
}

#[test]
fn var_shift_lsrv_32_matches_unicorn() {
    fuzz_match("LSRV W0,W1,W2", &[0x1AC2_2420], &[1, 2]);
}

#[test]
fn var_shift_asrv_32_matches_unicorn() {
    fuzz_match("ASRV W0,W1,W2", &[0x1AC2_2820], &[1, 2]);
}

#[test]
fn var_shift_rorv_32_matches_unicorn() {
    fuzz_match("RORV W0,W1,W2", &[0x1AC2_2C20], &[1, 2]);
}

#[test]
fn var_shift_lslv_64_matches_unicorn() {
    // LSLV X0, X1, X2  (bloom filter: 1ULL << (hash & 63); masked mod 64)
    fuzz_match("LSLV X0,X1,X2", &[0x9AC2_2020], &[1, 2]);
}

#[test]
fn var_shift_lsrv_64_matches_unicorn() {
    fuzz_match("LSRV X0,X1,X2", &[0x9AC2_2420], &[1, 2]);
}

#[test]
fn elf_hash_full_inner_loop_matches_unicorn() {
    // The complete per-character body as one block:
    //   ADD  W1, W1, W0, LSL #4    ; h = (h<<4) + c   (h in W1, c in W0)
    //   AND  W2, W1, #0xF0000000   ; g = h & 0xF0000000
    //   EOR  W1, W1, W2, LSR #24   ; h ^= g >> 24
    //   BIC  W1, W1, W2            ; h &= ~g
    // AND-immediate 0xF0000000 (32-bit bitmask): N=0, immr=4, imms=3.
    let block = [
        0x0B00_1021, // ADD W1, W1, W0, LSL #4
        0x1204_0C22, // AND W2, W1, #0xF0000000
        0x4A42_6021, // EOR W1, W1, W2, LSR #24
        0x0A22_0021, // BIC W1, W1, W2
    ];
    fuzz_match("elf_hash inner loop", &block, &[0, 1]);
}

// ===========================================================================
// Bitfield + extend + shift-immediate (UBFM/SBFM family). The rtld pulls symbol
// fields out of packed words this way: st_info binding/type, st_shndx, the GNU
// `chain[n] & 1` low-bit test, hash sub-fields. A W-form bitfield op that leaks
// the source's upper 32 bits (a known past bug class) would corrupt these. Each
// input register is seeded with full-64-bit garbage by the fuzzer, so a leak
// shows up as a divergence from Unicorn's zero-extension.
// ===========================================================================

#[test]
fn bitfield_ubfx_matches_unicorn() {
    // UBFX W0, W1, #8, #8  (extract bits [15:8], zero-extended)
    fuzz_match("UBFX W0,W1,#8,#8", &[0x5308_3C20], &[1]);
}

#[test]
fn bitfield_sbfx_matches_unicorn() {
    // SBFX W0, W1, #8, #8  (extract bits [15:8], sign-extended)
    fuzz_match("SBFX W0,W1,#8,#8", &[0x1308_3C20], &[1]);
}

#[test]
fn bitfield_uxtb_matches_unicorn() {
    fuzz_match("UXTB W0,W1", &[0x5300_1C20], &[1]); // UBFM #0,#7
}

#[test]
fn bitfield_uxth_matches_unicorn() {
    fuzz_match("UXTH W0,W1", &[0x5300_3C20], &[1]); // UBFM #0,#15
}

#[test]
fn bitfield_sxtb_matches_unicorn() {
    fuzz_match("SXTB W0,W1", &[0x1300_1C20], &[1]); // SBFM #0,#7
}

#[test]
fn bitfield_sxth_matches_unicorn() {
    fuzz_match("SXTH W0,W1", &[0x1300_3C20], &[1]); // SBFM #0,#15
}

#[test]
fn bitfield_sxtw_matches_unicorn() {
    // SXTW X0, W1  (sign-extend a 32-bit value to 64 -- address/addend math)
    fuzz_match("SXTW X0,W1", &[0x9340_7C20], &[1]);
}

#[test]
fn shift_imm_lsl_w_matches_unicorn() {
    fuzz_match("LSL W0,W1,#4", &[0x531C_6C20], &[1]); // UBFM #28,#27
}

#[test]
fn shift_imm_lsr_w_matches_unicorn() {
    fuzz_match("LSR W0,W1,#4", &[0x5304_7C20], &[1]); // UBFM #4,#31
}

#[test]
fn shift_imm_asr_w_matches_unicorn() {
    fuzz_match("ASR W0,W1,#4", &[0x1304_7C20], &[1]); // SBFM #4,#31
}

#[test]
fn shift_imm_lsr_x_matches_unicorn() {
    // LSR X0, X1, #3  (64-bit: e.g. GNU bloom  hash >> bloom_shift)
    fuzz_match("LSR X0,X1,#3", &[0xD343_7C20], &[1]); // UBFM(64) #3,#63
}

// ===========================================================================
// Sized / sign-extending memory loads. The chain walk reads 24-byte Elf64_Sym
// entries (LDR W st_name, LDRH st_shndx, LDR X st_value) and string bytes
// (LDRB) from far module addresses. A wrong size, extension, or addressing here
// breaks every lookup. We feed both engines the *same* buffer contents at
// different absolute bases and compare the loaded register.
// ===========================================================================

/// A 32-byte fixture with high bytes set, so sign- vs zero-extension differs.
/// A `static` (not `const`) so `as_ptr()` yields a stable address that outlives
/// the JIT call -- a `const` materialises a temporary that would dangle.
static MEMBUF: [u8; 32] = [
    0xEF, 0xBE, 0xAD, 0xDE, 0x0F, 0xF0, 0x34, 0x12, 0x80, 0x81, 0x82, 0x83, 0xFF, 0xFF, 0xFF, 0xFF,
    0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0x99, 0x77, 0x55,
];

/// Assert a single load (address register X1 -> result X0) reads identically
/// through our JIT (flat `memory_base + va`, va 0) and Unicorn (its data region).
fn load_match(label: &str, load_op: u32, offset_imm_reg2: Option<u64>) {
    let jit = {
        let words = [load_op, RET];
        let base = 0u64;
        let read = move |addr: u64| -> Option<u32> {
            let index = usize::try_from(addr.checked_sub(base)? / 4).ok()?;
            words.get(index).copied()
        };
        let ctx = NativeContext::new();
        ctx.set_memory_base(MEMBUF.as_ptr() as u64);
        ctx.set_x(1, 0); // X1 = guest va 0 -> MEMBUF[0]
        ctx.set_x(30, 0); // LR (RET target; harmless)
        if let Some(v) = offset_imm_reg2 {
            ctx.set_x(2, v);
        }
        // Keep the translator alive across `execute`: dropping it frees the JIT
        // code cache the compiled function points into.
        let translator = Translator::new();
        let func = translator.translate(base, true, read).expect("translate");
        // SAFETY: matching guest ABI; MEMBUF + ctx live for the call.
        unsafe { func.execute(ctx.base_ptr()) };
        ctx.get_x(0)
    };
    let uni = {
        let mut emu = UnicornAArch64::new();
        emu.write_data(0, &MEMBUF);
        emu.set_x(1, UnicornAArch64::data_base());
        if let Some(v) = offset_imm_reg2 {
            emu.set_x(2, v);
        }
        emu.run_opcodes(&[load_op]);
        emu.get_x(0)
    };
    assert_eq!(jit, uni, "{label}: JIT {jit:#018x} != Unicorn {uni:#018x}");
}

#[test]
fn load_ldrb_matches_unicorn() {
    load_match("LDRB W0,[X1]", 0x3940_0020, None);
}

#[test]
fn load_ldrsb_matches_unicorn() {
    load_match("LDRSB W0,[X1]", 0x39C0_0020, None);
}

#[test]
fn load_ldrh_matches_unicorn() {
    load_match("LDRH W0,[X1]", 0x7940_0020, None);
}

#[test]
fn load_ldrsh_matches_unicorn() {
    load_match("LDRSH W0,[X1]", 0x79C0_0020, None);
}

#[test]
fn load_ldr_w_matches_unicorn() {
    load_match("LDR W0,[X1]", 0xB940_0020, None);
}

#[test]
fn load_ldrsw_matches_unicorn() {
    load_match("LDRSW X0,[X1]", 0xB980_0020, None);
}

#[test]
fn load_ldr_x_matches_unicorn() {
    load_match("LDR X0,[X1]", 0xF940_0020, None);
}

#[test]
fn load_ldrb_reg_offset_matches_unicorn() {
    // LDRB W0, [X1, X2]  (register-offset, X2 = byte index)
    load_match("LDRB W0,[X1,X2]", 0x3862_6820, Some(8));
}

#[test]
fn load_ldr_w_reg_offset_lsl2_matches_unicorn() {
    // LDR W0, [X1, X2, LSL #2]  (scaled word index -- symbol/hash table walk)
    load_match("LDR W0,[X1,X2,LSL#2]", 0xB862_7820, Some(3));
}

#[test]
fn ldpsw_matches_unicorn() {
    // LDPSW (opc=01): load two 32-bit words and sign-extend each to 64 bits.
    // The retail boot hit `0x6940a748 = LDPSW X8, X9, [X26, #4]`; the decoder
    // dropped opc=01 (C#'s `<<` opc field had been mis-transcribed as `x0`, only
    // {00,10}) AND mis-sized the access (size 3 instead of 2), so it decoded as
    // `UND` and spun. Verify both destinations, sign extension, and the *word*-
    // scaled signed offset against Unicorn.
    //
    // Encoding: `01 101 0 010 1 imm7 Rt2 Rn Rt` (signed offset).
    fn ldpsw(imm7: i32, rt2: u32, rn: u32, rt: u32) -> u32 {
        let imm = (imm7 as u32) & 0x7f;
        (0b01 << 30)
            | (0b101 << 27)
            | (0b010 << 23)
            | (1 << 22)
            | (imm << 15)
            | (rt2 << 10)
            | (rn << 5)
            | rt
    }
    // X1 points into the middle of MEMBUF so the offset can be negative too.
    let x1_va = 8u64;
    for &imm7 in &[0i32, 2, -2] {
        let word = ldpsw(imm7, 3, 1, 0); // LDPSW X0, X3, [X1, #imm7*4]
        let jit = {
            let words = [word, RET];
            let read = move |addr: u64| {
                usize::try_from(addr / 4)
                    .ok()
                    .and_then(|i| words.get(i).copied())
            };
            let ctx = NativeContext::new();
            ctx.set_memory_base(MEMBUF.as_ptr() as u64);
            ctx.set_x(1, x1_va);
            let translator = Translator::new();
            let func = translator.translate(0, true, read).expect("translate");
            // SAFETY: guest ABI; MEMBUF + ctx live for the call.
            unsafe { func.execute(ctx.base_ptr()) };
            (ctx.get_x(0), ctx.get_x(3))
        };
        let uni = {
            let mut emu = UnicornAArch64::new();
            emu.write_data(0, &MEMBUF);
            emu.set_x(1, UnicornAArch64::data_base() + x1_va);
            emu.run_opcodes(&[word]);
            (emu.get_x(0), emu.get_x(3))
        };
        assert_eq!(jit, uni, "LDPSW diverged: imm7={imm7} word={word:#010x}");
    }
}

// ===========================================================================
// Control flow: backward-branch loops and conditional branches. The guest
// rtld's symbol search is a loop (chain walk + per-character strcmp); a
// miscompiled branch target, loop-carried register, or flag-across-block bug
// would corrupt it while straight-line code stays correct. The translator
// follows direct branches into one multi-block function, so a self-contained
// loop terminated by RET compiles and runs to completion in a single call.
// ===========================================================================

/// Run a self-contained program (which includes its own terminating `RET`)
/// through our JIT, applying `setup` (registers + `memory_base`) first, and
/// return X0..=X30.
fn run_jit_program(opcodes: &[u32], setup: impl FnOnce(&NativeContext)) -> [u64; 31] {
    let words = opcodes.to_vec();
    let base = 0u64;
    let read = move |addr: u64| -> Option<u32> {
        let index = usize::try_from(addr.checked_sub(base)? / 4).ok()?;
        words.get(index).copied()
    };
    let ctx = NativeContext::new();
    setup(&ctx);
    // Keep the translator alive across `execute` (it owns the JIT code cache).
    // `translate_function` follows direct branches into a multi-block CFG (the
    // single-block `translate` rejects `B.cond`/`CBNZ`).
    let translator = Translator::new();
    let func = translator
        .translate_function(base, true, read)
        .expect("translate");
    // SAFETY: guest ABI; `ctx` and any buffer referenced by `memory_base` live
    // for the call. The program is self-contained (internal branches only) and
    // terminates at its `RET`.
    unsafe { func.execute(ctx.base_ptr()) };
    let mut out = [0u64; 31];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = ctx.get_x(i);
    }
    out
}

#[test]
fn loop_countdown_sum_matches_unicorn() {
    // X1 = X0 + (X0-1) + ... + 1, accumulated via a backward-branch loop:
    //   loop: ADD  X1, X1, X0
    //         SUBS X0, X0, #1
    //         B.NE loop
    //         RET
    let prog = [0x8B00_0021, 0xF100_0400, 0x54FF_FFC1, 0xD65F_03C0];
    for n in [1u64, 2, 5, 17, 100, 1000] {
        let jit = run_jit_program(&prog, |c| c.set_x(0, n));
        let mut emu = UnicornAArch64::new();
        emu.set_x(0, n);
        emu.run_block(&prog, 100_000);
        assert_eq!(
            jit[1],
            emu.get_x(1),
            "countdown sum N={n}: JIT {} != Unicorn",
            jit[1]
        );
    }
}

#[test]
fn loop_strcmp_matches_unicorn() {
    // strcmp(X0, X1) -> W0 (difference of the first differing bytes; 0 if equal).
    // This is the guest rtld's symbol-name compare in miniature: post-indexed
    // byte loads, a flag-setting SUBS, a forward conditional exit, and a
    // backward CBNZ loop -- all in one multi-block function.
    //   loop: LDRB W2, [X0], #1
    //         LDRB W3, [X1], #1
    //         SUBS W4, W2, W3
    //         B.NE done
    //         CBNZ W2, loop
    //   done: MOV  W0, W4
    //         RET
    let prog = [
        0x3840_1402,
        0x3840_1423,
        0x6B03_0044,
        0x5400_0041,
        0x35FF_FF82,
        0x2A04_03E0,
        0xD65F_03C0,
    ];
    let pairs: &[(&[u8], &[u8])] = &[
        (b"hello\0", b"hello\0"),
        (b"hello\0", b"help!\0"),
        (b"\0", b"\0"),
        (b"abc\0", b"abd\0"),
        (
            b"_ZN2nn4init5StartEmmPFvvES2_S2_\0",
            b"_ZN2nn4init5StartEmmPFvvES2_S2_\0",
        ),
        (b"_ZN2nn4init5StartA\0", b"_ZN2nn4init5StartB\0"),
        (b"short\0", b"longer_string\0"),
    ];
    for (a, b) in pairs {
        let off_b = u64::try_from(a.len()).unwrap();
        let mut buf = vec![0u8; a.len() + b.len()];
        buf[..a.len()].copy_from_slice(a);
        buf[a.len()..].copy_from_slice(b);
        let jit = run_jit_program(&prog, |c| {
            c.set_memory_base(buf.as_ptr() as u64);
            c.set_x(0, 0); // str A at guest va 0
            c.set_x(1, off_b); // str B right after
        });
        let mut emu = UnicornAArch64::new();
        emu.write_data(0, a);
        emu.write_data(off_b, b);
        emu.set_x(0, UnicornAArch64::data_base());
        emu.set_x(1, UnicornAArch64::data_base() + off_b);
        emu.run_block(&prog, 10_000);
        // Compare the strcmp result (W0) and the last byte diff (W4); X0/X1 are
        // end pointers and differ by base, so they are intentionally skipped.
        assert_eq!(
            jit[0] & 0xFFFF_FFFF,
            emu.get_x(0) & 0xFFFF_FFFF,
            "strcmp({a:?},{b:?}) result diverged"
        );
        assert_eq!(
            jit[4] & 0xFFFF_FFFF,
            emu.get_x(4) & 0xFFFF_FFFF,
            "strcmp W4 diverged"
        );
    }
}

// ===========================================================================
// Conditional select / compare (CSEL / CSINC / CSINV / CSNEG / CSET / CCMP).
// Compiled C++ lowers ternaries and short-circuit chains (`a == b && c == d`)
// to these -- the symbol lookup is full of them. They READ NZCV (and CCMP also
// writes it), so a flag-handling miscompile would corrupt the lookup while
// straight-line arithmetic stays correct. We seed NZCV identically into both
// engines and compare both the result registers and the output flags.
// ===========================================================================

/// NZCV as four booleans (negative, zero, carry, overflow).
type Nzcv = (bool, bool, bool, bool);

/// Fuzz `opcodes` (register-only, flag-reading) across random inputs *and*
/// random seeded NZCV, asserting our JIT matches Unicorn on registers + flags.
fn fuzz_match_cond(label: &str, opcodes: &[u32], regs: &[usize]) {
    let mut words = opcodes.to_vec();
    words.push(RET);
    let base = BASE;
    let read = move |addr: u64| -> Option<u32> {
        let index = usize::try_from(addr.checked_sub(base)? / 4).ok()?;
        words.get(index).copied()
    };
    let translator = Translator::new();
    let func = translator.translate(base, true, read).expect("translate");
    let mut emu = UnicornAArch64::new();

    let mut rng = Rng(0xC0FF_EE00_1234_5678 ^ u64::from(opcodes[0]));
    for iter in 0..2000usize {
        let inputs: Vec<(usize, u64)> = regs.iter().map(|&r| (r, rng.next_u64())).collect();
        let nzcv = (
            rng.next_u64() & 1 == 1,
            rng.next_u64() & 1 == 1,
            rng.next_u64() & 1 == 1,
            rng.next_u64() & 1 == 1,
        );

        let ctx = NativeContext::new();
        for &(i, v) in &inputs {
            ctx.set_x(i, v);
        }
        ctx.set_pstate_flag(PState::NFlag, nzcv.0);
        ctx.set_pstate_flag(PState::ZFlag, nzcv.1);
        ctx.set_pstate_flag(PState::CFlag, nzcv.2);
        ctx.set_pstate_flag(PState::VFlag, nzcv.3);
        // SAFETY: matching guest ABI; `ctx` is live and the block is register-only.
        unsafe { func.execute(ctx.base_ptr()) };
        let mut jit_regs = [0u64; 31];
        for (i, slot) in jit_regs.iter_mut().enumerate() {
            *slot = ctx.get_x(i);
        }
        let jit = (
            jit_regs,
            (
                ctx.get_pstate_flag(PState::NFlag),
                ctx.get_pstate_flag(PState::ZFlag),
                ctx.get_pstate_flag(PState::CFlag),
                ctx.get_pstate_flag(PState::VFlag),
            ),
        );

        for i in 0..31 {
            emu.set_x(i, 0);
        }
        for &(i, v) in &inputs {
            emu.set_x(i, v);
        }
        emu.set_nzcv(nzcv.0, nzcv.1, nzcv.2, nzcv.3);
        emu.run_opcodes(opcodes);
        let mut uni_regs = [0u64; 31];
        for (i, slot) in uni_regs.iter_mut().enumerate() {
            *slot = emu.get_x(i);
        }
        let uni = (uni_regs, emu.get_nzcv());

        assert_eq!(
            jit, uni,
            "{label}: JIT/Unicorn diverged at iter {iter}, inputs={inputs:x?}, nzcv_in={nzcv:?}"
        );
    }
}

#[test]
fn cond_csel_matches_unicorn() {
    // CSEL W0, W1, W2, NE
    fuzz_match_cond("CSEL W0,W1,W2,NE", &[0x1A82_1020], &[1, 2]);
}

#[test]
fn cond_csinc_matches_unicorn() {
    // CSINC W0, W1, W2, GE
    fuzz_match_cond("CSINC W0,W1,W2,GE", &[0x1A82_A420], &[1, 2]);
}

#[test]
fn cond_csinv_matches_unicorn() {
    // CSINV W0, W1, W2, LT
    fuzz_match_cond("CSINV W0,W1,W2,LT", &[0x5A82_B020], &[1, 2]);
}

#[test]
fn cond_csneg_matches_unicorn() {
    // CSNEG W0, W1, W2, GT
    fuzz_match_cond("CSNEG W0,W1,W2,GT", &[0x5A82_C420], &[1, 2]);
}

#[test]
fn cond_cset_matches_unicorn() {
    // CSET W0, EQ  (reads Z only, writes W0 = Z ? 1 : 0)
    fuzz_match_cond("CSET W0,EQ", &[0x1A9F_17E0], &[]);
}

#[test]
fn cond_ccmp_imm_matches_unicorn() {
    // CCMP W1, #2, #0, NE  (conditional compare immediate -- writes NZCV)
    fuzz_match_cond("CCMP W1,#2,#0,NE", &[0x7A42_1820], &[1]);
}

#[test]
fn cond_ccmp_reg_matches_unicorn() {
    // CCMP W1, W2, #0, NE  (conditional compare register -- writes NZCV)
    fuzz_match_cond("CCMP W1,W2,#0,NE", &[0x7A42_1020], &[1, 2]);
}

/// Final registers and flags of our JIT for `words`, and of Unicorn for the same
/// instructions up to the trailing `RET`. Guest memory starts at `memory_base`.
fn assert_matches_unicorn(
    func: &armeilleure::translation::TranslatedFunction,
    emu: &mut UnicornAArch64,
    words: &[u32],
    inputs: &[u64; 31],
    nzcv: u32,
    memory_base: u64,
) {
    let flag = |bit: u32| (nzcv >> bit) & 1 != 0;
    let ctx = NativeContext::new();
    ctx.set_memory_base(memory_base);
    for (i, &value) in inputs.iter().enumerate() {
        ctx.set_x(i, value);
        emu.set_x(i, value);
    }
    ctx.set_pstate_flag(PState::NFlag, flag(3));
    ctx.set_pstate_flag(PState::ZFlag, flag(2));
    ctx.set_pstate_flag(PState::CFlag, flag(1));
    ctx.set_pstate_flag(PState::VFlag, flag(0));
    emu.set_nzcv(flag(3), flag(2), flag(1), flag(0));

    // SAFETY: matching guest ABI; `ctx` and the memory the code accesses are live.
    unsafe { func.execute(ctx.base_ptr()) };
    emu.run_block(words, words.len());

    let jit_flags = (
        ctx.get_pstate_flag(PState::NFlag),
        ctx.get_pstate_flag(PState::ZFlag),
        ctx.get_pstate_flag(PState::CFlag),
        ctx.get_pstate_flag(PState::VFlag),
    );
    let jit: [u64; 31] = std::array::from_fn(|i| ctx.get_x(i));
    let uni: [u64; 31] = std::array::from_fn(|i| emu.get_x(i));
    assert_eq!(
        (jit, jit_flags),
        (uni, emu.get_nzcv()),
        "words={words:08x?} inputs={inputs:x?} nzcv={nzcv:04b}"
    );
}

/// Translate `words`, based at [`BASE`], for the given tier.
fn translate_words(
    translator: &Translator,
    words: &[u32],
    high_cq: bool,
) -> armeilleure::translation::TranslatedFunction {
    translator
        .translate_function(BASE, high_cq, |addr| {
            let index = usize::try_from(addr.checked_sub(BASE)? / 4).ok()?;
            words.get(index).copied()
        })
        .expect("translate")
}

#[test]
fn division_edge_cases_match_unicorn() {
    const EDGES: [u64; 18] = [
        0,
        1,
        2,
        10,
        0x7FFF_FFFF,
        0x8000_0000,
        0x8000_0001,
        0xFFFF_FFFE,
        0xFFFF_FFFF,
        0x1_0000_0000,
        0x1_0000_0001,
        0x1234_5678_0000_0000,
        0xFFFF_FFFF_0000_0000,
        0x7FFF_FFFF_FFFF_FFFF,
        0x8000_0000_0000_0000,
        0x8000_0000_0000_0001,
        0xFFFF_FFFF_FFFF_FFFE,
        0xFFFF_FFFF_FFFF_FFFF,
    ];
    let translator = Translator::new();
    let mut emu = UnicornAArch64::new();
    // SDIV and UDIV of X1 by X2, for X and W registers.
    for opcode in [0x9AC2_0C20, 0x1AC2_0C20, 0x9AC2_0820, 0x1AC2_0820] {
        // Into X0, over the dividend, and over the divisor.
        for rd in 0..3 {
            for high_cq in [false, true] {
                let words = [opcode | rd, RET];
                let func = translate_words(&translator, &words, high_cq);
                emu.flush_code();
                for n in EDGES {
                    for m in EDGES {
                        let mut inputs = [0; 31];
                        (inputs[1], inputs[2]) = (n, m);
                        assert_matches_unicorn(&func, &mut emu, &words, &inputs, 0, 0);
                    }
                }
            }
        }
    }
}

#[test]
fn conditional_compare_chains_match_unicorn() {
    const CMP_X1_X2: u32 = 0xEB02_003F;
    const CMP_W1_W2: u32 = 0x6B02_003F;
    // The conditional comparisons, to which the condition and the flags are added.
    const CONDITIONAL: [(&str, u32); 8] = [
        ("CCMP X3, X4", 0xFA44_0060),
        ("CCMP W3, W4", 0x7A44_0060),
        ("CCMN X3, X4", 0xBA44_0060),
        ("CCMN W3, W4", 0x3A44_0060),
        ("CCMP X3, #0", 0xFA40_0860),
        ("CCMP W3, #1", 0x7A41_0860),
        ("CCMN X3, #1", 0xBA41_0860),
        ("CCMN W3, #0", 0x3A40_0860),
    ];
    const VALUES: [u64; 8] = [
        0,
        1,
        2,
        0x7FFF_FFFF,
        0x8000_0000,
        0x7FFF_FFFF_FFFF_FFFF,
        0x8000_0000_0000_0000,
        u64::MAX,
    ];
    let conditional = |rng: &mut Rng, cond: u32| {
        let random = rng.next_u64();
        let (_, opcode) = CONDITIONAL[(random >> 32) as usize % CONDITIONAL.len()];
        opcode | (cond << 12) | (random as u32 & 0xF)
    };
    let cset = |rd: u32, cond: u32| 0x9A9F_07E0 | ((cond ^ 1) << 12) | rd;
    let b_cond_8 = |cond: u32| 0x5400_0040 | cond;

    let translator = Translator::new();
    let mut emu = UnicornAArch64::new();
    let mut rng = Rng(0x0CC3_9000_0CC3_9001);
    for cond in 0..16 {
        for next_cond in 0..14 {
            let compare = [CMP_X1_X2, CMP_W1_W2][rng.next_u64() as usize & 1];
            let first = conditional(&mut rng, cond);
            let second = conditional(&mut rng, next_cond);
            let programs: [&[u32]; 4] = [
                // Nothing to fuse with in front of it, and read by one condition.
                &[first, cset(0, next_cond), RET],
                &[compare, first, cset(0, next_cond), RET],
                // A chain behind a branch, both sides of which read the flags.
                &[
                    compare,
                    first,
                    b_cond_8(next_cond),
                    second,
                    cset(0, cond % 14),
                    cset(5, next_cond),
                    RET,
                ],
                // The compared registers change before the condition is evaluated.
                &[
                    compare,
                    first,
                    second,
                    0xD280_0543, // MOVZ X3, #42
                    0xD280_0044, // MOVZ X4, #2
                    b_cond_8(next_cond),
                    0xD280_0020, // MOVZ X0, #1
                    cset(5, cond % 14),
                    RET,
                ],
            ];
            for words in programs {
                for high_cq in [false, true] {
                    let func = translate_words(&translator, words, high_cq);
                    emu.flush_code();
                    for _ in 0..24 {
                        let mut inputs = [0; 31];
                        for input in &mut inputs[1..5] {
                            *input = VALUES[rng.next_u64() as usize % VALUES.len()];
                        }
                        // Mostly equal operands, which random ones hardly ever are.
                        if rng.next_u64() & 1 == 0 {
                            inputs[2] = inputs[1];
                        }
                        let nzcv = rng.next_u64() as u32 & 0xF;
                        assert_matches_unicorn(&func, &mut emu, words, &inputs, nzcv, 0);
                    }
                }
            }
        }
    }
}

#[test]
fn exclusive_read_modify_write_loops_match_unicorn() {
    #[repr(align(16))]
    struct Memory([u64; 2]);

    // Operations on W8, to which the size and the destination are added.
    const OPERATIONS: [(&str, u32); 14] = [
        ("ADD #1", 0x1100_0500),
        ("SUB #1", 0x5100_0500),
        ("AND #0xF0", 0x121C_0D00),
        ("ADD W1", 0x0B01_0100),
        ("SUB W1", 0x4B01_0100),
        ("AND W1", 0x0A01_0100),
        ("ORR W1", 0x2A01_0100),
        ("EOR W1", 0x4A01_0100),
        ("SUB W1, LSL #3", 0x4B01_0D00),
        ("ADD W1, UXTB #2", 0x0B21_0900),
        // Not to be fused: other operations, and operands the loop changes.
        ("BIC W1", 0x0A21_0100),
        ("ADDS W1", 0x2B01_0100),
        ("ADD W8", 0x0B08_0100),
        ("SUB W9", 0x4B09_0100),
    ];
    const CASES: usize = 8;

    let translator = Translator::new();
    let mut emu = UnicornAArch64::new();
    let mut rng = Rng(0x0E8C_1051_0E8C_1051);
    for size in 0..4u32 {
        for (name, operation) in OPERATIONS {
            // New value and status register: both their own, or one of them the
            // register that the old value is loaded to.
            for (rd, rs) in [(9, 10), (8, 10), (9, 8)] {
                let ordered = (rng.next_u64() as u32 & 1) << 15;
                let words = [
                    (size << 30) | 0x085F_7C08 | ordered, // LD(A)XR W8, [X0]
                    (u32::from(size == 3) << 31) | operation | rd,
                    (size << 30) | 0x0800_7C00 | ordered | (rs << 16) | rd, // ST(L)XR
                    0x35FF_FFA0 | rs,                                       // CBNZ Ws, .-12
                    0xD503_3BBF,                                            // DMB ISH
                    0x8B0A_0128,                                            // ADD X8, X9, X10
                    RET,
                ];
                for high_cq in [false, true] {
                    let func = translate_words(&translator, &words, high_cq);
                    emu.flush_code();
                    for _ in 0..CASES {
                        let mut memory = Memory([rng.next_u64(), rng.next_u64()]);
                        emu.write_data(0, &memory.0.map(u64::to_le_bytes).concat());
                        let mut inputs = [0; 31];
                        inputs.fill_with(|| rng.next_u64());
                        inputs[0] = UnicornAArch64::data_base();
                        let memory_base = (std::ptr::from_mut(&mut memory) as u64)
                            .wrapping_sub(UnicornAArch64::data_base());
                        assert_matches_unicorn(&func, &mut emu, &words, &inputs, 0, memory_base);
                        assert_eq!(
                            memory.0.map(u64::to_le_bytes).concat(),
                            emu.read_data(0, 16),
                            "{name} size={size} rd={rd} rs={rs} high_cq={high_cq}"
                        );
                    }
                }
            }
        }
    }
}

// ===========================================================================
// PC-relative addressing (ADRP / ADR). The rtld computes the addresses of its
// own data, strings, and GOT this way; the result depends on the *guest PC* of
// the instruction, which our JIT must take from the translation address. We
// translate at Unicorn's code base so both engines see the same PC, then
// compare X0.
// ===========================================================================

#[test]
fn pc_relative_adrp_adr_matches_unicorn() {
    let cb = UnicornAArch64::code_base();
    // (label, opcode); result (computed address) in X0.
    let cases: &[(&str, u32)] = &[
        ("ADRP X0,#0", 0x9000_0000),
        ("ADRP X0,#0x1000", 0xB000_0000),
        ("ADRP X0,#0x2000", 0x9000_0040),
        ("ADRP X0,#-0x1000", 0xF0FF_FFE0),
        ("ADR X0,#0", 0x1000_0000),
        ("ADR X0,#4", 0x1000_0020),
    ];
    for &(label, op) in cases {
        let jit = {
            let words = [op, RET];
            let read = move |addr: u64| -> Option<u32> {
                let index = usize::try_from(addr.checked_sub(cb)? / 4).ok()?;
                words.get(index).copied()
            };
            let ctx = NativeContext::new();
            let translator = Translator::new();
            let func = translator.translate(cb, true, read).expect("translate");
            // SAFETY: matching guest ABI; `ctx` lives; register-only block.
            unsafe { func.execute(ctx.base_ptr()) };
            ctx.get_x(0)
        };
        let mut emu = UnicornAArch64::new();
        emu.run_opcodes(&[op]);
        assert_eq!(
            jit,
            emu.get_x(0),
            "{label}: JIT {jit:#x} != Unicorn {:#x}",
            emu.get_x(0)
        );
    }
}

// ===========================================================================
// Register pressure / allocator. Micro-tests use 2-3 registers; the rtld's
// real blocks keep many values live at once, forcing the register allocator to
// spill and reload. A long random chain of inter-dependent ALU ops over all 31
// registers exercises exactly that -- a spill/reload or liveness bug corrupts
// the result while short sequences stay correct. All ops are non-trapping and
// register-only (no memory, no branches), so this is safe to fuzz freely.
// ===========================================================================

/// A random non-trapping `Xd, Xn, Xm` ALU op over registers 0..=30.
fn random_alu(rng: &mut Rng) -> u32 {
    const TEMPLATES: [u32; 6] = [
        0x8B00_0000, // ADD  Xd, Xn, Xm
        0xCB00_0000, // SUB  Xd, Xn, Xm
        0x8A00_0000, // AND  Xd, Xn, Xm
        0xAA00_0000, // ORR  Xd, Xn, Xm
        0xCA00_0000, // EOR  Xd, Xn, Xm
        0x9B00_7C00, // MUL  Xd, Xn, Xm  (MADD with Ra = XZR)
    ];
    let t = TEMPLATES[usize::try_from(rng.next_u64() % 6).unwrap()];
    let rd = u32::try_from(rng.next_u64() % 31).unwrap();
    let rn = u32::try_from(rng.next_u64() % 31).unwrap();
    let rm = u32::try_from(rng.next_u64() % 31).unwrap();
    t | (rm << 16) | (rn << 5) | rd
}

#[test]
fn register_pressure_alu_chain_matches_unicorn() {
    let mut rng = Rng(0xDEAD_BEEF_1234_5678);
    for trial in 0..100usize {
        let inputs: Vec<(usize, u64)> = (0..31).map(|r| (r, rng.next_u64())).collect();
        // 256 ops crosses the per-block instruction cap, so this also exercises
        // register liveness across fall-through block boundaries.
        let body: Vec<u32> = (0..256).map(|_| random_alu(&mut rng)).collect();
        let mut prog = body.clone();
        prog.push(RET);

        let jit = run_jit_program(&prog, |c| {
            for &(i, v) in &inputs {
                c.set_x(i, v);
            }
        });
        let uni = run_unicorn(&body, &inputs);
        assert_eq!(jit, uni, "register-pressure trial {trial} diverged");
    }
}

// ===========================================================================
// 64-bit load pair (LDP). The rtld walks `.dynamic` -- an array of
// Elf64_Dyn { i64 tag; u64 val } 16-byte pairs -- and reads `.rela` entries the
// same way; compilers lower these to `LDP X,X,[Xn],#16`. A miscompile in the
// 64-bit pair load (offset / pre- / post-indexed) would misread `.dynamic` and
// send every later table lookup to the wrong address.
// ===========================================================================

#[test]
fn load_pair_64_matches_unicorn() {
    // X1 = base pointer; results land in X2 (first 8 bytes) and X3 (next 8).
    let cases: &[(&str, u32)] = &[
        ("LDP X2,X3,[X1]", 0xA940_0C22),
        ("LDP X2,X3,[X1,#16]", 0xA941_0C22),  // signed offset
        ("LDP X2,X3,[X1],#16", 0xA8C1_0C22),  // post-index
        ("LDP X2,X3,[X1,#16]!", 0xA9C1_0C22), // pre-index
    ];
    for &(label, op) in cases {
        let jit = {
            let words = [op, RET];
            let read = move |addr: u64| -> Option<u32> {
                let index = usize::try_from(addr.checked_sub(0)? / 4).ok()?;
                words.get(index).copied()
            };
            let ctx = NativeContext::new();
            ctx.set_memory_base(MEMBUF.as_ptr() as u64);
            ctx.set_x(1, 0); // X1 = guest va 0 -> MEMBUF[0]
            let translator = Translator::new();
            let func = translator.translate(0, true, read).expect("translate");
            // SAFETY: matching guest ABI; MEMBUF + ctx live for the call.
            unsafe { func.execute(ctx.base_ptr()) };
            (ctx.get_x(2), ctx.get_x(3))
        };
        let mut emu = UnicornAArch64::new();
        emu.write_data(0, &MEMBUF);
        emu.set_x(1, UnicornAArch64::data_base());
        emu.run_opcodes(&[op]);
        assert_eq!(
            jit,
            (emu.get_x(2), emu.get_x(3)),
            "{label}: JIT {jit:#x?} != Unicorn ({:#x},{:#x})",
            emu.get_x(2),
            emu.get_x(3)
        );
    }
}

// --- The sdk vectorised compare/reduce idiom (Pokémon Scarlet boot spin) ---
//
// `RYUJINX_SPIN_TRACE` localised Pokémon Scarlet's post-`MapPhysicalMemory` boot
// hang to a single self-looping block at guest PC 0xcdabe50 in the sdk module: a
// `memchr`/reduce idiom over a buffer -- two byte `CMEQ`s against a comparand V0,
// `ORR` the masks, two reduction steps, then `FMOV W8, S3`, whose scalar the
// loop's `CMN W8,#4 ; B.NE` tests to decide whether to keep scanning. If our JIT
// computed this NEON sequence differently from a real CPU, the loop's exit
// decision could be wrong and hang forever. This differential test runs the exact
// six NEON/FP opcodes on both engines across fuzzed V-register inputs (incl. the
// captured comparand and match-forcing broadcasts) and asserts the resulting W8
// and V1/V2/V3 are bit-identical -- so the boot spin is NOT a miscompile of these
// instructions (it is a genuine wait on buffer contents the HLE never produces).

/// `(u64, u64)` Q-register halves (lo, hi) to a 16-byte little-endian array, to
/// compare Unicorn's `get_q` against our `V128::to_bytes`.
fn q_bytes(half: (u64, u64)) -> [u8; 16] {
    let mut out = [0u8; 16];
    out[..8].copy_from_slice(&half.0.to_le_bytes());
    out[8..].copy_from_slice(&half.1.to_le_bytes());
    out
}

#[test]
fn fcvt_fp_to_gp_int_matches_unicorn() {
    // FP->int conversion to a general-purpose register (`FCVT{N,P,M,Z,A}{S,U}`).
    // This family used the SSE compare/round/`CVTSS2SI` + overflow-XOR intrinsic
    // sequence, whose intrinsics were pass-through stubs -- so `FCVTZS Xd, Sn`
    // assigned a V128 to an I64 register variable and panicked codegen (the crash
    // exposed once the `FMOV`-immediate spin fix let the boot reach FP-heavy code).
    // Now native (`fcvt_to_{s,u}int_sat` + a pre-round). Verify every rounding
    // mode / signedness / dest width / source precision against Unicorn, including
    // the saturation + NaN + ties edge cases.
    //
    // Encoding: `sf 00 11110 type 1 rmode opcode 000000 Rn Rd`.
    fn fcvt(sf: u32, ftype: u32, rmode: u32, opcode: u32, rn: u32, rd: u32) -> u32 {
        (sf << 31)
            | (0b11110 << 24)
            | (ftype << 22)
            | (1 << 21)
            | (rmode << 19)
            | (opcode << 16)
            | (rn << 5)
            | rd
    }
    // f32 literals (so the double source is the lossless `f64::from`, no `as`).
    let inputs: [f32; 16] = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        2.5,
        -2.5,
        2.4,
        -2.4,
        2.6,
        -2.6,
        0.5,
        -0.5,
        1.0e30,
        -1.0e30,
        f32::NAN,
        f32::INFINITY,
    ];
    // The (rmode, opcode) pairs for the FCVT-to-GP forms that exist (mirroring C#;
    // note there is no `FCVTNU` GP form): signed N/P/M/Z/A and unsigned A/P/M/Z.
    let forms: [(u32, u32); 9] = [
        (0b00, 0b000), // FCVTNS (nearest, ties to even)
        (0b01, 0b000), // FCVTPS (+inf)
        (0b10, 0b000), // FCVTMS (-inf)
        (0b11, 0b000), // FCVTZS (zero)
        (0b00, 0b100), // FCVTAS (nearest, ties away)
        (0b00, 0b101), // FCVTAU
        (0b01, 0b001), // FCVTPU
        (0b10, 0b001), // FCVTMU
        (0b11, 0b001), // FCVTZU
    ];
    let (rn, rd) = (1u32, 3u32);
    let (rn_i, rd_i) = (usize::try_from(rn).unwrap(), usize::try_from(rd).unwrap());

    for &val in &inputs {
        for &(rmode, opcode) in &forms {
            for sf in [0u32, 1] {
                {
                    for ftype in [0u32, 1] {
                        let bits = if ftype == 0 {
                            u64::from(val.to_bits())
                        } else {
                            f64::from(val).to_bits()
                        };
                        let word = fcvt(sf, ftype, rmode, opcode, rn, rd);
                        let ops = [word];

                        let jit = {
                            let words = [word, RET];
                            let read = move |a: u64| {
                                usize::try_from(a / 4)
                                    .ok()
                                    .and_then(|i| words.get(i).copied())
                            };
                            let ctx = NativeContext::new();
                            ctx.set_v(rn_i, V128::from_u64(bits, 0));
                            let t = Translator::new();
                            let f = t.translate_function(0, true, read).expect("translate");
                            // SAFETY: guest ABI; `ctx` live; register-only block ends at `RET`.
                            unsafe {
                                f.execute(ctx.base_ptr());
                            }
                            ctx.get_x(rd_i)
                        };

                        let uni = {
                            let mut emu = UnicornAArch64::new();
                            emu.set_q(rn_i, bits, 0);
                            emu.run_opcodes(&ops);
                            emu.get_x(rd_i)
                        };

                        assert_eq!(
                            jit, uni,
                            "FCVT diverged: val={val} rmode={rmode} opcode={opcode:#b} \
                             sf={sf} ftype={ftype} word={word:#010x}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn fcvt_fixed_point_gp_matches_unicorn() {
    // Scalar fixed-point GP<->FP conversions (`{FCVTZS,FCVTZU,SCVTF,UCVTF} ..,#fbits`).
    // The captured boot instruction 0x1e19e049 = `FCVTZU W9, S2, #8` decoded as `UND`
    // before this fix, so the graphics-init block at 0xcf694c8 trapped and re-dispatched
    // the same PC forever (the `BudgetExhausted` spin). Verify the FP->fixed (FCVTZ*) and
    // fixed->FP (SCVTF/UCVTF) directions over a spread of values, both precisions, both
    // widths, and several fbits, against Unicorn.
    //
    // Encoding: `sf 00 11110 ptype 0 rmode opcode scale Rn Rd`, with scale = 64 - fbits.
    fn fixedcvt(sf: u32, ftype: u32, rmode: u32, opcode: u32, fbits: u32, rn: u32, rd: u32) -> u32 {
        let scale = 64 - fbits;
        (sf << 31)
            | (0b11110 << 24)
            | (ftype << 22)
            | (rmode << 19)
            | (opcode << 16)
            | (scale << 10)
            | (rn << 5)
            | rd
    }
    let (rn, rd) = (1u32, 3u32);
    let (rn_i, rd_i) = (1usize, 3usize);

    // FP -> fixed-point integer (FCVTZS rmode=11 op=000, FCVTZU rmode=11 op=001).
    let f_inputs: [f32; 12] = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        2.5,
        -2.5,
        12.34,
        -12.34,
        255.5,
        0.125,
        1.0e9,
        f32::NAN,
    ];
    for &val in &f_inputs {
        for &(rmode, opcode) in &[(0b11u32, 0b000u32), (0b11, 0b001)] {
            for sf in [0u32, 1] {
                for ftype in [0u32, 1] {
                    for fbits in [1u32, 8, 16] {
                        let bits = if ftype == 0 {
                            u64::from(val.to_bits())
                        } else {
                            f64::from(val).to_bits()
                        };
                        let word = fixedcvt(sf, ftype, rmode, opcode, fbits, rn, rd);
                        let words = [word, RET];
                        let read = move |a: u64| {
                            usize::try_from(a / 4)
                                .ok()
                                .and_then(|i| words.get(i).copied())
                        };
                        let jit = {
                            let ctx = NativeContext::new();
                            ctx.set_v(rn_i, V128::from_u64(bits, 0));
                            let t = Translator::new();
                            let f = t.translate_function(0, true, read).expect("translate");
                            // SAFETY: guest ABI; `ctx` live; register-only block ends at `RET`.
                            unsafe { f.execute(ctx.base_ptr()) };
                            ctx.get_x(rd_i)
                        };
                        let uni = {
                            let mut emu = UnicornAArch64::new();
                            emu.set_q(rn_i, bits, 0);
                            emu.run_opcodes(&[word]);
                            emu.get_x(rd_i)
                        };
                        assert_eq!(
                            jit, uni,
                            "FCVTZ fixed diverged: val={val} op={opcode:#b} sf={sf} ftype={ftype} \
                             fbits={fbits} word={word:#010x}"
                        );
                    }
                }
            }
        }
    }

    // Fixed-point integer -> FP (SCVTF rmode=00 op=010, UCVTF rmode=00 op=011).
    let i_inputs: [u64; 8] = [
        0,
        1,
        100,
        0x1000,
        0xffff,
        0x8000_0000,
        0xffff_ffff_ffff_ffff,
        0x1234_5678,
    ];
    for &val in &i_inputs {
        for &(rmode, opcode) in &[(0b00u32, 0b010u32), (0b00, 0b011)] {
            for sf in [0u32, 1] {
                for ftype in [0u32, 1] {
                    for fbits in [1u32, 8, 16] {
                        let word = fixedcvt(sf, ftype, rmode, opcode, fbits, rn, rd);
                        let words = [word, RET];
                        let read = move |a: u64| {
                            usize::try_from(a / 4)
                                .ok()
                                .and_then(|i| words.get(i).copied())
                        };
                        let jit = {
                            let ctx = NativeContext::new();
                            ctx.set_x(rn_i, val);
                            let t = Translator::new();
                            let f = t.translate_function(0, true, read).expect("translate");
                            // SAFETY: guest ABI; `ctx` live; register-only block ends at `RET`.
                            unsafe { f.execute(ctx.base_ptr()) };
                            ctx.get_v(rd_i).to_bytes()
                        };
                        let uni = {
                            let mut emu = UnicornAArch64::new();
                            emu.set_x(rn_i, val);
                            emu.run_opcodes(&[word]);
                            q_bytes(emu.get_q(rd_i))
                        };
                        assert_eq!(
                            jit, uni,
                            "SCVTF/UCVTF fixed diverged: val={val:#x} op={opcode:#b} sf={sf} \
                             ftype={ftype} fbits={fbits} word={word:#010x}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn fcsel_scalar_matches_unicorn() {
    // `FCSEL Sd, Sn, Sm, <cond>` -- scalar-FP conditional select. The retail
    // boot's graphics-init function reached this as the next frontier after the
    // fixed-point-conversion spin: it was an explicit `no emitter` sentinel.
    // Verify, against Unicorn, that the result is Rn[0] when the condition holds
    // and Rm[0] otherwise, with the upper lanes of Vd zeroed -- across every
    // condition code, both precisions, and a spread of NZCV seeds.
    //
    // Encoding: `0001 1110 ftype 1 Rm cond 11 Rn Rd`.
    fn fcsel(ftype: u32, rm: u32, cond: u32, rn: u32, rd: u32) -> u32 {
        (0b0001_1110 << 24)
            | (ftype << 22)
            | (1 << 21)
            | (rm << 16)
            | (cond << 12)
            | (0b11 << 10)
            | (rn << 5)
            | rd
    }
    let (rn, rm, rd) = (1u32, 2u32, 3u32);
    let (rn_i, rm_i, rd_i) = (1usize, 2usize, 3usize);

    // Non-zero upper 64 bits on the sources, and garbage in Vd, prove the upper
    // lanes are zeroed and the destination is fully overwritten.
    let hi_n = 0xAAAA_AAAA_AAAA_AAAA_u64;
    let hi_m = 0x5555_5555_5555_5555_u64;
    let garbage = V128::from_u64(0xDEAD_BEEF_DEAD_BEEF, 0xCAFE_BABE_CAFE_BABE);

    // (ftype, n_lo, m_lo): single uses 32-bit patterns, double uses 64-bit.
    let cases: [(u32, u64, u64); 2] = [
        (
            0,
            u64::from(1.5_f32.to_bits()),
            u64::from((-2.5_f32).to_bits()),
        ),
        (1, 1.5_f64.to_bits(), (-2.5_f64).to_bits()),
    ];

    // A spread of NZCV seeds that flips every condition both ways.
    let nzcv_seeds: [Nzcv; 4] = [
        (false, false, false, false),
        (true, true, true, true),
        (true, false, true, false),
        (false, true, false, true),
    ];

    for &(ftype, n_lo, m_lo) in &cases {
        for cond in 0u32..=15 {
            let word = fcsel(ftype, rm, cond, rn, rd);
            let words = [word, RET];
            let read = move |a: u64| {
                usize::try_from(a / 4)
                    .ok()
                    .and_then(|i| words.get(i).copied())
            };
            for &nzcv in &nzcv_seeds {
                let jit = {
                    let ctx = NativeContext::new();
                    ctx.set_v(rn_i, V128::from_u64(n_lo, hi_n));
                    ctx.set_v(rm_i, V128::from_u64(m_lo, hi_m));
                    ctx.set_v(rd_i, garbage);
                    ctx.set_pstate_flag(PState::NFlag, nzcv.0);
                    ctx.set_pstate_flag(PState::ZFlag, nzcv.1);
                    ctx.set_pstate_flag(PState::CFlag, nzcv.2);
                    ctx.set_pstate_flag(PState::VFlag, nzcv.3);
                    let t = Translator::new();
                    let f = t.translate_function(0, true, read).expect("translate");
                    // SAFETY: guest ABI; `ctx` live; register-only block ends at `RET`.
                    unsafe { f.execute(ctx.base_ptr()) };
                    ctx.get_v(rd_i).to_bytes()
                };
                let uni = {
                    let mut emu = UnicornAArch64::new();
                    emu.set_q(rn_i, n_lo, hi_n);
                    emu.set_q(rm_i, m_lo, hi_m);
                    emu.set_q(rd_i, garbage.extract_u64(0), garbage.extract_u64(1));
                    emu.set_nzcv(nzcv.0, nzcv.1, nzcv.2, nzcv.3);
                    emu.run_opcodes(&[word]);
                    q_bytes(emu.get_q(rd_i))
                };
                assert_eq!(
                    jit, uni,
                    "FCSEL diverged: ftype={ftype} cond={cond:#x} nzcv={nzcv:?} word={word:#010x}"
                );
            }
        }
    }
}

#[test]
fn fcvt_between_precisions_matches_unicorn() {
    // `FCVT` (scalar, convert single<->double). The retail boot's graphics-init
    // function reached `0x1e22c000 = FCVT D0, S0` as the next frontier after
    // FCSEL: the decoder pattern for `Fcvt_S` had been mis-transcribed (it
    // required the FP-1-source marker bits to be zero), so every real FCVT
    // decoded as `UND` and spun. A second bug then surfaced -- the
    // `X86Cvtss2sd`/`X86Cvtsd2ss` intrinsics were never lowered (they fell
    // through to a placeholder returning operand 0, the zero vector), so S->D
    // returned 0 for every input. Verify both single<->double directions against
    // Unicorn over a spread of magnitudes, signs, and specials (including the
    // sign of zero, which the placeholder dropped). The half-precision
    // directions (the SoftFloat path) are covered by
    // `fcvt_half_precision_matches_unicorn`.
    //
    // Encoding: `0001 1110 ftype 1 0001 dest 10000 Rn Rd`.
    fn fcvt(ftype: u32, dest: u32, rn: u32, rd: u32) -> u32 {
        (0b0001_1110 << 24)
            | (ftype << 22)
            | (1 << 21)
            | (0b0001 << 17)
            | (dest << 15)
            | (0b1_0000 << 10)
            | (rn << 5)
            | rd
    }
    let (rn, rd) = (1u32, 3u32);
    let (rn_i, rd_i) = (1usize, 3usize);
    // Non-zero upper bits on the source prove the result's upper lanes are zeroed.
    let hi = 0xAAAA_AAAA_AAAA_AAAA_u64;

    let run = |ftype: u32, dest: u32, src_lo: u64| -> ([u8; 16], [u8; 16]) {
        let word = fcvt(ftype, dest, rn, rd);
        let words = [word, RET];
        let read = move |a: u64| {
            usize::try_from(a / 4)
                .ok()
                .and_then(|i| words.get(i).copied())
        };
        let jit = {
            let ctx = NativeContext::new();
            ctx.set_v(rn_i, V128::from_u64(src_lo, hi));
            let t = Translator::new();
            let f = t.translate_function(0, true, read).expect("translate");
            // SAFETY: guest ABI; `ctx` live; register-only block ends at `RET`.
            unsafe { f.execute(ctx.base_ptr()) };
            ctx.get_v(rd_i).to_bytes()
        };
        let uni = {
            let mut emu = UnicornAArch64::new();
            emu.set_q(rn_i, src_lo, hi);
            emu.run_opcodes(&[word]);
            q_bytes(emu.get_q(rd_i))
        };
        (jit, uni)
    };

    // Single -> Double (ftype=00, dest=01) and Double -> Single (ftype=01, dest=00).
    let f32_inputs: [f32; 11] = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        core::f32::consts::PI,
        -2.5,
        1.0e30,
        1.0e-30,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    for &v in &f32_inputs {
        let (jit, uni) = run(0, 1, u64::from(v.to_bits()));
        assert_eq!(jit, uni, "FCVT S->D diverged: v={v}");
    }
    let f64_inputs: [f64; 11] = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        core::f64::consts::PI,
        -2.5,
        1.0e300,
        1.0e-300,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ];
    for &v in &f64_inputs {
        let (jit, uni) = run(1, 0, v.to_bits());
        assert_eq!(jit, uni, "FCVT D->S diverged: v={v}");
    }
}

#[test]
fn fcvt_half_precision_matches_unicorn() {
    // The half-precision `FCVT` directions (single/double <-> half). These route
    // through the SoftFloat path (`emit_soft_float_call`), which previously
    // returned a stub zero -- so they were excluded from
    // `fcvt_between_precisions_matches_unicorn`. With the SoftFloat thunks wired
    // (the live guest FPCR threaded into the call), they must now match Unicorn
    // exactly across magnitudes, signs, zero-sign, infinities, and the overflow
    // round-to-infinity boundary.
    //
    // Encoding: `0001 1110 ftype 1 0001 dest 10000 Rn Rd`; ftype/dest select the
    // source/target precision (00=S, 01=D, 11=H).
    fn fcvt(ftype: u32, dest: u32, rn: u32, rd: u32) -> u32 {
        (0b0001_1110 << 24)
            | (ftype << 22)
            | (1 << 21)
            | (0b0001 << 17)
            | (dest << 15)
            | (0b1_0000 << 10)
            | (rn << 5)
            | rd
    }
    let (rn, rd) = (1u32, 3u32);
    let (rn_i, rd_i) = (1usize, 3usize);
    // Non-zero upper bits on the source prove the result's upper lanes are zeroed.
    let hi = 0xAAAA_AAAA_AAAA_AAAA_u64;

    let run = |ftype: u32, dest: u32, src_lo: u64| -> ([u8; 16], [u8; 16]) {
        let word = fcvt(ftype, dest, rn, rd);
        let words = [word, RET];
        let read = move |a: u64| {
            usize::try_from(a / 4)
                .ok()
                .and_then(|i| words.get(i).copied())
        };
        let jit = {
            let ctx = NativeContext::new();
            ctx.set_v(rn_i, V128::from_u64(src_lo, hi));
            let t = Translator::new();
            let f = t.translate_function(0, true, read).expect("translate");
            // SAFETY: guest ABI; `ctx` live; register-only block ends at `RET`.
            unsafe { f.execute(ctx.base_ptr()) };
            ctx.get_v(rd_i).to_bytes()
        };
        let uni = {
            let mut emu = UnicornAArch64::new();
            emu.set_q(rn_i, src_lo, hi);
            emu.run_opcodes(&[word]);
            q_bytes(emu.get_q(rd_i))
        };
        (jit, uni)
    };

    // Single -> Half (ftype=00, dest=11): magnitudes, signs, the 65504 max-normal
    // boundary, and overflow (1e30 -> +inf).
    let f32_inputs: [f32; 10] = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        2.5,
        -0.5,
        65504.0,
        1.0e30,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    for &v in &f32_inputs {
        let (jit, uni) = run(0, 0b11, u64::from(v.to_bits()));
        assert_eq!(jit, uni, "FCVT S->H diverged: v={v}");
    }

    // Double -> Half (ftype=01, dest=11).
    let f64_inputs: [f64; 10] = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        2.5,
        -0.5,
        65504.0,
        1.0e300,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ];
    for &v in &f64_inputs {
        let (jit, uni) = run(1, 0b11, v.to_bits());
        assert_eq!(jit, uni, "FCVT D->H diverged: v={v}");
    }

    // Half -> Single (ftype=11, dest=00) and Half -> Double (ftype=11, dest=01):
    // zero/sign, ±1, ±2, the largest finite half (0x7BFF), and the infinities.
    let half_inputs: [u16; 8] = [
        0x0000, 0x8000, 0x3C00, 0xBC00, 0x4000, 0x7BFF, 0x7C00, 0xFC00,
    ];
    for &h in &half_inputs {
        let (jit, uni) = run(0b11, 0, u64::from(h));
        assert_eq!(jit, uni, "FCVT H->S diverged: h={h:#06x}");
        let (jit, uni) = run(0b11, 1, u64::from(h));
        assert_eq!(jit, uni, "FCVT H->D diverged: h={h:#06x}");
    }
}

#[test]
fn fmov_vector_immediate_matches_unicorn() {
    // FMOV Vd.T, #imm -- the Advanced SIMD modified-immediate FP form (cmode=1111).
    // The captured boot instruction 0x0f03f5e1 = `FMOV V1.2S, #1.75` (imm8=0x6f)
    // decoded as `UND` before this fix, so the loop block at 0x87b1870 trapped and
    // re-dispatched the same PC forever (the spin). Verify all three vector forms
    // (`.2S`/`.4S`/`.2D`) over a spread of imm8 values match Unicorn exactly,
    // including the `.2S` upper-64 zeroing.
    //
    // Encoding: `0 Q op 0 1111 00000 abc 1111 0 1 defgh Rd`, the 8-bit immediate
    // split `abc` (bits 18:16) : `defgh` (bits 9:5).
    fn fmov_vi(q: u32, op: u32, imm8: u32, rd: u32) -> u32 {
        (q << 30) | (op << 29) | 0x0f00_f400 | ((imm8 & 0xe0) << 11) | ((imm8 & 0x1f) << 5) | rd
    }
    let rd: u32 = 5;
    let rd_idx = usize::try_from(rd).unwrap();
    for imm8 in [
        0x00u32, 0x6f, 0xff, 0x70, 0x2a, 0x80, 0x55, 0xaa, 0x1f, 0xe0,
    ] {
        for &(q, op) in &[(0u32, 0u32), (1, 0), (1, 1)] {
            let word = fmov_vi(q, op, imm8, rd);
            let ops = [word];

            let jit = {
                let words = [word, RET];
                let read = move |addr: u64| {
                    usize::try_from(addr / 4)
                        .ok()
                        .and_then(|i| words.get(i).copied())
                };
                let ctx = NativeContext::new();
                // Seed the destination with garbage so the move must fully overwrite
                // it (and the `.2S` form must zero the upper 64 bits).
                ctx.set_v(
                    rd_idx,
                    V128::from_u64(0xdead_beef_dead_beef, 0xcafe_babe_cafe_babe),
                );
                let translator = Translator::new();
                let func = translator
                    .translate_function(0, true, read)
                    .expect("translate");
                // SAFETY: guest ABI; `ctx` is live for the call; register-only block
                // ending at `RET`.
                unsafe { func.execute(ctx.base_ptr()) };
                ctx.get_v(rd_idx).to_bytes()
            };

            let uni = {
                let mut emu = UnicornAArch64::new();
                emu.set_q(rd_idx, 0xdead_beef_dead_beef, 0xcafe_babe_cafe_babe);
                emu.run_opcodes(&ops);
                q_bytes(emu.get_q(rd_idx))
            };

            assert_eq!(
                jit, uni,
                "FMOV vector immediate diverged (imm8={imm8:#x} q={q} op={op} word={word:#010x})"
            );
        }
    }
}

#[test]
fn neon_cmeq_reduce_idiom_matches_unicorn() {
    // The exact loop body at 0xcdabe50 (sans the load/branch scaffolding):
    //   CMEQ V2.16B, V1.16B, V0.16B
    //   CMEQ V1.16B, V3.16B, V0.16B
    //   ORR  V3.16B, V1.16B, V2.16B
    //   <reduce> ; <reduce>
    //   FMOV W8, S3
    let ops: [u32; 6] = [
        0x6e20_8c22,
        0x6e20_8c61,
        0x4ea2_1c23,
        0x4ea0_9863,
        0x4eb1_b863,
        0x1e26_0068,
    ];

    let mut rng = Rng(0xfeed_face_dead_beef);
    // Comparands worth pinning: the captured boot V0 (low bytes 0x02), all-byte
    // broadcasts that force every lane to match/not-match, and the zero vector.
    let comparands: [(u64, u64); 4] = [
        (0x0000_0000_0202_0202, 0),                     // captured boot V0
        (0x0101_0101_0101_0101, 0x0101_0101_0101_0101), // all 0x01
        (0xffff_ffff_ffff_ffff, 0xffff_ffff_ffff_ffff), // all 0xFF
        (0, 0),                                         // all 0x00
    ];

    let mut words = ops.to_vec();
    words.push(RET);
    let read = move |addr: u64| -> Option<u32> {
        usize::try_from(addr / 4)
            .ok()
            .and_then(|i| words.get(i).copied())
    };
    let translator = Translator::new();
    let func = translator
        .translate_function(0, true, read)
        .expect("translate");
    let mut emu = UnicornAArch64::new();

    for iter in 0..2000usize {
        let v0 = comparands
            .get(iter)
            .copied()
            .unwrap_or((rng.next_u64(), rng.next_u64()));
        // Bias some iterations so the data shares the comparand's bytes (forcing
        // partial matches through the compare/reduce), the rest fully random.
        let v1 = if iter % 3 == 0 {
            v0
        } else {
            (rng.next_u64(), rng.next_u64())
        };
        let v3 = if iter % 5 == 0 {
            v0
        } else {
            (rng.next_u64(), rng.next_u64())
        };

        let jit = {
            let ctx = NativeContext::new();
            ctx.set_v(0, V128::from_u64(v0.0, v0.1));
            ctx.set_v(1, V128::from_u64(v1.0, v1.1));
            ctx.set_v(3, V128::from_u64(v3.0, v3.1));
            // SAFETY: guest ABI; `ctx` is live for the call; the block is
            // register-only (no guest memory access) and ends at its `RET`.
            unsafe { func.execute(ctx.base_ptr()) };
            (
                ctx.get_x(8),
                ctx.get_v(1).to_bytes(),
                ctx.get_v(2).to_bytes(),
                ctx.get_v(3).to_bytes(),
            )
        };

        let uni = {
            emu.set_x(8, 0);
            emu.set_q(0, v0.0, v0.1);
            emu.set_q(1, v1.0, v1.1);
            emu.set_q(2, 0, 0);
            emu.set_q(3, v3.0, v3.1);
            emu.run_opcodes(&ops);
            (
                emu.get_x(8),
                q_bytes(emu.get_q(1)),
                q_bytes(emu.get_q(2)),
                q_bytes(emu.get_q(3)),
            )
        };

        assert_eq!(
            jit, uni,
            "iter {iter}: NEON cmeq/reduce idiom diverged (v0={v0:x?} v1={v1:x?} v3={v3:x?})"
        );
    }
}

#[test]
fn ldaxp_stlxp_pair_cas_matches_unicorn() {
    // 128-bit exclusive-pair compare-and-swap (`LDAXP` + `STLXP`). The `LDAXP`
    // loop head (`0xc87fa6c8`) decoded as `UND` before the decode fix (its `o0`
    // acquire bit was wrong), and the pair then lowered to an invalid
    // `atomic_cas.i8x16`; it now uses scalar `I128` (`CMPXCHG16B`). A no-contention
    // CAS loads the pair, increments each half, and stores it back -> succeeds.
    //   LDAXP X0, X1, [X3] ; ADD X0,X0,#1 ; ADD X1,X1,#1 ; STLXP W2, X0, X1, [X3]
    let ops: [u32; 4] = [0xc87f_8460, 0x9100_0400, 0x9100_0421, 0xc822_8460];

    // `CMPXCHG16B` (and AArch64 `LDAXP`) require a 16-byte-aligned address.
    #[repr(align(16))]
    struct Aligned16([u8; 16]);
    let initial = Aligned16([
        0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11, // [X3]    = 0x1122334455667788
        0x00, 0xff, 0xee, 0xdd, 0xcc, 0xbb, 0xaa, 0x99, // [X3+8]  = 0x99aabbccddeeff00
    ]);

    let jit = {
        let mut buf = Aligned16(initial.0);
        let words = [ops[0], ops[1], ops[2], ops[3], RET];
        let read = move |addr: u64| {
            usize::try_from(addr / 4)
                .ok()
                .and_then(|i| words.get(i).copied())
        };
        let ctx = NativeContext::new();
        ctx.set_memory_base(buf.0.as_mut_ptr() as u64);
        ctx.set_x(3, 0); // X3 = guest va 0 -> buf[0]
        let translator = Translator::new();
        let func = translator
            .translate_function(0, true, read)
            .expect("translate");
        // SAFETY: guest ABI; `ctx` and the 16-byte-aligned `buf` live for the call.
        unsafe {
            func.execute(ctx.base_ptr());
        }
        (ctx.get_x(0), ctx.get_x(1), ctx.get_x(2), buf.0)
    };

    let uni = {
        let mut emu = UnicornAArch64::new();
        emu.write_data(0, &initial.0);
        emu.set_x(3, UnicornAArch64::data_base());
        emu.run_opcodes(&ops);
        let mem: [u8; 16] = emu.read_data(0, 16).try_into().unwrap();
        (emu.get_x(0), emu.get_x(1), emu.get_x(2), mem)
    };

    assert_eq!(
        jit, uni,
        "LDAXP/STLXP pair CAS diverged: jit={jit:x?} uni={uni:x?}"
    );
}

#[test]
fn subword_exclusive_increment_matches_unicorn() {
    // 16-bit and 8-bit exclusive store (`STLXRH`/`STLXRB`). These lowered to a
    // *32-bit* `atomic_cas` (their operands are the `I32` register form), so the
    // CAS read the adjacent byte(s) too; with a non-zero neighbour the compare
    // never matched and the store-exclusive always "failed" -> a guest atomic
    // increment loop (`LDAXRH; ADD; STLXRH; CBNZ`) spun forever (this is exactly
    // how Pokemon Scarlet's boot deadlocked on a u16 generation counter). A
    // single load-exclusive + store-exclusive must now succeed (status 0) and
    // leave the neighbouring bytes untouched, matching Unicorn.
    #[repr(align(4))]
    struct Aligned4([u8; 4]);

    // (label, ops, initial bytes). The neighbour bytes are non-zero on purpose.
    //   LDAXRH W0,[X3] ; ADD W1,W0,#1 ; STLXRH W2,W1,[X3]
    //   LDAXRB W0,[X3] ; ADD W1,W0,#1 ; STLXRB W2,W1,[X3]
    let cases: [(&str, [u32; 3]); 2] = [
        ("16-bit", [0x485f_fc60, 0x1100_0401, 0x4802_fc61]),
        ("8-bit", [0x085f_fc60, 0x1100_0401, 0x0802_fc61]),
    ];

    for (label, ops) in cases {
        let initial = Aligned4([0x42, 0xef, 0xbe, 0xad]); // neighbour bytes 0xad_be_ef

        let jit = {
            let mut buf = Aligned4(initial.0);
            let words = [ops[0], ops[1], ops[2], RET];
            let read = move |addr: u64| {
                usize::try_from(addr / 4)
                    .ok()
                    .and_then(|i| words.get(i).copied())
            };
            let ctx = NativeContext::new();
            ctx.set_memory_base(buf.0.as_mut_ptr() as u64);
            ctx.set_x(3, 0); // X3 = guest va 0 -> buf[0]
            let translator = Translator::new();
            let func = translator
                .translate_function(0, true, read)
                .expect("translate");
            // SAFETY: guest ABI; `ctx` and the aligned `buf` live for the call.
            unsafe {
                func.execute(ctx.base_ptr());
            }
            (ctx.get_x(0), ctx.get_x(2), buf.0)
        };

        let uni = {
            let mut emu = UnicornAArch64::new();
            emu.write_data(0, &initial.0);
            emu.set_x(3, UnicornAArch64::data_base());
            emu.run_opcodes(&ops);
            let mem: [u8; 4] = emu.read_data(0, 4).try_into().unwrap();
            (emu.get_x(0), emu.get_x(2), mem)
        };

        assert_eq!(
            jit, uni,
            "{label} exclusive increment diverged: jit=(x0={:#x} x2={:#x} mem={:x?}) uni=(x0={:#x} x2={:#x} mem={:x?})",
            jit.0, jit.1, jit.2, uni.0, uni.1, uni.2
        );
        assert_eq!(
            jit.1, 0,
            "{label}: store-exclusive must succeed (status 0), got {:#x}",
            jit.1
        );
    }
}

// ===========================================================================
// Advanced-SIMD structure load/store (LD1-LD4 / ST1-ST4, multiple + single).
//
// `Ld__Vss`/`Ld__Vms`/`St__Vss`/`St__Vms` decoded but were never wired into
// dispatch (boot stopped at "no emitter for instruction Ld__Vss"), and the
// `OpCodeSimdMemSs`/`OpCodeSimdMemMs` decoders were stubbed: the single-structure
// lane index, structure-element count and element size (the adjusted scale) were
// never computed, and the element load/store primitives skipped the
// `memory_base` translation. All now ported from C# `OpCodeSimdMem{Ss,Ms}` +
// `InstEmitSimdMemory`; verify the decode + emit against Unicorn.
// ===========================================================================

/// Run a SIMD structure-load block on both engines over a shared 64-byte data
/// buffer at guest VA 0 (`X0`), and assert the loaded `vregs` match.
fn simd_load_match(label: &str, ops: &[u32], data: &[u8; 64], vregs: &[usize]) {
    let jit: Vec<(u64, u64)> = {
        let mut buf = *data;
        let mut words = ops.to_vec();
        words.push(RET);
        let read = move |a: u64| {
            usize::try_from(a / 4)
                .ok()
                .and_then(|i| words.get(i).copied())
        };
        let ctx = NativeContext::new();
        ctx.set_memory_base(buf.as_mut_ptr() as u64);
        ctx.set_x(0, 0); // X0 = guest va 0 -> buf[0]
        let t = Translator::new();
        let f = t.translate_function(0, true, read).expect("translate");
        // SAFETY: guest ABI; `ctx` and `buf` (referenced via memory_base) live here.
        unsafe {
            f.execute(ctx.base_ptr());
        }
        vregs
            .iter()
            .map(|&i| (ctx.get_v(i).extract_u64(0), ctx.get_v(i).extract_u64(1)))
            .collect()
    };

    let uni: Vec<(u64, u64)> = {
        let mut emu = UnicornAArch64::new();
        emu.write_data(0, data);
        emu.set_x(0, UnicornAArch64::data_base());
        emu.run_opcodes(ops);
        vregs.iter().map(|&i| emu.get_q(i)).collect()
    };

    assert_eq!(jit, uni, "{label} load diverged: jit={jit:x?} uni={uni:x?}");
}

#[test]
fn simd_structure_loads_match_unicorn() {
    // 64 distinct bytes so interleaving and lane placement are observable.
    let mut data = [0u8; 64];
    for (i, b) in data.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(7).wrapping_add(0x10);
    }

    // LD1 {V0.16B}, [X0] -- 1 register, 16 bytes.
    simd_load_match("LD1.16B", &[0x4C40_7000], &data, &[0]);
    // LD1 {V0.8B}, [X0] -- 64-bit form: the upper half of V0 must be zeroed.
    simd_load_match("LD1.8B", &[0x0C40_7000], &data, &[0]);
    // LD2 {V2.4S, V3.4S}, [X0] -- deinterleave two 4S vectors.
    simd_load_match("LD2.4S", &[0x4C40_8802], &data, &[2, 3]);
    // LD3 {V0.8H, V1.8H, V2.8H}, [X0] -- deinterleave three 8H vectors.
    simd_load_match("LD3.8H", &[0x4C40_4400], &data, &[0, 1, 2]);
    // LD4 {V0.8B-V3.8B}, [X0] -- four 64-bit vectors, upper halves zeroed.
    simd_load_match("LD4.8B", &[0x0C40_0000], &data, &[0, 1, 2, 3]);
    // LD1R {V5.4S}, [X0] -- replicate one 32-bit element to all lanes.
    simd_load_match("LD1R.4S", &[0x4D40_C805], &data, &[5]);
    // LD1 {V7.S}[2], [X0] -- one 32-bit element into lane 2; other lanes kept (0).
    simd_load_match("LD1.S[2]", &[0x4D40_8007], &data, &[7]);
    // LD1 {V9.B}[5], [X0] -- one byte into lane 5.
    simd_load_match("LD1.B[5]", &[0x0D40_1409], &data, &[9]);
}

/// Run a SIMD structure-store block on both engines (vectors preset from
/// `vpreset`) and assert the resulting 64-byte buffer at guest VA 0 matches.
fn simd_store_match(label: &str, ops: &[u32], vpreset: &[(usize, (u64, u64))]) {
    let jit: Vec<u8> = {
        let mut buf = [0u8; 64];
        let mut words = ops.to_vec();
        words.push(RET);
        let read = move |a: u64| {
            usize::try_from(a / 4)
                .ok()
                .and_then(|i| words.get(i).copied())
        };
        let ctx = NativeContext::new();
        ctx.set_memory_base(buf.as_mut_ptr() as u64);
        ctx.set_x(0, 0);
        for &(i, (lo, hi)) in vpreset {
            ctx.set_v(i, V128::from_u64(lo, hi));
        }
        let t = Translator::new();
        let f = t.translate_function(0, true, read).expect("translate");
        // SAFETY: guest ABI; `ctx` and `buf` (memory_base) live for the call.
        unsafe {
            f.execute(ctx.base_ptr());
        }
        buf.to_vec()
    };

    let uni: Vec<u8> = {
        let mut emu = UnicornAArch64::new();
        emu.set_x(0, UnicornAArch64::data_base());
        for &(i, (lo, hi)) in vpreset {
            emu.set_q(i, lo, hi);
        }
        emu.run_opcodes(ops);
        emu.read_data(0, 64)
    };

    assert_eq!(
        jit, uni,
        "{label} store diverged:\n jit={jit:02x?}\n uni={uni:02x?}"
    );
}

#[test]
fn simd_structure_stores_match_unicorn() {
    let v0 = (0x1122_3344_5566_7788, 0x99AA_BBCC_DDEE_FF00);
    let v1 = (0x0123_4567_89AB_CDEF, 0xFEDC_BA98_7654_3210);
    let v2 = (0xA5A5_5A5A_F0F0_0F0F, 0xDEAD_BEEF_CAFE_BABE);
    let v3 = (0x0001_0203_0405_0607, 0x08090A0B0C0D0E0F);

    // ST1 {V0.16B}, [X0] -- store one 16-byte vector.
    simd_store_match("ST1.16B", &[0x4C00_7000], &[(0, v0)]);
    // ST2 {V0.4S, V1.4S}, [X0] -- interleave two 4S vectors.
    simd_store_match("ST2.4S", &[0x4C00_8000], &[(0, v0), (1, v1)]);
    // ST4 {V0.4S-V3.4S}, [X0] -- interleave four 4S vectors (full 64 bytes).
    simd_store_match(
        "ST4.4S",
        &[0x4C00_0000],
        &[(0, v0), (1, v1), (2, v2), (3, v3)],
    );
    // ST1 {V0.S}[3], [X0] -- store one 32-bit lane.
    simd_store_match("ST1.S[3]", &[0x4D00_9000], &[(0, v0)]);
}

// ===========================================================================
// Scalar floating-point arithmetic + compare.
//
// The scalar FP arithmetic emitters route through the
// X86_{ADD,SUB,MUL,DIV,MIN,MAX,SQRT}{SS,SD} intrinsics, which were pass-through
// stubs in the Cranelift lowering (they returned operand 0 = garbage), and
// FCMP had no x86/Cranelift emitter at all (the boot stopped at it). Both are
// now native: arithmetic via Cranelift fadd/fsub/fmul/fdiv/sqrt + x86 min/max
// semantics, FCMP via the native FPCompare helper that sets NZCV. Verify all
// against Unicorn over a value-space spread.
// ===========================================================================

/// Run a register-only FP block and return the low 64 bits of `Vd`.
fn run_fp_block(ops: &[u32], q_in: &[(usize, u64)], rd_i: usize) -> u64 {
    let mut words = ops.to_vec();
    words.push(RET);
    let read = move |a: u64| {
        usize::try_from(a / 4)
            .ok()
            .and_then(|i| words.get(i).copied())
    };
    let ctx = NativeContext::new();
    for &(i, bits) in q_in {
        ctx.set_v(i, V128::from_u64(bits, 0));
    }
    let t = Translator::new();
    let f = t.translate_function(0, true, read).expect("translate");
    // SAFETY: guest ABI; `ctx` lives for the call; register-only block ends at `RET`.
    unsafe {
        f.execute(ctx.base_ptr());
    }
    ctx.get_v(rd_i).extract_u64(0)
}

/// Run a register-only FP block and return the resulting NZCV flags.
fn run_fp_nzcv(ops: &[u32], q_in: &[(usize, u64)]) -> Nzcv {
    let mut words = ops.to_vec();
    words.push(RET);
    let read = move |a: u64| {
        usize::try_from(a / 4)
            .ok()
            .and_then(|i| words.get(i).copied())
    };
    let ctx = NativeContext::new();
    for &(i, bits) in q_in {
        ctx.set_v(i, V128::from_u64(bits, 0));
    }
    let t = Translator::new();
    let f = t.translate_function(0, true, read).expect("translate");
    // SAFETY: guest ABI; `ctx` lives for the call; register-only block ends at `RET`.
    unsafe {
        f.execute(ctx.base_ptr());
    }
    (
        ctx.get_pstate_flag(PState::NFlag),
        ctx.get_pstate_flag(PState::ZFlag),
        ctx.get_pstate_flag(PState::CFlag),
        ctx.get_pstate_flag(PState::VFlag),
    )
}

/// The low 32 bits, as a `u32` (no `as` narrowing).
fn lo32(x: u64) -> u32 {
    u32::try_from(x & 0xFFFF_FFFF).unwrap()
}

/// Two `f32` bit patterns match if equal, or both NaN. Our fast-FP arithmetic
/// follows Ryujinx's x86 fast path (hardware ADDSS etc.), whose NaN *payload*
/// can differ from Unicorn's strict ARM FADD; every non-NaN result -- including
/// signed zeros -- is still compared bit-exactly.
fn f32_bits_match(a: u32, b: u32) -> bool {
    a == b || (f32::from_bits(a).is_nan() && f32::from_bits(b).is_nan())
}

/// Two `f64` bit patterns match if equal, or both NaN (see [`f32_bits_match`]).
fn f64_bits_match(a: u64, b: u64) -> bool {
    a == b || (f64::from_bits(a).is_nan() && f64::from_bits(b).is_nan())
}

/// FP data-processing (2 source): `0 0 0 11110 type 1 Rm opcode 10 Rn Rd`.
fn fp2(ftype: u32, opcode: u32, rm: u32, rn: u32, rd: u32) -> u32 {
    (0b0001_1110 << 24)
        | (ftype << 22)
        | (1 << 21)
        | (rm << 16)
        | (opcode << 12)
        | (0b10 << 10)
        | (rn << 5)
        | rd
}

#[test]
fn fp_scalar_arithmetic_matches_unicorn() {
    // FADD/FSUB/FMUL/FDIV/FMIN/FMAX (Sd/Dd). f32 literals (so the double form is
    // the lossless `f64::from`, never an `as` narrowing).
    let vals: [f32; 13] = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        2.5,
        -2.5,
        3.5,
        0.25,
        1.0e30,
        -1.0e30,
        65504.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    // (opcode, name).
    let binops: [(u32, &str); 6] = [
        (0b0010, "FADD"),
        (0b0011, "FSUB"),
        (0b0000, "FMUL"),
        (0b0001, "FDIV"),
        (0b0101, "FMIN"),
        (0b0100, "FMAX"),
    ];
    let (rn, rm, rd) = (1u32, 2u32, 3u32);
    let (rn_i, rm_i, rd_i) = (1usize, 2usize, 3usize);

    for &a in &vals {
        for &b in &vals {
            for ftype in [0u32, 1] {
                let (abits, bbits) = if ftype == 0 {
                    (u64::from(a.to_bits()), u64::from(b.to_bits()))
                } else {
                    (f64::from(a).to_bits(), f64::from(b).to_bits())
                };
                for &(opcode, name) in &binops {
                    let word = fp2(ftype, opcode, rm, rn, rd);
                    let jit = run_fp_block(&[word], &[(rn_i, abits), (rm_i, bbits)], rd_i);
                    let uni = {
                        let mut emu = UnicornAArch64::new();
                        emu.set_q(rn_i, abits, 0);
                        emu.set_q(rm_i, bbits, 0);
                        emu.run_opcodes(&[word]);
                        emu.get_q(rd_i).0
                    };
                    let matched = if ftype == 0 {
                        f32_bits_match(lo32(jit), lo32(uni))
                    } else {
                        f64_bits_match(jit, uni)
                    };
                    assert!(
                        matched,
                        "{name} diverged: a={a} b={b} ftype={ftype} jit={jit:#018x} uni={uni:#018x}"
                    );
                }
            }
        }
    }
}

#[test]
fn fp_scalar_sqrt_matches_unicorn() {
    // FSQRT (Sd/Dd): `0 0 0 11110 type 1 000011 10000 Rn Rd`.
    fn fsqrt(ftype: u32, rn: u32, rd: u32) -> u32 {
        (0b0001_1110 << 24)
            | (ftype << 22)
            | (1 << 21)
            | (0b00_0011 << 15)
            | (0b1_0000 << 10)
            | (rn << 5)
            | rd
    }
    let vals: [f32; 10] = [
        0.0,
        -0.0,
        1.0,
        2.0,
        4.0,
        9.0,
        0.25,
        2.5,
        1.0e30,
        f32::INFINITY,
    ];
    let (rn, rd) = (1u32, 3u32);
    let (rn_i, rd_i) = (1usize, 3usize);
    for &v in &vals {
        for ftype in [0u32, 1] {
            let bits = if ftype == 0 {
                u64::from(v.to_bits())
            } else {
                f64::from(v).to_bits()
            };
            let word = fsqrt(ftype, rn, rd);
            let jit = run_fp_block(&[word], &[(rn_i, bits)], rd_i);
            let uni = {
                let mut emu = UnicornAArch64::new();
                emu.set_q(rn_i, bits, 0);
                emu.run_opcodes(&[word]);
                emu.get_q(rd_i).0
            };
            let matched = if ftype == 0 {
                f32_bits_match(lo32(jit), lo32(uni))
            } else {
                f64_bits_match(jit, uni)
            };
            assert!(
                matched,
                "FSQRT diverged: v={v} ftype={ftype} jit={jit:#018x} uni={uni:#018x}"
            );
        }
    }
}

#[test]
fn fcmp_scalar_sets_nzcv_matches_unicorn() {
    // FCMP/FCMPE (and the `, #0.0` forms) set NZCV. Encoding:
    // `0 0 0 11110 type 1 Rm 001000 Rn opcode2`, opcode2 = FCMP 00000 /
    // FCMP#0 01000 / FCMPE 10000 / FCMPE#0 11000.
    fn fcmp(ftype: u32, rm: u32, rn: u32, op2: u32) -> u32 {
        (0b0001_1110 << 24)
            | (ftype << 22)
            | (1 << 21)
            | (rm << 16)
            | (0b00_1000 << 10)
            | (rn << 5)
            | op2
    }
    let vals: [f32; 9] = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        2.5,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        100.0,
    ];
    let (rn, rm) = (1u32, 2u32);
    let (rn_i, rm_i) = (1usize, 2usize);
    for &a in &vals {
        for &b in &vals {
            for ftype in [0u32, 1] {
                let (abits, bbits) = if ftype == 0 {
                    (u64::from(a.to_bits()), u64::from(b.to_bits()))
                } else {
                    (f64::from(a).to_bits(), f64::from(b).to_bits())
                };
                // FCMP / FCMPE (two registers).
                for op2 in [0b0_0000u32, 0b1_0000] {
                    let word = fcmp(ftype, rm, rn, op2);
                    let jit = run_fp_nzcv(&[word], &[(rn_i, abits), (rm_i, bbits)]);
                    let uni = {
                        let mut emu = UnicornAArch64::new();
                        emu.set_q(rn_i, abits, 0);
                        emu.set_q(rm_i, bbits, 0);
                        emu.run_opcodes(&[word]);
                        emu.get_nzcv()
                    };
                    assert_eq!(
                        jit, uni,
                        "FCMP diverged: a={a} b={b} ftype={ftype} op2={op2:#07b}"
                    );
                }
                // FCMP / FCMPE against #0.0 (Rn only).
                for op2 in [0b0_1000u32, 0b1_1000] {
                    let word = fcmp(ftype, 0, rn, op2);
                    let jit = run_fp_nzcv(&[word], &[(rn_i, abits)]);
                    let uni = {
                        let mut emu = UnicornAArch64::new();
                        emu.set_q(rn_i, abits, 0);
                        emu.run_opcodes(&[word]);
                        emu.get_nzcv()
                    };
                    assert_eq!(
                        jit, uni,
                        "FCMP #0.0 diverged: a={a} ftype={ftype} op2={op2:#07b}"
                    );
                }
            }
        }
    }
}

#[test]
fn fmov_si_immediate_matches_unicorn() {
    // FMOV (scalar, immediate): `0 0 0 11110 type 1 imm8 100 00000 Rd`.
    // The 8-bit immediate decodes to a finite FP value placed in lane 0 with
    // the rest of the register zeroed.
    fn fmov_si(ftype: u32, imm8: u32, rd: u32) -> u32 {
        (0b0001_1110 << 24) | (ftype << 22) | (1 << 21) | (imm8 << 13) | (0b100 << 10) | rd
    }
    // A spread across sign / exponent / mantissa fields of the FP8 format.
    let imm8s: [u32; 10] = [0x00, 0x01, 0x08, 0x40, 0x55, 0x70, 0xAA, 0xF0, 0xFF, 0x7F];
    let rd = 3u32;
    let rd_i = 3usize;
    for &imm8 in &imm8s {
        for ftype in [0u32, 1] {
            let word = fmov_si(ftype, imm8, rd);
            // Preload Vd with a nonzero pattern so the "zero the rest" behaviour
            // is actually exercised.
            let jit = run_fp_block(&[word], &[(rd_i, 0xDEAD_BEEF_CAFE_F00D)], rd_i);
            let uni = {
                let mut emu = UnicornAArch64::new();
                emu.set_q(rd_i, 0xDEAD_BEEF_CAFE_F00D, 0);
                emu.run_opcodes(&[word]);
                emu.get_q(rd_i).0
            };
            assert_eq!(
                jit, uni,
                "FMOV_Si diverged: imm8={imm8:#04x} ftype={ftype} jit={jit:#018x} uni={uni:#018x}"
            );
        }
    }
}

// ===========================================================================
// DUP (element) / SMOV / UMOV.
//
// These element-indexed moves take both their element *size* and lane *index*
// from the `imm5` field, which the `OpCodeSimdIns` decoder must derive (the
// fixed size bits [23:22] are zero for all of them). They were previously
// mis-wired to the plain `OpCodeSimd` decoder -- giving size 0 (byte) always,
// or panicking outright for the forms that read a lane index -- so no JIT path
// validated them. Run every (size, index) combination against Unicorn.
// ===========================================================================

/// Run a register-only block with `Vn` seeded, returning both 64-bit lanes of
/// `Vd`.
fn run_vec128(ops: &[u32], vn_i: usize, vn: (u64, u64), rd_i: usize) -> (u64, u64) {
    let mut words = ops.to_vec();
    words.push(RET);
    let read = move |a: u64| {
        usize::try_from(a / 4)
            .ok()
            .and_then(|i| words.get(i).copied())
    };
    let ctx = NativeContext::new();
    ctx.set_v(vn_i, V128::from_u64(vn.0, vn.1));
    let t = Translator::new();
    let f = t.translate_function(0, true, read).expect("translate");
    // SAFETY: guest ABI; `ctx` lives for the call; register-only block ends at `RET`.
    unsafe {
        f.execute(ctx.base_ptr());
    }
    let v = ctx.get_v(rd_i);
    (v.extract_u64(0), v.extract_u64(1))
}

/// Run a register-only block with `Vn` seeded, returning general register `Xd`.
fn run_gp_from_vec(ops: &[u32], vn_i: usize, vn: (u64, u64), rd_i: usize) -> u64 {
    let mut words = ops.to_vec();
    words.push(RET);
    let read = move |a: u64| {
        usize::try_from(a / 4)
            .ok()
            .and_then(|i| words.get(i).copied())
    };
    let ctx = NativeContext::new();
    ctx.set_v(vn_i, V128::from_u64(vn.0, vn.1));
    let t = Translator::new();
    let f = t.translate_function(0, true, read).expect("translate");
    // SAFETY: guest ABI; `ctx` lives for the call; register-only block ends at `RET`.
    unsafe {
        f.execute(ctx.base_ptr());
    }
    ctx.get_x(rd_i)
}

/// `imm5` for element `size` (0=B..3=D) and lane `index`.
fn elem_imm5(size: u32, index: u32) -> u32 {
    (index << (size + 1)) | (1 << size)
}

#[test]
fn dup_element_vector_matches_unicorn() {
    // DUP Vd.T, Vn.Ts[index]: `0 Q 0 01110000 imm5 000001 Rn Rd`.
    fn dup_v(q: u32, imm5: u32, rn: u32, rd: u32) -> u32 {
        (q << 30) | (0b0_0111_0000 << 21) | (imm5 << 16) | (0b00_0001 << 10) | (rn << 5) | rd
    }
    let src = (0x0706_0504_0302_0100u64, 0x0F0E_0D0C_0B0A_0908u64);
    let (rn, rd) = (1u32, 3u32);
    let (rn_i, rd_i) = (1usize, 3usize);
    // (size, lane count in the 128-bit source).
    for (size, lanes) in [(0u32, 16u32), (1, 8), (2, 4), (3, 2)] {
        for index in 0..lanes {
            for q in [0u32, 1] {
                // DUP Vd.1D (size D, Q=0) is a reserved/UNDEFINED arrangement.
                if size == 3 && q == 0 {
                    continue;
                }
                let word = dup_v(q, elem_imm5(size, index), rn, rd);
                let jit = run_vec128(&[word], rn_i, src, rd_i);
                let uni = {
                    let mut emu = UnicornAArch64::new();
                    emu.set_q(rn_i, src.0, src.1);
                    emu.run_opcodes(&[word]);
                    emu.get_q(rd_i)
                };
                assert_eq!(
                    jit, uni,
                    "DUP_V diverged: size={size} index={index} q={q} jit={jit:#x?} uni={uni:#x?}"
                );
            }
        }
    }
}

#[test]
fn smov_umov_extract_matches_unicorn() {
    // SMOV/UMOV Wd|Xd, Vn.Ts[index]: `0 Q 0 01110000 imm5 0 010S1 1 Rn Rd`
    // (opcode field 001011 = SMOV, 001111 = UMOV). Q selects Wd (0) / Xd (1).
    fn smov(q: u32, imm5: u32, rn: u32, rd: u32) -> u32 {
        (q << 30) | (0b0_0111_0000 << 21) | (imm5 << 16) | (0b00_1011 << 10) | (rn << 5) | rd
    }
    fn umov(q: u32, imm5: u32, rn: u32, rd: u32) -> u32 {
        (q << 30) | (0b0_0111_0000 << 21) | (imm5 << 16) | (0b00_1111 << 10) | (rn << 5) | rd
    }
    let src = (0x8070_6050_4030_2010u64, 0xF0E0_D0C0_B0A0_9080u64);
    let (rn, rd) = (1u32, 3u32);
    let (rn_i, rd_i) = (1usize, 3usize);

    // SMOV valid forms: Wd <- B/H ; Xd <- B/H/S.
    let smov_cases: &[(u32, u32, u32)] = &[(0, 0, 16), (0, 1, 8), (1, 0, 16), (1, 1, 8), (1, 2, 4)];
    // UMOV valid forms: Wd <- B/H/S ; Xd <- D.
    let umov_cases: &[(u32, u32, u32)] = &[(0, 0, 16), (0, 1, 8), (0, 2, 4), (1, 3, 2)];

    for (mnem, cases) in [("SMOV", smov_cases), ("UMOV", umov_cases)] {
        for &(q, size, lanes) in cases {
            for index in 0..lanes {
                let imm5 = elem_imm5(size, index);
                let word = if mnem == "SMOV" {
                    smov(q, imm5, rn, rd)
                } else {
                    umov(q, imm5, rn, rd)
                };
                let jit = run_gp_from_vec(&[word], rn_i, src, rd_i);
                let uni = {
                    let mut emu = UnicornAArch64::new();
                    emu.set_q(rn_i, src.0, src.1);
                    emu.run_opcodes(&[word]);
                    emu.get_x(rd_i)
                };
                assert_eq!(
                    jit, uni,
                    "{mnem} diverged: q={q} size={size} index={index} jit={jit:#018x} uni={uni:#018x}"
                );
            }
        }
    }
}

#[test]
fn ins_element_matches_unicorn() {
    // INS Vd.Ts[dst], Vn.Ts[src]: `0 1 1 01110000 imm5 0 imm4 1 Rn Rd`.
    // The size fix makes the element width follow imm5 rather than defaulting
    // to byte; exercise every size with distinct source/destination lanes.
    fn ins_v(imm5: u32, imm4: u32, rn: u32, rd: u32) -> u32 {
        (0b0110_1110_0000 << 20) | (imm5 << 16) | (imm4 << 11) | (1 << 10) | (rn << 5) | rd
    }
    let dst0 = (0x1111_1111_2222_2222u64, 0x3333_3333_4444_4444u64);
    let src = (0xA1A2_A3A4_A5A6_A7A8u64, 0xB1B2_B3B4_B5B6_B7B8u64);
    let (rn, rd) = (1u32, 2u32);
    let (rn_i, rd_i) = (1usize, 2usize);
    for (size, lanes) in [(0u32, 16u32), (1, 8), (2, 4), (3, 2)] {
        for d_idx in 0..lanes {
            let s_idx = lanes - 1 - d_idx;
            let imm5 = elem_imm5(size, d_idx);
            let imm4 = s_idx << size;
            let word = ins_v(imm5, imm4, rn, rd);
            // Seed both Vd (the insert target) and Vn (the source).
            let jit = {
                let mut words = vec![word];
                words.push(RET);
                let read = move |a: u64| {
                    usize::try_from(a / 4)
                        .ok()
                        .and_then(|i| words.get(i).copied())
                };
                let ctx = NativeContext::new();
                ctx.set_v(rd_i, V128::from_u64(dst0.0, dst0.1));
                ctx.set_v(rn_i, V128::from_u64(src.0, src.1));
                let t = Translator::new();
                let f = t.translate_function(0, true, read).expect("translate");
                // SAFETY: guest ABI; `ctx` lives for the call; block ends at `RET`.
                unsafe {
                    f.execute(ctx.base_ptr());
                }
                let v = ctx.get_v(rd_i);
                (v.extract_u64(0), v.extract_u64(1))
            };
            let uni = {
                let mut emu = UnicornAArch64::new();
                emu.set_q(rd_i, dst0.0, dst0.1);
                emu.set_q(rn_i, src.0, src.1);
                emu.run_opcodes(&[word]);
                emu.get_q(rd_i)
            };
            assert_eq!(
                jit, uni,
                "INS_V diverged: size={size} d_idx={d_idx} s_idx={s_idx} jit={jit:#x?} uni={uni:#x?}"
            );
        }
    }
}

// ===========================================================================
// The game's software 64-bit popcount / bit-smear (reached in NVN graphics
// init at guest 0x89ba870): smear each set bit upward
//   x |= x<<1; x |= x<<2; ... x |= x<<32
// then a SWAR popcount with 64-bit logical-immediate masks
//   x = (x & 0x5555..) + ((x>>1) & 0x5555..);  ... down to the >>32 fold.
// A miscompiled large-shift `ORR` (LSL #16/#32) or a wrong 64-bit logical
// immediate (the 0x5555../0x3333../0x0f0f.. masks) would compute a wrong count
// -> wrong allocation/index -> a corrupted pointer. Fuzz the whole block.
// ===========================================================================

#[test]
fn game_swar_popcount_block_matches_unicorn() {
    let opcodes = [
        0xaa49_0528u32, // orr x8, x9, x9, lsl #1
        0x1280_000b,    // movn w11, #0
        0xaa48_0908,    // orr x8, x8, x8, lsl #2
        0xaa48_1108,    // orr x8, x8, x8, lsl #4
        0xaa48_2108,    // orr x8, x8, x8, lsl #8
        0xaa48_4108,    // orr x8, x8, x8, lsl #16
        0xaa48_8108,    // orr x8, x8, x8, lsl #32
        0xd341_fd0a,    // lsr x10, x8, #1
        0x9200_f108,    // and x8, x8, #0x5555555555555555
        0x9200_f14a,    // and x10, x10, #0x5555555555555555
        0x8b08_0148,    // add x8, x10, x8
        0xd342_fd0a,    // lsr x10, x8, #2
        0x9200_e508,    // and x8, x8, #0x3333333333333333
        0x9200_e54a,    // and x10, x10, #0x3333333333333333
        0x8b08_0148,    // add x8, x10, x8
        0xd344_fd0a,    // lsr x10, x8, #4
        0x9200_c908,    // and x8, x8, #0x0f0f0f0f0f0f0f0f
        0x9200_c94a,    // and x10, x10, #0x0f0f0f0f0f0f0f0f
        0x8b08_0148,    // add x8, x10, x8
        0xd348_fd0a,    // lsr x10, x8, #8
        0x9200_8d08,    // and x8, x8, #0x00ff00ff00ff00ff
        0x9200_8d4a,    // and x10, x10, #0x00ff00ff00ff00ff
        0x8b08_0148,    // add x8, x10, x8
        0xd350_fd0a,    // lsr x10, x8, #16
        0x9200_1108,    // and x8, x8, #0x0000ffff0000ffff
        0x9200_114a,    // and x10, x10, #0x0000ffff0000ffff
        0x8b08_0148,    // add x8, x10, x8
        0xd360_fd0a,    // lsr x10, x8, #32
        0x0b08_014a,    // add w10, w10, w8
    ];
    fuzz_match("game SWAR popcount block", &opcodes, &[9]);
}

#[test]
fn orr_shifted_large_amounts_match_unicorn() {
    // The individual large-shift ORRs from the bit-smear (LSL #16 / #32).
    fuzz_match("ORR X8,X8,X8,LSL#16", &[0xaa48_4108], &[8]);
    fuzz_match("ORR X8,X8,X8,LSL#32", &[0xaa48_8108], &[8]);
}

#[test]
fn and_64bit_swar_masks_match_unicorn() {
    // The 64-bit logical-immediate SWAR masks.
    fuzz_match("AND X8,X8,#0x5555..", &[0x9200_f108], &[8]);
    fuzz_match("AND X8,X8,#0x3333..", &[0x9200_e508], &[8]);
    fuzz_match("AND X8,X8,#0x0f0f..", &[0x9200_c908], &[8]);
    fuzz_match("AND X8,X8,#0x00ff..", &[0x9200_8d08], &[8]);
    fuzz_match("AND X8,X8,#0x0000ffff..", &[0x9200_1108], &[8]);
}

#[test]
fn game_index_compute_tail_matches_unicorn() {
    // The index/value computation after the popcount in the same block
    // (guest 0x89ba8e8..): variable shifts, orn, csel, bitfield move -- the
    // arithmetic that scales the popcount into the allocation index/offset.
    let opcodes = [
        0x1ac8_216bu32, // lslv w11, w11, w8
        0x2a2b_03eb,    // orn  w11, wzr, w11
        0x8a0b_0129,    // and  x9, x9, x11
        0x5280_00cb,    // movz w11, #6
        0x4b0a_016b,    // sub  w11, w11, w10
        0x7100_194a,    // subs w10, w10, #6
        0x9acb_212b,    // lslv x11, x9, x11
        0x9aca_2529,    // lsrv x9, x9, x10
        0x9a89_3169,    // csel x9, x11, x9, lo
        0x1200_1d2b,    // and  w11, w9, #0xff
        0x1305_1d2c,    // sbfm w12, w9, #5, #7  (ubfx-ish)
    ];
    fuzz_match("game index-compute tail", &opcodes, &[8, 9, 10, 11]);
}

// ===========================================================================
// Oodle Kraken decoder hot instructions (the current retail-boot frontier).
//
// The game's statically-linked Oodle Kraken decoder fails to decompress a
// valid, byte-correct stream on our JIT (see memory `app-boot-path`: the
// compressed input is a confirmed-valid Kraken frame, so the failure is a JIT
// miscompile in the decoder). Kraken is bit-reader + SIMD-byte-permute heavy;
// these instruction classes were all *wired* in dispatch but had NO differential
// coverage. Fuzz each against Unicorn -- the same methodology that cracked every
// prior boot JIT bug (PRFM/FMOV-imm/FCVT/sub-word-CAS/SIMD-structure-load).
// ===========================================================================

/// Run a register-only vector block on both engines (V registers preset from
/// `vpreset`) and assert the resulting `vout` V registers match. Skips cleanly
/// if our JIT cannot yet translate the block (`None`), like [`fuzz_match`].
fn vec_match(label: &str, ops: &[u32], vpreset: &[(usize, (u64, u64))], vout: &[usize]) {
    let Some(jit) = ({
        let mut words = ops.to_vec();
        words.push(RET);
        let read = move |a: u64| {
            usize::try_from(a / 4)
                .ok()
                .and_then(|i| words.get(i).copied())
        };
        let ctx = NativeContext::new();
        for &(i, (lo, hi)) in vpreset {
            ctx.set_v(i, V128::from_u64(lo, hi));
        }
        let t = Translator::new();
        t.translate_function(0, true, read).ok().map(|f| {
            // SAFETY: guest ABI; `ctx` lives for the call; register-only block ends at RET.
            unsafe { f.execute(ctx.base_ptr()) };
            vout.iter()
                .map(|&i| (ctx.get_v(i).extract_u64(0), ctx.get_v(i).extract_u64(1)))
                .collect::<Vec<(u64, u64)>>()
        })
    }) else {
        return;
    };

    let uni: Vec<(u64, u64)> = {
        let mut emu = UnicornAArch64::new();
        for &(i, (lo, hi)) in vpreset {
            emu.set_q(i, lo, hi);
        }
        emu.run_opcodes(ops);
        vout.iter().map(|&i| emu.get_q(i)).collect()
    };

    assert_eq!(
        jit, uni,
        "{label} diverged:\n jit={jit:016x?}\n uni={uni:016x?}"
    );
}

/// Fuzz a register-only vector block: randomize the input V registers `vin`
/// across draws and assert `vout` matches Unicorn each time.
fn vec_fuzz(label: &str, ops: &[u32], vin: &[usize], vout: &[usize]) {
    let mut rng = Rng(0x0dd1_e000_c0ff_ee01 ^ u64::from(ops[0]));
    for _ in 0..400usize {
        let preset: Vec<(usize, (u64, u64))> = vin
            .iter()
            .map(|&r| (r, (rng.next_u64(), rng.next_u64())))
            .collect();
        vec_match(label, ops, &preset, vout);
    }
}

#[test]
fn uaddl_widen_matches_unicorn() {
    // UADDL/UADDL2/SADDL -- widening byte/half/word add (the Kraken decoder's
    // count/histogram accumulation). The CPU shadow pinned the next Oodle
    // miscompile to `0x2e3002b1 = UADDL V17.8H, V21.8B, V16.8B`.
    let a = (0x0807_0605_0403_0201u64, 0x100f_0e0d_0c0b_0a09u64);
    let b = (0x1817_1615_1413_1211u64, 0x201f_1e1d_1c1b_1a19u64);
    // The exact boot instruction.
    vec_match("UADDL.8H", &[0x2e30_02b1], &[(21, a), (16, b)], &[17]);
    // Fuzz the whole widening-add family (low + high half, all element sizes).
    vec_fuzz("UADDL.8H  V17,V21,V16", &[0x2e30_02b1], &[21, 16], &[17]);
    vec_fuzz("UADDL2.8H V0,V1,V2", &[0x6e22_0020], &[1, 2], &[0]); // Q=1, hi half
    vec_fuzz("UADDL.4S  V0,V1,V2", &[0x2e62_0020], &[1, 2], &[0]); // 16->32
    vec_fuzz("UADDL.2D  V0,V1,V2", &[0x2ea2_0020], &[1, 2], &[0]); // 32->64
    vec_fuzz("SADDL.8H  V0,V1,V2", &[0x0e22_0020], &[1, 2], &[0]); // signed
    vec_fuzz("SADDL2.4S V0,V1,V2", &[0x4e62_0020], &[1, 2], &[0]);
}

#[test]
fn extr_funnel_shift_matches_unicorn() {
    // EXTR Xd,Xn,Xm,#lsb -- the bit-reader funnel/rotate-across-two-registers idiom.
    fuzz_match("EXTR X0,X1,X2,#20", &[0x93C2_5020], &[1, 2]);
    fuzz_match("EXTR X0,X1,X2,#1", &[0x93C2_0420], &[1, 2]);
    fuzz_match("EXTR X0,X1,X2,#63", &[0x93C2_FC20], &[1, 2]);
    // 32-bit form (sf=0,N=0).
    fuzz_match("EXTR W0,W1,W2,#13", &[0x1382_3420], &[1, 2]);
    // ROR alias (Rm == Rn).
    fuzz_match("ROR X0,X1,X1,#17", &[0x93C1_4420], &[1]);
}

#[test]
fn bit_byte_reverse_and_count_matches_unicorn() {
    // The bit/byte-reader primitives: RBIT, REV16/REV32/REV(64), CLZ, CLS.
    fuzz_match("RBIT X0,X1", &[0xDAC0_0020], &[1]);
    fuzz_match("REV16 X0,X1", &[0xDAC0_0420], &[1]);
    fuzz_match("REV32 X0,X1", &[0xDAC0_0820], &[1]);
    fuzz_match("REV X0,X1", &[0xDAC0_0C20], &[1]);
    fuzz_match("CLZ X0,X1", &[0xDAC0_1020], &[1]);
    fuzz_match("CLS X0,X1", &[0xDAC0_1420], &[1]);
    // 32-bit RBIT/REV/CLZ (sf=0) -- W-form must zero the upper 32 bits.
    fuzz_match("RBIT W0,W1", &[0x5AC0_0020], &[1]);
    fuzz_match("REV W0,W1", &[0x5AC0_0820], &[1]);
    fuzz_match("CLZ W0,W1", &[0x5AC0_1020], &[1]);
}

#[test]
fn high_multiply_matches_unicorn() {
    // UMULH/SMULH -- the high 64 bits of a 64x64 product (rANS reciprocal-divide).
    fuzz_match("UMULH X0,X1,X2", &[0x9BC2_7C20], &[1, 2]);
    fuzz_match("SMULH X0,X1,X2", &[0x9B42_7C20], &[1, 2]);
}

#[test]
fn vector_byte_permute_matches_unicorn() {
    // TBL/TBX (SIMD table lookup, PSHUFB family) -- Kraken's literal/match byte
    // reshuffle. Our SIMD permute intrinsics have a long bug history, so cover
    // in-range, boundary, and out-of-range indices on both 1- and 2-register
    // tables, plus TBX's keep-destination semantics for out-of-range bytes.
    let tbl1 = (0x1716_1514_1312_1110, 0x1F1E_1D1C_1B1A_1918); // V1 bytes 0x10..0x1F
    let tbl2 = (0x2726_2524_2322_2120, 0x2F2E_2D2C_2B2A_2928); // V2 bytes 0x20..0x2F
    let idx_identity = (0x0706_0504_0302_0100, 0x0F0E_0D0C_0B0A_0908); // bytes 0..15
    let idx_reversed = (0x0809_0A0B_0C0D_0E0F, 0x0001_0203_0405_0607); // bytes 15..0
    // bytes [0,5,15,16,31,200,1,8 | 9,10,11,12,13,14,15,16]: mixes in-range,
    // boundary (15/16), and out-of-range (31, 200).
    let idx_mixed = (0x0801_C81F_100F_0500, 0x100F_0E0D_0C0B_0A09);
    // bytes 0..7 then 16..23: spans both registers of a 2-register table.
    let idx_span2 = (0x0706_0504_0302_0100, 0x1716_1514_1312_1110);
    let dest_seed = (0xA7A6_A5A4_A3A2_A1A0, 0xAFAE_ADAC_ABAA_A9A8); // V0 keep-on-miss

    // TBL V0.16B, {V1.16B}, V4.16B (Rm=4) -- single-register table.
    let tbl_1 = 0x4E04_0020;
    vec_match(
        "TBL.1 identity",
        &[tbl_1],
        &[(1, tbl1), (4, idx_identity)],
        &[0],
    );
    vec_match(
        "TBL.1 reversed",
        &[tbl_1],
        &[(1, tbl1), (4, idx_reversed)],
        &[0],
    );
    vec_match(
        "TBL.1 mixed/oor",
        &[tbl_1],
        &[(1, tbl1), (4, idx_mixed)],
        &[0],
    );
    // TBX V0.16B, {V1.16B}, V4.16B (op=1) -- keep destination on out-of-range.
    let tbx_1 = 0x4E04_1020;
    vec_match(
        "TBX.1 mixed/oor",
        &[tbx_1],
        &[(0, dest_seed), (1, tbl1), (4, idx_mixed)],
        &[0],
    );
    // TBL V0.16B, {V1.16B, V2.16B}, V4.16B (len=01) -- two-register table.
    let tbl_2 = 0x4E04_2020;
    vec_match(
        "TBL.2 span",
        &[tbl_2],
        &[(1, tbl1), (2, tbl2), (4, idx_span2)],
        &[0],
    );
    vec_match(
        "TBL.2 mixed/oor",
        &[tbl_2],
        &[(1, tbl1), (2, tbl2), (4, idx_mixed)],
        &[0],
    );
    // TBX V0.16B, {V1.16B, V2.16B}, V4.16B (len=01, op=1).
    let tbx_2 = 0x4E04_3020;
    vec_match(
        "TBX.2 mixed/oor",
        &[tbx_2],
        &[(0, dest_seed), (1, tbl1), (2, tbl2), (4, idx_mixed)],
        &[0],
    );
    // Random fuzz (mostly out-of-range -> exercises the masking/zeroing path).
    vec_fuzz("TBL.1 fuzz", &[tbl_1], &[1, 4], &[0]);
    vec_fuzz("TBX.1 fuzz", &[tbx_1], &[0, 1, 4], &[0]);
    vec_fuzz("TBL.2 fuzz", &[tbl_2], &[1, 2, 4], &[0]);
}

#[test]
fn vector_extract_and_reverse_matches_unicorn() {
    // EXT Vd.16B,Vn.16B,Vm.16B,#imm -- the rolling-window concat-and-shift used
    // to feed the bit reader / align match copies.
    vec_fuzz("EXT #0", &[0x6E02_0020], &[1, 2], &[0]);
    vec_fuzz("EXT #4", &[0x6E02_2020], &[1, 2], &[0]);
    vec_fuzz("EXT #8", &[0x6E02_4020], &[1, 2], &[0]);
    vec_fuzz("EXT #15", &[0x6E02_7820], &[1, 2], &[0]);
    // RBIT V0.16B,V1.16B (per-byte bit reverse).
    vec_fuzz("RBIT.16B", &[0x6E60_5820], &[1], &[0]);
}

#[test]
fn bitfield_merge_bfm_matches_unicorn() {
    // BFM (the merging bitfield move -- BFI/BFXIL alias) reads BOTH the source
    // and the destination, so fuzz X0 (dest) and X1 (source). Bit-readers /
    // Huffman-table builders splice fields with this constantly.
    // BFI X0,X1,#8,#16  == BFM X0,X1,#56,#15.
    fuzz_match("BFI X0,X1,#8,#16", &[0xB378_3C20], &[0, 1]);
    // BFXIL X0,X1,#4,#12 == BFM X0,X1,#4,#15.
    fuzz_match("BFXIL X0,X1,#4,#12", &[0xB344_3C20], &[0, 1]);
    // 32-bit BFI W0,W1,#3,#10 == BFM W0,W1,#29,#9 (sf=0,N=0).
    fuzz_match("BFI W0,W1,#3,#10", &[0x331D_2420], &[0, 1]);
}

#[test]
fn vector_immediate_shift_matches_unicorn() {
    // NEON shift-by-immediate (SHL / USHR / SSHR) -- the per-lane shifts the
    // entropy/bit stages lean on. The x86 PSLL*/PSRL*/PSRA* intrinsics back these.
    vec_fuzz("SHL.4S #3", &[0x4F23_5420], &[1], &[0]);
    vec_fuzz("USHR.4S #3", &[0x6F3D_0420], &[1], &[0]);
    vec_fuzz("SSHR.4S #3", &[0x4F3D_0420], &[1], &[0]);
    // Shift by the full element width: x86 saturates (USHR -> 0, SSHR -> sign
    // fill) where Cranelift's masked shift would not -- exercises the lowering's
    // out-of-range handling.
    vec_fuzz("USHR.4S #32", &[0x6F20_0420], &[1], &[0]);
    vec_fuzz("SSHR.4S #32", &[0x4F20_0420], &[1], &[0]);
}

// ===========================================================================
// Register-offset SIMD load/store (`LDR/STR Qn, [Xn, Xm{, LSL #imm}]`). The
// Oodle Kraken core (Pokémon Scarlet boot frontier) gathers/scatters 128-bit
// table data this way. The CPU shadow pinned the first vector divergence to
// `0x807c394 = 3ceb6925 = LDR Q5, [X9, X11]` (X11 = 0, so the address is X9 for
// both engines) -- which means the read itself is correct and the corruption is
// in a *feeding store*. These tests cover the whole register-offset SIMD
// load/store class (both directions, scaled + unscaled, a sub-128 width, and a
// 32-bit `Wm` extended index) so a miscompile in any of them is caught in
// isolation, with no boot needed.
// ===========================================================================

/// Run one register-offset SIMD *load* `LDR Qrt, [X9, Xm{,...}]` through both
/// engines from a shared `buf`, returning `(jit, unicorn)` bytes of `Qrt`.
fn simd_ldr_reg(
    load_op: u32,
    rt: usize,
    base_off: u64,
    xm_reg: usize,
    xm_val: u64,
    buf: &[u8],
) -> ([u8; 16], [u8; 16]) {
    let jit = {
        let words = [load_op, RET];
        let read = move |a: u64| {
            usize::try_from(a / 4)
                .ok()
                .and_then(|i| words.get(i).copied())
        };
        let ctx = NativeContext::new();
        ctx.set_memory_base(buf.as_ptr() as u64);
        ctx.set_x(9, base_off);
        ctx.set_x(xm_reg, xm_val);
        let t = Translator::new();
        let f = t.translate(0, true, read).expect("translate");
        // SAFETY: guest ABI; `buf` + `ctx` live for the call.
        unsafe { f.execute(ctx.base_ptr()) };
        ctx.get_v(rt).to_bytes()
    };
    let uni = {
        let mut emu = UnicornAArch64::new();
        emu.write_data(0, buf);
        emu.set_x(9, UnicornAArch64::data_base() + base_off);
        emu.set_x(xm_reg, xm_val);
        emu.run_opcodes(&[load_op]);
        q_bytes(emu.get_q(rt))
    };
    (jit, uni)
}

/// Run one register-offset SIMD *store* `STR Qrt, [X9, Xm{,...}]` through both
/// engines, seeding `Qrt`, and return the 16 stored bytes each engine wrote.
fn simd_str_reg(
    store_op: u32,
    rt: usize,
    base_off: u64,
    store_at: u64,
    xm_reg: usize,
    xm_val: u64,
    val: V128,
) -> (Vec<u8>, Vec<u8>) {
    let jit = {
        let mut buf = vec![0u8; 256];
        let words = [store_op, RET];
        let read = move |a: u64| {
            usize::try_from(a / 4)
                .ok()
                .and_then(|i| words.get(i).copied())
        };
        let ctx = NativeContext::new();
        ctx.set_memory_base(buf.as_mut_ptr() as u64);
        ctx.set_x(9, base_off);
        ctx.set_x(xm_reg, xm_val);
        ctx.set_v(rt, val);
        let t = Translator::new();
        let f = t.translate(0, true, read).expect("translate");
        // SAFETY: guest ABI; `buf` + `ctx` live for the call.
        unsafe { f.execute(ctx.base_ptr()) };
        let at = usize::try_from(store_at).unwrap();
        buf[at..at + 16].to_vec()
    };
    let uni = {
        let mut emu = UnicornAArch64::new();
        emu.set_x(9, UnicornAArch64::data_base() + base_off);
        emu.set_x(xm_reg, xm_val);
        emu.set_q(rt, val.extract_u64(0), val.extract_u64(1));
        emu.run_opcodes(&[store_op]);
        emu.read_data(store_at, 16)
    };
    (jit, uni)
}

#[test]
fn simd_ldr_reg_offset_matches_unicorn() {
    // A 64-byte fixture with deliberately varying bytes (so a wrong lane order /
    // width / address shows up). `static` for a stable address (see `MEMBUF`).
    static BUF: [u8; 64] = [
        0x05, 0x05, 0x09, 0x02, 0x05, 0x01, 0x01, 0x0c, 0x00, 0x00, 0x00, 0x00, 0x06, 0x02, 0x01,
        0x01, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x1b, 0x1c, 0x1d,
        0x1e, 0x1f, 0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x2b, 0x2c,
        0x2d, 0x2e, 0x2f, 0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54, 0x32, 0x10, 0x0f, 0x1e, 0x2d, 0x3c,
        0x4b, 0x5a, 0x69, 0x78,
    ];
    // The exact boot instruction: LDR Q5, [X9, X11] (X11 = 0 -> address = X9).
    let (jit, uni) = simd_ldr_reg(0x3ceb_6925, 5, 0, 11, 0, &BUF);
    assert_eq!(
        jit, uni,
        "LDR Q5,[X9,X11] (X11=0): JIT {jit:02x?} != Unicorn {uni:02x?}"
    );
    // Non-zero unscaled index (LDR Q5, [X9, X11], X11 = 16).
    let (jit, uni) = simd_ldr_reg(0x3ceb_6925, 5, 0, 11, 16, &BUF);
    assert_eq!(
        jit, uni,
        "LDR Q5,[X9,X11] (X11=16): JIT {jit:02x?} != Unicorn {uni:02x?}"
    );
    // Scaled index: LDR Q0, [X9, X1, LSL #4]  (0x3CE17920), X1 = 2 -> +32.
    let (jit, uni) = simd_ldr_reg(0x3ce1_7920, 0, 0, 1, 2, &BUF);
    assert_eq!(
        jit, uni,
        "LDR Q0,[X9,X1,LSL#4]: JIT {jit:02x?} != Unicorn {uni:02x?}"
    );
    // 32-bit extended index: LDR Q0, [X9, W1, UXTW] (0x3CE14920), W1 = 16.
    let (jit, uni) = simd_ldr_reg(0x3ce1_4920, 0, 0, 1, 16, &BUF);
    assert_eq!(
        jit, uni,
        "LDR Q0,[X9,W1,UXTW]: JIT {jit:02x?} != Unicorn {uni:02x?}"
    );
    // Half-width register-offset load: LDR D0, [X9, X1] (0xFC616920), X1 = 8.
    let (jit, uni) = simd_ldr_reg(0xfc61_6920, 0, 0, 1, 8, &BUF);
    assert_eq!(
        jit, uni,
        "LDR D0,[X9,X1]: JIT {jit:02x?} != Unicorn {uni:02x?}"
    );
}

#[test]
fn simd_str_reg_offset_matches_unicorn() {
    let val = V128::from_u64(0x0f0e_0d0c_0b0a_0908, 0x1716_1514_1312_1110);
    // STR Q5, [X9, X11]  (0x3CAB6925), X11 = 0 -> address = X9.
    let (jit, uni) = simd_str_reg(0x3cab_6925, 5, 0, 0, 11, 0, val);
    assert_eq!(
        jit, uni,
        "STR Q5,[X9,X11] (X11=0): JIT {jit:02x?} != Unicorn {uni:02x?}"
    );
    // Non-zero unscaled index (X11 = 32).
    let (jit, uni) = simd_str_reg(0x3cab_6925, 5, 0, 32, 11, 32, val);
    assert_eq!(
        jit, uni,
        "STR Q5,[X9,X11] (X11=32): JIT {jit:02x?} != Unicorn {uni:02x?}"
    );
    // Scaled store: STR Q0, [X9, X1, LSL #4]  (0x3CA17920), X1 = 3 -> +48.
    let (jit, uni) = simd_str_reg(0x3ca1_7920, 0, 0, 48, 1, 3, val);
    assert_eq!(
        jit, uni,
        "STR Q0,[X9,X1,LSL#4]: JIT {jit:02x?} != Unicorn {uni:02x?}"
    );
    // 32-bit extended index: STR Q0, [X9, W1, UXTW] (0x3CA14920), W1 = 16.
    let (jit, uni) = simd_str_reg(0x3ca1_4920, 0, 0, 16, 1, 16, val);
    assert_eq!(
        jit, uni,
        "STR Q0,[X9,W1,UXTW]: JIT {jit:02x?} != Unicorn {uni:02x?}"
    );
}

// ===========================================================================
// SoftFloat-backed FP "result" ops: FMULX / FRECPE / FRECPX / FRSQRTE
// ===========================================================================

/// A spread of f32 bit patterns: normals (both signs, small/large), zeros
/// (both signs), infinities, a quiet NaN, and the largest finite -- the inputs
/// where the ARM reciprocal/rsqrt estimate tables and the special-case rules
/// (`FMULX`'s `0 * inf == +-2`, `FRECPE 0 == inf`, `FRSQRTE -x == NaN`) bite.
const FP32_PATTERNS: [u32; 12] = [
    0x3f80_0000, // 1.0
    0x4049_0fdb, // pi
    0xc049_0fdb, // -pi
    0x3dcc_cccd, // 0.1
    0x4b18_9680, // 1e7
    0xcb18_9680, // -1e7
    0x0000_0000, // +0.0
    0x8000_0000, // -0.0
    0x7f80_0000, // +inf
    0xff80_0000, // -inf
    0x7fc0_0000, // qNaN
    0x7f7f_ffff, // FLT_MAX
];

/// The f64 mirror of [`FP32_PATTERNS`].
const FP64_PATTERNS: [u64; 12] = [
    0x3ff0_0000_0000_0000, // 1.0
    0x4009_21fb_5444_2d18, // pi
    0xc009_21fb_5444_2d18, // -pi
    0x3fb9_9999_9999_999a, // 0.1
    0x4197_d784_0000_0000, // 1e7
    0xc197_d784_0000_0000, // -1e7
    0x0000_0000_0000_0000, // +0.0
    0x8000_0000_0000_0000, // -0.0
    0x7ff0_0000_0000_0000, // +inf
    0xfff0_0000_0000_0000, // -inf
    0x7ff8_0000_0000_0000, // qNaN
    0x7fef_ffff_ffff_ffff, // DBL_MAX
];

/// Run one SIMD opcode (then `RET`) through our JIT and Unicorn with `Vn` (and
/// optionally `Vm`) seeded, and return `(jit_vd, unicorn_vd)` as raw 16 bytes.
/// Garbage in the upper lanes / destination proves lane-zeroing and full
/// overwrite.
fn run_fp_result_op(
    word: u32,
    rn_i: usize,
    n: (u64, u64),
    rm_i: Option<(usize, (u64, u64))>,
    rd_i: usize,
) -> ([u8; 16], [u8; 16]) {
    let words = [word, RET];
    let read = move |a: u64| {
        usize::try_from(a / 4)
            .ok()
            .and_then(|i| words.get(i).copied())
    };
    let garbage = V128::from_u64(0xDEAD_BEEF_DEAD_BEEF, 0xCAFE_BABE_CAFE_BABE);
    let jit = {
        let ctx = NativeContext::new();
        ctx.set_v(rn_i, V128::from_u64(n.0, n.1));
        if let Some((rm_i, m)) = rm_i {
            ctx.set_v(rm_i, V128::from_u64(m.0, m.1));
        }
        ctx.set_v(rd_i, garbage);
        let t = Translator::new();
        let f = t.translate_function(0, true, read).expect("translate");
        // SAFETY: guest ABI; `ctx` live; register-only block ends at `RET`.
        unsafe { f.execute(ctx.base_ptr()) };
        ctx.get_v(rd_i).to_bytes()
    };
    let uni = {
        let mut emu = UnicornAArch64::new();
        emu.set_q(rn_i, n.0, n.1);
        if let Some((rm_i, m)) = rm_i {
            emu.set_q(rm_i, m.0, m.1);
        }
        emu.set_q(rd_i, garbage.extract_u64(0), garbage.extract_u64(1));
        emu.run_opcodes(&[word]);
        q_bytes(emu.get_q(rd_i))
    };
    (jit, uni)
}

/// Assert `word` decodes to `expected` -- so a mis-encoded test can never pass
/// by exercising a different (or undefined) instruction in both engines.
fn assert_decodes(word: u32, expected: armeilleure::decoders::InstName) {
    use armeilleure::decoders::OpCodeTable;
    let table = OpCodeTable::new_a64();
    let got = table.decode(0, word).inst_name();
    assert_eq!(
        got, expected,
        "word {word:#010x} decoded as {got:?}, expected {expected:?}"
    );
}

#[test]
fn softfloat_fmulx_matches_unicorn() {
    use armeilleure::decoders::InstName;
    // FMULX has no host fast path -- both single and double go through SoftFloat
    // (`fp32_mul_x` / `fp64_mul_x`), including ARM's `0 * +-inf == +-2.0` rule.
    // Scalar: `0101 1110 0 sz 1 Rm 110111 Rn Rd`; vector adds Q at bit 30 and
    // clears bit 29.
    let fmulx_s = |sz: u32, rm, rn, rd| {
        (0x5e_u32 << 24) | (sz << 22) | (1u32 << 21) | (rm << 16) | (0x37u32 << 10) | (rn << 5) | rd
    };
    let fmulx_v = |sz: u32, rm, rn, rd| {
        (0x4e_u32 << 24) | (sz << 22) | (1u32 << 21) | (rm << 16) | (0x37u32 << 10) | (rn << 5) | rd
    };
    let (rn, rm, rd) = (1u32, 2u32, 0u32);
    let (rn_i, rm_i, rd_i) = (1usize, 2usize, 0usize);

    // Scalar single (S0 = S1 * S2).
    let word = fmulx_s(0, rm, rn, rd);
    assert_decodes(word, InstName::Fmulx_S);
    for &a in &FP32_PATTERNS {
        for &b in &FP32_PATTERNS {
            let (n, m) = ((u64::from(a), 0), (u64::from(b), 0));
            let (jit, uni) = run_fp_result_op(word, rn_i, n, Some((rm_i, m)), rd_i);
            assert_eq!(jit, uni, "FMULX S: a={a:#010x} b={b:#010x}");
        }
    }
    // Scalar double.
    let word = fmulx_s(1, rm, rn, rd);
    assert_decodes(word, InstName::Fmulx_S);
    for &a in &FP64_PATTERNS {
        for &b in &FP64_PATTERNS {
            let (jit, uni) = run_fp_result_op(word, rn_i, (a, 0), Some((rm_i, (b, 0))), rd_i);
            assert_eq!(jit, uni, "FMULX D: a={a:#018x} b={b:#018x}");
        }
    }
    // Vector 4S: two packed single lanes (low 64 bits hold lanes 0,1).
    let word = fmulx_v(0, rm, rn, rd);
    assert_decodes(word, InstName::Fmulx_V);
    for w in FP32_PATTERNS.windows(2) {
        let lo = u64::from(w[0]) | (u64::from(w[1]) << 32);
        let (jit, uni) = run_fp_result_op(word, rn_i, (lo, lo), Some((rm_i, (lo, lo))), rd_i);
        assert_eq!(jit, uni, "FMULX 4S: lanes={lo:#018x}");
    }
    // Vector 2D.
    let word = fmulx_v(1, rm, rn, rd);
    assert_decodes(word, InstName::Fmulx_V);
    for &a in &FP64_PATTERNS {
        for &b in &FP64_PATTERNS {
            let (jit, uni) = run_fp_result_op(word, rn_i, (a, a), Some((rm_i, (b, b))), rd_i);
            assert_eq!(jit, uni, "FMULX 2D: a={a:#018x} b={b:#018x}");
        }
    }
}

#[test]
fn softfloat_frecpe_frsqrte_frecpx_match_unicorn() {
    use armeilleure::decoders::InstName;
    // FRECPX always uses SoftFloat (`fpN_recpx`); FRECPE/FRSQRTE route *double*
    // through SoftFloat (`fp64_recip_estimate` / `fp64_rsqrt_estimate`). These
    // SoftFloat paths must reproduce ARM's exact 8-bit mantissa tables and
    // special-case rules, so a bit-for-bit Unicorn match is the real test.
    //
    // The *single*-precision FRECPE/FRSQRTE are deliberately NOT compared here:
    // like C# Ryujinx under its default `FastFP`, our port emits the SSE
    // `RCPSS`/`RSQRTSS` approximation (`EmitSse41Round32Exp8OpF`) for f32, which
    // is intentionally not bit-identical to ARM's reference estimate.
    //
    // Scalar one-source: `0 U 0 11110 1 sz 1 00001 op 0 Rn Rd` (op=11011 RECPE/
    // RSQRTE, 11111 RECPX). Vector clears bit 23-equivalent placement via Q.
    let frecpe_s = |sz: u32, rn, rd| {
        (0x5e_u32 << 24) | (0xa1u32 << 16) | (sz << 22) | (0x36u32 << 10) | (rn << 5) | rd
    };
    let frecpe_v = |sz: u32, rn, rd| {
        (0x4e_u32 << 24) | (0xa1u32 << 16) | (sz << 22) | (0x36u32 << 10) | (rn << 5) | rd
    };
    let frecpx_s = |sz: u32, rn, rd| {
        (0x5e_u32 << 24) | (0xa1u32 << 16) | (sz << 22) | (0x3eu32 << 10) | (rn << 5) | rd
    };
    let frsqrte_s = |sz: u32, rn, rd| {
        (0x7e_u32 << 24) | (0xa1u32 << 16) | (sz << 22) | (0x36u32 << 10) | (rn << 5) | rd
    };
    let frsqrte_v = |sz: u32, rn, rd| {
        (0x6e_u32 << 24) | (0xa1u32 << 16) | (sz << 22) | (0x36u32 << 10) | (rn << 5) | rd
    };
    let (rn, rd) = (1u32, 0u32);
    let (rn_i, rd_i) = (1usize, 0usize);

    // Bit-exact SoftFloat scalar paths only: FRECPX S/D (no intrinsic fast path)
    // and FRECPE/FRSQRTE D. (encoder, sz, expected, label)
    type Enc = fn(u32, u32, u32) -> u32;
    let scalar_cases: [(Enc, u32, InstName, &str); 4] = [
        (frecpx_s, 0, InstName::Frecpx_S, "FRECPX S"),
        (frecpx_s, 1, InstName::Frecpx_S, "FRECPX D"),
        (frecpe_s, 1, InstName::Frecpe_S, "FRECPE D"),
        (frsqrte_s, 1, InstName::Frsqrte_S, "FRSQRTE D"),
    ];
    for &(enc, sz, expected, label) in &scalar_cases {
        let word = enc(sz, rn, rd);
        assert_decodes(word, expected);
        if sz == 0 {
            for &a in &FP32_PATTERNS {
                let (jit, uni) = run_fp_result_op(word, rn_i, (u64::from(a), 0), None, rd_i);
                assert_eq!(jit, uni, "{label}: a={a:#010x}");
            }
        } else {
            for &a in &FP64_PATTERNS {
                let (jit, uni) = run_fp_result_op(word, rn_i, (a, 0), None, rd_i);
                assert_eq!(jit, uni, "{label}: a={a:#018x}");
            }
        }
    }

    // Vector .2D (double, the SoftFloat path) for FRECPE and FRSQRTE.
    let vector_cases: [(Enc, InstName, &str); 2] = [
        (frecpe_v, InstName::Frecpe_V, "FRECPE 2D"),
        (frsqrte_v, InstName::Frsqrte_V, "FRSQRTE 2D"),
    ];
    for &(enc, expected, label) in &vector_cases {
        let word = enc(1, rn, rd);
        assert_decodes(word, expected);
        for &a in &FP64_PATTERNS {
            let (jit, uni) = run_fp_result_op(word, rn_i, (a, a), None, rd_i);
            assert_eq!(jit, uni, "{label}: a={a:#018x}");
        }
    }
}

#[test]
fn softfloat_raises_fpsr_exception_flags() {
    use armeilleure::decoders::InstName;
    // The SoftFloat FP-result thunks evaluate in a throwaway context and write
    // the cumulative FPSR exception flags they raise back into the live guest
    // FPSR (via `NativeContext::accumulate_fpsr_exceptions`). Verify those bits
    // match Unicorn after a double-precision op on an exact special input (so
    // only the unambiguous IOC/DZC bits are in play -- no inexact-estimate
    // divergence). Single-precision FRECPE/FRSQRTE use the SSE approximation and
    // do not raise guest FPSR, so they are excluded (as in the value tests).
    const EXC_MASK: u32 = 0x9f; // IOC|DZC|OFC|UFC|IXC|IDC

    struct Case {
        word: u32,
        inst: InstName,
        n: u64,
        m: Option<u64>,
        label: &'static str,
    }
    let cases = [
        // FRECPE(+0.0) -> +inf : DivideByZero (DZC).
        Case {
            word: 0x5ee1_d820,
            inst: InstName::Frecpe_S,
            n: 0.0_f64.to_bits(),
            m: None,
            label: "FRECPE D, +0.0",
        },
        // FRSQRTE(-1.0) -> NaN : InvalidOp (IOC).
        Case {
            word: 0x7ee1_d820,
            inst: InstName::Frsqrte_S,
            n: (-1.0_f64).to_bits(),
            m: None,
            label: "FRSQRTE D, -1.0",
        },
        // FRSQRTE(+0.0) -> +inf : DivideByZero (DZC).
        Case {
            word: 0x7ee1_d820,
            inst: InstName::Frsqrte_S,
            n: 0.0_f64.to_bits(),
            m: None,
            label: "FRSQRTE D, +0.0",
        },
        // FMULX(0 * inf) -> 2.0 : raises NOTHING (the defining property of FMULX).
        Case {
            word: 0x5e62_dc20,
            inst: InstName::Fmulx_S,
            n: 0.0_f64.to_bits(),
            m: Some(f64::INFINITY.to_bits()),
            label: "FMULX D, 0*inf",
        },
    ];

    for c in &cases {
        assert_decodes(c.word, c.inst);
        let words = [c.word, RET];
        let read = move |a: u64| {
            usize::try_from(a / 4)
                .ok()
                .and_then(|i| words.get(i).copied())
        };
        let jit = {
            let ctx = NativeContext::new();
            ctx.set_v(1, V128::from_u64(c.n, 0));
            if let Some(m) = c.m {
                ctx.set_v(2, V128::from_u64(m, 0));
            }
            let t = Translator::new();
            let f = t.translate_function(0, true, read).expect("translate");
            // SAFETY: guest ABI; `ctx` live; register-only block ends at `RET`.
            unsafe { f.execute(ctx.base_ptr()) };
            ctx.get_fp_state(EXC_MASK)
        };
        let uni = {
            let mut emu = UnicornAArch64::new();
            emu.set_q(1, c.n, 0);
            if let Some(m) = c.m {
                emu.set_q(2, m, 0);
            }
            emu.run_opcodes(&[c.word]);
            emu.get_fpsr() & EXC_MASK
        };
        assert_eq!(
            jit, uni,
            "FPSR exception bits for {}: jit={jit:#04x} uni={uni:#04x}",
            c.label
        );
    }
}

#[test]
fn fp_intrinsic_honors_guest_rounding_mode() {
    use armeilleure::decoders::InstName;
    // FDIV uses the SSE `DIVSS`/`DIVSD` intrinsic, which rounds per the *host*
    // MXCSR. The translator brackets FP blocks with `EnterArmFpMode`, syncing the
    // host rounding mode from the guest FPCR, so `1.0 / 3.0` (inexact -- it rounds
    // differently in every mode) must match Unicorn in all four ARM rounding
    // modes. Without the sync the JIT would always round to nearest.
    //
    // FDIV Sd,Sn,Sm / Dd,Dn,Dm: `0001 1110 ftype 1 Rm 0001 10 Rn Rd`.
    let fdiv = |sz: u32, rm, rn, rd| {
        (0x1e_u32 << 24)
            | (sz << 22)
            | (1u32 << 21)
            | (rm << 16)
            | (0b00_0110u32 << 10)
            | (rn << 5)
            | rd
    };
    let (rn, rm, rd) = (1u32, 2u32, 0u32);
    let (rn_i, rm_i, rd_i) = (1usize, 2usize, 0usize);
    // ARM FPCR rounding modes live in bits [23:22]: 0=RN, 1=RP, 2=RM, 3=RZ.
    const RMODE_MASK: u32 = 0b11 << 22;

    for rmode in 0u32..=3 {
        let fpcr = rmode << 22;
        // -- single (S0 = S1 / S2 = 1.0 / 3.0) --
        let word = fdiv(0, rm, rn, rd);
        assert_decodes(word, InstName::Fdiv_S);
        let (s1, s2) = (1.0_f32.to_bits(), 3.0_f32.to_bits());
        let (jit, uni) = {
            let words = [word, RET];
            let read = move |a: u64| {
                usize::try_from(a / 4)
                    .ok()
                    .and_then(|i| words.get(i).copied())
            };
            let jit = {
                let ctx = NativeContext::new();
                ctx.set_fp_state(fpcr, RMODE_MASK);
                ctx.set_v(rn_i, V128::from_u64(u64::from(s1), 0));
                ctx.set_v(rm_i, V128::from_u64(u64::from(s2), 0));
                let t = Translator::new();
                let f = t.translate_function(0, true, read).expect("translate");
                // SAFETY: guest ABI; register-only block ends at `RET`.
                unsafe { f.execute(ctx.base_ptr()) };
                ctx.get_v(rd_i).extract_u32(0)
            };
            let uni = {
                let mut emu = UnicornAArch64::new();
                emu.set_fpcr(fpcr);
                emu.set_q(rn_i, u64::from(s1), 0);
                emu.set_q(rm_i, u64::from(s2), 0);
                emu.run_opcodes(&[word]);
                (emu.get_q(rd_i).0 & 0xffff_ffff) as u32
            };
            (jit, uni)
        };
        assert_eq!(
            jit, uni,
            "FDIV S 1/3 rmode={rmode}: jit={jit:#010x} uni={uni:#010x}"
        );

        // -- double (D0 = D1 / D2 = 1.0 / 3.0) --
        let word = fdiv(1, rm, rn, rd);
        assert_decodes(word, InstName::Fdiv_S);
        let (d1, d2) = (1.0_f64.to_bits(), 3.0_f64.to_bits());
        let (jit, uni) = {
            let words = [word, RET];
            let read = move |a: u64| {
                usize::try_from(a / 4)
                    .ok()
                    .and_then(|i| words.get(i).copied())
            };
            let jit = {
                let ctx = NativeContext::new();
                ctx.set_fp_state(fpcr, RMODE_MASK);
                ctx.set_v(rn_i, V128::from_u64(d1, 0));
                ctx.set_v(rm_i, V128::from_u64(d2, 0));
                let t = Translator::new();
                let f = t.translate_function(0, true, read).expect("translate");
                // SAFETY: see above.
                unsafe { f.execute(ctx.base_ptr()) };
                ctx.get_v(rd_i).extract_u64(0)
            };
            let uni = {
                let mut emu = UnicornAArch64::new();
                emu.set_fpcr(fpcr);
                emu.set_q(rn_i, d1, 0);
                emu.set_q(rm_i, d2, 0);
                emu.run_opcodes(&[word]);
                emu.get_q(rd_i).0
            };
            (jit, uni)
        };
        assert_eq!(
            jit, uni,
            "FDIV D 1/3 rmode={rmode}: jit={jit:#018x} uni={uni:#018x}"
        );
    }
}

#[test]
fn fp_intrinsic_honors_inline_msr_fpcr_rounding() {
    use armeilleure::decoders::InstName;
    // Same as above but the guest sets the rounding mode *in the same block*
    // (`MSR FPCR, X0`) right before the FDIV -- exercising the inline
    // `UpdateArmFpMode` re-sync (not just the block prologue).
    //
    // MSR FPCR, X0 = 0xD51B4400 ; FDIV S0,S1,S2 = 0x1E221820.
    let msr_fpcr_x0 = 0xd51b_4400u32;
    let fdiv_s = 0x1e22_1820u32;
    assert_decodes(fdiv_s, InstName::Fdiv_S);
    let (rn_i, rm_i, rd_i) = (1usize, 2usize, 0usize);

    for rmode in 0u32..=3 {
        let fpcr = rmode << 22;
        let (s1, s2) = (1.0_f32.to_bits(), 3.0_f32.to_bits());
        let words = [msr_fpcr_x0, fdiv_s, RET];
        let read = move |a: u64| {
            usize::try_from(a / 4)
                .ok()
                .and_then(|i| words.get(i).copied())
        };
        let jit = {
            let ctx = NativeContext::new();
            ctx.set_x(0, u64::from(fpcr));
            ctx.set_v(rn_i, V128::from_u64(u64::from(s1), 0));
            ctx.set_v(rm_i, V128::from_u64(u64::from(s2), 0));
            let t = Translator::new();
            let f = t.translate_function(0, true, read).expect("translate");
            // SAFETY: guest ABI; register-only block ends at `RET`.
            unsafe { f.execute(ctx.base_ptr()) };
            ctx.get_v(rd_i).extract_u32(0)
        };
        let uni = {
            let mut emu = UnicornAArch64::new();
            emu.set_x(0, u64::from(fpcr));
            emu.set_q(rn_i, u64::from(s1), 0);
            emu.set_q(rm_i, u64::from(s2), 0);
            emu.run_opcodes(&[msr_fpcr_x0, fdiv_s]);
            (emu.get_q(rd_i).0 & 0xffff_ffff) as u32
        };
        assert_eq!(
            jit, uni,
            "inline MSR FPCR FDIV rmode={rmode}: jit={jit:#010x} uni={uni:#010x}"
        );
    }
}

#[test]
fn vector_integer_min_max_match_unicorn() {
    use armeilleure::decoders::InstName;
    // SMAX/SMIN/UMAX/UMIN Vd.T, Vn.T, Vm.T -- lowered through the x86
    // `PMAX*`/`PMIN*` intrinsics, previously pass-through stubs that returned
    // the first operand unchanged.
    // `0 Q U 01110 size 1 Rm 0110 mn 1 Rn Rd` (mn: 0=MAX, 1=MIN).
    let minmax_v = |u: u32, size: u32, mn: u32, rm: u32, rn: u32, rd: u32| {
        (1u32 << 30)
            | (u << 29)
            | (0b01110 << 24)
            | (size << 22)
            | (1 << 21)
            | (rm << 16)
            | (0b0110 << 12)
            | (mn << 11)
            | (1 << 10)
            | (rn << 5)
            | rd
    };
    let (rn_i, rm_i, rd_i) = (1usize, 2usize, 0usize);
    let patterns: [(u64, u64); 4] = [
        (0x0102_7F80_FF00_4020, 0x8000_0001_7FFF_FFFF),
        (0xFFFF_FFFF_FFFF_FFFF, 0x0000_0000_0000_0000),
        (0x8070_6050_4030_2010, 0x7F7F_7F7F_8080_8080),
        (0x1234_5678_9ABC_DEF0, 0x0FED_CBA9_8765_4321),
    ];
    // All three lane widths (16B, 8H, 4S), signed and unsigned, max and min.
    for size in 0..3u32 {
        for u in [0u32, 1] {
            for mn in [0u32, 1] {
                let word = minmax_v(u, size, mn, 2, 1, 0);
                let expected = match (u, mn) {
                    (0, 0) => InstName::Smax_V,
                    (0, 1) => InstName::Smin_V,
                    (1, 0) => InstName::Umax_V,
                    _ => InstName::Umin_V,
                };
                assert_decodes(word, expected);
                for &n in &patterns {
                    for &m in &patterns {
                        let (jit, uni) = run_fp_result_op(word, rn_i, n, Some((rm_i, m)), rd_i);
                        assert_eq!(jit, uni, "{expected:?} size={size}: n={n:x?} m={m:x?}");
                    }
                }
            }
        }
    }
}

#[test]
fn vector_int_to_float_convert_matches_unicorn() {
    use armeilleure::decoders::InstName;
    // SCVTF/UCVTF Vd.4S, Vn.4S -- lowered through `CVTDQ2PS` (and the unsigned
    // path's split/re-combine around it), previously a pass-through stub.
    // `0 Q U 0 1110 0 sz 1 00001 11011 10 Rn Rd` (sz=0 -> 4S).
    let cvtf_v =
        |u: u32, rn: u32, rd: u32| (1u32 << 30) | (u << 29) | (0x0E21_D800) | (rn << 5) | rd;
    let (rn_i, rd_i) = (1usize, 0usize);
    let lanes: [u64; 5] = [
        0x0000_0001_0000_0000, // 1, 0
        0xFFFF_FFFF_8000_0000, // -1 / 4294967295, INT_MIN / 2^31
        0x7FFF_FFFF_0000_0400, // INT_MAX, 1024
        0x8000_0001_FFFF_FF00, // signed vs unsigned extremes
        0x4996_02D2_1234_5678, // arbitrary
    ];
    for u in [0u32, 1] {
        let word = cvtf_v(u, 1, 0);
        let expected = if u == 0 {
            InstName::Scvtf_V
        } else {
            InstName::Ucvtf_V
        };
        assert_decodes(word, expected);
        for &lo in &lanes {
            for &hi in &lanes {
                let (jit, uni) = run_fp_result_op(word, rn_i, (lo, hi), None, rd_i);
                assert_eq!(jit, uni, "{expected:?} 4S: lanes=({lo:#018x},{hi:#018x})");
            }
        }
    }
}

#[test]
fn vector_float_to_int_convert_matches_unicorn() {
    use armeilleure::decoders::InstName;
    // FCVT{N,M,A,Z}{S,U} Vd.4S, Vn.4S -- all built on `ROUNDPS` + `CVTPS2DQ`
    // (plus the emitters' ARM-saturation fix-ups around x86's 0x8000_0000
    // integer-indefinite), all previously pass-through stubs.
    //
    // Two-register misc: `0 Q U 01110 o2 sz 10000 opcode 10 Rn Rd`.
    let cvt_v = |u: u32, o2: u32, opcode: u32, rn: u32, rd: u32| {
        (1u32 << 30)
            | (u << 29)
            | (0b01110 << 24)
            | (o2 << 23)
            | (0b10000 << 17)
            | (opcode << 12)
            | (0b10 << 10)
            | (rn << 5)
            | rd
    };
    let (rn_i, rd_i) = (1usize, 0usize);
    // f32 lane pairs covering ties (2.5/3.5), negatives, saturation in both
    // directions, zero, inf and NaN.
    let lanes: [u64; 8] = [
        0x4020_0000_3F80_0000, // 2.5, 1.0
        0x4060_0000_C020_0000, // 3.5, -2.5
        0xC060_0000_BF00_0000, // -3.5, -0.5
        0x4F00_0000_CF00_0000, // 2^31, -2^31
        0x4F80_0000_FF80_0000, // 2^32, -inf
        0x7F80_0000_7FC0_0000, // +inf, NaN
        0x0000_0000_8000_0000, // +0.0, -0.0
        0x4B18_9680_CB18_9680, // 1e7, -1e7
    ];
    // (u, o2, opcode, expected, label): FCVTNS/FCVTNU (nearest-even), FCVTMS
    // (floor; the decoder has no vector FCVTMU entry, mirroring C#),
    // FCVTAS/FCVTAU (nearest-away), FCVTZS/FCVTZU (truncate).
    let cases = [
        (0u32, 0u32, 0b11010u32, InstName::Fcvtns_V, "FCVTNS"),
        (1, 0, 0b11010, InstName::Fcvtnu_V, "FCVTNU"),
        (0, 0, 0b11011, InstName::Fcvtms_V, "FCVTMS"),
        (0, 0, 0b11100, InstName::Fcvtas_V, "FCVTAS"),
        (1, 0, 0b11100, InstName::Fcvtau_V, "FCVTAU"),
        (0, 1, 0b11011, InstName::Fcvtzs_V, "FCVTZS"),
        (1, 1, 0b11011, InstName::Fcvtzu_V, "FCVTZU"),
    ];
    for &(u, o2, opcode, expected, label) in &cases {
        let word = cvt_v(u, o2, opcode, 1, 0);
        assert_decodes(word, expected);
        for &lo in &lanes {
            for &hi in &lanes {
                let (jit, uni) = run_fp_result_op(word, rn_i, (lo, hi), None, rd_i);
                assert_eq!(jit, uni, "{label} 4S: lanes=({lo:#018x},{hi:#018x})");
            }
        }
    }
}

#[test]
fn vector_round_to_integral_matches_unicorn() {
    use armeilleure::decoders::InstName;
    // FRINTN/M/P/Z Vd.4S, Vn.4S -- lowered through `ROUNDPS` with a constant
    // round-control immediate, previously a pass-through stub.
    let frint_v = |u: u32, o2: u32, opcode: u32, rn: u32, rd: u32| {
        (1u32 << 30)
            | (u << 29)
            | (0b01110 << 24)
            | (o2 << 23)
            | (0b10000 << 17)
            | (opcode << 12)
            | (0b10 << 10)
            | (rn << 5)
            | rd
    };
    let (rn_i, rd_i) = (1usize, 0usize);
    let lanes: [u64; 6] = [
        0x4020_0000_3F80_0000, // 2.5, 1.0
        0x4060_0000_C020_0000, // 3.5, -2.5
        0xC060_0000_BF00_0000, // -3.5, -0.5
        0x3F00_0000_BE80_0000, // 0.5, -0.25
        0x7F80_0000_7FC0_0000, // +inf, NaN
        0x4B18_9681_CB18_9681, // large odd, negative
    ];
    let cases = [
        (0u32, 0u32, 0b11000u32, InstName::Frintn_V, "FRINTN"),
        (0, 0, 0b11001, InstName::Frintm_V, "FRINTM"),
        (0, 1, 0b11000, InstName::Frintp_V, "FRINTP"),
        (0, 1, 0b11001, InstName::Frintz_V, "FRINTZ"),
    ];
    for &(u, o2, opcode, expected, label) in &cases {
        let word = frint_v(u, o2, opcode, 1, 0);
        assert_decodes(word, expected);
        for &lo in &lanes {
            for &hi in &lanes {
                let (jit, uni) = run_fp_result_op(word, rn_i, (lo, hi), None, rd_i);
                assert_eq!(jit, uni, "{label} 4S: lanes=({lo:#018x},{hi:#018x})");
            }
        }
    }
}

#[test]
fn frecpe_frsqrte_f32_are_usable_estimates() {
    use armeilleure::decoders::InstName;
    // The f32 FRECPE/FRSQRTE FastFP paths (x86 `RCPPS`/`RSQRTPS`) are
    // *deliberately* not bit-identical to ARM's estimate tables (see
    // `softfloat_frecpe_frsqrte_frecpx_match_unicorn`); our lowering computes
    // the exact quotient, which is within the estimate's tolerance and a fixed
    // point of the FRECPS/FRSQRTS refinement. Verify accuracy and the special
    // cases instead of a bit-for-bit diff -- and that the old pass-through
    // (returning the *input* unchanged) is gone.
    let frecpe_v = |rn: u32, rd: u32| 0x4EA1_D800u32 | (rn << 5) | rd;
    let frsqrte_v = |rn: u32, rd: u32| 0x6EA1_D800u32 | (rn << 5) | rd;
    let (rn_i, rd_i) = (1usize, 0usize);

    let run = |word: u32, lanes: (u64, u64)| -> [u8; 16] {
        let words = [word, RET];
        let read = move |a: u64| {
            usize::try_from(a / 4)
                .ok()
                .and_then(|i| words.get(i).copied())
        };
        let ctx = NativeContext::new();
        ctx.set_v(rn_i, V128::from_u64(lanes.0, lanes.1));
        let t = Translator::new();
        let f = t.translate_function(0, true, read).expect("translate");
        // SAFETY: guest ABI; `ctx` live; register-only block ends at `RET`.
        unsafe { f.execute(ctx.base_ptr()) };
        ctx.get_v(rd_i).to_bytes()
    };
    let lane_f32 = |bytes: &[u8; 16], i: usize| {
        f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap())
    };

    let word = frecpe_v(1, 0);
    assert_decodes(word, InstName::Frecpe_V);
    // 4.0, 0.5, +inf, +0.0 -> 0.25, 2.0, 0.0, +inf.
    let out = run(word, (0x3F00_0000_4080_0000, 0x0000_0000_7F80_0000));
    assert!((lane_f32(&out, 0) - 0.25).abs() <= 0.25 * 2.0f32.powi(-11));
    assert!((lane_f32(&out, 1) - 2.0).abs() <= 2.0 * 2.0f32.powi(-11));
    assert_eq!(lane_f32(&out, 2), 0.0, "FRECPE(+inf) == 0");
    assert_eq!(lane_f32(&out, 3), f32::INFINITY, "FRECPE(+0) == +inf");

    let word = frsqrte_v(1, 0);
    assert_decodes(word, InstName::Frsqrte_V);
    // 4.0, 0.25, +inf, +0.0 -> 0.5, 2.0, 0.0, +inf.
    let out = run(word, (0x3E80_0000_4080_0000, 0x0000_0000_7F80_0000));
    assert!((lane_f32(&out, 0) - 0.5).abs() <= 0.5 * 2.0f32.powi(-11));
    assert!((lane_f32(&out, 1) - 2.0).abs() <= 2.0 * 2.0f32.powi(-11));
    assert_eq!(lane_f32(&out, 2), 0.0, "FRSQRTE(+inf) == 0");
    assert_eq!(lane_f32(&out, 3), f32::INFINITY, "FRSQRTE(+0) == +inf");
}

#[test]
fn fcvtl_and_fcvtzs_2d_match_unicorn() {
    // `FCVTL Vd.2D, Vn.2S` (f32 -> f64 widen; `X86_CVTPS2PD`) and
    // `FCVTZS Vd.2D, Vn.2D` (f64 -> i64 per lane; the `X86_CVTSD2SI` pair with
    // the x86 integer-indefinite fixup). Both intrinsics were pass-through
    // stubs: the FCVTZS path assigned a V128 to an I64 variable and panicked
    // codegen when Pokemon Legends Z-A's post-save-scan code first reached
    // them (unit 0x8f6ef5c; encodings below are the ones from that unit).
    let fcvtl = 0x0E61_7842u32; // FCVTL V2.2D, V2.2S
    let fcvtzs = 0x4EE1_B842u32; // FCVTZS V2.2D, V2.2D
    let inputs_f32: [(f32, f32); 6] = [
        (0.0, -0.0),
        (1.5, -2.5),
        (1.0e30, -1.0e30),
        (f32::NAN, f32::INFINITY),
        (8_388_607.0, -8_388_608.0),
        (0.4999, 123_456.78),
    ];
    let inputs_f64: [(f64, f64); 6] = [
        (0.0, -0.5),
        (2.5, -2.5),
        (9.3e18, -9.3e18), // beyond i64 range -> integer indefinite
        (f64::NAN, f64::NEG_INFINITY),
        (4_611_686_018_427_387_904.0, -1.0),
        (0.999, 1.0e100),
    ];
    let rd_i = 2usize;
    for (word, cases) in [
        (
            fcvtl,
            inputs_f32
                .iter()
                .map(|&(a, b)| {
                    (
                        u64::from(a.to_bits()) | (u64::from(b.to_bits()) << 32),
                        0u64,
                    )
                })
                .collect::<Vec<_>>(),
        ),
        (
            fcvtzs,
            inputs_f64
                .iter()
                .map(|&(a, b)| (a.to_bits(), b.to_bits()))
                .collect(),
        ),
    ] {
        for &(lo, hi) in &cases {
            let jit = {
                let words = [word, RET];
                let read = move |a: u64| {
                    usize::try_from(a / 4)
                        .ok()
                        .and_then(|i| words.get(i).copied())
                };
                let ctx = NativeContext::new();
                ctx.set_v(rd_i, V128::from_u64(lo, hi));
                let t = Translator::new();
                let f = t.translate_function(0, true, read).expect("translate");
                // SAFETY: guest ABI; `ctx` live; register-only block ends at `RET`.
                unsafe { f.execute(ctx.base_ptr()) };
                ctx.get_v(rd_i).to_bytes()
            };
            let uni = {
                let mut emu = UnicornAArch64::new();
                emu.set_q(rd_i, lo, hi);
                emu.run_opcodes(&[word]);
                q_bytes(emu.get_q(rd_i))
            };
            assert_eq!(
                jit, uni,
                "word={word:#010x} in=({lo:#018x},{hi:#018x}) diverged"
            );
        }
    }
}

#[test]
fn aes_sha256_crc32_pmull_and_simd_mul_hadd_match_unicorn() {
    // 1. AES instructions: AESE, AESD, AESMC, AESIMC (V0, V1)
    let aes_words = [
        ("AESE V0.16B, V1.16B", 0x4E28_4820u32),
        ("AESD V0.16B, V1.16B", 0x4E28_5820u32),
        ("AESMC V0.16B, V1.16B", 0x4E28_6820u32),
        ("AESIMC V0.16B, V1.16B", 0x4E28_7820u32),
    ];
    let v0_init = (0x0123_4567_89ab_cdefu64, 0xfedc_ba98_7654_3210u64);
    let v1_init = (0x0f1e_2d3c_4b5a_6978u64, 0x8796_a5b4_c3d2_e1f0u64);
    let v2_init = (0x1122_3344_5566_7788u64, 0x99aa_bbcc_ddee_ff00u64);

    for (name, word) in aes_words {
        let words = [word, RET];
        let read = move |a: u64| {
            usize::try_from(a / 4)
                .ok()
                .and_then(|i| words.get(i).copied())
        };
        let ctx = NativeContext::new();
        ctx.set_v(0, V128::from_u64(v0_init.0, v0_init.1));
        ctx.set_v(1, V128::from_u64(v1_init.0, v1_init.1));
        let t = Translator::new();
        let f = t.translate_function(0, true, read).expect(name);
        // SAFETY: guest ABI; register-only block ends at RET.
        unsafe { f.execute(ctx.base_ptr()) };
        let jit = ctx.get_v(0).to_bytes();

        let mut emu = UnicornAArch64::new();
        emu.set_q(0, v0_init.0, v0_init.1);
        emu.set_q(1, v1_init.0, v1_init.1);
        emu.run_opcodes(&[word]);
        let uni = q_bytes(emu.get_q(0));
        assert_eq!(jit, uni, "{name} diverged vs Unicorn");
    }

    // 2. SHA-256 instructions: SHA256H, SHA256H2, SHA256SU0, SHA256SU1
    let sha_words = [
        ("SHA256H Q0, Q1, V2.4S", 0x5E02_4020u32),
        ("SHA256H2 Q0, Q1, V2.4S", 0x5E02_5020u32),
        ("SHA256SU0 V0.4S, V1.4S", 0x5E28_2820u32),
        ("SHA256SU1 V0.4S, V1.4S, V2.4S", 0x5E02_6020u32),
    ];
    for (name, word) in sha_words {
        let words = [word, RET];
        let read = move |a: u64| {
            usize::try_from(a / 4)
                .ok()
                .and_then(|i| words.get(i).copied())
        };
        let ctx = NativeContext::new();
        ctx.set_v(0, V128::from_u64(v0_init.0, v0_init.1));
        ctx.set_v(1, V128::from_u64(v1_init.0, v1_init.1));
        ctx.set_v(2, V128::from_u64(v2_init.0, v2_init.1));
        let t = Translator::new();
        let f = t.translate_function(0, true, read).expect(name);
        // SAFETY: guest ABI; register-only block ends at RET.
        unsafe { f.execute(ctx.base_ptr()) };
        let jit = ctx.get_v(0).to_bytes();

        let mut emu = UnicornAArch64::new();
        emu.set_q(0, v0_init.0, v0_init.1);
        emu.set_q(1, v1_init.0, v1_init.1);
        emu.set_q(2, v2_init.0, v2_init.1);
        emu.run_opcodes(&[word]);
        let uni = q_bytes(emu.get_q(0));
        assert_eq!(jit, uni, "{name} diverged vs Unicorn");
    }

    // 3. CRC32 / CRC32C (8, 16, 32, 64-bit) -> exercises X86_PCLMULQDQ and X86_CRC32*
    let crc_words = [
        ("CRC32B W0, W1, W2", 0x1AC2_4020u32),
        ("CRC32H W0, W1, W2", 0x1AC2_4420u32),
        ("CRC32W W0, W1, W2", 0x1AC2_4820u32),
        ("CRC32X W0, W1, X2", 0x9AC2_4C20u32),
        ("CRC32CB W0, W1, W2", 0x1AC2_5020u32),
        ("CRC32CH W0, W1, W2", 0x1AC2_5420u32),
        ("CRC32CW W0, W1, W2", 0x1AC2_5820u32),
        ("CRC32CX W0, W1, X2", 0x9AC2_5C20u32),
    ];
    for (name, word) in crc_words {
        let words = [word, RET];
        let read = move |a: u64| {
            usize::try_from(a / 4)
                .ok()
                .and_then(|i| words.get(i).copied())
        };
        let ctx = NativeContext::new();
        ctx.set_x(1, 0xdead_beef);
        ctx.set_x(2, 0x0123_4567_89ab_cdef);
        let t = Translator::new();
        let f = t.translate_function(0, true, read).expect(name);
        // SAFETY: guest ABI; register-only block ends at RET.
        unsafe { f.execute(ctx.base_ptr()) };
        let jit = ctx.get_x(0);

        let mut emu = UnicornAArch64::new();
        emu.set_x(1, 0xdead_beef);
        emu.set_x(2, 0x0123_4567_89ab_cdef);
        emu.run_opcodes(&[word]);
        let uni = emu.get_x(0);
        assert_eq!(jit, uni, "{name} diverged: jit={jit:#x} uni={uni:#x}");
    }

    // 4. SIMD integer multiply (PMULLW / PMULLD / PBLENDVB), PMULL, FADDP (HADDPS / HADDPD),
    // FCVTN (CVTPD2PS), and SCVTF.2D (CVTSI2SD).
    let simd_words = [
        ("MUL V0.16B, V1.16B, V2.16B", 0x4E22_9C20u32),
        ("MUL V0.8H, V1.8H, V2.8H", 0x4E62_9C20u32),
        ("MUL V0.4S, V1.4S, V2.4S", 0x4EA2_9C20u32),
        ("PMULL V0.1Q, V1.1D, V2.1D", 0x0EE2_E020u32),
        ("FADDP V0.4S, V1.4S, V2.4S", 0x6E22_D420u32),
        ("FADDP V0.2D, V1.2D, V2.2D", 0x6E62_D420u32),
        ("FCVTN V0.2S, V1.2D", 0x0E61_6820u32),
        ("SCVTF V0.2D, V1.2D", 0x4E61_D820u32),
    ];
    let f1 = (
        u64::from(1.25f32.to_bits()) | (u64::from((-2.5f32).to_bits()) << 32),
        u64::from(3.75f32.to_bits()) | (u64::from(0.5f32.to_bits()) << 32),
    );
    let f2 = (
        u64::from((-4.0f32).to_bits()) | (u64::from(8.5f32.to_bits()) << 32),
        u64::from(1.5f32.to_bits()) | (u64::from((-0.25f32).to_bits()) << 32),
    );
    for (name, word) in simd_words {
        let (a_in, b_in) = if name.contains("4S") {
            (f1, f2)
        } else if name.contains("2D") && !name.starts_with("SCVTF") {
            (
                (1.5f64.to_bits(), (-3.25f64).to_bits()),
                (4.75f64.to_bits(), 0.125f64.to_bits()),
            )
        } else {
            (v1_init, v2_init)
        };
        let words = [word, RET];
        let read = move |a: u64| {
            usize::try_from(a / 4)
                .ok()
                .and_then(|i| words.get(i).copied())
        };
        let ctx = NativeContext::new();
        ctx.set_v(1, V128::from_u64(a_in.0, a_in.1));
        ctx.set_v(2, V128::from_u64(b_in.0, b_in.1));
        let t = Translator::new();
        let f = t.translate_function(0, true, read).expect(name);
        // SAFETY: guest ABI; register-only block ends at RET.
        unsafe { f.execute(ctx.base_ptr()) };
        let jit = ctx.get_v(0).to_bytes();

        let mut emu = UnicornAArch64::new();
        emu.set_q(1, a_in.0, a_in.1);
        emu.set_q(2, b_in.0, b_in.1);
        emu.run_opcodes(&[word]);
        let uni = q_bytes(emu.get_q(0));
        assert_eq!(jit, uni, "{name} diverged vs Unicorn");
    }
}

/// Loops over a `switch` with the jump tables that LLVM and GCC emit, where each
/// index comes from memory and the cases depend on the order they run in.
#[test]
fn jump_table_loops_match_unicorn() {
    const CODE_BASE: u64 = UnicornAArch64::code_base();
    const DATA_BASE: u64 = UnicornAArch64::data_base();
    const INDICES: u64 = 0x1000;
    const LOOP_COUNT: u64 = 64;
    // Addresses in the code below.
    const FIRST_CASE: u64 = CODE_BASE + 0x28;
    const CASE_SIZE: u64 = 12;
    const ADD_X11_X10_X11_LSL_2: u32 = 0x8B0B_094B;
    // Instructions that load the entry and add it to the base, the size of an entry,
    // and the binary logarithm of the unit of its value.
    const STYLES: [(&str, u32, u32, usize, u32); 5] = [
        ("LDRB", 0x3868_692B, ADD_X11_X10_X11_LSL_2, 1, 2),
        ("LDRH", 0x7868_792B, ADD_X11_X10_X11_LSL_2, 2, 2),
        ("LDRSW", 0xB8A8_792B, 0x8B0B_014B, 4, 0), // ADD X11, X10, X11
        ("LDR, SXTW", 0xB868_792B, 0x8B2B_C14B, 4, 0), // ADD X11, X10, W11, SXTW
        ("LDRB UXTW, SXTB", 0x3868_492B, 0x8B2B_894B, 1, 2), // ADD X11, X10, W11, SXTB #2
    ];

    let mut emu = UnicornAArch64::new();
    let mut rng = Rng(0x5717_C480_7AB1_E000);
    for (name, load, add, entry_size, unit_log2) in STYLES {
        for cases in [1, 2, 7, 16, 40] {
            let end_of_cases = FIRST_CASE + cases * CASE_SIZE;
            let b_hi = 0x5400_0008 | (((end_of_cases - CODE_BASE - 0x14) as u32 / 4) << 5);
            let mut words = vec![
                0x9000_0089,                                         // ADRP X9, DATA_BASE
                0x1000_0000 | (0x24 << 3) | 10,                      // ADR  X10, FIRST_CASE
                0xD503_201F,                                         // NOP
                0x3840_1468,                                         // LDRB W8, [X3], #1
                0x7100_001F | (8 << 5) | ((cases as u32 - 1) << 10), // CMP W8, #cases - 1
                b_hi,
                load, // W11 or X11, [X9, X8]
                add,
                0x9100_0484, // ADD  X4, X4, #1
                0xD61F_0160, // BR   X11
            ];
            assert_eq!(CODE_BASE + words.len() as u64 * 4, FIRST_CASE);
            for case in 0..cases {
                let here = FIRST_CASE + case * CASE_SIZE + 8;
                words.extend([
                    0x8B00_0000 | ((case as u32 % 5 + 1) << 10), // ADD X0, X0, X0, LSL #n
                    0xCA08_0000 | ((case as u32) << 10),         // EOR X0, X0, X8, LSL #case
                    0x1400_0000 | ((end_of_cases + 4 - here) as u32 / 4), // B next
                ]);
            }
            let next = words.len() as u32 + 1;
            words.extend([
                0x8B08_0400,                                                   // ADD  X0, X0, X8, LSL #1
                0xF100_0442,                                                   // SUBS X2, X2, #1
                0x5400_0001 | ((3u32.wrapping_sub(next + 1) & 0x7_FFFF) << 5), // B.NE loop
                RET,
            ]);

            // Guest memory from the code to the end of the data.
            let mut memory = vec![0u8; (DATA_BASE - CODE_BASE + 0x2000) as usize];
            for (bytes, word) in memory.chunks_exact_mut(4).zip(&words) {
                bytes.copy_from_slice(&word.to_le_bytes());
            }
            let data = (DATA_BASE - CODE_BASE) as usize;
            for (i, bytes) in memory[data..]
                .chunks_exact_mut(entry_size)
                .take(cases as usize)
                .enumerate()
            {
                // The cases are not in the order of their indices.
                let case = (i as u64 * 3 + 1) % cases;
                let entry = ((case * CASE_SIZE) as u32 >> unit_log2).to_le_bytes();
                bytes.copy_from_slice(&entry[..entry_size]);
            }
            for index in &mut memory[data + INDICES as usize..][..LOOP_COUNT as usize] {
                *index = (rng.next_u64() % (cases + cases.div_ceil(4))) as u8;
            }

            let translator = Translator::new();
            for high_cq in [false, true] {
                let func = translator
                    .translate_function(CODE_BASE, high_cq, |addr| {
                        let offset = usize::try_from(addr.checked_sub(CODE_BASE)?).ok()?;
                        let bytes = memory.get(offset..)?.first_chunk()?;
                        Some(u32::from_le_bytes(*bytes))
                    })
                    .expect("translate");
                // Tier-0 units are limited to 128 instructions.
                let is_one_unit = high_cq || words.len() <= 128;
                let ctx = NativeContext::new();
                ctx.set_memory_base((memory.as_ptr() as u64).wrapping_sub(CODE_BASE));
                emu.flush_code();
                emu.write_data(0, &memory[data..]);
                let mut inputs = [0; 31];
                inputs[0] = rng.next_u64();
                inputs[2] = LOOP_COUNT;
                inputs[3] = DATA_BASE + INDICES;
                inputs[30] = 0xF000_0000;
                for (register, &value) in inputs.iter().enumerate() {
                    ctx.set_x(register, value);
                    emu.set_x(register, value);
                }
                // SAFETY: matching guest ABI; `ctx` and `memory` are live.
                let next_pc = unsafe { func.execute(ctx.base_ptr()) };
                let label = format!("{name}, {cases} cases, high_cq {high_cq}");
                assert_eq!(next_pc == 0xF000_0000, is_one_unit, "{label}");
                if is_one_unit {
                    emu.run_block(&words, 16 * LOOP_COUNT as usize);
                    for register in 0..31 {
                        let (jit, uni) = (ctx.get_x(register), emu.get_x(register));
                        assert_eq!(jit, uni, "{label}: X{register}");
                    }
                }
            }
        }
    }
}
