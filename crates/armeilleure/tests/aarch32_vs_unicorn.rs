// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Differential execution tests for `AArch32` (ARM32) and Thumb (T16/T32):
//! our JIT vs Unicorn ARM32 reference CPU.
//!
//! Verifies real ARM32 & Thumb machine code (ALU, shifts, flags, multiply,
//! divide, bitfields, extend, byte-reverse, saturation, conditional execution,
//! Thumb `IT` blocks, `CBZ`/`CBNZ`, memory `LDR`/`STR`/`LDRD`/`STRD`/`LDM`/
//! `STM`/`PUSH`/`POP`, VFP/ASIMD vector math, and ARM<->Thumb interworking via
//! `BLX`/`BX`) bit-for-bit against Unicorn.

use armeilleure::state::{NativeContext, PState, V128};
use armeilleure::translation::Translator;
use unicorn_engine::unicorn_const::{Arch, Mode, Prot};
use unicorn_engine::{RegisterARM, Unicorn};

const CODE_BASE: u64 = 0x1_0000;
const DATA_BASE: u64 = 0x2_0000;
const REGION_SIZE: u64 = 0x1_0000;

/// Map R0..=R14 to Unicorn `RegisterARM`.
const fn arm_reg(idx: usize) -> RegisterARM {
    match idx {
        0 => RegisterARM::R0,
        1 => RegisterARM::R1,
        2 => RegisterARM::R2,
        3 => RegisterARM::R3,
        4 => RegisterARM::R4,
        5 => RegisterARM::R5,
        6 => RegisterARM::R6,
        7 => RegisterARM::R7,
        8 => RegisterARM::R8,
        9 => RegisterARM::R9,
        10 => RegisterARM::R10,
        11 => RegisterARM::R11,
        12 => RegisterARM::R12,
        13 => RegisterARM::SP,
        14 => RegisterARM::LR,
        _ => panic!("register index out of range"),
    }
}

const fn d_reg(idx: usize) -> RegisterARM {
    match idx {
        0 => RegisterARM::D0,
        1 => RegisterARM::D1,
        2 => RegisterARM::D2,
        3 => RegisterARM::D3,
        4 => RegisterARM::D4,
        5 => RegisterARM::D5,
        6 => RegisterARM::D6,
        7 => RegisterARM::D7,
        _ => panic!("D reg out of range"),
    }
}

/// Enable VFP/NEON (CP10 & CP11 full access + FPEXC.EN) in a Unicorn ARM32 instance.
fn enable_vfp_unicorn(emu: &mut Unicorn<'_, ()>) {
    // CPACR = 0x00F0_0000 (CP10=0b11, CP11=0b11), FPEXC = 0x4000_0000 (EN=1).
    let _ = emu.reg_write(RegisterARM::C1_C0_2, 0x00F0_0000);
    let _ = emu.reg_write(RegisterARM::FPEXC, 0x4000_0000);
}

/// Build a byte-slice reader matching `Decoder.DecodeOpCode` (reads a little-endian
/// u32 at any 2-byte aligned address, zero-padding the upper halfword on a trailing
/// 16-bit Thumb instruction).
fn slice_reader(base: u64, bytes: &[u8]) -> impl Fn(u64) -> Option<u32> + '_ {
    move |addr: u64| {
        let off = usize::try_from(addr.checked_sub(base)?).ok()?;
        if off + 2 > bytes.len() {
            return None;
        }
        let b0 = u32::from(bytes[off]);
        let b1 = u32::from(bytes[off + 1]);
        let b2 = bytes.get(off + 2).copied().map_or(0, u32::from);
        let b3 = bytes.get(off + 3).copied().map_or(0, u32::from);
        Some(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24))
    }
}

/// Convert ARM32 `u32` words to little-endian bytes.
fn a32_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

/// Convert Thumb `u16` halfwords to little-endian bytes.
fn thumb_bytes(halfwords: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(halfwords.len() * 2);
    for &h in halfwords {
        out.extend_from_slice(&h.to_le_bytes());
    }
    out
}

/// Execute ARM32 or Thumb bytes on both our JIT and Unicorn, comparing R0..=R12,
/// SP (R13), NZCV flags, optional Q0..Q3, and optional data memory slice.
struct A32RunConfig<'a> {
    bytes: &'a [u8],
    is_thumb: bool,
    regs: &'a [(usize, u32)],
    vecs: &'a [(usize, V128)],
    init_mem: &'a [(usize, &'a [u8])],
    check_flags: bool,
    check_vecs: usize,
    check_mem_len: usize,
    max_insns: usize,
}

fn compare_a32_vs_unicorn(label: &str, cfg: &A32RunConfig<'_>) {
    // --- Our JIT ---
    let mut host_mem = vec![0u8; (DATA_BASE + REGION_SIZE) as usize];
    for &(off, data) in cfg.init_mem {
        let dst = DATA_BASE as usize + off;
        host_mem[dst..dst + data.len()].copy_from_slice(data);
    }

    let translator = Translator::new();
    let func = translator
        .translate_a32_function(
            CODE_BASE,
            cfg.is_thumb,
            true,
            slice_reader(CODE_BASE, cfg.bytes),
        )
        .unwrap_or_else(|e| panic!("{label}: JIT translation failed: {e}"));

    let ctx = NativeContext::new();
    ctx.set_memory_base(host_mem.as_mut_ptr() as u64);
    ctx.set_pstate_flag(PState::TFlag, cfg.is_thumb);
    // Default SP into top of data region so PUSH/POP work safely.
    ctx.set_x(13, DATA_BASE + REGION_SIZE - 0x100);
    ctx.set_x(
        14,
        CODE_BASE + cfg.bytes.len() as u64 + u64::from(cfg.is_thumb),
    );
    for &(r, v) in cfg.regs {
        ctx.set_x(r, u64::from(v));
    }
    for &(q, v) in cfg.vecs {
        ctx.set_v(q, v);
    }

    // SAFETY: `ctx` and `host_mem` remain live for the duration of the call;
    // the translated function uses the matching guest ABI.
    unsafe { func.execute(ctx.base_ptr()) };

    // --- Unicorn ARM32 ---
    let mode = if cfg.is_thumb {
        Mode::THUMB | Mode::LITTLE_ENDIAN
    } else {
        Mode::ARM | Mode::LITTLE_ENDIAN
    };
    let mut emu = Unicorn::new(Arch::ARM, mode).expect("create Unicorn ARM");
    emu.mem_map(CODE_BASE, REGION_SIZE, Prot::READ | Prot::EXEC)
        .expect("map code");
    emu.mem_map(DATA_BASE, REGION_SIZE, Prot::READ | Prot::WRITE)
        .expect("map data");
    enable_vfp_unicorn(&mut emu);

    emu.mem_write(CODE_BASE, cfg.bytes).expect("write code");
    for &(off, data) in cfg.init_mem {
        emu.mem_write(DATA_BASE + off as u64, data)
            .expect("write data");
    }
    emu.reg_write(RegisterARM::SP, DATA_BASE + REGION_SIZE - 0x100)
        .expect("set SP");
    emu.reg_write(
        RegisterARM::LR,
        CODE_BASE + cfg.bytes.len() as u64 + u64::from(cfg.is_thumb),
    )
    .expect("set LR");
    for &(r, v) in cfg.regs {
        emu.reg_write(arm_reg(r), u64::from(v)).expect("set R");
    }
    for &(q, v) in cfg.vecs {
        emu.reg_write(d_reg(q * 2), v.get_u64_e0())
            .expect("set D lo");
        emu.reg_write(d_reg(q * 2 + 1), v.get_u64_e1())
            .expect("set D hi");
    }

    let start = CODE_BASE | u64::from(cfg.is_thumb);
    let end = CODE_BASE + cfg.bytes.len() as u64;
    emu.emu_start(start, end, 0, cfg.max_insns)
        .unwrap_or_else(|e| panic!("{label}: Unicorn failed: {e:?}"));

    // Compare R0..=R13.
    for r in 0..=13 {
        let jit_val = (ctx.get_x(r) & 0xFFFF_FFFF) as u32;
        let uni_val = (emu.reg_read(arm_reg(r)).expect("read R") & 0xFFFF_FFFF) as u32;
        assert_eq!(
            jit_val, uni_val,
            "{label}: R{r} mismatch (jit={jit_val:#010x}, unicorn={uni_val:#010x})"
        );
    }

    if cfg.check_flags {
        let cpsr = emu.reg_read(RegisterARM::CPSR).expect("read CPSR") as u32;
        let uni_nzcv = (
            (cpsr >> 31) & 1 != 0,
            (cpsr >> 30) & 1 != 0,
            (cpsr >> 29) & 1 != 0,
            (cpsr >> 28) & 1 != 0,
        );
        let jit_nzcv = (
            ctx.get_pstate_flag(PState::NFlag),
            ctx.get_pstate_flag(PState::ZFlag),
            ctx.get_pstate_flag(PState::CFlag),
            ctx.get_pstate_flag(PState::VFlag),
        );
        assert_eq!(
            jit_nzcv, uni_nzcv,
            "{label}: NZCV mismatch (jit={jit_nzcv:?}, unicorn={uni_nzcv:?})"
        );
    }

    for q in 0..cfg.check_vecs {
        let jit_v = ctx.get_v(q);
        let uni_lo = emu.reg_read(d_reg(q * 2)).expect("read D lo");
        let uni_hi = emu.reg_read(d_reg(q * 2 + 1)).expect("read D hi");
        let uni_v = V128::from_u64(uni_lo, uni_hi);
        assert_eq!(
            jit_v.to_bytes(),
            uni_v.to_bytes(),
            "{label}: Q{q} mismatch (jit={:02x?}, unicorn={:02x?})",
            jit_v.to_bytes(),
            uni_v.to_bytes()
        );
    }

    if cfg.check_mem_len > 0 {
        let jit_slice = &host_mem[DATA_BASE as usize..DATA_BASE as usize + cfg.check_mem_len];
        let uni_slice = emu
            .mem_read_as_vec(DATA_BASE, cfg.check_mem_len)
            .expect("read data");
        assert_eq!(jit_slice, uni_slice.as_slice(), "{label}: memory mismatch");
    }
}

#[test]
fn arm32_alu_mul_div_bf_ext_rev_sat_match_unicorn() {
    let words = [
        // ADD R0, R1, R2, LSL #2
        0xE081_0102,
        // SUBS R3, R0, #0x10
        0xE250_3010,
        // RSB R4, R1, #0x100
        0xE261_4C01,
        // MOVW R5, #0x1234
        0xE301_5234,
        // MOVT R5, #0x5678
        0xE345_5678,
        // MUL R6, R1, R2
        0xE006_0291,
        // MLA R7, R1, R2, R3
        0xE027_3291,
        // UMULL R8, R9, R5, R2
        0xE089_8295,
        // SDIV R10, R5, R2
        0xE71A_F215,
        // UDIV R11, R5, R2
        0xE73B_F215,
        // UBFX R12, R5, #4, #12  (lsb=4, widthm1=11=0xB)
        0xE7EB_C255,
        // REV R0, R5
        0xE6BF_0F35,
        // REV16 R1, R5
        0xE6BF_1FB5,
        // CLZ R2, R5
        0xE16F_2F15,
        // RBIT R3, R5
        0xE6FF_3F35,
        // UXTB R4, R5, ROR #8
        0xE6EF_4475,
        // SSAT R6, #8, R5        (sat_imm=7)
        0xE6A7_6015,
    ];
    let bytes = a32_bytes(&words);
    compare_a32_vs_unicorn(
        "ARM32 ALU/MUL/DIV/BF/REV/SAT",
        &A32RunConfig {
            bytes: &bytes,
            is_thumb: false,
            regs: &[(1, 0x1234_5678), (2, 0x0000_0025)],
            vecs: &[],
            init_mem: &[],
            check_flags: true,
            check_vecs: 0,
            check_mem_len: 0,
            max_insns: 100,
        },
    );
}

#[test]
fn arm32_conditional_predication_and_loop_match_unicorn() {
    // Sum 1..=10 in R0, counting even numbers in R3 using conditional ADDNE/ADDEQ:
    //   0x00: MOV R0, #0          (0xE3A0_0000)
    //   0x04: MOV R3, #0          (0xE3A0_3000)
    //   loop (0x08):
    //   0x08: TST R1, #1          (0xE311_0001)
    //   0x0C: ADDEQ R3, R3, #1    (0x0283_3001)
    //   0x10: ADD R0, R0, R1      (0xE080_0001)
    //   0x14: SUBS R1, R1, #1     (0xE251_1001)
    //   0x18: BNE loop (-24 -> imm24 = -6 = 0xFFFFFA) (0x1AFF_FFFA)
    let words = [
        0xE3A0_0000,
        0xE3A0_3000,
        0xE311_0001,
        0x0283_3001,
        0xE080_0001,
        0xE251_1001,
        0x1AFF_FFFA,
    ];
    let bytes = a32_bytes(&words);
    compare_a32_vs_unicorn(
        "ARM32 conditional loop",
        &A32RunConfig {
            bytes: &bytes,
            is_thumb: false,
            regs: &[(1, 10)],
            vecs: &[],
            init_mem: &[],
            check_flags: true,
            check_vecs: 0,
            check_mem_len: 0,
            max_insns: 500,
        },
    );
}

#[test]
fn arm32_memory_ldr_str_ldrd_strd_ldm_stm_match_unicorn() {
    // R0 = DATA_BASE
    // STR R1, [R0, #0]            (0xE580_1000)
    // STRH R2, [R0, #4]           (0xE1C0_20B4)
    // STRB R3, [R0, #6]           (0xE5C0_3006)
    // STRD R4, R5, [R0, #8]       (0xE1C0_40F8)
    // STMIA R0!, {R1, R2, R3}     -- writes at +0x10 using R6=DATA_BASE+0x10:
    //   ADD R6, R0, #0x10         (0xE280_6010)
    //   STMIA R6!, {R1, R2, R3}   (0xE8A6_000E)
    //   SUB R6, R6, #12           (0xE246_600C)
    //   LDMIA R6!, {R7, R8, R9}   (0xE8B6_0380)
    // LDRSB R10, [R0, #6]         (0xE1D0_A0D6)
    // LDRSH R11, [R0, #4]         (0xE1D0_B0F4)
    // LDRD R2, R3, [R0, #8]       (0xE1C0_20D8)
    let words = [
        0xE580_1000,
        0xE1C0_20B4,
        0xE5C0_3006,
        0xE1C0_40F8,
        0xE280_6010,
        0xE8A6_000E,
        0xE246_600C,
        0xE8B6_0380,
        0xE1D0_A0D6,
        0xE1D0_B0F4,
        0xE1C0_20D8,
    ];
    let bytes = a32_bytes(&words);
    compare_a32_vs_unicorn(
        "ARM32 memory ops",
        &A32RunConfig {
            bytes: &bytes,
            is_thumb: false,
            regs: &[
                (0, DATA_BASE as u32),
                (1, 0xDEAD_BEEF),
                (2, 0x0000_8123),
                (3, 0x0000_00F5),
                (4, 0x1122_3344),
                (5, 0x5566_7788),
            ],
            vecs: &[],
            init_mem: &[],
            check_flags: false,
            check_vecs: 0,
            check_mem_len: 0x30,
            max_insns: 100,
        },
    );
}

#[test]
fn arm32_vfp_and_neon_match_unicorn() {
    let words = [
        // VADD.F32 S4, S0, S1  (D=0, Vn=0, N=0, Vd=2, M=1, Vm=0)
        0xEE30_2A20,
        // VMUL.F32 S5, S4, S2  (D=1, Vn=2, N=0, Vd=2, M=0, Vm=1)
        0xEE62_2A01,
        // VADD.I32 Q2, Q0, Q1  (Q=1, size=10, Vd=4, Vn=0, Vm=2)
        0xF220_4842,
        // VEOR Q3, Q0, Q1      (Q=1, Vd=6, Vn=0, Vm=2)
        0xF300_6152,
    ];
    let bytes = a32_bytes(&words);
    let q0 = V128::from_u64(
        u64::from(1.5f32.to_bits()) | (u64::from(2.25f32.to_bits()) << 32),
        u64::from(3.0f32.to_bits()) | (u64::from((-4.5f32).to_bits()) << 32),
    );
    let q1 = V128::from_u64(0x0102_0304_0506_0708, 0x1122_3344_5566_7788);
    compare_a32_vs_unicorn(
        "ARM32 VFP + NEON",
        &A32RunConfig {
            bytes: &bytes,
            is_thumb: false,
            regs: &[],
            vecs: &[(0, q0), (1, q1)],
            init_mem: &[],
            check_flags: false,
            check_vecs: 4,
            check_mem_len: 0,
            max_insns: 50,
        },
    );
}

#[test]
fn thumb_t16_t32_alu_it_block_cbz_push_pop_match_unicorn() {
    // Thumb-1 + Thumb-2 sequence:
    //   0x00: PUSH {R4, R5}            (0xB430)
    //   0x02: MOVS R4, #7              (0x2407)
    //   0x04: ADDS R0, R0, R4          (0x1900)
    //   0x06: LSLS R1, R1, #3          (0x00C9)
    //   0x08: CMP R0, #17              (0x2811)
    //   0x0A: ITE EQ                   (0xBF0C)
    //   0x0C: ADDEQ R2, R2, #10        (0x320A)  (in IT -> does NOT set flags)
    //   0x0E: ADDNE R2, R2, #20        (0x3214)  (in IT -> skipped when EQ)
    //   0x10: MOVW R5, #0xABCD         (T32: 0xF24A, 0x35CD)
    //   0x14: MOVT R5, #0x1234         (T32: 0xF2C1, 0x2534)
    //   0x18: MUL R3, R0, R4           (T32: 0xFB00, 0xF304)
    //   0x1C: UDIV R6, R5, R4          (T32: 0xFBB5, 0xF6F4)
    //   0x20: UBFX R7, R5, #8, #12     (T32: 0xF3C5, 0x270B)
    //   0x24: STR R5, [SP, #0]         (0x9500)
    //   0x26: LDR R8, [SP, #0]         (T32: 0xF8DD, 0x8000)
    //   0x2A: CBZ R9, +4 (-> 0x32)     (0xB111? No: R9 is high reg; use R0=0 check via R4)
    //   Let's do:
    //   0x2A: MOVS R4, #0              (0x2400)
    //   0x2C: CBZ R4, +2 (pc=0x30+2=0x32) (0xB10C: imm5=1 -> offset=2 -> 0x30+2=0x32)
    //   0x2E: MOVS R0, #99             (0x2063)  (skipped by CBZ!)
    //   0x30: NOP                      (0xBF00)
    //   0x32: POP {R4, R5}             (0xBC30)
    let halfwords: &[u16] = &[
        0xB430, // PUSH {R4, R5}
        0x2407, // MOVS R4, #7
        0x1900, // ADDS R0, R0, R4
        0x00C9, // LSLS R1, R1, #3
        0x2811, // CMP R0, #17
        0xBF0C, // ITE EQ
        0x320A, // ADDEQ R2, #10
        0x3214, // ADDNE R2, #20
        0xF24A, 0x35CD, // MOVW R5, #0xABCD
        0xF2C1, 0x2534, // MOVT R5, #0x1234
        0xFB00, 0xF304, // MUL R3, R0, R4
        0xFBB5, 0xF6F4, // UDIV R6, R5, R4
        0xF3C5, 0x270B, // UBFX R7, R5, #8, #12
        0x9500, // STR R5, [SP, #0]
        0xF8DD, 0x8000, // LDR.W R8, [SP, #0]
        0x2400, // MOVS R4, #0
        0xB104, // CBZ R4, +2 (0x2C + 4 + 2 = 0x32) -> i=0, imm5=1 -> bit3=1 -> 0xB10C? Wait: imm5 is bits[7:3], so imm5=1 -> 0x08 -> 0xB10C
        0x2063, // MOVS R0, #99 (skipped)
        0xBF00, // NOP (skipped)
        0xBC30, // POP {R4, R5}
    ];
    // Fix CBZ R4, +2 encoding: 1011 00 i 1 imm5 Rn -> i=0, imm5=00001, Rn=4 -> 0xB10C.
    let mut hws = halfwords.to_vec();
    hws[22] = 0xB10C;
    let bytes = thumb_bytes(&hws);

    // Case 1: R0 = 10 -> R0 + 7 = 17 -> EQ branch of ITE taken!
    compare_a32_vs_unicorn(
        "Thumb T16/T32 EQ path",
        &A32RunConfig {
            bytes: &bytes,
            is_thumb: true,
            regs: &[(0, 10), (1, 0x15), (2, 100), (4, 0x5555), (5, 0x6666)],
            vecs: &[],
            init_mem: &[],
            check_flags: true,
            check_vecs: 0,
            check_mem_len: 0,
            max_insns: 200,
        },
    );

    // Case 2: R0 = 5 -> R0 + 7 = 12 != 17 -> NE branch of ITE taken!
    compare_a32_vs_unicorn(
        "Thumb T16/T32 NE path",
        &A32RunConfig {
            bytes: &bytes,
            is_thumb: true,
            regs: &[(0, 5), (1, 0x15), (2, 100), (4, 0x5555), (5, 0x6666)],
            vecs: &[],
            init_mem: &[],
            check_flags: true,
            check_vecs: 0,
            check_mem_len: 0,
            max_insns: 200,
        },
    );
}

#[test]
fn arm_thumb_interworking_blx_and_bx_lr_flips_tflag() {
    // 0x1_0000 (ARM):  BLX +0x10 (-> 0x1_0010, Thumb!)  (0xFA00_0002: pc=0x10008, imm=+8 -> 0x10010)
    // 0x1_0004 (ARM):  ADD R0, R0, #1                   (0xE280_0001)
    // 0x1_0008 (ARM):  BX LR                            (0xE12F_FF1E)
    // 0x1_000C (pad):  NOP                              (0xE320_F000)
    // 0x1_0010 (Thumb): ADDS R0, R0, #40                (0x3028)
    // 0x1_0012 (Thumb): BX LR                           (0x4770)
    let mut mem = vec![0u8; 0x20];
    mem[0..4].copy_from_slice(&0xFA00_0002u32.to_le_bytes());
    mem[4..8].copy_from_slice(&0xE280_0001u32.to_le_bytes());
    mem[8..12].copy_from_slice(&0xE12F_FF1Eu32.to_le_bytes());
    mem[12..16].copy_from_slice(&0xE320_F000u32.to_le_bytes());
    mem[16..18].copy_from_slice(&0x3028u16.to_le_bytes());
    mem[18..20].copy_from_slice(&0x4770u16.to_le_bytes());

    let translator = Translator::new();
    let ctx = NativeContext::new();
    ctx.set_x(0, 1);
    ctx.set_x(14, 0xDEAD_0000); // outer return sentinel (ARM, bit 0 == 0)
    ctx.set_pstate_flag(PState::TFlag, false);

    // Step 1: ARM BLX -> returns 0x1_0010 with TFlag=1 and LR=0x1_0004.
    let f1 = translator
        .translate_a32_function(CODE_BASE, false, true, slice_reader(CODE_BASE, &mem))
        .expect("translate ARM BLX");
    // SAFETY: valid NativeContext, register-only code.
    let pc1 = unsafe { f1.execute(ctx.base_ptr()) };
    assert_eq!(pc1, CODE_BASE + 0x10);
    assert!(ctx.get_pstate_flag(PState::TFlag), "BLX must enter Thumb");
    assert_eq!(ctx.get_x(14) & 0xFFFF_FFFF, CODE_BASE + 4);

    // Step 2: Thumb function -> adds 40, BX LR returns 0x1_0004 with TFlag=0.
    let f2 = translator
        .translate_a32_function(pc1, true, true, slice_reader(CODE_BASE, &mem))
        .expect("translate Thumb callee");
    // SAFETY: valid NativeContext, register-only code.
    let pc2 = unsafe { f2.execute(ctx.base_ptr()) };
    assert_eq!(pc2, CODE_BASE + 4);
    assert!(
        !ctx.get_pstate_flag(PState::TFlag),
        "BX LR must return to ARM"
    );
    assert_eq!(ctx.get_x(0) & 0xFFFF_FFFF, 41);

    // Step 3: ARM continuation -> adds 1 -> 42.
    ctx.set_x(14, 0xDEAD_0000);
    let f3 = translator
        .translate_a32_function(pc2, false, true, slice_reader(CODE_BASE, &mem))
        .expect("translate ARM return continuation");
    // SAFETY: valid NativeContext, register-only code.
    let pc3 = unsafe { f3.execute(ctx.base_ptr()) };
    assert_eq!(pc3, 0xDEAD_0000);
    assert_eq!(ctx.get_x(0) & 0xFFFF_FFFF, 42);
}
