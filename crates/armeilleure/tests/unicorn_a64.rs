// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Unicorn-validated instruction tests for AArch64.
//!
//! These tests execute real ARM64 instructions on the Unicorn CPU emulator
//! and verify the results match expected values. This validates:
//! - Our understanding of instruction encodings (used by the decoder)
//! - Instruction semantics (used by the IR emitters)
//! - Flag computation rules (used by ALU helpers)
//!
//! When the full JIT pipeline is complete, these tests will be extended to
//! also run each instruction through our JIT and compare against Unicorn.

mod common;
use common::UnicornAArch64;

// =========================================================================
// ALU -- Data Processing (Immediate)
// =========================================================================

mod alu_imm {
    use super::*;

    #[test]
    fn add_imm_64() {
        // ADD X0, X1, #1 => sf=1 op=0 S=0 shift=0 imm12=1 Rn=01 Rd=00
        // = 1 00 100010 0 000000000001 00001 00000
        // = 0x91000420
        let opcode = 0x9100_0420; // ADD X0, X1, #1
        let mut emu = UnicornAArch64::new();
        emu.set_x(1, 41);
        emu.run_single(opcode);
        assert_eq!(emu.get_x(0), 42);
    }

    #[test]
    fn adds_imm_64_zero_flag() {
        // ADDS X0, X1, #0 => sets Z flag when X1=0
        // ADDS Xd, Xn, imm => sf=1 op=0 S=1 shift=0 imm12=0 Rn Rd
        // = 1 01 100010 0 000000000000 00001 00000
        // = 0xB1000020
        let opcode = 0xB100_0020; // ADDS X0, X1, #0
        let mut emu = UnicornAArch64::new();
        emu.set_x(1, 0);
        emu.run_single(opcode);
        assert_eq!(emu.get_x(0), 0);
        let (n, z, c, v) = emu.get_nzcv();
        assert!(!n, "N should be clear");
        assert!(z, "Z should be set");
        assert!(!c, "C should be clear");
        assert!(!v, "V should be clear");
    }

    #[test]
    fn adds_imm_64_negative_flag() {
        // ADDS X0, X1, #0 with X1 = -1 (0xFFFF...) => N flag set
        let opcode = 0xB100_0020; // ADDS X0, X1, #0
        let mut emu = UnicornAArch64::new();
        emu.set_x(1, u64::MAX); // -1
        emu.run_single(opcode);
        assert_eq!(emu.get_x(0), u64::MAX);
        let (n, z, _, _) = emu.get_nzcv();
        assert!(n, "N should be set");
        assert!(!z, "Z should be clear");
    }

    #[test]
    fn sub_imm_64() {
        // SUB X0, X1, #10 => sf=1 op=1 S=0 shift=0 imm12=10 Rn=1 Rd=0
        // = 1 10 100010 0 000000001010 00001 00000
        // = 0xD1002820
        let opcode = 0xD100_2820; // SUB X0, X1, #10
        let mut emu = UnicornAArch64::new();
        emu.set_x(1, 52);
        emu.run_single(opcode);
        assert_eq!(emu.get_x(0), 42);
    }

    #[test]
    fn subs_imm_overflow() {
        // SUBS X0, X1, #1 with X1 = 0x8000_0000_0000_0000 (LLONG_MIN)
        // Result is 0x7FFF_FFFF_FFFF_FFFF => V flag (signed overflow)
        // Actually: for SUB, V = borrow_from(Xn - imm) with signed semantics
        // 0x8000..00 - 1 = 0x7FFF..FF => positive result from negative input => V=1
        let opcode = 0xF100_0420; // SUBS X0, X1, #1
        let mut emu = UnicornAArch64::new();
        emu.set_x(1, 0x8000_0000_0000_0000);
        emu.run_single(opcode);
        assert_eq!(emu.get_x(0), 0x7FFF_FFFF_FFFF_FFFF);
        let (n, z, c, v) = emu.get_nzcv();
        assert!(!n, "N should be clear (positive result)");
        assert!(!z, "Z should be clear");
        assert!(c, "C should be set (no borrow)");
        assert!(v, "V should be set (signed overflow)");
    }

    #[test]
    fn add_imm_32() {
        // ADD W0, W1, #5 => sf=0 op=0 S=0 shift=0 imm12=5 Rn=1 Rd=0
        // = 0 00 100010 0 000000000101 00001 00000
        // = 0x11001420
        let opcode = 0x1100_1420; // ADD W0, W1, #5
        let mut emu = UnicornAArch64::new();
        emu.set_x(1, 37);
        emu.run_single(opcode);
        // 32-bit result zero-extended to 64 bits
        assert_eq!(emu.get_x(0), 42);
    }

    #[test]
    fn add_imm_32_truncation() {
        // ADD W0, W1, #1 with W1=0xFFFFFFFF => wraps to 0
        let opcode = 0x1100_0420; // ADD W0, W1, #1
        let mut emu = UnicornAArch64::new();
        emu.set_x(1, 0xFFFF_FFFF);
        emu.run_single(opcode);
        assert_eq!(emu.get_x(0), 0); // 32-bit wrap
    }
}

// =========================================================================
// ALU -- Data Processing (Register)
// =========================================================================

mod alu_reg {
    use super::*;

    #[test]
    fn add_reg_64() {
        // ADD X0, X1, X2
        // = sf=1 op=0 S=0 shift=00 Rm=2 imm6=0 Rn=1 Rd=0
        // = 1 0 0 01011 00 0 00010 000000 00001 00000
        // = 0x8B020020
        let opcode = 0x8B02_0020;
        let mut emu = UnicornAArch64::new();
        emu.set_x(1, 20);
        emu.set_x(2, 22);
        emu.run_single(opcode);
        assert_eq!(emu.get_x(0), 42);
    }

    #[test]
    fn sub_reg_64() {
        // SUB X0, X1, X2
        // = 1 1 0 01011 00 0 00010 000000 00001 00000
        // = 0xCB020020
        let opcode = 0xCB02_0020;
        let mut emu = UnicornAArch64::new();
        emu.set_x(1, 100);
        emu.set_x(2, 58);
        emu.run_single(opcode);
        assert_eq!(emu.get_x(0), 42);
    }

    #[test]
    fn and_reg_64() {
        // AND X0, X1, X2
        // = 1 00 01010 00 0 00010 000000 00001 00000
        // = 0x8A020020
        let opcode = 0x8A02_0020;
        let mut emu = UnicornAArch64::new();
        emu.set_x(1, 0xFF00_FF00);
        emu.set_x(2, 0x0F0F_0F0F);
        emu.run_single(opcode);
        assert_eq!(emu.get_x(0), 0x0F00_0F00);
    }

    #[test]
    fn orr_reg_64() {
        // ORR X0, X1, X2
        // = 1 01 01010 00 0 00010 000000 00001 00000
        // = 0xAA020020
        let opcode = 0xAA02_0020;
        let mut emu = UnicornAArch64::new();
        emu.set_x(1, 0xFF00_0000);
        emu.set_x(2, 0x0000_00FF);
        emu.run_single(opcode);
        assert_eq!(emu.get_x(0), 0xFF00_00FF);
    }

    #[test]
    fn eor_reg_64() {
        // EOR X0, X1, X2
        // = 1 10 01010 00 0 00010 000000 00001 00000
        // = 0xCA020020
        let opcode = 0xCA02_0020;
        let mut emu = UnicornAArch64::new();
        emu.set_x(1, 0xFFFF_FFFF);
        emu.set_x(2, 0x0F0F_0F0F);
        emu.run_single(opcode);
        assert_eq!(emu.get_x(0), 0xF0F0_F0F0);
    }

    #[test]
    fn add_shifted_reg() {
        // ADD X0, X1, X2, LSL #4
        // = 1 0 0 01011 00 0 00010 010000 00001 00000
        // shift=LSL(00), imm6=16(010000)
        // = 0x8B024020
        let opcode = 0x8B02_4020;
        let mut emu = UnicornAArch64::new();
        emu.set_x(1, 10);
        emu.set_x(2, 2);
        emu.run_single(opcode);
        assert_eq!(emu.get_x(0), 10 + (2 << 16));
    }
}

// =========================================================================
// Multiply / Division
// =========================================================================

mod mul_div {
    use super::*;

    #[test]
    fn madd_64() {
        // MADD X0, X1, X2, X3  (X0 = X1*X2 + X3)
        // = 1 00 11011 000 00010 0 00011 00001 00000
        // = 0x9B020C20
        let opcode = 0x9B02_0C20; // MADD X0, X1, X2, X3
        let mut emu = UnicornAArch64::new();
        emu.set_x(1, 6);
        emu.set_x(2, 7);
        emu.set_x(3, 0);
        emu.run_single(opcode);
        assert_eq!(emu.get_x(0), 42);
    }

    #[test]
    fn mul_64() {
        // MUL X0, X1, X2 is MADD X0, X1, X2, XZR
        // = 1 00 11011 000 00010 0 11111 00001 00000
        // = 0x9B027C20
        let opcode = 0x9B02_7C20;
        let mut emu = UnicornAArch64::new();
        emu.set_x(1, 6);
        emu.set_x(2, 7);
        emu.run_single(opcode);
        assert_eq!(emu.get_x(0), 42);
    }

    #[test]
    fn sdiv_64() {
        // SDIV X0, X1, X2
        // = 1 0 0 11010110 00010 00001 1 00001 00000
        // = 0x9AC20C20
        let opcode = 0x9AC2_0C20;
        let mut emu = UnicornAArch64::new();
        emu.set_x(1, 84);
        emu.set_x(2, 2);
        emu.run_single(opcode);
        assert_eq!(emu.get_x(0), 42);
    }

    #[test]
    fn sdiv_negative() {
        let opcode = 0x9AC2_0C20; // SDIV X0, X1, X2
        let mut emu = UnicornAArch64::new();
        emu.set_x(1, (-84_i64) as u64);
        emu.set_x(2, 2);
        emu.run_single(opcode);
        assert_eq!(emu.get_x(0) as i64, -42);
    }

    #[test]
    fn udiv_64() {
        // UDIV X0, X1, X2
        // = 1 0 0 11010110 00010 00001 0 00001 00000
        // = 0x9AC20820
        let opcode = 0x9AC2_0820;
        let mut emu = UnicornAArch64::new();
        emu.set_x(1, 100);
        emu.set_x(2, 3);
        emu.run_single(opcode);
        assert_eq!(emu.get_x(0), 33); // truncated
    }

    #[test]
    fn udiv_by_zero() {
        let opcode = 0x9AC2_0820; // UDIV X0, X1, X2
        let mut emu = UnicornAArch64::new();
        emu.set_x(1, 42);
        emu.set_x(2, 0);
        emu.run_single(opcode);
        assert_eq!(
            emu.get_x(0),
            0,
            "Division by zero should return 0 in AArch64"
        );
    }
}

// =========================================================================
// Move operations
// =========================================================================

mod move_ops {
    use super::*;

    #[test]
    fn movz_64() {
        // MOVZ X0, #0x1234
        // = 0xD2800000 | (0x1234 << 5) = 0xD2824680
        let opcode = 0xD282_4680;
        let mut emu = UnicornAArch64::new();
        emu.run_single(opcode);
        assert_eq!(emu.get_x(0), 0x1234);
    }

    #[test]
    fn movz_shifted() {
        // MOVZ X0, #0xABCD, LSL #16
        // = 0xD2800000 | (1<<21) | (0xABCD<<5) = 0xD2B579A0
        let opcode = 0xD2B5_79A0;
        let mut emu = UnicornAArch64::new();
        emu.run_single(opcode);
        assert_eq!(emu.get_x(0), 0xABCD_0000);
    }

    #[test]
    fn movn_64() {
        // MOVN X0, #0 => X0 = ~0 = 0xFFFF_FFFF_FFFF_FFFF
        // = 1 00 100101 00 0000000000000000 00000
        // = 0x92800000
        let opcode = 0x9280_0000;
        let mut emu = UnicornAArch64::new();
        emu.run_single(opcode);
        assert_eq!(emu.get_x(0), u64::MAX);
    }

    #[test]
    fn movk_preserves_upper() {
        // First MOVZ X0, #0x1234, then MOVK X0, #0x5678, LSL #16
        let mut emu = UnicornAArch64::new();
        // MOVZ X0, #0x1234 = 0xD2824680
        // MOVK X0, #0x5678, LSL #16 = 0xF2AACF00
        emu.run_opcodes(&[0xD282_4680, 0xF2AA_CF00]);
        assert_eq!(emu.get_x(0), 0x5678_1234);
    }
}

// =========================================================================
// Conditional select / compare
// =========================================================================

mod cond_ops {
    use super::*;

    #[test]
    fn csel_eq_taken() {
        // CSEL X0, X1, X2, EQ
        // = 1 0 0 11010100 00010 0000 0 0 00001 00000
        // = 0x9A820020
        let opcode = 0x9A82_0020;
        let mut emu = UnicornAArch64::new();
        emu.set_x(1, 42);
        emu.set_x(2, 99);
        emu.set_nzcv(false, true, false, false); // Z=1 => EQ condition true
        emu.run_single(opcode);
        assert_eq!(emu.get_x(0), 42, "CSEL should pick X1 when EQ is true");
    }

    #[test]
    fn csel_eq_not_taken() {
        let opcode = 0x9A82_0020; // CSEL X0, X1, X2, EQ
        let mut emu = UnicornAArch64::new();
        emu.set_x(1, 42);
        emu.set_x(2, 99);
        emu.set_nzcv(false, false, false, false); // Z=0 => EQ false
        emu.run_single(opcode);
        assert_eq!(emu.get_x(0), 99, "CSEL should pick X2 when EQ is false");
    }

    #[test]
    fn csinc_ne() {
        // CSINC X0, X1, X2, NE => if NE then X1 else X2+1
        // = 0x9A800000 | (2<<16) | (1<<12) | (1<<10) | (1<<5) = 0x9A821420
        let opcode = 0x9A82_1420;
        let mut emu = UnicornAArch64::new();
        emu.set_x(1, 10);
        emu.set_x(2, 20);
        emu.set_nzcv(false, true, false, false); // Z=1 => NE is false
        emu.run_single(opcode);
        assert_eq!(
            emu.get_x(0),
            21,
            "CSINC should return X2+1 when NE is false"
        );
    }
}

// =========================================================================
// Bitfield operations
// =========================================================================

mod bitfield {
    use super::*;

    #[test]
    fn ubfm_lsr() {
        // UBFM X0, X1, #4, #63 => LSR X0, X1, #4
        // = 0xD3400000 | (4<<16) | (63<<10) | (1<<5) = 0xD344FC20
        let opcode = 0xD344_FC20;
        let mut emu = UnicornAArch64::new();
        emu.set_x(1, 0xF0);
        emu.run_single(opcode);
        assert_eq!(emu.get_x(0), 0x0F);
    }

    #[test]
    fn ubfm_lsl() {
        // LSL X0, X1, #8 => UBFM X0, X1, #(64-8), #(63-8) = UBFM X0, X1, #56, #55
        // = 1 10 100110 1 111000 110111 00001 00000
        // = 0xD378DC20
        let opcode = 0xD378_DC20;
        let mut emu = UnicornAArch64::new();
        emu.set_x(1, 0xFF);
        emu.run_single(opcode);
        assert_eq!(emu.get_x(0), 0xFF00);
    }

    #[test]
    fn sbfm_asr() {
        // SBFM X0, X1, #4, #63 => ASR X0, X1, #4
        // = 0x93400000 | (4<<16) | (63<<10) | (1<<5) = 0x9344FC20
        let opcode = 0x9344_FC20;
        let mut emu = UnicornAArch64::new();
        emu.set_x(1, (-16_i64) as u64);
        emu.run_single(opcode);
        assert_eq!(emu.get_x(0) as i64, -1);
    }
}

// =========================================================================
// SIMD / FP
// =========================================================================

mod simd_fp {
    use super::*;

    #[test]
    fn fmov_imm_to_d0() {
        // FMOV D0, #2.0
        // = 0 00 11110 01 1 00000000 100 00000 00000
        // = 0x1E601000
        let opcode = 0x1E60_1000;
        let mut emu = UnicornAArch64::new();
        emu.run_single(opcode);
        let (lo, _hi) = emu.get_q(0);
        assert_eq!(f64::from_bits(lo), 2.0);
    }

    #[test]
    fn fadd_double() {
        // FADD D0, D1, D2
        // = 0 00 11110 01 1 00010 001010 00001 00000
        // = 0x1E622820
        let opcode = 0x1E62_2820;
        let mut emu = UnicornAArch64::new();
        emu.set_q(1, 3.0_f64.to_bits(), 0);
        emu.set_q(2, 4.0_f64.to_bits(), 0);
        emu.run_single(opcode);
        let (lo, _) = emu.get_q(0);
        assert_eq!(f64::from_bits(lo), 7.0);
    }

    #[test]
    fn fsub_double() {
        // FSUB D0, D1, D2
        // = 0 00 11110 01 1 00010 001110 00001 00000
        // = 0x1E623820
        let opcode = 0x1E62_3820;
        let mut emu = UnicornAArch64::new();
        emu.set_q(1, 10.0_f64.to_bits(), 0);
        emu.set_q(2, 3.0_f64.to_bits(), 0);
        emu.run_single(opcode);
        let (lo, _) = emu.get_q(0);
        assert_eq!(f64::from_bits(lo), 7.0);
    }

    #[test]
    fn fmul_double() {
        // FMUL D0, D1, D2
        // = 0 00 11110 01 1 00010 000010 00001 00000
        // = 0x1E620820
        let opcode = 0x1E62_0820;
        let mut emu = UnicornAArch64::new();
        emu.set_q(1, 6.0_f64.to_bits(), 0);
        emu.set_q(2, 7.0_f64.to_bits(), 0);
        emu.run_single(opcode);
        let (lo, _) = emu.get_q(0);
        assert_eq!(f64::from_bits(lo), 42.0);
    }

    #[test]
    fn fdiv_double() {
        // FDIV D0, D1, D2
        // = 0 00 11110 01 1 00010 000110 00001 00000
        // = 0x1E621820
        let opcode = 0x1E62_1820;
        let mut emu = UnicornAArch64::new();
        emu.set_q(1, 84.0_f64.to_bits(), 0);
        emu.set_q(2, 2.0_f64.to_bits(), 0);
        emu.run_single(opcode);
        let (lo, _) = emu.get_q(0);
        assert_eq!(f64::from_bits(lo), 42.0);
    }

    #[test]
    fn fadd_single() {
        // FADD S0, S1, S2
        // = 0 00 11110 00 1 00010 001010 00001 00000
        // = 0x1E222820
        let opcode = 0x1E22_2820;
        let mut emu = UnicornAArch64::new();
        emu.set_q(1, 3.0_f32.to_bits() as u64, 0);
        emu.set_q(2, 4.0_f32.to_bits() as u64, 0);
        emu.run_single(opcode);
        let (lo, _) = emu.get_q(0);
        let result = f32::from_bits(lo as u32);
        assert_eq!(result, 7.0);
    }

    #[test]
    fn fcmp_equal() {
        // FCMP D1, D2
        // = 0 00 11110 01 1 00010 001000 00001 00000
        // = 0x1E622020
        let opcode = 0x1E62_2020;
        let mut emu = UnicornAArch64::new();
        emu.set_q(1, 42.0_f64.to_bits(), 0);
        emu.set_q(2, 42.0_f64.to_bits(), 0);
        emu.run_single(opcode);
        let (_, z, c, _) = emu.get_nzcv();
        assert!(z, "Equal comparison should set Z");
        assert!(c, "Equal comparison should set C");
    }

    #[test]
    fn fcmp_less() {
        let opcode = 0x1E62_2020; // FCMP D1, D2
        let mut emu = UnicornAArch64::new();
        emu.set_q(1, 1.0_f64.to_bits(), 0);
        emu.set_q(2, 2.0_f64.to_bits(), 0);
        emu.run_single(opcode);
        let (n, z, c, _) = emu.get_nzcv();
        assert!(n, "Less-than should set N");
        assert!(!z, "Less-than should clear Z");
        assert!(!c, "Less-than should clear C");
    }

    #[test]
    fn fcvtzs_double_to_x() {
        // FCVTZS X0, D1 (double -> signed 64-bit int, round toward zero)
        // = 1 00 11110 01 1 11000 000000 00001 00000
        // = 0x9E780020
        let opcode = 0x9E78_0020;
        let mut emu = UnicornAArch64::new();
        emu.set_q(1, 42.9_f64.to_bits(), 0);
        emu.run_single(opcode);
        assert_eq!(emu.get_x(0), 42);
    }

    #[test]
    fn fcvtzs_negative() {
        let opcode = 0x9E78_0020; // FCVTZS X0, D1
        let mut emu = UnicornAArch64::new();
        emu.set_q(1, (-42.9_f64).to_bits(), 0);
        emu.run_single(opcode);
        assert_eq!(emu.get_x(0) as i64, -42);
    }

    #[test]
    fn scvtf_x_to_double() {
        // SCVTF D0, X1 (signed int -> double)
        // = 1 00 11110 01 1 00010 000000 00001 00000
        // = 0x9E620020
        let opcode = 0x9E62_0020;
        let mut emu = UnicornAArch64::new();
        emu.set_x(1, 42);
        emu.run_single(opcode);
        let (lo, _) = emu.get_q(0);
        assert_eq!(f64::from_bits(lo), 42.0);
    }
}

// =========================================================================
// SIMD vector operations
// =========================================================================

mod simd_vector {
    use super::*;

    #[test]
    fn add_4s() {
        // ADD V0.4S, V1.4S, V2.4S
        // = 0 1 0 01110 10 1 00010 100001 00001 00000
        // = 0x4EA28420
        let opcode = 0x4EA2_8420;
        let mut emu = UnicornAArch64::new();
        // V1 = [1, 2, 3, 4] as u32x4
        let v1_lo = 1u64 | (2u64 << 32);
        let v1_hi = 3u64 | (4u64 << 32);
        // V2 = [10, 20, 30, 40] as u32x4
        let v2_lo = 10u64 | (20u64 << 32);
        let v2_hi = 30u64 | (40u64 << 32);
        emu.set_q(1, v1_lo, v1_hi);
        emu.set_q(2, v2_lo, v2_hi);
        emu.run_single(opcode);
        let (lo, hi) = emu.get_q(0);
        assert_eq!(lo & 0xFFFF_FFFF, 11); // 1+10
        assert_eq!((lo >> 32) & 0xFFFF_FFFF, 22); // 2+20
        assert_eq!(hi & 0xFFFF_FFFF, 33); // 3+30
        assert_eq!((hi >> 32) & 0xFFFF_FFFF, 44); // 4+40
    }

    #[test]
    fn dup_general_4s() {
        // DUP V0.4S, W1
        // = 0 1 0 01110000 00100 0 0001 1 00001 00000
        // = 0x4E040C20
        let opcode = 0x4E04_0C20;
        let mut emu = UnicornAArch64::new();
        emu.set_x(1, 0xDEAD_BEEF);
        emu.run_single(opcode);
        let (lo, hi) = emu.get_q(0);
        assert_eq!(lo & 0xFFFF_FFFF, 0xDEAD_BEEF);
        assert_eq!((lo >> 32) & 0xFFFF_FFFF, 0xDEAD_BEEF);
        assert_eq!(hi & 0xFFFF_FFFF, 0xDEAD_BEEF);
        assert_eq!((hi >> 32) & 0xFFFF_FFFF, 0xDEAD_BEEF);
    }

    #[test]
    fn umov_extracts_lanes() {
        // UMOV reads a vector lane into a general register (VectorExtract):
        //   UMOV X0, V1.D[1] ; UMOV X2, V1.D[0] ; UMOV W4, V1.S[2]
        let mut emu = UnicornAArch64::new();
        emu.set_q(1, 0x1111_1111_2222_2222, 0x3333_3333_4444_4444);
        emu.run_opcodes(&[0x4E18_3C20, 0x4E08_3C22, 0x0E14_3C24]);
        assert_eq!(emu.get_x(0), 0x3333_3333_4444_4444, "D[1] = high 64 bits");
        assert_eq!(emu.get_x(2), 0x1111_1111_2222_2222, "D[0] = low 64 bits");
        assert_eq!(
            emu.get_x(4),
            0x4444_4444,
            "S[2] = bits[95:64], W zero-extended"
        );
    }

    #[test]
    fn ins_inserts_lanes() {
        // INS writes a general register into a vector lane (VectorInsert):
        //   INS V0.D[0], X1 ; INS V0.D[1], X3
        let mut emu = UnicornAArch64::new();
        emu.set_x(1, 0xAAAA_AAAA_BBBB_BBBB);
        emu.set_x(3, 0xCCCC_CCCC_DDDD_DDDD);
        emu.run_opcodes(&[0x4E08_1C20, 0x4E18_1C60]);
        assert_eq!(
            emu.get_q(0),
            (0xAAAA_AAAA_BBBB_BBBB, 0xCCCC_CCCC_DDDD_DDDD),
            "V0 = (X1, X3)"
        );
    }

    #[test]
    fn eor_16b() {
        // EOR V0.16B, V1.16B, V2.16B
        // = 0 1 1 01110 00 1 00010 000111 00001 00000
        // = 0x6E221C20
        let opcode = 0x6E22_1C20;
        let mut emu = UnicornAArch64::new();
        emu.set_q(1, 0xFFFF_FFFF_0000_0000, 0x0000_0000_FFFF_FFFF);
        emu.set_q(2, 0xF0F0_F0F0_F0F0_F0F0, 0xF0F0_F0F0_F0F0_F0F0);
        emu.run_single(opcode);
        let (lo, hi) = emu.get_q(0);
        assert_eq!(lo, 0x0F0F_0F0F_F0F0_F0F0);
        assert_eq!(hi, 0xF0F0_F0F0_0F0F_0F0F);
    }
}

// =========================================================================
// Memory operations
// =========================================================================

mod memory_ops {
    use super::*;

    #[test]
    fn str_ldr_x() {
        // STR X1, [X2] then LDR X0, [X2]
        // STR X1, [X2] = 1 11 1100100 000000000 00 00010 00001 = 0xF9000041
        // LDR X0, [X2] = 1 11 1100101 000000000 00 00010 00000 = 0xF9400040
        let mut emu = UnicornAArch64::new();
        let data_addr = UnicornAArch64::data_base();
        emu.set_x(1, 0xDEAD_BEEF_CAFE_BABE);
        emu.set_x(2, data_addr);
        emu.run_opcodes(&[0xF900_0041, 0xF940_0040]);
        assert_eq!(emu.get_x(0), 0xDEAD_BEEF_CAFE_BABE);
    }

    #[test]
    fn str_ldr_w() {
        // STR W1, [X2] then LDR W0, [X2]
        // STR W1, [X2] = 1 01 1100100 ... = 0xB9000041
        // LDR W0, [X2] = 1 01 1100101 ... = 0xB9400040
        let mut emu = UnicornAArch64::new();
        let data_addr = UnicornAArch64::data_base();
        emu.set_x(1, 0x1234_5678_AABB_CCDD);
        emu.set_x(2, data_addr);
        emu.run_opcodes(&[0xB900_0041, 0xB940_0040]);
        // LDR W zero-extends
        assert_eq!(emu.get_x(0), 0xAABB_CCDD);
    }

    #[test]
    fn stp_ldp_x() {
        // STP X1, X3, [X4] then LDP X5, X6, [X4]
        // STP: 10 101 0 010 0 0000000 00011 00100 00001 = 0xA9000C81
        // LDP: 10 101 0 010 1 0000000 00110 00100 00101 = 0xA9401885
        let mut emu = UnicornAArch64::new();
        let data_addr = UnicornAArch64::data_base();
        emu.set_x(1, 0x1111_1111);
        emu.set_x(3, 0x3333_3333);
        emu.set_x(4, data_addr);
        emu.run_opcodes(&[0xA900_0C81, 0xA940_1885]);
        assert_eq!(emu.get_x(5), 0x1111_1111);
        assert_eq!(emu.get_x(6), 0x3333_3333);
    }

    #[test]
    fn stp_ldp_q() {
        // SIMD/FP pair: STP Q1, Q3, [X4] then LDP Q5, Q6, [X4]. Verifies the full
        // 128-bit vector registers round-trip through memory (the register-file
        // save/restore an NSO runtime uses).
        // STP Q1, Q3, [X4] = 0xAD000C81 ; LDP Q5, Q6, [X4] = 0xAD401885
        let mut emu = UnicornAArch64::new();
        let data_addr = UnicornAArch64::data_base();
        emu.set_q(1, 0x1111_1111_2222_2222, 0x3333_3333_4444_4444);
        emu.set_q(3, 0x5555_5555_6666_6666, 0x7777_7777_8888_8888);
        emu.set_x(4, data_addr);
        emu.run_opcodes(&[0xAD00_0C81, 0xAD40_1885]);
        assert_eq!(
            emu.get_q(5),
            (0x1111_1111_2222_2222, 0x3333_3333_4444_4444),
            "Q5 = Q1"
        );
        assert_eq!(
            emu.get_q(6),
            (0x5555_5555_6666_6666, 0x7777_7777_8888_8888),
            "Q6 = Q3"
        );
    }

    #[test]
    fn stp_ldp_q_pre_index() {
        // Pre-indexed SIMD pair with writeback: STP Q0, Q1, [X4, #-0x20]! then
        // LDP Q2, Q3, [X4] (X4 now points at the stored pair). Exercises the
        // negative-offset pre-index writeback the SIMD register-save prologue uses.
        let mut emu = UnicornAArch64::new();
        let data_addr = UnicornAArch64::data_base() + 0x40;
        emu.set_q(0, 0xAAAA_AAAA_BBBB_BBBB, 0xCCCC_CCCC_DDDD_DDDD);
        emu.set_q(1, 0x0102_0304_0506_0708, 0x090A_0B0C_0D0E_0F10);
        emu.set_x(4, data_addr);
        // STP Q0,Q1,[X4,#-0x20]! : opc=10,V=1,pre-index(011),L=0,imm7=-2,Rt2=1,Rn=4,Rt=0
        //   = 0xADBF0480 ; LDP Q2,Q3,[X4] = 0xAD400C82
        emu.run_opcodes(&[0xADBF_0480, 0xAD40_0C82]);
        assert_eq!(emu.get_x(4), data_addr - 0x20, "writeback updates X4");
        assert_eq!(
            emu.get_q(2),
            (0xAAAA_AAAA_BBBB_BBBB, 0xCCCC_CCCC_DDDD_DDDD),
            "Q2 = Q0"
        );
        assert_eq!(
            emu.get_q(3),
            (0x0102_0304_0506_0708, 0x090A_0B0C_0D0E_0F10),
            "Q3 = Q1"
        );
    }

    #[test]
    fn str_ldr_q() {
        // SIMD/FP single register: STR Q0, [X1] then LDR Q2, [X1] -- the full
        // 128-bit register round-trips through memory.
        // STR Q0, [X1] = 0x3D800020 ; LDR Q2, [X1] = 0x3DC00022
        let mut emu = UnicornAArch64::new();
        let data_addr = UnicornAArch64::data_base();
        emu.set_q(0, 0xDEAD_BEEF_CAFE_BABE, 0x0123_4567_89AB_CDEF);
        emu.set_x(1, data_addr);
        emu.run_opcodes(&[0x3D80_0020, 0x3DC0_0022]);
        assert_eq!(
            emu.get_q(2),
            (0xDEAD_BEEF_CAFE_BABE, 0x0123_4567_89AB_CDEF),
            "Q2 = Q0"
        );
    }

    #[test]
    fn str_ldr_q_register_offset() {
        // Register-offset SIMD single: STR Q0, [X1, X2] then LDR Q3, [X1, X2].
        // STR Q0,[X1,X2] = 0x3CA26820 ; LDR Q3,[X1,X2] = 0x3CE26823
        let mut emu = UnicornAArch64::new();
        let base = UnicornAArch64::data_base();
        emu.set_q(0, 0x1122_3344_5566_7788, 0x99AA_BBCC_DDEE_FF00);
        emu.set_x(1, base);
        emu.set_x(2, 0x30); // effective address = base + 0x30
        emu.run_opcodes(&[0x3CA2_6820, 0x3CE2_6823]);
        assert_eq!(
            emu.get_q(3),
            (0x1122_3344_5566_7788, 0x99AA_BBCC_DDEE_FF00),
            "Q3 = Q0"
        );
    }

    #[test]
    fn ldrb_strb() {
        // STRB W1, [X2] then LDRB W0, [X2]
        // STRB: 00 111 00100 000000000 00 00010 00001 = 0x39000041
        // LDRB: 00 111 00101 000000000 00 00010 00000 = 0x39400040
        let mut emu = UnicornAArch64::new();
        let data_addr = UnicornAArch64::data_base();
        emu.set_x(1, 0xFF42);
        emu.set_x(2, data_addr);
        emu.run_opcodes(&[0x3900_0041, 0x3940_0040]);
        assert_eq!(emu.get_x(0), 0x42); // Only low byte stored/loaded
    }
}

// =========================================================================
// Branch / flow control
// =========================================================================

mod branch_ops {
    use super::*;

    #[test]
    fn cbz_taken() {
        // CBZ X1, #8 (skip next instruction)
        // Then ADD X0, X0, #1 (should be skipped)
        // Then ADD X0, X0, #100
        // CBZ X1, +8 => offset = 8/4 = 2 => imm19 = 2
        // = 1 011010 0 0000000000000000010 00001
        // = 0xB4000041
        let mut emu = UnicornAArch64::new();
        emu.set_x(0, 0);
        emu.set_x(1, 0); // Zero => branch taken
        emu.run_opcodes(&[
            0xB400_0041, // CBZ X1, +8
            0x9100_0400, // ADD X0, X0, #1 (skipped)
            0x9101_9000, // ADD X0, X0, #100
        ]);
        assert_eq!(emu.get_x(0), 100, "CBZ should skip when X1=0");
    }

    #[test]
    fn cbz_not_taken() {
        let mut emu = UnicornAArch64::new();
        emu.set_x(0, 0);
        emu.set_x(1, 1); // Non-zero => fall through
        emu.run_opcodes(&[
            0xB400_0041, // CBZ X1, +8
            0x9100_0400, // ADD X0, X0, #1
            0x9101_9000, // ADD X0, X0, #100
        ]);
        assert_eq!(emu.get_x(0), 101, "CBZ should not skip when X1!=0");
    }

    #[test]
    fn cbnz_taken() {
        // CBNZ X1, +8
        // = 1 011010 1 ... = 0xB5000041
        let mut emu = UnicornAArch64::new();
        emu.set_x(0, 0);
        emu.set_x(1, 1); // Non-zero => branch taken
        emu.run_opcodes(&[
            0xB500_0041, // CBNZ X1, +8
            0x9100_0400, // ADD X0, X0, #1 (skipped)
            0x9101_9000, // ADD X0, X0, #100
        ]);
        assert_eq!(emu.get_x(0), 100);
    }
}

// =========================================================================
// System instructions
// =========================================================================

mod system_ops {
    use super::*;

    #[test]
    fn nop() {
        // NOP = 0xD503201F
        let mut emu = UnicornAArch64::new();
        emu.set_x(0, 42);
        emu.run_single(0xD503_201F);
        assert_eq!(emu.get_x(0), 42, "NOP should not change registers");
    }

    #[test]
    fn rev_x() {
        // REV X0, X1 (byte reverse 64-bit)
        // = 1 1 0 11010110 00000 0000 11 00001 00000
        // = 0xDAC00C20
        let opcode = 0xDAC0_0C20;
        let mut emu = UnicornAArch64::new();
        emu.set_x(1, 0x0102_0304_0506_0708);
        emu.run_single(opcode);
        assert_eq!(emu.get_x(0), 0x0807_0605_0403_0201);
    }

    #[test]
    fn clz_x() {
        // CLZ X0, X1
        // = 1 1 0 11010110 00000 00010 0 00001 00000
        // = 0xDAC01020
        let opcode = 0xDAC0_1020;
        let mut emu = UnicornAArch64::new();
        emu.set_x(1, 0x0000_0000_0000_00FF);
        emu.run_single(opcode);
        assert_eq!(emu.get_x(0), 56); // 64 - 8 = 56 leading zeros
    }

    #[test]
    fn rbit_x() {
        // RBIT X0, X1
        // = 1 1 0 11010110 00000 0000 00 00001 00000
        // = 0xDAC00020
        let opcode = 0xDAC0_0020;
        let mut emu = UnicornAArch64::new();
        emu.set_x(1, 1); // bit 0 set
        emu.run_single(opcode);
        assert_eq!(emu.get_x(0), 1u64 << 63); // bit 63 set
    }
}

// =========================================================================
// Decoder validation: verify our opcode encoding assumptions
// =========================================================================

mod decoder_validation {
    use super::*;

    /// Test that running an instruction produces the expected register output.
    /// This validates that our understanding of the encoding is correct.
    fn verify_encoding(
        opcode: u32,
        setup: impl FnOnce(&mut UnicornAArch64),
        check: impl FnOnce(&UnicornAArch64),
    ) {
        let mut emu = UnicornAArch64::new();
        setup(&mut emu);
        emu.run_single(opcode);
        check(&emu);
    }

    #[test]
    fn adc_encoding() {
        // ADC X0, X1, X2
        // = 1 0 0 11010000 00010 000000 00001 00000
        // = 0x9A020020
        verify_encoding(
            0x9A02_0020,
            |emu| {
                emu.set_x(1, 10);
                emu.set_x(2, 20);
                emu.set_nzcv(false, false, true, false); // C=1
            },
            |emu| assert_eq!(emu.get_x(0), 31), // 10 + 20 + 1 (carry)
        );
    }

    #[test]
    fn sbc_encoding() {
        // SBC X0, X1, X2 => X0 = X1 - X2 - !C
        // = 1 1 0 11010000 00010 000000 00001 00000
        // = 0xDA020020
        verify_encoding(
            0xDA02_0020,
            |emu| {
                emu.set_x(1, 100);
                emu.set_x(2, 50);
                emu.set_nzcv(false, false, true, false); // C=1 (no borrow)
            },
            |emu| assert_eq!(emu.get_x(0), 50), // 100 - 50 - 0
        );
    }

    #[test]
    fn sbc_with_borrow() {
        verify_encoding(
            0xDA02_0020, // SBC X0, X1, X2
            |emu| {
                emu.set_x(1, 100);
                emu.set_x(2, 50);
                emu.set_nzcv(false, false, false, false); // C=0 (borrow)
            },
            |emu| assert_eq!(emu.get_x(0), 49), // 100 - 50 - 1
        );
    }

    #[test]
    fn madd_encoding() {
        // MADD X0, X1, X2, X3 = X1*X2 + X3
        verify_encoding(
            0x9B02_0C20,
            |emu| {
                emu.set_x(1, 5);
                emu.set_x(2, 8);
                emu.set_x(3, 2);
            },
            |emu| assert_eq!(emu.get_x(0), 42),
        );
    }

    #[test]
    fn msub_encoding() {
        // MSUB X0, X1, X2, X3 = X3 - X1*X2
        // = 1 00 11011 000 00010 1 00011 00001 00000
        // = 0x9B028C20
        verify_encoding(
            0x9B02_8C20,
            |emu| {
                emu.set_x(1, 5);
                emu.set_x(2, 8);
                emu.set_x(3, 82);
            },
            |emu| assert_eq!(emu.get_x(0), 42), // 82 - 5*8
        );
    }

    #[test]
    fn extr_encoding() {
        // EXTR X0, X1, X2, #32 => lower64((X1:X2) >> 32)
        // = 0x93C00000 | (2<<16) | (32<<10) | (1<<5) = 0x93C28020
        verify_encoding(
            0x93C2_8020,
            |emu| {
                emu.set_x(1, 0xAAAA_BBBB_CCCC_DDDD);
                emu.set_x(2, 0x1111_2222_3333_4444);
            },
            |emu| {
                // (X1:X2) as 128 bits >> 32:
                // Result = (low32 of X1) << 32 | (high32 of X2)
                //        = 0xCCCC_DDDD_1111_2222
                assert_eq!(emu.get_x(0), 0xCCCC_DDDD_1111_2222);
            },
        );
    }
}
