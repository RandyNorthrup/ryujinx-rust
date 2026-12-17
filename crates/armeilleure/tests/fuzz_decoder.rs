// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Property-based fuzz tests for the AArch64 instruction decoder.
//!
//! These tests verify that the decoder never panics on arbitrary input,
//! and that decoded instructions maintain structural invariants regardless
//! of the input opcode word.

use armeilleure::decoders::{InstName, OpCode, OpCodeTable, RegisterSize};
use proptest::prelude::*;
use std::sync::LazyLock;

/// Shared decode table -- building it once is expensive.
static TABLE: LazyLock<OpCodeTable> = LazyLock::new(OpCodeTable::new_a64);

// =========================================================================
// Core safety: the decoder must never panic
// =========================================================================

proptest! {
    /// The decoder must handle every possible 32-bit value without panicking.
    #[test]
    fn decode_never_panics(opcode in any::<u32>()) {
        let _ = TABLE.decode(0x1000, opcode);
    }

    /// The raw_op_code field always matches the input.
    #[test]
    fn raw_opcode_roundtrips(opcode in any::<u32>()) {
        let decoded = TABLE.decode(0x1000, opcode);
        prop_assert_eq!(decoded.raw_op_code(), opcode);
    }

    /// The address field always matches the input.
    #[test]
    fn address_preserved(address in any::<u64>(), opcode in any::<u32>()) {
        let decoded = TABLE.decode(address, opcode);
        prop_assert_eq!(decoded.address(), address);
    }

    /// Register size is always a valid enum variant (Int32 or Int64 for GP,
    /// Simd64/Simd128 for SIMD).
    #[test]
    fn register_size_valid(opcode in any::<u32>()) {
        let decoded = TABLE.decode(0x1000, opcode);
        let size = decoded.base().register_size;
        prop_assert!(matches!(
            size,
            RegisterSize::Int32 | RegisterSize::Int64 | RegisterSize::Simd64 | RegisterSize::Simd128
        ));
    }
}

// =========================================================================
// Invariants on decoded GP register fields
// =========================================================================

proptest! {
    /// GP register indices (Rd, Rn) are always 0..=31.
    #[test]
    fn alu_imm_register_bounds(opcode in any::<u32>()) {
        let decoded = TABLE.decode(0x1000, opcode);
        if let OpCode::AluImm(ref v) = decoded {
            prop_assert!(v.alu.rd <= 31);
            prop_assert!(v.alu.rn <= 31);
        }
    }

    /// ALU shifted-register Rm is 0..=31, shift_type is valid.
    #[test]
    fn alu_rs_register_bounds(opcode in any::<u32>()) {
        let decoded = TABLE.decode(0x1000, opcode);
        if let OpCode::AluRs(ref v) = decoded {
            prop_assert!(v.alu.rd <= 31);
            prop_assert!(v.alu.rn <= 31);
            prop_assert!(v.rm <= 31);
        }
    }

    /// ALU extended-register Rm is 0..=31.
    #[test]
    fn alu_rx_register_bounds(opcode in any::<u32>()) {
        let decoded = TABLE.decode(0x1000, opcode);
        if let OpCode::AluRx(ref v) = decoded {
            prop_assert!(v.alu.rd <= 31);
            prop_assert!(v.alu.rn <= 31);
            prop_assert!(v.rm <= 31);
        }
    }

    /// Multiply: Rd, Rn, Rm, Ra all 0..=31.
    #[test]
    fn mul_register_bounds(opcode in any::<u32>()) {
        let decoded = TABLE.decode(0x1000, opcode);
        if let OpCode::Mul(ref v) = decoded {
            prop_assert!(v.alu.rd <= 31);
            prop_assert!(v.alu.rn <= 31);
            prop_assert!(v.rm <= 31);
            prop_assert!(v.ra <= 31);
        }
    }

    /// Conditional select: Rd, Rn, Rm all 0..=31.
    #[test]
    fn csel_register_bounds(opcode in any::<u32>()) {
        let decoded = TABLE.decode(0x1000, opcode);
        if let OpCode::Csel(ref v) = decoded {
            prop_assert!(v.rd <= 31);
            prop_assert!(v.rn <= 31);
            prop_assert!(v.rm <= 31);
        }
    }

    /// Memory: Rt, Rn always 0..=31.
    #[test]
    fn mem_imm_register_bounds(opcode in any::<u32>()) {
        let decoded = TABLE.decode(0x1000, opcode);
        if let OpCode::MemImm(ref v) = decoded {
            prop_assert!(v.mem.rt <= 31);
            prop_assert!(v.mem.rn <= 31);
        }
    }

    /// Memory pair: Rt, Rt2, Rn all 0..=31.
    #[test]
    fn mem_pair_register_bounds(opcode in any::<u32>()) {
        let decoded = TABLE.decode(0x1000, opcode);
        if let OpCode::MemPair(ref v) = decoded {
            prop_assert!(v.mem.rt <= 31);
            prop_assert!(v.mem.rn <= 31);
            prop_assert!(v.rt2 <= 31);
        }
    }

    /// SIMD register: Rd, Rn, Rm all 0..=31.
    #[test]
    fn simd_reg_register_bounds(opcode in any::<u32>()) {
        let decoded = TABLE.decode(0x1000, opcode);
        if let OpCode::SimdReg(ref v) = decoded {
            prop_assert!(v.simd.rd <= 31);
            prop_assert!(v.simd.rn <= 31);
            prop_assert!(v.rm <= 31);
        }
    }

    /// SIMD shift immediate: Rd, Rn 0..=31.
    #[test]
    fn simd_shimm_register_bounds(opcode in any::<u32>()) {
        let decoded = TABLE.decode(0x1000, opcode);
        if let OpCode::SimdShImm(ref v) = decoded {
            prop_assert!(v.simd.rd <= 31);
            prop_assert!(v.simd.rn <= 31);
        }
    }
}

// =========================================================================
// Structural invariant: base() always produces a valid InstName
// =========================================================================

proptest! {
    /// Every decoded instruction has a valid InstName (not a garbage value).
    /// Since InstName is a proper enum, this is guaranteed by the type system,
    /// but we additionally verify the Debug repr is non-empty.
    #[test]
    fn inst_name_is_valid(opcode in any::<u32>()) {
        let decoded = TABLE.decode(0x1000, opcode);
        let name = decoded.inst_name();
        let dbg = format!("{name:?}");
        prop_assert!(!dbg.is_empty());
    }
}

// =========================================================================
// Targeted fuzz: known instruction families
// =========================================================================

proptest! {
    /// ADD/SUB immediate: top 8 bits constrain the class, fuzz the rest.
    /// sf=X, op=X, S=X, 100010, sh, imm12, Rn, Rd
    #[test]
    fn add_sub_imm_family(
        sf in 0u32..=1,
        op in 0u32..=1,
        s in 0u32..=1,
        sh in 0u32..=1,
        imm12 in 0u32..=0xFFF,
        rn in 0u32..=31,
        rd in 0u32..=31,
    ) {
        let opcode = (sf << 31) | (op << 30) | (s << 29) | (0b100010 << 23)
            | (sh << 22) | (imm12 << 10) | (rn << 5) | rd;
        let decoded = TABLE.decode(0x1000, opcode);
        // Should decode to AluImm (ADD/SUB/ADDS/SUBS) or Undefined
        match &decoded {
            OpCode::AluImm(v) => {
                prop_assert_eq!(v.alu.rd, rd);
                prop_assert_eq!(v.alu.rn, rn);
            }
            OpCode::Undefined(_) => {} // shifted-form may be undefined
            other => prop_assert!(false, "Unexpected variant for add/sub imm: {other:?}"),
        }
    }

    /// Logical shifted register: sf, opc(2), 01010, shift(2), N, Rm, imm6, Rn, Rd
    #[test]
    fn logical_sr_family(
        sf in 0u32..=1,
        opc in 0u32..=3,
        shift in 0u32..=3,
        n in 0u32..=1,
        rm in 0u32..=31,
        imm6 in 0u32..=63,
        rn in 0u32..=31,
        rd in 0u32..=31,
    ) {
        let opcode = (sf << 31) | (opc << 29) | (0b01010 << 24) | (shift << 22)
            | (n << 21) | (rm << 16) | (imm6 << 10) | (rn << 5) | rd;
        let decoded = TABLE.decode(0x1000, opcode);
        match &decoded {
            OpCode::AluRs(v) => {
                prop_assert!(v.alu.rd <= 31);
                prop_assert!(v.alu.rn <= 31);
                prop_assert!(v.rm <= 31);
            }
            OpCode::Undefined(_) => {} // e.g. sf=0 with imm6>=32
            other => prop_assert!(false, "Unexpected variant for logical SR: {other:?}"),
        }
    }

    /// Data processing (1 source): sf, 1, S, 11010110, opcode2(5), opcode(6), Rn, Rd
    /// This covers CLZ, CLS, RBIT, REV, REV16, REV32.
    #[test]
    fn dp1src_family(
        sf in 0u32..=1,
        s in 0u32..=1,
        opcode2 in 0u32..=31,
        inner_op in 0u32..=63,
        rn in 0u32..=31,
        rd in 0u32..=31,
    ) {
        let opcode = (sf << 31) | (1 << 30) | (s << 29) | (0b11010110 << 21)
            | (opcode2 << 16) | (inner_op << 10) | (rn << 5) | rd;
        let decoded = TABLE.decode(0x1000, opcode);
        // Should decode to Alu, AluRs, or Undefined
        let base = decoded.base();
        prop_assert!(base.raw_op_code == opcode);
    }

    /// Load/store register (unsigned imm): size(2), 111, V, 01, opc(2), imm12, Rn, Rt
    #[test]
    fn ldst_uimm_family(
        size in 0u32..=3,
        v_bit in 0u32..=1,
        opc in 0u32..=3,
        imm12 in 0u32..=0xFFF,
        rn in 0u32..=31,
        rt in 0u32..=31,
    ) {
        let opcode = (size << 30) | (0b111 << 27) | (v_bit << 26) | (0b01 << 24)
            | (opc << 22) | (imm12 << 10) | (rn << 5) | rt;
        let decoded = TABLE.decode(0x1000, opcode);
        match &decoded {
            OpCode::MemImm(v) => {
                prop_assert!(v.mem.rt <= 31);
                prop_assert!(v.mem.rn <= 31);
            }
            OpCode::SimdMemImm(v) => {
                prop_assert!(v.mem.rt <= 31);
                prop_assert!(v.mem.rn <= 31);
            }
            OpCode::Undefined(_) => {}
            _ => {} // other memory variants possible
        }
    }

    /// SIMD data processing (3 same): 0, Q, U, 01110, size(2), 1, Rm, opcode(5), 1, Rn, Rd
    #[test]
    fn simd_3same_family(
        q in 0u32..=1,
        u in 0u32..=1,
        size in 0u32..=3,
        rm in 0u32..=31,
        inner_op in 0u32..=31,
        rn in 0u32..=31,
        rd in 0u32..=31,
    ) {
        let opcode = (q << 30) | (u << 29) | (0b01110 << 24) | (size << 22)
            | (1 << 21) | (rm << 16) | (inner_op << 11) | (1 << 10) | (rn << 5) | rd;
        let decoded = TABLE.decode(0x1000, opcode);
        match &decoded {
            OpCode::SimdReg(v) => {
                prop_assert!(v.simd.rd <= 31);
                prop_assert!(v.simd.rn <= 31);
                prop_assert!(v.rm <= 31);
            }
            OpCode::Undefined(_) => {}
            _ => {} // other SIMD variants
        }
    }
}

// =========================================================================
// Decode-decode idempotency: decoding same opcode twice gives same result
// =========================================================================

proptest! {
    #[test]
    fn decode_is_deterministic(opcode in any::<u32>()) {
        let a = TABLE.decode(0x1000, opcode);
        let b = TABLE.decode(0x1000, opcode);
        prop_assert_eq!(a.inst_name(), b.inst_name());
        prop_assert_eq!(a.raw_op_code(), b.raw_op_code());
        prop_assert_eq!(
            std::mem::discriminant(&a),
            std::mem::discriminant(&b),
            "Same opcode decoded to different variants"
        );
    }
}

// =========================================================================
// All-zeros and all-ones edge cases
// =========================================================================

#[test]
fn decode_all_zeros() {
    let decoded = TABLE.decode(0, 0x0000_0000);
    // All-zeros is UDF #0 on AArch64 (guaranteed by architecture to be undefined)
    let _ = decoded.inst_name();
    let _ = decoded.base();
}

#[test]
fn decode_all_ones() {
    let decoded = TABLE.decode(0, 0xFFFF_FFFF);
    let _ = decoded.inst_name();
    let _ = decoded.base();
}

#[test]
fn decode_nop() {
    let decoded = TABLE.decode(0, 0xD503_201F);
    assert_eq!(decoded.inst_name(), InstName::Nop);
}
