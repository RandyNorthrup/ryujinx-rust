// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Instruction encoding table and fast-lookup decoder for `AArch64`.
//!
//! The table maps instruction encoding patterns (represented as bitstrings)
//! to factory functions that decode the raw opcode word into a typed [`OpCode`].
//! Lookup uses a 4096-bucket hash table indexed by specific bits of the
//! instruction word, with linear probing within each bucket.

use super::inst_name::InstName;
use super::opcode::{self, MakeOp, OpCode};

/// Maximum number of fast-lookup buckets.
pub(super) const FAST_LOOKUP_SIZE: usize = 0x1000;

/// Instruction encoding entry: mask/value pair plus factory.
#[derive(Clone, Copy)]
struct InstInfo {
    mask: u32,
    value: u32,
    name: InstName,
    make_op: MakeOp,
}

/// `AArch64` instruction decoding table.
pub struct OpCodeTable {
    fast_lookup: Vec<Vec<InstInfo>>,
}

impl OpCodeTable {
    /// Build the A64 instruction table.
    #[must_use]
    pub fn new_a64() -> Self {
        let mut all = Vec::new();
        register_a64(&mut all);

        let mut fast_lookup: Vec<Vec<InstInfo>> = Vec::with_capacity(FAST_LOOKUP_SIZE);
        for _ in 0..FAST_LOOKUP_SIZE {
            fast_lookup.push(Vec::new());
        }

        for info in &all {
            let projected_mask = fast_lookup_index_a(info.mask);
            let projected_value = fast_lookup_index_a(info.value);

            for (index, bucket) in fast_lookup.iter_mut().enumerate() {
                if (index & projected_mask) == projected_value {
                    bucket.push(*info);
                }
            }
        }

        Self { fast_lookup }
    }

    /// Look up an A64 instruction by its raw encoding.
    ///
    /// Returns the decoded [`OpCode`], or [`OpCode::Undefined`] if not recognized.
    #[must_use]
    pub fn decode(&self, address: u64, op_code: u32) -> OpCode {
        let bucket = &self.fast_lookup[fast_lookup_index_a(op_code)];
        for info in bucket {
            if (op_code & info.mask) == info.value {
                return (info.make_op)(info.name, address, op_code);
            }
        }
        OpCode::undefined(address, op_code)
    }

    /// Number of entries in the table (for testing/diagnostics).
    #[must_use]
    pub fn entry_count(&self) -> usize {
        self.fast_lookup.iter().map(std::vec::Vec::len).sum()
    }

    /// The `InstName` the encoding table maps `op_code` to, *before* the
    /// per-`OpCode` constructor applies its own reserved-field validation
    /// (which can further demote a table match to [`InstName::Und`]).
    ///
    /// This isolates the encoding table itself — the layer regenerated verbatim
    /// from the reference `OpCodeTable.cs` — from the orthogonal constructor
    /// layer, so the differential parity test exercises exactly the table.
    #[cfg(test)]
    fn table_inst_name(&self, op_code: u32) -> InstName {
        let bucket = &self.fast_lookup[fast_lookup_index_a(op_code)];
        for info in bucket {
            if (op_code & info.mask) == info.value {
                return info.name;
            }
        }
        InstName::Und
    }
}

/// A32/A64 bucket index: bits [13:10] | bits [29:22].
pub(super) const fn fast_lookup_index_a(value: u32) -> usize {
    (((value >> 10) & 0x00F) | ((value >> 18) & 0xFF0)) as usize
}

// ---------------------------------------------------------------------------
// Encoding pattern parser
// ---------------------------------------------------------------------------

/// Parse a bitstring encoding pattern and push entries into the list.
///
/// Pattern characters:
/// - `1` / `0`: fixed bits (contribute to mask and value)
/// - `x`: variable bits (don't-care, masked out)
/// - `<`: variable bits where NOT all `<` bits being 1 is valid
/// - `>`: variable bits where NOT all `>` bits being 0 is valid
fn set(encoding: &str, list: &mut Vec<InstInfo>, name: InstName, make_op: MakeOp) {
    parse_encoding(encoding, &mut |mask, value| {
        list.push(InstInfo {
            mask,
            value,
            name,
            make_op,
        });
    });
}

/// Parse a bitstring encoding pattern and invoke `emit` for each
/// (mask, value) pair that it produces.
///
/// This is the shared engine behind both A64 and A32/T32 table setters.
pub(super) fn parse_encoding(encoding: &str, emit: &mut impl FnMut(u32, u32)) {
    let bytes = encoding.as_bytes();
    let len = bytes.len();
    assert!(len == 32, "encoding must be 32 characters, got {len}");

    let mut value: u32 = 0;
    let mut x_mask: u32 = 0;
    let mut x_bits: usize = 0;
    let mut x_pos = [0u32; 32];
    let mut blacklisted: u32 = 0;

    for (index, &ch) in bytes.iter().enumerate() {
        #[allow(clippy::cast_possible_truncation)]
        let bit = (len - 1 - index) as u32;
        match ch {
            b'1' => value |= 1 << bit,
            b'0' => {}
            b'x' => x_mask |= 1 << bit,
            b'>' => {
                x_pos[x_bits] = bit;
                x_bits += 1;
            }
            b'<' => {
                x_pos[x_bits] = bit;
                x_bits += 1;
                blacklisted |= 1 << bit;
            }
            _ => panic!("Invalid encoding character: {}", ch as char),
        }
    }

    let mask = !x_mask;

    if x_bits == 0 {
        emit(mask, value);
        return;
    }

    for index in 0..(1u32 << x_bits) {
        let mut bits = 0u32;
        for (x, &pos) in x_pos.iter().enumerate().take(x_bits) {
            bits |= ((index >> x) & 1) << pos;
        }
        if bits != blacklisted {
            emit(mask, value | bits);
        }
    }
}

// ---------------------------------------------------------------------------
// A64 instruction table registration
//
// Generated faithfully from ARMeilleure `Decoders/OpCodeTable.cs` (`SetA64`):
// every encoding pattern, `InstName`, and `OpCode` factory matches the
// original byte-for-byte and in the original order, so decode resolution
// (including reserved-encoding exclusions via `<`/`>` and overlap ordering)
// is identical to the reference decoder.
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_lines)]
fn register_a64(list: &mut Vec<InstInfo>) {
    use opcode::{
        OpCodeAdr, OpCodeAlu, OpCodeAluBinary, OpCodeAluImm, OpCodeAluRs, OpCodeAluRx,
        OpCodeBImmAl, OpCodeBImmCmp, OpCodeBImmCond, OpCodeBImmTest, OpCodeBReg, OpCodeBfm,
        OpCodeCcmpImm, OpCodeCcmpReg, OpCodeCsel, OpCodeException, OpCodeMemEx, OpCodeMemImm,
        OpCodeMemLit, OpCodeMemPair, OpCodeMemReg, OpCodeMov, OpCodeMul, OpCodeSystem,
    };

    // -- Base --
    set(
        "x0011010000xxxxx000000xxxxxxxxxx",
        list,
        InstName::Adc,
        OpCodeAluRs::create,
    );
    set(
        "x0111010000xxxxx000000xxxxxxxxxx",
        list,
        InstName::Adcs,
        OpCodeAluRs::create,
    );
    set(
        "x00100010xxxxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Add,
        OpCodeAluImm::create,
    );
    set(
        "00001011<<0xxxxx0xxxxxxxxxxxxxxx",
        list,
        InstName::Add,
        OpCodeAluRs::create,
    );
    set(
        "10001011<<0xxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Add,
        OpCodeAluRs::create,
    );
    set(
        "x0001011001xxxxxxxx0xxxxxxxxxxxx",
        list,
        InstName::Add,
        OpCodeAluRx::create,
    );
    set(
        "x0001011001xxxxxxxx100xxxxxxxxxx",
        list,
        InstName::Add,
        OpCodeAluRx::create,
    );
    set(
        "x01100010xxxxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Adds,
        OpCodeAluImm::create,
    );
    set(
        "00101011<<0xxxxx0xxxxxxxxxxxxxxx",
        list,
        InstName::Adds,
        OpCodeAluRs::create,
    );
    set(
        "10101011<<0xxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Adds,
        OpCodeAluRs::create,
    );
    set(
        "x0101011001xxxxxxxx0xxxxxxxxxxxx",
        list,
        InstName::Adds,
        OpCodeAluRx::create,
    );
    set(
        "x0101011001xxxxxxxx100xxxxxxxxxx",
        list,
        InstName::Adds,
        OpCodeAluRx::create,
    );
    set(
        "0xx10000xxxxxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Adr,
        OpCodeAdr::create,
    );
    set(
        "1xx10000xxxxxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Adrp,
        OpCodeAdr::create,
    );
    set(
        "0001001000xxxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::And,
        OpCodeAluImm::create,
    );
    set(
        "100100100xxxxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::And,
        OpCodeAluImm::create,
    );
    set(
        "00001010xx0xxxxx0xxxxxxxxxxxxxxx",
        list,
        InstName::And,
        OpCodeAluRs::create,
    );
    set(
        "10001010xx0xxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::And,
        OpCodeAluRs::create,
    );
    set(
        "0111001000xxxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Ands,
        OpCodeAluImm::create,
    );
    set(
        "111100100xxxxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Ands,
        OpCodeAluImm::create,
    );
    set(
        "01101010xx0xxxxx0xxxxxxxxxxxxxxx",
        list,
        InstName::Ands,
        OpCodeAluRs::create,
    );
    set(
        "11101010xx0xxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Ands,
        OpCodeAluRs::create,
    );
    set(
        "x0011010110xxxxx001010xxxxxxxxxx",
        list,
        InstName::Asrv,
        OpCodeAluRs::create,
    );
    set(
        "000101xxxxxxxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::B,
        OpCodeBImmAl::create,
    );
    set(
        "01010100xxxxxxxxxxxxxxxxxxx0xxxx",
        list,
        InstName::B_Cond,
        OpCodeBImmCond::create,
    );
    set(
        "00110011000xxxxx0xxxxxxxxxxxxxxx",
        list,
        InstName::Bfm,
        OpCodeBfm::create,
    );
    set(
        "1011001101xxxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Bfm,
        OpCodeBfm::create,
    );
    set(
        "00001010xx1xxxxx0xxxxxxxxxxxxxxx",
        list,
        InstName::Bic,
        OpCodeAluRs::create,
    );
    set(
        "10001010xx1xxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Bic,
        OpCodeAluRs::create,
    );
    set(
        "01101010xx1xxxxx0xxxxxxxxxxxxxxx",
        list,
        InstName::Bics,
        OpCodeAluRs::create,
    );
    set(
        "11101010xx1xxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Bics,
        OpCodeAluRs::create,
    );
    set(
        "100101xxxxxxxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Bl,
        OpCodeBImmAl::create,
    );
    set(
        "1101011000111111000000xxxxx00000",
        list,
        InstName::Blr,
        OpCodeBReg::create,
    );
    set(
        "1101011000011111000000xxxxx00000",
        list,
        InstName::Br,
        OpCodeBReg::create,
    );
    set(
        "11010100001xxxxxxxxxxxxxxxx00000",
        list,
        InstName::Brk,
        OpCodeException::create,
    );
    set(
        "x0110101xxxxxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Cbnz,
        OpCodeBImmCmp::create,
    );
    set(
        "x0110100xxxxxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Cbz,
        OpCodeBImmCmp::create,
    );
    set(
        "x0111010010xxxxxxxxx10xxxxx0xxxx",
        list,
        InstName::Ccmn,
        OpCodeCcmpImm::create,
    );
    set(
        "x0111010010xxxxxxxxx00xxxxx0xxxx",
        list,
        InstName::Ccmn,
        OpCodeCcmpReg::create,
    );
    set(
        "x1111010010xxxxxxxxx10xxxxx0xxxx",
        list,
        InstName::Ccmp,
        OpCodeCcmpImm::create,
    );
    set(
        "x1111010010xxxxxxxxx00xxxxx0xxxx",
        list,
        InstName::Ccmp,
        OpCodeCcmpReg::create,
    );
    set(
        "11010101000000110011xxxx01011111",
        list,
        InstName::Clrex,
        OpCodeSystem::create,
    );
    set(
        "x101101011000000000101xxxxxxxxxx",
        list,
        InstName::Cls,
        OpCodeAlu::create,
    );
    set(
        "x101101011000000000100xxxxxxxxxx",
        list,
        InstName::Clz,
        OpCodeAlu::create,
    );
    set(
        "00011010110xxxxx010000xxxxxxxxxx",
        list,
        InstName::Crc32b,
        OpCodeAluBinary::create,
    );
    set(
        "00011010110xxxxx010001xxxxxxxxxx",
        list,
        InstName::Crc32h,
        OpCodeAluBinary::create,
    );
    set(
        "00011010110xxxxx010010xxxxxxxxxx",
        list,
        InstName::Crc32w,
        OpCodeAluBinary::create,
    );
    set(
        "10011010110xxxxx010011xxxxxxxxxx",
        list,
        InstName::Crc32x,
        OpCodeAluBinary::create,
    );
    set(
        "00011010110xxxxx010100xxxxxxxxxx",
        list,
        InstName::Crc32cb,
        OpCodeAluBinary::create,
    );
    set(
        "00011010110xxxxx010101xxxxxxxxxx",
        list,
        InstName::Crc32ch,
        OpCodeAluBinary::create,
    );
    set(
        "00011010110xxxxx010110xxxxxxxxxx",
        list,
        InstName::Crc32cw,
        OpCodeAluBinary::create,
    );
    set(
        "10011010110xxxxx010111xxxxxxxxxx",
        list,
        InstName::Crc32cx,
        OpCodeAluBinary::create,
    );
    set(
        "11010101000000110010001010011111",
        list,
        InstName::Csdb,
        OpCodeSystem::create,
    );
    set(
        "x0011010100xxxxxxxxx00xxxxxxxxxx",
        list,
        InstName::Csel,
        OpCodeCsel::create,
    );
    set(
        "x0011010100xxxxxxxxx01xxxxxxxxxx",
        list,
        InstName::Csinc,
        OpCodeCsel::create,
    );
    set(
        "x1011010100xxxxxxxxx00xxxxxxxxxx",
        list,
        InstName::Csinv,
        OpCodeCsel::create,
    );
    set(
        "x1011010100xxxxxxxxx01xxxxxxxxxx",
        list,
        InstName::Csneg,
        OpCodeCsel::create,
    );
    set(
        "11010101000000110011xxxx10111111",
        list,
        InstName::Dmb,
        OpCodeSystem::create,
    );
    set(
        "11010101000000110011xxxx10011111",
        list,
        InstName::Dsb,
        OpCodeSystem::create,
    );
    set(
        "01001010xx1xxxxx0xxxxxxxxxxxxxxx",
        list,
        InstName::Eon,
        OpCodeAluRs::create,
    );
    set(
        "11001010xx1xxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Eon,
        OpCodeAluRs::create,
    );
    set(
        "0101001000xxxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Eor,
        OpCodeAluImm::create,
    );
    set(
        "110100100xxxxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Eor,
        OpCodeAluImm::create,
    );
    set(
        "01001010xx0xxxxx0xxxxxxxxxxxxxxx",
        list,
        InstName::Eor,
        OpCodeAluRs::create,
    );
    set(
        "11001010xx0xxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Eor,
        OpCodeAluRs::create,
    );
    set(
        "00010011100xxxxx0xxxxxxxxxxxxxxx",
        list,
        InstName::Extr,
        OpCodeAluRs::create,
    );
    set(
        "10010011110xxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Extr,
        OpCodeAluRs::create,
    );
    set(
        "11010101000000110010000011011111",
        list,
        InstName::Hint,
        OpCodeSystem::create,
    ); // Reserved Hint
    set(
        "11010101000000110010000011111111",
        list,
        InstName::Hint,
        OpCodeSystem::create,
    ); // Reserved Hint
    set(
        "110101010000001100100001xxx11111",
        list,
        InstName::Hint,
        OpCodeSystem::create,
    ); // Reserved Hint
    set(
        "1101010100000011001000100xx11111",
        list,
        InstName::Hint,
        OpCodeSystem::create,
    ); // Reserved Hint
    set(
        "1101010100000011001000101>>11111",
        list,
        InstName::Hint,
        OpCodeSystem::create,
    ); // Reserved Hint
    set(
        "110101010000001100100011xxx11111",
        list,
        InstName::Hint,
        OpCodeSystem::create,
    ); // Reserved Hint
    set(
        "11010101000000110010>>xxxxx11111",
        list,
        InstName::Hint,
        OpCodeSystem::create,
    ); // Reserved Hint
    set(
        "11010101000000110011xxxx11011111",
        list,
        InstName::Isb,
        OpCodeSystem::create,
    );
    set(
        "xx001000110xxxxx1xxxxxxxxxxxxxxx",
        list,
        InstName::Ldar,
        OpCodeMemEx::create,
    );
    set(
        "1x001000011xxxxx1xxxxxxxxxxxxxxx",
        list,
        InstName::Ldaxp,
        OpCodeMemEx::create,
    );
    set(
        "xx001000010xxxxx1xxxxxxxxxxxxxxx",
        list,
        InstName::Ldaxr,
        OpCodeMemEx::create,
    );
    set(
        "<<10100xx1xxxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Ldp,
        OpCodeMemPair::create,
    );
    set(
        "xx111000010xxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Ldr,
        OpCodeMemImm::create,
    );
    set(
        "xx11100101xxxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Ldr,
        OpCodeMemImm::create,
    );
    set(
        "xx111000011xxxxxxxxx10xxxxxxxxxx",
        list,
        InstName::Ldr,
        OpCodeMemReg::create,
    );
    set(
        "xx011000xxxxxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Ldr_Literal,
        OpCodeMemLit::create,
    );
    set(
        "0x1110001x0xxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Ldrs,
        OpCodeMemImm::create,
    );
    set(
        "0x1110011xxxxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Ldrs,
        OpCodeMemImm::create,
    );
    set(
        "10111000100xxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Ldrs,
        OpCodeMemImm::create,
    );
    set(
        "1011100110xxxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Ldrs,
        OpCodeMemImm::create,
    );
    set(
        "0x1110001x1xxxxxxxxx10xxxxxxxxxx",
        list,
        InstName::Ldrs,
        OpCodeMemReg::create,
    );
    set(
        "10111000101xxxxxxxxx10xxxxxxxxxx",
        list,
        InstName::Ldrs,
        OpCodeMemReg::create,
    );
    set(
        "xx001000010xxxxx0xxxxxxxxxxxxxxx",
        list,
        InstName::Ldxr,
        OpCodeMemEx::create,
    );
    set(
        "1x001000011xxxxx0xxxxxxxxxxxxxxx",
        list,
        InstName::Ldxp,
        OpCodeMemEx::create,
    );
    set(
        "x0011010110xxxxx001000xxxxxxxxxx",
        list,
        InstName::Lslv,
        OpCodeAluRs::create,
    );
    set(
        "x0011010110xxxxx001001xxxxxxxxxx",
        list,
        InstName::Lsrv,
        OpCodeAluRs::create,
    );
    set(
        "x0011011000xxxxx0xxxxxxxxxxxxxxx",
        list,
        InstName::Madd,
        OpCodeMul::create,
    );
    set(
        "0111001010xxxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Movk,
        OpCodeMov::create,
    );
    set(
        "111100101xxxxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Movk,
        OpCodeMov::create,
    );
    set(
        "0001001010xxxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Movn,
        OpCodeMov::create,
    );
    set(
        "100100101xxxxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Movn,
        OpCodeMov::create,
    );
    set(
        "0101001010xxxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Movz,
        OpCodeMov::create,
    );
    set(
        "110100101xxxxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Movz,
        OpCodeMov::create,
    );
    set(
        "110101010011xxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Mrs,
        OpCodeSystem::create,
    );
    set(
        "110101010001xxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Msr,
        OpCodeSystem::create,
    );
    set(
        "x0011011000xxxxx1xxxxxxxxxxxxxxx",
        list,
        InstName::Msub,
        OpCodeMul::create,
    );
    set(
        "11010101000000110010000000011111",
        list,
        InstName::Nop,
        OpCodeSystem::create,
    );
    set(
        "00101010xx1xxxxx0xxxxxxxxxxxxxxx",
        list,
        InstName::Orn,
        OpCodeAluRs::create,
    );
    set(
        "10101010xx1xxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Orn,
        OpCodeAluRs::create,
    );
    set(
        "0011001000xxxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Orr,
        OpCodeAluImm::create,
    );
    set(
        "101100100xxxxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Orr,
        OpCodeAluImm::create,
    );
    set(
        "00101010xx0xxxxx0xxxxxxxxxxxxxxx",
        list,
        InstName::Orr,
        OpCodeAluRs::create,
    );
    set(
        "10101010xx0xxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Orr,
        OpCodeAluRs::create,
    );
    set(
        "1111100110xxxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Prfm,
        OpCodeMemImm::create,
    ); // immediate
    set(
        "11111000100xxxxxxxxx00xxxxxxxxxx",
        list,
        InstName::Prfm,
        OpCodeMemImm::create,
    ); // prfum (unscaled offset)
    set(
        "11011000xxxxxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Prfm,
        OpCodeMemLit::create,
    ); // literal
    set(
        "11111000101xxxxxxxxx10xxxxxxxxxx",
        list,
        InstName::Prfm,
        OpCodeMemReg::create,
    ); // register
    set(
        "x101101011000000000000xxxxxxxxxx",
        list,
        InstName::Rbit,
        OpCodeAlu::create,
    );
    set(
        "1101011001011111000000xxxxx00000",
        list,
        InstName::Ret,
        OpCodeBReg::create,
    );
    set(
        "x101101011000000000001xxxxxxxxxx",
        list,
        InstName::Rev16,
        OpCodeAlu::create,
    );
    set(
        "x101101011000000000010xxxxxxxxxx",
        list,
        InstName::Rev32,
        OpCodeAlu::create,
    );
    set(
        "1101101011000000000011xxxxxxxxxx",
        list,
        InstName::Rev64,
        OpCodeAlu::create,
    );
    set(
        "x0011010110xxxxx001011xxxxxxxxxx",
        list,
        InstName::Rorv,
        OpCodeAluRs::create,
    );
    set(
        "x1011010000xxxxx000000xxxxxxxxxx",
        list,
        InstName::Sbc,
        OpCodeAluRs::create,
    );
    set(
        "x1111010000xxxxx000000xxxxxxxxxx",
        list,
        InstName::Sbcs,
        OpCodeAluRs::create,
    );
    set(
        "00010011000xxxxx0xxxxxxxxxxxxxxx",
        list,
        InstName::Sbfm,
        OpCodeBfm::create,
    );
    set(
        "1001001101xxxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Sbfm,
        OpCodeBfm::create,
    );
    set(
        "x0011010110xxxxx000011xxxxxxxxxx",
        list,
        InstName::Sdiv,
        OpCodeAluBinary::create,
    );
    set(
        "11010101000000110010000010011111",
        list,
        InstName::Sev,
        OpCodeSystem::create,
    );
    set(
        "11010101000000110010000010111111",
        list,
        InstName::Sevl,
        OpCodeSystem::create,
    );
    set(
        "10011011001xxxxx0xxxxxxxxxxxxxxx",
        list,
        InstName::Smaddl,
        OpCodeMul::create,
    );
    set(
        "10011011001xxxxx1xxxxxxxxxxxxxxx",
        list,
        InstName::Smsubl,
        OpCodeMul::create,
    );
    set(
        "10011011010xxxxx0xxxxxxxxxxxxxxx",
        list,
        InstName::Smulh,
        OpCodeMul::create,
    );
    set(
        "xx001000100xxxxx1xxxxxxxxxxxxxxx",
        list,
        InstName::Stlr,
        OpCodeMemEx::create,
    );
    set(
        "1x001000001xxxxx1xxxxxxxxxxxxxxx",
        list,
        InstName::Stlxp,
        OpCodeMemEx::create,
    );
    set(
        "xx001000000xxxxx1xxxxxxxxxxxxxxx",
        list,
        InstName::Stlxr,
        OpCodeMemEx::create,
    );
    set(
        "x010100xx0xxxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Stp,
        OpCodeMemPair::create,
    );
    set(
        "xx111000000xxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Str,
        OpCodeMemImm::create,
    );
    set(
        "xx11100100xxxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Str,
        OpCodeMemImm::create,
    );
    set(
        "xx111000001xxxxxxxxx10xxxxxxxxxx",
        list,
        InstName::Str,
        OpCodeMemReg::create,
    );
    set(
        "1x001000001xxxxx0xxxxxxxxxxxxxxx",
        list,
        InstName::Stxp,
        OpCodeMemEx::create,
    );
    set(
        "xx001000000xxxxx0xxxxxxxxxxxxxxx",
        list,
        InstName::Stxr,
        OpCodeMemEx::create,
    );
    set(
        "x10100010xxxxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Sub,
        OpCodeAluImm::create,
    );
    set(
        "01001011<<0xxxxx0xxxxxxxxxxxxxxx",
        list,
        InstName::Sub,
        OpCodeAluRs::create,
    );
    set(
        "11001011<<0xxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Sub,
        OpCodeAluRs::create,
    );
    set(
        "x1001011001xxxxxxxx0xxxxxxxxxxxx",
        list,
        InstName::Sub,
        OpCodeAluRx::create,
    );
    set(
        "x1001011001xxxxxxxx100xxxxxxxxxx",
        list,
        InstName::Sub,
        OpCodeAluRx::create,
    );
    set(
        "x11100010xxxxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Subs,
        OpCodeAluImm::create,
    );
    set(
        "01101011<<0xxxxx0xxxxxxxxxxxxxxx",
        list,
        InstName::Subs,
        OpCodeAluRs::create,
    );
    set(
        "11101011<<0xxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Subs,
        OpCodeAluRs::create,
    );
    set(
        "x1101011001xxxxxxxx0xxxxxxxxxxxx",
        list,
        InstName::Subs,
        OpCodeAluRx::create,
    );
    set(
        "x1101011001xxxxxxxx100xxxxxxxxxx",
        list,
        InstName::Subs,
        OpCodeAluRx::create,
    );
    set(
        "11010100000xxxxxxxxxxxxxxxx00001",
        list,
        InstName::Svc,
        OpCodeException::create,
    );
    set(
        "1101010100001xxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Sys,
        OpCodeSystem::create,
    );
    set(
        "x0110111xxxxxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Tbnz,
        OpCodeBImmTest::create,
    );
    set(
        "x0110110xxxxxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Tbz,
        OpCodeBImmTest::create,
    );
    set(
        "01010011000xxxxx0xxxxxxxxxxxxxxx",
        list,
        InstName::Ubfm,
        OpCodeBfm::create,
    );
    set(
        "1101001101xxxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Ubfm,
        OpCodeBfm::create,
    );
    set(
        "x0011010110xxxxx000010xxxxxxxxxx",
        list,
        InstName::Udiv,
        OpCodeAluBinary::create,
    );
    set(
        "10011011101xxxxx0xxxxxxxxxxxxxxx",
        list,
        InstName::Umaddl,
        OpCodeMul::create,
    );
    set(
        "10011011101xxxxx1xxxxxxxxxxxxxxx",
        list,
        InstName::Umsubl,
        OpCodeMul::create,
    );
    set(
        "10011011110xxxxx0xxxxxxxxxxxxxxx",
        list,
        InstName::Umulh,
        OpCodeMul::create,
    );
    set(
        "11010101000000110010000001011111",
        list,
        InstName::Wfe,
        OpCodeSystem::create,
    );
    set(
        "11010101000000110010000001111111",
        list,
        InstName::Wfi,
        OpCodeSystem::create,
    );
    set(
        "11010101000000110010000000111111",
        list,
        InstName::Yield,
        OpCodeSystem::create,
    );

    register_a64_simd(list);
}

#[allow(clippy::too_many_lines)]
fn register_a64_simd(list: &mut Vec<InstInfo>) {
    use opcode::{
        OpCodeSimd, OpCodeSimdCvt, OpCodeSimdExt, OpCodeSimdFcond, OpCodeSimdFmov, OpCodeSimdImm,
        OpCodeSimdIns, OpCodeSimdMemImm, OpCodeSimdMemLit, OpCodeSimdMemMs, OpCodeSimdMemPair,
        OpCodeSimdMemReg, OpCodeSimdMemSs, OpCodeSimdReg, OpCodeSimdRegElem, OpCodeSimdRegElemF,
        OpCodeSimdShImm, OpCodeSimdTbl,
    };

    // -- FP & SIMD --
    set(
        "0101111011100000101110xxxxxxxxxx",
        list,
        InstName::Abs_S,
        OpCodeSimd::create,
    );
    set(
        "0>001110<<100000101110xxxxxxxxxx",
        list,
        InstName::Abs_V,
        OpCodeSimd::create,
    );
    set(
        "01011110111xxxxx100001xxxxxxxxxx",
        list,
        InstName::Add_S,
        OpCodeSimdReg::create,
    );
    set(
        "0>001110<<1xxxxx100001xxxxxxxxxx",
        list,
        InstName::Add_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x001110<<1xxxxx010000xxxxxxxxxx",
        list,
        InstName::Addhn_V,
        OpCodeSimdReg::create,
    );
    set(
        "0101111011110001101110xxxxxxxxxx",
        list,
        InstName::Addp_S,
        OpCodeSimd::create,
    );
    set(
        "0>001110<<1xxxxx101111xxxxxxxxxx",
        list,
        InstName::Addp_V,
        OpCodeSimdReg::create,
    );
    set(
        "000011100x110001101110xxxxxxxxxx",
        list,
        InstName::Addv_V,
        OpCodeSimd::create,
    );
    set(
        "01001110<<110001101110xxxxxxxxxx",
        list,
        InstName::Addv_V,
        OpCodeSimd::create,
    );
    set(
        "0100111000101000010110xxxxxxxxxx",
        list,
        InstName::Aesd_V,
        OpCodeSimd::create,
    );
    set(
        "0100111000101000010010xxxxxxxxxx",
        list,
        InstName::Aese_V,
        OpCodeSimd::create,
    );
    set(
        "0100111000101000011110xxxxxxxxxx",
        list,
        InstName::Aesimc_V,
        OpCodeSimd::create,
    );
    set(
        "0100111000101000011010xxxxxxxxxx",
        list,
        InstName::Aesmc_V,
        OpCodeSimd::create,
    );
    set(
        "0x001110001xxxxx000111xxxxxxxxxx",
        list,
        InstName::And_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x001110011xxxxx000111xxxxxxxxxx",
        list,
        InstName::Bic_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x10111100000xxx0xx101xxxxxxxxxx",
        list,
        InstName::Bic_Vi,
        OpCodeSimdImm::create,
    );
    set(
        "0x10111100000xxx10x101xxxxxxxxxx",
        list,
        InstName::Bic_Vi,
        OpCodeSimdImm::create,
    );
    set(
        "0x101110111xxxxx000111xxxxxxxxxx",
        list,
        InstName::Bif_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x101110101xxxxx000111xxxxxxxxxx",
        list,
        InstName::Bit_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x101110011xxxxx000111xxxxxxxxxx",
        list,
        InstName::Bsl_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x001110<<100000010010xxxxxxxxxx",
        list,
        InstName::Cls_V,
        OpCodeSimd::create,
    );
    set(
        "0x101110<<100000010010xxxxxxxxxx",
        list,
        InstName::Clz_V,
        OpCodeSimd::create,
    );
    set(
        "01111110111xxxxx100011xxxxxxxxxx",
        list,
        InstName::Cmeq_S,
        OpCodeSimdReg::create,
    );
    set(
        "0101111011100000100110xxxxxxxxxx",
        list,
        InstName::Cmeq_S,
        OpCodeSimd::create,
    );
    set(
        "0>101110<<1xxxxx100011xxxxxxxxxx",
        list,
        InstName::Cmeq_V,
        OpCodeSimdReg::create,
    );
    set(
        "0>001110<<100000100110xxxxxxxxxx",
        list,
        InstName::Cmeq_V,
        OpCodeSimd::create,
    );
    set(
        "01011110111xxxxx001111xxxxxxxxxx",
        list,
        InstName::Cmge_S,
        OpCodeSimdReg::create,
    );
    set(
        "0111111011100000100010xxxxxxxxxx",
        list,
        InstName::Cmge_S,
        OpCodeSimd::create,
    );
    set(
        "0>001110<<1xxxxx001111xxxxxxxxxx",
        list,
        InstName::Cmge_V,
        OpCodeSimdReg::create,
    );
    set(
        "0>101110<<100000100010xxxxxxxxxx",
        list,
        InstName::Cmge_V,
        OpCodeSimd::create,
    );
    set(
        "01011110111xxxxx001101xxxxxxxxxx",
        list,
        InstName::Cmgt_S,
        OpCodeSimdReg::create,
    );
    set(
        "0101111011100000100010xxxxxxxxxx",
        list,
        InstName::Cmgt_S,
        OpCodeSimd::create,
    );
    set(
        "0>001110<<1xxxxx001101xxxxxxxxxx",
        list,
        InstName::Cmgt_V,
        OpCodeSimdReg::create,
    );
    set(
        "0>001110<<100000100010xxxxxxxxxx",
        list,
        InstName::Cmgt_V,
        OpCodeSimd::create,
    );
    set(
        "01111110111xxxxx001101xxxxxxxxxx",
        list,
        InstName::Cmhi_S,
        OpCodeSimdReg::create,
    );
    set(
        "0>101110<<1xxxxx001101xxxxxxxxxx",
        list,
        InstName::Cmhi_V,
        OpCodeSimdReg::create,
    );
    set(
        "01111110111xxxxx001111xxxxxxxxxx",
        list,
        InstName::Cmhs_S,
        OpCodeSimdReg::create,
    );
    set(
        "0>101110<<1xxxxx001111xxxxxxxxxx",
        list,
        InstName::Cmhs_V,
        OpCodeSimdReg::create,
    );
    set(
        "0111111011100000100110xxxxxxxxxx",
        list,
        InstName::Cmle_S,
        OpCodeSimd::create,
    );
    set(
        "0>101110<<100000100110xxxxxxxxxx",
        list,
        InstName::Cmle_V,
        OpCodeSimd::create,
    );
    set(
        "0101111011100000101010xxxxxxxxxx",
        list,
        InstName::Cmlt_S,
        OpCodeSimd::create,
    );
    set(
        "0>001110<<100000101010xxxxxxxxxx",
        list,
        InstName::Cmlt_V,
        OpCodeSimd::create,
    );
    set(
        "01011110111xxxxx100011xxxxxxxxxx",
        list,
        InstName::Cmtst_S,
        OpCodeSimdReg::create,
    );
    set(
        "0>001110<<1xxxxx100011xxxxxxxxxx",
        list,
        InstName::Cmtst_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x00111000100000010110xxxxxxxxxx",
        list,
        InstName::Cnt_V,
        OpCodeSimd::create,
    );
    set(
        "0>001110000x<>>>000011xxxxxxxxxx",
        list,
        InstName::Dup_Gp,
        OpCodeSimdIns::create,
    );
    set(
        "01011110000xxxxx000001xxxxxxxxxx",
        list,
        InstName::Dup_S,
        OpCodeSimdIns::create,
    );
    set(
        "0>001110000x<>>>000001xxxxxxxxxx",
        list,
        InstName::Dup_V,
        OpCodeSimdIns::create,
    );
    set(
        "0x101110001xxxxx000111xxxxxxxxxx",
        list,
        InstName::Eor_V,
        OpCodeSimdReg::create,
    );
    set(
        "0>101110000xxxxx0<xxx0xxxxxxxxxx",
        list,
        InstName::Ext_V,
        OpCodeSimdExt::create,
    );
    set(
        "011111101x1xxxxx110101xxxxxxxxxx",
        list,
        InstName::Fabd_S,
        OpCodeSimdReg::create,
    );
    set(
        "0>1011101<1xxxxx110101xxxxxxxxxx",
        list,
        InstName::Fabd_V,
        OpCodeSimdReg::create,
    );
    set(
        "000111100x100000110000xxxxxxxxxx",
        list,
        InstName::Fabs_S,
        OpCodeSimd::create,
    );
    set(
        "0>0011101<100000111110xxxxxxxxxx",
        list,
        InstName::Fabs_V,
        OpCodeSimd::create,
    );
    set(
        "011111100x1xxxxx111011xxxxxxxxxx",
        list,
        InstName::Facge_S,
        OpCodeSimdReg::create,
    );
    set(
        "0>1011100<1xxxxx111011xxxxxxxxxx",
        list,
        InstName::Facge_V,
        OpCodeSimdReg::create,
    );
    set(
        "011111101x1xxxxx111011xxxxxxxxxx",
        list,
        InstName::Facgt_S,
        OpCodeSimdReg::create,
    );
    set(
        "0>1011101<1xxxxx111011xxxxxxxxxx",
        list,
        InstName::Facgt_V,
        OpCodeSimdReg::create,
    );
    set(
        "000111100x1xxxxx001010xxxxxxxxxx",
        list,
        InstName::Fadd_S,
        OpCodeSimdReg::create,
    );
    set(
        "0>0011100<1xxxxx110101xxxxxxxxxx",
        list,
        InstName::Fadd_V,
        OpCodeSimdReg::create,
    );
    set(
        "011111100x110000110110xxxxxxxxxx",
        list,
        InstName::Faddp_S,
        OpCodeSimd::create,
    );
    set(
        "0>1011100<1xxxxx110101xxxxxxxxxx",
        list,
        InstName::Faddp_V,
        OpCodeSimdReg::create,
    );
    set(
        "000111100x1xxxxxxxxx01xxxxx0xxxx",
        list,
        InstName::Fccmp_S,
        OpCodeSimdFcond::create,
    );
    set(
        "000111100x1xxxxxxxxx01xxxxx1xxxx",
        list,
        InstName::Fccmpe_S,
        OpCodeSimdFcond::create,
    );
    set(
        "010111100x1xxxxx111001xxxxxxxxxx",
        list,
        InstName::Fcmeq_S,
        OpCodeSimdReg::create,
    );
    set(
        "010111101x100000110110xxxxxxxxxx",
        list,
        InstName::Fcmeq_S,
        OpCodeSimd::create,
    );
    set(
        "0>0011100<1xxxxx111001xxxxxxxxxx",
        list,
        InstName::Fcmeq_V,
        OpCodeSimdReg::create,
    );
    set(
        "0>0011101<100000110110xxxxxxxxxx",
        list,
        InstName::Fcmeq_V,
        OpCodeSimd::create,
    );
    set(
        "011111100x1xxxxx111001xxxxxxxxxx",
        list,
        InstName::Fcmge_S,
        OpCodeSimdReg::create,
    );
    set(
        "011111101x100000110010xxxxxxxxxx",
        list,
        InstName::Fcmge_S,
        OpCodeSimd::create,
    );
    set(
        "0>1011100<1xxxxx111001xxxxxxxxxx",
        list,
        InstName::Fcmge_V,
        OpCodeSimdReg::create,
    );
    set(
        "0>1011101<100000110010xxxxxxxxxx",
        list,
        InstName::Fcmge_V,
        OpCodeSimd::create,
    );
    set(
        "011111101x1xxxxx111001xxxxxxxxxx",
        list,
        InstName::Fcmgt_S,
        OpCodeSimdReg::create,
    );
    set(
        "010111101x100000110010xxxxxxxxxx",
        list,
        InstName::Fcmgt_S,
        OpCodeSimd::create,
    );
    set(
        "0>1011101<1xxxxx111001xxxxxxxxxx",
        list,
        InstName::Fcmgt_V,
        OpCodeSimdReg::create,
    );
    set(
        "0>0011101<100000110010xxxxxxxxxx",
        list,
        InstName::Fcmgt_V,
        OpCodeSimd::create,
    );
    set(
        "011111101x100000110110xxxxxxxxxx",
        list,
        InstName::Fcmle_S,
        OpCodeSimd::create,
    );
    set(
        "0>1011101<100000110110xxxxxxxxxx",
        list,
        InstName::Fcmle_V,
        OpCodeSimd::create,
    );
    set(
        "010111101x100000111010xxxxxxxxxx",
        list,
        InstName::Fcmlt_S,
        OpCodeSimd::create,
    );
    set(
        "0>0011101<100000111010xxxxxxxxxx",
        list,
        InstName::Fcmlt_V,
        OpCodeSimd::create,
    );
    set(
        "000111100x1xxxxx001000xxxxx0x000",
        list,
        InstName::Fcmp_S,
        OpCodeSimdReg::create,
    );
    set(
        "000111100x1xxxxx001000xxxxx1x000",
        list,
        InstName::Fcmpe_S,
        OpCodeSimdReg::create,
    );
    set(
        "000111100x1xxxxxxxxx11xxxxxxxxxx",
        list,
        InstName::Fcsel_S,
        OpCodeSimdFcond::create,
    );
    set(
        "00011110xx10001xx10000xxxxxxxxxx",
        list,
        InstName::Fcvt_S,
        OpCodeSimd::create,
    );
    set(
        "x00111100x100100000000xxxxxxxxxx",
        list,
        InstName::Fcvtas_Gp,
        OpCodeSimdCvt::create,
    );
    set(
        "010111100x100001110010xxxxxxxxxx",
        list,
        InstName::Fcvtas_S,
        OpCodeSimd::create,
    );
    set(
        "0>0011100<100001110010xxxxxxxxxx",
        list,
        InstName::Fcvtas_V,
        OpCodeSimd::create,
    );
    set(
        "x00111100x100101000000xxxxxxxxxx",
        list,
        InstName::Fcvtau_Gp,
        OpCodeSimdCvt::create,
    );
    set(
        "011111100x100001110010xxxxxxxxxx",
        list,
        InstName::Fcvtau_S,
        OpCodeSimd::create,
    );
    set(
        "0>1011100<100001110010xxxxxxxxxx",
        list,
        InstName::Fcvtau_V,
        OpCodeSimd::create,
    );
    set(
        "0x0011100x100001011110xxxxxxxxxx",
        list,
        InstName::Fcvtl_V,
        OpCodeSimd::create,
    );
    set(
        "x00111100x110000000000xxxxxxxxxx",
        list,
        InstName::Fcvtms_Gp,
        OpCodeSimdCvt::create,
    );
    set(
        "010111100x100001101110xxxxxxxxxx",
        list,
        InstName::Fcvtms_S,
        OpCodeSimd::create,
    );
    set(
        "0>0011100<100001101110xxxxxxxxxx",
        list,
        InstName::Fcvtms_V,
        OpCodeSimd::create,
    );
    set(
        "x00111100x110001000000xxxxxxxxxx",
        list,
        InstName::Fcvtmu_Gp,
        OpCodeSimdCvt::create,
    );
    set(
        "011111100x100001101110xxxxxxxxxx",
        list,
        InstName::Fcvtmu_S,
        OpCodeSimd::create,
    );
    set(
        "0>1011100<100001101110xxxxxxxxxx",
        list,
        InstName::Fcvtmu_V,
        OpCodeSimd::create,
    );
    set(
        "0x0011100x100001011010xxxxxxxxxx",
        list,
        InstName::Fcvtn_V,
        OpCodeSimd::create,
    );
    set(
        "x00111100x100000000000xxxxxxxxxx",
        list,
        InstName::Fcvtns_Gp,
        OpCodeSimdCvt::create,
    );
    set(
        "010111100x100001101010xxxxxxxxxx",
        list,
        InstName::Fcvtns_S,
        OpCodeSimd::create,
    );
    set(
        "0>0011100<100001101010xxxxxxxxxx",
        list,
        InstName::Fcvtns_V,
        OpCodeSimd::create,
    );
    set(
        "x00111100x100001000000xxxxxxxxxx",
        list,
        InstName::Fcvtnu_Gp,
        OpCodeSimdCvt::create,
    );
    set(
        "011111100x100001101010xxxxxxxxxx",
        list,
        InstName::Fcvtnu_S,
        OpCodeSimd::create,
    );
    set(
        "0>1011100<100001101010xxxxxxxxxx",
        list,
        InstName::Fcvtnu_V,
        OpCodeSimd::create,
    );
    set(
        "x00111100x101000000000xxxxxxxxxx",
        list,
        InstName::Fcvtps_Gp,
        OpCodeSimdCvt::create,
    );
    set(
        "010111101x100001101010xxxxxxxxxx",
        list,
        InstName::Fcvtps_S,
        OpCodeSimd::create,
    );
    set(
        "0>0011101<100001101010xxxxxxxxxx",
        list,
        InstName::Fcvtps_V,
        OpCodeSimd::create,
    );
    set(
        "x00111100x101001000000xxxxxxxxxx",
        list,
        InstName::Fcvtpu_Gp,
        OpCodeSimdCvt::create,
    );
    set(
        "011111101x100001101010xxxxxxxxxx",
        list,
        InstName::Fcvtpu_S,
        OpCodeSimd::create,
    );
    set(
        "0>1011101<100001101010xxxxxxxxxx",
        list,
        InstName::Fcvtpu_V,
        OpCodeSimd::create,
    );
    set(
        "x00111100x111000000000xxxxxxxxxx",
        list,
        InstName::Fcvtzs_Gp,
        OpCodeSimdCvt::create,
    );
    set(
        ">00111100x011000>xxxxxxxxxxxxxxx",
        list,
        InstName::Fcvtzs_Gp_Fixed,
        OpCodeSimdCvt::create,
    );
    set(
        "010111101x100001101110xxxxxxxxxx",
        list,
        InstName::Fcvtzs_S,
        OpCodeSimd::create,
    );
    set(
        "0>0011101<100001101110xxxxxxxxxx",
        list,
        InstName::Fcvtzs_V,
        OpCodeSimd::create,
    );
    set(
        "0x001111001xxxxx111111xxxxxxxxxx",
        list,
        InstName::Fcvtzs_V_Fixed,
        OpCodeSimdShImm::create,
    );
    set(
        "0100111101xxxxxx111111xxxxxxxxxx",
        list,
        InstName::Fcvtzs_V_Fixed,
        OpCodeSimdShImm::create,
    );
    set(
        "x00111100x111001000000xxxxxxxxxx",
        list,
        InstName::Fcvtzu_Gp,
        OpCodeSimdCvt::create,
    );
    set(
        ">00111100x011001>xxxxxxxxxxxxxxx",
        list,
        InstName::Fcvtzu_Gp_Fixed,
        OpCodeSimdCvt::create,
    );
    set(
        "011111101x100001101110xxxxxxxxxx",
        list,
        InstName::Fcvtzu_S,
        OpCodeSimd::create,
    );
    set(
        "0>1011101<100001101110xxxxxxxxxx",
        list,
        InstName::Fcvtzu_V,
        OpCodeSimd::create,
    );
    set(
        "0x101111001xxxxx111111xxxxxxxxxx",
        list,
        InstName::Fcvtzu_V_Fixed,
        OpCodeSimdShImm::create,
    );
    set(
        "0110111101xxxxxx111111xxxxxxxxxx",
        list,
        InstName::Fcvtzu_V_Fixed,
        OpCodeSimdShImm::create,
    );
    set(
        "000111100x1xxxxx000110xxxxxxxxxx",
        list,
        InstName::Fdiv_S,
        OpCodeSimdReg::create,
    );
    set(
        "0>1011100<1xxxxx111111xxxxxxxxxx",
        list,
        InstName::Fdiv_V,
        OpCodeSimdReg::create,
    );
    set(
        "000111110x0xxxxx0xxxxxxxxxxxxxxx",
        list,
        InstName::Fmadd_S,
        OpCodeSimdReg::create,
    );
    set(
        "000111100x1xxxxx010010xxxxxxxxxx",
        list,
        InstName::Fmax_S,
        OpCodeSimdReg::create,
    );
    set(
        "0>0011100<1xxxxx111101xxxxxxxxxx",
        list,
        InstName::Fmax_V,
        OpCodeSimdReg::create,
    );
    set(
        "000111100x1xxxxx011010xxxxxxxxxx",
        list,
        InstName::Fmaxnm_S,
        OpCodeSimdReg::create,
    );
    set(
        "0>0011100<1xxxxx110001xxxxxxxxxx",
        list,
        InstName::Fmaxnm_V,
        OpCodeSimdReg::create,
    );
    set(
        "011111100x110000110010xxxxxxxxxx",
        list,
        InstName::Fmaxnmp_S,
        OpCodeSimd::create,
    );
    set(
        "0>1011100<1xxxxx110001xxxxxxxxxx",
        list,
        InstName::Fmaxnmp_V,
        OpCodeSimdReg::create,
    );
    set(
        "0110111000110000110010xxxxxxxxxx",
        list,
        InstName::Fmaxnmv_V,
        OpCodeSimd::create,
    );
    set(
        "011111100x110000111110xxxxxxxxxx",
        list,
        InstName::Fmaxp_S,
        OpCodeSimd::create,
    );
    set(
        "0>1011100<1xxxxx111101xxxxxxxxxx",
        list,
        InstName::Fmaxp_V,
        OpCodeSimdReg::create,
    );
    set(
        "0110111000110000111110xxxxxxxxxx",
        list,
        InstName::Fmaxv_V,
        OpCodeSimd::create,
    );
    set(
        "000111100x1xxxxx010110xxxxxxxxxx",
        list,
        InstName::Fmin_S,
        OpCodeSimdReg::create,
    );
    set(
        "0>0011101<1xxxxx111101xxxxxxxxxx",
        list,
        InstName::Fmin_V,
        OpCodeSimdReg::create,
    );
    set(
        "000111100x1xxxxx011110xxxxxxxxxx",
        list,
        InstName::Fminnm_S,
        OpCodeSimdReg::create,
    );
    set(
        "0>0011101<1xxxxx110001xxxxxxxxxx",
        list,
        InstName::Fminnm_V,
        OpCodeSimdReg::create,
    );
    set(
        "011111101x110000110010xxxxxxxxxx",
        list,
        InstName::Fminnmp_S,
        OpCodeSimd::create,
    );
    set(
        "0>1011101<1xxxxx110001xxxxxxxxxx",
        list,
        InstName::Fminnmp_V,
        OpCodeSimdReg::create,
    );
    set(
        "0110111010110000110010xxxxxxxxxx",
        list,
        InstName::Fminnmv_V,
        OpCodeSimd::create,
    );
    set(
        "011111101x110000111110xxxxxxxxxx",
        list,
        InstName::Fminp_S,
        OpCodeSimd::create,
    );
    set(
        "0>1011101<1xxxxx111101xxxxxxxxxx",
        list,
        InstName::Fminp_V,
        OpCodeSimdReg::create,
    );
    set(
        "0110111010110000111110xxxxxxxxxx",
        list,
        InstName::Fminv_V,
        OpCodeSimd::create,
    );
    set(
        "010111111xxxxxxx0001x0xxxxxxxxxx",
        list,
        InstName::Fmla_Se,
        OpCodeSimdRegElemF::create,
    );
    set(
        "0>0011100<1xxxxx110011xxxxxxxxxx",
        list,
        InstName::Fmla_V,
        OpCodeSimdReg::create,
    );
    set(
        "0>0011111<xxxxxx0001x0xxxxxxxxxx",
        list,
        InstName::Fmla_Ve,
        OpCodeSimdRegElemF::create,
    );
    set(
        "010111111xxxxxxx0101x0xxxxxxxxxx",
        list,
        InstName::Fmls_Se,
        OpCodeSimdRegElemF::create,
    );
    set(
        "0>0011101<1xxxxx110011xxxxxxxxxx",
        list,
        InstName::Fmls_V,
        OpCodeSimdReg::create,
    );
    set(
        "0>0011111<xxxxxx0101x0xxxxxxxxxx",
        list,
        InstName::Fmls_Ve,
        OpCodeSimdRegElemF::create,
    );
    set(
        "000111100x100000010000xxxxxxxxxx",
        list,
        InstName::Fmov_S,
        OpCodeSimd::create,
    );
    set(
        "000111100x1xxxxxxxx10000000xxxxx",
        list,
        InstName::Fmov_Si,
        OpCodeSimdFmov::create,
    );
    set(
        "0x00111100000xxx111101xxxxxxxxxx",
        list,
        InstName::Fmov_Vi,
        OpCodeSimdImm::create,
    );
    set(
        "0110111100000xxx111101xxxxxxxxxx",
        list,
        InstName::Fmov_Vi,
        OpCodeSimdImm::create,
    );
    set(
        "0001111000100110000000xxxxxxxxxx",
        list,
        InstName::Fmov_Ftoi,
        OpCodeSimd::create,
    );
    set(
        "1001111001100110000000xxxxxxxxxx",
        list,
        InstName::Fmov_Ftoi,
        OpCodeSimd::create,
    );
    set(
        "0001111000100111000000xxxxxxxxxx",
        list,
        InstName::Fmov_Itof,
        OpCodeSimd::create,
    );
    set(
        "1001111001100111000000xxxxxxxxxx",
        list,
        InstName::Fmov_Itof,
        OpCodeSimd::create,
    );
    set(
        "1001111010101110000000xxxxxxxxxx",
        list,
        InstName::Fmov_Ftoi1,
        OpCodeSimd::create,
    );
    set(
        "1001111010101111000000xxxxxxxxxx",
        list,
        InstName::Fmov_Itof1,
        OpCodeSimd::create,
    );
    set(
        "000111110x0xxxxx1xxxxxxxxxxxxxxx",
        list,
        InstName::Fmsub_S,
        OpCodeSimdReg::create,
    );
    set(
        "000111100x1xxxxx000010xxxxxxxxxx",
        list,
        InstName::Fmul_S,
        OpCodeSimdReg::create,
    );
    set(
        "010111111xxxxxxx1001x0xxxxxxxxxx",
        list,
        InstName::Fmul_Se,
        OpCodeSimdRegElemF::create,
    );
    set(
        "0>1011100<1xxxxx110111xxxxxxxxxx",
        list,
        InstName::Fmul_V,
        OpCodeSimdReg::create,
    );
    set(
        "0>0011111<xxxxxx1001x0xxxxxxxxxx",
        list,
        InstName::Fmul_Ve,
        OpCodeSimdRegElemF::create,
    );
    set(
        "010111100x1xxxxx110111xxxxxxxxxx",
        list,
        InstName::Fmulx_S,
        OpCodeSimdReg::create,
    );
    set(
        "011111111xxxxxxx1001x0xxxxxxxxxx",
        list,
        InstName::Fmulx_Se,
        OpCodeSimdRegElemF::create,
    );
    set(
        "0>0011100<1xxxxx110111xxxxxxxxxx",
        list,
        InstName::Fmulx_V,
        OpCodeSimdReg::create,
    );
    set(
        "0>1011111<xxxxxx1001x0xxxxxxxxxx",
        list,
        InstName::Fmulx_Ve,
        OpCodeSimdRegElemF::create,
    );
    set(
        "000111100x100001010000xxxxxxxxxx",
        list,
        InstName::Fneg_S,
        OpCodeSimd::create,
    );
    set(
        "0>1011101<100000111110xxxxxxxxxx",
        list,
        InstName::Fneg_V,
        OpCodeSimd::create,
    );
    set(
        "000111110x1xxxxx0xxxxxxxxxxxxxxx",
        list,
        InstName::Fnmadd_S,
        OpCodeSimdReg::create,
    );
    set(
        "000111110x1xxxxx1xxxxxxxxxxxxxxx",
        list,
        InstName::Fnmsub_S,
        OpCodeSimdReg::create,
    );
    set(
        "000111100x1xxxxx100010xxxxxxxxxx",
        list,
        InstName::Fnmul_S,
        OpCodeSimdReg::create,
    );
    set(
        "010111101x100001110110xxxxxxxxxx",
        list,
        InstName::Frecpe_S,
        OpCodeSimd::create,
    );
    set(
        "0>0011101<100001110110xxxxxxxxxx",
        list,
        InstName::Frecpe_V,
        OpCodeSimd::create,
    );
    set(
        "010111100x1xxxxx111111xxxxxxxxxx",
        list,
        InstName::Frecps_S,
        OpCodeSimdReg::create,
    );
    set(
        "0>0011100<1xxxxx111111xxxxxxxxxx",
        list,
        InstName::Frecps_V,
        OpCodeSimdReg::create,
    );
    set(
        "010111101x100001111110xxxxxxxxxx",
        list,
        InstName::Frecpx_S,
        OpCodeSimd::create,
    );
    set(
        "000111100x100110010000xxxxxxxxxx",
        list,
        InstName::Frinta_S,
        OpCodeSimd::create,
    );
    set(
        "0>1011100<100001100010xxxxxxxxxx",
        list,
        InstName::Frinta_V,
        OpCodeSimd::create,
    );
    set(
        "000111100x100111110000xxxxxxxxxx",
        list,
        InstName::Frinti_S,
        OpCodeSimd::create,
    );
    set(
        "0>1011101<100001100110xxxxxxxxxx",
        list,
        InstName::Frinti_V,
        OpCodeSimd::create,
    );
    set(
        "000111100x100101010000xxxxxxxxxx",
        list,
        InstName::Frintm_S,
        OpCodeSimd::create,
    );
    set(
        "0>0011100<100001100110xxxxxxxxxx",
        list,
        InstName::Frintm_V,
        OpCodeSimd::create,
    );
    set(
        "000111100x100100010000xxxxxxxxxx",
        list,
        InstName::Frintn_S,
        OpCodeSimd::create,
    );
    set(
        "0>0011100<100001100010xxxxxxxxxx",
        list,
        InstName::Frintn_V,
        OpCodeSimd::create,
    );
    set(
        "000111100x100100110000xxxxxxxxxx",
        list,
        InstName::Frintp_S,
        OpCodeSimd::create,
    );
    set(
        "0>0011101<100001100010xxxxxxxxxx",
        list,
        InstName::Frintp_V,
        OpCodeSimd::create,
    );
    set(
        "000111100x100111010000xxxxxxxxxx",
        list,
        InstName::Frintx_S,
        OpCodeSimd::create,
    );
    set(
        "0>1011100<100001100110xxxxxxxxxx",
        list,
        InstName::Frintx_V,
        OpCodeSimd::create,
    );
    set(
        "000111100x100101110000xxxxxxxxxx",
        list,
        InstName::Frintz_S,
        OpCodeSimd::create,
    );
    set(
        "0>0011101<100001100110xxxxxxxxxx",
        list,
        InstName::Frintz_V,
        OpCodeSimd::create,
    );
    set(
        "011111101x100001110110xxxxxxxxxx",
        list,
        InstName::Frsqrte_S,
        OpCodeSimd::create,
    );
    set(
        "0>1011101<100001110110xxxxxxxxxx",
        list,
        InstName::Frsqrte_V,
        OpCodeSimd::create,
    );
    set(
        "010111101x1xxxxx111111xxxxxxxxxx",
        list,
        InstName::Frsqrts_S,
        OpCodeSimdReg::create,
    );
    set(
        "0>0011101<1xxxxx111111xxxxxxxxxx",
        list,
        InstName::Frsqrts_V,
        OpCodeSimdReg::create,
    );
    set(
        "000111100x100001110000xxxxxxxxxx",
        list,
        InstName::Fsqrt_S,
        OpCodeSimd::create,
    );
    set(
        "0>1011101<100001111110xxxxxxxxxx",
        list,
        InstName::Fsqrt_V,
        OpCodeSimd::create,
    );
    set(
        "000111100x1xxxxx001110xxxxxxxxxx",
        list,
        InstName::Fsub_S,
        OpCodeSimdReg::create,
    );
    set(
        "0>0011101<1xxxxx110101xxxxxxxxxx",
        list,
        InstName::Fsub_V,
        OpCodeSimdReg::create,
    );
    set(
        "01001110000xxxxx000111xxxxxxxxxx",
        list,
        InstName::Ins_Gp,
        OpCodeSimdIns::create,
    );
    set(
        "01101110000xxxxx0xxxx1xxxxxxxxxx",
        list,
        InstName::Ins_V,
        OpCodeSimdIns::create,
    );
    set(
        "0x00110001000000xxxxxxxxxxxxxxxx",
        list,
        InstName::Ld__Vms,
        OpCodeSimdMemMs::create,
    );
    set(
        "0x001100110xxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Ld__Vms,
        OpCodeSimdMemMs::create,
    );
    set(
        "0x00110101x00000xxxxxxxxxxxxxxxx",
        list,
        InstName::Ld__Vss,
        OpCodeSimdMemSs::create,
    );
    set(
        "0x00110111xxxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Ld__Vss,
        OpCodeSimdMemSs::create,
    );
    set(
        "<<10110xx1xxxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Ldp,
        OpCodeSimdMemPair::create,
    );
    set(
        "xx111100x10xxxxxxxxx00xxxxxxxxxx",
        list,
        InstName::Ldr,
        OpCodeSimdMemImm::create,
    );
    set(
        "xx111100x10xxxxxxxxx01xxxxxxxxxx",
        list,
        InstName::Ldr,
        OpCodeSimdMemImm::create,
    );
    set(
        "xx111100x10xxxxxxxxx11xxxxxxxxxx",
        list,
        InstName::Ldr,
        OpCodeSimdMemImm::create,
    );
    set(
        "xx111101x1xxxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Ldr,
        OpCodeSimdMemImm::create,
    );
    set(
        "xx111100x11xxxxxx1xx10xxxxxxxxxx",
        list,
        InstName::Ldr,
        OpCodeSimdMemReg::create,
    );
    set(
        "xx011100xxxxxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Ldr_Literal,
        OpCodeSimdMemLit::create,
    );
    set(
        "0x001110<<1xxxxx100101xxxxxxxxxx",
        list,
        InstName::Mla_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x101111xxxxxxxx0000x0xxxxxxxxxx",
        list,
        InstName::Mla_Ve,
        OpCodeSimdRegElem::create,
    );
    set(
        "0x101110<<1xxxxx100101xxxxxxxxxx",
        list,
        InstName::Mls_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x101111xxxxxxxx0100x0xxxxxxxxxx",
        list,
        InstName::Mls_Ve,
        OpCodeSimdRegElem::create,
    );
    set(
        "0x00111100000xxx0xx001xxxxxxxxxx",
        list,
        InstName::Movi_V,
        OpCodeSimdImm::create,
    );
    set(
        "0x00111100000xxx10x001xxxxxxxxxx",
        list,
        InstName::Movi_V,
        OpCodeSimdImm::create,
    );
    set(
        "0x00111100000xxx110x01xxxxxxxxxx",
        list,
        InstName::Movi_V,
        OpCodeSimdImm::create,
    );
    set(
        "0xx0111100000xxx111001xxxxxxxxxx",
        list,
        InstName::Movi_V,
        OpCodeSimdImm::create,
    );
    set(
        "0x001110<<1xxxxx100111xxxxxxxxxx",
        list,
        InstName::Mul_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x001111xxxxxxxx1000x0xxxxxxxxxx",
        list,
        InstName::Mul_Ve,
        OpCodeSimdRegElem::create,
    );
    set(
        "0x10111100000xxx0xx001xxxxxxxxxx",
        list,
        InstName::Mvni_V,
        OpCodeSimdImm::create,
    );
    set(
        "0x10111100000xxx10x001xxxxxxxxxx",
        list,
        InstName::Mvni_V,
        OpCodeSimdImm::create,
    );
    set(
        "0x10111100000xxx110x01xxxxxxxxxx",
        list,
        InstName::Mvni_V,
        OpCodeSimdImm::create,
    );
    set(
        "0111111011100000101110xxxxxxxxxx",
        list,
        InstName::Neg_S,
        OpCodeSimd::create,
    );
    set(
        "0>101110<<100000101110xxxxxxxxxx",
        list,
        InstName::Neg_V,
        OpCodeSimd::create,
    );
    set(
        "0x10111000100000010110xxxxxxxxxx",
        list,
        InstName::Not_V,
        OpCodeSimd::create,
    );
    set(
        "0x001110111xxxxx000111xxxxxxxxxx",
        list,
        InstName::Orn_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x001110101xxxxx000111xxxxxxxxxx",
        list,
        InstName::Orr_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x00111100000xxx0xx101xxxxxxxxxx",
        list,
        InstName::Orr_Vi,
        OpCodeSimdImm::create,
    );
    set(
        "0x00111100000xxx10x101xxxxxxxxxx",
        list,
        InstName::Orr_Vi,
        OpCodeSimdImm::create,
    );
    set(
        "0x001110001xxxxx111000xxxxxxxxxx",
        list,
        InstName::Pmull_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x001110111xxxxx111000xxxxxxxxxx",
        list,
        InstName::Pmull_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x101110<<1xxxxx010000xxxxxxxxxx",
        list,
        InstName::Raddhn_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x10111001100000010110xxxxxxxxxx",
        list,
        InstName::Rbit_V,
        OpCodeSimd::create,
    );
    set(
        "0x00111000100000000110xxxxxxxxxx",
        list,
        InstName::Rev16_V,
        OpCodeSimd::create,
    );
    set(
        "0x1011100x100000000010xxxxxxxxxx",
        list,
        InstName::Rev32_V,
        OpCodeSimd::create,
    );
    set(
        "0x001110<<100000000010xxxxxxxxxx",
        list,
        InstName::Rev64_V,
        OpCodeSimd::create,
    );
    set(
        "0x00111100>>>xxx100011xxxxxxxxxx",
        list,
        InstName::Rshrn_V,
        OpCodeSimdShImm::create,
    );
    set(
        "0x101110<<1xxxxx011000xxxxxxxxxx",
        list,
        InstName::Rsubhn_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x001110<<1xxxxx011111xxxxxxxxxx",
        list,
        InstName::Saba_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x001110<<1xxxxx010100xxxxxxxxxx",
        list,
        InstName::Sabal_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x001110<<1xxxxx011101xxxxxxxxxx",
        list,
        InstName::Sabd_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x001110<<1xxxxx011100xxxxxxxxxx",
        list,
        InstName::Sabdl_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x001110<<100000011010xxxxxxxxxx",
        list,
        InstName::Sadalp_V,
        OpCodeSimd::create,
    );
    set(
        "0x001110<<1xxxxx000000xxxxxxxxxx",
        list,
        InstName::Saddl_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x001110<<100000001010xxxxxxxxxx",
        list,
        InstName::Saddlp_V,
        OpCodeSimd::create,
    );
    set(
        "000011100x110000001110xxxxxxxxxx",
        list,
        InstName::Saddlv_V,
        OpCodeSimd::create,
    );
    set(
        "01001110<<110000001110xxxxxxxxxx",
        list,
        InstName::Saddlv_V,
        OpCodeSimd::create,
    );
    set(
        "0x001110<<1xxxxx000100xxxxxxxxxx",
        list,
        InstName::Saddw_V,
        OpCodeSimdReg::create,
    );
    set(
        "x00111100x100010000000xxxxxxxxxx",
        list,
        InstName::Scvtf_Gp,
        OpCodeSimdCvt::create,
    );
    set(
        ">00111100x000010>xxxxxxxxxxxxxxx",
        list,
        InstName::Scvtf_Gp_Fixed,
        OpCodeSimdCvt::create,
    );
    set(
        "010111100x100001110110xxxxxxxxxx",
        list,
        InstName::Scvtf_S,
        OpCodeSimd::create,
    );
    set(
        "010111110>>xxxxx111001xxxxxxxxxx",
        list,
        InstName::Scvtf_S_Fixed,
        OpCodeSimdShImm::create,
    );
    set(
        "0>0011100<100001110110xxxxxxxxxx",
        list,
        InstName::Scvtf_V,
        OpCodeSimd::create,
    );
    set(
        "0x001111001xxxxx111001xxxxxxxxxx",
        list,
        InstName::Scvtf_V_Fixed,
        OpCodeSimdShImm::create,
    );
    set(
        "0100111101xxxxxx111001xxxxxxxxxx",
        list,
        InstName::Scvtf_V_Fixed,
        OpCodeSimdShImm::create,
    );
    set(
        "01011110000xxxxx000000xxxxxxxxxx",
        list,
        InstName::Sha1c_V,
        OpCodeSimdReg::create,
    );
    set(
        "0101111000101000000010xxxxxxxxxx",
        list,
        InstName::Sha1h_V,
        OpCodeSimd::create,
    );
    set(
        "01011110000xxxxx001000xxxxxxxxxx",
        list,
        InstName::Sha1m_V,
        OpCodeSimdReg::create,
    );
    set(
        "01011110000xxxxx000100xxxxxxxxxx",
        list,
        InstName::Sha1p_V,
        OpCodeSimdReg::create,
    );
    set(
        "01011110000xxxxx001100xxxxxxxxxx",
        list,
        InstName::Sha1su0_V,
        OpCodeSimdReg::create,
    );
    set(
        "0101111000101000000110xxxxxxxxxx",
        list,
        InstName::Sha1su1_V,
        OpCodeSimd::create,
    );
    set(
        "01011110000xxxxx010000xxxxxxxxxx",
        list,
        InstName::Sha256h_V,
        OpCodeSimdReg::create,
    );
    set(
        "01011110000xxxxx010100xxxxxxxxxx",
        list,
        InstName::Sha256h2_V,
        OpCodeSimdReg::create,
    );
    set(
        "0101111000101000001010xxxxxxxxxx",
        list,
        InstName::Sha256su0_V,
        OpCodeSimd::create,
    );
    set(
        "01011110000xxxxx011000xxxxxxxxxx",
        list,
        InstName::Sha256su1_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x001110<<1xxxxx000001xxxxxxxxxx",
        list,
        InstName::Shadd_V,
        OpCodeSimdReg::create,
    );
    set(
        "0101111101xxxxxx010101xxxxxxxxxx",
        list,
        InstName::Shl_S,
        OpCodeSimdShImm::create,
    );
    set(
        "0x00111100>>>xxx010101xxxxxxxxxx",
        list,
        InstName::Shl_V,
        OpCodeSimdShImm::create,
    );
    set(
        "0100111101xxxxxx010101xxxxxxxxxx",
        list,
        InstName::Shl_V,
        OpCodeSimdShImm::create,
    );
    set(
        "0x101110<<100001001110xxxxxxxxxx",
        list,
        InstName::Shll_V,
        OpCodeSimd::create,
    );
    set(
        "0x00111100>>>xxx100001xxxxxxxxxx",
        list,
        InstName::Shrn_V,
        OpCodeSimdShImm::create,
    );
    set(
        "0x001110<<1xxxxx001001xxxxxxxxxx",
        list,
        InstName::Shsub_V,
        OpCodeSimdReg::create,
    );
    set(
        "0111111101xxxxxx010101xxxxxxxxxx",
        list,
        InstName::Sli_S,
        OpCodeSimdShImm::create,
    );
    set(
        "0x10111100>>>xxx010101xxxxxxxxxx",
        list,
        InstName::Sli_V,
        OpCodeSimdShImm::create,
    );
    set(
        "0110111101xxxxxx010101xxxxxxxxxx",
        list,
        InstName::Sli_V,
        OpCodeSimdShImm::create,
    );
    set(
        "0x001110<<1xxxxx011001xxxxxxxxxx",
        list,
        InstName::Smax_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x001110<<1xxxxx101001xxxxxxxxxx",
        list,
        InstName::Smaxp_V,
        OpCodeSimdReg::create,
    );
    set(
        "000011100x110000101010xxxxxxxxxx",
        list,
        InstName::Smaxv_V,
        OpCodeSimd::create,
    );
    set(
        "01001110<<110000101010xxxxxxxxxx",
        list,
        InstName::Smaxv_V,
        OpCodeSimd::create,
    );
    set(
        "0x001110<<1xxxxx011011xxxxxxxxxx",
        list,
        InstName::Smin_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x001110<<1xxxxx101011xxxxxxxxxx",
        list,
        InstName::Sminp_V,
        OpCodeSimdReg::create,
    );
    set(
        "000011100x110001101010xxxxxxxxxx",
        list,
        InstName::Sminv_V,
        OpCodeSimd::create,
    );
    set(
        "01001110<<110001101010xxxxxxxxxx",
        list,
        InstName::Sminv_V,
        OpCodeSimd::create,
    );
    set(
        "0x001110<<1xxxxx100000xxxxxxxxxx",
        list,
        InstName::Smlal_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x001111xxxxxxxx0010x0xxxxxxxxxx",
        list,
        InstName::Smlal_Ve,
        OpCodeSimdRegElem::create,
    );
    set(
        "0x001110<<1xxxxx101000xxxxxxxxxx",
        list,
        InstName::Smlsl_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x001111xxxxxxxx0110x0xxxxxxxxxx",
        list,
        InstName::Smlsl_Ve,
        OpCodeSimdRegElem::create,
    );
    set(
        "0x001110000xxxxx001011xxxxxxxxxx",
        list,
        InstName::Smov_S,
        OpCodeSimdIns::create,
    );
    set(
        "0x001110<<1xxxxx110000xxxxxxxxxx",
        list,
        InstName::Smull_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x001111xxxxxxxx1010x0xxxxxxxxxx",
        list,
        InstName::Smull_Ve,
        OpCodeSimdRegElem::create,
    );
    set(
        "01011110xx100000011110xxxxxxxxxx",
        list,
        InstName::Sqabs_S,
        OpCodeSimd::create,
    );
    set(
        "0>001110<<100000011110xxxxxxxxxx",
        list,
        InstName::Sqabs_V,
        OpCodeSimd::create,
    );
    set(
        "01011110xx1xxxxx000011xxxxxxxxxx",
        list,
        InstName::Sqadd_S,
        OpCodeSimdReg::create,
    );
    set(
        "0>001110<<1xxxxx000011xxxxxxxxxx",
        list,
        InstName::Sqadd_V,
        OpCodeSimdReg::create,
    );
    set(
        "01011110011xxxxx101101xxxxxxxxxx",
        list,
        InstName::Sqdmulh_S,
        OpCodeSimdReg::create,
    );
    set(
        "01011110101xxxxx101101xxxxxxxxxx",
        list,
        InstName::Sqdmulh_S,
        OpCodeSimdReg::create,
    );
    set(
        "0x001110011xxxxx101101xxxxxxxxxx",
        list,
        InstName::Sqdmulh_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x001110101xxxxx101101xxxxxxxxxx",
        list,
        InstName::Sqdmulh_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x00111101xxxxxx1100x0xxxxxxxxxx",
        list,
        InstName::Sqdmulh_Ve,
        OpCodeSimdRegElem::create,
    );
    set(
        "0x00111110xxxxxx1100x0xxxxxxxxxx",
        list,
        InstName::Sqdmulh_Ve,
        OpCodeSimdRegElem::create,
    );
    set(
        "01111110xx100000011110xxxxxxxxxx",
        list,
        InstName::Sqneg_S,
        OpCodeSimd::create,
    );
    set(
        "0>101110<<100000011110xxxxxxxxxx",
        list,
        InstName::Sqneg_V,
        OpCodeSimd::create,
    );
    set(
        "01111110011xxxxx101101xxxxxxxxxx",
        list,
        InstName::Sqrdmulh_S,
        OpCodeSimdReg::create,
    );
    set(
        "01111110101xxxxx101101xxxxxxxxxx",
        list,
        InstName::Sqrdmulh_S,
        OpCodeSimdReg::create,
    );
    set(
        "0x101110011xxxxx101101xxxxxxxxxx",
        list,
        InstName::Sqrdmulh_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x101110101xxxxx101101xxxxxxxxxx",
        list,
        InstName::Sqrdmulh_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x00111101xxxxxx1101x0xxxxxxxxxx",
        list,
        InstName::Sqrdmulh_Ve,
        OpCodeSimdRegElem::create,
    );
    set(
        "0x00111110xxxxxx1101x0xxxxxxxxxx",
        list,
        InstName::Sqrdmulh_Ve,
        OpCodeSimdRegElem::create,
    );
    set(
        "0>001110<<1xxxxx010111xxxxxxxxxx",
        list,
        InstName::Sqrshl_V,
        OpCodeSimdReg::create,
    );
    set(
        "0101111100>>>xxx100111xxxxxxxxxx",
        list,
        InstName::Sqrshrn_S,
        OpCodeSimdShImm::create,
    );
    set(
        "0x00111100>>>xxx100111xxxxxxxxxx",
        list,
        InstName::Sqrshrn_V,
        OpCodeSimdShImm::create,
    );
    set(
        "0111111100>>>xxx100011xxxxxxxxxx",
        list,
        InstName::Sqrshrun_S,
        OpCodeSimdShImm::create,
    );
    set(
        "0x10111100>>>xxx100011xxxxxxxxxx",
        list,
        InstName::Sqrshrun_V,
        OpCodeSimdShImm::create,
    );
    set(
        "010111110>>>>xxx011101xxxxxxxxxx",
        list,
        InstName::Sqshl_Si,
        OpCodeSimdShImm::create,
    );
    set(
        "0>001110<<1xxxxx010011xxxxxxxxxx",
        list,
        InstName::Sqshl_V,
        OpCodeSimdReg::create,
    );
    set(
        "0000111100>>>xxx011101xxxxxxxxxx",
        list,
        InstName::Sqshl_Vi,
        OpCodeSimdShImm::create,
    );
    set(
        "010011110>>>>xxx011101xxxxxxxxxx",
        list,
        InstName::Sqshl_Vi,
        OpCodeSimdShImm::create,
    );
    set(
        "0101111100>>>xxx100101xxxxxxxxxx",
        list,
        InstName::Sqshrn_S,
        OpCodeSimdShImm::create,
    );
    set(
        "0x00111100>>>xxx100101xxxxxxxxxx",
        list,
        InstName::Sqshrn_V,
        OpCodeSimdShImm::create,
    );
    set(
        "0111111100>>>xxx100001xxxxxxxxxx",
        list,
        InstName::Sqshrun_S,
        OpCodeSimdShImm::create,
    );
    set(
        "0x10111100>>>xxx100001xxxxxxxxxx",
        list,
        InstName::Sqshrun_V,
        OpCodeSimdShImm::create,
    );
    set(
        "01011110xx1xxxxx001011xxxxxxxxxx",
        list,
        InstName::Sqsub_S,
        OpCodeSimdReg::create,
    );
    set(
        "0>001110<<1xxxxx001011xxxxxxxxxx",
        list,
        InstName::Sqsub_V,
        OpCodeSimdReg::create,
    );
    set(
        "01011110<<100001010010xxxxxxxxxx",
        list,
        InstName::Sqxtn_S,
        OpCodeSimd::create,
    );
    set(
        "0x001110<<100001010010xxxxxxxxxx",
        list,
        InstName::Sqxtn_V,
        OpCodeSimd::create,
    );
    set(
        "01111110<<100001001010xxxxxxxxxx",
        list,
        InstName::Sqxtun_S,
        OpCodeSimd::create,
    );
    set(
        "0x101110<<100001001010xxxxxxxxxx",
        list,
        InstName::Sqxtun_V,
        OpCodeSimd::create,
    );
    set(
        "0x001110<<1xxxxx000101xxxxxxxxxx",
        list,
        InstName::Srhadd_V,
        OpCodeSimdReg::create,
    );
    set(
        "0111111101xxxxxx010001xxxxxxxxxx",
        list,
        InstName::Sri_S,
        OpCodeSimdShImm::create,
    );
    set(
        "0x10111100>>>xxx010001xxxxxxxxxx",
        list,
        InstName::Sri_V,
        OpCodeSimdShImm::create,
    );
    set(
        "0110111101xxxxxx010001xxxxxxxxxx",
        list,
        InstName::Sri_V,
        OpCodeSimdShImm::create,
    );
    set(
        "0>001110<<1xxxxx010101xxxxxxxxxx",
        list,
        InstName::Srshl_V,
        OpCodeSimdReg::create,
    );
    set(
        "0101111101xxxxxx001001xxxxxxxxxx",
        list,
        InstName::Srshr_S,
        OpCodeSimdShImm::create,
    );
    set(
        "0x00111100>>>xxx001001xxxxxxxxxx",
        list,
        InstName::Srshr_V,
        OpCodeSimdShImm::create,
    );
    set(
        "0100111101xxxxxx001001xxxxxxxxxx",
        list,
        InstName::Srshr_V,
        OpCodeSimdShImm::create,
    );
    set(
        "0101111101xxxxxx001101xxxxxxxxxx",
        list,
        InstName::Srsra_S,
        OpCodeSimdShImm::create,
    );
    set(
        "0x00111100>>>xxx001101xxxxxxxxxx",
        list,
        InstName::Srsra_V,
        OpCodeSimdShImm::create,
    );
    set(
        "0100111101xxxxxx001101xxxxxxxxxx",
        list,
        InstName::Srsra_V,
        OpCodeSimdShImm::create,
    );
    set(
        "01011110111xxxxx010001xxxxxxxxxx",
        list,
        InstName::Sshl_S,
        OpCodeSimdReg::create,
    );
    set(
        "0>001110<<1xxxxx010001xxxxxxxxxx",
        list,
        InstName::Sshl_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x00111100>>>xxx101001xxxxxxxxxx",
        list,
        InstName::Sshll_V,
        OpCodeSimdShImm::create,
    );
    set(
        "0101111101xxxxxx000001xxxxxxxxxx",
        list,
        InstName::Sshr_S,
        OpCodeSimdShImm::create,
    );
    set(
        "0x00111100>>>xxx000001xxxxxxxxxx",
        list,
        InstName::Sshr_V,
        OpCodeSimdShImm::create,
    );
    set(
        "0100111101xxxxxx000001xxxxxxxxxx",
        list,
        InstName::Sshr_V,
        OpCodeSimdShImm::create,
    );
    set(
        "0101111101xxxxxx000101xxxxxxxxxx",
        list,
        InstName::Ssra_S,
        OpCodeSimdShImm::create,
    );
    set(
        "0x00111100>>>xxx000101xxxxxxxxxx",
        list,
        InstName::Ssra_V,
        OpCodeSimdShImm::create,
    );
    set(
        "0100111101xxxxxx000101xxxxxxxxxx",
        list,
        InstName::Ssra_V,
        OpCodeSimdShImm::create,
    );
    set(
        "0x001110<<1xxxxx001000xxxxxxxxxx",
        list,
        InstName::Ssubl_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x001110<<1xxxxx001100xxxxxxxxxx",
        list,
        InstName::Ssubw_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x00110000000000xxxxxxxxxxxxxxxx",
        list,
        InstName::St__Vms,
        OpCodeSimdMemMs::create,
    );
    set(
        "0x001100100xxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::St__Vms,
        OpCodeSimdMemMs::create,
    );
    set(
        "0x00110100x00000xxxxxxxxxxxxxxxx",
        list,
        InstName::St__Vss,
        OpCodeSimdMemSs::create,
    );
    set(
        "0x00110110xxxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::St__Vss,
        OpCodeSimdMemSs::create,
    );
    set(
        "<<10110xx0xxxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Stp,
        OpCodeSimdMemPair::create,
    );
    set(
        "xx111100x00xxxxxxxxx00xxxxxxxxxx",
        list,
        InstName::Str,
        OpCodeSimdMemImm::create,
    );
    set(
        "xx111100x00xxxxxxxxx01xxxxxxxxxx",
        list,
        InstName::Str,
        OpCodeSimdMemImm::create,
    );
    set(
        "xx111100x00xxxxxxxxx11xxxxxxxxxx",
        list,
        InstName::Str,
        OpCodeSimdMemImm::create,
    );
    set(
        "xx111101x0xxxxxxxxxxxxxxxxxxxxxx",
        list,
        InstName::Str,
        OpCodeSimdMemImm::create,
    );
    set(
        "xx111100x01xxxxxx1xx10xxxxxxxxxx",
        list,
        InstName::Str,
        OpCodeSimdMemReg::create,
    );
    set(
        "01111110111xxxxx100001xxxxxxxxxx",
        list,
        InstName::Sub_S,
        OpCodeSimdReg::create,
    );
    set(
        "0>101110<<1xxxxx100001xxxxxxxxxx",
        list,
        InstName::Sub_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x001110<<1xxxxx011000xxxxxxxxxx",
        list,
        InstName::Subhn_V,
        OpCodeSimdReg::create,
    );
    set(
        "01011110xx100000001110xxxxxxxxxx",
        list,
        InstName::Suqadd_S,
        OpCodeSimd::create,
    );
    set(
        "0>001110<<100000001110xxxxxxxxxx",
        list,
        InstName::Suqadd_V,
        OpCodeSimd::create,
    );
    set(
        "0x001110000xxxxx0xx000xxxxxxxxxx",
        list,
        InstName::Tbl_V,
        OpCodeSimdTbl::create,
    );
    set(
        "0x001110000xxxxx0xx100xxxxxxxxxx",
        list,
        InstName::Tbx_V,
        OpCodeSimdTbl::create,
    );
    set(
        "0>001110<<0xxxxx001010xxxxxxxxxx",
        list,
        InstName::Trn1_V,
        OpCodeSimdReg::create,
    );
    set(
        "0>001110<<0xxxxx011010xxxxxxxxxx",
        list,
        InstName::Trn2_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x101110<<1xxxxx011111xxxxxxxxxx",
        list,
        InstName::Uaba_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x101110<<1xxxxx010100xxxxxxxxxx",
        list,
        InstName::Uabal_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x101110<<1xxxxx011101xxxxxxxxxx",
        list,
        InstName::Uabd_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x101110<<1xxxxx011100xxxxxxxxxx",
        list,
        InstName::Uabdl_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x101110<<100000011010xxxxxxxxxx",
        list,
        InstName::Uadalp_V,
        OpCodeSimd::create,
    );
    set(
        "0x101110<<1xxxxx000000xxxxxxxxxx",
        list,
        InstName::Uaddl_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x101110<<100000001010xxxxxxxxxx",
        list,
        InstName::Uaddlp_V,
        OpCodeSimd::create,
    );
    set(
        "001011100x110000001110xxxxxxxxxx",
        list,
        InstName::Uaddlv_V,
        OpCodeSimd::create,
    );
    set(
        "01101110<<110000001110xxxxxxxxxx",
        list,
        InstName::Uaddlv_V,
        OpCodeSimd::create,
    );
    set(
        "0x101110<<1xxxxx000100xxxxxxxxxx",
        list,
        InstName::Uaddw_V,
        OpCodeSimdReg::create,
    );
    set(
        "x00111100x100011000000xxxxxxxxxx",
        list,
        InstName::Ucvtf_Gp,
        OpCodeSimdCvt::create,
    );
    set(
        ">00111100x000011>xxxxxxxxxxxxxxx",
        list,
        InstName::Ucvtf_Gp_Fixed,
        OpCodeSimdCvt::create,
    );
    set(
        "011111100x100001110110xxxxxxxxxx",
        list,
        InstName::Ucvtf_S,
        OpCodeSimd::create,
    );
    set(
        "011111110>>xxxxx111001xxxxxxxxxx",
        list,
        InstName::Ucvtf_S_Fixed,
        OpCodeSimdShImm::create,
    );
    set(
        "0>1011100<100001110110xxxxxxxxxx",
        list,
        InstName::Ucvtf_V,
        OpCodeSimd::create,
    );
    set(
        "0x101111001xxxxx111001xxxxxxxxxx",
        list,
        InstName::Ucvtf_V_Fixed,
        OpCodeSimdShImm::create,
    );
    set(
        "0110111101xxxxxx111001xxxxxxxxxx",
        list,
        InstName::Ucvtf_V_Fixed,
        OpCodeSimdShImm::create,
    );
    set(
        "0x101110<<1xxxxx000001xxxxxxxxxx",
        list,
        InstName::Uhadd_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x101110<<1xxxxx001001xxxxxxxxxx",
        list,
        InstName::Uhsub_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x101110<<1xxxxx011001xxxxxxxxxx",
        list,
        InstName::Umax_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x101110<<1xxxxx101001xxxxxxxxxx",
        list,
        InstName::Umaxp_V,
        OpCodeSimdReg::create,
    );
    set(
        "001011100x110000101010xxxxxxxxxx",
        list,
        InstName::Umaxv_V,
        OpCodeSimd::create,
    );
    set(
        "01101110<<110000101010xxxxxxxxxx",
        list,
        InstName::Umaxv_V,
        OpCodeSimd::create,
    );
    set(
        "0x101110<<1xxxxx011011xxxxxxxxxx",
        list,
        InstName::Umin_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x101110<<1xxxxx101011xxxxxxxxxx",
        list,
        InstName::Uminp_V,
        OpCodeSimdReg::create,
    );
    set(
        "001011100x110001101010xxxxxxxxxx",
        list,
        InstName::Uminv_V,
        OpCodeSimd::create,
    );
    set(
        "01101110<<110001101010xxxxxxxxxx",
        list,
        InstName::Uminv_V,
        OpCodeSimd::create,
    );
    set(
        "0x101110<<1xxxxx100000xxxxxxxxxx",
        list,
        InstName::Umlal_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x101111xxxxxxxx0010x0xxxxxxxxxx",
        list,
        InstName::Umlal_Ve,
        OpCodeSimdRegElem::create,
    );
    set(
        "0x101110<<1xxxxx101000xxxxxxxxxx",
        list,
        InstName::Umlsl_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x101111xxxxxxxx0110x0xxxxxxxxxx",
        list,
        InstName::Umlsl_Ve,
        OpCodeSimdRegElem::create,
    );
    set(
        "0x001110000xxxxx001111xxxxxxxxxx",
        list,
        InstName::Umov_S,
        OpCodeSimdIns::create,
    );
    set(
        "0x101110<<1xxxxx110000xxxxxxxxxx",
        list,
        InstName::Umull_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x101111xxxxxxxx1010x0xxxxxxxxxx",
        list,
        InstName::Umull_Ve,
        OpCodeSimdRegElem::create,
    );
    set(
        "01111110xx1xxxxx000011xxxxxxxxxx",
        list,
        InstName::Uqadd_S,
        OpCodeSimdReg::create,
    );
    set(
        "0>101110<<1xxxxx000011xxxxxxxxxx",
        list,
        InstName::Uqadd_V,
        OpCodeSimdReg::create,
    );
    set(
        "0>101110<<1xxxxx010111xxxxxxxxxx",
        list,
        InstName::Uqrshl_V,
        OpCodeSimdReg::create,
    );
    set(
        "0111111100>>>xxx100111xxxxxxxxxx",
        list,
        InstName::Uqrshrn_S,
        OpCodeSimdShImm::create,
    );
    set(
        "0x10111100>>>xxx100111xxxxxxxxxx",
        list,
        InstName::Uqrshrn_V,
        OpCodeSimdShImm::create,
    );
    set(
        "0>101110<<1xxxxx010011xxxxxxxxxx",
        list,
        InstName::Uqshl_V,
        OpCodeSimdReg::create,
    );
    set(
        "0111111100>>>xxx100101xxxxxxxxxx",
        list,
        InstName::Uqshrn_S,
        OpCodeSimdShImm::create,
    );
    set(
        "0x10111100>>>xxx100101xxxxxxxxxx",
        list,
        InstName::Uqshrn_V,
        OpCodeSimdShImm::create,
    );
    set(
        "01111110xx1xxxxx001011xxxxxxxxxx",
        list,
        InstName::Uqsub_S,
        OpCodeSimdReg::create,
    );
    set(
        "0>101110<<1xxxxx001011xxxxxxxxxx",
        list,
        InstName::Uqsub_V,
        OpCodeSimdReg::create,
    );
    set(
        "01111110<<100001010010xxxxxxxxxx",
        list,
        InstName::Uqxtn_S,
        OpCodeSimd::create,
    );
    set(
        "0x101110<<100001010010xxxxxxxxxx",
        list,
        InstName::Uqxtn_V,
        OpCodeSimd::create,
    );
    set(
        "0x101110<<1xxxxx000101xxxxxxxxxx",
        list,
        InstName::Urhadd_V,
        OpCodeSimdReg::create,
    );
    set(
        "0>101110<<1xxxxx010101xxxxxxxxxx",
        list,
        InstName::Urshl_V,
        OpCodeSimdReg::create,
    );
    set(
        "0111111101xxxxxx001001xxxxxxxxxx",
        list,
        InstName::Urshr_S,
        OpCodeSimdShImm::create,
    );
    set(
        "0x10111100>>>xxx001001xxxxxxxxxx",
        list,
        InstName::Urshr_V,
        OpCodeSimdShImm::create,
    );
    set(
        "0110111101xxxxxx001001xxxxxxxxxx",
        list,
        InstName::Urshr_V,
        OpCodeSimdShImm::create,
    );
    set(
        "0111111101xxxxxx001101xxxxxxxxxx",
        list,
        InstName::Ursra_S,
        OpCodeSimdShImm::create,
    );
    set(
        "0x10111100>>>xxx001101xxxxxxxxxx",
        list,
        InstName::Ursra_V,
        OpCodeSimdShImm::create,
    );
    set(
        "0110111101xxxxxx001101xxxxxxxxxx",
        list,
        InstName::Ursra_V,
        OpCodeSimdShImm::create,
    );
    set(
        "01111110111xxxxx010001xxxxxxxxxx",
        list,
        InstName::Ushl_S,
        OpCodeSimdReg::create,
    );
    set(
        "0>101110<<1xxxxx010001xxxxxxxxxx",
        list,
        InstName::Ushl_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x10111100>>>xxx101001xxxxxxxxxx",
        list,
        InstName::Ushll_V,
        OpCodeSimdShImm::create,
    );
    set(
        "0111111101xxxxxx000001xxxxxxxxxx",
        list,
        InstName::Ushr_S,
        OpCodeSimdShImm::create,
    );
    set(
        "0x10111100>>>xxx000001xxxxxxxxxx",
        list,
        InstName::Ushr_V,
        OpCodeSimdShImm::create,
    );
    set(
        "0110111101xxxxxx000001xxxxxxxxxx",
        list,
        InstName::Ushr_V,
        OpCodeSimdShImm::create,
    );
    set(
        "01111110xx100000001110xxxxxxxxxx",
        list,
        InstName::Usqadd_S,
        OpCodeSimd::create,
    );
    set(
        "0>101110<<100000001110xxxxxxxxxx",
        list,
        InstName::Usqadd_V,
        OpCodeSimd::create,
    );
    set(
        "0111111101xxxxxx000101xxxxxxxxxx",
        list,
        InstName::Usra_S,
        OpCodeSimdShImm::create,
    );
    set(
        "0x10111100>>>xxx000101xxxxxxxxxx",
        list,
        InstName::Usra_V,
        OpCodeSimdShImm::create,
    );
    set(
        "0110111101xxxxxx000101xxxxxxxxxx",
        list,
        InstName::Usra_V,
        OpCodeSimdShImm::create,
    );
    set(
        "0x101110<<1xxxxx001000xxxxxxxxxx",
        list,
        InstName::Usubl_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x101110<<1xxxxx001100xxxxxxxxxx",
        list,
        InstName::Usubw_V,
        OpCodeSimdReg::create,
    );
    set(
        "0>001110<<0xxxxx000110xxxxxxxxxx",
        list,
        InstName::Uzp1_V,
        OpCodeSimdReg::create,
    );
    set(
        "0>001110<<0xxxxx010110xxxxxxxxxx",
        list,
        InstName::Uzp2_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x001110<<100001001010xxxxxxxxxx",
        list,
        InstName::Xtn_V,
        OpCodeSimd::create,
    );
    set(
        "0>001110<<0xxxxx001110xxxxxxxxxx",
        list,
        InstName::Zip1_V,
        OpCodeSimdReg::create,
    );
    set(
        "0>001110<<0xxxxx011110xxxxxxxxxx",
        list,
        InstName::Zip2_V,
        OpCodeSimdReg::create,
    );

    // -----------------------------------------------------------------------
    // Switch 2 (Cortex-A78C) ARMv8.1 / ARMv8.2 / ARMv8.3 extensions:
    // FEAT_LSE, FEAT_LRCPC, FEAT_PAuth, FEAT_DotProd, and extended AdvSIMD.
    // -----------------------------------------------------------------------
    use opcode::{OpCodeAluBinary, OpCodeBReg, OpCodeMemEx, OpCodeMemImm, OpCodeSystem};

    // FEAT_PAuth: authenticated returns & indirect branches (passthrough when PAC keys inactive)
    set(
        "110101100101111100001x1111111111",
        list,
        InstName::Ret,
        OpCodeBReg::create_ret_auth,
    );
    set(
        "110101100001111100001xxxxxx11111",
        list,
        InstName::Br,
        OpCodeBReg::create_auth,
    );
    set(
        "110101110001111100001xxxxxxxxxxx",
        list,
        InstName::Br,
        OpCodeBReg::create_auth,
    );
    set(
        "110101100011111100001xxxxxx11111",
        list,
        InstName::Blr,
        OpCodeBReg::create_auth,
    );
    set(
        "110101110011111100001xxxxxxxxxxx",
        list,
        InstName::Blr,
        OpCodeBReg::create_auth,
    );
    // PACIA/PACIB/PACDA/PACDB/AUTIA/AUTIB/AUTDA/AUTDB (1-source) & XPACI/XPACD
    set(
        "1101101011000001000xxxxxxxxxxxxx",
        list,
        InstName::Nop,
        OpCodeSystem::create,
    );
    set(
        "110110101100000101000x11111xxxxx",
        list,
        InstName::Nop,
        OpCodeSystem::create,
    );
    // PACGA Xd, Xn, Xm
    set(
        "10011010110xxxxx001100xxxxxxxxxx",
        list,
        InstName::Pacga,
        OpCodeAluBinary::create,
    );
    // LDRAA / LDRAB Xt, [Xn|SP, #simm10*8]{!}
    set(
        "11111000x01xxxxxxxxxx1xxxxxxxxxx",
        list,
        InstName::Ldr,
        OpCodeMemImm::create_ldra,
    );

    // FEAT_LRCPC: LDAPR / LDAPRB / LDAPRH
    set(
        "xx11100010111111110000xxxxxxxxxx",
        list,
        InstName::Ldar,
        OpCodeMemEx::create,
    );

    // FEAT_LSE: CAS / CASA / CASL / CASAL (8/16/32/64-bit)
    set(
        "xx0010001x1xxxxxx11111xxxxxxxxxx",
        list,
        InstName::Cas,
        OpCodeMemEx::create,
    );
    // FEAT_LSE: CASP / CASPA / CASPL / CASPAL (32/64-bit pair)
    set(
        "0x0010000x1xxxxxx11111xxxxxxxxxx",
        list,
        InstName::Casp,
        OpCodeMemEx::create_casp,
    );
    // FEAT_LSE: SWP / SWPA / SWPL / SWPAL
    set(
        "xx111000xx1xxxxx100000xxxxxxxxxx",
        list,
        InstName::Swp,
        OpCodeMemEx::create,
    );
    // FEAT_LSE: LDADD/LDCLR/LDEOR/LDSET/LDSMAX/LDSMIN/LDUMAX/LDUMIN (+ A/L/AL + ST* aliases)
    set(
        "xx111000xx1xxxxx000000xxxxxxxxxx",
        list,
        InstName::Ldadd,
        OpCodeMemEx::create,
    );
    set(
        "xx111000xx1xxxxx000100xxxxxxxxxx",
        list,
        InstName::Ldclr,
        OpCodeMemEx::create,
    );
    set(
        "xx111000xx1xxxxx001000xxxxxxxxxx",
        list,
        InstName::Ldeor,
        OpCodeMemEx::create,
    );
    set(
        "xx111000xx1xxxxx001100xxxxxxxxxx",
        list,
        InstName::Ldset,
        OpCodeMemEx::create,
    );
    set(
        "xx111000xx1xxxxx010000xxxxxxxxxx",
        list,
        InstName::Ldsmax,
        OpCodeMemEx::create,
    );
    set(
        "xx111000xx1xxxxx010100xxxxxxxxxx",
        list,
        InstName::Ldsmin,
        OpCodeMemEx::create,
    );
    set(
        "xx111000xx1xxxxx011000xxxxxxxxxx",
        list,
        InstName::Ldumax,
        OpCodeMemEx::create,
    );
    set(
        "xx111000xx1xxxxx011100xxxxxxxxxx",
        list,
        InstName::Ldumin,
        OpCodeMemEx::create,
    );

    // FEAT_DotProd: SDOT / UDOT (vector & by-element)
    set(
        "0x001110100xxxxx100101xxxxxxxxxx",
        list,
        InstName::Sdot_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x101110100xxxxx100101xxxxxxxxxx",
        list,
        InstName::Udot_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x00111110xxxxxx1110x0xxxxxxxxxx",
        list,
        InstName::Sdot_Ve,
        OpCodeSimdRegElem::create,
    );
    set(
        "0x10111110xxxxxx1110x0xxxxxxxxxx",
        list,
        InstName::Udot_Ve,
        OpCodeSimdRegElem::create,
    );

    // AdvSIMD saturating doubling multiply-add/sub/mul long (vector & by-element, size 01/10)
    set(
        "0x001110011xxxxx100100xxxxxxxxxx",
        list,
        InstName::Sqdmlal_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x001110101xxxxx100100xxxxxxxxxx",
        list,
        InstName::Sqdmlal_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x001110011xxxxx101100xxxxxxxxxx",
        list,
        InstName::Sqdmlsl_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x001110101xxxxx101100xxxxxxxxxx",
        list,
        InstName::Sqdmlsl_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x001110011xxxxx110100xxxxxxxxxx",
        list,
        InstName::Sqdmull_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x001110101xxxxx110100xxxxxxxxxx",
        list,
        InstName::Sqdmull_V,
        OpCodeSimdReg::create,
    );
    set(
        "0x00111101xxxxxx0011x0xxxxxxxxxx",
        list,
        InstName::Sqdmlal_Ve,
        OpCodeSimdRegElem::create,
    );
    set(
        "0x00111110xxxxxx0011x0xxxxxxxxxx",
        list,
        InstName::Sqdmlal_Ve,
        OpCodeSimdRegElem::create,
    );
    set(
        "0x00111101xxxxxx0111x0xxxxxxxxxx",
        list,
        InstName::Sqdmlsl_Ve,
        OpCodeSimdRegElem::create,
    );
    set(
        "0x00111110xxxxxx0111x0xxxxxxxxxx",
        list,
        InstName::Sqdmlsl_Ve,
        OpCodeSimdRegElem::create,
    );
    set(
        "0x00111101xxxxxx1011x0xxxxxxxxxx",
        list,
        InstName::Sqdmull_Ve,
        OpCodeSimdRegElem::create,
    );
    set(
        "0x00111110xxxxxx1011x0xxxxxxxxxx",
        list,
        InstName::Sqdmull_Ve,
        OpCodeSimdRegElem::create,
    );

    // AdvSIMD SQSHLU & UQSHL (immediate, scalar & vector)
    set(
        "0x1011110>>>>xxx011001xxxxxxxxxx",
        list,
        InstName::Sqshlu_Vi,
        OpCodeSimdShImm::create,
    );
    set(
        "011111110>>>>xxx011001xxxxxxxxxx",
        list,
        InstName::Sqshlu_Si,
        OpCodeSimdShImm::create,
    );
    set(
        "0x1011110>>>>xxx011101xxxxxxxxxx",
        list,
        InstName::Uqshl_Vi,
        OpCodeSimdShImm::create,
    );
    set(
        "011111110>>>>xxx011101xxxxxxxxxx",
        list,
        InstName::Uqshl_Si,
        OpCodeSimdShImm::create,
    );

    // FEAT_MTE: STG (untagged passthrough when MTE inactive in userspace)
    set(
        "11011001001xxxxxxxxxx0xxxxxxxxxx",
        list,
        InstName::Nop,
        OpCodeSystem::create,
    );

    // FEAT_FP16: FABS / FNEG (half-precision vector, 4H / 8H)
    set(
        "0x00111011111000111110xxxxxxxxxx",
        list,
        InstName::Fabs_V,
        OpCodeSimd::create,
    );
    set(
        "0x10111011111000111110xxxxxxxxxx",
        list,
        InstName::Fneg_V,
        OpCodeSimd::create,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_builds_successfully() {
        let table = OpCodeTable::new_a64();
        assert!(table.entry_count() > 100, "table should have many entries");
    }

    #[test]
    fn decode_nop() {
        let table = OpCodeTable::new_a64();
        let nop = 0xD503201F_u32; // NOP encoding
        let op = table.decode(0x1000, nop);
        assert_eq!(op.inst_name(), InstName::Nop);
    }

    #[test]
    fn decodes_newly_wired_simd_fp_forms() {
        // These A64 FP/SIMD forms (§7 #38) had emit fns but no decode entry until
        // wired; a canonical encoding of each must now decode to the right name
        // (they previously decoded to `Undefined`).
        let table = OpCodeTable::new_a64();
        let cases = [
            (0x6E20_9800u32, InstName::Cmle_V),
            (0x4E20_A800, InstName::Cmlt_V),
            (0x5E21_C800, InstName::Fcvtas_S),
            (0x4E21_C800, InstName::Fcvtas_V),
            (0x7E21_C800, InstName::Fcvtau_S),
            (0x6E21_C800, InstName::Fcvtau_V),
            (0x5E21_A800, InstName::Fcvtns_S),
            (0x7E21_A800, InstName::Fcvtnu_S),
            (0x6E21_A800, InstName::Fcvtnu_V),
            (0x5EA1_B800, InstName::Fcvtzs_S),
            (0x0F20_FC00, InstName::Fcvtzs_V_Fixed),
            (0x7EA1_B800, InstName::Fcvtzu_S),
            (0x2F20_FC00, InstName::Fcvtzu_V_Fixed),
            (0x1E20_4000, InstName::Fmov_S),
            (0x5F60_E400, InstName::Scvtf_S_Fixed),
            (0x5F78_7400, InstName::Sqshl_Si),
            (0x0F38_7400, InstName::Sqshl_Vi),
            (0x7F60_E400, InstName::Ucvtf_S_Fixed),
            (0x2E20_0400, InstName::Uhadd_V),
            (0x2E20_2400, InstName::Uhsub_V),
        ];
        for (enc, name) in cases {
            assert_eq!(
                table.decode(0x1000, enc).inst_name(),
                name,
                "encoding {enc:#010X} should decode to {name:?}"
            );
        }
    }

    #[test]
    fn decode_add_imm() {
        let table = OpCodeTable::new_a64();
        // ADD X0, X1, #1 -> sf=1, op=0, S=0, shift=0, imm12=1, Rn=1, Rd=0
        // 1 00 100010 0 000000000001 00001 00000
        let op_code: u32 = 0x91000420;
        let op = table.decode(0, op_code);
        assert_eq!(op.inst_name(), InstName::Add);
        if let OpCode::AluImm(ref alu_imm) = op {
            assert_eq!(alu_imm.alu.rd, 0); // X0
            assert_eq!(alu_imm.alu.rn, 1); // X1
            assert_eq!(alu_imm.immediate, 1);
        } else {
            panic!("expected AluImm variant");
        }
    }

    #[test]
    fn decode_b_unconditional() {
        let table = OpCodeTable::new_a64();
        // B #8 -> 000101 00 0000 0000 0000 0000 0000 0010
        let op_code: u32 = 0x14000002;
        let op = table.decode(0x1000, op_code);
        assert_eq!(op.inst_name(), InstName::B);
        if let OpCode::BImmAl(ref b) = op {
            assert_eq!(b.bimm.immediate, 0x1008);
        } else {
            panic!("expected BImmAl variant");
        }
    }

    #[test]
    fn decode_svc() {
        let table = OpCodeTable::new_a64();
        // SVC #0x80 -> 11010100 000 0000000010000000 00001
        let op_code: u32 = 0xD4001001;
        let op = table.decode(0, op_code);
        assert_eq!(op.inst_name(), InstName::Svc);
        if let OpCode::Exception(ref exc) = op {
            assert_eq!(exc.id, 0x80);
        } else {
            panic!("expected Exception variant");
        }
    }

    #[test]
    fn decode_unknown_returns_undefined() {
        let table = OpCodeTable::new_a64();
        // All zeros is not a valid encoding
        let op = table.decode(0, 0x00000000);
        assert_eq!(op.inst_name(), InstName::Und);
    }

    #[test]
    fn decode_frint_family() {
        // Every FP round-to-integral variant (scalar + vector) must decode to its
        // own InstName. The scalar `Frinta_S` (0x1e664001 = `FRINTA D1, D0`) is the
        // instruction that previously decoded to `Und`, hanging the `powf` used by
        // Pokemon Scarlet's sRGB colour-encode. Encodings are the canonical ARMv8
        // forms cross-checked against C# `ARMeilleure/Decoders/OpCodeTable.cs`.
        let table = OpCodeTable::new_a64();
        let cases: &[(u32, InstName)] = &[
            (0x1e64_4001, InstName::Frintn_S),
            (0x1e64_c001, InstName::Frintp_S),
            (0x1e65_4001, InstName::Frintm_S),
            (0x1e65_c001, InstName::Frintz_S),
            (0x1e66_4001, InstName::Frinta_S),
            (0x1e67_4001, InstName::Frintx_S),
            (0x1e67_c001, InstName::Frinti_S),
            (0x4e21_8802, InstName::Frintn_V),
            (0x4e21_9802, InstName::Frintm_V),
            (0x4ea1_8802, InstName::Frintp_V),
            (0x4ea1_9802, InstName::Frintz_V),
            (0x6e21_8802, InstName::Frinta_V),
            (0x6e21_9802, InstName::Frintx_V),
            (0x6ea1_9802, InstName::Frinti_V),
        ];
        for &(word, name) in cases {
            assert_eq!(
                table.decode(0, word).inst_name(),
                name,
                "FRINT encoding {word:#010x} should decode to {name:?}",
            );
        }
    }

    #[test]
    fn decode_fp_abs_neg_compare_family() {
        // The FP abs/neg/compare SIMD family. `Fabs_V` (0x4ea0f822) was the boot
        // blocker (decoded `Und`); `Fneg_V` had been mis-decoding as `Fsqrt_V`; the
        // whole `Fcmeq/ge/gt/le/lt` + `Facge/gt` family was absent. Words are the
        // canonical ARMv8 encodings, cross-checked against C# `OpCodeTable.cs`; the
        // two-form compares (register + compare-vs-zero) are both covered.
        let table = OpCodeTable::new_a64();
        let cases: &[(u32, InstName)] = &[
            (0x1e20_c022, InstName::Fabs_S),
            (0x4ea0_f822, InstName::Fabs_V),
            (0x6ea0_f822, InstName::Fneg_V),
            (0x6ea1_f822, InstName::Fsqrt_V),
            // register forms
            (0x4e23_e422, InstName::Fcmeq_V),
            (0x5e23_e422, InstName::Fcmeq_S),
            (0x6e23_e422, InstName::Fcmge_V),
            (0x7e23_e422, InstName::Fcmge_S),
            (0x6ea3_e422, InstName::Fcmgt_V),
            (0x7ea3_e422, InstName::Fcmgt_S),
            (0x6e23_ec22, InstName::Facge_V),
            (0x7e23_ec22, InstName::Facge_S),
            (0x6ea3_ec22, InstName::Facgt_V),
            (0x7ea3_ec22, InstName::Facgt_S),
            // compare-against-zero forms
            (0x4ea0_d822, InstName::Fcmeq_V),
            (0x6ea0_c822, InstName::Fcmge_V),
            (0x4ea0_c822, InstName::Fcmgt_V),
            (0x6ea0_d822, InstName::Fcmle_V),
            (0x4ea0_e822, InstName::Fcmlt_V),
            (0x7ea0_d822, InstName::Fcmle_S),
            (0x5ea0_e822, InstName::Fcmlt_S),
            (0x5ea0_d822, InstName::Fcmeq_S),
            (0x7ea0_c822, InstName::Fcmge_S),
            (0x5ea0_c822, InstName::Fcmgt_S),
        ];
        for &(word, name) in cases {
            assert_eq!(
                table.decode(0, word).inst_name(),
                name,
                "FP-compare encoding {word:#010x} should decode to {name:?}",
            );
        }
    }

    #[test]
    fn decode_fp_by_element_family() {
        // The by-element FP multiply/multiply-accumulate family. `Fmul_Ve`
        // (0x4f839041) and `Fmla_Ve` (0x4fa31081) are the boot-blocking words; the
        // vector `_Ve` patterns had the FP marker (bit 23) and opcode bit 12
        // mis-transcribed (-> `Und`), `Fmulx_Ve` plus all four scalar `_Se` forms
        // were absent. Canonical ARMv8 encodings, cross-checked against C#.
        let table = OpCodeTable::new_a64();
        let cases: &[(u32, InstName)] = &[
            (0x4f83_9041, InstName::Fmul_Ve),
            (0x4fa3_1081, InstName::Fmla_Ve),
            (0x0f80_5000, InstName::Fmls_Ve),
            (0x2f80_9000, InstName::Fmulx_Ve),
            (0x5f80_1000, InstName::Fmla_Se),
            (0x5f80_5000, InstName::Fmls_Se),
            (0x5f80_9000, InstName::Fmul_Se),
            (0x7f80_9000, InstName::Fmulx_Se),
        ];
        for &(word, name) in cases {
            assert_eq!(
                table.decode(0, word).inst_name(),
                name,
                "FP by-element encoding {word:#010x} should decode to {name:?}",
            );
        }
    }

    #[test]
    fn decode_cmtst_vector() {
        // `CMTST` (vector) -- the register bitwise-test compare. The vector form was
        // missing (only `Cmtst_S` was registered), so it decoded to `Und`;
        // `0x4eb18c63` (`CMTST V3.16B, V3.16B, V17.16B`) is the boot-blocking word.
        let table = OpCodeTable::new_a64();
        for word in [0x4eb1_8c63_u32, 0x4e23_8c22] {
            assert_eq!(
                table.decode(0, word).inst_name(),
                InstName::Cmtst_V,
                "CMTST encoding {word:#010x} should decode to Cmtst_V",
            );
        }
    }

    #[test]
    fn decode_ret() {
        let table = OpCodeTable::new_a64();
        // RET X30 -> 1101011001011111000000 11110 00000
        let op_code: u32 = 0xD65F03C0;
        let op = table.decode(0, op_code);
        assert_eq!(op.inst_name(), InstName::Ret);
        if let OpCode::BReg(ref breg) = op {
            assert_eq!(breg.rn, 30); // X30 (link register)
        } else {
            panic!("expected BReg variant");
        }
    }

    #[test]
    fn decode_movz() {
        let table = OpCodeTable::new_a64();
        // MOVZ X0, #0x1234 -> 110100101 00 0001001000110100 00000
        let op_code: u32 = 0xD2824680;
        let op = table.decode(0, op_code);
        assert_eq!(op.inst_name(), InstName::Movz);
        if let OpCode::Mov(ref mov) = op {
            assert_eq!(mov.rd, 0);
            assert_eq!(mov.immediate, 0x1234);
        } else {
            panic!("expected Mov variant");
        }
    }

    /// Differential parity against the reference decoder (`ARMeilleure`
    /// `Decoders/OpCodeTable.cs`).
    ///
    /// The golden vectors in `a64_decode_vectors.txt` are `(opcode, InstName)`
    /// pairs produced by an oracle that reimplements the C# `Set`/`Get` table
    /// algorithm and reads the C# `SetA64` patterns directly (independent of
    /// this Rust table). They cover a canonical opcode set for every one of the
    /// 600 `SetA64` entries (all 472 `InstName`s), a deterministic pseudo-random
    /// sample, and targeted regression opcodes for the widening bugs the table
    /// regeneration fixed (e.g. `FSUB` vector must not alias `FADD`, and
    /// compare-vs-zero forms must not alias the register-operand forms).
    #[test]
    fn matches_reference_decoder() {
        let table = OpCodeTable::new_a64();
        let vectors = include_str!("a64_decode_vectors.txt");
        let mut checked = 0usize;
        for line in vectors.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let (hex, expected) = line.split_once(' ').expect("malformed vector line");
            let op_code = u32::from_str_radix(hex, 16).expect("bad opcode hex");
            let got = table.table_inst_name(op_code);
            assert_eq!(
                format!("{got:?}"),
                expected,
                "opcode {op_code:#010x} decoded to {got:?}, reference says {expected}"
            );
            checked += 1;
        }
        assert!(
            checked > 7000,
            "expected the full vector set, got {checked}"
        );
    }

    /// Focused regression assertions for the specific decode bugs the widened
    /// table exhibited before it was regenerated verbatim from the reference.
    #[test]
    fn regenerated_table_fixes_widening_bugs() {
        let table = OpCodeTable::new_a64();
        let name = |op: u32| table.decode(0x1000, op).inst_name();

        // FSUB (vector, 4S) has bit23 = 1; the widened `Fadd_V` pattern
        // (bit23 = x, registered first) used to swallow it. It must be `Fsub_V`.
        assert_eq!(name(0x4EA0_D400), InstName::Fsub_V);
        assert_eq!(name(0x4E20_D400), InstName::Fadd_V); // FADD (bit23 = 0)

        // CMLE (vector, vs #0) is a single-operand form; it decodes via the base
        // `OpCodeSimd`, not `OpCodeSimdReg` (else emit reads a bogus Rm).
        assert_eq!(name(0x6EE0_9800), InstName::Cmle_V);
        let cmle = table.decode(0x1000, 0x6EE0_9800);
        assert!(
            matches!(cmle, OpCode::Simd(_)),
            "CMLE vs #0 must build OpCodeSimd (no register operand), got {cmle:?}"
        );

        // Reserved size fields are rejected. Scalar ABS is `size == 11` only; a
        // `size == 00` encoding must be Undefined, not a widened `Abs_S`.
        assert_eq!(name(0x5EE0_B800), InstName::Abs_S); // size = 11 (valid)
        assert_eq!(name(0x5E20_B800), InstName::Und); // size = 00 (reserved)

        // The `<<` reserved shift-type on ADD (shifted register) is excluded:
        // shift == 11 (ROR) is unallocated for ADD/SUB and must be Undefined.
        // ADD W0,W0,W0, shift=11: 0 0001011 11 0 00000 000000 00000 00000
        assert_eq!(name(0x0BC0_0000), InstName::Und);
        assert_eq!(name(0x0B00_0000), InstName::Add); // shift=00 (LSL): valid
    }

    /// The faithful decode table routes many more SIMD encodings to real
    /// instructions than the old subset table did, which exposed that several
    /// `OpCode` constructors were missing the reference's reserved-encoding
    /// validation (they would reach an emit assert on an out-of-range size).
    /// Each of these must now demote to `Undefined` exactly as the C# `OpCode`
    /// constructors do (`Size > 4`, non-{H,S} element size, `opc == 3` literal).
    #[test]
    fn simd_constructors_reject_reserved_encodings() {
        let table = OpCodeTable::new_a64();
        let name = |op: u32| table.decode(0x1000, op).inst_name();

        // SIMD LDR/STR (`OpCodeSimdMemImm`/`OpCodeSimdMemReg`): `Size |= (op >>
        // 21) & 4` then `Size > 4` is reserved.
        assert_eq!(name(0x7CD1_3CCB), InstName::Und); // LDR (reg), reserved size:opc
        assert_eq!(name(0xFCCE_84E4), InstName::Und); // LDR (imm), reserved size:opc
        assert_eq!(name(0xBC94_CC14), InstName::Und); // STR (imm), reserved size:opc

        // SIMD by-element (`OpCodeSimdRegElem`): only H(1)/S(2) element sizes are
        // valid; B(0)/D(3) are reserved.
        assert_eq!(name(0x0FE9_2A6C), InstName::Und); // SMLAL (by elem), size = 3
        assert_eq!(name(0x2FE9_22D7), InstName::Und); // UMLAL (by elem), size = 3

        // SIMD LDR (literal) `opc == 3` is reserved (`OpCodeSimdMemLit`).
        assert_eq!(name(0xDC00_0100), InstName::Und);
    }
}
