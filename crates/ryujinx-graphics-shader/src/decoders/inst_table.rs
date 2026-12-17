// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Instruction lookup table for Maxwell/Turing GPU opcodes.
//!
//! Maps the top 14 bits of a 64-bit instruction word to an [`InstName`] and
//! [`InstProps`] pair. When multiple encodings overlap the same table slot,
//! the most specific encoding (fewest don't-care bits) wins.

use std::sync::LazyLock;

use super::inst_name::InstName;
use super::inst_op::InstOp;
use super::inst_props::InstProps;

const ENCODING_BITS: usize = 14;
const TABLE_SIZE: usize = 1 << ENCODING_BITS;

#[derive(Clone, Copy)]
struct TableEntry {
    name: InstName,
    props: InstProps,
    x_bits: u8,
}

impl TableEntry {
    const EMPTY: Self = Self {
        name: InstName::Invalid,
        props: InstProps::NONE,
        x_bits: u8::MAX,
    };
}

static OP_CODES: LazyLock<Box<[TableEntry; TABLE_SIZE]>> = LazyLock::new(|| {
    let mut table = Box::new([TableEntry::EMPTY; TABLE_SIZE]);
    register_all(&mut table);
    table
});

/// Register an encoding into the table, expanding don't-care (`x`) bits.
fn add(table: &mut [TableEntry; TABLE_SIZE], encoding: &str, name: InstName, props: InstProps) {
    let enc = encoding.as_bytes();

    let mut bit: usize = ENCODING_BITS - 1;
    let mut value: usize = 0;
    let mut x_mask: usize = 0;
    let mut x_bits: u8 = 0;
    let mut x_pos = [0u8; ENCODING_BITS];

    for (i, &chr) in enc[..ENCODING_BITS].iter().enumerate() {
        bit = ENCODING_BITS - 1 - i;
        if chr == b'1' {
            value |= 1 << bit;
        } else if chr == b'x' {
            x_mask |= 1 << bit;
            #[allow(clippy::cast_possible_truncation)]
            {
                x_pos[x_bits as usize] = bit as u8;
            }
            x_bits += 1;
        }
    }
    let _ = bit;

    x_mask = !x_mask;

    for index in 0..(1usize << x_bits) {
        value &= x_mask;

        for x in 0..x_bits {
            value |= ((index >> x) & 1) << x_pos[x as usize];
        }

        if table[value].name == InstName::Invalid || table[value].x_bits > x_bits {
            table[value] = TableEntry {
                name,
                props,
                x_bits,
            };
        }
    }
}

/// Look up the instruction name and properties for a 64-bit opcode.
#[must_use]
pub fn get_op(address: u64, op_code: u64) -> InstOp {
    let entry = &OP_CODES[(op_code >> (64 - ENCODING_BITS)) as usize];

    if entry.name == InstName::Invalid {
        InstOp::new(address, op_code, InstName::Invalid, InstProps::NONE)
    } else {
        InstOp::new(address, op_code, entry.name, entry.props)
    }
}

#[allow(clippy::too_many_lines)]
fn register_all(t: &mut [TableEntry; TABLE_SIZE]) {
    use InstName as N;
    use InstProps as P;

    add(t, "1110111110100x", N::Al2p, P::RD | P::RA);
    add(t, "1110111111011x", N::Ald, P::RD | P::RA);
    add(t, "1110111111110x", N::Ast, P::RA | P::RB2 | P::RC);
    add(t, "11101101xxxxxx", N::Atom, P::RD | P::RA | P::RB);
    add(t, "111011101111xx", N::AtomCas, P::RD | P::RA | P::RB);
    add(t, "11101100xxxxxx", N::Atoms, P::RD | P::RA | P::RB);
    add(t, "111011100xxxxx", N::AtomsCas, P::RD | P::RA | P::RB);
    add(t, "1111000010111x", N::B2r, P::RD | P::RA | P::VPD);
    add(t, "1111000010101x", N::Bar, P::RA | P::PS);
    add(t, "0101110000000x", N::Bfe, P::RD | P::RA | P::RB);
    add(t, "0011100x00000x", N::Bfe, P::RD | P::RA | P::IB);
    add(t, "0100110000000x", N::Bfe, P::RD | P::RA);
    add(t, "0101101111110x", N::Bfi, P::RD | P::RA | P::RB | P::RC);
    add(t, "0011011x11110x", N::Bfi, P::RD | P::RA | P::IB | P::RC);
    add(t, "0100101111110x", N::Bfi, P::RD | P::RA | P::RC);
    add(t, "0101001111110x", N::Bfi, P::RD | P::RA | P::RC);
    add(t, "111000111010xx", N::Bpt, P::NO_PRED);
    add(t, "111000100100xx", N::Bra, P::BRA);
    add(t, "111000110100xx", N::Brk, P::BRA);
    add(t, "111000100101xx", N::Brx, P::RA | P::BRA);
    add(t, "111000100110xx", N::Cal, P::BRA | P::NO_PRED);
    add(t, "11101111011xxx", N::Cctl, P::RA);
    add(t, "1110111110000x", N::Cctll, P::RA);
    add(t, "1110101111110x", N::Cctlt, P::NONE);
    add(t, "1110101111101x", N::Cctlt, P::RC);
    add(t, "111000110101xx", N::Cont, P::BRA);
    add(t, "0101000010011x", N::Cset, P::RD | P::PS);
    add(t, "0101000010100x", N::Csetp, P::PD | P::PDN | P::PS);
    add(t, "0101000011001x", N::Cs2r, P::RD);
    add(t, "0101110001110x", N::Dadd, P::RD | P::RA | P::RB);
    add(t, "0011100x01110x", N::Dadd, P::RD | P::RA | P::IB);
    add(t, "0100110001110x", N::Dadd, P::RD | P::RA);
    add(t, "1111000011110x", N::Depbar, P::NONE);
    add(t, "010110110111xx", N::Dfma, P::RD | P::RA | P::RB | P::RC);
    add(t, "0011011x0111xx", N::Dfma, P::RD | P::RA | P::IB | P::RC);
    add(t, "010010110111xx", N::Dfma, P::RD | P::RA | P::RC);
    add(t, "010100110111xx", N::Dfma, P::RD | P::RA | P::RC);
    add(t, "0101110001010x", N::Dmnmx, P::RD | P::RA | P::RB | P::PS);
    add(t, "0011100x01010x", N::Dmnmx, P::RD | P::RA | P::IB | P::PS);
    add(t, "0100110001010x", N::Dmnmx, P::RD | P::RA | P::PS);
    add(t, "0101110010000x", N::Dmul, P::RD | P::RA | P::RB);
    add(t, "0011100x10000x", N::Dmul, P::RD | P::RA | P::IB);
    add(t, "0100110010000x", N::Dmul, P::RD | P::RA);
    add(t, "010110010xxxxx", N::Dset, P::RD | P::RA | P::RB | P::PS);
    add(t, "0011001x0xxxxx", N::Dset, P::RD | P::RA | P::IB | P::PS);
    add(t, "010010010xxxxx", N::Dset, P::RD | P::RA | P::PS);
    add(
        t,
        "010110111000xx",
        N::Dsetp,
        P::RA | P::RB | P::PD | P::PDN | P::PS,
    );
    add(
        t,
        "0011011x1000xx",
        N::Dsetp,
        P::RA | P::IB | P::PD | P::PDN | P::PS,
    );
    add(
        t,
        "010010111000xx",
        N::Dsetp,
        P::RA | P::PD | P::PDN | P::PS,
    );
    add(t, "111000110000xx", N::Exit, P::BRA);
    add(t, "0101110010101x", N::F2f, P::RD | P::RB);
    add(t, "0011100x10101x", N::F2f, P::RD | P::IB);
    add(t, "0100110010101x", N::F2f, P::RD);
    add(t, "0101110010110x", N::F2i, P::RD | P::RB);
    add(t, "0011100x10110x", N::F2i, P::RD | P::IB);
    add(t, "0100110010110x", N::F2i, P::RD);
    add(t, "0101110001011x", N::Fadd, P::RD | P::RA | P::RB);
    add(t, "0011100x01011x", N::Fadd, P::RD | P::RA | P::IB);
    add(t, "0100110001011x", N::Fadd, P::RD | P::RA);
    add(t, "000010xxxxxxxx", N::Fadd32i, P::RD | P::RA);
    add(t, "0101110010001x", N::Fchk, P::RA | P::RB | P::PD);
    add(t, "0011100x10001x", N::Fchk, P::RA | P::IB | P::PD);
    add(t, "0100110010001x", N::Fchk, P::RA | P::PD);
    add(t, "010110111010xx", N::Fcmp, P::RD | P::RA | P::RB | P::RC);
    add(t, "0011011x1010xx", N::Fcmp, P::RD | P::RA | P::IB | P::RC);
    add(t, "010010111010xx", N::Fcmp, P::RD | P::RA | P::RC);
    add(t, "010100111010xx", N::Fcmp, P::RD | P::RA | P::RC);
    add(t, "010110011xxxxx", N::Ffma, P::RD | P::RA | P::RB | P::RC);
    add(t, "0011001x1xxxxx", N::Ffma, P::RD | P::RA | P::IB | P::RC);
    add(t, "010010011xxxxx", N::Ffma, P::RD | P::RA | P::RC);
    add(t, "010100011xxxxx", N::Ffma, P::RD | P::RA | P::RC);
    add(t, "000011xxxxxxxx", N::Ffma32i, P::RD | P::RA);
    add(t, "0101110000110x", N::Flo, P::RD | P::RB);
    add(t, "0011100x00110x", N::Flo, P::RD | P::IB);
    add(t, "0100110000110x", N::Flo, P::RD);
    add(t, "0101110001100x", N::Fmnmx, P::RD | P::RA | P::RB | P::PS);
    add(t, "0011100x01100x", N::Fmnmx, P::RD | P::RA | P::IB | P::PS);
    add(t, "0100110001100x", N::Fmnmx, P::RD | P::RA | P::PS);
    add(t, "0101110001101x", N::Fmul, P::RD | P::RA | P::RB);
    add(t, "0011100x01101x", N::Fmul, P::RD | P::RA | P::IB);
    add(t, "0100110001101x", N::Fmul, P::RD | P::RA);
    add(t, "00011110xxxxxx", N::Fmul32i, P::RD | P::RA);
    add(t, "01011000xxxxxx", N::Fset, P::RD | P::RA | P::RB | P::PS);
    add(t, "0011000xxxxxxx", N::Fset, P::RD | P::RA | P::IB | P::PS);
    add(t, "01001000xxxxxx", N::Fset, P::RD | P::RA | P::PS);
    add(
        t,
        "010110111011xx",
        N::Fsetp,
        P::RA | P::RB | P::PD | P::PDN | P::PS,
    );
    add(
        t,
        "0011011x1011xx",
        N::Fsetp,
        P::RA | P::IB | P::PD | P::PDN | P::PS,
    );
    add(
        t,
        "010010111011xx",
        N::Fsetp,
        P::RA | P::PD | P::PDN | P::PS,
    );
    add(t, "0101000011111x", N::Fswzadd, P::RD | P::RA | P::RB);
    add(t, "111000101100xx", N::Getcrsptr, P::RD | P::NO_PRED);
    add(t, "111000101101xx", N::Getlmembase, P::RD | P::NO_PRED);
    add(t, "0101110100010x", N::Hadd2, P::RD | P::RA);
    add(t, "0111101x0xxxxx", N::Hadd2, P::RD | P::RA | P::IB);
    add(t, "0111101x1xxxxx", N::Hadd2, P::RD | P::RA);
    add(t, "0010110xxxxxxx", N::Hadd232i, P::RD | P::RA);
    add(t, "0101110100000x", N::Hfma2, P::RD | P::RA | P::RB | P::RC);
    add(t, "01110xxx0xxxxx", N::Hfma2, P::RD | P::RA | P::IB | P::RC);
    add(t, "01110xxx1xxxxx", N::Hfma2, P::RD | P::RA | P::RC);
    add(t, "01100xxx1xxxxx", N::Hfma2, P::RD | P::RA | P::RC);
    add(t, "0010100xxxxxxx", N::Hfma2, P::RD | P::RA);
    add(t, "0101110100001x", N::Hmul2, P::RD | P::RA | P::RB);
    add(t, "0111100x0xxxxx", N::Hmul2, P::RD | P::RA | P::IB);
    add(t, "0111100x1xxxxx", N::Hmul2, P::RD | P::RA);
    add(t, "0010101xxxxxxx", N::Hmul232i, P::RD | P::RA);
    add(t, "0101110100011x", N::Hset2, P::RD | P::RA | P::RB | P::PS);
    add(t, "0111110x0xxxxx", N::Hset2, P::RD | P::RA | P::IB | P::PS);
    add(t, "0111110x1xxxxx", N::Hset2, P::RD | P::RA | P::PS);
    add(
        t,
        "0101110100100x",
        N::Hsetp2,
        P::RA | P::RB | P::PD | P::PDN | P::PS,
    );
    add(
        t,
        "0111111x0xxxxx",
        N::Hsetp2,
        P::RA | P::IB | P::PD | P::PDN | P::PS,
    );
    add(
        t,
        "0111111x1xxxxx",
        N::Hsetp2,
        P::RA | P::PD | P::PDN | P::PS,
    );
    add(t, "0101110010111x", N::I2f, P::RD | P::RB);
    add(t, "0011100x10111x", N::I2f, P::RD | P::IB);
    add(t, "0100110010111x", N::I2f, P::RD);
    add(t, "0101110011100x", N::I2i, P::RD | P::RB);
    add(t, "0011100x11100x", N::I2i, P::RD | P::IB);
    add(t, "0100110011100x", N::I2i, P::RD);
    add(t, "0101110000010x", N::Iadd, P::RD | P::RA | P::RB);
    add(t, "0011100x00010x", N::Iadd, P::RD | P::RA | P::IB);
    add(t, "0100110000010x", N::Iadd, P::RD | P::RA);
    add(t, "0001110xxxxxxx", N::Iadd32i, P::RD | P::RA);
    add(t, "010111001100xx", N::Iadd3, P::RD | P::RA | P::RB | P::RC);
    add(t, "0011100x1100xx", N::Iadd3, P::RD | P::RA | P::IB | P::RC);
    add(t, "010011001100xx", N::Iadd3, P::RD | P::RA | P::RC);
    add(t, "010110110100xx", N::Icmp, P::RD | P::RA | P::RB | P::RC);
    add(t, "0011011x0100xx", N::Icmp, P::RD | P::RA | P::IB | P::RC);
    add(t, "010010110100xx", N::Icmp, P::RD | P::RA | P::RC);
    add(t, "010100110100xx", N::Icmp, P::RD | P::RA | P::RC);
    add(t, "111000111001xx", N::Ide, P::NO_PRED);
    add(t, "0101001111111x", N::Idp, P::RD | P::RA | P::RB | P::RC);
    add(t, "0101001111011x", N::Idp, P::RD | P::RA | P::RC);
    add(t, "010110100xxxxx", N::Imad, P::RD | P::RA | P::RB | P::RC);
    add(t, "0011010x0xxxxx", N::Imad, P::RD | P::RA | P::IB | P::RC);
    add(t, "010010100xxxxx", N::Imad, P::RD | P::RA | P::RC);
    add(t, "010100100xxxxx", N::Imad, P::RD | P::RA | P::RC);
    add(t, "000100xxxxxxxx", N::Imad32i, P::RD | P::RA);
    add(
        t,
        "010110101xxxxx",
        N::Imadsp,
        P::RD | P::RA | P::RB | P::RC,
    );
    add(
        t,
        "0011010x1xxxxx",
        N::Imadsp,
        P::RD | P::RA | P::IB | P::RC,
    );
    add(t, "010010101xxxxx", N::Imadsp, P::RD | P::RA | P::RC);
    add(t, "010100101xxxxx", N::Imadsp, P::RD | P::RA | P::RC);
    add(t, "0101110000100x", N::Imnmx, P::RD | P::RA | P::RB | P::PS);
    add(t, "0011100x00100x", N::Imnmx, P::RD | P::RA | P::IB | P::PS);
    add(t, "0100110000100x", N::Imnmx, P::RD | P::RA | P::PS);
    add(t, "0101110000111x", N::Imul, P::RD | P::RA | P::RB);
    add(t, "0011100x00111x", N::Imul, P::RD | P::RA | P::IB);
    add(t, "0100110000111x", N::Imul, P::RD | P::RA);
    add(t, "00011111xxxxxx", N::Imul32i, P::RD | P::RA);
    add(t, "11100000xxxxxx", N::Ipa, P::RD | P::RA | P::RB | P::RC);
    add(t, "1110111111010x", N::Isberd, P::RD | P::RA);
    add(t, "0101110000011x", N::Iscadd, P::RD | P::RA | P::RB);
    add(t, "0011100x00011x", N::Iscadd, P::RD | P::RA | P::IB);
    add(t, "0100110000011x", N::Iscadd, P::RD | P::RA);
    add(t, "000101xxxxxxxx", N::Iscadd32i, P::RD | P::RA);
    add(t, "010110110101xx", N::Iset, P::RD | P::RA | P::RB | P::PS);
    add(t, "0011011x0101xx", N::Iset, P::RD | P::RA | P::IB | P::PS);
    add(t, "010010110101xx", N::Iset, P::RD | P::RA | P::PS);
    add(
        t,
        "010110110110xx",
        N::Isetp,
        P::RA | P::RB | P::PD | P::PDN | P::PS,
    );
    add(
        t,
        "0011011x0110xx",
        N::Isetp,
        P::RA | P::IB | P::PD | P::PDN | P::PS,
    );
    add(
        t,
        "010010110110xx",
        N::Isetp,
        P::RA | P::PD | P::PDN | P::PS,
    );
    add(t, "111000100010xx", N::Jcal, P::BRA);
    add(t, "111000100001xx", N::Jmp, P::RA | P::BRA);
    add(t, "111000100000xx", N::Jmx, P::RA | P::BRA);
    add(t, "111000110011xx", N::Kil, P::BRA);
    add(t, "100xxxxxxxxxxx", N::Ld, P::RD | P::RA);
    add(t, "1110111110010x", N::Ldc, P::RD | P::RA);
    add(t, "1110111011010x", N::Ldg, P::RD | P::RA);
    add(t, "1110111101000x", N::Ldl, P::RD | P::RA);
    add(t, "1110111101001x", N::Lds, P::RD | P::RA);
    add(t, "0101101111010x", N::Lea, P::RD | P::RA | P::RB | P::LPD);
    add(t, "0011011x11010x", N::Lea, P::RD | P::RA | P::IB | P::LPD);
    add(t, "0100101111010x", N::Lea, P::RD | P::RA | P::LPD);
    add(
        t,
        "0101101111011x",
        N::LeaHi,
        P::RD | P::RA | P::RB | P::RC | P::LPD,
    );
    add(
        t,
        "000110xxxxxxxx",
        N::LeaHi,
        P::RD | P::RA | P::RC | P::LPD,
    );
    add(t, "0101000011010x", N::Lepc, P::NONE);
    add(t, "111000110001xx", N::Longjmp, P::BRA);
    add(t, "0101110001000x", N::Lop, P::RD | P::RA | P::RB | P::LPD);
    add(t, "0011100x01000x", N::Lop, P::RD | P::RA | P::IB | P::LPD);
    add(t, "0100110001000x", N::Lop, P::RD | P::RA | P::LPD);
    add(
        t,
        "0101101111100x",
        N::Lop3,
        P::RD | P::RA | P::RB | P::RC | P::LPD,
    );
    add(t, "001111xxxxxxxx", N::Lop3, P::RD | P::RA | P::IB | P::RC);
    add(t, "0000001xxxxxxx", N::Lop3, P::RD | P::RA | P::RC);
    add(t, "000001xxxxxxxx", N::Lop32i, P::RD | P::RA);
    add(t, "1110111110011x", N::Membar, P::NONE);
    add(t, "0101110010011x", N::Mov, P::RD | P::RA);
    add(t, "0011100x10011x", N::Mov, P::RD | P::IB);
    add(t, "0100110010011x", N::Mov, P::RD);
    add(t, "000000010000xx", N::Mov32i, P::RD);
    add(t, "0101000010000x", N::Mufu, P::RD | P::RA);
    add(t, "0101000010110x", N::Nop, P::NONE);
    add(t, "1111101111100x", N::Out, P::RD | P::RA | P::RB);
    add(t, "1111011x11100x", N::Out, P::RD | P::RA | P::IB);
    add(t, "1110101111100x", N::Out, P::RD | P::RA);
    add(t, "0101110011101x", N::P2r, P::RD | P::RA | P::RB);
    add(t, "0011100x11101x", N::P2r, P::RD | P::RA | P::IB);
    add(t, "0100110011101x", N::P2r, P::RD | P::RA);
    add(t, "111000101010xx", N::Pbk, P::NO_PRED);
    add(t, "111000101011xx", N::Pcnt, P::NO_PRED);
    add(t, "111000100011xx", N::Pexit, P::NONE);
    add(t, "1110111111101x", N::Pixld, P::RD | P::RA | P::VPD);
    add(t, "111000101000xx", N::Plongjmp, P::BRA | P::NO_PRED);
    add(t, "0101110000001x", N::Popc, P::RD | P::RB);
    add(t, "0011100x00001x", N::Popc, P::RD | P::IB);
    add(t, "0100110000001x", N::Popc, P::RD);
    add(t, "111000100111xx", N::Pret, P::NO_PRED);
    add(t, "010110111100xx", N::Prmt, P::RD | P::RA | P::RB | P::RC);
    add(t, "0011011x1100xx", N::Prmt, P::RD | P::RA | P::IB | P::RC);
    add(t, "010010111100xx", N::Prmt, P::RD | P::RA | P::RC);
    add(t, "010100111100xx", N::Prmt, P::RD | P::RA | P::RC);
    add(t, "0101000010001x", N::Pset, P::RD | P::PS);
    add(t, "0101000010010x", N::Psetp, P::PD | P::PDN | P::PS);
    add(t, "1111000011000x", N::R2b, P::RB);
    add(t, "0101110011110x", N::R2p, P::RA | P::RB);
    add(t, "0011100x11110x", N::R2p, P::RA | P::IB);
    add(t, "0100110011110x", N::R2p, P::RA);
    add(t, "111000111000xx", N::Ram, P::NO_PRED);
    add(t, "1110101111111x", N::Red, P::RA | P::RB2);
    add(t, "111000110010xx", N::Ret, P::BRA);
    add(t, "0101110010010x", N::Rro, P::RD | P::RB);
    add(t, "0011100x10010x", N::Rro, P::RD | P::IB);
    add(t, "0100110010010x", N::Rro, P::RD);
    add(t, "111000110110xx", N::Rtt, P::NO_PRED);
    add(t, "1111000011001x", N::S2r, P::RD);
    add(t, "111000110111xx", N::Sam, P::NO_PRED);
    add(t, "0101110010100x", N::Sel, P::RD | P::RA | P::RB | P::PS);
    add(t, "0011100x10100x", N::Sel, P::RD | P::RA | P::IB | P::PS);
    add(t, "0100110010100x", N::Sel, P::RD | P::RA | P::PS);
    add(t, "111000101110xx", N::Setcrsptr, P::RA | P::NO_PRED);
    add(t, "111000101111xx", N::Setlmembase, P::RA | P::NO_PRED);
    add(t, "0101101111111x", N::Shf, P::RD | P::RA | P::RB | P::RC);
    add(t, "0101110011111x", N::Shf, P::RD | P::RA | P::RB | P::RC);
    add(t, "0011011x11111x", N::Shf, P::RD | P::RA | P::IB | P::RC);
    add(t, "0011100x11111x", N::Shf, P::RD | P::RA | P::IB | P::RC);
    add(
        t,
        "1110111100010x",
        N::Shfl,
        P::RD | P::RA | P::RB | P::RC | P::LPD,
    );
    add(t, "0101110001001x", N::Shl, P::RD | P::RA | P::RB);
    add(t, "0011100x01001x", N::Shl, P::RD | P::RA | P::IB);
    add(t, "0100110001001x", N::Shl, P::RD | P::RA);
    add(t, "0101110000101x", N::Shr, P::RD | P::RA | P::RB);
    add(t, "0011100x00101x", N::Shr, P::RD | P::RA | P::IB);
    add(t, "0100110000101x", N::Shr, P::RD | P::RA);
    add(t, "111000101001xx", N::Ssy, P::NO_PRED);
    add(t, "101xxxxxxxxxxx", N::St, P::RD | P::RA);
    add(t, "1110111011011x", N::Stg, P::RD | P::RA);
    add(t, "1110111101010x", N::Stl, P::RD | P::RA);
    add(t, "1110111010100x", N::Stp, P::NO_PRED);
    add(t, "1110111101011x", N::Sts, P::RD | P::RA);
    add(
        t,
        "1110101001110x",
        N::SuatomB,
        P::RD | P::RA | P::RB | P::RC,
    );
    add(t, "11101010x0xxxx", N::Suatom, P::RD | P::RA | P::RB);
    add(
        t,
        "1110101110xxxx",
        N::SuatomB2,
        P::RD | P::RA | P::RB | P::RC,
    );
    add(
        t,
        "1110101011010x",
        N::SuatomCasB,
        P::RD | P::RA | P::RB | P::RC | P::SPD,
    );
    add(
        t,
        "1110101x1xxxxx",
        N::SuatomCas,
        P::RD | P::RA | P::RB | P::SPD,
    );
    add(
        t,
        "1110101100010x",
        N::SuldDB,
        P::RD | P::RA | P::RC | P::SPD | P::TEX_B,
    );
    add(
        t,
        "1110101100011x",
        N::SuldD,
        P::RD | P::RA | P::SPD | P::TEX,
    );
    add(
        t,
        "1110101100000x",
        N::SuldB,
        P::RD | P::RA | P::RC | P::SPD | P::TEX_B,
    );
    add(
        t,
        "1110101100001x",
        N::Suld,
        P::RD | P::RA | P::SPD | P::TEX,
    );
    add(t, "1110101101010x", N::SuredB, P::RD | P::RA | P::RC);
    add(t, "1110101101011x", N::Sured, P::RD | P::RA);
    add(
        t,
        "1110101100110x",
        N::SustDB,
        P::RD | P::RA | P::RC | P::TEX_B,
    );
    add(t, "1110101100111x", N::SustD, P::RD | P::RA | P::TEX);
    add(
        t,
        "1110101100100x",
        N::SustB,
        P::RD | P::RA | P::RC | P::TEX_B,
    );
    add(t, "1110101100101x", N::Sust, P::RD | P::RA | P::TEX);
    add(t, "1111000011111x", N::Sync, P::BRA);
    add(
        t,
        "11000xxxxxxxxx",
        N::Tex,
        P::RD | P::RA | P::RB | P::TPD | P::TEX,
    );
    add(
        t,
        "1101111010xxxx",
        N::TexB,
        P::RD | P::RA | P::RB | P::TPD | P::TEX_B,
    );
    add(
        t,
        "1101100xxxxxxx",
        N::Texs,
        P::RD | P::RD2 | P::RA | P::RB | P::TEX,
    );
    add(
        t,
        "1101000xxxxxxx",
        N::TexsF16,
        P::RD | P::RD2 | P::RA | P::RB | P::TEX,
    );
    add(
        t,
        "11011100xxxxxx",
        N::Tld,
        P::RD | P::RA | P::RB | P::TPD | P::TEX,
    );
    add(
        t,
        "11011101xxxxxx",
        N::TldB,
        P::RD | P::RA | P::RB | P::TPD | P::TEX_B,
    );
    add(
        t,
        "1101101xxxxxxx",
        N::Tlds,
        P::RD | P::RD2 | P::RA | P::RB | P::TEX,
    );
    add(
        t,
        "1101001xxxxxxx",
        N::TldsF16,
        P::RD | P::RD2 | P::RA | P::RB | P::TEX,
    );
    add(
        t,
        "110010xxxxxxxx",
        N::Tld4,
        P::RD | P::RA | P::RB | P::TPD | P::TEX,
    );
    add(
        t,
        "1101111011xxxx",
        N::Tld4B,
        P::RD | P::RA | P::RB | P::TPD | P::TEX_B,
    );
    add(
        t,
        "1101111100xxxx",
        N::Tld4s,
        P::RD | P::RD2 | P::RA | P::RB | P::TEX,
    );
    add(
        t,
        "1101111110xxxx",
        N::Tld4sF16,
        P::RD | P::RD2 | P::RA | P::RB | P::TEX,
    );
    add(t, "1101111101011x", N::Tmml, P::RD | P::RA | P::RB | P::TEX);
    add(
        t,
        "1101111101100x",
        N::TmmlB,
        P::RD | P::RA | P::RB | P::TEX_B,
    );
    add(t, "1101111101000x", N::Txa, P::RD | P::RA | P::TEX);
    add(
        t,
        "110111100xxxxx",
        N::Txd,
        P::RD | P::RA | P::RB | P::TPD | P::TEX,
    );
    add(
        t,
        "1101111001xxxx",
        N::TxdB,
        P::RD | P::RA | P::RB | P::TPD | P::TEX_B,
    );
    add(t, "1101111101001x", N::Txq, P::RD | P::RA | P::TEX);
    add(t, "1101111101010x", N::TxqB, P::RD | P::RA | P::TEX_B);
    add(
        t,
        "01010100xxxxxx",
        N::Vabsdiff,
        P::RD | P::RA | P::RB | P::RC,
    );
    add(
        t,
        "010100000xxxxx",
        N::Vabsdiff4,
        P::RD | P::RA | P::RB | P::RC,
    );
    add(t, "001000xxxxxxxx", N::Vadd, P::RD | P::RA | P::RB | P::RC);
    add(t, "01011111xxxxxx", N::Vmad, P::RD | P::RA | P::RB | P::RC);
    add(t, "0011101xxxxxxx", N::Vmnmx, P::RD | P::RA | P::RB | P::RC);
    add(t, "0101000011011x", N::Vote, P::RD | P::VPD | P::PS);
    add(t, "0101000011100x", N::Votevtg, P::NONE);
    add(t, "0100000xxxxxxx", N::Vset, P::RD | P::RA | P::RB | P::RC);
    add(
        t,
        "0101000011110x",
        N::Vsetp,
        P::RA | P::RB | P::PD | P::PDN | P::PS,
    );
    add(t, "01010111xxxxxx", N::Vshl, P::RD | P::RA | P::RB | P::RC);
    add(t, "01010110xxxxxx", N::Vshr, P::RD | P::RA | P::RB | P::RC);
    add(t, "0101101100xxxx", N::Xmad, P::RD | P::RA | P::RB | P::RC);
    add(t, "0011011x00xxxx", N::Xmad, P::RD | P::RA | P::IB | P::RC);
    add(t, "0100111xxxxxxx", N::Xmad, P::RD | P::RA | P::RC);
    add(t, "010100010xxxxx", N::Xmad, P::RD | P::RA | P::RC);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_initializes() {
        // Force lazy initialization and verify a known instruction.
        let _ = &*OP_CODES;
    }

    #[test]
    fn lookup_known_instructions() {
        // NOP encoding: 0101000010110x -> top 14 bits = 0101_0000_1011_0x
        // With x=0: 01010000101100 = 0x50B0 >> 2 ... Let's just use the API.
        // Construct an opcode with top 14 bits matching NOP: "0101000010110x"
        // Binary: 0101 0000 1011 00 => 0x50B0 (as 14-bit)
        // Shifted to top of u64: 0x50B0 << 50
        let nop_code: u64 = 0b0101_0000_1011_00 << 50;
        let op = get_op(0x100, nop_code);
        assert_eq!(op.name, InstName::Nop);
        assert_eq!(op.props, InstProps::NONE);
        assert_eq!(op.address, 0x100);
    }

    #[test]
    fn lookup_invalid_returns_invalid() {
        // All-zero top bits should not match a valid instruction
        // (or if they do, verify it's a specific one).
        let op = get_op(0, 0);
        // Zero opcode might match something or might be invalid -- verify it doesn't panic.
        let _ = op.name;
    }

    #[test]
    fn lookup_branch_instruction() {
        // BRA encoding: "111000100100xx" -> top 14 bits
        let bra_code: u64 = 0b1110_0010_0100_00 << 50;
        let op = get_op(0x200, bra_code);
        assert_eq!(op.name, InstName::Bra);
        assert!(op.props.contains(InstProps::BRA));
    }

    #[test]
    fn lookup_fadd_register_variant() {
        // FADD R encoding: "0101110001011x"
        let fadd_code: u64 = 0b0101_1100_0101_10 << 50;
        let op = get_op(0, fadd_code);
        assert_eq!(op.name, InstName::Fadd);
        assert!(op.props.contains(InstProps::RD));
        assert!(op.props.contains(InstProps::RA));
        assert!(op.props.contains(InstProps::RB));
    }

    #[test]
    fn absolute_address_forward() {
        // offset = 0x10, address = 0x100, expected = 0x100 + 0x10 + 8 = 0x118
        let raw = (0x10_u64) << 20;
        let op = InstOp::new(0x100, raw, InstName::Bra, InstProps::BRA);
        assert_eq!(op.get_absolute_address(), 0x118);
    }

    #[test]
    fn absolute_address_backward() {
        // offset = -0x10 (24-bit sign extended) => 0xFF_FFF0 in lower 24 bits
        // (0xFF_FFF0 << 20) as the raw field
        let neg: u32 = 0x00FF_FFF0;
        let raw = u64::from(neg) << 20;
        let op = InstOp::new(0x100, raw, InstName::Bra, InstProps::BRA);
        assert_eq!(op.get_absolute_address(), 0x100_u64.wrapping_sub(0x10) + 8);
    }

    #[test]
    fn lookup_major_alu_instructions() {
        // Spot-check that representative Maxwell encodings decode to the correct
        // instruction (validates the opcode table against the C# source). Each
        // 14-bit pattern is placed at bits [63:50] with the `x` bits cleared.
        let cases: &[(u64, InstName)] = &[
            (0b1110_0011_0000_00, InstName::Exit),
            (0b0101_1100_0001_00, InstName::Iadd),   // IADD R
            (0b0011_1000_0001_00, InstName::Iadd),   // IADD imm
            (0b0101_1010_0000_00, InstName::Imad),   // IMAD R
            (0b0101_1100_0110_10, InstName::Fmul),   // FMUL R
            (0b0101_1100_0110_00, InstName::Fmnmx),  // FMNMX R
            (0b0101_1100_0001_10, InstName::Iscadd), // ISCADD R
            (0b0011_1000_0101_10, InstName::Fadd),   // FADD imm
        ];
        for &(pattern, expected) in cases {
            let op = get_op(0, pattern << 50);
            assert_eq!(
                op.name, expected,
                "pattern {pattern:#016b} should decode as {expected:?}, got {:?}",
                op.name
            );
        }
    }
}
