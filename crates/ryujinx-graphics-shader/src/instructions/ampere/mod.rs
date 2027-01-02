// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Ampere (`SM86`/`SM87`, Switch 2 / T239) instruction dispatch table,
//! operand decoding helpers, and control-flow emitters.
//!
//! Clean-room Rust implementation of NVIDIA Ampere (`SM86`/`SM87`) SASS
//! instruction decoding and IR lowering from public ISA documentation.

#![allow(
    dead_code,
    missing_docs,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::fn_params_excessive_bools,
    clippy::missing_const_for_fn,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

pub mod alu;
pub mod mem;
pub mod tensor;
pub mod ttu;

use crate::decoders::ampere_op::AmpereOp;
use crate::decoders::decoder_ampere::{AMPERE_INST_SIZE, ampere_target};
use crate::decoders::inst_name::InstName;
use crate::decoders::inst_op::InstOp;
use crate::decoders::inst_props::InstProps;
use crate::ir::{Instruction, Operand, RegisterType, register_consts};
use crate::translation::emitter_context::{
    self, BindlessConstantBase, EmitterContext, IR_FALSE, IR_TRUE, const_val, label, register,
};

/// Well-known 12-bit Ampere opcodes shared between the decoder and emitters.
pub mod ampere_opcodes {
    pub const BRA: u16 = 0x947;
    pub const BRX: u16 = 0x949;
    /// `BRX` reading its jump offset from a uniform register.
    pub const BRXU: u16 = 0x958;
    pub const EXIT: u16 = 0x94d;
    pub const KILL: u16 = 0x95b;
    pub const RET: u16 = 0x950;
    pub const CALL: u16 = 0x944;
    pub const IPA: u16 = 0x326;
    pub const IPA_IDX: u16 = 0x526;
    pub const ALD: u16 = 0x321;
    pub const AST: u16 = 0x322;
    pub const LDC: u16 = 0xb82;
    pub const LDL: u16 = 0x983;
}

/// Entry in the Ampere opcode lookup table.
#[derive(Clone, Copy)]
pub struct AmpereEntry {
    pub name: InstName,
    pub emitter: fn(&mut EmitterContext),
    pub props: InstProps,
    /// Whether this is a uniform-datapath instruction (guard bits 12..15 select `UP0..UP7`).
    pub uniform_guard: bool,
    /// Whether this instruction writes to `Rd` (`bits 16..24` / `16..22`).
    pub writes_rd: bool,
}

const fn entry_exact(
    name: InstName,
    emitter: fn(&mut EmitterContext),
    props: InstProps,
    uniform_guard: bool,
    writes_rd: bool,
) -> AmpereEntry {
    AmpereEntry {
        name,
        emitter,
        props,
        uniform_guard,
        writes_rd,
    }
}

const fn entry_alu(
    name: InstName,
    emitter: fn(&mut EmitterContext),
    uniform_guard: bool,
    writes_rd: bool,
) -> AmpereEntry {
    AmpereEntry {
        name,
        emitter,
        props: InstProps::NONE,
        uniform_guard,
        writes_rd,
    }
}

/// Looks up an exact 12-bit Ampere opcode.
fn lookup_exact(opcode: u16) -> Option<AmpereEntry> {
    const N: InstProps = InstProps::NONE;
    const B: InstProps = InstProps::BRA;
    const T: InstProps = InstProps::TEX;

    let e = match opcode {
        // -- Control flow --
        ampere_opcodes::BRA => entry_exact(InstName::Bra, a_bra, B, false, false),
        ampere_opcodes::BRX | ampere_opcodes::BRXU => {
            entry_exact(InstName::Brx, a_brx, B, false, false)
        }
        ampere_opcodes::EXIT => entry_exact(InstName::Exit, a_exit, B, false, false),
        ampere_opcodes::KILL => entry_exact(InstName::Kil, a_kill, B, false, false),
        ampere_opcodes::RET => entry_exact(InstName::Ret, a_ret, B, false, false),
        ampere_opcodes::CALL => entry_exact(InstName::Cal, a_call, B, false, false),

        // -- Convergence / scheduling / barrier no-ops --
        // Includes `0x95c` (`NANOSLEEP` warp-sleep hint emitted by Switch 2 /
        // Ampere SM86 shaders such as *Fire Emblem: Fortune's Weave*).
        0x348 | 0x918 | 0x91a | 0x945 | 0x941 | 0x942 | 0x946 | 0x948 | 0x355 | 0x356 | 0xf55
        | 0xf56 | 0x357 | 0x957 | 0x95c | 0x9af | 0x9d4 => {
            entry_exact(InstName::Nop, a_nop, N, false, false)
        }

        // -- Exact ALU / move / uniform / warp --
        0x29b | 0x89b => entry_exact(InstName::Bfe, alu::a_bmsk, N, true, true),
        0x882 | 0xc82 => entry_exact(InstName::Mov, alu::a_umov, N, true, true),
        0x883 => entry_exact(InstName::P2r, alu::a_up2ur, N, true, true),
        0x805 => entry_exact(InstName::Cs2r, alu::a_cs2r, N, false, true),
        0x919 => entry_exact(InstName::S2r, alu::a_s2r, N, false, true),
        0x925 => entry_exact(InstName::Pixld, alu::a_pixel_covered, N, false, true),
        0x9c3 => entry_exact(InstName::S2r, alu::a_s2r, N, true, true),
        0x3c2 => entry_exact(InstName::Mov, alu::a_r2ur, N, false, true),
        0xab9 | 0xabb => entry_exact(InstName::Ldc, alu::a_uldc, N, true, true),
        ampere_opcodes::LDC => entry_exact(InstName::Ldc, alu::a_ldc, N, false, true),
        0x582 => entry_exact(InstName::Ldc, alu::a_ldc_bindless, N, false, true),
        0x822 => entry_exact(InstName::Fswzadd, alu::a_fswzadd, N, false, true),
        0x804 | 0x204 => entry_exact(InstName::R2p, alu::a_r2p, N, false, false),
        0x803 | 0x203 => entry_exact(InstName::P2r, alu::a_p2r, N, false, true),
        0x81c => entry_exact(InstName::Psetp, alu::a_plop3, N, false, false),
        0x89c => entry_exact(InstName::Psetp, alu::a_plop3, N, true, false),
        0x21f => entry_exact(InstName::Psetp, alu::a_plop3_sign, N, false, false),
        0x80d => entry_exact(InstName::Isetp, alu::a_guard_cull, N, false, false),
        0x806 | 0x886 => entry_exact(InstName::Vote, alu::a_vote, N, false, true),
        0x389 | 0x589 | 0x989 | 0xf89 => entry_exact(InstName::Shfl, alu::a_shfl, N, false, true),

        // -- Attributes & Geometry --
        ampere_opcodes::IPA | ampere_opcodes::IPA_IDX => {
            entry_exact(InstName::Ipa, mem::a_ipa, N, false, true)
        }
        0x3ad => entry_exact(InstName::Ipa, mem::a_ld_tram, N, false, true),
        ampere_opcodes::ALD => entry_exact(InstName::Ald, mem::a_ald, N, false, true),
        ampere_opcodes::AST => entry_exact(InstName::Ast, mem::a_ast, N, false, false),
        0x920 => entry_exact(InstName::Al2p, mem::a_al2p, N, false, true),
        0x923 => entry_exact(InstName::Isberd, mem::a_isberd, N, false, true),
        0x927 => entry_exact(InstName::Ast, mem::a_stage_out, N, false, false),
        0x34e => entry_exact(InstName::Lepc, mem::a_lepc, N, false, true),

        // -- Global / Local / Shared Memory & Barriers --
        0x981 | 0x381 => entry_exact(InstName::Ldg, mem::a_ldg, N, false, true),
        0x986 | 0x386 => entry_exact(InstName::Stg, mem::a_stg, N, false, false),
        0x98e => entry_exact(InstName::Red, mem::a_red, N, false, false),
        0x9a8 | 0x3a8 => entry_exact(InstName::Atom, mem::a_atomg, N, false, true),
        0x3a9 => entry_exact(InstName::AtomCas, mem::a_atomg_cas, N, false, true),
        ampere_opcodes::LDL | 0x984 => {
            entry_exact(InstName::Ldl, mem::a_ld_local_shared, N, false, true)
        }
        0x387 | 0x987 | 0x388 | 0x988 => {
            entry_exact(InstName::Stl, mem::a_st_local_shared, N, false, false)
        }
        0xfae | 0xdae => entry_exact(InstName::Sts, mem::a_ldgsts, N, false, false),
        0x38c | 0xf8c => entry_exact(InstName::Atoms, mem::a_atoms, N, false, true),
        0x38d => entry_exact(InstName::AtomsCas, mem::a_atoms_cas, N, false, true),
        0x992 => entry_exact(InstName::Membar, mem::a_membar, N, false, false),
        0x9ab => entry_exact(InstName::Membar, mem::a_errbar, N, false, false),
        0xb1d => entry_exact(InstName::Bar, mem::a_bar, N, false, false),

        // -- Textures --
        0xb60 | 0x361 | 0xf60 => entry_exact(InstName::Tex, mem::a_tex, T, false, true),
        0x364 | 0xf63 | 0xb63 => entry_exact(InstName::Tld4, mem::a_tex, T, false, true),
        0x367 | 0xf66 | 0xb66 => entry_exact(InstName::Tld, mem::a_tex, T, false, true),
        0xf6c | 0xb6c | 0x36d => entry_exact(InstName::Txd, mem::a_tex, T, false, true),
        0xf69 | 0x36a | 0xb69 => entry_exact(InstName::Tmml, mem::a_tex, T, false, true),
        0xb6f | 0x370 | 0xf6f => entry_exact(InstName::Txq, mem::a_txq, T, false, true),

        // -- Surfaces --
        0xb97 | 0xf97 | 0xb99 | 0x998 | 0x99a => {
            entry_exact(InstName::Suld, mem::a_surface, N, false, true)
        }
        0xb9b | 0xf9b | 0xb9d | 0x99c | 0x99e => {
            entry_exact(InstName::Sust, mem::a_surface, N, false, false)
        }
        0x593 | 0x394 => entry_exact(InstName::Suatom, mem::a_suatom, N, false, true),
        0x595 | 0x396 => entry_exact(InstName::SuatomCas, mem::a_suatom_cas, N, false, true),
        0x59f | 0x3a0 => entry_exact(InstName::Sured, mem::a_sured, N, false, false),

        // -- Tensor / Matrix / Warp Reductions --
        0x23c => entry_exact(InstName::Hfma2, tensor::a_hmma, N, false, true),
        0x237 => entry_exact(InstName::Imad, tensor::a_imma, N, false, true),
        0x83b => entry_exact(InstName::Lds, tensor::a_ldsm, N, false, true),
        0x23a => entry_exact(InstName::Mov, tensor::a_movm, N, false, true),
        0x3a1 => entry_exact(InstName::Vote, tensor::a_match, N, false, true),
        0x3c4 => entry_exact(InstName::Vote, tensor::a_redux, N, false, false),

        // -- RayQuery TTU --
        0x3d0 => entry_exact(InstName::Nop, ttu::a_ttu_open, N, false, false),
        0x3d1 => entry_exact(InstName::Nop, ttu::a_ttu_st, N, false, false),
        0x3d3 => entry_exact(InstName::Nop, ttu::a_ttu_go, N, false, false),
        0x3d2 => entry_exact(InstName::Nop, ttu::a_ttu_ld, N, false, true),

        _ => return None,
    };
    Some(e)
}

/// Looks up a 9-bit ALU Ampere opcode (`opcode & 0x1ff`).
fn lookup_alu(op9: u16) -> Option<AmpereEntry> {
    let e = match op9 {
        // Float / Double / Half
        0x021 => entry_alu(InstName::Fadd, alu::a_fadd, false, true),
        0x020 => entry_alu(InstName::Fmul, alu::a_fmul, false, true),
        0x023 => entry_alu(InstName::Ffma, alu::a_ffma, false, true),
        0x029 => entry_alu(InstName::Dadd, alu::a_dadd, false, true),
        0x028 => entry_alu(InstName::Dmul, alu::a_dmul, false, true),
        0x02b => entry_alu(InstName::Dfma, alu::a_dfma, false, true),
        0x02a => entry_alu(InstName::Dsetp, alu::a_dsetp, false, false),
        0x009 => entry_alu(InstName::Fmnmx, alu::a_fmnmx, false, true),
        0x00a => entry_alu(InstName::Fset, alu::a_fset, false, true),
        0x00b => entry_alu(InstName::Fsetp, alu::a_fsetp, false, false),
        0x008 => entry_alu(InstName::Sel, alu::a_fsel, false, true),
        0x108 => entry_alu(InstName::Mufu, alu::a_mufu, false, true),
        0x105 => entry_alu(InstName::F2i, alu::a_f2i, false, true),
        0x106 => entry_alu(InstName::I2f, alu::a_i2f, false, true),
        0x111 => entry_alu(InstName::F2i, alu::a_f2i64, false, true),
        0x112 => entry_alu(InstName::I2f, alu::a_i2f64, false, true),
        0x045 => entry_alu(InstName::I2f, alu::a_i2fp, false, true),
        0x107 | 0x113 => entry_alu(InstName::F2f, alu::a_frnd, false, true),
        0x104 | 0x110 => entry_alu(InstName::F2f, alu::a_f2f, false, true),
        0x03e => entry_alu(InstName::F2f, alu::a_f2fp, false, true),
        0x043 => entry_alu(InstName::F2i, alu::a_f2ip, false, true),
        0x030 => entry_alu(InstName::Hadd2, alu::a_hadd2, false, true),
        0x032 => entry_alu(InstName::Hmul2, alu::a_hmul2, false, true),
        0x031 | 0x035 => entry_alu(InstName::Hfma2, alu::a_hfma2, false, true),
        0x034 => entry_alu(InstName::Hsetp2, tensor::a_hsetp2, false, false),
        0x033 => entry_alu(InstName::Hset2, tensor::a_hset2, false, true),
        0x040 => entry_alu(InstName::Hadd2, tensor::a_hmnmx2, false, true),

        // Move / Select / Integer / Uniform ALU
        0x002 => entry_alu(InstName::Mov, alu::a_mov, false, true),
        0x007 => entry_alu(InstName::Sel, alu::a_sel, false, true),
        0x087 => entry_alu(InstName::Sel, alu::a_sel, true, true),
        0x00c => entry_alu(InstName::Isetp, alu::a_isetp, false, false),
        0x08c => entry_alu(InstName::Isetp, alu::a_isetp, true, false),
        0x010 => entry_alu(InstName::Iadd3, alu::a_iadd3, false, true),
        0x090 => entry_alu(InstName::Iadd3, alu::a_iadd3, true, true),
        0x024 => entry_alu(InstName::Imad, alu::a_imad, false, true),
        0x0a4 => entry_alu(InstName::Imad, alu::a_imad, true, true),
        0x025 => entry_alu(InstName::Imad, alu::a_imad_wide, false, true),
        0x0a5 => entry_alu(InstName::Imad, alu::a_imad_wide, true, true),
        0x027 => entry_alu(InstName::Imad, alu::a_imad_hi, false, true),
        0x026 => entry_alu(InstName::Idp, alu::a_idp, false, true),
        0x012 => entry_alu(InstName::Lop3, alu::a_lop3, false, true),
        0x092 => entry_alu(InstName::Lop3, alu::a_lop3, true, true),
        0x019 => entry_alu(InstName::Shf, alu::a_shf, false, true),
        0x099 => entry_alu(InstName::Shf, alu::a_shf, true, true),
        0x011 => entry_alu(InstName::Lea, alu::a_lea, false, true),
        0x091 => entry_alu(InstName::Lea, alu::a_lea, true, true),
        0x017 => entry_alu(InstName::Imnmx, alu::a_imnmx, false, true),
        0x085 => entry_alu(InstName::Imnmx, alu::a_imnmx, true, true),
        0x013 => entry_alu(InstName::I2i, alu::a_iabs, false, true),
        0x038 => entry_alu(InstName::I2i, alu::a_i2i, false, true),
        0x016 => entry_alu(InstName::Prmt, alu::a_prmt, false, true),
        0x096 => entry_alu(InstName::Prmt, alu::a_prmt, true, true),
        0x109 => entry_alu(InstName::Popc, alu::a_popc, false, true),
        0x0bf => entry_alu(InstName::Popc, alu::a_popc, true, true),
        0x100 => entry_alu(InstName::Flo, alu::a_flo, false, true),
        0x0bd => entry_alu(InstName::Flo, alu::a_flo, true, true),
        0x101 => entry_alu(InstName::Flo, alu::a_brev, false, true),
        0x0be => entry_alu(InstName::Flo, alu::a_brev, true, true),
        0x01a => entry_alu(InstName::Bfe, alu::a_sgxt, false, true),
        0x09a => entry_alu(InstName::Bfe, alu::a_sgxt, true, true),
        0x01b => entry_alu(InstName::Bfe, alu::a_bmsk, false, true),
        0x014 => entry_alu(InstName::Vabsdiff, alu::a_vabsdiff, false, true),

        // Geometry OUT
        0x124 => entry_alu(InstName::Out, mem::a_out, false, true),

        _ => return None,
    };
    Some(e)
}

fn lookup(opcode: u16) -> Option<AmpereEntry> {
    lookup_exact(opcode).or_else(|| {
        let form = (opcode >> 9) & 7;
        let entry = lookup_alu(opcode & 0x1ff)?;
        let valid = if entry.uniform_guard {
            matches!(form, 1 | 2 | 4)
        } else {
            form != 0
        };
        valid.then_some(entry)
    })
}

/// Returns `true` if `opcode` decodes to a known Ampere instruction.
#[must_use]
pub(crate) fn is_valid_opcode(opcode: u16) -> bool {
    lookup(opcode).is_some()
}

/// Decodes one 128-bit Ampere instruction into an [`InstOp`].
#[must_use]
pub fn get_op(address: u64, lo: u64, hi: u64) -> InstOp {
    let opcode = (lo & 0xfff) as u16;
    lookup(opcode).map_or_else(
        || InstOp::new_ampere(address, lo, hi, InstName::Invalid, InstProps::NONE),
        |e| InstOp::new_ampere(address, lo, hi, e.name, e.props),
    )
}

/// Returns `true` if `opcode` is a uniform-datapath instruction whose guard
/// predicate field (`bits 12..15`) names a uniform predicate (`UP0..UP7`).
#[must_use]
pub fn has_uniform_guard(opcode: u16) -> bool {
    lookup(opcode).is_some_and(|e| e.uniform_guard)
}

/// Returns `true` if `opcode` writes to its `Rd` field.
#[must_use]
pub fn writes_rd(opcode: u16) -> bool {
    lookup(opcode).is_none_or(|e| e.writes_rd)
}

/// Returns `true` if `x` reads a constant buffer word with its bank at `bits 54..59`.
#[must_use]
pub fn reads_constant_bank(x: AmpereOp) -> bool {
    let op = x.opcode();
    if matches!(op, ampere_opcodes::LDC | 0xab9 | 0xabb) {
        return true;
    }
    lookup_exact(op).is_none()
        && lookup_alu(op & 0x1ff).is_some_and(|e| !e.uniform_guard)
        && matches!(x.form(), 3 | 5)
}

/// Dispatches an Ampere instruction to its emitter.
pub fn dispatch(context: &mut EmitterContext, op: &InstOp) {
    let opcode = (op.raw_op_code & 0xfff) as u16;
    if let Some(e) = lookup(opcode) {
        (e.emitter)(context);
    } else {
        a_unsupported(context);
    }
}

/// Logs an unimplemented Ampere instruction and keeps translation running.
pub fn a_unsupported(context: &EmitterContext) {
    let op = AmpereOp::from_inst(&context.curr_op);
    context.log(&format!(
        "Ampere instruction 0x{:03x} at 0x{:x} ({:016x}{:016x}) is not implemented.",
        op.opcode(),
        context.curr_op.address,
        op.hi,
        op.lo
    ));
}

/// No-op emitter (BSSY, BSYNC, BREAK, WARPSYNC, DEPBAR, NOP, YIELD, BMOV).
pub fn a_nop(_context: &mut EmitterContext) {}

/// Logs an unsupported sub-encoding or modifier on an Ampere instruction.
pub(crate) fn a_fail(context: &EmitterContext, what: &str) {
    let op = AmpereOp::from_inst(&context.curr_op);
    context.log(&format!(
        "Ampere 0x{:03x} at 0x{:x}: {} ({:016x}{:016x})",
        op.opcode(),
        context.curr_op.address,
        what,
        op.hi,
        op.lo
    ));
}

// ===========================================================================
// ALU Operand Helpers
// ===========================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AKind {
    Reg,
    UReg,
    Imm,
    Cbuf,
    BindlessCbuf,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ASrc {
    pub kind: AKind,
    pub value: i32,
    pub bank: i32,
    pub neg: bool,
    pub abs: bool,
}

impl ASrc {
    pub const fn new(kind: AKind, value: i32, bank: i32, neg: bool, abs: bool) -> Self {
        Self {
            kind,
            value,
            bank,
            neg,
            abs,
        }
    }

    pub const fn with_mods(self, neg: bool, abs: bool) -> Self {
        Self { neg, abs, ..self }
    }

    pub const fn is_zero_reg(self) -> bool {
        (matches!(self.kind, AKind::Reg) && self.value == register_consts::REGISTER_ZERO_INDEX)
            || (matches!(self.kind, AKind::UReg)
                && self.value == register_consts::UNIFORM_ZERO_INDEX)
    }
}

pub(crate) fn a_uniform(context: &EmitterContext) -> bool {
    has_uniform_guard(AmpereOp::from_inst(&context.curr_op).opcode())
}

pub(crate) fn a_alu_srcs(
    context: &EmitterContext,
    x: AmpereOp,
    uniform: bool,
    neg: bool,
    abs: bool,
) -> (ASrc, ASrc, ASrc) {
    let rk = if uniform { AKind::UReg } else { AKind::Reg };
    let rbits = if uniform { 6 } else { 8 };

    let reg = |lo: u32, neg_bit: u32, abs_bit: u32| -> ASrc {
        ASrc::new(
            rk,
            x.bits(lo, lo + rbits),
            0,
            neg && x.bit(neg_bit),
            abs && x.bit(abs_bit),
        )
    };

    let a = reg(24, 72, 73);
    let c64 = reg(64, 75, 74);

    let slot1 = |ctx: &EmitterContext, kind: AKind| -> ASrc {
        match kind {
            AKind::Reg => reg(32, 63, 62),
            AKind::Imm => ASrc::new(AKind::Imm, x.imm32() as i32, 0, false, false),
            AKind::Cbuf => a_cbuf_operand(ctx, x, neg && x.bit(63), abs && x.bit(62)),
            AKind::UReg | AKind::BindlessCbuf => ASrc::new(
                AKind::UReg,
                x.bits(32, 38),
                0,
                neg && x.bit(63),
                abs && x.bit(62),
            ),
        }
    };

    let form = x.form();
    if uniform {
        return match form {
            1 => (a, slot1(context, AKind::Reg), c64),
            2 => (a, c64, slot1(context, AKind::Imm)),
            4 => (a, slot1(context, AKind::Imm), c64),
            _ => {
                a_fail(context, &format!("uniform ALU form {form}"));
                (a, c64, c64)
            }
        };
    }

    match form {
        1 => (a, slot1(context, AKind::Reg), c64),
        2 => (a, c64, slot1(context, AKind::Imm)),
        3 => (a, c64, slot1(context, AKind::Cbuf)),
        4 => (a, slot1(context, AKind::Imm), c64),
        5 => (a, slot1(context, AKind::Cbuf), c64),
        6 => (a, slot1(context, AKind::UReg), c64),
        7 => (a, c64, slot1(context, AKind::UReg)),
        _ => {
            a_fail(context, &format!("ALU form {form}"));
            (a, c64, c64)
        }
    }
}

pub(crate) fn a_second(
    context: &EmitterContext,
    x: AmpereOp,
    uniform: bool,
    neg: bool,
    abs: bool,
) -> (ASrc, ASrc) {
    let (a, b, c) = a_alu_srcs(context, x, uniform, neg, abs);
    let second = if matches!(x.form(), 1 | 4 | 5 | 6) {
        b
    } else {
        c
    };
    (a, second)
}

pub(crate) fn a_one(
    context: &EmitterContext,
    x: AmpereOp,
    uniform: bool,
    neg: bool,
    abs: bool,
) -> ASrc {
    a_alu_srcs(context, x, uniform, neg, abs).1
}

pub(crate) fn a_cbuf_operand(context: &EmitterContext, x: AmpereOp, neg: bool, abs: bool) -> ASrc {
    if x.bit(91) {
        return ASrc::new(
            AKind::BindlessCbuf,
            x.bits(38, 54),
            x.bits(32, 38),
            neg,
            abs,
        );
    }
    let (bank, offset) = a_map_c0(context, x.bits(54, 59), x.bits(38, 54));
    ASrc::new(AKind::Cbuf, offset, bank, neg, abs)
}

pub(crate) const fn a_push_block(bank: i32) -> i32 {
    bank - 24
}

pub(crate) fn a_map_c0(context: &EmitterContext, bank: i32, offset: i32) -> (i32, i32) {
    if bank > 24 {
        if !(0..0x100).contains(&offset) {
            a_fail(
                context,
                &format!("stage buffer bank c[{bank}] read at 0x{offset:x}, past its push block"),
            );
            return (24, 0);
        }
        return (24, a_push_block(bank) * 0x100 + offset);
    }

    if bank != 0 {
        return (bank, offset);
    }

    let layout_owned: Option<Vec<i32>> = context
        .gpu_accessor()
        .query_ampere_compute_c0_layout()
        .map(<[i32]>::to_vec);
    let Some(layout) = layout_owned else {
        return (bank, offset);
    };
    if layout.len() < 5 {
        return (bank, offset);
    }

    let ubos = layout[0];
    let ssbos = layout[1];
    let textures = layout[2];
    let size = layout[3];

    let mut ub = 0x10i32;
    for block in 0..8usize {
        let field = if block == 0 { 4 } else { 6 + block };
        let bytes = if field < layout.len() {
            (layout[field] + 0xf) & !0xf
        } else {
            0
        };
        if offset >= ub && offset < ub + bytes {
            return (24, (block as i32) * 0x100 + (offset - ub));
        }
        ub += bytes;
    }

    let sb = ub + 0x10 * ubos;
    let hb = sb + 0x10 * ssbos;
    let sep_textures = hb + 8 * textures;
    let sep_samplers = sep_textures + 8 * layout.get(5).copied().unwrap_or(0);
    let ib = sep_samplers + 8 * layout.get(6).copied().unwrap_or(0);

    if offset >= ub && offset < sb {
        if offset - ub < 0x100 {
            return (0, 0x210 + (offset - ub));
        }
        a_fail(
            context,
            &format!("compute uniform slot {} past 16", (offset - ub) >> 4),
        );
        return (0, 0x210);
    }
    if offset >= sb && offset < hb {
        return (0, 0x310 + (offset - sb));
    }
    if offset >= hb && offset < sep_textures {
        return (2, 0x20 + (offset - hb));
    }
    if offset >= sep_textures && offset < sep_samplers {
        return (2, 0x168 + (offset - sep_textures));
    }
    if offset >= sep_samplers && offset < ib {
        return (2, 0x568 + (offset - sep_samplers));
    }

    let as_base = if layout.len() > 14 {
        ib + 8 * layout[14]
    } else {
        size
    };
    if offset >= ib && offset < as_base {
        return (2, 0x120 + (offset - ib));
    }
    if offset >= as_base && offset < size {
        let as_off = offset - as_base;
        if as_off < 32 * 8 {
            return (0, 0x900 + as_off);
        }
    }

    (bank, offset)
}

pub(crate) fn a_get(context: &mut EmitterContext, s: ASrc) -> Operand {
    match s.kind {
        AKind::Reg => register(s.value, RegisterType::Gpr),
        AKind::UReg => register(s.value, RegisterType::Uniform),
        AKind::Imm => const_val(s.value),
        AKind::BindlessCbuf => a_bindless_constant(context, s.bank, const_val(0), s.value),
        AKind::Cbuf => {
            if (s.value & 3) != 0 {
                a_fail(context, "unaligned constant buffer operand");
                return const_val(0);
            }
            emitter_context::cbuf(s.bank, s.value >> 2)
        }
    }
}

pub(crate) fn a_get_high(context: &mut EmitterContext, s: ASrc) -> Operand {
    match s.kind {
        AKind::Reg => {
            if s.value >= register_consts::REGISTER_ZERO_INDEX {
                const_val(0)
            } else {
                register(s.value + 1, RegisterType::Gpr)
            }
        }
        AKind::UReg => {
            if s.value >= register_consts::UNIFORM_ZERO_INDEX {
                const_val(0)
            } else {
                register(s.value + 1, RegisterType::Uniform)
            }
        }
        AKind::Imm => const_val(if s.value < 0 { -1 } else { 0 }),
        AKind::BindlessCbuf => a_bindless_constant(context, s.bank, const_val(0), s.value + 4),
        AKind::Cbuf => emitter_context::cbuf(s.bank, (s.value >> 2) + 1),
    }
}

/// Bindless constant buffer read `cx[URb][index + offset]`.
pub(crate) fn a_bindless_constant(
    context: &mut EmitterContext,
    ur: i32,
    index: Operand,
    offset: i32,
) -> Operand {
    let base = a_bindless_constant_base(context, ur);
    a_load_bindless_constant(context, base, index, offset)
}

/// Returns the range of the constant buffer with the handle in `URb`, or `None` for `URZ`.
///
/// A handle has the address in its low 45 bits and the size in the other ones, both in
/// units of 16 bytes.
pub(crate) fn a_bindless_constant_base(
    context: &mut EmitterContext,
    ur: i32,
) -> Option<BindlessConstantBase> {
    if ur >= register_consts::UNIFORM_ZERO_INDEX {
        return None;
    }
    if let Some(base) = context.bindless_constant_base(ur) {
        return Some(base);
    }

    let lo = register(ur, RegisterType::Uniform);
    let hi = register(ur + 1, RegisterType::Uniform);

    let base_lo = context.shift_left(lo, const_val(4));
    let hi_sh = context.shift_left(hi, const_val(4));
    let lo_hi = context.shift_right_u32(lo, const_val(28));
    let base_hi_raw = context.bitwise_or(hi_sh, lo_hi);
    let base_hi = context.bitwise_and(base_hi_raw, const_val(0x1_ffff));
    let size_units = context.shift_right_u32(hi, const_val(13));
    let size = context.shift_left(size_units, const_val(4));

    let base = BindlessConstantBase {
        lo: base_lo,
        hi: base_hi,
        size,
    };
    context.set_bindless_constant_base(ur, base);
    Some(base)
}

/// Loads the word at `index + offset` of a bindless constant buffer. Like on the hardware,
/// this is zero past the end of the buffer.
pub(crate) fn a_load_bindless_constant(
    context: &mut EmitterContext,
    base: Option<BindlessConstantBase>,
    index: Operand,
    offset: i32,
) -> Operand {
    let Some(base) = base else {
        return const_val(0);
    };

    let add = context.i_add(index, const_val(offset));
    let sum = context.i_add(base.lo, add);
    let lt = context.i_compare_less_unsigned(sum, base.lo);
    let carry = context.conditional_select(lt, const_val(1), const_val(0));
    let addr_hi = context.i_add(base.hi, carry);
    let value = context.load_global_const(sum, addr_hi);

    let in_bounds = context.i_compare_less_unsigned(add, base.size);
    context.conditional_select(in_bounds, value, const_val(0))
}

pub(crate) fn a_float(context: &mut EmitterContext, s: ASrc, fp_type: Instruction) -> Operand {
    let v = a_get(context, s);
    context.fp_abs_neg(v, s.abs, s.neg, fp_type)
}

pub(crate) fn a_double(context: &mut EmitterContext, s: ASrc) -> Operand {
    let raw = if matches!(s.kind, AKind::Imm) {
        context.pack_double_2x32(const_val(0), const_val(s.value))
    } else {
        let lo = a_get(context, s);
        let hi = a_get_high(context, s);
        context.pack_double_2x32(lo, hi)
    };
    context.fp_abs_neg(raw, s.abs, s.neg, Instruction::FP64)
}

pub(crate) fn a_int(context: &mut EmitterContext, s: ASrc) -> Operand {
    if s.abs {
        a_fail(context, "integer absolute value modifier");
    }
    let v = a_get(context, s);
    if s.neg { context.i_negate(v) } else { v }
}

pub(crate) fn a_gpr(r: i32) -> Operand {
    if r >= register_consts::REGISTER_ZERO_INDEX {
        const_val(0)
    } else {
        register(r, RegisterType::Gpr)
    }
}

pub(crate) fn a_dest_reg(rd: i32, uniform: bool) -> Operand {
    if uniform {
        register(rd, RegisterType::Uniform)
    } else {
        register(rd, RegisterType::Gpr)
    }
}

pub(crate) const fn a_rd(x: AmpereOp, uniform: bool) -> i32 {
    if uniform { x.bits(16, 22) } else { x.rd() }
}

pub(crate) fn a_set(context: &mut EmitterContext, x: AmpereOp, value: Operand, uniform: bool) {
    context.copy_to(a_dest_reg(a_rd(x, uniform), uniform), value);
}

pub(crate) fn a_pred_reg(index: i32, uniform: bool) -> Operand {
    register(
        index,
        if uniform {
            RegisterType::UniformPredicate
        } else {
            RegisterType::Predicate
        },
    )
}

pub(crate) fn a_pred(
    context: &mut EmitterContext,
    x: AmpereOp,
    lo: u32,
    not_bit: u32,
    uniform: bool,
) -> Operand {
    let p = a_pred_reg(x.bits(lo, lo + 3), uniform);
    if x.bit(not_bit) {
        context.bitwise_not(p)
    } else {
        p
    }
}

pub(crate) fn a_set_pred(context: &mut EmitterContext, index: i32, value: Operand, uniform: bool) {
    if index != register_consts::PREDICATE_TRUE_INDEX {
        context.copy_to(a_pred_reg(index, uniform), value);
    }
}

pub(crate) fn a_set_pred_pair(
    context: &mut EmitterContext,
    x: AmpereOp,
    r0: Operand,
    r1: Operand,
    uniform: bool,
) {
    a_set_pred(context, x.bits(81, 84), r0, uniform);
    a_set_pred(context, x.bits(84, 87), r1, uniform);
}

// ===========================================================================
// Control-Flow Emitters
// ===========================================================================

fn a_guard_and_condition(
    context: &mut EmitterContext,
    op: AmpereOp,
    uniform_condition: bool,
) -> Option<Operand> {
    let mut result = if op.pred() != register_consts::PREDICATE_TRUE_INDEX || op.pred_inv() {
        let g = a_pred_reg(op.pred(), has_uniform_guard(op.opcode()));
        Some(if op.pred_inv() {
            context.bitwise_not(g)
        } else {
            g
        })
    } else {
        None
    };

    if op.bits(87, 90) != register_consts::PREDICATE_TRUE_INDEX || op.bit(90) {
        let c = a_pred(context, op, 87, 90, uniform_condition);
        result = Some(result.map_or(c, |prev| context.bitwise_and(prev, c)));
    }

    result
}

/// `BRA [.U] target`: handles both its guard predicate (bits 12..15) and its
/// condition predicate (bits 87..90; uniform when bit 91 is set).
pub fn a_bra(context: &mut EmitterContext) {
    let curr_op = context.curr_op;
    let op = AmpereOp::from_inst(&curr_op);
    let target = ampere_target(&curr_op);

    if target == curr_op.address.wrapping_add(AMPERE_INST_SIZE) {
        return;
    }

    let lbl = context.get_label(target);
    let cond = a_guard_and_condition(context, op, op.bit(91));

    if let Some(c) = cond {
        context.branch_if_true(lbl, c);
    } else {
        context.branch(lbl);
    }
}

/// `BRX` / `BRXU`: indirect jump through `c[1]` jump table.
///
/// # Panics
///
/// Panics if called when `context.curr_block` is `None`.
pub fn a_brx(context: &mut EmitterContext) {
    let curr_op = context.curr_op;
    let op = AmpereOp::from_inst(&curr_op);

    let (has_next, succs, curr_addr) = {
        let block = context.curr_block.as_ref().expect("no current block");
        (block.has_next(), block.successors.clone(), block.address)
    };
    let start_index = usize::from(has_next);

    if succs.len() <= start_index {
        a_fail(context, "BRX with no target found in the c1 jump table");
        return;
    }

    let next = (curr_op.address as i64)
        .wrapping_add(AMPERE_INST_SIZE as i64)
        .wrapping_add(op.branch_offset());
    let ra_reg = register(
        op.ra(),
        if op.opcode() == ampere_opcodes::BRXU {
            RegisterType::Uniform
        } else {
            RegisterType::Gpr
        },
    );
    let address = context.i_add(ra_reg, const_val(next as i32));

    let fall_through = if start_index != 0 {
        Some(succs[0])
    } else {
        None
    };

    let mut targets: Vec<(usize, u64)> = succs[start_index..]
        .iter()
        .map(|&idx| (idx, context.get_block_address(idx)))
        .collect();
    targets.sort_by_key(|t| t.1);
    targets.dedup_by_key(|t| t.1);

    let mut chain = true;
    for &(idx, addr) in targets.iter().take(targets.len().saturating_sub(1)) {
        let pred_count = context.get_block_predecessor_count(idx);
        if pred_count != 1 || addr <= curr_addr || fall_through == Some(idx) {
            chain = false;
            break;
        }
    }

    if chain && targets.len() >= 2 {
        for i in 0..targets.len() - 1 {
            context.set_brx_target(targets[i].1, address, targets[i].1 as i32, targets[i + 1].1);
        }
        let first_lbl = context.get_label(targets[0].1);
        context.branch(first_lbl);
        return;
    }

    for (i, &(_, addr)) in targets.iter().enumerate().rev() {
        let lbl = context.get_label(addr);
        if i == 0 {
            context.branch(lbl);
        } else {
            let cmp = context.i_compare_equal(address, const_val(addr as i32));
            context.branch_if_true(lbl, cmp);
        }
    }
}

/// `EXIT`: return from shader main function.
pub fn a_exit(context: &mut EmitterContext) {
    let op = AmpereOp::from_inst(&context.curr_op);

    if context.is_non_main {
        a_fail(context, "EXIT inside a called function");
        context.return_void();
        return;
    }

    let lbl_skip = if op.bits(87, 90) != register_consts::PREDICATE_TRUE_INDEX || op.bit(90) {
        let skip = label();
        let cond = a_pred(context, op, 87, 90, false);
        context.branch_if_false(skip, cond);
        Some(skip)
    } else {
        None
    };

    if let Some(epilogue_lbl) = context.ampere_mesh_epilogue {
        context.branch(epilogue_lbl);
    } else if context.prepare_for_return() {
        context.return_void();
    }

    if let Some(skip) = lbl_skip {
        context.mark_label(skip);
    }
}

/// `KILL`: discard fragment.
pub fn a_kill(context: &mut EmitterContext) {
    let op = AmpereOp::from_inst(&context.curr_op);

    if op.bits(87, 90) != register_consts::PREDICATE_TRUE_INDEX || op.bit(90) {
        let skip = label();
        let cond = a_pred(context, op, 87, 90, false);
        context.branch_if_false(skip, cond);
        context.discard_conditional();
        context.mark_label(skip);
    } else if op.pred() != register_consts::PREDICATE_TRUE_INDEX {
        context.discard_conditional();
    } else {
        context.discard();
    }
}

/// `CALL`: subroutine call or tail-jump branch when the target never returns.
pub fn a_call(context: &mut EmitterContext) {
    let target = ampere_target(&context.curr_op);
    if let Some((_, id)) = context.call_target(target) {
        context.call(id, false, &[]);
    } else {
        let lbl = context.get_label(target);
        context.branch(lbl);
    }
}

/// `RET`: return from called function.
pub fn a_ret(context: &mut EmitterContext) {
    if !context.is_non_main {
        a_fail(context, "RET in the main function");
        if context.prepare_for_return() {
            context.return_void();
        }
        return;
    }
    context.return_void();
}

/// Convenience helper for boolean `const_val(IR_FALSE)` / `const_val(IR_TRUE)`.
#[inline]
pub(crate) const fn const_bool(v: bool) -> Operand {
    const_val(if v { IR_TRUE } else { IR_FALSE })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::interpreter::{self, Values};
    use crate::ir::{IrNode, StorageKind};
    use crate::translation::emitter_context::local;

    /// Uniform register with the low half of the constant buffer handle of the tests.
    const HANDLE: i32 = 4;

    /// `LDC rd, cx[UR4][rb + offset]` of 32 bits, or 64 bits if `wide`.
    fn ldc_bindless(rd: u128, rb: u128, offset: u128, wide: bool) -> u128 {
        let size = if wide { 5 } else { 4 };
        0x582
            | (rd << 16)
            | ((HANDLE as u128) << 24)
            | (offset << 38)
            | (rb << 64)
            | (size << 73)
            | (1 << 91)
    }

    /// `ULDC.64 rd, cx[UR4][offset]`.
    fn uldc64_bindless(rd: u128, offset: u128) -> u128 {
        0xab9 | (rd << 16) | ((HANDLE as u128) << 24) | (offset << 38) | (5 << 73) | (1 << 91)
    }

    fn emit(context: &mut EmitterContext, inst: u128) {
        context.curr_op = get_op(0, inst as u64, (inst >> 64) as u64);
        (lookup(inst as u16 & 0xfff).expect("opcode").emitter)(context);
    }

    fn uniform(index: i32) -> Operand {
        register(index, RegisterType::Uniform)
    }

    /// The number of operations with `inst`.
    fn count(nodes: &[IrNode], inst: Instruction) -> usize {
        nodes
            .iter()
            .filter(|node| node.as_operation().is_some_and(|op| op.inst == inst))
            .count()
    }

    /// Runs `nodes` with a constant buffer of `size` bytes at `ADDRESS`. Every word in memory
    /// has its distance to the start of the buffer, plus one.
    fn run_bindless(nodes: &[IrNode], size: u64, index: u32) -> Values {
        const ADDRESS: u64 = 0x12_ffff_fff0;
        let handle = (ADDRESS >> 4) | ((size >> 4) << 45);
        let mut values = Values::from([
            (uniform(HANDLE), handle as u32),
            (uniform(HANDLE + 1), (handle >> 32) as u32),
            (register(0, RegisterType::Gpr), index),
        ]);
        interpreter::run_with_memory(nodes, &mut values, &mut |op, src| {
            assert_eq!(
                (op.inst, op.storage_kind),
                (Instruction::LOAD, StorageKind::GlobalMemory)
            );
            let address = u64::from(src[0]) | (u64::from(src[1]) << 32);
            (address.wrapping_sub(ADDRESS) as u32).wrapping_add(1)
        });
        values
    }

    #[test]
    fn bindless_constant_loads_of_a_block_share_their_base() {
        // Every base has a single shift by 28.
        let bases = |context: &EmitterContext| {
            context
                .operations_slice(0..context.operations_count())
                .iter()
                .filter_map(IrNode::as_operation)
                .filter(|op| {
                    op.inst == Instruction::SHIFT_RIGHT_U32 && *op.source(1) == const_val(28)
                })
                .count()
        };

        let mut context = EmitterContext::new();
        emit(&mut context, ldc_bindless(1, 0, 0, false));
        let first = context.operations_count();
        for rd in 2..10 {
            let before = context.operations_count();
            emit(&mut context, ldc_bindless(rd, 0, 16 * rd, false));
            assert_eq!(context.operations_count() - before, first - 7);
        }
        assert_eq!(bases(&context), 1);

        // Writes of other registers keep the base, those of both halves do not.
        for (index, expected) in [
            (HANDLE - 1, 1),
            (HANDLE + 2, 1),
            (HANDLE, 2),
            (HANDLE + 1, 3),
        ] {
            context.copy_to(uniform(index), const_val(0));
            emit(&mut context, ldc_bindless(1, 0, 0, false));
            emit(&mut context, ldc_bindless(2, 0, 4, false));
            assert_eq!(bases(&context), expected, "{index}");
        }

        // The base of another block might not have been computed on the way to this one.
        context.mark_label(label());
        emit(&mut context, ldc_bindless(1, 0, 0, false));
        emit(&mut context, ldc_bindless(2, 0, 4, false));
        assert_eq!(bases(&context), 4);

        // Writes whose commit is delayed are renamed after the instruction was emitted.
        let start = context.operations_count();
        context.copy_to(uniform(HANDLE), const_val(0));
        emit(&mut context, ldc_bindless(1, 0, 0, false));
        assert_eq!(bases(&context), 5);
        let end = context.operations_count();
        if let Some(op) = context.operations_slice_mut(start..end)[0].as_operation_mut() {
            op.dests[0] = local();
        }
        emit(&mut context, ldc_bindless(1, 0, 0, false));
        assert_eq!(bases(&context), 6);
    }

    #[test]
    fn bindless_constant_loads_past_the_end_are_zero() {
        let mut context = EmitterContext::new();
        emit(&mut context, ldc_bindless(2, 0, 8, true));
        let nodes = context.get_operations();
        assert_eq!(count(&nodes, Instruction::LOAD), 2);

        let word = |offset: u32, size: u32| if offset < size { offset + 1 } else { 0 };
        for size in [0, 16, 64, 0x1_0000] {
            for index in [
                0,
                4,
                40,
                48,
                52,
                56,
                0xfff0,
                0xfff4,
                0x10_0000,
                -8_i32 as u32,
                !15,
            ] {
                let values = run_bindless(&nodes, size, index);
                let offset = index.wrapping_add(8);
                let loaded = [2, 3].map(|index| values[&register(index, RegisterType::Gpr)]);
                let expected = [offset, offset.wrapping_add(4)]
                    .map(|word_offset| word(word_offset, size as u32));
                assert_eq!(loaded, expected, "{index:#x} of {size:#x}");
            }
        }
    }

    #[test]
    fn bindless_constant_loads_can_replace_their_handle() {
        let mut context = EmitterContext::new();
        emit(&mut context, uldc64_bindless(HANDLE as u128, 32));
        let values = run_bindless(&context.get_operations(), 64, 0);
        let loaded = [HANDLE, HANDLE + 1].map(|index| values[&uniform(index)]);
        assert_eq!(loaded, [33, 37]);
    }

    #[test]
    fn ampere_nanosleep_0x95c_decodes_as_nop() {
        // Real Ampere SM86 `NANOSLEEP` word from *Fire Emblem: Fortune's Weave*.
        let entry = lookup_exact(0x95c).expect("0x95c must decode cleanly");
        assert_eq!(entry.name, InstName::Nop);
        assert!(!entry.writes_rd);
    }

    #[test]
    fn ampere_alu_lookup_validates_form_and_rejects_0x68c() {
        // `0x68c` has form 3 (`(0x68c >> 9) & 7 == 3`) and op9 `0x08c` (`UISETP`),
        // which is invalid for uniform ALU (only forms 1, 2, 4 exist) and must
        // not falsely alias onto `a_isetp`.
        assert!(lookup(0x68c).is_none());
        assert!(!is_valid_opcode(0x68c));
        assert_eq!(get_op(0, 0x68c, 0).name, InstName::Invalid);

        // Form 0 is never valid for either uniform or regular ALU ops.
        assert!(lookup(0x08c).is_none());
        assert!(lookup(0x00c).is_none());
        assert!(lookup(0x010).is_none());

        // Uniform ALU (`0x08c` `UISETP`) allows only forms 1, 2, 4.
        for valid_form in [1u16, 2, 4] {
            let opcode = (valid_form << 9) | 0x08c;
            let entry = lookup(opcode).expect("valid uniform ALU form");
            assert_eq!(entry.name, InstName::Isetp);
            assert!(entry.uniform_guard);
        }
        for invalid_form in [0u16, 3, 5, 6, 7] {
            let opcode = (invalid_form << 9) | 0x08c;
            assert!(
                lookup(opcode).is_none(),
                "uniform ALU form {invalid_form} (0x{opcode:03x}) must be rejected"
            );
        }

        // Non-uniform ALU (`0x00c` `ISETP`) allows forms 1..=7.
        for valid_form in 1u16..=7 {
            let opcode = (valid_form << 9) | 0x00c;
            let entry = lookup(opcode).expect("valid non-uniform ALU form");
            assert_eq!(entry.name, InstName::Isetp);
            assert!(!entry.uniform_guard);
        }
    }
}
