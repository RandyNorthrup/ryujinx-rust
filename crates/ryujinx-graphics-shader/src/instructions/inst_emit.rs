// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Central instruction dispatch table.
//!
//! Maps each decoded [`InstOp`] to its emitter function based on [`InstName`]
//! and [`InstProps`] flags. For instructions where the same `(InstName, InstProps)`
//! pair is shared by distinct emitter variants (e.g. constant-buffer vs
//! register-constant), the raw opcode bits are inspected to disambiguate.

use crate::decoders::inst_name::InstName;
use crate::decoders::inst_op::InstOp;
use crate::decoders::inst_props::InstProps;
use crate::translation::emitter_context::EmitterContext;

use super::inst_emit_attribute;
use super::inst_emit_barrier;
use super::inst_emit_bitfield;
use super::inst_emit_condition_code;
use super::inst_emit_conversion;
use super::inst_emit_float_arithmetic;
use super::inst_emit_float_comparison;
use super::inst_emit_float_min_max;
use super::inst_emit_flow_control;
use super::inst_emit_integer_arithmetic;
use super::inst_emit_integer_comparison;
use super::inst_emit_integer_logical;
use super::inst_emit_integer_min_max;
use super::inst_emit_memory;
use super::inst_emit_move;
use super::inst_emit_multifunction;
use super::inst_emit_nop;
use super::inst_emit_predicate;
use super::inst_emit_shift;
use super::inst_emit_surface;
use super::inst_emit_texture;
use super::inst_emit_video_arithmetic;
use super::inst_emit_video_min_max;
use super::inst_emit_warp;

/// Dispatches a decoded instruction to the appropriate emitter.
///
/// # Variant resolution
///
/// Many instructions have register (R), immediate (I), and constant-buffer (C)
/// variants distinguished by [`InstProps::RB`] and [`InstProps::IB`]. A small
/// number of instructions also have an Rc (register-constant) variant that
/// shares the same props as the C variant; these are disambiguated by
/// inspecting bit 60 of the raw opcode.
#[allow(clippy::too_many_lines, clippy::cognitive_complexity)]
pub fn dispatch(context: &mut EmitterContext, op: &InstOp) {
    match op.name {
        // -- Attribute --------------------------------------------------------
        InstName::Al2p => inst_emit_attribute::al2p(context),
        InstName::Ald => inst_emit_attribute::ald(context),
        InstName::Ast => inst_emit_attribute::ast(context),
        InstName::Ipa => inst_emit_attribute::ipa(context),
        InstName::Isberd => inst_emit_attribute::isberd(context),
        InstName::Out => dispatch_ric(
            context,
            op,
            inst_emit_attribute::out_r,
            inst_emit_attribute::out_i,
            inst_emit_attribute::out_c,
        ),

        // -- Barrier ----------------------------------------------------------
        InstName::Bar => inst_emit_barrier::bar(context),
        InstName::Depbar => inst_emit_barrier::depbar(context),
        InstName::Membar => inst_emit_barrier::membar(context),

        // -- Bitfield ---------------------------------------------------------
        InstName::Bfe => dispatch_ric(
            context,
            op,
            inst_emit_bitfield::bfe_r,
            inst_emit_bitfield::bfe_i,
            inst_emit_bitfield::bfe_c,
        ),
        InstName::Bfi => dispatch_ric_rc(
            context,
            op,
            inst_emit_bitfield::bfi_r,
            inst_emit_bitfield::bfi_i,
            inst_emit_bitfield::bfi_c,
            inst_emit_bitfield::bfi_rc,
        ),
        InstName::Flo => dispatch_ric(
            context,
            op,
            inst_emit_bitfield::flo_r,
            inst_emit_bitfield::flo_i,
            inst_emit_bitfield::flo_c,
        ),
        InstName::Popc => dispatch_ric(
            context,
            op,
            inst_emit_bitfield::popc_r,
            inst_emit_bitfield::popc_i,
            inst_emit_bitfield::popc_c,
        ),

        // -- Condition code ---------------------------------------------------
        InstName::Cset => inst_emit_condition_code::cset(context),
        InstName::Csetp => inst_emit_condition_code::csetp(context),

        // -- Conversion -------------------------------------------------------
        InstName::F2f => dispatch_ric(
            context,
            op,
            inst_emit_conversion::f2f_r,
            inst_emit_conversion::f2f_i,
            inst_emit_conversion::f2f_c,
        ),
        InstName::F2i => dispatch_ric(
            context,
            op,
            inst_emit_conversion::f2i_r,
            inst_emit_conversion::f2i_i,
            inst_emit_conversion::f2i_c,
        ),
        InstName::I2f => dispatch_ric(
            context,
            op,
            inst_emit_conversion::i2f_r,
            inst_emit_conversion::i2f_i,
            inst_emit_conversion::i2f_c,
        ),
        InstName::I2i => dispatch_ric(
            context,
            op,
            inst_emit_conversion::i2i_r,
            inst_emit_conversion::i2i_i,
            inst_emit_conversion::i2i_c,
        ),

        // -- Float arithmetic -------------------------------------------------
        InstName::Dadd => dispatch_ric(
            context,
            op,
            inst_emit_float_arithmetic::dadd_r,
            inst_emit_float_arithmetic::dadd_i,
            inst_emit_float_arithmetic::dadd_c,
        ),
        InstName::Dfma => dispatch_ric_rc(
            context,
            op,
            inst_emit_float_arithmetic::dfma_r,
            inst_emit_float_arithmetic::dfma_i,
            inst_emit_float_arithmetic::dfma_c,
            inst_emit_float_arithmetic::dfma_rc,
        ),
        InstName::Dmul => dispatch_ric(
            context,
            op,
            inst_emit_float_arithmetic::dmul_r,
            inst_emit_float_arithmetic::dmul_i,
            inst_emit_float_arithmetic::dmul_c,
        ),
        InstName::Fadd => dispatch_ric(
            context,
            op,
            inst_emit_float_arithmetic::fadd_r,
            inst_emit_float_arithmetic::fadd_i,
            inst_emit_float_arithmetic::fadd_c,
        ),
        InstName::Fadd32i => inst_emit_float_arithmetic::fadd_32i(context),
        InstName::Ffma => dispatch_ric_rc(
            context,
            op,
            inst_emit_float_arithmetic::ffma_r,
            inst_emit_float_arithmetic::ffma_i,
            inst_emit_float_arithmetic::ffma_c,
            inst_emit_float_arithmetic::ffma_rc,
        ),
        InstName::Ffma32i => inst_emit_float_arithmetic::ffma_32i(context),
        InstName::Fmul => dispatch_ric(
            context,
            op,
            inst_emit_float_arithmetic::fmul_r,
            inst_emit_float_arithmetic::fmul_i,
            inst_emit_float_arithmetic::fmul_c,
        ),
        InstName::Fmul32i => inst_emit_float_arithmetic::fmul_32i(context),
        InstName::Hadd2 => {
            if op.props.contains(InstProps::IB) {
                inst_emit_float_arithmetic::hadd2_i(context);
            } else if (op.raw_op_code >> 61) & 1 == 1 {
                // bit 61 distinguishes R (0) from C (1)
                inst_emit_float_arithmetic::hadd2_c(context);
            } else {
                inst_emit_float_arithmetic::hadd2_r(context);
            }
        }
        InstName::Hadd232i => inst_emit_float_arithmetic::hadd2_32i(context),
        InstName::Hfma2 => {
            if op.props.contains(InstProps::RB) {
                inst_emit_float_arithmetic::hfma2_r(context);
            } else if op.props.contains(InstProps::IB) {
                inst_emit_float_arithmetic::hfma2_i(context);
            } else if op.props.contains(InstProps::RC) {
                // C/Rc reversed for Hfma2: bit 60 = 1 is C, 0 is Rc
                if (op.raw_op_code >> 60) & 1 == 1 {
                    inst_emit_float_arithmetic::hfma2_c(context);
                } else {
                    inst_emit_float_arithmetic::hfma2_rc(context);
                }
            } else {
                inst_emit_float_arithmetic::hfma2_32i(context);
            }
        }
        InstName::Hmul2 => dispatch_ric(
            context,
            op,
            inst_emit_float_arithmetic::hmul2_r,
            inst_emit_float_arithmetic::hmul2_i,
            inst_emit_float_arithmetic::hmul2_c,
        ),
        InstName::Hmul232i => inst_emit_float_arithmetic::hmul2_32i(context),

        // -- Float comparison -------------------------------------------------
        InstName::Dset => dispatch_ric(
            context,
            op,
            inst_emit_float_comparison::dset_r,
            inst_emit_float_comparison::dset_i,
            inst_emit_float_comparison::dset_c,
        ),
        InstName::Dsetp => dispatch_ric(
            context,
            op,
            inst_emit_float_comparison::dsetp_r,
            inst_emit_float_comparison::dsetp_i,
            inst_emit_float_comparison::dsetp_c,
        ),
        InstName::Fcmp => dispatch_ric_rc(
            context,
            op,
            inst_emit_float_comparison::fcmp_r,
            inst_emit_float_comparison::fcmp_i,
            inst_emit_float_comparison::fcmp_c,
            inst_emit_float_comparison::fcmp_rc,
        ),
        InstName::Fset => dispatch_ric(
            context,
            op,
            inst_emit_float_comparison::fset_r,
            inst_emit_float_comparison::fset_i,
            inst_emit_float_comparison::fset_c,
        ),
        InstName::Fsetp => dispatch_ric(
            context,
            op,
            inst_emit_float_comparison::fsetp_r,
            inst_emit_float_comparison::fsetp_i,
            inst_emit_float_comparison::fsetp_c,
        ),
        InstName::Hset2 => dispatch_ric(
            context,
            op,
            inst_emit_float_comparison::hset2_r,
            inst_emit_float_comparison::hset2_i,
            inst_emit_float_comparison::hset2_c,
        ),
        InstName::Hsetp2 => dispatch_ric(
            context,
            op,
            inst_emit_float_comparison::hsetp2_r,
            inst_emit_float_comparison::hsetp2_i,
            inst_emit_float_comparison::hsetp2_c,
        ),

        // -- Float min/max ----------------------------------------------------
        InstName::Dmnmx => dispatch_ric(
            context,
            op,
            inst_emit_float_min_max::dmnmx_r,
            inst_emit_float_min_max::dmnmx_i,
            inst_emit_float_min_max::dmnmx_c,
        ),
        InstName::Fmnmx => dispatch_ric(
            context,
            op,
            inst_emit_float_min_max::fmnmx_r,
            inst_emit_float_min_max::fmnmx_i,
            inst_emit_float_min_max::fmnmx_c,
        ),

        // -- Flow control -----------------------------------------------------
        InstName::Bra => inst_emit_flow_control::bra(context),
        InstName::Brk => inst_emit_flow_control::brk(context),
        InstName::Brx => inst_emit_flow_control::brx(context),
        InstName::Cal => inst_emit_flow_control::cal(context),
        InstName::Cont => inst_emit_flow_control::cont(context),
        InstName::Exit => inst_emit_flow_control::exit(context),
        InstName::Kil => inst_emit_flow_control::kil(context),
        InstName::Pbk => inst_emit_flow_control::pbk(context),
        InstName::Pcnt => inst_emit_flow_control::pcnt(context),
        InstName::Ret => inst_emit_flow_control::ret(context),
        InstName::Ssy => inst_emit_flow_control::ssy(context),
        InstName::Sync => inst_emit_flow_control::sync(context),

        // -- Integer arithmetic -----------------------------------------------
        InstName::Iadd => dispatch_ric(
            context,
            op,
            inst_emit_integer_arithmetic::iadd_r,
            inst_emit_integer_arithmetic::iadd_i,
            inst_emit_integer_arithmetic::iadd_c,
        ),
        InstName::Iadd32i => inst_emit_integer_arithmetic::iadd_32i(context),
        InstName::Iadd3 => dispatch_ric(
            context,
            op,
            inst_emit_integer_arithmetic::iadd3_r,
            inst_emit_integer_arithmetic::iadd3_i,
            inst_emit_integer_arithmetic::iadd3_c,
        ),
        InstName::Imad => dispatch_ric_rc(
            context,
            op,
            inst_emit_integer_arithmetic::imad_r,
            inst_emit_integer_arithmetic::imad_i,
            inst_emit_integer_arithmetic::imad_c,
            inst_emit_integer_arithmetic::imad_rc,
        ),
        InstName::Imad32i => inst_emit_integer_arithmetic::imad_32i(context),
        InstName::Imul => dispatch_ric(
            context,
            op,
            inst_emit_integer_arithmetic::imul_r,
            inst_emit_integer_arithmetic::imul_i,
            inst_emit_integer_arithmetic::imul_c,
        ),
        InstName::Imul32i => inst_emit_integer_arithmetic::imul_32i(context),
        InstName::Iscadd => dispatch_ric(
            context,
            op,
            inst_emit_integer_arithmetic::iscadd_r,
            inst_emit_integer_arithmetic::iscadd_i,
            inst_emit_integer_arithmetic::iscadd_c,
        ),
        InstName::Iscadd32i => inst_emit_integer_arithmetic::iscadd_32i(context),
        InstName::Lea => dispatch_ric(
            context,
            op,
            inst_emit_integer_arithmetic::lea_r,
            inst_emit_integer_arithmetic::lea_i,
            inst_emit_integer_arithmetic::lea_c,
        ),
        InstName::LeaHi => {
            if op.props.contains(InstProps::RB) {
                inst_emit_integer_arithmetic::lea_hi_r(context);
            } else {
                inst_emit_integer_arithmetic::lea_hi_c(context);
            }
        }
        InstName::Xmad => dispatch_ric_rc(
            context,
            op,
            inst_emit_integer_arithmetic::xmad_r,
            inst_emit_integer_arithmetic::xmad_i,
            inst_emit_integer_arithmetic::xmad_c,
            inst_emit_integer_arithmetic::xmad_rc,
        ),

        // -- Integer comparison -----------------------------------------------
        InstName::Icmp => dispatch_ric_rc(
            context,
            op,
            inst_emit_integer_comparison::icmp_r,
            inst_emit_integer_comparison::icmp_i,
            inst_emit_integer_comparison::icmp_c,
            inst_emit_integer_comparison::icmp_rc,
        ),
        InstName::Iset => dispatch_ric(
            context,
            op,
            inst_emit_integer_comparison::iset_r,
            inst_emit_integer_comparison::iset_i,
            inst_emit_integer_comparison::iset_c,
        ),
        InstName::Isetp => dispatch_ric(
            context,
            op,
            inst_emit_integer_comparison::isetp_r,
            inst_emit_integer_comparison::isetp_i,
            inst_emit_integer_comparison::isetp_c,
        ),

        // -- Integer logical --------------------------------------------------
        InstName::Lop => dispatch_ric(
            context,
            op,
            inst_emit_integer_logical::lop_r,
            inst_emit_integer_logical::lop_i,
            inst_emit_integer_logical::lop_c,
        ),
        InstName::Lop3 => dispatch_ric(
            context,
            op,
            inst_emit_integer_logical::lop3_r,
            inst_emit_integer_logical::lop3_i,
            inst_emit_integer_logical::lop3_c,
        ),
        InstName::Lop32i => inst_emit_integer_logical::lop_32i(context),

        // -- Integer min/max --------------------------------------------------
        InstName::Imnmx => dispatch_ric(
            context,
            op,
            inst_emit_integer_min_max::imnmx_r,
            inst_emit_integer_min_max::imnmx_i,
            inst_emit_integer_min_max::imnmx_c,
        ),

        // -- Memory -----------------------------------------------------------
        InstName::Atom => inst_emit_memory::atom(context),
        InstName::Atoms => inst_emit_memory::atoms(context),
        InstName::Ldc => inst_emit_memory::ldc(context),
        InstName::Ldg => inst_emit_memory::ldg(context),
        InstName::Ldl => inst_emit_memory::ldl(context),
        InstName::Lds => inst_emit_memory::lds(context),
        InstName::Red => inst_emit_memory::red(context),
        InstName::Stg => inst_emit_memory::stg(context),
        InstName::Stl => inst_emit_memory::stl(context),
        InstName::Sts => inst_emit_memory::sts(context),

        // -- Move -------------------------------------------------------------
        // Note: `MovR` carries `InstProps::RA` (not `RB`) in `InstTable` (matching
        // C# `InstTable.cs`), so it cannot use `dispatch_ric` (which checks `RB`).
        InstName::Mov => {
            if op.props.contains(InstProps::RA) {
                inst_emit_move::mov_r(context);
            } else if op.props.contains(InstProps::IB) {
                inst_emit_move::mov_i(context);
            } else {
                inst_emit_move::mov_c(context);
            }
        }
        InstName::Mov32i => inst_emit_move::mov_32i(context),
        InstName::R2p => dispatch_ric(
            context,
            op,
            inst_emit_move::r2p_r,
            inst_emit_move::r2p_i,
            inst_emit_move::r2p_c,
        ),
        InstName::S2r => inst_emit_move::s2r(context),
        InstName::Sel => dispatch_ric(
            context,
            op,
            inst_emit_move::sel_r,
            inst_emit_move::sel_i,
            inst_emit_move::sel_c,
        ),

        // -- Multifunction ----------------------------------------------------
        InstName::Mufu => inst_emit_multifunction::mufu(context),
        InstName::Rro => dispatch_ric(
            context,
            op,
            inst_emit_multifunction::rro_r,
            inst_emit_multifunction::rro_i,
            inst_emit_multifunction::rro_c,
        ),

        // -- Nop --------------------------------------------------------------
        InstName::Nop => inst_emit_nop::nop(context),

        // -- Predicate --------------------------------------------------------
        InstName::P2r => dispatch_ric(
            context,
            op,
            inst_emit_predicate::p2r_r,
            inst_emit_predicate::p2r_i,
            inst_emit_predicate::p2r_c,
        ),
        InstName::Pset => inst_emit_predicate::pset(context),
        InstName::Psetp => inst_emit_predicate::psetp(context),

        // -- Shift ------------------------------------------------------------
        InstName::Shf => {
            if op.props.contains(InstProps::RB) {
                // LR vs RR: bit 58 = 0 is left, 1 is right
                if (op.raw_op_code >> 58) & 1 == 1 {
                    inst_emit_shift::shf_rr(context);
                } else {
                    inst_emit_shift::shf_lr(context);
                }
            } else {
                // LI vs RI: bit 59 = 0 is left, 1 is right
                if (op.raw_op_code >> 59) & 1 == 1 {
                    inst_emit_shift::shf_ri(context);
                } else {
                    inst_emit_shift::shf_li(context);
                }
            }
        }
        InstName::Shl => dispatch_ric(
            context,
            op,
            inst_emit_shift::shl_r,
            inst_emit_shift::shl_i,
            inst_emit_shift::shl_c,
        ),
        InstName::Shr => dispatch_ric(
            context,
            op,
            inst_emit_shift::shr_r,
            inst_emit_shift::shr_i,
            inst_emit_shift::shr_c,
        ),

        // -- Surface ----------------------------------------------------------
        InstName::Suatom => inst_emit_surface::suatom(context),
        InstName::SuatomB => inst_emit_surface::suatom_b(context),
        InstName::SuatomB2 => inst_emit_surface::suatom_b2(context),
        InstName::SuatomCas => inst_emit_surface::suatom_cas(context),
        InstName::SuatomCasB => inst_emit_surface::suatom_cas_b(context),
        InstName::Suld => inst_emit_surface::suld(context),
        InstName::SuldB => inst_emit_surface::suld_b(context),
        InstName::SuldD => inst_emit_surface::suld_d(context),
        InstName::SuldDB => inst_emit_surface::suld_db(context),
        InstName::Sured => inst_emit_surface::sured(context),
        InstName::SuredB => inst_emit_surface::sured_b(context),
        InstName::Sust => inst_emit_surface::sust(context),
        InstName::SustB => inst_emit_surface::sust_b(context),
        InstName::SustD => inst_emit_surface::sust_d(context),
        InstName::SustDB => inst_emit_surface::sust_db(context),

        // -- Texture ----------------------------------------------------------
        InstName::Tex => inst_emit_texture::tex(context),
        InstName::TexB => inst_emit_texture::tex_b(context),
        InstName::Texs => inst_emit_texture::texs(context),
        InstName::TexsF16 => inst_emit_texture::texs_f16(context),
        InstName::Tld => inst_emit_texture::tld(context),
        InstName::TldB => inst_emit_texture::tld_b(context),
        InstName::Tlds => inst_emit_texture::tlds(context),
        InstName::TldsF16 => inst_emit_texture::tlds_f16(context),
        InstName::Tld4 => inst_emit_texture::tld4(context),
        InstName::Tld4B => inst_emit_texture::tld4_b(context),
        InstName::Tld4s => inst_emit_texture::tld4s(context),
        InstName::Tld4sF16 => inst_emit_texture::tld4s_f16(context),
        InstName::Tmml => inst_emit_texture::tmml(context),
        InstName::TmmlB => inst_emit_texture::tmml_b(context),
        InstName::Txd => inst_emit_texture::txd(context),
        InstName::TxdB => inst_emit_texture::txd_b(context),
        InstName::Txq => inst_emit_texture::txq(context),
        InstName::TxqB => inst_emit_texture::txq_b(context),

        // -- Video ------------------------------------------------------------
        InstName::Vmad => inst_emit_video_arithmetic::vmad(context),
        InstName::Vmnmx => inst_emit_video_min_max::vmnmx(context),
        InstName::Vsetp => inst_emit_video_min_max::vsetp(context),

        // -- Warp -------------------------------------------------------------
        InstName::Fswzadd => inst_emit_warp::fswzadd(context),
        InstName::Shfl => inst_emit_warp::shfl(context),
        InstName::Vote => inst_emit_warp::vote(context),

        // -- Unimplemented (stub) ---------------------------------------------
        InstName::AtomCas => {
            context.log("Shader instruction AtomCas is not implemented.");
        }
        InstName::AtomsCas => {
            context.log("Shader instruction AtomsCas is not implemented.");
        }
        InstName::B2r => {
            context.log("Shader instruction B2r is not implemented.");
        }
        InstName::Bpt => {
            context.log("Shader instruction Bpt is not implemented.");
        }
        InstName::Cctl => {
            context.log("Shader instruction Cctl is not implemented.");
        }
        InstName::Cctll => {
            context.log("Shader instruction Cctll is not implemented.");
        }
        InstName::Cctlt => {
            context.log("Shader instruction Cctlt is not implemented.");
        }
        InstName::Cs2r => {
            context.log("Shader instruction Cs2r is not implemented.");
        }
        InstName::Fchk => {
            context.log("Shader instruction Fchk is not implemented.");
        }
        InstName::Getcrsptr => {
            context.log("Shader instruction Getcrsptr is not implemented.");
        }
        InstName::Getlmembase => {
            context.log("Shader instruction Getlmembase is not implemented.");
        }
        InstName::Ide => {
            context.log("Shader instruction Ide is not implemented.");
        }
        InstName::Idp => {
            context.log("Shader instruction Idp is not implemented.");
        }
        InstName::Imadsp => {
            context.log("Shader instruction Imadsp is not implemented.");
        }
        InstName::Jcal => {
            context.log("Shader instruction Jcal is not implemented.");
        }
        InstName::Jmp => {
            context.log("Shader instruction Jmp is not implemented.");
        }
        InstName::Jmx => {
            context.log("Shader instruction Jmx is not implemented.");
        }
        InstName::Ld => {
            context.log("Shader instruction Ld is not implemented.");
        }
        InstName::Lepc => {
            context.log("Shader instruction Lepc is not implemented.");
        }
        InstName::Longjmp => {
            context.log("Shader instruction Longjmp is not implemented.");
        }
        InstName::Pexit => {
            context.log("Shader instruction Pexit is not implemented.");
        }
        InstName::Pixld => {
            context.log("Shader instruction Pixld is not implemented.");
        }
        InstName::Plongjmp => {
            context.log("Shader instruction Plongjmp is not implemented.");
        }
        InstName::Pret => {
            context.log("Shader instruction Pret is not implemented.");
        }
        InstName::Prmt => {
            context.log("Shader instruction Prmt is not implemented.");
        }
        InstName::R2b => {
            context.log("Shader instruction R2b is not implemented.");
        }
        InstName::Ram => {
            context.log("Shader instruction Ram is not implemented.");
        }
        InstName::Rtt => {
            context.log("Shader instruction Rtt is not implemented.");
        }
        InstName::Sam => {
            context.log("Shader instruction Sam is not implemented.");
        }
        InstName::Setcrsptr => {
            context.log("Shader instruction Setcrsptr is not implemented.");
        }
        InstName::Setlmembase => {
            context.log("Shader instruction Setlmembase is not implemented.");
        }
        InstName::St => {
            context.log("Shader instruction St is not implemented.");
        }
        InstName::Stp => {
            context.log("Shader instruction Stp is not implemented.");
        }
        InstName::Txa => {
            context.log("Shader instruction Txa is not implemented.");
        }
        InstName::Vabsdiff => {
            context.log("Shader instruction Vabsdiff is not implemented.");
        }
        InstName::Vabsdiff4 => {
            context.log("Shader instruction Vabsdiff4 is not implemented.");
        }
        InstName::Vadd => {
            context.log("Shader instruction Vadd is not implemented.");
        }
        InstName::Vset => {
            context.log("Shader instruction Vset is not implemented.");
        }
        InstName::Vshl => {
            context.log("Shader instruction Vshl is not implemented.");
        }
        InstName::Vshr => {
            context.log("Shader instruction Vshr is not implemented.");
        }

        // -- Intentional no-ops & internal / unused InstName variants -----------
        InstName::Votevtg
        | InstName::Shf2
        | InstName::Shf3
        | InstName::Shf4
        | InstName::Invalid => {}
    }
}

// -- Dispatch helpers ---------------------------------------------------------

/// Dispatch an instruction with register (R), immediate (I), and
/// constant-buffer (C) variants based on [`InstProps`].
fn dispatch_ric(
    context: &mut EmitterContext,
    op: &InstOp,
    emit_r: fn(&mut EmitterContext),
    emit_i: fn(&mut EmitterContext),
    emit_c: fn(&mut EmitterContext),
) {
    if op.props.contains(InstProps::RB) {
        emit_r(context);
    } else if op.props.contains(InstProps::IB) {
        emit_i(context);
    } else {
        emit_c(context);
    }
}

/// Dispatch an instruction with R, I, C, and Rc variants.
///
/// The C and Rc variants share the same [`InstProps`] flags. They are
/// distinguished by bit 60 of the raw opcode: 0 = C, 1 = Rc.
fn dispatch_ric_rc(
    context: &mut EmitterContext,
    op: &InstOp,
    emit_r: fn(&mut EmitterContext),
    emit_i: fn(&mut EmitterContext),
    emit_const: fn(&mut EmitterContext),
    emit_reg_const: fn(&mut EmitterContext),
) {
    if op.props.contains(InstProps::RB) {
        emit_r(context);
    } else if op.props.contains(InstProps::IB) {
        emit_i(context);
    } else if (op.raw_op_code >> 60) & 1 == 0 {
        emit_const(context);
    } else {
        emit_reg_const(context);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoders::inst_table;
    use crate::ir::{Instruction, OperandType};
    use crate::translation::emitter_context::EmitterContext;

    #[test]
    fn mov_r_dispatches_to_register_variant_not_constant() {
        // Maxwell `MOV R5, R2` (quad-lane mask 0xF): bits[63:48] = 0x5C98,
        // RD = 5 (bits[7:0]), src_a = 2 (bits[27:20]), mask = 0xF (bits[42:39]).
        let raw: u64 = (0x5C98u64 << 48) | (0xFu64 << 39) | (2u64 << 20) | 5u64;
        let op = inst_table::get_op(0, raw);
        assert_eq!(op.name, InstName::Mov);
        assert!(op.props.contains(InstProps::RA));
        assert!(!op.props.contains(InstProps::RB));

        let mut ctx = EmitterContext::new();
        ctx.curr_op = op;

        dispatch(&mut ctx, &op);

        let ops = ctx.get_operations();
        let copy = ops
            .iter()
            .filter_map(|n| n.as_operation())
            .find(|o| o.inst == Instruction::COPY)
            .expect("MOV_R emits a COPY operation");
        assert_eq!(
            copy.source(0).op_type,
            OperandType::Register,
            "MOV_R must read from a GPR register, not a constant buffer"
        );
        assert_eq!(copy.source(0).register().index, 2);
        assert_eq!(copy.dest().expect("dest").register().index, 5);
    }
}
