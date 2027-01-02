// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! `InstName` -> instruction-emitter dispatch.
//!
//! The C# `OpCodeTable` carried an emitter delegate alongside each decoded
//! instruction. The Rust decoder records only the [`InstName`]; this module
//! restores that missing column -- routing each decoded `AArch64` instruction
//! to the emitter that appends its IR to the [`ArmEmitterContext`].
//!
//! The [`crate::translation`] orchestration sets `ctx.curr_op` for each opcode
//! in a block and calls [`emit_instruction`]. Emitters read the opcode back
//! out of `ctx.curr_op`, so dispatch only needs the [`InstName`].

use crate::decoders::InstName;
use crate::instructions;
use crate::translation::ArmEmitterContext;

/// Why an instruction could not be emitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmitError {
    /// No emitter is wired for this instruction. With the `AArch64` scalar-FP /
    /// SIMD coverage complete, the only names that reach this are the
    /// not-yet-ported `AArch32`/Thumb instructions.
    Unsupported(InstName),
}

impl core::fmt::Display for EmitError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Unsupported(name) => write!(f, "no emitter for instruction {name:?}"),
        }
    }
}

impl core::error::Error for EmitError {}

/// Emit the IR for the opcode currently set in `ctx.curr_op`.
///
/// # Panics
///
/// Panics if `ctx.curr_op` is `None`; the translator must set it before
/// dispatching.
///
/// # Errors
///
/// Returns [`EmitError::Unsupported`] when no emitter is wired for the opcode.
#[allow(clippy::too_many_lines)]
pub fn emit_instruction(ctx: &mut ArmEmitterContext) -> Result<(), EmitError> {
    let name = ctx
        .curr_op
        .as_ref()
        .expect("emit_instruction called with no current opcode")
        .inst_name();
    match name {
        InstName::Abs_S => instructions::emit_abs_s(ctx),
        InstName::Abs_V => instructions::emit_abs_v(ctx),
        InstName::Adc => instructions::emit_adc(ctx),
        InstName::Adcs => instructions::emit_adcs(ctx),
        InstName::Add => instructions::emit_add(ctx),
        InstName::Add_S => instructions::emit_add_s(ctx),
        InstName::Add_V => instructions::emit_add_v(ctx),
        InstName::Addhn_V => instructions::emit_addhn_v(ctx),
        InstName::Addp_S => instructions::emit_addp_s(ctx),
        InstName::Addp_V => instructions::emit_addp_v(ctx),
        InstName::Adds => instructions::emit_adds(ctx),
        InstName::Addv_V => instructions::emit_addv_v(ctx),
        InstName::Adr => instructions::emit_adr(ctx),
        InstName::Adrp => instructions::emit_adrp(ctx),
        InstName::Aesd_V => instructions::emit_aesd_v(ctx),
        InstName::Aese_V => instructions::emit_aese_v(ctx),
        InstName::Aesimc_V => instructions::emit_aesimc_v(ctx),
        InstName::Aesmc_V => instructions::emit_aesmc_v(ctx),
        InstName::And => instructions::emit_and(ctx),
        InstName::And_V => instructions::emit_and_v(ctx),
        InstName::Ands => instructions::emit_ands(ctx),
        InstName::Asrv => instructions::emit_asrv(ctx),
        InstName::B => instructions::emit_b(ctx),
        InstName::B_Cond => instructions::emit_b_cond(ctx),
        InstName::Bfm => instructions::emit_bfm(ctx),
        InstName::Bic => instructions::emit_bic(ctx),
        InstName::Bic_V => instructions::emit_bic_v(ctx),
        InstName::Bic_Vi => instructions::emit_bic_vi(ctx),
        InstName::Bics => instructions::emit_bics(ctx),
        InstName::Bif_V => instructions::emit_bif_v(ctx),
        InstName::Bit_V => instructions::emit_bit_v(ctx),
        InstName::Bl => instructions::emit_bl(ctx),
        InstName::Blr => instructions::emit_blr(ctx),
        InstName::Br => instructions::emit_br(ctx),
        InstName::Brk => instructions::emit_brk(ctx),
        InstName::Bsl_V => instructions::emit_bsl_v(ctx),
        InstName::Cas => instructions::emit_cas(ctx),
        InstName::Casp => instructions::emit_casp(ctx),
        InstName::Swp => instructions::emit_swp(ctx),
        InstName::Ldadd => instructions::emit_ldadd(ctx),
        InstName::Ldclr => instructions::emit_ldclr(ctx),
        InstName::Ldeor => instructions::emit_ldeor(ctx),
        InstName::Ldset => instructions::emit_ldset(ctx),
        InstName::Ldsmax => instructions::emit_ldsmax(ctx),
        InstName::Ldsmin => instructions::emit_ldsmin(ctx),
        InstName::Ldumax => instructions::emit_ldumax(ctx),
        InstName::Ldumin => instructions::emit_ldumin(ctx),
        InstName::Pacga => instructions::emit_pacga(ctx),
        InstName::Sdot_V => instructions::emit_sdot_v(ctx),
        InstName::Sdot_Ve => instructions::emit_sdot_ve(ctx),
        InstName::Udot_V => instructions::emit_udot_v(ctx),
        InstName::Udot_Ve => instructions::emit_udot_ve(ctx),
        InstName::Sqdmlal_V => instructions::emit_sqdmlal_v(ctx),
        InstName::Sqdmlal_Ve => instructions::emit_sqdmlal_ve(ctx),
        InstName::Sqdmlsl_V => instructions::emit_sqdmlsl_v(ctx),
        InstName::Sqdmlsl_Ve => instructions::emit_sqdmlsl_ve(ctx),
        InstName::Sqdmull_V => instructions::emit_sqdmull_v(ctx),
        InstName::Sqdmull_Ve => instructions::emit_sqdmull_ve(ctx),
        InstName::Sqshlu_Si => instructions::emit_sqshlu_si(ctx),
        InstName::Sqshlu_Vi => instructions::emit_sqshlu_vi(ctx),
        InstName::Uqshl_Si => instructions::emit_uqshl_si(ctx),
        InstName::Uqshl_Vi => instructions::emit_uqshl_vi(ctx),
        InstName::Fcvtxn_S => instructions::emit_fcvtxn_s(ctx),
        InstName::Fcvtxn_V => instructions::emit_fcvtxn_v(ctx),
        InstName::Fcvtzs_S_Fixed => instructions::emit_fcvtzs_s_fixed(ctx),
        InstName::Fcvtzu_S_Fixed => instructions::emit_fcvtzu_s_fixed(ctx),
        InstName::Pmul_V => instructions::emit_pmul_v(ctx),
        InstName::Sqdmlal_S => instructions::emit_sqdmlal_s(ctx),
        InstName::Sqdmlal_Se => instructions::emit_sqdmlal_se(ctx),
        InstName::Sqdmlsl_S => instructions::emit_sqdmlsl_s(ctx),
        InstName::Sqdmlsl_Se => instructions::emit_sqdmlsl_se(ctx),
        InstName::Sqdmulh_Se => instructions::emit_sqdmulh_se(ctx),
        InstName::Sqdmull_S => instructions::emit_sqdmull_s(ctx),
        InstName::Sqdmull_Se => instructions::emit_sqdmull_se(ctx),
        InstName::Sqrdmulh_Se => instructions::emit_sqrdmulh_se(ctx),
        InstName::Sqrshl_S => instructions::emit_sqrshl_s(ctx),
        InstName::Sqshl_S => instructions::emit_sqshl_s(ctx),
        InstName::Srshl_S => instructions::emit_srshl_s(ctx),
        InstName::Uqrshl_S => instructions::emit_uqrshl_s(ctx),
        InstName::Uqshl_S => instructions::emit_uqshl_s(ctx),
        InstName::Urshl_S => instructions::emit_urshl_s(ctx),
        InstName::Urecpe_V => instructions::emit_urecpe_v(ctx),
        InstName::Ursqrte_V => instructions::emit_ursqrte_v(ctx),
        InstName::Sqrdmlah_S => instructions::emit_sqrdmlah_s(ctx),
        InstName::Sqrdmlah_Se => instructions::emit_sqrdmlah_se(ctx),
        InstName::Sqrdmlah_V => instructions::emit_sqrdmlah_v(ctx),
        InstName::Sqrdmlah_Ve => instructions::emit_sqrdmlah_ve(ctx),
        InstName::Sqrdmlsh_S => instructions::emit_sqrdmlsh_s(ctx),
        InstName::Sqrdmlsh_Se => instructions::emit_sqrdmlsh_se(ctx),
        InstName::Sqrdmlsh_V => instructions::emit_sqrdmlsh_v(ctx),
        InstName::Sqrdmlsh_Ve => instructions::emit_sqrdmlsh_ve(ctx),
        InstName::Cbnz => instructions::emit_cbnz(ctx),
        InstName::Cbz => instructions::emit_cbz(ctx),
        InstName::Ccmn => instructions::emit_ccmn(ctx),
        InstName::Ccmp => instructions::emit_ccmp(ctx),
        InstName::Clrex => instructions::emit_clrex(ctx),
        InstName::Cls => instructions::emit_cls(ctx),
        InstName::Cls_V => instructions::emit_cls_v_simd(ctx),
        InstName::Clz => instructions::emit_clz(ctx),
        InstName::Clz_V => instructions::emit_clz_v_simd(ctx),
        InstName::Cmeq_S => instructions::emit_cmeq_s(ctx),
        InstName::Cmeq_V => instructions::emit_cmeq_v(ctx),
        InstName::Cmge_S => instructions::emit_cmge_s(ctx),
        InstName::Cmge_V => instructions::emit_cmge_v(ctx),
        InstName::Cmgt_S => instructions::emit_cmgt_s(ctx),
        InstName::Cmgt_V => instructions::emit_cmgt_v(ctx),
        InstName::Cmhi_S => instructions::emit_cmhi_s(ctx),
        InstName::Cmhi_V => instructions::emit_cmhi_v(ctx),
        InstName::Cmhs_S => instructions::emit_cmhs_s(ctx),
        InstName::Cmhs_V => instructions::emit_cmhs_v(ctx),
        InstName::Cmle_S => instructions::emit_cmle_s(ctx),
        InstName::Cmlt_S => instructions::emit_cmlt_s(ctx),
        InstName::Cmle_V => instructions::emit_cmle_v(ctx),
        InstName::Cmlt_V => instructions::emit_cmlt_v(ctx),
        InstName::Cmtst_S => instructions::emit_cmtst_s(ctx),
        InstName::Cmtst_V => instructions::emit_cmtst_v(ctx),
        InstName::Cnt_V => instructions::emit_cnt_v(ctx),
        InstName::Crc32b => instructions::emit_crc32b(ctx),
        InstName::Crc32cb => instructions::emit_crc32cb(ctx),
        InstName::Crc32ch => instructions::emit_crc32ch(ctx),
        InstName::Crc32cw => instructions::emit_crc32cw(ctx),
        InstName::Crc32cx => instructions::emit_crc32cx(ctx),
        InstName::Crc32h => instructions::emit_crc32h(ctx),
        InstName::Crc32w => instructions::emit_crc32w(ctx),
        InstName::Crc32x => instructions::emit_crc32x(ctx),
        InstName::Csel => instructions::emit_csel(ctx),
        InstName::Csinc => instructions::emit_csinc(ctx),
        InstName::Csinv => instructions::emit_csinv(ctx),
        InstName::Csneg => instructions::emit_csneg(ctx),
        InstName::Dmb => instructions::emit_dmb(ctx),
        InstName::Dsb => instructions::emit_dsb(ctx),
        InstName::Dup_Gp => instructions::emit_dup_gp(ctx),
        InstName::Dup_S => instructions::emit_dup_s(ctx),
        InstName::Dup_V => instructions::emit_dup_v(ctx),
        InstName::Eon => instructions::emit_eon(ctx),
        InstName::Eor => instructions::emit_eor(ctx),
        InstName::Eor_V => instructions::emit_eor_v(ctx),
        InstName::Ext_V => instructions::emit_ext_v(ctx),
        InstName::Extr => instructions::emit_extr(ctx),
        InstName::Fabd_S => instructions::emit_fabd_s(ctx),
        InstName::Fabd_V => instructions::emit_fabd_v(ctx),
        InstName::Fabs_S => instructions::emit_fabs_s(ctx),
        InstName::Fabs_V => instructions::emit_fabs_v(ctx),
        InstName::Facge_S => instructions::emit_facge_s(ctx),
        InstName::Facge_V => instructions::emit_facge_v(ctx),
        InstName::Facgt_S => instructions::emit_facgt_s(ctx),
        InstName::Facgt_V => instructions::emit_facgt_v(ctx),
        InstName::Fadd_S => instructions::emit_fadd_s(ctx),
        InstName::Fadd_V => instructions::emit_fadd_v(ctx),
        InstName::Faddp_S => instructions::emit_faddp_s(ctx),
        InstName::Faddp_V => instructions::emit_faddp_v(ctx),
        InstName::Fccmp_S => instructions::emit_fccmp_s(ctx),
        InstName::Fccmpe_S => instructions::emit_fccmpe_s(ctx),
        InstName::Fcmeq_S => instructions::emit_fcmeq_s(ctx),
        InstName::Fcmeq_V => instructions::emit_fcmeq_v(ctx),
        InstName::Fcmge_S => instructions::emit_fcmge_s(ctx),
        InstName::Fcmge_V => instructions::emit_fcmge_v(ctx),
        InstName::Fcmgt_S => instructions::emit_fcmgt_s(ctx),
        InstName::Fcmgt_V => instructions::emit_fcmgt_v(ctx),
        InstName::Fcmle_S => instructions::emit_fcmle_s(ctx),
        InstName::Fcmle_V => instructions::emit_fcmle_v(ctx),
        InstName::Fcmlt_S => instructions::emit_fcmlt_s(ctx),
        InstName::Fcmlt_V => instructions::emit_fcmlt_v(ctx),
        InstName::Fcmp_S => instructions::emit_fcmp_s(ctx),
        InstName::Fcmpe_S => instructions::emit_fcmpe_s(ctx),
        InstName::Fcsel_S => instructions::emit_fcsel_s(ctx),
        InstName::Fcvt_S => instructions::emit_fcvt_s(ctx),
        InstName::Fcvtl_V => instructions::emit_fcvtl_v(ctx),
        InstName::Fcvtms_V => instructions::emit_fcvtms_v(ctx),
        InstName::Fcvtn_V => instructions::emit_fcvtn_v(ctx),
        InstName::Fcvtns_V => instructions::emit_fcvtns_v(ctx),
        InstName::Fcvtas_S => instructions::emit_fcvtas_s(ctx),
        InstName::Fcvtas_V => instructions::emit_fcvtas_v(ctx),
        InstName::Fcvtau_S => instructions::emit_fcvtau_s(ctx),
        InstName::Fcvtau_V => instructions::emit_fcvtau_v(ctx),
        InstName::Fcvtms_S => instructions::emit_fcvtms_s(ctx),
        InstName::Fcvtmu_S => instructions::emit_fcvtmu_s(ctx),
        InstName::Fcvtmu_V => instructions::emit_fcvtmu_v(ctx),
        InstName::Fcvtns_S => instructions::emit_fcvtns_s(ctx),
        InstName::Fcvtnu_Gp => instructions::emit_fcvtnu_gp(ctx),
        InstName::Fcvtnu_S => instructions::emit_fcvtnu_s(ctx),
        InstName::Fcvtnu_V => instructions::emit_fcvtnu_v(ctx),
        InstName::Fcvtps_S => instructions::emit_fcvtps_s(ctx),
        InstName::Fcvtps_V => instructions::emit_fcvtps_v(ctx),
        InstName::Fcvtpu_S => instructions::emit_fcvtpu_s(ctx),
        InstName::Fcvtpu_V => instructions::emit_fcvtpu_v(ctx),
        InstName::Fcvtas_Gp => instructions::emit_fcvtas_gp(ctx),
        InstName::Fcvtau_Gp => instructions::emit_fcvtau_gp(ctx),
        InstName::Fcvtms_Gp => instructions::emit_fcvtms_gp(ctx),
        InstName::Fcvtmu_Gp => instructions::emit_fcvtmu_gp(ctx),
        InstName::Fcvtns_Gp => instructions::emit_fcvtns_gp(ctx),
        InstName::Fcvtps_Gp => instructions::emit_fcvtps_gp(ctx),
        InstName::Fcvtpu_Gp => instructions::emit_fcvtpu_gp(ctx),
        InstName::Fcvtzs_Gp => instructions::emit_fcvtzs_gp(ctx),
        InstName::Fcvtzs_Gp_Fixed => instructions::emit_fcvtzs_gp_fixed(ctx),
        InstName::Fcvtzs_V => instructions::emit_fcvtzs_v(ctx),
        InstName::Fcvtzs_S => instructions::emit_fcvtzs_s(ctx),
        InstName::Fcvtzs_V_Fixed => instructions::emit_fcvtzs_v_fixed(ctx),
        InstName::Fcvtzu_Gp => instructions::emit_fcvtzu_gp(ctx),
        InstName::Fcvtzu_Gp_Fixed => instructions::emit_fcvtzu_gp_fixed(ctx),
        InstName::Fcvtzu_V => instructions::emit_fcvtzu_v(ctx),
        InstName::Fcvtzu_S => instructions::emit_fcvtzu_s(ctx),
        InstName::Fcvtzu_V_Fixed => instructions::emit_fcvtzu_v_fixed(ctx),
        InstName::Fdiv_S => instructions::emit_fdiv_s(ctx),
        InstName::Fdiv_V => instructions::emit_fdiv_v(ctx),
        InstName::Fmadd_S => instructions::emit_fmadd_s(ctx),
        InstName::Fmax_S => instructions::emit_fmax_s(ctx),
        InstName::Fmax_V => instructions::emit_fmax_v(ctx),
        InstName::Fmaxnm_S => instructions::emit_fmaxnm_s(ctx),
        InstName::Fmaxnm_V => instructions::emit_fmaxnm_v(ctx),
        InstName::Fmaxnmp_S => instructions::emit_fmaxnmp_s(ctx),
        InstName::Fmaxnmp_V => instructions::emit_fmaxnmp_v(ctx),
        InstName::Fmaxnmv_V => instructions::emit_fmaxnmv_v(ctx),
        InstName::Fmaxp_S => instructions::emit_fmaxp_s(ctx),
        InstName::Fmaxp_V => instructions::emit_fmaxp_v(ctx),
        InstName::Fmaxv_V => instructions::emit_fmaxv_v(ctx),
        InstName::Fmin_S => instructions::emit_fmin_s(ctx),
        InstName::Fmin_V => instructions::emit_fmin_v(ctx),
        InstName::Fminnm_S => instructions::emit_fminnm_s(ctx),
        InstName::Fminnm_V => instructions::emit_fminnm_v(ctx),
        InstName::Fminnmp_S => instructions::emit_fminnmp_s(ctx),
        InstName::Fminnmp_V => instructions::emit_fminnmp_v(ctx),
        InstName::Fminnmv_V => instructions::emit_fminnmv_v(ctx),
        InstName::Fminp_S => instructions::emit_fminp_s(ctx),
        InstName::Fminp_V => instructions::emit_fminp_v(ctx),
        InstName::Fminv_V => instructions::emit_fminv_v(ctx),
        InstName::Fmla_Se => instructions::emit_fmla_se(ctx),
        InstName::Fmla_V => instructions::emit_fmla_v(ctx),
        InstName::Fmla_Ve => instructions::emit_fmla_ve(ctx),
        InstName::Fmls_Se => instructions::emit_fmls_se(ctx),
        InstName::Fmls_V => instructions::emit_fmls_v(ctx),
        InstName::Fmls_Ve => instructions::emit_fmls_ve(ctx),
        InstName::Fmov_Ftoi => instructions::emit_fmov_ftoi(ctx),
        InstName::Fmov_Ftoi1 => instructions::emit_fmov_ftoi1(ctx),
        InstName::Fmov_Itof => instructions::emit_fmov_itof(ctx),
        InstName::Fmov_Itof1 => instructions::emit_fmov_itof1(ctx),
        InstName::Fmov_S => instructions::emit_fmov_s(ctx),
        InstName::Fmov_Si => instructions::emit_fmov_si(ctx),
        InstName::Fmov_Vi => instructions::emit_fmov_vi(ctx),
        InstName::Fmsub_S => instructions::emit_fmsub_s(ctx),
        InstName::Fmul_S => instructions::emit_fmul_s(ctx),
        InstName::Fmul_Se => instructions::emit_fmul_se(ctx),
        InstName::Fmul_V => instructions::emit_fmul_v(ctx),
        InstName::Fmul_Ve => instructions::emit_fmul_ve(ctx),
        InstName::Fmulx_S => instructions::emit_fmulx_s(ctx),
        InstName::Fmulx_Se => instructions::emit_fmulx_se(ctx),
        InstName::Fmulx_V => instructions::emit_fmulx_v(ctx),
        InstName::Fmulx_Ve => instructions::emit_fmulx_ve(ctx),
        InstName::Fneg_S => instructions::emit_fneg_s(ctx),
        InstName::Fneg_V => instructions::emit_fneg_v(ctx),
        InstName::Fnmadd_S => instructions::emit_fnmadd_s(ctx),
        InstName::Fnmsub_S => instructions::emit_fnmsub_s(ctx),
        InstName::Fnmul_S => instructions::emit_fnmul_s(ctx),
        InstName::Frecpe_S => instructions::emit_frecpe_s(ctx),
        InstName::Frecpe_V => instructions::emit_frecpe_v(ctx),
        InstName::Frecps_S => instructions::emit_frecps_s(ctx),
        InstName::Frecps_V => instructions::emit_frecps_v(ctx),
        InstName::Frecpx_S => instructions::emit_frecpx_s(ctx),
        InstName::Frinta_S => instructions::emit_frinta_s(ctx),
        InstName::Frinta_V => instructions::emit_frinta_v(ctx),
        InstName::Frinti_S => instructions::emit_frinti_s(ctx),
        InstName::Frinti_V => instructions::emit_frinti_v(ctx),
        InstName::Frintm_S => instructions::emit_frintm_s(ctx),
        InstName::Frintm_V => instructions::emit_frintm_v(ctx),
        InstName::Frintn_S => instructions::emit_frintn_s(ctx),
        InstName::Frintn_V => instructions::emit_frintn_v(ctx),
        InstName::Frintp_S => instructions::emit_frintp_s(ctx),
        InstName::Frintp_V => instructions::emit_frintp_v(ctx),
        InstName::Frintx_S => instructions::emit_frintx_s(ctx),
        InstName::Frintx_V => instructions::emit_frintx_v(ctx),
        InstName::Frintz_S => instructions::emit_frintz_s(ctx),
        InstName::Frintz_V => instructions::emit_frintz_v(ctx),
        InstName::Frsqrte_S => instructions::emit_frsqrte_s(ctx),
        InstName::Frsqrte_V => instructions::emit_frsqrte_v(ctx),
        InstName::Frsqrts_S => instructions::emit_frsqrts_s(ctx),
        InstName::Frsqrts_V => instructions::emit_frsqrts_v(ctx),
        InstName::Fsqrt_S => instructions::emit_fsqrt_s(ctx),
        InstName::Fsqrt_V => instructions::emit_fsqrt_v(ctx),
        InstName::Fsub_S => instructions::emit_fsub_s(ctx),
        InstName::Fsub_V => instructions::emit_fsub_v(ctx),
        InstName::Ins_Gp => instructions::emit_ins_gp(ctx),
        InstName::Ins_V => instructions::emit_ins_v(ctx),
        InstName::Ld__Vms => instructions::emit_ld_vms(ctx),
        InstName::Ld__Vss => instructions::emit_ld_vss(ctx),
        InstName::Ldar => instructions::emit_ldar(ctx),
        InstName::Ldaxp => instructions::emit_ldaxp(ctx),
        InstName::Ldaxr => instructions::emit_ldaxr(ctx),
        InstName::Ldp => instructions::emit_ldp(ctx),
        InstName::Ldr => instructions::emit_ldr(ctx),
        InstName::Ldr_Literal => instructions::emit_ldr_literal(ctx),
        InstName::Ldrs => instructions::emit_ldrs(ctx),
        InstName::Ldxp => instructions::emit_ldxp(ctx),
        InstName::Ldxr => instructions::emit_ldxr(ctx),
        InstName::Lslv => instructions::emit_lslv(ctx),
        InstName::Lsrv => instructions::emit_lsrv(ctx),
        InstName::Madd => instructions::emit_madd(ctx),
        InstName::Mla_V => instructions::emit_mla_v_simd(ctx),
        InstName::Mla_Ve => instructions::emit_mla_ve(ctx),
        InstName::Mls_V => instructions::emit_mls_v_simd(ctx),
        InstName::Mls_Ve => instructions::emit_mls_ve(ctx),
        InstName::Movi_V => instructions::emit_movi_v(ctx),
        InstName::Movk => instructions::emit_movk(ctx),
        InstName::Movn => instructions::emit_movn(ctx),
        InstName::Movz => instructions::emit_movz(ctx),
        InstName::Mrs => instructions::emit_mrs(ctx),
        InstName::Msr => instructions::emit_msr(ctx),
        InstName::Msub => instructions::emit_msub(ctx),
        InstName::Mul_V => instructions::emit_mul_v_simd(ctx),
        InstName::Mul_Ve => instructions::emit_mul_ve(ctx),
        InstName::Mvni_V => instructions::emit_mvni_v(ctx),
        InstName::Neg_S => instructions::emit_neg_s(ctx),
        InstName::Neg_V => instructions::emit_neg_v(ctx),
        InstName::Not_V => instructions::emit_not_v(ctx),
        InstName::Orn => instructions::emit_orn(ctx),
        InstName::Orn_V => instructions::emit_orn_v(ctx),
        InstName::Orr => instructions::emit_orr(ctx),
        InstName::Orr_V => instructions::emit_orr_v(ctx),
        InstName::Orr_Vi => instructions::emit_orr_vi(ctx),
        InstName::Pmull_V => instructions::emit_pmull_v(ctx),
        InstName::Raddhn_V => instructions::emit_raddhn_v(ctx),
        InstName::Rbit => instructions::emit_rbit(ctx),
        InstName::Rbit_V => instructions::emit_rbit_v(ctx),
        InstName::Ret => instructions::emit_ret(ctx),
        InstName::Rev16 => instructions::emit_rev16(ctx),
        InstName::Rev16_V => instructions::emit_rev16_v(ctx),
        InstName::Rev32 => instructions::emit_rev32(ctx),
        InstName::Rev32_V => instructions::emit_rev32_v(ctx),
        InstName::Rev64 => instructions::emit_rev64(ctx),
        InstName::Rev64_V => instructions::emit_rev64_v(ctx),
        InstName::Rorv => instructions::emit_rorv(ctx),
        InstName::Rshrn_V => instructions::emit_rshrn_v(ctx),
        InstName::Rsubhn_V => instructions::emit_rsubhn_v(ctx),
        InstName::Saba_V => instructions::emit_saba_v(ctx),
        InstName::Sabal_V => instructions::emit_sabal_v(ctx),
        InstName::Sabd_V => instructions::emit_sabd_v(ctx),
        InstName::Sabdl_V => instructions::emit_sabdl_v(ctx),
        InstName::Sadalp_V => instructions::emit_sadalp_v(ctx),
        InstName::Saddl_V => instructions::emit_saddl_v(ctx),
        InstName::Saddlp_V => instructions::emit_saddlp_v(ctx),
        InstName::Saddlv_V => instructions::emit_saddlv_v(ctx),
        InstName::Saddw_V => instructions::emit_saddw_v(ctx),
        InstName::Sbc => instructions::emit_sbc(ctx),
        InstName::Sbcs => instructions::emit_sbcs(ctx),
        InstName::Sbfm => instructions::emit_sbfm(ctx),
        InstName::Scvtf_Gp => instructions::emit_scvtf_gp(ctx),
        InstName::Scvtf_Gp_Fixed => instructions::emit_scvtf_gp_fixed(ctx),
        InstName::Scvtf_S => instructions::emit_scvtf_s(ctx),
        InstName::Scvtf_S_Fixed => instructions::emit_scvtf_s_fixed(ctx),
        InstName::Scvtf_V => instructions::emit_scvtf_v(ctx),
        InstName::Scvtf_V_Fixed => instructions::emit_scvtf_v_fixed(ctx),
        InstName::Sdiv => instructions::emit_sdiv(ctx),
        InstName::Sha1c_V => instructions::emit_sha1c_v(ctx),
        InstName::Sha1h_V => instructions::emit_sha1h_v(ctx),
        InstName::Sha1m_V => instructions::emit_sha1m_v(ctx),
        InstName::Sha1p_V => instructions::emit_sha1p_v(ctx),
        InstName::Sha1su0_V => instructions::emit_sha1su0_v(ctx),
        InstName::Sha1su1_V => instructions::emit_sha1su1_v(ctx),
        InstName::Sha256h2_V => instructions::emit_sha256h2_v(ctx),
        InstName::Sha256h_V => instructions::emit_sha256h_v(ctx),
        InstName::Sha256su0_V => instructions::emit_sha256su0_v(ctx),
        InstName::Sha256su1_V => instructions::emit_sha256su1_v(ctx),
        InstName::Shadd_V => instructions::emit_shadd_v(ctx),
        InstName::Shl_S => instructions::emit_shl_s(ctx),
        InstName::Shl_V => instructions::emit_shl_v(ctx),
        InstName::Shll_V => instructions::emit_shll_v(ctx),
        InstName::Shrn_V => instructions::emit_shrn_v(ctx),
        InstName::Shsub_V => instructions::emit_shsub_v(ctx),
        InstName::Sli_S => instructions::emit_sli_s(ctx),
        InstName::Sli_V => instructions::emit_sli_v(ctx),
        InstName::Smaddl => instructions::emit_smaddl(ctx),
        InstName::Smax_V => instructions::emit_smax_v(ctx),
        InstName::Smaxp_V => instructions::emit_smaxp_v(ctx),
        InstName::Smaxv_V => instructions::emit_smaxv_v(ctx),
        InstName::Smin_V => instructions::emit_smin_v(ctx),
        InstName::Sminp_V => instructions::emit_sminp_v(ctx),
        InstName::Sminv_V => instructions::emit_sminv_v(ctx),
        InstName::Smlal_V => instructions::emit_smlal_v_simd(ctx),
        InstName::Smlal_Ve => instructions::emit_smlal_ve(ctx),
        InstName::Smlsl_V => instructions::emit_smlsl_v_simd(ctx),
        InstName::Smlsl_Ve => instructions::emit_smlsl_ve(ctx),
        InstName::Smov_S => instructions::emit_smov_s(ctx),
        InstName::Smsubl => instructions::emit_smsubl(ctx),
        InstName::Smulh => instructions::emit_smulh(ctx),
        InstName::Smull_V => instructions::emit_smull_v_simd(ctx),
        InstName::Smull_Ve => instructions::emit_smull_ve(ctx),
        InstName::Sqabs_S => instructions::emit_sqabs_s(ctx),
        InstName::Sqabs_V => instructions::emit_sqabs_v(ctx),
        InstName::Sqadd_S => instructions::emit_sqadd_s(ctx),
        InstName::Sqadd_V => instructions::emit_sqadd_v(ctx),
        InstName::Sqdmulh_S => instructions::emit_sqdmulh_s(ctx),
        InstName::Sqdmulh_V => instructions::emit_sqdmulh_v(ctx),
        InstName::Sqdmulh_Ve => instructions::emit_sqdmulh_ve(ctx),
        InstName::Sqneg_S => instructions::emit_sqneg_s(ctx),
        InstName::Sqneg_V => instructions::emit_sqneg_v(ctx),
        InstName::Sqrdmulh_S => instructions::emit_sqrdmulh_s(ctx),
        InstName::Sqrdmulh_V => instructions::emit_sqrdmulh_v(ctx),
        InstName::Sqrdmulh_Ve => instructions::emit_sqrdmulh_ve(ctx),
        InstName::Sqrshl_V => instructions::emit_sqrshl_v(ctx),
        InstName::Sqrshrn_S => instructions::emit_sqrshrn_s(ctx),
        InstName::Sqrshrn_V => instructions::emit_sqrshrn_v(ctx),
        InstName::Sqrshrun_S => instructions::emit_sqrshrun_s(ctx),
        InstName::Sqrshrun_V => instructions::emit_sqrshrun_v(ctx),
        InstName::Sqshl_V => instructions::emit_sqshl_v(ctx),
        InstName::Sqshl_Si => instructions::emit_sqshl_si(ctx),
        InstName::Sqshl_Vi => instructions::emit_sqshl_vi(ctx),
        InstName::Sqshrn_S => instructions::emit_sqshrn_s(ctx),
        InstName::Sqshrn_V => instructions::emit_sqshrn_v(ctx),
        InstName::Sqshrun_S => instructions::emit_sqshrun_s(ctx),
        InstName::Sqshrun_V => instructions::emit_sqshrun_v(ctx),
        InstName::Sqsub_S => instructions::emit_sqsub_s(ctx),
        InstName::Sqsub_V => instructions::emit_sqsub_v(ctx),
        InstName::Sqxtn_S => instructions::emit_sqxtn_s(ctx),
        InstName::Sqxtn_V => instructions::emit_sqxtn_v(ctx),
        InstName::Sqxtun_S => instructions::emit_sqxtun_s(ctx),
        InstName::Sqxtun_V => instructions::emit_sqxtun_v(ctx),
        InstName::Srhadd_V => instructions::emit_srhadd_v(ctx),
        InstName::Sri_S => instructions::emit_sri_s(ctx),
        InstName::Sri_V => instructions::emit_sri_v(ctx),
        InstName::Srshl_V => instructions::emit_srshl_v(ctx),
        InstName::Srshr_S => instructions::emit_srshr_s(ctx),
        InstName::Srshr_V => instructions::emit_srshr_v(ctx),
        InstName::Srsra_S => instructions::emit_srsra_s(ctx),
        InstName::Srsra_V => instructions::emit_srsra_v(ctx),
        InstName::Sshl_S => instructions::emit_sshl_s(ctx),
        InstName::Sshl_V => instructions::emit_sshl_v(ctx),
        InstName::Sshll_V => instructions::emit_sshll_v(ctx),
        InstName::Sshr_S => instructions::emit_sshr_s(ctx),
        InstName::Sshr_V => instructions::emit_sshr_v(ctx),
        InstName::Ssra_S => instructions::emit_ssra_s(ctx),
        InstName::Ssra_V => instructions::emit_ssra_v(ctx),
        InstName::Ssubl_V => instructions::emit_ssubl_v(ctx),
        InstName::Ssubw_V => instructions::emit_ssubw_v(ctx),
        InstName::St__Vms => instructions::emit_st_vms(ctx),
        InstName::St__Vss => instructions::emit_st_vss(ctx),
        InstName::Stlr => instructions::emit_stlr(ctx),
        InstName::Stlxp => instructions::emit_stlxp(ctx),
        InstName::Stlxr => instructions::emit_stlxr(ctx),
        InstName::Stp => instructions::emit_stp(ctx),
        InstName::Str => instructions::emit_str(ctx),
        InstName::Stxp => instructions::emit_stxp(ctx),
        InstName::Stxr => instructions::emit_stxr(ctx),
        InstName::Sub => instructions::emit_sub(ctx),
        InstName::Sub_S => instructions::emit_sub_s_simd(ctx),
        InstName::Sub_V => instructions::emit_sub_v_simd(ctx),
        InstName::Subhn_V => instructions::emit_subhn_v(ctx),
        InstName::Subs => instructions::emit_subs(ctx),
        InstName::Suqadd_S => instructions::emit_suqadd_s(ctx),
        InstName::Suqadd_V => instructions::emit_suqadd_v(ctx),
        InstName::Svc => instructions::emit_svc(ctx),
        InstName::Sys => instructions::emit_sys(ctx),
        InstName::Tbl_V => instructions::emit_tbl_v(ctx),
        InstName::Tbnz => instructions::emit_tbnz(ctx),
        InstName::Tbx_V => instructions::emit_tbx_v(ctx),
        InstName::Tbz => instructions::emit_tbz(ctx),
        InstName::Trn1_V => instructions::emit_trn1_v(ctx),
        InstName::Trn2_V => instructions::emit_trn2_v(ctx),
        InstName::Uaba_V => instructions::emit_uaba_v(ctx),
        InstName::Uabal_V => instructions::emit_uabal_v(ctx),
        InstName::Uabd_V => instructions::emit_uabd_v(ctx),
        InstName::Uabdl_V => instructions::emit_uabdl_v(ctx),
        InstName::Uadalp_V => instructions::emit_uadalp_v(ctx),
        InstName::Uaddl_V => instructions::emit_uaddl_v(ctx),
        InstName::Uaddlp_V => instructions::emit_uaddlp_v(ctx),
        InstName::Uaddlv_V => instructions::emit_uaddlv_v(ctx),
        InstName::Uaddw_V => instructions::emit_uaddw_v(ctx),
        InstName::Ubfm => instructions::emit_ubfm(ctx),
        InstName::Ucvtf_Gp => instructions::emit_ucvtf_gp(ctx),
        InstName::Ucvtf_Gp_Fixed => instructions::emit_ucvtf_gp_fixed(ctx),
        InstName::Ucvtf_S => instructions::emit_ucvtf_s(ctx),
        InstName::Ucvtf_V => instructions::emit_ucvtf_v(ctx),
        InstName::Ucvtf_V_Fixed => instructions::emit_ucvtf_v_fixed(ctx),
        InstName::Ucvtf_S_Fixed => instructions::emit_ucvtf_s_fixed(ctx),
        InstName::Uhadd_V => instructions::emit_uhadd_v(ctx),
        InstName::Uhsub_V => instructions::emit_uhsub_v(ctx),
        InstName::Udiv => instructions::emit_udiv(ctx),
        InstName::Umaddl => instructions::emit_umaddl(ctx),
        InstName::Umax_V => instructions::emit_umax_v(ctx),
        InstName::Umaxp_V => instructions::emit_umaxp_v(ctx),
        InstName::Umaxv_V => instructions::emit_umaxv_v(ctx),
        InstName::Umin_V => instructions::emit_umin_v(ctx),
        InstName::Uminp_V => instructions::emit_uminp_v(ctx),
        InstName::Uminv_V => instructions::emit_uminv_v(ctx),
        InstName::Umlal_V => instructions::emit_umlal_v_simd(ctx),
        InstName::Umlal_Ve => instructions::emit_umlal_ve(ctx),
        InstName::Umlsl_V => instructions::emit_umlsl_v_simd(ctx),
        InstName::Umlsl_Ve => instructions::emit_umlsl_ve(ctx),
        InstName::Umov_S => instructions::emit_umov_s(ctx),
        InstName::Umsubl => instructions::emit_umsubl(ctx),
        InstName::Umulh => instructions::emit_umulh(ctx),
        InstName::Umull_V => instructions::emit_umull_v_simd(ctx),
        InstName::Umull_Ve => instructions::emit_umull_ve(ctx),
        InstName::Und => instructions::emit_und(ctx),
        InstName::Uqadd_S => instructions::emit_uqadd_s(ctx),
        InstName::Uqadd_V => instructions::emit_uqadd_v(ctx),
        InstName::Uqrshl_V => instructions::emit_uqrshl_v(ctx),
        InstName::Uqrshrn_S => instructions::emit_uqrshrn_s(ctx),
        InstName::Uqrshrn_V => instructions::emit_uqrshrn_v(ctx),
        InstName::Uqshl_V => instructions::emit_uqshl_v(ctx),
        InstName::Uqshrn_S => instructions::emit_uqshrn_s(ctx),
        InstName::Uqshrn_V => instructions::emit_uqshrn_v(ctx),
        InstName::Uqsub_S => instructions::emit_uqsub_s(ctx),
        InstName::Uqsub_V => instructions::emit_uqsub_v(ctx),
        InstName::Uqxtn_S => instructions::emit_uqxtn_s(ctx),
        InstName::Uqxtn_V => instructions::emit_uqxtn_v(ctx),
        InstName::Urhadd_V => instructions::emit_urhadd_v(ctx),
        InstName::Urshl_V => instructions::emit_urshl_v(ctx),
        InstName::Urshr_S => instructions::emit_urshr_s(ctx),
        InstName::Urshr_V => instructions::emit_urshr_v(ctx),
        InstName::Ursra_S => instructions::emit_ursra_s(ctx),
        InstName::Ursra_V => instructions::emit_ursra_v(ctx),
        InstName::Ushl_S => instructions::emit_ushl_s(ctx),
        InstName::Ushl_V => instructions::emit_ushl_v(ctx),
        InstName::Ushll_V => instructions::emit_ushll_v(ctx),
        InstName::Ushr_S => instructions::emit_ushr_s(ctx),
        InstName::Ushr_V => instructions::emit_ushr_v(ctx),
        InstName::Usqadd_S => instructions::emit_usqadd_s(ctx),
        InstName::Usqadd_V => instructions::emit_usqadd_v(ctx),
        InstName::Usra_S => instructions::emit_usra_s(ctx),
        InstName::Usra_V => instructions::emit_usra_v(ctx),
        InstName::Usubl_V => instructions::emit_usubl_v(ctx),
        InstName::Usubw_V => instructions::emit_usubw_v(ctx),
        InstName::Uzp1_V => instructions::emit_uzp1_v(ctx),
        InstName::Uzp2_V => instructions::emit_uzp2_v(ctx),
        InstName::Xtn_V => instructions::emit_xtn_v(ctx),
        InstName::Zip1_V => instructions::emit_zip1_v(ctx),
        InstName::Zip2_V => instructions::emit_zip2_v(ctx),
        // Spin-wait hints.
        InstName::Wfe | InstName::Yield => instructions::emit_yield(ctx),
        // Architectural hints, barriers and prefetch: no-ops in the JIT,
        // matching C# `InstEmitSystem.Nop`.
        InstName::Csdb
        | InstName::Esb
        | InstName::Hint
        | InstName::Isb
        | InstName::Nop
        | InstName::Prfm
        | InstName::Sev
        | InstName::Sevl
        | InstName::Tsb
        | InstName::Wfi => {}
        // Every A64 instruction the `OpCodeTable::new_a64` decoder produces is
        // mapped above; the only names that reach here are the unported
        // AArch32/Thumb instructions (the `AArch64` scalar-FP and SIMD coverage
        // is complete -- the Switch's Cortex-A57 is ARMv8.0, so the ARMv8.1+ ops
        // are neither decoded nor needed). Representative coverage across the
        // scalar-FP / SIMD families is guarded by
        // `representative_a64_simd_fp_ops_dispatch`.
        _ => return Err(EmitError::Unsupported(name)),
    }
    Ok(())
}

/// Emit the IR for the `AArch32`/Thumb opcode currently set in `ctx.curr_op`
/// using the exact [`Arm32Emitter`] handler selected by [`OpCodeTableArm32`].
///
/// [`Arm32Emitter`]: crate::decoders::Arm32Emitter
/// [`OpCodeTableArm32`]: crate::decoders::OpCodeTableArm32
#[allow(clippy::too_many_lines)]
pub fn emit_a32_instruction(ctx: &mut ArmEmitterContext, emitter: crate::decoders::Arm32Emitter) {
    use crate::decoders::Arm32Emitter;
    match emitter {
        Arm32Emitter::Und => instructions::emit_und(ctx),
        Arm32Emitter::Adc => instructions::a32::emit_adc_32(ctx),
        Arm32Emitter::Add => instructions::a32::emit_add_32(ctx),
        Arm32Emitter::Adr => instructions::a32::emit_adr_32(ctx),
        Arm32Emitter::AesdV => instructions::a32::emit_aesd_v(ctx),
        Arm32Emitter::AeseV => instructions::a32::emit_aese_v(ctx),
        Arm32Emitter::AesimcV => instructions::a32::emit_aesimc_v(ctx),
        Arm32Emitter::AesmcV => instructions::a32::emit_aesmc_v(ctx),
        Arm32Emitter::And => instructions::a32::emit_and_32(ctx),
        Arm32Emitter::B => instructions::a32::emit_b_32(ctx),
        Arm32Emitter::Bfc => instructions::a32::emit_bfc_32(ctx),
        Arm32Emitter::Bfi => instructions::a32::emit_bfi_32(ctx),
        Arm32Emitter::Bic => instructions::a32::emit_bic_32(ctx),
        Arm32Emitter::Bl => instructions::a32::emit_bl_32(ctx),
        Arm32Emitter::Blx => instructions::a32::emit_blx_32(ctx),
        Arm32Emitter::Blxr => instructions::a32::emit_blxr_32(ctx),
        Arm32Emitter::Bx => instructions::a32::emit_bx_32(ctx),
        Arm32Emitter::Cbnz => instructions::a32::emit_cbnz_32(ctx),
        Arm32Emitter::Cbz => instructions::a32::emit_cbz_32(ctx),
        Arm32Emitter::Clrex => instructions::a32::emit_clrex_32(ctx),
        Arm32Emitter::Clz => instructions::a32::emit_clz_32(ctx),
        Arm32Emitter::Cmn => instructions::a32::emit_cmn_32(ctx),
        Arm32Emitter::Cmp => instructions::a32::emit_cmp_32(ctx),
        Arm32Emitter::Crc32b => instructions::a32::emit_crc32b_32(ctx),
        Arm32Emitter::Crc32cb => instructions::a32::emit_crc32cb_32(ctx),
        Arm32Emitter::Crc32ch => instructions::a32::emit_crc32ch_32(ctx),
        Arm32Emitter::Crc32cw => instructions::a32::emit_crc32cw_32(ctx),
        Arm32Emitter::Crc32h => instructions::a32::emit_crc32h_32(ctx),
        Arm32Emitter::Crc32w => instructions::a32::emit_crc32w_32(ctx),
        Arm32Emitter::Csdb => instructions::a32::emit_csdb_32(ctx),
        Arm32Emitter::Dmb => instructions::a32::emit_dmb_32(ctx),
        Arm32Emitter::Dsb => instructions::a32::emit_dsb_32(ctx),
        Arm32Emitter::Eor => instructions::a32::emit_eor_32(ctx),
        Arm32Emitter::It => instructions::a32::emit_it_32(ctx),
        Arm32Emitter::Lda => instructions::a32::emit_lda(ctx),
        Arm32Emitter::Ldab => instructions::a32::emit_ldab(ctx),
        Arm32Emitter::Ldaex => instructions::a32::emit_ldaex(ctx),
        Arm32Emitter::Ldaexb => instructions::a32::emit_ldaexb(ctx),
        Arm32Emitter::Ldaexd => instructions::a32::emit_ldaexd(ctx),
        Arm32Emitter::Ldaexh => instructions::a32::emit_ldaexh(ctx),
        Arm32Emitter::Ldah => instructions::a32::emit_ldah(ctx),
        Arm32Emitter::Ldm => instructions::a32::emit_ldm(ctx),
        Arm32Emitter::Ldr => instructions::a32::emit_ldr_32(ctx),
        Arm32Emitter::Ldrb => instructions::a32::emit_ldrb_32(ctx),
        Arm32Emitter::Ldrd => instructions::a32::emit_ldrd_32(ctx),
        Arm32Emitter::Ldrex => instructions::a32::emit_ldrex(ctx),
        Arm32Emitter::Ldrexb => instructions::a32::emit_ldrexb(ctx),
        Arm32Emitter::Ldrexd => instructions::a32::emit_ldrexd(ctx),
        Arm32Emitter::Ldrexh => instructions::a32::emit_ldrexh(ctx),
        Arm32Emitter::Ldrh => instructions::a32::emit_ldrh_32(ctx),
        Arm32Emitter::Ldrsb => instructions::a32::emit_ldrsb_32(ctx),
        Arm32Emitter::Ldrsh => instructions::a32::emit_ldrsh_32(ctx),
        Arm32Emitter::Mcr => instructions::a32::emit_mcr(ctx),
        Arm32Emitter::Mla => instructions::a32::emit_mla_32(ctx),
        Arm32Emitter::Mls => instructions::a32::emit_mls_32(ctx),
        Arm32Emitter::Mov => instructions::a32::emit_mov_32(ctx),
        Arm32Emitter::Movt => instructions::a32::emit_movt_32(ctx),
        Arm32Emitter::Mrc => instructions::a32::emit_mrc(ctx),
        Arm32Emitter::Mrrc => instructions::a32::emit_mrrc(ctx),
        Arm32Emitter::Mrs => instructions::a32::emit_mrs_32(ctx),
        Arm32Emitter::Msr => instructions::a32::emit_msr_32(ctx),
        Arm32Emitter::Mul => instructions::a32::emit_mul_32(ctx),
        Arm32Emitter::Mvn => instructions::a32::emit_mvn_32(ctx),
        Arm32Emitter::Nop => instructions::a32::emit_nop_32(ctx),
        Arm32Emitter::Orn => instructions::a32::emit_orn_32(ctx),
        Arm32Emitter::Orr => instructions::a32::emit_orr_32(ctx),
        Arm32Emitter::Pkh => instructions::a32::emit_pkh_32(ctx),
        Arm32Emitter::Qadd16 => instructions::a32::emit_qadd16_32(ctx),
        Arm32Emitter::Rbit => instructions::a32::emit_rbit_32(ctx),
        Arm32Emitter::Rev => instructions::a32::emit_rev_32(ctx),
        Arm32Emitter::Rev16 => instructions::a32::emit_rev16_32(ctx),
        Arm32Emitter::Revsh => instructions::a32::emit_revsh_32(ctx),
        Arm32Emitter::Rsb => instructions::a32::emit_rsb_32(ctx),
        Arm32Emitter::Rsc => instructions::a32::emit_rsc_32(ctx),
        Arm32Emitter::Sadd8 => instructions::a32::emit_sadd8_32(ctx),
        Arm32Emitter::Sbc => instructions::a32::emit_sbc_32(ctx),
        Arm32Emitter::Sbfx => instructions::a32::emit_sbfx_32(ctx),
        Arm32Emitter::Sdiv => instructions::a32::emit_sdiv_32(ctx),
        Arm32Emitter::Sel => instructions::a32::emit_sel_32(ctx),
        Arm32Emitter::Sha256h2V => instructions::a32::emit_sha256h2_v(ctx),
        Arm32Emitter::Sha256hV => instructions::a32::emit_sha256h_v(ctx),
        Arm32Emitter::Sha256su0V => instructions::a32::emit_sha256su0_v(ctx),
        Arm32Emitter::Sha256su1V => instructions::a32::emit_sha256su1_v(ctx),
        Arm32Emitter::Shadd8 => instructions::a32::emit_shadd8_32(ctx),
        Arm32Emitter::Shsub8 => instructions::a32::emit_shsub8_32(ctx),
        Arm32Emitter::SmlaHh => instructions::a32::emit_smla_hh_32(ctx),
        Arm32Emitter::Smlal => instructions::a32::emit_smlal_32(ctx),
        Arm32Emitter::SmlalHh => instructions::a32::emit_smlal_hh_32(ctx),
        Arm32Emitter::SmlawH => instructions::a32::emit_smlaw_h_32(ctx),
        Arm32Emitter::Smmla => instructions::a32::emit_smmla_32(ctx),
        Arm32Emitter::Smmls => instructions::a32::emit_smmls_32(ctx),
        Arm32Emitter::SmulHh => instructions::a32::emit_smul_hh_32(ctx),
        Arm32Emitter::Smull => instructions::a32::emit_smull_32(ctx),
        Arm32Emitter::SmulwH => instructions::a32::emit_smulw_h_32(ctx),
        Arm32Emitter::Ssat => instructions::a32::emit_ssat_32(ctx),
        Arm32Emitter::Ssat16 => instructions::a32::emit_ssat16_32(ctx),
        Arm32Emitter::Ssub8 => instructions::a32::emit_ssub8_32(ctx),
        Arm32Emitter::Stl => instructions::a32::emit_stl(ctx),
        Arm32Emitter::Stlb => instructions::a32::emit_stlb(ctx),
        Arm32Emitter::Stlex => instructions::a32::emit_stlex(ctx),
        Arm32Emitter::Stlexb => instructions::a32::emit_stlexb(ctx),
        Arm32Emitter::Stlexd => instructions::a32::emit_stlexd(ctx),
        Arm32Emitter::Stlexh => instructions::a32::emit_stlexh(ctx),
        Arm32Emitter::Stlh => instructions::a32::emit_stlh(ctx),
        Arm32Emitter::Stm => instructions::a32::emit_stm(ctx),
        Arm32Emitter::Str => instructions::a32::emit_str_32(ctx),
        Arm32Emitter::Strb => instructions::a32::emit_strb_32(ctx),
        Arm32Emitter::Strd => instructions::a32::emit_strd_32(ctx),
        Arm32Emitter::Strex => instructions::a32::emit_strex(ctx),
        Arm32Emitter::Strexb => instructions::a32::emit_strexb(ctx),
        Arm32Emitter::Strexd => instructions::a32::emit_strexd(ctx),
        Arm32Emitter::Strexh => instructions::a32::emit_strexh(ctx),
        Arm32Emitter::Strh => instructions::a32::emit_strh_32(ctx),
        Arm32Emitter::Sub => instructions::a32::emit_sub_32(ctx),
        Arm32Emitter::Svc => instructions::a32::emit_svc_32(ctx),
        Arm32Emitter::Sxtb => instructions::a32::emit_sxtb_32(ctx),
        Arm32Emitter::Sxtb16 => instructions::a32::emit_sxtb16_32(ctx),
        Arm32Emitter::Sxth => instructions::a32::emit_sxth_32(ctx),
        Arm32Emitter::Tbb => instructions::a32::emit_tbb_32(ctx),
        Arm32Emitter::Tbh => instructions::a32::emit_tbh_32(ctx),
        Arm32Emitter::Teq => instructions::a32::emit_teq_32(ctx),
        Arm32Emitter::Trap => instructions::a32::emit_trap_32(ctx),
        Arm32Emitter::Tst => instructions::a32::emit_tst_32(ctx),
        Arm32Emitter::Uadd8 => instructions::a32::emit_uadd8_32(ctx),
        Arm32Emitter::Ubfx => instructions::a32::emit_ubfx_32(ctx),
        Arm32Emitter::Udiv => instructions::a32::emit_udiv_32(ctx),
        Arm32Emitter::Uhadd8 => instructions::a32::emit_uhadd8_32(ctx),
        Arm32Emitter::Uhsub8 => instructions::a32::emit_uhsub8_32(ctx),
        Arm32Emitter::Umaal => instructions::a32::emit_umaal_32(ctx),
        Arm32Emitter::Umlal => instructions::a32::emit_umlal_32(ctx),
        Arm32Emitter::Umull => instructions::a32::emit_umull_32(ctx),
        Arm32Emitter::Uqadd16 => instructions::a32::emit_uqadd16_32(ctx),
        Arm32Emitter::Uqadd8 => instructions::a32::emit_uqadd8_32(ctx),
        Arm32Emitter::Uqsub16 => instructions::a32::emit_uqsub16_32(ctx),
        Arm32Emitter::Uqsub8 => instructions::a32::emit_uqsub8_32(ctx),
        Arm32Emitter::Usat => instructions::a32::emit_usat_32(ctx),
        Arm32Emitter::Usat16 => instructions::a32::emit_usat16_32(ctx),
        Arm32Emitter::Usub8 => instructions::a32::emit_usub8_32(ctx),
        Arm32Emitter::Uxtb => instructions::a32::emit_uxtb_32(ctx),
        Arm32Emitter::Uxtb16 => instructions::a32::emit_uxtb16_32(ctx),
        Arm32Emitter::Uxth => instructions::a32::emit_uxth_32(ctx),
        Arm32Emitter::VabdI => instructions::a32::emit_vabd_i(ctx),
        Arm32Emitter::VabdlI => instructions::a32::emit_vabdl_i(ctx),
        Arm32Emitter::VabsS => instructions::a32::emit_vabs_s(ctx),
        Arm32Emitter::VabsV => instructions::a32::emit_vabs_v(ctx),
        Arm32Emitter::VaddI => instructions::a32::emit_vadd_i(ctx),
        Arm32Emitter::VaddS => instructions::a32::emit_vadd_s(ctx),
        Arm32Emitter::VaddV => instructions::a32::emit_vadd_v(ctx),
        Arm32Emitter::VaddlI => instructions::a32::emit_vaddl_i(ctx),
        Arm32Emitter::VaddwI => instructions::a32::emit_vaddw_i(ctx),
        Arm32Emitter::VandI => instructions::a32::emit_vand_i(ctx),
        Arm32Emitter::VbicI => instructions::a32::emit_vbic_i(ctx),
        Arm32Emitter::VbicIi => instructions::a32::emit_vbic_ii(ctx),
        Arm32Emitter::Vbif => instructions::a32::emit_vbif(ctx),
        Arm32Emitter::Vbit => instructions::a32::emit_vbit(ctx),
        Arm32Emitter::Vbsl => instructions::a32::emit_vbsl(ctx),
        Arm32Emitter::VceqI => instructions::a32::emit_vceq_i(ctx),
        Arm32Emitter::VceqV => instructions::a32::emit_vceq_v(ctx),
        Arm32Emitter::VceqZ => instructions::a32::emit_vceq_z(ctx),
        Arm32Emitter::VcgeI => instructions::a32::emit_vcge_i(ctx),
        Arm32Emitter::VcgeV => instructions::a32::emit_vcge_v(ctx),
        Arm32Emitter::VcgeZ => instructions::a32::emit_vcge_z(ctx),
        Arm32Emitter::VcgtI => instructions::a32::emit_vcgt_i(ctx),
        Arm32Emitter::VcgtV => instructions::a32::emit_vcgt_v(ctx),
        Arm32Emitter::VcgtZ => instructions::a32::emit_vcgt_z(ctx),
        Arm32Emitter::VcleZ => instructions::a32::emit_vcle_z(ctx),
        Arm32Emitter::VcltZ => instructions::a32::emit_vclt_z(ctx),
        Arm32Emitter::Vcmp => instructions::a32::emit_vcmp(ctx),
        Arm32Emitter::Vcmpe => instructions::a32::emit_vcmpe(ctx),
        Arm32Emitter::Vcnt => instructions::a32::emit_vcnt(ctx),
        Arm32Emitter::VcvtFd => instructions::a32::emit_vcvt_fd(ctx),
        Arm32Emitter::VcvtFi => instructions::a32::emit_vcvt_fi(ctx),
        Arm32Emitter::VcvtRm => instructions::a32::emit_vcvt_rm(ctx),
        Arm32Emitter::VcvtTb => instructions::a32::emit_vcvt_tb(ctx),
        Arm32Emitter::VcvtV => instructions::a32::emit_vcvt_v(ctx),
        Arm32Emitter::VcvtVFixed => instructions::a32::emit_vcvt_v_fixed(ctx),
        Arm32Emitter::VdivS => instructions::a32::emit_vdiv_s(ctx),
        Arm32Emitter::Vdup => instructions::a32::emit_vdup(ctx),
        Arm32Emitter::Vdup1 => instructions::a32::emit_vdup_1(ctx),
        Arm32Emitter::VeorI => instructions::a32::emit_veor_i(ctx),
        Arm32Emitter::Vext => instructions::a32::emit_vext(ctx),
        Arm32Emitter::VfmaS => instructions::a32::emit_vfma_s(ctx),
        Arm32Emitter::VfmaV => instructions::a32::emit_vfma_v(ctx),
        Arm32Emitter::VfmsS => instructions::a32::emit_vfms_s(ctx),
        Arm32Emitter::VfmsV => instructions::a32::emit_vfms_v(ctx),
        Arm32Emitter::VfnmaS => instructions::a32::emit_vfnma_s(ctx),
        Arm32Emitter::VfnmsS => instructions::a32::emit_vfnms_s(ctx),
        Arm32Emitter::Vhadd => instructions::a32::emit_vhadd(ctx),
        Arm32Emitter::Vld1 => instructions::a32::emit_vld1(ctx),
        Arm32Emitter::Vld2 => instructions::a32::emit_vld2(ctx),
        Arm32Emitter::Vld3 => instructions::a32::emit_vld3(ctx),
        Arm32Emitter::Vld4 => instructions::a32::emit_vld4(ctx),
        Arm32Emitter::Vldm => instructions::a32::emit_vldm(ctx),
        Arm32Emitter::Vldr => instructions::a32::emit_vldr(ctx),
        Arm32Emitter::VmaxI => instructions::a32::emit_vmax_i(ctx),
        Arm32Emitter::VmaxV => instructions::a32::emit_vmax_v(ctx),
        Arm32Emitter::VmaxnmS => instructions::a32::emit_vmaxnm_s(ctx),
        Arm32Emitter::VmaxnmV => instructions::a32::emit_vmaxnm_v(ctx),
        Arm32Emitter::VminI => instructions::a32::emit_vmin_i(ctx),
        Arm32Emitter::VminV => instructions::a32::emit_vmin_v(ctx),
        Arm32Emitter::VminnmS => instructions::a32::emit_vminnm_s(ctx),
        Arm32Emitter::VminnmV => instructions::a32::emit_vminnm_v(ctx),
        Arm32Emitter::Vmla1 => instructions::a32::emit_vmla_1(ctx),
        Arm32Emitter::VmlaI => instructions::a32::emit_vmla_i(ctx),
        Arm32Emitter::VmlaS => instructions::a32::emit_vmla_s(ctx),
        Arm32Emitter::VmlaV => instructions::a32::emit_vmla_v(ctx),
        Arm32Emitter::VmlalI => instructions::a32::emit_vmlal_i(ctx),
        Arm32Emitter::Vmls1 => instructions::a32::emit_vmls_1(ctx),
        Arm32Emitter::VmlsI => instructions::a32::emit_vmls_i(ctx),
        Arm32Emitter::VmlsS => instructions::a32::emit_vmls_s(ctx),
        Arm32Emitter::VmlsV => instructions::a32::emit_vmls_v(ctx),
        Arm32Emitter::VmlslI => instructions::a32::emit_vmlsl_i(ctx),
        Arm32Emitter::VmovG1 => instructions::a32::emit_vmov_g1(ctx),
        Arm32Emitter::VmovG2 => instructions::a32::emit_vmov_g2(ctx),
        Arm32Emitter::VmovGd => instructions::a32::emit_vmov_gd(ctx),
        Arm32Emitter::VmovGs => instructions::a32::emit_vmov_gs(ctx),
        Arm32Emitter::VmovI => instructions::a32::emit_vmov_i(ctx),
        Arm32Emitter::VmovS => instructions::a32::emit_vmov_s(ctx),
        Arm32Emitter::Vmovl => instructions::a32::emit_vmovl(ctx),
        Arm32Emitter::Vmovn => instructions::a32::emit_vmovn(ctx),
        Arm32Emitter::Vmrs => instructions::a32::emit_vmrs(ctx),
        Arm32Emitter::Vmsr => instructions::a32::emit_vmsr(ctx),
        Arm32Emitter::Vmul1 => instructions::a32::emit_vmul_1(ctx),
        Arm32Emitter::VmulI => instructions::a32::emit_vmul_i(ctx),
        Arm32Emitter::VmulS => instructions::a32::emit_vmul_s(ctx),
        Arm32Emitter::VmulV => instructions::a32::emit_vmul_v(ctx),
        Arm32Emitter::Vmull1 => instructions::a32::emit_vmull_1(ctx),
        Arm32Emitter::VmullI => instructions::a32::emit_vmull_i(ctx),
        Arm32Emitter::VmvnI => instructions::a32::emit_vmvn_i(ctx),
        Arm32Emitter::VmvnIi => instructions::a32::emit_vmvn_ii(ctx),
        Arm32Emitter::VnegS => instructions::a32::emit_vneg_s(ctx),
        Arm32Emitter::VnegV => instructions::a32::emit_vneg_v(ctx),
        Arm32Emitter::VnmlaS => instructions::a32::emit_vnmla_s(ctx),
        Arm32Emitter::VnmlsS => instructions::a32::emit_vnmls_s(ctx),
        Arm32Emitter::VnmulS => instructions::a32::emit_vnmul_s(ctx),
        Arm32Emitter::VornI => instructions::a32::emit_vorn_i(ctx),
        Arm32Emitter::VorrI => instructions::a32::emit_vorr_i(ctx),
        Arm32Emitter::VorrIi => instructions::a32::emit_vorr_ii(ctx),
        Arm32Emitter::Vpadal => instructions::a32::emit_vpadal(ctx),
        Arm32Emitter::VpaddI => instructions::a32::emit_vpadd_i(ctx),
        Arm32Emitter::VpaddV => instructions::a32::emit_vpadd_v(ctx),
        Arm32Emitter::Vpaddl => instructions::a32::emit_vpaddl(ctx),
        Arm32Emitter::VpmaxI => instructions::a32::emit_vpmax_i(ctx),
        Arm32Emitter::VpmaxV => instructions::a32::emit_vpmax_v(ctx),
        Arm32Emitter::VpminI => instructions::a32::emit_vpmin_i(ctx),
        Arm32Emitter::VpminV => instructions::a32::emit_vpmin_v(ctx),
        Arm32Emitter::Vqadd => instructions::a32::emit_vqadd(ctx),
        Arm32Emitter::Vqdmulh => instructions::a32::emit_vqdmulh(ctx),
        Arm32Emitter::Vqmovn => instructions::a32::emit_vqmovn(ctx),
        Arm32Emitter::Vqmovun => instructions::a32::emit_vqmovun(ctx),
        Arm32Emitter::Vqrdmulh => instructions::a32::emit_vqrdmulh(ctx),
        Arm32Emitter::Vqrshrn => instructions::a32::emit_vqrshrn(ctx),
        Arm32Emitter::Vqrshrun => instructions::a32::emit_vqrshrun(ctx),
        Arm32Emitter::Vqshrn => instructions::a32::emit_vqshrn(ctx),
        Arm32Emitter::Vqshrun => instructions::a32::emit_vqshrun(ctx),
        Arm32Emitter::Vqsub => instructions::a32::emit_vqsub(ctx),
        Arm32Emitter::Vrecpe => instructions::a32::emit_vrecpe(ctx),
        Arm32Emitter::Vrecps => instructions::a32::emit_vrecps(ctx),
        Arm32Emitter::Vrev => instructions::a32::emit_vrev(ctx),
        Arm32Emitter::Vrhadd => instructions::a32::emit_vrhadd(ctx),
        Arm32Emitter::VrintRm => instructions::a32::emit_vrint_rm(ctx),
        Arm32Emitter::VrintZ => instructions::a32::emit_vrint_z(ctx),
        Arm32Emitter::VrintaV => instructions::a32::emit_vrinta_v(ctx),
        Arm32Emitter::VrintmV => instructions::a32::emit_vrintm_v(ctx),
        Arm32Emitter::VrintnV => instructions::a32::emit_vrintn_v(ctx),
        Arm32Emitter::VrintpV => instructions::a32::emit_vrintp_v(ctx),
        Arm32Emitter::VrintrS => instructions::a32::emit_vrintr_s(ctx),
        Arm32Emitter::VrintxS => instructions::a32::emit_vrintx_s(ctx),
        Arm32Emitter::Vrshr => instructions::a32::emit_vrshr(ctx),
        Arm32Emitter::Vrshrn => instructions::a32::emit_vrshrn(ctx),
        Arm32Emitter::Vrsqrte => instructions::a32::emit_vrsqrte(ctx),
        Arm32Emitter::Vrsqrts => instructions::a32::emit_vrsqrts(ctx),
        Arm32Emitter::Vrsra => instructions::a32::emit_vrsra(ctx),
        Arm32Emitter::Vsel => instructions::a32::emit_vsel(ctx),
        Arm32Emitter::Vshl => instructions::a32::emit_vshl(ctx),
        Arm32Emitter::VshlI => instructions::a32::emit_vshl_i(ctx),
        Arm32Emitter::Vshll => instructions::a32::emit_vshll(ctx),
        Arm32Emitter::Vshll2 => instructions::a32::emit_vshll2(ctx),
        Arm32Emitter::Vshr => instructions::a32::emit_vshr(ctx),
        Arm32Emitter::Vshrn => instructions::a32::emit_vshrn(ctx),
        Arm32Emitter::VsliI => instructions::a32::emit_vsli_i(ctx),
        Arm32Emitter::VsqrtS => instructions::a32::emit_vsqrt_s(ctx),
        Arm32Emitter::Vsra => instructions::a32::emit_vsra(ctx),
        Arm32Emitter::Vst1 => instructions::a32::emit_vst1(ctx),
        Arm32Emitter::Vst2 => instructions::a32::emit_vst2(ctx),
        Arm32Emitter::Vst3 => instructions::a32::emit_vst3(ctx),
        Arm32Emitter::Vst4 => instructions::a32::emit_vst4(ctx),
        Arm32Emitter::Vstm => instructions::a32::emit_vstm(ctx),
        Arm32Emitter::Vstr => instructions::a32::emit_vstr(ctx),
        Arm32Emitter::VsubI => instructions::a32::emit_vsub_i(ctx),
        Arm32Emitter::VsubS => instructions::a32::emit_vsub_s(ctx),
        Arm32Emitter::VsubV => instructions::a32::emit_vsub_v(ctx),
        Arm32Emitter::VsublI => instructions::a32::emit_vsubl_i(ctx),
        Arm32Emitter::VsubwI => instructions::a32::emit_vsubw_i(ctx),
        Arm32Emitter::Vswp => instructions::a32::emit_vswp(ctx),
        Arm32Emitter::Vtbl => instructions::a32::emit_vtbl(ctx),
        Arm32Emitter::Vtrn => instructions::a32::emit_vtrn(ctx),
        Arm32Emitter::Vtst => instructions::a32::emit_vtst(ctx),
        Arm32Emitter::Vuzp => instructions::a32::emit_vuzp(ctx),
        Arm32Emitter::Vzip => instructions::a32::emit_vzip(ctx),
        Arm32Emitter::Yield => instructions::emit_yield(ctx),
    }
}

#[cfg(test)]
mod tests {
    use super::{EmitError, emit_instruction};
    use crate::decoders::OpCodeTable;
    use crate::state::Aarch32Mode;
    use crate::translation::{ArmEmitterContext, CurrOp};

    /// Decode one A64 word and emit it into a fresh context.
    fn emit_word(word: u32) -> (ArmEmitterContext, Result<(), EmitError>) {
        let table = OpCodeTable::new_a64();
        let op = table.decode(0x1000, word);
        let mut ctx = ArmEmitterContext::new(0x1000, true, false, Aarch32Mode::User, false);
        ctx.curr_op = Some(CurrOp::A64(op));
        let r = emit_instruction(&mut ctx);
        (ctx, r)
    }

    #[test]
    fn a32_und_emits_without_panicking() {
        use crate::decoders::{Arm32Emitter, InstName, OpCode32, OpCode32Base};
        let mut ctx = ArmEmitterContext::new(0x1000, false, false, Aarch32Mode::User, false);
        ctx.curr_op = Some(CurrOp::A32(OpCode32::Base(OpCode32Base {
            address: 0x1000,
            raw_op_code: 0xE7F0_00F0,
            is_thumb: false,
            cond: crate::decoders::Condition::Al,
            inst_name: InstName::Und,
        })));
        super::emit_a32_instruction(&mut ctx, Arm32Emitter::Und);
    }

    #[test]
    fn dispatches_add_immediate() {
        // ADD X0, X1, #1
        let (ctx, r) = emit_word(0x9100_0420);
        assert!(r.is_ok());
        // The emitter appended at least one IR operation.
        assert!(ctx.ctx.operation_count() > 0);
    }

    #[test]
    fn dispatches_movz() {
        // MOVZ X0, #0x1234
        let (_ctx, r) = emit_word(0xD282_4680);
        assert!(r.is_ok());
    }

    #[test]
    fn dispatches_fp_fused_multiply_add() {
        // FMADD/FMSUB/FNMADD/FNMSUB (scalar) are `OpCodeSimdReg`-class; their
        // emitters read the SIMD Rd/Rn/Rm/Ra fields. A wrong (integer `OpCodeMul`)
        // factory made `op.simd_rd()` panic during translation. Each must now
        // translate without panicking. `0x1f030821` = `FMADD S0, S1, S3, S2`.
        for word in [0x1f03_0821_u32, 0x1f03_8821, 0x1f23_0821, 0x1f23_8821] {
            let (ctx, r) = emit_word(word);
            assert!(r.is_ok(), "FMADD-family {word:#010x} should translate");
            assert!(ctx.ctx.operation_count() > 0);
        }
    }

    #[test]
    fn nop_is_a_noop_but_succeeds() {
        // NOP -- recognised, emits nothing, returns Ok.
        let (_ctx, r) = emit_word(0xD503_201F);
        assert!(r.is_ok());
    }

    #[test]
    fn spin_wait_hints_call_the_host_pause() {
        use crate::decoders::{AArch32Inst, Arm32Emitter, OpCodeTableArm32};
        use crate::instructions::native_interface::spin_loop_hint;
        use crate::intermediate_repr::Instruction;

        let calls_pause = |ctx: ArmEmitterContext| {
            let cfg = ctx.ctx.into_control_flow_graph();
            let op = cfg.operation(cfg.block(cfg.entry()).operations_last);
            let pause = spin_loop_hint as *const () as usize as u64;
            op.instruction == Instruction::Call && cfg.operand(op.get_source(0)).value == pause
        };
        // YIELD and WFE.
        for word in [0xD503_203F, 0xD503_205F] {
            let (ctx, r) = emit_word(word);
            assert!(r.is_ok());
            assert!(calls_pause(ctx), "{word:#010x}");
        }

        // YIELD and WFE again, as A32, T16 and T32.
        let table = OpCodeTableArm32::new();
        let a32 = [0xE320_F001, 0xE320_F002].map(|word| table.decode_a32_with_emitter(0, word));
        let thumb = [0xBF10, 0xBF20, 0x8001_F3AF, 0x8002_F3AF]
            .map(|word| table.decode_thumb_with_emitter(0, word));
        for (inst, emitter) in a32.into_iter().chain(thumb) {
            assert_eq!(emitter, Arm32Emitter::Yield, "{inst:?}");
            let mut ctx = ArmEmitterContext::new(0, false, false, Aarch32Mode::User, false);
            ctx.curr_op = Some(match inst {
                AArch32Inst::A32(op) => CurrOp::A32(op),
                AArch32Inst::T16(op) => CurrOp::T16(op),
                AArch32Inst::T32(op) => CurrOp::T32(op),
                AArch32Inst::Simd(_) => unreachable!("a hint is not a SIMD instruction"),
            });
            super::emit_a32_instruction(&mut ctx, emitter);
            assert!(calls_pause(ctx));
        }
    }

    #[test]
    fn dispatches_fcmp() {
        // FCMP S0, S1 -- scalar-FP compare; now sets NZCV via the native helper.
        let (ctx, r) = emit_word(0x1E21_2000);
        assert!(r.is_ok());
        assert!(ctx.ctx.operation_count() > 0);
    }

    #[test]
    fn dispatches_fmov_si() {
        // FMOV S0, #1.0 -- scalar-FP immediate move; loads the expanded imm8.
        let (ctx, r) = emit_word(0x1E2E_1000);
        assert!(r.is_ok());
        assert!(ctx.ctx.operation_count() > 0);
    }

    #[test]
    fn dispatches_fcsel_s() {
        // FCSEL S0, S1, S2, EQ -- scalar-FP conditional select; now emits a
        // ConditionalSelect on the lane-0 scalars.
        let (ctx, r) = emit_word(0x1E22_0C20);
        assert!(r.is_ok());
        assert!(ctx.ctx.operation_count() > 0);
    }

    #[test]
    fn dispatches_facge_v_fp_compare() {
        // FACGE V0.4S, V1.4S, V2.4S -- a vector-FP absolute compare. Now
        // implemented (was previously an Unsupported fall-through); confirm it
        // lowers to operations rather than erroring.
        let (ctx, r) = emit_word(0x6E22_EC20);
        assert!(r.is_ok());
        assert!(ctx.ctx.operation_count() > 0);
    }

    #[test]
    fn representative_a64_simd_fp_ops_dispatch() {
        // A representative encoding from each scalar-FP / SIMD family the JIT
        // must cover (including the SoftFloat-backed FMULX / FRECPE / FRECPX /
        // FRSQRTE ops and FP fused-multiply / divide / compare / select). Each
        // must decode to a real A64 instruction (not `Undefined`) and dispatch
        // to an emitter (not `Unsupported`) -- a regression guard for the claim
        // that the A64 SIMD/FP coverage is complete. Every encoding here is one
        // already decode-asserted by a passing `jit_vs_unicorn` or dispatch test.
        use crate::decoders::{InstName, OpCodeTable};
        let table = OpCodeTable::new_a64();
        let cases: &[(u32, &str)] = &[
            (0x1f03_0821, "FMADD S0,S1,S3,S2"),
            (0x1e22_1820, "FDIV S0,S1,S2"),
            (0x1e21_2000, "FCMP S0,S1"),
            (0x1e2e_1000, "FMOV S0,#1.0"),
            (0x1e22_0c20, "FCSEL S0,S1,S2,EQ"),
            (0x6e22_ec20, "FACGE V0.4S,V1.4S,V2.4S"),
            (0x5e22_dc20, "FMULX S0,S1,S2"),
            (0x4e22_dc20, "FMULX V0.4S,V1.4S,V2.4S"),
            (0x5ee1_d820, "FRECPE D0,D1"),
            (0x5ea1_f820, "FRECPX S0,S1"),
            (0x7ee1_d820, "FRSQRTE D0,D1"),
        ];
        for &(word, label) in cases {
            let name = table.decode(0x1000, word).inst_name();
            assert_ne!(
                name,
                InstName::Und,
                "{label} ({word:#010x}) did not decode (got Und)"
            );
            let (ctx, r) = emit_word(word);
            assert!(r.is_ok(), "{label} ({word:#010x}) must dispatch, got {r:?}");
            assert!(
                ctx.ctx.operation_count() > 0,
                "{label} ({word:#010x}) dispatched but emitted no IR"
            );
        }
    }
}
