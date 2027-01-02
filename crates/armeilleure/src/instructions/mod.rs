// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! ARM instruction emitters.
//!
//! Each emitter takes an `&mut ArmEmitterContext` and appends IR operations
//! that implement a specific ARM instruction (or family of instructions).
//!
//! This module mirrors the C# `ARMeilleure.Instructions` namespace.

pub(crate) mod arm_fp_mode;
pub(crate) mod crypto_helper;
mod inst_emit_alu;
mod inst_emit_alu32;
mod inst_emit_alu_helper;
mod inst_emit_bfm;
mod inst_emit_ccmp;
mod inst_emit_csel;
mod inst_emit_div;
mod inst_emit_exception;
mod inst_emit_exception32;
mod inst_emit_flow;
mod inst_emit_flow32;
mod inst_emit_flow_helper;
mod inst_emit_hash;
mod inst_emit_hash32;
mod inst_emit_hash_helper;
mod inst_emit_helper;
mod inst_emit_memory;
mod inst_emit_memory32;
mod inst_emit_memory_ex;
mod inst_emit_memory_ex32;
pub(crate) mod inst_emit_memory_ex_helper;
pub(crate) mod inst_emit_memory_helper;
mod inst_emit_move;
mod inst_emit_mul;
mod inst_emit_mul32;
mod inst_emit_simd_arithmetic;
mod inst_emit_simd_arithmetic32;
mod inst_emit_simd_arithmetic_fp;
mod inst_emit_simd_arithmetic_fp16;
mod inst_emit_simd_cmp;
mod inst_emit_simd_cmp32;
mod inst_emit_simd_crypto;
mod inst_emit_simd_crypto32;
mod inst_emit_simd_cvt;
mod inst_emit_simd_cvt32;
mod inst_emit_simd_hash;
mod inst_emit_simd_hash32;
pub(crate) mod inst_emit_simd_hash_helper;
pub(crate) mod inst_emit_simd_helper;
pub(crate) mod inst_emit_simd_helper32;
pub(crate) mod inst_emit_simd_helper32_arm64;
pub(crate) mod inst_emit_simd_helper_arm64;
mod inst_emit_simd_logical;
mod inst_emit_simd_logical32;
mod inst_emit_simd_memory;
mod inst_emit_simd_memory32;
mod inst_emit_simd_move;
mod inst_emit_simd_move32;
mod inst_emit_simd_shift;
mod inst_emit_simd_shift32;
mod inst_emit_system;
mod inst_emit_system32;
pub(crate) mod math_helper;
pub(crate) mod native_interface;
pub use native_interface::{
    BreakHandler, CacheInvalidationHandler, JitResolveHandler, SupervisorCallHandler,
    SynchronizationHandler, UndefinedHandler, check_synchronization, clear_break_handler,
    clear_cache_invalidation_handler, clear_jit_resolve_handler, clear_supervisor_call_handler,
    clear_synchronization_handler, clear_undefined_handler, resolve_jit_target, set_break_handler,
    set_cache_invalidation_handler, set_jit_resolve_handler, set_supervisor_call_handler,
    set_synchronization_handler, set_undefined_handler, swap_jit_resolve_handler,
    swap_synchronization_handler,
};
pub(crate) mod soft_fallback;
#[allow(missing_docs)]
pub mod soft_float;

pub use inst_emit_alu::{
    emit_adc, emit_adcs, emit_add, emit_adds, emit_and, emit_ands, emit_asrv, emit_bic, emit_bics,
    emit_cls, emit_clz, emit_eon, emit_eor, emit_extr, emit_lslv, emit_lsrv, emit_orn, emit_orr,
    emit_rbit, emit_rev16, emit_rev32, emit_rev64, emit_rorv, emit_sbc, emit_sbcs, emit_sub,
    emit_subs, set_alu_d, set_alu_d_or_zr, set_alu_d_x31,
};
pub use inst_emit_alu_helper::{
    decode_imm_shift, emit_adcs_c_check, emit_adds_c_check, emit_adds_v_check,
    emit_generic_alu_store_a32, emit_if_helper, emit_nz_flags_check, emit_reverse_bits_32,
    emit_reverse_bytes_16_32, emit_reverse_bytes_16_64, emit_sbcs_c_check, emit_subs_c_check,
    emit_subs_v_check, get_alu_m, get_alu_n, should_set_flags,
};
pub use inst_emit_alu32::{
    emit_adc_32, emit_add_32, emit_and_32, emit_bfc_32, emit_bfi_32, emit_bic_32, emit_clz_32,
    emit_cmn_32, emit_cmp_32, emit_eor_32, emit_mov_32, emit_movt_32, emit_mul_32, emit_mvn_32,
    emit_orn_32, emit_orr_32, emit_pkh_32, emit_qadd16_32, emit_rbit_32, emit_rev_32,
    emit_rev16_32, emit_revsh_32, emit_rsb_32, emit_rsc_32, emit_sadd8_32, emit_sbc_32,
    emit_sbfx_32, emit_sdiv_32, emit_sel_32, emit_shadd8_32, emit_shsub8_32, emit_ssat_32,
    emit_ssat16_32, emit_ssub8_32, emit_sub_32, emit_sxtb_32, emit_sxtb16_32, emit_sxth_32,
    emit_teq_32, emit_tst_32, emit_uadd8_32, emit_ubfx_32, emit_udiv_32, emit_uhadd8_32,
    emit_uhsub8_32, emit_uqadd8_32, emit_uqadd16_32, emit_uqsub8_32, emit_uqsub16_32, emit_usat_32,
    emit_usat16_32, emit_usub8_32, emit_uxtb_32, emit_uxtb16_32, emit_uxth_32,
};
pub use inst_emit_bfm::{emit_bfm, emit_sbfm, emit_ubfm};
pub use inst_emit_ccmp::{emit_ccmn, emit_ccmp};
pub use inst_emit_csel::{emit_csel, emit_csinc, emit_csinv, emit_csneg};
pub use inst_emit_div::{emit_sdiv, emit_udiv};
pub use inst_emit_exception::{emit_brk, emit_svc, emit_und};
pub use inst_emit_flow::{
    emit_b, emit_b_cond, emit_bl, emit_blr, emit_br, emit_br_to_case, emit_cbnz, emit_cbz,
    emit_ret, emit_tbnz, emit_tbz,
};
pub use inst_emit_flow_helper::{
    emit_bx_write_pc, emit_call, emit_call_depth_check_and_increment, emit_cond_branch,
    emit_return, emit_virtual_call, emit_virtual_jump, get_cond_true,
};
pub use inst_emit_flow32::{
    emit_b_32, emit_bl_32, emit_blx_32, emit_blxr_32, emit_bx_32, emit_cbnz_32, emit_cbz_32,
    emit_it_32, emit_tbb_32, emit_tbh_32,
};
pub use inst_emit_hash::{
    emit_crc32b, emit_crc32cb, emit_crc32ch, emit_crc32cw, emit_crc32cx, emit_crc32h, emit_crc32w,
    emit_crc32x,
};
pub use inst_emit_helper::{
    get_banked_register_alias, get_extended_m, get_flag, get_fp_flag, get_int_a32,
    get_int_a32_aligned_pc, get_int_or_sp, get_int_or_zr, get_register_alias, get_vec, get_vec_a32,
    set_flag, set_fp_flag, set_int_a32, set_int_or_sp, set_int_or_zr,
};
pub use inst_emit_memory::{
    emit_adr, emit_adrp, emit_ldp, emit_ldr, emit_ldr_literal, emit_ldrs, emit_stp, emit_str,
};
pub use inst_emit_memory_ex::{
    emit_cas, emit_casp, emit_clrex, emit_dmb, emit_dsb, emit_ldadd, emit_ldar, emit_ldaxp,
    emit_ldaxr, emit_ldclr, emit_ldeor, emit_ldset, emit_ldsmax, emit_ldsmin, emit_ldumax,
    emit_ldumin, emit_ldxp, emit_ldxr, emit_pacga, emit_stlr, emit_stlxp, emit_stlxr, emit_stxp,
    emit_stxr, emit_swp, try_emit_exclusive_rmw,
};
pub use inst_emit_move::{emit_movk, emit_movn, emit_movz};
pub use inst_emit_mul::{
    emit_madd, emit_msub, emit_smaddl, emit_smsubl, emit_smulh, emit_umaddl, emit_umsubl,
    emit_umulh,
};
pub use inst_emit_mul32::{
    emit_mla_32, emit_mls_32, emit_smla_hh_32, emit_smlal_32, emit_smlal_hh_32, emit_smlaw_h_32,
    emit_smmla_32, emit_smmls_32, emit_smmul_32, emit_smul_hh_32, emit_smull_32, emit_smulw_h_32,
    emit_umaal_32, emit_umlal_32, emit_umull_32,
};
pub use inst_emit_simd_arithmetic::{
    emit_abs_s, emit_abs_v, emit_add_s, emit_add_v, emit_addhn_v, emit_addp_s, emit_addp_v,
    emit_addv_v, emit_cls_v as emit_cls_v_simd, emit_clz_v as emit_clz_v_simd, emit_cnt_v,
    emit_mla_v as emit_mla_v_simd, emit_mla_ve, emit_mls_v as emit_mls_v_simd, emit_mls_ve,
    emit_mul_v as emit_mul_v_simd, emit_mul_ve, emit_neg_s, emit_neg_v, emit_pmul_v, emit_pmull_v,
    emit_raddhn_v, emit_rsubhn_v, emit_saba_v, emit_sabal_v, emit_sabd_v, emit_sabdl_v,
    emit_sadalp_v, emit_saddl_v, emit_saddlp_v, emit_saddlv_v, emit_saddw_v, emit_sdot_v,
    emit_sdot_ve, emit_shadd_v, emit_shsub_v, emit_smax_v, emit_smaxp_v, emit_smaxv_v, emit_smin_v,
    emit_sminp_v, emit_sminv_v, emit_smlal_v as emit_smlal_v_simd, emit_smlal_ve,
    emit_smlsl_v as emit_smlsl_v_simd, emit_smlsl_ve, emit_smull_v as emit_smull_v_simd,
    emit_smull_ve, emit_sqabs_s, emit_sqabs_v, emit_sqadd_s, emit_sqadd_v, emit_sqdmlal_s,
    emit_sqdmlal_se, emit_sqdmlal_v, emit_sqdmlal_ve, emit_sqdmlsl_s, emit_sqdmlsl_se,
    emit_sqdmlsl_v, emit_sqdmlsl_ve, emit_sqdmulh_s, emit_sqdmulh_se, emit_sqdmulh_v,
    emit_sqdmulh_ve, emit_sqdmull_s, emit_sqdmull_se, emit_sqdmull_v, emit_sqdmull_ve,
    emit_sqneg_s, emit_sqneg_v, emit_sqrdmlah_s, emit_sqrdmlah_se, emit_sqrdmlah_v,
    emit_sqrdmlah_ve, emit_sqrdmlsh_s, emit_sqrdmlsh_se, emit_sqrdmlsh_v, emit_sqrdmlsh_ve,
    emit_sqrdmulh_s, emit_sqrdmulh_se, emit_sqrdmulh_v, emit_sqrdmulh_ve, emit_sqsub_s,
    emit_sqsub_v, emit_sqxtn_s, emit_sqxtn_v, emit_sqxtun_s, emit_sqxtun_v, emit_srhadd_v,
    emit_ssubl_v, emit_ssubw_v, emit_sub_s as emit_sub_s_simd, emit_sub_v as emit_sub_v_simd,
    emit_subhn_v, emit_suqadd_s, emit_suqadd_v, emit_uaba_v, emit_uabal_v, emit_uabd_v,
    emit_uabdl_v, emit_uadalp_v, emit_uaddl_v, emit_uaddlp_v, emit_uaddlv_v, emit_uaddw_v,
    emit_udot_v, emit_udot_ve, emit_uhadd_v, emit_uhsub_v, emit_umax_v, emit_umaxp_v, emit_umaxv_v,
    emit_umin_v, emit_uminp_v, emit_uminv_v, emit_umlal_v as emit_umlal_v_simd, emit_umlal_ve,
    emit_umlsl_v as emit_umlsl_v_simd, emit_umlsl_ve, emit_umull_v as emit_umull_v_simd,
    emit_umull_ve, emit_uqadd_s, emit_uqadd_v, emit_uqsub_s, emit_uqsub_v, emit_uqxtn_s,
    emit_uqxtn_v, emit_urecpe_v, emit_urhadd_v, emit_ursqrte_v, emit_usqadd_s, emit_usqadd_v,
    emit_usubl_v, emit_usubw_v,
};
pub use inst_emit_simd_arithmetic_fp::{
    emit_fabd_s, emit_fabd_v, emit_fabs_s, emit_fabs_v, emit_fadd_s, emit_fadd_v, emit_faddp_s,
    emit_faddp_v, emit_fdiv_s, emit_fdiv_v, emit_fmadd_s, emit_fmax_s, emit_fmax_v, emit_fmaxnm_s,
    emit_fmaxnm_v, emit_fmaxnmp_s, emit_fmaxnmp_v, emit_fmaxnmv_v, emit_fmaxp_s, emit_fmaxp_v,
    emit_fmaxv_v, emit_fmin_s, emit_fmin_v, emit_fminnm_s, emit_fminnm_v, emit_fminnmp_s,
    emit_fminnmp_v, emit_fminnmv_v, emit_fminp_s, emit_fminp_v, emit_fminv_v, emit_fmla_se,
    emit_fmla_v, emit_fmla_ve, emit_fmls_se, emit_fmls_v, emit_fmls_ve, emit_fmsub_s, emit_fmul_s,
    emit_fmul_se, emit_fmul_v, emit_fmul_ve, emit_fmulx_s, emit_fmulx_se, emit_fmulx_v,
    emit_fmulx_ve, emit_fneg_s, emit_fneg_v, emit_fnmadd_s, emit_fnmsub_s, emit_fnmul_s,
    emit_frecpe_s, emit_frecpe_v, emit_frecps_s, emit_frecps_v, emit_frecpx_s, emit_frinta_s,
    emit_frinta_v, emit_frinti_s, emit_frinti_v, emit_frintm_s, emit_frintm_v, emit_frintn_s,
    emit_frintn_v, emit_frintp_s, emit_frintp_v, emit_frintx_s, emit_frintx_v, emit_frintz_s,
    emit_frintz_v, emit_frsqrte_s, emit_frsqrte_v, emit_frsqrts_s, emit_frsqrts_v, emit_fsqrt_s,
    emit_fsqrt_v, emit_fsub_s, emit_fsub_v,
};
pub use inst_emit_simd_cmp::{
    emit_cmeq_s, emit_cmeq_v, emit_cmge_s, emit_cmge_v, emit_cmgt_s, emit_cmgt_v, emit_cmhi_s,
    emit_cmhi_v, emit_cmhs_s, emit_cmhs_v, emit_cmle_s, emit_cmle_v, emit_cmlt_s, emit_cmlt_v,
    emit_cmtst_s, emit_cmtst_v, emit_facge_s, emit_facge_v, emit_facgt_s, emit_facgt_v,
    emit_fccmp_s, emit_fccmpe_s, emit_fcmeq_s, emit_fcmeq_v, emit_fcmge_s, emit_fcmge_v,
    emit_fcmgt_s, emit_fcmgt_v, emit_fcmle_s, emit_fcmle_v, emit_fcmlt_s, emit_fcmlt_v,
    emit_fcmp_s, emit_fcmpe_s,
};
pub use inst_emit_simd_crypto::{emit_aesd_v, emit_aese_v, emit_aesimc_v, emit_aesmc_v};
pub use inst_emit_simd_cvt::{
    emit_fcvt_s, emit_fcvtas_gp, emit_fcvtas_s, emit_fcvtas_v, emit_fcvtau_gp, emit_fcvtau_s,
    emit_fcvtau_v, emit_fcvtl_v, emit_fcvtms_gp, emit_fcvtms_s, emit_fcvtms_v, emit_fcvtmu_gp,
    emit_fcvtmu_s, emit_fcvtmu_v, emit_fcvtn_v, emit_fcvtns_gp, emit_fcvtns_s, emit_fcvtns_v,
    emit_fcvtnu_gp, emit_fcvtnu_s, emit_fcvtnu_v, emit_fcvtps_gp, emit_fcvtps_s, emit_fcvtps_v,
    emit_fcvtpu_gp, emit_fcvtpu_s, emit_fcvtpu_v, emit_fcvtxn_s, emit_fcvtxn_v, emit_fcvtzs_gp,
    emit_fcvtzs_gp_fixed, emit_fcvtzs_s, emit_fcvtzs_s_fixed, emit_fcvtzs_v, emit_fcvtzs_v_fixed,
    emit_fcvtzu_gp, emit_fcvtzu_gp_fixed, emit_fcvtzu_s, emit_fcvtzu_s_fixed, emit_fcvtzu_v,
    emit_fcvtzu_v_fixed, emit_scvtf_gp, emit_scvtf_gp_fixed, emit_scvtf_s, emit_scvtf_s_fixed,
    emit_scvtf_v, emit_scvtf_v_fixed, emit_ucvtf_gp, emit_ucvtf_gp_fixed, emit_ucvtf_s,
    emit_ucvtf_s_fixed, emit_ucvtf_v, emit_ucvtf_v_fixed,
};
pub use inst_emit_simd_hash::{
    emit_sha1c_v, emit_sha1h_v, emit_sha1m_v, emit_sha1p_v, emit_sha1su0_v, emit_sha1su1_v,
    emit_sha256h_v, emit_sha256h2_v, emit_sha256su0_v, emit_sha256su1_v,
};
pub use inst_emit_simd_logical::{
    emit_and_v, emit_bic_v, emit_bic_vi, emit_bif_v, emit_bit_v, emit_bsl_v, emit_eor_v,
    emit_not_v, emit_orn_v, emit_orr_v, emit_orr_vi, emit_rbit_v, emit_rev16_v, emit_rev32_v,
    emit_rev64_v,
};
pub use inst_emit_simd_memory::{emit_ld_vms, emit_ld_vss, emit_st_vms, emit_st_vss};
pub use inst_emit_simd_move::{
    emit_dup_gp, emit_dup_s, emit_dup_v, emit_ext_v, emit_fcsel_s, emit_fmov_ftoi, emit_fmov_ftoi1,
    emit_fmov_itof, emit_fmov_itof1, emit_fmov_s, emit_fmov_si, emit_fmov_vi, emit_ins_gp,
    emit_ins_v, emit_movi_v, emit_mvni_v, emit_smov_s, emit_tbl_v, emit_tbx_v, emit_trn1_v,
    emit_trn2_v, emit_umov_s, emit_uzp1_v, emit_uzp2_v, emit_xtn_v, emit_zip1_v, emit_zip2_v,
};
pub use inst_emit_simd_shift::{
    emit_rshrn_v, emit_shl_s, emit_shl_v, emit_shll_v, emit_shrn_v, emit_sli_s, emit_sli_v,
    emit_sqrshl_s, emit_sqrshl_v, emit_sqrshrn_s, emit_sqrshrn_v, emit_sqrshrun_s, emit_sqrshrun_v,
    emit_sqshl_s, emit_sqshl_si, emit_sqshl_v, emit_sqshl_vi, emit_sqshlu_si, emit_sqshlu_vi,
    emit_sqshrn_s, emit_sqshrn_v, emit_sqshrun_s, emit_sqshrun_v, emit_sri_s, emit_sri_v,
    emit_srshl_s, emit_srshl_v, emit_srshr_s, emit_srshr_v, emit_srsra_s, emit_srsra_v,
    emit_sshl_s, emit_sshl_v, emit_sshll_v, emit_sshr_s, emit_sshr_v, emit_ssra_s, emit_ssra_v,
    emit_uqrshl_s, emit_uqrshl_v, emit_uqrshrn_s, emit_uqrshrn_v, emit_uqshl_s, emit_uqshl_si,
    emit_uqshl_v, emit_uqshl_vi, emit_uqshrn_s, emit_uqshrn_v, emit_urshl_s, emit_urshl_v,
    emit_urshr_s, emit_urshr_v, emit_ursra_s, emit_ursra_v, emit_ushl_s, emit_ushl_v, emit_ushll_v,
    emit_ushr_s, emit_ushr_v, emit_usra_s, emit_usra_v,
};
pub use inst_emit_system::{emit_mrs, emit_msr, emit_sys, emit_yield};

/// Crate-internal re-exports of all `AArch32` / Thumb instruction emitters.
pub(crate) mod a32 {
    pub use super::inst_emit_alu32::{
        emit_adc_32, emit_add_32, emit_and_32, emit_bfc_32, emit_bfi_32, emit_bic_32, emit_clz_32,
        emit_cmn_32, emit_cmp_32, emit_eor_32, emit_mov_32, emit_movt_32, emit_mul_32, emit_mvn_32,
        emit_orn_32, emit_orr_32, emit_pkh_32, emit_qadd16_32, emit_rbit_32, emit_rev_32,
        emit_rev16_32, emit_revsh_32, emit_rsb_32, emit_rsc_32, emit_sadd8_32, emit_sbc_32,
        emit_sbfx_32, emit_sdiv_32, emit_sel_32, emit_shadd8_32, emit_shsub8_32, emit_ssat_32,
        emit_ssat16_32, emit_ssub8_32, emit_sub_32, emit_sxtb_32, emit_sxtb16_32, emit_sxth_32,
        emit_teq_32, emit_tst_32, emit_uadd8_32, emit_ubfx_32, emit_udiv_32, emit_uhadd8_32,
        emit_uhsub8_32, emit_uqadd8_32, emit_uqadd16_32, emit_uqsub8_32, emit_uqsub16_32,
        emit_usat_32, emit_usat16_32, emit_usub8_32, emit_uxtb_32, emit_uxtb16_32, emit_uxth_32,
    };
    pub use super::inst_emit_exception32::{emit_svc_32, emit_trap_32};
    pub use super::inst_emit_flow32::{
        emit_b_32, emit_bl_32, emit_blx_32, emit_blxr_32, emit_bx_32, emit_cbnz_32, emit_cbz_32,
        emit_it_32, emit_tbb_32, emit_tbh_32,
    };
    pub use super::inst_emit_hash32::{
        emit_crc32b_32, emit_crc32cb_32, emit_crc32ch_32, emit_crc32cw_32, emit_crc32h_32,
        emit_crc32w_32,
    };
    pub use super::inst_emit_memory_ex32::{
        emit_clrex_32, emit_csdb_32, emit_dmb_32, emit_dsb_32, emit_lda, emit_ldab, emit_ldaex,
        emit_ldaexb, emit_ldaexd, emit_ldaexh, emit_ldah, emit_ldrex, emit_ldrexb, emit_ldrexd,
        emit_ldrexh, emit_stl, emit_stlb, emit_stlex, emit_stlexb, emit_stlexd, emit_stlexh,
        emit_stlh, emit_strex, emit_strexb, emit_strexd, emit_strexh,
    };
    pub use super::inst_emit_memory32::{
        emit_adr_32, emit_ldm, emit_ldr_32, emit_ldrb_32, emit_ldrd_32, emit_ldrh_32,
        emit_ldrsb_32, emit_ldrsh_32, emit_stm, emit_str_32, emit_strb_32, emit_strd_32,
        emit_strh_32,
    };
    pub use super::inst_emit_mul32::{
        emit_mla_32, emit_mls_32, emit_smla_hh_32, emit_smlal_32, emit_smlal_hh_32,
        emit_smlaw_h_32, emit_smmla_32, emit_smmls_32, emit_smul_hh_32, emit_smull_32,
        emit_smulw_h_32, emit_umaal_32, emit_umlal_32, emit_umull_32,
    };
    pub use super::inst_emit_simd_arithmetic32::{
        emit_vabd_i, emit_vabdl_i, emit_vabs_s, emit_vabs_v, emit_vadd_i, emit_vadd_s, emit_vadd_v,
        emit_vaddl_i, emit_vaddw_i, emit_vcnt, emit_vdiv_s, emit_vdup, emit_vdup_1, emit_vext,
        emit_vfma_s, emit_vfma_v, emit_vfms_s, emit_vfms_v, emit_vfnma_s, emit_vfnms_s, emit_vhadd,
        emit_vmax_i, emit_vmax_v, emit_vmaxnm_s, emit_vmaxnm_v, emit_vmin_i, emit_vmin_v,
        emit_vminnm_s, emit_vminnm_v, emit_vmla_1, emit_vmla_i, emit_vmla_s, emit_vmla_v,
        emit_vmlal_i, emit_vmls_1, emit_vmls_i, emit_vmls_s, emit_vmls_v, emit_vmlsl_i,
        emit_vmov_s, emit_vmovn, emit_vmul_1, emit_vmul_i, emit_vmul_s, emit_vmul_v, emit_vmull_1,
        emit_vmull_i, emit_vneg_s, emit_vneg_v, emit_vnmla_s, emit_vnmls_s, emit_vnmul_s,
        emit_vpadal, emit_vpadd_i, emit_vpadd_v, emit_vpaddl, emit_vpmax_i, emit_vpmax_v,
        emit_vpmin_i, emit_vpmin_v, emit_vqadd, emit_vqdmulh, emit_vqmovn, emit_vqmovun,
        emit_vqrdmulh, emit_vqsub, emit_vrecpe, emit_vrecps, emit_vrev, emit_vrhadd, emit_vrsqrte,
        emit_vrsqrts, emit_vsel, emit_vsqrt_s, emit_vsub_i, emit_vsub_s, emit_vsub_v, emit_vsubl_i,
        emit_vsubw_i,
    };
    pub use super::inst_emit_simd_cmp32::{
        emit_vceq_i, emit_vceq_v, emit_vceq_z, emit_vcge_i, emit_vcge_v, emit_vcge_z, emit_vcgt_i,
        emit_vcgt_v, emit_vcgt_z, emit_vcle_z, emit_vclt_z, emit_vcmp, emit_vcmpe,
    };
    pub use super::inst_emit_simd_crypto32::{
        emit_aesd_v, emit_aese_v, emit_aesimc_v, emit_aesmc_v,
    };
    pub use super::inst_emit_simd_cvt32::{
        emit_vcvt_fd, emit_vcvt_fi, emit_vcvt_rm, emit_vcvt_tb, emit_vcvt_v, emit_vcvt_v_fixed,
        emit_vrint_rm, emit_vrint_z, emit_vrinta_v, emit_vrintm_v, emit_vrintn_v, emit_vrintp_v,
        emit_vrintr_s, emit_vrintx_s,
    };
    pub use super::inst_emit_simd_hash32::{
        emit_sha256h_v, emit_sha256h2_v, emit_sha256su0_v, emit_sha256su1_v,
    };
    pub use super::inst_emit_simd_logical32::{
        emit_vand_i, emit_vbic_i, emit_vbic_ii, emit_vbif, emit_vbit, emit_vbsl, emit_veor_i,
        emit_vorn_i, emit_vorr_i, emit_vorr_ii, emit_vtst,
    };
    pub use super::inst_emit_simd_memory32::{
        emit_vld1, emit_vld2, emit_vld3, emit_vld4, emit_vldm, emit_vldr, emit_vst1, emit_vst2,
        emit_vst3, emit_vst4, emit_vstm, emit_vstr,
    };
    pub use super::inst_emit_simd_move32::{
        emit_vmov_g1, emit_vmov_g2, emit_vmov_gd, emit_vmov_gs, emit_vmov_i, emit_vmovl,
        emit_vmvn_i, emit_vmvn_ii, emit_vswp, emit_vtbl, emit_vtrn, emit_vuzp, emit_vzip,
    };
    pub use super::inst_emit_simd_shift32::{
        emit_vqrshrn, emit_vqrshrun, emit_vqshrn, emit_vqshrun, emit_vrshr, emit_vrshrn,
        emit_vrsra, emit_vshl, emit_vshl_i, emit_vshll, emit_vshll2, emit_vshr, emit_vshrn,
        emit_vsli_i, emit_vsra,
    };
    pub use super::inst_emit_system32::{
        emit_mcr, emit_mrc, emit_mrrc, emit_mrs_32, emit_msr_32, emit_nop_32, emit_vmrs, emit_vmsr,
    };
}

#[cfg(test)]
mod tests;
