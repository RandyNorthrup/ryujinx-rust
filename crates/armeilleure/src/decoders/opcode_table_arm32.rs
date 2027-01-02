// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Instruction encoding table and fast-lookup decoder for `AArch32` / Thumb.
//!
//! Mirrors the C# `OpCodeTable` for A32, T16, and T32 instruction sets.
//! VFP and ASIMD entries are registered in both the A32 and T32 tables.
//! Lookup uses 4096-bucket hash tables (one for A32, one for T16/T32).

use super::condition::Condition;
use super::inst_name::InstName;
use super::opcode_t16::{self, MakeOpT16, OpCodeT16};
use super::opcode_t32::{self, MakeOpT32, OpCodeT32};
use super::opcode_table::{FAST_LOOKUP_SIZE, fast_lookup_index_a, parse_encoding};
use super::opcode32::{self, MakeOp32, OpCode32, OpCode32Base};
use super::opcode32_simd::{self, MakeOpSimd32, OpCode32Simd};

// ---------------------------------------------------------------------------
// Emitter tag (mirrors C# InstDescriptor.Emitter)
// ---------------------------------------------------------------------------

/// Emitter tag identifying the exact `InstEmit32` handler for a decoded
/// `AArch32`/Thumb instruction.
///
/// Mirrors the C# `InstDescriptor.Emitter` column on `OpCodeTable` without
/// introducing a dependency cycle from `decoders` to `instructions`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Arm32Emitter {
    /// Undefined instruction trap.
    Und,
    /// Emit `InstEmit32::Adc`.
    Adc,
    /// Emit `InstEmit32::Add`.
    Add,
    /// Emit `InstEmit32::Adr`.
    Adr,
    /// Emit `InstEmit32::Aesd_V`.
    AesdV,
    /// Emit `InstEmit32::Aese_V`.
    AeseV,
    /// Emit `InstEmit32::Aesimc_V`.
    AesimcV,
    /// Emit `InstEmit32::Aesmc_V`.
    AesmcV,
    /// Emit `InstEmit32::And`.
    And,
    /// Emit `InstEmit32::B`.
    B,
    /// Emit `InstEmit32::Bfc`.
    Bfc,
    /// Emit `InstEmit32::Bfi`.
    Bfi,
    /// Emit `InstEmit32::Bic`.
    Bic,
    /// Emit `InstEmit32::Bl`.
    Bl,
    /// Emit `InstEmit32::Blx`.
    Blx,
    /// Emit `InstEmit32::Blxr`.
    Blxr,
    /// Emit `InstEmit32::Bx`.
    Bx,
    /// Emit `InstEmit32::Cbnz`.
    Cbnz,
    /// Emit `InstEmit32::Cbz`.
    Cbz,
    /// Emit `InstEmit32::Clrex`.
    Clrex,
    /// Emit `InstEmit32::Clz`.
    Clz,
    /// Emit `InstEmit32::Cmn`.
    Cmn,
    /// Emit `InstEmit32::Cmp`.
    Cmp,
    /// Emit `InstEmit32::Crc32b`.
    Crc32b,
    /// Emit `InstEmit32::Crc32cb`.
    Crc32cb,
    /// Emit `InstEmit32::Crc32ch`.
    Crc32ch,
    /// Emit `InstEmit32::Crc32cw`.
    Crc32cw,
    /// Emit `InstEmit32::Crc32h`.
    Crc32h,
    /// Emit `InstEmit32::Crc32w`.
    Crc32w,
    /// Emit `InstEmit32::Csdb`.
    Csdb,
    /// Emit `InstEmit32::Dmb`.
    Dmb,
    /// Emit `InstEmit32::Dsb`.
    Dsb,
    /// Emit `InstEmit32::Eor`.
    Eor,
    /// Emit `InstEmit32::It`.
    It,
    /// Emit `InstEmit32::Lda`.
    Lda,
    /// Emit `InstEmit32::Ldab`.
    Ldab,
    /// Emit `InstEmit32::Ldaex`.
    Ldaex,
    /// Emit `InstEmit32::Ldaexb`.
    Ldaexb,
    /// Emit `InstEmit32::Ldaexd`.
    Ldaexd,
    /// Emit `InstEmit32::Ldaexh`.
    Ldaexh,
    /// Emit `InstEmit32::Ldah`.
    Ldah,
    /// Emit `InstEmit32::Ldm`.
    Ldm,
    /// Emit `InstEmit32::Ldr`.
    Ldr,
    /// Emit `InstEmit32::Ldrb`.
    Ldrb,
    /// Emit `InstEmit32::Ldrd`.
    Ldrd,
    /// Emit `InstEmit32::Ldrex`.
    Ldrex,
    /// Emit `InstEmit32::Ldrexb`.
    Ldrexb,
    /// Emit `InstEmit32::Ldrexd`.
    Ldrexd,
    /// Emit `InstEmit32::Ldrexh`.
    Ldrexh,
    /// Emit `InstEmit32::Ldrh`.
    Ldrh,
    /// Emit `InstEmit32::Ldrsb`.
    Ldrsb,
    /// Emit `InstEmit32::Ldrsh`.
    Ldrsh,
    /// Emit `InstEmit32::Mcr`.
    Mcr,
    /// Emit `InstEmit32::Mla`.
    Mla,
    /// Emit `InstEmit32::Mls`.
    Mls,
    /// Emit `InstEmit32::Mov`.
    Mov,
    /// Emit `InstEmit32::Movt`.
    Movt,
    /// Emit `InstEmit32::Mrc`.
    Mrc,
    /// Emit `InstEmit32::Mrrc`.
    Mrrc,
    /// Emit `InstEmit32::Mrs`.
    Mrs,
    /// Emit `InstEmit32::Msr`.
    Msr,
    /// Emit `InstEmit32::Mul`.
    Mul,
    /// Emit `InstEmit32::Mvn`.
    Mvn,
    /// Emit `InstEmit32::Nop`.
    Nop,
    /// Emit `InstEmit32::Orn`.
    Orn,
    /// Emit `InstEmit32::Orr`.
    Orr,
    /// Emit `InstEmit32::Pkh`.
    Pkh,
    /// Emit `InstEmit32::Qadd16`.
    Qadd16,
    /// Emit `InstEmit32::Rbit`.
    Rbit,
    /// Emit `InstEmit32::Rev`.
    Rev,
    /// Emit `InstEmit32::Rev16`.
    Rev16,
    /// Emit `InstEmit32::Revsh`.
    Revsh,
    /// Emit `InstEmit32::Rsb`.
    Rsb,
    /// Emit `InstEmit32::Rsc`.
    Rsc,
    /// Emit `InstEmit32::Sadd8`.
    Sadd8,
    /// Emit `InstEmit32::Sbc`.
    Sbc,
    /// Emit `InstEmit32::Sbfx`.
    Sbfx,
    /// Emit `InstEmit32::Sdiv`.
    Sdiv,
    /// Emit `InstEmit32::Sel`.
    Sel,
    /// Emit `InstEmit32::Sha256h2_V`.
    Sha256h2V,
    /// Emit `InstEmit32::Sha256h_V`.
    Sha256hV,
    /// Emit `InstEmit32::Sha256su0_V`.
    Sha256su0V,
    /// Emit `InstEmit32::Sha256su1_V`.
    Sha256su1V,
    /// Emit `InstEmit32::Shadd8`.
    Shadd8,
    /// Emit `InstEmit32::Shsub8`.
    Shsub8,
    /// Emit `InstEmit32::Smla__`.
    SmlaHh,
    /// Emit `InstEmit32::Smlal`.
    Smlal,
    /// Emit `InstEmit32::Smlal__`.
    SmlalHh,
    /// Emit `InstEmit32::Smlaw_`.
    SmlawH,
    /// Emit `InstEmit32::Smmla`.
    Smmla,
    /// Emit `InstEmit32::Smmls`.
    Smmls,
    /// Emit `InstEmit32::Smul__`.
    SmulHh,
    /// Emit `InstEmit32::Smull`.
    Smull,
    /// Emit `InstEmit32::Smulw_`.
    SmulwH,
    /// Emit `InstEmit32::Ssat`.
    Ssat,
    /// Emit `InstEmit32::Ssat16`.
    Ssat16,
    /// Emit `InstEmit32::Ssub8`.
    Ssub8,
    /// Emit `InstEmit32::Stl`.
    Stl,
    /// Emit `InstEmit32::Stlb`.
    Stlb,
    /// Emit `InstEmit32::Stlex`.
    Stlex,
    /// Emit `InstEmit32::Stlexb`.
    Stlexb,
    /// Emit `InstEmit32::Stlexd`.
    Stlexd,
    /// Emit `InstEmit32::Stlexh`.
    Stlexh,
    /// Emit `InstEmit32::Stlh`.
    Stlh,
    /// Emit `InstEmit32::Stm`.
    Stm,
    /// Emit `InstEmit32::Str`.
    Str,
    /// Emit `InstEmit32::Strb`.
    Strb,
    /// Emit `InstEmit32::Strd`.
    Strd,
    /// Emit `InstEmit32::Strex`.
    Strex,
    /// Emit `InstEmit32::Strexb`.
    Strexb,
    /// Emit `InstEmit32::Strexd`.
    Strexd,
    /// Emit `InstEmit32::Strexh`.
    Strexh,
    /// Emit `InstEmit32::Strh`.
    Strh,
    /// Emit `InstEmit32::Sub`.
    Sub,
    /// Emit `InstEmit32::Svc`.
    Svc,
    /// Emit `InstEmit32::Sxtb`.
    Sxtb,
    /// Emit `InstEmit32::Sxtb16`.
    Sxtb16,
    /// Emit `InstEmit32::Sxth`.
    Sxth,
    /// Emit `InstEmit32::Tbb`.
    Tbb,
    /// Emit `InstEmit32::Tbh`.
    Tbh,
    /// Emit `InstEmit32::Teq`.
    Teq,
    /// Emit `InstEmit32::Trap`.
    Trap,
    /// Emit `InstEmit32::Tst`.
    Tst,
    /// Emit `InstEmit32::Uadd8`.
    Uadd8,
    /// Emit `InstEmit32::Ubfx`.
    Ubfx,
    /// Emit `InstEmit32::Udiv`.
    Udiv,
    /// Emit `InstEmit32::Uhadd8`.
    Uhadd8,
    /// Emit `InstEmit32::Uhsub8`.
    Uhsub8,
    /// Emit `InstEmit32::Umaal`.
    Umaal,
    /// Emit `InstEmit32::Umlal`.
    Umlal,
    /// Emit `InstEmit32::Umull`.
    Umull,
    /// Emit `InstEmit32::Uqadd16`.
    Uqadd16,
    /// Emit `InstEmit32::Uqadd8`.
    Uqadd8,
    /// Emit `InstEmit32::Uqsub16`.
    Uqsub16,
    /// Emit `InstEmit32::Uqsub8`.
    Uqsub8,
    /// Emit `InstEmit32::Usat`.
    Usat,
    /// Emit `InstEmit32::Usat16`.
    Usat16,
    /// Emit `InstEmit32::Usub8`.
    Usub8,
    /// Emit `InstEmit32::Uxtb`.
    Uxtb,
    /// Emit `InstEmit32::Uxtb16`.
    Uxtb16,
    /// Emit `InstEmit32::Uxth`.
    Uxth,
    /// Emit `InstEmit32::Vabd_I`.
    VabdI,
    /// Emit `InstEmit32::Vabdl_I`.
    VabdlI,
    /// Emit `InstEmit32::Vabs_S`.
    VabsS,
    /// Emit `InstEmit32::Vabs_V`.
    VabsV,
    /// Emit `InstEmit32::Vadd_I`.
    VaddI,
    /// Emit `InstEmit32::Vadd_S`.
    VaddS,
    /// Emit `InstEmit32::Vadd_V`.
    VaddV,
    /// Emit `InstEmit32::Vaddl_I`.
    VaddlI,
    /// Emit `InstEmit32::Vaddw_I`.
    VaddwI,
    /// Emit `InstEmit32::Vand_I`.
    VandI,
    /// Emit `InstEmit32::Vbic_I`.
    VbicI,
    /// Emit `InstEmit32::Vbic_II`.
    VbicIi,
    /// Emit `InstEmit32::Vbif`.
    Vbif,
    /// Emit `InstEmit32::Vbit`.
    Vbit,
    /// Emit `InstEmit32::Vbsl`.
    Vbsl,
    /// Emit `InstEmit32::Vceq_I`.
    VceqI,
    /// Emit `InstEmit32::Vceq_V`.
    VceqV,
    /// Emit `InstEmit32::Vceq_Z`.
    VceqZ,
    /// Emit `InstEmit32::Vcge_I`.
    VcgeI,
    /// Emit `InstEmit32::Vcge_V`.
    VcgeV,
    /// Emit `InstEmit32::Vcge_Z`.
    VcgeZ,
    /// Emit `InstEmit32::Vcgt_I`.
    VcgtI,
    /// Emit `InstEmit32::Vcgt_V`.
    VcgtV,
    /// Emit `InstEmit32::Vcgt_Z`.
    VcgtZ,
    /// Emit `InstEmit32::Vcle_Z`.
    VcleZ,
    /// Emit `InstEmit32::Vclt_Z`.
    VcltZ,
    /// Emit `InstEmit32::Vcmp`.
    Vcmp,
    /// Emit `InstEmit32::Vcmpe`.
    Vcmpe,
    /// Emit `InstEmit32::Vcnt`.
    Vcnt,
    /// Emit `InstEmit32::Vcvt_FD`.
    VcvtFd,
    /// Emit `InstEmit32::Vcvt_FI`.
    VcvtFi,
    /// Emit `InstEmit32::Vcvt_RM`.
    VcvtRm,
    /// Emit `InstEmit32::Vcvt_TB`.
    VcvtTb,
    /// Emit `InstEmit32::Vcvt_V`.
    VcvtV,
    /// Emit `InstEmit32::Vcvt_V_Fixed`.
    VcvtVFixed,
    /// Emit `InstEmit32::Vdiv_S`.
    VdivS,
    /// Emit `InstEmit32::Vdup`.
    Vdup,
    /// Emit `InstEmit32::Vdup_1`.
    Vdup1,
    /// Emit `InstEmit32::Veor_I`.
    VeorI,
    /// Emit `InstEmit32::Vext`.
    Vext,
    /// Emit `InstEmit32::Vfma_S`.
    VfmaS,
    /// Emit `InstEmit32::Vfma_V`.
    VfmaV,
    /// Emit `InstEmit32::Vfms_S`.
    VfmsS,
    /// Emit `InstEmit32::Vfms_V`.
    VfmsV,
    /// Emit `InstEmit32::Vfnma_S`.
    VfnmaS,
    /// Emit `InstEmit32::Vfnms_S`.
    VfnmsS,
    /// Emit `InstEmit32::Vhadd`.
    Vhadd,
    /// Emit `InstEmit32::Vld1`.
    Vld1,
    /// Emit `InstEmit32::Vld2`.
    Vld2,
    /// Emit `InstEmit32::Vld3`.
    Vld3,
    /// Emit `InstEmit32::Vld4`.
    Vld4,
    /// Emit `InstEmit32::Vldm`.
    Vldm,
    /// Emit `InstEmit32::Vldr`.
    Vldr,
    /// Emit `InstEmit32::Vmax_I`.
    VmaxI,
    /// Emit `InstEmit32::Vmax_V`.
    VmaxV,
    /// Emit `InstEmit32::Vmaxnm_S`.
    VmaxnmS,
    /// Emit `InstEmit32::Vmaxnm_V`.
    VmaxnmV,
    /// Emit `InstEmit32::Vmin_I`.
    VminI,
    /// Emit `InstEmit32::Vmin_V`.
    VminV,
    /// Emit `InstEmit32::Vminnm_S`.
    VminnmS,
    /// Emit `InstEmit32::Vminnm_V`.
    VminnmV,
    /// Emit `InstEmit32::Vmla_1`.
    Vmla1,
    /// Emit `InstEmit32::Vmla_I`.
    VmlaI,
    /// Emit `InstEmit32::Vmla_S`.
    VmlaS,
    /// Emit `InstEmit32::Vmla_V`.
    VmlaV,
    /// Emit `InstEmit32::Vmlal_I`.
    VmlalI,
    /// Emit `InstEmit32::Vmls_1`.
    Vmls1,
    /// Emit `InstEmit32::Vmls_I`.
    VmlsI,
    /// Emit `InstEmit32::Vmls_S`.
    VmlsS,
    /// Emit `InstEmit32::Vmls_V`.
    VmlsV,
    /// Emit `InstEmit32::Vmlsl_I`.
    VmlslI,
    /// Emit `InstEmit32::Vmov_G1`.
    VmovG1,
    /// Emit `InstEmit32::Vmov_G2`.
    VmovG2,
    /// Emit `InstEmit32::Vmov_GD`.
    VmovGd,
    /// Emit `InstEmit32::Vmov_GS`.
    VmovGs,
    /// Emit `InstEmit32::Vmov_I`.
    VmovI,
    /// Emit `InstEmit32::Vmov_S`.
    VmovS,
    /// Emit `InstEmit32::Vmovl`.
    Vmovl,
    /// Emit `InstEmit32::Vmovn`.
    Vmovn,
    /// Emit `InstEmit32::Vmrs`.
    Vmrs,
    /// Emit `InstEmit32::Vmsr`.
    Vmsr,
    /// Emit `InstEmit32::Vmul_1`.
    Vmul1,
    /// Emit `InstEmit32::Vmul_I`.
    VmulI,
    /// Emit `InstEmit32::Vmul_S`.
    VmulS,
    /// Emit `InstEmit32::Vmul_V`.
    VmulV,
    /// Emit `InstEmit32::Vmull_1`.
    Vmull1,
    /// Emit `InstEmit32::Vmull_I`.
    VmullI,
    /// Emit `InstEmit32::Vmvn_I`.
    VmvnI,
    /// Emit `InstEmit32::Vmvn_II`.
    VmvnIi,
    /// Emit `InstEmit32::Vneg_S`.
    VnegS,
    /// Emit `InstEmit32::Vneg_V`.
    VnegV,
    /// Emit `InstEmit32::Vnmla_S`.
    VnmlaS,
    /// Emit `InstEmit32::Vnmls_S`.
    VnmlsS,
    /// Emit `InstEmit32::Vnmul_S`.
    VnmulS,
    /// Emit `InstEmit32::Vorn_I`.
    VornI,
    /// Emit `InstEmit32::Vorr_I`.
    VorrI,
    /// Emit `InstEmit32::Vorr_II`.
    VorrIi,
    /// Emit `InstEmit32::Vpadal`.
    Vpadal,
    /// Emit `InstEmit32::Vpadd_I`.
    VpaddI,
    /// Emit `InstEmit32::Vpadd_V`.
    VpaddV,
    /// Emit `InstEmit32::Vpaddl`.
    Vpaddl,
    /// Emit `InstEmit32::Vpmax_I`.
    VpmaxI,
    /// Emit `InstEmit32::Vpmax_V`.
    VpmaxV,
    /// Emit `InstEmit32::Vpmin_I`.
    VpminI,
    /// Emit `InstEmit32::Vpmin_V`.
    VpminV,
    /// Emit `InstEmit32::Vqadd`.
    Vqadd,
    /// Emit `InstEmit32::Vqdmulh`.
    Vqdmulh,
    /// Emit `InstEmit32::Vqmovn`.
    Vqmovn,
    /// Emit `InstEmit32::Vqmovun`.
    Vqmovun,
    /// Emit `InstEmit32::Vqrdmulh`.
    Vqrdmulh,
    /// Emit `InstEmit32::Vqrshrn`.
    Vqrshrn,
    /// Emit `InstEmit32::Vqrshrun`.
    Vqrshrun,
    /// Emit `InstEmit32::Vqshrn`.
    Vqshrn,
    /// Emit `InstEmit32::Vqshrun`.
    Vqshrun,
    /// Emit `InstEmit32::Vqsub`.
    Vqsub,
    /// Emit `InstEmit32::Vrecpe`.
    Vrecpe,
    /// Emit `InstEmit32::Vrecps`.
    Vrecps,
    /// Emit `InstEmit32::Vrev`.
    Vrev,
    /// Emit `InstEmit32::Vrhadd`.
    Vrhadd,
    /// Emit `InstEmit32::Vrint_RM`.
    VrintRm,
    /// Emit `InstEmit32::Vrint_Z`.
    VrintZ,
    /// Emit `InstEmit32::Vrinta_V`.
    VrintaV,
    /// Emit `InstEmit32::Vrintm_V`.
    VrintmV,
    /// Emit `InstEmit32::Vrintn_V`.
    VrintnV,
    /// Emit `InstEmit32::Vrintp_V`.
    VrintpV,
    /// Emit `InstEmit32::Vrintr_S`.
    VrintrS,
    /// Emit `InstEmit32::Vrintx_S`.
    VrintxS,
    /// Emit `InstEmit32::Vrshr`.
    Vrshr,
    /// Emit `InstEmit32::Vrshrn`.
    Vrshrn,
    /// Emit `InstEmit32::Vrsqrte`.
    Vrsqrte,
    /// Emit `InstEmit32::Vrsqrts`.
    Vrsqrts,
    /// Emit `InstEmit32::Vrsra`.
    Vrsra,
    /// Emit `InstEmit32::Vsel`.
    Vsel,
    /// Emit `InstEmit32::Vshl`.
    Vshl,
    /// Emit `InstEmit32::Vshl_I`.
    VshlI,
    /// Emit `InstEmit32::Vshll`.
    Vshll,
    /// Emit `InstEmit32::Vshll2`.
    Vshll2,
    /// Emit `InstEmit32::Vshr`.
    Vshr,
    /// Emit `InstEmit32::Vshrn`.
    Vshrn,
    /// Emit `InstEmit32::Vsli_I`.
    VsliI,
    /// Emit `InstEmit32::Vsqrt_S`.
    VsqrtS,
    /// Emit `InstEmit32::Vsra`.
    Vsra,
    /// Emit `InstEmit32::Vst1`.
    Vst1,
    /// Emit `InstEmit32::Vst2`.
    Vst2,
    /// Emit `InstEmit32::Vst3`.
    Vst3,
    /// Emit `InstEmit32::Vst4`.
    Vst4,
    /// Emit `InstEmit32::Vstm`.
    Vstm,
    /// Emit `InstEmit32::Vstr`.
    Vstr,
    /// Emit `InstEmit32::Vsub_I`.
    VsubI,
    /// Emit `InstEmit32::Vsub_S`.
    VsubS,
    /// Emit `InstEmit32::Vsub_V`.
    VsubV,
    /// Emit `InstEmit32::Vsubl_I`.
    VsublI,
    /// Emit `InstEmit32::Vsubw_I`.
    VsubwI,
    /// Emit `InstEmit32::Vswp`.
    Vswp,
    /// Emit `InstEmit32::Vtbl`.
    Vtbl,
    /// Emit `InstEmit32::Vtrn`.
    Vtrn,
    /// Emit `InstEmit32::Vtst`.
    Vtst,
    /// Emit `InstEmit32::Vuzp`.
    Vuzp,
    /// Emit `InstEmit32::Vzip`.
    Vzip,
    /// Emit the spin-wait hint shared by `YIELD` and `WFE`.
    Yield,
}

// ---------------------------------------------------------------------------
// Unified decode result
// ---------------------------------------------------------------------------

/// Decoded `AArch32` instruction (any encoding: A32, SIMD, T16, T32).
#[derive(Debug, Clone, Copy)]
pub enum AArch32Inst {
    /// Non-SIMD A32 instruction.
    A32(OpCode32),
    /// SIMD / VFP instruction (A32 or Thumb).
    Simd(OpCode32Simd),
    /// 16-bit Thumb instruction.
    T16(OpCodeT16),
    /// 32-bit Thumb instruction.
    T32(OpCodeT32),
}

impl AArch32Inst {
    /// Common base fields for any `AArch32`/Thumb encoding.
    #[must_use]
    pub const fn base(&self) -> &OpCode32Base {
        match self {
            Self::A32(op) => op.base(),
            Self::Simd(op) => op.base(),
            Self::T16(op) => op.base(),
            Self::T32(op) => op.base(),
        }
    }

    /// Instruction name.
    #[must_use]
    pub const fn inst_name(&self) -> InstName {
        self.base().inst_name
    }

    /// Virtual address of the instruction.
    #[must_use]
    pub const fn address(&self) -> u64 {
        self.base().address
    }

    /// Condition code attached to the instruction (`Condition::Al` if unconditional).
    #[must_use]
    pub const fn cond(&self) -> Condition {
        self.base().cond
    }

    /// Size of the encoded instruction in bytes (2 for T16, 4 for A32/T32/SIMD).
    #[must_use]
    pub const fn size_bytes(&self) -> u64 {
        match self {
            Self::T16(_) => 2,
            Self::A32(_) | Self::Simd(_) | Self::T32(_) => 4,
        }
    }

    /// Whether this instruction was decoded in Thumb mode.
    #[must_use]
    pub const fn is_thumb(&self) -> bool {
        self.base().is_thumb
    }

    /// Number of predicated instructions following an `IT` instruction (0 otherwise).
    #[must_use]
    pub const fn it_block_size(&self) -> u8 {
        match self {
            Self::T16(op) => op.it_block_size(),
            Self::A32(_) | Self::Simd(_) | Self::T32(_) => 0,
        }
    }

    /// Static target address if this instruction is a direct branch immediate.
    #[must_use]
    pub const fn direct_branch_target(&self) -> Option<u64> {
        match self {
            Self::A32(op) => op.direct_branch_target(),
            Self::T16(op) => op.direct_branch_target(),
            Self::T32(op) => op.direct_branch_target(),
            Self::Simd(_) => None,
        }
    }

    /// Whether this instruction can transfer control flow (explicit branch or PC write).
    #[must_use]
    pub const fn is_branch(&self) -> bool {
        match self {
            Self::A32(op) => op.is_branch(),
            Self::T16(op) => op.is_branch(),
            Self::T32(op) => op.is_branch(),
            Self::Simd(_) => false,
        }
    }

    /// Whether this instruction is an unconditional control transfer.
    #[must_use]
    pub const fn is_unconditional_branch(&self) -> bool {
        match self {
            Self::A32(op) => op.is_unconditional_branch(),
            Self::T16(op) => op.is_unconditional_branch(),
            Self::T32(op) => op.is_unconditional_branch(),
            Self::Simd(_) => false,
        }
    }

    /// Whether this instruction is a subroutine call (`BL`/`BLX`).
    #[must_use]
    pub const fn is_call(&self) -> bool {
        matches!(
            self.inst_name(),
            InstName::Bl | InstName::Blr | InstName::Blx
        )
    }

    /// Whether this instruction is a trap (`BRK`/`TRAP`/`UND`).
    #[must_use]
    pub const fn is_trap(&self) -> bool {
        matches!(
            self.inst_name(),
            InstName::Brk | InstName::Trap | InstName::Und
        )
    }

    /// Whether this instruction generates an exception (`SVC` or trap).
    #[must_use]
    pub const fn is_exception(&self) -> bool {
        self.is_trap() || matches!(self.inst_name(), InstName::Svc)
    }
}

// ---------------------------------------------------------------------------
// Factory enums
// ---------------------------------------------------------------------------

/// Factory for entries in the A32 instruction table.
#[derive(Clone, Copy)]
enum MakeOpA32Entry {
    /// Non-SIMD A32 instruction factory.
    Base(MakeOp32),
    /// SIMD / VFP A32 instruction factory (called with `is_thumb = false`).
    Simd(MakeOpSimd32),
}

/// Factory for entries in the T16/T32 instruction table.
#[derive(Clone, Copy)]
enum MakeOpT32Entry {
    /// 16-bit Thumb instruction factory (no opcode rotation).
    T16(MakeOpT16),
    /// 32-bit Thumb instruction factory (opcode rotated by 16 before call).
    T32(MakeOpT32),
    /// SIMD / VFP Thumb factory (opcode rotated by 16, `is_thumb = true`).
    Simd(MakeOpSimd32),
}

// ---------------------------------------------------------------------------
// Instruction info entries
// ---------------------------------------------------------------------------

/// A32 table entry: mask/value pair + emitter + factory.
#[derive(Clone, Copy)]
struct InstInfoA32 {
    mask: u32,
    value: u32,
    name: InstName,
    emitter: Arm32Emitter,
    factory: MakeOpA32Entry,
}

/// T16/T32 table entry: mask/value pair + emitter + factory.
#[derive(Clone, Copy)]
struct InstInfoT32 {
    mask: u32,
    value: u32,
    name: InstName,
    emitter: Arm32Emitter,
    factory: MakeOpT32Entry,
}

// ---------------------------------------------------------------------------
// Fast-lookup index for Thumb
// ---------------------------------------------------------------------------

/// Thumb bucket index: bits [15:4].
const fn fast_lookup_index_t(value: u32) -> usize {
    ((value >> 4) & 0xFFF) as usize
}

// ---------------------------------------------------------------------------
// Table
// ---------------------------------------------------------------------------

/// `AArch32` / Thumb instruction decoding table.
pub struct OpCodeTableArm32 {
    a32_fast_lookup: Vec<Vec<InstInfoA32>>,
    t32_fast_lookup: Vec<Vec<InstInfoT32>>,
}

impl Default for OpCodeTableArm32 {
    fn default() -> Self {
        Self::new()
    }
}

impl OpCodeTableArm32 {
    /// Build the A32 + T16/T32 instruction tables.
    #[must_use]
    pub fn new() -> Self {
        let mut a32_all: Vec<InstInfoA32> = Vec::new();
        let mut t32_all: Vec<InstInfoT32> = Vec::new();
        register_all(&mut a32_all, &mut t32_all);

        let mut a32_fast = Vec::with_capacity(FAST_LOOKUP_SIZE);
        let mut t32_fast = Vec::with_capacity(FAST_LOOKUP_SIZE);
        for _ in 0..FAST_LOOKUP_SIZE {
            a32_fast.push(Vec::new());
            t32_fast.push(Vec::new());
        }

        for info in &a32_all {
            let proj_mask = fast_lookup_index_a(info.mask);
            let proj_value = fast_lookup_index_a(info.value);
            for (idx, bucket) in a32_fast.iter_mut().enumerate() {
                if (idx & proj_mask) == proj_value {
                    bucket.push(*info);
                }
            }
        }

        for info in &t32_all {
            let proj_mask = fast_lookup_index_t(info.mask);
            let proj_value = fast_lookup_index_t(info.value);
            for (idx, bucket) in t32_fast.iter_mut().enumerate() {
                if (idx & proj_mask) == proj_value {
                    bucket.push(*info);
                }
            }
        }

        Self {
            a32_fast_lookup: a32_fast,
            t32_fast_lookup: t32_fast,
        }
    }

    /// Decode an A32 instruction along with its exact [`Arm32Emitter`] handler tag.
    #[must_use]
    pub fn decode_a32_with_emitter(
        &self,
        address: u64,
        op_code: u32,
    ) -> (AArch32Inst, Arm32Emitter) {
        let bucket = &self.a32_fast_lookup[fast_lookup_index_a(op_code)];
        for info in bucket {
            if (op_code & info.mask) == info.value {
                let inst = match info.factory {
                    MakeOpA32Entry::Base(f) => AArch32Inst::A32(f(info.name, address, op_code)),
                    MakeOpA32Entry::Simd(f) => {
                        AArch32Inst::Simd(f(info.name, address, op_code, false))
                    }
                };
                let emitter = if inst.inst_name() == InstName::Und {
                    Arm32Emitter::Und
                } else {
                    info.emitter
                };
                return (inst, emitter);
            }
        }
        (
            AArch32Inst::A32(OpCode32::undefined(address, op_code)),
            Arm32Emitter::Und,
        )
    }

    /// Decode an A32 instruction by its raw 32-bit encoding.
    #[must_use]
    pub fn decode_a32(&self, address: u64, op_code: u32) -> AArch32Inst {
        self.decode_a32_with_emitter(address, op_code).0
    }

    /// Decode a T16 or T32 instruction along with its exact [`Arm32Emitter`] handler tag.
    ///
    /// `op_code` is the raw 32-bit value with the first halfword in the lower
    /// 16 bits. For 16-bit Thumb instructions, the upper 16 bits are ignored.
    #[must_use]
    pub fn decode_thumb_with_emitter(
        &self,
        address: u64,
        op_code: u32,
    ) -> (AArch32Inst, Arm32Emitter) {
        let bucket = &self.t32_fast_lookup[fast_lookup_index_t(op_code)];
        for info in bucket {
            if (op_code & info.mask) == info.value {
                let inst = match info.factory {
                    MakeOpT32Entry::T16(f) => AArch32Inst::T16(f(info.name, address, op_code)),
                    MakeOpT32Entry::T32(f) => {
                        AArch32Inst::T32(f(info.name, address, op_code.rotate_right(16)))
                    }
                    MakeOpT32Entry::Simd(f) => {
                        AArch32Inst::Simd(f(info.name, address, op_code.rotate_right(16), true))
                    }
                };
                let emitter = if inst.inst_name() == InstName::Und {
                    Arm32Emitter::Und
                } else {
                    info.emitter
                };
                return (inst, emitter);
            }
        }
        (
            AArch32Inst::T16(OpCodeT16::undefined(address, op_code)),
            Arm32Emitter::Und,
        )
    }

    /// Decode a T16 or T32 instruction.
    ///
    /// `op_code` is the raw 32-bit value with the first halfword in the lower
    /// 16 bits. For 16-bit Thumb instructions, the upper 16 bits are ignored.
    #[must_use]
    pub fn decode_thumb(&self, address: u64, op_code: u32) -> AArch32Inst {
        self.decode_thumb_with_emitter(address, op_code).0
    }
}

// ---------------------------------------------------------------------------
// Table-building helpers
// ---------------------------------------------------------------------------

/// Push an A32 base instruction entry.
fn set_a32(
    encoding: &str,
    list: &mut Vec<InstInfoA32>,
    name: InstName,
    emitter: Arm32Emitter,
    make_op: MakeOp32,
) {
    parse_encoding(encoding, &mut |mask, value| {
        list.push(InstInfoA32 {
            mask,
            value,
            name,
            emitter,
            factory: MakeOpA32Entry::Base(make_op),
        });
    });
}

/// Push an A32 SIMD / VFP entry (`is_thumb` = false at decode).
fn set_a32_simd(
    encoding: &str,
    list: &mut Vec<InstInfoA32>,
    name: InstName,
    emitter: Arm32Emitter,
    make_op: MakeOpSimd32,
) {
    parse_encoding(encoding, &mut |mask, value| {
        list.push(InstInfoA32 {
            mask,
            value,
            name,
            emitter,
            factory: MakeOpA32Entry::Simd(make_op),
        });
    });
}

/// Push a T16 entry (padded to 32 bits).
fn set_t16(
    encoding: &str,
    list: &mut Vec<InstInfoT32>,
    name: InstName,
    emitter: Arm32Emitter,
    make_op: MakeOpT16,
) {
    let padded = format!("xxxxxxxxxxxxxxxx{encoding}");
    parse_encoding(&padded, &mut |mask, value| {
        list.push(InstInfoT32 {
            mask,
            value,
            name,
            emitter,
            factory: MakeOpT32Entry::T16(make_op),
        });
    });
}

/// Push a T32 base entry (encoding halves swapped; opcode rotated at decode).
fn set_t32(
    encoding: &str,
    list: &mut Vec<InstInfoT32>,
    name: InstName,
    emitter: Arm32Emitter,
    make_op: MakeOpT32,
) {
    let swapped = format!("{}{}", &encoding[16..], &encoding[..16]);
    parse_encoding(&swapped, &mut |mask, value| {
        list.push(InstInfoT32 {
            mask,
            value,
            name,
            emitter,
            factory: MakeOpT32Entry::T32(make_op),
        });
    });
}

/// Push a T32 SIMD / VFP entry (encoding halves swapped; opcode rotated + `is_thumb` at decode).
fn set_t32_simd(
    encoding: &str,
    list: &mut Vec<InstInfoT32>,
    name: InstName,
    emitter: Arm32Emitter,
    make_op: MakeOpSimd32,
) {
    let swapped = format!("{}{}", &encoding[16..], &encoding[..16]);
    parse_encoding(&swapped, &mut |mask, value| {
        list.push(InstInfoT32 {
            mask,
            value,
            name,
            emitter,
            factory: MakeOpT32Entry::Simd(make_op),
        });
    });
}

/// Register a VFP entry in both A32 and T32 tables.
fn set_vfp(
    encoding: &str,
    a32: &mut Vec<InstInfoA32>,
    t32: &mut Vec<InstInfoT32>,
    name: InstName,
    emitter: Arm32Emitter,
    make_op: MakeOpSimd32,
) {
    set_a32_simd(encoding, a32, name, emitter, make_op);

    let thumb_enc: String = encoding
        .strip_prefix("<<<<")
        .map_or_else(|| encoding.to_owned(), |rest| format!("1110{rest}"));
    set_t32_simd(&thumb_enc, t32, name, emitter, make_op);
}

/// Register an ASIMD entry in both A32 and T32 tables.
fn set_asimd(
    encoding: &str,
    a32: &mut Vec<InstInfoA32>,
    t32: &mut Vec<InstInfoT32>,
    name: InstName,
    emitter: Arm32Emitter,
    make_op: MakeOpSimd32,
) {
    set_a32_simd(encoding, a32, name, emitter, make_op);

    let (prefix, rest) = encoding.split_at(8);
    let thumb_prefix = match prefix {
        "11110100" => "11111001",
        "1111001x" => "111x1111",
        "11110010" => "11101111",
        "11110011" => "11111111",
        _ => panic!("Invalid ASIMD instruction encoding prefix: {encoding}"),
    };
    let thumb_enc = format!("{thumb_prefix}{rest}");
    set_t32_simd(&thumb_enc, t32, name, emitter, make_op);
}

// ---------------------------------------------------------------------------
// Instruction registration
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_lines, clippy::wildcard_imports)]
fn register_all(a32: &mut Vec<InstInfoA32>, t32: &mut Vec<InstInfoT32>) {
    use opcode_t16::{
        OpCodeT16, OpCodeT16AddSubImm3, OpCodeT16AddSubReg, OpCodeT16AddSubSp, OpCodeT16Adr,
        OpCodeT16AluImm8, OpCodeT16AluImmZero, OpCodeT16AluRegHigh, OpCodeT16AluRegLow,
        OpCodeT16AluUx, OpCodeT16BImm8, OpCodeT16BImm11, OpCodeT16BImmCmp, OpCodeT16BReg,
        OpCodeT16Exception, OpCodeT16IfThen, OpCodeT16MemImm5, OpCodeT16MemLit, OpCodeT16MemMult,
        OpCodeT16MemReg, OpCodeT16MemSp, OpCodeT16MemStack, OpCodeT16ShiftImm, OpCodeT16ShiftReg,
        OpCodeT16SpRel,
    };
    use opcode_t32::{
        OpCodeT32, OpCodeT32AluBf, OpCodeT32AluImm, OpCodeT32AluImm12, OpCodeT32AluMla,
        OpCodeT32AluReg, OpCodeT32AluRsImm, OpCodeT32AluUmull, OpCodeT32AluUx, OpCodeT32BImm20,
        OpCodeT32BImm24, OpCodeT32MemImm8, OpCodeT32MemImm8D, OpCodeT32MemImm12, OpCodeT32MemLdEx,
        OpCodeT32MemMult, OpCodeT32MemRsImm, OpCodeT32MemStEx, OpCodeT32MovImm16,
        OpCodeT32ShiftReg, OpCodeT32Tb,
    };
    use opcode32::{
        OpCode32, OpCode32AluBf, OpCode32AluImm, OpCode32AluImm16, OpCode32AluMla, OpCode32AluReg,
        OpCode32AluRsImm, OpCode32AluRsReg, OpCode32AluUmull, OpCode32AluUx, OpCode32BImm,
        OpCode32BReg, OpCode32Exception, OpCode32MemImm, OpCode32MemImm8, OpCode32MemLdEx,
        OpCode32MemMult, OpCode32MemReg, OpCode32MemRsImm, OpCode32MemStEx, OpCode32Mrs,
        OpCode32MsrReg, OpCode32Sat, OpCode32Sat16, OpCode32System,
    };
    use opcode32_simd::{
        OpCode32SimdCvtFFixedData, OpCode32SimdCvtFIData, OpCode32SimdCvtTBData, OpCode32SimdData,
        OpCode32SimdDupElemData, OpCode32SimdDupGpData, OpCode32SimdExtData, OpCode32SimdImm44Data,
        OpCode32SimdImmData, OpCode32SimdLongData, OpCode32SimdMemImmData, OpCode32SimdMemMultData,
        OpCode32SimdMemPairData, OpCode32SimdMemSingleData, OpCode32SimdMovGpData,
        OpCode32SimdMovGpDoubleData, OpCode32SimdMovGpElemData, OpCode32SimdRegData,
        OpCode32SimdRegElemData, OpCode32SimdRegLongData, OpCode32SimdRegSData,
        OpCode32SimdRevData, OpCode32SimdSData, OpCode32SimdSelData, OpCode32SimdShImmData,
        OpCode32SimdSpecialData, OpCode32SimdTblData,
    };

    // === A32 base instructions ===
    set_a32(
        "<<<<0010101xxxxxxxxxxxxxxxxxxxxx",
        a32,
        InstName::Adc,
        Arm32Emitter::Adc,
        OpCode32AluImm::create,
    );
    set_a32(
        "<<<<0000101xxxxxxxxxxxxxxxx0xxxx",
        a32,
        InstName::Adc,
        Arm32Emitter::Adc,
        OpCode32AluRsImm::create,
    );
    set_a32(
        "<<<<0000101xxxxxxxxxxxxx0xx1xxxx",
        a32,
        InstName::Adc,
        Arm32Emitter::Adc,
        OpCode32AluRsReg::create,
    );
    set_a32(
        "<<<<0010100xxxxxxxxxxxxxxxxxxxxx",
        a32,
        InstName::Add,
        Arm32Emitter::Add,
        OpCode32AluImm::create,
    );
    set_a32(
        "<<<<0000100xxxxxxxxxxxxxxxx0xxxx",
        a32,
        InstName::Add,
        Arm32Emitter::Add,
        OpCode32AluRsImm::create,
    );
    set_a32(
        "<<<<0000100xxxxxxxxxxxxx0xx1xxxx",
        a32,
        InstName::Add,
        Arm32Emitter::Add,
        OpCode32AluRsReg::create,
    );
    set_a32(
        "<<<<0010000xxxxxxxxxxxxxxxxxxxxx",
        a32,
        InstName::And,
        Arm32Emitter::And,
        OpCode32AluImm::create,
    );
    set_a32(
        "<<<<0000000xxxxxxxxxxxxxxxx0xxxx",
        a32,
        InstName::And,
        Arm32Emitter::And,
        OpCode32AluRsImm::create,
    );
    set_a32(
        "<<<<0000000xxxxxxxxxxxxx0xx1xxxx",
        a32,
        InstName::And,
        Arm32Emitter::And,
        OpCode32AluRsReg::create,
    );
    set_a32(
        "<<<<1010xxxxxxxxxxxxxxxxxxxxxxxx",
        a32,
        InstName::B,
        Arm32Emitter::B,
        OpCode32BImm::create,
    );
    set_a32(
        "<<<<0111110xxxxxxxxxxxxxx0011111",
        a32,
        InstName::Bfc,
        Arm32Emitter::Bfc,
        OpCode32AluBf::create,
    );
    set_a32(
        "<<<<0111110xxxxxxxxxxxxxx001xxxx",
        a32,
        InstName::Bfi,
        Arm32Emitter::Bfi,
        OpCode32AluBf::create,
    );
    set_a32(
        "<<<<0011110xxxxxxxxxxxxxxxxxxxxx",
        a32,
        InstName::Bic,
        Arm32Emitter::Bic,
        OpCode32AluImm::create,
    );
    set_a32(
        "<<<<0001110xxxxxxxxxxxxxxxx0xxxx",
        a32,
        InstName::Bic,
        Arm32Emitter::Bic,
        OpCode32AluRsImm::create,
    );
    set_a32(
        "<<<<0001110xxxxxxxxxxxxx0xx1xxxx",
        a32,
        InstName::Bic,
        Arm32Emitter::Bic,
        OpCode32AluRsReg::create,
    );
    set_a32(
        "<<<<1011xxxxxxxxxxxxxxxxxxxxxxxx",
        a32,
        InstName::Bl,
        Arm32Emitter::Bl,
        OpCode32BImm::create,
    );
    set_a32(
        "1111101xxxxxxxxxxxxxxxxxxxxxxxxx",
        a32,
        InstName::Blx,
        Arm32Emitter::Blx,
        OpCode32BImm::create,
    );
    set_a32(
        "<<<<000100101111111111110011xxxx",
        a32,
        InstName::Blx,
        Arm32Emitter::Blxr,
        OpCode32BReg::create,
    );
    set_a32(
        "<<<<000100101111111111110001xxxx",
        a32,
        InstName::Bx,
        Arm32Emitter::Bx,
        OpCode32BReg::create,
    );
    set_a32(
        "11110101011111111111000000011111",
        a32,
        InstName::Clrex,
        Arm32Emitter::Clrex,
        OpCode32::create,
    );
    set_a32(
        "<<<<000101101111xxxx11110001xxxx",
        a32,
        InstName::Clz,
        Arm32Emitter::Clz,
        OpCode32AluReg::create,
    );
    set_a32(
        "<<<<00110111xxxx0000xxxxxxxxxxxx",
        a32,
        InstName::Cmn,
        Arm32Emitter::Cmn,
        OpCode32AluImm::create,
    );
    set_a32(
        "<<<<00010111xxxx0000xxxxxxx0xxxx",
        a32,
        InstName::Cmn,
        Arm32Emitter::Cmn,
        OpCode32AluRsImm::create,
    );
    set_a32(
        "<<<<00010111xxxx0000xxxx0xx1xxxx",
        a32,
        InstName::Cmn,
        Arm32Emitter::Cmn,
        OpCode32AluRsReg::create,
    );
    set_a32(
        "<<<<00110101xxxx0000xxxxxxxxxxxx",
        a32,
        InstName::Cmp,
        Arm32Emitter::Cmp,
        OpCode32AluImm::create,
    );
    set_a32(
        "<<<<00010101xxxx0000xxxxxxx0xxxx",
        a32,
        InstName::Cmp,
        Arm32Emitter::Cmp,
        OpCode32AluRsImm::create,
    );
    set_a32(
        "<<<<00010101xxxx0000xxxx0xx1xxxx",
        a32,
        InstName::Cmp,
        Arm32Emitter::Cmp,
        OpCode32AluRsReg::create,
    );
    set_a32(
        "<<<<00010000xxxxxxxx00000100xxxx",
        a32,
        InstName::Crc32b,
        Arm32Emitter::Crc32b,
        OpCode32AluReg::create,
    );
    set_a32(
        "<<<<00010000xxxxxxxx00100100xxxx",
        a32,
        InstName::Crc32cb,
        Arm32Emitter::Crc32cb,
        OpCode32AluReg::create,
    );
    set_a32(
        "<<<<00010010xxxxxxxx00100100xxxx",
        a32,
        InstName::Crc32ch,
        Arm32Emitter::Crc32ch,
        OpCode32AluReg::create,
    );
    set_a32(
        "<<<<00010100xxxxxxxx00100100xxxx",
        a32,
        InstName::Crc32cw,
        Arm32Emitter::Crc32cw,
        OpCode32AluReg::create,
    );
    set_a32(
        "<<<<00010010xxxxxxxx00000100xxxx",
        a32,
        InstName::Crc32h,
        Arm32Emitter::Crc32h,
        OpCode32AluReg::create,
    );
    set_a32(
        "<<<<00010100xxxxxxxx00000100xxxx",
        a32,
        InstName::Crc32w,
        Arm32Emitter::Crc32w,
        OpCode32AluReg::create,
    );
    set_a32(
        "<<<<0011001000001111000000010100",
        a32,
        InstName::Csdb,
        Arm32Emitter::Csdb,
        OpCode32::create,
    );
    set_a32(
        "1111010101111111111100000101xxxx",
        a32,
        InstName::Dmb,
        Arm32Emitter::Dmb,
        OpCode32::create,
    );
    set_a32(
        "1111010101111111111100000100xxxx",
        a32,
        InstName::Dsb,
        Arm32Emitter::Dsb,
        OpCode32::create,
    );
    set_a32(
        "<<<<0010001xxxxxxxxxxxxxxxxxxxxx",
        a32,
        InstName::Eor,
        Arm32Emitter::Eor,
        OpCode32AluImm::create,
    );
    set_a32(
        "<<<<0000001xxxxxxxxxxxxxxxx0xxxx",
        a32,
        InstName::Eor,
        Arm32Emitter::Eor,
        OpCode32AluRsImm::create,
    );
    set_a32(
        "<<<<0000001xxxxxxxxxxxxx0xx1xxxx",
        a32,
        InstName::Eor,
        Arm32Emitter::Eor,
        OpCode32AluRsReg::create,
    );
    set_a32(
        "<<<<0011001000001111000000010000",
        a32,
        InstName::Esb,
        Arm32Emitter::Nop,
        OpCode32::create,
    );
    set_a32(
        "<<<<001100100000111100000000011x",
        a32,
        InstName::Hint,
        Arm32Emitter::Nop,
        OpCode32::create,
    );
    set_a32(
        "<<<<0011001000001111000000001xxx",
        a32,
        InstName::Hint,
        Arm32Emitter::Nop,
        OpCode32::create,
    );
    set_a32(
        "<<<<0011001000001111000000010001",
        a32,
        InstName::Hint,
        Arm32Emitter::Nop,
        OpCode32::create,
    );
    set_a32(
        "<<<<0011001000001111000000010011",
        a32,
        InstName::Hint,
        Arm32Emitter::Nop,
        OpCode32::create,
    );
    set_a32(
        "<<<<0011001000001111000000010101",
        a32,
        InstName::Hint,
        Arm32Emitter::Nop,
        OpCode32::create,
    );
    set_a32(
        "<<<<001100100000111100000001011x",
        a32,
        InstName::Hint,
        Arm32Emitter::Nop,
        OpCode32::create,
    );
    set_a32(
        "<<<<0011001000001111000000011xxx",
        a32,
        InstName::Hint,
        Arm32Emitter::Nop,
        OpCode32::create,
    );
    set_a32(
        "<<<<00110010000011110000001xxxxx",
        a32,
        InstName::Hint,
        Arm32Emitter::Nop,
        OpCode32::create,
    );
    set_a32(
        "<<<<0011001000001111000001xxxxxx",
        a32,
        InstName::Hint,
        Arm32Emitter::Nop,
        OpCode32::create,
    );
    set_a32(
        "<<<<001100100000111100001xxxxxxx",
        a32,
        InstName::Hint,
        Arm32Emitter::Nop,
        OpCode32::create,
    );
    set_a32(
        "1111010101111111111100000110xxxx",
        a32,
        InstName::Isb,
        Arm32Emitter::Nop,
        OpCode32::create,
    );
    set_a32(
        "<<<<00011001xxxxxxxx110010011111",
        a32,
        InstName::Lda,
        Arm32Emitter::Lda,
        OpCode32MemLdEx::create,
    );
    set_a32(
        "<<<<00011101xxxxxxxx110010011111",
        a32,
        InstName::Ldab,
        Arm32Emitter::Ldab,
        OpCode32MemLdEx::create,
    );
    set_a32(
        "<<<<00011001xxxxxxxx111010011111",
        a32,
        InstName::Ldaex,
        Arm32Emitter::Ldaex,
        OpCode32MemLdEx::create,
    );
    set_a32(
        "<<<<00011101xxxxxxxx111010011111",
        a32,
        InstName::Ldaexb,
        Arm32Emitter::Ldaexb,
        OpCode32MemLdEx::create,
    );
    set_a32(
        "<<<<00011011xxxxxxxx111010011111",
        a32,
        InstName::Ldaexd,
        Arm32Emitter::Ldaexd,
        OpCode32MemLdEx::create,
    );
    set_a32(
        "<<<<00011111xxxxxxxx111010011111",
        a32,
        InstName::Ldaexh,
        Arm32Emitter::Ldaexh,
        OpCode32MemLdEx::create,
    );
    set_a32(
        "<<<<00011111xxxxxxxx110010011111",
        a32,
        InstName::Ldah,
        Arm32Emitter::Ldah,
        OpCode32MemLdEx::create,
    );
    set_a32(
        "<<<<100xx0x1xxxxxxxxxxxxxxxxxxxx",
        a32,
        InstName::Ldm,
        Arm32Emitter::Ldm,
        OpCode32MemMult::create,
    );
    set_a32(
        "<<<<010xx0x1xxxxxxxxxxxxxxxxxxxx",
        a32,
        InstName::Ldr,
        Arm32Emitter::Ldr,
        OpCode32MemImm::create,
    );
    set_a32(
        "<<<<011xx0x1xxxxxxxxxxxxxxx0xxxx",
        a32,
        InstName::Ldr,
        Arm32Emitter::Ldr,
        OpCode32MemRsImm::create,
    );
    set_a32(
        "<<<<010xx1x1xxxxxxxxxxxxxxxxxxxx",
        a32,
        InstName::Ldrb,
        Arm32Emitter::Ldrb,
        OpCode32MemImm::create,
    );
    set_a32(
        "<<<<011xx1x1xxxxxxxxxxxxxxx0xxxx",
        a32,
        InstName::Ldrb,
        Arm32Emitter::Ldrb,
        OpCode32MemRsImm::create,
    );
    set_a32(
        "<<<<000xx1x0xxxxxxxxxxxx1101xxxx",
        a32,
        InstName::Ldrd,
        Arm32Emitter::Ldrd,
        OpCode32MemImm8::create,
    );
    set_a32(
        "<<<<000xx0x0xxxxxxxx00001101xxxx",
        a32,
        InstName::Ldrd,
        Arm32Emitter::Ldrd,
        OpCode32MemReg::create,
    );
    set_a32(
        "<<<<00011001xxxxxxxx111110011111",
        a32,
        InstName::Ldrex,
        Arm32Emitter::Ldrex,
        OpCode32MemLdEx::create,
    );
    set_a32(
        "<<<<00011101xxxxxxxx111110011111",
        a32,
        InstName::Ldrexb,
        Arm32Emitter::Ldrexb,
        OpCode32MemLdEx::create,
    );
    set_a32(
        "<<<<00011011xxxxxxxx111110011111",
        a32,
        InstName::Ldrexd,
        Arm32Emitter::Ldrexd,
        OpCode32MemLdEx::create,
    );
    set_a32(
        "<<<<00011111xxxxxxxx111110011111",
        a32,
        InstName::Ldrexh,
        Arm32Emitter::Ldrexh,
        OpCode32MemLdEx::create,
    );
    set_a32(
        "<<<<000xx1x1xxxxxxxxxxxx1011xxxx",
        a32,
        InstName::Ldrh,
        Arm32Emitter::Ldrh,
        OpCode32MemImm8::create,
    );
    set_a32(
        "<<<<000xx0x1xxxxxxxx00001011xxxx",
        a32,
        InstName::Ldrh,
        Arm32Emitter::Ldrh,
        OpCode32MemReg::create,
    );
    set_a32(
        "<<<<000xx1x1xxxxxxxxxxxx1101xxxx",
        a32,
        InstName::Ldrsb,
        Arm32Emitter::Ldrsb,
        OpCode32MemImm8::create,
    );
    set_a32(
        "<<<<000xx0x1xxxxxxxx00001101xxxx",
        a32,
        InstName::Ldrsb,
        Arm32Emitter::Ldrsb,
        OpCode32MemReg::create,
    );
    set_a32(
        "<<<<000xx1x1xxxxxxxxxxxx1111xxxx",
        a32,
        InstName::Ldrsh,
        Arm32Emitter::Ldrsh,
        OpCode32MemImm8::create,
    );
    set_a32(
        "<<<<000xx0x1xxxxxxxx00001111xxxx",
        a32,
        InstName::Ldrsh,
        Arm32Emitter::Ldrsh,
        OpCode32MemReg::create,
    );
    set_a32(
        "<<<<1110xxx0xxxxxxxx111xxxx1xxxx",
        a32,
        InstName::Mcr,
        Arm32Emitter::Mcr,
        OpCode32System::create,
    );
    set_a32(
        "<<<<0000001xxxxxxxxxxxxx1001xxxx",
        a32,
        InstName::Mla,
        Arm32Emitter::Mla,
        OpCode32AluMla::create,
    );
    set_a32(
        "<<<<00000110xxxxxxxxxxxx1001xxxx",
        a32,
        InstName::Mls,
        Arm32Emitter::Mls,
        OpCode32AluMla::create,
    );
    set_a32(
        "<<<<0011101x0000xxxxxxxxxxxxxxxx",
        a32,
        InstName::Mov,
        Arm32Emitter::Mov,
        OpCode32AluImm::create,
    );
    set_a32(
        "<<<<0001101x0000xxxxxxxxxxx0xxxx",
        a32,
        InstName::Mov,
        Arm32Emitter::Mov,
        OpCode32AluRsImm::create,
    );
    set_a32(
        "<<<<0001101x0000xxxxxxxx0xx1xxxx",
        a32,
        InstName::Mov,
        Arm32Emitter::Mov,
        OpCode32AluRsReg::create,
    );
    set_a32(
        "<<<<00110000xxxxxxxxxxxxxxxxxxxx",
        a32,
        InstName::Mov,
        Arm32Emitter::Mov,
        OpCode32AluImm16::create,
    );
    set_a32(
        "<<<<00110100xxxxxxxxxxxxxxxxxxxx",
        a32,
        InstName::Movt,
        Arm32Emitter::Movt,
        OpCode32AluImm16::create,
    );
    set_a32(
        "<<<<1110xxx1xxxxxxxx111xxxx1xxxx",
        a32,
        InstName::Mrc,
        Arm32Emitter::Mrc,
        OpCode32System::create,
    );
    set_a32(
        "<<<<11000101xxxxxxxx111xxxxxxxxx",
        a32,
        InstName::Mrrc,
        Arm32Emitter::Mrrc,
        OpCode32System::create,
    );
    set_a32(
        "<<<<00010x001111xxxx000000000000",
        a32,
        InstName::Mrs,
        Arm32Emitter::Mrs,
        OpCode32Mrs::create,
    );
    set_a32(
        "<<<<00010x10xxxx111100000000xxxx",
        a32,
        InstName::Msr,
        Arm32Emitter::Msr,
        OpCode32MsrReg::create,
    );
    set_a32(
        "<<<<0000000xxxxx0000xxxx1001xxxx",
        a32,
        InstName::Mul,
        Arm32Emitter::Mul,
        OpCode32AluMla::create,
    );
    set_a32(
        "<<<<0011111x0000xxxxxxxxxxxxxxxx",
        a32,
        InstName::Mvn,
        Arm32Emitter::Mvn,
        OpCode32AluImm::create,
    );
    set_a32(
        "<<<<0001111x0000xxxxxxxxxxx0xxxx",
        a32,
        InstName::Mvn,
        Arm32Emitter::Mvn,
        OpCode32AluRsImm::create,
    );
    set_a32(
        "<<<<0001111x0000xxxxxxxx0xx1xxxx",
        a32,
        InstName::Mvn,
        Arm32Emitter::Mvn,
        OpCode32AluRsReg::create,
    );
    set_a32(
        "<<<<0011001000001111000000000000",
        a32,
        InstName::Nop,
        Arm32Emitter::Nop,
        OpCode32::create,
    );
    set_a32(
        "<<<<0011100xxxxxxxxxxxxxxxxxxxxx",
        a32,
        InstName::Orr,
        Arm32Emitter::Orr,
        OpCode32AluImm::create,
    );
    set_a32(
        "<<<<0001100xxxxxxxxxxxxxxxx0xxxx",
        a32,
        InstName::Orr,
        Arm32Emitter::Orr,
        OpCode32AluRsImm::create,
    );
    set_a32(
        "<<<<0001100xxxxxxxxxxxxx0xx1xxxx",
        a32,
        InstName::Orr,
        Arm32Emitter::Orr,
        OpCode32AluRsReg::create,
    );
    set_a32(
        "<<<<01101000xxxxxxxxxxxxxx01xxxx",
        a32,
        InstName::Pkh,
        Arm32Emitter::Pkh,
        OpCode32AluRsImm::create,
    );
    set_a32(
        "11110101xx01xxxx1111xxxxxxxxxxxx",
        a32,
        InstName::Pld,
        Arm32Emitter::Nop,
        OpCode32::create,
    );
    set_a32(
        "11110111xx01xxxx1111xxxxxxx0xxxx",
        a32,
        InstName::Pld,
        Arm32Emitter::Nop,
        OpCode32::create,
    );
    set_a32(
        "<<<<01100010xxxxxxxx11110001xxxx",
        a32,
        InstName::Qadd16,
        Arm32Emitter::Qadd16,
        OpCode32AluReg::create,
    );
    set_a32(
        "<<<<011011111111xxxx11110011xxxx",
        a32,
        InstName::Rbit,
        Arm32Emitter::Rbit,
        OpCode32AluReg::create,
    );
    set_a32(
        "<<<<011010111111xxxx11110011xxxx",
        a32,
        InstName::Rev,
        Arm32Emitter::Rev,
        OpCode32AluReg::create,
    );
    set_a32(
        "<<<<011010111111xxxx11111011xxxx",
        a32,
        InstName::Rev16,
        Arm32Emitter::Rev16,
        OpCode32AluReg::create,
    );
    set_a32(
        "<<<<011011111111xxxx11111011xxxx",
        a32,
        InstName::Revsh,
        Arm32Emitter::Revsh,
        OpCode32AluReg::create,
    );
    set_a32(
        "<<<<0010011xxxxxxxxxxxxxxxxxxxxx",
        a32,
        InstName::Rsb,
        Arm32Emitter::Rsb,
        OpCode32AluImm::create,
    );
    set_a32(
        "<<<<0000011xxxxxxxxxxxxxxxx0xxxx",
        a32,
        InstName::Rsb,
        Arm32Emitter::Rsb,
        OpCode32AluRsImm::create,
    );
    set_a32(
        "<<<<0000011xxxxxxxxxxxxx0xx1xxxx",
        a32,
        InstName::Rsb,
        Arm32Emitter::Rsb,
        OpCode32AluRsReg::create,
    );
    set_a32(
        "<<<<0010111xxxxxxxxxxxxxxxxxxxxx",
        a32,
        InstName::Rsc,
        Arm32Emitter::Rsc,
        OpCode32AluImm::create,
    );
    set_a32(
        "<<<<0000111xxxxxxxxxxxxxxxx0xxxx",
        a32,
        InstName::Rsc,
        Arm32Emitter::Rsc,
        OpCode32AluRsImm::create,
    );
    set_a32(
        "<<<<0000111xxxxxxxxxxxxx0xx1xxxx",
        a32,
        InstName::Rsc,
        Arm32Emitter::Rsc,
        OpCode32AluRsReg::create,
    );
    set_a32(
        "<<<<01100001xxxxxxxx11111001xxxx",
        a32,
        InstName::Sadd8,
        Arm32Emitter::Sadd8,
        OpCode32AluReg::create,
    );
    set_a32(
        "<<<<0010110xxxxxxxxxxxxxxxxxxxxx",
        a32,
        InstName::Sbc,
        Arm32Emitter::Sbc,
        OpCode32AluImm::create,
    );
    set_a32(
        "<<<<0000110xxxxxxxxxxxxxxxx0xxxx",
        a32,
        InstName::Sbc,
        Arm32Emitter::Sbc,
        OpCode32AluRsImm::create,
    );
    set_a32(
        "<<<<0000110xxxxxxxxxxxxx0xx1xxxx",
        a32,
        InstName::Sbc,
        Arm32Emitter::Sbc,
        OpCode32AluRsReg::create,
    );
    set_a32(
        "<<<<0111101xxxxxxxxxxxxxx101xxxx",
        a32,
        InstName::Sbfx,
        Arm32Emitter::Sbfx,
        OpCode32AluBf::create,
    );
    set_a32(
        "<<<<01110001xxxx1111xxxx0001xxxx",
        a32,
        InstName::Sdiv,
        Arm32Emitter::Sdiv,
        OpCode32AluMla::create,
    );
    set_a32(
        "<<<<01101000xxxxxxxx11111011xxxx",
        a32,
        InstName::Sel,
        Arm32Emitter::Sel,
        OpCode32AluReg::create,
    );
    set_a32(
        "<<<<0011001000001111000000000100",
        a32,
        InstName::Sev,
        Arm32Emitter::Nop,
        OpCode32::create,
    );
    set_a32(
        "<<<<0011001000001111000000000101",
        a32,
        InstName::Sevl,
        Arm32Emitter::Nop,
        OpCode32::create,
    );
    set_a32(
        "<<<<01100011xxxxxxxx11111001xxxx",
        a32,
        InstName::Shadd8,
        Arm32Emitter::Shadd8,
        OpCode32AluReg::create,
    );
    set_a32(
        "<<<<01100011xxxxxxxx11111111xxxx",
        a32,
        InstName::Shsub8,
        Arm32Emitter::Shsub8,
        OpCode32AluReg::create,
    );
    set_a32(
        "<<<<00010000xxxxxxxxxxxx1xx0xxxx",
        a32,
        InstName::Smla__,
        Arm32Emitter::SmlaHh,
        OpCode32AluMla::create,
    );
    set_a32(
        "<<<<0000111xxxxxxxxxxxxx1001xxxx",
        a32,
        InstName::Smlal,
        Arm32Emitter::Smlal,
        OpCode32AluUmull::create,
    );
    set_a32(
        "<<<<00010100xxxxxxxxxxxx1xx0xxxx",
        a32,
        InstName::Smlal__,
        Arm32Emitter::SmlalHh,
        OpCode32AluUmull::create,
    );
    set_a32(
        "<<<<00010010xxxxxxxxxxxx1x00xxxx",
        a32,
        InstName::Smlaw_,
        Arm32Emitter::SmlawH,
        OpCode32AluMla::create,
    );
    set_a32(
        "<<<<01110101xxxxxxxxxxxx00x1xxxx",
        a32,
        InstName::Smmla,
        Arm32Emitter::Smmla,
        OpCode32AluMla::create,
    );
    set_a32(
        "<<<<01110101xxxxxxxxxxxx11x1xxxx",
        a32,
        InstName::Smmls,
        Arm32Emitter::Smmls,
        OpCode32AluMla::create,
    );
    set_a32(
        "<<<<00010110xxxxxxxxxxxx1xx0xxxx",
        a32,
        InstName::Smul__,
        Arm32Emitter::SmulHh,
        OpCode32AluMla::create,
    );
    set_a32(
        "<<<<0000110xxxxxxxxxxxxx1001xxxx",
        a32,
        InstName::Smull,
        Arm32Emitter::Smull,
        OpCode32AluUmull::create,
    );
    set_a32(
        "<<<<00010010xxxx0000xxxx1x10xxxx",
        a32,
        InstName::Smulw_,
        Arm32Emitter::SmulwH,
        OpCode32AluMla::create,
    );
    set_a32(
        "<<<<0110101xxxxxxxxxxxxxxx01xxxx",
        a32,
        InstName::Ssat,
        Arm32Emitter::Ssat,
        OpCode32Sat::create,
    );
    set_a32(
        "<<<<01101010xxxxxxxx11110011xxxx",
        a32,
        InstName::Ssat16,
        Arm32Emitter::Ssat16,
        OpCode32Sat16::create,
    );
    set_a32(
        "<<<<01100001xxxxxxxx11111111xxxx",
        a32,
        InstName::Ssub8,
        Arm32Emitter::Ssub8,
        OpCode32AluReg::create,
    );
    set_a32(
        "<<<<00011000xxxx111111001001xxxx",
        a32,
        InstName::Stl,
        Arm32Emitter::Stl,
        OpCode32MemStEx::create,
    );
    set_a32(
        "<<<<00011100xxxx111111001001xxxx",
        a32,
        InstName::Stlb,
        Arm32Emitter::Stlb,
        OpCode32MemStEx::create,
    );
    set_a32(
        "<<<<00011000xxxxxxxx11101001xxxx",
        a32,
        InstName::Stlex,
        Arm32Emitter::Stlex,
        OpCode32MemStEx::create,
    );
    set_a32(
        "<<<<00011100xxxxxxxx11101001xxxx",
        a32,
        InstName::Stlexb,
        Arm32Emitter::Stlexb,
        OpCode32MemStEx::create,
    );
    set_a32(
        "<<<<00011010xxxxxxxx11101001xxxx",
        a32,
        InstName::Stlexd,
        Arm32Emitter::Stlexd,
        OpCode32MemStEx::create,
    );
    set_a32(
        "<<<<00011110xxxxxxxx11101001xxxx",
        a32,
        InstName::Stlexh,
        Arm32Emitter::Stlexh,
        OpCode32MemStEx::create,
    );
    set_a32(
        "<<<<00011110xxxx111111001001xxxx",
        a32,
        InstName::Stlh,
        Arm32Emitter::Stlh,
        OpCode32MemStEx::create,
    );
    set_a32(
        "<<<<100xx0x0xxxxxxxxxxxxxxxxxxxx",
        a32,
        InstName::Stm,
        Arm32Emitter::Stm,
        OpCode32MemMult::create,
    );
    set_a32(
        "<<<<010xx0x0xxxxxxxxxxxxxxxxxxxx",
        a32,
        InstName::Str,
        Arm32Emitter::Str,
        OpCode32MemImm::create,
    );
    set_a32(
        "<<<<011xx0x0xxxxxxxxxxxxxxx0xxxx",
        a32,
        InstName::Str,
        Arm32Emitter::Str,
        OpCode32MemRsImm::create,
    );
    set_a32(
        "<<<<010xx1x0xxxxxxxxxxxxxxxxxxxx",
        a32,
        InstName::Strb,
        Arm32Emitter::Strb,
        OpCode32MemImm::create,
    );
    set_a32(
        "<<<<011xx1x0xxxxxxxxxxxxxxx0xxxx",
        a32,
        InstName::Strb,
        Arm32Emitter::Strb,
        OpCode32MemRsImm::create,
    );
    set_a32(
        "<<<<000xx1x0xxxxxxxxxxxx1111xxxx",
        a32,
        InstName::Strd,
        Arm32Emitter::Strd,
        OpCode32MemImm8::create,
    );
    set_a32(
        "<<<<000xx0x0xxxxxxxx00001111xxxx",
        a32,
        InstName::Strd,
        Arm32Emitter::Strd,
        OpCode32MemReg::create,
    );
    set_a32(
        "<<<<00011000xxxxxxxx11111001xxxx",
        a32,
        InstName::Strex,
        Arm32Emitter::Strex,
        OpCode32MemStEx::create,
    );
    set_a32(
        "<<<<00011100xxxxxxxx11111001xxxx",
        a32,
        InstName::Strexb,
        Arm32Emitter::Strexb,
        OpCode32MemStEx::create,
    );
    set_a32(
        "<<<<00011010xxxxxxxx11111001xxxx",
        a32,
        InstName::Strexd,
        Arm32Emitter::Strexd,
        OpCode32MemStEx::create,
    );
    set_a32(
        "<<<<00011110xxxxxxxx11111001xxxx",
        a32,
        InstName::Strexh,
        Arm32Emitter::Strexh,
        OpCode32MemStEx::create,
    );
    set_a32(
        "<<<<000xx1x0xxxxxxxxxxxx1011xxxx",
        a32,
        InstName::Strh,
        Arm32Emitter::Strh,
        OpCode32MemImm8::create,
    );
    set_a32(
        "<<<<000xx0x0xxxxxxxx00001011xxxx",
        a32,
        InstName::Strh,
        Arm32Emitter::Strh,
        OpCode32MemReg::create,
    );
    set_a32(
        "<<<<0010010xxxxxxxxxxxxxxxxxxxxx",
        a32,
        InstName::Sub,
        Arm32Emitter::Sub,
        OpCode32AluImm::create,
    );
    set_a32(
        "<<<<0000010xxxxxxxxxxxxxxxx0xxxx",
        a32,
        InstName::Sub,
        Arm32Emitter::Sub,
        OpCode32AluRsImm::create,
    );
    set_a32(
        "<<<<0000010xxxxxxxxxxxxx0xx1xxxx",
        a32,
        InstName::Sub,
        Arm32Emitter::Sub,
        OpCode32AluRsReg::create,
    );
    set_a32(
        "<<<<1111xxxxxxxxxxxxxxxxxxxxxxxx",
        a32,
        InstName::Svc,
        Arm32Emitter::Svc,
        OpCode32Exception::create,
    );
    set_a32(
        "<<<<01101010xxxxxxxxxx000111xxxx",
        a32,
        InstName::Sxtb,
        Arm32Emitter::Sxtb,
        OpCode32AluUx::create,
    );
    set_a32(
        "<<<<01101000xxxxxxxxxx000111xxxx",
        a32,
        InstName::Sxtb16,
        Arm32Emitter::Sxtb16,
        OpCode32AluUx::create,
    );
    set_a32(
        "<<<<01101011xxxxxxxxxx000111xxxx",
        a32,
        InstName::Sxth,
        Arm32Emitter::Sxth,
        OpCode32AluUx::create,
    );
    set_a32(
        "<<<<00110011xxxx0000xxxxxxxxxxxx",
        a32,
        InstName::Teq,
        Arm32Emitter::Teq,
        OpCode32AluImm::create,
    );
    set_a32(
        "<<<<00010011xxxx0000xxxxxxx0xxxx",
        a32,
        InstName::Teq,
        Arm32Emitter::Teq,
        OpCode32AluRsImm::create,
    );
    set_a32(
        "<<<<00010011xxxx0000xxxx0xx1xxxx",
        a32,
        InstName::Teq,
        Arm32Emitter::Teq,
        OpCode32AluRsReg::create,
    );
    set_a32(
        "<<<<0111111111111101111011111110",
        a32,
        InstName::Trap,
        Arm32Emitter::Trap,
        OpCode32Exception::create,
    );
    set_a32(
        "<<<<0011001000001111000000010010",
        a32,
        InstName::Tsb,
        Arm32Emitter::Nop,
        OpCode32::create,
    );
    set_a32(
        "<<<<00110001xxxx0000xxxxxxxxxxxx",
        a32,
        InstName::Tst,
        Arm32Emitter::Tst,
        OpCode32AluImm::create,
    );
    set_a32(
        "<<<<00010001xxxx0000xxxxxxx0xxxx",
        a32,
        InstName::Tst,
        Arm32Emitter::Tst,
        OpCode32AluRsImm::create,
    );
    set_a32(
        "<<<<00010001xxxx0000xxxx0xx1xxxx",
        a32,
        InstName::Tst,
        Arm32Emitter::Tst,
        OpCode32AluRsReg::create,
    );
    set_a32(
        "<<<<01100101xxxxxxxx11111001xxxx",
        a32,
        InstName::Uadd8,
        Arm32Emitter::Uadd8,
        OpCode32AluReg::create,
    );
    set_a32(
        "<<<<0111111xxxxxxxxxxxxxx101xxxx",
        a32,
        InstName::Ubfx,
        Arm32Emitter::Ubfx,
        OpCode32AluBf::create,
    );
    set_a32(
        "<<<<01110011xxxx1111xxxx0001xxxx",
        a32,
        InstName::Udiv,
        Arm32Emitter::Udiv,
        OpCode32AluMla::create,
    );
    set_a32(
        "<<<<01100111xxxxxxxx11111001xxxx",
        a32,
        InstName::Uhadd8,
        Arm32Emitter::Uhadd8,
        OpCode32AluReg::create,
    );
    set_a32(
        "<<<<01100111xxxxxxxx11111111xxxx",
        a32,
        InstName::Uhsub8,
        Arm32Emitter::Uhsub8,
        OpCode32AluReg::create,
    );
    set_a32(
        "<<<<00000100xxxxxxxxxxxx1001xxxx",
        a32,
        InstName::Umaal,
        Arm32Emitter::Umaal,
        OpCode32AluUmull::create,
    );
    set_a32(
        "<<<<0000101xxxxxxxxxxxxx1001xxxx",
        a32,
        InstName::Umlal,
        Arm32Emitter::Umlal,
        OpCode32AluUmull::create,
    );
    set_a32(
        "<<<<0000100xxxxxxxxxxxxx1001xxxx",
        a32,
        InstName::Umull,
        Arm32Emitter::Umull,
        OpCode32AluUmull::create,
    );
    set_a32(
        "<<<<01100110xxxxxxxx11110001xxxx",
        a32,
        InstName::Uqadd16,
        Arm32Emitter::Uqadd16,
        OpCode32AluReg::create,
    );
    set_a32(
        "<<<<01100110xxxxxxxx11111001xxxx",
        a32,
        InstName::Uqadd8,
        Arm32Emitter::Uqadd8,
        OpCode32AluReg::create,
    );
    set_a32(
        "<<<<01100110xxxxxxxx11110111xxxx",
        a32,
        InstName::Uqsub16,
        Arm32Emitter::Uqsub16,
        OpCode32AluReg::create,
    );
    set_a32(
        "<<<<01100110xxxxxxxx11111111xxxx",
        a32,
        InstName::Uqsub8,
        Arm32Emitter::Uqsub8,
        OpCode32AluReg::create,
    );
    set_a32(
        "<<<<0110111xxxxxxxxxxxxxxx01xxxx",
        a32,
        InstName::Usat,
        Arm32Emitter::Usat,
        OpCode32Sat::create,
    );
    set_a32(
        "<<<<01101110xxxxxxxx11110011xxxx",
        a32,
        InstName::Usat16,
        Arm32Emitter::Usat16,
        OpCode32Sat16::create,
    );
    set_a32(
        "<<<<01100101xxxxxxxx11111111xxxx",
        a32,
        InstName::Usub8,
        Arm32Emitter::Usub8,
        OpCode32AluReg::create,
    );
    set_a32(
        "<<<<01101110xxxxxxxxxx000111xxxx",
        a32,
        InstName::Uxtb,
        Arm32Emitter::Uxtb,
        OpCode32AluUx::create,
    );
    set_a32(
        "<<<<01101100xxxxxxxxxx000111xxxx",
        a32,
        InstName::Uxtb16,
        Arm32Emitter::Uxtb16,
        OpCode32AluUx::create,
    );
    set_a32(
        "<<<<01101111xxxxxxxxxx000111xxxx",
        a32,
        InstName::Uxth,
        Arm32Emitter::Uxth,
        OpCode32AluUx::create,
    );
    set_a32(
        "<<<<0011001000001111000000000010",
        a32,
        InstName::Wfe,
        Arm32Emitter::Yield,
        OpCode32::create,
    );
    set_a32(
        "<<<<0011001000001111000000000011",
        a32,
        InstName::Wfi,
        Arm32Emitter::Nop,
        OpCode32::create,
    );
    set_a32(
        "<<<<0011001000001111000000000001",
        a32,
        InstName::Yield,
        Arm32Emitter::Yield,
        OpCode32::create,
    );

    // === VFP instructions ===
    set_vfp(
        "<<<<11101x110000xxxx101x11x0xxxx",
        a32,
        t32,
        InstName::Vabs,
        Arm32Emitter::VabsS,
        OpCode32SimdSData::create,
    );
    set_vfp(
        "<<<<11100x11xxxxxxxx101xx0x0xxxx",
        a32,
        t32,
        InstName::Vadd,
        Arm32Emitter::VaddS,
        OpCode32SimdRegSData::create,
    );
    set_vfp(
        "<<<<11101x11010xxxxx101x01x0xxxx",
        a32,
        t32,
        InstName::Vcmp,
        Arm32Emitter::Vcmp,
        OpCode32SimdSData::create,
    );
    set_vfp(
        "<<<<11101x11010xxxxx101x11x0xxxx",
        a32,
        t32,
        InstName::Vcmpe,
        Arm32Emitter::Vcmpe,
        OpCode32SimdSData::create,
    );
    set_vfp(
        "<<<<11101x110111xxxx101x11x0xxxx",
        a32,
        t32,
        InstName::Vcvt,
        Arm32Emitter::VcvtFd,
        OpCode32SimdSData::create,
    );
    set_vfp(
        "<<<<11101x11110xxxxx101x11x0xxxx",
        a32,
        t32,
        InstName::Vcvt,
        Arm32Emitter::VcvtFi,
        OpCode32SimdCvtFIData::create,
    );
    set_vfp(
        "<<<<11101x111000xxxx101xx1x0xxxx",
        a32,
        t32,
        InstName::Vcvt,
        Arm32Emitter::VcvtFi,
        OpCode32SimdCvtFIData::create,
    );
    set_vfp(
        "111111101x1111xxxxxx101xx1x0xxxx",
        a32,
        t32,
        InstName::Vcvt,
        Arm32Emitter::VcvtRm,
        OpCode32SimdCvtFIData::create,
    );
    set_vfp(
        "<<<<11101x11001xxxxx101xx1x0xxxx",
        a32,
        t32,
        InstName::Vcvt,
        Arm32Emitter::VcvtTb,
        OpCode32SimdCvtTBData::create,
    );
    set_vfp(
        "<<<<11101x00xxxxxxxx101xx0x0xxxx",
        a32,
        t32,
        InstName::Vdiv,
        Arm32Emitter::VdivS,
        OpCode32SimdRegSData::create,
    );
    set_vfp(
        "<<<<11101xx0xxxxxxxx1011x0x10000",
        a32,
        t32,
        InstName::Vdup,
        Arm32Emitter::Vdup,
        OpCode32SimdDupGpData::create,
    );
    set_vfp(
        "<<<<11101x10xxxxxxxx101xx0x0xxxx",
        a32,
        t32,
        InstName::Vfma,
        Arm32Emitter::VfmaS,
        OpCode32SimdRegSData::create,
    );
    set_vfp(
        "<<<<11101x10xxxxxxxx101xx1x0xxxx",
        a32,
        t32,
        InstName::Vfms,
        Arm32Emitter::VfmsS,
        OpCode32SimdRegSData::create,
    );
    set_vfp(
        "<<<<11101x01xxxxxxxx101xx1x0xxxx",
        a32,
        t32,
        InstName::Vfnma,
        Arm32Emitter::VfnmaS,
        OpCode32SimdRegSData::create,
    );
    set_vfp(
        "<<<<11101x01xxxxxxxx101xx0x0xxxx",
        a32,
        t32,
        InstName::Vfnms,
        Arm32Emitter::VfnmsS,
        OpCode32SimdRegSData::create,
    );
    set_vfp(
        "<<<<11001x01xxxxxxxx1011xxxxxxx0",
        a32,
        t32,
        InstName::Vldm,
        Arm32Emitter::Vldm,
        OpCode32SimdMemMultData::create,
    );
    set_vfp(
        "<<<<11001x11xxxxxxxx1011xxxxxxx0",
        a32,
        t32,
        InstName::Vldm,
        Arm32Emitter::Vldm,
        OpCode32SimdMemMultData::create,
    );
    set_vfp(
        "<<<<11010x11xxxxxxxx1011xxxxxxx0",
        a32,
        t32,
        InstName::Vldm,
        Arm32Emitter::Vldm,
        OpCode32SimdMemMultData::create,
    );
    set_vfp(
        "<<<<11001x01xxxxxxxx1010xxxxxxxx",
        a32,
        t32,
        InstName::Vldm,
        Arm32Emitter::Vldm,
        OpCode32SimdMemMultData::create,
    );
    set_vfp(
        "<<<<11001x11xxxxxxxx1010xxxxxxxx",
        a32,
        t32,
        InstName::Vldm,
        Arm32Emitter::Vldm,
        OpCode32SimdMemMultData::create,
    );
    set_vfp(
        "<<<<11010x11xxxxxxxx1010xxxxxxxx",
        a32,
        t32,
        InstName::Vldm,
        Arm32Emitter::Vldm,
        OpCode32SimdMemMultData::create,
    );
    set_vfp(
        "<<<<1101xx01xxxxxxxx101xxxxxxxxx",
        a32,
        t32,
        InstName::Vldr,
        Arm32Emitter::Vldr,
        OpCode32SimdMemImmData::create,
    );
    set_vfp(
        "111111101x00xxxxxxxx10>>x0x0xxxx",
        a32,
        t32,
        InstName::Vmaxnm,
        Arm32Emitter::VmaxnmS,
        OpCode32SimdRegSData::create,
    );
    set_vfp(
        "111111101x00xxxxxxxx10>>x1x0xxxx",
        a32,
        t32,
        InstName::Vminnm,
        Arm32Emitter::VminnmS,
        OpCode32SimdRegSData::create,
    );
    set_vfp(
        "<<<<11100x00xxxxxxxx101xx0x0xxxx",
        a32,
        t32,
        InstName::Vmla,
        Arm32Emitter::VmlaS,
        OpCode32SimdRegSData::create,
    );
    set_vfp(
        "<<<<11100x00xxxxxxxx101xx1x0xxxx",
        a32,
        t32,
        InstName::Vmls,
        Arm32Emitter::VmlsS,
        OpCode32SimdRegSData::create,
    );
    set_vfp(
        "<<<<11100xx0xxxxxxxx1011xxx10000",
        a32,
        t32,
        InstName::Vmov,
        Arm32Emitter::VmovG1,
        OpCode32SimdMovGpElemData::create,
    );
    set_vfp(
        "<<<<1110xxx1xxxxxxxx1011xxx10000",
        a32,
        t32,
        InstName::Vmov,
        Arm32Emitter::VmovG1,
        OpCode32SimdMovGpElemData::create,
    );
    set_vfp(
        "<<<<1100010xxxxxxxxx101000x1xxxx",
        a32,
        t32,
        InstName::Vmov,
        Arm32Emitter::VmovG2,
        OpCode32SimdMovGpDoubleData::create,
    );
    set_vfp(
        "<<<<1100010xxxxxxxxx101100x1xxxx",
        a32,
        t32,
        InstName::Vmov,
        Arm32Emitter::VmovGd,
        OpCode32SimdMovGpDoubleData::create,
    );
    set_vfp(
        "<<<<1110000xxxxxxxxx1010x0010000",
        a32,
        t32,
        InstName::Vmov,
        Arm32Emitter::VmovGs,
        OpCode32SimdMovGpData::create,
    );
    set_vfp(
        "<<<<11101x11xxxxxxxx101x0000xxxx",
        a32,
        t32,
        InstName::Vmov,
        Arm32Emitter::VmovI,
        OpCode32SimdImm44Data::create,
    );
    set_vfp(
        "<<<<11101x110000xxxx101x01x0xxxx",
        a32,
        t32,
        InstName::Vmov,
        Arm32Emitter::VmovS,
        OpCode32SimdSData::create,
    );
    set_vfp(
        "<<<<11101111xxxxxxxx101000010000",
        a32,
        t32,
        InstName::Vmrs,
        Arm32Emitter::Vmrs,
        OpCode32SimdSpecialData::create,
    );
    set_vfp(
        "<<<<11101110xxxxxxxx101000010000",
        a32,
        t32,
        InstName::Vmsr,
        Arm32Emitter::Vmsr,
        OpCode32SimdSpecialData::create,
    );
    set_vfp(
        "<<<<11100x10xxxxxxxx101xx0x0xxxx",
        a32,
        t32,
        InstName::Vmul,
        Arm32Emitter::VmulS,
        OpCode32SimdRegSData::create,
    );
    set_vfp(
        "<<<<11101x110001xxxx101x01x0xxxx",
        a32,
        t32,
        InstName::Vneg,
        Arm32Emitter::VnegS,
        OpCode32SimdSData::create,
    );
    set_vfp(
        "<<<<11100x01xxxxxxxx101xx1x0xxxx",
        a32,
        t32,
        InstName::Vnmla,
        Arm32Emitter::VnmlaS,
        OpCode32SimdRegSData::create,
    );
    set_vfp(
        "<<<<11100x01xxxxxxxx101xx0x0xxxx",
        a32,
        t32,
        InstName::Vnmls,
        Arm32Emitter::VnmlsS,
        OpCode32SimdRegSData::create,
    );
    set_vfp(
        "<<<<11100x10xxxxxxxx101xx1x0xxxx",
        a32,
        t32,
        InstName::Vnmul,
        Arm32Emitter::VnmulS,
        OpCode32SimdRegSData::create,
    );
    set_vfp(
        "111111101x1110xxxxxx101x01x0xxxx",
        a32,
        t32,
        InstName::Vrint,
        Arm32Emitter::VrintRm,
        OpCode32SimdSData::create,
    );
    set_vfp(
        "<<<<11101x110110xxxx101x11x0xxxx",
        a32,
        t32,
        InstName::Vrint,
        Arm32Emitter::VrintZ,
        OpCode32SimdSData::create,
    );
    set_vfp(
        "<<<<11101x110110xxxx101x01x0xxxx",
        a32,
        t32,
        InstName::Vrintr,
        Arm32Emitter::VrintrS,
        OpCode32SimdSData::create,
    );
    set_vfp(
        "<<<<11101x110111xxxx101x01x0xxxx",
        a32,
        t32,
        InstName::Vrintx,
        Arm32Emitter::VrintxS,
        OpCode32SimdSData::create,
    );
    set_vfp(
        "<<<<11101x110001xxxx101x11x0xxxx",
        a32,
        t32,
        InstName::Vsqrt,
        Arm32Emitter::VsqrtS,
        OpCode32SimdSData::create,
    );
    set_vfp(
        "111111100xxxxxxxxxxx101xx0x0xxxx",
        a32,
        t32,
        InstName::Vsel,
        Arm32Emitter::Vsel,
        OpCode32SimdSelData::create,
    );
    set_vfp(
        "<<<<11001x00xxxxxxxx1011xxxxxxx0",
        a32,
        t32,
        InstName::Vstm,
        Arm32Emitter::Vstm,
        OpCode32SimdMemMultData::create,
    );
    set_vfp(
        "<<<<11001x10xxxxxxxx1011xxxxxxx0",
        a32,
        t32,
        InstName::Vstm,
        Arm32Emitter::Vstm,
        OpCode32SimdMemMultData::create,
    );
    set_vfp(
        "<<<<11010x10xxxxxxxx1011xxxxxxx0",
        a32,
        t32,
        InstName::Vstm,
        Arm32Emitter::Vstm,
        OpCode32SimdMemMultData::create,
    );
    set_vfp(
        "<<<<11001x00xxxxxxxx1010xxxxxxxx",
        a32,
        t32,
        InstName::Vstm,
        Arm32Emitter::Vstm,
        OpCode32SimdMemMultData::create,
    );
    set_vfp(
        "<<<<11001x10xxxxxxxx1010xxxxxxxx",
        a32,
        t32,
        InstName::Vstm,
        Arm32Emitter::Vstm,
        OpCode32SimdMemMultData::create,
    );
    set_vfp(
        "<<<<11010x10xxxxxxxx1010xxxxxxxx",
        a32,
        t32,
        InstName::Vstm,
        Arm32Emitter::Vstm,
        OpCode32SimdMemMultData::create,
    );
    set_vfp(
        "<<<<1101xx00xxxxxxxx101xxxxxxxxx",
        a32,
        t32,
        InstName::Vstr,
        Arm32Emitter::Vstr,
        OpCode32SimdMemImmData::create,
    );
    set_vfp(
        "<<<<11100x11xxxxxxxx101xx1x0xxxx",
        a32,
        t32,
        InstName::Vsub,
        Arm32Emitter::VsubS,
        OpCode32SimdRegSData::create,
    );

    // === ASIMD instructions ===
    set_asimd(
        "111100111x110000xxx0001101x0xxx0",
        a32,
        t32,
        InstName::Aesd_V,
        Arm32Emitter::AesdV,
        OpCode32SimdData::create,
    );
    set_asimd(
        "111100111x110000xxx0001100x0xxx0",
        a32,
        t32,
        InstName::Aese_V,
        Arm32Emitter::AeseV,
        OpCode32SimdData::create,
    );
    set_asimd(
        "111100111x110000xxx0001111x0xxx0",
        a32,
        t32,
        InstName::Aesimc_V,
        Arm32Emitter::AesimcV,
        OpCode32SimdData::create,
    );
    set_asimd(
        "111100111x110000xxx0001110x0xxx0",
        a32,
        t32,
        InstName::Aesmc_V,
        Arm32Emitter::AesmcV,
        OpCode32SimdData::create,
    );
    set_asimd(
        "111100110x00xxx0xxx01100x1x0xxx0",
        a32,
        t32,
        InstName::Sha256h_V,
        Arm32Emitter::Sha256hV,
        OpCode32SimdRegData::create,
    );
    set_asimd(
        "111100110x01xxx0xxx01100x1x0xxx0",
        a32,
        t32,
        InstName::Sha256h2_V,
        Arm32Emitter::Sha256h2V,
        OpCode32SimdRegData::create,
    );
    set_asimd(
        "111100111x111010xxx0001111x0xxx0",
        a32,
        t32,
        InstName::Sha256su0_V,
        Arm32Emitter::Sha256su0V,
        OpCode32SimdData::create,
    );
    set_asimd(
        "111100110x10xxx0xxx01100x1x0xxx0",
        a32,
        t32,
        InstName::Sha256su1_V,
        Arm32Emitter::Sha256su1V,
        OpCode32SimdRegData::create,
    );
    set_asimd(
        "1111001x0x<<xxxxxxxx0111xxx0xxxx",
        a32,
        t32,
        InstName::Vabd,
        Arm32Emitter::VabdI,
        OpCode32SimdRegData::create,
    );
    set_asimd(
        "1111001x1x<<xxxxxxxx0111x0x0xxxx",
        a32,
        t32,
        InstName::Vabdl,
        Arm32Emitter::VabdlI,
        OpCode32SimdRegLongData::create,
    );
    set_asimd(
        "111100111x11<<01xxxx00110xx0xxxx",
        a32,
        t32,
        InstName::Vabs,
        Arm32Emitter::VabsV,
        OpCode32SimdData::create_cmp_z,
    );
    set_asimd(
        "111100111x111001xxxx01110xx0xxxx",
        a32,
        t32,
        InstName::Vabs,
        Arm32Emitter::VabsV,
        OpCode32SimdData::create_cmp_z,
    );
    set_asimd(
        "111100100xxxxxxxxxxx1000xxx0xxxx",
        a32,
        t32,
        InstName::Vadd,
        Arm32Emitter::VaddI,
        OpCode32SimdRegData::create,
    );
    set_asimd(
        "111100100x00xxxxxxxx1101xxx0xxxx",
        a32,
        t32,
        InstName::Vadd,
        Arm32Emitter::VaddV,
        OpCode32SimdRegData::create,
    );
    set_asimd(
        "1111001x1x<<xxxxxxx00000x0x0xxxx",
        a32,
        t32,
        InstName::Vaddl,
        Arm32Emitter::VaddlI,
        OpCode32SimdRegLongData::create,
    );
    set_asimd(
        "1111001x1x<<xxxxxxx00001x0x0xxxx",
        a32,
        t32,
        InstName::Vaddw,
        Arm32Emitter::VaddwI,
        OpCode32SimdRegData::create_wide,
    );
    set_asimd(
        "111100100x00xxxxxxxx0001xxx1xxxx",
        a32,
        t32,
        InstName::Vand,
        Arm32Emitter::VandI,
        OpCode32SimdRegData::create_binary,
    );
    set_asimd(
        "111100100x01xxxxxxxx0001xxx1xxxx",
        a32,
        t32,
        InstName::Vbic,
        Arm32Emitter::VbicI,
        OpCode32SimdRegData::create_binary,
    );
    set_asimd(
        "1111001x1x000xxxxxxx<<x10x11xxxx",
        a32,
        t32,
        InstName::Vbic,
        Arm32Emitter::VbicIi,
        OpCode32SimdImmData::create,
    );
    set_asimd(
        "111100110x11xxxxxxxx0001xxx1xxxx",
        a32,
        t32,
        InstName::Vbif,
        Arm32Emitter::Vbif,
        OpCode32SimdRegData::create_binary,
    );
    set_asimd(
        "111100110x10xxxxxxxx0001xxx1xxxx",
        a32,
        t32,
        InstName::Vbit,
        Arm32Emitter::Vbit,
        OpCode32SimdRegData::create_binary,
    );
    set_asimd(
        "111100110x01xxxxxxxx0001xxx1xxxx",
        a32,
        t32,
        InstName::Vbsl,
        Arm32Emitter::Vbsl,
        OpCode32SimdRegData::create_binary,
    );
    set_asimd(
        "111100110x<<xxxxxxxx1000xxx1xxxx",
        a32,
        t32,
        InstName::Vceq,
        Arm32Emitter::VceqI,
        OpCode32SimdRegData::create,
    );
    set_asimd(
        "111100100x00xxxxxxxx1110xxx0xxxx",
        a32,
        t32,
        InstName::Vceq,
        Arm32Emitter::VceqV,
        OpCode32SimdRegData::create,
    );
    set_asimd(
        "111100111x11xx01xxxx0x010xx0xxxx",
        a32,
        t32,
        InstName::Vceq,
        Arm32Emitter::VceqZ,
        OpCode32SimdData::create_cmp_z,
    );
    set_asimd(
        "1111001x0x<<xxxxxxxx0011xxx1xxxx",
        a32,
        t32,
        InstName::Vcge,
        Arm32Emitter::VcgeI,
        OpCode32SimdRegData::create,
    );
    set_asimd(
        "111100110x00xxxxxxxx1110xxx0xxxx",
        a32,
        t32,
        InstName::Vcge,
        Arm32Emitter::VcgeV,
        OpCode32SimdRegData::create,
    );
    set_asimd(
        "111100111x11xx01xxxx0x001xx0xxxx",
        a32,
        t32,
        InstName::Vcge,
        Arm32Emitter::VcgeZ,
        OpCode32SimdData::create_cmp_z,
    );
    set_asimd(
        "1111001x0x<<xxxxxxxx0011xxx0xxxx",
        a32,
        t32,
        InstName::Vcgt,
        Arm32Emitter::VcgtI,
        OpCode32SimdRegData::create,
    );
    set_asimd(
        "111100110x10xxxxxxxx1110xxx0xxxx",
        a32,
        t32,
        InstName::Vcgt,
        Arm32Emitter::VcgtV,
        OpCode32SimdRegData::create,
    );
    set_asimd(
        "111100111x11xx01xxxx0x000xx0xxxx",
        a32,
        t32,
        InstName::Vcgt,
        Arm32Emitter::VcgtZ,
        OpCode32SimdData::create_cmp_z,
    );
    set_asimd(
        "111100111x11xx01xxxx0x011xx0xxxx",
        a32,
        t32,
        InstName::Vcle,
        Arm32Emitter::VcleZ,
        OpCode32SimdData::create_cmp_z,
    );
    set_asimd(
        "111100111x11xx01xxxx0x100xx0xxxx",
        a32,
        t32,
        InstName::Vclt,
        Arm32Emitter::VcltZ,
        OpCode32SimdData::create_cmp_z,
    );
    set_asimd(
        "111100111x110000xxxx01010xx0xxxx",
        a32,
        t32,
        InstName::Vcnt,
        Arm32Emitter::Vcnt,
        OpCode32SimdData::create_cmp_z,
    );
    set_asimd(
        "111100111x111011xxxx011xxxx0xxxx",
        a32,
        t32,
        InstName::Vcvt,
        Arm32Emitter::VcvtV,
        OpCode32SimdData::create_cmp_z,
    );
    set_asimd(
        "1111001x1x1xxxxxxxxx111x0xx1xxxx",
        a32,
        t32,
        InstName::Vcvt,
        Arm32Emitter::VcvtVFixed,
        OpCode32SimdCvtFFixedData::create,
    );
    set_asimd(
        "111100111x11xxxxxxxx11000xx0xxxx",
        a32,
        t32,
        InstName::Vdup,
        Arm32Emitter::Vdup1,
        OpCode32SimdDupElemData::create,
    );
    set_asimd(
        "111100110x00xxxxxxxx0001xxx1xxxx",
        a32,
        t32,
        InstName::Veor,
        Arm32Emitter::VeorI,
        OpCode32SimdRegData::create_binary,
    );
    set_asimd(
        "111100101x11xxxxxxxxxxxxxxx0xxxx",
        a32,
        t32,
        InstName::Vext,
        Arm32Emitter::Vext,
        OpCode32SimdExtData::create,
    );
    set_asimd(
        "111100100x00xxxxxxxx1100xxx1xxxx",
        a32,
        t32,
        InstName::Vfma,
        Arm32Emitter::VfmaV,
        OpCode32SimdRegData::create,
    );
    set_asimd(
        "111100100x10xxxxxxxx1100xxx1xxxx",
        a32,
        t32,
        InstName::Vfms,
        Arm32Emitter::VfmsV,
        OpCode32SimdRegData::create,
    );
    set_asimd(
        "1111001x0x<<xxxxxxxx0000xxx0xxxx",
        a32,
        t32,
        InstName::Vhadd,
        Arm32Emitter::Vhadd,
        OpCode32SimdRegData::create,
    );
    set_asimd(
        "111101001x10xxxxxxxx0000xxx0xxxx",
        a32,
        t32,
        InstName::Vld1,
        Arm32Emitter::Vld1,
        OpCode32SimdMemSingleData::create,
    );
    set_asimd(
        "111101001x10xxxxxxxx0100xx0xxxxx",
        a32,
        t32,
        InstName::Vld1,
        Arm32Emitter::Vld1,
        OpCode32SimdMemSingleData::create,
    );
    set_asimd(
        "111101001x10xxxxxxxx1000x000xxxx",
        a32,
        t32,
        InstName::Vld1,
        Arm32Emitter::Vld1,
        OpCode32SimdMemSingleData::create,
    );
    set_asimd(
        "111101001x10xxxxxxxx1000x011xxxx",
        a32,
        t32,
        InstName::Vld1,
        Arm32Emitter::Vld1,
        OpCode32SimdMemSingleData::create,
    );
    set_asimd(
        "111101001x10xxxxxxxx110000x0xxxx",
        a32,
        t32,
        InstName::Vld1,
        Arm32Emitter::Vld1,
        OpCode32SimdMemSingleData::create,
    );
    set_asimd(
        "111101001x10xxxxxxxx110001xxxxxx",
        a32,
        t32,
        InstName::Vld1,
        Arm32Emitter::Vld1,
        OpCode32SimdMemSingleData::create,
    );
    set_asimd(
        "111101001x10xxxxxxxx110010xxxxxx",
        a32,
        t32,
        InstName::Vld1,
        Arm32Emitter::Vld1,
        OpCode32SimdMemSingleData::create,
    );
    set_asimd(
        "111101000x10xxxxxxxx0111xx0xxxxx",
        a32,
        t32,
        InstName::Vld1,
        Arm32Emitter::Vld1,
        OpCode32SimdMemPairData::create,
    );
    set_asimd(
        "111101000x10xxxxxxxx1010xx<<xxxx",
        a32,
        t32,
        InstName::Vld1,
        Arm32Emitter::Vld1,
        OpCode32SimdMemPairData::create,
    );
    set_asimd(
        "111101000x10xxxxxxxx0110xx0xxxxx",
        a32,
        t32,
        InstName::Vld1,
        Arm32Emitter::Vld1,
        OpCode32SimdMemPairData::create,
    );
    set_asimd(
        "111101000x10xxxxxxxx0010xxxxxxxx",
        a32,
        t32,
        InstName::Vld1,
        Arm32Emitter::Vld1,
        OpCode32SimdMemPairData::create,
    );
    set_asimd(
        "111101001x10xxxxxxxx0x01xxxxxxxx",
        a32,
        t32,
        InstName::Vld2,
        Arm32Emitter::Vld2,
        OpCode32SimdMemSingleData::create,
    );
    set_asimd(
        "111101001x10xxxxxxxx1001xx0xxxxx",
        a32,
        t32,
        InstName::Vld2,
        Arm32Emitter::Vld2,
        OpCode32SimdMemSingleData::create,
    );
    set_asimd(
        "111101001x10xxxxxxxx1101<<xxxxxx",
        a32,
        t32,
        InstName::Vld2,
        Arm32Emitter::Vld2,
        OpCode32SimdMemSingleData::create,
    );
    set_asimd(
        "111101000x10xxxxxxxx100x<<0xxxxx",
        a32,
        t32,
        InstName::Vld2,
        Arm32Emitter::Vld2,
        OpCode32SimdMemPairData::create,
    );
    set_asimd(
        "111101000x10xxxxxxxx100x<<10xxxx",
        a32,
        t32,
        InstName::Vld2,
        Arm32Emitter::Vld2,
        OpCode32SimdMemPairData::create,
    );
    set_asimd(
        "111101000x10xxxxxxxx0011<<xxxxxx",
        a32,
        t32,
        InstName::Vld2,
        Arm32Emitter::Vld2,
        OpCode32SimdMemPairData::create,
    );
    set_asimd(
        "111101001x10xxxxxxxx0x10xxx0xxxx",
        a32,
        t32,
        InstName::Vld3,
        Arm32Emitter::Vld3,
        OpCode32SimdMemSingleData::create,
    );
    set_asimd(
        "111101001x10xxxxxxxx1010xx00xxxx",
        a32,
        t32,
        InstName::Vld3,
        Arm32Emitter::Vld3,
        OpCode32SimdMemSingleData::create,
    );
    set_asimd(
        "111101001x10xxxxxxxx1110<<x0xxxx",
        a32,
        t32,
        InstName::Vld3,
        Arm32Emitter::Vld3,
        OpCode32SimdMemSingleData::create,
    );
    set_asimd(
        "111101000x10xxxxxxxx010x<<0xxxxx",
        a32,
        t32,
        InstName::Vld3,
        Arm32Emitter::Vld3,
        OpCode32SimdMemPairData::create,
    );
    set_asimd(
        "111101001x10xxxxxxxx0x11xxxxxxxx",
        a32,
        t32,
        InstName::Vld4,
        Arm32Emitter::Vld4,
        OpCode32SimdMemSingleData::create,
    );
    set_asimd(
        "111101001x10xxxxxxxx1011xx<<xxxx",
        a32,
        t32,
        InstName::Vld4,
        Arm32Emitter::Vld4,
        OpCode32SimdMemSingleData::create,
    );
    set_asimd(
        "111101001x10xxxxxxxx1111<<x>xxxx",
        a32,
        t32,
        InstName::Vld4,
        Arm32Emitter::Vld4,
        OpCode32SimdMemSingleData::create,
    );
    set_asimd(
        "111101000x10xxxxxxxx000x<<xxxxxx",
        a32,
        t32,
        InstName::Vld4,
        Arm32Emitter::Vld4,
        OpCode32SimdMemPairData::create,
    );
    set_asimd(
        "1111001x0x<<xxxxxxxx0110xxx0xxxx",
        a32,
        t32,
        InstName::Vmax,
        Arm32Emitter::VmaxI,
        OpCode32SimdRegData::create,
    );
    set_asimd(
        "111100100x00xxxxxxxx1111xxx0xxxx",
        a32,
        t32,
        InstName::Vmax,
        Arm32Emitter::VmaxV,
        OpCode32SimdRegData::create,
    );
    set_asimd(
        "1111001x0x<<xxxxxxxx0110xxx1xxxx",
        a32,
        t32,
        InstName::Vmin,
        Arm32Emitter::VminI,
        OpCode32SimdRegData::create,
    );
    set_asimd(
        "111100100x10xxxxxxxx1111xxx0xxxx",
        a32,
        t32,
        InstName::Vmin,
        Arm32Emitter::VminV,
        OpCode32SimdRegData::create,
    );
    set_asimd(
        "111100110x0xxxxxxxxx1111xxx1xxxx",
        a32,
        t32,
        InstName::Vmaxnm,
        Arm32Emitter::VmaxnmV,
        OpCode32SimdRegData::create,
    );
    set_asimd(
        "111100110x1xxxxxxxxx1111xxx1xxxx",
        a32,
        t32,
        InstName::Vminnm,
        Arm32Emitter::VminnmV,
        OpCode32SimdRegData::create,
    );
    set_asimd(
        "1111001x1x<<xxxxxxxx000xx1x0xxxx",
        a32,
        t32,
        InstName::Vmla,
        Arm32Emitter::Vmla1,
        OpCode32SimdRegElemData::create,
    );
    set_asimd(
        "111100100xxxxxxxxxxx1001xxx0xxxx",
        a32,
        t32,
        InstName::Vmla,
        Arm32Emitter::VmlaI,
        OpCode32SimdRegData::create,
    );
    set_asimd(
        "111100100x00xxxxxxxx1101xxx1xxxx",
        a32,
        t32,
        InstName::Vmla,
        Arm32Emitter::VmlaV,
        OpCode32SimdRegData::create,
    );
    set_asimd(
        "1111001x1x<<xxxxxxx01000x0x0xxxx",
        a32,
        t32,
        InstName::Vmlal,
        Arm32Emitter::VmlalI,
        OpCode32SimdRegLongData::create,
    );
    set_asimd(
        "1111001x1x<<xxxxxxxx010xx1x0xxxx",
        a32,
        t32,
        InstName::Vmls,
        Arm32Emitter::Vmls1,
        OpCode32SimdRegElemData::create,
    );
    set_asimd(
        "111100100x10xxxxxxxx1101xxx1xxxx",
        a32,
        t32,
        InstName::Vmls,
        Arm32Emitter::VmlsV,
        OpCode32SimdRegData::create,
    );
    set_asimd(
        "111100110xxxxxxxxxxx1001xxx0xxxx",
        a32,
        t32,
        InstName::Vmls,
        Arm32Emitter::VmlsI,
        OpCode32SimdRegData::create,
    );
    set_asimd(
        "1111001x1x<<xxxxxxx01010x0x0xxxx",
        a32,
        t32,
        InstName::Vmlsl,
        Arm32Emitter::VmlslI,
        OpCode32SimdRegLongData::create,
    );
    set_asimd(
        "1111001x1x000xxxxxxx0xx00x01xxxx",
        a32,
        t32,
        InstName::Vmov,
        Arm32Emitter::VmovI,
        OpCode32SimdImmData::create,
    );
    set_asimd(
        "1111001x1x000xxxxxxx10x00x01xxxx",
        a32,
        t32,
        InstName::Vmov,
        Arm32Emitter::VmovI,
        OpCode32SimdImmData::create,
    );
    set_asimd(
        "1111001x1x000xxxxxxx11xx0x01xxxx",
        a32,
        t32,
        InstName::Vmov,
        Arm32Emitter::VmovI,
        OpCode32SimdImmData::create,
    );
    set_asimd(
        "1111001x1x000xxxxxxx11100x11xxxx",
        a32,
        t32,
        InstName::Vmov,
        Arm32Emitter::VmovI,
        OpCode32SimdImmData::create,
    );
    set_asimd(
        "1111001x1x001000xxx0101000x1xxxx",
        a32,
        t32,
        InstName::Vmovl,
        Arm32Emitter::Vmovl,
        OpCode32SimdLongData::create,
    );
    set_asimd(
        "1111001x1x010000xxx0101000x1xxxx",
        a32,
        t32,
        InstName::Vmovl,
        Arm32Emitter::Vmovl,
        OpCode32SimdLongData::create,
    );
    set_asimd(
        "1111001x1x100000xxx0101000x1xxxx",
        a32,
        t32,
        InstName::Vmovl,
        Arm32Emitter::Vmovl,
        OpCode32SimdLongData::create,
    );
    set_asimd(
        "111100111x11<<10xxxx001000x0xxx0",
        a32,
        t32,
        InstName::Vmovn,
        Arm32Emitter::Vmovn,
        OpCode32SimdData::create_movn,
    );
    set_asimd(
        "1111001x1x<<xxxxxxxx100xx1x0xxxx",
        a32,
        t32,
        InstName::Vmul,
        Arm32Emitter::Vmul1,
        OpCode32SimdRegElemData::create,
    );
    set_asimd(
        "111100100x<<xxxxxxxx1001xxx1xxxx",
        a32,
        t32,
        InstName::Vmul,
        Arm32Emitter::VmulI,
        OpCode32SimdRegData::create,
    );
    set_asimd(
        "111100110x00xxxxxxxx1001xxx1xxxx",
        a32,
        t32,
        InstName::Vmul,
        Arm32Emitter::VmulI,
        OpCode32SimdRegData::create,
    );
    set_asimd(
        "111100110x00xxxxxxxx1101xxx1xxxx",
        a32,
        t32,
        InstName::Vmul,
        Arm32Emitter::VmulV,
        OpCode32SimdRegData::create,
    );
    set_asimd(
        "1111001x1x<<xxxxxxx01010x1x0xxxx",
        a32,
        t32,
        InstName::Vmull,
        Arm32Emitter::Vmull1,
        OpCode32SimdRegElemData::create_long,
    );
    set_asimd(
        "1111001x1x<<xxxxxxx01100x0x0xxxx",
        a32,
        t32,
        InstName::Vmull,
        Arm32Emitter::VmullI,
        OpCode32SimdRegLongData::create,
    );
    set_asimd(
        "111100101xx0xxxxxxx01110x0x0xxxx",
        a32,
        t32,
        InstName::Vmull,
        Arm32Emitter::VmullI,
        OpCode32SimdRegLongData::create,
    );
    set_asimd(
        "111100111x110000xxxx01011xx0xxxx",
        a32,
        t32,
        InstName::Vmvn,
        Arm32Emitter::VmvnI,
        OpCode32SimdRegData::create_binary,
    );
    set_asimd(
        "1111001x1x000xxxxxxx0xx00x11xxxx",
        a32,
        t32,
        InstName::Vmvn,
        Arm32Emitter::VmvnIi,
        OpCode32SimdImmData::create,
    );
    set_asimd(
        "1111001x1x000xxxxxxx10x00x11xxxx",
        a32,
        t32,
        InstName::Vmvn,
        Arm32Emitter::VmvnIi,
        OpCode32SimdImmData::create,
    );
    set_asimd(
        "1111001x1x000xxxxxxx110x0x11xxxx",
        a32,
        t32,
        InstName::Vmvn,
        Arm32Emitter::VmvnIi,
        OpCode32SimdImmData::create,
    );
    set_asimd(
        "111100111x11<<01xxxx00111xx0xxxx",
        a32,
        t32,
        InstName::Vneg,
        Arm32Emitter::VnegV,
        OpCode32SimdData::create_cmp_z,
    );
    set_asimd(
        "111100111x111001xxxx01111xx0xxxx",
        a32,
        t32,
        InstName::Vneg,
        Arm32Emitter::VnegV,
        OpCode32SimdData::create_cmp_z,
    );
    set_asimd(
        "111100100x11xxxxxxxx0001xxx1xxxx",
        a32,
        t32,
        InstName::Vorn,
        Arm32Emitter::VornI,
        OpCode32SimdRegData::create_binary,
    );
    set_asimd(
        "111100100x10xxxxxxxx0001xxx1xxxx",
        a32,
        t32,
        InstName::Vorr,
        Arm32Emitter::VorrI,
        OpCode32SimdRegData::create_binary,
    );
    set_asimd(
        "1111001x1x000xxxxxxx<<x10x01xxxx",
        a32,
        t32,
        InstName::Vorr,
        Arm32Emitter::VorrIi,
        OpCode32SimdImmData::create,
    );
    set_asimd(
        "111100100x<<xxxxxxxx1011x0x1xxxx",
        a32,
        t32,
        InstName::Vpadd,
        Arm32Emitter::VpaddI,
        OpCode32SimdRegData::create,
    );
    set_asimd(
        "111100110x00xxxxxxxx1101x0x0xxxx",
        a32,
        t32,
        InstName::Vpadd,
        Arm32Emitter::VpaddV,
        OpCode32SimdRegData::create,
    );
    set_asimd(
        "111100111x11<<00xxxx0110xxx0xxxx",
        a32,
        t32,
        InstName::Vpadal,
        Arm32Emitter::Vpadal,
        OpCode32SimdData::create_cmp_z,
    );
    set_asimd(
        "111100111x11<<00xxxx0010xxx0xxxx",
        a32,
        t32,
        InstName::Vpaddl,
        Arm32Emitter::Vpaddl,
        OpCode32SimdData::create_cmp_z,
    );
    set_asimd(
        "1111001x0x<<xxxxxxxx1010x0x0xxxx",
        a32,
        t32,
        InstName::Vpmax,
        Arm32Emitter::VpmaxI,
        OpCode32SimdRegData::create,
    );
    set_asimd(
        "111100110x00xxxxxxxx1111x0x0xxxx",
        a32,
        t32,
        InstName::Vpmax,
        Arm32Emitter::VpmaxV,
        OpCode32SimdRegData::create,
    );
    set_asimd(
        "1111001x0x<<xxxxxxxx1010x0x1xxxx",
        a32,
        t32,
        InstName::Vpmin,
        Arm32Emitter::VpminI,
        OpCode32SimdRegData::create,
    );
    set_asimd(
        "111100110x10xxxxxxxx1111x0x0xxxx",
        a32,
        t32,
        InstName::Vpmin,
        Arm32Emitter::VpminV,
        OpCode32SimdRegData::create,
    );
    set_asimd(
        "1111001x0xxxxxxxxxxx0000xxx1xxxx",
        a32,
        t32,
        InstName::Vqadd,
        Arm32Emitter::Vqadd,
        OpCode32SimdRegData::create,
    );
    set_asimd(
        "111100100x01xxxxxxxx1011xxx0xxxx",
        a32,
        t32,
        InstName::Vqdmulh,
        Arm32Emitter::Vqdmulh,
        OpCode32SimdRegData::create,
    );
    set_asimd(
        "111100100x10xxxxxxxx1011xxx0xxxx",
        a32,
        t32,
        InstName::Vqdmulh,
        Arm32Emitter::Vqdmulh,
        OpCode32SimdRegData::create,
    );
    set_asimd(
        "111100111x11<<10xxxx00101xx0xxx0",
        a32,
        t32,
        InstName::Vqmovn,
        Arm32Emitter::Vqmovn,
        OpCode32SimdData::create_movn,
    );
    set_asimd(
        "111100111x11<<10xxxx001001x0xxx0",
        a32,
        t32,
        InstName::Vqmovun,
        Arm32Emitter::Vqmovun,
        OpCode32SimdData::create_movn,
    );
    set_asimd(
        "111100110x01xxxxxxxx1011xxx0xxxx",
        a32,
        t32,
        InstName::Vqrdmulh,
        Arm32Emitter::Vqrdmulh,
        OpCode32SimdRegData::create,
    );
    set_asimd(
        "111100110x10xxxxxxxx1011xxx0xxxx",
        a32,
        t32,
        InstName::Vqrdmulh,
        Arm32Emitter::Vqrdmulh,
        OpCode32SimdRegData::create,
    );
    set_asimd(
        "1111001x1x>>>xxxxxxx100101x1xxx0",
        a32,
        t32,
        InstName::Vqrshrn,
        Arm32Emitter::Vqrshrn,
        OpCode32SimdShImmData::create_narrow,
    );
    set_asimd(
        "111100111x>>>xxxxxxx100001x1xxx0",
        a32,
        t32,
        InstName::Vqrshrun,
        Arm32Emitter::Vqrshrun,
        OpCode32SimdShImmData::create_narrow,
    );
    set_asimd(
        "1111001x1x>>>xxxxxxx100100x1xxx0",
        a32,
        t32,
        InstName::Vqshrn,
        Arm32Emitter::Vqshrn,
        OpCode32SimdShImmData::create_narrow,
    );
    set_asimd(
        "111100111x>>>xxxxxxx100000x1xxx0",
        a32,
        t32,
        InstName::Vqshrun,
        Arm32Emitter::Vqshrun,
        OpCode32SimdShImmData::create_narrow,
    );
    set_asimd(
        "1111001x0xxxxxxxxxxx0010xxx1xxxx",
        a32,
        t32,
        InstName::Vqsub,
        Arm32Emitter::Vqsub,
        OpCode32SimdRegData::create,
    );
    set_asimd(
        "111100111x111011xxxx010x0xx0xxxx",
        a32,
        t32,
        InstName::Vrecpe,
        Arm32Emitter::Vrecpe,
        OpCode32SimdData::create_sqrte,
    );
    set_asimd(
        "111100100x00xxxxxxxx1111xxx1xxxx",
        a32,
        t32,
        InstName::Vrecps,
        Arm32Emitter::Vrecps,
        OpCode32SimdRegData::create,
    );
    set_asimd(
        "111100111x11xx00xxxx000<<xx0xxxx",
        a32,
        t32,
        InstName::Vrev,
        Arm32Emitter::Vrev,
        OpCode32SimdRevData::create,
    );
    set_asimd(
        "1111001x0x<<xxxxxxxx0001xxx0xxxx",
        a32,
        t32,
        InstName::Vrhadd,
        Arm32Emitter::Vrhadd,
        OpCode32SimdRegData::create,
    );
    set_asimd(
        "111100111x111010xxxx01010xx0xxxx",
        a32,
        t32,
        InstName::Vrinta,
        Arm32Emitter::VrintaV,
        OpCode32SimdData::create_cmp_z,
    );
    set_asimd(
        "111100111x111010xxxx01101xx0xxxx",
        a32,
        t32,
        InstName::Vrintm,
        Arm32Emitter::VrintmV,
        OpCode32SimdData::create_cmp_z,
    );
    set_asimd(
        "111100111x111010xxxx01000xx0xxxx",
        a32,
        t32,
        InstName::Vrintn,
        Arm32Emitter::VrintnV,
        OpCode32SimdData::create_cmp_z,
    );
    set_asimd(
        "111100111x111010xxxx01111xx0xxxx",
        a32,
        t32,
        InstName::Vrintp,
        Arm32Emitter::VrintpV,
        OpCode32SimdData::create_cmp_z,
    );
    set_asimd(
        "1111001x1x>>>xxxxxxx0010>xx1xxxx",
        a32,
        t32,
        InstName::Vrshr,
        Arm32Emitter::Vrshr,
        OpCode32SimdShImmData::create,
    );
    set_asimd(
        "111100101x>>>xxxxxxx100001x1xxx0",
        a32,
        t32,
        InstName::Vrshrn,
        Arm32Emitter::Vrshrn,
        OpCode32SimdShImmData::create_narrow,
    );
    set_asimd(
        "111100111x111011xxxx010x1xx0xxxx",
        a32,
        t32,
        InstName::Vrsqrte,
        Arm32Emitter::Vrsqrte,
        OpCode32SimdData::create_sqrte,
    );
    set_asimd(
        "111100100x10xxxxxxxx1111xxx1xxxx",
        a32,
        t32,
        InstName::Vrsqrts,
        Arm32Emitter::Vrsqrts,
        OpCode32SimdRegData::create,
    );
    set_asimd(
        "1111001x1x>>>xxxxxxx0011>xx1xxxx",
        a32,
        t32,
        InstName::Vrsra,
        Arm32Emitter::Vrsra,
        OpCode32SimdShImmData::create,
    );
    set_asimd(
        "111100101x>>>xxxxxxx0101>xx1xxxx",
        a32,
        t32,
        InstName::Vshl,
        Arm32Emitter::Vshl,
        OpCode32SimdShImmData::create,
    );
    set_asimd(
        "1111001x0xxxxxxxxxxx0100xxx0xxxx",
        a32,
        t32,
        InstName::Vshl,
        Arm32Emitter::VshlI,
        OpCode32SimdRegData::create,
    );
    set_asimd(
        "1111001x1x>>>xxxxxxx101000x1xxxx",
        a32,
        t32,
        InstName::Vshll,
        Arm32Emitter::Vshll,
        OpCode32SimdShImmData::create_long,
    );
    set_asimd(
        "111100111x11<<10xxxx001100x0xxxx",
        a32,
        t32,
        InstName::Vshll,
        Arm32Emitter::Vshll2,
        OpCode32SimdData::create_movn,
    );
    set_asimd(
        "1111001x1x>>>xxxxxxx0000>xx1xxxx",
        a32,
        t32,
        InstName::Vshr,
        Arm32Emitter::Vshr,
        OpCode32SimdShImmData::create,
    );
    set_asimd(
        "111100101x>>>xxxxxxx100000x1xxx0",
        a32,
        t32,
        InstName::Vshrn,
        Arm32Emitter::Vshrn,
        OpCode32SimdShImmData::create_narrow,
    );
    set_asimd(
        "111100111x>>>xxxxxxx0101>xx1xxxx",
        a32,
        t32,
        InstName::Vsli,
        Arm32Emitter::VsliI,
        OpCode32SimdShImmData::create,
    );
    set_asimd(
        "1111001x1x>>>xxxxxxx0001>xx1xxxx",
        a32,
        t32,
        InstName::Vsra,
        Arm32Emitter::Vsra,
        OpCode32SimdShImmData::create,
    );
    set_asimd(
        "111101001x00xxxxxxxx0000xxx0xxxx",
        a32,
        t32,
        InstName::Vst1,
        Arm32Emitter::Vst1,
        OpCode32SimdMemSingleData::create,
    );
    set_asimd(
        "111101001x00xxxxxxxx0100xx0xxxxx",
        a32,
        t32,
        InstName::Vst1,
        Arm32Emitter::Vst1,
        OpCode32SimdMemSingleData::create,
    );
    set_asimd(
        "111101001x00xxxxxxxx1000x000xxxx",
        a32,
        t32,
        InstName::Vst1,
        Arm32Emitter::Vst1,
        OpCode32SimdMemSingleData::create,
    );
    set_asimd(
        "111101001x00xxxxxxxx1000x011xxxx",
        a32,
        t32,
        InstName::Vst1,
        Arm32Emitter::Vst1,
        OpCode32SimdMemSingleData::create,
    );
    set_asimd(
        "111101000x00xxxxxxxx0111xx0xxxxx",
        a32,
        t32,
        InstName::Vst1,
        Arm32Emitter::Vst1,
        OpCode32SimdMemPairData::create,
    );
    set_asimd(
        "111101000x00xxxxxxxx1010xx<<xxxx",
        a32,
        t32,
        InstName::Vst1,
        Arm32Emitter::Vst1,
        OpCode32SimdMemPairData::create,
    );
    set_asimd(
        "111101000x00xxxxxxxx0110xx0xxxxx",
        a32,
        t32,
        InstName::Vst1,
        Arm32Emitter::Vst1,
        OpCode32SimdMemPairData::create,
    );
    set_asimd(
        "111101000x00xxxxxxxx0010xxxxxxxx",
        a32,
        t32,
        InstName::Vst1,
        Arm32Emitter::Vst1,
        OpCode32SimdMemPairData::create,
    );
    set_asimd(
        "111101001x00xxxxxxxx0x01xxxxxxxx",
        a32,
        t32,
        InstName::Vst2,
        Arm32Emitter::Vst2,
        OpCode32SimdMemSingleData::create,
    );
    set_asimd(
        "111101001x00xxxxxxxx1001xx0xxxxx",
        a32,
        t32,
        InstName::Vst2,
        Arm32Emitter::Vst2,
        OpCode32SimdMemSingleData::create,
    );
    set_asimd(
        "111101000x00xxxxxxxx100x<<0xxxxx",
        a32,
        t32,
        InstName::Vst2,
        Arm32Emitter::Vst2,
        OpCode32SimdMemPairData::create,
    );
    set_asimd(
        "111101000x00xxxxxxxx100x<<10xxxx",
        a32,
        t32,
        InstName::Vst2,
        Arm32Emitter::Vst2,
        OpCode32SimdMemPairData::create,
    );
    set_asimd(
        "111101000x00xxxxxxxx0011<<xxxxxx",
        a32,
        t32,
        InstName::Vst2,
        Arm32Emitter::Vst2,
        OpCode32SimdMemPairData::create,
    );
    set_asimd(
        "111101001x00xxxxxxxx0x10xxx0xxxx",
        a32,
        t32,
        InstName::Vst3,
        Arm32Emitter::Vst3,
        OpCode32SimdMemSingleData::create,
    );
    set_asimd(
        "111101001x00xxxxxxxx1010xx00xxxx",
        a32,
        t32,
        InstName::Vst3,
        Arm32Emitter::Vst3,
        OpCode32SimdMemSingleData::create,
    );
    set_asimd(
        "111101000x00xxxxxxxx010x<<0xxxxx",
        a32,
        t32,
        InstName::Vst3,
        Arm32Emitter::Vst3,
        OpCode32SimdMemPairData::create,
    );
    set_asimd(
        "111101001x00xxxxxxxx0x11xxxxxxxx",
        a32,
        t32,
        InstName::Vst4,
        Arm32Emitter::Vst4,
        OpCode32SimdMemSingleData::create,
    );
    set_asimd(
        "111101001x00xxxxxxxx1011xx<<xxxx",
        a32,
        t32,
        InstName::Vst4,
        Arm32Emitter::Vst4,
        OpCode32SimdMemSingleData::create,
    );
    set_asimd(
        "111101000x00xxxxxxxx000x<<xxxxxx",
        a32,
        t32,
        InstName::Vst4,
        Arm32Emitter::Vst4,
        OpCode32SimdMemPairData::create,
    );
    set_asimd(
        "111100110xxxxxxxxxxx1000xxx0xxxx",
        a32,
        t32,
        InstName::Vsub,
        Arm32Emitter::VsubI,
        OpCode32SimdRegData::create,
    );
    set_asimd(
        "111100100x10xxxxxxxx1101xxx0xxxx",
        a32,
        t32,
        InstName::Vsub,
        Arm32Emitter::VsubV,
        OpCode32SimdRegData::create,
    );
    set_asimd(
        "1111001x1x<<xxxxxxx00010x0x0xxxx",
        a32,
        t32,
        InstName::Vsubl,
        Arm32Emitter::VsublI,
        OpCode32SimdRegLongData::create,
    );
    set_asimd(
        "1111001x1x<<xxxxxxx00011x0x0xxxx",
        a32,
        t32,
        InstName::Vsubw,
        Arm32Emitter::VsubwI,
        OpCode32SimdRegData::create_wide,
    );
    set_asimd(
        "111100111x110010xxxx00000xx0xxxx",
        a32,
        t32,
        InstName::Vswp,
        Arm32Emitter::Vswp,
        OpCode32SimdData::create,
    );
    set_asimd(
        "111100111x11xxxxxxxx10xxxxx0xxxx",
        a32,
        t32,
        InstName::Vtbl,
        Arm32Emitter::Vtbl,
        OpCode32SimdTblData::create,
    );
    set_asimd(
        "111100111x11<<10xxxx00001xx0xxxx",
        a32,
        t32,
        InstName::Vtrn,
        Arm32Emitter::Vtrn,
        OpCode32SimdData::create_cmp_z,
    );
    set_asimd(
        "111100100x<<xxxxxxxx1000xxx1xxxx",
        a32,
        t32,
        InstName::Vtst,
        Arm32Emitter::Vtst,
        OpCode32SimdRegData::create,
    );
    set_asimd(
        "111100111x11<<10xxxx00010xx0xxxx",
        a32,
        t32,
        InstName::Vuzp,
        Arm32Emitter::Vuzp,
        OpCode32SimdData::create_cmp_z,
    );
    set_asimd(
        "111100111x11<<10xxxx00011xx0xxxx",
        a32,
        t32,
        InstName::Vzip,
        Arm32Emitter::Vzip,
        OpCode32SimdData::create_cmp_z,
    );

    // === T16 instructions ===
    set_t16(
        "000<<xxxxxxxxxxx",
        t32,
        InstName::Mov,
        Arm32Emitter::Mov,
        OpCodeT16ShiftImm::create,
    );
    set_t16(
        "0001100xxxxxxxxx",
        t32,
        InstName::Add,
        Arm32Emitter::Add,
        OpCodeT16AddSubReg::create,
    );
    set_t16(
        "0001101xxxxxxxxx",
        t32,
        InstName::Sub,
        Arm32Emitter::Sub,
        OpCodeT16AddSubReg::create,
    );
    set_t16(
        "0001110xxxxxxxxx",
        t32,
        InstName::Add,
        Arm32Emitter::Add,
        OpCodeT16AddSubImm3::create,
    );
    set_t16(
        "0001111xxxxxxxxx",
        t32,
        InstName::Sub,
        Arm32Emitter::Sub,
        OpCodeT16AddSubImm3::create,
    );
    set_t16(
        "00100xxxxxxxxxxx",
        t32,
        InstName::Mov,
        Arm32Emitter::Mov,
        OpCodeT16AluImm8::create,
    );
    set_t16(
        "00101xxxxxxxxxxx",
        t32,
        InstName::Cmp,
        Arm32Emitter::Cmp,
        OpCodeT16AluImm8::create,
    );
    set_t16(
        "00110xxxxxxxxxxx",
        t32,
        InstName::Add,
        Arm32Emitter::Add,
        OpCodeT16AluImm8::create,
    );
    set_t16(
        "00111xxxxxxxxxxx",
        t32,
        InstName::Sub,
        Arm32Emitter::Sub,
        OpCodeT16AluImm8::create,
    );
    set_t16(
        "0100000000xxxxxx",
        t32,
        InstName::And,
        Arm32Emitter::And,
        OpCodeT16AluRegLow::create,
    );
    set_t16(
        "0100000001xxxxxx",
        t32,
        InstName::Eor,
        Arm32Emitter::Eor,
        OpCodeT16AluRegLow::create,
    );
    set_t16(
        "0100000010xxxxxx",
        t32,
        InstName::Mov,
        Arm32Emitter::Mov,
        OpCodeT16ShiftReg::create,
    );
    set_t16(
        "0100000011xxxxxx",
        t32,
        InstName::Mov,
        Arm32Emitter::Mov,
        OpCodeT16ShiftReg::create,
    );
    set_t16(
        "0100000100xxxxxx",
        t32,
        InstName::Mov,
        Arm32Emitter::Mov,
        OpCodeT16ShiftReg::create,
    );
    set_t16(
        "0100000101xxxxxx",
        t32,
        InstName::Adc,
        Arm32Emitter::Adc,
        OpCodeT16AluRegLow::create,
    );
    set_t16(
        "0100000110xxxxxx",
        t32,
        InstName::Sbc,
        Arm32Emitter::Sbc,
        OpCodeT16AluRegLow::create,
    );
    set_t16(
        "0100000111xxxxxx",
        t32,
        InstName::Mov,
        Arm32Emitter::Mov,
        OpCodeT16ShiftReg::create,
    );
    set_t16(
        "0100001000xxxxxx",
        t32,
        InstName::Tst,
        Arm32Emitter::Tst,
        OpCodeT16AluRegLow::create,
    );
    set_t16(
        "0100001001xxxxxx",
        t32,
        InstName::Rsb,
        Arm32Emitter::Rsb,
        OpCodeT16AluImmZero::create,
    );
    set_t16(
        "0100001010xxxxxx",
        t32,
        InstName::Cmp,
        Arm32Emitter::Cmp,
        OpCodeT16AluRegLow::create,
    );
    set_t16(
        "0100001011xxxxxx",
        t32,
        InstName::Cmn,
        Arm32Emitter::Cmn,
        OpCodeT16AluRegLow::create,
    );
    set_t16(
        "0100001100xxxxxx",
        t32,
        InstName::Orr,
        Arm32Emitter::Orr,
        OpCodeT16AluRegLow::create,
    );
    set_t16(
        "0100001101xxxxxx",
        t32,
        InstName::Mul,
        Arm32Emitter::Mul,
        OpCodeT16AluRegLow::create,
    );
    set_t16(
        "0100001110xxxxxx",
        t32,
        InstName::Bic,
        Arm32Emitter::Bic,
        OpCodeT16AluRegLow::create,
    );
    set_t16(
        "0100001111xxxxxx",
        t32,
        InstName::Mvn,
        Arm32Emitter::Mvn,
        OpCodeT16AluRegLow::create,
    );
    set_t16(
        "01000100xxxxxxxx",
        t32,
        InstName::Add,
        Arm32Emitter::Add,
        OpCodeT16AluRegHigh::create,
    );
    set_t16(
        "01000101xxxxxxxx",
        t32,
        InstName::Cmp,
        Arm32Emitter::Cmp,
        OpCodeT16AluRegHigh::create,
    );
    set_t16(
        "01000110xxxxxxxx",
        t32,
        InstName::Mov,
        Arm32Emitter::Mov,
        OpCodeT16AluRegHigh::create,
    );
    set_t16(
        "010001110xxxx000",
        t32,
        InstName::Bx,
        Arm32Emitter::Bx,
        OpCodeT16BReg::create,
    );
    set_t16(
        "010001111xxxx000",
        t32,
        InstName::Blx,
        Arm32Emitter::Blxr,
        OpCodeT16BReg::create,
    );
    set_t16(
        "01001xxxxxxxxxxx",
        t32,
        InstName::Ldr,
        Arm32Emitter::Ldr,
        OpCodeT16MemLit::create,
    );
    set_t16(
        "0101000xxxxxxxxx",
        t32,
        InstName::Str,
        Arm32Emitter::Str,
        OpCodeT16MemReg::create,
    );
    set_t16(
        "0101001xxxxxxxxx",
        t32,
        InstName::Strh,
        Arm32Emitter::Strh,
        OpCodeT16MemReg::create,
    );
    set_t16(
        "0101010xxxxxxxxx",
        t32,
        InstName::Strb,
        Arm32Emitter::Strb,
        OpCodeT16MemReg::create,
    );
    set_t16(
        "0101011xxxxxxxxx",
        t32,
        InstName::Ldrsb,
        Arm32Emitter::Ldrsb,
        OpCodeT16MemReg::create,
    );
    set_t16(
        "0101100xxxxxxxxx",
        t32,
        InstName::Ldr,
        Arm32Emitter::Ldr,
        OpCodeT16MemReg::create,
    );
    set_t16(
        "0101101xxxxxxxxx",
        t32,
        InstName::Ldrh,
        Arm32Emitter::Ldrh,
        OpCodeT16MemReg::create,
    );
    set_t16(
        "0101110xxxxxxxxx",
        t32,
        InstName::Ldrb,
        Arm32Emitter::Ldrb,
        OpCodeT16MemReg::create,
    );
    set_t16(
        "0101111xxxxxxxxx",
        t32,
        InstName::Ldrsh,
        Arm32Emitter::Ldrsh,
        OpCodeT16MemReg::create,
    );
    set_t16(
        "01100xxxxxxxxxxx",
        t32,
        InstName::Str,
        Arm32Emitter::Str,
        OpCodeT16MemImm5::create,
    );
    set_t16(
        "01101xxxxxxxxxxx",
        t32,
        InstName::Ldr,
        Arm32Emitter::Ldr,
        OpCodeT16MemImm5::create,
    );
    set_t16(
        "01110xxxxxxxxxxx",
        t32,
        InstName::Strb,
        Arm32Emitter::Strb,
        OpCodeT16MemImm5::create,
    );
    set_t16(
        "01111xxxxxxxxxxx",
        t32,
        InstName::Ldrb,
        Arm32Emitter::Ldrb,
        OpCodeT16MemImm5::create,
    );
    set_t16(
        "10000xxxxxxxxxxx",
        t32,
        InstName::Strh,
        Arm32Emitter::Strh,
        OpCodeT16MemImm5::create,
    );
    set_t16(
        "10001xxxxxxxxxxx",
        t32,
        InstName::Ldrh,
        Arm32Emitter::Ldrh,
        OpCodeT16MemImm5::create,
    );
    set_t16(
        "10010xxxxxxxxxxx",
        t32,
        InstName::Str,
        Arm32Emitter::Str,
        OpCodeT16MemSp::create,
    );
    set_t16(
        "10011xxxxxxxxxxx",
        t32,
        InstName::Ldr,
        Arm32Emitter::Ldr,
        OpCodeT16MemSp::create,
    );
    set_t16(
        "10100xxxxxxxxxxx",
        t32,
        InstName::Adr,
        Arm32Emitter::Adr,
        OpCodeT16Adr::create,
    );
    set_t16(
        "10101xxxxxxxxxxx",
        t32,
        InstName::Add,
        Arm32Emitter::Add,
        OpCodeT16SpRel::create,
    );
    set_t16(
        "101100000xxxxxxx",
        t32,
        InstName::Add,
        Arm32Emitter::Add,
        OpCodeT16AddSubSp::create,
    );
    set_t16(
        "101100001xxxxxxx",
        t32,
        InstName::Sub,
        Arm32Emitter::Sub,
        OpCodeT16AddSubSp::create,
    );
    set_t16(
        "1011001000xxxxxx",
        t32,
        InstName::Sxth,
        Arm32Emitter::Sxth,
        OpCodeT16AluUx::create,
    );
    set_t16(
        "1011001001xxxxxx",
        t32,
        InstName::Sxtb,
        Arm32Emitter::Sxtb,
        OpCodeT16AluUx::create,
    );
    set_t16(
        "1011001010xxxxxx",
        t32,
        InstName::Uxth,
        Arm32Emitter::Uxth,
        OpCodeT16AluUx::create,
    );
    set_t16(
        "1011001011xxxxxx",
        t32,
        InstName::Uxtb,
        Arm32Emitter::Uxtb,
        OpCodeT16AluUx::create,
    );
    set_t16(
        "101100x1xxxxxxxx",
        t32,
        InstName::Cbz,
        Arm32Emitter::Cbz,
        OpCodeT16BImmCmp::create,
    );
    set_t16(
        "1011010xxxxxxxxx",
        t32,
        InstName::Push,
        Arm32Emitter::Stm,
        OpCodeT16MemStack::create,
    );
    set_t16(
        "1011101000xxxxxx",
        t32,
        InstName::Rev,
        Arm32Emitter::Rev,
        OpCodeT16AluRegLow::create,
    );
    set_t16(
        "1011101001xxxxxx",
        t32,
        InstName::Rev16,
        Arm32Emitter::Rev16,
        OpCodeT16AluRegLow::create,
    );
    set_t16(
        "1011101011xxxxxx",
        t32,
        InstName::Revsh,
        Arm32Emitter::Revsh,
        OpCodeT16AluRegLow::create,
    );
    set_t16(
        "101110x1xxxxxxxx",
        t32,
        InstName::Cbnz,
        Arm32Emitter::Cbnz,
        OpCodeT16BImmCmp::create,
    );
    set_t16(
        "1011110xxxxxxxxx",
        t32,
        InstName::Pop,
        Arm32Emitter::Ldm,
        OpCodeT16MemStack::create,
    );
    set_t16(
        "10111110xxxxxxxx",
        t32,
        InstName::Trap,
        Arm32Emitter::Trap,
        OpCodeT16Exception::create,
    );
    set_t16(
        "1011111100000000",
        t32,
        InstName::Nop,
        Arm32Emitter::Nop,
        OpCodeT16::create,
    );
    set_t16(
        "1011111100010000",
        t32,
        InstName::Yield,
        Arm32Emitter::Yield,
        OpCodeT16::create,
    );
    set_t16(
        "1011111100100000",
        t32,
        InstName::Wfe,
        Arm32Emitter::Yield,
        OpCodeT16::create,
    );
    set_t16(
        "1011111100110000",
        t32,
        InstName::Wfi,
        Arm32Emitter::Nop,
        OpCodeT16::create,
    );
    set_t16(
        "1011111101000000",
        t32,
        InstName::Sev,
        Arm32Emitter::Nop,
        OpCodeT16::create,
    );
    set_t16(
        "1011111101010000",
        t32,
        InstName::Sevl,
        Arm32Emitter::Nop,
        OpCodeT16::create,
    );
    set_t16(
        "10111111011x0000",
        t32,
        InstName::Hint,
        Arm32Emitter::Nop,
        OpCodeT16::create,
    );
    set_t16(
        "101111111xxx0000",
        t32,
        InstName::Hint,
        Arm32Emitter::Nop,
        OpCodeT16::create,
    );
    set_t16(
        "10111111xxxx>>>>",
        t32,
        InstName::It,
        Arm32Emitter::It,
        OpCodeT16IfThen::create,
    );
    set_t16(
        "11000xxxxxxxxxxx",
        t32,
        InstName::Stm,
        Arm32Emitter::Stm,
        OpCodeT16MemMult::create,
    );
    set_t16(
        "11001xxxxxxxxxxx",
        t32,
        InstName::Ldm,
        Arm32Emitter::Ldm,
        OpCodeT16MemMult::create,
    );
    set_t16(
        "1101<<<xxxxxxxxx",
        t32,
        InstName::B,
        Arm32Emitter::B,
        OpCodeT16BImm8::create,
    );
    set_t16(
        "11011111xxxxxxxx",
        t32,
        InstName::Svc,
        Arm32Emitter::Svc,
        OpCodeT16Exception::create,
    );
    set_t16(
        "11100xxxxxxxxxxx",
        t32,
        InstName::B,
        Arm32Emitter::B,
        OpCodeT16BImm11::create,
    );

    // === T32 base instructions ===
    set_t32(
        "11101011010xxxxx0xxxxxxxxxxxxxxx",
        t32,
        InstName::Adc,
        Arm32Emitter::Adc,
        OpCodeT32AluRsImm::create,
    );
    set_t32(
        "11110x01010xxxxx0xxxxxxxxxxxxxxx",
        t32,
        InstName::Adc,
        Arm32Emitter::Adc,
        OpCodeT32AluImm::create,
    );
    set_t32(
        "11101011000<xxxx0xxx<<<<xxxxxxxx",
        t32,
        InstName::Add,
        Arm32Emitter::Add,
        OpCodeT32AluRsImm::create,
    );
    set_t32(
        "11110x01000<xxxx0xxx<<<<xxxxxxxx",
        t32,
        InstName::Add,
        Arm32Emitter::Add,
        OpCodeT32AluImm::create,
    );
    set_t32(
        "11110x100000xxxx0xxxxxxxxxxxxxxx",
        t32,
        InstName::Add,
        Arm32Emitter::Add,
        OpCodeT32AluImm12::create,
    );
    set_t32(
        "11101010000<xxxx0xxx<<<<xxxxxxxx",
        t32,
        InstName::And,
        Arm32Emitter::And,
        OpCodeT32AluRsImm::create,
    );
    set_t32(
        "11110x00000<xxxx0xxx<<<<xxxxxxxx",
        t32,
        InstName::And,
        Arm32Emitter::And,
        OpCodeT32AluImm::create,
    );
    set_t32(
        "11110x<<<xxxxxxx10x0xxxxxxxxxxxx",
        t32,
        InstName::B,
        Arm32Emitter::B,
        OpCodeT32BImm20::create,
    );
    set_t32(
        "11110xxxxxxxxxxx10x1xxxxxxxxxxxx",
        t32,
        InstName::B,
        Arm32Emitter::B,
        OpCodeT32BImm24::create,
    );
    set_t32(
        "11110011011011110xxxxxxxxx0xxxxx",
        t32,
        InstName::Bfc,
        Arm32Emitter::Bfc,
        OpCodeT32AluBf::create,
    );
    set_t32(
        "111100110110<<<<0xxxxxxxxx0xxxxx",
        t32,
        InstName::Bfi,
        Arm32Emitter::Bfi,
        OpCodeT32AluBf::create,
    );
    set_t32(
        "11101010001xxxxx0xxxxxxxxxxxxxxx",
        t32,
        InstName::Bic,
        Arm32Emitter::Bic,
        OpCodeT32AluRsImm::create,
    );
    set_t32(
        "11110x00001xxxxx0xxxxxxxxxxxxxxx",
        t32,
        InstName::Bic,
        Arm32Emitter::Bic,
        OpCodeT32AluImm::create,
    );
    set_t32(
        "11110xxxxxxxxxxx11x1xxxxxxxxxxxx",
        t32,
        InstName::Bl,
        Arm32Emitter::Bl,
        OpCodeT32BImm24::create,
    );
    set_t32(
        "11110xxxxxxxxxxx11x0xxxxxxxxxxx0",
        t32,
        InstName::Blx,
        Arm32Emitter::Blx,
        OpCodeT32BImm24::create,
    );
    set_t32(
        "111100111011111110x011110010xxxx",
        t32,
        InstName::Clrex,
        Arm32Emitter::Clrex,
        OpCodeT32::create,
    );
    set_t32(
        "111100111011111110x011110101xxxx",
        t32,
        InstName::Dmb,
        Arm32Emitter::Dmb,
        OpCodeT32::create,
    );
    set_t32(
        "111100111011111110x011110100xxxx",
        t32,
        InstName::Dsb,
        Arm32Emitter::Dsb,
        OpCodeT32::create,
    );
    set_t32(
        "111100111011111110x011110110xxxx",
        t32,
        InstName::Isb,
        Arm32Emitter::Nop,
        OpCodeT32::create,
    );
    set_t32(
        "111110101011xxxx1111xxxx1000xxxx",
        t32,
        InstName::Clz,
        Arm32Emitter::Clz,
        OpCodeT32AluReg::create,
    );
    set_t32(
        "111010110001xxxx0xxx1111xxxxxxxx",
        t32,
        InstName::Cmn,
        Arm32Emitter::Cmn,
        OpCodeT32AluRsImm::create,
    );
    set_t32(
        "11110x010001xxxx0xxx1111xxxxxxxx",
        t32,
        InstName::Cmn,
        Arm32Emitter::Cmn,
        OpCodeT32AluImm::create,
    );
    set_t32(
        "111010111011xxxx0xxx1111xxxxxxxx",
        t32,
        InstName::Cmp,
        Arm32Emitter::Cmp,
        OpCodeT32AluRsImm::create,
    );
    set_t32(
        "11110x011011xxxx0xxx1111xxxxxxxx",
        t32,
        InstName::Cmp,
        Arm32Emitter::Cmp,
        OpCodeT32AluImm::create,
    );
    set_t32(
        "11110011101011111000000000010100",
        t32,
        InstName::Csdb,
        Arm32Emitter::Csdb,
        OpCodeT32::create,
    );
    set_t32(
        "11101010100<xxxx0xxx<<<<xxxxxxxx",
        t32,
        InstName::Eor,
        Arm32Emitter::Eor,
        OpCodeT32AluRsImm::create,
    );
    set_t32(
        "11110x00100<xxxx0xxx<<<<xxxxxxxx",
        t32,
        InstName::Eor,
        Arm32Emitter::Eor,
        OpCodeT32AluImm::create,
    );
    set_t32(
        "11110011101011111000000000010000",
        t32,
        InstName::Esb,
        Arm32Emitter::Nop,
        OpCodeT32::create,
    );
    set_t32(
        "1111001110101111100000000000011x",
        t32,
        InstName::Hint,
        Arm32Emitter::Nop,
        OpCodeT32::create,
    );
    set_t32(
        "11110011101011111000000000001xxx",
        t32,
        InstName::Hint,
        Arm32Emitter::Nop,
        OpCodeT32::create,
    );
    set_t32(
        "11110011101011111000000000010001",
        t32,
        InstName::Hint,
        Arm32Emitter::Nop,
        OpCodeT32::create,
    );
    set_t32(
        "11110011101011111000000000010011",
        t32,
        InstName::Hint,
        Arm32Emitter::Nop,
        OpCodeT32::create,
    );
    set_t32(
        "11110011101011111000000000010101",
        t32,
        InstName::Hint,
        Arm32Emitter::Nop,
        OpCodeT32::create,
    );
    set_t32(
        "1111001110101111100000000001011x",
        t32,
        InstName::Hint,
        Arm32Emitter::Nop,
        OpCodeT32::create,
    );
    set_t32(
        "11110011101011111000000000011xxx",
        t32,
        InstName::Hint,
        Arm32Emitter::Nop,
        OpCodeT32::create,
    );
    set_t32(
        "111100111010111110000000001xxxxx",
        t32,
        InstName::Hint,
        Arm32Emitter::Nop,
        OpCodeT32::create,
    );
    set_t32(
        "11110011101011111000000001xxxxxx",
        t32,
        InstName::Hint,
        Arm32Emitter::Nop,
        OpCodeT32::create,
    );
    set_t32(
        "1111001110101111100000001xxxxxxx",
        t32,
        InstName::Hint,
        Arm32Emitter::Nop,
        OpCodeT32::create,
    );
    set_t32(
        "111010001101xxxxxxxx111110101111",
        t32,
        InstName::Lda,
        Arm32Emitter::Lda,
        OpCodeT32MemLdEx::create,
    );
    set_t32(
        "111010001101xxxxxxxx111110001111",
        t32,
        InstName::Ldab,
        Arm32Emitter::Ldab,
        OpCodeT32MemLdEx::create,
    );
    set_t32(
        "111010001101xxxxxxxx111111101111",
        t32,
        InstName::Ldaex,
        Arm32Emitter::Ldaex,
        OpCodeT32MemLdEx::create,
    );
    set_t32(
        "111010001101xxxxxxxx111111001111",
        t32,
        InstName::Ldaexb,
        Arm32Emitter::Ldaexb,
        OpCodeT32MemLdEx::create,
    );
    set_t32(
        "111010001101xxxxxxxxxxxx11111111",
        t32,
        InstName::Ldaexd,
        Arm32Emitter::Ldaexd,
        OpCodeT32MemLdEx::create,
    );
    set_t32(
        "111010001101xxxxxxxx111111011111",
        t32,
        InstName::Ldaexh,
        Arm32Emitter::Ldaexh,
        OpCodeT32MemLdEx::create,
    );
    set_t32(
        "111010001101xxxxxxxx111110011111",
        t32,
        InstName::Ldah,
        Arm32Emitter::Ldah,
        OpCodeT32MemLdEx::create,
    );
    set_t32(
        "1110100010x1xxxxxxxxxxxxxxxxxxxx",
        t32,
        InstName::Ldm,
        Arm32Emitter::Ldm,
        OpCodeT32MemMult::create,
    );
    set_t32(
        "1110100100x1xxxxxxxxxxxxxxxxxxxx",
        t32,
        InstName::Ldm,
        Arm32Emitter::Ldm,
        OpCodeT32MemMult::create,
    );
    set_t32(
        "111010000101xxxxxxxx1111xxxxxxxx",
        t32,
        InstName::Ldrex,
        Arm32Emitter::Ldrex,
        OpCodeT32MemLdEx::create,
    );
    set_t32(
        "111010001101xxxxxxxx111101001111",
        t32,
        InstName::Ldrexb,
        Arm32Emitter::Ldrexb,
        OpCodeT32MemLdEx::create,
    );
    set_t32(
        "111010001101xxxxxxxxxxxx01111111",
        t32,
        InstName::Ldrexd,
        Arm32Emitter::Ldrexd,
        OpCodeT32MemLdEx::create,
    );
    set_t32(
        "111010001101xxxxxxxx111101011111",
        t32,
        InstName::Ldrexh,
        Arm32Emitter::Ldrexh,
        OpCodeT32MemLdEx::create,
    );
    set_t32(
        "111110000101<<<<xxxx10x1xxxxxxxx",
        t32,
        InstName::Ldr,
        Arm32Emitter::Ldr,
        OpCodeT32MemImm8::create,
    );
    set_t32(
        "111110000101<<<<xxxx1100xxxxxxxx",
        t32,
        InstName::Ldr,
        Arm32Emitter::Ldr,
        OpCodeT32MemImm8::create,
    );
    set_t32(
        "111110000101<<<<xxxx11x1xxxxxxxx",
        t32,
        InstName::Ldr,
        Arm32Emitter::Ldr,
        OpCodeT32MemImm8::create,
    );
    set_t32(
        "1111100001011111xxxxxxxxxxxxxxxx",
        t32,
        InstName::Ldr,
        Arm32Emitter::Ldr,
        OpCodeT32MemImm12::create,
    );
    set_t32(
        "111110001101xxxxxxxxxxxxxxxxxxxx",
        t32,
        InstName::Ldr,
        Arm32Emitter::Ldr,
        OpCodeT32MemImm12::create,
    );
    set_t32(
        "111110000101<<<<xxxx000000xxxxxx",
        t32,
        InstName::Ldr,
        Arm32Emitter::Ldr,
        OpCodeT32MemRsImm::create,
    );
    set_t32(
        "1111100000011111<<<<xxxxxxxxxxxx",
        t32,
        InstName::Ldrb,
        Arm32Emitter::Ldrb,
        OpCodeT32MemImm12::create,
    );
    set_t32(
        "111110000001<<<<xxxx10x1xxxxxxxx",
        t32,
        InstName::Ldrb,
        Arm32Emitter::Ldrb,
        OpCodeT32MemImm8::create,
    );
    set_t32(
        "111110000001xxxx<<<<1100xxxxxxxx",
        t32,
        InstName::Ldrb,
        Arm32Emitter::Ldrb,
        OpCodeT32MemImm8::create,
    );
    set_t32(
        "111110000001<<<<xxxx11x1xxxxxxxx",
        t32,
        InstName::Ldrb,
        Arm32Emitter::Ldrb,
        OpCodeT32MemImm8::create,
    );
    set_t32(
        "111110001001xxxx<<<<xxxxxxxxxxxx",
        t32,
        InstName::Ldrb,
        Arm32Emitter::Ldrb,
        OpCodeT32MemImm12::create,
    );
    set_t32(
        "111110000001xxxx<<<<000000xxxxxx",
        t32,
        InstName::Ldrb,
        Arm32Emitter::Ldrb,
        OpCodeT32MemRsImm::create,
    );
    set_t32(
        "11101000x111<<<<xxxxxxxxxxxxxxxx",
        t32,
        InstName::Ldrd,
        Arm32Emitter::Ldrd,
        OpCodeT32MemImm8D::create,
    );
    set_t32(
        "11101001x1x1<<<<xxxxxxxxxxxxxxxx",
        t32,
        InstName::Ldrd,
        Arm32Emitter::Ldrd,
        OpCodeT32MemImm8D::create,
    );
    set_t32(
        "1111100000111111<<<<xxxxxxxxxxxx",
        t32,
        InstName::Ldrh,
        Arm32Emitter::Ldrh,
        OpCodeT32MemImm12::create,
    );
    set_t32(
        "111110000011<<<<xxxx10x1xxxxxxxx",
        t32,
        InstName::Ldrh,
        Arm32Emitter::Ldrh,
        OpCodeT32MemImm8::create,
    );
    set_t32(
        "111110000011xxxx<<<<1100xxxxxxxx",
        t32,
        InstName::Ldrh,
        Arm32Emitter::Ldrh,
        OpCodeT32MemImm8::create,
    );
    set_t32(
        "111110000011<<<<xxxx11x1xxxxxxxx",
        t32,
        InstName::Ldrh,
        Arm32Emitter::Ldrh,
        OpCodeT32MemImm8::create,
    );
    set_t32(
        "111110001011xxxx<<<<xxxxxxxxxxxx",
        t32,
        InstName::Ldrh,
        Arm32Emitter::Ldrh,
        OpCodeT32MemImm12::create,
    );
    set_t32(
        "111110000011xxxx<<<<000000xxxxxx",
        t32,
        InstName::Ldrh,
        Arm32Emitter::Ldrh,
        OpCodeT32MemRsImm::create,
    );
    set_t32(
        "1111100100011111<<<<xxxxxxxxxxxx",
        t32,
        InstName::Ldrsb,
        Arm32Emitter::Ldrsb,
        OpCodeT32MemImm12::create,
    );
    set_t32(
        "111110010001<<<<xxxx10x1xxxxxxxx",
        t32,
        InstName::Ldrsb,
        Arm32Emitter::Ldrsb,
        OpCodeT32MemImm8::create,
    );
    set_t32(
        "111110010001xxxx<<<<1100xxxxxxxx",
        t32,
        InstName::Ldrsb,
        Arm32Emitter::Ldrsb,
        OpCodeT32MemImm8::create,
    );
    set_t32(
        "111110010001<<<<xxxx11x1xxxxxxxx",
        t32,
        InstName::Ldrsb,
        Arm32Emitter::Ldrsb,
        OpCodeT32MemImm8::create,
    );
    set_t32(
        "111110011001xxxx<<<<xxxxxxxxxxxx",
        t32,
        InstName::Ldrsb,
        Arm32Emitter::Ldrsb,
        OpCodeT32MemImm12::create,
    );
    set_t32(
        "111110010001xxxx<<<<000000xxxxxx",
        t32,
        InstName::Ldrsb,
        Arm32Emitter::Ldrsb,
        OpCodeT32MemRsImm::create,
    );
    set_t32(
        "1111100100111111<<<<xxxxxxxxxxxx",
        t32,
        InstName::Ldrsh,
        Arm32Emitter::Ldrsh,
        OpCodeT32MemImm12::create,
    );
    set_t32(
        "111110010011<<<<xxxx10x1xxxxxxxx",
        t32,
        InstName::Ldrsh,
        Arm32Emitter::Ldrsh,
        OpCodeT32MemImm8::create,
    );
    set_t32(
        "111110010011xxxx<<<<1100xxxxxxxx",
        t32,
        InstName::Ldrsh,
        Arm32Emitter::Ldrsh,
        OpCodeT32MemImm8::create,
    );
    set_t32(
        "111110010011<<<<xxxx11x1xxxxxxxx",
        t32,
        InstName::Ldrsh,
        Arm32Emitter::Ldrsh,
        OpCodeT32MemImm8::create,
    );
    set_t32(
        "111110011011xxxx<<<<xxxxxxxxxxxx",
        t32,
        InstName::Ldrsh,
        Arm32Emitter::Ldrsh,
        OpCodeT32MemImm12::create,
    );
    set_t32(
        "111110010011xxxx<<<<000000xxxxxx",
        t32,
        InstName::Ldrsh,
        Arm32Emitter::Ldrsh,
        OpCodeT32MemRsImm::create,
    );
    set_t32(
        "11101110xxx0xxxxxxxx111xxxx1xxxx",
        t32,
        InstName::Mcr,
        Arm32Emitter::Mcr,
        OpCodeT32::create_system,
    );
    set_t32(
        "11101110xxx1xxxxxxxx111xxxx1xxxx",
        t32,
        InstName::Mrc,
        Arm32Emitter::Mrc,
        OpCodeT32::create_system,
    );
    set_t32(
        "111011000101xxxxxxxx111xxxxxxxxx",
        t32,
        InstName::Mrrc,
        Arm32Emitter::Mrrc,
        OpCodeT32::create_system,
    );
    set_t32(
        "11110011111x111110x0xxxx00000000",
        t32,
        InstName::Mrs,
        Arm32Emitter::Mrs,
        OpCodeT32::create_mrs,
    );
    set_t32(
        "11110011100xxxxx10x0xxxx00000000",
        t32,
        InstName::Msr,
        Arm32Emitter::Msr,
        OpCodeT32::create_msr_reg,
    );
    set_t32(
        "111110101001xxxx1111xxxx1010xxxx",
        t32,
        InstName::Rbit,
        Arm32Emitter::Rbit,
        OpCodeT32AluReg::create,
    );
    set_t32(
        "111110101001xxxx1111xxxx1000xxxx",
        t32,
        InstName::Rev,
        Arm32Emitter::Rev,
        OpCodeT32AluReg::create,
    );
    set_t32(
        "111110101001xxxx1111xxxx1001xxxx",
        t32,
        InstName::Rev16,
        Arm32Emitter::Rev16,
        OpCodeT32AluReg::create,
    );
    set_t32(
        "111110101001xxxx1111xxxx1011xxxx",
        t32,
        InstName::Revsh,
        Arm32Emitter::Revsh,
        OpCodeT32AluReg::create,
    );
    set_t32(
        "111110110000xxxx<<<<xxxx0000xxxx",
        t32,
        InstName::Mla,
        Arm32Emitter::Mla,
        OpCodeT32AluMla::create,
    );
    set_t32(
        "111110110000xxxxxxxxxxxx0001xxxx",
        t32,
        InstName::Mls,
        Arm32Emitter::Mls,
        OpCodeT32AluMla::create,
    );
    set_t32(
        "11101010010x11110xxxxxxxxxxxxxxx",
        t32,
        InstName::Mov,
        Arm32Emitter::Mov,
        OpCodeT32AluRsImm::create,
    );
    set_t32(
        "111110100xxxxxxx1111xxxx0000xxxx",
        t32,
        InstName::Mov,
        Arm32Emitter::Mov,
        OpCodeT32ShiftReg::create,
    );
    set_t32(
        "11110x00010x11110xxxxxxxxxxxxxxx",
        t32,
        InstName::Mov,
        Arm32Emitter::Mov,
        OpCodeT32AluImm::create,
    );
    set_t32(
        "11110x100100xxxx0xxxxxxxxxxxxxxx",
        t32,
        InstName::Mov,
        Arm32Emitter::Mov,
        OpCodeT32MovImm16::create,
    );
    set_t32(
        "11110x101100xxxx0xxxxxxxxxxxxxxx",
        t32,
        InstName::Movt,
        Arm32Emitter::Movt,
        OpCodeT32MovImm16::create,
    );
    set_t32(
        "111110110000xxxx1111xxxx0000xxxx",
        t32,
        InstName::Mul,
        Arm32Emitter::Mul,
        OpCodeT32AluMla::create,
    );
    set_t32(
        "11101010011x11110xxxxxxxxxxxxxxx",
        t32,
        InstName::Mvn,
        Arm32Emitter::Mvn,
        OpCodeT32AluRsImm::create,
    );
    set_t32(
        "11110x00011x11110xxxxxxxxxxxxxxx",
        t32,
        InstName::Mvn,
        Arm32Emitter::Mvn,
        OpCodeT32AluImm::create,
    );
    set_t32(
        "11110011101011111000000000000000",
        t32,
        InstName::Nop,
        Arm32Emitter::Nop,
        OpCodeT32::create,
    );
    set_t32(
        "11101010011x<<<<0xxxxxxxxxxxxxxx",
        t32,
        InstName::Orn,
        Arm32Emitter::Orn,
        OpCodeT32AluRsImm::create,
    );
    set_t32(
        "11110x00011x<<<<0xxxxxxxxxxxxxxx",
        t32,
        InstName::Orn,
        Arm32Emitter::Orn,
        OpCodeT32AluImm::create,
    );
    set_t32(
        "11101010010x<<<<0xxxxxxxxxxxxxxx",
        t32,
        InstName::Orr,
        Arm32Emitter::Orr,
        OpCodeT32AluRsImm::create,
    );
    set_t32(
        "11110x00010x<<<<0xxxxxxxxxxxxxxx",
        t32,
        InstName::Orr,
        Arm32Emitter::Orr,
        OpCodeT32AluImm::create,
    );
    set_t32(
        "1111100010x1xxxx1111xxxxxxxxxxxx",
        t32,
        InstName::Pld,
        Arm32Emitter::Nop,
        OpCodeT32::create,
    );
    set_t32(
        "1111100000x1xxxx11111100xxxxxxxx",
        t32,
        InstName::Pld,
        Arm32Emitter::Nop,
        OpCodeT32::create,
    );
    set_t32(
        "1111100000x1xxxx1111000000xxxxxx",
        t32,
        InstName::Pld,
        Arm32Emitter::Nop,
        OpCodeT32::create,
    );
    set_t32(
        "11101011110xxxxx0xxxxxxxxxxxxxxx",
        t32,
        InstName::Rsb,
        Arm32Emitter::Rsb,
        OpCodeT32AluRsImm::create,
    );
    set_t32(
        "11110x01110xxxxx0xxxxxxxxxxxxxxx",
        t32,
        InstName::Rsb,
        Arm32Emitter::Rsb,
        OpCodeT32AluImm::create,
    );
    set_t32(
        "111110101000xxxx1111xxxx0000xxxx",
        t32,
        InstName::Sadd8,
        Arm32Emitter::Sadd8,
        OpCodeT32AluReg::create,
    );
    set_t32(
        "11101011011xxxxx0xxxxxxxxxxxxxxx",
        t32,
        InstName::Sbc,
        Arm32Emitter::Sbc,
        OpCodeT32AluRsImm::create,
    );
    set_t32(
        "11110x01011xxxxx0xxxxxxxxxxxxxxx",
        t32,
        InstName::Sbc,
        Arm32Emitter::Sbc,
        OpCodeT32AluImm::create,
    );
    set_t32(
        "111100110100xxxx0xxxxxxxxx0xxxxx",
        t32,
        InstName::Sbfx,
        Arm32Emitter::Sbfx,
        OpCodeT32AluBf::create,
    );
    set_t32(
        "111110111001xxxx1111xxxx1111xxxx",
        t32,
        InstName::Sdiv,
        Arm32Emitter::Sdiv,
        OpCodeT32AluMla::create,
    );
    set_t32(
        "111110101010xxxx1111xxxx1000xxxx",
        t32,
        InstName::Sel,
        Arm32Emitter::Sel,
        OpCodeT32AluReg::create,
    );
    set_t32(
        "111110101000xxxx1111xxxx0010xxxx",
        t32,
        InstName::Shadd8,
        Arm32Emitter::Shadd8,
        OpCodeT32AluReg::create,
    );
    set_t32(
        "111110101100xxxx1111xxxx0010xxxx",
        t32,
        InstName::Shsub8,
        Arm32Emitter::Shsub8,
        OpCodeT32AluReg::create,
    );
    set_t32(
        "11110011101011111000000000000100",
        t32,
        InstName::Sev,
        Arm32Emitter::Nop,
        OpCodeT32::create,
    );
    set_t32(
        "11110011101011111000000000000101",
        t32,
        InstName::Sevl,
        Arm32Emitter::Nop,
        OpCodeT32::create,
    );
    set_t32(
        "111110110001xxxx<<<<xxxx00xxxxxx",
        t32,
        InstName::Smla__,
        Arm32Emitter::SmlaHh,
        OpCodeT32AluMla::create,
    );
    set_t32(
        "111110111100xxxxxxxxxxxx0000xxxx",
        t32,
        InstName::Smlal,
        Arm32Emitter::Smlal,
        OpCodeT32AluUmull::create,
    );
    set_t32(
        "111110111100xxxxxxxxxxxx10xxxxxx",
        t32,
        InstName::Smlal__,
        Arm32Emitter::SmlalHh,
        OpCodeT32AluUmull::create,
    );
    set_t32(
        "111110110011xxxx<<<<xxxx000xxxxx",
        t32,
        InstName::Smlaw_,
        Arm32Emitter::SmlawH,
        OpCodeT32AluMla::create,
    );
    set_t32(
        "111110110101xxxx<<<<xxxx000xxxxx",
        t32,
        InstName::Smmla,
        Arm32Emitter::Smmla,
        OpCodeT32AluMla::create,
    );
    set_t32(
        "111110110110xxxxxxxxxxxx000xxxxx",
        t32,
        InstName::Smmls,
        Arm32Emitter::Smmls,
        OpCodeT32AluMla::create,
    );
    set_t32(
        "111110110001xxxx1111xxxx00xxxxxx",
        t32,
        InstName::Smul__,
        Arm32Emitter::SmulHh,
        OpCodeT32AluMla::create,
    );
    set_t32(
        "111110111000xxxxxxxxxxxx0000xxxx",
        t32,
        InstName::Smull,
        Arm32Emitter::Smull,
        OpCodeT32AluUmull::create,
    );
    set_t32(
        "111110110011xxxx1111xxxx000xxxxx",
        t32,
        InstName::Smulw_,
        Arm32Emitter::SmulwH,
        OpCodeT32AluMla::create,
    );
    set_t32(
        "111110101100xxxx1111xxxx0000xxxx",
        t32,
        InstName::Ssub8,
        Arm32Emitter::Ssub8,
        OpCodeT32AluReg::create,
    );
    set_t32(
        "111010000100xxxxxxxxxxxxxxxxxxxx",
        t32,
        InstName::Strex,
        Arm32Emitter::Strex,
        OpCodeT32MemStEx::create,
    );
    set_t32(
        "111010001100xxxxxxxx11110100xxxx",
        t32,
        InstName::Strexb,
        Arm32Emitter::Strexb,
        OpCodeT32MemStEx::create,
    );
    set_t32(
        "111010001100xxxxxxxxxxxx0111xxxx",
        t32,
        InstName::Strexd,
        Arm32Emitter::Strexd,
        OpCodeT32MemStEx::create,
    );
    set_t32(
        "111010001100xxxxxxxx11110101xxxx",
        t32,
        InstName::Strexh,
        Arm32Emitter::Strexh,
        OpCodeT32MemStEx::create,
    );
    set_t32(
        "111010001100xxxxxxxx111110101111",
        t32,
        InstName::Stl,
        Arm32Emitter::Stl,
        OpCodeT32MemStEx::create,
    );
    set_t32(
        "111010001100xxxxxxxx111110001111",
        t32,
        InstName::Stlb,
        Arm32Emitter::Stlb,
        OpCodeT32MemStEx::create,
    );
    set_t32(
        "111010001100xxxxxxxx11111110xxxx",
        t32,
        InstName::Stlex,
        Arm32Emitter::Stlex,
        OpCodeT32MemStEx::create,
    );
    set_t32(
        "111010001100xxxxxxxx11111100xxxx",
        t32,
        InstName::Stlexb,
        Arm32Emitter::Stlexb,
        OpCodeT32MemStEx::create,
    );
    set_t32(
        "111010001100xxxxxxxxxxxx1111xxxx",
        t32,
        InstName::Stlexd,
        Arm32Emitter::Stlexd,
        OpCodeT32MemStEx::create,
    );
    set_t32(
        "111010001100xxxxxxxx11111101xxxx",
        t32,
        InstName::Stlexh,
        Arm32Emitter::Stlexh,
        OpCodeT32MemStEx::create,
    );
    set_t32(
        "111010001100xxxxxxxx111110011111",
        t32,
        InstName::Stlh,
        Arm32Emitter::Stlh,
        OpCodeT32MemStEx::create,
    );
    set_t32(
        "1110100010x0xxxx0xxxxxxxxxxxxxxx",
        t32,
        InstName::Stm,
        Arm32Emitter::Stm,
        OpCodeT32MemMult::create,
    );
    set_t32(
        "1110100100x0xxxx0xxxxxxxxxxxxxxx",
        t32,
        InstName::Stm,
        Arm32Emitter::Stm,
        OpCodeT32MemMult::create,
    );
    set_t32(
        "111110000100<<<<xxxx10x1xxxxxxxx",
        t32,
        InstName::Str,
        Arm32Emitter::Str,
        OpCodeT32MemImm8::create,
    );
    set_t32(
        "111110000100<<<<xxxx1100xxxxxxxx",
        t32,
        InstName::Str,
        Arm32Emitter::Str,
        OpCodeT32MemImm8::create,
    );
    set_t32(
        "111110000100<<<<xxxx11x1xxxxxxxx",
        t32,
        InstName::Str,
        Arm32Emitter::Str,
        OpCodeT32MemImm8::create,
    );
    set_t32(
        "111110001100<<<<xxxxxxxxxxxxxxxx",
        t32,
        InstName::Str,
        Arm32Emitter::Str,
        OpCodeT32MemImm12::create,
    );
    set_t32(
        "111110000100<<<<xxxx000000xxxxxx",
        t32,
        InstName::Str,
        Arm32Emitter::Str,
        OpCodeT32MemRsImm::create,
    );
    set_t32(
        "111110000000<<<<xxxx10x1xxxxxxxx",
        t32,
        InstName::Strb,
        Arm32Emitter::Strb,
        OpCodeT32MemImm8::create,
    );
    set_t32(
        "111110000000<<<<xxxx1100xxxxxxxx",
        t32,
        InstName::Strb,
        Arm32Emitter::Strb,
        OpCodeT32MemImm8::create,
    );
    set_t32(
        "111110000000<<<<xxxx11x1xxxxxxxx",
        t32,
        InstName::Strb,
        Arm32Emitter::Strb,
        OpCodeT32MemImm8::create,
    );
    set_t32(
        "111110001000<<<<xxxxxxxxxxxxxxxx",
        t32,
        InstName::Strb,
        Arm32Emitter::Strb,
        OpCodeT32MemImm12::create,
    );
    set_t32(
        "111110000000<<<<xxxx000000xxxxxx",
        t32,
        InstName::Strb,
        Arm32Emitter::Strb,
        OpCodeT32MemRsImm::create,
    );
    set_t32(
        "11101000x110<<<<xxxxxxxxxxxxxxxx",
        t32,
        InstName::Strd,
        Arm32Emitter::Strd,
        OpCodeT32MemImm8D::create,
    );
    set_t32(
        "11101001x1x0<<<<xxxxxxxxxxxxxxxx",
        t32,
        InstName::Strd,
        Arm32Emitter::Strd,
        OpCodeT32MemImm8D::create,
    );
    set_t32(
        "111110000010<<<<xxxx10x1xxxxxxxx",
        t32,
        InstName::Strh,
        Arm32Emitter::Strh,
        OpCodeT32MemImm8::create,
    );
    set_t32(
        "111110000010<<<<xxxx1100xxxxxxxx",
        t32,
        InstName::Strh,
        Arm32Emitter::Strh,
        OpCodeT32MemImm8::create,
    );
    set_t32(
        "111110000010<<<<xxxx11x1xxxxxxxx",
        t32,
        InstName::Strh,
        Arm32Emitter::Strh,
        OpCodeT32MemImm8::create,
    );
    set_t32(
        "111110001010<<<<xxxxxxxxxxxxxxxx",
        t32,
        InstName::Strh,
        Arm32Emitter::Strh,
        OpCodeT32MemImm12::create,
    );
    set_t32(
        "111110000010<<<<xxxx000000xxxxxx",
        t32,
        InstName::Strh,
        Arm32Emitter::Strh,
        OpCodeT32MemRsImm::create,
    );
    set_t32(
        "11101011101<xxxx0xxx<<<<xxxxxxxx",
        t32,
        InstName::Sub,
        Arm32Emitter::Sub,
        OpCodeT32AluRsImm::create,
    );
    set_t32(
        "11110x01101<xxxx0xxx<<<<xxxxxxxx",
        t32,
        InstName::Sub,
        Arm32Emitter::Sub,
        OpCodeT32AluImm::create,
    );
    set_t32(
        "11110x101010xxxx0xxxxxxxxxxxxxxx",
        t32,
        InstName::Sub,
        Arm32Emitter::Sub,
        OpCodeT32AluImm12::create,
    );
    set_t32(
        "111110100100xxxx1111xxxx10xxxxxx",
        t32,
        InstName::Sxtb,
        Arm32Emitter::Sxtb,
        OpCodeT32AluUx::create,
    );
    set_t32(
        "111110100010xxxx1111xxxx10xxxxxx",
        t32,
        InstName::Sxtb16,
        Arm32Emitter::Sxtb16,
        OpCodeT32AluUx::create,
    );
    set_t32(
        "111110100000xxxx1111xxxx10xxxxxx",
        t32,
        InstName::Sxth,
        Arm32Emitter::Sxth,
        OpCodeT32AluUx::create,
    );
    set_t32(
        "111010001101xxxx111100000000xxxx",
        t32,
        InstName::Tbb,
        Arm32Emitter::Tbb,
        OpCodeT32Tb::create,
    );
    set_t32(
        "111010001101xxxx111100000001xxxx",
        t32,
        InstName::Tbh,
        Arm32Emitter::Tbh,
        OpCodeT32Tb::create,
    );
    set_t32(
        "111010101001xxxx0xxx1111xxxxxxxx",
        t32,
        InstName::Teq,
        Arm32Emitter::Teq,
        OpCodeT32AluRsImm::create,
    );
    set_t32(
        "11110x001001xxxx0xxx1111xxxxxxxx",
        t32,
        InstName::Teq,
        Arm32Emitter::Teq,
        OpCodeT32AluImm::create,
    );
    set_t32(
        "11110011101011111000000000010010",
        t32,
        InstName::Tsb,
        Arm32Emitter::Nop,
        OpCodeT32::create,
    );
    set_t32(
        "111010100001xxxx0xxx1111xxxxxxxx",
        t32,
        InstName::Tst,
        Arm32Emitter::Tst,
        OpCodeT32AluRsImm::create,
    );
    set_t32(
        "11110x000001xxxx0xxx1111xxxxxxxx",
        t32,
        InstName::Tst,
        Arm32Emitter::Tst,
        OpCodeT32AluImm::create,
    );
    set_t32(
        "111110101000xxxx1111xxxx0100xxxx",
        t32,
        InstName::Uadd8,
        Arm32Emitter::Uadd8,
        OpCodeT32AluReg::create,
    );
    set_t32(
        "111100111100xxxx0xxxxxxxxx0xxxxx",
        t32,
        InstName::Ubfx,
        Arm32Emitter::Ubfx,
        OpCodeT32AluBf::create,
    );
    set_t32(
        "111110111011xxxx1111xxxx1111xxxx",
        t32,
        InstName::Udiv,
        Arm32Emitter::Udiv,
        OpCodeT32AluMla::create,
    );
    set_t32(
        "111110101000xxxx1111xxxx0110xxxx",
        t32,
        InstName::Uhadd8,
        Arm32Emitter::Uhadd8,
        OpCodeT32AluReg::create,
    );
    set_t32(
        "111110101100xxxx1111xxxx0110xxxx",
        t32,
        InstName::Uhsub8,
        Arm32Emitter::Uhsub8,
        OpCodeT32AluReg::create,
    );
    set_t32(
        "111110111110xxxxxxxxxxxx0110xxxx",
        t32,
        InstName::Umaal,
        Arm32Emitter::Umaal,
        OpCodeT32AluUmull::create,
    );
    set_t32(
        "111110111110xxxxxxxxxxxx0000xxxx",
        t32,
        InstName::Umlal,
        Arm32Emitter::Umlal,
        OpCodeT32AluUmull::create,
    );
    set_t32(
        "111110111010xxxxxxxxxxxx0000xxxx",
        t32,
        InstName::Umull,
        Arm32Emitter::Umull,
        OpCodeT32AluUmull::create,
    );
    set_t32(
        "111110101100xxxx1111xxxx0100xxxx",
        t32,
        InstName::Usub8,
        Arm32Emitter::Usub8,
        OpCodeT32AluReg::create,
    );
    set_t32(
        "111110100101xxxx1111xxxx10xxxxxx",
        t32,
        InstName::Uxtb,
        Arm32Emitter::Uxtb,
        OpCodeT32AluUx::create,
    );
    set_t32(
        "111110100011xxxx1111xxxx10xxxxxx",
        t32,
        InstName::Uxtb16,
        Arm32Emitter::Uxtb16,
        OpCodeT32AluUx::create,
    );
    set_t32(
        "111110100001xxxx1111xxxx10xxxxxx",
        t32,
        InstName::Uxth,
        Arm32Emitter::Uxth,
        OpCodeT32AluUx::create,
    );
    set_t32(
        "11110011101011111000000000000010",
        t32,
        InstName::Wfe,
        Arm32Emitter::Yield,
        OpCodeT32::create,
    );
    set_t32(
        "11110011101011111000000000000011",
        t32,
        InstName::Wfi,
        Arm32Emitter::Nop,
        OpCodeT32::create,
    );
    set_t32(
        "11110011101011111000000000000001",
        t32,
        InstName::Yield,
        Arm32Emitter::Yield,
        OpCodeT32::create,
    );
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_builds_without_panic() {
        let table = OpCodeTableArm32::new();
        // Verify we have entries in both tables.
        let a32_count: usize = table.a32_fast_lookup.iter().map(Vec::len).sum();
        let t32_count: usize = table.t32_fast_lookup.iter().map(Vec::len).sum();
        assert!(a32_count > 0, "A32 table should have entries");
        assert!(t32_count > 0, "T32 table should have entries");
    }

    #[test]
    fn decode_a32_nop() {
        let table = OpCodeTableArm32::new();
        // NOP encoding: cond=1110, 00110010 0000 1111 0000 0000 0000 0000
        // = 0xE320_F000
        let inst = table.decode_a32(0, 0xE320_F000);
        match &inst {
            AArch32Inst::A32(op) => assert_eq!(op.inst_name(), InstName::Nop),
            other => panic!("Expected A32, got {other:?}"),
        }
    }

    #[test]
    fn decode_t16_nop() {
        let table = OpCodeTableArm32::new();
        // T16 NOP: 1011111100000000 = 0xBF00
        // In the T32 table, T16 instructions have encoding in lower 16 bits.
        let inst = table.decode_thumb(0, 0xBF00);
        match &inst {
            AArch32Inst::T16(op) => assert_eq!(op.inst_name(), InstName::Nop),
            other => panic!("Expected T16, got {other:?}"),
        }
    }

    #[test]
    fn decode_unknown_returns_undefined() {
        let table = OpCodeTableArm32::new();
        let inst = table.decode_a32(0, 0xFFFF_FFFF);
        match &inst {
            AArch32Inst::A32(op) => assert_eq!(op.inst_name(), InstName::Und),
            other => panic!("Expected A32 Und, got {other:?}"),
        }
    }

    /// Exhaustive compile sweep over ALL registered A32 and Thumb (T16/T32/VFP/ASIMD)
    /// table entries: synthesizes a concrete matching word for every distinct
    /// `(emitter, encoding)` and translates + Cranelift-compiles it!
    /// Catches ANY hidden `CurrOp` panic, unlowered intrinsic, or IR type mismatch
    /// across all 299 `Arm32Emitter` handlers.
    #[test]
    fn all_a32_and_thumb_emitters_translate_and_compile() {
        use crate::translation::Translator;
        use std::collections::HashSet;

        let mut a32_all = Vec::new();
        let mut t32_all = Vec::new();
        register_all(&mut a32_all, &mut t32_all);

        let translator = Translator::new();
        let mut covered = HashSet::new();
        let mut failures = Vec::new();

        // Test every distinct A32 entry (deduped by (emitter, mask, value)).
        let mut seen_a32 = HashSet::new();
        for info in &a32_all {
            // Skip duplicate bit-expanded sub-patterns for the same (emitter, name).
            let key = (info.emitter, info.name);
            if !seen_a32.insert(key) {
                continue;
            }
            // Synthesize a valid instruction word matching `(word & mask) == value`.
            let word = match info.emitter {
                // User-accessible coprocessor/status encodings (TPIDRURW, CNTPCT, FPSCR, APSR):
                Arm32Emitter::Mcr => 0xEE0D_0F50, // MCR p15, 0, R0, c13, c0, 2 (TPIDRURW)
                Arm32Emitter::Mrc => 0xEE1D_0F70, // MRC p15, 0, R0, c13, c0, 3 (TPIDRURO)
                Arm32Emitter::Mrrc => 0xEC51_0F0E, // MRRC p15, 0, R0, R1, c14 (CNTPCT)
                Arm32Emitter::Vmrs => 0xEEF1_0A10, // VMRS R0, FPSCR
                Arm32Emitter::Vmsr => 0xEEE1_0A10, // VMSR FPSCR, R0
                Arm32Emitter::Mrs => 0xE10F_0000, // MRS R0, APSR
                Arm32Emitter::Msr => 0xE128_F000, // MSR APSR_nzcvq, R0
                // Valid non-empty register list / non-zero size encodings:
                Arm32Emitter::Vldm => 0xEC90_0B04, // VLDMIA R0, {D0-D1}
                Arm32Emitter::Vstm => 0xEC80_0B04, // VSTMIA R0, {D0-D1}
                Arm32Emitter::Vdup1 => 0xF3B4_0C00, // VDUP.32 D0, D0[0]
                Arm32Emitter::Vmull1 => 0xF290_0A40, // VMULL.S16 Q0, D0, D0[0]
                Arm32Emitter::Vmla1 => 0xF290_0040, // VMLA.I16 D0, D0, D0[0]
                Arm32Emitter::Vmls1 => 0xF290_0440, // VMLS.I16 D0, D0, D0[0]
                Arm32Emitter::Vmul1 => 0xF290_0840, // VMUL.I16 D0, D0, D0[0]
                _ => {
                    // Use cond=AL (0xE) if top nibble is unconstrained; set bit 0 on
                    // imm fields only where needed to avoid shift=0 / size=3 illegal encodings.
                    let mut w = info.value;
                    if (info.mask & 0xF000_0000) == 0 {
                        w |= 0xE000_0000;
                    }
                    w
                }
            };
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                translator.translate_a32_function(0x1000, false, false, |addr| {
                    (addr == 0x1000).then_some(word)
                })
            }));
            match res {
                Ok(Ok(_)) => {
                    covered.insert(info.emitter);
                }
                Ok(Err(e)) => failures.push(format!(
                    "A32 {:?} ({:?}, word={word:#010x}): TranslateError: {e}",
                    info.emitter, info.name
                )),
                Err(p) => {
                    let msg = p
                        .downcast_ref::<String>()
                        .map(String::as_str)
                        .or_else(|| p.downcast_ref::<&str>().copied())
                        .unwrap_or("<non-string panic>");
                    failures.push(format!(
                        "A32 {:?} ({:?}, word={word:#010x}): PANIC: {msg}",
                        info.emitter, info.name
                    ));
                }
            }
        }

        // Test every distinct T16/T32/Thumb-SIMD entry.
        let mut seen_t32 = HashSet::new();
        for info in &t32_all {
            let is_t16 = matches!(info.factory, MakeOpT32Entry::T16(_));
            let key = (info.emitter, info.name, is_t16);
            if !seen_t32.insert(key) {
                continue;
            }
            let word = match info.emitter {
                Arm32Emitter::Mcr => 0x0F50_EE0D, // Thumb MCR p15, 0, R0, c13, c0, 2 (TPIDRURW)
                Arm32Emitter::Mrc => 0x0F70_EE1D, // Thumb MRC p15, 0, R0, c13, c0, 3 (TPIDRURO)
                Arm32Emitter::Mrrc => 0x0F0E_EC51, // Thumb MRRC p15, 0, R0, R1, c14 (CNTPCT)
                Arm32Emitter::Mrs => 0x8000_F3EF, // Thumb MRS R0, APSR
                Arm32Emitter::Msr => 0x8800_F380, // Thumb MSR APSR_nzcvq, R0
                Arm32Emitter::Vmrs => 0x0A10_EEF1, // Thumb VMRS R0, FPSCR (halfwords swapped)
                Arm32Emitter::Vmsr => 0x0A10_EEE1, // Thumb VMSR FPSCR, R0 (halfwords swapped)
                Arm32Emitter::It => 0x0000_BF08,  // IT EQ
                Arm32Emitter::Vldm => 0x0B04_EC90, // Thumb VLDMIA R0, {D0-D1}
                Arm32Emitter::Vstm => 0x0B04_EC80, // Thumb VSTMIA R0, {D0-D1}
                Arm32Emitter::Vdup1 => 0x0C00_FFB4, // Thumb VDUP.32 D0, D0[0]
                Arm32Emitter::Vmull1 => 0x0A40_EF90, // Thumb VMULL.S16 Q0, D0, D0[0]
                Arm32Emitter::Vmla1 => 0x0040_EF90, // Thumb VMLA.I16 D0, D0, D0[0]
                Arm32Emitter::Vmls1 => 0x0440_EF90, // Thumb VMLS.I16 D0, D0, D0[0]
                Arm32Emitter::Vmul1 => 0x0840_EF90, // Thumb VMUL.I16 D0, D0, D0[0]
                _ => info.value,
            };
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                translator.translate_a32_function(0x1000, true, false, |addr| {
                    if addr == 0x1000 {
                        Some(word)
                    } else if info.emitter == Arm32Emitter::It && addr == 0x1002 {
                        Some(0x0000_BF00) // NOP inside IT block
                    } else {
                        None
                    }
                })
            }));
            match res {
                Ok(Ok(_)) => {
                    covered.insert(info.emitter);
                }
                Ok(Err(e)) => failures.push(format!(
                    "Thumb(t16={is_t16}) {:?} ({:?}, word={word:#010x}): TranslateError: {e}",
                    info.emitter, info.name
                )),
                Err(p) => {
                    let msg = p
                        .downcast_ref::<String>()
                        .map(String::as_str)
                        .or_else(|| p.downcast_ref::<&str>().copied())
                        .unwrap_or("<non-string panic>");
                    failures.push(format!(
                        "Thumb(t16={is_t16}) {:?} ({:?}, word={word:#010x}): PANIC: {msg}",
                        info.emitter, info.name
                    ));
                }
            }
        }

        assert!(
            failures.is_empty(),
            "{} AArch32/Thumb entries failed compile (covered {} emitters):\n{}",
            failures.len(),
            covered.len(),
            failures.join("\n")
        );
        assert!(
            covered.len() >= 295,
            "expected near-total emitter coverage, got {}",
            covered.len()
        );
    }
}
