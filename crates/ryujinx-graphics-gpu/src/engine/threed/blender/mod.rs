// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Blend microcode assembler and types.
//!
//! Types for GPU blend microcode: instruction set, operands, assembler.

/// Blend microcode instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Instruction {
    /// Multiply-multiply-add: A*B + C*D.
    Mmadd = 0,
    /// Multiply-multiply-subtract: A*B - C*D.
    Mmsub = 1,
    /// Minimum of A and B.
    Min = 2,
    /// Maximum of A and B.
    Max = 3,
    /// Reciprocal of A.
    Rcp = 4,
    /// Add: B + D.
    Add = 5,
    /// Subtract: B - D.
    Sub = 6,
}

/// Blend microcode condition code.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
#[allow(missing_docs)]
pub enum Cc {
    F = 0,
    T = 1,
    Eq = 2,
    Ne = 3,
    Lt = 4,
    Le = 5,
    Gt = 6,
    Ge = 7,
}

/// Blend microcode operand B or D value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
#[allow(missing_docs)]
pub enum OpBd {
    ConstantZero = 0x0,
    ConstantOne = 0x1,
    SrcRgb = 0x2,
    SrcAaa = 0x3,
    OneMinusSrcAaa = 0x4,
    DstRgb = 0x5,
    DstAaa = 0x6,
    OneMinusDstAaa = 0x7,
    Temp0 = 0x9,
    Temp1 = 0xa,
    Temp2 = 0xb,
    Pbr = 0xc,
    ConstantRgb = 0xd,
}

/// Blend microcode operand A or C value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
#[allow(missing_docs)]
pub enum OpAc {
    SrcRgb = 0,
    DstRgb = 1,
    SrcAaa = 2,
    DstAaa = 3,
    Temp0 = 4,
    Temp1 = 5,
    Temp2 = 6,
    Pbr = 7,
}

/// Blend microcode destination operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
#[allow(missing_docs)]
pub enum OpDst {
    Temp0 = 0,
    Temp1 = 1,
    Temp2 = 2,
    Pbr = 3,
}

/// Blend microcode input swizzle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
#[allow(missing_docs)]
pub enum BlendSwizzle {
    Rgb = 0,
    Gbr = 1,
    Rrr = 2,
    Ggg = 3,
    Bbb = 4,
    RToA = 5,
}

/// Blend microcode output write mask.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
#[allow(missing_docs)]
pub enum BlendWriteMask {
    Rgb = 0,
    R = 1,
    G = 2,
    B = 3,
}

/// Floating-point RGB color values.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RgbFloat {
    /// Red component.
    pub r: f32,
    /// Green component.
    pub g: f32,
    /// Blue component.
    pub b: f32,
}

impl RgbFloat {
    /// Creates a new RGB float color.
    #[must_use]
    pub const fn new(r: f32, g: f32, b: f32) -> Self {
        Self { r, g, b }
    }
}

impl Default for RgbFloat {
    fn default() -> Self {
        Self {
            r: 0.0,
            g: 0.0,
            b: 0.0,
        }
    }
}

/// Blend microcode destination operand with swizzle, write mask, and CC update flag.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Dest {
    /// Destination register.
    pub dst: OpDst,
    /// Input swizzle.
    pub swizzle: BlendSwizzle,
    /// Output write mask.
    pub write_mask: BlendWriteMask,
    /// Whether to update condition codes.
    pub write_cc: bool,
}

impl Dest {
    /// Temp0 with RGB swizzle and RGB mask.
    pub const TEMP0: Self = Self::new(OpDst::Temp0, BlendSwizzle::Rgb, BlendWriteMask::Rgb, false);
    /// Temp1 with RGB swizzle and RGB mask.
    pub const TEMP1: Self = Self::new(OpDst::Temp1, BlendSwizzle::Rgb, BlendWriteMask::Rgb, false);
    /// Temp2 with RGB swizzle and RGB mask.
    pub const TEMP2: Self = Self::new(OpDst::Temp2, BlendSwizzle::Rgb, BlendWriteMask::Rgb, false);
    /// PBR with RGB swizzle and RGB mask.
    pub const PBR: Self = Self::new(OpDst::Pbr, BlendSwizzle::Rgb, BlendWriteMask::Rgb, false);

    /// Creates a new destination operand.
    #[must_use]
    pub const fn new(
        dst: OpDst,
        swizzle: BlendSwizzle,
        write_mask: BlendWriteMask,
        write_cc: bool,
    ) -> Self {
        Self {
            dst,
            swizzle,
            write_mask,
            write_cc,
        }
    }

    /// Returns a copy with GBR swizzle.
    #[must_use]
    pub const fn gbr(self) -> Self {
        Self::new(self.dst, BlendSwizzle::Gbr, self.write_mask, self.write_cc)
    }
    /// Returns a copy with RRR swizzle.
    #[must_use]
    pub const fn rrr(self) -> Self {
        Self::new(self.dst, BlendSwizzle::Rrr, self.write_mask, self.write_cc)
    }
    /// Returns a copy with GGG swizzle.
    #[must_use]
    pub const fn ggg(self) -> Self {
        Self::new(self.dst, BlendSwizzle::Ggg, self.write_mask, self.write_cc)
    }
    /// Returns a copy with BBB swizzle.
    #[must_use]
    pub const fn bbb(self) -> Self {
        Self::new(self.dst, BlendSwizzle::Bbb, self.write_mask, self.write_cc)
    }
    /// Returns a copy with `RToA` swizzle.
    #[must_use]
    pub const fn r_to_a(self) -> Self {
        Self::new(self.dst, BlendSwizzle::RToA, self.write_mask, self.write_cc)
    }

    /// Returns a copy writing only the R channel.
    #[must_use]
    pub const fn r(self) -> Self {
        Self::new(self.dst, self.swizzle, BlendWriteMask::R, self.write_cc)
    }
    /// Returns a copy writing only the G channel.
    #[must_use]
    pub const fn g(self) -> Self {
        Self::new(self.dst, self.swizzle, BlendWriteMask::G, self.write_cc)
    }
    /// Returns a copy writing only the B channel.
    #[must_use]
    pub const fn b(self) -> Self {
        Self::new(self.dst, self.swizzle, BlendWriteMask::B, self.write_cc)
    }

    /// Returns a copy with condition code update enabled.
    #[must_use]
    pub const fn cc(self) -> Self {
        Self::new(self.dst, self.swizzle, self.write_mask, true)
    }
}

/// Packed blend microcode operation word.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct UcodeOp {
    /// Raw 32-bit operation word.
    pub word: u32,
}

impl UcodeOp {
    /// Packs a blend microcode operation into a 32-bit word.
    #[must_use]
    pub const fn new(
        cc: Cc,
        inst: Instruction,
        const_index: u32,
        dest: Dest,
        src_a: OpAc,
        src_b: OpBd,
        src_c: OpAc,
        src_d: OpBd,
    ) -> Self {
        let word = (cc as u32)
            | ((inst as u32) << 3)
            | (const_index << 6)
            | ((src_a as u32) << 9)
            | ((src_b as u32) << 12)
            | ((src_c as u32) << 16)
            | ((src_d as u32) << 19)
            | ((dest.swizzle as u32) << 23)
            | ((dest.write_mask as u32) << 26)
            | ((dest.dst as u32) << 28)
            | if dest.write_cc { 1 << 31 } else { 0 };
        Self { word }
    }
}

/// Blend microcode assembler.
#[derive(Debug, Clone, Default)]
pub struct UcodeAssembler {
    code: Vec<u32>,
    constants: Vec<RgbFloat>,
    constant_index: u32,
}

impl UcodeAssembler {
    /// Multiply: dest = A * B.
    pub fn mul(&mut self, cc: Cc, dest: Dest, src_a: OpAc, src_b: OpBd) {
        self.assemble(
            cc,
            Instruction::Mmadd,
            dest,
            src_a,
            src_b,
            OpAc::SrcRgb,
            OpBd::ConstantZero,
        );
    }

    /// Multiply-add: dest = A * B + C.
    pub fn madd(&mut self, cc: Cc, dest: Dest, src_a: OpAc, src_b: OpBd, src_c: OpAc) {
        self.assemble(
            cc,
            Instruction::Mmadd,
            dest,
            src_a,
            src_b,
            src_c,
            OpBd::ConstantOne,
        );
    }

    /// Multiply-multiply-add: dest = A * B + C * D.
    pub fn mmadd(
        &mut self,
        cc: Cc,
        dest: Dest,
        src_a: OpAc,
        src_b: OpBd,
        src_c: OpAc,
        src_d: OpBd,
    ) {
        self.assemble(cc, Instruction::Mmadd, dest, src_a, src_b, src_c, src_d);
    }

    /// Multiply-multiply-subtract: dest = A * B - C * D.
    pub fn mmsub(
        &mut self,
        cc: Cc,
        dest: Dest,
        src_a: OpAc,
        src_b: OpBd,
        src_c: OpAc,
        src_d: OpBd,
    ) {
        self.assemble(cc, Instruction::Mmsub, dest, src_a, src_b, src_c, src_d);
    }

    /// Minimum: dest = min(A, B).
    pub fn min(&mut self, cc: Cc, dest: Dest, src_a: OpAc, src_b: OpBd) {
        self.assemble(
            cc,
            Instruction::Min,
            dest,
            src_a,
            src_b,
            OpAc::SrcRgb,
            OpBd::ConstantZero,
        );
    }

    /// Maximum: dest = max(A, B).
    pub fn max(&mut self, cc: Cc, dest: Dest, src_a: OpAc, src_b: OpBd) {
        self.assemble(
            cc,
            Instruction::Max,
            dest,
            src_a,
            src_b,
            OpAc::SrcRgb,
            OpBd::ConstantZero,
        );
    }

    /// Reciprocal: dest = 1/A.
    pub fn rcp(&mut self, cc: Cc, dest: Dest, src_a: OpAc) {
        self.assemble(
            cc,
            Instruction::Rcp,
            dest,
            src_a,
            OpBd::ConstantZero,
            OpAc::SrcRgb,
            OpBd::ConstantZero,
        );
    }

    /// Move: dest = B.
    pub fn mov(&mut self, cc: Cc, dest: Dest, src_b: OpBd) {
        self.assemble(
            cc,
            Instruction::Add,
            dest,
            OpAc::SrcRgb,
            src_b,
            OpAc::SrcRgb,
            OpBd::ConstantZero,
        );
    }

    /// Add: dest = B + D.
    pub fn add(&mut self, cc: Cc, dest: Dest, src_b: OpBd, src_d: OpBd) {
        self.assemble(
            cc,
            Instruction::Add,
            dest,
            OpAc::SrcRgb,
            src_b,
            OpAc::SrcRgb,
            src_d,
        );
    }

    /// Subtract: dest = B - D.
    pub fn sub(&mut self, cc: Cc, dest: Dest, src_b: OpBd, src_d: OpBd) {
        self.assemble(
            cc,
            Instruction::Sub,
            dest,
            OpAc::SrcRgb,
            src_b,
            OpAc::SrcRgb,
            src_d,
        );
    }

    /// Sets a constant value at the given index.
    pub fn set_constant(&mut self, index: usize, r: f32, g: f32, b: f32) {
        if self.constants.len() <= index {
            self.constants.resize(index + 1, RgbFloat::default());
        }
        self.constants[index] = RgbFloat::new(r, g, b);
        self.constant_index = index as u32;
    }

    /// Returns the assembled code words.
    #[must_use]
    pub fn get_code(&self) -> &[u32] {
        &self.code
    }

    /// Returns the constant table.
    #[must_use]
    pub fn get_constants(&self) -> &[RgbFloat] {
        &self.constants
    }

    fn assemble(
        &mut self,
        cc: Cc,
        inst: Instruction,
        dest: Dest,
        src_a: OpAc,
        src_b: OpBd,
        src_c: OpAc,
        src_d: OpBd,
    ) {
        self.code.push(
            UcodeOp::new(
                cc,
                inst,
                self.constant_index,
                dest,
                src_a,
                src_b,
                src_c,
                src_d,
            )
            .word,
        );
    }
}

/// Blend microcode enable mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum BlendUcodeEnable {
    /// Blend microcode disabled.
    Disabled = 0,
    /// Enable RGB blend microcode.
    EnableRgb = 1,
    /// Enable alpha blend microcode.
    EnableAlpha = 2,
    /// Enable RGBA blend microcode.
    EnableRgba = 3,
}

/// Fixed function alpha state for advanced blend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FixedFunctionAlpha {
    /// Blend microcode enable mode.
    pub enable: BlendUcodeEnable,
    /// Alpha blend operation (None when microcode handles alpha).
    pub alpha_op: Option<ryujinx_graphics_gal::BlendOp>,
    /// Alpha source blend factor (None when microcode handles alpha).
    pub alpha_src_factor: Option<ryujinx_graphics_gal::BlendFactor>,
    /// Alpha destination blend factor (None when microcode handles alpha).
    pub alpha_dst_factor: Option<ryujinx_graphics_gal::BlendFactor>,
}

impl FixedFunctionAlpha {
    /// Fixed function alpha disabled (RGBA handled by microcode).
    pub const DISABLED: Self = Self {
        enable: BlendUcodeEnable::EnableRgba,
        alpha_op: None,
        alpha_src_factor: None,
        alpha_dst_factor: None,
    };

    /// Creates a fixed function alpha state (RGB ucode, alpha fixed function).
    #[must_use]
    pub const fn new(
        op: ryujinx_graphics_gal::BlendOp,
        src: ryujinx_graphics_gal::BlendFactor,
        dst: ryujinx_graphics_gal::BlendFactor,
    ) -> Self {
        Self {
            enable: BlendUcodeEnable::EnableRgb,
            alpha_op: Some(op),
            alpha_src_factor: Some(src),
            alpha_dst_factor: Some(dst),
        }
    }
}

/// Advanced blend function entry in the pre-generated table.
#[derive(Debug, Clone, PartialEq)]
pub struct AdvancedBlendEntry {
    /// Advanced blend operation.
    pub op: ryujinx_graphics_gal::AdvancedBlendOp,
    /// Advanced blend overlap mode.
    pub overlap: ryujinx_graphics_gal::AdvancedBlendOverlap,
    /// Whether the source input is pre-multiplied.
    pub src_pre_multiplied: bool,
    /// Constants used by the microcode.
    pub constants: Vec<RgbFloat>,
    /// Fixed function alpha state.
    pub alpha: FixedFunctionAlpha,
}

pub mod advanced_blend_manager;
pub mod advanced_blend_pre_gen_table;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ucode_op_packing() {
        let op = UcodeOp::new(
            Cc::T,
            Instruction::Mmadd,
            0,
            Dest::TEMP0,
            OpAc::SrcRgb,
            OpBd::ConstantOne,
            OpAc::DstRgb,
            OpBd::ConstantZero,
        );
        // CC=1(3bits) | inst=0(3bits) | const=0(3bits) | srcA=0(3bits) | srcB=1(4bits) | srcC=1(3bits) | srcD=0(4bits) | swz=0(3bits) | wm=0(2bits) | dst=0(2bits) | wcc=0
        assert_eq!(op.word & 0x7, 1); // CC = T
        assert_eq!((op.word >> 12) & 0xF, 1); // srcB = ConstantOne
    }

    #[test]
    fn assembler_mul() {
        let mut asm = UcodeAssembler::default();
        asm.mul(Cc::T, Dest::PBR, OpAc::SrcRgb, OpBd::DstRgb);
        assert_eq!(asm.get_code().len(), 1);
    }

    #[test]
    fn dest_builder() {
        let d = Dest::TEMP0.gbr().r().cc();
        assert_eq!(d.dst, OpDst::Temp0);
        assert_eq!(d.swizzle, BlendSwizzle::Gbr);
        assert_eq!(d.write_mask, BlendWriteMask::R);
        assert!(d.write_cc);
    }
}
