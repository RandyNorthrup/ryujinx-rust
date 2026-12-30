// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GPU Macro ALU operation types.

mod fifo_word;
mod i_macro_ee;
/// Register based VM for `MMEv1` macros.
pub mod macro_compiled;
/// High-level emulation (HLE) of NVN MME macros.
pub mod macro_hle;
mod macro_hle_probe;
pub mod macro_hle_table;
mod macro_interpreter;
/// Native code for macros that run often.
pub mod macro_jit;
pub mod macro_jit_context;
/// GPU macro program wrapper.
pub mod macro_program;
/// Turing/Ampere MMEv2 (96-bit VLIW) interpreter.
pub mod mme2_interpreter;
mod mme_shadow_scratch;

pub use fifo_word::FifoWord;
pub use i_macro_ee::IMacroEE;
pub use macro_compiled::MacroCompiled;
pub use macro_hle_table::try_get_macro_hle_function;
pub use macro_interpreter::MacroInterpreter;
pub use macro_jit::{MacroJit, MmeJitError, RegisterWindow};
pub use macro_jit_context::MacroJitContext;
pub use macro_program::{Macro, MacroStartResult};
pub use mme_shadow_scratch::MmeShadowScratch;
pub use mme2_interpreter::{Mme2SharedState, Mme2Target, execute_mme2, execute_mme2_slice};

/// GPU Macro Arithmetic and Logic unit operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum AluOperation {
    /// Use register ALU sub-operation.
    AluReg = 0,
    /// Add immediate value.
    AddImmediate = 1,
    /// Bitfield replace.
    BitfieldReplace = 2,
    /// Bitfield extract with logical shift left by immediate.
    BitfieldExtractLslImm = 3,
    /// Bitfield extract with logical shift left by register.
    BitfieldExtractLslReg = 4,
    /// Read immediate from method.
    ReadImmediate = 5,
}

/// GPU Macro ALU binary register-to-register operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum AluRegOperation {
    /// Add.
    Add = 0,
    /// Add with carry.
    AddWithCarry = 1,
    /// Subtract.
    Subtract = 2,
    /// Subtract with borrow.
    SubtractWithBorrow = 3,
    /// Bitwise exclusive OR.
    BitwiseExclusiveOr = 8,
    /// Bitwise OR.
    BitwiseOr = 9,
    /// Bitwise AND.
    BitwiseAnd = 10,
    /// Bitwise AND NOT.
    BitwiseAndNot = 11,
    /// Bitwise NOT AND.
    BitwiseNotAnd = 12,
}

/// GPU Macro assignment operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum AssignmentOperation {
    /// Ignore result and fetch next.
    IgnoreAndFetch = 0,
    /// Move result to destination.
    Move = 1,
    /// Move result and set method address.
    MoveAndSetMaddr = 2,
    /// Fetch and send to method.
    FetchAndSend = 3,
    /// Move and send to method.
    MoveAndSend = 4,
    /// Fetch and set method address.
    FetchAndSetMaddr = 5,
    /// Move, set method address, then fetch and send.
    MoveAndSetMaddrThenFetchAndSend = 6,
    /// Move, set method address, then send high bits.
    MoveAndSetMaddrThenSendHigh = 7,
}

/// Name of the high-level implementation of a Macro function.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MacroHleFunctionName {
    /// No HLE function.
    None,
    /// Ampere NVN2 `slot=0x01`: bind uniform buffer to stage slot + DRAM mirror.
    AmpereBindUniformBuffer,
    /// Ampere NVN2 `slot=0x04`: bind shader program with fast-path ID check + DRAM cache.
    AmpereBindShaderProgram,
    /// Ampere NVN2 `slot=0x06`: clear color/depth surface across `layer_count` consecutive layers.
    AmpereClearSurfaceLayered,
    /// Ampere NVN2 `slot=0x08`: TSC cache invalidation (`dram[0x548..=0x54a]` diff -> `0x12c8=0x19`).
    AmpereUpdateTscCache,
    /// Ampere NVN2 `slot=0x0e`: update uniform buffer selector from `dram[0x543]` & `dram[0x53c+arg0]`.
    AmpereUpdateUniformBufferState,
    /// Ampere NVN2 `slot=0x14`: update clip-distance / viewport-clip DRAM cache + registers.
    AmpereSetClipDistances,
    /// Ampere NVN2 `slot=0x15`: write render-enable condition (`0x1558 = arg0`).
    AmpereSetRenderEnableCondition,
    /// Ampere NVN2 `slot=0x17`: unpack 8 4-bit fields into `0x1380..0x1390` + `0x1598..0x15a4`.
    AmpereSetBlendSwizzle,
    /// Ampere NVN2 `slot=0x1a`: fixed clear/blit state register burst (`0xff4..0x1a00`).
    AmpereSetClearBlitState,
    /// Ampere NVN2 `slot=0x1b`: update uniform buffer selector (`size=0x900`, `dram[0x537]`, `off=arg0<<2`).
    AmpereUpdateUniformBufferStateCbu,
    /// Ampere NVN2 `slot=0x1d`: unbind shader program (`dram[0x500+4*idx]=0`, disable stage).
    AmpereUnbindShaderProgram,
    /// Ampere NVN2 `slot=0x25`: non-indexed single-instance draw (`topology, first_vertex, count`).
    AmpereDrawArrays,
    /// Direct mesh draw (`count, first`).
    AmpereDrawMeshTasks,
    /// Ampere NVN2 `slot=0x51`: mesh draw whose parameters (`count, first`) may be in an
    /// indirect buffer.
    AmpereDrawMeshTasksIndirect,
    /// Ampere mesh draws from an indirect buffer, with the draw count in another buffer.
    AmpereMultiDrawMeshTasksIndirectCount,
    /// Ampere NVN2 `slot=0x26`: non-indexed draw whose parameters after the topology may
    /// be in an indirect buffer.
    AmpereDrawArraysIndirect,
    /// Ampere indexed draws from an indirect buffer, with the draw count in another
    /// buffer.
    AmpereMultiDrawElementsIndirectCount,
    /// Ampere NVN2 `slot=0x2e`: update RT control (`0x360/0x364`) clamped against `dram[0x53a]`.
    AmpereSetRtControl,
    /// Ampere NVN2 `slot=0x34`: write single word `dram[arg0] = arg1` (3D & Compute).
    AmpereWriteDram1,
    /// Ampere NVN2 `slot=0x35`: write two words `dram[arg0..=arg0+1] = [arg1, arg2]` (3D & Compute).
    AmpereWriteDram2,
    /// Ampere NVN2 `slot=0x3b`: compute dispatch from an inline QMD splicing `dram[0x20..=0x26]`.
    AmpereDispatchInlineQmd,
    /// Ampere NVN2 `slot=0x3d`: bulk compute Inline-to-Memory UBO upload splicing `dram[0x20..=0x22]`.
    AmpereComputeUploadInlineUbo,
    /// Ampere NVN2 `slot=0x44`: patch QMD at `dram[0x27]+delta`, schedule `r3`,
    /// record `dram[0x390]=r3`, and decrement dependence on `r4`.
    AmpereComputePatchAndScheduleQmd,
    /// Ampere NVN2 `slot=0x49`: update `dram[0x54b]` and conditionally flush `0x11f4=0`.
    AmpereSetRasterStateFlag,
    /// Ampere NVN2 `slot=0x4b`: upload vertex attribute formats (`0x1160+`) and zero unused tail.
    AmpereSetVertexAttribs,
    /// Ampere NVN2 `slot=0x4d`: upload vertex buffer streams (`0x1c00`/`0x1c0c`/`0x1880`) and zero tail.
    AmpereSetVertexBuffers,
    /// Ampere NVN2 `slot=0x53`: bulk write `count` words into `dram[start..]` (3D & Compute).
    AmpereWriteDramBulk,
    /// Ampere NVN2 `slot=0x67`: update `dram[0x54f]` high 16 bits and emit `0x1534`.
    AmpereSetRenderEnableFlag,
    /// Ampere NVN2 `slot=0x68`: update scissor/clip slot enable & bounds (`0x2a00+idx*16`),
    /// track bit `idx` in `dram[0x54f]` low 16 bits, and emit `0x1534`.
    AmpereSetScissorEnableAndBounds,
    /// Ampere NVN2 `slot=0x6b`: masked bitfield update of `dram[0x545]` and emit `0x11f0`.
    AmpereUpdateMaskedStateFlag,
    /// Bind shader program.
    BindShaderProgram,
    /// Select a uniform buffer and bind it to a stage.
    BindUniformBuffer,
    /// Clear color target.
    ClearColor,
    /// Clear depth-stencil target.
    ClearDepthStencil,
    /// Ampere conditional render counter comparison (`slot=0x16`).
    ConditionalRenderCompare,
    /// Draw arrays (`topology, first_vertex, vertex_count`).
    DrawArrays,
    /// Draw arrays indirect.
    DrawArraysIndirect,
    /// Multi draw arrays indirect count.
    MultiDrawArraysIndirectCount,
    /// Draw arrays instanced.
    DrawArraysInstanced,
    /// Draw elements.
    DrawElements,
    /// Draw elements instanced.
    DrawElementsInstanced,
    /// Draw elements indirect.
    DrawElementsIndirect,
    /// Multi draw elements indirect count.
    MultiDrawElementsIndirectCount,
    /// Ampere NVN2 no-op marker macro (`slot=0x46`).
    NoOp,
    /// Ampere NVN2 `SetComputeIndirectGrid` (`slot=0x3a`): stores 3 grid
    /// dimensions `(x, y, z)` from a 12-byte indirect buffer into MME2 DRAM
    /// `0x20..=0x22` with `SkipFlush(1)` to unlock GPU-driven `vkCmdDispatchIndirect`.
    SetComputeIndirectGrid,
    /// Update blend state.
    UpdateBlendState,
    /// Update color masks.
    UpdateColorMasks,
    /// Update uniform buffer state.
    UpdateUniformBufferState,
    /// Update uniform buffer state (CBU variant).
    UpdateUniformBufferStateCbu,
    /// Update uniform buffer state (CBU v2 variant).
    UpdateUniformBufferStateCbuV2,
}

impl MacroHleFunctionName {
    /// How many of the following command buffer entries hold parameters that the
    /// implementation reads from GPU memory itself, if they were written by the GPU.
    #[must_use]
    pub const fn skip_flush(self) -> MacroStartResult {
        match self {
            Self::DrawElementsIndirect
            | Self::DrawArraysIndirect
            | Self::AmpereDrawArraysIndirect
            | Self::AmpereDrawMeshTasksIndirect
            | Self::SetComputeIndirectGrid => MacroStartResult::SkipFlush(1),
            // The draw count is in a buffer of its own.
            Self::MultiDrawElementsIndirectCount
            | Self::MultiDrawArraysIndirectCount
            | Self::AmpereMultiDrawElementsIndirectCount
            | Self::AmpereMultiDrawMeshTasksIndirectCount => MacroStartResult::SkipFlush(2),
            _ => MacroStartResult::None,
        }
    }

    /// Whether the very first argument already is among the parameters that
    /// [`Self::skip_flush`] is about.
    #[must_use]
    pub const fn is_first_argument_indirect(self) -> bool {
        matches!(
            self,
            Self::SetComputeIndirectGrid | Self::AmpereDrawMeshTasksIndirect
        )
    }
}
