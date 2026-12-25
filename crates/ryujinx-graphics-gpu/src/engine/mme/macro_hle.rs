// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! High-level emulation (HLE) of well-known NVN MME macros.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Engine.MME.MacroHLE`.
//!
//! When a guest macro matches a known hash in `macro_hle_table`,
//! executing its HLE implementation directly avoids interpreting the macro
//! word-by-word and unlocks GPU-driven indirect draw paths (`DrawElementsIndirect`,
//! `MultiDrawElementsIndirectCount`).

use std::collections::VecDeque;

use ryujinx_graphics_gal::{PrimitiveTopology, Renderer};
use ryujinx_memory::range::MultiRange;

use super::{FifoWord, MacroHleFunctionName, Mme2SharedState};
use crate::engine::threed::IndirectDrawType;
use crate::engine::threed::ThreeDClass;
use crate::engine::threed::state_updater::StateUpdaterDeps;
use crate::memory::PTE_UNMAPPED;

/// Sink abstraction allowing Ampere HLE core helpers to target either a live
/// [`ThreeDClass`] or a test recorder without duplicate closure borrows.
trait AmpereHleSink {
    fn set_ub(&mut self, size: i32, addr_high: u32, addr_low: u32);
    fn write_reg(&mut self, offset: i32, value: i32);
}

struct ThreedSink<'a, 'b, R: Renderer + 'static>
where
    R::Program: 'static,
{
    threed: &'a mut ThreeDClass<R>,
    deps: &'a mut StateUpdaterDeps<'b, R>,
}

impl<R: Renderer + 'static> AmpereHleSink for ThreedSink<'_, '_, R>
where
    R::Program: 'static,
{
    #[inline]
    fn set_ub(&mut self, size: i32, addr_high: u32, addr_low: u32) {
        self.threed
            .update_uniform_buffer_state(size, addr_high, addr_low);
    }
    #[inline]
    fn write_reg(&mut self, offset: i32, value: i32) {
        self.threed.write(offset, value, None, self.deps);
    }
}

const COLOR_LAYER_COUNT_OFFSET: i32 = 0x818;
const COLOR_STRUCT_SIZE: i32 = 0x40;
const ZETA_LAYER_COUNT_OFFSET: i32 = 0x1230;
const UNIFORM_BUFFER_BIND_VERTEX_OFFSET: i32 = 0x2410;
const FIRST_VERTEX_OFFSET: i32 = 0x1434;
const RENDER_ENABLE_ADDRESS_HIGH_OFFSET: i32 = 0x1550;
const RENDER_ENABLE_ADDRESS_LOW_OFFSET: i32 = 0x1554;
const RENDER_ENABLE_CONDITION_OFFSET: i32 = 0x1558;

const INDIRECT_INDEXED_DATA_ENTRY_SIZE: u64 = 0x14;

const LOGIC_OP_OFFSET: i32 = 0x19C4;
const SHADER_ID_SCRATCH_OFFSET: i32 = 0x3470;
const SHADER_ADDRESS_SCRATCH_OFFSET: i32 = 0x3488;
const UPDATE_CONSTANT_BUFFER_ADDRESSES_BASE: i32 = 0x34A8;
const UPDATE_CONSTANT_BUFFER_SIZES_BASE: i32 = 0x34BC;
const UPDATE_CONSTANT_BUFFER_ADDRESS_CBU: i32 = 0x3460;

/// Executes pure-DRAM Ampere `MMEv2` HLE macros that do not touch 3D or
/// Compute engine registers (shared across subchannels 0 and 1).
///
/// Returns `true` if `function_name` was handled here.
#[inline]
pub fn try_execute_dram_only(
    function_name: MacroHleFunctionName,
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    shared: &mut Mme2SharedState,
) -> bool {
    match function_name {
        MacroHleFunctionName::NoOp => true,
        MacroHleFunctionName::AmpereWriteDram1 => {
            let val = fetch_param(fifo).word as u32;
            shared.dram_write(arg0 as u32, val);
            true
        }
        MacroHleFunctionName::AmpereWriteDram2 => {
            let base = arg0 as u32;
            let v0 = fetch_param(fifo).word as u32;
            let v1 = fetch_param(fifo).word as u32;
            shared.dram_write(base, v0);
            shared.dram_write(base.wrapping_add(1), v1);
            true
        }
        MacroHleFunctionName::AmpereWriteDramBulk => {
            let header = arg0 as u32;
            let mut addr = header & 0xFFFF;
            let count = (header >> 16) & 0xFFFF;
            for _ in 0..count {
                let val = fetch_param(fifo).word as u32;
                shared.dram_write(addr, val);
                addr = addr.wrapping_add(1);
            }
            true
        }
        _ => false,
    }
}

/// Executes a matched HLE macro function directly against the 3D engine and
/// channel dependencies (without Ampere MME2 Data RAM access).
pub fn execute<R: Renderer + 'static>(
    function_name: MacroHleFunctionName,
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    threed: &mut ThreeDClass<R>,
    deps: &mut StateUpdaterDeps<'_, R>,
) where
    R::Program: 'static,
{
    let mut dummy_shared = Mme2SharedState::new();
    execute_with_mme2(function_name, arg0, fifo, threed, deps, &mut dummy_shared);
}

/// Executes a matched HLE macro function directly against the 3D engine,
/// channel dependencies, and channel-shared Ampere `MMEv2` Data RAM.
pub fn execute_with_mme2<R: Renderer + 'static>(
    function_name: MacroHleFunctionName,
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    threed: &mut ThreeDClass<R>,
    deps: &mut StateUpdaterDeps<'_, R>,
    shared: &mut Mme2SharedState,
) where
    R::Program: 'static,
{
    if try_execute_dram_only(function_name, arg0, fifo, shared) {
        return;
    }
    match function_name {
        MacroHleFunctionName::AmpereBindUniformBuffer => {
            ampere_bind_uniform_buffer(arg0, fifo, threed, deps, shared);
        }
        MacroHleFunctionName::AmpereBindShaderProgram => {
            ampere_bind_shader_program(arg0, fifo, threed, deps, shared);
        }
        MacroHleFunctionName::AmpereClearSurfaceLayered => {
            ampere_clear_surface_layered(arg0, fifo, threed, deps);
        }
        MacroHleFunctionName::AmpereUpdateTscCache => {
            ampere_update_tsc_cache(arg0, fifo, threed, deps, shared);
        }
        MacroHleFunctionName::AmpereUpdateUniformBufferState => {
            ampere_update_uniform_buffer_state(arg0, threed, shared);
        }
        MacroHleFunctionName::AmpereSetClipDistances => {
            ampere_set_clip_distances(arg0, fifo, threed, deps, shared);
        }
        MacroHleFunctionName::AmpereSetRenderEnableCondition => {
            threed.write(RENDER_ENABLE_CONDITION_OFFSET, arg0, None, deps);
        }
        MacroHleFunctionName::AmpereSetBlendSwizzle => {
            ampere_set_blend_swizzle(arg0, threed, deps);
        }
        MacroHleFunctionName::AmpereSetClearBlitState => {
            ampere_set_clear_blit_state(arg0, fifo, threed, deps);
        }
        MacroHleFunctionName::AmpereUpdateUniformBufferStateCbu => {
            ampere_update_uniform_buffer_state_cbu(arg0, threed, shared);
        }
        MacroHleFunctionName::AmpereUnbindShaderProgram => {
            ampere_unbind_shader_program(arg0, threed, deps, shared);
        }
        MacroHleFunctionName::AmpereDrawArrays => {
            ampere_draw_arrays(arg0, fifo, threed, deps);
        }
        MacroHleFunctionName::AmpereDrawMeshTasks => {
            ampere_draw_mesh_tasks_core(arg0, fifo, |off, val| {
                threed.write(off, val, None, deps);
            });
        }
        MacroHleFunctionName::AmpereSetRtControl => {
            ampere_set_rt_control(arg0, fifo, threed, deps, shared);
        }
        MacroHleFunctionName::AmpereSetRasterStateFlag => {
            ampere_set_raster_state_flag(arg0, threed, deps, shared);
        }
        MacroHleFunctionName::AmpereSetVertexAttribs => {
            ampere_set_vertex_attribs(arg0, fifo, threed, deps, shared);
        }
        MacroHleFunctionName::AmpereSetVertexBuffers => {
            ampere_set_vertex_buffers(arg0, fifo, threed, deps, shared);
        }
        MacroHleFunctionName::AmpereSetRenderEnableFlag => {
            ampere_set_render_enable_flag(arg0, threed, deps, shared);
        }
        MacroHleFunctionName::AmpereUpdateMaskedStateFlag => {
            ampere_update_masked_state_flag(arg0, threed, deps, shared);
        }
        MacroHleFunctionName::BindShaderProgram => {
            bind_shader_program(arg0, fifo, threed, deps);
        }
        MacroHleFunctionName::ClearColor => clear_color(arg0, threed, deps),
        MacroHleFunctionName::ClearDepthStencil => clear_depth_stencil(arg0, threed, deps),
        MacroHleFunctionName::ConditionalRenderCompare => {
            conditional_render_compare(arg0, fifo, threed, deps);
        }
        MacroHleFunctionName::DrawArraysInstanced => {
            draw_arrays_instanced(arg0, fifo, threed, deps);
        }
        MacroHleFunctionName::DrawElements => draw_elements(arg0, fifo, threed, deps),
        MacroHleFunctionName::DrawElementsInstanced => {
            draw_elements_instanced(arg0, fifo, threed, deps);
        }
        MacroHleFunctionName::DrawElementsIndirect => {
            draw_elements_indirect(arg0, fifo, threed, deps);
        }
        MacroHleFunctionName::MultiDrawElementsIndirectCount => {
            multi_draw_elements_indirect_count(arg0, fifo, threed, deps);
        }
        MacroHleFunctionName::UpdateBlendState => update_blend_state(arg0, threed, deps),
        MacroHleFunctionName::UpdateColorMasks => {
            update_color_masks(arg0, fifo, threed);
        }
        MacroHleFunctionName::UpdateUniformBufferState => {
            update_uniform_buffer_state(arg0, threed);
        }
        MacroHleFunctionName::UpdateUniformBufferStateCbu => {
            update_uniform_buffer_state_cbu(arg0, threed, 24320);
        }
        MacroHleFunctionName::UpdateUniformBufferStateCbuV2 => {
            update_uniform_buffer_state_cbu(arg0, threed, 28672);
        }
        MacroHleFunctionName::AmpereDispatchInlineQmd => {
            // Only does something useful on the compute engine, which does not get
            // here. On this one, the macro just writes the same registers.
            let registers = ampere_dispatch_inline_qmd_core(arg0, fifo, shared);
            for (offset, value) in (INLINE_QMD_REGISTERS_START..).step_by(4).zip(registers) {
                threed.write(offset, value, None, deps);
            }
        }
        MacroHleFunctionName::NoOp
        | MacroHleFunctionName::SetComputeIndirectGrid
        | MacroHleFunctionName::AmpereWriteDram1
        | MacroHleFunctionName::AmpereWriteDram2
        | MacroHleFunctionName::AmpereWriteDramBulk
        | MacroHleFunctionName::AmpereComputeUploadInlineUbo
        | MacroHleFunctionName::None => {}
    }
}

/// Core logic for Ampere NVN2 `slot=0x01` (`BindUniformBuffer`), shared with
/// parity unit tests via [`AmpereHleSink`].
#[inline]
fn ampere_bind_uniform_buffer_core(
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    shared: &mut Mme2SharedState,
    sink: &mut impl AmpereHleSink,
) {
    let mut r5 = arg0 as u32;
    let r4 = fetch_param(fifo).word as u32;
    let r3 = fetch_param(fifo).word as u32;
    let r2 = fetch_param(fifo).word as u32;

    if (r5 as i32) >= 8 {
        let r0_old = 0x520_u32.wrapping_add(r5);
        let r1 = 0x480_u32 | ((r5 & 3) << 5) | ((r4 & 0xF) << 1);
        r5 = shared.dram_read(r0_old);
        shared.dram_write(r1, r3);
        shared.dram_write(r1.wrapping_add(1), r2);
    }

    if (r5 as i32) >= 0xF {
        return;
    }

    sink.set_ub(((r2 >> 12) & 0xF_FFFF) as i32, r2 & 0xFF, r3);
    let r0 = r4.wrapping_add(3);
    let bind_off = (0x904_i32 | (((r5 & 7) as i32) << 3)) << 2;
    let bind_val = 1_u32 | ((r0 & 0x0FFF_FFFF) << 4);
    sink.write_reg(bind_off, bind_val as i32);
}

fn ampere_bind_uniform_buffer<R: Renderer + 'static>(
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    threed: &mut ThreeDClass<R>,
    deps: &mut StateUpdaterDeps<'_, R>,
    shared: &mut Mme2SharedState,
) where
    R::Program: 'static,
{
    let mut sink = ThreedSink { threed, deps };
    ampere_bind_uniform_buffer_core(arg0, fifo, shared, &mut sink);
}

/// Core logic for Ampere NVN2 `slot=0x0e` (`UpdateUniformBufferState`).
#[inline]
fn ampere_update_uniform_buffer_state<R: Renderer + 'static>(
    arg0: i32,
    threed: &mut ThreeDClass<R>,
    shared: &Mme2SharedState,
) {
    let size = shared.dram_read(0x543) as i32;
    let addr = shared.dram_read(0x53c_u32.wrapping_add(arg0 as u32));
    threed.update_uniform_buffer_state(size, addr >> 24, addr << 8);
}

/// Core logic for Ampere NVN2 `slot=0x1b` (`UpdateUniformBufferStateCbu`).
#[inline]
fn ampere_update_uniform_buffer_state_cbu<R: Renderer + 'static>(
    arg0: i32,
    threed: &mut ThreeDClass<R>,
    shared: &Mme2SharedState,
) {
    let addr = shared.dram_read(0x537);
    threed.update_uniform_buffer_state_full(
        0x900,
        addr >> 24,
        addr << 8,
        ((arg0 as u32) << 2) as i32,
    );
}

/// Core logic for Ampere NVN2 `slot=0x04` (`BindShaderProgram`).
#[inline]
fn ampere_bind_shader_program_core(
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    shared: &mut Mme2SharedState,
    sink: &mut impl AmpereHleSink,
) {
    let r0_arg = arg0 as u32;
    let r2_base = r0_arg.wrapping_mul(4);
    let r5_slot = r2_base.wrapping_add(0x500);
    let r8_id = fetch_param(fifo).word as u32;
    let cached_id = shared.dram_read(r5_slot);
    if r8_id == cached_id {
        return;
    }

    let enable_mask = shared.dram_read(0x52c);
    let stage_bit = 1_u32 << (r0_arg & 31);
    let r7_prog = fetch_param(fifo).word as u32;
    let r6_cb = fetch_param(fifo).word as u32;
    let r5_meta = fetch_param(fifo).word as u32;

    shared.dram_write(r5_slot, r8_id);
    shared.dram_write(r2_base.wrapping_add(0x501), r7_prog);
    shared.dram_write(r2_base.wrapping_add(0x502), r6_cb);
    shared.dram_write(r2_base.wrapping_add(0x503), r5_meta);

    if (enable_mask & stage_bit) == 0 {
        return;
    }

    let hw_stage = ((r5_meta >> 24) & 7) as i32;
    let cb_stage = ((r5_meta >> 28) & 7) as i32;
    let prog_base = (0x805_i32 | (hw_stage << 4)) << 2;
    sink.write_reg(prog_base, (r7_prog >> 24) as i32);
    sink.write_reg(prog_base + 4, (r7_prog << 8) as i32);
    sink.write_reg(prog_base + 8, ((r5_meta >> 9) & 0x7F) as i32);

    sink.set_ub(0x0001_0000, r6_cb >> 24, r6_cb << 8);

    let cb_bind_off = (0x904_i32 | (cb_stage << 3)) << 2;
    sink.write_reg(cb_bind_off, 0x11);

    let sph_off = (0x803_i32 | (hw_stage << 4)) << 2;
    sink.write_reg(sph_off, (r5_meta & 0x1FF) as i32);

    let ctrl_off = (0x800_i32 | (hw_stage << 4)) << 2;
    sink.write_reg(ctrl_off, 1 | (hw_stage << 4));
}

fn ampere_bind_shader_program<R: Renderer + 'static>(
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    threed: &mut ThreeDClass<R>,
    deps: &mut StateUpdaterDeps<'_, R>,
    shared: &mut Mme2SharedState,
) where
    R::Program: 'static,
{
    let mut sink = ThreedSink { threed, deps };
    ampere_bind_shader_program_core(arg0, fifo, shared, &mut sink);
}

/// Core logic for Ampere NVN2 `slot=0x1d` (`UnbindShaderProgram`).
#[inline]
fn ampere_unbind_shader_program_core(
    arg0: i32,
    shared: &mut Mme2SharedState,
    mut emit: impl FnMut(i32, i32),
) {
    let r3 = arg0 as u32;
    let r1 = r3 & 0xF;
    let enable_mask = shared.dram_read(0x52c);
    shared.dram_write(r1.wrapping_mul(4).wrapping_add(0x500), 0);
    if (enable_mask & (1_u32 << r1)) != 0 {
        let stage = ((r3 >> 4) & 7) as i32;
        emit((0x800_i32 | (stage << 4)) << 2, stage << 4);
    }
}

fn ampere_unbind_shader_program<R: Renderer + 'static>(
    arg0: i32,
    threed: &mut ThreeDClass<R>,
    deps: &mut StateUpdaterDeps<'_, R>,
    shared: &mut Mme2SharedState,
) where
    R::Program: 'static,
{
    ampere_unbind_shader_program_core(arg0, shared, |off, val| {
        threed.write(off, val, None, deps);
    });
}

/// Core logic for Ampere NVN2 `slot=0x6b` (`UpdateMaskedStateFlag`).
#[inline]
fn ampere_update_masked_state_flag_core(
    arg0: i32,
    shared: &mut Mme2SharedState,
    mut emit: impl FnMut(i32, i32),
) {
    let old = shared.dram_read(0x545);
    let r0_flag = shared.dram_read(0x52d);
    let r3 = arg0 as u32;
    let mask = r3 >> 16;
    let r2 = (old & !mask) | (r3 & mask);
    let r1 = if r0_flag != 0 {
        (r2 >> 8) & 1
    } else {
        let mut out = r2 & 1;
        if ((r2 >> 5) & 1) != 0 {
            out = (r2 >> 4) & 1;
        }
        if ((r2 >> 7) & 1) != 0 {
            out = (r2 >> 6) & 1;
        }
        out
    };
    shared.dram_write(0x545, r2);
    emit(0x11F0, r1 as i32);
}

fn ampere_update_masked_state_flag<R: Renderer + 'static>(
    arg0: i32,
    threed: &mut ThreeDClass<R>,
    deps: &mut StateUpdaterDeps<'_, R>,
    shared: &mut Mme2SharedState,
) where
    R::Program: 'static,
{
    ampere_update_masked_state_flag_core(arg0, shared, |off, val| {
        threed.write(off, val, None, deps);
    });
}

/// Core logic for Ampere NVN2 `slot=0x4b` (`SetVertexAttribs`).
#[inline]
fn ampere_set_vertex_attribs_core(
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    shared: &mut Mme2SharedState,
    mut emit: impl FnMut(i32, i32),
) {
    let r2 = arg0 as u32;
    let prev = shared.dram_read(0x54c);
    let mut off = 0x1160_u16;
    for _ in 0..(r2 & 0xFFFF) {
        let w0 = fetch_param(fifo).word;
        let w1 = fetch_param(fifo).word;
        emit(i32::from(off), w0);
        off = off.wrapping_add(4);
        emit(i32::from(off), w1);
        off = off.wrapping_add(4);
    }
    let rem = prev.wrapping_sub(r2);
    shared.dram_write(0x54c, r2);
    if (rem as i32) > 0 {
        const DISABLED_ATTRIB: i32 = 0x3A40_0040;
        for _ in 0..(rem & 0xFFFF) {
            emit(i32::from(off), DISABLED_ATTRIB);
            off = off.wrapping_add(4);
            emit(i32::from(off), DISABLED_ATTRIB);
            off = off.wrapping_add(4);
        }
    }
}

fn ampere_set_vertex_attribs<R: Renderer + 'static>(
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    threed: &mut ThreeDClass<R>,
    deps: &mut StateUpdaterDeps<'_, R>,
    shared: &mut Mme2SharedState,
) where
    R::Program: 'static,
{
    ampere_set_vertex_attribs_core(arg0, fifo, shared, |off, val| {
        threed.write(off, val, None, deps);
    });
}

/// Core logic for Ampere NVN2 `slot=0x4d` (`SetVertexBuffers`).
#[inline]
fn ampere_set_vertex_buffers_core(
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    shared: &mut Mme2SharedState,
    mut emit: impl FnMut(i32, i32),
) {
    let r2_a = arg0 as u32;
    let prev_a = shared.dram_read(0x54d);
    let mut off = 0x1C00_u16;
    for _ in 0..(r2_a & 0xFFFF) {
        let w0 = fetch_param(fifo).word;
        let w1 = fetch_param(fifo).word;
        emit(i32::from(off), w0);
        off = off.wrapping_add(16);
        emit(i32::from(off), w1);
        off = off.wrapping_add(16);
    }
    let rem_a = prev_a.wrapping_sub(r2_a);
    shared.dram_write(0x54d, r2_a);
    if (rem_a as i32) > 0 {
        for _ in 0..(rem_a & 0xFFFF) {
            emit(i32::from(off), 0);
            off = off.wrapping_add(16);
            emit(i32::from(off), 0);
            off = off.wrapping_add(16);
        }
    }

    let r2_b = fetch_param(fifo).word as u32;
    let prev_b = shared.dram_read(0x54e);
    let mut r0_bits = fetch_param(fifo).word as u32;
    let mut off_b = 0x1C0C_u16;
    for _ in 0..(r2_b & 0xFFFF) {
        let w0 = fetch_param(fifo).word;
        let w1 = fetch_param(fifo).word;
        emit(i32::from(off_b), w0);
        off_b = off_b.wrapping_add(16);
        emit(i32::from(off_b), w1);
        off_b = off_b.wrapping_add(16);
    }
    let mut off_inst = 0x1880_u16;
    for _ in 0..(r2_b & 0xFFFF) {
        emit(i32::from(off_inst), (r0_bits & 1) as i32);
        off_inst = off_inst.wrapping_add(4);
        emit(i32::from(off_inst), ((r0_bits >> 1) & 1) as i32);
        off_inst = off_inst.wrapping_add(4);
        r0_bits >>= 2;
    }
    let rem_b = prev_b.wrapping_sub(r2_b);
    shared.dram_write(0x54e, r2_b);
    if (rem_b as i32) > 0 {
        for _ in 0..(rem_b & 0xFFFF) {
            emit(i32::from(off_inst), 0);
            off_inst = off_inst.wrapping_add(4);
            emit(i32::from(off_inst), 0);
            off_inst = off_inst.wrapping_add(4);
        }
    }
}

fn ampere_set_vertex_buffers<R: Renderer + 'static>(
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    threed: &mut ThreeDClass<R>,
    deps: &mut StateUpdaterDeps<'_, R>,
    shared: &mut Mme2SharedState,
) where
    R::Program: 'static,
{
    ampere_set_vertex_buffers_core(arg0, fifo, shared, |off, val| {
        threed.write(off, val, None, deps);
    });
}

/// Core logic for Ampere NVN2 `slot=0x49` (`SetRasterStateFlag`).
#[inline]
fn ampere_set_raster_state_flag_core(
    arg0: i32,
    shared: &mut Mme2SharedState,
    mut emit: impl FnMut(i32, i32),
) {
    let old = shared.dram_read(0x54b);
    let r1 = arg0 as u32;
    shared.dram_write(0x54b, r1);
    if (old | r1) != 0 {
        emit(0x11F4, 0);
    }
}

fn ampere_set_raster_state_flag<R: Renderer + 'static>(
    arg0: i32,
    threed: &mut ThreeDClass<R>,
    deps: &mut StateUpdaterDeps<'_, R>,
    shared: &mut Mme2SharedState,
) where
    R::Program: 'static,
{
    ampere_set_raster_state_flag_core(arg0, shared, |off, val| {
        threed.write(off, val, None, deps);
    });
}

/// Core logic for Ampere NVN2 `slot=0x2e` (`SetRtControl`).
#[inline]
fn ampere_set_rt_control_core(
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    shared: &mut Mme2SharedState,
    mut emit: impl FnMut(i32, i32),
) {
    let r1 = shared.dram_read(0x53a);
    let mut r4 = arg0 as u32;
    let arg1 = fetch_param(fifo).word as u32;
    let r3 = arg1 & 0xFF;
    let r2 = (arg1 >> 8) & 0x1FF;
    shared.dram_write(0x538, r4);
    shared.dram_write(0x539, r2);
    if ((r1 >> 8) & 1) != 0 {
        let clamped = if (r1 as i32) <= (r2 as i32) { r1 } else { r2 };
        r4 = (r4 & 0x00FF_FFFF) | ((clamped & 0xFF) << 24);
    }
    emit(0x0360, r4 as i32);
    emit(0x0364, r3 as i32);
}

fn ampere_set_rt_control<R: Renderer + 'static>(
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    threed: &mut ThreeDClass<R>,
    deps: &mut StateUpdaterDeps<'_, R>,
    shared: &mut Mme2SharedState,
) where
    R::Program: 'static,
{
    ampere_set_rt_control_core(arg0, fifo, shared, |off, val| {
        threed.write(off, val, None, deps);
    });
}

/// Core logic for Ampere NVN2 `slot=0x67` (`SetRenderEnableFlag`).
#[inline]
fn ampere_set_render_enable_flag_core(
    arg0: i32,
    shared: &mut Mme2SharedState,
    mut emit: impl FnMut(i32, i32),
) {
    let r2 = arg0 as u32;
    let r3 = shared.dram_read(0x54f);
    let mut r1 = r2 & 1;
    if (r3 << 16) != 0 {
        r1 = 1;
    }
    let new_r3 = (r3 & 0x0000_FFFF) | ((r2 & 0xFFFF) << 16);
    shared.dram_write(0x54f, new_r3);
    emit(0x1534, r1 as i32);
}

fn ampere_set_render_enable_flag<R: Renderer + 'static>(
    arg0: i32,
    threed: &mut ThreeDClass<R>,
    deps: &mut StateUpdaterDeps<'_, R>,
    shared: &mut Mme2SharedState,
) where
    R::Program: 'static,
{
    ampere_set_render_enable_flag_core(arg0, shared, |off, val| {
        threed.write(off, val, None, deps);
    });
}

/// Core logic for Ampere NVN2 `slot=0x14` (`SetClipDistances`).
#[inline]
fn ampere_set_clip_distances_core(
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    shared: &mut Mme2SharedState,
    mut emit: impl FnMut(i32, i32),
) {
    let r8 = shared.dram_read(0x52d);
    let r0 = arg0 as u32;
    shared.dram_write(0x52e, r0);
    let r9 = r0 & 1;
    if r9 == 1 {
        let mut vals = [0u32; 8];
        for (i, slot) in vals.iter_mut().enumerate() {
            let v = fetch_param(fifo).word as u32;
            *slot = v;
            shared.dram_write(0x52f + i as u32, v);
        }
        if r8 == 0 {
            for (i, &v) in vals.iter().enumerate() {
                emit(0x1240 + (i as i32) * 4, v as i32);
            }
        }
    }
    if r8 == 0 {
        emit(0x0208, r9 as i32);
    }
}

fn ampere_set_clip_distances<R: Renderer + 'static>(
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    threed: &mut ThreeDClass<R>,
    deps: &mut StateUpdaterDeps<'_, R>,
    shared: &mut Mme2SharedState,
) where
    R::Program: 'static,
{
    ampere_set_clip_distances_core(arg0, fifo, shared, |off, val| {
        threed.write(off, val, None, deps);
    });
}

/// Core logic for Ampere NVN2 `slot=0x08` (`UpdateTscCache`).
#[inline]
fn ampere_update_tsc_cache_core(
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    shared: &mut Mme2SharedState,
    mut emit: impl FnMut(i32, i32),
) {
    let d0 = shared.dram_read(0x548);
    let d1 = shared.dram_read(0x549);
    let d2 = shared.dram_read(0x54a);
    let a0 = arg0 as u32;
    let a1 = fetch_param(fifo).word as u32;
    let a2 = fetch_param(fifo).word as u32;
    if ((d0 ^ a0) | (d1 ^ a1) | (d2 ^ a2)) != 0 {
        shared.dram_write(0x548, a0);
        shared.dram_write(0x549, a1);
        shared.dram_write(0x54a, a2);
        emit(0x12C8, 0x19);
    }
}

fn ampere_update_tsc_cache<R: Renderer + 'static>(
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    threed: &mut ThreeDClass<R>,
    deps: &mut StateUpdaterDeps<'_, R>,
    shared: &mut Mme2SharedState,
) where
    R::Program: 'static,
{
    ampere_update_tsc_cache_core(arg0, fifo, shared, |off, val| {
        threed.write(off, val, None, deps);
    });
}

/// Core logic for Ampere NVN2 `slot=0x17` (`SetBlendSwizzle`).
#[inline]
fn ampere_set_blend_swizzle_core(arg0: i32, mut emit: impl FnMut(i32, i32)) {
    let r0 = arg0 as u32;
    emit(0x1380, 1);
    emit(0x1384, ((r0 >> 4) & 0xF) as i32);
    emit(0x1388, ((r0 >> 12) & 0xF) as i32);
    emit(0x138C, ((r0 >> 8) & 0xF) as i32);
    emit(0x1390, (r0 & 0xF) as i32);
    emit(0x1598, ((r0 >> 20) & 0xF) as i32);
    emit(0x159C, ((r0 >> 28) & 0xF) as i32);
    emit(0x15A0, ((r0 >> 24) & 0xF) as i32);
    emit(0x15A4, ((r0 >> 16) & 0xF) as i32);
}

fn ampere_set_blend_swizzle<R: Renderer + 'static>(
    arg0: i32,
    threed: &mut ThreeDClass<R>,
    deps: &mut StateUpdaterDeps<'_, R>,
) where
    R::Program: 'static,
{
    ampere_set_blend_swizzle_core(arg0, |off, val| {
        threed.write(off, val, None, deps);
    });
}

/// Core logic for Ampere NVN2 `slot=0x1a` (`SetClearBlitState`).
#[inline]
fn ampere_set_clear_blit_state_core(
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    mut emit: impl FnMut(i32, i32),
) {
    let a1 = fetch_param(fifo).word;
    let a2 = fetch_param(fifo).word;
    emit(0x0FF4, arg0);
    emit(0x0FF8, a1);
    emit(0x15D0, a2);
    emit(0x121C, 0x0FAC_6881);
    emit(0x0E00, 0);
    emit(0x1944, 1);
    emit(0x1A00, 0x1111);
}

fn ampere_set_clear_blit_state<R: Renderer + 'static>(
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    threed: &mut ThreeDClass<R>,
    deps: &mut StateUpdaterDeps<'_, R>,
) where
    R::Program: 'static,
{
    ampere_set_clear_blit_state_core(arg0, fifo, |off, val| {
        threed.write(off, val, None, deps);
    });
}

/// Ampere NVN2 `slot=0x06`: clears `layer_count` consecutive surface layers in
/// one batched host clear instead of iterating layer-by-layer in MME2.
fn ampere_clear_surface_layered<R: Renderer + 'static>(
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    threed: &mut ThreeDClass<R>,
    deps: &mut StateUpdaterDeps<'_, R>,
) where
    R::Program: 'static,
{
    let raw_count = fetch_param(fifo).word as u32;
    let layer_count = if raw_count == 1 {
        1
    } else {
        1 + ((raw_count.wrapping_sub(1)) & 0xFFFF) as i32
    };
    threed.clear(arg0, layer_count, None, deps);
}

/// Ampere NVN2 `slot=0x25`: single non-indexed draw (`topology, first_vertex, vertex_count`),
/// preserving any guest-configured `BASE_INSTANCE` (`0x1438`).
fn ampere_draw_arrays<R: Renderer + 'static>(
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    threed: &mut ThreeDClass<R>,
    deps: &mut StateUpdaterDeps<'_, R>,
) where
    R::Program: 'static,
{
    const FIRST_INSTANCE_OFFSET: i32 = 0x1438;
    let topology = topology_from_arg(arg0);
    let first_vertex = fetch_param(fifo).word;
    let vertex_count = fetch_param(fifo).word;
    let prev_first_instance = threed.read(FIRST_INSTANCE_OFFSET);
    threed.draw(
        topology,
        vertex_count,
        1,
        0,
        first_vertex,
        prev_first_instance,
        false,
        None,
        deps,
    );
    if prev_first_instance != 0 {
        threed.write(FIRST_INSTANCE_OFFSET, prev_first_instance, None, deps);
    }
}

/// Core logic for Ampere NVN2 `slot=0x51` (`DrawMeshTasks`): `arg0` tasks
/// starting at the fetched argument.
///
/// Emits the macro's own four register writes instead of calling
/// `ThreeDClass::draw`, whose draws are flagged as having their parameters in a
/// constant buffer and reset the first vertex/instance registers afterwards.
#[inline]
fn ampere_draw_mesh_tasks_core(
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    mut emit: impl FnMut(i32, i32),
) {
    let first = fetch_param(fifo).word;
    emit(0x1618, 0); // DrawBegin (Points)
    emit(0x0D74, first); // VertexBufferDrawState.First
    emit(0x0D78, arg0); // VertexBufferDrawState.Count
    emit(0x1614, 0); // DrawEnd
}

/// Core logic for Ampere NVN2 `slot=0x3d` (`ComputeUploadInlineUbo`):
/// emits the 5 Inline-to-Memory header registers (`0x180..=0x18c`, `0x1b0`) and
/// collects all `[arg0 >> 16, dram[0x20..=0x22], ...2*r1]` inline data words
/// into `inline_words` for a single bulk `load_inline_data_with_caches` upload.
/// Returns the 40-bit destination GPU VA (`((arg1 & 0x1_FFFF) << 32) | arg2`).
#[inline]
pub fn ampere_compute_upload_inline_ubo_core(
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    shared: &Mme2SharedState,
    mut emit_reg: impl FnMut(i32, i32),
    inline_words: &mut Vec<i32>,
) -> u64 {
    let r2 = arg0 as u32;
    let r1 = (r2 >> 3) & 0x1FFF;
    let r0 = r1.wrapping_add(2);
    let addr_hi = fetch_param(fifo).word as u32;
    let addr_lo = fetch_param(fifo).word as u32;

    emit_reg(0x0180, (r0 << 3) as i32);
    emit_reg(0x0184, 1);
    emit_reg(0x0188, addr_hi as i32);
    emit_reg(0x018C, addr_lo as i32);
    emit_reg(0x01B0, 0x41);

    inline_words.clear();
    inline_words.reserve(4 + (r1 as usize) * 2);
    inline_words.push((r2 >> 16) as i32);
    inline_words.push(shared.dram_read(0x20) as i32);
    inline_words.push(shared.dram_read(0x21) as i32);
    inline_words.push(shared.dram_read(0x22) as i32);
    for _ in 0..r1 {
        inline_words.push(fetch_param(fifo).word);
        inline_words.push(fetch_param(fifo).word);
    }

    (u64::from(addr_hi & 0x1_FFFF) << 32) | u64::from(addr_lo)
}

/// First register written by [`ampere_dispatch_inline_qmd_core`]
/// (`NVC7C0_SET_INLINE_QMD_ADDRESS_B`).
pub const INLINE_QMD_REGISTERS_START: i32 = 0x031C;
/// Number of registers written by [`ampere_dispatch_inline_qmd_core`]: the address
/// and the 64 words of the QMD (`NVC7C0_LOAD_INLINE_QMD_DATA(0..63)`).
pub const INLINE_QMD_REGISTER_COUNT: usize = 65;

/// Core logic for Ampere NVN2 `slot=0x3b` (`DispatchInlineQmd`): returns the values
/// of the [`INLINE_QMD_REGISTER_COUNT`] registers from
/// [`INLINE_QMD_REGISTERS_START`] on. Writing the last one starts the dispatch.
///
/// The arguments hold most of the QMD. The grid size and four more words come from
/// Data RAM, and the reserved words 57 to 61 are zero.
#[inline]
pub fn ampere_dispatch_inline_qmd_core(
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    shared: &Mme2SharedState,
) -> [i32; INLINE_QMD_REGISTER_COUNT] {
    let mut registers = [0i32; INLINE_QMD_REGISTER_COUNT];
    registers[0] = arg0;
    let qmd = &mut registers[1..];

    for word in &mut qmd[0..12] {
        *word = fetch_param(fifo).word;
    }
    // Zero here leaves the grid empty, so that nothing is dispatched.
    if shared.dram_read(0x2C) != 0 {
        qmd[12] = shared.dram_read(0x20) as i32;
    }
    qmd[13] = shared.dram_read(0x21) as i32;
    qmd[14] = shared.dram_read(0x22) as i32;
    for word in &mut qmd[15..28] {
        *word = fetch_param(fifo).word;
    }
    for (word, address) in qmd[28..32].iter_mut().zip(0x23..) {
        *word = shared.dram_read(address) as i32;
    }
    for word in &mut qmd[32..57] {
        *word = fetch_param(fifo).word;
    }
    for word in &mut qmd[62..64] {
        *word = fetch_param(fifo).word;
    }
    registers
}

fn fetch_param(fifo: &mut VecDeque<FifoWord>) -> FifoWord {
    fifo.pop_front().unwrap_or_else(|| {
        tracing::warn!(target: "gpu", "Macro attempted to fetch an inexistent argument.");
        FifoWord::new(0, 0)
    })
}

fn topology_from_arg(raw: i32) -> PrimitiveTopology {
    match raw & 0xFFFF {
        0 => PrimitiveTopology::Points,
        1 => PrimitiveTopology::Lines,
        2 => PrimitiveTopology::LineLoop,
        3 => PrimitiveTopology::LineStrip,
        4 => PrimitiveTopology::Triangles,
        5 => PrimitiveTopology::TriangleStrip,
        6 => PrimitiveTopology::TriangleFan,
        7 => PrimitiveTopology::Quads,
        8 => PrimitiveTopology::QuadStrip,
        9 => PrimitiveTopology::Polygon,
        10 => PrimitiveTopology::LinesAdjacency,
        11 => PrimitiveTopology::LineStripAdjacency,
        12 => PrimitiveTopology::TrianglesAdjacency,
        13 => PrimitiveTopology::TriangleStripAdjacency,
        14 => PrimitiveTopology::Patches,
        _ => PrimitiveTopology::Triangles,
    }
}

fn should_skip_draw<R: Renderer + 'static>(threed: &ThreeDClass<R>, instance_count: i32) -> bool {
    if threed.is_ampere() {
        // Ampere NVN2 MMEv2 macros check `instance_count == 0` directly and
        // do not initialize Maxwell scratch register `0xD1B * 4`.
        instance_count == 0
    } else {
        (threed.read(0xD1B * 4) & instance_count) == 0
    }
}

fn bind_shader_program<R: Renderer + 'static>(
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    threed: &mut ThreeDClass<R>,
    deps: &mut StateUpdaterDeps<'_, R>,
) where
    R::Program: 'static,
{
    let scratch_offset = SHADER_ID_SCRATCH_OFFSET + arg0 * 4;
    let last_id = threed.read(scratch_offset);
    let id = fetch_param(fifo).word;
    let offset = fetch_param(fifo).word;

    if last_id == id {
        let _ = fetch_param(fifo);
        let _ = fetch_param(fifo);
        return;
    }

    if let Ok(stage_idx) = usize::try_from(arg0) {
        threed.set_shader_offset(stage_idx, offset as u32);
    }

    // Removes overflow on the method address into the increment portion
    // (present in the original macro).
    let addr_mask = (0xFFFC_0FFF_u32 as i32) << 2;

    threed.write(scratch_offset & addr_mask, id, None, deps);
    threed.write(
        (SHADER_ADDRESS_SCRATCH_OFFSET + arg0 * 4) & addr_mask,
        offset,
        None,
        deps,
    );

    let stage = fetch_param(fifo).word;
    let cb_address = fetch_param(fifo).word as u32;

    threed.update_uniform_buffer_state(65536, cb_address >> 24, cb_address << 8);

    let stage_offset = (stage & 0x7F) << 3;
    threed.write(
        (UNIFORM_BUFFER_BIND_VERTEX_OFFSET + stage_offset * 4) & addr_mask,
        17,
        None,
        deps,
    );
}

fn update_uniform_buffer_state<R: Renderer + 'static>(arg0: i32, threed: &mut ThreeDClass<R>) {
    let address = threed.read(UPDATE_CONSTANT_BUFFER_ADDRESSES_BASE + arg0 * 4) as u32;
    let size = threed.read(UPDATE_CONSTANT_BUFFER_SIZES_BASE + arg0 * 4);
    threed.update_uniform_buffer_state(size, address >> 24, address << 8);
}

fn update_uniform_buffer_state_cbu<R: Renderer + 'static>(
    arg0: i32,
    threed: &mut ThreeDClass<R>,
    size: i32,
) {
    let address = threed.read(UPDATE_CONSTANT_BUFFER_ADDRESS_CBU) as u32;
    threed.update_uniform_buffer_state_full(size, address >> 24, address << 8, arg0 << 2);
}

fn update_blend_state<R: Renderer + 'static>(
    arg0: i32,
    threed: &mut ThreeDClass<R>,
    deps: &mut StateUpdaterDeps<'_, R>,
) where
    R::Program: 'static,
{
    threed.write(LOGIC_OP_OFFSET, 0, None, deps);
    let mut enables = [0u32; 8];
    for (i, slot) in enables.iter_mut().enumerate() {
        *slot = ((arg0 as u32) >> (i + 8)) & 1;
    }
    threed.update_blend_enable(enables);
}

fn update_color_masks<R: Renderer + 'static>(
    mut arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    threed: &mut ThreeDClass<R>,
) {
    let mut masks = [0u32; 8];
    let mut index = 0usize;
    for i in 0..4 {
        masks[index] = (arg0 as u32) & 0x1FFF;
        index += 1;
        masks[index] = ((arg0 as u32) >> 16) & 0x1FFF;
        index += 1;
        if i != 3 {
            arg0 = fetch_param(fifo).word;
        }
    }
    threed.update_color_masks(masks);
}

fn clear_color<R: Renderer + 'static>(
    arg0: i32,
    threed: &mut ThreeDClass<R>,
    deps: &mut StateUpdaterDeps<'_, R>,
) where
    R::Program: 'static,
{
    let index = (arg0 >> 6) & 0xF;
    let layer_count = threed.read(COLOR_LAYER_COUNT_OFFSET + index * COLOR_STRUCT_SIZE) & 0xFFFF;
    if layer_count > 0 {
        threed.clear(arg0, layer_count, None, deps);
    }
}

fn clear_depth_stencil<R: Renderer + 'static>(
    arg0: i32,
    threed: &mut ThreeDClass<R>,
    deps: &mut StateUpdaterDeps<'_, R>,
) where
    R::Program: 'static,
{
    let layer_count = threed.read(ZETA_LAYER_COUNT_OFFSET) & 0xFFFF;
    if layer_count > 0 {
        threed.clear(arg0, layer_count, None, deps);
    }
}

/// HLE for Ampere NVN2 `slot=0x16`: replaces MME2 `MME_DMA_READ_FIFOED` + CPU
/// occlusion-query stall with hardware `SET_RENDER_ENABLE_A/B/C` (`Equal`/`NotEqual`)
/// so `conditional_rendering` can arm zero-stall `VK_EXT_conditional_rendering`.
fn conditional_render_compare<R: Renderer + 'static>(
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    threed: &mut ThreeDClass<R>,
    deps: &mut StateUpdaterDeps<'_, R>,
) where
    R::Program: 'static,
{
    let addr_hi = fetch_param(fifo).word;
    let addr_lo = fetch_param(fifo).word;
    let condition = match arg0 {
        // `mme2_interpreter::load_pred` suppresses 'T' when `val != 0`, so Inst 7
        // `[FFUU(R1)] R2 = XOR(R2, 1)` flips `R2` iff `R1 != 0` (`report0 != report1`):
        // - `arg0 == 0` -> R2 becomes 1 (`Always`) when not equal (`Condition::NotEqual = 4`),
        // - `arg0 == 1` -> R2 stays 1 (`Always`) when equal (`Condition::Equal = 3`).
        0 => 4,
        1 => 3,
        other => other,
    };
    threed.write(RENDER_ENABLE_ADDRESS_HIGH_OFFSET, addr_hi, None, deps);
    threed.write(RENDER_ENABLE_ADDRESS_LOW_OFFSET, addr_lo, None, deps);
    threed.write(RENDER_ENABLE_CONDITION_OFFSET, condition, None, deps);
}

fn draw_arrays_instanced<R: Renderer + 'static>(
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    threed: &mut ThreeDClass<R>,
    deps: &mut StateUpdaterDeps<'_, R>,
) where
    R::Program: 'static,
{
    let topology = topology_from_arg(arg0);
    let count = fetch_param(fifo);
    let instance_count = fetch_param(fifo);
    let first_vertex = fetch_param(fifo);
    let first_instance = fetch_param(fifo);

    if should_skip_draw(threed, instance_count.word) {
        return;
    }

    threed.draw(
        topology,
        count.word,
        instance_count.word,
        0,
        first_vertex.word,
        first_instance.word,
        false,
        None,
        deps,
    );
}

fn draw_elements<R: Renderer + 'static>(
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    threed: &mut ThreeDClass<R>,
    deps: &mut StateUpdaterDeps<'_, R>,
) where
    R::Program: 'static,
{
    let topology = topology_from_arg(arg0);
    let index_address_high = fetch_param(fifo);
    let index_address_low = fetch_param(fifo);
    let index_type = fetch_param(fifo);
    let index_count = fetch_param(fifo);

    threed.update_index_buffer(
        index_address_high.word as u32,
        index_address_low.word as u32,
        index_type.word as u32,
    );

    let first_vertex = threed.read(FIRST_VERTEX_OFFSET);
    threed.draw(
        topology,
        index_count.word,
        1,
        0,
        first_vertex,
        0,
        true,
        None,
        deps,
    );
}

fn draw_elements_instanced<R: Renderer + 'static>(
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    threed: &mut ThreeDClass<R>,
    deps: &mut StateUpdaterDeps<'_, R>,
) where
    R::Program: 'static,
{
    let topology = topology_from_arg(arg0);
    let count = fetch_param(fifo);
    let instance_count = fetch_param(fifo);
    let first_index = fetch_param(fifo);
    let first_vertex = fetch_param(fifo);
    let first_instance = fetch_param(fifo);

    if should_skip_draw(threed, instance_count.word) {
        return;
    }

    threed.draw(
        topology,
        count.word,
        instance_count.word,
        first_index.word,
        first_vertex.word,
        first_instance.word,
        true,
        None,
        deps,
    );
}

fn draw_elements_indirect<R: Renderer + 'static>(
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    threed: &mut ThreeDClass<R>,
    deps: &mut StateUpdaterDeps<'_, R>,
) where
    R::Program: 'static,
{
    let topology = topology_from_arg(arg0);
    let count = fetch_param(fifo);
    let instance_count = fetch_param(fifo);
    let first_index = fetch_param(fifo);
    let first_vertex = fetch_param(fifo);
    let first_instance = fetch_param(fifo);

    let indirect_buffer_gpu_va = count.gpu_va;
    let (use_buffer, indirect_buffer_addr) = deps.buffer_cache.check_modified_gpu_va(
        deps.memory_manager,
        indirect_buffer_gpu_va,
        INDIRECT_INDEXED_DATA_ENTRY_SIZE,
    );

    if use_buffer && indirect_buffer_addr != PTE_UNMAPPED {
        let index_count = first_index.word.wrapping_add(count.word);
        let indirect_range =
            MultiRange::single(indirect_buffer_addr, INDIRECT_INDEXED_DATA_ENTRY_SIZE);
        let param_range = MultiRange::single(PTE_UNMAPPED, 0);

        threed.draw_indirect(
            topology,
            &indirect_range,
            &param_range,
            1,
            INDIRECT_INDEXED_DATA_ENTRY_SIZE as i32,
            index_count,
            IndirectDrawType::DRAW_INDEXED_INDIRECT,
            None,
            deps,
        );
    } else {
        if should_skip_draw(threed, instance_count.word) {
            return;
        }

        threed.draw(
            topology,
            count.word,
            instance_count.word,
            first_index.word,
            first_vertex.word,
            first_instance.word,
            true,
            None,
            deps,
        );
    }
}

fn multi_draw_elements_indirect_count<R: Renderer + 'static>(
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    threed: &mut ThreeDClass<R>,
    deps: &mut StateUpdaterDeps<'_, R>,
) where
    R::Program: 'static,
{
    let arg1 = fetch_param(fifo).word;
    let arg2 = fetch_param(fifo).word;
    let arg3 = fetch_param(fifo).word;

    let start_draw = arg0;
    let end_draw = arg1;
    let topology = topology_from_arg(arg2);
    let padding_words = arg3;
    let stride = padding_words * 4 + 0x14;

    let parameter_buffer_gpu_va = fetch_param(fifo).gpu_va;
    let mut max_draw_count = end_draw - start_draw;

    if start_draw != 0 {
        let bytes = deps
            .memory_manager
            .get_span(parameter_buffer_gpu_va, 4, true);
        let draw_count = if bytes.len() >= 4 {
            i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
        } else {
            0
        };
        if (draw_count as u32) <= (start_draw as u32) {
            max_draw_count = 0;
        } else {
            max_draw_count =
                ((max_draw_count as u32).min((draw_count as u32) - (start_draw as u32))) as i32;
        }
    }

    if max_draw_count <= 0 {
        fifo.clear();
        return;
    }

    let mut indirect_buffer_gpu_va = 0u64;
    let mut index_count = 0i32;

    for i in 0..max_draw_count {
        let count = fetch_param(fifo);
        let _instance_count = fetch_param(fifo);
        let first_index = fetch_param(fifo);
        let _first_vertex = fetch_param(fifo);
        let _first_instance = fetch_param(fifo);

        if i == 0 {
            indirect_buffer_gpu_va = count.gpu_va;
        }

        index_count = index_count.max(count.word.wrapping_add(first_index.word));

        if i != max_draw_count - 1 {
            for _ in 0..padding_words {
                let _ = fetch_param(fifo);
            }
        }
    }

    let indirect_buffer_size = (max_draw_count as u64) * (stride as u64);
    let indirect_range = deps.buffer_cache.translate_and_create_multi_buffers(
        deps.memory_manager,
        indirect_buffer_gpu_va,
        indirect_buffer_size,
        crate::memory::BufferStage::Indirect,
    );
    let param_range = deps.buffer_cache.translate_and_create_multi_buffers(
        deps.memory_manager,
        parameter_buffer_gpu_va,
        4,
        crate::memory::BufferStage::Indirect,
    );

    threed.draw_indirect(
        topology,
        &indirect_range,
        &param_range,
        max_draw_count,
        stride,
        index_count,
        IndirectDrawType::DRAW_INDEXED_INDIRECT_COUNT,
        None,
        deps,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::mme::macro_hle_table::try_get_ampere_macro_hle_function;
    use crate::engine::mme::{Mme2Target, execute_mme2};
    use ryujinx_graphics_device::IDeviceState;
    use ryujinx_graphics_gal::Capabilities;

    #[derive(Default)]
    struct RecState {
        writes: Vec<(i32, i32)>,
    }

    impl IDeviceState for RecState {
        fn read(&self, _offset: i32) -> i32 {
            0
        }
        fn write(&mut self, offset: i32, data: i32) {
            self.writes.push((offset, data));
        }
    }

    impl Mme2Target for RecState {}

    impl AmpereHleSink for RecState {
        fn set_ub(&mut self, size: i32, addr_high: u32, addr_low: u32) {
            self.write(0x2380, size);
            self.write(0x2384, addr_high as i32);
            self.write(0x2388, addr_low as i32);
        }
        fn write_reg(&mut self, offset: i32, value: i32) {
            self.write(offset, value);
        }
    }

    fn words_to_i32(words: &[u32]) -> Vec<i32> {
        words.iter().map(|&w| w as i32).collect()
    }

    fn make_fifo(args: &[u32]) -> VecDeque<FifoWord> {
        args.iter()
            .map(|&w| FifoWord::new(u64::MAX, w as i32))
            .collect()
    }

    fn assert_ampere_parity(
        name: &str,
        expected_fn: MacroHleFunctionName,
        words: &[u32],
        init_dram: &[(u32, u32)],
        arg0: u32,
        rest_args: &[u32],
        run_hle: impl FnOnce(i32, &mut VecDeque<FifoWord>, &mut Mme2SharedState, &mut RecState),
    ) {
        let code = words_to_i32(words);
        let caps = Capabilities::default();
        assert_eq!(
            try_get_ampere_macro_hle_function(&code, &caps),
            Some(expected_fn),
            "{name}: hash table mismatch"
        );

        let mut shared_interp = Mme2SharedState::new();
        let mut shared_hle = Mme2SharedState::new();
        for &(idx, val) in init_dram {
            shared_interp.dram_write(idx, val);
            shared_hle.dram_write(idx, val);
        }

        let mut st_interp = RecState::default();
        let mut fifo_interp = make_fifo(rest_args);
        execute_mme2(
            &code,
            0,
            arg0 as i32,
            &mut fifo_interp,
            &mut shared_interp,
            &mut st_interp,
            None,
            None,
        );

        let mut st_hle = RecState::default();
        let mut fifo_hle = make_fifo(rest_args);
        run_hle(arg0 as i32, &mut fifo_hle, &mut shared_hle, &mut st_hle);

        assert_eq!(
            st_hle.writes, st_interp.writes,
            "{name}: register writes diverged (arg0={arg0:#x}, args={rest_args:#x?})"
        );
        assert_eq!(
            &shared_hle.dram[..],
            &shared_interp.dram[..],
            "{name}: MME2 DRAM diverged (arg0={arg0:#x}, args={rest_args:#x?})"
        );
    }

    #[test]
    fn ampere_hle_macros_match_mme2_interpreter_bit_for_bit() {
        // slot=0x01: AmpereBindUniformBuffer
        const SLOT_01: &[u32] = &[
            0x00000003, 0x1d200000, 0x31c28300, 0x00000003, 0x1d100000, 0x31c18300, 0x00000023,
            0x18c02001, 0xf45c6700, 0x00000003, 0x18c00148, 0x0b900300, 0x00001203, 0x18c00510,
            0x0ba0c300, 0x00000003, 0x18c00120, 0x0810c300, 0x00000003, 0x002f8000, 0x72100300,
            0x00000003, 0x18c00000, 0x061c7f00, 0x00000003, 0x18c00000, 0x040c7f00, 0x0000003f,
            0x18c00400, 0x345c6700, 0x00386383, 0x18c000a3, 0x058c4300, 0x20200003, 0x03c00040,
            0x058c4300, 0x00000003, 0x18c00000, 0xf2400300, 0x00042413, 0x18c00318, 0x0bac4301,
            0x00200007, 0x18c004e0, 0x01ac4300, 0x00000003, 0x18c00000, 0x318c0301, 0x00000003,
            0x18c00000, 0x318c0300,
        ];
        for (stage, dram_map) in [(0u32, 0u32), (4, 0), (8, 3), (10, 0xF), (0xFFFF_FFFF, 0)] {
            assert_ampere_parity(
                "slot_01",
                MacroHleFunctionName::AmpereBindUniformBuffer,
                SLOT_01,
                &[(0x520_u32.wrapping_add(stage), dram_map)],
                stage,
                &[5, 0x1234_5600, 0x0040_00AB],
                |a0, f, sh, st| {
                    ampere_bind_uniform_buffer_core(a0, f, sh, st);
                },
            );
        }

        // slot=0x51: AmpereDrawMeshTasks
        const SLOT_51: &[u32] = &[
            0x4d144d77, 0x18c00161, 0xb1c00301, 0x8a200003, 0x18c00161, 0x700c0300,
        ];
        for (count, first) in [(1u32, 0u32), (0, 0), (37, 5), (u32::MAX, 0x8000_0000)] {
            assert_ampere_parity(
                "slot_51",
                MacroHleFunctionName::AmpereDrawMeshTasks,
                SLOT_51,
                &[],
                count,
                &[first],
                |a0, f, _sh, st| {
                    ampere_draw_mesh_tasks_core(a0, f, |off, val| st.write(off, val));
                },
            );
        }

        // slot=0x0e: AmpereUpdateUniformBufferState
        const SLOT_0E: &[u32] = &[
            0x0000150f, 0x1907814f, 0x39908300, 0x00000003, 0x18c00000, 0x3010fb00, 0x10586383,
            0x00c00046, 0x038c4301, 0x00200003, 0x18c008c0, 0x038c4300,
        ];
        assert_ampere_parity(
            "slot_0e",
            MacroHleFunctionName::AmpereUpdateUniformBufferState,
            SLOT_0E,
            &[(0x543, 0x4000), (0x53c + 2, 0xAB12_3456)],
            2,
            &[],
            |a0, _f, sh, st| {
                let sz = sh.dram_read(0x543) as i32;
                let addr = sh.dram_read(0x53c_u32.wrapping_add(a0 as u32));
                st.write(0x2380, sz);
                st.write(0x2384, (addr >> 24) as i32);
                st.write(0x2388, (addr << 8) as i32);
            },
        );

        // slot=0x1b: AmpereUpdateUniformBufferStateCbu
        const SLOT_1B: &[u32] = &[
            0x00186383, 0x18c0014d, 0xf1907b00, 0x20a00460, 0x18c40240, 0x318c0301, 0x20202f03,
            0x98c408c0, 0x018c4300,
        ];
        assert_ampere_parity(
            "slot_1b",
            MacroHleFunctionName::AmpereUpdateUniformBufferStateCbu,
            SLOT_1B,
            &[(0x537, 0xCD98_7654)],
            0x123,
            &[],
            |a0, _f, sh, st| {
                let addr = sh.dram_read(0x537);
                st.write(0x2380, 0x900);
                st.write(0x2384, (addr >> 24) as i32);
                st.write(0x2388, (addr << 8) as i32);
                st.write(0x238c, ((a0 as u32) << 2) as i32);
            },
        );

        // slot=0x04: AmpereBindShaderProgram (hit, masked, and full bind)
        const SLOT_04: &[u32] = &[
            0x00000003, 0x5c110001, 0x31c00300, 0x00000003, 0x1c400140, 0x32228300, 0x00000000,
            0x1a0a4000, 0x70507b00, 0x00000003, 0x18c02400, 0x008c7700, 0x00001407, 0x2220014b,
            0x31907b00, 0x0000140f, 0x22100140, 0xb2218300, 0x00000003, 0x1d300000, 0x31c38300,
            0x00000001, 0x05c7c000, 0x31c28300, 0x00000003, 0x18c00000, 0x0e4c7f00, 0x00000003,
            0x18c00000, 0x0c3c7f00, 0x00000000, 0x20030000, 0x0a2c7f00, 0x00000003, 0x18c02400,
            0x300c7700, 0x00046017, 0x18c0041e, 0x0bac4300, 0x20208c00, 0xf8c40046, 0x0f8c4300,
            0x0c206383, 0x18c0003a, 0x4b8c4300, 0x01400003, 0x18c00000, 0x718c0300, 0x20208c00,
            0xd8c40046, 0x0d8c4300, 0x00042413, 0x18c0031f, 0x0bac4300, 0x00a00003, 0x18c00004,
            0x718c0300, 0x0004200f, 0x18c0041e, 0x0bac4300, 0x00200003, 0x18c00048, 0x0b8c4300,
            0x00042003, 0x18c0041e, 0x0bac4301, 0x00200007, 0x18c0041e, 0x0bac4300, 0x00000003,
            0x18c00000, 0x318c0301, 0x00000003, 0x18c00000, 0x318c0300,
        ];
        for (cached, mask) in [(0x777u32, 0xFFu32), (0x111, 0x00), (0x111, 0xFF)] {
            assert_ampere_parity(
                "slot_04",
                MacroHleFunctionName::AmpereBindShaderProgram,
                SLOT_04,
                &[(0x500 + 8, cached), (0x52c, mask)],
                2,
                &[0x777, 0x12AB_CDEF, 0x34FE_DCBA, 0x5300_821F],
                |a0, f, sh, st| {
                    ampere_bind_shader_program_core(a0, f, sh, st);
                },
            );
        }

        // slot=0x1d: AmpereUnbindShaderProgram
        const SLOT_1D: &[u32] = &[
            0x00000003, 0x1c18014b, 0x31907b00, 0x00000003, 0x18c00020, 0x0780c300, 0x00000003,
            0x18c00001, 0x32111300, 0x00000004, 0x390a4140, 0x32210300, 0x00000003, 0x02c7c000,
            0x02003300, 0x00042003, 0x18c00419, 0x07ac4005, 0x00200003, 0x18c00419, 0x078c4004,
        ];
        for mask in [0u32, 0xFF] {
            assert_ampere_parity(
                "slot_1d",
                MacroHleFunctionName::AmpereUnbindShaderProgram,
                SLOT_1D,
                &[(0x52c, mask), (0x500 + 12, 0x9999)],
                0x53,
                &[],
                |a0, _f, sh, st| {
                    ampere_unbind_shader_program_core(a0, sh, |off, val| st.write(off, val));
                },
            );
        }

        // slot=0x6b: AmpereUpdateMaskedStateFlag
        const SLOT_6B: &[u32] = &[
            0x00000003, 0x18c00151, 0x71917b00, 0x00000003, 0x1c18014b, 0x71907b00, 0x00000003,
            0x18c00004, 0x3230ab00, 0x00000000, 0x231b0000, 0x0210b700, 0x00000003, 0x18c00000,
            0x02213300, 0x00000003, 0x18c00000, 0x06213b00, 0x00000003, 0x18c00001, 0x700c7700,
            0x00000094, 0x58040008, 0x0580c300, 0x0000009c, 0x58040009, 0x0580c00e, 0x00000003,
            0x18c00009, 0x8580c004, 0x00000003, 0x18c02000, 0xb18c6300, 0x00000003, 0x18c0000a,
            0x0580c300, 0x00341514, 0x59c7c11f, 0x301c0301, 0x00000003, 0x18c00000, 0x318c0300,
        ];
        for flag52d in [0u32, 1] {
            for arg in [0x0001_0001u32, 0x0030_0030, 0x00C0_0080, 0x01FF_01A5] {
                assert_ampere_parity(
                    "slot_6b",
                    MacroHleFunctionName::AmpereUpdateMaskedStateFlag,
                    SLOT_6B,
                    &[(0x545, 0x0051), (0x52d, flag52d)],
                    arg,
                    &[],
                    |a0, _f, sh, st| {
                        ampere_update_masked_state_flag_core(a0, sh, |off, val| st.write(off, val));
                    },
                );
            }
        }

        // slot=0x4b: AmpereSetVertexAttribs (grow, shrink, and zero)
        const SLOT_4B: &[u32] = &[
            0x00000003, 0x1a0f8153, 0x31c10300, 0x00000103, 0x18c00e90, 0x31b00300, 0x00185160,
            0x41088000, 0xb02c5f00, 0x40600003, 0x18c00000, 0x318c0300, 0x00001530, 0x59c7e400,
            0x301c6f00, 0x00000003, 0x18c00000, 0xb01c5f00, 0x20200003, 0x00c00000, 0x300c0300,
            0x00000003, 0x18c00000, 0x318c0301, 0x00000003, 0x18c00000, 0x318c0300,
        ];
        for (prev, cnt, args) in [
            (0u32, 2u32, vec![1u32, 2, 3, 4]),
            (4, 1, vec![0xAA, 0xBB]),
            (2, 0, vec![]),
        ] {
            assert_ampere_parity(
                "slot_4b",
                MacroHleFunctionName::AmpereSetVertexAttribs,
                SLOT_4B,
                &[(0x54c, prev)],
                cnt,
                &args,
                |a0, f, sh, st| {
                    ampere_set_vertex_attribs_core(a0, f, sh, |off, val| st.write(off, val));
                },
            );
        }

        // slot=0x4d: AmpereSetVertexBuffers (grow, shrink, zero)
        const SLOT_4D: &[u32] = &[
            0x00191c03, 0x1a0f8153, 0x71c10300, 0x00000003, 0x18c00000, 0xb02c5f00, 0x40600003,
            0x18c00000, 0x318c0300, 0x00000000, 0x5ac7c153, 0x44108b00, 0x00000003, 0x18c02000,
            0xf01c6f00, 0x00000003, 0x18c00000, 0xb01c5f00, 0x50a00003, 0x18c00000, 0x318c0300,
            0x00000003, 0x1a0f8153, 0xb1c10300, 0x00191c0f, 0x1c000000, 0xb02c5f00, 0x40600003,
            0x18c00000, 0x318c0300, 0x00185880, 0x41088000, 0xf02c5f00, 0x20200084, 0x18c40008,
            0x018c4300, 0x00000003, 0x18c000f0, 0x81804300, 0x00001538, 0x59c7e400, 0x301c6f00,
            0x00000003, 0x18c00000, 0xb01c5f00, 0x50a00003, 0x18c00000, 0x318c0300, 0x00000003,
            0x18c00000, 0x318c0301, 0x00000003, 0x18c00000, 0x318c0300,
        ];
        for (pa, pb, ca, args) in [
            (
                3u32,
                3u32,
                1u32,
                vec![0x10u32, 0x20, 2, 0b1011, 0x30, 0x40, 0x50, 0x60],
            ),
            (2, 2, 0, vec![0, 0]),
        ] {
            assert_ampere_parity(
                "slot_4d",
                MacroHleFunctionName::AmpereSetVertexBuffers,
                SLOT_4D,
                &[(0x54d, pa), (0x54e, pb)],
                ca,
                &args,
                |a0, f, sh, st| {
                    ampere_set_vertex_buffers_core(a0, f, sh, |off, val| st.write(off, val));
                },
            );
        }

        // slot=0x49: AmpereSetRasterStateFlag
        const SLOT_49: &[u32] = &[
            0x00000003, 0x1c080152, 0xf1907b00, 0x00000003, 0x18c00000, 0x02003b01, 0x0114152f,
            0x18c0011f, 0x43ac7c16,
        ];
        for (old, new) in [(0u32, 0u32), (0, 1), (1, 0), (1, 1)] {
            assert_ampere_parity(
                "slot_49",
                MacroHleFunctionName::AmpereSetRasterStateFlag,
                SLOT_49,
                &[(0x54b, old)],
                new,
                &[],
                |a0, _f, sh, st| {
                    ampere_set_raster_state_flag_core(a0, sh, |off, val| st.write(off, val));
                },
            );
        }

        // slot=0x2e: AmpereSetRtControl
        const SLOT_2E: &[u32] = &[
            0x00000003, 0x1c20014e, 0xb190fb00, 0x000004a3, 0x98140000, 0x31c18300, 0x000014e0,
            0x99c7c040, 0x0781c300, 0x000000a0, 0x3804014e, 0x459c7f00, 0x00000003, 0x18c02001,
            0x300c7700, 0x00000003, 0x18c02000, 0x841c6f00, 0x00018400, 0x44242000, 0xb18c6300,
            0x00000003, 0x18c01840, 0x02424300, 0x20340003, 0x03c00436, 0x304c0301, 0x00000003,
            0x18c00000, 0x318c0300,
        ];
        for d53a in [0x000u32, 0x104, 0x1FF] {
            assert_ampere_parity(
                "slot_2e",
                MacroHleFunctionName::AmpereSetRtControl,
                SLOT_2E,
                &[(0x53a, d53a)],
                0x0800_1234,
                &[0x0001_05AB],
                |a0, f, sh, st| {
                    ampere_set_rt_control_core(a0, f, sh, |off, val| st.write(off, val));
                },
            );
        }

        // slot=0x67: AmpereSetRenderEnableFlag
        const SLOT_67: &[u32] = &[
            0x00000003, 0x1a1f8153, 0xf1c10300, 0x00000007, 0x19000008, 0x0580c300, 0x00010800,
            0x431c0004, 0x32312700, 0x00140003, 0x18c00153, 0x70008049, 0x00200000, 0x7ac7c153,
            0xf01c0300,
        ];
        for (old, arg) in [(0u32, 0u32), (0, 1), (0x0001, 0), (0x1234_0000, 0)] {
            assert_ampere_parity(
                "slot_67",
                MacroHleFunctionName::AmpereSetRenderEnableFlag,
                SLOT_67,
                &[(0x54f, old)],
                arg,
                &[],
                |a0, _f, sh, st| {
                    ampere_set_render_enable_flag_core(a0, sh, |off, val| st.write(off, val));
                },
            );
        }

        // slot=0x14: AmpereSetClipDistances
        const SLOT_14: &[u32] = &[
            0x00000003, 0x1c00014b, 0x71947b00, 0x00000080, 0x184c014b, 0x819c7f00, 0x00000007,
            0x18c00003, 0xb49c7700, 0x00000003, 0x9ac7c14b, 0xf1c38300, 0x00000003, 0x9ac7c14c,
            0x31c30300, 0x00000003, 0x9ac7c14c, 0x71c28300, 0x00000003, 0x9ac7c14c, 0xb1c20300,
            0x00000003, 0x9ac7c14c, 0xf1c18300, 0x00000003, 0x9ac7c14d, 0x31c10300, 0x00000003,
            0x9ac7c14d, 0x71c08300, 0x00000003, 0x9ac7c14d, 0xb1c00300, 0x00000003, 0x18c00001,
            0x708c7700, 0x20340003, 0x06c00524, 0x307c0300, 0x20200003, 0x04c00000, 0x305c0300,
            0x20200003, 0x02c00000, 0x303c0300, 0x20200003, 0x00c00000, 0x301c0300, 0x00340003,
            0x18c00020, 0xb09c0103, 0x00000003, 0x18c00000, 0x318c0300,
        ];
        for (d52d, arg0) in [(0u32, 0u32), (0, 1), (1, 1), (1, 0)] {
            assert_ampere_parity(
                "slot_14",
                MacroHleFunctionName::AmpereSetClipDistances,
                SLOT_14,
                &[(0x52d, d52d)],
                arg0,
                &[11, 22, 33, 44, 55, 66, 77, 88],
                |a0, f, sh, st| {
                    ampere_set_clip_distances_core(a0, f, sh, |off, val| st.write(off, val));
                },
            );
        }

        // slot=0x34, 0x35, 0x53: DRAM write HLEs
        const SLOT_34: &[u32] = &[
            0x00000003, 0x18c00000, 0x3bcc7f01, 0x00000003, 0x18c00000, 0x318c0300,
        ];
        assert_ampere_parity(
            "slot_34",
            MacroHleFunctionName::AmpereWriteDram1,
            SLOT_34,
            &[],
            0x123,
            &[0xDEAD_BEEF],
            |a0, f, sh, _| {
                assert!(try_execute_dram_only(
                    MacroHleFunctionName::AmpereWriteDram1,
                    a0,
                    f,
                    sh
                ));
            },
        );
        const SLOT_35: &[u32] = &[
            0x00000007, 0x3c080000, 0x33c00301, 0x00000003, 0xa1c7c000, 0x380c7f00,
        ];
        assert_ampere_parity(
            "slot_35",
            MacroHleFunctionName::AmpereWriteDram2,
            SLOT_35,
            &[],
            0x200,
            &[0x1111_2222, 0x3333_4444],
            |a0, f, sh, _| {
                assert!(try_execute_dram_only(
                    MacroHleFunctionName::AmpereWriteDram2,
                    a0,
                    f,
                    sh
                ));
            },
        );
        const SLOT_53: &[u32] = &[
            0x00000843, 0x98140080, 0x39804300, 0x00000007, 0x20080078, 0x4581c300, 0x00000080,
            0x58240000, 0xf03c5f00, 0x00000003, 0x40000000, 0xb80c7f00, 0x00000003, 0x41080000,
            0xb81c7f00, 0x00000003, 0x18c02400, 0x304c7701, 0x00000003, 0x18c00000, 0x380c7f00,
        ];
        for count in [0u32, 1, 2, 5] {
            let vals: Vec<u32> = (0..count).map(|i| 0xA000 + i).collect();
            assert_ampere_parity(
                "slot_53",
                MacroHleFunctionName::AmpereWriteDramBulk,
                SLOT_53,
                &[],
                (count << 16) | 0x310,
                &vals,
                |a0, f, sh, _| {
                    assert!(try_execute_dram_only(
                        MacroHleFunctionName::AmpereWriteDramBulk,
                        a0,
                        f,
                        sh
                    ));
                },
            );
        }

        // slot=0x08: AmpereUpdateTscCache
        const SLOT_08: &[u32] = &[
            0x00001527, 0x190f8152, 0x3192fb00, 0x00000003, 0x1c200152, 0xb1907b00, 0x00000003,
            0x1d100000, 0x31c18300, 0x00000000, 0x610bc000, 0x0852bf00, 0x00000000, 0x250b8000,
            0x04003f00, 0x00000003, 0x1a000006, 0x4010bb00, 0x00341520, 0x99c7c12c, 0xb00c0025,
            0x00001528, 0x59c7c152, 0x479c7c24,
        ];
        for changed in [false, true] {
            assert_ampere_parity(
                "slot_08",
                MacroHleFunctionName::AmpereUpdateTscCache,
                SLOT_08,
                &[(0x548, 1), (0x549, 2), (0x54a, 3)],
                1,
                &[2, if changed { 99 } else { 3 }],
                |a0, f, sh, st| {
                    ampere_update_tsc_cache_core(a0, f, sh, |off, val| st.write(off, val));
                },
            );
        }

        // slot=0x15: AmpereSetRenderEnableCondition
        const SLOT_15: &[u32] = &[
            0x00740003, 0x18c00155, 0xb18c0301, 0x00000003, 0x18c00000, 0x318c0300,
        ];
        assert_ampere_parity(
            "slot_15",
            MacroHleFunctionName::AmpereSetRenderEnableCondition,
            SLOT_15,
            &[],
            3,
            &[],
            |a0, _f, _sh, st| st.write(RENDER_ENABLE_CONDITION_OFFSET, a0),
        );

        // slot=0x17: AmpereSetBlendSwizzle
        const SLOT_17: &[u32] = &[
            0x0d145387, 0x18c00538, 0x31c00300, 0x20200230, 0x18c40021, 0x018c4300, 0x20200200,
            0x18c40022, 0x018c4300, 0x00540250, 0x18c40559, 0xb18c0300, 0x20200260, 0x18c40027,
            0x018c4301, 0x00200003, 0x18c00024, 0x018c4300,
        ];
        assert_ampere_parity(
            "slot_17",
            MacroHleFunctionName::AmpereSetBlendSwizzle,
            SLOT_17,
            &[],
            0x1234_5678,
            &[],
            |a0, _f, _sh, st| ampere_set_blend_swizzle_core(a0, |off, val| st.write(off, val)),
        );

        // slot=0x1a: AmpereSetClearBlitState
        const SLOT_1A: &[u32] = &[
            0x40740003, 0x18c004ff, 0x718c0300, 0x0c74121f, 0x18c0015d, 0x318c0300, 0x0141a207,
            0x18c003eb, 0x318c0300, 0x9d145947, 0x18c000e0, 0x318c0301, 0x00d44447, 0x18c001a0,
            0x318c0300,
        ];
        assert_ampere_parity(
            "slot_1a",
            MacroHleFunctionName::AmpereSetClearBlitState,
            SLOT_1A,
            &[],
            0xAAAA_0001,
            &[0xBBBB_0002, 0xCCCC_0003],
            |a0, f, _sh, st| ampere_set_clear_blit_state_core(a0, f, |off, val| st.write(off, val)),
        );

        // slot=0x06: AmpereClearSurfaceLayered (hash & layer-loop verification)
        const SLOT_06: &[u32] = &[
            0x00740003, 0x1d00019d, 0x31c08300, 0x00000007, 0x18c02400, 0x340c7700, 0x00000003,
            0x18c00000, 0x72000b00, 0x00000003, 0x18c00000, 0xb00c5f00, 0x00200003, 0x18c00100,
            0x32108300, 0x00000003, 0x18c00000, 0x318c0301, 0x00000003, 0x18c00000, 0x318c0300,
        ];
        for layers in [1u32, 2, 6] {
            assert_ampere_parity(
                "slot_06",
                MacroHleFunctionName::AmpereClearSurfaceLayered,
                SLOT_06,
                &[],
                0x3F,
                &[layers],
                |a0, f, _sh, st| {
                    let raw_count = fetch_param(f).word as u32;
                    let cnt = if raw_count == 1 {
                        1
                    } else {
                        1 + ((raw_count.wrapping_sub(1)) & 0xFFFF)
                    };
                    for i in 0..cnt {
                        st.write(0x19D0, (a0 as u32).wrapping_add(i * 0x400) as i32);
                    }
                },
            );
        }

        // slot=0x3d: AmpereComputeUploadInlineUbo (0, 1, and 3 pairs)
        const SLOT_3D: &[u32] = &[
            0x0000068f, 0x980c0000, 0x31c10300, 0x00184183, 0x18c00000, 0xb2100300, 0x60200007,
            0x18c003e8, 0x018c4300, 0x40600003, 0x18c00000, 0x318c0300, 0x00d40107, 0x18c0001b,
            0x318c0300, 0x00540840, 0x58c4001b, 0x718c0300, 0x20200087, 0x19c78008, 0x319c7b00,
            0x0040008b, 0x19c78000, 0xb01c5f00, 0x40600003, 0x18c00000, 0x318c0300, 0x00000003,
            0x18c00000, 0x318c0301, 0x00000003, 0x18c00000, 0x318c0300,
        ];
        for pairs in [0u32, 1, 3] {
            let mut rest = vec![0x0001_u32, 0x2000_4000_u32];
            for i in 0..(pairs * 2) {
                rest.push(0x9000 + i);
            }
            let arg0 = (0xBEEF_u32 << 16) | (pairs << 3);
            assert_ampere_parity(
                "slot_3d",
                MacroHleFunctionName::AmpereComputeUploadInlineUbo,
                SLOT_3D,
                &[(0x20, 11), (0x21, 22), (0x22, 33)],
                arg0,
                &rest,
                |a0, f, sh, st| {
                    let mut words = Vec::new();
                    let dst = ampere_compute_upload_inline_ubo_core(
                        a0,
                        f,
                        sh,
                        |off, val| st.write(off, val),
                        &mut words,
                    );
                    assert_eq!(dst, 0x0001_2000_4000);
                    for w in words {
                        st.write(0x01B4, w);
                    }
                },
            );
        }

        // slot=0x3b: AmpereDispatchInlineQmd (with and without the dispatch enabled)
        const SLOT_3B: &[u32] = &[
            0x00000003, 0x18c0000b, 0x3191fb00, 0x00000087, 0x190f8008, 0x31917b00, 0x0078431f,
            0x18c00008, 0xb1907b00, 0x40600003, 0x18c00000, 0x31810066, 0x40600003, 0x18c00000,
            0x318c0300, 0x40600003, 0x18c00000, 0x318c0300, 0x40600003, 0x18c00000, 0x318c0300,
            0x40600003, 0x18c00000, 0x318c0300, 0x40600003, 0x18c00000, 0x318c0300, 0x20200003,
            0x01c00000, 0x302c0300, 0x30200003, 0x18c00000, 0x300c0300, 0x40600003, 0x18c00000,
            0x318c0300, 0x40600003, 0x18c00000, 0x318c0300, 0x40600003, 0x18c00000, 0x318c0300,
            0x40600003, 0x18c00000, 0x318c0300, 0x40600003, 0x18c00000, 0x318c0300, 0x40600003,
            0x18c00000, 0x318c0300, 0x20200093, 0x19c78008, 0xf19c7b00, 0x2020009b, 0x19c78009,
            0x719c7b00, 0x40600003, 0x18c00000, 0x318c0300, 0x40600003, 0x18c00000, 0x318c0300,
            0x40600003, 0x18c00000, 0x318c0300, 0x40600003, 0x18c00000, 0x318c0300, 0x40600003,
            0x18c00000, 0x318c0300, 0x40600003, 0x18c00000, 0x318c0300, 0x40600003, 0x18c00000,
            0x318c0300, 0x40600003, 0x18c00000, 0x318c0300, 0x40600003, 0x18c00000, 0x318c0300,
            0x40600003, 0x18c00000, 0x318c0300, 0x40600003, 0x18c00000, 0x318c0300, 0x40600003,
            0x18c00000, 0x318c0300, 0x50600003, 0x18c00000, 0x318c0300, 0x50a00003, 0x18c00000,
            0x318c0300, 0x50a00003, 0x18c00000, 0x318c0301, 0x40600003, 0x18c00000, 0x318c0300,
        ];
        let dispatch_args: Vec<u32> = (0..52).map(|i| 0xA000_0000 + i).collect();
        for enable in [0u32, 1, u32::MAX] {
            // Missing arguments read as zero.
            for args in [&dispatch_args[..], &dispatch_args[..20]] {
                assert_ampere_parity(
                    "slot_3b",
                    MacroHleFunctionName::AmpereDispatchInlineQmd,
                    SLOT_3B,
                    &[
                        (0x20, 11),
                        (0x21, 22),
                        (0x22, 33),
                        (0x23, 44),
                        (0x24, 55),
                        (0x25, 66),
                        (0x26, 77),
                        (0x2C, enable),
                    ],
                    0x1234_5678,
                    args,
                    |a0, f, sh, st| {
                        let registers = ampere_dispatch_inline_qmd_core(a0, f, sh);
                        for (offset, value) in
                            (INLINE_QMD_REGISTERS_START..).step_by(4).zip(registers)
                        {
                            st.write(offset, value);
                        }
                        assert!(f.is_empty(), "all arguments are consumed");
                    },
                );
            }
        }

        // slot=0x25 & slot=0x26 hash verification
        const SLOT_25: &[u32] = &[
            0x4c744d77, 0x18c00161, 0xb18c0301, 0x8a600003, 0x18c00161, 0x718c0300,
        ];
        const SLOT_26: &[u32] = &[
            0x00000003, 0x1d100000, 0x31c18300, 0x00940003, 0x18c000d7, 0x71c08300, 0x0c74638f,
            0x18c00143, 0xb1c00300, 0x20c01913, 0x00c00001, 0x301c5f00, 0x2c340d7b, 0x02c00161,
            0xb03c0300, 0x01140003, 0x18c00161, 0x718c0300, 0x00000007, 0x18c01a10, 0x3431c300,
            0x0d14638f, 0x18c00143, 0xb18c0301, 0x60a00003, 0x18c00191, 0x318c0300,
        ];
        let caps = Capabilities::default();
        assert_eq!(
            try_get_ampere_macro_hle_function(&words_to_i32(SLOT_25), &caps),
            Some(MacroHleFunctionName::AmpereDrawArrays)
        );
        assert_eq!(
            try_get_ampere_macro_hle_function(&words_to_i32(SLOT_26), &caps),
            Some(MacroHleFunctionName::DrawArraysInstanced)
        );
    }
}
