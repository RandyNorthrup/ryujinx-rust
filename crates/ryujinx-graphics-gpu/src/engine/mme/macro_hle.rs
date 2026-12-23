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

use super::{FifoWord, MacroHleFunctionName};
use crate::engine::threed::IndirectDrawType;
use crate::engine::threed::ThreeDClass;
use crate::engine::threed::state_updater::StateUpdaterDeps;
use crate::memory::PTE_UNMAPPED;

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

/// Executes a matched HLE macro function directly against the 3D engine and
/// channel dependencies.
pub fn execute<R: Renderer + 'static>(
    function_name: MacroHleFunctionName,
    arg0: i32,
    fifo: &mut VecDeque<FifoWord>,
    threed: &mut ThreeDClass<R>,
    deps: &mut StateUpdaterDeps<'_, R>,
) where
    R::Program: 'static,
{
    match function_name {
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
        MacroHleFunctionName::NoOp | MacroHleFunctionName::SetComputeIndirectGrid => {}
        MacroHleFunctionName::None => {}
    }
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
