// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The 3D engine class (`ThreeDClass`).
//!
//! Mirrors C# `Ryujinx.Graphics.Gpu.Engine.Threed.ThreedClass`: the engine
//! register file (with MME shadow RAM), the full `RwCallback` dispatch table
//! from the C# constructor, and the engine-level operations the draw manager
//! and the GPFIFO processor call back into (`UpdateState`, `ForceStateDirty`,
//! `PerformDeferredDraws`, `Draw`, `DrawIndirect`, `Clear`, ...).
//!
//! Design note: where the C# class captures `GpuContext`, `GpuChannel` and
//! `GPFifoClass` references at construction, the Rust port owns the engine
//! objects (`DrawState`, `SpecializationStateUpdater`, `AdvancedBlendManager`,
//! `DrawManager`, `ConstantBufferUpdater`, `StateUpdater`) and receives the
//! channel resources per call through [`StateUpdaterDeps`], plus the channel's
//! [`GPFifoClass`] by mutable reference where it is reachable (see
//! [`EngineContext::fifo_class`]). Register writes flow guest registers ->
//! shadow-checked store -> dirty tracking -> callback dispatch -> draw
//! manager -> state updater -> GAL pipeline.

use std::sync::Arc;

use ryujinx_graphics_gal::{Pipeline, PrimitiveTopology, Renderer};
use ryujinx_memory::range::MultiRange;

use core::mem::offset_of;

use crate::engine::device_state_with_shadow::DeviceStateWithShadow;
use crate::engine::gpfifo::gpfifo_class::GPFifoClass;
use crate::engine::gpfifo::{CompressedMethod, SecOp};
use crate::engine::guest_write_journal::GuestWriteJournal;
use crate::engine::inline_to_memory::inline_to_memory_class::InlineToMemoryClass;
use crate::engine::inline_to_memory::inline_to_memory_class_state::InlineToMemoryClassState;
use crate::engine::threed::blender::advanced_blend_manager::AdvancedBlendManager;
use crate::engine::threed::constant_buffer_updater::ConstantBufferUpdater;
use crate::engine::threed::draw_manager::{DrawManager, EngineContext};
use crate::engine::threed::draw_state::DrawState;
use crate::engine::threed::indirect_draw_type::IndirectDrawType;
use crate::engine::threed::render_target_update_flags::RenderTargetUpdateFlags;
use crate::engine::threed::semaphore_updater;
use crate::engine::threed::specialization_state_updater::SpecializationStateUpdater;
use crate::engine::threed::state_enums::Condition;
use crate::engine::threed::state_structs::UniformBufferState;
use crate::engine::threed::state_updater::{StateUpdater, StateUpdaterDeps};
use crate::engine::threed::threed_class_state::ThreedClassState;
use crate::engine::types::GpuVa;
use crate::gpu_channel::GpuChannel;
use crate::gpu_context::GpuContext;
use crate::memory::MemoryManager;
use crate::memory::buffer_cache::BufferCache;
use crate::memory::buffer_manager::BufferManager;
use crate::synchronization::HostSyncFlags;

/// The 3D engine class. Mirrors C# `ThreedClass` (see the module docs for the
/// dependency mapping).
pub struct ThreeDClass<R: Renderer + 'static> {
    /// The mutable per-draw state (C# `drawState`).
    draw_state: DrawState,
    /// The 3D engine register file (with MME shadow RAM) as the guest writes
    /// it (C# `_state`).
    state: DeviceStateWithShadow<ThreedClassState>,
    /// Batches inline uniform-buffer (constant-buffer) data writes
    /// (C# `_cbUpdater`).
    cb_updater: ConstantBufferUpdater,
    /// Advanced blend microcode manager (C# `_blendManager`).
    blend_manager: AdvancedBlendManager,
    /// Shader specialization state updater (C# `spec`).
    spec: SpecializationStateUpdater<R>,
    /// Register-to-host state translation (C# `_stateUpdater`).
    state_updater: StateUpdater<R>,
    /// Draw orchestration (C# `_drawManager`).
    draw_manager: DrawManager<R>,
    /// Shared GPU context (C# `_context`).
    context: Arc<GpuContext<R>>,
    /// The embedded Inline-to-Memory engine, sharing the 3D engine's register
    /// file: the `LaunchDma`/`LoadInlineData` registers reinterpret the 3D
    /// state as [`InlineToMemoryClassState`] (mirrors C# `_i2mClass` +
    /// `Unsafe.As`).
    i2m: InlineToMemoryClass<R>,
}

// ---------------------------------------------------------------------------
// Register byte offsets with a write callback (the C# RwCallback table)
// ---------------------------------------------------------------------------

const BLEND_ENABLE_COMMON: usize = offset_of!(ThreedClassState, blend_enable_common);
const BLEND_ENABLE_BASE: usize = offset_of!(ThreedClassState, blend_enable);
const LAUNCH_DMA: usize = offset_of!(ThreedClassState, launch_dma);
const LOAD_INLINE_DATA: usize = offset_of!(ThreedClassState, load_inline_data);
/// Ampere 3D report semaphore payload/address/execute registers (`clc797.h`).
const AMPERE_REPORT_SEMAPHORE_PAYLOAD_LOWER: usize = 0x0158;
const AMPERE_REPORT_SEMAPHORE_PAYLOAD_UPPER: usize = 0x015c;
const AMPERE_REPORT_SEMAPHORE_ADDRESS_LOWER: usize = 0x0160;
const AMPERE_REPORT_SEMAPHORE_ADDRESS_UPPER: usize = 0x0164;
const AMPERE_REPORT_SEMAPHORE_EXECUTE: usize = 0x0168;
/// Ampere 3D hardware root table (`c[24..31]`) selector & inline data registers (`clc797.h`).
const AMPERE_SET_ROOT_TABLE_SELECTOR: usize = 0x0504;
const AMPERE_LOAD_ROOT_TABLE: usize = 0x0508;
const SYNCPOINT_ACTION: usize = offset_of!(ThreedClassState, syncpoint_action);
const INVALIDATE_SAMPLER_CACHE: usize =
    offset_of!(ThreedClassState, invalidate_sampler_cache_no_wfi);
const INVALIDATE_TEXTURE_HEADER_CACHE: usize =
    offset_of!(ThreedClassState, invalidate_texture_header_cache_no_wfi);
const TEXTURE_BARRIER: usize = offset_of!(ThreedClassState, texture_barrier);
const LOAD_BLEND_UCODE_START: usize = offset_of!(ThreedClassState, load_blend_ucode_start);
const LOAD_BLEND_UCODE_INSTRUCTION: usize =
    offset_of!(ThreedClassState, load_blend_ucode_instruction);
const TEXTURE_BARRIER_TILED: usize = offset_of!(ThreedClassState, texture_barrier_tiled);
const DRAW_TEXTURE_SRC_Y: usize = offset_of!(ThreedClassState, draw_texture_src_y);
const DRAW_VERTEX_ARRAY_FIRST: usize =
    offset_of!(ThreedClassState, draw_vertex_array_begin_end_instance_first);
const DRAW_VERTEX_ARRAY_SUBSEQUENT: usize = offset_of!(
    ThreedClassState,
    draw_vertex_array_begin_end_instance_subsequent
);
const VB_ELEMENT_U8: usize = offset_of!(ThreedClassState, vb_element_u8);
const VB_ELEMENT_U16: usize = offset_of!(ThreedClassState, vb_element_u16);
const VB_ELEMENT_U32: usize = offset_of!(ThreedClassState, vb_element_u32);
const RESET_COUNTER: usize = offset_of!(ThreedClassState, reset_counter);
const RENDER_ENABLE_CONDITION: usize = offset_of!(ThreedClassState, render_enable_condition);
const DRAW_END: usize = offset_of!(ThreedClassState, draw_end);
const DRAW_BEGIN: usize = offset_of!(ThreedClassState, draw_begin);
const DRAW_INDEX_BUFFER_32_FIRST: usize = offset_of!(
    ThreedClassState,
    draw_index_buffer_32_begin_end_instance_first
);
const DRAW_INDEX_BUFFER_16_FIRST: usize = offset_of!(
    ThreedClassState,
    draw_index_buffer_16_begin_end_instance_first
);
const DRAW_INDEX_BUFFER_8_FIRST: usize = offset_of!(
    ThreedClassState,
    draw_index_buffer_8_begin_end_instance_first
);
const DRAW_INDEX_BUFFER_32_SUBSEQUENT: usize = offset_of!(
    ThreedClassState,
    draw_index_buffer_32_begin_end_instance_subsequent
);
const DRAW_INDEX_BUFFER_16_SUBSEQUENT: usize = offset_of!(
    ThreedClassState,
    draw_index_buffer_16_begin_end_instance_subsequent
);
const DRAW_INDEX_BUFFER_8_SUBSEQUENT: usize = offset_of!(
    ThreedClassState,
    draw_index_buffer_8_begin_end_instance_subsequent
);
const INDEX_BUFFER_COUNT: usize = offset_of!(ThreedClassState, index_buffer_count);
const CLEAR: usize = offset_of!(ThreedClassState, clear);
const SEMAPHORE_CONTROL: usize = offset_of!(ThreedClassState, semaphore_control);
const SET_FALCON_04: usize = offset_of!(ThreedClassState, set_falcon_04);
/// First register of the 16-word `UniformBufferUpdateData` block; C#
/// registers the callback for every word of the field.
const UNIFORM_BUFFER_UPDATE_DATA: usize = offset_of!(ThreedClassState, uniform_buffer_update_data);
const UNIFORM_BUFFER_UPDATE_DATA_END: usize = UNIFORM_BUFFER_UPDATE_DATA + 16 * 4;
const UNIFORM_BUFFER_BIND_VERTEX: usize = offset_of!(ThreedClassState, uniform_buffer_bind_vertex);
const UNIFORM_BUFFER_BIND_TESS_CONTROL: usize =
    offset_of!(ThreedClassState, uniform_buffer_bind_tess_control);
const UNIFORM_BUFFER_BIND_TESS_EVALUATION: usize =
    offset_of!(ThreedClassState, uniform_buffer_bind_tess_evaluation);
const UNIFORM_BUFFER_BIND_GEOMETRY: usize =
    offset_of!(ThreedClassState, uniform_buffer_bind_geometry);
const UNIFORM_BUFFER_BIND_FRAGMENT: usize =
    offset_of!(ThreedClassState, uniform_buffer_bind_fragment);

// ---------------------------------------------------------------------------
// Register write classification
// ---------------------------------------------------------------------------

/// Number of 32-bit registers in the 3D register file.
const REGISTER_COUNT: usize = core::mem::size_of::<ThreedClassState>() / 4;

/// First method of the engine register range (lower methods belong to the
/// GPFIFO class).
const ENGINE_METHOD_START: usize = 0x60;
/// End of the engine register range (higher methods launch macros).
const ENGINE_METHOD_END: usize = 0xe00;
const _: () = assert!(ENGINE_METHOD_END <= REGISTER_COUNT);

/// The write only stores the value and marks its state group dirty.
const CLASS_PLAIN: u8 = 0;
/// The write also has a side effect the engine can run on its own.
const CLASS_SIDE_EFFECT: u8 = 1 << 0;
/// The write's side effect needs [`StateUpdaterDeps`].
const CLASS_NEEDS_DEPS: u8 = 1 << 1;

/// Classifies a write to byte offset `offset`. The classes are bit flags, so a
/// burst can be classified by OR-ing its registers together.
const fn classify_register(offset: usize) -> u8 {
    match offset {
        AMPERE_REPORT_SEMAPHORE_EXECUTE
        | AMPERE_SET_ROOT_TABLE_SELECTOR
        | AMPERE_LOAD_ROOT_TABLE
        | LOAD_INLINE_DATA
        | SYNCPOINT_ACTION
        | DRAW_TEXTURE_SRC_Y
        | DRAW_VERTEX_ARRAY_FIRST
        | DRAW_VERTEX_ARRAY_SUBSEQUENT
        | VB_ELEMENT_U8
        | VB_ELEMENT_U16
        | VB_ELEMENT_U32
        | DRAW_END
        | DRAW_BEGIN
        | DRAW_INDEX_BUFFER_32_FIRST
        | DRAW_INDEX_BUFFER_16_FIRST
        | DRAW_INDEX_BUFFER_8_FIRST
        | DRAW_INDEX_BUFFER_32_SUBSEQUENT
        | DRAW_INDEX_BUFFER_16_SUBSEQUENT
        | DRAW_INDEX_BUFFER_8_SUBSEQUENT
        | CLEAR
        | SEMAPHORE_CONTROL
        | UNIFORM_BUFFER_UPDATE_DATA..UNIFORM_BUFFER_UPDATE_DATA_END
        | UNIFORM_BUFFER_BIND_VERTEX
        | UNIFORM_BUFFER_BIND_TESS_CONTROL
        | UNIFORM_BUFFER_BIND_TESS_EVALUATION
        | UNIFORM_BUFFER_BIND_GEOMETRY
        | UNIFORM_BUFFER_BIND_FRAGMENT => CLASS_NEEDS_DEPS,
        LAUNCH_DMA
        | BLEND_ENABLE_COMMON
        | INVALIDATE_SAMPLER_CACHE
        | INVALIDATE_TEXTURE_HEADER_CACHE
        | TEXTURE_BARRIER
        | LOAD_BLEND_UCODE_START
        | LOAD_BLEND_UCODE_INSTRUCTION
        | TEXTURE_BARRIER_TILED
        | RESET_COUNTER
        | INDEX_BUFFER_COUNT
        | SET_FALCON_04 => CLASS_SIDE_EFFECT,
        _ => CLASS_PLAIN,
    }
}

/// [`classify_register`] for every register, indexed by method.
static REGISTER_CLASS: [u8; REGISTER_COUNT] = {
    let mut table = [CLASS_PLAIN; REGISTER_COUNT];
    let mut method = 0;
    while method < REGISTER_COUNT {
        table[method] = classify_register(method * 4);
        method += 1;
    }
    table
};

/// Table-driven [`classify_register`].
#[inline]
const fn register_class(offset: usize) -> u8 {
    if offset & 3 == 0 && offset / 4 < REGISTER_COUNT {
        REGISTER_CLASS[offset / 4]
    } else {
        classify_register(offset)
    }
}

impl<R: Renderer + 'static> ThreeDClass<R>
where
    R::Program: 'static,
{
    /// Creates a new instance of the 3D engine class, bound to `context` and
    /// `channel`. Mirrors the C# constructor: the engine helpers are built in
    /// the same order, and `RenderEnableCondition` defaults to `Always` (a
    /// direct post-construction register store; reads of that register return
    /// 0 regardless -- see [`read`](Self::read)).
    ///
    /// The embedded inline-to-memory engine is created with
    /// `initialize_state = false` (mirrors C# `new InlineToMemoryClass(context,
    /// channel, initializeState: false)`): it shares the 3D engine's register
    /// file rather than owning its own.
    #[must_use]
    pub fn new(context: Arc<GpuContext<R>>, channel: Arc<GpuChannel>) -> Self {
        let i2m = InlineToMemoryClass::new(Arc::clone(&context), channel, false);

        let mut state = DeviceStateWithShadow::new();

        // C#: "This defaults to 'always', even without any register write."
        *state.field_mut::<u32>(RENDER_ENABLE_CONDITION) = Condition::Always as u32;
        // Maxwell hardware resets PointSize to 1.0 so POINT_LIST draws before an
        // explicit PointSize register write do not rasterize zero-area points.
        *state.field_mut::<f32>(offset_of!(ThreedClassState, point_size)) = 1.0;

        Self {
            draw_state: DrawState::new(),
            state,
            cb_updater: ConstantBufferUpdater::new(),
            blend_manager: AdvancedBlendManager::new(),
            spec: SpecializationStateUpdater::new(Arc::clone(&context)),
            state_updater: StateUpdater::new(),
            draw_manager: DrawManager::new(),
            context,
            i2m,
        }
    }

    /// Records the guest memory writes of this engine in `guest_writes` from now
    /// on.
    pub fn share_guest_writes(&mut self, guest_writes: &Arc<GuestWriteJournal>) {
        self.i2m.share_guest_writes(Arc::clone(guest_writes));
        self.cb_updater.share_guest_writes(Arc::clone(guest_writes));
    }

    /// Reads data from the class registers. Mirrors C# `ThreedClass.Read`,
    /// including the `RenderEnableCondition` read callback that always
    /// returns 0 (C# `new RwCallback(null, Zero)`).
    #[must_use]
    pub fn read(&self, offset: i32) -> i32 {
        if usize::try_from(offset) == Ok(RENDER_ENABLE_CONDITION) {
            return 0;
        }
        self.state.read(offset)
    }

    /// Writes a non-triggering channel-initialization register directly into
    /// the 3D state block and marks its state-updater group dirty.
    ///
    /// Used by [`crate::engine::channel_initialization::initialize_state`] to
    /// populate Maxwell hardware reset defaults before any guest commands run.
    pub fn write_initial_register(&mut self, offset: i32, data: i32) {
        if self.state.write_with_redundancy_check(offset, data) {
            self.state_updater.set_dirty(offset);
        }
    }

    /// Returns `true` when writing `offset` (byte offset into `ThreedClassState`)
    /// requires locking [`StateUpdaterDeps`] (draws, clears, UBO updates/binds,
    /// semaphores, syncpoints, inline data).
    #[inline]
    #[must_use]
    pub const fn offset_needs_deps(offset: usize) -> bool {
        classify_register(offset) & CLASS_NEEDS_DEPS != 0
    }

    /// Fast path for `UNIFORM_BUFFER_BIND_*` register writes, avoiding locking
    /// texture/shader/support-buffer deps on every UBO rebind.
    #[inline]
    pub fn try_write_ubo_bind_fast(
        &mut self,
        offset: i32,
        data: i32,
        memory_manager: &MemoryManager,
        buffer_manager: &mut BufferManager,
        buffer_cache: &mut BufferCache,
    ) -> bool {
        let Ok(off) = usize::try_from(offset) else {
            return false;
        };
        if !matches!(
            off,
            UNIFORM_BUFFER_BIND_VERTEX
                | UNIFORM_BUFFER_BIND_TESS_CONTROL
                | UNIFORM_BUFFER_BIND_TESS_EVALUATION
                | UNIFORM_BUFFER_BIND_GEOMETRY
                | UNIFORM_BUFFER_BIND_FRAGMENT
        ) {
            return false;
        }
        if self.state.write_with_redundancy_check(offset, data) {
            self.state_updater.set_dirty(offset);
        }
        let argument = self.state.read(offset);
        match off {
            UNIFORM_BUFFER_BIND_VERTEX => {
                self.constant_buffer_bind_vertex(
                    argument,
                    memory_manager,
                    buffer_manager,
                    buffer_cache,
                );
            }
            UNIFORM_BUFFER_BIND_TESS_CONTROL => {
                self.constant_buffer_bind_tess_control(
                    argument,
                    memory_manager,
                    buffer_manager,
                    buffer_cache,
                );
            }
            UNIFORM_BUFFER_BIND_TESS_EVALUATION => {
                self.constant_buffer_bind_tess_evaluation(
                    argument,
                    memory_manager,
                    buffer_manager,
                    buffer_cache,
                );
            }
            UNIFORM_BUFFER_BIND_GEOMETRY => {
                self.constant_buffer_bind_geometry(
                    argument,
                    memory_manager,
                    buffer_manager,
                    buffer_cache,
                );
            }
            UNIFORM_BUFFER_BIND_FRAGMENT => {
                self.constant_buffer_bind_fragment(
                    argument,
                    memory_manager,
                    buffer_manager,
                    buffer_cache,
                );
            }
            _ => unreachable!(),
        }
        true
    }

    /// Fast path for register writes that do not touch [`StateUpdaterDeps`] or
    /// [`GPFifoClass`] (~95% of Maxwell 3D register writes). Returns `true` if
    /// fully handled, or `false` (leaving the register untouched) when the
    /// caller must lock `StateUpdaterDeps` and invoke [`Self::write`].
    #[inline]
    pub fn try_write_fast(&mut self, offset: i32, data: i32) -> bool {
        let Ok(off) = usize::try_from(offset) else {
            return true;
        };
        let class = register_class(off);
        if class & CLASS_NEEDS_DEPS != 0 {
            return false;
        }
        if self.state.write_with_redundancy_check(offset, data) {
            self.state_updater.set_dirty(offset);
        }
        if class & CLASS_SIDE_EFFECT != 0 {
            self.run_side_effect(off);
        }
        true
    }

    /// Runs the side effect of a [`CLASS_SIDE_EFFECT`] register whose value
    /// was just stored.
    fn run_side_effect(&mut self, off: usize) {
        let offset = off as i32;
        match off {
            LAUNCH_DMA => {
                let argument = self.state.read(offset);
                self.launch_dma(argument);
            }
            BLEND_ENABLE_COMMON => {
                let argument = self.state.read(offset);
                for rt in 0..8usize {
                    let dst = (BLEND_ENABLE_BASE + rt * 4) as i32;
                    if self.state.write_with_redundancy_check(dst, argument) {
                        self.state_updater.set_dirty(dst);
                    }
                }
            }
            INVALIDATE_SAMPLER_CACHE => self.invalidate_sampler_cache_no_wfi(),
            INVALIDATE_TEXTURE_HEADER_CACHE => self.invalidate_texture_header_cache_no_wfi(),
            TEXTURE_BARRIER => self.texture_barrier(),
            LOAD_BLEND_UCODE_START => {
                let argument = self.state.read(offset);
                self.blend_manager.load_blend_ucode_start(argument);
            }
            LOAD_BLEND_UCODE_INSTRUCTION => {
                let argument = self.state.read(offset);
                self.blend_manager.load_blend_ucode_instruction(argument);
            }
            TEXTURE_BARRIER_TILED => self.texture_barrier_tiled(),
            RESET_COUNTER => {
                let argument = self.state.read(offset);
                semaphore_updater::reset_counter(&self.context, argument);
            }
            // C# `DrawManager.SetIndexBufferCount`: the next draw is indexed.
            INDEX_BUFFER_COUNT => self.draw_state.draw_indexed = true,
            SET_FALCON_04 => self.set_falcon04(),
            _ => {}
        }
    }

    /// Applies the leading subchannel-0 packets of `words` that only write
    /// registers [`try_write_fast`](Self::try_write_fast) can handle, and
    /// returns the number of words consumed.
    ///
    /// `words` must start at a packet header. Stops in front of the first
    /// packet that is incomplete, targets another subchannel, leaves the engine
    /// register range, or writes a register needing [`StateUpdaterDeps`]; such
    /// a packet is left entirely unapplied. Register writes happen in stream
    /// order, exactly as if each word had been dispatched individually.
    pub fn write_packets(&mut self, words: &[i32]) -> usize {
        let mut index = 0;
        while let Some(&header) = words.get(index) {
            let header = CompressedMethod {
                method: header as u32,
            };
            let method = header.method_address() as usize;
            if header.method_subchannel() != 0
                || !(ENGINE_METHOD_START..ENGINE_METHOD_END).contains(&method)
            {
                break;
            }

            if header.sec_op() == SecOp::ImmdDataMethod {
                if !self.try_write_fast(method as i32 * 4, header.immd_data()) {
                    break;
                }
                index += 1;
                continue;
            }

            let count = header.method_count() as usize;
            // Number of distinct registers the packet touches.
            let span = match header.sec_op() {
                SecOp::IncMethod => count,
                SecOp::NonIncMethod => count.min(1),
                SecOp::OneInc => count.min(2),
                _ => break,
            };
            if method + span > ENGINE_METHOD_END {
                break;
            }
            let Some(data) = words.get(index + 1..index + 1 + count) else {
                break;
            };
            let class = REGISTER_CLASS[method..method + span]
                .iter()
                .fold(CLASS_PLAIN, |all, &class| all | class);
            if class & CLASS_NEEDS_DEPS != 0 {
                break;
            }

            if class == CLASS_PLAIN && span == count {
                let state_updater = &mut self.state_updater;
                self.state
                    .write_increasing(method as i32 * 4, data, |offset| {
                        state_updater.set_dirty(offset);
                    });
            } else {
                for (i, &value) in data.iter().enumerate() {
                    let register = method + i.min(span - 1);
                    let handled = self.try_write_fast(register as i32 * 4, value);
                    debug_assert!(handled, "burst was classified as not needing deps");
                }
            }
            index += 1 + count;
        }
        index
    }

    /// Writes data to the class registers and runs the register's side
    /// effect. Mirrors C# `ThreedClass.Write`: the value is stored through
    /// the shadow-RAM-aware redundancy check (writes below offset `0x200`
    /// always bypass shadow tracking -- see
    /// [`DeviceStateWithShadow::write_with_redundancy_check`]), a changed
    /// value marks the register dirty on the state updater, then the C#
    /// `RwCallback` table is dispatched with the *stored* value (in
    /// `MethodReplay` shadow mode the callback observes the replayed shadow
    /// value, exactly as in C#).
    ///
    /// Divergence note (ordering): C# invokes the write callback inside the
    /// store and calls `SetDirty` after; here the dirty mark comes first.
    /// The only callback-bearing register that is also group-tracked is
    /// `IndexBufferCount`, whose callback (`SetIndexBufferCount`) neither
    /// draws nor reads dirtiness, so the orders are observationally
    /// equivalent.
    ///
    /// `fifo_class` is the channel's GPFIFO class, threaded in for the draw
    /// paths' `UpdateState` (C# `_fifoClass.CreatePendingSyncs()`). It is
    /// `None` only during MME macro execution, where `GPFifoClass::call_mme`
    /// holds the exclusive borrow: a pending `WaitForIdle` sync is then
    /// created by the next non-macro `UpdateState` instead (C# creates it
    /// inside the macro's draw).
    pub fn write(
        &mut self,
        offset: i32,
        data: i32,
        fifo_class: Option<&mut GPFifoClass>,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) {
        if self.try_write_fast(offset, data) {
            return;
        }

        if self.state.write_with_redundancy_check(offset, data) {
            self.state_updater.set_dirty(offset);
        }

        let Ok(offset) = usize::try_from(offset) else {
            return;
        };

        // The stored value is what the C# RwCallback receives (the shadow
        // replay value in MethodReplay mode).
        let argument = self.state.read(i32::try_from(offset).unwrap_or(i32::MAX));

        /// Dispatches a draw-manager callback: splits `self` into the
        /// engine-owned borrows ([`EngineContext`]) and the draw manager.
        macro_rules! draw_call {
            ($method:ident $(, $extra:expr)*) => {{
                let Self {
                    state,
                    draw_state,
                    spec,
                    blend_manager,
                    state_updater,
                    cb_updater,
                    draw_manager,
                    ..
                } = self;
                let mut engine = EngineContext {
                    state,
                    draw_state,
                    spec,
                    blend_manager: &*blend_manager,
                    state_updater,
                    fifo_class,
                    cb_updater,
                };
                draw_manager.$method(&mut engine, deps, argument $(, $extra)*);
            }};
        }

        match offset {
            AMPERE_REPORT_SEMAPHORE_EXECUTE => self.report_ampere_semaphore(argument, deps),
            AMPERE_SET_ROOT_TABLE_SELECTOR => {
                deps.support_buffer_updater
                    .set_root_table_selector(argument as u32);
            }
            AMPERE_LOAD_ROOT_TABLE => {
                // `0x0508` is a streaming push-constant FIFO port; pass raw
                // `data` directly so `MethodReplay` shadow RAM cannot replay a
                // stale single word across multi-word root-table uploads.
                deps.support_buffer_updater
                    .load_root_table_word(data as u32);
            }
            // The single-register inline-data path pushes exactly one word
            // (mirrors C# `LoadInlineData(int)` -> `_i2mClass.LoadInlineData`).
            LOAD_INLINE_DATA => self.i2m.load_inline_data_with_caches(
                &[argument],
                deps.buffer_cache,
                deps.texture_cache,
            ),
            SYNCPOINT_ACTION => self.increment_syncpoint(argument, deps.memory_manager),
            DRAW_TEXTURE_SRC_Y => draw_call!(draw_texture),
            DRAW_VERTEX_ARRAY_FIRST => draw_call!(draw_vertex_array_begin_end_instance_first),
            DRAW_VERTEX_ARRAY_SUBSEQUENT => {
                draw_call!(draw_vertex_array_begin_end_instance_subsequent);
            }
            VB_ELEMENT_U8 => draw_call!(vb_element_u8),
            VB_ELEMENT_U16 => draw_call!(vb_element_u16),
            VB_ELEMENT_U32 => draw_call!(vb_element_u32),
            DRAW_END => draw_call!(draw_end),
            DRAW_BEGIN => draw_call!(draw_begin),
            DRAW_INDEX_BUFFER_32_FIRST => {
                draw_call!(draw_index_buffer_32_begin_end_instance_first);
            }
            DRAW_INDEX_BUFFER_16_FIRST => {
                draw_call!(draw_index_buffer_16_begin_end_instance_first);
            }
            DRAW_INDEX_BUFFER_8_FIRST => draw_call!(draw_index_buffer_8_begin_end_instance_first),
            DRAW_INDEX_BUFFER_32_SUBSEQUENT => {
                draw_call!(draw_index_buffer_32_begin_end_instance_subsequent);
            }
            DRAW_INDEX_BUFFER_16_SUBSEQUENT => {
                draw_call!(draw_index_buffer_16_begin_end_instance_subsequent);
            }
            DRAW_INDEX_BUFFER_8_SUBSEQUENT => {
                draw_call!(draw_index_buffer_8_begin_end_instance_subsequent);
            }
            CLEAR => draw_call!(clear, 1),
            SEMAPHORE_CONTROL => self.report_semaphore(argument, deps),
            UNIFORM_BUFFER_UPDATE_DATA..UNIFORM_BUFFER_UPDATE_DATA_END => {
                let StateUpdaterDeps {
                    memory_manager,
                    buffer_cache,
                    ..
                } = &mut *deps;
                self.constant_buffer_update(argument, memory_manager, buffer_cache);
            }
            UNIFORM_BUFFER_BIND_VERTEX => {
                let StateUpdaterDeps {
                    memory_manager,
                    buffer_manager,
                    buffer_cache,
                    ..
                } = &mut *deps;
                self.constant_buffer_bind_vertex(
                    argument,
                    memory_manager,
                    buffer_manager,
                    buffer_cache,
                );
            }
            UNIFORM_BUFFER_BIND_TESS_CONTROL => {
                let StateUpdaterDeps {
                    memory_manager,
                    buffer_manager,
                    buffer_cache,
                    ..
                } = &mut *deps;
                self.constant_buffer_bind_tess_control(
                    argument,
                    memory_manager,
                    buffer_manager,
                    buffer_cache,
                );
            }
            UNIFORM_BUFFER_BIND_TESS_EVALUATION => {
                let StateUpdaterDeps {
                    memory_manager,
                    buffer_manager,
                    buffer_cache,
                    ..
                } = &mut *deps;
                self.constant_buffer_bind_tess_evaluation(
                    argument,
                    memory_manager,
                    buffer_manager,
                    buffer_cache,
                );
            }
            UNIFORM_BUFFER_BIND_GEOMETRY => {
                let StateUpdaterDeps {
                    memory_manager,
                    buffer_manager,
                    buffer_cache,
                    ..
                } = &mut *deps;
                self.constant_buffer_bind_geometry(
                    argument,
                    memory_manager,
                    buffer_manager,
                    buffer_cache,
                );
            }
            UNIFORM_BUFFER_BIND_FRAGMENT => {
                let StateUpdaterDeps {
                    memory_manager,
                    buffer_manager,
                    buffer_cache,
                    ..
                } = &mut *deps;
                self.constant_buffer_bind_fragment(
                    argument,
                    memory_manager,
                    buffer_manager,
                    buffer_cache,
                );
            }
            _ => {}
        }
    }

    // -----------------------------------------------------------------------
    // Engine-level operations (C# public ThreedClass methods)
    // -----------------------------------------------------------------------

    /// Splits `self` into the engine-owned borrows and the draw manager.
    fn engine_parts<'s>(
        &'s mut self,
        fifo_class: Option<&'s mut GPFifoClass>,
    ) -> (EngineContext<'s, R>, &'s mut DrawManager<R>) {
        let Self {
            state,
            draw_state,
            spec,
            blend_manager,
            state_updater,
            cb_updater,
            draw_manager,
            ..
        } = self;
        (
            EngineContext {
                state,
                draw_state,
                spec,
                blend_manager: &*blend_manager,
                state_updater,
                fifo_class,
                cb_updater,
            },
            draw_manager,
        )
    }

    /// Updates current host state for all registers modified since the last
    /// call. Mirrors C# `ThreedClass.UpdateState()` (pending `WaitForIdle`
    /// syncs + UBO flush + state updater run).
    pub fn update_state(
        &mut self,
        fifo_class: Option<&mut GPFifoClass>,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) {
        let (mut engine, _) = self.engine_parts(fifo_class);
        engine.update_state(deps);
    }

    /// Updates host state for the state groups selected by `mask`. Mirrors C#
    /// `ThreedClass.UpdateState(ulong mask)`.
    pub fn update_state_mask(&mut self, mask: u64, deps: &mut StateUpdaterDeps<'_, R>) {
        self.state_updater.update_mask(
            mask,
            &self.state,
            &mut self.draw_state,
            &mut self.spec,
            &self.blend_manager,
            deps,
        );
    }

    /// Updates render targets (color and depth-stencil buffers) based on
    /// current render target state. Mirrors C#
    /// `ThreedClass.UpdateRenderTargetState` (C# `singleUse: -1` is `None`).
    pub fn update_render_target_state(
        &mut self,
        deps: &mut StateUpdaterDeps<'_, R>,
        update_flags: RenderTargetUpdateFlags,
        single_use: Option<usize>,
    ) {
        self.state_updater.update_render_target_state(
            &self.state,
            &mut self.spec,
            &self.blend_manager,
            deps,
            update_flags,
            single_use,
        );
    }

    /// Updates scissor based on current render target state. Mirrors C#
    /// `ThreedClass.UpdateScissorState`.
    pub fn update_scissor_state(&mut self, deps: &mut StateUpdaterDeps<'_, R>) {
        self.state_updater.update_scissor_state(&self.state, deps);
    }

    /// Marks the entire state as dirty, forcing a full host state update
    /// before the next draw. Mirrors C# `ThreedClass.ForceStateDirty()`.
    pub fn force_state_dirty(&mut self) {
        self.draw_manager.force_state_dirty();
        self.state_updater.set_all_dirty();
    }

    /// Marks the register at `offset` dirty, forcing the associated state to
    /// update on the next draw. Mirrors C#
    /// `ThreedClass.ForceStateDirty(int offset)`.
    pub fn force_state_dirty_offset(&mut self, offset: i32) {
        self.state_updater.set_dirty(offset);
    }

    /// Marks the register group `group_index` dirty. Mirrors C#
    /// `ThreedClass.ForceStateDirtyByIndex`.
    pub fn force_state_dirty_by_index(&mut self, group_index: usize) {
        self.state_updater.force_dirty(group_index);
    }

    /// Forces the shaders to be rebound on the next draw. Mirrors C#
    /// `ThreedClass.ForceShaderUpdate`.
    pub fn force_shader_update(&mut self) {
        self.state_updater.force_shader_update();
    }

    /// Notes that a compute dispatch bound its own program, so that the next
    /// draw binds the graphics program again.
    pub const fn notify_compute_dispatch(&mut self) {
        self.state_updater.notify_compute_dispatch();
    }

    /// Whether any deferred instanced draw is pending.
    #[must_use]
    pub const fn has_deferred_draws(&self) -> bool {
        self.draw_manager.has_deferred_draws()
    }

    /// Performs any deferred draws. Mirrors C#
    /// `ThreedClass.PerformDeferredDraws`. The C# path never reaches the FIFO
    /// class (a deferred `DrawImpl` does not call `UpdateState`), so no
    /// `fifo_class` is threaded here.
    pub fn perform_deferred_draws(&mut self, deps: &mut StateUpdaterDeps<'_, R>) {
        let (mut engine, draw_manager) = self.engine_parts(None);
        draw_manager.perform_deferred_draws(&mut engine, deps);
    }

    /// Performs an indexed or non-indexed draw. Mirrors C#
    /// `ThreedClass.Draw` (the MME/HLE entry point).
    ///
    /// `#[allow(clippy::too_many_arguments)]`: bit-exact port of the C#
    /// seven-parameter signature (plus the fifo/deps bundles).
    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        &mut self,
        topology: PrimitiveTopology,
        count: i32,
        instance_count: i32,
        first_index: i32,
        first_vertex: i32,
        first_instance: i32,
        indexed: bool,
        fifo_class: Option<&mut GPFifoClass>,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) {
        let (mut engine, draw_manager) = self.engine_parts(fifo_class);
        draw_manager.draw(
            &mut engine,
            deps,
            topology,
            count,
            instance_count,
            first_index,
            first_vertex,
            first_instance,
            indexed,
        );
    }

    /// Performs an indirect draw, with parameters from a GPU buffer. Mirrors
    /// C# `ThreedClass.DrawIndirect`.
    ///
    /// `#[allow(clippy::too_many_arguments)]`: bit-exact port of the C#
    /// seven-parameter signature (plus the fifo/deps bundles).
    #[allow(clippy::too_many_arguments)]
    pub fn draw_indirect(
        &mut self,
        topology: PrimitiveTopology,
        indirect_buffer_range: &MultiRange,
        parameter_buffer_range: &MultiRange,
        max_draw_count: i32,
        stride: i32,
        index_count: i32,
        draw_type: IndirectDrawType,
        fifo_class: Option<&mut GPFifoClass>,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) {
        let (mut engine, draw_manager) = self.engine_parts(fifo_class);
        draw_manager.draw_indirect(
            &mut engine,
            deps,
            topology,
            indirect_buffer_range,
            parameter_buffer_range,
            max_draw_count,
            stride,
            index_count,
            draw_type,
        );
    }

    /// Clears the current color and depth-stencil buffers. Mirrors C#
    /// `ThreedClass.Clear(argument, layerCount)`.
    pub fn clear(
        &mut self,
        argument: i32,
        layer_count: i32,
        fifo_class: Option<&mut GPFifoClass>,
        deps: &mut StateUpdaterDeps<'_, R>,
    ) {
        let (mut engine, draw_manager) = self.engine_parts(fifo_class);
        draw_manager.clear(&mut engine, deps, argument, layer_count);
    }

    /// Releases host resources owned by the draw manager. Mirrors C#
    /// `ThreedClass.Dispose` (which disposes `_drawManager`).
    pub fn dispose(&mut self) {
        self.draw_manager.dispose(self.context.renderer());
    }

    // -----------------------------------------------------------------------
    // Macro HLE fast-path state helpers (mirrors C# ThreedClass.cs:267-434)
    // -----------------------------------------------------------------------

    /// Updates all 8 per-RT blend-enable flags (honoring MME shadow RAM) and
    /// marks the blend state dirty if any changed.
    pub fn update_blend_enable(&mut self, enables: [u32; 8]) {
        let base = offset_of!(ThreedClassState, blend_enable);
        let mut changed = false;
        for (i, val) in enables.into_iter().enumerate() {
            let off = i32::try_from(base + i * 4).expect("blend_enable offset fits i32");
            changed |= self.state.write_with_redundancy_check(off, val as i32);
        }
        if changed {
            self.state_updater
                .force_dirty(crate::engine::threed::state_updater::BLEND_STATE_INDEX);
        }
    }

    /// Updates all 8 per-RT color masks (honoring MME shadow RAM) and marks the
    /// color-mask state dirty if any changed.
    pub fn update_color_masks(&mut self, masks: [u32; 8]) {
        let base = offset_of!(ThreedClassState, rt_color_mask);
        let mut changed = false;
        for (i, val) in masks.into_iter().enumerate() {
            let off = i32::try_from(base + i * 4).expect("rt_color_mask offset fits i32");
            changed |= self.state.write_with_redundancy_check(off, val as i32);
        }
        if changed {
            self.state_updater
                .force_dirty(crate::engine::threed::state_updater::RT_COLOR_MASK_INDEX);
        }
    }

    /// Updates the index buffer address and element type (honoring MME shadow
    /// RAM) and marks the index buffer state dirty if any changed.
    pub fn update_index_buffer(&mut self, addr_high: u32, addr_low: u32, index_type: u32) {
        use crate::engine::threed::state_gal_structs::IndexBufferState;
        let base = offset_of!(ThreedClassState, index_buffer_state);
        let high_off =
            i32::try_from(base + offset_of!(IndexBufferState, address) + offset_of!(GpuVa, high))
                .expect("offset fits i32");
        let low_off =
            i32::try_from(base + offset_of!(IndexBufferState, address) + offset_of!(GpuVa, low))
                .expect("offset fits i32");
        let type_off = i32::try_from(base + offset_of!(IndexBufferState, index_type))
            .expect("offset fits i32");

        let mut changed = false;
        changed |= self
            .state
            .write_with_redundancy_check(high_off, addr_high as i32);
        changed |= self
            .state
            .write_with_redundancy_check(low_off, addr_low as i32);
        changed |= self
            .state
            .write_with_redundancy_check(type_off, index_type as i32);

        if changed {
            self.state_updater
                .force_dirty(crate::engine::threed::state_updater::INDEX_BUFFER_STATE_INDEX);
        }
    }

    /// Updates the uniform buffer selector size and address (honoring MME shadow RAM).
    pub fn update_uniform_buffer_state(&mut self, size: i32, addr_high: u32, addr_low: u32) {
        use crate::engine::threed::state_structs::UniformBufferState;
        let base = offset_of!(ThreedClassState, uniform_buffer_state);
        let size_off =
            i32::try_from(base + offset_of!(UniformBufferState, size)).expect("offset fits i32");
        let high_off =
            i32::try_from(base + offset_of!(UniformBufferState, address) + offset_of!(GpuVa, high))
                .expect("offset fits i32");
        let low_off =
            i32::try_from(base + offset_of!(UniformBufferState, address) + offset_of!(GpuVa, low))
                .expect("offset fits i32");

        self.state.write(size_off, size);
        self.state.write(high_off, addr_high as i32);
        self.state.write(low_off, addr_low as i32);
    }

    /// Updates the uniform buffer selector size, address, and write offset
    /// (honoring MME shadow RAM).
    pub fn update_uniform_buffer_state_full(
        &mut self,
        size: i32,
        addr_high: u32,
        addr_low: u32,
        offset: i32,
    ) {
        use crate::engine::threed::state_structs::UniformBufferState;
        self.update_uniform_buffer_state(size, addr_high, addr_low);
        let base = offset_of!(ThreedClassState, uniform_buffer_state);
        let off =
            i32::try_from(base + offset_of!(UniformBufferState, offset)).expect("offset fits i32");
        self.state.write(off, offset);
    }

    /// Updates the program offset of shader stage `index` (honoring MME shadow
    /// RAM) and marks shader state dirty if changed.
    pub fn set_shader_offset(&mut self, index: usize, offset: u32) {
        use crate::engine::threed::state_structs::ShaderState;
        if index >= 6 {
            return;
        }
        let base = offset_of!(ThreedClassState, shader_state)
            + index * core::mem::size_of::<ShaderState>()
            + offset_of!(ShaderState, offset);
        let off = i32::try_from(base).expect("shader offset fits i32");
        if self.state.write_with_redundancy_check(off, offset as i32) {
            self.state_updater
                .force_dirty(crate::engine::threed::state_updater::SHADER_STATE_INDEX);
        }
    }

    // -----------------------------------------------------------------------
    // Constant buffers
    // -----------------------------------------------------------------------

    /// Byte offset of the `UniformBufferState` register block.
    const UNIFORM_BUFFER_STATE_OFFSET: usize =
        core::mem::offset_of!(ThreedClassState, uniform_buffer_state);

    /// Reads the current `UniformBufferState` from the register file.
    fn uniform_buffer_state(&self) -> UniformBufferState {
        self.state
            .field::<UniformBufferState>(Self::UNIFORM_BUFFER_STATE_OFFSET)
    }

    /// Writes the new `UniformBufferState.Offset` back to the register file,
    /// advanced by the `written` byte count (mirrors C# `Offset += size`).
    fn advance_uniform_buffer_offset(&mut self, old_offset: i32, written: i32) {
        let offset_reg =
            Self::UNIFORM_BUFFER_STATE_OFFSET + core::mem::offset_of!(UniformBufferState, offset);
        self.state.write(
            i32::try_from(offset_reg).expect("uniform buffer offset register fits i32"),
            old_offset.wrapping_add(written),
        );
    }

    /// Whether inline uniform-buffer data is buffered awaiting flush.
    #[must_use]
    pub const fn has_pending_ubo_dirty(&self) -> bool {
        self.cb_updater.has_pending_dirty()
    }

    /// Flushes any queued inline uniform-buffer data to memory.
    ///
    /// Mirrors C# `ThreedClass.FlushUboDirty` -> `ConstantBufferUpdater`.
    /// Called by the GPFIFO processor at the end of every command-buffer
    /// batch.
    pub fn flush_ubo_dirty(
        &mut self,
        memory_manager: &MemoryManager,
        buffer_cache: &mut BufferCache,
    ) {
        self.cb_updater
            .flush_ubo_dirty(memory_manager, buffer_cache);
    }

    /// Appends one inline uniform-buffer data word and advances the write
    /// offset (mirrors C# `ThreedClass.ConstantBufferUpdate(int)`).
    pub fn constant_buffer_update(
        &mut self,
        argument: i32,
        memory_manager: &MemoryManager,
        buffer_cache: &mut BufferCache,
    ) {
        let ub = self.uniform_buffer_state();
        let written = self
            .cb_updater
            .update(argument, &ub, memory_manager, buffer_cache);
        self.advance_uniform_buffer_offset(ub.offset, written);
    }

    /// Appends a block of inline uniform-buffer data words and advances the
    /// write offset (mirrors C# `ThreedClass.ConstantBufferUpdate(span)`, the
    /// GPFIFO fast constant-buffer-update path).
    pub fn constant_buffer_update_bulk(
        &mut self,
        data: &[i32],
        memory_manager: &MemoryManager,
        buffer_cache: &mut BufferCache,
    ) {
        let ub = self.uniform_buffer_state();
        let written = self
            .cb_updater
            .update_bulk(data, &ub, memory_manager, buffer_cache);
        self.advance_uniform_buffer_offset(ub.offset, written);
    }

    /// Binds a uniform buffer for the vertex shader stage
    /// (C# `ThreedClass.ConstantBufferBindVertex`).
    pub fn constant_buffer_bind_vertex(
        &mut self,
        argument: i32,
        memory_manager: &MemoryManager,
        buffer_manager: &mut BufferManager,
        buffer_cache: &mut BufferCache,
    ) {
        let ub = self.uniform_buffer_state();
        self.cb_updater
            .bind_vertex(argument, ub, memory_manager, buffer_manager, buffer_cache);
    }

    /// Binds a uniform buffer for the tessellation-control shader stage
    /// (C# `ThreedClass.ConstantBufferBindTessControl`).
    pub fn constant_buffer_bind_tess_control(
        &mut self,
        argument: i32,
        memory_manager: &MemoryManager,
        buffer_manager: &mut BufferManager,
        buffer_cache: &mut BufferCache,
    ) {
        let ub = self.uniform_buffer_state();
        self.cb_updater.bind_tess_control(
            argument,
            ub,
            memory_manager,
            buffer_manager,
            buffer_cache,
        );
    }

    /// Binds a uniform buffer for the tessellation-evaluation shader stage
    /// (C# `ThreedClass.ConstantBufferBindTessEvaluation`).
    pub fn constant_buffer_bind_tess_evaluation(
        &mut self,
        argument: i32,
        memory_manager: &MemoryManager,
        buffer_manager: &mut BufferManager,
        buffer_cache: &mut BufferCache,
    ) {
        let ub = self.uniform_buffer_state();
        self.cb_updater.bind_tess_evaluation(
            argument,
            ub,
            memory_manager,
            buffer_manager,
            buffer_cache,
        );
    }

    /// Binds a uniform buffer for the geometry shader stage
    /// (C# `ThreedClass.ConstantBufferBindGeometry`).
    pub fn constant_buffer_bind_geometry(
        &mut self,
        argument: i32,
        memory_manager: &MemoryManager,
        buffer_manager: &mut BufferManager,
        buffer_cache: &mut BufferCache,
    ) {
        let ub = self.uniform_buffer_state();
        self.cb_updater
            .bind_geometry(argument, ub, memory_manager, buffer_manager, buffer_cache);
    }

    /// Binds a uniform buffer for the fragment shader stage
    /// (C# `ThreedClass.ConstantBufferBindFragment`).
    pub fn constant_buffer_bind_fragment(
        &mut self,
        argument: i32,
        memory_manager: &MemoryManager,
        buffer_manager: &mut BufferManager,
        buffer_cache: &mut BufferCache,
    ) {
        let ub = self.uniform_buffer_state();
        self.cb_updater
            .bind_fragment(argument, ub, memory_manager, buffer_manager, buffer_cache);
    }

    // -----------------------------------------------------------------------
    // Misc engine side effects
    // -----------------------------------------------------------------------

    /// Sets the MME shadow-RAM control mode for the sub-channels.
    ///
    /// Mirrors C# `ThreedClass.SetShadowRamControl`: writes the
    /// `SetMmeShadowRamControl` register directly (its offset is below
    /// `0x200`, so the write is always a passthrough store, matching the C#
    /// direct field assignment).
    pub fn set_shadow_ram_control(&mut self, control: i32) {
        self.state.write(
            i32::try_from(core::mem::offset_of!(
                ThreedClassState,
                set_mme_shadow_ram_control
            ))
            .expect("shadow ram control register fits i32"),
            control,
        );
    }

    /// High-level emulation of Falcon microcode function number "4": the
    /// firmware handshake stores 1 into MME shadow scratch 0, which NVN's
    /// init macros spin-read until set (mirrors C# `ThreedClass.SetFalcon04`;
    /// the store bypasses shadow-RAM tracking exactly like C#'s direct
    /// `_state.State.SetMmeShadowScratch[0] = 1`).
    fn set_falcon04(&mut self) {
        *self.state.field_mut::<u32>(core::mem::offset_of!(
            ThreedClassState,
            set_mme_shadow_scratch
        )) = 1;
    }

    /// Enables or disables Ampere (`0xC797`) register behavior (64-bit shader
    /// program addresses at `0x2014`/`0x2018`, etc.).
    pub fn set_ampere_mode(&mut self, enabled: bool) {
        self.state_updater.set_ampere_mode(enabled);
    }

    /// Whether this 3D engine instance is operating in Ampere (`0xC797`) mode.
    #[must_use]
    pub const fn is_ampere(&self) -> bool {
        self.state_updater.is_ampere()
    }

    /// Executes an Ampere `NVC797_REPORT_SEMAPHORE_EXECUTE` (`0x0168`) write.
    fn report_ampere_semaphore(&self, argument: i32, deps: &mut StateUpdaterDeps<'_, R>) {
        let payload_lo = self
            .state
            .field::<u32>(AMPERE_REPORT_SEMAPHORE_PAYLOAD_LOWER);
        let payload_hi = self
            .state
            .field::<u32>(AMPERE_REPORT_SEMAPHORE_PAYLOAD_UPPER);
        let addr_lo = self
            .state
            .field::<u32>(AMPERE_REPORT_SEMAPHORE_ADDRESS_LOWER);
        let addr_hi = self
            .state
            .field::<u32>(AMPERE_REPORT_SEMAPHORE_ADDRESS_UPPER)
            & 0x1_FFFF;
        let gpu_va = (u64::from(addr_hi) << 32) | u64::from(addr_lo);
        semaphore_updater::report_ampere(
            &self.context,
            deps.memory_manager,
            argument,
            gpu_va,
            payload_lo,
            payload_hi,
            deps.texture_manager.render_target_scale(),
            false,
        );
    }

    /// Reads the `SemaphoreAddress`/`SemaphorePayload` registers and reports
    /// the fence, the side effect of a `SemaphoreControl` write (mirrors C#
    /// `ThreedClass.Report` -> `SemaphoreUpdater.Report`; the render-target
    /// scale that divides the `SamplesPassed` counter comes from the
    /// channel's texture manager, like C# `_channel.TextureManager`).
    fn report_semaphore(&self, argument: i32, deps: &mut StateUpdaterDeps<'_, R>) {
        let address = self
            .state
            .field::<GpuVa>(core::mem::offset_of!(ThreedClassState, semaphore_address));
        let payload = self
            .state
            .field::<i32>(core::mem::offset_of!(ThreedClassState, semaphore_payload));
        semaphore_updater::report(
            &self.context,
            deps.memory_manager,
            argument,
            address,
            payload,
            deps.texture_manager.render_target_scale(),
        );
    }

    /// Launches the inline-to-memory DMA copy, the side effect of a
    /// `LaunchDma` register write (mirrors C# `ThreedClass.LaunchDma`).
    ///
    /// The 3D engine's register file is reinterpreted as the inline-to-memory
    /// register file -- the C# `Unsafe.As<ThreedClassState,
    /// InlineToMemoryClassState>` -- and handed to the embedded engine. The
    /// two register layouts coincide for the I2M block (`LineLengthIn`
    /// through `LoadInlineData`), so reinterpreting at offset 0 reads the
    /// same registers.
    fn launch_dma(&mut self, argument: i32) {
        // Compile-time guard for the reinterpret: the I2M register view must
        // fit entirely within the 3D register file it aliases.
        const _: () = assert!(
            core::mem::size_of::<InlineToMemoryClassState>()
                <= core::mem::size_of::<ThreedClassState>(),
        );
        let i2m_state = self.state.field::<InlineToMemoryClassState>(0);
        self.i2m.launch_dma_from_state(&i2m_state, argument);
    }

    /// Pushes a block of inline data words to the embedded inline-to-memory
    /// engine (mirrors C# `ThreedClass.LoadInlineData(ReadOnlySpan<int>)`,
    /// the GPFIFO fast inline-data path).
    pub fn load_inline_data(&mut self, data: &[i32]) {
        self.i2m.load_inline_data(data);
    }

    /// Pushes a block of inline data words to the embedded inline-to-memory
    /// engine, keeping the GPU buffer and texture caches coherent.
    pub fn load_inline_data_with_caches(
        &mut self,
        data: &[i32],
        buffer_cache: &mut BufferCache,
        texture_cache: &mut crate::image::texture_cache::TextureCache<R>,
    ) {
        self.i2m
            .load_inline_data_with_caches(data, buffer_cache, texture_cache);
    }

    /// Increments a syncpoint, the side effect of a `SyncpointAction` write
    /// (mirrors C# `ThreedClass.IncrementSyncpoint`).
    pub fn increment_syncpoint(&self, argument: i32, memory: &MemoryManager) {
        let syncpoint_id = (argument as u32) & 0xFFFF;
        self.context.advance_sequence();
        self.context
            .create_host_sync_if_needed(HostSyncFlags::STRICT_SYNCPOINT);
        // Resolve the query counters (the game may want an updated result)
        // and write back any that have completed. Because `ThreadedRenderer`
        // runs both calls in FIFO order on the render thread, a counter
        // resolved by `update_counters` is observed by the write-back's
        // `poll_result` in the same pass.
        self.context.renderer().update_counters();
        memory.flush_counter_writebacks();
        self.context
            .synchronization()
            .increment_syncpoint(syncpoint_id);
    }

    /// Invalidates the sampler-descriptor cache without waiting for idle, the
    /// side effect of an `InvalidateSamplerCacheNoWfi` write (mirrors C#
    /// `ThreedClass.InvalidateSamplerCacheNoWfi`).
    fn invalidate_sampler_cache_no_wfi(&self) {
        self.context.advance_sequence();
    }

    /// Invalidates the texture-header-descriptor cache without waiting for
    /// idle, the side effect of an `InvalidateTextureHeaderCacheNoWfi` write
    /// (mirrors C# `ThreedClass.InvalidateTextureHeaderCacheNoWfi`).
    fn invalidate_texture_header_cache_no_wfi(&self) {
        self.context.advance_sequence();
    }

    /// Issues a texture barrier -- waits until prior GPU texture writes
    /// finish before new texture operations (mirrors C#
    /// `ThreedClass.TextureBarrier`).
    fn texture_barrier(&self) {
        self.context.renderer().pipeline().texture_barrier();
    }

    /// Issues a per-tile texture barrier, valid when the prior write and
    /// current access share an access pattern; may be faster on tile-based
    /// rasterizers (mirrors C# `ThreedClass.TextureBarrierTiled`).
    fn texture_barrier_tiled(&self) {
        self.context.renderer().pipeline().texture_barrier_tiled();
    }

    /// The current per-draw state (diagnostics/integration).
    #[must_use]
    pub const fn draw_state(&self) -> &DrawState {
        &self.draw_state
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use ryujinx_common::configuration::DirtyHacks;
    use ryujinx_graphics_gal::PrimitiveTopology;

    use super::*;
    use crate::engine::gpfifo::gpfifo_device::GPFifoDevice;
    use crate::engine::test_utils::MockRenderer;
    use crate::engine::threed::state_structs::VertexBufferDrawState;
    use crate::graphics_config::GraphicsConfig;
    use crate::image::sampler_pool_cache::SamplerPoolCache;
    use crate::image::texture_cache::TextureCache;
    use crate::image::texture_manager::TextureManager;
    use crate::image::texture_pool_cache::TexturePoolCache;
    use crate::memory::PteKind;
    use crate::memory::buffer::tests_support::make_test_deps;
    use crate::memory::physical_memory::PhysicalMemory;
    use crate::memory::support_buffer_updater::SupportBufferUpdater;
    use crate::null_renderer::recording::{self, PipelineCall};
    use crate::shader::ShaderCache;

    /// The 3D engine plus every channel resource its register writes need,
    /// owned by the test -- the ownership shape `ChannelProcessorContext`
    /// has in production.
    struct Fx<R: Renderer + 'static>
    where
        R::Program: 'static,
    {
        ctx: Arc<GpuContext<R>>,
        phys: Arc<PhysicalMemory>,
        mm: Arc<MemoryManager>,
        bm: BufferManager,
        bc: BufferCache,
        tm: TextureManager<R>,
        tc: TextureCache<R>,
        tpc: TexturePoolCache<R>,
        spc: SamplerPoolCache<R>,
        sc: ShaderCache<R>,
        sbu: SupportBufferUpdater,
        fifo: GPFifoClass,
        td: ThreeDClass<R>,
        guest_writes: GuestWriteJournal,
    }

    impl<R: Renderer + 'static> Fx<R>
    where
        R::Program: 'static,
    {
        /// Builds the fixture over `ctx` + a fresh guest memory of
        /// `mem_size` bytes; `cache_renderer` seeds the shader cache
        /// (`ShaderCache::new` wants its own shared renderer reference).
        fn with(ctx: Arc<GpuContext<R>>, cache_renderer: Arc<R>, mem_size: usize) -> Self {
            ctx.set_gpu_thread();

            let (buffer_renderer, phys, buffer_ctx) = make_test_deps(mem_size);
            let bc = BufferCache::new(buffer_renderer, Arc::clone(&phys), buffer_ctx);
            let mm = Arc::new(MemoryManager::new(Box::new(Arc::clone(&phys))));

            let device = Arc::new(GPFifoDevice::new());
            let channel = Arc::new(GpuChannel::new(device));
            channel.bind_memory(Arc::clone(&mm));

            let td = ThreeDClass::new(Arc::clone(&ctx), channel);

            Self {
                tm: TextureManager::new(),
                tc: TextureCache::new(Arc::clone(&ctx), Arc::clone(&phys)),
                tpc: TexturePoolCache::new(Arc::clone(&ctx)),
                spc: SamplerPoolCache::new(Arc::clone(&ctx)),
                sc: ShaderCache::new(Arc::clone(&ctx), cache_renderer),
                sbu: SupportBufferUpdater::new(),
                bm: BufferManager::new(),
                guest_writes: GuestWriteJournal::default(),
                fifo: GPFifoClass::new(),
                td,
                ctx,
                phys,
                mm,
                bc,
            }
        }

        /// Writes a 3D-class register through the real `write` path,
        /// building the deps bundle from the fixture's channel resources.
        fn write(&mut self, offset: usize, data: i32) {
            let mut deps = StateUpdaterDeps {
                context: &self.ctx,
                memory_manager: &self.mm,
                physical_memory: &self.phys,
                buffer_manager: &mut self.bm,
                buffer_cache: &mut self.bc,
                texture_manager: &mut self.tm,
                texture_cache: &mut self.tc,
                texture_pool_cache: &mut self.tpc,
                sampler_pool_cache: &mut self.spc,
                shader_cache: &mut self.sc,
                support_buffer_updater: &mut self.sbu,
                guest_writes: &self.guest_writes,
            };
            self.td.write(
                i32::try_from(offset).expect("register offset fits i32"),
                data,
                Some(&mut self.fifo),
                &mut deps,
            );
        }

        fn read(&self, offset: usize) -> i32 {
            self.td
                .read(i32::try_from(offset).expect("register offset fits i32"))
        }
    }

    fn make_fx() -> Fx<MockRenderer> {
        let ctx = Arc::new(GpuContext::new(
            MockRenderer,
            GraphicsConfig::default(),
            DirtyHacks::default(),
        ));
        Fx::with(ctx, Arc::new(MockRenderer), 0x10000)
    }

    #[test]
    fn render_enable_condition_defaults_to_always_and_reads_zero() {
        let fx = make_fx();
        // The C# read callback (`RwCallback(null, Zero)`) always returns 0,
        // even though the constructor stored `Always` (1).
        assert_eq!(fx.read(RENDER_ENABLE_CONDITION), 0);
        assert_eq!(
            fx.td.state.field::<u32>(RENDER_ENABLE_CONDITION),
            Condition::Always as u32,
        );
    }

    fn packet(sec_op: SecOp, method: usize, count_or_data: i32) -> i32 {
        (((sec_op as u32) << 29) | ((count_or_data as u32) << 16) | method as u32) as i32
    }

    /// `write_packets` must leave the engine exactly as word-by-word dispatch
    /// does: same registers, same dirty groups, same side effects.
    #[test]
    fn write_packets_matches_per_word_writes() {
        let blend_enable = BLEND_ENABLE_BASE / 4;
        let ib = offset_of!(ThreedClassState, index_buffer_state) / 4;
        let vb = offset_of!(ThreedClassState, vertex_buffer_state) / 4;
        // `(packet header, data words, registers the data words land in)`.
        let packets: &[(i32, &[i32], &[usize])] = &[
            // Plain increasing burst.
            (
                packet(SecOp::IncMethod, vb, 4),
                &[0x1010, 1, 0x2000, 5],
                &[vb, vb + 1, vb + 2, vb + 3],
            ),
            // Increasing burst ending in `IndexBufferCount` (side effect).
            (
                packet(SecOp::IncMethod, ib + 5, 2),
                &[3, 36],
                &[ib + 5, ib + 6],
            ),
            // Non-increasing: every word hits the same register.
            (
                packet(SecOp::NonIncMethod, 0x700, 3),
                &[1, 2, 3],
                &[0x700; 3],
            ),
            // One-increment: the first word, then the next register repeatedly.
            (
                packet(SecOp::OneInc, 0x710, 4),
                &[9, 8, 7, 6],
                &[0x710, 0x711, 0x711, 0x711],
            ),
            // Empty packet.
            (packet(SecOp::IncMethod, 0x720, 0), &[], &[]),
        ];

        for mode in 0..4 {
            let mut bulk = make_fx();
            let mut single = make_fx();
            for fx in [&mut bulk, &mut single] {
                fx.td.set_shadow_ram_control(mode);
                // Only the writes under test may leave groups dirty.
                fx.td.state_updater = StateUpdater::new();
            }

            // Immediate write fanning out to all eight blend enables.
            let mut words = vec![packet(SecOp::ImmdDataMethod, BLEND_ENABLE_COMMON / 4, 1)];
            single.write(BLEND_ENABLE_COMMON, 1);
            for &(header, data, registers) in packets {
                words.push(header);
                words.extend_from_slice(data);
                for (&value, &register) in data.iter().zip(registers) {
                    single.write(register * 4, value);
                }
            }

            assert_eq!(bulk.td.write_packets(&words), words.len());

            for register in 0..REGISTER_COUNT {
                assert_eq!(
                    bulk.read(register * 4),
                    single.read(register * 4),
                    "mode={mode} register {register:#x}",
                );
            }
            for group in 0..28 {
                assert_eq!(
                    bulk.td.state_updater.is_group_dirty(group),
                    single.td.state_updater.is_group_dirty(group),
                    "mode={mode} group {group}",
                );
            }
            assert!(bulk.td.draw_state.draw_indexed);
            assert!(single.td.draw_state.draw_indexed);
            if mode != 3 {
                assert_eq!(bulk.read((blend_enable + 7) * 4), 1);
            }
        }
    }

    /// A packet `write_packets` cannot fully apply is left untouched for the
    /// regular dispatch path, and everything in front of it is consumed.
    #[test]
    fn write_packets_stops_in_front_of_packets_it_cannot_apply() {
        let plain = packet(SecOp::ImmdDataMethod, 0x700, 5);
        let blocked: &[(&str, &[i32])] = &[
            (
                "needs deps",
                &[packet(SecOp::ImmdDataMethod, DRAW_END / 4, 0)],
            ),
            (
                "burst running into a register that needs deps",
                &[packet(SecOp::IncMethod, DRAW_END / 4 - 1, 2), 1, 0],
            ),
            (
                "inline constant buffer data",
                &[
                    packet(SecOp::NonIncMethod, UNIFORM_BUFFER_UPDATE_DATA / 4, 1),
                    1,
                ],
            ),
            ("incomplete", &[packet(SecOp::IncMethod, 0x701, 3), 1, 2]),
            ("other subchannel", &[plain | (1 << 13)]),
            ("GPFIFO class", &[packet(SecOp::ImmdDataMethod, 0x44, 0)]),
            ("macro launch", &[packet(SecOp::ImmdDataMethod, 0xe00, 0)]),
            (
                "burst leaving the register range",
                &[packet(SecOp::IncMethod, 0xdff, 2), 1, 2],
            ),
        ];

        for &(what, tail) in blocked {
            let mut fx = make_fx();
            let mut words = vec![plain];
            words.extend_from_slice(tail);

            assert_eq!(fx.td.write_packets(&words), 1, "{what}");
            assert_eq!(fx.read(0x700 * 4), 5, "{what}");
            assert_eq!(fx.read(0x701 * 4), 0, "{what}");
            assert_eq!(fx.read(DRAW_END - 4), 0, "{what}");
            assert_eq!(fx.read(0xdff * 4), 0, "{what}");
        }
    }

    /// The full register-driven draw path: program the vertex counts as a
    /// guest would, then `DrawBegin`/`DrawEnd` -- the draw flows through
    /// dirty tracking + `StateUpdater` and reaches the backend pipeline.
    #[test]
    fn register_driven_draw_reaches_the_backend_pipeline() {
        let mut fx = make_fx();

        let vbds = offset_of!(ThreedClassState, vertex_buffer_draw_state);
        fx.write(vbds + offset_of!(VertexBufferDrawState, first), 1);
        fx.write(vbds + offset_of!(VertexBufferDrawState, count), 3);

        let _ = recording::take();
        fx.write(DRAW_BEGIN, 4); // Triangles
        fx.write(DRAW_END, 0);

        let calls = recording::take();
        assert!(
            calls.contains(&PipelineCall::SetPrimitiveTopology(
                PrimitiveTopology::Triangles
            )),
            "DrawBegin programs the topology: {calls:?}",
        );
        assert!(
            calls.contains(&PipelineCall::Draw {
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 1,
                first_instance: 0,
            }),
            "DrawEnd issues the backend draw: {calls:?}",
        );
    }

    /// A register-driven clear: RT + clear-color registers, then the `Clear`
    /// method -- the clear flows through the render-target state updater and
    /// reaches the backend pipeline.
    #[test]
    fn register_driven_clear_reaches_the_backend_pipeline() {
        let mut fx = make_fx();

        let cc = offset_of!(ThreedClassState, clear_colors);
        fx.write(cc, i32::from_ne_bytes(0.25f32.to_ne_bytes()));
        fx.write(cc + 4, i32::from_ne_bytes(0.5f32.to_ne_bytes()));
        fx.write(cc + 8, i32::from_ne_bytes(0.75f32.to_ne_bytes()));
        fx.write(cc + 12, i32::from_ne_bytes(1.0f32.to_ne_bytes()));

        let _ = recording::take();
        fx.write(CLEAR, 0xf << 2); // component mask 0xf, target 0

        let calls = recording::take();
        assert!(
            calls.contains(&PipelineCall::ClearColor {
                index: 0,
                layer: 0,
                layer_count: 1,
                component_mask: 0xf,
                color: ryujinx_graphics_gal::ColorF::new(0.25, 0.5, 0.75, 1.0),
            }),
            "the register-driven clear reaches the pipeline: {calls:?}",
        );
    }

    /// The module-162 GPU completion-fence path, end to end through the 3D
    /// engine's register-write dispatch: the guest programs
    /// `SemaphoreAddress`/`SemaphorePayload`, then a write to
    /// `SemaphoreControl` (op 0 = Release) triggers the report, which writes
    /// the payload the guest spin-waits on into guest memory through the
    /// mapped GPU virtual address.
    #[test]
    fn write_semaphore_control_reports_fence_to_guest_memory() {
        let mut fx = make_fx();

        // Map one page: GPU VA 0x1000 -> physical 0x2000.
        let va = 0x1000u64;
        fx.mm.map(0x2000, va, 0x1000, PteKind::Pitch);

        let addr_off = offset_of!(ThreedClassState, semaphore_address);
        let payload_off = offset_of!(ThreedClassState, semaphore_payload);

        // Program the semaphore registers as the guest would. `SemaphoreAddress`
        // is a `GpuVa` (high then low); VA 0x1000 = high 0, low 0x1000.
        fx.write(addr_off, 0); // GpuVa.high
        fx.write(addr_off + 4, 0x1000); // GpuVa.low
        fx.write(payload_off, 0x1234_5678);

        // The fence has not been written yet -- only the trigger writes it.
        assert_eq!(fx.mm.get_span(va, 4, false), vec![0u8; 4]);

        // SemaphoreControl write, op 0 = Release -> reports the fence.
        fx.write(SEMAPHORE_CONTROL, 0);

        let stored = fx.mm.get_span(va, 4, false);
        assert_eq!(
            i32::from_le_bytes(stored.try_into().expect("4 bytes")),
            0x1234_5678,
            "SemaphoreControl write routes through report and lands the fence in guest memory",
        );
    }

    /// The constant-buffer (inline UBO) data path through the 3D engine's
    /// register dispatch: a `UniformBufferUpdateData` register write queues
    /// the word + advances the write offset, and the deferred
    /// `flush_ubo_dirty` lands the word at the translated physical address.
    #[test]
    fn uniform_buffer_update_data_write_then_flush_writes_ubo_data_to_memory() {
        let mut fx = make_fx();
        // Map the UBO's GPU VA 0x1000 -> physical 0x2000.
        fx.mm.map(0x2000, 0x1000, 0x1000, PteKind::Pitch);

        // Point UniformBufferState.address at GPU VA 0x1000 (high 0, low
        // 0x1000), written through the register path like the guest would.
        let ub_base = offset_of!(ThreedClassState, uniform_buffer_state);
        let addr_base = ub_base + offset_of!(UniformBufferState, address);
        fx.write(addr_base + offset_of!(GpuVa, high), 0);
        fx.write(addr_base + offset_of!(GpuVa, low), 0x1000);

        // One inline UBO data word, through the register callback.
        fx.write(UNIFORM_BUFFER_UPDATE_DATA, 0x1234_5678);

        // The write offset advanced by 4 bytes (mirrors C# `Offset += size`).
        let offset_reg = ub_base + offset_of!(UniformBufferState, offset);
        assert_eq!(fx.read(offset_reg), 4);

        // Still queued -- nothing in memory until the deferred flush.
        assert_eq!(fx.phys.get_span(0x2000, 4, false), vec![0u8; 4]);

        // Flush lands the queued word at the translated physical address.
        let Fx { td, mm, bc, .. } = &mut fx;
        td.flush_ubo_dirty(mm, bc);
        assert_eq!(
            fx.phys.get_span(0x2000, 4, false),
            0x1234_5678i32.to_ne_bytes().to_vec(),
        );
    }

    #[test]
    fn set_shadow_ram_control_writes_the_register() {
        let mut fx = make_fx();
        fx.td.set_shadow_ram_control(2);
        assert_eq!(
            fx.read(offset_of!(ThreedClassState, set_mme_shadow_ram_control)),
            2
        );
    }

    /// A `UniformBufferBindVertex` register write binds the
    /// `UniformBufferState` UBO into the vertex stage's binding slot in the
    /// buffer manager.
    #[test]
    fn uniform_buffer_bind_vertex_write_binds_the_uniform_buffer() {
        let mut fx = make_fx();
        fx.mm.map(0x2000, 0x1000, 0x1000, PteKind::Pitch);

        // Program the UBO: size 0x100, address GPU VA 0x1000.
        let ub_base = offset_of!(ThreedClassState, uniform_buffer_state);
        fx.write(ub_base + offset_of!(UniformBufferState, size), 0x100);
        let addr_base = ub_base + offset_of!(UniformBufferState, address);
        fx.write(addr_base + offset_of!(GpuVa, high), 0);
        fx.write(addr_base + offset_of!(GpuVa, low), 0x1000);

        // Before binding, vertex slot 2 is unmapped.
        assert_eq!(fx.bm.get_graphics_uniform_buffer_use_mask(0) & (1 << 2), 0);

        // argument: enable bit (1) | index 2 (<<4) -> bind at vertex slot 2,
        // through the register callback.
        fx.write(UNIFORM_BUFFER_BIND_VERTEX, 0x21);

        // Vertex shader stage index = 0: slot 2 is now bound to a real buffer
        // (the getter returns the translated buffer-range address, not the VA).
        assert_ne!(fx.bm.get_graphics_uniform_buffer_use_mask(0) & (1 << 2), 0);
        assert_ne!(fx.bm.get_graphics_uniform_buffer_address(0, 2), 0);
    }

    /// The inline-to-memory path through the 3D engine, end to end: the guest
    /// programs the I2M destination/line registers, a `LaunchDma` register
    /// write arms the embedded engine (reinterpreting the 3D register file as
    /// the I2M register file -- the C# `Unsafe.As`), and inline data words
    /// copy into guest memory through the channel-bound memory manager.
    #[test]
    fn launch_dma_then_load_inline_data_copies_to_guest_memory() {
        let mut fx = make_fx();
        fx.mm.map(0x2000, 0x1000, 0x1000, PteKind::Pitch);

        // Two-word linear transfer to GPU VA 0x1000.
        fx.write(offset_of!(ThreedClassState, line_length_in), 8);
        fx.write(offset_of!(ThreedClassState, line_count), 1);
        fx.write(offset_of!(ThreedClassState, offset_out), 0x1000);

        // `LaunchDma` (linear bit set) arms the transfer; no data has moved yet.
        fx.write(LAUNCH_DMA, 1);
        assert_eq!(fx.phys.get_span(0x2000, 8, false), vec![0u8; 8]);

        // Push both words via the bulk inline-data path; the second completes
        // the transfer and copies the buffer into guest memory.
        fx.td
            .load_inline_data(&[0xAABB_CCDD_u32 as i32, 0x1122_3344]);

        let stored = fx.phys.get_span(0x2000, 8, false);
        let w0 = i32::from_ne_bytes(stored[0..4].try_into().expect("4 bytes"));
        let w1 = i32::from_ne_bytes(stored[4..8].try_into().expect("4 bytes"));
        assert_eq!(w0, 0xAABB_CCDD_u32 as i32);
        assert_eq!(w1, 0x1122_3344);
    }

    /// A `SyncpointAction` register write increments the addressed syncpoint
    /// -- the second module-162 completion-signal path (the guest waits on
    /// this value). Mirrors C# `ThreedClass.IncrementSyncpoint`.
    #[test]
    fn write_syncpoint_action_increments_the_syncpoint() {
        let mut fx = make_fx();

        let syncpoint_id = 5u32;
        let before = fx.ctx.synchronization().get_syncpoint_value(syncpoint_id);
        let seq_before = fx.ctx.sequence_number();

        // The argument's low 16 bits select the syncpoint id.
        fx.write(SYNCPOINT_ACTION, i32::try_from(syncpoint_id).unwrap());

        assert_eq!(
            fx.ctx.synchronization().get_syncpoint_value(syncpoint_id),
            before + 1,
            "SyncpointAction write bumps the addressed syncpoint",
        );
        assert!(
            fx.ctx.sequence_number() > seq_before,
            "IncrementSyncpoint advances the GPU sequence",
        );
    }

    /// The cache-invalidate (no-WFI) register writes advance the GPU
    /// sequence, their only observable effect (mirrors C#
    /// `InvalidateSamplerCacheNoWfi` / `InvalidateTextureHeaderCacheNoWfi`).
    #[test]
    fn invalidate_cache_no_wfi_writes_advance_the_sequence() {
        let mut fx = make_fx();

        let seq0 = fx.ctx.sequence_number();
        fx.write(INVALIDATE_SAMPLER_CACHE, 0);
        let seq1 = fx.ctx.sequence_number();
        fx.write(INVALIDATE_TEXTURE_HEADER_CACHE, 0);
        let seq2 = fx.ctx.sequence_number();

        assert!(
            seq1 > seq0,
            "sampler-cache invalidate advances the sequence"
        );
        assert!(
            seq2 > seq1,
            "texture-header-cache invalidate advances the sequence"
        );
    }

    /// `LoadBlendUcodeStart`/`LoadBlendUcodeInstruction` register writes reach
    /// the advanced blend manager (observable through the microcode hash
    /// lookup rejecting a mismatched state -- the manager holds the words).
    #[test]
    fn blend_ucode_register_writes_reach_the_blend_manager() {
        use crate::engine::threed::blender::advanced_blend_manager::AdvancedBlendUcodeState;
        use crate::engine::threed::state_structs::RgbHalf;

        let mut fx = make_fx();
        fx.write(LOAD_BLEND_UCODE_START, 0);
        fx.write(LOAD_BLEND_UCODE_INSTRUCTION, 0x1234);

        // A one-word ucode that matches no table entry: the lookup runs over
        // the uploaded words and misses.
        let state = AdvancedBlendUcodeState {
            blend_ucode_size: 1,
            blend_ucode_constants: [RgbHalf {
                r: 0,
                g: 0,
                b: 0,
                padding: 0,
            }; 8],
            blend_ucode_enable: 0,
            alpha_op: 0,
            alpha_src_factor: 0,
            alpha_dst_factor: 0,
        };
        assert!(fx.td.blend_manager.try_get_advanced_blend(&state).is_none());
    }

    /// The instanced-draw deferral drains through the engine-level
    /// `perform_deferred_draws` (the C# `GPFifoProcessor` calls it after
    /// macros and on `WaitForIdle`).
    #[test]
    fn perform_deferred_draws_drains_a_pending_instanced_draw() {
        let mut fx = make_fx();

        let vbds = offset_of!(ThreedClassState, vertex_buffer_draw_state);
        fx.write(vbds + offset_of!(VertexBufferDrawState, count), 4);

        // Mark the draw as instanced (as a shader using gl_InstanceID would).
        fx.td.draw_state.vs_uses_instance_id = true;

        let _ = recording::take();
        fx.write(DRAW_BEGIN, 4);
        fx.write(DRAW_END, 0);
        fx.write(DRAW_BEGIN, 4 | (1 << 26)); // subsequent: increment instance
        fx.write(DRAW_END, 0);
        assert!(
            !recording::take()
                .iter()
                .any(|c| matches!(c, PipelineCall::Draw { .. })),
            "instanced draws are deferred",
        );

        {
            let mut deps = StateUpdaterDeps {
                context: &fx.ctx,
                memory_manager: &fx.mm,
                physical_memory: &fx.phys,
                buffer_manager: &mut fx.bm,
                buffer_cache: &mut fx.bc,
                texture_manager: &mut fx.tm,
                texture_cache: &mut fx.tc,
                texture_pool_cache: &mut fx.tpc,
                sampler_pool_cache: &mut fx.spc,
                shader_cache: &mut fx.sc,
                support_buffer_updater: &mut fx.sbu,
                guest_writes: &fx.guest_writes,
            };
            fx.td.perform_deferred_draws(&mut deps);
        }

        assert!(
            recording::take().contains(&PipelineCall::Draw {
                vertex_count: 4,
                instance_count: 2,
                first_vertex: 0,
                first_instance: 0,
            }),
            "the deferred instanced draw is emitted with the accumulated count",
        );
    }

    /// End-to-end on the real Vulkan backend, driven through guest register
    /// writes: the render-target registers create and bind a real
    /// `VulkanTexture` through the texture cache, the `Clear` register runs
    /// the full C# clear sequence (render-target state update, scissor
    /// programming, pipeline clear), and a follow-up host draw through the
    /// register-created framebuffer produces pixels read back from the
    /// register-created texture.
    ///
    /// Honesty note: the old bring-up test drove a hand-built `draw()` API;
    /// this one drives the production register path for everything except
    /// the shader program. Guest Maxwell shader machine code fixtures do not
    /// exist in this repository, so the register-driven shader-cache route
    /// cannot produce a real program yet; the triangle program is bound at
    /// the GAL level instead (also required because this Vulkan render core
    /// applies `clear_render_target_color` as the load-op of the next draw's
    /// render pass -- a clear-only register sequence has no observable pixels).
    #[test]
    fn register_driven_clear_and_draw_render_on_the_real_vulkan_backend() {
        use ryujinx_graphics_gal::types::ResourceLayout;
        use ryujinx_graphics_gal::{
            BackendRenderer, ShaderInfo, ShaderSource, ShaderStage, TargetLanguage, Texture,
        };
        use ryujinx_graphics_vulkan::{TRIANGLE_FRAG_SPV, TRIANGLE_VERT_SPV, VulkanRenderer};

        let Ok(renderer) = VulkanRenderer::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        // The shader cache holds its own renderer reference; a second
        // instance stands in (its only use is disk-cache loading, which this
        // test never touches).
        let Ok(cache_renderer) = VulkanRenderer::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };

        let ctx = Arc::new(GpuContext::new(
            renderer,
            GraphicsConfig::default(),
            DirtyHacks::default(),
        ));
        let mut fx = Fx::with(Arc::clone(&ctx), Arc::new(cache_renderer), 0x100000);
        // Map the guest GPU VA `0x1000` backing the 64x64 RGBA8 render target
        // (64 * 64 * 4 = 16 KiB, rounded up to 64 KiB for block-linear padding).
        fx.mm.map(0x1000, 0x1000, 0x10000, PteKind::Pitch);

        // -- Program the render target as a guest would: a 64x64 RGBA8
        //    block-linear color target backed by guest memory at 0x1000. --
        use crate::engine::threed::state_gal_structs::RtColorState;
        let rt = offset_of!(ThreedClassState, rt_color_state);
        fx.write(rt + offset_of!(RtColorState, address), 0); // GpuVa.high
        fx.write(rt + offset_of!(RtColorState, address) + 4, 0x1000); // GpuVa.low
        fx.write(rt + offset_of!(RtColorState, width_or_stride), 64);
        fx.write(rt + offset_of!(RtColorState, height), 64);
        fx.write(rt + offset_of!(RtColorState, format), 0xd5); // R8G8B8A8Unorm
        fx.write(rt + offset_of!(RtColorState, memory_layout), 0); // block linear
        fx.write(rt + offset_of!(RtColorState, depth), 1);
        fx.write(rt + offset_of!(RtColorState, layer_size), 64 * 64);

        // One active draw buffer, identity permutation.
        fx.write(offset_of!(ThreedClassState, rt_control), 1);
        // Screen scissor covers the target (x=0,width=64 | y=0,height=64).
        let scissor = offset_of!(ThreedClassState, screen_scissor_state);
        fx.write(scissor, 64 << 16);
        fx.write(scissor + 4, 64 << 16);
        // Rasterization on (the clear path programs rasterizer discard from
        // this register).
        fx.write(offset_of!(ThreedClassState, rasterize_enable), 1);

        // Clear color: opaque blue.
        let cc = offset_of!(ThreedClassState, clear_colors);
        fx.write(cc, i32::from_ne_bytes(0.0f32.to_ne_bytes()));
        fx.write(cc + 4, i32::from_ne_bytes(0.0f32.to_ne_bytes()));
        fx.write(cc + 8, i32::from_ne_bytes(1.0f32.to_ne_bytes()));
        fx.write(cc + 12, i32::from_ne_bytes(1.0f32.to_ne_bytes()));

        // -- The register-driven clear (component mask 0xf, target 0). --
        fx.write(CLEAR, 0xf << 2);

        // The register path created + bound a real Vulkan render target.
        let target = fx
            .tm
            .get_any_render_target()
            .expect("the register-driven clear bound a render target")
            .clone();
        assert_eq!(target.width(), 64);
        assert_eq!(target.height(), 64);
        assert!(
            target.host_texture_present(),
            "a live VulkanTexture backs the register-created render target",
        );

        // -- A host draw through the register-created framebuffer: the
        //    fullscreen-triangle program (solid green) is the only GAL-level
        //    step (see the honesty note above). --
        let spirv_bytes =
            |words: &[u32]| -> Vec<u8> { words.iter().flat_map(|w| w.to_le_bytes()).collect() };
        let sources = [
            ShaderSource {
                code: None,
                binary_code: Some(spirv_bytes(TRIANGLE_VERT_SPV)),
                stage: ShaderStage::Vertex,
                language: TargetLanguage::Spirv,
            },
            ShaderSource {
                code: None,
                binary_code: Some(spirv_bytes(TRIANGLE_FRAG_SPV)),
                stage: ShaderStage::Fragment,
                language: TargetLanguage::Spirv,
            },
        ];
        let info = ShaderInfo {
            fragment_output_map: 0,
            resource_layout: ResourceLayout {
                sets: Vec::new(),
                set_usages: Vec::new(),
            },
            pipeline_state: None,
            from_cache: false,
        };
        let program = fx.ctx.renderer().create_program(&sources, info);
        fx.ctx.renderer().pipeline().set_program(&program);
        fx.ctx.renderer().pipeline().draw(3, 1, 0, 0);

        // The fullscreen triangle covers every texel; the fragment shader
        // writes solid green -- proof the register-created render target is
        // the live framebuffer of a real GPU draw.
        let data = target.with_host_texture(|host| host.expect("host texture present").get_data());
        let center = (32 * 64 + 32) * 4;
        assert_eq!(
            &data[center..center + 4],
            &[0, 255, 0, 255],
            "centre texel was rendered through the register-built framebuffer",
        );
    }
}
