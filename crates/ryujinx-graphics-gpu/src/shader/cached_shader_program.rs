// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Cached shader program -- a compiled program with specialization state and bindings.

use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Weak};

use parking_lot::Mutex;
use ryujinx_graphics_gal::{PrimitiveTopology, Program};
use ryujinx_graphics_shader::descriptors::BufferDescriptor;
use ryujinx_graphics_shader::enums::BufferUsageFlags;
use ryujinx_graphics_shader::texture_handle;

use crate::image::TextureBindingInfo;
use crate::image::texture_bindings_manager::SharedGraphicsBindings;
#[cfg(test)]
use crate::memory::support_buffer_updater::RtWordMask;
use crate::memory::support_buffer_updater::{
    RT_WORDS_NONE, rt_word_is_all, rt_word_is_zero, rt_word_or, rt_word_range,
};
use crate::shader::{
    CachedShaderBindings, CachedShaderStage, ShaderAsCompute, ShaderSpecializationState,
};

/// Mixes a 64-bit word into a 128-bit content hash.
#[inline]
const fn mix_hash128(h: &mut (u64, u64), v: u64) {
    h.0 = (h.0 ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h.0 ^= h.0 >> 32;
    h.1 =
        h.1.wrapping_add(v ^ 0xBF58_476D_1CE4_E5B9)
            .wrapping_mul(0x94D0_49BB_1331_11EB);
    h.1 ^= h.1 >> 29;
}

/// Mixes a 64-bit word into a 64-bit hash.
#[inline]
const fn mix_hash64(h: u64, v: u64) -> u64 {
    let x = (h ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^ (x >> 32)
}

/// Computes a 64-bit content hash over a slice of [`TextureBindingInfo`].
fn hash_texture_binding_slice(mut h: u64, slice: &[TextureBindingInfo]) -> u64 {
    h = mix_hash64(h, slice.len() as u64);
    for info in slice {
        let packed0 = u64::from(info.target as u8)
            | (u64::from(info.format_info.format as u32) << 8)
            | (u64::from(info.format_info.block_width) << 40)
            | (u64::from(info.format_info.block_height) << 48)
            | (u64::from(info.format_info.bytes_per_pixel) << 56);
        let packed1 = u64::from(info.format_info.components)
            | (u64::from(info.is_sampler_only) << 8)
            | (u64::from(info.flags.bits()) << 16);
        let packed2 = u64::from(info.set as u32) | (u64::from(info.binding as u32) << 32);
        let packed3 =
            u64::from(info.array_length as u32) | (u64::from(info.cbuf_slot as u32) << 32);
        h = mix_hash64(h, packed0);
        h = mix_hash64(h, packed1);
        h = mix_hash64(h, packed2);
        h = mix_hash64(h, packed3);
        h = mix_hash64(h, u64::from(info.handle as u32));
    }
    h
}

/// Computes a 64-bit content hash over all graphics stages' texture and image
/// bindings inside `bindings`.
fn hash_graphics_tex_bindings(bindings: &CachedShaderBindings) -> u64 {
    let mut h = 0x517C_C1B7_2722_0A95u64;
    for stage in 0..crate::constants::SHADER_STAGES {
        let tex = bindings
            .texture_bindings
            .get(stage)
            .map_or(&[][..], Vec::as_slice);
        let img = bindings
            .image_bindings
            .get(stage)
            .map_or(&[][..], Vec::as_slice);
        h = hash_texture_binding_slice(h, tex);
        h = hash_texture_binding_slice(h, img);
    }
    h
}

/// Returns `true` when `shared` has byte-for-byte identical texture and image
/// binding descriptors to `bindings` across every graphics stage.
fn shared_bindings_match(shared: &SharedGraphicsBindings, bindings: &CachedShaderBindings) -> bool {
    for stage in 0..crate::constants::SHADER_STAGES {
        let tex = bindings
            .texture_bindings
            .get(stage)
            .map_or(&[][..], Vec::as_slice);
        if shared.texture_bindings(stage) != tex {
            return false;
        }
        let img = bindings
            .image_bindings
            .get(stage)
            .map_or(&[][..], Vec::as_slice);
        if shared.image_bindings(stage) != img {
            return false;
        }
    }
    true
}

/// Global `Weak`-backed interner deduplicating identical [`SharedGraphicsBindings`]
/// across sync, async, Ampere-mesh, and disk-cache-loaded graphics programs so
/// `StateUpdater::update_shader_state`'s `Arc::ptr_eq` check hits across shaders
/// sharing the same texture/image descriptor layout.
static SHARED_GRAPHICS_BINDINGS_INTERNER: LazyLock<
    Mutex<HashMap<u64, Vec<Weak<SharedGraphicsBindings>>>>,
> = LazyLock::new(|| Mutex::new(HashMap::new()));

/// Returns a deduplicated `Arc<SharedGraphicsBindings>` matching `bindings`.
fn intern_shared_graphics_bindings(bindings: &CachedShaderBindings) -> Arc<SharedGraphicsBindings> {
    let hash = hash_graphics_tex_bindings(bindings);
    {
        let mut map = SHARED_GRAPHICS_BINDINGS_INTERNER.lock();
        if let Some(bucket) = map.get_mut(&hash) {
            let mut found = None;
            bucket.retain(|weak| {
                let Some(strong) = weak.upgrade() else {
                    return false;
                };
                if found.is_none() && shared_bindings_match(&strong, bindings) {
                    found = Some(strong);
                }
                true
            });
            if let Some(existing) = found {
                return existing;
            }
        }
    }
    let created = Arc::new(SharedGraphicsBindings::from_cached(bindings));
    let mut map = SHARED_GRAPHICS_BINDINGS_INTERNER.lock();
    let bucket = map.entry(hash).or_default();
    let mut found = None;
    bucket.retain(|weak| {
        let Some(strong) = weak.upgrade() else {
            return false;
        };
        if found.is_none() && shared_bindings_match(&strong, bindings) {
            found = Some(strong);
        }
        true
    });
    if let Some(existing) = found {
        return existing;
    }
    bucket.push(Arc::downgrade(&created));
    created
}

/// Precomputed graphics shader-switch flags derived once when constructing a
/// [`CachedShaderProgram`] so `StateUpdater::update_shader_state` reads all
/// derived per-stage and binding properties in a single copy instead of
/// re-walking `shaders` and `bindings` on every shader switch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct ShaderSwitchSummary {
    /// Whether the vertex stage (`shaders[1]`) reads `gl_InstanceID`.
    pub vs_uses_instance_id: bool,
    /// Whether the vertex stage (`shaders[1]`) reads draw parameters.
    pub vs_uses_draw_parameters: bool,
    /// Clip distances written by the vertex (or Ampere mesh) stage.
    pub vs_clip_distances_written: u8,
    /// Whether the shader specializes transform feedback descriptors.
    pub has_transform_feedback: bool,
    /// Whether any texture or image binding reads its handle from the Ampere
    /// hardware root table.
    pub texture_handles_in_root_table: bool,
    /// Whether any active graphics stage (or Ampere mesh stage) writes
    /// `gl_Layer`.
    pub vtg_writes_rt_layer: bool,
    /// Whether the fragment stage (`shaders[5]`) reads `gl_FragCoord`.
    pub fs_uses_frag_coord: bool,
    /// Whether this program runs through `ampere_mesh` or `vertex_as_compute`.
    pub is_compute_emulated_graphics: bool,
    /// Whether the specialization state queries the draw's primitive topology.
    pub is_primitive_topology_queried: bool,
}

/// Flattened descriptor-read metadata for one graphics shader storage buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpSbEntry {
    /// Graphics shader stage index (`0..SHADER_STAGES`).
    pub stage: u8,
    /// Constant-buffer slot holding the storage buffer descriptor.
    pub cb_slot: u8,
    /// Storage buffer binding slot index.
    pub slot_idx: u8,
    /// Buffer access flags (`READ` / `WRITE`).
    pub flags: BufferUsageFlags,
    /// Word offset inside the descriptor constant buffer or root table.
    pub sb_cb_offset: u16,
    /// `0` = in `bulk0`, `1` = in `bulk1`, `2` = root table, `3` = unbatched CB read.
    pub source_kind: u8,
}

/// Precomputed flattened SSBO descriptor layout and up to two bulk-readable CB
/// spans stored directly on [`CachedShaderProgram`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpSbLayout {
    /// Graphics stage of primary bulk CB span (`u8::MAX` when unused).
    pub s0_stage: u8,
    /// Constant-buffer slot of primary bulk CB span (`u8::MAX` when unused).
    pub s0_slot: u8,
    /// Inclusive byte start of primary bulk CB span.
    pub s0_min: u64,
    /// Exclusive byte end of primary bulk CB span.
    pub s0_end: u64,
    /// Graphics stage of secondary bulk CB span (`u8::MAX` when unused).
    pub s1_stage: u8,
    /// Constant-buffer slot of secondary bulk CB span (`u8::MAX` when unused).
    pub s1_slot: u8,
    /// Inclusive byte start of secondary bulk CB span.
    pub s1_min: u64,
    /// Exclusive byte end of secondary bulk CB span.
    pub s1_end: u64,
    /// Whether the program has more than [`CachedShaderProgram::MAX_GP_SB_SNAP`] SSBOs.
    pub overflow: bool,
    /// Flattened descriptor entries in stage/binding order.
    pub entries: Box<[GpSbEntry]>,
}

impl Default for GpSbLayout {
    fn default() -> Self {
        Self {
            s0_stage: u8::MAX,
            s0_slot: u8::MAX,
            s0_min: u64::MAX,
            s0_end: 0,
            s1_stage: u8::MAX,
            s1_slot: u8::MAX,
            s1_min: u64::MAX,
            s1_end: 0,
            overflow: false,
            entries: Box::new([]),
        }
    }
}

impl GpSbLayout {
    /// Builds the flattened graphics SSBO layout once from compiled graphics stages.
    fn from_shaders(shaders: &[Option<CachedShaderStage>], stage_mask: u8) -> Self {
        let mut layout = Self::default();
        if stage_mask == 0 {
            return layout;
        }
        let mut entries = Vec::new();
        for stage in 0..crate::constants::SHADER_STAGES {
            if stage_mask & (1u8 << stage) == 0 {
                continue;
            }
            let Some(info) = shaders
                .get(stage + 1)
                .and_then(Option::as_ref)
                .and_then(|s| s.info.as_ref())
            else {
                continue;
            };
            let stg_u8 = stage as u8;
            for sb in &info.s_buffers {
                if entries.len() == CachedShaderProgram::MAX_GP_SB_SNAP {
                    layout.overflow = true;
                    entries.clear();
                    return layout;
                }
                let source_kind =
                    if i32::from(sb.sb_cb_slot) == crate::constants::AMPERE_ROOT_TABLE_SLOT {
                        2
                    } else {
                        let cb_u8 = sb.sb_cb_slot;
                        let off = u64::from(sb.sb_cb_offset) * 4;
                        let end = off.saturating_add(16);
                        if layout.s0_stage == u8::MAX {
                            layout.s0_stage = stg_u8;
                            layout.s0_slot = cb_u8;
                            layout.s0_min = off;
                            layout.s0_end = end;
                            0
                        } else if layout.s0_stage == stg_u8 && layout.s0_slot == cb_u8 {
                            let new_min = layout.s0_min.min(off);
                            let new_end = layout.s0_end.max(end);
                            if new_end - new_min <= CachedShaderProgram::GP_SB_BULK_CAP as u64 {
                                layout.s0_min = new_min;
                                layout.s0_end = new_end;
                                0
                            } else {
                                3
                            }
                        } else if layout.s1_stage == u8::MAX {
                            layout.s1_stage = stg_u8;
                            layout.s1_slot = cb_u8;
                            layout.s1_min = off;
                            layout.s1_end = end;
                            1
                        } else if layout.s1_stage == stg_u8 && layout.s1_slot == cb_u8 {
                            let new_min = layout.s1_min.min(off);
                            let new_end = layout.s1_end.max(end);
                            if new_end - new_min <= CachedShaderProgram::GP_SB_BULK_CAP as u64 {
                                layout.s1_min = new_min;
                                layout.s1_end = new_end;
                                1
                            } else {
                                3
                            }
                        } else {
                            3
                        }
                    };
                entries.push(GpSbEntry {
                    stage: stg_u8,
                    cb_slot: sb.sb_cb_slot,
                    slot_idx: sb.slot,
                    flags: sb.flags,
                    sb_cb_offset: sb.sb_cb_offset,
                    source_kind,
                });
            }
        }
        layout.entries = entries.into_boxed_slice();
        layout
    }
}

/// Bitmasks of the graphics stages that have any buffer binding descriptors.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NonemptyStages {
    /// Bitmask of graphics stages with non-empty storage buffer bindings.
    pub storage: u8,
    /// Bitmask of graphics stages with non-empty constant buffer bindings.
    pub uniform: u8,
}

impl NonemptyStages {
    /// Computes stage occupancy bitmasks for `bindings`.
    #[must_use]
    pub fn of(bindings: &CachedShaderBindings) -> Self {
        let mask = |stages: &[Vec<BufferDescriptor>]| {
            (0..crate::constants::SHADER_STAGES)
                .filter(|&stage| !stages[stage].is_empty())
                .fold(0u8, |mask, stage| mask | (1u8 << stage))
        };
        Self {
            storage: mask(&bindings.storage_buffer_bindings),
            uniform: mask(&bindings.constant_buffer_bindings),
        }
    }
}

/// Precomputed per-stage graphics buffer binding metadata stored directly on
/// [`CachedShaderProgram`] so shader switches skip unchanged stages in one
/// `u64` compare and apply changed stages from pre-resolved `(BufferDescriptor, u64)`
/// slices without calling `host_program.ubo_used_sizes()` on every switch.
#[derive(Clone, Debug)]
pub struct PrecomputedGpBufBindings {
    /// Bitmasks of graphics stages with non-empty storage/uniform bindings.
    pub nonempty: NonemptyStages,
    /// Whole-program 128-bit layout hash (`(0, 0)` for compute).
    pub layout_hash: (u64, u64),
    /// Per-stage 64-bit hash of `storage_buffer_bindings[stage]` (`0` = empty stage,
    /// never `u64::MAX`).
    pub storage_stage_hashes: [u64; crate::constants::SHADER_STAGES],
    /// Per-stage 64-bit hash of `constant_buffer_bindings[stage]` paired with
    /// resolved UBO sync limits (`0` = empty stage, never `u64::MAX`).
    pub uniform_stage_hashes: [u64; crate::constants::SHADER_STAGES],
    /// Per-stage active storage buffer slot mask.
    pub storage_active_slot_mask: [u32; crate::constants::SHADER_STAGES],
    /// Per-stage active uniform buffer slot mask.
    pub uniform_active_slot_mask: [u32; crate::constants::SHADER_STAGES],
    /// Precomputed per-stage reverse map `slot_idx -> binding_idx` (`u8::MAX` if unused)
    /// for storage buffer bindings, skipping `rebuild_slot_to_binding()` on switches.
    pub storage_slot_to_binding: [[u8; 32]; crate::constants::SHADER_STAGES],
    /// Precomputed per-stage `has_aliased_slots` flag for storage buffer bindings.
    pub storage_has_aliased_slots: [bool; crate::constants::SHADER_STAGES],
    /// Precomputed per-stage reverse map `slot_idx -> binding_idx` (`u8::MAX` if unused)
    /// for uniform buffer bindings, skipping `rebuild_slot_to_binding()` on switches.
    pub uniform_slot_to_binding: [[u8; 32]; crate::constants::SHADER_STAGES],
    /// Precomputed per-stage `has_aliased_slots` flag for uniform buffer bindings.
    pub uniform_has_aliased_slots: [bool; crate::constants::SHADER_STAGES],
    /// Pre-resolved `(BufferDescriptor, sync_limit)` slices per graphics stage.
    pub resolved_uniforms: [Box<[(BufferDescriptor, u64)]>; crate::constants::SHADER_STAGES],
    /// Whether `resolved_uniforms` was built with `ubo_used_sizes = None`.
    pub uses_no_sizes: bool,
}

impl Default for PrecomputedGpBufBindings {
    fn default() -> Self {
        Self {
            nonempty: NonemptyStages::default(),
            layout_hash: (0, 0),
            storage_stage_hashes: [0; crate::constants::SHADER_STAGES],
            uniform_stage_hashes: [0; crate::constants::SHADER_STAGES],
            storage_active_slot_mask: [0; crate::constants::SHADER_STAGES],
            uniform_active_slot_mask: [0; crate::constants::SHADER_STAGES],
            storage_slot_to_binding: [[u8::MAX; 32]; crate::constants::SHADER_STAGES],
            storage_has_aliased_slots: [false; crate::constants::SHADER_STAGES],
            uniform_slot_to_binding: [[u8::MAX; 32]; crate::constants::SHADER_STAGES],
            uniform_has_aliased_slots: [false; crate::constants::SHADER_STAGES],
            resolved_uniforms: Default::default(),
            uses_no_sizes: false,
        }
    }
}

impl PrecomputedGpBufBindings {
    /// Precomputes stage hashes, active slot masks, slot-to-binding reverse maps,
    /// and resolved uniform limits once at program construction.
    #[must_use]
    pub fn from_bindings(bindings: &CachedShaderBindings, ubo_used_sizes: Option<&[u32]>) -> Self {
        let nonempty = NonemptyStages::of(bindings);
        let mut storage_stage_hashes = [0u64; crate::constants::SHADER_STAGES];
        let mut uniform_stage_hashes = [0u64; crate::constants::SHADER_STAGES];
        let mut storage_active_slot_mask = [0u32; crate::constants::SHADER_STAGES];
        let mut uniform_active_slot_mask = [0u32; crate::constants::SHADER_STAGES];
        let mut storage_slot_to_binding = [[u8::MAX; 32]; crate::constants::SHADER_STAGES];
        let mut storage_has_aliased_slots = [false; crate::constants::SHADER_STAGES];
        let mut uniform_slot_to_binding = [[u8::MAX; 32]; crate::constants::SHADER_STAGES];
        let mut uniform_has_aliased_slots = [false; crate::constants::SHADER_STAGES];
        let mut resolved_uniforms: [Box<[(BufferDescriptor, u64)]>;
            crate::constants::SHADER_STAGES] = Default::default();
        let mut whole = (0x243F_6A88_85A3_08D3u64, 0x1319_8A2E_0370_7344u64);

        for stage in 0..crate::constants::SHADER_STAGES {
            let sb = &bindings.storage_buffer_bindings[stage];
            if !sb.is_empty() {
                let mut sh = mix_hash64(0x9E37_79B9_7F4A_7C15u64, sb.len() as u64);
                let mut mask = 0u32;
                let s_map = &mut storage_slot_to_binding[stage];
                let mut s_aliased = false;
                for (i, desc) in sb.iter().enumerate() {
                    let slot_idx = usize::from(desc.slot);
                    if slot_idx < 32 {
                        mask |= 1u32 << slot_idx;
                    } else {
                        mask = u32::MAX;
                    }
                    if !s_aliased {
                        if slot_idx >= 32 || i >= 254 || s_map[slot_idx] != u8::MAX {
                            s_aliased = true;
                        } else {
                            s_map[slot_idx] = i as u8;
                        }
                    }
                    sh = mix_hash64(
                        sh,
                        u64::from(desc.binding as u32) | (u64::from(desc.slot) << 32),
                    );
                }
                if sh == 0 || sh == u64::MAX {
                    sh = 1;
                }
                storage_stage_hashes[stage] = sh;
                storage_active_slot_mask[stage] = mask;
                storage_has_aliased_slots[stage] = s_aliased;
            }
            mix_hash128(&mut whole, ((stage as u64) << 56) | (sb.len() as u64));
            mix_hash128(&mut whole, storage_stage_hashes[stage]);

            let cb = &bindings.constant_buffer_bindings[stage];
            if !cb.is_empty() {
                let mut uh = mix_hash64(0xBF58_476D_1CE4_E5B9u64, cb.len() as u64);
                let mut mask = 0u32;
                let u_map = &mut uniform_slot_to_binding[stage];
                let mut u_aliased = false;
                let mut resolved = Vec::with_capacity(cb.len());
                for (i, &desc) in cb.iter().enumerate() {
                    let slot_idx = usize::from(desc.slot);
                    if slot_idx < 32 {
                        mask |= 1u32 << slot_idx;
                    } else {
                        mask = u32::MAX;
                    }
                    if !u_aliased {
                        if slot_idx >= 32 || i >= 254 || u_map[slot_idx] != u8::MAX {
                            u_aliased = true;
                        } else {
                            u_map[slot_idx] = i as u8;
                        }
                    }
                    let limit = ubo_used_sizes
                        .and_then(|sizes| {
                            usize::try_from(desc.binding)
                                .ok()
                                .and_then(|b| sizes.get(b).copied())
                                .filter(|&sz| sz > 0 && sz < 65536)
                                .map(u64::from)
                        })
                        .unwrap_or(u64::MAX);
                    uh = mix_hash64(
                        uh,
                        u64::from(desc.binding as u32) | (u64::from(desc.slot) << 32),
                    );
                    uh = mix_hash64(uh, limit);
                    resolved.push((desc, limit));
                }
                if uh == 0 || uh == u64::MAX {
                    uh = 1;
                }
                uniform_stage_hashes[stage] = uh;
                uniform_active_slot_mask[stage] = mask;
                uniform_has_aliased_slots[stage] = u_aliased;
                resolved_uniforms[stage] = resolved.into_boxed_slice();
            }
            mix_hash128(
                &mut whole,
                0x8000_0000_0000_0000u64 | ((stage as u64) << 56) | (cb.len() as u64),
            );
            mix_hash128(&mut whole, uniform_stage_hashes[stage]);
        }

        let layout_hash = if whole == (0, 0) { (1, 0) } else { whole };
        Self {
            nonempty,
            layout_hash,
            storage_stage_hashes,
            uniform_stage_hashes,
            storage_active_slot_mask,
            uniform_active_slot_mask,
            storage_slot_to_binding,
            storage_has_aliased_slots,
            uniform_slot_to_binding,
            uniform_has_aliased_slots,
            resolved_uniforms,
            uses_no_sizes: ubo_used_sizes.is_none(),
        }
    }
}

/// Compiled Ampere (`NVC797`) Task + Mesh compute-emulated pipeline metadata.
#[derive(Clone)]
pub struct AmpereMeshProgram {
    /// Optional Task (Mesh Init) compute shader.
    pub task_as_compute: Option<ShaderAsCompute>,
    /// Mesh compute shader.
    pub mesh_as_compute: ShaderAsCompute,
    /// Rasterization primitive topology emitted to the passthrough VS.
    pub out_topology: PrimitiveTopology,
    /// Maximum vertices per Mesh workgroup.
    pub max_vertices: u32,
    /// Maximum primitives per Mesh workgroup.
    pub max_primitives: u32,
    /// Vertices per output primitive (`1`, `2`, or `3`).
    pub indices_per_prim: u32,
    /// Flat `u32` words per emitted corner vertex in `SB 0`.
    pub record_words: u32,
    /// Task -> Mesh payload stride in `u32` words in `SB 2`.
    pub payload_stride_words: u32,
    /// Clip distances written by the Mesh shader (`0..8`).
    pub clip_distances_written: u8,
    /// Whether the Mesh shader outputs `gl_Layer`.
    pub uses_rt_layer: bool,
}

/// Maximum byte span covered by the primary compute storage-buffer descriptor bulk read.
pub const COMPUTE_SB_BULK_CAP: usize = 4096;
/// Maximum byte span covered by the secondary compute storage-buffer descriptor bulk read.
pub const COMPUTE_SB_BULK2_CAP: usize = 2048;

/// Source of one 16-byte compute storage-buffer descriptor inside [`ComputeSbBulkPlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputeSbDescSource {
    /// Descriptor lies at `[rel..rel + 16]` inside the primary bulk read buffer.
    Primary(u16),
    /// Descriptor lies at `[rel..rel + 16]` inside the secondary bulk read buffer.
    Secondary(u16),
    /// Descriptor must be read directly from its constant buffer at dispatch time.
    Direct,
}

/// Precomputed constant-buffer bulk-read plan for a compute shader's storage
/// buffer descriptors (`info.s_buffers`).
///
/// Built once at [`CachedShaderProgram::new`] so compute dispatches skip
/// per-dispatch `info.s_buffers` span scanning and can compare/decode
/// descriptors directly out of the bulk read scratch buffers without copying.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ComputeSbBulkPlan {
    /// Primary bulk-read CB slot, or `usize::MAX` when no primary span qualifies.
    pub primary_cb: usize,
    /// Inclusive byte offset of the primary bulk read (`u64::MAX` when inactive).
    pub primary_min: u64,
    /// Exclusive byte offset of the primary bulk read (`0` when inactive).
    pub primary_end: u64,
    /// Secondary bulk-read CB slot, or `usize::MAX` when no secondary span qualifies.
    pub secondary_cb: usize,
    /// Inclusive byte offset of the secondary bulk read (`u64::MAX` when inactive).
    pub secondary_min: u64,
    /// Exclusive byte offset of the secondary bulk read (`0` when inactive).
    pub secondary_end: u64,
    /// Per-`s_buffers` descriptor source (same order/length as `info.s_buffers`).
    pub sources: Vec<ComputeSbDescSource>,
    /// `true` when `s_buffers` is non-empty and every descriptor is covered by
    /// `Primary(_)` or `Secondary(_)`.
    pub all_in_bulk: bool,
}

impl ComputeSbBulkPlan {
    /// Builds a bulk-read plan for `s_buffers` using dense-span thresholds
    /// (`>= 2` descriptors, span `<= cap.min(count * 64)`).
    #[must_use]
    pub fn from_s_buffers(s_buffers: &[BufferDescriptor]) -> Self {
        let mut plan = Self {
            primary_cb: usize::MAX,
            primary_min: u64::MAX,
            primary_end: 0,
            secondary_cb: usize::MAX,
            secondary_min: u64::MAX,
            secondary_end: 0,
            sources: Vec::with_capacity(s_buffers.len()),
            all_in_bulk: false,
        };
        if s_buffers.len() >= 2 {
            let primary = usize::from(s_buffers[0].sb_cb_slot);
            if primary < crate::constants::TOTAL_CP_UNIFORM_BUFFERS {
                let mut min_o = u64::MAX;
                let mut max_e = 0u64;
                let mut primary_cnt = 0u64;
                let mut secondary = usize::MAX;
                let mut min2_o = u64::MAX;
                let mut max2_e = 0u64;
                let mut secondary_cnt = 0u64;
                for sb in s_buffers {
                    let slot_cb = usize::from(sb.sb_cb_slot);
                    let o = u64::from(sb.sb_cb_offset) * 4;
                    if slot_cb == primary {
                        min_o = min_o.min(o);
                        max_e = max_e.max(o.saturating_add(16));
                        primary_cnt += 1;
                    } else if secondary == usize::MAX
                        && slot_cb < crate::constants::TOTAL_CP_UNIFORM_BUFFERS
                    {
                        secondary = slot_cb;
                        min2_o = min2_o.min(o);
                        max2_e = max2_e.max(o.saturating_add(16));
                        secondary_cnt = 1;
                    } else if slot_cb == secondary {
                        min2_o = min2_o.min(o);
                        max2_e = max2_e.max(o.saturating_add(16));
                        secondary_cnt += 1;
                    }
                }
                if primary_cnt >= 2
                    && min_o < max_e
                    && (max_e - min_o) <= (COMPUTE_SB_BULK_CAP as u64).min(primary_cnt * 64)
                {
                    plan.primary_cb = primary;
                    plan.primary_min = min_o;
                    plan.primary_end = max_e;
                }
                if secondary != usize::MAX
                    && secondary_cnt >= 2
                    && min2_o < max2_e
                    && (max2_e - min2_o) <= (COMPUTE_SB_BULK2_CAP as u64).min(secondary_cnt * 64)
                {
                    plan.secondary_cb = secondary;
                    plan.secondary_min = min2_o;
                    plan.secondary_end = max2_e;
                }
            }
        }
        let mut all_in_bulk = !s_buffers.is_empty();
        for sb in s_buffers {
            let slot_cb = usize::from(sb.sb_cb_slot);
            let o = u64::from(sb.sb_cb_offset) * 4;
            if slot_cb == plan.primary_cb
                && o >= plan.primary_min
                && o.saturating_add(16) <= plan.primary_end
            {
                if let Ok(rel) = u16::try_from(o - plan.primary_min) {
                    plan.sources.push(ComputeSbDescSource::Primary(rel));
                    continue;
                }
            }
            if slot_cb == plan.secondary_cb
                && o >= plan.secondary_min
                && o.saturating_add(16) <= plan.secondary_end
            {
                if let Ok(rel) = u16::try_from(o - plan.secondary_min) {
                    plan.sources.push(ComputeSbDescSource::Secondary(rel));
                    continue;
                }
            }
            plan.sources.push(ComputeSbDescSource::Direct);
            all_in_bulk = false;
        }
        plan.all_in_bulk = all_in_bulk;
        plan
    }
}

/// A compiled shader program with its specialization state and cached bindings.
///
/// For graphics shaders, contains one or more shader stages.
/// For compute shaders, contains a single shader stage.
pub struct CachedShaderProgram {
    /// Host shader program object.
    pub host_program: Arc<dyn Program>,
    /// Optional vertex shader converted to compute.
    pub vertex_as_compute: Option<ShaderAsCompute>,
    /// Optional geometry shader converted to compute.
    pub geometry_as_compute: Option<ShaderAsCompute>,
    /// Optional Ampere Task+Mesh compute-emulated pipeline.
    pub ampere_mesh: Option<AmpereMeshProgram>,
    /// GPU state used to create this version of the shader.
    pub specialization_state: ShaderSpecializationState,
    /// Compiled shader for each shader stage.
    pub shaders: Vec<Option<CachedShaderStage>>,
    /// Cached shader bindings, ready for placing into the bindings manager.
    pub bindings: CachedShaderBindings,
    /// Precomputed `Arc`-backed graphics texture/image binding tables for
    /// zero-copy shader switches via `TextureManager::set_graphics_bindings_arc`.
    /// `None` for compute shaders.
    pub shared_graphics_bindings: Option<Arc<SharedGraphicsBindings>>,
    /// Whether any stage in this program uses BDA 2-level page-table global memory ops.
    pub uses_global_bda: bool,
    /// Whether any stage in this program writes/atomics via BDA 2-level page-table global memory ops.
    pub uses_global_bda_write: bool,
    /// Whether any stage in this program uses Ampere Tensor-Core matrix ops (`HMMA` / `IMMA`).
    pub uses_hmma: bool,
    /// Whether this `HMMA` compute upscaler fuses an sRGB -> Linear EOTF onto
    /// its linear output image (e.g. Nintendo Switch 2 1.5x super-resolution on
    /// `R10G10B10A2Unorm`, where Vulkan has no hardware sRGB format).
    pub hmma_srgb_to_linear: bool,
    /// Whether the descriptor of each storage buffer of a compute program can be
    /// a 16-byte NVN one, in the order of its `s_buffers`. Empty for graphics.
    pub compute_ssbo_candidate_nvn_16b: Vec<bool>,
    /// Precomputed constant-buffer bulk-read plan for a compute program's
    /// storage buffer descriptors. Empty for graphics.
    pub(crate) compute_sb_bulk_plan: ComputeSbBulkPlan,
    /// Whether a compute program writes any of its storage buffers.
    pub compute_has_writable_ssbo: bool,
    /// Whether any graphics stage uses storage buffers.
    pub graphics_has_ssbos: bool,
    /// Graphics stages that use storage buffers. Bit `s` is `shaders[s + 1]`.
    pub graphics_ssbo_stage_mask: u8,
    /// Per-stage bitmask of constant buffer slots (`sb.sb_cb_slot < TOTAL_GP_UNIFORM_BUFFERS`)
    /// that supply graphics storage buffer descriptors.
    pub graphics_ssbo_cb_slot_mask: [u32; crate::constants::SHADER_STAGES],
    /// Whether any graphics storage buffer reads its descriptor from the Ampere hardware root table.
    pub graphics_ssbo_uses_root_table: bool,
    /// Whether any graphics storage buffer reads its descriptor from a guest constant buffer.
    pub(crate) graphics_ssbo_uses_cb: bool,
    /// Whether any non-root-table graphics storage buffer reads from a constant buffer slot
    /// outside `0..TOTAL_GP_UNIFORM_BUFFERS`.
    pub graphics_ssbo_has_overflow_cb_slot: bool,
    /// Exact 4-byte word mask of Ampere root-table words read by this program's
    /// graphics storage-buffer descriptors.
    #[cfg(test)]
    pub(crate) graphics_ssbo_rt_word_mask: RtWordMask,
    /// Compact sorted list of 4-byte Ampere root-table word indices read by
    /// this program's graphics storage-buffer descriptors (`[u16::MAX]` when
    /// all words must be tracked; empty when root table is unused).
    pub(crate) graphics_ssbo_rt_word_indices: Box<[u16]>,
    /// Precomputed flattened graphics SSBO descriptor layout and bulk-read spans.
    pub(crate) gp_sb_layout: GpSbLayout,
    /// Precomputed graphics shader-switch flags for `StateUpdater::update_shader_state`.
    pub(crate) switch_summary: ShaderSwitchSummary,
    /// Precomputed per-stage graphics buffer binding hashes, active slot masks,
    /// and resolved `(BufferDescriptor, sync_limit)` slices for zero-vtable
    /// shader switches in `BufferManager::set_graphics_program_buffer_bindings_precomputed`.
    pub(crate) gp_buf_bindings: PrecomputedGpBufBindings,
}

impl CachedShaderProgram {
    /// Maximum byte span covered by one bulk graphics storage-buffer descriptor read.
    pub(crate) const GP_SB_BULK_CAP: usize = 1024;
    /// Maximum graphics storage-buffer descriptors snapshotted per shader.
    pub(crate) const MAX_GP_SB_SNAP: usize = 32;

    /// Creates a new cached shader program.
    #[must_use]
    pub fn new(
        host_program: Arc<dyn Program>,
        specialization_state: ShaderSpecializationState,
        shaders: Vec<Option<CachedShaderStage>>,
    ) -> Self {
        let is_compute = shaders.len() == 1;
        let mut spec_state = specialization_state;
        spec_state.prepare(&shaders);
        let bindings = CachedShaderBindings::new(is_compute, &shaders);
        let shared_graphics_bindings = if is_compute {
            None
        } else {
            Some(intern_shared_graphics_bindings(&bindings))
        };
        let uses_global_bda = shaders.iter().any(|stage| {
            stage
                .as_ref()
                .and_then(|s| s.info.as_ref())
                .is_some_and(|i| i.uses_global_bda)
        });
        let uses_global_bda_write = shaders.iter().any(|stage| {
            stage
                .as_ref()
                .and_then(|s| s.info.as_ref())
                .is_some_and(|i| i.uses_global_bda_write)
        });
        let uses_hmma = shaders.iter().any(|stage| {
            let Some(s) = stage.as_ref() else {
                return false;
            };
            if s.info.as_ref().is_some_and(|i| i.uses_hmma) {
                return true;
            }
            // Fallback for shaders loaded from older disk caches before `uses_hmma`
            // was persisted: detect Ampere 128-bit `HMMA` (`0x23C`) / `IMMA` (`0x237`)
            // instruction opcodes directly in the cached guest binary.
            s.code.as_ref().is_some_and(|code| {
                is_compute
                    && code.chunks_exact(16).any(|inst| {
                        let op = u16::from_le_bytes([inst[0], inst[1]]) & 0x0FFF;
                        op == 0x23C || op == 0x237
                    })
            })
        });

        let hmma_srgb_to_linear = uses_hmma
            && is_compute
            && shaders.first().and_then(|s| s.as_ref()).is_some_and(|s| {
                s.code
                    .as_deref()
                    .is_some_and(Self::detect_ampere_srgb_to_linear)
            });

        let compute_s_buffers = shaders
            .first()
            .filter(|_| is_compute)
            .and_then(|stage| stage.as_ref())
            .and_then(|s| s.info.as_ref())
            .map_or(&[][..], |i| i.s_buffers.as_slice());
        let compute_ssbo_candidate_nvn_16b = Self::find_nvn_16b_candidates(compute_s_buffers);
        let compute_sb_bulk_plan = ComputeSbBulkPlan::from_s_buffers(compute_s_buffers);
        let compute_has_writable_ssbo = compute_s_buffers
            .iter()
            .any(|sb| sb.flags.contains(BufferUsageFlags::WRITE));
        let mut graphics_ssbo_stage_mask = 0u8;
        let mut graphics_ssbo_cb_slot_mask = [0u32; crate::constants::SHADER_STAGES];
        let mut graphics_ssbo_uses_root_table = false;
        let mut graphics_ssbo_uses_cb = false;
        let mut graphics_ssbo_has_overflow_cb_slot = false;
        let mut graphics_ssbo_rt_word_mask = RT_WORDS_NONE;
        if !is_compute {
            for (s, stage) in shaders
                .iter()
                .skip(1)
                .take(crate::constants::SHADER_STAGES)
                .enumerate()
            {
                if let Some(info) = stage.as_ref().and_then(|st| st.info.as_ref()) {
                    if !info.s_buffers.is_empty() {
                        graphics_ssbo_stage_mask |= 1u8 << s;
                        for sb in &info.s_buffers {
                            if i32::from(sb.sb_cb_slot) == crate::constants::AMPERE_ROOT_TABLE_SLOT
                            {
                                graphics_ssbo_uses_root_table = true;
                                graphics_ssbo_rt_word_mask = rt_word_or(
                                    graphics_ssbo_rt_word_mask,
                                    rt_word_range(usize::from(sb.sb_cb_offset), 2),
                                );
                            } else {
                                graphics_ssbo_uses_cb = true;
                                const { assert!(crate::constants::TOTAL_GP_UNIFORM_BUFFERS <= 32) };
                                let slot = usize::from(sb.sb_cb_slot);
                                if slot < crate::constants::TOTAL_GP_UNIFORM_BUFFERS {
                                    graphics_ssbo_cb_slot_mask[s] |= 1u32 << slot;
                                } else {
                                    graphics_ssbo_has_overflow_cb_slot = true;
                                }
                            }
                        }
                    }
                }
            }
        }
        let graphics_ssbo_rt_word_indices =
            if !graphics_ssbo_uses_root_table || rt_word_is_zero(graphics_ssbo_rt_word_mask) {
                Vec::new().into_boxed_slice()
            } else if rt_word_is_all(graphics_ssbo_rt_word_mask) {
                vec![u16::MAX].into_boxed_slice()
            } else {
                let mut indices = Vec::new();
                for (lane, &lane_mask) in graphics_ssbo_rt_word_mask.iter().enumerate() {
                    let mut m = lane_mask;
                    let base = lane << 6;
                    while m != 0 {
                        let w = base | (m.trailing_zeros() as usize);
                        m &= m - 1;
                        indices.push(w as u16);
                    }
                }
                indices.into_boxed_slice()
            };
        let gp_sb_layout = if is_compute {
            GpSbLayout::default()
        } else {
            GpSbLayout::from_shaders(&shaders, graphics_ssbo_stage_mask)
        };
        let switch_summary = Self::compute_switch_summary(&shaders, &bindings, &spec_state);
        let has_graphics_shaders = !is_compute && shaders.iter().any(Option::is_some);
        let gp_buf_bindings = if has_graphics_shaders {
            PrecomputedGpBufBindings::from_bindings(&bindings, host_program.ubo_used_sizes())
        } else {
            PrecomputedGpBufBindings::default()
        };

        Self {
            host_program,
            vertex_as_compute: None,
            geometry_as_compute: None,
            ampere_mesh: None,
            specialization_state: spec_state,
            shaders,
            bindings,
            shared_graphics_bindings,
            uses_global_bda,
            uses_global_bda_write,
            uses_hmma,
            hmma_srgb_to_linear,
            compute_ssbo_candidate_nvn_16b,
            compute_sb_bulk_plan,
            compute_has_writable_ssbo,
            graphics_has_ssbos: graphics_ssbo_stage_mask != 0,
            graphics_ssbo_stage_mask,
            graphics_ssbo_cb_slot_mask,
            graphics_ssbo_uses_root_table,
            graphics_ssbo_uses_cb,
            graphics_ssbo_has_overflow_cb_slot,
            #[cfg(test)]
            graphics_ssbo_rt_word_mask,
            graphics_ssbo_rt_word_indices,
            gp_sb_layout,
            switch_summary,
            gp_buf_bindings,
        }
    }

    /// Computes [`ShaderSwitchSummary`] from compiled stages, bindings, and
    /// specialization state.
    fn compute_switch_summary(
        shaders: &[Option<CachedShaderStage>],
        bindings: &CachedShaderBindings,
        spec_state: &ShaderSpecializationState,
    ) -> ShaderSwitchSummary {
        let vertex_info = shaders
            .get(1)
            .and_then(Option::as_ref)
            .and_then(|stage| stage.info.as_ref());
        let vs_uses_instance_id = vertex_info.is_some_and(|info| info.uses_instance_id);
        let vs_uses_draw_parameters = vertex_info.is_some_and(|info| info.uses_draw_parameters);
        let vs_clip_distances_written = vertex_info.map_or(0, |info| info.clip_distances_written);
        let has_transform_feedback = spec_state.transform_feedback_descriptors.is_some();
        let texture_handles_in_root_table = bindings
            .texture_bindings
            .iter()
            .chain(&bindings.image_bindings)
            .flatten()
            .any(|info| {
                let (texture, sampler) = texture_handle::unpack_slots(info.cbuf_slot, -1);
                texture == crate::constants::AMPERE_ROOT_TABLE_SLOT
                    || sampler == crate::constants::AMPERE_ROOT_TABLE_SLOT
            });
        let vtg_writes_rt_layer = (0..crate::constants::SHADER_STAGES).any(|stage_index| {
            shaders
                .get(stage_index + 1)
                .and_then(Option::as_ref)
                .and_then(|stage| stage.info.as_ref())
                .is_some_and(|info| info.uses_rt_layer)
        });
        let fs_uses_frag_coord = shaders
            .get(5)
            .and_then(Option::as_ref)
            .and_then(|stage| stage.info.as_ref())
            .is_some_and(|info| info.uses_frag_coord);
        let is_primitive_topology_queried = spec_state.is_primitive_topology_queried();

        ShaderSwitchSummary {
            vs_uses_instance_id,
            vs_uses_draw_parameters,
            vs_clip_distances_written,
            has_transform_feedback,
            texture_handles_in_root_table,
            vtg_writes_rt_layer,
            fs_uses_frag_coord,
            is_compute_emulated_graphics: false,
            is_primitive_topology_queried,
        }
    }

    /// Finds the storage buffers whose descriptors can be 16-byte NVN ones.
    ///
    /// Another descriptor 2 or 3 words later means the constant buffer holds
    /// packed 8-byte pointers. So does any descriptor of the driver constant
    /// buffer (slot 0) that is not aligned to 4 words.
    fn find_nvn_16b_candidates(s_buffers: &[BufferDescriptor]) -> Vec<bool> {
        s_buffers
            .iter()
            .map(|sb| {
                let offset = u32::from(sb.sb_cb_offset);
                let mut same_slot = s_buffers
                    .iter()
                    .filter(|other| other.sb_cb_slot == sb.sb_cb_slot)
                    .map(|other| u32::from(other.sb_cb_offset));
                !same_slot
                    .clone()
                    .any(|other| other == offset + 2 || other == offset + 3)
                    && (sb.sb_cb_slot != 0 || same_slot.all(|other| other & 3 == 0))
            })
            .collect()
    }

    /// Scans an Ampere 128-bit compute shader binary for the IEEE sRGB -> Linear
    /// EOTF immediate constants (`0.04045`, `1/12.92`, `2.4`) used in FP16/FP32
    /// ALU instructions (`HSET2`/`HSETP2`/`HMUL2`/`HFMA2`/`FMUL`/`FFMA`/`FSETP`),
    /// returning `true` when at least two distinct sRGB -> Linear constants appear
    /// and no Linear -> sRGB inverse constants (`12.92`, `1/2.4`) appear.
    fn detect_ampere_srgb_to_linear(code: &[u8]) -> bool {
        let mut has_thresh = false;
        let mut has_inv1292 = false;
        let mut has_gamma24 = false;
        let mut has_lin_to_srgb = false;

        for inst in code.chunks_exact(16) {
            let lo = u64::from_le_bytes([
                inst[0], inst[1], inst[2], inst[3], inst[4], inst[5], inst[6], inst[7],
            ]);
            let op = (lo & 0x0fff) as u16;
            let form = (op >> 9) & 7;
            if !matches!(form, 2 | 4) {
                continue;
            }
            let alu_op = op & 0x01ff;
            let imm32 = (lo >> 32) as u32;
            match alu_op {
                // Packed FP16 ALU ops: HADD2, HFMA2, HMUL2, HSET2, HSETP2
                0x030..=0x035 => {
                    for half in [(imm32 & 0xffff) as u16, (imm32 >> 16) as u16] {
                        // Exact FP16 encodings (and ±1 ULP tolerance):
                        //   0.04043579 = 0x292D, 0.07745361 = 0x2CF5, 2.3984375 = 0x40CD
                        //   12.92 = 0x4A76, 1/2.4 = 0x36AB
                        if (0x292c..=0x292e).contains(&half) {
                            has_thresh = true;
                        } else if (0x2cf4..=0x2cf6).contains(&half) {
                            has_inv1292 = true;
                        } else if (0x40cc..=0x40ce).contains(&half) {
                            has_gamma24 = true;
                        } else if (0x4a75..=0x4a77).contains(&half)
                            || (0x36aa..=0x36ac).contains(&half)
                        {
                            has_lin_to_srgb = true;
                        }
                    }
                }
                // FP32 ALU ops: FSETP (0x00b), FMUL (0x020), FADD (0x021), FFMA (0x023)
                0x00b | 0x020 | 0x021 | 0x023 => {
                    let f = f32::from_bits(imm32);
                    if (0.0404..=0.0405).contains(&f) {
                        has_thresh = true;
                    } else if (0.0773..=0.0775).contains(&f) {
                        has_inv1292 = true;
                    } else if (2.395..=2.405).contains(&f) {
                        has_gamma24 = true;
                    } else if (12.91..=12.93).contains(&f) || (0.416..=0.4175).contains(&f) {
                        has_lin_to_srgb = true;
                    }
                }
                _ => {}
            }
        }

        let hits = u8::from(has_thresh) + u8::from(has_inv1292) + u8::from(has_gamma24);
        hits >= 2 && !has_lin_to_srgb
    }

    /// Creates a new cached shader program with vertex/geometry as compute variants.
    #[must_use]
    pub fn with_compute_variants(
        host_program: Arc<dyn Program>,
        vertex_as_compute: Option<ShaderAsCompute>,
        geometry_as_compute: Option<ShaderAsCompute>,
        specialization_state: ShaderSpecializationState,
        shaders: Vec<Option<CachedShaderStage>>,
    ) -> Self {
        let mut program = Self::new(host_program, specialization_state, shaders);
        if vertex_as_compute.is_some() {
            program.switch_summary.is_compute_emulated_graphics = true;
            if program.gp_buf_bindings.layout_hash != (0, 0)
                && !program.gp_buf_bindings.uses_no_sizes
            {
                program.gp_buf_bindings =
                    PrecomputedGpBufBindings::from_bindings(&program.bindings, None);
            }
        }
        program.vertex_as_compute = vertex_as_compute;
        program.geometry_as_compute = geometry_as_compute;
        program
    }

    /// Creates a new cached shader program backed by an Ampere Task/Mesh compute pipeline.
    #[must_use]
    pub fn with_ampere_mesh(
        host_program: Arc<dyn Program>,
        ampere_mesh: AmpereMeshProgram,
        specialization_state: ShaderSpecializationState,
        shaders: Vec<Option<CachedShaderStage>>,
    ) -> Self {
        let mut program = Self::new(host_program, specialization_state, shaders);
        let mesh_bda = ampere_mesh.mesh_as_compute.info.uses_global_bda
            || ampere_mesh
                .task_as_compute
                .as_ref()
                .is_some_and(|t| t.info.uses_global_bda);
        let mesh_bda_write = ampere_mesh.mesh_as_compute.info.uses_global_bda_write
            || ampere_mesh
                .task_as_compute
                .as_ref()
                .is_some_and(|t| t.info.uses_global_bda_write);
        program.uses_global_bda |= mesh_bda;
        program.uses_global_bda_write |= mesh_bda_write;
        program.switch_summary.vs_clip_distances_written = ampere_mesh.clip_distances_written;
        program.switch_summary.vtg_writes_rt_layer |= ampere_mesh.uses_rt_layer;
        program.switch_summary.is_compute_emulated_graphics = true;
        if program.gp_buf_bindings.layout_hash != (0, 0) && !program.gp_buf_bindings.uses_no_sizes {
            program.gp_buf_bindings =
                PrecomputedGpBufBindings::from_bindings(&program.bindings, None);
        }
        program.ampere_mesh = Some(ampere_mesh);
        program
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shader::{GpuChannelComputeState, ShaderSpecializationState};
    use ryujinx_graphics_shader::enums::ShaderStage;
    use ryujinx_graphics_shader::program::ShaderProgramInfo;

    /// Mock program for testing.
    struct MockProgram;
    impl Program for MockProgram {
        fn check_program_link(&self, _blocking: bool) -> ryujinx_graphics_gal::ProgramLinkStatus {
            ryujinx_graphics_gal::ProgramLinkStatus::Success
        }
        fn get_binary(&self) -> Vec<u8> {
            Vec::new()
        }
        fn as_any(&self) -> &dyn core::any::Any {
            self
        }
    }

    fn stage_with_s_buffers(
        stage: ShaderStage,
        s_buffers: Vec<BufferDescriptor>,
    ) -> CachedShaderStage {
        let info = ShaderProgramInfo {
            c_buffers: Vec::new(),
            s_buffers,
            textures: Vec::new(),
            images: Vec::new(),
            stage,
            geometry_vertices_per_primitive: 0,
            geometry_max_output_vertices: 0,
            threads_per_input_primitive: 0,
            uses_frag_coord: false,
            uses_instance_id: false,
            uses_draw_parameters: false,
            uses_rt_layer: false,
            clip_distances_written: 0,
            fragment_output_map: 0,
            uses_global_bda: false,
            uses_global_bda_write: false,
            uses_hmma: false,
        };
        CachedShaderStage {
            info: Some(info),
            code: None,
            cb1_data: None,
        }
    }

    fn compute_program(s_buffers: Vec<BufferDescriptor>) -> CachedShaderProgram {
        let spec = ShaderSpecializationState::new_compute(&GpuChannelComputeState::default());
        let stage = stage_with_s_buffers(ShaderStage::Compute, s_buffers);
        CachedShaderProgram::new(Arc::new(MockProgram), spec, vec![Some(stage)])
    }

    fn sb(cb_slot: u8, cb_offset: u16, flags: BufferUsageFlags) -> BufferDescriptor {
        BufferDescriptor::with_storage(0, 0, 0, cb_slot, cb_offset, flags)
    }

    #[test]
    fn compute_ssbo_metadata_finds_16_byte_descriptors() {
        let none = BufferUsageFlags::empty();

        // 4 words apart, in the driver constant buffer and another one.
        let program = compute_program(vec![sb(0, 0x40, none), sb(0, 0x44, none), sb(2, 8, none)]);
        assert_eq!(program.compute_ssbo_candidate_nvn_16b, [true, true, true]);
        assert!(!program.compute_has_writable_ssbo);
        assert!(!program.graphics_has_ssbos);
        assert_eq!(program.graphics_ssbo_stage_mask, 0);

        // Packed pointers. The last one has no neighbor, so it is only ruled
        // out in slot 0, by the alignment of the others.
        let packed = |slot| vec![sb(slot, 4, none), sb(slot, 6, none), sb(slot, 8, none)];
        let program = compute_program(packed(0));
        assert_eq!(program.compute_ssbo_candidate_nvn_16b, [false; 3]);
        let program = compute_program(packed(2));
        assert_eq!(program.compute_ssbo_candidate_nvn_16b, [false, false, true]);

        // Neighbors in another constant buffer do not matter.
        let program = compute_program(vec![sb(2, 4, none), sb(3, 6, none)]);
        assert_eq!(program.compute_ssbo_candidate_nvn_16b, [true, true]);
    }

    #[test]
    fn compute_ssbo_metadata_finds_writes() {
        let program = compute_program(vec![
            sb(2, 0, BufferUsageFlags::empty()),
            sb(2, 4, BufferUsageFlags::WRITE),
        ]);
        assert!(program.compute_has_writable_ssbo);
        assert!(!compute_program(Vec::new()).compute_has_writable_ssbo);
    }

    #[test]
    fn graphics_ssbo_metadata_has_one_bit_per_stage() {
        let program = |vertex: Vec<BufferDescriptor>, fragment: Vec<BufferDescriptor>| {
            let gs = crate::shader::GpuChannelGraphicsState::default();
            let spec = ShaderSpecializationState::new_graphics(&gs, None, None);
            let shaders = vec![
                None,
                Some(stage_with_s_buffers(ShaderStage::Vertex, vertex)),
                None,
                None,
                None,
                Some(stage_with_s_buffers(ShaderStage::Fragment, fragment)),
            ];
            CachedShaderProgram::new(Arc::new(MockProgram), spec, shaders)
        };
        let written = || vec![sb(0, 0x40, BufferUsageFlags::WRITE)];

        let both = program(written(), written());
        assert!(both.graphics_has_ssbos);
        assert_eq!(both.graphics_ssbo_stage_mask, 0b1_0001);
        // The compute metadata stays empty for graphics programs.
        assert_eq!(both.compute_ssbo_candidate_nvn_16b, [] as [bool; 0]);
        assert!(!both.compute_has_writable_ssbo);

        let fragment_only = program(Vec::new(), written());
        assert_eq!(fragment_only.graphics_ssbo_stage_mask, 0b1_0000);
        let neither = program(Vec::new(), Vec::new());
        assert!(!neither.graphics_has_ssbos);
        assert_eq!(neither.graphics_ssbo_stage_mask, 0);
    }

    #[test]
    fn new_compute_program() {
        let host = Arc::new(MockProgram) as Arc<dyn Program>;
        let cs = GpuChannelComputeState::default();
        let spec = ShaderSpecializationState::new_compute(&cs);
        let shaders = vec![Some(CachedShaderStage::new(None, None, None))];

        let cached = CachedShaderProgram::new(host, spec, shaders);
        assert_eq!(cached.shaders.len(), 1);
        assert!(cached.vertex_as_compute.is_none());
        assert!(cached.geometry_as_compute.is_none());
    }

    #[test]
    fn new_graphics_program() {
        let host = Arc::new(MockProgram) as Arc<dyn Program>;
        let gs = crate::shader::GpuChannelGraphicsState::default();
        let spec = ShaderSpecializationState::new_graphics(&gs, None, None);
        // Graphics: 6 stages (VertexA, Vertex, TessCtrl, TessEval, Geometry, Fragment)
        let shaders = vec![
            None,
            Some(CachedShaderStage::new(None, None, None)),
            None,
            None,
            None,
            None,
        ];

        let cached = CachedShaderProgram::new(host, spec, shaders);
        assert_eq!(cached.shaders.len(), 6);
    }

    #[test]
    fn switch_summary_matches_stage_and_binding_scan_across_combinations() {
        use crate::shader::{ShaderAsCompute, TransformFeedbackDescriptor};
        use ryujinx_graphics_shader::descriptors::TextureDescriptor;
        use ryujinx_graphics_shader::enums::{SamplerType, TextureFormat, TextureUsageFlags};

        fn reference_summary(program: &CachedShaderProgram) -> ShaderSwitchSummary {
            let vertex_info = program
                .shaders
                .get(1)
                .and_then(Option::as_ref)
                .and_then(|stage| stage.info.as_ref());
            let vs_uses_instance_id = vertex_info.is_some_and(|i| i.uses_instance_id);
            let vs_uses_draw_parameters = vertex_info.is_some_and(|i| i.uses_draw_parameters);
            let vs_clip_distances_written = if let Some(ref mesh) = program.ampere_mesh {
                mesh.clip_distances_written
            } else {
                vertex_info.map_or(0, |i| i.clip_distances_written)
            };
            let has_transform_feedback = program
                .specialization_state
                .transform_feedback_descriptors
                .is_some();
            let texture_handles_in_root_table = program
                .bindings
                .texture_bindings
                .iter()
                .chain(&program.bindings.image_bindings)
                .flatten()
                .any(|info| {
                    let (t, s) = texture_handle::unpack_slots(info.cbuf_slot, -1);
                    t == crate::constants::AMPERE_ROOT_TABLE_SLOT
                        || s == crate::constants::AMPERE_ROOT_TABLE_SLOT
                });
            let vtg_writes_rt_layer = if program
                .ampere_mesh
                .as_ref()
                .is_some_and(|m| m.uses_rt_layer)
            {
                true
            } else {
                (0..crate::constants::SHADER_STAGES).any(|s| {
                    program
                        .shaders
                        .get(s + 1)
                        .and_then(Option::as_ref)
                        .and_then(|stage| stage.info.as_ref())
                        .is_some_and(|i| i.uses_rt_layer)
                })
            };
            let fs_uses_frag_coord = program
                .shaders
                .get(5)
                .and_then(Option::as_ref)
                .and_then(|stage| stage.info.as_ref())
                .is_some_and(|i| i.uses_frag_coord);
            let is_compute_emulated_graphics =
                program.ampere_mesh.is_some() || program.vertex_as_compute.is_some();
            let is_primitive_topology_queried =
                program.specialization_state.is_primitive_topology_queried();

            ShaderSwitchSummary {
                vs_uses_instance_id,
                vs_uses_draw_parameters,
                vs_clip_distances_written,
                has_transform_feedback,
                texture_handles_in_root_table,
                vtg_writes_rt_layer,
                fs_uses_frag_coord,
                is_compute_emulated_graphics,
                is_primitive_topology_queried,
            }
        }

        let gs = crate::shader::GpuChannelGraphicsState::default();
        let stage_kinds = [
            ShaderStage::Vertex,
            ShaderStage::TessellationControl,
            ShaderStage::TessellationEvaluation,
            ShaderStage::Geometry,
            ShaderStage::Fragment,
        ];
        let root_slot = crate::constants::AMPERE_ROOT_TABLE_SLOT;

        let empty_shaders = || -> Vec<Option<CachedShaderStage>> { (0..6).map(|_| None).collect() };

        // 1. Sweep all combinations of VS flags, FS frag_coord, TF, and rt_layer stage placement.
        for vs_instance_id in [false, true] {
            for vs_draw_params in [false, true] {
                for fs_frag_coord in [false, true] {
                    for tf in [false, true] {
                        for rt_stage in [None, Some(0usize), Some(2), Some(3), Some(4)] {
                            let mut shaders = empty_shaders();
                            let mut vs = ShaderProgramInfo {
                                stage: ShaderStage::Vertex,
                                uses_instance_id: vs_instance_id,
                                uses_draw_parameters: vs_draw_params,
                                clip_distances_written: if vs_instance_id { 0x3F } else { 0 },
                                ..ShaderProgramInfo::default()
                            };
                            if rt_stage == Some(0) {
                                vs.uses_rt_layer = true;
                            }
                            shaders[1] = Some(CachedShaderStage::new(Some(vs), None, None));
                            if let Some(s) = rt_stage {
                                if s != 0 && s != 4 {
                                    let mid = ShaderProgramInfo {
                                        stage: stage_kinds[s],
                                        uses_rt_layer: true,
                                        ..ShaderProgramInfo::default()
                                    };
                                    shaders[s + 1] =
                                        Some(CachedShaderStage::new(Some(mid), None, None));
                                }
                            }
                            let fs = ShaderProgramInfo {
                                stage: ShaderStage::Fragment,
                                uses_frag_coord: fs_frag_coord,
                                uses_rt_layer: rt_stage == Some(4),
                                ..ShaderProgramInfo::default()
                            };
                            shaders[5] = Some(CachedShaderStage::new(Some(fs), None, None));

                            let tf_descs = tf
                                .then(|| vec![TransformFeedbackDescriptor::new(0, 16, 1, [0; 32])]);
                            let spec = ShaderSpecializationState::new_graphics(&gs, None, tf_descs);
                            let prog =
                                CachedShaderProgram::new(Arc::new(MockProgram), spec, shaders);
                            assert_eq!(prog.switch_summary, reference_summary(&prog));
                        }
                    }
                }
            }
        }

        // 2. Root-table handles in texture slot, packed sampler slot, and image slot.
        let make_tex = |cbuf_slot: i32| {
            TextureDescriptor::new(
                0,
                0,
                SamplerType::TEXTURE_2D,
                TextureFormat::Unknown,
                cbuf_slot,
                0,
                1,
                false,
                TextureUsageFlags::empty(),
            )
        };
        let packed_sampler_root = texture_handle::pack_slots(2, root_slot);
        for (texs, imgs, expect_root) in [
            (vec![make_tex(2)], vec![], false),
            (vec![make_tex(root_slot)], vec![], true),
            (vec![make_tex(packed_sampler_root)], vec![], true),
            (vec![], vec![make_tex(root_slot)], true),
        ] {
            let mut shaders = empty_shaders();
            let fs = ShaderProgramInfo {
                stage: ShaderStage::Fragment,
                textures: texs,
                images: imgs,
                ..ShaderProgramInfo::default()
            };
            shaders[5] = Some(CachedShaderStage::new(Some(fs), None, None));
            let spec = ShaderSpecializationState::new_graphics(&gs, None, None);
            let prog = CachedShaderProgram::new(Arc::new(MockProgram), spec, shaders);
            assert_eq!(
                prog.switch_summary.texture_handles_in_root_table,
                expect_root
            );
            assert_eq!(prog.switch_summary, reference_summary(&prog));
        }

        // 3. `with_compute_variants` and `with_ampere_mesh`.
        let dummy_compute = || {
            ShaderAsCompute {
            host_program: Arc::new(MockProgram),
            info: ShaderProgramInfo::default(),
            reservations:
                ryujinx_graphics_shader::translation::resource_reservations::ResourceReservations::new(
                    false, true,
                ),
        }
        };
        let mut shaders_v = empty_shaders();
        shaders_v[1] = Some(CachedShaderStage::new(
            Some(ShaderProgramInfo {
                stage: ShaderStage::Vertex,
                clip_distances_written: 0x05,
                uses_rt_layer: false,
                ..ShaderProgramInfo::default()
            }),
            None,
            None,
        ));
        let vac_prog = CachedShaderProgram::with_compute_variants(
            Arc::new(MockProgram),
            Some(dummy_compute()),
            None,
            ShaderSpecializationState::new_graphics(&gs, None, None),
            shaders_v,
        );
        assert!(vac_prog.switch_summary.is_compute_emulated_graphics);
        assert_eq!(vac_prog.switch_summary, reference_summary(&vac_prog));

        for (mesh_rt, stage_rt) in [(false, false), (true, false), (false, true)] {
            let mut shaders_m = empty_shaders();
            shaders_m[1] = Some(CachedShaderStage::new(
                Some(ShaderProgramInfo {
                    stage: ShaderStage::Vertex,
                    clip_distances_written: 0x01,
                    uses_rt_layer: stage_rt,
                    ..ShaderProgramInfo::default()
                }),
                None,
                None,
            ));
            let mesh = AmpereMeshProgram {
                task_as_compute: None,
                mesh_as_compute: dummy_compute(),
                out_topology: PrimitiveTopology::Triangles,
                max_vertices: 64,
                max_primitives: 64,
                indices_per_prim: 3,
                record_words: 4,
                payload_stride_words: 0,
                clip_distances_written: 0x0F,
                uses_rt_layer: mesh_rt,
            };
            let prog = CachedShaderProgram::with_ampere_mesh(
                Arc::new(MockProgram),
                mesh,
                ShaderSpecializationState::new_graphics(&gs, None, None),
                shaders_m,
            );
            assert_eq!(prog.switch_summary.vs_clip_distances_written, 0x0F);
            assert_eq!(prog.switch_summary.vtg_writes_rt_layer, mesh_rt || stage_rt);
            assert!(prog.switch_summary.is_compute_emulated_graphics);
            assert_eq!(prog.switch_summary, reference_summary(&prog));
        }
    }

    #[test]
    fn shared_graphics_bindings_precomputed_for_graphics_and_none_for_compute() {
        use ryujinx_graphics_shader::descriptors::TextureDescriptor;
        use ryujinx_graphics_shader::enums::{SamplerType, TextureFormat, TextureUsageFlags};

        let comp = compute_program(Vec::new());
        assert!(comp.shared_graphics_bindings.is_none());

        let gs = crate::shader::GpuChannelGraphicsState::default();
        let mut shaders: Vec<Option<CachedShaderStage>> = (0..6).map(|_| None).collect();
        let fs = ShaderProgramInfo {
            stage: ShaderStage::Fragment,
            textures: vec![TextureDescriptor::new(
                0,
                3,
                SamplerType::TEXTURE_2D,
                TextureFormat::Unknown,
                2,
                1,
                1,
                false,
                TextureUsageFlags::empty(),
            )],
            images: vec![TextureDescriptor::new(
                0,
                1,
                SamplerType::TEXTURE_2D,
                TextureFormat::R8G8B8A8Unorm,
                2,
                5,
                1,
                false,
                TextureUsageFlags::IMAGE_STORE,
            )],
            ..ShaderProgramInfo::default()
        };
        shaders[5] = Some(CachedShaderStage::new(Some(fs), None, None));
        let prog = CachedShaderProgram::new(
            Arc::new(MockProgram),
            ShaderSpecializationState::new_graphics(&gs, None, None),
            shaders,
        );
        let shared = prog
            .shared_graphics_bindings
            .as_ref()
            .expect("graphics shader must precompute shared_graphics_bindings");
        assert_eq!(
            shared.texture_bindings(4),
            prog.bindings.texture_bindings[4].as_slice()
        );
        assert_eq!(
            shared.image_bindings(4),
            prog.bindings.image_bindings[4].as_slice()
        );
        assert_eq!(shared.texture_bindings(0), []);
    }

    #[test]
    fn compute_sb_bulk_plan_covers_dense_primary_and_secondary_cbs() {
        let dense = vec![
            sb(0, 16, BufferUsageFlags::empty()),
            sb(0, 20, BufferUsageFlags::WRITE),
            sb(2, 4, BufferUsageFlags::empty()),
            sb(2, 12, BufferUsageFlags::empty()),
        ];
        let prog = compute_program(dense);
        let plan = &prog.compute_sb_bulk_plan;
        assert_eq!(plan.primary_cb, 0);
        assert_eq!(plan.primary_min, 64);
        assert_eq!(plan.primary_end, 96);
        assert_eq!(plan.secondary_cb, 2);
        assert_eq!(plan.secondary_min, 16);
        assert_eq!(plan.secondary_end, 64);
        assert!(plan.all_in_bulk);
        assert_eq!(
            plan.sources,
            vec![
                ComputeSbDescSource::Primary(0),
                ComputeSbDescSource::Primary(16),
                ComputeSbDescSource::Secondary(0),
                ComputeSbDescSource::Secondary(32),
            ]
        );

        let sparse = vec![
            sb(0, 0, BufferUsageFlags::empty()),
            sb(0, 100, BufferUsageFlags::empty()),
        ];
        let sparse_plan = ComputeSbBulkPlan::from_s_buffers(&sparse);
        assert_eq!(sparse_plan.primary_cb, usize::MAX);
        assert!(!sparse_plan.all_in_bulk);
        assert_eq!(
            sparse_plan.sources,
            vec![ComputeSbDescSource::Direct, ComputeSbDescSource::Direct]
        );
    }

    #[test]
    fn graphics_sb_layout_and_rt_word_mask_precomputed_at_construction() {
        let gs = crate::shader::GpuChannelGraphicsState::default();
        let rt_slot = crate::constants::AMPERE_ROOT_TABLE_SLOT as u8;
        let none = BufferUsageFlags::empty();
        let shaders = vec![
            None,
            Some(stage_with_s_buffers(
                ShaderStage::Vertex,
                vec![
                    sb(rt_slot, 10, none),
                    sb(rt_slot, 14, BufferUsageFlags::WRITE),
                ],
            )),
            None,
            None,
            None,
            None,
        ];
        let prog = CachedShaderProgram::new(
            Arc::new(MockProgram),
            ShaderSpecializationState::new_graphics(&gs, None, None),
            shaders,
        );
        assert!(prog.graphics_has_ssbos);
        assert!(prog.graphics_ssbo_uses_root_table);
        assert!(!prog.graphics_ssbo_uses_cb);
        assert!(!prog.gp_sb_layout.overflow);
        assert_eq!(prog.gp_sb_layout.entries.len(), 2);
        // Words 10..12 and 14..16 only (words 12..14 stay clear!).
        let expected_mask = rt_word_or(rt_word_range(10, 2), rt_word_range(14, 2));
        assert_eq!(prog.graphics_ssbo_rt_word_mask, expected_mask);
        assert_eq!(&*prog.graphics_ssbo_rt_word_indices, &[10, 11, 14, 15]);
        assert_eq!(expected_mask[0] & (1u64 << 12), 0);
        assert_eq!(expected_mask[0] & (1u64 << 13), 0);
    }
}
