// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Support buffer data updater.
//!
//! Wraps a [`BufferUpdater`] and a [`SupportBuffer`] to provide dirty-tracked
//! updates for render scales, viewport data, BGRA flags, alpha test settings,
//! and transform feedback offsets.

use crate::engine::types::SbDescriptor;
use crate::memory::bda_page_table::BdaPageTables;
use crate::memory::buffer_cache::BufferCache;
use crate::memory::buffer_updater::{BufferUpdater, get_element_mut};
use crate::memory::memory_manager::MemoryManager;
use ryujinx_graphics_gal::enums::BufferAccess;
use ryujinx_graphics_gal::{BufferAssignment, BufferHandle, Pipeline, Renderer};
use ryujinx_graphics_shader::constants::{
    FIELD_SIZE, RENDER_SCALE_MAX_COUNT, SupportBuffer, Vector4,
};
use std::mem;
use std::sync::Arc;

/// Number of 4-byte (1-word) generation counters covering the 2048-byte
/// Ampere hardware root table (`c[24..31]`, 512 32-bit words).
pub const ROOT_TABLE_GEN_WORDS: usize = crate::constants::AMPERE_ROOT_TABLE_BYTES / 4;

/// 512-bit bitmask covering every 4-byte word of the 2048-byte Ampere hardware
/// root table (`c[24..31]`).
pub type RtWordMask = [u64; ROOT_TABLE_GEN_WORDS / 64];

/// Empty [`RtWordMask`] selecting zero root-table words.
pub const RT_WORDS_NONE: RtWordMask = [0; ROOT_TABLE_GEN_WORDS / 64];

/// Full [`RtWordMask`] selecting all 512 root-table words.
pub const RT_WORDS_ALL: RtWordMask = [u64::MAX; ROOT_TABLE_GEN_WORDS / 64];

/// Returns an [`RtWordMask`] selecting the single 4-byte root-table word `word`,
/// or [`RT_WORDS_ALL`] if `word` is out of bounds.
#[inline]
#[must_use]
pub const fn rt_word_bit(word: usize) -> RtWordMask {
    if word < ROOT_TABLE_GEN_WORDS {
        let mut mask = RT_WORDS_NONE;
        mask[word >> 6] = 1u64 << (word & 63);
        mask
    } else {
        RT_WORDS_ALL
    }
}

/// Returns an [`RtWordMask`] selecting the half-open 4-byte word range
/// `[start_word, start_word + word_count)`, or [`RT_WORDS_ALL`] on empty or
/// out-of-bounds ranges.
#[inline]
#[must_use]
pub const fn rt_word_range(start_word: usize, word_count: usize) -> RtWordMask {
    let Some(end_word) = start_word.checked_add(word_count) else {
        return RT_WORDS_ALL;
    };
    if word_count == 0 || end_word > ROOT_TABLE_GEN_WORDS {
        return RT_WORDS_ALL;
    }
    let mut mask = RT_WORDS_NONE;
    let mut word = start_word;
    while word < end_word {
        mask[word >> 6] |= 1u64 << (word & 63);
        word += 1;
    }
    mask
}

/// Bitwise OR of two [`RtWordMask`]s.
#[inline]
#[must_use]
pub const fn rt_word_or(a: RtWordMask, b: RtWordMask) -> RtWordMask {
    [
        a[0] | b[0],
        a[1] | b[1],
        a[2] | b[2],
        a[3] | b[3],
        a[4] | b[4],
        a[5] | b[5],
        a[6] | b[6],
        a[7] | b[7],
    ]
}

/// Returns `true` when `mask` selects zero root-table words.
#[inline]
#[must_use]
pub const fn rt_word_is_zero(mask: RtWordMask) -> bool {
    (mask[0] | mask[1] | mask[2] | mask[3] | mask[4] | mask[5] | mask[6] | mask[7]) == 0
}

/// Returns `true` when `mask` selects all 512 root-table words.
#[inline]
#[must_use]
pub const fn rt_word_is_all(mask: RtWordMask) -> bool {
    (mask[0] & mask[1] & mask[2] & mask[3] & mask[4] & mask[5] & mask[6] & mask[7]) == u64::MAX
}

/// Folds the per-4-byte root-table word generations selected by `rt_mask` into
/// one compact `u64` stamp.
#[inline]
#[must_use]
#[allow(clippy::cast_lossless)]
pub const fn fold_rt_word_stamp(
    rt_mask: RtWordMask,
    root_table_gen: u64,
    word_gens: Option<&[u32; ROOT_TABLE_GEN_WORDS]>,
) -> u64 {
    if rt_word_is_zero(rt_mask) {
        return 0;
    }
    if rt_word_is_all(rt_mask) {
        return root_table_gen;
    }
    let Some(word_gens) = word_gens else {
        return root_table_gen;
    };
    let mut h = 0x517C_C1B7_2722_0A95u64;
    let mut total_bits = 0u32;
    let mut single_word = 0usize;
    let mut lane = 0usize;
    while lane < 8 {
        let mut m = rt_mask[lane];
        if m != 0 {
            total_bits += m.count_ones();
            let base = lane << 6;
            if total_bits == 1 {
                single_word = base | (m.trailing_zeros() as usize);
            }
            while m != 0 {
                let w = base | (m.trailing_zeros() as usize);
                m &= m - 1;
                h = (h
                    ^ (word_gens[w] as u64)
                        .wrapping_add((w as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)))
                .wrapping_mul(0xBF58_476D_1CE4_E5B9);
                h ^= h >> 27;
            }
        }
        lane += 1;
    }
    if total_bits == 1 {
        return word_gens[single_word] as u64;
    }
    h
}

/// Folds the per-4-byte root-table word generations at the pre-extracted sorted
/// `word_indices` (`< ROOT_TABLE_GEN_WORDS`, or sentinel `u16::MAX` for all
/// words) into one compact `u64` stamp matching [`fold_rt_word_stamp`].
#[inline]
#[must_use]
pub fn fold_rt_word_indices(
    word_indices: &[u16],
    root_table_gen: u64,
    word_gens: &[u32; ROOT_TABLE_GEN_WORDS],
) -> u64 {
    match word_indices {
        [] => 0,
        &[w] => {
            let idx = usize::from(w);
            if idx < ROOT_TABLE_GEN_WORDS {
                u64::from(word_gens[idx])
            } else {
                root_table_gen
            }
        }
        _ => {
            let mut h = 0x517C_C1B7_2722_0A95u64;
            for &w in word_indices {
                let idx = usize::from(w);
                if idx >= ROOT_TABLE_GEN_WORDS {
                    return root_table_gen;
                }
                h = (h ^ u64::from(word_gens[idx])
                    .wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)))
                .wrapping_mul(0xBF58_476D_1CE4_E5B9);
                h ^= h >> 27;
            }
            h
        }
    }
}

/// Size of one `i32` in bytes.
const SIZEOF_INT: i32 = mem::size_of::<i32>() as i32;

/// Number of live address-space BDA page tables retained before
/// `BdaPageTables::make_room` can evict an active table (matches
/// `bda_page_table::MAX_ADDRESS_SPACES`).
const MAX_TRACKED_BDA_ADDRESS_SPACES: usize = 8;

/// Support buffer data updater.
///
/// Tracks modifications to a [`SupportBuffer`] and uploads dirty regions
/// to the GPU via a [`BufferUpdater`].
pub struct SupportBufferUpdater {
    updater: BufferUpdater,
    data: SupportBuffer,
    /// This is shared by all channels, whose address spaces may differ.
    bda_page_tables: BdaPageTables,
    /// Distinct [`MemoryManager::id`]s currently known to have a live BDA page
    /// table without eviction risk.
    bda_known_mm_ids: [u64; MAX_TRACKED_BDA_ADDRESS_SPACES],
    /// Number of valid entries in `bda_known_mm_ids`.
    bda_known_mm_count: u8,
    /// Monotonic generation bumped whenever `bda_page_tables` is disposed or
    /// sees more than [`MAX_TRACKED_BDA_ADDRESS_SPACES`] distinct address spaces
    /// (allowing `BdaPageTables::make_room` to evict a live table).
    bda_evict_gen: u64,
    /// Streaming ring uploader for the Ampere (`NVC797`) hardware root table
    /// (`c[24..31]`, 8 x 256-byte push-constant blocks).
    root_table_updater: BufferUpdater,
    /// CPU mirror of the 8 Ampere hardware root tables (`2048` bytes), shared
    /// with its snapshots until the next write.
    root_table_data: Arc<[u8; crate::constants::AMPERE_ROOT_TABLE_BYTES]>,
    /// What the root table was when it was last uploaded, if `is_root_table_uploaded`.
    /// Words that were changed back since then do not have to be uploaded.
    root_table_uploaded: Box<[u8; crate::constants::AMPERE_ROOT_TABLE_BYTES]>,
    /// Whether the host has `root_table_uploaded` bound.
    is_root_table_uploaded: bool,
    /// Advances whenever a word of `root_table_data` changes.
    root_table_generation: u64,
    /// Per-4-byte (1-word) generations covering `root_table_data` so per-draw
    /// push-constant updates to one word (e.g. a matrix or uniform scalar) do
    /// not invalidate Tier-1 settled texture/image handles or SSBO pointers
    /// stored in neighboring words — even within the same 16-byte chunk.
    ///
    /// Narrowed to `u32` (2 KiB total, 32 cache lines) with wrapping-safe
    /// non-zero increments after initialization.
    root_table_word_gens: [u32; ROOT_TABLE_GEN_WORDS],
    /// Selected Ampere root table index (`0..8`) from `NVC797_SET_ROOT_TABLE_SELECTOR`.
    root_table_index: usize,
    /// Current byte offset (`0..256`) within `root_table_index`, auto-incremented by
    /// `NVC797_LOAD_ROOT_TABLE`.
    root_table_offset: usize,
    /// Whether this channel has activated the Ampere root table (`is_ampere` or root-table writes).
    root_table_active: bool,
    /// Monotonic 256-byte-aligned high-water byte offset written into
    /// `root_table_data` across the session (capped at `AMPERE_ROOT_TABLE_BYTES`),
    /// allowing `commit` to upload only `0..root_table_high_water` while
    /// preserving the zero-tail invariant across wrapped ring slots.
    root_table_high_water: usize,
    /// Uniform buffer binding of the root table, resolved from the (immutable)
    /// host capabilities by the first upload.
    root_table_binding: Option<i32>,
    /// Reusable device-local scratch buffer backing compute shared memory when a
    /// shader requests more than the host's `maxComputeSharedMemorySize` (e.g. 48 KiB
    /// Switch 2 DLSS / MKW kernels on 32 KiB Intel Iris Xe).
    shared_mem_scratch_handle: BufferHandle,
    shared_mem_scratch_bda: u64,
    shared_mem_scratch_size: u64,
}

impl SupportBufferUpdater {
    /// Creates a new support buffer updater with default render scales of 1.0.
    #[must_use]
    pub fn new() -> Self {
        let default_scale = Vector4 {
            x: 1.0f32,
            y: 0.0,
            z: 0.0,
            w: 0.0,
        };

        let mut me = Self {
            updater: BufferUpdater::new(),
            data: SupportBuffer {
                fragment_alpha_test: Vector4::default(),
                fragment_is_bgra: [Vector4::default(); 8],
                viewport_inverse: Vector4::default(),
                viewport_size: Vector4::default(),
                fragment_render_scale_count: Vector4::default(),
                render_scale: [default_scale; RENDER_SCALE_MAX_COUNT],
                tfe_offset: Vector4::default(),
                tfe_vertex_count: Vector4::default(),
                bda_page_table_addr: Vector4::default(),
                shared_mem_scratch_addr: Vector4::default(),
                tess_outer_level: Vector4 {
                    x: 1.0,
                    y: 1.0,
                    z: 1.0,
                    w: 1.0,
                },
                tess_inner_level: Vector4 {
                    x: 1.0,
                    y: 1.0,
                    z: 0.0,
                    w: 0.0,
                },
            },
            bda_page_tables: BdaPageTables::default(),
            bda_known_mm_ids: [0; MAX_TRACKED_BDA_ADDRESS_SPACES],
            bda_known_mm_count: 0,
            bda_evict_gen: 0,
            root_table_updater: BufferUpdater::new(),
            root_table_data: Arc::new([0u8; crate::constants::AMPERE_ROOT_TABLE_BYTES]),
            root_table_uploaded: Box::new([0u8; crate::constants::AMPERE_ROOT_TABLE_BYTES]),
            is_root_table_uploaded: false,
            root_table_generation: 0,
            root_table_word_gens: [0; ROOT_TABLE_GEN_WORDS],
            root_table_index: 0,
            root_table_offset: 0,
            root_table_active: false,
            root_table_high_water: 0,
            root_table_binding: None,
            shared_mem_scratch_handle: BufferHandle::NULL,
            shared_mem_scratch_bda: 0,
            shared_mem_scratch_size: 0,
        };
        me.dirty_render_scale(0, RENDER_SCALE_MAX_COUNT as i32);
        me.updater.mark_dirty(
            SupportBuffer::TESS_OUTER_LEVEL_OFFSET as i32,
            (FIELD_SIZE * 2) as i32,
        );
        me
    }

    /// Returns the underlying buffer handle.
    #[must_use]
    pub const fn handle(&self) -> ryujinx_graphics_gal::BufferHandle {
        self.updater.handle()
    }

    // -- private dirty helpers --

    const fn dirty_fragment_render_scale_count(&mut self) {
        self.updater.mark_dirty(
            SupportBuffer::FRAGMENT_RENDER_SCALE_COUNT_OFFSET as i32,
            SIZEOF_INT,
        );
    }

    const fn dirty_generic_field<T>(&mut self, base_offset: usize, offset: i32, count: i32) {
        let elem_size = mem::size_of::<T>() as i32;
        self.updater
            .mark_dirty(base_offset as i32 + offset * elem_size, count * elem_size);
    }

    const fn dirty_render_scale(&mut self, offset: i32, count: i32) {
        self.dirty_generic_field::<Vector4<f32>>(
            SupportBuffer::GRAPHICS_RENDER_SCALE_OFFSET,
            offset,
            count,
        );
    }

    const fn dirty_fragment_is_bgra(&mut self, offset: i32, count: i32) {
        self.dirty_generic_field::<Vector4<i32>>(
            SupportBuffer::FRAGMENT_IS_BGRA_OFFSET,
            offset,
            count,
        );
    }

    // -- public API --

    /// Returns the currently configured output render target scale (`render_scale[0].x`).
    #[inline]
    #[must_use]
    pub const fn render_target_scale(&self) -> f32 {
        self.data.render_scale[0].x
    }

    /// Sets the scale of all output render targets.
    pub fn set_render_target_scale(&mut self, scale: f32) {
        if self.data.render_scale[0].x != scale {
            self.data.render_scale[0].x = scale;
            self.dirty_render_scale(0, 1);
        }
    }

    /// Updates the render scale for a shader input texture or image.
    pub fn update_render_scale(&mut self, index: usize, scale: f32) {
        if self.data.render_scale[1 + index].x != scale {
            self.data.render_scale[1 + index].x = scale;
            self.dirty_render_scale((1 + index) as i32, 1);
        }
    }

    /// Updates the render scale fragment count.
    pub const fn update_render_scale_fragment_count(
        &mut self,
        total_count: i32,
        fragment_count: i32,
    ) {
        if fragment_count != total_count
            && fragment_count != self.data.fragment_render_scale_count.x
        {
            self.data.fragment_render_scale_count.x = fragment_count;
            self.dirty_fragment_render_scale_count();
        }
    }

    /// Sets whether the format of a render target is BGRA.
    pub fn set_render_target_is_bgra(&mut self, index: usize, is_bgra: bool) {
        let current_is_bgra = self.data.fragment_is_bgra[index].x != 0;
        if current_is_bgra != is_bgra {
            self.data.fragment_is_bgra[index].x = i32::from(is_bgra);
            self.dirty_fragment_is_bgra(index as i32, 1);
        }
    }

    /// Sets whether a viewport has transform disabled.
    pub fn set_viewport_transform_disable(
        &mut self,
        viewport_width: f32,
        viewport_height: f32,
        scale: f32,
        disable_transform: bool,
    ) {
        let disable_transform_f = if disable_transform { 1.0f32 } else { 0.0f32 };
        if self.data.viewport_inverse.w != disable_transform_f || disable_transform {
            let new_inv = Vector4 {
                x: scale * 2.0 / viewport_width,
                y: scale * 2.0 / viewport_height,
                z: 1.0,
                w: disable_transform_f,
            };
            if self.data.viewport_inverse != new_inv {
                self.data.viewport_inverse = new_inv;
                self.updater.mark_dirty(
                    SupportBuffer::VIEWPORT_INVERSE_OFFSET as i32,
                    FIELD_SIZE as i32,
                );
            }
        }
    }

    /// Sets the viewport size.
    pub fn set_viewport_size(&mut self, viewport_width: f32, viewport_height: f32) {
        if self.data.viewport_size.x != viewport_width
            || self.data.viewport_size.y != viewport_height
        {
            self.data.viewport_size = Vector4 {
                x: viewport_width,
                y: viewport_height,
                z: 1.0,
                w: 0.0,
            };
            self.updater.mark_dirty(
                SupportBuffer::VIEWPORT_SIZE_OFFSET as i32,
                FIELD_SIZE as i32,
            );
        }
    }

    /// Sets the transform feedback buffer offset.
    pub fn set_tfe_offset(&mut self, buffer_index: usize, offset: i32) {
        let current = get_element_mut(&mut self.data.tfe_offset, buffer_index);
        if *current != offset {
            *current = offset;
            self.updater.mark_dirty(
                SupportBuffer::TFE_OFFSET_OFFSET as i32 + (buffer_index as i32) * SIZEOF_INT,
                SIZEOF_INT,
            );
        }
    }

    /// Sets the vertex count for transform feedback emulation.
    pub const fn set_tfe_vertex_count(&mut self, vertex_count: i32) {
        if self.data.tfe_vertex_count.x != vertex_count {
            self.data.tfe_vertex_count.x = vertex_count;
            self.updater
                .mark_dirty(SupportBuffer::TFE_VERTEX_COUNT_OFFSET as i32, SIZEOF_INT);
        }
    }

    /// Returns the currently programmed 64-bit host `VkDeviceAddress` of the
    /// BDA 2-level page-table L1 directory.
    #[inline]
    #[must_use]
    pub fn bda_page_table_address(&self) -> u64 {
        (u64::from(self.data.bda_page_table_addr.y) << 32)
            | u64::from(self.data.bda_page_table_addr.x)
    }

    /// Generation bumped whenever an active address space's BDA page table may
    /// have been evicted or disposed.
    #[inline]
    #[must_use]
    pub const fn bda_evict_generation(&self) -> u64 {
        self.bda_evict_gen
    }

    /// Sets the 64-bit host `VkDeviceAddress` of the BDA 2-level page-table L1 directory.
    pub const fn set_bda_page_table_address(&mut self, addr: u64) {
        let lo = addr as u32;
        let hi = (addr >> 32) as u32;
        if self.data.bda_page_table_addr.x != lo || self.data.bda_page_table_addr.y != hi {
            self.data.bda_page_table_addr.x = lo;
            self.data.bda_page_table_addr.y = hi;
            self.updater.mark_dirty(
                SupportBuffer::BDA_PAGE_TABLE_ADDR_OFFSET as i32,
                FIELD_SIZE as i32,
            );
        }
    }

    /// Sets the per-RT 2-bit float blend zero-weight NaN guard mask (`SET_BLEND_FLOAT_OPTION`)
    /// packed into `bda_page_table_addr.z`.
    pub const fn set_blend_zero_mask(&mut self, mask: u32) {
        if self.data.bda_page_table_addr.z != mask {
            self.data.bda_page_table_addr.z = mask;
            self.updater.mark_dirty(
                SupportBuffer::BDA_PAGE_TABLE_ADDR_OFFSET as i32,
                FIELD_SIZE as i32,
            );
        }
    }

    /// Sets the mask of the clip distances that the guest has enabled, packed into
    /// `bda_page_table_addr.w`. Shaders write `0.0` to the other ones.
    pub const fn set_user_clip_mask(&mut self, mask: u32) {
        if self.data.bda_page_table_addr.w != mask {
            self.data.bda_page_table_addr.w = mask;
            self.updater.mark_dirty(
                SupportBuffer::BDA_PAGE_TABLE_ADDR_OFFSET as i32,
                FIELD_SIZE as i32,
            );
        }
    }

    #[cfg(test)]
    pub(crate) const fn user_clip_mask(&self) -> u32 {
        self.data.bda_page_table_addr.w
    }

    /// Sets the default outer and inner tessellation levels used by synthesized
    /// passthrough tessellation control shaders.
    pub fn set_tessellation_levels(&mut self, outer: [f32; 4], inner: [f32; 2]) {
        let new_outer = Vector4 {
            x: outer[0],
            y: outer[1],
            z: outer[2],
            w: outer[3],
        };
        if self.data.tess_outer_level != new_outer {
            self.data.tess_outer_level = new_outer;
            self.updater.mark_dirty(
                SupportBuffer::TESS_OUTER_LEVEL_OFFSET as i32,
                FIELD_SIZE as i32,
            );
        }

        let new_inner = Vector4 {
            x: inner[0],
            y: inner[1],
            z: 0.0,
            w: 0.0,
        };
        if self.data.tess_inner_level != new_inner {
            self.data.tess_inner_level = new_inner;
            self.updater.mark_dirty(
                SupportBuffer::TESS_INNER_LEVEL_OFFSET as i32,
                FIELD_SIZE as i32,
            );
        }
    }

    /// Marks the Ampere hardware root table (`c[24..31]`) active so its initial
    /// zeroed 2048-byte UBO is uploaded and bound on the next `commit`.
    pub const fn ensure_root_table_initialized(&mut self) {
        if !self.root_table_active {
            self.root_table_active = true;
            self.root_table_updater
                .mark_dirty(0, crate::constants::AMPERE_ROOT_TABLE_BYTES as i32);
        }
    }

    /// Handles `NVC797_SET_ROOT_TABLE_SELECTOR` (`0x0504`): selects root table
    /// `bits[2:0]` (`0..8` -> `c[24..31]`) and byte offset `bits[15:8]` (`0..256`).
    pub const fn set_root_table_selector(&mut self, argument: u32) {
        self.ensure_root_table_initialized();
        self.root_table_index = (argument & 0x7) as usize;
        self.root_table_offset = ((argument >> 8) & 0xFC) as usize;
    }

    /// Handles `NVC797_LOAD_ROOT_TABLE` (`0x0508`): writes one 32-bit push-constant
    /// word to the selected Ampere root table and advances the byte offset by 4.
    pub fn load_root_table_word(&mut self, word: u32) {
        self.load_root_table_words(&[word]);
    }

    /// Handles consecutive writes to `NVC797_LOAD_ROOT_TABLE`, like
    /// [`Self::load_root_table_word`] for each of `words`. Those past the end of the
    /// selected table are dropped.
    ///
    /// Games load whole tables of which most words stay the same, so only what differs
    /// is written and marked dirty.
    pub fn load_root_table_words(&mut self, words: &[u32]) {
        const WORD_SIZE: usize = mem::size_of::<u32>();
        const STRIDE: usize = crate::constants::AMPERE_ROOT_TABLE_STRIDE;

        self.ensure_root_table_initialized();
        let room = (STRIDE - self.root_table_offset) / WORD_SIZE;
        let words = &words[..words.len().min(room)];
        let base = self.root_table_index * STRIDE + self.root_table_offset;
        self.root_table_offset += words.len() * WORD_SIZE;

        let is_changed = |(known, word): (&[u8], &u32)| *known != word.to_le_bytes();
        let mut known = self.root_table_data[base..base + words.len() * WORD_SIZE]
            .chunks_exact(WORD_SIZE)
            .zip(words);
        let Some(first) = known.clone().position(is_changed) else {
            return;
        };
        let end = known.rposition(is_changed).unwrap_or(first) + 1;

        let start_offset = base + first * WORD_SIZE;
        let end_offset = base + end * WORD_SIZE;
        // Only copies the table if a snapshot of it is still in use.
        let table = &mut Arc::make_mut(&mut self.root_table_data)[start_offset..end_offset];
        let start_word = start_offset >> 2;
        for (i, (bytes, word)) in table
            .chunks_exact_mut(WORD_SIZE)
            .zip(&words[first..end])
            .enumerate()
        {
            let le = word.to_le_bytes();
            if bytes != le {
                bytes.copy_from_slice(&le);
                let next = self.root_table_word_gens[start_word + i].wrapping_add(1);
                self.root_table_word_gens[start_word + i] = if next == 0 { 1 } else { next };
            }
        }

        let table_end = (self.root_table_index + 1) * STRIDE;
        self.root_table_high_water = self.root_table_high_water.max(table_end);
        self.root_table_generation += 1;
        self.root_table_updater
            .mark_dirty(start_offset as i32, (end_offset - start_offset) as i32);
    }

    /// Generation of the Ampere hardware root table. As long as it stays the same, so
    /// does everything read from the table.
    #[inline]
    #[must_use]
    pub const fn root_table_generation(&self) -> u64 {
        self.root_table_generation
    }

    /// Per-4-byte (1-word) generations covering the Ampere hardware root
    /// table (`c[24..31]`, 512 32-bit words across 2048 bytes).
    #[inline]
    #[must_use]
    pub const fn root_table_word_generations(&self) -> &[u32; ROOT_TABLE_GEN_WORDS] {
        &self.root_table_word_gens
    }

    /// Has the next [`Self::commit`] upload and bind everything again, for when the host
    /// lost its buffers or their bindings.
    pub const fn rebind(&mut self) {
        self.updater
            .mark_dirty(0, mem::size_of::<SupportBuffer>() as i32);
        self.is_root_table_uploaded = false;
        if self.root_table_active {
            self.root_table_updater
                .mark_dirty(0, crate::constants::AMPERE_ROOT_TABLE_BYTES as i32);
        }
    }

    /// Returns a snapshot of the 2048-byte Ampere hardware root table (`c[24..31]`)
    /// when active, or `None` when unused.
    ///
    /// Only takes another reference to the table. It is copied by the next write
    /// that finds the snapshot still alive.
    #[inline]
    #[must_use]
    pub fn root_table_snapshot(
        &self,
    ) -> Option<Arc<[u8; crate::constants::AMPERE_ROOT_TABLE_BYTES]>> {
        self.root_table_active
            .then(|| Arc::clone(&self.root_table_data))
    }

    /// Returns a zero-heap-allocation copy of the 2048-byte Ampere hardware root
    /// table (`c[24..31]`) when active, or `None` when unused.
    #[inline]
    #[must_use]
    pub fn root_table_copy(&self) -> Option<[u8; crate::constants::AMPERE_ROOT_TABLE_BYTES]> {
        self.root_table_active.then(|| *self.root_table_data)
    }

    /// Reads one 32-bit word from the CPU mirror of the Ampere hardware root table
    /// (`c[24..31]`) at 32-bit word offset `word_offset` (`0..512`).
    #[must_use]
    pub fn read_root_table_word(&self, word_offset: i32) -> i32 {
        let Ok(word_idx) = usize::try_from(word_offset) else {
            return 0;
        };
        let byte_off = word_idx.saturating_mul(4);
        if byte_off + 4 > self.root_table_data.len() {
            return 0;
        }
        i32::from_le_bytes([
            self.root_table_data[byte_off],
            self.root_table_data[byte_off + 1],
            self.root_table_data[byte_off + 2],
            self.root_table_data[byte_off + 3],
        ])
    }

    /// Reads a storage-buffer descriptor from the CPU mirror of the Ampere hardware
    /// root table (`c[24..31]`) starting at 32-bit word offset `word_offset`.
    #[must_use]
    pub fn read_root_table_sb_descriptor(&self, word_offset: i32) -> SbDescriptor {
        SbDescriptor {
            address_low: self.read_root_table_word(word_offset) as u32,
            address_high: self.read_root_table_word(word_offset + 1) as u32,
            size: self.read_root_table_word(word_offset + 2),
            padding: self.read_root_table_word(word_offset + 3),
        }
    }

    /// Whether either the main support buffer or the active Ampere root table
    /// has pending dirty bytes waiting to be uploaded on the next commit.
    #[inline]
    #[must_use]
    pub const fn has_pending_commit(&self) -> bool {
        self.updater.is_dirty() || (self.root_table_active && self.root_table_updater.is_dirty())
    }

    /// Submits all pending buffer updates to the GPU.
    #[inline]
    pub fn commit<R: Renderer>(&mut self, renderer: &R) {
        if !self.has_pending_commit() {
            return;
        }
        if self.updater.is_dirty() {
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    (&raw const self.data).cast::<u8>(),
                    mem::size_of::<SupportBuffer>(),
                )
            };
            self.updater
                .commit(renderer, bytes, SupportBuffer::BINDING as i32);
        }
        if self.root_table_active && self.root_table_updater.is_dirty() {
            self.commit_root_table(renderer);
        }
    }

    /// Submits pending support-buffer and Ampere root-table updates to the GPU,
    /// appending any resulting uniform-buffer [`BufferAssignment`]s to `out`
    /// instead of calling [`Pipeline::set_uniform_buffers`] separately.
    #[inline]
    pub fn commit_graphics_returning_assignments<R: Renderer>(
        &mut self,
        renderer: &R,
        out: &mut Vec<BufferAssignment>,
    ) {
        if !self.has_pending_commit() {
            return;
        }
        if self.updater.is_dirty() {
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    (&raw const self.data).cast::<u8>(),
                    mem::size_of::<SupportBuffer>(),
                )
            };
            if let Some(assign) = self.updater.commit_returning_assignment(
                renderer,
                bytes,
                SupportBuffer::BINDING as i32,
            ) {
                out.push(assign);
            }
        }
        if self.root_table_active && self.root_table_updater.is_dirty() {
            if let Some(assign) = self.commit_root_table_returning_assignment(renderer) {
                out.push(assign);
            }
        }
    }

    /// Uploads the Ampere root table, unless the host has all of its words already.
    fn commit_root_table<R: Renderer>(&mut self, renderer: &R) {
        if let Some(assign) = self.commit_root_table_returning_assignment(renderer) {
            renderer.pipeline().set_uniform_buffers(&[assign]);
        }
    }

    /// Uploads the Ampere root table if dirty and changed, returning the
    /// uniform-buffer assignment to bind instead of calling the pipeline directly.
    fn commit_root_table_returning_assignment<R: Renderer>(
        &mut self,
        renderer: &R,
    ) -> Option<BufferAssignment> {
        let dirty = self.root_table_updater.dirty_range()?;
        if self.is_root_table_uploaded
            && self.root_table_data[dirty.clone()] == self.root_table_uploaded[dirty.clone()]
        {
            self.root_table_updater.clear_dirty();
            return None;
        }

        // Querying the capabilities clones them, strings included.
        let root_binding = *self.root_table_binding.get_or_insert_with(|| {
            crate::constants::ampere_root_table_binding(
                renderer
                    .get_capabilities()
                    .maximum_uniform_buffers_per_stage,
            )
        });
        let upload_len = self.root_table_high_water;
        let assign = self.root_table_updater.commit_prefix_returning_assignment(
            renderer,
            &self.root_table_data[..upload_len],
            crate::constants::AMPERE_ROOT_TABLE_BYTES,
            root_binding,
        );

        // Everything outside of the dirty range is the same, unless this is the first time.
        let changed = if self.is_root_table_uploaded {
            dirty
        } else {
            0..crate::constants::AMPERE_ROOT_TABLE_BYTES
        };
        self.root_table_uploaded[changed.clone()].copy_from_slice(&self.root_table_data[changed]);
        self.is_root_table_uploaded = true;
        assign
    }

    /// Synchronizes the GPU-resident 2-level Host-BDA page table for shaders that
    /// dereference raw 64-bit guest pointers via `PhysicalStorageBuffer64`.
    ///
    /// `writes_raw` is whether the draw or dispatch this is for may write through them.
    pub fn sync_bda_page_table<R: Renderer>(
        &mut self,
        renderer: &R,
        buffer_cache: &mut BufferCache,
        texture_cache: &crate::image::texture_cache::TextureCache<R>,
        memory_manager: &MemoryManager,
        cur_seq: i32,
        writes_raw: bool,
    ) {
        let mm_id = memory_manager.id();
        let known_count = usize::from(self.bda_known_mm_count);
        if !self.bda_known_mm_ids[..known_count].contains(&mm_id) {
            if known_count < self.bda_known_mm_ids.len() {
                self.bda_known_mm_ids[known_count] = mm_id;
                self.bda_known_mm_count += 1;
            } else {
                self.bda_evict_gen = self.bda_evict_gen.wrapping_add(1);
                self.bda_known_mm_ids[0] = mm_id;
                self.bda_known_mm_count = 1;
            }
        }
        let l1_bda = self.bda_page_tables.sync(
            renderer,
            buffer_cache,
            memory_manager,
            cur_seq,
            texture_cache.large_block_linear_generation(),
            writes_raw,
            || texture_cache.collect_large_block_linear_pa_ranges(),
        );
        self.set_bda_page_table_address(l1_bda);
    }

    /// Ensures the compute shared-memory overflow scratch buffer has at least
    /// `next_power_of_two(total_wgs) * stride_bytes` bytes (capped at 256 MiB)
    /// and updates `SupportBuffer.shared_mem_scratch_addr` with `(lo, hi, slot_mask, 0)`.
    pub fn ensure_shared_mem_scratch<R: Renderer>(
        &mut self,
        renderer: &R,
        total_wgs: u64,
        stride_bytes: u64,
    ) {
        const MAX_SCRATCH_BYTES: u64 = 256 * 1024 * 1024;
        const GRANULARITY: u64 = 4 * 1024 * 1024;

        let stride = stride_bytes.max(16);
        let max_cap_slots = (MAX_SCRATCH_BYTES / stride).max(1);
        let max_cap_pow2 = 1u64 << max_cap_slots.ilog2();
        let wanted_pow2 = total_wgs.max(1).next_power_of_two().min(max_cap_pow2);
        let needed_bytes = (wanted_pow2 * stride).min(MAX_SCRATCH_BYTES);

        if self.shared_mem_scratch_handle == BufferHandle::NULL
            || self.shared_mem_scratch_size < needed_bytes
        {
            if self.shared_mem_scratch_handle != BufferHandle::NULL {
                renderer.delete_buffer(self.shared_mem_scratch_handle);
                self.shared_mem_scratch_handle = BufferHandle::NULL;
                self.shared_mem_scratch_bda = 0;
                self.shared_mem_scratch_size = 0;
            }
            let alloc_bytes =
                ((needed_bytes + GRANULARITY - 1) & !(GRANULARITY - 1)).min(MAX_SCRATCH_BYTES);
            let handle = renderer.create_buffer(alloc_bytes as i32, BufferAccess::DEFAULT);
            let bda = renderer.get_buffer_device_address(handle);
            if bda != 0 {
                self.shared_mem_scratch_handle = handle;
                self.shared_mem_scratch_bda = bda;
                self.shared_mem_scratch_size = alloc_bytes;
            } else {
                renderer.delete_buffer(handle);
            }
        }

        let avail_slots = (self.shared_mem_scratch_size / stride).max(1);
        let avail_pow2 = 1u64 << avail_slots.ilog2();
        let slot_mask = (avail_pow2 - 1) as u32;
        let lo = self.shared_mem_scratch_bda as u32;
        let hi = (self.shared_mem_scratch_bda >> 32) as u32;
        if self.data.shared_mem_scratch_addr.x != lo
            || self.data.shared_mem_scratch_addr.y != hi
            || self.data.shared_mem_scratch_addr.z != slot_mask
        {
            self.data.shared_mem_scratch_addr.x = lo;
            self.data.shared_mem_scratch_addr.y = hi;
            self.data.shared_mem_scratch_addr.z = slot_mask;
            self.updater.mark_dirty(
                SupportBuffer::SHARED_MEM_SCRATCH_ADDR_OFFSET as i32,
                FIELD_SIZE as i32,
            );
        }
    }

    /// Destroys the backing buffer.
    pub fn dispose<R: Renderer>(&mut self, renderer: &R) {
        if self.shared_mem_scratch_handle != BufferHandle::NULL {
            renderer.delete_buffer(self.shared_mem_scratch_handle);
            self.shared_mem_scratch_handle = BufferHandle::NULL;
            self.shared_mem_scratch_bda = 0;
            self.shared_mem_scratch_size = 0;
        }
        self.bda_page_tables.dispose(renderer);
        self.bda_known_mm_count = 0;
        self.bda_evict_gen = self.bda_evict_gen.wrapping_add(1);
        self.root_table_updater.dispose(renderer);
        self.is_root_table_uploaded = false;
        self.updater.dispose(renderer);
    }
}

impl Default for SupportBufferUpdater {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_has_default_render_scale() {
        let u = SupportBufferUpdater::new();
        // All render scales init to 1.0
        for i in 0..RENDER_SCALE_MAX_COUNT {
            assert_eq!(u.data.render_scale[i].x, 1.0);
        }
    }

    #[test]
    fn set_render_target_scale() {
        let mut u = SupportBufferUpdater::new();
        u.set_render_target_scale(2.0);
        assert_eq!(u.data.render_scale[0].x, 2.0);
    }

    #[test]
    fn update_render_scale() {
        let mut u = SupportBufferUpdater::new();
        u.update_render_scale(0, 0.5);
        assert_eq!(u.data.render_scale[1].x, 0.5);
    }

    #[test]
    fn update_render_scale_no_change() {
        let mut u = SupportBufferUpdater::new();
        // Default is 1.0, set to same value
        u.update_render_scale(0, 1.0);
        // Still 1.0
        assert_eq!(u.data.render_scale[1].x, 1.0);
    }

    #[test]
    fn update_render_scale_fragment_count() {
        let mut u = SupportBufferUpdater::new();
        u.update_render_scale_fragment_count(10, 5);
        assert_eq!(u.data.fragment_render_scale_count.x, 5);
    }

    #[test]
    fn update_render_scale_fragment_count_same_as_total_no_update() {
        let mut u = SupportBufferUpdater::new();
        // When fragment_count == total_count, no update
        u.update_render_scale_fragment_count(10, 10);
        assert_eq!(u.data.fragment_render_scale_count.x, 0);
    }

    #[test]
    fn set_render_target_is_bgra() {
        let mut u = SupportBufferUpdater::new();
        u.set_render_target_is_bgra(0, true);
        assert_eq!(u.data.fragment_is_bgra[0].x, 1);
        u.set_render_target_is_bgra(0, false);
        assert_eq!(u.data.fragment_is_bgra[0].x, 0);
    }

    #[test]
    fn set_viewport_transform_disable() {
        let mut u = SupportBufferUpdater::new();
        u.set_viewport_transform_disable(1920.0, 1080.0, 1.0, true);
        assert_eq!(u.data.viewport_inverse.w, 1.0);
        let expected_x = 2.0 / 1920.0;
        assert!((u.data.viewport_inverse.x - expected_x).abs() < 1e-6);
    }

    #[test]
    fn set_viewport_size() {
        let mut u = SupportBufferUpdater::new();
        u.set_viewport_size(1280.0, 720.0);
        assert_eq!(u.data.viewport_size.x, 1280.0);
        assert_eq!(u.data.viewport_size.y, 720.0);
    }

    #[test]
    fn set_viewport_size_no_change() {
        let mut u = SupportBufferUpdater::new();
        u.set_viewport_size(1280.0, 720.0);
        // Set same value again - no change
        u.set_viewport_size(1280.0, 720.0);
        assert_eq!(u.data.viewport_size.x, 1280.0);
    }

    #[test]
    fn set_tfe_offset() {
        let mut u = SupportBufferUpdater::new();
        u.set_tfe_offset(0, 64);
        assert_eq!(u.data.tfe_offset.x, 64);
        u.set_tfe_offset(2, 128);
        assert_eq!(u.data.tfe_offset.z, 128);
    }

    #[test]
    fn set_tfe_vertex_count() {
        let mut u = SupportBufferUpdater::new();
        u.set_tfe_vertex_count(1000);
        assert_eq!(u.data.tfe_vertex_count.x, 1000);
    }

    #[test]
    fn set_blend_zero_mask() {
        let mut u = SupportBufferUpdater::new();
        u.set_blend_zero_mask(0x0000_0005);
        assert_eq!(u.data.bda_page_table_addr.z, 0x0000_0005);
    }

    #[test]
    fn set_user_clip_mask_keeps_the_rest_of_the_field() {
        let mut u = SupportBufferUpdater::new();
        u.set_bda_page_table_address(0x1_0000_0002);
        u.set_blend_zero_mask(3);
        u.set_user_clip_mask(0xa5);
        u.set_blend_zero_mask(4);
        u.set_bda_page_table_address(0x5_0000_0006);
        let field = u.data.bda_page_table_addr;
        assert_eq!([field.x, field.y, field.z, field.w], [6, 5, 4, 0xa5]);
        u.set_user_clip_mask(0);
        assert_eq!(u.data.bda_page_table_addr.w, 0);
    }

    #[test]
    fn root_table_snapshots_are_shared_until_written() {
        let mut u = SupportBufferUpdater::new();
        assert!(u.root_table_snapshot().is_none());
        assert!(u.root_table_copy().is_none());

        u.set_root_table_selector(1);
        u.load_root_table_word(0x1122_3344);
        let snapshot = u.root_table_snapshot().unwrap();
        assert!(Arc::ptr_eq(&snapshot, &u.root_table_snapshot().unwrap()));
        let base = crate::constants::AMPERE_ROOT_TABLE_STRIDE;
        assert_eq!(snapshot[base..base + 4], 0x1122_3344u32.to_le_bytes());

        // Writing leaves the snapshot alone, repeating a value does not copy.
        u.set_root_table_selector(1);
        u.load_root_table_word(0x1122_3344);
        assert!(Arc::ptr_eq(&snapshot, &u.root_table_snapshot().unwrap()));
        u.set_root_table_selector(1);
        u.load_root_table_word(0x5566_7788);
        assert_eq!(snapshot[base..base + 4], 0x1122_3344u32.to_le_bytes());
        assert_eq!(u.read_root_table_word(base as i32 / 4), 0x5566_7788);
        assert_eq!(
            u.root_table_copy().unwrap()[base..base + 4],
            0x5566_7788u32.to_le_bytes()
        );
    }

    /// Loads the words at once into `bulk` and one by one into `single`, and returns the
    /// dirty range after having checked that both agree.
    fn load_words(
        bulk: &mut SupportBufferUpdater,
        single: &mut SupportBufferUpdater,
        selector: u32,
        words: &[u32],
    ) -> Option<std::ops::Range<usize>> {
        bulk.set_root_table_selector(selector);
        bulk.load_root_table_words(words);
        single.set_root_table_selector(selector);
        for &word in words {
            single.load_root_table_word(word);
        }
        assert_eq!(bulk.root_table_copy(), single.root_table_copy());
        assert_eq!(bulk.root_table_offset, single.root_table_offset);
        assert_eq!(bulk.root_table_high_water, single.root_table_high_water);
        let dirty = bulk.root_table_updater.dirty_range();
        assert_eq!(dirty, single.root_table_updater.dirty_range());
        dirty
    }

    #[test]
    fn bulk_root_table_loads_only_mark_what_differs() {
        const STRIDE: usize = crate::constants::AMPERE_ROOT_TABLE_STRIDE;

        let mut bulk = SupportBufferUpdater::new();
        let mut single = SupportBufferUpdater::new();
        for updater in [&mut bulk, &mut single] {
            updater.ensure_root_table_initialized();
            updater.root_table_updater.clear_dirty();
        }

        // Table 2, starting at word 4.
        let selector = 2 | (16 << 8);
        let base = 2 * STRIDE + 16;
        let mut words = [1, 2, 3, 4, 5, 6];
        let mut load =
            |selector, words: &[u32]| load_words(&mut bulk, &mut single, selector, words);
        assert_eq!(load(selector, &words), Some(base..base + 24));
        assert_eq!(load(selector, &[]), Some(base..base + 24));
        for updater in [&mut bulk, &mut single] {
            updater.root_table_updater.clear_dirty();
        }

        // All the same.
        let generation = bulk.root_table_generation();
        assert_eq!(load_words(&mut bulk, &mut single, selector, &words), None);
        assert_eq!(bulk.root_table_generation(), generation);

        // Some of them.
        words[1] = 20;
        words[3] = 40;
        assert_eq!(
            load_words(&mut bulk, &mut single, selector, &words),
            Some(base + 4..base + 16)
        );
        assert_ne!(bulk.root_table_generation(), generation);
        for updater in [&mut bulk, &mut single] {
            updater.root_table_updater.clear_dirty();
        }

        // Whatever does not fit into the table is dropped, even if there is another one.
        let end = 3 * STRIDE;
        assert_eq!(
            load_words(&mut bulk, &mut single, 2 | (248 << 8), &[7, 8, 9]),
            Some(end - 8..end)
        );
        assert_eq!(bulk.read_root_table_word(end as i32 / 4), 0);
    }

    #[test]
    fn root_table_is_only_uploaded_if_the_host_has_other_words() {
        use crate::gpu_context::tests::{BufferCall, make_test_gpu_context, take_buffer_calls};

        let context = make_test_gpu_context();
        // Buffers do not get a handle otherwise.
        context.renderer().set_exposing_addresses();
        let uploads = |updater: &mut SupportBufferUpdater| {
            let _ = take_buffer_calls();
            updater.commit(context.renderer());
            let calls = take_buffer_calls();
            assert!(calls.iter().all(|&call| call == BufferCall::HostWrite));
            calls.len()
        };
        let load = |updater: &mut SupportBufferUpdater, words: &[u32]| {
            updater.set_root_table_selector(0);
            updater.load_root_table_words(words);
        };

        let mut updater = SupportBufferUpdater::new();
        load(&mut updater, &[1, 2, 3]);
        // Creates all buffers.
        assert_ne!(uploads(&mut updater), 0);
        assert_eq!(uploads(&mut updater), 0);

        load(&mut updater, &[1, 2, 3]);
        assert!(!updater.root_table_updater.is_dirty());
        assert_eq!(uploads(&mut updater), 0);
        load(&mut updater, &[1, 20, 3]);
        assert_eq!(uploads(&mut updater), 1);

        // Changed back before any draw used it.
        load(&mut updater, &[1, 2, 3]);
        load(&mut updater, &[1, 20, 3]);
        assert!(updater.root_table_updater.is_dirty());
        assert_eq!(uploads(&mut updater), 0);
        assert!(!updater.root_table_updater.is_dirty());
        load(&mut updater, &[1, 2, 3]);
        assert_eq!(uploads(&mut updater), 1);

        // Both buffers, without any word having changed.
        updater.rebind();
        load(&mut updater, &[1, 2, 3]);
        assert_eq!(uploads(&mut updater), 2);
        assert_eq!(uploads(&mut updater), 0);

        // New buffers get everything, no matter how little of it changes.
        updater.dispose(context.renderer());
        load(&mut updater, &[1, 2, 4]);
        assert!(uploads(&mut updater) > 1);
        assert!(updater.is_root_table_uploaded);
        assert_eq!(*updater.root_table_uploaded, *updater.root_table_data);
    }

    #[test]
    fn struct_size_expected() {
        // fragment_alpha_test(16) + fragment_is_bgra(8*16=128) + viewport_inverse(16)
        // + viewport_size(16) + fragment_render_scale_count(16)
        // + render_scale(73*16=1168) + tfe_offset(16) + tfe_vertex_count(16)
        // + bda_page_table_addr(16) + shared_mem_scratch_addr(16)
        // + tess_outer_level(16) + tess_inner_level(16)
        // = 16 + 128 + 16 + 16 + 16 + 1168 + 16 + 16 + 16 + 16 + 16 + 16 = 1456
        assert_eq!(mem::size_of::<SupportBuffer>(), 1456);
    }

    #[test]
    fn offsets_are_correct() {
        assert_eq!(SupportBuffer::FRAGMENT_ALPHA_TEST_OFFSET, 0);
        assert_eq!(SupportBuffer::FRAGMENT_IS_BGRA_OFFSET, 16);
        assert_eq!(SupportBuffer::VIEWPORT_INVERSE_OFFSET, 16 + 128);
        assert_eq!(SupportBuffer::VIEWPORT_SIZE_OFFSET, 16 + 128 + 16);
        assert_eq!(
            SupportBuffer::FRAGMENT_RENDER_SCALE_COUNT_OFFSET,
            16 + 128 + 16 + 16
        );
        assert_eq!(
            SupportBuffer::GRAPHICS_RENDER_SCALE_OFFSET,
            16 + 128 + 16 + 16 + 16
        );
        assert_eq!(
            SupportBuffer::TFE_OFFSET_OFFSET,
            16 + 128 + 16 + 16 + 16 + 73 * 16
        );
        assert_eq!(
            SupportBuffer::TFE_VERTEX_COUNT_OFFSET,
            16 + 128 + 16 + 16 + 16 + 73 * 16 + 16
        );
        assert_eq!(
            SupportBuffer::BDA_PAGE_TABLE_ADDR_OFFSET,
            16 + 128 + 16 + 16 + 16 + 73 * 16 + 16 + 16
        );
        assert_eq!(
            SupportBuffer::SHARED_MEM_SCRATCH_ADDR_OFFSET,
            16 + 128 + 16 + 16 + 16 + 73 * 16 + 16 + 16 + 16
        );
        assert_eq!(
            SupportBuffer::TESS_OUTER_LEVEL_OFFSET,
            16 + 128 + 16 + 16 + 16 + 73 * 16 + 16 + 16 + 16 + 16
        );
        assert_eq!(
            SupportBuffer::TESS_INNER_LEVEL_OFFSET,
            16 + 128 + 16 + 16 + 16 + 73 * 16 + 16 + 16 + 16 + 16 + 16
        );
    }

    #[test]
    fn set_tessellation_levels_updates_fields_and_marks_dirty() {
        let mut u = SupportBufferUpdater::new();
        u.updater.clear_dirty();

        u.set_tessellation_levels([2.0, 3.0, 4.0, 5.0], [6.0, 7.0]);
        assert!(u.updater.is_dirty());
        assert_eq!(
            u.data.tess_outer_level,
            Vector4 {
                x: 2.0,
                y: 3.0,
                z: 4.0,
                w: 5.0,
            }
        );
        assert_eq!(
            u.data.tess_inner_level,
            Vector4 {
                x: 6.0,
                y: 7.0,
                z: 0.0,
                w: 0.0,
            }
        );

        u.updater.clear_dirty();
        // Repeating the identical values must not mark dirty.
        u.set_tessellation_levels([2.0, 3.0, 4.0, 5.0], [6.0, 7.0]);
        assert!(!u.updater.is_dirty());
    }

    #[test]
    fn root_table_high_water_tracks_monotonic_aligned_prefix_and_caps_at_2048() {
        let mut u = SupportBufferUpdater::new();
        assert_eq!(u.root_table_high_water, 0);

        // Activating with no non-zero writes keeps high-water at 0.
        u.ensure_root_table_initialized();
        assert_eq!(u.root_table_high_water, 0);

        // Writing zero to a zeroed slot does not raise high-water.
        u.set_root_table_selector(3);
        u.load_root_table_word(0);
        assert_eq!(u.root_table_high_water, 0);

        // Writing table 0 word 0 raises high-water to 256.
        u.set_root_table_selector(0);
        u.load_root_table_word(0xDEAD_BEEF);
        assert_eq!(u.root_table_high_water, 256);

        // Writing table 2 word 1 raises high-water to 768 (3 * 256).
        u.set_root_table_selector(2 | (4 << 8));
        u.load_root_table_word(0x1234_5678);
        assert_eq!(u.root_table_high_water, 768);

        // Rewriting table 2 word 1 back to 0 keeps high-water monotonic at 768
        // so wrapped ring slots always overwrite previously non-zero bytes.
        u.set_root_table_selector(2 | (4 << 8));
        u.load_root_table_word(0);
        assert_eq!(u.root_table_high_water, 768);

        // Writing table 7 last word caps at AMPERE_ROOT_TABLE_BYTES (2048).
        u.set_root_table_selector(7 | (252 << 8));
        u.load_root_table_word(0xCAFE_BABE);
        assert_eq!(
            u.root_table_high_water,
            crate::constants::AMPERE_ROOT_TABLE_BYTES
        );
    }

    #[test]
    fn root_table_word_generations_isolate_4_byte_words() {
        let mut u = SupportBufferUpdater::new();
        assert_eq!(u.root_table_word_generations(), &[0; ROOT_TABLE_GEN_WORDS]);

        // Write word 0 only: sibling words 1..4 inside the same 16-byte chunk stay 0.
        u.set_root_table_selector(0);
        u.load_root_table_word(0x1111_2222);
        let g = *u.root_table_word_generations();
        assert_eq!(g[0], 1);
        assert_eq!(g[1], 0);
        assert_eq!(g[2], 0);
        assert_eq!(g[3], 0);
        assert_eq!(g[32], 0);

        // Rewriting the identical word must NOT bump any word generation.
        u.set_root_table_selector(0);
        u.load_root_table_word(0x1111_2222);
        assert_eq!(u.root_table_word_generations(), &g);

        // Write word 2 (byte offset 8, same 16-byte chunk as word 0) and word 32 (byte offset 128).
        u.set_root_table_selector(8 << 8);
        u.load_root_table_word(0x3333_4444);
        u.set_root_table_selector(128 << 8);
        u.load_root_table_word(0xABCD_EF01);
        let g2 = *u.root_table_word_generations();
        assert_eq!(g2[0], 1);
        assert_eq!(g2[1], 0);
        assert_eq!(g2[2], 1);
        assert_eq!(g2[3], 0);
        assert_eq!(g2[32], 1);

        // `fold_rt_word_stamp` isolates word 2 from word 0 and word 3 updates.
        let s_word2_before = fold_rt_word_stamp(
            rt_word_bit(2),
            u.root_table_generation(),
            Some(u.root_table_word_generations()),
        );
        u.set_root_table_selector(12 << 8);
        u.load_root_table_word(0x9999_8888);
        assert_eq!(
            fold_rt_word_stamp(
                rt_word_bit(2),
                u.root_table_generation(),
                Some(u.root_table_word_generations()),
            ),
            s_word2_before
        );
        u.set_root_table_selector(8 << 8);
        u.load_root_table_word(0x5555_6666);
        assert_ne!(
            fold_rt_word_stamp(
                rt_word_bit(2),
                u.root_table_generation(),
                Some(u.root_table_word_generations()),
            ),
            s_word2_before
        );

        // Write table 7 last word (byte offset 2044 -> word 511 only).
        u.set_root_table_selector(7 | (252 << 8));
        u.load_root_table_word(0x5555);
        assert_eq!(u.root_table_word_generations()[511], 1);
        assert_eq!(u.root_table_word_generations()[510], 0);

        // `fold_rt_word_indices` matches `fold_rt_word_stamp` identically for
        // empty, single-word, multi-word, and all-word sentinel inputs.
        assert_eq!(
            fold_rt_word_indices(
                &[],
                u.root_table_generation(),
                u.root_table_word_generations()
            ),
            fold_rt_word_stamp(
                RT_WORDS_NONE,
                u.root_table_generation(),
                Some(u.root_table_word_generations()),
            )
        );
        assert_eq!(
            fold_rt_word_indices(
                &[2],
                u.root_table_generation(),
                u.root_table_word_generations()
            ),
            fold_rt_word_stamp(
                rt_word_bit(2),
                u.root_table_generation(),
                Some(u.root_table_word_generations()),
            )
        );
        let multi_mask = rt_word_or(rt_word_range(0, 2), rt_word_bit(32));
        assert_eq!(
            fold_rt_word_indices(
                &[0, 1, 32],
                u.root_table_generation(),
                u.root_table_word_generations(),
            ),
            fold_rt_word_stamp(
                multi_mask,
                u.root_table_generation(),
                Some(u.root_table_word_generations()),
            )
        );
        assert_eq!(
            fold_rt_word_indices(
                &[u16::MAX],
                u.root_table_generation(),
                u.root_table_word_generations(),
            ),
            u.root_table_generation()
        );

        // Wrapping `u32::MAX` skips `0` to `1` (never reverting to initial 0).
        u.root_table_word_gens[0] = u32::MAX;
        u.set_root_table_selector(0);
        u.load_root_table_word(0xDEAD_C0DE);
        assert_eq!(u.root_table_word_generations()[0], 1);
    }

    #[test]
    fn load_root_table_words_skips_unchanged_intermediate_words() {
        let mut u = SupportBufferUpdater::new();
        // Seed all 64 words (256 bytes) of table 0.
        let mut block = [0u32; 64];
        for (i, w) in block.iter_mut().enumerate() {
            *w = 0x1000 + i as u32;
        }
        u.set_root_table_selector(0);
        u.load_root_table_words(&block);
        let baseline = *u.root_table_word_generations();
        assert_eq!(baseline[0..64], [1; 64]);

        // Reload the full 64-word table modifying ONLY word 0 and word 48,
        // leaving all intermediate words 1..48 and 49..64 identical.
        block[0] = 0xAAAA_0001;
        block[48] = 0xBBBB_0048;
        u.set_root_table_selector(0);
        u.load_root_table_words(&block);
        let after = *u.root_table_word_generations();
        assert_eq!(after[0], baseline[0] + 1, "changed word 0 must bump");
        assert_eq!(
            after[1..48],
            baseline[1..48],
            "unchanged intermediate words 1..48 must NOT bump"
        );
        assert_eq!(after[48], baseline[48] + 1, "changed word 48 must bump");
        assert_eq!(
            after[49..64],
            baseline[49..64],
            "unchanged trailing words 49..64 must NOT bump"
        );
        assert_eq!(u.read_root_table_word(0), 0xAAAA_0001u32 as i32);
        assert_eq!(u.read_root_table_word(48), 0xBBBB_0048u32 as i32);
        assert_eq!(u.read_root_table_word(20), 0x1000 + 20);
    }

    #[test]
    fn commit_graphics_returning_assignments_fast_returns_when_clean() {
        let renderer = crate::null_renderer::NullRenderer;
        let mut u = SupportBufferUpdater::new();
        assert!(u.has_pending_commit(), "initial render scales are dirty");

        let mut out = Vec::new();
        u.commit_graphics_returning_assignments(&renderer, &mut out);
        assert_eq!(out.len(), 1, "first commit uploads support buffer");
        assert!(
            !u.has_pending_commit(),
            "commit must clear pending dirty state"
        );

        // Clean fast-return leaves `out` untouched.
        out.clear();
        u.commit_graphics_returning_assignments(&renderer, &mut out);
        assert_eq!(out.len(), 0, "clean commit must emit zero assignments");

        // Dirtying the Ampere root table marks pending commit and emits only the root table.
        u.set_root_table_selector(0);
        u.load_root_table_word(0xCAFE_BABE);
        assert!(u.has_pending_commit());
        u.commit_graphics_returning_assignments(&renderer, &mut out);
        assert_eq!(out.len(), 1, "dirty root table emits one assignment");
        assert!(!u.has_pending_commit());

        // Subsequent clean commit again fast-returns with zero assignments.
        out.clear();
        u.commit_graphics_returning_assignments(&renderer, &mut out);
        assert_eq!(out.len(), 0);
    }
}
