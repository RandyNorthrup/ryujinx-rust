// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! GAL resource types needed to satisfy the `Renderer` associated types beyond
//! `Texture`/`Sampler`.
//!
//! - [`VulkanCounterEvent`]: carries resolved GPU query results and invalid state.
//! - [`VulkanImageArray`] / [`VulkanTextureArray`]: bindable image and
//!   texture+sampler arrays backed by live Vulkan handles.
//! - [`VulkanWindow`]: full swapchain presentation surface supporting native
//!   window surfaces (`raw-window-handle`) and headless fallback, dynamic resize,
//!   `VSync`, color-space passthrough, post-processing AA (FXAA, SMAA), scaling
//!   filters (Bilinear, Nearest, Area, FSR 1.0), crop/flip/letterbox blit, and
//!   screenshot capture.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use ash::vk::{self, Handle as _};
use ryujinx_graphics_gal::{
    AntiAliasing, CounterEvent, ImageArray, ImageCrop, ScalingFilter, ScreenCaptureImageInfo,
    TextureArray, VSyncMode, Window,
};

use crate::device::{VulkanDevice, VulkanError};
use crate::effects::{AreaScalingEffect, FsrScalingEffect, FxaaEffect, SmaaEffect, SmaaQuality};
use crate::hud::{HUD_HEIGHT, HUD_WIDTH, HudMetadata, HudOverlay};
use crate::loading_splash::{LoadingSplashConfig, LoadingSplashOverlay};
use crate::queries::AsyncCounterSpan;
use crate::swapchain::{VulkanSwapchain, compute_present_regions};
use crate::texture::ImageLayoutCell;
use crate::{VulkanSampler, VulkanTexture};

/// A performance-counter event carrying an asynchronous GPU query span
/// resolved lock-free once its submission retires.
#[derive(Default)]
pub struct VulkanCounterEvent {
    invalid: AtomicBool,
    /// Asynchronous GPU query span read lock-free via `poll_result()` once
    /// resolved by `VulkanCounters::update_counters()` or `flush()`.
    async_span: Option<Arc<AsyncCounterSpan>>,
    /// Whether the pipeline that produced this event can predicate draws on it.
    host_conditional: bool,
}

impl VulkanCounterEvent {
    /// Creates an asynchronous event backed by `span`.
    #[must_use]
    pub(crate) const fn from_async(span: Arc<AsyncCounterSpan>) -> Self {
        Self {
            invalid: AtomicBool::new(false),
            async_span: Some(span),
            host_conditional: false,
        }
    }

    /// Declare whether the pipeline can predicate draws on this event.
    #[must_use]
    pub(crate) const fn with_host_conditional_rendering(mut self, supported: bool) -> Self {
        self.host_conditional = supported;
        self
    }

    /// Returns the underlying [`AsyncCounterSpan`], if any.
    #[must_use]
    pub(crate) const fn async_span(&self) -> Option<&Arc<AsyncCounterSpan>> {
        self.async_span.as_ref()
    }
}

impl CounterEvent for VulkanCounterEvent {
    fn invalid(&self) -> bool {
        self.invalid.load(Ordering::Acquire)
    }

    fn set_invalid(&self, value: bool) {
        self.invalid.store(value, Ordering::Release);
    }

    fn reserve_for_host_access(&self) -> bool {
        self.async_span.is_some()
    }

    fn flush(&self) {
        if let Some(span) = &self.async_span {
            let _ = span.flush_and_resolve();
        }
    }

    fn poll_result(&self) -> Option<u64> {
        self.async_span.as_ref()?.resolved_value()
    }

    fn supports_host_conditional_rendering(&self) -> bool {
        self.host_conditional
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }
}

// ---------------------------------------------------------------------------
// Image & Texture Arrays
// ---------------------------------------------------------------------------

/// Order-independent 128-bit fingerprint of an array's populated slots.
///
/// Keys the persistent bindless descriptor-set cache, so arrays with equal
/// contents share one set and an array that returns to earlier contents finds
/// its earlier set again. Slots are combined with XOR, which lets a single-slot
/// update adjust the fingerprint without rescanning the array.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct ArrayFingerprint(u64, u64);

impl ArrayFingerprint {
    /// Add (or, applied a second time, remove) slot `idx` holding `words`.
    fn toggle(&mut self, idx: usize, words: [u64; 5]) {
        /// `SplitMix64` finalizer: every input bit affects every output bit.
        const fn avalanche(mut x: u64) -> u64 {
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^ (x >> 31)
        }
        let mut lo = avalanche(idx as u64 ^ 0x9E37_79B9_7F4A_7C15);
        let mut hi = avalanche(idx as u64 ^ 0xC2B2_AE3D_27D4_EB4F);
        for word in words {
            lo = avalanche(lo.wrapping_add(word).wrapping_add(0x9E37_79B9_7F4A_7C15));
            hi = avalanche(hi.rotate_left(23) ^ word).wrapping_add(0xD6E8_FEB8_6659_FD93);
        }
        self.0 ^= lo;
        self.1 ^= hi;
    }
}

/// Compact snapshot of one buffer-backed slot's byte range inside a
/// [`VulkanTextureArray`] or [`VulkanImageArray`], allowing range-scoped
/// mid-pass mirror checks and usage marking in O(buffer slots) without scanning
/// thousands of non-buffer image slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ArrayBufferRange {
    pub(crate) handle: ryujinx_graphics_gal::BufferHandle,
    pub(crate) offset: usize,
    /// `0` means the remainder/whole buffer.
    pub(crate) len: usize,
}

/// One bound entry in a [`VulkanImageArray`].
#[derive(Clone, Default, PartialEq, Eq)]
pub(crate) struct ImageArraySlot {
    pub(crate) image_view: vk::ImageView,
    pub(crate) image: vk::Image,
    pub(crate) aspect: vk::ImageAspectFlags,
    pub(crate) layout: Option<ImageLayoutCell>,
    pub(crate) buffer_view: vk::BufferView,
    pub(crate) buffer_handle: ryujinx_graphics_gal::BufferHandle,
    pub(crate) buffer_offset: usize,
    pub(crate) buffer_len: usize,
    pub(crate) texel_format: vk::Format,
    pub(crate) is_buffer: bool,
}

impl ImageArraySlot {
    /// Everything that identifies the slot's contents. The image and buffer are
    /// included so a view handle reused by the driver never looks unchanged.
    fn fingerprint_words(&self) -> [u64; 5] {
        [
            self.image_view.as_raw(),
            self.image.as_raw(),
            self.buffer_view.as_raw(),
            self.buffer_handle.as_raw(),
            0,
        ]
    }
}

/// Shared lock-free-checked queue of images newly pinned to `GENERAL` while in
/// a non-`GENERAL` layout inside a [`VulkanImageArray`].
///
/// Pre-draw / pre-compute transition engines check [`Self::has_pending`] in O(1)
/// and call [`Self::take`] to emit one batched transition to `GENERAL` without
/// ever scanning bindless slot tables.
#[derive(Default)]
pub(crate) struct NewlyPinnedImageQueue {
    has_pending: AtomicBool,
    entries: Mutex<Vec<(vk::Image, vk::ImageAspectFlags, ImageLayoutCell)>>,
}

impl NewlyPinnedImageQueue {
    fn push(&self, image: vk::Image, aspect: vk::ImageAspectFlags, layout: ImageLayoutCell) {
        let mut guard = self.entries.lock().expect("newly pinned image queue lock");
        if !guard
            .iter()
            .any(|(img, _, cell)| *img == image && cell.is_same(&layout))
        {
            guard.push((image, aspect, layout));
        }
        self.has_pending.store(true, Ordering::Release);
        drop(guard);
    }

    fn clear(&self) {
        let mut guard = self.entries.lock().expect("newly pinned image queue lock");
        guard.clear();
        self.has_pending.store(false, Ordering::Release);
        drop(guard);
    }

    /// Lock-free O(1) check for whether any newly pinned storage images still
    /// need a transition to `GENERAL`.
    #[inline]
    #[must_use]
    #[allow(dead_code)]
    pub(crate) fn has_pending(&self) -> bool {
        self.has_pending.load(Ordering::Acquire)
    }

    /// Drain all images that were pinned to `GENERAL` while in another layout
    /// and are still not in `GENERAL`.
    #[allow(dead_code)]
    pub(crate) fn take(&self) -> Vec<(vk::Image, vk::ImageAspectFlags, ImageLayoutCell)> {
        if !self.has_pending.load(Ordering::Acquire) {
            return Vec::new();
        }
        let mut guard = self.entries.lock().expect("newly pinned image queue lock");
        self.has_pending.store(false, Ordering::Release);
        let mut out = std::mem::take(&mut *guard);
        drop(guard);
        out.retain(|(_, _, cell)| cell.get() != vk::ImageLayout::GENERAL);
        out
    }
}

/// Number of slots in one copy-on-write [`VulkanTextureArray`] chunk (`256`).
const TEXTURE_ARRAY_CHUNK_SHIFT: usize = 8;
const TEXTURE_ARRAY_CHUNK_SIZE: usize = 1 << TEXTURE_ARRAY_CHUNK_SHIFT;
const TEXTURE_ARRAY_CHUNK_MASK: usize = TEXTURE_ARRAY_CHUNK_SIZE - 1;

/// One 256-slot copy-on-write chunk inside [`ChunkedTextureSlots`].
#[derive(Clone)]
struct TextureArrayChunk {
    /// Bitmask of populated lanes (`0..256`), 4 × 64-bit words for O(1)
    /// sparse iteration (`trailing_zeros`) and O(1) highest-slot lookup.
    populated: [u64; 4],
    /// Number of populated lanes in this chunk (`0..=256`).
    count: u16,
    /// Direct-indexed 256-entry heap slice (avoids large stack arrays).
    slots: Box<[Option<TextureArraySlot>]>,
}

impl TextureArrayChunk {
    fn new() -> Self {
        Self {
            populated: [0; 4],
            count: 0,
            slots: vec![None; TEXTURE_ARRAY_CHUNK_SIZE].into_boxed_slice(),
        }
    }
}

/// Copy-on-write chunked sparse storage for [`VulkanTextureArray`] slots.
///
/// Slots are partitioned into 256-slot `Arc<TextureArrayChunk>` chunks
/// (`chunk = idx >> 8`, `lane = idx & 255`). Mutating `k` slots in a 20,000-slot
/// bindless array clones only the touched 256-slot chunk(s) instead of the entire
/// map, while slot lookups run in O(1) direct indexing.
#[derive(Clone, Default)]
pub(crate) struct ChunkedTextureSlots {
    chunks: Vec<Option<Arc<TextureArrayChunk>>>,
    len: usize,
}

impl ChunkedTextureSlots {
    #[inline]
    #[must_use]
    pub(crate) const fn len(&self) -> usize {
        self.len
    }

    #[inline]
    #[must_use]
    pub(crate) const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    #[must_use]
    pub(crate) fn get(&self, idx: usize) -> Option<&TextureArraySlot> {
        let chunk_idx = idx >> TEXTURE_ARRAY_CHUNK_SHIFT;
        let lane = idx & TEXTURE_ARRAY_CHUNK_MASK;
        let chunk = self.chunks.get(chunk_idx)?.as_deref()?;
        chunk.slots[lane].as_ref()
    }

    #[inline]
    #[must_use]
    #[cfg(test)]
    pub(crate) fn contains_key(&self, idx: usize) -> bool {
        self.get(idx).is_some()
    }

    /// Highest populated slot index, in O(1) amortized via chunk bitmasks.
    #[must_use]
    pub(crate) fn highest_slot(&self) -> Option<usize> {
        if self.is_empty() {
            return None;
        }
        for (chunk_idx, chunk_opt) in self.chunks.iter().enumerate().rev() {
            let Some(chunk) = chunk_opt.as_deref() else {
                continue;
            };
            if chunk.count == 0 {
                continue;
            }
            for word_idx in (0..4).rev() {
                let word = chunk.populated[word_idx];
                if word != 0 {
                    let bit = 63 - (word.leading_zeros() as usize);
                    let lane = (word_idx << 6) | bit;
                    return Some((chunk_idx << TEXTURE_ARRAY_CHUNK_SHIFT) | lane);
                }
            }
        }
        None
    }

    /// Inserts `slot` at `idx`, copy-on-write cloning only the touched 256-slot chunk.
    pub(crate) fn insert(
        &mut self,
        idx: usize,
        slot: TextureArraySlot,
    ) -> Option<TextureArraySlot> {
        let chunk_idx = idx >> TEXTURE_ARRAY_CHUNK_SHIFT;
        let lane = idx & TEXTURE_ARRAY_CHUNK_MASK;
        if chunk_idx >= self.chunks.len() {
            self.chunks.resize(chunk_idx + 1, None);
        }
        let chunk_arc =
            self.chunks[chunk_idx].get_or_insert_with(|| Arc::new(TextureArrayChunk::new()));
        let chunk = Arc::make_mut(chunk_arc);
        let prev = chunk.slots[lane].replace(slot);
        if prev.is_none() {
            chunk.populated[lane >> 6] |= 1u64 << (lane & 63);
            chunk.count += 1;
            self.len += 1;
        }
        prev
    }

    /// Removes any populated slot at `idx`, avoiding `CoW` cloning when already absent.
    pub(crate) fn remove(&mut self, idx: usize) -> Option<TextureArraySlot> {
        let chunk_idx = idx >> TEXTURE_ARRAY_CHUNK_SHIFT;
        let lane = idx & TEXTURE_ARRAY_CHUNK_MASK;
        let word_idx = lane >> 6;
        let bit = 1u64 << (lane & 63);
        let is_present = self
            .chunks
            .get(chunk_idx)
            .and_then(Option::as_deref)
            .is_some_and(|chunk| (chunk.populated[word_idx] & bit) != 0);
        if !is_present {
            return None;
        }
        let chunk_arc = self.chunks[chunk_idx].as_mut()?;
        let chunk = Arc::make_mut(chunk_arc);
        let prev = chunk.slots[lane].take();
        if prev.is_some() {
            chunk.populated[word_idx] &= !bit;
            chunk.count -= 1;
            self.len -= 1;
            if chunk.count == 0 {
                self.chunks[chunk_idx] = None;
                while self.chunks.last().is_some_and(Option::is_none) {
                    self.chunks.pop();
                }
            }
        }
        prev
    }

    /// Ascending iterator over all populated `(idx, &TextureArraySlot)` pairs.
    #[inline]
    pub(crate) fn iter(&self) -> ChunkedTextureSlotsIter<'_> {
        self.range_to(usize::MAX)
    }

    /// Ascending iterator over populated `(idx, &TextureArraySlot)` pairs with `idx < end`.
    pub(crate) fn range_to(&self, end: usize) -> ChunkedTextureSlotsIter<'_> {
        let mut iter = ChunkedTextureSlotsIter {
            chunks: &self.chunks,
            chunk_idx: 0,
            word_idx: 0,
            word_bits: 0,
            end_idx: end,
        };
        while iter.chunk_idx < iter.chunks.len() {
            if (iter.chunk_idx << TEXTURE_ARRAY_CHUNK_SHIFT) >= iter.end_idx {
                iter.chunk_idx = iter.chunks.len();
                break;
            }
            if let Some(chunk) = iter.chunks[iter.chunk_idx]
                .as_deref()
                .filter(|chunk| chunk.count != 0)
            {
                iter.word_bits = chunk.populated[0];
                break;
            }
            iter.chunk_idx += 1;
        }
        iter
    }

    /// Ascending iterator over populated slot indices.
    #[inline]
    pub(crate) fn keys(&self) -> impl Iterator<Item = usize> + '_ {
        self.iter().map(|(idx, _)| idx)
    }

    #[cfg(test)]
    pub(crate) fn shares_chunk(&self, other: &Self, chunk_idx: usize) -> bool {
        match (
            self.chunks.get(chunk_idx).and_then(Option::as_ref),
            other.chunks.get(chunk_idx).and_then(Option::as_ref),
        ) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }
}

/// Ascending sparse iterator over [`ChunkedTextureSlots`].
pub(crate) struct ChunkedTextureSlotsIter<'a> {
    chunks: &'a [Option<Arc<TextureArrayChunk>>],
    chunk_idx: usize,
    word_idx: usize,
    word_bits: u64,
    end_idx: usize,
}

impl<'a> Iterator for ChunkedTextureSlotsIter<'a> {
    type Item = (usize, &'a TextureArraySlot);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if self.word_bits != 0 {
                let bit = self.word_bits.trailing_zeros() as usize;
                self.word_bits &= self.word_bits - 1;
                let lane = (self.word_idx << 6) | bit;
                let idx = (self.chunk_idx << TEXTURE_ARRAY_CHUNK_SHIFT) | lane;
                if idx >= self.end_idx {
                    self.chunk_idx = self.chunks.len();
                    self.word_bits = 0;
                    return None;
                }
                if let Some(slot) = self.chunks[self.chunk_idx]
                    .as_deref()
                    .and_then(|chunk| chunk.slots[lane].as_ref())
                {
                    return Some((idx, slot));
                }
                continue;
            }
            if self.chunk_idx >= self.chunks.len() {
                return None;
            }
            self.word_idx += 1;
            if self.word_idx < 4 {
                if let Some(chunk) = self.chunks[self.chunk_idx].as_deref() {
                    self.word_bits = chunk.populated[self.word_idx];
                    continue;
                }
            }
            self.chunk_idx += 1;
            while self.chunk_idx < self.chunks.len() {
                if (self.chunk_idx << TEXTURE_ARRAY_CHUNK_SHIFT) >= self.end_idx {
                    self.chunk_idx = self.chunks.len();
                    return None;
                }
                if let Some(chunk) = self.chunks[self.chunk_idx]
                    .as_deref()
                    .filter(|chunk| chunk.count != 0)
                {
                    self.word_idx = 0;
                    self.word_bits = chunk.populated[0];
                    break;
                }
                self.chunk_idx += 1;
            }
        }
    }
}

/// Number of copy-on-write hash shards in [`ChunkedLiveImages`] (`128`).
const LIVE_IMAGE_SHARDS: usize = 128;

/// Fast non-cryptographic hasher for raw `u64` Vulkan `vk::Image` handles
/// inside [`ChunkedLiveImages`] shards (independent of shard selection bits).
#[derive(Default)]
struct ImageHandleHasher(u64);

impl Hasher for ImageHandleHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for &b in bytes {
            h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ u64::from(b);
        }
        self.0 = h;
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        let h = (self.0 ^ i).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        self.0 = h ^ (h >> 31);
    }
}

type LiveImageShardMap = HashMap<vk::Image, u32, BuildHasherDefault<ImageHandleHasher>>;

/// Copy-on-write sharded refcount map of live `vk::Image` handles in a
/// [`VulkanTextureArray`].
///
/// Shards live images across 128 small `CoW` maps so delta updates on a 20,000-slot
/// bindless array clone at most 1–2 tiny shards (~150 entries) while keeping
/// `contains_key` O(1).
#[derive(Clone, Default)]
pub(crate) struct ChunkedLiveImages {
    shards: Vec<Option<Arc<LiveImageShardMap>>>,
    unique_count: usize,
}

impl ChunkedLiveImages {
    #[inline]
    fn shard_index(img: vk::Image) -> usize {
        const { assert!(LIVE_IMAGE_SHARDS == 128) };
        usize::try_from((img.as_raw().wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 57).unwrap_or(0)
    }

    #[inline]
    #[must_use]
    pub(crate) const fn is_empty(&self) -> bool {
        self.unique_count == 0
    }

    #[inline]
    #[must_use]
    pub(crate) fn contains_key(&self, img: vk::Image) -> bool {
        self.get(img).is_some()
    }

    #[inline]
    #[must_use]
    pub(crate) fn get(&self, img: vk::Image) -> Option<u32> {
        if self.unique_count == 0 || img == vk::Image::null() {
            return None;
        }
        self.shards
            .get(Self::shard_index(img))?
            .as_deref()?
            .get(&img)
            .copied()
    }

    #[inline]
    fn inc(&mut self, img: vk::Image) {
        if img == vk::Image::null() {
            return;
        }
        if self.shards.is_empty() {
            self.shards.resize(LIVE_IMAGE_SHARDS, None);
        }
        let shard_idx = Self::shard_index(img);
        let shard_arc =
            self.shards[shard_idx].get_or_insert_with(|| Arc::new(LiveImageShardMap::default()));
        let shard = Arc::make_mut(shard_arc);
        let entry = shard.entry(img).or_insert(0);
        if *entry == 0 {
            self.unique_count += 1;
        }
        *entry += 1;
    }

    #[inline]
    fn dec(&mut self, img: vk::Image) {
        if img == vk::Image::null() || self.unique_count == 0 {
            return;
        }
        let shard_idx = Self::shard_index(img);
        let has_img = self
            .shards
            .get(shard_idx)
            .and_then(Option::as_deref)
            .is_some_and(|shard| shard.contains_key(&img));
        if !has_img {
            return;
        }
        let Some(shard_arc) = self.shards[shard_idx].as_mut() else {
            return;
        };
        let shard = Arc::make_mut(shard_arc);
        if let std::collections::hash_map::Entry::Occupied(mut occ) = shard.entry(img) {
            if *occ.get() <= 1 {
                occ.remove();
                self.unique_count -= 1;
                if shard.is_empty() {
                    self.shards[shard_idx] = None;
                    if self.unique_count == 0 {
                        self.shards.clear();
                    }
                }
            } else {
                *occ.get_mut() -= 1;
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn shares_shard(&self, other: &Self, img: vk::Image) -> bool {
        let shard_idx = Self::shard_index(img);
        match (
            self.shards.get(shard_idx).and_then(Option::as_ref),
            other.shards.get(shard_idx).and_then(Option::as_ref),
        ) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }
}

struct ImageArrayInner {
    fingerprint: ArrayFingerprint,
    len: usize,
    buffer_slots_map: BTreeMap<usize, ArrayBufferRange>,
    buffer_slots: Arc<[ArrayBufferRange]>,
    slots: Arc<BTreeMap<usize, ImageArraySlot>>,
    live_images: Arc<HashMap<vk::Image, u32>>,
    changes: SlotChangeLog,
}

struct TextureArrayInner {
    fingerprint: ArrayFingerprint,
    len: usize,
    buffer_slots_map: BTreeMap<usize, ArrayBufferRange>,
    buffer_slots: Arc<[ArrayBufferRange]>,
    slots: Arc<ChunkedTextureSlots>,
    live_images: Arc<ChunkedLiveImages>,
    changes: SlotChangeLog,
}

/// Slot changes kept per texture/image array. Older ones make room for newer ones.
const CHANGE_LOG_CAPACITY: usize = 65_536;

/// Pin changes kept process-wide. Older ones make room for newer ones.
const PIN_CHANGE_LOG_CAPACITY: usize = 256;

/// Source of the process-wide unique texture array identities.
static NEXT_TEXTURE_ARRAY_ID: AtomicU64 = AtomicU64::new(1);

/// Advances whenever a [`VulkanImageArray`] adds the first pin of an image or
/// removes the last one, which changes the layout that sampled descriptors of
/// that image need. Mirrors the generation of [`PIN_CHANGE_LOG`].
static GENERAL_PIN_GENERATION: AtomicU64 = AtomicU64::new(1);

/// Images whose pins changed in the latest generations.
static PIN_CHANGE_LOG: Mutex<PinChangeLog> = Mutex::new(PinChangeLog::new());

/// Generation of the `GENERAL` layout pins held by storage image arrays.
#[inline]
#[must_use]
pub(crate) fn general_pin_generation() -> u64 {
    GENERAL_PIN_GENERATION.load(Ordering::Acquire)
}

/// Note that each of `images` got its first `GENERAL` pin or lost its last one.
fn record_pin_changes(images: &[vk::Image]) {
    if images.is_empty() {
        return;
    }
    let mut log = PIN_CHANGE_LOG
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for &image in images {
        log.record(image);
    }
    GENERAL_PIN_GENERATION.store(log.generation, Ordering::Release);
    drop(log);
}

/// Indices of the `slots` whose image was pinned to `GENERAL` or released since
/// `since_generation`, or `None` if that is too long ago to tell.
///
/// `live_images` has to hold every image in `slots`. May also name slots whose
/// image changed after the current [`general_pin_generation`] was read.
#[must_use]
pub(crate) fn pin_changed_slots_since(
    since_generation: u64,
    live_images: &ChunkedLiveImages,
    slots: &ChunkedTextureSlots,
) -> Option<Vec<usize>> {
    if since_generation == general_pin_generation() {
        return Some(Vec::new());
    }
    PIN_CHANGE_LOG
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .changed_slots_since(since_generation, live_images, slots)
}

/// Bounded log of the images whose `GENERAL` pins changed, one per generation.
///
/// Lets a descriptor set find out that a storage image bound elsewhere is none of
/// its own, instead of checking every element.
struct PinChangeLog {
    /// Generation of the latest change.
    generation: u64,
    /// `(generation, image)` of the latest changes, without gaps.
    changes: VecDeque<(u64, vk::Image)>,
}

impl PinChangeLog {
    const fn new() -> Self {
        Self {
            generation: 1,
            changes: VecDeque::new(),
        }
    }

    fn record(&mut self, image: vk::Image) {
        self.generation += 1;
        if self.changes.len() >= PIN_CHANGE_LOG_CAPACITY {
            self.changes.pop_front();
        }
        self.changes.push_back((self.generation, image));
    }

    /// See [`pin_changed_slots_since`].
    fn changed_slots_since(
        &self,
        since_generation: u64,
        live_images: &ChunkedLiveImages,
        slots: &ChunkedTextureSlots,
    ) -> Option<Vec<usize>> {
        if since_generation >= self.generation {
            return Some(Vec::new());
        }
        let &(oldest, _) = self.changes.front()?;
        if oldest > since_generation + 1 {
            return None;
        }
        let first = self
            .changes
            .partition_point(|&(generation, _)| generation <= since_generation);
        let mut images: Vec<vk::Image> = self
            .changes
            .range(first..)
            .map(|&(_, image)| image)
            .filter(|&image| live_images.contains_key(image))
            .collect();
        if images.is_empty() {
            return Some(Vec::new());
        }
        images.sort_unstable();
        images.dedup();
        Some(
            slots
                .iter()
                .filter(|(_, slot)| images.binary_search(&slot.image).is_ok())
                .map(|(idx, _)| idx)
                .collect(),
        )
    }
}

/// Bounded log of the slots an array changed, in the order they changed.
///
/// Lets a descriptor set that is a few changes behind catch up by writing only
/// those slots instead of the whole array.
#[derive(Default)]
struct SlotChangeLog {
    /// Number of slot changes so far.
    mutation_seq: u64,
    /// Oldest version the log can still bring up to date.
    full_sync_seq: u64,
    /// `(mutation_seq, slot index)` of every change after `full_sync_seq`. Changes
    /// of one slot in a row share an entry with the latest `mutation_seq`.
    change_log: VecDeque<(u64, u32)>,
}

impl SlotChangeLog {
    fn record(&mut self, idx: usize) {
        self.mutation_seq += 1;
        let Ok(idx) = u32::try_from(idx) else {
            self.change_log.clear();
            self.full_sync_seq = self.mutation_seq;
            return;
        };
        if let Some(last) = self.change_log.back_mut().filter(|last| last.1 == idx) {
            last.0 = self.mutation_seq;
            return;
        }
        if self.change_log.len() >= CHANGE_LOG_CAPACITY {
            if let Some((oldest_seq, _)) = self.change_log.pop_front() {
                self.full_sync_seq = oldest_seq;
            }
        }
        self.change_log.push_back((self.mutation_seq, idx));
    }

    fn changed_slots_since(&self, since_seq: u64) -> Option<Vec<usize>> {
        if since_seq < self.full_sync_seq {
            return None;
        }
        let first = self
            .change_log
            .partition_point(|&(seq, _)| seq <= since_seq);
        let mut slots: Vec<usize> = self
            .change_log
            .range(first..)
            .map(|&(_, idx)| idx as usize)
            .collect();
        slots.sort_unstable();
        slots.dedup();
        Some(slots)
    }
}

#[inline]
fn image_ref_dec(live: &mut HashMap<vk::Image, u32>, img: vk::Image) {
    if img == vk::Image::null() {
        return;
    }
    if let Some(cnt) = live.get_mut(&img) {
        if *cnt <= 1 {
            live.remove(&img);
        } else {
            *cnt -= 1;
        }
    }
}

#[inline]
fn image_ref_inc(live: &mut HashMap<vk::Image, u32>, img: vk::Image) {
    if img != vk::Image::null() {
        *live.entry(img).or_insert(0) += 1;
    }
}

/// Version of the contents in a snapshot of a [`VulkanImageArray`], with
/// access to the changes made since older versions.
#[derive(Clone)]
pub(crate) struct ImageArrayRevision {
    array_id: u64,
    mutation_seq: u64,
    slots: Arc<Mutex<ImageArrayInner>>,
}

impl ImageArrayRevision {
    /// Unique identity of the array.
    #[inline]
    #[must_use]
    pub(crate) const fn array_id(&self) -> u64 {
        self.array_id
    }

    /// Number of slot changes the snapshot contains.
    #[inline]
    #[must_use]
    pub(crate) const fn mutation_seq(&self) -> u64 {
        self.mutation_seq
    }

    /// See [`VulkanImageArray::changed_slots_since`]. May also name slots that
    /// changed after the snapshot was taken.
    #[must_use]
    pub(crate) fn changed_slots_since(&self, since_seq: u64) -> Option<Vec<usize>> {
        self.slots
            .lock()
            .expect("image array lock")
            .changes
            .changed_slots_since(since_seq)
    }
}

/// Bindable array of storage images or storage texel buffers (`IImageArray`).
///
/// Backed by a sparse `BTreeMap` of populated slots so huge bindless pools
/// (e.g. 524,288 entries) allocate O(populated) memory and never `memcpy`
/// megabytes on single-slot updates. Non-buffer images live in this array are
/// refcount-pinned to `GENERAL` layout until overwritten, cleared, or dropped.
pub struct VulkanImageArray {
    array_id: u64,
    is_buffer: bool,
    slots: Arc<Mutex<ImageArrayInner>>,
    newly_pinned: Arc<NewlyPinnedImageQueue>,
}

impl Default for VulkanImageArray {
    fn default() -> Self {
        Self::new(0, false)
    }
}

impl VulkanImageArray {
    /// Create a new image array of `size` logical slots.
    #[must_use]
    pub fn new(size: i32, is_buffer: bool) -> Self {
        let len = usize::try_from(size).unwrap_or(0);
        Self {
            array_id: NEXT_TEXTURE_ARRAY_ID.fetch_add(1, Ordering::Relaxed),
            is_buffer,
            slots: Arc::new(Mutex::new(ImageArrayInner {
                fingerprint: ArrayFingerprint::default(),
                len,
                buffer_slots_map: BTreeMap::new(),
                buffer_slots: Vec::new().into(),
                slots: Arc::new(BTreeMap::new()),
                live_images: Arc::new(HashMap::new()),
                changes: SlotChangeLog::default(),
            })),
            newly_pinned: Arc::new(NewlyPinnedImageQueue::default()),
        }
    }

    /// Identity and version of the contents as `(array_id, mutation_seq)`. The
    /// identity is never reused; the version advances on every real slot change.
    ///
    /// # Panics
    ///
    /// Panics if the internal mutex is poisoned.
    #[must_use]
    pub fn version(&self) -> (u64, u64) {
        let mutation_seq = self
            .slots
            .lock()
            .expect("image array lock")
            .changes
            .mutation_seq;
        (self.array_id, mutation_seq)
    }

    /// Indices of the slots that changed after version `since_seq`, in ascending
    /// order, or `None` if the log no longer reaches back that far and every slot
    /// has to be brought up to date.
    ///
    /// # Panics
    ///
    /// Panics if the internal mutex is poisoned.
    #[must_use]
    pub fn changed_slots_since(&self, since_seq: u64) -> Option<Vec<usize>> {
        self.slots
            .lock()
            .expect("image array lock")
            .changes
            .changed_slots_since(since_seq)
    }

    /// Whether this array stores texel buffer views rather than 2D/3D image views.
    #[must_use]
    pub const fn is_buffer(&self) -> bool {
        self.is_buffer
    }

    /// Logical number of slots in this array.
    ///
    /// # Panics
    ///
    /// Panics if the internal mutex is poisoned.
    #[must_use]
    pub fn len(&self) -> usize {
        self.slots.lock().expect("image array lock").len
    }

    /// Whether the array has zero logical slots.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Lock-free O(1) check for whether any newly pinned storage images still
    /// need a transition to `GENERAL`.
    #[inline]
    #[must_use]
    #[allow(dead_code)]
    pub(crate) fn has_untransitioned_pinned(&self) -> bool {
        self.newly_pinned.has_pending()
    }

    /// Drain all images newly pinned to `GENERAL` while in another layout so
    /// pre-draw / pre-compute transition engines can transition them in O(1).
    #[allow(dead_code)]
    pub(crate) fn take_untransitioned_pinned(
        &self,
    ) -> Vec<(vk::Image, vk::ImageAspectFlags, ImageLayoutCell)> {
        self.newly_pinned.take()
    }

    /// Shared handle to this array's newly-pinned transition queue (allowing
    /// bound pipeline snapshots to drain late `set_images` updates in O(1)).
    #[must_use]
    #[allow(dead_code)]
    pub(crate) fn newly_pinned_queue(&self) -> Arc<NewlyPinnedImageQueue> {
        Arc::clone(&self.newly_pinned)
    }

    /// [`Self::snapshot_with_revision`] without the revision.
    #[cfg(test)]
    #[allow(clippy::type_complexity)]
    pub(crate) fn snapshot_arc_with_images(
        &self,
    ) -> (
        u64,
        u64,
        Arc<[ArrayBufferRange]>,
        Arc<BTreeMap<usize, ImageArraySlot>>,
        Arc<HashMap<vk::Image, u32>>,
    ) {
        let (lo, hi, buffer_slots, slots, live_images, _) = self.snapshot_with_revision();
        (lo, hi, buffer_slots, slots, live_images)
    }

    /// O(1) shared snapshot `(fingerprint_lo, fingerprint_hi, buffer_slots, slots,
    /// live_images, revision)` including compact live buffer ranges, refcounted
    /// live `vk::Image` handles for exact render-target feedback-loop detection
    /// (`general_subpass_mask`), and the version of the contents for incremental
    /// bindless descriptor updates.
    #[allow(clippy::type_complexity)]
    pub(crate) fn snapshot_with_revision(
        &self,
    ) -> (
        u64,
        u64,
        Arc<[ArrayBufferRange]>,
        Arc<BTreeMap<usize, ImageArraySlot>>,
        Arc<HashMap<vk::Image, u32>>,
        ImageArrayRevision,
    ) {
        let guard = self.slots.lock().expect("image array lock");
        (
            guard.fingerprint.0,
            guard.fingerprint.1,
            Arc::clone(&guard.buffer_slots),
            Arc::clone(&guard.slots),
            Arc::clone(&guard.live_images),
            ImageArrayRevision {
                array_id: self.array_id,
                mutation_seq: guard.changes.mutation_seq,
                slots: Arc::clone(&self.slots),
            },
        )
    }

    /// Materialize a dense snapshot of the current array slots (used for small
    /// inline arrays and tests).
    pub(crate) fn snapshot(&self) -> Vec<ImageArraySlot> {
        let (len, sparse) = {
            let guard = self.slots.lock().expect("image array lock");
            (guard.len, Arc::clone(&guard.slots))
        };
        let mut out = vec![ImageArraySlot::default(); len];
        for (&idx, slot) in sparse.as_ref() {
            if let Some(dst) = out.get_mut(idx) {
                *dst = slot.clone();
            }
        }
        out
    }
}

impl Drop for VulkanImageArray {
    fn drop(&mut self) {
        let state = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut pin_changes = Vec::new();
        for slot in state.slots.values() {
            if let Some(ref layout) = slot.layout {
                layout.unpin_general();
                if !layout.is_pinned_general() {
                    pin_changes.push(slot.image);
                }
            }
        }
        drop(state);
        record_pin_changes(&pin_changes);
        self.newly_pinned.clear();
    }
}

impl ImageArray for VulkanImageArray {
    type Texture = VulkanTexture;

    #[allow(clippy::too_many_lines)]
    fn set_images(&self, index: i32, images: &[&Self::Texture]) {
        let Ok(start) = usize::try_from(index) else {
            return;
        };
        if images.is_empty() {
            return;
        }
        let make_slot = |tex: &Self::Texture| -> ImageArraySlot {
            let (bv, bh, buffer_offset, buffer_len) = tex.buffer_view_and_range();
            if bv != vk::BufferView::null() || self.is_buffer {
                ImageArraySlot {
                    image_view: vk::ImageView::null(),
                    image: vk::Image::null(),
                    aspect: vk::ImageAspectFlags::empty(),
                    layout: None,
                    buffer_view: bv,
                    buffer_handle: bh,
                    buffer_offset,
                    buffer_len,
                    texel_format: tex.texel_format(),
                    is_buffer: true,
                }
            } else {
                tex.mark_in_descriptor_array();
                let img = tex.image();
                let view = tex.storage_view();
                let has_img = img != vk::Image::null() && view != vk::ImageView::null();
                ImageArraySlot {
                    image_view: view,
                    image: img,
                    aspect: if has_img {
                        tex.aspect()
                    } else {
                        vk::ImageAspectFlags::empty()
                    },
                    layout: has_img.then(|| tex.layout_cell().clone()),
                    buffer_view: vk::BufferView::null(),
                    buffer_handle: ryujinx_graphics_gal::BufferHandle::NULL,
                    buffer_offset: 0,
                    buffer_len: 0,
                    texel_format: vk::Format::UNDEFINED,
                    is_buffer: false,
                }
            }
        };
        let single_buf;
        let vec_buf: Vec<ImageArraySlot>;
        let updates: &[ImageArraySlot] = if images.len() == 1 {
            single_buf = [make_slot(images[0])];
            &single_buf
        } else {
            vec_buf = images.iter().map(|tex| make_slot(tex)).collect();
            &vec_buf
        };
        let mut guard = self.slots.lock().expect("image array lock");
        let grows = start + updates.len() > guard.len;
        let changed = grows
            || updates.iter().enumerate().any(|(offset, slot)| {
                let idx = start + offset;
                let is_empty = slot.image_view == vk::ImageView::null()
                    && slot.buffer_view == vk::BufferView::null();
                guard
                    .slots
                    .get(&idx)
                    .map_or(!is_empty, |prev| is_empty || prev != slot)
            });
        if !changed {
            return;
        }
        if grows {
            guard.len = start + updates.len();
        }
        let mut buffer_slots_changed = false;
        let mut pin_changes = Vec::new();
        let state = &mut *guard;
        let fingerprint = &mut state.fingerprint;
        let buffer_slots_map = &mut state.buffer_slots_map;
        let slots = Arc::make_mut(&mut state.slots);
        let live_imgs = Arc::make_mut(&mut state.live_images);
        let change_log = &mut state.changes;
        for (offset, slot) in updates.iter().enumerate() {
            let idx = start + offset;
            if slot.image_view == vk::ImageView::null()
                && slot.buffer_view == vk::BufferView::null()
            {
                if let Some(prev) = slots.remove(&idx) {
                    change_log.record(idx);
                    fingerprint.toggle(idx, prev.fingerprint_words());
                    buffer_slots_changed |= buffer_slots_map.remove(&idx).is_some();
                    image_ref_dec(live_imgs, prev.image);
                    if let Some(ref prev_layout) = prev.layout {
                        prev_layout.unpin_general();
                        if !prev_layout.is_pinned_general() {
                            pin_changes.push(prev.image);
                        }
                    }
                }
            } else {
                if slot.is_buffer && slot.buffer_handle != ryujinx_graphics_gal::BufferHandle::NULL
                {
                    let range = ArrayBufferRange {
                        handle: slot.buffer_handle,
                        offset: slot.buffer_offset,
                        len: slot.buffer_len,
                    };
                    if buffer_slots_map.insert(idx, range) != Some(range) {
                        buffer_slots_changed = true;
                    }
                } else if buffer_slots_map.remove(&idx).is_some() {
                    buffer_slots_changed = true;
                }
                // Pin the incoming image BEFORE unpinning the replaced one so
                // rebinding a different view of the same backing image never
                // transiently drops `pinned_general_refs` to 0.
                if let Some(ref next_layout) = slot.layout {
                    if !next_layout.is_pinned_general() {
                        pin_changes.push(slot.image);
                    }
                    next_layout.pin_general();
                    if next_layout.get() != vk::ImageLayout::GENERAL {
                        self.newly_pinned
                            .push(slot.image, slot.aspect, next_layout.clone());
                    }
                }
                fingerprint.toggle(idx, slot.fingerprint_words());
                let prev = slots.insert(idx, slot.clone());
                let slot_changed = prev.as_ref() != Some(slot);
                let prev_img = if let Some(prev) = prev {
                    fingerprint.toggle(idx, prev.fingerprint_words());
                    if let Some(ref prev_layout) = prev.layout {
                        prev_layout.unpin_general();
                        if !prev_layout.is_pinned_general() {
                            pin_changes.push(prev.image);
                        }
                    }
                    prev.image
                } else {
                    vk::Image::null()
                };
                if slot_changed {
                    change_log.record(idx);
                }
                if prev_img != slot.image {
                    image_ref_dec(live_imgs, prev_img);
                    image_ref_inc(live_imgs, slot.image);
                }
            }
        }
        if buffer_slots_changed {
            state.buffer_slots = state
                .buffer_slots_map
                .values()
                .copied()
                .collect::<Vec<_>>()
                .into();
        }
        record_pin_changes(&pin_changes);
        drop(guard);
    }
}

/// One bound entry in a [`VulkanTextureArray`].
#[derive(Clone, Default, PartialEq, Eq)]
pub(crate) struct TextureArraySlot {
    pub(crate) image_view: vk::ImageView,
    pub(crate) image: vk::Image,
    pub(crate) buffer_view: vk::BufferView,
    pub(crate) buffer_handle: ryujinx_graphics_gal::BufferHandle,
    pub(crate) buffer_offset: usize,
    pub(crate) buffer_len: usize,
    pub(crate) texel_format: vk::Format,
    pub(crate) sampler: vk::Sampler,
    pub(crate) is_buffer: bool,
    pub(crate) layout: Option<ImageLayoutCell>,
    pub(crate) is_rt_capable: bool,
}

impl TextureArraySlot {
    /// Everything that identifies the slot's contents. The image and buffer are
    /// included so a view handle reused by the driver never looks unchanged.
    fn fingerprint_words(&self) -> [u64; 5] {
        [
            self.image_view.as_raw(),
            self.image.as_raw(),
            self.buffer_view.as_raw(),
            self.buffer_handle.as_raw(),
            self.sampler.as_raw(),
        ]
    }

    /// Shared layout cell for this slot's backing image, if any.
    #[inline]
    #[must_use]
    #[allow(dead_code)]
    pub(crate) const fn layout_cell(&self) -> Option<&ImageLayoutCell> {
        self.layout.as_ref()
    }

    /// Whether this slot's backing image can be bound as a color or
    /// depth/stencil render-target attachment.
    #[inline]
    #[must_use]
    #[allow(dead_code)]
    pub(crate) const fn is_rt_capable(&self) -> bool {
        self.is_rt_capable
    }

    /// Compute the descriptor image layout for this sampled slot under the
    /// active layout mode, accounting for `GENERAL` pinning and active
    /// render-target feedback-loop aliasing.
    #[inline]
    #[must_use]
    #[allow(dead_code)]
    pub(crate) fn descriptor_image_layout(&self, is_feedback_aliased: bool) -> vk::ImageLayout {
        self.descriptor_image_layout_for(
            is_feedback_aliased,
            crate::texture::PERSISTENT_OPTIMAL_LAYOUTS_ACTIVE,
        )
    }

    /// Parameterized variant of [`Self::descriptor_image_layout`] for tests.
    #[inline]
    #[must_use]
    pub(crate) fn descriptor_image_layout_for(
        &self,
        is_feedback_aliased: bool,
        persistent_optimal: bool,
    ) -> vk::ImageLayout {
        if !persistent_optimal {
            return vk::ImageLayout::GENERAL;
        }
        self.layout
            .as_ref()
            .map_or(vk::ImageLayout::GENERAL, |cell| {
                if cell.is_pinned_general() || (self.is_rt_capable && is_feedback_aliased) {
                    vk::ImageLayout::GENERAL
                } else {
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                }
            })
    }
}

/// Bindable array of sampled textures + samplers (`ITextureArray`).
///
/// Backed by a sparse `BTreeMap` of populated slots so huge bindless pools
/// (e.g. 524,288 entries) allocate O(populated) memory and never `memcpy`
/// megabytes on single-slot updates. A bounded change log lets descriptor sets
/// follow the array by writing only the slots that changed.
pub struct VulkanTextureArray {
    array_id: u64,
    is_buffer: bool,
    slots: Arc<Mutex<TextureArrayInner>>,
}

/// Version of the contents in a snapshot of a [`VulkanTextureArray`], with
/// access to the changes made since older versions.
#[derive(Clone)]
pub(crate) struct TextureArrayRevision {
    array_id: u64,
    mutation_seq: u64,
    slots: Arc<Mutex<TextureArrayInner>>,
}

impl TextureArrayRevision {
    /// Unique identity of the array.
    #[inline]
    #[must_use]
    pub(crate) const fn array_id(&self) -> u64 {
        self.array_id
    }

    /// Number of slot changes the snapshot contains.
    #[inline]
    #[must_use]
    pub(crate) const fn mutation_seq(&self) -> u64 {
        self.mutation_seq
    }

    /// See [`VulkanTextureArray::changed_slots_since`]. May also name slots that
    /// changed after the snapshot was taken.
    #[must_use]
    pub(crate) fn changed_slots_since(&self, since_seq: u64) -> Option<Vec<usize>> {
        self.slots
            .lock()
            .expect("texture array lock")
            .changes
            .changed_slots_since(since_seq)
    }
}

impl Default for VulkanTextureArray {
    fn default() -> Self {
        Self::new(0, false)
    }
}

impl VulkanTextureArray {
    /// Create a new texture+sampler array of `size` logical slots.
    #[must_use]
    pub fn new(size: i32, is_buffer: bool) -> Self {
        let len = usize::try_from(size).unwrap_or(0);
        Self {
            array_id: NEXT_TEXTURE_ARRAY_ID.fetch_add(1, Ordering::Relaxed),
            is_buffer,
            slots: Arc::new(Mutex::new(TextureArrayInner {
                fingerprint: ArrayFingerprint::default(),
                len,
                buffer_slots_map: BTreeMap::new(),
                buffer_slots: Vec::new().into(),
                slots: Arc::new(ChunkedTextureSlots::default()),
                live_images: Arc::new(ChunkedLiveImages::default()),
                changes: SlotChangeLog::default(),
            })),
        }
    }

    /// Identity and version of the contents as `(array_id, mutation_seq)`. The
    /// identity is never reused; the version advances on every real slot change.
    ///
    /// # Panics
    ///
    /// Panics if the internal mutex is poisoned.
    #[must_use]
    pub fn version(&self) -> (u64, u64) {
        let mutation_seq = self
            .slots
            .lock()
            .expect("texture array lock")
            .changes
            .mutation_seq;
        (self.array_id, mutation_seq)
    }

    /// Indices of the slots that changed after version `since_seq`, in ascending
    /// order, or `None` if the log no longer reaches back that far and every slot
    /// has to be brought up to date.
    ///
    /// # Panics
    ///
    /// Panics if the internal mutex is poisoned.
    #[must_use]
    pub fn changed_slots_since(&self, since_seq: u64) -> Option<Vec<usize>> {
        self.slots
            .lock()
            .expect("texture array lock")
            .changes
            .changed_slots_since(since_seq)
    }

    /// Whether this array stores uniform texel buffers rather than sampled images.
    #[must_use]
    pub const fn is_buffer(&self) -> bool {
        self.is_buffer
    }

    /// Logical number of slots in this array.
    ///
    /// # Panics
    ///
    /// Panics if the internal mutex is poisoned.
    #[must_use]
    pub fn len(&self) -> usize {
        self.slots.lock().expect("texture array lock").len
    }

    /// Whether the array has zero logical slots.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// [`Self::snapshot_with_revision`] without the revision.
    #[cfg(test)]
    #[allow(clippy::type_complexity)]
    pub(crate) fn snapshot_arc_with_images(
        &self,
    ) -> (
        u64,
        u64,
        Arc<[ArrayBufferRange]>,
        Arc<ChunkedTextureSlots>,
        Arc<ChunkedLiveImages>,
    ) {
        let (lo, hi, buffer_slots, slots, live_images, _) = self.snapshot_with_revision();
        (lo, hi, buffer_slots, slots, live_images)
    }

    /// O(1) shared snapshot of texture array slots, live images, and revision.
    ///
    /// Returns `(fingerprint_lo, fingerprint_hi, buffer_slots, slots,
    /// live_images, revision)` including compact live buffer ranges, refcounted
    /// live `vk::Image` handles for exact render-target feedback-loop detection
    /// (`general_subpass_mask`), and the version of the contents for
    /// incremental descriptor updates.
    #[allow(clippy::type_complexity)]
    pub(crate) fn snapshot_with_revision(
        &self,
    ) -> (
        u64,
        u64,
        Arc<[ArrayBufferRange]>,
        Arc<ChunkedTextureSlots>,
        Arc<ChunkedLiveImages>,
        TextureArrayRevision,
    ) {
        let guard = self.slots.lock().expect("texture array lock");
        (
            guard.fingerprint.0,
            guard.fingerprint.1,
            Arc::clone(&guard.buffer_slots),
            Arc::clone(&guard.slots),
            Arc::clone(&guard.live_images),
            TextureArrayRevision {
                array_id: self.array_id,
                mutation_seq: guard.changes.mutation_seq,
                slots: Arc::clone(&self.slots),
            },
        )
    }

    /// Materialize a dense snapshot of the current array slots (used for small
    /// inline arrays and tests).
    pub(crate) fn snapshot(&self) -> Vec<TextureArraySlot> {
        let (len, sparse) = {
            let guard = self.slots.lock().expect("texture array lock");
            (guard.len, Arc::clone(&guard.slots))
        };
        let mut out = vec![TextureArraySlot::default(); len];
        for (idx, slot) in sparse.iter() {
            if let Some(dst) = out.get_mut(idx) {
                *dst = slot.clone();
            }
        }
        out
    }
}

struct TexSlotUpdate {
    image_view: vk::ImageView,
    image: vk::Image,
    buffer_view: vk::BufferView,
    buffer_handle: ryujinx_graphics_gal::BufferHandle,
    buffer_offset: usize,
    buffer_len: usize,
    texel_format: vk::Format,
    is_buffer: bool,
    layout: Option<ImageLayoutCell>,
    is_rt_capable: bool,
}

impl VulkanTextureArray {
    #[inline]
    fn build_tex_slot_update(&self, tex: &VulkanTexture) -> TexSlotUpdate {
        let (bv, bh, buffer_offset, buffer_len) = tex.buffer_view_and_range();
        if bv != vk::BufferView::null() || self.is_buffer {
            TexSlotUpdate {
                image_view: vk::ImageView::null(),
                image: vk::Image::null(),
                buffer_view: bv,
                buffer_handle: bh,
                buffer_offset,
                buffer_len,
                texel_format: tex.texel_format(),
                is_buffer: true,
                layout: None,
                is_rt_capable: false,
            }
        } else {
            tex.mark_in_descriptor_array();
            let img = tex.image();
            let view = tex.sampled_view();
            let has_img = img != vk::Image::null() && view != vk::ImageView::null();
            TexSlotUpdate {
                image_view: view,
                image: img,
                buffer_view: vk::BufferView::null(),
                buffer_handle: ryujinx_graphics_gal::BufferHandle::NULL,
                buffer_offset: 0,
                buffer_len: 0,
                texel_format: vk::Format::UNDEFINED,
                is_buffer: false,
                layout: has_img.then(|| tex.layout_cell().clone()),
                is_rt_capable: has_img && tex.is_rt_capable(),
            }
        }
    }

    fn apply_sampler_updates(&self, updates: &[(usize, vk::Sampler)]) {
        if updates.is_empty() {
            return;
        }
        let max_end = updates
            .iter()
            .map(|&(idx, _)| idx.saturating_add(1))
            .max()
            .unwrap_or(0);
        let mut guard = self.slots.lock().expect("texture array lock");
        let grows = max_end > guard.len;
        let changed = grows
            || updates.iter().any(|&(idx, handle)| {
                guard.slots.get(idx).map_or_else(
                    || handle != vk::Sampler::null(),
                    |prev| prev.sampler != handle,
                )
            });
        if !changed {
            return;
        }
        if grows {
            guard.len = max_end;
        }
        let mut buffer_slots_changed = false;
        let state = &mut *guard;
        let fingerprint = &mut state.fingerprint;
        let buffer_slots_map = &mut state.buffer_slots_map;
        let slots = Arc::make_mut(&mut state.slots);
        for &(idx, handle) in updates {
            let current = slots
                .get(idx)
                .map_or(vk::Sampler::null(), |slot| slot.sampler);
            if current == handle {
                continue;
            }
            state.changes.record(idx);
            let prev = slots.remove(idx);
            if let Some(prev) = &prev {
                fingerprint.toggle(idx, prev.fingerprint_words());
            }
            let slot = TextureArraySlot {
                sampler: handle,
                ..prev.unwrap_or_default()
            };
            if slot.image_view != vk::ImageView::null()
                || slot.buffer_view != vk::BufferView::null()
                || slot.sampler != vk::Sampler::null()
            {
                fingerprint.toggle(idx, slot.fingerprint_words());
                slots.insert(idx, slot);
            } else {
                buffer_slots_changed |= buffer_slots_map.remove(&idx).is_some();
            }
        }
        if buffer_slots_changed {
            state.buffer_slots = state
                .buffer_slots_map
                .values()
                .copied()
                .collect::<Vec<_>>()
                .into();
        }
        drop(guard);
    }

    #[allow(clippy::too_many_lines)]
    fn apply_tex_slot_updates(&self, updates: &[(usize, TexSlotUpdate)]) {
        if updates.is_empty() {
            return;
        }
        let max_end = updates
            .iter()
            .map(|(idx, _)| idx.saturating_add(1))
            .max()
            .unwrap_or(0);
        let mut guard = self.slots.lock().expect("texture array lock");
        let grows = max_end > guard.len;
        let changed = grows
            || updates.iter().any(|(idx, upd)| {
                guard.slots.get(*idx).map_or_else(
                    || {
                        upd.image_view != vk::ImageView::null()
                            || upd.buffer_view != vk::BufferView::null()
                    },
                    |prev| {
                        let next_empty = upd.image_view == vk::ImageView::null()
                            && upd.buffer_view == vk::BufferView::null()
                            && prev.sampler == vk::Sampler::null();
                        next_empty
                            || prev.image_view != upd.image_view
                            || prev.image != upd.image
                            || prev.buffer_view != upd.buffer_view
                            || prev.buffer_handle != upd.buffer_handle
                            || prev.buffer_offset != upd.buffer_offset
                            || prev.buffer_len != upd.buffer_len
                            || prev.texel_format != upd.texel_format
                            || prev.is_buffer != upd.is_buffer
                            || prev.layout != upd.layout
                            || prev.is_rt_capable != upd.is_rt_capable
                    },
                )
            });
        if !changed {
            return;
        }
        if grows {
            guard.len = max_end;
        }
        let mut buffer_slots_changed = false;
        let state = &mut *guard;
        let fingerprint = &mut state.fingerprint;
        let buffer_slots_map = &mut state.buffer_slots_map;
        let slots = Arc::make_mut(&mut state.slots);
        for (idx, upd) in updates {
            let idx = *idx;
            let sampler = slots.get(idx).map_or(vk::Sampler::null(), |s| s.sampler);
            if upd.image_view == vk::ImageView::null()
                && upd.buffer_view == vk::BufferView::null()
                && sampler == vk::Sampler::null()
            {
                if let Some(prev) = slots.remove(idx) {
                    fingerprint.toggle(idx, prev.fingerprint_words());
                    buffer_slots_changed |= buffer_slots_map.remove(&idx).is_some();
                    if prev.image != vk::Image::null() {
                        Arc::make_mut(&mut state.live_images).dec(prev.image);
                    }
                    state.changes.record(idx);
                }
            } else {
                let slot = TextureArraySlot {
                    image_view: upd.image_view,
                    image: upd.image,
                    buffer_view: upd.buffer_view,
                    buffer_handle: upd.buffer_handle,
                    buffer_offset: upd.buffer_offset,
                    buffer_len: upd.buffer_len,
                    texel_format: upd.texel_format,
                    sampler,
                    is_buffer: upd.is_buffer,
                    layout: upd.layout.clone(),
                    is_rt_capable: upd.is_rt_capable,
                };
                if slots.get(idx) == Some(&slot) {
                    continue;
                }
                if upd.is_buffer && upd.buffer_handle != ryujinx_graphics_gal::BufferHandle::NULL {
                    let range = ArrayBufferRange {
                        handle: upd.buffer_handle,
                        offset: upd.buffer_offset,
                        len: upd.buffer_len,
                    };
                    if buffer_slots_map.insert(idx, range) != Some(range) {
                        buffer_slots_changed = true;
                    }
                } else if buffer_slots_map.remove(&idx).is_some() {
                    buffer_slots_changed = true;
                }
                state.changes.record(idx);
                fingerprint.toggle(idx, slot.fingerprint_words());
                let prev = slots.insert(idx, slot);
                let prev_img = prev.map_or(vk::Image::null(), |prev| {
                    fingerprint.toggle(idx, prev.fingerprint_words());
                    prev.image
                });
                if prev_img != upd.image {
                    let live_imgs = Arc::make_mut(&mut state.live_images);
                    live_imgs.dec(prev_img);
                    live_imgs.inc(upd.image);
                }
            }
        }
        if buffer_slots_changed {
            state.buffer_slots = state
                .buffer_slots_map
                .values()
                .copied()
                .collect::<Vec<_>>()
                .into();
        }
        drop(guard);
    }
}

impl TextureArray for VulkanTextureArray {
    type Texture = VulkanTexture;
    type Sampler = VulkanSampler;

    fn set_samplers(&self, index: i32, samplers: &[&Self::Sampler]) {
        // Buffer textures use VkBufferView descriptors and do not have
        // samplers (mirrors Ryubing 1.4.8 `TextureArray.cs:57`).
        if self.is_buffer || samplers.is_empty() {
            return;
        }
        let Ok(start) = usize::try_from(index) else {
            return;
        };
        if samplers.len() == 1 {
            self.apply_sampler_updates(&[(start, samplers[0].handle())]);
        } else {
            let updates: Vec<(usize, vk::Sampler)> = samplers
                .iter()
                .enumerate()
                .map(|(offset, sampler)| (start + offset, sampler.handle()))
                .collect();
            self.apply_sampler_updates(&updates);
        }
    }

    fn set_samplers_sparse(&self, updates: &[(i32, &Self::Sampler)]) {
        if self.is_buffer || updates.is_empty() {
            return;
        }
        if updates.len() == 1 {
            if let Ok(idx) = usize::try_from(updates[0].0) {
                self.apply_sampler_updates(&[(idx, updates[0].1.handle())]);
            }
        } else {
            let resolved: Vec<(usize, vk::Sampler)> = updates
                .iter()
                .filter_map(|&(index, sampler)| {
                    usize::try_from(index)
                        .ok()
                        .map(|idx| (idx, sampler.handle()))
                })
                .collect();
            self.apply_sampler_updates(&resolved);
        }
    }

    fn set_textures(&self, index: i32, textures: &[&Self::Texture]) {
        let Ok(start) = usize::try_from(index) else {
            return;
        };
        if textures.is_empty() {
            return;
        }
        if textures.len() == 1 {
            let single = [(start, self.build_tex_slot_update(textures[0]))];
            self.apply_tex_slot_updates(&single);
        } else {
            let updates: Vec<(usize, TexSlotUpdate)> = textures
                .iter()
                .enumerate()
                .map(|(offset, tex)| (start + offset, self.build_tex_slot_update(tex)))
                .collect();
            self.apply_tex_slot_updates(&updates);
        }
    }

    fn set_textures_sparse(&self, updates: &[(i32, &Self::Texture)]) {
        if updates.is_empty() {
            return;
        }
        if updates.len() == 1 {
            if let Ok(idx) = usize::try_from(updates[0].0) {
                let single = [(idx, self.build_tex_slot_update(updates[0].1))];
                self.apply_tex_slot_updates(&single);
            }
        } else {
            let resolved: Vec<(usize, TexSlotUpdate)> = updates
                .iter()
                .filter_map(|&(index, tex)| {
                    usize::try_from(index)
                        .ok()
                        .map(|idx| (idx, self.build_tex_slot_update(tex)))
                })
                .collect();
            self.apply_tex_slot_updates(&resolved);
        }
    }
}

// ---------------------------------------------------------------------------
// Presentation Window
// ---------------------------------------------------------------------------

enum ActiveAaEffect {
    Fxaa(Box<FxaaEffect>),
    Smaa(Box<SmaaEffect>),
}

enum ActiveScalingEffect {
    Area(Box<AreaScalingEffect>),
    Fsr(Box<FsrScalingEffect>),
}

struct WindowState {
    swapchain: Option<VulkanSwapchain>,
    requested_size: Option<(u32, u32)>,
    vsync_mode: VSyncMode,
    color_space_passthrough: bool,
    swapchain_dirty: bool,
    anti_aliasing: AntiAliasing,
    scaling_filter: ScalingFilter,
    scaling_filter_level: f32,
    aa_effect: Option<ActiveAaEffect>,
    scaling_effect: Option<ActiveScalingEffect>,
    screenshot_requested: bool,
    last_screenshot: Option<ScreenCaptureImageInfo>,
}

impl WindowState {
    const fn new() -> Self {
        Self {
            swapchain: None,
            requested_size: None,
            vsync_mode: VSyncMode::Switch,
            color_space_passthrough: false,
            swapchain_dirty: false,
            anti_aliasing: AntiAliasing::None,
            scaling_filter: ScalingFilter::Bilinear,
            scaling_filter_level: 80.0,
            aa_effect: None,
            scaling_effect: None,
            screenshot_requested: false,
            last_screenshot: None,
        }
    }

    /// Destroy the swapchain, which waits for the device to become idle.
    fn drop_swapchain(&mut self, device: &VulkanDevice) {
        if let Some(swapchain) = self.swapchain.take() {
            let _transfer_queue = device.lock_transfer_queue();
            drop(swapchain);
        }
    }

    fn ensure_swapchain(
        &mut self,
        device: &Arc<VulkanDevice>,
        target_w: u32,
        target_h: u32,
    ) -> Result<(), VulkanError> {
        if self.swapchain.is_none() {
            let mut sc = VulkanSwapchain::new(Arc::clone(device), target_w, target_h)?;
            if self.vsync_mode != sc.vsync_mode()
                || self.color_space_passthrough != sc.color_space_passthrough()
            {
                let _transfer_queue = device.lock_transfer_queue();
                sc.recreate(
                    target_w,
                    target_h,
                    self.vsync_mode,
                    self.color_space_passthrough,
                )?;
            }
            self.swapchain = Some(sc);
            self.swapchain_dirty = false;
        } else if self.swapchain_dirty
            || self.swapchain.as_ref().is_some_and(|sc| {
                sc.extent().width != target_w
                    || sc.extent().height != target_h
                    || sc.vsync_mode() != self.vsync_mode
                    || sc.color_space_passthrough() != self.color_space_passthrough
            })
        {
            let vsync = self.vsync_mode;
            let passthrough = self.color_space_passthrough;
            if let Some(ref mut sc) = self.swapchain {
                let _transfer_queue = device.lock_transfer_queue();
                sc.recreate(target_w, target_h, vsync, passthrough)?;
            }
            self.swapchain_dirty = false;
        }
        Ok(())
    }

    fn ensure_aa_effect(&mut self, device: &Arc<VulkanDevice>) {
        match self.anti_aliasing {
            AntiAliasing::None => {
                self.aa_effect = None;
            }
            AntiAliasing::Fxaa => {
                if !matches!(self.aa_effect, Some(ActiveAaEffect::Fxaa(_))) {
                    self.aa_effect = FxaaEffect::new(Arc::clone(device))
                        .ok()
                        .map(|f| ActiveAaEffect::Fxaa(Box::new(f)));
                }
            }
            AntiAliasing::SmaaLow
            | AntiAliasing::SmaaMedium
            | AntiAliasing::SmaaHigh
            | AntiAliasing::SmaaUltra => {
                let quality = match self.anti_aliasing {
                    AntiAliasing::SmaaLow => SmaaQuality::Low,
                    AntiAliasing::SmaaMedium => SmaaQuality::Medium,
                    AntiAliasing::SmaaHigh => SmaaQuality::High,
                    _ => SmaaQuality::Ultra,
                };
                if let Some(ActiveAaEffect::Smaa(ref mut smaa)) = self.aa_effect {
                    smaa.set_quality(quality);
                } else {
                    self.aa_effect = SmaaEffect::new(Arc::clone(device), quality)
                        .ok()
                        .map(|s| ActiveAaEffect::Smaa(Box::new(s)));
                }
            }
        }
    }

    fn ensure_scaling_effect(&mut self, device: &Arc<VulkanDevice>) {
        match self.scaling_filter {
            ScalingFilter::Bilinear | ScalingFilter::Nearest => {
                self.scaling_effect = None;
            }
            ScalingFilter::Area => {
                if !matches!(self.scaling_effect, Some(ActiveScalingEffect::Area(_))) {
                    self.scaling_effect = AreaScalingEffect::new(Arc::clone(device))
                        .ok()
                        .map(|a| ActiveScalingEffect::Area(Box::new(a)));
                }
            }
            ScalingFilter::Fsr => {
                if let Some(ActiveScalingEffect::Fsr(ref mut fsr)) = self.scaling_effect {
                    fsr.set_level(self.scaling_filter_level);
                } else {
                    self.scaling_effect =
                        FsrScalingEffect::new(Arc::clone(device), self.scaling_filter_level)
                            .ok()
                            .map(|f| ActiveScalingEffect::Fsr(Box::new(f)));
                }
            }
        }
    }
}

/// The presentation surface driving a live Vulkan swapchain.
///
/// Supports attached native window surfaces or a headless fallback, with
/// post-processing AA (FXAA/SMAA), compute/hardware scaling (Area/FSR/Bilinear/
/// Nearest), crop/flip/letterboxing, and screenshot capture.
pub struct VulkanWindow {
    device: Arc<VulkanDevice>,
    state: Mutex<WindowState>,
    /// In-window performance HUD overlay state (`F3` toggle).
    hud: parking_lot::Mutex<HudOverlay>,
    /// Fast lock-free flag indicating whether the boot loading splash is active.
    /// Latches to `false` forever after the first non-blank game frame (~0.3 ns check).
    loading_active: AtomicBool,
    /// Boot loading splash overlay state (windowed mode only).
    loading_splash: parking_lot::Mutex<Option<LoadingSplashOverlay>>,
    /// Count of frames actually presented through the swapchain (diagnostics +
    /// test observability).
    presented_frames: AtomicU64,
    /// Sliding 3-frame window of headless submission IDs to cap GPU queue depth
    /// cleanly (matching triple-buffered swapchain pacing without 16-frame lag).
    headless_inflight: parking_lot::Mutex<std::collections::VecDeque<u64>>,
}

impl Drop for VulkanWindow {
    fn drop(&mut self) {
        self.state
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .drop_swapchain(&self.device);
    }
}

impl VulkanWindow {
    /// Create a window bound to `device`.
    #[must_use]
    pub fn new(device: Arc<VulkanDevice>) -> Self {
        Self {
            device,
            state: Mutex::new(WindowState::new()),
            hud: parking_lot::Mutex::new(HudOverlay::new()),
            loading_active: AtomicBool::new(false),
            loading_splash: parking_lot::Mutex::new(None),
            presented_frames: AtomicU64::new(0),
            headless_inflight: parking_lot::Mutex::new(std::collections::VecDeque::with_capacity(
                4,
            )),
        }
    }

    /// Shows or hides the in-window Vulkan performance HUD overlay.
    pub fn set_hud_enabled(&self, enabled: bool) {
        self.hud.lock().enabled = enabled;
    }

    /// Returns whether the in-window performance HUD overlay is currently visible.
    #[must_use]
    pub fn hud_enabled(&self) -> bool {
        self.hud.lock().enabled
    }

    /// Toggles the in-window performance HUD overlay (`F3`) and returns the new visibility.
    pub fn toggle_hud(&self) -> bool {
        let mut hud = self.hud.lock();
        hud.enabled = !hud.enabled;
        hud.enabled
    }

    /// Updates live runtime metadata displayed on the performance HUD overlay.
    pub fn update_hud_metadata(&self, f: impl FnOnce(&mut HudMetadata)) {
        f(&mut self.hud.lock().meta);
    }

    /// Returns `(compiled_pipelines, compiling_pipelines, gpl_fast_links)` from
    /// the underlying Vulkan device (used by the in-window performance HUD).
    #[must_use]
    pub fn pipeline_stats(&self) -> (u64, u64, u64) {
        self.device.pipeline_stats()
    }

    /// Enables the in-window boot loading splash screen with game artwork and
    /// title metadata (windowed mode only; never called in headless runs).
    pub fn configure_loading_splash(&self, config: LoadingSplashConfig) {
        *self.loading_splash.lock() = Some(LoadingSplashOverlay::new(config));
        self.loading_active.store(true, Ordering::Release);
    }

    /// Returns whether the boot loading splash screen is still active.
    #[must_use]
    pub fn loading_splash_active(&self) -> bool {
        self.loading_active.load(Ordering::Acquire)
    }

    /// Dismisses the boot loading splash screen and releases its temporary GPU
    /// resources.
    pub fn dismiss_loading_splash(&self) {
        if !self.loading_active.swap(false, Ordering::AcqRel) {
            return;
        }
        *self.loading_splash.lock() = None;
        if let Ok(mut st) = self.state.lock() {
            if let Some(ref mut sc) = st.swapchain {
                sc.release_splash_resources();
            }
        }
    }

    /// Renders and presents one animated frame of the boot loading splash if
    /// active and due (~30 Hz). Non-blocking on the window state lock so the OS
    /// UI event loop never stalls while the GPU thread presents.
    pub fn present_loading_splash_if_active(&self) -> bool {
        if !self.loading_active.load(Ordering::Acquire) {
            return false;
        }
        let rgba = {
            let mut guard = self.loading_splash.lock();
            let Some(ref mut splash) = *guard else {
                self.loading_active.store(false, Ordering::Release);
                return false;
            };
            if !splash.should_present_now() {
                return false;
            }
            let (compiled, compiling, gpl_links) = self.device.pipeline_stats();
            let presented = self.presented_frames.load(Ordering::Relaxed);
            let ram_mib = ryujinx_common::system_interop::process_resident_memory_mib();
            let (vram_used, vram_budget) = self.device.vram_usage_mib();
            let bytes = splash
                .render_rgba(
                    compiled,
                    compiling,
                    gpl_links,
                    presented,
                    ram_mib,
                    vram_used,
                    vram_budget,
                )
                .to_vec();
            splash.note_splash_presented();
            drop(guard);
            bytes
        };

        let Ok(mut st) = self.state.try_lock() else {
            return false;
        };
        if st.swapchain.is_none() {
            return false;
        }
        let (target_w, target_h) = st.requested_size.unwrap_or((1280, 720));
        if st
            .ensure_swapchain(&self.device, target_w, target_h)
            .is_err()
        {
            return false;
        }
        let vsync_mode = st.vsync_mode;
        let color_space_passthrough = st.color_space_passthrough;
        let Some(ref mut sc) = st.swapchain else {
            return false;
        };
        let res = sc.present_rgba_splash(&rgba);
        if let Err(VulkanError::Vk(
            vk::Result::ERROR_OUT_OF_DATE_KHR | vk::Result::SUBOPTIMAL_KHR,
        )) = res
        {
            if sc
                .recreate(target_w, target_h, vsync_mode, color_space_passthrough)
                .is_ok()
            {
                let _ = sc.present_rgba_splash(&rgba);
            }
        }
        true
    }

    /// Attach a native OS window surface (from `winit` / `raw-window-handle`)
    /// so subsequent [`present`](Window::present) calls render directly onto
    /// the host window.
    ///
    /// # Safety
    ///
    /// `display_handle` and `window_handle` must refer to a valid native window
    /// that outlives this [`VulkanWindow`] (or until [`detach_surface`](Self::detach_surface)).
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if surface or swapchain creation fails.
    ///
    /// # Panics
    ///
    /// Panics if the internal state mutex is poisoned.
    pub unsafe fn attach_surface(
        &self,
        display_handle: raw_window_handle::RawDisplayHandle,
        window_handle: raw_window_handle::RawWindowHandle,
        width: u32,
        height: u32,
    ) -> Result<(), VulkanError> {
        // SAFETY: caller guarantees handles remain valid for surface lifetime.
        let surface = unsafe {
            self.device
                .create_surface_from_raw_handles(display_handle, window_handle)
        }?;
        let mut st = self.state.lock().expect("window state lock");
        st.drop_swapchain(&self.device);
        let sc = VulkanSwapchain::from_owned_surface(
            Arc::clone(&self.device),
            surface,
            width.max(1),
            height.max(1),
            st.vsync_mode,
            st.color_space_passthrough,
        )?;
        st.requested_size = Some((width.max(1), height.max(1)));
        st.swapchain = Some(sc);
        st.swapchain_dirty = false;
        drop(st);
        Ok(())
    }

    /// Detach any attached native window surface and destroy its swapchain
    /// (must be called before destroying the underlying OS window).
    ///
    /// # Panics
    ///
    /// Panics if the internal state mutex is poisoned.
    pub fn detach_surface(&self) {
        let mut st = self.state.lock().expect("window state lock");
        st.drop_swapchain(&self.device);
        drop(st);
    }

    /// Number of frames presented through the swapchain so far.
    #[must_use]
    pub fn presented_frames(&self) -> u64 {
        self.presented_frames.load(Ordering::Acquire)
    }

    /// Request that the next presented frame be captured to host memory.
    ///
    /// # Panics
    ///
    /// Panics if the internal state mutex is poisoned.
    pub fn request_screenshot(&self) {
        self.state
            .lock()
            .expect("window state lock")
            .screenshot_requested = true;
    }

    /// Take the most recently captured screenshot, if any.
    ///
    /// # Panics
    ///
    /// Panics if the internal state mutex is poisoned.
    #[must_use]
    pub fn take_screenshot(&self) -> Option<ScreenCaptureImageInfo> {
        self.state
            .lock()
            .expect("window state lock")
            .last_screenshot
            .take()
    }

    /// Present `texture` through the swapchain with default full-frame crop,
    /// creating/resizing a headless swapchain as needed. Returns `Ok(true)` if
    /// the frame was presented, `Ok(false)` if the device cannot present.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if swapchain creation or present fails.
    pub fn present_texture(&self, texture: &VulkanTexture) -> Result<bool, VulkanError> {
        let crop = ImageCrop {
            left: 0,
            right: texture.width().try_into().unwrap_or(i32::MAX),
            top: 0,
            bottom: texture.height().try_into().unwrap_or(i32::MAX),
            flip_x: false,
            flip_y: false,
            is_stretched: true,
            aspect_ratio_x: 0.0,
            aspect_ratio_y: 0.0,
        };
        self.present_texture_cropped(texture, crop)
    }

    /// Present `texture` through the swapchain applying configured AA, scaling
    /// filter, crop, flip, aspect-ratio letterboxing, and optional screenshot
    /// readback.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if swapchain creation or present fails.
    ///
    /// # Panics
    ///
    /// Panics if the internal state mutex is poisoned.
    #[allow(clippy::too_many_lines)]
    pub fn present_texture_cropped(
        &self,
        texture: &VulkanTexture,
        crop: ImageCrop,
    ) -> Result<bool, VulkanError> {
        if !self.device.swapchain_supported() {
            return Ok(false);
        }

        // Update rolling frametime stats and optionally rasterize the HUD overlay.
        let hud_rgba: Option<Vec<u8>> = {
            let mut hud = self.hud.lock();
            hud.record_frame();
            if hud.enabled {
                let (compiled, compiling, gpl_links) = self.device.pipeline_stats();
                let ram_mib = ryujinx_common::system_interop::process_resident_memory_mib();
                let (vram_used, vram_budget) = self.device.vram_usage_mib();
                Some(
                    hud.render_rgba(
                        compiled,
                        compiling,
                        gpl_links,
                        ram_mib,
                        vram_used,
                        vram_budget,
                    )
                    .to_vec(),
                )
            } else {
                None
            }
        };

        let mut st = self.state.lock().expect("window state lock");
        if st.swapchain.is_none() && !self.device.headless_surface_supported() {
            // Even when the host Vulkan driver does not expose
            // `VK_EXT_headless_surface`, still satisfy headless screenshot
            // requests by reading back the presented texture directly and
            // applying `ImageCrop` (matching `Window.cs:366-405`).
            if st.screenshot_requested {
                match texture.download() {
                    Ok(pixels) => {
                        let is_bgra = matches!(
                            texture.vk_format(),
                            vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB
                        );
                        let (cap_w, cap_h, cropped) =
                            crop_rgba_pixels(pixels, texture.width(), texture.height(), crop);
                        let mut cropped = apply_aspect_ratio_letterbox(cropped, cap_w, cap_h, crop);
                        if let Some(ref hud_bytes) = hud_rgba {
                            composite_hud_onto_frame(
                                &mut cropped,
                                cap_w,
                                cap_h,
                                is_bgra,
                                crop.flip_x,
                                crop.flip_y,
                                hud_bytes,
                            );
                        }
                        st.last_screenshot = Some(ScreenCaptureImageInfo {
                            width: cap_w.try_into().unwrap_or(0),
                            height: cap_h.try_into().unwrap_or(0),
                            is_bgra,
                            data: cropped,
                            flip_x: crop.flip_x,
                            flip_y: crop.flip_y,
                        });
                        st.screenshot_requested = false;
                    }
                    Err(err) => {
                        static DL_LOG_COUNT: std::sync::atomic::AtomicU32 =
                            std::sync::atomic::AtomicU32::new(0);
                        if DL_LOG_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 5 {
                            tracing::warn!(?err, "headless screenshot download failed");
                        }
                    }
                }
            }
            drop(st);
            // Flush the active frame's command buffer asynchronously on every
            // headless present (matching windowed swapchain submission) and cap
            // in-flight queue depth to 3 frames so CPU/GPU stay 100% pipelined
            // without snowballing a 16-frame (1s+) backlog or staging-ring stalls.
            // If a prior strict sync point already flushed this frame, still
            // track the latest submitted CB id so pacing never lapses.
            let sub_id = match self.device.flush() {
                Ok(Some(id)) => id,
                _ => self.device.current_submission_id_fast().saturating_sub(1),
            };
            if sub_id > 0 {
                let wait_sub = {
                    let mut q = self.headless_inflight.lock();
                    if q.back().copied() != Some(sub_id) {
                        q.push_back(sub_id);
                    }
                    if q.len() > 3 { q.pop_front() } else { None }
                };
                if let Some(old_sub) = wait_sub {
                    let _ = self.device.wait_submission(old_sub);
                }
            }
            return Ok(false);
        }

        let (target_w, target_h) = st
            .requested_size
            .unwrap_or_else(|| (texture.width().max(1), texture.height().max(1)));
        st.ensure_swapchain(&self.device, target_w, target_h)?;
        st.ensure_aa_effect(&self.device);
        st.ensure_scaling_effect(&self.device);

        // Run optional AA pass (FXAA or SMAA).
        let aa_ran = match st.aa_effect {
            Some(ActiveAaEffect::Fxaa(ref mut fxaa)) => fxaa.run(texture).is_ok(),
            Some(ActiveAaEffect::Smaa(ref mut smaa)) => smaa.run(texture).is_ok(),
            None => false,
        };

        let WindowState {
            ref mut swapchain,
            ref aa_effect,
            ref mut scaling_effect,
            scaling_filter,
            ref mut screenshot_requested,
            ref mut last_screenshot,
            vsync_mode,
            color_space_passthrough,
            ..
        } = *st;

        let post_aa: &VulkanTexture = if aa_ran {
            match aa_effect {
                Some(ActiveAaEffect::Fxaa(fxaa)) => fxaa.output_texture().unwrap_or(texture),
                Some(ActiveAaEffect::Smaa(smaa)) => smaa.output_texture().unwrap_or(texture),
                None => texture,
            }
        } else {
            texture
        };

        let sc = swapchain.as_mut().expect("swapchain initialized above");
        let dst_extent = sc.extent();
        let src_extent = vk::Extent2D {
            width: post_aa.width().max(1),
            height: post_aa.height().max(1),
        };

        // While the windowed boot loading splash is active, probe the guest's
        // presented texture at ~5 Hz and keep showing the animated splash until
        // real non-blank visuals (logo, UI, or 3D scene) replace the initial
        // solid-white / solid-black boot frames. Zero cost once dismissed!
        if self.loading_active.load(Ordering::Acquire) {
            let presented_so_far = self.presented_frames.load(Ordering::Relaxed);
            let (should_probe, force_dismiss) = {
                let guard = self.loading_splash.lock();
                guard.as_ref().map_or((false, true), |s| {
                    (
                        s.should_probe_guest_frame(),
                        s.should_force_dismiss(presented_so_far),
                    )
                })
            };
            let mut dismiss = force_dismiss;
            if !dismiss && should_probe {
                match sc.probe_texture_is_non_blank(
                    post_aa.image(),
                    post_aa.layout_cell(),
                    post_aa.upload_target_layout(),
                    src_extent,
                    post_aa.base_level(),
                    post_aa.base_layer(),
                    post_aa.is_3d_image(),
                ) {
                    Ok(true) => {
                        dismiss = true;
                    }
                    Ok(false) => {
                        if let Some(ref mut s) = *self.loading_splash.lock() {
                            s.note_probe_attempt(false);
                        }
                    }
                    Err(err) => {
                        tracing::debug!(?err, "loading splash blank-frame probe failed");
                        if let Some(ref mut s) = *self.loading_splash.lock() {
                            s.note_probe_attempt(true);
                            if s.should_force_dismiss(presented_so_far) {
                                dismiss = true;
                            }
                        }
                    }
                }
            }

            if dismiss {
                self.loading_active.store(false, Ordering::Release);
                *self.loading_splash.lock() = None;
                sc.release_splash_resources();
            } else {
                let splash_rgba = {
                    let mut guard = self.loading_splash.lock();
                    guard.as_mut().and_then(|splash| {
                        splash.note_blank_guest_frame();
                        if !splash.should_present_now() {
                            return None;
                        }
                        let (compiled, compiling, gpl_links) = self.device.pipeline_stats();
                        let ram_mib = ryujinx_common::system_interop::process_resident_memory_mib();
                        let (vram_used, vram_budget) = self.device.vram_usage_mib();
                        let bytes = splash
                            .render_rgba(
                                compiled,
                                compiling,
                                gpl_links,
                                presented_so_far.saturating_add(1),
                                ram_mib,
                                vram_used,
                                vram_budget,
                            )
                            .to_vec();
                        splash.note_splash_presented();
                        Some(bytes)
                    })
                };
                if let Some(ref bytes) = splash_rgba {
                    let res = sc.present_rgba_splash(bytes);
                    if let Err(VulkanError::Vk(
                        vk::Result::ERROR_OUT_OF_DATE_KHR | vk::Result::SUBOPTIMAL_KHR,
                    )) = res
                    {
                        if sc
                            .recreate(target_w, target_h, vsync_mode, color_space_passthrough)
                            .is_ok()
                        {
                            let _ = sc.present_rgba_splash(bytes);
                        }
                    }
                }
                drop(st);
                self.presented_frames.fetch_add(1, Ordering::AcqRel);
                return Ok(true);
            }
        }

        // Run optional compute scaling filter (Area or FSR 1.0) into a swapchain-sized texture.
        let regions = compute_present_regions(src_extent, dst_extent, crop);
        let scaled_ran = match scaling_effect {
            Some(ActiveScalingEffect::Area(area)) => area
                .run(post_aa, dst_extent.width, dst_extent.height, regions)
                .is_ok(),
            Some(ActiveScalingEffect::Fsr(fsr)) => fsr
                .run(post_aa, dst_extent.width, dst_extent.height, regions)
                .is_ok(),
            None => false,
        };

        let (present_tex, present_crop, linear_filter) = if scaled_ran {
            let out_tex = match scaling_effect {
                Some(ActiveScalingEffect::Area(area)) => area.output_texture().unwrap_or(post_aa),
                Some(ActiveScalingEffect::Fsr(fsr)) => fsr.output_texture().unwrap_or(post_aa),
                None => post_aa,
            };
            let full_crop = ImageCrop {
                left: 0,
                right: dst_extent.width.try_into().unwrap_or(i32::MAX),
                top: 0,
                bottom: dst_extent.height.try_into().unwrap_or(i32::MAX),
                flip_x: false,
                flip_y: false,
                is_stretched: true,
                aspect_ratio_x: 0.0,
                aspect_ratio_y: 0.0,
            };
            (out_tex, full_crop, false)
        } else {
            (post_aa, crop, scaling_filter != ScalingFilter::Nearest)
        };

        let present_extent = vk::Extent2D {
            width: present_tex.width().max(1),
            height: present_tex.height().max(1),
        };
        submit_or_recreate(
            &self.device,
            sc,
            present_tex,
            present_extent,
            present_crop,
            linear_filter,
            hud_rgba.as_deref(),
            screenshot_requested,
            last_screenshot,
            target_w,
            target_h,
            vsync_mode,
            color_space_passthrough,
        )?;

        drop(st);
        self.presented_frames.fetch_add(1, Ordering::AcqRel);
        Ok(true)
    }
}

/// Extracts the cropped sub-rectangle described by `crop` from a tightly packed
/// 4-bpp (`RGBA8`/`BGRA8`) texture download of `tex_width` x `tex_height`.
///
/// Mirrors C# `Ryujinx.Graphics.Vulkan.Window.Present` (`Window.cs:366-405`)
/// for headless capture when `VK_EXT_headless_surface` is unavailable.
fn crop_rgba_pixels(
    pixels: Vec<u8>,
    tex_width: u32,
    tex_height: u32,
    crop: ImageCrop,
) -> (u32, u32, Vec<u8>) {
    let sw = i32::try_from(tex_width).unwrap_or(i32::MAX).max(1);
    let sh = i32::try_from(tex_height).unwrap_or(i32::MAX).max(1);
    let (x0, x1) = if crop.left == 0 && crop.right == 0 {
        (0, sw)
    } else {
        let l = crop.left.clamp(0, sw);
        let r = crop.right.clamp(0, sw);
        if l == r {
            (0, sw)
        } else {
            (l.min(r), l.max(r))
        }
    };
    let (y0, y1) = if crop.top == 0 && crop.bottom == 0 {
        (0, sh)
    } else {
        let t = crop.top.clamp(0, sh);
        let b = crop.bottom.clamp(0, sh);
        if t == b {
            (0, sh)
        } else {
            (t.min(b), t.max(b))
        }
    };
    let out_w = u32::try_from(x1 - x0).unwrap_or(tex_width);
    let out_h = u32::try_from(y1 - y0).unwrap_or(tex_height);
    if x0 == 0 && y0 == 0 && out_w == tex_width && out_h == tex_height {
        return (tex_width, tex_height, pixels);
    }
    let Some(full_bytes) = (tex_width as usize)
        .checked_mul(tex_height as usize)
        .and_then(|px| px.checked_mul(4))
    else {
        return (tex_width, tex_height, pixels);
    };
    if pixels.len() < full_bytes {
        return (tex_width, tex_height, pixels);
    }
    let src_stride = (tex_width as usize) * 4;
    let dst_stride = (out_w as usize) * 4;
    let x_byte_off = usize::try_from(x0).unwrap_or(0) * 4;
    let y_start = usize::try_from(y0).unwrap_or(0);
    let mut cropped = Vec::with_capacity(dst_stride * (out_h as usize));
    for row in 0..(out_h as usize) {
        let row_off = (y_start + row) * src_stride + x_byte_off;
        cropped.extend_from_slice(&pixels[row_off..row_off + dst_stride]);
    }
    (out_w, out_h, cropped)
}

/// Applies `crop.aspect_ratio_x / crop.aspect_ratio_y` letterboxing or
/// pillarboxing on headless CPU readback frames so `--aspect-ratio 21:9` /
/// `4:3` / `32:9` screenshots match live swapchain presentation.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn apply_aspect_ratio_letterbox(pixels: Vec<u8>, w: u32, h: u32, crop: ImageCrop) -> Vec<u8> {
    if crop.is_stretched
        || crop.aspect_ratio_x <= 0.0
        || crop.aspect_ratio_y <= 0.0
        || w == 0
        || h == 0
    {
        return pixels;
    }
    let src_ratio = w as f32 / h as f32;
    let target_ratio = crop.aspect_ratio_x / crop.aspect_ratio_y;
    if (src_ratio - target_ratio).abs() < 0.02 {
        return pixels;
    }
    let ratio_x = (h as f32 * crop.aspect_ratio_x / (w as f32 * crop.aspect_ratio_y)).min(1.0);
    let ratio_y = (w as f32 * crop.aspect_ratio_y / (h as f32 * crop.aspect_ratio_x)).min(1.0);
    let out_w = ((w as f32 * ratio_x).round() as u32).clamp(1, w);
    let out_h = ((h as f32 * ratio_y).round() as u32).clamp(1, h);
    let pad_x = (w - out_w) / 2;
    let pad_y = (h - out_h) / 2;
    let expected = (w as usize) * (h as usize) * 4;
    if pixels.len() < expected {
        return pixels;
    }
    let mut canvas = vec![0u8; expected];
    // Opaque black letterbox bars (alpha = 255).
    for px in canvas.chunks_exact_mut(4) {
        px[3] = 255;
    }
    for dy in 0..out_h {
        let sy = ((dy as f32 + 0.5) * (h as f32) / (out_h as f32)) as u32;
        let sy = sy.min(h - 1);
        for dx in 0..out_w {
            let sx = ((dx as f32 + 0.5) * (w as f32) / (out_w as f32)) as u32;
            let sx = sx.min(w - 1);
            let src_i = ((sy * w + sx) as usize) * 4;
            let dst_i = (((pad_y + dy) * w + (pad_x + dx)) as usize) * 4;
            canvas[dst_i..dst_i + 4].copy_from_slice(&pixels[src_i..src_i + 4]);
        }
    }
    canvas
}

/// Alpha-blends the `HUD_WIDTH x HUD_HEIGHT` RGBA8 overlay onto a headless
/// CPU screenshot buffer so `--headless --show-hud` matches live GPU presents.
fn composite_hud_onto_frame(
    frame: &mut [u8],
    frame_w: u32,
    frame_h: u32,
    is_bgra: bool,
    flip_x: bool,
    flip_y: bool,
    hud_rgba: &[u8],
) {
    if frame_w < 32 || frame_h < 32 || hud_rgba.len() < (HUD_WIDTH * HUD_HEIGHT * 4) as usize {
        return;
    }
    let margin = 12u32;
    let draw_w = HUD_WIDTH.min(frame_w.saturating_sub(margin));
    let draw_h = HUD_HEIGHT.min(frame_h.saturating_sub(margin));
    for hy in 0..draw_h {
        let dst_y = if flip_y {
            frame_h.saturating_sub(1 + margin + hy)
        } else {
            margin + hy
        };
        for hx in 0..draw_w {
            let dst_x = if flip_x {
                frame_w.saturating_sub(1 + margin + hx)
            } else {
                margin + hx
            };
            let src_idx = ((hy * HUD_WIDTH + hx) * 4) as usize;
            let dst_idx = ((dst_y * frame_w + dst_x) * 4) as usize;
            if dst_idx + 4 > frame.len() {
                continue;
            }
            let sr = u16::from(hud_rgba[src_idx]);
            let sg = u16::from(hud_rgba[src_idx + 1]);
            let sb = u16::from(hud_rgba[src_idx + 2]);
            let sa = u16::from(hud_rgba[src_idx + 3]);
            if sa == 0 {
                continue;
            }
            let inv = 255 - sa;
            let (dr, dg, db) = if is_bgra {
                (
                    u16::from(frame[dst_idx + 2]),
                    u16::from(frame[dst_idx + 1]),
                    u16::from(frame[dst_idx]),
                )
            } else {
                (
                    u16::from(frame[dst_idx]),
                    u16::from(frame[dst_idx + 1]),
                    u16::from(frame[dst_idx + 2]),
                )
            };
            #[allow(clippy::cast_possible_truncation)]
            let out_r = ((sr * sa + dr * inv) / 255) as u8;
            #[allow(clippy::cast_possible_truncation)]
            let out_g = ((sg * sa + dg * inv) / 255) as u8;
            #[allow(clippy::cast_possible_truncation)]
            let out_b = ((sb * sa + db * inv) / 255) as u8;
            if is_bgra {
                frame[dst_idx] = out_b;
                frame[dst_idx + 1] = out_g;
                frame[dst_idx + 2] = out_r;
            } else {
                frame[dst_idx] = out_r;
                frame[dst_idx + 1] = out_g;
                frame[dst_idx + 2] = out_b;
            }
            frame[dst_idx + 3] = 255;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn submit_or_recreate(
    device: &VulkanDevice,
    sc: &mut VulkanSwapchain,
    present_tex: &VulkanTexture,
    present_extent: vk::Extent2D,
    present_crop: ImageCrop,
    linear_filter: bool,
    hud_rgba: Option<&[u8]>,
    screenshot_requested: &mut bool,
    last_screenshot: &mut Option<ScreenCaptureImageInfo>,
    target_w: u32,
    target_h: u32,
    vsync_mode: VSyncMode,
    color_space_passthrough: bool,
) -> Result<(), VulkanError> {
    let dst_extent = sc.extent();
    let is_bgra = matches!(
        sc.format(),
        vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB
    );
    let present_view = present_tex.present_view()?;
    let post_layout = present_tex.upload_target_layout();
    let present_result = if *screenshot_requested {
        sc.present_view_cropped_and_read_back_with_hud_and_layout(
            present_tex.image(),
            present_view,
            present_tex.layout_cell(),
            post_layout,
            present_extent,
            present_crop,
            linear_filter,
            hud_rgba,
        )
        .map(|(_, pixels)| {
            *last_screenshot = Some(ScreenCaptureImageInfo {
                width: dst_extent.width.try_into().unwrap_or(0),
                height: dst_extent.height.try_into().unwrap_or(0),
                is_bgra,
                data: pixels,
                flip_x: false,
                flip_y: false,
            });
            *screenshot_requested = false;
        })
    } else {
        sc.present_view_cropped_with_hud_and_layout(
            present_tex.image(),
            present_view,
            present_tex.layout_cell(),
            post_layout,
            present_extent,
            present_crop,
            linear_filter,
            hud_rgba,
        )
        .map(|_| ())
    };
    present_tex.note_used(device.current_submission_id_fast());

    if let Err(VulkanError::Vk(vk::Result::ERROR_OUT_OF_DATE_KHR | vk::Result::SUBOPTIMAL_KHR)) =
        present_result
    {
        {
            let _transfer_queue = device.lock_transfer_queue();
            sc.recreate(target_w, target_h, vsync_mode, color_space_passthrough)?;
        }
        let retried = sc.present_view_cropped_with_hud_and_layout(
            present_tex.image(),
            present_view,
            present_tex.layout_cell(),
            post_layout,
            present_extent,
            present_crop,
            linear_filter,
            hud_rgba,
        );
        present_tex.note_used(device.current_submission_id_fast());
        retried.map(|_| ())
    } else {
        present_result
    }
}

impl Window for VulkanWindow {
    type Texture = VulkanTexture;

    fn present(
        &self,
        texture: &Self::Texture,
        crop: ImageCrop,
        swap_buffers: Box<dyn FnOnce() + Send>,
    ) {
        // Best-effort present (a failure must not break the frame loop); always
        // honor the buffer-swap callback contract afterwards.
        if let Err(err) = self.present_texture_cropped(texture, crop) {
            static PRESENT_LOG_COUNT: std::sync::atomic::AtomicU32 =
                std::sync::atomic::AtomicU32::new(0);
            if PRESENT_LOG_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 5 {
                tracing::warn!(?err, "VulkanWindow::present failed");
            }
        }
        swap_buffers();
    }

    fn set_size(&self, width: i32, height: i32) {
        if let (Ok(w), Ok(h)) = (u32::try_from(width), u32::try_from(height)) {
            if w > 0 && h > 0 {
                let mut st = self.state.lock().expect("window state lock");
                let new_size = (w, h);
                if st.requested_size != Some(new_size) {
                    st.requested_size = Some(new_size);
                    st.swapchain_dirty = true;
                }
            }
        }
    }

    fn change_vsync_mode(&self, mode: VSyncMode) {
        let mut st = self.state.lock().expect("window state lock");
        if st.vsync_mode != mode {
            st.vsync_mode = mode;
            st.swapchain_dirty = true;
        }
    }

    fn set_anti_aliasing(&self, anti_aliasing: AntiAliasing) {
        self.state.lock().expect("window state lock").anti_aliasing = anti_aliasing;
    }

    fn set_scaling_filter(&self, filter_type: ScalingFilter) {
        self.state.lock().expect("window state lock").scaling_filter = filter_type;
    }

    fn set_scaling_filter_level(&self, level: f32) {
        self.state
            .lock()
            .expect("window state lock")
            .scaling_filter_level = level;
    }

    fn set_color_space_passthrough(&self, enabled: bool) {
        let mut st = self.state.lock().expect("window state lock");
        if st.color_space_passthrough != enabled {
            st.color_space_passthrough = enabled;
            st.swapchain_dirty = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ArrayFingerprint, CHANGE_LOG_CAPACITY, PIN_CHANGE_LOG_CAPACITY, PinChangeLog,
        SlotChangeLog, TextureArraySlot, VulkanCounterEvent, VulkanImageArray, VulkanTextureArray,
        VulkanWindow, general_pin_generation, pin_changed_slots_since,
    };
    use crate::device::VulkanDevice;
    use crate::{VulkanSampler, VulkanTexture};
    use ash::vk::{self, Handle as _};
    use ryujinx_graphics_gal::{
        AntiAliasing, CounterEvent, ImageArray, ImageCrop, MagFilter, MinFilter, SamplerCreateInfo,
        ScalingFilter, TextureArray, VSyncMode, Window,
    };
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    #[test]
    fn counter_event_tracks_invalid_flag() {
        let counter = VulkanCounterEvent::default();
        assert!(!counter.invalid());
        counter.set_invalid(true);
        assert!(counter.invalid());
        assert!(!counter.reserve_for_host_access());
        // A default event carries no result; one built from a report does.
        assert_eq!(counter.poll_result(), None);
    }

    #[test]
    fn counter_event_carries_its_reported_result() {
        let counter = VulkanCounterEvent::from_async(
            crate::queries::AsyncCounterSpan::resolved_immediate(42),
        );
        assert!(counter.reserve_for_host_access());
        assert_eq!(
            counter.poll_result(),
            Some(42),
            "poll_result returns the reported value"
        );
        counter.flush();
        assert_eq!(counter.poll_result(), Some(42));

        let unproduced = VulkanCounterEvent::default();
        assert!(!unproduced.reserve_for_host_access());
        assert_eq!(unproduced.poll_result(), None);
    }

    #[test]
    fn image_and_texture_arrays_store_live_handles() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let tex = VulkanTexture::new(Arc::clone(&device), 16, 16).expect("texture");
        let sampler = VulkanSampler::new(
            Arc::clone(&device),
            &SamplerCreateInfo::create(MinFilter::Linear, MagFilter::Linear),
        )
        .expect("sampler");

        let img_arr = VulkanImageArray::new(4, false);
        img_arr.set_images(1, &[&tex]);
        let img_snap = img_arr.snapshot();
        assert_eq!(img_snap.len(), 4);
        assert_eq!(img_snap[1].image_view, tex.sampled_view());

        let tex_arr = VulkanTextureArray::new(4, false);
        tex_arr.set_textures(2, &[&tex]);
        tex_arr.set_samplers(2, &[&sampler]);
        let tex_snap = tex_arr.snapshot();
        assert_eq!(tex_snap.len(), 4);
        assert_eq!(tex_snap[2].image_view, tex.sampled_view());
        assert_eq!(tex_snap[2].sampler, sampler.handle());

        // Large bindless pools (e.g. 524,288 entries) remain sparse in `snapshot_arc_with_images`.
        let big = VulkanTextureArray::new(524_288, false);
        assert_eq!(big.len(), 524_288);
        big.set_textures(500_000, &[&tex]);
        let (lo1, hi1, _, sparse, live_imgs) = big.snapshot_arc_with_images();
        assert_eq!(sparse.len(), 1);
        assert_eq!(
            sparse.get(500_000).expect("slot 500_000").image_view,
            tex.sampled_view()
        );
        assert_eq!(live_imgs.get(tex.image()), Some(1));

        // Re-binding identical handles must be a no-op so descriptor set caches stay hot.
        big.set_textures(500_000, &[&tex]);
        let (lo2, hi2, _, _, _) = big.snapshot_arc_with_images();
        assert_eq!(
            (lo1, hi1),
            (lo2, hi2),
            "identical set_textures must not change the fingerprint"
        );

        // Returning to earlier contents must restore the earlier fingerprint, and
        // another array with equal contents must share it.
        let other = VulkanTexture::new(Arc::clone(&device), 16, 16).expect("other texture");
        big.set_textures(500_000, &[&other]);
        let (lo3, hi3, _, _, _) = big.snapshot_arc_with_images();
        assert_ne!((lo1, hi1), (lo3, hi3));
        big.set_textures(500_000, &[&tex]);
        let twin = VulkanTextureArray::new(524_288, false);
        twin.set_textures(500_000, &[&tex]);
        for arr in [&big, &twin] {
            let (lo, hi, _, _, _) = arr.snapshot_arc_with_images();
            assert_eq!((lo1, hi1), (lo, hi));
        }
    }

    #[test]
    fn array_fingerprint_depends_on_slot_index_and_word_position() {
        let of = |entries: &[(usize, [u64; 5])]| {
            let mut fp = ArrayFingerprint::default();
            for &(idx, words) in entries {
                fp.toggle(idx, words);
            }
            fp
        };
        let (a, b) = ([1, 2, 0, 0, 3], [4, 5, 0, 0, 6]);
        assert!(of(&[(0, a), (1, b)]) == of(&[(1, b), (0, a)]));
        assert!(of(&[(0, a), (1, b)]) != of(&[(0, b), (1, a)]));
        assert!(of(&[(0, a)]) != of(&[(0, [2, 1, 0, 0, 3])]));
        assert!(of(&[(0, a), (0, a)]) == ArrayFingerprint::default());
    }

    #[test]
    fn change_log_names_only_slots_changed_since_a_version() {
        let mut log = SlotChangeLog::default();
        assert_eq!(log.changed_slots_since(0), Some(Vec::new()));
        for idx in [7, 3, 7, 40] {
            log.record(idx);
        }
        assert_eq!(log.mutation_seq, 4);
        assert_eq!(log.changed_slots_since(0), Some(vec![3, 7, 40]));
        assert_eq!(log.changed_slots_since(2), Some(vec![7, 40]));
        assert_eq!(log.changed_slots_since(3), Some(vec![40]));
        assert_eq!(log.changed_slots_since(4), Some(Vec::new()));
        // A descriptor set newer than the snapshot being bound needs nothing.
        assert_eq!(log.changed_slots_since(9), Some(Vec::new()));
    }

    #[test]
    fn change_log_keeps_recent_changes_after_overflow() {
        let mut log = SlotChangeLog::default();
        for idx in 0..CHANGE_LOG_CAPACITY {
            log.record(idx);
        }
        let full = CHANGE_LOG_CAPACITY as u64;
        assert_eq!(
            log.changed_slots_since(0).map(|slots| slots.len()),
            Some(CHANGE_LOG_CAPACITY)
        );

        // One more change pushes out the oldest one only.
        log.record(9);
        assert_eq!(log.full_sync_seq, 1);
        assert_eq!(log.changed_slots_since(0), None);
        assert_eq!(
            log.changed_slots_since(1).map(|slots| slots.len()),
            Some(CHANGE_LOG_CAPACITY - 1)
        );
        assert_eq!(log.changed_slots_since(full), Some(vec![9]));

        for idx in 0..CHANGE_LOG_CAPACITY {
            log.record(idx);
        }
        assert_eq!(log.change_log.len(), CHANGE_LOG_CAPACITY);
        assert_eq!(log.changed_slots_since(full), None);
        let latest = log.mutation_seq;
        assert_eq!(
            log.changed_slots_since(latest - 2),
            Some(vec![CHANGE_LOG_CAPACITY - 2, CHANGE_LOG_CAPACITY - 1])
        );
        assert_eq!(log.changed_slots_since(latest), Some(Vec::new()));
    }

    #[test]
    fn change_log_merges_changes_of_one_slot_in_a_row() {
        let mut log = SlotChangeLog::default();
        log.record(1);
        for _ in 0..2 * CHANGE_LOG_CAPACITY {
            log.record(5);
        }
        assert_eq!(log.change_log.len(), 2);
        assert_eq!(log.full_sync_seq, 0);
        assert_eq!(log.changed_slots_since(0), Some(vec![1, 5]));
        assert_eq!(log.changed_slots_since(1), Some(vec![5]));
        assert_eq!(
            log.changed_slots_since(log.mutation_seq - 1),
            Some(vec![5]),
            "a merged entry carries the version of its latest change"
        );
        assert_eq!(log.changed_slots_since(log.mutation_seq), Some(Vec::new()));
    }

    /// Texture array contents with `images[i]` in slot `i * 10`.
    fn array_of_images(images: &[u64]) -> (super::ChunkedLiveImages, super::ChunkedTextureSlots) {
        let mut live_images = super::ChunkedLiveImages::default();
        let mut slots = super::ChunkedTextureSlots::default();
        for (i, &raw) in images.iter().enumerate() {
            let image = vk::Image::from_raw(raw);
            live_images.inc(image);
            let slot = TextureArraySlot {
                image,
                ..TextureArraySlot::default()
            };
            slots.insert(i * 10, slot);
        }
        (live_images, slots)
    }

    #[test]
    fn pin_log_names_only_slots_of_images_whose_pins_changed() {
        let (live_images, slots) = array_of_images(&[1, 2, 1, 3]);
        let mut log = PinChangeLog::new();
        let start = log.generation;
        let since = |log: &PinChangeLog, generation| {
            log.changed_slots_since(generation, &live_images, &slots)
        };
        assert_eq!(since(&log, start), Some(Vec::new()));
        assert_eq!(since(&log, 0), None, "never synced: check every element");

        // An unrelated storage image is pinned and released again.
        log.record(vk::Image::from_raw(77));
        log.record(vk::Image::from_raw(77));
        assert_eq!(log.generation, start + 2);
        assert_eq!(since(&log, start), Some(Vec::new()));

        log.record(vk::Image::from_raw(1));
        log.record(vk::Image::from_raw(3));
        log.record(vk::Image::from_raw(1));
        assert_eq!(since(&log, start), Some(vec![0, 20, 30]));
        assert_eq!(since(&log, start + 3), Some(vec![0, 20, 30]));
        assert_eq!(since(&log, start + 4), Some(vec![0, 20]));
        assert_eq!(since(&log, log.generation), Some(Vec::new()));
    }

    #[test]
    fn pin_log_overflow_asks_for_a_full_check_of_older_versions() {
        let (live_images, slots) = array_of_images(&[1]);
        let mut log = PinChangeLog::new();
        let start = log.generation;
        for _ in 0..PIN_CHANGE_LOG_CAPACITY {
            log.record(vk::Image::from_raw(77));
        }
        let since = |log: &PinChangeLog, generation| {
            log.changed_slots_since(generation, &live_images, &slots)
        };
        assert_eq!(since(&log, start), Some(Vec::new()));
        log.record(vk::Image::from_raw(1));
        assert_eq!(log.changes.len(), PIN_CHANGE_LOG_CAPACITY);
        assert_eq!(since(&log, start), None);
        assert_eq!(since(&log, start + 1), Some(vec![0]));
    }

    #[test]
    fn texture_array_logs_real_slot_changes_only() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let tex = VulkanTexture::new(Arc::clone(&device), 16, 16).expect("texture");
        let other = VulkanTexture::new(Arc::clone(&device), 16, 16).expect("other texture");
        let sampler = VulkanSampler::new(
            Arc::clone(&device),
            &SamplerCreateInfo::create(MinFilter::Linear, MagFilter::Linear),
        )
        .expect("sampler");

        let arr = VulkanTextureArray::new(64, false);
        let (id, seq) = arr.version();
        assert_eq!(seq, 0);
        assert_ne!(
            VulkanTextureArray::new(64, false).version().0,
            id,
            "every array has its own identity"
        );

        arr.set_textures(4, &[&tex, &tex]);
        assert_eq!(arr.version(), (id, 2));
        assert_eq!(arr.changed_slots_since(0), Some(vec![4, 5]));
        // The unchanged first slot of the batch is not logged.
        arr.set_textures(4, &[&tex, &other]);
        assert_eq!(arr.version(), (id, 3));
        assert_eq!(arr.changed_slots_since(2), Some(vec![5]));

        arr.set_samplers(5, &[&sampler, &sampler]);
        arr.set_samplers(5, &[&sampler, &sampler]);
        assert_eq!(arr.changed_slots_since(3), Some(vec![5, 6]));
        assert_eq!(arr.version(), (id, 5));

        // The version belongs to the snapshot while the log stays live.
        let (_, _, _, slots, _, revision) = arr.snapshot_with_revision();
        assert_eq!((revision.array_id(), revision.mutation_seq()), (id, 5));
        assert_eq!(
            slots.get(5).expect("slot 5").image_view,
            other.sampled_view()
        );
        assert_eq!(slots.get(5).expect("slot 5").sampler, sampler.handle());
        arr.set_textures(9, &[&tex]);
        assert_eq!(revision.mutation_seq(), 5);
        assert_eq!(revision.changed_slots_since(5), Some(vec![9]));
    }

    #[test]
    fn storage_image_pins_advance_the_pin_generation() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let tex = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("texture");
        let before = general_pin_generation();
        let images = VulkanImageArray::new(4, false);
        images.set_images(0, &[&tex]);
        let pinned = general_pin_generation();
        assert!(pinned > before);
        let arr = VulkanTextureArray::new(16, false);
        arr.set_textures(6, &[&tex]);
        let (_, _, _, slots, live_images) = arr.snapshot_arc_with_images();
        drop(images);
        assert!(general_pin_generation() > pinned);

        // Other tests may pin images at the same time, but not this one. They could
        // also push the change out of the log, which asks for a full check.
        for since in [before, pinned] {
            let changed = pin_changed_slots_since(since, &live_images, &slots);
            assert!(changed.is_none_or(|changed| changed == [6]));
        }
    }

    #[test]
    fn window_presents_with_effects_and_captures_screenshot() {
        let Ok(device) = VulkanDevice::new_present_capable() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        if !device.swapchain_supported() || !device.headless_surface_supported() {
            eprintln!("skipping: headless present unsupported");
            return;
        }
        let device = Arc::new(device);
        let window = VulkanWindow::new(Arc::clone(&device));

        // A rendered frame: a texture filled with a known color.
        let texture = VulkanTexture::new(Arc::clone(&device), 64, 64).expect("texture");
        texture.upload(&vec![0x80u8; 64 * 64 * 4]).expect("upload");

        // Core present path: swapchain is created lazily and frame presented.
        assert!(window.present_texture(&texture).expect("present"));
        assert_eq!(window.presented_frames(), 1);

        // Configure FXAA + FSR + resize + Unbounded VSync + screenshot capture.
        window.set_size(128, 128);
        window.change_vsync_mode(VSyncMode::Unbounded);
        window.set_anti_aliasing(AntiAliasing::Fxaa);
        window.set_scaling_filter(ScalingFilter::Fsr);
        window.set_scaling_filter_level(80.0);
        window.request_screenshot();

        let swapped = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&swapped);
        let crop = ImageCrop {
            left: 0,
            right: 64,
            top: 0,
            bottom: 64,
            flip_x: false,
            flip_y: false,
            is_stretched: false,
            aspect_ratio_x: 1.0,
            aspect_ratio_y: 1.0,
        };
        window.present(
            &texture,
            crop,
            Box::new(move || flag.store(true, Ordering::Release)),
        );
        assert!(swapped.load(Ordering::Acquire), "swap_buffers callback ran");
        assert_eq!(window.presented_frames(), 2);

        let shot = window.take_screenshot().expect("screenshot captured");
        assert_eq!((shot.width, shot.height), (128, 128));
        assert_eq!(shot.data.len(), 128 * 128 * 4);
        assert!(
            shot.data.iter().any(|&b| b > 60),
            "screenshot has non-black pixels"
        );
    }

    #[test]
    fn crop_rgba_pixels_extracts_dynamic_resolution_subrect() {
        // 4x4 texture where each pixel encodes (x, y, 0xaa, 0xff).
        let mut pixels = Vec::with_capacity(4 * 4 * 4);
        for y in 0u8..4 {
            for x in 0u8..4 {
                pixels.extend_from_slice(&[x, y, 0xaa, 0xff]);
            }
        }
        let full_crop = ImageCrop {
            left: 0,
            right: 0,
            top: 0,
            bottom: 0,
            flip_x: false,
            flip_y: false,
            is_stretched: false,
            aspect_ratio_x: 1.0,
            aspect_ratio_y: 1.0,
        };
        // Full-frame (0, 0, 0, 0) preserves entire buffer untouched.
        let (fw, fh, full) = super::crop_rgba_pixels(pixels.clone(), 4, 4, full_crop);
        assert_eq!((fw, fh), (4, 4));
        assert_eq!(full, pixels);

        // Top-left 2x3 DRS sub-rect (like Hollow Knight 1280x720 inside 1920x1080).
        let crop = ImageCrop {
            left: 1,
            top: 1,
            right: 3,
            bottom: 4,
            ..full_crop
        };
        let (cw, ch, sub) = super::crop_rgba_pixels(pixels, 4, 4, crop);
        assert_eq!((cw, ch), (2, 3));
        assert_eq!(sub.len(), 2 * 3 * 4);
        // First pixel should be (x=1, y=1), last pixel should be (x=2, y=3).
        assert_eq!(&sub[0..4], &[1, 1, 0xaa, 0xff]);
        assert_eq!(&sub[20..24], &[2, 3, 0xaa, 0xff]);
    }

    #[test]
    fn image_array_pins_on_insert_tracks_newly_pinned_unpins_on_overwrite_and_drop() {
        use ash::vk;
        use ryujinx_graphics_gal::Format;

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);

        let tex_a = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("tex_a");
        let tex_b = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("tex_b");
        let empty_buf_tex = VulkanTexture::new_buffer_texture(Arc::clone(&device), Format::R32Uint);

        // Simulate `tex_a` currently sitting in SHADER_READ_ONLY_OPTIMAL while `tex_b` is GENERAL.
        tex_a.set_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        tex_b.set_layout(vk::ImageLayout::GENERAL);
        assert!(!tex_a.layout_cell().is_pinned_general());
        assert!(!tex_b.layout_cell().is_pinned_general());

        {
            let img_arr = VulkanImageArray::new(4, false);
            let queue = img_arr.newly_pinned_queue();
            assert!(!img_arr.has_untransitioned_pinned());
            assert!(!queue.has_pending());

            // Insert `tex_a` at slot 0: pins to GENERAL and records in `newly_pinned`.
            img_arr.set_images(0, &[&tex_a]);
            assert!(tex_a.layout_cell().is_pinned_general());
            assert_eq!(tex_a.layout_cell().pinned_general_ref_count(), 1);
            let snap = img_arr.snapshot();
            assert_eq!(snap[0].image, tex_a.image());
            assert_eq!(snap[0].aspect, vk::ImageAspectFlags::COLOR);
            assert!(
                snap[0]
                    .layout
                    .as_ref()
                    .is_some_and(|cell| cell.is_same(tex_a.layout_cell()))
            );
            assert!(img_arr.has_untransitioned_pinned());
            assert!(queue.has_pending());

            let pending = img_arr.take_untransitioned_pinned();
            assert_eq!(pending.len(), 1);
            assert_eq!(pending[0].0, tex_a.image());
            assert_eq!(pending[0].1, vk::ImageAspectFlags::COLOR);
            assert!(pending[0].2.is_same(tex_a.layout_cell()));
            assert!(!img_arr.has_untransitioned_pinned());
            assert_eq!(img_arr.take_untransitioned_pinned().len(), 0);

            // Bind `tex_a` at a second slot (slot 1): refcount becomes 2.
            img_arr.set_images(1, &[&tex_a]);
            assert_eq!(tex_a.layout_cell().pinned_general_ref_count(), 2);
            // Simulate transitioning `tex_a` to GENERAL before draining -> filtered out cleanly!
            tex_a.set_layout(vk::ImageLayout::GENERAL);
            assert_eq!(img_arr.take_untransitioned_pinned().len(), 0);

            // Insert `tex_b` (already GENERAL) at slot 2: pinned, but NOT queued for transition.
            img_arr.set_images(2, &[&tex_b]);
            assert_eq!(tex_b.layout_cell().pinned_general_ref_count(), 1);
            assert!(!img_arr.has_untransitioned_pinned());

            // Overwrite slot 0 with `tex_b`: `tex_a` unpins to 1, `tex_b` pins to 2.
            img_arr.set_images(0, &[&tex_b]);
            assert_eq!(tex_a.layout_cell().pinned_general_ref_count(), 1);
            assert!(tex_a.layout_cell().is_pinned_general());
            assert_eq!(tex_b.layout_cell().pinned_general_ref_count(), 2);

            // Clear slot 1 via an unbound buffer texture: `tex_a` unpins to 0.
            img_arr.set_images(1, &[&empty_buf_tex]);
            assert_eq!(tex_a.layout_cell().pinned_general_ref_count(), 0);
            assert!(!tex_a.layout_cell().is_pinned_general());
        }

        // Dropping `VulkanImageArray` unpins all remaining live slots (`tex_b` at slots 0 and 2).
        assert_eq!(tex_b.layout_cell().pinned_general_ref_count(), 0);
        assert!(!tex_b.layout_cell().is_pinned_general());
    }

    #[test]
    fn texture_array_records_layout_and_rt_capable_metadata() {
        use ash::vk;
        use ryujinx_graphics_gal::{
            DepthStencilMode, Format, SwizzleComponent, Target, TextureCreateInfo,
        };

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);

        let color_rt = VulkanTexture::new(Arc::clone(&device), 16, 16).expect("color RT");
        let depth_rt =
            VulkanTexture::new_depth(Arc::clone(&device), 16, 16, Format::D32Float).expect("depth");
        let buf_tex = VulkanTexture::new_buffer_texture(Arc::clone(&device), Format::R32Float);
        let sampler = VulkanSampler::new(
            Arc::clone(&device),
            &SamplerCreateInfo::create(MinFilter::Linear, MagFilter::Linear),
        )
        .expect("sampler");

        let tex_arr = VulkanTextureArray::new(8, false);
        tex_arr.set_textures(0, &[&color_rt, &depth_rt, &buf_tex]);
        tex_arr.set_samplers(0, &[&sampler]);

        let (_, _, _, sparse, _) = tex_arr.snapshot_arc_with_images();

        // Slot 0: color RT (sampler set afterwards must preserve layout & is_rt_capable).
        let slot0 = sparse.get(0).expect("slot 0");
        assert!(slot0.is_rt_capable());
        assert!(
            slot0
                .layout_cell()
                .is_some_and(|c| c.is_same(color_rt.layout_cell()))
        );
        assert_eq!(slot0.sampler, sampler.handle());
        assert_eq!(
            slot0.descriptor_image_layout_for(false, true),
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        );
        assert_eq!(
            slot0.descriptor_image_layout_for(true, true),
            vk::ImageLayout::GENERAL
        );
        assert_eq!(
            slot0.descriptor_image_layout_for(false, false),
            vk::ImageLayout::GENERAL
        );

        // Pinning color RT forces GENERAL even without feedback aliasing.
        color_rt.layout_cell().pin_general();
        assert_eq!(
            slot0.descriptor_image_layout_for(false, true),
            vk::ImageLayout::GENERAL
        );
        color_rt.layout_cell().unpin_general();

        // Slot 1: depth RT.
        let slot1 = sparse.get(1).expect("slot 1");
        assert!(slot1.is_rt_capable());
        assert!(
            slot1
                .layout_cell()
                .is_some_and(|c| c.is_same(depth_rt.layout_cell()))
        );

        // Slot 2: unbound buffer texture has neither layout cell nor RT capability.
        assert!(!sparse.contains_key(2));

        // Non-RT compressed texture (BC7 when supported) records `is_rt_capable == false`.
        let bc7_info = TextureCreateInfo {
            width: 16,
            height: 16,
            depth: 1,
            levels: 1,
            samples: 1,
            block_width: 4,
            block_height: 4,
            bytes_per_pixel: 16,
            format: Format::Bc7Unorm,
            depth_stencil_mode: DepthStencilMode::Depth,
            target: Target::Texture2D,
            swizzle_r: SwizzleComponent::Red,
            swizzle_g: SwizzleComponent::Green,
            swizzle_b: SwizzleComponent::Blue,
            swizzle_a: SwizzleComponent::Alpha,
        };
        if let Ok(bc7) = VulkanTexture::from_create_info(Arc::clone(&device), &bc7_info) {
            tex_arr.set_textures(3, &[&bc7]);
            let (_, _, _, sparse2, _) = tex_arr.snapshot_arc_with_images();
            let slot3 = sparse2.get(3).expect("slot 3");
            assert!(!slot3.is_rt_capable());
            assert!(
                slot3
                    .layout_cell()
                    .is_some_and(|c| c.is_same(bc7.layout_cell()))
            );
            // Non-RT slots never require GENERAL for feedback aliasing.
            assert_eq!(
                slot3.descriptor_image_layout_for(true, true),
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
            );
        }
    }

    #[test]
    fn texture_array_cow_chunks_share_untouched_chunks_and_preserve_snapshots() {
        use super::{ChunkedLiveImages, ChunkedTextureSlots};
        use ash::vk::{self, Handle as _};

        let make_slot = |img_raw: u64, view_raw: u64| TextureArraySlot {
            image: vk::Image::from_raw(img_raw),
            image_view: vk::ImageView::from_raw(view_raw),
            ..TextureArraySlot::default()
        };

        // Populate slots across chunks 0, 1, and 10 (indices 5, 300, 2600),
        // choosing an untouched image handle whose live-image shard differs from
        // both the removed (202) and inserted (404) handles.
        let old_img = vk::Image::from_raw(202);
        let new_img = vk::Image::from_raw(404);
        let untouched_raw = (101u64..1000)
            .find(|&raw| {
                let s = ChunkedLiveImages::shard_index(vk::Image::from_raw(raw));
                s != ChunkedLiveImages::shard_index(old_img)
                    && s != ChunkedLiveImages::shard_index(new_img)
            })
            .expect("distinct shard image");
        let untouched_img = vk::Image::from_raw(untouched_raw);

        let mut live_a = ChunkedLiveImages::default();
        let mut slots_a = ChunkedTextureSlots::default();
        for &(idx, img_raw, view_raw) in &[
            (5usize, untouched_raw, 1001u64),
            (300, 202, 2002),
            (2600, 303, 3003),
        ] {
            slots_a.insert(idx, make_slot(img_raw, view_raw));
            live_a.inc(vk::Image::from_raw(img_raw));
        }
        assert_eq!(slots_a.len(), 3);
        assert_eq!(slots_a.highest_slot(), Some(2600));
        assert_eq!(slots_a.keys().collect::<Vec<_>>(), vec![5, 300, 2600]);
        assert_eq!(
            slots_a.range_to(301).map(|(i, _)| i).collect::<Vec<_>>(),
            vec![5, 300]
        );

        // Take an immutable snapshot, then mutate ONLY slot 300 (chunk 1).
        let snap_slots = Arc::new(slots_a);
        let snap_live = Arc::new(live_a);
        let mut next_slots = Arc::clone(&snap_slots);
        let mut next_live = Arc::clone(&snap_live);

        let prev = Arc::make_mut(&mut next_slots)
            .insert(300, make_slot(404, 4004))
            .expect("replaced slot 300");
        assert_eq!(prev.image, old_img);
        let live_mut = Arc::make_mut(&mut next_live);
        live_mut.dec(prev.image);
        live_mut.inc(new_img);

        // Untouched chunks 0 and 10 (and untouched live-image shards) stay shared
        // by Arc pointer identity, while chunk 1 and the touched shard diverged.
        assert!(snap_slots.shares_chunk(&next_slots, 0));
        assert!(snap_slots.shares_chunk(&next_slots, 10));
        assert!(!snap_slots.shares_chunk(&next_slots, 1));
        assert!(snap_live.shares_shard(&next_live, untouched_img));
        assert!(!snap_live.shares_shard(&next_live, old_img));
        assert_eq!(
            snap_slots.get(300).expect("old 300").image_view,
            vk::ImageView::from_raw(2002)
        );
        assert_eq!(
            next_slots.get(300).expect("new 300").image_view,
            vk::ImageView::from_raw(4004)
        );
        assert!(snap_live.contains_key(old_img));
        assert!(!snap_live.contains_key(new_img));
        assert!(!next_live.contains_key(old_img));
        assert!(next_live.contains_key(new_img));
        assert!(next_live.contains_key(untouched_img));
        assert!(next_live.contains_key(vk::Image::from_raw(303)));

        // Removing the highest slot updates `highest_slot` and shrinks trailing empty chunks.
        let removed = Arc::make_mut(&mut next_slots).remove(2600);
        assert!(removed.is_some());
        assert_eq!(next_slots.len(), 2);
        assert_eq!(next_slots.highest_slot(), Some(300));
        assert_eq!(snap_slots.highest_slot(), Some(2600));
    }

    #[test]
    fn texture_array_set_textures_sparse_matches_per_slot_across_chunks() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let tex_a = VulkanTexture::new(Arc::clone(&device), 16, 16).expect("tex_a");
        let tex_b = VulkanTexture::new(Arc::clone(&device), 32, 32).expect("tex_b");
        let samp_a = VulkanSampler::new(
            Arc::clone(&device),
            &SamplerCreateInfo::create(MinFilter::Linear, MagFilter::Linear),
        )
        .expect("samp_a");
        let samp_b = VulkanSampler::new(
            Arc::clone(&device),
            &SamplerCreateInfo::create(MinFilter::Nearest, MagFilter::Nearest),
        )
        .expect("samp_b");

        // Non-contiguous slots spanning chunks 0, 1, and 10 (indices 3, 255, 256, 300, 2600).
        let arr_sparse = VulkanTextureArray::new(4096, false);
        let arr_single = VulkanTextureArray::new(4096, false);
        let tex_updates: [(i32, &VulkanTexture); 5] = [
            (3, &tex_a),
            (255, &tex_b),
            (256, &tex_a),
            (300, &tex_b),
            (2600, &tex_a),
        ];
        arr_sparse.set_textures_sparse(&tex_updates);
        for &(idx, tex) in &tex_updates {
            arr_single.set_textures(idx, &[tex]);
        }

        let samp_updates: [(i32, &VulkanSampler); 3] =
            [(3, &samp_a), (300, &samp_b), (2600, &samp_a)];
        arr_sparse.set_samplers_sparse(&samp_updates);
        for &(idx, samp) in &samp_updates {
            arr_single.set_samplers(idx, &[samp]);
        }

        let (sparse_lo, sparse_hi, sparse_has_bufs, sparse_slots, _, sparse_rev) =
            arr_sparse.snapshot_with_revision();
        let (single_lo, single_hi, single_has_bufs, single_slots, _, single_rev) =
            arr_single.snapshot_with_revision();
        assert_eq!(
            (sparse_lo, sparse_hi, sparse_has_bufs),
            (single_lo, single_hi, single_has_bufs)
        );
        assert_eq!(sparse_rev.mutation_seq(), single_rev.mutation_seq());
        assert_eq!(
            arr_sparse.changed_slots_since(0),
            arr_single.changed_slots_since(0)
        );
        for &(idx, _) in &tex_updates {
            let slot_idx = usize::try_from(idx).expect("non-negative slot");
            assert!(
                sparse_slots.get(slot_idx) == single_slots.get(slot_idx),
                "slot {idx} mismatch"
            );
        }

        // Re-applying identical sparse batch must be a no-op (no mutation_seq bump,
        // CoW snapshot stays shared by pointer identity).
        let seq_before = arr_sparse.version().1;
        arr_sparse.set_textures_sparse(&tex_updates);
        arr_sparse.set_samplers_sparse(&samp_updates);
        assert_eq!(arr_sparse.version().1, seq_before);
        let (_, _, _, slots_after, _, _) = arr_sparse.snapshot_with_revision();
        assert!(sparse_slots.shares_chunk(&slots_after, 0));
        assert!(sparse_slots.shares_chunk(&slots_after, 1));
        assert!(sparse_slots.shares_chunk(&slots_after, 10));

        // Mutating only chunk 1 (slot 300) leaves untouched chunks 0 and 10 shared.
        arr_sparse.set_textures_sparse(&[(300, &tex_a), (255, &tex_b)]);
        assert_eq!(arr_sparse.version().1, seq_before + 1);
        assert_eq!(arr_sparse.changed_slots_since(seq_before), Some(vec![300]));
        let (_, _, _, slots_mod, _, _) = arr_sparse.snapshot_with_revision();
        assert!(sparse_slots.shares_chunk(&slots_mod, 0));
        assert!(!sparse_slots.shares_chunk(&slots_mod, 1));
        assert!(sparse_slots.shares_chunk(&slots_mod, 10));
        assert_eq!(
            slots_mod.get(300).expect("slot 300").image_view,
            tex_a.sampled_view()
        );
    }

    #[test]
    fn texture_and_image_arrays_track_compact_buffer_ranges_and_formats() {
        use crate::buffer::BufferRegistry;
        use ryujinx_graphics_gal::{BufferRange, Format, Texture as _};

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let registry = Arc::new(BufferRegistry::default());
        let handle = registry.create(&device, 4096).expect("buffer");
        let img = VulkanTexture::new(Arc::clone(&device), 8, 8).expect("image");
        let buf_tex =
            VulkanTexture::new_buffer_texture(Arc::clone(&device), Format::R32G32B32A32Float)
                .with_buffer_registry(Arc::clone(&registry));
        buf_tex.set_storage(BufferRange {
            handle,
            offset: 256,
            size: 512,
            write: false,
        });

        let tex_arr = VulkanTextureArray::new(16, false);
        tex_arr.set_textures(0, &[&img, &buf_tex]);
        let (_, _, tex_bufs, tex_slots, _, _) = tex_arr.snapshot_with_revision();
        assert_eq!(
            tex_bufs.as_ref(),
            [super::ArrayBufferRange {
                handle,
                offset: 256,
                len: 512,
            }]
            .as_slice()
        );
        let tslot = tex_slots.get(1).expect("buffer slot");
        assert_eq!(tslot.buffer_offset, 256);
        assert_eq!(tslot.buffer_len, 512);
        assert_eq!(tslot.texel_format, vk::Format::R32G32B32A32_SFLOAT);

        // Overwriting the buffer slot with an ordinary image clears `buffer_slots`.
        tex_arr.set_textures(1, &[&img]);
        assert!(tex_arr.snapshot_with_revision().2.is_empty());

        let img_arr = VulkanImageArray::new(16, false);
        img_arr.set_images(0, &[&img, &buf_tex]);
        let (_, _, img_bufs, img_slots, _) = img_arr.snapshot_arc_with_images();
        assert_eq!(
            img_bufs.as_ref(),
            [super::ArrayBufferRange {
                handle,
                offset: 256,
                len: 512,
            }]
            .as_slice()
        );
        let islot = img_slots.get(&1).expect("image buffer slot");
        assert_eq!(islot.buffer_offset, 256);
        assert_eq!(islot.buffer_len, 512);
        assert_eq!(islot.texel_format, vk::Format::R32G32B32A32_SFLOAT);

        img_arr.set_images(1, &[&img]);
        assert!(img_arr.snapshot_arc_with_images().2.is_empty());

        drop(buf_tex);
        registry.delete(&device, handle);
        device.flush_and_wait().expect("drain");
    }

    #[test]
    fn image_array_change_log_records_mutations_and_returns_changed_slots() {
        assert_eq!(CHANGE_LOG_CAPACITY, 65_536);

        let arr = VulkanImageArray::new(16, false);
        let (arr_id, seq0) = arr.version();
        assert_ne!(arr_id, 0);
        assert_eq!(seq0, 0);
        assert_eq!(arr.changed_slots_since(0), Some(Vec::new()));

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping GPU image array mutation assertions: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let img_a = VulkanTexture::new(Arc::clone(&device), 4, 4).expect("img_a");
        let img_b = VulkanTexture::new(Arc::clone(&device), 4, 4).expect("img_b");

        arr.set_images(3, &[&img_a]);
        arr.set_images(11, &[&img_b]);
        let (_, _, _, _, _, rev1) = arr.snapshot_with_revision();
        assert_eq!(rev1.array_id(), arr_id);
        assert_eq!(rev1.mutation_seq(), 2);
        assert_eq!(rev1.changed_slots_since(0), Some(vec![3, 11]));

        // Re-writing an identical slot must NOT advance the revision sequence.
        arr.set_images(3, &[&img_a]);
        assert_eq!(arr.version(), (arr_id, 2));

        // Mutating slot 3 again records ONLY slot 3 since `rev1.mutation_seq()`.
        arr.set_images(3, &[&img_b]);
        let (_, _, _, _, _, rev2) = arr.snapshot_with_revision();
        assert_eq!(rev2.mutation_seq(), 3);
        assert_eq!(rev2.changed_slots_since(rev1.mutation_seq()), Some(vec![3]));
        assert_eq!(rev2.changed_slots_since(0), Some(vec![3, 11]));
        assert_eq!(
            rev2.changed_slots_since(rev2.mutation_seq()),
            Some(Vec::new())
        );

        device.flush_and_wait().expect("drain");
    }
}
