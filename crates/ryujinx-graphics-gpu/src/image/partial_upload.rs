// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Partial uploads of block-linear textures that the guest modifies in a few places.
//!
//! `BlockLayout` finds the blocks that differ from the last upload, and
//! `DirtyPages` the parts of guest memory that have to be compared at all.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};

use ryujinx_graphics_gal::{Rectangle, Target};
use ryujinx_graphics_texture::layout_converter::deswizzle_block_linear_rect;
use ryujinx_memory::range::{AddressRange, MultiRange};
use ryujinx_memory::tracking::{MultiRegionHandle, RegionFlags};

use crate::image::TextureInfo;
use crate::memory::{PTE_UNMAPPED, PhysicalMemory, ResourceKind};

/// Bytes of a GOB, which holds 8 rows of 64 bytes.
const GOB_BYTES: usize = 512;
const GOB_WIDTH_BYTES: i32 = 64;
const GOB_ROWS: i32 = 8;
/// Unchanged blocks between two changed ones that are uploaded along with them, rather
/// than splitting the upload in two.
const MAX_CLEAN_GAP_BLOCKS: usize = 4;

/// A region to upload: layer, level, area in pixels, and its pixels.
pub(super) type RegionUpload = (i32, i32, Rectangle<i32>, Vec<u8>);

/// Whether the texture is a single 2D image, that is one layer and level of it.
///
/// Arrays with one layer count as well. Samplers of the shader decide whether the guest
/// uses an array, so such textures are nothing unusual.
pub(super) fn is_single_2d_image(info: &TextureInfo) -> bool {
    matches!(info.target, Target::Texture2D | Target::Texture2DArray)
        && info.levels == 1
        && info.get_layers() == 1
}

/// Memory layout of a block-linear texture whose blocks can be uploaded one by one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct BlockLayout {
    width: i32,
    height: i32,
    bytes_per_pixel: i32,
    gobs_per_block: i32,
    blocks_x: usize,
    blocks_y: usize,
    ampere_gob: bool,
}

/// A block with changes, and the first and last of its GOBs that have any.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ChangedBlock {
    index: usize,
    first_gob: i32,
    last_gob: i32,
}

/// Blocks that [`BlockLayout::update`] found to be changed, in ascending order.
#[derive(Debug, Default)]
pub(super) struct ChangedBlocks(Vec<ChangedBlock>);

impl ChangedBlocks {
    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl BlockLayout {
    /// The layout of a texture, or `None` if parts of it cannot be uploaded.
    pub(super) fn new(info: &TextureInfo) -> Option<Self> {
        let format = info.format_info;
        if info.is_linear
            || !is_single_2d_image(info)
            || info.samples() != 1
            || info.gob_blocks_in_z != 1
            || info.gob_blocks_in_tile_x != 1
            || format.block_width != 1
            || format.block_height != 1
            || format.format.is_depth_or_stencil()
            || !matches!(format.bytes_per_pixel, 1 | 2 | 4 | 8 | 16)
            || info.width <= 0
            || info.height <= 0
        {
            return None;
        }
        let bytes_per_pixel = i32::from(format.bytes_per_pixel);
        // Blocks are never higher than what a small texture needs.
        let mut gobs_per_block = info.gob_blocks_in_y.max(1);
        while gobs_per_block != 1 && info.height <= (gobs_per_block >> 1) * GOB_ROWS {
            gobs_per_block >>= 1;
        }
        let div_ceil = |value: i32, by: i32| (value + by - 1) / by;
        Some(Self {
            width: info.width,
            height: info.height,
            bytes_per_pixel,
            gobs_per_block,
            blocks_x: div_ceil(info.width * bytes_per_pixel, GOB_WIDTH_BYTES) as usize,
            blocks_y: div_ceil(info.height, gobs_per_block * GOB_ROWS) as usize,
            ampere_gob: info.ampere_gob,
        })
    }

    const fn block_bytes(&self) -> usize {
        GOB_BYTES * self.gobs_per_block as usize
    }

    const fn block_count(&self) -> usize {
        self.blocks_x * self.blocks_y
    }

    /// Bytes of guest memory with pixels. What follows is padding.
    pub(super) const fn total_bytes(&self) -> usize {
        self.block_count() * self.block_bytes()
    }

    /// Copy `new`, which is the guest memory at `offset`, into `current`, and add the
    /// blocks it changes to `changed`. `offset` has to be a multiple of the block size.
    ///
    /// Returns `false` once most of the texture changed, in which case it is better
    /// uploaded as a whole. `current` is only partly updated then.
    pub(super) fn update(
        &self,
        current: &mut [u8],
        offset: usize,
        new: &[u8],
        changed: &mut ChangedBlocks,
    ) -> bool {
        let block_bytes = self.block_bytes();
        debug_assert_eq!(offset % block_bytes, 0);
        let first_block = offset / block_bytes;
        let end = self.total_bytes().min(current.len());
        let Some(current) = current.get_mut(offset..end) else {
            return true;
        };
        for (i, (current, new)) in current
            .chunks_mut(block_bytes)
            .zip(new.chunks(block_bytes))
            .enumerate()
        {
            let current = &mut current[..new.len()];
            if current == new {
                continue;
            }
            if (changed.0.len() + 1) * 4 > self.block_count() * 3 {
                return false;
            }
            let mut gobs = (0..)
                .zip(current.chunks(GOB_BYTES).zip(new.chunks(GOB_BYTES)))
                .filter(|(_, (current, new))| current != new)
                .map(|(gob, _)| gob);
            let first_gob = gobs.next().unwrap_or(0);
            let last_gob = gobs.last().unwrap_or(first_gob);
            changed.0.push(ChangedBlock {
                index: first_block + i,
                first_gob,
                last_gob,
            });
            current.copy_from_slice(new);
        }
        true
    }

    /// The uploads for `changed` blocks, with the pixels from `current`.
    pub(super) fn uploads(&self, changed: &ChangedBlocks, current: &[u8]) -> Vec<RegionUpload> {
        let mut uploads = Vec::new();
        let mut blocks = changed.0.iter().peekable();
        while let Some(first) = blocks.next() {
            let row = first.index / self.blocks_x;
            let mut run = *first;
            while let Some(next) = blocks.next_if(|next| {
                next.index / self.blocks_x == row
                    && next.index - run.index <= MAX_CLEAN_GAP_BLOCKS + 1
            }) {
                run.index = next.index;
                run.first_gob = run.first_gob.min(next.first_gob);
                run.last_gob = run.last_gob.max(next.last_gob);
            }

            let pixels_per_gob = GOB_WIDTH_BYTES / self.bytes_per_pixel;
            let block_y = row as i32 * self.gobs_per_block * GOB_ROWS;
            let x0 = (first.index % self.blocks_x) as i32 * pixels_per_gob;
            let x1 = ((run.index % self.blocks_x) as i32 + 1) * pixels_per_gob;
            let y0 = block_y + run.first_gob * GOB_ROWS;
            let y1 = block_y + (run.last_gob + 1) * GOB_ROWS;
            let (x1, y1) = (x1.min(self.width), y1.min(self.height));
            if x0 >= x1 || y0 >= y1 {
                // Only padding below the texture changed.
                continue;
            }
            // Nothing past this row of blocks is needed.
            let row_end = (row + 1) * self.blocks_x * self.block_bytes();
            let pixels = deswizzle_block_linear_rect(
                self.width,
                self.height,
                x0,
                y0,
                x1 - x0,
                y1 - y0,
                self.bytes_per_pixel,
                self.gobs_per_block,
                &current[..row_end.min(current.len())],
                self.ampere_gob,
            );
            uploads.push((0, 0, Rectangle::new(x0, y0, x1 - x0, y1 - y0), pixels));
        }
        uploads
    }
}

/// Bytes covered by each dirty flag of [`DirtyPages`]. Blocks are never larger.
const PIECE_BYTES: usize = 64 * 1024;
/// Smallest texture for which knowing the modified pieces is worth it.
const MIN_TRACKED_BYTES: usize = 512 * 1024;
/// Tracking is of no use if more than this fraction of a texture is in segments, or ends
/// of them, that are smaller than a piece.
const MAX_UNTRACKED_FRACTION: usize = 8;
/// Updates in a row that have to be small before the pieces are tracked.
const SMALL_UPDATES_TO_TRACK: u32 = 2;
/// Updates in a row that have to change most of a texture before the next ones are no
/// longer compared, and how many are not. Frames of a video are one example.
const LARGE_UPDATES_TO_SKIP: u32 = 4;
const SKIPPED_COMPARES: u32 = 15;
/// How often tracking may turn out to be useless before giving up on a texture.
const MAX_TRACKING_FAILURES: u32 = 2;
/// Every how many updates all of the texture is compared.
///
/// Flushing a texture writes to guest memory without marking others that share it as
/// dirty. Comparing only modified pieces would never notice.
const FULL_COMPARE_INTERVAL: u32 = 128;

/// How often each [`TrackingEvent`] happened, for `RYUJINX_PERF_PROFILE=1`.
static TRACKING_EVENTS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

/// Why [`PartialUpdateTracker`] did what it did.
#[derive(Debug, Clone, Copy)]
enum TrackingEvent {
    /// Only modified pieces were compared.
    Pieces,
    /// Everything was: on request, from time to time, or because much was modified.
    Reload,
    Periodic,
    LargeUpdate,
    /// Tracking did not start: too many pieces changed, more small updates have to be
    /// seen first, it was useless before, or the memory cannot be tracked.
    ManyPieces,
    Waiting,
    GivenUp,
    Untrackable,
    /// Tracking started.
    Started,
}

fn count(event: TrackingEvent) {
    TRACKING_EVENTS[event as usize].fetch_add(1, Ordering::Relaxed);
}

/// Describes all [`TrackingEvent`]s so far.
pub(super) fn tracking_summary() -> String {
    let [
        pieces,
        reload,
        periodic,
        large,
        many,
        waiting,
        given_up,
        untrackable,
        started,
    ] = std::array::from_fn(|event| TRACKING_EVENTS[event].load(Ordering::Relaxed));
    format!(
        "pieces={pieces} all[reload={reload} periodic={periodic} large={large}] \
         start={started} no_start[many={many} waiting={waiting} given_up={given_up} \
         untrackable={untrackable}]"
    )
}

/// What has to be compared to synchronize a texture.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum DirtyParts {
    /// All of it.
    Everything,
    /// These `(offset, size)` ranges of its memory.
    Pieces(Vec<(usize, usize)>),
}

/// Contiguous guest memory with a part of a texture.
struct Segment {
    address: u64,
    /// Where it is within the texture.
    offset: usize,
    size: usize,
    /// Dirty flags for its whole pieces, if it has any. What is left after them is
    /// always compared.
    handle: Option<MultiRegionHandle>,
}

impl Segment {
    /// Whole pieces at the start of the segment, in bytes.
    const fn tracked_bytes(&self) -> usize {
        self.size / PIECE_BYTES * PIECE_BYTES
    }
}

/// Dirty flags for each [`PIECE_BYTES`] of the guest memory of one texture.
struct DirtyPages {
    range: MultiRange,
    size: usize,
    segments: Vec<Segment>,
    /// Updates until everything is compared again, which the first one has to as well.
    updates_until_full: u32,
}

impl DirtyPages {
    /// The parts of `range` that are mapped, without any flags yet. `None` if tracking
    /// them is impossible, or would leave too much to compare every time.
    fn segments(range: &MultiRange) -> Option<Vec<Segment>> {
        let size = usize::try_from(range.total_size()).ok()?;
        if size < MIN_TRACKED_BYTES {
            return None;
        }
        let mut segments = Vec::with_capacity(range.count());
        let mut offset = 0;
        let mut untracked_bytes = 0;
        for index in 0..range.count() {
            let part = range.get_sub_range(index);
            let part_size = usize::try_from(part.size()).ok()?;
            // What is not mapped always reads as zero.
            if part.address() != PTE_UNMAPPED {
                if part.address() % 0x1000 != 0 {
                    return None;
                }
                let segment = Segment {
                    address: part.address(),
                    offset,
                    size: part_size,
                    handle: None,
                };
                untracked_bytes += part_size - segment.tracked_bytes();
                segments.push(segment);
            }
            offset += part_size;
        }
        (untracked_bytes <= size / MAX_UNTRACKED_FRACTION).then_some(segments)
    }

    /// Returns the modified ranges and resets their flags. They have to be read after
    /// that, so that later writes are seen the next time.
    ///
    /// The ranges begin and end at multiples of [`PIECE_BYTES`], or the end of the
    /// texture.
    fn take_modified(&self) -> Vec<(usize, usize)> {
        let modified = RefCell::new(Vec::new());
        for segment in &self.segments {
            if let Some(handle) = &segment.handle {
                handle.query_modified(&|address, size| {
                    let offset = segment.offset + (address - segment.address) as usize;
                    modified.borrow_mut().push((offset, size as usize));
                });
            }
            let tracked = segment.tracked_bytes();
            if tracked < segment.size {
                let left = (segment.offset + tracked, segment.size - tracked);
                modified.borrow_mut().push(left);
            }
        }
        // Segments begin anywhere, but only whole blocks can be compared.
        let mut pieces: Vec<(usize, usize)> = Vec::new();
        for (offset, size) in modified.into_inner() {
            let start = offset / PIECE_BYTES * PIECE_BYTES;
            let end = (offset + size).next_multiple_of(PIECE_BYTES).min(self.size);
            match pieces.last_mut() {
                Some((last, last_size)) if *last + *last_size >= start => {
                    *last_size = end.max(*last + *last_size) - *last;
                }
                _ => pieces.push((start, end - start)),
            }
        }
        pieces
    }
}

/// Decides for which textures to keep [`DirtyPages`], and owns them.
///
/// Textures normally have a single dirty flag. When the guest modifies a few bytes of a
/// large one in every frame, comparing all of it takes far longer than the upload.
/// Tracking more pieces costs a page fault for each one that is written to, so it is
/// only done for textures that had small updates before.
#[derive(Default)]
pub(super) struct PartialUpdateTracker {
    pages: Option<Box<DirtyPages>>,
    small_updates: u32,
    failures: u32,
    /// Updates in a row that changed most of the texture, or were not compared.
    large_updates: u32,
}

impl PartialUpdateTracker {
    /// Stop tracking, for example because the texture is disposed.
    pub(super) fn clear(&mut self) {
        self.pages = None;
        self.small_updates = 0;
    }

    /// Returns which parts of the texture at `range` were modified since the last call,
    /// and resets that. Has to be called before reading guest memory.
    ///
    /// `reload` asks for everything, whatever was modified.
    pub(super) fn take_dirty(&mut self, range: &MultiRange, reload: bool) -> DirtyParts {
        let Some(pages) = self.pages.as_mut() else {
            return DirtyParts::Everything;
        };
        if pages.range != *range {
            self.clear();
            return DirtyParts::Everything;
        }
        let modified = pages.take_modified();
        if reload || pages.updates_until_full == 0 {
            count(if reload {
                TrackingEvent::Reload
            } else {
                TrackingEvent::Periodic
            });
            pages.updates_until_full = FULL_COMPARE_INTERVAL;
            return DirtyParts::Everything;
        }
        pages.updates_until_full -= 1;
        let modified_bytes: usize = modified.iter().map(|&(_, size)| size).sum();
        if modified_bytes > pages.size / 4 {
            count(TrackingEvent::LargeUpdate);
            self.clear();
            self.failures += 1;
            return DirtyParts::Everything;
        }
        count(TrackingEvent::Pieces);
        DirtyParts::Pieces(modified)
    }

    /// Whether looking for changed blocks is pointless for the next update, because it
    /// will likely change most of the texture like the ones before.
    pub(super) fn expects_large_update(&mut self) -> bool {
        if self.large_updates < LARGE_UPDATES_TO_SKIP {
            return false;
        }
        self.large_updates += 1;
        if self.large_updates <= LARGE_UPDATES_TO_SKIP + SKIPPED_COMPARES {
            return true;
        }
        // Another one is enough to go on.
        self.large_updates = LARGE_UPDATES_TO_SKIP - 1;
        false
    }

    /// Take note of an update that changed most of the texture.
    pub(super) const fn note_large_update(&mut self) {
        self.large_updates += 1;
        self.small_updates = 0;
    }

    /// Take note of a write to `size` bytes at `address`, which the memory tracking may
    /// not know of. Returns `false` if there are no pieces to remember it for, so that
    /// all of the texture has to be loaded.
    pub(super) fn note_write(&self, address: u64, size: u64) -> bool {
        let Some(pages) = self.pages.as_ref() else {
            return false;
        };
        for segment in &pages.segments {
            let Some(handle) = &segment.handle else {
                continue;
            };
            let tracked_end = segment.address + segment.tracked_bytes() as u64;
            let start = address.max(segment.address);
            let end = address.saturating_add(size).min(tracked_end);
            if start < end {
                handle.force_dirty(start, end - start);
            }
        }
        true
    }

    /// Take note of an update that compared everything, and found `changed` blocks to
    /// differ. Starts tracking if this keeps happening for a few of them only.
    pub(super) fn note_full_compare(
        &mut self,
        physical_memory: &PhysicalMemory,
        range: &MultiRange,
        layout: &BlockLayout,
        changed: &ChangedBlocks,
    ) {
        self.large_updates = 0;
        if self.pages.is_some() {
            return;
        }
        if self.failures >= MAX_TRACKING_FAILURES {
            count(TrackingEvent::GivenUp);
            return;
        }
        let Some(mut segments) = DirtyPages::segments(range) else {
            count(TrackingEvent::Untrackable);
            return;
        };
        let size = range.total_size() as usize;
        let mut pieces: Vec<_> = changed
            .0
            .iter()
            .map(|block| block.index * layout.block_bytes() / PIECE_BYTES)
            .collect();
        pieces.dedup();
        if pieces.len() * PIECE_BYTES * 8 > size {
            count(TrackingEvent::ManyPieces);
            self.small_updates = 0;
            return;
        }
        self.small_updates += 1;
        if self.small_updates < SMALL_UPDATES_TO_TRACK {
            count(TrackingEvent::Waiting);
            return;
        }
        count(TrackingEvent::Started);
        for segment in &mut segments {
            let tracked = segment.tracked_bytes();
            segment.handle = (tracked != 0).then(|| {
                physical_memory.begin_granular_tracking(
                    segment.address,
                    tracked as u64,
                    ResourceKind::Texture,
                    RegionFlags::NONE,
                    None,
                    PIECE_BYTES as u64,
                )
            });
        }
        self.pages = Some(Box::new(DirtyPages {
            range: range.clone(),
            size,
            segments,
            updates_until_full: 0,
        }));
    }
}

#[cfg(test)]
mod tests {
    use super::{
        BlockLayout, ChangedBlocks, DirtyPages, DirtyParts, FULL_COMPARE_INTERVAL,
        LARGE_UPDATES_TO_SKIP, PIECE_BYTES, PartialUpdateTracker, SKIPPED_COMPARES,
        is_single_2d_image,
    };
    use crate::image::{FormatInfo, TextureInfo};
    use crate::memory::physical_memory::tests::make_test_physical_memory;
    use crate::memory::{PTE_UNMAPPED, PhysicalMemory, ResourceKind};
    use ryujinx_graphics_gal::{Format, Target};
    use ryujinx_memory::range::{MemoryRange, MultiRange};

    fn info(width: i32, height: i32, target: Target) -> TextureInfo {
        TextureInfo {
            width,
            height,
            depth_or_layers: 1,
            levels: 1,
            samples_in_x: 1,
            samples_in_y: 1,
            is_linear: false,
            gob_blocks_in_y: 16,
            gob_blocks_in_z: 1,
            gob_blocks_in_tile_x: 1,
            target,
            format_info: FormatInfo::new(Format::R11G11B10Float, 1, 1, 4, 3),
            ..TextureInfo::default()
        }
    }

    /// The surface that `s2_yoshi` updates in every frame.
    fn yoshi_layout() -> BlockLayout {
        BlockLayout::new(&info(1280, 720, Target::Texture2DArray)).expect("eligible")
    }

    #[test]
    fn single_layer_arrays_can_be_uploaded_in_parts() {
        let array = info(1280, 720, Target::Texture2DArray);
        assert!(is_single_2d_image(&array));
        assert_eq!(
            BlockLayout::new(&array),
            BlockLayout::new(&info(1280, 720, Target::Texture2D))
        );
        assert_eq!(yoshi_layout().total_bytes(), 60 * PIECE_BYTES, "3.75 MiB");

        let ineligible: [fn(&mut TextureInfo); 7] = [
            |info| info.depth_or_layers = 2,
            |info| info.levels = 2,
            |info| info.is_linear = true,
            |info| info.gob_blocks_in_z = 2,
            |info| info.gob_blocks_in_tile_x = 2,
            |info| info.format_info = FormatInfo::new(Format::Bc7Unorm, 4, 4, 16, 4),
            |info| info.format_info = FormatInfo::new(Format::D32Float, 1, 1, 4, 1),
        ];
        for (i, change) in ineligible.into_iter().enumerate() {
            let mut info = array;
            change(&mut info);
            assert_eq!(BlockLayout::new(&info), None, "case {i}");
        }
        assert!(BlockLayout::new(&info(64, 64, Target::Texture3D)).is_none());
    }

    #[test]
    fn small_changes_upload_only_the_gobs_around_them() {
        let layout = yoshi_layout();
        let mut current = vec![0u8; layout.total_bytes()];
        let mut new = current.clone();
        // 133 bytes in the first GOB, like the ones that `s2_yoshi` changes.
        new[211..344].fill(0x5A);

        let mut changed = ChangedBlocks::default();
        assert!(layout.update(&mut current, 0, &new, &mut changed));
        assert_eq!(current, new);
        let uploads = layout.uploads(&changed, &current);
        let [(layer, level, area, pixels)] = uploads.as_slice() else {
            panic!("one upload, not {}", uploads.len());
        };
        assert_eq!((*layer, *level), (0, 0));
        assert_eq!((area.x, area.y, area.width, area.height), (0, 0, 16, 8));
        assert_eq!(pixels.len(), 16 * 8 * 4);
        let changed_bytes = pixels.iter().map(|&byte| usize::from(byte == 0x5A));
        assert_eq!(changed_bytes.sum::<usize>(), 133);

        // The same content again is no change.
        let mut changed = ChangedBlocks::default();
        assert!(layout.update(&mut current, 0, &new, &mut changed));
        assert!(changed.is_empty());
    }

    #[test]
    fn uploads_of_a_piece_match_those_of_the_whole_texture() {
        let layout = yoshi_layout();
        let old: Vec<u8> = (0..layout.total_bytes()).map(|i| (i / 7) as u8).collect();
        let mut new = old.clone();
        // Two blocks that are close to each other, and one further away in piece 5.
        for offset in [5 * PIECE_BYTES + 100, 5 * PIECE_BYTES + 3 * 8192 + 5000] {
            new[offset] ^= 0xFF;
        }
        new[5 * PIECE_BYTES + 7 * 8192 + 8191] ^= 0xFF;

        let mut whole = old.clone();
        let mut whole_changed = ChangedBlocks::default();
        assert!(layout.update(&mut whole, 0, &new, &mut whole_changed));

        let piece = 5 * PIECE_BYTES..6 * PIECE_BYTES;
        let mut current = old;
        let mut changed = ChangedBlocks::default();
        assert!(layout.update(&mut current, piece.start, &new[piece], &mut changed));

        assert_eq!(current, new);
        assert_eq!(changed.0, whole_changed.0);
        assert_eq!(changed.0.len(), 3);
        let to_plain = |uploads: Vec<super::RegionUpload>| -> Vec<_> {
            uploads
                .into_iter()
                .map(|(_, _, r, pixels)| ((r.x, r.y, r.width, r.height), pixels))
                .collect()
        };
        let uploads = to_plain(layout.uploads(&changed, &current));
        assert_eq!(uploads, to_plain(layout.uploads(&whole_changed, &whole)));
        assert_eq!(uploads.len(), 1, "the gaps are small enough to merge them");
    }

    #[test]
    fn mostly_changed_textures_are_uploaded_as_a_whole() {
        let layout = yoshi_layout();
        let mut current = vec![0u8; layout.total_bytes()];
        let new = vec![1u8; layout.total_bytes()];
        assert!(!layout.update(&mut current, 0, &new, &mut ChangedBlocks::default()));
    }

    const ADDRESS: u64 = 0x1_0000;

    fn write(pm: &PhysicalMemory, offset: usize) {
        pm.write_tracked_resource_with_kind(ADDRESS + offset as u64, &[1; 4], ResourceKind::Buffer);
    }

    /// A tracker for the texture at `ADDRESS`, after enough small updates.
    fn tracker(pm: &PhysicalMemory, range: &MultiRange) -> PartialUpdateTracker {
        let layout = yoshi_layout();
        let mut tracker = PartialUpdateTracker::default();
        let mut current = vec![0u8; layout.total_bytes()];
        for value in 1..=2 {
            assert!(tracker.pages.is_none());
            let mut changed = ChangedBlocks::default();
            assert!(layout.update(&mut current, 0, &[value; 64], &mut changed));
            assert_eq!(tracker.take_dirty(range, false), DirtyParts::Everything);
            tracker.note_full_compare(pm, range, &layout, &changed);
        }
        assert!(tracker.pages.is_some());
        tracker
    }

    #[test]
    fn only_modified_pieces_are_compared_after_small_updates() {
        let size = yoshi_layout().total_bytes();
        let pm = make_test_physical_memory(0x50_0000);
        let range = MultiRange::single(ADDRESS, size as u64);
        let mut tracker = tracker(&pm, &range);

        // The flags are all set at first, so nothing is known yet.
        assert_eq!(tracker.take_dirty(&range, false), DirtyParts::Everything);
        assert_eq!(
            tracker.take_dirty(&range, false),
            DirtyParts::Pieces(Vec::new())
        );
        write(&pm, 211);
        write(&pm, 9 * PIECE_BYTES + 5);
        assert_eq!(
            tracker.take_dirty(&range, false),
            DirtyParts::Pieces(vec![(0, PIECE_BYTES), (9 * PIECE_BYTES, PIECE_BYTES)])
        );

        // A forced reload is not limited to them, and consumes the flags.
        write(&pm, 211);
        assert_eq!(tracker.take_dirty(&range, true), DirtyParts::Everything);
        assert_eq!(
            tracker.take_dirty(&range, false),
            DirtyParts::Pieces(Vec::new())
        );
    }

    #[test]
    fn textures_that_change_as_a_whole_are_rarely_compared() {
        let mut tracker = PartialUpdateTracker::default();
        for _ in 0..LARGE_UPDATES_TO_SKIP {
            assert!(!tracker.expects_large_update());
            tracker.note_large_update();
        }
        for _ in 0..2 {
            for _ in 0..SKIPPED_COMPARES {
                assert!(tracker.expects_large_update());
            }
            // Finds out whether that is still true.
            assert!(!tracker.expects_large_update());
            tracker.note_large_update();
        }
        for _ in 0..SKIPPED_COMPARES {
            assert!(tracker.expects_large_update());
        }
        assert!(!tracker.expects_large_update());
        let pm = make_test_physical_memory(0x1000);
        let range = MultiRange::single(0, 0x1000);
        tracker.note_full_compare(&pm, &range, &yoshi_layout(), &ChangedBlocks::default());
        assert!(!tracker.expects_large_update(), "it was a small one");
    }

    /// `s2_yoshi` updates a texture that is not contiguous in guest memory.
    #[test]
    fn pieces_of_scattered_textures_are_tracked() {
        let size = yoshi_layout().total_bytes() as u64;
        let pm = make_test_physical_memory(0x80_0000);
        let first = 0x1_8000; // One and a half pieces.
        let unmapped = 0x2_0000;
        let range = MultiRange::new(vec![
            MemoryRange::new(ADDRESS, first),
            MemoryRange::new(PTE_UNMAPPED, unmapped),
            MemoryRange::new(ADDRESS + 0x10_0000, size - first - unmapped),
        ]);
        let mut tracker = tracker(&pm, &range);
        assert_eq!(tracker.take_dirty(&range, false), DirtyParts::Everything);

        // The rest of the first segment and of the last one have no flags of their own.
        let piece = |index: usize, count: usize| (index * PIECE_BYTES, count * PIECE_BYTES);
        let last = size as usize / PIECE_BYTES - 1;
        let untracked = [piece(1, 1), piece(last, 1)];
        assert_eq!(
            tracker.take_dirty(&range, false),
            DirtyParts::Pieces(untracked.to_vec())
        );

        // The second segment begins at 3.5 pieces.
        write(&pm, 0x10_0000 + 6 * PIECE_BYTES);
        assert_eq!(
            tracker.take_dirty(&range, false),
            DirtyParts::Pieces(vec![untracked[0], piece(9, 2), untracked[1]])
        );
        assert!(tracker.note_write(ADDRESS + 5, 1));
        assert_eq!(
            tracker.take_dirty(&range, false),
            DirtyParts::Pieces(vec![piece(0, 2), untracked[1]])
        );

        // Nothing would be gained with segments of a page each.
        let page = |index: u64| MemoryRange::new(ADDRESS + index * 0x2000, 0x1000);
        let pages = MultiRange::new((0..0x100).map(page).collect());
        assert!(DirtyPages::segments(&pages).is_none());
    }

    /// DMA and inline uploads tell which bytes they wrote.
    #[test]
    fn announced_writes_are_limited_to_the_pieces_they_touch() {
        let size = yoshi_layout().total_bytes();
        let pm = make_test_physical_memory(0x50_0000);
        let range = MultiRange::single(ADDRESS, size as u64);
        assert!(!PartialUpdateTracker::default().note_write(ADDRESS, 4));

        let mut tracker = tracker(&pm, &range);
        assert_eq!(tracker.take_dirty(&range, false), DirtyParts::Everything);
        let mut dirty_after = |address: u64, bytes: usize| {
            assert!(tracker.note_write(address, bytes as u64));
            tracker.take_dirty(&range, false)
        };
        let piece = |index: usize| (index * PIECE_BYTES, PIECE_BYTES);
        assert_eq!(
            dirty_after(ADDRESS + 211, 130),
            DirtyParts::Pieces(vec![piece(0)])
        );
        // Writes may begin before the texture, or end after it.
        assert_eq!(
            dirty_after(ADDRESS - 0x1000, 0x1001),
            DirtyParts::Pieces(vec![piece(0)])
        );
        let last = size / PIECE_BYTES - 1;
        assert_eq!(size % PIECE_BYTES, 0);
        assert_eq!(
            dirty_after(ADDRESS + size as u64 - 1, 0x1000),
            DirtyParts::Pieces(vec![piece(last)])
        );
        assert_eq!(
            dirty_after(ADDRESS + size as u64, 0x1000),
            DirtyParts::Pieces(Vec::new())
        );
        assert_eq!(dirty_after(ADDRESS, size), DirtyParts::Everything);
    }

    #[test]
    fn everything_is_compared_from_time_to_time() {
        let size = yoshi_layout().total_bytes();
        let pm = make_test_physical_memory(0x50_0000);
        let range = MultiRange::single(ADDRESS, size as u64);
        let mut tracker = tracker(&pm, &range);
        assert_eq!(tracker.take_dirty(&range, false), DirtyParts::Everything);
        for _ in 0..FULL_COMPARE_INTERVAL {
            assert_ne!(tracker.take_dirty(&range, false), DirtyParts::Everything);
        }
        assert_eq!(tracker.take_dirty(&range, false), DirtyParts::Everything);
    }

    #[test]
    fn tracking_ends_when_large_parts_change_or_the_texture_moves() {
        let size = yoshi_layout().total_bytes();
        let pm = make_test_physical_memory(0x50_0000);
        let range = MultiRange::single(ADDRESS, size as u64);

        let mut moved = tracker(&pm, &range);
        let other = MultiRange::single(ADDRESS + 0x1000, size as u64);
        assert_eq!(moved.take_dirty(&other, false), DirtyParts::Everything);
        assert!(moved.pages.is_none());

        let mut tracker = tracker(&pm, &range);
        assert_eq!(tracker.take_dirty(&range, false), DirtyParts::Everything);
        for piece in 0..16 {
            write(&pm, piece * PIECE_BYTES);
        }
        assert_eq!(tracker.take_dirty(&range, false), DirtyParts::Everything);
        assert!(tracker.pages.is_none());
        assert_eq!(tracker.failures, 1);
    }

    #[test]
    fn memory_past_the_last_whole_piece_is_always_compared() {
        let info = info(1280, 700, Target::Texture2D);
        let layout = BlockLayout::new(&info).expect("eligible");
        let pm = make_test_physical_memory(0x50_0000);
        let size = layout.total_bytes() + 0x1000;
        let range = MultiRange::single(ADDRESS, size as u64);
        let mut tracker = tracker(&pm, &range);
        assert_eq!(tracker.take_dirty(&range, false), DirtyParts::Everything);
        let tail = size / PIECE_BYTES * PIECE_BYTES;
        assert_eq!(
            tracker.take_dirty(&range, false),
            DirtyParts::Pieces(vec![(tail, size - tail)])
        );
    }
}
