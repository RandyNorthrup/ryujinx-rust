// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The `SurfaceFlinger` buffer queue -- the producer/consumer ring the guest's
//! compositor uses to hand rendered frames to the display.
//!
//! A fixed set of *slots* cycle through four states: a producer `dequeue`s a
//! free slot, renders into it, and `queue`s it; the consumer `acquire`s the
//! oldest queued slot, scans it out, and `release`s it back to free. Mirrors
//! the Android-derived `BufferQueue` used by C#
//! `Ryujinx.HLE.HOS.Services.SurfaceFlinger`.

use std::collections::VecDeque;

use crate::sf::event::ServiceEvent;

/// Maximum number of buffer slots (matches the Android/NVN limit).
pub const MAX_BUFFER_SLOTS: usize = 64;

/// The lifecycle state of a buffer slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BufferState {
    /// Owned by the queue, available to be dequeued.
    #[default]
    Free,
    /// Owned by the producer (being rendered into).
    Dequeued,
    /// Filled and waiting to be displayed.
    Queued,
    /// Owned by the consumer (being scanned out).
    Acquired,
}

/// One `NvFence` of a queued buffer's `AndroidFence`: a GPU syncpoint id and
/// the threshold value the fence signals at. Mirrors C#
/// `Ryujinx.HLE.HOS.Services.Nv.Types.NvFence` (`{ u32 Id; u32 Value }`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NvFence {
    /// The syncpoint id; `u32::MAX` (`NvFence.InvalidSyncPointId`) marks an
    /// invalid/no-op fence.
    pub id: u32,
    /// The syncpoint threshold the fence signals at.
    pub value: u32,
}

impl NvFence {
    /// C# `NvFence.InvalidSyncPointId` -- the `NoFence` sentinel id.
    pub const INVALID_SYNCPOINT_ID: u32 = u32::MAX;

    /// C# `NvFence.IsValid()`: an id other than the invalid sentinel.
    #[must_use]
    pub const fn is_valid(self) -> bool {
        self.id != Self::INVALID_SYNCPOINT_ID
    }
}

/// The `AndroidFence` a producer attaches to a queued buffer: up to four
/// [`NvFence`]s the consumer must observe before scanning the buffer out.
/// Mirrors C# `AndroidFence` (`FenceCount` + `NvFence[4]`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SlotFence {
    /// `AndroidFence.FenceCount` (0..=4).
    pub count: u32,
    /// `AndroidFence.NvFences`.
    pub fences: [NvFence; 4],
}

impl SlotFence {
    /// The fence the consumer gates on -- C# `AndroidFence.RegisterCallback`
    /// reads `NvFences[FenceCount - 1]` (the **last** fence); `None` when the
    /// fence carries no entries (`FenceCount == 0`).
    #[must_use]
    pub fn last(&self) -> Option<NvFence> {
        let count = (self.count as usize).min(4);
        count.checked_sub(1).map(|i| self.fences[i])
    }
}

/// Parsed geometry and backing-memory metadata from a preallocated
/// `AndroidStrongPointer<GraphicBuffer>`.
///
/// Decodes `GraphicBufferHeader`, `NvGraphicBuffer`, and `Surfaces[0]`,
/// mirroring C# `SurfaceFlinger.PostFrameBuffer`'s reads off
/// `item.GraphicBuffer.Object`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GraphicBufferInfo {
    /// `GraphicBufferHeader.Width` (pixels).
    pub width: i32,
    /// `GraphicBufferHeader.Height` (pixels).
    pub height: i32,
    /// `GraphicBufferHeader.Stride` (pixels).
    pub stride: i32,
    /// `NvGraphicBuffer.NvMapId` (offset `0x38` in the strong pointer).
    pub nvmap_id: u32,
    /// `Surfaces[0].ColorFormat` (`u64` at offset `0x70`).
    pub color_format: u64,
    /// `Surfaces[0].Layout` (offset `0x78`).
    pub layout: i32,
    /// `Surfaces[0].Pitch` (offset `0x7C`).
    pub pitch: i32,
    /// `Surfaces[0].NvMapHandle` (offset `0x80`).
    pub surface_nvmap_handle: u32,
    /// `Surfaces[0].Offset` (offset `0x84`).
    pub surface_offset: u64,
    /// `Surfaces[0].BlockHeightLog2` (offset `0x8C`, clamped to `0..=5`).
    pub block_height_log2: u32,
}

impl GraphicBufferInfo {
    /// Parse from a flattened `AndroidStrongPointer<GraphicBuffer>` byte slice.
    /// Returns `None` if null (`hasObject == 0`) or truncated before `Surfaces[0]`.
    #[must_use]
    pub fn parse(buffer: &[u8]) -> Option<Self> {
        let i32_at = |off: usize| -> Option<i32> {
            Some(i32::from_le_bytes(
                buffer.get(off..off + 4)?.try_into().ok()?,
            ))
        };
        let u32_at = |off: usize| -> Option<u32> {
            Some(u32::from_le_bytes(
                buffer.get(off..off + 4)?.try_into().ok()?,
            ))
        };
        let u64_at = |off: usize| -> Option<u64> {
            Some(u64::from_le_bytes(
                buffer.get(off..off + 8)?.try_into().ok()?,
            ))
        };
        if i32_at(0)? == 0 {
            return None;
        }
        // Strong pointer layout: hasObject(4) + flattenedSize(8) +
        // GraphicBufferHeader(0x28 @ 0x0C) + NvGraphicBuffer(@ 0x34), with
        // Surfaces[0] at 0x34 + 0x34 = 0x68 and BlockHeightLog2 at 0x68 + 0x24 = 0x8C.
        let width = i32_at(0x10)?;
        let height = i32_at(0x14)?;
        let stride = i32_at(0x18)?;
        if buffer.len() < 0x90 {
            return None;
        }
        let nvmap_id = u32_at(0x38)?;
        let color_format = u64_at(0x70)?;
        let layout = i32_at(0x78)?;
        let pitch = i32_at(0x7C)?;
        let surface_nvmap_handle = u32_at(0x80)?;
        let surface_offset = u64::from(u32_at(0x84)?);
        let block_height_log2 = u32_at(0x8C)?.min(5);
        Some(Self {
            width,
            height,
            stride,
            nvmap_id,
            color_format,
            layout,
            pitch,
            surface_nvmap_handle,
            surface_offset,
            block_height_log2,
        })
    }

    /// `GOB` blocks in Y (`1 << block_height_log2`).
    #[must_use]
    pub const fn gob_blocks_in_y(self) -> i32 {
        1i32 << self.block_height_log2
    }
}

/// Crop, transform, swap-interval, and fence metadata attached to a slot at
/// `QueueBuffer` time (parsed from `QueueBufferInput`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct QueueBufferMetadata {
    /// Crop left edge (`Rect.Left`).
    pub crop_left: i32,
    /// Crop top edge (`Rect.Top`).
    pub crop_top: i32,
    /// Crop right edge (`Rect.Right`).
    pub crop_right: i32,
    /// Crop bottom edge (`Rect.Bottom`).
    pub crop_bottom: i32,
    /// `NativeWindowTransform` bitmask (`1` = `FlipX`, `2` = `FlipY`).
    pub transform: u32,
    /// Requested swap interval (vsync cadence).
    pub swap_interval: i32,
    /// Attached `AndroidFence`.
    pub fence: SlotFence,
}

impl QueueBufferMetadata {
    /// Whether `NativeWindowTransform::FlipX` (`0x1`) is set.
    #[must_use]
    pub const fn flip_x(self) -> bool {
        (self.transform & 0x1) != 0
    }

    /// Whether `NativeWindowTransform::FlipY` (`0x2`) is set.
    #[must_use]
    pub const fn flip_y(self) -> bool {
        (self.transform & 0x2) != 0
    }
}

/// One buffer slot.
#[derive(Debug, Clone, Copy, Default)]
struct Slot {
    state: BufferState,
    /// Frame number assigned when queued (ordering / latency tracking).
    frame_number: u64,
    /// Whether the producer registered a preallocated `GraphicBuffer` here
    /// (`SetPreallocatedBuffer`). Once any slot is preallocated, only
    /// preallocated slots are dequeuable -- mirroring C#'s
    /// `OverrideMaxBufferCount = GetPreallocatedBufferCountLocked()`.
    preallocated: bool,
    /// Parsed `GraphicBuffer` geometry + `nvmap` backing (from `SetPreallocatedBuffer`).
    buffer_info: Option<GraphicBufferInfo>,
    /// The `QueueBufferInput` metadata (crop, transform, swap interval, fence)
    /// attached at `QueueBuffer` time.
    queue_meta: QueueBufferMetadata,
}

/// Errors a buffer-queue operation can report.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum BufferQueueError {
    /// No free slot is available to dequeue.
    #[error("no free buffer slot available")]
    NoFreeSlot,
    /// The slot index is out of range.
    #[error("buffer slot index out of range")]
    BadSlot,
    /// The slot is not in the state the operation requires.
    #[error("buffer slot is in the wrong state for this operation")]
    WrongState,
    /// The slot has been queued again since the frame the operation refers to.
    #[error("buffer slot holds a newer frame")]
    StaleFrame,
    /// No queued buffer is available to acquire.
    #[error("no queued buffer to acquire")]
    Empty,
}

/// A `SurfaceFlinger` buffer queue with `slot_count` slots.
#[derive(Debug)]
pub struct BufferQueue {
    slots: Vec<Slot>,
    /// Queued slot indices, oldest first (FIFO display order).
    queued: VecDeque<usize>,
    frame_counter: u64,
    /// The flattened `AndroidStrongPointer<GraphicBuffer>` the producer
    /// registered per slot via `SetPreallocatedBuffer`, echoed back by
    /// `RequestBuffer`. Empty for a slot with no buffer set.
    graphic_buffers: Vec<Vec<u8>>,
    /// `BufferQueueCore.DefaultWidth`: starts at 1; `SetPreallocatedBuffer`
    /// overwrites it from the registered buffer's header (the C# note calls
    /// this out as Nintendo behavior -- the producer, not the consumer,
    /// controls the defaults).
    pub default_width: i32,
    /// `BufferQueueCore.DefaultHeight`, as `default_width`.
    pub default_height: i32,
    /// `BufferQueueCore.DefaultBufferFormat` (`PixelFormat`, `Rgba8888` = 1),
    /// also overwritten from a preallocated buffer's header.
    pub default_format: u32,
    /// `BufferQueueCore.OverrideMaxBufferCount` (0 = unset).
    override_max_buffer_count: usize,
    /// `BufferQueueCore.WaitBufferFreeEvent`: the producer waits on it for a
    /// free slot.
    free_event: ServiceEvent,
}

impl BufferQueue {
    /// Create a queue with `slot_count` slots (clamped to [`MAX_BUFFER_SLOTS`]).
    #[must_use]
    pub fn new(slot_count: usize) -> Self {
        let count = slot_count.clamp(1, MAX_BUFFER_SLOTS);
        Self {
            slots: vec![Slot::default(); count],
            queued: VecDeque::new(),
            frame_counter: 0,
            graphic_buffers: vec![Vec::new(); count],
            default_width: 1,
            default_height: 1,
            default_format: 1, // PixelFormat.Rgba8888
            override_max_buffer_count: 0,
            free_event: ServiceEvent::new(),
        }
    }

    /// The event the producer waits on for a free slot. Signal and clear it only
    /// while holding the lock that guards this queue: clearing it after a
    /// concurrent release loses that release's wakeup.
    #[must_use]
    pub const fn free_event(&self) -> &ServiceEvent {
        &self.free_event
    }

    /// The number of slots.
    #[must_use]
    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    /// The number of buffers currently waiting to be displayed.
    #[must_use]
    pub fn queued_count(&self) -> usize {
        self.queued.len()
    }

    /// C# `BufferQueueCore.GetMaxBufferCountLocked(async: true)`: the
    /// preallocated-buffer count when set (`OverrideMaxBufferCount`), else
    /// `DefaultMaxBufferCount` (2; the min-max is 0 because `UseAsyncBuffer`
    /// stays false) extended past any queued/dequeued slot.
    #[must_use]
    pub fn max_buffer_count(&self) -> usize {
        if self.override_max_buffer_count != 0 {
            return self.override_max_buffer_count;
        }
        let preallocated = self.slots.iter().filter(|s| s.preallocated).count();
        if preallocated != 0 {
            return preallocated;
        }
        let mut max = 2;
        for (i, slot) in self.slots.iter().enumerate().skip(max) {
            if matches!(slot.state, BufferState::Queued | BufferState::Dequeued) {
                max = i + 1;
            }
        }
        max
    }

    /// Producer: override maximum buffer slot count (`SetBufferCount`).
    ///
    /// # Errors
    ///
    /// [`BufferQueueError::BadSlot`] if `count` exceeds slot count, or
    /// [`BufferQueueError::WrongState`] if any slot is currently dequeued.
    pub fn set_buffer_count(&mut self, count: usize) -> Result<(), BufferQueueError> {
        if count > self.slots.len() {
            return Err(BufferQueueError::BadSlot);
        }
        if self.slots.iter().any(|s| s.state == BufferState::Dequeued) {
            return Err(BufferQueueError::WrongState);
        }
        if count == 0 {
            self.override_max_buffer_count = 0;
            return Ok(());
        }
        let preallocated = self.slots.iter().filter(|s| s.preallocated).count();
        if preallocated == 0 {
            self.free_all_buffers();
        } else if preallocated < count {
            return Ok(());
        }
        self.override_max_buffer_count = count;
        Ok(())
    }

    /// Producer: attach an externally allocated `GraphicBuffer` strong pointer
    /// into a free slot and mark it `Dequeued` (`AttachBuffer`).
    ///
    /// # Errors
    ///
    /// [`BufferQueueError::NoFreeSlot`] if no free slot exists.
    pub fn attach_buffer(&mut self, buffer: &[u8]) -> Result<usize, BufferQueueError> {
        let index = self
            .slots
            .iter()
            .enumerate()
            .position(|(i, s)| s.state == BufferState::Free && self.graphic_buffers[i].is_empty())
            .or_else(|| self.slots.iter().position(|s| s.state == BufferState::Free))
            .ok_or(BufferQueueError::NoFreeSlot)?;
        self.set_preallocated(index, buffer)?;
        self.slots[index].state = BufferState::Dequeued;
        Ok(index)
    }

    /// Producer: detach a dequeued buffer slot (`DetachBuffer`).
    ///
    /// # Errors
    ///
    /// [`BufferQueueError::BadSlot`] / [`BufferQueueError::WrongState`].
    pub fn detach_buffer(&mut self, index: usize) -> Result<(), BufferQueueError> {
        let slot = self.slots.get_mut(index).ok_or(BufferQueueError::BadSlot)?;
        if slot.state != BufferState::Dequeued {
            return Err(BufferQueueError::WrongState);
        }
        *slot = Slot::default();
        self.graphic_buffers[index].clear();
        Ok(())
    }

    /// Producer: detach the oldest free slot carrying a `GraphicBuffer`
    /// (`DetachNextBuffer`), returning its strong pointer bytes.
    ///
    /// # Errors
    ///
    /// [`BufferQueueError::NoFreeSlot`] if no populated free slot exists.
    pub fn detach_next_buffer(&mut self) -> Result<Vec<u8>, BufferQueueError> {
        let next = self
            .slots
            .iter()
            .enumerate()
            .filter(|(i, s)| s.state == BufferState::Free && !self.graphic_buffers[*i].is_empty())
            .min_by_key(|(_, s)| s.frame_number)
            .map(|(i, _)| i)
            .ok_or(BufferQueueError::NoFreeSlot)?;
        self.slots[next] = Slot::default();
        Ok(std::mem::take(&mut self.graphic_buffers[next]))
    }

    /// Release all slots and clear pending queued buffers (on `Disconnect` or
    /// `SetBufferCount`).
    pub fn free_all_buffers(&mut self) {
        self.queued.clear();
        for slot in &mut self.slots {
            *slot = Slot::default();
        }
        for buf in &mut self.graphic_buffers {
            buf.clear();
        }
    }

    /// The state of slot `index`.
    #[must_use]
    pub fn state(&self, index: usize) -> Option<BufferState> {
        self.slots.get(index).map(|s| s.state)
    }

    /// Whether at least one slot can currently be dequeued without blocking.
    #[must_use]
    pub fn has_free_slot(&self) -> bool {
        let gated = self.slots.iter().any(|s| s.preallocated);
        self.slots
            .iter()
            .any(|s| s.state == BufferState::Free && (!gated || s.preallocated))
    }

    /// Producer: take ownership of a free slot to render into. Returns the slot
    /// index. Mirrors `DequeueBuffer`.
    ///
    /// # Errors
    ///
    /// [`BufferQueueError::NoFreeSlot`] if every slot is in use.
    pub fn dequeue(&mut self) -> Result<usize, BufferQueueError> {
        // Once the producer has preallocated buffers, the dequeuable set is
        // limited to those slots; otherwise any free slot is dequeuable.
        // Pick the free slot with the smallest `frame_number` (oldest / LRU,
        // breaking ties by lowest slot index), matching C#
        // `BufferQueueProducer.WaitForFreeSlotThenRelock` so multi-buffered
        // NVN swapchains rotate across slots instead of re-acquiring a slot
        // whose post-present fence has not yet been flushed.
        let gated = self.slots.iter().any(|s| s.preallocated);
        let index = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.state == BufferState::Free && (!gated || s.preallocated))
            .min_by_key(|(i, s)| (s.frame_number, *i))
            .map(|(i, _)| i)
            .ok_or(BufferQueueError::NoFreeSlot)?;
        self.slots[index].state = BufferState::Dequeued;
        Ok(index)
    }

    /// Producer: register a preallocated `GraphicBuffer` into `index`, returning
    /// the slot to the free pool. Mirrors `BufferQueueProducer.SetPreallocatedBuffer`
    /// (we do not retain the `GraphicBuffer` itself -- there is no GPU to bind it
    /// to -- only the slot's free + preallocated state the producer cycles).
    ///
    /// # Errors
    ///
    /// [`BufferQueueError::BadSlot`] if `index` is out of range.
    pub fn set_preallocated(
        &mut self,
        index: usize,
        buffer: &[u8],
    ) -> Result<(), BufferQueueError> {
        if index >= self.slots.len() {
            return Err(BufferQueueError::BadSlot);
        }
        if self.slots[index].state == BufferState::Queued {
            self.queued.retain(|&s| s != index);
        }
        self.slots[index].state = BufferState::Free;
        self.slots[index].frame_number = 0;
        self.slots[index].preallocated = true;
        let mut stored = buffer.to_vec();
        // C# `SetPreallocatedBuffer` masks the NvGraphicBuffer usage with the
        // consumer usage bits (0), so the buffer later echoed by RequestBuffer
        // carries a zeroed usage word. Strong-pointer layout: hasObject(4) +
        // flattened size(8) + GraphicBufferHeader(0x28) + NvGraphicBuffer, whose
        // Usage sits at +0x18 -> absolute offset 0x4C.
        if let Some(usage) = stored.get_mut(0x4C..0x50) {
            usage.fill(0);
        }
        // C# `SetPreallocatedBuffer`: a non-null buffer overwrites the queue's
        // default geometry/format from its `GraphicBufferHeader` ("Nintendo set
        // the default width, height and format from the GraphicBuffer"). The
        // strong pointer is [hasObject i32][flattened size i64][header: magic,
        // width, height, stride, format, ...].
        let word = |offset: usize| {
            buffer
                .get(offset..offset + 4)
                .map_or(0, |b| i32::from_le_bytes(b.try_into().unwrap_or([0; 4])))
        };
        if word(0) != 0 && buffer.len() >= 32 {
            self.default_width = word(16);
            self.default_height = word(20);
            self.default_format = u32::from_ne_bytes(word(28).to_ne_bytes());
        }
        self.slots[index].buffer_info = GraphicBufferInfo::parse(buffer);
        self.graphic_buffers[index] = stored;
        Ok(())
    }

    /// Parsed [`GraphicBufferInfo`] for slot `index`, if a full
    /// `NvGraphicBuffer` was registered via `SetPreallocatedBuffer`.
    #[must_use]
    pub fn graphic_buffer_info(&self, index: usize) -> Option<GraphicBufferInfo> {
        self.slots.get(index).and_then(|s| s.buffer_info)
    }

    /// The flattened `GraphicBuffer` strong pointer registered at `index` (empty
    /// if the slot has no preallocated buffer), for `RequestBuffer` to echo back.
    #[must_use]
    pub fn graphic_buffer(&self, index: usize) -> &[u8] {
        self.graphic_buffers.get(index).map_or(&[], Vec::as_slice)
    }

    /// Producer: submit a dequeued slot for display with no fence attached
    /// (the [`queue_with_fence`](Self::queue_with_fence) `FenceCount == 0`
    /// case). Mirrors `QueueBuffer`.
    ///
    /// # Errors
    ///
    /// [`BufferQueueError::BadSlot`] / [`BufferQueueError::WrongState`].
    pub fn queue(&mut self, index: usize) -> Result<(), BufferQueueError> {
        self.queue_with_fence(index, SlotFence::default())
    }

    /// Producer: submit a dequeued slot for display, recording the
    /// `AndroidFence` from `QueueBufferInput` on the slot. Mirrors `QueueBuffer`.
    ///
    /// # Errors
    ///
    /// [`BufferQueueError::BadSlot`] / [`BufferQueueError::WrongState`].
    pub fn queue_with_fence(
        &mut self,
        index: usize,
        fence: SlotFence,
    ) -> Result<(), BufferQueueError> {
        self.queue_with_metadata(
            index,
            QueueBufferMetadata {
                fence,
                ..QueueBufferMetadata::default()
            },
        )
    }

    /// Producer: submit a dequeued slot for display with its full parsed
    /// `QueueBufferInput` metadata (crop, transform, swap interval, fence).
    ///
    /// # Errors
    ///
    /// [`BufferQueueError::BadSlot`] / [`BufferQueueError::WrongState`].
    pub fn queue_with_metadata(
        &mut self,
        index: usize,
        metadata: QueueBufferMetadata,
    ) -> Result<(), BufferQueueError> {
        let slot = self.slots.get_mut(index).ok_or(BufferQueueError::BadSlot)?;
        if slot.state != BufferState::Dequeued {
            return Err(BufferQueueError::WrongState);
        }
        self.frame_counter += 1;
        slot.frame_number = self.frame_counter;
        slot.state = BufferState::Queued;
        slot.queue_meta = metadata;
        self.queued.push_back(index);
        Ok(())
    }

    /// The `AndroidFence` recorded when slot `index` was queued (the default
    /// no-fence for an out-of-range index).
    #[must_use]
    pub fn fence(&self, index: usize) -> SlotFence {
        self.slots
            .get(index)
            .map_or_else(SlotFence::default, |s| s.queue_meta.fence)
    }

    /// Full [`QueueBufferMetadata`] recorded when slot `index` was queued.
    #[must_use]
    pub fn queue_metadata(&self, index: usize) -> QueueBufferMetadata {
        self.slots
            .get(index)
            .map_or_else(QueueBufferMetadata::default, |s| s.queue_meta)
    }

    /// Producer: return a dequeued slot without displaying it. Mirrors
    /// `CancelBuffer`.
    ///
    /// # Errors
    ///
    /// [`BufferQueueError::BadSlot`] / [`BufferQueueError::WrongState`].
    pub fn cancel(&mut self, index: usize) -> Result<(), BufferQueueError> {
        let slot = self.slots.get_mut(index).ok_or(BufferQueueError::BadSlot)?;
        if slot.state != BufferState::Dequeued {
            return Err(BufferQueueError::WrongState);
        }
        slot.state = BufferState::Free;
        Ok(())
    }

    /// Consumer: take the oldest queued slot to scan out. Returns the slot index
    /// and its frame number. Mirrors `AcquireBuffer`.
    ///
    /// # Errors
    ///
    /// [`BufferQueueError::Empty`] if no buffer is queued.
    pub fn acquire(&mut self) -> Result<(usize, u64), BufferQueueError> {
        let index = self.queued.pop_front().ok_or(BufferQueueError::Empty)?;
        self.slots[index].state = BufferState::Acquired;
        Ok((index, self.slots[index].frame_number))
    }

    /// Consumer: return the slot that [`acquire`](Self::acquire) handed out for
    /// `frame_number` to the free pool. Mirrors `ReleaseBuffer`.
    ///
    /// # Errors
    ///
    /// [`BufferQueueError::BadSlot`] / [`BufferQueueError::WrongState`], or
    /// [`BufferQueueError::StaleFrame`] if the producer freed the slot meanwhile
    /// and it holds another frame by now.
    pub fn release(&mut self, index: usize, frame_number: u64) -> Result<(), BufferQueueError> {
        let slot = self.slots.get_mut(index).ok_or(BufferQueueError::BadSlot)?;
        if slot.state != BufferState::Acquired {
            return Err(BufferQueueError::WrongState);
        }
        if slot.frame_number != frame_number {
            return Err(BufferQueueError::StaleFrame);
        }
        slot.state = BufferState::Free;
        Ok(())
    }

    /// Null-compositor scan-out: acquire and immediately release every queued
    /// buffer, returning them all to the free pool, and report how many were
    /// freed. With no display to present to, this stands in for the consumer the
    /// real `SurfaceFlinger` runs each vsync -- without it, queued buffers are
    /// never recycled and the producer blocks forever waiting for a free slot.
    pub fn present_all(&mut self) -> usize {
        let mut freed = 0;
        while let Ok((index, frame_number)) = self.acquire() {
            if self.release(index, frame_number).is_ok() {
                freed += 1;
            }
        }
        freed
    }
}

#[cfg(test)]
mod tests {
    use super::{BufferQueue, BufferQueueError, BufferState};

    #[test]
    fn full_producer_consumer_cycle() {
        let mut q = BufferQueue::new(3);
        assert_eq!(q.slot_count(), 3);

        let slot = q.dequeue().expect("dequeue");
        assert_eq!(q.state(slot), Some(BufferState::Dequeued));
        q.queue(slot).expect("queue");
        assert_eq!(q.state(slot), Some(BufferState::Queued));
        assert_eq!(q.queued_count(), 1);

        let (acquired, frame) = q.acquire().expect("acquire");
        assert_eq!(acquired, slot);
        assert_eq!(frame, 1);
        assert_eq!(q.state(slot), Some(BufferState::Acquired));

        q.release(slot, frame).expect("release");
        assert_eq!(q.state(slot), Some(BufferState::Free));
        assert_eq!(q.acquire(), Err(BufferQueueError::Empty));
    }

    #[test]
    fn buffers_are_displayed_in_fifo_order() {
        let mut q = BufferQueue::new(4);
        let a = q.dequeue().unwrap();
        q.queue(a).unwrap();
        let b = q.dequeue().unwrap();
        q.queue(b).unwrap();

        assert_eq!(q.acquire().unwrap().0, a, "oldest queued first");
        assert_eq!(q.acquire().unwrap().0, b);
    }

    #[test]
    fn exhausting_slots_reports_no_free_slot() {
        let mut q = BufferQueue::new(2);
        let _ = q.dequeue().unwrap();
        let _ = q.dequeue().unwrap();
        assert_eq!(q.dequeue(), Err(BufferQueueError::NoFreeSlot));
    }

    #[test]
    fn present_all_recycles_queued_buffers() {
        let mut q = BufferQueue::new(3);
        let a = q.dequeue().unwrap();
        q.queue(a).unwrap();
        let b = q.dequeue().unwrap();
        q.queue(b).unwrap();
        assert_eq!(q.queued_count(), 2);

        // The null compositor scans out both queued frames, freeing the slots.
        assert_eq!(q.present_all(), 2);
        assert_eq!(q.queued_count(), 0);
        assert_eq!(q.state(a), Some(BufferState::Free));
        assert_eq!(q.state(b), Some(BufferState::Free));
        // With nothing queued there is nothing to present.
        assert_eq!(q.present_all(), 0);
    }

    #[test]
    fn preallocation_gates_dequeue_to_registered_slots() {
        let mut q = BufferQueue::new(4);
        q.set_preallocated(1, &[]).unwrap();
        q.set_preallocated(2, &[]).unwrap();
        // Only the two preallocated slots are dequeuable, in index order.
        assert_eq!(q.dequeue().unwrap(), 1);
        assert_eq!(q.dequeue().unwrap(), 2);
        assert_eq!(q.dequeue(), Err(BufferQueueError::NoFreeSlot));
    }

    #[test]
    fn cancel_returns_a_slot_to_free() {
        let mut q = BufferQueue::new(2);
        let slot = q.dequeue().unwrap();
        q.cancel(slot).expect("cancel");
        assert_eq!(q.state(slot), Some(BufferState::Free));
        // Cannot queue a slot that is not dequeued.
        assert_eq!(q.queue(slot), Err(BufferQueueError::WrongState));
    }

    #[test]
    fn dequeue_rotates_free_slots_by_oldest_frame_number() {
        let mut q = BufferQueue::new(3);
        for slot in 0..3 {
            q.set_preallocated(slot, &[]).unwrap();
        }
        // Even when the compositor immediately acquires & releases each queued
        // frame, DequeueBuffer must cycle through the oldest-used slot
        // (0 -> 1 -> 2 -> 0 -> 1 -> 2), matching Android SurfaceFlinger /
        // Horizon BufferQueueProducer.WaitForFreeSlotThenRelock.
        let mut acquired_order = Vec::new();
        for _ in 0..6 {
            let slot = q.dequeue().unwrap();
            acquired_order.push(slot);
            q.queue(slot).unwrap();
            let (acq, frame) = q.acquire().unwrap();
            assert_eq!(acq, slot);
            q.release(slot, frame).unwrap();
        }
        assert_eq!(acquired_order, vec![0, 1, 2, 0, 1, 2]);
    }

    #[test]
    fn release_ignores_a_frame_the_slot_no_longer_holds() {
        let mut q = BufferQueue::new(1);
        let present = |q: &mut BufferQueue| {
            let slot = q.dequeue().unwrap();
            q.queue(slot).unwrap();
            q.acquire().unwrap()
        };
        let (slot, old) = present(&mut q);
        // The producer reconnects while the consumer still holds the frame.
        q.free_all_buffers();
        assert_eq!(q.release(slot, old), Err(BufferQueueError::WrongState));

        let (same_slot, new) = present(&mut q);
        assert_eq!(same_slot, slot);
        assert_eq!(q.release(slot, old), Err(BufferQueueError::StaleFrame));
        assert_eq!(q.state(slot), Some(BufferState::Acquired));
        q.release(slot, new).expect("current frame");
        assert_eq!(q.state(slot), Some(BufferState::Free));
    }
}
