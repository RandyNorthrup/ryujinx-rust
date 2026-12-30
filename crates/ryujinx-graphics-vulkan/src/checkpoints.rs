// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Opt-in GPU progress markers that tell which command a hung or lost device was executing.
//!
//! With `RYUJINX_GPU_CHECKPOINTS=1`, a marker is recorded before every draw, dispatch,
//! copy, clear, and barrier. Outside render passes, each marker is also written via
//! `vkCmdUpdateBuffer` to a persistently mapped 16-byte `HOST_VISIBLE | HOST_COHERENT`
//! `VkBuffer` so a 5-second timeout warning can report the exact last GPU-reached
//! checkpoint and recent submitted ring entries without touching `VK_NV_device_diagnostic_checkpoints`.
//! On NVIDIA GPUs that support `VK_NV_device_diagnostic_checkpoints`, the extension is
//! also enabled and queried on `VK_ERROR_DEVICE_LOST`.
//!
//! Without the variable the extension is not enabled and nothing is recorded.

use std::ffi::{OsStr, c_void};
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use ash::vk;
use parking_lot::Mutex;

/// Size in bytes of the persistently mapped `HOST_VISIBLE | HOST_COHERENT` progress `VkBuffer`.
const PROGRESS_BUFFER_LEN: usize = 16;
const PROGRESS_BUFFER_BYTES: vk::DeviceSize = 16;

/// Number of recent submitted [`Checkpoint`] entries retained for live timeout diagnostics.
const CHECKPOINT_RING_LEN: usize = 256;

/// Environment variable that turns checkpoints on, unless it is empty or `0`.
pub const ENV_VAR: &str = "RYUJINX_GPU_CHECKPOINTS";

/// Whether `value` of [`ENV_VAR`] asks for checkpoints.
///
/// Markers do not fit into the pointers of 32-bit hosts, which never get any.
pub fn is_requested(value: Option<&OsStr>) -> bool {
    size_of::<usize>() >= size_of::<u64>()
        && value.is_some_and(|value| !value.is_empty() && value != "0")
}

/// What the commands after a checkpoint do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum CheckpointKind {
    /// The main command buffer of a submission begins.
    SubmissionStart = 1,
    /// The buffer uploads that run before the main command buffer. They are recorded
    /// last, so their index is higher than those of the commands that follow them.
    Prologue,
    /// A render pass begins, which includes its load operations and clears.
    RenderPass,
    /// A draw.
    Draw,
    /// A draw whose parameters the GPU reads from a buffer.
    IndirectDraw,
    /// A compute dispatch.
    Dispatch,
    /// A compute dispatch whose size the GPU reads from a buffer.
    IndirectDispatch,
    /// A copy to or from a buffer.
    Copy,
    /// A clear inside a render pass.
    Clear,
    /// A pipeline barrier.
    Barrier,
    /// Query results are copied, which waits until these are available.
    QueryCopy,
    /// Image copies, blits, resolves, clears, and layout changes that are recorded
    /// together outside of render passes.
    ImageOps,
    /// A guest buffer is read back by a command buffer of its own.
    Readback,
}

impl CheckpointKind {
    const ALL: [Self; 13] = [
        Self::SubmissionStart,
        Self::Prologue,
        Self::RenderPass,
        Self::Draw,
        Self::IndirectDraw,
        Self::Dispatch,
        Self::IndirectDispatch,
        Self::Copy,
        Self::Clear,
        Self::Barrier,
        Self::QueryCopy,
        Self::ImageOps,
        Self::Readback,
    ];
}

const SUBMISSION_BITS: u32 = 26;
const INDEX_BITS: u32 = 18;
const PROGRAM_BITS: u32 = 16;

/// The largest value that fits into `bits` bits.
const fn max_value(bits: u32) -> u64 {
    (1 << bits) - 1
}

/// Identifies one place in a command buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Checkpoint {
    /// ID of the submission.
    pub submission_id: u64,
    /// Number of checkpoints recorded for this submission before this one.
    pub command_index: u32,
    /// What follows the checkpoint.
    pub kind: CheckpointKind,
    /// ID of the bound shader program, or 0 for commands that do not use one of the guest.
    pub program_id: u64,
}

impl Checkpoint {
    /// Pack this into an opaque marker that is never zero. Index and program ID saturate,
    /// and submission IDs wrap around after 67 million.
    fn encode(self) -> u64 {
        let submission = self.submission_id & max_value(SUBMISSION_BITS);
        let index = u64::from(self.command_index).min(max_value(INDEX_BITS));
        let program = self.program_id.min(max_value(PROGRAM_BITS));
        ((((self.kind as u64) << PROGRAM_BITS | program) << INDEX_BITS | index) << SUBMISSION_BITS)
            | submission
    }

    /// Unpack a marker, or return `None` if it is not one of ours.
    fn decode(marker: u64) -> Option<Self> {
        let index = (marker >> SUBMISSION_BITS) & max_value(INDEX_BITS);
        let program = marker >> (SUBMISSION_BITS + INDEX_BITS);
        let kind = program >> PROGRAM_BITS;
        Some(Self {
            submission_id: marker & max_value(SUBMISSION_BITS),
            command_index: u32::try_from(index).ok()?,
            kind: CheckpointKind::ALL
                .into_iter()
                .find(|&known| known as u64 == kind)?,
            program_id: program & max_value(PROGRAM_BITS),
        })
    }
}

impl fmt::Display for Checkpoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "sub_id={} cmd_idx={} kind={:?} program_id={}",
            self.submission_id, self.command_index, self.kind, self.program_id
        )
    }
}

/// Describe the marker that the GPU last reached in a pipeline stage.
fn describe(marker: Option<u64>) -> String {
    marker.map_or_else(
        || "none".to_owned(),
        |marker| {
            Checkpoint::decode(marker)
                .map_or_else(|| format!("unknown ({marker:#x})"), |cp| cp.to_string())
        },
    )
}

/// Bounded ring of the last [`CHECKPOINT_RING_LEN`] recorded checkpoints.
struct CheckpointRing {
    entries: [Option<Checkpoint>; CHECKPOINT_RING_LEN],
    cursor: usize,
}

impl CheckpointRing {
    const fn new() -> Self {
        Self {
            entries: [None; CHECKPOINT_RING_LEN],
            cursor: 0,
        }
    }

    const fn push(&mut self, cp: Checkpoint) {
        self.entries[self.cursor] = Some(cp);
        self.cursor = (self.cursor + 1) % CHECKPOINT_RING_LEN;
    }

    /// Chronological list of entries whose masked submission ID matches `sub_id_masked`.
    fn entries_for_submission(&self, sub_id_masked: u64) -> Vec<Checkpoint> {
        let mut out = Vec::new();
        for offset in 0..CHECKPOINT_RING_LEN {
            let idx = (self.cursor + offset) % CHECKPOINT_RING_LEN;
            let Some(cp) = self.entries[idx] else {
                continue;
            };
            if cp.submission_id == sub_id_masked {
                out.push(cp);
            }
        }
        out
    }

    /// Chronological list of up to `limit` most recent entries.
    fn recent_entries(&self, limit: usize) -> Vec<Checkpoint> {
        let mut out = Vec::new();
        let count = limit.min(CHECKPOINT_RING_LEN);
        let start = (self.cursor + CHECKPOINT_RING_LEN - count) % CHECKPOINT_RING_LEN;
        for offset in 0..count {
            let idx = (start + offset) % CHECKPOINT_RING_LEN;
            if let Some(cp) = self.entries[idx] {
                out.push(cp);
            }
        }
        out
    }
}

/// Allocate a 16-byte `TRANSFER_DST` `VkBuffer` backed by persistently mapped
/// `HOST_VISIBLE | HOST_COHERENT` memory for live timeout progress reads.
fn create_progress_buffer(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
) -> Option<(vk::Buffer, vk::DeviceMemory, *mut u8)> {
    let buf_info = vk::BufferCreateInfo::default()
        .size(PROGRESS_BUFFER_BYTES)
        .usage(vk::BufferUsageFlags::TRANSFER_DST)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    // SAFETY: valid create info on a live device.
    let buf = unsafe { device.create_buffer(&buf_info, None) }.ok()?;
    // SAFETY: `buf` was just created on `device`.
    let reqs = unsafe { device.get_buffer_memory_requirements(buf) };
    // SAFETY: `physical_device` belongs to `instance`.
    let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
    let required = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let mem_type = (0..mem_props.memory_type_count).find(|&i| {
        (reqs.memory_type_bits & (1u32 << i)) != 0
            && mem_props.memory_types[i as usize]
                .property_flags
                .contains(required)
    });
    let Some(memory_type_index) = mem_type else {
        // SAFETY: `buf` has no bound memory and was never submitted.
        unsafe { device.destroy_buffer(buf, None) };
        return None;
    };
    let alloc_info = vk::MemoryAllocateInfo::default()
        .allocation_size(reqs.size.max(PROGRESS_BUFFER_BYTES))
        .memory_type_index(memory_type_index);
    // SAFETY: valid memory type index from `mem_props` with size >= `reqs.size`.
    let Ok(mem) = (unsafe { device.allocate_memory(&alloc_info, None) }) else {
        // SAFETY: `buf` has no bound memory.
        unsafe { device.destroy_buffer(buf, None) };
        return None;
    };
    // SAFETY: `buf` and `mem` are freshly created on `device` with matching requirements.
    if unsafe { device.bind_buffer_memory(buf, mem, 0) }.is_err() {
        // SAFETY: `buf` and `mem` are owned and unused.
        unsafe {
            device.destroy_buffer(buf, None);
            device.free_memory(mem, None);
        }
        return None;
    }
    // SAFETY: `mem` is `HOST_VISIBLE | HOST_COHERENT` and size >= `PROGRESS_BUFFER_BYTES`.
    let Ok(ptr) =
        (unsafe { device.map_memory(mem, 0, PROGRESS_BUFFER_BYTES, vk::MemoryMapFlags::empty()) })
    else {
        // SAFETY: `buf` and `mem` are owned and unused.
        unsafe {
            device.destroy_buffer(buf, None);
            device.free_memory(mem, None);
        }
        return None;
    };
    let ptr_u8 = ptr.cast::<u8>();
    // SAFETY: `ptr_u8` points to `PROGRESS_BUFFER_LEN` writable host-coherent bytes.
    unsafe { std::ptr::write_bytes(ptr_u8, 0, PROGRESS_BUFFER_LEN) };
    Some((buf, mem, ptr_u8))
}

/// Records checkpoints and reports them on live wait timeouts or device loss.
///
/// All methods except [`Self::report_timeout`] and [`Self::report_device_lost`]
/// are called with the command recorder locked, so the atomics only have to be
/// atomic to be shared.
pub struct GpuCheckpoints {
    device: ash::Device,
    commands: Option<ash::nv::device_diagnostic_checkpoints::Device>,
    progress_buf: vk::Buffer,
    progress_mem: vk::DeviceMemory,
    progress_ptr: *mut u8,
    ring: Mutex<CheckpointRing>,
    /// ID of the submission being recorded.
    submission_id: AtomicU64,
    /// Number of checkpoints it has so far.
    command_index: AtomicU32,
    reported: AtomicBool,
}

// SAFETY: `progress_ptr` points to a persistently mapped `HOST_COHERENT` Vulkan
// allocation that outlives all GPU submissions and is only unmapped/freed in
// `VulkanDevice::drop` after all threads join; reads use `AtomicU64`.
unsafe impl Send for GpuCheckpoints {}
// SAFETY: same as `Send`; concurrent reads of `progress_ptr` use `AtomicU64`
// and `ring` is synchronized by `Mutex`.
unsafe impl Sync for GpuCheckpoints {}

impl GpuCheckpoints {
    /// Create a checkpoint recorder for `device`. When `has_nv_ext` is `true`,
    /// `device` must have been created with `VK_NV_device_diagnostic_checkpoints`.
    pub fn new(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        has_nv_ext: bool,
    ) -> Self {
        let commands = has_nv_ext
            .then(|| ash::nv::device_diagnostic_checkpoints::Device::new(instance, device));
        let (progress_buf, progress_mem, progress_ptr) =
            create_progress_buffer(instance, physical_device, device).unwrap_or((
                vk::Buffer::null(),
                vk::DeviceMemory::null(),
                std::ptr::null_mut(),
            ));
        Self {
            device: device.clone(),
            commands,
            progress_buf,
            progress_mem,
            progress_ptr,
            ring: Mutex::new(CheckpointRing::new()),
            submission_id: AtomicU64::new(0),
            command_index: AtomicU32::new(0),
            reported: AtomicBool::new(false),
        }
    }

    /// Free the host-coherent progress `VkBuffer` and `VkDeviceMemory`.
    ///
    /// # Safety
    ///
    /// All GPU work referencing `progress_buf` must have completed and no
    /// concurrent calls to [`Self::mark`] or [`Self::report_timeout`] may run.
    pub unsafe fn destroy(&self, device: &ash::Device) {
        if !self.progress_ptr.is_null() && self.progress_mem != vk::DeviceMemory::null() {
            // SAFETY: `progress_mem` was mapped by `create_progress_buffer` and is idle.
            unsafe { device.unmap_memory(self.progress_mem) };
        }
        if self.progress_buf != vk::Buffer::null() {
            // SAFETY: GPU work is idle; buffer was created on `device`.
            unsafe { device.destroy_buffer(self.progress_buf, None) };
        }
        if self.progress_mem != vk::DeviceMemory::null() {
            // SAFETY: GPU work is idle; memory was allocated on `device`.
            unsafe { device.free_memory(self.progress_mem, None) };
        }
    }

    /// Record the first checkpoint of submission `submission_id`.
    ///
    /// # Safety
    ///
    /// `cmd` must be a recording command buffer of the device outside a render pass.
    pub unsafe fn begin_submission(&self, cmd: vk::CommandBuffer, submission_id: u64) {
        self.submission_id.store(submission_id, Ordering::Relaxed);
        self.command_index.store(0, Ordering::Relaxed);
        // SAFETY: per the function contract.
        unsafe { self.mark(cmd, CheckpointKind::SubmissionStart, 0) };
    }

    /// Record a checkpoint before commands of `kind`.
    ///
    /// # Safety
    ///
    /// `cmd` must be a recording command buffer of the device.
    pub unsafe fn mark(&self, cmd: vk::CommandBuffer, kind: CheckpointKind, program_id: u64) {
        let checkpoint = Checkpoint {
            submission_id: self.submission_id.load(Ordering::Relaxed) & max_value(SUBMISSION_BITS),
            command_index: self.command_index.fetch_add(1, Ordering::Relaxed),
            kind,
            program_id,
        };
        self.ring.lock().push(checkpoint);
        let encoded = checkpoint.encode();
        if let Some(commands) = &self.commands {
            let marker = usize::try_from(encoded).unwrap_or(0);
            // SAFETY: `cmd` is recording. The driver hands the marker back as it is and never
            // dereferences it.
            unsafe {
                commands.cmd_set_checkpoint(cmd, std::ptr::without_provenance::<c_void>(marker));
            }
        }
        // `vkCmdUpdateBuffer` is only legal outside a render pass. `Draw`,
        // `IndirectDraw`, `Clear`, and self-dependency `Barrier` checkpoints can
        // occur inside a render pass, so only outside-pass kinds update the buffer.
        let outside_render_pass = !matches!(
            kind,
            CheckpointKind::Draw
                | CheckpointKind::IndirectDraw
                | CheckpointKind::Clear
                | CheckpointKind::Barrier
        );
        if outside_render_pass && self.progress_buf != vk::Buffer::null() {
            let bytes = encoded.to_le_bytes();
            // SAFETY: `cmd` is recording outside a render pass; `progress_buf` is
            // 16 bytes with `TRANSFER_DST` usage and outlives every submission.
            unsafe {
                self.device
                    .cmd_update_buffer(cmd, self.progress_buf, 0, &bytes);
            }
        }
    }

    /// Atomically read the last progress marker written by the GPU via `vkCmdUpdateBuffer`.
    #[must_use]
    #[allow(clippy::cast_ptr_alignment)]
    pub fn last_progress_marker(&self) -> Option<u64> {
        if self.progress_ptr.is_null() || !self.progress_ptr.cast::<AtomicU64>().is_aligned() {
            return None;
        }
        // SAFETY: `progress_ptr` is non-null, 8-byte aligned, persistently mapped
        // to `HOST_COHERENT` memory, and only freed in `VulkanDevice::drop`.
        let raw = unsafe { &*self.progress_ptr.cast::<AtomicU64>() }.load(Ordering::Acquire);
        (raw != 0).then_some(raw)
    }

    /// Log spec-safe live timeout diagnostics from the mapped progress `VkBuffer`
    /// and the recent submitted checkpoint ring. Never calls `vkGetQueueCheckpointDataNV`.
    pub fn report_timeout(&self, context: &str, retired_sub: u64, target_sub: u64) {
        let last_reached = self.last_progress_marker();
        let next_sub = retired_sub.saturating_add(1);
        let next_sub_masked = next_sub & max_value(SUBMISSION_BITS);
        let (ring_label, entries) = {
            let ring = self.ring.lock();
            let for_next = ring.entries_for_submission(next_sub_masked);
            if for_next.is_empty() {
                ("recent ring".to_owned(), ring.recent_entries(16))
            } else {
                (format!("sub_id={next_sub}"), for_next)
            }
        };
        tracing::warn!(
            target: "gpu",
            "GPU wait timeout ({context}): retired_sub={retired_sub} target_sub={target_sub} last_gpu_checkpoint=[{}]. Ring entries for {ring_label} ({} recorded):",
            describe(last_reached),
            entries.len(),
        );
        for cp in entries {
            tracing::warn!(target: "gpu", "  checkpoint: {cp}");
        }
    }

    /// Log the checkpoints that the GPU reached on `queue`. Only the first call does
    /// anything.
    ///
    /// # Safety
    ///
    /// The device of `queue` must be lost.
    pub unsafe fn report_device_lost(&self, queue: vk::Queue, context: &str) {
        if self.reported.swap(true, Ordering::AcqRel) {
            return;
        }
        let progress = self.last_progress_marker();
        if let Some(commands) = &self.commands {
            let get_data = commands.fp().get_queue_checkpoint_data_nv;
            let mut count = 0;
            // SAFETY: `queue` is live and its device is lost; a null array queries the count.
            unsafe { get_data(queue, &raw mut count, std::ptr::null_mut()) };
            let mut data = vec![vk::CheckpointDataNV::default(); count as usize];
            if count > 0 {
                // SAFETY: as above, and `data` has room for `count` elements.
                unsafe { get_data(queue, &raw mut count, data.as_mut_ptr()) };
                data.truncate(count as usize);
            }
            let reached = |stage| {
                data.iter()
                    .find(|entry| entry.stage == stage)
                    .map(|entry| entry.p_checkpoint_marker.addr() as u64)
            };
            tracing::error!(
                target: "gpu",
                "Vulkan device lost ({context}). Last checkpoint at BOTTOM_OF_PIPE: {}. Last checkpoint at TOP_OF_PIPE: {}. Progress buffer: {}.",
                describe(reached(vk::PipelineStageFlags::BOTTOM_OF_PIPE)),
                describe(reached(vk::PipelineStageFlags::TOP_OF_PIPE)),
                describe(progress),
            );
            for entry in &data {
                tracing::error!(
                    target: "gpu",
                    "Checkpoint reached by {:?}: {}",
                    entry.stage,
                    describe(Some(entry.p_checkpoint_marker.addr() as u64)),
                );
            }
        } else {
            tracing::error!(
                target: "gpu",
                "Vulkan device lost ({context}). Last progress buffer checkpoint: {}.",
                describe(progress),
            );
        }
        let recent = self.ring.lock().recent_entries(32);
        for cp in recent {
            tracing::error!(target: "gpu", "  recent checkpoint: {cp}");
        }
    }

    /// Number of checkpoints recorded for the current submission.
    #[cfg(test)]
    pub fn recorded(&self) -> u32 {
        self.command_index.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::OsStr;

    use super::{Checkpoint, CheckpointKind, describe, is_requested};

    #[test]
    fn checkpoints_are_off_unless_requested() {
        assert!(!is_requested(None));
        assert!(!is_requested(Some(OsStr::new(""))));
        assert!(!is_requested(Some(OsStr::new("0"))));
        assert_eq!(
            is_requested(Some(OsStr::new("1"))),
            cfg!(target_pointer_width = "64")
        );
    }

    #[test]
    fn markers_round_trip() {
        for kind in CheckpointKind::ALL {
            for (submission_id, command_index, program_id) in [
                (0, 0, 0),
                (4267, 1793, 153),
                (20_586, 4560, 65_535),
                ((1 << 26) - 1, (1 << 18) - 1, 1),
            ] {
                let checkpoint = Checkpoint {
                    submission_id,
                    command_index,
                    kind,
                    program_id,
                };
                let marker = checkpoint.encode();
                assert_ne!(marker, 0);
                assert_eq!(Checkpoint::decode(marker), Some(checkpoint));
            }
        }
    }

    #[test]
    fn values_that_do_not_fit_leave_the_others_intact() {
        let marker = Checkpoint {
            submission_id: (1 << 26) + 7,
            command_index: u32::MAX,
            kind: CheckpointKind::Dispatch,
            program_id: u64::MAX,
        }
        .encode();
        assert_eq!(
            Checkpoint::decode(marker),
            Some(Checkpoint {
                submission_id: 7,
                command_index: (1 << 18) - 1,
                kind: CheckpointKind::Dispatch,
                program_id: 65_535,
            })
        );
    }

    #[test]
    fn reports_name_the_command() {
        let marker = Checkpoint {
            submission_id: 4267,
            command_index: 812,
            kind: CheckpointKind::Draw,
            program_id: 153,
        }
        .encode();
        assert_eq!(
            describe(Some(marker)),
            "sub_id=4267 cmd_idx=812 kind=Draw program_id=153"
        );
        assert_eq!(describe(None), "none");
        assert_eq!(describe(Some(0)), "unknown (0x0)");
    }
}
