// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Host1x multimedia executor (`NVDEC` + `VIC`) wired to guest RAM and the
//! shared GPU synchronization manager.
//!
//! Mirrors C# `Host1xContext`: owns a 32-bit SMMU mapping table translating
//! Host1x DMA addresses (assigned by `MapCommandBuffer`) to guest CPU virtual
//! addresses, and hosts a [`Host1xDevice`] with [`NvdecDevice`] (`ClassId::Nvdec`)
//! and [`VicDevice`] (`ClassId::Vic`) registered on it.

use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, mpsc};
use std::thread::JoinHandle;
use std::time::Duration;

use parking_lot::Mutex;
use ryujinx_cpu::GuestMemoryView;
use ryujinx_graphics_device::{DeviceMemory, SynchronizationManager as DeviceSyncManager};
use ryujinx_graphics_gpu::memory::PhysicalMemory;
use ryujinx_graphics_gpu::synchronization::{
    MAX_HARDWARE_SYNCPOINTS, SynchronizationManager as GpuSyncManager,
};
use ryujinx_graphics_host1x::{ClassId, Host1xDevice};
use ryujinx_graphics_nvdec::NvdecDevice;
use ryujinx_graphics_vic::VicDevice;

/// Base 32-bit DMA virtual address assigned by [`Host1xSmmu`].
const SMMU_BASE_VA: u64 = 0x1000_0000;
/// Page granularity for Host1x SMMU allocations (4 KiB).
const SMMU_PAGE_SIZE: u64 = 0x1000;
/// Size of the DMA address space from [`SMMU_BASE_VA`] up to the last 32-bit page,
/// which stays unused.
const SMMU_ARENA_SIZE: u64 = 0xFFFF_F000 - SMMU_BASE_VA;

/// One entry in the Host1x SMMU table.
#[derive(Debug, Clone, Copy)]
struct SmmuMapping {
    size: u64,
    cpu_va: u64,
    /// The `map` calls that no `unmap` has undone yet.
    users: u32,
}

/// Interior state of [`Host1xSmmu`].
#[derive(Debug)]
struct SmmuState {
    /// The mappings by DMA address.
    mappings: BTreeMap<u64, SmmuMapping>,
    /// The sizes of the unused DMA ranges by address. No two are adjacent.
    free: BTreeMap<u64, u64>,
}

impl SmmuState {
    fn new() -> Self {
        Self {
            mappings: BTreeMap::new(),
            free: BTreeMap::from([(SMMU_BASE_VA, SMMU_ARENA_SIZE)]),
        }
    }

    /// The mapping that covers `dma_va`, and its address.
    fn mapping_at(&mut self, dma_va: u64) -> Option<(u64, &mut SmmuMapping)> {
        let (&start, mapping) = self.mappings.range_mut(..=dma_va).next_back()?;
        (dma_va - start < mapping.size).then_some((start, mapping))
    }

    /// Takes the lowest free range that `size` fits in.
    fn allocate(&mut self, size: u64) -> Option<u64> {
        let (&start, &available) = self.free.iter().find(|&(_, &free)| free >= size)?;
        self.free.remove(&start);
        if available > size {
            self.free.insert(start + size, available - size);
        }
        Some(start)
    }

    /// Removes the mapping at `start`, joining its range with the free ones around it.
    fn remove(&mut self, start: u64) {
        let Some(mapping) = self.mappings.remove(&start) else {
            return;
        };
        let (mut start, mut size) = (start, mapping.size);
        if let Some((&previous, &free)) = self.free.range(..start).next_back() {
            if previous + free == start {
                self.free.remove(&previous);
                start = previous;
                size += free;
            }
        }
        if let Some(free) = self.free.remove(&(start + size)) {
            size += free;
        }
        self.free.insert(start, size);
    }
}

/// 32-bit Host1x SMMU translating DMA addresses into guest virtual addresses.
///
/// Translates addresses used by NVDEC and VIC registers into guest CPU virtual
/// addresses in [`GuestMemoryView`]. When bound to the GPU's
/// [`PhysicalMemory`], writes signal GPU memory tracking so the texture cache
/// re-uploads decoded video surfaces to Vulkan/OpenGL.
#[derive(Clone)]
pub struct Host1xSmmu {
    view: GuestMemoryView,
    physical_memory: Option<Arc<PhysicalMemory>>,
    state: Arc<Mutex<SmmuState>>,
}

impl std::fmt::Debug for Host1xSmmu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let count = self.mapping_count();
        f.debug_struct("Host1xSmmu")
            .field("mappings", &count)
            .finish_non_exhaustive()
    }
}

impl Host1xSmmu {
    /// Creates an empty SMMU backed by `view`.
    #[must_use]
    pub fn new(view: GuestMemoryView) -> Self {
        Self::new_with_physical_memory(view, None)
    }

    /// Creates an empty SMMU backed by `view`, routing writes through
    /// `physical_memory` when present so GPU memory tracking invalidates any
    /// cached textures covering NVDEC/VIC output surfaces.
    #[must_use]
    pub fn new_with_physical_memory(
        view: GuestMemoryView,
        physical_memory: Option<Arc<PhysicalMemory>>,
    ) -> Self {
        Self {
            view,
            physical_memory,
            state: Arc::new(Mutex::new(SmmuState::new())),
        }
    }

    fn mapping_count(&self) -> usize {
        self.state.lock().mappings.len()
    }

    /// Maps `size` bytes of guest memory at `cpu_va` into the 32-bit Host1x
    /// DMA address space, returning the assigned 32-bit DMA address.
    ///
    /// Memory that is mapped already keeps its address and increments its user
    /// count. Live mappings are never evicted; if no free range can satisfy
    /// `size`, returns `None` until callers release ranges via [`unmap`](Self::unmap).
    #[must_use]
    pub fn map(&self, cpu_va: u64, size: u64) -> Option<u32> {
        let size = size
            .max(SMMU_PAGE_SIZE)
            .checked_next_multiple_of(SMMU_PAGE_SIZE)?;
        let end = cpu_va.checked_add(size)?;
        if size > SMMU_ARENA_SIZE {
            return None;
        }
        let mut st = self.state.lock();
        let existing = st.mappings.iter_mut().find(|(_, m)| {
            cpu_va >= m.cpu_va
                && end <= m.cpu_va + m.size
                && (cpu_va - m.cpu_va) % SMMU_PAGE_SIZE == 0
        });
        let va = if let Some((&start, mapping)) = existing {
            mapping.users += 1;
            start + (cpu_va - mapping.cpu_va)
        } else {
            let start = st.allocate(size)?;
            st.mappings.insert(
                start,
                SmmuMapping {
                    size,
                    cpu_va,
                    users: 1,
                },
            );
            start
        };
        drop(st);
        u32::try_from(va).ok()
    }

    /// Undoes one [`map`](Self::map) that returned `dma_va`. The address range is
    /// free again once every `map` of it has been undone.
    pub fn unmap(&self, dma_va: u32) {
        let mut st = self.state.lock();
        let Some((start, mapping)) = st.mapping_at(u64::from(dma_va)) else {
            return;
        };
        mapping.users -= 1;
        if mapping.users == 0 {
            st.remove(start);
        }
    }

    /// Reads raw bytes directly from guest CPU memory (used by `Submit` when
    /// fetching Host1x command buffer words).
    #[must_use]
    pub fn read_guest_words(&self, cpu_va: u64, words_count: usize) -> Vec<i32> {
        let mut raw = vec![0u8; words_count.saturating_mul(4)];
        self.view.read(cpu_va, &mut raw);
        raw.chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    /// Translates `dma_va` to `(cpu_va, available_bytes)` via the SMMU table.
    fn translate(&self, dma_va: u64) -> Option<(u64, usize)> {
        let mut st = self.state.lock();
        let (start, mapping) = st.mapping_at(dma_va)?;
        let offset = dma_va - start;
        let avail = usize::try_from(mapping.size - offset).unwrap_or(usize::MAX);
        let cpu_va = mapping.cpu_va + offset;
        drop(st);
        Some((cpu_va, avail))
    }
}

impl DeviceMemory for Host1xSmmu {
    fn read(&self, address: u64, buffer: &mut [u8]) {
        let mut done = 0usize;
        while done < buffer.len() {
            let cur = address.saturating_add(done as u64);
            if let Some((cpu_va, avail)) = self.translate(cur) {
                let chunk = (buffer.len() - done).min(avail);
                self.view.read(cpu_va, &mut buffer[done..done + chunk]);
                done += chunk;
            } else {
                buffer[done..].fill(0);
                break;
            }
        }
    }

    fn write(&self, address: u64, data: &[u8]) {
        let mut done = 0usize;
        while done < data.len() {
            let cur = address.saturating_add(done as u64);
            if let Some((cpu_va, avail)) = self.translate(cur) {
                let chunk = (data.len() - done).min(avail);
                let slice = &data[done..done + chunk];
                if let Some(ref pm) = self.physical_memory {
                    pm.write(cpu_va, slice);
                } else {
                    self.view.write(cpu_va, slice);
                }
                done += chunk;
            } else {
                break;
            }
        }
    }
}

/// Bridges `ryujinx_graphics_gpu::synchronization::SynchronizationManager` to
/// `ryujinx_graphics_device::SynchronizationManager` so Host1x THI syncpoint
/// increments advance the exact same syncpoints `nvdrv` waits on.
///
/// Command buffers carry 8-bit syncpoint ids, some of which are out of range. Those
/// increments are ignored, and those waits over at once.
struct Host1xSyncAdapter(Arc<GpuSyncManager>);

impl Host1xSyncAdapter {
    fn is_valid(id: u32) -> bool {
        static REJECTED: AtomicU64 = AtomicU64::new(0);

        let is_valid = (id as usize) < MAX_HARDWARE_SYNCPOINTS;
        if !is_valid {
            let rejected = REJECTED.fetch_add(1, Ordering::Relaxed) + 1;
            if rejected.is_power_of_two() {
                tracing::warn!(id, rejected, "Host1x: syncpoint id out of range");
            }
        }
        is_valid
    }
}

impl DeviceSyncManager for Host1xSyncAdapter {
    fn increment_syncpoint(&self, id: u32) -> u32 {
        if !Self::is_valid(id) {
            return 0;
        }
        self.0.increment_syncpoint(id)
    }

    fn get_syncpoint_value(&self, id: u32) -> u32 {
        if !Self::is_valid(id) {
            return 0;
        }
        self.0.get_syncpoint_value(id)
    }

    fn wait_on_syncpoint(&self, id: u32, threshold: u32, timeout: Duration) -> bool {
        // The GPU side returns whether the wait timed out, not whether it succeeded.
        !Self::is_valid(id) || !self.0.wait_on_syncpoint(id, threshold, timeout)
    }
}

/// Work item processed in FIFO order on `Host1x.Processor`.
enum Host1xWork {
    Submit { words: Vec<i32>, context_id: i64 },
    DestroyContext(i64),
}

/// Runs work on the Host1x device, surviving the panics of its engines: they parse
/// what the guest wrote, and without the worker no syncpoint would advance again.
struct Host1xWorker {
    device: Host1xDevice,
    panics: u64,
}

impl Host1xWorker {
    const fn new(device: Host1xDevice) -> Self {
        Self { device, panics: 0 }
    }

    fn process(&mut self, work: Host1xWork) {
        match work {
            Host1xWork::Submit { words, context_id } => {
                self.guard(|device| device.bind_context(context_id));
                // A panic costs the command that caused it, but not the syncpoint
                // increments behind it, which the guest waits for.
                let mut words = &words[..];
                while !self.guard(|device| {
                    while let Some(&header) = words.first() {
                        let len = Self::command_len(header).min(words.len());
                        let (command, rest) = words.split_at(len);
                        words = rest;
                        device.submit(command);
                    }
                }) {
                    // Has the device forget about the data that it did not get to.
                    self.guard(|device| device.submit(&[]));
                }
            }
            Host1xWork::DestroyContext(id) => {
                self.guard(|device| device.destroy_context(id));
            }
        }
    }

    /// Number of words in the command starting with `header`, including its data. The
    /// device takes a command as incomplete at the end of what is submitted at once.
    const fn command_len(header: i32) -> usize {
        let data = match (header >> 28) & 0xF {
            // `SetClass` and `Mask` have a word for each bit that is set.
            0 => (header & 0x3F).count_ones(),
            3 => (header & 0xFFFF).count_ones(),
            // `Incr` and `NonIncr`.
            1 | 2 => (header & 0xFFFF).unsigned_abs(),
            _ => 0,
        };
        1 + data as usize
    }

    /// Returns `false` if `run` panicked.
    fn guard(&mut self, run: impl FnOnce(&mut Host1xDevice)) -> bool {
        let device = &mut self.device;
        let completed = catch_unwind(AssertUnwindSafe(|| run(device))).is_ok();
        if !completed {
            self.panics += 1;
            if self.panics.is_power_of_two() {
                tracing::error!(panics = self.panics, "Host1x: engine panicked");
            }
        }
        completed
    }
}

/// Live Host1x engine bundle (`NVDEC` + `VIC`) owned by [`crate::gpu_executor::GpuExecutor`].
///
/// Mirrors C# `Host1xDevice` (`AsyncWorkQueue<Command>("Ryujinx.Host1xProcessor")`):
/// command buffers submitted via `/dev/nvhost-nvdec` or `/dev/nvhost-vic` are
/// dispatched asynchronously on a dedicated `Host1x.Processor` worker thread so
/// video decoding and YUV->RGBA compositing never stall `kernel.lock()`,
/// `server.lock()`, or guest CPU cores.
pub struct Host1xExecutor {
    smmu: Host1xSmmu,
    next_context_id: AtomicI64,
    queue_tx: Mutex<Option<mpsc::Sender<Host1xWork>>>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl std::fmt::Debug for Host1xExecutor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Host1xExecutor")
            .field("smmu", &self.smmu)
            .finish_non_exhaustive()
    }
}

impl Host1xExecutor {
    /// Creates a Host1x command processor with `NvdecDevice` and `VicDevice`
    /// attached over `view` and synchronized through `sync_mgr`.
    #[must_use]
    pub fn new(view: GuestMemoryView, sync_mgr: Arc<GpuSyncManager>) -> Self {
        Self::new_with_physical_memory(view, None, sync_mgr)
    }

    /// Creates a Host1x command processor with `NvdecDevice` and `VicDevice`
    /// attached over `view`, routing SMMU writes through `physical_memory` so
    /// GPU texture-cache tracking observes decoded NVDEC/VIC video frames.
    ///
    /// # Panics
    ///
    /// Panics if the `Host1x.Processor` worker thread cannot be spawned.
    #[must_use]
    pub fn new_with_physical_memory(
        view: GuestMemoryView,
        physical_memory: Option<Arc<PhysicalMemory>>,
        sync_mgr: Arc<GpuSyncManager>,
    ) -> Self {
        let smmu = Host1xSmmu::new_with_physical_memory(view, physical_memory);
        let mut device = Host1xDevice::new(Arc::new(Host1xSyncAdapter(sync_mgr)));
        device.register_device_with_context(ClassId::Nvdec, NvdecDevice::new(smmu.clone()));
        device.register_device(ClassId::Vic, VicDevice::new(smmu.clone()));
        let (tx, rx) = mpsc::channel::<Host1xWork>();
        let mut processor = Host1xWorker::new(device);
        let worker = std::thread::Builder::new()
            .name("Host1x.Processor".into())
            .spawn(move || {
                while let Ok(work) = rx.recv() {
                    processor.process(work);
                }
            })
            .expect("spawn Host1x.Processor");
        Self {
            smmu,
            next_context_id: AtomicI64::new(1),
            queue_tx: Mutex::new(Some(tx)),
            worker: Mutex::new(Some(worker)),
        }
    }

    /// Maps `size` bytes of guest memory at `cpu_va` into the Host1x 32-bit SMMU.
    #[must_use]
    pub fn map_buffer(&self, cpu_va: u64, size: u64) -> Option<u32> {
        self.smmu.map(cpu_va, size)
    }

    /// Undoes one [`map_buffer`](Self::map_buffer) that returned `dma_va`.
    pub fn unmap_buffer(&self, dma_va: u32) {
        self.smmu.unmap(dma_va);
    }

    /// Allocates a unique NVDEC decoder context ID for a `/dev/nvhost-nvdec`
    /// channel (created lazily on first bind on `Host1x.Processor`).
    #[must_use]
    pub fn create_context(&self) -> i64 {
        self.next_context_id.fetch_add(1, Ordering::Relaxed)
    }

    /// Queues destruction of NVDEC decoder context `id` in FIFO order after
    /// any previously submitted command buffers for that channel.
    pub fn destroy_context(&self, id: i64) {
        if id < 0 {
            return;
        }
        self.enqueue(Host1xWork::DestroyContext(id));
    }

    /// Hands `work` to `Host1x.Processor`, which takes none after [`Self::stop`].
    fn enqueue(&self, work: Host1xWork) {
        if let Some(tx) = self.queue_tx.lock().as_ref() {
            if tx.send(work).is_err() {
                tracing::error!("Host1x: the processor thread is gone, work dropped");
            }
        }
    }

    /// Enqueues a slice of 32-bit Host1x command words for asynchronous execution
    /// on `Host1x.Processor`.
    pub fn submit(&self, words: &[i32]) {
        self.submit_with_context(words, -1);
    }

    /// Enqueues a slice of 32-bit Host1x command words bound to NVDEC `context_id`.
    pub fn submit_with_context(&self, words: &[i32], context_id: i64) {
        if words.is_empty() {
            return;
        }
        self.enqueue(Host1xWork::Submit {
            words: words.to_vec(),
            context_id,
        });
    }

    /// Reads `words_count` 32-bit Host1x words from guest `cpu_va` immediately
    /// and enqueues them for asynchronous execution on `Host1x.Processor`.
    pub fn submit_guest_buffer(&self, cpu_va: u64, words_count: usize) {
        self.submit_guest_buffer_with_context(cpu_va, words_count, -1);
    }

    /// Reads `words_count` 32-bit Host1x words from guest `cpu_va` and enqueues
    /// them bound to NVDEC `context_id`.
    pub fn submit_guest_buffer_with_context(
        &self,
        cpu_va: u64,
        words_count: usize,
        context_id: i64,
    ) {
        let words = self.smmu.read_guest_words(cpu_va, words_count);
        if !words.is_empty() {
            self.enqueue(Host1xWork::Submit { words, context_id });
        }
    }

    /// Closes the command queue and waits for `Host1x.Processor` to finish any
    /// queued command buffers and exit cleanly.
    pub fn stop(&self) {
        drop(self.queue_tx.lock().take());
        let worker = self.worker.lock().take();
        if let Some(worker) = worker {
            let _ = worker.join();
        }
    }
}

impl Drop for Host1xExecutor {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicI32, Ordering};
    use std::time::Duration;

    use ryujinx_cpu::HostMappedAddressSpace;
    use ryujinx_graphics_device::{IDeviceState, IDeviceStateWithContext, SynchronizationManager};
    use ryujinx_graphics_gpu::null_renderer::NullRenderer;
    use ryujinx_graphics_host1x::{ClassId, Host1xDevice};
    use ryujinx_horizon::services::gpu_backend::GpuChannelBackend;
    use ryujinx_horizon::services::nvdrv::{NvDrv, nv_result};
    use ryujinx_kernel::memory::KMemoryPermission;

    use super::{
        GpuSyncManager, Host1xExecutor, Host1xSmmu, Host1xSyncAdapter, Host1xWork, Host1xWorker,
        SMMU_ARENA_SIZE, SMMU_BASE_VA,
    };
    use crate::gpu_executor::GpuExecutor;

    /// Real 64x64 red H.264 keyframe (we strip SPS/PPS/SEI to get the headerless
    /// IDR slice Tegra NVDEC consumes).
    const RED_64X64_H264: &[u8] =
        include_bytes!("../../ryujinx-graphics-nvdec/tests/fixtures/red_64x64.264");

    fn extract_idr_slice(data: &[u8]) -> Vec<u8> {
        let mut starts = Vec::new();
        let mut i = 0;
        while i + 3 <= data.len() {
            if data[i..i + 3] == [0, 0, 1] {
                starts.push(i + 3);
                i += 3;
            } else {
                i += 1;
            }
        }
        for (idx, &payload) in starts.iter().enumerate() {
            if data[payload] & 0x1F == 5 {
                let end = starts.get(idx + 1).map_or(data.len(), |&next| next - 3);
                let mut nal = vec![0, 0, 0, 1];
                nal.extend_from_slice(&data[payload..end]);
                return nal;
            }
        }
        panic!("no IDR NAL found");
    }

    fn ioctl_code(magic: u32, nr: u32) -> u32 {
        (magic << 8) | (nr & 0xFF)
    }

    fn host1x_set_class(class_id: ClassId) -> i32 {
        i32::from_ne_bytes(((class_id as u32) << 6).to_ne_bytes())
    }

    fn host1x_thi_method(method_byte_offset: u32, value: u32) -> [i32; 3] {
        // Incr write 2 words at THI offset 0x10 (Method0 = 0x40, Method1 = 0x44).
        let hdr = (1u32 << 28) | (0x10u32 << 16) | 2;
        [
            i32::from_ne_bytes(hdr.to_ne_bytes()),
            i32::from_ne_bytes((method_byte_offset / 4).to_ne_bytes()),
            i32::from_ne_bytes(value.to_ne_bytes()),
        ]
    }

    fn host1x_incr_syncpt_done(syncpt_id: u32) -> i32 {
        // Imm write to THI offset 0 (IncrSyncpt): cond=1 (OP_DONE) << 8 | syncpt_id.
        let word = (4u32 << 28) | ((1 << 8) | (syncpt_id & 0xFF));
        i32::from_ne_bytes(word.to_ne_bytes())
    }

    fn nvmap_alloc_and_map(
        nv: &mut NvDrv,
        nvmap_fd: u32,
        chan_fd: u32,
        cpu_va: u64,
        size: u32,
    ) -> (u32, u32) {
        // Create
        let mut create = vec![0u8; 8];
        create[0..4].copy_from_slice(&size.to_le_bytes());
        assert_eq!(nv.ioctl(nvmap_fd, 0x01, &mut create), nv_result::SUCCESS);
        let handle = u32::from_le_bytes(create[4..8].try_into().unwrap());
        // Alloc (address @ 24)
        let mut alloc = vec![0u8; 32];
        alloc[0..4].copy_from_slice(&handle.to_le_bytes());
        alloc[12..16].copy_from_slice(&0x1000u32.to_le_bytes());
        alloc[24..32].copy_from_slice(&cpu_va.to_le_bytes());
        assert_eq!(nv.ioctl(nvmap_fd, 0x04, &mut alloc), nv_result::SUCCESS);
        // MapCommandBuffer (NV_HOST_CUSTOM_MAGIC = 0x00, nr = 0x09)
        let mut map = vec![0u8; 20];
        map[0..4].copy_from_slice(&1u32.to_le_bytes()); // num_entries = 1
        map[12..16].copy_from_slice(&handle.to_le_bytes());
        assert_eq!(
            nv.ioctl(chan_fd, ioctl_code(0x00, 0x09), &mut map),
            nv_result::SUCCESS
        );
        let dma_va = u32::from_le_bytes(map[16..20].try_into().unwrap());
        (handle, dma_va)
    }

    fn build_h264_setup(bitstream_size: u32) -> Vec<u8> {
        let mut setup = vec![0u8; 0x2FC];
        setup[0x48..0x4C].copy_from_slice(&bitstream_size.to_le_bytes());
        setup[0x58..0x5C].copy_from_slice(&2u32.to_le_bytes());
        setup[0x60..0x64].copy_from_slice(&1u32.to_le_bytes());
        setup[0x64..0x68].copy_from_slice(&4u32.to_le_bytes()); // 64px
        setup[0x68..0x6C].copy_from_slice(&4u32.to_le_bytes()); // 64px
        setup[0x70..0x74].copy_from_slice(&1u32.to_le_bytes()); // CABAC
        setup[0x78..0x7C].copy_from_slice(&2u32.to_le_bytes());
        setup[0x80..0x84].copy_from_slice(&1u32.to_le_bytes());
        setup[0x88..0x8C].copy_from_slice(&1u32.to_le_bytes());
        let flags: u64 = (1 << 1)
            | (1 << 2)
            | (1 << 12)
            | (0x3D << 16)
            | (0x1E << 22)
            | (0x1E << 27)
            | (2 << 32);
        setup[0xB0..0xB8].copy_from_slice(&flags.to_le_bytes());
        setup[0x1C0..0x2A0].fill(16);
        setup
    }

    fn build_vic_config_nv12_to_rgba_64x64() -> Vec<u8> {
        let mut cfg = vec![0u8; 0x610];
        let set_bits = |buf: &mut [u8], word_off: usize, bit: u32, val: u64| {
            let mut w = u64::from_le_bytes(buf[word_off..word_off + 8].try_into().unwrap());
            w |= val << (bit & 63);
            buf[word_off..word_off + 8].copy_from_slice(&w.to_le_bytes());
        };
        // OutputConfig @ 0x10 (w1 @ 0x18): target rect 0..63 x 0..63
        set_bits(&mut cfg, 0x18, 64, 0);
        set_bits(&mut cfg, 0x18, 80, 63);
        set_bits(&mut cfg, 0x18, 96, 0);
        set_bits(&mut cfg, 0x18, 112, 63);
        // OutputSurfaceConfig @ 0x20: A8B8G8R8 (31), linear (blk_kind=0), 64x64
        set_bits(&mut cfg, 0x20, 0, 31);
        set_bits(&mut cfg, 0x20, 32, 63);
        set_bits(&mut cfg, 0x20, 46, 63);
        // Slot 0 @ 0x90: SlotEnable=1, SoftClampLow=0, SoftClampHigh=1023
        set_bits(&mut cfg, 0x90, 0, 1);
        set_bits(&mut cfg, 0x90 + 16, 138, 1023);
        // SlotSurfaceConfig @ 0x90+0x40: NV12 (68), block-linear (blk_kind=1), gob_height=1 (2 gobs -> 1<<1)
        set_bits(&mut cfg, 0x90 + 0x40, 0, 68);
        set_bits(&mut cfg, 0x90 + 0x40, 11, 1);
        set_bits(&mut cfg, 0x90 + 0x40, 15, 1);
        set_bits(&mut cfg, 0x90 + 0x48, 64, 63); // luma_width-1
        set_bits(&mut cfg, 0x90 + 0x48, 78, 63); // luma_height-1
        set_bits(&mut cfg, 0x90 + 0x48, 96, 31); // chroma_width-1
        set_bits(&mut cfg, 0x90 + 0x48, 110, 31); // chroma_height-1
        // ColorMatrix @ 0x90+0x60: BT.601 YUV->RGB (10-bit fixed point, >>8)
        // R = 1.164*(Y-64) + 1.596*(V-512) -> coeff [298, 0, 409, -222*4]
        // G = 1.164*(Y-64) - 0.392*(U-512) - 0.813*(V-512) -> [298, -100, -208, +135*4]
        // B = 1.164*(Y-64) + 2.017*(U-512) -> [298, 516, 0, -276*4]
        let coeff: [[i32; 4]; 3] = [
            [298, 0, 409, -222 * 4 * 256 / 256], // offset is added before >>8? Check matrix.rs: (c0*y+c1*u+c2*v+(c3<<8))>>8
            [298, -100, -208, 135 * 4],
            [298, 516, 0, -276 * 4],
        ];
        // Wait: matrix.rs applies `((c0*r + c1*g + c2*b) >> 8) + c3` or `(c3 << 8)`?
        // Using identity/check: c3 is 20-bit signed added before >> (8 + rshift); in 10-bit domain
        // Y=64..940, U/V=512 -> -222*4 = -888 -> scaled by 256 = -227328.
        let coeff_fixed: [[i32; 4]; 3] = [
            [298, 0, 409, -227_328],
            [298, -100, -208, 138_752],
            [298, 516, 0, -283_136],
        ];
        let _ = coeff;
        let mut words = [0u64; 4];
        for (row, shift) in [(0usize, 0u32), (1, 20), (2, 40)] {
            for (col, word) in words.iter_mut().enumerate() {
                let bits =
                    u64::from(u32::from_ne_bytes(coeff_fixed[row][col].to_ne_bytes())) & 0xF_FFFF;
                *word |= bits << shift;
            }
        }
        words[1] |= 1 << 63; // matrix_enable
        for (i, w) in words.iter().enumerate() {
            let off = 0x90 + 0x60 + i * 8;
            cfg[off..off + 8].copy_from_slice(&w.to_le_bytes());
        }
        cfg
    }

    fn submit_words(
        nv: &mut NvDrv,
        chan_fd: u32,
        cmd_handle: u32,
        words: &[i32],
        syncpt_id: u32,
    ) -> u32 {
        let mut args = vec![0u8; 16 + 12 + 20 + 4];
        args[0..4].copy_from_slice(&1u32.to_le_bytes()); // cmd_bufs_count
        args[8..12].copy_from_slice(&1u32.to_le_bytes()); // syncpt_incrs_count
        args[12..16].copy_from_slice(&1u32.to_le_bytes()); // fences_count
        // cmd_buf @ 16
        args[16..20].copy_from_slice(&cmd_handle.to_le_bytes());
        args[20..24].copy_from_slice(&0u32.to_le_bytes());
        args[24..28].copy_from_slice(&u32::try_from(words.len()).unwrap().to_le_bytes());
        // syncpt_incr @ 28
        args[28..32].copy_from_slice(&syncpt_id.to_le_bytes());
        args[32..36].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(
            nv.ioctl(chan_fd, ioctl_code(0x00, 0x01), &mut args),
            nv_result::SUCCESS
        );
        u32::from_le_bytes(args[48..52].try_into().unwrap())
    }

    /// An engine that records its last write, and panics on negative data as well
    /// as on binding or destroying its context.
    struct FaultyEngine(Arc<AtomicI32>);

    impl IDeviceState for FaultyEngine {
        fn read(&self, _offset: i32) -> i32 {
            0
        }
        fn write(&mut self, _offset: i32, data: i32) {
            assert!(data >= 0, "malformed method");
            self.0.store(data, Ordering::Relaxed);
        }
    }

    impl IDeviceStateWithContext for FaultyEngine {
        fn create_context(&mut self) -> i64 {
            1
        }
        fn destroy_context(&mut self, id: i64) {
            panic!("no context {id}");
        }
        fn bind_context(&mut self, id: i64) {
            panic!("no context {id}");
        }
    }

    #[test]
    fn a_panicking_engine_does_not_cost_the_syncpoint_increments() {
        let sync = Arc::new(GpuSyncManager::new());
        let last_write = Arc::new(AtomicI32::new(0));
        let mut device = Host1xDevice::new(Arc::new(Host1xSyncAdapter(Arc::clone(&sync))));
        device.register_device_with_context(ClassId::Nvdec, FaultyEngine(Arc::clone(&last_write)));
        let mut worker = Host1xWorker::new(device);

        let mut words = vec![host1x_set_class(ClassId::Nvdec)];
        words.extend(host1x_thi_method(0x400, 1));
        words.extend(host1x_thi_method(0x300, u32::MAX));
        words.push(host1x_incr_syncpt_done(5));
        words.extend(host1x_thi_method(0x300, u32::MAX));
        words.extend(host1x_thi_method(0x400, 7));
        // `NonIncr` write of 3 words to Method1, which panics on the first of them.
        words.extend([(2 << 28) | (0x11 << 16) | 3, -1, 8, 9]);
        words.push(host1x_incr_syncpt_done(5));
        worker.process(Host1xWork::Submit {
            words: words.clone(),
            context_id: -1,
        });
        assert_eq!(sync.get_syncpoint_value(5), 2);
        assert_eq!(last_write.load(Ordering::Relaxed), 7);
        assert_eq!(worker.panics, 3);

        // Neither do panics outside of the commands.
        worker.process(Host1xWork::Submit {
            words,
            context_id: 1,
        });
        worker.process(Host1xWork::DestroyContext(1));
        assert_eq!(sync.get_syncpoint_value(5), 4);
        assert_eq!(worker.panics, 8);
    }

    #[test]
    fn out_of_range_syncpoints_are_ignored() {
        let sync = Arc::new(GpuSyncManager::new());
        let adapter = Host1xSyncAdapter(Arc::clone(&sync));
        assert_eq!(adapter.increment_syncpoint(192), 0);
        assert_eq!(adapter.get_syncpoint_value(255), 0);
        assert!(adapter.wait_on_syncpoint(192, 1, Duration::from_secs(60)));
        assert!(adapter.wait_on_syncpoint(5, 0, Duration::from_millis(1)));
        assert!(!adapter.wait_on_syncpoint(5, 1, Duration::from_millis(1)));

        let space = HostMappedAddressSpace::new(16);
        let executor = Host1xExecutor::new(space.memory_view(), Arc::clone(&sync));
        executor.submit(&[
            host1x_set_class(ClassId::Vic),
            host1x_incr_syncpt_done(200),
            host1x_incr_syncpt_done(5),
        ]);
        executor.submit(&[host1x_incr_syncpt_done(5)]);
        executor.stop();
        assert_eq!(sync.get_syncpoint_value(5), 2);
    }

    #[test]
    fn smmu_reuses_existing_mappings() {
        let space = HostMappedAddressSpace::new(16);
        let smmu = Host1xSmmu::new(space.memory_view());
        let first = smmu.map(0x4000_0000, 0x1_0000).unwrap();
        assert_eq!(u64::from(first), SMMU_BASE_VA);
        assert_eq!(smmu.map(0x4000_0000, 0x1_0000), Some(first));
        assert_eq!(smmu.map(0x4000_3000, 0x800), Some(first + 0x3000));
        assert_eq!(
            smmu.translate(u64::from(first) + 0x3010),
            Some((0x4000_3010, 0xCFF0))
        );
        assert_eq!(smmu.mapping_count(), 1);

        // Neither a range that exceeds the mapping nor one off its page grid is in it.
        assert_eq!(smmu.map(0x4000_F000, 0x1001), Some(first + 0x1_0000));
        assert_eq!(smmu.map(0x4000_0100, 0x1000), Some(first + 0x1_2000));
        assert_eq!(smmu.mapping_count(), 3);

        // Each of the three maps of the first range has to be undone.
        smmu.unmap(first);
        smmu.unmap(first + 0x3000);
        assert!(smmu.translate(u64::from(first)).is_some());
        smmu.unmap(first);
        assert_eq!(smmu.translate(u64::from(first)), None);
        smmu.unmap(first);
        assert_eq!(smmu.mapping_count(), 2);
    }

    #[test]
    fn smmu_reclaims_unmapped_ranges() {
        let space = HostMappedAddressSpace::new(16);
        let smmu = Host1xSmmu::new(space.memory_view());
        let free = |smmu: &Host1xSmmu| -> Vec<(u64, u64)> {
            let state = smmu.state.lock();
            state
                .free
                .iter()
                .map(|(&start, &size)| (start, size))
                .collect()
        };
        let map = |index: u64| smmu.map(0x4000_0000 + index * 0x10_0000, 0x1000).unwrap();
        let [a, b, c, d] = [0, 1, 2, 3].map(map);
        let rest = (u64::from(d) + 0x1000, SMMU_ARENA_SIZE - 0x4000);
        assert_eq!(free(&smmu), [rest]);

        // Apart from, behind, in front of, and between free ranges.
        smmu.unmap(a);
        assert_eq!(free(&smmu), [(a.into(), 0x1000), rest]);
        smmu.unmap(b);
        assert_eq!(free(&smmu), [(a.into(), 0x2000), rest]);
        smmu.unmap(d);
        assert_eq!(
            free(&smmu),
            [(a.into(), 0x2000), (d.into(), SMMU_ARENA_SIZE - 0x3000)]
        );
        smmu.unmap(c);
        assert_eq!(free(&smmu), [(SMMU_BASE_VA, SMMU_ARENA_SIZE)]);

        // A session that outlasts the address space many times over.
        for index in 0..100 {
            let dma_va = smmu.map(index << 32, 0x1000_0000).unwrap();
            assert_eq!(u64::from(dma_va), SMMU_BASE_VA);
            smmu.unmap(dma_va);
        }
    }

    #[test]
    fn smmu_preserves_live_mappings_when_full_and_reuses_after_unmap() {
        const SIZE: u64 = 0x1000_0000;
        let space = HostMappedAddressSpace::new(16);
        let smmu = Host1xSmmu::new(space.memory_view());
        let cpu_va = |index: u64| 0x10_0000_0000 + index * SIZE;
        // All but one page short of 15 * 256 MiB fits (14 x 256 MiB live mappings).
        let mut mapped = Vec::new();
        for index in 0..14 {
            mapped.push(smmu.map(cpu_va(index), SIZE).unwrap());
        }
        assert_eq!(smmu.mapping_count(), 14);

        // Once the arena is full of live mappings, a new allocation must fail
        // instead of evicting an in-use mapping out from under its caller.
        assert_eq!(smmu.map(cpu_va(14), SIZE), None);
        assert_eq!(smmu.mapping_count(), 14);
        for (index, &dma_va) in mapped.iter().enumerate() {
            assert_eq!(
                smmu.translate(u64::from(dma_va)),
                Some((cpu_va(index as u64), 0x1000_0000))
            );
        }

        // Unmapping one live range immediately returns its DMA address for reuse.
        let freed = mapped[0];
        smmu.unmap(freed);
        let reused = smmu.map(cpu_va(14), SIZE).unwrap();
        assert_eq!(reused, freed);
        assert_eq!(
            smmu.translate(u64::from(reused)),
            Some((cpu_va(14), 0x1000_0000))
        );

        // Sizes that cannot ever fit take no mapping down with them.
        assert_eq!(smmu.map(0, SMMU_ARENA_SIZE + 1), None);
        assert_eq!(smmu.map(0, u64::MAX), None);
        assert_eq!(smmu.map(u64::MAX - 0xFFF, 0x2000), None);
        assert_eq!(smmu.mapping_count(), 14);
    }

    #[test]
    fn nvdrv_unmap_command_buffer_and_free_release_smmu_ranges() {
        let mut space = HostMappedAddressSpace::new(64);
        let base = space.guest_base();
        space
            .map_heap(base, 64, KMemoryPermission::READ_AND_WRITE)
            .expect("map heap");
        let gpu = GpuExecutor::start_with(NullRenderer, space.memory_view());
        let mut nv = NvDrv::new()
            .with_syncpoints(gpu.syncpoints())
            .with_gpu(Arc::clone(&gpu) as Arc<dyn GpuChannelBackend>);
        let nvmap_fd = nv.open("/dev/nvmap").expect("open nvmap");
        let nvdec_fd = nv.open("/dev/nvhost-nvdec").expect("open nvdec");

        // Map handle 1, then explicitly UnmapCommandBuffer -> handle 2 reuses the exact DMA address.
        let (h1, dma1) = nvmap_alloc_and_map(&mut nv, nvmap_fd, nvdec_fd, base, 0x1000);
        let mut unmap = vec![0u8; 20];
        unmap[0..4].copy_from_slice(&1u32.to_le_bytes());
        unmap[12..16].copy_from_slice(&h1.to_le_bytes());
        assert_eq!(
            nv.ioctl(nvdec_fd, ioctl_code(0x00, 0x0a), &mut unmap),
            nv_result::SUCCESS
        );
        let (h2, dma2) = nvmap_alloc_and_map(&mut nv, nvmap_fd, nvdec_fd, base + 0x2000, 0x1000);
        assert_eq!(dma2, dma1, "UnmapCommandBuffer must release SMMU range");

        // Freeing handle 2 without explicit UnmapCommandBuffer also releases its SMMU range.
        let mut free = vec![0u8; 24];
        free[0..4].copy_from_slice(&h2.to_le_bytes());
        assert_eq!(nv.ioctl(nvmap_fd, 0x05, &mut free), nv_result::SUCCESS);
        let (_, dma3) = nvmap_alloc_and_map(&mut nv, nvmap_fd, nvdec_fd, base + 0x4000, 0x1000);
        assert_eq!(dma3, dma1, "NvMap::Free must release remaining SMMU range");
        gpu.stop();
    }

    /// Full E2E video pipeline through `nvdrv`: `/dev/nvhost-nvdec` decodes a
    /// real 64x64 red H.264 IDR slice into block-linear NV12, then `/dev/nvhost-vic`
    /// converts block-linear NV12 -> linear RGBA8 in guest RAM, incrementing real
    /// syncpoints at every stage.
    #[test]
    fn nvdrv_nvdec_and_vic_decode_and_composite_h264_to_rgba() {
        let mut space = HostMappedAddressSpace::new(512);
        let base = space.guest_base();
        space
            .map_heap(base, 512, KMemoryPermission::READ_AND_WRITE)
            .expect("map heap");
        let view = space.memory_view();

        let gpu = GpuExecutor::start_with(NullRenderer, view.clone());
        let syncpoints = gpu.syncpoints();
        let mut nv = NvDrv::new()
            .with_syncpoints(Arc::clone(&syncpoints))
            .with_gpu(Arc::clone(&gpu) as Arc<dyn GpuChannelBackend>);

        let nvmap_fd = nv.open("/dev/nvmap").expect("open nvmap");
        let ctrl_fd = nv.open("/dev/nvhost-ctrl").expect("open nvhost-ctrl");
        let nvdec_fd = nv.open("/dev/nvhost-nvdec").expect("open nvhost-nvdec");
        let vic_fd = nv.open("/dev/nvhost-vic").expect("open nvhost-vic");
        let wait_syncpt = |nv: &mut NvDrv, id: u32, thresh: u32| {
            let mut wait = [0u8; 16];
            wait[0..4].copy_from_slice(&id.to_le_bytes());
            wait[4..8].copy_from_slice(&thresh.to_le_bytes());
            wait[8..12].copy_from_slice(&(-1i32).to_le_bytes());
            assert_eq!(
                nv.ioctl(ctrl_fd, ioctl_code(0x00, 0x16), &mut wait),
                nv_result::SUCCESS
            );
        };

        // Allocate & map guest buffers for NVDEC + VIC + command streams.
        let idr = extract_idr_slice(RED_64X64_H264);
        let h264_setup = build_h264_setup(u32::try_from(idr.len()).unwrap());
        let vic_cfg = build_vic_config_nv12_to_rgba_64x64();

        let (setup_va, bits_va, luma_va, chroma_va, vic_cfg_va, rgba_va, cmd1_va, cmd2_va) = (
            base + 0x01_0000,
            base + 0x02_0000,
            base + 0x04_0000,
            base + 0x06_0000,
            base + 0x08_0000,
            base + 0x0A_0000,
            base + 0x0C_0000,
            base + 0x0D_0000,
        );
        view.write(setup_va, &h264_setup);
        view.write(bits_va, &idr);
        view.write(vic_cfg_va, &vic_cfg);

        let (_, setup_dma) = nvmap_alloc_and_map(&mut nv, nvmap_fd, nvdec_fd, setup_va, 0x1000);
        let (_, bits_dma) = nvmap_alloc_and_map(&mut nv, nvmap_fd, nvdec_fd, bits_va, 0x1000);
        let (_, luma_dma) = nvmap_alloc_and_map(&mut nv, nvmap_fd, nvdec_fd, luma_va, 0x10000);
        let (_, chroma_dma) = nvmap_alloc_and_map(&mut nv, nvmap_fd, nvdec_fd, chroma_va, 0x10000);
        let (_, vic_cfg_dma) = nvmap_alloc_and_map(&mut nv, nvmap_fd, vic_fd, vic_cfg_va, 0x1000);
        let (_, rgba_dma) = nvmap_alloc_and_map(&mut nv, nvmap_fd, vic_fd, rgba_va, 0x10000);
        let (cmd1_h, _) = nvmap_alloc_and_map(&mut nv, nvmap_fd, nvdec_fd, cmd1_va, 0x1000);
        let (cmd2_h, _) = nvmap_alloc_and_map(&mut nv, nvmap_fd, vic_fd, cmd2_va, 0x1000);

        // Query NVDEC syncpoint via GetSyncpoint.
        let mut sp = [0u8; 8];
        sp[0..4].copy_from_slice(&0u32.to_le_bytes());
        assert_eq!(
            nv.ioctl(nvdec_fd, ioctl_code(0x00, 0x02), &mut sp),
            nv_result::SUCCESS
        );
        let nvdec_sp = u32::from_le_bytes(sp[4..8].try_into().unwrap());
        assert_ne!(nvdec_sp, 0);

        // Build NVDEC Host1x command buffer: H.264 decode into (luma_dma, chroma_dma).
        let mut cmd1 = vec![host1x_set_class(ClassId::Nvdec)];
        cmd1.extend_from_slice(&host1x_thi_method(0x200, 3)); // ApplicationId::H264
        cmd1.extend_from_slice(&host1x_thi_method(0x404, setup_dma >> 8));
        cmd1.extend_from_slice(&host1x_thi_method(0x408, bits_dma >> 8));
        cmd1.extend_from_slice(&host1x_thi_method(0x430, luma_dma >> 8));
        cmd1.extend_from_slice(&host1x_thi_method(0x474, chroma_dma >> 8));
        cmd1.extend_from_slice(&host1x_thi_method(0x300, 0)); // Execute
        cmd1.push(host1x_incr_syncpt_done(nvdec_sp));
        let cmd1_bytes: Vec<u8> = cmd1.iter().flat_map(|w| w.to_le_bytes()).collect();
        view.write(cmd1_va, &cmd1_bytes);

        let thresh1 = submit_words(&mut nv, nvdec_fd, cmd1_h, &cmd1, nvdec_sp);
        wait_syncpt(&mut nv, nvdec_sp, thresh1);
        assert_eq!(syncpoints.read(nvdec_sp as usize), Some(thresh1));

        // Build VIC Host1x command buffer: composite NV12 -> linear RGBA8 at rgba_dma.
        let mut cmd2 = vec![host1x_set_class(ClassId::Vic)];
        cmd2.extend_from_slice(&host1x_thi_method(0x708, vic_cfg_dma >> 8));
        cmd2.extend_from_slice(&host1x_thi_method(0x400, luma_dma >> 8));
        cmd2.extend_from_slice(&host1x_thi_method(0x404, chroma_dma >> 8));
        cmd2.extend_from_slice(&host1x_thi_method(0x720, rgba_dma >> 8));
        cmd2.extend_from_slice(&host1x_thi_method(0x300, 0)); // Execute
        cmd2.push(host1x_incr_syncpt_done(nvdec_sp));
        let cmd2_bytes: Vec<u8> = cmd2.iter().flat_map(|w| w.to_le_bytes()).collect();
        view.write(cmd2_va, &cmd2_bytes);

        let thresh2 = submit_words(&mut nv, vic_fd, cmd2_h, &cmd2, nvdec_sp);
        wait_syncpt(&mut nv, nvdec_sp, thresh2);
        assert_eq!(syncpoints.read(nvdec_sp as usize), Some(thresh2));

        // Read back the composited RGBA8 pixel from guest RAM: must be solid RED!
        let mut px = [0u8; 4];
        view.read(rgba_va, &mut px);
        assert!(
            px[0] > 200 && px[1] < 30 && px[2] < 30 && px[3] == 255,
            "expected decoded+composited solid red RGBA pixel, got {px:?}"
        );
        gpu.stop();
    }
}
