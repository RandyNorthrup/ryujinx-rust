// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Persistence of the driver's `VkPipelineCache` objects (`vulkan_pso.bin`).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;
use parking_lot::{Mutex, RwLock, RwLockReadGuard, RwLockWriteGuard};

/// The device's `VkPipelineCache` objects and the one file they are saved to.
///
/// Both caches are owned by `VulkanDevice`, which destroys them after the last user
/// of this type is done. Either may be null, and is ignored then.
pub struct DriverPipelineCache {
    device: ash::Device,
    /// Cache for the pipelines only the render thread compiles.
    primary: vk::PipelineCache,
    /// Cache for compute pipelines and everything else compiled off the render thread.
    lto: vk::PipelineCache,
    /// Held shared while a compute pipeline is compiled against `lto`, and exclusively
    /// while `lto` is merged. Some drivers (NVIDIA) block a merge until the compiles
    /// using its sources are done, which can take half a minute.
    lto_in_use: RwLock<()>,
    /// Where to save, once known. Locked for the whole of a load or save, so two
    /// threads never write the file at once.
    path: Mutex<Option<PathBuf>>,
    /// Pipelines compiled this session.
    compiled: AtomicU64,
    /// Value of `compiled` covered by the last successful save of both caches.
    saved: AtomicU64,
}

impl DriverPipelineCache {
    /// Track both caches without a file yet.
    pub const fn new(
        device: ash::Device,
        primary: vk::PipelineCache,
        lto: vk::PipelineCache,
    ) -> Self {
        Self {
            device,
            primary,
            lto,
            lto_in_use: RwLock::new(()),
            path: Mutex::new(None),
            compiled: AtomicU64::new(0),
            saved: AtomicU64::new(0),
        }
    }

    /// Note a newly compiled pipeline.
    pub fn record_compiled(&self) {
        self.compiled.fetch_add(1, Ordering::AcqRel);
    }

    /// Pipelines compiled this session.
    pub fn compiled(&self) -> u64 {
        self.compiled.load(Ordering::Acquire)
    }

    /// Whether pipelines were compiled since the last successful save of both caches.
    pub fn has_unsaved(&self) -> bool {
        self.compiled() != self.saved.load(Ordering::Acquire)
    }

    /// Keep saves away from the LTO cache until the guard is dropped, because the
    /// calling thread compiles against it. Waits if it is being merged right now.
    pub fn begin_lto_compile(&self) -> RwLockReadGuard<'_, ()> {
        self.lto_in_use.read()
    }

    /// Like [`Self::begin_lto_compile`], but returns `None` instead of waiting. The
    /// render thread may compile without the guard; the save just takes longer then.
    pub fn try_begin_lto_compile(&self) -> Option<RwLockReadGuard<'_, ()>> {
        self.lto_in_use.try_read()
    }

    /// Load `path` into every cache and save there from now on. Drivers ignore data
    /// written by another driver or GPU.
    ///
    /// Merging needs exclusive access to the caches, so this has to run before
    /// pipelines are compiled from several threads.
    #[allow(clippy::significant_drop_tightening)] // Held on purpose, see `path`.
    pub fn open(&self, path: PathBuf) {
        let mut current = self.path.lock();
        if let Some(data) = std::fs::read(&path).ok().filter(|data| !data.is_empty()) {
            let info = vk::PipelineCacheCreateInfo::default().initial_data(&data);
            // SAFETY: `data` outlives the call.
            if let Ok(loaded) = unsafe { self.device.create_pipeline_cache(&info, None) } {
                for cache in [self.primary, self.lto] {
                    if cache != vk::PipelineCache::null() {
                        // SAFETY: both caches belong to this device and nothing else
                        // uses `cache` yet.
                        let _ = unsafe { self.device.merge_pipeline_caches(cache, &[loaded]) };
                    }
                }
                // SAFETY: `loaded` is not used after the merges.
                unsafe { self.device.destroy_pipeline_cache(loaded, None) };
            }
        }
        *current = Some(path);
    }

    /// Write everything compiled so far to the file. May be called from any thread,
    /// including while other threads compile.
    ///
    /// Never waits for a compute pipeline: if one is being compiled, the LTO cache is
    /// left for the next save, and [`Self::has_unsaved`] stays set.
    #[allow(clippy::significant_drop_tightening)] // Held on purpose, see `path`.
    pub fn save(&self) {
        let guard = self.path.lock();
        let Some(path) = guard.as_deref() else {
            return;
        };
        let compiled = self.compiled();
        let Some(lto_idle) = self.lto_in_use.try_write() else {
            self.write_without_lto(path);
            return;
        };
        if self
            .snapshot(Some(lto_idle), &[])
            .is_some_and(|data| write_file(path, &data))
        {
            self.saved.store(compiled, Ordering::Release);
        }
    }

    /// Like [`Self::save`], but always leaves the LTO cache out, and gives up if another
    /// thread is saving. For teardown while the driver is stuck in a compile.
    #[allow(clippy::significant_drop_tightening)] // Held on purpose, see `path`.
    pub fn save_without_lto(&self) {
        let Some(guard) = self.path.try_lock() else {
            return;
        };
        if let Some(path) = guard.as_deref() {
            self.write_without_lto(path);
        }
    }

    /// Add the primary cache to what the file at `path` already contains. Replacing it
    /// would lose the compute pipelines that earlier saves put there.
    fn write_without_lto(&self, path: &Path) {
        let existing = std::fs::read(path).unwrap_or_default();
        if let Some(data) = self.snapshot(None, &existing) {
            write_file(path, &data);
        }
    }

    /// Serialize `base` plus the contents of the primary cache, and of the LTO cache if
    /// given the guard proving that no compute pipeline is being compiled against it.
    ///
    /// They are merged into a temporary cache: Vulkan requires exclusive access only to
    /// the destination of a merge, so the sources can stay in use by compiling threads.
    fn snapshot(&self, lto_idle: Option<RwLockWriteGuard<'_, ()>>, base: &[u8]) -> Option<Vec<u8>> {
        let mut sources = vec![self.primary];
        if lto_idle.is_some() {
            sources.push(self.lto);
        }
        sources.retain(|&cache| cache != vk::PipelineCache::null());
        if sources.is_empty() {
            return None;
        }
        let info = vk::PipelineCacheCreateInfo::default().initial_data(base);
        // SAFETY: `base` outlives the call; destroyed below.
        let merged = unsafe { self.device.create_pipeline_cache(&info, None) }.ok()?;
        // SAFETY: `merged` is known to this thread only, and the sources are live.
        let result = unsafe { self.device.merge_pipeline_caches(merged, &sources) };
        // Compiles may go on while `merged` is serialized.
        drop(lto_idle);
        // SAFETY: `merged` is live and known to this thread only.
        let data = result.and_then(|()| unsafe { self.device.get_pipeline_cache_data(merged) });
        // SAFETY: `merged` is not used anymore.
        unsafe { self.device.destroy_pipeline_cache(merged, None) };
        data.ok().filter(|data| !data.is_empty())
    }
}

/// Replace the file at `path` with `data`, so that a crash leaves either the old or
/// the new contents behind.
fn write_file(path: &Path, data: &[u8]) -> bool {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let temp = path.with_extension(format!("{}.tmp", std::process::id()));
    if std::fs::write(&temp, data).is_ok() && std::fs::rename(&temp, path).is_ok() {
        return true;
    }
    let _ = std::fs::remove_file(&temp);
    std::fs::write(path, data).is_ok()
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use ash::vk;

    use super::{DriverPipelineCache, write_file};
    use crate::device::VulkanDevice;
    use crate::pipeline_cache::create_compute_pipeline;

    fn temp_dir(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("ryujinx_vk_{name}_{}", std::process::id()))
    }

    #[test]
    fn write_file_creates_folders_and_replaces_the_old_file() {
        let dir = temp_dir("write_file");
        let path = dir.join("shader").join("vulkan_pso.bin");
        assert!(write_file(&path, b"first"));
        assert!(write_file(&path, b"second"));
        assert_eq!(std::fs::read(&path).expect("file written"), b"second");
        let files = std::fs::read_dir(path.parent().expect("parent")).expect("folder");
        assert_eq!(files.count(), 1, "no temporary file left behind");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Compile a small compute pipeline against `cache` and throw it away.
    fn compile_compute(device: &VulkanDevice, cache: vk::PipelineCache) {
        let dev = device.device();
        let bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE)];
        let set_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        let module_info = vk::ShaderModuleCreateInfo::default().code(crate::shaders::FILL_COMP_SPV);
        // SAFETY: valid create infos; every object is destroyed below, unused by the GPU.
        unsafe {
            let set_layouts = [dev
                .create_descriptor_set_layout(&set_info, None)
                .expect("set layout")];
            let layout_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
            let layout = dev
                .create_pipeline_layout(&layout_info, None)
                .expect("pipeline layout");
            let module = dev
                .create_shader_module(&module_info, None)
                .expect("module");
            let pipeline =
                create_compute_pipeline(dev, cache, module, layout, None).expect("pipeline");
            dev.destroy_pipeline(pipeline, None);
            dev.destroy_shader_module(module, None);
            dev.destroy_pipeline_layout(layout, None);
            dev.destroy_descriptor_set_layout(set_layouts[0], None);
        }
    }

    #[test]
    fn saves_leave_out_a_busy_lto_cache_and_keep_what_the_file_has() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let dev = device.device();
        let new_cache = || {
            // SAFETY: valid create info; destroyed below.
            unsafe { dev.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) }
                .expect("pipeline cache")
        };
        let (primary, lto) = (new_cache(), new_cache());
        let cache = DriverPipelineCache::new(dev.clone(), primary, lto);
        let dir = temp_dir("busy_lto");
        let path = dir.join("vulkan_pso.bin");
        let file_len = || std::fs::metadata(&path).expect("file written").len();
        cache.open(path.clone());

        compile_compute(&device, lto);
        cache.record_compiled();
        cache.save();
        assert!(!cache.has_unsaved());
        let full_len = file_len();

        cache.record_compiled();
        let compiling = cache.begin_lto_compile();
        // Waiting for the compile would hang here, since this thread is the one doing it.
        cache.save();
        assert!(cache.has_unsaved(), "the LTO cache is still to be saved");
        assert!(file_len() >= full_len, "saved compute pipelines are kept");
        cache.save_without_lto();
        assert!(cache.has_unsaved());
        assert!(file_len() >= full_len, "saved compute pipelines are kept");
        drop(compiling);

        // Teardown does not wait for a save on another thread either.
        std::fs::remove_file(&path).expect("remove");
        let saving = cache.path.lock();
        cache.save_without_lto();
        drop(saving);
        assert!(!path.exists());

        cache.save();
        assert!(!cache.has_unsaved());
        assert!(file_len() >= full_len);

        // SAFETY: nothing uses the caches anymore.
        unsafe {
            dev.destroy_pipeline_cache(primary, None);
            dev.destroy_pipeline_cache(lto, None);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
