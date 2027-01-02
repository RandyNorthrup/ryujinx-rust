// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Cached Vulkan `VkDescriptorSetLayout`, `VkPipelineLayout`, and graphics /
//! compute `VkPipeline` objects.
//!
//! Port of C# `Ryujinx.Graphics.Vulkan.PipelineLayoutCache` +
//! `PipelineState` / `PipelineUid` caching: pipelines enable all 7 Vulkan 1.0
//! dynamic states (`VIEWPORT`, `SCISSOR`, `DEPTH_BIAS`, `BLEND_CONSTANTS`,
//! `STENCIL_COMPARE_MASK`, `STENCIL_WRITE_MASK`, `STENCIL_REFERENCE`) so
//! changing dynamic parameters never causes a pipeline-cache miss.

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::Hash;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender, TrySendError};
use std::sync::{Arc, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use ash::vk;
use parking_lot::{Condvar, Mutex, MutexGuard, RwLock, RwLockReadGuard};
use ryujinx_graphics_gal::{ResourceLayout, ResourceStages, ResourceType, ShaderStage};

use crate::cb_pool::DeferredResource;
use crate::compile_gate::{CompileGate, trim_process_heap};
use crate::compute_prewarm::ComputePrewarmer;
use crate::device::{
    BlendState, DepthStencilState, DynamicStateCaps, Eds3Features, ForegroundCompiles,
    RasterizerState, StepContext, VulkanDevice, VulkanError,
};
use crate::driver_cache::{CacheLease, DriverPipelineCache, PsoWork, VramPressure};
use crate::graphics_prewarm::GraphicsGplPrewarmer;
use crate::render_pass::{MAX_COLOR_ATTACHMENTS, RenderPassKey};

/// Optional directory env var for pre-compile SPIR-V + metadata crash dumps.
///
/// When set to a non-empty path, every graphics pipeline creation writes and
/// `sync_all()`s `<dir>/pre_compile_<seq>_<kind>.txt` and `.spv` immediately
/// before invoking `vkCreateGraphicsPipelines`, so a driver crash inside the
/// compiler leaves the exact offending SPIR-V binary on disk for `spirv-val`.
const DUMP_PRE_COMPILE_DIR_ENV: &str = "RYUJINX_VK_DUMP_PRE_COMPILE_DIR";

type PreCompileProgramSpirvEntries = Vec<(vk::ShaderStageFlags, Arc<[u8]>)>;
type PreCompileProgramSpirvMap = HashMap<u64, PreCompileProgramSpirvEntries>;

static PRE_COMPILE_MODULE_SPIRV: OnceLock<Mutex<HashMap<u64, Arc<[u8]>>>> = OnceLock::new();
static PRE_COMPILE_PROGRAM_SPIRV: OnceLock<Mutex<PreCompileProgramSpirvMap>> = OnceLock::new();
static PRE_COMPILE_DUMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[inline]
fn dump_pre_compile_dir() -> Option<&'static Path> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| {
        let path = std::env::var_os(DUMP_PRE_COMPILE_DIR_ENV)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)?;
        if let Err(err) = std::fs::create_dir_all(&path) {
            tracing::warn!(
                dir = %path.display(),
                %err,
                "failed to create RYUJINX_VK_DUMP_PRE_COMPILE_DIR"
            );
        }
        Some(path)
    })
    .as_deref()
}

/// Whether `RYUJINX_VK_DUMP_PRE_COMPILE_DIR` is enabled (cached in `OnceLock`
/// for zero overhead when unset).
#[inline]
pub(crate) fn pre_compile_dump_enabled() -> bool {
    dump_pre_compile_dir().is_some()
}

fn pre_compile_module_spirv_map() -> &'static Mutex<HashMap<u64, Arc<[u8]>>> {
    PRE_COMPILE_MODULE_SPIRV.get_or_init(|| Mutex::new(HashMap::new()))
}

fn pre_compile_program_spirv_map() -> &'static Mutex<PreCompileProgramSpirvMap> {
    PRE_COMPILE_PROGRAM_SPIRV.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Record the SPIR-V words backing `module` when `RYUJINX_VK_DUMP_PRE_COMPILE_DIR`
/// is enabled. No-op with zero allocation/locking when unset.
pub(crate) fn record_pre_compile_shader_module(module: vk::ShaderModule, spirv_words: &[u32]) {
    if !pre_compile_dump_enabled() {
        return;
    }
    record_pre_compile_shader_module_unconditional(module, spirv_words);
}

fn record_pre_compile_shader_module_unconditional(module: vk::ShaderModule, spirv_words: &[u32]) {
    let mut bytes = Vec::with_capacity(spirv_words.len().saturating_mul(4));
    for &word in spirv_words {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    pre_compile_module_spirv_map()
        .lock()
        .insert(vk::Handle::as_raw(module), Arc::from(bytes));
}

/// Forget the cached SPIR-V bytes for a destroyed/retired `VkShaderModule`.
pub(crate) fn forget_pre_compile_shader_module(module: vk::ShaderModule) {
    if !pre_compile_dump_enabled() {
        return;
    }
    if let Some(map) = PRE_COMPILE_MODULE_SPIRV.get() {
        map.lock().remove(&vk::Handle::as_raw(module));
    }
}

/// Whether fallback per-program SPIR-V bytes are already cached for `program_id`.
pub(crate) fn has_pre_compile_program_spirv(program_id: u64) -> bool {
    PRE_COMPILE_PROGRAM_SPIRV
        .get()
        .is_some_and(|map| map.lock().contains_key(&program_id))
}

/// Record per-stage SPIR-V bytes for `program_id` as a fallback lookup when
/// `RYUJINX_VK_DUMP_PRE_COMPILE_DIR` is enabled. No-op when unset.
pub(crate) fn record_pre_compile_program_spirv(
    program_id: u64,
    stages: impl IntoIterator<Item = (ShaderStage, Vec<u8>)>,
) {
    if !pre_compile_dump_enabled() {
        return;
    }
    let mut map = pre_compile_program_spirv_map().lock();
    map.entry(program_id).or_insert_with(|| {
        stages
            .into_iter()
            .map(|(stage, bytes)| (shader_stage_to_vk(stage), Arc::from(bytes)))
            .collect()
    });
}

/// Drop any cached per-program SPIR-V bytes when `program_id` is evicted.
pub(crate) fn forget_pre_compile_program_spirv(program_id: u64) {
    if !pre_compile_dump_enabled() {
        return;
    }
    if let Some(map) = PRE_COMPILE_PROGRAM_SPIRV.get() {
        map.lock().remove(&program_id);
    }
}

const fn pre_compile_stage_short_name(stage: vk::ShaderStageFlags) -> &'static str {
    match stage {
        vk::ShaderStageFlags::VERTEX => "vert",
        vk::ShaderStageFlags::TESSELLATION_CONTROL => "tesc",
        vk::ShaderStageFlags::TESSELLATION_EVALUATION => "tese",
        vk::ShaderStageFlags::GEOMETRY => "geom",
        vk::ShaderStageFlags::FRAGMENT => "frag",
        vk::ShaderStageFlags::COMPUTE => "comp",
        _ => "stage",
    }
}

fn write_and_sync_file(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write as _;
    let mut file = std::fs::File::create(path)?;
    file.write_all(bytes)?;
    file.flush()?;
    file.sync_all()
}

fn lookup_pre_compile_stage_spirv(
    program_id: u64,
    stage: vk::ShaderStageFlags,
    module: vk::ShaderModule,
) -> Option<Arc<[u8]>> {
    let raw = vk::Handle::as_raw(module);
    if let Some(bytes) = PRE_COMPILE_MODULE_SPIRV
        .get()
        .and_then(|map| map.lock().get(&raw).cloned())
    {
        return Some(bytes);
    }
    PRE_COMPILE_PROGRAM_SPIRV.get().and_then(|map| {
        map.lock().get(&program_id).and_then(|entries| {
            entries
                .iter()
                .find(|(flag, _)| *flag == stage)
                .map(|(_, bytes)| Arc::clone(bytes))
        })
    })
}

fn dump_pre_compile_to_dir(
    dir: &Path,
    seq: u64,
    kind: &str,
    program_id: u64,
    flags: vk::PipelineCreateFlags,
    stages: &[vk::PipelineShaderStageCreateInfo<'_>],
    extra_meta: &str,
) {
    use std::fmt::Write as _;

    let prefix = format!("pre_compile_{seq:06}_{kind}");
    let mut meta = String::with_capacity(256);
    let _ = writeln!(meta, "seq={seq}");
    let _ = writeln!(meta, "kind={kind}");
    let _ = writeln!(meta, "program_id={program_id}");
    let _ = writeln!(meta, "thread={:?}", std::thread::current().id());
    let _ = writeln!(meta, "flags={flags:?}");
    if !extra_meta.is_empty() {
        let _ = writeln!(meta, "{extra_meta}");
    }
    let _ = writeln!(meta, "stage_count={}", stages.len());

    for (idx, stage_info) in stages.iter().enumerate() {
        let flag = stage_info.stage;
        let module = stage_info.module;
        let stage_name = pre_compile_stage_short_name(flag);
        let spv_name = if stages.len() == 1 {
            format!("{prefix}.spv")
        } else {
            format!("{prefix}_{idx}_{stage_name}.spv")
        };
        if let Some(bytes) = lookup_pre_compile_stage_spirv(program_id, flag, module) {
            let spv_path = dir.join(&spv_name);
            match write_and_sync_file(&spv_path, &bytes) {
                Ok(()) => {
                    let _ = writeln!(
                        meta,
                        "stage[{idx}]={stage_name} vk_stage={flag:?} module=0x{:x} spv_file={spv_name} bytes={}",
                        vk::Handle::as_raw(module),
                        bytes.len(),
                    );
                }
                Err(err) => {
                    let _ = writeln!(
                        meta,
                        "stage[{idx}]={stage_name} vk_stage={flag:?} module=0x{:x} spv_file=WRITE_ERR({err}) bytes={}",
                        vk::Handle::as_raw(module),
                        bytes.len(),
                    );
                }
            }
        } else {
            let _ = writeln!(
                meta,
                "stage[{idx}]={stage_name} vk_stage={flag:?} module=0x{:x} spv_file=MISSING",
                vk::Handle::as_raw(module),
            );
        }
    }

    let txt_path = dir.join(format!("{prefix}.txt"));
    if let Err(err) = write_and_sync_file(&txt_path, meta.as_bytes()) {
        tracing::warn!(
            path = %txt_path.display(),
            %err,
            "failed to write pre-compile dump metadata"
        );
    }
}

#[inline]
pub(crate) fn maybe_dump_pre_compile(
    kind: &str,
    program_id: u64,
    flags: vk::PipelineCreateFlags,
    stages: &[vk::PipelineShaderStageCreateInfo<'_>],
    extra_meta: impl FnOnce() -> String,
) {
    let Some(dir) = dump_pre_compile_dir() else {
        return;
    };
    let seq = PRE_COMPILE_DUMP_SEQ.fetch_add(1, Ordering::Relaxed);
    dump_pre_compile_to_dir(dir, seq, kind, program_id, flags, stages, &extra_meta());
}

/// One binding declaration inside a descriptor set layout key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BindingSpec {
    /// Binding index within its descriptor set.
    pub binding: u32,
    /// Raw `VkDescriptorType` discriminant (for `Ord` + `Hash`).
    pub descriptor_type_raw: i32,
    /// Descriptor array count (usually 1).
    pub count: u32,
    /// Raw `VkShaderStageFlags` bitmask.
    pub stage_flags_raw: u32,
    /// Raw `VkImageViewType` declared in SPIR-V for image/sampler descriptors
    /// (defaults to `TYPE_2D`), used to pick the matching dummy view type for
    /// unbound slots (`VUID-vkCmdDraw-viewType-07752`).
    pub image_view_type_raw: i32,
}

impl BindingSpec {
    /// Build a binding spec from Vulkan types.
    #[must_use]
    pub const fn new(
        binding: u32,
        ty: vk::DescriptorType,
        count: u32,
        stages: vk::ShaderStageFlags,
    ) -> Self {
        Self {
            binding,
            descriptor_type_raw: ty.as_raw(),
            count,
            stage_flags_raw: stages.as_raw(),
            image_view_type_raw: vk::ImageViewType::TYPE_2D.as_raw(),
        }
    }

    /// The `vk::DescriptorType` for this binding.
    #[must_use]
    pub const fn descriptor_type(self) -> vk::DescriptorType {
        vk::DescriptorType::from_raw(self.descriptor_type_raw)
    }

    /// The `vk::ShaderStageFlags` for this binding.
    #[must_use]
    pub const fn stage_flags(self) -> vk::ShaderStageFlags {
        vk::ShaderStageFlags::from_raw(self.stage_flags_raw)
    }

    /// The `vk::ImageViewType` declared in SPIR-V for this image descriptor.
    #[must_use]
    pub const fn image_view_type(self) -> vk::ImageViewType {
        vk::ImageViewType::from_raw(self.image_view_type_raw)
    }
}

/// Key uniquely identifying a `VkPipelineLayout` and its `VkDescriptorSetLayout`s.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PipelineLayoutKey {
    /// Per-set sorted binding declarations.
    pub sets: Vec<Vec<BindingSpec>>,
}

impl PipelineLayoutKey {
    /// Build a canonical layout key from a GAL [`ResourceLayout`] emitted by
    /// `ShaderInfoBuilder` (4+ sets: Uniform=0, Storage=1, Texture=2, Image=3).
    ///
    /// Prefers `layout.set_usages` (the exact bindings statically referenced by
    /// the SPIR-V stages) over the full universal `layout.sets` superset so
    /// Set 0 stays within `maxPushDescriptors` (`VK_KHR_push_descriptor`) and
    /// unused descriptor slots/sets are never hashed, allocated, or written.
    #[must_use]
    pub fn from_resource_layout(layout: &ResourceLayout) -> Self {
        if !layout.set_usages.is_empty() {
            let mut sets = Vec::with_capacity(layout.set_usages.len());
            for (set_idx, set) in layout.set_usages.iter().enumerate() {
                let mut bindings: Vec<BindingSpec> = Vec::new();
                for usage in &set.usages {
                    let Ok(binding) = u32::try_from(usage.binding) else {
                        continue;
                    };
                    let count = u32::try_from(usage.array_length).unwrap_or(1).max(1);
                    let ty = resource_type_to_vk(usage.resource_type);
                    // Normalize Set 4+ bindless array stage masks to `ALL` so
                    // Vertex+Fragment, Fragment-only, and Compute shaders share
                    // identical `VkDescriptorSetLayout` handles and persistent sets.
                    let stages = if set_idx >= 4 {
                        vk::ShaderStageFlags::ALL
                    } else {
                        resource_stages_to_vk(usage.stages)
                    };
                    if let Some(existing) = bindings.iter_mut().find(|b| b.binding == binding) {
                        existing.stage_flags_raw |= stages.as_raw();
                        existing.count = existing.count.max(count);
                    } else {
                        bindings.push(BindingSpec::new(binding, ty, count, stages));
                    }
                }
                bindings.sort_unstable();
                sets.push(bindings);
            }
            return Self { sets };
        }
        let mut sets = Vec::with_capacity(layout.sets.len());
        for (set_idx, set) in layout.sets.iter().enumerate() {
            let mut bindings: Vec<BindingSpec> = Vec::new();
            for desc in &set.descriptors {
                let Ok(binding) = u32::try_from(desc.binding) else {
                    continue;
                };
                let count = u32::try_from(desc.count).unwrap_or(1).max(1);
                let ty = resource_type_to_vk(desc.resource_type);
                let stages = if set_idx >= 4 {
                    vk::ShaderStageFlags::ALL
                } else {
                    resource_stages_to_vk(desc.stages)
                };
                if let Some(existing) = bindings.iter_mut().find(|b| b.binding == binding) {
                    existing.stage_flags_raw |= stages.as_raw();
                    existing.count = existing.count.max(count);
                } else {
                    bindings.push(BindingSpec::new(binding, ty, count, stages));
                }
            }
            bindings.sort_unstable();
            sets.push(bindings);
        }
        Self { sets }
    }
}

/// Bindings a program can access, as bitmasks over binding indices.
///
/// The frontend leaves bindings from earlier programs in place, so consulting
/// these keeps stale buffers out of per-draw resolution, hazard marking, and
/// mirror-conflict checks. Bindings past the mask width count as used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayoutUsage {
    /// Uniform-buffer bindings.
    pub uniform_buffers: u128,
    /// Storage-buffer bindings.
    pub storage_buffers: u128,
    /// Uniform and storage texel-buffer bindings.
    pub texel_buffers: u128,
    /// Non-empty descriptor sets, by set index.
    pub sets: u64,
    /// Whether any storage image or storage texel buffer is declared.
    pub storage_images: bool,
}

impl LayoutUsage {
    /// Usage of a program without layout information: anything may be accessed.
    pub const ANY: Self = Self {
        uniform_buffers: u128::MAX,
        storage_buffers: u128::MAX,
        texel_buffers: u128::MAX,
        sets: u64::MAX,
        storage_images: true,
    };

    /// Whether `binding` is set in `mask`.
    #[inline]
    #[must_use]
    pub const fn has_binding(mask: u128, binding: u32) -> bool {
        binding >= u128::BITS || mask & (1u128 << binding) != 0
    }

    /// Whether descriptor set `set` is declared.
    #[inline]
    #[must_use]
    pub const fn has_set(&self, set: u32) -> bool {
        set >= u64::BITS || self.sets & (1u64 << set) != 0
    }

    /// Collect the usage declared by `key`.
    fn from_key(key: &PipelineLayoutKey) -> Self {
        let mut usage = Self {
            uniform_buffers: 0,
            storage_buffers: 0,
            texel_buffers: 0,
            sets: 0,
            storage_images: false,
        };
        for (set, specs) in key.sets.iter().enumerate() {
            if !specs.is_empty() && set < 64 {
                usage.sets |= 1u64 << set;
            }
            for spec in specs {
                let ty = spec.descriptor_type();
                usage.storage_images |= matches!(
                    ty,
                    vk::DescriptorType::STORAGE_IMAGE | vk::DescriptorType::STORAGE_TEXEL_BUFFER
                );
                let mask = match ty {
                    vk::DescriptorType::UNIFORM_BUFFER => &mut usage.uniform_buffers,
                    vk::DescriptorType::STORAGE_BUFFER => &mut usage.storage_buffers,
                    vk::DescriptorType::UNIFORM_TEXEL_BUFFER
                    | vk::DescriptorType::STORAGE_TEXEL_BUFFER => &mut usage.texel_buffers,
                    _ => continue,
                };
                let end = spec
                    .binding
                    .saturating_add(spec.count.max(1))
                    .min(u128::BITS);
                for binding in spec.binding..end {
                    *mask |= 1u128 << binding;
                }
            }
        }
        usage
    }
}

/// Inline sampled/storage image bindings declared in sets 0..4 of a pipeline layout.
///
/// Textures bound for earlier programs stay in place, and transitioning those would
/// split render passes for nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InlineImageUsage {
    /// Bindings accessed as sampled images or samplers.
    pub sampled: [u128; 2],
    /// Bindings accessed as storage images.
    pub storage: u128,
}

impl InlineImageUsage {
    /// Usage of a program without layout information.
    pub const ANY: Self = Self {
        sampled: [u128::MAX; 2],
        storage: u128::MAX,
    };

    /// Collect the inline image usage declared by `key`.
    #[must_use]
    pub(crate) fn from_key(key: &PipelineLayoutKey) -> Self {
        let mut usage = Self {
            sampled: [0; 2],
            storage: 0,
        };
        for spec in key.sets.iter().take(4).flatten() {
            let end = spec.binding.saturating_add(spec.count.max(1));
            match spec.descriptor_type() {
                vk::DescriptorType::COMBINED_IMAGE_SAMPLER | vk::DescriptorType::SAMPLED_IMAGE => {
                    for binding in spec.binding..end.min(2 * u128::BITS) {
                        usage.sampled[(binding / u128::BITS) as usize] |=
                            1u128 << (binding % u128::BITS);
                    }
                }
                vk::DescriptorType::STORAGE_IMAGE => {
                    for binding in spec.binding..end.min(u128::BITS) {
                        usage.storage |= 1u128 << binding;
                    }
                }
                _ => {}
            }
        }
        usage
    }

    /// Whether `binding` is accessed as a sampled image or combined sampler.
    #[inline]
    #[must_use]
    pub(crate) const fn uses_sampled(&self, binding: u32) -> bool {
        binding >= 2 * u128::BITS
            || self.sampled[(binding / u128::BITS) as usize] & (1u128 << (binding % u128::BITS))
                != 0
    }

    /// Whether `binding` is accessed as a storage image.
    #[inline]
    #[must_use]
    pub(crate) const fn uses_storage(&self, binding: u32) -> bool {
        LayoutUsage::has_binding(self.storage, binding)
    }
}

/// Flat per-descriptor entry passed to `vkUpdateDescriptorSetWithTemplate`
/// for Set-2 image/sampler/texel-buffer updates.
#[repr(C)]
#[derive(Clone, Copy)]
pub union Set2TemplateData {
    /// Image/sampler descriptor payload (`COMBINED_IMAGE_SAMPLER`,
    /// `SAMPLED_IMAGE`, `SAMPLER`, `STORAGE_IMAGE`).
    pub image: vk::DescriptorImageInfo,
    /// Texel buffer view payload (`UNIFORM_TEXEL_BUFFER`,
    /// `STORAGE_TEXEL_BUFFER`).
    pub buffer_view: vk::BufferView,
}

/// Maximum number of flat [`Set2TemplateData`] slots eligible for a cached
/// Set-2 `VkDescriptorUpdateTemplate`.
const MAX_SET2_TEMPLATE_SLOTS: usize = 256;

/// Cached pipeline layout entry owning its `VkPipelineLayout` and per-set
/// `VkDescriptorSetLayout` handles.
pub struct PipelineLayoutEntry {
    /// The canonical key that built this entry.
    pub key: PipelineLayoutKey,
    /// Per-set descriptor set layouts (index == set index).
    pub set_layouts: Vec<vk::DescriptorSetLayout>,
    /// Whether each set layout was created with `UPDATE_AFTER_BIND_POOL` (so
    /// descriptor sets for that set must come from an `UPDATE_AFTER_BIND` pool).
    pub set_update_after_bind: Vec<bool>,
    /// Whether each set layout uses `VARIABLE_DESCRIPTOR_COUNT` on its single
    /// large bindless array binding (so allocation chains
    /// `VkDescriptorSetVariableDescriptorCountAllocateInfo` with the active
    /// high-water slot count rather than reserving the full upper bound).
    pub set_variable_count: Vec<bool>,
    /// Whether set 0 was created with `VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR`
    /// so `vkCmdPushDescriptorSetKHR` replaces per-draw pool allocations.
    pub set0_is_push_descriptor: bool,
    /// Whether set 0 uses the layout shared by all programs that only read single
    /// uniform buffers, which declares more bindings than `key` lists.
    pub set0_is_shared: bool,
    /// Set 0 bindings below 32 that the shaders read, as a bitmask.
    pub set0_binding_mask: u32,
    /// Which bindings the shaders behind this layout can actually access.
    pub usage: LayoutUsage,
    /// Precomputed inline sampled/storage image bindings in sets 0..4.
    pub inline_images: InlineImageUsage,
    /// Optional Vulkan 1.1 `VkDescriptorUpdateTemplate` for Set 1
    /// (`STORAGE_BUFFER`), matching `key.sets[1]` in spec iteration order using
    /// flat `vk::DescriptorBufferInfo` slots.
    pub set1_update_template: vk::DescriptorUpdateTemplate,
    /// Total `vk::DescriptorBufferInfo` slots expected by `set1_update_template` (`0` when null).
    pub set1_template_slots: usize,
    /// Optional Vulkan 1.1 `VkDescriptorUpdateTemplate` for Set 2
    /// (images/samplers/texel buffers), matching `key.sets[2]` in spec iteration
    /// order using [`Set2TemplateData`] slots.
    pub set2_update_template: vk::DescriptorUpdateTemplate,
    /// Total [`Set2TemplateData`] slots expected by `set2_update_template` (`0` when null).
    pub set2_template_slots: usize,
    /// Optional Vulkan 1.1 `VkDescriptorUpdateTemplate` for Set 3
    /// (storage images/texel buffers), matching `key.sets[3]` in spec iteration
    /// order using [`Set2TemplateData`] slots.
    pub set3_update_template: vk::DescriptorUpdateTemplate,
    /// Total [`Set2TemplateData`] slots expected by `set3_update_template` (`0` when null).
    pub set3_template_slots: usize,
    /// Bitmask of Set-2 descriptor binding indices (`0..256`) declared by the layout.
    pub set2_binding_mask: [u128; 2],
    /// True when any Set-2 descriptor binding index is `>= 256`.
    pub set2_binding_overflow: bool,
    /// Precomputed per-set `(descriptor_type, count)` descriptor pool
    /// requirements for fixed-size layouts, avoiding per-allocation scans of
    /// `key.sets`.
    pub set_required_counts: Vec<Box<[(vk::DescriptorType, u32)]>>,
    /// The combined Vulkan pipeline layout.
    pub pipeline_layout: vk::PipelineLayout,
}

/// Per-stage/per-set non-`UPDATE_AFTER_BIND` descriptor ceilings.
///
/// Derived from `VkPhysicalDeviceLimits` and capped to standard pool friendly
/// bounds for inline sets `0..=3` so inline descriptor arrays stay eligible for
/// persistent pools.
#[derive(Clone, Copy, Debug)]
pub struct NonUabDescriptorLimits {
    /// Max non-UAB samplers per set/stage.
    pub samplers: u32,
    /// Max non-UAB sampled images / texel buffers per set/stage.
    pub sampled_images: u32,
    /// Max non-UAB storage images / storage texel buffers per set/stage.
    pub storage_images: u32,
    /// Max non-UAB uniform buffers per set/stage.
    pub ubos: u32,
    /// Max non-UAB storage buffers per set/stage.
    pub ssbos: u32,
}

impl NonUabDescriptorLimits {
    /// Conservative Vulkan 1.0 baseline limits (used for Set 4+ bindless arrays
    /// so large arrays still receive `UPDATE_AFTER_BIND` + `VARIABLE_DESCRIPTOR_COUNT`).
    pub const CONSERVATIVE: Self = Self {
        samplers: 16,
        sampled_images: 16,
        storage_images: 8,
        ubos: 12,
        ssbos: 8,
    };

    /// Derive inline non-UAB limits from `VkPhysicalDeviceLimits`, bounded to
    /// `256` descriptors per type so standard descriptor pools stay compact.
    #[must_use]
    pub fn from_vk_limits(limits: &vk::PhysicalDeviceLimits) -> Self {
        const INLINE_CAP: u32 = 256;
        Self {
            samplers: limits
                .max_per_stage_descriptor_samplers
                .min(limits.max_descriptor_set_samplers)
                .clamp(16, INLINE_CAP),
            sampled_images: limits
                .max_per_stage_descriptor_sampled_images
                .min(limits.max_descriptor_set_sampled_images)
                .clamp(16, INLINE_CAP),
            storage_images: limits
                .max_per_stage_descriptor_storage_images
                .min(limits.max_descriptor_set_storage_images)
                .clamp(8, INLINE_CAP),
            ubos: limits
                .max_per_stage_descriptor_uniform_buffers
                .min(limits.max_descriptor_set_uniform_buffers)
                .clamp(12, INLINE_CAP),
            ssbos: limits
                .max_per_stage_descriptor_storage_buffers
                .min(limits.max_descriptor_set_storage_buffers)
                .clamp(8, INLINE_CAP),
        }
    }
}

/// Cache key for a Vulkan 1.1 Set-2 descriptor update template.
type Set2TemplateKey = (vk::DescriptorSetLayout, Vec<(u32, i32, u32)>);

/// Cache of `VkDescriptorSetLayout` and `VkPipelineLayout` objects.
#[derive(Default)]
pub struct PipelineLayoutCache {
    descriptor_update_templates_supported: bool,
    set_layouts: HashMap<(bool, bool, bool, Vec<BindingSpec>), vk::DescriptorSetLayout>,
    set2_templates: HashMap<Set2TemplateKey, vk::DescriptorUpdateTemplate>,
    pipeline_layouts: HashMap<PipelineLayoutKey, Arc<PipelineLayoutEntry>>,
}

/// Number of uniform buffers in the shared Set 0 push descriptor layout, at most.
const SHARED_SET0_BINDINGS: u32 = 32;

/// `stages` widened to all graphics stages and/or compute, whichever it includes, so
/// that programs share set layouts no matter which of their stages reads a binding.
fn widened_stages(stages: vk::ShaderStageFlags) -> vk::ShaderStageFlags {
    if stages == vk::ShaderStageFlags::COMPUTE {
        stages
    } else {
        stages | vk::ShaderStageFlags::ALL_GRAPHICS
    }
}

/// The bindings of the Set 0 push descriptor layout shared by all programs whose
/// `bindings` are single uniform buffers, or `None` if these do not fit it.
fn shared_set0_bindings(
    bindings: &[BindingSpec],
    max_push_descriptors: u32,
    limits: NonUabDescriptorLimits,
) -> Option<Vec<BindingSpec>> {
    let count = max_push_descriptors.min(SHARED_SET0_BINDINGS);
    let fits = count <= limits.ubos
        && bindings.iter().all(|b| {
            b.descriptor_type() == vk::DescriptorType::UNIFORM_BUFFER
                && b.count == 1
                && b.binding < count
        });
    let stages = bindings
        .iter()
        .fold(vk::ShaderStageFlags::empty(), |all, b| {
            all | b.stage_flags()
        });
    fits.then(|| {
        (0..count)
            .map(|binding| {
                BindingSpec::new(
                    binding,
                    vk::DescriptorType::UNIFORM_BUFFER,
                    1,
                    widened_stages(stages),
                )
            })
            .collect()
    })
}

/// Returns `true` if `bindings` exceed `limits`, so the layout must use an
/// `UPDATE_AFTER_BIND` descriptor pool. Small arrays stay in regular pools to
/// preserve the finite device-global `maxUpdateAfterBindDescriptorsInAllPools`
/// heap (1M on Intel) and keep inline sets eligible for cross-frame caching.
fn bindings_exceed_non_uab_limits(
    bindings: &[BindingSpec],
    limits: NonUabDescriptorLimits,
) -> bool {
    let mut samplers = 0u32;
    let mut sampled_images = 0u32;
    let mut storage_images = 0u32;
    let mut ubos = 0u32;
    let mut ssbos = 0u32;
    for b in bindings {
        let c = b.count.max(1);
        match b.descriptor_type() {
            vk::DescriptorType::COMBINED_IMAGE_SAMPLER => {
                samplers = samplers.saturating_add(c);
                sampled_images = sampled_images.saturating_add(c);
            }
            vk::DescriptorType::SAMPLER => {
                samplers = samplers.saturating_add(c);
            }
            vk::DescriptorType::SAMPLED_IMAGE | vk::DescriptorType::UNIFORM_TEXEL_BUFFER => {
                sampled_images = sampled_images.saturating_add(c);
            }
            vk::DescriptorType::STORAGE_IMAGE | vk::DescriptorType::STORAGE_TEXEL_BUFFER => {
                storage_images = storage_images.saturating_add(c);
            }
            vk::DescriptorType::UNIFORM_BUFFER => {
                ubos = ubos.saturating_add(c);
            }
            vk::DescriptorType::STORAGE_BUFFER => {
                ssbos = ssbos.saturating_add(c);
            }
            _ => {}
        }
    }
    samplers > limits.samplers
        || sampled_images > limits.sampled_images
        || storage_images > limits.storage_images
        || ubos > limits.ubos
        || ssbos > limits.ssbos
}

impl PipelineLayoutCache {
    /// Create a pipeline layout cache, optionally enabling Vulkan 1.1
    /// `VkDescriptorUpdateTemplate` creation for standard Set-2 layouts.
    #[must_use]
    pub fn new(descriptor_update_templates_supported: bool) -> Self {
        Self {
            descriptor_update_templates_supported,
            ..Self::default()
        }
    }

    /// Compute a Vulkan 1.1 `VkDescriptorUpdateTemplate` for a pure-`STORAGE_BUFFER`
    /// Set-1 layout matching `specs` in exact iteration order with flat
    /// `vk::DescriptorBufferInfo` entries.
    fn build_set1_template(
        &mut self,
        device: &ash::Device,
        specs: &[BindingSpec],
        set1_dsl: vk::DescriptorSetLayout,
        use_uab: bool,
        use_var: bool,
    ) -> (vk::DescriptorUpdateTemplate, usize) {
        if !self.descriptor_update_templates_supported || specs.is_empty() || use_uab || use_var {
            return (vk::DescriptorUpdateTemplate::null(), 0);
        }
        let mut total_slots = 0usize;
        for spec in specs {
            if spec.descriptor_type() != vk::DescriptorType::STORAGE_BUFFER {
                return (vk::DescriptorUpdateTemplate::null(), 0);
            }
            total_slots = total_slots.saturating_add(spec.count.max(1) as usize);
        }
        if total_slots == 0 || total_slots > MAX_SET2_TEMPLATE_SLOTS {
            return (vk::DescriptorUpdateTemplate::null(), 0);
        }
        let tmpl_sig: Vec<(u32, i32, u32)> = specs
            .iter()
            .map(|s| (s.binding, s.descriptor_type_raw, s.count.max(1)))
            .collect();
        let tmpl_key = (set1_dsl, tmpl_sig);
        if let Some(&existing) = self.set2_templates.get(&tmpl_key) {
            return (existing, total_slots);
        }
        let slot_stride = std::mem::size_of::<vk::DescriptorBufferInfo>();
        let mut cursor = 0usize;
        let entries: Vec<vk::DescriptorUpdateTemplateEntry> = specs
            .iter()
            .map(|spec| {
                let count = spec.count.max(1);
                let entry = vk::DescriptorUpdateTemplateEntry::default()
                    .dst_binding(spec.binding)
                    .dst_array_element(0)
                    .descriptor_count(count)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .offset(cursor * slot_stride)
                    .stride(slot_stride);
                cursor += count as usize;
                entry
            })
            .collect();
        let tmpl_info = vk::DescriptorUpdateTemplateCreateInfo::default()
            .descriptor_update_entries(&entries)
            .template_type(vk::DescriptorUpdateTemplateType::DESCRIPTOR_SET)
            .descriptor_set_layout(set1_dsl);
        // SAFETY: `set1_dsl` is live and `entries` match its bindings;
        // destroyed in `PipelineLayoutCache::destroy` before `set_layouts`.
        let Ok(created) = (unsafe { device.create_descriptor_update_template(&tmpl_info, None) })
        else {
            return (vk::DescriptorUpdateTemplate::null(), 0);
        };
        self.set2_templates.insert(tmpl_key, created);
        (created, total_slots)
    }

    /// Compute the Set-2 binding bitmask and (when Vulkan 1.1 templates are enabled
    /// and the image/sampler/texel bindings are eligible) look up or create a cached
    /// `VkDescriptorUpdateTemplate` matching `specs` in exact iteration order.
    fn build_set2_template(
        &mut self,
        device: &ash::Device,
        specs: &[BindingSpec],
        set2_dsl: vk::DescriptorSetLayout,
        use_uab: bool,
        use_var: bool,
    ) -> ([u128; 2], bool, vk::DescriptorUpdateTemplate, usize) {
        let mut mask = [0u128; 2];
        let mut overflow = false;
        let mut total_slots = 0usize;
        let mut eligible =
            self.descriptor_update_templates_supported && !specs.is_empty() && !use_uab && !use_var;
        for spec in specs {
            let count = spec.count.max(1);
            let end = spec.binding.saturating_add(count);
            if end > 256 {
                overflow = true;
            }
            for b in spec.binding..end.min(256) {
                if b < 128 {
                    mask[0] |= 1u128 << b;
                } else {
                    mask[1] |= 1u128 << (b - 128);
                }
            }
            if !matches!(
                spec.descriptor_type(),
                vk::DescriptorType::COMBINED_IMAGE_SAMPLER
                    | vk::DescriptorType::SAMPLED_IMAGE
                    | vk::DescriptorType::SAMPLER
                    | vk::DescriptorType::STORAGE_IMAGE
                    | vk::DescriptorType::UNIFORM_TEXEL_BUFFER
                    | vk::DescriptorType::STORAGE_TEXEL_BUFFER
            ) {
                eligible = false;
            }
            total_slots = total_slots.saturating_add(count as usize);
        }
        if !eligible || total_slots == 0 || total_slots > MAX_SET2_TEMPLATE_SLOTS {
            return (mask, overflow, vk::DescriptorUpdateTemplate::null(), 0);
        }
        let tmpl_sig: Vec<(u32, i32, u32)> = specs
            .iter()
            .map(|s| (s.binding, s.descriptor_type_raw, s.count.max(1)))
            .collect();
        let tmpl_key = (set2_dsl, tmpl_sig);
        if let Some(&existing) = self.set2_templates.get(&tmpl_key) {
            return (mask, overflow, existing, total_slots);
        }
        let slot_stride = std::mem::size_of::<Set2TemplateData>();
        let mut cursor = 0usize;
        let entries: Vec<vk::DescriptorUpdateTemplateEntry> = specs
            .iter()
            .map(|spec| {
                let count = spec.count.max(1);
                let entry = vk::DescriptorUpdateTemplateEntry::default()
                    .dst_binding(spec.binding)
                    .dst_array_element(0)
                    .descriptor_count(count)
                    .descriptor_type(spec.descriptor_type())
                    .offset(cursor * slot_stride)
                    .stride(slot_stride);
                cursor += count as usize;
                entry
            })
            .collect();
        let tmpl_info = vk::DescriptorUpdateTemplateCreateInfo::default()
            .descriptor_update_entries(&entries)
            .template_type(vk::DescriptorUpdateTemplateType::DESCRIPTOR_SET)
            .descriptor_set_layout(set2_dsl);
        // SAFETY: `set2_dsl` is live and `entries` match its bindings;
        // destroyed in `PipelineLayoutCache::destroy` before `set_layouts`.
        let Ok(created) = (unsafe { device.create_descriptor_update_template(&tmpl_info, None) })
        else {
            return (mask, overflow, vk::DescriptorUpdateTemplate::null(), 0);
        };
        self.set2_templates.insert(tmpl_key, created);
        (mask, overflow, created, total_slots)
    }

    /// Get or create a [`PipelineLayoutEntry`] for `key`.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if layout creation fails.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn get_or_create(
        &mut self,
        device: &ash::Device,
        key: PipelineLayoutKey,
        update_after_bind_supported: bool,
        partially_bound_supported: bool,
        variable_count_supported: bool,
        max_push_descriptors: u32,
        inline_non_uab_limits: NonUabDescriptorLimits,
    ) -> Result<Arc<PipelineLayoutEntry>, VulkanError> {
        if let Some(entry) = self.pipeline_layouts.get(&key) {
            return Ok(Arc::clone(entry));
        }

        let mut set_layouts = Vec::with_capacity(key.sets.len());
        let mut set_update_after_bind = Vec::with_capacity(key.sets.len());
        let mut set_variable_count = Vec::with_capacity(key.sets.len());
        let mut set0_is_push_descriptor = false;
        let mut set0_is_shared = false;
        // Every stage counts all bindings of sets 1 to 3 once their stages are widened.
        // Skip on macOS/MoltenVK so fragment-only buffers do not consume scarce
        // vertex-stage Metal buffer slots on non-Apple GPUs (AMD Polaris / Intel Mac).
        let inline_bindings: Vec<BindingSpec> =
            key.sets.iter().skip(1).take(3).flatten().copied().collect();
        let widen_inline_stages = !cfg!(target_os = "macos")
            && !bindings_exceed_non_uab_limits(&inline_bindings, inline_non_uab_limits);
        for (set_idx, bindings) in key.sets.iter().enumerate() {
            let has_array = bindings.iter().any(|b| b.count > 1);
            let non_uab_limits = if set_idx < 4 {
                inline_non_uab_limits
            } else {
                NonUabDescriptorLimits::CONSERVATIVE
            };
            let use_uab = update_after_bind_supported
                && has_array
                && bindings_exceed_non_uab_limits(bindings, non_uab_limits);
            let use_var = set_idx >= 4
                && use_uab
                && variable_count_supported
                && bindings.len() == 1
                && bindings[0].count > 8192
                && matches!(
                    bindings[0].descriptor_type(),
                    vk::DescriptorType::COMBINED_IMAGE_SAMPLER
                        | vk::DescriptorType::SAMPLED_IMAGE
                        | vk::DescriptorType::SAMPLER
                        | vk::DescriptorType::STORAGE_IMAGE
                        | vk::DescriptorType::UNIFORM_TEXEL_BUFFER
                        | vk::DescriptorType::STORAGE_TEXEL_BUFFER
                );
            let total_descs: u32 = bindings
                .iter()
                .map(|b| b.count.max(1))
                .fold(0u32, u32::saturating_add);
            let use_push = set_idx == 0
                && max_push_descriptors > 0
                && !bindings.is_empty()
                && !has_array
                && !use_uab
                && total_descs <= max_push_descriptors;
            if use_push {
                set0_is_push_descriptor = true;
            }
            set_update_after_bind.push(use_uab);
            set_variable_count.push(use_var);
            // The key keeps the exact bindings, which are all that descriptors get
            // written for. The layout may declare more to be shared between programs.
            let shared_set0 = use_push
                .then(|| {
                    shared_set0_bindings(bindings, max_push_descriptors, inline_non_uab_limits)
                })
                .flatten();
            set0_is_shared |= shared_set0.is_some();
            let bindings = shared_set0.unwrap_or_else(|| {
                let mut bindings = bindings.clone();
                if (1..4).contains(&set_idx) && widen_inline_stages {
                    for b in &mut bindings {
                        b.stage_flags_raw = widened_stages(b.stage_flags()).as_raw();
                    }
                }
                bindings
            });
            let cache_key = (use_push, use_uab, use_var, bindings.clone());
            let dsl = if let Some(&existing) = self.set_layouts.get(&cache_key) {
                existing
            } else {
                let vk_bindings: Vec<vk::DescriptorSetLayoutBinding> = bindings
                    .iter()
                    .map(|b| {
                        vk::DescriptorSetLayoutBinding::default()
                            .binding(b.binding)
                            .descriptor_type(b.descriptor_type())
                            .descriptor_count(b.count)
                            .stage_flags(b.stage_flags())
                    })
                    .collect();
                let need_binding_flags =
                    !use_push && (use_uab || use_var || (has_array && partially_bound_supported));
                let binding_flags: Vec<vk::DescriptorBindingFlags> = if need_binding_flags {
                    bindings
                        .iter()
                        .map(|b| {
                            if b.count > 1 {
                                let mut f = if use_uab {
                                    match b.descriptor_type() {
                                        vk::DescriptorType::COMBINED_IMAGE_SAMPLER
                                        | vk::DescriptorType::SAMPLED_IMAGE
                                        | vk::DescriptorType::SAMPLER
                                        | vk::DescriptorType::STORAGE_IMAGE
                                        | vk::DescriptorType::UNIFORM_TEXEL_BUFFER
                                        | vk::DescriptorType::STORAGE_TEXEL_BUFFER => {
                                            vk::DescriptorBindingFlags::UPDATE_AFTER_BIND
                                        }
                                        _ => vk::DescriptorBindingFlags::empty(),
                                    }
                                } else {
                                    vk::DescriptorBindingFlags::empty()
                                };
                                if partially_bound_supported {
                                    f |= vk::DescriptorBindingFlags::PARTIALLY_BOUND;
                                }
                                if use_var {
                                    f |= vk::DescriptorBindingFlags::VARIABLE_DESCRIPTOR_COUNT;
                                }
                                f
                            } else {
                                vk::DescriptorBindingFlags::empty()
                            }
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                let mut flags_info = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default()
                    .binding_flags(&binding_flags);
                let mut dsl_info =
                    vk::DescriptorSetLayoutCreateInfo::default().bindings(&vk_bindings);
                if use_push {
                    dsl_info =
                        dsl_info.flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR);
                } else if use_uab {
                    dsl_info =
                        dsl_info.flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL);
                }
                if need_binding_flags {
                    dsl_info = dsl_info.push_next(&mut flags_info);
                }
                // SAFETY: valid create info; destroyed in `PipelineLayoutCache::destroy`.
                let created = unsafe { device.create_descriptor_set_layout(&dsl_info, None) }?;
                self.set_layouts.insert(cache_key, created);
                created
            };
            set_layouts.push(dsl);
        }

        let pl_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
        // SAFETY: all `set_layouts` are live; destroyed in `PipelineLayoutCache::destroy`.
        let pipeline_layout = unsafe { device.create_pipeline_layout(&pl_info, None) }?;

        let set0_binding_mask = key
            .sets
            .iter()
            .take(1)
            .flatten()
            .filter(|b| b.binding < u32::BITS)
            .fold(0, |mask, b| mask | (1u32 << b.binding));
        let (set1_update_template, set1_template_slots) =
            if let (Some(specs), Some(&set1_dsl)) = (key.sets.get(1), set_layouts.get(1)) {
                self.build_set1_template(
                    device,
                    specs,
                    set1_dsl,
                    set_update_after_bind.get(1).copied().unwrap_or(false),
                    set_variable_count.get(1).copied().unwrap_or(false),
                )
            } else {
                (vk::DescriptorUpdateTemplate::null(), 0)
            };
        let (set2_binding_mask, set2_binding_overflow, set2_update_template, set2_template_slots) =
            if let (Some(specs), Some(&set2_dsl)) = (key.sets.get(2), set_layouts.get(2)) {
                self.build_set2_template(
                    device,
                    specs,
                    set2_dsl,
                    set_update_after_bind.get(2).copied().unwrap_or(false),
                    set_variable_count.get(2).copied().unwrap_or(false),
                )
            } else {
                ([0u128; 2], false, vk::DescriptorUpdateTemplate::null(), 0)
            };
        let (_, _, set3_update_template, set3_template_slots) =
            if let (Some(specs), Some(&set3_dsl)) = (key.sets.get(3), set_layouts.get(3)) {
                self.build_set2_template(
                    device,
                    specs,
                    set3_dsl,
                    set_update_after_bind.get(3).copied().unwrap_or(false),
                    set_variable_count.get(3).copied().unwrap_or(false),
                )
            } else {
                ([0u128; 2], false, vk::DescriptorUpdateTemplate::null(), 0)
            };
        let set_required_counts: Vec<Box<[(vk::DescriptorType, u32)]>> = key
            .sets
            .iter()
            .map(|specs| {
                let mut counts: Vec<(vk::DescriptorType, u32)> = Vec::new();
                for spec in specs {
                    let ty = spec.descriptor_type();
                    let cnt = spec.count.max(1);
                    if let Some((_, existing)) = counts.iter_mut().find(|(t, _)| *t == ty) {
                        *existing = existing.saturating_add(cnt);
                    } else {
                        counts.push((ty, cnt));
                    }
                }
                counts.into_boxed_slice()
            })
            .collect();
        let entry = Arc::new(PipelineLayoutEntry {
            key: key.clone(),
            set_layouts,
            set_update_after_bind,
            set_variable_count,
            set0_is_push_descriptor,
            set0_is_shared,
            set0_binding_mask,
            usage: LayoutUsage::from_key(&key),
            inline_images: InlineImageUsage::from_key(&key),
            set1_update_template,
            set1_template_slots,
            set2_update_template,
            set2_template_slots,
            set3_update_template,
            set3_template_slots,
            set2_binding_mask,
            set2_binding_overflow,
            set_required_counts,
            pipeline_layout,
        });
        self.pipeline_layouts.insert(key, Arc::clone(&entry));
        Ok(entry)
    }

    /// Number of cached pipeline layouts (diagnostics/tests).
    #[must_use]
    pub fn layout_count(&self) -> usize {
        self.pipeline_layouts.len()
    }

    /// Destroy all cached layouts (device must be idle).
    pub fn destroy(&mut self, device: &VulkanDevice) {
        let dev = device.device();
        for (_, tmpl) in self.set2_templates.drain() {
            // SAFETY: device is idle during teardown; template destroyed before its set layout.
            unsafe { dev.destroy_descriptor_update_template(tmpl, None) };
        }
        for (_, entry) in self.pipeline_layouts.drain() {
            // SAFETY: device is idle during teardown.
            unsafe { dev.destroy_pipeline_layout(entry.pipeline_layout, None) };
        }
        for (_, dsl) in self.set_layouts.drain() {
            // SAFETY: device is idle during teardown.
            unsafe { dev.destroy_descriptor_set_layout(dsl, None) };
        }
    }
}

/// Hashable vertex input binding description for [`GraphicsPipelineKey`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VertexBindingKey {
    /// Binding slot index (`0..=32`).
    pub binding: u32,
    /// Stride in bytes.
    pub stride: u32,
    /// Raw `VkVertexInputRate` (`VERTEX` or `INSTANCE`).
    pub input_rate_raw: i32,
    /// Instance divisor (`1` for standard per-instance / per-vertex; `>= 2` via `VK_EXT_vertex_attribute_divisor`).
    pub divisor: u32,
}

/// Hashable vertex attribute description for [`GraphicsPipelineKey`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VertexAttribKey {
    /// Shader input location.
    pub location: u32,
    /// Vertex buffer binding index.
    pub binding: u32,
    /// Raw `VkFormat`.
    pub format_raw: i32,
    /// Byte offset within the vertex.
    pub offset: u32,
}

/// Hashable per-attachment blend state (excluding dynamic blend constants).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ColorBlendAttachmentKey {
    /// Blending enable.
    pub enable: bool,
    /// Raw `VkBlendFactor` / `VkBlendOp` discriminants.
    pub src_color: i32,
    /// Raw dst color blend factor.
    pub dst_color: i32,
    /// Raw color blend op.
    pub color_op: i32,
    /// Raw src alpha blend factor.
    pub src_alpha: i32,
    /// Raw dst alpha blend factor.
    pub dst_alpha: i32,
    /// Raw alpha blend op.
    pub alpha_op: i32,
    /// Raw `VkColorComponentFlags`.
    pub write_mask: u32,
}

impl ColorBlendAttachmentKey {
    /// The state of an attachment that blending cannot affect: blending off with
    /// default factors, keeping only `write_mask`.
    #[must_use]
    const fn without_blending(write_mask: u32) -> Self {
        Self {
            enable: false,
            src_color: vk::BlendFactor::ONE.as_raw(),
            dst_color: vk::BlendFactor::ZERO.as_raw(),
            color_op: vk::BlendOp::ADD.as_raw(),
            src_alpha: vk::BlendFactor::ONE.as_raw(),
            dst_alpha: vk::BlendFactor::ZERO.as_raw(),
            alpha_op: vk::BlendOp::ADD.as_raw(),
            write_mask,
        }
    }

    /// Convert from [`BlendState`].
    #[must_use]
    pub(crate) const fn from_blend(b: &BlendState) -> Self {
        Self {
            enable: b.enable,
            src_color: b.src_color.as_raw(),
            dst_color: b.dst_color.as_raw(),
            color_op: b.color_op.as_raw(),
            src_alpha: b.src_alpha.as_raw(),
            dst_alpha: b.dst_alpha.as_raw(),
            alpha_op: b.alpha_op.as_raw(),
            write_mask: b.write_mask.as_raw(),
        }
    }

    /// Build the Vulkan blend attachment state struct.
    pub const fn to_vk(self) -> vk::PipelineColorBlendAttachmentState {
        vk::PipelineColorBlendAttachmentState {
            blend_enable: if self.enable { vk::TRUE } else { vk::FALSE },
            src_color_blend_factor: vk::BlendFactor::from_raw(self.src_color),
            dst_color_blend_factor: vk::BlendFactor::from_raw(self.dst_color),
            color_blend_op: vk::BlendOp::from_raw(self.color_op),
            src_alpha_blend_factor: vk::BlendFactor::from_raw(self.src_alpha),
            dst_alpha_blend_factor: vk::BlendFactor::from_raw(self.dst_alpha),
            alpha_blend_op: vk::BlendOp::from_raw(self.alpha_op),
            color_write_mask: vk::ColorComponentFlags::from_raw(self.write_mask),
        }
    }
}

/// Hashable stencil face ops (masks and reference are dynamic states!).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[allow(clippy::struct_field_names)]
pub struct StencilOpKey {
    /// Raw `VkStencilOp` fail op.
    pub fail_op: i32,
    /// Raw pass op.
    pub pass_op: i32,
    /// Raw depth-fail op.
    pub depth_fail_op: i32,
    /// Raw `VkCompareOp`.
    pub compare_op: i32,
}

impl StencilOpKey {
    /// Extract the non-dynamic fields of a [`vk::StencilOpState`].
    #[must_use]
    pub const fn from_vk(s: vk::StencilOpState) -> Self {
        Self {
            fail_op: s.fail_op.as_raw(),
            pass_op: s.pass_op.as_raw(),
            depth_fail_op: s.depth_fail_op.as_raw(),
            compare_op: s.compare_op.as_raw(),
        }
    }

    /// Convert back to [`vk::StencilOpState`] (masks/reference supplied dynamically).
    pub const fn to_vk(self) -> vk::StencilOpState {
        vk::StencilOpState {
            fail_op: vk::StencilOp::from_raw(self.fail_op),
            pass_op: vk::StencilOp::from_raw(self.pass_op),
            depth_fail_op: vk::StencilOp::from_raw(self.depth_fail_op),
            compare_op: vk::CompareOp::from_raw(self.compare_op),
            compare_mask: 0xFF,
            write_mask: 0xFF,
            reference: 0,
        }
    }
}

/// Complete hashable key for a cached graphics `VkPipeline`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[allow(clippy::struct_excessive_bools)]
pub struct GraphicsPipelineKey {
    /// Monotonic program id (evicted on `VulkanProgram::drop`).
    pub program_id: u64,
    /// Pipeline layout handle.
    pub pipeline_layout: vk::PipelineLayout,
    /// Compatible render pass key.
    pub render_pass_key: RenderPassKey,
    /// Raw `VkPrimitiveTopology`.
    pub topology_raw: i32,
    /// Primitive restart enable.
    pub primitive_restart: bool,
    /// Tessellation patch control points (0 if unused).
    pub patch_control_points: u32,
    /// Vertex buffer bindings.
    pub vertex_bindings: Vec<VertexBindingKey>,
    /// Vertex attributes.
    pub vertex_attribs: Vec<VertexAttribKey>,
    /// Raw `VkPolygonMode`.
    pub polygon_mode_raw: i32,
    /// Raw `VkCullModeFlags`.
    pub cull_mode_raw: u32,
    /// Raw `VkFrontFace`.
    pub front_face_raw: i32,
    /// Rasterizer discard enable.
    pub rasterizer_discard: bool,
    /// Depth clamp enable.
    pub depth_clamp: bool,
    /// Depth bias enable (factors themselves are dynamic).
    pub depth_bias_enable: bool,
    /// `f32::to_bits()` of line width.
    pub line_width_bits: u32,
    /// `VK_EXT_depth_clip_control` `[-1, 1]` clip depth range.
    pub negative_one_to_one: bool,
    /// Depth test enable.
    pub depth_test: bool,
    /// Depth write enable.
    pub depth_write: bool,
    /// Raw `VkCompareOp` for depth test.
    pub depth_compare_raw: i32,
    /// Stencil test enable.
    pub stencil_test: bool,
    /// Front stencil ops.
    pub stencil_front: StencilOpKey,
    /// Back stencil ops.
    pub stencil_back: StencilOpKey,
    /// Logic op enable.
    pub logic_op_enable: bool,
    /// Raw `VkLogicOp`.
    pub logic_op_raw: i32,
    /// Alpha-to-coverage multisample enable (`set_multisample_state`).
    pub alpha_to_coverage_enable: bool,
    /// Alpha-to-one multisample enable (`set_multisample_state`).
    pub alpha_to_one_enable: bool,
    /// Per-color-attachment blend keys (`0..render_pass_key.color_count`).
    pub color_blends: [ColorBlendAttachmentKey; MAX_COLOR_ATTACHMENTS],
    /// Number of viewports/scissors (typically 1).
    pub viewport_count: u32,
    /// True when compiled for Vulkan 1.3 / `VK_KHR_dynamic_rendering`
    /// (`render_pass == VK_NULL_HANDLE`) with full Pillar 1+2 dynamic states.
    pub dynamic_rendering: bool,
}

/// Collapses a Vulkan topology to its canonical topology class for
/// `VK_EXT_extended_dynamic_state` (`VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY`).
/// Adjacency topologies stay in their own class so geometry shaders stay VUID-clean.
#[must_use]
const fn canonical_topology_class_raw(topology_raw: i32) -> i32 {
    match vk::PrimitiveTopology::from_raw(topology_raw) {
        vk::PrimitiveTopology::POINT_LIST => vk::PrimitiveTopology::POINT_LIST.as_raw(),
        vk::PrimitiveTopology::LINE_LIST | vk::PrimitiveTopology::LINE_STRIP => {
            vk::PrimitiveTopology::LINE_LIST.as_raw()
        }
        vk::PrimitiveTopology::LINE_LIST_WITH_ADJACENCY
        | vk::PrimitiveTopology::LINE_STRIP_WITH_ADJACENCY => {
            vk::PrimitiveTopology::LINE_LIST_WITH_ADJACENCY.as_raw()
        }
        vk::PrimitiveTopology::TRIANGLE_LIST
        | vk::PrimitiveTopology::TRIANGLE_STRIP
        | vk::PrimitiveTopology::TRIANGLE_FAN => vk::PrimitiveTopology::TRIANGLE_LIST.as_raw(),
        vk::PrimitiveTopology::TRIANGLE_LIST_WITH_ADJACENCY
        | vk::PrimitiveTopology::TRIANGLE_STRIP_WITH_ADJACENCY => {
            vk::PrimitiveTopology::TRIANGLE_LIST_WITH_ADJACENCY.as_raw()
        }
        vk::PrimitiveTopology::PATCH_LIST => vk::PrimitiveTopology::PATCH_LIST.as_raw(),
        other => other.as_raw(),
    }
}

impl GraphicsPipelineKey {
    /// Normalizes pipeline key fields that are supplied dynamically via
    /// `VK_EXT_extended_dynamic_state` (EDS1) and `VK_EXT_extended_dynamic_state2`
    /// (EDS2), eliminating 5x-10x redundant PSO & GPL shader library compilations.
    pub const fn canonicalize_for_eds(&mut self, eds1: bool, eds2: bool) {
        if eds1 {
            self.topology_raw = canonical_topology_class_raw(self.topology_raw);
            self.cull_mode_raw = vk::CullModeFlags::NONE.as_raw();
            self.front_face_raw = vk::FrontFace::COUNTER_CLOCKWISE.as_raw();
            self.depth_test = false;
            self.depth_write = false;
            self.depth_compare_raw = vk::CompareOp::ALWAYS.as_raw();
            self.stencil_test = false;
            let zero_stencil = StencilOpKey {
                fail_op: vk::StencilOp::KEEP.as_raw(),
                pass_op: vk::StencilOp::KEEP.as_raw(),
                depth_fail_op: vk::StencilOp::KEEP.as_raw(),
                compare_op: vk::CompareOp::ALWAYS.as_raw(),
            };
            self.stencil_front = zero_stencil;
            self.stencil_back = zero_stencil;
        }
        if eds2 {
            self.primitive_restart = false;
            self.depth_bias_enable = false;
        }
    }

    /// Normalizes all pipeline key fields that are supplied dynamically under
    /// Pillar 1+2 dynamic rendering (`LINE_WIDTH`, `VIEWPORT_WITH_COUNT`,
    /// `SCISSOR_WITH_COUNT`, EDS1, EDS2 `RASTERIZER_DISCARD_ENABLE`/`LOGIC_OP`/
    /// `PATCH_CONTROL_POINTS`, VIDS `VERTEX_INPUT_EXT`, and per-bit EDS3).
    pub(crate) fn canonicalize_for_dynamic_caps(
        &mut self,
        caps: DynamicStateCaps,
        has_fragment: bool,
        has_geometry: bool,
    ) {
        // Core Vulkan 1.0 dynamic line width (all GPUs).
        self.line_width_bits = 1.0f32.to_bits();

        if caps.eds1 {
            self.viewport_count = 0;
            if caps.dynamic_topology_unrestricted
                && self.topology_raw != vk::PrimitiveTopology::PATCH_LIST.as_raw()
                && !has_geometry
            {
                self.topology_raw = vk::PrimitiveTopology::TRIANGLE_LIST.as_raw();
            } else {
                self.topology_raw = canonical_topology_class_raw(self.topology_raw);
            }
            self.cull_mode_raw = vk::CullModeFlags::NONE.as_raw();
            self.front_face_raw = vk::FrontFace::COUNTER_CLOCKWISE.as_raw();
            self.depth_test = false;
            self.depth_write = false;
            self.depth_compare_raw = vk::CompareOp::ALWAYS.as_raw();
            self.stencil_test = false;
            let zero_stencil = StencilOpKey {
                fail_op: vk::StencilOp::KEEP.as_raw(),
                pass_op: vk::StencilOp::KEEP.as_raw(),
                depth_fail_op: vk::StencilOp::KEEP.as_raw(),
                compare_op: vk::CompareOp::ALWAYS.as_raw(),
            };
            self.stencil_front = zero_stencil;
            self.stencil_back = zero_stencil;
        }
        if caps.eds2 {
            self.primitive_restart = false;
            self.depth_bias_enable = false;
            if has_fragment {
                self.rasterizer_discard = false;
            }
            if caps.eds2_logic_op {
                self.logic_op_raw = vk::LogicOp::COPY.as_raw();
            }
            if caps.eds2_patch_control_points {
                self.patch_control_points = 0;
            }
        }
        if caps.vids {
            self.vertex_bindings.clear();
            self.vertex_attribs.clear();
        }
        if caps.eds3.contains(Eds3Features::POLYGON_MODE) {
            self.polygon_mode_raw = vk::PolygonMode::FILL.as_raw();
        }
        if caps.eds3.contains(Eds3Features::DEPTH_CLAMP_ENABLE) {
            self.depth_clamp = false;
        }
        if caps
            .eds3
            .contains(Eds3Features::DEPTH_CLIP_NEGATIVE_ONE_TO_ONE)
        {
            self.negative_one_to_one = false;
        }
        if caps.eds3.contains(Eds3Features::LOGIC_OP_ENABLE) {
            self.logic_op_enable = false;
        }
        if caps.eds3.contains(Eds3Features::ALPHA_TO_COVERAGE_ENABLE) {
            self.alpha_to_coverage_enable = false;
        }
        if caps.eds3.contains(Eds3Features::ALPHA_TO_ONE_ENABLE) {
            self.alpha_to_one_enable = false;
        }
        if caps.eds3.contains(Eds3Features::COLOR_BLEND_ENABLE) {
            for blend in &mut self.color_blends {
                blend.enable = false;
            }
        }
        if caps.eds3.contains(Eds3Features::COLOR_BLEND_EQUATION) {
            for blend in &mut self.color_blends {
                blend.src_color = vk::BlendFactor::ONE.as_raw();
                blend.dst_color = vk::BlendFactor::ZERO.as_raw();
                blend.color_op = vk::BlendOp::ADD.as_raw();
                blend.src_alpha = vk::BlendFactor::ONE.as_raw();
                blend.dst_alpha = vk::BlendFactor::ZERO.as_raw();
                blend.alpha_op = vk::BlendOp::ADD.as_raw();
            }
        }
        if caps.eds3.contains(Eds3Features::COLOR_WRITE_MASK) {
            for blend in &mut self.color_blends {
                blend.write_mask = vk::ColorComponentFlags::RGBA.as_raw();
            }
        }
    }

    /// Inert-state canonicalization for dynamic-rendering pipelines, respecting
    /// partially-dynamic EDS3 devices (never wiping a static equation/logicOp
    /// whose enable bit is dynamic).
    fn canonicalize_inert_state_for_caps(
        &mut self,
        stages: &[(ShaderStage, vk::ShaderModule)],
        independent_blend: bool,
        caps: DynamicStateCaps,
    ) {
        let topology = vk::PrimitiveTopology::from_raw(self.topology_raw);
        if topology != vk::PrimitiveTopology::PATCH_LIST {
            self.patch_control_points = 0;
        }
        if !self.logic_op_enable && !caps.eds3.contains(Eds3Features::LOGIC_OP_ENABLE) {
            self.logic_op_raw = vk::LogicOp::COPY.as_raw();
        }
        let color_count = usize::from(self.render_pass_key.color_count);
        let dyn_blend_enable = caps.eds3.contains(Eds3Features::COLOR_BLEND_ENABLE);
        let dyn_write_mask = caps.eds3.contains(Eds3Features::COLOR_WRITE_MASK);
        for (i, blend) in self.color_blends.iter_mut().enumerate() {
            let bound = i < color_count
                && self.render_pass_key.color_formats.get(i).copied()
                    != Some(vk::Format::UNDEFINED);
            if !bound {
                if independent_blend || i > 0 {
                    *blend = ColorBlendAttachmentKey::without_blending(0);
                }
            } else if (!blend.enable && !dyn_blend_enable)
                || (blend.write_mask == 0 && !dyn_write_mask)
            {
                *blend = ColorBlendAttachmentKey::without_blending(blend.write_mask);
            }
        }
        let _ = stages;
    }

    /// Resets state that the compiled pipeline cannot observe to fixed values.
    ///
    /// The guest leaves stale blend factors, logic ops, patch sizes, and line
    /// widths behind while the feature using them is off. Keying on them compiles
    /// (and fast-links) identical pipelines over and over.
    fn canonicalize_inert_state(
        &mut self,
        stages: &[(ShaderStage, vk::ShaderModule)],
        independent_blend: bool,
    ) {
        let topology = vk::PrimitiveTopology::from_raw(self.topology_raw);
        if topology != vk::PrimitiveTopology::PATCH_LIST {
            self.patch_control_points = 0;
        }
        if !self.logic_op_enable {
            self.logic_op_raw = vk::LogicOp::COPY.as_raw();
        }
        let color_count = usize::from(self.render_pass_key.color_count);
        for (i, blend) in self.color_blends.iter_mut().enumerate() {
            let bound = i < color_count
                && self.render_pass_key.color_formats.get(i).copied()
                    != Some(vk::Format::UNDEFINED);
            if !bound {
                // Without `independentBlend` slot 0 supplies every attachment's
                // state, so it stays meaningful even when nothing is bound there.
                if independent_blend || i > 0 {
                    *blend = ColorBlendAttachmentKey::without_blending(0);
                }
            } else if !blend.enable || blend.write_mask == 0 {
                *blend = ColorBlendAttachmentKey::without_blending(blend.write_mask);
            }
        }
        // Filled triangles and points ignore line width; a geometry or
        // tessellation stage could still turn them into lines.
        let may_emit_lines = stages.iter().any(|&(stage, _)| {
            matches!(
                stage,
                ShaderStage::Geometry
                    | ShaderStage::TessellationControl
                    | ShaderStage::TessellationEvaluation
            )
        });
        let filled_class = matches!(
            topology,
            vk::PrimitiveTopology::POINT_LIST
                | vk::PrimitiveTopology::TRIANGLE_LIST
                | vk::PrimitiveTopology::TRIANGLE_STRIP
                | vk::PrimitiveTopology::TRIANGLE_FAN
        );
        if filled_class
            && !may_emit_lines
            && self.polygon_mode_raw == vk::PolygonMode::FILL.as_raw()
        {
            self.line_width_bits = 1.0f32.to_bits();
        }
    }
}

/// Static inputs needed on a graphics pipeline cache miss (not part of hash
/// beyond `program_id` + `render_pass_key`).
pub struct GraphicsPipelineCreateInputs<'a> {
    /// Shader modules of the program.
    pub stages: &'a [(ShaderStage, vk::ShaderModule)],
    /// Compatible render pass handle.
    pub render_pass: vk::RenderPass,
}

/// Complete hashable key for a cached compute `VkPipeline`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ComputePipelineKey {
    /// Monotonic program id.
    pub program_id: u64,
    /// Pipeline layout handle.
    pub pipeline_layout: vk::PipelineLayout,
}

/// Cache key for a `VK_EXT_graphics_pipeline_library` vertex-input interface library.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct GplVertexInputKey {
    topology_raw: i32,
    primitive_restart: bool,
    use_vids: bool,
    vertex_bindings: Vec<VertexBindingKey>,
    vertex_attribs: Vec<VertexAttribKey>,
}

/// Cache key for a `VK_EXT_graphics_pipeline_library` pre-rasterization shaders library.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct GplPreRastKey {
    pub(crate) program_id: u64,
    pub(crate) pipeline_layout: vk::PipelineLayout,
    /// `None` under Vulkan 1.3 / `VK_KHR_dynamic_rendering` (formatless!);
    /// `Some(rp_key)` only on the legacy `< 1.3` `VkRenderPass` fallback.
    pub(crate) render_pass_key: Option<RenderPassKey>,
    pub(crate) patch_control_points: u32,
    pub(crate) is_patch_list: bool,
    pub(crate) dynamic_rasterizer_discard: bool,
    pub(crate) viewport_count: u32,
    pub(crate) negative_one_to_one: bool,
    pub(crate) polygon_mode_raw: i32,
    pub(crate) cull_mode_raw: u32,
    pub(crate) front_face_raw: i32,
    pub(crate) depth_clamp: bool,
    pub(crate) depth_bias_enable: bool,
    pub(crate) line_width_bits: u32,
}

impl GplPreRastKey {
    /// The library that a draw with the canonicalized `key` needs.
    /// [`GraphicsGplJob::pre_rast_key`](crate::graphics_prewarm::GraphicsGplJob::pre_rast_key)
    /// has to arrive at the same one, or the draw compiles it again.
    const fn for_draw(
        key: &GraphicsPipelineKey,
        use_dynamic_rendering: bool,
        caps: DynamicStateCaps,
        has_fragment: bool,
    ) -> Self {
        Self {
            program_id: key.program_id,
            pipeline_layout: key.pipeline_layout,
            render_pass_key: if use_dynamic_rendering {
                None
            } else {
                Some(key.render_pass_key)
            },
            patch_control_points: key.patch_control_points,
            is_patch_list: key.topology_raw == vk::PrimitiveTopology::PATCH_LIST.as_raw(),
            dynamic_rasterizer_discard: use_dynamic_rendering && caps.eds2 && has_fragment,
            viewport_count: key.viewport_count,
            negative_one_to_one: key.negative_one_to_one,
            polygon_mode_raw: key.polygon_mode_raw,
            cull_mode_raw: key.cull_mode_raw,
            front_face_raw: key.front_face_raw,
            depth_clamp: key.depth_clamp,
            depth_bias_enable: key.depth_bias_enable,
            line_width_bits: key.line_width_bits,
        }
    }
}

/// Cache key for a `VK_EXT_graphics_pipeline_library` fragment shader library.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct GplFragShaderKey {
    pub(crate) program_id: u64,
    pub(crate) pipeline_layout: vk::PipelineLayout,
    pub(crate) samples: vk::SampleCountFlags,
    /// False for depth-only pipelines without a fragment shader stage.
    pub(crate) has_fragment: bool,
    /// `None` under dynamic rendering (formatless!); `Some(rp_key)` only on
    /// the legacy `< 1.3` `VkRenderPass` fallback.
    pub(crate) legacy_render_pass_key: Option<RenderPassKey>,
    pub(crate) depth_test: bool,
    pub(crate) depth_write: bool,
    pub(crate) depth_compare_raw: i32,
    pub(crate) stencil_test: bool,
    pub(crate) stencil_front: StencilOpKey,
    pub(crate) stencil_back: StencilOpKey,
    pub(crate) alpha_to_coverage_enable: bool,
    pub(crate) alpha_to_one_enable: bool,
}

/// Cache key for a `VK_EXT_graphics_pipeline_library` fragment-output interface library.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct GplFragOutputKey {
    render_pass_key: RenderPassKey,
    dynamic_rendering: bool,
    logic_op_enable: bool,
    logic_op_raw: i32,
    alpha_to_coverage_enable: bool,
    alpha_to_one_enable: bool,
    color_blends: [ColorBlendAttachmentKey; MAX_COLOR_ATTACHMENTS],
}

/// Hit count threshold at which a fast-linked GPL graphics pipeline is
/// promoted to a background monolithic LTO compile (proves steady-state heat
/// and prevents scene-transition LTO storms).
const HOT_LTO_HIT_THRESHOLD: u32 = 16;

/// Bounded queue depth for the single low-priority background monolithic LTO thread.
const LTO_QUEUE_CAPACITY: usize = 16;

/// Post-compile cooldown window during which the background LTO worker yields
/// to burst foreground PSO compilation.
const LTO_FG_COOLDOWN_MS: u64 = 200;

/// Poll interval while the background LTO worker waits for foreground compiles
/// to subside.
const LTO_FG_POLL_INTERVAL: Duration = Duration::from_millis(20);

/// How long the background LTO worker puts off a job at most while programs are being
/// prewarmed. That can take minutes, and the caches are not saved while a job is pending.
const LTO_PREWARM_PATIENCE: Duration = Duration::from_millis(500);

/// How often the background LTO worker checks whether there is enough RAM again.
const LTO_ROOM_POLL_INTERVAL: Duration = Duration::from_millis(500);

/// Tracks active foreground PSO compilations and a short post-compile cooldown
/// so the background LTO thread yields cleanly during shader bursts.
struct FgCompileTracker {
    active: AtomicU32,
    last_end_ms: AtomicU64,
    epoch: Instant,
    wait_lock: Mutex<()>,
    wake: Condvar,
}

impl FgCompileTracker {
    fn new() -> Self {
        Self {
            active: AtomicU32::new(0),
            last_end_ms: AtomicU64::new(0),
            epoch: Instant::now(),
            wait_lock: Mutex::new(()),
            wake: Condvar::new(),
        }
    }

    fn begin(self: &Arc<Self>) -> FgCompileGuard {
        self.active.fetch_add(1, Ordering::AcqRel);
        FgCompileGuard {
            tracker: Arc::clone(self),
        }
    }

    fn elapsed_ms(&self) -> u64 {
        u64::try_from(self.epoch.elapsed().as_millis())
            .unwrap_or(u64::MAX)
            .max(1)
    }

    fn is_busy(&self) -> bool {
        if self.active.load(Ordering::Acquire) > 0 {
            return true;
        }
        let last = self.last_end_ms.load(Ordering::Acquire);
        last != 0 && self.elapsed_ms().saturating_sub(last) < LTO_FG_COOLDOWN_MS
    }

    fn wait_while_busy(&self, destroyed: &AtomicBool) -> bool {
        while !destroyed.load(Ordering::Acquire) && self.is_busy() {
            let mut guard = self.wait_lock.lock();
            if destroyed.load(Ordering::Acquire) || !self.is_busy() {
                break;
            }
            let _ = self.wake.wait_for(&mut guard, LTO_FG_POLL_INTERVAL);
        }
        !destroyed.load(Ordering::Acquire)
    }

    fn wake_all(&self) {
        let _guard = self.wait_lock.lock();
        self.wake.notify_all();
    }
}

/// Wait while an allocation has just failed for lack of VRAM: an optimized pipeline is a
/// second copy of one that works already. Returns `false` once `destroyed` is set.
fn wait_for_vram(vram: &VramPressure, destroyed: &AtomicBool) -> bool {
    while !destroyed.load(Ordering::Acquire) {
        if !vram.is_exhausted(std::time::Instant::now()) {
            return true;
        }
        std::thread::sleep(LTO_FG_POLL_INTERVAL);
    }
    false
}

/// Get the next job for the background LTO worker, in the order they were queued. Returns
/// `None` once `destroyed` is set or the queue is closed.
///
/// All jobs are put off while there is no `has_room`: their pipelines work already, and
/// optimizing one takes a lot of RAM. They move from `queue` to `put_off` meanwhile, as the
/// render thread would have to try again and again if the queue was full. `set_pending`
/// tells for each job whether it is put off (`false`) or about to run.
fn next_lto_job<T>(
    queue: &Receiver<T>,
    put_off: &mut VecDeque<T>,
    has_room: impl Fn(&T) -> bool,
    set_pending: impl Fn(&mut T, bool),
    destroyed: &AtomicBool,
) -> Option<T> {
    while !destroyed.load(Ordering::Acquire) {
        let Some(mut job) = put_off.pop_front() else {
            put_off.push_back(queue.recv().ok()?);
            continue;
        };
        let is_ready = has_room(&job);
        set_pending(&mut job, is_ready);
        if is_ready {
            return Some(job);
        }
        put_off.push_front(job);
        match queue.recv_timeout(LTO_ROOM_POLL_INTERVAL) {
            Ok(mut job) => {
                set_pending(&mut job, false);
                put_off.push_back(job);
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return None,
        }
    }
    None
}

/// Let the prewarmers go first for a moment while there `is_prewarming`: programs without
/// any pipeline matter more than a faster version of one that works already.
fn yield_to_prewarm(is_prewarming: impl Fn() -> bool, destroyed: &AtomicBool) {
    let started = Instant::now();
    while !destroyed.load(Ordering::Acquire)
        && is_prewarming()
        && started.elapsed() < LTO_PREWARM_PATIENCE
    {
        std::thread::sleep(LTO_FG_POLL_INTERVAL);
    }
}

/// Wait until `gate` lets the background LTO worker compile, and the game does not. Returns
/// `None` once `destroyed` is set.
fn wait_for_turn<'a>(
    gate: &'a CompileGate,
    fg: &FgCompileTracker,
    vram: &VramPressure,
    destroyed: &AtomicBool,
) -> Option<MutexGuard<'a, ()>> {
    while fg.wait_while_busy(destroyed) {
        let turn = gate.try_turn(LTO_FG_POLL_INTERVAL, vram.is_tight(Instant::now()));
        if turn.is_some() && !fg.is_busy() {
            return turn;
        }
    }
    None
}

/// Wait until the background LTO worker can compile against the cache of a program, and keep
/// pipelines from being destroyed meanwhile. Returns `None` once `destroyed` is set: whoever
/// has the cache may take very long, and teardown must not wait for that.
fn wait_for_lease<'a>(
    driver_cache: &'a DriverPipelineCache,
    program_id: u64,
    destroyed: &AtomicBool,
) -> Option<(RwLockReadGuard<'a, ()>, CacheLease<'a>)> {
    while !destroyed.load(Ordering::Acquire) {
        let lifecycle = driver_cache.pipeline_create_guard();
        if let Some(lease) = driver_cache.try_lease_shard(program_id) {
            return Some((lifecycle, lease));
        }
        drop(lifecycle);
        std::thread::sleep(LTO_FG_POLL_INTERVAL);
    }
    None
}

struct FgCompileGuard {
    tracker: Arc<FgCompileTracker>,
}

impl Drop for FgCompileGuard {
    fn drop(&mut self) {
        self.tracker
            .last_end_ms
            .store(self.tracker.elapsed_ms(), Ordering::Release);
        self.tracker.active.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Device capability snapshot needed to compile a monolithic graphics pipeline
/// without borrowing [`VulkanDevice`] (shared by foreground & background LTO).
#[derive(Clone, Copy)]
#[allow(clippy::struct_excessive_bools)]
struct MonolithicPipelineCaps {
    dynamic_rendering: bool,
    caps: DynamicStateCaps,
    vertex_attribute_divisor: bool,
    vertex_attribute_zero_divisor: bool,
    max_vertex_attrib_divisor: u32,
    list_restart: bool,
    patch_list_restart: bool,
    fill_mode_non_solid: bool,
}

impl MonolithicPipelineCaps {
    fn from_device(device: &VulkanDevice, dynamic_rendering: bool) -> Self {
        Self {
            dynamic_rendering,
            caps: device.dynamic_state_caps(),
            vertex_attribute_divisor: device.vertex_attribute_divisor_supported(),
            vertex_attribute_zero_divisor: device.vertex_attribute_zero_divisor_supported(),
            max_vertex_attrib_divisor: device.max_vertex_attrib_divisor().max(1),
            list_restart: device.primitive_topology_list_restart_supported(),
            patch_list_restart: device.primitive_topology_patch_list_restart_supported(),
            fill_mode_non_solid: device.fill_mode_non_solid_supported(),
        }
    }
}

/// RAII counter decrementer attached to each background LTO job so
/// `VulkanDevice::compiling_pipelines` always balances even if a queued job is
/// dropped on shutdown.
struct CompilingDecGuard {
    counter: Arc<AtomicU64>,
    is_counted: bool,
}

impl CompilingDecGuard {
    /// Take over one that was already added to `counter`.
    const fn new(counter: Arc<AtomicU64>) -> Self {
        Self {
            counter,
            is_counted: true,
        }
    }

    fn set_counted(&mut self, is_counted: bool) {
        if is_counted == self.is_counted {
            return;
        }
        self.is_counted = is_counted;
        if is_counted {
            self.counter.fetch_add(1, Ordering::Relaxed);
        } else {
            self.counter.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

impl Drop for CompilingDecGuard {
    fn drop(&mut self) {
        self.set_counted(false);
    }
}

/// Owned direct monolithic graphics pipeline compilation job executed on the
/// single low-priority background LTO thread.
struct MonolithicLtoJob {
    dev: ash::Device,
    /// Has the cache to compile against and tells whether VRAM is short.
    driver_cache: Arc<DriverPipelineCache>,
    /// Goes first, and has the gate that background compiles take turns with.
    prewarm: Arc<GraphicsGplPrewarmer>,
    /// Goes first too.
    compute_prewarm: Arc<ComputePrewarmer>,
    key: GraphicsPipelineKey,
    stages: Vec<(ShaderStage, vk::ShaderModule)>,
    render_pass: vk::RenderPass,
    caps: MonolithicPipelineCaps,
    compiling: CompilingDecGuard,
}

impl MonolithicLtoJob {
    /// Whether there is enough RAM, and no prewarmer that this would take a turn from.
    /// Without a gate, nobody takes turns, and [`yield_to_prewarm`] has to do.
    fn has_room(&self) -> bool {
        let gate = self.prewarm.bg_compile_gate();
        gate.is_none_or(|gate| !self.is_prewarming() && gate.has_bg_ram_room())
    }

    /// Whether programs without any pipeline are being compiled in the background.
    fn is_prewarming(&self) -> bool {
        self.prewarm.has_eager_work()
            || self.prewarm.has_active_workers()
            || self.compute_prewarm.has_active_workers()
    }

    /// Jobs that are put off do not count as compiling: that can take the whole session,
    /// and the caches are not saved while something compiles.
    fn set_pending(&mut self, is_pending: bool) {
        self.compiling.set_counted(is_pending);
    }

    fn build(&self, cache: vk::PipelineCache) -> Result<vk::Pipeline, VulkanError> {
        build_graphics_monolithic_pipeline(
            &self.dev,
            cache,
            &self.key,
            &self.stages,
            self.render_pass,
            self.caps,
            vk::PipelineCreateFlags::empty(),
        )
    }
}

/// Dedicated single low-priority background thread and bounded job queue for
/// hot-pipeline monolithic LTO compilation.
struct LtoWorker {
    sender: Option<SyncSender<MonolithicLtoJob>>,
    handle: Option<JoinHandle<()>>,
}

/// Lazily probed `computeFullSubgroups` support and `maxComputeWorkgroupSubgroups`.
#[derive(Clone, Copy)]
enum FullSubgroupsSupport {
    Unknown,
    Unsupported,
    Supported(u32),
}

/// Lets others wait until a compile that one thread does for all of them is over.
#[derive(Default)]
struct InFlightSlot {
    is_done: Mutex<bool>,
    done: Condvar,
}

impl InFlightSlot {
    fn wait(&self) {
        let mut is_done = self.is_done.lock();
        while !*is_done {
            self.done.wait(&mut is_done);
        }
    }
}

/// Keys of the pipelines that are being compiled right now, while [`PipelineCacheStore`] is
/// unlocked. Threads that need one of those wait for it instead of compiling it again.
///
/// Nothing else is locked while `slots` is.
struct InFlightCompiles<K> {
    slots: Mutex<HashMap<K, Arc<InFlightSlot>>>,
}

impl<K> Default for InFlightCompiles<K> {
    fn default() -> Self {
        Self {
            slots: Mutex::new(HashMap::new()),
        }
    }
}

impl<K: Clone + Eq + Hash> InFlightCompiles<K> {
    /// Have this thread compile `key`, unless another one does already. What to wait for is
    /// returned as an error then.
    fn begin(&self, key: &K) -> Result<InFlightCompile<'_, K>, Arc<InFlightSlot>> {
        let slot = match self.slots.lock().entry(key.clone()) {
            Entry::Occupied(slot) => return Err(Arc::clone(slot.get())),
            Entry::Vacant(vacant) => Arc::clone(vacant.insert(Arc::default())),
        };
        Ok(InFlightCompile {
            compiles: self,
            key: key.clone(),
            slot,
        })
    }
}

/// RAII guard of the thread that compiles `key`. However that ends, it lets those who wait
/// for it continue: they look for the pipeline again, and compile it themselves if need be.
struct InFlightCompile<'a, K: Clone + Eq + Hash> {
    compiles: &'a InFlightCompiles<K>,
    key: K,
    slot: Arc<InFlightSlot>,
}

impl<K: Clone + Eq + Hash> Drop for InFlightCompile<'_, K> {
    fn drop(&mut self) {
        self.compiles.slots.lock().remove(&self.key);
        *self.slot.is_done.lock() = true;
        self.slot.done.notify_all();
    }
}

/// Cache `new` for `key`, unless there is a pipeline already, and return the one that is
/// cached. Others may be using that one right now, so `new` is the one to go to `retired`.
fn keep_first<K: Eq + Hash>(
    pipelines: &mut HashMap<K, vk::Pipeline>,
    key: K,
    new: vk::Pipeline,
    retired: &mut Vec<DeferredResource>,
) -> vk::Pipeline {
    match pipelines.entry(key) {
        Entry::Occupied(kept) => {
            let kept = *kept.get();
            if kept != new {
                retired.push(DeferredResource::Pipeline(new));
            }
            kept
        }
        Entry::Vacant(vacant) => *vacant.insert(new),
    }
}

/// Wait until a background thread may compile a library: `lock_turn` is what it takes turns
/// with, and `lto_guard` keeps the shader modules alive.
///
/// This never waits for one while it has the other. The render thread may have `lto_guard`
/// while it waits for its turn, and a thread that waits to evict something keeps others from
/// getting `lto_guard` meanwhile.
fn background_library_turn<'a, T>(
    lock_turn: impl Fn() -> Option<T>,
    foreground: &ForegroundCompiles,
    lto_guard: &'a RwLock<()>,
    destroyed: &AtomicBool,
) -> (Option<T>, RwLockReadGuard<'a, ()>) {
    loop {
        let turn = foreground.background_gpl_turn(&lock_turn, destroyed);
        if let Some(read) = lto_guard.try_read() {
            return (turn, read);
        }
        drop(turn);
        drop(lto_guard.read());
    }
}

/// The locked [`PipelineCacheStore`] of a device.
///
/// Everything that gets the driver to compile something is done through this, because it
/// unlocks the store meanwhile: a compile can take hundreds of milliseconds, and other threads
/// often only need to look something up. Whatever else was read from the store before such a
/// call may be outdated afterwards.
pub struct PsoCacheGuard<'a> {
    guard: MutexGuard<'a, PipelineCacheStore>,
}

impl std::ops::Deref for PsoCacheGuard<'_> {
    type Target = PipelineCacheStore;

    fn deref(&self) -> &PipelineCacheStore {
        &self.guard
    }
}

impl std::ops::DerefMut for PsoCacheGuard<'_> {
    fn deref_mut(&mut self) -> &mut PipelineCacheStore {
        &mut self.guard
    }
}

impl<'a> PsoCacheGuard<'a> {
    pub(crate) fn lock(store: &'a Mutex<PipelineCacheStore>) -> Self {
        Self {
            guard: store.lock(),
        }
    }

    /// Run `f` with the store unlocked.
    fn unlocked<R>(&mut self, f: impl FnOnce() -> R) -> R {
        MutexGuard::unlocked(&mut self.guard, f)
    }

    /// Have the driver `compile` something that the game waits for, with the store unlocked.
    fn compile_unlocked<R>(
        &mut self,
        device: &VulkanDevice,
        work: PsoWork,
        compile: impl FnOnce() -> R,
    ) -> R {
        let _fg_local = self.fg_tracker.begin();
        self.unlocked(|| {
            let _fg_pso = device.begin_foreground_pso_compile();
            let _sync_compile = device.begin_sync_pso_compile();
            let started = Instant::now();
            let compiled = compile();
            device
                .driver_cache()
                .stats()
                .record(work, started.elapsed());
            compiled
        })
    }

    /// The result of `look_up`, or else of `compile`, which may unlock the store and has to
    /// leave its result for the next `look_up`. While one thread compiles `key`, others that
    /// need the same one wait for it with the store unlocked.
    fn single_flight<K: Clone + Eq + Hash, T, E>(
        &mut self,
        in_flight: &InFlightCompiles<K>,
        key: &K,
        look_up: impl Fn(&mut Self) -> Option<T>,
        compile: impl FnOnce(&mut Self) -> Result<T, E>,
    ) -> Result<T, E> {
        if let Some(found) = look_up(self) {
            return Ok(found);
        }
        // Keeps shader modules and libraries alive meanwhile. Whoever evicts those locks the
        // store next, so this must not wait for them with the store locked.
        let lto_guard = Arc::clone(&self.lto_guard);
        let _read = self.unlocked(|| lto_guard.read_recursive());
        loop {
            // Another thread may have been faster while the store was unlocked.
            if let Some(found) = look_up(self) {
                return Ok(found);
            }
            match in_flight.begin(key) {
                Ok(_compiling) => return compile(self),
                Err(slot) => self.unlocked(|| slot.wait()),
            }
        }
    }

    /// Evict all cached graphics and compute pipelines referencing `program_id`
    /// (called from `VulkanProgram::drop`), returning them for deferred destruction.
    /// Waits for everything that is being compiled.
    pub fn evict_program(&mut self, program_id: u64) -> Vec<DeferredResource> {
        let lto_guard = Arc::clone(&self.lto_guard);
        let _write = self.unlocked(|| lto_guard.write());
        self.evict_entries(program_id)
    }

    /// Destroy all cached pipelines (device must be idle).
    pub fn destroy(&mut self, device: &VulkanDevice) {
        self.stop_lto_worker();
        let lto_guard = Arc::clone(&self.lto_guard);
        let _write = self.unlocked(|| lto_guard.write());
        self.destroy_entries(device);
    }
}

/// Application-level cache of compiled graphics and compute `VkPipeline`s,
/// backed by the device's `VkPipelineCache` and optional
/// `VK_EXT_graphics_pipeline_library` fast-link + bounded hot-pipeline LTO.
pub struct PipelineCacheStore {
    graphics: HashMap<GraphicsPipelineKey, vk::Pipeline>,
    /// Keys currently backed by an un-LTO'd GPL fast-link pipeline.
    graphics_gpl_fast: HashSet<GraphicsPipelineKey>,
    /// Fast-link pipeline handles eligible for hot-pipeline monolithic LTO
    /// (O(1) lookup for `VulkanPipeline`'s front cache).
    graphics_gpl_fast_handles: HashSet<vk::Pipeline>,
    /// Per-key draw hit counter driving promotion to background monolithic LTO
    /// once a pipeline reaches [`HOT_LTO_HIT_THRESHOLD`].
    graphics_hit_counts: HashMap<GraphicsPipelineKey, u32>,
    /// Graphics pipeline keys that failed compilation on the host driver, cached
    /// so subsequent draws skip immediately instead of triggering repeated
    /// driver compilation stalls.
    failed_graphics: HashSet<GraphicsPipelineKey>,
    /// Compute pipeline keys that failed compilation on the host driver (e.g.
    /// `MoltenVK` MSL translation ICEs), cached so subsequent dispatches skip
    /// immediately instead of crashing or re-invoking the compiler.
    failed_compute: HashSet<ComputePipelineKey>,
    compute: HashMap<ComputePipelineKey, vk::Pipeline>,
    /// Parsed compute SPIR-V `LocalSize` `(x, y, z)` per `program_id`, used to
    /// validate `VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT`
    /// against `VUID-VkPipelineShaderStageCreateInfo-pNext-02757`.
    compute_local_sizes: HashMap<u64, Option<(u32, u32, u32)>>,
    /// Lazily queried `computeFullSubgroups` capability.
    compute_full_subgroups_caps: FullSubgroupsSupport,
    gpl_vertex_input: HashMap<GplVertexInputKey, vk::Pipeline>,
    gpl_pre_rast: HashMap<GplPreRastKey, vk::Pipeline>,
    gpl_frag_shader: HashMap<GplFragShaderKey, vk::Pipeline>,
    gpl_frag_output: HashMap<GplFragOutputKey, vk::Pipeline>,
    /// Set after a background worker queued into any of the `ready_*` lists, so
    /// lookups only lock those while something is waiting in them.
    async_ready: Arc<AtomicBool>,
    /// Lock-free flag set specifically when an optimized LTO graphics pipeline
    /// is waiting in `ready_lto`, letting `VulkanPipeline` swap it into
    /// `pso_front` with a single atomic check per draw.
    lto_ready: Arc<AtomicBool>,
    /// Monotonic counter bumped whenever an LTO swap updates `graphics`, letting
    /// front caches drop stale entries before retiring old handles (avoiding
    /// `VkPipeline` handle-reuse ABA bugs across driver destroy/create cycles).
    lto_swap_gen: Arc<AtomicU64>,
    /// Background-optimized LTO pipelines ready to swap into `graphics`.
    ready_lto: Arc<Mutex<Vec<(GraphicsPipelineKey, vk::Pipeline)>>>,
    /// Keys that already have an async background LTO job submitted.
    lto_submitted: HashSet<GraphicsPipelineKey>,
    /// Single low-priority background thread for hot-pipeline monolithic LTO.
    lto_worker: Mutex<Option<LtoWorker>>,
    /// Foreground compile tracker allowing the LTO worker to pause during bursts.
    fg_tracker: Arc<FgCompileTracker>,
    /// Background-compiled GPL pre-rasterization shader libraries (used when
    /// `skip_draw_while_compiling` is enabled).
    ready_pre_rast: Arc<Mutex<Vec<(GplPreRastKey, vk::Pipeline)>>>,
    pre_rast_submitted: HashSet<GplPreRastKey>,
    failed_pre_rast: Arc<Mutex<HashSet<GplPreRastKey>>>,
    /// Background-compiled GPL fragment shader libraries (used when
    /// `skip_draw_while_compiling` is enabled).
    ready_frag_shader: Arc<Mutex<Vec<(GplFragShaderKey, vk::Pipeline)>>>,
    frag_shader_submitted: HashSet<GplFragShaderKey>,
    failed_frag_shader: Arc<Mutex<HashSet<GplFragShaderKey>>>,
    /// Fast-link pipelines superseded by background LTO pipelines, queued for
    /// deferred destruction once the GPU command buffer finishes.
    retired_replaced: Vec<DeferredResource>,
    /// Graphics pipelines that are being compiled while the store is unlocked.
    graphics_in_flight: Arc<InFlightCompiles<GraphicsPipelineKey>>,
    /// Compute pipelines that are being compiled while the store is unlocked.
    compute_in_flight: Arc<InFlightCompiles<ComputePipelineKey>>,
    /// Shared RW lock: whoever compiles, on any thread, holds the read lock;
    /// [`PsoCacheGuard::evict_program`] / [`PsoCacheGuard::destroy`] take the write lock
    /// before retiring any GPL library or shader module.
    ///
    /// This comes before the lock of the store, which has to be unlocked to wait for it.
    lto_guard: Arc<RwLock<()>>,
    /// Evicted `program_id`s checked by queued LTO workers before touching handles.
    evicted_programs: Arc<Mutex<HashSet<u64>>>,
    /// Set during `destroy` / `cancel_queued_compiles` so the LTO worker exits immediately.
    destroyed: Arc<AtomicBool>,
}

impl Default for PipelineCacheStore {
    fn default() -> Self {
        Self {
            graphics: HashMap::new(),
            graphics_gpl_fast: HashSet::new(),
            graphics_gpl_fast_handles: HashSet::new(),
            graphics_hit_counts: HashMap::new(),
            failed_graphics: HashSet::new(),
            failed_compute: HashSet::new(),
            compute: HashMap::new(),
            compute_local_sizes: HashMap::new(),
            compute_full_subgroups_caps: FullSubgroupsSupport::Unknown,
            gpl_vertex_input: HashMap::new(),
            gpl_pre_rast: HashMap::new(),
            gpl_frag_shader: HashMap::new(),
            gpl_frag_output: HashMap::new(),
            async_ready: Arc::new(AtomicBool::new(false)),
            lto_ready: Arc::new(AtomicBool::new(false)),
            lto_swap_gen: Arc::new(AtomicU64::new(0)),
            ready_lto: Arc::new(Mutex::new(Vec::new())),
            lto_submitted: HashSet::new(),
            lto_worker: Mutex::new(None),
            fg_tracker: Arc::new(FgCompileTracker::new()),
            ready_pre_rast: Arc::new(Mutex::new(Vec::new())),
            pre_rast_submitted: HashSet::new(),
            failed_pre_rast: Arc::new(Mutex::new(HashSet::new())),
            ready_frag_shader: Arc::new(Mutex::new(Vec::new())),
            frag_shader_submitted: HashSet::new(),
            failed_frag_shader: Arc::new(Mutex::new(HashSet::new())),
            retired_replaced: Vec::new(),
            graphics_in_flight: Arc::new(InFlightCompiles::default()),
            compute_in_flight: Arc::new(InFlightCompiles::default()),
            lto_guard: Arc::new(RwLock::new(())),
            evicted_programs: Arc::new(Mutex::new(HashSet::new())),
            destroyed: Arc::new(AtomicBool::new(false)),
        }
    }
}

impl Drop for PipelineCacheStore {
    fn drop(&mut self) {
        self.stop_lto_worker();
    }
}

impl PipelineCacheStore {
    /// Signals and cleanly joins the dedicated low-priority LTO background thread
    /// (idempotent; safe to call from `cancel_queued_compiles`, `destroy`, and `Drop`).
    fn stop_lto_worker(&self) {
        self.destroyed.store(true, Ordering::Release);
        self.fg_tracker.wake_all();
        let worker = self.lto_worker.lock().take();
        if let Some(mut worker) = worker {
            // Drop the sender first so `rx.recv()` unblocks immediately.
            drop(worker.sender.take());
            if let Some(handle) = worker.handle.take() {
                let _ = handle.join();
            }
        }
    }

    /// Lazily spawns the single low-priority background LTO thread and tries to
    /// enqueue `job` onto its bounded channel (`cap = 16`). Returns `true` if
    /// enqueued, or `false` if the queue is currently full or shutting down.
    fn try_enqueue_lto_job(&self, job: MonolithicLtoJob) -> bool {
        if self.destroyed.load(Ordering::Acquire) {
            return false;
        }
        let mut guard = self.lto_worker.lock();
        if guard.is_none() {
            let (tx, rx) = mpsc::sync_channel::<MonolithicLtoJob>(LTO_QUEUE_CAPACITY);
            let bg_ready_lto = Arc::clone(&self.ready_lto);
            let bg_async_ready = Arc::clone(&self.async_ready);
            let bg_lto_ready = Arc::clone(&self.lto_ready);
            let bg_guard = Arc::clone(&self.lto_guard);
            let bg_evicted = Arc::clone(&self.evicted_programs);
            let bg_destroyed = Arc::clone(&self.destroyed);
            let bg_fg = Arc::clone(&self.fg_tracker);
            let spawn_res = std::thread::Builder::new()
                .name("Ryujinx.VkHotLto".into())
                .spawn(move || {
                    ryujinx_common::system_interop::lower_current_thread_priority();
                    let mut put_off = VecDeque::new();
                    while let Some(job) = next_lto_job(
                        &rx,
                        &mut put_off,
                        MonolithicLtoJob::has_room,
                        MonolithicLtoJob::set_pending,
                        &bg_destroyed,
                    ) {
                        if !bg_fg.wait_while_busy(&bg_destroyed)
                            || !wait_for_vram(job.driver_cache.vram(), &bg_destroyed)
                        {
                            break;
                        }
                        yield_to_prewarm(|| job.is_prewarming(), &bg_destroyed);
                        // All of them may have to wait, so they are taken before `bg_guard`,
                        // which the render thread may wait for.
                        let vram = job.driver_cache.vram();
                        let turn = job
                            .prewarm
                            .bg_compile_gate()
                            .and_then(|gate| wait_for_turn(gate, &bg_fg, vram, &bg_destroyed));
                        let Some((lifecycle, lease)) =
                            wait_for_lease(&job.driver_cache, job.key.program_id, &bg_destroyed)
                        else {
                            break;
                        };
                        let read = bg_guard.read();
                        if bg_destroyed.load(Ordering::Acquire)
                            || bg_evicted.lock().contains(&job.key.program_id)
                        {
                            continue;
                        }
                        let build_res = job.build(lease.cache());
                        drop(lease);
                        drop(lifecycle);
                        drop(turn);
                        match build_res {
                            Ok(lto_pipe) => {
                                job.driver_cache.record_compiled();
                                if bg_destroyed.load(Ordering::Acquire)
                                    || bg_evicted.lock().contains(&job.key.program_id)
                                {
                                    // It was never exposed or bound.
                                    job.driver_cache.queue_pipeline_destroy([lto_pipe]);
                                    job.driver_cache.drain_pending_pipeline_destroys(false);
                                } else {
                                    bg_ready_lto.lock().push((job.key, lto_pipe));
                                    bg_async_ready.store(true, Ordering::Release);
                                    bg_lto_ready.store(true, Ordering::Release);
                                }
                            }
                            Err(e) => {
                                tracing::debug!(
                                    "background hot monolithic LTO failed (program_id={}): {e}",
                                    job.key.program_id
                                );
                            }
                        }
                        drop(read);
                        trim_process_heap();
                    }
                });
            match spawn_res {
                Ok(handle) => {
                    *guard = Some(LtoWorker {
                        sender: Some(tx),
                        handle: Some(handle),
                    });
                }
                Err(e) => {
                    tracing::warn!("failed to spawn Ryujinx.VkHotLto thread: {e}");
                    return false;
                }
            }
        }
        let sent =
            guard
                .as_ref()
                .and_then(|w| w.sender.as_ref())
                .is_some_and(|sender| match sender.try_send(job) {
                    Ok(()) => true,
                    Err(TrySendError::Full(_) | TrySendError::Disconnected(_)) => false,
                });
        drop(guard);
        sent
    }

    /// Normalize `key` for either Pillar 1+2 dynamic rendering (`inputs.render_pass == null`)
    /// or the legacy `VkRenderPass` compatibility path (`inputs.render_pass != null`).
    fn canonicalize_key_for_inputs(
        device: &VulkanDevice,
        key: &mut GraphicsPipelineKey,
        inputs: &GraphicsPipelineCreateInputs<'_>,
    ) -> (bool, DynamicStateCaps, bool, bool) {
        let caps = device.dynamic_state_caps();
        let use_dynamic_rendering =
            inputs.render_pass == vk::RenderPass::null() && device.dynamic_rendering_supported();
        let has_vertex = inputs.stages.iter().any(|&(s, _)| s == ShaderStage::Vertex);
        let has_fragment = inputs
            .stages
            .iter()
            .any(|&(s, _)| s == ShaderStage::Fragment);
        let has_geometry = inputs
            .stages
            .iter()
            .any(|&(s, _)| s == ShaderStage::Geometry);
        key.dynamic_rendering = use_dynamic_rendering;
        if use_dynamic_rendering {
            key.canonicalize_inert_state_for_caps(inputs.stages, caps.independent_blend, caps);
            key.canonicalize_for_dynamic_caps(caps, has_fragment, has_geometry);
        } else {
            key.canonicalize_for_eds(caps.eds1, caps.eds2);
            key.canonicalize_inert_state(inputs.stages, caps.independent_blend);
        }
        (use_dynamic_rendering, caps, has_vertex, has_fragment)
    }

    /// Submit a direct monolithic LTO job for `key` if it is currently backed by
    /// an un-LTO'd GPL fast-link pipeline and has not already been submitted.
    /// Returns `true` if submitted (or no LTO needed), or `false` if the bounded
    /// channel was full so the caller may retry later.
    fn submit_monolithic_lto_for_key(
        &mut self,
        device: &VulkanDevice,
        key: &GraphicsPipelineKey,
        inputs: &GraphicsPipelineCreateInputs<'_>,
        use_dynamic_rendering: bool,
    ) -> bool {
        if !self.graphics_gpl_fast.contains(key) || self.lto_submitted.contains(key) {
            return true;
        }
        if self.destroyed.load(Ordering::Acquire) || device.is_shutting_down() {
            return true;
        }
        if device.driver_cache().serializes_gpl()
            || std::thread::available_parallelism().map_or(true, |n| n.get() <= 8)
        {
            return true;
        }
        let stages: Vec<(ShaderStage, vk::ShaderModule)> = inputs.stages.to_vec();
        device.inc_compiling_pipelines();
        let job = MonolithicLtoJob {
            dev: device.device().clone(),
            driver_cache: Arc::clone(device.driver_cache()),
            prewarm: Arc::clone(device.graphics_prewarm()),
            compute_prewarm: Arc::clone(device.compute_prewarm()),
            key: key.clone(),
            stages,
            render_pass: inputs.render_pass,
            caps: MonolithicPipelineCaps::from_device(device, use_dynamic_rendering),
            compiling: CompilingDecGuard::new(device.compiling_counter_arc()),
        };
        if self.try_enqueue_lto_job(job) {
            self.lto_submitted.insert(key.clone());
            true
        } else {
            false
        }
    }

    /// Promote a hot graphics pipeline (crossed `HOT_LTO_HIT_THRESHOLD` draws
    /// via `VulkanPipeline`'s front cache) to background monolithic LTO.
    /// Returns `true` if submitted or already optimized, `false` if the bounded
    /// LTO queue was full and the caller should retry after more draws.
    pub fn submit_hot_graphics_lto(
        &mut self,
        device: &VulkanDevice,
        mut key: GraphicsPipelineKey,
        inputs: &GraphicsPipelineCreateInputs<'_>,
    ) -> bool {
        let (use_dynamic_rendering, _, _, _) =
            Self::canonicalize_key_for_inputs(device, &mut key, inputs);
        self.absorb_ready_lto();
        self.submit_monolithic_lto_for_key(device, &key, inputs, use_dynamic_rendering)
    }

    /// Lock-free flag set when one or more background LTO pipelines are ready
    /// to be absorbed and swapped into front caches.
    #[must_use]
    pub fn lto_ready_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.lto_ready)
    }

    /// Lock-free generation counter bumped whenever an LTO swap updates the
    /// graphics cache.
    #[must_use]
    pub fn lto_swap_gen_arc(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.lto_swap_gen)
    }

    /// Whether `pipe` is currently an un-LTO'd GPL fast-link pipeline eligible
    /// for hot-pipeline monolithic LTO promotion.
    #[must_use]
    pub fn is_gpl_fast_pipeline(&self, pipe: vk::Pipeline) -> bool {
        self.graphics_gpl_fast_handles.contains(&pipe)
    }

    /// Absorb any completed background LTO pipelines, returning superseded
    /// pipelines ready for deferred retirement on the active command buffer.
    ///
    /// Callers synchronize front caches by comparing [`Self::lto_swap_gen_arc`]
    /// and invalidating cached handles when it advances, avoiding `VkPipeline`
    /// handle-reuse ABA corruption when a driver recycles a destroyed handle.
    pub fn absorb_and_drain_lto(&mut self) -> Vec<DeferredResource> {
        self.absorb_ready_lto();
        std::mem::take(&mut self.retired_replaced)
    }

    /// Record the parsed SPIR-V `LocalSize` `(x, y, z)` for compute `program_id`
    /// so `get_or_create_compute` can safely gate `REQUIRE_FULL_SUBGROUPS`.
    pub fn register_compute_local_size(
        &mut self,
        program_id: u64,
        local_size: Option<(u32, u32, u32)>,
    ) {
        self.compute_local_sizes.insert(program_id, local_size);
    }

    /// Lazily query whether `computeFullSubgroups` is enabled on `device`,
    /// returning `Some(max_compute_workgroup_subgroups)` if so.
    pub(crate) fn compute_full_subgroups_max_subgroups(
        &mut self,
        device: &VulkanDevice,
    ) -> Option<u32> {
        match self.compute_full_subgroups_caps {
            FullSubgroupsSupport::Supported(max_subgroups) => return Some(max_subgroups),
            FullSubgroupsSupport::Unsupported => return None,
            FullSubgroupsSupport::Unknown => {}
        }
        let result = if device.compute_required_subgroup_size().is_some() {
            let mut ssc_feat = vk::PhysicalDeviceSubgroupSizeControlFeaturesEXT::default();
            let mut feats2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut ssc_feat);
            let mut ssc_props = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
            let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut ssc_props);
            // SAFETY: `physical_device` belongs to `instance`; Vulkan 1.1+ /
            // `VK_EXT_subgroup_size_control` is confirmed by `compute_required_subgroup_size().is_some()`.
            unsafe {
                device
                    .instance()
                    .get_physical_device_features2(device.physical_device(), &mut feats2);
                device
                    .instance()
                    .get_physical_device_properties2(device.physical_device(), &mut props2);
            }
            (ssc_feat.compute_full_subgroups != 0 && ssc_props.max_compute_workgroup_subgroups > 0)
                .then_some(ssc_props.max_compute_workgroup_subgroups)
        } else {
            None
        };
        self.compute_full_subgroups_caps = result.map_or(
            FullSubgroupsSupport::Unsupported,
            FullSubgroupsSupport::Supported,
        );
        result
    }

    /// Swaps any background-completed LTO pipelines and async GPL shader
    /// libraries into the live caches, queuing superseded pipelines for drop.
    fn absorb_ready_lto(&mut self) {
        // Cleared before draining: a worker queueing during the drain sets the flag
        // again and is picked up by the next lookup.
        if !self.async_ready.load(Ordering::Acquire)
            || !self.async_ready.swap(false, Ordering::AcqRel)
        {
            return;
        }
        self.lto_ready.store(false, Ordering::Release);
        {
            let mut ready_pre = self.ready_pre_rast.lock();
            for (key, lib) in ready_pre.drain(..) {
                self.pre_rast_submitted.remove(&key);
                keep_first(&mut self.gpl_pre_rast, key, lib, &mut self.retired_replaced);
            }
        }
        {
            let mut ready_fs = self.ready_frag_shader.lock();
            for (key, lib) in ready_fs.drain(..) {
                self.frag_shader_submitted.remove(&key);
                keep_first(
                    &mut self.gpl_frag_shader,
                    key,
                    lib,
                    &mut self.retired_replaced,
                );
            }
        }
        let mut swapped_any = false;
        {
            let mut ready = self.ready_lto.lock();
            for (key, lto_pipe) in ready.drain(..) {
                self.graphics_gpl_fast.remove(&key);
                self.graphics_hit_counts.remove(&key);
                if let Some(old) = self.graphics.insert(key, lto_pipe) {
                    self.graphics_gpl_fast_handles.remove(&old);
                    self.retired_replaced.push(DeferredResource::Pipeline(old));
                    swapped_any = true;
                }
            }
        }
        if swapped_any {
            self.lto_swap_gen.fetch_add(1, Ordering::Release);
        }
    }

    /// Drains fast-link pipelines superseded by background LTO optimization so
    /// the caller can submit them to the command recorder's deferred-drop list.
    pub fn drain_retired(&mut self) -> Vec<DeferredResource> {
        std::mem::take(&mut self.retired_replaced)
    }

    /// Number of cached GPL pre-rasterization + fragment shader libraries (diagnostics/tests).
    #[must_use]
    pub fn gpl_shader_library_counts(&self) -> (usize, usize, usize, usize) {
        (
            self.gpl_vertex_input.len(),
            self.gpl_pre_rast.len(),
            self.gpl_frag_shader.len(),
            self.gpl_frag_output.len(),
        )
    }

    /// The cached graphics pipeline for `key`, which is canonical already. Counts as a hit
    /// towards [`HOT_LTO_HIT_THRESHOLD`] if it is still a fast-link pipeline.
    fn hit_graphics(
        &mut self,
        device: &VulkanDevice,
        key: &GraphicsPipelineKey,
        inputs: &GraphicsPipelineCreateInputs<'_>,
        use_dynamic_rendering: bool,
    ) -> Option<vk::Pipeline> {
        let pipe = *self.graphics.get(key)?;
        if self.graphics_gpl_fast.contains(key) {
            let hits = self.graphics_hit_counts.entry(key.clone()).or_insert(0);
            *hits = hits.saturating_add(1);
            if *hits == HOT_LTO_HIT_THRESHOLD
                && !self.submit_monolithic_lto_for_key(device, key, inputs, use_dynamic_rendering)
            {
                // Bounded LTO queue is full; retry after another wave of hits.
                if let Some(h) = self.graphics_hit_counts.get_mut(key) {
                    *h = 0;
                }
            }
        }
        Some(pipe)
    }
}

impl PsoCacheGuard<'_> {
    /// Get or compile a graphics `VkPipeline` matching `key`, returning
    /// `Ok(None)` when `device.skip_draw_while_compiling()` is enabled and a
    /// brand-new GPL shader library was queued onto the background worker pool.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if `vkCreateGraphicsPipelines` fails.
    pub fn get_or_create_graphics_optional(
        &mut self,
        device: &VulkanDevice,
        mut key: GraphicsPipelineKey,
        inputs: &GraphicsPipelineCreateInputs<'_>,
    ) -> Result<Option<vk::Pipeline>, VulkanError> {
        let (use_dynamic_rendering, caps, has_vertex, has_fragment) =
            PipelineCacheStore::canonicalize_key_for_inputs(device, &mut key, inputs);
        let in_flight = Arc::clone(&self.graphics_in_flight);
        self.single_flight(
            &in_flight,
            &key,
            |cache| {
                cache.absorb_ready_lto();
                match cache.hit_graphics(device, &key, inputs, use_dynamic_rendering) {
                    Some(pipe) => Some(Some(pipe)),
                    None => cache.failed_graphics.contains(&key).then_some(None),
                }
            },
            |cache| {
                let prof_t0 = ryujinx_common::performance_counter::perf_prof::enabled()
                    .then(std::time::Instant::now);
                let record_compile = || {
                    if let Some(t0) = prof_t0 {
                        ryujinx_common::performance_counter::perf_prof::record_vk_pso_compile(
                            u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                        );
                    }
                };
                // Under dynamic rendering + EDS2, `rasterizer_discard` on VS+FS programs
                // was canonicalized to `false` above (dynamic `RASTERIZER_DISCARD_ENABLE`),
                // keeping discard-toggle draws GPL-eligible! Depth-only (`!has_fragment`)
                // passes with `!rasterizer_discard` are also GPL-eligible (0-stage FS lib).
                if device.graphics_pipeline_library_supported()
                    && device.async_pipeline_compile()
                    && !key.rasterizer_discard
                    && has_vertex
                {
                    match cache.try_create_graphics_gpl(
                        device,
                        &key,
                        inputs,
                        use_dynamic_rendering,
                        caps,
                        has_fragment,
                    ) {
                        Ok(Some(pipe)) => {
                            record_compile();
                            return Ok(Some(cache.keep_fast_link(&key, pipe)));
                        }
                        Ok(None) => return Ok(None),
                        Err(e) => {
                            tracing::debug!(
                                "GPL graphics pipeline creation failed (program_id={}): {e}; falling back to monolithic",
                                key.program_id
                            );
                        }
                    }
                }

                let res = cache
                    .create_graphics_monolithic(device, key.clone(), inputs, use_dynamic_rendering)
                    .map(Some);
                if let Err(ref e) = res {
                    if !is_oom_error(e) {
                        cache.failed_graphics.insert(key.clone());
                    }
                }
                record_compile();
                res
            },
        )
    }

    /// Get or compile a graphics `VkPipeline` matching `key` synchronously
    /// (ignoring `skip_draw_while_compiling`; used by tests and fallback paths).
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if `vkCreateGraphicsPipelines` fails.
    pub fn get_or_create_graphics(
        &mut self,
        device: &VulkanDevice,
        mut key: GraphicsPipelineKey,
        inputs: &GraphicsPipelineCreateInputs<'_>,
    ) -> Result<vk::Pipeline, VulkanError> {
        let (use_dynamic_rendering, caps, has_vertex, has_fragment) =
            PipelineCacheStore::canonicalize_key_for_inputs(device, &mut key, inputs);
        let in_flight = Arc::clone(&self.graphics_in_flight);
        self.single_flight(
            &in_flight,
            &key,
            |cache| {
                cache.absorb_ready_lto();
                cache.hit_graphics(device, &key, inputs, use_dynamic_rendering)
            },
            |cache| {
                if device.graphics_pipeline_library_supported()
                    && device.async_pipeline_compile()
                    && !key.rasterizer_discard
                    && has_vertex
                {
                    if let Ok(Some(pipe)) = cache.try_create_graphics_gpl_sync(
                        device,
                        &key,
                        inputs,
                        use_dynamic_rendering,
                        caps,
                        has_fragment,
                    ) {
                        return Ok(cache.keep_fast_link(&key, pipe));
                    }
                }

                cache.create_graphics_monolithic(device, key.clone(), inputs, use_dynamic_rendering)
            },
        )
    }

    /// Cache the pipeline that was just linked for `key`, as one that is worth optimizing
    /// once it is hot.
    fn keep_fast_link(&mut self, key: &GraphicsPipelineKey, pipe: vk::Pipeline) -> vk::Pipeline {
        let store = &mut *self.guard;
        let kept = keep_first(
            &mut store.graphics,
            key.clone(),
            pipe,
            &mut store.retired_replaced,
        );
        if kept == pipe {
            store.graphics_gpl_fast.insert(key.clone());
            store.graphics_gpl_fast_handles.insert(pipe);
            store.graphics_hit_counts.insert(key.clone(), 1);
        }
        kept
    }

    /// Cache the pre-rasterization library that was just compiled for `key`.
    fn keep_pre_rast(&mut self, key: GplPreRastKey, lib: vk::Pipeline) -> vk::Pipeline {
        let store = &mut *self.guard;
        keep_first(
            &mut store.gpl_pre_rast,
            key,
            lib,
            &mut store.retired_replaced,
        )
    }

    /// Cache the fragment shader library that was just compiled for `key`.
    fn keep_frag_shader(&mut self, key: GplFragShaderKey, lib: vk::Pipeline) -> vk::Pipeline {
        let store = &mut *self.guard;
        keep_first(
            &mut store.gpl_frag_shader,
            key,
            lib,
            &mut store.retired_replaced,
        )
    }

    fn create_graphics_monolithic(
        &mut self,
        device: &VulkanDevice,
        key: GraphicsPipelineKey,
        inputs: &GraphicsPipelineCreateInputs<'_>,
        use_dynamic_rendering: bool,
    ) -> Result<vk::Pipeline, VulkanError> {
        let caps = MonolithicPipelineCaps::from_device(device, use_dynamic_rendering);
        let driver_cache = device.driver_cache();
        let pipeline = self.compile_unlocked(device, PsoWork::GfxMono, || {
            driver_cache.create_pipeline(key.program_id, |cache, flags| {
                build_graphics_monolithic_pipeline(
                    device.device(),
                    cache,
                    &key,
                    inputs.stages,
                    inputs.render_pass,
                    caps,
                    flags,
                )
            })
        })?;
        device.record_pipeline_compiled();
        let store = &mut *self.guard;
        Ok(keep_first(
            &mut store.graphics,
            key,
            pipeline,
            &mut store.retired_replaced,
        ))
    }

    /// Builds or reuses the 4 `VK_EXT_graphics_pipeline_library` parts, fast-links
    /// an executable pipeline immediately, and dispatches a background LTO link job
    /// against the cache of the program. When `allow_skip_draw` is true
    /// and a shader library is not yet compiled, dispatches its compilation off the
    /// GPU thread and returns `Ok(None)`.
    fn try_create_graphics_gpl_sync(
        &mut self,
        device: &VulkanDevice,
        key: &GraphicsPipelineKey,
        inputs: &GraphicsPipelineCreateInputs<'_>,
        use_dynamic_rendering: bool,
        caps: DynamicStateCaps,
        has_fragment: bool,
    ) -> Result<Option<vk::Pipeline>, VulkanError> {
        self.try_create_graphics_gpl_impl(
            device,
            key,
            inputs,
            use_dynamic_rendering,
            caps,
            has_fragment,
            false,
        )
    }

    fn try_create_graphics_gpl(
        &mut self,
        device: &VulkanDevice,
        key: &GraphicsPipelineKey,
        inputs: &GraphicsPipelineCreateInputs<'_>,
        use_dynamic_rendering: bool,
        caps: DynamicStateCaps,
        has_fragment: bool,
    ) -> Result<Option<vk::Pipeline>, VulkanError> {
        self.try_create_graphics_gpl_impl(
            device,
            key,
            inputs,
            use_dynamic_rendering,
            caps,
            has_fragment,
            device.skip_draw_while_compiling(),
        )
    }

    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    fn try_create_graphics_gpl_impl(
        &mut self,
        device: &VulkanDevice,
        key: &GraphicsPipelineKey,
        inputs: &GraphicsPipelineCreateInputs<'_>,
        use_dynamic_rendering: bool,
        caps: DynamicStateCaps,
        has_fragment: bool,
        allow_skip_draw: bool,
    ) -> Result<Option<vk::Pipeline>, VulkanError> {
        let dev = device.device();
        let driver_cache = device.driver_cache();
        // Shader libraries always go to the cache of their program, whichever thread compiles
        // them, so a later miss finds everything the driver has compiled before.
        let program_id = key.program_id;
        // Pure GPL fast-link (`LIBRARY_KHR`) without `RETAIN_LINK_TIME_OPTIMIZATION_INFO_EXT`:
        // avoids retaining driver-internal LLVM/IGC IR across every shader library
        // and prevents multi-second background LTO CPU/lock stalls on scene transitions.
        let lib_flags = vk::PipelineCreateFlags::LIBRARY_KHR;
        let use_vids = use_dynamic_rendering && caps.vids;

        // 1. Vertex Input Interface library.
        let vi_key = GplVertexInputKey {
            topology_raw: key.topology_raw,
            primitive_restart: key.primitive_restart,
            use_vids,
            vertex_bindings: key.vertex_bindings.clone(),
            vertex_attribs: key.vertex_attribs.clone(),
        };
        let vi_lib = if let Some(&lib) = self.gpl_vertex_input.get(&vi_key) {
            lib
        } else {
            let bindings: Vec<vk::VertexInputBindingDescription> = if use_vids {
                Vec::new()
            } else {
                key.vertex_bindings
                    .iter()
                    .map(|b| {
                        vk::VertexInputBindingDescription::default()
                            .binding(b.binding)
                            .stride(b.stride)
                            .input_rate(vk::VertexInputRate::from_raw(b.input_rate_raw))
                    })
                    .collect()
            };
            let attribs: Vec<vk::VertexInputAttributeDescription> = if use_vids {
                Vec::new()
            } else {
                key.vertex_attribs
                    .iter()
                    .map(|a| {
                        vk::VertexInputAttributeDescription::default()
                            .location(a.location)
                            .binding(a.binding)
                            .format(vk::Format::from_raw(a.format_raw))
                            .offset(a.offset)
                    })
                    .collect()
            };
            let max_div = device.max_vertex_attrib_divisor().max(1);
            let divisors: Vec<vk::VertexInputBindingDivisorDescriptionEXT> = if !use_vids
                && device.vertex_attribute_divisor_supported()
            {
                key.vertex_bindings
                    .iter()
                    .filter(|b| {
                        b.input_rate_raw == vk::VertexInputRate::INSTANCE.as_raw()
                            && b.divisor != 1
                            && (b.divisor != 0 || device.vertex_attribute_zero_divisor_supported())
                    })
                    .map(|b| {
                        vk::VertexInputBindingDivisorDescriptionEXT::default()
                            .binding(b.binding)
                            .divisor(b.divisor.min(max_div))
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let mut divisor_state = vk::PipelineVertexInputDivisorStateCreateInfoEXT::default()
                .vertex_binding_divisors(&divisors);
            let mut vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
                .vertex_binding_descriptions(&bindings)
                .vertex_attribute_descriptions(&attribs);
            if !divisors.is_empty() {
                vertex_input = vertex_input.push_next(&mut divisor_state);
            }
            let topology = vk::PrimitiveTopology::from_raw(key.topology_raw);
            let topology_supports_restart = if device.primitive_topology_list_restart_supported() {
                device.primitive_topology_patch_list_restart_supported()
                    || topology != vk::PrimitiveTopology::PATCH_LIST
            } else {
                matches!(
                    topology,
                    vk::PrimitiveTopology::LINE_STRIP
                        | vk::PrimitiveTopology::TRIANGLE_STRIP
                        | vk::PrimitiveTopology::TRIANGLE_FAN
                        | vk::PrimitiveTopology::LINE_STRIP_WITH_ADJACENCY
                        | vk::PrimitiveTopology::TRIANGLE_STRIP_WITH_ADJACENCY
                )
            };
            let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(topology)
                .primitive_restart_enable(key.primitive_restart && topology_supports_restart);
            let mut vi_dyn = Vec::with_capacity(3);
            if caps.eds1 {
                vi_dyn.push(vk::DynamicState::PRIMITIVE_TOPOLOGY);
            }
            if caps.eds2 {
                vi_dyn.push(vk::DynamicState::PRIMITIVE_RESTART_ENABLE);
            }
            if use_vids {
                vi_dyn.push(vk::DynamicState::VERTEX_INPUT_EXT);
            }
            let vi_dynamic_state =
                vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&vi_dyn);
            let mut gpl_info = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
                .flags(vk::GraphicsPipelineLibraryFlagsEXT::VERTEX_INPUT_INTERFACE);
            let mut pipe_info = vk::GraphicsPipelineCreateInfo::default()
                .flags(lib_flags)
                .input_assembly_state(&input_assembly)
                .push_next(&mut gpl_info);
            if !use_vids {
                pipe_info = pipe_info.vertex_input_state(&vertex_input);
            }
            if !vi_dyn.is_empty() {
                pipe_info = pipe_info.dynamic_state(&vi_dynamic_state);
            }
            let lib = self
                .unlocked(|| {
                    let _first = device.begin_foreground_gpl();
                    driver_cache.create_shared_library(|cache| {
                        // SAFETY: valid GPL vertex-input library create info.
                        unsafe { dev.create_graphics_pipelines(cache, &[pipe_info], None) }
                    })
                })
                .map_err(|(_, e)| VulkanError::Vk(e))?[0];
            if lib == vk::Pipeline::null() {
                tracing::warn!(
                    "GPL vertex-input library returned VK_NULL_HANDLE (program_id={}); falling back to monolithic",
                    key.program_id
                );
                return Err(VulkanError::Vk(vk::Result::ERROR_UNKNOWN));
            }
            let store = &mut *self.guard;
            keep_first(
                &mut store.gpl_vertex_input,
                vi_key,
                lib,
                &mut store.retired_replaced,
            )
        };

        // 2 & 3. Pre-Rasterization Shaders and Fragment Shader libraries.
        let topology = vk::PrimitiveTopology::from_raw(key.topology_raw);
        let is_patch_list = topology == vk::PrimitiveTopology::PATCH_LIST;
        let pre_key = GplPreRastKey::for_draw(key, use_dynamic_rendering, caps, has_fragment);
        let fs_key = GplFragShaderKey {
            program_id: key.program_id,
            pipeline_layout: key.pipeline_layout,
            samples: key.render_pass_key.samples,
            has_fragment,
            legacy_render_pass_key: if use_dynamic_rendering {
                None
            } else {
                Some(key.render_pass_key)
            },
            depth_test: key.depth_test,
            depth_write: key.depth_write,
            depth_compare_raw: key.depth_compare_raw,
            stencil_test: key.stencil_test,
            stencil_front: key.stencil_front,
            stencil_back: key.stencil_back,
            alpha_to_coverage_enable: key.alpha_to_coverage_enable,
            alpha_to_one_enable: key.alpha_to_one_enable,
        };
        let mut pre_lib_opt = self.gpl_pre_rast.get(&pre_key).copied();
        let mut fs_lib_opt = self.gpl_frag_shader.get(&fs_key).copied();

        // Check formatless `GraphicsGplPrewarmer` on miss for O(1) claim!
        if use_dynamic_rendering {
            if pre_lib_opt.is_none() {
                if let Some(lib) = device.graphics_prewarm().claim_pre_rast(&pre_key) {
                    self.gpl_pre_rast.insert(pre_key.clone(), lib);
                    pre_lib_opt = Some(lib);
                }
            }
            if has_fragment && fs_lib_opt.is_none() {
                if let Some(lib) = device.graphics_prewarm().claim_frag_shader(&fs_key) {
                    self.gpl_frag_shader.insert(fs_key.clone(), lib);
                    fs_lib_opt = Some(lib);
                }
            }
        }

        let has_tcs = inputs
            .stages
            .iter()
            .any(|&(s, _)| s == ShaderStage::TessellationControl);
        let has_eval_stage = inputs
            .stages
            .iter()
            .any(|&(s, _)| s == ShaderStage::TessellationEvaluation);
        if (has_tcs || has_eval_stage) && (!is_patch_list || !has_tcs || !has_eval_stage) {
            tracing::warn!(
                "stripping inactive/incomplete tessellation stages in GPL PSO (program_id={}, topology={topology:?}, has_tcs={has_tcs}, has_tes={has_eval_stage}, pcp={})",
                key.program_id,
                key.patch_control_points,
            );
        }
        let allow_tess = is_patch_list && has_tcs && has_eval_stage;
        // Skip repeated synchronous GPL driver retries for libraries that already
        // failed non-OOM compilation; caller falls back cleanly to monolithic.
        if !allow_skip_draw
            && (self.failed_pre_rast.lock().contains(&pre_key)
                || self.failed_frag_shader.lock().contains(&fs_key))
        {
            return Err(VulkanError::Vk(vk::Result::ERROR_UNKNOWN));
        }
        let is_oom = |err: &VulkanError| {
            matches!(
                err,
                VulkanError::Vk(
                    vk::Result::ERROR_OUT_OF_HOST_MEMORY | vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
                )
            )
        };
        let fill_non_solid = device.fill_mode_non_solid_supported();
        // Fast dual-stage parallel compile: when BOTH shader libraries miss in
        // synchronous mode (and there is a fragment shader), compile pre-rasterization
        // on the dedicated normal-priority sync worker while compiling fragment
        // simultaneously on `GPU.MainThread`, both against the cache of the program so they hit
        // libraries prewarmed by `GraphicsGplPrewarmer` on 4 GiB GPUs. If the driver only gets
        // one library at a time anyway, both are compiled here, one after the other.
        if !allow_skip_draw
            && has_fragment
            && pre_lib_opt.is_none()
            && fs_lib_opt.is_none()
            && !driver_cache.serializes_gpl()
        {
            let pre_stages_owned: Vec<(vk::ShaderStageFlags, vk::ShaderModule)> = inputs
                .stages
                .iter()
                .filter_map(|&(stage, module)| {
                    let flag = shader_stage_to_vk(stage);
                    if flag == vk::ShaderStageFlags::COMPUTE
                        || flag == vk::ShaderStageFlags::FRAGMENT
                    {
                        return None;
                    }
                    if !allow_tess
                        && matches!(
                            flag,
                            vk::ShaderStageFlags::TESSELLATION_CONTROL
                                | vk::ShaderStageFlags::TESSELLATION_EVALUATION
                        )
                    {
                        return None;
                    }
                    Some((flag, module))
                })
                .collect();
            let fs_stages_owned: Vec<vk::ShaderModule> = inputs
                .stages
                .iter()
                .filter_map(|&(stage, module)| (stage == ShaderStage::Fragment).then_some(module))
                .collect();
            let render_pass = inputs.render_pass;
            let (tx, rx) = std::sync::mpsc::sync_channel::<Result<vk::Pipeline, VulkanError>>(1);
            let bg_dev = dev.clone();
            let bg_pre_key = pre_key.clone();
            let bg_driver_cache = Arc::clone(driver_cache);
            let (pre_res, fs_res) = self.compile_unlocked(device, PsoWork::GfxLib, || {
                device.spawn_sync_gpl(Box::new(move || {
                    let res = bg_driver_cache.create_library(program_id, |cache, flags| {
                        if use_dynamic_rendering {
                            build_gpl_pre_rast_library_formatless(
                                &bg_dev,
                                cache,
                                lib_flags | flags,
                                &bg_pre_key,
                                &pre_stages_owned,
                                caps,
                                fill_non_solid,
                            )
                        } else {
                            build_gpl_pre_rast_library_legacy(
                                &bg_dev,
                                cache,
                                lib_flags | flags,
                                &bg_pre_key,
                                &pre_stages_owned,
                                render_pass,
                                caps.depth_clip_control,
                                fill_non_solid,
                                caps.depth_clamp,
                                caps.wide_lines,
                                caps.eds1,
                                caps.eds2,
                            )
                        }
                    });
                    let _ = tx.send(res);
                }));
                let fs_res = driver_cache.create_library(program_id, |cache, flags| {
                    if use_dynamic_rendering {
                        build_gpl_frag_shader_library_formatless(
                            dev,
                            cache,
                            lib_flags | flags,
                            &fs_key,
                            &fs_stages_owned,
                            caps,
                        )
                    } else {
                        build_gpl_frag_shader_library_legacy(
                            dev,
                            cache,
                            lib_flags | flags,
                            &fs_key,
                            &fs_stages_owned,
                            render_pass,
                            caps.alpha_to_one,
                            caps.eds1,
                        )
                    }
                });
                let pre_res = rx
                    .recv()
                    .unwrap_or(Err(VulkanError::Vk(vk::Result::ERROR_UNKNOWN)));
                (pre_res, fs_res)
            });
            match (pre_res, fs_res) {
                (Ok(pre_lib), Ok(fs_lib)) => {
                    pre_lib_opt = Some(self.keep_pre_rast(pre_key, pre_lib));
                    fs_lib_opt = Some(self.keep_frag_shader(fs_key, fs_lib));
                }
                (Ok(pre_lib), Err(e)) => {
                    self.keep_pre_rast(pre_key, pre_lib);
                    if !is_oom(&e) {
                        self.failed_frag_shader.lock().insert(fs_key);
                    }
                    return Err(e);
                }
                (Err(e), Ok(fs_lib)) => {
                    self.keep_frag_shader(fs_key, fs_lib);
                    if !is_oom(&e) {
                        self.failed_pre_rast.lock().insert(pre_key);
                    }
                    return Err(e);
                }
                (Err(e), Err(fe)) => {
                    if !is_oom(&e) {
                        self.failed_pre_rast.lock().insert(pre_key);
                    }
                    if !is_oom(&fe) {
                        self.failed_frag_shader.lock().insert(fs_key);
                    }
                    return Err(e);
                }
            }
        } else {
            if pre_lib_opt.is_none() {
                let pre_stages_owned: Vec<(vk::ShaderStageFlags, vk::ShaderModule)> = inputs
                    .stages
                    .iter()
                    .filter_map(|&(stage, module)| {
                        let flag = shader_stage_to_vk(stage);
                        if flag == vk::ShaderStageFlags::COMPUTE
                            || flag == vk::ShaderStageFlags::FRAGMENT
                        {
                            return None;
                        }
                        if !allow_tess
                            && matches!(
                                flag,
                                vk::ShaderStageFlags::TESSELLATION_CONTROL
                                    | vk::ShaderStageFlags::TESSELLATION_EVALUATION
                            )
                        {
                            return None;
                        }
                        Some((flag, module))
                    })
                    .collect();
                let render_pass = inputs.render_pass;
                if allow_skip_draw {
                    if self.failed_pre_rast.lock().contains(&pre_key) {
                        self.pre_rast_submitted.remove(&pre_key);
                        return Err(VulkanError::Vk(vk::Result::ERROR_UNKNOWN));
                    }
                    if self.pre_rast_submitted.insert(pre_key.clone()) {
                        let bg_dev = dev.clone();
                        let bg_key = pre_key.clone();
                        let bg_ready = Arc::clone(&self.ready_pre_rast);
                        let bg_signal = Arc::clone(&self.async_ready);
                        let bg_failed = Arc::clone(&self.failed_pre_rast);
                        let bg_guard = Arc::clone(&self.lto_guard);
                        let bg_driver_cache = Arc::clone(driver_cache);
                        let bg_foreground = Arc::clone(device.foreground_compiles());
                        let bg_evicted = Arc::clone(&self.evicted_programs);
                        let bg_destroyed = Arc::clone(&self.destroyed);
                        let bg_prog_id = pre_key.program_id;
                        device.inc_compiling_pipelines();
                        let compiling_counter = device.compiling_counter_arc();
                        device.spawn_background(Box::new(move || {
                            struct DecGuard(Arc<std::sync::atomic::AtomicU64>);
                            impl Drop for DecGuard {
                                fn drop(&mut self) {
                                    self.0.fetch_sub(1, Ordering::Relaxed);
                                }
                            }
                            let _dec = DecGuard(compiling_counter);
                            let (_turn, _read) = background_library_turn(
                                || bg_driver_cache.lock_gpl_compile(),
                                &bg_foreground,
                                &bg_guard,
                                &bg_destroyed,
                            );
                            if bg_destroyed.load(Ordering::Acquire)
                                || bg_evicted.lock().contains(&bg_prog_id)
                            {
                                return;
                            }
                            let res = bg_driver_cache.create_pipeline(program_id, |cache, flags| {
                                if use_dynamic_rendering {
                                    build_gpl_pre_rast_library_formatless(
                                        &bg_dev,
                                        cache,
                                        lib_flags | flags,
                                        &bg_key,
                                        &pre_stages_owned,
                                        caps,
                                        fill_non_solid,
                                    )
                                } else {
                                    build_gpl_pre_rast_library_legacy(
                                        &bg_dev,
                                        cache,
                                        lib_flags | flags,
                                        &bg_key,
                                        &pre_stages_owned,
                                        render_pass,
                                        caps.depth_clip_control,
                                        fill_non_solid,
                                        caps.depth_clamp,
                                        caps.wide_lines,
                                        caps.eds1,
                                        caps.eds2,
                                    )
                                }
                            });
                            match res {
                                Ok(lib) => {
                                    bg_ready.lock().push((bg_key, lib));
                                    bg_signal.store(true, Ordering::Release);
                                }
                                Err(e) => {
                                    tracing::warn!(
                                        "background GPL pre-raster library failed (program_id={bg_prog_id}): {e}"
                                    );
                                    if !is_oom_error(&e) {
                                        bg_failed.lock().insert(bg_key);
                                    }
                                }
                            }
                        }));
                    }
                } else {
                    let res = self.compile_unlocked(device, PsoWork::GfxLib, || {
                        let _first = device.begin_foreground_gpl();
                        driver_cache.create_library(program_id, |cache, flags| {
                            if use_dynamic_rendering {
                                build_gpl_pre_rast_library_formatless(
                                    dev,
                                    cache,
                                    lib_flags | flags,
                                    &pre_key,
                                    &pre_stages_owned,
                                    caps,
                                    fill_non_solid,
                                )
                            } else {
                                build_gpl_pre_rast_library_legacy(
                                    dev,
                                    cache,
                                    lib_flags | flags,
                                    &pre_key,
                                    &pre_stages_owned,
                                    render_pass,
                                    caps.depth_clip_control,
                                    fill_non_solid,
                                    caps.depth_clamp,
                                    caps.wide_lines,
                                    caps.eds1,
                                    caps.eds2,
                                )
                            }
                        })
                    });
                    let lib = match res {
                        Ok(lib) => lib,
                        Err(e) => {
                            if !is_oom(&e) {
                                self.failed_pre_rast.lock().insert(pre_key);
                            }
                            return Err(e);
                        }
                    };
                    pre_lib_opt = Some(self.keep_pre_rast(pre_key, lib));
                }
            }

            if fs_lib_opt.is_none() {
                let fs_stages_owned: Vec<vk::ShaderModule> = inputs
                    .stages
                    .iter()
                    .filter_map(|&(stage, module)| {
                        (stage == ShaderStage::Fragment).then_some(module)
                    })
                    .collect();
                let render_pass = inputs.render_pass;
                if allow_skip_draw && has_fragment {
                    if self.failed_frag_shader.lock().contains(&fs_key) {
                        self.frag_shader_submitted.remove(&fs_key);
                        return Err(VulkanError::Vk(vk::Result::ERROR_UNKNOWN));
                    }
                    if self.frag_shader_submitted.insert(fs_key.clone()) {
                        let bg_dev = dev.clone();
                        let bg_key = fs_key.clone();
                        let bg_ready = Arc::clone(&self.ready_frag_shader);
                        let bg_signal = Arc::clone(&self.async_ready);
                        let bg_failed = Arc::clone(&self.failed_frag_shader);
                        let bg_guard = Arc::clone(&self.lto_guard);
                        let bg_driver_cache = Arc::clone(driver_cache);
                        let bg_foreground = Arc::clone(device.foreground_compiles());
                        let bg_evicted = Arc::clone(&self.evicted_programs);
                        let bg_destroyed = Arc::clone(&self.destroyed);
                        let bg_prog_id = fs_key.program_id;
                        device.inc_compiling_pipelines();
                        let compiling_counter = device.compiling_counter_arc();
                        device.spawn_background(Box::new(move || {
                            struct DecGuard(Arc<std::sync::atomic::AtomicU64>);
                            impl Drop for DecGuard {
                                fn drop(&mut self) {
                                    self.0.fetch_sub(1, Ordering::Relaxed);
                                }
                            }
                            let _dec = DecGuard(compiling_counter);
                            let (_turn, _read) = background_library_turn(
                                || bg_driver_cache.lock_gpl_compile(),
                                &bg_foreground,
                                &bg_guard,
                                &bg_destroyed,
                            );
                            if bg_destroyed.load(Ordering::Acquire)
                                || bg_evicted.lock().contains(&bg_prog_id)
                            {
                                return;
                            }
                            let res = bg_driver_cache.create_pipeline(program_id, |cache, flags| {
                                if use_dynamic_rendering {
                                    build_gpl_frag_shader_library_formatless(
                                        &bg_dev,
                                        cache,
                                        lib_flags | flags,
                                        &bg_key,
                                        &fs_stages_owned,
                                        caps,
                                    )
                                } else {
                                    build_gpl_frag_shader_library_legacy(
                                        &bg_dev,
                                        cache,
                                        lib_flags | flags,
                                        &bg_key,
                                        &fs_stages_owned,
                                        render_pass,
                                        caps.alpha_to_one,
                                        caps.eds1,
                                    )
                                }
                            });
                            match res {
                                Ok(lib) => {
                                    bg_ready.lock().push((bg_key, lib));
                                    bg_signal.store(true, Ordering::Release);
                                }
                                Err(e) => {
                                    tracing::warn!(
                                        "background GPL fragment library failed (program_id={bg_prog_id}): {e}"
                                    );
                                    if !is_oom_error(&e) {
                                        bg_failed.lock().insert(bg_key);
                                    }
                                }
                            }
                        }));
                    }
                } else {
                    let res = self.compile_unlocked(device, PsoWork::GfxLib, || {
                        let _first = device.begin_foreground_gpl();
                        driver_cache.create_library(program_id, |cache, flags| {
                            if use_dynamic_rendering {
                                build_gpl_frag_shader_library_formatless(
                                    dev,
                                    cache,
                                    lib_flags | flags,
                                    &fs_key,
                                    &fs_stages_owned,
                                    caps,
                                )
                            } else {
                                build_gpl_frag_shader_library_legacy(
                                    dev,
                                    cache,
                                    lib_flags | flags,
                                    &fs_key,
                                    &fs_stages_owned,
                                    render_pass,
                                    caps.alpha_to_one,
                                    caps.eds1,
                                )
                            }
                        })
                    });
                    let lib = match res {
                        Ok(lib) => lib,
                        Err(e) => {
                            if !is_oom(&e) {
                                self.failed_frag_shader.lock().insert(fs_key);
                            }
                            return Err(e);
                        }
                    };
                    fs_lib_opt = Some(self.keep_frag_shader(fs_key, lib));
                }
            }
        }

        // If `allow_skip_draw` queued either shader library off-thread, skip this draw cleanly.
        let (Some(pre_lib), Some(fs_lib)) = (pre_lib_opt, fs_lib_opt) else {
            return Ok(None);
        };

        // 4. Fragment Output Interface library.
        let frag_out_key = GplFragOutputKey {
            render_pass_key: key.render_pass_key,
            dynamic_rendering: use_dynamic_rendering,
            logic_op_enable: key.logic_op_enable,
            logic_op_raw: key.logic_op_raw,
            alpha_to_coverage_enable: key.alpha_to_coverage_enable,
            alpha_to_one_enable: key.alpha_to_one_enable,
            color_blends: key.color_blends,
        };
        let frag_out_lib = if let Some(&lib) = self.gpl_frag_output.get(&frag_out_key) {
            lib
        } else {
            let multisample = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(key.render_pass_key.samples)
                .alpha_to_coverage_enable(key.alpha_to_coverage_enable)
                .alpha_to_one_enable(key.alpha_to_one_enable && caps.alpha_to_one);
            let color_count =
                usize::from(key.render_pass_key.color_count).min(MAX_COLOR_ATTACHMENTS);
            let mut blend_attachments = Vec::with_capacity(color_count);
            for i in 0..color_count {
                let mut att = if !caps.independent_blend && i > 0 {
                    key.color_blends[0].to_vk()
                } else {
                    key.color_blends[i].to_vk()
                };
                if !caps.dual_src_blend || i >= 1 {
                    sanitize_dual_src_attachment(&mut att);
                }
                blend_attachments.push(att);
            }
            let color_blend = vk::PipelineColorBlendStateCreateInfo::default()
                .logic_op_enable(key.logic_op_enable && caps.logic_op)
                .logic_op(vk::LogicOp::from_raw(key.logic_op_raw))
                .attachments(&blend_attachments);
            let mut fo_dyn = Vec::with_capacity(8);
            fo_dyn.push(vk::DynamicState::BLEND_CONSTANTS);
            if use_dynamic_rendering {
                if caps.eds3.contains(Eds3Features::LOGIC_OP_ENABLE) {
                    fo_dyn.push(vk::DynamicState::LOGIC_OP_ENABLE_EXT);
                }
                if caps.eds2_logic_op {
                    fo_dyn.push(vk::DynamicState::LOGIC_OP_EXT);
                }
                if caps.eds3.contains(Eds3Features::ALPHA_TO_COVERAGE_ENABLE) {
                    fo_dyn.push(vk::DynamicState::ALPHA_TO_COVERAGE_ENABLE_EXT);
                }
                if caps.eds3.contains(Eds3Features::ALPHA_TO_ONE_ENABLE) {
                    fo_dyn.push(vk::DynamicState::ALPHA_TO_ONE_ENABLE_EXT);
                }
                if color_count > 0 {
                    if caps.eds3.contains(Eds3Features::COLOR_BLEND_ENABLE) {
                        fo_dyn.push(vk::DynamicState::COLOR_BLEND_ENABLE_EXT);
                    }
                    if caps.eds3.contains(Eds3Features::COLOR_BLEND_EQUATION) {
                        fo_dyn.push(vk::DynamicState::COLOR_BLEND_EQUATION_EXT);
                    }
                    if caps.eds3.contains(Eds3Features::COLOR_WRITE_MASK) {
                        fo_dyn.push(vk::DynamicState::COLOR_WRITE_MASK_EXT);
                    }
                }
            }
            let dynamic_state =
                vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&fo_dyn);
            let mut gpl_info = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
                .flags(vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_OUTPUT_INTERFACE);
            let (depth_fmt, stencil_fmt) = key.render_pass_key.depth_stencil_rendering_formats();
            let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
                .view_mask(0)
                .color_attachment_formats(&key.render_pass_key.color_formats[..color_count])
                .depth_attachment_format(depth_fmt)
                .stencil_attachment_format(stencil_fmt);
            let mut pipe_info = vk::GraphicsPipelineCreateInfo::default()
                .flags(lib_flags)
                .multisample_state(&multisample)
                .color_blend_state(&color_blend)
                .dynamic_state(&dynamic_state)
                .subpass(0)
                .push_next(&mut gpl_info);
            if use_dynamic_rendering {
                pipe_info = pipe_info
                    .render_pass(vk::RenderPass::null())
                    .push_next(&mut rendering_info);
            } else {
                pipe_info = pipe_info.render_pass(inputs.render_pass);
            }
            let lib = self
                .unlocked(|| {
                    let _first = device.begin_foreground_gpl();
                    driver_cache.create_shared_library(|cache| {
                        // SAFETY: valid GPL fragment-output library create info.
                        unsafe { dev.create_graphics_pipelines(cache, &[pipe_info], None) }
                    })
                })
                .map_err(|(_, e)| VulkanError::Vk(e))?[0];
            if lib == vk::Pipeline::null() {
                tracing::warn!(
                    "GPL fragment-output library returned VK_NULL_HANDLE (program_id={}); falling back to monolithic",
                    key.program_id
                );
                return Err(VulkanError::Vk(vk::Result::ERROR_UNKNOWN));
            }
            let store = &mut *self.guard;
            keep_first(
                &mut store.gpl_frag_output,
                frag_out_key,
                lib,
                &mut store.retired_replaced,
            )
        };

        if vi_lib == vk::Pipeline::null()
            || pre_lib == vk::Pipeline::null()
            || fs_lib == vk::Pipeline::null()
            || frag_out_lib == vk::Pipeline::null()
        {
            tracing::warn!(
                "GPL fast-link aborted due to null library handle (program_id={}, vi={}, pre={}, fs={}, fo={})",
                key.program_id,
                vi_lib != vk::Pipeline::null(),
                pre_lib != vk::Pipeline::null(),
                fs_lib != vk::Pipeline::null(),
                frag_out_lib != vk::Pipeline::null(),
            );
            return Err(VulkanError::Vk(vk::Result::ERROR_UNKNOWN));
        }

        // 5. Instant fast-link combining the 4 cached GPL libraries into a live pipeline.
        let libs = [vi_lib, pre_lib, fs_lib, frag_out_lib];
        let mut link_info = vk::PipelineLibraryCreateInfoKHR::default().libraries(&libs);
        let fast_gp = vk::GraphicsPipelineCreateInfo::default()
            .layout(key.pipeline_layout)
            .push_next(&mut link_info);
        let linked = self.unlocked(|| {
            let _first = device.begin_foreground_gpl();
            let started = Instant::now();
            let linked = driver_cache.create_shared_library(|cache| {
                // SAFETY: all 4 libraries and `pipeline_layout` are live. Cached libraries are
                // never replaced, and evicting them waits for this thread, see `lto_guard`.
                unsafe { dev.create_graphics_pipelines(cache, &[fast_gp], None) }
            });
            driver_cache
                .stats()
                .record(PsoWork::GfxFastLink, started.elapsed());
            linked
        });
        let fast_pipe = linked.map_err(|(_, e)| VulkanError::Vk(e))?[0];
        if fast_pipe == vk::Pipeline::null() {
            tracing::warn!(
                "GPL fast-link returned VK_NULL_HANDLE (program_id={}); falling back to monolithic",
                key.program_id
            );
            return Err(VulkanError::Vk(vk::Result::ERROR_UNKNOWN));
        }
        device.record_gpl_fast_link();
        device.record_pipeline_compiled();

        Ok(Some(fast_pipe))
    }

    /// Get or compile a compute `VkPipeline` matching `key`.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if `vkCreateComputePipelines` fails.
    pub fn get_or_create_compute(
        &mut self,
        device: &VulkanDevice,
        key: ComputePipelineKey,
        module: vk::ShaderModule,
        uses_subgroups: bool,
    ) -> Result<vk::Pipeline, VulkanError> {
        let in_flight = Arc::clone(&self.compute_in_flight);
        self.single_flight(
            &in_flight,
            &key,
            |cache| cache.compute.get(&key).copied(),
            |cache| cache.compile_compute(device, key, module, uses_subgroups),
        )
    }

    /// Compiles what [`Self::get_or_create_compute`] did not find.
    fn compile_compute(
        &mut self,
        device: &VulkanDevice,
        key: ComputePipelineKey,
        module: vk::ShaderModule,
        uses_subgroups: bool,
    ) -> Result<vk::Pipeline, VulkanError> {
        let subgroup_size = device
            .compute_required_subgroup_size()
            .filter(|_| uses_subgroups);
        let max_subgroups =
            subgroup_size.and_then(|_| self.compute_full_subgroups_max_subgroups(device));
        let local_size = self
            .compute_local_sizes
            .get(&key.program_id)
            .copied()
            .flatten();
        let require_full_subgroups =
            compute_require_full_subgroups(subgroup_size, max_subgroups, local_size);
        let perf_on = ryujinx_common::performance_counter::perf_prof::enabled();
        let diag_on = {
            static DIAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *DIAG.get_or_init(|| std::env::var_os("RYUJINX_DIAG_STATS").is_some())
        };
        let t0 = Instant::now();
        let driver_cache = device.driver_cache();
        let created = self.compile_unlocked(device, PsoWork::Compute, || {
            maybe_dump_pre_compile(
                "compute",
                key.program_id,
                vk::PipelineCreateFlags::empty(),
                &[vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(module)
                    .name(c"main")],
                || {
                    format!(
                        "uses_subgroups={uses_subgroups}\nsubgroup_size={subgroup_size:?}\nmax_subgroups={max_subgroups:?}\nlocal_size={local_size:?}\nrequire_full_subgroups={require_full_subgroups}"
                    )
                },
            );
            compile_compute_with_subgroup_fallback(
                key.program_id,
                subgroup_size,
                require_full_subgroups,
                |req_sg, full_sg| {
                    driver_cache.create_pipeline(key.program_id, |cache, flags| {
                        create_compute_pipeline_with_flags(
                            device.device(),
                            cache,
                            module,
                            key.pipeline_layout,
                            req_sg,
                            full_sg,
                            flags,
                        )
                    })
                },
            )
        });
        let elapsed = t0.elapsed();
        let pipeline = created.step_ctx(|| {
            format!(
                "create cached compute pipeline (program_id={})",
                key.program_id
            )
        })?;
        if perf_on {
            ryujinx_common::performance_counter::perf_prof::record_vk_pso_compile(
                u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX),
            );
        }
        if diag_on && elapsed.as_millis() >= 50 {
            eprintln!(
                "[diag-comp-pso] prog_id={} ms={:.1}",
                key.program_id,
                elapsed.as_secs_f64() * 1000.0
            );
        }

        device.record_pipeline_compiled();
        let store = &mut *self.guard;
        Ok(keep_first(
            &mut store.compute,
            key,
            pipeline,
            &mut store.retired_replaced,
        ))
    }

    /// Get or compile a compute `VkPipeline` matching `key`, returning
    /// `Ok(None)` when compilation fails with a non-fatal driver error (such as
    /// `MoltenVK` MSL translation ICEs) and caching `key` in `failed_compute` so
    /// subsequent dispatches skip immediately.
    ///
    /// # Errors
    ///
    /// Propagates [`VulkanError`] if the driver reports `VK_ERROR_DEVICE_LOST`.
    pub fn get_or_create_compute_optional(
        &mut self,
        device: &VulkanDevice,
        key: ComputePipelineKey,
        module: vk::ShaderModule,
        uses_subgroups: bool,
    ) -> Result<Option<vk::Pipeline>, VulkanError> {
        let in_flight = Arc::clone(&self.compute_in_flight);
        self.single_flight(
            &in_flight,
            &key,
            |cache| match cache.compute.get(&key) {
                Some(&pipe) => Some(Some(pipe)),
                None => cache.failed_compute.contains(&key).then_some(None),
            },
            |cache| match cache.compile_compute(device, key, module, uses_subgroups) {
                Ok(pipe) => Ok(Some(pipe)),
                Err(e) if is_device_lost_error(&e) => Err(e),
                Err(e) if is_oom_error(&e) => {
                    tracing::warn!(
                        program_id = key.program_id,
                        "compute pipeline creation hit OOM ({e}); skipping this dispatch without blacklisting key"
                    );
                    Ok(None)
                }
                Err(e) => {
                    cache.failed_compute.insert(key);
                    tracing::error!(
                        program_id = key.program_id,
                        "compute pipeline creation failed ({e}); skipping subsequent dispatches for this pipeline key"
                    );
                    Ok(None)
                }
            },
        )
    }
}

impl PipelineCacheStore {
    /// Returns whether a compute `VkPipeline` for `key` previously failed
    /// compilation on the host driver and was cached as non-compilable.
    #[must_use]
    pub fn contains_failed_compute(&self, key: ComputePipelineKey) -> bool {
        self.failed_compute.contains(&key)
    }

    /// Returns whether a compute `VkPipeline` for `key` is already cached.
    #[must_use]
    pub fn contains_compute(&self, key: ComputePipelineKey) -> bool {
        self.compute.contains_key(&key)
    }

    /// The cached compute `VkPipeline` for `key`.
    #[must_use]
    pub fn get_compute(&self, key: ComputePipelineKey) -> Option<vk::Pipeline> {
        self.compute.get(&key).copied()
    }

    /// Make background library compiles that have not started yet return without doing
    /// anything and join the dedicated hot-LTO thread before handles are destroyed.
    pub(crate) fn cancel_queued_compiles(&self) {
        self.stop_lto_worker();
    }

    /// Inserts a compute `VkPipeline` pre-compiled off-lock during disk shader
    /// cache loading, returning `Some(duplicate)` if another thread already
    /// populated the entry so the caller can destroy the duplicate handle.
    pub fn insert_prewarmed_compute(
        &mut self,
        key: ComputePipelineKey,
        pipeline: vk::Pipeline,
    ) -> Option<vk::Pipeline> {
        match self.compute.entry(key) {
            Entry::Occupied(_) => Some(pipeline),
            Entry::Vacant(e) => {
                e.insert(pipeline);
                None
            }
        }
    }

    /// [`PsoCacheGuard::evict_program`], which makes sure that nothing of `program_id` is
    /// being compiled anymore.
    fn evict_entries(&mut self, program_id: u64) -> Vec<DeferredResource> {
        self.evicted_programs.lock().insert(program_id);
        self.failed_graphics.retain(|k| k.program_id != program_id);
        self.failed_compute.retain(|k| k.program_id != program_id);
        let mut retired = std::mem::take(&mut self.retired_replaced);
        {
            let mut ready = self.ready_lto.lock();
            ready.retain(|(k, pipe)| {
                if k.program_id == program_id {
                    retired.push(DeferredResource::Pipeline(*pipe));
                    false
                } else {
                    true
                }
            });
        }
        {
            let mut ready = self.ready_pre_rast.lock();
            ready.retain(|(k, pipe)| {
                if k.program_id == program_id {
                    retired.push(DeferredResource::Pipeline(*pipe));
                    false
                } else {
                    true
                }
            });
        }
        self.pre_rast_submitted
            .retain(|k| k.program_id != program_id);
        self.failed_pre_rast
            .lock()
            .retain(|k| k.program_id != program_id);
        {
            let mut ready = self.ready_frag_shader.lock();
            ready.retain(|(k, pipe)| {
                if k.program_id == program_id {
                    retired.push(DeferredResource::Pipeline(*pipe));
                    false
                } else {
                    true
                }
            });
        }
        self.frag_shader_submitted
            .retain(|k| k.program_id != program_id);
        self.failed_frag_shader
            .lock()
            .retain(|k| k.program_id != program_id);
        self.lto_submitted.retain(|k| k.program_id != program_id);
        self.graphics_gpl_fast
            .retain(|k| k.program_id != program_id);
        self.graphics_hit_counts
            .retain(|k, _| k.program_id != program_id);
        self.compute_local_sizes.remove(&program_id);
        self.graphics.retain(|k, &mut pipe| {
            if k.program_id == program_id {
                self.graphics_gpl_fast_handles.remove(&pipe);
                retired.push(DeferredResource::Pipeline(pipe));
                false
            } else {
                true
            }
        });
        self.gpl_pre_rast.retain(|k, &mut pipe| {
            if k.program_id == program_id {
                retired.push(DeferredResource::Pipeline(pipe));
                false
            } else {
                true
            }
        });
        self.gpl_frag_shader.retain(|k, &mut pipe| {
            if k.program_id == program_id {
                retired.push(DeferredResource::Pipeline(pipe));
                false
            } else {
                true
            }
        });
        self.compute.retain(|k, &mut pipe| {
            if k.program_id == program_id {
                retired.push(DeferredResource::Pipeline(pipe));
                false
            } else {
                true
            }
        });
        retired
    }

    /// Number of cached graphics pipelines (diagnostics/tests).
    #[must_use]
    pub fn graphics_count(&self) -> usize {
        self.graphics.len()
    }

    /// Number of cached compute pipelines (diagnostics/tests).
    #[must_use]
    pub fn compute_count(&self) -> usize {
        self.compute.len()
    }

    /// [`PsoCacheGuard::destroy`], which makes sure that nothing is being compiled anymore.
    fn destroy_entries(&mut self, device: &VulkanDevice) {
        self.graphics_gpl_fast.clear();
        self.graphics_gpl_fast_handles.clear();
        self.graphics_hit_counts.clear();
        self.failed_graphics.clear();
        self.failed_compute.clear();
        self.compute_local_sizes.clear();
        self.failed_pre_rast.lock().clear();
        self.failed_frag_shader.lock().clear();
        let driver_cache = device.driver_cache();
        let queue = |pipe| driver_cache.queue_pipeline_destroy([pipe]);
        for (_, pipe) in self.ready_lto.lock().drain(..) {
            queue(pipe);
        }
        for (_, pipe) in self.ready_pre_rast.lock().drain(..) {
            queue(pipe);
        }
        for (_, pipe) in self.ready_frag_shader.lock().drain(..) {
            queue(pipe);
        }
        for res in self.retired_replaced.drain(..) {
            if let DeferredResource::Pipeline(pipe) = res {
                queue(pipe);
            }
        }
        driver_cache.queue_pipeline_destroy(self.graphics.drain().map(|(_, pipe)| pipe));
        driver_cache.queue_pipeline_destroy(self.compute.drain().map(|(_, pipe)| pipe));
        driver_cache.queue_pipeline_destroy(self.gpl_vertex_input.drain().map(|(_, pipe)| pipe));
        driver_cache.queue_pipeline_destroy(self.gpl_pre_rast.drain().map(|(_, pipe)| pipe));
        driver_cache.queue_pipeline_destroy(self.gpl_frag_shader.drain().map(|(_, pipe)| pipe));
        driver_cache.queue_pipeline_destroy(self.gpl_frag_output.drain().map(|(_, pipe)| pipe));
        // The device is idle, but a prewarmer may be stuck in a compile. The device is leaked
        // then, along with the pipelines.
        driver_cache.drain_pending_pipeline_destroys(false);
    }
}

/// Returns `true` when `err` (or any wrapped `VulkanError::Step` source) is
/// `VK_ERROR_DEVICE_LOST`.
fn is_device_lost_error(err: &VulkanError) -> bool {
    match err {
        VulkanError::Vk(vk::Result::ERROR_DEVICE_LOST) => true,
        VulkanError::Step { source, .. } => is_device_lost_error(source),
        _ => false,
    }
}

/// Returns `true` when `err` (or any wrapped `VulkanError::Step` source) is a
/// transient out-of-memory error (`ERROR_OUT_OF_HOST_MEMORY` /
/// `ERROR_OUT_OF_DEVICE_MEMORY`) that should not permanently blacklist a
/// pipeline key for the remainder of the session.
fn is_oom_error(err: &VulkanError) -> bool {
    match err {
        VulkanError::Vk(
            vk::Result::ERROR_OUT_OF_HOST_MEMORY | vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
        ) => true,
        VulkanError::Step { source, .. } => is_oom_error(source),
        _ => false,
    }
}

/// Build a complete monolithic graphics `VkPipeline` from existing
/// `VkShaderModule`s (shared between foreground fallback compilation and the
/// bounded background hot-pipeline LTO worker). `flags` can restrict that to a lookup in
/// `cache`.
#[allow(clippy::too_many_lines)]
fn build_graphics_monolithic_pipeline(
    dev: &ash::Device,
    cache: vk::PipelineCache,
    key: &GraphicsPipelineKey,
    input_stages: &[(ShaderStage, vk::ShaderModule)],
    render_pass: vk::RenderPass,
    caps: MonolithicPipelineCaps,
    flags: vk::PipelineCreateFlags,
) -> Result<vk::Pipeline, VulkanError> {
    let d = caps.caps;
    let use_dynamic_rendering = caps.dynamic_rendering;
    let use_vids = use_dynamic_rendering && d.vids;
    let topology = vk::PrimitiveTopology::from_raw(key.topology_raw);
    let is_patch_list = topology == vk::PrimitiveTopology::PATCH_LIST;
    let has_fragment = input_stages
        .iter()
        .any(|&(s, _)| s == ShaderStage::Fragment);
    let dynamic_rasterizer_discard = use_dynamic_rendering && d.eds2 && has_fragment;
    let has_tcs = input_stages
        .iter()
        .any(|&(s, _)| s == ShaderStage::TessellationControl);
    let has_eval_stage = input_stages
        .iter()
        .any(|&(s, _)| s == ShaderStage::TessellationEvaluation);
    if (has_tcs || has_eval_stage) && (!is_patch_list || !has_tcs || !has_eval_stage) {
        tracing::warn!(
            "stripping inactive/incomplete tessellation stages in monolithic PSO (program_id={}, topology={topology:?}, has_tcs={has_tcs}, has_tes={has_eval_stage}, pcp={})",
            key.program_id,
            key.patch_control_points,
        );
    }
    let allow_tess = is_patch_list && has_tcs && has_eval_stage;
    let stages: Vec<vk::PipelineShaderStageCreateInfo> = input_stages
        .iter()
        .filter_map(|&(stage, module)| {
            let flag = shader_stage_to_vk(stage);
            if flag == vk::ShaderStageFlags::COMPUTE {
                return None;
            }
            // Vulkan VUID-VkGraphicsPipelineCreateInfo-pStages-06894:
            // when static `rasterizerDiscardEnable == VK_TRUE`, fragment shader
            // state is absent so `pStages` must not include FRAGMENT.
            if !dynamic_rasterizer_discard
                && key.rasterizer_discard
                && flag == vk::ShaderStageFlags::FRAGMENT
            {
                return None;
            }
            // NVIDIA Maxwell/Ampere bypasses tessellation stages on non-patch
            // topologies, and Vulkan requires both TCS+TES with PATCH_LIST.
            if !allow_tess
                && matches!(
                    flag,
                    vk::ShaderStageFlags::TESSELLATION_CONTROL
                        | vk::ShaderStageFlags::TESSELLATION_EVALUATION
                )
            {
                return None;
            }
            Some(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(flag)
                    .module(module)
                    .name(c"main"),
            )
        })
        .collect();

    let bindings: Vec<vk::VertexInputBindingDescription> = if use_vids {
        Vec::new()
    } else {
        key.vertex_bindings
            .iter()
            .map(|b| {
                vk::VertexInputBindingDescription::default()
                    .binding(b.binding)
                    .stride(b.stride)
                    .input_rate(vk::VertexInputRate::from_raw(b.input_rate_raw))
            })
            .collect()
    };
    let attribs: Vec<vk::VertexInputAttributeDescription> = if use_vids {
        Vec::new()
    } else {
        key.vertex_attribs
            .iter()
            .map(|a| {
                vk::VertexInputAttributeDescription::default()
                    .location(a.location)
                    .binding(a.binding)
                    .format(vk::Format::from_raw(a.format_raw))
                    .offset(a.offset)
            })
            .collect()
    };
    let divisors: Vec<vk::VertexInputBindingDivisorDescriptionEXT> =
        if !use_vids && caps.vertex_attribute_divisor {
            key.vertex_bindings
                .iter()
                .filter(|b| {
                    b.input_rate_raw == vk::VertexInputRate::INSTANCE.as_raw()
                        && b.divisor != 1
                        && (b.divisor != 0 || caps.vertex_attribute_zero_divisor)
                })
                .map(|b| {
                    vk::VertexInputBindingDivisorDescriptionEXT::default()
                        .binding(b.binding)
                        .divisor(b.divisor.min(caps.max_vertex_attrib_divisor))
                })
                .collect()
        } else {
            Vec::new()
        };
    let mut divisor_state = vk::PipelineVertexInputDivisorStateCreateInfoEXT::default()
        .vertex_binding_divisors(&divisors);
    let mut vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&bindings)
        .vertex_attribute_descriptions(&attribs);
    if !divisors.is_empty() {
        vertex_input = vertex_input.push_next(&mut divisor_state);
    }

    let topology_supports_restart = if caps.list_restart {
        caps.patch_list_restart || topology != vk::PrimitiveTopology::PATCH_LIST
    } else {
        matches!(
            topology,
            vk::PrimitiveTopology::LINE_STRIP
                | vk::PrimitiveTopology::TRIANGLE_STRIP
                | vk::PrimitiveTopology::TRIANGLE_FAN
                | vk::PrimitiveTopology::LINE_STRIP_WITH_ADJACENCY
                | vk::PrimitiveTopology::TRIANGLE_STRIP_WITH_ADJACENCY
        )
    };
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(topology)
        .primitive_restart_enable(key.primitive_restart && topology_supports_restart);

    let tess_state = vk::PipelineTessellationStateCreateInfo::default()
        .patch_control_points(key.patch_control_points.max(1));

    let use_vp_with_count = use_dynamic_rendering && d.eds1;
    let vp_count = if use_vp_with_count {
        0
    } else {
        key.viewport_count.max(1)
    };
    let dynamic_depth_clip_neg1 = use_dynamic_rendering
        && d.eds3
            .contains(Eds3Features::DEPTH_CLIP_NEGATIVE_ONE_TO_ONE);
    let mut depth_clip = vk::PipelineViewportDepthClipControlCreateInfoEXT::default()
        .negative_one_to_one(key.negative_one_to_one);
    let mut viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(vp_count)
        .scissor_count(vp_count);
    if d.depth_clip_control && !dynamic_depth_clip_neg1 {
        viewport_state = viewport_state.push_next(&mut depth_clip);
    }

    let line_width = f32::from_bits(key.line_width_bits);
    let polygon_mode = if caps.fill_mode_non_solid {
        vk::PolygonMode::from_raw(key.polygon_mode_raw)
    } else {
        vk::PolygonMode::FILL
    };
    let rasterization = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(polygon_mode)
        .cull_mode(vk::CullModeFlags::from_raw(key.cull_mode_raw))
        .front_face(vk::FrontFace::from_raw(key.front_face_raw))
        .rasterizer_discard_enable(!dynamic_rasterizer_discard && key.rasterizer_discard)
        .depth_clamp_enable(key.depth_clamp && d.depth_clamp)
        .depth_bias_enable(key.depth_bias_enable)
        .line_width(if d.wide_lines || line_width <= 1.0 {
            line_width
        } else {
            1.0
        });

    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(key.render_pass_key.samples)
        .alpha_to_coverage_enable(key.alpha_to_coverage_enable)
        .alpha_to_one_enable(key.alpha_to_one_enable && d.alpha_to_one);

    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(key.depth_test && key.render_pass_key.has_depth_stencil())
        .depth_write_enable(key.depth_write && key.render_pass_key.has_depth_stencil())
        .depth_compare_op(vk::CompareOp::from_raw(key.depth_compare_raw))
        .stencil_test_enable(key.stencil_test && key.render_pass_key.has_depth_stencil())
        .front(key.stencil_front.to_vk())
        .back(key.stencil_back.to_vk());

    let color_count = usize::from(key.render_pass_key.color_count).min(MAX_COLOR_ATTACHMENTS);
    let mut blend_attachments = Vec::with_capacity(color_count);
    for i in 0..color_count {
        let mut att = if !d.independent_blend && i > 0 {
            key.color_blends[0].to_vk()
        } else {
            key.color_blends[i].to_vk()
        };
        // Prevent `VUID-VkPipelineColorBlendStateCreateInfo-pAttachments-00605`:
        // dual-source blend factors (`SRC1_*`) are illegal on attachment indices
        // `>= maxFragmentDualSrcAttachments` (1 on virtually all GPUs) or when
        // `dualSrcBlend` is unavailable.
        if !d.dual_src_blend || i >= 1 {
            sanitize_dual_src_attachment(&mut att);
        }
        blend_attachments.push(att);
    }
    let color_blend = vk::PipelineColorBlendStateCreateInfo::default()
        .logic_op_enable(key.logic_op_enable && d.logic_op)
        .logic_op(vk::LogicOp::from_raw(key.logic_op_raw))
        .attachments(&blend_attachments);

    let has_tess = allow_tess;
    let mut dynamic_states = Vec::with_capacity(32);
    if use_vp_with_count {
        dynamic_states.extend_from_slice(&[
            vk::DynamicState::VIEWPORT_WITH_COUNT,
            vk::DynamicState::SCISSOR_WITH_COUNT,
        ]);
    } else {
        dynamic_states.extend_from_slice(&[vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR]);
    }
    if use_dynamic_rendering {
        dynamic_states.push(vk::DynamicState::LINE_WIDTH);
    }
    dynamic_states.push(vk::DynamicState::DEPTH_BIAS);
    if d.eds1 {
        dynamic_states.extend_from_slice(&[
            vk::DynamicState::CULL_MODE,
            vk::DynamicState::FRONT_FACE,
            vk::DynamicState::PRIMITIVE_TOPOLOGY,
        ]);
    }
    if d.eds2 {
        dynamic_states.extend_from_slice(&[
            vk::DynamicState::DEPTH_BIAS_ENABLE,
            vk::DynamicState::PRIMITIVE_RESTART_ENABLE,
        ]);
        if dynamic_rasterizer_discard {
            dynamic_states.push(vk::DynamicState::RASTERIZER_DISCARD_ENABLE);
        }
        if use_dynamic_rendering && d.eds2_patch_control_points && has_tess {
            dynamic_states.push(vk::DynamicState::PATCH_CONTROL_POINTS_EXT);
        }
    }
    if use_vids {
        dynamic_states.push(vk::DynamicState::VERTEX_INPUT_EXT);
    }
    if use_dynamic_rendering {
        if d.eds3.contains(Eds3Features::POLYGON_MODE) {
            dynamic_states.push(vk::DynamicState::POLYGON_MODE_EXT);
        }
        if d.eds3.contains(Eds3Features::DEPTH_CLAMP_ENABLE) {
            dynamic_states.push(vk::DynamicState::DEPTH_CLAMP_ENABLE_EXT);
        }
        if dynamic_depth_clip_neg1 {
            dynamic_states.push(vk::DynamicState::DEPTH_CLIP_NEGATIVE_ONE_TO_ONE_EXT);
        }
    }
    if dynamic_rasterizer_discard || !key.rasterizer_discard {
        dynamic_states.extend_from_slice(&[
            vk::DynamicState::BLEND_CONSTANTS,
            vk::DynamicState::STENCIL_COMPARE_MASK,
            vk::DynamicState::STENCIL_WRITE_MASK,
            vk::DynamicState::STENCIL_REFERENCE,
        ]);
        if d.eds1 {
            dynamic_states.extend_from_slice(&[
                vk::DynamicState::DEPTH_TEST_ENABLE,
                vk::DynamicState::DEPTH_WRITE_ENABLE,
                vk::DynamicState::DEPTH_COMPARE_OP,
                vk::DynamicState::DEPTH_BOUNDS_TEST_ENABLE,
                vk::DynamicState::STENCIL_TEST_ENABLE,
                vk::DynamicState::STENCIL_OP,
            ]);
        }
        if use_dynamic_rendering {
            if d.eds3.contains(Eds3Features::LOGIC_OP_ENABLE) {
                dynamic_states.push(vk::DynamicState::LOGIC_OP_ENABLE_EXT);
            }
            if d.eds2_logic_op {
                dynamic_states.push(vk::DynamicState::LOGIC_OP_EXT);
            }
            if d.eds3.contains(Eds3Features::ALPHA_TO_COVERAGE_ENABLE) {
                dynamic_states.push(vk::DynamicState::ALPHA_TO_COVERAGE_ENABLE_EXT);
            }
            if d.eds3.contains(Eds3Features::ALPHA_TO_ONE_ENABLE) {
                dynamic_states.push(vk::DynamicState::ALPHA_TO_ONE_ENABLE_EXT);
            }
            if color_count > 0 {
                if d.eds3.contains(Eds3Features::COLOR_BLEND_ENABLE) {
                    dynamic_states.push(vk::DynamicState::COLOR_BLEND_ENABLE_EXT);
                }
                if d.eds3.contains(Eds3Features::COLOR_BLEND_EQUATION) {
                    dynamic_states.push(vk::DynamicState::COLOR_BLEND_EQUATION_EXT);
                }
                if d.eds3.contains(Eds3Features::COLOR_WRITE_MASK) {
                    dynamic_states.push(vk::DynamicState::COLOR_WRITE_MASK_EXT);
                }
            }
        }
    }
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

    let (depth_fmt, stencil_fmt) = key.render_pass_key.depth_stencil_rendering_formats();
    let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
        .view_mask(0)
        .color_attachment_formats(&key.render_pass_key.color_formats[..color_count])
        .depth_attachment_format(depth_fmt)
        .stencil_attachment_format(stencil_fmt);

    let mut gp_info = vk::GraphicsPipelineCreateInfo::default()
        .flags(flags)
        .stages(&stages)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterization)
        .multisample_state(&multisample)
        .depth_stencil_state(&depth_stencil)
        .color_blend_state(&color_blend)
        .dynamic_state(&dynamic_state)
        .layout(key.pipeline_layout)
        .subpass(0);
    if !use_vids {
        gp_info = gp_info.vertex_input_state(&vertex_input);
    }
    if use_dynamic_rendering {
        gp_info = gp_info
            .render_pass(vk::RenderPass::null())
            .push_next(&mut rendering_info);
    } else {
        gp_info = gp_info.render_pass(render_pass);
    }
    if has_tess {
        gp_info = gp_info.tessellation_state(&tess_state);
    }

    let infos = [gp_info];
    maybe_dump_pre_compile("monolithic", key.program_id, flags, &stages, || {
        format!(
            "topology={topology:?} color_count={} has_ds={} vbindings={} vattribs={} \
             dyn_rendering={use_dynamic_rendering} use_vids={use_vids} pcp={}",
            key.render_pass_key.color_count,
            key.render_pass_key.has_depth_stencil(),
            key.vertex_bindings.len(),
            key.vertex_attribs.len(),
            key.patch_control_points,
        )
    });
    // SAFETY: all referenced handles (`stages`, `layout`, `render_pass`) are live.
    let pipeline = unsafe { dev.create_graphics_pipelines(cache, &infos, None) }
        .map_err(|(_, e)| VulkanError::Vk(e))
        .step_ctx(|| {
            format!(
                "create cached graphics pipeline (program_id={}, stages={}, topology={topology:?}, \
                 color_count={}, has_ds={}, vbindings={}, vattribs={}, dyn_rendering={use_dynamic_rendering})",
                key.program_id,
                stages.len(),
                key.render_pass_key.color_count,
                key.render_pass_key.has_depth_stencil(),
                key.vertex_bindings.len(),
                key.vertex_attribs.len(),
            )
        })?[0];
    if pipeline == vk::Pipeline::null() {
        return Err(VulkanError::Vk(vk::Result::ERROR_UNKNOWN));
    }
    Ok(pipeline)
}

/// Extract static compute workgroup `OpExecutionMode LocalSize (x, y, z)` from
/// SPIR-V words, returning `None` if absent, malformed, or overridden by
/// `LocalSizeId` / a `WorkgroupSize` specialization constant.
#[must_use]
pub(crate) fn parse_spirv_compute_local_size(words: &[u32]) -> Option<(u32, u32, u32)> {
    const SPIRV_MAGIC: u32 = 0x0723_0203;
    const OP_EXECUTION_MODE: u32 = 16;
    const OP_EXECUTION_MODE_ID: u32 = 331;
    const OP_DECORATE: u32 = 71;
    const OP_FUNCTION: u32 = 54;
    const EXEC_MODE_LOCAL_SIZE: u32 = 17;
    const EXEC_MODE_LOCAL_SIZE_ID: u32 = 38;
    const DECORATION_BUILT_IN: u32 = 11;
    const BUILTIN_WORKGROUP_SIZE: u32 = 25;

    if words.len() < 5 || words[0] != SPIRV_MAGIC {
        return None;
    }
    let mut local_size: Option<(u32, u32, u32)> = None;
    let mut workgroup_size_ids: Vec<u32> = Vec::new();
    let mut pos = 5usize;
    while pos < words.len() {
        let header = words[pos];
        let wc = (header >> 16) as usize;
        let op = header & 0xFFFF;
        if wc == 0 || pos + wc > words.len() {
            return None;
        }
        match op {
            OP_FUNCTION => break,
            OP_EXECUTION_MODE if wc >= 6 && words[pos + 2] == EXEC_MODE_LOCAL_SIZE => {
                local_size = Some((words[pos + 3], words[pos + 4], words[pos + 5]));
            }
            OP_EXECUTION_MODE_ID if wc >= 3 && words[pos + 2] == EXEC_MODE_LOCAL_SIZE_ID => {
                return None;
            }
            OP_DECORATE
                if wc >= 4
                    && words[pos + 2] == DECORATION_BUILT_IN
                    && words[pos + 3] == BUILTIN_WORKGROUP_SIZE =>
            {
                workgroup_size_ids.push(words[pos + 1]);
            }
            // OpSpecConstantTrue..=OpSpecConstantOp (48..=52): [hdr, type, result_id, ...]
            48..=52 if wc >= 3 && workgroup_size_ids.contains(&words[pos + 2]) => {
                return None;
            }
            _ => {}
        }
        pos += wc;
    }
    local_size
}

/// Returns `true` when `VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT`
/// is valid for a compute shader with static `local_size`, pinned `subgroup_size`,
/// and device limit `max_compute_workgroup_subgroups`.
///
/// Enforces `VUID-VkPipelineShaderStageCreateInfo-pNext-02757` and `02756`:
/// `local_size.0` must be a non-zero multiple of `subgroup_size` and total
/// invocations `lx * ly * lz <= subgroup_size * max_compute_workgroup_subgroups`.
/// Shared by `PipelineCacheStore::get_or_create_compute` and
/// `VulkanProgram::prewarm_compute_pipeline_impl` so startup lookups,
/// background prewarms, and foreground compiles always match in `VkPipelineCache`.
#[must_use]
pub(crate) fn compute_require_full_subgroups(
    subgroup_size: Option<u32>,
    max_compute_workgroup_subgroups: Option<u32>,
    local_size: Option<(u32, u32, u32)>,
) -> bool {
    match (subgroup_size, max_compute_workgroup_subgroups, local_size) {
        (Some(req), Some(max_subgroups), Some((lx, ly, lz))) => {
            req > 0
                && max_subgroups > 0
                && lx > 0
                && ly > 0
                && lz > 0
                && (lx % req) == 0
                && u64::from(lx)
                    .saturating_mul(u64::from(ly))
                    .saturating_mul(u64::from(lz))
                    <= u64::from(req).saturating_mul(u64::from(max_subgroups))
        }
        _ => false,
    }
}

/// Compile a compute pipeline running the `main` function of `module`.
///
/// `module` and `layout` must belong to `dev`, as must `cache` unless it is null. With
/// `FAIL_ON_PIPELINE_COMPILE_REQUIRED` in `flags`, this returns
/// `Err(PIPELINE_COMPILE_REQUIRED)` right away unless the driver has the pipeline cached.
#[cfg(test)]
pub(crate) fn create_compute_pipeline(
    dev: &ash::Device,
    cache: vk::PipelineCache,
    module: vk::ShaderModule,
    layout: vk::PipelineLayout,
    subgroup_size: Option<u32>,
    flags: vk::PipelineCreateFlags,
) -> Result<vk::Pipeline, vk::Result> {
    create_compute_pipeline_with_flags(dev, cache, module, layout, subgroup_size, false, flags)
}

/// Compile a compute pipeline via `compile(subgroup_size, require_full_subgroups)`,
/// retrying without `REQUIRE_FULL_SUBGROUPS` and then without `required_subgroup_size`
/// on Vulkan errors so heavy compute shaders (e.g. `HMMA`/`LDSM` on Intel `igvk64.dll`)
/// are never silently dropped when strict subgroup flags fail.
fn compile_compute_with_subgroup_fallback<T, E: std::fmt::Debug>(
    program_id: u64,
    subgroup_size: Option<u32>,
    require_full_subgroups: bool,
    mut compile: impl FnMut(Option<u32>, bool) -> Result<T, E>,
) -> Result<T, E> {
    let mut created = compile(subgroup_size, require_full_subgroups);
    if require_full_subgroups {
        created = created.or_else(|err| {
            tracing::warn!(
                program_id,
                ?subgroup_size,
                ?err,
                "compute pipeline compile failed with require_full_subgroups=true; retrying with require_full_subgroups=false"
            );
            compile(subgroup_size, false)
        });
    }
    if subgroup_size.is_some() {
        created = created.or_else(|err| {
            tracing::warn!(
                program_id,
                ?subgroup_size,
                ?err,
                "compute pipeline compile failed with required_subgroup_size; retrying with subgroup_size=None"
            );
            compile(None, false)
        });
    }
    created
}

/// Compile a compute pipeline running `main` of `module`, optionally setting
/// `VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT` when
/// `subgroup_size` is pinned and the caller verified `computeFullSubgroups` +
/// `VUID-VkPipelineShaderStageCreateInfo-pNext-02757`.
pub(crate) fn create_compute_pipeline_with_flags(
    dev: &ash::Device,
    cache: vk::PipelineCache,
    module: vk::ShaderModule,
    layout: vk::PipelineLayout,
    subgroup_size: Option<u32>,
    require_full_subgroups: bool,
    flags: vk::PipelineCreateFlags,
) -> Result<vk::Pipeline, vk::Result> {
    let mut subgroup_info = subgroup_size.map(|size| {
        vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
            .required_subgroup_size(size)
    });
    let mut stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(c"main");
    if require_full_subgroups && subgroup_size.is_some() {
        stage = stage.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
    }
    if let Some(info) = subgroup_info.as_mut() {
        stage = stage.push_next(info);
    }
    let info = vk::ComputePipelineCreateInfo::default()
        .flags(flags)
        .stage(stage)
        .layout(layout);
    // SAFETY: the caller passes live handles; pipeline caches synchronize internally.
    let pipelines =
        unsafe { dev.create_compute_pipelines(cache, &[info], None) }.map_err(|(_, e)| e)?;
    pipelines
        .first()
        .copied()
        .filter(|&pipeline| pipeline != vk::Pipeline::null())
        .ok_or(vk::Result::ERROR_UNKNOWN)
}

/// Replace dual-source blend factors (`SRC1_*`) with single-source equivalents
/// when dual-source blending is unsupported or disallowed for attachment `i >= 1`.
#[inline]
const fn sanitize_dual_src_factor(factor: vk::BlendFactor) -> vk::BlendFactor {
    match factor {
        vk::BlendFactor::SRC1_COLOR => vk::BlendFactor::SRC_COLOR,
        vk::BlendFactor::ONE_MINUS_SRC1_COLOR => vk::BlendFactor::ONE_MINUS_SRC_COLOR,
        vk::BlendFactor::SRC1_ALPHA => vk::BlendFactor::SRC_ALPHA,
        vk::BlendFactor::ONE_MINUS_SRC1_ALPHA => vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        other => other,
    }
}

/// Sanitize a color blend attachment so it never references `SRC1_*` factors
/// when dual-source blending is unavailable or disallowed for that attachment.
#[inline]
const fn sanitize_dual_src_attachment(att: &mut vk::PipelineColorBlendAttachmentState) {
    att.src_color_blend_factor = sanitize_dual_src_factor(att.src_color_blend_factor);
    att.dst_color_blend_factor = sanitize_dual_src_factor(att.dst_color_blend_factor);
    att.src_alpha_blend_factor = sanitize_dual_src_factor(att.src_alpha_blend_factor);
    att.dst_alpha_blend_factor = sanitize_dual_src_factor(att.dst_alpha_blend_factor);
}

/// Convert a GAL [`ShaderStage`] to its Vulkan stage flag.
#[must_use]
pub const fn shader_stage_to_vk(stage: ShaderStage) -> vk::ShaderStageFlags {
    match stage {
        ShaderStage::Compute => vk::ShaderStageFlags::COMPUTE,
        ShaderStage::Vertex => vk::ShaderStageFlags::VERTEX,
        ShaderStage::TessellationControl => vk::ShaderStageFlags::TESSELLATION_CONTROL,
        ShaderStage::TessellationEvaluation => vk::ShaderStageFlags::TESSELLATION_EVALUATION,
        ShaderStage::Geometry => vk::ShaderStageFlags::GEOMETRY,
        ShaderStage::Fragment => vk::ShaderStageFlags::FRAGMENT,
    }
}

/// Convert a GAL [`ResourceType`] to its Vulkan [`vk::DescriptorType`].
#[must_use]
pub const fn resource_type_to_vk(ty: ResourceType) -> vk::DescriptorType {
    match ty {
        ResourceType::UniformBuffer => vk::DescriptorType::UNIFORM_BUFFER,
        ResourceType::StorageBuffer => vk::DescriptorType::STORAGE_BUFFER,
        ResourceType::Texture => vk::DescriptorType::SAMPLED_IMAGE,
        ResourceType::Sampler => vk::DescriptorType::SAMPLER,
        ResourceType::TextureAndSampler => vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
        ResourceType::Image => vk::DescriptorType::STORAGE_IMAGE,
        ResourceType::BufferTexture => vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
        ResourceType::BufferImage => vk::DescriptorType::STORAGE_TEXEL_BUFFER,
    }
}

/// Convert GAL [`ResourceStages`] bitflags to Vulkan [`vk::ShaderStageFlags`].
#[must_use]
pub const fn resource_stages_to_vk(stages: ResourceStages) -> vk::ShaderStageFlags {
    let mut out = 0u32;
    if stages.contains(ResourceStages::COMPUTE) {
        out |= vk::ShaderStageFlags::COMPUTE.as_raw();
    }
    if stages.contains(ResourceStages::VERTEX) {
        out |= vk::ShaderStageFlags::VERTEX.as_raw();
    }
    if stages.contains(ResourceStages::TESSELLATION_CONTROL) {
        out |= vk::ShaderStageFlags::TESSELLATION_CONTROL.as_raw();
    }
    if stages.contains(ResourceStages::TESSELLATION_EVALUATION) {
        out |= vk::ShaderStageFlags::TESSELLATION_EVALUATION.as_raw();
    }
    if stages.contains(ResourceStages::GEOMETRY) {
        out |= vk::ShaderStageFlags::GEOMETRY.as_raw();
    }
    if stages.contains(ResourceStages::FRAGMENT) {
        out |= vk::ShaderStageFlags::FRAGMENT.as_raw();
    }
    if out == 0 {
        out = vk::ShaderStageFlags::ALL.as_raw();
    }
    vk::ShaderStageFlags::from_raw(out)
}

/// Build the rasterizer & depth-stencil portion of a [`GraphicsPipelineKey`].
#[must_use]
#[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
pub(crate) const fn make_graphics_pipeline_key(
    program_id: u64,
    pipeline_layout: vk::PipelineLayout,
    render_pass_key: RenderPassKey,
    topology: vk::PrimitiveTopology,
    primitive_restart: bool,
    patch_control_points: u32,
    vertex_bindings: Vec<VertexBindingKey>,
    vertex_attribs: Vec<VertexAttribKey>,
    rasterizer: &RasterizerState,
    depth_stencil: &DepthStencilState,
    logic_op_enable: bool,
    logic_op: vk::LogicOp,
    alpha_to_coverage_enable: bool,
    alpha_to_one_enable: bool,
    color_blends: [ColorBlendAttachmentKey; MAX_COLOR_ATTACHMENTS],
    viewport_count: u32,
) -> GraphicsPipelineKey {
    GraphicsPipelineKey {
        program_id,
        pipeline_layout,
        render_pass_key: render_pass_key.compatible_key(),
        topology_raw: topology.as_raw(),
        primitive_restart,
        patch_control_points,
        vertex_bindings,
        vertex_attribs,
        polygon_mode_raw: rasterizer.polygon_mode.as_raw(),
        cull_mode_raw: rasterizer.cull_mode.as_raw(),
        front_face_raw: rasterizer.front_face.as_raw(),
        rasterizer_discard: rasterizer.discard,
        depth_clamp: rasterizer.depth_clamp,
        depth_bias_enable: rasterizer.depth_bias.is_some(),
        line_width_bits: rasterizer.line_width.to_bits(),
        negative_one_to_one: rasterizer.negative_one_to_one,
        depth_test: depth_stencil.depth_test,
        depth_write: depth_stencil.depth_write,
        depth_compare_raw: depth_stencil.depth_compare.as_raw(),
        stencil_test: depth_stencil.stencil_test,
        stencil_front: StencilOpKey::from_vk(depth_stencil.stencil_front),
        stencil_back: StencilOpKey::from_vk(depth_stencil.stencil_back),
        logic_op_enable,
        logic_op_raw: logic_op.as_raw(),
        alpha_to_coverage_enable,
        alpha_to_one_enable,
        color_blends,
        viewport_count,
        dynamic_rendering: false,
    }
}

/// Builds a formatless `PRE_RASTERIZATION_SHADERS` GPL library under Vulkan 1.3
/// / `VK_KHR_dynamic_rendering` (shared between `PipelineCacheStore` and
/// `GraphicsGplPrewarmer`).
///
/// Chains an empty `VkPipelineRenderingCreateInfo { viewMask: 0 }` and passes
/// `render_pass = VK_NULL_HANDLE` so each vertex/tess/geometry shader compiles
/// exactly once across all render target formats.
///
/// `lib_flags` has to contain `LIBRARY_KHR`.
pub(crate) fn build_gpl_pre_rast_library_formatless(
    dev: &ash::Device,
    cache: vk::PipelineCache,
    lib_flags: vk::PipelineCreateFlags,
    pre_key: &GplPreRastKey,
    pre_stages: &[(vk::ShaderStageFlags, vk::ShaderModule)],
    caps: DynamicStateCaps,
    fill_non_solid: bool,
) -> Result<vk::Pipeline, VulkanError> {
    let stages: Vec<vk::PipelineShaderStageCreateInfo> = pre_stages
        .iter()
        .map(|&(flag, module)| {
            vk::PipelineShaderStageCreateInfo::default()
                .stage(flag)
                .module(module)
                .name(c"main")
        })
        .collect();
    let has_tess = pre_stages
        .iter()
        .any(|&(f, _)| f == vk::ShaderStageFlags::TESSELLATION_CONTROL)
        && pre_stages
            .iter()
            .any(|&(f, _)| f == vk::ShaderStageFlags::TESSELLATION_EVALUATION);
    let tess_state = vk::PipelineTessellationStateCreateInfo::default()
        .patch_control_points(pre_key.patch_control_points.max(1));
    let vp_count = if caps.eds1 {
        0
    } else {
        pre_key.viewport_count.max(1)
    };
    let dynamic_depth_clip_neg1 = caps
        .eds3
        .contains(Eds3Features::DEPTH_CLIP_NEGATIVE_ONE_TO_ONE);
    let mut depth_clip = vk::PipelineViewportDepthClipControlCreateInfoEXT::default()
        .negative_one_to_one(pre_key.negative_one_to_one);
    let mut viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(vp_count)
        .scissor_count(vp_count);
    if caps.depth_clip_control && !dynamic_depth_clip_neg1 {
        viewport_state = viewport_state.push_next(&mut depth_clip);
    }
    let line_width = f32::from_bits(pre_key.line_width_bits);
    let polygon_mode = if fill_non_solid {
        vk::PolygonMode::from_raw(pre_key.polygon_mode_raw)
    } else {
        vk::PolygonMode::FILL
    };
    let rasterization = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(polygon_mode)
        .cull_mode(vk::CullModeFlags::from_raw(pre_key.cull_mode_raw))
        .front_face(vk::FrontFace::from_raw(pre_key.front_face_raw))
        .rasterizer_discard_enable(false)
        .depth_clamp_enable(pre_key.depth_clamp && caps.depth_clamp)
        .depth_bias_enable(pre_key.depth_bias_enable)
        .line_width(if caps.wide_lines || line_width <= 1.0 {
            line_width
        } else {
            1.0
        });
    let mut pre_dyn = Vec::with_capacity(12);
    if caps.eds1 {
        pre_dyn.extend_from_slice(&[
            vk::DynamicState::VIEWPORT_WITH_COUNT,
            vk::DynamicState::SCISSOR_WITH_COUNT,
        ]);
    } else {
        pre_dyn.extend_from_slice(&[vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR]);
    }
    pre_dyn.extend_from_slice(&[vk::DynamicState::LINE_WIDTH, vk::DynamicState::DEPTH_BIAS]);
    if caps.eds1 {
        pre_dyn.extend_from_slice(&[vk::DynamicState::CULL_MODE, vk::DynamicState::FRONT_FACE]);
    }
    if caps.eds2 {
        pre_dyn.push(vk::DynamicState::DEPTH_BIAS_ENABLE);
        if pre_key.dynamic_rasterizer_discard {
            pre_dyn.push(vk::DynamicState::RASTERIZER_DISCARD_ENABLE);
        }
        if caps.eds2_patch_control_points && has_tess {
            pre_dyn.push(vk::DynamicState::PATCH_CONTROL_POINTS_EXT);
        }
    }
    if caps.eds3.contains(Eds3Features::POLYGON_MODE) {
        pre_dyn.push(vk::DynamicState::POLYGON_MODE_EXT);
    }
    if caps.eds3.contains(Eds3Features::DEPTH_CLAMP_ENABLE) {
        pre_dyn.push(vk::DynamicState::DEPTH_CLAMP_ENABLE_EXT);
    }
    if dynamic_depth_clip_neg1 {
        pre_dyn.push(vk::DynamicState::DEPTH_CLIP_NEGATIVE_ONE_TO_ONE_EXT);
    }
    let dynamic_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&pre_dyn);
    let mut gpl_info = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
        .flags(vk::GraphicsPipelineLibraryFlagsEXT::PRE_RASTERIZATION_SHADERS);
    let mut rendering_info = vk::PipelineRenderingCreateInfo::default().view_mask(0);
    let mut pipe_info = vk::GraphicsPipelineCreateInfo::default()
        .flags(lib_flags)
        .stages(&stages)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterization)
        .dynamic_state(&dynamic_state)
        .layout(pre_key.pipeline_layout)
        .render_pass(vk::RenderPass::null())
        .subpass(0)
        .push_next(&mut gpl_info)
        .push_next(&mut rendering_info);
    if has_tess {
        pipe_info = pipe_info.tessellation_state(&tess_state);
    }
    maybe_dump_pre_compile(
        "gpl_pre_rast",
        pre_key.program_id,
        lib_flags,
        &stages,
        || {
            format!(
                "formatless=true patch_list={} pcp={} neg1={} dyn_discard={} vp_count={vp_count}",
                pre_key.is_patch_list,
                pre_key.patch_control_points,
                pre_key.negative_one_to_one,
                pre_key.dynamic_rasterizer_discard,
            )
        },
    );
    // SAFETY: valid formatless GPL pre-rasterization library create info.
    let lib = unsafe { dev.create_graphics_pipelines(cache, &[pipe_info], None) }
        .map_err(|(_, e)| VulkanError::Vk(e))?[0];
    if lib == vk::Pipeline::null() {
        tracing::warn!(
            "formatless GPL pre-rast library returned VK_NULL_HANDLE (program_id={}, stages={:?}, patch_list={}, pcp={}); falling back to monolithic",
            pre_key.program_id,
            pre_stages.iter().map(|(f, _)| *f).collect::<Vec<_>>(),
            pre_key.is_patch_list,
            pre_key.patch_control_points,
        );
        return Err(VulkanError::Vk(vk::Result::ERROR_UNKNOWN));
    }
    Ok(lib)
}

/// Builds a formatless `FRAGMENT_SHADER` GPL library under Vulkan 1.3 /
/// `VK_KHR_dynamic_rendering` (shared between `PipelineCacheStore` and
/// `GraphicsGplPrewarmer`).
///
/// Chains an empty `VkPipelineRenderingCreateInfo { viewMask: 0 }` and passes
/// `render_pass = VK_NULL_HANDLE` so each fragment shader compiles once per
/// sample count across all attachment formats.
///
/// `lib_flags` has to contain `LIBRARY_KHR`.
pub(crate) fn build_gpl_frag_shader_library_formatless(
    dev: &ash::Device,
    cache: vk::PipelineCache,
    lib_flags: vk::PipelineCreateFlags,
    fs_key: &GplFragShaderKey,
    fs_modules: &[vk::ShaderModule],
    caps: DynamicStateCaps,
) -> Result<vk::Pipeline, VulkanError> {
    let stages: Vec<vk::PipelineShaderStageCreateInfo> = fs_modules
        .iter()
        .map(|&module| {
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(module)
                .name(c"main")
        })
        .collect();
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(fs_key.samples)
        .alpha_to_coverage_enable(fs_key.alpha_to_coverage_enable)
        .alpha_to_one_enable(fs_key.alpha_to_one_enable && caps.alpha_to_one);
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(fs_key.depth_test)
        .depth_write_enable(fs_key.depth_write)
        .depth_compare_op(vk::CompareOp::from_raw(fs_key.depth_compare_raw))
        .stencil_test_enable(fs_key.stencil_test)
        .front(fs_key.stencil_front.to_vk())
        .back(fs_key.stencil_back.to_vk());
    let mut fs_dyn = Vec::with_capacity(11);
    fs_dyn.extend_from_slice(&[
        vk::DynamicState::STENCIL_COMPARE_MASK,
        vk::DynamicState::STENCIL_WRITE_MASK,
        vk::DynamicState::STENCIL_REFERENCE,
    ]);
    if caps.eds1 {
        fs_dyn.extend_from_slice(&[
            vk::DynamicState::DEPTH_TEST_ENABLE,
            vk::DynamicState::DEPTH_WRITE_ENABLE,
            vk::DynamicState::DEPTH_COMPARE_OP,
            vk::DynamicState::DEPTH_BOUNDS_TEST_ENABLE,
            vk::DynamicState::STENCIL_TEST_ENABLE,
            vk::DynamicState::STENCIL_OP,
        ]);
    }
    if caps.eds3.contains(Eds3Features::ALPHA_TO_COVERAGE_ENABLE) {
        fs_dyn.push(vk::DynamicState::ALPHA_TO_COVERAGE_ENABLE_EXT);
    }
    if caps.eds3.contains(Eds3Features::ALPHA_TO_ONE_ENABLE) {
        fs_dyn.push(vk::DynamicState::ALPHA_TO_ONE_ENABLE_EXT);
    }
    let dynamic_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&fs_dyn);
    let mut gpl_info = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
        .flags(vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_SHADER);
    let mut rendering_info = vk::PipelineRenderingCreateInfo::default().view_mask(0);
    let pipe_info = vk::GraphicsPipelineCreateInfo::default()
        .flags(lib_flags)
        .stages(&stages)
        .multisample_state(&multisample)
        .depth_stencil_state(&depth_stencil)
        .dynamic_state(&dynamic_state)
        .layout(fs_key.pipeline_layout)
        .render_pass(vk::RenderPass::null())
        .subpass(0)
        .push_next(&mut gpl_info)
        .push_next(&mut rendering_info);
    maybe_dump_pre_compile("gpl_frag", fs_key.program_id, lib_flags, &stages, || {
        format!(
            "formatless=true samples={:?} depth_test={} depth_write={} stencil_test={}",
            fs_key.samples, fs_key.depth_test, fs_key.depth_write, fs_key.stencil_test,
        )
    });
    // SAFETY: valid formatless GPL fragment-shader library create info.
    let lib = unsafe { dev.create_graphics_pipelines(cache, &[pipe_info], None) }
        .map_err(|(_, e)| VulkanError::Vk(e))?[0];
    if lib == vk::Pipeline::null() {
        tracing::warn!(
            "formatless GPL fragment-shader library returned VK_NULL_HANDLE (program_id={}); falling back to monolithic",
            fs_key.program_id,
        );
        return Err(VulkanError::Vk(vk::Result::ERROR_UNKNOWN));
    }
    Ok(lib)
}

/// Builds a legacy `VkRenderPass`-bound `PRE_RASTERIZATION_SHADERS` GPL library.
#[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
fn build_gpl_pre_rast_library_legacy(
    dev: &ash::Device,
    cache: vk::PipelineCache,
    lib_flags: vk::PipelineCreateFlags,
    pre_key: &GplPreRastKey,
    pre_stages: &[(vk::ShaderStageFlags, vk::ShaderModule)],
    render_pass: vk::RenderPass,
    depth_clip_ctrl: bool,
    fill_non_solid: bool,
    depth_clamp_sup: bool,
    wide_lines_sup: bool,
    eds1: bool,
    eds2: bool,
) -> Result<vk::Pipeline, VulkanError> {
    let stages: Vec<vk::PipelineShaderStageCreateInfo> = pre_stages
        .iter()
        .map(|&(flag, module)| {
            vk::PipelineShaderStageCreateInfo::default()
                .stage(flag)
                .module(module)
                .name(c"main")
        })
        .collect();
    let tess_state = vk::PipelineTessellationStateCreateInfo::default()
        .patch_control_points(pre_key.patch_control_points.max(1));
    let vp_count = pre_key.viewport_count.max(1);
    let mut depth_clip = vk::PipelineViewportDepthClipControlCreateInfoEXT::default()
        .negative_one_to_one(pre_key.negative_one_to_one);
    let mut viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(vp_count)
        .scissor_count(vp_count);
    if depth_clip_ctrl {
        viewport_state = viewport_state.push_next(&mut depth_clip);
    }
    let line_width = f32::from_bits(pre_key.line_width_bits);
    let polygon_mode = if fill_non_solid {
        vk::PolygonMode::from_raw(pre_key.polygon_mode_raw)
    } else {
        vk::PolygonMode::FILL
    };
    let rasterization = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(polygon_mode)
        .cull_mode(vk::CullModeFlags::from_raw(pre_key.cull_mode_raw))
        .front_face(vk::FrontFace::from_raw(pre_key.front_face_raw))
        .rasterizer_discard_enable(false)
        .depth_clamp_enable(pre_key.depth_clamp && depth_clamp_sup)
        .depth_bias_enable(pre_key.depth_bias_enable)
        .line_width(if wide_lines_sup || line_width <= 1.0 {
            line_width
        } else {
            1.0
        });
    let mut pre_dyn = Vec::with_capacity(6);
    pre_dyn.extend_from_slice(&[
        vk::DynamicState::VIEWPORT,
        vk::DynamicState::SCISSOR,
        vk::DynamicState::DEPTH_BIAS,
    ]);
    if eds1 {
        pre_dyn.extend_from_slice(&[vk::DynamicState::CULL_MODE, vk::DynamicState::FRONT_FACE]);
    }
    if eds2 {
        pre_dyn.push(vk::DynamicState::DEPTH_BIAS_ENABLE);
    }
    let dynamic_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&pre_dyn);
    let mut gpl_info = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
        .flags(vk::GraphicsPipelineLibraryFlagsEXT::PRE_RASTERIZATION_SHADERS);
    let mut pipe_info = vk::GraphicsPipelineCreateInfo::default()
        .flags(lib_flags)
        .stages(&stages)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterization)
        .dynamic_state(&dynamic_state)
        .layout(pre_key.pipeline_layout)
        .render_pass(render_pass)
        .subpass(0)
        .push_next(&mut gpl_info);
    let has_tess = pre_stages
        .iter()
        .any(|&(f, _)| f == vk::ShaderStageFlags::TESSELLATION_CONTROL)
        && pre_stages
            .iter()
            .any(|&(f, _)| f == vk::ShaderStageFlags::TESSELLATION_EVALUATION);
    if has_tess {
        pipe_info = pipe_info.tessellation_state(&tess_state);
    }
    maybe_dump_pre_compile(
        "gpl_pre_rast_legacy",
        pre_key.program_id,
        lib_flags,
        &stages,
        || {
            format!(
                "formatless=false patch_list={} pcp={} neg1={} vp_count={vp_count}",
                pre_key.is_patch_list, pre_key.patch_control_points, pre_key.negative_one_to_one,
            )
        },
    );
    // SAFETY: valid GPL pre-rasterization library create info referencing live handles.
    let lib = unsafe { dev.create_graphics_pipelines(cache, &[pipe_info], None) }
        .map_err(|(_, e)| VulkanError::Vk(e))?[0];
    if lib == vk::Pipeline::null() {
        tracing::warn!(
            "GPL pre-rast library returned VK_NULL_HANDLE (program_id={}, stages={:?}, patch_list={}, pcp={}); falling back to monolithic",
            pre_key.program_id,
            pre_stages.iter().map(|(f, _)| *f).collect::<Vec<_>>(),
            pre_key.is_patch_list,
            pre_key.patch_control_points,
        );
        return Err(VulkanError::Vk(vk::Result::ERROR_UNKNOWN));
    }
    Ok(lib)
}

/// Builds a legacy `VkRenderPass`-bound `FRAGMENT_SHADER` GPL library.
#[allow(clippy::too_many_arguments)]
fn build_gpl_frag_shader_library_legacy(
    dev: &ash::Device,
    cache: vk::PipelineCache,
    lib_flags: vk::PipelineCreateFlags,
    fs_key: &GplFragShaderKey,
    fs_modules: &[vk::ShaderModule],
    render_pass: vk::RenderPass,
    alpha_to_one_sup: bool,
    eds1: bool,
) -> Result<vk::Pipeline, VulkanError> {
    let stages: Vec<vk::PipelineShaderStageCreateInfo> = fs_modules
        .iter()
        .map(|&module| {
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(module)
                .name(c"main")
        })
        .collect();
    let has_ds = fs_key
        .legacy_render_pass_key
        .is_some_and(|rp| rp.has_depth_stencil());
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(fs_key.samples)
        .alpha_to_coverage_enable(fs_key.alpha_to_coverage_enable)
        .alpha_to_one_enable(fs_key.alpha_to_one_enable && alpha_to_one_sup);
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(fs_key.depth_test && has_ds)
        .depth_write_enable(fs_key.depth_write && has_ds)
        .depth_compare_op(vk::CompareOp::from_raw(fs_key.depth_compare_raw))
        .stencil_test_enable(fs_key.stencil_test && has_ds)
        .front(fs_key.stencil_front.to_vk())
        .back(fs_key.stencil_back.to_vk());
    let mut fs_dyn = Vec::with_capacity(9);
    fs_dyn.extend_from_slice(&[
        vk::DynamicState::STENCIL_COMPARE_MASK,
        vk::DynamicState::STENCIL_WRITE_MASK,
        vk::DynamicState::STENCIL_REFERENCE,
    ]);
    if eds1 {
        fs_dyn.extend_from_slice(&[
            vk::DynamicState::DEPTH_TEST_ENABLE,
            vk::DynamicState::DEPTH_WRITE_ENABLE,
            vk::DynamicState::DEPTH_COMPARE_OP,
            vk::DynamicState::DEPTH_BOUNDS_TEST_ENABLE,
            vk::DynamicState::STENCIL_TEST_ENABLE,
            vk::DynamicState::STENCIL_OP,
        ]);
    }
    let dynamic_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&fs_dyn);
    let mut gpl_info = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
        .flags(vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_SHADER);
    let pipe_info = vk::GraphicsPipelineCreateInfo::default()
        .flags(lib_flags)
        .stages(&stages)
        .multisample_state(&multisample)
        .depth_stencil_state(&depth_stencil)
        .dynamic_state(&dynamic_state)
        .layout(fs_key.pipeline_layout)
        .render_pass(render_pass)
        .subpass(0)
        .push_next(&mut gpl_info);
    maybe_dump_pre_compile(
        "gpl_frag_legacy",
        fs_key.program_id,
        lib_flags,
        &stages,
        || {
            format!(
                "formatless=false samples={:?} has_ds={has_ds} depth_test={} depth_write={} stencil_test={}",
                fs_key.samples, fs_key.depth_test, fs_key.depth_write, fs_key.stencil_test,
            )
        },
    );
    // SAFETY: valid GPL fragment-shader library create info referencing live handles.
    let lib = unsafe { dev.create_graphics_pipelines(cache, &[pipe_info], None) }
        .map_err(|(_, e)| VulkanError::Vk(e))?[0];
    if lib == vk::Pipeline::null() {
        tracing::warn!(
            "GPL fragment-shader library returned VK_NULL_HANDLE (program_id={}); falling back to monolithic",
            fs_key.program_id,
        );
        return Err(VulkanError::Vk(vk::Result::ERROR_UNKNOWN));
    }
    Ok(lib)
}

#[cfg(test)]
mod tests {
    use std::cell::{Cell, RefCell};
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, mpsc};
    use std::time::{Duration, Instant};

    use ash::vk;
    use parking_lot::{Mutex, RwLock};
    use ryujinx_graphics_gal::ShaderStage;

    use super::{
        BindingSpec, ColorBlendAttachmentKey, CompilingDecGuard, ComputePipelineKey,
        FgCompileTracker, GplPreRastKey, GraphicsPipelineCreateInputs, LTO_PREWARM_PATIENCE,
        LayoutUsage, PipelineCacheStore, PipelineLayoutKey, PsoCacheGuard, background_library_turn,
        keep_first, make_graphics_pipeline_key, next_lto_job, wait_for_turn, yield_to_prewarm,
    };
    use crate::VulkanError;
    use crate::compile_gate::CompileGate;
    use crate::device::{
        BlendState, DepthStencilState, DynamicStateCaps, Eds3Features, ForegroundCompiles,
        RasterizerState, VulkanDevice,
    };
    use crate::driver_cache::VramPressure;
    use crate::graphics_prewarm::GraphicsGplJob;
    use crate::render_pass::{MAX_COLOR_ATTACHMENTS, RenderPassKey};
    use crate::shaders::{FXAA_VERT_SPV, PRESENT_BLIT_FRAG_SPV};

    #[test]
    fn draws_need_the_pre_rasterization_library_that_was_prewarmed() {
        use ash::vk::Handle as _;

        const CLIP_RANGE: Eds3Features = Eds3Features::DEPTH_CLIP_NEGATIVE_ONE_TO_ONE;
        let pipeline_layout = vk::PipelineLayout::from_raw(7);
        let color = RenderPassKey::single(
            vk::Format::R8G8B8A8_UNORM,
            vk::Format::D32_SFLOAT,
            vk::SampleCountFlags::TYPE_1,
        );
        let depth_only = RenderPassKey {
            color_formats: [vk::Format::UNDEFINED; MAX_COLOR_ATTACHMENTS],
            color_count: 0,
            ..color
        };
        let blends =
            [ColorBlendAttachmentKey::from_blend(&BlendState::default()); MAX_COLOR_ATTACHMENTS];
        for combination in 0..8u32 {
            let has_fragment = combination & 1 != 0;
            let dynamic_clip_range = combination & 2 != 0;
            let negative_one_to_one = combination & 4 != 0;
            for eds in 0..4u32 {
                let caps = DynamicStateCaps {
                    eds1: eds & 1 != 0,
                    eds2: eds & 2 != 0,
                    eds3: if dynamic_clip_range {
                        CLIP_RANGE
                    } else {
                        Eds3Features::empty()
                    },
                    ..DynamicStateCaps::default()
                };
                let mut key = make_graphics_pipeline_key(
                    1,
                    pipeline_layout,
                    if has_fragment { color } else { depth_only },
                    vk::PrimitiveTopology::TRIANGLE_LIST,
                    false,
                    1,
                    Vec::new(),
                    Vec::new(),
                    &RasterizerState {
                        negative_one_to_one,
                        ..RasterizerState::default()
                    },
                    &DepthStencilState::default(),
                    false,
                    vk::LogicOp::COPY,
                    false,
                    false,
                    blends,
                    1,
                );
                key.canonicalize_inert_state_for_caps(&[], caps.independent_blend, caps);
                key.canonicalize_for_dynamic_caps(caps, has_fragment, false);
                let drawn = GplPreRastKey::for_draw(&key, true, caps, has_fragment);

                let job = GraphicsGplJob {
                    program_id: 1,
                    pipeline_layout,
                    spirv: crate::program::CompressedSpirv::empty(),
                    samples: vk::SampleCountFlags::TYPE_1,
                    has_tcs_tes: false,
                    has_fragment,
                    negative_one_to_one,
                };
                let context = format!(
                    "fragment {has_fragment}, dynamic range {dynamic_clip_range}, \
                     -1 to 1 {negative_one_to_one}, eds {eds}"
                );
                assert_eq!(job.pre_rast_key(caps), drawn, "{context}");
                assert_eq!(
                    drawn.negative_one_to_one,
                    negative_one_to_one && !dynamic_clip_range,
                    "{context}"
                );
                assert_eq!(
                    drawn.dynamic_rasterizer_discard,
                    caps.eds2 && has_fragment,
                    "{context}"
                );
            }
        }
    }

    #[test]
    fn gpl_fast_link_reuses_shader_libraries_and_swaps_async_lto() {
        let Ok(device) = VulkanDevice::new() else {
            return;
        };
        let vert = device.create_shader_module(FXAA_VERT_SPV).unwrap();
        let frag = device.create_shader_module(PRESENT_BLIT_FRAG_SPV).unwrap();
        let layout_entry = device
            .layout_cache()
            .get_or_create(
                device.device(),
                PipelineLayoutKey { sets: vec![vec![]] },
                false,
                false,
                false,
                0,
                crate::pipeline_cache::NonUabDescriptorLimits::CONSERVATIVE,
            )
            .unwrap();
        let mut color_formats = [vk::Format::UNDEFINED; MAX_COLOR_ATTACHMENTS];
        color_formats[0] = vk::Format::R8G8B8A8_UNORM;
        let rp_key = RenderPassKey {
            color_formats,
            color_count: 1,
            depth_stencil_format: vk::Format::UNDEFINED,
            samples: vk::SampleCountFlags::TYPE_1,
            clear_mask: 0,
            general_subpass_mask: 0,
        };
        let rp = device
            .rp_cache()
            .get_or_create_render_pass(device.device(), rp_key)
            .unwrap();

        let blend_off =
            [ColorBlendAttachmentKey::from_blend(&BlendState::default()); MAX_COLOR_ATTACHMENTS];
        let mut blend_on = blend_off;
        blend_on[0].enable = true;
        let stages = [(ShaderStage::Vertex, vert), (ShaderStage::Fragment, frag)];
        let inputs = GraphicsPipelineCreateInputs {
            stages: &stages,
            render_pass: rp,
        };

        let key1 = make_graphics_pipeline_key(
            42,
            layout_entry.pipeline_layout,
            rp_key,
            vk::PrimitiveTopology::TRIANGLE_LIST,
            false,
            1,
            Vec::new(),
            Vec::new(),
            &RasterizerState::default(),
            &DepthStencilState::default(),
            false,
            vk::LogicOp::COPY,
            false,
            false,
            blend_off,
            1,
        );
        let key2 = make_graphics_pipeline_key(
            42,
            layout_entry.pipeline_layout,
            rp_key,
            vk::PrimitiveTopology::TRIANGLE_LIST,
            false,
            1,
            Vec::new(),
            Vec::new(),
            &RasterizerState::default(),
            &DepthStencilState::default(),
            false,
            vk::LogicOp::COPY,
            false,
            false,
            blend_on,
            1,
        );

        let p1 = device
            .pso_cache()
            .get_or_create_graphics(&device, key1.clone(), &inputs)
            .expect("pipeline 1");
        let p2 = device
            .pso_cache()
            .get_or_create_graphics(&device, key2, &inputs)
            .expect("pipeline 2");
        assert_ne!(p1, vk::Pipeline::null());
        assert_ne!(p2, vk::Pipeline::null());
        assert_ne!(p1, p2);

        if device.graphics_pipeline_library_supported() {
            let (vi, pre, fs, fo) = device.pso_cache().gpl_shader_library_counts();
            assert_eq!(vi, 1, "vertex input GPL library must be reused");
            assert_eq!(
                pre, 1,
                "pre-rasterization shader GPL library must be reused"
            );
            assert_eq!(fs, 1, "fragment shader GPL library must be reused");
            assert_eq!(
                fo, 2,
                "two blend states produce two fragment-output libraries"
            );
            let (compiled, _, gpl_links) = device.pipeline_stats();
            assert_eq!(compiled, 2);
            assert_eq!(gpl_links, 2);

            // Wait briefly for background LTO linking to finish and swap cleanly.
            let deadline = Instant::now() + Duration::from_secs(3);
            while device.pipeline_stats().1 > 0 && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(10));
            }
            let p1_after = device
                .pso_cache()
                .get_or_create_graphics(&device, key1, &inputs)
                .expect("pipeline 1 after LTO");
            assert_ne!(p1_after, vk::Pipeline::null());
        }

        let retired = device.pso_cache().evict_program(42);
        assert!(!retired.is_empty());
        for res in retired {
            device.recorder().defer_drop(&device, res, 0);
        }
        device.destroy_shader_module(vert);
        device.destroy_shader_module(frag);
    }

    #[test]
    fn canonical_set0_push_layout_shared_across_different_ubo_subsets() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let shared_bindings = device
            .max_push_descriptors()
            .min(super::SHARED_SET0_BINDINGS);
        let limits = device.non_uab_descriptor_limits();
        if shared_bindings < 10 || shared_bindings > limits.ubos {
            eprintln!("skipping: too few push descriptors or uniform buffers");
            return;
        }
        let specs = |ty, bindings: &[u32], stages| -> Vec<BindingSpec> {
            let spec = |&binding: &u32| BindingSpec::new(binding, ty, 1, stages);
            bindings.iter().map(spec).collect()
        };
        let layout = |set0: &[BindingSpec], stages| {
            let set1 = specs(vk::DescriptorType::STORAGE_BUFFER, &[0, 2], stages);
            device
                .layout_cache()
                .get_or_create(
                    device.device(),
                    PipelineLayoutKey {
                        sets: vec![set0.to_vec(), set1],
                    },
                    device.descriptor_update_after_bind_supported(),
                    device.descriptor_partially_bound_supported(),
                    device.descriptor_variable_count_supported(),
                    device.max_push_descriptors(),
                    limits,
                )
                .expect("layout")
        };
        let ubo = vk::DescriptorType::UNIFORM_BUFFER;
        let (vertex, fragment, compute) = (
            vk::ShaderStageFlags::VERTEX,
            vk::ShaderStageFlags::FRAGMENT,
            vk::ShaderStageFlags::COMPUTE,
        );

        let [first, second] =
            [(&[0][..], vertex), (&[1, 3, 9][..], fragment)].map(|(bindings, stages)| {
                let set0 = specs(ubo, bindings, stages);
                let entry = layout(&set0, stages);
                assert!(entry.set0_is_push_descriptor && entry.set0_is_shared);
                assert_eq!(entry.key.sets[0], set0, "only these get pushed");
                entry
            });
        assert_eq!(first.set0_binding_mask, 1);
        assert_eq!(second.set0_binding_mask, 1 << 1 | 1 << 3 | 1 << 9);
        assert_eq!(first.set_layouts, second.set_layouts);
        assert_ne!(first.pipeline_layout, second.pipeline_layout);

        // Compute shaders share another one.
        let [comp_a, comp_b] =
            [&[0][..], &[2, 4][..]].map(|bindings| layout(&specs(ubo, bindings, compute), compute));
        assert_eq!(comp_a.set_layouts, comp_b.set_layouts);
        assert_ne!(comp_a.set_layouts[0], first.set_layouts[0]);

        // Whatever does not fit in there gets a layout of its own.
        let storage = specs(vk::DescriptorType::STORAGE_BUFFER, &[0], fragment);
        for set0 in [specs(ubo, &[0, shared_bindings], fragment), storage] {
            let entry = layout(&set0, fragment);
            assert!(!entry.set0_is_shared);
            assert_ne!(entry.set_layouts[0], first.set_layouts[0]);
            assert_eq!(entry.set_layouts[1], first.set_layouts[1]);
        }
    }

    #[test]
    fn only_large_arrays_beyond_the_inline_sets_are_updated_after_bind() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let supported = device.descriptor_update_after_bind_supported();
        let layout = |set: usize, ty, count| {
            let mut sets = vec![Vec::new(); set + 1];
            sets[set] = vec![BindingSpec::new(
                0,
                ty,
                count,
                vk::ShaderStageFlags::FRAGMENT,
            )];
            device
                .layout_cache()
                .get_or_create(
                    device.device(),
                    PipelineLayoutKey { sets },
                    supported,
                    device.descriptor_partially_bound_supported(),
                    device.descriptor_variable_count_supported(),
                    device.max_push_descriptors(),
                    device.non_uab_descriptor_limits(),
                )
                .expect("layout")
        };
        for ty in [
            vk::DescriptorType::STORAGE_IMAGE,
            vk::DescriptorType::STORAGE_TEXEL_BUFFER,
        ] {
            // Sets that the recorder keeps in rings.
            let large = layout(5, ty, 64);
            assert_eq!(large.set_update_after_bind[5], supported, "{ty:?}");
            assert!(!large.set_variable_count[5]);
            // Sets that come from pools they share.
            let small = layout(5, ty, 8);
            assert!(!small.set_update_after_bind[5], "{ty:?}");
            assert!(!small.set_variable_count[5]);
        }
        // Every offset of a storage buffer has another range, so there is no use for
        // dynamic offsets.
        let storage = layout(1, vk::DescriptorType::STORAGE_BUFFER, 1);
        assert!(!storage.set_update_after_bind[1]);
        let ty = storage.key.sets[1][0].descriptor_type();
        assert_eq!(ty, vk::DescriptorType::STORAGE_BUFFER);
    }

    #[test]
    fn layout_usage_lists_only_declared_bindings() {
        let spec = |binding, ty, count| {
            BindingSpec::new(binding, ty, count, vk::ShaderStageFlags::ALL_GRAPHICS)
        };
        let key = PipelineLayoutKey {
            sets: vec![
                vec![spec(0, vk::DescriptorType::UNIFORM_BUFFER, 1)],
                vec![spec(3, vk::DescriptorType::STORAGE_BUFFER, 2)],
                vec![],
                vec![spec(1, vk::DescriptorType::STORAGE_IMAGE, 1)],
            ],
        };
        let usage = LayoutUsage::from_key(&key);
        assert_eq!(usage.uniform_buffers, 0b1);
        assert_eq!(usage.storage_buffers, 0b1_1000);
        assert_eq!(usage.texel_buffers, 0);
        assert!(usage.storage_images);
        assert!(usage.has_set(1) && !usage.has_set(2) && !usage.has_set(4));
        assert!(!LayoutUsage::has_binding(usage.storage_buffers, 2));
        // Bindings the masks cannot represent are always treated as used.
        assert!(LayoutUsage::has_binding(0, 128));
    }

    #[test]
    fn optimized_pipelines_wait_for_their_turn_until_shutdown() {
        const MOMENT: Duration = Duration::from_millis(50);
        let gate = CompileGate::with_room(|| false);
        let fg = Arc::new(FgCompileTracker::new());
        let vram = VramPressure::new();
        let destroyed = AtomicBool::new(false);
        let gets_turn = || wait_for_turn(&gate, &fg, &vram, &destroyed).is_some();
        assert!(gets_turn(), "nobody compiles");

        std::thread::scope(|scope| {
            let prewarming = gate.lock();
            let worker = scope.spawn(gets_turn);
            std::thread::sleep(MOMENT);
            assert!(!worker.is_finished(), "a prewarmer compiles");
            drop(prewarming);
            assert!(worker.join().expect("no panic"));

            let compiling = fg.begin();
            let worker = scope.spawn(gets_turn);
            std::thread::sleep(MOMENT);
            assert!(!worker.is_finished(), "the game compiles");
            assert!(!gate.is_locked(), "does not keep a prewarmer waiting");
            destroyed.store(true, Ordering::Release);
            fg.wake_all();
            assert!(!worker.join().expect("no panic"), "shutting down");
            drop(compiling);
        });
    }

    #[test]
    fn optimized_pipelines_are_only_put_off_briefly_while_prewarming() {
        let put_off = |has_eager_work: bool, destroyed: bool| {
            let started = Instant::now();
            yield_to_prewarm(|| has_eager_work, &AtomicBool::new(destroyed));
            started.elapsed()
        };
        assert!(put_off(true, false) >= LTO_PREWARM_PATIENCE);
        assert!(put_off(false, false) < LTO_PREWARM_PATIENCE);
        assert!(put_off(true, true) < LTO_PREWARM_PATIENCE);
    }

    #[test]
    fn optimized_pipelines_are_put_off_while_ram_is_short() {
        let (sender, queue) = mpsc::sync_channel(3);
        for job in 1..=3 {
            sender.send(job).expect("open");
        }
        let mut put_off = VecDeque::new();
        let checks_until_room = Cell::new(2);
        let has_room = |_: &i32| {
            let left = checks_until_room.get();
            checks_until_room.set(left - 1);
            left <= 0
        };
        let pending = RefCell::new(Vec::new());
        let set_pending =
            |job: &mut i32, is_pending: bool| pending.borrow_mut().push((*job, is_pending));
        let destroyed = AtomicBool::new(false);
        let mut next = || next_lto_job(&queue, &mut put_off, has_room, set_pending, &destroyed);

        // The queue has space for others meanwhile, and the order stays the same.
        assert_eq!(next(), Some(1));
        assert_eq!(
            pending.take(),
            [(1, false), (2, false), (1, false), (3, false), (1, true)]
        );
        assert_eq!((next(), next()), (Some(2), Some(3)));
        assert_eq!(pending.take(), [(2, true), (3, true)]);

        // The worker does not outlive the queue, even if there is never enough RAM.
        sender.send(4).expect("open");
        drop(sender);
        checks_until_room.set(i32::MAX);
        assert_eq!(next(), None);
        checks_until_room.set(0);
        destroyed.store(true, Ordering::Release);
        assert_eq!(next(), None, "shutting down");
        assert_eq!(put_off, [4]);
    }

    #[test]
    fn jobs_that_are_put_off_do_not_count_as_compiling() {
        let counter = Arc::new(AtomicU64::new(1));
        let compiling = || counter.load(Ordering::Relaxed);
        let mut job = CompilingDecGuard::new(Arc::clone(&counter));
        job.set_counted(true);
        assert_eq!(compiling(), 1);
        job.set_counted(false);
        job.set_counted(false);
        assert_eq!(compiling(), 0);
        job.set_counted(true);
        assert_eq!(compiling(), 1);
        drop(job);
        assert_eq!(compiling(), 0);

        let mut dropped_early = CompilingDecGuard::new(Arc::clone(&counter));
        counter.fetch_add(1, Ordering::Relaxed);
        dropped_early.set_counted(false);
        drop(dropped_early);
        assert_eq!(compiling(), 0);
    }

    #[test]
    fn inert_state_does_not_split_pipeline_keys() {
        let mut color_formats = [vk::Format::UNDEFINED; MAX_COLOR_ATTACHMENTS];
        color_formats[0] = vk::Format::R8G8B8A8_UNORM;
        let rp_key = RenderPassKey {
            color_count: 1,
            color_formats,
            depth_stencil_format: vk::Format::UNDEFINED,
            samples: vk::SampleCountFlags::TYPE_1,
            clear_mask: 0,
            general_subpass_mask: 0,
        };
        let stages = [(ShaderStage::Vertex, vk::ShaderModule::null())];
        let make = |enable: bool, stale: bool| {
            let mut blends = [ColorBlendAttachmentKey::from_blend(&BlendState::default());
                MAX_COLOR_ATTACHMENTS];
            blends[0].enable = enable;
            if stale {
                blends[0].src_color = vk::BlendFactor::DST_COLOR.as_raw();
                blends[5].write_mask = 0x3;
            }
            let raster = RasterizerState {
                line_width: if stale { 4.0 } else { 1.0 },
                ..RasterizerState::default()
            };
            let mut key = make_graphics_pipeline_key(
                7,
                vk::PipelineLayout::null(),
                rp_key,
                vk::PrimitiveTopology::TRIANGLE_LIST,
                false,
                if stale { 3 } else { 1 },
                Vec::new(),
                Vec::new(),
                &raster,
                &DepthStencilState::default(),
                false,
                if stale {
                    vk::LogicOp::XOR
                } else {
                    vk::LogicOp::COPY
                },
                false,
                false,
                blends,
                1,
            );
            key.canonicalize_inert_state(&stages, true);
            key
        };
        assert_eq!(make(false, false), make(false, true));
        // The same stale factor matters once blending is on.
        assert_ne!(make(true, false), make(true, true));
    }

    #[test]
    fn eds_deduplicates_cull_depth_stencil_and_topology_pipelines() {
        let Ok(device) = VulkanDevice::new() else {
            return;
        };
        if !device.extended_dynamic_state_supported() {
            return;
        }
        let vert = device
            .create_shader_module(FXAA_VERT_SPV)
            .expect("vert module");
        let frag = device
            .create_shader_module(PRESENT_BLIT_FRAG_SPV)
            .expect("frag module");
        let layout_entry = device
            .layout_cache()
            .get_or_create(
                device.device(),
                PipelineLayoutKey { sets: vec![vec![]] },
                false,
                false,
                false,
                0,
                crate::pipeline_cache::NonUabDescriptorLimits::CONSERVATIVE,
            )
            .expect("empty layout");
        let mut color_formats = [vk::Format::UNDEFINED; MAX_COLOR_ATTACHMENTS];
        color_formats[0] = vk::Format::R8G8B8A8_UNORM;
        let rp_key = RenderPassKey {
            color_count: 1,
            color_formats,
            depth_stencil_format: vk::Format::D32_SFLOAT,
            samples: vk::SampleCountFlags::TYPE_1,
            clear_mask: 0,
            general_subpass_mask: 0,
        };
        let rp = device
            .rp_cache()
            .get_or_create_render_pass(device.device(), rp_key)
            .expect("render pass");
        let blends =
            [ColorBlendAttachmentKey::from_blend(&BlendState::default()); MAX_COLOR_ATTACHMENTS];
        let stages = [(ShaderStage::Vertex, vert), (ShaderStage::Fragment, frag)];
        let inputs = GraphicsPipelineCreateInputs {
            stages: &stages,
            render_pass: rp,
        };

        let rast_b = RasterizerState {
            cull_mode: vk::CullModeFlags::BACK,
            front_face: vk::FrontFace::CLOCKWISE,
            ..RasterizerState::default()
        };
        let ds_b = DepthStencilState {
            depth_test: true,
            depth_write: true,
            depth_compare: vk::CompareOp::LESS_OR_EQUAL,
            stencil_test: true,
            ..DepthStencilState::default()
        };

        let key_a = make_graphics_pipeline_key(
            99,
            layout_entry.pipeline_layout,
            rp_key,
            vk::PrimitiveTopology::TRIANGLE_LIST,
            false,
            1,
            Vec::new(),
            Vec::new(),
            &RasterizerState::default(),
            &DepthStencilState::default(),
            false,
            vk::LogicOp::COPY,
            false,
            false,
            blends,
            1,
        );
        let key_b = make_graphics_pipeline_key(
            99,
            layout_entry.pipeline_layout,
            rp_key,
            vk::PrimitiveTopology::TRIANGLE_STRIP,
            device.extended_dynamic_state2_supported(),
            1,
            Vec::new(),
            Vec::new(),
            &rast_b,
            &ds_b,
            false,
            vk::LogicOp::COPY,
            false,
            false,
            blends,
            1,
        );

        let p_a = device
            .pso_cache()
            .get_or_create_graphics(&device, key_a, &inputs)
            .expect("pipeline A");
        let p_b = device
            .pso_cache()
            .get_or_create_graphics(&device, key_b, &inputs)
            .expect("pipeline B");
        assert_eq!(
            p_a, p_b,
            "EDS1/EDS2 must share a single VkPipeline across cull/front/topology/depth/stencil changes"
        );
        assert_eq!(device.pso_cache().graphics_count(), 1);

        let retired = device.pso_cache().evict_program(99);
        for res in retired {
            device.recorder().defer_drop(&device, res, 0);
        }
        device.destroy_shader_module(vert);
        device.destroy_shader_module(frag);
    }

    #[test]
    fn gpl_fast_link_handles_depth_only_without_fragment_shader() {
        let Ok(device) = VulkanDevice::new() else {
            return;
        };
        let vert = device.create_shader_module(FXAA_VERT_SPV).unwrap();
        let layout_entry = device
            .layout_cache()
            .get_or_create(
                device.device(),
                PipelineLayoutKey { sets: vec![vec![]] },
                false,
                false,
                false,
                0,
                crate::pipeline_cache::NonUabDescriptorLimits::CONSERVATIVE,
            )
            .expect("empty layout");
        let rp_key = RenderPassKey {
            color_count: 0,
            color_formats: [vk::Format::UNDEFINED; MAX_COLOR_ATTACHMENTS],
            depth_stencil_format: vk::Format::D32_SFLOAT,
            samples: vk::SampleCountFlags::TYPE_1,
            clear_mask: 0,
            general_subpass_mask: 0,
        };
        let rp = device
            .rp_cache()
            .get_or_create_render_pass(device.device(), rp_key)
            .expect("depth-only render pass");
        let blends =
            [ColorBlendAttachmentKey::from_blend(&BlendState::default()); MAX_COLOR_ATTACHMENTS];
        let stages = [(ShaderStage::Vertex, vert)];
        let inputs = GraphicsPipelineCreateInputs {
            stages: &stages,
            render_pass: rp,
        };
        let key = make_graphics_pipeline_key(
            101,
            layout_entry.pipeline_layout,
            rp_key,
            vk::PrimitiveTopology::TRIANGLE_LIST,
            false,
            1,
            Vec::new(),
            Vec::new(),
            &RasterizerState {
                negative_one_to_one: false,
                ..RasterizerState::default()
            },
            &DepthStencilState {
                depth_test: true,
                depth_write: true,
                depth_compare: vk::CompareOp::LESS,
                ..DepthStencilState::default()
            },
            false,
            vk::LogicOp::COPY,
            false,
            false,
            blends,
            1,
        );
        let pipe = device
            .pso_cache()
            .get_or_create_graphics(&device, key, &inputs)
            .expect("depth-only GPL or fallback pipeline");
        assert_ne!(pipe, vk::Pipeline::null());
        let retired = device.pso_cache().evict_program(101);
        for res in retired {
            device.recorder().defer_drop(&device, res, 0);
        }
        device.destroy_shader_module(vert);
    }

    #[test]
    fn parse_spirv_compute_local_size_extracts_static_and_rejects_dynamic() {
        use super::parse_spirv_compute_local_size;

        // Embedded reducer shader declares `local_size = (1, 1, 1)`.
        assert_eq!(
            parse_spirv_compute_local_size(crate::shaders::COND_PRED_REDUCE_COMP_SPV),
            Some((1, 1, 1))
        );

        // Synthetic SPIR-V module with `OpExecutionMode %1 LocalSize 64 2 1`.
        let static_spv = [
            0x0723_0203u32,
            0x0001_0300,
            0,
            8,
            0,
            (6u32 << 16) | 0x0010, // OpExecutionMode (6 words)
            1,                     // entry point id
            17,                    // LocalSize
            64,
            2,
            1,
            (5u32 << 16) | 0x0036, // OpFunction
            2,
            1,
            0,
            3,
        ];
        assert_eq!(
            parse_spirv_compute_local_size(&static_spv),
            Some((64, 2, 1))
        );

        // Synthetic SPIR-V module with `OpExecutionModeId LocalSizeId` -> None.
        let dynamic_spv = [
            0x0723_0203u32,
            0x0001_0600,
            0,
            8,
            0,
            (6u32 << 16) | 0x014B, // OpExecutionModeId
            1,
            38, // LocalSizeId
            4,
            5,
            6,
        ];
        assert_eq!(parse_spirv_compute_local_size(&dynamic_spv), None);

        // Synthetic SPIR-V with spec-constant `BuiltIn WorkgroupSize` -> None.
        let spec_spv = [
            0x0723_0203u32,
            0x0001_0300,
            0,
            10,
            0,
            (6u32 << 16) | 0x0010, // OpExecutionMode LocalSize 32 1 1
            1,
            17,
            32,
            1,
            1,
            (4u32 << 16) | 0x0047, // OpDecorate %7 BuiltIn WorkgroupSize
            7,
            11,
            25,
            (6u32 << 16) | 0x0033, // OpSpecConstantComposite %type %7 %a %b %c
            2,
            7,
            3,
            4,
            5,
        ];
        assert_eq!(parse_spirv_compute_local_size(&spec_spv), None);
    }

    #[test]
    fn dump_pre_compile_writes_metadata_and_exact_stage_spirv() {
        use super::{
            PRE_COMPILE_MODULE_SPIRV, dump_pre_compile_to_dir,
            record_pre_compile_shader_module_unconditional,
        };
        use ash::vk::Handle as _;

        let dir = std::env::temp_dir().join(format!(
            "ryujinx_vk_pre_compile_dump_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dump dir");

        let vert_mod = vk::ShaderModule::from_raw(0xDEAD_BEEF_0000_0001);
        let frag_mod = vk::ShaderModule::from_raw(0xDEAD_BEEF_0000_0002);
        let vert_words: [u32; 5] = [0x0723_0203, 0x0001_0000, 0, 1, 0];
        let frag_words: [u32; 5] = [0x0723_0203, 0x0001_0300, 0, 2, 0];
        record_pre_compile_shader_module_unconditional(vert_mod, &vert_words);
        record_pre_compile_shader_module_unconditional(frag_mod, &frag_words);

        // Multi-stage monolithic dump writes per-stage `.spv` + `.txt`.
        let mono_stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vert_mod)
                .name(c"main"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(frag_mod)
                .name(c"main"),
        ];
        dump_pre_compile_to_dir(
            &dir,
            7,
            "monolithic",
            42,
            vk::PipelineCreateFlags::empty(),
            &mono_stages,
            "topology=TRIANGLE_LIST",
        );

        let expected_vert: Vec<u8> = vert_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let expected_frag: Vec<u8> = frag_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_eq!(
            std::fs::read(dir.join("pre_compile_000007_monolithic_0_vert.spv")).unwrap(),
            expected_vert
        );
        assert_eq!(
            std::fs::read(dir.join("pre_compile_000007_monolithic_1_frag.spv")).unwrap(),
            expected_frag
        );
        let mono_txt =
            std::fs::read_to_string(dir.join("pre_compile_000007_monolithic.txt")).unwrap();
        assert!(mono_txt.contains("program_id=42"));
        assert!(mono_txt.contains("kind=monolithic"));
        assert!(mono_txt.contains("topology=TRIANGLE_LIST"));
        assert!(mono_txt.contains("pre_compile_000007_monolithic_0_vert.spv"));
        assert!(mono_txt.contains("pre_compile_000007_monolithic_1_frag.spv"));

        // Single-stage GPL frag dump writes `<prefix>.spv` + `<prefix>.txt`.
        let frag_stages = [vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag_mod)
            .name(c"main")];
        dump_pre_compile_to_dir(
            &dir,
            8,
            "gpl_frag",
            42,
            vk::PipelineCreateFlags::LIBRARY_KHR,
            &frag_stages,
            "formatless=true",
        );
        assert_eq!(
            std::fs::read(dir.join("pre_compile_000008_gpl_frag.spv")).unwrap(),
            expected_frag
        );
        let frag_txt =
            std::fs::read_to_string(dir.join("pre_compile_000008_gpl_frag.txt")).unwrap();
        assert!(frag_txt.contains("spv_file=pre_compile_000008_gpl_frag.spv"));

        if let Some(map) = PRE_COMPILE_MODULE_SPIRV.get() {
            let mut guard = map.lock();
            guard.remove(&vert_mod.as_raw());
            guard.remove(&frag_mod.as_raw());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn hot_gpl_pipeline_promotes_to_monolithic_lto_after_threshold_hits() {
        use super::HOT_LTO_HIT_THRESHOLD;

        let Ok(device) = VulkanDevice::new() else {
            return;
        };
        if !device.graphics_pipeline_library_supported() {
            return;
        }
        if device.driver_cache().serializes_gpl()
            || !std::thread::available_parallelism().is_ok_and(|n| n.get() > 8)
        {
            eprintln!("skipping: background LTO disabled on serialized GPL or <=8-thread hosts");
            return;
        }
        let gate = device.graphics_prewarm().bg_compile_gate();
        if gate.is_some_and(|gate| !gate.has_bg_ram_room()) {
            eprintln!("skipping: nothing is optimized while RAM is short");
            return;
        }
        let vert = device.create_shader_module(FXAA_VERT_SPV).unwrap();
        let frag = device.create_shader_module(PRESENT_BLIT_FRAG_SPV).unwrap();
        let layout_entry = device
            .layout_cache()
            .get_or_create(
                device.device(),
                PipelineLayoutKey { sets: vec![vec![]] },
                false,
                false,
                false,
                0,
                crate::pipeline_cache::NonUabDescriptorLimits::CONSERVATIVE,
            )
            .unwrap();
        let mut color_formats = [vk::Format::UNDEFINED; MAX_COLOR_ATTACHMENTS];
        color_formats[0] = vk::Format::R8G8B8A8_UNORM;
        let rp_key = RenderPassKey {
            color_formats,
            color_count: 1,
            depth_stencil_format: vk::Format::UNDEFINED,
            samples: vk::SampleCountFlags::TYPE_1,
            clear_mask: 0,
            general_subpass_mask: 0,
        };
        let rp = device
            .rp_cache()
            .get_or_create_render_pass(device.device(), rp_key)
            .unwrap();
        let blends =
            [ColorBlendAttachmentKey::from_blend(&BlendState::default()); MAX_COLOR_ATTACHMENTS];
        let stages = [(ShaderStage::Vertex, vert), (ShaderStage::Fragment, frag)];
        let inputs = GraphicsPipelineCreateInputs {
            stages: &stages,
            render_pass: rp,
        };
        let key = make_graphics_pipeline_key(
            777,
            layout_entry.pipeline_layout,
            rp_key,
            vk::PrimitiveTopology::TRIANGLE_LIST,
            false,
            1,
            Vec::new(),
            Vec::new(),
            &RasterizerState::default(),
            &DepthStencilState::default(),
            false,
            vk::LogicOp::COPY,
            false,
            false,
            blends,
            1,
        );

        let fast_pipe = device
            .pso_cache()
            .get_or_create_graphics(&device, key.clone(), &inputs)
            .expect("initial GPL fast-link");
        assert!(device.pso_cache().is_gpl_fast_pipeline(fast_pipe));

        // Hits 2..(HOT_LTO_HIT_THRESHOLD - 1) must NOT submit background LTO yet.
        for _ in 2..HOT_LTO_HIT_THRESHOLD {
            let p = device
                .pso_cache()
                .get_or_create_graphics(&device, key.clone(), &inputs)
                .expect("warm hit");
            assert_eq!(p, fast_pipe);
        }
        assert_eq!(device.pipeline_stats().1, 0, "no LTO before threshold hit");
        let compiled = device.driver_cache().compiled();

        // Hit #16 crosses HOT_LTO_HIT_THRESHOLD and submits background monolithic LTO.
        let p_thresh = device
            .pso_cache()
            .get_or_create_graphics(&device, key.clone(), &inputs)
            .expect("threshold hit");
        assert_eq!(p_thresh, fast_pipe);

        let lto_ready = device.pso_cache().lto_ready_flag();
        let deadline = Instant::now() + Duration::from_secs(5);
        while !lto_ready.load(std::sync::atomic::Ordering::Acquire) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            device.driver_cache().compiled(),
            compiled + 1,
            "the driver cache has to be saved again"
        );
        let lto_pipe = device
            .pso_cache()
            .get_or_create_graphics(&device, key, &inputs)
            .expect("post-LTO lookup");
        assert_ne!(lto_pipe, vk::Pipeline::null());
        assert_ne!(
            lto_pipe, fast_pipe,
            "hot GPL pipeline must swap to monolithic LTO replacement"
        );
        assert!(!device.pso_cache().is_gpl_fast_pipeline(lto_pipe));

        let retired = device.pso_cache().evict_program(777);
        for res in retired {
            device.recorder().defer_drop(&device, res, 0);
        }
        device.destroy_shader_module(vert);
        device.destroy_shader_module(frag);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn dynamic_rendering_formatless_gpl_vids_eds3_and_depth_only_real_draw() {
        use super::{VertexAttribKey, VertexBindingKey};
        use crate::device::{DepthBias, Eds3Features};
        use crate::shaders::{TRIANGLE_FRAG_SPV, TRIANGLE_VERT_SPV};

        let Ok(device) = VulkanDevice::new() else {
            return;
        };
        if !device.dynamic_rendering_supported() {
            eprintln!("skipping: dynamicRendering unavailable");
            return;
        }

        let caps = device.dynamic_state_caps();
        let vert = device.create_shader_module(TRIANGLE_VERT_SPV).unwrap();
        let frag = device.create_shader_module(TRIANGLE_FRAG_SPV).unwrap();
        let layout_entry = device
            .layout_cache()
            .get_or_create(
                device.device(),
                PipelineLayoutKey { sets: vec![vec![]] },
                false,
                false,
                false,
                0,
                crate::pipeline_cache::NonUabDescriptorLimits::CONSERVATIVE,
            )
            .unwrap();

        let rp_rgba8_d32 = RenderPassKey::single(
            vk::Format::R8G8B8A8_UNORM,
            vk::Format::D32_SFLOAT,
            vk::SampleCountFlags::TYPE_1,
        );
        let rp_rgba16f = RenderPassKey::single(
            vk::Format::R16G16B16A16_SFLOAT,
            vk::Format::UNDEFINED,
            vk::SampleCountFlags::TYPE_1,
        );

        let blend_off =
            [ColorBlendAttachmentKey::from_blend(&BlendState::default()); MAX_COLOR_ATTACHMENTS];
        let mut blend_on = blend_off;
        blend_on[0].enable = true;
        blend_on[0].src_color = vk::BlendFactor::SRC_ALPHA.as_raw();
        blend_on[0].dst_color = vk::BlendFactor::ONE_MINUS_SRC_ALPHA.as_raw();
        blend_on[0].write_mask = (vk::ColorComponentFlags::R | vk::ColorComponentFlags::G).as_raw();

        let stages = [(ShaderStage::Vertex, vert), (ShaderStage::Fragment, frag)];
        let dyn_inputs = GraphicsPipelineCreateInputs {
            stages: &stages,
            render_pass: vk::RenderPass::null(),
        };

        let bindings_a = vec![VertexBindingKey {
            binding: 0,
            stride: 16,
            input_rate_raw: vk::VertexInputRate::VERTEX.as_raw(),
            divisor: 1,
        }];
        let attribs_a = vec![VertexAttribKey {
            location: 0,
            binding: 0,
            format_raw: vk::Format::R32G32B32A32_SFLOAT.as_raw(),
            offset: 0,
        }];
        let bindings_b = vec![VertexBindingKey {
            binding: 0,
            stride: 32,
            input_rate_raw: vk::VertexInputRate::INSTANCE.as_raw(),
            divisor: 1,
        }];
        let attribs_b = vec![VertexAttribKey {
            location: 0,
            binding: 0,
            format_raw: vk::Format::R32G32_SFLOAT.as_raw(),
            offset: 4,
        }];

        let key1 = make_graphics_pipeline_key(
            2001,
            layout_entry.pipeline_layout,
            rp_rgba8_d32,
            vk::PrimitiveTopology::TRIANGLE_LIST,
            false,
            1,
            bindings_a,
            attribs_a,
            &RasterizerState::default(),
            &DepthStencilState::default(),
            false,
            vk::LogicOp::COPY,
            false,
            false,
            blend_off,
            1,
        );
        let key2 = make_graphics_pipeline_key(
            2001,
            layout_entry.pipeline_layout,
            rp_rgba16f,
            vk::PrimitiveTopology::TRIANGLE_STRIP,
            true,
            1,
            bindings_b.clone(),
            attribs_b.clone(),
            &RasterizerState {
                polygon_mode: vk::PolygonMode::LINE,
                cull_mode: vk::CullModeFlags::BACK,
                front_face: vk::FrontFace::CLOCKWISE,
                discard: true,
                depth_clamp: true,
                depth_bias: Some(DepthBias {
                    constant_factor: 1.0,
                    clamp: 0.0,
                    slope_factor: 1.0,
                }),
                line_width: 2.0,
                negative_one_to_one: true,
            },
            &DepthStencilState {
                depth_test: true,
                depth_write: true,
                depth_compare: vk::CompareOp::LESS,
                stencil_test: true,
                ..DepthStencilState::default()
            },
            true,
            vk::LogicOp::XOR,
            true,
            true,
            blend_on,
            2,
        );
        // Same render-target formats as key1, wildly different dynamic states.
        let key3 = make_graphics_pipeline_key(
            2001,
            layout_entry.pipeline_layout,
            rp_rgba8_d32,
            vk::PrimitiveTopology::TRIANGLE_STRIP,
            caps.eds2,
            1,
            bindings_b,
            attribs_b,
            &RasterizerState {
                polygon_mode: if caps.eds3.contains(Eds3Features::POLYGON_MODE) {
                    vk::PolygonMode::LINE
                } else {
                    vk::PolygonMode::FILL
                },
                cull_mode: vk::CullModeFlags::FRONT,
                front_face: vk::FrontFace::CLOCKWISE,
                discard: caps.eds2,
                depth_clamp: caps.eds3.contains(Eds3Features::DEPTH_CLAMP_ENABLE),
                depth_bias: Some(DepthBias {
                    constant_factor: 1.0,
                    clamp: 0.0,
                    slope_factor: 1.0,
                }),
                line_width: 3.0,
                // Keep matching `key1`'s `RasterizerState::default()` (`true`) when
                // `DEPTH_CLIP_NEGATIVE_ONE_TO_ONE` is static (e.g. Intel Windows quirk),
                // and flip it to `false` when dynamic to verify canonicalization.
                negative_one_to_one: !caps
                    .eds3
                    .contains(Eds3Features::DEPTH_CLIP_NEGATIVE_ONE_TO_ONE),
            },
            &DepthStencilState {
                depth_test: caps.eds1,
                depth_write: caps.eds1,
                depth_compare: vk::CompareOp::GREATER,
                stencil_test: caps.eds1,
                ..DepthStencilState::default()
            },
            caps.eds3.contains(Eds3Features::LOGIC_OP_ENABLE),
            if caps.eds2_logic_op {
                vk::LogicOp::XOR
            } else {
                vk::LogicOp::COPY
            },
            caps.eds3.contains(Eds3Features::ALPHA_TO_COVERAGE_ENABLE),
            caps.eds3.contains(Eds3Features::ALPHA_TO_ONE_ENABLE),
            if caps.eds3.contains(
                Eds3Features::COLOR_BLEND_ENABLE
                    | Eds3Features::COLOR_BLEND_EQUATION
                    | Eds3Features::COLOR_WRITE_MASK,
            ) {
                blend_on
            } else {
                blend_off
            },
            if caps.eds1 { 4 } else { 1 },
        );

        let p1 = device
            .pso_cache()
            .get_or_create_graphics(&device, key1, &dyn_inputs)
            .expect("dynamic-rendering GPL pipeline 1");
        let p2 = device
            .pso_cache()
            .get_or_create_graphics(&device, key2, &dyn_inputs)
            .expect("dynamic-rendering GPL pipeline 2");
        let p3 = device
            .pso_cache()
            .get_or_create_graphics(&device, key3, &dyn_inputs)
            .expect("dynamic-rendering GPL pipeline 3");
        assert_ne!(p1, vk::Pipeline::null());
        assert_ne!(p2, vk::Pipeline::null());
        assert_ne!(
            p1, p2,
            "different attachment formats have distinct linked pipelines"
        );
        if caps.vids {
            assert_eq!(
                p1, p3,
                "VIDS + EDS1/2/3 + LINE_WIDTH + VIEWPORT_WITH_COUNT must collapse key1 & key3 into one pipeline"
            );
        }

        if device.graphics_pipeline_library_supported() {
            let (vi, pre, fs, fo) = device.pso_cache().gpl_shader_library_counts();
            if caps.vids {
                assert_eq!(
                    vi, 1,
                    "VIDS must collapse both vertex layouts to 1 VI library"
                );
            }
            if caps.eds1
                && caps.eds2
                && caps.eds3.contains(
                    Eds3Features::POLYGON_MODE
                        | Eds3Features::DEPTH_CLAMP_ENABLE
                        | Eds3Features::DEPTH_CLIP_NEGATIVE_ONE_TO_ONE
                        | Eds3Features::ALPHA_TO_COVERAGE_ENABLE
                        | Eds3Features::ALPHA_TO_ONE_ENABLE,
                )
            {
                assert_eq!(
                    pre, 1,
                    "formatless PRE_RASTERIZATION library must compile ONCE across formats and dynamic states"
                );
                assert_eq!(
                    fs, 1,
                    "formatless FRAGMENT_SHADER library must compile ONCE across formats"
                );
            }
            assert_eq!(
                fo, 2,
                "two distinct attachment format sets produce 2 FO libraries"
            );
        }

        // Execute a real draw using `cmd_begin_rendering` + ALL dynamic states!
        let (w, h) = (16u32, 16u32);
        let (w_f32, h_f32) = (16.0f32, 16.0f32);
        let (color_img, color_alloc) = device
            .create_image_2d(
                w,
                h,
                1,
                vk::ImageType::TYPE_2D,
                vk::Format::R8G8B8A8_UNORM,
                vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
                1,
                1,
                vk::SampleCountFlags::TYPE_1,
                vk::ImageCreateFlags::empty(),
            )
            .expect("color img");
        let color_view = device
            .create_image_view(
                color_img,
                vk::ImageViewType::TYPE_2D,
                vk::Format::R8G8B8A8_UNORM,
                vk::ImageAspectFlags::COLOR,
                vk::ComponentMapping::default(),
                0,
                1,
                0,
                1,
                vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
            )
            .expect("color view");
        let (depth_img, depth_alloc) = device
            .create_depth_image(w, h, vk::Format::D32_SFLOAT)
            .expect("depth img");
        let depth_view = device
            .create_image_view(
                depth_img,
                vk::ImageViewType::TYPE_2D,
                vk::Format::D32_SFLOAT,
                vk::ImageAspectFlags::DEPTH,
                vk::ComponentMapping::default(),
                0,
                1,
                0,
                1,
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            )
            .expect("depth view");

        let emit_common_dynamic = |cmd: vk::CommandBuffer, has_color: bool, has_fragment: bool| {
            let dev = device.device();
            let vp = [vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: w_f32,
                height: h_f32,
                min_depth: 0.0,
                max_depth: 1.0,
            }];
            let sc = [vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D {
                    width: w,
                    height: h,
                },
            }];
            // SAFETY: `cmd` is inside an active dynamic rendering pass with `p1` / depth pipeline bound.
            unsafe {
                dev.cmd_set_line_width(cmd, 1.0);
                dev.cmd_set_depth_bias(cmd, 0.0, 0.0, 0.0);
                dev.cmd_set_blend_constants(cmd, &[0.0, 0.0, 0.0, 0.0]);
                dev.cmd_set_stencil_compare_mask(cmd, vk::StencilFaceFlags::FRONT_AND_BACK, 0xFF);
                dev.cmd_set_stencil_write_mask(cmd, vk::StencilFaceFlags::FRONT_AND_BACK, 0xFF);
                dev.cmd_set_stencil_reference(cmd, vk::StencilFaceFlags::FRONT_AND_BACK, 0);
                if let Some(eds1) = device.extended_dynamic_state_loader() {
                    eds1.cmd_set_viewport_with_count(cmd, &vp);
                    eds1.cmd_set_scissor_with_count(cmd, &sc);
                    eds1.cmd_set_cull_mode(cmd, vk::CullModeFlags::NONE);
                    eds1.cmd_set_front_face(cmd, vk::FrontFace::COUNTER_CLOCKWISE);
                    eds1.cmd_set_primitive_topology(cmd, vk::PrimitiveTopology::TRIANGLE_LIST);
                    eds1.cmd_set_depth_test_enable(cmd, !has_color);
                    eds1.cmd_set_depth_write_enable(cmd, !has_color);
                    eds1.cmd_set_depth_compare_op(cmd, vk::CompareOp::ALWAYS);
                    eds1.cmd_set_depth_bounds_test_enable(cmd, false);
                    eds1.cmd_set_stencil_test_enable(cmd, false);
                    eds1.cmd_set_stencil_op(
                        cmd,
                        vk::StencilFaceFlags::FRONT_AND_BACK,
                        vk::StencilOp::KEEP,
                        vk::StencilOp::KEEP,
                        vk::StencilOp::KEEP,
                        vk::CompareOp::ALWAYS,
                    );
                } else {
                    dev.cmd_set_viewport(cmd, 0, &vp);
                    dev.cmd_set_scissor(cmd, 0, &sc);
                }
                if let Some(eds2) = device.extended_dynamic_state2_loader() {
                    eds2.cmd_set_depth_bias_enable(cmd, false);
                    eds2.cmd_set_primitive_restart_enable(cmd, false);
                    if has_fragment {
                        eds2.cmd_set_rasterizer_discard_enable(cmd, false);
                    }
                    if caps.eds2_logic_op {
                        eds2.cmd_set_logic_op(cmd, vk::LogicOp::COPY);
                    }
                }
                if let Some(vids) = device.vertex_input_dynamic_state_loader() {
                    vids.cmd_set_vertex_input(cmd, &[], &[]);
                }
                if let Some(eds3) = device.extended_dynamic_state3_loader() {
                    if caps.eds3.contains(Eds3Features::POLYGON_MODE) {
                        eds3.cmd_set_polygon_mode(cmd, vk::PolygonMode::FILL);
                    }
                    if caps.eds3.contains(Eds3Features::DEPTH_CLAMP_ENABLE) {
                        eds3.cmd_set_depth_clamp_enable(cmd, false);
                    }
                    if caps
                        .eds3
                        .contains(Eds3Features::DEPTH_CLIP_NEGATIVE_ONE_TO_ONE)
                    {
                        eds3.cmd_set_depth_clip_negative_one_to_one(cmd, false);
                    }
                    if caps.eds3.contains(Eds3Features::LOGIC_OP_ENABLE) {
                        eds3.cmd_set_logic_op_enable(cmd, false);
                    }
                    if caps.eds3.contains(Eds3Features::ALPHA_TO_COVERAGE_ENABLE) {
                        eds3.cmd_set_alpha_to_coverage_enable(cmd, false);
                    }
                    if caps.eds3.contains(Eds3Features::ALPHA_TO_ONE_ENABLE) {
                        eds3.cmd_set_alpha_to_one_enable(cmd, false);
                    }
                    if has_color {
                        if caps.eds3.contains(Eds3Features::COLOR_BLEND_ENABLE) {
                            eds3.cmd_set_color_blend_enable(cmd, 0, &[vk::FALSE]);
                        }
                        if caps.eds3.contains(Eds3Features::COLOR_BLEND_EQUATION) {
                            let eq = [vk::ColorBlendEquationEXT::default()
                                .src_color_blend_factor(vk::BlendFactor::ONE)
                                .dst_color_blend_factor(vk::BlendFactor::ZERO)
                                .color_blend_op(vk::BlendOp::ADD)
                                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                                .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
                                .alpha_blend_op(vk::BlendOp::ADD)];
                            eds3.cmd_set_color_blend_equation(cmd, 0, &eq);
                        }
                        if caps.eds3.contains(Eds3Features::COLOR_WRITE_MASK) {
                            eds3.cmd_set_color_write_mask(cmd, 0, &[vk::ColorComponentFlags::RGBA]);
                        }
                    }
                }
            }
        };

        device
            .record_batched(|cmd| {
                let dev = device.device();
                let color_barrier = vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(color_img)
                    .subresource_range(
                        vk::ImageSubresourceRange::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .level_count(1)
                            .layer_count(1),
                    )
                    .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE);
                let depth_barrier = vk::ImageMemoryBarrier::default()
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(depth_img)
                    .subresource_range(
                        vk::ImageSubresourceRange::default()
                            .aspect_mask(vk::ImageAspectFlags::DEPTH)
                            .level_count(1)
                            .layer_count(1),
                    )
                    .dst_access_mask(vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE);
                let color_att = [vk::RenderingAttachmentInfo::default()
                    .image_view(color_view)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue {
                        color: vk::ClearColorValue {
                            float32: [0.0, 0.0, 0.0, 1.0],
                        },
                    })];
                let depth_att = vk::RenderingAttachmentInfo::default()
                    .image_view(depth_view)
                    .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue {
                        depth_stencil: vk::ClearDepthStencilValue {
                            depth: 1.0,
                            stencil: 0,
                        },
                    });
                let rendering_info = vk::RenderingInfo::default()
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: w,
                            height: h,
                        },
                    })
                    .layer_count(1)
                    .color_attachments(&color_att)
                    .depth_attachment(&depth_att);
                // SAFETY: valid barriers, rendering info, dynamic states, and pipeline `p1`.
                unsafe {
                    dev.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::TOP_OF_PIPE,
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                            | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[color_barrier, depth_barrier],
                    );
                    device.cmd_begin_rendering(cmd, &rendering_info);
                    dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, p1);
                    emit_common_dynamic(cmd, true, true);
                    dev.cmd_draw(cmd, 3, 1, 0, 0);
                    device.cmd_end_rendering(cmd);
                }
            })
            .expect("record dynamic rendering draw");
        device.flush_and_wait().expect("submit color draw");

        let (pixels, _) = device
            .download_pixels(color_img, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, w, h)
            .expect("download color pixels");
        for texel in pixels.chunks_exact(4) {
            assert_eq!(
                texel,
                [0, 255, 0, 255],
                "dynamic rendering formatless GPL + VIDS + EDS3 draw must output green"
            );
        }

        // Depth-only GPL pipeline (`!has_fragment`, `color_count == 0`) + real draw!
        let rp_depth_only = RenderPassKey {
            color_formats: [vk::Format::UNDEFINED; MAX_COLOR_ATTACHMENTS],
            color_count: 0,
            depth_stencil_format: vk::Format::D32_SFLOAT,
            samples: vk::SampleCountFlags::TYPE_1,
            clear_mask: 0,
            general_subpass_mask: 0,
        };
        let depth_stages = [(ShaderStage::Vertex, vert)];
        let depth_inputs = GraphicsPipelineCreateInputs {
            stages: &depth_stages,
            render_pass: vk::RenderPass::null(),
        };
        let depth_key = make_graphics_pipeline_key(
            2002,
            layout_entry.pipeline_layout,
            rp_depth_only,
            vk::PrimitiveTopology::TRIANGLE_LIST,
            false,
            1,
            Vec::new(),
            Vec::new(),
            &RasterizerState {
                negative_one_to_one: false,
                ..RasterizerState::default()
            },
            &DepthStencilState {
                depth_test: true,
                depth_write: true,
                depth_compare: vk::CompareOp::ALWAYS,
                ..DepthStencilState::default()
            },
            false,
            vk::LogicOp::COPY,
            false,
            false,
            blend_off,
            1,
        );
        let depth_pipe = device
            .pso_cache()
            .get_or_create_graphics(&device, depth_key, &depth_inputs)
            .expect("depth-only dynamic-rendering GPL pipeline");
        assert_ne!(depth_pipe, vk::Pipeline::null());

        device
            .record_batched(|cmd| {
                let dev = device.device();
                let depth_att = vk::RenderingAttachmentInfo::default()
                    .image_view(depth_view)
                    .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue {
                        depth_stencil: vk::ClearDepthStencilValue {
                            depth: 1.0,
                            stencil: 0,
                        },
                    });
                let rendering_info = vk::RenderingInfo::default()
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: w,
                            height: h,
                        },
                    })
                    .layer_count(1)
                    .depth_attachment(&depth_att);
                // SAFETY: `depth_img` is already in DEPTH_STENCIL_ATTACHMENT_OPTIMAL.
                unsafe {
                    device.cmd_begin_rendering(cmd, &rendering_info);
                    dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, depth_pipe);
                    emit_common_dynamic(cmd, false, false);
                    dev.cmd_draw(cmd, 3, 1, 0, 0);
                    device.cmd_end_rendering(cmd);
                }
            })
            .expect("record depth-only dynamic rendering draw");
        device.flush_and_wait().expect("submit depth-only draw");

        let depth_vals = device
            .download_depth(
                depth_img,
                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                w,
                h,
            )
            .expect("download depth");
        assert!(
            depth_vals.iter().all(|&d| d < 0.1),
            "depth-only dynamic-rendering draw must overwrite cleared 1.0 depth with triangle z=0.0"
        );

        device.evict_program_pipelines(2001);
        device.evict_program_pipelines(2002);
        device.flush_and_wait().expect("drain evictions");
        // SAFETY: GPU idle; destroying test resources.
        unsafe {
            device.device().destroy_image_view(color_view, None);
            device.device().destroy_image_view(depth_view, None);
        }
        device.destroy_image_alloc(color_img, color_alloc);
        device.destroy_image_alloc(depth_img, depth_alloc);
        device.destroy_shader_module(vert);
        device.destroy_shader_module(frag);
    }

    #[test]
    fn compute_pipeline_subgroup_fallback_retries_full_subgroups_then_unpinned() {
        use super::compile_compute_with_subgroup_fallback;

        // 1. Fails with `require_full_subgroups=true`, succeeds on retry with `false`.
        let mut attempts = Vec::new();
        let res = compile_compute_with_subgroup_fallback(101, Some(32), true, |sg, full| {
            attempts.push((sg, full));
            if full {
                Err(vk::Result::ERROR_UNKNOWN)
            } else {
                Ok(42u32)
            }
        });
        assert_eq!(res, Ok(42));
        assert_eq!(attempts, vec![(Some(32), true), (Some(32), false)]);

        // 2. Fails with both `Some(32)` attempts, succeeds on final `subgroup_size=None`.
        let mut attempts = Vec::new();
        let res = compile_compute_with_subgroup_fallback(102, Some(32), true, |sg, full| {
            attempts.push((sg, full));
            if sg.is_some() {
                Err(vk::Result::ERROR_UNKNOWN)
            } else {
                Ok(99u32)
            }
        });
        assert_eq!(res, Ok(99));
        assert_eq!(
            attempts,
            vec![(Some(32), true), (Some(32), false), (None, false)]
        );

        // 3. When `require_full_subgroups` starts `false`, skips straight to `None`.
        let mut attempts = Vec::new();
        let res = compile_compute_with_subgroup_fallback(103, Some(32), false, |sg, full| {
            attempts.push((sg, full));
            if sg.is_some() {
                Err(vk::Result::ERROR_UNKNOWN)
            } else {
                Ok(7u32)
            }
        });
        assert_eq!(res, Ok(7));
        assert_eq!(attempts, vec![(Some(32), false), (None, false)]);

        // 4. When `subgroup_size` is already `None`, does not retry.
        let mut attempts = Vec::new();
        let res: Result<u32, vk::Result> =
            compile_compute_with_subgroup_fallback(104, None, false, |sg, full| {
                attempts.push((sg, full));
                Err(vk::Result::ERROR_INITIALIZATION_FAILED)
            });
        assert_eq!(res, Err(vk::Result::ERROR_INITIALIZATION_FAILED));
        assert_eq!(attempts, vec![(None, false)]);
    }

    #[test]
    fn failed_compute_caches_failed_keys_and_clears_on_evict_program() {
        use super::is_device_lost_error;
        use ash::vk::Handle as _;

        let store = Mutex::new(PipelineCacheStore::default());
        let mut store = PsoCacheGuard::lock(&store);
        let key_a = ComputePipelineKey {
            program_id: 7001,
            pipeline_layout: vk::PipelineLayout::from_raw(0x1111),
        };
        let key_b = ComputePipelineKey {
            program_id: 7002,
            pipeline_layout: vk::PipelineLayout::from_raw(0x2222),
        };

        assert!(!store.contains_failed_compute(key_a));
        assert!(!store.contains_failed_compute(key_b));

        store.failed_compute.insert(key_a);
        store.failed_compute.insert(key_b);
        assert!(store.contains_failed_compute(key_a));
        assert!(store.contains_failed_compute(key_b));

        // Evicting program 7001 removes only its failed key and leaves 7002 cached.
        let retired = store.evict_program(7001);
        assert_eq!(retired.len(), 0);
        assert!(!store.contains_failed_compute(key_a));
        assert!(store.contains_failed_compute(key_b));
        drop(store);

        // Device-lost errors (direct or wrapped in `Step`) must still propagate.
        assert!(is_device_lost_error(&VulkanError::Vk(
            vk::Result::ERROR_DEVICE_LOST
        )));
        assert!(is_device_lost_error(&VulkanError::Step {
            step: "create cached compute pipeline".into(),
            source: Box::new(VulkanError::Vk(vk::Result::ERROR_DEVICE_LOST)),
        }));
        assert!(!is_device_lost_error(&VulkanError::Vk(
            vk::Result::ERROR_INITIALIZATION_FAILED
        )));
    }

    /// Much longer than anything in these tests takes, unless it is stuck.
    const STUCK: Duration = Duration::from_secs(20);

    /// Lock `store` like `VulkanDevice::pso_cache`, unless it is locked while something
    /// compiles.
    fn lock_store(store: &Mutex<PipelineCacheStore>) -> PsoCacheGuard<'_> {
        PsoCacheGuard {
            guard: store.try_lock_for(STUCK).expect("the store stays locked"),
        }
    }

    fn compute_key(program_id: u64) -> ComputePipelineKey {
        ComputePipelineKey {
            program_id,
            pipeline_layout: vk::PipelineLayout::null(),
        }
    }

    fn fake_pipeline(raw: u64) -> vk::Pipeline {
        ash::vk::Handle::from_raw(raw)
    }

    /// `PsoCacheGuard::get_or_create_compute` with `compile` instead of the driver.
    fn get_or_compile(
        store: &Mutex<PipelineCacheStore>,
        key: ComputePipelineKey,
        compile: impl FnOnce() -> Result<vk::Pipeline, VulkanError>,
    ) -> Result<vk::Pipeline, VulkanError> {
        let mut cache = lock_store(store);
        let in_flight = Arc::clone(&cache.compute_in_flight);
        cache.single_flight(
            &in_flight,
            &key,
            |cache| cache.get_compute(key),
            |cache| {
                let pipeline = cache.unlocked(compile)?;
                let store = &mut *cache.guard;
                Ok(keep_first(
                    &mut store.compute,
                    key,
                    pipeline,
                    &mut store.retired_replaced,
                ))
            },
        )
    }

    /// Wait until `count` threads wait for the one that compiles `key`.
    fn wait_for_waiters(store: &Mutex<PipelineCacheStore>, key: ComputePipelineKey, count: usize) {
        let in_flight = Arc::clone(&lock_store(store).compute_in_flight);
        let deadline = Instant::now() + STUCK;
        loop {
            let slots = in_flight.slots.lock();
            let slot = slots.get(&key).expect("nobody compiles it");
            // The map and the thread that compiles have it too.
            if Arc::strong_count(slot) == count + 2 {
                return;
            }
            drop(slots);
            assert!(Instant::now() < deadline, "nobody waits");
            std::thread::yield_now();
        }
    }

    #[test]
    fn a_slow_compile_does_not_block_other_keys() {
        let store = Mutex::new(PipelineCacheStore::default());
        let (started_tx, started) = mpsc::channel();
        let (finish, finish_rx) = mpsc::channel::<()>();
        std::thread::scope(|scope| {
            let slow = scope.spawn(|| {
                get_or_compile(&store, compute_key(1), move || {
                    started_tx.send(()).unwrap();
                    finish_rx.recv_timeout(STUCK).expect("never finished");
                    Ok(fake_pipeline(0xa))
                })
            });
            started.recv_timeout(STUCK).expect("never started");

            // Key 1 is still compiling during all of this.
            assert_eq!(lock_store(&store).get_compute(compute_key(1)), None);
            let other = get_or_compile(&store, compute_key(2), || Ok(fake_pipeline(0xb)));
            assert_eq!(other.unwrap(), fake_pipeline(0xb));
            let cached = get_or_compile(&store, compute_key(2), || panic!("compiled twice"));
            assert_eq!(cached.unwrap(), fake_pipeline(0xb));
            let duplicate =
                lock_store(&store).insert_prewarmed_compute(compute_key(3), fake_pipeline(0xc));
            assert_eq!(duplicate, None);
            assert!(!slow.is_finished());

            finish.send(()).unwrap();
            assert_eq!(slow.join().unwrap().unwrap(), fake_pipeline(0xa));
        });
        let store = lock_store(&store);
        assert_eq!(store.compute_count(), 3);
        assert_eq!(store.get_compute(compute_key(1)), Some(fake_pipeline(0xa)));
        assert!(store.compute_in_flight.slots.lock().is_empty());
    }

    #[test]
    fn concurrent_requests_for_a_key_compile_it_once() {
        const WAITERS: usize = 4;

        let store = Mutex::new(PipelineCacheStore::default());
        let key = compute_key(1);
        let compiles = AtomicU64::new(0);
        let (started_tx, started) = mpsc::channel();
        let (finish, finish_rx) = mpsc::channel::<()>();
        std::thread::scope(|scope| {
            let compiles = &compiles;
            let store = &store;
            let owner = scope.spawn(move || {
                get_or_compile(store, key, || {
                    compiles.fetch_add(1, Ordering::Relaxed);
                    started_tx.send(()).unwrap();
                    finish_rx.recv_timeout(STUCK).expect("never finished");
                    Ok(fake_pipeline(0xa))
                })
            });
            started.recv_timeout(STUCK).expect("never started");
            let waiters = [(); WAITERS].map(|()| {
                scope.spawn(move || {
                    get_or_compile(store, key, || {
                        compiles.fetch_add(1, Ordering::Relaxed);
                        Ok(fake_pipeline(0xbad))
                    })
                })
            });
            wait_for_waiters(store, key, WAITERS);
            finish.send(()).unwrap();
            assert_eq!(owner.join().unwrap().unwrap(), fake_pipeline(0xa));
            for waiter in waiters {
                assert_eq!(waiter.join().unwrap().unwrap(), fake_pipeline(0xa));
            }
        });
        assert_eq!(compiles.load(Ordering::Relaxed), 1);
        assert!(lock_store(&store).drain_retired().is_empty());
        assert!(lock_store(&store).compute_in_flight.slots.lock().is_empty());
    }

    #[test]
    fn a_failed_or_panicked_compile_is_left_to_the_next_one_who_waits() {
        for panics in [false, true] {
            let store = Mutex::new(PipelineCacheStore::default());
            let key = compute_key(1);
            let (started_tx, started) = mpsc::channel();
            let (finish, finish_rx) = mpsc::channel::<()>();
            std::thread::scope(|scope| {
                let store = &store;
                let owner = scope.spawn(move || {
                    get_or_compile(store, key, || {
                        started_tx.send(()).unwrap();
                        finish_rx.recv_timeout(STUCK).expect("never finished");
                        assert!(!panics, "the driver panics, as this test expects");
                        Err(VulkanError::Vk(vk::Result::ERROR_OUT_OF_HOST_MEMORY))
                    })
                });
                started.recv_timeout(STUCK).expect("never started");
                let waiter =
                    scope.spawn(move || get_or_compile(store, key, || Ok(fake_pipeline(0xb))));
                wait_for_waiters(store, key, 1);
                finish.send(()).unwrap();
                match owner.join() {
                    Ok(result) => assert!(!panics && result.is_err()),
                    Err(_) => assert!(panics),
                }
                assert_eq!(waiter.join().unwrap().unwrap(), fake_pipeline(0xb));
            });
            assert!(lock_store(&store).compute_in_flight.slots.lock().is_empty());
        }
    }

    #[test]
    fn eviction_waits_for_compiles_without_locking_the_store() {
        let store = Mutex::new(PipelineCacheStore::default());
        let lto_guard = Arc::clone(&lock_store(&store).lto_guard);
        let (started_tx, started) = mpsc::channel();
        let (finish, finish_rx) = mpsc::channel::<()>();
        std::thread::scope(|scope| {
            let slow = scope.spawn(|| {
                get_or_compile(&store, compute_key(1), move || {
                    started_tx.send(()).unwrap();
                    finish_rx.recv_timeout(STUCK).expect("never finished");
                    Ok(fake_pipeline(0xa))
                })
            });
            started.recv_timeout(STUCK).expect("never started");
            let evict = scope.spawn(|| lock_store(&store).evict_program(1));
            // Nobody gets this the normal way anymore once the eviction waits for it.
            let deadline = Instant::now() + STUCK;
            while lto_guard.try_read().is_some() {
                assert!(Instant::now() < deadline, "the eviction does not wait");
                std::thread::yield_now();
            }
            // Even new compiles still get through, which the slow one may depend on.
            let other = get_or_compile(&store, compute_key(2), || Ok(fake_pipeline(0xb)));
            assert_eq!(other.unwrap(), fake_pipeline(0xb));
            assert!(!evict.is_finished());

            finish.send(()).unwrap();
            assert_eq!(slow.join().unwrap().unwrap(), fake_pipeline(0xa));
            // The result of the slow one is not left behind.
            let retired = evict.join().unwrap();
            assert!(
                matches!(
                    retired[..],
                    [crate::cb_pool::DeferredResource::Pipeline(pipe)] if pipe == fake_pipeline(0xa)
                ),
                "{} retired",
                retired.len()
            );
        });
        let store = lock_store(&store);
        assert_eq!(store.get_compute(compute_key(1)), None);
        assert_eq!(store.get_compute(compute_key(2)), Some(fake_pipeline(0xb)));
    }

    #[test]
    fn a_duplicate_is_retired_instead_of_the_pipeline_in_use() {
        let mut pipelines = std::collections::HashMap::new();
        let mut retired = Vec::new();
        for (new, expected_retired) in [(0xa, 0), (0xb, 1), (0xa, 1)] {
            let kept = keep_first(&mut pipelines, 1u32, fake_pipeline(new), &mut retired);
            assert_eq!(kept, fake_pipeline(0xa));
            assert_eq!(retired.len(), expected_retired);
        }
    }

    #[test]
    fn foreground_links_go_before_background_libraries() {
        let foreground = ForegroundCompiles::default();
        let gpl_lock = Mutex::new(());
        let lto_guard = RwLock::new(());
        let destroyed = AtomicBool::new(false);
        let order = Mutex::new(Vec::new());
        std::thread::scope(|scope| {
            let (foreground, gpl_lock, lto_guard) = (&foreground, &gpl_lock, &lto_guard);
            let (destroyed, order) = (&destroyed, &order);
            let compiling = gpl_lock.lock();
            // All of them are waiting for the lock before anyone in the foreground is.
            let (locking_tx, locking) = mpsc::channel();
            let background = [(); 3].map(|()| {
                let locking_tx = locking_tx.clone();
                scope.spawn(move || {
                    let turn = background_library_turn(
                        || {
                            let _ = locking_tx.send(());
                            Some(gpl_lock.lock())
                        },
                        foreground,
                        lto_guard,
                        destroyed,
                    );
                    order.lock().push("background");
                    drop(turn);
                })
            });
            for _ in &background {
                locking.recv_timeout(STUCK).expect("never locks");
            }
            let waiting = foreground.begin_gpl();
            assert!(foreground.is_busy(), "prewarmers must pause too");
            drop(compiling);
            // The render thread links several pipelines, and looks things up in between.
            for _ in 0..3 {
                let turn = gpl_lock.try_lock_for(STUCK).expect("never gets its turn");
                order.lock().push("foreground");
                drop(turn);
                std::thread::sleep(Duration::from_millis(5));
            }
            assert_eq!(*order.lock(), ["foreground"; 3]);
            drop(waiting);
            assert!(!foreground.is_busy(), "linking has no cooldown");
            for thread in background {
                thread.join().unwrap();
            }
        });
        assert_eq!(order.lock()[3..], ["background"; 3]);
    }

    #[test]
    fn background_libraries_do_not_wait_for_an_eviction_during_their_turn() {
        let foreground = ForegroundCompiles::default();
        let gpl_lock = Mutex::new(());
        let lto_guard = RwLock::new(());
        let destroyed = AtomicBool::new(false);
        std::thread::scope(|scope| {
            // The render thread compiles something, and an eviction waits for that.
            let compiling = lto_guard.read_recursive();
            let evict = scope.spawn(|| drop(lto_guard.write()));
            let deadline = Instant::now() + STUCK;
            while lto_guard.try_read().is_some() {
                assert!(Instant::now() < deadline, "the eviction does not wait");
                std::thread::yield_now();
            }
            let (locking_tx, locking) = mpsc::channel();
            let (foreground, gpl_lock, lto_guard) = (&foreground, &gpl_lock, &lto_guard);
            let destroyed = &destroyed;
            let background = scope.spawn(move || {
                let turn = background_library_turn(
                    || {
                        let turn = gpl_lock.lock();
                        let _ = locking_tx.send(());
                        Some(turn)
                    },
                    foreground,
                    lto_guard,
                    destroyed,
                );
                drop(turn);
            });
            locking.recv_timeout(STUCK).expect("never locks");
            // Now the render thread needs its turn too.
            let turn = gpl_lock.try_lock_for(STUCK).expect("deadlock");
            drop(turn);
            assert!(!background.is_finished());
            drop(compiling);
            evict.join().unwrap();
            background.join().unwrap();
        });
    }

    #[test]
    fn shutdown_ends_waiting_for_the_foreground() {
        let foreground = ForegroundCompiles::default();
        let _waiting = foreground.begin_gpl();
        let lto_guard = RwLock::new(());
        let destroyed = AtomicBool::new(true);
        let (turn, _read) =
            background_library_turn(|| Some(()), &foreground, &lto_guard, &destroyed);
        assert!(turn.is_some());
        // Nobody takes turns on this device, so there is nothing to wait for.
        let destroyed = AtomicBool::new(false);
        let (turn, _read) =
            background_library_turn(|| None::<()>, &foreground, &lto_guard, &destroyed);
        assert!(turn.is_none());
    }

    #[test]
    fn threads_of_a_device_share_the_pipelines_they_compile() {
        const THREADS: usize = 4;

        let Ok(device) = VulkanDevice::new() else {
            return;
        };
        let vert = device.create_shader_module(FXAA_VERT_SPV).unwrap();
        let frag = device.create_shader_module(PRESENT_BLIT_FRAG_SPV).unwrap();
        let layout_entry = device
            .layout_cache()
            .get_or_create(
                device.device(),
                PipelineLayoutKey { sets: vec![vec![]] },
                false,
                false,
                false,
                0,
                crate::pipeline_cache::NonUabDescriptorLimits::CONSERVATIVE,
            )
            .unwrap();
        let rp_key = RenderPassKey::single(
            vk::Format::R8G8B8A8_UNORM,
            vk::Format::UNDEFINED,
            vk::SampleCountFlags::TYPE_1,
        );
        let rp = device
            .rp_cache()
            .get_or_create_render_pass(device.device(), rp_key)
            .unwrap();
        let stages = [(ShaderStage::Vertex, vert), (ShaderStage::Fragment, frag)];
        let inputs = GraphicsPipelineCreateInputs {
            stages: &stages,
            render_pass: rp,
        };
        let key = |blend_enable| {
            let mut blends = [ColorBlendAttachmentKey::from_blend(&BlendState::default());
                MAX_COLOR_ATTACHMENTS];
            blends[0].enable = blend_enable;
            make_graphics_pipeline_key(
                43,
                layout_entry.pipeline_layout,
                rp_key,
                vk::PrimitiveTopology::TRIANGLE_LIST,
                false,
                1,
                Vec::new(),
                Vec::new(),
                &RasterizerState::default(),
                &DepthStencilState::default(),
                false,
                vk::LogicOp::COPY,
                false,
                false,
                blends,
                1,
            )
        };
        let start = std::sync::Barrier::new(THREADS);
        // Both pipelines use the same shader libraries, which is where the threads collide.
        let pipelines: Vec<[vk::Pipeline; 2]> = std::thread::scope(|scope| {
            let threads: Vec<_> = (0..THREADS)
                .map(|thread| {
                    let (device, inputs, start, key) = (&device, &inputs, &start, &key);
                    scope.spawn(move || {
                        start.wait();
                        let get = |blend_enable| {
                            device
                                .pso_cache()
                                .get_or_create_graphics(device, key(blend_enable), inputs)
                                .expect("pipeline")
                        };
                        if thread % 2 == 0 {
                            let off = get(false);
                            [off, get(true)]
                        } else {
                            let on = get(true);
                            [get(false), on]
                        }
                    })
                })
                .collect();
            threads.into_iter().map(|t| t.join().unwrap()).collect()
        });
        assert!(pipelines.iter().all(|found| *found == pipelines[0]));
        assert_ne!(pipelines[0][0], pipelines[0][1]);
        assert_eq!(device.pso_cache().graphics_count(), 2);
        assert_eq!(device.pipeline_stats().0, 2, "each was compiled once");
        let retired = device.pso_cache().evict_program(43);
        for res in retired {
            device.recorder().defer_drop(&device, res, 0);
        }
        device.destroy_shader_module(vert);
        device.destroy_shader_module(frag);
    }
}
