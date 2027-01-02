// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A Vulkan shader program (`vk::ShaderModule`s compiled from SPIR-V).
//!
//! Each program carries a monotonic id and optional cached multi-set
//! [`PipelineLayoutEntry`] derived from [`ShaderInfo::resource_layout`].
//! Mirrors C# `Ryujinx.Graphics.Vulkan.ShaderCollection`.

use std::collections::{HashMap, HashSet};
use std::hash::{DefaultHasher, Hash as _, Hasher as _};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use ash::vk;
use ryujinx_graphics_gal::{
    DepthMode, Program, ProgramLinkStatus, ShaderInfo, ShaderSource, ShaderStage,
};

use crate::VulkanError;
use crate::cb_pool::DeferredResource;
use crate::compute_prewarm::ComputeJob;
use crate::device::VulkanDevice;
use crate::graphics_prewarm::GraphicsGplJob;
use crate::pipeline::{
    STAGE_BIT_COMPUTE, STAGE_BIT_FRAGMENT, STAGE_BIT_GEOMETRY, STAGE_BIT_TCS, STAGE_BIT_TES,
    STAGE_BIT_VERTEX,
};
use crate::pipeline_cache::{
    ComputePipelineKey, PipelineLayoutEntry, PipelineLayoutKey, compute_require_full_subgroups,
    parse_spirv_compute_local_size,
};

/// Global monotonic id generator for [`VulkanProgram`] (prevents pipeline-cache
/// collisions if the driver reuses `VkShaderModule` handles after drop).
static NEXT_PROGRAM_ID: AtomicU64 = AtomicU64::new(1);

/// Maximum set-0 UBO binding index tracked for tight static-access clamping.
pub(crate) const MAX_TRACKED_UBO_BINDINGS: usize = 128;

/// LZ4-compressed per-stage SPIR-V bundle (`serialize_program_binary` payload).
///
/// Cuts steady-state host RAM for warm shader caches by ~3-4x while answering
/// stage-presence queries via `stage_mask` without decompressing.
#[derive(Clone, Default)]
pub(crate) struct CompressedSpirv {
    lz4: Arc<[u8]>,
    stage_mask: u8,
}

impl CompressedSpirv {
    /// Compress `stages` into an immutable shared LZ4 payload.
    #[must_use]
    pub(crate) fn from_stages(stages: &[(ShaderStage, Vec<u8>)]) -> Self {
        if stages.is_empty() {
            return Self::default();
        }
        let mut stage_mask = 0u8;
        for (stage, _) in stages {
            stage_mask |= 1u8 << stage_to_u8(*stage);
        }
        let raw = serialize_program_binary(stages);
        let compressed = lz4_flex::compress_prepend_size(&raw);
        Self {
            lz4: Arc::from(compressed.into_boxed_slice()),
            stage_mask,
        }
    }

    /// Empty compressed SPIR-V bundle.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn empty() -> Self {
        Self::default()
    }

    /// Whether `stage` is present in this bundle (O(1), no decompression).
    #[must_use]
    pub(crate) const fn has_stage(&self, stage: ShaderStage) -> bool {
        (self.stage_mask & (1u8 << stage_to_u8(stage))) != 0
    }

    /// Number of distinct stages encoded in `stage_mask`.
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn stage_count(&self) -> usize {
        self.stage_mask.count_ones() as usize
    }

    /// Compressed payload length in bytes (for diagnostics and tests).
    #[cfg(test)]
    #[must_use]
    pub(crate) fn compressed_len(&self) -> usize {
        self.lz4.len()
    }

    /// Decompress back into the serialized `serialize_program_binary` wire blob.
    #[must_use]
    pub(crate) fn decompress_binary(&self) -> Vec<u8> {
        if self.lz4.is_empty() {
            return Vec::new();
        }
        lz4_flex::decompress_size_prepended(&self.lz4).unwrap_or_default()
    }

    /// Decompress back into per-stage `(ShaderStage, Vec<u8>)` SPIR-V blobs.
    #[must_use]
    pub(crate) fn decompress_stages(&self) -> Vec<(ShaderStage, Vec<u8>)> {
        let blob = self.decompress_binary();
        deserialize_program_binary(&blob)
            .into_iter()
            .filter_map(|s| s.binary_code.map(|b| (s.stage, b)))
            .collect()
    }
}

/// A compiled shader program containing one `vk::ShaderModule` per stage.
///
/// Modules are materialized lazily on first bind so large warm disk shader
/// caches do not commit multi-GiB driver IR heaps for shaders unused in the
/// current scene.
#[allow(clippy::struct_excessive_bools)]
pub struct VulkanProgram {
    id: u64,
    device: Arc<VulkanDevice>,
    modules: OnceLock<Vec<(ShaderStage, vk::ShaderModule)>>,
    /// Pre-built multi-set pipeline layout from `ShaderInfo::resource_layout`,
    /// or `None` when created without an explicit resource layout (unit tests
    /// using set-0 embedded SPIR-V).
    layout_entry: Option<Arc<PipelineLayoutEntry>>,
    /// Tight per-binding maximum byte size accessed in set 0 for single-array
    /// `Block`-decorated constant buffers (`0` or `>= 65536` means unbounded).
    ubo_used_sizes: Arc<[u32; MAX_TRACKED_UBO_BINDINGS]>,
    /// Hash of `ubo_used_sizes`, so that switching programs need not compare them.
    ubo_used_sizes_hash: u64,
    /// True if any stage declares `OpCapability PhysicalStorageBufferAddresses`
    /// (`5347`), meaning draws/dispatches with this program can dereference raw
    /// `VkDeviceAddress` pointers without explicit descriptor-set bindings.
    uses_bda: bool,
    /// True if any stage may write through such a pointer, which no descriptor or
    /// buffer binding reveals.
    writes_bda: bool,
    /// Per-workgroup byte stride if any compute stage accesses
    /// `SupportBuffer::shared_mem_scratch_addr` (member 9 of Set 0 Binding 0).
    shared_mem_scratch_stride_bytes: u64,
    /// True if any stage declares SPIR-V subgroup capabilities (`GroupNonUniform*`)
    /// or `Subgroup*` built-ins, requiring compute `required_subgroup_size = 32`
    /// on variable-width subgroup architectures (e.g. Intel Xe-LP).
    uses_subgroups: bool,
    /// True if any stage uses the `ViewportIndex` / `ViewportMaskNV` built-ins.
    /// Otherwise every primitive uses viewport 0 and the rest need no state.
    uses_viewport_index: bool,
    /// Bit `n` set when the vertex stage reads input location `n` (all bits set
    /// when unknown). The guest always programs all 16 attributes, most of them
    /// stale leftovers that must not multiply pipelines or vertex bindings.
    vertex_input_mask: u64,
    /// Parsed static compute `OpExecutionMode LocalSize (x, y, z)`, if this
    /// program contains a compute stage with a static workgroup size.
    compute_local_size: Option<(u32, u32, u32)>,
    /// Whether the first draw is expected to use a clip-space depth range of -1 to 1. Part
    /// of the pre-rasterization library where that is not dynamic state.
    default_negative_one_to_one: bool,
    /// Whether the first draw is expected to discard everything before rasterization.
    default_rasterizer_discard: bool,
    /// True if any stage declares `OpCapability TransformFeedback`.
    uses_transform_feedback: bool,
    /// True if at least one valid SPIR-V stage was provided at creation.
    has_stages: bool,
    /// Precomputed bitmask of stages present in this program (`STAGE_BIT_*`).
    stage_mask: u8,
    /// LZ4-compressed per-stage SPIR-V retained until `modules()` materializes
    /// the driver `VkShaderModule`s (dropped on first `modules()` call unless
    /// `pre_compile_dump_enabled()`).
    spirv: parking_lot::Mutex<Option<CompressedSpirv>>,
}

/// Whether draws with the pipeline state in `info` use a clip-space depth range of -1 to 1,
/// which is also what the guest starts with.
fn default_negative_one_to_one(info: Option<&ShaderInfo>) -> bool {
    info.and_then(|i| i.pipeline_state.as_ref())
        .is_none_or(|ps| ps.depth_mode == DepthMode::MinusOneToOne)
}

/// Whether draws with the pipeline state in `info` discard everything before rasterization.
fn default_rasterizer_discard(info: Option<&ShaderInfo>) -> bool {
    info.and_then(|i| i.pipeline_state.as_ref())
        .is_some_and(|ps| ps.rasterizer_discard)
}

/// Whether programs without a fragment stage are prewarmed. NVIDIA's Vulkan driver
/// (`620.85.02`, GTX 1650) crashes (`SIGSEGV`) when prewarming certain depth-only GPL
/// libraries (e.g. `s2_yoshi`), so depth-only prewarm defaults to off on drivers that
/// serialize GPL unless `RYUJINX_VK_PREWARM_DEPTH_ONLY=1` forces it on.
fn prewarms_depth_only(serialize_gpl: bool) -> bool {
    static OVERRIDE: OnceLock<Option<bool>> = OnceLock::new();
    let requested = *OVERRIDE.get_or_init(|| {
        match std::env::var_os("RYUJINX_VK_PREWARM_DEPTH_ONLY")
            .as_deref()
            .and_then(std::ffi::OsStr::to_str)
        {
            Some("1" | "true") => Some(true),
            Some("0" | "false") => Some(false),
            _ => None,
        }
    });
    requested.unwrap_or(!serialize_gpl)
}

/// Stable on-disk ordinal for a shader stage.
const fn stage_to_u8(stage: ShaderStage) -> u8 {
    match stage {
        ShaderStage::Compute => 0,
        ShaderStage::Vertex => 1,
        ShaderStage::TessellationControl => 2,
        ShaderStage::TessellationEvaluation => 3,
        ShaderStage::Geometry => 4,
        ShaderStage::Fragment => 5,
    }
}

/// Inverse of [`stage_to_u8`]; `None` for an unknown ordinal.
const fn stage_from_u8(value: u8) -> Option<ShaderStage> {
    match value {
        0 => Some(ShaderStage::Compute),
        1 => Some(ShaderStage::Vertex),
        2 => Some(ShaderStage::TessellationControl),
        3 => Some(ShaderStage::TessellationEvaluation),
        4 => Some(ShaderStage::Geometry),
        5 => Some(ShaderStage::Fragment),
        _ => None,
    }
}

/// Serialize per-stage SPIR-V into the opaque blob consumed by
/// `VulkanRenderer::load_program_binary`.
#[must_use]
pub(crate) fn serialize_program_binary(stages: &[(ShaderStage, Vec<u8>)]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&u32::try_from(stages.len()).unwrap_or(0).to_le_bytes());
    for (stage, bytes) in stages {
        out.push(stage_to_u8(*stage));
        out.extend_from_slice(&u32::try_from(bytes.len()).unwrap_or(0).to_le_bytes());
        out.extend_from_slice(bytes);
    }
    out
}

/// Parse a blob produced by [`serialize_program_binary`] back into shader
/// sources.
#[must_use]
pub(crate) fn deserialize_program_binary(blob: &[u8]) -> Vec<ShaderSource> {
    let read_u32 = |pos: usize| -> Option<u32> {
        blob.get(pos..pos.checked_add(4)?)
            .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    };
    let mut sources = Vec::new();
    let Some(count) = read_u32(0) else {
        return sources;
    };
    let mut pos = 4usize;
    for _ in 0..count {
        let Some(&stage_byte) = blob.get(pos) else {
            return sources;
        };
        let Some(stage) = stage_from_u8(stage_byte) else {
            return sources;
        };
        pos += 1;
        let Some(len) = read_u32(pos).and_then(|l| usize::try_from(l).ok()) else {
            return sources;
        };
        pos += 4;
        let Some(end) = pos.checked_add(len) else {
            return sources;
        };
        let Some(bytes) = blob.get(pos..end) else {
            return sources;
        };
        pos = end;
        sources.push(ShaderSource {
            code: None,
            binary_code: Some(bytes.to_vec()),
            stage,
            language: ryujinx_graphics_gal::TargetLanguage::Spirv,
        });
    }
    sources
}

/// Scan SPIR-V capability declarations for `PhysicalStorageBufferAddresses` (`5347`).
const fn spirv_uses_bda(words: &[u32]) -> bool {
    spirv_has_capability(words, 5347)
}

/// Scan SPIR-V capability declarations for `TransformFeedback` (`53`).
const fn spirv_uses_transform_feedback(words: &[u32]) -> bool {
    spirv_has_capability(words, 53)
}

/// Whether SPIR-V code declares `capability`.
const fn spirv_has_capability(words: &[u32], capability: u32) -> bool {
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return false;
    }
    let mut pos = 5usize;
    while pos < words.len() {
        let header = words[pos];
        let wc = (header >> 16) as usize;
        let op = header & 0xFFFF;
        if wc == 0 || pos + wc > words.len() {
            break;
        }
        // OpCapability (17): capabilities appear before OpMemoryModel (14) / OpEntryPoint (15).
        if op == 17 && wc >= 2 && words[pos + 1] == capability {
            return true;
        }
        if op == 15 || op == 54 {
            break;
        }
        pos += wc;
    }
    false
}

/// Whether SPIR-V code may store, copy, or run atomics through a
/// `PhysicalStorageBuffer` pointer. Malformed modules count as writing.
fn spirv_writes_bda(words: &[u32]) -> bool {
    const PHYSICAL_STORAGE_BUFFER: u32 = 5349;
    let mut pointer_types: HashSet<u32> = HashSet::new();
    let mut pointers: HashSet<u32> = HashSet::new();
    let mut in_functions = false;
    let mut pos = 5usize;
    while pos < words.len() {
        let header = words[pos];
        let wc = (header >> 16) as usize;
        let op = header & 0xFFFF;
        if wc == 0 || pos + wc > words.len() {
            return true;
        }
        let inst = &words[pos..pos + wc];
        match op {
            // OpTypePointer: [hdr, result_id, storage_class, pointee]
            32 if wc >= 4 && inst[2] == PHYSICAL_STORAGE_BUFFER => {
                pointer_types.insert(inst[1]);
            }
            54 => in_functions = true,
            // OpStore / OpCopyMemory / OpCopyMemorySized / OpAtomicStore:
            // [hdr, pointer, ...]
            62..=64 | 228 if wc >= 2 && pointers.contains(&inst[1]) => return true,
            // Read-modify-write atomics on integers and floats:
            // [hdr, result_type, result_id, pointer, ...]
            229..=242 | 5614 | 5615 | 6035 if wc >= 4 && pointers.contains(&inst[3]) => {
                return true;
            }
            // Anything else producing such a pointer: [hdr, result_type, result_id, ...]
            _ if in_functions && wc >= 3 && pointer_types.contains(&inst[1]) => {
                pointers.insert(inst[2]);
            }
            _ => {}
        }
        pos += wc;
    }
    false
}

/// Scan a BDA-enabled compute SPIR-V module for accesses to
/// `SupportBuffer::shared_mem_scratch_addr` (Set 0 Binding 0, struct member 9),
/// returning the per-workgroup byte stride emitted by `emit_shared_mem_bda_base`
/// (or `1` as a non-zero sentinel if the stride constant is not recognized, and
/// `0` when the shader does not access `shared_mem_scratch_addr`).
fn spirv_shared_mem_scratch_stride(words: &[u32]) -> u64 {
    const OP_TYPE_INT: u32 = 21;
    const OP_CONSTANT: u32 = 43;
    const OP_FUNCTION: u32 = 54;
    const OP_ACCESS_CHAIN: u32 = 65;
    const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
    const OP_DECORATE: u32 = 71;
    const OP_IMUL: u32 = 132;
    const DECORATION_BINDING: u32 = 33;
    const DECORATION_DESCRIPTOR_SET: u32 = 34;
    const SHARED_MEM_SCRATCH_FIELD: u32 = 9;

    if words.len() < 5 || words[0] != 0x0723_0203 {
        return 0;
    }
    let mut set0_ids: HashSet<u32> = HashSet::new();
    let mut bind0_ids: HashSet<u32> = HashSet::new();
    let mut int32_types: HashSet<u32> = HashSet::new();
    let mut int64_types: HashSet<u32> = HashSet::new();
    let mut const9_ids: HashSet<u32> = HashSet::new();
    let mut u64_consts: HashMap<u32, u64> = HashMap::new();
    let mut uses_scratch = false;
    let mut detected_stride: u64 = 0;
    let mut insts_since_scratch_load: u32 = u32::MAX;
    let mut in_functions = false;

    let mut pos = 5usize;
    while pos < words.len() {
        let header = words[pos];
        let wc = (header >> 16) as usize;
        let op = header & 0xFFFF;
        if wc == 0 || pos + wc > words.len() {
            break;
        }
        let inst = &words[pos..pos + wc];
        match op {
            OP_DECORATE if wc >= 4 => {
                let target = inst[1];
                let deco = inst[2];
                let val = inst[3];
                if deco == DECORATION_DESCRIPTOR_SET && val == 0 {
                    set0_ids.insert(target);
                } else if deco == DECORATION_BINDING && val == 0 {
                    bind0_ids.insert(target);
                }
            }
            OP_TYPE_INT if wc >= 4 => {
                if inst[2] == 32 {
                    int32_types.insert(inst[1]);
                } else if inst[2] == 64 {
                    int64_types.insert(inst[1]);
                }
            }
            OP_CONSTANT if wc >= 4 => {
                let ty = inst[1];
                let id = inst[2];
                if int32_types.contains(&ty) && inst[3] == SHARED_MEM_SCRATCH_FIELD {
                    const9_ids.insert(id);
                } else if wc >= 5 && int64_types.contains(&ty) {
                    let val = u64::from(inst[3]) | (u64::from(inst[4]) << 32);
                    u64_consts.insert(id, val);
                }
            }
            OP_FUNCTION => {
                in_functions = true;
                insts_since_scratch_load = u32::MAX;
            }
            OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN
                if in_functions
                    && wc >= 5
                    && set0_ids.contains(&inst[3])
                    && bind0_ids.contains(&inst[3])
                    && const9_ids.contains(&inst[4]) =>
            {
                uses_scratch = true;
                insts_since_scratch_load = 0;
            }
            OP_IMUL if in_functions && insts_since_scratch_load <= 40 && wc >= 5 => {
                for &operand in &inst[3..5] {
                    if let Some(&val) = u64_consts.get(&operand)
                        && (16..=256 * 1024).contains(&val)
                        && val % 16 == 0
                    {
                        detected_stride = detected_stride.max(val);
                    }
                }
            }
            _ => {}
        }
        if in_functions && insts_since_scratch_load < u32::MAX {
            insts_since_scratch_load = insts_since_scratch_load.saturating_add(1);
        }
        pos += wc;
    }

    if !uses_scratch {
        0
    } else if detected_stride > 0 {
        detected_stride
    } else {
        1
    }
}

/// Scan SPIR-V capability and decoration headers for subgroup capabilities
/// (`GroupNonUniform*`, `SubgroupBallotKHR`, `SubgroupVoteKHR`) or `BuiltIn`
/// subgroup decorations (`SubgroupSize`, `SubgroupLocalInvocationId`, masks).
///
/// Compute shaders that do NOT use any subgroup operations or built-ins are
/// invariant to subgroup width, allowing variable-SIMD drivers (e.g. Intel Xe)
/// to compile native SIMD16/SIMD8 without forced SIMD32 register spilling.
const fn spirv_uses_subgroups(words: &[u32]) -> bool {
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return false;
    }
    let mut pos = 5usize;
    while pos < words.len() {
        let header = words[pos];
        let wc = (header >> 16) as usize;
        let op = header & 0xFFFF;
        if wc == 0 || pos + wc > words.len() {
            break;
        }
        // OpCapability (17)
        if op == 17 && wc >= 2 {
            let cap = words[pos + 1];
            if matches!(cap, 61..=69 | 4423 | 4431 | 5297) {
                return true;
            }
        }
        // OpDecorate (71) BuiltIn (11)
        if op == 71 && wc >= 4 && words[pos + 2] == 11 {
            let bi = words[pos + 3];
            if matches!(bi, 36..=41 | 4416..=4420) {
                return true;
            }
        }
        // OpMemberDecorate (72) BuiltIn (11)
        if op == 72 && wc >= 5 && words[pos + 3] == 11 {
            let bi = words[pos + 4];
            if matches!(bi, 36..=41 | 4416..=4420) {
                return true;
            }
        }
        // OpFunction (54) marks the end of all headers/decorations.
        if op == 54 {
            break;
        }
        pos += wc;
    }
    false
}

/// Scan SPIR-V decorations for the `ViewportIndex` or `ViewportMask*NV` built-ins.
const fn spirv_uses_viewport_index(words: &[u32]) -> bool {
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return false;
    }
    let mut pos = 5usize;
    while pos < words.len() {
        let header = words[pos];
        let wc = (header >> 16) as usize;
        let op = header & 0xFFFF;
        if wc == 0 || pos + wc > words.len() {
            break;
        }
        // OpDecorate (71) / OpMemberDecorate (72) with BuiltIn (11).
        let built_in = if op == 71 && wc >= 4 && words[pos + 2] == 11 {
            Some(words[pos + 3])
        } else if op == 72 && wc >= 5 && words[pos + 3] == 11 {
            Some(words[pos + 4])
        } else {
            None
        };
        if matches!(built_in, Some(10 | 5253 | 5262)) {
            return true;
        }
        // OpFunction (54) marks the end of all headers/decorations.
        if op == 54 {
            break;
        }
        pos += wc;
    }
    false
}

/// Scan a vertex shader's SPIR-V for the input locations it declares, returning
/// a bitmask (all bits set when any input is not a plain scalar/vector of at
/// most 32-bit components, so its location footprint is not obvious).
fn spirv_vertex_input_mask(words: &[u32]) -> u64 {
    const UNKNOWN: u64 = u64::MAX;
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return UNKNOWN;
    }
    let mut single_location_types: HashSet<u32> = HashSet::new();
    let mut input_pointers: HashMap<u32, u32> = HashMap::new();
    let mut inputs: Vec<(u32, u32)> = Vec::new();
    let mut locations: HashMap<u32, u32> = HashMap::new();
    let mut built_ins: HashSet<u32> = HashSet::new();

    let mut pos = 5usize;
    while pos < words.len() {
        let header = words[pos];
        let wc = (header >> 16) as usize;
        let op = header & 0xFFFF;
        if wc == 0 || pos + wc > words.len() {
            return UNKNOWN;
        }
        let inst = &words[pos..pos + wc];
        match op {
            // OpTypeInt / OpTypeFloat: [hdr, result_id, width, ...]
            21 | 22 if wc >= 3 && inst[2] <= 32 => {
                single_location_types.insert(inst[1]);
            }
            // OpTypeVector: [hdr, result_id, component_type, count]
            23 if wc >= 4 && single_location_types.contains(&inst[2]) => {
                single_location_types.insert(inst[1]);
            }
            // OpTypePointer: [hdr, result_id, storage_class (1 = Input), pointee]
            32 if wc >= 4 && inst[2] == 1 => {
                input_pointers.insert(inst[1], inst[3]);
            }
            // OpVariable: [hdr, type_id, var_id, storage_class, ...]
            59 if wc >= 4 && inst[3] == 1 => inputs.push((inst[2], inst[1])),
            // OpDecorate: [hdr, target_id, decoration, literal...]
            71 if wc >= 4 && inst[2] == 30 => {
                locations.insert(inst[1], inst[3]);
            }
            71 if wc >= 4 && inst[2] == 11 => {
                built_ins.insert(inst[1]);
            }
            // Decoration groups may carry locations indirectly.
            73..=75 => return UNKNOWN,
            // OpFunction marks the end of type/global declarations in SPIR-V.
            54 => break,
            _ => {}
        }
        pos += wc;
    }

    let mut mask = 0u64;
    for (var, pointer) in inputs {
        if built_ins.contains(&var) {
            continue;
        }
        let is_single = input_pointers
            .get(&pointer)
            .is_some_and(|pointee| single_location_types.contains(pointee));
        match locations.get(&var) {
            Some(&location) if location < 64 && is_single => mask |= 1u64 << location,
            _ => return UNKNOWN,
        }
    }
    mask
}

/// Scan SPIR-V words to extract the declared `VkImageViewType` for every
/// image/sampled-image descriptor `(set, binding)` so unbound slots bind a
/// matching dummy view type (`1D`/`2D`/`3D`/`CUBE`/`CUBE_ARRAY`, etc.).
fn extract_spirv_image_view_types(words: &[u32], out: &mut HashMap<(u32, u32), vk::ImageViewType>) {
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return;
    }
    let mut type_view: HashMap<u32, vk::ImageViewType> = HashMap::new();
    let mut var_type: Vec<(u32, u32)> = Vec::new();
    let mut var_set: HashMap<u32, u32> = HashMap::new();
    let mut var_binding: HashMap<u32, u32> = HashMap::new();

    let mut pos = 5usize;
    while pos < words.len() {
        let header = words[pos];
        let wc = (header >> 16) as usize;
        let op = header & 0xFFFF;
        if wc == 0 || pos + wc > words.len() {
            break;
        }
        let inst = &words[pos..pos + wc];
        match op {
            // OpTypeImage: [hdr, result_id, sampled_type, dim, depth, arrayed, ms, sampled, fmt]
            25 if wc >= 6 => {
                let id = inst[1];
                let dim = inst[3];
                let arrayed = inst[5] != 0;
                let vt = match (dim, arrayed) {
                    (0, false) => Some(vk::ImageViewType::TYPE_1D),
                    (0, true) => Some(vk::ImageViewType::TYPE_1D_ARRAY),
                    (1, false) => Some(vk::ImageViewType::TYPE_2D),
                    (1, true) => Some(vk::ImageViewType::TYPE_2D_ARRAY),
                    (2, _) => Some(vk::ImageViewType::TYPE_3D),
                    (3, false) => Some(vk::ImageViewType::CUBE),
                    (3, true) => Some(vk::ImageViewType::CUBE_ARRAY),
                    _ => None,
                };
                if let Some(vt) = vt {
                    type_view.insert(id, vt);
                }
            }
            // OpTypeSampledImage / OpTypeArray / OpTypeRuntimeArray: [hdr, result_id, inner_id, ...]
            27..=29 if wc >= 3 => {
                if let Some(&vt) = type_view.get(&inst[2]) {
                    type_view.insert(inst[1], vt);
                }
            }
            // OpTypePointer: [hdr, result_id, storage_class, pointee_id]
            32 if wc >= 4 => {
                if let Some(&vt) = type_view.get(&inst[3]) {
                    type_view.insert(inst[1], vt);
                }
            }
            // OpVariable: [hdr, type_id, var_id, storage_class, ...]
            59 if wc >= 4 => {
                var_type.push((inst[2], inst[1]));
            }
            // OpDecorate: [hdr, target_id, decoration, literal...]
            71 if wc >= 4 => {
                if inst[2] == 34 {
                    var_set.insert(inst[1], inst[3]);
                } else if inst[2] == 33 {
                    var_binding.insert(inst[1], inst[3]);
                }
            }
            // OpFunction marks the end of type/global declarations in SPIR-V.
            54 => break,
            _ => {}
        }
        pos += wc;
    }

    for (var_id, ty_id) in var_type {
        if let (Some(&vt), Some(&binding)) = (type_view.get(&ty_id), var_binding.get(&var_id)) {
            let set = var_set.get(&var_id).copied().unwrap_or(0);
            out.insert((set, binding), vt);
        }
    }
}

/// Hash of per-binding UBO sizes. Equal within one run for equal sizes.
fn hash_ubo_used_sizes(sizes: &[u32; MAX_TRACKED_UBO_BINDINGS]) -> u64 {
    let mut hasher = DefaultHasher::new();
    sizes.hash(&mut hasher);
    hasher.finish()
}

/// Conservatively scan SPIR-V words to determine the maximum byte offset
/// statically accessed in each set-0 constant buffer (`Block`-decorated struct
/// with a single `ArrayStride`-decorated array member at offset 0).
///
/// Any dynamic indexing or non-access-chain use marks that binding unbounded
/// (`u32::MAX`) so callers fall back to `MAX_UBO_RANGE` (64 KiB) with zero risk
/// of under-sizing.
#[allow(clippy::too_many_lines)]
fn extract_spirv_ubo_used_sizes(words: &[u32], out: &mut [u32; MAX_TRACKED_UBO_BINDINGS]) {
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return;
    }
    let mut int32_types: HashMap<u32, bool> = HashMap::new();
    let mut int_consts: HashMap<u32, u32> = HashMap::new();
    let mut array_strides: HashMap<u32, u32> = HashMap::new();
    let mut array_types: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut block_structs: HashMap<u32, bool> = HashMap::new();
    let mut member0_offset: HashMap<u32, u32> = HashMap::new();
    let mut struct_single_field: HashMap<u32, u32> = HashMap::new();
    let mut uniform_ptr_to_struct: HashMap<u32, u32> = HashMap::new();
    let mut var_set: HashMap<u32, u32> = HashMap::new();
    let mut var_binding: HashMap<u32, u32> = HashMap::new();
    let mut raw_uniform_vars: Vec<(u32, u32)> = Vec::new();
    let mut uniform_vars: HashMap<u32, (usize, u32)> = HashMap::new();
    let mut stage_max: HashMap<usize, u32> = HashMap::new();
    let mut in_functions = false;

    let mut pos = 5usize;
    while pos < words.len() {
        let header = words[pos];
        let wc = (header >> 16) as usize;
        let op = header & 0xFFFF;
        if wc == 0 || pos + wc > words.len() {
            break;
        }
        let inst = &words[pos..pos + wc];

        if in_functions {
            match op {
                // OpAccessChain (65) / OpInBoundsAccessChain (66):
                // [hdr, res_ty, res_id, base, idx0, idx1, ...]
                65 | 66 if wc >= 4 => {
                    if let Some(&(binding, stride)) = uniform_vars.get(&inst[3]) {
                        let elem_idx = if wc >= 6 && int_consts.get(&inst[4]).copied() == Some(0) {
                            int_consts.get(&inst[5]).copied()
                        } else {
                            None
                        };
                        let bounded = elem_idx
                            .map(|idx| idx.saturating_add(1).saturating_mul(stride))
                            .filter(|&end| end > 0 && end <= 65_536);
                        let entry = stage_max.entry(binding).or_insert(0);
                        if let Some(end) = bounded {
                            if *entry != u32::MAX {
                                *entry = (*entry).max(end);
                            }
                        } else {
                            *entry = u32::MAX;
                        }
                    }
                    for &w in &inst[4..] {
                        if let Some(&(binding, _)) = uniform_vars.get(&w) {
                            stage_max.insert(binding, u32::MAX);
                        }
                    }
                }
                // Debug line info carries no value references.
                8 | 317 => {}
                // Any other instruction referencing a UBO variable directly
                // (e.g. OpLoad, OpFunctionCall, OpCopyObject) marks it unbounded.
                _ => {
                    for &w in &inst[1..] {
                        if let Some(&(binding, _)) = uniform_vars.get(&w) {
                            stage_max.insert(binding, u32::MAX);
                        }
                    }
                }
            }
        } else {
            match op {
                // OpTypeInt: [hdr, res_id, width, signedness]
                21 if wc >= 4 && inst[2] == 32 => {
                    int32_types.insert(inst[1], inst[3] != 0);
                }
                // OpTypeArray: [hdr, res_id, elem_ty, len_id]
                28 if wc >= 4 => {
                    array_types.insert(inst[1]);
                }
                // OpTypeStruct: [hdr, res_id, member0, ...]
                30 if wc == 3 => {
                    struct_single_field.insert(inst[1], inst[2]);
                }
                // OpTypePointer: [hdr, res_id, storage_class, pointee_ty]
                // StorageClass::Uniform == 2
                32 if wc >= 4 && inst[2] == 2 => {
                    uniform_ptr_to_struct.insert(inst[1], inst[3]);
                }
                // OpConstant: [hdr, type_id, res_id, value]
                43 if wc == 4 && int32_types.contains_key(&inst[1]) => {
                    int_consts.insert(inst[2], inst[3]);
                }
                // OpVariable: [hdr, type_id, var_id, storage_class, ...]
                59 if wc >= 4 && inst[3] == 2 => {
                    raw_uniform_vars.push((inst[2], inst[1]));
                }
                // OpDecorate: [hdr, target_id, decoration, literal...]
                71 if wc >= 3 => {
                    match inst[2] {
                        // Block == 2, BufferBlock == 3
                        2 => {
                            block_structs.entry(inst[1]).or_insert(true);
                        }
                        3 => {
                            block_structs.insert(inst[1], false);
                        }
                        // ArrayStride == 6
                        6 if wc >= 4 => {
                            array_strides.insert(inst[1], inst[3]);
                        }
                        // Binding == 33
                        33 if wc >= 4 => {
                            var_binding.insert(inst[1], inst[3]);
                        }
                        // DescriptorSet == 34
                        34 if wc >= 4 => {
                            var_set.insert(inst[1], inst[3]);
                        }
                        _ => {}
                    }
                }
                // OpMemberDecorate: [hdr, struct_id, member, decoration, literal...]
                // Offset == 35
                72 if wc >= 5 && inst[2] == 0 && inst[3] == 35 => {
                    member0_offset.insert(inst[1], inst[4]);
                }
                // OpFunction marks start of function bodies.
                54 => {
                    in_functions = true;
                    for &(var_id, ptr_ty) in &raw_uniform_vars {
                        let set = var_set.get(&var_id).copied().unwrap_or(0);
                        if set != 0 {
                            continue;
                        }
                        let Some(&binding_u32) = var_binding.get(&var_id) else {
                            continue;
                        };
                        let Ok(binding) = usize::try_from(binding_u32) else {
                            continue;
                        };
                        if binding >= MAX_TRACKED_UBO_BINDINGS {
                            continue;
                        }
                        let Some(&struct_ty) = uniform_ptr_to_struct.get(&ptr_ty) else {
                            continue;
                        };
                        if block_structs.get(&struct_ty).copied() != Some(true) {
                            continue;
                        }
                        if member0_offset.get(&struct_ty).copied() != Some(0) {
                            continue;
                        }
                        let Some(&field0_ty) = struct_single_field.get(&struct_ty) else {
                            continue;
                        };
                        if !array_types.contains(&field0_ty) {
                            continue;
                        }
                        let Some(&stride) = array_strides.get(&field0_ty) else {
                            continue;
                        };
                        if stride > 0 {
                            uniform_vars.insert(var_id, (binding, stride));
                        }
                    }
                    if uniform_vars.is_empty() {
                        return;
                    }
                }
                _ => {}
            }
        }
        pos += wc;
    }

    for (binding, end) in stage_max {
        if end == 0 || end == u32::MAX || end > 65_536 {
            out[binding] = u32::MAX;
        } else if out[binding] != u32::MAX {
            let aligned = end.saturating_add(15) & !15;
            out[binding] = out[binding].max(aligned.max(64));
        }
    }
}

impl VulkanProgram {
    /// Create a program by compiling each shader's SPIR-V into a module (no
    /// explicit resource layout; pipeline derives set-0 layout from bindings).
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if any module's SPIR-V is rejected.
    pub fn new(device: Arc<VulkanDevice>, shaders: &[ShaderSource]) -> Result<Self, VulkanError> {
        Self::new_with_info(device, shaders, None)
    }

    /// Create a program with an optional GAL [`ShaderInfo`] whose
    /// `resource_layout` defines the multi-set (`set = 0..3`) Vulkan pipeline
    /// layout emitted by the Maxwell-to-SPIR-V translator.
    ///
    /// # Errors
    ///
    /// Returns [`VulkanError`] if shader module or pipeline layout creation fails.
    pub(crate) fn new_with_info(
        device: Arc<VulkanDevice>,
        shaders: &[ShaderSource],
        info: Option<&ShaderInfo>,
    ) -> Result<Self, VulkanError> {
        let mut spirv = Vec::new();
        let mut image_view_types: HashMap<(u32, u32), vk::ImageViewType> = HashMap::new();
        let mut ubo_used_sizes = [0u32; MAX_TRACKED_UBO_BINDINGS];
        let mut uses_bda = false;
        let mut writes_bda = false;
        let mut shared_mem_scratch_stride_bytes = 0u64;
        let mut uses_subgroups = false;
        let mut uses_viewport_index = false;
        let mut uses_transform_feedback = false;
        let mut vertex_input_mask = u64::MAX;
        let mut compute_local_size = None;
        let mut stage_mask = 0u8;
        for shader in shaders {
            let Some(bytes) = shader.binary_code.as_ref() else {
                continue;
            };
            if bytes.len() < 20 || bytes.len() % 4 != 0 {
                return Err(VulkanError::Vk(vk::Result::ERROR_INITIALIZATION_FAILED));
            }
            let words: Vec<u32> = bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            if words[0] != 0x0723_0203 {
                return Err(VulkanError::Vk(vk::Result::ERROR_INITIALIZATION_FAILED));
            }
            if spirv_uses_bda(&words) {
                uses_bda = true;
                writes_bda |= spirv_writes_bda(&words);
                if shader.stage == ShaderStage::Compute {
                    shared_mem_scratch_stride_bytes = shared_mem_scratch_stride_bytes
                        .max(spirv_shared_mem_scratch_stride(&words));
                }
            }
            uses_subgroups |= spirv_uses_subgroups(&words);
            uses_viewport_index |= spirv_uses_viewport_index(&words);
            uses_transform_feedback |= spirv_uses_transform_feedback(&words);
            if shader.stage == ShaderStage::Vertex {
                vertex_input_mask = spirv_vertex_input_mask(&words);
            } else if shader.stage == ShaderStage::Compute {
                compute_local_size = parse_spirv_compute_local_size(&words);
            }
            extract_spirv_image_view_types(&words, &mut image_view_types);
            extract_spirv_ubo_used_sizes(&words, &mut ubo_used_sizes);
            stage_mask |= match shader.stage {
                ShaderStage::Vertex => STAGE_BIT_VERTEX,
                ShaderStage::Fragment => STAGE_BIT_FRAGMENT,
                ShaderStage::Geometry => STAGE_BIT_GEOMETRY,
                ShaderStage::TessellationControl => STAGE_BIT_TCS,
                ShaderStage::TessellationEvaluation => STAGE_BIT_TES,
                ShaderStage::Compute => STAGE_BIT_COMPUTE,
            };
            spirv.push((shader.stage, bytes.clone()));
        }

        let layout_entry = if let Some(info) = info {
            if info.resource_layout.sets.is_empty() {
                None
            } else {
                let mut key = PipelineLayoutKey::from_resource_layout(&info.resource_layout);
                if !image_view_types.is_empty() {
                    for (set_idx, specs) in key.sets.iter_mut().enumerate() {
                        let Ok(set_u32) = u32::try_from(set_idx) else {
                            continue;
                        };
                        for spec in specs {
                            if let Some(&vt) = image_view_types.get(&(set_u32, spec.binding)) {
                                spec.image_view_type_raw = vt.as_raw();
                            }
                        }
                    }
                }
                Some(device.layout_cache().get_or_create(
                    device.device(),
                    key,
                    device.descriptor_update_after_bind_supported(),
                    device.descriptor_partially_bound_supported(),
                    device.descriptor_variable_count_supported(),
                    device.max_push_descriptors(),
                    device.non_uab_descriptor_limits(),
                )?)
            }
        } else {
            None
        };

        let id = NEXT_PROGRAM_ID.fetch_add(1, Ordering::Relaxed);
        device.driver_cache().add_program(id, &spirv);
        let has_stages = !spirv.is_empty();
        let compressed = CompressedSpirv::from_stages(&spirv);
        Ok(Self {
            id,
            device,
            modules: OnceLock::new(),
            layout_entry,
            ubo_used_sizes_hash: hash_ubo_used_sizes(&ubo_used_sizes),
            ubo_used_sizes: Arc::new(ubo_used_sizes),
            uses_bda,
            writes_bda,
            shared_mem_scratch_stride_bytes,
            uses_subgroups,
            uses_viewport_index,
            vertex_input_mask,
            compute_local_size,
            default_negative_one_to_one: default_negative_one_to_one(info),
            default_rasterizer_discard: default_rasterizer_discard(info),
            uses_transform_feedback,
            has_stages,
            stage_mask,
            spirv: parking_lot::Mutex::new(has_stages.then_some(compressed)),
        })
    }

    /// Monotonic program id (used to key cached pipelines).
    #[must_use]
    pub const fn id(&self) -> u64 {
        self.id
    }

    /// True if any stage in this program uses `PhysicalStorageBufferAddresses`.
    #[must_use]
    pub const fn uses_bda(&self) -> bool {
        self.uses_bda
    }

    /// True if any stage in this program may write through a raw device address.
    #[must_use]
    pub(crate) const fn writes_bda(&self) -> bool {
        self.writes_bda
    }

    /// True if any stage in this program uses subgroup capabilities or built-ins.
    #[must_use]
    pub const fn uses_subgroups(&self) -> bool {
        self.uses_subgroups
    }

    /// True if any stage uses the `ViewportIndex` / `ViewportMaskNV` built-ins.
    #[must_use]
    pub(crate) const fn uses_viewport_index(&self) -> bool {
        self.uses_viewport_index
    }

    /// Bitmask of vertex input locations the vertex stage reads.
    #[must_use]
    pub(crate) const fn vertex_input_mask(&self) -> u64 {
        self.vertex_input_mask
    }

    /// Parsed static compute `OpExecutionMode LocalSize (x, y, z)`, if present.
    #[must_use]
    pub(crate) const fn compute_local_size(&self) -> Option<(u32, u32, u32)> {
        self.compute_local_size
    }

    /// The compiled shader modules, keyed by stage (created lazily on first use).
    #[must_use]
    pub fn modules(&self) -> &[(ShaderStage, vk::ShaderModule)] {
        self.modules.get_or_init(|| {
            let compressed = {
                let mut guard = self.spirv.lock();
                if crate::pipeline_cache::pre_compile_dump_enabled() {
                    guard.clone()
                } else {
                    guard.take()
                }
            };
            let Some(compressed) = compressed else {
                return Vec::new();
            };
            let stages = compressed.decompress_stages();
            let mut built = Vec::with_capacity(stages.len());
            for (stage, bytes) in stages {
                let words: Vec<u32> = bytes
                    .chunks_exact(4)
                    .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                match self.device.create_shader_module(&words) {
                    Ok(module) => built.push((stage, module)),
                    Err(err) => {
                        tracing::error!(
                            target: "vulkan",
                            ?stage,
                            %err,
                            "lazy vkCreateShaderModule failed"
                        );
                    }
                }
            }
            built
        })
    }

    /// The module for `stage`, if present.
    #[must_use]
    pub fn module_for(&self, stage: ShaderStage) -> Option<vk::ShaderModule> {
        self.modules()
            .iter()
            .find(|(s, _)| *s == stage)
            .map(|(_, m)| *m)
    }

    /// Precomputed bitmask of stages present in this program (`STAGE_BIT_*`).
    #[inline]
    #[must_use]
    pub(crate) const fn stage_mask(&self) -> u8 {
        self.stage_mask
    }

    /// Pre-built multi-set pipeline layout entry from `ShaderInfo`, if provided.
    #[inline]
    #[must_use]
    pub(crate) const fn layout_entry(&self) -> Option<&Arc<PipelineLayoutEntry>> {
        self.layout_entry.as_ref()
    }

    /// Tight static per-binding set-0 UBO byte limits (`0` or `>= 65536` = unbounded).
    #[must_use]
    pub(crate) fn ubo_used_sizes(&self) -> Arc<[u32; MAX_TRACKED_UBO_BINDINGS]> {
        Arc::clone(&self.ubo_used_sizes)
    }

    /// Hash of [`Self::ubo_used_sizes`].
    #[must_use]
    pub(crate) const fn ubo_used_sizes_hash(&self) -> u64 {
        self.ubo_used_sizes_hash
    }
}

impl Program for VulkanProgram {
    fn check_program_link(&self, _blocking: bool) -> ProgramLinkStatus {
        if self.has_stages {
            ProgramLinkStatus::Success
        } else {
            ProgramLinkStatus::Failure
        }
    }

    fn get_binary(&self) -> Vec<u8> {
        let compressed = self.spirv.lock().clone();
        compressed.map_or_else(Vec::new, |c| c.decompress_binary())
    }

    fn ubo_used_sizes(&self) -> Option<&[u32]> {
        Some(&self.ubo_used_sizes[..])
    }

    fn shared_mem_scratch_stride_bytes(&self) -> u64 {
        self.shared_mem_scratch_stride_bytes
    }

    fn prewarm_compute_pipeline(&self) {
        self.prewarm_compute_pipeline_impl(false);
    }

    fn prewarm_compute_pipeline_background(&self) {
        self.prewarm_compute_pipeline_impl(true);
    }

    fn prewarm_graphics_pipeline(&self, samples: u32) {
        self.prewarm_graphics_pipeline_impl(samples, false);
    }

    fn prewarm_graphics_pipeline_background(&self, samples: u32) {
        self.prewarm_graphics_pipeline_impl(samples, true);
    }

    fn as_any(&self) -> &dyn core::any::Any {
        self
    }
}

impl VulkanProgram {
    /// What it takes to compile the compute pipeline, if this is a compute program.
    fn compute_job(&self) -> Option<ComputeJob> {
        let layout_entry = self.layout_entry.as_ref()?;
        let spirv = self.spirv.lock().clone()?;
        if !spirv.has_stage(ShaderStage::Compute) {
            return None;
        }
        let subgroup_size = self
            .device
            .compute_required_subgroup_size()
            .filter(|_| self.uses_subgroups);
        let max_subgroups =
            subgroup_size.and_then(|_| self.device.compute_full_subgroups_max_subgroups());
        let require_full_subgroups =
            compute_require_full_subgroups(subgroup_size, max_subgroups, self.compute_local_size);
        Some(ComputeJob {
            key: ComputePipelineKey {
                program_id: self.id,
                pipeline_layout: layout_entry.pipeline_layout,
            },
            spirv,
            subgroup_size,
            require_full_subgroups,
        })
    }

    /// Start to compile the compute pipeline of a program that was just translated, because
    /// the game is about to dispatch it. Returns right away.
    pub(crate) fn compile_for_first_dispatch(&self) {
        // Nobody can have the pipeline of a new program yet. Asking the pipeline cache
        // would wait for the render thread, which keeps it locked while it compiles.
        if let Some(job) = self.compute_job() {
            self.device.compute_prewarm().enqueue_first_use(job);
        }
    }

    fn prewarm_compute_pipeline_impl(&self, background: bool) {
        let Some(job) = self.compute_job() else {
            return;
        };
        {
            let mut pso = self.device.pso_cache();
            if pso.contains_compute(job.key) {
                return;
            }
            if job.subgroup_size.is_some() {
                pso.register_compute_local_size(self.id, self.compute_local_size);
            }
        }
        if background {
            self.device.compute_prewarm().enqueue(job);
        } else {
            self.device.compute_prewarm().compile_now(&job);
        }
    }

    fn prewarm_graphics_pipeline_impl(&self, samples: u32, background: bool) {
        if !self.device.graphics_prewarm().is_enabled() || !self.device.async_pipeline_compile() {
            return;
        }
        let Some(job) = self.graphics_gpl_job(samples) else {
            return;
        };
        if background {
            self.device.graphics_prewarm().enqueue(job);
        } else {
            self.device.graphics_prewarm().compile_now(&job);
        }
    }

    /// What to prewarm for draws with `samples`, or `None` if this is not a graphics
    /// program with a pipeline layout. A depth-only program has no fragment stage.
    ///
    /// Programs that only capture vertices are left to their first draw: those that discard
    /// everything do not use libraries there, unless the discard is dynamic state.
    fn graphics_gpl_job(&self, samples: u32) -> Option<GraphicsGplJob> {
        if self.default_rasterizer_discard || self.uses_transform_feedback {
            return None;
        }
        let layout_entry = self.layout_entry.as_ref()?;
        let spirv = self.spirv.lock().clone()?;
        if spirv.has_stage(ShaderStage::Compute) {
            return None;
        }
        let has_vertex = spirv.has_stage(ShaderStage::Vertex);
        let has_fragment = spirv.has_stage(ShaderStage::Fragment);
        let has_tess_ctrl = spirv.has_stage(ShaderStage::TessellationControl);
        let has_tess_eval = spirv.has_stage(ShaderStage::TessellationEvaluation);
        let allow_depth_only = prewarms_depth_only(self.device.driver_cache().serializes_gpl());
        if !has_vertex || (!has_fragment && !allow_depth_only) {
            return None;
        }
        Some(GraphicsGplJob {
            program_id: self.id,
            pipeline_layout: layout_entry.pipeline_layout,
            spirv,
            // Only the fragment library depends on it.
            samples: if has_fragment {
                self.device.clamp_sample_count(samples.max(1))
            } else {
                vk::SampleCountFlags::TYPE_1
            },
            has_tcs_tes: has_tess_ctrl && has_tess_eval,
            has_fragment,
            negative_one_to_one: self.default_negative_one_to_one,
        })
    }
}

impl Drop for VulkanProgram {
    fn drop(&mut self) {
        self.device.evict_program_pipelines(self.id);
        if let Some(mods) = self.modules.get() {
            for (_, module) in mods {
                self.device
                    .defer_drop(DeferredResource::ShaderModule(*module), 0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::VulkanProgram;
    use crate::device::VulkanDevice;
    use ryujinx_graphics_gal::Program as _;
    use ryujinx_graphics_gal::{
        DepthMode, ProgramLinkStatus, ShaderInfo, ShaderSource, ShaderStage, TargetLanguage,
    };
    use std::sync::Arc;

    fn spirv_bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    /// Info of a graphics program with a uniform buffer, and with a pipeline state if
    /// `depth_mode` is known.
    fn graphics_shader_info(depth_mode: Option<DepthMode>) -> ShaderInfo {
        use ryujinx_graphics_gal::{
            BlendDescriptor, BlendFactor, BlendOp, BufferPipelineDescriptor, ColorF, CompareOp,
            DepthTestDescriptor, Face, Format, FrontFace, LogicalOp, PolygonModeMask,
            PrimitiveTopology, ProgramPipelineState, ResourceDescriptor,
            ResourceDescriptorCollection, ResourceLayout, ResourceStages, ResourceType, StencilOp,
            StencilTestDescriptor, VertexAttribDescriptor,
        };

        let pipeline_state = depth_mode.map(|depth_mode| ProgramPipelineState {
            samples_count: 1,
            attachment_enable: [false; 8],
            attachment_formats: [Format::R8G8B8A8Unorm; 8],
            depth_stencil_enable: false,
            depth_stencil_format: Format::D24UnormS8Uint,
            logic_op_enable: false,
            logic_op: LogicalOp::Copy,
            blend_descriptors: [BlendDescriptor {
                enable: false,
                blend_constant: ColorF::new(0.0, 0.0, 0.0, 0.0),
                color_op: BlendOp::Add,
                color_src_factor: BlendFactor::One,
                color_dst_factor: BlendFactor::Zero,
                alpha_op: BlendOp::Add,
                alpha_src_factor: BlendFactor::One,
                alpha_dst_factor: BlendFactor::Zero,
            }; 8],
            color_write_mask: [0; 8],
            vertex_attrib_count: 0,
            vertex_attribs: [VertexAttribDescriptor {
                buffer_index: 0,
                offset: 0,
                is_zero: false,
                format: Format::R32G32B32A32Float,
            }; 32],
            vertex_buffer_count: 0,
            vertex_buffers: [BufferPipelineDescriptor {
                enable: false,
                stride: 0,
                divisor: 0,
            }; 32],
            depth_test: DepthTestDescriptor {
                test_enable: false,
                write_enable: false,
                func: CompareOp::Always,
            },
            stencil_test: StencilTestDescriptor {
                test_enable: false,
                front_func: CompareOp::Always,
                front_s_fail: StencilOp::Keep,
                front_dp_pass: StencilOp::Keep,
                front_dp_fail: StencilOp::Keep,
                front_func_ref: 0,
                front_func_mask: 0,
                front_mask: 0,
                back_func: CompareOp::Always,
                back_s_fail: StencilOp::Keep,
                back_dp_pass: StencilOp::Keep,
                back_dp_fail: StencilOp::Keep,
                back_func_ref: 0,
                back_func_mask: 0,
                back_mask: 0,
            },
            front_face: FrontFace::CounterClockwise,
            cull_mode: Face::Back,
            cull_enable: false,
            bias_enable: PolygonModeMask::empty(),
            line_width: 1.0,
            depth_clamp_enable: false,
            rasterizer_discard: false,
            topology: PrimitiveTopology::Triangles,
            primitive_restart_enable: false,
            patch_control_points: 0,
            depth_mode,
        });
        ShaderInfo {
            fragment_output_map: 1,
            resource_layout: ResourceLayout {
                sets: vec![ResourceDescriptorCollection {
                    descriptors: vec![ResourceDescriptor {
                        binding: 0,
                        count: 1,
                        resource_type: ResourceType::UniformBuffer,
                        stages: ResourceStages::VERTEX,
                    }],
                }],
                set_usages: Vec::new(),
            },
            pipeline_state,
            from_cache: false,
            uses_hmma: false,
        }
    }

    /// A program that draws a triangle, without a fragment stage if it is depth-only.
    fn triangle_program(
        device: &Arc<VulkanDevice>,
        has_fragment: bool,
        depth_mode: Option<DepthMode>,
    ) -> VulkanProgram {
        let shader = |stage, spirv| ShaderSource {
            code: None,
            binary_code: Some(spirv_bytes(spirv)),
            stage,
            language: TargetLanguage::Spirv,
        };
        let mut shaders = vec![shader(
            ShaderStage::Vertex,
            crate::shaders::TRIANGLE_VERT_SPV,
        )];
        if has_fragment {
            shaders.push(shader(
                ShaderStage::Fragment,
                crate::shaders::TRIANGLE_FRAG_SPV,
            ));
        }
        let info = graphics_shader_info(depth_mode);
        VulkanProgram::new_with_info(Arc::clone(device), &shaders, Some(&info))
            .expect("create graphics program")
    }

    #[test]
    fn the_depth_range_comes_from_the_pipeline_state() {
        use super::default_negative_one_to_one;

        assert!(default_negative_one_to_one(None));
        for (depth_mode, expected) in [
            (None, true),
            (Some(DepthMode::MinusOneToOne), true),
            (Some(DepthMode::ZeroToOne), false),
        ] {
            let info = graphics_shader_info(depth_mode);
            assert_eq!(default_negative_one_to_one(Some(&info)), expected);
        }
    }

    #[test]
    fn depth_only_programs_are_prewarmed_with_a_single_sample() {
        use ash::vk::SampleCountFlags;

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let program = triangle_program(&device, false, Some(DepthMode::ZeroToOne));
        for samples in [0, 1, 4] {
            let job = program.graphics_gpl_job(samples).expect("vertex stage");
            assert!(!job.has_fragment && !job.negative_one_to_one);
            assert_eq!(job.samples, SampleCountFlags::TYPE_1);
            assert!(job.frag_shader_key().is_none());
        }

        let program = triangle_program(&device, true, None);
        let job = program.graphics_gpl_job(4).expect("vertex stage");
        assert!(job.has_fragment && job.negative_one_to_one);
        assert_eq!(job.samples, device.clamp_sample_count(4));

        // Without a vertex stage, there is nothing to draw with.
        let fragment = ShaderSource {
            code: None,
            binary_code: Some(spirv_bytes(crate::shaders::TRIANGLE_FRAG_SPV)),
            stage: ShaderStage::Fragment,
            language: TargetLanguage::Spirv,
        };
        let info = graphics_shader_info(None);
        let program = VulkanProgram::new_with_info(device, &[fragment], Some(&info))
            .expect("create fragment program");
        assert!(program.graphics_gpl_job(1).is_none());
    }

    #[test]
    fn only_transform_feedback_counts_as_such() {
        use super::{spirv_uses_bda, spirv_uses_transform_feedback};

        const HEADER: [u32; 5] = [0x0723_0203, 0x0001_0000, 0, 1, 0];
        // OpCapability Shader, OpCapability `capability`, OpMemoryModel, OpEntryPoint
        let module = |capability| {
            let body = [0x0002_0011, 1, 0x0002_0011, capability, 0x0003_000e, 0, 1];
            [&HEADER[..], &body, &[0x0002_000f, 0]].concat()
        };
        assert!(spirv_uses_transform_feedback(&module(53)));
        assert!(!spirv_uses_bda(&module(53)));
        assert!(spirv_uses_bda(&module(5347)));
        // `StorageBufferArrayNonUniformIndexing` says nothing about transform feedback.
        for other in [2, 5308, 5347] {
            assert!(!spirv_uses_transform_feedback(&module(other)));
        }
        assert!(!spirv_uses_transform_feedback(&module(53)[..8]), "cut off");
        assert!(!spirv_uses_transform_feedback(&[]));
        let mut invalid = module(53);
        invalid[0] = 0;
        assert!(!spirv_uses_transform_feedback(&invalid));
        for shader in [
            crate::shaders::TRIANGLE_VERT_SPV,
            crate::shaders::TRIANGLE_FRAG_SPV,
        ] {
            assert!(!spirv_uses_transform_feedback(shader));
        }
    }

    #[test]
    fn programs_that_only_capture_vertices_are_not_prewarmed() {
        use super::default_rasterizer_discard;

        assert!(!default_rasterizer_discard(None));
        assert!(!default_rasterizer_discard(Some(&graphics_shader_info(
            None
        ))));
        let mut discard = graphics_shader_info(Some(DepthMode::ZeroToOne));
        assert!(!default_rasterizer_discard(Some(&discard)));
        if let Some(state) = discard.pipeline_state.as_mut() {
            state.rasterizer_discard = true;
        }
        assert!(default_rasterizer_discard(Some(&discard)));

        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        // `OpCapability TransformFeedback` right after the header.
        let mut capturing = crate::shaders::TRIANGLE_VERT_SPV.to_vec();
        capturing.splice(5..5, [0x0002_0011, 53]);
        let plain = crate::shaders::TRIANGLE_VERT_SPV;
        let kept = graphics_shader_info(Some(DepthMode::ZeroToOne));
        for (vertex, info, is_prewarmed) in [
            (plain, &kept, true),
            (plain, &discard, false),
            (&capturing[..], &kept, false),
            (&capturing[..], &discard, false),
        ] {
            for has_fragment in [false, true] {
                let shader = |stage, spirv| ShaderSource {
                    code: None,
                    binary_code: Some(spirv_bytes(spirv)),
                    stage,
                    language: TargetLanguage::Spirv,
                };
                let mut shaders = vec![shader(ShaderStage::Vertex, vertex)];
                if has_fragment {
                    let fragment = crate::shaders::TRIANGLE_FRAG_SPV;
                    shaders.push(shader(ShaderStage::Fragment, fragment));
                }
                let program =
                    VulkanProgram::new_with_info(Arc::clone(&device), &shaders, Some(info))
                        .expect("create graphics program");
                let job = program.graphics_gpl_job(1);
                assert_eq!(job.is_some(), is_prewarmed, "fragment: {has_fragment}");
            }
        }
    }

    #[test]
    fn compiles_real_shader_modules_from_spirv() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };

        let shaders = [
            ShaderSource {
                code: None,
                binary_code: Some(spirv_bytes(crate::shaders::TRIANGLE_VERT_SPV)),
                stage: ShaderStage::Vertex,
                language: TargetLanguage::Spirv,
            },
            ShaderSource {
                code: None,
                binary_code: Some(spirv_bytes(crate::shaders::TRIANGLE_FRAG_SPV)),
                stage: ShaderStage::Fragment,
                language: TargetLanguage::Spirv,
            },
        ];

        let program = VulkanProgram::new(Arc::new(device), &shaders).expect("create program");

        assert_eq!(program.modules().len(), 2, "vertex + fragment modules");
        assert!(program.module_for(ShaderStage::Vertex).is_some());
        assert!(program.module_for(ShaderStage::Fragment).is_some());
        assert_eq!(program.check_program_link(true), ProgramLinkStatus::Success);
    }

    #[test]
    fn program_binary_round_trips_through_serialization() {
        use super::{deserialize_program_binary, serialize_program_binary};
        let stages = vec![
            (ShaderStage::Vertex, vec![1u8, 2, 3, 4]),
            (ShaderStage::Fragment, vec![9u8, 8, 7]),
        ];
        let blob = serialize_program_binary(&stages);
        let sources = deserialize_program_binary(&blob);
        assert_eq!(sources.len(), 2);
        assert_eq!(sources[0].stage, ShaderStage::Vertex);
        assert_eq!(
            sources[0].binary_code.as_deref(),
            Some([1u8, 2, 3, 4].as_slice())
        );
        assert_eq!(sources[1].stage, ShaderStage::Fragment);
        assert_eq!(
            sources[1].binary_code.as_deref(),
            Some([9u8, 8, 7].as_slice())
        );
        assert!(deserialize_program_binary(&blob[..blob.len() - 1]).len() < 2);
    }

    #[test]
    fn program_binary_reloads_into_an_equivalent_program() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let shaders = [
            ShaderSource {
                code: None,
                binary_code: Some(spirv_bytes(crate::shaders::TRIANGLE_VERT_SPV)),
                stage: ShaderStage::Vertex,
                language: TargetLanguage::Spirv,
            },
            ShaderSource {
                code: None,
                binary_code: Some(spirv_bytes(crate::shaders::TRIANGLE_FRAG_SPV)),
                stage: ShaderStage::Fragment,
                language: TargetLanguage::Spirv,
            },
        ];
        let program = VulkanProgram::new(Arc::clone(&device), &shaders).expect("create program");
        let blob = program.get_binary();
        let reloaded_sources = super::deserialize_program_binary(&blob);
        let reloaded = VulkanProgram::new(device, &reloaded_sources).expect("reload program");
        assert_eq!(reloaded.modules().len(), 2);
        assert_eq!(
            reloaded.check_program_link(true),
            ProgramLinkStatus::Success
        );
    }

    #[test]
    fn extracts_static_and_unbounded_ubo_used_sizes_from_spirv() {
        use super::{MAX_TRACKED_UBO_BINDINGS, extract_spirv_ubo_used_sizes};

        const fn op(opcode: u32, wc: u32) -> u32 {
            (wc << 16) | opcode
        }

        // Minimal valid SPIR-V stream with:
        // - binding 1 (var 10): static access to vec4 index 11 -> (11+1)*16 = 192 bytes
        // - binding 2 (var 11): dynamic index (id 99 not OpConstant) -> u32::MAX (unbounded)
        let words: Vec<u32> = vec![
            0x0723_0203,
            0x0001_0000,
            0,
            100,
            0,
            // Decorate: ArrayStride 16 on arr_ty (5)
            op(71, 4),
            5,
            6,
            16,
            // Decorate: Block on struct_ty (6)
            op(71, 3),
            6,
            2,
            // MemberDecorate: struct_ty (6) member 0 Offset 0
            op(72, 5),
            6,
            0,
            35,
            0,
            // Decorate var 10: DescriptorSet 0, Binding 1
            op(71, 4),
            10,
            34,
            0,
            op(71, 4),
            10,
            33,
            1,
            // Decorate var 11: DescriptorSet 0, Binding 2
            op(71, 4),
            11,
            34,
            0,
            op(71, 4),
            11,
            33,
            2,
            // OpTypeInt %1 32 0
            op(21, 4),
            1,
            32,
            0,
            // OpConstant %1 %2 0
            op(43, 4),
            1,
            2,
            0,
            // OpConstant %1 %3 11
            op(43, 4),
            1,
            3,
            11,
            // OpConstant %1 %4 4096
            op(43, 4),
            1,
            4,
            4096,
            // OpTypeArray %5 elem(99) len(%4)
            op(28, 4),
            5,
            99,
            4,
            // OpTypeStruct %6 %5
            op(30, 3),
            6,
            5,
            // OpTypePointer %7 Uniform(2) %6
            op(32, 4),
            7,
            2,
            6,
            // OpVariable %7 %10 Uniform(2)
            op(59, 4),
            7,
            10,
            2,
            // OpVariable %7 %11 Uniform(2)
            op(59, 4),
            7,
            11,
            2,
            // OpFunction
            op(54, 5),
            1,
            20,
            0,
            1,
            // OpAccessChain %8 %21 %10 %2(0) %3(11) -> 192 bytes
            op(65, 6),
            8,
            21,
            10,
            2,
            3,
            // OpAccessChain %8 %22 %11 %2(0) %50(non-const) -> unbounded
            op(65, 6),
            8,
            22,
            11,
            2,
            50,
            // OpFunctionEnd
            op(56, 1),
        ];

        let mut sizes = [0u32; MAX_TRACKED_UBO_BINDINGS];
        extract_spirv_ubo_used_sizes(&words, &mut sizes);
        assert_eq!(sizes[1], 192);
        assert_eq!(sizes[2], u32::MAX);
        assert_eq!(sizes[3], 0);
    }

    #[test]
    fn detects_viewport_index_builtin_in_spirv() {
        use super::spirv_uses_viewport_index;

        const fn op(opcode: u32, wc: u32) -> u32 {
            (wc << 16) | opcode
        }
        let decorated = |built_in: u32| {
            [
                0x0723_0203,
                0x0001_0300,
                0,
                10,
                0,
                op(71, 4),
                5,
                11,
                built_in,
                op(54, 1),
            ]
        };
        // Position (0) and Layer (9) leave primitives on viewport 0.
        assert!(!spirv_uses_viewport_index(&decorated(0)));
        assert!(!spirv_uses_viewport_index(&decorated(9)));
        assert!(spirv_uses_viewport_index(&decorated(10)));
        assert!(spirv_uses_viewport_index(&decorated(5253)));
    }

    #[test]
    fn spirv_shared_mem_scratch_stride_detects_support_buffer_field_9_and_stride() {
        use super::spirv_shared_mem_scratch_stride;
        const fn op(code: u32, wc: u32) -> u32 {
            (wc << 16) | code
        }
        let mut words = vec![0x0723_0203, 0x0001_0300, 0, 100, 0];
        // OpDecorate %10 DescriptorSet 0; OpDecorate %10 Binding 0
        words.extend_from_slice(&[op(71, 4), 10, 34, 0]);
        words.extend_from_slice(&[op(71, 4), 10, 33, 0]);
        // %1 = OpTypeInt 32 1; %2 = OpTypeInt 64 0
        words.extend_from_slice(&[op(21, 4), 1, 32, 1]);
        words.extend_from_slice(&[op(21, 4), 2, 64, 0]);
        // %3 = OpConstant %1 9; %4 = OpConstant %2 49152
        words.extend_from_slice(&[op(43, 4), 1, 3, 9]);
        words.extend_from_slice(&[op(43, 5), 2, 4, 49152, 0]);
        // OpFunction
        words.extend_from_slice(&[op(54, 5), 5, 6, 0, 7]);
        // %20 = OpAccessChain %8 %10 %3 (support_buffer[9])
        words.extend_from_slice(&[op(65, 5), 8, 20, 10, 3]);
        // %21 = OpIMul %2 %22 %4 (wg_idx * 49152)
        words.extend_from_slice(&[op(132, 5), 2, 21, 22, 4]);
        assert_eq!(spirv_shared_mem_scratch_stride(&words), 49152);

        // Without field-9 access (e.g. field 8 bda_page_table_addr), returns 0.
        let mut words_field8 = words.clone();
        let idx = words_field8
            .windows(4)
            .position(|w| w == [op(43, 4), 1, 3, 9])
            .unwrap();
        words_field8[idx + 3] = 8;
        assert_eq!(spirv_shared_mem_scratch_stride(&words_field8), 0);
    }

    #[test]
    fn detects_writes_through_physical_storage_buffer_pointers() {
        use super::spirv_writes_bda;

        const fn op(opcode: u32, wc: u32) -> u32 {
            (wc << 16) | opcode
        }
        // %1 uint, %2 PhysicalStorageBuffer ptr, %3 Function ptr, %10 = OpConvertUToPtr.
        let module = |body: &[u32]| {
            [
                &[0x0723_0203, 0x0001_0500, 0, 32, 0][..],
                &[op(21, 4), 1, 32, 0],
                &[op(32, 4), 2, 5349, 1],
                &[op(32, 4), 3, 7, 1],
                &[op(54, 5), 1, 20, 0, 21],
                &[op(120, 4), 2, 10, 30],
                &[op(59, 4), 3, 11, 7],
                body,
                &[op(56, 1)],
            ]
            .concat()
        };
        // Loads and stores to local variables do not write through the pointer.
        let load = [op(61, 4), 1, 12, 10, op(62, 3), 11, 12];
        assert!(!spirv_writes_bda(&module(&load)));
        assert!(spirv_writes_bda(&module(&[op(62, 3), 10, 31])));
        // A pointer derived through an access chain still counts.
        let chained = [op(65, 5), 2, 13, 10, 31, op(62, 3), 13, 31];
        assert!(spirv_writes_bda(&module(&chained)));
        let atomic_add = [op(234, 7), 1, 14, 10, 31, 31, 31];
        assert!(spirv_writes_bda(&module(&atomic_add)));
        assert!(spirv_writes_bda(&module(&[op(62, 9), 11, 12])));
    }

    #[test]
    fn vertex_input_mask_tracks_declared_locations() {
        use super::spirv_vertex_input_mask;

        const fn op(opcode: u32, wc: u32) -> u32 {
            (wc << 16) | opcode
        }
        // %1 float, %2 vec4, %3 Input ptr; %4 Location 2, %5 Location 5, %6 BuiltIn
        // VertexIndex.
        let base = [
            vec![0x0723_0203, 0x0001_0300, 0, 32, 0],
            vec![op(71, 4), 4, 30, 2],
            vec![op(71, 4), 5, 30, 5],
            vec![op(71, 4), 6, 11, 42],
            vec![op(22, 3), 1, 32],
            vec![op(23, 4), 2, 1, 4],
            vec![op(32, 4), 3, 1, 2],
            vec![op(59, 4), 3, 4, 1],
            vec![op(59, 4), 3, 5, 1],
            vec![op(59, 4), 3, 6, 1],
        ]
        .concat();
        let end = [op(54, 1)];
        assert_eq!(
            spirv_vertex_input_mask(&[base.as_slice(), &end].concat()),
            (1 << 2) | (1 << 5)
        );

        // An array input (%11 = [%2; %10]) spans several locations: give up.
        let array_input = [
            vec![op(28, 4), 11, 2, 10],
            vec![op(32, 4), 12, 1, 11],
            vec![op(59, 4), 12, 13, 1],
        ]
        .concat();
        let mut words = base;
        words.splice(5..5, [op(71, 4), 13, 30, 7]);
        words.extend(array_input);
        words.extend(end);
        assert_eq!(spirv_vertex_input_mask(&words), u64::MAX);

        // The embedded test shaders parse to a definite answer.
        assert_ne!(
            spirv_vertex_input_mask(crate::shaders::TRIANGLE_VERT_SPV),
            u64::MAX
        );
    }

    #[test]
    fn detects_subgroup_capabilities_and_builtins_in_spirv() {
        use super::spirv_uses_subgroups;

        const fn op(opcode: u32, wc: u32) -> u32 {
            (wc << 16) | opcode
        }

        let plain = [0x0723_0203, 0x0001_0300, 0, 10, 0, op(17, 2), 1, op(54, 1)];
        assert!(!spirv_uses_subgroups(&plain));

        // OpCapability GroupNonUniformShuffle (65)
        let with_cap = [0x0723_0203, 0x0001_0300, 0, 10, 0, op(17, 2), 65, op(54, 1)];
        assert!(spirv_uses_subgroups(&with_cap));

        // OpDecorate %5 BuiltIn(11) SubgroupLocalInvocationId(41)
        let with_builtin = [
            0x0723_0203,
            0x0001_0300,
            0,
            10,
            0,
            op(71, 4),
            5,
            11,
            41,
            op(54, 1),
        ];
        assert!(spirv_uses_subgroups(&with_builtin));
    }

    #[test]
    fn program_prewarm_graphics_pipeline_feeds_pipeline_cache_claim() {
        use crate::device::{BlendState, DepthStencilState, RasterizerState};
        use crate::pipeline_cache::{
            ColorBlendAttachmentKey, GraphicsPipelineCreateInputs, make_graphics_pipeline_key,
        };
        use crate::render_pass::{MAX_COLOR_ATTACHMENTS, RenderPassKey};
        use ash::vk;

        let Ok(device) = VulkanDevice::new() else {
            return;
        };
        if !device.dynamic_rendering_supported() || !device.graphics_pipeline_library_supported() {
            return;
        }
        let device = Arc::new(device);
        let prewarm = device.graphics_prewarm();
        let prewarms = prewarm.is_enabled() && device.async_pipeline_compile();
        let color = RenderPassKey::single(
            vk::Format::R8G8B8A8_UNORM,
            vk::Format::UNDEFINED,
            vk::SampleCountFlags::TYPE_1,
        );
        let depth_only = RenderPassKey {
            color_formats: [vk::Format::UNDEFINED; MAX_COLOR_ATTACHMENTS],
            color_count: 0,
            depth_stencil_format: vk::Format::D32_SFLOAT,
            ..color
        };
        for (has_fragment, depth_mode) in [
            (true, None),
            (true, Some(DepthMode::MinusOneToOne)),
            (true, Some(DepthMode::ZeroToOne)),
            (false, Some(DepthMode::MinusOneToOne)),
            (false, Some(DepthMode::ZeroToOne)),
        ] {
            let program = triangle_program(&device, has_fragment, depth_mode);
            program.prewarm_graphics_pipeline(1);
            // They are kept unless VRAM is tight.
            let is_tight = device
                .driver_cache()
                .vram()
                .is_tight(std::time::Instant::now());
            assert_eq!(prewarm.has_live_handles(), prewarms && !is_tight);

            let blends = [ColorBlendAttachmentKey::from_blend(&BlendState::default());
                MAX_COLOR_ATTACHMENTS];
            let key = make_graphics_pipeline_key(
                program.id(),
                program.layout_entry().expect("layout").pipeline_layout,
                if has_fragment { color } else { depth_only },
                vk::PrimitiveTopology::TRIANGLE_LIST,
                false,
                1,
                Vec::new(),
                Vec::new(),
                &RasterizerState {
                    negative_one_to_one: depth_mode != Some(DepthMode::ZeroToOne),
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
            let inputs = GraphicsPipelineCreateInputs {
                stages: program.modules(),
                render_pass: vk::RenderPass::null(),
            };
            let pipe = device
                .pso_cache()
                .get_or_create_graphics(&device, key, &inputs)
                .expect("fast-link from prewarmed libraries");
            assert_ne!(pipe, vk::Pipeline::null());
            // Prewarmer handles were claimed by `pso_cache`, so `evict` on prewarmer finds 0 leftovers.
            assert_eq!(
                prewarm.evict(program.id()),
                Vec::<vk::Pipeline>::new(),
                "{has_fragment} {depth_mode:?}"
            );
        }
    }

    #[test]
    fn compressed_spirv_roundtrips_and_shrinks_host_ram() {
        use super::CompressedSpirv;

        let empty = CompressedSpirv::empty();
        assert_eq!(empty.stage_count(), 0);
        assert!(!empty.has_stage(ShaderStage::Vertex));
        assert_eq!(empty.decompress_stages().len(), 0);

        // Repeat realistic SPIR-V payloads so LZ4 compression ratio is measurable.
        let mut vert = spirv_bytes(crate::shaders::TRIANGLE_VERT_SPV);
        let mut frag = spirv_bytes(crate::shaders::TRIANGLE_FRAG_SPV);
        vert.extend_from_slice(&spirv_bytes(crate::shaders::TRIANGLE_VERT_SPV));
        frag.extend_from_slice(&spirv_bytes(crate::shaders::TRIANGLE_FRAG_SPV));
        let stages = vec![
            (ShaderStage::Vertex, vert.clone()),
            (ShaderStage::Fragment, frag.clone()),
        ];
        let raw_len = vert.len() + frag.len();
        let compressed = CompressedSpirv::from_stages(&stages);
        assert_eq!(compressed.stage_count(), 2);
        assert!(compressed.has_stage(ShaderStage::Vertex));
        assert!(compressed.has_stage(ShaderStage::Fragment));
        assert!(!compressed.has_stage(ShaderStage::Compute));
        assert!(
            compressed.compressed_len() < raw_len,
            "expected LZ4 payload ({}) < raw ({raw_len})",
            compressed.compressed_len()
        );
        assert_eq!(compressed.decompress_stages(), stages);
    }

    #[test]
    fn modules_releases_compressed_spirv_while_preserving_link_status() {
        let Ok(device) = VulkanDevice::new() else {
            eprintln!("skipping: Vulkan unavailable");
            return;
        };
        let device = Arc::new(device);
        let program = triangle_program(&device, true, None);
        assert!(program.spirv.lock().is_some());
        assert_eq!(program.check_program_link(true), ProgramLinkStatus::Success);
        assert_eq!(program.modules().len(), 2);
        if !crate::pipeline_cache::pre_compile_dump_enabled() {
            assert!(
                program.spirv.lock().is_none(),
                "compressed SPIR-V should be released after shader modules are materialized"
            );
        }
        // Repeated `modules()` and `check_program_link()` still succeed cleanly.
        assert_eq!(program.modules().len(), 2);
        assert_eq!(program.check_program_link(true), ProgramLinkStatus::Success);
    }
}
