// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A Vulkan shader program (`vk::ShaderModule`s compiled from SPIR-V).
//!
//! Each program carries a monotonic id and optional cached multi-set
//! [`PipelineLayoutEntry`] derived from [`ShaderInfo::resource_layout`].
//! Mirrors C# `Ryujinx.Graphics.Vulkan.ShaderCollection`.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;
use ryujinx_graphics_gal::{Program, ProgramLinkStatus, ShaderInfo, ShaderSource, ShaderStage};

use crate::VulkanError;
use crate::cb_pool::DeferredResource;
use crate::device::VulkanDevice;
use crate::pipeline_cache::{PipelineLayoutEntry, PipelineLayoutKey};

/// Global monotonic id generator for [`VulkanProgram`] (prevents pipeline-cache
/// collisions if the driver reuses `VkShaderModule` handles after drop).
static NEXT_PROGRAM_ID: AtomicU64 = AtomicU64::new(1);

/// A compiled shader program (one `vk::ShaderModule` per provided stage).
pub struct VulkanProgram {
    id: u64,
    device: Arc<VulkanDevice>,
    modules: Vec<(ShaderStage, vk::ShaderModule)>,
    /// Pre-built multi-set pipeline layout from `ShaderInfo::resource_layout`,
    /// or `None` when created without an explicit resource layout (unit tests
    /// using set-0 embedded SPIR-V).
    layout_entry: Option<Arc<PipelineLayoutEntry>>,
    /// The SPIR-V each module was built from, retained for disk shader caching.
    spirv: Arc<Vec<(ShaderStage, Vec<u8>)>>,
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
        let mut modules = Vec::new();
        let mut spirv = Vec::new();
        let mut image_view_types: HashMap<(u32, u32), vk::ImageViewType> = HashMap::new();
        for shader in shaders {
            let Some(bytes) = shader.binary_code.as_ref() else {
                continue;
            };
            let words: Vec<u32> = bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            extract_spirv_image_view_types(&words, &mut image_view_types);
            match device.create_shader_module(&words) {
                Ok(module) => {
                    modules.push((shader.stage, module));
                    spirv.push((shader.stage, bytes.clone()));
                }
                Err(e) => {
                    for (_, m) in &modules {
                        device.destroy_shader_module(*m);
                    }
                    return Err(e);
                }
            }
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
                    device.max_push_descriptors(),
                )?)
            }
        } else {
            None
        };

        let id = NEXT_PROGRAM_ID.fetch_add(1, Ordering::Relaxed);
        Ok(Self {
            id,
            device,
            modules,
            layout_entry,
            spirv: Arc::new(spirv),
        })
    }

    /// Monotonic program id (used to key cached pipelines).
    #[must_use]
    pub const fn id(&self) -> u64 {
        self.id
    }

    /// The compiled shader modules, keyed by stage.
    #[must_use]
    pub fn modules(&self) -> &[(ShaderStage, vk::ShaderModule)] {
        &self.modules
    }

    /// The module for `stage`, if present.
    #[must_use]
    pub fn module_for(&self, stage: ShaderStage) -> Option<vk::ShaderModule> {
        self.modules
            .iter()
            .find(|(s, _)| *s == stage)
            .map(|(_, m)| *m)
    }

    /// Pre-built multi-set pipeline layout entry from `ShaderInfo`, if provided.
    #[must_use]
    pub(crate) fn layout_entry(&self) -> Option<Arc<PipelineLayoutEntry>> {
        self.layout_entry.clone()
    }
}

impl Program for VulkanProgram {
    fn check_program_link(&self, _blocking: bool) -> ProgramLinkStatus {
        if self.modules.is_empty() {
            ProgramLinkStatus::Failure
        } else {
            ProgramLinkStatus::Success
        }
    }

    fn get_binary(&self) -> Vec<u8> {
        serialize_program_binary(&self.spirv)
    }

    fn as_any(&self) -> &dyn core::any::Any {
        self
    }
}

impl Drop for VulkanProgram {
    fn drop(&mut self) {
        self.device.evict_program_pipelines(self.id);
        for (_, module) in &self.modules {
            self.device
                .defer_drop(DeferredResource::ShaderModule(*module), 0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::VulkanProgram;
    use crate::device::VulkanDevice;
    use ryujinx_graphics_gal::Program as _;
    use ryujinx_graphics_gal::{ProgramLinkStatus, ShaderSource, ShaderStage, TargetLanguage};
    use std::sync::Arc;

    fn spirv_bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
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
}
