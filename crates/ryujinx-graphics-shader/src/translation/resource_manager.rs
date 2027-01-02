// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Manages shader resource bindings (constant buffers, storage buffers,
//! textures, images) and tracks their usage during translation.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::constants::{CONSTANT_BUFFER_SIZE, SUPPORT_BUFFER_BINDING, SupportBuffer};
use crate::descriptors::{BufferDescriptor, SetBindingPair, TextureDescriptor};
use crate::enums::{
    BufferUsageFlags, InputTopology, SamplerType, ShaderStage, TextureFormat, TextureHandleType,
    TextureUsageFlags,
};
use crate::gpu_accessor::GpuAccessor;
use crate::ir::Instruction;
use crate::ir::TextureFlags;
use crate::structured_ir::definitions::{
    BufferDefinition, BufferLayout, MemoryDefinition, StructureField, StructureType,
    TextureDefinition,
};
use crate::structured_ir::shader_properties::ShaderProperties;
use crate::texture_handle;
use crate::translation::aggregate_type::AggregateType;
use crate::translation::handle_expr::HandleExpr;
use crate::translation::resource_reservations::ResourceReservations;

use ryujinx_common::utilities::bit_utils::div_round_up_i32;

/// Default local memory size when the shader uses local memory but size is 0.
const DEFAULT_LOCAL_MEMORY_SIZE: i32 = 128;

/// Default shared memory size when the shader uses shared memory but size is 0.
const DEFAULT_SHARED_MEMORY_SIZE: i32 = 4096;

/// Most textures that are not in arrays a stage can have for another one with a computed
/// handle to be added. Hosts only guarantee bindings for 32 of them, and unlike for the
/// others there is an alternative for these.
const MAX_TEXTURES_FOR_COMPUTED_HANDLE: usize = 24;

/// Stage name prefixes for resource naming.
const STAGE_PREFIXES: [&str; 6] = ["cp", "vp", "tcp", "tep", "gp", "fp"];

/// Texture binding key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct TextureInfo {
    cbuf_slot: i32,
    handle: i32,
    array_length: i32,
    separate: bool,
    sampler_type: SamplerType,
    format: TextureFormat,
}

/// Texture binding metadata.
#[derive(Debug, Clone, Copy)]
struct TextureMeta {
    set: i32,
    binding: i32,
    accurate_type: bool,
    sampler_type: SamplerType,
    usage_flags: TextureUsageFlags,
}

/// Manages shader resource bindings and usage tracking during translation.
#[allow(clippy::struct_excessive_bools)]
pub struct ResourceManager {
    gpu_accessor: Arc<dyn GpuAccessor>,
    stage: ShaderStage,
    stage_prefix: String,

    cb_slot_to_binding: [SetBindingPair; 32],
    sb_slot_to_binding: [SetBindingPair; 16],
    sb_slot_written: u32,

    sb_slots: HashMap<i32, i32>,
    sb_slots_reverse: HashMap<i32, i32>,

    used_constant_buffer_bindings: HashSet<i32>,

    used_textures: HashMap<TextureInfo, TextureMeta>,
    used_images: HashMap<TextureInfo, TextureMeta>,

    /// Computed texture handles, with the type of the textures that use them.
    handle_exprs: Vec<(Arc<HandleExpr>, SamplerType)>,
    /// Whether texture handles may be computed before the draw.
    computed_handles_allowed: bool,
    /// Whether there might be writes to storage buffers that are not known of yet.
    has_unknown_storage_writes: bool,

    /// Local memory identifier (or -1 if none).
    pub local_memory_id: i32,
    /// Shared memory identifier (or -1 if none).
    pub shared_memory_id: i32,
    /// Local vertex data memory id (vertex-as-compute).
    pub local_vertex_data_memory_id: i32,
    /// Local topology remap memory id (geometry-as-compute).
    pub local_topology_remap_memory_id: i32,
    /// Local vertex index (vertex rate) memory id.
    pub local_vertex_index_vertex_rate_memory_id: i32,
    /// Local vertex index (instance rate) memory id.
    pub local_vertex_index_instance_rate_memory_id: i32,
    /// Local geometry output vertex count memory id.
    pub local_geometry_output_vertex_count_memory_id: i32,
    /// Local geometry output index count memory id.
    pub local_geometry_output_index_count_memory_id: i32,
    /// Local memory id for Ampere TTU (Tree Traversal Unit) ray-query state.
    ttu_state_memory_id: i32,
    /// Whether this stage lowered any global memory op via BDA 2-level page table.
    pub uses_global_bda: bool,
    /// Whether this stage lowered any global memory store/atomic via BDA 2-level page table.
    pub uses_global_bda_write: bool,
    /// Whether this stage emulated `ViewportMask` in software geometry-shader passthrough.
    pub gp_passthrough_emulated_viewport_mask: bool,

    /// Shader properties (buffers, textures, images, memories).
    pub properties: ShaderProperties,
    /// Resource reservations (may be absent).
    pub reservations: Option<ResourceReservations>,
}

impl ResourceManager {
    /// Creates a new resource manager for the given stage.
    #[must_use]
    pub fn new(
        stage: ShaderStage,
        gpu_accessor: Arc<dyn GpuAccessor>,
        reservations: Option<ResourceReservations>,
    ) -> Self {
        let stage_prefix = get_shader_stage_prefix(stage).to_owned();

        let mut mgr = Self {
            gpu_accessor,
            stage,
            stage_prefix,
            cb_slot_to_binding: [SetBindingPair::new(-1, -1); 32],
            sb_slot_to_binding: [SetBindingPair::new(-1, -1); 16],
            sb_slot_written: 0,
            sb_slots: HashMap::new(),
            sb_slots_reverse: HashMap::new(),
            used_constant_buffer_bindings: HashSet::new(),
            used_textures: HashMap::new(),
            used_images: HashMap::new(),
            handle_exprs: Vec::new(),
            computed_handles_allowed: true,
            has_unknown_storage_writes: false,
            local_memory_id: -1,
            shared_memory_id: -1,
            local_vertex_data_memory_id: 0,
            local_topology_remap_memory_id: 0,
            local_vertex_index_vertex_rate_memory_id: 0,
            local_vertex_index_instance_rate_memory_id: 0,
            local_geometry_output_vertex_count_memory_id: 0,
            local_geometry_output_index_count_memory_id: 0,
            ttu_state_memory_id: -1,
            uses_global_bda: false,
            uses_global_bda_write: false,
            gp_passthrough_emulated_viewport_mask: false,
            properties: ShaderProperties::new(),
            reservations,
        };

        mgr.properties
            .add_or_update_constant_buffer(BufferDefinition::new(
                BufferLayout::Std140,
                0,
                SUPPORT_BUFFER_BINDING as i32,
                "support_buffer".to_owned(),
                SupportBuffer::get_structure_type(),
            ));

        mgr
    }

    /// Sets the current local memory size.
    pub fn set_current_local_memory(&mut self, mut size: i32, is_used: bool) {
        if is_used {
            if size <= 0 {
                size = DEFAULT_LOCAL_MEMORY_SIZE;
            }

            let lmem = MemoryDefinition::new(
                "local_memory".to_owned(),
                AggregateType::ARRAY.union(AggregateType::U32),
                div_round_up_i32(size, 4),
            );

            self.local_memory_id = self.properties.add_local_memory(lmem);
        } else {
            self.local_memory_id = -1;
        }
    }

    /// Sets the current shared memory size.
    pub fn set_current_shared_memory(&mut self, mut size: i32, is_used: bool) {
        if is_used {
            if size <= 0 {
                size = DEFAULT_SHARED_MEMORY_SIZE;
            }

            let smem = MemoryDefinition::new(
                "shared_memory".to_owned(),
                AggregateType::ARRAY.union(AggregateType::U32),
                div_round_up_i32(size, 4),
            );

            self.shared_memory_id = self.properties.add_shared_memory(smem);
        } else {
            self.shared_memory_id = -1;
        }
    }

    /// Sets up vertex-as-compute local memories based on stage.
    ///
    /// # Panics
    /// Panics if `reservations` is `None`.
    pub fn set_vertex_as_compute_local_memories(
        &mut self,
        stage: ShaderStage,
        input_topology: InputTopology,
    ) {
        let reservations = self
            .reservations
            .as_ref()
            .expect("reservations required for vertex-as-compute");
        let output_size = reservations.output_size_per_invocation;

        self.local_vertex_data_memory_id = self.add_memory_definition(
            "local_vertex_data",
            AggregateType::ARRAY.union(AggregateType::FP32),
            output_size,
        );

        if stage == ShaderStage::Vertex {
            self.local_vertex_index_vertex_rate_memory_id =
                self.add_memory_definition("local_vertex_index_vr", AggregateType::U32, 1);
            self.local_vertex_index_instance_rate_memory_id =
                self.add_memory_definition("local_vertex_index_ir", AggregateType::U32, 1);
        } else if stage == ShaderStage::Geometry {
            self.local_topology_remap_memory_id = self.add_memory_definition(
                "local_topology_remap",
                AggregateType::ARRAY.union(AggregateType::U32),
                input_topology.input_vertex_count() as i32,
            );

            self.local_geometry_output_vertex_count_memory_id =
                self.add_memory_definition("local_geometry_output_vertex", AggregateType::U32, 1);
            self.local_geometry_output_index_count_memory_id =
                self.add_memory_definition("local_geometry_output_index", AggregateType::U32, 1);
        }
    }

    fn add_memory_definition(
        &mut self,
        name: &str,
        mem_type: AggregateType,
        array_length: i32,
    ) -> i32 {
        self.properties.add_local_memory(MemoryDefinition::new(
            name.to_owned(),
            mem_type,
            array_length,
        ))
    }

    /// Lazily allocates a 48-word private memory array for Ampere TTU state.
    pub fn get_ttu_state_memory_id(&mut self) -> i32 {
        if self.ttu_state_memory_id < 0 {
            self.ttu_state_memory_id = self.add_memory_definition(
                "ttu_state",
                AggregateType::ARRAY.union(AggregateType::U32),
                48,
            );
        }
        self.ttu_state_memory_id
    }

    /// Allocates a scalar `U32` private (local) memory slot (used by Ampere mesh
    /// prologue/epilogue loops without touching guest GPRs or SSA phis).
    pub fn add_private_u32(&mut self, name: &str) -> i32 {
        self.add_memory_definition(name, AggregateType::U32, 1)
    }

    /// Registers the reserved `CB 1` (`VertexInfoBuffer`) and `SB 0/1/2` (`u32[]`)
    /// descriptors used by Ampere Task/Mesh compute emulation.
    pub fn setup_ampere_mesh_buffers(&mut self) {
        use crate::constants::VertexInfoBuffer;

        let Some(ref res) = self.reservations else {
            return;
        };
        let cb1_binding = res.vertex_info_constant_buffer_binding;
        let sb0_binding = res.vertex_output_storage_buffer_binding;
        let sb1_binding = res.geometry_vertex_output_storage_buffer_binding;
        let sb2_binding = res.geometry_index_output_storage_buffer_binding;

        self.properties
            .add_or_update_constant_buffer(BufferDefinition::new(
                BufferLayout::Std140,
                0,
                cb1_binding,
                "mesh_info".to_owned(),
                VertexInfoBuffer::get_structure_type(),
            ));

        let u32_array_struct = StructureType::new(vec![StructureField::new(
            AggregateType::ARRAY.union(AggregateType::U32),
            "data".to_owned(),
            0,
        )]);

        for (binding, name) in [
            (sb0_binding, "mesh_vertex_out"),
            (sb1_binding, "mesh_indirect_and_work"),
            (sb2_binding, "task_indirect_and_payload"),
        ] {
            self.properties
                .add_or_update_storage_buffer(BufferDefinition::new(
                    BufferLayout::Std430,
                    1,
                    binding,
                    name.to_owned(),
                    u32_array_struct.clone(),
                ));
        }
    }

    /// Gets (or lazily creates) the constant buffer binding for a slot.
    pub fn get_constant_buffer_binding(&mut self, slot: i32) -> i32 {
        let clamped_slot = slot.clamp(0, (self.cb_slot_to_binding.len() - 1) as i32);
        let set_and_binding = self.cb_slot_to_binding[clamped_slot as usize];
        if set_and_binding.binding >= 0 {
            return set_and_binding.binding;
        }

        let set_and_binding = self
            .gpu_accessor
            .create_constant_buffer_binding(clamped_slot);
        self.cb_slot_to_binding[clamped_slot as usize] = set_and_binding;
        let name = format!("{}_c{clamped_slot}", self.stage_prefix);
        self.add_new_constant_buffer(set_and_binding.set_index, set_and_binding.binding, &name);

        set_and_binding.binding
    }

    /// Tries to get the storage buffer binding for a given cbuf slot/offset.
    pub fn try_get_storage_buffer_binding(
        &mut self,
        sb_cb_slot: i32,
        sb_cb_offset: i32,
        write: bool,
    ) -> Option<i32> {
        let slot = self.try_get_sb_slot(sb_cb_slot as u8, sb_cb_offset as u16)?;

        let set_and_binding = self.sb_slot_to_binding[slot as usize];

        let set_and_binding = if set_and_binding.binding < 0 {
            let pair = self.gpu_accessor.create_storage_buffer_binding(slot);
            self.sb_slot_to_binding[slot as usize] = pair;
            let name = format!("{}_s{slot}", self.stage_prefix);
            self.add_new_storage_buffer(pair.set_index, pair.binding, &name);
            pair
        } else {
            set_and_binding
        };

        if write {
            self.sb_slot_written |= 1u32 << slot;
            self.properties
                .mark_storage_buffer_written(set_and_binding.binding);
        }

        Some(set_and_binding.binding)
    }

    fn try_get_sb_slot(&mut self, sb_cb_slot: u8, sb_cb_offset: u16) -> Option<i32> {
        let key = pack_sb_cb_info(i32::from(sb_cb_slot), i32::from(sb_cb_offset));

        if let Some(&slot) = self.sb_slots.get(&key) {
            return Some(slot);
        }

        let slot = self.sb_slots.len() as i32;

        if slot >= self.sb_slot_to_binding.len() as i32 {
            return None;
        }

        self.sb_slots.insert(key, slot);
        self.sb_slots_reverse.insert(slot, key);

        Some(slot)
    }

    /// Forbids textures with handles that are computed before the draw.
    pub const fn disallow_computed_handles(&mut self) {
        self.computed_handles_allowed = false;
    }

    /// Records that there might be writes to storage buffers in code that was not
    /// processed yet.
    pub const fn set_has_unknown_storage_writes(&mut self) {
        self.has_unknown_storage_writes = true;
    }

    /// Tries to look up which constant buffer slot and word offset the descriptor of
    /// a storage buffer is at, unless the shader might write to the storage buffer.
    #[must_use]
    pub fn try_get_read_only_storage_buffer_source(&self, binding: i32) -> Option<(i32, i32)> {
        if self.has_unknown_storage_writes || self.uses_global_bda_write {
            return None;
        }
        let slot = self
            .sb_slot_to_binding
            .iter()
            .position(|pair| binding >= 0 && pair.binding == binding)?;
        if self.sb_slot_written & (1u32 << slot) != 0 {
            return None;
        }
        self.sb_slots_reverse
            .get(&(slot as i32))
            .map(|&key| unpack_sb_cb_info(key))
    }

    /// Tries to look up the constant buffer slot for a given binding.
    #[must_use]
    pub fn try_get_constant_buffer_slot(&self, binding: i32) -> Option<i32> {
        for (slot, entry) in self.cb_slot_to_binding.iter().enumerate() {
            if entry.binding == binding {
                return Some(slot as i32);
            }
        }
        None
    }

    /// Gets or creates a texture or image binding.
    #[allow(clippy::too_many_arguments)]
    pub fn get_texture_or_image_binding(
        &mut self,
        inst: Instruction,
        sampler_type: SamplerType,
        format: TextureFormat,
        flags: TextureFlags,
        cbuf_slot: i32,
        handle: i32,
        array_length: i32,
        separate: bool,
    ) -> SetBindingPair {
        let masked = Instruction::from_bits_truncate(inst.opcode());
        let is_image = masked.is_image();
        let is_write = masked.is_image_store();
        let accurate_type = !masked.is_texture_query();
        let int_coords = is_image
            || flags.contains(TextureFlags::INT_COORDS)
            || masked == Instruction::TEXTURE_QUERY_SIZE;
        let coherent = flags.contains(TextureFlags::COHERENT);

        let fmt = if is_image {
            format
        } else {
            TextureFormat::Unknown
        };

        let set_and_binding = self.get_texture_or_image_binding_inner(
            cbuf_slot,
            handle,
            array_length,
            sampler_type,
            fmt,
            is_image,
            int_coords,
            is_write,
            accurate_type,
            coherent,
            separate,
        );

        // There is no place that a computed handle could be read from now to find out
        // which texture it is for.
        if !is_computed_handle(handle) {
            self.gpu_accessor.register_texture(handle, cbuf_slot);
        }

        set_and_binding
    }

    /// Gets or creates the binding for a single texture and sampler whose combined
    /// handle is computed before the draw.
    ///
    /// Also marks the constant buffers that are needed for the handle as used, as the
    /// shader itself might not need them anymore.
    ///
    /// Returns `None` if the shader has to compute the handle itself.
    pub fn try_get_computed_texture_binding(
        &mut self,
        inst: Instruction,
        sampler_type: SamplerType,
        flags: TextureFlags,
        expr: HandleExpr,
    ) -> Option<SetBindingPair> {
        if !self.computed_handles_allowed {
            return None;
        }

        // The type can't be corrected with the actual texture, so a handle that is used
        // for several types needs one binding for each of them.
        let existing = self
            .handle_exprs
            .iter()
            .position(|(other, ty)| **other == expr && *ty == sampler_type);
        let index = if let Some(index) = existing {
            index
        } else {
            let textures = self.used_textures.keys();
            if textures.filter(|info| info.array_length == 1).count()
                >= MAX_TEXTURES_FOR_COMPUTED_HANDLE
            {
                return None;
            }
            for slot in expr.cbuf_slots() {
                let binding = self.get_constant_buffer_binding(i32::from(slot));
                self.set_used_constant_buffer_binding(binding);
            }
            self.handle_exprs.push((Arc::new(expr), sampler_type));
            self.handle_exprs.len() - 1
        };

        Some(self.get_texture_or_image_binding(
            inst,
            sampler_type,
            TextureFormat::Unknown,
            flags,
            0,
            texture_handle::pack_offsets(index as i32, 0, TextureHandleType::Computed),
            1,
            false,
        ))
    }

    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::fn_params_excessive_bools
    )]
    fn get_texture_or_image_binding_inner(
        &mut self,
        cbuf_slot: i32,
        handle: i32,
        array_length: i32,
        sampler_type: SamplerType,
        format: TextureFormat,
        is_image: bool,
        int_coords: bool,
        write: bool,
        accurate_type: bool,
        coherent: bool,
        separate: bool,
    ) -> SetBindingPair {
        let mut usage_flags = TextureUsageFlags::NONE;

        if int_coords {
            usage_flags |= TextureUsageFlags::NEEDS_SCALE_VALUE;

            let base_type = SamplerType::from_bits(sampler_type.bits() & SamplerType::MASK);
            let can_scale = self.stage.supports_render_scale()
                && array_length == 1
                && !write
                && !separate
                && base_type == SamplerType::TEXTURE_2D;

            if !can_scale {
                usage_flags |= TextureUsageFlags::RES_SCALE_UNSUPPORTED;
            }
        }

        if write {
            usage_flags |= TextureUsageFlags::IMAGE_STORE;
        }

        if coherent {
            usage_flags |= TextureUsageFlags::IMAGE_COHERENT;
        }

        let key_type = if array_length > 1 {
            sampler_type
        } else {
            SamplerType::NONE
        };
        let info = TextureInfo {
            cbuf_slot,
            handle,
            array_length,
            separate,
            sampler_type: key_type,
            format,
        };
        let mut meta = TextureMeta {
            set: 0,
            binding: 0,
            accurate_type,
            sampler_type,
            usage_flags,
        };

        let dict = if is_image {
            &mut self.used_images
        } else {
            &mut self.used_textures
        };

        let (set_index, binding) = if let Some(existing) = dict.get(&info) {
            let merged = merge_texture_meta(&meta, existing);
            let si = existing.set;
            let bi = existing.binding;
            dict.insert(info, merged);
            (si, bi)
        } else {
            let extra_set = if array_length > 1 {
                self.gpu_accessor.create_extra_set()
            } else {
                -1
            };
            let (si, bi) = if extra_set >= 0 {
                // Reserved extra set for the array; binding is always 0.
                (extra_set, 0)
            } else {
                let is_buffer =
                    (sampler_type.bits() & SamplerType::MASK) == SamplerType::TEXTURE_BUFFER.bits();

                let pair = if is_image {
                    self.gpu_accessor
                        .create_image_binding(array_length, is_buffer)
                } else {
                    self.gpu_accessor
                        .create_texture_binding(array_length, is_buffer)
                };

                (pair.set_index, pair.binding)
            };

            meta.set = si;
            meta.binding = bi;
            dict.insert(info, meta);
            (si, bi)
        };

        // Build name suffix.
        let mut prefix = if is_image {
            "i".to_owned()
        } else {
            "t".to_owned()
        };

        if array_length != 1 && sampler_type != SamplerType::NONE {
            prefix.push_str(&sampler_type.short_type_name());
        }

        let name_suffix = if is_image {
            if cbuf_slot < 0 {
                format!("{prefix}_tcb_{handle:X}_{}", format.to_glsl_format())
            } else {
                format!(
                    "{prefix}_cb{cbuf_slot}_{handle:X}_{}",
                    format.to_glsl_format()
                )
            }
        } else if sampler_type == SamplerType::NONE {
            if cbuf_slot < 0 {
                format!("s_tcb_{handle:X}")
            } else {
                format!("s_cb{cbuf_slot}_{handle:X}")
            }
        } else if cbuf_slot < 0 {
            format!("{prefix}_tcb_{handle:X}")
        } else {
            format!("{prefix}_cb{cbuf_slot}_{handle:X}")
        };

        let definition = TextureDefinition::new(
            set_index,
            binding,
            array_length,
            separate,
            format!("{}_{name_suffix}", self.stage_prefix),
            meta.sampler_type,
            info.format,
            meta.usage_flags,
        );

        if is_image {
            self.properties.add_or_update_image(definition);
        } else {
            self.properties.add_or_update_texture(definition);
        }

        SetBindingPair::new(set_index, binding)
    }

    /// Updates usage flags for a texture query binding.
    pub fn set_usage_flags_for_texture_query(&mut self, binding: i32, sampler_type: SamplerType) {
        let mut selected_info = None;
        let mut selected_meta = None;

        for (&info, &meta) in &self.used_textures {
            if meta.binding == binding {
                selected_info = Some(info);
                selected_meta = Some(meta);
                break;
            }
        }

        if let (Some(info), Some(mut meta)) = (selected_info, selected_meta) {
            meta.usage_flags |= TextureUsageFlags::NEEDS_SCALE_VALUE;

            let base_type = SamplerType::from_bits(sampler_type.bits() & SamplerType::MASK);
            let can_scale = self.stage.supports_render_scale()
                && info.array_length == 1
                && !info.separate
                && base_type == SamplerType::TEXTURE_2D;

            if !can_scale {
                meta.usage_flags |= TextureUsageFlags::RES_SCALE_UNSUPPORTED;
            }

            self.used_textures.insert(info, meta);
        }
    }

    /// Records a constant buffer binding as used.
    pub fn set_used_constant_buffer_binding(&mut self, binding: i32) {
        self.used_constant_buffer_bindings.insert(binding);
    }

    /// Returns the constant buffer descriptors for used bindings.
    #[must_use]
    pub fn get_constant_buffer_descriptors(&self) -> Vec<BufferDescriptor> {
        let mut descriptors = Vec::new();

        for slot in 0..self.cb_slot_to_binding.len() {
            let pair = self.cb_slot_to_binding[slot];
            if pair.binding >= 0 && self.used_constant_buffer_bindings.contains(&pair.binding) {
                descriptors.push(BufferDescriptor::new(
                    pair.set_index,
                    pair.binding,
                    slot as u8,
                ));
            }
        }

        descriptors
    }

    /// Returns the storage buffer descriptors.
    #[must_use]
    pub fn get_storage_buffer_descriptors(&self) -> Vec<BufferDescriptor> {
        let mut descriptors = Vec::new();

        for (&key, &slot) in &self.sb_slots {
            let pair = self.sb_slot_to_binding[slot as usize];

            if pair.binding >= 0 {
                let (sb_cb_slot, sb_cb_offset) = unpack_sb_cb_info(key);
                let flags = if (self.sb_slot_written & (1u32 << slot)) != 0 {
                    BufferUsageFlags::WRITE
                } else {
                    BufferUsageFlags::NONE
                };
                descriptors.push(BufferDescriptor::with_storage(
                    pair.set_index,
                    pair.binding,
                    slot as u8,
                    sb_cb_slot as u8,
                    sb_cb_offset as u16,
                    flags,
                ));
            }
        }

        descriptors.sort_unstable_by_key(|d| (d.set, d.binding, d.slot));
        descriptors
    }

    /// Returns texture descriptors.
    #[must_use]
    pub fn get_texture_descriptors(&self, include_arrays: bool) -> Vec<TextureDescriptor> {
        let mut descriptors = get_descriptors(&self.used_textures, include_arrays);
        if !self.handle_exprs.is_empty() {
            for descriptor in &mut descriptors {
                descriptor.handle_expr = descriptor
                    .handle_expr_index()
                    .map(|index| Arc::clone(&self.handle_exprs[index as usize].0));
            }
        }
        descriptors
    }

    /// Returns image descriptors.
    #[must_use]
    pub fn get_image_descriptors(&self, include_arrays: bool) -> Vec<TextureDescriptor> {
        get_descriptors(&self.used_images, include_arrays)
    }

    /// Tries to look up cbuf slot and handle for a texture binding.
    ///
    /// There are none for a computed handle.
    #[must_use]
    pub fn try_get_cbuf_slot_and_handle_for_texture(&self, binding: i32) -> Option<(i32, i32)> {
        for (&info, &meta) in &self.used_textures {
            if meta.binding == binding && !is_computed_handle(info.handle) {
                return Some((info.cbuf_slot, info.handle));
            }
        }
        None
    }

    /// Finds the descriptor index for a texture binding.
    #[must_use]
    pub fn find_texture_descriptor_index(&self, binding: i32) -> i32 {
        find_descriptor_index(&self.get_texture_descriptors(true), binding)
    }

    /// Finds the descriptor index for an image binding.
    #[must_use]
    pub fn find_image_descriptor_index(&self, binding: i32) -> i32 {
        find_descriptor_index(&self.get_image_descriptors(true), binding)
    }

    /// Checks whether a `(set, binding)` corresponds to an array of textures/images.
    #[must_use]
    pub fn is_array_of_textures_or_images(&self, set: i32, binding: i32, is_image: bool) -> bool {
        let dict = if is_image {
            &self.used_images
        } else {
            &self.used_textures
        };

        for (&info, &meta) in dict {
            if meta.set == set && meta.binding == binding {
                return info.array_length != 1;
            }
        }

        false
    }

    fn add_new_constant_buffer(&mut self, set_index: i32, binding: i32, name: &str) {
        let buffer_type = StructureType::new(vec![StructureField::new(
            AggregateType::ARRAY
                .union(AggregateType::VECTOR4)
                .union(AggregateType::FP32),
            "data".to_owned(),
            (CONSTANT_BUFFER_SIZE / 16) as i32,
        )]);

        self.properties
            .add_or_update_constant_buffer(BufferDefinition::new(
                BufferLayout::Std140,
                set_index,
                binding,
                name.to_owned(),
                buffer_type,
            ));
    }

    fn add_new_storage_buffer(&mut self, set_index: i32, binding: i32, name: &str) {
        let buffer_type = StructureType::new(vec![StructureField::new(
            AggregateType::ARRAY.union(AggregateType::U32),
            "data".to_owned(),
            0,
        )]);

        self.properties
            .add_or_update_storage_buffer(BufferDefinition::new(
                BufferLayout::Std430,
                set_index,
                binding,
                name.to_owned(),
                buffer_type,
            ));
    }
}

/// Returns the stage prefix string.
#[must_use]
pub const fn get_shader_stage_prefix(stage: ShaderStage) -> &'static str {
    let index = stage as usize;
    if index >= STAGE_PREFIXES.len() {
        "invalid"
    } else {
        STAGE_PREFIXES[index]
    }
}

fn merge_texture_meta(meta: &TextureMeta, existing: &TextureMeta) -> TextureMeta {
    let mut merged = *meta;
    merged.set = existing.set;
    merged.binding = existing.binding;
    merged.usage_flags |= existing.usage_flags;

    if existing.accurate_type {
        merged.accurate_type = true;
        merged.sampler_type = existing.sampler_type;
    }

    merged
}

fn get_descriptors(
    used: &HashMap<TextureInfo, TextureMeta>,
    include_arrays: bool,
) -> Vec<TextureDescriptor> {
    // Without a format, the one of the bound texture is used, whatever its components are.
    let descriptor_format = |format: TextureFormat| {
        if format.is_unknown() {
            TextureFormat::Unknown
        } else {
            format
        }
    };

    let mut descriptors = Vec::new();
    let mut has_any_array = false;

    for (&info, &meta) in used {
        if info.array_length > 1 {
            has_any_array = true;
            continue;
        }

        descriptors.push(TextureDescriptor::new(
            meta.set,
            meta.binding,
            meta.sampler_type,
            descriptor_format(info.format),
            info.cbuf_slot,
            info.handle,
            info.array_length,
            info.separate,
            meta.usage_flags,
        ));
    }

    if has_any_array && include_arrays {
        for (&info, &meta) in used {
            if info.array_length <= 1 {
                continue;
            }

            descriptors.push(TextureDescriptor::new(
                meta.set,
                meta.binding,
                meta.sampler_type,
                descriptor_format(info.format),
                info.cbuf_slot,
                info.handle,
                info.array_length,
                info.separate,
                meta.usage_flags,
            ));
        }
    }

    descriptors.sort_unstable_by_key(|d| (d.array_length > 1, d.set, d.binding));
    descriptors
}

fn find_descriptor_index(array: &[TextureDescriptor], binding: i32) -> i32 {
    array
        .iter()
        .position(|x| x.binding == binding)
        .map_or(-1, |i| i as i32)
}

/// Whether a packed handle offset is for a handle that is computed before the draw.
const fn is_computed_handle(handle: i32) -> bool {
    matches!(
        texture_handle::unpack_offsets(handle),
        (_, _, TextureHandleType::Computed)
    )
}

const fn pack_sb_cb_info(sb_cb_slot: i32, sb_cb_offset: i32) -> i32 {
    sb_cb_offset | (sb_cb_slot << 16)
}

const fn unpack_sb_cb_info(key: i32) -> (i32, i32) {
    ((key >> 16) & 0xFF, key & 0xFFFF)
}
