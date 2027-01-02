// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Graphics shader cache hash table.
//!
//! Assigns a unique monotonic ID to each distinct guest shader stage code,
//! then stores [`ShaderSpecializationList`]s keyed by the composite
//! 6-stage ID tuple. This avoids hashing the full code of every stage
//! on every lookup.

use std::collections::HashMap;
use std::sync::Arc;

use ryujinx_graphics_gal::Capabilities;
use ryujinx_graphics_shader::enums::ShaderStage;

use crate::shader::hash_table::PartitionedHashTable;
use crate::shader::{
    CachedShaderProgram, GpuChannelGraphicsState, GpuChannelPoolState, ShaderCodeAccessor,
    ShaderSpecializationList,
};

/// Cached guest code for each graphics shader stage.
#[derive(Debug, Default)]
pub struct CachedGraphicsGuestCode {
    /// Vertex A guest code.
    pub vertex_a: Option<Arc<[u8]>>,
    /// Vertex B guest code.
    pub vertex_b: Option<Arc<[u8]>>,
    /// Tessellation control guest code.
    pub tess_control: Option<Arc<[u8]>>,
    /// Tessellation evaluation guest code.
    pub tess_evaluation: Option<Arc<[u8]>>,
    /// Geometry guest code.
    pub geometry: Option<Arc<[u8]>>,
    /// Fragment guest code.
    pub fragment: Option<Arc<[u8]>>,
}

impl CachedGraphicsGuestCode {
    /// Gets cached guest code by stage index (0-based, matching `ShaderAddresses` order).
    #[must_use]
    pub fn get_by_index(&self, stage_index: usize) -> Option<&[u8]> {
        match stage_index {
            0 => self.vertex_a.as_deref(),
            1 => self.vertex_b.as_deref(),
            2 => self.tess_control.as_deref(),
            3 => self.tess_evaluation.as_deref(),
            4 => self.geometry.as_deref(),
            5 => self.fragment.as_deref(),
            _ => None,
        }
    }

    /// Sets cached guest code for a given stage index.
    fn set_by_index(&mut self, stage_index: usize, data: Arc<[u8]>) {
        match stage_index {
            0 => self.vertex_a = Some(data),
            1 => self.vertex_b = Some(data),
            2 => self.tess_control = Some(data),
            3 => self.tess_evaluation = Some(data),
            4 => self.geometry = Some(data),
            5 => self.fragment = Some(data),
            _ => {}
        }
    }
}

/// Per-stage ID cache that assigns monotonic IDs to unique shader code.
struct IdCache {
    cache: PartitionedHashTable<i32>,
    next_id: i32,
}

impl IdCache {
    const fn new() -> Self {
        Self {
            cache: PartitionedHashTable::new(),
            next_id: 0,
        }
    }

    /// Adds code and returns its unique ID.
    ///
    /// If the code already exists, returns the existing ID.
    fn add(&mut self, code: Arc<[u8]>) -> i32 {
        self.next_id += 1;
        let candidate_id = self.next_id;
        let cached_id = self.cache.get_or_add_arc(code, candidate_id);
        if cached_id != candidate_id {
            // Code already existed, roll back.
            self.next_id -= 1;
        }
        cached_id
    }

    /// Tries to find code and returns its ID and shared cached data.
    fn try_find(&self, data_accessor: &ShaderCodeAccessor<'_>) -> Option<(i32, Arc<[u8]>)> {
        self.cache.try_find_item(data_accessor)
    }
}

/// Composite key of 6 per-stage IDs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
struct IdTable {
    vertex_a_id: i32,
    vertex_b_id: i32,
    tess_control_id: i32,
    tess_evaluation_id: i32,
    geometry_id: i32,
    fragment_id: i32,
}

impl IdTable {
    /// Sets the ID for a given stage index.
    const fn set_by_index(&mut self, stage_index: usize, id: i32) {
        match stage_index {
            0 => self.vertex_a_id = id,
            1 => self.vertex_b_id = id,
            2 => self.tess_control_id = id,
            3 => self.tess_evaluation_id = id,
            4 => self.geometry_id = id,
            5 => self.fragment_id = id,
            _ => {}
        }
    }
}

/// Maps a shader stage to its index in the per-stage arrays (0..6).
///
/// Vertex A has no stage info (null info), so it's handled separately.
const fn stage_to_index(stage: ShaderStage) -> usize {
    match stage {
        ShaderStage::Vertex => 1,
        ShaderStage::TessellationControl => 2,
        ShaderStage::TessellationEvaluation => 3,
        ShaderStage::Geometry => 4,
        ShaderStage::Fragment => 5,
        // Compute shouldn't appear in a graphics cache, default to vertex_b.
        ShaderStage::Compute => 1,
    }
}

/// Graphics shader cache hash table.
///
/// Uses per-stage ID caches to assign unique IDs to each shader stage's guest
/// code, then stores specialization lists keyed by the composite 6-stage ID.
pub struct ShaderCacheHashTable {
    vertex_a_cache: IdCache,
    vertex_b_cache: IdCache,
    tess_control_cache: IdCache,
    tess_evaluation_cache: IdCache,
    geometry_cache: IdCache,
    fragment_cache: IdCache,
    shader_programs: HashMap<IdTable, ShaderSpecializationList>,
}

impl ShaderCacheHashTable {
    /// Creates a new empty graphics shader cache hash table.
    #[must_use]
    pub fn new() -> Self {
        Self {
            vertex_a_cache: IdCache::new(),
            vertex_b_cache: IdCache::new(),
            tess_control_cache: IdCache::new(),
            tess_evaluation_cache: IdCache::new(),
            geometry_cache: IdCache::new(),
            fragment_cache: IdCache::new(),
            shader_programs: HashMap::new(),
        }
    }

    /// Returns a mutable reference to the per-stage ID cache for a given stage index.
    fn cache_for_index_mut(&mut self, stage_index: usize) -> &mut IdCache {
        match stage_index {
            0 => &mut self.vertex_a_cache,
            1 => &mut self.vertex_b_cache,
            2 => &mut self.tess_control_cache,
            3 => &mut self.tess_evaluation_cache,
            4 => &mut self.geometry_cache,
            5 => &mut self.fragment_cache,
            _ => unreachable!("invalid stage index"),
        }
    }

    /// Returns a reference to the per-stage ID cache for a given stage index.
    fn cache_for_index(&self, stage_index: usize) -> &IdCache {
        match stage_index {
            0 => &self.vertex_a_cache,
            1 => &self.vertex_b_cache,
            2 => &self.tess_control_cache,
            3 => &self.tess_evaluation_cache,
            4 => &self.geometry_cache,
            5 => &self.fragment_cache,
            _ => unreachable!("invalid stage index"),
        }
    }

    /// Adds a program to the cache.
    pub fn add(&mut self, program: Arc<CachedShaderProgram>) {
        let mut id_table = IdTable::default();

        for shader in &program.shaders {
            let Some(shader) = shader else {
                continue;
            };

            let code = shader.code.clone().unwrap_or_else(|| Arc::from(Vec::new()));

            if let Some(info) = &shader.info {
                let stage_index = stage_to_index(info.stage);
                let id = self.cache_for_index_mut(stage_index).add(code);
                id_table.set_by_index(stage_index, id);
            } else {
                // No info = vertex A.
                let id = self.vertex_a_cache.add(code);
                id_table.vertex_a_id = id;
            }
        }

        let spec_list = self.shader_programs.entry(id_table).or_default();
        spec_list.add(program);
    }

    /// Tries to find a cached program matching the given state.
    ///
    /// `code_accessors` is a 6-element array of optional data accessors, one per
    /// stage (matching `ShaderAddresses` order). The caller builds these from
    /// a `MemoryManager` for each non-zero address.
    ///
    /// Even when no program match is found, the returned `guest_code` may still
    /// contain cached guest code from partial matches, avoiding memory re-reads.
    #[must_use]
    #[allow(clippy::type_complexity)]
    pub fn try_find(
        &self,
        capabilities: &Capabilities,
        pool_state: &GpuChannelPoolState,
        graphics_state: &GpuChannelGraphicsState,
        code_accessors: &[Option<&ShaderCodeAccessor<'_>>; 6],
        may_convert_vtg_to_compute: bool,
        cb_use_mask_provider: &dyn Fn(bool, usize) -> u32,
    ) -> (Option<Arc<CachedShaderProgram>>, CachedGraphicsGuestCode) {
        let mut id_table = IdTable::default();
        let mut guest_code = CachedGraphicsGuestCode::default();
        let mut all_found = true;

        for (i, accessor_opt) in code_accessors.iter().enumerate() {
            let Some(accessor) = accessor_opt else {
                // No address for this stage -- ID stays 0.
                continue;
            };

            let cache = self.cache_for_index(i);
            if let Some((id, data)) = cache.try_find(accessor) {
                id_table.set_by_index(i, id);
                guest_code.set_by_index(i, data);
            } else {
                all_found = false;
            }
        }

        if !all_found {
            return (None, guest_code);
        }

        let Some(spec_list) = self.shader_programs.get(&id_table) else {
            return (None, guest_code);
        };

        let program = spec_list.try_find_for_graphics(
            capabilities,
            pool_state,
            graphics_state,
            may_convert_vtg_to_compute,
            cb_use_mask_provider,
        );
        (program, guest_code)
    }

    /// Returns an iterator over all programs in the cache.
    pub fn get_programs(&self) -> impl Iterator<Item = &Arc<CachedShaderProgram>> {
        self.shader_programs
            .values()
            .flat_map(|list| list.entries().iter())
    }
}

impl Default for ShaderCacheHashTable {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shader::{CachedShaderStage, GpuChannelGraphicsState, ShaderSpecializationState};
    use ryujinx_graphics_gal::Program;
    use ryujinx_graphics_shader::program::ShaderProgramInfo;

    struct MockProgram;
    impl Program for MockProgram {
        fn check_program_link(&self, _blocking: bool) -> ryujinx_graphics_gal::ProgramLinkStatus {
            ryujinx_graphics_gal::ProgramLinkStatus::Success
        }
        fn get_binary(&self) -> Vec<u8> {
            Vec::new()
        }
        fn as_any(&self) -> &dyn core::any::Any {
            self
        }
    }

    fn make_stage_info(stage: ShaderStage) -> ShaderProgramInfo {
        ShaderProgramInfo {
            stage,
            ..ShaderProgramInfo::default()
        }
    }

    fn make_graphics_program(
        vertex_b_code: Vec<u8>,
        fragment_code: Vec<u8>,
    ) -> Arc<CachedShaderProgram> {
        let gs = GpuChannelGraphicsState::default();
        let spec = ShaderSpecializationState::new_graphics(&gs, None, None);
        let host = Arc::new(MockProgram) as Arc<dyn Program>;

        let shaders = vec![
            None, // VertexA
            Some(CachedShaderStage::new(
                Some(make_stage_info(ShaderStage::Vertex)),
                Some(vertex_b_code),
                None,
            )),
            None, // TessControl
            None, // TessEval
            None, // Geometry
            Some(CachedShaderStage::new(
                Some(make_stage_info(ShaderStage::Fragment)),
                Some(fragment_code),
                None,
            )),
        ];
        Arc::new(CachedShaderProgram::new(host, spec, shaders))
    }

    #[test]
    fn add_and_get_programs() {
        let mut table = ShaderCacheHashTable::new();
        let vb = vec![0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08];
        let frag = vec![0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F, 0x10, 0x11];
        table.add(make_graphics_program(vb, frag));

        let programs: Vec<_> = table.get_programs().collect();
        assert_eq!(programs.len(), 1);
    }

    #[test]
    fn add_multiple_same_code_different_spec() {
        let mut table = ShaderCacheHashTable::new();
        let vb = vec![0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08];
        let frag = vec![0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F, 0x10, 0x11];

        table.add(make_graphics_program(vb.clone(), frag.clone()));
        table.add(make_graphics_program(vb, frag));

        // Both should be in the same spec list.
        let programs: Vec<_> = table.get_programs().collect();
        assert_eq!(programs.len(), 2);
    }

    #[test]
    fn add_different_codes() {
        let mut table = ShaderCacheHashTable::new();
        let vb1 = vec![0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08];
        let frag1 = vec![0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F, 0x10, 0x11];
        let vb2 = vec![0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18];
        let frag2 = vec![0x1A, 0x1B, 0x1C, 0x1D, 0x1E, 0x1F, 0x20, 0x21];

        table.add(make_graphics_program(vb1, frag1));
        table.add(make_graphics_program(vb2, frag2));

        let programs: Vec<_> = table.get_programs().collect();
        assert_eq!(programs.len(), 2);
    }

    #[test]
    fn id_cache_deduplication() {
        let mut cache = IdCache::new();
        let code: Arc<[u8]> = Arc::from([0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x02, 0x03, 0x04]);

        let id1 = cache.add(Arc::clone(&code));
        let id2 = cache.add(code);
        assert_eq!(id1, id2);
        assert_eq!(cache.next_id, 1);
    }

    #[test]
    fn id_cache_different_codes() {
        let mut cache = IdCache::new();
        let code1: Arc<[u8]> = Arc::from([0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x02, 0x03, 0x04]);
        let code2: Arc<[u8]> = Arc::from([0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08]);

        let id1 = cache.add(code1);
        let id2 = cache.add(code2);
        assert_ne!(id1, id2);
        assert_eq!(cache.next_id, 2);
    }

    #[test]
    fn try_find_shares_stage_code_arc_with_program() {
        let mut table = ShaderCacheHashTable::new();
        let vb = vec![0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08];
        let frag = vec![0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F, 0x10, 0x11];
        let prog = make_graphics_program(vb.clone(), frag.clone());
        table.add(Arc::clone(&prog));

        let vb_acc = ShaderCodeAccessor::from_bytes(vb);
        let frag_acc = ShaderCodeAccessor::from_bytes(frag);
        let accessors = [None, Some(&vb_acc), None, None, None, Some(&frag_acc)];
        let (found, guest_code) = table.try_find(
            &Capabilities::default(),
            &GpuChannelPoolState::new(0, 0, 0),
            &GpuChannelGraphicsState::default(),
            &accessors,
            false,
            &|_, _| 0,
        );
        let found = found.expect("program found");
        assert!(Arc::ptr_eq(&prog, &found));
        assert!(Arc::ptr_eq(
            prog.shaders[1].as_ref().unwrap().code.as_ref().unwrap(),
            guest_code.vertex_b.as_ref().unwrap(),
        ));
        assert!(Arc::ptr_eq(
            prog.shaders[5].as_ref().unwrap().code.as_ref().unwrap(),
            guest_code.fragment.as_ref().unwrap(),
        ));
    }
}
