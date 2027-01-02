// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Compute shader cache hash table.
//!
//! Wraps a [`PartitionedHashTable`] keyed by compute shader guest code.
//! Each entry is a shared [`ShaderSpecializationList`] that may contain
//! multiple compiled variants differing only by specialization state.

use std::sync::{Arc, RwLock};

use crate::shader::hash_table::PartitionedHashTable;
use crate::shader::{
    CachedShaderProgram, GpuChannelComputeState, GpuChannelPoolState, ShaderCodeAccessor,
    ShaderSpecializationList,
};

/// Shared handle to a specialization list, allowing mutation after insertion.
type SharedSpecList = Arc<RwLock<ShaderSpecializationList>>;

/// Compute shader cache hash table.
///
/// Stores compute shader programs keyed by their guest code bytes. When
/// looking up a program, it first finds the matching guest code, then
/// searches the specialization list for a variant matching the current state.
pub struct ComputeShaderCacheHashTable {
    cache: PartitionedHashTable<SharedSpecList>,
    shader_programs: Vec<Arc<CachedShaderProgram>>,
}

impl ComputeShaderCacheHashTable {
    /// Creates a new empty compute shader cache hash table.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            cache: PartitionedHashTable::new(),
            shader_programs: Vec::new(),
        }
    }

    /// Adds a program to the cache.
    ///
    /// The first shader stage's code is used as the hash table key.
    pub fn add(&mut self, program: Arc<CachedShaderProgram>) {
        let code = program.shaders[0]
            .as_ref()
            .and_then(|s| s.code.clone())
            .unwrap_or_else(|| Arc::from(Vec::new()));

        let spec_list = self
            .cache
            .get_or_add_arc(code, Arc::new(RwLock::new(ShaderSpecializationList::new())));
        spec_list.write().unwrap().add(Arc::clone(&program));
        self.shader_programs.push(program);
    }

    /// Tries to find a cached program matching the given state.
    ///
    /// Returns `Some((program, cached_guest_code))` if found, sharing the
    /// table's `Arc<[u8]>`.
    #[must_use]
    pub fn try_find(
        &self,
        code_accessor: &ShaderCodeAccessor<'_>,
        pool_state: &GpuChannelPoolState,
        compute_state: &GpuChannelComputeState,
        cb_use_mask_provider: &dyn Fn(bool, usize) -> u32,
    ) -> Option<(Arc<CachedShaderProgram>, Arc<[u8]>)> {
        let (spec_list, cached_guest_code) = self.cache.try_find_item(code_accessor)?;
        let list = spec_list.read().unwrap();
        let program = list.try_find_for_compute(pool_state, compute_state, cb_use_mask_provider)?;
        Some((program, cached_guest_code))
    }

    /// Returns all programs that have been added to the table.
    #[must_use]
    pub fn get_programs(&self) -> &[Arc<CachedShaderProgram>] {
        &self.shader_programs
    }
}

impl Default for ComputeShaderCacheHashTable {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shader::{CachedShaderStage, GpuChannelComputeState, ShaderSpecializationState};
    use ryujinx_graphics_gal::Program;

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

    fn make_compute_program(code: Vec<u8>, has_unaligned: bool) -> Arc<CachedShaderProgram> {
        let mut cs = GpuChannelComputeState::default();
        cs.has_unaligned_storage_buffer = has_unaligned;
        let spec = ShaderSpecializationState::new_compute(&cs);
        let host = Arc::new(MockProgram) as Arc<dyn Program>;
        let stage = CachedShaderStage::new(None, Some(code), None);
        let shaders = vec![Some(stage)];
        Arc::new(CachedShaderProgram::new(host, spec, shaders))
    }

    #[test]
    fn add_and_find_compute() {
        let mut table = ComputeShaderCacheHashTable::new();
        let code = vec![0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x02, 0x03, 0x04];
        table.add(make_compute_program(code.clone(), false));

        let accessor = ShaderCodeAccessor::from_bytes(code);
        let pool = GpuChannelPoolState::new(0, 0, 0);
        let cs = GpuChannelComputeState::default();

        let result = table.try_find(&accessor, &pool, &cs, &|_, _| 0);
        let (found, found_code) = result.expect("compute program found");
        assert!(Arc::ptr_eq(
            found.shaders[0].as_ref().unwrap().code.as_ref().unwrap(),
            &found_code,
        ));
    }

    #[test]
    fn find_returns_none_for_unknown_code() {
        let mut table = ComputeShaderCacheHashTable::new();
        let code = vec![0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x02, 0x03, 0x04];
        table.add(make_compute_program(code, false));

        let other_code = vec![0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08];
        let accessor = ShaderCodeAccessor::from_bytes(other_code);
        let pool = GpuChannelPoolState::new(0, 0, 0);
        let cs = GpuChannelComputeState::default();

        let result = table.try_find(&accessor, &pool, &cs, &|_, _| 0);
        assert!(result.is_none());
    }

    #[test]
    fn find_returns_none_for_state_mismatch() {
        let mut table = ComputeShaderCacheHashTable::new();
        let code = vec![0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x02, 0x03, 0x04];
        table.add(make_compute_program(code.clone(), true)); // has_unaligned = true

        let accessor = ShaderCodeAccessor::from_bytes(code);
        let pool = GpuChannelPoolState::new(0, 0, 0);
        let cs = GpuChannelComputeState::default(); // has_unaligned = false

        let result = table.try_find(&accessor, &pool, &cs, &|_, _| 0);
        assert!(result.is_none());
    }

    #[test]
    fn get_programs_returns_all() {
        let mut table = ComputeShaderCacheHashTable::new();
        let code1 = vec![0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08];
        let code2 = vec![0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F, 0x10, 0x11];
        table.add(make_compute_program(code1, false));
        table.add(make_compute_program(code2, true));

        assert_eq!(table.get_programs().len(), 2);
    }
}
