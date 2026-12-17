// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! List of cached shader programs differing only by specialization state.

use std::sync::Arc;

use ryujinx_graphics_gal::Capabilities;

use crate::shader::{
    CachedShaderProgram, GpuChannelComputeState, GpuChannelGraphicsState, GpuChannelPoolState,
};

/// A list of [`CachedShaderProgram`]s that share the same shader code but
/// differ in specialization state.
///
/// Used inside hash table entries to find a program matching the current GPU state.
#[derive(Clone)]
pub struct ShaderSpecializationList {
    entries: Vec<Arc<CachedShaderProgram>>,
}

impl ShaderSpecializationList {
    /// Creates a new empty specialization list.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Adds a program to the list.
    pub fn add(&mut self, program: Arc<CachedShaderProgram>) {
        self.entries.push(program);
    }

    /// Returns all programs in the list.
    #[must_use]
    pub fn entries(&self) -> &[Arc<CachedShaderProgram>] {
        &self.entries
    }

    /// Tries to find an existing 3D program matching the given graphics state.
    #[must_use]
    pub fn try_find_for_graphics(
        &self,
        capabilities: &Capabilities,
        pool_state: &GpuChannelPoolState,
        graphics_state: &GpuChannelGraphicsState,
        may_convert_vtg_to_compute: bool,
        cb_use_mask_provider: &dyn Fn(bool, usize) -> u32,
    ) -> Option<Arc<CachedShaderProgram>> {
        for entry in &self.entries {
            let vertex_as_compute = entry.vertex_as_compute.is_some();
            let uses_draw_parameters = entry
                .shaders
                .get(1)
                .and_then(|s| s.as_ref())
                .and_then(|s| s.info.as_ref())
                .is_some_and(|info| info.uses_draw_parameters);

            if entry.specialization_state.matches_graphics(
                capabilities,
                pool_state,
                graphics_state,
                vertex_as_compute,
                uses_draw_parameters,
                true,
                may_convert_vtg_to_compute,
                cb_use_mask_provider,
            ) {
                return Some(Arc::clone(entry));
            }
        }
        None
    }

    /// Tries to find an existing compute program matching the given compute state.
    #[must_use]
    pub fn try_find_for_compute(
        &self,
        pool_state: &GpuChannelPoolState,
        compute_state: &GpuChannelComputeState,
        cb_use_mask_provider: &dyn Fn(bool, usize) -> u32,
    ) -> Option<Arc<CachedShaderProgram>> {
        for entry in &self.entries {
            if entry.specialization_state.matches_compute(
                pool_state,
                compute_state,
                true,
                cb_use_mask_provider,
            ) {
                return Some(Arc::clone(entry));
            }
        }
        None
    }
}

impl Default for ShaderSpecializationList {
    fn default() -> Self {
        Self::new()
    }
}

impl IntoIterator for ShaderSpecializationList {
    type Item = Arc<CachedShaderProgram>;
    type IntoIter = std::vec::IntoIter<Arc<CachedShaderProgram>>;

    fn into_iter(self) -> Self::IntoIter {
        self.entries.into_iter()
    }
}

impl<'a> IntoIterator for &'a ShaderSpecializationList {
    type Item = &'a Arc<CachedShaderProgram>;
    type IntoIter = std::slice::Iter<'a, Arc<CachedShaderProgram>>;

    fn into_iter(self) -> Self::IntoIter {
        self.entries.iter()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shader::{
        CachedShaderStage, GpuChannelComputeState, GpuChannelGraphicsState,
        ShaderSpecializationState,
    };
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

    fn make_compute_entry(has_unaligned: bool) -> Arc<CachedShaderProgram> {
        let mut cs = GpuChannelComputeState::default();
        cs.has_unaligned_storage_buffer = has_unaligned;
        let spec = ShaderSpecializationState::new_compute(&cs);
        let host = Arc::new(MockProgram) as Arc<dyn Program>;
        let shaders = vec![Some(CachedShaderStage::new(None, None, None))];
        Arc::new(CachedShaderProgram::new(host, spec, shaders))
    }

    fn make_graphics_entry(depth_mode: bool) -> Arc<CachedShaderProgram> {
        let mut gs = GpuChannelGraphicsState::default();
        gs.depth_mode = depth_mode;
        let spec = ShaderSpecializationState::new_graphics(&gs, None, None);
        let host = Arc::new(MockProgram) as Arc<dyn Program>;
        let shaders = vec![
            None,
            Some(CachedShaderStage::new(None, None, None)),
            None,
            None,
            None,
            None,
        ];
        Arc::new(CachedShaderProgram::new(host, spec, shaders))
    }

    #[test]
    fn add_and_iterate() {
        let mut list = ShaderSpecializationList::new();
        list.add(make_compute_entry(false));
        list.add(make_compute_entry(true));
        assert_eq!(list.entries().len(), 2);
    }

    #[test]
    fn find_compute_match() {
        let mut list = ShaderSpecializationList::new();
        list.add(make_compute_entry(false));
        list.add(make_compute_entry(true));

        let pool = GpuChannelPoolState::new(0, 0, 0);
        let cs = GpuChannelComputeState::default(); // has_unaligned = false

        let result = list.try_find_for_compute(&pool, &cs, &|_, _| 0);
        assert!(result.is_some());
    }

    #[test]
    fn find_compute_no_match() {
        let mut list = ShaderSpecializationList::new();
        // Only unaligned entry
        list.add(make_compute_entry(true));

        let pool = GpuChannelPoolState::new(0, 0, 0);
        let cs = GpuChannelComputeState::default(); // has_unaligned = false

        let result = list.try_find_for_compute(&pool, &cs, &|_, _| 0);
        assert!(result.is_none());
    }

    #[test]
    fn find_graphics_match() {
        let mut list = ShaderSpecializationList::new();
        list.add(make_graphics_entry(false));
        list.add(make_graphics_entry(true));

        let caps = Capabilities::default();
        let pool = GpuChannelPoolState::new(0, 0, 0);
        let mut gs = GpuChannelGraphicsState::default();
        gs.depth_mode = true;

        let result = list.try_find_for_graphics(&caps, &pool, &gs, false, &|_, _| 0);
        assert!(result.is_some());
    }
}
