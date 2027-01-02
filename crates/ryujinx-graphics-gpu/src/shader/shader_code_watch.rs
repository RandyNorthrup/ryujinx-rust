// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Change detection for guest shader code.
//!
//! Looking up a cached shader by its GPU virtual address is only valid while the
//! guest keeps the same code there. Instead of comparing all of that code on
//! every lookup, [`ShaderCodeWatch`] remembers the result of one comparison for
//! as long as neither the mapping nor the memory behind it changed.

use std::sync::{Arc, Weak};

use ryujinx_memory::range::{AddressRange, MultiRange};
use ryujinx_memory::tracking::RegionHandle;

use crate::memory::MemoryManager;
use crate::memory::memory_manager::PTE_UNMAPPED;
use crate::shader::CachedShaderProgram;

/// Lookups that just compare the code before it is watched. Watching write
/// protects guest memory, which does not pay off for rarely used shaders or for
/// addresses that are remapped all the time.
const LOOKUPS_BEFORE_WATCHING: u32 = 8;

/// Watches the code behind one GPU virtual address.
#[derive(Default)]
pub struct ShaderCodeWatch {
    /// Lookups since watching was last given up.
    lookups: u32,
    /// Largest code size that was looked up so far.
    wanted_size: u64,
    /// Watched code, if any.
    watched: Option<WatchedCode>,
}

struct WatchedCode {
    /// Address space that `mapping_stamp` belongs to.
    memory_manager: Weak<MemoryManager>,
    /// Size of the watched code in bytes.
    size: u64,
    /// Physical memory holding the code.
    range: MultiRange,
    /// [`MemoryManager::snapshot_va_mapping_stamp`] for which `range` is valid.
    mapping_stamp: (u64, u64, u64),
    /// Write tracking of each part of `range`.
    handles: Vec<RegionHandle>,
    /// Untracked write generation that `compared` is valid for.
    untracked_writes: u64,
    /// Programs (by address) that were compared with the current code. Callers
    /// keep all programs of one address alive, so addresses are not reused.
    compared: Vec<(usize, bool)>,
}

impl ShaderCodeWatch {
    /// Whether the guest code at `gpu_va` still is what `program` was compiled
    /// from, calling `compare` only if that is not known already.
    pub fn is_code_equal(
        &mut self,
        memory_manager: &Arc<MemoryManager>,
        gpu_va: u64,
        program: &Arc<CachedShaderProgram>,
        compare: impl FnOnce() -> bool,
    ) -> bool {
        let size = program
            .shaders
            .first()
            .and_then(Option::as_ref)
            .and_then(|stage| stage.code.as_ref())
            .map_or(0, |code| code.len() as u64);
        if size == 0 {
            return compare();
        }

        self.wanted_size = self.wanted_size.max(size);
        let Some(watched) = self.current(memory_manager, gpu_va) else {
            return compare();
        };

        let key = Arc::as_ptr(program) as usize;
        if let Some(&(_, equal)) = watched.compared.iter().find(|&&(p, _)| p == key) {
            return equal;
        }
        let equal = compare();
        watched.compared.push((key, equal));
        equal
    }

    /// Returns the watched code, with all comparisons dropped that a change of
    /// the code might have invalidated, or `None` if it is not being watched.
    fn current(
        &mut self,
        memory_manager: &Arc<MemoryManager>,
        gpu_va: u64,
    ) -> Option<&mut WatchedCode> {
        let wanted_size = self.wanted_size;
        if self
            .watched
            .as_mut()
            .is_some_and(|w| w.size < wanted_size || !w.is_mapped_same(memory_manager, gpu_va))
        {
            self.watched = None;
        }
        if self.watched.is_none() {
            self.lookups += 1;
            if self.lookups < LOOKUPS_BEFORE_WATCHING {
                return None;
            }
            self.lookups = 0;
            self.watched = WatchedCode::new(memory_manager, gpu_va, wanted_size);
        }
        let watched = self.watched.as_mut()?;
        watched.check_writes(memory_manager);
        Some(watched)
    }
}

impl WatchedCode {
    /// Starts watching, unless part of the code is unmapped or the memory does
    /// not support it.
    fn new(memory_manager: &Arc<MemoryManager>, gpu_va: u64, size: u64) -> Option<Self> {
        // Taken before the mapping it guards is read.
        let mapping_stamp = memory_manager.snapshot_va_mapping_stamp(gpu_va, size);
        let range = memory_manager.get_physical_regions(gpu_va, size);
        let mut handles = Vec::with_capacity(range.count());
        for i in 0..range.count() {
            let sub = range.get_sub_range(i);
            if sub.address() == PTE_UNMAPPED {
                return None;
            }
            handles.push(
                memory_manager
                    .physical()
                    .begin_code_tracking(sub.address(), sub.size())?,
            );
        }
        Some(Self {
            memory_manager: Arc::downgrade(memory_manager),
            size,
            range,
            mapping_stamp,
            handles,
            untracked_writes: memory_manager.physical().untracked_write_generation(),
            compared: Vec::new(),
        })
    }

    /// Whether `gpu_va` still maps the watched memory.
    fn is_mapped_same(&mut self, memory_manager: &Arc<MemoryManager>, gpu_va: u64) -> bool {
        if !std::ptr::eq(self.memory_manager.as_ptr(), Arc::as_ptr(memory_manager)) {
            return false;
        }
        if memory_manager.is_va_mapping_unchanged(gpu_va, self.size, self.mapping_stamp) {
            return true;
        }
        // Something close by was remapped, which usually is unrelated.
        let stamp = memory_manager.snapshot_va_mapping_stamp(gpu_va, self.size);
        if memory_manager.get_physical_regions(gpu_va, self.size) != self.range {
            return false;
        }
        self.mapping_stamp = stamp;
        true
    }

    /// Drops all comparisons if the code might have been written since.
    ///
    /// Tracking is armed again before the caller gets to compare the code, so a
    /// write that arrives while it does is noticed by the next lookup. Code that
    /// shares a page with frequently written data turns volatile, and is then
    /// compared every time.
    fn check_writes(&mut self, memory_manager: &MemoryManager) {
        let untracked_writes = memory_manager.physical().untracked_write_generation();
        if self.untracked_writes == untracked_writes
            && self
                .handles
                .iter()
                .all(|handle| !handle.dirty() && !handle.is_volatile())
        {
            for handle in &self.handles {
                handle.note_clean_check();
            }
            return;
        }
        for handle in &self.handles {
            handle.reprotect(false);
        }
        self.untracked_writes = untracked_writes;
        self.compared.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::PteKind;
    use crate::memory::buffer::tests_support::make_test_deps;
    use crate::memory::physical_memory::PhysicalMemory;
    use crate::shader::{CachedShaderStage, GpuChannelComputeState, ShaderSpecializationState};
    use ryujinx_graphics_gal::{Program, ProgramLinkStatus};

    const GPU_VA: u64 = 0x8000_0000;

    struct MockProgram;
    impl Program for MockProgram {
        fn check_program_link(&self, _blocking: bool) -> ProgramLinkStatus {
            ProgramLinkStatus::Success
        }
        fn get_binary(&self) -> Vec<u8> {
            Vec::new()
        }
        fn as_any(&self) -> &dyn core::any::Any {
            self
        }
    }

    fn make_program(code: &[u8]) -> Arc<CachedShaderProgram> {
        let spec = ShaderSpecializationState::new_compute(&GpuChannelComputeState::default());
        Arc::new(CachedShaderProgram::new(
            Arc::new(MockProgram) as Arc<dyn Program>,
            spec,
            vec![Some(CachedShaderStage::new(
                None,
                Some(code.to_vec()),
                None,
            ))],
        ))
    }

    struct Fixture {
        phys: Arc<PhysicalMemory>,
        memory_manager: Arc<MemoryManager>,
        program: Arc<CachedShaderProgram>,
        watch: ShaderCodeWatch,
    }

    impl Fixture {
        fn new() -> Self {
            let (_, phys, _) = make_test_deps(0x20000);
            let code = [0x5Au8; 0x80];
            phys.write_untracked(0x4000, &code);
            let memory_manager = Arc::new(MemoryManager::new(Box::new(Arc::clone(&phys))));
            memory_manager.map(0x4000, GPU_VA, 0x1000, PteKind::Pitch);
            Self {
                phys,
                memory_manager,
                program: make_program(&code),
                watch: ShaderCodeWatch::default(),
            }
        }

        /// Looks the program up, returning `(equal, compared)`.
        fn lookup(&mut self) -> (bool, bool) {
            let mut compared = false;
            let code = self.program.shaders[0].as_ref().unwrap().code.as_deref();
            let equal =
                self.watch
                    .is_code_equal(&self.memory_manager, GPU_VA, &self.program, || {
                        compared = true;
                        Some(
                            self.memory_manager
                                .get_span_mapped(GPU_VA, 0x80, false)
                                .as_slice(),
                        ) == code
                    });
            (equal, compared)
        }

        fn start_watching(&mut self) {
            for _ in 0..LOOKUPS_BEFORE_WATCHING {
                assert_eq!(self.lookup(), (true, true));
            }
            assert_eq!(self.lookup(), (true, false));
        }
    }

    #[test]
    fn unchanged_code_is_compared_only_once() {
        let mut fx = Fixture::new();
        fx.start_watching();
        for _ in 0..100 {
            assert_eq!(fx.lookup(), (true, false));
        }
    }

    #[test]
    fn tracked_and_untracked_writes_are_noticed() {
        let mut fx = Fixture::new();
        fx.start_watching();

        // A tracked write that changes the code, and one that restores it.
        fx.phys.write_tracked_resource(0x4010, &[0; 4]);
        assert_eq!(fx.lookup(), (false, true));
        assert_eq!(fx.lookup(), (false, false));
        fx.phys.write_tracked_resource(0x4010, &[0x5A; 4]);
        assert_eq!(fx.lookup(), (true, true));

        // GPU copies write guest memory without going through tracking.
        fx.phys.write_untracked(0x4020, &[0; 4]);
        assert_eq!(fx.lookup(), (false, true));
        fx.phys.write_untracked(0x4020, &[0x5A; 4]);
        assert_eq!(fx.lookup(), (true, true));

        // Writes elsewhere do not matter.
        fx.phys.write_untracked(0x9000, &[0; 4]);
        assert_eq!(fx.lookup(), (true, false));
    }

    #[test]
    fn remapping_the_address_is_noticed() {
        let mut fx = Fixture::new();
        fx.start_watching();

        // Unrelated mappings in the same region keep the result.
        fx.memory_manager
            .map(0x8000, GPU_VA + 0x10_0000, 0x1000, PteKind::Pitch);
        assert_eq!(fx.lookup(), (true, false));

        fx.memory_manager
            .map(0x6000, GPU_VA, 0x1000, PteKind::Pitch);
        assert_eq!(fx.lookup(), (false, true));
    }

    #[test]
    fn unmapped_code_is_never_watched() {
        let mut fx = Fixture::new();
        fx.memory_manager.unmap(GPU_VA, 0x1000);
        for _ in 0..LOOKUPS_BEFORE_WATCHING * 2 {
            assert!(fx.lookup().1);
        }
    }
}
