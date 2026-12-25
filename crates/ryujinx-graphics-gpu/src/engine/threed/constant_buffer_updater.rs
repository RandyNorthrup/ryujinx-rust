// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Constant buffer (UBO) updater -- batches inline uniform buffer writes.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Engine.Threed.ConstantBufferUpdater`.
//!
//! Design note: In C#, this type holds references to `GpuChannel` and
//! `DeviceStateWithShadow<ThreedClassState>`. In Rust, `ThreedClassState`
//! does not implement Default (GAL enums lack zero variants), so we
//! pass the needed values (`UniformBufferState`, `MemoryManager`, etc.)
//! as method arguments instead. Callers read `UniformBufferState` from
//! state before calling, and write back offset changes after.

use std::sync::Arc;

use ryujinx_memory::range::AddressRange;

use crate::engine::guest_write_journal::GuestWriteJournal;
use crate::engine::threed::ShaderType;
use crate::engine::threed::state_structs::UniformBufferState;
use crate::memory::buffer_cache::BufferCache;
use crate::memory::buffer_manager::BufferManager;
use crate::memory::{MemoryManager, PTE_UNMAPPED};

/// Maximum number of 32-bit words cached before a flush is forced.
const UNIFORM_DATA_CACHE_SIZE: usize = 512;

/// Constant buffer updater.
///
/// Batches consecutive inline uniform buffer data writes and flushes
/// them to physical memory in a single operation when the target address
/// changes or the cache is full.
pub struct ConstantBufferUpdater {
    /// CPU address where the current batch begins.
    ub_begin_cpu_address: u64,
    /// Expected GPU VA of the next consecutive write (0 = no pending data).
    ub_follow_up_address: u64,
    /// Number of bytes batched so far.
    ub_byte_count: u64,
    /// Current write index into `ub_data`.
    ub_index: usize,
    /// Cached uniform data words.
    ub_data: [i32; UNIFORM_DATA_CACHE_SIZE],
    /// Where flushed updates are recorded.
    guest_writes: Arc<GuestWriteJournal>,
}

impl ConstantBufferUpdater {
    /// Creates a new constant buffer updater.
    #[must_use]
    pub fn new() -> Self {
        Self {
            ub_begin_cpu_address: 0,
            ub_follow_up_address: 0,
            ub_byte_count: 0,
            ub_index: 0,
            ub_data: [0i32; UNIFORM_DATA_CACHE_SIZE],
            guest_writes: Arc::default(),
        }
    }

    /// Records flushed updates in `guest_writes` from now on.
    pub fn share_guest_writes(&mut self, guest_writes: Arc<GuestWriteJournal>) {
        self.guest_writes = guest_writes;
    }

    /// Binds a uniform buffer for the vertex shader stage.
    pub fn bind_vertex(
        &mut self,
        argument: i32,
        uniform_buffer: UniformBufferState,
        memory_manager: &MemoryManager,
        buffer_manager: &mut BufferManager,
        buffer_cache: &mut BufferCache,
    ) {
        self.bind(
            argument,
            ShaderType::Vertex,
            uniform_buffer,
            memory_manager,
            buffer_manager,
            buffer_cache,
        );
    }

    /// Binds a uniform buffer for the tessellation control shader stage.
    pub fn bind_tess_control(
        &mut self,
        argument: i32,
        uniform_buffer: UniformBufferState,
        memory_manager: &MemoryManager,
        buffer_manager: &mut BufferManager,
        buffer_cache: &mut BufferCache,
    ) {
        self.bind(
            argument,
            ShaderType::TessellationControl,
            uniform_buffer,
            memory_manager,
            buffer_manager,
            buffer_cache,
        );
    }

    /// Binds a uniform buffer for the tessellation evaluation shader stage.
    pub fn bind_tess_evaluation(
        &mut self,
        argument: i32,
        uniform_buffer: UniformBufferState,
        memory_manager: &MemoryManager,
        buffer_manager: &mut BufferManager,
        buffer_cache: &mut BufferCache,
    ) {
        self.bind(
            argument,
            ShaderType::TessellationEvaluation,
            uniform_buffer,
            memory_manager,
            buffer_manager,
            buffer_cache,
        );
    }

    /// Binds a uniform buffer for the geometry shader stage.
    pub fn bind_geometry(
        &mut self,
        argument: i32,
        uniform_buffer: UniformBufferState,
        memory_manager: &MemoryManager,
        buffer_manager: &mut BufferManager,
        buffer_cache: &mut BufferCache,
    ) {
        self.bind(
            argument,
            ShaderType::Geometry,
            uniform_buffer,
            memory_manager,
            buffer_manager,
            buffer_cache,
        );
    }

    /// Binds a uniform buffer for the fragment shader stage.
    pub fn bind_fragment(
        &mut self,
        argument: i32,
        uniform_buffer: UniformBufferState,
        memory_manager: &MemoryManager,
        buffer_manager: &mut BufferManager,
        buffer_cache: &mut BufferCache,
    ) {
        self.bind(
            argument,
            ShaderType::Fragment,
            uniform_buffer,
            memory_manager,
            buffer_manager,
            buffer_cache,
        );
    }

    /// Binds a uniform buffer for the specified shader stage.
    fn bind(
        &mut self,
        argument: i32,
        shader_type: ShaderType,
        uniform_buffer: UniformBufferState,
        memory_manager: &MemoryManager,
        buffer_manager: &mut BufferManager,
        buffer_cache: &mut BufferCache,
    ) {
        let enable = (argument & 1) != 0;
        let index = ((argument >> 4) & 0x1f) as usize;
        if index >= crate::constants::TOTAL_GP_UNIFORM_BUFFERS {
            static CB_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *CB_TRACE.get_or_init(|| std::env::var_os("RYUJINX_CB_TRACE").is_some()) {
                eprintln!(
                    "[cb-hi] stage={shader_type:?} index={index} enable={enable} va={:#x} size={:#x}",
                    uniform_buffer.address.pack(),
                    uniform_buffer.size as u32
                );
            }
            return;
        }

        self.flush_ubo_dirty(memory_manager, buffer_cache);

        if enable {
            let address = uniform_buffer.address.pack();

            buffer_manager.set_graphics_uniform_buffer(
                buffer_cache,
                memory_manager,
                shader_type as usize,
                index,
                address,
                u64::from(uniform_buffer.size as u32),
            );
        } else {
            buffer_manager.set_graphics_uniform_buffer(
                buffer_cache,
                memory_manager,
                shader_type as usize,
                index,
                0,
                0,
            );
        }
    }

    /// Returns whether any inline UBO words are buffered awaiting flush.
    #[must_use]
    pub const fn has_pending_dirty(&self) -> bool {
        self.ub_follow_up_address != 0
    }

    /// Flushes any queued UBO updates to physical memory.
    pub fn flush_ubo_dirty(
        &mut self,
        memory_manager: &MemoryManager,
        buffer_cache: &mut BufferCache,
    ) {
        if self.ub_follow_up_address != 0 {
            let start_gpu_va = self.ub_follow_up_address - self.ub_byte_count;
            let data = unsafe {
                std::slice::from_raw_parts(
                    self.ub_data.as_ptr().cast::<u8>(),
                    self.ub_byte_count as usize,
                )
            };

            self.guest_writes
                .record_gpu_va(memory_manager, start_gpu_va, self.ub_byte_count);

            let same_page = (start_gpu_va ^ self.ub_follow_up_address.saturating_sub(1)) < 0x1000;
            if same_page {
                // Even when guest RAM already matches `data` (e.g. clearing a
                // GPU-written SSBO histogram back to zero via inline UBO
                // updates while guest RAM still holds the initial zeros), a
                // GPU-modified buffer must be forced dirty so the host GPU
                // buffer receives the new bytes and drops its stale GPU writes.
                if self.ub_begin_cpu_address != PTE_UNMAPPED
                    && (memory_manager
                        .physical()
                        .write_with_redundancy_check(self.ub_begin_cpu_address, data)
                        || buffer_cache
                            .is_range_modified(self.ub_begin_cpu_address, self.ub_byte_count))
                {
                    buffer_cache.force_dirty_gpu_va(
                        memory_manager,
                        start_gpu_va,
                        self.ub_byte_count,
                    );
                }
            } else {
                // Multi-page inline UBO write: write each physical sub-range
                // independently in case adjacent GPU pages are non-contiguous.
                let regions = memory_manager.get_physical_regions(start_gpu_va, self.ub_byte_count);
                let mut offset = 0usize;
                let mut any_changed = false;
                for i in 0..regions.count() {
                    let sub = regions.get_sub_range(i);
                    let len = sub.size() as usize;
                    if sub.address() != PTE_UNMAPPED
                        && len > 0
                        && (memory_manager.physical().write_with_redundancy_check(
                            sub.address(),
                            &data[offset..offset + len],
                        ) || buffer_cache.is_range_modified(sub.address(), sub.size()))
                    {
                        any_changed = true;
                    }
                    offset += len;
                }
                if any_changed {
                    buffer_cache.force_dirty_gpu_va(
                        memory_manager,
                        start_gpu_va,
                        self.ub_byte_count,
                    );
                }
            }

            self.ub_follow_up_address = 0;
            self.ub_index = 0;
        }
    }

    /// Updates the uniform buffer data with a single inline data word.
    ///
    /// Returns the number of bytes written (always 4), which the caller
    /// must add to `UniformBufferState.offset` in the device state.
    pub fn update(
        &mut self,
        argument: i32,
        uniform_buffer: &UniformBufferState,
        memory_manager: &MemoryManager,
        buffer_cache: &mut BufferCache,
    ) -> i32 {
        let address = uniform_buffer.address.pack() + u64::from(uniform_buffer.offset as u32);

        if self.ub_follow_up_address != address || self.ub_index == self.ub_data.len() {
            self.flush_ubo_dirty(memory_manager, buffer_cache);

            self.ub_byte_count = 0;
            self.ub_begin_cpu_address = memory_manager.translate(address);
        }

        self.ub_data[self.ub_index] = argument;
        self.ub_index += 1;

        self.ub_follow_up_address = address + 4;
        self.ub_byte_count += 4;

        4
    }

    /// Updates the uniform buffer data with multiple inline data words.
    ///
    /// Returns the number of bytes written (`data.len() * 4`), which the
    /// caller must add to `UniformBufferState.offset` in the device state.
    pub fn update_bulk(
        &mut self,
        data: &[i32],
        uniform_buffer: &UniformBufferState,
        memory_manager: &MemoryManager,
        buffer_cache: &mut BufferCache,
    ) -> i32 {
        let mut address = uniform_buffer.address.pack() + u64::from(uniform_buffer.offset as u32);
        let mut remaining = data;

        while !remaining.is_empty() {
            let chunk_len = remaining.len().min(self.ub_data.len());
            let chunk = &remaining[..chunk_len];
            let size = (chunk_len as u64) * 4;

            if self.ub_follow_up_address != address
                || self.ub_index + chunk_len > self.ub_data.len()
            {
                self.flush_ubo_dirty(memory_manager, buffer_cache);

                self.ub_byte_count = 0;
                self.ub_begin_cpu_address = memory_manager.translate(address);
            }

            self.ub_data[self.ub_index..self.ub_index + chunk_len].copy_from_slice(chunk);
            self.ub_index += chunk_len;

            self.ub_follow_up_address = address + size;
            self.ub_byte_count += size;

            address += size;
            remaining = &remaining[chunk_len..];
        }

        (data.len() as i32) * 4
    }
}

impl Default for ConstantBufferUpdater {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_has_no_pending_data() {
        let cb = ConstantBufferUpdater::new();
        assert_eq!(cb.ub_follow_up_address, 0);
        assert_eq!(cb.ub_index, 0);
        assert_eq!(cb.ub_byte_count, 0);
    }

    #[test]
    fn cache_size_is_512() {
        let cb = ConstantBufferUpdater::new();
        assert_eq!(cb.ub_data.len(), 512);
    }

    #[test]
    fn default_impl_works() {
        let cb = ConstantBufferUpdater::default();
        assert_eq!(cb.ub_follow_up_address, 0);
    }
}
