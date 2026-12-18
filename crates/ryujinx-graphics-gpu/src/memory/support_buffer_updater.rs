// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Support buffer data updater.
//!
//! Wraps a [`BufferUpdater`] and a [`SupportBuffer`] to provide dirty-tracked
//! updates for render scales, viewport data, BGRA flags, alpha test settings,
//! and transform feedback offsets.

use crate::memory::buffer_updater::{BufferUpdater, get_element_mut};
use ryujinx_graphics_gal::Renderer;
use ryujinx_graphics_shader::constants::{
    FIELD_SIZE, RENDER_SCALE_MAX_COUNT, SupportBuffer, Vector4,
};
use std::mem;

/// Size of one `i32` in bytes.
const SIZEOF_INT: i32 = mem::size_of::<i32>() as i32;

/// Support buffer data updater.
///
/// Tracks modifications to a [`SupportBuffer`] and uploads dirty regions
/// to the GPU via a [`BufferUpdater`].
pub struct SupportBufferUpdater {
    updater: BufferUpdater,
    data: SupportBuffer,
}

impl SupportBufferUpdater {
    /// Creates a new support buffer updater with default render scales of 1.0.
    #[must_use]
    pub fn new() -> Self {
        let default_scale = Vector4 {
            x: 1.0f32,
            y: 0.0,
            z: 0.0,
            w: 0.0,
        };

        let mut me = Self {
            updater: BufferUpdater::new(),
            data: SupportBuffer {
                fragment_alpha_test: Vector4::default(),
                fragment_is_bgra: [Vector4::default(); 8],
                viewport_inverse: Vector4::default(),
                viewport_size: Vector4::default(),
                fragment_render_scale_count: Vector4::default(),
                render_scale: [default_scale; RENDER_SCALE_MAX_COUNT],
                tfe_offset: Vector4::default(),
                tfe_vertex_count: Vector4::default(),
            },
        };
        me.dirty_render_scale(0, RENDER_SCALE_MAX_COUNT as i32);
        me
    }

    /// Returns the underlying buffer handle.
    #[must_use]
    pub const fn handle(&self) -> ryujinx_graphics_gal::BufferHandle {
        self.updater.handle()
    }

    // -- private dirty helpers --

    const fn dirty_fragment_render_scale_count(&mut self) {
        self.updater.mark_dirty(
            SupportBuffer::FRAGMENT_RENDER_SCALE_COUNT_OFFSET as i32,
            SIZEOF_INT,
        );
    }

    const fn dirty_generic_field<T>(&mut self, base_offset: usize, offset: i32, count: i32) {
        let elem_size = mem::size_of::<T>() as i32;
        self.updater
            .mark_dirty(base_offset as i32 + offset * elem_size, count * elem_size);
    }

    const fn dirty_render_scale(&mut self, offset: i32, count: i32) {
        self.dirty_generic_field::<Vector4<f32>>(
            SupportBuffer::GRAPHICS_RENDER_SCALE_OFFSET,
            offset,
            count,
        );
    }

    const fn dirty_fragment_is_bgra(&mut self, offset: i32, count: i32) {
        self.dirty_generic_field::<Vector4<i32>>(
            SupportBuffer::FRAGMENT_IS_BGRA_OFFSET,
            offset,
            count,
        );
    }

    // -- public API --

    /// Sets the scale of all output render targets.
    pub fn set_render_target_scale(&mut self, scale: f32) {
        if self.data.render_scale[0].x != scale {
            self.data.render_scale[0].x = scale;
            self.dirty_render_scale(0, 1);
        }
    }

    /// Updates the render scale for a shader input texture or image.
    pub fn update_render_scale(&mut self, index: usize, scale: f32) {
        if self.data.render_scale[1 + index].x != scale {
            self.data.render_scale[1 + index].x = scale;
            self.dirty_render_scale((1 + index) as i32, 1);
        }
    }

    /// Updates the render scale fragment count.
    pub const fn update_render_scale_fragment_count(
        &mut self,
        total_count: i32,
        fragment_count: i32,
    ) {
        if fragment_count != total_count
            && fragment_count != self.data.fragment_render_scale_count.x
        {
            self.data.fragment_render_scale_count.x = fragment_count;
            self.dirty_fragment_render_scale_count();
        }
    }

    /// Sets whether the format of a render target is BGRA.
    pub fn set_render_target_is_bgra(&mut self, index: usize, is_bgra: bool) {
        let current_is_bgra = self.data.fragment_is_bgra[index].x != 0;
        if current_is_bgra != is_bgra {
            self.data.fragment_is_bgra[index].x = i32::from(is_bgra);
            self.dirty_fragment_is_bgra(index as i32, 1);
        }
    }

    /// Sets whether a viewport has transform disabled.
    pub fn set_viewport_transform_disable(
        &mut self,
        viewport_width: f32,
        viewport_height: f32,
        scale: f32,
        disable_transform: bool,
    ) {
        let disable_transform_f = if disable_transform { 1.0f32 } else { 0.0f32 };
        if self.data.viewport_inverse.w != disable_transform_f || disable_transform {
            let new_inv = Vector4 {
                x: scale * 2.0 / viewport_width,
                y: scale * 2.0 / viewport_height,
                z: 1.0,
                w: disable_transform_f,
            };
            if self.data.viewport_inverse != new_inv {
                self.data.viewport_inverse = new_inv;
                self.updater.mark_dirty(
                    SupportBuffer::VIEWPORT_INVERSE_OFFSET as i32,
                    FIELD_SIZE as i32,
                );
            }
        }
    }

    /// Sets the viewport size.
    pub fn set_viewport_size(&mut self, viewport_width: f32, viewport_height: f32) {
        if self.data.viewport_size.x != viewport_width
            || self.data.viewport_size.y != viewport_height
        {
            self.data.viewport_size = Vector4 {
                x: viewport_width,
                y: viewport_height,
                z: 1.0,
                w: 0.0,
            };
            self.updater.mark_dirty(
                SupportBuffer::VIEWPORT_SIZE_OFFSET as i32,
                FIELD_SIZE as i32,
            );
        }
    }

    /// Sets the transform feedback buffer offset.
    pub fn set_tfe_offset(&mut self, buffer_index: usize, offset: i32) {
        let current = get_element_mut(&mut self.data.tfe_offset, buffer_index);
        if *current != offset {
            *current = offset;
            self.updater.mark_dirty(
                SupportBuffer::TFE_OFFSET_OFFSET as i32 + (buffer_index as i32) * SIZEOF_INT,
                SIZEOF_INT,
            );
        }
    }

    /// Sets the vertex count for transform feedback emulation.
    pub const fn set_tfe_vertex_count(&mut self, vertex_count: i32) {
        if self.data.tfe_vertex_count.x != vertex_count {
            self.data.tfe_vertex_count.x = vertex_count;
            self.updater
                .mark_dirty(SupportBuffer::TFE_VERTEX_COUNT_OFFSET as i32, SIZEOF_INT);
        }
    }

    /// Submits all pending buffer updates to the GPU.
    pub fn commit<R: Renderer>(&mut self, renderer: &R) {
        let bytes = unsafe {
            std::slice::from_raw_parts(
                (&raw const self.data).cast::<u8>(),
                mem::size_of::<SupportBuffer>(),
            )
        };
        self.updater
            .commit(renderer, bytes, SupportBuffer::BINDING as i32);
    }

    /// Destroys the backing buffer.
    pub fn dispose<R: Renderer>(&mut self, renderer: &R) {
        self.updater.dispose(renderer);
    }
}

impl Default for SupportBufferUpdater {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_has_default_render_scale() {
        let u = SupportBufferUpdater::new();
        // All render scales init to 1.0
        for i in 0..RENDER_SCALE_MAX_COUNT {
            assert_eq!(u.data.render_scale[i].x, 1.0);
        }
    }

    #[test]
    fn set_render_target_scale() {
        let mut u = SupportBufferUpdater::new();
        u.set_render_target_scale(2.0);
        assert_eq!(u.data.render_scale[0].x, 2.0);
    }

    #[test]
    fn update_render_scale() {
        let mut u = SupportBufferUpdater::new();
        u.update_render_scale(0, 0.5);
        assert_eq!(u.data.render_scale[1].x, 0.5);
    }

    #[test]
    fn update_render_scale_no_change() {
        let mut u = SupportBufferUpdater::new();
        // Default is 1.0, set to same value
        u.update_render_scale(0, 1.0);
        // Still 1.0
        assert_eq!(u.data.render_scale[1].x, 1.0);
    }

    #[test]
    fn update_render_scale_fragment_count() {
        let mut u = SupportBufferUpdater::new();
        u.update_render_scale_fragment_count(10, 5);
        assert_eq!(u.data.fragment_render_scale_count.x, 5);
    }

    #[test]
    fn update_render_scale_fragment_count_same_as_total_no_update() {
        let mut u = SupportBufferUpdater::new();
        // When fragment_count == total_count, no update
        u.update_render_scale_fragment_count(10, 10);
        assert_eq!(u.data.fragment_render_scale_count.x, 0);
    }

    #[test]
    fn set_render_target_is_bgra() {
        let mut u = SupportBufferUpdater::new();
        u.set_render_target_is_bgra(0, true);
        assert_eq!(u.data.fragment_is_bgra[0].x, 1);
        u.set_render_target_is_bgra(0, false);
        assert_eq!(u.data.fragment_is_bgra[0].x, 0);
    }

    #[test]
    fn set_viewport_transform_disable() {
        let mut u = SupportBufferUpdater::new();
        u.set_viewport_transform_disable(1920.0, 1080.0, 1.0, true);
        assert_eq!(u.data.viewport_inverse.w, 1.0);
        let expected_x = 2.0 / 1920.0;
        assert!((u.data.viewport_inverse.x - expected_x).abs() < 1e-6);
    }

    #[test]
    fn set_viewport_size() {
        let mut u = SupportBufferUpdater::new();
        u.set_viewport_size(1280.0, 720.0);
        assert_eq!(u.data.viewport_size.x, 1280.0);
        assert_eq!(u.data.viewport_size.y, 720.0);
    }

    #[test]
    fn set_viewport_size_no_change() {
        let mut u = SupportBufferUpdater::new();
        u.set_viewport_size(1280.0, 720.0);
        // Set same value again - no change
        u.set_viewport_size(1280.0, 720.0);
        assert_eq!(u.data.viewport_size.x, 1280.0);
    }

    #[test]
    fn set_tfe_offset() {
        let mut u = SupportBufferUpdater::new();
        u.set_tfe_offset(0, 64);
        assert_eq!(u.data.tfe_offset.x, 64);
        u.set_tfe_offset(2, 128);
        assert_eq!(u.data.tfe_offset.z, 128);
    }

    #[test]
    fn set_tfe_vertex_count() {
        let mut u = SupportBufferUpdater::new();
        u.set_tfe_vertex_count(1000);
        assert_eq!(u.data.tfe_vertex_count.x, 1000);
    }

    #[test]
    fn struct_size_expected() {
        // fragment_alpha_test(16) + fragment_is_bgra(8*16=128) + viewport_inverse(16)
        // + viewport_size(16) + fragment_render_scale_count(16)
        // + render_scale(73*16=1168) + tfe_offset(16) + tfe_vertex_count(16)
        // = 16 + 128 + 16 + 16 + 16 + 1168 + 16 + 16 = 1392
        assert_eq!(mem::size_of::<SupportBuffer>(), 1392);
    }

    #[test]
    fn offsets_are_correct() {
        assert_eq!(SupportBuffer::FRAGMENT_ALPHA_TEST_OFFSET, 0);
        assert_eq!(SupportBuffer::FRAGMENT_IS_BGRA_OFFSET, 16);
        assert_eq!(SupportBuffer::VIEWPORT_INVERSE_OFFSET, 16 + 128);
        assert_eq!(SupportBuffer::VIEWPORT_SIZE_OFFSET, 16 + 128 + 16);
        assert_eq!(
            SupportBuffer::FRAGMENT_RENDER_SCALE_COUNT_OFFSET,
            16 + 128 + 16 + 16
        );
        assert_eq!(
            SupportBuffer::GRAPHICS_RENDER_SCALE_OFFSET,
            16 + 128 + 16 + 16 + 16
        );
        assert_eq!(
            SupportBuffer::TFE_OFFSET_OFFSET,
            16 + 128 + 16 + 16 + 16 + 73 * 16
        );
        assert_eq!(
            SupportBuffer::TFE_VERTEX_COUNT_OFFSET,
            16 + 128 + 16 + 16 + 16 + 73 * 16 + 16
        );
    }
}
