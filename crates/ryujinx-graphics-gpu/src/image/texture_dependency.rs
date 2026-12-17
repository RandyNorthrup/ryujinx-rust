// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

#![allow(dead_code)]
//! One side of a two-way dependency between texture group handles.
//!
//! Corresponds to C# `Ryujinx.Graphics.Gpu.Image.TextureDependency`.
//!
//! Dependencies always exist in pairs: `self.other` points to the paired
//! dependency in a different texture group's handle. When a handle is
//! modified, it signals through the dependency chain so the paired handle
//! knows a copy must be deferred.
//!
//! # Safety
//!
//! The `handle` raw pointer is valid as long as the owning
//! [`TextureGroupHandle`] exists. The `other` raw pointer is valid as long
//! as the paired dependency exists. Dependencies are cleaned up in
//! `TextureGroupHandle::dispose` before any handle is freed.

use std::ptr;

use super::texture_group_handle::TextureGroupHandle;

/// One side of a two-way copy dependency between two texture group handles.
pub struct TextureDependency {
    /// The handle that owns this dependency.
    handle: *const TextureGroupHandle,
    /// The other dependency linked to this one, which belongs to another handle.
    other: *const Self,
}

// SAFETY: The raw pointers target data protected by Mutex/Atomic internally,
// and lifetime is managed deterministically via dispose().
unsafe impl Send for TextureDependency {}
unsafe impl Sync for TextureDependency {}

impl TextureDependency {
    /// Create a new texture dependency owned by the given handle.
    ///
    /// `other` starts null and must be set via [`set_other`] before use.
    pub(crate) const fn new(handle: *const TextureGroupHandle) -> Self {
        Self {
            handle,
            other: ptr::null(),
        }
    }

    /// Set the paired dependency.
    pub(crate) const fn set_other(&mut self, other: *const Self) {
        self.other = other;
    }

    /// Returns the owning handle.
    pub(crate) const fn handle(&self) -> *const TextureGroupHandle {
        self.handle
    }

    /// Returns the paired dependency.
    pub(crate) const fn other(&self) -> *const Self {
        self.other
    }

    /// Signal that the owner of this dependency has been modified.
    ///
    /// This tells the other dependency's handle to defer a copy from our handle.
    ///
    /// # Safety
    ///
    /// Both `self.other` and `self.other.handle` must be valid pointers.
    pub(crate) unsafe fn signal_modified(&self) {
        // SAFETY: Guaranteed by caller -- other and other.handle are valid.
        let other = unsafe { &*self.other };
        let other_handle = unsafe { &*other.handle };
        unsafe {
            other_handle.defer_copy(self.handle);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dependency_new_has_null_other() {
        let dep = TextureDependency::new(ptr::null());
        assert!(dep.other().is_null());
        assert!(dep.handle().is_null());
    }

    #[test]
    fn dependency_set_other() {
        let mut dep_a = TextureDependency::new(ptr::null());
        let dep_b = TextureDependency::new(ptr::null());
        let ptr_b: *const TextureDependency = &raw const dep_b;
        dep_a.set_other(ptr_b);
        assert_eq!(dep_a.other(), ptr_b);
    }
}
