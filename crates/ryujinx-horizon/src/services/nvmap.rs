// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! `nvmap` -- the NVIDIA memory-handle allocator (the core of `/dev/nvmap`).
//!
//! `nvmap` hands the guest opaque *handles* that name a chunk of GPU-accessible
//! memory: `Create` reserves a handle for a size, `Alloc` binds it to backing
//! memory, `GetId`/`FromId` exchange a process-global id (so handles can be
//! shared between channels), and `Free` releases a reference. This is the
//! handle-registry core; the `nvdrv` ioctl dispatch is a thin wrapper over it.
//!
//! Mirrors C# `Ryujinx.HLE.HOS.Services.Nv.NvDrvServices.NvMap`.

use std::collections::HashMap;

/// A single `nvmap` handle's state.
#[derive(Debug, Clone)]
pub struct NvMapHandle {
    /// Requested size in bytes (page-aligned by the guest).
    pub size: u32,
    /// Allocation alignment.
    pub align: u32,
    /// Memory kind (tiling/compression descriptor).
    pub kind: u8,
    /// Backing CPU address (set by `Alloc`).
    pub address: u64,
    /// Host1x SMMU 32-bit DMA address (assigned by `MapCommandBuffer`).
    pub dma_address: u32,
    /// Number of active `MapCommandBuffer` references holding `dma_address`.
    pub dma_map_count: u32,
    /// Whether `Alloc` has bound backing memory.
    pub allocated: bool,
    /// Reference count (duplications); the handle is freed at zero.
    dupes: u32,
}

/// Information returned when a handle's last reference is freed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NvMapFreed {
    /// The backing address that was bound (0 if never allocated).
    pub address: u64,
    /// The handle's size.
    pub size: u32,
    /// Host1x SMMU DMA address that was still mapped when freed (0 if unmapped).
    pub dma_address: u32,
}

/// The `nvmap` handle registry for one `nvdrv` session.
#[derive(Debug, Default)]
pub struct NvMap {
    handles: HashMap<u32, NvMapHandle>,
    next_handle: u32,
}

impl NvMap {
    /// Create an empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self {
            handles: HashMap::new(),
            next_handle: 0,
        }
    }

    /// Create a handle reserving `size` bytes (rounded up to 4 KiB page
    /// alignment, mirroring C# `NvMapDeviceFile.Create`). Returns the new
    /// handle. `size` of 0 or overflow is rejected (returns `None`).
    pub fn create(&mut self, size: u32) -> Option<u32> {
        const PAGE_SIZE: u32 = 0x1000;
        if size == 0 {
            return None;
        }
        let aligned = size.checked_add(PAGE_SIZE - 1)? & !(PAGE_SIZE - 1);
        self.next_handle += 1;
        let handle = self.next_handle;
        self.handles.insert(
            handle,
            NvMapHandle {
                size: aligned,
                align: 0,
                kind: 0,
                address: 0,
                dma_address: 0,
                dma_map_count: 0,
                allocated: false,
                dupes: 1,
            },
        );
        Some(handle)
    }

    /// Bind backing memory to `handle`. Returns `false` if the handle is unknown.
    /// Mirrors `Alloc`.
    pub fn alloc(&mut self, handle: u32, align: u32, kind: u8, address: u64) -> bool {
        let Some(h) = self.handles.get_mut(&handle) else {
            return false;
        };
        h.align = align.max(1);
        h.kind = kind;
        h.address = address;
        h.allocated = true;
        true
    }

    /// Get the process-global id for `handle`. Mirrors `GetId`.
    ///
    /// The id IS the handle value (C# `NvMapDeviceFile.GetId`:
    /// `arguments.Id = arguments.Handle`). This is load-bearing: the guest's
    /// `NvRmMemHandleFromId` resolves an id by looking it up **as a handle** in
    /// its process-local table (no ioctl on a hit) and returns the id itself as
    /// the handle. A separate id namespace makes the driver "import" whatever
    /// unrelated handle shares the id's number, and nvnWindowAcquireTexture's
    /// dequeued-buffer -> texture match (`surface.NvMapHandle == pool handle`)
    /// then fails for every registered texture.
    #[must_use]
    pub fn get_id(&self, handle: u32) -> Option<u32> {
        self.handles.contains_key(&handle).then_some(handle)
    }

    /// Resolve a global id back to a handle, taking a reference (`dupes += 1`).
    /// Mirrors `FromId`: the id is the handle (`arguments.Handle = arguments.Id`).
    pub fn handle_from_id(&mut self, id: u32) -> Option<u32> {
        let h = self.handles.get_mut(&id)?;
        h.dupes += 1;
        Some(id)
    }

    /// Release one reference to `handle`. When the last reference is released
    /// the handle is removed and its backing info is returned. Mirrors `Free`.
    pub fn free(&mut self, handle: u32) -> Option<NvMapFreed> {
        let h = self.handles.get_mut(&handle)?;
        if h.dupes > 1 {
            h.dupes -= 1;
            return None;
        }
        let removed = self.handles.remove(&handle)?;
        Some(NvMapFreed {
            address: removed.address,
            size: removed.size,
            dma_address: removed.dma_address,
        })
    }

    /// Look up a handle's state.
    #[must_use]
    pub fn get(&self, handle: u32) -> Option<&NvMapHandle> {
        self.handles.get(&handle)
    }

    /// Look up a handle's mutable state (e.g. to cache its Host1x DMA address).
    pub fn get_mut(&mut self, handle: u32) -> Option<&mut NvMapHandle> {
        self.handles.get_mut(&handle)
    }

    /// Number of live handles.
    #[must_use]
    pub fn len(&self) -> usize {
        self.handles.len()
    }

    /// Whether the registry has no live handles.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.handles.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::NvMap;

    #[test]
    fn create_alloc_and_query() {
        let mut nvmap = NvMap::new();
        assert!(nvmap.create(0).is_none(), "zero size rejected");

        let handle = nvmap.create(0x2000).expect("create");
        assert_eq!(nvmap.get(handle).unwrap().size, 0x2000);
        assert!(!nvmap.get(handle).unwrap().allocated);

        assert!(nvmap.alloc(handle, 0x1000, 0, 0xDEAD_0000));
        let h = nvmap.get(handle).unwrap();
        assert!(h.allocated);
        assert_eq!(h.address, 0xDEAD_0000);
        assert_eq!(h.align, 0x1000);

        assert!(!nvmap.alloc(999, 0, 0, 0), "alloc of unknown handle fails");
    }

    #[test]
    fn id_round_trip_and_sharing() {
        let mut nvmap = NvMap::new();
        let handle = nvmap.create(0x1000).unwrap();

        let id = nvmap.get_id(handle).unwrap();
        assert_ne!(id, 0);
        assert_eq!(nvmap.get_id(handle).unwrap(), id, "id is stable");

        // FromId returns the same handle and takes a reference.
        assert_eq!(nvmap.handle_from_id(id), Some(handle));
        assert!(nvmap.handle_from_id(0x00BA_DBAD).is_none());
    }

    #[test]
    fn free_respects_reference_count() {
        let mut nvmap = NvMap::new();
        let handle = nvmap.create(0x4000).unwrap();
        nvmap.alloc(handle, 0x1000, 0, 0x1_0000);
        let id = nvmap.get_id(handle).unwrap();
        nvmap.handle_from_id(id); // dupes = 2

        assert_eq!(nvmap.free(handle), None, "still referenced");
        assert_eq!(nvmap.len(), 1);

        let freed = nvmap.free(handle).expect("last reference freed");
        assert_eq!(freed.address, 0x1_0000);
        assert_eq!(freed.size, 0x4000);
        assert!(nvmap.is_empty());
        assert!(nvmap.handle_from_id(id).is_none(), "id unmapped after free");
    }

    #[test]
    fn create_rounds_size_up_to_4kib_page() {
        let mut nvmap = NvMap::new();
        let h = nvmap.create(100).expect("non-zero size");
        assert_eq!(nvmap.get(h).unwrap().size, 0x1000);
        assert!(nvmap.create(u32::MAX).is_none(), "overflow rejected");
    }
}
