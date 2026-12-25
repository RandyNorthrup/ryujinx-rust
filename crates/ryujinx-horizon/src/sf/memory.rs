// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Service-owned memory regions handed to guests as real handles.
//!
//! A service that exposes a memory block -- the `hid` npad/input shared memory,
//! the applet screenshot capture-buffer transfer memory, ... -- hands the guest a
//! handle to a region whose bytes the service maintains. The
//! [`ServerManager`](super::server::ServerManager) registers it in its handle
//! table and returns a real handle, and exposes the current bytes through
//! [`read_memory`](super::server::ServerManager::read_memory) -- the HLE analogue
//! of the guest mapping the region. This replaces the fixed fake handles the
//! input / applet services used to return.
//!
//! Ryujinx's kernel handle table holds [`KSharedMemory`] and [`KTransferMemory`]
//! uniformly; the [`MemoryKind`] only distinguishes how the guest maps the region
//! (`svcMapSharedMemory` vs `svcMapTransferMemory`).
//!
//! [`KSharedMemory`]: ryujinx_kernel::memory::KSharedMemory
//! [`KTransferMemory`]: ryujinx_kernel::memory::KTransferMemory

use std::sync::Arc;

/// The kernel object kind backing a service-owned memory region.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryKind {
    /// A `KSharedMemory` region (e.g. the `hid` input block).
    Shared,
    /// A `KTransferMemory` region (e.g. the applet capture buffer).
    Transfer,
}

/// What one guest mapping of a region already holds, so its source can rewrite
/// only the parts that changed. A fresh cursor means "nothing published yet".
#[derive(Debug, Default)]
pub struct PublishCursor {
    /// One revision per section, in an order private to the source.
    pub(crate) sections: Vec<[u64; 2]>,
}

/// The live source of a region's bytes (read on demand, since the service may
/// update the region continuously -- e.g. each input frame).
pub trait MemorySource: Send + Sync {
    /// The current contents of the region.
    fn read(&self) -> Vec<u8>;

    /// `true` if the region's contents never change after mapping (e.g. the
    /// 17 MiB shared font block), so the executor does not need to re-copy it
    /// on every tick.
    fn is_static(&self) -> bool {
        false
    }

    /// Copy the current bytes directly into `dst` (up to `min(len, dst.len())`).
    /// Implementations backed by a contiguous byte buffer can override this to
    /// avoid allocating an intermediate `Vec<u8>`.
    fn copy_into(&self, dst: &mut [u8]) {
        let bytes = self.read();
        let n = bytes.len().min(dst.len());
        dst[..n].copy_from_slice(&bytes[..n]);
    }

    /// Bring `dst` up to date, where `dst` is always the same mapping `cursor`
    /// was last used with. Large regions that change piecemeal override this to
    /// rewrite only what changed since; the default copies everything.
    fn publish_into(&self, dst: &mut [u8], cursor: &mut PublishCursor) {
        let _ = cursor;
        self.copy_into(dst);
    }
}

/// A handle to a service-owned memory region handed to a guest.
///
/// Cloning shares the same underlying source, so the service half (which updates
/// the region) and the handle-table half (which the guest reads) stay in sync.
#[derive(Clone)]
pub struct ServiceMemory {
    kind: MemoryKind,
    source: Arc<dyn MemorySource>,
}

impl ServiceMemory {
    /// Wraps a live byte `source` as a shared-memory (`KSharedMemory`) region.
    #[must_use]
    pub fn shared(source: Arc<dyn MemorySource>) -> Self {
        Self {
            kind: MemoryKind::Shared,
            source,
        }
    }

    /// Wraps a live byte `source` as a transfer-memory (`KTransferMemory`) region.
    #[must_use]
    pub fn transfer(source: Arc<dyn MemorySource>) -> Self {
        Self {
            kind: MemoryKind::Transfer,
            source,
        }
    }

    /// The kernel object kind backing the region.
    #[must_use]
    pub const fn kind(&self) -> MemoryKind {
        self.kind
    }

    /// `true` if this memory region is immutable once mapped (e.g. shared fonts).
    #[must_use]
    pub fn is_static(&self) -> bool {
        self.source.is_static()
    }

    /// The current contents of the region.
    #[must_use]
    pub fn read(&self) -> Vec<u8> {
        self.source.read()
    }

    /// Copy current contents directly into `dst`.
    pub fn copy_into(&self, dst: &mut [u8]) {
        self.source.copy_into(dst);
    }

    /// Bring the mapping `dst` up to date, rewriting only what changed since
    /// `cursor` last published to it (see [`MemorySource::publish_into`]).
    pub fn publish_into(&self, dst: &mut [u8], cursor: &mut PublishCursor) {
        self.source.publish_into(dst, cursor);
    }
}

#[cfg(test)]
mod tests {
    use super::{MemoryKind, MemorySource, ServiceMemory};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU8, Ordering};

    #[test]
    fn reads_the_live_source_each_time() {
        struct Counter(AtomicU8);
        impl MemorySource for Counter {
            fn read(&self) -> Vec<u8> {
                vec![self.0.fetch_add(1, Ordering::Relaxed)]
            }
        }
        let shm = ServiceMemory::shared(Arc::new(Counter(AtomicU8::new(0))));
        // Each read reflects the current (advancing) source state.
        assert_eq!(shm.read(), vec![0]);
        assert_eq!(shm.read(), vec![1]);
    }

    #[test]
    fn records_the_backing_kernel_object_kind() {
        struct Empty;
        impl MemorySource for Empty {
            fn read(&self) -> Vec<u8> {
                Vec::new()
            }
        }
        assert_eq!(
            ServiceMemory::shared(Arc::new(Empty)).kind(),
            MemoryKind::Shared
        );
        assert_eq!(
            ServiceMemory::transfer(Arc::new(Empty)).kind(),
            MemoryKind::Transfer
        );
    }
}
