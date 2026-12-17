// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Shared default object pools.
//!
//! Corresponds to C# `Ryujinx.Common.Pools.SharedPools`.

use super::object_pool::ObjectPool;

/// Default pool size used for shared pools.
const DEFAULT_POOL_SIZE: usize = 20;

/// Create a shared pool for any `Default + Send + Sync` type.
///
/// Each call creates a new pool; for a true singleton per type, store the
/// result in a `LazyLock` or `OnceLock`.
#[must_use]
pub fn default_pool<T: Default + Send + Sync + 'static>() -> ObjectPool<T> {
    ObjectPool::new(T::default, DEFAULT_POOL_SIZE)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_pool_creates() {
        let pool = default_pool::<Vec<u8>>();
        let v = pool.allocate();
        assert_eq!(v, [] as [u8; 0]);
        pool.release(v);
    }
}
