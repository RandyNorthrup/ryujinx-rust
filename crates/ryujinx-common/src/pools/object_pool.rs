// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Generic object pool with configurable capacity.
//!
//! Corresponds to C# `Ryujinx.Common.Pools.ObjectPool`.

use std::sync::Mutex;

/// A thread-safe pool of reusable objects.
///
/// Objects are created via `factory` and returned to the pool on release.
/// The pool never grows beyond `max_size` entries.
pub struct ObjectPool<T> {
    pool: Mutex<Vec<T>>,
    factory: Box<dyn Fn() -> T + Send + Sync>,
    max_size: usize,
}

impl<T> ObjectPool<T> {
    /// Create a new pool with the given factory and maximum size.
    ///
    /// Pass `usize::MAX` for an unbounded pool.
    pub fn new<F: Fn() -> T + Send + Sync + 'static>(factory: F, max_size: usize) -> Self {
        Self {
            pool: Mutex::new(Vec::new()),
            factory: Box::new(factory),
            max_size,
        }
    }

    /// Get an object from the pool, or create one if the pool is empty.
    ///
    /// # Panics
    ///
    /// Panics if the internal mutex is poisoned.
    pub fn allocate(&self) -> T {
        let mut pool = self.pool.lock().unwrap();
        pool.pop().unwrap_or_else(|| (self.factory)())
    }

    /// Return an object to the pool.  Drops it if the pool is at capacity.
    ///
    /// # Panics
    ///
    /// Panics if the internal mutex is poisoned.
    pub fn release(&self, obj: T) {
        let mut pool = self.pool.lock().unwrap();
        if pool.len() < self.max_size {
            pool.push(obj);
        }
    }

    /// Clear all pooled objects.
    ///
    /// # Panics
    ///
    /// Panics if the internal mutex is poisoned.
    pub fn clear(&self) {
        let mut pool = self.pool.lock().unwrap();
        pool.clear();
    }
}

impl<T: std::fmt::Debug> std::fmt::Debug for ObjectPool<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ObjectPool")
            .field("max_size", &self.max_size)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn allocate_creates_via_factory() {
        let counter = Arc::new(AtomicUsize::new(0));
        let c = Arc::clone(&counter);
        let pool = ObjectPool::new(move || c.fetch_add(1, Ordering::Relaxed), 10);

        let a = pool.allocate();
        let b = pool.allocate();
        assert_eq!(a, 0);
        assert_eq!(b, 1);
    }

    #[test]
    fn release_and_reuse() {
        let pool = ObjectPool::new(|| String::from("new"), 2);
        let s = pool.allocate();
        assert_eq!(s, "new");

        pool.release(String::from("reused"));
        let s2 = pool.allocate();
        assert_eq!(s2, "reused");
    }

    #[test]
    fn respects_max_size() {
        let pool = ObjectPool::new(|| 0u32, 2);
        pool.release(1);
        pool.release(2);
        pool.release(3); // should be dropped

        let a = pool.allocate();
        let b = pool.allocate();
        let c = pool.allocate(); // factory-created
        assert!(a == 2 || a == 1);
        assert!(b == 2 || b == 1);
        assert_eq!(c, 0); // from factory
    }

    #[test]
    fn clear_empties_pool() {
        let pool = ObjectPool::new(|| 42u32, 10);
        pool.release(1);
        pool.release(2);
        pool.clear();
        assert_eq!(pool.allocate(), 42);
    }
}
