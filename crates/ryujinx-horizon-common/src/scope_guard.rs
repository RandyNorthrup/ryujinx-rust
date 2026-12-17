// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! RAII scope guard.
//!
//! Runs a closure when the guard is dropped. This is the Rust equivalent
//! of C# `OnScopeExit` (using `IDisposable` / `using` statements).
//!
//! Corresponds to C# `Ryujinx.Horizon.Common.OnScopeExit`.

/// A scope guard that runs a closure on drop.
///
/// # Examples
///
/// ```
/// use ryujinx_horizon_common::ScopeGuard;
///
/// let mut called = false;
/// {
///     let _guard = ScopeGuard::new(|| called = true);
///     // guard will run the closure when it goes out of scope
/// }
/// // `called` is now `true` -- but we can't assert here in a doctest
/// // because the closure borrows `called` mutably.
/// ```
pub struct ScopeGuard<F: FnOnce()> {
    action: Option<F>,
}

impl<F: FnOnce()> ScopeGuard<F> {
    /// Create a new scope guard that will run `action` on drop.
    #[must_use]
    pub const fn new(action: F) -> Self {
        Self {
            action: Some(action),
        }
    }

    /// Disarm the guard so it will not run on drop.
    pub fn disarm(&mut self) {
        self.action = None;
    }
}

impl<F: FnOnce()> Drop for ScopeGuard<F> {
    fn drop(&mut self) {
        if let Some(action) = self.action.take() {
            action();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    #[test]
    fn runs_on_drop() {
        let called = AtomicBool::new(false);
        {
            let _guard = ScopeGuard::new(|| called.store(true, Ordering::Release));
        }
        assert!(called.load(Ordering::Acquire));
    }

    #[test]
    fn disarm_prevents_run() {
        let called = AtomicBool::new(false);
        {
            let mut guard = ScopeGuard::new(|| called.store(true, Ordering::Release));
            guard.disarm();
        }
        assert!(!called.load(Ordering::Acquire));
    }

    #[test]
    fn double_disarm_is_safe() {
        let called = AtomicBool::new(false);
        {
            let mut guard = ScopeGuard::new(|| called.store(true, Ordering::Release));
            guard.disarm();
            guard.disarm(); // second disarm should be a no-op
        }
        assert!(!called.load(Ordering::Acquire));
    }

    #[test]
    fn nested_guards_run_in_reverse_order() {
        use std::sync::atomic::AtomicU32;
        let counter = AtomicU32::new(0);
        let first_order = AtomicU32::new(0);
        let second_order = AtomicU32::new(0);
        {
            let _g1 = ScopeGuard::new(|| {
                first_order.store(counter.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
            });
            let _g2 = ScopeGuard::new(|| {
                second_order.store(counter.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
            });
        }
        // g2 drops first (LIFO), then g1
        assert_eq!(second_order.load(Ordering::SeqCst), 1);
        assert_eq!(first_order.load(Ordering::SeqCst), 2);
    }
}
