// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The kernel's global critical section. Mirrors C# `KCriticalSection`.
//!
//! A recursive lock the kernel takes around scheduling and object-state changes.
//! In Ryujinx it wraps a real mutex plus a recursion counter and drives a
//! scheduling pass on full release; this models the recursion bookkeeping (the
//! actual mutex is the host lock guarding the [`super::KScheduler`]).

/// A recursive critical-section lock (recursion bookkeeping).
#[derive(Debug, Default, Clone)]
pub struct KCriticalSection {
    recursion_count: i32,
}

impl KCriticalSection {
    /// Creates an unlocked critical section.
    #[must_use]
    pub const fn new() -> Self {
        Self { recursion_count: 0 }
    }

    /// Enters the critical section (recursively).
    pub const fn enter(&mut self) {
        self.recursion_count += 1;
    }

    /// Leaves the critical section, returning `true` when it becomes fully
    /// released (the recursion count reaches zero) -- the point at which the
    /// kernel would run a scheduling pass.
    pub const fn leave(&mut self) -> bool {
        if self.recursion_count == 0 {
            return true;
        }
        self.recursion_count -= 1;
        self.recursion_count == 0
    }

    /// `true` if the section is currently held.
    #[must_use]
    pub const fn is_locked(&self) -> bool {
        self.recursion_count > 0
    }

    /// Current recursion depth.
    #[must_use]
    pub const fn recursion_count(&self) -> i32 {
        self.recursion_count
    }
}

#[cfg(test)]
mod tests {
    use super::KCriticalSection;

    #[test]
    fn recursive_enter_leave() {
        let mut cs = KCriticalSection::new();
        assert!(!cs.is_locked());
        cs.enter();
        cs.enter();
        assert_eq!(cs.recursion_count(), 2);
        assert!(cs.is_locked());

        // Not fully released until the matching number of leaves.
        assert!(!cs.leave());
        assert!(cs.is_locked());
        assert!(cs.leave());
        assert!(!cs.is_locked());
    }
}
