// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A sorted dictionary backed by a red-black tree.
//!
//! Corresponds to C# `Ryujinx.Common.Collections.TreeDictionary`.
//! Thin wrapper around [`super::intrusive_red_black_tree::IntrusiveRedBlackTree`].

use super::intrusive_red_black_tree::IntrusiveRedBlackTree;

/// An ordered dictionary with O(log n) operations, backed by a red-black tree.
pub struct TreeDictionary<K: Ord, V> {
    inner: IntrusiveRedBlackTree<K, V>,
}

impl<K: Ord, V> Default for TreeDictionary<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Ord + std::fmt::Debug, V: std::fmt::Debug> std::fmt::Debug for TreeDictionary<K, V> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TreeDictionary")
            .field("len", &self.inner.len())
            .finish()
    }
}

impl<K: Ord, V> TreeDictionary<K, V> {
    /// Create an empty dictionary.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            inner: IntrusiveRedBlackTree::new(),
        }
    }

    /// Number of entries.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.inner.len()
    }

    /// Whether the dictionary is empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Insert or replace a key-value pair.  Returns the previous value if any.
    pub fn insert(&mut self, key: K, value: V) -> Option<V> {
        self.inner.insert(key, value)
    }

    /// Get a reference to the value for `key`.
    #[must_use]
    pub fn get(&self, key: &K) -> Option<&V> {
        self.inner.get(key)
    }

    /// Get a mutable reference to the value for `key`.
    #[must_use]
    pub fn get_mut(&mut self, key: &K) -> Option<&mut V> {
        self.inner.get_mut(key)
    }

    /// Remove the entry for `key`, returning its value.
    pub fn remove(&mut self, key: &K) -> Option<V> {
        self.inner.remove(key)
    }

    /// Check whether `key` exists.
    #[must_use]
    pub fn contains_key(&self, key: &K) -> bool {
        self.inner.contains_key(key)
    }

    /// Greatest key less than or equal to `key`.
    #[must_use]
    pub fn floor(&self, key: &K) -> Option<(&K, &V)> {
        self.inner.floor(key)
    }

    /// Smallest key greater than or equal to `key`.
    #[must_use]
    pub fn ceiling(&self, key: &K) -> Option<(&K, &V)> {
        self.inner.ceiling(key)
    }

    /// The next key after `key`.
    #[must_use]
    pub fn successor_of(&self, key: &K) -> Option<(&K, &V)> {
        self.inner.successor_of(key)
    }

    /// The previous key before `key`.
    #[must_use]
    pub fn predecessor_of(&self, key: &K) -> Option<(&K, &V)> {
        self.inner.predecessor_of(key)
    }

    /// All entries in sorted key order.
    #[must_use]
    pub fn as_sorted_vec(&self) -> Vec<(&K, &V)> {
        self.inner.as_sorted_vec()
    }

    /// All entries in breadth-first (level) order.
    #[must_use]
    pub fn as_level_order_vec(&self) -> Vec<(&K, &V)> {
        self.inner.as_level_order_vec()
    }

    /// Clear all entries.
    pub fn clear(&mut self) {
        self.inner.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_ops() {
        let mut dict = TreeDictionary::new();
        dict.insert(3, "c");
        dict.insert(1, "a");
        dict.insert(2, "b");

        assert_eq!(dict.len(), 3);
        assert_eq!(dict.get(&1), Some(&"a"));
        assert_eq!(dict.get(&2), Some(&"b"));
        assert_eq!(dict.get(&4), None);
    }

    #[test]
    fn replace() {
        let mut dict = TreeDictionary::new();
        dict.insert(1, "old");
        assert_eq!(dict.insert(1, "new"), Some("old"));
        assert_eq!(dict.get(&1), Some(&"new"));
    }

    #[test]
    fn remove_entry() {
        let mut dict = TreeDictionary::new();
        dict.insert(1, 10);
        dict.insert(2, 20);
        assert_eq!(dict.remove(&1), Some(10));
        assert!(!dict.contains_key(&1));
        assert_eq!(dict.len(), 1);
    }

    #[test]
    fn floor_ceiling() {
        let mut dict = TreeDictionary::new();
        for i in [10, 20, 30, 40, 50] {
            dict.insert(i, i * 10);
        }
        assert_eq!(dict.floor(&25), Some((&20, &200)));
        assert_eq!(dict.ceiling(&25), Some((&30, &300)));
    }

    #[test]
    fn sorted_order() {
        let mut dict = TreeDictionary::new();
        for i in [5, 3, 7, 1, 9] {
            dict.insert(i, i);
        }
        let keys: Vec<i32> = dict.as_sorted_vec().iter().map(|(k, _)| **k).collect();
        assert_eq!(keys, vec![1, 3, 5, 7, 9]);
    }

    #[test]
    fn is_empty() {
        let dict: TreeDictionary<i32, i32> = TreeDictionary::new();
        assert!(dict.is_empty());
    }

    #[test]
    fn clear_empties() {
        let mut dict = TreeDictionary::new();
        dict.insert(1, "a");
        dict.insert(2, "b");
        dict.clear();
        assert!(dict.is_empty());
        assert_eq!(dict.len(), 0);
    }

    #[test]
    fn get_mut_modifies() {
        let mut dict = TreeDictionary::new();
        dict.insert(1, 100);
        if let Some(val) = dict.get_mut(&1) {
            *val = 200;
        }
        assert_eq!(dict.get(&1), Some(&200));
    }

    #[test]
    fn successor_and_predecessor() {
        let mut dict = TreeDictionary::new();
        for i in [10, 20, 30, 40, 50] {
            dict.insert(i, i * 10);
        }
        assert_eq!(dict.successor_of(&20), Some((&30, &300)));
        assert_eq!(dict.predecessor_of(&30), Some((&20, &200)));
        assert_eq!(dict.successor_of(&50), None);
        assert_eq!(dict.predecessor_of(&10), None);
    }
}
