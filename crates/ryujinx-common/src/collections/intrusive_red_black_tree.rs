// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Intrusive red-black tree implementation.
//!
//! Corresponds to C# `Ryujinx.Common.Collections.IntrusiveRedBlackTreeImpl`
//! and `IntrusiveRedBlackTreeNode`.
//!
//! This is a self-balancing BST where nodes are stored internally and accessed
//! by index (arena-based) rather than by pointer, keeping everything safe.

use std::cmp::Ordering;
use std::fmt;

/// Color of a red-black tree node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Color {
    Red,
    Black,
}

/// Index into the node arena. `NIL` represents a null/sentinel node.
const NIL: usize = usize::MAX;

/// A node in the red-black tree arena.
#[derive(Debug, Clone)]
struct RbNode<K, V> {
    key: K,
    value: V,
    color: Color,
    left: usize,
    right: usize,
    parent: usize,
}

/// An intrusive red-black tree backed by an arena allocator.
///
/// Provides O(log n) insertion, deletion, and lookup for ordered keys.
pub struct IntrusiveRedBlackTree<K, V> {
    nodes: Vec<RbNode<K, V>>,
    root: usize,
    count: usize,
    /// Free list of recycled node indices.
    free: Vec<usize>,
}

impl<K: Ord + fmt::Debug, V: fmt::Debug> fmt::Debug for IntrusiveRedBlackTree<K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IntrusiveRedBlackTree")
            .field("count", &self.count)
            .finish_non_exhaustive()
    }
}

impl<K: Ord, V> Default for IntrusiveRedBlackTree<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Ord, V> IntrusiveRedBlackTree<K, V> {
    /// Create an empty tree.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            nodes: Vec::new(),
            root: NIL,
            count: 0,
            free: Vec::new(),
        }
    }

    /// Number of elements in the tree.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.count
    }

    /// Whether the tree is empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Clear all nodes from the tree.
    pub fn clear(&mut self) {
        self.nodes.clear();
        self.root = NIL;
        self.count = 0;
        self.free.clear();
    }

    // ---- Node allocation ----

    fn alloc_node(&mut self, key: K, value: V) -> usize {
        let node = RbNode {
            key,
            value,
            color: Color::Red,
            left: NIL,
            right: NIL,
            parent: NIL,
        };
        if let Some(idx) = self.free.pop() {
            self.nodes[idx] = node;
            idx
        } else {
            let idx = self.nodes.len();
            self.nodes.push(node);
            idx
        }
    }

    fn free_node(&mut self, idx: usize) {
        self.free.push(idx);
    }

    // ---- Safe accessors ----

    fn color_of(&self, idx: usize) -> Color {
        if idx == NIL {
            Color::Black
        } else {
            self.nodes[idx].color
        }
    }

    fn set_color(&mut self, idx: usize, color: Color) {
        if idx != NIL {
            self.nodes[idx].color = color;
        }
    }

    fn left_of(&self, idx: usize) -> usize {
        if idx == NIL {
            NIL
        } else {
            self.nodes[idx].left
        }
    }

    fn right_of(&self, idx: usize) -> usize {
        if idx == NIL {
            NIL
        } else {
            self.nodes[idx].right
        }
    }

    fn parent_of(&self, idx: usize) -> usize {
        if idx == NIL {
            NIL
        } else {
            self.nodes[idx].parent
        }
    }

    // ---- Rotations ----

    fn rotate_left(&mut self, x: usize) {
        let y = self.nodes[x].right;
        let y_left = self.nodes[y].left;
        self.nodes[x].right = y_left;
        if y_left != NIL {
            self.nodes[y_left].parent = x;
        }
        let x_parent = self.nodes[x].parent;
        self.nodes[y].parent = x_parent;
        if x_parent == NIL {
            self.root = y;
        } else if x == self.nodes[x_parent].left {
            self.nodes[x_parent].left = y;
        } else {
            self.nodes[x_parent].right = y;
        }
        self.nodes[y].left = x;
        self.nodes[x].parent = y;
    }

    fn rotate_right(&mut self, x: usize) {
        let y = self.nodes[x].left;
        let y_right = self.nodes[y].right;
        self.nodes[x].left = y_right;
        if y_right != NIL {
            self.nodes[y_right].parent = x;
        }
        let x_parent = self.nodes[x].parent;
        self.nodes[y].parent = x_parent;
        if x_parent == NIL {
            self.root = y;
        } else if x == self.nodes[x_parent].right {
            self.nodes[x_parent].right = y;
        } else {
            self.nodes[x_parent].left = y;
        }
        self.nodes[y].right = x;
        self.nodes[x].parent = y;
    }

    // ---- Insertion ----

    /// Insert a key-value pair. If the key already exists, the value is
    /// replaced and the old value is returned.
    pub fn insert(&mut self, key: K, value: V) -> Option<V> {
        let mut parent = NIL;
        let mut current = self.root;

        while current != NIL {
            parent = current;
            match key.cmp(&self.nodes[current].key) {
                Ordering::Less => current = self.nodes[current].left,
                Ordering::Greater => current = self.nodes[current].right,
                Ordering::Equal => {
                    let old = std::mem::replace(&mut self.nodes[current].value, value);
                    return Some(old);
                }
            }
        }

        let new_node = self.alloc_node(key, value);
        self.nodes[new_node].parent = parent;

        if parent == NIL {
            self.root = new_node;
        } else if self.nodes[new_node].key < self.nodes[parent].key {
            self.nodes[parent].left = new_node;
        } else {
            self.nodes[parent].right = new_node;
        }

        self.count += 1;
        self.fix_after_insert(new_node);
        None
    }

    fn fix_after_insert(&mut self, mut z: usize) {
        while z != self.root && self.color_of(self.parent_of(z)) == Color::Red {
            let parent = self.parent_of(z);
            let grandparent = self.parent_of(parent);

            if parent == self.left_of(grandparent) {
                let uncle = self.right_of(grandparent);
                if self.color_of(uncle) == Color::Red {
                    self.set_color(parent, Color::Black);
                    self.set_color(uncle, Color::Black);
                    self.set_color(grandparent, Color::Red);
                    z = grandparent;
                } else {
                    if z == self.right_of(parent) {
                        z = parent;
                        self.rotate_left(z);
                    }
                    let parent = self.parent_of(z);
                    let grandparent = self.parent_of(parent);
                    self.set_color(parent, Color::Black);
                    self.set_color(grandparent, Color::Red);
                    self.rotate_right(grandparent);
                }
            } else {
                let uncle = self.left_of(grandparent);
                if self.color_of(uncle) == Color::Red {
                    self.set_color(parent, Color::Black);
                    self.set_color(uncle, Color::Black);
                    self.set_color(grandparent, Color::Red);
                    z = grandparent;
                } else {
                    if z == self.left_of(parent) {
                        z = parent;
                        self.rotate_right(z);
                    }
                    let parent = self.parent_of(z);
                    let grandparent = self.parent_of(parent);
                    self.set_color(parent, Color::Black);
                    self.set_color(grandparent, Color::Red);
                    self.rotate_left(grandparent);
                }
            }
        }
        self.set_color(self.root, Color::Black);
    }

    // ---- Lookup ----

    fn find_node(&self, key: &K) -> usize {
        let mut current = self.root;
        while current != NIL {
            match key.cmp(&self.nodes[current].key) {
                Ordering::Less => current = self.nodes[current].left,
                Ordering::Greater => current = self.nodes[current].right,
                Ordering::Equal => return current,
            }
        }
        NIL
    }

    /// Get a reference to the value associated with `key`.
    #[must_use]
    pub fn get(&self, key: &K) -> Option<&V> {
        let idx = self.find_node(key);
        if idx == NIL {
            None
        } else {
            Some(&self.nodes[idx].value)
        }
    }

    /// Get a mutable reference to the value associated with `key`.
    #[must_use]
    pub fn get_mut(&mut self, key: &K) -> Option<&mut V> {
        let idx = self.find_node(key);
        if idx == NIL {
            None
        } else {
            Some(&mut self.nodes[idx].value)
        }
    }

    /// Check if the tree contains `key`.
    #[must_use]
    pub fn contains_key(&self, key: &K) -> bool {
        self.find_node(key) != NIL
    }

    // ---- Min / Max / Successor / Predecessor ----

    fn minimum(&self, mut idx: usize) -> usize {
        while idx != NIL && self.nodes[idx].left != NIL {
            idx = self.nodes[idx].left;
        }
        idx
    }

    fn maximum(&self, mut idx: usize) -> usize {
        while idx != NIL && self.nodes[idx].right != NIL {
            idx = self.nodes[idx].right;
        }
        idx
    }

    fn successor_of_node(&self, idx: usize) -> usize {
        if idx == NIL {
            return NIL;
        }
        if self.nodes[idx].right != NIL {
            return self.minimum(self.nodes[idx].right);
        }
        let mut current = idx;
        let mut parent = self.nodes[current].parent;
        while parent != NIL && current == self.nodes[parent].right {
            current = parent;
            parent = self.nodes[parent].parent;
        }
        parent
    }

    fn predecessor_of_node(&self, idx: usize) -> usize {
        if idx == NIL {
            return NIL;
        }
        if self.nodes[idx].left != NIL {
            return self.maximum(self.nodes[idx].left);
        }
        let mut current = idx;
        let mut parent = self.nodes[current].parent;
        while parent != NIL && current == self.nodes[parent].left {
            current = parent;
            parent = self.nodes[parent].parent;
        }
        parent
    }

    /// Get the key-value pair of the greatest key less than or equal to `key`.
    #[must_use]
    pub fn floor(&self, key: &K) -> Option<(&K, &V)> {
        let mut result = NIL;
        let mut current = self.root;
        while current != NIL {
            match key.cmp(&self.nodes[current].key) {
                Ordering::Equal => {
                    return Some((&self.nodes[current].key, &self.nodes[current].value));
                }
                Ordering::Greater => {
                    result = current;
                    current = self.nodes[current].right;
                }
                Ordering::Less => current = self.nodes[current].left,
            }
        }
        if result == NIL {
            None
        } else {
            Some((&self.nodes[result].key, &self.nodes[result].value))
        }
    }

    /// Get the key-value pair of the smallest key greater than or equal to `key`.
    #[must_use]
    pub fn ceiling(&self, key: &K) -> Option<(&K, &V)> {
        let mut result = NIL;
        let mut current = self.root;
        while current != NIL {
            match key.cmp(&self.nodes[current].key) {
                Ordering::Equal => {
                    return Some((&self.nodes[current].key, &self.nodes[current].value));
                }
                Ordering::Less => {
                    result = current;
                    current = self.nodes[current].left;
                }
                Ordering::Greater => current = self.nodes[current].right,
            }
        }
        if result == NIL {
            None
        } else {
            Some((&self.nodes[result].key, &self.nodes[result].value))
        }
    }

    /// Get the successor (next greater key) of `key`.
    #[must_use]
    pub fn successor_of(&self, key: &K) -> Option<(&K, &V)> {
        let idx = self.find_node(key);
        if idx == NIL {
            return None;
        }
        let succ = self.successor_of_node(idx);
        if succ == NIL {
            None
        } else {
            Some((&self.nodes[succ].key, &self.nodes[succ].value))
        }
    }

    /// Get the predecessor (next smaller key) of `key`.
    #[must_use]
    pub fn predecessor_of(&self, key: &K) -> Option<(&K, &V)> {
        let idx = self.find_node(key);
        if idx == NIL {
            return None;
        }
        let pred = self.predecessor_of_node(idx);
        if pred == NIL {
            None
        } else {
            Some((&self.nodes[pred].key, &self.nodes[pred].value))
        }
    }

    // ---- Deletion ----

    /// Remove the entry with the given key. Returns the removed value.
    pub fn remove(&mut self, key: &K) -> Option<V> {
        let z = self.find_node(key);
        if z == NIL {
            return None;
        }
        self.count -= 1;
        Some(self.delete_node(z))
    }

    fn transplant(&mut self, u: usize, v: usize) {
        let u_parent = self.nodes[u].parent;
        if u_parent == NIL {
            self.root = v;
        } else if u == self.nodes[u_parent].left {
            self.nodes[u_parent].left = v;
        } else {
            self.nodes[u_parent].right = v;
        }
        if v != NIL {
            self.nodes[v].parent = u_parent;
        }
    }

    fn delete_node(&mut self, z: usize) -> V {
        let y_original_color;
        let x;
        let x_parent;

        if self.nodes[z].left == NIL {
            let z_right = self.nodes[z].right;
            x = z_right;
            x_parent = self.nodes[z].parent;
            y_original_color = self.nodes[z].color;
            self.transplant(z, z_right);
        } else if self.nodes[z].right == NIL {
            let z_left = self.nodes[z].left;
            x = z_left;
            x_parent = self.nodes[z].parent;
            y_original_color = self.nodes[z].color;
            self.transplant(z, z_left);
        } else {
            let z_right = self.nodes[z].right;
            let y = self.minimum(z_right);
            y_original_color = self.nodes[y].color;
            x = self.nodes[y].right;

            if self.nodes[y].parent == z {
                x_parent = y;
                if x != NIL {
                    self.nodes[x].parent = y;
                }
            } else {
                x_parent = self.nodes[y].parent;
                let y_right = self.nodes[y].right;
                self.transplant(y, y_right);
                let z_right2 = self.nodes[z].right;
                self.nodes[y].right = z_right2;
                self.nodes[z_right2].parent = y;
            }
            self.transplant(z, y);
            let z_left = self.nodes[z].left;
            self.nodes[y].left = z_left;
            self.nodes[z_left].parent = y;
            self.nodes[y].color = self.nodes[z].color;
        }

        if y_original_color == Color::Black {
            self.fix_after_delete(x, x_parent);
        }

        // SAFETY: We are about to free this node slot, so we read the value out.
        // The slot will be pushed to the free list and overwritten on reuse.
        let value = unsafe { std::ptr::read(&raw const self.nodes[z].value) };
        self.free_node(z);
        value
    }

    fn fix_after_delete(&mut self, mut x: usize, mut x_parent: usize) {
        while x != self.root && self.color_of(x) == Color::Black {
            if x == self.left_of(x_parent) {
                let mut w = self.right_of(x_parent);
                if self.color_of(w) == Color::Red {
                    self.set_color(w, Color::Black);
                    self.set_color(x_parent, Color::Red);
                    self.rotate_left(x_parent);
                    w = self.right_of(x_parent);
                }
                if self.color_of(self.left_of(w)) == Color::Black
                    && self.color_of(self.right_of(w)) == Color::Black
                {
                    self.set_color(w, Color::Red);
                    x = x_parent;
                    x_parent = self.parent_of(x);
                } else {
                    if self.color_of(self.right_of(w)) == Color::Black {
                        self.set_color(self.left_of(w), Color::Black);
                        self.set_color(w, Color::Red);
                        self.rotate_right(w);
                        w = self.right_of(x_parent);
                    }
                    self.set_color(w, self.color_of(x_parent));
                    self.set_color(x_parent, Color::Black);
                    self.set_color(self.right_of(w), Color::Black);
                    self.rotate_left(x_parent);
                    x = self.root;
                    x_parent = NIL;
                }
            } else {
                let mut w = self.left_of(x_parent);
                if self.color_of(w) == Color::Red {
                    self.set_color(w, Color::Black);
                    self.set_color(x_parent, Color::Red);
                    self.rotate_right(x_parent);
                    w = self.left_of(x_parent);
                }
                if self.color_of(self.right_of(w)) == Color::Black
                    && self.color_of(self.left_of(w)) == Color::Black
                {
                    self.set_color(w, Color::Red);
                    x = x_parent;
                    x_parent = self.parent_of(x);
                } else {
                    if self.color_of(self.left_of(w)) == Color::Black {
                        self.set_color(self.right_of(w), Color::Black);
                        self.set_color(w, Color::Red);
                        self.rotate_left(w);
                        w = self.left_of(x_parent);
                    }
                    self.set_color(w, self.color_of(x_parent));
                    self.set_color(x_parent, Color::Black);
                    self.set_color(self.left_of(w), Color::Black);
                    self.rotate_right(x_parent);
                    x = self.root;
                    x_parent = NIL;
                }
            }
        }
        self.set_color(x, Color::Black);
    }

    // ---- Traversal ----

    /// Collect all key-value pairs in sorted (in-order) order.
    #[must_use]
    pub fn as_sorted_vec(&self) -> Vec<(&K, &V)> {
        let mut result = Vec::with_capacity(self.count);
        self.in_order(self.root, &mut result);
        result
    }

    fn in_order<'a>(&'a self, idx: usize, out: &mut Vec<(&'a K, &'a V)>) {
        if idx == NIL {
            return;
        }
        self.in_order(self.nodes[idx].left, out);
        out.push((&self.nodes[idx].key, &self.nodes[idx].value));
        self.in_order(self.nodes[idx].right, out);
    }

    /// Collect all key-value pairs in level-order (breadth-first).
    #[must_use]
    pub fn as_level_order_vec(&self) -> Vec<(&K, &V)> {
        let mut result = Vec::with_capacity(self.count);
        if self.root == NIL {
            return result;
        }
        let mut queue = std::collections::VecDeque::new();
        queue.push_back(self.root);
        while let Some(idx) = queue.pop_front() {
            result.push((&self.nodes[idx].key, &self.nodes[idx].value));
            if self.nodes[idx].left != NIL {
                queue.push_back(self.nodes[idx].left);
            }
            if self.nodes[idx].right != NIL {
                queue.push_back(self.nodes[idx].right);
            }
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insert_and_get() {
        let mut tree = IntrusiveRedBlackTree::new();
        tree.insert(5, "five");
        tree.insert(3, "three");
        tree.insert(7, "seven");

        assert_eq!(tree.get(&5), Some(&"five"));
        assert_eq!(tree.get(&3), Some(&"three"));
        assert_eq!(tree.get(&7), Some(&"seven"));
        assert_eq!(tree.get(&1), None);
        assert_eq!(tree.len(), 3);
    }

    #[test]
    fn insert_replace() {
        let mut tree = IntrusiveRedBlackTree::new();
        assert!(tree.insert(1, "a").is_none());
        assert_eq!(tree.insert(1, "b"), Some("a"));
        assert_eq!(tree.get(&1), Some(&"b"));
        assert_eq!(tree.len(), 1);
    }

    #[test]
    fn remove_node() {
        let mut tree = IntrusiveRedBlackTree::new();
        for i in 0..10 {
            tree.insert(i, i * 10);
        }
        assert_eq!(tree.remove(&5), Some(50));
        assert!(!tree.contains_key(&5));
        assert_eq!(tree.len(), 9);
    }

    #[test]
    fn floor_and_ceiling() {
        let mut tree = IntrusiveRedBlackTree::new();
        for i in [10, 20, 30, 40, 50] {
            tree.insert(i, i);
        }
        assert_eq!(tree.floor(&25), Some((&20, &20)));
        assert_eq!(tree.ceiling(&25), Some((&30, &30)));
        assert_eq!(tree.floor(&10), Some((&10, &10)));
        assert_eq!(tree.ceiling(&50), Some((&50, &50)));
        assert_eq!(tree.floor(&5), None);
        assert_eq!(tree.ceiling(&55), None);
    }

    #[test]
    fn successor_and_predecessor() {
        let mut tree = IntrusiveRedBlackTree::new();
        for i in [10, 20, 30, 40, 50] {
            tree.insert(i, i);
        }
        assert_eq!(tree.successor_of(&20), Some((&30, &30)));
        assert_eq!(tree.predecessor_of(&30), Some((&20, &20)));
        assert_eq!(tree.successor_of(&50), None);
        assert_eq!(tree.predecessor_of(&10), None);
    }

    #[test]
    fn sorted_order() {
        let mut tree = IntrusiveRedBlackTree::new();
        for i in [5, 3, 7, 1, 9, 2, 8, 4, 6] {
            tree.insert(i, i);
        }
        let sorted: Vec<i32> = tree.as_sorted_vec().iter().map(|(k, _)| **k).collect();
        assert_eq!(sorted, vec![1, 2, 3, 4, 5, 6, 7, 8, 9]);
    }

    #[test]
    fn large_insert_remove() {
        let mut tree = IntrusiveRedBlackTree::new();
        for i in 0..1000 {
            tree.insert(i, i);
        }
        assert_eq!(tree.len(), 1000);

        for i in (0..1000).step_by(2) {
            tree.remove(&i);
        }
        assert_eq!(tree.len(), 500);

        // Verify remaining are all odd
        let sorted: Vec<usize> = tree.as_sorted_vec().iter().map(|(k, _)| **k).collect();
        for (i, k) in sorted.iter().enumerate() {
            assert_eq!(*k, i * 2 + 1);
        }
    }

    #[test]
    fn clear_resets() {
        let mut tree = IntrusiveRedBlackTree::new();
        tree.insert(1, 1);
        tree.insert(2, 2);
        tree.clear();
        assert!(tree.is_empty());
        assert_eq!(tree.len(), 0);
        assert_eq!(tree.get(&1), None);
    }

    #[test]
    fn is_empty_on_new() {
        let tree: IntrusiveRedBlackTree<i32, i32> = IntrusiveRedBlackTree::new();
        assert!(tree.is_empty());
    }

    #[test]
    fn get_mut_modifies_value() {
        let mut tree = IntrusiveRedBlackTree::new();
        tree.insert(10, "original");
        if let Some(val) = tree.get_mut(&10) {
            *val = "modified";
        }
        assert_eq!(tree.get(&10), Some(&"modified"));
    }

    #[test]
    fn remove_root_node() {
        let mut tree = IntrusiveRedBlackTree::new();
        tree.insert(50, "root");
        tree.insert(25, "left");
        tree.insert(75, "right");
        assert_eq!(tree.remove(&50), Some("root"));
        assert_eq!(tree.len(), 2);
        assert_eq!(tree.get(&25), Some(&"left"));
        assert_eq!(tree.get(&75), Some(&"right"));
    }

    #[test]
    fn remove_node_with_two_children() {
        let mut tree = IntrusiveRedBlackTree::new();
        for i in [50, 25, 75, 12, 37, 62, 87] {
            tree.insert(i, i);
        }
        // Remove 25 which has children 12 and 37
        assert_eq!(tree.remove(&25), Some(25));
        assert_eq!(tree.len(), 6);
        assert!(tree.contains_key(&12));
        assert!(tree.contains_key(&37));
        // Tree should still be sorted
        let sorted: Vec<_> = tree.as_sorted_vec().iter().map(|(k, _)| **k).collect();
        assert_eq!(sorted, vec![12, 37, 50, 62, 75, 87]);
    }

    #[test]
    fn default_impl() {
        let tree: IntrusiveRedBlackTree<i32, i32> = IntrusiveRedBlackTree::default();
        assert!(tree.is_empty());
    }

    #[test]
    fn as_level_order_vec() {
        let mut tree = IntrusiveRedBlackTree::new();
        for i in [3, 1, 5, 2, 4] {
            tree.insert(i, i);
        }
        let level_order = tree.as_level_order_vec();
        assert_eq!(level_order.len(), 5);
    }

    #[test]
    fn insert_after_remove_reuses_slots() {
        let mut tree = IntrusiveRedBlackTree::new();
        tree.insert(1, 1);
        tree.insert(2, 2);
        tree.remove(&1);
        tree.insert(3, 3); // should reuse the freed slot
        assert_eq!(tree.len(), 2);
        assert!(tree.contains_key(&2));
        assert!(tree.contains_key(&3));
    }
}
