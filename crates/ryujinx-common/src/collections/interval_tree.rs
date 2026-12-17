// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Augmented interval tree for fast overlap queries.
//!
//! Corresponds to C# `Ryujinx.Common.Collections.IntervalTree`.
//!
//! Uses an arena-based red-black tree with an augmented `max` field.

use std::cmp::Ordering;
use std::fmt;

const NIL: usize = usize::MAX;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Color {
    Red,
    Black,
}

/// A value stored with an interval range.
#[derive(Debug, Clone)]
pub struct RangeNode<K, V> {
    /// Start of the interval (inclusive).
    pub start: K,
    /// End of the interval (exclusive).
    pub end: K,
    /// Value associated with this interval.
    pub value: V,
}

#[derive(Debug, Clone)]
struct IntervalNode<K, V> {
    start: K,
    end: K,
    max: K,
    values: Vec<RangeNode<K, V>>,
    color: Color,
    left: usize,
    right: usize,
    parent: usize,
}

/// An augmented interval tree providing efficient range-overlap queries.
///
/// Intervals are `[start, end)` (start-inclusive, end-exclusive).
/// Overlap detection and retrieval are O(log n + k) where k is the
/// number of overlapping intervals.
pub struct IntervalTree<K, V> {
    nodes: Vec<IntervalNode<K, V>>,
    root: usize,
    count: usize,
    free: Vec<usize>,
}

impl<K: Ord + fmt::Debug, V: fmt::Debug> fmt::Debug for IntervalTree<K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IntervalTree")
            .field("count", &self.count)
            .finish_non_exhaustive()
    }
}

impl<K: Ord + Clone, V> Default for IntervalTree<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Ord + Clone, V> IntervalTree<K, V> {
    /// Create an empty interval tree.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            nodes: Vec::new(),
            root: NIL,
            count: 0,
            free: Vec::new(),
        }
    }

    /// Number of individual values stored.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.count
    }

    /// Whether the tree has no entries.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    // ---- Node helpers ----

    fn alloc_node(&mut self, start: K, end: K, value: V) -> usize {
        let max = end.clone();
        let range = RangeNode {
            start: start.clone(),
            end: end.clone(),
            value,
        };
        let node = IntervalNode {
            start,
            end,
            max,
            values: vec![range],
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

    fn propagate_max_up(&mut self, mut idx: usize) {
        while idx != NIL {
            self.update_max(idx);
            idx = self.nodes[idx].parent;
        }
    }

    fn update_max(&mut self, idx: usize) {
        if idx == NIL {
            return;
        }
        let mut max = self.nodes[idx].end.clone();
        let left = self.nodes[idx].left;
        let right = self.nodes[idx].right;
        if left != NIL && self.nodes[left].max > max {
            max = self.nodes[left].max.clone();
        }
        if right != NIL && self.nodes[right].max > max {
            max = self.nodes[right].max.clone();
        }
        self.nodes[idx].max = max;
    }

    // ---- Rotations (with max update) ----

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

        self.update_max(x);
        self.update_max(y);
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

        self.update_max(x);
        self.update_max(y);
    }

    // ---- Insertion ----

    /// Add an interval `[start, end)` with the given value.
    pub fn add(&mut self, start: K, end: K, value: V) {
        let mut parent = NIL;
        let mut current = self.root;

        while current != NIL {
            parent = current;
            match start.cmp(&self.nodes[current].start) {
                Ordering::Less => current = self.nodes[current].left,
                Ordering::Greater => current = self.nodes[current].right,
                Ordering::Equal => {
                    // Same start key: add to values list, update end/max
                    if end > self.nodes[current].end {
                        self.nodes[current].end = end.clone();
                    }
                    let range = RangeNode {
                        start: self.nodes[current].start.clone(),
                        end,
                        value,
                    };
                    self.nodes[current].values.push(range);
                    self.count += 1;
                    self.propagate_max_up(current);
                    return;
                }
            }
        }

        let new_node = self.alloc_node(start, end, value);
        self.nodes[new_node].parent = parent;

        if parent == NIL {
            self.root = new_node;
        } else if self.nodes[new_node].start < self.nodes[parent].start {
            self.nodes[parent].left = new_node;
        } else {
            self.nodes[parent].right = new_node;
        }

        self.count += 1;
        self.propagate_max_up(new_node);
        self.fix_after_insert(new_node);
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

    // ---- Query ----

    /// Get all values whose intervals overlap the point `key`.
    pub fn get_at_point(&self, key: &K, result: &mut Vec<V>)
    where
        V: Clone,
    {
        self.query_point(self.root, key, result);
    }

    fn query_point(&self, idx: usize, key: &K, result: &mut Vec<V>)
    where
        V: Clone,
    {
        if idx == NIL {
            return;
        }
        // If max < key, no interval in this subtree can overlap
        if self.nodes[idx].max < *key {
            return;
        }
        // Search left subtree
        self.query_point(self.nodes[idx].left, key, result);

        // Check current node's intervals
        if self.nodes[idx].start <= *key {
            for rn in &self.nodes[idx].values {
                if rn.start <= *key && *key < rn.end {
                    result.push(rn.value.clone());
                }
            }
        }

        // Search right subtree if possible
        if *key >= self.nodes[idx].start {
            self.query_point(self.nodes[idx].right, key, result);
        }
    }

    /// Get all values whose intervals overlap the range `[start, end)`.
    pub fn get_in_range(&self, start: &K, end: &K, result: &mut Vec<V>)
    where
        V: Clone,
    {
        self.query_range(self.root, start, end, result);
    }

    fn query_range(&self, idx: usize, start: &K, end: &K, result: &mut Vec<V>)
    where
        V: Clone,
    {
        if idx == NIL {
            return;
        }
        if self.nodes[idx].max < *start {
            return;
        }
        self.query_range(self.nodes[idx].left, start, end, result);

        // Check overlaps: node.start < end && start < node.end
        for rn in &self.nodes[idx].values {
            if rn.start < *end && *start < rn.end {
                result.push(rn.value.clone());
            }
        }

        if *end > self.nodes[idx].start {
            self.query_range(self.nodes[idx].right, start, end, result);
        }
    }

    /// Remove all intervals matching `key` (start) and `value`.
    /// Returns the number of entries removed.
    ///
    /// # Panics
    ///
    /// Panics if the remaining values list is non-empty but has no maximum end
    /// (should never happen in practice).
    pub fn remove(&mut self, key: &K, value: &V) -> usize
    where
        V: PartialEq,
    {
        let idx = self.find_node(key);
        if idx == NIL {
            return 0;
        }

        let before = self.nodes[idx].values.len();
        self.nodes[idx].values.retain(|rn| rn.value != *value);
        let removed = before - self.nodes[idx].values.len();
        self.count -= removed;

        if self.nodes[idx].values.is_empty() {
            self.delete_tree_node(idx);
        } else {
            // Recalculate end from remaining values
            let new_end = self.nodes[idx]
                .values
                .iter()
                .map(|rn| &rn.end)
                .max()
                .unwrap()
                .clone();
            self.nodes[idx].end = new_end;
            self.propagate_max_up(idx);
        }
        removed
    }

    fn find_node(&self, key: &K) -> usize {
        let mut current = self.root;
        while current != NIL {
            match key.cmp(&self.nodes[current].start) {
                Ordering::Less => current = self.nodes[current].left,
                Ordering::Greater => current = self.nodes[current].right,
                Ordering::Equal => return current,
            }
        }
        NIL
    }

    // ---- Deletion ----

    fn minimum(&self, mut idx: usize) -> usize {
        while idx != NIL && self.nodes[idx].left != NIL {
            idx = self.nodes[idx].left;
        }
        idx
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

    fn delete_tree_node(&mut self, z: usize) {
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

        // Propagate max from x_parent up to root
        self.propagate_max_up(x_parent);

        if y_original_color == Color::Black {
            self.fix_after_delete(x, x_parent);
        }

        self.free_node(z);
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

    /// Collect entries as a sorted list of `RangeNode`.
    #[must_use]
    pub fn as_sorted_vec(&self) -> Vec<RangeNode<K, V>>
    where
        V: Clone,
    {
        let mut result = Vec::with_capacity(self.count);
        self.in_order(self.root, &mut result);
        result
    }

    fn in_order(&self, idx: usize, out: &mut Vec<RangeNode<K, V>>)
    where
        V: Clone,
    {
        if idx == NIL {
            return;
        }
        self.in_order(self.nodes[idx].left, out);
        for rn in &self.nodes[idx].values {
            out.push(rn.clone());
        }
        self.in_order(self.nodes[idx].right, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn add_and_query_point() {
        let mut tree = IntervalTree::new();
        tree.add(10, 20, "a");
        tree.add(15, 25, "b");
        tree.add(30, 40, "c");

        let mut results = Vec::new();
        tree.get_at_point(&17, &mut results);
        results.sort_unstable();
        assert_eq!(results, vec!["a", "b"]);
    }

    #[test]
    fn query_range_overlap() {
        let mut tree = IntervalTree::new();
        tree.add(10, 20, "a");
        tree.add(15, 25, "b");
        tree.add(30, 40, "c");

        let mut results = Vec::new();
        tree.get_in_range(&18, &32, &mut results);
        results.sort_unstable();
        assert_eq!(results, vec!["a", "b", "c"]);
    }

    #[test]
    fn no_overlap() {
        let mut tree = IntervalTree::new();
        tree.add(10, 20, "a");
        tree.add(30, 40, "b");

        let mut results = Vec::new();
        tree.get_at_point(&25, &mut results);
        assert_eq!(results, [] as [&str; 0]);
    }

    #[test]
    fn remove_value() {
        let mut tree = IntervalTree::new();
        tree.add(10, 20, "a");
        tree.add(10, 25, "b");

        assert_eq!(tree.remove(&10, &"a"), 1);
        assert_eq!(tree.len(), 1);

        let mut results = Vec::new();
        tree.get_at_point(&15, &mut results);
        assert_eq!(results, vec!["b"]);
    }

    #[test]
    fn remove_last_value_deletes_node() {
        let mut tree = IntervalTree::new();
        tree.add(10, 20, "a");
        assert_eq!(tree.remove(&10, &"a"), 1);
        assert!(tree.is_empty());
    }

    #[test]
    fn duplicate_start_keys() {
        let mut tree = IntervalTree::new();
        tree.add(5, 10, 1);
        tree.add(5, 15, 2);
        tree.add(5, 20, 3);

        let mut results = Vec::new();
        tree.get_at_point(&12, &mut results);
        results.sort_unstable();
        assert_eq!(results, vec![2, 3]);
    }

    #[test]
    fn large_tree() {
        let mut tree = IntervalTree::new();
        for i in 0..500 {
            tree.add(i * 2, i * 2 + 3, i);
        }
        assert_eq!(tree.len(), 500);

        let mut results = Vec::new();
        tree.get_at_point(&100, &mut results);
        // Intervals [99,102), [100,103) overlap point 100
        assert!(results.contains(&49));
        assert!(results.contains(&50));
    }

    #[test]
    fn is_empty_on_new() {
        let tree: IntervalTree<i32, &str> = IntervalTree::new();
        assert!(tree.is_empty());
    }

    #[test]
    fn as_sorted_vec_order() {
        let mut tree = IntervalTree::new();
        tree.add(30, 40, "c");
        tree.add(10, 20, "a");
        tree.add(20, 30, "b");
        let sorted = tree.as_sorted_vec();
        let keys: Vec<_> = sorted.iter().map(|n| n.start).collect();
        assert_eq!(keys, vec![10, 20, 30]);
    }

    #[test]
    fn remove_nonexistent() {
        let mut tree = IntervalTree::new();
        tree.add(10, 20, "a");
        assert_eq!(tree.remove(&10, &"b"), 0);
        assert_eq!(tree.len(), 1);
    }
}
