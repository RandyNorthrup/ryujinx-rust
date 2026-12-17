// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Arena-backed doubly-linked LRU list.
//!
//! Provides O(1) push-to-back, unlink-by-handle, and move-to-back. The texture
//! `AutoDeleteCache` needs these:
//! the C# implementation stores an intrusive `LinkedListNode` on each texture,
//! whereas here each item is identified by a stable [`NodeId`] handle that the
//! owner keeps (typically on the texture itself).
//!
//! The list owns its elements in a slab (a `Vec` of slots with a free list), so
//! removing a node frees its slot for reuse without invalidating other handles.

// Foundation for the texture `AutoDeleteCache`. That cache is blocked on the
// TextureGroup synchronization/flush subsystem (not yet ported) and the Texture
// lifecycle hooks it needs, so this primitive is currently exercised only by its
// own tests. See PLANNING.md (M3.6) for the critical path.
#![allow(dead_code)]

/// Stable handle to a node in an [`LruList`].
///
/// Returned by [`LruList::push_back`] and used for O(1) [`LruList::unlink`] and
/// [`LruList::move_to_back`]. A handle must not be used after the node it refers
/// to has been removed.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct NodeId(usize);

struct Node<T> {
    value: T,
    prev: Option<usize>,
    next: Option<usize>,
}

enum Slot<T> {
    Occupied(Node<T>),
    /// A free slot, pointing at the next free slot (free list).
    Free(Option<usize>),
}

/// A least-recently-used list with O(1) insertion, removal, and promotion.
///
/// The front of the list is the least-recently-used element and the back is the
/// most-recently-used. [`push_back`](Self::push_back) appends a new element,
/// [`move_to_back`](Self::move_to_back) promotes an existing one, and
/// [`pop_front`](Self::pop_front) evicts the oldest.
pub struct LruList<T> {
    slots: Vec<Slot<T>>,
    free_head: Option<usize>,
    head: Option<usize>,
    tail: Option<usize>,
    len: usize,
}

impl<T> Default for LruList<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> LruList<T> {
    /// Creates an empty list.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            slots: Vec::new(),
            free_head: None,
            head: None,
            tail: None,
            len: 0,
        }
    }

    /// Returns the number of elements in the list.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the list has no elements.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn node(&self, i: usize) -> &Node<T> {
        match &self.slots[i] {
            Slot::Occupied(n) => n,
            Slot::Free(_) => unreachable!("LruList: stale node handle"),
        }
    }

    fn node_mut(&mut self, i: usize) -> &mut Node<T> {
        match &mut self.slots[i] {
            Slot::Occupied(n) => n,
            Slot::Free(_) => unreachable!("LruList: stale node handle"),
        }
    }

    fn alloc(&mut self, node: Node<T>) -> usize {
        if let Some(f) = self.free_head {
            let next_free = match &self.slots[f] {
                Slot::Free(n) => *n,
                Slot::Occupied(_) => unreachable!("LruList: corrupt free list"),
            };
            self.free_head = next_free;
            self.slots[f] = Slot::Occupied(node);
            f
        } else {
            self.slots.push(Slot::Occupied(node));
            self.slots.len() - 1
        }
    }

    /// Detaches node `i` from the chain without freeing its slot.
    fn detach(&mut self, i: usize) {
        let (prev, next) = {
            let n = self.node(i);
            (n.prev, n.next)
        };
        match prev {
            Some(p) => self.node_mut(p).next = next,
            None => self.head = next,
        }
        match next {
            Some(nx) => self.node_mut(nx).prev = prev,
            None => self.tail = prev,
        }
    }

    /// Links node `i` (already detached) at the back of the list.
    fn attach_back(&mut self, i: usize) {
        let old_tail = self.tail;
        {
            let n = self.node_mut(i);
            n.prev = old_tail;
            n.next = None;
        }
        match old_tail {
            Some(t) => self.node_mut(t).next = Some(i),
            None => self.head = Some(i),
        }
        self.tail = Some(i);
    }

    /// Appends `value` at the back (most-recently-used) and returns its handle.
    pub fn push_back(&mut self, value: T) -> NodeId {
        let i = self.alloc(Node {
            value,
            prev: None,
            next: None,
        });
        self.attach_back(i);
        self.len += 1;
        NodeId(i)
    }

    /// Promotes the node to the back (most-recently-used). No-op if it is
    /// already at the back.
    pub fn move_to_back(&mut self, id: NodeId) {
        if self.tail == Some(id.0) {
            return;
        }
        self.detach(id.0);
        self.attach_back(id.0);
    }

    /// Removes the node identified by `id`, returning its value.
    pub fn unlink(&mut self, id: NodeId) -> T {
        self.detach(id.0);
        let old = std::mem::replace(&mut self.slots[id.0], Slot::Free(self.free_head));
        self.free_head = Some(id.0);
        self.len -= 1;
        match old {
            Slot::Occupied(n) => n.value,
            Slot::Free(_) => unreachable!("LruList: double unlink"),
        }
    }

    /// Returns a reference to the front (least-recently-used) element.
    #[must_use]
    pub fn front(&self) -> Option<&T> {
        self.head.map(|h| &self.node(h).value)
    }

    /// Removes and returns the front (least-recently-used) element.
    pub fn pop_front(&mut self) -> Option<T> {
        let h = self.head?;
        Some(self.unlink(NodeId(h)))
    }

    /// Iterates from front (least-recently-used) to back (most-recently-used).
    pub fn iter(&self) -> Iter<'_, T> {
        Iter {
            list: self,
            next: self.head,
        }
    }
}

/// Front-to-back iterator over an [`LruList`].
pub struct Iter<'a, T> {
    list: &'a LruList<T>,
    next: Option<usize>,
}

impl<'a, T> Iterator for Iter<'a, T> {
    type Item = &'a T;

    fn next(&mut self) -> Option<Self::Item> {
        let i = self.next?;
        let node = self.list.node(i);
        self.next = node.next;
        Some(&node.value)
    }
}

#[cfg(test)]
mod tests {
    use super::LruList;

    fn collect(list: &LruList<i32>) -> Vec<i32> {
        list.iter().copied().collect()
    }

    #[test]
    fn push_back_orders_front_to_back() {
        let mut list = LruList::new();
        list.push_back(1);
        list.push_back(2);
        list.push_back(3);
        assert_eq!(list.len(), 3);
        assert_eq!(collect(&list), vec![1, 2, 3]);
        assert_eq!(list.front(), Some(&1));
    }

    #[test]
    fn pop_front_evicts_oldest_first() {
        let mut list = LruList::new();
        list.push_back(10);
        list.push_back(20);
        assert_eq!(list.pop_front(), Some(10));
        assert_eq!(list.pop_front(), Some(20));
        assert_eq!(list.pop_front(), None);
        assert!(list.is_empty());
    }

    #[test]
    fn move_to_back_promotes_node() {
        let mut list = LruList::new();
        let a = list.push_back(1);
        list.push_back(2);
        list.push_back(3);
        // Promote the oldest (1) to most-recently-used.
        list.move_to_back(a);
        assert_eq!(collect(&list), vec![2, 3, 1]);
        // Promoting the current tail is a no-op.
        let tail = list.push_back(4);
        list.move_to_back(tail);
        assert_eq!(collect(&list), vec![2, 3, 1, 4]);
    }

    #[test]
    fn unlink_middle_head_and_tail() {
        let mut list = LruList::new();
        let a = list.push_back(1);
        let b = list.push_back(2);
        let c = list.push_back(3);
        assert_eq!(list.unlink(b), 2); // middle
        assert_eq!(collect(&list), vec![1, 3]);
        assert_eq!(list.unlink(a), 1); // head
        assert_eq!(collect(&list), vec![3]);
        assert_eq!(list.unlink(c), 3); // tail (now the only node)
        assert!(list.is_empty());
        assert_eq!(list.front(), None);
    }

    #[test]
    fn slots_are_reused_after_unlink() {
        let mut list = LruList::new();
        let a = list.push_back(1);
        list.push_back(2);
        list.unlink(a);
        // The freed slot should be reused rather than growing the arena.
        let cap_before = list.slots.len();
        list.push_back(3);
        assert_eq!(list.slots.len(), cap_before);
        assert_eq!(collect(&list), vec![2, 3]);
    }
}
