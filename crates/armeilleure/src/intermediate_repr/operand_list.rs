// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Small-vector storage for the operand handles of an IR operation.

use std::ops::{Deref, DerefMut, Index, IndexMut};
use std::slice::SliceIndex;

use super::operand::OperandId;

/// A growable list of [`OperandId`]s that stores up to `N` of them in place.
///
/// Nearly all operations have one destination and at most four sources, so sizing
/// the lists of [`OperationData`](super::OperationData) for that spares every
/// emitted operation its heap allocations. Longer lists (calls, phi-nodes) move to
/// the heap once they outgrow the inline buffer, and stay there.
#[derive(Clone)]
pub struct OperandList<const N: usize>(Repr<N>);

/// Storage of an [`OperandList`].
#[derive(Clone)]
enum Repr<const N: usize> {
    /// The first `len` elements of `buf`; the rest are [`OperandId::NONE`].
    Inline { len: u8, buf: [OperandId; N] },
    /// A list that has outgrown the inline buffer.
    Heap(Vec<OperandId>),
}

impl<const N: usize> OperandList<N> {
    /// Create an empty list.
    #[must_use]
    pub const fn new() -> Self {
        const { assert!(N <= u8::MAX as usize, "inline length must fit in a u8") };
        Self(Repr::Inline {
            len: 0,
            buf: [OperandId::NONE; N],
        })
    }

    /// Create a list holding a copy of `ids`.
    #[must_use]
    pub fn from_slice(ids: &[OperandId]) -> Self {
        let mut list = Self::new();
        list.extend_from_slice(ids);
        list
    }

    /// Create a list of `len` copies of `id`.
    #[must_use]
    pub fn from_elem(id: OperandId, len: usize) -> Self {
        if len > N {
            return Self(Repr::Heap(vec![id; len]));
        }
        let mut list = Self::new();
        for _ in 0..len {
            list.push(id);
        }
        list
    }

    /// The elements as a slice.
    #[must_use]
    pub fn as_slice(&self) -> &[OperandId] {
        match &self.0 {
            Repr::Inline { len, buf } => &buf[..usize::from(*len)],
            Repr::Heap(ids) => ids,
        }
    }

    /// The elements as a mutable slice.
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [OperandId] {
        match &mut self.0 {
            Repr::Inline { len, buf } => &mut buf[..usize::from(*len)],
            Repr::Heap(ids) => ids,
        }
    }

    /// Number of elements.
    #[must_use]
    pub fn len(&self) -> usize {
        match &self.0 {
            Repr::Inline { len, .. } => usize::from(*len),
            Repr::Heap(ids) => ids.len(),
        }
    }

    /// Whether the list has no elements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether the elements are stored in place, that is, without a heap allocation.
    #[must_use]
    pub const fn is_inline(&self) -> bool {
        matches!(self.0, Repr::Inline { .. })
    }

    /// Append `id`.
    pub fn push(&mut self, id: OperandId) {
        self.reserve(1);
        match &mut self.0 {
            Repr::Inline { len, buf } => {
                buf[usize::from(*len)] = id;
                *len += 1;
            }
            Repr::Heap(ids) => ids.push(id),
        }
    }

    /// Remove the last element and return it, or `None` if the list is empty.
    pub fn pop(&mut self) -> Option<OperandId> {
        match &mut self.0 {
            Repr::Inline { len, buf } => {
                *len = len.checked_sub(1)?;
                Some(std::mem::replace(
                    &mut buf[usize::from(*len)],
                    OperandId::NONE,
                ))
            }
            Repr::Heap(ids) => ids.pop(),
        }
    }

    /// Remove all elements.
    pub fn clear(&mut self) {
        self.truncate(0);
    }

    /// Keep only the first `new_len` elements; no effect if there are no more.
    pub fn truncate(&mut self, new_len: usize) {
        match &mut self.0 {
            Repr::Inline { len, buf } => {
                if let Some(removed) = buf[..usize::from(*len)].get_mut(new_len..) {
                    *len -= u8::try_from(removed.len()).expect("inline length fits in a u8");
                    removed.fill(OperandId::NONE);
                }
            }
            Repr::Heap(ids) => ids.truncate(new_len),
        }
    }

    /// Make room for `additional` more elements, moving the list to the heap if the
    /// inline buffer cannot hold them.
    pub fn reserve(&mut self, additional: usize) {
        match &mut self.0 {
            Repr::Inline { len, buf } => {
                let len = usize::from(*len);
                if additional > N - len {
                    let mut ids = Vec::with_capacity((len + additional).max(N * 2));
                    ids.extend_from_slice(&buf[..len]);
                    self.0 = Repr::Heap(ids);
                }
            }
            Repr::Heap(ids) => ids.reserve(additional),
        }
    }

    /// Append a copy of `ids`.
    pub fn extend_from_slice(&mut self, ids: &[OperandId]) {
        self.reserve(ids.len());
        match &mut self.0 {
            Repr::Inline { len, buf } => {
                let start = usize::from(*len);
                buf[start..start + ids.len()].copy_from_slice(ids);
                *len += u8::try_from(ids.len()).expect("inline length fits in a u8");
            }
            Repr::Heap(heap) => heap.extend_from_slice(ids),
        }
    }
}

impl<const N: usize> Default for OperandList<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> std::fmt::Debug for OperandList<N> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.as_slice().fmt(f)
    }
}

impl<const N: usize> Deref for OperandList<N> {
    type Target = [OperandId];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl<const N: usize> DerefMut for OperandList<N> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut_slice()
    }
}

impl<const N: usize, I: SliceIndex<[OperandId]>> Index<I> for OperandList<N> {
    type Output = I::Output;

    fn index(&self, index: I) -> &Self::Output {
        &self.as_slice()[index]
    }
}

impl<const N: usize, I: SliceIndex<[OperandId]>> IndexMut<I> for OperandList<N> {
    fn index_mut(&mut self, index: I) -> &mut Self::Output {
        &mut self.as_mut_slice()[index]
    }
}

/// Lists compare by their elements, whatever their inline capacities and storage.
impl<const N: usize, const M: usize> PartialEq<OperandList<M>> for OperandList<N> {
    fn eq(&self, other: &OperandList<M>) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<const N: usize> Eq for OperandList<N> {}

impl<const N: usize> From<Vec<OperandId>> for OperandList<N> {
    fn from(ids: Vec<OperandId>) -> Self {
        if ids.len() <= N {
            Self::from_slice(&ids)
        } else {
            Self(Repr::Heap(ids))
        }
    }
}

impl<const N: usize, const M: usize> From<[OperandId; M]> for OperandList<N> {
    fn from(ids: [OperandId; M]) -> Self {
        Self::from_slice(&ids)
    }
}

impl<const N: usize> FromIterator<OperandId> for OperandList<N> {
    fn from_iter<I: IntoIterator<Item = OperandId>>(iter: I) -> Self {
        let mut list = Self::new();
        for id in iter {
            list.push(id);
        }
        list
    }
}

impl<'a, const N: usize> IntoIterator for &'a OperandList<N> {
    type Item = &'a OperandId;
    type IntoIter = std::slice::Iter<'a, OperandId>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a, const N: usize> IntoIterator for &'a mut OperandList<N> {
    type Item = &'a mut OperandId;
    type IntoIter = std::slice::IterMut<'a, OperandId>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}

impl<const N: usize> IntoIterator for OperandList<N> {
    type Item = OperandId;
    type IntoIter = IntoIter<N>;

    fn into_iter(self) -> Self::IntoIter {
        IntoIter {
            list: self,
            next: 0,
        }
    }
}

/// Owning iterator over an [`OperandList`].
#[derive(Debug, Clone)]
pub struct IntoIter<const N: usize> {
    list: OperandList<N>,
    next: usize,
}

impl<const N: usize> Iterator for IntoIter<N> {
    type Item = OperandId;

    fn next(&mut self) -> Option<Self::Item> {
        let id = self.list.get(self.next).copied()?;
        self.next += 1;
        Some(id)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.list.len() - self.next;
        (remaining, Some(remaining))
    }
}

impl<const N: usize> ExactSizeIterator for IntoIter<N> {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::intermediate_repr::{Instruction, operation_factory};

    fn ids(range: std::ops::Range<u32>) -> Vec<OperandId> {
        range.map(OperandId::new).collect()
    }

    /// Whether the elements live inside the list itself.
    fn stored_in_place<const N: usize>(list: &OperandList<N>) -> bool {
        let start = std::ptr::from_ref(list) as usize;
        (start..start + size_of_val(list)).contains(&(list.as_ptr() as usize))
    }

    #[test]
    fn stays_inline_up_to_capacity_and_spills_above() {
        let mut list = OperandList::<4>::new();
        assert!(list.is_empty());
        for i in 0..4 {
            list.push(OperandId::new(i));
            assert!(
                list.is_inline() && stored_in_place(&list),
                "length {}",
                i + 1
            );
        }
        assert_eq!(list.as_slice(), ids(0..4));

        list.push(OperandId::new(4));
        assert!(!list.is_inline() && !stored_in_place(&list));
        assert_eq!(list.len(), 5);
        assert_eq!(list.as_slice(), ids(0..5));
    }

    #[test]
    fn constructors_pick_the_storage_by_length() {
        for len in 0..8 {
            let expected = ids(0..len);
            let lists = [
                OperandList::<4>::from_slice(&expected),
                OperandList::from(expected.clone()),
                expected.iter().copied().collect(),
            ];
            for list in lists {
                assert_eq!(list.as_slice(), expected);
                assert_eq!(list.is_inline(), len <= 4, "length {len}");
            }
            let filled = OperandList::<4>::from_elem(OperandId::new(7), len as usize);
            assert_eq!(filled.as_slice(), vec![OperandId::new(7); len as usize]);
            assert_eq!(filled.is_inline(), len <= 4, "length {len}");
        }
        assert_eq!(
            OperandList::<1>::from([OperandId::new(3)]).as_slice(),
            [OperandId::new(3)]
        );
    }

    #[test]
    fn mutations_match_vec() {
        for len in 0..8 {
            let mut vec = ids(0..len);
            let mut list = OperandList::<4>::from_slice(&vec);

            assert_eq!(list.pop(), vec.pop());
            list.extend_from_slice(&ids(10..12));
            vec.extend_from_slice(&ids(10..12));
            assert_eq!(list.as_slice(), vec);

            list[1] = OperandId::new(42);
            vec[1] = OperandId::new(42);
            for id in &mut list {
                *id = OperandId::new(id.index() + 1);
            }
            for id in &mut vec {
                *id = OperandId::new(id.index() + 1);
            }
            assert_eq!(list.as_slice(), vec);

            list.truncate(100);
            assert_eq!(list.as_slice(), vec);
            list.truncate(1);
            vec.truncate(1);
            assert_eq!(list.as_slice(), vec);

            list.clear();
            assert!(list.is_empty());
            assert_eq!(list.pop(), None);
            list.push(OperandId::new(9));
            assert_eq!(list.as_slice(), [OperandId::new(9)]);
        }
    }

    #[test]
    fn reserve_keeps_the_elements() {
        let mut list = OperandList::<4>::from_slice(&ids(0..2));
        list.reserve(2);
        assert!(list.is_inline());
        list.reserve(3);
        assert!(!list.is_inline());
        assert_eq!(list.as_slice(), ids(0..2));
    }

    #[test]
    fn slicing_and_iteration() {
        for len in [3, 6] {
            let expected = ids(0..len);
            let mut list = OperandList::<4>::from_slice(&expected);
            assert_eq!(list[1..], expected[1..]);
            assert_eq!(list[..2], expected[..2]);
            assert_eq!(list.first(), expected.first());
            assert_eq!(list.last(), expected.last());
            assert_eq!(list.get(len as usize), None);
            assert!(list.iter().eq(&expected));
            assert!((&list).into_iter().eq(&expected));
            let owned = list.clone().into_iter();
            assert_eq!(owned.len(), expected.len());
            assert!(owned.eq(expected.iter().copied()));

            list[1..].fill(OperandId::NONE);
            assert!(list[1..].iter().all(|id| id.is_none()));
            assert_eq!(format!("{list:?}"), format!("{:?}", list.as_slice()));
        }
    }

    #[test]
    fn equality_ignores_storage_and_capacity() {
        let inline = OperandList::<4>::from_slice(&ids(0..2));
        let mut spilled = OperandList::<1>::from_slice(&ids(0..3));
        assert_ne!(inline, spilled);
        spilled.truncate(2);
        assert!(inline.is_inline() && !spilled.is_inline());
        assert_eq!(inline, spilled);
        assert_eq!(inline, inline.clone());
        assert_eq!(OperandList::<4>::default(), OperandList::<1>::new());
    }

    #[test]
    fn common_operations_do_not_allocate() {
        let [dest, a, b, c] = [0, 1, 2, 3].map(OperandId::new);
        let mut operations = [
            operation_factory::operation_0(Instruction::VectorZero, dest),
            operation_factory::operation_1(Instruction::Copy, dest, a),
            operation_factory::operation_2(Instruction::Add, dest, a, b),
            operation_factory::operation_3(Instruction::ConditionalSelect, dest, a, b, c),
            operation_factory::operation_n(Instruction::Call, dest, &[a, b, c, a]),
        ];
        for op in &mut operations {
            op.turn_into_copy(b);
            assert!(op.destinations.is_inline() && op.sources.is_inline());
        }
        // Calls with more arguments still work.
        let call = operation_factory::operation_n(Instruction::Call, dest, &[a; 9]);
        assert_eq!(call.sources.as_slice(), [a; 9]);
    }

    #[test]
    fn is_no_larger_than_needed() {
        assert!(size_of::<OperandList<1>>() <= size_of::<Vec<OperandId>>());
        assert!(size_of::<OperandList<4>>() <= size_of::<Vec<OperandId>>() + 8);
    }
}
