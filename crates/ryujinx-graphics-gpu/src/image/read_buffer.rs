// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Reuse of the buffers that guest memory of textures is copied to.
//!
//! The first access to each page of a new buffer is a page fault. For the megabytes of a
//! texture, those take longer than copying the data does. Textures that are updated in
//! every frame replace the data they are compared with every time, so there always is a
//! buffer of the right size to use again.

use std::cell::RefCell;

/// Smaller buffers are cheap to allocate.
const MIN_BYTES: usize = 256 * 1024;
/// Larger ones would keep too much memory from being used for anything else.
const MAX_BYTES: usize = 16 * 1024 * 1024;
const MAX_SPARE_BUFFERS: usize = 3;

thread_local! {
    /// Buffers that are not in use, the oldest first.
    static SPARE: RefCell<Vec<Vec<u8>>> = const { RefCell::new(Vec::new()) };
}

/// Returns a buffer of `size` bytes with unspecified content.
pub(super) fn take(size: usize) -> Vec<u8> {
    // They may be kept for as long as the texture exists, so do not waste memory on
    // buffers that are much too large.
    let fits = |spare: &Vec<u8>| (size..=size + size / 8).contains(&spare.capacity());
    let spare = (MIN_BYTES..=MAX_BYTES).contains(&size).then(|| {
        SPARE.with_borrow_mut(|buffers| {
            let position = buffers.iter().position(fits)?;
            Some(buffers.remove(position))
        })
    });
    spare.flatten().map_or_else(
        || vec![0; size],
        |mut buffer| {
            buffer.resize(size, 0);
            buffer
        },
    )
}

/// Keeps `buffer` for the next [`take`].
pub(super) fn recycle(buffer: Vec<u8>) {
    if !(MIN_BYTES..=MAX_BYTES).contains(&buffer.capacity()) {
        return;
    }
    SPARE.with_borrow_mut(|buffers| {
        if buffers.len() == MAX_SPARE_BUFFERS {
            buffers.remove(0);
        }
        buffers.push(buffer);
    });
}

#[cfg(test)]
mod tests {
    use super::{MAX_BYTES, MAX_SPARE_BUFFERS, MIN_BYTES, SPARE, recycle, take};

    fn spare_count() -> usize {
        SPARE.with_borrow(Vec::len)
    }

    #[test]
    fn buffers_are_reused_for_similar_sizes() {
        SPARE.with_borrow_mut(Vec::clear);
        let size = 4 * MIN_BYTES;
        let buffer = take(size);
        assert_eq!(buffer.len(), size);
        let address = buffer.as_ptr();
        recycle(buffer);

        let half = take(size / 2);
        assert_eq!(
            (half.len(), spare_count()),
            (size / 2, 1),
            "wastes the rest"
        );
        let smaller = take(size - 64);
        assert_eq!((smaller.len(), smaller.as_ptr()), (size - 64, address));
        assert_eq!(spare_count(), 0);

        recycle(smaller);
        let again = take(size);
        assert_eq!((again.len(), again.as_ptr()), (size, address));
    }

    #[test]
    fn only_a_few_buffers_are_kept() {
        SPARE.with_borrow_mut(Vec::clear);
        recycle(vec![0; MIN_BYTES - 1]);
        recycle(vec![0; MAX_BYTES + 1]);
        assert_eq!(spare_count(), 0);

        for index in 0..=MAX_SPARE_BUFFERS {
            recycle(vec![0; MIN_BYTES << index]);
        }
        assert_eq!(spare_count(), MAX_SPARE_BUFFERS);
        let _ = take(MIN_BYTES);
        assert_eq!(spare_count(), MAX_SPARE_BUFFERS, "the oldest one is gone");
    }
}
