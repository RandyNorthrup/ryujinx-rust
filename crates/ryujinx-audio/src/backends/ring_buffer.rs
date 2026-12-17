// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! A byte ring buffer that grows when written data does not fit. Mirrors C#
//! `Ryujinx.Audio.Backends.Common.DynamicRingBuffer`.
//!
//! Output backends accumulate queued sample bytes here and drain them from the
//! host audio callback; the buffer is internally synchronized so the producing
//! (game) thread and the consuming (audio) thread share it safely.

use parking_lot::Mutex;

/// Capacity is always grown to a multiple of this many bytes.
const RING_BUFFER_ALIGNMENT: usize = 2048;

const fn align_up(value: usize, align: usize) -> usize {
    (value + (align - 1)) & !(align - 1)
}

#[derive(Debug)]
struct Inner {
    buffer: Vec<u8>,
    size: usize,
    head: usize,
    tail: usize,
}

/// A thread-safe growable byte ring buffer.
#[derive(Debug)]
pub struct DynamicRingBuffer {
    inner: Mutex<Inner>,
}

impl DynamicRingBuffer {
    /// Creates a ring buffer with the given initial capacity (rounded up to the
    /// alignment, minimum one alignment unit).
    #[must_use]
    pub fn with_capacity(initial_capacity: usize) -> Self {
        let capacity = align_up(initial_capacity.max(1), RING_BUFFER_ALIGNMENT);
        Self {
            inner: Mutex::new(Inner {
                buffer: vec![0; capacity],
                size: 0,
                head: 0,
                tail: 0,
            }),
        }
    }

    /// The number of readable bytes currently stored.
    #[must_use]
    pub fn len(&self) -> usize {
        self.inner.lock().size
    }

    /// Whether the buffer holds no readable bytes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Discards all buffered data.
    pub fn clear(&self) {
        let mut inner = self.inner.lock();
        inner.size = 0;
        inner.head = 0;
        inner.tail = 0;
    }

    /// Discards up to `size` bytes from the front (oldest) of the buffer.
    pub fn discard(&self, size: usize) {
        if size == 0 {
            return;
        }
        let mut inner = self.inner.lock();
        let size = size.min(inner.size);
        let capacity = inner.buffer.len();
        inner.head = (inner.head + size) % capacity;
        inner.size -= size;
        if inner.size == 0 {
            inner.head = 0;
            inner.tail = 0;
        }
    }

    /// Appends `data` to the back of the buffer, growing capacity if needed.
    pub fn write(&self, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        let mut inner = self.inner.lock();
        let count = data.len();

        if inner.size + count > inner.buffer.len() {
            let new_capacity = align_up(inner.size + count, RING_BUFFER_ALIGNMENT);
            inner.set_capacity(new_capacity);
        }

        let capacity = inner.buffer.len();
        let tail = inner.tail;
        if inner.head < inner.tail || inner.size == 0 {
            let tail_length = capacity - tail;
            if tail_length >= count {
                inner.buffer[tail..tail + count].copy_from_slice(data);
            } else {
                inner.buffer[tail..].copy_from_slice(&data[..tail_length]);
                inner.buffer[..count - tail_length].copy_from_slice(&data[tail_length..]);
            }
        } else {
            inner.buffer[tail..tail + count].copy_from_slice(data);
        }

        inner.size += count;
        inner.tail = (tail + count) % capacity;
    }

    /// Reads up to `out.len()` bytes from the front into `out`, returning the
    /// number of bytes read (fewer than requested when the buffer underflows).
    pub fn read(&self, out: &mut [u8]) -> usize {
        if out.is_empty() {
            return 0;
        }
        let mut inner = self.inner.lock();
        let count = out.len().min(inner.size);
        if count == 0 {
            return 0;
        }
        let capacity = inner.buffer.len();
        let head = inner.head;

        if inner.head < inner.tail {
            out[..count].copy_from_slice(&inner.buffer[head..head + count]);
        } else {
            let tail_length = capacity - head;
            if tail_length >= count {
                out[..count].copy_from_slice(&inner.buffer[head..head + count]);
            } else {
                out[..tail_length].copy_from_slice(&inner.buffer[head..]);
                out[tail_length..count].copy_from_slice(&inner.buffer[..count - tail_length]);
            }
        }

        inner.size -= count;
        inner.head = (head + count) % capacity;
        if inner.size == 0 {
            inner.head = 0;
            inner.tail = 0;
        }
        count
    }
}

impl Inner {
    /// Reallocates to `capacity`, re-linearizing the stored data at offset 0.
    fn set_capacity(&mut self, capacity: usize) {
        let mut new_buffer = vec![0u8; capacity];
        if self.size > 0 {
            if self.head < self.tail {
                new_buffer[..self.size]
                    .copy_from_slice(&self.buffer[self.head..self.head + self.size]);
            } else {
                let first = self.buffer.len() - self.head;
                new_buffer[..first].copy_from_slice(&self.buffer[self.head..]);
                new_buffer[first..first + self.tail].copy_from_slice(&self.buffer[..self.tail]);
            }
        }
        self.buffer = new_buffer;
        self.head = 0;
        self.tail = self.size;
    }
}

impl Default for DynamicRingBuffer {
    fn default() -> Self {
        Self::with_capacity(RING_BUFFER_ALIGNMENT)
    }
}

#[cfg(test)]
mod tests {
    use super::{DynamicRingBuffer, RING_BUFFER_ALIGNMENT};

    #[test]
    fn write_then_read_round_trips() {
        let rb = DynamicRingBuffer::default();
        rb.write(&[1, 2, 3, 4]);
        assert_eq!(rb.len(), 4);
        let mut out = [0u8; 4];
        assert_eq!(rb.read(&mut out), 4);
        assert_eq!(out, [1, 2, 3, 4]);
        assert!(rb.is_empty());
    }

    #[test]
    fn read_underflow_returns_available() {
        let rb = DynamicRingBuffer::default();
        rb.write(&[9, 8]);
        let mut out = [0u8; 8];
        assert_eq!(rb.read(&mut out), 2);
        assert_eq!(&out[..2], &[9, 8]);
    }

    #[test]
    fn grows_when_data_exceeds_capacity() {
        let rb = DynamicRingBuffer::with_capacity(RING_BUFFER_ALIGNMENT);
        let big = vec![7u8; RING_BUFFER_ALIGNMENT * 3 + 5];
        rb.write(&big);
        assert_eq!(rb.len(), big.len());
        let mut out = vec![0u8; big.len()];
        assert_eq!(rb.read(&mut out), big.len());
        assert_eq!(out, big);
    }

    #[test]
    fn wraps_around_with_interleaved_writes_and_reads() {
        let rb = DynamicRingBuffer::with_capacity(8); // -> 2048 after align
        let mut scratch = [0u8; 700];
        // Drive head/tail around the buffer many times.
        let mut expected_next = 0u8;
        let mut produced = 0u8;
        for _ in 0..50 {
            let chunk: Vec<u8> = (0..600)
                .map(|_| {
                    let v = produced;
                    produced = produced.wrapping_add(1);
                    v
                })
                .collect();
            rb.write(&chunk);
            let n = rb.read(&mut scratch[..600]);
            assert_eq!(n, 600);
            for &b in &scratch[..600] {
                assert_eq!(b, expected_next);
                expected_next = expected_next.wrapping_add(1);
            }
        }
        assert!(rb.is_empty());
    }

    #[test]
    fn discard_drops_oldest_bytes() {
        let rb = DynamicRingBuffer::default();
        rb.write(&[1, 2, 3, 4, 5]);
        rb.discard(2);
        assert_eq!(rb.len(), 3);
        let mut out = [0u8; 3];
        rb.read(&mut out);
        assert_eq!(out, [3, 4, 5]);
    }
}
