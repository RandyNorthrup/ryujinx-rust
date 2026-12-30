// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Remembers which textures were evicted under VRAM pressure.
//!
//! How long a texture went unused is only a guess at whether it is needed again. If the
//! guess was wrong, the texture is loaded again a moment later, only to be the next one
//! that went unused for long enough. On a card that is too small for everything a scene
//! uses now and then, that goes on for as long as the scene does.
//!
//! A texture that comes back soon after it was evicted thus has to be unused for longer
//! the next time, and longer still if that turns out to be wrong as well. Others that
//! have not proven to be of use go first.

use std::collections::HashMap;

use ryujinx_memory::range::{AddressRange, MultiRange};

/// Presented frames within which loading an evicted texture again means that evicting it
/// was a mistake.
const RELOAD_WINDOW_FRAMES: u64 = 900;
/// Number of evictions to remember.
const MAX_ENTRIES: usize = 4096;

/// Where a texture is in guest memory: its first address, and its size.
type Key = (u64, u64);

#[derive(Clone, Copy)]
struct Eviction {
    frame: u64,
    /// How often the texture had been loaded again by then.
    reloads: u8,
}

/// Recent evictions by the guest memory of the textures.
#[derive(Default)]
pub(super) struct EvictionHistory {
    evictions: HashMap<Key, Eviction>,
}

impl EvictionHistory {
    fn key(range: &MultiRange) -> Key {
        let subs = (0..range.count()).map(|i| range.get_sub_range(i));
        let size = subs.fold(0u64, |size, sub| size.saturating_add(sub.size()));
        let first = (range.count() != 0).then(|| range.get_sub_range(0).address());
        (first.unwrap_or(0), size)
    }

    /// Notes that a texture at `range` was evicted, after it had been loaded again
    /// `reloads` times.
    pub(super) fn note_eviction(&mut self, range: &MultiRange, reloads: u8, frame: u64) {
        if self.evictions.len() >= MAX_ENTRIES {
            self.evictions
                .retain(|_, eviction| Self::is_recent(eviction, frame));
            if self.evictions.len() >= MAX_ENTRIES {
                return;
            }
        }
        self.evictions
            .insert(Self::key(range), Eviction { frame, reloads });
    }

    /// Returns how often a texture that is created at `range` was loaded again soon after
    /// being evicted, including this time.
    pub(super) fn take_reloads(&mut self, range: &MultiRange, frame: u64) -> u8 {
        if self.evictions.is_empty() {
            return 0;
        }
        self.evictions
            .remove(&Self::key(range))
            .filter(|eviction| Self::is_recent(eviction, frame))
            .map_or(0, |eviction| eviction.reloads.saturating_add(1))
    }

    /// Number of evictions remembered.
    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.evictions.len()
    }

    const fn is_recent(eviction: &Eviction, frame: u64) -> bool {
        frame.saturating_sub(eviction.frame) <= RELOAD_WINDOW_FRAMES
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_reloads_within_the_window() {
        let mut history = EvictionHistory::default();
        let range = MultiRange::single(0x1000, 0x4000);
        assert_eq!(history.take_reloads(&range, 0), 0, "never evicted");

        history.note_eviction(&range, 0, 100);
        assert_eq!(history.take_reloads(&range, 130), 1);
        assert_eq!(history.take_reloads(&range, 130), 0, "counts once");

        history.note_eviction(&range, 1, 200);
        assert_eq!(history.take_reloads(&range, 200 + RELOAD_WINDOW_FRAMES), 2);
        history.note_eviction(&range, 2, 200);
        assert_eq!(
            history.take_reloads(&range, 201 + RELOAD_WINDOW_FRAMES),
            0,
            "evicting it was right after all"
        );
        history.note_eviction(&range, u8::MAX, 300);
        assert_eq!(history.take_reloads(&range, 300), u8::MAX);
    }

    #[test]
    fn other_textures_do_not_count() {
        let mut history = EvictionHistory::default();
        history.note_eviction(&MultiRange::single(0x1000, 0x4000), 0, 0);
        assert_eq!(
            history.take_reloads(&MultiRange::single(0x1000, 0x2000), 1),
            0
        );
        assert_eq!(
            history.take_reloads(&MultiRange::single(0x5000, 0x4000), 1),
            0
        );
        assert_eq!(
            history.take_reloads(&MultiRange::single(0x1000, 0x4000), 1),
            1
        );
    }

    #[test]
    fn number_of_entries_is_limited() {
        let mut history = EvictionHistory::default();
        let range = |i: u64| MultiRange::single(i * 0x1000, 0x1000);
        for i in 0..2 * MAX_ENTRIES as u64 {
            history.note_eviction(&range(i), 0, 0);
        }
        assert_eq!(history.evictions.len(), MAX_ENTRIES);
        // Outdated ones make room.
        let frame = RELOAD_WINDOW_FRAMES + 1;
        history.note_eviction(&range(0), 0, frame);
        assert_eq!(history.evictions.len(), 1);
        assert_eq!(history.take_reloads(&range(0), frame), 1);
    }
}
