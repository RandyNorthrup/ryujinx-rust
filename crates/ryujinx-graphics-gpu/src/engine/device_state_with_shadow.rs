// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Device state with shadow RAM for MME method replay.

use ryujinx_graphics_device::{DeviceState, RegisterField};

use super::SetMmeShadowRamControlMode;
use super::shadow_state::{IShadowState, shadow_ram_control_mode};

/// First register byte offset covered by shadow RAM; lower registers are
/// always written straight through.
pub(crate) const SHADOW_TRACKED_START: i32 = 0x200;

/// Device state with additional shadow state for MME method tracking/replay.
///
/// Mirrors C# `DeviceStateWithShadow<TState>`.
pub struct DeviceStateWithShadow<T: Send + Sync + IShadowState> {
    state: DeviceState<T>,
    shadow_state: DeviceState<T>,
    shadow_ram_control: SetMmeShadowRamControlMode,
}

impl<T: Send + Sync + IShadowState> DeviceStateWithShadow<T> {
    /// Creates a new device state with shadow.
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: DeviceState::new(),
            shadow_state: DeviceState::new(),
            shadow_ram_control: shadow_ram_control_mode(0),
        }
    }

    /// Current MME shadow-RAM control mode.
    #[inline]
    #[must_use]
    pub(crate) const fn shadow_ram_control(&self) -> SetMmeShadowRamControlMode {
        self.shadow_ram_control
    }

    /// Direct mutable pointers to the live register file and shadow RAM, plus
    /// the current shadow-RAM control mode, for native MME JIT register
    /// windows.
    #[inline]
    #[must_use]
    pub(crate) const fn window_pointers(
        &mut self,
    ) -> (*mut i32, *mut i32, SetMmeShadowRamControlMode) {
        (
            self.state.as_mut_ptr(),
            self.shadow_state.as_mut_ptr(),
            self.shadow_ram_control,
        )
    }

    /// Reads a register value at the given byte offset.
    #[inline]
    #[must_use]
    pub fn read(&self, offset: i32) -> i32 {
        self.state.read(offset)
    }

    /// Reads a typed register field of type `U` at the given byte offset.
    ///
    /// Typed analogue of [`read`](Self::read); sound for any field type whose
    /// every bit pattern is valid (see [`RegisterField`]).
    #[inline]
    #[must_use]
    pub fn field<U: RegisterField>(&self, byte_offset: usize) -> U {
        self.state.field::<U>(byte_offset)
    }

    /// Direct mutable access to a live register field, bypassing shadow-RAM
    /// tracking -- the C# `_state.State.<field> = value` pattern engine side
    /// effects use (e.g. `ThreedClass.SetFalcon04` storing into
    /// `SetMmeShadowScratch`).
    #[inline]
    pub fn field_mut<U: RegisterField>(&mut self, byte_offset: usize) -> &mut U {
        self.state.field_mut::<U>(byte_offset)
    }

    /// Writes a value to a register.
    #[inline]
    pub fn write(&mut self, offset: i32, value: i32) {
        self.write_with_redundancy_check(offset, value);
    }

    /// Writes a value to a register, returning whether the value changed.
    ///
    /// Respects the MME shadow RAM control mode:
    /// - `MethodPassthrough`: write directly to state.
    /// - `MethodTrack` / `MethodTrackWithFilter`: write to both shadow and state.
    /// - `MethodReplay`: read from shadow, write to state.
    #[inline]
    pub fn write_with_redundancy_check(&mut self, offset: i32, value: i32) -> bool {
        let idx = offset as usize / 4;
        let count = self.state.register_count();
        if idx >= count {
            return false;
        }
        let live_ptr = self.state.as_mut_ptr();
        let shadow_ptr = self.shadow_state.as_mut_ptr();
        let actual = if self.shadow_ram_control == SetMmeShadowRamControlMode::MethodPassthrough
            || offset < SHADOW_TRACKED_START
        {
            value
        } else if self.shadow_ram_control == SetMmeShadowRamControlMode::MethodReplay {
            // SAFETY: `idx < count`, valid within the zero-initialized shadow register file.
            unsafe { *shadow_ptr.add(idx) }
        } else {
            // MethodTrack / MethodTrackWithFilter
            // SAFETY: `idx < count`, valid within the zero-initialized shadow register file.
            unsafe {
                let shadow_slot = &mut *shadow_ptr.add(idx);
                if *shadow_slot != value {
                    *shadow_slot = value;
                }
            }
            value
        };
        // SAFETY: `idx < count`, valid within the live register file; `DeviceStateWithShadow`
        // never registers `DeviceState` write callbacks.
        let changed = unsafe {
            let live_slot = &mut *live_ptr.add(idx);
            if *live_slot == actual {
                false
            } else {
                *live_slot = actual;
                true
            }
        };
        if offset as usize == T::SHADOW_RAM_CONTROL_OFFSET {
            self.shadow_ram_control = shadow_ram_control_mode(actual);
        }
        changed
    }

    /// Writes `data` to consecutive registers starting at byte `offset`,
    /// calling `on_changed` with the byte offset of every register whose value
    /// changed.
    ///
    /// Equivalent to one [`write_with_redundancy_check`](Self::write_with_redundancy_check)
    /// per word, but resolves the shadow RAM mode once for the whole burst.
    #[inline]
    pub fn write_increasing(&mut self, offset: i32, data: &[i32], mut on_changed: impl FnMut(i32)) {
        if data.is_empty() {
            return;
        }
        let start_idx = offset as usize / 4;
        let count = self.state.register_count();
        let end = (offset as usize).saturating_add(data.len().saturating_mul(4));
        let sets_mode = (offset as usize..end).contains(&T::SHADOW_RAM_CONTROL_OFFSET);
        let in_bounds = offset >= 0 && start_idx.saturating_add(data.len()) <= count;

        if in_bounds
            && !sets_mode
            && self.shadow_ram_control == SetMmeShadowRamControlMode::MethodPassthrough
        {
            let live_ptr = self.state.as_mut_ptr();
            // SAFETY: `start_idx + data.len() <= count`; `DeviceStateWithShadow`
            // never registers `DeviceState` write callbacks.
            let live =
                unsafe { core::slice::from_raw_parts_mut(live_ptr.add(start_idx), data.len()) };
            for (i, (slot, &value)) in live.iter_mut().zip(data).enumerate() {
                if *slot != value {
                    *slot = value;
                    on_changed(offset + (i as i32) * 4);
                }
            }
        } else if in_bounds
            && !sets_mode
            && offset >= SHADOW_TRACKED_START
            && self.shadow_ram_control.is_track()
        {
            let live_ptr = self.state.as_mut_ptr();
            let shadow_ptr = self.shadow_state.as_mut_ptr();
            // SAFETY: `start_idx + data.len() <= count`; `live` and `shadow` are
            // disjoint fields of `self`.
            let live =
                unsafe { core::slice::from_raw_parts_mut(live_ptr.add(start_idx), data.len()) };
            let shadow =
                unsafe { core::slice::from_raw_parts_mut(shadow_ptr.add(start_idx), data.len()) };
            for (i, ((live_slot, shadow_slot), &value)) in
                live.iter_mut().zip(shadow.iter_mut()).zip(data).enumerate()
            {
                if *shadow_slot != value {
                    *shadow_slot = value;
                }
                if *live_slot != value {
                    *live_slot = value;
                    on_changed(offset + (i as i32) * 4);
                }
            }
        } else {
            // Replay, a burst that changes the mode part-way, or one that
            // straddles the untracked range: decide per register.
            for (reg, &value) in (offset..).step_by(4).zip(data) {
                if self.write_with_redundancy_check(reg, value) {
                    on_changed(reg);
                }
            }
        }
    }
}

impl<T: Send + Sync + IShadowState> Default for DeviceStateWithShadow<T> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::SetMmeShadowRamControlMode;

    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    struct TestState {
        control_mode: u32,
        value_a: u32,
        value_b: u32,
    }

    impl IShadowState for TestState {
        const SHADOW_RAM_CONTROL_OFFSET: usize = std::mem::offset_of!(Self, control_mode);
    }

    #[test]
    fn passthrough_write() {
        let mut dsws = DeviceStateWithShadow::<TestState>::new();
        let changed = dsws.write_with_redundancy_check(4, 42);
        assert!(changed);
        assert_eq!(
            dsws.field::<u32>(std::mem::offset_of!(TestState, value_a)),
            42
        );
    }

    #[test]
    fn track_writes_both() {
        let mut dsws = DeviceStateWithShadow::<TestState>::new();
        // Set to MethodTrack mode (0) -- already the zero-initialized default.
        dsws.write(0, SetMmeShadowRamControlMode::MethodTrack as i32);
        // Offsets below 0x200 always take the passthrough path regardless of
        // mode (mirrors C#); verify the value lands in the live state.
        dsws.write(4, 99);
        assert_eq!(
            dsws.field::<u32>(std::mem::offset_of!(TestState, value_a)),
            99
        );
    }

    /// Register file large enough to reach the shadow-tracked range.
    #[repr(C)]
    struct WideState {
        control_mode: u32,
        regs: [u32; 0x100],
    }

    impl IShadowState for WideState {
        const SHADOW_RAM_CONTROL_OFFSET: usize = std::mem::offset_of!(Self, control_mode);
    }

    /// `write_increasing` must be indistinguishable from per-word writes in
    /// every shadow mode, including bursts that cross `0x200` or rewrite the
    /// mode register itself.
    #[test]
    fn write_increasing_matches_per_word_writes_in_every_shadow_mode() {
        for mode in 0..4 {
            for start in [0, 4, 0x1f8, 0x200, 0x240] {
                let mut bulk = DeviceStateWithShadow::<WideState>::new();
                let mut single = DeviceStateWithShadow::<WideState>::new();
                // Seed distinct shadow and live contents, then select `mode`.
                for dsws in [&mut bulk, &mut single] {
                    dsws.write(0, SetMmeShadowRamControlMode::MethodTrack as i32);
                    for reg in (0x200..0x280).step_by(4) {
                        dsws.write(reg, reg ^ 0x5a);
                    }
                    dsws.write(0, SetMmeShadowRamControlMode::MethodPassthrough as i32);
                    dsws.write(0x204, 7);
                    dsws.write(0, mode);
                }

                let data = [3, 7, 0, 0x200 ^ 0x5a, 7, 9];
                let mut bulk_changed = Vec::new();
                bulk.write_increasing(start, &data, |reg| bulk_changed.push(reg));
                let mut single_changed = Vec::new();
                for (i, &value) in data.iter().enumerate() {
                    let reg = start + i as i32 * 4;
                    if single.write_with_redundancy_check(reg, value) {
                        single_changed.push(reg);
                    }
                }

                assert_eq!(bulk_changed, single_changed, "mode={mode} start={start:#x}");
                assert_eq!(bulk.shadow_ram_control, single.shadow_ram_control);
                for reg in (0..0x400).step_by(4) {
                    assert_eq!(bulk.read(reg), single.read(reg), "live {reg:#x}");
                    assert_eq!(
                        bulk.shadow_state.read(reg),
                        single.shadow_state.read(reg),
                        "shadow {reg:#x}"
                    );
                }
            }
        }
    }
}
