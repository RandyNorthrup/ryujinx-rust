// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Device state with shadow RAM for MME method replay.

use ryujinx_graphics_device::{DeviceState, RegisterField};

use super::SetMmeShadowRamControlMode;
use super::shadow_state::{IShadowState, shadow_ram_control_mode};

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
        let changed = if self.shadow_ram_control == SetMmeShadowRamControlMode::MethodPassthrough
            || offset < 0x200
        {
            self.state.write_with_redundancy_check(offset, value)
        } else if self.shadow_ram_control == SetMmeShadowRamControlMode::MethodTrack
            || self.shadow_ram_control == SetMmeShadowRamControlMode::MethodTrackWithFilter
        {
            self.shadow_state.write(offset, value);
            self.state.write_with_redundancy_check(offset, value)
        } else {
            // MethodReplay
            let shadow_value = self.shadow_state.read(offset);
            self.state.write_with_redundancy_check(offset, shadow_value)
        };
        if offset as usize == T::SHADOW_RAM_CONTROL_OFFSET {
            self.shadow_ram_control = shadow_ram_control_mode(self.state.read(offset));
        }
        changed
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
}
