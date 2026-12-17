// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Shadow state interface for MME shadow RAM control.

use crate::engine::SetMmeShadowRamControlMode;

/// State interface exposing the location of the shadow RAM control register.
///
/// Types implementing this trait can participate in the
/// [`DeviceStateWithShadow`](super::device_state_with_shadow::DeviceStateWithShadow)
/// register read/write flow.
///
/// The shadow RAM control mode is read directly from the raw register file by
/// byte offset rather than through a typed `&self` accessor: the backing
/// register file ([`DeviceState`](ryujinx_graphics_device::DeviceState)) never
/// materializes the state struct by value, because guest-written registers may
/// hold bit patterns that are not valid values of the struct's typed fields.
pub trait IShadowState {
    /// Byte offset of the `SetMmeShadowRamControl` register within the state
    /// struct (typically `offset_of!(Self, set_mme_shadow_ram_control)`).
    const SHADOW_RAM_CONTROL_OFFSET: usize;
}

/// Decode the MME shadow RAM control mode from a raw register value.
///
/// Mirrors the C# `(SetMmeShadowRamControlMode)(value & 3)` masking. Using an
/// explicit `match` (rather than a transmute) keeps this sound for any raw
/// 32-bit value the guest may have written.
#[must_use]
pub const fn shadow_ram_control_mode(raw: i32) -> SetMmeShadowRamControlMode {
    match raw & 0x3 {
        0 => SetMmeShadowRamControlMode::MethodTrack,
        1 => SetMmeShadowRamControlMode::MethodTrackWithFilter,
        2 => SetMmeShadowRamControlMode::MethodPassthrough,
        // Only `0..=3` is reachable after masking with `0x3`.
        _ => SetMmeShadowRamControlMode::MethodReplay,
    }
}
