// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The cabinet (amiibo settings) applet. Port of C#
//! `Ryujinx.HLE.HOS.Applets.Cabinet.CabinetApplet`.
//!
//! The system launches this applet to configure an amiibo (nickname / owner) or
//! to format one. On hardware the nickname flow scans a physical amiibo through a
//! UI; headless there is no amiibo or UI, so the applet completes immediately with
//! the register info echoed back (or reset, for the formatter modes) -- the same
//! UI-less pattern the other applets use. It needs no live `nfp` device.

use super::applet::{AppletStateChangedEvent, IApplet, RESULT_SUCCESS};
use super::session::AppletSession;

/// Offset of the `Type` byte in `StartParamForAmiiboSettings`.
const START_PARAM_TYPE_OFFSET: usize = 1;
/// Offset of the `RegisterInfo` block, identical in the start param and the
/// return value (both are `Pack = 1`: 4 leading bytes, a `u64`, then the
/// `0x58`-byte `TagInfo`).
const REGISTER_INFO_OFFSET: usize = 100;
/// Size of the `RegisterInfo` block (`[StructLayout(Size = 0x100)]`).
const REGISTER_INFO_SIZE: usize = 0x100;
/// Size of `ReturnValueForAmiiboSettings` (flag + 3 pad + `DeviceHandle` u64 +
/// `TagInfo` 0x58 + `RegisterInfo` 0x100 + `IgnoredBySdknso` 0x24).
const RETURN_VALUE_SIZE: usize = 0x188;

/// `AmiiboSettingsReturnFlag::HasRegisterInfo`.
const HAS_REGISTER_INFO: u8 = 4;

/// The cabinet (amiibo settings) applet.
pub struct CabinetApplet {
    state_changed: AppletStateChangedEvent,
}

impl CabinetApplet {
    /// Creates a cabinet applet that signals `state_changed` when it completes.
    #[must_use]
    pub const fn new(state_changed: AppletStateChangedEvent) -> Self {
        Self { state_changed }
    }
}

impl IApplet for CabinetApplet {
    fn start(&mut self, normal: &AppletSession, _interactive: &AppletSession) -> u32 {
        let _launch_params = normal.pop();
        let start_param = normal.pop().unwrap_or_default();
        let amiibo_type = start_param
            .get(START_PARAM_TYPE_OFFSET)
            .copied()
            .unwrap_or(0);

        // ReturnValueForAmiiboSettings: report register info available, with a
        // zero device handle and empty tag info.
        let mut response = vec![0u8; RETURN_VALUE_SIZE];
        response[0] = HAS_REGISTER_INFO;

        // The formatter modes (Type 1 / 3) reset the register info; the nickname /
        // owner mode (and any other) echoes the register info back unchanged
        // (there is no UI / amiibo to update it).
        if !matches!(amiibo_type, 1 | 3) {
            if let Some(register_info) =
                start_param.get(REGISTER_INFO_OFFSET..REGISTER_INFO_OFFSET + REGISTER_INFO_SIZE)
            {
                response[REGISTER_INFO_OFFSET..REGISTER_INFO_OFFSET + REGISTER_INFO_SIZE]
                    .copy_from_slice(register_info);
            }
        }

        normal.push(response);
        self.state_changed.signal();
        RESULT_SUCCESS
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CabinetApplet, HAS_REGISTER_INFO, REGISTER_INFO_OFFSET, REGISTER_INFO_SIZE,
        RETURN_VALUE_SIZE, START_PARAM_TYPE_OFFSET,
    };
    use crate::applets::applet::{AppletStateChangedEvent, IApplet, RESULT_SUCCESS};
    use crate::applets::session::AppletSession;

    /// A 424-byte `StartParamForAmiiboSettings` with the given `type` and a
    /// register-info block filled with `fill`.
    fn start_param(amiibo_type: u8, fill: u8) -> Vec<u8> {
        let mut bytes = vec![0u8; 0x1A8];
        bytes[START_PARAM_TYPE_OFFSET] = amiibo_type;
        bytes[REGISTER_INFO_OFFSET..REGISTER_INFO_OFFSET + REGISTER_INFO_SIZE].fill(fill);
        bytes
    }

    fn run(start: Vec<u8>) -> (Vec<u8>, bool) {
        let event = AppletStateChangedEvent::new();
        let mut applet = CabinetApplet::new(event.clone());
        let host = AppletSession::new();
        host.push(vec![]); // launch params
        host.push(start);
        assert_eq!(
            applet.start(&host.consumer(), &AppletSession::new()),
            RESULT_SUCCESS
        );
        (host.pop().unwrap_or_default(), event.is_signaled())
    }

    #[test]
    fn nickname_mode_echoes_the_register_info() {
        let (response, signaled) = run(start_param(0, 0xAB));
        assert!(signaled);
        assert_eq!(response.len(), RETURN_VALUE_SIZE);
        assert_eq!(response[0], HAS_REGISTER_INFO);
        // The register info is echoed back unchanged.
        assert!(
            response[REGISTER_INFO_OFFSET..REGISTER_INFO_OFFSET + REGISTER_INFO_SIZE]
                .iter()
                .all(|&b| b == 0xAB)
        );
        // The device handle (offset 4) is the dummy zero handle.
        assert_eq!(&response[4..12], &0u64.to_le_bytes());
    }

    #[test]
    fn formatter_mode_resets_the_register_info() {
        for amiibo_type in [1u8, 3] {
            let (response, _) = run(start_param(amiibo_type, 0xAB));
            assert_eq!(response[0], HAS_REGISTER_INFO);
            // The formatter clears the register info.
            assert!(
                response[REGISTER_INFO_OFFSET..REGISTER_INFO_OFFSET + REGISTER_INFO_SIZE]
                    .iter()
                    .all(|&b| b == 0)
            );
        }
    }
}
