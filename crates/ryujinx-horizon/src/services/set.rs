// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! `set` -- the user settings service (`ISettingsServer`): language codes + region.
//!
//! Distinct from `set:sys` (`ISystemSettingsServer`, which reports the firmware
//! version). Boot-critical: a game queries the available language codes during
//! early init, and if `set` is absent it proceeds with a null session handle and
//! aborts (`nn::sf` result). Mirrors C#
//! `Ryujinx.HLE/HOS/Services/Settings/ISettingsServer`.

use crate::services::UNKNOWN_COMMAND;
use crate::sf::service::{IpcService, ServiceContext, ServiceReply};

/// The available system language codes in `nn::settings::Language` index order
/// (port of C# `SystemStateMgr.LanguageCodes`); each is packed little-endian into
/// an 8-byte `nn::settings::LanguageCode`.
const LANGUAGE_CODES: [&str; 20] = [
    "ja", "en-US", "fr", "de", "it", "es", "zh-CN", "ko", "nl", "pt", "ru", "zh-TW", "en-GB",
    "fr-CA", "es-419", "zh-Hans", "zh-Hant", "pt-BR", "pl", "th",
];

/// The legacy `*Count`/`*Codes` commands expose at most this many codes (C# caps
/// `GetAvailableLanguageCode[s|Count]` at `0xF`); the `*2` variants expose all.
const LEGACY_LANGUAGE_CODE_COUNT: usize = 0xF;

/// Default system language index (`en-US`), matching `set:sys`'s default.
const DEFAULT_LANGUAGE_INDEX: usize = 1;
/// Default region code (`USA`), matching `set:sys`'s default.
const REGION_USA: u32 = 1;

/// `ISettingsServer` command ids.
mod cmd {
    pub const GET_LANGUAGE_CODE: u32 = 0;
    pub const GET_AVAILABLE_LANGUAGE_CODES: u32 = 1;
    pub const MAKE_LANGUAGE_CODE: u32 = 2;
    pub const GET_AVAILABLE_LANGUAGE_CODE_COUNT: u32 = 3;
    pub const GET_REGION_CODE: u32 = 4;
    pub const GET_AVAILABLE_LANGUAGE_CODES2: u32 = 5;
    pub const GET_AVAILABLE_LANGUAGE_CODE_COUNT2: u32 = 6;
    pub const GET_QUEST_FLAG: u32 = 8;
}

mod rc {
    use crate::services::result;
    /// `MakeLanguageCode` index out of range (C# settings `LanguageOutOfRange`).
    pub const LANGUAGE_OUT_OF_RANGE: u32 = result(105, 625);
}

/// Pack a language-code string into its little-endian 8-byte `LanguageCode`.
fn pack_language_code(code: &str) -> [u8; 8] {
    let mut out = [0u8; 8];
    for (slot, byte) in out.iter_mut().zip(code.bytes()) {
        *slot = byte;
    }
    out
}

/// `set` -- the user settings service (`ISettingsServer`). The defaults match
/// `set:sys` (`en-US` / `USA`).
#[derive(Debug, Clone)]
pub struct Set {
    /// The packed system `LanguageCode`.
    language: [u8; 8],
}

impl Default for Set {
    fn default() -> Self {
        Self {
            language: pack_language_code(LANGUAGE_CODES[DEFAULT_LANGUAGE_INDEX]),
        }
    }
}

impl Set {
    /// Create the user settings service.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Report `language` (a packed `nn::settings::LanguageCode`) as the system language.
    #[must_use]
    pub const fn with_language(mut self, language: u64) -> Self {
        self.language = language.to_le_bytes();
        self
    }

    /// Write up to `max` language codes -- and no more than the guest's output
    /// buffer holds -- into the receive buffer, replying with the number written.
    /// Shared by `GetAvailableLanguageCodes` (cmd 1) and `...Codes2` (cmd 5).
    fn available_language_codes(ctx: &ServiceContext, max: usize) -> ServiceReply {
        let buf_codes = ctx
            .request
            .out_buffer(0)
            .map_or(0, |(_, size)| usize::try_from(size).unwrap_or(0) / 8);
        let count = max.min(buf_codes).min(LANGUAGE_CODES.len());
        let mut data = Vec::with_capacity(count * 8);
        for code in &LANGUAGE_CODES[..count] {
            data.extend_from_slice(&pack_language_code(code));
        }
        let count_u32 = u32::try_from(count).unwrap_or(0);
        ServiceReply {
            recv_data: data,
            ..ServiceReply::ok(count_u32.to_le_bytes().to_vec())
        }
    }
}

impl IpcService for Set {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            cmd::GET_LANGUAGE_CODE => ServiceReply::ok(self.language.to_vec()),
            cmd::GET_AVAILABLE_LANGUAGE_CODES => {
                Self::available_language_codes(ctx, LEGACY_LANGUAGE_CODE_COUNT)
            }
            cmd::MAKE_LANGUAGE_CODE => {
                let index = ctx
                    .input
                    .get(0..4)
                    .and_then(|b| <[u8; 4]>::try_from(b).ok())
                    .and_then(|b| usize::try_from(u32::from_le_bytes(b)).ok())
                    .unwrap_or(usize::MAX);
                LANGUAGE_CODES.get(index).map_or_else(
                    || ServiceReply::err(rc::LANGUAGE_OUT_OF_RANGE),
                    |code| ServiceReply::ok(pack_language_code(code).to_vec()),
                )
            }
            cmd::GET_AVAILABLE_LANGUAGE_CODE_COUNT => {
                let count = LANGUAGE_CODES.len().min(LEGACY_LANGUAGE_CODE_COUNT);
                ServiceReply::ok(u32::try_from(count).unwrap_or(0).to_le_bytes().to_vec())
            }
            cmd::GET_REGION_CODE => ServiceReply::ok(REGION_USA.to_le_bytes().to_vec()),
            cmd::GET_AVAILABLE_LANGUAGE_CODES2 => {
                Self::available_language_codes(ctx, LANGUAGE_CODES.len())
            }
            cmd::GET_AVAILABLE_LANGUAGE_CODE_COUNT2 => ServiceReply::ok(
                u32::try_from(LANGUAGE_CODES.len())
                    .unwrap_or(0)
                    .to_le_bytes()
                    .to_vec(),
            ),
            // GetQuestFlag() -> bool: false (a retail, non-kiosk unit).
            cmd::GET_QUEST_FLAG => ServiceReply::ok(vec![0]),
            // GetKeyboardLayout(7) -> u32 (`1` = EnglishUs).
            7 => ServiceReply::ok(1u32.to_le_bytes().to_vec()),
            // GetDeviceNickName(11) -> buffer<0x80> ("SwitchEmu").
            11 => {
                let mut out = vec![0u8; 0x80];
                let name = b"SwitchEmu";
                out[..name.len()].copy_from_slice(name);
                if ctx.request.out_buffer(0).is_some() {
                    ServiceReply {
                        recv_data: out,
                        ..ServiceReply::ok(vec![])
                    }
                } else {
                    ServiceReply::ok(out)
                }
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{DEFAULT_LANGUAGE_INDEX, LANGUAGE_CODES, Set, cmd};
    use crate::sf::hipc::HipcMessage;
    use crate::sf::service::{IpcService, ServiceContext};

    fn call(svc: &mut Set, command_id: u32, request: &HipcMessage) -> super::ServiceReply {
        svc.dispatch(&ServiceContext {
            command_id,
            input: &[],
            request,
        })
    }

    #[test]
    fn get_language_code_is_en_us() {
        let request = HipcMessage::default();
        let reply = call(&mut Set::new(), cmd::GET_LANGUAGE_CODE, &request);
        assert_eq!(reply.result, 0);
        // "en-US" packed little-endian, null-padded to 8 bytes.
        assert_eq!(&reply.output[0..5], b"en-US");
        assert_eq!(&reply.output[5..8], &[0, 0, 0]);
        assert_eq!(super::LANGUAGE_CODES[DEFAULT_LANGUAGE_INDEX], "en-US");
    }

    #[test]
    fn get_language_code_reports_the_configured_language() {
        let request = HipcMessage::default();
        let mut set = Set::new().with_language(u64::from_le_bytes(*b"fr-CA\0\0\0"));
        let reply = call(&mut set, cmd::GET_LANGUAGE_CODE, &request);
        assert_eq!(reply.result, 0);
        assert_eq!(reply.output, b"fr-CA\0\0\0");
    }

    #[test]
    fn region_code_is_usa() {
        let request = HipcMessage::default();
        let reply = call(&mut Set::new(), cmd::GET_REGION_CODE, &request);
        assert_eq!(reply.result, 0);
        assert_eq!(
            u32::from_le_bytes(reply.output[0..4].try_into().unwrap()),
            1
        );
    }

    #[test]
    fn language_code_counts() {
        let request = HipcMessage::default();
        let c1 = call(
            &mut Set::new(),
            cmd::GET_AVAILABLE_LANGUAGE_CODE_COUNT,
            &request,
        );
        assert_eq!(u32::from_le_bytes(c1.output[0..4].try_into().unwrap()), 0xF);
        let c2 = call(
            &mut Set::new(),
            cmd::GET_AVAILABLE_LANGUAGE_CODE_COUNT2,
            &request,
        );
        assert_eq!(
            u32::from_le_bytes(c2.output[0..4].try_into().unwrap()) as usize,
            LANGUAGE_CODES.len()
        );
    }

    #[test]
    fn available_codes2_fills_buffer() {
        // A receive buffer for 20 codes (160 bytes) -> all 20 returned in recv_data.
        let request = HipcMessage {
            recv_buffers: vec![crate::sf::hipc::HipcBufferDescriptor {
                address: 0x1000,
                size: 160,
                mode: 0,
            }],
            ..HipcMessage::default()
        };
        let reply = call(
            &mut Set::new(),
            cmd::GET_AVAILABLE_LANGUAGE_CODES2,
            &request,
        );
        assert_eq!(reply.result, 0);
        assert_eq!(
            u32::from_le_bytes(reply.output[0..4].try_into().unwrap()) as usize,
            20
        );
        assert_eq!(reply.recv_data.len(), 160);
        assert_eq!(&reply.recv_data[0..2], b"ja"); // index 0
        assert_eq!(&reply.recv_data[8..13], b"en-US"); // index 1
    }

    #[test]
    fn quest_flag_is_false() {
        let request = HipcMessage::default();
        let reply = call(&mut Set::new(), cmd::GET_QUEST_FLAG, &request);
        assert_eq!(reply.result, 0);
        assert_eq!(reply.output, vec![0]);
    }
}
