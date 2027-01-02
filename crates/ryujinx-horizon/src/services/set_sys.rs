// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! `set:sys` -- the system settings service (the boot-critical subset).
//!
//! Provides the firmware version (queried early in boot) and settings-item
//! values. Mirrors C# `Ryujinx.Horizon.Sm`-hosted `ISystemSettingsServer`.

use std::collections::HashMap;

use crate::services::UNKNOWN_COMMAND;
use crate::sf::service::{IpcService, ServiceContext, ServiceReply};

/// `set:sys` command ids (this HLE subset).
pub mod command {
    /// `GetFirmwareVersion() -> SystemVersion` (0x100-byte struct).
    pub const GET_FIRMWARE_VERSION: u32 = 3;
    /// `GetFirmwareVersion2() -> SystemVersion`.
    pub const GET_FIRMWARE_VERSION2: u32 = 4;
    /// `GetColorSetId() -> i32`.
    pub const GET_COLOR_SET_ID: u32 = 23;
    /// `SetColorSetId(i32)`.
    pub const SET_COLOR_SET_ID: u32 = 24;
    /// `GetSettingsItemValueSize(name, key) -> u64`.
    pub const GET_SETTINGS_ITEM_VALUE_SIZE: u32 = 37;
    /// `GetSettingsItemValue(name, key) -> bytes`. Variable inputs are
    /// length-prefixed (`u32`): `[name_len][name][key_len][key]`.
    pub const GET_SETTINGS_ITEM_VALUE: u32 = 38;
    /// `IsUserSystemClockAutomaticCorrectionEnabled() -> bool`.
    pub const IS_USER_SYSTEM_CLOCK_AUTOMATIC_CORRECTION_ENABLED: u32 = 60;
    /// `GetDebugModeFlag() -> bool`.
    pub const GET_DEBUG_MODE_FLAG: u32 = 62;
    /// `GetSerialNumber() -> SerialNumber` (0x18-byte ASCII).
    pub const GET_SERIAL_NUMBER: u32 = 68;
    /// `GetDeviceNickName() -> buffer<DeviceNickName, 0x16>` (0x80 bytes).
    pub const GET_DEVICE_NICK_NAME: u32 = 77;
    /// `SetDeviceNickName(buffer<DeviceNickName, 0x15>)`.
    pub const SET_DEVICE_NICK_NAME: u32 = 78;
    /// `GetMiiAuthorId() -> nn::util::Uuid` (16 bytes).
    pub const GET_MII_AUTHOR_ID: u32 = 90;
}

/// `set:sys` result codes (module 105).
mod rc {
    use crate::services::result;
    /// `NullDeviceNicknameBuffer` (module 105, desc 1163).
    pub const NULL_DEVICE_NICKNAME_BUFFER: u32 = result(105, 1163);
}

/// Size of the `SystemVersion` structure returned by `GetFirmwareVersion`.
pub const SYSTEM_VERSION_SIZE: usize = 0x100;
/// Offset of the display-version string within `SystemVersion`.
const DISPLAY_VERSION_OFFSET: usize = 0x68;

/// A Horizon firmware version (the fields HLE boot cares about).
#[derive(Debug, Clone)]
pub struct SystemVersion {
    /// Major version (e.g. 19).
    pub major: u8,
    /// Minor version.
    pub minor: u8,
    /// Micro version.
    pub micro: u8,
    /// Human-readable display version (e.g. "22.1.0").
    pub display_version: String,
}

impl SystemVersion {
    /// Serialize into the 0x100-byte `SystemVersion` layout.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = vec![0u8; SYSTEM_VERSION_SIZE];
        out[0] = self.major;
        out[1] = self.minor;
        out[2] = self.micro;
        // Platform string at 0x08..0x28: "NX"
        out[0x08..0x0A].copy_from_slice(b"NX");
        let dv = self.display_version.as_bytes();
        let n = dv.len().min(0x18 - 1); // null-terminated, 0x18-byte field
        out[DISPLAY_VERSION_OFFSET..DISPLAY_VERSION_OFFSET + n].copy_from_slice(&dv[..n]);
        // DisplayTitle string at 0x80..0x100: "NintendoSDK Firmware for NX <version>"
        let title = format!("NintendoSDK Firmware for NX {}", self.display_version);
        let tb = title.as_bytes();
        let tn = tb.len().min(0x80 - 1);
        out[0x80..0x80 + tn].copy_from_slice(&tb[..tn]);
        out
    }

    /// Parse a `SystemVersion` from the firmware's 0x100-byte layout (the
    /// `/file` entry of the `SystemVersion` system-data title's `RomFS`). Returns
    /// `None` if `bytes` is shorter than the structure.
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < SYSTEM_VERSION_SIZE {
            return None;
        }
        let dv = &bytes[DISPLAY_VERSION_OFFSET..DISPLAY_VERSION_OFFSET + 0x18];
        let end = dv.iter().position(|&b| b == 0).unwrap_or(dv.len());
        let display_version = String::from_utf8_lossy(&dv[..end]).into_owned();
        Some(Self {
            major: bytes[0],
            minor: bytes[1],
            micro: bytes[2],
            display_version,
        })
    }
}

/// The system settings service: the firmware version plus a `name!key` settings
/// store.
#[derive(Debug, Clone)]
pub struct SetSys {
    version: SystemVersion,
    /// The packed system `nn::settings::LanguageCode`.
    language: [u8; 8],
    settings: HashMap<String, Vec<u8>>,
    /// The UI theme colour set (C# `SystemState.ThemeColor`): `BasicWhite` (0) /
    /// `BasicBlack` (1). Read by `GetColorSetId`, written by `SetColorSetId`.
    color_set_id: i32,
    /// Console nickname (`GetDeviceNickName`/`SetDeviceNickName`).
    device_nickname: String,
}

impl SetSys {
    /// Create a `set:sys` reporting `version` with sensible default settings
    /// (system language `en-US`, region `USA`).
    #[must_use]
    pub fn new(version: SystemVersion) -> Self {
        let mut settings = HashMap::new();
        // LanguageCode "en-US" (packed, null-padded to 8 bytes).
        let language = *b"en-US\0\0\0";
        settings.insert("ns.platform_region!platform_region".to_owned(), vec![1]);
        settings.insert("systemlanguage!language".to_owned(), language.to_vec());
        settings.insert("region!region".to_owned(), 1u32.to_le_bytes().to_vec()); // USA
        settings.insert(
            "time!standard_user_clock_initial_year".to_owned(),
            2026i32.to_le_bytes().to_vec(),
        );
        settings.insert(
            "time!standard_steady_clock_test_offset_minutes".to_owned(),
            0i32.to_le_bytes().to_vec(),
        );
        settings.insert(
            "time!standard_steady_clock_rtc_update_interval_minutes".to_owned(),
            5i32.to_le_bytes().to_vec(),
        );
        settings.insert(
            "audio!audio_output_mode_hdmi".to_owned(),
            1u32.to_le_bytes().to_vec(),
        );
        settings.insert("hid!is_dbgc_enabled".to_owned(), vec![0]);
        settings.insert("nv!nv_debug_enabled".to_owned(), vec![0]);
        settings.insert("am!is_debug_mode_enabled".to_owned(), vec![0]);
        Self {
            version,
            language,
            settings,
            color_set_id: 0,
            device_nickname: "SwitchEmu".to_owned(),
        }
    }

    /// Report `language` (a packed `nn::settings::LanguageCode`) as the system language.
    #[must_use]
    pub fn with_language(mut self, language: u64) -> Self {
        self.language = language.to_le_bytes();
        self.set_item("systemlanguage", "language", self.language.to_vec());
        self
    }

    /// Set a settings item value for `"{name}!{key}"`.
    pub fn set_item(&mut self, name: &str, key: &str, value: Vec<u8>) {
        self.settings.insert(format!("{name}!{key}"), value);
    }

    /// Parse `(name, key)` from HIPC pointer/send buffers (`send_data[0]`,
    /// `send_data[1]`, NUL-terminated ASCII -- the real Switch wire protocol in
    /// C# `ISystemSettingsServer.GetSettingsItemValue*`), falling back to the
    /// inline length-prefixed layout when no send buffers were attached.
    fn get_settings_item(ctx: &ServiceContext) -> Option<String> {
        fn trim_nul(b: &[u8]) -> Option<&str> {
            let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
            core::str::from_utf8(&b[..end]).ok()
        }
        if let (Some(class_buf), Some(name_buf)) =
            (ctx.request.send_data.first(), ctx.request.send_data.get(1))
        {
            let name = trim_nul(class_buf)?;
            let key = trim_nul(name_buf)?;
            return Some(format!("{name}!{key}"));
        }
        let read_lp = |pos: usize| -> Option<(&str, usize)> {
            let len = u32::from_le_bytes(ctx.input.get(pos..pos + 4)?.try_into().ok()?) as usize;
            let start = pos + 4;
            let end = start.checked_add(len)?;
            let s = core::str::from_utf8(ctx.input.get(start..end)?).ok()?;
            Some((s, end))
        };
        let (name, next) = read_lp(0)?;
        let (key, _) = read_lp(next)?;
        Some(format!("{name}!{key}"))
    }
}

impl IpcService for SetSys {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // GetFirmwareVersion / GetFirmwareVersion2 -> buffer<FirmwareVersion, 0x1a, 0x100>.
            // Writes into the caller's recv-list buffer when present (the real
            // Switch wire contract), with inline fallback for descriptor-less unit tests.
            command::GET_FIRMWARE_VERSION | command::GET_FIRMWARE_VERSION2 => {
                let bytes = self.version.to_bytes();
                if ctx.request.out_buffer(0).is_some() {
                    ServiceReply {
                        recv_data: bytes,
                        ..ServiceReply::ok(vec![])
                    }
                } else {
                    ServiceReply::ok(bytes)
                }
            }
            // GetColorSetId() -> i32: the UI theme colour set.
            command::GET_COLOR_SET_ID => ServiceReply::ok(self.color_set_id.to_le_bytes().to_vec()),
            // SetColorSetId(i32): records the theme colour set. C# reads the
            // value unconditionally, so a short request defaults to 0.
            command::SET_COLOR_SET_ID => {
                self.color_set_id = ctx
                    .input
                    .get(0..4)
                    .map_or(0, |b| i32::from_le_bytes(b.try_into().expect("4 bytes")));
                ServiceReply::ok(vec![])
            }
            // GetSettingsItemValueSize(name, key) -> u64: the byte length the
            // matching GetSettingsItemValue would return. C# returns Success even
            // for an unknown item, writing no size (`ISystemSettingsServer`).
            command::GET_SETTINGS_ITEM_VALUE_SIZE => Self::get_settings_item(ctx)
                .and_then(|item| self.settings.get(&item))
                .map_or_else(
                    || ServiceReply::ok(vec![]),
                    |v| ServiceReply::ok((v.len() as u64).to_le_bytes().to_vec()),
                ),
            // GetSettingsItemValue(name, key) -> (u64, buffer<bytes, 6>). C#
            // returns Success even for an unknown item, leaving the reply buffer
            // untouched.
            command::GET_SETTINGS_ITEM_VALUE => Self::get_settings_item(ctx)
                .and_then(|item| self.settings.get(&item))
                .map_or_else(
                    || ServiceReply::ok(vec![]),
                    |v| {
                        if let Some((_, cap)) = ctx.request.out_buffer(0) {
                            let limit = usize::try_from(cap).unwrap_or(v.len());
                            let written = v.len().min(limit);
                            ServiceReply {
                                recv_data: v[..written].to_vec(),
                                ..ServiceReply::ok((written as u64).to_le_bytes().to_vec())
                            }
                        } else {
                            ServiceReply::ok(v.clone())
                        }
                    },
                ),
            // IsUserSystemClockAutomaticCorrectionEnabled() -> bool: C# reports true.
            command::IS_USER_SYSTEM_CLOCK_AUTOMATIC_CORRECTION_ENABLED => ServiceReply::ok(vec![1]),
            // GetDebugModeFlag() -> bool: false on a retail unit.
            command::GET_DEBUG_MODE_FLAG => ServiceReply::ok(vec![0]),
            // GetSerialNumber() -> nn::settings::system::SerialNumber (0x18-byte
            // NUL-padded ASCII). The fixed value Ryujinx reports.
            command::GET_SERIAL_NUMBER => {
                let mut serial = [0u8; 0x18];
                let raw = b"RYU00000000000";
                serial[..raw.len()].copy_from_slice(raw);
                ServiceReply::ok(serial.to_vec())
            }
            // GetDeviceNickName() -> buffer<DeviceNickName, 0x16> (0x80 bytes).
            command::GET_DEVICE_NICK_NAME => {
                let Some((addr, _)) = ctx.request.out_buffer(0) else {
                    return ServiceReply::err(rc::NULL_DEVICE_NICKNAME_BUFFER);
                };
                if addr == 0 {
                    return ServiceReply::err(rc::NULL_DEVICE_NICKNAME_BUFFER);
                }
                let mut out = vec![0u8; 0x80];
                let bytes = self.device_nickname.as_bytes();
                let n = bytes.len().min(0x80 - 1);
                out[..n].copy_from_slice(&bytes[..n]);
                ServiceReply {
                    recv_data: out,
                    ..ServiceReply::ok(vec![])
                }
            }
            // SetDeviceNickName(buffer<DeviceNickName, 0x15>).
            command::SET_DEVICE_NICK_NAME => {
                if let Some(buf) = ctx.request.send_data.first() {
                    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
                    self.device_nickname = String::from_utf8_lossy(&buf[..end]).into_owned();
                }
                ServiceReply::ok(vec![])
            }
            // GetMiiAuthorId() -> nn::util::Uuid: the fixed "RyuMiiNx" device id
            // (C# `Mii.Helper.GetDeviceId`, `5279754d69694e78` + 8 zero bytes).
            command::GET_MII_AUTHOR_ID => {
                let mut id = b"RyuMiiNx".to_vec();
                id.resize(16, 0);
                ServiceReply::ok(id)
            }
            // GetLanguageCode(0) -> u64.
            0 => ServiceReply::ok(self.language.to_vec()),
            // GetTvSettings(31) -> TvSettings (0x20 bytes; TvResolution::Auto=0,
            // RgbRange::Auto=0, gamma=1.0, contrast_ratio=1.0).
            31 => {
                let mut tv = vec![0u8; 0x20];
                tv[4..8].copy_from_slice(&0u32.to_le_bytes()); // TvResolution = Auto (selects native 1080p S1 / 2160p S2)
                tv[0x18..0x1C].copy_from_slice(&1.0f32.to_le_bytes()); // tv_gamma = 1.0
                tv[0x1C..0x20].copy_from_slice(&1.0f32.to_le_bytes()); // contrast_ratio = 1.0
                ServiceReply::ok(tv)
            }
            // GetAudioOutputMode(35) / GetPlatformRegion(99) / GetRegionCode(146) -> s32 (1).
            35 | 99 | 146 => ServiceReply::ok(1i32.to_le_bytes().to_vec()),
            // GetKeyboardLayout(64) -> u32 (1 = EnglishUs).
            64 => ServiceReply::ok(1u32.to_le_bytes().to_vec()),
            // GetTouchScreenMode(113) -> u32 (0 = Standard).
            113 => ServiceReply::ok(0u32.to_le_bytes().to_vec()),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{DISPLAY_VERSION_OFFSET, SetSys, SystemVersion, command};
    use crate::sf::hipc::HipcMessage;
    use crate::sf::service::{IpcService, ServiceContext};

    #[test]
    fn reports_firmware_version() {
        let mut svc = SetSys::new(SystemVersion {
            major: 22,
            minor: 1,
            micro: 0,
            display_version: "22.1.0".to_owned(),
        });
        let request = HipcMessage::default();
        let ctx = ServiceContext {
            command_id: command::GET_FIRMWARE_VERSION,
            input: &[],
            request: &request,
        };
        let reply = svc.dispatch(&ctx);
        assert_eq!(reply.result, 0);
        assert_eq!(&reply.output[0..3], &[22, 1, 0]);
        let dv = &reply.output[DISPLAY_VERSION_OFFSET..DISPLAY_VERSION_OFFSET + 6];
        assert_eq!(dv, b"22.1.0");
    }

    fn version() -> SystemVersion {
        SystemVersion {
            major: 22,
            minor: 1,
            micro: 0,
            display_version: "22.1.0".to_owned(),
        }
    }

    fn settings_item_request(name: &str, key: &str) -> Vec<u8> {
        let mut v = Vec::new();
        #[allow(clippy::cast_possible_truncation)]
        v.extend_from_slice(&(name.len() as u32).to_le_bytes());
        v.extend_from_slice(name.as_bytes());
        #[allow(clippy::cast_possible_truncation)]
        v.extend_from_slice(&(key.len() as u32).to_le_bytes());
        v.extend_from_slice(key.as_bytes());
        v
    }

    #[test]
    fn configured_language_reaches_both_queries() {
        let mut svc = SetSys::new(version()).with_language(u64::from_le_bytes(*b"ja\0\0\0\0\0\0"));
        let request = HipcMessage::default();
        let code = svc.dispatch(&ServiceContext {
            command_id: 0,
            input: &[],
            request: &request,
        });
        assert_eq!(code.output, b"ja\0\0\0\0\0\0");
        let item = svc.dispatch(&ServiceContext {
            command_id: command::GET_SETTINGS_ITEM_VALUE,
            input: &settings_item_request("systemlanguage", "language"),
            request: &request,
        });
        assert_eq!(item.output, code.output);
    }

    #[test]
    fn gets_settings_item_value() {
        let mut svc = SetSys::new(version());
        svc.set_item("custom", "answer", 42u32.to_le_bytes().to_vec());
        let request = HipcMessage::default();

        let got = svc.dispatch(&ServiceContext {
            command_id: command::GET_SETTINGS_ITEM_VALUE,
            input: &settings_item_request("custom", "answer"),
            request: &request,
        });
        assert_eq!(got.result, 0);
        assert_eq!(u32::from_le_bytes(got.output[0..4].try_into().unwrap()), 42);

        // A default item (system language) is present.
        let lang = svc.dispatch(&ServiceContext {
            command_id: command::GET_SETTINGS_ITEM_VALUE,
            input: &settings_item_request("systemlanguage", "language"),
            request: &request,
        });
        assert_eq!(lang.result, 0);
        assert_eq!(&lang.output[0..5], b"en-US");

        // Unknown item -> Success with no value written (C# logs and returns
        // Success rather than an error; the item codes it lacks don't exist).
        let missing = svc.dispatch(&ServiceContext {
            command_id: command::GET_SETTINGS_ITEM_VALUE,
            input: &settings_item_request("nope", "nope"),
            request: &request,
        });
        assert_eq!(missing.result, 0);
        assert_eq!(missing.output, [] as [u8; 0]);
    }

    #[test]
    fn serves_system_config_command_table() {
        let mut svc = SetSys::new(version());
        let request = HipcMessage::default();
        let call = |svc: &mut SetSys, id: u32, input: &[u8]| -> super::ServiceReply {
            svc.dispatch(&ServiceContext {
                command_id: id,
                input,
                request: &request,
            })
        };

        // ColorSetId defaults to 0 and round-trips through SetColorSetId.
        assert_eq!(
            call(&mut svc, command::GET_COLOR_SET_ID, &[]).output,
            0i32.to_le_bytes()
        );
        assert_eq!(
            call(&mut svc, command::SET_COLOR_SET_ID, &1i32.to_le_bytes()).result,
            0
        );
        assert_eq!(
            call(&mut svc, command::GET_COLOR_SET_ID, &[]).output,
            1i32.to_le_bytes()
        );

        // GetSettingsItemValueSize returns the value's byte length (en-US -> 8).
        let size = call(
            &mut svc,
            command::GET_SETTINGS_ITEM_VALUE_SIZE,
            &settings_item_request("systemlanguage", "language"),
        );
        assert_eq!(u64::from_le_bytes(size.output[0..8].try_into().unwrap()), 8);

        // Booleans: debug-mode off, automatic clock correction on.
        assert_eq!(
            call(&mut svc, command::GET_DEBUG_MODE_FLAG, &[]).output,
            vec![0]
        );
        assert_eq!(
            call(
                &mut svc,
                command::IS_USER_SYSTEM_CLOCK_AUTOMATIC_CORRECTION_ENABLED,
                &[]
            )
            .output,
            vec![1]
        );

        // Serial number (0x18-byte NUL-padded ASCII) and the 16-byte Mii author id.
        let serial = call(&mut svc, command::GET_SERIAL_NUMBER, &[]).output;
        assert_eq!(serial.len(), 0x18);
        assert_eq!(&serial[..14], b"RYU00000000000");
        assert!(serial[14..].iter().all(|&b| b == 0));
        let mii = call(&mut svc, command::GET_MII_AUTHOR_ID, &[]).output;
        assert_eq!(mii.len(), 16);
        assert_eq!(&mii[0..8], b"RyuMiiNx");
    }

    #[test]
    fn uses_hipc_buffers_for_firmware_settings_and_nickname() {
        use crate::sf::hipc::{HipcBufferDescriptor, HipcRecvListDescriptor};
        let mut svc = SetSys::new(version());
        svc.set_item("eupld", "upload_enabled", vec![1]);

        // GetFirmwareVersion writes 0x100 bytes to recv_list[0].
        let fw_req = HipcMessage {
            recv_list: vec![HipcRecvListDescriptor {
                address: 0x2000,
                size: 0x100,
            }],
            ..HipcMessage::default()
        };
        let fw = svc.dispatch(&ServiceContext {
            command_id: command::GET_FIRMWARE_VERSION,
            input: &[],
            request: &fw_req,
        });
        assert_eq!(fw.result, 0);
        assert_eq!(fw.output, [] as [u8; 0]);
        assert_eq!(fw.recv_data.len(), 0x100);
        assert_eq!(&fw.recv_data[0..3], &[22, 1, 0]);

        // GetSettingsItemValue reads send_data[0]/[1] and writes value to recv_data + size inline.
        let set_req = HipcMessage {
            send_data: vec![b"eupld\0".to_vec(), b"upload_enabled\0".to_vec()],
            recv_buffers: vec![HipcBufferDescriptor {
                address: 0x3000,
                size: 8,
                mode: 0,
            }],
            ..HipcMessage::default()
        };
        let val = svc.dispatch(&ServiceContext {
            command_id: command::GET_SETTINGS_ITEM_VALUE,
            input: &[],
            request: &set_req,
        });
        assert_eq!(val.result, 0);
        assert_eq!(u64::from_le_bytes(val.output[0..8].try_into().unwrap()), 1);
        assert_eq!(val.recv_data, vec![1]);

        // SetDeviceNickName / GetDeviceNickName round-trip via send/recv buffers.
        let set_nick_req = HipcMessage {
            send_data: vec![b"MySwitch\0".to_vec()],
            ..HipcMessage::default()
        };
        assert_eq!(
            svc.dispatch(&ServiceContext {
                command_id: command::SET_DEVICE_NICK_NAME,
                input: &[],
                request: &set_nick_req,
            })
            .result,
            0
        );
        let get_nick_req = HipcMessage {
            recv_buffers: vec![HipcBufferDescriptor {
                address: 0x4000,
                size: 0x80,
                mode: 0,
            }],
            ..HipcMessage::default()
        };
        let nick = svc.dispatch(&ServiceContext {
            command_id: command::GET_DEVICE_NICK_NAME,
            input: &[],
            request: &get_nick_req,
        });
        assert_eq!(nick.result, 0);
        assert_eq!(nick.recv_data.len(), 0x80);
        assert_eq!(&nick.recv_data[..9], b"MySwitch\0");
    }
}
