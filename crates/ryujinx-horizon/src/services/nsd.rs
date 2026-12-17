// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The `nsd` (Network Service Domain) service (`nsd:u`, `nsd:a`).
//!
//! Port of C# `Ryujinx.HLE.HOS.Services.Sockets.Nsd.IManager`. Supplies the
//! active Nintendo environment identifier (`"lp1"`) and resolves `%s`-templated
//! service FQDNs.

use crate::services::UNKNOWN_COMMAND;
use crate::sf::service::{IpcService, RequestMemory, ServiceContext, ServiceReply};

/// `nsd:u` / `nsd:a` CMIF command ids.
pub mod command {
    /// `GetEnvironmentIdentifier() -> buffer<bytes<8>, 0x16>`.
    pub const GET_ENVIRONMENT_IDENTIFIER: u32 = 11;
    /// `GetDeviceId() -> bytes<0x10>`.
    pub const GET_DEVICE_ID: u32 = 12;
    /// `DeleteSettings(u32)`.
    pub const DELETE_SETTINGS: u32 = 13;
    /// `SetChangeEnvironmentIdentifierDisabled(bool)`.
    pub const SET_CHANGE_ENV_DISABLED: u32 = 15;
    /// `Resolve(fqdn) -> fqdn`.
    pub const RESOLVE: u32 = 20;
    /// `ResolveEx(fqdn) -> (u32 err, fqdn)`.
    pub const RESOLVE_EX: u32 = 21;
    /// `GetNasServiceSetting`.
    pub const GET_NAS_SERVICE_SETTING: u32 = 30;
    /// `GetNasServiceSettingEx`.
    pub const GET_NAS_SERVICE_SETTING_EX: u32 = 31;
    /// `GetNasRequestFqdn`.
    pub const GET_NAS_REQUEST_FQDN: u32 = 40;
    /// `GetNasRequestFqdnEx`.
    pub const GET_NAS_REQUEST_FQDN_EX: u32 = 41;
    /// `GetNasApiFqdn`.
    pub const GET_NAS_API_FQDN: u32 = 42;
    /// `GetNasApiFqdnEx`.
    pub const GET_NAS_API_FQDN_EX: u32 = 43;
    /// `IsChangeEnvironmentIdentifierDisabled() -> bool`.
    pub const IS_CHANGE_ENV_DISABLED: u32 = 63;
    /// `GetApplicationServerEnvironmentType() -> u8` (10.0.0+).
    pub const GET_APPLICATION_SERVER_ENVIRONMENT_TYPE: u32 = 100;
    /// `SetApplicationServerEnvironmentType(u8)` (10.0.0+).
    pub const SET_APPLICATION_SERVER_ENVIRONMENT_TYPE: u32 = 101;
    /// `DeleteApplicationServerEnvironmentType()` (10.0.0+).
    pub const DELETE_APPLICATION_SERVER_ENVIRONMENT_TYPE: u32 = 102;
}

/// `nsd:u` / `nsd:a` (`IManager`) IPC service.
#[derive(Debug, Clone)]
pub struct NsdManager {
    environment: String,
    change_disabled: bool,
    app_server_env_override: Option<u8>,
}

impl Default for NsdManager {
    fn default() -> Self {
        Self::new()
    }
}

impl NsdManager {
    /// Create a default production (`"lp1"`) NSD manager.
    #[must_use]
    pub fn new() -> Self {
        Self {
            environment: "lp1".to_owned(),
            change_disabled: false,
            app_server_env_override: None,
        }
    }

    fn application_server_environment_type(&self) -> u8 {
        if let Some(overridden) = self.app_server_env_override {
            return overridden;
        }
        match self.environment.get(..2) {
            Some("lp") => 1, // ApplicationServerEnvironmentType::Lp
            Some("sd") => 2, // ApplicationServerEnvironmentType::Sd
            Some("sp") => 3, // ApplicationServerEnvironmentType::Sp
            Some("dp") => 4, // ApplicationServerEnvironmentType::Dp
            _ => 0,          // ApplicationServerEnvironmentType::None
        }
    }

    fn read_cstr(ctx: &ServiceContext, memory: Option<&dyn RequestMemory>) -> String {
        let raw = ctx.request.send_data.first().cloned().unwrap_or_else(|| {
            memory.map_or_else(Vec::new, |mem| {
                ctx.request
                    .send_buffers
                    .first()
                    .map_or_else(Vec::new, |desc| {
                        mem.read(desc.address, usize::try_from(desc.size).unwrap_or(0))
                    })
            })
        });
        let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
        String::from_utf8_lossy(&raw[..end]).into_owned()
    }

    fn resolve_fqdn(&self, fqdn: &str) -> String {
        let mut resolved = fqdn.replace("%s", &self.environment);
        if resolved.ends_with(".nintendo.net") && !resolved.contains(&self.environment) {
            resolved = resolved.replace(
                ".nintendo.net",
                &format!(".{}.nintendo.net", self.environment),
            );
        }
        resolved
    }

    fn fixed_cstr(text: &str, size: usize) -> Vec<u8> {
        let mut out = vec![0u8; size];
        let bytes = text.as_bytes();
        let len = bytes.len().min(size.saturating_sub(1));
        out[..len].copy_from_slice(&bytes[..len]);
        out
    }
}

impl IpcService for NsdManager {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        self.dispatch_with_memory(ctx, &[], None)
    }

    fn dispatch_with_memory(
        &mut self,
        ctx: &ServiceContext,
        _in_objects: &[&dyn IpcService],
        memory: Option<&dyn RequestMemory>,
    ) -> ServiceReply {
        match ctx.command_id {
            command::GET_ENVIRONMENT_IDENTIFIER => {
                let mut reply = ServiceReply::ok(vec![]);
                reply.recv_data = Self::fixed_cstr(&self.environment, 8);
                reply
            }
            command::GET_DEVICE_ID => ServiceReply::ok(vec![0u8; 16]),
            command::DELETE_SETTINGS => ServiceReply::ok(vec![]),
            command::SET_CHANGE_ENV_DISABLED => {
                if let Some(&b) = ctx.input.first() {
                    self.change_disabled = (b & 1) != 0;
                }
                ServiceReply::ok(vec![])
            }
            command::RESOLVE => {
                let input = Self::read_cstr(ctx, memory);
                let out = self.resolve_fqdn(&input);
                let mut reply = ServiceReply::ok(vec![]);
                reply.recv_data = Self::fixed_cstr(&out, 0x100);
                reply
            }
            command::RESOLVE_EX => {
                let input = Self::read_cstr(ctx, memory);
                let out = self.resolve_fqdn(&input);
                let mut reply = ServiceReply::ok(0u32.to_le_bytes().to_vec());
                reply.recv_data = Self::fixed_cstr(&out, 0x100);
                reply
            }
            command::GET_NAS_SERVICE_SETTING => {
                let mut reply = ServiceReply::ok(vec![]);
                reply.recv_data = vec![0u8; 0x108];
                reply
            }
            command::GET_NAS_SERVICE_SETTING_EX => {
                let mut reply = ServiceReply::ok(0u32.to_le_bytes().to_vec());
                reply.recv_data = vec![0u8; 0x108];
                reply
            }
            command::GET_NAS_REQUEST_FQDN | command::GET_NAS_API_FQDN => {
                let fqdn = format!("nas.{}.nintendo.net", self.environment);
                let mut reply = ServiceReply::ok(vec![]);
                reply.recv_data = Self::fixed_cstr(&fqdn, 0x100);
                reply
            }
            command::GET_NAS_REQUEST_FQDN_EX | command::GET_NAS_API_FQDN_EX => {
                let fqdn = format!("nas.{}.nintendo.net", self.environment);
                let mut reply = ServiceReply::ok(0u32.to_le_bytes().to_vec());
                reply.recv_data = Self::fixed_cstr(&fqdn, 0x100);
                reply
            }
            command::IS_CHANGE_ENV_DISABLED => {
                ServiceReply::ok(u32::from(self.change_disabled).to_le_bytes().to_vec())
            }
            command::GET_APPLICATION_SERVER_ENVIRONMENT_TYPE => {
                let env_ty = self.application_server_environment_type();
                ServiceReply::ok(u32::from(env_ty).to_le_bytes().to_vec())
            }
            command::SET_APPLICATION_SERVER_ENVIRONMENT_TYPE => {
                if let Some(&b) = ctx.input.first() {
                    self.app_server_env_override = Some(b);
                }
                ServiceReply::ok(vec![])
            }
            command::DELETE_APPLICATION_SERVER_ENVIRONMENT_TYPE => {
                self.app_server_env_override = None;
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sf::hipc::HipcMessage;

    #[test]
    fn resolves_environment_and_templated_fqdn() {
        let mut nsd = NsdManager::new();
        let req = HipcMessage::default();
        let env_reply = nsd.dispatch(&ServiceContext {
            command_id: command::GET_ENVIRONMENT_IDENTIFIER,
            input: &[],
            request: &req,
        });
        assert!(env_reply.recv_data.starts_with(b"lp1\0"));

        let resolve_req = HipcMessage {
            send_data: vec![b"e0d67c509fb203858ebcb2fe3f88c2aa-%s.baas.nintendo.com\0".to_vec()],
            ..HipcMessage::default()
        };
        let reply = nsd.dispatch(&ServiceContext {
            command_id: command::RESOLVE_EX,
            input: &[],
            request: &resolve_req,
        });
        assert_eq!(reply.result, 0);
        let text = String::from_utf8_lossy(&reply.recv_data);
        assert!(text.starts_with("e0d67c509fb203858ebcb2fe3f88c2aa-lp1.baas.nintendo.com"));
    }

    #[test]
    fn application_server_environment_type_and_change_disabled_round_trip() {
        let mut nsd = NsdManager::new();
        let req = HipcMessage::default();

        // Default "lp1" maps to ApplicationServerEnvironmentType::Lp (1).
        let env_ty = nsd.dispatch(&ServiceContext {
            command_id: command::GET_APPLICATION_SERVER_ENVIRONMENT_TYPE,
            input: &[],
            request: &req,
        });
        assert_eq!(env_ty.result, 0);
        assert_eq!(env_ty.output.first().copied(), Some(1));

        // Override to Sp (3), verify, then delete override back to Lp (1).
        let set_reply = nsd.dispatch(&ServiceContext {
            command_id: command::SET_APPLICATION_SERVER_ENVIRONMENT_TYPE,
            input: &[3],
            request: &req,
        });
        assert_eq!(set_reply.result, 0);
        let env_ty2 = nsd.dispatch(&ServiceContext {
            command_id: command::GET_APPLICATION_SERVER_ENVIRONMENT_TYPE,
            input: &[],
            request: &req,
        });
        assert_eq!(env_ty2.output.first().copied(), Some(3));
        let del_reply = nsd.dispatch(&ServiceContext {
            command_id: command::DELETE_APPLICATION_SERVER_ENVIRONMENT_TYPE,
            input: &[],
            request: &req,
        });
        assert_eq!(del_reply.result, 0);
        let env_ty3 = nsd.dispatch(&ServiceContext {
            command_id: command::GET_APPLICATION_SERVER_ENVIRONMENT_TYPE,
            input: &[],
            request: &req,
        });
        assert_eq!(env_ty3.output.first().copied(), Some(1));

        // SetChangeEnvironmentIdentifierDisabled / IsChangeEnvironmentIdentifierDisabled.
        let _ = nsd.dispatch(&ServiceContext {
            command_id: command::SET_CHANGE_ENV_DISABLED,
            input: &[1],
            request: &req,
        });
        let disabled = nsd.dispatch(&ServiceContext {
            command_id: command::IS_CHANGE_ENV_DISABLED,
            input: &[],
            request: &req,
        });
        assert_eq!(disabled.result, 0);
        assert_eq!(disabled.output.first().copied(), Some(1));
    }
}
