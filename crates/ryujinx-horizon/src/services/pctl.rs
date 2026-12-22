// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! `pctl` -- parental controls.
//!
//! The registered port (`pctl`/`pctl:a`/`pctl:r`/`pctl:s`) is the
//! [`ParentalControlFactory`] (`IParentalControlServiceFactory`); a client
//! `CreateService`s it to obtain the [`ParentalControl`]
//! (`IParentalControlService`), which reports whether restrictions are enabled
//! and gates restricted capabilities (free communication). Mirrors C#
//! `Ryujinx.HLE.HOS.Services.Pctl`.

use crate::services::UNKNOWN_COMMAND;
use crate::sf::service::{IpcService, ServiceContext, ServiceReply};

/// `IParentalControlServiceFactory` command ids.
pub mod factory_command {
    /// `CreateService(u64, pid) -> object<IParentalControlService>`.
    pub const CREATE_SERVICE: u32 = 0;
    /// `CreateServiceWithoutInitialize(u64, pid) -> object<...>` (4.0.0+).
    pub const CREATE_SERVICE_WITHOUT_INITIALIZE: u32 = 1;
}

/// `pctl`/`IParentalControlService` command ids (this HLE subset).
pub mod command {
    /// `Initialize()` (4.0.0+) -- begin a service session (no-op for our model).
    pub const INITIALIZE: u32 = 1;
    /// `CheckFreeCommunicationPermission()` -- ok, or restricted error.
    pub const CHECK_FREE_COMMUNICATION_PERMISSION: u32 = 1001;
    /// `ConfirmLaunchApplicationPermission(...)`.
    pub const CONFIRM_LAUNCH_APPLICATION_PERMISSION: u32 = 1002;
    /// `ConfirmSnsPostPermission()`.
    pub const CONFIRM_SNS_POST_PERMISSION: u32 = 1004;
    /// `ConfirmStereoVisionPermission()`.
    pub const CONFIRM_STEREO_VISION_PERMISSION: u32 = 1013;
    /// `GetSafetyLevel() -> u32`.
    pub const GET_SAFETY_LEVEL: u32 = 1014;
    /// `IsFreeCommunicationDefaultOnFeature() -> bool` / Switch 2 `pctl` query (`1018`).
    pub const IS_FREE_COMMUNICATION_DEFAULT_ON: u32 = 1018;
    /// `IsRestrictionEnabled() -> bool`.
    pub const IS_RESTRICTION_ENABLED: u32 = 1031;
    /// `GetCurrentSettings() -> RestrictionSettings (0x20)`.
    pub const GET_CURRENT_SETTINGS: u32 = 1035;
    /// `IsStereoVisionPermitted() -> bool`.
    pub const IS_STEREO_VISION_PERMITTED: u32 = 1065;
}

mod rc {
    use crate::services::result;
    /// Free communication is restricted by parental controls.
    pub const FREE_COMMUNICATION_DISABLED: u32 = result(142, 101);
}

/// `IParentalControlServiceFactory` (the registered `pctl*` port): vends the
/// [`ParentalControl`] service via `CreateService`/`CreateServiceWithoutInitialize`.
#[derive(Default)]
pub struct ParentalControlFactory {
    restrictions_enabled: bool,
    pending: Vec<Box<dyn IpcService>>,
}

impl ParentalControlFactory {
    /// Create the factory; vended services inherit the restriction state.
    #[must_use]
    pub fn new(restrictions_enabled: bool) -> Self {
        Self {
            restrictions_enabled,
            pending: Vec::new(),
        }
    }
}

impl IpcService for ParentalControlFactory {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            factory_command::CREATE_SERVICE
            | factory_command::CREATE_SERVICE_WITHOUT_INITIALIZE => {
                self.pending
                    .push(Box::new(ParentalControl::new(self.restrictions_enabled)));
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

/// The parental-control service (`IParentalControlService`).
#[derive(Debug, Default, Clone, Copy)]
pub struct ParentalControl {
    restrictions_enabled: bool,
}

impl ParentalControl {
    /// Create with restrictions on or off.
    #[must_use]
    pub const fn new(restrictions_enabled: bool) -> Self {
        Self {
            restrictions_enabled,
        }
    }
}

impl IpcService for ParentalControl {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // Begin a session / confirm unrestricted capabilities.
            command::INITIALIZE
            | command::CONFIRM_LAUNCH_APPLICATION_PERMISSION
            | command::CONFIRM_SNS_POST_PERMISSION
            | command::CONFIRM_STEREO_VISION_PERMISSION => ServiceReply::ok(vec![]),
            command::CHECK_FREE_COMMUNICATION_PERMISSION => {
                if self.restrictions_enabled {
                    ServiceReply::err(rc::FREE_COMMUNICATION_DISABLED)
                } else {
                    ServiceReply::ok(vec![])
                }
            }
            command::GET_SAFETY_LEVEL => ServiceReply::ok(0u32.to_le_bytes().to_vec()),
            command::IS_FREE_COMMUNICATION_DEFAULT_ON | command::IS_STEREO_VISION_PERMITTED => {
                ServiceReply::ok(vec![u8::from(!self.restrictions_enabled)])
            }
            command::IS_RESTRICTION_ENABLED => {
                ServiceReply::ok(vec![u8::from(self.restrictions_enabled)])
            }
            command::GET_CURRENT_SETTINGS => ServiceReply::ok(vec![0u8; 0x20]),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{ParentalControl, ParentalControlFactory, command, factory_command};
    use crate::sf::hipc::HipcMessage;
    use crate::sf::service::{IpcService, ServiceContext};

    fn call(svc: &mut ParentalControl, id: u32) -> super::ServiceReply {
        let request = HipcMessage::default();
        svc.dispatch(&ServiceContext {
            command_id: id,
            input: &[],
            request: &request,
        })
    }

    /// The factory vends an `IParentalControlService` sub-object (the real `pctl:a`
    /// shape: a client `CreateService`s the registered port to get the service).
    #[test]
    fn factory_creates_a_parental_control_service() {
        let request = HipcMessage::default();
        let mut factory = ParentalControlFactory::new(false);
        let reply = factory.dispatch(&ServiceContext {
            command_id: factory_command::CREATE_SERVICE,
            input: &[],
            request: &request,
        });
        assert_eq!(reply.result, 0);
        assert_eq!(
            factory.take_pending_objects().len(),
            1,
            "CreateService vends the service"
        );
    }

    #[test]
    fn gates_free_communication_when_restricted() {
        let mut open = ParentalControl::new(false);
        assert_eq!(
            call(&mut open, command::CHECK_FREE_COMMUNICATION_PERMISSION).result,
            0
        );
        assert_eq!(
            call(&mut open, command::IS_RESTRICTION_ENABLED).output,
            vec![0]
        );

        let mut locked = ParentalControl::new(true);
        assert_ne!(
            call(&mut locked, command::CHECK_FREE_COMMUNICATION_PERMISSION).result,
            0
        );
        assert_eq!(
            call(&mut locked, command::IS_RESTRICTION_ENABLED).output,
            vec![1]
        );
    }
}
