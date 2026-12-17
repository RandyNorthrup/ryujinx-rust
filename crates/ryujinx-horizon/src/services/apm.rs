// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! `apm` -- the performance manager.
//!
//! A game opens `apm` (the `IManager`) at launch, `OpenSession`s to get an
//! `ISession`, and sets/gets the per-mode `PerformanceConfiguration`; some also
//! query the current `PerformanceMode`. The configuration is host-irrelevant (we
//! do not change CPU/GPU clocks), but the service must answer -- the runtime's
//! performance init, and the error path a missing service routes through, abort
//! the boot otherwise. Mirrors C# `Ryujinx.HLE.HOS.Services.Apm`.

use std::sync::{Arc, Mutex};

use crate::services::{UNKNOWN_COMMAND, result};
use crate::sf::service::{IpcService, ServiceContext, ServiceReply};

/// `nn::apm::PerformanceMode` (the only two valid modes).
mod performance_mode {
    /// Handheld / default clocks.
    pub const DEFAULT: u32 = 0;
    /// Docked / boosted clocks.
    pub const BOOST: u32 = 1;
}

/// `nn::apm::PerformanceConfiguration` defaults (C# `PerformanceState`): the
/// Default mode reports configuration 7, the Boost mode configuration 8.
mod performance_configuration {
    /// `PerformanceConfiguration7` -- the Default-mode default.
    pub const DEFAULT: u32 = 0x0002_0003;
    /// `PerformanceConfiguration8` -- the Boost-mode default.
    pub const BOOST: u32 = 0x0002_0004;
}

/// `apm` `IManager` command ids.
pub mod manager_command {
    /// `OpenSession() -> object<nn::apm::ISession>`.
    pub const OPEN_SESSION: u32 = 0;
    /// `GetPerformanceMode() -> nn::apm::PerformanceMode`.
    pub const GET_PERFORMANCE_MODE: u32 = 1;
    /// `IsCpuOverclockEnabled() -> bool` (7.0.0+).
    pub const IS_CPU_OVERCLOCK_ENABLED: u32 = 6;
}

/// `apm` `ISession` command ids.
pub mod session_command {
    /// `SetPerformanceConfiguration(PerformanceMode, PerformanceConfiguration)`.
    pub const SET_PERFORMANCE_CONFIGURATION: u32 = 0;
    /// `GetPerformanceConfiguration(PerformanceMode) -> PerformanceConfiguration`.
    pub const GET_PERFORMANCE_CONFIGURATION: u32 = 1;
    /// `SetCpuOverclockEnabled(bool)` (8.0.0+).
    pub const SET_CPU_OVERCLOCK_ENABLED: u32 = 2;
}

/// `apm` (module 148) invalid-parameters result.
const fn invalid_parameters() -> u32 {
    result(148, 1)
}

/// Shared performance state (mirrors C# `System.PerformanceState`): the current
/// mode, the per-mode configuration, and the CPU-overclock flag. Host-inert (we
/// never change clocks) but stored so the manager and the sessions it vends agree.
#[derive(Debug, Clone, Copy)]
struct PerformanceState {
    mode: u32,
    default_config: u32,
    boost_config: u32,
    cpu_overclock: bool,
}

impl Default for PerformanceState {
    fn default() -> Self {
        Self {
            mode: performance_mode::DEFAULT,
            default_config: performance_configuration::DEFAULT,
            boost_config: performance_configuration::BOOST,
            cpu_overclock: false,
        }
    }
}

type SharedState = Arc<Mutex<PerformanceState>>;

/// `apm` `IManager`: opens a performance session and reports the current mode.
#[derive(Default)]
pub struct ApmManager {
    state: SharedState,
    pending: Vec<Box<dyn IpcService>>,
}

impl IpcService for ApmManager {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            manager_command::OPEN_SESSION => {
                self.pending.push(Box::new(ApmSession {
                    state: Arc::clone(&self.state),
                }));
                ServiceReply::ok(vec![])
            }
            manager_command::GET_PERFORMANCE_MODE => ServiceReply::ok(
                self.state
                    .lock()
                    .expect("apm state")
                    .mode
                    .to_le_bytes()
                    .to_vec(),
            ),
            manager_command::IS_CPU_OVERCLOCK_ENABLED => ServiceReply::ok(vec![u8::from(
                self.state.lock().expect("apm state").cpu_overclock,
            )]),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

/// `apm` `ISession`: set/get the per-mode performance configuration.
struct ApmSession {
    state: SharedState,
}

impl IpcService for ApmSession {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            session_command::SET_PERFORMANCE_CONFIGURATION => {
                if ctx.input.len() < 8 {
                    return ServiceReply::err(invalid_parameters());
                }
                let mode = u32::from_le_bytes(ctx.input[0..4].try_into().expect("4 bytes"));
                let config = u32::from_le_bytes(ctx.input[4..8].try_into().expect("4 bytes"));
                match mode {
                    performance_mode::DEFAULT => {
                        self.state.lock().expect("apm state").default_config = config;
                    }
                    performance_mode::BOOST => {
                        self.state.lock().expect("apm state").boost_config = config;
                    }
                    _ => return ServiceReply::err(invalid_parameters()),
                }
                ServiceReply::ok(vec![])
            }
            session_command::GET_PERFORMANCE_CONFIGURATION => {
                if ctx.input.len() < 4 {
                    return ServiceReply::err(invalid_parameters());
                }
                let mode = u32::from_le_bytes(ctx.input[0..4].try_into().expect("4 bytes"));
                let config = {
                    let state = self.state.lock().expect("apm state");
                    match mode {
                        performance_mode::DEFAULT => Some(state.default_config),
                        performance_mode::BOOST => Some(state.boost_config),
                        _ => None,
                    }
                };
                config.map_or_else(
                    || ServiceReply::err(invalid_parameters()),
                    |c| ServiceReply::ok(c.to_le_bytes().to_vec()),
                )
            }
            session_command::SET_CPU_OVERCLOCK_ENABLED => {
                if let Some(&enabled) = ctx.input.first() {
                    self.state.lock().expect("apm state").cpu_overclock = enabled != 0;
                }
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ApmManager, manager_command, performance_configuration, performance_mode, session_command,
    };
    use crate::sf::hipc::HipcMessage;
    use crate::sf::service::{IpcService, ServiceContext};

    fn call(svc: &mut dyn IpcService, command_id: u32, input: &[u8]) -> super::ServiceReply {
        let request = HipcMessage::default();
        svc.dispatch(&ServiceContext {
            command_id,
            input,
            request: &request,
        })
    }

    /// The manager reports the default performance mode and opens a session.
    #[test]
    fn manager_reports_mode_and_opens_session() {
        let mut mgr = ApmManager::default();
        let reply = call(&mut mgr, manager_command::GET_PERFORMANCE_MODE, &[]);
        assert_eq!(reply.result, 0);
        assert_eq!(
            u32::from_le_bytes(reply.output[..4].try_into().unwrap()),
            performance_mode::DEFAULT
        );

        // IsCpuOverclockEnabled defaults to false.
        let reply = call(&mut mgr, manager_command::IS_CPU_OVERCLOCK_ENABLED, &[]);
        assert_eq!(reply.output, vec![0]);

        // OpenSession vends an ISession sub-object.
        let reply = call(&mut mgr, manager_command::OPEN_SESSION, &[]);
        assert_eq!(reply.result, 0);
        assert_eq!(
            mgr.take_pending_objects().len(),
            1,
            "OpenSession vends a session"
        );
    }

    /// A session round-trips the per-mode performance configuration and defaults
    /// to configurations 7 (Default) / 8 (Boost).
    #[test]
    fn session_round_trips_performance_configuration() {
        let mut mgr = ApmManager::default();
        call(&mut mgr, manager_command::OPEN_SESSION, &[]);
        let mut session = mgr.take_pending_objects().pop().unwrap();

        // Defaults.
        let reply = call(
            session.as_mut(),
            session_command::GET_PERFORMANCE_CONFIGURATION,
            &performance_mode::DEFAULT.to_le_bytes(),
        );
        assert_eq!(
            u32::from_le_bytes(reply.output[..4].try_into().unwrap()),
            performance_configuration::DEFAULT
        );
        let reply = call(
            session.as_mut(),
            session_command::GET_PERFORMANCE_CONFIGURATION,
            &performance_mode::BOOST.to_le_bytes(),
        );
        assert_eq!(
            u32::from_le_bytes(reply.output[..4].try_into().unwrap()),
            performance_configuration::BOOST
        );

        // Set the Boost configuration and read it back.
        let mut args = Vec::new();
        args.extend_from_slice(&performance_mode::BOOST.to_le_bytes());
        args.extend_from_slice(&0x9222_000Bu32.to_le_bytes()); // PerformanceConfiguration15
        assert_eq!(
            call(
                session.as_mut(),
                session_command::SET_PERFORMANCE_CONFIGURATION,
                &args
            )
            .result,
            0
        );
        let reply = call(
            session.as_mut(),
            session_command::GET_PERFORMANCE_CONFIGURATION,
            &performance_mode::BOOST.to_le_bytes(),
        );
        assert_eq!(
            u32::from_le_bytes(reply.output[..4].try_into().unwrap()),
            0x9222_000B
        );

        // An out-of-range mode is rejected.
        assert_ne!(
            call(
                session.as_mut(),
                session_command::SET_PERFORMANCE_CONFIGURATION,
                &[9, 0, 0, 0, 0, 0, 0, 0]
            )
            .result,
            0
        );
    }
}
