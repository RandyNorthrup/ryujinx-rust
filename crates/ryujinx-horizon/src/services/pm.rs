// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! `pm` -- the process manager (info + lookup).
//!
//! Tracks the running processes (process id <-> title id) and answers the
//! lookups used during boot and by `ns`/`am`. Mirrors C# `Ryujinx.Horizon`
//! process-manager services (`pm:info`, `pm:dmnt`, `pm:shell`).

use std::collections::HashMap;

use crate::services::UNKNOWN_COMMAND;
use crate::sf::service::{IpcService, ServiceContext, ServiceReply};

/// `pm:info` command ids (this HLE subset).
pub mod command {
    /// `GetProgramId(pid: u64) -> title_id: u64`.
    pub const GET_PROGRAM_ID: u32 = 0;
    /// `GetProcessId(title_id: u64) -> pid: u64`.
    pub const GET_PROCESS_ID: u32 = 1;
    /// `GetApplicationProcessId() -> pid: u64`.
    pub const GET_APPLICATION_PROCESS_ID: u32 = 2;
}

mod rc {
    use crate::services::result;
    /// No process matched the query.
    pub const PROCESS_NOT_FOUND: u32 = result(15, 1);
}

/// The process manager: a registry of running processes.
#[derive(Debug, Default, Clone)]
pub struct ProcessManager {
    /// pid -> title id.
    by_pid: HashMap<u64, u64>,
    /// The current application's pid, if launched.
    application_pid: Option<u64>,
}

impl ProcessManager {
    /// Create an empty process manager.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a running process; if `is_application`, record it as the current
    /// application.
    pub fn register(&mut self, pid: u64, title_id: u64, is_application: bool) {
        self.by_pid.insert(pid, title_id);
        if is_application {
            self.application_pid = Some(pid);
        }
    }

    fn pid_for_title(&self, title_id: u64) -> Option<u64> {
        self.by_pid
            .iter()
            .find(|(_, tid)| **tid == title_id)
            .map(|(pid, _)| *pid)
    }
}

impl IpcService for ProcessManager {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            command::GET_PROGRAM_ID => {
                if ctx.input.len() < 8 {
                    return ServiceReply::err(rc::PROCESS_NOT_FOUND);
                }
                let pid = u64::from_le_bytes(ctx.input[0..8].try_into().expect("8 bytes"));
                self.by_pid.get(&pid).map_or_else(
                    || ServiceReply::err(rc::PROCESS_NOT_FOUND),
                    |tid| ServiceReply::ok(tid.to_le_bytes().to_vec()),
                )
            }
            command::GET_PROCESS_ID => {
                if ctx.input.len() < 8 {
                    return ServiceReply::err(rc::PROCESS_NOT_FOUND);
                }
                let tid = u64::from_le_bytes(ctx.input[0..8].try_into().expect("8 bytes"));
                self.pid_for_title(tid).map_or_else(
                    || ServiceReply::err(rc::PROCESS_NOT_FOUND),
                    |pid| ServiceReply::ok(pid.to_le_bytes().to_vec()),
                )
            }
            command::GET_APPLICATION_PROCESS_ID => self.application_pid.map_or_else(
                || ServiceReply::err(rc::PROCESS_NOT_FOUND),
                |pid| ServiceReply::ok(pid.to_le_bytes().to_vec()),
            ),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{ProcessManager, command};
    use crate::sf::hipc::HipcMessage;
    use crate::sf::service::{IpcService, ServiceContext};

    fn call(svc: &mut ProcessManager, id: u32, input: &[u8]) -> super::ServiceReply {
        let request = HipcMessage::default();
        svc.dispatch(&ServiceContext {
            command_id: id,
            input,
            request: &request,
        })
    }

    #[test]
    fn registers_and_looks_up_processes() {
        let mut pm = ProcessManager::new();
        pm.register(0x51, 0x0100_0000_0000_1000, true);
        pm.register(0x42, 0x0100_0000_0000_2000, false);

        // title -> pid
        let r = call(
            &mut pm,
            command::GET_PROCESS_ID,
            &0x0100_0000_0000_1000u64.to_le_bytes(),
        );
        assert_eq!(r.result, 0);
        assert_eq!(u64::from_le_bytes(r.output[0..8].try_into().unwrap()), 0x51);

        // pid -> title
        let r = call(&mut pm, command::GET_PROGRAM_ID, &0x42u64.to_le_bytes());
        assert_eq!(
            u64::from_le_bytes(r.output[0..8].try_into().unwrap()),
            0x0100_0000_0000_2000
        );

        // application pid
        let r = call(&mut pm, command::GET_APPLICATION_PROCESS_ID, &[]);
        assert_eq!(u64::from_le_bytes(r.output[0..8].try_into().unwrap()), 0x51);

        // unknown title
        assert_ne!(
            call(&mut pm, command::GET_PROCESS_ID, &0xDEADu64.to_le_bytes()).result,
            0
        );
    }
}
