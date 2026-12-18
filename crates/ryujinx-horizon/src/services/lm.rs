// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! `lm` -- the log manager (`ILogService` + `ILogger`).
//!
//! The guest opens `lm`, calls `OpenLogger` to get an `ILogger` sub-object, then
//! emits log packets via `ILogger::Log`. `OpenLogger` returns a *real* sub-object
//! (a domain client stores the logger's object id and calls `Log` on it), so the
//! id the client gets back is valid -- collapsing `ILogService` and `ILogger`
//! into one object made `OpenLogger` return no sub-object, leaving the client
//! with a garbage logger id and a later `TargetObjectNotFound` abort. Mirrors C#
//! `Ryujinx.Horizon.LogManager` (`LogService` vending `LmLogger`).

use std::sync::{Arc, Mutex};

use crate::services::UNKNOWN_COMMAND;
use crate::sf::service::{IpcService, ServiceContext, ServiceReply};

/// `ILogService` command ids.
pub mod service_command {
    /// `OpenLogger() -> object<ILogger>`.
    pub const OPEN_LOGGER: u32 = 0;
}

/// `ILogger` command ids.
pub mod logger_command {
    /// `Log(buffer<bytes, AutoSelect>)` -- emit a log packet.
    pub const LOG: u32 = 0;
    /// `SetDestination(u32)` (3.0.0+) -- select the log destination; host no-op.
    pub const SET_DESTINATION: u32 = 1;
}

/// A shared, thread-safe buffer of captured log payloads.
pub type LogSink = Arc<Mutex<Vec<Vec<u8>>>>;

/// `lm` (`ILogService`): vends a `Logger` per `OpenLogger`, all writing to one
/// shared sink.
#[derive(Default)]
pub struct LogManager {
    sink: LogSink,
    pending: Vec<Box<dyn IpcService>>,
}

impl LogManager {
    /// Create a log manager with a fresh sink.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The shared sink, for reading captured log payloads.
    #[must_use]
    pub fn sink(&self) -> LogSink {
        self.sink.clone()
    }
}

impl IpcService for LogManager {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            service_command::OPEN_LOGGER => {
                self.pending.push(Box::new(Logger {
                    sink: self.sink.clone(),
                }));
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

/// `ILogger`: appends each `Log` payload to the shared sink.
struct Logger {
    sink: LogSink,
}

impl IpcService for Logger {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            logger_command::LOG => {
                const MAX_LOG_PACKETS: usize = 4096;
                // The log packet travels in an AutoSelect buffer, which (small
                // enough for the pointer path) arrives as a resolved send buffer,
                // not in the inline CMIF args -- read it from there, falling back
                // to the inline args.
                let packet = ctx
                    .request
                    .send_data
                    .first()
                    .map_or(ctx.input, Vec::as_slice);
                if std::env::var_os("RYUJINX_LM_TRACE").is_some() {
                    eprintln!(
                        "[lm] Log {} bytes: {:?}",
                        packet.len(),
                        String::from_utf8_lossy(packet)
                    );
                }
                let mut guard = self.sink.lock().expect("log sink");
                // Cap retained packets to prevent unbounded host RAM growth in long sessions.
                if guard.len() >= MAX_LOG_PACKETS {
                    guard.drain(..1024);
                }
                guard.push(packet.to_vec());
                drop(guard);
                ServiceReply::ok(vec![])
            }
            // `SetDestination` selects file/UART/etc.; nothing is captured host-side.
            logger_command::SET_DESTINATION => ServiceReply::ok(vec![]),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{LogManager, logger_command, service_command};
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

    #[test]
    fn open_logger_vends_a_logger_that_captures_payloads() {
        let mut lm = LogManager::new();
        let sink = lm.sink();

        // ILogService::OpenLogger returns a sub-object (the ILogger).
        let reply = call(&mut lm, service_command::OPEN_LOGGER, &[]);
        assert_eq!(reply.result, 0);
        let mut logger = lm
            .take_pending_objects()
            .pop()
            .expect("a logger sub-object");

        // ILogger::Log captures each payload into the shared sink.
        call(logger.as_mut(), logger_command::LOG, b"boot ok");
        call(logger.as_mut(), logger_command::LOG, b"step 2");
        // SetDestination is accepted (no-op).
        assert_eq!(
            call(
                logger.as_mut(),
                logger_command::SET_DESTINATION,
                &[1, 0, 0, 0]
            )
            .result,
            0
        );

        let captured: Vec<Vec<u8>> = sink.lock().unwrap().clone();
        assert_eq!(captured.len(), 2);
        assert_eq!(captured[0], b"boot ok");
        assert_eq!(captured[1], b"step 2");
    }

    #[test]
    fn log_service_rejects_unknown_command() {
        let mut lm = LogManager::new();
        assert_ne!(call(&mut lm, 99, &[]).result, 0);
    }
}
