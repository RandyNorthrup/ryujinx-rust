// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! `ectx` -- the error-context writer (`ectx:aw`, firmware 11.0.0+).
//!
//! The runtime's diagnostics/abort path opens `ectx:aw` during init, creates an
//! `IContextRegistrar`, and `Complete`s it to register a raw error context (so an
//! abort can attach context for crash reporting). We capture nothing host-side --
//! the context is opaque diagnostic data -- but the service must answer or the
//! application's init aborts. Mirrors C# `Ryujinx.HLE.HOS.Services.Ectx`.

use crate::services::UNKNOWN_COMMAND;
use crate::sf::service::{IpcService, ServiceContext, ServiceReply};

/// `ectx:aw` (`IWriterForApplication`) command ids.
pub mod writer_command {
    /// `CreateContextRegistrar() -> object<nn::err::context::IContextRegistrar>`.
    pub const CREATE_CONTEXT_REGISTRAR: u32 = 0;
}

/// `IContextRegistrar` command ids.
pub mod registrar_command {
    /// `Complete(nn::Result, buffer<bytes, 5>) -> i32 context_descriptor`.
    pub const COMPLETE: u32 = 0;
}

/// `ectx:aw` (`IWriterForApplication`): vends a `ContextRegistrar`.
#[derive(Default)]
pub struct ErrorContextWriter {
    pending: Vec<Box<dyn IpcService>>,
}

impl IpcService for ErrorContextWriter {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            writer_command::CREATE_CONTEXT_REGISTRAR => {
                self.pending.push(Box::new(ContextRegistrar));
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

/// `IContextRegistrar`: accepts a raw error context and returns its descriptor.
struct ContextRegistrar;

impl IpcService for ContextRegistrar {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // The context bytes arrive in a type-5 send buffer; we record none
            // host-side and return descriptor 0 (as upstream's TODO does).
            registrar_command::COMPLETE => ServiceReply::ok(0i32.to_le_bytes().to_vec()),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{ErrorContextWriter, registrar_command, writer_command};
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

    /// `ectx:aw` vends a context registrar, which completes with descriptor 0.
    #[test]
    fn writer_vends_registrar_that_completes() {
        let mut writer = ErrorContextWriter::default();
        let reply = call(&mut writer, writer_command::CREATE_CONTEXT_REGISTRAR, &[]);
        assert_eq!(reply.result, 0);
        let mut registrar = writer
            .take_pending_objects()
            .pop()
            .expect("a registrar object");

        let reply = call(
            registrar.as_mut(),
            registrar_command::COMPLETE,
            &0i32.to_le_bytes(),
        );
        assert_eq!(reply.result, 0);
        assert_eq!(
            i32::from_le_bytes(reply.output[..4].try_into().unwrap()),
            0,
            "context descriptor"
        );
    }
}
