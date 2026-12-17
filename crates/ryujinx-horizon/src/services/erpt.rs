// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! `erpt` -- the error report service.
//!
//! Accepts error-report contexts the system submits and counts them (the data
//! is retained for diagnostics rather than written to NAND). Mirrors C#
//! `Ryujinx.Horizon`'s `erpt` (`IContext`).

use crate::services::UNKNOWN_COMMAND;
use crate::sf::service::{IpcService, ServiceContext, ServiceReply};

/// `erpt`/`IContext` command ids (this HLE subset).
pub mod command {
    /// `SubmitContext(context, data)`.
    pub const SUBMIT_CONTEXT: u32 = 0;
    /// `CreateReport(type, context, data)`.
    pub const CREATE_REPORT: u32 = 1;
}

/// The error-report service: retains submitted contexts/reports.
#[derive(Debug, Default, Clone)]
pub struct ErrorReport {
    contexts: Vec<Vec<u8>>,
    reports: usize,
}

impl ErrorReport {
    /// Create an empty error-report service.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of contexts submitted.
    #[must_use]
    pub fn context_count(&self) -> usize {
        self.contexts.len()
    }

    /// Number of reports created.
    #[must_use]
    pub const fn report_count(&self) -> usize {
        self.reports
    }
}

impl IpcService for ErrorReport {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            command::SUBMIT_CONTEXT => {
                self.contexts.push(ctx.input.to_vec());
                ServiceReply::ok(vec![])
            }
            command::CREATE_REPORT => {
                self.reports += 1;
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{ErrorReport, command};
    use crate::sf::hipc::HipcMessage;
    use crate::sf::service::{IpcService, ServiceContext};

    #[test]
    fn records_contexts_and_reports() {
        let mut erpt = ErrorReport::new();
        let request = HipcMessage::default();
        erpt.dispatch(&ServiceContext {
            command_id: command::SUBMIT_CONTEXT,
            input: b"ctx",
            request: &request,
        });
        erpt.dispatch(&ServiceContext {
            command_id: command::CREATE_REPORT,
            input: b"r",
            request: &request,
        });
        assert_eq!(erpt.context_count(), 1);
        assert_eq!(erpt.report_count(), 1);
    }
}
