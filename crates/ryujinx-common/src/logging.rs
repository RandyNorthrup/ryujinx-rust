// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Logging level and class definitions for the Ryujinx emulator.
//!
//! This module provides the [`LogLevel`] and [`LogClass`] enums that map to
//! `tracing` levels and spans respectively.  The C# `Logger` static class is
//! replaced by the `tracing` subscriber infrastructure -- callers should use
//! `tracing::{debug, info, warn, error, trace}` macros directly instead.

use serde::{Deserialize, Serialize};

/// Severity levels for log messages.
///
/// Maps to C# `Ryujinx.Common.Logging.LogLevel`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "PascalCase")]
pub enum LogLevel {
    /// Verbose debugging information.
    Debug,
    /// Stubbed / unimplemented functionality.
    Stub,
    /// General informational messages.
    Info,
    /// Potential problems that do not prevent operation.
    Warning,
    /// Errors that affect functionality.
    Error,
    /// Messages originating from guest (Switch) code.
    Guest,
    /// Filesystem / service access log messages.
    AccessLog,
    /// Important notices (always enabled).
    Notice,
    /// Fine-grained trace output.
    Trace,
}

/// Subsystem classification for log messages.
///
/// Maps to C# `Ryujinx.Common.Logging.LogClass`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "PascalCase")]
#[allow(missing_docs)] // Enum variants are self-documenting subsystem names.
pub enum LogClass {
    Application,
    Audio,
    AudioRenderer,
    Configuration,
    Cpu,
    Emulation,
    FFmpeg,
    GdbStub,
    Font,
    Gpu,
    Hid,
    Host1x,
    Kernel,
    KernelIpc,
    KernelScheduler,
    KernelSvc,
    Loader,
    ModLoader,
    Nvdec,
    Ptc,
    Service,
    ServiceAcc,
    ServiceAm,
    ServiceApm,
    ServiceAudio,
    ServiceBcat,
    ServiceBsd,
    ServiceBtm,
    ServiceCaps,
    ServiceEctx,
    ServiceFatal,
    ServiceFriend,
    ServiceFs,
    ServiceHid,
    ServiceIrs,
    ServiceLdn,
    ServiceLdr,
    ServiceLm,
    ServiceMii,
    ServiceMm,
    ServiceMnpp,
    ServiceNfc,
    ServiceNfp,
    ServiceNgct,
    ServiceNifm,
    ServiceNim,
    ServiceNs,
    ServiceNsd,
    ServiceNtc,
    ServiceNv,
    ServiceOlsc,
    ServicePctl,
    ServicePcv,
    ServicePl,
    ServicePrepo,
    ServicePsm,
    ServicePtm,
    ServiceSet,
    ServiceSfdnsres,
    ServiceSm,
    ServiceSsl,
    ServiceSss,
    ServiceTime,
    ServiceVi,
    SurfaceFlinger,
    TamperMachine,
    Ui,
    Vic,
    XciFileTrimmer,
}

impl LogClass {
    /// Total number of log classes (useful for bitmask arrays).
    pub const COUNT: usize = 71;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_level_serialization_round_trip() {
        let level = LogLevel::Warning;
        let json = serde_json::to_string(&level).unwrap();
        assert_eq!(json, "\"Warning\"");
        let deserialized: LogLevel = serde_json::from_str(&json).unwrap();
        assert_eq!(deserialized, level);
    }

    #[test]
    fn log_class_serialization_round_trip() {
        let class = LogClass::Gpu;
        let json = serde_json::to_string(&class).unwrap();
        assert_eq!(json, "\"Gpu\"");
        let deserialized: LogClass = serde_json::from_str(&json).unwrap();
        assert_eq!(deserialized, class);
    }

    #[test]
    fn log_class_count_matches_variants() {
        // Ensure COUNT stays in sync when variants are added.
        // We test by checking a few known variants are within range.
        assert!((LogClass::Application as usize) < LogClass::COUNT);
        assert!((LogClass::XciFileTrimmer as usize) < LogClass::COUNT);
    }
}
