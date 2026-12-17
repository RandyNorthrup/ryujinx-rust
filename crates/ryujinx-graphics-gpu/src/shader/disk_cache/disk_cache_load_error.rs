// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Disk cache load error type.

use crate::shader::disk_cache::DiskCacheLoadResult;
use core::fmt;

/// Error returned when loading from the disk shader cache fails.
#[derive(Debug, Clone)]
pub struct DiskCacheLoadError {
    /// Result code describing the failure.
    pub result: DiskCacheLoadResult,
    /// Optional human-readable detail message.
    detail: Option<String>,
}

impl DiskCacheLoadError {
    /// Creates an error from a result code. The message is derived from the result.
    #[must_use]
    pub const fn from_result(result: DiskCacheLoadResult) -> Self {
        Self {
            result,
            detail: None,
        }
    }

    /// Creates an error with a custom detail message.
    #[must_use]
    pub fn with_message(result: DiskCacheLoadResult, message: impl Into<String>) -> Self {
        Self {
            result,
            detail: Some(message.into()),
        }
    }
}

impl fmt::Display for DiskCacheLoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(detail) = &self.detail {
            write!(f, "{}: {detail}", self.result.message())
        } else {
            f.write_str(self.result.message())
        }
    }
}

impl std::error::Error for DiskCacheLoadError {}

impl From<DiskCacheLoadResult> for DiskCacheLoadError {
    fn from(result: DiskCacheLoadResult) -> Self {
        Self::from_result(result)
    }
}

impl From<std::io::Error> for DiskCacheLoadError {
    fn from(err: std::io::Error) -> Self {
        Self::with_message(DiskCacheLoadResult::FileCorruptedGeneric, err.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_result_display() {
        let err = DiskCacheLoadError::from_result(DiskCacheLoadResult::FileCorruptedInvalidMagic);
        let msg = err.to_string();
        assert!(msg.contains("Magic"), "got: {msg}");
    }

    #[test]
    fn with_message_display() {
        let err = DiskCacheLoadError::with_message(
            DiskCacheLoadResult::FileCorruptedGeneric,
            "bad header at offset 0x10",
        );
        let msg = err.to_string();
        assert!(msg.contains("bad header"), "got: {msg}");
    }

    #[test]
    fn from_conversion() {
        let err: DiskCacheLoadError = DiskCacheLoadResult::IncompatibleVersion.into();
        assert_eq!(err.result, DiskCacheLoadResult::IncompatibleVersion);
    }
}
