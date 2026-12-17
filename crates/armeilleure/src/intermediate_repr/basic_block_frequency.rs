// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Basic block execution frequency hints.

/// Hint indicating how frequently a basic block is expected to execute.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum BasicBlockFrequency {
    /// Normal execution frequency (default path).
    #[default]
    Default = 0,
    /// Rarely executed (error handlers, unlikely branches).
    Cold = 1,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_default() {
        assert_eq!(BasicBlockFrequency::default(), BasicBlockFrequency::Default);
    }
}
