// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Horizon OS result code.
//!
//! A result code encodes a module ID (9 bits) and a description (13 bits)
//! into a single `i32`. A code of `0` represents success.
//!
//! Corresponds to C# `Ryujinx.Horizon.Common.Result`.

use std::fmt;

use crate::result_names;

/// Module field width in bits.
const MODULE_BITS: u32 = 9;
/// Description field width in bits.
const DESCRIPTION_BITS: u32 = 13;
/// Maximum module value (exclusive).
const MODULE_MAX: i32 = 1 << MODULE_BITS;
/// Maximum description value (exclusive).
const DESCRIPTION_MAX: i32 = 1 << DESCRIPTION_BITS;

/// A Horizon OS result code.
///
/// Encodes a 9-bit module and 13-bit description into a single `i32`.
/// An error code of `0` means success.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Result {
    error_code: i32,
}

impl Result {
    /// The success result (error code 0).
    pub const SUCCESS: Self = Self { error_code: 0 };

    /// Create a new result from module and description.
    ///
    /// # Panics
    ///
    /// Panics if `module >= 512` or `description >= 8192`.
    #[must_use]
    pub const fn new(module: i32, description: i32) -> Self {
        assert!(module >= 0 && module < MODULE_MAX, "module out of range");
        assert!(
            description >= 0 && description < DESCRIPTION_MAX,
            "description out of range"
        );
        Self {
            error_code: module | (description << MODULE_BITS),
        }
    }

    /// Create a result from a raw error code.
    #[must_use]
    pub const fn from_raw(error_code: i32) -> Self {
        Self { error_code }
    }

    /// The raw error code.
    #[must_use]
    pub const fn error_code(self) -> i32 {
        self.error_code
    }

    /// Whether this result represents success.
    #[must_use]
    pub const fn is_success(self) -> bool {
        self.error_code == 0
    }

    /// Whether this result represents a failure.
    #[must_use]
    pub const fn is_failure(self) -> bool {
        self.error_code != 0
    }

    /// The 9-bit module ID.
    #[must_use]
    pub const fn module(self) -> i32 {
        self.error_code & (MODULE_MAX - 1)
    }

    /// The 13-bit description code.
    #[must_use]
    pub const fn description(self) -> i32 {
        (self.error_code >> MODULE_BITS) & (DESCRIPTION_MAX - 1)
    }

    /// Printable string in the format `"MMMM-DDDD"` (module offset by 2000).
    #[must_use]
    pub fn printable(self) -> String {
        format!("{:04}-{:04}", 2000 + self.module(), self.description())
    }

    /// Check if the description falls within an inclusive range.
    #[must_use]
    pub const fn in_range(self, min_inclusive: i32, max_inclusive: i32) -> bool {
        let desc = self.description();
        desc >= min_inclusive && desc <= max_inclusive
    }

    /// Return `Ok(())` if this result is success, or `Err(self)` if failure.
    ///
    /// # Errors
    ///
    /// Returns `Err(self)` when the result code indicates failure.
    pub const fn to_result(self) -> core::result::Result<(), Self> {
        if self.is_success() { Ok(()) } else { Err(self) }
    }
}

impl fmt::Debug for Result {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(name) = result_names::try_get_name(self.error_code) {
            write!(f, "Result({name} [{}])", self.printable())
        } else {
            write!(f, "Result({})", self.printable())
        }
    }
}

impl fmt::Display for Result {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(name) = result_names::try_get_name(self.error_code) {
            write!(f, "{name}")
        } else {
            write!(f, "{}", self.printable())
        }
    }
}

impl std::error::Error for Result {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn success_is_zero() {
        assert!(Result::SUCCESS.is_success());
        assert!(!Result::SUCCESS.is_failure());
        assert_eq!(Result::SUCCESS.error_code(), 0);
    }

    #[test]
    fn module_and_description() {
        let r = Result::new(1, 117);
        assert_eq!(r.module(), 1);
        assert_eq!(r.description(), 117);
        assert!(r.is_failure());
    }

    #[test]
    fn error_code_encoding() {
        // module=1, description=117 -> 1 | (117 << 9) = 1 | 59904 = 0xEA01
        let r = Result::new(1, 117);
        assert_eq!(r.error_code(), 0xEA01);
    }

    #[test]
    fn from_raw_round_trip() {
        let r = Result::from_raw(0xEA01);
        assert_eq!(r.module(), 1);
        assert_eq!(r.description(), 117);
    }

    #[test]
    fn printable_format() {
        let r = Result::new(1, 117);
        assert_eq!(r.printable(), "2001-0117");
    }

    #[test]
    fn in_range_check() {
        let r = Result::new(1, 117);
        assert!(r.in_range(100, 200));
        assert!(!r.in_range(118, 200));
        assert!(!r.in_range(0, 116));
    }

    #[test]
    fn display_known_name() {
        let r = Result::new(1, 117);
        assert_eq!(format!("{r}"), "TimedOut");
    }

    #[test]
    fn display_unknown_code() {
        let r = Result::from_raw(0x7FFF);
        assert_eq!(format!("{r}"), r.printable());
    }

    #[test]
    fn to_result_success() {
        assert!(Result::SUCCESS.to_result().is_ok());
    }

    #[test]
    fn to_result_failure() {
        let r = Result::new(1, 117);
        assert!(r.to_result().is_err());
    }

    #[test]
    fn debug_format_known() {
        let r = Result::new(1, 117);
        let dbg = format!("{r:?}");
        assert!(dbg.contains("TimedOut"), "debug should contain name: {dbg}");
        assert!(
            dbg.contains("2001-0117"),
            "debug should contain printable: {dbg}"
        );
    }

    #[test]
    fn debug_format_unknown() {
        let r = Result::from_raw(0x7FFF);
        let dbg = format!("{r:?}");
        // Unknown code should not contain a name, just the printable
        assert!(dbg.starts_with("Result("), "{dbg}");
        assert!(dbg.contains(&r.printable()), "{dbg}");
    }

    #[test]
    fn error_trait_impl() {
        let r = Result::new(1, 117);
        // Must be usable as a dyn Error
        let err: &dyn std::error::Error = &r;
        let _ = format!("{err}");
    }

    #[test]
    fn max_module_and_description() {
        let r = Result::new(511, 8191);
        assert_eq!(r.module(), 511);
        assert_eq!(r.description(), 8191);
        assert!(r.is_failure());
    }

    #[test]
    #[should_panic(expected = "module out of range")]
    fn panic_on_module_too_large() {
        let _ = Result::new(512, 0);
    }

    #[test]
    #[should_panic(expected = "description out of range")]
    fn panic_on_description_too_large() {
        let _ = Result::new(0, 8192);
    }

    #[test]
    #[should_panic(expected = "module out of range")]
    fn panic_on_negative_module() {
        let _ = Result::new(-1, 0);
    }

    #[test]
    #[should_panic(expected = "description out of range")]
    fn panic_on_negative_description() {
        let _ = Result::new(0, -1);
    }

    #[test]
    fn from_raw_zero_is_success() {
        let r = Result::from_raw(0);
        assert!(r.is_success());
        assert_eq!(r, Result::SUCCESS);
    }

    #[test]
    fn from_raw_negative() {
        // Negative raw codes should still decode (module/description use bitmasks).
        let r = Result::from_raw(-1);
        assert!(r.is_failure());
        assert_eq!(r.module(), 0x1FF); // lower 9 bits all set
        assert_eq!(r.description(), 0x1FFF); // next 13 bits all set
    }

    #[test]
    fn from_raw_i32_max() {
        let r = Result::from_raw(i32::MAX);
        assert!(r.is_failure());
        assert_eq!(r.module(), i32::MAX & 0x1FF);
        assert_eq!(r.description(), (i32::MAX >> 9) & 0x1FFF);
    }

    #[test]
    fn equality_and_hash() {
        use std::collections::HashSet;
        let r1 = Result::new(1, 117);
        let r2 = Result::from_raw(0xEA01);
        assert_eq!(r1, r2);

        let mut set = HashSet::new();
        set.insert(r1);
        assert!(set.contains(&r2));
    }

    #[test]
    fn clone_and_copy() {
        let r = Result::new(1, 117);
        #[allow(clippy::clone_on_copy)]
        let r2 = r.clone();
        let r3 = r;
        assert_eq!(r, r2);
        assert_eq!(r, r3);
    }

    #[test]
    fn success_printable() {
        assert_eq!(Result::SUCCESS.printable(), "2000-0000");
    }

    #[test]
    fn in_range_boundary() {
        let r = Result::new(1, 100);
        assert!(r.in_range(100, 100)); // exact match
        assert!(r.in_range(0, 100)); // at upper bound
        assert!(r.in_range(100, 200)); // at lower bound
        assert!(!r.in_range(101, 200)); // just above
        assert!(!r.in_range(0, 99)); // just below
    }

    #[test]
    fn display_success() {
        assert_eq!(format!("{}", Result::SUCCESS), "Success");
    }

    #[test]
    fn equality() {
        let a = Result::new(1, 117);
        let b = Result::from_raw(0xEA01);
        assert_eq!(a, b);
        assert_ne!(a, Result::SUCCESS);
    }

    #[test]
    #[should_panic(expected = "module out of range")]
    fn module_too_large() {
        let _ = Result::new(512, 0);
    }

    #[test]
    #[should_panic(expected = "description out of range")]
    fn description_too_large() {
        let _ = Result::new(0, 8192);
    }
}
