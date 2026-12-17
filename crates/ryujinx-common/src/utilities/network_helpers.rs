// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Network helper utilities.
//!
//! Corresponds to C# `Ryujinx.Common.Utilities.NetworkHelpers`.

use std::net::Ipv4Addr;

/// Convert an `Ipv4Addr` to its big-endian `u32` representation.
#[must_use]
pub fn convert_ipv4_to_u32(addr: Ipv4Addr) -> u32 {
    u32::from(addr)
}

/// Convert a big-endian `u32` to an `Ipv4Addr`.
#[must_use]
pub fn convert_u32_to_ipv4(addr: u32) -> Ipv4Addr {
    Ipv4Addr::from(addr)
}

/// Returns whether the current platform supports dynamic DNS.
///
/// On the original C# implementation this returns `true` only on Windows.
#[must_use]
pub const fn supports_dynamic_dns() -> bool {
    cfg!(target_os = "windows")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ipv4_round_trip() {
        let addr = Ipv4Addr::new(192, 168, 1, 100);
        let n = convert_ipv4_to_u32(addr);
        let back = convert_u32_to_ipv4(n);
        assert_eq!(addr, back);
    }

    #[test]
    fn ipv4_known_value() {
        // 192.168.1.1 => 0xC0A80101
        let addr = Ipv4Addr::new(192, 168, 1, 1);
        assert_eq!(convert_ipv4_to_u32(addr), 0xC0_A8_01_01);
    }

    #[test]
    fn dynamic_dns_linux() {
        // On Linux, dynamic DNS is not supported.
        if cfg!(target_os = "linux") {
            assert!(!supports_dynamic_dns());
        }
    }

    #[test]
    fn ipv4_unspecified() {
        let addr = Ipv4Addr::UNSPECIFIED;
        assert_eq!(convert_ipv4_to_u32(addr), 0);
        assert_eq!(convert_u32_to_ipv4(0), Ipv4Addr::UNSPECIFIED);
    }

    #[test]
    fn ipv4_broadcast() {
        let addr = Ipv4Addr::BROADCAST;
        assert_eq!(convert_ipv4_to_u32(addr), 0xFFFF_FFFF);
        assert_eq!(convert_u32_to_ipv4(0xFFFF_FFFF), Ipv4Addr::BROADCAST);
    }

    #[test]
    fn ipv4_loopback() {
        let addr = Ipv4Addr::LOCALHOST;
        let val = convert_ipv4_to_u32(addr);
        assert_eq!(convert_u32_to_ipv4(val), addr);
    }
}
