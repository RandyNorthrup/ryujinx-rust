// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Property-based fuzzing: every parser must return `Ok`/`Err` on arbitrary and
//! semi-structured input -- never panic, never hang. `proptest` reports a panic
//! (or an `unwrap`/slice-index/overflow) as a test failure, so these tests are
//! the executable form of the crate's no-panic-on-untrusted-input guarantee.
//!
//! Two input shapes are exercised per parser: fully random bytes, and bytes with
//! the format's magic spliced in so deeper code paths (header field reads,
//! decompression, table walks) are reached.

use proptest::prelude::*;

use ryujinx_libhac::cnmt::Cnmt;
use ryujinx_libhac::elf::Elf;
use ryujinx_libhac::fs::PartitionFileSystem;
use ryujinx_libhac::keys::KeySet;
use ryujinx_libhac::kip::Kip;
use ryujinx_libhac::nca::Nca;
use ryujinx_libhac::npdm::Npdm;
use ryujinx_libhac::nro::Nro;
use ryujinx_libhac::nso::Nso;
use ryujinx_libhac::package::{Nsp, Xci};
use ryujinx_libhac::romfs::RomFs;
use ryujinx_libhac::ticket::Ticket;

/// Random bytes of length `0..max`.
fn random_bytes(max: usize) -> impl Strategy<Value = Vec<u8>> {
    prop::collection::vec(any::<u8>(), 0..max)
}

/// Random bytes (length `>= off + magic.len()`) with `magic` spliced in at `off`.
fn with_magic(off: usize, magic: &'static [u8], max: usize) -> impl Strategy<Value = Vec<u8>> {
    prop::collection::vec(any::<u8>(), (off + magic.len())..max).prop_map(move |mut v| {
        v[off..off + magic.len()].copy_from_slice(magic);
        v
    })
}

/// A key set with a `header_key`, so NCA fuzzing reaches the XTS header-decrypt
/// path rather than erroring immediately on a missing key.
fn nca_keyset() -> KeySet {
    let mut ks = KeySet::new();
    let header_key = "a".repeat(64); // 32 bytes of 0xAA in hex
    ks.load_keys(&format!("header_key = {header_key}\n")).ok();
    ks
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn partition_fs_never_panics(
        data in prop_oneof![random_bytes(4096), with_magic(0, b"PFS0", 4096), with_magic(0, b"HFS0", 4096)]
    ) {
        let _ = PartitionFileSystem::read(&data);
    }

    #[test]
    fn nsp_never_panics(data in prop_oneof![random_bytes(4096), with_magic(0, b"PFS0", 4096)]) {
        let _ = Nsp::read(&data);
    }

    #[test]
    fn xci_never_panics(data in prop_oneof![random_bytes(4096), with_magic(0x100, b"HEAD", 4096)]) {
        let _ = Xci::read(&data);
    }

    #[test]
    fn nca_never_panics(data in random_bytes(0x1000)) {
        let ks = nca_keyset();
        let _ = Nca::read(&data, &ks);
    }

    #[test]
    fn ticket_never_panics(
        data in prop_oneof![
            random_bytes(0x600),
            // Valid RSA-2048 signature type -> drives the body field reads.
            random_bytes(0x600).prop_map(|mut v| {
                if v.len() >= 4 { v[0..4].copy_from_slice(&0x0001_0004u32.to_le_bytes()); }
                v
            }),
        ]
    ) {
        let _ = Ticket::read(&data);
    }

    #[test]
    fn romfs_never_panics(data in random_bytes(0x800)) {
        let romfs = RomFs::read(&data);
        // If it parsed, opening arbitrary paths must also not panic.
        if let Ok(romfs) = romfs {
            for file in romfs.files() {
                let _ = romfs.open(&data, &file.path);
            }
        }
    }

    #[test]
    fn cnmt_never_panics(data in random_bytes(0x400)) {
        let _ = Cnmt::read(&data);
    }

    #[test]
    fn nso_never_panics(data in prop_oneof![random_bytes(0x800), with_magic(0, b"NSO0", 0x800)]) {
        let _ = Nso::read(&data);
    }

    #[test]
    fn npdm_never_panics(data in prop_oneof![random_bytes(0x600), with_magic(0, b"META", 0x600)]) {
        let _ = Npdm::read(&data);
    }

    #[test]
    fn nro_never_panics(data in prop_oneof![random_bytes(0x800), with_magic(0x10, b"NRO0", 0x800)]) {
        let _ = Nro::read(&data);
    }

    // KIP drives the BLZ backwards-LZ decompressor, whose index arithmetic is the
    // most panic-prone code in the crate; adversarial footers must still error.
    #[test]
    fn kip_never_panics(data in prop_oneof![random_bytes(0x900), with_magic(0, b"KIP1", 0x900)]) {
        let _ = Kip::read(&data);
    }

    #[test]
    fn elf_never_panics(data in prop_oneof![random_bytes(0x400), with_magic(0, b"\x7fELF", 0x400)]) {
        let _ = Elf::read(&data);
    }

    #[test]
    fn key_parsing_never_panics(text in "[ -~\n\t=]{0,300}") {
        let mut ks = KeySet::new();
        let _ = ks.load_keys(&text);
        let _ = ks.load_title_keys(&text);
    }
}
