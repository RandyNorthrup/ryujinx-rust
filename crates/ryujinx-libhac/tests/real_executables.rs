// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! End-to-end tests for the standalone executable formats (NRO/KIP/ELF) against
//! real files. Each is skipped unless its env var points at a sample:
//!
//! * `RYUJINX_TEST_NRO` -- a homebrew `.nro` (e.g. `hbmenu.nro`).
//! * `RYUJINX_TEST_KIP` -- a `.kip` sysmodule (e.g. an Atmosphère module).
//! * `RYUJINX_TEST_ELF` -- any 64-bit little-endian ELF (e.g. a host binary).

use ryujinx_libhac::elf::Elf;
use ryujinx_libhac::kip::Kip;
use ryujinx_libhac::nro::Nro;

/// A decompressed Switch module's `.text` contains the `MOD0` runtime-metadata
/// magic; finding it confirms a segment was decoded correctly.
fn contains_mod0(segment: &[u8]) -> bool {
    segment.windows(4).any(|w| w == b"MOD0")
}

#[test]
fn real_nro_parses() {
    let Ok(path) = std::env::var("RYUJINX_TEST_NRO") else {
        return;
    };
    let data = std::fs::read(path).expect("read NRO");
    let nro = Nro::read(&data).expect("parse NRO");

    println!(
        "NRO: text={} rodata={} data={} bss={:#x} module_id={:02x?}",
        nro.text.data.len(),
        nro.rodata.data.len(),
        nro.data.data.len(),
        nro.bss_size,
        &nro.module_id[..4],
    );
    assert!(!nro.text.data.is_empty(), "NRO .text is empty");
    // The NRO image is text|rodata|data contiguous; verify image() round-trips.
    let image = nro.image();
    assert!(image.len() >= nro.size as usize - 0x80);
    assert!(
        contains_mod0(&nro.text.data),
        "NRO .text should contain the MOD0 magic",
    );
}

#[test]
fn real_kip_parses() {
    let Ok(path) = std::env::var("RYUJINX_TEST_KIP") else {
        return;
    };
    let data = std::fs::read(path).expect("read KIP");
    let kip = Kip::read(&data).expect("parse KIP (incl. BLZ decompression)");

    println!(
        "KIP: name={:?} program_id={:#018x} 64bit={} text={} rodata={} data={} bss={:#x} compressed_flags={:#04x}",
        kip.name,
        kip.program_id,
        kip.is_64bit,
        kip.text.data.len(),
        kip.rodata.data.len(),
        kip.data.data.len(),
        kip.bss_size,
        kip.flags & 0x7,
    );
    assert!(!kip.name.is_empty(), "KIP name is empty");
    assert!(!kip.text.data.is_empty(), "KIP .text is empty");
    assert_eq!(kip.kernel_capabilities.len(), 0x20);
    // The decompressed module must carry the MOD0 magic -- proves BLZ produced
    // the correct bytes, not merely the correct length.
    assert!(
        contains_mod0(&kip.text.data),
        "KIP .text should contain MOD0 after BLZ decompression",
    );
}

#[test]
fn real_elf_parses() {
    let Ok(path) = std::env::var("RYUJINX_TEST_ELF") else {
        return;
    };
    let data = std::fs::read(path).expect("read ELF");
    let elf = Elf::read(&data).expect("parse ELF");

    let loads = elf.load_segments().count();
    println!(
        "ELF: type={:#06x} machine={:#06x} entry={:#x} segments={} loadable={loads}",
        elf.e_type,
        elf.machine,
        elf.entry,
        elf.segments.len(),
    );
    assert!(!elf.segments.is_empty(), "ELF had no program headers");
    assert!(loads > 0, "ELF had no PT_LOAD segments");
}
