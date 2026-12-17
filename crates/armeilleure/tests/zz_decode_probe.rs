// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Scratch: probe `decode_function` coverage on a dumped guest image.
//!
//! Reproduces the Z-A `bad_variant_access` JIT miscompile offline: the unit at
//! `0x90c77b0` (3273 instructions) overflows the phase-1 discovery cap, leaders
//! get dropped, and conditional-branch fall-throughs land on the wrong
//! next-address block. Run with:
//! `RYUJINX_IMAGE=<za_image.bin> cargo test -p armeilleure --release --test zz_decode_probe -- --ignored --nocapture`

use armeilleure::decoders::{InstName, OpCodeTable, decode_function, direct_branch_target};

#[test]
#[ignore = "manual: needs RYUJINX_IMAGE dump"]
fn probe_decode_coverage() {
    let Some(path) = std::env::var_os("RYUJINX_IMAGE") else {
        eprintln!("set RYUJINX_IMAGE");
        return;
    };
    let data = std::fs::read(path).expect("read image");
    const BASE: u64 = 0x800_0000;
    const HDR: usize = 8;
    let read = |addr: u64| -> Option<u32> {
        let off = usize::try_from(addr.checked_sub(BASE)?).ok()? + HDR;
        let bytes = data.get(off..off + 4)?;
        Some(u32::from_le_bytes(bytes.try_into().ok()?))
    };

    let table = OpCodeTable::new_a64();
    let entry = 0x90c_77b0u64;
    let blocks = decode_function(&table, entry, 4096, read);
    let total: usize = blocks.iter().map(armeilleure::decoders::Block::len).sum();
    eprintln!("blocks={} total_instructions={total}", blocks.len());
    let addrs: std::collections::HashSet<u64> = blocks.iter().map(|b| b.address).collect();

    let mut broken_fallthrough = 0usize;
    for block in &blocks {
        let Some(last) = block.op_codes.last() else {
            continue;
        };
        let name = last.inst_name();
        let needs_fallthrough = matches!(
            name,
            InstName::B_Cond | InstName::Cbz | InstName::Cbnz | InstName::Tbz | InstName::Tbnz
        ) || (!matches!(
            name,
            InstName::B
                | InstName::Ret
                | InstName::Br
                | InstName::Blr
                | InstName::Bl
                | InstName::Brk
                | InstName::Und
                | InstName::Svc
        ));
        if needs_fallthrough && !addrs.contains(&block.end_address()) {
            broken_fallthrough += 1;
            eprintln!(
                "MISSING FALL-THROUGH: block {:#x}..{:#x} ends {:?} target {:?} -- next leader absent",
                block.address,
                block.end_address(),
                name,
                direct_branch_target(last),
            );
        }
    }
    eprintln!("blocks with missing fall-through leader: {broken_fallthrough}");
    assert_eq!(broken_fallthrough, 0, "decode dropped fall-through leaders");
}

#[test]
#[ignore = "manual: needs RYUJINX_IMAGE dump"]
fn probe_translate_unit() {
    let Some(path) = std::env::var_os("RYUJINX_IMAGE") else {
        eprintln!("set RYUJINX_IMAGE");
        return;
    };
    let entry = std::env::var("RYUJINX_PROBE_PC")
        .ok()
        .and_then(|s| u64::from_str_radix(s.trim_start_matches("0x"), 16).ok())
        .expect("set RYUJINX_PROBE_PC=<hex>");
    let data = std::fs::read(path).expect("read image");
    const BASE: u64 = 0x800_0000;
    const HDR: usize = 8;
    let read = move |addr: u64| -> Option<u32> {
        let off = usize::try_from(addr.checked_sub(BASE)?).ok()? + HDR;
        let bytes = data.get(off..off + 4)?;
        Some(u32::from_le_bytes(bytes.try_into().ok()?))
    };
    let translator = armeilleure::translation::Translator::new();
    match translator.translate_function(entry, false, read) {
        Ok(f) => eprintln!("translated ok: guest_size={:#x}", f.guest_size()),
        Err(e) => eprintln!("translate error: {e:?}"),
    }
}
