// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Scratch: dump the laid-out ProgramImage bytes for offline analysis.
use std::io::Write as _;

#[test]
#[ignore = "manual: image dump for offline disassembly"]
#[allow(unsafe_code)]
fn dump_program_image() {
    let (Some(nsp_path), Some(keys_dir), Some(out_path)) = (
        std::env::var_os("RYUJINX_TEST_NSP"),
        std::env::var_os("RYUJINX_KEYS"),
        std::env::var_os("RYUJINX_IMAGE_OUT"),
    ) else {
        eprintln!("set RYUJINX_TEST_NSP + RYUJINX_KEYS + RYUJINX_IMAGE_OUT");
        return;
    };
    let mut keys =
        ryujinx_hle::firmware::load_key_set(std::path::Path::new(&keys_dir)).expect("keys");
    let file = std::fs::File::open(&nsp_path).expect("open NSP");
    let mmap = std::sync::Arc::new(unsafe { memmap2::Mmap::map(&file) }.expect("mmap"));
    let app =
        ryujinx_hle::application::load_application_from_nsp(&mmap, &mut keys, 0).expect("load");
    let img = &app.program;
    eprintln!(
        "base={:#x} entry={:#x} len={:#x} modules={}",
        img.base,
        img.entry,
        img.bytes.len(),
        img.modules
    );
    for s in &img.segments {
        eprintln!("segment {:?} addr={:#x} size={:#x}", s.kind, s.addr, s.size);
    }
    let mut f = std::fs::File::create(&out_path).expect("out");
    f.write_all(&img.base.to_le_bytes()).unwrap();
    f.write_all(&img.bytes).unwrap();
    eprintln!("wrote {}", out_path.to_string_lossy());
}
