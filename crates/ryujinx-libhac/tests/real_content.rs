// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! End-to-end tests against real Switch content, exercising the full chain:
//! NSP -> tickets -> NCAs -> (Meta NCA -> PFS0 -> CNMT) and
//! (Control NCA -> RomFS file listing).
//!
//! Skipped unless `RYUJINX_TEST_NSP` (path to a base-game `.nsp`) and
//! `RYUJINX_TEST_KEYS` (dir with `prod.keys`) are set. Uses only the crate's
//! public API.

use std::collections::HashSet;

use ryujinx_libhac::cnmt::Cnmt;
use ryujinx_libhac::fs::PartitionFileSystem;
use ryujinx_libhac::keys::KeySet;
use ryujinx_libhac::nca::{ContentType, FsType, Nca};
use ryujinx_libhac::npdm::Npdm;
use ryujinx_libhac::nso::Nso;
use ryujinx_libhac::package::Nsp;
use ryujinx_libhac::romfs::RomFs;
use ryujinx_libhac::ticket::Ticket;

/// Loads the test NSP bytes and a key set (with `prod.keys` and, if present,
/// `title.keys`). Returns `None` when the env vars are unset, so the test
/// silently skips.
fn load() -> Option<(Vec<u8>, KeySet)> {
    let nsp = std::env::var("RYUJINX_TEST_NSP").ok()?;
    let keys = std::env::var("RYUJINX_TEST_KEYS").ok()?;
    let mut ks = KeySet::new();
    ks.load_keys(&std::fs::read_to_string(format!("{keys}/prod.keys")).ok()?)
        .ok()?;
    if let Ok(titles) = std::fs::read_to_string(format!("{keys}/title.keys")) {
        ks.load_title_keys(&titles).ok()?;
    }
    Some((std::fs::read(nsp).ok()?, ks))
}

/// The content-id stem of an NCA file name (`<hex>.nca` or `<hex>.cnmt.nca`).
fn stem(name: &str) -> &str {
    name.trim_end_matches(".cnmt.nca").trim_end_matches(".nca")
}

/// Imports the title keys carried by a package's embedded common tickets.
fn register_tickets(nsp: &Nsp, data: &[u8], ks: &mut KeySet) {
    for entry in nsp.ticket_entries() {
        if let Some(tik) = nsp.open(data, &entry.name) {
            if let Ok(ticket) = Ticket::read(tik) {
                if let Some(key) = ticket.common_title_key() {
                    ks.add_title_key(ticket.rights_id, key);
                }
            }
        }
    }
}

#[test]
fn nsp_cnmt_lists_package_contents() {
    let Some((data, mut ks)) = load() else {
        return;
    };
    let nsp = Nsp::read(&data).expect("parse NSP");
    register_tickets(&nsp, &data, &mut ks);

    // Index NCAs by content type and remember the content-id stems present.
    let stems: HashSet<String> = nsp
        .nca_entries()
        .map(|e| stem(&e.name).to_owned())
        .collect();

    let mut meta = None;
    let mut control = None;
    for entry in nsp.nca_entries() {
        let bytes = nsp.open(&data, &entry.name).expect("open NCA");
        let Ok(nca) = Nca::read(bytes, &ks) else {
            continue;
        };
        match nca.content_type {
            ContentType::Meta => meta = Some((entry.name.clone(), nca)),
            ContentType::Control => control = Some((entry.name.clone(), nca)),
            _ => {}
        }
    }

    // --- Meta NCA -> PFS0 -> CNMT ---
    let (meta_name, meta_nca) = meta.expect("package has a Meta NCA");
    let meta_bytes = nsp.open(&data, &meta_name).unwrap();
    let pfs_section = meta_nca
        .sections
        .iter()
        .find(|s| s.fs_type == FsType::PartitionFs)
        .expect("meta NCA has a PFS0 section");
    let pfs_bytes = meta_nca
        .decrypt_section_fs(meta_bytes, pfs_section.index)
        .expect("decrypt meta PFS0");
    let pfs = PartitionFileSystem::read(&pfs_bytes).expect("parse meta PFS0");
    let cnmt_entry = pfs
        .entries()
        .iter()
        .find(|e| e.name.ends_with(".cnmt"))
        .expect("PFS0 has a .cnmt");
    let cnmt_bytes = pfs.open(&pfs_bytes, &cnmt_entry.name).unwrap();
    let cnmt = Cnmt::read(cnmt_bytes).expect("parse CNMT");

    println!(
        "CNMT title={:016x} type={:?} version={} contents={}",
        cnmt.title_id,
        cnmt.meta_type,
        cnmt.version,
        cnmt.contents.len()
    );
    assert!(!cnmt.contents.is_empty(), "CNMT listed no contents");

    // Every content the CNMT references must be present in the package.
    for content in &cnmt.contents {
        let name = content.nca_file_name();
        let want = stem(&name);
        assert!(
            stems.contains(want),
            "CNMT content {name} ({:?}) not found among package NCAs",
            content.content_type,
        );
    }

    // --- Control NCA -> RomFS ---
    if let Some((control_name, control_nca)) = control {
        let control_bytes = nsp.open(&data, &control_name).unwrap();
        let romfs_section = control_nca
            .sections
            .iter()
            .find(|s| s.fs_type == FsType::RomFs)
            .expect("control NCA has a RomFS section");
        let romfs_bytes = control_nca
            .decrypt_section_fs(control_bytes, romfs_section.index)
            .expect("decrypt control RomFS");
        let romfs = RomFs::read(&romfs_bytes).expect("parse control RomFS");

        let files: Vec<&str> = romfs.files().iter().map(|f| f.path.as_str()).collect();
        println!("control RomFS: {} files: {files:?}", files.len());
        assert!(
            files.contains(&"/control.nacp"),
            "control RomFS is missing /control.nacp",
        );
        // The NACP is a fixed 0x4000 bytes; sanity-check we can read it.
        let nacp = romfs.open(&romfs_bytes, "/control.nacp").unwrap();
        assert_eq!(nacp.len(), 0x4000, "unexpected control.nacp size");
    }
}

#[test]
fn program_exefs_main_nso_and_npdm() {
    let Some((data, mut ks)) = load() else {
        return;
    };
    let nsp = Nsp::read(&data).expect("parse NSP");
    register_tickets(&nsp, &data, &mut ks);

    // Locate the Program NCA.
    let mut program = None;
    for entry in nsp.nca_entries() {
        let bytes = nsp.open(&data, &entry.name).expect("open NCA");
        if let Ok(nca) = Nca::read(bytes, &ks) {
            if nca.content_type == ContentType::Program {
                program = Some((entry.name.clone(), nca));
            }
        }
    }
    let (program_name, program_nca) = program.expect("package has a Program NCA");
    let program_bytes = nsp.open(&data, &program_name).unwrap();

    // The exefs is the PartitionFs section that contains `main.npdm` (the other
    // PartitionFs section, if any, is the logo).
    let mut exefs = None;
    for section in program_nca
        .sections
        .iter()
        .filter(|s| s.fs_type == FsType::PartitionFs)
    {
        if let Ok(fs_bytes) = program_nca.decrypt_section_fs(program_bytes, section.index) {
            if let Ok(pfs) = PartitionFileSystem::read(&fs_bytes) {
                if pfs.entries().iter().any(|e| e.name == "main.npdm") {
                    exefs = Some((pfs, fs_bytes));
                    break;
                }
            }
        }
    }
    let (exefs, exefs_bytes) = exefs.expect("program NCA has an exefs with main.npdm");

    // --- main NSO ---
    let main = exefs.open(&exefs_bytes, "main").expect("exefs has main");
    let nso = Nso::read(main).expect("parse main NSO");
    println!(
        "main NSO: text={} rodata={} data={} bss={:#x} module_id={:02x?} hashes_ok={}",
        nso.text.data.len(),
        nso.rodata.data.len(),
        nso.data.data.len(),
        nso.bss_size,
        &nso.module_id[..4],
        nso.verify_hashes(),
    );
    assert!(!nso.text.data.is_empty(), "main NSO .text is empty");
    assert!(
        nso.verify_hashes(),
        "main NSO segment hashes did not verify"
    );

    // --- main.npdm ---
    let npdm_bytes = exefs
        .open(&exefs_bytes, "main.npdm")
        .expect("exefs has main.npdm");
    let npdm = Npdm::read(npdm_bytes).expect("parse main.npdm");
    let services: Vec<&str> = npdm
        .aci0
        .service_access
        .iter()
        .map(|s| s.name.as_str())
        .collect();
    println!(
        "NPDM: name={:?} 64bit={} prio={} program_id={:#018x} services={services:?} kac={}",
        npdm.title_name,
        npdm.is_64bit,
        npdm.main_thread_priority,
        npdm.aci0.program_id,
        npdm.aci0.kernel_capabilities.len(),
    );
    assert_eq!(
        npdm.aci0.program_id, program_nca.title_id,
        "NPDM program id should match the Program NCA's title id",
    );
    assert!(
        !npdm.aci0.service_access.is_empty(),
        "NPDM granted no service access",
    );
}
