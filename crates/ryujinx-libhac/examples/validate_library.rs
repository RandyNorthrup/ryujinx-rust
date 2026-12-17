// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Validation harness: sweep a directory tree of Switch dumps (`.nsp`/`.xci`)
//! through the real `ryujinx-libhac` parsers and report which titles' content
//! headers decrypt and parse cleanly.
//!
//! This reads only the small header regions it needs via positioned reads
//! (`FileExt::read_exact_at`) -- the PFS0/HFS0 partition headers and each NCA's
//! 0xC00-byte header -- so it never loads multi-gigabyte file bodies into memory
//! and never maps the whole file. A 17 GB ROM costs a few megabytes of reads.
//!
//! Usage:
//!
//! ```text
//! RYUJINX_TEST_KEYS=/path/to/keys \
//!   cargo run --release --example validate_library -- /path/to/Roms
//! ```
//!
//! The keys directory must contain `prod.keys` (and optionally `title.keys`).
//! Both the directory argument and `RYUJINX_TEST_KEYS` may instead be supplied
//! positionally: `validate_library <roms_dir> [keys_dir]`.

#![deny(clippy::all, clippy::pedantic, clippy::nursery)]

use std::fmt::Write as _;
use std::fs::File;
use std::io;
#[cfg(unix)]
use std::os::unix::fs::FileExt as _;
#[cfg(windows)]
use std::os::windows::fs::FileExt as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use ryujinx_libhac::fs::PartitionFileSystem;
use ryujinx_libhac::keys::KeySet;
use ryujinx_libhac::nca::{Nca, NcaError};
use ryujinx_libhac::ticket::Ticket;

const NCA_HEADER_LEN: u64 = 0xC00;
const PFS0_HEADER_FIELDS: usize = 0x10;
/// Tickets are small; cap how much we read for one defensively.
const TICKET_MAX_LEN: u64 = 0x1000;

/// Per-file outcome.
struct FileReport {
    path: PathBuf,
    /// Total `.nca` entries discovered in the package.
    nca_total: usize,
    /// NCAs whose header decrypted and parsed.
    parsed: usize,
    /// NCAs whose body is title-key-encrypted and whose key we don't have.
    /// The key normally lives in the embedded ticket (see `tickets`).
    no_title_key: usize,
    /// NCAs needing a key-area key for a key generation not in `prod.keys`.
    no_area_key: usize,
    /// `.tik` (ticket) entries present in the package -- these carry the
    /// title keys for the `no_title_key` NCAs above.
    tickets: usize,
    /// `.ncz`/`.ncz`-style compressed entries (unsupported), if any.
    compressed: usize,
    /// Hard failures: the package itself, or an NCA that errored unexpectedly.
    errors: Vec<String>,
}

impl FileReport {
    const fn new(path: PathBuf) -> Self {
        Self {
            path,
            nca_total: 0,
            parsed: 0,
            no_title_key: 0,
            no_area_key: 0,
            tickets: 0,
            compressed: 0,
            errors: Vec::new(),
        }
    }

    /// A package is "clean" when nothing errored and at least one NCA was found.
    fn is_clean(&self) -> bool {
        self.errors.is_empty() && self.nca_total > 0
    }
}

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let Some(root) = args.next() else {
        eprintln!("usage: validate_library <roms_dir> [keys_dir]");
        return ExitCode::FAILURE;
    };
    let keys_dir = args
        .next()
        .or_else(|| std::env::var("RYUJINX_TEST_KEYS").ok());
    let Some(keys_dir) = keys_dir else {
        eprintln!("error: provide a keys dir as the 2nd arg or via RYUJINX_TEST_KEYS");
        return ExitCode::FAILURE;
    };

    let mut keys = match load_keys(Path::new(&keys_dir)) {
        Ok(keys) => keys,
        Err(err) => {
            eprintln!("error: could not load keys from {keys_dir}: {err}");
            return ExitCode::FAILURE;
        }
    };

    let mut files = Vec::new();
    collect_packages(Path::new(&root), &mut files);
    files.sort();
    if files.is_empty() {
        eprintln!("no .nsp/.xci files found under {root}");
        return ExitCode::FAILURE;
    }

    println!("Validating {} package(s) under {root}\n", files.len());

    let mut clean = 0usize;
    let mut with_errors = 0usize;
    let mut total_parsed = 0usize;
    let mut total_no_title = 0usize;
    let mut total_no_area = 0usize;
    let mut total_with_ticket = 0usize;

    for path in &files {
        let report = validate_package(path, &mut keys);
        total_parsed += report.parsed;
        total_no_title += report.no_title_key;
        total_no_area += report.no_area_key;
        if report.no_title_key > 0 && report.tickets > 0 {
            total_with_ticket += report.no_title_key;
        }
        print_report(&report, Path::new(&root));
        if report.errors.is_empty() {
            clean += 1;
        } else {
            with_errors += 1;
        }
    }

    println!("\n──────────────────────────────────────────────");
    println!(
        "{} package(s): {clean} clean, {with_errors} with errors",
        files.len()
    );
    println!("NCA headers: {total_parsed} parsed");
    println!(
        "  · {total_no_title} need a title key not found in any ticket or title.keys \
         ({total_with_ticket} are in packages that do carry a ticket)"
    );
    println!("  · {total_no_area} need a key-area key for a generation not in prod.keys");

    if with_errors == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

/// Loads `prod.keys` (required) and `title.keys` (optional) from `dir`.
fn load_keys(dir: &Path) -> io::Result<KeySet> {
    let mut keys = KeySet::new();
    let prod = std::fs::read_to_string(dir.join("prod.keys"))?;
    keys.load_keys(&prod)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("prod.keys: {e}")))?;
    if let Ok(titles) = std::fs::read_to_string(dir.join("title.keys")) {
        keys.load_title_keys(&titles)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("title.keys: {e}")))?;
    }
    Ok(keys)
}

/// Recursively collects `.nsp`/`.xci` (and compressed `.nsz`/`.xcz`) files.
fn collect_packages(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_packages(&path, out);
        } else if is_package(&path) {
            out.push(path);
        }
    }
}

fn is_package(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some("nsp" | "xci" | "nsz" | "xcz")
    )
}

/// Dispatches a single file to the NSP or XCI validator based on its extension.
fn validate_package(path: &Path, keys: &mut KeySet) -> FileReport {
    let mut report = FileReport::new(path.to_path_buf());
    let file = match File::open(path) {
        Ok(file) => file,
        Err(err) => {
            report.errors.push(format!("open: {err}"));
            return report;
        }
    };

    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();

    let result = match ext.as_str() {
        "nsp" | "nsz" => validate_nsp(&file, keys, &mut report),
        "xci" | "xcz" => validate_xci(&file, keys, &mut report),
        _ => Ok(()),
    };
    if let Err(err) = result {
        report.errors.push(err);
    }
    report
}

/// Validates an NSP: a PFS0 at file offset 0 whose `.nca` entries we parse.
fn validate_nsp(file: &File, keys: &mut KeySet, report: &mut FileReport) -> Result<(), String> {
    let (pfs, base) = read_partition(file, 0).map_err(|e| format!("PFS0 header: {e}"))?;
    validate_entries(file, &pfs, base, keys, report);
    Ok(())
}

/// Validates an XCI: gamecard header at 0x100 -> root HFS0 -> `secure` HFS0,
/// whose `.nca` entries we parse.
fn validate_xci(file: &File, keys: &mut KeySet, report: &mut FileReport) -> Result<(), String> {
    let head = read_at(file, 0x100, 0x38).map_err(|e| format!("gamecard header: {e}"))?;
    if &head[0..4] != b"HEAD" {
        return Err("bad gamecard magic".to_owned());
    }
    // Field at gamecard-header +0x30 (file offset 0x130) -> root HFS0 offset.
    let root_off = u64::from_le_bytes(head[0x30..0x38].try_into().unwrap_or([0; 8]));

    let (root, root_base) =
        read_partition(file, root_off).map_err(|e| format!("root HFS0: {e}"))?;
    let secure = root
        .entries()
        .iter()
        .find(|e| e.name == "secure")
        .ok_or_else(|| "no secure partition".to_owned())?;
    let secure_base = root_base
        .checked_add(secure.offset)
        .ok_or_else(|| "secure offset overflow".to_owned())?;

    let (secure_fs, base) =
        read_partition(file, secure_base).map_err(|e| format!("secure HFS0: {e}"))?;
    validate_entries(file, &secure_fs, base, keys, report);
    Ok(())
}

/// Parses a partition's entries. Tickets (`.tik`) are imported into `keys`
/// first so that the title keys they carry are available when the `.nca`
/// entries are decrypted in the second pass. `.ncz` (compressed) entries are
/// tallied; everything else is ignored.
fn validate_entries(
    file: &File,
    pfs: &PartitionFileSystem,
    data_base: u64,
    keys: &mut KeySet,
    report: &mut FileReport,
) {
    // Pass 1: import tickets so their title keys are registered up front.
    for entry in pfs.entries().iter().filter(|e| has_ext(&e.name, "tik")) {
        report.tickets += 1;
        let Some(abs) = data_base.checked_add(entry.offset) else {
            continue;
        };
        if let Ok(buf) = read_at(file, abs, entry.size.min(TICKET_MAX_LEN)) {
            if let Ok(ticket) = Ticket::read(&buf) {
                if let Some(key) = ticket.common_title_key() {
                    keys.add_title_key(ticket.rights_id, key);
                }
            }
        }
    }

    // Pass 2: parse NCA headers (and tally compressed entries).
    for entry in pfs.entries() {
        if has_ext(&entry.name, "ncz") {
            report.compressed += 1;
        } else if has_ext(&entry.name, "nca") {
            report.nca_total += 1;
            let Some(abs) = data_base.checked_add(entry.offset) else {
                report
                    .errors
                    .push(format!("{}: offset overflow", entry.name));
                continue;
            };
            let len = entry.size.min(NCA_HEADER_LEN);
            match read_at(file, abs, len) {
                Ok(buf) => classify_nca(&entry.name, &buf, keys, report),
                Err(err) => report
                    .errors
                    .push(format!("{}: read header: {err}", entry.name)),
            }
        }
    }
}

/// True if `name`'s extension equals `ext` (case-insensitive).
fn has_ext(name: &str, ext: &str) -> bool {
    Path::new(name)
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case(ext))
}

/// Runs `Nca::read` on an NCA header buffer and folds the result into the report.
fn classify_nca(name: &str, buf: &[u8], keys: &KeySet, report: &mut FileReport) {
    match Nca::read(buf, keys) {
        Ok(_) => report.parsed += 1,
        Err(NcaError::MissingTitleKey) => report.no_title_key += 1,
        Err(NcaError::MissingKeyAreaKey) => report.no_area_key += 1,
        Err(err) => report.errors.push(format!("{name}: {err}")),
    }
}

/// Reads the header region of a PFS0/HFS0 partition that starts at `base` and
/// returns the parsed partition plus the absolute file offset of its data
/// region (`base + data_start`).
fn read_partition(file: &File, base: u64) -> io::Result<(PartitionFileSystem, u64)> {
    let head = read_at(file, base, PFS0_HEADER_FIELDS as u64)?;
    let entry_size = match &head[0..4] {
        b"PFS0" => 0x18usize,
        b"HFS0" => 0x40usize,
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "bad partition magic",
            ));
        }
    };
    let count = u32::from_le_bytes(head[4..8].try_into().unwrap_or([0; 4])) as usize;
    let string_table = u32::from_le_bytes(head[8..12].try_into().unwrap_or([0; 4])) as usize;
    let header_len = PFS0_HEADER_FIELDS
        .checked_add(count.saturating_mul(entry_size))
        .and_then(|n| n.checked_add(string_table))
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "header size overflow"))?;

    let buf = read_at(file, base, header_len as u64)?;
    let pfs = PartitionFileSystem::read(&buf)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
    let data_base = base
        .checked_add(pfs.data_start() as u64)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "data offset overflow"))?;
    Ok((pfs, data_base))
}

/// Reads exactly `len` bytes at absolute offset `offset`.
fn read_at(file: &File, offset: u64, len: u64) -> io::Result<Vec<u8>> {
    let len = usize::try_from(len)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "length too large"))?;
    let mut buf = vec![0u8; len];
    #[cfg(unix)]
    file.read_exact_at(&mut buf, offset)?;
    #[cfg(windows)]
    {
        let mut pos = 0usize;
        while pos < buf.len() {
            let n = file.seek_read(&mut buf[pos..], offset + pos as u64)?;
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "failed to fill whole buffer",
                ));
            }
            pos += n;
        }
    }
    Ok(buf)
}

fn print_report(report: &FileReport, root: &Path) {
    let name = report
        .path
        .strip_prefix(root)
        .unwrap_or(&report.path)
        .display();
    if report.errors.is_empty() {
        let tag = if report.is_clean() { "OK  " } else { "WARN" };
        if report.nca_total == 0 && report.compressed == 0 {
            println!("[{tag}] {name}  —  no NCA content found");
            return;
        }
        let mut detail = format!("{} NCAs: {} parsed", report.nca_total, report.parsed);
        if report.no_title_key > 0 {
            let tik = if report.tickets > 0 {
                " (ticket present)"
            } else {
                ""
            };
            let _ = write!(detail, ", {} need-title-key{tik}", report.no_title_key);
        }
        if report.no_area_key > 0 {
            let _ = write!(detail, ", {} need-area-key", report.no_area_key);
        }
        if report.compressed > 0 {
            let _ = write!(detail, ", {} compressed (.ncz)", report.compressed);
        }
        println!("[{tag}] {name}  —  {detail}");
    } else {
        println!("[FAIL] {name}");
        for err in &report.errors {
            println!("         · {err}");
        }
    }
}
