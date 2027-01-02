// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! `IPSwitch` / Atmosphère `.pchtxt` text-format `ExeFS` patch loader.
//!
//! Supports the complete `IPSwitch` `.pchtxt` syntax used by 60 FPS mods,
//! dynamic-resolution mods, ultrawide mods, and bug-fix patches:
//! - `@nsobid-<hex>` target NSO module build-ID selector
//! - `@flag offset_shift <hex>` (positive or negative signed hex shift, e.g. `0x100`, `-0x100`)
//! - `@flag print_values`
//! - `@enabled` / `@disabled` / `@stop` directives (with blank-line block reset matching `IPSwitch`)
//! - `//` comments and `#` description lines
//! - `<hex_offset> <hex_bytes>` and `<hex_offset> "ascii string"` null-terminated entries.

use std::path::{Path, PathBuf};

use crate::loader::ProgramImage;

/// One parsed byte-patch record from a `.pchtxt` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PchtxtRecord {
    /// NSO-file offset after applying `@flag offset_shift` (where `0x100` is the
    /// start of `.text`, matching standard IPS/IPSwitch offsets).
    pub nso_offset: usize,
    /// Raw replacement bytes to write.
    pub bytes: Vec<u8>,
}

/// UTF-8 byte-order mark, written by Windows editors at the start of a file.
const UTF8_BOM: char = '\u{feff}';

/// Parsed contents of a single `.pchtxt` patch file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PchtxtPatch {
    /// Target NSO GNU build ID from `@nsobid-<hex>`.
    pub nso_build_id: String,
    /// Active (`@enabled`) byte-patch records in file order.
    pub records: Vec<PchtxtRecord>,
}

/// Parses an `IPSwitch` / Atmosphère `.pchtxt` document into a [`PchtxtPatch`].
///
/// Returns `None` if no `@nsobid-` header is present.
#[must_use]
pub fn parse_pchtxt(text: &str) -> Option<PchtxtPatch> {
    let mut nso_build_id = String::new();
    let mut enabled = false;
    let mut offset_shift: i64 = 0;
    let mut records = Vec::new();

    for raw_line in text.lines() {
        // Files concatenated by mod tools can carry a BOM on any line, and
        // `trim` does not treat U+FEFF as whitespace.
        let raw_line = raw_line.trim_start_matches(UTF8_BOM);
        if raw_line.trim().is_empty() {
            enabled = false;
            continue;
        }
        let line = strip_comment(raw_line).trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(bid) = strip_ascii_prefix_ignore_case(line, "@nsobid-") {
            let clean: String = bid
                .trim_start_matches(UTF8_BOM)
                .chars()
                .take_while(char::is_ascii_hexdigit)
                .map(|c| c.to_ascii_uppercase())
                .collect();
            if !clean.is_empty() {
                nso_build_id = clean;
            }
            continue;
        }
        if strip_ascii_prefix_ignore_case(line, "@stop").is_some() {
            break;
        }
        if strip_ascii_prefix_ignore_case(line, "@enabled").is_some() {
            enabled = true;
            continue;
        }
        if strip_ascii_prefix_ignore_case(line, "@disabled").is_some() {
            enabled = false;
            continue;
        }
        if let Some(rest) = strip_ascii_prefix_ignore_case(line, "@flag") {
            let mut parts = rest.split_whitespace();
            if let Some(flag_name) = parts.next() {
                if flag_name.eq_ignore_ascii_case("offset_shift") {
                    if let Some(val_str) = parts.next() {
                        if let Some(parsed) = parse_signed_int(val_str) {
                            offset_shift = parsed;
                        }
                    }
                }
            }
            continue;
        }
        if line.starts_with('@') {
            continue;
        }
        if !enabled {
            continue;
        }

        let Some((off_tok, val_tok)) = split_first_whitespace(line) else {
            continue;
        };
        let off_clean = off_tok.trim_start_matches("0x").trim_start_matches("0X");
        let Ok(raw_off) = i64::from_str_radix(off_clean, 16) else {
            continue;
        };
        let shifted = raw_off.saturating_add(offset_shift);
        let Ok(nso_offset) = usize::try_from(shifted) else {
            continue;
        };

        let val_trimmed = val_tok.trim();
        let bytes = if let Some(quoted) = val_trimmed.strip_prefix('"') {
            let inner = quoted.strip_suffix('"').unwrap_or(quoted);
            let mut b = inner.as_bytes().to_vec();
            b.push(0);
            b
        } else {
            let Some(b) = parse_hex_bytes(val_trimmed) else {
                continue;
            };
            b
        };
        if !bytes.is_empty() {
            records.push(PchtxtRecord { nso_offset, bytes });
        }
    }

    if nso_build_id.is_empty() {
        return None;
    }
    Some(PchtxtPatch {
        nso_build_id,
        records,
    })
}

/// Applies one parsed [`PchtxtPatch`] to matching NSO modules inside `program`,
/// returning the number of patch records written.
pub fn apply_pchtxt_to_program(program: &mut ProgramImage, patch: &PchtxtPatch) -> usize {
    let Some(module) = program.find_module_by_build_id(&patch.nso_build_id) else {
        return 0;
    };
    let mod_offset = module.offset;
    let mod_end = mod_offset.saturating_add(module.size);
    let mut applied = 0usize;
    for rec in &patch.records {
        // IPSwitch/Atmosphere `.pchtxt` offsets are NSO-file offsets (header = 0x100).
        let Some(rel_off) = rec.nso_offset.checked_sub(0x100) else {
            continue;
        };
        let dst_start = mod_offset.saturating_add(rel_off);
        let dst_end = dst_start.saturating_add(rec.bytes.len());
        if dst_end <= mod_end && dst_end <= program.bytes.len() {
            program.bytes[dst_start..dst_end].copy_from_slice(&rec.bytes);
            applied += 1;
        }
    }
    applied
}

/// Discovers and applies all `.pchtxt` files found inside enabled `mod_dirs`
/// (scanning `<mod>/`, `<mod>/exefs/`, `<mod>/exefs_patches/`) as well as any
/// optional global `exefs_patches` directory (`<dir>/*/*.pchtxt`).
///
/// Returns the total number of `.pchtxt` records applied to `program`.
pub fn apply_pchtxt_mod_patches(
    program: &mut ProgramImage,
    mod_dirs: &[PathBuf],
    extra_exefs_patches_dir: Option<&Path>,
) -> usize {
    let mut candidates = Vec::new();
    for mod_dir in mod_dirs {
        collect_pchtxt_in_dir(mod_dir, &mut candidates);
        for sub in ["exefs", "exefs_patches"] {
            collect_pchtxt_in_dir(&mod_dir.join(sub), &mut candidates);
        }
    }
    if let Some(global_dir) = extra_exefs_patches_dir {
        if let Ok(read_dir) = std::fs::read_dir(global_dir) {
            for entry in read_dir.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    collect_pchtxt_in_dir(&p, &mut candidates);
                } else if is_pchtxt(&p) {
                    candidates.push(p);
                }
            }
        }
    }
    candidates.sort();
    candidates.dedup();

    let mut applied = 0usize;
    for path in candidates {
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        let Some(patch) = parse_pchtxt(&text) else {
            continue;
        };
        let count = apply_pchtxt_to_program(program, &patch);
        if count > 0 {
            tracing::info!(
                path = %path.display(),
                nsobid = %patch.nso_build_id,
                records = count,
                "applied ExeFS .pchtxt patch"
            );
            applied += count;
        }
    }
    applied
}

fn collect_pchtxt_in_dir(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if is_pchtxt(&path) {
            out.push(path);
        }
    }
}

fn is_pchtxt(path: &Path) -> bool {
    path.is_file()
        && path
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("pchtxt"))
}

fn strip_comment(line: &str) -> &str {
    // Preserve `//` inside quoted ASCII strings.
    let mut in_quotes = false;
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'"' {
            in_quotes = !in_quotes;
        } else if !in_quotes && i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            return &line[..i];
        }
        i += 1;
    }
    line
}

fn strip_ascii_prefix_ignore_case<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    // `get` rather than indexing: `prefix.len()` may fall inside a multi-byte
    // character of a non-ASCII line.
    if s.get(..prefix.len())
        .is_some_and(|p| p.eq_ignore_ascii_case(prefix))
    {
        s.get(prefix.len()..)
    } else {
        None
    }
}

fn split_first_whitespace(s: &str) -> Option<(&str, &str)> {
    let idx = s.find(char::is_whitespace)?;
    Some((&s[..idx], s[idx..].trim_start()))
}

fn parse_signed_int(tok: &str) -> Option<i64> {
    let t = tok.trim();
    let (neg, rest) = t
        .strip_prefix('-')
        .map_or_else(|| (false, t.strip_prefix('+').unwrap_or(t)), |r| (true, r));
    let val = if let Some(hex) = rest.strip_prefix("0x").or_else(|| rest.strip_prefix("0X")) {
        i64::from_str_radix(hex, 16).ok()?
    } else {
        rest.parse::<i64>().ok()?
    };
    if neg { val.checked_neg() } else { Some(val) }
}

fn parse_hex_bytes(s: &str) -> Option<Vec<u8>> {
    let hex: String = s.chars().filter(|c| !c.is_whitespace()).collect();
    if hex.is_empty() || hex.len() % 2 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(hex.len() / 2);
    for chunk in hex.as_bytes().chunks_exact(2) {
        let pair = std::str::from_utf8(chunk).ok()?;
        let byte = u8::from_str_radix(pair, 16).ok()?;
        out.push(byte);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::{apply_pchtxt_to_program, parse_pchtxt};
    use crate::loader::{LoadedModule, ProgramImage};

    fn dummy_program(bid: [u8; 32], offset: usize, size: usize) -> ProgramImage {
        ProgramImage {
            base: 0x0800_0000,
            entry: 0x0800_0000,
            bytes: vec![0u8; offset + size],
            segments: Vec::new(),
            loaded_modules: vec![LoadedModule {
                name: "main".to_owned(),
                build_id: bid,
                offset,
                size,
                base_addr: 0x0800_0000 + offset as u64,
            }],
            modules: 1,
            kernel_capabilities: Vec::new(),
            main_thread_stack_size: 0,
            main_thread_priority: 0,
            main_thread_core: 0,
            is_64bit: true,
            address_space_type: 3,
            title_id: 0x0100_0000_0001_0000,
            system_resource_size: 0,
            is_application: true,
        }
    }

    #[test]
    fn parses_pchtxt_directives_offset_shift_and_strings() {
        let doc = r#"
@nsobid-AABBCCDD11223344556677889900AABB

# 60 FPS + Greeting Mod
@flag offset_shift 0x100
@flag print_values

@enabled
00000010 1F2003D5 // NOP
00000020 "60FPS"

@disabled
00000010 DEADBEEF

@enabled
00000030 01020304

// Blank line above resets enabled; this must be ignored:
00000040 FFFFFFFF

@enabled
@stop
00000050 AAAAAAAA
"#;
        let patch = parse_pchtxt(doc).expect("valid pchtxt");
        assert_eq!(patch.nso_build_id, "AABBCCDD11223344556677889900AABB");
        assert_eq!(patch.records.len(), 3);
        assert_eq!(patch.records[0].nso_offset, 0x110);
        assert_eq!(patch.records[0].bytes, vec![0x1F, 0x20, 0x03, 0xD5]);
        assert_eq!(patch.records[1].nso_offset, 0x120);
        assert_eq!(patch.records[1].bytes, b"60FPS\0".to_vec());
        assert_eq!(patch.records[2].nso_offset, 0x130);
        assert_eq!(patch.records[2].bytes, vec![0x01, 0x02, 0x03, 0x04]);
    }

    #[test]
    fn non_ascii_lines_do_not_panic_and_keep_valid_records() {
        use std::fmt::Write as _;
        // Every line is checked against prefixes of several lengths, so shift
        // the multi-byte characters across all of those boundaries.
        let mut doc = String::from("中文说明：六十帧补丁\n@nsobid-AABBCCDD11223344\n");
        for pad in 0..12 {
            let pad = "a".repeat(pad);
            let _ = writeln!(doc, "{pad}中文说明中文说明");
            let _ = writeln!(doc, "{pad}Améliorée été déjà vu");
            let _ = writeln!(doc, "{pad}🎮🎮🎮🎮");
            let _ = writeln!(doc, "@{pad}é中🎮");
        }
        doc.push_str("@enabled\n中文 说明\n00000110 1F2003D5 // 注释 🎮\n🎮 DEADBEEF\n");
        doc.push_str("00000120 \"é\"\n00000130 中文\n");

        let patch = parse_pchtxt(&doc).expect("valid pchtxt");
        assert_eq!(patch.nso_build_id, "AABBCCDD11223344");
        assert_eq!(patch.records.len(), 2);
        assert_eq!(patch.records[0].nso_offset, 0x110);
        assert_eq!(patch.records[0].bytes, vec![0x1F, 0x20, 0x03, 0xD5]);
        assert_eq!(patch.records[1].nso_offset, 0x120);
        assert_eq!(patch.records[1].bytes, "é\0".as_bytes().to_vec());
    }

    #[test]
    fn strips_utf8_bom_before_and_after_build_id_directive() {
        for doc in [
            "\u{feff}@nsobid-AABBCCDD11223344\n@enabled\n00000110 1F2003D5\n",
            "@nsobid-\u{feff}AABBCCDD11223344\n@enabled\n00000110 1F2003D5\n",
            "@nsobid-AABBCCDD11223344\n\u{feff}@enabled\n\u{feff}00000110 1F2003D5\n",
            "\u{feff}# 中文说明\r\n@nsobid-AABBCCDD11223344\r\n@enabled\r\n00000110 1F2003D5\r\n",
        ] {
            let patch = parse_pchtxt(doc).expect("valid pchtxt");
            assert_eq!(patch.nso_build_id, "AABBCCDD11223344", "{doc:?}");
            assert_eq!(patch.records.len(), 1, "{doc:?}");
            assert_eq!(patch.records[0].nso_offset, 0x110);
            assert_eq!(patch.records[0].bytes, vec![0x1F, 0x20, 0x03, 0xD5]);
        }
    }

    #[test]
    fn extreme_offset_shift_does_not_overflow() {
        let doc = "@nsobid-AABB\n@flag offset_shift -0x-8000000000000000\n@enabled\n10 FF\n";
        let patch = parse_pchtxt(doc).expect("valid pchtxt");
        assert_eq!(patch.records.len(), 1);
        assert_eq!(patch.records[0].nso_offset, 0x10);
    }

    #[test]
    fn applies_pchtxt_to_matching_module_offset() {
        let mut bid = [0u8; 32];
        bid[..8].copy_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD, 0x11, 0x22, 0x33, 0x44]);
        let mut program = dummy_program(bid, 0x4000, 0x2000);

        let doc =
            "@nsobid-AABBCCDD11223344\n@flag offset_shift 0x100\n@enabled\n00000010 1F2003D5\n";
        let patch = parse_pchtxt(doc).unwrap();
        let count = apply_pchtxt_to_program(&mut program, &patch);
        assert_eq!(count, 1);
        assert_eq!(&program.bytes[0x4010..0x4014], &[0x1F, 0x20, 0x03, 0xD5]);
        // Untouched rtld prefix region stays zero.
        assert_eq!(&program.bytes[0x10..0x14], &[0, 0, 0, 0]);
    }
}
