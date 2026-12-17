// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Shader dumper — writes binary shader code to disk for debugging.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use super::ShaderDumpPaths;

/// Shader dumper that writes binary shader code to disk.
pub struct ShaderDumper {
    runtime_dir: Option<PathBuf>,
    dump_path: Option<String>,
    current_dump_index: u32,
}

impl ShaderDumper {
    /// Creates a new shader dumper.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            runtime_dir: None,
            dump_path: None,
            current_dump_index: 1,
        }
    }

    /// Current index of the shader dump binary file.
    #[must_use]
    pub const fn current_dump_index(&self) -> u32 {
        self.current_dump_index
    }

    /// Dumps shader code to disk.
    ///
    /// Returns the paths where the shader code was written, or a default
    /// (empty) `ShaderDumpPaths` when no dump path is configured.
    pub fn dump(
        &mut self,
        code: &[u8],
        compute: bool,
        dump_path: &Option<String>,
    ) -> ShaderDumpPaths {
        self.dump_path = dump_path.clone();

        let dp = match &self.dump_path {
            Some(p) if !p.trim().is_empty() => p.clone(),
            _ => return ShaderDumpPaths::default(),
        };

        let file_name = format!("Shader{:04}.bin", self.current_dump_index);

        let full_dir = self.full_dir(&dp);
        let code_dir = self.code_dir(&dp);

        let full_path = full_dir.join(&file_name);
        let code_path = code_dir.join(&file_name);

        self.current_dump_index += 1;

        let header_size: usize = if compute { 0 } else { 0x50 };
        let header_size = header_size.min(code.len());

        // Full file = header + body
        if let Ok(mut full_file) = fs::File::create(&full_path) {
            let _ = full_file.write_all(code);
        }

        // Code file = body only, aligned to 0x20
        if let Ok(mut code_file) = fs::File::create(&code_path) {
            let _ = code_file.write_all(&code[header_size..]);

            // Align to 0x20 for nvdisasm.
            let written = code.len() - header_size;
            let remainder = written % 0x20;
            if remainder != 0 {
                let padding = 0x20 - remainder;
                let zeros = vec![0u8; padding];
                let _ = code_file.write_all(&zeros);
            }
        }

        let full_str = full_path.to_string_lossy().into_owned();
        let code_str = code_path.to_string_lossy().into_owned();
        ShaderDumpPaths::new(Some(full_str), Some(code_str))
    }

    /// Returns the output directory for shader code with header.
    fn full_dir(&mut self, dump_path: &str) -> PathBuf {
        create_and_return(&self.dump_dir(dump_path).join("Full"))
    }

    /// Returns the output directory for shader code without header.
    fn code_dir(&mut self, dump_path: &str) -> PathBuf {
        create_and_return(&self.dump_dir(dump_path).join("Code"))
    }

    /// Returns the top-level dump directory, creating it on first call.
    fn dump_dir(&mut self, dump_path: &str) -> PathBuf {
        if let Some(ref dir) = self.runtime_dir {
            return dir.clone();
        }

        let base = Path::new(dump_path);
        let mut index = 1u32;
        let dir = loop {
            let candidate = base.join(format!("Dumps{index:02}"));
            if !candidate.exists() {
                let _ = fs::create_dir_all(&candidate);
                break candidate;
            }
            index += 1;
        };

        self.runtime_dir = Some(dir.clone());
        dir
    }
}

/// Creates a directory (and parents) if needed, returns the path.
fn create_and_return(dir: &Path) -> PathBuf {
    let _ = fs::create_dir_all(dir);
    dir.to_path_buf()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn temp_dir() -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "ryujinx_shader_dumper_test_{}_{}",
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn cleanup(path: &Path) {
        let _ = fs::remove_dir_all(path);
    }

    #[test]
    fn dump_no_path_returns_default() {
        let mut dumper = ShaderDumper::new();
        let result = dumper.dump(b"code", false, &None);
        assert!(!result.has_path());
        assert_eq!(dumper.current_dump_index(), 1);
    }

    #[test]
    fn dump_empty_path_returns_default() {
        let mut dumper = ShaderDumper::new();
        let result = dumper.dump(b"code", false, &Some("  ".to_string()));
        assert!(!result.has_path());
    }

    #[test]
    fn dump_compute_no_header() {
        let dir = temp_dir();
        let dump_path = Some(dir.to_string_lossy().into_owned());
        let mut dumper = ShaderDumper::new();

        let code = vec![0xAA; 64];
        let result = dumper.dump(&code, true, &dump_path);

        assert!(result.has_path());
        assert_eq!(dumper.current_dump_index(), 2);

        // Code file should contain all bytes (no header skip for compute).
        let code_path = result.code_path.as_ref().unwrap();
        let written = fs::read(code_path).unwrap();
        assert_eq!(&written[..64], &code[..]);
        // Should be aligned to 0x20 — 64 is already aligned.
        assert_eq!(written.len() % 0x20, 0);

        cleanup(&dir);
    }

    #[test]
    fn dump_graphics_strips_header() {
        let dir = temp_dir();
        let dump_path = Some(dir.to_string_lossy().into_owned());
        let mut dumper = ShaderDumper::new();

        // 0x50 header + 48 body = 128 bytes total
        let mut code = vec![0u8; 128];
        for (i, b) in code.iter_mut().enumerate() {
            *b = i as u8;
        }
        let result = dumper.dump(&code, false, &dump_path);

        // Full file = all 128 bytes.
        let full = fs::read(result.full_path.as_ref().unwrap()).unwrap();
        assert_eq!(full.len(), 128);

        // Code file = body only (48 bytes) + padding to 0x20.
        let code_file = fs::read(result.code_path.as_ref().unwrap()).unwrap();
        assert_eq!(&code_file[..48], &code[0x50..]);
        assert_eq!(code_file.len() % 0x20, 0);

        cleanup(&dir);
    }

    #[test]
    fn sequential_dumps_increment_index() {
        let dir = temp_dir();
        let dump_path = Some(dir.to_string_lossy().into_owned());
        let mut dumper = ShaderDumper::new();

        dumper.dump(b"aaa", true, &dump_path);
        dumper.dump(b"bbb", true, &dump_path);
        assert_eq!(dumper.current_dump_index(), 3);

        cleanup(&dir);
    }
}
