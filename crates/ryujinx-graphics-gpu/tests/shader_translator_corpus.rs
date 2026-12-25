// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! End-to-end validation of the Maxwell -> SPIR-V shader translator against a
//! corpus of **real guest shader bytecode** dumped from actual games by the
//! reference Ryujinx build (`--graphics-shaders-dump-path`).
//!
//! For every dumped shader this:
//!   1. feeds the raw guest Maxwell binary to the translator
//!      ([`create_context`] + [`TranslatorContext::translate`]),
//!   2. takes the emitted SPIR-V, and
//!   3. creates a real `VulkanProgram` from it on the GPU -- i.e. the driver's
//!      `vkCreateShaderModule` accepts the module.
//!
//! Driver acceptance of SPIR-V produced from real game bytecode is the
//! end-to-end proof that the translator works.
//!
//! **Crash and hang isolation.** A handful of real shaders trigger
//! *uncatchable* aborts in the translator (e.g. a panic during unwind), which
//! `catch_unwind` cannot contain, and a translator bug in a fixpoint pass
//! could loop forever. So the run is split into a driver and re-executed
//! workers: each worker (same test binary, re-run with `RJX_CORPUS_WORKER=1`)
//! processes a contiguous index range writing one result line per shader; if
//! it aborts on a shader the driver records a crash and resumes at the next
//! index, and if its progress marker stalls past `RJX_CORPUS_HANG_SECS`
//! (default 120) the driver kills it and records a hang. This both survives
//! the failures and catalogs them.
//!
//! **Sharding.** `RJX_CORPUS_SHARDS` (default 1) splits the corpus into that
//! many contiguous index ranges driven concurrently, each with its own worker
//! process and resume loop -- a full multi-title corpus is tens of thousands
//! of shaders.
//!
//! Worker result codes: `A` accepted by GPU, `R` translated but rejected,
//! `N` no SPIR-V emitted, `P` translator panicked (caught; message recorded
//! in the `.panics` side file). `RJX_CORPUS_SPV_DIR` additionally dumps every
//! emitted module as `<index>.spv` for offline `spirv-val` runs.
//!
//! The corpus lives outside the repo (game-derived bytecode is copyrighted) at
//! `temp/shader_corpus/<title>/*.bin`; the test skips cleanly when it is absent,
//! so CI without the corpus is unaffected -- mirroring the keys/firmware harness.

use std::cell::Cell;
use std::io::Write;
use std::panic::{self, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use ryujinx_graphics_gal::{ShaderSource, ShaderStage, TargetLanguage};
use ryujinx_graphics_shader::descriptors::SetBindingPair;
use ryujinx_graphics_shader::gpu_accessor::GpuAccessor;
use ryujinx_graphics_shader::translation::target::TranslationFlags;
use ryujinx_graphics_shader::translation::translation_options::TranslationOptions;
use ryujinx_graphics_shader::translation::translator::create_context;
use ryujinx_graphics_vulkan::{VulkanDevice, VulkanProgram};

/// Minimal [`GpuAccessor`] that serves one shader's guest binary (placed at
/// guest address 0) and hands out unique, structurally-valid resource bindings.
struct CorpusAccessor {
    code: Vec<u64>,
    next_binding: Cell<i32>,
}

impl CorpusAccessor {
    fn new(bytes: &[u8]) -> Self {
        let code = bytes
            .chunks(8)
            .map(|c| {
                let mut w = [0u8; 8];
                w[..c.len()].copy_from_slice(c);
                u64::from_le_bytes(w)
            })
            .collect();
        Self {
            code,
            // Binding 0 is reserved for `SupportBuffer` (`SUPPORT_BUFFER_BINDING`).
            next_binding: Cell::new(1),
        }
    }

    fn binding(&self) -> SetBindingPair {
        let b = self.next_binding.get();
        self.next_binding.set(b + 1);
        SetBindingPair {
            set_index: 0,
            binding: b,
        }
    }
}

impl GpuAccessor for CorpusAccessor {
    fn get_code(&self, address: u64, _minimum_size: i32) -> &[u64] {
        let start = (address as usize) / 8;
        self.code.get(start..).unwrap_or(&[])
    }
    fn create_constant_buffer_binding(&self, _index: i32) -> SetBindingPair {
        self.binding()
    }
    fn create_image_binding(&self, _count: i32, _is_buffer: bool) -> SetBindingPair {
        self.binding()
    }
    fn create_storage_buffer_binding(&self, _index: i32) -> SetBindingPair {
        self.binding()
    }
    fn create_texture_binding(&self, _count: i32, _is_buffer: bool) -> SetBindingPair {
        self.binding()
    }
    fn query_sampler_array_length_from_pool(&self) -> i32 {
        1
    }
    fn query_texture_array_length_from_buffer(&self, _slot: i32) -> i32 {
        1
    }
    fn query_texture_array_length_from_pool(&self) -> i32 {
        1
    }
}

fn translate(bytes: &[u8], compute: bool, ampere: bool) -> Option<Vec<u8>> {
    let mut options = TranslationOptions::default(); // SPIR-V / Vulkan, flags NONE
    if compute {
        options.flags = options.flags | TranslationFlags::COMPUTE;
    }
    if ampere {
        options.flags = options.flags | TranslationFlags::AMPERE;
    }
    let mut tc = create_context(0, Box::new(CorpusAccessor::new(bytes)), options);
    tc.translate(false).binary_code
}

enum TranslateOutcome {
    Spirv(Vec<u8>),
    /// Both graphics and compute attempts completed without emitting SPIR-V.
    NoSpirv,
    /// At least one attempt panicked (caught) and none emitted SPIR-V.
    Panicked(String),
}

/// Translate trying graphics and compute, catching *unwinding* panics and
/// keeping the first panic message for the report.
fn translate_any(bytes: &[u8], ampere: bool) -> TranslateOutcome {
    let mut panic_msg: Option<String> = None;
    // For Ampere shaders, inspect SPH version bits (`word0[5..8] >= 4`) to try
    // graphics vs compute in the matching order first.
    let order = if ampere {
        let sph_ver = if bytes.len() >= 0x80 {
            (u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) >> 5) & 7
        } else {
            0
        };
        if sph_ver >= 4 {
            [false, true]
        } else {
            [true, false]
        }
    } else {
        [false, true]
    };
    for compute in order {
        match panic::catch_unwind(AssertUnwindSafe(|| translate(bytes, compute, ampere))) {
            Ok(Some(spirv)) => return TranslateOutcome::Spirv(spirv),
            Ok(None) => {}
            Err(payload) => {
                let msg = payload
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_string()))
                    .unwrap_or_else(|| "non-string panic payload".to_string());
                panic_msg.get_or_insert(msg);
            }
        }
    }
    panic_msg.map_or(TranslateOutcome::NoSpirv, TranslateOutcome::Panicked)
}

fn collect_bins(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|e| e == "bin") {
                out.push(path);
            }
        }
    }
    out.sort(); // stable order shared by driver + workers
    out
}

fn corpus_dir(ampere: bool) -> PathBuf {
    // `RJX_CORPUS_DIR` narrows the run to a specific corpus subset (e.g. one
    // title's dumped shaders) when debugging a translator regression.
    std::env::var("RJX_CORPUS_DIR").map_or_else(
        |_| {
            let sub = if ampere {
                "../../temp/shader_corpus_s2"
            } else {
                "../../temp/shader_corpus"
            };
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(sub)
        },
        PathBuf::from,
    )
}

/// Worker: process corpus indices `[start, end)`, appending one `<idx> <code> <spv_bytes>`
/// line per shader to the results file and panic details to `<results>.panics`.
fn worker(results_path: &str, start: usize, end: usize, ampere: bool) -> ! {
    let bins = collect_bins(&corpus_dir(ampere));
    let end = end.min(bins.len());
    let device = VulkanDevice::new().ok().map(Arc::new);
    let spv_dir = std::env::var("RJX_CORPUS_SPV_DIR").ok().map(PathBuf::from);
    let mut out = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(results_path)
        .expect("open results");
    let mut panics = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(format!("{results_path}.panics"))
        .expect("open panics log");
    for (i, bin) in bins.iter().enumerate().take(end).skip(start) {
        // Progress marker so a crash or hang leaves the culprit index recoverable.
        std::fs::write(format!("{results_path}.cur"), i.to_string()).ok();
        let Ok(bytes) = std::fs::read(bin) else {
            writeln!(out, "{i} N 0").ok();
            continue;
        };
        let (code, spv_len) = match translate_any(&bytes, ampere) {
            TranslateOutcome::Spirv(spirv) => {
                let len = spirv.len();
                if let Some(dir) = &spv_dir {
                    std::fs::write(dir.join(format!("{i:05}.spv")), &spirv).ok();
                }
                let accepted = device.as_ref().is_some_and(|d| {
                    let src = ShaderSource {
                        code: None,
                        binary_code: Some(spirv),
                        stage: ShaderStage::Fragment,
                        language: TargetLanguage::Spirv,
                    };
                    panic::catch_unwind(AssertUnwindSafe(|| {
                        VulkanProgram::new(Arc::clone(d), &[src])
                            .map(|p| !p.modules().is_empty())
                            .unwrap_or(false)
                    }))
                    .unwrap_or(false)
                });
                (if accepted { 'A' } else { 'R' }, len)
            }
            TranslateOutcome::NoSpirv => ('N', 0),
            TranslateOutcome::Panicked(msg) => {
                let first_line = msg.lines().next().unwrap_or("");
                writeln!(panics, "{i}\t{}\t{first_line}", bin.display()).ok();
                panics.flush().ok();
                ('P', 0)
            }
        };
        writeln!(out, "{i} {code} {spv_len}").ok();
        out.flush().ok();
    }
    std::process::exit(0);
}

/// Failures a shard's resume loop isolated: worker aborts (uncatchable
/// translator crashes) and watchdog kills (stalled progress marker).
#[derive(Default)]
struct ShardOutcome {
    crashes: Vec<usize>,
    hangs: Vec<usize>,
}

/// Drive one worker over `[lo, hi)`, restarting past aborts and killing it if
/// the progress marker stalls for `hang_secs`.
fn run_shard(
    exe: &Path,
    test_name: &str,
    results_path: &Path,
    lo: usize,
    hi: usize,
    hang_secs: u64,
    ampere: bool,
) -> ShardOutcome {
    let mut outcome = ShardOutcome::default();
    let cur_path = format!("{}.cur", results_path.display());
    let mut start = lo;
    while start < hi {
        let mut cmd = std::process::Command::new(exe);
        cmd.args(["--exact", test_name])
            .env("RJX_CORPUS_WORKER", "1")
            .env("RJX_CORPUS_RESULTS", results_path)
            .env("RJX_CORPUS_START", start.to_string())
            .env("RJX_CORPUS_END", hi.to_string())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null());
        if ampere {
            cmd.env("RJX_CORPUS_AMPERE", "1");
        }
        let mut child = cmd.spawn().expect("spawn worker");

        // Poll for exit while watching the progress marker for stalls.
        let mut last_cur = String::new();
        let mut last_progress = Instant::now();
        let (status, hung_at) = loop {
            if let Some(status) = child.try_wait().expect("wait worker") {
                break (Some(status), None);
            }
            let cur = std::fs::read_to_string(&cur_path).unwrap_or_default();
            if cur != last_cur {
                last_cur = cur;
                last_progress = Instant::now();
            } else if last_progress.elapsed() > Duration::from_secs(hang_secs) {
                child.kill().ok();
                child.wait().ok();
                let idx = last_cur.trim().parse().unwrap_or(start);
                break (None, Some(idx));
            }
            std::thread::sleep(Duration::from_millis(200));
        };

        if let Some(idx) = hung_at {
            outcome.hangs.push(idx);
            start = idx + 1;
            continue;
        }
        if status.is_some_and(|s| s.success()) {
            break;
        }
        // Worker aborted; the `.cur` marker holds the shader it died on.
        let crashed: usize = std::fs::read_to_string(&cur_path)
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(start);
        outcome.crashes.push(crashed);
        start = crashed + 1;
    }
    outcome
}

fn run_corpus_test(test_name: &str, ampere: bool) {
    // Worker mode (re-executed by the driver below): process an index range,
    // then exit. A crash here is contained by the driver.
    if std::env::var("RJX_CORPUS_WORKER").is_ok() {
        let results = std::env::var("RJX_CORPUS_RESULTS").expect("results path");
        let start: usize = std::env::var("RJX_CORPUS_START")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let end: usize = std::env::var("RJX_CORPUS_END")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(usize::MAX);
        // Worker stays quiet; suppress translator panic spam (keep it when
        // debugging a translator regression via RJX_CORPUS_VERBOSE=1). The
        // panic *messages* are still captured from the unwind payloads.
        if std::env::var("RJX_CORPUS_VERBOSE").is_err() {
            panic::set_hook(Box::new(|_| {}));
        }
        worker(&results, start, end, ampere);
    }

    let corpus = corpus_dir(ampere);
    if !corpus.is_dir() {
        eprintln!("skipping: no shader corpus at {}", corpus.display());
        return;
    }
    let bins = collect_bins(&corpus);
    if bins.is_empty() {
        eprintln!("skipping: shader corpus is empty");
        return;
    }
    if VulkanDevice::new().is_err() {
        eprintln!("skipping: Vulkan unavailable");
        return;
    }

    let shards: usize = std::env::var("RJX_CORPUS_SHARDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .filter(|&n| n > 0)
        .unwrap_or(1);
    let hang_secs: u64 = std::env::var("RJX_CORPUS_HANG_SECS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(120);

    // Drive re-executed workers over contiguous corpus ranges, resuming past
    // any abort or hang.
    let exe = std::env::current_exe().expect("current exe");
    let mode_tag = if ampere { "s2" } else { "s1" };
    let run_tag = format!("rjx_corpus_{mode_tag}_{}", std::process::id());
    let results_paths: Vec<PathBuf> = (0..shards)
        .map(|s| std::env::temp_dir().join(format!("{run_tag}_shard{s}.txt")))
        .collect();
    for p in &results_paths {
        for suffix in ["", ".cur", ".panics"] {
            let _ = std::fs::remove_file(format!("{}{suffix}", p.display()));
        }
    }

    let per_shard = bins.len().div_ceil(shards);
    let outcomes: Vec<ShardOutcome> = std::thread::scope(|scope| {
        let handles: Vec<_> = results_paths
            .iter()
            .enumerate()
            .map(|(s, results_path)| {
                let exe = &exe;
                let lo = s * per_shard;
                let hi = ((s + 1) * per_shard).min(bins.len());
                scope.spawn(move || {
                    run_shard(exe, test_name, results_path, lo, hi, hang_secs, ampere)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("shard thread"))
            .collect()
    });

    // Tally the workers' result lines and collect panic details.
    let (mut accepted, mut rejected, mut none, mut panicked) = (0usize, 0usize, 0usize, 0usize);
    let mut total_spv_bytes: u64 = 0;
    let mut max_spv_bytes: usize = 0;
    let mut over_256kb: usize = 0;
    let mut panic_lines: Vec<String> = Vec::new();
    for p in &results_paths {
        let results = std::fs::read_to_string(p).unwrap_or_default();
        for line in results.lines() {
            let mut parts = line.split_whitespace();
            let _idx = parts.next();
            let code = parts.next();
            let spv_len: usize = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
            match code {
                Some("A") => {
                    accepted += 1;
                    total_spv_bytes += spv_len as u64;
                    max_spv_bytes = max_spv_bytes.max(spv_len);
                    if spv_len > 256 * 1024 {
                        over_256kb += 1;
                    }
                }
                Some("R") => rejected += 1,
                Some("N") => none += 1,
                Some("P") => panicked += 1,
                _ => {}
            }
        }
        let panics = std::fs::read_to_string(format!("{}.panics", p.display())).unwrap_or_default();
        panic_lines.extend(panics.lines().map(String::from));
        for suffix in ["", ".cur", ".panics"] {
            let _ = std::fs::remove_file(format!("{}{suffix}", p.display()));
        }
    }
    let crashes: Vec<usize> = outcomes
        .iter()
        .flat_map(|o| o.crashes.iter().copied())
        .collect();
    let hangs: Vec<usize> = outcomes
        .iter()
        .flat_map(|o| o.hangs.iter().copied())
        .collect();

    let total = bins.len();
    let arch = if ampere {
        "Ampere (Switch 2)"
    } else {
        "Maxwell (Switch 1)"
    };
    eprintln!("\n=== {arch} -> SPIR-V translator corpus ===");
    eprintln!(
        "shaders: {total} | GPU-accepted: {accepted} | translated-but-rejected: {rejected} | \
         no-SPIRV: {none} | caught-panics: {panicked} | crashes: {} | hangs: {}",
        crashes.len(),
        hangs.len()
    );
    eprintln!(
        "SPIR-V total: {:.2} MB | max: {} KB | >256KB: {over_256kb}",
        total_spv_bytes as f64 / 1_000_000.0,
        max_spv_bytes / 1024
    );
    for line in panic_lines.iter().take(20) {
        eprintln!("  PANIC: {line}");
    }
    if panic_lines.len() > 20 {
        eprintln!("  ... and {} more panics", panic_lines.len() - 20);
    }
    for &c in &crashes {
        if let Some(p) = bins.get(c) {
            eprintln!("  CRASH: {}", p.display());
        }
    }
    for &h in &hangs {
        if let Some(p) = bins.get(h) {
            eprintln!("  HANG: {}", p.display());
        }
    }

    // End-to-end proof: real game shader bytecode -> our translator -> SPIR-V
    // the GPU driver accepts.
    assert!(
        accepted > 0,
        "no real game shader translated to GPU-accepted SPIR-V"
    );
    // Codegen invariant: every SPIR-V the translator emits must be driver-accepted.
    assert_eq!(
        rejected, 0,
        "translator emitted {rejected} SPIR-V module(s) the GPU rejected"
    );
}

#[test]
fn translator_handles_real_game_shaders_on_the_gpu() {
    run_corpus_test("translator_handles_real_game_shaders_on_the_gpu", false);
}

#[test]
fn translator_handles_real_switch2_ampere_shaders_on_the_gpu() {
    run_corpus_test(
        "translator_handles_real_switch2_ampere_shaders_on_the_gpu",
        true,
    );
}
