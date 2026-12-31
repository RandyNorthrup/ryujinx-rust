// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Offline Maxwell/Turing shader translation and inspection CLI.
//!
//! Port of C# `Ryujinx.ShaderTools`. Translates raw Maxwell GPU shader binaries
//! into GLSL or SPIR-V using [`ryujinx_graphics_shader`], prints shader
//! metadata/binding layouts, and supports batch verification over shader
//! corpora.

#![deny(warnings)]
#![deny(clippy::all)]
#![deny(clippy::pedantic)]
#![deny(clippy::nursery)]
#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
#![deny(unsafe_code)]

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI32, Ordering};

use anyhow::{Context, Result};
use clap::{Parser, ValueEnum};
use ryujinx_graphics_shader::descriptors::SetBindingPair;
use ryujinx_graphics_shader::gpu_accessor::GpuAccessor;
use ryujinx_graphics_shader::program::ShaderProgram;
use ryujinx_graphics_shader::translation::target::{TargetApi, TargetLanguage, TranslationFlags};
use ryujinx_graphics_shader::translation::translation_options::TranslationOptions;
use ryujinx_graphics_shader::translation::translator;

/// Target output language for translated shaders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum CliTargetLanguage {
    /// GLSL text output.
    Glsl,
    /// SPIR-V binary output.
    Spirv,
}

impl CliTargetLanguage {
    const fn to_shader(self) -> TargetLanguage {
        match self {
            Self::Glsl => TargetLanguage::Glsl,
            Self::Spirv => TargetLanguage::Spirv,
        }
    }
}

/// Target graphics API for translated shaders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum CliTargetApi {
    /// OpenGL (`gl_VertexID`, etc.).
    Opengl,
    /// Vulkan (`gl_VertexIndex`, descriptor sets).
    Vulkan,
}

impl CliTargetApi {
    const fn to_shader(self) -> TargetApi {
        match self {
            Self::Opengl => TargetApi::OpenGl,
            Self::Vulkan => TargetApi::Vulkan,
        }
    }
}

/// `SwitchEmu` offline Maxwell/Ampere shader compiler & inspector.
#[derive(Debug, Parser)]
#[command(
    name = "switchemu-shader-tools",
    version,
    about = "SwitchEmu offline Maxwell/Ampere shader translator"
)]
#[allow(clippy::struct_excessive_bools)]
struct Cli {
    /// Binary Maxwell shader input path (file or directory when `--batch` is set).
    input: PathBuf,

    /// Optional output file path (defaults to stdout for single-file mode).
    output: Option<PathBuf>,

    /// Indicate that the shader is a compute shader (no 0x50 graphics header).
    #[arg(long)]
    compute: bool,

    /// Translate a vertex shader as a compute shader.
    #[arg(long)]
    vertex_as_compute: bool,

    /// Decode input binary as Switch 2 Ampere (`SM_86`) 128-bit SASS instructions.
    #[arg(long)]
    ampere: bool,

    /// Emulate Vulkan host capabilities (`BDA=true`, `FP16=true`, `FP64=false`, `non_uniform=true`, `cb_use=0x3FFFF`).
    #[arg(long)]
    vulkan_caps: bool,

    /// Target output shading language (`glsl` or `spirv`).
    #[arg(long, value_enum, default_value_t = CliTargetLanguage::Glsl)]
    target_language: CliTargetLanguage,

    /// Target graphics API (`opengl` or `vulkan`).
    #[arg(long, value_enum, default_value_t = CliTargetApi::Vulkan)]
    target_api: CliTargetApi,

    /// Print shader metadata (stage, CB/SB/texture/image descriptors) to stderr.
    #[arg(long)]
    info: bool,

    /// Recursively translate all `.bin` / `.shbin` files under `input` and report stats.
    #[arg(long)]
    batch: bool,
}

/// Minimal [`GpuAccessor`] over an in-memory Maxwell shader binary, matching
/// upstream `Ryujinx.ShaderTools.Program.GpuAccessor`.
struct BinaryGpuAccessor {
    words: Vec<u64>,
    textures_count: AtomicI32,
    images_count: AtomicI32,
    vulkan_caps: bool,
}

impl BinaryGpuAccessor {
    const DEFAULT_ARRAY_LENGTH: i32 = 32;

    fn from_bytes(bytes: &[u8], vulkan_caps: bool) -> Self {
        let mut words = Vec::with_capacity(bytes.len().div_ceil(8));
        let mut iter = bytes.chunks_exact(8);
        for chunk in &mut iter {
            let arr: [u8; 8] = chunk.try_into().unwrap_or([0; 8]);
            words.push(u64::from_le_bytes(arr));
        }
        if !iter.remainder().is_empty() {
            let mut tail = [0u8; 8];
            tail[..iter.remainder().len()].copy_from_slice(iter.remainder());
            words.push(u64::from_le_bytes(tail));
        }
        Self {
            words,
            textures_count: AtomicI32::new(0),
            images_count: AtomicI32::new(0),
            vulkan_caps,
        }
    }
}

impl GpuAccessor for BinaryGpuAccessor {
    fn get_code(&self, address: u64, _minimum_size: i32) -> &[u64] {
        let word_offset = usize::try_from(address / 8).unwrap_or(self.words.len());
        self.words.get(word_offset..).unwrap_or(&[])
    }

    fn create_constant_buffer_binding(&self, index: i32) -> SetBindingPair {
        SetBindingPair::new(0, index + 1)
    }

    fn create_storage_buffer_binding(&self, index: i32) -> SetBindingPair {
        SetBindingPair::new(1, index)
    }

    fn create_texture_binding(&self, count: i32, _is_buffer: bool) -> SetBindingPair {
        let binding = self.textures_count.fetch_add(count, Ordering::Relaxed);
        SetBindingPair::new(2, binding)
    }

    fn create_image_binding(&self, count: i32, _is_buffer: bool) -> SetBindingPair {
        let binding = self.images_count.fetch_add(count, Ordering::Relaxed);
        SetBindingPair::new(3, binding)
    }

    fn query_sampler_array_length_from_pool(&self) -> i32 {
        Self::DEFAULT_ARRAY_LENGTH
    }

    fn query_texture_array_length_from_buffer(&self, _slot: i32) -> i32 {
        Self::DEFAULT_ARRAY_LENGTH
    }

    fn query_texture_array_length_from_pool(&self) -> i32 {
        Self::DEFAULT_ARRAY_LENGTH
    }

    fn query_constant_buffer_use(&self) -> u32 {
        if self.vulkan_caps { 0x3_FFFF } else { 0 }
    }

    fn query_host_supports_buffer_device_address(&self) -> bool {
        self.vulkan_caps
    }

    fn query_host_supports_shader_float16(&self) -> bool {
        self.vulkan_caps
    }

    fn query_host_supports_demote_to_helper_invocation(&self) -> bool {
        self.vulkan_caps
    }

    fn query_host_supports_subgroup_quad(&self) -> bool {
        self.vulkan_caps
    }

    fn query_host_supports_shader_float64(&self) -> bool {
        !self.vulkan_caps
    }

    fn query_host_supports_shader_non_uniform_indexing(&self) -> bool {
        self.vulkan_caps
    }
}

/// Translates a raw Maxwell shader binary with the supplied options.
#[allow(clippy::fn_params_excessive_bools)]
fn translate_bytes(
    data: &[u8],
    compute: bool,
    vertex_as_compute: bool,
    ampere: bool,
    vulkan_caps: bool,
    language: TargetLanguage,
    api: TargetApi,
) -> (ShaderProgram, i32) {
    let mut flags = TranslationFlags::DEBUG_MODE;
    if compute {
        flags = flags | TranslationFlags::COMPUTE;
    }
    if ampere {
        flags = flags | TranslationFlags::AMPERE;
    }
    let options = TranslationOptions {
        target_language: language,
        target_api: api,
        flags,
    };
    let mut ctx = translator::create_context(
        0,
        Box::new(BinaryGpuAccessor::from_bytes(data, vulkan_caps)),
        options,
    );
    let size = ctx.size();
    let program = ctx.translate(vertex_as_compute);
    (program, size)
}

fn run_batch(dir: &Path, cli: &Cli) {
    let mut files = Vec::new();
    collect_shader_files(dir, &mut files);
    files.sort();
    let mut ok = 0usize;
    let mut failed = 0usize;
    for file in &files {
        let Ok(bytes) = std::fs::read(file) else {
            failed += 1;
            continue;
        };
        if bytes.len() < 0x58 && !cli.compute {
            failed += 1;
            continue;
        }
        let result = std::panic::catch_unwind(|| {
            translate_bytes(
                &bytes,
                cli.compute,
                cli.vertex_as_compute,
                cli.ampere,
                cli.vulkan_caps,
                cli.target_language.to_shader(),
                cli.target_api.to_shader(),
            )
        });
        match result {
            Ok((program, _))
                if program.code.as_ref().is_some_and(|c| !c.is_empty())
                    || program.binary_code.as_ref().is_some_and(|b| b.len() >= 20) =>
            {
                ok += 1;
            }
            _ => failed += 1,
        }
    }
    println!(
        "Batch translated {}/{} shaders ({} failed) from {}",
        ok,
        files.len(),
        failed,
        dir.display()
    );
}

fn collect_shader_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_shader_files(&path, out);
        } else if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("bin") || ext.eq_ignore_ascii_case("shbin"))
        {
            out.push(path);
        }
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    if cli.batch || cli.input.is_dir() {
        run_batch(&cli.input, &cli);
        return Ok(());
    }

    let data = std::fs::read(&cli.input)
        .with_context(|| format!("read shader binary {}", cli.input.display()))?;
    let (program, decoded_size) = translate_bytes(
        &data,
        cli.compute,
        cli.vertex_as_compute,
        cli.ampere,
        cli.vulkan_caps,
        cli.target_language.to_shader(),
        cli.target_api.to_shader(),
    );

    if cli.info {
        eprintln!(
            "stage={:?} decoded_bytes={} cbuffers={} sbuffers={} textures={} images={}",
            program.info.stage,
            decoded_size,
            program.info.c_buffers.len(),
            program.info.s_buffers.len(),
            program.info.textures.len(),
            program.info.images.len(),
        );
    }

    if let Some(ref out_path) = cli.output {
        if let Some(ref bin) = program.binary_code {
            std::fs::write(out_path, bin)
                .with_context(|| format!("write SPIR-V {}", out_path.display()))?;
        } else if let Some(ref code) = program.code {
            std::fs::write(out_path, code)
                .with_context(|| format!("write GLSL {}", out_path.display()))?;
        }
    } else if let Some(ref bin) = program.binary_code {
        std::io::stdout().write_all(bin)?;
    } else if let Some(ref code) = program.code {
        println!("{code}");
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::translate_bytes;
    use ryujinx_graphics_shader::enums::{TargetApi, TargetLanguage};

    /// Builds a minimal valid Maxwell compute shader (`EXIT` after a `SCHI`
    /// scheduling header word).
    fn minimal_compute_shader() -> Vec<u8> {
        let mut bytes = Vec::new();
        // Maxwell scheduling word (word 0 of each 4-word bundle) + 3 instructions:
        // EXIT = 0xE300_0000_0007_000F
        let schi: u64 = 0x0000_0000_0000_0000;
        let exit: u64 = 0xE300_0000_0007_000F;
        let nop: u64 = 0x50B0_0000_0000_000F;
        for word in [schi, exit, nop, nop] {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn translates_compute_shader_to_glsl_and_spirv() {
        let bin = minimal_compute_shader();
        let (glsl_prog, _) = translate_bytes(
            &bin,
            true,
            false,
            false,
            false,
            TargetLanguage::Glsl,
            TargetApi::OpenGl,
        );
        let code = glsl_prog.code.expect("GLSL output");
        assert!(code.contains("void main()"), "expected GLSL main(): {code}");

        let (spv_prog, _) = translate_bytes(
            &bin,
            true,
            false,
            false,
            true,
            TargetLanguage::Spirv,
            TargetApi::Vulkan,
        );
        let spv = spv_prog.binary_code.expect("SPIR-V output");
        assert!(spv.len() >= 20, "valid SPIR-V header");
        assert_eq!(&spv[0..4], &0x0723_0203_u32.to_le_bytes(), "SPIR-V magic");
    }
}
