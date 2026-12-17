// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Real Criterion benchmarks for `ryujinx-graphics-shader` Maxwell -> GLSL and
//! Maxwell -> SPIR-V translation.
//!
//! Run with: `cargo bench --bench shader_compile`

use std::sync::atomic::{AtomicI32, Ordering};

use criterion::{Criterion, black_box, criterion_group, criterion_main};
use ryujinx_graphics_shader::descriptors::SetBindingPair;
use ryujinx_graphics_shader::enums::{TargetApi, TargetLanguage};
use ryujinx_graphics_shader::gpu_accessor::GpuAccessor;
use ryujinx_graphics_shader::translation::target::TranslationFlags;
use ryujinx_graphics_shader::translation::translation_options::TranslationOptions;
use ryujinx_graphics_shader::translation::translator;

/// Minimal valid Maxwell compute shader bundle (`SCHI`, `IADD32I`, `EXIT`, `NOP`).
const MAXWELL_COMPUTE_WORDS: [u64; 4] = [
    0x0000_0000_0000_0000, // SCHI
    0x1C00_0000_0017_0000, // IADD32I R0, R0, #1
    0xE300_0000_0007_000F, // EXIT
    0x50B0_0000_0000_000F, // NOP
];

struct BenchGpuAccessor {
    tex: AtomicI32,
    img: AtomicI32,
}

impl BenchGpuAccessor {
    const fn new() -> Self {
        Self {
            tex: AtomicI32::new(0),
            img: AtomicI32::new(0),
        }
    }
}

impl GpuAccessor for BenchGpuAccessor {
    fn get_code(&self, address: u64, _minimum_size: i32) -> &[u64] {
        let word_offset = usize::try_from(address / 8).unwrap_or(MAXWELL_COMPUTE_WORDS.len());
        MAXWELL_COMPUTE_WORDS.get(word_offset..).unwrap_or(&[])
    }

    fn create_constant_buffer_binding(&self, index: i32) -> SetBindingPair {
        SetBindingPair::new(0, index + 1)
    }

    fn create_storage_buffer_binding(&self, index: i32) -> SetBindingPair {
        SetBindingPair::new(1, index)
    }

    fn create_texture_binding(&self, count: i32, _is_buffer: bool) -> SetBindingPair {
        SetBindingPair::new(2, self.tex.fetch_add(count, Ordering::Relaxed))
    }

    fn create_image_binding(&self, count: i32, _is_buffer: bool) -> SetBindingPair {
        SetBindingPair::new(3, self.img.fetch_add(count, Ordering::Relaxed))
    }

    fn query_sampler_array_length_from_pool(&self) -> i32 {
        32
    }

    fn query_texture_array_length_from_buffer(&self, _slot: i32) -> i32 {
        32
    }

    fn query_texture_array_length_from_pool(&self) -> i32 {
        32
    }
}

fn bench_maxwell_to_glsl(c: &mut Criterion) {
    let options = TranslationOptions {
        target_language: TargetLanguage::Glsl,
        target_api: TargetApi::OpenGl,
        flags: TranslationFlags::COMPUTE,
    };
    c.bench_function("shader_compile/maxwell_compute_to_glsl", |b| {
        b.iter(|| {
            let mut ctx = translator::create_context(0, Box::new(BenchGpuAccessor::new()), options);
            let prog = ctx.translate(false);
            black_box(prog.code.map_or(0, |s| s.len()))
        });
    });
}

fn bench_maxwell_to_spirv(c: &mut Criterion) {
    let options = TranslationOptions {
        target_language: TargetLanguage::Spirv,
        target_api: TargetApi::Vulkan,
        flags: TranslationFlags::COMPUTE,
    };
    c.bench_function("shader_compile/maxwell_compute_to_spirv", |b| {
        b.iter(|| {
            let mut ctx = translator::create_context(0, Box::new(BenchGpuAccessor::new()), options);
            let prog = ctx.translate(false);
            black_box(prog.binary_code.map_or(0, |b| b.len()))
        });
    });
}

criterion_group!(benches, bench_maxwell_to_glsl, bench_maxwell_to_spirv);
criterion_main!(benches);
