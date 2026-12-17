// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Diagnostic: translate a single dumped guest Maxwell shader to SPIR-V,
//! letting any translator panic print (with `RUST_BACKTRACE=1`) so corpus
//! crashes can be root-caused.
//!
//! Usage: `cargo run -p ryujinx-graphics-gpu --example translate_one -- <shader.bin> [compute]`

use std::cell::Cell;

use ryujinx_graphics_shader::descriptors::SetBindingPair;
use ryujinx_graphics_shader::gpu_accessor::GpuAccessor;
use ryujinx_graphics_shader::translation::target::TranslationFlags;
use ryujinx_graphics_shader::translation::translation_options::TranslationOptions;
use ryujinx_graphics_shader::translation::translator::create_context;

struct Accessor {
    code: Vec<u64>,
    next: Cell<i32>,
}

impl Accessor {
    fn binding(&self) -> SetBindingPair {
        let b = self.next.get();
        self.next.set(b + 1);
        SetBindingPair {
            set_index: 0,
            binding: b,
        }
    }
}

impl GpuAccessor for Accessor {
    fn get_code(&self, address: u64, _minimum_size: i32) -> &[u64] {
        self.code.get((address as usize) / 8..).unwrap_or(&[])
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

fn main() {
    let path = std::env::args()
        .nth(1)
        .expect("usage: translate_one <shader.bin> [compute]");
    let compute = std::env::args().nth(2).is_some();
    let bytes = std::fs::read(&path).expect("read shader");
    let code: Vec<u64> = bytes
        .chunks(8)
        .map(|c| {
            let mut w = [0u8; 8];
            w[..c.len()].copy_from_slice(c);
            u64::from_le_bytes(w)
        })
        .collect();
    eprintln!(
        "shader: {} bytes ({} words), compute={compute}",
        bytes.len(),
        code.len()
    );

    let mut options = TranslationOptions::default();
    if compute {
        options.flags = TranslationFlags::COMPUTE;
    }
    let accessor = Accessor {
        code,
        next: Cell::new(0),
    };
    let mut tc = create_context(0, Box::new(accessor), options);
    let program = tc.translate(false);
    eprintln!(
        "translated OK: spirv = {:?} bytes",
        program.binary_code.map(|v| v.len())
    );
}
