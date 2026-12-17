// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Real Criterion benchmarks for `armeilleure` AArch64 decoding, JIT
//! compilation, and native execution.
//!
//! Run with: `cargo bench --bench cpu_jit`

use armeilleure::decoders::{OpCodeTable, decode_single_block};
use armeilleure::state::NativeContext;
use armeilleure::translation::Translator;
use criterion::{Criterion, black_box, criterion_group, criterion_main};

/// Small AArch64 arithmetic kernel:
/// ```asm
/// add x0, x0, x1
/// eor x0, x0, x2
/// sub x0, x0, #7
/// mul x0, x0, x1
/// ret
/// ```
const ALU_KERNEL: [u32; 5] = [
    0x8B01_0000, // ADD X0, X0, X1
    0xCA02_0000, // EOR X0, X0, X2
    0xD100_1C00, // SUB X0, X0, #7
    0x9B01_7C00, // MUL X0, X0, X1
    0xD65F_03C0, // RET
];

fn fetch_kernel(addr: u64) -> Option<u32> {
    let idx = usize::try_from(addr / 4).ok()?;
    ALU_KERNEL.get(idx).copied()
}

fn bench_aarch64_decode(c: &mut Criterion) {
    let table = OpCodeTable::new_a64();
    c.bench_function("cpu_jit/decode_a64_alu_block", |b| {
        b.iter(|| {
            let block = decode_single_block(&table, 0, 64, fetch_kernel);
            black_box(block.op_codes.len())
        });
    });
}

fn bench_aarch64_translate(c: &mut Criterion) {
    let translator = Translator::new();
    c.bench_function("cpu_jit/translate_a64_alu_block", |b| {
        b.iter(|| {
            let func = translator
                .translate(0, false, fetch_kernel)
                .expect("translate AArch64 ALU kernel");
            black_box(func.guest_size())
        });
    });
}

fn bench_aarch64_execute(c: &mut Criterion) {
    let translator = Translator::new();
    let func = translator
        .translate(0, true, fetch_kernel)
        .expect("translate AArch64 ALU kernel");
    let ctx = NativeContext::new();
    ctx.set_x(0, 123);
    ctx.set_x(1, 17);
    ctx.set_x(2, 0x55AA);
    ctx.set_x(30, 0x1000);

    c.bench_function("cpu_jit/execute_a64_alu_block", |b| {
        b.iter(|| {
            ctx.set_x(0, black_box(123));
            // SAFETY: `ctx` is a valid `NativeContext` storage block and `func`
            // was produced by `translator` for the same lifetime.
            let next_pc = unsafe { func.execute(ctx.base_ptr()) };
            black_box((next_pc, ctx.get_x(0)))
        });
    });
}

criterion_group!(
    benches,
    bench_aarch64_decode,
    bench_aarch64_translate,
    bench_aarch64_execute
);
criterion_main!(benches);
