// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! JIT performance benchmarks for the armeilleure crate.
//!
//! These benchmarks measure the performance of key hot-path components:
//! - Instruction decoding throughput
//! - JIT compilation pipeline latency
//! - Address table lookup performance
//! - Memory allocator throughput
//! - Soft-float arithmetic overhead vs native

use criterion::{BatchSize, Criterion, black_box, criterion_group, criterion_main};

use armeilleure::common::{
    address_table::AddressTable, address_table_presets::LEVELS_64BIT, entry_table::EntryTable,
};
use armeilleure::decoders::OpCodeTable;
use armeilleure::instructions::soft_float::{fp32_add, fp32_div, fp32_mul, fp64_add, fp64_mul};
use armeilleure::intermediate_repr::{
    BasicBlock, BasicBlockId, Instruction, OperandType, OperationData, OperationId,
};
use armeilleure::state::{ExecutionContext, Fpcr};
use armeilleure::translation::cache::CacheMemoryAllocator;
use armeilleure::translation::compiler::host_architecture;
use armeilleure::translation::{CompilerContext, CompilerOptions, ControlFlowGraph, compile};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Build a minimal CFG that just returns (single basic block, one Return op).
fn make_return_cfg() -> CompilerContext {
    let operands = Vec::new();
    let operations = vec![OperationData {
        instruction: Instruction::Return,
        sources: [].into(),
        destinations: [armeilleure::intermediate_repr::OperandId::NONE].into(),
        ..OperationData::default()
    }];

    let mut block = BasicBlock::new(0);
    block.operations_first = OperationId::new(0);
    block.operations_last = OperationId::new(0);
    block.operations_count = 1;

    let blocks = vec![block];
    let entry = BasicBlockId::new(0);
    let cfg = ControlFlowGraph::new(operands, operations, blocks, entry, entry, entry, 1, 0);

    CompilerContext {
        cfg,
        func_arg_types: Vec::new(),
        func_return_type: OperandType::None,
        options: CompilerOptions::empty(),
    }
}

/// A set of representative AArch64 opcodes for decode throughput benchmarks.
const REPRESENTATIVE_OPCODES: &[u32] = &[
    0x9100_0420, // ADD X0, X1, #1
    0xB100_0020, // ADDS X0, X1, #0
    0xD100_2820, // SUB X0, X1, #10
    0x8B02_0020, // ADD X0, X1, X2
    0xCB02_0020, // SUB X0, X1, X2
    0x8A02_0020, // AND X0, X1, X2
    0xAA02_0020, // ORR X0, X1, X2
    0xCA02_0020, // EOR X0, X1, X2
    0x9B02_7C20, // MUL X0, X1, X2
    0x9AC2_0C20, // SDIV X0, X1, X2
    0xD282_4680, // MOVZ X0, #0x1234
    0x9280_0000, // MOVN X0, #0
    0xD344_FC20, // UBFM X0, X1, #4, #63 (LSR #4)
    0x9344_FC20, // SBFM X0, X1, #4, #63 (ASR #4)
    0x9A82_0020, // CSEL X0, X1, X2, EQ
    0xF900_0041, // STR X1, [X2]
    0xF940_0040, // LDR X0, [X2]
    0xA900_0C81, // STP X1, X3, [X4]
    0x1E62_2820, // FADD D0, D1, D2
    0x1E62_0820, // FMUL D0, D1, D2
    0x4EA2_8420, // ADD V0.4S, V1.4S, V2.4S
    0xB400_0041, // CBZ X1, +8
    0xD503_201F, // NOP
    0xDAC0_0C20, // REV X0, X1
    0x0000_0000, // UDF #0 (undefined)
    0xFFFF_FFFF, // undefined
];

// =========================================================================
// Instruction Decoder Benchmarks
// =========================================================================

fn bench_decoder(c: &mut Criterion) {
    let mut group = c.benchmark_group("decoder");

    group.bench_function("table_construction", |b| {
        b.iter(|| black_box(OpCodeTable::new_a64()));
    });

    let table = OpCodeTable::new_a64();

    group.bench_function("decode_single_add", |b| {
        b.iter(|| black_box(table.decode(0x1000, black_box(0x9100_0420))));
    });

    group.bench_function("decode_single_undefined", |b| {
        b.iter(|| black_box(table.decode(0x1000, black_box(0xFFFF_FFFF))));
    });

    group.bench_function("decode_representative_mix", |b| {
        b.iter(|| {
            for &op in REPRESENTATIVE_OPCODES {
                black_box(table.decode(0x1000, black_box(op)));
            }
        });
    });

    // Sequential decode throughput: simulating walking through a code block
    group.bench_function("decode_sequential_256", |b| {
        // Use 256 iterations of the representative set
        let opcodes: Vec<u32> = REPRESENTATIVE_OPCODES
            .iter()
            .copied()
            .cycle()
            .take(256)
            .collect();
        b.iter(|| {
            for (i, &op) in opcodes.iter().enumerate() {
                let addr = 0x1000 + (i as u64) * 4;
                black_box(table.decode(addr, black_box(op)));
            }
        });
    });

    group.finish();
}

// =========================================================================
// JIT Compilation Benchmarks
// =========================================================================

fn bench_compiler(c: &mut Criterion) {
    let mut group = c.benchmark_group("compiler");
    let target = host_architecture();

    group.bench_function("compile_minimal_return", |b| {
        b.iter_batched(
            make_return_cfg,
            |mut cctx| {
                black_box(compile(&mut cctx, target).unwrap());
            },
            BatchSize::SmallInput,
        );
    });

    group.bench_function("compile_minimal_with_optimize", |b| {
        b.iter_batched(
            || {
                let mut cctx = make_return_cfg();
                cctx.options = CompilerOptions::OPTIMIZE;
                cctx
            },
            |mut cctx| {
                black_box(compile(&mut cctx, target).unwrap());
            },
            BatchSize::SmallInput,
        );
    });

    group.bench_function("compile_minimal_with_ssa", |b| {
        b.iter_batched(
            || {
                let mut cctx = make_return_cfg();
                cctx.options = CompilerOptions::SSA_FORM;
                cctx
            },
            |mut cctx| {
                black_box(compile(&mut cctx, target).unwrap());
            },
            BatchSize::SmallInput,
        );
    });

    group.bench_function("compile_minimal_medium_cq", |b| {
        b.iter_batched(
            || {
                let mut cctx = make_return_cfg();
                cctx.options = CompilerOptions::MEDIUM_CQ;
                cctx
            },
            |mut cctx| {
                black_box(compile(&mut cctx, target).unwrap());
            },
            BatchSize::SmallInput,
        );
    });

    group.finish();
}

// =========================================================================
// Address Table Benchmarks
// =========================================================================

fn bench_address_table(c: &mut Criterion) {
    let mut group = c.benchmark_group("address_table");

    group.bench_function("construction_64bit", |b| {
        b.iter(|| {
            black_box(AddressTable::<u64>::new(black_box(LEVELS_64BIT)));
        });
    });

    let table = AddressTable::<u64>::new(LEVELS_64BIT);

    // First access (cold -- allocates pages)
    group.bench_function("lookup_cold", |b| {
        b.iter_batched(
            || AddressTable::<u64>::new(LEVELS_64BIT),
            |t| {
                // Each address touches different pages
                for i in 0u64..16 {
                    let addr = i * 0x1000;
                    black_box(t.get_entry_ptr(addr));
                }
            },
            BatchSize::SmallInput,
        );
    });

    // Warm access (pages already allocated)
    // Prime the table first
    for i in 0u64..256 {
        let addr = i * 4;
        let _ = table.get_entry_ptr(addr);
    }
    group.bench_function("lookup_warm_256", |b| {
        b.iter(|| {
            for i in 0u64..256 {
                let addr = i * 4;
                black_box(table.get_entry_ptr(black_box(addr)));
            }
        });
    });

    group.finish();
}

// =========================================================================
// Entry Table Benchmarks
// =========================================================================

fn bench_entry_table(c: &mut Criterion) {
    let mut group = c.benchmark_group("entry_table");

    group.bench_function("allocate_sequential_100", |b| {
        b.iter_batched(
            EntryTable::<u64>::new,
            |t| {
                for _ in 0..100 {
                    black_box(t.allocate());
                }
            },
            BatchSize::SmallInput,
        );
    });

    group.bench_function("allocate_free_cycle", |b| {
        b.iter_batched(
            || {
                let t = EntryTable::<u64>::new();
                // Pre-allocate some entries
                let indices: Vec<usize> = (0..50).map(|_| t.allocate()).collect();
                (t, indices)
            },
            |(t, indices)| {
                // Free half, then re-allocate
                for &idx in &indices[..25] {
                    t.free(idx);
                }
                for _ in 0..25 {
                    black_box(t.allocate());
                }
            },
            BatchSize::SmallInput,
        );
    });

    group.bench_function("get_set_value_100", |b| {
        let t = EntryTable::<u64>::new();
        let indices: Vec<usize> = (0..100).map(|_| t.allocate()).collect();
        b.iter(|| {
            for &idx in &indices {
                t.set_value(idx, black_box(42));
                black_box(t.get_value(idx));
            }
        });
    });

    group.finish();
}

// =========================================================================
// Cache Memory Allocator Benchmarks
// =========================================================================

fn bench_cache_allocator(c: &mut Criterion) {
    let mut group = c.benchmark_group("cache_allocator");

    group.bench_function("allocate_sequential_100", |b| {
        b.iter_batched(
            || CacheMemoryAllocator::new(1_000_000),
            |mut alloc| {
                for _ in 0..100 {
                    black_box(alloc.allocate(1024));
                }
            },
            BatchSize::SmallInput,
        );
    });

    group.bench_function("allocate_free_fragmented", |b| {
        b.iter_batched(
            || {
                let mut alloc = CacheMemoryAllocator::new(1_000_000);
                // Allocate 50 blocks, free every other one (fragmentation)
                let mut offsets = Vec::new();
                for _ in 0..50 {
                    offsets.push(alloc.allocate(1024));
                }
                for i in (0..50).step_by(2) {
                    alloc.free(offsets[i], 1024);
                }
                alloc
            },
            |mut alloc| {
                // Allocate into the fragmented holes
                for _ in 0..25 {
                    black_box(alloc.allocate(1024));
                }
            },
            BatchSize::SmallInput,
        );
    });

    group.bench_function("allocate_varied_sizes", |b| {
        b.iter_batched(
            || CacheMemoryAllocator::new(10_000_000),
            |mut alloc| {
                // Mix of small and large allocations
                for i in 0..100 {
                    let size = if i % 5 == 0 { 8192 } else { 256 };
                    black_box(alloc.allocate(size));
                }
            },
            BatchSize::SmallInput,
        );
    });

    group.finish();
}

// =========================================================================
// Soft-Float Benchmarks
// =========================================================================

fn bench_soft_float(c: &mut Criterion) {
    let mut group = c.benchmark_group("soft_float");
    let fpcr = Fpcr::empty();

    // -- f32 benchmarks --

    group.bench_function("f32_add_soft", |b| {
        let mut ctx = ExecutionContext::new();
        b.iter(|| {
            black_box(fp32_add(
                black_box(1.5_f32),
                black_box(2.5_f32),
                &mut ctx,
                fpcr,
            ));
        });
    });

    group.bench_function("f32_add_native", |b| {
        b.iter(|| {
            black_box(black_box(1.5_f32) + black_box(2.5_f32));
        });
    });

    group.bench_function("f32_mul_soft", |b| {
        let mut ctx = ExecutionContext::new();
        b.iter(|| {
            black_box(fp32_mul(
                black_box(3.0_f32),
                black_box(7.0_f32),
                &mut ctx,
                fpcr,
            ));
        });
    });

    group.bench_function("f32_mul_native", |b| {
        b.iter(|| {
            black_box(black_box(3.0_f32) * black_box(7.0_f32));
        });
    });

    group.bench_function("f32_div_soft", |b| {
        let mut ctx = ExecutionContext::new();
        b.iter(|| {
            black_box(fp32_div(
                black_box(84.0_f32),
                black_box(2.0_f32),
                &mut ctx,
                fpcr,
            ));
        });
    });

    group.bench_function("f32_div_native", |b| {
        b.iter(|| {
            black_box(black_box(84.0_f32) / black_box(2.0_f32));
        });
    });

    // -- f64 benchmarks --

    group.bench_function("f64_add_soft", |b| {
        let mut ctx = ExecutionContext::new();
        b.iter(|| {
            black_box(fp64_add(
                black_box(1.5_f64),
                black_box(2.5_f64),
                &mut ctx,
                fpcr,
            ));
        });
    });

    group.bench_function("f64_add_native", |b| {
        b.iter(|| {
            black_box(black_box(1.5_f64) + black_box(2.5_f64));
        });
    });

    group.bench_function("f64_mul_soft", |b| {
        let mut ctx = ExecutionContext::new();
        b.iter(|| {
            black_box(fp64_mul(
                black_box(6.0_f64),
                black_box(7.0_f64),
                &mut ctx,
                fpcr,
            ));
        });
    });

    group.bench_function("f64_mul_native", |b| {
        b.iter(|| {
            black_box(black_box(6.0_f64) * black_box(7.0_f64));
        });
    });

    // -- Denormal / edge case --

    group.bench_function("f32_add_denormal_soft", |b| {
        let mut ctx = ExecutionContext::new();
        let tiny = f32::from_bits(1); // smallest denormal
        b.iter(|| {
            black_box(fp32_add(black_box(tiny), black_box(tiny), &mut ctx, fpcr));
        });
    });

    group.bench_function("f32_add_denormal_native", |b| {
        let tiny = f32::from_bits(1);
        b.iter(|| {
            black_box(black_box(tiny) + black_box(tiny));
        });
    });

    group.finish();
}

// =========================================================================
// Criterion groups
// =========================================================================

criterion_group!(
    benches,
    bench_decoder,
    bench_compiler,
    bench_address_table,
    bench_entry_table,
    bench_cache_allocator,
    bench_soft_float,
);
criterion_main!(benches);
