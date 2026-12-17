// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Benchmarks for ryujinx-memory operations.
//!
//! Run with: `cargo bench --bench memory`

use criterion::{
    BatchSize, BenchmarkId, Criterion, Throughput, black_box, criterion_group, criterion_main,
};
use ryujinx_memory::address_space_manager::AddressSpaceManager;
use ryujinx_memory::enums::{MemoryAllocationFlags, MemoryMapFlags, MemoryPermission};
use ryujinx_memory::memory_block::MemoryBlock;
use ryujinx_memory::page_table::PageTable;
use ryujinx_memory::range::{MultiRange, RangeList};
use ryujinx_memory::tracking::ConcurrentBitmap;

// ---------------------------------------------------------------------------
// MemoryBlock benchmarks
// ---------------------------------------------------------------------------

fn bench_memory_block_allocate(c: &mut Criterion) {
    let mut group = c.benchmark_group("memory_block/allocate");
    for &size in &[4096, 64 * 1024, 1024 * 1024, 16 * 1024 * 1024] {
        group.throughput(Throughput::Bytes(size as u64));
        group.bench_with_input(BenchmarkId::from_parameter(size), &size, |b, &sz| {
            b.iter(|| {
                let block =
                    MemoryBlock::new(sz, MemoryAllocationFlags::NONE).expect("alloc failed");
                black_box(&block);
                // block is dropped here, measuring alloc+free cycle
            });
        });
    }
    group.finish();
}

fn bench_memory_block_read_write(c: &mut Criterion) {
    let mut group = c.benchmark_group("memory_block/read_write");
    for &size in &[64, 1024, 4096, 64 * 1024] {
        group.throughput(Throughput::Bytes(size as u64));
        group.bench_with_input(BenchmarkId::from_parameter(size), &size, |b, &sz| {
            let block = MemoryBlock::new(sz, MemoryAllocationFlags::NONE).expect("alloc failed");
            let data = vec![0xAB_u8; sz];
            let mut buf = vec![0_u8; sz];
            b.iter(|| {
                block.write(0, &data);
                block.read(0, &mut buf);
                black_box(&buf);
            });
        });
    }
    group.finish();
}

fn bench_memory_block_fill(c: &mut Criterion) {
    let mut group = c.benchmark_group("memory_block/fill");
    for &size in &[4096, 64 * 1024, 1024 * 1024] {
        group.throughput(Throughput::Bytes(size as u64));
        group.bench_with_input(BenchmarkId::from_parameter(size), &size, |b, &sz| {
            let block = MemoryBlock::new(sz, MemoryAllocationFlags::NONE).expect("alloc failed");
            b.iter(|| {
                block.fill(0, sz, 0xFF);
            });
        });
    }
    group.finish();
}

fn bench_memory_block_copy_within(c: &mut Criterion) {
    let mut group = c.benchmark_group("memory_block/copy_within");
    for &size in &[1024, 4096, 64 * 1024] {
        group.throughput(Throughput::Bytes(size as u64));
        group.bench_with_input(BenchmarkId::from_parameter(size), &size, |b, &sz| {
            let total = sz * 2;
            let block = MemoryBlock::new(total, MemoryAllocationFlags::NONE).expect("alloc failed");
            block.fill(0, sz, 0xAA);
            b.iter(|| {
                block.copy_within(sz, 0, sz);
            });
        });
    }
    group.finish();
}

fn bench_memory_block_commit_decommit(c: &mut Criterion) {
    let mut group = c.benchmark_group("memory_block/commit_decommit");
    let size = 64 * 1024;
    group.throughput(Throughput::Bytes(size as u64));
    group.bench_function("64KiB", |b| {
        let block = MemoryBlock::new(size, MemoryAllocationFlags::RESERVE).expect("reserve failed");
        b.iter(|| {
            block.commit(0, size).expect("commit failed");
            block.decommit(0, size).expect("decommit failed");
        });
    });
    group.finish();
}

fn bench_memory_block_reprotect(c: &mut Criterion) {
    let mut group = c.benchmark_group("memory_block/reprotect");
    let size = 64 * 1024;
    group.bench_function("64KiB_rw_to_r", |b| {
        let block = MemoryBlock::new(size, MemoryAllocationFlags::NONE).expect("alloc failed");
        b.iter(|| {
            block
                .reprotect(0, size, MemoryPermission::READ)
                .expect("reprotect failed");
            block
                .reprotect(0, size, MemoryPermission::READ_WRITE)
                .expect("reprotect failed");
        });
    });
    group.finish();
}

// ---------------------------------------------------------------------------
// PageTable benchmarks
// ---------------------------------------------------------------------------

fn bench_page_table_map(c: &mut Criterion) {
    let mut group = c.benchmark_group("page_table/map");
    for &bits in &[36_u32, 39, 48] {
        group.bench_with_input(BenchmarkId::from_parameter(bits), &bits, |b, &bits| {
            b.iter_batched(
                || PageTable::<u64>::new(bits),
                |mut pt| {
                    for i in 0..1000_u64 {
                        pt.map(i * 0x1000, i + 1);
                    }
                    black_box(&pt);
                },
                BatchSize::SmallInput,
            );
        });
    }
    group.finish();
}

fn bench_page_table_read(c: &mut Criterion) {
    let mut group = c.benchmark_group("page_table/read");
    for &bits in &[36_u32, 39, 48] {
        group.bench_with_input(BenchmarkId::from_parameter(bits), &bits, |b, &bits| {
            let mut pt = PageTable::<u64>::new(bits);
            for i in 0..1000_u64 {
                pt.map(i * 0x1000, i + 1);
            }
            b.iter(|| {
                let mut sum = 0_u64;
                for i in 0..1000_u64 {
                    sum += pt.read(i * 0x1000);
                }
                black_box(sum);
            });
        });
    }
    group.finish();
}

fn bench_page_table_read_unmapped(c: &mut Criterion) {
    let mut group = c.benchmark_group("page_table/read_unmapped");
    group.bench_function("39bit", |b| {
        let pt = PageTable::<u64>::new(39);
        b.iter(|| {
            let mut sum = 0_u64;
            for i in 0..1000_u64 {
                sum += pt.read(i * 0x1000);
            }
            black_box(sum);
        });
    });
    group.finish();
}

// ---------------------------------------------------------------------------
// AddressSpaceManager benchmarks
// ---------------------------------------------------------------------------

fn bench_address_space_read_write(c: &mut Criterion) {
    let mut group = c.benchmark_group("address_space/read_write");
    for &size in &[64_usize, 1024, 4096] {
        group.throughput(Throughput::Bytes(size as u64));
        group.bench_with_input(BenchmarkId::from_parameter(size), &size, |b, &sz| {
            let backing_size = 0x1_0000;
            let backing =
                MemoryBlock::new(backing_size, MemoryAllocationFlags::NONE).expect("alloc");
            let mut mgr = AddressSpaceManager::new(backing, 36).expect("asm");
            let pages = sz.div_ceil(0x1000) * 0x1000;
            mgr.map(0x1000, 0x1000, pages as u64, MemoryMapFlags::NONE)
                .expect("map");

            let data = vec![0xCD_u8; sz];
            let mut buf = vec![0_u8; sz];
            b.iter(|| {
                mgr.write(0x1000, &data).expect("write");
                mgr.read(0x1000, &mut buf).expect("read");
                black_box(&buf);
            });
        });
    }
    group.finish();
}

fn bench_address_space_map_unmap(c: &mut Criterion) {
    let mut group = c.benchmark_group("address_space/map_unmap");
    group.bench_function("1000_pages", |b| {
        let backing = MemoryBlock::new(0x100_0000, MemoryAllocationFlags::NONE).expect("alloc");
        let mut mgr = AddressSpaceManager::new(backing, 36).expect("asm");
        let page_count = 1000_u64;
        let size = page_count * 0x1000;
        b.iter(|| {
            mgr.map(0x1000, 0x1000, size, MemoryMapFlags::NONE)
                .expect("map");
            mgr.unmap(0x1000, size).expect("unmap");
        });
    });
    group.finish();
}

fn bench_address_space_is_mapped(c: &mut Criterion) {
    let mut group = c.benchmark_group("address_space/is_mapped");
    group.bench_function("1000_pages", |b| {
        let backing = MemoryBlock::new(0x100_0000, MemoryAllocationFlags::NONE).expect("alloc");
        let mut mgr = AddressSpaceManager::new(backing, 36).expect("asm");
        mgr.map(0x1000, 0x1000, 1000 * 0x1000, MemoryMapFlags::NONE)
            .expect("map");
        b.iter(|| {
            let mut count = 0_u64;
            for i in 0..1000_u64 {
                if mgr.is_mapped(0x1000 + i * 0x1000) {
                    count += 1;
                }
            }
            black_box(count);
        });
    });
    group.finish();
}

// ---------------------------------------------------------------------------
// ConcurrentBitmap benchmarks
// ---------------------------------------------------------------------------

fn bench_concurrent_bitmap_set(c: &mut Criterion) {
    let mut group = c.benchmark_group("concurrent_bitmap/set");
    for &bits in &[64_usize, 1024, 4096] {
        group.bench_with_input(BenchmarkId::from_parameter(bits), &bits, |b, &count| {
            let bm = ConcurrentBitmap::new(count, false);
            b.iter(|| {
                for i in 0..count {
                    bm.set(i, true);
                }
            });
        });
    }
    group.finish();
}

fn bench_concurrent_bitmap_is_range_set(c: &mut Criterion) {
    let mut group = c.benchmark_group("concurrent_bitmap/is_range_set");
    for &bits in &[64_usize, 1024, 4096] {
        group.bench_with_input(BenchmarkId::from_parameter(bits), &bits, |b, &count| {
            let bm = ConcurrentBitmap::new(count, false);
            // Set every other bit
            for i in (0..count).step_by(2) {
                bm.set(i, true);
            }
            b.iter(|| {
                black_box(bm.is_range_set(0, count - 1));
            });
        });
    }
    group.finish();
}

fn bench_concurrent_bitmap_clear(c: &mut Criterion) {
    let mut group = c.benchmark_group("concurrent_bitmap/clear");
    for &bits in &[64_usize, 1024, 4096] {
        group.bench_with_input(BenchmarkId::from_parameter(bits), &bits, |b, &count| {
            let bm = ConcurrentBitmap::new(count, true);
            b.iter(|| {
                bm.clear();
            });
        });
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// RangeList benchmarks
// ---------------------------------------------------------------------------

fn bench_range_list_find_overlaps(c: &mut Criterion) {
    use ryujinx_memory::range::{AddressRange, RangeItem};

    #[derive(Clone, Debug)]
    struct BenchRange {
        address: u64,
        size: u64,
    }

    impl AddressRange for BenchRange {
        fn address(&self) -> u64 {
            self.address
        }
        fn size(&self) -> u64 {
            self.size
        }
    }

    impl RangeItem for BenchRange {}

    let mut group = c.benchmark_group("range_list/find_overlaps");
    for &count in &[100_u64, 1000, 10000] {
        group.bench_with_input(BenchmarkId::from_parameter(count), &count, |b, &count| {
            let list = RangeList::new();
            for i in 0..count {
                list.add(BenchRange {
                    address: i * 0x1000,
                    size: 0x1000,
                });
            }
            b.iter(|| {
                // Search in the middle of the list
                let mid = count / 2 * 0x1000;
                black_box(list.find_overlaps(mid, 0x5000));
            });
        });
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// MultiRange benchmarks
// ---------------------------------------------------------------------------

fn bench_multi_range_slice(c: &mut Criterion) {
    let mut group = c.benchmark_group("multi_range/slice");
    group.bench_function("10_sub_ranges", |b| {
        let ranges: Vec<_> = (0..10)
            .map(|i| ryujinx_memory::range::MemoryRange::new(i * 0x1000, 0x1000))
            .collect();
        let mr = MultiRange::new(ranges);
        b.iter(|| {
            black_box(mr.slice(0x2000, 0x5000));
        });
    });
    group.finish();
}

// ---------------------------------------------------------------------------
// Cross-page read/write benchmark (hot path in emulation)
// ---------------------------------------------------------------------------

fn bench_cross_page_access(c: &mut Criterion) {
    let mut group = c.benchmark_group("address_space/cross_page");
    group.throughput(Throughput::Bytes(256));
    group.bench_function("256B_crossing_boundary", |b| {
        let backing = MemoryBlock::new(0x1_0000, MemoryAllocationFlags::NONE).expect("alloc");
        let mut mgr = AddressSpaceManager::new(backing, 36).expect("asm");
        // Map two contiguous pages
        mgr.map(0x1000, 0x1000, 0x2000, MemoryMapFlags::NONE)
            .expect("map");

        let data = vec![0xAB_u8; 256];
        let mut buf = vec![0_u8; 256];
        // Start write 128 bytes before page boundary
        let addr = 0x1000 + 0x1000 - 128;
        b.iter(|| {
            mgr.write(addr, &data).expect("write");
            mgr.read(addr, &mut buf).expect("read");
            black_box(&buf);
        });
    });
    group.finish();
}

criterion_group!(
    benches,
    // MemoryBlock
    bench_memory_block_allocate,
    bench_memory_block_read_write,
    bench_memory_block_fill,
    bench_memory_block_copy_within,
    bench_memory_block_commit_decommit,
    bench_memory_block_reprotect,
    // PageTable
    bench_page_table_map,
    bench_page_table_read,
    bench_page_table_read_unmapped,
    // AddressSpaceManager
    bench_address_space_read_write,
    bench_address_space_map_unmap,
    bench_address_space_is_mapped,
    bench_cross_page_access,
    // ConcurrentBitmap
    bench_concurrent_bitmap_set,
    bench_concurrent_bitmap_is_range_set,
    bench_concurrent_bitmap_clear,
    // RangeList
    bench_range_list_find_overlaps,
    // MultiRange
    bench_multi_range_slice,
);
criterion_main!(benches);
