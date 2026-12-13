# LibHac parser fuzzing

Two layers of fuzzing guard the parsers' "error, never panic on untrusted input"
guarantee (backed by `#![deny(clippy::unwrap_used)]` and bounds-checked reads):

## 1. proptest (stable, runs in CI)

`../tests/fuzz_parsers.rs` feeds random and magic-prefixed bytes to every parser
under `cargo test`. This is the verified, CI-integrated fuzzer. Crank the case
count for a heavier local run:

```sh
PROPTEST_CASES=100000 cargo test -p ryujinx-libhac --test fuzz_parsers --release
```

## 2. cargo-fuzz / libFuzzer (nightly, on-demand)

This `fuzz/` crate provides coverage-guided libFuzzer targets. It **requires the
nightly toolchain** and is detached from the parent (stable) workspace, so it
never affects the normal build or CI.

```sh
rustup toolchain install nightly
cargo install cargo-fuzz
cargo +nightly fuzz run kip                       # one target
cargo +nightly fuzz run nca -- -max_total_time=300
```

Targets: `partition_fs`, `nca`, `ticket`, `romfs`, `cnmt`, `nso`, `npdm`, `nro`,
`kip`, `elf`, `xci`. The `kip` target exercises the BLZ backwards-LZ
decompressor, the most index-arithmetic-heavy code in the crate.
