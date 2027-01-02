# Contributing to SwitchEmu

Thank you for your interest in contributing to **SwitchEmu**, an open-source Nintendo Switch & Switch 2 emulator written in Rust. This document outlines how to report issues, propose enhancements, submit pull requests, and meet the project's quality, testing, licensing, and security standards.

## Ways to Contribute

- **Discord Community**: Join our official **[SwitchEmu Discord](https://discord.gg/UJwzDaa5aY)** for live development chat (`#development`), compatibility testing, and bug/crash dump triage (`#bug-reports`, `#crash-dumps`).
- **Bug reports & Crash Dumps**: Open **SwitchEmu → Support → Upload Dump & Get Ref ID** (or run `switchemu --upload-dump`) to attach a privacy-sanitized diagnostic dump automatically, then file via the [Bug Report](https://github.com/RandyNorthrup/switchemu/issues/new?template=bug_report.yml) or [Crash Dump](https://github.com/RandyNorthrup/switchemu/issues/new?template=crash_dump.yml) form.
- **Compatibility reports**: Submit verified Switch 1 / Switch 2 results at [compat.switchemu.dev](https://compat.switchemu.dev) or directly from the app.
- **Feature requests & enhancements**: Open an issue using the [Feature Request template](https://github.com/RandyNorthrup/switchemu/issues/new?template=feature_request.yml) or start a thread in [GitHub Discussions](https://github.com/RandyNorthrup/switchemu/discussions).
- **Good first issues (small tasks)**: New contributors looking for well-scoped starter tasks can browse issues labeled [`good first issue`](https://github.com/RandyNorthrup/switchemu/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) or [`help wanted`](https://github.com/RandyNorthrup/switchemu/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22).
- **Code, documentation, and test pull requests**: Fork the repository, create a feature branch, verify all quality gates locally, and open a pull request against `main`.

## Branching, Nightly Pre-Releases & Stable Releases

- **`main`**: Primary integration branch. Every pull request targeting `main` runs the full automated scan suite: DCO sign-off, `rustfmt`, `clippy --workspace --all-targets --locked`, workspace unit/integration tests, `cargo doc` (`-D warnings`), `cargo-deny`, CodeQL (Rust/Python/Actions), AddressSanitizer + `proptest` fuzzing, and statement coverage.
- **`nightly` branch & immutable dated Nightly pre-releases**: Whenever `CI` succeeds on `main` (and daily at 05:00 UTC via [`.github/workflows/nightly.yml`](.github/workflows/nightly.yml)), automation fast-forwards the `nightly` branch to the verified `main` commit and publishes an immutable dated `nightly-YYYY-MM-DD-<shortsha>` GitHub Pre-Release (`--prerelease`, `--latest=false`) with `switchemu-*` Linux, Windows, and macOS (arm64 & x86_64) archives, SPDX 2.3 SBOM (`switchemu.spdx.json`), `SHA256SUMS.txt`, and Sigstore provenance attestations. This gives users access to recent work ahead of stable releases without altering the stable `Latest` release or `--self-update` channel.
- **Stable releases (`v*.*.*` tags)**: Tagged and signed only after milestone performance and compatibility gates are cleared (see open roadmap issues on GitHub).

## Legal Clean-Room & Copyright Policy

- **No proprietary assets**: Never commit Nintendo firmware, keys, ROMs, game assets, or reverse-engineered proprietary code.
- **SPDX & Copyright headers**: Every new source file (`.rs`, `.py`) must include top-of-file SPDX license and copyright comments:
  ```rust
  // SPDX-License-Identifier: MIT
  // Copyright (c) 2026 Randy Northrup
  ```
- **Developer Certificate of Origin (DCO)**: All commits must include a `Signed-off-by:` trailer certifying that you have the right to submit the contribution under the project's [MIT License](LICENSE) per [DCO 1.1](https://developercertificate.org/):
  ```bash
  git commit -s -m "subsystem: concise summary of change"
  ```
  Automated CI checks verify DCO sign-off on pull requests.

## Quick Development Setup

1. Install the Rust toolchain pinned in [`rust-toolchain.toml`](rust-toolchain.toml) (`rustup show` installs it automatically; MSRV is Rust `1.85`).
2. Install system libraries (Ubuntu/Debian example):
   ```bash
   sudo apt-get update && sudo apt-get install -y \
     pkg-config cmake clang libclang-dev \
     libasound2-dev libopus-dev libzstd-dev libudev-dev \
     libgtk-3-dev libxkbcommon-dev \
     libavcodec-dev libavformat-dev libavutil-dev libswscale-dev \
     libavfilter-dev libavdevice-dev libswresample-dev
   ```
3. Build and run the full test suite:
   ```bash
   cargo build --workspace --locked
   cargo test --workspace --locked
   ```

## Coding Standards & Automated Enforcement

All workspace crates enforce strict static standards verified automatically on every push and pull request in [`.github/workflows/ci.yml`](.github/workflows/ci.yml):

- **Formatting**: Configured in [`rustfmt.toml`](rustfmt.toml); enforced via `cargo fmt --all --check`.
- **Linting**: Configured in [`clippy.toml`](clippy.toml) with `#![deny(warnings)]`, `#![deny(clippy::all)]`, `#![deny(clippy::pedantic)]`, `#![deny(clippy::nursery)]`, and `#![deny(missing_docs)]` (except low-level texture swizzle tables); enforced via `cargo clippy --workspace --all-targets --locked`.
- **Documentation**: Every public item must carry clear rustdoc comments; enforced via `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked`.
- **MSRV Compatibility**: Keep code compatible with Rust `1.85` (avoid newer stabilized APIs without bumping `rust-version`).
- **Dependency Hygiene**: Enforced via [`deny.toml`](deny.toml) (`cargo deny check bans licenses sources advisories`). Only OSI-approved, MIT-compatible crates from `crates.io` are permitted.
- **Unsafe Code Discipline**: Frontend and parser crates enforce `#![deny(unsafe_code)]`. Where `unsafe` is strictly required (JIT memory, FFI, Vulkan/OpenGL calls), scope it tightly and include a `// SAFETY:` invariant comment immediately above every `unsafe` block.

## Mandatory Test & Regression Policy

- **New features** must include unit tests and, where cross-crate behavior is affected, integration tests demonstrating expected behavior and edge cases.
- **Bug fixes** must include at least one automated regression test that fails before the fix and passes after it (unless hardware/driver behavior makes deterministic CI automation infeasible, which must be explained in the PR description).
- **Security and parser fixes** (ROM/NCA/PFS0/NSP/XCI/NSZ, IPC CMIF/TIPC, SPIR-V, network packets) must include malformed/boundary input tests or `proptest` property tests.

## Code Review Standards

Every pull request is reviewed against the following criteria before merge:

1. **Correctness & Hardware Fidelity**: Behavior matches Horizon OS / Tegra X1 / Tegra T239 (Switch 2) hardware semantics without hacks or game-specific workarounds that break other titles.
2. **Test Coverage**: Adequate unit, integration, and regression tests are added and pass in CI.
3. **Security & Input Validation**: Untrusted inputs (guest memory, ROM containers, shaders, IPC messages, network packets) are bounds-checked and cannot trigger host panics, arbitrary file access, or memory corruption.
4. **Lint, Doc, & License Compliance**: Zero warnings across `rustfmt`, `clippy`, `rustdoc`, `CodeQL`, and `cargo-deny`; valid SPDX headers and DCO `Signed-off-by:` trailers.
5. **Performance**: Hot paths (CPU JIT, Vulkan command recording, GPU memory barriers, audio DSP) avoid unnecessary allocations or lock contention.

## Accessibility & Internationalization Guidelines

- **Localization**: All user-facing launcher strings must use the localization key table in `assets/locales/` so all 20 supported languages remain synchronized.
- **Accessibility**: UI additions in `src/gui.rs` and `src/big_picture.rs` must support full keyboard and gamepad navigation, avoid conveying status solely through color, respect scalable font sizes, and maintain clear contrast across light and dark themes.

## Community Conduct

Participation in issues, discussions, and pull requests is governed by our [Code of Conduct](CODE_OF_CONDUCT.md).
