# Security Assurance Case & Threat Model

This document provides the **security assurance case** and **security review record** for **ryujinx-rust**, explaining the project's threat model, trust boundaries, security design claims, mitigations, and verifiable evidence.

## 1. Threat Model & Trust Boundaries

An emulator executes untrusted or third-party guest code (Nintendo Switch ROMs, updates, DLC, shaders, mods, save files, and optional LAN/LDN multiplayer packets) on the user's host operating system.

```mermaid
flowchart LR
    UNTRUSTED["Untrusted Inputs\nROMs (NSP/XCI/NSZ/NRO)\nGuest Code & Memory\nMaxwell Shaders & GPFIFO\nSave Files / Mods / LAN Packets"]
    TB{{"Trust Boundary\nBounds-Checked Parsers\nIsolated Guest Memory\nSandboxed Virtual FS\nValidated SPIR-V & IPC"}}
    HOST["Host System\nOS Filesystem\nVulkan / OpenGL Driver\nHost Audio / Input / Network"]

    UNTRUSTED --> TB --> HOST
```

### Primary Threats Addressed
1. **Malicious or Corrupt ROM / Container Inputs**: Crafted NSP, XCI, NCA, PFS0, NSO, NRO, NSZ/NCZ, or IPS headers attempting integer overflows, out-of-bounds reads, excessive memory allocation (zip/zstd bombs), or panics.
2. **Host Filesystem Escape (Path Traversal)**: Guest `fsp-srv` / save-data / SD-card / mod paths attempting `../`, absolute paths, drive prefixes, or symlink escapes outside the configured emulator data directory.
3. **Guest-to-Host Memory Corruption**: Guest AArch64/AArch32 code or GPU pushbuffers attempting to read/write host heap/stack memory outside the guest's mapped address space, or corrupting host Vulkan handles.
4. **Shader & GPU Driver Exploitation**: Malformed Maxwell shader binaries or out-of-bounds descriptor/vertex/index bindings crashing or exploiting the host Vulkan driver.
5. **Network / Supply-Chain Compromise**: MitM attacks on TLS networking, compromised third-party Rust dependencies, leaked credentials, or tampered release binaries.

## 2. Security Claims & Verifiable Evidence

### Claim 1: Memory Safety & Strictly Audited `unsafe` Surface
- **Design**: Written in memory-safe Rust (Edition 2024, MSRV 1.85). The root binary (`src/main.rs`) and untrusted-input parser crates (`ryujinx-libhac`, `ryujinx-graphics-shader`, `spv-generator`, `ryujinx-graphics-gal`, `ryujinx-graphics-texture`, `ryujinx-horizon-common`, `ryujinx-kernel`) enforce `#![deny(unsafe_code)]`.
- **Containment**: Where `unsafe` is unavoidable (JIT executable code allocation in `armeilleure`, guest memory mapping in `ryujinx-memory`/`ryujinx-cpu`, Vulkan/OpenGL FFI in `ryujinx-graphics-vulkan`/`opengl`, OS timers in `ryujinx-common`), every block is narrowly scoped and documented with an explicit `// SAFETY:` invariant comment.
- **Stack & Guard-Page Hardening**: Cranelift JIT compilation enables inline 4 KiB stack probing (`enable_probestack`, `probestack_strategy = "inline"`, `probestack_size_log2 = "12"`) on all compiled guest functions so large guest stack frames cannot jump past OS guard pages.
- **Evidence**: Enforced continuously by `cargo clippy --workspace --all-targets` (`#![deny(warnings)]`, `pedantic`, `nursery`) and CodeQL Rust security queries in [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) and [`.github/workflows/codeql.yml`](../.github/workflows/codeql.yml).

### Claim 2: Strict Input Validation on All Untrusted Boundaries
- **ROM & Firmware Parsers (`ryujinx-libhac`)**: All offsets, table counts, section sizes, and decompression lengths are validated using checked arithmetic (`checked_add`, `checked_mul`, `try_from`, slice `.get(...)`) before reading; invalid or corrupt containers return structured errors rather than panicking or reading out-of-bounds.
- **Virtual Filesystem Containment (`ryujinx-horizon` `fsp-srv` / `save_data`)**: Guest-supplied relative paths are normalized by stripping leading slashes and rejecting parent-directory (`..`), root, and prefix components before joining with the per-title save or SD-card root directory.
- **IPC & SVC Dispatch (`ryujinx-kernel`, `ryujinx-horizon`, `ryujinx-hle`)**: Every CMIF/TIPC command header, descriptor count, buffer span, and SVC argument is validated against guest address-space mappings (`space.is_mapped`) and bounds-checked before memory copies; malformed requests return Horizon OS error codes (`InvalidInHeader`, `InvalidAddress`, `InvalidSize`).
- **Vulkan Handle & Buffer Lifecycle Safety (`ryujinx-graphics-vulkan`)**: Every `VkImageView`, `VkBufferView`, and `VkSampler` is tracked in a `live_handles` registry and substituted with safe dummy resources if retired; destroyed buffers/pipelines/pools are deferred via `DeferredResource` until their submission fence retires; every buffer draw range is clamped to `[0, buf_size)`.
- **Shader Compilation (`ryujinx-graphics-shader`)**: Every Maxwell shader binary is translated to validated SPIR-V with bounds-checked instruction decoding and verified across 20,732 retail shaders with 0 crashes or panics.
- **Evidence**: 3,400+ automated unit, integration, and `proptest` property tests run in debug mode (with integer overflow checks & `debug_assertions` enabled) plus AddressSanitizer dynamic analysis in [`.github/workflows/security-analysis.yml`](../.github/workflows/security-analysis.yml).

### Claim 3: Modern Host Cryptography & Transport Security
- **TLS Networking**: Host TLS uses `rustls` 0.23 with the `ring` cryptographic backend (`TLS 1.2` + `TLS 1.3`, Perfect Forward Secrecy via ECDHE, authenticated encryption, and WebPKI certificate verification).
- **Cryptographically Secure Randomness (`spl` / `csrng`)**: Production Horizon `SecurePlatform` and `Csrng` (`crates/ryujinx-horizon/src/services/spl.rs`) draw unbiased entropy directly from the host OS CSPRNG via `rustls::crypto::ring::default_provider().secure_random` (with deterministic seeded constructors reserved exclusively for unit tests).
- **Console Decryption**: Switch content decryption uses audited pure-Rust/RustCrypto libraries (`aes`, `ctr`, `xts-mode`, `sha2`, `cmac`, `hmac`); no custom homegrown cryptographic primitives are used for host security.
- **Zero Embedded Secrets**: No Nintendo keys, firmware, passwords, or API tokens are embedded in the repository. GitHub Secret Scanning and Push Protection are enabled at the repository level.

### Claim 4: Supply-Chain Integrity & Automated Assurance
- **Dependency Control**: [`deny.toml`](../deny.toml) enforces allowed OSI-approved licenses, bans wildcard versions, restricts sources strictly to `crates.io`, and checks RustSec advisories; [`Cargo.lock`](../Cargo.lock) pins exact dependency hashes; [`.github/dependabot.yml`](../.github/dependabot.yml) monitors both `cargo` and `github-actions` updates weekly.
- **Workflow Hardening**: All GitHub Actions workflows enforce least-privilege `permissions:` blocks and pin third-party actions to full 40-character immutable commit SHAs.
- **Release Provenance**: Tagged SemVer releases build via [`.github/workflows/release.yml`](../.github/workflows/release.yml), publishing `SHA256SUMS.txt`, SPDX/CycloneDX SBOMs, and Sigstore/GitHub Artifact Build Provenance Attestations (`actions/attest-build-provenance`).
- **Continuous Security Auditing**: GitHub CodeQL (`+security-extended,security-and-quality`), OpenSSF Scorecard (`ossf/scorecard-action`), `cargo-deny`, and dynamic sanitizer/fuzzing analysis run continuously on `main` and pull requests.

## 3. Security Review Log

| Date | Scope Reviewed | Reviewer | Findings & Resolution |
| ---- | -------------- | -------- | --------------------- |
| 2026-12-16 | Full workspace static audit (CodeQL Rust/Python/Actions, Clippy pedantic+nursery, `cargo-deny` bans/licenses/sources/advisories, GitHub Secret Scanning) | `@RandyNorthrup` | Zero open CodeQL security alerts; zero high/critical RustSec advisories; enabled Secret Scanning + Push Protection, Dependabot alerts/updates, Private Vulnerability Reporting, and SHA-pinned GitHub Actions. |
| 2026-12-16 | `unsafe` & Vulkan memory lifecycle review (`ryujinx-graphics-vulkan/src/{buffer.rs, cb_pool.rs, device.rs, pipeline.rs, swapchain.rs}`) | `@RandyNorthrup` | Verified every `unsafe` block carries explicit `// SAFETY:` comments, buffer hazard tracking coalesces and prunes retired ranges without use-after-free, `live_handles` guards retired image/buffer views, and deferred resource destruction waits on GPU fence retirement. |
| 2026-12-16 | JIT stack safety & guest/host boundary review (`armeilleure`, `ryujinx-hle/src/exec.rs`, `ryujinx-horizon`) | `@RandyNorthrup` | Verified inline 4 KiB Cranelift `probestack` guards Windows/Unix stack growth, `dump_stuck_disasm` checks `space.is_mapped`, and HOS filesystem/save services confine paths inside per-title host directories. |
