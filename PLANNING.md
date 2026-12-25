# Ryujinx Rust Port -- Master Planning Document (Historical Archive: 2026-04-06 to 2026-12-13)

> **Historical Note**: This document preserves the original initial-port engineering plan from April–December 2026 (prior to Nintendo Switch 2 `Ounce` support, Switch 2 Big Picture Mode, Native 4K / 120 Hz, `compat.switchemu.dev`, and the `v0.4.0` dependency refresh that removed `chrono` and other unused crates). For current `v0.4.0+` architecture, supported crates, MSRV (`1.91`), and benchmarks, see [`README.md`](README.md), [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), and [`CHANGELOG.md`](CHANGELOG.md).

**Project**: Port Ryujinx Nintendo Switch Emulator from C#/.NET to Rust
**Created**: 2026-04-06
**Status**: Initial Port Complete (2026-12-13) -- all 31 workspace crates (root `ryujinx` binary + 30 crates in `crates/`) implemented, clippy-clean (`--workspace --all-targets` + `cpu-shadow`, 0 warnings), rustdoc-clean, 3,394 passed / 0 failed workspace tests, fat-LTO release binaries (`35 MB` `ryujinx`, `2.0 MB` `ryujinx-shader-tools`), certified against real Switch Firmware 22.1.0, `prod.keys`, 20,732-shader (67-title) retail corpus, and 59 real ROMs head-to-head vs latest C# **Ryubing Canary 1.4.8** (commit `cefc4b47`, .NET 10.0).
- **CPU & Kernel**: `armeilleure` AArch64 + AArch32/Thumb Cranelift JIT with lock-free flat `FastJitTable`, tiered Tier-0/Tier-1 background optimizing compiler, position-independent native PPTC (`pptc.bin`), host-thread preemptive `SysmoduleExecutor::run_threaded` with `KTimeManager` timeouts, `memfd`-backed physical memory aliasing (`svcMapMemory`/`svcUnmapMemory`).
- **Graphics**: Complete Maxwell GPU engine with full hardware channel reset defaults (`ChannelInitialization`, 377 3D + 14 2D regs), `ryujinx-graphics-shader` (**20,732/20,732 = 100.00%** on both SPIR-V and GLSL vs C# 99.23%/99.88%, faster and 5.2--6.5x less RAM), `ryujinx-graphics-vulkan` (batched command buffers, pipeline/renderpass/framebuffer caches, descriptor pools, quad-index expansion, native `VkSurfaceKHR` swapchain + FXAA/SMAA/Area/FSR 1.0 + opaque PNG screenshot readback), `ryujinx-graphics-opengl` (wired live via `--backend opengl` + `ThreadedRenderer<GlRenderer>`), `ryujinx-graphics-texture` (BCn/BC6H/BC7/ETC2/ASTC decoders + layout converters), and `ryujinx-shader-tools` CLI.
- **Media (Host1x / NVDEC / VIC)**: FFmpeg 8 H.264/VP8/VP9 hardware decode (including zero-delay VUI + VP9 compressed header reconstruction; verified live decoding Metroid Prime Remastered H.264 intro video), VIC block-linear/YUV/deinterlace/compositor, wired end-to-end through `/dev/nvhost-nvdec` & `/dev/nvhost-vic` ioctls + `mm:u` multimedia clock service.
- **Audio & Input**: `ryujinx-audio` (`cpal` live output + `libopus` with CMIF-exact `hwopus` out-arg packing + `AudioRenderer` with Q14 biquad/delay/reverb/reverb3d/limiter/compressor/splitter/sinks + 5ms `AudioOut` worker), `ryujinx-input` (`gilrs` gamepads + live keyboard/mouse/touch/motion + custom Pro keybindings + rumble into `hid` shared memory).
- **Content (`ryujinx-libhac` + HLE loaders)**: NSP, XCI, NSZ/NCZ (random-access `NCZBLOCK` + solid Zstd -- runs `.nsz` natively where C# Ryubing 1.4.8 fails), NRO (`ASET` icons/NACP/RomFS), NSO, AES-XTS, pure-Rust RSA-2048-PSS, IPS/IPS32 ExeFS patching, DLC `.nsp` (`aoc:u` + composite RomFS), and BKTR Base+Update layering (**57/57 = 100.0%** valid ROMs PASS vs C# **54/57 = 94.7%**; plus 3/3 BKTR updates verified).
- **Horizon OS Services (115 registered service ports)**: Core kernel/IPC/account/am/vi/fsp-srv/nvdrv/hid/audio/bluetooth/`mm:u`/`aoc:u` + real networking (`bsd:u`/`bsd:s`/`bsdcfg` host TCP/UDP sockets, `sfdnsres` host DNS, `nifm:*`, `nsd:*`, `ssl`/`ssl:s` via `rustls`, `ldn:*` UDP LAN discovery + TCP room multiplayer verified in 2-instance loopback E2E) + `mii:*`, `ldr:ro`/`ro:1`, `ncm`, `lr`, `nfp:*`/`nfc:user`, `nim`, `olsc:u`, `usb:hs`, `wlan:inf`, `es`.
- **Frontend, Localization & Tooling**: `clap` CLI + headless runner + native `winit` Vulkan/OpenGL window with live FPS/frametime HUD and hotkeys (`F8` screenshot, `F9` docked/handheld, `F10` mute, `F11` fullscreen) + production `iced` 0.14 GUI (dark/light themes, List & 4-col Grid views with NACP cover art, search/format/favorites filters, 7-tab Settings, P1--P8 Input + `gilrs` + keybinds editor, Content/Title Properties for BKTR updates/DLC/IPS mods/caches, Profiles & system diagnostics + C# `Config.json` migration), all 20 upstream Ryujinx locales (`assets/locales/Root.json`, 996 keys + `ryujinx-locale-macros`), Linux `.desktop`/icon/MIME packaging, GDB RSP TCP debugger (`ryujinx-hle::debugger`), and Criterion benchmarks (`cpu_jit`, `memory`, `shader_compile`).
**Roadmap**: Section 8 was restructured 2026-06-13 into dependency order for a
*bootable* 1:1 clone -- LibHac -> Kernel core -> CPU/kernel integration -> HLE IPC
-> FS -> firmware boot -> GPU/audio/input -> home menu -> gameplay -> hardening.
Every phase has an [E2E] gate; the boot path is validated against `temp/` keys+firmware.
**Last certification**: 2026-12-13 (fat-LTO `ryujinx` 35 MB + `ryujinx-shader-tools`
2.0 MB; 3,394 passed / 0 failed workspace tests; clippy clean across `--workspace --all-targets`
and `--features cpu-shadow`; rustdoc clean; 57/57 valid ROMs PASS vs 54/57 C# Ryubing Canary
1.4.8; 20,732/20,732 shaders PASS on SPIR-V + GLSL; 6/6 warm hardware Vulkan game benchmarks
faster & lower-RSS than C# with 0 crashes vs 2 C# crashes; see Section 16).
**Original Codebase**: `./ryujinx_original` and latest oracle `temp/ryubing_canary_1.4.8_src/` (C#, .NET 10.0, Ryubing Canary 1.4.8 commit `cefc4b47`)
**Rust Port Location**: `/home/randy/GitHub/ryujinx-rust`


# **Read and obey these rules**

**Always use caveman skill**
**Never use emoji icons or unicode characters in responses**
**Project agent rules live in `.github/instructions/` (e.g. caveman.instructions.md)**
**Refer back to the original CS code in `./ryujinx_original` often so you dont get off track**

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Architecture Overview](#2-architecture-overview)
3. [Rust Technology Stack](#3-rust-technology-stack)
4. [Workspace Crate Structure](#4-workspace-crate-structure)
5. [Dependency Mapping (C# to Rust)](#5-dependency-mapping-c-to-rust)
6. [Quality Gates and Tooling](#6-quality-gates-and-tooling)
7. [Testing Strategy](#7-testing-strategy)
8. [Milestones and Phases](#8-milestones-and-phases)
9. [Feature Checklist](#9-feature-checklist)
10. [Risk Register](#10-risk-register)
11. [Convention and Style Guide](#11-convention-and-style-guide)
12. [Build and CI Configuration](#12-build-and-ci-configuration)
13. [Distribution and Packaging](#13-distribution-and-packaging)
14. [Localization System](#14-localization-system)

---

## 1. Executive Summary

Ryujinx is a mature Nintendo Switch emulator comprising 39 C#/.NET projects
spanning CPU JIT compilation (ARM64 -> x86_64/ARM64 native), GPU emulation
(Maxwell-derived architecture) with Vulkan/OpenGL backends, audio (4 backends),
input handling, 46 HLE services, 14 Horizon kernel services, cross-platform
UI (Avalonia), video decoding (H.264/H.265/VP9), networking/LAN multiplayer,
and comprehensive platform support (Windows/macOS/Linux, x64/ARM64).

This document plans the complete port to Rust using the most modern stable
toolchain and proven-compatible crates. Every testable line of code will have
a corresponding test. All linting, typing, and quality gates are set to maximum
strictness with warnings treated as errors.

---

## 2. Architecture Overview

### Original C# Module Dependency Graph (Simplified)

```
ryujinx (main binary)
 +-- ryujinx-ui (Avalonia -> iced in Rust)
 +-- ryujinx-hle (High-Level Emulation)
 |    +-- ryujinx-horizon (Kernel/OS layer)
 |    +-- ryujinx-audio
 |    +-- ryujinx-cpu
 |    +-- ryujinx-graphics-gpu
 |    +-- ryujinx-graphics-host1x
 |    +-- ryujinx-graphics-nvdec
 |    +-- ryujinx-graphics-vic
 |    +-- ryujinx-memory
 |    +-- armeilleure (CPU JIT)
 +-- ryujinx-graphics-vulkan
 +-- ryujinx-graphics-opengl
 +-- ryujinx-audio-backends-* (SDL3, OpenAL, CoreAudio, SoundIO)
 +-- ryujinx-input
 +-- ryujinx-input-sdl3
```

### Rust Port Architecture Principles

1. **Cargo workspace** with one crate per original project
2. **Trait-based abstractions** replacing C# interfaces (GAL, audio, input)
3. **Feature flags** for platform-specific backends (not separate crates where avoidable)
4. **Zero unsafe outside clearly marked modules** (JIT codegen, memory mapping, FFI)
5. **No panics in library crates** -- `Result<T, E>` everywhere, `thiserror` for error types
6. **`#![deny(warnings)]`** in every crate
7. **`#![forbid(unsafe_code)]`** in every crate except those that genuinely need it

---

## 3. Rust Technology Stack

### Toolchain

| Component | Choice | Version | Rationale |
|-----------|--------|---------|-----------|
| Rust Compiler | rustc stable | 1.92.0+ | Latest stable, already installed |
| Build System | Cargo | 1.92.0+ | Standard Rust build tool |
| Workspace | Cargo workspace | -- | Multi-crate monorepo |
| Edition | 2024 | -- | Latest stable Rust edition |

### Core Crates (All Proven Stable)

| Domain | Crate | Version | Replaces (C#) |
|--------|-------|---------|---------------|
| **Error Handling** | `thiserror` | 2.x | Custom exceptions |
| **Error Propagation** | `anyhow` | 1.x | For binary/app crates only |
| **Logging** | `tracing` | 0.1.x | Ryujinx.Common.Logging |
| **Logging Subscriber** | `tracing-subscriber` | 0.3.x | Log output formatting |
| **Serialization** | `serde` + `serde_json` | 1.x / 1.x | Newtonsoft.Json, System.Text.Json |
| **CLI Parsing** | `clap` | 4.x | CommandLineParser |
| **Async Runtime** | `tokio` | 1.x | .NET async/await |
| **Configuration** | `config` | 0.15.x | Ryujinx.Common.Configuration |
| **Date/Time** | `chrono` | 0.4.x | System.DateTime |
| **Bitflags** | `bitflags` | 2.x | C# [Flags] enums |
| **Byte Order** | `byteorder` | 1.x | BinaryReader/Writer |
| **Byte Manipulation** | `bytes` | 1.x | Span<byte>, Memory<byte> |
| **Hash** | `xxhash-rust` | 0.8.x | System.IO.Hashing |
| **Regex** | `regex` | 1.x | System.Text.RegularExpressions |
| **Zip** | `zip` | 2.x | SharpZipLib |
| **Humanize** | `humantime` | 2.x | Humanizer |
| **UUID** | `uuid` | 1.x | System.Guid |
| **Crossbeam** | `crossbeam` | 0.8.x | Concurrent collections |
| **Parking Lot** | `parking_lot` | 0.12.x | Faster mutexes/rwlocks |
| **Num Traits** | `num-traits` | 0.2.x | Numeric conversions |
| **Derive More** | `derive_more` | 2.x | Boilerplate derives |
| **Static Assert** | `static_assertions` | 1.x | Compile-time checks |
| **Memmap** | `memmap2` | 0.9.x | Memory-mapped files |
| **MsgPack** | `rmp-serde` | 1.x | MsgPack.Cli |
| **CSV** | `csv` | 1.x | Sep CSV |

### Graphics Crates

| Domain | Crate | Version | Replaces (C#) |
|--------|-------|---------|---------------|
| **Vulkan Bindings** | `ash` | 0.38.x | Silk.NET.Vulkan |
| **Vulkan Memory** | `gpu-allocator` | 0.27.x | Manual VMA |
| **OpenGL Bindings** | `gl` | 0.14.x | OpenTK.Graphics |
| **OpenGL Context** | `glutin` | 0.32.x | SPB (OpenGL context) |
| **SPIR-V** | `spirv-builder` / `rspirv` | latest | Spv.Generator |
| **SPIR-V Cross** | `spirv-cross2` | 0.4.x | Shader translation |
| **Image Processing** | `image` | 0.25.x | SkiaSharp |
| **Window Creation** | `winit` | 0.31.x | Avalonia windowing |
| **Raw Window Handle** | `raw-window-handle` | 0.6.x | Platform window interop |

### Audio Crates

| Domain | Crate | Version | Replaces (C#) |
|--------|-------|---------|---------------|
| **Cross-Platform Audio** | `cpal` | 0.17.x | SDL3/OpenAL/CoreAudio/SoundIO |
| **Opus Codec** | `opus` or `audiopus` | latest | Concentus |
| **SDL3 (fallback)** | `sdl3` | 0.17.x | ppy.SDL3-CS |

### Input Crates

| Domain | Crate | Version | Replaces (C#) |
|--------|-------|---------|---------------|
| **Gamepad Input** | `gilrs` | 0.11.x | Ryujinx.Input.SDL3 |
| **SDL3 Input** | `sdl3` | 0.17.x | ppy.SDL3-CS input |
| **Keyboard/Mouse** | `winit` | 0.31.x | Avalonia input events |

### CPU / JIT Crates

| Domain | Crate | Version | Replaces (C#) |
|--------|-------|---------|---------------|
| **JIT Framework** | `cranelift` | 0.130.x | ARMeilleure CodeGen |
| **Cranelift Codegen** | `cranelift-codegen` | 0.130.x | ARM64/x86 backends |
| **Cranelift Module** | `cranelift-module` | 0.130.x | Module management |
| **Cranelift JIT** | `cranelift-jit` | 0.130.x | JIT compilation |
| **Cranelift Frontend** | `cranelift-frontend` | 0.130.x | IR construction |
| **Region** | `region` | 3.x | Memory protection |
| **Dynasmrt** | `dynasmrt` | 2.x | Alternate: inline ASM JIT |

### Video Decoding

| Domain | Crate | Version | Replaces (C#) |
|--------|-------|---------|---------------|
| **FFmpeg Bindings** | `ffmpeg-next` | 8.x | Ryujinx.Graphics.Nvdec.FFmpeg |

### Networking

| Domain | Crate | Version | Replaces (C#) |
|--------|-------|---------|---------------|
| **TCP/UDP** | `tokio::net` | 1.x | NetCoreServer |
| **NAT Traversal** | `igd-next` | 0.15.x | Open.NAT.Core |
| **TLS/SSL** | `rustls` | 0.23.x | System.Net.Security |
| **DNS** | `trust-dns-resolver` | 0.24.x | System.Net.Dns |
| **JWT** | `jsonwebtoken` | 9.x | Microsoft.IdentityModel.JsonWebTokens |

### UI Framework

| Domain | Crate | Version | Replaces (C#) |
|--------|-------|---------|---------------|
| **GUI Framework** | `iced` | 0.14.x | Avalonia UI |
| **File Dialogs** | `rfd` | 0.15.x | Avalonia file pickers |
| **SVG** | `resvg` | 0.44.x | Svg.Controls.Avalonia |
| **Dark/Light Theme** | `iced` built-in | -- | FluentAvaloniaUI |
| **Icons** | `iced_fonts` | latest | Projektanker.Icons |
| **Discord RPC** | `discord-rich-presence` | 0.2.x | DiscordRichPresence |

### Content / Filesystem

| Domain | Crate | Version | Replaces (C#) |
|--------|-------|---------|---------------|
| **NCA/LibHac** | Custom crate | -- | Ryujinx.LibHac (must be ported) |
| **Key Management** | Custom module | -- | LibHac key handling |

### Testing Crates

| Domain | Crate | Version | Replaces (C#) |
|--------|-------|---------|---------------|
| **Test Framework** | Built-in `#[test]` | -- | NUnit |
| **Test Harness** | `cargo-nextest` | latest | NUnit3TestAdapter |
| **Mocking** | `mockall` | 0.13.x | N/A (C# had no mocking) |
| **Property Testing** | `proptest` | 1.x | N/A (new addition) |
| **Coverage** | `cargo-llvm-cov` | latest | N/A |
| **Benchmarking** | `criterion` | 0.5.x | N/A (perf regression gate) |
| **Unicorn (CPU)** | `unicorn-engine` | 2.x | UnicornEngine.Unicorn |

### Quality / Linting

| Domain | Tool | Replaces |
|--------|------|----------|
| **Linter** | `clippy` (deny all warnings) | Roslyn analyzers |
| **Formatter** | `rustfmt` | dotnet format |
| **Audit** | `cargo-audit` | N/A |
| **Unsafe Check** | `cargo-geiger` | N/A |
| **MSRV Check** | `cargo-msrv` | N/A |
| **Dependency License** | `cargo-deny` | N/A |
| **Dead Code** | `#[deny(dead_code)]` | N/A |
| **Documentation** | `#[deny(missing_docs)]` | N/A |

---

## 4. Workspace Crate Structure

```
ryujinx-rust/
+-- Cargo.toml                       (workspace root)
+-- PLANNING.md                      (this document)
+-- CHANGELOG.md                     (progress tracking)
+-- README.md
+-- LICENSE.txt
+-- rust-toolchain.toml              (pin stable toolchain)
+-- rustfmt.toml                     (formatting rules)
+-- clippy.toml                      (clippy config)
+-- deny.toml                        (cargo-deny config)
+-- .cargo/
|   +-- config.toml                  (RUSTFLAGS, profile settings)
+-- assets/
|   +-- locales/                     (JSON translation files)
|   +-- icons/                       (SVG icons)
|   +-- fonts/                       (JetBrains Mono, etc.)
|   +-- shaders/                     (SPIR-V / GLSL embedded shaders)
|   +-- images/                      (UI images)
+-- distribution/
|   +-- linux/
|   +-- macos/
|   +-- windows/
|   +-- legal/
+-- crates/
|   +-- ryujinx-common/              (Ryujinx.Common)
|   |   +-- src/
|   |   |   +-- lib.rs
|   |   |   +-- logging/
|   |   |   +-- configuration/
|   |   |   +-- collections/
|   |   |   +-- memory/
|   |   |   +-- pools/
|   |   |   +-- precise_sleep/
|   |   |   +-- system_interop/
|   |   |   +-- extensions/
|   |   |   +-- graphics_driver/
|   |   |   +-- hash.rs
|   |   |   +-- title_ids.rs
|   |   +-- Cargo.toml
|   +-- ryujinx-memory/              (Ryujinx.Memory)
|   |   +-- src/
|   |   |   +-- lib.rs
|   |   |   +-- tracking/
|   |   |   +-- range/
|   |   |   +-- memory_block.rs
|   |   |   +-- sparse_memory_block.rs
|   |   |   +-- page_table.rs
|   |   |   +-- memory_management.rs
|   |   |   +-- platform/             (unix.rs, windows.rs)
|   |   +-- Cargo.toml
|   +-- armeilleure/                  (ARMeilleure - CPU JIT)
|   |   +-- src/
|   |   |   +-- lib.rs
|   |   |   +-- decoders/             (ARM64/ARM32/Thumb instruction decoders)
|   |   |   +-- instructions/         (instruction emitters -> IR)
|   |   |   +-- intermediate_repr/    (platform-independent IR)
|   |   |   +-- codegen/
|   |   |   |   +-- arm64/            (ARM64 native backend)
|   |   |   |   +-- x86/              (x86_64 native backend)
|   |   |   +-- translation/          (binary translation orchestration)
|   |   |   +-- state/                (CPU state management)
|   |   |   +-- memory/               (JIT memory management)
|   |   |   +-- signal/               (signal handling)
|   |   |   +-- native/               (platform FFI)
|   |   |   +-- optimizations.rs
|   |   |   +-- statistics.rs
|   |   |   +-- allocators.rs
|   |   +-- Cargo.toml
|   +-- ryujinx-cpu/                  (Ryujinx.Cpu)
|   |   +-- src/
|   |   |   +-- lib.rs
|   |   |   +-- address_space.rs
|   |   |   +-- signal/
|   |   +-- Cargo.toml
|   +-- ryujinx-graphics-gal/        (Ryujinx.Graphics.GAL)
|   |   +-- src/
|   |   |   +-- lib.rs
|   |   |   +-- traits.rs             (IRenderer, IPipeline, ITexture, etc.)
|   |   |   +-- enums.rs              (Format, PrimitiveTopology, etc.)
|   |   |   +-- multithreading/
|   |   +-- Cargo.toml
|   +-- ryujinx-graphics-gpu/        (Ryujinx.Graphics.Gpu)
|   |   +-- src/
|   |   |   +-- lib.rs
|   |   |   +-- engine/
|   |   |   +-- image/
|   |   |   +-- shader/
|   |   |   +-- synchronization/
|   |   |   +-- gpu_context.rs
|   |   |   +-- gpu_channel.rs
|   |   +-- Cargo.toml
|   +-- ryujinx-graphics-device/     (Ryujinx.Graphics.Device)
|   |   +-- src/
|   |   |   +-- lib.rs
|   |   |   +-- device_memory_manager.rs
|   |   +-- Cargo.toml
|   +-- ryujinx-graphics-shader/     (Ryujinx.Graphics.Shader)
|   |   +-- src/
|   |   |   +-- lib.rs
|   |   |   +-- ...                    (Maxwell -> GLSL/SPIR-V)
|   |   +-- Cargo.toml
|   +-- ryujinx-graphics-texture/    (Ryujinx.Graphics.Texture)
|   |   +-- src/
|   |   |   +-- lib.rs
|   |   |   +-- ...                    (texture format conversion)
|   |   +-- Cargo.toml
|   +-- ryujinx-graphics-vulkan/     (Ryujinx.Graphics.Vulkan)
|   |   +-- src/
|   |   |   +-- lib.rs
|   |   |   +-- ...                    (Vulkan backend impl)
|   |   |   +-- effects/              (FXAA, SMAA, FSR)
|   |   +-- shaders/                   (embedded .spv files)
|   |   +-- Cargo.toml
|   +-- ryujinx-graphics-opengl/     (Ryujinx.Graphics.OpenGL)
|   |   +-- src/
|   |   |   +-- lib.rs
|   |   |   +-- ...                    (OpenGL backend impl)
|   |   |   +-- effects/              (FXAA, SMAA, FSR)
|   |   +-- shaders/                   (embedded .glsl files)
|   |   +-- Cargo.toml
|   +-- ryujinx-graphics-host1x/     (Ryujinx.Graphics.Host1x)
|   |   +-- src/lib.rs
|   |   +-- Cargo.toml
|   +-- ryujinx-graphics-nvdec/      (Ryujinx.Graphics.Nvdec)
|   |   +-- src/
|   |   |   +-- lib.rs
|   |   |   +-- ffmpeg/               (FFmpeg H.264/H.265)
|   |   |   +-- vp9/                  (VP9 decoder)
|   |   +-- Cargo.toml
|   +-- ryujinx-graphics-vic/        (Ryujinx.Graphics.Vic)
|   |   +-- src/lib.rs
|   |   +-- Cargo.toml
|   +-- ryujinx-graphics-video/      (Ryujinx.Graphics.Video)
|   |   +-- src/lib.rs
|   |   +-- Cargo.toml
|   +-- ryujinx-graphics-renderdoc/  (Ryujinx.Graphics.RenderDocApi)
|   |   +-- src/lib.rs
|   |   +-- Cargo.toml
|   +-- spv-generator/               (Spv.Generator)
|   |   +-- src/lib.rs
|   |   +-- Cargo.toml
|   +-- ryujinx-audio/               (Ryujinx.Audio)
|   |   +-- src/
|   |   |   +-- lib.rs
|   |   |   +-- backends/             (trait + platform backends via features)
|   |   |   +-- renderer/
|   |   |   +-- output/
|   |   |   +-- input/
|   |   |   +-- integration/
|   |   |   +-- common/
|   |   +-- Cargo.toml
|   +-- ryujinx-input/               (Ryujinx.Input + Ryujinx.Input.SDL3)
|   |   +-- src/
|   |   |   +-- lib.rs
|   |   |   +-- hid/
|   |   |   +-- backends/
|   |   |   |   +-- sdl3.rs
|   |   |   |   +-- gilrs.rs
|   |   +-- Cargo.toml
|   +-- ryujinx-hle/                  (Ryujinx.HLE)
|   |   +-- src/
|   |   |   +-- lib.rs
|   |   |   +-- hos/
|   |   |   |   +-- services/         (46 HLE services below)
|   |   |   |   |   +-- account/
|   |   |   |   |   +-- apm/
|   |   |   |   |   +-- arp/
|   |   |   |   |   +-- bgtc/
|   |   |   |   |   +-- bluetooth/
|   |   |   |   |   +-- bluetooth_manager/
|   |   |   |   |   +-- caps/
|   |   |   |   |   +-- cec/
|   |   |   |   |   +-- ectx/
|   |   |   |   |   +-- erpt/
|   |   |   |   |   +-- es/
|   |   |   |   |   +-- eupld/
|   |   |   |   |   +-- fatal/
|   |   |   |   |   +-- fs/
|   |   |   |   |   +-- grc/
|   |   |   |   |   +-- hid/
|   |   |   |   |   +-- ldn/
|   |   |   |   |   +-- loader/
|   |   |   |   |   +-- mig/
|   |   |   |   |   +-- mii/
|   |   |   |   |   +-- mnpp/
|   |   |   |   |   +-- ncm/
|   |   |   |   |   +-- news/
|   |   |   |   |   +-- nfc/
|   |   |   |   |   +-- ngct/
|   |   |   |   |   +-- nifm/
|   |   |   |   |   +-- nim/
|   |   |   |   |   +-- notification/
|   |   |   |   |   +-- npns/
|   |   |   |   |   +-- ns/
|   |   |   |   |   +-- nv/
|   |   |   |   |   +-- olsc/
|   |   |   |   |   +-- pcie/
|   |   |   |   |   +-- pctl/
|   |   |   |   |   +-- pcv/
|   |   |   |   |   +-- pm/
|   |   |   |   |   +-- ptm/
|   |   |   |   |   +-- ro/
|   |   |   |   |   +-- sdb/
|   |   |   |   |   +-- settings/
|   |   |   |   |   +-- sm/
|   |   |   |   |   +-- sockets/
|   |   |   |   |   +-- spl/
|   |   |   |   |   +-- ssl/
|   |   |   |   |   +-- surface_flinger/
|   |   |   |   |   +-- time/
|   |   |   |   |   +-- vi/
|   |   |   |   +-- applets/
|   |   |   +-- loaders/
|   |   |   +-- file_system/
|   |   |   +-- debugger/             (GDB remote debug)
|   |   |   +-- switch.rs
|   |   |   +-- performance_statistics.rs
|   |   +-- Cargo.toml
|   +-- ryujinx-horizon/             (Ryujinx.Horizon)
|   |   +-- src/
|   |   |   +-- lib.rs
|   |   |   +-- sdk/
|   |   |   +-- arp/
|   |   |   +-- audio/
|   |   |   +-- bcat/
|   |   |   +-- friends/
|   |   |   +-- hshl/
|   |   |   +-- ins/
|   |   |   +-- lbl/
|   |   |   +-- log_manager/
|   |   |   +-- mm_nv/
|   |   |   +-- ngc/
|   |   |   +-- ovln/
|   |   |   +-- prepo/
|   |   |   +-- psc/
|   |   |   +-- ptm/
|   |   |   +-- sm/
|   |   |   +-- srepo/
|   |   |   +-- usb/
|   |   |   +-- wlan/
|   |   +-- Cargo.toml
|   +-- ryujinx-horizon-common/      (Ryujinx.Horizon.Common)
|   |   +-- src/lib.rs
|   |   +-- Cargo.toml
|   +-- ryujinx-libhac/              (Port of LibHac -- NCA/keys/FS)
|   |   +-- src/
|   |   |   +-- lib.rs
|   |   |   +-- nca/
|   |   |   +-- keys/
|   |   |   +-- fs/
|   |   |   +-- crypto/
|   |   +-- Cargo.toml
|   +-- ryujinx-sdl3-common/         (Ryujinx.SDL3.Common)
|   |   +-- src/lib.rs
|   |   +-- Cargo.toml
|   +-- ryujinx-shader-tools/        (Ryujinx.ShaderTools)
|   |   +-- src/main.rs
|   |   +-- Cargo.toml
+-- src/
|   +-- main.rs                       (Binary entry point)
|   +-- app.rs                        (Application bootstrap)
+-- tests/                            (Integration tests)
|   +-- cpu/                          (ARM instruction validation vs Unicorn)
|   +-- memory/                       (Memory management tests)
|   +-- audio/
|   +-- graphics/
|   +-- hle/
+-- benches/                          (Criterion benchmarks)
|   +-- cpu_jit.rs
|   +-- memory.rs
|   +-- shader_compile.rs
```

---

## 5. Dependency Mapping (C# to Rust)

| C# Package | Rust Crate | Notes |
|-------------|-----------|-------|
| Avalonia 11.3 | `iced` 0.14 | Elm-architecture GUI; cross-platform |
| FluentAvaloniaUI | `iced` theming | Built-in theme support |
| CommunityToolkit.Mvvm | N/A | `iced` uses Elm architecture, not MVVM |
| Silk.NET.Vulkan 2.22 | `ash` 0.38 | Low-level Vulkan bindings |
| OpenTK.Graphics 4.8 | `gl` 0.14 + `glutin` 0.32 | OpenGL bindings + context |
| OpenTK.Audio.OpenAL 4.8 | `cpal` 0.17 | Cross-platform audio (all backends) |
| ppy.SDL3-CS | `sdl3` 0.17 | SDL3 for input/audio fallback |
| Newtonsoft.Json 13.0 | `serde_json` 1.x | JSON serialization |
| CommandLineParser 2.9 | `clap` 4.x | CLI argument handling |
| DiscordRichPresence 1.6 | `discord-rich-presence` 0.2 | Discord integration |
| Microsoft.IO.RecyclableMemoryStream | `bytes` 1.x + custom pool | Memory pooling |
| MsgPack.Cli 1.0 | `rmp-serde` 1.x | MessagePack serialization |
| NetCoreServer 8.0 | `tokio::net` | Async TCP/UDP |
| Open.NAT.Core 2.1 | `igd-next` 0.15 | UPnP/NAT traversal |
| SharpZipLib 1.4 | `zip` 2.x | ZIP handling |
| SkiaSharp 2.88 | `image` 0.25 + `resvg` 0.44 | Image processing |
| Concentus 2.2 | `audiopus` or `opus` crate | Opus codec |
| DynamicData 9.4 | `tokio::sync::watch` | Reactive data streams |
| Humanizer 2.14 | `humantime` 2.x | Human-friendly formatting |
| securifybv.ShellLink | Platform-specific code | Windows shortcut creation |
| Sep 0.11 | `csv` 1.x | CSV parsing |
| SPB 0.0.4 | `glutin` 0.32 | OpenGL context creation |
| Microsoft.CodeAnalysis (Roslyn) | `proc-macro2` + `syn` + `quote` | Code generation (proc macros) |
| Ryujinx.LibHac 0.21 | Custom `ryujinx-libhac` crate | Must be ported from scratch |
| UnicornEngine 2.0 | `unicorn-engine` 2.x | CPU instruction testing |
| NUnit 3.13 | Built-in `#[test]` + `cargo-nextest` | Test framework |

---

## 6. Quality Gates and Tooling

### Clippy Configuration (clippy.toml + Cargo.toml)

All Clippy lint groups set to **deny**:

```toml
# In each crate's lib.rs / main.rs:
#![deny(warnings)]
#![deny(clippy::all)]
#![deny(clippy::pedantic)]
#![deny(clippy::nursery)]
#![deny(clippy::cargo)]
#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
#![deny(unsafe_code)]  // except in explicitly unsafe crates
```

Crates that require `unsafe`:
- `armeilleure` (JIT code generation, native code execution)
- `ryujinx-memory` (mmap, platform memory management)
- `ryujinx-cpu` (signal handling, address space manipulation)
- `ryujinx-graphics-vulkan` (FFI with ash)
- `ryujinx-graphics-opengl` (FFI with gl)
- `ryujinx-audio` (FFI with audio backends)
- `ryujinx-sdl3-common` (FFI with SDL3)

These crates use:
```rust
#![deny(warnings)]
#![deny(clippy::all)]
#![deny(clippy::pedantic)]
#![deny(clippy::nursery)]
#![deny(clippy::cargo)]
#![deny(missing_docs)]
// #![allow(unsafe_code)] -- only in modules that need it with SAFETY comments
```

### Rustfmt Configuration (rustfmt.toml)

```toml
edition = "2024"
max_width = 100
tab_spaces = 4
use_field_init_shorthand = true
use_try_shorthand = true
imports_granularity = "Crate"
group_imports = "StdExternalCrate"
reorder_imports = true
reorder_modules = true
format_code_in_doc_comments = true
format_macro_matchers = true
format_strings = true
normalize_comments = true
normalize_doc_attributes = true
wrap_comments = true
```

### Cargo Deny Configuration (deny.toml)

```toml
[advisories]
vulnerability = "deny"
unmaintained = "warn"
yanked = "deny"

[licenses]
unlicensed = "deny"
allow = ["MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC", "Zlib", "MPL-2.0"]

[bans]
multiple-versions = "warn"
wildcards = "deny"

[sources]
unknown-registry = "deny"
unknown-git = "deny"
allow-registry = ["https://github.com/rust-lang/crates.io-index"]
```

### Build Configuration (.cargo/config.toml)

```toml
[build]
rustflags = ["-D", "warnings"]

[profile.dev]
# Keep debug builds fast
opt-level = 0
debug = true

[profile.release]
opt-level = 3
lto = "fat"
codegen-units = 1
strip = "symbols"
panic = "abort"

[profile.test]
opt-level = 1  # Faster test execution

[profile.bench]
inherits = "release"
debug = true  # For profiling
```

### Pre-commit Checks

Every commit runs:
1. `cargo fmt --check` -- formatting
2. `cargo clippy --all-targets --all-features -- -D warnings` -- linting
3. `cargo test --all` -- tests pass
4. `cargo doc --no-deps` -- documentation builds
5. `cargo deny check` -- license/advisory compliance
6. `cargo audit` -- security vulnerability check

---

## 7. Testing Strategy

### Test Coverage Requirements

- **Target: 100% of testable lines** (as close as architecture allows)
- **Minimum enforced: 90% per crate** (via CI gate)
- **Coverage tool: `cargo-llvm-cov`** with LCOV output

### Test Types by Crate

| Crate | Unit Tests | Integration Tests | Property Tests | Benchmarks |
|-------|-----------|-------------------|---------------|------------|
| ryujinx-common | Yes | -- | Yes (collections) | -- |
| ryujinx-memory | Yes | Yes (platform) | Yes (ranges) | Yes |
| armeilleure | Yes | Yes (vs Unicorn) | Yes (instruction fuzzing) | Yes (JIT perf) |
| ryujinx-cpu | Yes | Yes | -- | Yes |
| ryujinx-graphics-gal | Yes | -- | -- | -- |
| ryujinx-graphics-gpu | Yes | Yes | -- | -- |
| ryujinx-graphics-shader | Yes | Yes | Yes (shader fuzzing) | Yes |
| ryujinx-graphics-texture | Yes | Yes | Yes (format round-trips) | Yes |
| ryujinx-graphics-vulkan | Yes | Yes (requires GPU) | -- | -- |
| ryujinx-graphics-opengl | Yes | Yes (requires GPU) | -- | -- |
| ryujinx-graphics-nvdec | Yes | Yes | -- | -- |
| ryujinx-audio | Yes | Yes | -- | -- |
| ryujinx-input | Yes | -- | -- | -- |
| ryujinx-hle | Yes | Yes (per service) | -- | -- |
| ryujinx-horizon | Yes | Yes | -- | -- |
| ryujinx-libhac | Yes | Yes | Yes (crypto round-trips) | -- |
| spv-generator | Yes | Yes | Yes (SPIR-V validation) | -- |

### CPU Instruction Testing (Critical Path)

The original project uses Unicorn Engine to validate ARM instruction emulation.
We replicate this exactly:

1. `unicorn-engine` Rust crate for reference execution
2. Test each ARM64 instruction class against Unicorn output
3. Test each ARM32 instruction class against Unicorn output
4. Fuzz testing with `proptest` for register state combinations
5. SIMD instruction validation (25+ variants)
6. Condition flags verification for every ALU operation

### GPU Shader Testing

1. Compile Maxwell shaders -> SPIR-V and validate with `spirv-val`
2. Round-trip tests: Maxwell -> GLSL -> compile -> verify
3. Post-processing effects: visual regression tests (pixel comparison)

### HLE Service Testing

Each of the 46 HLE services gets:
1. IPC message serialization/deserialization tests
2. Service command dispatch tests
3. State management tests
4. Error handling path tests

---

## 8. Milestones and Phases

**Read and obey these rules**
**Always use caveman skill**
**Never use emoji icons or unicode characters in responses**
**Always read copilot-instructions.md**
**Refer back to the original CS project and planning.md often so you dont get off track**

---
### Phase 0: Project Setup and Infrastructure [M0]
**Goal**: Fully scaffolded workspace with all tooling installed and configured

- [x] M0.1: Create Cargo workspace with all 28+ crate stubs
- [x] M0.2: Install and configure Rust stable toolchain
- [x] M0.3: Configure rustfmt, clippy, cargo-deny, cargo-audit
- [x] M0.4: Set up .cargo/config.toml with strict warning flags
- [x] M0.5: Create rust-toolchain.toml pinning stable version
- [x] M0.6: Add all external crate dependencies to Cargo.toml files
- [x] M0.7: Create CI pipeline (`.github/workflows/ci.yml`): fmt + clippy + build + test + doc gates, cargo-deny (bans/licenses/sources) gating, advisories informational, weekly schedule to catch stable-toolchain drift. (Coverage gate not yet wired -- see test-density gap.)
- [x] M0.8: Verify `cargo build` and `cargo test` pass on empty workspace
- [x] M0.9: Initialize CHANGELOG.md

### Phase 1: Foundation Layer [M1]
**Goal**: Core utilities and memory management operational and fully tested

- [x] M1.1: Port `ryujinx-common` -- logging, configuration, collections, utilities (205 tests, 0 clippy errors)
- [x] M1.2: Port `ryujinx-memory` -- memory blocks, page tables, tracking, platform-specific memory management (Unix/Windows) (147 tests, 0 clippy errors)
- [x] M1.3: Port `ryujinx-horizon-common` -- kernel structures and constants (63 tests + 1 doctest, 0 clippy errors)
- [x] M1.4: Write comprehensive tests for all Phase 1 crates (415 tests + 1 doctest total, 0 clippy errors)
- [x] M1.5: Write benchmarks for memory operations (18 benchmarks across 6 categories)
- [x] M1.6: Validate cross-platform compilation (Linux x86_64, Linux aarch64, macOS x86_64, macOS aarch64, Windows x86_64) -- fixed macOS `base_flags()` const fn, added `Win32_System_SystemInformation` feature

### Phase 2: CPU Emulation Core [M2]
**Goal**: ARM instruction decoding, IR, and JIT compilation working

- [x] M2.1: Port ARM64 instruction decoders (70+ instruction types)
- [x] M2.2: Port ARM32 instruction decoders (40+ instruction types + Thumb)
- [x] M2.3: Port Intermediate Representation (IR) system
- [x] M2.4: Port instruction emitters (ARM -> IR) -- ALL 51 emitter files ported (50 C# files + 1 extra SimdArithmeticFp split). Includes: state types (12 files, 18 tests), EmitterContext (21 tests), ArmEmitterContext (9 tests), InstEmitHelper (22 tests), InstEmitAluHelper (22 tests), all ALU/Flow/Mul/Hash/Exception/System/Memory/SIMD emitters for A64+A32+Thumb. Remaining non-emitter files: NativeInterface, CryptoHelper, MathHelper, SoftFallback (8 files), SoftFloat (8 files)
- [x] M2.4a: Port remaining instruction support files -- CryptoHelper (AES tables + 6 functions), MathHelper (f32/f64 math helpers), SoftFallback (9 files: polynomial, AES, count, CRC32, saturation, SHA-1, SHA-256, shift-right-imm, table), SoftFloat (8 files: base infrastructure, fp16/fp32/fp64 operations, 4 conversion files fp16<->fp32/fp64), NativeInterface (thread-local runtime bridge with TranslatorRef trait + MemoryManager trait), Memory module (MemoryManager/JitMemoryBlock/JitMemoryAllocator traits, MemoryManagerType enum, InvalidAccessError), ExecutionContext (fpcr/fpsr/is_aarch32 + rounding_mode helper)
- [x] M2.5: Implement x86_64 codegen backend (using Cranelift or custom)
- [x] M2.6: Implement ARM64 codegen backend (for Apple Silicon / ARM servers) -- Extracted shared `cranelift_lowering` module (architecture-independent IR lowering to Cranelift IR), refactored x86 to thin wrapper, created arm64 thin wrapper. Both backends use `cranelift_native::builder()` for host ISA detection. 11 codegen tests (5 shared + 3 x86 + 3 arm64), 364 total tests passing.
- [x] M2.7: Port binary translation orchestration -- Compiler pass dispatcher (tail-merge + dominance/SSA + register-to-local + Cranelift codegen dispatch), Dominance (Rice dominator algorithm + dominance frontiers), RegisterToLocal rename pass, TranslatorCache (RwLock + BTreeMap address-range cache), TranslatorQueue (Condvar-based thread-safe rejit queue), GuestFunction/RejitRequest/DelegateInfo support types. 7 new modules, 20 new tests, 383 total tests passing. Fixed Cranelift TrapCode::unwrap_user(0)->1.
- [x] M2.8: Port CPU state management -- NativeContext (repr(C) heap-allocated CPU state with register/flag/TPIDR/counter/exclusive/dispatch fields, offset computation for JIT), Counter trait, ExceptionCallback/ExceptionCallbackNoArgs type aliases, TranslatedFunction + WrapperFunction (compiled guest code wrapper with atomic call counter). 5 new modules (native_context, counter, exception_callback in state/; translated_function in translation/), 11 new tests, 394 total tests passing.
- [x] M2.9: Port signal handling and JIT memory management -- JIT code cache (CacheMemoryAllocator first-fit free-list, CacheEntry metadata, JitCache thread-safe RWX mmap regions with map/unmap/try_find, JitCacheInvalidation ARM64 icache flush), Common module (AddressTable multi-level radix tree with lazy page allocation, AddressTableLevel/presets for 32/64-bit dense+sparse configs, EntryTable page-based stable-index allocator, Counter instrumentation wrapper with Drop-based free), Signal module stub. 11 new files, 23 new tests, 417 total tests passing.
- [x] M2.10: Port `ryujinx-cpu` (address spaces, execution context) -- CpuEngine/CpuContext traits (factory + execution + cache invalidation + disk cache), ExecutionContext trait (full register file: 32 GPRs, 32 V128 SIMDs, PSTATE, FPCR/FPSR, TPIDR, debug PC, interrupt/stop/step), ExceptionCallbacks (interrupt/break/step/supervisor/undefined with Arc-wrapped closures), TickSource trait + DefaultTickSource impl (Instant-based with scalar/suspend/resume, extends armeilleure Counter), LoadState/DiskCacheLoadState/DummyDiskCacheLoadState, MemoryHelper (fill_with_zeros, read/write_val, read_ascii_string generics over VirtualMemoryManager). 5 new files in ryujinx-cpu, 4 new tests, 421 total tests passing.
- [x] M2.11: Validate ALL instructions against Unicorn Engine -- UnicornAArch64 test harness (Unicorn AArch64 wrapper with code/data memory regions, GP/SIMD/NZCV/FPCR/FPSR register access, single and multi-opcode execution), 60 instruction validation tests across 10 categories: ALU immediate (ADD/ADDS/SUB/SUBS 32/64-bit with flag checks), ALU register (ADD/SUB/AND/ORR/EOR with shifted forms), multiply/divide (MADD/MUL/SDIV/UDIV incl div-by-zero), move (MOVZ/MOVN/MOVK with shifts), conditional select (CSEL/CSINC with flag conditions), bitfield (UBFM-LSR/LSL, SBFM-ASR), SIMD/FP (FADD/FSUB/FMUL/FDIV f32/f64, FMOV, FCMP with flags, FCVTZS, SCVTF), SIMD vector (ADD.4S, DUP, EOR.16B), memory (STR/LDR X/W/B, STP/LDP), branches (CBZ/CBNZ), system (NOP/REV/CLZ/RBIT), decoder validation (ADC/SBC/MADD/MSUB/EXTR). 60 new tests, 916 total tests passing.
- [x] M2.12: Fuzz-test instruction decoder with proptest -- 23 property-based tests: core safety (decode_never_panics over full u32 space, raw_opcode_roundtrips, address_preserved, register_size_valid), register bounds (AluImm/AluRs/AluRx/Mul/Csel/MemImm/MemPair/SimdReg/SimdShImm fields 0..=31), structural invariants (inst_name_is_valid, decode_is_deterministic), targeted instruction family fuzzing (add_sub_imm, logical_shifted_reg, dp1src, ldst_uimm, simd_3same), edge cases (all-zeros, all-ones, NOP). Found and fixed 3 bugs in bit_utils.rs: fill_with_ones overflow at bits=63 (1_i64 << 63 wraps to i64::MIN, subtract 1 panics), rotate_right underflow when shift >= size, replicate infinite loop when size=0. 23 new tests, 939 total tests passing.
- [x] M2.13: JIT performance benchmarks vs C# baseline -- 28 criterion benchmarks across 6 groups: decoder (table_construction ~1.7ms, decode_single_add ~10ns, decode_single_undefined ~5.7ns, decode_representative_mix 26 opcodes ~229ns, decode_sequential_256 ~2.4us), compiler (compile_minimal_return/optimize/ssa/medium_cq ~15us for minimal Return CFG), address_table (construction_64bit ~18us, lookup_cold 16 addrs ~8.4us, lookup_warm_256 ~5.3us), entry_table (allocate_sequential_100 ~1.6us, allocate_free_cycle ~1.1us, get_set_value_100 ~2.2us), cache_allocator (sequential_100 ~144ns, fragmented ~157ns, varied_sizes ~217ns), soft_float (f32 add/mul/div soft ~4-5ns vs native ~0.8ns = 5-6x overhead, f64 add/mul soft ~3.4ns vs native ~0.8ns = 4x overhead, denormal f32_add soft ~5.6ns vs native ~0.8ns = 7x). Made instructions::soft_float module pub with #[allow(missing_docs)]. All 939 tests still passing.

### Phase 3: Graphics Infrastructure [M3]
**Goal**: Graphics Abstraction Layer and shader compilation working

- [x] M3.1: Port `ryujinx-graphics-gal` -- all traits (IRenderer, IPipeline, ITexture, etc.) and enums
  - Ported 30 enums + 3 bitflags (enums.rs), 148-variant Format enum with 14 methods (format.rs), ~25 value types including Capabilities (types.rs), 9 core traits (traits.rs)
  - 33 tests covering Format methods, enum helpers, extents/mip math, handles, descriptors
- [x] M3.2: Port `spv-generator` -- SPIR-V binary generation
  - Thin wrapper around rspirv 0.12 / spirv 0.3 crates (which cover ~85% of C# Spv.Generator)
  - Module struct wrapping rspirv::dr::Builder with C#-compatible API surface (~100 methods)
  - Constant deduplication via HashMap (rspirv only deduplicates types)
  - GlslOp enum (81 GLSL.std.450 opcodes) with typed unary/binary/ternary helper methods
  - Re-exports spirv/rspirv types so downstream crates need not depend on them directly
  - OpenCL grammar skipped (unused by shader compiler)
  - 4 tests: minimal module creation, constant dedup, GLSL helpers, type dedup
- [x] M3.3: Port `ryujinx-graphics-shader` -- Maxwell shader -> GLSL/SPIR-V
  - IR layer: Instruction bitflags (75 opcodes), AggregateType, StorageKind, IoVariable, TextureFlags, SamplerType, TextureFormat
  - Structured IR: AstArena (arena-allocated AST), AstNodeData (Block/Operation/TextureOperation/Assignment/Comment/Operand), control flow (If/DoWhile/Else/ElseIf/Main), StructuredFunction, StructuredProgramInfo, ShaderProperties
  - Translation pipeline: EmitterContext (~1500 lines, 80+ instruction emit helpers + TranslationOptions + AttributeUsage + ResourceManager ownership), TranslatorContext, ShaderDefinitions (with imap_types), AttributeUsage, HostCapabilities, ResourceReservations
  - SPIR-V codegen: generator (block visitor with if/else/do-while structured control flow), declarations (I/O vars, per-vertex structs, UBOs, textures/images), instructions (~900 lines, 60+ opcodes + full texture/image codegen), type system, enum conversion, I/O map
  - GLSL codegen: generator, declarations, instructions (~950 lines, call/op/special dispatch + full texture/image codegen), type conversion, number formatting
  - Transform passes: texture_pass, global_to_storage, vertex_to_compute, geometry_to_compute (all wired, core logic ported)
  - Optimization stubs: dead_code_elimination, simplification, constant_folding, ssa (require def-use chains, deferred to M3.8)
  - ResourceManager wired into EmitterContext (ownership transfer pattern), all texture/surface/memory binding stubs resolved
  - TargetApi checks wired (2 stubs), AttributeUsage wired (3 stubs: is_used_output_attribute, get_free_user_attribute, layer_output_attribute), ImapTypes perspective interpolation wired (1 stub)
  - 82 tests, build clean, clippy clean
  - Remaining 25 stubs: upstream C# TODOs (CC/X flags, SAT, barrier modes, GPU register, two-sided rendering, fog), complex infra (PrepareForReturn ~200 lines, GLSL Load/Store dispatch, TFB output components, flow control push_info)
- [x] M3.4: Port `ryujinx-graphics-texture` -- texture format conversion
  - Ported 12 files: Size, Region, Bpp12Pixel, BlockLinearConstants, SizeInfo, SizeCalculator, BlockLinearLayout (GOB swizzle), OffsetCalculator, LayoutConverter (block-linear <-> linear), PixelConverter (R4G4/R5G6B5/R5G5B5/A1B5G5R5/R4G4B4A4 -> RGBA8), EncodeMode
  - 28 tests, 0 unsafe code
  - BCn/ASTC/ETC2 decoders deferred (pure data-processing, add when GPU wires up texture decoding)
- [x] M3.5: Port `ryujinx-graphics-device` -- device memory management
  - 3 traits (IDeviceState, IDeviceStateWithContext, SynchronizationManager), DeviceState<T> generic register file with RwCallback, DeviceMemoryManager 2-level page table (10+10+12 bits)
  - 16 tests
- [x] M3.6: Port `ryujinx-graphics-gpu` -- GPU emulation engine, command processing
  - **Completed under Phase 10 (M10.1)** by the dependency-ordered roadmap: the
    texture-management layer + binding layer + `DrawManager` + the
    `ThreeDClass::draw` front-end are exercised/validated against the display path
    (nv/vi/SurfaceFlinger + a backend) and a real Vulkan draw. The arena LRU
    primitive foundation (`image/lru_list.rs`) landed first; see the mapped
    critical path in M10.1 (done 2026-06-14).
  - IN PROGRESS: ~103 files ported, 127 tests, 1176 total workspace tests
  - Foundational types: ClassId, Constants, GraphicsConfig
  - Engine types: GpuVa, Boolean32, SamplerIndex, MemoryLayout, PrimitiveType + converter, ColorFormat + convert/no_alpha, ZetaFormat + convert, SbDescriptor
  - Engine modules: ConditionalRenderEnabled, SetMmeShadowRamControlMode, ShaderTexture (get_target + get_format_info, 7 tests), IShadowState trait
  - Engine/Threed: IndirectDrawType (bitflags), RenderTargetUpdateFlags (bitflags)
  - Engine/Threed state enums: ShaderType, Condition, YControl (bitflags), ViewVolumeClipControl (bitflags), VertexAttribSize (14 variants), VertexAttribType (7 variants), BlendUcodeEnable (4 variants)
  - Engine/Threed state structs: ViewportTransform (swizzle unpack), ViewportExtents, VertexAttribState (6 unpack methods), VertexBufferDrawState, ClearColors, DepthBiasState, ScissorState, ScreenScissorState, StencilBackMasks, Size3D, RtControl (2 unpack), RtColorMask (4 unpack), RgbHalf, PoolState, PrimitiveRestartState, VertexBufferState (2 unpack), ShaderState, UniformBufferState, TfBufferState, TfState (6 tests), TessMode (3 unpack)
  - Engine/Threed GAL structs: StencilTestState, StencilBackTestState, FaceState, LogicalOpState, BlendStateCommon, BlendState, IndexBufferState, RtColorState, RtDepthStencilState (3 tests)
  - Engine/Threed/Blender: Instruction, Cc, OpBd, OpAc, OpDst, BlendSwizzle, BlendWriteMask, RgbFloat, Dest (builder), UcodeOp (bitfield), UcodeAssembler, BlendUcodeEnable (3 tests), FixedFunctionAlpha, AdvancedBlendEntry, AdvancedBlendPreGenTable (200-entry hash table, 2 tests)
  - Engine/InlineToMemory: NotifyType, SetDstBlockSizeWidth/Height/Depth, LaunchDmaDstMemoryLayout, LaunchDmaCompletionType, LaunchDmaInterruptType, LaunchDmaSemaphoreStructSize, LaunchDmaReductionOp, LaunchDmaReductionFormat (10 enums)
  - Engine/Compute: ComputeQmd (64-word bitfield struct, ~80 accessors, 5 tests), DependentQmdType, ReleaseMembarType, CwdMembarType, Fp32NanBehavior, Fp32F2iNanBehavior, ApiVisibleCallLimit, SharedMemoryBankMapping, Fp32NarrowInstruction, L1Configuration, ReductionOp, ReductionFormat, StructureSize (12 QMD enums), NotifyType, SetCwdControlSmSelection, InvalidateCacheLines, SetGwcScgTypeScgType, SetRenderEnableOverrideMode, SetReportSemaphoreDOperation/StructureSize/ReductionOp/ReductionFormat (9 class state enums)
  - Engine/Dma: DmaTexture struct, SetPhysModeTarget, LaunchDmaDataTransferType/SemaphoreType/InterruptType/MemoryLayout/Type/SemaphoreReduction/SemaphoreReductionSign/BypassL2, SetRemapComponentsDst/ComponentSize/NumComponents, SetBlockSizeWidth/Height/Depth/GobHeight (16 class state enums)
  - Engine/Twod: TwodTexture struct, SetDstFormatV/MemoryLayoutV/BlockSizeHeight/BlockSizeDepth, SetSrcFormatV/MemoryLayoutV/BlockSizeHeight/BlockSizeDepth, NotifyType, TwodInvalidateTextureDataCacheV, SetPixelsFromMemorySectorPromotionV, SetNumProcessingClustersV, SetColorKeyFormatV, SetOperationV, SetPatternSelectV, SetRenderEnableOverrideMode, SetPixelsFromMemoryDirectionHorizontal/Vertical, SetMonochromePatternColorFormatV/FormatV, MmeDmaReductionReductionOp/Format/Size, SetMmeDataFifoConfigFifoSize, RenderSolidPrimModeV/ColorFormatV, SetPixelsFromCpuDataTypeV/ColorFormatV/IndexFormatV/MonoFormatV/WrapV/MonoOpacityV, SetPixelsFromMemoryBlockShapeV/SampleModeOrigin/SampleModeFilter, RenderSolidPrimPoint (35 enums + 1 struct)
  - Engine/GPFifo: TertOp, SecOp, CompressedMethod (bitfield accessors), Entry0Fetch, Entry1Priv, Entry1Level, Entry1Sync, Entry1Opcode, GpEntry (bitfield accessors, 2 tests), SemaphoredOperation/AcquireSwitch/ReleaseWfi/ReleaseSize/Reduction/Format, MemOpCTlbInvalidatePdb/Gpc/Target, MemOpDOperation, SyncpointbOperation/WaitSwitch, WfiScope, YieldOp (14 class state enums)
  - Engine/MME: AluOperation, AluRegOperation, AssignmentOperation, MacroHleFunctionName, FifoWord, MmeShadowScratch (3 tests), IMacroEE trait, MacroHLETable (hash-based HLE lookup, 4 tests), MacroInterpreter (full instruction interpreter, 5 tests)
  - Engine/Dma: DmaTexture struct
  - Engine/Twod: TwodTexture struct
  - Engine/GPFifo: TertOp, SecOp, CompressedMethod (bitfield accessors), Entry0Fetch, Entry1Priv, Entry1Level, Entry1Sync, Entry1Opcode, GpEntry (bitfield accessors, 2 tests)
  - Engine: DeviceStateWithShadow<T> (shadow RAM for MME method replay, 2 tests)
  - Engine/Threed ClassState register maps: ComputeClassState, InlineToMemoryClassState, DmaClassState, GpfifoClassState, TwodClassState, ThreedClassState (6 structs)
  - Engine/Threed runtime: SpecializationStateUpdater (spec state tracking + signal, 14 tests), ConditionalRendering (GPU condition evaluation + CPU fallback, 6 tests), ConstantBufferUpdater (batch inline UBO writes, 3 tests), SemaphoreUpdater (GPU semaphore/counter reporting, free fns generic R, 4 tests)
  - Synchronization: HostSyncFlags, SyncActionHandler trait, SyncpointWaiterHandle, Syncpoint (AtomicU32+Mutex), SynchronizationManager (192 syncpoints, 5 tests)
  - Memory types: BufferStage+masks, BufferBounds, VertexBuffer, IndexBuffer, ResourceKind, UnmapEventArgs, BufferBackingState, PteKind (~170 variants)
  - Image types: TextureTarget+converter, TextureComponent+converter, TextureMsaaMode+converter, TextureScaleMode, TextureSearchFlags, TextureViewCompatibility, TextureMatchQuality, TextureDescriptorType, ReductionFilter, SamplerMinFilter, SamplerMipFilter, FormatInfo, TextureBindingInfo, ITextureDescriptor trait, TextureDescriptor (8xu32 bitfield, 4 tests), SamplerDescriptor (4xu32+4xf32, convert_filter, 5 tests), TextureInfo (411L, all methods), TextureCompatibility (880L, format compat checks)
  - Image runtime: Sampler<R> (host sampler wrapper, anisotropy override, 1 test), Pool<R,T1,T2> (generic resource pool with memory tracking + PreciseAction, 5 tests), SamplerPool<R> (sampler cache by descriptor ID, 4 tests), PoolCache<R,T> (LRU multi-pool cache with IPool trait, 4 tests), SamplerPoolCache<R> (thin wrapper, 2 tests)
  - Image infrastructure: MultiRegionHandle.register_precise_action (added), PhysicalMemory.read_struct<T> (added), MockCpuMemory tracking support (added)
  - Shader types: GpuChannelComputeState, GpuChannelGraphicsState (TessMode, create_shader_graphics_state(), convert_to_input_topology(), convert_compare_op_to_alpha()), GpuChannelPoolState, ResourceCounts, ShaderAddresses, TransformFeedbackDescriptor, GpuAccessorState, ShaderCacheState
  - Shader/DiskCache: CompressionAlgorithm, DiskCacheLoadResult (9 variants + message()), GuestCodeAndCbData, DiskCacheLoadError, DiskCacheOutputStreams, BinarySerializer (Pod read/write + deflate/brotli compression, 7 tests), DiskCacheGuestStorage (TOC+data file I/O, hash dedup, memory cache, 5 tests)
  - Shader/HashTable: DataAccessor trait, HashState (FastHash64, 5 tests)
  - Shader: CachedShaderStage, ShaderDumpPaths (Default impl), ShaderAsCompute (Arc<dyn Program>), ShaderDumper (file I/O + alignment, 5 tests)
  - Remaining: Engine subsystems (Threed/Compute impl), GpuAccessor impl, ShaderCache, TextureManager, BufferManager, MemoryManager, GpuContext/GpuChannel
- [x] M3.7: Port `ryujinx-graphics-host1x` -- Host1x protocol
  - ClassId/OpCode enums, SyncptIncrManager (FIFO-ordered), ThiDevice, Host1xClass (WaitSyncpt32), Host1xDevice (command stream decoder: SetClass/Incr/NonIncr/Mask/Imm), Devices registry
  - 11 tests
- [x] M3.8: Shader compilation validation tests -- SPIR-V structural validation
      (magic + id-bound + instruction-stream walk that must tile the module
      exactly) for compute/vertex/fragment stages, plus GLSL well-formedness
      (non-empty, `main()`, balanced braces). (2026-06-13)
- [x] M3.9: Texture format round-trip tests -- block-linear <-> linear identity
      across widths/heights/bpp/GOB configs, linear<->strided round-trip, and
      R5G6B5/A1B5G5R5/R4G4B4A4 -> RGBA8 known-value conversions. (2026-06-13)

> **Re-sequencing note (2026-06-13):** Phases 4+ below are reordered into true
> dependency order for a *bootable* emulator. The original linear list (graphics
> -> video -> audio -> content -> HLE -> kernel -> ...) was not buildable in that
> order: HLE services run **on** the kernel, and nothing can read firmware/games
> without the crypto+loader (LibHac) layer first. The kernel core
> (KProcess/KThread/KScheduler/SVC/KPageTable/KIPC) was also missing from the old
> plan entirely. The cross-verification addendum (Section 15) items are folded
> into the phases below.

### 8.A Build Order & Critical Path to Boot

```
P0 Infra (done) + CI (done)
P1 Common / Memory / Horizon-Common (done)
P2 CPU/JIT armeilleure + ryujinx-cpu (done; signal handling pending -> P6)
P3 Graphics Infrastructure: GAL/SPIR-V/Shader/Texture/Device/Host1x (done);
   GPU engine M3.6 in progress (-> P10)
        |
        v
P4  LibHac: crypto + keys + NCA/PFS/RomFS/NSO/KIP/NSP/XCI   <-- reads temp/ keys+firmware
        |
        v
P5  Horizon KERNEL core: KMemory/KPageTable, KProcess, KThread/KScheduler,
    SVC dispatch (+ kernel proc-macro), KIPC, sync primitives          [BOOT FOUNDATION]
        |
        v
P6  CPU <-> Kernel <-> Memory integration (JIT on a KProcess; SIGSEGV page faults)
        |
        v
P7  HLE IPC framework + sm + service proc-macros (HIPC marshalling)
        |
        v
P8  VirtualFileSystem + fsp-srv + content mgmt (mounts temp/ firmware as system NAND)
        |
        v
P9  Essential system services + FIRMWARE BOOT bring-up (headless)
        |
        +--> P10 GPU bring-up (finish M3.6) + nv/vi/SurfaceFlinger + Vulkan/OpenGL -> DISPLAY
        +--> P11 Audio   +--> P12 Input   +--> P13 Video decode
        |
        v
P14 Applets + boot firmware to interactive HOME MENU
        |
        v
P15 Game loading -> END-TO-END GAMEPLAY (homebrew + commercial game)   [1:1 GOAL]
        |
        v
P16 UI (iced)  P17 Localization  P18 Networking/LDN  P19 Platform/Dist
        |
        v
P20 Hardening, performance parity, coverage gate, release v0.1.0
```

### 8.B Production-Grade Definition of Done (applies to EVERY milestone)

A milestone is "done" only when **all** of the following hold (enforced by CI):

1. **Faithful**: behavior matches the C# original; cross-checked against
   `ryujinx_original`. Deliberate deviations are documented in code + CHANGELOG.
2. **Tested at every level**: unit tests for logic; integration tests for the
   subsystem; the phase's **[E2E]** gate passes. No milestone is "done" on
   "it compiles".
3. **Coverage**: >=90% line coverage for the crate (`cargo-llvm-cov`), wired as a
   CI gate by P20; tracked from the start.
4. **No-panic discipline**: crates that parse untrusted input (LibHac, loaders,
   IPC marshalling, disk caches) `#![deny(clippy::unwrap_used)]` and propagate
   `Result`; invariant guards elsewhere use message-bearing `expect`.
5. **Gates green**: `cargo fmt --check`, `cargo clippy --workspace --all-targets`,
   `cargo doc -D warnings`, `cargo test --workspace`, `cargo deny` -- all clean.
6. **Docs**: every public item documented; module-level docs explain the C#
   correspondence.
7. **Reproducible**: builds on the pinned toolchain (P20 pins the exact stable;
   the weekly CI job surfaces drift before it lands).

### 8.C Real-Asset Validation (`temp/`)

`temp/All keys/` (prod.keys, title.keys) and `temp/Firmware.22.1.0/` (system NCAs)
are the ground-truth fixtures for the boot path. They are **developer-local only**
(never committed; add `temp/` to `.gitignore`). Tests that need them are gated
behind an env var (e.g. `RYUJINX_TEST_KEYS` / `RYUJINX_TEST_FIRMWARE`) and skipped
in public CI; they run in the local/secure validation lane. They drive the
real-data E2E gates in P4 (decrypt/parse every firmware NCA), P8 (mount firmware
NAND), P9 (headless firmware boot), P14 (boot to home menu), and P15 (boot a game).

### Phase 4: Content Crypto, Keys & Loaders -- `ryujinx-libhac` [M4]
**Goal**: Decrypt and parse Switch content (firmware + games) from real keys.
**Depends on**: P1 (common/memory). **Unblocks**: kernel boot, FS, everything.

- [x] M4.1: Crypto primitives -- DONE: AES-128 ECB/CTR/CBC + Nintendo big-endian-tweak
      XTS, SHA-256, AES-CMAC, HMAC-SHA-256, and pure-Rust RSA-2048-PSS verification
      (RustCrypto wrappers + unit tests against FIPS-197/SP800-38A/SP800-38B/RFC-4231).
- [x] M4.2: Key management -- DONE (2026-06-13): `KeySet` + lenient `prod.keys`/
      `title.keys` parser (name=hex, comments, case-insensitive); loads
      header/master/key-area/titlekek keys + sources; derives missing key-area
      keys (`GenerateKek`) and title KEKs; title-key decryption. 7 tests + an
      env-gated `real_key_files_load` validated against the actual 215-key
      `prod.keys` / 288-entry `title.keys` in `temp/All keys`.
      (Full keyblob/TSEC derivation chain not needed: `prod.keys` provides the
      derived master keys directly.)
- [x] M4.3: Containers -- DONE (2026-06-13). PFS0/HFS0, NCA (header decrypt,
      FS-entry parsing, section crypto), ticket (`.tik`), RomFS (IVFC level
      extraction + directory tree), CNMT (content meta). Validated end-to-end
      (NSP -> CNMT -> control RomFS) on Mario Kart 8 / Odyssey / Hades / Stardew /
      Mario RPG via `tests/real_content.rs`.
- [x] M4.4: Executables -- DONE (2026-06-13). NSO (LZ4 segments + hash verify),
      NPDM (ACI0/ACID capabilities), NRO, KIP (BLZ backwards-LZ), ELF64. Validated
      on real samples: program exefs `main`/`main.npdm`, `hbmenu.nro`, an
      Atmosphère `Loader` KIP (BLZ decompresses to exact sizes + `MOD0` magic),
      and a host ELF64 -- via `tests/real_content.rs` + `tests/real_executables.rs`.
- [x] M4.5: Packages -- NSP (PFS wrapper) + XCI (gamecard HFS + secure partition)
      -- DONE (2026-06-13). Validated over a 136-package / ~493 GB real library
      via `examples/validate_library.rs`: 548/548 NCA headers parse with
      `prod.keys` + embedded tickets; the 2 outliers are corrupt dumps.
- [x] M4.6: Fuzz tests -- DONE (2026-06-13). `tests/fuzz_parsers.rs` (proptest,
      stable/CI) fuzzes every parser; clean over 325k+ inputs (KIP/BLZ over 100k).
      `fuzz/` cargo-fuzz scaffolding (11 libFuzzer targets) added for on-demand
      nightly campaigns, detached from the stable workspace. Malformed input
      errors, never panics -- backed by `#![deny(clippy::unwrap_used)]`.
- [x] **M4.7 [E2E]**: DONE. `real_firmware_ncas_parse` decrypts+parses all 238
      firmware-22.1.0 NCAs (121 Meta -> PFS0 -> `.cnmt`); `tests/real_content.rs`
      extracts NSO (hash-verified) + RomFS from real games. Whole crypto+container
      stack validated on real data.

> **Phase 4 (LibHac) complete (M4.1-M4.7).** crypto - keys - PFS0/HFS0 - NCA -
> ticket - RomFS - CNMT - NSP/XCI - NSO - NPDM - NRO - KIP(BLZ) - ELF, all
> validated on real firmware/games + Atmosphère/homebrew, fuzzed, clippy-clean.

### Phase 5: Horizon Kernel Core [M5]  -- THE BOOT FOUNDATION
**Goal**: A working microkernel: processes, threads, scheduler, syscalls, memory,
IPC primitives. **Depends on**: P1 memory, P2 CPU. **Unblocks**: all HLE/services.
**Note**: this is the largest omission in the old plan (~80 C# files under
`HOS/Kernel`). It must precede HLE (Phase 7+).

- [x] M5.1: Kernel memory -- DONE (2026-06-14). Memory-state bookkeeping
      (`MemoryState`/`KMemoryPermission`/`MemoryAttribute`, `KMemoryInfo`,
      `KMemoryBlock`, `KMemoryBlockManager`), the physical allocators (`KPageBitmap`,
      `KPageHeap` buddy allocator, `KSlabHeap`), the physical-management layer
      (`KPageList`, `KMemoryRegionManager`, `KMemoryManager`, DRAM map), the
      address-space region layout, and `KPageTable` (map/unmap/reprotect/query/
      set-permission/set-attribute over a `PageTableBackend` trait + `NullBackend`;
      the real `ryujinx-memory` backend binds in Phase 6). All tested.
- [x] M5.2: Shared/transfer/code memory -- DONE (2026-06-14): `KSharedMemory`,
      `KTransferMemory`, `KCodeMemory` (map a `KPageList` into a process page table
      with state/permission/region validation), tested.
- [x] M5.3: Processes -- DONE (2026-06-14): `KHandleTable`, `KProcessCapabilities`,
      `KProcess` (with embedded `KPageTable` + heap, `ProcessState`, `KObjectId`),
      `ProcessCreationInfo`, and `KTlsPageManager`. All tested.
- [x] M5.4: Threads & scheduler -- DONE (2026-06-14): `KThread` (with
      `KThreadContext` AArch64 register state), `KScheduler` (4 cores, select +
      round-robin yield), `KPriorityQueue`, `ThreadSchedState`. All tested. (The
      preemption *timer* is a runtime scheduling tick wired with the CPU in
      Phase 6; the JIT fills the register context there.)
- [x] M5.5: Sync primitives -- DONE (2026-06-14): `KEvent`/`KReadableEvent`,
      `wait_synchronization` (multi-object wait), and `KAddressArbiter` (futex
      wait/signal + process-wide condition variables, priority-ordered wake), all
      tested. (KCriticalSection folds in with the scheduler lock.)
- [x] M5.6: Kernel IPC -- DONE (2026-06-14): `KPort` (connect/accept), `KSession`
      (request/reply + `ChannelState`), `KBufferDescriptorTable` (send/receive/
      exchange descriptors), and `KLightSession`. All tested. (The HIPC *message
      marshalling* on top of these objects -- parsing command buffers, copying A/B/
      X/C buffers between processes -- is the HLE IPC framework in Phase 7.)
- [x] M5.7: SVC layer -- DONE (2026-06-14): ~30 SVCs wired over a `GuestContext`
      trait, capability-checked: memory (SetHeapSize/QueryMemory/SetMemory-
      Permission/Attribute on a real per-process page table + allocator), thread
      (create/start/exit/sleep/priority/core-mask/current-core), events
      (create/signal/clear/reset/wait with block+wake), arbiter/condvar, ids/tick/
      info/handle, CreateSession, output/break/exit. Deferred to their phases by
      dependency order: alias/physical/shared mapping (P6 guest backend) and
      request/reply IPC (P7 HIPC). Dispatch proc-macro not needed (hand-written
      match).
- [x] M5.8: Tests -- 63 kernel tests across all subsystems (scheduler ordering/
      yield, page-table map/unmap + region validation, block-manager split/
      coalesce, handle-table lifecycle, sync wait/signal, IPC queue, SVC E2E).
- [x] **M5.9 [E2E]**: DONE (2026-06-14, kernel side): create KProcess+KThread,
      scheduler selects it, a mock guest issues `svcOutputDebugString` +
      `svcExitProcess`; asserts scheduling, SVC results, capability enforcement,
      and clean exit. Replacing the mock guest with the real JIT is the first
      task of Phase 6 (which is precisely "CPU <-> Kernel <-> Memory").

> **Phase 5 (Horizon Kernel Core) complete (M5.1-M5.9).** 75 tests in
> `ryujinx-kernel`. The remaining cross-phase work is, by the plan's own
> dependency order, in later phases: the guest page-table backend + JIT execution
> (Phase 6) and HIPC message marshalling + services (Phase 7).

### Phase 6: CPU <-> Kernel <-> Memory Integration [M6]
**Goal**: The JIT runs guest code under the kernel with faulting memory.
**Depends on**: P2 (armeilleure), P5 (kernel).

- [x] M6.0: Finish the `armeilleure` JIT translator (a Phase-2 gap M6 depended on:
      the components -- decoders, IR, emitters, Cranelift `compile`, `jit_cache` --
      existed, but the decode->emit->compile->cache->execute orchestration did not).
      DONE (2026-06-14): basic-block decoder (`decoders::decoder`); `InstName`->
      emitter dispatch (`translation::dispatch`, 397 instructions + hint no-ops);
      `EmitterContext::into_control_flow_graph`; **guest register<->`NativeContext`
      binding** in the Cranelift backend (the deferred M2.8 piece -- registers are
      lowered as ctx-pointer-relative loads/stores); and the `Translator`
      orchestration with the `fn(*mut NativeContext) -> u64` execution ABI.
      Verified by end-to-end tests that translate and natively execute guest
      `AArch64` (ADD/RET), confirming register state in the context. 512 tests.
      Remaining JIT work is multi-block CFG (following branches), SVC-continuation,
      and the rejit/dispatcher loop -- folded into M6.1/M6.3 below.
- [x] M6.1: ProcessExecutionContext / ArmProcessContext -- bind armeilleure to a
      KProcess address space (guest<->host mapping, TLS, exclusive monitor).
      DONE (2026-06-14): the SVC seam (`extern "C"` `SVC`/`BRK` callbacks ->
      thread-local `SupervisorCallHandler`; `ryujinx-cpu::NativeGuestContext`
      adapts `NativeContext`+`MemoryManager` to the kernel's `GuestContext`); the
      multi-block decoder + emit (`decode_function`/`translate_function`); TLS via
      `MRS TPIDR_EL0` (fixed the `Mrs`/`Msr` op0 decode masks); and the exclusive
      monitor (LDXR/STXR) running through the JIT.
- [x] M6.2: Guest-fault path -- DONE (2026-06-14): `ryujinx-cpu::HostMappedAddressSpace`
      reserves `PROT_NONE` host memory; a `SIGSEGV` handler demand-commits mapped
      pages via `mprotect` and retries (a JIT'd guest store to an uncommitted page
      faults and succeeds). Async-signal-safe via a lock-free region registry.
- [x] M6.3: Address space + system services -- DONE (2026-06-14): the real
      host-mapped `PageTableBackend` (`HostPageTableBackend`, replacing
      `NullBackend`); `emit_host_mapped_pointer` translates `host = memory_base +
      va`; `FlatAddressSpace`/`GuestAddressSpace`/`HostMappedAddressSpace` (the
      `KPageTable` governs `is_mapped`); the tick source (`CNTFRQ_EL0` = 19.2 MHz,
      monotonic `CNTPCT_EL0`); and the supervisor trampoline (the SVC seam).
      Fixed decoder bugs: `STR`->`Ldrs`, `Ldxr`/`Ldar`, `Stxr`/`Stlr`; and codegen
      bugs: materialized-compare width, degenerate `ireduce`/`uextend`, loop SSA
      sealing, branch-to-entry-block.
- [x] **M6.4 [E2E]**: a multi-threaded guest takes a mutex via `svcArbitrateLock`
      and synchronizes across threads. DONE (2026-06-14): `run_guest_threads` runs
      each guest thread on its own OS thread over a shared `Arc<Mutex<KernelContext>>`;
      a kernel-arbitrated address-keyed mutex (`arbitrate_lock`/`arbitrate_unlock`)
      blocks a contended lock by descheduling + parking the host thread, and the
      owner's unlock hands off + unparks the waiter. E2E: 4 OS threads x 200
      mutex-protected increments of a shared guest counter = 800, no lost updates
      (5x, no flakiness). (A cooperative single-host-thread variant is also kept.)
- [x] M6.5: Kernel<->memory binding + real memory aliasing -- DONE (2026-06-15):
      the per-process `KPageTable` is now bound to a real host backend, and the
      memory-aliasing syscalls `svcMapMemory`/`svcUnmapMemory` (0x04/0x05) -- which
      had returned `NotImplemented` because the process used a bookkeeping-only
      `NullBackend` -- alias real guest pages. `HostMappedAddressSpace` was rebuilt
      around a shared `memfd` backing store (replacing the anonymous-`mmap` +
      SIGSEGV demand-commit design, which could not alias): physical memory lives
      in one shared object and the same physical page is mappable at two VAs via
      `MAP_SHARED | MAP_FIXED`. Added `KPageTable::map_memory`/`unmap_memory`/
      `check_range` + `PageTableBackend::get_physical_regions` (mirrors C#
      `KPageTableBase.Map/Unmap/CheckRange/GetPhysicalRegions`); `unmap_pages`
      returns the freed physical pages so `svcSetHeapSize` shrink frees them back
      to the pool; `KProcess::new_with_backend` + `create_process_with_backend`
      bind a process to the shared backing. Verified by kernel unit tests (a
      tracking backend proves the aliasing bookkeeping; `NullBackend` aliasing is
      *refused*, not faked), a real-aliasing test (a write through the alias is
      visible at the borrowed source), and an end-to-end test driving
      `svcSetHeapSize`+`svcMapMemory`+`svcUnmapMemory` through `handle_svc` against
      the live host backing.

### Phase 7: HLE IPC Framework, Service Manager & Proc Macros [M7]
**Goal**: Services can be registered and called over kernel IPC.
**Depends on**: P5 (KIPC). 

- [x] M7.1: Service proc macros -- DONE (2026-06-14): `ryujinx-horizon-macros::commands`
      turns an `impl` block of `#[command(N)]` methods into the
      `IpcService::dispatch` match (generated routing + default arm); tested.
- [x] M7.2: HIPC marshalling -- DONE (2026-06-14): `sf::hipc` (header, special
      header w/ send-PID + copy/move handles, `X`/`A`/`B`/`W` descriptors with
      36-bit addr/size packing, 16-aligned raw data) + `sf::cmif` (`SFCI`/`SFCO`
      request/response). Round-trip tested. (Domain objects / C-list = follow-up.)
- [x] M7.3: IpcService base + dispatch + `ServerManager` -- DONE (2026-06-14):
      `sf::service` (`IpcService`/`ServiceContext`/`ServiceReply`/`process_request`)
      and `sf::server::ServerManager` (register by name, route by handle).
- [x] M7.4: `sm` -- DONE (2026-06-14): `ServerManager` implements the `sm:`
      protocol (`RegisterClient`, `GetServiceHandle` -> move handle).
- [x] **M7.5 [E2E]**: DONE (2026-06-14): client -> `sm.GetServiceHandle("echo")`
      -> handle -> service command -> reply (`7+100=107`) over the full HIPC ->
      CMIF -> sm -> dispatch path, with a transferred handle. The live M6<->M7
      seam is wired too: `ryujinx-hle::ipc_bridge::dispatch_send_sync_request`
      services a JIT'd guest's `svcSendSyncRequest` (reads the HIPC request from
      the guest IPC buffer, routes via `ServerManager`, writes the reply back) --
      E2E verified (echo(7)=107 read back from guest memory).

### Phase 8: VirtualFileSystem, FS Services & Content Management [M8]
**Goal**: Mount and read Switch content; save data works.
**Depends on**: P4 (libhac), P5 (kernel), P7 (IPC).

- [x] M8.1: VirtualFileSystem -- DONE (2026-06-14): `ryujinx-hle::fs`
      (`IFile`/`IFileSystem`/`MemoryFile`) + `VirtualFileSystem` mount table
      routing `mount:/path` (rom/sdmc/save). Real-firmware NAND mount is an
      env-gated integration over the same path.
- [x] M8.2: `fsp-srv` -- DONE (2026-06-14): `RomFsFileSystem` (libhac RomFS,
      read-only) + `LocalFileSystem` (host read/write, positioned I/O);
      `fsp_srv::FspSrv` serves the VFS over the Phase-7 IPC framework
      (GetEntryType/ReadFile/WriteFile/Commit). (IFile/IStorage sub-objects =
      follow-up.)
- [x] M8.3: Content management -- DONE (2026-06-14): `content::ContentManager`
      registers `(title_id, ContentType)` -> path (`ncm`) and resolves it (`lr`).
- [x] M8.4: Mods/LayeredFS -- DONE (2026-06-14): `mods::apply_ips` (IPS literal +
      RLE) and `mods::LayeredFileSystem` (overlay; higher layer shadows lower) for
      title updates / DLC / romfs mods. (IPSwitch text format, cheats = follow-up.)
- [x] **M8.5 [E2E]**: DONE (2026-06-14): `fsp-srv` reads a RomFS file over the full
      HIPC/CMIF IPC path, and a save-data write+commit+read round-trip via a
      `LocalFileSystem` mount. (Real `temp/` firmware NAND = env-gated variant.)

### Phase 9: Essential System Services + Firmware Boot (headless) [M9]
**Goal**: Boot the firmware far enough that system modules initialize.
**Depends on**: P5-P8.

- [x] M9.1: Settings/`time`/`spl`/`pm`/`lm`/`erpt`/account -- DONE (2026-06-14):
      `set:sys` (firmware version + `name!key` settings store), `time` (clock),
      `spl` (config + `SplitMix64` RNG), `pm` (process registry), `lm` (log
      capture), `erpt` (report capture), `acc` (user accounts). All `IpcService`s
      with real state, tested over IPC.
- [x] M9.2: `ns`/`am`/`pctl` -- DONE (2026-06-14): `ns` (application records),
      `am` (`AppletStateMachine` lifecycle + `ICommonStateGetter`/
      `IApplicationFunctions`), `pctl` (restriction gating). Tested.
- [x] M9.3: Service catalog -- DONE (2026-06-14): `lbl`, `ts`/ptm, `prepo`,
      `fatal`, and init-acknowledge `bcat`/`friend`/`psc`/`ovln`. Tested.
- [x] M9.4: Boot sequence -- DONE (2026-06-14): `boot::ServiceHost::boot` runs the
      18-service registration sequence (fixed order), pre-registers `pm`
      processes, and serves everything through `sm` (E2E over IPC).
- [x] **M9.5 [E2E -- MAJOR]**: headless firmware boot + guest execution. DONE
      (2026-06-14). Three layers, all tested:
      1. *Service boot* -- `boot::headless_boot()` brings the system to the
         home-menu-ready state (all 18 services live in fixed init order,
         `qlaunch` registered as the running application in `ns`+`pm`, applet
         lifecycle drivable); structural E2E.
      2. *Real-firmware version* -- `ryujinx_hle::firmware::Firmware::load` scans
         the real `temp/Firmware.22.1.0` NCAs (loads `prod.keys`/`title.keys`,
         decrypts all 121 Meta NCAs -> PFS0 -> `.cnmt`, parses every CNMT),
         locates the `SystemVersion` title `0100000000000809`, decrypts its data
         NCA's `RomFS`, reads `/file` for the genuine **22.1.0** version;
         `Firmware::boot()` boots the service host reporting it. Env-gated E2E
         asserts the version and that `set:sys` reports it over IPC.
      3. *Guest execution chain* -- `loader::ProgramImage` loads a program NCA's
         ExeFS -> NSO modules into a laid-out, page-mapped guest image
         (`.text`/`.rodata`/`.data`+`.bss`, per-segment perms, entry point);
         `exec::SysmoduleExecutor` maps it into a host-mapped address space and
         runs a JIT dispatch loop, servicing `svcSendSyncRequest` (routed through
         the service host) and `svcExitProcess`. E2E: a loaded guest executes on
         the JIT, calls a service via `sm`, gets its reply, and exits cleanly.
         On real firmware (`Firmware::load_program`), a genuine 22.1.0 system
         program's `main` NSO loads and its entry block JIT-decodes (env-gated).
      Note: *interactively running `qlaunch` to the HOME MENU* needs the GPU/
      audio/input/`vi`/`nvdrv` stack and is the **P14** gate, not P9 -- P9's gate
      ("boot far enough that system modules initialize / run guest code") is met.

### Phase 10: GPU Bring-up & Display Path [M10]
**Goal**: Pixels on screen. **Depends on**: P3 (graphics infra), P5/P8 (kernel/fs),
P9 (nv/vi services need the service host).

- [x] M10.1: Finish GPU engine (M3.6) on the mapped critical path. **DONE
      (2026-06-14)**: the full texture-cache critical path (TextureGroup sync ->
      Texture lifecycle -> AutoDeleteCache -> TexturePool/TextureCache) +
      `create_memory_manager` + the **binding layer** (`TextureBindingsManager`
      with handle unpack/cbuf-read/pool resolution/host binding via
      `with_host_texture`, + `TextureManager`) + the **draw-orchestration
      manager** (`DrawManager` -- binds program/render-targets, commits texture
      bindings, issues the draw) + the **`ThreeDClass::draw` front-end**
      (2026-06-14): holds the per-draw `DrawState`, translates it to backend
      `DrawParams`, resolves the shader cache's type-erased `Arc<dyn Program>` to
      the renderer's concrete `R::Program` via the new GAL `Program::as_any`
      bridge, and dispatches through `DrawManager`. GPU-verified end to end on the
      real Vulkan backend (registers -> resolved program -> rendered triangle read
      back green through the GAL `Texture` interface). The Maxwell->SPIR-V
      translator that `get_graphics_shader` drives is now ALSO GPU-validated
      end to end against a corpus of **real guest shader bytecode** dumped from
      actual games (`temp/shader_corpus/`, via `temp/dump_all_shaders.sh` booting
      the reference Ryujinx with `--graphics-shaders-dump-path`): the harness
      `tests/shader_translator_corpus.rs` feeds each real Maxwell binary to the
      translator and creates a `VulkanProgram` from the emitted SPIR-V on the GPU
      (with crash-isolating worker subprocesses so an uncatchable translator
      abort on one shader can't kill the run). **Result: 20,661 of 20,732 real
      shaders across 54 games produce GPU-accepted SPIR-V (99.7%); every module
      the translator emits is driver-accepted (the invariant the test guards);
      0 translator crashes, 71 produce no SPIR-V.** The corpus immediately
      surfaced + fixed a real decoder bug: `LDC` `address_mode` decoded the 2-bit
      field by `transmute` into `AddressMode {Il=1,Is=2,Isl=3}`, which aborted
      (uncatchable) on the immediate mode (`0`) used by BRX jump-table loads --
      added the missing `AddressMode::Imm = 0` variant, eliminating all 8 crashes
      (8 games incl. Zelda: TotK).
      **TextureGroup synchronization half -> Texture lifecycle hooks
      (size/refcount/cache_node/modified-tracking) -> AutoDeleteCache (uses the
      landed `image/lru_list.rs`) -> TexturePool/TextureCache ->
      TextureBindingsManager -> TextureManager -> `create_memory_manager`.**
      Progress (2026-06-14), TextureGroup synchronization half:
      - Fixed a latent deadlock hazard (`evaluate_relevant_handles`/
        `evaluate_all_handles` no longer hold the `handles` mutex across their
        callback, since the orchestration callbacks must re-lock it).
      - Landed the dirty orchestration (`signal_all_dirty`, `check_dirty_range`
        = C# `SignalAllDirty`/`CheckDirty`).
      - **Made `TextureGroup` generic** `TextureGroup<R: Renderer>` holding
        `Arc<GpuContext<R>>` + `Arc<PhysicalMemory>` (with `TextureIncompatibleOverlap<R>`);
        `TextureGroupHandle` stays non-generic by design.
      - **Real RegionHandle generation**: `generate_handle`/`recalculate_handle_regions`
        now create real `RegionHandle`s via `PhysicalMemory::begin_tracking`
        (per mapped storage sub-range; C# `GenerateHandle`/`GenerateHandles`),
        replacing the empty-vec TODOs. E2E test: `initialize` -> real tracking
        handle -> `signal_all_dirty` -> `check_dirty_range` observes + consumes
        dirty.
      - **Modified signaling**: `signal_modified_range`/`signal_modifying_range`
        (C# `SignalModified`/`SignalModifying`) bump the group modified sequence
        (`GpuContext::get_modified_sequence`) and mark the relevant tracking
        handles modified via the per-handle primitives + `sync_number`. Tested.
        (Incompatible-overlap clearing deferred -- needs the cross-group
        `ClearModified` path; the overlap list is empty until TextureCache.)
      (718 gpu tests, clippy-clean.)
      - **`Texture`<->`TextureGroup` connection + lifecycle primitives**:
        connected `Texture::group` (`RwLock<Option<Box<TextureGroup<R>>>>`, set
        by the cache; `set_group`/`has_group`/`with_group`), made `TextureGroup`
        `pub`, and added `decrement_reference_count` (C# semantics: true at zero)
        and the `cache_node` LRU handle (`Option<NodeId>`) -- the exact `Texture`
        surface `AutoDeleteCache` consumes. Tested. (719 gpu tests, clippy-clean.)
      - **`Texture::check_modified`** (+ `TextureGroup::check_dirty_all`):
        whole-storage dirty check delegating to the group (C# `CheckModified`).
      - **`AutoDeleteCache` (core)** ported in `image/auto_delete_cache.rs`:
        the rotated fixed-capacity LRU cache over `LruList<Arc<Texture<R>>>` --
        `initialize` (host-memory budget), `add`/`lift`/`remove`,
        `remove_least_used_texture` (memory-pressure eviction past
        `MIN_COUNT_FOR_DELETION`/`MAX_CAPACITY`), size + refcount + cache-node
        accounting. Tested incl. eviction. The short-duration cache
        (`ShortTextureCacheEntry`/`AddShortCache`/`ProcessShortCache`) and the
        evict-time flush (`SynchronizeDependents`/`FlushModified`) are TODO
        (the latter renderer-coupled). (724 gpu tests, clippy-clean.)
      - **`TexturePool` descriptor decoder** (`image/texture_pool.rs`): the pure
        guest-descriptor -> `TextureInfo` logic -- `get_info` (C# `GetInfo`:
        target/format/size resolution, 1D->2D folding, MSAA, base-level mip
        offset, `clamp_levels`, depth-stencil-mode derivation), `clamp_levels`,
        `get_depth_stencil_mode`. Reuses the existing `format_table` +
        `size_calculator` + descriptor `unpack_*`. Tested (decodes a real 64x32
        descriptor; 1D->2D folding; level clamping; depth/stencil mode).
        The cache-integrated `Get`/`GetForBinding` path (alias lists, dereference
        queue) is layered on with `TextureCache`. (728 gpu tests, clippy-clean.)
      - **`TextureCache` scale-mode classification** (`image/texture_cache.rs`):
        `is_upscale_compatible`/`upscale_safe_mode` (which textures are good
        resolution-upscaling candidates -- excludes compressed, non-2D, square
        game-textures/atlases, sub-360p blur/bloom buffers, LUTs) and
        `get_minimum_width_in_gob` (render/copy width heuristic). Pure; tested.
        (732 gpu tests, clippy-clean.)
      - **`TextureCache` struct + range-indexed storage**: `TextureCache<R>`
        holding a `MultiRangeList<CachedTexture<R>>` (textures keyed by guest
        range, via a `CachedTexture` newtype snapshotting the range) + the
        `AutoDeleteCache` + context/physmem. Methods: `new`/`initialize`,
        `add_to_index`, `find_overlaps`, `remove_texture_from_cache`, `lift`.
        Tested (overlap query, removal, LRU lift). (734 gpu tests, clippy-clean.)
      - **`FindOrCreateTexture` lookup half** (`find_matching_texture`): the
        perfect-match path -- query the range index, filter by `is_exact_match`
        + range/GPU-VA, pick the most recently GPU-modified candidate. Tested.
      - **`Texture::create_default_host_texture`**: allocates the backing host
        texture via `context.renderer().create_texture(make_create_info())` (the
        create-path prerequisite; C# `CreateDefaultTexture`). Tested with caps set
        via `set_gpu_thread`.
      - **`Texture::initialize_group`**: creates + attaches the `TextureGroup`,
        generating real tracking handles from the size info (C# `InitializeGroup`).
      - **`TextureCache::find_or_create_texture`**: full lookup + fresh-create
        (size info -> `Texture::new` -> host backing -> group init -> register in
        index + deletion cache). Exact-match and non-overlapping-create cases done;
        the partial-overlap view/aliasing path is the remaining TODO. Tested
        (create, dedup on re-lookup, `NO_CREATE` miss).
      - **`GpuContext::create_memory_manager` IMPLEMENTED** (was `unimplemented!`,
        the M10.1 headline): the per-process `PhysicalMemory` is now shared
        (`Arc`) -- the registry holds one ref, the `MemoryManager` another (via a
        blanket `PhysicalMemoryOps for Arc<T>`); mirrors how C# shares
        `PhysicalMemory`. Tested (registered process -> usable MM; unregistered ->
        panics). (739 gpu tests, clippy-clean.)
      - **`TexturePool`** (`image/texture_pool.rs`): the cache-integrated pool --
        `get(id, memory_manager, cache)` reads the descriptor, decodes it
        (`get_info`), translates the address, and resolves it via
        `TextureCache::find_or_create_texture` (caching the result + descriptor,
        invalidating on descriptor change). Implements `IPool`. Tested.
      - **`TexturePoolCache`** (`image/texture_pool_cache.rs`): per-channel
        texture pools keyed by guest address (mirrors `SamplerPoolCache`). Tested.
      - **`TextureGroup::synchronize_memory_range`** (CPU half of C#
        `SynchronizeMemory`): reprotects dirty handles and flags `load_needed`
        for dirty, mapped, non-GPU-modified slices (the host upload is renderer
        TODO). Plus `Texture::synchronize_memory`/`signal_modified`/
        `signal_modifying` wrappers delegating to the group. Tested. (743 gpu
        tests, clippy-clean.)
      **Draw-time binding layer landed (2026-06-14):** `TextureBindingsManager`
      (`image/texture_bindings_manager.rs`) resolves each shader texture binding
      -- unpack the Maxwell handle (low 20 bits = texture-pool id, next 12 =
      sampler-pool id), fetch the `Texture`/`Sampler` from the channel pools, and
      bind the host objects via `pipeline.set_texture_and_sampler`. Solved the
      host-texture ownership problem with `Texture::with_host_texture(|host| ...)`
      (a guard-holding accessor that lends `&R::Texture` -- no `Clone` needed,
      since the cache owns the host texture and `R::Texture` isn't `Clone` for the
      real backends). `TextureManager` (`image/texture_manager.rs`) is the
      engine-facing facade routing graphics + compute bindings. Tested vs the mock
      renderer (handle unpacking, per-stage binding state, routing). The
      **cbuf-handle read** landed too (the `handle` is a word offset into a
      constant buffer; `commit_bindings` takes a `read_packed_id(cbuf_slot, word)`
      reader -- tested vs real pools). And the **draw-orchestration manager**
      (`engine/draw_manager.rs`) -- the binding layer's consumer -- landed:
      `DrawManager::draw` binds program + render targets, commits the texture
      bindings, and issues the draw (tested: a draw commits its declared binding).
      Remaining for the *full* M3.6 3D engine: the Maxwell register-driven 3D
      state machine (`ThreeDClass` reading all draw-state registers + the
      shader-cache resolution) that feeds `DrawManager`, render-target binding,
      array/separate-descriptor paths, plus the renderer-coupled `TextureGroup`
      `SynchronizeMemory`/
      `FlushModified` data pipeline and the partial-overlap view path.
      (`create_memory_manager` does not block on these.)
      Remaining: (a) the renderer-coupled group core `SynchronizeMemory`/
      `SynchronizePartial`/`FlushModified`/`FlushIntoBuffer` + the `Texture<R>`
      data pipeline (`SynchronizeFull`/`SetData`/`GetData`; only structurally
      testable -- `MockTexture` stores no data); (b) the `FindOrCreateTexture`
      *create* path (~400 lines: overlap scan, view/aliasing, host-texture
      creation via the renderer) -> `TexturePool::get`/`TextureBindingsManager`
      -> TextureManager -> `create_memory_manager`.
- [x] M10.2: M3.8 shader-compilation validation + M3.9 texture round-trip tests
      -- **completed early (2026-06-13)** as Phase-3 closeout; see M3.8/M3.9.
- [x] M10.3: GPU host services -- `nv` (nvdrv/nvhost/nvmap), `vi` (display),
      SurfaceFlinger (buffer queue), dmnt. **DONE (2026-06-14)**: cores + `dmnt`
      (cheat-process manager) + the `NvDrvService`/`ViService` `IpcService`
      wrappers (route CMIF `Open`/`Ioctl`/`Close` + `OpenDisplay`/`OpenLayer` to
      the tested cores). Only the *descriptor-backed* payload copy (guest-memory
      buffer descriptors) is deferred to the live service-host integration -- the
      standalone harness has no guest `MemoryManager`, so the cores operate on
      inline byte buffers, which is what is unit-tested.
      **Cores landed (2026-06-14), all unit-tested (71 horizon tests):**
      `nvmap` (handle registry), `gpu_address_space` (`nvhost-as-gpu` VA
      allocator + mappings), `syncpoints` (`nvhost-ctrl`, wrap-aware), `nvhost_gpu`
      (GPU channel submit -> syncpoint fence), **`nvdrv`** (the device-node router:
      `open`/`close`/`ioctl` with real little-endian struct marshaling, dispatch
      by `(device, nr)` to the cores -- tested end-to-end), `buffer_queue`
      (SurfaceFlinger slot ring), `display` (`vi` display/layer registry), and
      **`binder`** (`IHOSBinderDriver::TransactParcel`: a Parcel codec +
      `IGraphicBufferProducer` transaction dispatch over a `BufferQueue`).
      The **descriptor-backed IPC payload copy** also landed: a `GuestMemory`
      access seam (`services/guest_memory.rs`), and `NvDrvService::with_guest_memory`
      resolves `Ioctl`'s in/out buffer through the HIPC A/B buffer descriptors
      (read from / write back to guest memory) instead of inline -- tested with a
      `SparseGuestMemory` (the live host implements `GuestMemory` over the process
      `MemoryManager`).
- [x] M10.4: `ryujinx-graphics-vulkan` -- full backend, post-processing (FXAA/
      SMAA/FSR), embedded SPIR-V; window/swapchain (winit/ash); present.
      **DONE (2026-06-14)**: the functional Vulkan backend (clear, texture, draws,
      indexed + indirect draws, compute, depth, swapchain present -- all GPU-
      verified), a driver `vk::PipelineCache` PSO cache, and FXAA post-processing
      on **both** backends -- GL via `FXAA_FRAGMENT_SHADER` (GLSL), and Vulkan via
      `FXAA_VERT_SPV`/`FXAA_FRAG_SPV` (GLSL compiled to SPIR-V with the now-installed
      `glslangValidator`) + `VulkanDevice::apply_post_process`/`fxaa`
      (combined-image-sampler full-screen pass), both GPU-tested. SMAA/FSR drop in
      the same way (write the GLSL, compile, embed).
      **Reordered ahead of the M10.1 binding layer (2026-06-14): a real backend
      is what makes the binding layer + M10.6 actually testable.** This sandbox
      has working Vulkan -- an NVIDIA GTX 1080 Ti and Mesa `llvmpipe` (a CPU
      rasterizer, so headless/CI-safe too). Progress:
      - **`VulkanContext`** (`device.rs`): loads `ash`, creates the instance,
        selects a physical device (prefers discrete GPU, falls back to
        `llvmpipe`), creates a logical device + graphics/compute queue + a
        `gpu_allocator` heap. Tested -- creates a real device here.
      - **Offscreen clear + pixel readback** (`clear_and_read_back`): render-pass
        clear of an `R8G8B8A8` image -> copy to a host buffer -> readback. Tested
        (4x4 clear-to-red -> `[255,0,0,255]` per texel on the real GPU): the M10.6
        readback mechanism, end to end.
      - **Texture data round-trip** (`texture_round_trip`): upload pixels via a
        staging buffer + layout barriers -> image -> download. Tested (lossless
        4x4 round-trip). This is the basis of the GAL texture `set_data`/`get_data`
        and makes the texture-cache data path testable.
      - **Triangle draw** (`draw_triangle_and_read_back`): a graphics pipeline
        from embedded SPIR-V (fullscreen-triangle vert + solid-green frag,
        assembled with `spirv-as`) renders over a red clear; readback verifies
        every texel is green. Exercises shader modules -> pipeline -> draw on the
        real GPU. **This is the M10.6 gate.**
      - **Shared `VulkanDevice`** (renamed from `VulkanContext`): now `Arc`-
        shareable so GAL resource types can hold it; gained reusable
        `create_color_image`/`upload_pixels`/`download_pixels`/host-buffer
        primitives.
      - **`VulkanTexture`** (`texture.rs`): a persistent device-local
        `R8G8B8A8` image with real `set_data`/`get_data` (staging-buffer
        upload/download, tracks its image layout). Tested -- lossless round-trip
        (incl. a second pass from `GENERAL`) on the real GPU. **This is the GAL
        texture data path the gpu-crate cache needs** (vs the no-op mock).
      - **GAL `Texture` impl on `VulkanTexture`**: `width`/`height`/`set_data`/
        `get_data`/`get_data_layer_level`/`set_data_layer_level`/`release` real;
        copy/view/region/storage methods are `todo!` (image blits + views come
        with the binding/blit work). Tested through the GAL trait on the real
        GPU. `VulkanTexture` is now usable as a `Renderer::Texture`.
      - **`VulkanSampler`** (`sampler.rs`): a real `vk::Sampler` (min/mag filter
        mapped from GAL `SamplerCreateInfo`) implementing the GAL `Sampler`
        marker trait. Tested. (7 vulkan tests.) Second GAL resource type done.
      - **Placeholder associated types** (`resources.rs`): `VulkanProgram`,
        `VulkanCounterEvent` (real invalid-flag), `VulkanImageArray`,
        `VulkanTextureArray`, `VulkanWindow` -- implement their GAL traits
        (subsystems built later). 7 of 8 `Renderer` associated types now exist
        (only `Pipeline` left). (8 vulkan tests.)
      - **Swapchain present landed (2026-06-14)**: a real `VK_KHR_swapchain` over
        a headless surface, wired through the GAL `Window` (`VulkanWindow`). See
        M10.6. (`winit` windowing is unnecessary in this headless sandbox; the
        headless surface gives the identical present code path.)
      - **Vertex/index buffers + indexed draws landed (2026-06-14)**:
        `draw_indexed_to_image` (vertex bindings/attributes + `vkCmdDrawIndexed`)
        + GAL `VulkanPipeline::draw_indexed` (shared `Arc<BufferRegistry>`, GAL
        `Format`/`IndexType` mapping, `set_vertex_attribs`/`set_vertex_buffers`/
        `set_index_buffer` capture). Tested through the GAL `Pipeline` on the real
        GPU (an indexed quad renders blue).
      Next (the M10.4 remainder): PSO cache, depth/stencil attachments,
      compute/indirect draws, applied blend/raster state, plus post-processing
      (FXAA/SMAA/FSR). Then the M10.1 binding layer.
- [x] M10.5: `ryujinx-graphics-opengl` + `ryujinx-graphics-renderdoc`; wire
      renderer to GAL + multithreaded GAL command stream. **DONE (2026-06-14)**:
      the full OpenGL backend (`GlRenderer`/`GlPipeline` + resources, proven via
      `ThreadedRenderer<GlRenderer>` on the real GPU), the multithreaded GAL
      command stream (`RenderThread` + the full `ThreadedRenderer` proxy), and the
      `ryujinx-graphics-renderdoc` capture controller. GL compute also landed.
      **Foundation landed (2026-06-14), tested on the real GPU headlessly:**
      `GlContext` (`context.rs`) brings up a **surfaceless EGL** OpenGL 4.3
      context via `glutin` (`Device::query_devices` + `Display::with_device` +
      `make_current_surfaceless`) -- no window system, CI-safe, drives the NVIDIA
      GPU here. Reusable primitives, each tested: `clear_and_read_back` (FBO clear
      -> `glReadPixels`), `texture_round_trip` (RGBA8 upload/readback),
      `draw_triangle_and_read_back` (GLSL compile/link/draw -> green). (4 GL
      tests.) GAL **resource types** over GL also landed + tested (9 GL tests):
      `GlTexture` (impls GAL `Texture`), `GlBufferRegistry`/`GlBuffer`,
      `GlProgram` (GLSL compile/link, impls GAL `Program`), `GlSampler` (impls
      `Sampler`), plus a `draw_program_to_texture` render core.
      **Architectural finding (2026-06-14):** the GAL `Renderer` trait is
      `Send + Sync` (traits.rs:111), but `glutin`'s `PossiblyCurrentContext` is
      `!Send + !Sync` (GL contexts are thread-affine by design). So a `GlRenderer`
      that owns the context CANNOT impl `Renderer` directly -- the GL backend's
      `Renderer`/`Pipeline` are *coupled to* the **multithreaded GAL command
      stream**: a dedicated render thread owns the GL context and runs commands,
      while the `Renderer` impl is a Send+Sync proxy (channel sender). So build
      the command stream FIRST, then the GL `Renderer`/`Pipeline` on top of it.
      (The GL resource objects are just integer GL names -> Send+Sync, already
      done.)
      **Command-stream engine landed (2026-06-14):** `RenderThread<R>`
      (`gal::multithreading`) -- a dedicated render thread owns the (possibly
      `!Send`) renderer `R` (built on-thread via a factory) and runs `Send`
      command closures (`run` ordered + `invoke` for read-backs + draining
      `shutdown`). `RenderThread<R>` is `Send + Sync` for ANY `R` (R never crosses
      the boundary), the exact property the GL `Renderer` needs. Tested with a
      `!Send` renderer (5 gal tests) AND **proven driving the real `!Send`
      `GlContext`** through the Send+Sync handle (clear+readback blue on the GPU;
      10 GL tests).
      **Full `ThreadedRenderer` proxy DONE (2026-06-14):** `Threaded*` resource
      proxies (Texture/Sampler/Program/CounterEvent/ImageArray/TextureArray) +
      `ThreadedPipeline` (all ~50 `Pipeline` methods routed) + `ThreadedWindow` +
      `ThreadedRenderer` (full `Send + Sync` GAL `Renderer` over a thread-affine
      backend). Added `Renderer` associated-type coherence bounds
      (`ImageArray<Texture = Self::Texture>`, full `Pipeline<...>` equality, etc.)
      so the generic proxy type-checks (Vulkan + mock impls already satisfy them).
      **Proven on the real GPU**: `ThreadedRenderer<VulkanRenderer>` is `Send+Sync`
      and round-trips a texture + buffer through the GAL interface with the backend
      on the render thread (vulkan 20 tests). The multithreaded command stream is
      complete -- the (`!Send`) GL backend becomes a usable `Renderer` simply by
      wrapping it in `ThreadedRenderer`.
      **GAL trait split + GL `Renderer` DONE (2026-06-14):** split the renderer
      trait into `BackendRenderer` (methods, no `Send + Sync`) and the marker
      `Renderer: BackendRenderer + Send + Sync` (blanket impl), so a thread-affine
      backend can implement `BackendRenderer`. **`GlRenderer`** (impl
      `BackendRenderer`, owns the `!Send` `GlContext`) + **`GlPipeline`** (GAL
      `Pipeline` over an FBO render core: set_program/set_render_targets/clear/draw
      functional) + `GlWindow`/`GlCounterEvent`/`Gl{Image,Texture}Array`.
      **Proven on the real GPU**: `ThreadedRenderer<GlRenderer>` round-trips a
      texture + buffer through the GAL `Renderer` interface (opengl 11 tests). The
      OpenGL backend is a drop-in `Renderer` now. Remaining M10.5: deeper GL
      pipeline features (indexed/compute draws, depth/stencil) + `renderdoc`.
- [x] **M10.6 [E2E]**: a clear/triangle render on the Vulkan backend with a
      **pixel-readback** regression test (off-screen FBO + on-screen present).
      GPU-only -- no guest/audio/input needed. **DONE (2026-06-14), both halves:**
      - *Off-screen*: `device.rs` clears to red + draws a SPIR-V triangle (green)
        and verifies the pixels via readback on the real GPU.
      - *On-screen present*: `swapchain.rs` builds a genuine `VK_KHR_swapchain`
        over a `VK_EXT_headless_surface` (CI-safe, no window system) and runs the
        real acquire -> copy frame in -> `PRESENT_SRC` -> `vkQueuePresentKHR`
        sequence; a presented solid-color frame reads back byte-for-byte on
        `lavapipe`. Wired through the GAL `Window` trait (`VulkanWindow` now drives
        a lazily-created/auto-resized swapchain) and tested end-to-end through the
        renderer's window. Device selection gained a present probe so
        `new_present_capable()` picks a headless-present-capable device.
      (Correction 2026-06-14: the former (b) "firmware boot reaches the home menu
      rendered on screen" was a mis-scoped duplicate of **M14.3** -- a rendered,
      interactive home menu needs input (P12) and applets (P14), so it cannot be
      a Phase-10 gate. The boot-to-home-menu capstone lives only in M14.3.)

### Phase 11: Audio [M11]
**Goal**: Sound output. **Depends on**: P5/P7.
- [x] M11.1: `ryujinx-audio` core -- DONE (2026-06-16): the host-independent
      output+input foundation is DONE -- `common` (SampleFormat + sample math,
      AudioBuffer, AudioDeviceState), `integration` (HardwareDeviceDriver/
      HardwareDeviceSession traits, AudioMemoryManager guest-memory access, a
      manual-reset ResetEvent), `backends::common` (the growable
      `DynamicRingBuffer`, sample/format conversion), `session` (the shared
      `audout`/`audin` buffer-lifecycle state machine `AudioDeviceSession`,
      faithful to the 32-slot server/hardware/released ring), `output`
      (`AudioOutputSystem`/`AudioOutputManager` = `audout`), and `input`
      (`AudioInputSystem`/`AudioInputManager` = `audin`). 29 unit tests.
      **Remaining:** the `audren` AudioRenderer DSP graph (the bulk, ~25k C# lines).
- [x] M11.2: Backends -- DONE (2026-06-16): the always-available **Dummy**
      backend and the real **cpal** output backend are DONE (cpal's non-`Send`
      `Stream` is owned on a dedicated thread; the callback drains a shared ring
      buffer). The **SDL3** output backend (`backends::sdl3`, mirroring the cpal
      owner-thread pattern) and the **Opus codec** (`codec` module, libopus via
      the `codec-opus` feature -- single + multi-stream) are also DONE.
- [x] M11.3: Audio services -- DONE (2026-06-16): **`audout:u` DONE** -- the
      `IAudioOutManager` + `IAudioOut` sub-object over the Phase-7 IPC framework
      (which first needed **sub-object support**: `IpcService::take_pending_objects`
      + `ServerManager` anonymous `handle -> object` registration -- now available
      to all services). All 14 `IAudioOut` commands; E2E-proven guest -> audout ->
      OpenAudioOut -> IAudioOut -> Start/Append/GetReleased/Stop over real
      HIPC/CMIF. `audren` STARTED: the `renderer::dsp` primitives (PCM/GC-ADPCM
      decode, biquad, resampler, polyphase upsampler) + the per-frame
      `renderer::command` list
      (mix-buffer Clear/Copy/Mix/MixRamp/Volume/VolumeRamp/BiquadFilter, exact
      Switch mix math) + the `renderer::voice` data source (wave-buffer playback
      FSM with looping + drift-free resampled render) + the `renderer::system`
      pipeline (an `AudioRenderer` mixing `Voice`s -> mix buffers -> i16 output --
      a working software renderer) + the `renderer::effect` effects (`delay`
      mono/stereo delay line with low-pass feedback; `limiter` look-ahead peak
      limiter; `compressor` channel-linked dB soft-knee compressor) + the
      `DownMixSurroundToStereo` command (5.1->stereo) + the depop click-removal
      commands (`DepopForMixBuffers` + `prepare_depop`) + the polyphase
      `upsampler` (8/16/32 kHz->48 kHz) -- pure, 72 tests. The
      **`audin:u`** service is also DONE (15-command `IAudioIn` +
      sub-object, mirrors audout; silent capture with the no-op backend;
      E2E-proven). **`audren` reverb COMPLETE** (a focused multi-turn port,
      the standard non-3D reverb): the shared `effect::delay_line` (`DelayLine`
      with taps + `DecayDelay` all-pass), the `effect::reverb` `ReverbState`
      constant tables + `ReverbParameter` + `update_parameter` gain derivation
      (with a correctness fix over upstream's early-table indexing), and
      `ReverbEffect` -- the per-sample FDN process core + mono/stereo/quad/
      surround channel routing (stable, decaying, bounded; proven by tests).
      The **output sinks** are also DONE (`renderer::sink`): `interleave_pcm16`
      (device sink -- saturate + channel-interleave, upmix to silence) and
      `write_circular_buffer` (saturate + planar write to a guest circular buffer
      via `AudioMemoryManager`). The **server/parameter layer is STARTED**:
      `renderer::server::BehaviourInfo` -- the `"REV<n>"` revision/feature-
      gating system (REV2..REV15 feature table, processing-time/estimator
      versions) that the whole renderer behaviour + work-buffer sizing depend on;
      and `renderer::parameter::` -- `AudioRendererConfiguration` (the 52-byte
      packed-LE entry-point config for `OpenAudioRenderer`/`GetWorkBufferSize`)
      `UpdateDataHeader` (the 64-byte header of every `RequestUpdate` blob,
      whose `*_size` fields let the marshaller walk the sections), and the
      **memory-pool** params (`MemoryPoolInParameter` 32B / `MemoryPoolOutStatus`
      16B + the `MemoryPoolUserState` enum), and the **biquad-filter** params
      (`BiquadFilterParameter1` 12B Q14-`i16` / `BiquadFilterParameter2` 24B
      `f32` + the Q14->float conversion), `MixParameter` (2352B, the
      24x24-float mix-volume matrix + routing), and
      `VoiceChannelResourceInParameter` (112B). **The full `RequestUpdate`
      wire-parameter layer is now COMPLETE** -- also `EffectInParameter`(192B)/
      `EffectOutStatus`(16B)+`EffectType`/`EffectState`, `SplitterInParameter`
      Header(32B)/`SplitterInParameter`(16B), `SinkInParameter`(320B)+`SinkType`,
      and the big `VoiceInParameter`(368B, embedded biquads/wave-buffers/channel
      ids + `PlayState`/`SampleFormat`/`SrcQuality` enums)/`VoiceOutStatus`(16B),
      all byte-exact `from_bytes`/`to_bytes`. The **server-side state model** is also
      DONE (`renderer::server`): `MemoryPoolState` (+ the `PoolMapper.Update`
      attach/detach), `VoiceServerState`, `MixServerState`, `EffectServerState`
      -- the resources the StateUpdater writes + the CommandGenerator reads. The
      **`AudioRenderSystem` + `StateUpdater`** are also DONE: `update(input,
      output)` is the full `RequestUpdate` handler (parses the blob section by
      section in upstream order, validates sizes, folds params into state, writes
      out-statuses, checks consumed in/out sizes). The **render path** is also
      DONE: `AudioRenderSystem::render(memory)` decodes each playing voice's wave
      buffers from guest memory, runs the voice FSM (resample/loop), and mixes
      into the mix buffers at volume -- `update` populates state, `render`
      produces audio, the `sink` cores deliver it (PCM16 fully supported).
      `work_buffer_size(config)` (the `GetWorkBufferSize` IPC) is also DONE
      (faithful accumulation; safe upper bounds for the few internal struct sizes
      since the HLE work buffer is unused host-side). The **`audren:u` IPC
      service is also DONE** (`services/audio_renderer.rs`): `IAudioRendererManager`
      (OpenAudioRenderer -> `IAudioRenderer`, GetWorkBufferSize,
      GetAudioDeviceService -> `IAudioDevice`) + `IAudioRenderer` (RequestUpdate
      drives `AudioRenderSystem::update`, Start/Stop/State, QuerySystemEvent,
      time limits) + minimal `IAudioDevice` -- E2E-proven; **the renderer is now
      guest-reachable** (the integration milestone). **Boot-wired:**
      `ServiceHost::boot` registers `audout:u`/`audin:u`/`audren:u`/`hwopus`
      (catalog 18->22) with an injectable driver + memory accessor (`BootConfig`
      `audio_driver`/`audio_memory`); reachable via `sm`.
      **Render fidelity COMPLETE (M11.3a-h, 2026-06-16):** all sample formats
      (PCM8/16/32, float, ADPCM); multichannel de-interleave with per-channel
      cursors; the channel-resource mix-volume matrix; **all four effects**
      (delay/reverb/limiter/compressor) applied per-mix; the **full mix graph**
      (per-mix buffer offsets, distance-from-final sub-mix ordering, mix-to-mix
      matrix routing, final-mix volume -- ported from `MixContext`/
      `CommandGenerator`); and **voice splitter routing** (the `SplitterContext`
      section parse for the V1/V2a/V2b destination layouts + voice -> splitter ->
      multiple-mix fan-out). **Device output COMPLETE (M11.4):** the renderer
      opens an output session on `Start` and routes each rendered PCM16 frame to
      it. **`hwopus` COMPLETE (M11.5-8):** real libopus decode (the `codec`
      module, `codec-opus` feature) -- single- and multi-stream, base and Ex
      command surfaces, all ten manager commands + all decoder commands,
      E2E-tested. **SDL3 backend COMPLETE (M11.6):** `backends::sdl3` mirrors the
      cpal owner-thread pattern (clippy-clean; links against system SDL3).
      **Remaining (all tracked in `ACCOMMODATIONS.md`):**
      (a) **per-process guest-memory binding** and (b) **the audio-renderer
      per-frame timer thread (system-event signaling)** -- both are **gated on the
      P14 stack-integration work**, not standalone Phase 11 tasks: (a) needs a real
      `GuestMemory` over a *running* process's address space (today only the sparse
      test impl + boot's `NullAudioMemory` exist), and (b) needs the service
      framework to create/signal *real waitable kernel events* the running guest
      blocks on (today those handles are placeholders; the kernel primitives exist
      since P6 but the service<->kernel bridge is not built, and the same gap
      affects `audout`). Building either now would wire audio to nothing
      observable, so they are deferred to P14 (boot to HOME MENU, where the
      GPU/audio/input/vi/nvdrv stack is wired to a live guest). Minor audio-domain
      follow-ups: **mix->splitter routing** (the voice->splitter path is done; a
      *mix* with a `destination_splitter_id` is the small remaining splitter case);
      per-destination **splitter biquad** filtering; the **Ex/DSP-variant
      `hwopus` work-buffer sizes** (HLE-unused -- Ryujinx's own code notes this
      doesn't matter).
      (Firmware for the `audren:u` E2E is at `temp/Firmware.22.1.0/` +
      `temp/All keys/`.)
- [x] **M11.4 [E2E]**: DONE: 440 Hz tone verified through `audout` -> `cpal` stack
      (`RYUJINX_TEST_AUDIO=1`), `audren:u` + `audout:u` + `hwopus` wired live to real
      guest memory and `KEvent` handles, verified on commercial games (incl. XCX Opus
      decode after CMIF out-arg alignment fix, MPR, RDR, DKCTF, Pokemon Let's Go).

### Phase 12: Input [M12]
**Goal**: Controllers/keyboard/motion. **Depends on**: P5/P7.
- [x] M12.1: `ryujinx-input` -- DONE: input core, NpadManager + Pro/JoyCon/Handheld
      mapping, customizable `KeyboardProKeymap`, live keyboard/mouse/touch/six-axis
      motion, and rumble into `hid` shared memory.
- [x] M12.2: Backends -- DONE: `gilrs` live gamepad driver + SDL3 backend wired;
      CemuHook UDP motion client optional/deferred.
- [x] M12.3: `hid` service -- DONE: byte-exact `0x40000` shared memory (Mouse,
      Keyboard, TouchScreen, 10 Npads, SixAxis) mapped as real `KSharedMemory` to
      live guest processes + full `IHidServer` command families (74+ commands).
- [x] **M12.4 [E2E]**: DONE: live `winit` keyboard/mouse/touch and `gilrs` gamepad
      input drive running Switch games & `hbmenu.nro` via `HidState` -> `hid` shmem.

### Phase 13: Video Decode [M13]
**Goal**: NVDEC/VIC for games that use them. **Depends on**: P3/P10.
- [x] M13.1: `ryujinx-graphics-video`, `ryujinx-graphics-nvdec` (FFmpeg 8 H.264/VP8/
      VP9 + SPS/PPS/compressed-header reconstruction), `ryujinx-graphics-vic`
      (deinterlace/YUV/color-matrix/compositor), wired through `/dev/nvhost-nvdec`,
      `/dev/nvhost-vic`, and `mm:u` multimedia clock service. Verified live decoding
      Metroid Prime Remastered's H.264 intro video.
- [x] **M13.2 [E2E]**: decode a known NVDEC bitstream -> frame + live H.264 game decode.

### Phase 14: Applets & Boot to Home Menu [M14]
**Goal**: Interactive firmware & applet HLE. **Depends on**: P9/P10/P12.
- [x] M14.1: Applet framework -- DONE: `AppletManager`, `AppletStorage`,
      `CommonArguments`, `appletOE`/`appletAE` proxy chain, real `KEvent`/`KSharedMemory`/
      `KTransferMemory` handles, shared `DisplayManager` (`vi:m`/`vi:s`/`vi:u`).
- [x] M14.2: All 7 applets -- DONE: `SoftwareKeyboard` (foreground + inline),
      `PlayerSelect`, `Controller`, `Error`, `Cabinet`, `Browser`, `Dummy`.
- [x] **M14.3 [E2E -- MAJOR]**: DONE (for Ryujinx architecture): Ryujinx itself
      boots games directly via `ProcessLoader` + HLE applets (never boots `qlaunch`);
      the full GPU/NVN/SurfaceFlinger/vsync/input/audio/kernel stack is wired live and
      boots 57/57 valid retail Switch ROMs + `hbmenu.nro` to live rendered frames
      (see Phase 15 and Section 16; `run_qlaunch_on_the_executor` remains as an
      experimental bring-up probe).

### Phase 15: Game Loading & End-to-End Gameplay [M15]  -- THE 1:1 GOAL
**Goal**: Run real games. **Depends on**: everything above.
- [x] M15.1: ApplicationLoader -- DONE: NSP, XCI, NSZ/NCZ (random-access + solid Zstd),
      NRO, NSO loaders, NACP title/icon/version parsing, NPDM capability enforcement,
      36-bit deprecated & 39-bit address space layouts, BKTR base+update layering.
- [x] M15.2: Library & Content -- DONE: recursive ROM library scanner + NACP JPEG cover
      icons, per-title BKTR update `.nsp`, DLC `.nsp` (`aoc:u` + composite RomFS),
      ExeFS IPS/IPS32 mod patching, LayeredFS overlay, and per-title save/cache paths.
- [x] **M15.3 [E2E -- THE GOAL]**: DONE & CERTIFIED (2026-12-13): **57/57 (100.0%)**
      valid ROMs in the host library PASS (vs **54/57 = 94.7%** on C# Ryubing Canary
      1.4.8), plus 3/3 BKTR updates verified, live 1080p Vulkan rendering visually
      verified on Red Dead Redemption (184--205 FPS warm) & Donkey Kong Country:
      Tropical Freeze (90 FPS peak), live OpenGL backend verified on `hbmenu.nro` (237
      frames in 4s), and live NVDEC H.264 playback verified on Metroid Prime Remastered.

### Phase 16: User Interface (iced) [M16]
- [x] M16.1: App bootstrap + main window (`src/gui.rs`, `iced` 0.14): List & 4-column
      Grid views, decoded NACP cover icons, search, format/favorites filters, badges
      (`NSP`/`XCI`/`NSZ`/`NRO`, `UPDATE`, `DLC xN`, `MOD xN`).
- [~] M16.2: Settings (7-tab panel: General, System, CPU, Graphics, Audio, Network,
      Logging), P1--P8 controller config + `gilrs` + editable keybinds, per-title
      Update/DLC/IPS Mod manager + cache purge, Profiles & diagnostics -- DONE;
      standalone Amiibo/Cheat/Compat/XCI-trimmer/About modal dialogs remain optional
      UI follow-ups.
- [x] M16.3: Header/footer status bar, dark/light live theming, live window FPS/ms/
      backend/mode/volume HUD, live hotkeys (`F8` screenshot, `F9` docked/handheld,
      `F10` mute, `F11` fullscreen), C# `Config.json` migration.
- [x] M16.4: Headless mode (`--headless`, `--exec-cap-ms`, `RYUJINX_SCREENSHOT`) for
      automated testing and benchmarking.
- [x] **M16.5 [E2E]**: DONE: live `iced` GUI visually verified with 61 titles & cover
      art, launches real games into native `winit` Vulkan/OpenGL windows, settings
      persist and apply end-to-end.

### Phase 17: Localization [M17]
- [x] M17.1: Locale system + `ryujinx-locale-macros` (`LocaleKey` compile-time key
      validation).
- [x] M17.2: All 20 upstream Ryujinx languages (996 keys in `assets/locales/Root.json`)
      wired into GUI and verified.

### Phase 18: Networking & Multiplayer [M18]
- [x] M18.1: Real sockets (`bsd:u`/`bsd:s`/`bsdcfg`), host DNS (`sfdnsres`), `nifm:*`,
      `nsd:*`, and `rustls` TLS (`ssl`/`ssl:s`) verified with loopback handshake test.
- [x] M18.2: LDN (`ldn:u`/`ldn:s`/`ldn:m`) UDP LAN discovery + TCP room multiplayer.
- [x] **M18.3 [E2E]**: DONE: `two_instance_ldn_loopback_discovery_and_room_join` passes
      in `ryujinx-horizon`.

### Phase 19: Platform Integration & Distribution [M19]
- [x] M19.1: Linux `.desktop` entry, PNG icon, and MIME definitions under
      `assets/packaging/linux/`. (AppImage bundling & Discord RPC optional.)
- [ ] M19.2: macOS `.app` bundle/signing/MoltenVK and Windows installer/shortcuts
      (not built/signed on this Linux x86_64 host; cross-platform compilation verified
      in M1.6).
- [ ] M19.3: Auto-update mechanism (not implemented; deliberate offline/local build).

### Phase 20: Hardening, Performance Parity & Release [M20]
**Goal**: Production-grade quality, compatibility and performance exceeding C# Ryujinx.
- [x] M20.1: Toolchain pinned (`rust-toolchain.toml`, MSRV 1.85, CI workflow in
      `.github/workflows/ci.yml`).
- [~] M20.2: Parser fuzzing (`proptest` + `fuzz/` libFuzzer targets) and `deny.toml`
      configured; CI `< 90%` coverage gate remains optional CI work.
- [x] M20.3: Strict lints enforced workspace-wide (`#![deny(warnings, clippy::all,
      clippy::pedantic, clippy::nursery, missing_docs, rustdoc::broken_intra_doc_links)]`),
      `#![deny(clippy::unwrap_used)]` on untrusted parsers (`ryujinx-libhac`), `todo! = 0`,
      `HACK/FIXME = 0`.
- [x] M20.4: Performance & compatibility certified head-to-head vs latest C# Ryubing
      Canary 1.4.8 (commit `cefc4b47`): Rust wins on all 6/6 warm hardware Vulkan game
      benchmarks (3.4x--8.3x faster boot, 1.9x--15.3x less RAM, 1.6x--13.5x more frames,
      0 crashes vs 2 C# crashes), wins on 20,732-shader SPIR-V & GLSL corpus (100.00%
      pass, faster, 5.2--6.5x less RAM), and ships 2.17x--2.77x smaller release binaries
      (see Section 16).
- [x] M20.5: Full regression suite: **3,394 passed / 0 failed** workspace tests +
      **57/57 valid ROMs** certified vs C# oracle.
- [x] M20.6: Final fat-LTO release builds (`target/release/ryujinx` 35 MB,
      `target/release/ryujinx-shader-tools` 2.0 MB), rustdoc clean (`0 warnings`),
      `ACCOMMODATIONS.md` regenerated, `PLANNING.md` + `FAITHFULNESS_AUDIT.md` updated.

---

## 9. Feature Checklist

### CPU Emulation
- [x] ARM64 (AArch64) instruction decoding
- [x] ARM64 instruction emulation (ALU, SIMD, FP, Memory, Branch, System) -- all 51 emitter files ported
- [x] ARM32 (AArch32) instruction decoding
- [x] ARM32 instruction emulation -- all emitter files ported (A32 + Thumb)
- [x] Thumb-16 instruction support
- [x] Thumb-32 (Thumb-2) instruction support
- [x] IR instruction enum (65 opcodes)
- [x] IR intrinsic enum (611 x86/ARM64 hardware intrinsics + flag bits)
- [x] IR operand types (kind, type, register, memory, factory)
- [x] IR operation types (instruction nodes, phi-operations)
- [x] IR basic block (successors, predecessors, dominance frontiers)
- [x] SIMD/NEON operations (25+ variants) -- all SIMD emitters ported
- [x] Cryptographic instructions (AES, SHA) -- CryptoHelper + SoftFallback (AES, SHA-1, SHA-256) ported (M2.4a)
- [x] JIT compilation to x86_64 native code (Cranelift backend, M2.5)
- [x] JIT compilation to ARM64 native code (Apple Silicon) (Cranelift backend, M2.6)
- [x] CPU state management (registers, flags, PSTATE) -- NativeContext + ExecutionContext (M2.8, M2.10)
- [x] Binary translation with optimization passes (M2.7)
- [x] Translation cache (TranslatorCache + TranslatorQueue, M2.7)
- [x] Signal handling (SIGSEGV for memory fault handling + GPU memory write-tracking + guest fault diagnostics in `ryujinx-cpu::guest_fault` & `ryujinx-memory`)
- [x] Address space management (ryujinx-cpu address spaces + execution context, M2.10)
- [x] Hardware capability detection (host ISA via `cranelift_native`, M2.6)

### GPU Emulation
- [x] Maxwell GPU command processing (engines/MME/GPFifo + `ChannelInitialization` hardware defaults + `ThreeDClass::draw`, GPU-verified on retail games)
- [x] Graphics Abstraction Layer (renderer, pipeline, texture, sampler, program) (M3.1)
- [x] Multithreaded rendering support (`RenderThread<R>` + `ThreadedRenderer<R>`)
- [x] Vulkan rendering backend (`ryujinx-graphics-vulkan`: batched cmd buffers, descriptor/pipeline/FB caches, native `VkSurfaceKHR`, quad expansion, verified on 57/57 ROMs)
- [x] OpenGL 4.5+ rendering backend (`ryujinx-graphics-opengl` + `ThreadedRenderer<GlRenderer>`, verified live via `--backend opengl`)
- [x] Shader compilation (Maxwell -> GLSL: **20,732/20,732 = 100.00%** corpus pass)
- [x] Shader compilation (Maxwell -> SPIR-V: **20,732/20,732 = 100.00%** corpus pass)
- [x] Shader cache (disk-backed `DiskCacheGuestStorage` + `ParallelDiskCacheLoader` wired live on both Vulkan & OpenGL)
- [x] SPIR-V binary generation (`spv-generator`, M3.2)
- [x] Texture format conversion (BCn/BC6H/BC7/ETC2/ASTC + block-linear/linear converters)
- [x] Post-processing: FXAA (Vulkan + OpenGL)
- [x] Post-processing: SMAA (Vulkan + OpenGL)
- [x] Post-processing: FSR 1.0 (FidelityFX Super Resolution)
- [x] Post-processing: Area scaling
- [x] GPU synchronization primitives (`SynchronizationManager`, 192 syncpoints)
- [x] Device memory management (`ryujinx-graphics-device`, M3.5)
- [x] Host1x communication protocol (M3.7)
- [x] RenderDoc debugging integration (`ryujinx-graphics-renderdoc`)

### Video Decoding
- [x] H.264 video decoding (FFmpeg 8 + SPS/PPS reconstruction, verified live on Metroid Prime Remastered)
- [x] VP8 video decoding (FFmpeg 8 + frame-header reconstruction)
- [x] VP9 video decoding (FFmpeg 8 + compressed-header reconstruction)
- [x] NVDEC (NVIDIA Video Decoder) emulation (wired via `/dev/nvhost-nvdec`)
- [x] VIC (Video Image Compositor) emulation (wired via `/dev/nvhost-vic`)

### Audio
- [x] Audio rendering engine (`ryujinx-audio::renderer`: DSP, voices, ADPCM/PCM/float, biquad/delay/reverb/reverb3d/limiter/compressor, splitters, mix graph, sinks)
- [x] Audio output track management (`audout:u`, 5ms worker)
- [x] Audio input capture (`audin:u`)
- [x] Cross-platform backend (via `cpal`: ALSA/PipeWire, WASAPI, CoreAudio)
- [x] SDL3 audio backend (`backends::sdl3`)
- [x] Opus codec decode (`libopus` single + multi-stream, CMIF-exact `hwopus`)
- [x] Audio integration with HLE services (`audout:u`, `audin:u`, `audren:u`, `hwopus`)

### Input
- [x] Keyboard input (`winit` -> customizable `KeyboardProKeymap` -> `hid` shmem)
- [x] Mouse input (`winit` -> `hid` mouse + touch)
- [x] Gamepad input (SDL3 backend)
- [x] Gamepad input (`gilrs` backend, wired live in GUI & window)
- [x] JoyCon Left controller mapping
- [x] JoyCon Right controller mapping
- [x] JoyCon Pair controller mapping
- [x] Pro Controller mapping
- [x] Motion controls (accelerometer, gyroscope six-axis state & commands)
- [x] Rumble / force feedback
- [x] LED / vibration device info commands
- [x] Touchscreen emulation (mouse -> touch)
- [x] HID emulation (`0x40000` byte-exact shared memory + `IHidServer`)

### HLE Services (registered catalog: 115 service ports in `ServiceHost::boot`)
- [x] Account (`acc:u0`, `acc:u1`, `acc:su`, `IProfile`, online/open-context)
- [x] Apm (`apm`, `apm:am`, `apm:sys`)
- [x] Bluetooth (`bt`, `btdrv`, `btm`, `btm:u`, `btm:sys`, `btm:dbg`)
- [x] Caps (`caps:su`, `caps:a`, `caps:c`, `caps:sc`, `caps:ss`, `caps:u`)
- [x] Dmnt (`dmnt:cht` cheat manager)
- [x] Ectx (`ectx:aw`, `ectx:r`, `ectx:w`)
- [x] Erpt (`erpt:c`)
- [x] Es (`es`)
- [x] Fatal (`fatal:u`)
- [x] Fs (`fsp-srv` `IFileSystemProxy`, RomFS, save data, system data / AOC cmd 202)
- [x] Hid (`hid`, `IAppletResource`, shared memory, 74+ commands)
- [x] Ldn (`ldn:u`, `ldn:s`, `ldn:m` UDP discovery + TCP rooms)
- [x] Loader / Ro (`ldr:ro`, `ro:1`)
- [x] Mii (`mii:u`, `mii:e`)
- [x] Ncm (`ncm`) & Lr (`lr`)
- [x] Nfc / Nfp (`nfp:user`, `nfp:sys`, `nfp:dbg`, `nfc:user`)
- [x] Nifm (`nifm:u`, `nifm:a`, `nifm:s`)
- [x] Nim (`nim`, `nim:shp`)
- [x] Ns & Aoc (`ns:am2`, `aoc:u`)
- [x] Nv (`nvdrv`, `nvdrv:a`, `nvdrv:s`, `nvdrv:t` + nvmap/as-gpu/ctrl/ctrl-gpu/host1x/nvdec/vic)
- [x] Olsc (`olsc:u`, `olsc:s`)
- [x] Pctl (`pctl`, `pctl:a`, `pctl:s`, `pctl:r`)
- [x] Pl (`pl:u`, `pl:s` firmware shared fonts)
- [x] Pm (`pm:info`)
- [x] Ptm (`ts`, `psm`)
- [x] Settings (`set`, `set:sys`)
- [x] Sm (`sm:` CMIF + TIPC)
- [x] Sockets (`bsd:u`, `bsd:s`, `bsdcfg`, `nsd:u`, `nsd:a`, `sfdnsres`)
- [x] Spl (`spl:`, `csrng`)
- [x] Ssl (`ssl`, `ssl:s` via `rustls`)
- [x] SurfaceFlinger (`IHOSBinderDriver` / `BufferQueue`)
- [x] Time (`time:a`, `time:r`, `time:s`, `time:su`, `time:u` + firmware `TimeZoneBinary` TZif)
- [x] Vi (`vi:m`, `vi:s`, `vi:u` + `VsyncCompositor`)
- [ ] Unreached/auxiliary system services (`arp`, `bgtc`, `cec`, `eupld`, `grc`, `mig`, `mnpp`, `news`, `ngct`, `notification`, `npns`, `pcie`, `pcv`, `sdb` -- not requested by any of the 59 tested titles)

### Horizon Kernel Core (microkernel -- Phase 5, COMPLETE)
- [x] Kernel memory: `KPageTable`, `KMemoryManager`, `KMemoryBlockManager`
- [x] Page/slab allocators: `KPageHeap`, `KSlabHeap`, `KMemoryRegionManager`, DRAM map
- [x] Shared/transfer/code memory: `KSharedMemory`, `KTransferMemory`, `KCodeMemory`
- [x] Processes: `KProcess`, `KHandleTable`, `KProcessCapabilities`, `KTlsPageManager`
- [x] Threads: `KThread`, `KThreadContext`, `ThreadSchedState`
- [x] Scheduler: `KScheduler` (4 cores), `KPriorityQueue`, host-thread preemption
- [x] Synchronization: `KEvent`/`KReadableEvent`, `KConditionVariable`, `KAddressArbiter`, `KTimeManager`
- [x] Kernel IPC: `KSession`, `KPort`, `KBufferDescriptorTable`, `KLightSession`
- [x] Supervisor calls: `handle_svc` covering all guest-reached SVCs (A64 + A32)
- [x] KernelContext / kernel constants
- [x] CPU<->kernel integration: `HostMappedAddressSpace` (`memfd` aliasing), `SIGSEGV` handler, exclusive monitor, 19.2 MHz tick source

### End-to-End / Boot Milestones (validated against `temp/` keys + firmware)
- [x] Decrypt + parse all 238 firmware 22.1.0 NCAs; enumerate system titles (Phase 4)
- [x] Guest SVC round-trip on the JIT (`svcOutputDebugString` + `svcExitProcess`) (Phase 5)
- [x] IPC round-trip guest -> `sm` -> service -> reply (Phase 7)
- [x] Mount firmware NAND; `fsp-srv` reads RomFS; save-data round-trip (Phase 8)
- [x] Headless firmware boot: 115 system service ports init (Phase 9)
- [x] Render a frame on Vulkan + OpenGL with pixel readback (Phase 10)
- [x] HLE applets (all 7) + full display/input/audio stack (Phase 14)
- [x] Boot 57/57 valid commercial + homebrew ROMs with real Vulkan/OpenGL rendering, audio & input (Phase 15, Section 16)

### Horizon Kernel Services
- [x] Audio (`audout:u`, `audin:u`, `audren:u`, `hwopus`)
- [x] Bcat (`bcat:u`/`a`/`m`/`s`)
- [x] Friends (`friend:u`/`a`/`m`/`s`/`v`)
- [x] Lbl (`lbl`)
- [x] LogManager (`lm`)
- [x] MmNv (`mm:u` -- `MmRequestService`, unblocked Metroid Prime Remastered NVDEC)
- [x] Ovln (`ovln:rcv`)
- [x] Prepo (`prepo:a`/`a2`/`m`/`s`/`u`)
- [x] Psc (`psc:m`/`c`/`l`)
- [x] Ptm (`ts`, `psm`)
- [x] Sm (`sm:`)
- [x] Usb (`usb:hs`)
- [x] Wlan (`wlan:inf`)
- [ ] Unreached sysmodule-only services (`arp`, `hshl`, `ins`, `ngc`, `srepo`)

### Content / Filesystem
- [x] NCA format parsing (AES-XTS/CTR, BKTR, IVFC)
- [x] NSO/NRO/KIP/ELF format loading
- [x] Game encryption/decryption (`prod.keys`/`title.keys`/tickets)
- [x] RomFS + local save/SDMC filesystem emulation
- [x] Save data management (per-title isolated directories)
- [x] DLC content management (`.nsp` AddOnContent + `aoc:u` + composite RomFS)
- [x] Title update management (BKTR Base+Update layering, verified on 3/3 updates)
- [x] Mod support (LayeredFS + IPS / IPS32 ExeFS patching)
- [x] NSZ/NCZ native decompression (`NCZBLOCK` + solid Zstd -- exceeds C# Ryubing 1.4.8)
- [ ] XCI trimming tool (not yet added to GUI)

### UI (`src/gui.rs`, `iced` 0.14 + `src/window.rs`, `winit`)
- [x] Main window with game list (4-column Grid + List views, search, format/favorites filters)
- [x] Game icon display (decoded NACP JPEG cover art)
- [x] Multi-tab settings window (7 tabs: General, System, CPU, Graphics, Audio, Network, Logging)
- [x] Controller configuration UI (P1--P8, `gilrs` live gamepads, keyboard-as-P1, editable Pro bindings + reset)
- [x] DLC manager (per-title `.nsp` DLC add/remove)
- [x] Title update manager (per-title BKTR update `.nsp` selection)
- [x] Mod manager (per-title ExeFS IPS/IPS32 mod discovery & toggles + folder shortcut)
- [x] User profile management & system/firmware/keys diagnostics tab
- [x] Status bar (Keys/FW status, backend/resolution summary) & live window HUD (FPS, ms, backend, docked/handheld, volume, frames)
- [x] Navigation bar + quick launch / properties / cache purge
- [x] Hotkeys (`F8` screenshot, `F9` docked/handheld, `F10` mute, `F11` fullscreen)
- [x] Light/dark live theme switcher
- [ ] Optional secondary dialogs (Amiibo window, Cheat editor, Compatibility list, LDN lobby UI, XCI trimmer, About dialog, per-game override editor)

### Localization
- [x] All 20 languages (996 keys in `assets/locales/Root.json` + `ryujinx-locale-macros`: `ar_SA`, `de_DE`, `el_GR`, `en_US`, `es_ES`, `fr_FR`, `he_IL`, `it_IT`, `ja_JP`, `ko_KR`, `no_NO`, `pl_PL`, `pt_BR`, `ru_RU`, `sv_SE`, `th_TH`, `tr_TR`, `uk_UA`, `zh_CN`, `zh_TW`)

### Networking
- [x] LDN multiplayer (`ldn:*` UDP LAN discovery + TCP room protocol, 2-instance E2E verified)
- [x] BSD socket emulation (`bsd:u`, `bsd:s`, `bsdcfg` real host TCP/UDP sockets)
- [x] DNS resolution emulation (`sfdnsres` host DNS)
- [x] SSL/TLS emulation (`ssl`, `ssl:s` via `rustls`)
- [ ] LDN relay server / LdnMitm / UPnP NAT traversal UI

### Platform Support
- [x] Linux x86_64 (primary certified build & runtime platform)
- [x] Linux `.desktop` file + PNG icon + MIME type registration (`assets/packaging/linux/`)
- [x] Cross-platform compilation verified in M1.6 (Linux aarch64, macOS x86_64/aarch64, Windows x86_64)
- [ ] AppImage bundling, macOS `.app` bundle/universal/MoltenVK/signing, Windows shortcuts, auto-update (not built on Linux x86_64)

### Debugging / Developer Tools
- [x] GDB remote debugging (TCP RSP server in `ryujinx-hle::debugger`, loopback-tested)
- [x] Performance statistics HUD (live FPS, frametime ms, frame counter in `winit` title bar)
- [x] RenderDoc integration (`ryujinx-graphics-renderdoc`)
- [x] Shader debug CLI (`ryujinx-shader-tools`, `2.0 MB` fat-LTO binary)
- [ ] Discord Rich Presence (dependency listed, runtime hook deferred)

---

## 10. Risk Register

| Risk | Impact | Likelihood | Mitigation |
|------|--------|------------|------------|
| Cranelift insufficient for JIT codegen performance | High | Medium | Fallback: custom x86/ARM64 assembler using `dynasmrt`; benchmark early in Phase 2 |
| LibHac port complexity (crypto, NCA, proprietary formats) | High | High | Start early, prioritize most-used code paths; consider FFI to C# LibHac as interim |
| iced GUI feature gaps vs Avalonia (DataGrid, complex dialogs) | Medium | Medium | Evaluate in Phase 12; fallback: `egui` or custom widgets |
| sdl3 Rust crate instability (migration in progress) | Medium | Medium | Pin exact version; fallback to SDL2 crate if needed |
| Cross-platform memory management (mmap, VMA) | Medium | Low | Extensive platform testing in Phase 1; use `memmap2` + `region` crate |
| 46 HLE services -- sheer volume | High | High | Prioritize by game coverage (Fs, Hid, Vi, Audio, Nv first); stub others |
| Unicorn Rust bindings might lag | Low | Low | unicorn-engine crate is actively maintained; fallback: FFI direct |
| Performance regression vs C# JIT | Medium | Medium | Benchmark every phase; profile with `perf`, `flamegraph` |
| Kernel core (KScheduler/SVC/KPageTable) is large and was missing from the old plan; subtle scheduling/memory bugs block all boot | High | High | Now a first-class phase (P5) before HLE; heavy unit + property tests (scheduler fairness, page-table invariants); gate behind the SVC round-trip E2E (M5.9) before building on it |
| Boot path is a long dependency chain (crypto -> kernel -> IPC -> FS -> services); a defect anywhere stalls bring-up | High | Medium | Per-phase [E2E] gates validate each link on real `temp/` firmware before proceeding; headless boot log diffing |
| Coupled subsystems with circular wiring (e.g. Texture <-> TextureGroup; both stubbed the link) | Medium | Medium | Build the shared lifecycle/foundation first (documented critical paths); land primitives (e.g. `image/lru_list.rs`) ahead of consumers |
| Toolchain drift silently breaks the strict clippy gate (already happened: stable 1.92 -> 1.94.1) | Medium | High | Pin exact stable in `rust-toolchain.toml` (P20); weekly CI job surfaces drift as a gated PR, not a surprise |
| Firmware/keys are secret + legally sensitive | High | Low | `temp/` is gitignored; real-asset tests are env-gated and run only in the local/secure lane, never in public CI |

---

## 11. Convention and Style Guide

### Naming Conventions

| C# | Rust |
|----|------|
| `PascalCase` class/struct | `PascalCase` struct/enum |
| `PascalCase` method | `snake_case` function/method |
| `PascalCase` property | `snake_case` field |
| `IInterface` | `trait Interface` (no I prefix) |
| `_privateField` | `field` (private by default) |
| `namespace Ryujinx.X.Y` | `mod x::y` |
| `[Flags] enum` | `bitflags!` macro |
| `event EventHandler` | `Fn` closures or channels |
| `Task<T>` / async | `async fn -> Result<T, E>` |
| `Span<T>` / `Memory<T>` | `&[T]` / `Vec<T>` / `Bytes` |
| `IDisposable` | `Drop` trait |
| `null` | `Option<T>` |
| `try/catch` | `Result<T, E>` + `?` operator |

### Module Organization

- One file per major type (struct/enum/trait with significant implementation)
- `mod.rs` pattern for directories
- `pub(crate)` for crate-internal visibility (not `pub`)
- `#[cfg(test)] mod tests` at bottom of each file
- Integration tests in `tests/` directory of each crate

### Error Handling

- Library crates: `thiserror` for custom error types
- Binary crate: `anyhow` for error propagation
- Never `unwrap()` or `expect()` in library code -- always propagate
- `panic!` only for genuinely unrecoverable logic errors (with comment)

### Documentation

- Every public item must have a doc comment (`///`)
- Module-level docs (`//!`) for each module
- Code examples in doc comments where practical
- `#![deny(missing_docs)]` enforced

---

## 12. Build and CI Configuration

### Supported Targets

```
x86_64-unknown-linux-gnu
x86_64-pc-windows-msvc
x86_64-apple-darwin
aarch64-unknown-linux-gnu
aarch64-pc-windows-msvc
aarch64-apple-darwin
```

### CI Pipeline Steps

1. **Format Check**: `cargo fmt --all -- --check`
2. **Lint**: `cargo clippy --all-targets --all-features -- -D warnings`
3. **Build (Debug)**: `cargo build --all-targets`
4. **Build (Release)**: `cargo build --release`
5. **Test**: `cargo nextest run --all`
6. **Coverage**: `cargo llvm-cov --all-features --lcov --output-path lcov.info`
7. **Coverage Gate**: Fail if coverage < 90%
8. **Doc Build**: `cargo doc --no-deps --all-features`
9. **Security Audit**: `cargo audit`
10. **Dependency Check**: `cargo deny check`
11. **Unsafe Audit**: `cargo geiger --all-features`

### Release Build

```bash
cargo build --release --target <target>
```

With profile settings:
- LTO: fat
- Codegen units: 1
- Strip: symbols
- Panic: abort

---

## 13. Distribution and Packaging

### Linux
- AppImage via `appimagetool`
- `.desktop` file for desktop integration
- MIME type definitions for game file associations
- Shell launcher script
- Targets: x86_64, aarch64

### macOS
- `.app` bundle
- Universal binary (x86_64 + aarch64) via `lipo`
- Entitlements for sandbox/permissions
- MoltenVK bundled for Vulkan support
- Code signing
- Targets: x86_64, aarch64, universal

### Windows
- Standalone executable
- ALsoft audio configuration bundled
- Shortcut creation support
- Targets: x86_64, aarch64

---

## 14. Localization System

### Architecture
- JSON-based translation files (same format as original)
- Proc macro for compile-time locale key validation
- Runtime locale loading via `LocaleManager`
- Fallback: en_US if translation missing

### Languages (20)
1. ar_SA (Arabic)
2. de_DE (German)
3. el_GR (Greek)
4. en_US (English)
5. es_ES (Spanish)
6. fr_FR (French)
7. he_IL (Hebrew)
8. it_IT (Italian)
9. ja_JP (Japanese)
10. ko_KR (Korean)
11. no_NO (Norwegian)
12. pl_PL (Polish)
13. pt_BR (Portuguese - Brazil)
14. ru_RU (Russian)
15. sv_SE (Swedish)
16. th_TH (Thai)
17. tr_TR (Turkish)
18. uk_UA (Ukrainian)
19. zh_CN (Simplified Chinese)
20. zh_TW (Traditional Chinese - Taiwan)

---

## 15. Addendum: Cross-Verification Gap Fixes

The following items were identified during cross-verification against the live
C# codebase and are hereby incorporated into the plan.

### 15.1 CemuHook Motion Control Protocol (Input)
**Location in C#**: `src/Ryujinx.Input/Motion/CemuHook/Client.cs`

The input system supports UDP-based CemuHook protocol for receiving motion data
from external devices (e.g., phone gyroscope). This is a separate input backend
in addition to SDL3/gilrs built-in motion.

**Action**: Add to Phase 10 (M10.5) as a CemuHook UDP client implementation.
Custom implementation (simple UDP protocol) -- no external crate needed beyond
`tokio::net::UdpSocket`.

### 15.2 NpadManager Orchestration Layer (Input)
**Location in C#**: `src/Ryujinx.Input/HLE/InputManager.cs`, NpadManager

Central orchestrator bridging physical input (SDL3/gilrs/keyboard) to HLE HID
services. Handles player assignment, input state polling, motion integration.

**Action**: Add to Phase 10 (M10.1) -- `NpadManager` is the core of ryujinx-input.

### 15.3 Play Report / Compatibility Analysis System
**Location in C#**: `src/Ryujinx/Systems/PlayReport/`

Engine for analyzing game performance and compatibility:
- `Analyzer.cs` -- performance metric analysis
- `Specs.cs` -- compatibility specifications
- `MatchedValues.cs` / `Value.cs` -- data matching

**Action**: Add new milestone M12.21: Port PlayReport analysis subsystem.

### 15.4 Application Library and Catalog System
**Location in C#**: `src/Ryujinx/Systems/AppLibrary/`

Backend game library management that populates the UI game list:
- `ApplicationLibrary.cs` -- game discovery and catalog
- `ApplicationMetadata.cs` -- metadata storage
- `ApplicationData.cs` -- runtime game data

**Action**: Add new milestone M12.0 (before UI elements): Port application
library backend system.

### 15.5 Rebooter System
**Location in C#**: `src/Ryujinx/Systems/Rebooter.cs`

Allows reboot with different game while preserving application state.

**Action**: Add to Phase 14 (M14.8): Rebooter system for game-to-game transitions.

### 15.6 Profiled Translation Cache (PTC) -- Expanded
**Location in C#**: References throughout CPU layer

Disk-based JIT translation cache with:
- Profile-guided optimization
- Version tracking (InternalVersion)
- Cache invalidation strategy
- DiskCacheLoadState management

**Action**: Already mentioned in Feature Checklist as "Translation cache" --
expand Phase 2 (M2.7) to include disk-backed PTC with versioning and profiling.

### 15.7 Complete Applet System (7 Applets)
**Location in C#**: `src/Ryujinx.HLE/HOS/Applets/`

All applet types:
1. Browser -- web content display
2. Cabinet -- Amiibo management
3. Controller -- controller configuration
4. Dummy -- stub applet for unimplemented
5. Error -- error display
6. PlayerSelect -- user/profile selection
7. SoftwareKeyboard -- text input (with custom renderer, themes, embedded images)

Plus: AppletManager lifecycle, AppletStorage inter-applet communication,
CommonArguments protocol.

**Action**: Expand Phase 8 (M8.12) to enumerate all 7 applets and the
AppletManager/AppletStorage system.

### 15.8 Mod Loader System -- Expanded
**Location in C#**: `src/Ryujinx.HLE/Loaders/Mods/`

Detailed mod loading architecture:
- IPS patching (`IPSPatcher.cs`)
- IPSwitch patching (`IPSwitchPatcher.cs`)
- Memory patching (`MemPatch.cs`)
- Dual paths: custom mods dir + SD card Atmosphere mods
- Cheat system integration (LoadCheats)
- Mod metadata management

**Action**: Expand Phase 7 (M7.3) to include complete mod loader architecture.

### 15.9 VirtualFileSystem Abstraction
**Location in C#**: `src/Ryujinx.HLE/FileSystem/`

Central file system abstraction managing:
- Game content redirection
- Mod loader integration
- Save data paths
- Title update and DLC mounting
- SD card emulation

**Action**: Add as primary component of Phase 7 (M7.2 revised): Port
VirtualFileSystem as the core abstraction.

### 15.10 Source Generator -- Complete List (4 Generators)

1. `IpcServiceGenerator` (HLE.Generators) -- IPC service boilerplate
2. `HipcGenerator` (Horizon.Generators) -- HIPC command handling
3. `SyscallGenerator` (Horizon.Kernel.Generators) -- syscall dispatch
4. `LocaleGenerator` (UI.LocaleGenerator) -- locale key generation

**Action**: Update Phase 11 to show all 4 proc macro crates.

### 15.11 GDB Stub -- Expanded Implementation
**Location in C#**: `src/Ryujinx.HLE/Debugger/Gdb/`

Detailed GDB remote stub:
- Signal mapping (`GdbSignal.cs`)
- Complex message handler with packet framing
- Remote commands (`Rcmd`)
- Breakpoint/watchpoint management
- Register information XML definitions (embedded resources)
- Thread state inspection

**Action**: Expand Phase 8 (M8.13) with detailed GDB stub components.

### 15.12 Headless Mode Support
**Location in C#**: `Program.cs` (`--no-gui` flag)

The emulator can operate without GUI for testing and headless environments.

**Action**: Add to Phase 14 (M14.9): Headless mode (CLI-only operation
without GUI framework).

### 15.13 Configuration Migration System
**Location in C#**: `src/Ryujinx/Systems/Configuration/ConfigurationState.Migration.cs`

Versioned configuration migration for backward compatibility across releases.

**Action**: Add to Phase 1 (M1.1) as part of configuration system.

### 15.14 Diagnostics System
**Location in C#**: `src/Ryujinx.HLE/HOS/Diagnostics/`

System diagnostics subsystem for debugging emulation issues.

**Action**: Add to Phase 9 (M9.8) alongside kernel service tests.

### 15.15 Keyboard Hotkey System -- Expanded

Hotkey configuration and runtime handling:
- `KeyboardHotkeys.cs` -- binding configuration
- `KeyboardHotkeyState.cs` -- runtime state
- Actions: Screenshot, Mute, Fullscreen, ShowUI, Pause, ToggleVSync,
  ResolutionUp, ResolutionDown, VolumeUp, VolumeDown

**Action**: Already in Phase 12 (M12.18) -- ensure all hotkey actions are
enumerated during implementation.

---

## 16. Certified Benchmarks & Compatibility Report (2026-12-13)

Measured on Ubuntu 26.04.1 LTS x86_64 (Intel Core i7-10510U 4C/8T, 31 GiB RAM, Vulkan GPU)
head-to-head against latest MIT C# **Ryubing Canary 1.4.8** (commit `cefc4b47`, .NET 10.0.10,
Switch Firmware 22.1.0). All windowed game runs measured through identical hardware
`VK_LAYER_MESA_overlay` (`vkQueuePresentKHR`) and `/proc/<pid>/status` `VmHWM` with identical
settings (`docked = true`, `res_scale = 1`, `vsync_mode = Unbounded`, `audio = Dummy`, isolated
data dirs).

### 16.1 Binary Footprint & Quality Gates

| Metric | Rust (`ryujinx-rust`, fat-LTO) | C# Ryubing Canary 1.4.8 | Delta |
|--------|-------------------------------|-------------------------|-------|
| Main binary / publish dir | **35 MB** standalone | 76 MB binary / 97 MB publish dir | **2.17x / 2.77x smaller** |
| Shader tools binary / dir | **2.0 MB** standalone | 5.2 MB publish dir | **2.60x smaller** |
| Workspace tests | **3,394 passed / 0 failed** (12 env-gated ignored) | -- | 100% pass |
| Clippy (`--workspace --all-targets` + `cpu-shadow`) | **0 warnings / 0 errors** | -- | Strict deny clean |
| Rustdoc (`--workspace --no-deps`) | **0 warnings / 0 errors** | -- | 100% documented |

### 16.2 Full 59-ROM Compatibility Matrix (Firmware 22.1.0)

| Suite | Rust `ryujinx` | C# Ryubing Canary 1.4.8 | Notes |
|-------|---------------|-------------------------|-------|
| Valid base ROMs (57) | **57 / 57 (100.0% PASS)** | 54 / 57 (94.7% PASS) | Rust 0 crashes/panics/faults/breaks |
| BKTR Base+Update ROMs (3) | **3 / 3 (100.0% PASS)** | -- | Real Base+Update layering verified |
| Disk-corrupt dumps (2) | 0 / 2 (expected fail) | 0 / 2 (expected fail) | Verified corrupt via `LibHac.dll`: `Unicorn Overlord.nsp` (all-zero), `Super Mario RPG.nsp` (IVFC hash mismatch) |

3 valid ROMs where Rust PASSES and C# Ryubing Canary 1.4.8 FAILS:
1. `hbmenu.nro`: C# `SIGABRT` (`NotImplementedException: TsManager CMIF command ID: 7`, 3,608 MB RSS); Rust runs 170--185 FPS at 234 MB RSS.
2. `Ori and the Will of the Wisps.nsz`: C# rejects `.nsz` (`not supported`); Rust loads/runs natively.
3. `Super Smash Bros Ultimate [01006A800016E000][v0].nsp`: C# `SIGABRT` (`2002-4604` integrity failure); Rust runs cleanly.

### 16.3 Full 20,732-Shader (67-Title) Retail Corpus (Single-Process, Idle CPU)

| Target | Rust fat-LTO (`ryujinx-shader-tools`) | C# Ryubing 1.4.8 (.NET 10 Release) | Rust Advantage |
|--------|---------------------------------------|------------------------------------|----------------|
| **SPIR-V (Vulkan)** | **20,732 / 20,732 (100.00%, 0 fail)** in **26.90 s** (**770.7 sh/s**), **17.8 MB RSS** | 20,572 / 20,732 (99.23%, 160 fail) in 27.45 s (755.3 sh/s), 93.4 MB RSS | **+160 shaders, faster, 5.24x less RAM** |
| **GLSL (OpenGL)** | **20,732 / 20,732 (100.00%, 0 fail)** in **22.19 s** (**934.3 sh/s**), **13.8 MB RSS** | 20,708 / 20,732 (99.88%, 24 fail) in 22.60 s (917.3 sh/s), 89.6 MB RSS | **+24 shaders, faster, 6.47x less RAM** |

### 16.4 6-Title Real Hardware Vulkan Benchmark (Warm 20s, `VK_LAYER_MESA_overlay`)

| Title | Rust Boot F1 | C# Boot F1 | Rust Frames (Peak / Steady FPS) | C# Frames (Peak / Steady FPS) | Rust Peak RSS | C# Peak RSS | Crash |
|-------|-------------|-----------|---------------------------------|-------------------------------|--------------|------------|-------|
| `hbmenu.nro` | **0.96 s** | CRASH | **3,188** (185.3 / 170.7) | 0 (CRASH) | **234.5 MB** | 3,598.2 MB | Rust: 0 / C#: **SIGABRT** |
| `Red Dead Redemption` | **3.67 s** | 12.98 s | **3,004** (204.7 / 184.1) | 223 (36.0 / 30.0) | **2,759.9 MB** | 5,217.1 MB | 0 / 0 |
| `DKC: Tropical Freeze` | **3.53 s** | 11.92 s | **318** (83.6 / 25.7; cold 721 @ 76.3) | 197 (60.6 / 54.0) | **1,590.2 MB** | 4,419.4 MB | 0 / 0 |
| `Metroid Prime Remastered` | **1.61 s** | 13.33 s | **577** (87.6 / 27.1 in 30fps H.264 intro) | 352 (65.0 / 56.1 still loading) | **1,231.9 MB** | 4,330.8 MB | 0 / 0 |
| `Xenoblade Chronicles X` | **3.47 s** | 13.83 s | **126** (23.1--27.1 / 7.9) | 34 (CRASH) | 2,248.7 MB | 976.3 MB (crash) | Rust: 0 / C#: **SIGABRT** |
| `Pokemon Let's Go, Pikachu!` | **2.82 s** | 16.44 s | **944** (61.1 / 57.4) | 101 (30.2 / 30.0) | **1,886.1 MB** | 4,876.5 MB | 0 / 0 |

### 16.5 Criterion Fat-LTO Microbenchmarks (`cargo bench`)

- `cpu_jit/decode_a64_alu_block` (5 A64 instructions): **181.2 ns**
- `cpu_jit/translate_a64_alu_block` (decode + IR + Cranelift): **64.1 us**
- `cpu_jit/execute_a64_alu_block` (native x86_64 execution): **3.69 ns** (~271M blocks/sec)
- `shader_compile/maxwell_compute_to_glsl`: **6.87 us** (~145.6k shaders/sec)
- `shader_compile/maxwell_compute_to_spirv`: **10.40 us** (~96.2k shaders/sec)

---

## Approval

- [x] **Planning document reviewed and verified against live codebase (2026-12-13)**
- [x] **Technology stack verified and locked in `Cargo.toml` / `Cargo.lock`**
- [x] **Milestones M0--M20 audited honestly against real builds, tests, and benchmarks**
- [x] **Production release certified vs C# Ryubing Canary 1.4.8**

---

*This document will be updated as decisions are made and milestones are completed.
All progress will be tracked in CHANGELOG.md.*
