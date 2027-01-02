# SwitchEmu Architecture & Roadmap

## Overview

**SwitchEmu** is a modular, **31-crate** Rust workspace (the root application crate plus 30 library/tooling crates under `crates/`, Rust Edition 2024, MSRV `1.85`) implementing the **Nintendo Switch (`NX` / Tegra X1 + Horizon OS)** and **Nintendo Switch 2 (`Ounce` / Tegra T239 + Ampere GPU)** hardware and software stack, paired with the edge-hosted compatibility portal (`web/compat-portal/`, deployed at `https://compat.switchemu.dev`) and landing site (`web/main-site/`, deployed at `https://switchemu.dev`). Every crate exposes explicit trait boundaries and strict static lints (`#![deny(warnings)]`, `clippy::pedantic`, `clippy::nursery`, `missing_docs`; `ryujinx-graphics-texture` relaxes pedantic/nursery/missing_docs for low-level swizzle tables).

## Workspace Architecture

```mermaid
flowchart TD
    UI["switchemu binary (src/main.rs)\nCLI, iced 0.14 Desktop GUI, Switch 2 Big Picture Mode, winit Window, Crash/Compat Reporters"]
    PORTAL["Compatibility Portal (web/compat-portal)\nCloudflare Workers + D1 • compat.switchemu.dev"]
    HLE["ryujinx-hle\nBoot, Program Loader, SysmoduleExecutor, IPC Bridge, GSV Video, Cheats, GPU Executor"]
    HORIZON["ryujinx-horizon & ryujinx-horizon-common\n167 Registered HOS & Switch 2 Services (am, vi, gsv, switch2, hid, nvdrv, fsp-srv, audren, ssl, ldn), 7 Applets"]
    KERNEL["ryujinx-kernel\nKProcess, KThread, KPageTable, KTimeManager, SVCs"]
    CPU["ryujinx-cpu & armeilleure\nAArch64/AArch32 Decoder, IR, Tier-0 Fastalloc & Tier-1 Optimizing Cranelift JIT, RYUPPTC7"]
    MEM["ryujinx-memory\nGuest Virtual Address Space, Lock-Free Tracking & Host-Mapped Views"]
    GPU["ryujinx-graphics-gpu & device/host1x/nvdec/vic/video\nGPFIFO, Maxwell & Ampere 3D/2D/Compute/DMA/I2M, MME/MME2, Mesh Emulation, BDA, Sparse Textures"]
    SHADER["ryujinx-graphics-shader & spv-generator & texture\nMaxwell & Ampere SM_86 to SPIR-V/GLSL Compiler, HMMA Lowering, ASTC/BCn Swizzling"]
    GAL["ryujinx-graphics-gal\nBackend-Agnostic Batched Multithreaded Graphics Abstraction Layer"]
    VK["ryujinx-graphics-vulkan (ash + gpu-allocator)\nBatched CB Pool, GPL/EDS1/EDS2, VK_NV_viewport_array2, Persistent Descriptors, Frame-Based VRAM Eviction"]
    GL["ryujinx-graphics-opengl (gl + glutin)"]
    HAC["ryujinx-libhac\nNSP, XCI (bundled Patch CNMT), NUP (S2), ZBIC, NSO, NRO, NCA, PFS0, BKTR, NSZ/NCZ, KeySet"]
    AUDIO["ryujinx-audio (cpal + opus)\nAudioRenderer DSP, Soft-Knee Limiter, AudioOut, AudioIn, HwOpus"]
    INPUT["ryujinx-input (gilrs + Cemuhook DSU)\nP1-P8 Gamepads, Keyboard, 6-Axis Motion, Touch, Joy-Con 2 Optical Mouse"]

    UI --> HLE
    UI --> PORTAL
    HLE --> HORIZON
    HLE --> KERNEL
    HLE --> CPU
    HLE --> GPU
    HLE --> HAC
    HORIZON --> KERNEL
    HORIZON --> AUDIO
    HORIZON --> INPUT
    HORIZON --> GPU
    CPU --> MEM
    KERNEL --> MEM
    GPU --> SHADER
    GPU --> GAL
    GAL --> VK
    GAL --> GL
```

## Crate Layers & Responsibilities

| Layer | Crates | Responsibility |
| ----- | ------ | -------------- |
| **Application & UI** | `ryujinx` (`src/`) | CLI (`src/cli.rs`), `iced` 0.14 Desktop GUI (`src/gui.rs`), controller-first Switch 2 Big Picture Mode (`src/big_picture.rs`), 20-locale i18n (996 keys), `winit` display loop, per-game overrides, privacy-sanitized crash/compat reporters (`src/crash_report.rs`, `src/compat_report.rs`) |
| **Websites & Portal** | `web/compat-portal/`, `web/main-site/` | Cloudflare Workers + D1 TypeScript compatibility portal (`https://compat.switchemu.dev`, 25,394-title catalog, honest status tiers, per-refresh-rate benchmarks, diagnostic dumps, community reports) and main project site (`https://switchemu.dev`, reading live counts via Worker service binding) |
| **Core & Memory** | `ryujinx-common`, `ryujinx-memory` | Shared configuration, high-resolution timers, pure-Rust UTC clock (`utc_time.rs`), lock-free page tracking, guest virtual address spaces |
| **CPU & JIT** | `armeilleure`, `ryujinx-cpu` | Full AArch64 + AArch32/Thumb-2 decoding, SSA IR lowering, Tier-0 (`single_pass` Fastalloc) & Tier-1 (`speed` optimizing) Cranelift JIT, direct tail-call chaining, lock-free `FastJitTable`, `RYUPPTC7` persistent disk cache |
| **Kernel & Horizon OS** | `ryujinx-kernel`, `ryujinx-horizon-common`, `ryujinx-horizon`, `ryujinx-hle` | Preemptive 4-core (Switch 1) / 6-core (Switch 2) scheduler, SVCs, CMIF/TIPC IPC server manager, **167** registered HOS & Switch 2 (`switch2`, `gsv`) service ports, 7 HLE library applets, Atmosphere IPS/IPS32/LayeredFS/Switch 1 & 2 `dmnt:cht` cheats; single firmware + `prod.keys` covers both Switch 1 and Switch 2 via symmetric `0100...` ↔ `0400...` system-data lookup |
| **Content & Crypto** | `ryujinx-libhac` | Pure-Rust RustCrypto parsing & decryption of Switch 1 & Switch 2 formats (`.nsp`, `.xci` with bundled `Patch` CNMT auto-layering, `.nsz`/`.ncz`, `.nup`, `zbic`, `.nro`, `.nso`, `.nca`, BKTR updates, DLC, firmware archives) |
| **Graphics Engine & Shaders** | `ryujinx-graphics-gal`, `ryujinx-graphics-gpu`, `ryujinx-graphics-device`, `ryujinx-graphics-shader`, `ryujinx-graphics-texture`, `spv-generator` | Tegra X1 Maxwell & Tegra T239 Ampere (`SM_86`) 3D/2D/Compute/DMA engines, MME/MME2, compute Mesh/Task emulation, `HMMA` lowering, 64-bit BDA page tables, sparse virtual textures, non-contiguous multi-range VB/IB/UBO pools, SPIR-V & GLSL compiler (**47,793** Switch 1 & Switch 2 retail shaders verified), ASTC/BCn/block-linear texture engine |
| **Graphics Backends & Media** | `ryujinx-graphics-vulkan`, `ryujinx-graphics-opengl`, `ryujinx-graphics-renderdoc`, `ryujinx-graphics-host1x`, `ryujinx-graphics-nvdec`, `ryujinx-graphics-vic`, `ryujinx-graphics-video` | Vulkan (`ash`, `gpu-allocator`, GPL, EDS1/2, conditional rendering, `VK_NV_viewport_array2`, cross-frame persistent descriptors, presented-frame VRAM eviction, discrete host-cached buffers, deterministic cycle-breaking teardown), OpenGL 4.6 fallback, FFmpeg 8.1 NVDEC (H.264/VP8/VP9/HEVC/AV1), VIC compositor |
| **Audio & Input** | `ryujinx-audio`, `ryujinx-input`, `ryujinx-sdl3-common` | `cpal` audio backend with soft-knee limiter, WSOLA time-stretching, Opus DSP, `gilrs` P1–P8 gamepads, keyboard mapping, 6-axis Cemuhook/DSU motion, Joy-Con 2 Optical Mouse Mode (`F12`) |
| **Tooling & Proc Macros** | `ryujinx-shader-tools`, `ryujinx-*-macros` | Standalone Maxwell/Ampere shader corpus compiler CLI; compile-time IPC service/SVC/locale macro generators |

## External Interfaces

1. **Command-Line Interface (`switchemu`)**: CLI flags documented via `switchemu --help` (including `--backend`, `--vsync-mode`, `--resolution-scale`, `--native-4k`, `--auto-tune`, `--auto-target-fps`, `--big-picture`, `--headless`, `--root-data-dir`, `--keys`, `--firmware`, `--update`, `--dlc`, `--verify-rom`, `--import-save`, `--inspect-save`, `--import-cheats`, `--export-dump`, `--upload-dump`, `--list-games`).
2. **Configuration & Data Directory**: JSON `Config.json` + per-title overrides, save-data directories, PPTC/shader caches, crash dumps, and mods rooted under the configured data directory (`~/.config/SwitchEmu` on Linux/macOS, `%APPDATA%\SwitchEmu` on Windows).
3. **Host OS Boundaries**: Vulkan / OpenGL GPU drivers, `cpal` audio devices, `gilrs` HID controllers, optional BSD sockets / `rustls` TLS networking, optional user-triggered HTTPS report/dump uploads to `https://compat.switchemu.dev`, and user-provided local ROM/key/firmware files.
4. **Rust Crate APIs**: Generated and checked in CI via `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked`.

## Roadmap

Detailed historical port phases live in [`PLANNING.md`](../PLANNING.md) and release history lives in [`CHANGELOG.md`](../CHANGELOG.md):

- **v0.1.0 – v0.2.2 (Shipped)**: Full AArch64/AArch32 two-tier Cranelift JIT, Vulkan GPL/EDS1/2 + OpenGL backends, `20,732/20,732` retail shader corpus, live 3D in-game stress harness, atomic Linux + Windows CI releases, 3-provider mirrors, and OpenSSF Best Practices `#18269`.
- **v0.3.0 (Shipped)**: Full-stack Nintendo Switch 2 (`Ounce` / `.nup` / Ampere `SM_86` / MME2 / Mesh / `HMMA` / BDA / Sparse Textures), Switch 2 Big Picture Mode (`--big-picture`), live Compatibility Portal (`https://compat.switchemu.dev`), and Vulkan persistent descriptor cache overhaul (`115×` fewer allocations).
- **v0.4.0 (Shipped)**: End-to-end Native 4K (`3840×2160`) pipeline & Switch 2 `120 Hz` pacing, *Kirby Air Riders* track-loading & shader-cache memory overhaul, *Pokémon Legends: Z-A* multi-range VB/IB/UBO geometry fix, dual-GPU optimizations (`VK_NV_viewport_array2`, Linux `.nup` disk temp cache, discrete `vk_bset`, deterministic GPU teardown), zero-advisory dependency refresh (`utc_time.rs`), and SSH-signed releases.
- **v0.5.0 (Shipped)**: Hardware-aware `--auto-tune` / `--auto-target-fps`, per-refresh-rate (`30/60/120/144 Hz`) benchmark tables on `compat.switchemu.dev`, `RYUPPTC7` persistent JIT cache, AVX2 ASTC/BC7 acceleration, and `switchemu.dev` live project site.
- **v0.6.0 (Current Stable Release)**: Full SwitchEmu rebrand & direct-to-GUI launch, 4-platform releases (**Windows x86_64 Azure-signed**, **Linux x86_64**, **macOS arm64 & x86_64 via MoltenVK**), rolling Nightly pre-release channel, live boot loading splash screen, offline library shader pre-compiler (Issue #38), Wave 21.64–21.81d + Preview #4 GPU/Vulkan/JIT/audio/memory overhaul (including Ampere `BRX` & `REDUX` subgroup lowering, Kokiri Forest foliage bloom fix, `-2.15 GiB` OoT VRAM & `-1.47 GiB` MKW RAM reductions), OpenSSF Best Practices `#19156`, and automated GitHub ↔ Discord ↔ RSS 2.0 release/compatibility feeds.
- **Post-v0.6.0 (`main` & Rolling Nightly — In Progress)**: Closing remaining Phase 1 `>= 30 FPS` steady Native 4K floor targets (*Ocarina of Time S2*, *Orbitals*, *Mario Kart World* dense city — Issue #17) ahead of the Phase 2 4K 120 FPS push (Issue #18).
