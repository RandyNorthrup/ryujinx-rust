# ryujinx-rust Architecture & Roadmap

## Overview

**ryujinx-rust** is a modular, 31-crate Rust workspace implementing the Nintendo Switch (Tegra X1 + Horizon OS) hardware and software stack. Every subsystem maps cleanly to an independent Cargo crate with explicit trait boundaries and strict static lints (`#![deny(warnings)]`, `clippy::pedantic`, `clippy::nursery`, `missing_docs`).

## Workspace Architecture

```mermaid
flowchart TD
    UI["ryujinx-rust binary (src/main.rs)\nCLI, iced 0.14 GUI, winit Window, Config"]
    HLE["ryujinx-hle\nBoot, Program Loader, SysmoduleExecutor, IPC Bridge, GPU Executor"]
    HORIZON["ryujinx-horizon & ryujinx-horizon-common\n115+ HOS Services (am, vi, hid, nvdrv, fsp-srv, audren, bsd, ssl, ldn), Applets"]
    KERNEL["ryujinx-kernel\nKProcess, KThread, KPageTable, KTimeManager, 74 SVCs"]
    CPU["ryujinx-cpu & armeilleure\nAArch64/AArch32 Decoder, IR, Tier-0 Fastalloc & Tier-1 Optimizing Cranelift JIT, PPTC"]
    MEM["ryujinx-memory\nGuest Virtual Address Space & Host-Mapped Views"]
    GPU["ryujinx-graphics-gpu & device/host1x/nvdec/vic/video\nGPFIFO, Maxwell 3D/2D/Compute/DMA/I2M, MME, Texture & Buffer Managers"]
    SHADER["ryujinx-graphics-shader & spv-generator & texture\nMaxwell-to-SPIR-V/GLSL Compiler, ASTC/BCn/Block-Linear Swizzling"]
    GAL["ryujinx-graphics-gal\nBackend-Agnostic Graphics Abstraction Layer"]
    VK["ryujinx-graphics-vulkan (ash + gpu-allocator)\nBatched CB Pool, GPL/EDS1/EDS2, Inline Descriptor Cache"]
    GL["ryujinx-graphics-opengl (gl + glutin)"]
    HAC["ryujinx-libhac\nNSP, XCI, NSO, NRO, NCA, PFS0, BKTR, NSZ/NCZ, KeySet"]
    AUDIO["ryujinx-audio (cpal + opus)\nAudioRenderer DSP, AudioOut, AudioIn, HwOpus"]
    INPUT["ryujinx-input (gilrs + Cemuhook DSU)\nP1-P8 Gamepads, Keyboard, Motion, Rumble"]

    UI --> HLE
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
| **Application & UI** | `ryujinx` (`src/`) | CLI argument parsing, `iced` 0.14 desktop launcher, 20-locale i18n, game library scanner, `winit` display loop, config & per-game overrides |
| **Core & Memory** | `ryujinx-common`, `ryujinx-memory` | Shared configuration, high-resolution timers, performance counters, guest virtual address spaces |
| **CPU & JIT** | `armeilleure`, `ryujinx-cpu` | Full AArch64 + AArch32 decoding, SSA IR lowering, Tier-0 (`single_pass` Fastalloc) & Tier-1 (`speed` optimizing) Cranelift JIT, lock-free `FastJitTable`, `RYUPPTC5` persistent disk cache |
| **Kernel & Horizon OS** | `ryujinx-kernel`, `ryujinx-horizon-common`, `ryujinx-horizon`, `ryujinx-hle` | Preemptive 1:1 host-thread guest scheduler, 74 SVCs, CMIF/TIPC IPC server manager, 115+ registered HOS services, HLE library applets, Atmosphere IPS/IPS32/LayeredFS/cheat support |
| **Content & Crypto** | `ryujinx-libhac` | Parsing & decryption of Switch container formats (`.nsp`, `.xci`, `.nsz`, `.ncz`, `.nro`, `.nso`, `.nca`, BKTR updates, DLC, firmware archives) |
| **Graphics Engine & Shaders** | `ryujinx-graphics-gal`, `ryujinx-graphics-gpu`, `ryujinx-graphics-device`, `ryujinx-graphics-shader`, `ryujinx-graphics-texture`, `spv-generator` | Tegra X1 GPFIFO/Maxwell 3D/2D/Compute/DMA engines, Maxwell-to-SPIR-V & GLSL compiler (20,732/20,732 retail shader corpus verified), texture swizzling & ASTC/BCn decoding |
| **Graphics Backends & Media** | `ryujinx-graphics-vulkan`, `ryujinx-graphics-opengl`, `ryujinx-graphics-renderdoc`, `ryujinx-graphics-host1x`, `ryujinx-graphics-nvdec`, `ryujinx-graphics-vic`, `ryujinx-graphics-video` | Vulkan (`ash` + `gpu-allocator` + GPL/EDS1/EDS2 + per-range buffer hazard coalescing), OpenGL fallback, FFmpeg NVDEC H.264/VP8/VP9 hardware/software decode, VIC compositor |
| **Audio & Input** | `ryujinx-audio`, `ryujinx-input`, `ryujinx-sdl3-common` | `cpal` audio backend, Opus DSP, `gilrs` P1–P8 gamepad driver, keyboard mapping, Cemuhook/DSU motion input |
| **Tooling & Proc Macros** | `ryujinx-shader-tools`, `ryujinx-*-macros` | Standalone Maxwell shader corpus compiler CLI; compile-time IPC service/SVC/locale macro generators |

## External Interfaces

1. **Command-Line Interface (`ryujinx-rust`)**: Stable CLI flags documented via `ryujinx-rust --help` (`--backend`, `--vsync-mode`, `--res-scale`, `--headless`, `--root-data-dir`, `--keys-dir`, `--firmware-dir`, `--update`, `--dlc`, `--list-games`).
2. **Configuration & Data Directory**: JSON `Config.json` + per-title overrides, save-data directories, PPTC/shader caches, and mods rooted under the configured data directory (`~/.config/Ryujinx` on Linux/macOS, `%APPDATA%\Ryujinx` on Windows).
3. **Host OS Boundaries**: Vulkan / OpenGL GPU drivers, `cpal` audio devices, `gilrs` HID controllers, optional BSD sockets / `rustls` TLS networking, and user-provided local ROM/key/firmware files.
4. **Rust Crate APIs**: Generated and checked in CI via `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`.

## Roadmap

Detailed phase history and engineering milestones live in [`PLANNING.md`](PLANNING.md) and [`CHANGELOG.md`](CHANGELOG.md). Current and upcoming milestones:

- **v0.1.0 (Current Release)**: Full AArch64/AArch32 tiered Cranelift JIT, Vulkan + OpenGL backends, 100% retail shader corpus pass (20,732/20,732), 6-emulator benchmark leadership across all measured categories, GitHub CI/CodeQL/Scorecard/Dependabot/cargo-deny automation, and OpenSSF Best Practices compliance.
- **v0.2.0 (Planned)**: Expanded Vulkan async shader/pipeline pre-warming, macOS MoltenVK parity, expanded automated game-regression coverage across 100+ retail titles, and additional community-requested UI ergonomics (per-game cheat/mod profiles, controller mapping presets).
- **v0.3.0 (Planned)**: Enhanced multiplayer LAN/LDN diagnostics, hardware-accelerated NVDEC paths on Windows/Linux, and deterministic replay/fuzzing harness for Horizon IPC and GPU pushbuffers.
