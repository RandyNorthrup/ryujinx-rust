# ryujinx-rust

An idiomatic, full-stack Rust port of the [Ryujinx](https://github.com/Ryubing/Stable-Releases) Nintendo Switch emulator (31 workspace crates + root binary, ~1,020 `.rs` files).

## Highlights

- **CPU JIT (`armeilleure`)**: Full AArch64 + AArch32 decoder, IR, Tier-0/Tier-1 optimizing Cranelift backend, lock-free `FastJitTable`, and PPTC disk cache.
- **Graphics (`ryujinx-graphics-*`)**: Maxwell 3D/2D/Compute/DMA/I2M engines, real **Vulkan** (`ash` + `gpu-allocator`) and **OpenGL** (`gl` + `glutin`) backends, Host1x, NVDEC (FFmpeg H.264/VP8/VP9), VIC, texture swizzling/ASTC/BCn decoders, and Maxwell-to-SPIR-V/GLSL shader compiler (**20,732 / 20,732 retail shaders, 100.00% pass**).
- **Horizon OS & Kernel (`ryujinx-kernel`, `ryujinx-horizon`, `ryujinx-hle`)**: Preemptive 1-host-thread-per-guest-thread execution, `KPageTable`/`KTimeManager`/SVCs, 115 registered HOS service ports, 7 HLE library applets, native `.nsp`, `.xci`, `.nro`, `.nsz`/`.ncz`, BKTR updates, DLC, and IPS/LayeredFS mods.
- **Audio, Input & Networking**: `cpal` audio + `opus` (`hwopus`) DSP/renderer, `gilrs` P1--P8 gamepads + keyboard mapping, real host BSD sockets, `rustls` TLS, and LAN LDN multiplayer.
- **GUI & Localization**: Production `iced` 0.14 launcher (Grid/List views, NACP cover art, 7-tab settings, P1--P8 controller config, Update/DLC/Mod manager, live themes) + `winit` Vulkan/OpenGL game window, all 20 Ryujinx locales (996 keys).

## Certified Compatibility & Benchmarks

Measured head-to-head against MIT C# **Ryubing Canary 1.4.8** (commit `cefc4b47`, .NET 10.0.10, Switch Firmware 22.1.0, Unbounded VSync on both):

- **ROM Compatibility (59-ROM matrix)**: **57 / 57 valid base ROMs PASS (100.0%)** + **3 / 3 BKTR updates** (vs C# 54 / 57, 94.7%; 2 disk-corrupt dumps confirmed via `LibHac.dll` on both).
- **Retail Shader Corpus (20,732 shaders across 67 titles)**:
  - SPIR-V: **100.00%** in **26.90 s** (**17.8 MB** RSS) vs C# 99.23% in 27.45 s (93.4 MB RSS).
  - GLSL: **100.00%** in **22.19 s** (**13.8 MB** RSS) vs C# 99.88% in 22.60 s (89.6 MB RSS).
- **6-Title Real Hardware Vulkan Benchmark (warm 20 s)**: Faster boot-to-first-frame (**3.4x--8.3x**), higher frame throughput (**1.6x--13.5x**; 0 crashes vs 2 C# `SIGABRT` crashes), and lower peak RAM (**1.9x--15.3x less RSS**) on 6 / 6 titles.
- **Binary Size (fat-LTO stripped)**: `ryujinx` **35 MB** (vs C# 76 MB bin / 97 MB publish dir); `ryujinx-shader-tools` **2.0 MB**.

Full methodology, raw numbers, and verification tables are documented in [PLANNING.md](PLANNING.md) (Section 16), [FAITHFULNESS_AUDIT.md](FAITHFULNESS_AUDIT.md), and [ACCOMMODATIONS.md](ACCOMMODATIONS.md).

## Building

### Prerequisites (Ubuntu / Debian)

```bash
sudo apt-get update
sudo apt-get install -y \
  pkg-config cmake clang libclang-dev \
  libasound2-dev libopus-dev libzstd-dev libudev-dev \
  libgtk-3-dev libxkbcommon-dev \
  libavcodec-dev libavformat-dev libavutil-dev libswscale-dev \
  libavfilter-dev libavdevice-dev libswresample-dev
```

### Build & Test

```bash
# Optimized release binaries (fat LTO, stripped)
cargo build --release -p ryujinx -p ryujinx-shader-tools

# Full workspace test suite (3,394 unit + integration tests)
cargo test --workspace

# Strict lint & docs verification
cargo fmt --all --check
cargo clippy --workspace --all-targets
cargo doc --workspace --no-deps
```

## Usage

```bash
# Launch the iced GUI
./target/release/ryujinx

# Boot a title directly (Vulkan / OpenGL window)
./target/release/ryujinx /path/to/game.nsp

# Headless / automated verification run
./target/release/ryujinx --headless --exec-cap-ms 15000 /path/to/game.nsp

# Standalone Maxwell shader compiler CLI
./target/release/ryujinx-shader-tools --help
```

Place your legally dumped `prod.keys`, `title.keys`, and Switch firmware in the configured data directory (`~/.config/Ryujinx` or via GUI Settings).

## Legal

This repository contains **zero** copyrighted Nintendo code, firmware, cryptographic keys, or game files. Users must provide legally dumped system keys, firmware, and software from their own Nintendo Switch hardware.

Licensed under the [MIT License](LICENSE).
