<p align="center">
  <img src="assets/branding/banner.png" alt="SwitchEmu — Rust Nintendo Switch Emulator" width="100%" />
</p>

<p align="center">
  <strong>High-performance Nintendo Switch emulator written from the ground up in Rust.</strong><br/>
  ARMeilleure AArch64/AArch32 JIT • Maxwell GPU &amp; SPIR-V/GLSL Translator • Vulkan GPL &amp; OpenGL • Horizon OS • 31 Workspace Crates
</p>

<p align="center">
  <a href="https://github.com/RandyNorthrup/ryujinx-rust/stargazers"><img src="https://img.shields.io/github/stars/RandyNorthrup/ryujinx-rust?style=for-the-badge&logo=github&color=FF3B5C" alt="GitHub Stars" /></a>
  <a href="https://github.com/RandyNorthrup/ryujinx-rust/releases"><img src="https://img.shields.io/github/downloads/RandyNorthrup/ryujinx-rust/total?style=for-the-badge&logo=github&color=00D8FF" alt="Total Downloads" /></a>
  <a href="https://github.com/RandyNorthrup/ryujinx-rust/releases/latest"><img src="https://img.shields.io/github/v/release/RandyNorthrup/ryujinx-rust?style=for-the-badge&color=00D8FF" alt="Latest Release" /></a>
  <a href="https://github.com/RandyNorthrup/ryujinx-rust/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-1f6feb?style=for-the-badge" alt="MIT License" /></a>
  <a href="https://www.rust-lang.org/"><img src="https://img.shields.io/badge/Rust-1.89%2B-orange?style=for-the-badge&logo=rust" alt="Rust 1.89+" /></a>
</p>

<p align="center">
  <a href="https://github.com/RandyNorthrup/ryujinx-rust/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/RandyNorthrup/ryujinx-rust/ci.yml?style=flat-square&logo=githubactions&label=CI" alt="CI Status" /></a>
  <a href="https://github.com/RandyNorthrup/ryujinx-rust/actions/workflows/codeql.yml"><img src="https://img.shields.io/github/actions/workflow/status/RandyNorthrup/ryujinx-rust/codeql.yml?style=flat-square&logo=github&label=CodeQL" alt="CodeQL" /></a>
  <a href="https://securityscorecards.dev/viewer/?uri=github.com/RandyNorthrup/ryujinx-rust"><img src="https://api.scorecard.dev/projects/github.com/RandyNorthrup/ryujinx-rust/badge" alt="OpenSSF Scorecard" /></a>
  <a href="https://www.bestpractices.dev/projects/18269"><img src="https://www.bestpractices.dev/projects/18269/badge" alt="OpenSSF Best Practices" /></a>
  <a href="https://git.switchemu.dev/RandyNorthrup/ryujinx-rust"><img src="https://img.shields.io/badge/Self--Hosted_Mirror-git.switchemu.dev-FF3B5C?style=flat-square&logo=forgejo" alt="Forgejo Mirror" /></a>
</p>

<p align="center">
  <a href="https://switchemu.dev"><strong>Website</strong></a> •
  <a href="https://github.com/RandyNorthrup/ryujinx-rust/wiki"><strong>GitHub Wiki</strong></a> •
  <a href="https://git.switchemu.dev/RandyNorthrup/ryujinx-rust/wiki"><strong>Forgejo Wiki</strong></a> •
  <a href="https://github.com/RandyNorthrup/ryujinx-rust/releases"><strong>Downloads</strong></a> •
  <a href="docs/ARCHITECTURE.md"><strong>Architecture</strong></a> •
  <a href="SECURITY.md"><strong>Security</strong></a> •
  <a href="CONTRIBUTING.md"><strong>Contributing</strong></a>
</p>

---

## Screenshots

### Desktop Launcher (`iced` 0.14)

<table>
  <tr>
    <td width="33%" align="center">
      <img src="assets/screenshots/gui-library.png" alt="SwitchEmu Desktop Library" width="100%" /><br/>
      <sub><strong>Game Library</strong> — Real NACP box art, Grid/List views &amp; retro SE branding</sub>
    </td>
    <td width="33%" align="center">
      <img src="assets/screenshots/gui-settings.png" alt="SwitchEmu Graphics Settings" width="100%" /><br/>
      <sub><strong>7-Tab Settings</strong> — Vulkan GPL, 0.5×–8× scale, FSR/AA, VRAM &amp; 20 locales</sub>
    </td>
    <td width="33%" align="center">
      <img src="assets/screenshots/gui-about.png" alt="SwitchEmu Profiles, Amiibo and Cross-Emulator Sync" width="100%" /><br/>
      <sub><strong>Profiles, Amiibo &amp; Sync</strong> — Virtual NFC, external save migration &amp; About</sub>
    </td>
  </tr>
</table>

### Real Hardware Vulkan Live 3D Gameplay Renders (`v0.2.1`)

All screenshots below are captured directly inside the active live 3D in-game stress windows on **Intel Iris Xe (Vulkan 1.4.323, 1× Docked)** — **zero title-screen or menu captures**:

<table>
  <tr>
    <td width="25%" align="center">
      <img src="assets/screenshots/game-hades.jpg" alt="Hades — Live Tartarus Combat" width="100%" /><br/>
      <sub><strong>Hades</strong> — 60.00 FPS Sw (0.10 ms jit) • <strong>121.54 FPS</strong> Unb (2.03× HW)</sub>
    </td>
    <td width="25%" align="center">
      <img src="assets/screenshots/game-metroid.jpg" alt="Metroid Prime Remastered — First-Person Visor Combat" width="100%" /><br/>
      <sub><strong>Metroid Prime Remastered</strong> — 55.15 FPS Sw • <strong>83.63 FPS</strong> Unb (1.39× HW)</sub>
    </td>
    <td width="25%" align="center">
      <img src="assets/screenshots/game-odyssey.jpg" alt="Super Mario Odyssey — Cap Kingdom Live 3D" width="100%" /><br/>
      <sub><strong>Super Mario Odyssey</strong> — 56.00 FPS Sw • <strong>71.53 FPS</strong> Unb (1.19× HW)</sub>
    </td>
    <td width="25%" align="center">
      <img src="assets/screenshots/game-wonder.jpg" alt="Super Mario Bros. Wonder — Flower Kingdom Live" width="100%" /><br/>
      <sub><strong>Super Mario Bros. Wonder</strong> — 49.29 FPS Sw • <strong>70.12 FPS</strong> Unb (1.17× HW)</sub>
    </td>
  </tr>
  <tr>
    <td width="25%" align="center">
      <img src="assets/screenshots/game-smash.jpg" alt="Super Smash Bros. Ultimate — Live Combat" width="100%" /><br/>
      <sub><strong>Super Smash Bros. Ultimate</strong> — 48.51 FPS Sw • <strong>60.59 FPS</strong> Unb (1.01× HW)</sub>
    </td>
    <td width="25%" align="center">
      <img src="assets/screenshots/game-mk8d.jpg" alt="Mario Kart 8 Deluxe — Live 12-Kart Stadium Race" width="100%" /><br/>
      <sub><strong>Mario Kart 8 Deluxe</strong> — 52.30 FPS Sw • <strong>55.28 FPS</strong> Unb (AArch32)</sub>
    </td>
    <td width="25%" align="center">
      <img src="assets/screenshots/game-witcher3.jpg" alt="The Witcher 3 Complete — Live Velen Mounted Combat" width="100%" /><br/>
      <sub><strong>The Witcher 3 Complete</strong> — <strong>30.00 FPS</strong> Sw (1.25 ms jit) • <strong>36.69 FPS</strong> Unb (1.22× HW)</sub>
    </td>
    <td width="25%" align="center">
      <img src="assets/screenshots/game-botw.jpg" alt="Zelda: Breath of the Wild — Live Shrine of Resurrection" width="100%" /><br/>
      <sub><strong>Zelda: Breath of the Wild</strong> — 20.41 FPS Sw • <strong>22.62 FPS</strong> Unb (6.97 ms jit)</sub>
    </td>
  </tr>
</table>

---

## Key Features

- **CPU JIT (`armeilleure`)**: Full AArch64 + AArch32/Thumb decoders (including full ARM32/Thumb-2 VFP/NEON & `IT`-block exactness), SSA IR, two-tier Cranelift backend (compact Tier-0 for instant cold boot + optimizing Tier-1 background promotion), direct `CallConv::Tail` JIT-to-JIT chaining, lock-free `FastJitTable`, zero-cost default IEEE-754 FPCR sync, and ASLR-independent per-version **PPTC** disk caching (`RYUPPTC6`, merge-on-save & dirty skip).
- **Maxwell GPU & Shader Compiler (`ryujinx-graphics-*`)**: Maxwell 3D/2D/Compute/DMA/I2M engines with lock-free 3D register batching, monomorphized `GPFifoProcessor`, `O(log N)` zero-alloc interval lookups, 4-entry MRU buffer cache & sub-range UBO ring cache, and dual-scratch 16-byte GOB DMA streaming; **Vulkan** (`ash`, `VK_EXT_graphics_pipeline_library` parallel dual-stage fast-link, `VK_EXT_conditional_rendering` zero-stall occlusion predicates, `VK_KHR_push_descriptor`, `EDS1`/`EDS2`, per-submission `ResolvedBindings` with per-bucket mirror generations, lock-free `validated_live_gen` & `dyn_state_gen` fast-skip, batched VB/IB binds, persistently-mapped `StagingRing`, `gpu-allocator`, persistent `vulkan_pso.bin`) and **OpenGL 4.6** GAL backends, Host1x, NVDEC (FFmpeg H.264/VP8/VP9), hardware-accurate VIC, software ASTC/BCn decoders, and Maxwell-to-SPIR-V/GLSL compiler (**20,732 / 20,732 retail shaders, 100.00% pass**).
- **Horizon OS & Kernel (`ryujinx-kernel`, `ryujinx-horizon`, `ryujinx-hle`)**: Preemptive 4-core scheduler with Horizon-exact `IDEAL_CORE_DONT_CARE` affinity masks, handle-validated `KAddressArbiter` condvar/mutex arbitration, `KPageTable`/`KTimeManager`/SVCs, **115 registered HOS service ports** (up to Switch Firmware **23.6.0** & Keys **23.5.0+**), 7 HLE library applets, native `.nsp`, `.xci`, `.nsz`/`.ncz`, `.nro`, 2-level BucketTree BKTR/Sparse updates, DLC, Atmosphère ExeFS IPS / LayeredFS mods, and live `F2`-reloadable cheats/PCHTXT.
- **Audio, Input & Networking**: `cpal` native audio + WSOLA time-stretching + `libopus` (`hwopus`), `gilrs` P1–P8 gamepads + DSU/SDL3 motion + keyboard & mouse-panning (`F7`), OS CSPRNG (`rustls`/`ring`), `rustls` TLS 1.2/1.3, and LAN LDN multiplayer.
- **Desktop GUI & Controls (`iced` 0.14 + `winit`)**: Grid/List library with NACP cover art, 7-tab settings, per-title overrides, save ZIP backup & one-click external emulator migration (Ryujinx/Yuzu/Eden/Citron/Sudachi), Virtual Amiibo, all **20 locales (996 keys)**, and live Vulkan performance HUD (`F3`).

---

## Certified Benchmarks (`v0.2.1` — Strictly Live 3D In-Game Under Stress)

> **Zero Title-Screen Policy**: Every benchmark metric below is measured **strictly inside live 3D in-game gameplay under active scripted movement, combat, racing, and 360° camera stress** (`--bench-start-ms` / `--frametime-csv` / `tools/stress_scripts/`), excluding all boot, title screens, menus, loading screens, and intros. Every measurement window is backed by **3+ visually inspected in-window screenshots** confirming 100% live 3D gameplay with zero rendering artifacts.

**Test Hardware & Configuration**: Windows 11 · Intel Core i9-12900HK · 31.8 GiB RAM · **Intel Iris Xe Integrated GPU** (Vulkan 1.4.323, `GPL` + `EDS1` + `EDS2` + `VK_EXT_conditional_rendering`) · Firmware **23.6.0** / Keys **23.5.0** · **1× Docked (1080p)** · Warm PPTC & shader cache · Fat-LTO `v0.2.1` (`lto = "fat"`, `codegen-units = 1`) · **16 / 16 (100.0%)** clean exits (`rc = 0`, zero crashes, active HOS DSP audio).

### 8-Title Flagship Live 3D In-Game Certification (`v0.2.1`)

| Flagship Title (Live 3D Stress Scene) | Switch HW Target | Switch VSync FPS (P50 / P99 / Jitter) | Unbounded FPS (P50 / P99 / 1% Low / Jitter) | vs Switch HW | Peak RAM |
|---|---:|---:|---:|---:|---:|
| **Hades** *(v1.0.38290, Tartarus live combat)* | 60 Hz | **60.00 FPS** (`16.67` / `16.98` / **`0.10 ms`**) | **121.54 FPS** (`7.40` / `18.04 ms` / `55.44` / `2.95 ms`) | **2.03×** | 4,843 MB |
| **Metroid Prime Remastered** *(Frigate Orpheon 1st-person visor combat)* | 60 Hz | **55.15 FPS** (`16.67` / `24.14` / `39.29 ms`) | **83.63 FPS** (`11.10` / `19.98 ms` / `50.05` / **`3.15 ms`**) | **1.39×** | 4,886 MB |
| **The Witcher 3: Wild Hunt Complete** *(Velen mounted combat + 360° camera)* | 30 Hz | **30.00 FPS** (`33.33` / `37.35` / **`1.25 ms`**) | **36.69 FPS** (`26.96` / `35.87 ms` / `27.88` / **`3.58 ms`**) | **1.22×** | 7,143 MB |
| **Super Mario Odyssey** *(Cap Kingdom 3D exploration + jumps)* | 60 Hz | **56.00 FPS** (`16.68` / `25.68` / `15.32 ms`) | **71.53 FPS** (`12.70` / `25.35 ms` / `39.44` / `9.37 ms`) | **1.19×** | 5,430 MB |
| **Super Mario Bros. Wonder** *(Flower Kingdom active platforming)* | 60 Hz | **49.29 FPS** (`16.68` / `33.42` / `6.95 ms`) | **70.12 FPS** (`13.96` / `21.45 ms` / `46.61` / **`2.64 ms`**) | **1.17×** | 3,917 MB |
| **Super Smash Bros. Ultimate** *(v13.0.4 BKTR, Spirit Train / Living Room combat)* | 60 Hz | **48.51 FPS** (`16.67` / `125.86` / `27.10 ms`) | **60.59 FPS** (`11.72` / `118.72 ms` / `8.42` / `32.12 ms`) | **1.01×** | 4,545 MB |
| **Mario Kart 8 Deluxe** *(v3.0.1 BKTR AArch32, 12-kart Stadium race)* | 60 Hz | **52.30 FPS** (`17.56` / `28.41` / **`5.03 ms`**) | **55.28 FPS** (`17.92` / `29.00 ms` / `34.49` / `7.56 ms`) | 0.92× *(iGPU)* | 4,365 MB |
| **Zelda: Breath of the Wild** *(Shrine of Resurrection + 360° camera)* | 30 Hz | **20.41 FPS** (`50.00` / `60.63` / **`6.22 ms`**) | **22.62 FPS** (`43.77` / `58.50 ms` / `17.09` / `6.97 ms`) | 0.75× *(iGPU)* | 4,572 MB |

### Live In-Game Head-to-Head vs Ryubing Canary 1.4.8 (Visually Verified In-Window)

Measured sequentially on the identical i9-12900HK + Intel Iris Xe system (`1× Docked Vulkan`, warm cache, `Dummy` audio, `VK_LAYER_RYU_bench`, 3+ screenshots visually verified strictly inside each live gameplay window):

| Title (Live Gameplay Scene) | SwitchEmu `v0.2.1` | Ryubing Canary 1.4.8 | Key Advantage |
|---|---:|---:|---|
| **Hades** *(Switch VSync, Tartarus)* | **60.00 FPS** • `16.98 ms` P99 • **`0.10 ms` jit** • **4,843 MB** | 60.00 FPS • `18.35 ms` P99 • `0.94 ms` jit • 6,865 MB | **9.4× lower jitter, -2.0 GB RAM** |
| **Hades** *(Unbounded, Tartarus)* | **121.54 FPS** • **`7.40 ms` P50** • **5,003 MB** | 99.35 FPS • `9.78 ms` P50 • 7,074 MB | **+22.3% faster, -2.1 GB RAM** |
| **Super Smash Bros. Ultimate** *(Unbounded, live combat)* | **60.59 FPS** • **`25.09 ms` P95** • **`8.42` 1% low** | 55.78 FPS • `47.09 ms` P95 • `7.19` 1% low | **+8.6% faster, 1.88× tighter P95** |
| **Metroid Prime Remastered** *(Unbounded, 1st-person visor)* | **83.63 FPS** • **Spotless PBR Arm Cannon** • **4,954 MB** | 98.46 FPS • **Pitch-black Arm Cannon bug** • 6,917 MB | **Visual exactness + -2.0 GB RAM** |
| **Super Mario Bros. Wonder** *(Unbounded, Flower Kingdom)* | **70.12 FPS** • **`2.64 ms` jit** • **3,917 MB** | 80.23 FPS • `2.70 ms` jit • 6,633 MB | **Lower jitter, -2.7 GB (1.69× less) RAM** |
| **Mario Kart 8 Deluxe v3.0.1** *(Unbounded, 12-kart race)* | **55.28 FPS** • **Spotless 12-kart PBR** • **4,383 MB** | **CRASH** (`0xE0434352`: invalid mem `0x3000`, 2/2 runs) | **100% stable vs 2/2 crash** |
| **Zelda: Breath of the Wild** *(Unbounded, Shrine stress)* | **22.62 FPS** • **`6.97 ms` jit** • **4,709 MB** | **CRASH** (`0xE0434352`: `RequestDeferredByUser` warm; cold 7,873 MB / `24.67 ms` jit) | **100% stable, -3.2 GB RAM, 3.5× less jitter** |

- **Retail Shader Corpus (20,732 shaders across 67 titles)**: **20,732 / 20,732 (100.00%, 0 failed)** for both **SPIR-V (Vulkan)** and **GLSL (OpenGL)**.
- **Full Verified Library**: **84 / 84 (100.0%)** visually verified Switch titles (plus 15 newly staged titles queued for in-game stress expansion) with **0 open regressions**.

Full per-title methodology, frame-time breakdowns, and visual verification proofs are in the **[Compatibility & Benchmarks Wiki](https://github.com/RandyNorthrup/ryujinx-rust/wiki/Compatibility-and-Benchmarks)**.

---

## Quick Start

### 1. Download a Release

Download the latest release from [GitHub Releases](https://github.com/RandyNorthrup/ryujinx-rust/releases) or [Forgejo Releases](https://git.switchemu.dev/RandyNorthrup/ryujinx-rust/releases) and verify checksums + Sigstore provenance:

```bash
sha256sum -c SHA256SUMS.txt
gh attestation verify ryujinx-rust-linux-x86_64.tar.gz --owner RandyNorthrup
```

### 2. Build from Source

<details>
<summary><strong>Ubuntu / Debian Prerequisites</strong></summary>

```bash
sudo apt-get update
sudo apt-get install -y \
  pkg-config cmake clang libclang-dev \
  libasound2-dev libopus-dev libzstd-dev libudev-dev \
  libgtk-3-dev libxkbcommon-dev \
  libavcodec-dev libavformat-dev libavutil-dev libswscale-dev \
  libavfilter-dev libavdevice-dev libswresample-dev
```
</details>

```bash
# Clone from GitHub (or self-hosted mirror: https://git.switchemu.dev/RandyNorthrup/ryujinx-rust.git)
git clone https://github.com/RandyNorthrup/ryujinx-rust.git
cd ryujinx-rust

# Build optimized release binaries (fat LTO, stripped)
cargo build --release --locked -p ryujinx --bin ryujinx-rust
cargo build --release --locked -p ryujinx-shader-tools --bin ryujinx-shader-tools

# Or install directly to ~/.cargo/bin
cargo install --path . --locked
```

### 3. Run SwitchEmu

```bash
# Launch the iced desktop GUI
./target/release/ryujinx-rust

# Boot a title directly in a hardware-accelerated Vulkan window
./target/release/ryujinx-rust /path/to/game.nsp

# Boot with explicit keys, firmware, and BKTR update NSP
./target/release/ryujinx-rust --keys /path/to/keys --firmware /path/to/firmware --update /path/to/update.nsp /path/to/game.nsp

# Headless automated verification
./target/release/ryujinx-rust --headless --exec-cap-ms 15000 /path/to/game.nsp

# Standalone Maxwell shader compiler CLI
./target/release/ryujinx-shader-tools --help
```

### 4. Verify Locally (Tests & Quality Gates)

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
cargo test --workspace --locked
```

---

## Redundant Mirrors & Continuity

Every commit, branch, release tag, and wiki edit is mirrored automatically across **three independent providers** (`.github/workflows/mirror.yml`):

| Provider | Repository | Wiki | Role |
|---|---|---|---|
| **GitHub** | https://github.com/RandyNorthrup/ryujinx-rust | [GitHub Wiki](https://github.com/RandyNorthrup/ryujinx-rust/wiki) | Primary development, CI/CD, Issues, Discussions, Releases |
| **Self-Hosted Forgejo (`switchemu.dev`)** | https://git.switchemu.dev/RandyNorthrup/ryujinx-rust | [Forgejo Wiki](https://git.switchemu.dev/RandyNorthrup/ryujinx-rust/wiki) | Independent Railway-hosted Forgejo mirror (`https://switchemu.dev` redirects here) |
| **Cloudflare Artifacts** | `switchemu/ryujinx-rust` | `switchemu/ryujinx-rust-wiki` | 3rd independent edge Git backup synced on every push + every 6 hours |

---

## Documentation & Community

- **[Wiki Home](https://github.com/RandyNorthrup/ryujinx-rust/wiki)** ([Self-Hosted Mirror](https://git.switchemu.dev/RandyNorthrup/ryujinx-rust/wiki)) — Setup, Controls, Tuning, Compatibility & Troubleshooting
- **[Architecture](docs/ARCHITECTURE.md)** & **[Assurance Case](docs/ASSURANCE_CASE.md)** — Crate topology, trust boundaries, threat model & security review log
- **[Contributing Guide](CONTRIBUTING.md)** — DCO 1.1 (`git commit -s`), testing, code review, SPDX headers & [`good first issue`](https://github.com/RandyNorthrup/ryujinx-rust/labels/good%20first%20issue) starter tasks
- **[Security Policy](SECURITY.md)** — Private vulnerability reporting, SLAs & hardening posture
- **[Governance](GOVERNANCE.md)**, **[Code of Conduct](CODE_OF_CONDUCT.md)** & **[Changelog](CHANGELOG.md)**

---

## Legal & License

This repository contains **zero** copyrighted Nintendo code, firmware, cryptographic keys, or game files. Users must provide legally dumped system keys, firmware, and software from their own Nintendo Switch hardware.

Licensed under the **[MIT License](LICENSE)** (`SPDX-License-Identifier: MIT`).
