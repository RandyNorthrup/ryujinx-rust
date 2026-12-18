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

### Real Hardware Vulkan Gameplay Renders

<table>
  <tr>
    <td width="33%" align="center">
      <img src="assets/screenshots/game-mk8d.jpg" alt="Mario Kart 8 Deluxe" width="100%" /><br/>
      <sub><strong>Mario Kart 8 Deluxe</strong> — 59.8 FPS / 16.9 ms P99 • 1.88s TTFF</sub>
    </td>
    <td width="33%" align="center">
      <img src="assets/screenshots/game-wonder.jpg" alt="Super Mario Bros. Wonder" width="100%" /><br/>
      <sub><strong>Super Mario Bros. Wonder</strong> — 59.2 FPS Switch • 112.2 FPS Unb • 2.26s TTFF</sub>
    </td>
    <td width="33%" align="center">
      <img src="assets/screenshots/game-metroid.jpg" alt="Metroid Prime Remastered" width="100%" /><br/>
      <sub><strong>Metroid Prime Remastered</strong> — 0.72s TTFF • 60.0 FPS Sw / 231.8 FPS Unb</sub>
    </td>
  </tr>
  <tr>
    <td width="33%" align="center">
      <img src="assets/screenshots/game-hades.jpg" alt="Hades" width="100%" /><br/>
      <sub><strong>Hades</strong> — 4.63s TTFF • 60.0 FPS Sw / 298.9 FPS Unb</sub>
    </td>
    <td width="33%" align="center">
      <img src="assets/screenshots/game-rdr.jpg" alt="Red Dead Redemption" width="100%" /><br/>
      <sub><strong>Red Dead Redemption</strong> — 200.0 FPS Unb • 2.51s TTFF • 2.45 ms/f CPU</sub>
    </td>
    <td width="33%" align="center">
      <img src="assets/screenshots/game-pokemon-za.jpg" alt="Pokémon Legends: Z-A" width="100%" /><br/>
      <sub><strong>Pokémon Legends: Z-A</strong> — 5.77s TTFF • 30.0 FPS / 33.5 ms P99 • 106.3 FPS Unb</sub>
    </td>
  </tr>
</table>

---

## Key Features

- **CPU JIT (`armeilleure`)**: Full AArch64 + AArch32/Thumb decoders, SSA IR, two-tier Cranelift backend (compact Tier-0 for instant cold boot + optimizing Tier-1 background promotion), direct `CallConv::Tail` JIT-to-JIT chaining, lock-free `FastJitTable`, zero-cost default IEEE-754 FPCR sync, and ASLR-independent per-version **PPTC** disk caching (`RYUPPTC6`, merge-on-save & dirty skip).
- **Maxwell GPU & Shader Compiler (`ryujinx-graphics-*`)**: Maxwell 3D/2D/Compute/DMA/I2M engines with lock-free 3D register batching, `O(log N)` zero-alloc interval lookups, and dual-scratch 16-byte GOB DMA streaming; **Vulkan** (`ash`, `VK_EXT_graphics_pipeline_library` parallel dual-stage fast-link, `VK_KHR_push_descriptor`, `EDS1`/`EDS2`, lock-free submission tracking, stack-allocated descriptor writes, persistently-mapped `StagingRing`, `gpu-allocator`, persistent `vulkan_pso.bin`) and **OpenGL 4.6** GAL backends, Host1x, NVDEC (FFmpeg H.264/VP8/VP9), hardware-accurate VIC, software ASTC/BCn decoders, and Maxwell-to-SPIR-V/GLSL compiler (**20,732 / 20,732 retail shaders, 100.00% pass**).
- **Horizon OS & Kernel (`ryujinx-kernel`, `ryujinx-horizon`, `ryujinx-hle`)**: Preemptive 4-core scheduler with Horizon-exact `IDEAL_CORE_DONT_CARE` affinity masks, `KPageTable`/`KTimeManager`/SVCs, **115 registered HOS service ports** (up to Switch Firmware **23.6.0** & Keys **23.5.0+**), 7 HLE library applets, native `.nsp`, `.xci`, `.nsz`/`.ncz`, `.nro`, 2-level BucketTree BKTR/Sparse updates, DLC, Atmosphère ExeFS IPS / LayeredFS mods, and live `F2`-reloadable cheats/PCHTXT.
- **Audio, Input & Networking**: `cpal` native audio + time-stretching + `libopus` (`hwopus`), `gilrs` P1–P8 gamepads + DSU/SDL3 motion + keyboard & mouse-panning (`F7`), OS CSPRNG (`rustls`/`ring`), `rustls` TLS 1.2/1.3, and LAN LDN multiplayer.
- **Desktop GUI & Controls (`iced` 0.14 + `winit`)**: Grid/List library with NACP cover art, 7-tab settings, per-title overrides, save ZIP backup & one-click external emulator migration (Ryujinx/Yuzu/Eden/Citron/Sudachi), Virtual Amiibo, all **20 locales (996 keys)**, and live Vulkan performance HUD (`F3`).

---

## Certified Benchmarks (6-Emulator Head-to-Head)

Measured on identical hardware (**Windows 11 • Intel Core i9-12900HK • 31.8 GiB RAM • Intel Iris Xe Vulkan 1.4.323 • Firmware 23.6.0 / Keys 23.5.0 • 1× Docked**) using an explicit Vulkan present-timing layer (`VK_LAYER_RYU_bench`) across **8 flagship titles × 2 VSync modes (`Unbounded` + `Switch`) × 5 metrics (`Steady FPS`, `P99 ms`, `Warm TTFF`, `Peak RAM`, `CPU ms/f`) = 80 scored warm categories**:

### Pairwise Head-to-Head Win Rate (SwitchEmu `v0.1.4` vs Each Competitor)

| Competitor Emulator | SwitchEmu Strict Wins | Win-or-Tie Rate (80 cats) | Peak RAM Advantage |
|---|---:|---:|---|
| **Ryubing Canary 1.4.8** (.NET 10) | **76 / 80** (+3 ties) | **95.0% (98.8%)** | **1.3× – 3.5× less RAM** |
| **Sudachi 2026-11-26 Qt6** | **68 / 80** (+2 ties) | **85.0% (87.5%)** | **1.6× – 3.7× less RAM** |
| **Citron Stable x64** | **66 / 80** (+4 ties) | **82.5% (87.5%)** | **1.7× – 3.7× less RAM** |
| **Eden v0.2.1 Clang-PGO** | **65 / 80** (+4 ties) | **81.2% (86.2%)** | **1.6× – 3.7× less RAM** |
| **Yuzu EA-4176** | **65 / 80** (+3 ties) | **81.2% (85.0%)** | **1.6× – 3.6× less RAM** |
| **Composite Best-of-All-5 (All 80)** | **58 / 80** (+6 ties) | **72.5% (80.0%)** | **16 / 16 (100.0%) Lowest RAM** |
| **Composite Best-of-All-5 (Switch VSync, 40)** | **34 / 40** (+5 ties) | **85.0% (97.5%)** | **8 / 8 Lowest RAM & CPU/f** |

### Highlights Across Verification Suites (`v0.2.0` Hardware-Exactness + Optimization Release)

- **`v0.2.0` LTO Unbounded Throughput (Surpassing Real Switch 30/60 FPS Hardware on Intel Iris Xe)**: *Super Mario Odyssey* **996.0 FPS** (`16.6×` Switch 60 Hz), *Zelda: BotW* **410.8 FPS** (`13.7×` Switch 30 Hz), *Mario Kart 8 Deluxe v3.0.1* **384.8 FPS** (`6.4×` Switch 60 Hz), *The Witcher 3: Wild Hunt Complete Edition* **273.9 FPS avg / 850+ FPS 3D menu** (`9.1×` Switch 30 Hz, spotless PBR lighting), *Metroid Prime Remastered* **268.7 FPS** (`4.5×` Switch 60 Hz, 784k draws/22 s, **2.63×** gain over `v0.1.4`), *Hades* **183.8 FPS** (`3.1×` Switch 60 Hz), *Splatoon 3 v10.1.0* **91.7 FPS** (`1.5×` Switch 60 Hz), *Pokémon Legends: Z-A v2.0.1* **75.7 FPS** (`2.5×` Switch 30 Hz, 5/5 cold-cache passes), *Zelda: TotK* **73.5 FPS** (`2.45×` Switch 30 Hz).
- **Stability & Clean Exits**: **28 / 28 (100.0%)** clean `v0.2.0` LTO release runs + **24 / 24 (100.0%)** Phase 5 H2H runs (`rc=0`, zero crashes, zero hangs across Cold + Warm Switch + Warm Unbounded).
- **Real Gameplay Pacing (Switch VSync)**: **39 / 40 (97.5%)** win-or-tie vs composite best-of-all-5 — locked **60.0 FPS** (*Super Mario Odyssey* `16.9 ms` P99, *Metroid Prime* `16.8 ms` P99, *Hades* `17.1 ms` P99, *MK8D* `59.8 fps / 16.9 ms` P99) & locked **30.0 FPS** (*Pokémon Legends: Z-A* `33.5 ms` P99 / `0.0 ms` jitter, *Red Dead Redemption* `33.7 ms` P99, *Zelda: BotW* `34.4 ms` P99 — best of all 6 emulators).
- **Warm Time-to-First-Frame (TTFF)**: **16 / 16 (100.0%)** fastest boot across all 6 emulators (*Metroid Prime* **0.70 s**, *MK8D* **1.86 s**, *Super Mario Bros. Wonder* **2.26 s**, *Red Dead Redemption* **2.51 s**, *BotW* **3.54 s**, *Odyssey* **4.08 s**, *Hades* **4.63 s**, *Pokémon Legends: Z-A* **5.77 s**).
- **Peak Memory**: **16 / 16 (100.0%)** lowest RAM across all 8 flagship titles and all 5 competitors (e.g., *Metroid Prime* **1,409 MB** vs 4,866–5,238 MB; *Super Mario Odyssey* **1,651 MB** vs 4,914–5,169 MB; *Pokémon Legends: Z-A* **2,404 MB** vs 3,111–6,271 MB).
- **Retail Shader Corpus (20,732 shaders across 67 titles)**: **100.00% pass** for both SPIR-V and GLSL.
- **Full Verified Library**: **84 / 84 (100.0%)** visually verified Switch titles (including *The Witcher 3: Wild Hunt Complete Edition*, *Splatoon 3 v10.1.0*, *Pokémon Legends: Z-A v2.0.1*, *Zelda: TotK*, *Monster Hunter Rise v16.0.2*, *Dragon Quest XI S v1.0.4*, *SMT V: Vengeance*, and *SSBU v917504*) with **0 open issues**.

Full per-title tables and methodology are in the **[Compatibility & Benchmarks Wiki](https://github.com/RandyNorthrup/ryujinx-rust/wiki/Compatibility-and-Benchmarks)**.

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
