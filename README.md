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

### Real Hardware Vulkan Live 3D Gameplay Renders (`v0.2.2`)

All screenshots below are captured directly inside the active live 3D in-game stress windows on **Intel Iris Xe (Vulkan 1.4.323, 1× Docked)** — **zero title-screen or menu captures**:

<table>
  <tr>
    <td width="25%" align="center">
      <img src="assets/screenshots/game-hades.jpg" alt="Hades — Live Tartarus Combat" width="100%" /><br/>
      <sub><strong>Hades</strong> — 59.84 FPS Sw • <strong>144.08 FPS</strong> Unb (2.40× HW)</sub>
    </td>
    <td width="25%" align="center">
      <img src="assets/screenshots/game-metroid.jpg" alt="Metroid Prime Remastered — First-Person Visor Combat" width="100%" /><br/>
      <sub><strong>Metroid Prime Remastered</strong> — <strong>59.86 FPS</strong> Sw (2.50 ms jit) • <strong>91.76 FPS</strong> Unb (1.53× HW)</sub>
    </td>
    <td width="25%" align="center">
      <img src="assets/screenshots/game-odyssey.jpg" alt="Super Mario Odyssey — Cap Kingdom Live 3D" width="100%" /><br/>
      <sub><strong>Super Mario Odyssey</strong> — 58.00 FPS Sw • <strong>83.20 FPS</strong> Unb (1.39× HW)</sub>
    </td>
    <td width="25%" align="center">
      <img src="assets/screenshots/game-wonder.jpg" alt="Super Mario Bros. Wonder — Flower Kingdom Live" width="100%" /><br/>
      <sub><strong>Super Mario Bros. Wonder</strong> — 55.33 FPS Sw • <strong>74.29 FPS</strong> Unb (1.24× HW)</sub>
    </td>
  </tr>
  <tr>
    <td width="25%" align="center">
      <img src="assets/screenshots/game-smash.jpg" alt="Super Smash Bros. Ultimate — Live Combat" width="100%" /><br/>
      <sub><strong>Super Smash Bros. Ultimate</strong> — 55.67 FPS Sw • <strong>79.80 FPS</strong> Unb (1.33× HW)</sub>
    </td>
    <td width="25%" align="center">
      <img src="assets/screenshots/game-mk8d.jpg" alt="Mario Kart 8 Deluxe — Live 12-Kart Stadium Race" width="100%" /><br/>
      <sub><strong>Mario Kart 8 Deluxe</strong> — 53.63 FPS Sw • <strong>69.70 FPS</strong> Unb (<strong>1.16× HW</strong>, AArch32)</sub>
    </td>
    <td width="25%" align="center">
      <img src="assets/screenshots/game-witcher3.jpg" alt="The Witcher 3 Complete — Live Velen Mounted Combat" width="100%" /><br/>
      <sub><strong>The Witcher 3 Complete</strong> — 28.81 FPS Sw • <strong>40.21 FPS</strong> Unb (1.34× HW)</sub>
    </td>
    <td width="25%" align="center">
      <img src="assets/screenshots/game-botw.jpg" alt="Zelda: Breath of the Wild — Live Shrine of Resurrection" width="100%" /><br/>
      <sub><strong>Zelda: Breath of the Wild</strong> — <strong>26.31 FPS</strong> Sw (+28.9%) • <strong>25.64 FPS</strong> Unb</sub>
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

## Certified Benchmarks (`v0.2.2` — Strictly Live 3D In-Game Under Stress)

> **Zero Title-Screen Policy**: Every benchmark metric below is measured **strictly inside live 3D in-game gameplay under active scripted movement, combat, racing, and 360° camera stress** (`--bench-start-ms` / `--frametime-csv` / `tools/stress_scripts/`), excluding all boot, title screens, menus, loading screens, and intros. Every measurement window is backed by **3+ visually inspected in-window screenshots** confirming 100% live 3D gameplay with zero rendering artifacts.

**Test Hardware & Configuration**: Windows 11 · Intel Core i9-12900HK · 31.8 GiB RAM · **Intel Iris Xe Integrated GPU** (Vulkan 1.4.323, `GPL` + `EDS1` + `EDS2` + `VK_EXT_conditional_rendering`) · Firmware **23.6.0** / Keys **23.5.0** · **1× Docked (1080p)** · Warm PPTC & shader cache · Fat-LTO `v0.2.2` (`lto = "fat"`, `codegen-units = 1`) · **16 / 16 (100.0%)** clean exits (`rc = 0`, zero crashes, active HOS DSP audio) · **7 / 8 heavy 3D flagships surpass real Switch hardware on an integrated GPU**.

### 8-Title Flagship Live 3D In-Game Certification (`v0.2.2`)

| Flagship Title (Live 3D Stress Scene) | Switch HW Target | Switch VSync FPS (P50 / P99 / Jitter) | Unbounded FPS (P50 / P99 / 1% Low / Jitter) | vs Switch HW | Peak RAM |
|---|---:|---:|---:|---:|---:|
| **Hades** *(v1.0.38290, Tartarus live combat)* | 60 Hz | **59.84 FPS** (`16.66` / `16.81` / `2.94 ms`) | **144.08 FPS** (`6.24` / `15.80 ms` / **`63.28`** / **`2.56 ms`**) | **2.40×** | 5,146 MB |
| **Metroid Prime Remastered** *(Frigate Orpheon 1st-person visor combat)* | 60 Hz | **59.86 FPS** (`16.67` / `24.28` / **`2.50 ms`**) | **91.76 FPS** (`9.85` / `18.70 ms` / **`53.48`** / **`2.75 ms`**) | **1.53×** | 5,058 MB |
| **Super Mario Odyssey** *(Cap Kingdom 3D exploration + jumps)* | 60 Hz | **58.00 FPS** (`16.67` / `23.37` / `9.65 ms`) | **83.20 FPS** (`11.40` / `18.98 ms` / **`52.67`** / **`2.25 ms`**) | **1.39×** | 5,440 MB |
| **The Witcher 3: Wild Hunt Complete** *(Velen mounted combat + 360° camera)* | 30 Hz | **28.81 FPS** (`33.33` / `37.71` / `42.89 ms`) | **40.21 FPS** (`22.51` / `32.03 ms` / **`31.22`** / `51.09 ms`) | **1.34×** | 7,181 MB |
| **Super Smash Bros. Ultimate** *(v13.0.4 BKTR, live 3D combat)* | 60 Hz | **55.67 FPS** (`16.67` / `62.31` / `15.45 ms`) | **79.80 FPS** (`8.80` / `85.81 ms` / `11.65` / `42.60 ms`) | **1.33×** | 6,610 MB |
| **Super Mario Bros. Wonder** *(Flower Kingdom active platforming)* | 60 Hz | **55.33 FPS** (`16.67` / `33.36` / **`4.63 ms`**) | **74.29 FPS** (`13.15` / `19.68 ms` / **`50.81`** / **`2.08 ms`**) | **1.24×** | 3,953 MB |
| **Mario Kart 8 Deluxe** *(v3.0.1 BKTR AArch32, 12-kart Stadium race)* | 60 Hz | **53.63 FPS** (`16.69` / `29.71` / `16.18 ms`) | **69.70 FPS** (`13.28` / `22.83 ms` / **`43.80`** / **`3.00 ms`**) | **1.16×** | 4,395 MB |
| **Zelda: Breath of the Wild** *(Shrine of Resurrection + 360° camera)* | 30 Hz | **26.31 FPS** (`35.59` / `50.36` / **`6.54 ms`**) | **25.64 FPS** (`38.48` / `53.15 ms` / `18.82` / `10.00 ms`) | 0.88× *(iGPU)* | 4,574 MB |

### Live In-Game Head-to-Head vs Ryubing Canary 1.4.8 (Visually Verified In-Window)

Measured sequentially on the identical i9-12900HK + Intel Iris Xe system (`1× Docked Vulkan`, warm cache, `Dummy` audio, `VK_LAYER_RYU_bench`, 3+ screenshots visually verified strictly inside each live gameplay window):

| Title (Live Gameplay Scene) | SwitchEmu `v0.2.2` | Ryubing Canary 1.4.8 | Key Advantage |
|---|---:|---:|---|
| **Hades** *(Unbounded, Tartarus)* | **144.08 FPS** • **`6.24 ms` P50** • **`63.28` 1% low** • **5,146 MB** | 99.35 FPS • `9.78 ms` P50 • `38.61` 1% low • 7,074 MB | **+45.0% faster, -1.9 GB RAM** |
| **Super Smash Bros. Ultimate** *(Unbounded, live combat)* | **79.80 FPS** • **`18.47 ms` P95** • **`11.65` 1% low** | 55.78 FPS • `47.09 ms` P95 • `7.19` 1% low | **+43.1% faster, 2.55× tighter P95, +62% 1% low** |
| **Metroid Prime Remastered** *(Unbounded, 1st-person visor)* | **91.76 FPS** • **Spotless PBR Arm Cannon** • **5,058 MB** | 98.46 FPS • **Pitch-black Arm Cannon bug** • 6,917 MB | **Visual exactness + -1.9 GB RAM** |
| **Super Mario Bros. Wonder** *(Unbounded, Flower Kingdom)* | **74.29 FPS** • **`2.08 ms` jit** • **3,953 MB** | 80.23 FPS • `2.70 ms` jit • 6,633 MB | **1.30× lower jitter, -2.7 GB (1.68× less) RAM** |
| **Mario Kart 8 Deluxe v3.0.1** *(Unbounded, 12-kart race)* | **69.70 FPS** • **Spotless 12-kart PBR** • **`3.00 ms` jit** | **CRASH** (`0xE0434352`: invalid mem `0x3000`, 2/2 runs) | **100% stable + 1.16× HW vs 2/2 crash** |
| **Zelda: Breath of the Wild** *(Switch / Unb, Shrine stress)* | **26.31 / 25.64 FPS** • **`4,574 MB`** • **`rc = 0`** | **CRASH** (`0xE0434352`: `RequestDeferredByUser` warm; cold 7,873 MB / `24.67 ms` jit) | **100% stable, -3.2 GB RAM, 2.5×+ tighter pacing** |

- **Retail Shader Corpus (20,732 shaders across 67 titles)**: **20,732 / 20,732 (100.00%, 0 failed)** for both **SPIR-V (Vulkan)** and **GLSL (OpenGL)**.
- **Full Verified Library**: **99 / 99 (100.0%)** visually verified Switch titles (including *Minecraft v1.26.52*, *Portal v1.0.3*, *Resident Evil 5*, *Monster Hunter Stories 2*, *Astral Chain*, *Bayonetta 2*, *NieR: Automata*, *No Man's Sky*, *Zelda: Skyward Sword HD*, *The Witcher 3 Complete*, *Metroid Prime Remastered*, *Mario Kart 8 Deluxe v3.0.1*, and *Super Smash Bros. Ultimate v13.0.4*) with **0 open regressions**.

Full per-title methodology, frame-time breakdowns, and visual verification proofs are in the **[Compatibility & Benchmarks Wiki](https://github.com/RandyNorthrup/ryujinx-rust/wiki/Compatibility-and-Benchmarks)**.

---

## Quick Start

### 1. Download a Release

Download the latest **Linux (`x86_64`)** or **Windows (`x86_64`)** release from [GitHub Releases](https://github.com/RandyNorthrup/ryujinx-rust/releases) or [Forgejo Releases](https://git.switchemu.dev/RandyNorthrup/ryujinx-rust/releases) and verify checksums + Sigstore provenance:

```bash
sha256sum -c SHA256SUMS.txt
gh attestation verify ryujinx-rust-linux-x86_64.tar.gz --owner RandyNorthrup
gh attestation verify ryujinx-rust-windows-x86_64.zip --owner RandyNorthrup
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
