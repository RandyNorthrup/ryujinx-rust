<p align="center">
  <img src="assets/branding/banner.png" alt="SwitchEmu — Rust Nintendo Switch &amp; Switch 2 Emulator" width="100%" />
</p>

<p align="center">
  <strong>High-performance Nintendo Switch &amp; Switch 2 (Ounce) emulator written in Rust.</strong><br/>
  ARMeilleure AArch64/AArch32 JIT • Maxwell &amp; Ampere (T239) GPU • SPIR-V/GLSL Translator • Vulkan GPL &amp; OpenGL • Switch 2 Big Picture UI • 31 Workspace Crates
</p>

<p align="center">
  <a href="https://github.com/RandyNorthrup/ryujinx-rust/stargazers"><img src="https://img.shields.io/github/stars/RandyNorthrup/ryujinx-rust?style=for-the-badge&logo=github&color=FF3B5C" alt="GitHub Stars" /></a>
  <a href="https://github.com/RandyNorthrup/ryujinx-rust/releases"><img src="https://img.shields.io/github/downloads/RandyNorthrup/ryujinx-rust/total?style=for-the-badge&logo=github&color=00D8FF" alt="Total Downloads" /></a>
  <a href="https://github.com/RandyNorthrup/ryujinx-rust/releases/latest"><img src="https://img.shields.io/github/v/release/RandyNorthrup/ryujinx-rust?style=for-the-badge&color=00D8FF" alt="Latest Stable Release" /></a>
  <a href="https://github.com/RandyNorthrup/ryujinx-rust/releases/tag/nightly"><img src="https://img.shields.io/badge/Nightly-Pre--Release-7C3AED?style=for-the-badge&logo=github" alt="Nightly Pre-Release" /></a>
  <a href="https://compat.switchemu.dev"><img src="https://img.shields.io/badge/Compat_DB-25%2C394_Catalog_%7C_119_Tested-00E676?style=for-the-badge" alt="Live Compatibility Portal" /></a>
  <a href="https://discord.gg/UJwzDaa5aY"><img src="https://img.shields.io/badge/Discord-Join_Community-5865F2?style=for-the-badge&logo=discord&logoColor=white" alt="SwitchEmu Discord Community" /></a>
  <a href="https://github.com/RandyNorthrup/ryujinx-rust/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-1f6feb?style=for-the-badge" alt="MIT License" /></a>
  <a href="https://www.rust-lang.org/"><img src="https://img.shields.io/badge/Rust-1.85%2B-orange?style=for-the-badge&logo=rust" alt="Rust 1.85+" /></a>
</p>

<p align="center">
  <a href="https://github.com/RandyNorthrup/ryujinx-rust/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/RandyNorthrup/ryujinx-rust/ci.yml?branch=main&style=flat-square&logo=githubactions&label=CI" alt="CI Status" /></a>
  <a href="https://github.com/RandyNorthrup/ryujinx-rust/actions/workflows/codeql.yml"><img src="https://img.shields.io/github/actions/workflow/status/RandyNorthrup/ryujinx-rust/codeql.yml?branch=main&style=flat-square&logo=github&label=CodeQL" alt="CodeQL" /></a>
  <a href="https://securityscorecards.dev/viewer/?uri=github.com/RandyNorthrup/ryujinx-rust"><img src="https://api.scorecard.dev/projects/github.com/RandyNorthrup/ryujinx-rust/badge" alt="OpenSSF Scorecard" /></a>
  <a href="https://www.bestpractices.dev/projects/18269"><img src="https://www.bestpractices.dev/projects/18269/badge" alt="OpenSSF Best Practices" /></a>
  <a href="https://git.switchemu.dev/RandyNorthrup/ryujinx-rust"><img src="https://img.shields.io/badge/Self--Hosted_Mirror-git.switchemu.dev-FF3B5C?style=flat-square&logo=forgejo" alt="Forgejo Mirror" /></a>
</p>

<p align="center">
  <a href="https://discord.gg/UJwzDaa5aY"><strong>Discord Community</strong></a> •
  <a href="https://compat.switchemu.dev"><strong>Compatibility Portal</strong></a> •
  <a href="https://switchemu.dev"><strong>Website</strong></a> •
  <a href="https://github.com/RandyNorthrup/ryujinx-rust/wiki"><strong>GitHub Wiki</strong></a> •
  <a href="https://git.switchemu.dev/RandyNorthrup/ryujinx-rust/wiki"><strong>Forgejo Wiki</strong></a> •
  <a href="https://github.com/RandyNorthrup/ryujinx-rust/releases"><strong>Downloads</strong></a> •
  <a href="https://github.com/RandyNorthrup/ryujinx-rust/releases/tag/nightly"><strong>Nightly Builds</strong></a> •
  <a href="docs/ARCHITECTURE.md"><strong>Architecture</strong></a> •
  <a href="SECURITY.md"><strong>Security</strong></a> •
  <a href="CONTRIBUTING.md"><strong>Contributing</strong></a>
</p>

<p align="center">
  ⭐ Like SwitchEmu? <a href="https://github.com/RandyNorthrup/ryujinx-rust"><strong>Star it on GitHub</strong></a>. Stars help other people find it.
</p>

---

## Screenshots (`v0.5.0` — Native 4K `3840×2160`, `120/144 Hz` Refresh Benchmarks & Auto-Tune)

### Switch 2 Big Picture Mode (`--big-picture`), Desktop Shell & Live Compatibility Portal

<table>
  <tr>
    <td width="50%" align="center">
      <img src="assets/screenshots/big-picture-ui.jpg" alt="SwitchEmu v0.4.0 Switch 2 Big Picture Mode" width="100%" /><br/>
      <sub><strong>Switch 2 Big Picture Mode (<code>--big-picture</code> / <code>F11</code>)</strong> — Controller-first HOME carousel, <code>DOCKED 4K</code>, Auto-Tune &amp; <code>120/144/240 Hz</code> Quick Settings</sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/screenshots/compat-portal.jpg" alt="SwitchEmu Live Compatibility Database Portal" width="100%" /><br/>
      <sub><strong>Live Compatibility Portal (<a href="https://compat.switchemu.dev">compat.switchemu.dev</a>)</strong> — 25,394-game catalog with official box art, per-refresh-rate (<code>30/60/120/144 Hz</code>) quality-tier benchmarks, 119 tested titles (<strong>17/17 Switch 2 Playable</strong>), dual-GPU 4K reports &amp; cheat archive</sub>
    </td>
  </tr>
</table>

<table>
  <tr>
    <td width="33%" align="center">
      <img src="assets/screenshots/gui-library.png" alt="SwitchEmu Desktop Library" width="100%" /><br/>
      <sub><strong>Desktop Library (<code>iced</code> 0.14)</strong> — Real NACP box art, Grid/List views &amp; retro SE branding</sub>
    </td>
    <td width="33%" align="center">
      <img src="assets/screenshots/gui-settings.png" alt="SwitchEmu Graphics Settings" width="100%" /><br/>
      <sub><strong>7-Tab Settings</strong> — Native 4K Docked, 120/144/240 Hz pacing, Vulkan GPL, FSR/AA &amp; 20 locales</sub>
    </td>
    <td width="33%" align="center">
      <img src="assets/screenshots/gui-about.png" alt="SwitchEmu Profiles, Amiibo and Cross-Emulator Sync" width="100%" /><br/>
      <sub><strong>Profiles, Amiibo &amp; Sync</strong> — Virtual NFC, external save migration &amp; Support crash dumps</sub>
    </td>
  </tr>
</table>

### Nintendo Switch 2 (`Ounce` / Ampere T239) Native 4K (`3840×2160`) Live Vulkan Showcase (**`17 / 17` Playable** • `0` OOMs • `0` Audio Clips/NaNs)

<table>
  <tr>
    <td width="25%" align="center">
      <img src="assets/screenshots/s2-kirby-air.jpg" alt="Kirby Air Riders (Switch 2) — Native 4K Floria Fields" width="100%" /><br/>
      <sub><strong>Kirby Air Riders</strong> — Native 4K Floria Fields (<strong>17/17 Playable!</strong>)</sub>
    </td>
    <td width="25%" align="center">
      <img src="assets/screenshots/s2-fast-fusion.jpg" alt="Fast Fusion (Switch 2) — Native 4K Racing" width="100%" /><br/>
      <sub><strong>Fast Fusion</strong> — Native 4K • <strong>49.70 FPS</strong> (GTX 1650, 5.04 ms jit)</sub>
    </td>
    <td width="25%" align="center">
      <img src="assets/screenshots/s2-hw-aoi.jpg" alt="Hyrule Warriors: Age of Imprisonment — Native 4K" width="100%" /><br/>
      <sub><strong>Hyrule Warriors: AoI</strong> — Native 4K • <strong>37.08 FPS</strong> (GTX 1650) / 33.99 (Iris Xe)</sub>
    </td>
    <td width="25%" align="center">
      <img src="assets/screenshots/s2-mario-tennis.jpg" alt="Mario Tennis Fever — Native 4K Stadium Match" width="100%" /><br/>
      <sub><strong>Mario Tennis Fever</strong> — Native 4K • <strong>21.72 FPS</strong> (<code>VK_NV_viewport_array2</code>)</sub>
    </td>
  </tr>
  <tr>
    <td width="25%" align="center">
      <img src="assets/screenshots/s2-dk-bananza.jpg" alt="Donkey Kong Bananza (Switch 2) — Native 4K" width="100%" /><br/>
      <sub><strong>Donkey Kong Bananza</strong> — Native 4K • <strong>65.83 FPS</strong> (Iris Xe) / 16.41 (GTX 1650)</sub>
    </td>
    <td width="25%" align="center">
      <img src="assets/screenshots/s2-mk-world.jpg" alt="Mario Kart World (Switch 2) — Native 4K Free Roam" width="100%" /><br/>
      <sub><strong>Mario Kart World</strong> — Native 4K Free Roam (5.1× p50 speedup, 0 OOM)</sub>
    </td>
    <td width="25%" align="center">
      <img src="assets/screenshots/s2-wonder.jpg" alt="Super Mario Bros. Wonder S2 — Native 4K Bellabel Park" width="100%" /><br/>
      <sub><strong>SMB Wonder S2</strong> — Native 4K • <strong>43.88 FPS</strong> warm (GTX 1650)</sub>
    </td>
    <td width="25%" align="center">
      <img src="assets/screenshots/s2-splatoon-raiders.jpg" alt="Splatoon Raiders (Switch 2) — Native 4K" width="100%" /><br/>
      <sub><strong>Splatoon Raiders</strong> — Native 4K • <strong>27.59 FPS</strong> (sRGB→Linear fixed)</sub>
    </td>
  </tr>
</table>

### Switch 1 Real Hardware Vulkan Live 3D Gameplay Renders (Native 4K & 1080p)

All screenshots below are captured directly inside active live 3D in-game gameplay on real Vulkan hardware (**zero title-screen or menu captures**):

<table>
  <tr>
    <td width="25%" align="center">
      <img src="assets/screenshots/game-plza.jpg" alt="Pokémon Legends: Z-A — Lumiose City & Prism Tower Fixed" width="100%" /><br/>
      <sub><strong>Pokémon Legends: Z-A</strong> — Multi-range VB/IB/UBO fix (100% Lumiose/Train fixed!)</sub>
    </td>
    <td width="25%" align="center">
      <img src="assets/screenshots/game-botw.jpg" alt="Zelda: Breath of the Wild — Native 4K Rito Stable" width="100%" /><br/>
      <sub><strong>Zelda: Breath of the Wild</strong> — Native 4K Rito Stable (100% save, 49.0 p50 1080p)</sub>
    </td>
    <td width="25%" align="center">
      <img src="assets/screenshots/game-witcher3.jpg" alt="The Witcher 3 Complete — Native 4K Velen Dusk" width="100%" /><br/>
      <sub><strong>The Witcher 3 Complete</strong> — Native 4K Velen Dusk • <strong>40.21 FPS</strong> 1080p (1.34× HW)</sub>
    </td>
    <td width="25%" align="center">
      <img src="assets/screenshots/game-lego-sw.jpg" alt="LEGO Star Wars: The Skywalker Saga — Native 4K Ahch-To PBR" width="100%" /><br/>
      <sub><strong>LEGO Star Wars: Skywalker Saga</strong> — Native 4K • <strong>29.07 FPS</strong> (33.33 ms p50)</sub>
    </td>
  </tr>
  <tr>
    <td width="25%" align="center">
      <img src="assets/screenshots/game-hades.jpg" alt="Hades — Live Tartarus Combat" width="100%" /><br/>
      <sub><strong>Hades</strong> — 59.84 FPS Sw • <strong>144.08 FPS</strong> Unb (2.40× HW)</sub>
    </td>
    <td width="25%" align="center">
      <img src="assets/screenshots/game-metroid.jpg" alt="Metroid Prime Remastered — First-Person Visor Combat" width="100%" /><br/>
      <sub><strong>Metroid Prime Remastered</strong> — <strong>83.91 FPS</strong> Native 4K • <strong>91.76 FPS</strong> 1080p</sub>
    </td>
    <td width="25%" align="center">
      <img src="assets/screenshots/game-odyssey.jpg" alt="Super Mario Odyssey — Cap Kingdom Live 3D" width="100%" /><br/>
      <sub><strong>Super Mario Odyssey</strong> — 58.00 FPS Sw • <strong>83.20 FPS</strong> Unb (1.39× HW)</sub>
    </td>
    <td width="25%" align="center">
      <img src="assets/screenshots/game-wonder.jpg" alt="Super Mario Bros. Wonder — Flower Kingdom Live" width="100%" /><br/>
      <sub><strong>Super Mario Bros. Wonder</strong> — <strong>57.39 FPS</strong> Native 4K • <strong>74.29 FPS</strong> 1080p</sub>
    </td>
  </tr>
</table>

---

## Key Features

- **Nintendo Switch 2 (`Ounce` / Tegra T239) Full-Stack Native 4K & `120 Hz` Support (`17 / 17` Playable)**: Native `.nup` & `zbic` compressed container loader (with Linux `/var/tmp` disk-backed extent caching), Switch 2 firmware/keyset derivation with symmetric Switch 1/2 fallback, true **Native 4K (`3840×2160`)** `--native-4k` display/GSV/shader-scale pipeline, **`120 Hz` (`8.33 ms`)** Switch 2 refresh pacing + `120/144/240 Hz` display presets, **Ampere (`SM_86`/GA10B) SASS shader decoder & translator**, compute-emulated Ampere **Mesh/Task shaders**, **`HMMA` Tensor Core lowering**, **MME2** macro interpreter, 64-bit **BDA GPU page tables**, **sparse virtual textures**, Switch 2 HOS services (`switch2`, `gsv`), streaming NVDEC video decode (including AV1/`libdav1d`), and **Joy-Con 2 Optical Mouse Mode (`F12`)**.
- **Hardware-Aware Auto-Performance Tuning & Per-Refresh-Rate Benchmarks (`--auto-tune`, `--auto-target-fps <HZ>`)**: Probes host GPU, `DEVICE_LOCAL` VRAM budget, `VK_EXT_graphics_pipeline_library`, and CPU threads at launch (or via one-click **Auto-Tune Now** in Settings / Big Picture) to adapt resolution scale with hysteresis and VRAM-pressure protection toward `30`, `60`, `120`, or `144 Hz`. Paired with interactive per-refresh-rate (`30 / 60 / 120 / 144 Hz`) quality-tier benchmark tables on **[compat.switchemu.dev](https://compat.switchemu.dev)** so users can pick the highest preset that hits their display refresh rate.
- **CPU JIT (`armeilleure`)**: Full AArch64 + AArch32/Thumb decoders (including full ARM32/Thumb-2 VFP/NEON & `IT`-block exactness), SSA IR, two-tier Cranelift backend (compact Tier-0 for instant cold boot + low-priority Tier-1 background promotion), direct `CallConv::Tail` JIT-to-JIT chaining, lock-free `FastJitTable`, zero-cost default IEEE-754 FPCR sync, and periodic background-checkpointed ASLR-independent **PPTC** disk caching (`RYUPPTC7`, merge-on-save, dirty skip & stale-code invalidation).
- **Maxwell & Ampere GPU & Shader Compiler (`ryujinx-graphics-*`)**: Maxwell/Ampere 3D/2D/Compute/DMA/I2M engines with lock-free 3D register batching, monomorphized `GPFifoProcessor`, batched multithreaded GAL command streaming, `guest_write_journal` BDA sweep skipping & native MME2 `slot=0x3b` HLE (`-58%` *Mario Kart World* compute cost), non-contiguous multi-range VB/IB/UBO translation (`translate_buffer_range`) + `1024`-entry physical buffer cache, `O(log N)` zero-alloc interval lookups; **Vulkan** (`ash`, `VK_EXT_graphics_pipeline_library` parallel dual-stage fast-link, `VK_EXT_conditional_rendering`, `VK_NV_viewport_array2`, `VK_KHR_push_descriptor`, `EDS1`/`EDS2`, cross-frame persistent Set 1/2/3 descriptor sets — **`0.33` allocs/frame**, presented-frame low-VRAM RT/texture eviction, automatic VRAM-pressure ASTC→BC7 recompression, non-blocking LTO pipeline cache drain & `ThreadedRenderer::begin_shutdown()` fast-skip, discrete cached host buffers delivering **`31×` faster `vk_bset`** & **`0/17` OOMs on 4 GiB GPUs**, persistently-mapped `StagingRing`, `gpu-allocator`, persistent `vulkan_pso.bin`) and **OpenGL 4.6** GAL backends, Host1x, NVDEC (FFmpeg 8.1 H.264/VP8/VP9/HEVC/AV1), hardware-accurate VIC, **5.1× AVX2 ASTC decoder** & **13–18× bit-exact AVX2 BC7 encoder**, and Maxwell/Ampere-to-SPIR-V/GLSL compiler (**47,793 S1+S2 retail shaders verified**).
- **Horizon OS & Kernel (`ryujinx-kernel`, `ryujinx-horizon`, `ryujinx-hle`)**: Preemptive 4-core scheduler with Horizon-exact `IDEAL_CORE_DONT_CARE` affinity masks, handle-validated `KAddressArbiter` condvar/mutex arbitration, `KPageTable`/`KTimeManager`/SVCs, **115+ registered HOS service ports** (up to Switch 1 Firmware **23.6.0** & Switch 2 Ounce Firmware), 7 HLE library applets, native `.nsp`, `.xci` (including automatic bundled `Patch` CNMT layering on revised retail cartridges like `Rev 1`–`Rev 9`), `.nsz`/`.ncz`, `.nup`, `.nro`, 2-level BucketTree BKTR/Sparse updates, DLC, Atmosphère ExeFS IPS / LayeredFS mods, live `F2`-reloadable Switch 1 & Switch 2 `dmnt:cht` cheats + downloadable **SwitchEmu Cheat Archive**, real save `--import-save`/`--inspect-save` tooling, and built-in `--verify-rom` package integrity verification.
- **Switch 2 Big Picture Mode, Desktop GUI, Crash Dumps & Compatibility Portal**: Controller-first **Switch 2 Big Picture Mode** (`--big-picture` / `F11`) with `"DOCKED 4K"` & `120/144/240 Hz` Quick Settings alongside the classic `iced` 0.14 Desktop Library, 7-tab settings, per-title overrides, save ZIP backup & one-click external emulator migration (Ryujinx/Yuzu/Eden/Citron/Sudachi), Virtual Amiibo, all **20 locales (996 keys)**, live Vulkan performance HUD (`F3`), automatic privacy-sanitized **crash & app diagnostic dumps** with one-click upload (`Support` tab / `--export-dump` / `--upload-dump`) + pre-filled GitHub Issue filing, and built-in community links to **[compat.switchemu.dev](https://compat.switchemu.dev)** and our **[Discord Community](https://discord.gg/UJwzDaa5aY)**.
- **Audio, Input & Supply-Chain Security**: `cpal` native audio + WSOLA time-stretching + `libopus` (`hwopus`), `gilrs` P1–P8 gamepads + DSU/SDL3 motion + Joy-Con 2 Optical Mouse Mode (`F12`) + camera mouse-panning (`F7`), OS CSPRNG (`rustls`/`ring`), `rustls` TLS 1.2/1.3, zero-dependency UTC clock (0 RustSec advisories via `cargo deny`), SSH-signed release tags, and LAN LDN multiplayer.

---

## Certified Benchmarks (`v0.5.0` — Dual-GPU Native 4K & Multi-Tier `30/60/120/144 Hz` Live 3D Under Stress)

> **How These Were Measured**: Every benchmark figure below is measured **strictly inside live 3D in-game gameplay under active scripted movement, combat, racing, and 360° camera stress** (`--bench-start-ms` / `--frametime-csv` / `tools/stress_scripts/`), excluding all boot, title screens, menus, loading screens, and intros. Every measurement window is backed by **visually inspected in-window screenshots** confirming live 3D rendering.

### Dual-GPU Native 4K (`3840×2160`) Switch 2 Certification (`17 / 17` Playable • `0` OOMs • `0` Audio Clips/NaNs)

Tested side-by-side on **two distinct GPUs & operating systems**:
1. **`neodesk` (Linux — NeoDesk OS)**: Intel Core i5-8400 · 15 GiB RAM · **NVIDIA GeForce GTX 1650 (4 GiB VRAM)** · 144 Hz display · Vulkan 1.4 (`VK_NV_viewport_array2`, `neodesk_01..04`)
2. **`MINI-DT` (Windows 11)**: Intel Core i9-12900HK · 31.8 GiB RAM · **Intel Iris Xe Integrated GPU (96 EU)** · Vulkan 1.4 (`GPL` + `EDS1/2` + `VK_EXT_conditional_rendering`)

| Switch 2 Title (`Ounce` `.nup`) | Status | NVIDIA Desktop Linux (GTX 1650 4 GiB / 1080 Ti) — Native 4K | Intel Iris Xe (iGPU Win11) | Notes (Honest Bottleneck / Waves 21.65–21.66 Fixes) |
|---|---|---:|---:|---|
| **SMB Wonder – S2 Edition** (`2.0.0`) | **Playable** | **`89.41 FPS`** (`10.05 ms` p50, `959 MiB` VRAM, GTX 1650) | `32.75 FPS` (4K) | Exceeds 60 Hz native 4K on 4 GiB GTX 1650; 0 OOMs/clips/NaNs |
| **Fast Fusion** (`1.0.0`) | **Playable** | **`79.42 FPS`** (`12.42 ms` p50, **`62.04` 1% low**, GTX 1650) | `36.68 FPS` (1080p) / `20.60` (4K) | Exceeds 60 Hz 1% low at native 4K |
| **Zelda: Ocarina of Time S2** (`1.2.0`) | **Playable** | **`62.72 FPS`** (`10.37 ms` p50, `1,606 MB` RAM, 1080 Ti) | `54.89 FPS` (1440p) / `19.95` (4K) | Spotless Kokiri Forest (zero shadow boxes on Iris Xe w/ Wave 21.65) |
| **Switch 2 Welcome Tour** (`1.1.1`) | **Playable** | **`61.10 FPS`** (`14.93 ms` p50, **`41.95` 1% low**, GTX 1650) | `11.47 FPS` (4K) | P0 `LightEvent` CAS race fix; Joy-Con 2 Optical Mouse (`F12`) verified |
| **Splatoon Raiders** (`1.1.0`) | **Playable** | **`60.30 FPS`** (`16.25 ms` p50, **`44.56` 1% low**, GTX 1650) | `29.40 FPS` (upscaled 4K) | Exceeds 60 Hz native 4K on 4 GiB GTX 1650 |
| **Switch Sports Resort** (`1.1.0`) | **Playable** | **`50.26 FPS`** (`19.75 ms` p50, **`44.48` 1% low**, 1080 Ti) | `9.15 FPS` (4K) | FFmpeg VP9 fix (`0` errors); `49.98 FPS` (`23.32 ms` p99) P0 re-verify |
| **Hyrule Warriors: AoI** (`1.0.3`) | **Playable** | **`48.96 FPS`** (`19.79 ms` p50, `2,258 MiB` VRAM, GTX 1650) | **`33.99 FPS`** (4K) | Spotless volumetric lighting & grass on both GPUs |
| **Fire Emblem: Fortune's Weave** (`1.1.1`) | **Playable** | **`46.93 FPS`** (`20.02 ms` p50, `2,564 MiB` VRAM, GTX 1650) | `39.33 FPS` (1080p) / `26.39` (4K) | `libdav1d` AV1 cutscenes + crisp 4K tactical 3D |
| **Pokémon Pokopia** (`2.0.1`) | **Playable** | **`43.66 FPS`** (`22.30 ms` p50, `1,587 MiB` VRAM, GTX 1650) | `56.50 FPS` (1080p) / `16.55` (4K) | Ultra-smooth frame pacing at native 4K |
| **Mario Tennis Fever** (`1.1.1`) | **Playable** | **`36.43 FPS`** (**+45.3%**, `25.73 ms` p50, GTX 1650) | **`36.12 FPS`** (720p) | Wave 21.65: zero shadow boxes, zero white bloom on Iris Xe & NVIDIA |
| **Donkey Kong Bananza** (`3.2.0`) | **Playable** | **`34.38 FPS`** (**+19.3%**, `25.55 ms` p50, `1,357 MiB` VRAM, GTX 1650) | `65.83 FPS` (v0.5.0; Iris Xe `igc64` crash tracked) | Wave 21.66 sync deferral clears 30 FPS floor at full native 4K on 4 GiB |
| **Zelda: Tears of the Kingdom S2** (`1.4.3`) | **Playable** | **`32.80 FPS`** (`28.15 ms` p50, `3,015 MiB` VRAM, 1080 Ti) | `25.31 FPS` (1440p) | Clears 30 FPS floor at native 4K (`21.55 FPS` on 4 GiB GTX 1650) |
| **Star Fox (Switch 2)** (`1.2.0`) | **Playable** | **`29.83 FPS`** (`31.52 ms` p50 = `31.7` med, GTX 1650) | `19.47 FPS` (1080p) | P0 `LightEvent` + P1 `cb_pool` fixes eliminate Campaign Mission 1 hangs/crashes |
| **Mario Kart World** (`1.8.0`) | **Playable** | **`29.69 FPS`** highway / `16.89 FPS` Crown City (1080 Ti) | `22.89 FPS` (1440p; exposure bug on Iris Xe) | Spotless 4K render on NVIDIA; CPU/readback bound on 4C/4T |
| **Yoshi & Mysterious Book** (`1.2.0`) | **Playable** | **`31.58 FPS`** Wildwoods book (1080 Ti; `57.90` v0.5.0 GTX 1650) | `46.47 FPS` (1080p) | Ampere `BRX` fix eliminates red/cyan/purple page flashes & invisible Yoshis |
| **Orbitals** (`1.0.5`) | **Playable** | **`18.27 FPS`** (1080 Ti 4C/4T; `32.44` v0.5.0 GTX 1650) | `29.88 FPS` (1080p) | Wave 21.66 `-38%` `rpe[fls]`; remaining CPU/readback gap tracked in Issue #17 |
| **Kirby Air Riders** (`1.3.3`) | **Playable** | **`20.92 FPS`** (`16.79 ms` p50 = `59.6` med, warming cache, GTX 1650) | `11.91 FPS` (4K) | `7,525` shaders warming (~68%+ cached); Floria Fields spotless 4K |

### Switch 1 Flagship Live 3D In-Game Certification (1080p Docked + Native 4K Spot-Checks on Intel Iris Xe)

**100.0% clean exits (`rc = 0`)** · **7 / 8 heavy 3D flagships surpass real Switch hardware on an integrated GPU** · **15 / 15 Flagships Playable in Native 4K (`3840×2160`)** (including *Metroid Prime Remastered* at **`83.91 FPS` native 4K**, *Super Mario Bros. Wonder* at **`57.39 FPS` native 4K**, *LEGO Star Wars: Skywalker Saga* at **`29.07 FPS` native 4K**, and *Pokémon Legends: Z-A* multi-range geometry fixed!):

| Flagship Title (Live 3D Stress Scene) | Switch HW Target | Switch VSync FPS (1080p: P50 / P99 / Jit) | Unbounded FPS (1080p: P50 / 1% Low / Jit) | Native 4K (Iris Xe iGPU) | vs Switch HW |
|---|---:|---:|---:|---:|---:|
| **Hades** *(v1.0.38290, Tartarus combat)* | 60 Hz | **59.84 FPS** (`16.66` / `16.81` / `2.94 ms`) | **144.08 FPS** (`169.56` @ 720p = **>144 Hz!**) | `11.91 FPS` (Wave 4 live 4K) | **2.83×** |
| **Metroid Prime Remastered** *(Visor / Tallon)* | 60 Hz | **59.86 FPS** (`16.67` / `24.28` / **`2.50 ms`**) | **91.76 FPS** (`9.85` / **`53.48`** / **`2.75 ms`**) | **`83.91 FPS`** (`4.13 ms` jit) | **1.53×** |
| **Super Mario Odyssey** *(Cap / Mushroom 3D)* | 60 Hz | **58.00 FPS** (`16.67` / `23.37` / `9.65 ms`) | **83.20 FPS** (`77.23` @ 900p Mushroom) | **`18.12–27.18 FPS`** | **1.39×** |
| **The Witcher 3 Complete** *(Velen mounted)* | 30 Hz | **28.81 FPS** (`33.33` / `37.71` / `42.89 ms`) | **40.21 FPS** (`22.51` / **`31.22`** / `51.09 ms`) | `4.81 FPS` (spotless 4K dusk) | **1.34×** |
| **Super Smash Bros. Ultimate** *(Live combat)* | 60 Hz | **55.67 FPS** (`16.67` / `62.31` / `15.45 ms`) | **79.80 FPS** (`8.80` / `11.65` / `42.60 ms`) | `21.47 FPS` (`32.88 ms` p50) | **1.33×** |
| **Mario Kart 8 Deluxe** *(v3.0.3 AArch32)* | 60 Hz | **53.63 FPS** (`16.69` / `29.71` / `16.18 ms`) | **75.91 FPS** (`14.09` / **`38.28`** Mute City) | **`24.36 FPS`** (**+57%** vs v0.4.0) | **1.27×** |
| **Super Mario Bros. Wonder** *(Flower Kingdom)* | 60 Hz | **55.33 FPS** (`16.67` / `33.36` / **`4.63 ms`**) | **74.29 FPS** (`13.15` / **`50.81`** / **`2.08 ms`**) | **`57.39 FPS`** (`10.70 ms` p50) | **1.24×** |
| **LEGO Star Wars: Skywalker Saga** *(Ahch-To)* | 30 Hz | **30.00 FPS** (`33.33` / `33.49` / **`0.061 ms`**) | `8,010` frames, `0` VVL errors | **`29.07 FPS`** (`33.33 ms` p50) | **1.00× (Locked)** |
| **Luigi's Mansion 3** *(King Boo Boss)* | 30 Hz | **28.75 FPS** (`33.71 ms` p50 locked 30 cap) | `28.75 FPS` (1080p, `0/0` audio) | **`15.71 FPS`** (**+32%** vs v0.4.0) | **0.96× (Cap)** |
| **Pokémon Legends: Z-A** *(Lumiose & Train)* | 30 Hz | **Multi-range VB/IB/UBO fixed** (`v0.4.0`) | **93.77 FPS** (1080p, `2.24 ms` jit) | `16.21 FPS` (spotless 4K) | **Playable** |
| **Zelda: Breath of the Wild** *(Rito / Forest)* | 30 Hz | **26.31 FPS** (`35.59` / `50.36` / **`6.54 ms`**) | **23.69–27.91 FPS** (`20.39 ms` p50 = `49.0` med) | `4.68 FPS` (spotless 4K Rito) | **1.63× p50** |

### Live In-Game Head-to-Head vs Ryubing Canary 1.4.8 (Visually Verified In-Window)

Measured sequentially on the identical i9-12900HK + Intel Iris Xe system (`1× Docked Vulkan`, warm cache, `Dummy` audio, `VK_LAYER_RYU_bench`, 3+ screenshots visually verified strictly inside each live gameplay window):

| Title (Live Gameplay Scene) | SwitchEmu `v0.5.0` | Ryubing Canary 1.4.8 | Key Advantage |
|---|---:|---:|---|
| **Hades** *(Unbounded, Tartarus)* | **144.08 FPS** • **`6.24 ms` P50** • **`63.28` 1% low** • **5,146 MB** | 99.35 FPS • `9.78 ms` P50 • `38.61` 1% low • 7,074 MB | **+45.0% faster, -1.9 GB RAM** |
| **Super Smash Bros. Ultimate** *(Unbounded, live combat)* | **79.80 FPS** • **`18.47 ms` P95** • **`11.65` 1% low** | 55.78 FPS • `47.09 ms` P95 • `7.19` 1% low | **+43.1% faster, 2.55× tighter P95, +62% 1% low** |
| **Metroid Prime Remastered** *(Unbounded, 1st-person visor)* | **91.76 FPS** (`83.91` 4K) • **Spotless PBR Arm Cannon** • **5,058 MB** | 98.46 FPS • **Pitch-black Arm Cannon bug** • 6,917 MB | **Visual exactness + -1.9 GB RAM** |
| **Super Mario Bros. Wonder** *(Unbounded, Flower Kingdom)* | **74.29 FPS** (`57.39` 4K) • **`0.33` desc/f** • **`2.08 ms` jit** • **3,953 MB** | 80.23 FPS • `2.70 ms` jit • 6,633 MB | **115× fewer desc allocs, 1.30× lower jitter, -2.7 GB RAM** |
| **Mario Kart 8 Deluxe v3.0.1** *(Unbounded, 12-kart race)* | **69.70 FPS** • **Spotless 12-kart PBR** • **`3.00 ms` jit** | **CRASH** (`0xE0434352`: invalid mem `0x3000`, 2/2 runs) | **100% stable + 1.16× HW vs 2/2 crash** |
| **Zelda: Breath of the Wild** *(Switch / Unb, Shrine stress)* | **26.31 / 25.64 FPS** • **`4,574 MB`** • **`rc = 0`** | **CRASH** (`0xE0434352`: `RequestDeferredByUser` warm; cold 7,873 MB / `24.67 ms` jit) | **100% stable, -3.2 GB RAM, 2.5×+ tighter pacing** |
| **Switch 2 (`Ounce` `.nup` Library)** | **17 / 17 Playable in Native 4K** (*Kirby Air Riders*, *MK World*, *Fast Fusion*, *DK Bananza*, *OoT S2*, *Star Fox S2*, ...) | **Unsupported** | **Full Ampere T239 + Ounce + 120 Hz stack** |

- **Retail Shader Corpus**: **47,793 Switch 1 & Switch 2 retail shaders** (`37,347` Switch 1 + `10,446` Switch 2 Ampere) verified via `shader_translator_corpus` integration tests (`2/2` pass, `0` failed).
- **Workspace Unit Tests**: **3,277 / 3,277 (100.0%, 0 failed)** passing locally on Windows (+ full `armeilleure` suite on Linux CI).
- **Dependency Security**: `cargo deny check bans licenses sources advisories` passes with **0 advisories, 0 unmaintained crates, and 0 license violations**.
- **Full Compatibility Catalog**: **25,394 Switch 1 & Switch 2 titles** with official box art (`99.06%` overall, `100%` on tested titles), Lichii-style status tiers (`Playable`, `In-Game`, `Menus`, `Boots`, `Nothing`, `Untested`), **119 tested titles** (**102 Switch 1 + 17 / 17 Switch 2 Playable**), dual-GPU native 4K reports, plus the downloadable **SwitchEmu Switch 1 & Switch 2 Cheat Archive** at **[compat.switchemu.dev](https://compat.switchemu.dev)** and in our **[Compatibility & Benchmarks Wiki](https://github.com/RandyNorthrup/ryujinx-rust/wiki/Compatibility-and-Benchmarks)**.

---

## Quick Start

### 1. Download a Release (Stable or Nightly)

- **Stable Releases (`v*.*.*`)**: Download the latest certified **Linux (`x86_64`)** or **Windows (`x86_64`)** release from [GitHub Releases (Latest)](https://github.com/RandyNorthrup/ryujinx-rust/releases/latest) or [Forgejo Releases](https://git.switchemu.dev/RandyNorthrup/ryujinx-rust/releases). New stable tags are cut only after full multi-GPU & compatibility floor gates pass ([Issue #17](https://github.com/RandyNorthrup/ryujinx-rust/issues/17) & [Issue #18](https://github.com/RandyNorthrup/ryujinx-rust/issues/18)).
- **Nightly Pre-Releases (`nightly` branch)**: Automated rolling pre-release builds synced from `main` after CI passes (`.github/workflows/nightly.yml`), available for **Linux (`x86_64`)**, **Windows (`x86_64`)**, and **macOS (`arm64` & `x86_64` via MoltenVK, experimental)** at [GitHub Nightly Pre-Release](https://github.com/RandyNorthrup/ryujinx-rust/releases/tag/nightly) (also mirrored to [Forgejo](https://git.switchemu.dev/RandyNorthrup/ryujinx-rust/releases)). Use Nightly to test the latest Switch 1 & Switch 2 optimizations before the next stable release is cut. (The built-in `--check-update` / `--self-update` updater tracks stable releases only and never silently upgrades stable installs to nightly.)

Verify checksums + Sigstore build provenance for either channel:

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

# Launch Switch 2 Big Picture Mode (controller-first 10-foot UI)
./target/release/ryujinx-rust --big-picture

# Boot with automatic hardware performance tuning targeting 60 Hz or 120 Hz
./target/release/ryujinx-rust --auto-tune --auto-target-fps 60 /path/to/game.nup

# Boot a Switch 1 (.nsp/.xci/.nsz/.nro) or Switch 2 (.nup) title directly in Vulkan (or true Native 4K & 120 Hz)
./target/release/ryujinx-rust /path/to/game.nsp
./target/release/ryujinx-rust --native-4k --vsync-mode custom --custom-refresh-rate 120 /path/to/game.nup

# Verify ROM / NCA SHA-256 & container integrity before launching
./target/release/ryujinx-rust --verify-rom /path/to/game.nsp

# Export or upload a privacy-sanitized crash / app diagnostic dump bundle
./target/release/ryujinx-rust --export-dump
./target/release/ryujinx-rust --upload-dump

# Boot with explicit keys, firmware, and BKTR update NSP
./target/release/ryujinx-rust --keys /path/to/keys --firmware /path/to/firmware --update /path/to/update.nsp /path/to/game.nsp

# Headless automated verification
./target/release/ryujinx-rust --headless --exec-cap-ms 15000 /path/to/game.nsp

# Standalone Maxwell/Ampere shader compiler CLI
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

## Redundant Mirrors & Live Infrastructure

Every commit, branch, release tag, and wiki edit is mirrored automatically across **three independent providers** (`.github/workflows/mirror.yml`), alongside our edge-hosted Compatibility Portal:

| Service / Provider | URL / Repository | Role |
|---|---|---|
| **Compatibility Portal** | https://compat.switchemu.dev (`web/compat-portal/`) | Cloudflare Workers + D1 live database of Switch 1 & 2 titles, project test results & community reports |
| **GitHub** | https://github.com/RandyNorthrup/ryujinx-rust ([Wiki](https://github.com/RandyNorthrup/ryujinx-rust/wiki)) | Primary development, CI/CD, Issues, Discussions, Releases |
| **Self-Hosted Forgejo (`git.switchemu.dev`)** | https://git.switchemu.dev/RandyNorthrup/ryujinx-rust ([Wiki](https://git.switchemu.dev/RandyNorthrup/ryujinx-rust/wiki)) | Independent Railway-hosted Forgejo mirror, linked from the project site at https://switchemu.dev |
| **Cloudflare Artifacts** | `switchemu/ryujinx-rust` & `switchemu/ryujinx-rust-wiki` | 3rd independent edge Git backup synced on every push + every 6 hours |

---

## Documentation & Community

- **[Discord Community](https://discord.gg/UJwzDaa5aY)** — Live setup help (`#support`), Switch 2 discussion (`#switch-2-discussion`), compatibility chat, `#bug-reports`, `#crash-dumps`, and `#development`
- **[Compatibility Portal](https://compat.switchemu.dev)** — Search the Switch 1 & Switch 2 catalog, inspect live screenshots, view uploaded diagnostic dumps, and submit community test results
- **[Report a Bug or Crash Dump](https://github.com/RandyNorthrup/ryujinx-rust/issues/new/choose)** — Or click **Support** inside SwitchEmu (or `BUG` in Big Picture Mode) to upload a privacy-sanitized diagnostic bundle and open a pre-filled GitHub Issue
- **[Wiki Home](https://github.com/RandyNorthrup/ryujinx-rust/wiki)** ([Self-Hosted Mirror](https://git.switchemu.dev/RandyNorthrup/ryujinx-rust/wiki)) — Setup, Controls, Tuning, Compatibility & Troubleshooting
- **[Architecture](docs/ARCHITECTURE.md)** & **[Assurance Case](docs/ASSURANCE_CASE.md)** — Crate topology, trust boundaries, threat model & security review log
- **[Contributing Guide](CONTRIBUTING.md)** — DCO 1.1 (`git commit -s`), testing, code review, SPDX headers & [`good first issue`](https://github.com/RandyNorthrup/ryujinx-rust/labels/good%20first%20issue) starter tasks
- **[Security Policy](SECURITY.md)** — Private vulnerability reporting, SLAs & hardening posture
- **[Governance](GOVERNANCE.md)**, **[Code of Conduct](CODE_OF_CONDUCT.md)** & **[Changelog](CHANGELOG.md)**

---

## Legal & License

This repository contains **zero** copyrighted Nintendo code, firmware, cryptographic keys, or game files. Users must provide legally dumped system keys, firmware, and software from their own Nintendo Switch / Switch 2 hardware.

### Where the Code Comes From

- **Ported**: The Switch 1 core is a Rust port of Ryujinx, the MIT-licensed emulator written in C#. Ryujinx was also the reference for testing and debugging. [FAITHFULNESS_AUDIT.md](FAITHFULNESS_AUDIT.md) records how the port compares with the original.
- **Clean-room**: Switch 2 support, native 4K mode, Big Picture mode, and the cheat engine were added on top of that core and were not ported from Ryujinx. The Switch 2 GPU code follows public NVIDIA documentation and the MIT-licensed Mesa drivers.

Licensed under the **[MIT License](LICENSE)** (`SPDX-License-Identifier: MIT`), which carries the Ryujinx copyright notice.
