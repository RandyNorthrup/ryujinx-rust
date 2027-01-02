<p align="center">
  <img src="assets/branding/banner.png" alt="SwitchEmu — Rust Nintendo Switch &amp; Switch 2 Emulator" width="100%" />
</p>

<p align="center">
  <strong>High-performance Nintendo Switch &amp; Switch 2 (Ounce) emulator written in Rust.</strong><br/>
  ARMeilleure AArch64/AArch32 JIT • Maxwell &amp; Ampere (T239) GPU • SPIR-V/GLSL Translator • Vulkan GPL &amp; OpenGL • Switch 2 Big Picture UI • 31 Workspace Crates
</p>

<p align="center">
  <a href="https://github.com/RandyNorthrup/switchemu/stargazers"><img src="https://img.shields.io/github/stars/RandyNorthrup/switchemu?style=for-the-badge&logo=github&color=FF3B5C" alt="GitHub Stars" /></a>
  <a href="https://github.com/RandyNorthrup/switchemu/releases"><img src="https://img.shields.io/github/downloads/RandyNorthrup/switchemu/total?style=for-the-badge&logo=github&color=00D8FF" alt="Total Downloads" /></a>
  <a href="https://github.com/RandyNorthrup/switchemu/releases/latest"><img src="https://img.shields.io/github/v/release/RandyNorthrup/switchemu?style=for-the-badge&color=00D8FF" alt="Latest Release" /></a>
  <a href="https://compat.switchemu.dev"><img src="https://img.shields.io/badge/Compat_DB-25%2C394_Catalog_%7C_119_Tested-00E676?style=for-the-badge" alt="Live Compatibility Portal" /></a>
  <a href="https://discord.gg/UJwzDaa5aY"><img src="https://img.shields.io/badge/Discord-Join_Community-5865F2?style=for-the-badge&logo=discord&logoColor=white" alt="SwitchEmu Discord Community" /></a>
  <a href="https://github.com/RandyNorthrup/switchemu/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-1f6feb?style=for-the-badge" alt="MIT License" /></a>
  <a href="https://www.rust-lang.org/"><img src="https://img.shields.io/badge/Rust-1.85%2B-orange?style=for-the-badge&logo=rust" alt="Rust 1.85+" /></a>
</p>

<p align="center">
  <a href="https://github.com/RandyNorthrup/switchemu/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/RandyNorthrup/switchemu/ci.yml?branch=main&style=flat-square&logo=githubactions&label=CI" alt="CI Status" /></a>
  <a href="https://github.com/RandyNorthrup/switchemu/actions/workflows/codeql.yml"><img src="https://img.shields.io/github/actions/workflow/status/RandyNorthrup/switchemu/codeql.yml?branch=main&style=flat-square&logo=github&label=CodeQL" alt="CodeQL" /></a>
  <a href="https://securityscorecards.dev/viewer/?uri=github.com/RandyNorthrup/switchemu"><img src="https://api.scorecard.dev/projects/github.com/RandyNorthrup/switchemu/badge" alt="OpenSSF Scorecard" /></a>
  <a href="https://www.bestpractices.dev/projects/19156"><img src="https://www.bestpractices.dev/projects/19156/badge" alt="OpenSSF Best Practices" /></a>
  <a href="https://git.switchemu.dev/RandyNorthrup/switchemu"><img src="https://img.shields.io/badge/Self--Hosted_Mirror-git.switchemu.dev-FF3B5C?style=flat-square&logo=forgejo" alt="Forgejo Mirror" /></a>
</p>

<p align="center">
  <a href="https://discord.gg/UJwzDaa5aY"><strong>Discord Community</strong></a> •
  <a href="https://compat.switchemu.dev"><strong>Compatibility Portal</strong></a> •
  <a href="https://switchemu.dev"><strong>Website</strong></a> •
  <a href="https://github.com/RandyNorthrup/switchemu/wiki"><strong>GitHub Wiki</strong></a> •
  <a href="https://git.switchemu.dev/RandyNorthrup/switchemu/wiki"><strong>Forgejo Wiki</strong></a> •
  <a href="https://github.com/RandyNorthrup/switchemu/releases"><strong>Downloads</strong></a> •
  <a href="docs/ARCHITECTURE.md"><strong>Architecture</strong></a> •
  <a href="SECURITY.md"><strong>Security</strong></a> •
  <a href="CONTRIBUTING.md"><strong>Contributing</strong></a>
</p>

<p align="center">
  ⭐ Like SwitchEmu? <a href="https://github.com/RandyNorthrup/switchemu"><strong>Star it on GitHub</strong></a>. Stars help other people find it.
</p>

---

## Screenshots (`v0.6.0` — Native 4K `3840×2160`, `120/144 Hz` Refresh Benchmarks & Auto-Tune)

### Switch 2 Big Picture Mode (`--big-picture`), Desktop Shell & Live Compatibility Portal

<table>
  <tr>
    <td width="50%" align="center">
      <img src="assets/screenshots/big-picture-ui.jpg" alt="SwitchEmu Switch 2 Big Picture Mode" width="100%" /><br/>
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

### Nintendo Switch 2 (`Ounce` / Ampere T239) Native 4K (`3840×2160`) Live Vulkan Showcase (**`17 / 17` Playable · `14 / 17` ≥ 30 FPS Steady Native 4K** • `0` OOMs • `0` Audio Clips/NaNs)

<table>
  <tr>
    <td width="25%" align="center">
      <img src="assets/screenshots/s2-kirby-air.jpg" alt="Kirby Air Riders (Switch 2) — Native 4K Floria Fields" width="100%" /><br/>
      <sub><strong>Kirby Air Riders</strong> — Native 4K Floria Fields • <strong>48.70 FPS</strong> (1080 Ti)</sub>
    </td>
    <td width="25%" align="center">
      <img src="assets/screenshots/s2-fast-fusion.jpg" alt="Fast Fusion (Switch 2) — Native 4K Racing" width="100%" /><br/>
      <sub><strong>Fast Fusion</strong> — Native 4K • <strong>83.18 FPS</strong> (1080 Ti) / <strong>79.42</strong> (1650)</sub>
    </td>
    <td width="25%" align="center">
      <img src="assets/screenshots/s2-hw-aoi.jpg" alt="Hyrule Warriors: Age of Imprisonment — Native 4K" width="100%" /><br/>
      <sub><strong>Hyrule Warriors: AoI</strong> — Native 4K • <strong>58.56 FPS</strong> (1080 Ti) / <strong>48.96</strong> (1650)</sub>
    </td>
    <td width="25%" align="center">
      <img src="assets/screenshots/s2-mario-tennis.jpg" alt="Mario Tennis Fever — Native 4K Stadium Match" width="100%" /><br/>
      <sub><strong>Mario Tennis Fever</strong> — Native 4K • <strong>51.52 FPS</strong> (1080 Ti) / <strong>36.43</strong> (1650)</sub>
    </td>
  </tr>
  <tr>
    <td width="25%" align="center">
      <img src="assets/screenshots/s2-dk-bananza.jpg" alt="Donkey Kong Bananza (Switch 2) — Native 4K" width="100%" /><br/>
      <sub><strong>Donkey Kong Bananza</strong> — Native 4K • <strong>34.38 FPS</strong> (1650 warm) / <strong>30.57</strong> (1080 Ti)</sub>
    </td>
    <td width="25%" align="center">
      <img src="assets/screenshots/s2-mk-world.jpg" alt="Mario Kart World (Switch 2) — Native 4K Free Roam" width="100%" /><br/>
      <sub><strong>Mario Kart World</strong> — Native 4K • <strong>31.50 FPS</strong> canyon / <strong>21.43</strong> city (1080 Ti)</sub>
    </td>
    <td width="25%" align="center">
      <img src="assets/screenshots/s2-wonder.jpg" alt="Super Mario Bros. Wonder S2 — Native 4K Bellabel Park" width="100%" /><br/>
      <sub><strong>SMB Wonder S2</strong> — Native 4K • <strong>107.11 FPS</strong> (1080 Ti) / <strong>89.41</strong> (1650)</sub>
    </td>
    <td width="25%" align="center">
      <img src="assets/screenshots/s2-splatoon-raiders.jpg" alt="Splatoon Raiders (Switch 2) — Native 4K" width="100%" /><br/>
      <sub><strong>Splatoon Raiders</strong> — Native 4K • <strong>64.59 FPS</strong> (1080 Ti) / <strong>60.30</strong> (1650)</sub>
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
- **Maxwell & Ampere GPU & Shader Compiler**: Maxwell/Ampere 3D/2D/Compute/DMA/I2M engines with lock-free 3D register batching, monomorphized `GPFifoProcessor`, batched multithreaded GAL command streaming, `guest_write_journal` BDA sweep skipping & native MME2 `slot=0x3b` HLE (`-58%` *Mario Kart World* compute cost), non-contiguous multi-range VB/IB/UBO translation (`translate_buffer_range`) + `1024`-entry physical buffer cache, `O(log N)` zero-alloc interval lookups; **Vulkan** (`ash`, `VK_EXT_graphics_pipeline_library` parallel dual-stage fast-link, `VK_EXT_conditional_rendering`, `VK_NV_viewport_array2`, `VK_KHR_push_descriptor`, `EDS1`/`EDS2`, cross-frame persistent Set 1/2/3 descriptor sets — **`0.33` allocs/frame**, presented-frame low-VRAM RT/texture eviction, automatic VRAM-pressure ASTC→BC7 recompression, non-blocking LTO pipeline cache drain & `ThreadedRenderer::begin_shutdown()` fast-skip, discrete cached host buffers delivering **`31×` faster `vk_bset`** & **`0/17` OOMs on 4 GiB GPUs**, persistently-mapped `StagingRing`, `gpu-allocator`, persistent `vulkan_pso.bin`) and **OpenGL 4.6** GAL backends, Host1x, NVDEC (FFmpeg 8.1 H.264/VP8/VP9/HEVC/AV1), hardware-accurate VIC, **5.1× AVX2 ASTC decoder** & **13–18× bit-exact AVX2 BC7 encoder**, and Maxwell/Ampere-to-SPIR-V/GLSL compiler (**47,793 S1+S2 retail shaders verified**).
- **Horizon OS & Kernel**: Preemptive 4-core scheduler with Horizon-exact `IDEAL_CORE_DONT_CARE` affinity masks, handle-validated `KAddressArbiter` condvar/mutex arbitration, `KPageTable`/`KTimeManager`/SVCs, **167 registered HOS & Switch 2 service ports** (up to Switch 2 Firmware **23.6.0** & Switch 1 Firmware, using a single shared firmware install + single `prod.keys`), 7 HLE library applets, native `.nsp`, `.xci` (including automatic bundled `Patch` CNMT layering on revised retail cartridges like `Rev 1`–`Rev 9`), `.nsz`/`.ncz`, `.nup`, `.nro`, 2-level BucketTree BKTR/Sparse updates, DLC, Atmosphère ExeFS IPS / LayeredFS mods, live `F2`-reloadable Switch 1 & Switch 2 `dmnt:cht` cheats + downloadable **SwitchEmu Cheat Archive**, real save `--import-save`/`--inspect-save` tooling, and built-in `--verify-rom` package integrity verification.
- **Switch 2 Big Picture Mode, Desktop GUI, Crash Dumps & Compatibility Portal**: Controller-first **Switch 2 Big Picture Mode** (`--big-picture` / `F11`) with `"DOCKED 4K"` & `120/144/240 Hz` Quick Settings alongside the classic `iced` 0.14 Desktop Library, 7-tab settings, per-title overrides, save ZIP backup & one-click external emulator migration (Eden/Yuzu/Citron/Sudachi), Virtual Amiibo, all **20 locales (996 keys)**, live Vulkan performance HUD (`F3`), automatic privacy-sanitized **crash & app diagnostic dumps** with one-click upload (`Support` tab / `--export-dump` / `--upload-dump`) + pre-filled GitHub Issue filing, and built-in community links to **[compat.switchemu.dev](https://compat.switchemu.dev)** and our **[Discord Community](https://discord.gg/UJwzDaa5aY)**.
- **Audio, Input & Supply-Chain Security**: `cpal` native audio + WSOLA time-stretching + `libopus` (`hwopus`), `gilrs` P1–P8 gamepads + DSU/SDL3 motion + Joy-Con 2 Optical Mouse Mode (`F12`) + camera mouse-panning (`F7`), OS CSPRNG (`rustls`/`ring`), `rustls` TLS 1.2/1.3, zero-dependency UTC clock (0 RustSec advisories via `cargo deny`), SSH-signed release tags, and LAN LDN multiplayer.

---

## Certified Benchmarks (`v0.6.0` — Multi-GPU Native 4K & Cross-Platform Live 3D Under Stress)

> **How These Were Measured**: Every benchmark figure below is measured **strictly inside live 3D in-game gameplay under active scripted movement, combat, racing, and camera stress** (`--bench-start-ms` / `--frametime-csv` / `tools/stress_scripts/`), excluding all boot, title screens, menus, loading screens, pause screens, cutscenes, and post-race summaries. Every measurement window is backed by **visually inspected in-window PNG screenshots** confirming live 3D rendering.

### Test Hardware Fleet

1. **Desktop Linux (`GTX 1080 Ti`)**: Intel Core i5-8400 · 15.5 GiB RAM · **NVIDIA GeForce GTX 1080 Ti (11 GiB VRAM)** · Arch Linux · Vulkan 1.4
2. **Entry Desktop Linux (`GTX 1650`)**: Intel Core i5-7400 / i5-8400 · 11.6–15 GiB RAM · **NVIDIA GeForce GTX 1650 (4 GiB VRAM)** · Arch / NeoDesk Linux · Vulkan 1.4
3. **Windows 11 Laptop (`Iris Xe`)**: Intel Core i9-12900HK · 31.8 GiB RAM · **Intel Iris Xe Integrated GPU (96 EU)** · Windows 11 · Vulkan 1.4
4. **macOS Laptop (`Radeon Pro 560X`)**: Intel Core i7 · 16 GiB RAM · **AMD Radeon Pro 560X (4 GiB)** · macOS 15.7.9 · MoltenVK 1.4.2
5. **Ubuntu Laptop (`Intel UHD`)**: 8-thread Intel CPU · 32 GiB RAM · **Intel UHD Graphics CML GT2** · Ubuntu 26.04 · Mesa 26.0.8 ANV

### Switch 2 (`Ounce` / `.nup`) Native 4K (`3840×2160`) Certification (**`17 / 17` Playable · `14 / 17` ≥ 30 FPS Steady on GTX 1080 Ti** • `0` OOMs • `0` Audio Clips/NaNs)

| Switch 2 Title (`Ounce` `.nup`) | Status | GTX 1080 Ti (11 GiB Linux) — Native 4K | GTX 1650 (4 GiB Linux) — Native 4K | Notes (Honest Bottleneck & Fixes) |
|---|---|---:|---:|---|
| **SMB Wonder – S2 Edition** (`2.0.0`) | **Playable** | **`107.11 FPS`** (`8.66 ms` p50, `38.35` 1% low, `1,227 MiB` VRAM) | **`89.41 FPS`** (`10.05 ms` p50, `959 MiB`) | Exceeds 60 Hz native 4K on both GPUs (`32.75 FPS` 4K on Iris Xe) |
| **Fast Fusion** (`1.0.0`) | **Playable** | **`83.18 FPS`** (`11.96 ms` p50, **`69.95` 1% low**, `1.99 ms` jit) | **`79.42 FPS`** (`12.42 ms` p50, `62.04` 1% low) | Exceeds 60 Hz even on 1% lows at native 4K (`36.68` 1080p Iris Xe) |
| **Fire Emblem: Fortune's Weave** (`1.1.1`) | **Playable** | **`78.07 FPS`** (`11.87 ms` p50, **`56.08` 1% low**, `2.22 ms` jit) | **`46.93 FPS`** (`20.02 ms` p50, `2,564 MiB`) | `libdav1d` AV1 cutscenes + crisp 4K tactical 3D (`39.33` 1080p Iris Xe) |
| **Splatoon Raiders** (`1.1.0`) | **Playable** | **`64.59 FPS`** (`15.48 ms` p50, **`52.15` 1% low**, `1.75 ms` jit) | **`60.30 FPS`** (`16.25 ms` p50, `44.56` 1% low) | Exceeds 60 Hz native 4K on both NVIDIA GPUs; sRGB-to-Linear fixed |
| **Yoshi & Mysterious Book** (`1.2.0`) | **Playable** | **`59.48 FPS`** (`16.72 ms` p50, **`48.73` 1% low**, `1.35 ms` jit) | `20.62 FPS` (4K dense; `46.47` 1080p Iris Xe) | Ampere `BRX` fix eliminated red/cyan/purple flashes & invisible Yoshis |
| **Switch 2 Welcome Tour** (`1.1.1`) | **Playable** | **`58.92 FPS`** (`16.29 ms` p50, `43.78` 1% low, `2,533 MiB`) | **`61.10 FPS`** (`14.93 ms` p50, `41.95` 1% low) | P0 `LightEvent` CAS fix; Joy-Con 2 Optical Mouse (`F12`) verified |
| **Hyrule Warriors: AoI** (`1.0.3`) | **Playable** | **`58.56 FPS`** (`16.66 ms` p50, `48.53` 1% low, `2,717 MiB`) | **`48.96 FPS`** (`19.79 ms` p50, `2,258 MiB`) | Spotless volumetric sunbeams & foliage (`33.99 FPS` 4K on Iris Xe) |
| **Pokémon Pokopia** (`2.0.1`) | **Playable** | **`58.14 FPS`** (`16.72 ms` p50, `39.79` 1% low, `2,239 MiB`) | **`43.66 FPS`** (`22.30 ms` p50, `1,587 MiB`) | Smooth native 4K cave/open-world rendering (`56.50` 1080p Iris Xe) |
| **Switch Sports Resort** (`1.1.0`) | **Playable** | **`54.58 FPS`** (`18.26 ms` p50, **`43.09` 1% low**, `1.65 ms` jit) | `28.62–29.25 FPS` (`1,606 MB` RAM, `3,145 MiB`) | FFmpeg VP9 fix (`0` errors); `-313 MB` RAM & `0` OOMs on 4 GiB |
| **Mario Tennis Fever** (`1.1.1`) | **Playable** | **`51.52 FPS`** (`17.53 ms` p50, `2,841 MiB` VRAM) | **`36.43 FPS`** (`25.73 ms` p50) | Zero shadow boxes or white bloom (`36.12 FPS` 720p spotless Iris Xe) |
| **Kirby Air Riders** (`1.3.3`) | **Playable** | **`48.70 FPS`** (`17.16 ms` p50, `23.82` 1% low, `3,426 MiB`) | `20.92 FPS` (`18.00 ms` p50, warming cache) | Live Lap 2/3 Floria Fields racing; first run warms ~7,500 shaders |
| **Zelda: Tears of the Kingdom S2** (`1.4.3`) | **Playable** | **`32.77 FPS`** (`29.17 ms` p50, `3,690 MiB` VRAM) | `27.03 FPS` (**`33.06 ms` p50**, **`1,975 MiB`**) | Clears 30 FPS floor on 1080 Ti; `30.2 FPS` median & `0` OOMs on 4 GiB |
| **Donkey Kong Bananza** (`3.2.0`) | **Playable** | **`30.57 FPS`** (cold PPTC, `29.15 ms` p50, `3,170 MiB`) | **`34.38 FPS`** (warm, `25.55 ms` p50, `1,357 MiB`) | Wave 21.66 sync deferral clears 30 FPS floor at native 4K on both |
| **Star Fox (Switch 2)** (`1.2.0`) | **Playable** | **`30.15 FPS`** (`31.61 ms` p50, `5,601 MiB` VRAM) | `29.83 FPS` (`31.52 ms` p50, `3,254 MiB`) | P0 `LightEvent` + P1 `cb_pool` fixes eliminate Mission 1 crashes |
| **Zelda: Ocarina of Time S2** (`1.2.0`) | **Playable** | `26.72 FPS` outdoor Kokiri warm (`-2.15 GiB` VRAM fix) | `48.73 FPS` indoor / early area (`780 MiB`) | Spotless Kokiri Forest (foliage bloom & shadow boxes fixed); Phase 1 (`#17`) |
| **Orbitals** (`1.0.5`) | **Playable** | `21.19–25.88 FPS` (`-37%` JIT time, `6,101 MiB` VRAM) | `29.88 FPS` (1080p Iris Xe) | Spotless dual split-screen co-op; Phase 1 `>= 30 FPS` push tracked (`#17`) |
| **Mario Kart World** (`1.8.0`) | **Playable** | **`31.50 FPS`** canyon / `21.99 FPS` dense (`gpu_busy=7.47 ms`) | `21.13 FPS` (`-1.47 GiB` RAM, `3,495 MiB`, **`0` OOMs**) | Spotless 4K render on NVIDIA (`-43%` GPU `vk_bset`); dense city CPU-bound (`#17`) |

### Switch 1 Flagship Live 3D In-Game Certification (1080p Docked + Native 4K on Intel Iris Xe, plus macOS MoltenVK & Linux Intel UHD)

**100.0% clean exits (`rc = 0`)** · **7 / 8 heavy 3D flagships surpass real Switch hardware at 1080p on an integrated GPU** · **15 / 15 Flagships Playable** (including *Metroid Prime Remastered* at **`83.91 FPS` native 4K**, *Super Mario Bros. Wonder* at **`57.39 FPS` native 4K**, *LEGO Star Wars: Skywalker Saga* at **`29.07 FPS` native 4K**, plus cross-platform 1080p verification on **macOS 15 MoltenVK AMD 560X** — *Hollow Knight* `174.41`, *Hades* `112.64`, *Untitled Goose Game* `79.38`, *Captain Toad* `77.37`, *Odyssey* `55.91`, *Link's Awakening* `44.81` 720p — and **Linux Intel UHD Mesa ANV** — *Yu-Gi-Oh!* `185.76`, *Hollow Knight* `113.11`, *Metroid Prime Remastered* `56.16`, *Diablo III* `49.24`, *Ori* `46.20`, *Kirby Star Allies* `39.06`, *MK8D* `38.83`, *Kirby RTDL Deluxe* `30.41`):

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
| **Pokémon Legends: Z-A** *(Lumiose & Train)* | 30 Hz | **Multi-range VB/IB/UBO fixed** (`v0.4.0`) | `93.77 FPS` (1080p Char. Creator / Train; outdoor 1080p TBD) | `16.21 FPS` (outdoor Lumiose 4K) | **Playable** |
| **Zelda: Breath of the Wild** *(Rito / Forest)* | 30 Hz | **26.31 FPS** (`35.59` / `50.36` / **`6.54 ms`**) | **23.69–27.91 FPS** (`20.39 ms` p50 = `49.0` med) | `4.68 FPS` (spotless 4K Rito) | **1.63× p50** |

### Historical Head-to-Head Baseline vs Ryubing Canary 1.4.8 (`v0.2.2` Snapshot — Visually Verified In-Window)

Measured sequentially during the `v0.2.2` cycle on the identical i9-12900HK + Intel Iris Xe system (`1× Docked Vulkan`, warm cache, `Dummy` audio, `VK_LAYER_RYU_bench`, 3+ screenshots visually verified strictly inside each live gameplay window; not re-benchmarked against newer Ryubing releases):

| Title (Live Gameplay Scene) | SwitchEmu `v0.2.2` Baseline | Ryubing Canary 1.4.8 | Key Advantage (at `v0.2.2` Baseline) |
|---|---:|---:|---|
| **Hades** *(Unbounded, Tartarus)* | **144.08 FPS** • **`6.24 ms` P50** • **`63.28` 1% low** • **5,146 MB** | 99.35 FPS • `9.78 ms` P50 • `38.61` 1% low • 7,074 MB | **+45.0% faster, -1.9 GB RAM** |
| **Super Smash Bros. Ultimate** *(Unbounded, live combat)* | **79.80 FPS** • **`18.47 ms` P95** • **`11.65` 1% low** | 55.78 FPS • `47.09 ms` P95 • `7.19` 1% low | **+43.1% faster, 2.55× tighter P95, +62% 1% low** |
| **Metroid Prime Remastered** *(Unbounded, 1st-person visor)* | **91.76 FPS** • **Spotless PBR Arm Cannon** • **5,058 MB** | 98.46 FPS • **Pitch-black Arm Cannon bug** • 6,917 MB | **Visual exactness + -1.9 GB RAM** |
| **Super Mario Bros. Wonder** *(Unbounded, Flower Kingdom)* | **74.29 FPS** • **`0.33` desc/f** • **`2.08 ms` jit** • **3,953 MB** | 80.23 FPS • `2.70 ms` jit • 6,633 MB | **115× fewer desc allocs, 1.30× lower jitter, -2.7 GB RAM** |
| **Mario Kart 8 Deluxe v3.0.1** *(Unbounded, 12-kart race)* | **69.70 FPS** • **Spotless 12-kart PBR** • **`3.00 ms` jit** | **CRASH** (`0xE0434352`: invalid mem `0x3000`, 2/2 runs) | **100% stable + 1.16× HW vs 2/2 crash** |
| **Zelda: Breath of the Wild** *(Switch / Unb, Shrine stress)* | **26.31 / 25.64 FPS** • **`4,574 MB`** • **`rc = 0`** | **CRASH** (`0xE0434352`: `RequestDeferredByUser` warm; cold 7,873 MB / `24.67 ms` jit) | **100% stable, -3.2 GB RAM, 2.5×+ tighter pacing** |
| **Switch 2 (`Ounce` `.nup` Library)** | **17 / 17 Playable in Native 4K** (`v0.6.0`: `14 / 17` ≥ 30 FPS steady) | **Unsupported** | **Full Ampere T239 + Ounce + 120 Hz stack** |

- **Retail Shader Corpus**: **47,793 Switch 1 & Switch 2 retail shaders** (`37,347` Switch 1 + `10,446` Switch 2 Ampere) verified via `shader_translator_corpus` integration tests (`2/2` pass, `0` failed).
- **Workspace Unit Tests**: **6,107 `#[test]` functions** across 31 crates (`5,376` non-`armeilleure` + `731` `armeilleure` JIT tests; 100% green across Linux, Windows, and macOS CI).
- **Dependency Security**: `cargo deny check bans licenses sources advisories` passes with **0 advisories, 0 unmaintained crates, and 0 license violations**.
- **Full Compatibility Catalog**: **25,394 Switch 1 & Switch 2 titles** with official box art (`99.06%` overall, `100%` on tested titles), Lichii-style status tiers (`Playable`, `In-Game`, `Menus`, `Boots`, `Nothing`, `Untested`), **119 tested titles** (**102 Switch 1 + 17 / 17 Switch 2 Playable**), multi-GPU native 4K & cross-platform reports, plus the downloadable **SwitchEmu Switch 1 & Switch 2 Cheat Archive** (`102` cheats across `34` titles) at **[compat.switchemu.dev](https://compat.switchemu.dev)** and in our **[Compatibility & Benchmarks Wiki](https://github.com/RandyNorthrup/switchemu/wiki/Compatibility-and-Benchmarks)**.

---

## Quick Start

### 1. Download a Release (Stable or Rolling Nightly)

- **Rolling Nightly Pre-Release (`nightly` branch)**: Automatically synced from `main` after CI passes, publishing 4-platform immutable builds for **Windows (`x86_64`)**, **Linux (`x86_64`)**, and **macOS (`arm64` Apple Silicon & `x86_64` Intel via MoltenVK)** with SPDX SBOMs, SHA-256 checksums, and Sigstore attestations: **[Nightly Pre-Releases](https://github.com/RandyNorthrup/switchemu/releases?q=nightly&expanded=true)**.
- **Stable Tagged Releases (`v*.*.*`)**: Cut only after full multi-title verification milestones pass (see [Issue #17](https://github.com/RandyNorthrup/switchemu/issues/17) & [Issue #18](https://github.com/RandyNorthrup/switchemu/issues/18)): **[GitHub Releases](https://github.com/RandyNorthrup/switchemu/releases)** or **[Forgejo Releases](https://git.switchemu.dev/RandyNorthrup/switchemu/releases)**.

Verify checksums + Sigstore provenance on any stable or nightly archive:

```bash
sha256sum -c SHA256SUMS.txt
gh attestation verify switchemu-linux-x86_64.tar.gz --owner RandyNorthrup
gh attestation verify switchemu-windows-x86_64.zip --owner RandyNorthrup
gh attestation verify switchemu-macos-arm64.tar.gz --owner RandyNorthrup
```

### 2. Firmware & Keys (One Install Covers Both Switch 1 & Switch 2)

> **You do NOT need separate Switch 1 and Switch 2 firmware or keys.** SwitchEmu uses a single firmware slot (`bis/system/Contents/registered`) and a single `prod.keys` file (`system/prod.keys`). Installing **one up-to-date Switch 2 (or Switch 1) firmware** (e.g. `23.6.0`) plus **one up-to-date `prod.keys`** (`master_key_00` through the firmware's latest key generation) runs **both** Switch 1 (`.nsp`/`.xci`/`.nsz`) and Switch 2 (`.nup`) games automatically — system data Title IDs (`0100...` ↔ `0400...`) are cross-mapped internally, and `.nup` packages require no separate Switch 2 key file.

### 3. Build from Source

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
# Clone from GitHub (or self-hosted mirror: https://git.switchemu.dev/RandyNorthrup/switchemu.git)
git clone https://github.com/RandyNorthrup/switchemu.git
cd switchemu

# Build optimized release binaries (thin LTO, stripped)
cargo build --release --locked --bin switchemu
cargo build --release --locked --bin switchemu-shader-tools

# Or install directly to ~/.cargo/bin
cargo install --path . --locked
```

### 4. Run SwitchEmu

```bash
# Launch the iced desktop GUI
./target/release/switchemu

# Launch Switch 2 Big Picture Mode (controller-first 10-foot UI)
./target/release/switchemu --big-picture

# Boot with automatic hardware performance tuning targeting 60 Hz or 120 Hz
./target/release/switchemu --auto-tune --auto-target-fps 60 /path/to/game.nup

# Boot a Switch 1 (.nsp/.xci/.nsz/.nro) or Switch 2 (.nup) title directly in Vulkan (or true Native 4K & 120 Hz)
./target/release/switchemu /path/to/game.nsp
./target/release/switchemu --native-4k --vsync-mode custom --custom-refresh-rate 120 /path/to/game.nup

# Verify ROM / NCA SHA-256 & container integrity before launching
./target/release/switchemu --verify-rom /path/to/game.nsp

# Export or upload a privacy-sanitized crash / app diagnostic dump bundle
./target/release/switchemu --export-dump
./target/release/switchemu --upload-dump

# Boot with explicit keys, firmware, and BKTR update NSP
./target/release/switchemu --keys /path/to/keys --firmware /path/to/firmware --update /path/to/update.nsp /path/to/game.nsp

# Headless automated verification
./target/release/switchemu --headless --exec-cap-ms 15000 /path/to/game.nsp

# Standalone Maxwell/Ampere shader compiler CLI
./target/release/switchemu-shader-tools --help
```

### 5. Verify Locally (Tests & Quality Gates)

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
| **GitHub** | https://github.com/RandyNorthrup/switchemu ([Wiki](https://github.com/RandyNorthrup/switchemu/wiki)) | Primary development, CI/CD, Issues, Discussions, Releases |
| **Self-Hosted Forgejo (`git.switchemu.dev`)** | https://git.switchemu.dev/RandyNorthrup/switchemu ([Wiki](https://git.switchemu.dev/RandyNorthrup/switchemu/wiki)) | Independent Railway-hosted Forgejo mirror, linked from the project site at https://switchemu.dev |
| **Cloudflare Artifacts** | `switchemu/switchemu` & `switchemu/switchemu-wiki` | 3rd independent edge Git backup synced on every push + every 6 hours |

---

## Documentation & Community

- **[Discord Community](https://discord.gg/UJwzDaa5aY)** — Live setup help (`#support`), Switch 2 discussion (`#switch-2-discussion`), compatibility chat, `#bug-reports`, `#crash-dumps`, and `#development`
- **[Compatibility Portal](https://compat.switchemu.dev)** — Search the Switch 1 & Switch 2 catalog, inspect live screenshots, view uploaded diagnostic dumps, and submit community test results
- **[Report a Bug or Crash Dump](https://github.com/RandyNorthrup/switchemu/issues/new/choose)** — Or click **Support** inside SwitchEmu (or `BUG` in Big Picture Mode) to upload a privacy-sanitized diagnostic bundle and open a pre-filled GitHub Issue
- **[Wiki Home](https://github.com/RandyNorthrup/switchemu/wiki)** ([Self-Hosted Mirror](https://git.switchemu.dev/RandyNorthrup/switchemu/wiki)) — Setup, Controls, Tuning, Compatibility & Troubleshooting
- **[Architecture](docs/ARCHITECTURE.md)** & **[Assurance Case](docs/ASSURANCE_CASE.md)** — Crate topology, trust boundaries, threat model & security review log
- **[Contributing Guide](CONTRIBUTING.md)** — DCO 1.1 (`git commit -s`), testing, code review, SPDX headers & [`good first issue`](https://github.com/RandyNorthrup/switchemu/labels/good%20first%20issue) starter tasks
- **[Security Policy](SECURITY.md)** — Private vulnerability reporting, SLAs & hardening posture
- **[Governance](GOVERNANCE.md)**, **[Code of Conduct](CODE_OF_CONDUCT.md)** & **[Changelog](CHANGELOG.md)**

---

## Legal & License

This repository contains **zero** copyrighted Nintendo code, firmware, cryptographic keys, or game files. Users must provide legally dumped system keys, firmware, and software from their own Nintendo Switch / Switch 2 hardware.

Licensed under the **[MIT License](LICENSE)** (`SPDX-License-Identifier: MIT`).
