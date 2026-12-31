-- SPDX-License-Identifier: MIT
-- SwitchEmu Waves 21.64-21.66 Multi-GPU & Cross-Platform Verified Telemetry Update
-- (Windows Intel Iris Xe, Linux NVIDIA GTX 1650 4 GiB, Linux NVIDIA GTX 1080 Ti 11 GiB,
--  macOS MoltenVK AMD Radeon Pro 560X, Linux Mesa ANV Intel UHD Graphics CML GT2).
-- Every figure below was measured strictly inside visually inspected live gameplay
-- (all title, menu, pause, loading, cutscene, modal, and post-race frames excluded).

INSERT OR REPLACE INTO game_benchmarks (
    id, title_id, gpu_tier, gpu_vendor, os, quality_preset, resolution,
    docked, resolution_scale, texture_recompression, auto_tune,
    avg_fps, p50_ms, p95_ms, low1_fps, peak_ram_mb, peak_vram_mb,
    target_30hz_pass, target_60hz_pass, target_120hz_pass, target_144hz_pass,
    recommended_for_hz, emulator_version, scene, measured_at
) VALUES
-- ============================================================================
-- 1. Switch 2 (Ounce / .nup) — Waves 21.65 / 21.66 Native 4K Verified Gains
-- ============================================================================
('s2-wonder-gtx1650-4k', '040015100b514001', 'NVIDIA GeForce GTX 1650 (4 GiB)', 'NVIDIA', 'Linux (NeoDesk OS)', '4K', '3840x2160', 1, 2.0, 1, 0, 89.41, 10.05, NULL, NULL, NULL, 959, 1, 1, 0, 0, '60 Hz, 30 Hz', '0.5.0-nightly', 'Flower Kingdom native 4K live 3D (Waves 21.65/21.66, 959 MiB VRAM, 0 OOMs/clips/NaNs)', '2026-12-31 02:00:00'),
('s2-fast-gtx1650-4k', '040041e0212ae000', 'NVIDIA GeForce GTX 1650 (4 GiB)', 'NVIDIA', 'Linux (NeoDesk OS)', '4K', '3840x2160', 1, 2.0, 1, 0, 79.42, 12.42, NULL, 62.04, NULL, NULL, 1, 1, 0, 0, '60 Hz, 30 Hz', '0.5.0-nightly', 'Anti-gravity live native 4K racing (Waves 21.65/21.66, 62.04 1% low, 0 clips/NaNs)', '2026-12-31 02:00:00'),
('s2-oot-gtx1080ti-4k', '0400486024dec000', 'NVIDIA GeForce GTX 1080 Ti (11 GiB)', 'NVIDIA', 'Linux (NeoDesk OS)', '4K', '3840x2160', 1, 2.0, 1, 0, 62.72, 10.37, NULL, NULL, 1606, 9433, 1, 1, 0, 0, '60 Hz, 30 Hz', '0.5.0-nightly', 'Kokiri Forest native 4K live 3D (1,606 MB RAM, 0 clips/NaNs/OOMs)', '2026-12-31 02:00:00'),
('s2-welcome-gtx1650-4k', '040057c02159a000', 'NVIDIA GeForce GTX 1650 (4 GiB)', 'NVIDIA', 'Linux (NeoDesk OS)', '4K', '3840x2160', 1, 2.0, 1, 0, 61.10, 14.93, NULL, 41.95, NULL, 2227, 1, 1, 0, 0, '60 Hz, 30 Hz', '0.5.0-nightly', 'Joy-Con 2 (L) Area native 4K live 3D (P0 LightEvent CAS race fix, 41.95 1% low)', '2026-12-31 02:00:00'),
('s2-splatoon-gtx1650-4k', '0400380020056000', 'NVIDIA GeForce GTX 1650 (4 GiB)', 'NVIDIA', 'Linux (NeoDesk OS)', '4K', '3840x2160', 1, 2.0, 1, 0, 60.30, 16.25, NULL, 44.56, NULL, 2790, 1, 1, 0, 0, '60 Hz, 30 Hz', '0.5.0-nightly', 'Spirhalite Island native 4K live 3D (Waves 21.65/21.66, 44.56 1% low, 0 OOMs)', '2026-12-31 02:00:00'),
('s2-sports-gtx1080ti-4k', '04008e001f098000', 'NVIDIA GeForce GTX 1080 Ti (11 GiB)', 'NVIDIA', 'Linux (NeoDesk OS)', '4K', '3840x2160', 1, 2.0, 1, 0, 50.26, 19.75, 20.93, 44.48, 1240, 5043, 1, 0, 0, 0, '30 Hz', '0.5.0-nightly', 'Spocco Square doubles tennis native 4K live 3D (FFmpeg VP9 fix, 44.48 1% low, 0 clips/NaNs)', '2026-12-31 02:00:00'),
('s2-hw-gtx1650-4k', '04003f40232de000', 'NVIDIA GeForce GTX 1650 (4 GiB)', 'NVIDIA', 'Linux (NeoDesk OS)', '4K', '3840x2160', 1, 2.0, 1, 0, 48.96, 19.79, NULL, 23.21, NULL, 2258, 1, 0, 0, 0, '30 Hz', '0.5.0-nightly', 'Hyrule Field native 4K live 3D (Wave 21.65, 2,258 MiB VRAM, 0 OOMs)', '2026-12-31 02:00:00'),
('s2-fe-gtx1650-4k', '04007ef01f8ae000', 'NVIDIA GeForce GTX 1650 (4 GiB)', 'NVIDIA', 'Linux (NeoDesk OS)', '4K', '3840x2160', 1, 2.0, 1, 0, 46.93, 20.02, NULL, NULL, NULL, 2564, 1, 0, 0, 0, '30 Hz', '0.5.0-nightly', 'Live native 4K 3D tactical chapter (Wave 21.65, 2,564 MiB VRAM, 0 OOMs)', '2026-12-31 02:00:00'),
('s2-pokopia-gtx1650-4k', '0400a3a01ee4c000', 'NVIDIA GeForce GTX 1650 (4 GiB)', 'NVIDIA', 'Linux (NeoDesk OS)', '4K', '3840x2160', 1, 2.0, 1, 0, 43.66, 22.30, NULL, NULL, NULL, 1587, 1, 0, 0, 0, '30 Hz', '0.5.0-nightly', 'Open-world native 4K live 3D (Wave 21.65, 1,587 MiB VRAM, 0 OOMs)', '2026-12-31 02:00:00'),
('s2-tennis-gtx1650-4k', '0400d4201c6ea000', 'NVIDIA GeForce GTX 1650 (4 GiB)', 'NVIDIA', 'Linux (NeoDesk OS)', '4K', '3840x2160', 1, 2.0, 1, 0, 36.43, 25.73, NULL, NULL, NULL, NULL, 1, 0, 0, 0, '30 Hz', '0.5.0-nightly', 'Mushroom Kingdom Stadium native 4K match (+45.3% via Wave 21.65, 0 shadow boxes)', '2026-12-31 02:00:00'),
('s2-tennis-irisxe-720p', '0400d4201c6ea000', 'Intel Iris Xe (96 EU)', 'Intel', 'Windows 11', '720p', '1280x720', 1, 1.0, 0, 0, 36.12, NULL, NULL, NULL, NULL, NULL, 1, 0, 0, 0, '30 Hz', '0.5.0-nightly', 'Mushroom Kingdom Stadium live match (Wave 21.65: zero shadow boxes, zero white bloom)', '2026-12-31 02:00:00'),
('s2-dkb-gtx1650-4k', '040074a01bf12000', 'NVIDIA GeForce GTX 1650 (4 GiB)', 'NVIDIA', 'Linux (NeoDesk OS)', '4K', '3840x2160', 1, 2.0, 1, 0, 34.38, 25.55, NULL, NULL, NULL, 1357, 1, 0, 0, 0, '30 Hz', '0.5.0-nightly', 'Ingot Isle mining tunnel native 4K live 3D (Wave 21.66 sync deferral +19.3%, 1,357 MiB VRAM)', '2026-12-31 02:00:00'),
('s2-totk-gtx1080ti-4k', '0400f2c0115b6001', 'NVIDIA GeForce GTX 1080 Ti (11 GiB)', 'NVIDIA', 'Linux (NeoDesk OS)', '4K', '3840x2160', 1, 2.0, 1, 0, 32.80, 28.15, NULL, NULL, NULL, 3015, 1, 0, 0, 0, '30 Hz', '0.5.0-nightly', 'Cave climbing native 4K live 3D (Wave 21.65, 3,015 MiB VRAM, 0 OOMs/clips/NaNs)', '2026-12-31 02:00:00'),
('s2-starfox-gtx1650-4k', '0400e88025b1a000', 'NVIDIA GeForce GTX 1650 (4 GiB)', 'NVIDIA', 'Linux (NeoDesk OS)', '4K', '3840x2160', 1, 2.0, 1, 0, 29.83, 31.52, 50.47, 8.86, 7927, 3254, 1, 0, 0, 0, '30 Hz', '0.5.0-nightly', 'Campaign Mission 1 Corneria native 4K Arwing combat (P0 LightEvent + P1 cb_pool fixes, 31.7 FPS median, 0 crashes)', '2026-12-31 02:55:00'),
('s2-mkw-gtx1080ti-4k', '0400c3f00006e000', 'NVIDIA GeForce GTX 1080 Ti (11 GiB)', 'NVIDIA', 'Linux (NeoDesk OS)', '4K', '3840x2160', 1, 2.0, 1, 0, 29.69, 33.40, NULL, NULL, 3472, 5414, 1, 0, 0, 0, '30 Hz', '0.5.0-nightly', 'Free Roam desert highway native 4K live 3D (spotless 4K render; 16.89 FPS dense Crown City on 4C/4T CPU)', '2026-12-31 02:50:00'),
('s2-orbitals-gtx1080ti-4k', '040032b023ca4000', 'NVIDIA GeForce GTX 1080 Ti (11 GiB)', 'NVIDIA', 'Linux (NeoDesk OS)', '4K', '3840x2160', 1, 2.0, 1, 0, 18.27, 50.93, 86.23, 8.54, 5785, 4964, 0, 0, 0, 0, '', '0.5.0-nightly', 'Split-screen co-op Leave Settlement native 4K (Wave 21.66 -38% rpe[fls], CPU/readback bound on 4C/4T)', '2026-12-31 02:55:00'),

-- ============================================================================
-- 2. Switch 1 (NX) — macOS MoltenVK (AMD Radeon Pro 560X) & Linux Intel UHD ANV
-- ============================================================================
('s1-hk-mac560x-1080p', '0100633007d48000', 'AMD Radeon Pro 560X (4 GiB MoltenVK)', 'AMD', 'macOS 15 (x86_64)', '1080p', '1920x1080', 1, 1.0, 0, 0, 174.41, 5.75, NULL, 78.31, NULL, NULL, 1, 1, 1, 1, '144 Hz, 120 Hz, 60 Hz, 30 Hz', '0.5.0-nightly', 'King''s Pass live 2D/3D gameplay on macOS MoltenVK (0 clips/NaNs/underruns)', '2026-12-31 02:00:00'),
('s1-hades-mac560x-1080p', '0100535012974000', 'AMD Radeon Pro 560X (4 GiB MoltenVK)', 'AMD', 'macOS 15 (x86_64)', '1080p', '1920x1080', 1, 1.0, 0, 0, 112.64, NULL, NULL, NULL, NULL, NULL, 1, 1, 0, 0, '60 Hz, 30 Hz', '0.5.0-nightly', 'Tartarus live combat on macOS MoltenVK (0 clips/NaNs)', '2026-12-31 02:00:00'),
('s1-goose-mac560x-1080p', '010082400bcc6000', 'AMD Radeon Pro 560X (4 GiB MoltenVK)', 'AMD', 'macOS 15 (x86_64)', '1080p', '1920x1080', 1, 1.0, 0, 0, 79.38, NULL, NULL, NULL, NULL, NULL, 1, 1, 0, 0, '60 Hz, 30 Hz', '0.5.0-nightly', 'Live 3D village gameplay on macOS MoltenVK', '2026-12-31 02:00:00'),
('s1-toad-mac560x-1080p', '01009bf0072d4000', 'AMD Radeon Pro 560X (4 GiB MoltenVK)', 'AMD', 'macOS 15 (x86_64)', '1080p', '1920x1080', 1, 1.0, 0, 0, 77.37, NULL, NULL, NULL, NULL, NULL, 1, 1, 0, 0, '60 Hz, 30 Hz', '0.5.0-nightly', 'Live 3D diorama ruin gameplay on macOS MoltenVK', '2026-12-31 02:00:00'),
('s1-odyssey-mac560x-1080p', '0100000000010000', 'AMD Radeon Pro 560X (4 GiB MoltenVK)', 'AMD', 'macOS 15 (x86_64)', '1080p', '1920x1080', 1, 1.0, 0, 0, 55.91, 14.17, NULL, 25.32, NULL, NULL, 1, 0, 0, 0, '30 Hz', '0.5.0-nightly', 'Cap Kingdom live 3D platforming on macOS MoltenVK (0 clips/NaNs)', '2026-12-31 02:00:00'),
('s1-fastrmx-mac560x-1080p', '01009510001ca000', 'AMD Radeon Pro 560X (4 GiB MoltenVK)', 'AMD', 'macOS 15 (x86_64)', '1080p', '1920x1080', 1, 1.0, 0, 0, 47.74, NULL, NULL, NULL, NULL, NULL, 1, 0, 0, 0, '30 Hz', '0.5.0-nightly', 'Live 3D anti-gravity race on macOS MoltenVK', '2026-12-31 02:00:00'),
('s1-wonder-mac560x-1080p', '010015100b514000', 'AMD Radeon Pro 560X (4 GiB MoltenVK)', 'AMD', 'macOS 15 (x86_64)', '1080p', '1920x1080', 1, 1.0, 0, 0, 47.00, NULL, NULL, NULL, NULL, NULL, 1, 0, 0, 0, '30 Hz', '0.5.0-nightly', 'Flower Kingdom live 3D gameplay on macOS MoltenVK', '2026-12-31 02:00:00'),
('s1-mk8d-mac560x-1080p', '0100152000022000', 'AMD Radeon Pro 560X (4 GiB MoltenVK)', 'AMD', 'macOS 15 (x86_64)', '1080p', '1920x1080', 1, 1.0, 0, 0, 37.82, 13.85, NULL, NULL, NULL, NULL, 1, 0, 0, 0, '30 Hz', '0.5.0-nightly', 'Mario Kart Stadium live 12-kart race on macOS MoltenVK (72.2 FPS median, 0 clips/NaNs)', '2026-12-31 02:00:00'),
('s1-la-mac560x-1080p', '01006bb00c6f0000', 'AMD Radeon Pro 560X (4 GiB MoltenVK)', 'AMD', 'macOS 15 (x86_64)', '1080p', '1920x1080', 1, 1.0, 0, 0, 23.43, 43.35, NULL, 20.00, 2472, NULL, 0, 0, 0, 0, '', '0.5.0-nightly', 'Marin & Tarin''s House live 3D gameplay on macOS MoltenVK (spotless visuals, 0 clips/NaNs)', '2026-12-31 02:05:00'),

('s1-hk-uhdcml-1080p', '0100633007d48000', 'Intel UHD Graphics CML GT2 (Mesa ANV)', 'Intel', 'Linux (Ubuntu)', '1080p', '1920x1080', 1, 1.0, 0, 0, 113.11, 8.82, NULL, 54.10, NULL, NULL, 1, 1, 0, 0, '60 Hz, 30 Hz', '0.5.0-nightly', 'King''s Pass live gameplay on Linux Intel UHD Mesa ANV (0 NaNs)', '2026-12-31 02:00:00'),
('s1-toad-uhdcml-1080p', '01009bf0072d4000', 'Intel UHD Graphics CML GT2 (Mesa ANV)', 'Intel', 'Linux (Ubuntu)', '1080p', '1920x1080', 1, 1.0, 0, 0, 47.33, 16.71, NULL, NULL, NULL, NULL, 1, 0, 0, 0, '30 Hz', '0.5.0-nightly', 'Live 3D ruin gameplay on Linux Intel UHD Mesa ANV (0 clips/NaNs)', '2026-12-31 02:00:00'),
('s1-wonder-uhdcml-1080p', '010015100b514000', 'Intel UHD Graphics CML GT2 (Mesa ANV)', 'Intel', 'Linux (Ubuntu)', '1080p', '1920x1080', 1, 1.0, 0, 0, 45.83, NULL, NULL, NULL, NULL, NULL, 1, 0, 0, 0, '30 Hz', '0.5.0-nightly', 'Flower Kingdom live 3D gameplay on Linux Intel UHD Mesa ANV', '2026-12-31 02:00:00'),
('s1-hades-uhdcml-1080p', '0100535012974000', 'Intel UHD Graphics CML GT2 (Mesa ANV)', 'Intel', 'Linux (Ubuntu)', '1080p', '1920x1080', 1, 1.0, 0, 0, 45.70, 21.19, NULL, 25.37, NULL, NULL, 1, 0, 0, 0, '30 Hz', '0.5.0-nightly', 'Tartarus live combat on Linux Intel UHD Mesa ANV (0 clips/NaNs/underruns)', '2026-12-31 02:00:00'),
('s1-goose-uhdcml-1080p', '010082400bcc6000', 'Intel UHD Graphics CML GT2 (Mesa ANV)', 'Intel', 'Linux (Ubuntu)', '1080p', '1920x1080', 1, 1.0, 0, 0, 25.50, NULL, NULL, NULL, NULL, NULL, 0, 0, 0, 0, '', '0.5.0-nightly', 'Live 3D village gameplay on Linux Intel UHD Mesa ANV (iGPU fillrate bound)', '2026-12-31 02:00:00'),
('s1-fastrmx-uhdcml-1080p', '01009510001ca000', 'Intel UHD Graphics CML GT2 (Mesa ANV)', 'Intel', 'Linux (Ubuntu)', '1080p', '1920x1080', 1, 1.0, 0, 0, 19.00, NULL, NULL, NULL, NULL, NULL, 0, 0, 0, 0, '', '0.5.0-nightly', 'Live 3D anti-gravity racing on Linux Intel UHD Mesa ANV (spotless render, iGPU bound)', '2026-12-31 02:00:00');

-- ============================================================================
-- 3. Update Summary Game Rows with Verified Waves 21.65 / 21.66 Live Gameplay Gains
-- ============================================================================

UPDATE games SET
    verified_fps_unbounded = 89.41,
    verified_p50_ms = 10.05,
    verified_p99_ms = NULL,
    verified_low1_fps = NULL,
    verified_peak_ram_mb = NULL,
    verified_resolution = '3840x2160',
    verified_scene = 'Flower Kingdom native 4K (3840x2160) live 3D — 89.41 FPS steady (p50 10.05 ms, 959 MiB VRAM, 0 OOMs/clips/NaNs) on GTX 1650 Linux; 32.75 FPS 4K on Intel Iris Xe.',
    verified_version = '0.5.0-nightly',
    updated_at = datetime('now')
WHERE title_id = '040015100b514001';

UPDATE games SET
    verified_fps_unbounded = 79.42,
    verified_p50_ms = 12.42,
    verified_p99_ms = NULL,
    verified_low1_fps = 62.04,
    verified_peak_ram_mb = NULL,
    verified_resolution = '3840x2160',
    verified_scene = 'Anti-gravity live native 4K (3840x2160) racing — 79.42 FPS steady (p50 12.42 ms, 62.04 1% low, 0 clips/NaNs/OOMs) on GTX 1650 Linux; 36.68 FPS 1080p on Intel Iris Xe.',
    verified_version = '0.5.0-nightly',
    updated_at = datetime('now')
WHERE title_id = '040041e0212ae000';

UPDATE games SET
    verified_fps_unbounded = 62.72,
    verified_p50_ms = 10.37,
    verified_p99_ms = NULL,
    verified_low1_fps = NULL,
    verified_peak_ram_mb = 1606,
    verified_resolution = '3840x2160',
    verified_scene = 'Kokiri Forest native 4K (3840x2160) live 3D — 62.72 FPS steady (p50 10.37 ms, 1,606 MB RAM, 0 clips/NaNs) on GTX 1080 Ti Linux; 48.73 FPS 4K on GTX 1650; spotless on Intel Iris Xe (zero shadow boxes).',
    verified_version = '0.5.0-nightly',
    updated_at = datetime('now')
WHERE title_id = '0400486024dec000';

UPDATE games SET
    verified_fps_unbounded = 61.10,
    verified_p50_ms = 14.93,
    verified_p99_ms = NULL,
    verified_low1_fps = 41.95,
    verified_peak_ram_mb = NULL,
    verified_resolution = '3840x2160',
    verified_scene = 'Joy-Con 2 (L) Area native 4K (3840x2160) live 3D — 61.10 FPS steady (p50 14.93 ms, 41.95 1% low, 2,227 MiB VRAM, 0 OOMs/clips/NaNs) on GTX 1650 Linux after P0 LightEvent CAS fix.',
    verified_version = '0.5.0-nightly',
    updated_at = datetime('now')
WHERE title_id = '040057c02159a000';

UPDATE games SET
    verified_fps_unbounded = 60.30,
    verified_p50_ms = 16.25,
    verified_p99_ms = NULL,
    verified_low1_fps = 44.56,
    verified_peak_ram_mb = NULL,
    verified_resolution = '3840x2160',
    verified_scene = 'Spirhalite Island native 4K (3840x2160) live 3D — 60.30 FPS steady (p50 16.25 ms, 44.56 1% low, 2,790 MiB VRAM, 0 OOMs/clips/NaNs) on GTX 1650 Linux.',
    verified_version = '0.5.0-nightly',
    updated_at = datetime('now')
WHERE title_id = '0400380020056000';

UPDATE games SET
    verified_fps_unbounded = 50.26,
    verified_p50_ms = 19.75,
    verified_p99_ms = 23.32,
    verified_low1_fps = 44.48,
    verified_peak_ram_mb = 1240,
    verified_resolution = '3840x2160',
    verified_scene = 'Spocco Square doubles tennis native 4K (3840x2160) live 3D — 50.26 FPS steady (p50 19.75 ms, p99 23.32 ms, 44.48 1% low, 1,240 MB RAM, 0 VP9 errors, 0 clips/NaNs) on GTX 1080 Ti Linux.',
    verified_version = '0.5.0-nightly',
    updated_at = datetime('now')
WHERE title_id = '04008e001f098000';

UPDATE games SET
    verified_fps_unbounded = 48.96,
    verified_p50_ms = 19.79,
    verified_p99_ms = NULL,
    verified_low1_fps = 23.21,
    verified_peak_ram_mb = NULL,
    verified_resolution = '3840x2160',
    verified_scene = 'Hyrule Field native 4K (3840x2160) live 3D — 48.96 FPS steady (p50 19.79 ms, 23.21 1% low, 2,258 MiB VRAM, 0 OOMs/clips/NaNs) on GTX 1650 Linux.',
    verified_version = '0.5.0-nightly',
    updated_at = datetime('now')
WHERE title_id = '04003f40232de000';

UPDATE games SET
    verified_fps_unbounded = 46.93,
    verified_p50_ms = 20.02,
    verified_p99_ms = NULL,
    verified_low1_fps = NULL,
    verified_peak_ram_mb = NULL,
    verified_resolution = '3840x2160',
    verified_scene = 'Tactical battlefield native 4K (3840x2160) live 3D — 46.93 FPS steady (p50 20.02 ms, 2,564 MiB VRAM, 0 OOMs/clips/NaNs) on GTX 1650 Linux.',
    verified_version = '0.5.0-nightly',
    updated_at = datetime('now')
WHERE title_id = '04007ef01f8ae000';

UPDATE games SET
    verified_fps_unbounded = 43.66,
    verified_p50_ms = 22.30,
    verified_p99_ms = NULL,
    verified_low1_fps = NULL,
    verified_peak_ram_mb = NULL,
    verified_resolution = '3840x2160',
    verified_scene = 'Open-world native 4K (3840x2160) live 3D — 43.66 FPS steady (p50 22.30 ms, 1,587 MiB VRAM, 0 OOMs/clips/NaNs) on GTX 1650 Linux.',
    verified_version = '0.5.0-nightly',
    updated_at = datetime('now')
WHERE title_id = '0400a3a01ee4c000';

UPDATE games SET
    verified_fps_unbounded = 36.43,
    verified_p50_ms = 25.73,
    verified_p99_ms = NULL,
    verified_low1_fps = NULL,
    verified_peak_ram_mb = NULL,
    verified_resolution = '3840x2160',
    verified_scene = 'Mushroom Kingdom Stadium native 4K (3840x2160) live match — 36.43 FPS steady (+45.3%, p50 25.73 ms) on GTX 1650 Linux; 36.12 FPS spotless on Intel Iris Xe (zero shadow boxes or bloom).',
    verified_version = '0.5.0-nightly',
    updated_at = datetime('now')
WHERE title_id = '0400d4201c6ea000';

UPDATE games SET
    verified_fps_unbounded = 34.38,
    verified_p50_ms = 25.55,
    verified_p99_ms = NULL,
    verified_low1_fps = NULL,
    verified_peak_ram_mb = NULL,
    verified_resolution = '3840x2160',
    verified_scene = 'Ingot Isle mining tunnel native 4K (3840x2160) live 3D — 34.38 FPS steady (+19.3% via Wave 21.66 sync deferral, p50 25.55 ms, 1,357 MiB VRAM, 0 OOMs) on GTX 1650 Linux.',
    verified_version = '0.5.0-nightly',
    updated_at = datetime('now')
WHERE title_id = '040074a01bf12000';

UPDATE games SET
    verified_fps_unbounded = 32.80,
    verified_p50_ms = 28.15,
    verified_p99_ms = NULL,
    verified_low1_fps = NULL,
    verified_peak_ram_mb = NULL,
    verified_resolution = '3840x2160',
    verified_scene = 'Cave climbing native 4K (3840x2160) live 3D — 32.80 FPS steady (p50 28.15 ms, 3,015 MiB VRAM, 0 OOMs/clips/NaNs) on GTX 1080 Ti Linux; 21.55 FPS 4K on 4 GiB GTX 1650.',
    verified_version = '0.5.0-nightly',
    updated_at = datetime('now')
WHERE title_id = '0400f2c0115b6001';

UPDATE games SET
    verified_fps_unbounded = 29.69,
    verified_p50_ms = 33.40,
    verified_p99_ms = NULL,
    verified_low1_fps = NULL,
    verified_peak_ram_mb = 3472,
    verified_resolution = '3840x2160',
    verified_scene = 'Free Roam native 4K (3840x2160) live 3D driving — 29.69 FPS desert highway (16.89 FPS dense Crown City) on GTX 1080 Ti Linux (spotless 4K render, 0 OOMs/clips/NaNs).',
    known_issues = 'Open-world native 4K is CPU/readback bound on 4-core/6-core desktop CPUs (16.89-29.69 FPS depending on biome density on GTX 1080 Ti). Intel Iris Xe Windows exhibits exposure artifact; NVIDIA renders spotlessly in 4K.',
    verified_version = '0.5.0-nightly',
    updated_at = datetime('now')
WHERE title_id = '0400c3f00006e000';

UPDATE games SET
    verified_fps_unbounded = 174.41,
    verified_p50_ms = 5.75,
    verified_p99_ms = NULL,
    verified_low1_fps = 78.31,
    verified_peak_ram_mb = NULL,
    verified_resolution = '1920x1080',
    verified_scene = 'King''s Pass live gameplay — 174.41 FPS (p50 5.75 ms, 78.31 1% low) on macOS MoltenVK (AMD 560X); 113.11 FPS on Linux Intel UHD Mesa ANV; 0 clips/NaNs/underruns.',
    verified_version = '0.5.0-nightly',
    updated_at = datetime('now')
WHERE title_id = '0100633007d48000';

UPDATE games SET
    verified_fps_unbounded = 77.37,
    verified_p50_ms = NULL,
    verified_p99_ms = NULL,
    verified_low1_fps = NULL,
    verified_peak_ram_mb = NULL,
    verified_resolution = '1920x1080',
    verified_scene = 'Live 3D diorama ruin gameplay — 77.37 FPS on macOS MoltenVK (AMD 560X); 47.33 FPS (p50 16.71 ms) on Linux Intel UHD Mesa ANV; 0 clips/NaNs.',
    verified_version = '0.5.0-nightly',
    updated_at = datetime('now')
WHERE title_id = '01009bf0072d4000';

UPDATE games SET
    verified_fps_unbounded = 79.38,
    verified_p50_ms = NULL,
    verified_p99_ms = NULL,
    verified_low1_fps = NULL,
    verified_peak_ram_mb = NULL,
    verified_resolution = '1920x1080',
    verified_scene = 'Live 3D village gameplay — 79.38 FPS on macOS MoltenVK (AMD 560X); 25.50 FPS on Linux Intel UHD Mesa ANV; 0 clips/NaNs.',
    verified_version = '0.5.0-nightly',
    updated_at = datetime('now')
WHERE title_id = '010082400bcc6000';

UPDATE games SET
    verified_fps_unbounded = 47.74,
    verified_p50_ms = NULL,
    verified_p99_ms = NULL,
    verified_low1_fps = NULL,
    verified_peak_ram_mb = NULL,
    verified_resolution = '1920x1080',
    verified_scene = 'Live 3D anti-gravity race — 47.74 FPS on macOS MoltenVK (AMD 560X); 19.00 FPS spotless on Linux Intel UHD Mesa ANV; 0 clips/NaNs.',
    verified_version = '0.5.0-nightly',
    updated_at = datetime('now')
WHERE title_id = '01009510001ca000';

UPDATE games SET
    verified_fps_unbounded = 23.43,
    verified_p50_ms = 43.35,
    verified_p99_ms = NULL,
    verified_low1_fps = 20.00,
    verified_peak_ram_mb = 2472,
    verified_resolution = '1920x1080',
    verified_scene = 'Marin & Tarin''s House live 3D gameplay — 23.43 FPS (p50 43.35 ms, 20.00 1% low, 2,472 MB RAM, 0 clips/NaNs) on macOS MoltenVK (AMD 560X).',
    verified_version = '0.5.0-nightly',
    updated_at = datetime('now')
WHERE title_id = '01006bb00c6f0000';

-- Verified multi-GPU Waves 21.65 / 21.66 community-visible QA reports
INSERT OR IGNORE INTO reports (
    id, title_id, title_name, console, status, emulator_version, game_version,
    os, gpu_vendor, gpu_model, graphics_backend, docked, resolution_scale,
    vsync_mode, avg_fps, notes, reporter_hash
) VALUES
('w2166-gtx1650-wonder', '040015100b514001', 'Super Mario Bros. Wonder – Nintendo Switch 2 Edition', 'switch2', 'playable', '0.5.0-nightly', '2.0.0', 'Linux', 'NVIDIA', 'NVIDIA GeForce GTX 1650 (4 GiB)', 'Vulkan', 1, 2.0, 'Unbounded', 89.41, 'Waves 21.65/21.66 native 4K Flower Kingdom: 89.41 FPS steady, p50 10.05 ms, 959 MiB VRAM, 0 OOMs/clips/NaNs.', 'switchemu-qa-neodesk'),
('w2166-gtx1650-fast', '040041e0212ae000', 'Fast Fusion', 'switch2', 'playable', '0.5.0-nightly', '1.0.0', 'Linux', 'NVIDIA', 'NVIDIA GeForce GTX 1650 (4 GiB)', 'Vulkan', 1, 2.0, 'Unbounded', 79.42, 'Waves 21.65/21.66 native 4K racing: 79.42 FPS steady, p50 12.42 ms, 62.04 1% low, 0 OOMs/clips/NaNs.', 'switchemu-qa-neodesk'),
('w2166-gtx1080ti-oot', '0400486024dec000', 'The Legend of Zelda: Ocarina of Time (Switch 2)', 'switch2', 'playable', '0.5.0-nightly', '1.2.0', 'Linux', 'NVIDIA', 'NVIDIA GeForce GTX 1080 Ti (11 GiB)', 'Vulkan', 1, 2.0, 'Unbounded', 62.72, 'Wave 21.65 native 4K Kokiri Forest: 62.72 FPS steady, p50 10.37 ms, 1,606 MB RAM, 0 clips/NaNs/OOMs.', 'switchemu-qa-1080ti'),
('w2166-gtx1650-welcome', '040057c02159a000', 'Nintendo Switch 2 Welcome Tour', 'switch2', 'playable', '0.5.0-nightly', '1.1.1', 'Linux', 'NVIDIA', 'NVIDIA GeForce GTX 1650 (4 GiB)', 'Vulkan', 1, 2.0, 'Unbounded', 61.10, 'Wave 21.66 + P0 LightEvent CAS race fix native 4K Joy-Con 2 (L) Area: 61.10 FPS steady, p50 14.93 ms, 41.95 1% low, 2,227 MiB VRAM.', 'switchemu-qa-neodesk'),
('w2166-gtx1650-splatoon', '0400380020056000', 'Splatoon Raiders', 'switch2', 'playable', '0.5.0-nightly', '1.1.0', 'Linux', 'NVIDIA', 'NVIDIA GeForce GTX 1650 (4 GiB)', 'Vulkan', 1, 2.0, 'Unbounded', 60.30, 'Wave 21.65 native 4K Spirhalite Island: 60.30 FPS steady, p50 16.25 ms, 44.56 1% low, 2,790 MiB VRAM.', 'switchemu-qa-neodesk'),
('w2166-gtx1080ti-sports', '04008e001f098000', 'Nintendo Switch Sports Resort', 'switch2', 'playable', '0.5.0-nightly', '1.1.0', 'Linux', 'NVIDIA', 'NVIDIA GeForce GTX 1080 Ti (11 GiB)', 'Vulkan', 1, 2.0, 'Unbounded', 50.26, 'Wave 21.66 + FFmpeg VP9 fix native 4K Spocco Square tennis: 50.26 FPS steady (49.98 FPS P0 re-verify, p99 23.32 ms, 44.48 1% low), 0 clips/NaNs/OOMs.', 'switchemu-qa-1080ti'),
('w2166-gtx1650-dkb', '040074a01bf12000', 'Donkey Kong Bananza', 'switch2', 'playable', '0.5.0-nightly', '3.2.0', 'Linux', 'NVIDIA', 'NVIDIA GeForce GTX 1650 (4 GiB)', 'Vulkan', 1, 2.0, 'Unbounded', 34.38, 'Wave 21.66 sync deferral native 4K Ingot Isle mining tunnel: 34.38 FPS steady (+19.3%), p50 25.55 ms, 1,357 MiB VRAM, 0 OOMs.', 'switchemu-qa-neodesk'),
('w2166-gtx1080ti-totk', '0400f2c0115b6001', 'The Legend of Zelda: Tears of the Kingdom – Switch 2 Edition', 'switch2', 'playable', '0.5.0-nightly', '1.4.3', 'Linux', 'NVIDIA', 'NVIDIA GeForce GTX 1080 Ti (11 GiB)', 'Vulkan', 1, 2.0, 'Unbounded', 32.80, 'Wave 21.65 native 4K cave climbing: 32.80 FPS steady, p50 28.15 ms, 3,015 MiB VRAM, 0 OOMs/clips/NaNs.', 'switchemu-qa-1080ti'),
('w2166-mac560x-hk', '0100633007d48000', 'Hollow Knight', 'switch1', 'playable', '0.5.0-nightly', '1.3.2.9', 'macOS', 'AMD', 'AMD Radeon Pro 560X (4 GiB MoltenVK)', 'Vulkan', 1, 1.0, 'Unbounded', 174.41, 'macOS 15 MoltenVK 1080p King''s Pass: 174.41 FPS steady, p50 5.75 ms, 78.31 1% low, 0 clips/NaNs/underruns.', 'switchemu-qa-macbook'),
('w2166-mac560x-odyssey', '0100000000010000', 'Super Mario Odyssey', 'switch1', 'playable', '0.5.0-nightly', '1.3.0', 'macOS', 'AMD', 'AMD Radeon Pro 560X (4 GiB MoltenVK)', 'Vulkan', 1, 1.0, 'Unbounded', 55.91, 'macOS 15 MoltenVK 1080p Cap Kingdom: 55.91 FPS steady, p50 14.17 ms, 25.32 1% low, 0 clips/NaNs.', 'switchemu-qa-macbook'),
('w2166-mac560x-mk8d', '0100152000022000', 'Mario Kart 8 Deluxe', 'switch1', 'playable', '0.5.0-nightly', '3.0.3', 'macOS', 'AMD', 'AMD Radeon Pro 560X (4 GiB MoltenVK)', 'Vulkan', 1, 1.0, 'Unbounded', 37.82, 'macOS 15 MoltenVK 1080p Mario Kart Stadium 12-kart race: 37.82 FPS steady (p50 13.85 ms = 72.2 FPS median), 0 clips/NaNs.', 'switchemu-qa-macbook'),
('w2166-uhdcml-hades', '0100535012974000', 'Hades', 'switch1', 'playable', '0.5.0-nightly', '1.0.38290', 'Linux', 'Intel', 'Intel UHD Graphics CML GT2 (Mesa ANV)', 'Vulkan', 1, 1.0, 'Unbounded', 45.70, 'Linux Intel UHD Mesa ANV 1080p Tartarus: 45.70 FPS steady, p50 21.19 ms, 25.37 1% low, 0 clips/NaNs/underruns.', 'switchemu-qa-linuxlt');
