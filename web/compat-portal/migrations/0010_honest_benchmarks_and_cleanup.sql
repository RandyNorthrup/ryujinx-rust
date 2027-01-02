-- SPDX-License-Identifier: MIT
-- SwitchEmu Honest Benchmark & Accuracy Cleanup Migration (Waves 21.72-21.81)
-- Corrects every stale, mixed-resolution, or unsynced row across games, game_benchmarks, and reports:
--   1. Synchronizes all 17 Switch 2 (Ounce / .nup) titles with full visually verified Native 4K (3840x2160)
--      telemetry on NVIDIA GTX 1080 Ti (11 GiB) and NVIDIA GTX 1650 (4 GiB) Linux (0 OOMs/clips/NaNs),
--      replacing stale v0.4.0/0009 fields (including honest outdoor Kokiri Forest OoT, Orbitals, Yoshi,
--      Kirby Air Riders, Star Fox, and Wave 21.81 Mario Kart World / TotK / Sports Resort).
--   2. Fixes 9 Switch 1 flagships whose 0007 migration set verified_resolution='3840x2160' while keeping
--      1080p FPS numbers (restoring exact resolution-to-FPS alignment so neither portal nor switchemu.dev
--      ever pairs a 1080p FPS with a 4K label).
--   3. Fixes mismatched p99/low1/jitter/notes on Hades, Luigi's Mansion 3, MK8D, Pokemon Legends: Z-A,
--      DKC: Tropical Freeze (removes unmeasured "Verified 60 FPS" note), and the 5 Wave 21.66 Switch 1 rows.
--   4. Adds verified Waves 21.75-21.78 Switch 1 Linux Intel UHD Mesa ANV 1080p live-gameplay measurements
--      and macOS MoltenVK 720p Link's Awakening measurement.
--   5. Idempotently removes unproven 'perfect' status and fabricated 60.0 FPS placeholders from legacy
--      0.3.0 seed reports (cert-0001-hades .. cert-0005-lego-sw).

-- ============================================================================
-- 1. Switch 2 (Ounce / .nup) — Verified Multi-GPU Native 4K Benchmarks
-- ============================================================================

INSERT OR REPLACE INTO game_benchmarks (
    id, title_id, gpu_tier, gpu_vendor, os, quality_preset, resolution,
    docked, resolution_scale, texture_recompression, auto_tune,
    avg_fps, p50_ms, p95_ms, low1_fps, peak_ram_mb, peak_vram_mb,
    target_30hz_pass, target_60hz_pass, target_120hz_pass, target_144hz_pass,
    recommended_for_hz, emulator_version, scene, measured_at
) VALUES
-- GTX 1080 Ti (11 GiB, Linux Arch, i5-8400, Vulkan 1.4, Native 3840x2160) — All 17 Switch 2 Titles
('s2-wonder-gtx1080ti-4k', '040015100b514001', 'NVIDIA GeForce GTX 1080 Ti (11 GiB)', 'NVIDIA', 'Linux', '4K', '3840x2160', 1, 2.0, 1, 0, 107.11, 8.66, 11.53, 38.35, 5364, 1227, 1, 1, 0, 0, '60 Hz, 30 Hz', '0.5.0-nightly', 'Flower Kingdom native 4K live 3D platforming (38.35 1% low, 1,227 MiB VRAM, 0 OOMs/clips/NaNs)', '2027-01-01 02:00:00'),
('s2-fast-gtx1080ti-4k', '040041e0212ae000', 'NVIDIA GeForce GTX 1080 Ti (11 GiB)', 'NVIDIA', 'Linux', '4K', '3840x2160', 1, 2.0, 1, 0, 83.18, 11.96, 13.31, 69.95, 4467, 4792, 1, 1, 0, 0, '60 Hz, 30 Hz', '0.5.0-nightly', 'Anti-gravity native 4K live racing (69.95 1% low, 1.99 ms jitter, 0 clips/NaNs)', '2027-01-01 02:00:00'),
('s2-fe-gtx1080ti-4k', '04007ef01f8ae000', 'NVIDIA GeForce GTX 1080 Ti (11 GiB)', 'NVIDIA', 'Linux', '4K', '3840x2160', 1, 2.0, 1, 0, 78.07, 11.87, 17.27, 56.08, 4756, 4033, 1, 1, 0, 0, '60 Hz, 30 Hz', '0.5.0-nightly', 'Tactical arena native 4K live 3D (56.08 1% low, 2.22 ms jitter, 0 clips/NaNs)', '2027-01-01 02:00:00'),
('s2-splatoon-gtx1080ti-4k', '0400380020056000', 'NVIDIA GeForce GTX 1080 Ti (11 GiB)', 'NVIDIA', 'Linux', '4K', '3840x2160', 1, 2.0, 1, 0, 64.59, 15.48, 17.64, 52.15, 7531, 3671, 1, 1, 0, 0, '60 Hz, 30 Hz', '0.5.0-nightly', 'Spirhalite Island native 4K live 3D (52.15 1% low, 1.75 ms jitter, 0 clips/NaNs)', '2027-01-01 02:00:00'),
('s2-yoshi-gtx1080ti-4k', '0400245021d2c000', 'NVIDIA GeForce GTX 1080 Ti (11 GiB)', 'NVIDIA', 'Linux', '4K', '3840x2160', 1, 2.0, 1, 0, 59.48, 16.72, 18.76, 48.73, 6762, 5194, 1, 1, 0, 0, '60 Hz, 30 Hz', '0.5.0-nightly', 'Stage 1-1 live native 4K storybook platforming (Ampere BRX fix, 48.73 1% low, 1.35 ms jitter)', '2027-01-01 03:12:00'),
('s2-welcome-gtx1080ti-4k', '040057c02159a000', 'NVIDIA GeForce GTX 1080 Ti (11 GiB)', 'NVIDIA', 'Linux', '4K', '3840x2160', 1, 2.0, 1, 0, 58.92, 16.29, 19.95, 43.78, 6827, 2533, 1, 1, 0, 0, '60 Hz, 30 Hz', '0.5.0-nightly', 'Area A interactive tour native 4K live 3D (43.78 1% low, 2,533 MiB VRAM, 0 clips/NaNs)', '2027-01-01 02:00:00'),
('s2-hw-gtx1080ti-4k', '04003f40232de000', 'NVIDIA GeForce GTX 1080 Ti (11 GiB)', 'NVIDIA', 'Linux', '4K', '3840x2160', 1, 2.0, 1, 0, 58.56, 16.66, 17.86, 48.53, 7108, 2717, 1, 1, 0, 0, '60 Hz, 30 Hz', '0.5.0-nightly', 'Ancient Hyrule forest exploration native 4K live 3D (48.53 1% low, 2,717 MiB VRAM)', '2027-01-01 02:00:00'),
('s2-pokopia-gtx1080ti-4k', '0400a3a01ee4c000', 'NVIDIA GeForce GTX 1080 Ti (11 GiB)', 'NVIDIA', 'Linux', '4K', '3840x2160', 1, 2.0, 1, 0, 58.14, 16.72, 18.94, 39.79, 6349, 2239, 1, 1, 0, 0, '60 Hz, 30 Hz', '0.5.0-nightly', 'Cave exploration native 4K live 3D (39.79 1% low, 2,239 MiB VRAM, 0 clips/NaNs)', '2027-01-01 02:00:00'),
('s2-sports-gtx1080ti-4k', '04008e001f098000', 'NVIDIA GeForce GTX 1080 Ti (11 GiB)', 'NVIDIA', 'Linux', '4K', '3840x2160', 1, 2.0, 1, 0, 54.58, 18.26, 20.37, 43.09, 2774, 6131, 1, 0, 0, 0, '30 Hz', '0.5.0-nightly', 'Spocco Square doubles tennis native 4K live 3D (43.09 1% low, 1.65 ms jitter, 0 clips/NaNs)', '2027-01-01 02:00:00'),
('s2-tennis-gtx1080ti-4k', '0400d4201c6ea000', 'NVIDIA GeForce GTX 1080 Ti (11 GiB)', 'NVIDIA', 'Linux', '4K', '3840x2160', 1, 2.0, 1, 0, 51.52, 17.53, 26.86, 17.27, 2821, 2841, 1, 0, 0, 0, '30 Hz', '0.5.0-nightly', 'Mushroom Kingdom Stadium native 4K rally (17.53 ms p50, 2,841 MiB VRAM, 0 shadow boxes)', '2027-01-01 02:00:00'),
('s2-kirby-gtx1080ti-4k', '040077201be50000', 'NVIDIA GeForce GTX 1080 Ti (11 GiB)', 'NVIDIA', 'Linux', '4K', '3840x2160', 1, 2.0, 1, 0, 48.70, 17.16, 31.34, 23.82, 10705, 3426, 1, 0, 0, 0, '30 Hz', '0.5.0-nightly', 'Floria Fields unpaused live Lap 2/3 Warp Star racing native 4K (23.82 1% low, 3,426 MiB VRAM)', '2027-01-01 04:13:00'),
('s2-totk-gtx1080ti-4k', '0400f2c0115b6001', 'NVIDIA GeForce GTX 1080 Ti (11 GiB)', 'NVIDIA', 'Linux', '4K', '3840x2160', 1, 2.0, 1, 0, 32.77, 29.17, 34.88, 14.29, 10337, 3690, 1, 0, 0, 0, '30 Hz', '0.5.0-nightly', 'Beneath Hyrule Castle cave climbing native 4K live 3D (29.17 ms p50, 3,690 MiB VRAM, 0 clips/NaNs)', '2027-01-01 02:00:00'),
('s2-dkb-gtx1080ti-4k', '040074a01bf12000', 'NVIDIA GeForce GTX 1080 Ti (11 GiB)', 'NVIDIA', 'Linux', '4K', '3840x2160', 1, 2.0, 1, 0, 30.57, 29.15, 49.18, 11.18, 8586, 3170, 1, 0, 0, 0, '30 Hz', '0.5.0-nightly', 'Ingot Isle mining tunnel native 4K live 3D (cold PPTC rebuild, 29.15 ms p50, 3,170 MiB VRAM)', '2027-01-01 02:00:00'),
('s2-starfox-gtx1080ti-4k', '0400e88025b1a000', 'NVIDIA GeForce GTX 1080 Ti (11 GiB)', 'NVIDIA', 'Linux', '4K', '3840x2160', 1, 2.0, 1, 0, 30.15, 31.61, 41.40, 8.54, 6997, 5601, 1, 0, 0, 0, '30 Hz', '0.5.0-nightly', 'Corneria Campaign Mission 1 Arwing combat native 4K live 3D (0 crashes/OOMs/clips/NaNs)', '2027-01-01 02:00:00'),
('s2-oot-gtx1080ti-4k', '0400486024dec000', 'NVIDIA GeForce GTX 1080 Ti (11 GiB)', 'NVIDIA', 'Linux', '4K', '3840x2160', 1, 2.0, 1, 0, 26.72, 34.78, 56.75, 11.05, 11129, 6616, 0, 0, 0, 0, '', '0.5.0-nightly', 'Outdoor Kokiri Forest native 4K live 3D warm (Wave 21.81, spotless shadows, 0 clips/NaNs/OOMs)', '2027-01-01 16:42:00'),
('s2-orbitals-gtx1080ti-4k', '040032b023ca4000', 'NVIDIA GeForce GTX 1080 Ti (11 GiB)', 'NVIDIA', 'Linux', '4K', '3840x2160', 1, 2.0, 1, 0, 22.27, 40.53, 65.24, 10.92, 6342, 6226, 0, 0, 0, 0, '', '0.5.0-nightly', 'Split-screen co-op Leave Settlement native 4K warm (Wave 21.81; 25.88 FPS Pass 1 airlock, 0 clips/NaNs)', '2027-01-01 16:48:00'),
('s2-mkw-gtx1080ti-4k', '0400c3f00006e000', 'NVIDIA GeForce GTX 1080 Ti (11 GiB)', 'NVIDIA', 'Linux', '4K', '3840x2160', 1, 2.0, 1, 0, 21.43, 46.04, 55.92, 14.12, 13111, 6637, 0, 0, 0, 0, '', '0.5.0-nightly', 'Dense Royal Patisserie / Crown City highway Free Roam native 4K warm (Wave 21.81, 0 OOMs/clips/NaNs)', '2027-01-01 16:38:00'),
('s2-mkw-gtx1080ti-4k-canyon', '0400c3f00006e000', 'NVIDIA GeForce GTX 1080 Ti (11 GiB)', 'NVIDIA', 'Linux', '4K', '3840x2160', 1, 2.0, 1, 0, 31.50, 30.27, 40.51, 15.47, 11517, 7434, 1, 0, 0, 0, '30 Hz', '0.5.0-nightly', 'Open canyon & water jet-ski Free Roam native 4K (Wave 21.81 Pass 1, 0 OOMs/clips/NaNs)', '2027-01-01 16:32:00'),

-- Updated GTX 1650 (4 GiB VRAM, Linux) Native 4K Wave 21.81 runs (0 OOMs/clips/NaNs)
('s2-sports-gtx1650-4k', '04008e001f098000', 'NVIDIA GeForce GTX 1650 (4 GiB)', 'NVIDIA', 'Linux', '4K', '3840x2160', 1, 2.0, 1, 0, 29.25, 34.15, 34.80, 27.94, 1462, 3136, 1, 0, 0, 0, '30 Hz', '0.5.0-nightly', 'Spocco Square doubles tennis native 4K live 3D (Wave 21.81, 1.27 ms jitter, 3,136 MiB VRAM, 0 OOMs)', '2027-01-01 16:51:00'),
('s2-totk-gtx1650-4k', '0400f2c0115b6001', 'NVIDIA GeForce GTX 1650 (4 GiB)', 'NVIDIA', 'Linux', '4K', '3840x2160', 1, 2.0, 1, 0, 26.37, 34.12, 51.62, 11.41, 5996, 1987, 0, 0, 0, 0, '', '0.5.0-nightly', 'Beneath Hyrule Castle cave climbing native 4K (Wave 21.81, 1,987 MiB VRAM, 0 OOMs/clips/NaNs)', '2027-01-01 16:42:00'),
('s2-mkw-gtx1650-4k', '0400c3f00006e000', 'NVIDIA GeForce GTX 1650 (4 GiB)', 'NVIDIA', 'Linux', '4K', '3840x2160', 1, 2.0, 1, 0, 19.27, 49.29, 66.13, 9.90, 11295, 3589, 0, 0, 0, 0, '', '0.5.0-nightly', 'Mario Bros. Circuit Free Roam native 4K (Wave 21.81, +40% vs W21.80, 3,589 MiB VRAM, 0 OOMs)', '2027-01-01 16:38:00'),
('s2-oot-gtx1650-4k', '0400486024dec000', 'NVIDIA GeForce GTX 1650 (4 GiB)', 'NVIDIA', 'Linux', '4K', '3840x2160', 1, 2.0, 1, 0, 48.73, 12.92, NULL, 14.17, 6036, 780, 1, 0, 0, 0, '30 Hz', '0.5.0', 'Early indoor/treehouse area native 4K (heavy outdoor Kokiri Forest is 26.72 FPS on GTX 1080 Ti)', '2026-12-25 16:00:00'),

-- ============================================================================
-- 2. Switch 1 (NX) — Verified Linux Intel UHD Mesa ANV & macOS MoltenVK Runs
-- ============================================================================
('s1-yugioh-uhdcml-1080p', '010022400be5a000', 'Intel UHD Graphics CML GT2 (Mesa ANV)', 'Intel', 'Linux (Ubuntu)', '1080p', '1920x1080', 1, 1.0, 0, 0, 185.76, NULL, NULL, NULL, NULL, NULL, 1, 1, 1, 1, '144 Hz, 120 Hz, 60 Hz, 30 Hz', '0.5.0-nightly', 'Live duel gameplay at 1080p on Linux Intel UHD Mesa ANV (0 clips/NaNs)', '2027-01-01 05:00:00'),
('s1-mpr-uhdcml-1080p', '010012101468c000', 'Intel UHD Graphics CML GT2 (Mesa ANV)', 'Intel', 'Linux (Ubuntu)', '1080p', '1920x1080', 1, 1.0, 0, 0, 56.16, 16.40, NULL, NULL, NULL, NULL, 1, 0, 0, 0, '30 Hz', '0.5.0-nightly', 'Frigate Orpheon 1st-person combat at 1080p on Linux Intel UHD Mesa ANV (0 clips/NaNs)', '2027-01-01 05:00:00'),
('s1-diablo3-uhdcml-1080p', '01001b300b9be000', 'Intel UHD Graphics CML GT2 (Mesa ANV)', 'Intel', 'Linux (Ubuntu)', '1080p', '1920x1080', 1, 1.0, 0, 0, 49.24, 20.25, NULL, NULL, NULL, NULL, 1, 0, 0, 0, '30 Hz', '0.5.0-nightly', 'New Tristram live 1080p gameplay on Linux Intel UHD Mesa ANV (0 clips/NaNs)', '2027-01-01 05:00:00'),
('s1-ori-uhdcml-1080p', '010061d00db74000', 'Intel UHD Graphics CML GT2 (Mesa ANV)', 'Intel', 'Linux (Ubuntu)', '1080p', '1920x1080', 1, 1.0, 0, 0, 46.20, 20.63, NULL, NULL, NULL, NULL, 1, 0, 0, 0, '30 Hz', '0.5.0-nightly', 'Rainy forest live platforming at 1080p on Linux Intel UHD Mesa ANV (0 clips/NaNs)', '2027-01-01 05:00:00'),
('s1-kirbysa-uhdcml-1080p', '01007e3006dda000', 'Intel UHD Graphics CML GT2 (Mesa ANV)', 'Intel', 'Linux (Ubuntu)', '1080p', '1920x1080', 1, 1.0, 0, 0, 39.06, 16.68, NULL, NULL, NULL, NULL, 1, 0, 0, 0, '30 Hz', '0.5.0-nightly', 'Stage 1-1 Green Greens live 1080p gameplay on Linux Intel UHD Mesa ANV (60 FPS median, 0 clips/NaNs)', '2027-01-01 05:00:00'),
('s1-mk8d-uhdcml-1080p', '0100152000022000', 'Intel UHD Graphics CML GT2 (Mesa ANV)', 'Intel', 'Linux (Ubuntu)', '1080p', '1920x1080', 1, 1.0, 0, 0, 38.83, 24.99, NULL, NULL, NULL, NULL, 1, 0, 0, 0, '30 Hz', '0.5.0-nightly', 'Anti-gravity live 12-kart race at 1080p on Linux Intel UHD Mesa ANV (0 clips/NaNs)', '2027-01-01 05:00:00'),
('s1-kirbyrtdl-uhdcml-1080p', '01006b601380e000', 'Intel UHD Graphics CML GT2 (Mesa ANV)', 'Intel', 'Linux (Ubuntu)', '1080p', '1920x1080', 1, 1.0, 0, 0, 30.41, NULL, NULL, NULL, NULL, NULL, 1, 0, 0, 0, '30 Hz', '0.5.0-nightly', 'Live 1080p platforming gameplay on Linux Intel UHD Mesa ANV (0 clips/NaNs)', '2027-01-01 05:00:00'),
('s1-la-mac560x-720p', '01006bb00c6f0000', 'AMD Radeon Pro 560X (4 GiB MoltenVK)', 'AMD', 'macOS 15 (x86_64)', '720p', '1280x720', 0, 1.0, 0, 0, 44.81, 22.53, NULL, 39.06, NULL, NULL, 1, 0, 0, 0, '30 Hz', '0.5.0-nightly', 'Marin & Tarin''s House handheld 720p live 3D on macOS MoltenVK (39.06 1% low, 2.29 ms jitter, 0 clips/NaNs)', '2027-01-01 01:00:00'),
-- Clarify Pokemon Legends: Z-A 1080p benchmark scene honestly
('s1-plza-irisxe-1080p', '0100f43008c44000', 'Intel Iris Xe (96 EU)', 'Intel', 'Windows 11', '1080p', '1920x1080', 1, 1.0, 0, 0, 93.77, 10.46, 16.49, 60.63, NULL, NULL, 1, 1, 0, 0, '60 Hz, 30 Hz', '0.5.0', '3D Character Creator / Train Interior 1080p (lightweight indoor scene; outdoor Lumiose City measured at 16.21 FPS 4K)', '2026-12-25 15:00:00');

-- ============================================================================
-- 3. Synchronize All 17 Switch 2 Summary Rows (Full Coherent GTX 1080 Ti 4K Telemetry)
-- ============================================================================

UPDATE games SET
    verified_fps_unbounded = 107.11,
    verified_p50_ms = 8.66,
    verified_p99_ms = 26.07,
    verified_low1_fps = 38.35,
    verified_jitter_ms = 4.75,
    verified_peak_ram_mb = 5364,
    verified_resolution = '3840x2160',
    verified_scene = 'Flower Kingdom native 4K (3840x2160) live 3D platforming — 107.11 FPS steady (p50 8.66 ms, 38.35 1% low, 1,227 MiB VRAM) on GTX 1080 Ti Linux; 89.41 FPS 4K on GTX 1650 (4 GiB); 32.75 FPS 4K on Intel Iris Xe; 0 OOMs/clips/NaNs.',
    notes = 'Playable well above 60 FPS in native 4K (3840x2160) on both GTX 1080 Ti (107.11 FPS steady, 1,227 MiB VRAM) and 4 GiB GTX 1650 (89.41 FPS, 959 MiB VRAM), plus 32.75 FPS at 4K on Intel Iris Xe, with clean audio (clips=0, nans=0).',
    known_issues = 'Full end-to-end campaign playthrough not yet certified.',
    verified_version = '0.5.0-nightly',
    updated_at = datetime('now')
WHERE title_id = '040015100b514001';

UPDATE games SET
    verified_fps_unbounded = 83.18,
    verified_p50_ms = 11.96,
    verified_p99_ms = 14.29,
    verified_low1_fps = 69.95,
    verified_jitter_ms = 1.99,
    verified_peak_ram_mb = 4467,
    verified_resolution = '3840x2160',
    verified_scene = 'Anti-gravity live native 4K (3840x2160) racing — 83.18 FPS steady (p50 11.96 ms, 69.95 1% low, 1.99 ms jitter) on GTX 1080 Ti Linux; 79.42 FPS (62.04 1% low) on GTX 1650; 36.68 FPS 1080p on Iris Xe; 0 clips/NaNs/OOMs.',
    notes = 'Playable above 60 FPS even on 1% lows in native 4K (3840x2160) on both GTX 1080 Ti (83.18 FPS, 69.95 1% low, 1.99 ms jitter) and 4 GiB GTX 1650 (79.42 FPS, 62.04 1% low), with clean audio (clips=0, nans=0).',
    known_issues = 'Native 4K deferred post-processing is GPU-bound on integrated iGPUs (use 1080p on Iris Xe); full championship playthrough not yet certified.',
    verified_version = '0.5.0-nightly',
    updated_at = datetime('now')
WHERE title_id = '040041e0212ae000';

UPDATE games SET
    verified_fps_unbounded = 78.07,
    verified_p50_ms = 11.87,
    verified_p99_ms = 17.83,
    verified_low1_fps = 56.08,
    verified_jitter_ms = 2.22,
    verified_peak_ram_mb = 4756,
    verified_resolution = '3840x2160',
    verified_scene = 'Live tactical arena native 4K (3840x2160) 3D — 78.07 FPS steady (p50 11.87 ms, 56.08 1% low, 2.22 ms jitter, 4,033 MiB VRAM) on GTX 1080 Ti Linux; 46.93 FPS 4K on GTX 1650; 39.33 FPS 1080p on Iris Xe; 0 clips/NaNs/OOMs.',
    notes = 'Playable above 60 FPS in native 4K (3840x2160) on GTX 1080 Ti (78.07 FPS, 56.08 1% low) and 46.93 FPS at 4K on 4 GiB GTX 1650, with libdav1d AV1 cutscenes, crisp shared fonts, and spotless audio (clips=0, nans=0).',
    known_issues = 'Full multi-chapter campaign playthrough not yet certified.',
    verified_version = '0.5.0-nightly',
    updated_at = datetime('now')
WHERE title_id = '04007ef01f8ae000';

UPDATE games SET
    verified_fps_unbounded = 64.59,
    verified_p50_ms = 15.48,
    verified_p99_ms = 19.18,
    verified_low1_fps = 52.15,
    verified_jitter_ms = 1.75,
    verified_peak_ram_mb = 7531,
    verified_resolution = '3840x2160',
    verified_scene = 'Spirhalite Island native 4K (3840x2160) live 3D — 64.59 FPS steady (p50 15.48 ms, 52.15 1% low, 1.75 ms jitter, 3,671 MiB VRAM) on GTX 1080 Ti Linux; 60.30 FPS 4K on GTX 1650; 0 OOMs/clips/NaNs.',
    notes = 'Playable above 60 FPS in native 4K (3840x2160) on both GTX 1080 Ti (64.59 FPS, 1.75 ms jitter) and 4 GiB GTX 1650 (60.30 FPS, 44.56 1% low) with sRGB-to-Linear upscaler fix and clean audio (clips=0, nans=0).',
    known_issues = 'Full campaign playthrough not yet certified.',
    verified_version = '0.5.0-nightly',
    updated_at = datetime('now')
WHERE title_id = '0400380020056000';

UPDATE games SET
    verified_fps_unbounded = 59.48,
    verified_p50_ms = 16.72,
    verified_p99_ms = 20.52,
    verified_low1_fps = 48.73,
    verified_jitter_ms = 1.35,
    verified_peak_ram_mb = 6762,
    verified_resolution = '3840x2160',
    verified_scene = 'Stage 1-1 live native 4K (3840x2160) storybook platforming — 59.48 FPS steady (p50 16.72 ms, 48.73 1% low, 1.35 ms jitter, 5,194 MiB VRAM) on GTX 1080 Ti Linux; 46.47 FPS 1080p on Iris Xe; 0 clips/NaNs/OOMs.',
    notes = 'Playable at near-locked 60 FPS in native 4K (3840x2160) on GTX 1080 Ti (59.48 FPS, 1.35 ms jitter, 48.73 1% low) after the Ampere BRX fix eliminated storybook page flashes and invisible Yoshis; spotless audio (clips=0, nans=0).',
    known_issues = '4 GiB GTX 1650 can experience lower FPS in dense native 4K stages; full storybook playthrough not yet certified.',
    verified_version = '0.5.0-nightly',
    updated_at = datetime('now')
WHERE title_id = '0400245021d2c000';

UPDATE games SET
    verified_fps_unbounded = 58.92,
    verified_p50_ms = 16.29,
    verified_p99_ms = 22.84,
    verified_low1_fps = 43.78,
    verified_jitter_ms = 5.52,
    verified_peak_ram_mb = 6827,
    verified_resolution = '3840x2160',
    verified_scene = 'Area A interactive tour native 4K (3840x2160) live 3D — 58.92 FPS steady (p50 16.29 ms, 43.78 1% low, 2,533 MiB VRAM) on GTX 1080 Ti Linux; 61.10 FPS 4K on GTX 1650; Joy-Con 2 Optical Mouse (F12) verified; 0 OOMs/clips/NaNs.',
    notes = 'Playable near 60 FPS in native 4K (3840x2160) on GTX 1080 Ti (58.92 FPS, 43.78 1% low) and 4 GiB GTX 1650 (61.10 FPS, 41.95 1% low) after the P0 LightEvent CAS race fix, with Joy-Con 2 Optical Mouse and spotless audio (clips=0, nans=0).',
    known_issues = 'Full exhibit & minigame roster not yet certified start-to-finish.',
    verified_version = '0.5.0-nightly',
    updated_at = datetime('now')
WHERE title_id = '040057c02159a000';

UPDATE games SET
    verified_fps_unbounded = 58.56,
    verified_p50_ms = 16.66,
    verified_p99_ms = 20.61,
    verified_low1_fps = 48.53,
    verified_jitter_ms = 10.25,
    verified_peak_ram_mb = 7108,
    verified_resolution = '3840x2160',
    verified_scene = 'Ancient Hyrule forest exploration native 4K (3840x2160) live 3D — 58.56 FPS steady (p50 16.66 ms, 48.53 1% low, 2,717 MiB VRAM) on GTX 1080 Ti Linux; 48.96 FPS 4K on GTX 1650; 33.99 FPS 4K on Intel Iris Xe; 0 OOMs/clips/NaNs.',
    notes = 'Playable near 60 FPS in native 4K (3840x2160) on GTX 1080 Ti (58.56 FPS, 48.53 1% low), 48.96 FPS on 4 GiB GTX 1650, and 33.99 FPS at 4K on Intel Iris Xe, with spotless volumetric sunbeams, foliage, and clean audio (clips=0, nans=0).',
    known_issues = 'Full story campaign not yet certified.',
    verified_version = '0.5.0-nightly',
    updated_at = datetime('now')
WHERE title_id = '04003f40232de000';

UPDATE games SET
    verified_fps_unbounded = 58.14,
    verified_p50_ms = 16.72,
    verified_p99_ms = 25.13,
    verified_low1_fps = 39.79,
    verified_jitter_ms = 6.80,
    verified_peak_ram_mb = 6349,
    verified_resolution = '3840x2160',
    verified_scene = 'Cave exploration native 4K (3840x2160) live 3D — 58.14 FPS steady (p50 16.72 ms, 39.79 1% low, 2,239 MiB VRAM) on GTX 1080 Ti Linux; 43.66 FPS 4K on GTX 1650; 56.50 FPS 1080p on Iris Xe; 0 OOMs/clips/NaNs.',
    notes = 'Playable near 60 FPS in native 4K (3840x2160) on GTX 1080 Ti (58.14 FPS, 39.79 1% low, 2,239 MiB VRAM), 43.66 FPS on 4 GiB GTX 1650, and 56.50 FPS at 1080p on Intel Iris Xe, with clean audio (clips=0, nans=0).',
    known_issues = 'Full end-to-end playthrough not yet certified.',
    verified_version = '0.5.0-nightly',
    updated_at = datetime('now')
WHERE title_id = '0400a3a01ee4c000';

UPDATE games SET
    verified_fps_unbounded = 54.58,
    verified_p50_ms = 18.26,
    verified_p99_ms = 23.21,
    verified_low1_fps = 43.09,
    verified_jitter_ms = 1.65,
    verified_peak_ram_mb = 2774,
    verified_resolution = '3840x2160',
    verified_scene = 'Spocco Square doubles tennis native 4K (3840x2160) live 3D — 54.58 FPS steady (p50 18.26 ms, 43.09 1% low, 1.65 ms jitter, 6,131 MiB VRAM) on GTX 1080 Ti Linux; 29.25 FPS (1.27 ms jitter, 0 OOMs) on 4 GiB GTX 1650; 0 clips/NaNs.',
    notes = 'Playable at 54.58 FPS (1.65 ms jitter, 43.09 1% low) in native 4K on GTX 1080 Ti and 29.25 FPS (3,136 MiB VRAM, 0 OOMs) on 4 GiB GTX 1650 after the FFmpeg VP9 decode fix, with 6-axis IMU motion and spotless audio (clips=0, nans=0).',
    known_issues = 'Full event roster not yet certified.',
    verified_version = '0.5.0-nightly',
    updated_at = datetime('now')
WHERE title_id = '04008e001f098000';

UPDATE games SET
    verified_fps_unbounded = 51.52,
    verified_p50_ms = 17.53,
    verified_p99_ms = 57.90,
    verified_low1_fps = 17.27,
    verified_jitter_ms = 10.34,
    verified_peak_ram_mb = 2821,
    verified_resolution = '3840x2160',
    verified_scene = 'Mushroom Kingdom Stadium native 4K (3840x2160) live match — 51.52 FPS steady (p50 17.53 ms, 2,841 MiB VRAM) on GTX 1080 Ti Linux; 36.43 FPS 4K on GTX 1650; 36.12 FPS 720p spotless on Intel Iris Xe (0 shadow boxes/bloom).',
    notes = 'Playable at 51.52 FPS in native 4K on GTX 1080 Ti and 36.43 FPS on 4 GiB GTX 1650 (VK_NV_viewport_array2 enabled), with Wave 21.65 fixing shadow boxes and white bloom across both NVIDIA and Intel Iris Xe (clips=0, nans=0).',
    known_issues = 'Full tournament playthrough not yet certified.',
    verified_version = '0.5.0-nightly',
    updated_at = datetime('now')
WHERE title_id = '0400d4201c6ea000';

UPDATE games SET
    verified_fps_unbounded = 48.70,
    verified_p50_ms = 17.16,
    verified_p99_ms = 41.98,
    verified_low1_fps = 23.82,
    verified_jitter_ms = 51.11,
    verified_peak_ram_mb = 10705,
    verified_resolution = '3840x2160',
    verified_scene = 'Floria Fields unpaused live Lap 2/3 Warp Star racing native 4K (3840x2160) — 48.70 FPS steady (p50 17.16 ms, 23.82 1% low, 3,426 MiB VRAM) on GTX 1080 Ti Linux; 20.92 FPS warming cache on 4 GiB GTX 1650; 0 clips/NaNs/OOMs.',
    notes = 'Playable at 48.70 FPS steady (17.16 ms p50 = 58.3 FPS median) in native 4K live racing on GTX 1080 Ti once the ~7,500-shader pipeline cache is warm, with clean rc=0 shutdown and spotless audio (clips=0, nans=0).',
    known_issues = 'First cold race compiles a large shader cache (~7,500 shaders) causing transient spikes until cached; full course & City Trial roster not yet certified.',
    verified_version = '0.5.0-nightly',
    updated_at = datetime('now')
WHERE title_id = '040077201be50000';

UPDATE games SET
    verified_fps_unbounded = 32.77,
    verified_p50_ms = 29.17,
    verified_p99_ms = 70.00,
    verified_low1_fps = 14.29,
    verified_jitter_ms = 8.56,
    verified_peak_ram_mb = 10337,
    verified_resolution = '3840x2160',
    verified_scene = 'Beneath Hyrule Castle cave climbing native 4K (3840x2160) live 3D — 32.77 FPS steady (p50 29.17 ms, 14.29 1% low, 3,690 MiB VRAM) on GTX 1080 Ti Linux; 26.37 FPS 4K (1,987 MiB VRAM, 0 OOMs) on 4 GiB GTX 1650; 0 clips/NaNs.',
    notes = 'Playable above 30 FPS in native 4K (3840x2160) on GTX 1080 Ti (32.77 FPS steady, 8.56 ms jitter) and 26.37 FPS (1,987 MiB VRAM, 0 OOMs) on 4 GiB GTX 1650, with cross-gen save resume and clean audio (clips=0, nans=0).',
    known_issues = '4 GiB GTX 1650 and integrated Iris Xe remain below 30 FPS at full native 4K (use 1440p/1080p on 4 GiB / iGPU hardware); full playthrough not yet certified.',
    verified_version = '0.5.0-nightly',
    updated_at = datetime('now')
WHERE title_id = '0400f2c0115b6001';

UPDATE games SET
    verified_fps_unbounded = 30.57,
    verified_p50_ms = 29.15,
    verified_p99_ms = 89.46,
    verified_low1_fps = 11.18,
    verified_jitter_ms = 23.53,
    verified_peak_ram_mb = 8586,
    verified_resolution = '3840x2160',
    verified_scene = 'Ingot Isle mining tunnel native 4K (3840x2160) live 3D — 30.57 FPS steady cold PPTC (p50 29.15 ms, 3,170 MiB VRAM) on GTX 1080 Ti Linux; 34.38 FPS warm (p50 25.55 ms, 1,357 MiB VRAM, 0 OOMs) on 4 GiB GTX 1650; 0 clips/NaNs.',
    notes = 'Playable above 30 FPS in native 4K (3840x2160) on both GTX 1080 Ti (30.57 FPS cold PPTC, 29.15 ms p50) and 4 GiB GTX 1650 warm (34.38 FPS, 1,357 MiB VRAM, 0 OOMs) after Wave 21.66 sync deferral, with clean audio (clips=0, nans=0).',
    known_issues = 'Intel Iris Xe Windows igc64 driver crash tracked separately; full end-to-end playthrough not yet certified.',
    verified_version = '0.5.0-nightly',
    updated_at = datetime('now')
WHERE title_id = '040074a01bf12000';

UPDATE games SET
    verified_fps_unbounded = 30.15,
    verified_p50_ms = 31.61,
    verified_p99_ms = 117.10,
    verified_low1_fps = 8.54,
    verified_jitter_ms = 22.15,
    verified_peak_ram_mb = 6997,
    verified_resolution = '3840x2160',
    verified_scene = 'Corneria Campaign Mission 1 live Arwing combat native 4K (3840x2160) — 30.15 FPS steady (p50 31.61 ms, 5,601 MiB VRAM) on GTX 1080 Ti Linux; 29.83 FPS (p50 31.52 ms, 3,254 MiB VRAM) on 4 GiB GTX 1650; 0 crashes/OOMs/clips/NaNs.',
    notes = 'Playable at 30.15 FPS in native 4K live Corneria Arwing combat on GTX 1080 Ti and 29.83 FPS (31.7 FPS median) on 4 GiB GTX 1650 after P0 LightEvent and P1 cb_pool fixes eliminated Campaign Mission 1 hangs/crashes; clean audio (clips=0, nans=0).',
    known_issues = 'UBO binding overhead keeps steady FPS right around 30 FPS at native 4K on 6-core CPUs; full Lylat campaign not yet certified.',
    verified_version = '0.5.0-nightly',
    updated_at = datetime('now')
WHERE title_id = '0400e88025b1a000';

UPDATE games SET
    verified_fps_unbounded = 26.72,
    verified_p50_ms = 34.78,
    verified_p99_ms = 90.53,
    verified_low1_fps = 11.05,
    verified_jitter_ms = 14.70,
    verified_peak_ram_mb = 11129,
    verified_resolution = '3840x2160',
    verified_scene = 'Outdoor Kokiri Forest native 4K (3840x2160) live 3D warm — 26.72 FPS steady (p50 34.78 ms, 11.05 1% low, 6,616 MiB VRAM, spotless shadows) on GTX 1080 Ti Linux (Wave 21.81); 0 clips/NaNs/OOMs.',
    notes = 'Playable with spotless outdoor Kokiri Forest rendering (shadow boxes resolved) at 26.72 FPS steady warm (27.01 FPS peak) in native 4K on GTX 1080 Ti Linux (48.73 FPS in lighter indoor areas; 54.89 FPS at 1440p on Iris Xe) and clean audio (clips=0, nans=0).',
    known_issues = 'Heavy outdoor Kokiri Forest CPU/GPU-thread overhead sits just below the 30 FPS Phase 1 floor on 6-core CPUs (26.72 FPS warm; tracked in Issue #17). Full dungeon playthrough not yet certified.',
    verified_version = '0.5.0-nightly',
    updated_at = datetime('now')
WHERE title_id = '0400486024dec000';

UPDATE games SET
    verified_fps_unbounded = 22.27,
    verified_p50_ms = 40.53,
    verified_p99_ms = 91.57,
    verified_low1_fps = 10.92,
    verified_jitter_ms = 26.21,
    verified_peak_ram_mb = 6342,
    verified_resolution = '3840x2160',
    verified_scene = 'Split-screen co-op Leave Settlement native 4K (3840x2160) live 3D — 22.27 FPS warm multi-room / 25.88 FPS Pass 1 airlock (p50 37.09-40.53 ms, 6,226 MiB VRAM) on GTX 1080 Ti Linux (Wave 21.81); 29.88 FPS 1080p on Iris Xe; 0 clips/NaNs/OOMs.',
    notes = 'Playable in native 4K dual split-screen cel-shaded co-op at 22.27-25.88 FPS on GTX 1080 Ti Linux (29.88 FPS at 1080p on Iris Xe) with Touch + P2 controls verified and spotless audio (clips=0, nans=0).',
    known_issues = 'Dual split-screen viewport barriers and CPU/readback overhead remain below the 30 FPS native 4K floor on 6-core CPUs (22.27 FPS warm; tracked in Issue #17). Full co-op campaign not yet certified.',
    verified_version = '0.5.0-nightly',
    updated_at = datetime('now')
WHERE title_id = '040032b023ca4000';

UPDATE games SET
    verified_fps_unbounded = 21.43,
    verified_p50_ms = 46.04,
    verified_p99_ms = 70.83,
    verified_low1_fps = 14.12,
    verified_jitter_ms = 7.56,
    verified_peak_ram_mb = 13111,
    verified_resolution = '3840x2160',
    verified_scene = 'Free Roam native 4K (3840x2160) live 3D — 21.43 FPS warm dense Royal Patisserie / Crown City highway & 31.50 FPS open canyon/water (p50 30.27 ms, 15.47 1% low) on GTX 1080 Ti Linux (Wave 21.81); 19.27 FPS (3,589 MiB VRAM, 0 OOMs) on 4 GiB GTX 1650; 0 clips/NaNs.',
    notes = 'Playable in spotless native 4K Free Roam on NVIDIA GPUs: 31.50 FPS in open canyon/water and 21.43 FPS warm (14.12 1% low, 7.56 ms jitter) in dense highway/city zones on GTX 1080 Ti, plus 19.27 FPS with 0 OOMs on 4 GiB GTX 1650 and spotless audio (clips=0, nans=0).',
    known_issues = 'Dense city/stadium Free Roam zones remain CPU/GPU-thread bound below 30 FPS on 6-core desktop CPUs (21.43 FPS warm vs 31.50 FPS canyon/water; tracked in Issue #17). Intel Iris Xe Windows exhibits an exposure artifact; NVIDIA renders spotlessly.',
    verified_version = '0.5.0-nightly',
    updated_at = datetime('now')
WHERE title_id = '0400c3f00006e000';

-- ============================================================================
-- 4. Fix 9 False-4K Switch 1 Flagships + Hades / LM3 / MK8D / PLZA / DKC:TF / Wave 21.66 S1
-- ============================================================================

-- Super Mario Odyssey: align games row to 1920x1080 (matching 83.20 FPS 1080p Cap Kingdom; 4K is 18.12-27.18 FPS)
UPDATE games SET
    verified_fps_unbounded = 83.20,
    verified_p50_ms = 11.40,
    verified_p99_ms = NULL,
    verified_low1_fps = 52.67,
    verified_jitter_ms = NULL,
    verified_resolution = '1920x1080',
    verified_scene = 'Cap Kingdom live 1080p (1920x1080) 3D gameplay (100% real save) — 83.20 FPS unbounded (p50 11.40 ms, 52.67 1% low) & 58.00 FPS Switch VSync on Intel Iris Xe; 55.91 FPS on macOS MoltenVK (AMD 560X); 18.12-27.18 FPS native 4K on Iris Xe; 0 clips/NaNs.',
    notes = 'Playable above 60 FPS at 1080p (83.20 FPS unbounded / 58.00 FPS Switch VSync on Intel Iris Xe; 55.91 FPS on macOS MoltenVK) with real 100% save resume and spotless audio (clips=0, nans=0). Native 4K runs 18.12-27.18 FPS on integrated Iris Xe.',
    verified_version = '0.5.0-nightly',
    updated_at = datetime('now')
WHERE title_id = '0100000000010000';

-- Animal Crossing: New Horizons: restore 1920x1080 to match 143.38 FPS 1080p (4K is 15.70 FPS)
UPDATE games SET
    verified_resolution = '1920x1080',
    verified_scene = 'Nook Inc. Island live 1080p (1920x1080, Rev 9 bundled v1.8.0 BKTR patch auto-loaded) — 143.38 FPS unbounded (p50 3.27 ms, 36.81 1% low) at 1080p & 15.70 FPS native 4K on Intel Iris Xe; 0 clips/NaNs.',
    notes = 'Playable at 143.38 FPS at 1080p (15.70 FPS native 4K on integrated Iris Xe) with automatic bundled Patch CNMT loading (Rev 9 -> v1.8.0) and clean audio (clips=0, nans=0).',
    verified_version = '0.5.0',
    updated_at = datetime('now')
WHERE title_id = '01006f8002326000';

-- Metroid Dread: restore 1920x1080 to match 72.73 FPS 1080p (4K is 15.59 FPS)
UPDATE games SET
    verified_resolution = '1920x1080',
    verified_scene = 'Chozo Temple Gravity Suit Samus live 1080p (1920x1080, v2.1.0 BKTR + real save) — 72.73 FPS unbounded (p50 12.43 ms, 36.87 1% low, 5.62 ms jitter) at 1080p & 15.59 FPS native 4K on Intel Iris Xe; 0 clips/NaNs.',
    verified_version = '0.5.0',
    updated_at = datetime('now')
WHERE title_id = '010093801237c000';

-- Metroid Prime Remastered: update summary row to true native 4K 83.91 FPS (was stale 65.19 1080p paired with 3840x2160)
UPDATE games SET
    verified_fps_unbounded = 83.91,
    verified_p50_ms = 10.69,
    verified_p99_ms = NULL,
    verified_low1_fps = 43.95,
    verified_jitter_ms = 4.13,
    verified_peak_ram_mb = 5058,
    verified_resolution = '3840x2160',
    verified_scene = 'Tallon Overworld live native 4K (3840x2160, 100% real save) — 83.91 FPS steady (p50 10.69 ms, 43.95 1% low, 4.13 ms jitter) & 91.76 FPS at 1080p on Intel Iris Xe; 56.16 FPS at 1080p on Linux Intel UHD Mesa ANV; 0 clips/NaNs.',
    notes = 'Playable above 60 FPS even in true native 4K (83.91 FPS steady, 43.95 1% low, 4.13 ms jitter) and 91.76 FPS at 1080p on Intel Iris Xe (56.16 FPS on Linux Intel UHD Mesa ANV) with spotless PBR Arm Cannon/visor shaders and clean audio (clips=0, nans=0).',
    verified_version = '0.5.0-nightly',
    updated_at = datetime('now')
WHERE title_id = '010012101468c000';

-- Super Smash Bros. Ultimate: restore 1920x1080 and align to 79.80 FPS 1080p (4K is 21.47 FPS)
UPDATE games SET
    verified_fps_unbounded = 79.80,
    verified_p50_ms = 8.80,
    verified_p99_ms = NULL,
    verified_low1_fps = 11.65,
    verified_jitter_ms = NULL,
    verified_resolution = '1920x1080',
    verified_scene = 'Solo Battle live 1080p (1920x1080) combat — 79.80 FPS unbounded (p50 8.80 ms, 11.65 1% low) & 55.67 FPS Switch VSync at 1080p, plus 21.47 FPS native 4K on Intel Iris Xe; 0 clips/NaNs.',
    notes = 'Playable above 60 FPS at 1080p (79.80 FPS unbounded, p50 8.80 ms) and 21.47 FPS at native 4K on Intel Iris Xe with stage morphs, items, and clean audio (clips=0, nans=0).',
    verified_version = '0.5.0',
    updated_at = datetime('now')
WHERE title_id = '01006a800016e000';

-- The Witcher 3 Complete: restore 1920x1080 to match 40.21 FPS 1080p (4K is 4.81 FPS)
UPDATE games SET
    verified_resolution = '1920x1080',
    verified_scene = 'Velen dusk mounted live 1080p (1920x1080, 100% NG+ save resumed) — 40.21 FPS unbounded (p50 22.51 ms, 31.22 1% low, 1.34x 30 Hz HW) & 28.81 FPS Switch VSync at 1080p; 4.81 FPS spotless native 4K on Intel Iris Xe; 0 clips/NaNs.',
    verified_version = '0.5.0',
    updated_at = datetime('now')
WHERE title_id = '01009eb00ebaa000';

-- Zelda: Breath of the Wild: restore 1920x1080 to match 27.91 FPS 1080p (4K is 4.68 FPS)
UPDATE games SET
    verified_resolution = '1920x1080',
    verified_scene = 'Rito Stable Hyrule live 1080p (1920x1080, 100% real save) — 27.91 FPS unbounded (p50 20.39 ms = 49.0 FPS median) & 26.31 FPS Switch VSync at 1080p (23.69 FPS pine forest); 4.68 FPS spotless native 4K on Intel Iris Xe; 0 clips/NaNs.',
    verified_version = '0.5.0',
    updated_at = datetime('now')
WHERE title_id = '01007ef00011e000';

-- Kirby and the Forgotten Land: restore 1920x1080 to match 27.66 FPS 1080p (4K is 8.68 FPS)
UPDATE games SET
    verified_resolution = '1920x1080',
    verified_scene = 'Waddle Dee Town live 1080p (1920x1080, 100% real save, 1,138 draws/f) — 27.66 FPS unbounded (p50 33.25 ms, 10.51 1% low) at 1080p & 8.68 FPS native 4K on Intel Iris Xe; 0 clips/NaNs.',
    verified_version = '0.5.0',
    updated_at = datetime('now')
WHERE title_id = '01004d300c5ae000';

-- Zelda: Tears of the Kingdom (Switch 1): restore 1920x1080 to match 17.28 FPS 1080p (4K is 3.54 FPS)
UPDATE games SET
    verified_resolution = '1920x1080',
    verified_scene = 'Akkala Highlands live 1080p (1920x1080, 100% real save) — 17.28 FPS unbounded (p50 47.09 ms, 2.55 1% low) at 1080p & 3.54 FPS native 4K on Intel Iris Xe; 0 clips/NaNs.',
    verified_version = '0.5.0',
    updated_at = datetime('now')
WHERE title_id = '0100f2c0115b6000';

-- Hades: clean stale p99/jitter/notes from old 217+ FPS run to match 169.56 FPS 720p / 144.08 FPS 1080p
UPDATE games SET
    verified_fps_unbounded = 169.56,
    verified_p50_ms = 4.54,
    verified_p99_ms = NULL,
    verified_low1_fps = 55.08,
    verified_jitter_ms = NULL,
    verified_peak_ram_mb = 4910,
    verified_resolution = '1280x720',
    verified_scene = 'Tartarus live combat — 169.56 FPS at 720p (exceeds 144 Hz, p50 4.54 ms, 55.08 1% low), 144.08 FPS at 1080p (p50 6.24 ms, 63.28 1% low), 59.84 FPS Switch VSync on Intel Iris Xe; 112.64 FPS on macOS MoltenVK; 45.70 FPS on Linux Intel UHD; 0 clips/NaNs.',
    notes = 'Playable above 144 Hz at 720p (169.56 FPS) and 1080p (144.08 FPS unbounded / 59.84 FPS Switch VSync) on Intel Iris Xe, 112.64 FPS on macOS MoltenVK (AMD 560X), and 45.70 FPS on Linux Intel UHD Mesa ANV, with spotless art and audio (clips=0, nans=0).',
    verified_version = '0.5.0-nightly',
    updated_at = datetime('now')
WHERE title_id = '0100535012974000';

-- Luigi's Mansion 3: clear mismatched 4K low1 (9.52) and stale p99/jitter from 1080p 28.75 FPS row
UPDATE games SET
    verified_fps_unbounded = 28.75,
    verified_p50_ms = 33.71,
    verified_p99_ms = NULL,
    verified_low1_fps = NULL,
    verified_jitter_ms = NULL,
    verified_resolution = '1920x1080',
    verified_scene = 'King Boo Rooftop Final Boss live 1080p (1920x1080, 100% real save) — 28.75 FPS (p50 33.71 ms, locked 30 Hz game cap, 0 clips/NaNs) & 15.71 FPS native 4K on Intel Iris Xe.',
    notes = 'Playable at locked 30 Hz game cap in 1080p (28.75 FPS steady, p50 33.71 ms, 0 clips/NaNs) and 15.71 FPS at native 4K on Intel Iris Xe with real 100% save resume and spotless volumetric lighting.',
    verified_version = '0.5.0',
    updated_at = datetime('now')
WHERE title_id = '0100dca0064a6000';

-- Mario Kart 8 Deluxe: clear stale p99/jitter/notes from old 70.12 run to match 75.91 FPS 1080p + cross-platform runs
UPDATE games SET
    verified_fps_unbounded = 75.91,
    verified_p50_ms = 14.09,
    verified_p99_ms = NULL,
    verified_low1_fps = 38.28,
    verified_jitter_ms = NULL,
    verified_peak_ram_mb = 4395,
    verified_resolution = '1920x1080',
    verified_scene = 'Mute City & MK Stadium live 12-kart racing (v3.0.3 BKTR + 100% save) — 75.91 FPS at 1080p (p50 14.09 ms, 38.28 1% low) & 24.36 FPS native 4K on Intel Iris Xe; 38.83 FPS on Linux Intel UHD Mesa ANV; 37.82 FPS (72.2 med) on macOS MoltenVK; 0 clips/NaNs.',
    notes = 'Playable above 60 FPS at 1080p (75.91 FPS steady on Intel Iris Xe; 38.83 FPS on Linux Intel UHD Mesa ANV; 37.82 FPS / 72.2 FPS median on macOS MoltenVK) with v3.0.3 BKTR update, AArch32 JIT, and spotless audio (clips=0, nans=0).',
    verified_version = '0.5.0-nightly',
    updated_at = datetime('now')
WHERE title_id = '0100152000022000';

-- Pokemon Legends: Z-A: clearly separate 16.21 FPS native 4K Lumiose City from 93.77 FPS 1080p Character Creator/Train
UPDATE games SET
    verified_scene = 'Lumiose City & Prism Tower live native 4K (3840x2160) — 16.21 FPS (p50 50.25 ms, 5.13 1% low) on Intel Iris Xe (multi-range VB/IB/UBO missing-geometry bug fixed); 93.77 FPS 1080p in lightweight 3D Character Creator / Train Interior; 0 clips/NaNs.',
    notes = 'Playable with 100% of Train Interior, Lumiose City, and Prism Tower geometry restored via non-contiguous multi-range VB/IB/UBO translation. Measured 16.21 FPS in outdoor Lumiose City at native 4K on Intel Iris Xe (93.77 FPS at 1080p in the lighter Character Creator / Train Interior scene); spotless audio (clips=0, nans=0).',
    known_issues = 'Outdoor Lumiose City is GPU-bound at native 4K on integrated Intel Iris Xe (16.21 FPS); dedicated 1080p outdoor Lumiose City benchmark and full campaign playthrough not yet certified.',
    verified_version = '0.5.0',
    updated_at = datetime('now')
WHERE title_id = '0100f43008c44000';

-- Donkey Kong Country: Tropical Freeze: remove unmeasured "Verified 60 FPS" claim
UPDATE games SET
    notes = 'Booted and visually verified in live gameplay (no automated frame-rate capture recorded yet).',
    known_issues = 'Automated frame-rate benchmark and full end-to-end playthrough not yet completed.',
    updated_at = datetime('now')
WHERE title_id = '0100c1f0051b6000';

-- 5 Wave 21.66 Switch 1 rows: replace stale "frame-pacing telemetry pending" boilerplate with real verified notes
UPDATE games SET
    notes = 'Playable well above 60 FPS at 1080p across platforms: 174.41 FPS (p50 5.75 ms, 78.31 1% low) on macOS MoltenVK (AMD Radeon Pro 560X) and 113.11 FPS (p50 8.82 ms, 54.10 1% low) on Linux Intel UHD Mesa ANV, with spotless audio (clips=0, nans=0).',
    known_issues = 'Full end-to-end playthrough not yet certified.',
    updated_at = datetime('now')
WHERE title_id = '0100633007d48000';

UPDATE games SET
    notes = 'Playable at 1080p across platforms: 77.37 FPS on macOS MoltenVK (AMD Radeon Pro 560X) and 47.33 FPS (p50 16.71 ms) on Linux Intel UHD Mesa ANV, with spotless 3D diorama rendering and clean audio (clips=0, nans=0).',
    known_issues = 'Full end-to-end playthrough not yet certified.',
    updated_at = datetime('now')
WHERE title_id = '01009bf0072d4000';

UPDATE games SET
    notes = 'Playable at 1080p across platforms: 79.38 FPS on macOS MoltenVK (AMD Radeon Pro 560X) and 25.50 FPS on Linux Intel UHD Mesa ANV (iGPU fillrate bound), with spotless rendering and clean audio (clips=0, nans=0).',
    known_issues = 'Integrated Intel UHD Linux runs below 30 FPS at 1080p (use 720p handheld on low-end iGPUs); full playthrough not yet certified.',
    updated_at = datetime('now')
WHERE title_id = '010082400bcc6000';

UPDATE games SET
    notes = 'Playable at 1080p on macOS MoltenVK (47.74 FPS on AMD Radeon Pro 560X) and spotless at 19.00 FPS on integrated Linux Intel UHD Mesa ANV, with clean audio (clips=0, nans=0).',
    known_issues = 'Integrated Intel UHD Linux is GPU-bound at 1080p; full championship playthrough not yet certified.',
    updated_at = datetime('now')
WHERE title_id = '01009510001ca000';

UPDATE games SET
    verified_fps_unbounded = 44.81,
    verified_p50_ms = 22.53,
    verified_p99_ms = NULL,
    verified_low1_fps = 39.06,
    verified_jitter_ms = 2.29,
    verified_peak_ram_mb = NULL,
    verified_resolution = '1280x720',
    verified_scene = 'Marin & Tarin''s House live 3D gameplay on macOS MoltenVK (AMD 560X) — 44.81 FPS steady at 720p handheld (p50 22.53 ms, 39.06 1% low, 2.29 ms jitter) and 23.43 FPS at 1080p docked (p50 43.35 ms, 20.00 1% low); 0 clips/NaNs.',
    notes = 'Playable with spotless visuals and audio (clips=0, nans=0) on macOS MoltenVK (AMD Radeon Pro 560X): 44.81 FPS at 720p handheld (39.06 1% low, 2.29 ms jitter) and 23.43 FPS at 1080p docked.',
    known_issues = 'Docked 1080p depth-of-field pass is GPU-bound on 4 GiB Radeon Pro 560X (use 720p handheld for 44+ FPS); full Koholint Island playthrough not yet certified.',
    verified_version = '0.5.0-nightly',
    updated_at = datetime('now')
WHERE title_id = '01006bb00c6f0000';

-- Upgrade 5 previously initial-check-only Switch 1 titles with verified Linux Intel UHD Mesa ANV 1080p measurements
UPDATE games SET
    verified_fps_unbounded = 185.76,
    verified_resolution = '1920x1080',
    verified_scene = 'Live 1080p duel gameplay — 185.76 FPS steady on Linux Intel UHD Mesa ANV (0 clips/NaNs).',
    notes = 'Playable well above 144 Hz (185.76 FPS) at 1080p even on integrated Linux Intel UHD Mesa ANV, with spotless visuals and audio (clips=0, nans=0).',
    known_issues = 'Full campaign duel roster not yet certified.',
    verified_version = '0.5.0-nightly',
    updated_at = datetime('now')
WHERE title_id = '010022400be5a000';

UPDATE games SET
    verified_fps_unbounded = 49.24,
    verified_p50_ms = 20.25,
    verified_resolution = '1920x1080',
    verified_scene = 'New Tristram live 1080p gameplay — 49.24 FPS steady (p50 20.25 ms) on Linux Intel UHD Mesa ANV (0 clips/NaNs).',
    notes = 'Playable at 49.24 FPS (p50 20.25 ms) at 1080p even on integrated Linux Intel UHD Mesa ANV, with spotless New Tristram lighting/HUD and clean audio (clips=0, nans=0).',
    known_issues = 'Full five-act campaign playthrough not yet certified.',
    verified_version = '0.5.0-nightly',
    updated_at = datetime('now')
WHERE title_id = '01001b300b9be000';

UPDATE games SET
    verified_fps_unbounded = 46.20,
    verified_p50_ms = 20.63,
    verified_resolution = '1920x1080',
    verified_scene = 'Rainy forest live 1080p platforming — 46.20 FPS steady (p50 20.63 ms) on Linux Intel UHD Mesa ANV (0 clips/NaNs).',
    notes = 'Playable at 46.20 FPS (p50 20.63 ms) at 1080p even on integrated Linux Intel UHD Mesa ANV, with spotless 2D/3D lighting and clean audio (clips=0, nans=0).',
    known_issues = 'Full end-to-end playthrough not yet certified.',
    verified_version = '0.5.0-nightly',
    updated_at = datetime('now')
WHERE title_id = '010061d00db74000';

UPDATE games SET
    verified_fps_unbounded = 39.06,
    verified_p50_ms = 16.68,
    verified_resolution = '1920x1080',
    verified_scene = 'Stage 1-1 Green Greens live 1080p gameplay — 39.06 FPS steady (p50 16.68 ms = 60 FPS median) on Linux Intel UHD Mesa ANV (0 clips/NaNs).',
    notes = 'Playable at 39.06 FPS steady (60 FPS median) at 1080p even on integrated Linux Intel UHD Mesa ANV, with spotless rendering and clean audio (clips=0, nans=0).',
    known_issues = 'Full story mode playthrough not yet certified.',
    verified_version = '0.5.0-nightly',
    updated_at = datetime('now')
WHERE title_id = '01007e3006dda000';

UPDATE games SET
    verified_fps_unbounded = 30.41,
    verified_resolution = '1920x1080',
    verified_scene = 'Live 1080p platforming gameplay — 30.41 FPS steady on Linux Intel UHD Mesa ANV (0 clips/NaNs).',
    notes = 'Playable above 30 FPS (30.41 FPS steady) at 1080p even on integrated Linux Intel UHD Mesa ANV, with spotless visuals and audio (clips=0, nans=0).',
    known_issues = 'Full story mode playthrough not yet certified.',
    verified_version = '0.5.0-nightly',
    updated_at = datetime('now')
WHERE title_id = '01006b601380e000';

-- ============================================================================
-- 5. Clean Legacy Unproven 'perfect' Seed Reports & Add Wave 21.81 QA Reports
-- ============================================================================

UPDATE reports SET
    status = 'playable'
WHERE id IN ('cert-0001-hades', 'cert-0002-oot-s2', 'cert-0003-starfox-s2', 'cert-0004-mkw-s2', 'cert-0005-lego-sw')
  AND status = 'perfect';

UPDATE reports SET
    avg_fps = NULL,
    notes = 'Historical v0.3.0 initial Switch 2 bring-up verification (superseded by Wave 21.81 Native 4K hardware benchmarks).'
WHERE id IN ('cert-0002-oot-s2', 'cert-0003-starfox-s2', 'cert-0004-mkw-s2');

INSERT OR REPLACE INTO reports (
    id, title_id, title_name, console, status, emulator_version, game_version,
    os, gpu_vendor, gpu_model, graphics_backend, docked, resolution_scale,
    vsync_mode, avg_fps, notes, reporter_hash
) VALUES
('w2181-gtx1080ti-wonder', '040015100b514001', 'Super Mario Bros. Wonder – Nintendo Switch 2 Edition', 'switch2', 'playable', '0.5.0-nightly', '2.0.0', 'Linux', 'NVIDIA', 'NVIDIA GeForce GTX 1080 Ti (11 GiB)', 'Vulkan', 1, 2.0, 'Unbounded', 107.11, 'Native 4K Flower Kingdom live platforming: 107.11 FPS steady, p50 8.66 ms, 38.35 1% low, 1,227 MiB VRAM, 0 OOMs/clips/NaNs.', 'switchemu-qa-1080ti'),
('w2181-gtx1080ti-fast', '040041e0212ae000', 'Fast Fusion', 'switch2', 'playable', '0.5.0-nightly', '1.0.0', 'Linux', 'NVIDIA', 'NVIDIA GeForce GTX 1080 Ti (11 GiB)', 'Vulkan', 1, 2.0, 'Unbounded', 83.18, 'Native 4K anti-gravity racing: 83.18 FPS steady, p50 11.96 ms, 69.95 1% low, 1.99 ms jitter, 0 OOMs/clips/NaNs.', 'switchemu-qa-1080ti'),
('w2181-gtx1080ti-fe', '04007ef01f8ae000', 'Fire Emblem: Fortune''s Weave', 'switch2', 'playable', '0.5.0-nightly', '1.1.1', 'Linux', 'NVIDIA', 'NVIDIA GeForce GTX 1080 Ti (11 GiB)', 'Vulkan', 1, 2.0, 'Unbounded', 78.07, 'Native 4K tactical arena live 3D: 78.07 FPS steady, p50 11.87 ms, 56.08 1% low, 2.22 ms jitter, 0 OOMs/clips/NaNs.', 'switchemu-qa-1080ti'),
('w2181-gtx1080ti-splatoon', '0400380020056000', 'Splatoon Raiders', 'switch2', 'playable', '0.5.0-nightly', '1.1.0', 'Linux', 'NVIDIA', 'NVIDIA GeForce GTX 1080 Ti (11 GiB)', 'Vulkan', 1, 2.0, 'Unbounded', 64.59, 'Native 4K Spirhalite Island live 3D: 64.59 FPS steady, p50 15.48 ms, 52.15 1% low, 1.75 ms jitter, 0 OOMs/clips/NaNs.', 'switchemu-qa-1080ti'),
('w2181-gtx1080ti-yoshi', '0400245021d2c000', 'Yoshi and the Mysterious Book', 'switch2', 'playable', '0.5.0-nightly', '1.2.0', 'Linux', 'NVIDIA', 'NVIDIA GeForce GTX 1080 Ti (11 GiB)', 'Vulkan', 1, 2.0, 'Unbounded', 59.48, 'Native 4K Stage 1-1 live platforming (Ampere BRX fix): 59.48 FPS steady, p50 16.72 ms, 48.73 1% low, 1.35 ms jitter, 0 OOMs/clips/NaNs.', 'switchemu-qa-1080ti'),
('w2181-gtx1080ti-kirby', '040077201be50000', 'Kirby Air Riders', 'switch2', 'playable', '0.5.0-nightly', '1.3.3', 'Linux', 'NVIDIA', 'NVIDIA GeForce GTX 1080 Ti (11 GiB)', 'Vulkan', 1, 2.0, 'Unbounded', 48.70, 'Native 4K Floria Fields unpaused Lap 2/3 live Warp Star racing: 48.70 FPS steady, p50 17.16 ms, 23.82 1% low, 3,426 MiB VRAM, 0 OOMs/clips/NaNs.', 'switchemu-qa-1080ti'),
('w2181-gtx1080ti-starfox', '0400e88025b1a000', 'Star Fox', 'switch2', 'playable', '0.5.0-nightly', '1.2.0', 'Linux', 'NVIDIA', 'NVIDIA GeForce GTX 1080 Ti (11 GiB)', 'Vulkan', 1, 2.0, 'Unbounded', 30.15, 'Native 4K Corneria Campaign Mission 1 Arwing combat: 30.15 FPS steady, p50 31.61 ms, 5,601 MiB VRAM, 0 crashes/OOMs/clips/NaNs.', 'switchemu-qa-1080ti'),
('w2181-gtx1080ti-oot', '0400486024dec000', 'The Legend of Zelda: Ocarina of Time (Switch 2)', 'switch2', 'playable', '0.5.0-nightly', '1.2.0', 'Linux', 'NVIDIA', 'NVIDIA GeForce GTX 1080 Ti (11 GiB)', 'Vulkan', 1, 2.0, 'Unbounded', 26.72, 'Wave 21.81 native 4K outdoor Kokiri Forest warm: 26.72 FPS steady, p50 34.78 ms, 11.05 1% low, 6,616 MiB VRAM, spotless shadows, 0 clips/NaNs/OOMs.', 'switchemu-qa-1080ti'),
('w2181-gtx1080ti-orbitals', '040032b023ca4000', 'Orbitals', 'switch2', 'playable', '0.5.0-nightly', '1.0.5', 'Linux', 'NVIDIA', 'NVIDIA GeForce GTX 1080 Ti (11 GiB)', 'Vulkan', 1, 2.0, 'Unbounded', 22.27, 'Wave 21.81 native 4K split-screen co-op Leave Settlement warm: 22.27 FPS steady (25.88 FPS Pass 1 airlock), p50 40.53 ms, 6,226 MiB VRAM, 0 clips/NaNs/OOMs.', 'switchemu-qa-1080ti'),
('w2181-gtx1080ti-mkw', '0400c3f00006e000', 'Mario Kart World', 'switch2', 'playable', '0.5.0-nightly', '1.8.0', 'Linux', 'NVIDIA', 'NVIDIA GeForce GTX 1080 Ti (11 GiB)', 'Vulkan', 1, 2.0, 'Unbounded', 21.43, 'Wave 21.81 native 4K dense highway/city Free Roam warm: 21.43 FPS steady (31.50 FPS open canyon/water Pass 1), p50 46.04 ms, 14.12 1% low, 7.56 ms jitter, 0 OOMs/clips/NaNs.', 'switchemu-qa-1080ti'),
('w2181-gtx1650-sports', '04008e001f098000', 'Nintendo Switch Sports Resort', 'switch2', 'playable', '0.5.0-nightly', '1.1.0', 'Linux', 'NVIDIA', 'NVIDIA GeForce GTX 1650 (4 GiB)', 'Vulkan', 1, 2.0, 'Unbounded', 29.25, 'Wave 21.81 native 4K Spocco Square tennis: 29.25 FPS steady, p50 34.15 ms, 27.94 1% low, 1.27 ms jitter, 3,136 MiB VRAM, 0 OOMs/clips/NaNs.', 'switchemu-qa-neodesk'),
('w2181-gtx1650-totk', '0400f2c0115b6001', 'The Legend of Zelda: Tears of the Kingdom – Switch 2 Edition', 'switch2', 'playable', '0.5.0-nightly', '1.4.3', 'Linux', 'NVIDIA', 'NVIDIA GeForce GTX 1650 (4 GiB)', 'Vulkan', 1, 2.0, 'Unbounded', 26.37, 'Wave 21.81 native 4K cave climbing: 26.37 FPS steady, p50 34.12 ms, 1,987 MiB VRAM, 0 OOMs/clips/NaNs.', 'switchemu-qa-neodesk'),
('w2181-gtx1650-mkw', '0400c3f00006e000', 'Mario Kart World', 'switch2', 'playable', '0.5.0-nightly', '1.8.0', 'Linux', 'NVIDIA', 'NVIDIA GeForce GTX 1650 (4 GiB)', 'Vulkan', 1, 2.0, 'Unbounded', 19.27, 'Wave 21.81 native 4K Mario Bros. Circuit Free Roam: 19.27 FPS steady (+40% vs W21.80), p50 49.29 ms, 3,589 MiB VRAM, 0 OOMs/clips/NaNs.', 'switchemu-qa-neodesk');

-- Update stale w2166-gtx1080ti-oot report that reflected early indoor scene instead of outdoor Kokiri Forest
UPDATE reports SET
    notes = 'Early indoor/treehouse native 4K capture (62.72 FPS); superseded by Wave 21.81 outdoor Kokiri Forest benchmark (26.72 FPS steady warm).'
WHERE id = 'w2166-gtx1080ti-oot';

-- Enforce 95% refresh-target threshold parity with meetsRefreshTarget() across every game_benchmarks row
UPDATE game_benchmarks SET
    target_30hz_pass = CASE WHEN avg_fps >= 28.5 THEN 1 ELSE 0 END,
    target_60hz_pass = CASE WHEN avg_fps >= 57.0 THEN 1 ELSE 0 END,
    target_120hz_pass = CASE WHEN avg_fps >= 114.0 THEN 1 ELSE 0 END,
    target_144hz_pass = CASE WHEN avg_fps >= 136.8 THEN 1 ELSE 0 END,
    recommended_for_hz = CASE
        WHEN avg_fps >= 136.8 THEN '144 Hz, 120 Hz, 60 Hz, 30 Hz'
        WHEN avg_fps >= 114.0 THEN '120 Hz, 60 Hz, 30 Hz'
        WHEN avg_fps >= 57.0 THEN '60 Hz, 30 Hz'
        WHEN avg_fps >= 28.5 THEN '30 Hz'
        ELSE ''
    END;
