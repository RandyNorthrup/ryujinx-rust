-- SPDX-License-Identifier: MIT
-- Corrects the five lab reports seeded by migration 0002.
--
-- They were filed as "Perfect". Migration 0004 withdrew every unproven Perfect rating from the games
-- table but left these reports alone. Three of them also claimed 60 FPS, while the seed recorded no
-- measured frame rate for those titles. Hades (144.08 FPS) and LEGO Star Wars (30.00 FPS) were
-- measured and published in the v0.3.0 README, so those two figures stay. The Star Fox and Mario Kart
-- World notes also claimed 4K output, which migration 0005 lists as 1080p and 1440p.
--
-- Safe to run more than once. Apply after the migrations:
--   npx wrangler d1 execute switchemu-compat-db --remote --file scripts/data-fixes/2026-12-24-correct-seeded-reports.sql

UPDATE reports SET status = 'playable',
    notes = 'Tartarus live 3D combat stress test: 144.08 FPS Unbounded (2.40x Switch HW), 63.28 FPS 1% low, 2.56 ms jitter, 0 errors.'
WHERE id = 'cert-0001-hades';

UPDATE reports SET status = 'playable', avg_fps = NULL,
    notes = 'Live 3D rendering at 1440p in Kokiri Forest and the Great Deku Tree. Frame rate not recorded.'
WHERE id = 'cert-0002-oot-s2';

UPDATE reports SET status = 'playable', avg_fps = NULL,
    notes = 'Live 3D Arwing flight and combat. Frame rate not recorded.'
WHERE id = 'cert-0003-starfox-s2';

UPDATE reports SET status = 'playable', avg_fps = NULL,
    notes = 'Live 3D racing on Mario Bros. Circuit with fur shading. Frame rate not recorded.'
WHERE id = 'cert-0004-mkw-s2';

UPDATE reports SET status = 'playable',
    notes = 'Vulkan 16,384-slot query-ring wrap-around fix checked: 8,809 presented frames, 0 errors, Ahch-To cave and water.'
WHERE id = 'cert-0005-lego-sw';

-- Tell sitemaps and search engines that these pages changed.
UPDATE games SET updated_at = datetime('now')
WHERE title_id IN (SELECT title_id FROM reports WHERE id LIKE 'cert-000%');
