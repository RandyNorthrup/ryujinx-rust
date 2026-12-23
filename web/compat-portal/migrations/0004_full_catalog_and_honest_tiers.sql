-- SPDX-License-Identifier: MIT
-- SwitchEmu Compatibility DB Migration 0004:
-- Full Switch 1 & Switch 2 Catalog Support, Official Box Art Metadata, and Honest Tier Model (adding 'untested' + known_issues).

PRAGMA foreign_keys = OFF;

CREATE TABLE IF NOT EXISTS games_v2 (
    title_id TEXT PRIMARY KEY,
    nsuid TEXT NOT NULL DEFAULT '',
    name TEXT NOT NULL,
    publisher TEXT NOT NULL DEFAULT '',
    console TEXT NOT NULL CHECK (console IN ('switch1', 'switch2')),
    format TEXT NOT NULL DEFAULT 'NSP',
    status TEXT NOT NULL CHECK (status IN ('perfect', 'playable', 'ingame', 'menus', 'boots', 'nothing', 'untested')),
    display_version TEXT NOT NULL DEFAULT '1.0.0',
    switch_hw_target_hz INTEGER NOT NULL DEFAULT 60,
    verified_fps_switch REAL,
    verified_fps_unbounded REAL,
    verified_p50_ms REAL,
    verified_p99_ms REAL,
    verified_low1_fps REAL,
    verified_jitter_ms REAL,
    verified_peak_ram_mb INTEGER,
    verified_resolution TEXT NOT NULL DEFAULT '',
    verified_scene TEXT NOT NULL DEFAULT '',
    screenshot_url TEXT,
    box_art_url TEXT,
    banner_url TEXT,
    release_date TEXT NOT NULL DEFAULT '',
    genres TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT '',
    known_issues TEXT NOT NULL DEFAULT '',
    verified_version TEXT NOT NULL DEFAULT '',
    tested INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

INSERT OR REPLACE INTO games_v2 (
    title_id, name, publisher, console, format, status, display_version,
    switch_hw_target_hz, verified_fps_switch, verified_fps_unbounded,
    verified_p50_ms, verified_p99_ms, verified_low1_fps, verified_jitter_ms,
    verified_peak_ram_mb, verified_resolution, verified_scene, screenshot_url,
    notes, verified_version, tested, updated_at
)
SELECT
    title_id, name, publisher, console, format,
    CASE WHEN status = 'perfect' THEN 'playable' ELSE status END,
    display_version,
    switch_hw_target_hz, verified_fps_switch, verified_fps_unbounded,
    verified_p50_ms, verified_p99_ms, verified_low1_fps, verified_jitter_ms,
    verified_peak_ram_mb, verified_resolution, verified_scene, screenshot_url,
    notes, verified_version, 1, updated_at
FROM games;

DROP TABLE games;
ALTER TABLE games_v2 RENAME TO games;

CREATE INDEX IF NOT EXISTS idx_games_tested_console_status ON games (tested DESC, console, status, name COLLATE NOCASE);
CREATE INDEX IF NOT EXISTS idx_games_console_status ON games (console, status, name COLLATE NOCASE);
CREATE INDEX IF NOT EXISTS idx_games_status_name ON games (status, name COLLATE NOCASE);
CREATE INDEX IF NOT EXISTS idx_games_name ON games (name COLLATE NOCASE);
CREATE INDEX IF NOT EXISTS idx_games_release ON games (release_date DESC);

PRAGMA foreign_keys = ON;
