-- SPDX-License-Identifier: MIT
-- SwitchEmu Compatibility Database & Community Report Portal (D1 SQLite Schema)

CREATE TABLE IF NOT EXISTS games (
    title_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    publisher TEXT NOT NULL DEFAULT '',
    console TEXT NOT NULL CHECK (console IN ('switch1', 'switch2')),
    format TEXT NOT NULL DEFAULT 'NSP',
    status TEXT NOT NULL CHECK (status IN ('perfect', 'playable', 'ingame', 'menus', 'boots', 'nothing')),
    display_version TEXT NOT NULL DEFAULT '1.0.0',
    switch_hw_target_hz INTEGER NOT NULL DEFAULT 60,
    verified_fps_switch REAL,
    verified_fps_unbounded REAL,
    verified_p50_ms REAL,
    verified_p99_ms REAL,
    verified_low1_fps REAL,
    verified_jitter_ms REAL,
    verified_peak_ram_mb INTEGER,
    verified_resolution TEXT NOT NULL DEFAULT '1920x1080',
    verified_scene TEXT NOT NULL DEFAULT '',
    screenshot_url TEXT,
    notes TEXT NOT NULL DEFAULT '',
    verified_version TEXT NOT NULL DEFAULT '0.3.0',
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS reports (
    id TEXT PRIMARY KEY,
    title_id TEXT NOT NULL,
    title_name TEXT NOT NULL,
    console TEXT NOT NULL CHECK (console IN ('switch1', 'switch2')),
    status TEXT NOT NULL CHECK (status IN ('perfect', 'playable', 'ingame', 'menus', 'boots', 'nothing')),
    emulator_version TEXT NOT NULL,
    game_version TEXT NOT NULL DEFAULT '',
    os TEXT NOT NULL,
    gpu_vendor TEXT NOT NULL,
    gpu_model TEXT NOT NULL,
    graphics_backend TEXT NOT NULL DEFAULT 'Vulkan',
    docked INTEGER NOT NULL DEFAULT 1,
    resolution_scale REAL NOT NULL DEFAULT 1.0,
    vsync_mode TEXT NOT NULL DEFAULT 'Switch',
    avg_fps REAL,
    notes TEXT NOT NULL DEFAULT '',
    sanitized_log TEXT,
    log_expires_at TEXT,
    reporter_hash TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS rate_limits (
    ip_hash TEXT NOT NULL,
    window_bucket INTEGER NOT NULL,
    request_count INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY (ip_hash, window_bucket)
);

CREATE INDEX IF NOT EXISTS idx_games_console_status ON games (console, status, name);
CREATE INDEX IF NOT EXISTS idx_games_name ON games (name COLLATE NOCASE);
CREATE INDEX IF NOT EXISTS idx_reports_title_created ON reports (title_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_reports_log_expiry ON reports (log_expires_at);
