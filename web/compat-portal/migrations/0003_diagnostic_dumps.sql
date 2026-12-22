-- SPDX-License-Identifier: MIT
-- SwitchEmu Privacy-Sanitized Crash & Diagnostic App Dumps (30-day auto-expiry)

CREATE TABLE IF NOT EXISTS diagnostic_dumps (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL CHECK (kind IN ('bug_report', 'crash_dump', 'performance_glitch', 'feature_request')),
    emulator_version TEXT NOT NULL,
    console TEXT NOT NULL DEFAULT 'unknown',
    title_id TEXT NOT NULL DEFAULT '',
    title_name TEXT NOT NULL DEFAULT '',
    game_version TEXT NOT NULL DEFAULT '',
    os TEXT NOT NULL,
    cpu_arch TEXT NOT NULL DEFAULT '',
    cpu_threads INTEGER NOT NULL DEFAULT 0,
    gpu_model TEXT NOT NULL DEFAULT '',
    graphics_backend TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL DEFAULT '',
    panic_info TEXT,
    sanitized_config TEXT,
    sanitized_log TEXT,
    uploader_hash TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_dumps_created ON diagnostic_dumps (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_dumps_expires ON diagnostic_dumps (expires_at);
