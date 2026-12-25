// SPDX-License-Identifier: MIT
// Unit tests for SwitchEmu Compatibility Portal privacy sanitization & schema integrity.

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, "..");

function sanitizeUserText(raw, maxLen) {
    const lines = raw.replace(/\r\n/g, "\n").split("\n");
    const out = [];
    let totalLen = 0;
    for (const line of lines) {
        const lower = line.toLowerCase();
        let cleaned = line;
        if (
            (lower.includes("_key") || lower.includes("master_key") || lower.includes("titlekek")) &&
            line.includes("=")
        ) {
            cleaned = "[REDACTED_KEY_LINE]";
        } else {
            cleaned = cleaned
                .replace(/[A-Za-z]:\\Users\\[^\\\s"'<>|]+/g, "<HOME>")
                .replace(/[A-Za-z]:\/Users\/[^\/\s"'<>|]+/g, "<HOME>")
                .replace(/\/(home|Users)\/[^\/\s"'<>|]+/g, "/<HOME>")
                .replace(/([=:]\s*)[0-9a-fA-F]{32,}/g, "$1[REDACTED_HEX]");
        }
        if (totalLen + cleaned.length + 1 > maxLen) {
            out.push("...[truncated]");
            break;
        }
        out.push(cleaned);
        totalLen += cleaned.length + 1;
    }
    return out.join("\n").trim();
}

test("privacy sanitizer strips paths, usernames, and keys while preserving 16-hex Title IDs", () => {
    const sample = [
        "INFO loading C:\\Users\\Randy\\Roms\\nssr.nup",
        "INFO mac /Users/alice/games/botw.xci",
        "INFO linux /home/bob/saves/01007ef00011e000",
        "master_key_00 = 0123456789abcdef0123456789abcdef",
        "INFO title_id=04008e001f098000 secret=deadbeefdeadbeefdeadbeefdeadbeef",
    ].join("\n");

    const clean = sanitizeUserText(sample, 32768);
    assert.ok(!clean.includes("Randy"));
    assert.ok(!clean.includes("alice"));
    assert.ok(!clean.includes("bob"));
    assert.ok(!clean.includes("0123456789abcdef0123456789abcdef"));
    assert.ok(!clean.includes("deadbeefdeadbeefdeadbeefdeadbeef"));
    assert.ok(clean.includes("[REDACTED_KEY_LINE]"));
    assert.ok(clean.includes("[REDACTED_HEX]"));
    assert.ok(clean.includes("01007ef00011e000"));
    assert.ok(clean.includes("04008e001f098000"));
});

test("wrangler.jsonc enables observability logs, traces, and current compatibility_date", () => {
    const cfg = JSON.parse(fs.readFileSync(path.join(rootDir, "wrangler.jsonc"), "utf8"));
    assert.equal(cfg.observability?.enabled, true);
    assert.equal(cfg.observability?.traces?.enabled, true);
    assert.match(cfg.compatibility_date, /^2026-\d{2}-\d{2}$/);
    assert.equal(cfg.assets?.binding, "ASSETS");
    assert.ok(Array.isArray(cfg.d1_databases) && cfg.d1_databases.length === 1);
});

test("SQL schema defines games, reports, rate_limits, dumps, honest tiers, and box art", () => {
    const sql = fs.readFileSync(path.join(rootDir, "migrations", "0001_init.sql"), "utf8");
    assert.ok(sql.includes("CREATE TABLE IF NOT EXISTS games"));
    assert.ok(sql.includes("CREATE TABLE IF NOT EXISTS reports"));
    assert.ok(sql.includes("CREATE TABLE IF NOT EXISTS rate_limits"));
    assert.ok(sql.includes("log_expires_at"));
    assert.ok(sql.includes("idx_reports_log_expiry"));

    const dumpSql = fs.readFileSync(
        path.join(rootDir, "migrations", "0003_diagnostic_dumps.sql"),
        "utf8"
    );
    assert.ok(dumpSql.includes("CREATE TABLE IF NOT EXISTS diagnostic_dumps"));
    assert.ok(dumpSql.includes("panic_info"));
    assert.ok(dumpSql.includes("idx_dumps_expires"));

    const m4 = fs.readFileSync(
        path.join(rootDir, "migrations", "0004_full_catalog_and_honest_tiers.sql"),
        "utf8"
    );
    assert.ok(m4.includes("'untested'"));
    assert.ok(m4.includes("box_art_url"));
    assert.ok(m4.includes("known_issues"));

    const m5 = fs.readFileSync(
        path.join(rootDir, "migrations", "0005_honest_verified_statuses.sql"),
        "utf8"
    );
    assert.ok(!m5.includes(", 'perfect',"), "No unproven 'perfect' claims allowed in verified seed");
    assert.ok(m5.includes("'playable'"));
    assert.ok(m5.includes("'ingame'"));
    assert.ok(m5.includes("'menus'"));

    const m7 = fs.readFileSync(
        path.join(rootDir, "migrations", "0007_v040_native_4k_telemetry.sql"),
        "utf8"
    );
    assert.ok(!m7.includes("status = 'perfect'"), "No unproven 'perfect' claims in v0.4.0 migration");
    assert.ok(!m7.includes(", 'perfect',"), "No unproven 'perfect' report claims in v0.4.0 migration");
    assert.ok(m7.includes("3840x2160"));
    assert.ok(m7.includes("040077201be50000"));
    assert.ok(m7.includes("0100f43008c44000"));

    const workerSrc = fs.readFileSync(path.join(rootDir, "src", "index.ts"), "utf8");
    const httpSrc = fs.readFileSync(path.join(rootDir, "src", "lib", "http.ts"), "utf8");
    assert.ok(httpSrc.includes("https://img-eshop.cdn.nintendo.net"));
    assert.ok(httpSrc.includes("https://assets.nintendo.com"));
    assert.ok(workerSrc.includes("total_pages"));

    const html = fs.readFileSync(path.join(rootDir, "public", "index.html"), "utf8");
    assert.ok(html.includes("https://discord.gg/UJwzDaa5aY"));
    assert.ok(html.includes('id="dumpModal"'));
    assert.ok(html.includes('data-status="untested"'));
    assert.ok(html.includes('class="tier-guide"'));
});

test("the breakdown bar, its legend and the tier key share one set of colors", () => {
    const read = (f) => fs.readFileSync(path.join(rootDir, "public", f), "utf8");
    const css = read("styles.css");
    const colors = new Set();
    for (const tier of ["perfect", "playable", "ingame", "menus", "boots", "nothing", "untested"]) {
        const defs = [...css.matchAll(new RegExp(`--dot-${tier}: (#[0-9a-f]{6});`, "g"))];
        assert.equal(defs.length, 1, `--dot-${tier} must be defined once, for both themes`);
        colors.add(defs[0][1]);
        assert.ok(read("index.html").includes(`class="dot" style="background:var(--dot-${tier})"`), tier);
    }
    assert.equal(colors.size, 7, "every tier needs its own color");
    assert.equal(read("app.js").match(/var\(--dot-\$\{key\}\)/g).length, 2);
});

test("every page and the report form link to the GitHub repository for stars", async () => {
    const { LINKS, STAR_ICON } = await import("../src/site.ts");
    const star = new RegExp(`<a class="btn btn-ghost btn-star" href="${LINKS.github}"[^>]*><svg [^>]*>.*?</svg>Star on GitHub</a>`);
    const home = fs.readFileSync(path.join(rootDir, "public", "index.html"), "utf8");
    assert.match(home, star);
    assert.ok(home.includes(STAR_ICON), "the static page and the rendered pages use one icon");
    assert.match(fs.readFileSync(path.join(rootDir, "src", "pages.ts"), "utf8"), /btn-star" href="\$\{LINKS\.github\}">\$\{STAR_ICON\}Star on GitHub/);
    assert.ok(fs.readFileSync(path.join(rootDir, "public", "app.js"), "utf8").includes(`star.href = "${LINKS.github}"`));
});

test("logo-colored buttons and selected filters keep readable labels", () => {
    const css = fs.readFileSync(path.join(rootDir, "public", "styles.css"), "utf8");
    const token = (name) => {
        const defs = [...css.matchAll(new RegExp(`--${name}: (#[0-9a-f]{6});`, "g"))];
        assert.equal(defs.length, 1, `--${name} must be defined once, for both themes`);
        return defs[0][1];
    };
    const luminance = (hex) => {
        const [r, g, b] = [1, 3, 5].map((i) => {
            const c = parseInt(hex.slice(i, i + 2), 16) / 255;
            return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
        });
        return 0.2126 * r + 0.7152 * g + 0.0722 * b;
    };
    const contrast = (a, b) => {
        const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x);
        return (hi + 0.05) / (lo + 0.05);
    };
    const ink = token("logo-ink");
    for (const fill of ["logo-cyan", "logo-red", "dot-perfect", "dot-playable", "dot-ingame", "dot-menus", "dot-boots"]) {
        assert.ok(contrast(ink, token(fill)) >= 4.5, `dark label on --${fill}`);
    }
    for (const fill of ["dot-nothing", "dot-untested"]) {
        assert.ok(contrast("#ffffff", token(fill)) >= 4.5, `white label on --${fill}`);
    }
});

test("multi-tier refresh-rate benchmarks recommend highest passing quality preset per GPU", async () => {
    const { meetsRefreshTarget, recommendPresetsByGpu } = await import("../src/data.ts");
    const { renderGameHtml, renderGameMarkdown } = await import("../src/pages.ts");
    const { buildOpenApi } = await import("../src/feeds.ts");

    assert.equal(meetsRefreshTarget(28.75, 30), true);
    assert.equal(meetsRefreshTarget(59.5, 60), true);
    assert.equal(meetsRefreshTarget(118.9, 120), true);
    assert.equal(meetsRefreshTarget(140.0, 144), true);
    assert.equal(meetsRefreshTarget(45.0, 60), false);

    const sampleBench = [
        {
            id: "b1",
            title_id: "0100000000010000",
            gpu_tier: "Intel Iris Xe (96 EU)",
            gpu_vendor: "Intel",
            os: "Windows 11",
            quality_preset: "900p",
            resolution: "1600x900",
            docked: 1,
            resolution_scale: 1.0,
            texture_recompression: 0,
            auto_tune: 0,
            avg_fps: 77.23,
            p50_ms: 12.01,
            p95_ms: 19.84,
            low1_fps: 40.12,
            peak_ram_mb: 7027,
            peak_vram_mb: null,
            target_30hz_pass: 1,
            target_60hz_pass: 1,
            target_120hz_pass: 0,
            target_144hz_pass: 0,
            recommended_for_hz: "60 Hz, 30 Hz",
            emulator_version: "0.4.0",
            scene: "Mushroom Kingdom live 3D",
            measured_at: "2026-12-25 16:00:00",
        },
        {
            id: "b2",
            title_id: "0100000000010000",
            gpu_tier: "Intel Iris Xe (96 EU)",
            gpu_vendor: "Intel",
            os: "Windows 11",
            quality_preset: "4K",
            resolution: "3840x2160",
            docked: 1,
            resolution_scale: 2.0,
            texture_recompression: 0,
            auto_tune: 0,
            avg_fps: 18.12,
            p50_ms: 48.04,
            p95_ms: 105.9,
            low1_fps: 7.06,
            peak_ram_mb: 9138,
            peak_vram_mb: null,
            target_30hz_pass: 0,
            target_60hz_pass: 0,
            target_120hz_pass: 0,
            target_144hz_pass: 0,
            recommended_for_hz: "",
            emulator_version: "0.4.0",
            scene: "Mushroom Kingdom 4K live 3D",
            measured_at: "2026-12-25 16:00:00",
        },
    ];

    const recs = recommendPresetsByGpu(sampleBench);
    assert.equal(recs.length, 1);
    assert.equal(recs[0].byHz[30].preset, "900p");
    assert.equal(recs[0].byHz[30].met, true);
    assert.equal(recs[0].byHz[60].preset, "900p");
    assert.equal(recs[0].byHz[60].met, true);
    assert.equal(recs[0].byHz[120].met, false);

    const game = {
        title_id: "0100000000010000",
        nsuid: "70010000001130",
        name: "Super Mario Odyssey",
        publisher: "Nintendo",
        console: "switch1",
        format: "NSP",
        status: "playable",
        display_version: "1.0.0",
        switch_hw_target_hz: 60,
        verified_fps_switch: 58.0,
        verified_fps_unbounded: 77.23,
        verified_p50_ms: 12.01,
        verified_p99_ms: 24.0,
        verified_low1_fps: 40.12,
        verified_jitter_ms: 4.24,
        verified_peak_ram_mb: 7027,
        verified_resolution: "1600x900",
        verified_scene: "Mushroom Kingdom live 3D",
        screenshot_url: "/screenshots/game-odyssey.jpg",
        box_art_url: null,
        banner_url: null,
        release_date: "2017-10-27",
        genres: "Platformer",
        notes: "",
        known_issues: "",
        verified_version: "0.4.0",
        tested: 1,
        updated_at: "2026-12-25 16:00:00",
    };

    const html = renderGameHtml({ game, benchmarks: sampleBench, reports: [], sameName: [], related: [] }, "0.4.0", "0.4.0");
    assert.ok(html.includes("Quality &amp; refresh-rate benchmarks (30 / 60 / 120 / 144 Hz)"));
    assert.ok(html.includes("--auto-tune --auto-target-fps"));
    assert.ok(html.includes("77.23"));

    const md = renderGameMarkdown({ game, benchmarks: sampleBench, reports: [], sameName: [], related: [] });
    assert.ok(md.includes("## Quality & refresh-rate benchmarks (30 / 60 / 120 / 144 Hz)"));
    assert.ok(md.includes("Intel Iris Xe (96 EU)"));

    const openapi = buildOpenApi("0.4.0");
    assert.ok(openapi.components.schemas.Benchmark);
    assert.ok(openapi.components.schemas.GameDetail.properties.benchmarks);

    const m8 = fs.readFileSync(
        path.join(rootDir, "migrations", "0008_multitier_refresh_benchmarks.sql"),
        "utf8"
    );
    assert.ok(m8.includes("CREATE TABLE IF NOT EXISTS game_benchmarks"));
    assert.ok(!m8.includes("status = 'perfect'"), "No unproven 'perfect' claims in v0.4.1 benchmark migration");
});
