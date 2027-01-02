// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup
// D1 reads behind the SEO and agent-facing pages, plus the wording derived from them.

import type { AppEnv, BenchmarkRow, GameRow, ReportRow } from "./index.ts";
import { clip, fmtInt, plural } from "./lib/text.ts";
import { nameWithConsole, tierOf } from "./site.ts";

export interface PortalStats {
    total_games: number;
    tested_games: number;
    /** Tested titles with a measured frame rate. */
    measured_games: number;
    /** Tested titles with nothing recorded beyond a first gameplay check. */
    initial_check_games: number;
    consoles: Record<string, number>;
    tested_consoles: Record<string, number>;
    statuses: Record<string, number>;
    /** Tier counts split by console: `by_console.switch2.playable`. */
    by_console: Record<string, Record<string, number>>;
    total_reports: number;
    community_reports: number;
    lab_reports: number;
    verified_media_count: number;
    box_art_count: number;
    updated_at: string;
    portal_version: string;
}

/** Community submissions get a random UUID; maintainer lab runs are seeded with readable ids. */
const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

export function isCommunityReport(report: Pick<ReportRow, "id">): boolean {
    return UUID_RE.test(report.id);
}

/**
 * Titles that exist only because someone typed them into the report form have none of the official
 * catalog metadata. They stay viewable, but are kept out of search indexes, sitemaps and llms.txt so
 * the form cannot be used to publish spam pages under this domain.
 */
export function isCatalogTitle(g: Pick<GameRow, "nsuid" | "publisher" | "box_art_url">): boolean {
    return Boolean(g.nsuid || g.publisher || g.box_art_url);
}
const CATALOG_SQL = "(nsuid != '' OR publisher != '' OR COALESCE(box_art_url, '') != '')";

export async function loadStats(env: AppEnv): Promise<PortalStats> {
    const [groups, reports] = await Promise.all([
        env.DB.prepare(
            `SELECT console, status, COUNT(*) AS n,
                    SUM(verified_fps_unbounded IS NOT NULL OR screenshot_url IS NOT NULL) AS media,
                    SUM(COALESCE(verified_fps_unbounded, verified_fps_switch) IS NOT NULL) AS measured,
                    SUM(COALESCE(verified_fps_unbounded, verified_fps_switch) IS NULL
                        AND COALESCE(screenshot_url, '') = '' AND verified_scene != '') AS initial,
                    SUM(COALESCE(box_art_url, '') != '') AS art,
                    MAX(updated_at) AS updated
             FROM games GROUP BY console, status`
        ).all<{
            console: string;
            status: string;
            n: number;
            media: number;
            measured: number;
            initial: number;
            art: number;
            updated: string;
        }>(),
        env.DB.prepare("SELECT id FROM reports").all<{ id: string }>(),
    ]);

    const emptyTiers = (): Record<string, number> => ({
        perfect: 0,
        playable: 0,
        ingame: 0,
        menus: 0,
        boots: 0,
        nothing: 0,
        untested: 0,
    });
    const stats: PortalStats = {
        total_games: 0,
        tested_games: 0,
        measured_games: 0,
        initial_check_games: 0,
        consoles: { switch1: 0, switch2: 0 },
        tested_consoles: { switch1: 0, switch2: 0 },
        statuses: emptyTiers(),
        by_console: { switch1: emptyTiers(), switch2: emptyTiers() },
        total_reports: reports.results.length,
        community_reports: reports.results.filter(isCommunityReport).length,
        lab_reports: 0,
        verified_media_count: 0,
        box_art_count: 0,
        updated_at: "",
        portal_version: env.PORTAL_VERSION ?? "0.6.0",
    };
    stats.lab_reports = stats.total_reports - stats.community_reports;

    for (const row of groups.results) {
        stats.total_games += row.n;
        stats.consoles[row.console] = (stats.consoles[row.console] ?? 0) + row.n;
        stats.statuses[row.status] = (stats.statuses[row.status] ?? 0) + row.n;
        const tiers = (stats.by_console[row.console] ??= emptyTiers());
        tiers[row.status] = (tiers[row.status] ?? 0) + row.n;
        if (row.status !== "untested") {
            stats.tested_games += row.n;
            stats.measured_games += row.measured;
            stats.initial_check_games += row.initial;
            stats.tested_consoles[row.console] = (stats.tested_consoles[row.console] ?? 0) + row.n;
        }
        stats.verified_media_count += row.media;
        stats.box_art_count += row.art;
        if (row.updated > stats.updated_at) {
            stats.updated_at = row.updated;
        }
    }
    return stats;
}

const REPORT_COLUMNS = `id, title_id, title_name, console, status, emulator_version, game_version,
    os, gpu_vendor, gpu_model, graphics_backend, docked, resolution_scale,
    vsync_mode, avg_fps, notes, created_at`;

export type PublicReport = Omit<ReportRow, "sanitized_log" | "log_expires_at">;

export interface GamePageData {
    game: GameRow;
    benchmarks: BenchmarkRow[];
    reports: PublicReport[];
    /** Other catalog entries with the same name (regional releases, re-releases). */
    sameName: Pick<GameRow, "title_id" | "name" | "console" | "status" | "release_date">[];
    related: Pick<GameRow, "title_id" | "name" | "console" | "status">[];
}

export async function loadGamePage(env: AppEnv, titleId: string): Promise<GamePageData | null> {
    const game = await env.DB.prepare("SELECT * FROM games WHERE title_id = ?1").bind(titleId).first<GameRow>();
    if (!game) {
        return null;
    }
    const [benchmarks, reports, sameName, related] = await Promise.all([
        env.DB.prepare(
            `SELECT id, title_id, gpu_tier, gpu_vendor, os, quality_preset, resolution,
                    docked, resolution_scale, texture_recompression, auto_tune,
                    avg_fps, p50_ms, p95_ms, low1_fps, peak_ram_mb, peak_vram_mb,
                    target_30hz_pass, target_60hz_pass, target_120hz_pass, target_144hz_pass,
                    recommended_for_hz, emulator_version, scene, measured_at
             FROM game_benchmarks
             WHERE title_id = ?1
             ORDER BY gpu_vendor ASC, resolution_scale ASC, quality_preset ASC`
        )
            .bind(titleId)
            .all<BenchmarkRow>()
            .then((r) => r.results)
            .catch(() => [] as BenchmarkRow[]),
        env.DB.prepare(
            `SELECT ${REPORT_COLUMNS} FROM reports WHERE title_id = ?1 ORDER BY created_at DESC LIMIT 20`
        )
            .bind(titleId)
            .all<PublicReport>(),
        env.DB.prepare(
            `SELECT title_id, name, console, status, release_date FROM games
             WHERE name = ?1 COLLATE NOCASE AND title_id != ?2 ORDER BY title_id LIMIT 8`
        )
            .bind(game.name, titleId)
            .all<GamePageData["sameName"][number]>(),
        env.DB.prepare(
            `SELECT title_id, name, console, status FROM games
             WHERE tested = 1 AND console = ?1 AND title_id != ?2 AND ${CATALOG_SQL}
             ORDER BY (publisher = ?3 AND publisher != '') DESC, (verified_fps_unbounded IS NOT NULL) DESC,
                      name COLLATE NOCASE
             LIMIT 8`
        )
            .bind(game.console, titleId, game.publisher)
            .all<GamePageData["related"][number]>(),
    ]);
    return { game, benchmarks, reports: reports.results, sameName: sameName.results, related: related.results };
}

/** Same ordering as the portal's default "Tested & Featured" sort, so the first paint matches the SPA. */
export async function loadFeatured(env: AppEnv, limit: number): Promise<GameRow[]> {
    const res = await env.DB.prepare(
        `SELECT g.*, (SELECT COUNT(*) FROM reports r WHERE r.title_id = g.title_id) AS report_count
         FROM games g
         ORDER BY g.tested DESC, (g.verified_fps_unbounded IS NOT NULL) DESC, (g.screenshot_url IS NOT NULL) DESC,
                  (g.console = 'switch2') DESC, g.release_date DESC, g.name COLLATE NOCASE ASC
         LIMIT ?1`
    )
        .bind(limit)
        .all<GameRow>();
    return res.results;
}

export async function loadTested(env: AppEnv): Promise<GameRow[]> {
    const res = await env.DB.prepare(
        `SELECT * FROM games WHERE tested = 1 AND ${CATALOG_SQL}
         ORDER BY (console = 'switch2') DESC, (COALESCE(verified_fps_unbounded, verified_fps_switch) IS NOT NULL) DESC,
                  name COLLATE NOCASE, title_id`
    ).all<GameRow>();
    return res.results;
}

export interface FpsRange {
    lo: number | null;
    hi: number | null;
    n: number;
}

/** Spread of measured native 4K averages on Switch 2 titles, used to answer "does it run well?". */
export async function loadSwitch2FpsRange(env: AppEnv): Promise<FpsRange> {
    const row = await env.DB.prepare(
        `SELECT MIN(verified_fps_unbounded) AS lo, MAX(verified_fps_unbounded) AS hi, COUNT(*) AS n FROM games
         WHERE tested = 1 AND console = 'switch2' AND verified_resolution = '3840x2160'
           AND verified_fps_unbounded IS NOT NULL`
    ).first<FpsRange>();
    return row ?? { lo: null, hi: null, n: 0 };
}

export type HubKey = "tested" | "switch2" | "switch1";
export const HUB_PAGE_SIZE = 100;

const HUB_WHERE: Record<HubKey, string> = {
    tested: `tested = 1 AND ${CATALOG_SQL}`,
    switch2: `console = 'switch2' AND ${CATALOG_SQL}`,
    switch1: `console = 'switch1' AND ${CATALOG_SQL}`,
};

export type HubRow = Pick<
    GameRow,
    | "title_id"
    | "name"
    | "publisher"
    | "console"
    | "status"
    | "release_date"
    | "verified_fps_unbounded"
    | "verified_fps_switch"
    | "verified_resolution"
    | "verified_scene"
    | "verified_version"
    | "screenshot_url"
>;

export async function loadHub(env: AppEnv, hub: HubKey, page: number): Promise<{ total: number; rows: HubRow[] }> {
    const [count, rows] = await Promise.all([
        env.DB.prepare(`SELECT COUNT(*) AS n FROM games WHERE ${HUB_WHERE[hub]}`).first<{ n: number }>(),
        env.DB.prepare(
            `SELECT title_id, name, publisher, console, status, release_date, verified_fps_unbounded,
                    verified_fps_switch, verified_resolution, verified_scene, verified_version, screenshot_url
             FROM games WHERE ${HUB_WHERE[hub]}
             ORDER BY tested DESC, name COLLATE NOCASE, title_id LIMIT ?1 OFFSET ?2`
        )
            .bind(HUB_PAGE_SIZE, (page - 1) * HUB_PAGE_SIZE)
            .all<HubRow>(),
    ]);
    return { total: count?.n ?? 0, rows: rows.results };
}

export type SitemapRow = Pick<GameRow, "title_id" | "name" | "console" | "tested" | "screenshot_url" | "updated_at">;
export const SITEMAP_SHARD_SIZE = 5000;

export async function countCatalog(env: AppEnv): Promise<{ n: number; updated: string }> {
    const row = await env.DB.prepare(
        `SELECT COUNT(*) AS n, COALESCE(MAX(updated_at), '') AS updated FROM games WHERE ${CATALOG_SQL}`
    ).first<{ n: number; updated: string }>();
    return row ?? { n: 0, updated: "" };
}

export async function loadSitemapRows(
    env: AppEnv,
    kind: "tested" | "switch2" | "catalog",
    shard = 1
): Promise<SitemapRow[]> {
    const where = kind === "catalog" ? CATALOG_SQL : HUB_WHERE[kind];
    const limit = kind === "catalog" ? SITEMAP_SHARD_SIZE : 50_000;
    const res = await env.DB.prepare(
        `SELECT title_id, name, console, tested, screenshot_url, updated_at FROM games
         WHERE ${where} ORDER BY title_id LIMIT ?1 OFFSET ?2`
    )
        .bind(limit, (shard - 1) * limit)
        .all<SitemapRow>();
    return res.results;
}

/** Tested pages touched since the last daily run, for IndexNow. */
export async function loadRecentlyUpdated(env: AppEnv, hours: number): Promise<string[]> {
    const res = await env.DB.prepare(
        `SELECT title_id FROM games
         WHERE tested = 1 AND ${CATALOG_SQL} AND updated_at >= datetime('now', ?1)
         ORDER BY updated_at DESC LIMIT 1000`
    )
        .bind(`-${hours} hours`)
        .all<{ title_id: string }>();
    return res.results.map((r) => r.title_id);
}

/** Most recently updated tested catalog titles, for the RSS 2.0 compatibility feed. */
export async function loadRecentTestedForFeed(env: AppEnv, limit = 30): Promise<GameRow[]> {
    const res = await env.DB.prepare(
        `SELECT * FROM games
         WHERE tested = 1 AND ${CATALOG_SQL}
         ORDER BY updated_at DESC, (verified_fps_unbounded IS NOT NULL) DESC, name COLLATE NOCASE ASC
         LIMIT ?1`
    )
        .bind(limit)
        .all<GameRow>();
    return res.results;
}

// ---------------------------------------------------------------------------------------------
// Wording
// ---------------------------------------------------------------------------------------------

type TierFields = Pick<
    GameRow,
    "status" | "verified_scene" | "verified_fps_unbounded" | "verified_fps_switch" | "screenshot_url"
>;

/** A tier that comes from community reports must never read as if the project had verified it. */
export function isCommunityTier(g: Pick<TierFields, "status" | "verified_scene">): boolean {
    return g.status !== "untested" && g.verified_scene === "";
}

/** Rated by the project after one short check, with no frame rate or screenshot to back it up. */
export function isInitialCheck(g: TierFields): boolean {
    return g.status !== "untested" && !isCommunityTier(g) && measuredFps(g) === null && !g.screenshot_url;
}

export function tierLabel(g: TierFields): string {
    const label = tierOf(g.status).label;
    if (isCommunityTier(g)) {
        return `${label} (community-reported)`;
    }
    return isInitialCheck(g) ? `${label} (initial check only)` : label;
}

/** Separate reporters needed before community reports can rate a title the project has not tested. */
export const COMMUNITY_QUORUM = 3;
const COMMUNITY_RANK = ["nothing", "boots", "menus", "ingame", "playable"];

/**
 * The middle rating across reporters, counting only each reporter's latest report, so one person
 * cannot set or swing a tier. Null below the quorum. "Perfect" counts as Playable, because only
 * project testing can award Perfect. Expects reports oldest first.
 */
export function communityTier(reports: { id: string; status: string; reporter_hash: string }[]): string | null {
    const latest = new Map<string, number>();
    for (const r of reports.filter(isCommunityReport)) {
        latest.set(r.reporter_hash, COMMUNITY_RANK.indexOf(r.status === "perfect" ? "playable" : r.status));
    }
    if (latest.size < COMMUNITY_QUORUM) {
        return null;
    }
    const ranks = [...latest.values()].sort((a, b) => a - b);
    return COMMUNITY_RANK[ranks[(ranks.length - 1) >> 1] ?? 0] ?? null;
}

/** "32 have a measured frame rate; 81 have had only an initial gameplay check." */
export function evidenceSentence(s: PortalStats): string {
    return `Of the tested titles, ${fmtInt(s.measured_games)} have a measured frame rate and ${fmtInt(s.initial_check_games)} have had only an initial gameplay check.`;
}

/** Single runs can be rated higher or lower than the title. Say which rating is the current one. */
export function reportTierNote(game: TierFields, reports: Pick<ReportRow, "status">[]): string | null {
    return reports.some((r) => r.status !== game.status)
        ? `Each rating below describes one run on the version it names. The current tier for this title is ${tierLabel(game)}.`
        : null;
}

type FpsFields = Pick<GameRow, "verified_fps_unbounded" | "verified_fps_switch" | "verified_resolution">;

export function measuredFps(g: Omit<FpsFields, "verified_resolution">): { fps: number; mode: string } | null {
    if (g.verified_fps_unbounded != null) {
        return { fps: g.verified_fps_unbounded, mode: "uncapped" };
    }
    if (g.verified_fps_switch != null) {
        return { fps: g.verified_fps_switch, mode: "Switch VSync" };
    }
    return null;
}

export function resolutionLabel(resolution: string): string {
    const text = resolution.replace(/x/i, "×");
    if (resolution === "3840x2160") {
        return `${text} (4K)`;
    }
    return resolution === "1920x1080" ? `${text} (1080p)` : text;
}

/** "48.15 FPS (uncapped) at 3840×2160 (4K)", or null when nothing was measured. */
export function fpsPhrase(g: FpsFields): string | null {
    const m = measuredFps(g);
    if (!m) {
        return null;
    }
    const at = g.verified_resolution ? ` at ${resolutionLabel(g.verified_resolution)}` : "";
    return `${m.fps} FPS (${m.mode})${at}`;
}

/** Call out results far below full speed, so "Playable" is never read as "full speed". */
export function speedCaveat(g: FpsFields & Pick<GameRow, "switch_hw_target_hz">): string | null {
    const m = measuredFps(g);
    if (!m || !g.switch_hw_target_hz || m.fps >= g.switch_hw_target_hz * 0.5) {
        return null;
    }
    return `That is less than half of the game's ${g.switch_hw_target_hz} Hz target on real hardware, so expect slow gameplay at this resolution on a similar PC.`;
}

export const REFRESH_TARGETS = [30, 60, 120, 144] as const;
export type RefreshTargetHz = (typeof REFRESH_TARGETS)[number];

const PRESET_ORDER: Record<string, number> = {
    "720p": 1,
    "900p": 2,
    "1080p": 3,
    "1440p": 4,
    "1620p": 5,
    "4K": 6,
    "Auto-Tune": 3.5,
};

export function meetsRefreshTarget(fps: number, targetHz: RefreshTargetHz): boolean {
    return fps >= targetHz * 0.95;
}

export interface GpuHzRecommendation {
    gpu_tier: string;
    gpu_vendor: string;
    os: string;
    byHz: Record<RefreshTargetHz, { preset: string; fps: number; met: boolean }>;
}

/**
 * Picks the highest verified quality preset meeting >= 95% of each refresh target (30/60/120/144 Hz)
 * per GPU tier, falling back to the fastest tested preset when below target.
 */
export function recommendPresetsByGpu(benchmarks: BenchmarkRow[]): GpuHzRecommendation[] {
    const groups = new Map<string, BenchmarkRow[]>();
    for (const row of benchmarks) {
        const list = groups.get(row.gpu_tier) ?? [];
        list.push(row);
        groups.set(row.gpu_tier, list);
    }
    const rank = (row: BenchmarkRow): number =>
        (PRESET_ORDER[row.quality_preset] ?? row.resolution_scale * 2) * 1000 + row.avg_fps;
    const out: GpuHzRecommendation[] = [];
    for (const [gpu_tier, rows] of groups) {
        const first = rows[0]!;
        const byHz = {} as Record<RefreshTargetHz, { preset: string; fps: number; met: boolean }>;
        for (const hz of REFRESH_TARGETS) {
            const passing = rows.filter((r) => meetsRefreshTarget(r.avg_fps, hz));
            if (passing.length > 0) {
                const best = passing.sort((a, b) => rank(b) - rank(a))[0]!;
                byHz[hz] = { preset: best.quality_preset, fps: best.avg_fps, met: true };
            } else {
                const fastest = [...rows].sort((a, b) => b.avg_fps - a.avg_fps)[0]!;
                byHz[hz] = { preset: fastest.quality_preset, fps: fastest.avg_fps, met: false };
            }
        }
        out.push({ gpu_tier, gpu_vendor: first.gpu_vendor, os: first.os, byHz });
    }
    return out;
}

/** One or two factual sentences about a title. Used for meta descriptions, Markdown and llms files. */
export function gameSummary(game: GameRow, reportCount: number): string {
    const who = nameWithConsole(game.name, game.console);
    if (game.status === "untested" && reportCount > 0) {
        return `${who} has no SwitchEmu rating yet. The project has not tested it; ${plural(reportCount, "community report")} so far. Title ID ${game.title_id}.`;
    }
    if (game.status === "untested") {
        return `${who} is in the SwitchEmu catalog but has not been tested yet, so its compatibility is unknown. Title ID ${game.title_id}. Tested it? Submit a report.`;
    }
    const parts: string[] = [];
    const version = game.verified_version ? ` v${game.verified_version}` : "";
    const fps = fpsPhrase(game);
    if (isCommunityTier(game)) {
        parts.push(`${who} is reported as ${tierOf(game.status).label} on SwitchEmu${version} by the community; not yet confirmed by project testing.`);
    } else if (fps) {
        parts.push(`${who} is rated ${tierOf(game.status).label} on SwitchEmu${version}. Measured ${fps}.`);
    } else {
        parts.push(`${who} is rated ${tierOf(game.status).label} on SwitchEmu${version} after ${isInitialCheck(game) ? "an initial check only" : "a gameplay check"}; no frame rate has been measured yet.`);
    }
    if (game.known_issues) {
        parts.push(`Known issues: ${clip(game.known_issues, 110)}`);
    }
    if (reportCount > 0) {
        parts.push(`${plural(reportCount, "test report")}.`);
    }
    parts.push(`Title ID ${game.title_id}.`);
    return parts.join(" ");
}
