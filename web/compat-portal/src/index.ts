// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup
// SwitchEmu Compatibility Database & Community Report Portal (Cloudflare Worker)

import {
    communityTier,
    countCatalog,
    isCatalogTitle,
    loadFeatured,
    loadGamePage,
    loadHub,
    loadRecentlyUpdated,
    loadRecentTestedForFeed,
    loadSitemapRows,
    loadStats,
    loadSwitch2FpsRange,
    loadTested,
    HUB_PAGE_SIZE,
} from "./data.ts";
import type { HubKey } from "./data.ts";
import {
    buildApiCatalog,
    buildOpenApi,
    catalogShardCount,
    renderCompatRss,
    renderCoreSitemap,
    renderGameSitemap,
    renderLlms,
    renderLlmsFull,
    renderRobots,
    renderSitemapIndex,
} from "./feeds.ts";
import { notifyDiscordDump, notifyDiscordReport } from "./discord.ts";
import { pingIndexNow } from "./indexnow.ts";
import {
    corsPreflight,
    HTML_CSP,
    HTML_TYPE,
    JSON_TYPE,
    MD_TYPE,
    prefersMarkdown,
    redirect,
    respond,
    respondCached,
    RSS_TYPE,
    SITEMAP_CACHE,
    TEXT_TYPE,
    XML_TYPE,
} from "./lib/http.ts";
import type { Payload } from "./lib/http.ts";
import { hubUrl, renderGameHtml, renderGameMarkdown, renderHome, renderHub, renderNotFound } from "./pages.ts";
import { DISCOVERY_LINK, gameApiUrl, gameMdUrl, gameUrl, HOST, ORIGIN } from "./site.ts";

export interface AppEnv extends Omit<Env, "INDEXNOW_KEY"> {
    REPORT_SALT?: string;
    INDEXNOW_KEY?: string;
    DISCORD_COMPAT_WEBHOOK_URL?: string;
    DISCORD_CRASH_DUMPS_WEBHOOK_URL?: string;
}

const VALID_CONSOLES = new Set(["switch1", "switch2"]);
const LIST_SORTS = new Set(["name", "fps", "release", "updated", "console"]);
const LIST_PARAM_MAX_LENGTH = 200;
/** SQLite GLOB for text that foldText may change beyond lowercasing: accented Latin letters, combining marks, curly apostrophes. */
const FOLDABLE_GLOB = "*[\u00c0-\u024f\u0300-\u036f\u1e00-\u1eff\u2018\u2019]*";
/** Latin letters that Unicode does not split into a base letter and an accent. */
const LETTER_FOLDS: Record<string, string> = { ø: "o", ł: "l", đ: "d", ı: "i", æ: "ae", œ: "oe", ß: "ss" };
const VALID_STATUSES = new Set([
    "perfect",
    "playable",
    "ingame",
    "menus",
    "boots",
    "nothing",
    "untested",
]);
const VALID_REPORT_STATUSES = new Set([
    "perfect",
    "playable",
    "ingame",
    "menus",
    "boots",
    "nothing",
]);
const VALID_BACKENDS = new Set(["Vulkan", "OpenGL", "Null"]);
const VALID_VSYNC = new Set(["Switch", "Unbounded", "Custom"]);
const VALID_DUMP_KINDS = new Set([
    "bug_report",
    "crash_dump",
    "performance_glitch",
    "feature_request",
]);
const MAX_REPORT_BODY_BYTES = 64 * 1024;
const MAX_DUMP_BODY_BYTES = 256 * 1024;
const MAX_LOG_CHARS = 32 * 1024;
const MAX_DUMP_LOG_CHARS = 64 * 1024;
const RATE_LIMIT_MAX_PER_HOUR = 12;
const CATALOG_ID_RE = /^([0-9a-f]{16}|nsuid-[0-9]{10,16})$/;

export interface GameRow {
    title_id: string;
    nsuid: string;
    name: string;
    publisher: string;
    console: string;
    format: string;
    status: string;
    display_version: string;
    switch_hw_target_hz: number;
    verified_fps_switch: number | null;
    verified_fps_unbounded: number | null;
    verified_p50_ms: number | null;
    verified_p99_ms: number | null;
    verified_low1_fps: number | null;
    verified_jitter_ms: number | null;
    verified_peak_ram_mb: number | null;
    verified_resolution: string;
    verified_scene: string;
    screenshot_url: string | null;
    box_art_url: string | null;
    banner_url: string | null;
    release_date: string;
    genres: string;
    notes: string;
    known_issues: string;
    verified_version: string;
    tested: number;
    updated_at: string;
    report_count?: number;
}

export interface BenchmarkRow {
    id: string;
    title_id: string;
    gpu_tier: string;
    gpu_vendor: string;
    os: string;
    quality_preset: string;
    resolution: string;
    docked: number;
    resolution_scale: number;
    texture_recompression: number;
    auto_tune: number;
    avg_fps: number;
    p50_ms: number | null;
    p95_ms: number | null;
    low1_fps: number | null;
    peak_ram_mb: number | null;
    peak_vram_mb: number | null;
    target_30hz_pass: number;
    target_60hz_pass: number;
    target_120hz_pass: number;
    target_144hz_pass: number;
    recommended_for_hz: string;
    emulator_version: string;
    scene: string;
    measured_at: string;
}

export interface ReportRow {
    id: string;
    title_id: string;
    title_name: string;
    console: string;
    status: string;
    emulator_version: string;
    game_version: string;
    os: string;
    gpu_vendor: string;
    gpu_model: string;
    graphics_backend: string;
    docked: number;
    resolution_scale: number;
    vsync_mode: string;
    avg_fps: number | null;
    notes: string;
    sanitized_log: string | null;
    log_expires_at: string | null;
    created_at: string;
}

interface SubmitReportPayload {
    title_id: string;
    title_name: string;
    console: string;
    status: string;
    emulator_version: string;
    game_version?: string;
    os: string;
    gpu_vendor?: string;
    gpu_model: string;
    graphics_backend?: string;
    docked?: boolean;
    resolution_scale?: number;
    vsync_mode?: string;
    avg_fps?: number | null;
    notes?: string;
    sanitized_log?: string | null;
}

interface SubmitDumpPayload {
    kind?: string;
    emulator_version?: string;
    console?: string;
    title_id?: string;
    title_name?: string;
    game_version?: string;
    os?: string;
    cpu_arch?: string;
    cpu_threads?: number;
    gpu_model?: string;
    graphics_backend?: string;
    summary?: string;
    panic_info?: string | null;
    sanitized_config?: string | null;
    sanitized_log?: string | null;
}

interface DiagnosticDumpRow {
    id: string;
    kind: string;
    emulator_version: string;
    console: string;
    title_id: string;
    title_name: string;
    game_version: string;
    os: string;
    cpu_arch: string;
    cpu_threads: number;
    gpu_model: string;
    graphics_backend: string;
    summary: string;
    panic_info: string | null;
    sanitized_config: string | null;
    sanitized_log: string | null;
    expires_at: string;
    created_at: string;
}

function securityHeaders(isApi: boolean): Headers {
    const h = new Headers();
    h.set("X-Content-Type-Options", "nosniff");
    h.set("X-Frame-Options", "DENY");
    h.set("Referrer-Policy", "no-referrer");
    h.set("Permissions-Policy", "camera=(), microphone=(), geolocation=()");
    if (isApi) {
        h.set("Content-Type", "application/json; charset=utf-8");
        h.set("Cache-Control", "no-store");
    } else {
        h.set(
            "Content-Security-Policy",
            HTML_CSP
        );
    }
    return h;
}

function jsonResponse(body: unknown, status = 200): Response {
    return new Response(JSON.stringify(body), {
        status,
        headers: securityHeaders(true),
    });
}

function inferGpuVendor(gpuModel: string, explicitVendor?: string): string {
    const src = `${explicitVendor ?? ""} ${gpuModel}`.toLowerCase();
    if (src.includes("nvidia") || src.includes("geforce") || src.includes("rtx") || src.includes("gtx")) {
        return "NVIDIA";
    }
    if (src.includes("amd") || src.includes("radeon") || src.includes("rx ") || src.includes("vega")) {
        return "AMD";
    }
    if (src.includes("intel") || src.includes("iris") || src.includes("arc") || src.includes("uhd")) {
        return "Intel";
    }
    if (src.includes("apple") || src.includes("m1") || src.includes("m2") || src.includes("m3") || src.includes("m4")) {
        return "Apple";
    }
    if (src.includes("qualcomm") || src.includes("adreno") || src.includes("mali")) {
        return "Mobile";
    }
    return "Other";
}

/**
 * Defense-in-depth server-side sanitization mirroring `src/compat_report.rs`.
 * Strips local home directories, usernames, and cryptographic key lines.
 */
export function sanitizeUserText(raw: string, maxLen: number): string {
    const lines = raw.replace(/\r\n/g, "\n").split("\n");
    const out: string[] = [];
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

async function sha256Hex(input: string): Promise<string> {
    const data = new TextEncoder().encode(input);
    const digest = await crypto.subtle.digest("SHA-256", data);
    return Array.from(new Uint8Array(digest))
        .map((b) => b.toString(16).padStart(2, "0"))
        .join("");
}

async function checkRateLimit(db: D1Database, ipHash: string): Promise<boolean> {
    const bucket = Math.floor(Date.now() / 3_600_000);
    const existing = await db
        .prepare("SELECT request_count FROM rate_limits WHERE ip_hash = ?1 AND window_bucket = ?2")
        .bind(ipHash, bucket)
        .first<{ request_count: number }>();

    if (existing && existing.request_count >= RATE_LIMIT_MAX_PER_HOUR) {
        return false;
    }

    await db
        .prepare(
            "INSERT INTO rate_limits (ip_hash, window_bucket, request_count) VALUES (?1, ?2, 1) " +
                "ON CONFLICT(ip_hash, window_bucket) DO UPDATE SET request_count = request_count + 1"
        )
        .bind(ipHash, bucket)
        .run();
    return true;
}

/** Public JSON payload; `respondCached` adds caching, ETag and CORS headers. */
function jsonPayload(body: unknown, headers: Record<string, string> = {}): Payload {
    return { body: JSON.stringify(body), type: JSON_TYPE, headers: { Link: DISCOVERY_LINK, ...headers } };
}

interface ListQuery {
    q: string;
    console: string;
    status: string;
    tested: string;
    gpu: string;
    sort: string;
    page: number;
    limit: number;
}

/** Folds text to what people type on a plain keyboard, so "pokemon" finds "Pokémon". Other scripts keep their marks. */
function foldText(value: string): string {
    return value
        .toLowerCase()
        .replace(/[\u00c0-\u024f\u1e00-\u1eff]/g, (letter) => LETTER_FOLDS[letter] ?? letter.normalize("NFD"))
        .replace(/[\u0300-\u036f]/g, "")
        .replace(/[\u2018\u2019]/g, "'");
}

/** Reads the list parameters once. The query and its cache key both use the result, so they always agree. */
function parseListQuery(url: URL): ListQuery {
    const text = (name: string): string =>
        (url.searchParams.get(name) ?? "").trim().toLowerCase().slice(0, LIST_PARAM_MAX_LENGTH);
    const oneOf = (name: string, valid: (value: string) => boolean, fallback: string): string => {
        const value = text(name);
        return valid(value) ? value : fallback;
    };
    const integer = (name: string, fallback: number, min: number, max: number): number => {
        const value = text(name);
        const parsed = value === "" ? NaN : Number(value);
        return Number.isFinite(parsed) ? Math.min(max, Math.max(min, Math.trunc(parsed))) : fallback;
    };
    return {
        q: foldText(text("q")),
        console: oneOf("console", (v) => VALID_CONSOLES.has(v), "all"),
        status: oneOf("status", (v) => v === "tested" || VALID_STATUSES.has(v), "all"),
        tested: oneOf("tested", (v) => v === "only", "all"),
        gpu: text("gpu") || "all",
        sort: oneOf("sort", (v) => LIST_SORTS.has(v), "featured"),
        page: integer("page", 1, 1, 1_000_000),
        limit: integer("limit", 48, 12, 100),
    };
}

function listCacheKey(query: ListQuery): string {
    const key = new URLSearchParams(Object.entries(query).map(([name, value]) => [name, String(value)]));
    return `api/games?${key.toString()}`;
}

async function listGames(env: AppEnv, query: ListQuery): Promise<Payload> {
    const { q, sort, page, limit } = query;
    const offset = (page - 1) * limit;

    const clauses: string[] = [];
    const params: unknown[] = [];

    if (query.console !== "all") {
        params.push(query.console);
        clauses.push(`g.console = ?${params.length}`);
    }
    if (query.status === "tested") {
        clauses.push("g.status != 'untested'");
    } else if (query.status !== "all") {
        params.push(query.status);
        clauses.push(`g.status = ?${params.length}`);
    }
    if (query.tested === "only") {
        clauses.push("g.status != 'untested'");
    }
    if (q.length > 0) {
        // SQLite cannot remove accents, so the few names that need it are matched here and passed in by ID.
        const foldable = await env.DB.prepare(
            "SELECT title_id, name, publisher FROM games WHERE name GLOB ?1 OR publisher GLOB ?1"
        )
            .bind(FOLDABLE_GLOB)
            .all<Pick<GameRow, "title_id" | "name" | "publisher">>();
        const foldedIds = foldable.results
            .filter((g) => foldText(g.name).includes(q) || foldText(g.publisher).includes(q))
            .map((g) => g.title_id);
        params.push(q, JSON.stringify(foldedIds));
        // INSTR rather than LIKE: D1 rejects LIKE patterns over 50 bytes, and full game names can be longer.
        const match = ["name", "publisher", "title_id", "nsuid"].map(
            (column) => `INSTR(LOWER(g.${column}), ?${params.length - 1}) > 0`
        );
        match.push(`g.title_id IN (SELECT value FROM json_each(?${params.length}))`);
        clauses.push(`(${match.join(" OR ")})`);
    }
    if (query.gpu !== "all") {
        params.push(query.gpu);
        const idx = params.length;
        clauses.push(
            `(EXISTS (SELECT 1 FROM reports r2 WHERE r2.title_id = g.title_id AND LOWER(r2.gpu_vendor) = ?${idx}) OR (?${idx} = 'intel' AND g.tested = 1))`
        );
    }

    const whereSql = clauses.length > 0 ? `WHERE ${clauses.join(" AND ")}` : "";
    let orderSql =
        "ORDER BY g.tested DESC, (g.verified_fps_unbounded IS NOT NULL) DESC, (g.screenshot_url IS NOT NULL) DESC, (g.console = 'switch2') DESC, g.release_date DESC, g.name COLLATE NOCASE ASC";
    if (sort === "name") {
        orderSql = "ORDER BY g.name COLLATE NOCASE ASC";
    } else if (sort === "fps") {
        orderSql =
            "ORDER BY (g.verified_fps_unbounded IS NOT NULL OR g.verified_fps_switch IS NOT NULL) DESC, COALESCE(g.verified_fps_unbounded, g.verified_fps_switch, 0) DESC, g.tested DESC, g.name COLLATE NOCASE ASC";
    } else if (sort === "release") {
        orderSql = "ORDER BY (g.release_date != '') DESC, g.release_date DESC, g.name COLLATE NOCASE ASC";
    } else if (sort === "updated") {
        orderSql = "ORDER BY g.tested DESC, g.updated_at DESC, g.name COLLATE NOCASE ASC";
    } else if (sort === "console") {
        orderSql = "ORDER BY g.console DESC, g.tested DESC, g.release_date DESC, g.name COLLATE NOCASE ASC";
    }

    const countSql = `SELECT COUNT(*) AS count FROM games g ${whereSql}`;
    const countStmt = env.DB.prepare(countSql);
    const totalRow = await (params.length > 0 ? countStmt.bind(...params) : countStmt).first<{
        count: number;
    }>();
    const total = totalRow?.count ?? 0;
    const totalPages = Math.max(1, Math.ceil(total / limit));

    const dataParams = [...params, limit, offset];
    const limitIdx = params.length + 1;
    const offsetIdx = params.length + 2;
    const sql = `
        SELECT g.*,
               (SELECT COUNT(*) FROM reports r WHERE r.title_id = g.title_id) AS report_count
        FROM games g
        ${whereSql}
        ${orderSql}
        LIMIT ?${limitIdx} OFFSET ?${offsetIdx}
    `;

    const res = await env.DB.prepare(sql).bind(...dataParams).all<GameRow>();

    return jsonPayload({
        total,
        page,
        limit,
        total_pages: totalPages,
        count: res.results.length,
        games: res.results,
    });
}

async function handleGameDetail(request: Request, env: AppEnv, titleIdRaw: string): Promise<Response> {
    const titleId = titleIdRaw.trim().toLowerCase();
    if (!CATALOG_ID_RE.test(titleId)) {
        return jsonResponse({ error: "Invalid Title ID or Catalog ID" }, 400);
    }

    const game = await env.DB.prepare("SELECT * FROM games WHERE title_id = ?1")
        .bind(titleId)
        .first<GameRow>();
    if (!game) {
        return jsonResponse({ error: "Title not found" }, 404);
    }

    const [reports, benchmarks] = await Promise.all([
        env.DB.prepare(
            `SELECT id, title_id, title_name, console, status, emulator_version, game_version,
                    os, gpu_vendor, gpu_model, graphics_backend, docked, resolution_scale,
                    vsync_mode, avg_fps, notes,
                    CASE WHEN log_expires_at IS NOT NULL AND log_expires_at < datetime('now') THEN NULL ELSE sanitized_log END AS sanitized_log,
                    log_expires_at, created_at
             FROM reports
             WHERE title_id = ?1
             ORDER BY created_at DESC
             LIMIT 50`
        )
            .bind(titleId)
            .all<ReportRow>(),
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
    ]);

    return respond(
        request,
        jsonPayload(
            { game, benchmarks, reports: reports.results },
            {
                Link: [
                    DISCOVERY_LINK,
                    `<${gameUrl(titleId)}>; rel="alternate"; type="text/html"`,
                    `<${gameMdUrl(titleId)}>; rel="alternate"; type="text/markdown"`,
                ].join(", "),
            }
        )
    );
}

async function handleRecentReports(env: AppEnv): Promise<Response> {
    const res = await env.DB.prepare(
        `SELECT id, title_id, title_name, console, status, emulator_version, game_version,
                os, gpu_vendor, gpu_model, graphics_backend, docked, resolution_scale,
                vsync_mode, avg_fps, notes, created_at
         FROM reports
         ORDER BY created_at DESC
         LIMIT 25`
    ).all<ReportRow>();

    return jsonResponse({ reports: res.results });
}

async function readTextBounded(request: Request, maxBytes: number): Promise<string | null> {
    if (!request.body) {
        return "";
    }
    const reader = request.body.getReader();
    const decoder = new TextDecoder();
    let total = 0;
    let out = "";
    while (true) {
        const { done, value } = await reader.read();
        if (done) {
            break;
        }
        total += value.byteLength;
        if (total > maxBytes) {
            await reader.cancel();
            return null;
        }
        out += decoder.decode(value, { stream: true });
    }
    out += decoder.decode();
    return out;
}

async function handleSubmitReport(request: Request, env: AppEnv, ctx: ExecutionContext): Promise<Response> {
    const contentLength = Number(request.headers.get("content-length") ?? "0");
    if (Number.isFinite(contentLength) && contentLength > MAX_REPORT_BODY_BYTES) {
        return jsonResponse({ error: "Payload exceeds 64 KiB limit" }, 413);
    }

    const rawText = await readTextBounded(request, MAX_REPORT_BODY_BYTES);
    if (rawText === null) {
        return jsonResponse({ error: "Payload exceeds 64 KiB limit" }, 413);
    }

    let payload: SubmitReportPayload;
    try {
        payload = JSON.parse(rawText) as SubmitReportPayload;
    } catch {
        return jsonResponse({ error: "Malformed JSON body" }, 400);
    }

    const titleId = String(payload.title_id ?? "").trim().toLowerCase();
    const titleName = sanitizeUserText(String(payload.title_name ?? ""), 120);
    const consoleFamily = String(payload.console ?? "").trim().toLowerCase();
    const status = String(payload.status ?? "").trim().toLowerCase();
    const emuVersion = sanitizeUserText(String(payload.emulator_version ?? "0.6.0"), 32);
    const gameVersion = sanitizeUserText(String(payload.game_version ?? "1.0.0"), 32);
    const os = sanitizeUserText(String(payload.os ?? "Unknown"), 48);
    const gpuModel = sanitizeUserText(String(payload.gpu_model ?? "Unknown GPU"), 96);
    const gpuVendor = inferGpuVendor(gpuModel, payload.gpu_vendor);
    const backend = VALID_BACKENDS.has(String(payload.graphics_backend ?? "Vulkan"))
        ? String(payload.graphics_backend)
        : "Vulkan";
    const vsync = VALID_VSYNC.has(String(payload.vsync_mode ?? "Switch"))
        ? String(payload.vsync_mode)
        : "Switch";
    const docked = payload.docked === false ? 0 : 1;
    const resScaleRaw = Number(payload.resolution_scale ?? 1.0);
    const resScale = Number.isFinite(resScaleRaw) ? Math.min(8.0, Math.max(0.5, resScaleRaw)) : 1.0;
    const avgFpsRaw = payload.avg_fps === null || payload.avg_fps === undefined ? null : Number(payload.avg_fps);
    const avgFps =
        avgFpsRaw !== null && Number.isFinite(avgFpsRaw) && avgFpsRaw >= 0 && avgFpsRaw <= 2000
            ? Math.round(avgFpsRaw * 100) / 100
            : null;
    const notes = sanitizeUserText(String(payload.notes ?? ""), 2000);
    const rawLog = typeof payload.sanitized_log === "string" ? payload.sanitized_log.trim() : "";
    const sanitizedLog = rawLog.length > 0 ? sanitizeUserText(rawLog, MAX_LOG_CHARS) : null;

    if (!CATALOG_ID_RE.test(titleId)) {
        return jsonResponse({ error: "title_id must be a 16-hex Title ID or nsuid-..." }, 400);
    }
    if (titleName.length < 2) {
        return jsonResponse({ error: "title_name must be at least 2 characters" }, 400);
    }
    if (!VALID_CONSOLES.has(consoleFamily)) {
        return jsonResponse({ error: "console must be 'switch1' or 'switch2'" }, 400);
    }
    if (!VALID_REPORT_STATUSES.has(status)) {
        return jsonResponse({ error: "Invalid compatibility status tier" }, 400);
    }

    const clientIp =
        request.headers.get("CF-Connecting-IP") ??
        request.headers.get("X-Forwarded-For")?.split(",")[0]?.trim() ??
        "local";
    const ipHash = await sha256Hex(`${env.REPORT_SALT ?? "switchemu-compat-v1"}:${clientIp}`);

    const allowed = await checkRateLimit(env.DB, ipHash);
    if (!allowed) {
        return jsonResponse(
            { error: "Rate limit exceeded (max 12 reports per hour). Please try again later." },
            429
        );
    }

    const id = crypto.randomUUID();
    const logExpiresAt = sanitizedLog
        ? new Date(Date.now() + 90 * 86_400_000).toISOString().replace("T", " ").slice(0, 19)
        : null;

    // A single report never rates a title. New titles start as untested; see communityTier().
    await env.DB.prepare(
        `INSERT INTO games (title_id, name, console, format, status, display_version, tested)
         VALUES (?1, ?2, ?3, ?4, 'untested', ?5, 0)
         ON CONFLICT(title_id) DO UPDATE SET updated_at = datetime('now')`
    )
        .bind(titleId, titleName, consoleFamily, consoleFamily === "switch2" ? "NUP (S2)" : "NSP", gameVersion)
        .run();

    await env.DB.prepare(
        `INSERT INTO reports (
            id, title_id, title_name, console, status, emulator_version, game_version,
            os, gpu_vendor, gpu_model, graphics_backend, docked, resolution_scale,
            vsync_mode, avg_fps, notes, sanitized_log, log_expires_at, reporter_hash
        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19)`
    )
        .bind(
            id,
            titleId,
            titleName,
            consoleFamily,
            status,
            emuVersion,
            gameVersion,
            os,
            gpuVendor,
            gpuModel,
            backend,
            docked,
            resScale,
            vsync,
            avgFps,
            notes,
            sanitizedLog,
            logExpiresAt,
            ipHash
        )
        .run();

    const all = await env.DB.prepare(
        "SELECT id, status, reporter_hash FROM reports WHERE title_id = ?1 ORDER BY created_at, rowid"
    )
        .bind(titleId)
        .all<{ id: string; status: string; reporter_hash: string }>();
    const tier = communityTier(all.results);
    if (tier) {
        // Rows with a verified_scene were rated by the project, so reports never change them.
        await env.DB.prepare(
            "UPDATE games SET status = ?2, tested = 1, verified_version = ?3 WHERE title_id = ?1 AND verified_scene = ''"
        )
            .bind(titleId, tier, emuVersion)
            .run();
    }

    console.log(
        JSON.stringify({
            event: "compat_report_created",
            report_id: id,
            title_id: titleId,
            console: consoleFamily,
            status,
            gpu_vendor: gpuVendor,
            has_log: sanitizedLog !== null,
        })
    );

    // Tell search engines the page changed, but only for real catalog titles (others are noindex).
    ctx.waitUntil(
        env.DB.prepare("SELECT nsuid, publisher, box_art_url FROM games WHERE title_id = ?1")
            .bind(titleId)
            .first<Pick<GameRow, "nsuid" | "publisher" | "box_art_url">>()
            .then((g) => (g && isCatalogTitle(g) ? pingIndexNow(env, [gameUrl(titleId)]) : undefined))
    );

    ctx.waitUntil(
        notifyDiscordReport(env, {
            id,
            titleId,
            titleName,
            console: consoleFamily,
            status,
            emulatorVersion: emuVersion,
            gameVersion,
            os,
            gpuModel,
            graphicsBackend: backend,
            docked: docked === 1,
            resolutionScale: resScale,
            vsyncMode: vsync,
            avgFps,
            notes,
            hasLog: sanitizedLog !== null,
        })
    );

    return jsonResponse(
        {
            ok: true,
            id,
            title_id: titleId,
            log_expires_at: logExpiresAt,
        },
        201
    );
}

function generateDumpId(): string {
    const now = new Date();
    const ymd = now.toISOString().slice(0, 10).replace(/-/g, "");
    const bytes = new Uint8Array(4);
    crypto.getRandomValues(bytes);
    const suffix = Array.from(bytes)
        .map((b) => b.toString(16).padStart(2, "0"))
        .join("")
        .toUpperCase()
        .slice(0, 6);
    return `DUMP-${ymd}-${suffix}`;
}

async function handleSubmitDump(request: Request, env: AppEnv, ctx: ExecutionContext): Promise<Response> {
    const contentLength = Number(request.headers.get("content-length") ?? "0");
    if (Number.isFinite(contentLength) && contentLength > MAX_DUMP_BODY_BYTES) {
        return jsonResponse({ error: "Diagnostic dump exceeds 256 KiB limit" }, 413);
    }

    const rawText = await readTextBounded(request, MAX_DUMP_BODY_BYTES);
    if (rawText === null) {
        return jsonResponse({ error: "Diagnostic dump exceeds 256 KiB limit" }, 413);
    }

    let payload: SubmitDumpPayload;
    try {
        payload = JSON.parse(rawText) as SubmitDumpPayload;
    } catch {
        return jsonResponse({ error: "Malformed JSON body" }, 400);
    }

    const kindRaw = String(payload.kind ?? "bug_report").trim().toLowerCase();
    const kind = VALID_DUMP_KINDS.has(kindRaw) ? kindRaw : "bug_report";
    const emuVersion = sanitizeUserText(String(payload.emulator_version ?? "0.6.0"), 32);
    const consoleRaw = String(payload.console ?? "unknown").trim().toLowerCase();
    const consoleFamily = VALID_CONSOLES.has(consoleRaw) ? consoleRaw : "unknown";
    const titleIdRaw = String(payload.title_id ?? "").trim().toLowerCase();
    const titleId = CATALOG_ID_RE.test(titleIdRaw) ? titleIdRaw : "";
    const titleName = sanitizeUserText(String(payload.title_name ?? ""), 120);
    const gameVersion = sanitizeUserText(String(payload.game_version ?? ""), 32);
    const os = sanitizeUserText(String(payload.os ?? "Unknown"), 48);
    const cpuArch = sanitizeUserText(String(payload.cpu_arch ?? ""), 32);
    const cpuThreadsRaw = Number(payload.cpu_threads ?? 0);
    const cpuThreads =
        Number.isFinite(cpuThreadsRaw) && cpuThreadsRaw >= 0 && cpuThreadsRaw <= 512
            ? Math.trunc(cpuThreadsRaw)
            : 0;
    const gpuModel = sanitizeUserText(String(payload.gpu_model ?? "Unknown GPU"), 96);
    const backendRaw = String(payload.graphics_backend ?? "Vulkan").trim();
    const graphicsBackend = VALID_BACKENDS.has(backendRaw) ? backendRaw : "Vulkan";
    const summary = sanitizeUserText(String(payload.summary ?? ""), 4000);
    const panicRaw = typeof payload.panic_info === "string" ? payload.panic_info.trim() : "";
    const panicInfo = panicRaw.length > 0 ? sanitizeUserText(panicRaw, 32 * 1024) : null;
    const cfgRaw =
        typeof payload.sanitized_config === "string" ? payload.sanitized_config.trim() : "";
    const sanitizedConfig = cfgRaw.length > 0 ? sanitizeUserText(cfgRaw, 32 * 1024) : null;
    const logRaw = typeof payload.sanitized_log === "string" ? payload.sanitized_log.trim() : "";
    const sanitizedLog = logRaw.length > 0 ? sanitizeUserText(logRaw, MAX_DUMP_LOG_CHARS) : null;

    const clientIp =
        request.headers.get("CF-Connecting-IP") ??
        request.headers.get("X-Forwarded-For")?.split(",")[0]?.trim() ??
        "local";
    const ipHash = await sha256Hex(`${env.REPORT_SALT ?? "switchemu-compat-v1"}:${clientIp}`);

    const allowed = await checkRateLimit(env.DB, ipHash);
    if (!allowed) {
        return jsonResponse(
            { error: "Rate limit exceeded (max 12 uploads per hour). Please try again later." },
            429
        );
    }

    const dumpId = generateDumpId();
    const expiresAt = new Date(Date.now() + 30 * 86_400_000)
        .toISOString()
        .replace("T", " ")
        .slice(0, 19);

    await env.DB.prepare(
        `INSERT INTO diagnostic_dumps (
            id, kind, emulator_version, console, title_id, title_name, game_version,
            os, cpu_arch, cpu_threads, gpu_model, graphics_backend, summary,
            panic_info, sanitized_config, sanitized_log, uploader_hash, expires_at
        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18)`
    )
        .bind(
            dumpId,
            kind,
            emuVersion,
            consoleFamily,
            titleId,
            titleName,
            gameVersion,
            os,
            cpuArch,
            cpuThreads,
            gpuModel,
            graphicsBackend,
            summary,
            panicInfo,
            sanitizedConfig,
            sanitizedLog,
            ipHash,
            expiresAt
        )
        .run();

    const origin = new URL(request.url).origin;
    const viewUrl = `${origin}/?dump=${encodeURIComponent(dumpId)}`;

    console.log(
        JSON.stringify({
            event: "diagnostic_dump_created",
            dump_id: dumpId,
            kind,
            console: consoleFamily,
            title_id: titleId,
            has_panic: panicInfo !== null,
            has_log: sanitizedLog !== null,
        })
    );

    ctx.waitUntil(
        notifyDiscordDump(env, {
            dumpId,
            kind,
            emulatorVersion: emuVersion,
            console: consoleFamily,
            titleId,
            titleName,
            os,
            cpuArch,
            gpuModel,
            graphicsBackend,
            summary,
            hasPanic: panicInfo !== null,
            hasLog: sanitizedLog !== null,
            viewUrl,
            expiresAt,
        })
    );

    return jsonResponse(
        {
            ok: true,
            dump_id: dumpId,
            view_url: viewUrl,
            expires_at: expiresAt,
        },
        201
    );
}

async function handleGetDump(env: AppEnv, rawId: string): Promise<Response> {
    const dumpId = rawId.trim().toUpperCase();
    if (!/^DUMP-\d{8}-[0-9A-F]{6}$/.test(dumpId)) {
        return jsonResponse({ error: "Invalid Diagnostic Dump ID format" }, 400);
    }

    const dump = await env.DB.prepare(
        `SELECT id, kind, emulator_version, console, title_id, title_name, game_version,
                os, cpu_arch, cpu_threads, gpu_model, graphics_backend, summary,
                panic_info, sanitized_config, sanitized_log, expires_at, created_at
         FROM diagnostic_dumps
         WHERE id = ?1 AND expires_at >= datetime('now')`
    )
        .bind(dumpId)
        .first<DiagnosticDumpRow>();

    if (!dump) {
        return jsonResponse({ error: "Diagnostic dump not found or expired" }, 404);
    }

    return jsonResponse({ dump });
}

async function handleRecentDumps(env: AppEnv): Promise<Response> {
    const res = await env.DB.prepare(
        `SELECT id, kind, emulator_version, console, title_id, title_name,
                os, gpu_model, graphics_backend, summary, expires_at, created_at
         FROM diagnostic_dumps
         WHERE expires_at >= datetime('now')
         ORDER BY created_at DESC
         LIMIT 20`
    ).all<DiagnosticDumpRow>();
    return jsonResponse({ dumps: res.results });
}

/** Malformed percent-encoding is a client error, not a reason to throw. */
function safeDecode(value: string): string {
    try {
        return decodeURIComponent(value);
    } catch {
        return "";
    }
}

const deployId = (env: AppEnv): string => env.CF_VERSION_METADATA?.id || env.PORTAL_VERSION;

async function handleGamePage(request: Request, env: AppEnv, rawPath: string): Promise<Response> {
    const id = safeDecode(rawPath);
    const wantsMdFile = /\.md$/i.test(id);
    const bare = id.replace(/\.md$/i, "").replace(/\/+$/, "");
    const titleId = bare.toLowerCase();
    const known = CATALOG_ID_RE.test(titleId);

    // One URL per page: lowercase id, no trailing slash.
    const canonicalPath = `/game/${titleId}${wantsMdFile ? ".md" : ""}`;
    if (known && `/game/${rawPath}` !== canonicalPath) {
        return redirect(`${ORIGIN}${canonicalPath}`);
    }

    const markdown = wantsMdFile || prefersMarkdown(request.headers.get("Accept"));
    const data = known ? await loadGamePage(env, titleId) : null;
    if (!data) {
        return respond(request, {
            status: 404,
            cache: "public, max-age=60",
            type: markdown ? MD_TYPE : HTML_TYPE,
            body: markdown
                ? `# Title not found\n\nNo title with that ID exists in the SwitchEmu compatibility database. Search: ${ORIGIN}/api/games?q=NAME\n`
                : renderNotFound(bare, deployId(env)),
            headers: { Vary: "Accept", "X-Robots-Tag": "noindex", Link: DISCOVERY_LINK },
        });
    }

    const headers: Record<string, string> = {
        Vary: "Accept",
        Link: [
            DISCOVERY_LINK,
            `<${gameApiUrl(titleId)}>; rel="alternate"; type="application/json"`,
            markdown
                ? `<${gameUrl(titleId)}>; rel="canonical"`
                : `<${gameMdUrl(titleId)}>; rel="alternate"; type="text/markdown"`,
        ].join(", "),
    };
    if (!isCatalogTitle(data.game)) {
        headers["X-Robots-Tag"] = "noindex";
    }
    return respond(request, {
        type: markdown ? MD_TYPE : HTML_TYPE,
        body: markdown ? renderGameMarkdown(data) : renderGameHtml(data, env.PORTAL_VERSION, deployId(env)),
        headers,
    });
}

const HUBS = new Set<string>(["tested", "switch2", "switch1"]);

async function handleHub(request: Request, env: AppEnv, ctx: ExecutionContext, url: URL): Promise<Response> {
    const slug = url.pathname.slice("/games/".length).replace(/\/+$/, "").toLowerCase();
    if (slug === "") {
        return redirect(`${ORIGIN}/games/tested`);
    }
    if (CATALOG_ID_RE.test(slug)) {
        return redirect(gameUrl(slug));
    }
    if (!HUBS.has(slug)) {
        return notFound(request, env);
    }
    const hub = slug as HubKey;
    const pageParam = url.searchParams.get("page");
    const page = pageParam === null ? 1 : Number(pageParam);
    if (!Number.isInteger(page) || page < 1 || page > 10_000) {
        return notFound(request, env);
    }
    if (url.pathname !== `/games/${hub}` || (pageParam !== null && page === 1)) {
        return redirect(hubUrl(hub, page));
    }
    return respondCached(request, ctx, deployId(env), `games/${hub}?page=${page}`, async () => {
        const [stats, list] = await Promise.all([loadStats(env), loadHub(env, hub, page)]);
        if (page > Math.max(1, Math.ceil(list.total / HUB_PAGE_SIZE))) {
            return notFoundPayload(env);
        }
        return {
            type: HTML_TYPE,
            body: renderHub(hub, page, list.total, list.rows, stats, deployId(env)),
            headers: { Link: DISCOVERY_LINK },
        };
    });
}

function notFoundPayload(env: AppEnv): Payload {
    return {
        status: 404,
        cache: "public, max-age=60",
        type: HTML_TYPE,
        body: renderNotFound(null, deployId(env)),
        headers: { "X-Robots-Tag": "noindex", Link: DISCOVERY_LINK },
    };
}

const notFound = (request: Request, env: AppEnv): Promise<Response> => respond(request, notFoundPayload(env));

async function handleHome(request: Request, env: AppEnv, ctx: ExecutionContext, url: URL): Promise<Response> {
    const params = url.searchParams;
    // Filtered links render their own results in the browser, so skip the default cards for them.
    const filtered = ["q", "console", "status", "tested", "gpu", "sort", "page"].some((k) => params.has(k));
    if (params.size === 0 && prefersMarkdown(request.headers.get("Accept"))) {
        return handleLlms(request, env, ctx, { Vary: "Accept" });
    }
    const res = await respondCached(request, ctx, deployId(env), `home?cards=${filtered ? 0 : 1}`, async () => {
        const template = await (await env.ASSETS.fetch(new Request(`${url.origin}/`))).text();
        const headers = { Link: DISCOVERY_LINK, Vary: "Accept" };
        try {
            const [stats, featured, range] = await Promise.all([
                loadStats(env),
                filtered ? Promise.resolve([]) : loadFeatured(env, 48),
                loadSwitch2FpsRange(env),
            ]);
            return {
                type: HTML_TYPE,
                body: renderHome(template, { stats, featured, range }, deployId(env), !filtered),
                headers,
            };
        } catch (err) {
            // The SPA still works without server-rendered content; do not cache the degraded page.
            console.error(
                JSON.stringify({
                    event: "home_ssr_error",
                    message: err instanceof Error ? err.message : String(err),
                })
            );
            return { type: HTML_TYPE, body: template, cache: "no-store", headers };
        }
    });
    // Private or one-off views of the homepage should not be indexed separately.
    if (params.has("dump") || params.has("submit")) {
        const h = new Headers(res.headers);
        h.set("X-Robots-Tag", "noindex");
        return new Response(res.body, { status: res.status, headers: h });
    }
    return res;
}

function handleLlms(
    request: Request,
    env: AppEnv,
    ctx: ExecutionContext,
    extra: Record<string, string> = {}
): Promise<Response> {
    const key = extra.Vary ? "llms.txt?home=1" : "llms.txt";
    return respondCached(request, ctx, deployId(env), key, async () => {
        const [stats, tested] = await Promise.all([loadStats(env), loadTested(env)]);
        return { type: MD_TYPE, body: renderLlms(stats, tested), headers: { Link: DISCOVERY_LINK, ...extra } };
    });
}

async function handleSitemap(request: Request, env: AppEnv, ctx: ExecutionContext, path: string): Promise<Response> {
    const xml = (key: string, produce: () => Promise<string>): Promise<Response> =>
        respondCached(request, ctx, deployId(env), key, async () => ({
            type: XML_TYPE,
            cache: SITEMAP_CACHE,
            body: await produce(),
        }));

    if (path === "/sitemap.xml") {
        return xml("sitemap.xml", async () => {
            const { n, updated } = await countCatalog(env);
            return renderSitemapIndex(n, updated);
        });
    }
    if (path === "/sitemaps/core.xml") {
        return xml("sitemaps/core.xml", async () => renderCoreSitemap((await countCatalog(env)).updated));
    }
    const m = /^\/sitemaps\/(tested|switch2|catalog-([1-9]\d{0,3}))\.xml$/.exec(path);
    if (!m) {
        return notFound(request, env);
    }
    if (m[2] === undefined) {
        const kind = m[1] as "tested" | "switch2";
        return xml(`sitemaps/${kind}.xml`, async () => renderGameSitemap(await loadSitemapRows(env, kind)));
    }
    const shard = Number(m[2]);
    if (shard > catalogShardCount((await countCatalog(env)).n)) {
        return notFound(request, env);
    }
    return xml(`sitemaps/catalog-${shard}.xml`, async () =>
        renderGameSitemap(await loadSitemapRows(env, "catalog", shard))
    );
}

/** The cron runs daily; the extra two hours cover a late run. Re-submitting a URL is harmless. */
async function recentlyChangedUrls(env: AppEnv): Promise<string[]> {
    const ids = await loadRecentlyUpdated(env, 26);
    return ids.length > 0 ? [`${ORIGIN}/`, `${ORIGIN}/games/tested`, ...ids.map(gameUrl)] : [];
}

const PUBLIC_API_RE = /^\/(api\/(stats|games(\/[^/]+)?)|llms(-full)?\.txt|openapi\.json|feed\.xml|rss\.xml|game\/.+|sitemap\.xml|sitemaps\/.+)$/;

/** Everything readable without a key. Returns null when the path belongs to another handler. */
async function routeDiscovery(
    request: Request,
    env: AppEnv,
    ctx: ExecutionContext,
    url: URL
): Promise<Response | null> {
    const path = url.pathname;
    const id = deployId(env);

    switch (path) {
        case "/":
            return handleHome(request, env, ctx, url);
        case "/robots.txt":
            return respond(request, { type: TEXT_TYPE, body: renderRobots() });
        case "/llms.txt":
            return handleLlms(request, env, ctx);
        case "/llms-full.txt":
            return respondCached(request, ctx, id, "llms-full.txt", async () => {
                const [stats, tested] = await Promise.all([loadStats(env), loadTested(env)]);
                return { type: MD_TYPE, body: renderLlmsFull(stats, tested), headers: { Link: DISCOVERY_LINK } };
            });
        case "/openapi.json":
            return respond(request, {
                type: JSON_TYPE,
                body: JSON.stringify(buildOpenApi(env.PORTAL_VERSION), null, 2),
                headers: { Link: DISCOVERY_LINK },
            });
        case "/feed.xml":
            return respondCached(request, ctx, id, "feed.xml", async () => ({
                type: RSS_TYPE,
                body: renderCompatRss(await loadRecentTestedForFeed(env, 30)),
                headers: { Link: DISCOVERY_LINK },
            }));
        case "/rss.xml":
            return redirect(`${ORIGIN}/feed.xml`);
        case "/.well-known/llms.txt":
            return redirect(`${ORIGIN}/llms.txt`);
        case "/.well-known/llms-full.txt":
            return redirect(`${ORIGIN}/llms-full.txt`);
        case "/.well-known/openapi.json":
            return redirect(`${ORIGIN}/openapi.json`);
        case "/.well-known/api-catalog":
            return respond(request, {
                type: "application/linkset+json; charset=utf-8",
                body: JSON.stringify(buildApiCatalog(), null, 2),
            });
        case "/api/stats":
            return respondCached(request, ctx, id, "api/stats", async () => jsonPayload(await loadStats(env)));
        case "/api/games": {
            const query = parseListQuery(url);
            return respondCached(request, ctx, id, listCacheKey(query), () => listGames(env, query));
        }
        case "/games":
            return redirect(`${ORIGIN}/games/tested`);
    }
    if (path.startsWith("/api/games/")) {
        return handleGameDetail(request, env, safeDecode(path.slice("/api/games/".length)));
    }
    if (path.startsWith("/game/")) {
        return handleGamePage(request, env, path.slice("/game/".length));
    }
    if (path.startsWith("/games/")) {
        return handleHub(request, env, ctx, url);
    }
    if (path === "/sitemap.xml" || path.startsWith("/sitemaps/")) {
        return handleSitemap(request, env, ctx, path);
    }
    return null;
}

export default {
    async fetch(request: Request, env: AppEnv, ctx: ExecutionContext): Promise<Response> {
        const url = new URL(request.url);
        const path = url.pathname;

        try {
            // Plain http:// would otherwise be crawled as a duplicate of the whole site.
            if (url.protocol === "http:" && url.hostname === HOST) {
                return redirect(`${ORIGIN}${path}${url.search}`, request.method === "POST" ? 308 : 301);
            }
            if (request.method === "OPTIONS" && PUBLIC_API_RE.test(path)) {
                return corsPreflight();
            }
            if (request.method === "GET" || request.method === "HEAD") {
                const res = await routeDiscovery(request, env, ctx, url);
                if (res) {
                    return res;
                }
            }
            if (path === "/api/health" && request.method === "GET") {
                return jsonResponse({
                    ok: true,
                    service: "switchemu-compat-portal",
                    version: env.PORTAL_VERSION ?? "0.6.0",
                });
            }
            if (path === "/api/reports/recent" && request.method === "GET") {
                return await handleRecentReports(env);
            }
            if (path === "/api/reports" && request.method === "POST") {
                return await handleSubmitReport(request, env, ctx);
            }
            if (path === "/api/dumps/recent" && request.method === "GET") {
                return await handleRecentDumps(env);
            }
            if (path === "/api/dumps" && request.method === "POST") {
                return await handleSubmitDump(request, env, ctx);
            }
            if (path.startsWith("/api/dumps/") && request.method === "GET") {
                const dumpId = safeDecode(path.slice("/api/dumps/".length));
                return await handleGetDump(env, dumpId);
            }
            if (path.startsWith("/api/")) {
                return jsonResponse({ error: "API route not found" }, 404);
            }

            // Serve static SPA assets with security headers.
            const assetRes = await env.ASSETS.fetch(request);
            if (assetRes.status === 404 && (request.method === "GET" || request.method === "HEAD")) {
                return await notFound(request, env);
            }
            const headers = new Headers(assetRes.headers);
            for (const [k, v] of securityHeaders(false).entries()) {
                if (!headers.has(k)) {
                    headers.set(k, v);
                }
            }
            return new Response(assetRes.body, {
                status: assetRes.status,
                statusText: assetRes.statusText,
                headers,
            });
        } catch (err) {
            console.error(
                JSON.stringify({
                    event: "worker_error",
                    path,
                    method: request.method,
                    message: err instanceof Error ? err.message : String(err),
                })
            );
            return jsonResponse({ error: "Internal server error" }, 500);
        }
    },

    async scheduled(_controller: ScheduledController, env: AppEnv): Promise<void> {
        const expired = await env.DB.prepare(
            "UPDATE reports SET sanitized_log = NULL WHERE log_expires_at IS NOT NULL AND log_expires_at < datetime('now') AND sanitized_log IS NOT NULL"
        ).run();
        const expiredDumps = await env.DB.prepare(
            "DELETE FROM diagnostic_dumps WHERE expires_at < datetime('now')"
        ).run();
        const staleBucket = Math.floor(Date.now() / 3_600_000) - 2;
        await env.DB.prepare("DELETE FROM rate_limits WHERE window_bucket < ?1")
            .bind(staleBucket)
            .run();
        // Covers changes that bypass the report form, such as benchmark migrations for a new release.
        await pingIndexNow(env, await recentlyChangedUrls(env));
        console.log(
            JSON.stringify({
                event: "scheduled_cleanup",
                redacted_expired_logs: expired.meta.changes ?? 0,
                deleted_expired_dumps: expiredDumps.meta.changes ?? 0,
            })
        );
    },
} satisfies ExportedHandler<AppEnv>;
