// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup
// SwitchEmu Compatibility Database & Community Report Portal (Cloudflare Worker)

export interface AppEnv extends Env {
    REPORT_SALT?: string;
}

const VALID_CONSOLES = new Set(["switch1", "switch2"]);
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

interface GameRow {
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

interface ReportRow {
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
            "default-src 'self'; img-src 'self' data: https://img-eshop.cdn.nintendo.net https://assets.nintendo.com https://atum-img-lp1.cdn.nintendo.net https://www.nintendo.com; style-src 'self' 'unsafe-inline'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'"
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

async function handleStats(env: AppEnv): Promise<Response> {
    const [totals, testedTotals, byConsole, byTestedConsole, byStatus, reportTotal, benchTotal, boxArtTotal] =
        await Promise.all([
            env.DB.prepare("SELECT COUNT(*) AS count FROM games").first<{ count: number }>(),
            env.DB.prepare("SELECT COUNT(*) AS count FROM games WHERE status != 'untested'").first<{
                count: number;
            }>(),
            env.DB.prepare("SELECT console, COUNT(*) AS count FROM games GROUP BY console").all<{
                console: string;
                count: number;
            }>(),
            env.DB.prepare(
                "SELECT console, COUNT(*) AS count FROM games WHERE status != 'untested' GROUP BY console"
            ).all<{ console: string; count: number }>(),
            env.DB.prepare("SELECT status, COUNT(*) AS count FROM games GROUP BY status").all<{
                status: string;
                count: number;
            }>(),
            env.DB.prepare("SELECT COUNT(*) AS count FROM reports").first<{ count: number }>(),
            env.DB.prepare(
                "SELECT COUNT(*) AS count FROM games WHERE verified_fps_unbounded IS NOT NULL OR screenshot_url IS NOT NULL"
            ).first<{ count: number }>(),
            env.DB.prepare(
                "SELECT COUNT(*) AS count FROM games WHERE box_art_url IS NOT NULL AND box_art_url != ''"
            ).first<{ count: number }>(),
        ]);

    const consoles: Record<string, number> = { switch1: 0, switch2: 0 };
    for (const row of byConsole.results) {
        consoles[row.console] = row.count;
    }

    const testedConsoles: Record<string, number> = { switch1: 0, switch2: 0 };
    for (const row of byTestedConsole.results) {
        testedConsoles[row.console] = row.count;
    }

    const statuses: Record<string, number> = {
        perfect: 0,
        playable: 0,
        ingame: 0,
        menus: 0,
        boots: 0,
        nothing: 0,
        untested: 0,
    };
    for (const row of byStatus.results) {
        statuses[row.status] = row.count;
    }

    return jsonResponse({
        total_games: totals?.count ?? 0,
        tested_games: testedTotals?.count ?? 0,
        consoles,
        tested_consoles: testedConsoles,
        statuses,
        total_reports: reportTotal?.count ?? 0,
        verified_media_count: benchTotal?.count ?? 0,
        box_art_count: boxArtTotal?.count ?? 0,
        portal_version: env.PORTAL_VERSION ?? "0.3.0",
    });
}

async function handleListGames(env: AppEnv, url: URL): Promise<Response> {
    const q = (url.searchParams.get("q") ?? "").trim().toLowerCase();
    const consoleFilter = (url.searchParams.get("console") ?? "all").toLowerCase();
    const statusFilter = (url.searchParams.get("status") ?? "all").toLowerCase();
    const testedFilter = (url.searchParams.get("tested") ?? "all").toLowerCase();
    const gpuFilter = (url.searchParams.get("gpu") ?? "all").trim();
    const sort = (url.searchParams.get("sort") ?? "featured").toLowerCase();
    const limitRaw = Number(url.searchParams.get("limit") ?? "48");
    const limit = Number.isFinite(limitRaw) ? Math.min(100, Math.max(12, Math.trunc(limitRaw))) : 48;
    const pageRaw = Number(url.searchParams.get("page") ?? "1");
    const page = Number.isFinite(pageRaw) ? Math.max(1, Math.trunc(pageRaw)) : 1;
    const offset = (page - 1) * limit;

    const clauses: string[] = [];
    const params: unknown[] = [];

    if (VALID_CONSOLES.has(consoleFilter)) {
        params.push(consoleFilter);
        clauses.push(`g.console = ?${params.length}`);
    }
    if (statusFilter === "tested") {
        clauses.push("g.status != 'untested'");
    } else if (VALID_STATUSES.has(statusFilter)) {
        params.push(statusFilter);
        clauses.push(`g.status = ?${params.length}`);
    }
    if (testedFilter === "only") {
        clauses.push("g.status != 'untested'");
    }
    if (q.length > 0) {
        params.push(`%${q}%`);
        const idx = params.length;
        clauses.push(
            `(LOWER(g.name) LIKE ?${idx} OR LOWER(g.publisher) LIKE ?${idx} OR LOWER(g.title_id) LIKE ?${idx} OR LOWER(g.nsuid) LIKE ?${idx})`
        );
    }
    if (gpuFilter && gpuFilter.toLowerCase() !== "all") {
        params.push(gpuFilter.toLowerCase());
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

    return jsonResponse({
        total,
        page,
        limit,
        total_pages: totalPages,
        count: res.results.length,
        games: res.results,
    });
}

async function handleGameDetail(env: AppEnv, titleIdRaw: string): Promise<Response> {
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

    const reports = await env.DB.prepare(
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
        .all<ReportRow>();

    return jsonResponse({
        game,
        reports: reports.results,
    });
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

async function handleSubmitReport(request: Request, env: AppEnv): Promise<Response> {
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
    const emuVersion = sanitizeUserText(String(payload.emulator_version ?? "0.3.0"), 32);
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

    // Promote an 'untested' catalog title on first community report, or insert brand-new titles.
    await env.DB.prepare(
        `INSERT INTO games (title_id, name, console, format, status, display_version, notes, verified_version, tested)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, 1)
         ON CONFLICT(title_id) DO UPDATE SET
             status = CASE WHEN games.status = 'untested' THEN excluded.status ELSE games.status END,
             tested = 1,
             verified_version = CASE WHEN games.verified_version = '' THEN excluded.verified_version ELSE games.verified_version END,
             updated_at = datetime('now')`
    )
        .bind(
            titleId,
            titleName,
            consoleFamily,
            consoleFamily === "switch2" ? "NUP (S2)" : "NSP",
            status,
            gameVersion,
            notes || "Community submitted report.",
            emuVersion
        )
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

async function handleSubmitDump(request: Request, env: AppEnv): Promise<Response> {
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
    const emuVersion = sanitizeUserText(String(payload.emulator_version ?? "0.3.0"), 32);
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

export default {
    async fetch(request: Request, env: AppEnv): Promise<Response> {
        const url = new URL(request.url);
        const path = url.pathname;

        try {
            if (path === "/api/health" && request.method === "GET") {
                return jsonResponse({
                    ok: true,
                    service: "switchemu-compat-portal",
                    version: env.PORTAL_VERSION ?? "0.3.0",
                });
            }
            if (path === "/api/stats" && request.method === "GET") {
                return await handleStats(env);
            }
            if (path === "/api/games" && request.method === "GET") {
                return await handleListGames(env, url);
            }
            if (path.startsWith("/api/games/") && request.method === "GET") {
                const tid = decodeURIComponent(path.slice("/api/games/".length));
                return await handleGameDetail(env, tid);
            }
            if (path === "/api/reports/recent" && request.method === "GET") {
                return await handleRecentReports(env);
            }
            if (path === "/api/reports" && request.method === "POST") {
                return await handleSubmitReport(request, env);
            }
            if (path === "/api/dumps/recent" && request.method === "GET") {
                return await handleRecentDumps(env);
            }
            if (path === "/api/dumps" && request.method === "POST") {
                return await handleSubmitDump(request, env);
            }
            if (path.startsWith("/api/dumps/") && request.method === "GET") {
                const dumpId = decodeURIComponent(path.slice("/api/dumps/".length));
                return await handleGetDump(env, dumpId);
            }
            if (path.startsWith("/api/")) {
                return jsonResponse({ error: "API route not found" }, 404);
            }

            // Serve static SPA assets with security headers.
            const assetRes = await env.ASSETS.fetch(request);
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
        console.log(
            JSON.stringify({
                event: "scheduled_cleanup",
                redacted_expired_logs: expired.meta.changes ?? 0,
                deleted_expired_dumps: expiredDumps.meta.changes ?? 0,
            })
        );
    },
} satisfies ExportedHandler<AppEnv>;
