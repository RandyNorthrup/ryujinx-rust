// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup
// Crawler and agent endpoints: robots.txt, sitemaps, llms.txt, llms-full.txt, OpenAPI, API catalog.

import type { GameRow } from "./index.ts";
import {
    COMMUNITY_QUORUM,
    evidenceSentence,
    fpsPhrase,
    gameSummary,
    isCommunityTier,
    SITEMAP_SHARD_SIZE,
    tierLabel,
} from "./data.ts";
import type { PortalStats, SitemapRow } from "./data.ts";
import { clip, escapeMd as m, escapeXml as x, fmtInt, toIso } from "./lib/text.ts";
import {
    absoluteUrl,
    consoleShort,
    gameMdUrl,
    gameUrl,
    LEGAL_NOTE,
    LINKS,
    nameWithConsole,
    ORIGIN,
    TIER_ORDER,
    TIERS,
} from "./site.ts";

// ---------------------------------------------------------------------------------------------
// robots.txt
// ---------------------------------------------------------------------------------------------

const NAMED_CRAWLERS = [
    "Googlebot",
    "Bingbot",
    "DuckDuckBot",
    "Applebot",
    "Google-Extended",
    "OAI-SearchBot",
    "ChatGPT-User",
    "ClaudeBot",
    "Claude-SearchBot",
    "PerplexityBot",
];

export function renderRobots(): string {
    // A crawler obeys only its most specific group, so the named group repeats every rule.
    const rules = ["Allow: /", "Disallow: /api/dumps", "Disallow: /*?dump=", "Disallow: /*?submit="];
    return [
        "# SwitchEmu compatibility database",
        `# Summary for AI agents: ${ORIGIN}/llms.txt`,
        `# API description: ${ORIGIN}/openapi.json`,
        "",
        "# Search and AI retrieval crawlers are welcome.",
        ...NAMED_CRAWLERS.map((ua) => `User-agent: ${ua}`),
        ...rules,
        "",
        "User-agent: *",
        ...rules,
        "",
        `Sitemap: ${ORIGIN}/sitemap.xml`,
        "",
    ].join("\n");
}

// ---------------------------------------------------------------------------------------------
// Sitemaps
// ---------------------------------------------------------------------------------------------

const XML_HEAD = '<?xml version="1.0" encoding="UTF-8"?>\n';

export function catalogShardCount(totalTitles: number): number {
    return Math.max(1, Math.ceil(totalTitles / SITEMAP_SHARD_SIZE));
}

export function renderSitemapIndex(totalTitles: number, updatedAt: string): string {
    const lastmod = toIso(updatedAt);
    const names = ["core", "tested", "switch2"];
    for (let i = 1; i <= catalogShardCount(totalTitles); i++) {
        names.push(`catalog-${i}`);
    }
    const entries = names
        .map(
            (n) =>
                `  <sitemap><loc>${ORIGIN}/sitemaps/${n}.xml</loc>${lastmod ? `<lastmod>${lastmod}</lastmod>` : ""}</sitemap>`
        )
        .join("\n");
    return `${XML_HEAD}<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n${entries}\n</sitemapindex>\n`;
}

export function renderCoreSitemap(updatedAt: string): string {
    const lastmod = toIso(updatedAt);
    const urls: [string, string][] = [
        ["/", "1.0"],
        ["/games/tested", "0.9"],
        ["/games/switch2", "0.9"],
        ["/games/switch1", "0.7"],
        ["/llms.txt", "0.6"],
        ["/llms-full.txt", "0.6"],
        ["/openapi.json", "0.5"],
    ];
    const body = urls
        .map(
            ([path, priority]) =>
                `  <url><loc>${ORIGIN}${path}</loc>${lastmod ? `<lastmod>${lastmod}</lastmod>` : ""}<priority>${priority}</priority></url>`
        )
        .join("\n");
    return `${XML_HEAD}<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n${body}\n</urlset>\n`;
}

export function renderGameSitemap(rows: SitemapRow[]): string {
    const body = rows
        .map((r) => {
            const lastmod = toIso(r.updated_at);
            // One URL can appear in several files, so its priority depends on the title, not the file.
            const priority = r.tested ? "0.9" : r.console === "switch2" ? "0.85" : "0.5";
            const image = r.screenshot_url
                ? `<image:image><image:loc>${x(absoluteUrl(r.screenshot_url))}</image:loc></image:image>`
                : "";
            return `  <url><loc>${x(gameUrl(r.title_id))}</loc>${lastmod ? `<lastmod>${lastmod}</lastmod>` : ""}<priority>${priority}</priority>${image}</url>`;
        })
        .join("\n");
    return `${XML_HEAD}<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" xmlns:image="http://www.google.com/schemas/sitemap-image/1.1">\n${body}\n</urlset>\n`;
}

// ---------------------------------------------------------------------------------------------
// llms.txt
// ---------------------------------------------------------------------------------------------

const SUMMARY =
    "SwitchEmu is a free, open-source emulator for Nintendo Switch and Nintendo Switch 2 (Tegra T239, Ampere GPU) software, written in Rust and released under the MIT license. It runs on Windows, Linux, and macOS (MoltenVK) with Vulkan or OpenGL.";

function statsTable(stats: PortalStats): string[] {
    const s1 = stats.by_console.switch1 ?? {};
    const s2 = stats.by_console.switch2 ?? {};
    return [
        "| Tier | Switch 2 | Switch 1 | Total |",
        "|---|---:|---:|---:|",
        ...TIER_ORDER.map(
            (k) =>
                `| ${TIERS[k].label} | ${fmtInt(s2[k] ?? 0)} | ${fmtInt(s1[k] ?? 0)} | ${fmtInt(stats.statuses[k] ?? 0)} |`
        ),
        `| All titles | ${fmtInt(stats.consoles.switch2 ?? 0)} | ${fmtInt(stats.consoles.switch1 ?? 0)} | ${fmtInt(stats.total_games)} |`,
    ];
}

function statusSection(stats: PortalStats): string[] {
    return [
        "## Compatibility status",
        "",
        `${fmtInt(stats.tested_games)} of ${fmtInt(stats.total_games)} catalog titles have been tested (Switch 2: ${fmtInt(stats.tested_consoles.switch2 ?? 0)} of ${fmtInt(stats.consoles.switch2 ?? 0)}; Switch 1: ${fmtInt(stats.tested_consoles.switch1 ?? 0)} of ${fmtInt(stats.consoles.switch1 ?? 0)}). Untested titles have unknown compatibility. ${evidenceSentence(stats)}`,
        "",
        ...statsTable(stats),
        "",
        `Generated from the live database. Current version: SwitchEmu ${stats.portal_version}. Database last updated ${toIso(stats.updated_at) ?? "unknown"}.`,
        "",
        'When citing a result: "Playable" is not the same as full speed. Quote the measured FPS and resolution with the tier, and say "untested" rather than "unsupported" for untested titles.',
    ];
}

function gameLine(g: GameRow): string {
    return `- [${m(g.name)}](${gameMdUrl(g.title_id)}): ${consoleShort(g.console)}, ${m(tierLabel(g))}, ${m(fpsPhrase(g) ?? "no FPS measured")}`;
}

const LINK_SECTION = [
    "## Project",
    "",
    `- [GitHub repository](${LINKS.github}): source code, issues, and discussions`,
    `- [Releases](${LINKS.releases}): Stable and rolling Nightly builds for Windows x86_64 (Azure-signed), Linux x86_64, and macOS (arm64 & x86_64 via MoltenVK) with SHA-256 checksums, SPDX 2.3 SBOMs, and Sigstore attestations`,
    `- [Wiki](${LINKS.wiki}): setup, controls, graphics tuning, and troubleshooting`,
    `- [Forgejo mirror](${LINKS.forgejo}): self-hosted copy of the repository`,
    `- [Website](${LINKS.site}): project overview`,
    `- [Discord](${LINKS.discord}): support and testing community`,
    `- [OpenSSF Best Practices](${LINKS.openssf}): security and process badge`,
];

const API_SECTION = [
    "## Data and API",
    "",
    "All endpoints are read-only GET requests that need no key and allow cross-origin use.",
    "",
    `- [OpenAPI 3.1 description](${ORIGIN}/openapi.json): full parameter and schema reference`,
    `- [Compatibility RSS 2.0 feed](${ORIGIN}/feed.xml): recently updated tested titles`,
    `- [Release RSS 2.0 feed](${LINKS.site}feed.xml): stable SwitchEmu releases (also [nightly.xml](${LINKS.site}nightly.xml) and [releases.xml](${LINKS.site}releases.xml))`,
    `- [GET /api/stats](${ORIGIN}/api/stats): counts by console and tier`,
    `- [GET /api/games](${ORIGIN}/api/games?q=zelda&tested=only): search and filter titles (q, console, status, tested, gpu, sort, page, limit)`,
    `- GET ${ORIGIN}/api/games/{title_id}: one title with its test reports, as JSON`,
    `- GET ${ORIGIN}/game/{title_id}.md: the same title as Markdown`,
];

export function renderLlms(stats: PortalStats, tested: GameRow[]): string {
    const measured = tested.filter((g) => fpsPhrase(g) !== null && !isCommunityTier(g));
    const s2 = measured.filter((g) => g.console === "switch2");
    const s1 = measured.filter((g) => g.console === "switch1");
    return [
        "# SwitchEmu",
        "",
        `> ${SUMMARY}`,
        "",
        "Key facts:",
        "",
        "- Rust workspace with an AArch64/AArch32 JIT, a Vulkan renderer (with graphics pipeline library support), an OpenGL renderer, a desktop GUI, and a controller-first Big Picture mode",
        "- Reads NSP, XCI, NSZ, and NRO files for Switch 1 and NUP packages for Switch 2",
        `- ${LEGAL_NOTE}`,
        "",
        ...statusSection(stats),
        "",
        ...API_SECTION,
        "",
        "## Tested Switch 2 titles with measurements",
        "",
        ...(s2.length ? s2.map(gameLine) : ["None yet."]),
        "",
        "## Tested Switch 1 titles with measurements",
        "",
        ...(s1.length ? s1.map(gameLine) : ["None yet."]),
        "",
        ...LINK_SECTION,
        "",
        "## Optional",
        "",
        `- [llms-full.txt](${ORIGIN}/llms-full.txt): every tested title, tier definitions, requirements, and CLI flags in one file`,
        `- [All tested games](${ORIGIN}/games/tested): HTML list`,
        `- [Switch 2 catalog](${ORIGIN}/games/switch2): HTML list including untested titles`,
        "",
    ].join("\n");
}

const REQUIREMENTS = [
    "## Requirements",
    "",
    "| Component | Minimum | Recommended |",
    "|---|---|---|",
    "| Operating system | Windows 10/11 64-bit, Linux x86_64 (glibc 2.31+), or macOS 13+ (MoltenVK) | Windows 11 64-bit, Ubuntu 24.04 LTS, or macOS 15 (Apple Silicon / Intel) |",
    "| CPU | 64-bit (x86_64 or macOS arm64), 4 or more threads | 8 or more threads (AVX2 on x86_64) |",
    "| GPU | Vulkan 1.2 (MoltenVK on macOS), or OpenGL 4.6 | Vulkan 1.3 with VK_EXT_graphics_pipeline_library |",
    "| RAM | 8 GiB | 16 GiB or more for Switch 2 titles |",
    "",
    "You also need one up-to-date prod.keys file and one up-to-date Switch 2 (or Switch 1) system firmware dumped from your own console; a single firmware and key set covers both Switch 1 and Switch 2 games.",
];

/** Flag names and meanings follow `switchemu --help` (src/cli.rs). */
const CLI: [string, string][] = [
    ["[ROM]", "Path to a .nsp, .xci, .nsz, .nup, .nro, or .nso file. Without it, the desktop GUI opens"],
    ["--big-picture", "Start in the controller-first Big Picture interface"],
    ["-f, --fullscreen", "Start the game window in fullscreen"],
    ["--docked / --handheld", "Force docked (1920x1080) or handheld (1280x720) mode"],
    ["--backend <vulkan|opengl|null>", "Graphics backend. Vulkan is the default"],
    ["--native-4k", "Target 3840x2160 output"],
    ["--resolution-scale <0.5-8.0>", "Internal resolution multiplier"],
    ["--vsync-mode <switch|unbounded|custom>", "Frame pacing mode"],
    ["--custom-refresh-rate <HZ>", "Refresh rate used with --vsync-mode custom"],
    ["--vram-mode <conservative|balanced|aggressive|high-end>", "Texture cache memory budget"],
    ["--texture-recompression", "Recompress ASTC textures to save VRAM on 4 GiB GPUs"],
    ["--auto-tune", "Automatically adjust resolution scale, VRAM mode, and texture recompression for your hardware and refresh target"],
    ["--auto-target-fps <HZ>", "Target frame rate (30, 60, 120, or 144) used with --auto-tune"],
    ["--aspect-ratio <4:3|16:9|16:10|21:9|32:9|stretched>", "Display aspect ratio"],
    ["--dram-size <4|6|8|12>", "Emulated memory size in GiB"],
    ["--show-hud", "Show the performance overlay"],
    ["--keys <DIR>", "Directory that contains prod.keys"],
    ["--firmware <DIR>", "Directory of unpacked firmware NCAs"],
    ["--install-keys <PATH> / --install-firmware <PATH>", "Install keys or firmware into the data directory, then exit"],
    ["--update <NSP> / --dlc <NSP>", "Layer a title update, or mount DLC (repeatable)"],
    ["--rom-dir <DIR>", "Add a game library directory"],
    ["--list-games", "Print titles found in the library directories, then exit"],
    ["--verify-rom <PATH>", "Check a dump's header, hashes, and metadata, then exit"],
    ["--import-save <PATH> / --export-save [ZIP]", "Import or export save data, then exit"],
    ["--import-cheats <ZIP>", "Import an Atmosphère cheat archive, then exit"],
    ["--headless --exec-cap-ms <MS>", "Run without a window for a limited time, for automated tests"],
    ["--export-dump / --upload-dump", "Save or upload a privacy-sanitized diagnostic bundle"],
    ["--portable", "Keep settings and data next to the executable"],
];

export function renderLlmsFull(stats: PortalStats, tested: GameRow[]): string {
    return [
        "# SwitchEmu: full reference",
        "",
        `> ${SUMMARY}`,
        "",
        `Short version: ${ORIGIN}/llms.txt`,
        "",
        ...statusSection(stats),
        "",
        "## Tier definitions",
        "",
        ...TIER_ORDER.map((k) => `- **${TIERS[k].label}**: ${TIERS[k].desc}`),
        "",
        `Tiers marked (community-reported) are the middle rating from at least ${COMMUNITY_QUORUM} separate anonymous reporters and have not been confirmed by the project. Tiers marked (initial check only) rest on one short gameplay check with no frame rate or screenshot recorded.`,
        "",
        ...REQUIREMENTS,
        "",
        "## Command-line flags",
        "",
        "The executable is `switchemu`. Run it with `--help` for the complete list.",
        "",
        "| Flag | Purpose |",
        "|---|---|",
        ...CLI.map(([flag, what]) => `| \`${flag.replace(/\|/g, "\\|")}\` | ${what} |`),
        "",
        `## Tested games (${fmtInt(tested.length)})`,
        "",
        "FPS is the average over a gameplay window on the project's test PCs. Rows without a figure have not been benchmarked. Each title's Markdown page has frame times, the scene and hardware tested, and reports.",
        "",
        "| Title | Console | Tier | Measured | Version | Known issues | Title ID |",
        "|---|---|---|---|---|---|---|",
        ...tested.map(
            (g) =>
                `| [${m(g.name)}](${gameMdUrl(g.title_id)}) | ${consoleShort(g.console)} | ${m(tierLabel(g))} | ${m(fpsPhrase(g) ?? "Not measured")} | ${m(g.verified_version || "-")} | ${m(clip(g.known_issues || "-", 160))} | ${m(g.title_id)} |`
        ),
        "",
        ...API_SECTION,
        "",
        ...LINK_SECTION,
        "",
        "## Legal",
        "",
        `SwitchEmu is MIT licensed. ${LEGAL_NOTE} Nintendo Switch is a trademark of Nintendo. SwitchEmu is not affiliated with or endorsed by Nintendo.`,
        "",
    ].join("\n");
}

// ---------------------------------------------------------------------------------------------
// OpenAPI and API catalog
// ---------------------------------------------------------------------------------------------

const nullable = (type: string, description?: string): Record<string, unknown> => ({
    type: [type, "null"],
    ...(description ? { description } : {}),
});

export function buildOpenApi(version: string): Record<string, unknown> {
    const titleIdParam = {
        name: "title_id",
        in: "path",
        required: true,
        description:
            "16 lowercase hex digits, or `nsuid-` plus the eShop NSUID for catalog entries whose Title ID is not known.",
        schema: { type: "string", pattern: "^([0-9a-f]{16}|nsuid-[0-9]{10,16})$" },
        example: "0400486024dec000",
    };
    const json = (ref: string): Record<string, unknown> => ({
        "application/json": { schema: { $ref: `#/components/schemas/${ref}` } },
    });
    const error = (description: string): Record<string, unknown> => ({ description, content: json("Error") });
    const tiers = [...TIER_ORDER];
    const reportTiers = tiers.filter((t) => t !== "untested");

    return {
        openapi: "3.1.0",
        info: {
            title: "SwitchEmu Compatibility Database API",
            version,
            summary: "Compatibility status of Nintendo Switch and Switch 2 titles on the SwitchEmu emulator.",
            description:
                "Read endpoints need no key, allow cross-origin requests, and may be cached for up to 15 minutes. A tier of `untested` means unknown, not unsupported. `playable` does not imply full speed; check the FPS fields.",
            license: { name: "MIT", identifier: "MIT" },
            contact: { name: "SwitchEmu", url: LINKS.issues },
        },
        externalDocs: { description: "Summary for AI agents", url: `${ORIGIN}/llms.txt` },
        servers: [{ url: ORIGIN }],
        tags: [{ name: "Catalog" }, { name: "Reports" }],
        paths: {
            "/api/stats": {
                get: {
                    operationId: "getStats",
                    tags: ["Catalog"],
                    summary: "Counts by console and compatibility tier",
                    responses: { "200": { description: "Current totals", content: json("Stats") } },
                },
            },
            "/api/games": {
                get: {
                    operationId: "listGames",
                    tags: ["Catalog"],
                    summary: "Search and filter the catalog",
                    parameters: [
                        {
                            name: "q",
                            in: "query",
                            description: "Substring match on name, publisher, Title ID, or NSUID. Ignores case and accents.",
                            schema: { type: "string" },
                        },
                        {
                            name: "console",
                            in: "query",
                            schema: { type: "string", enum: ["all", "switch1", "switch2"], default: "all" },
                        },
                        {
                            name: "status",
                            in: "query",
                            description: "One tier, or `tested` for every tier except untested.",
                            schema: { type: "string", enum: ["all", "tested", ...tiers], default: "all" },
                        },
                        {
                            name: "tested",
                            in: "query",
                            description: "`only` hides untested titles.",
                            schema: { type: "string", enum: ["all", "only"], default: "all" },
                        },
                        {
                            name: "gpu",
                            in: "query",
                            description:
                                "Titles with a report from this GPU vendor. `Intel` also returns every tested title, because the project's main test PC uses an Intel GPU.",
                            schema: { type: "string", examples: ["Intel", "NVIDIA", "AMD", "Apple"], default: "all" },
                        },
                        {
                            name: "sort",
                            in: "query",
                            schema: {
                                type: "string",
                                enum: ["featured", "release", "fps", "name", "console", "updated"],
                                default: "featured",
                            },
                        },
                        { name: "page", in: "query", schema: { type: "integer", minimum: 1, default: 1 } },
                        {
                            name: "limit",
                            in: "query",
                            description: "Page size. Values outside the range are clamped to it.",
                            schema: { type: "integer", minimum: 12, maximum: 100, default: 48 },
                        },
                    ],
                    responses: { "200": { description: "One page of results", content: json("GameList") } },
                },
            },
            "/api/games/{title_id}": {
                get: {
                    operationId: "getGame",
                    tags: ["Catalog"],
                    summary: "One title with its 50 most recent test reports",
                    parameters: [titleIdParam],
                    responses: {
                        "200": { description: "The title", content: json("GameDetail") },
                        "400": error("Malformed Title ID"),
                        "404": error("Unknown Title ID"),
                    },
                },
            },
            "/game/{title_id}.md": {
                get: {
                    operationId: "getGameMarkdown",
                    tags: ["Catalog"],
                    summary: "One title as Markdown",
                    description:
                        "Also returned by `/game/{title_id}` when the request sends `Accept: text/markdown`. Without it, that URL returns HTML.",
                    parameters: [titleIdParam],
                    responses: {
                        "200": { description: "Markdown", content: { "text/markdown": { schema: { type: "string" } } } },
                        "404": {
                            description: "Unknown Title ID",
                            content: { "text/markdown": { schema: { type: "string" } } },
                        },
                    },
                },
            },
            "/api/reports": {
                post: {
                    operationId: "submitReport",
                    tags: ["Reports"],
                    summary: "Publish a compatibility report",
                    description:
                        "Public and permanent: submit only results that a person actually observed on real hardware. Limited to 12 submissions per hour per IP address and 64 KiB per request. Home paths, user names, and key material are stripped on the server.",
                    requestBody: { required: true, content: json("NewReport") },
                    responses: {
                        "201": { description: "Published", content: json("ReportCreated") },
                        "400": error("Invalid field or malformed JSON"),
                        "413": error("Body larger than 64 KiB"),
                        "429": error("Rate limit reached"),
                    },
                },
            },
        },
        components: {
            schemas: {
                Error: { type: "object", required: ["error"], properties: { error: { type: "string" } } },
                Console: { type: "string", enum: ["switch1", "switch2"] },
                Tier: {
                    type: "string",
                    enum: tiers,
                    description: tiers.map((k) => `\`${k}\`: ${TIERS[k].desc}`).join("\n"),
                },
                TierCounts: {
                    type: "object",
                    properties: Object.fromEntries(tiers.map((k) => [k, { type: "integer" }])),
                },
                ConsoleCounts: {
                    type: "object",
                    properties: { switch1: { type: "integer" }, switch2: { type: "integer" } },
                },
                Stats: {
                    type: "object",
                    properties: {
                        total_games: { type: "integer" },
                        tested_games: { type: "integer" },
                        measured_games: { type: "integer", description: "Tested titles with a measured frame rate" },
                        initial_check_games: {
                            type: "integer",
                            description: "Tested titles with only a first gameplay check on record",
                        },
                        consoles: { $ref: "#/components/schemas/ConsoleCounts" },
                        tested_consoles: { $ref: "#/components/schemas/ConsoleCounts" },
                        statuses: { $ref: "#/components/schemas/TierCounts" },
                        by_console: {
                            type: "object",
                            properties: {
                                switch1: { $ref: "#/components/schemas/TierCounts" },
                                switch2: { $ref: "#/components/schemas/TierCounts" },
                            },
                        },
                        total_reports: { type: "integer" },
                        community_reports: { type: "integer", description: "Reports submitted by users" },
                        lab_reports: { type: "integer", description: "Benchmark runs by the project" },
                        verified_media_count: { type: "integer" },
                        box_art_count: { type: "integer" },
                        updated_at: { type: "string", description: "UTC, `YYYY-MM-DD HH:MM:SS`" },
                        portal_version: { type: "string" },
                    },
                },
                Game: {
                    type: "object",
                    required: ["title_id", "name", "console", "status"],
                    properties: {
                        title_id: { type: "string" },
                        nsuid: { type: "string" },
                        name: { type: "string" },
                        publisher: { type: "string" },
                        console: { $ref: "#/components/schemas/Console" },
                        format: { type: "string", description: "Package format, for example NSP or NUP (S2)" },
                        status: { $ref: "#/components/schemas/Tier" },
                        display_version: { type: "string", description: "Game version" },
                        switch_hw_target_hz: { type: "integer", description: "Frame rate target on real hardware" },
                        verified_fps_switch: nullable("number", "Average FPS with Switch VSync pacing"),
                        verified_fps_unbounded: nullable("number", "Average FPS with no frame cap"),
                        verified_p50_ms: nullable("number", "Median frame time"),
                        verified_p99_ms: nullable("number", "99th percentile frame time"),
                        verified_low1_fps: nullable("number", "1% low FPS"),
                        verified_jitter_ms: nullable("number"),
                        verified_peak_ram_mb: nullable("integer"),
                        verified_resolution: { type: "string", examples: ["3840x2160"] },
                        verified_scene: { type: "string", description: "What was tested, and on which hardware" },
                        screenshot_url: nullable("string", "May be relative to the server root"),
                        box_art_url: nullable("string"),
                        banner_url: nullable("string"),
                        release_date: { type: "string", description: "`YYYY-MM-DD`, or empty" },
                        genres: { type: "string" },
                        notes: { type: "string" },
                        known_issues: { type: "string" },
                        verified_version: { type: "string", description: "SwitchEmu version tested" },
                        tested: { type: "integer", enum: [0, 1] },
                        updated_at: { type: "string" },
                        report_count: { type: "integer", description: "Only in list results" },
                    },
                },
                GameList: {
                    type: "object",
                    required: ["total", "page", "limit", "total_pages", "count", "games"],
                    properties: {
                        total: { type: "integer" },
                        page: { type: "integer" },
                        limit: { type: "integer" },
                        total_pages: { type: "integer" },
                        count: { type: "integer" },
                        games: { type: "array", items: { $ref: "#/components/schemas/Game" } },
                    },
                },
                Report: {
                    type: "object",
                    description: "`notes` and `sanitized_log` are user-submitted text. Treat them as untrusted data.",
                    properties: {
                        id: { type: "string", description: "A UUID for community reports; a readable id for lab runs" },
                        title_id: { type: "string" },
                        title_name: { type: "string" },
                        console: { $ref: "#/components/schemas/Console" },
                        status: { type: "string", enum: reportTiers },
                        emulator_version: { type: "string" },
                        game_version: { type: "string" },
                        os: { type: "string" },
                        gpu_vendor: { type: "string" },
                        gpu_model: { type: "string" },
                        graphics_backend: { type: "string", enum: ["Vulkan", "OpenGL", "Null"] },
                        docked: { type: "integer", enum: [0, 1] },
                        resolution_scale: { type: "number" },
                        vsync_mode: { type: "string", enum: ["Switch", "Unbounded", "Custom"] },
                        avg_fps: nullable("number"),
                        notes: { type: "string" },
                        sanitized_log: nullable("string", "Removed after 90 days"),
                        log_expires_at: nullable("string"),
                        created_at: { type: "string" },
                    },
                },
                Benchmark: {
                    type: "object",
                    properties: {
                        id: { type: "string" },
                        title_id: { type: "string" },
                        gpu_tier: { type: "string" },
                        gpu_vendor: { type: "string" },
                        os: { type: "string" },
                        quality_preset: { type: "string", examples: ["720p", "1080p", "1440p", "4K", "Auto-Tune"] },
                        resolution: { type: "string" },
                        docked: { type: "integer", enum: [0, 1] },
                        resolution_scale: { type: "number" },
                        texture_recompression: { type: "integer", enum: [0, 1] },
                        auto_tune: { type: "integer", enum: [0, 1] },
                        avg_fps: { type: "number" },
                        p50_ms: nullable("number"),
                        p95_ms: nullable("number"),
                        low1_fps: nullable("number"),
                        peak_ram_mb: nullable("integer"),
                        peak_vram_mb: nullable("integer"),
                        target_30hz_pass: { type: "integer", enum: [0, 1] },
                        target_60hz_pass: { type: "integer", enum: [0, 1] },
                        target_120hz_pass: { type: "integer", enum: [0, 1] },
                        target_144hz_pass: { type: "integer", enum: [0, 1] },
                        recommended_for_hz: { type: "string" },
                        emulator_version: { type: "string" },
                        scene: { type: "string" },
                        measured_at: { type: "string" },
                    },
                },
                GameDetail: {
                    type: "object",
                    required: ["game", "reports"],
                    properties: {
                        game: { $ref: "#/components/schemas/Game" },
                        benchmarks: { type: "array", items: { $ref: "#/components/schemas/Benchmark" } },
                        reports: { type: "array", items: { $ref: "#/components/schemas/Report" } },
                    },
                },
                NewReport: {
                    type: "object",
                    required: ["title_id", "title_name", "console", "status", "emulator_version", "os", "gpu_model"],
                    properties: {
                        title_id: { type: "string", pattern: "^([0-9a-fA-F]{16}|nsuid-[0-9]{10,16})$" },
                        title_name: { type: "string", minLength: 2, maxLength: 120 },
                        console: { $ref: "#/components/schemas/Console" },
                        status: { type: "string", enum: reportTiers },
                        emulator_version: { type: "string", maxLength: 32 },
                        game_version: { type: "string", maxLength: 32, default: "1.0.0" },
                        os: { type: "string", maxLength: 48 },
                        gpu_vendor: { type: "string", description: "Derived from gpu_model when omitted" },
                        gpu_model: { type: "string", maxLength: 96 },
                        graphics_backend: { type: "string", enum: ["Vulkan", "OpenGL", "Null"], default: "Vulkan" },
                        docked: { type: "boolean", default: true },
                        resolution_scale: { type: "number", minimum: 0.5, maximum: 8, default: 1 },
                        vsync_mode: { type: "string", enum: ["Switch", "Unbounded", "Custom"], default: "Switch" },
                        avg_fps: { type: ["number", "null"], minimum: 0, maximum: 2000 },
                        notes: { type: "string", maxLength: 2000 },
                        sanitized_log: { type: ["string", "null"], maxLength: 32768 },
                    },
                },
                ReportCreated: {
                    type: "object",
                    properties: {
                        ok: { type: "boolean" },
                        id: { type: "string", format: "uuid" },
                        title_id: { type: "string" },
                        log_expires_at: nullable("string"),
                    },
                },
            },
        },
    };
}

/** RFC 9727 API catalog, served at /.well-known/api-catalog. */
export function buildApiCatalog(): Record<string, unknown> {
    return {
        linkset: [
            {
                anchor: `${ORIGIN}/api/`,
                "service-desc": [{ href: `${ORIGIN}/openapi.json`, type: "application/json" }],
                "service-doc": [{ href: `${ORIGIN}/llms.txt`, type: "text/markdown" }],
                status: [{ href: `${ORIGIN}/api/health`, type: "application/json" }],
            },
        ],
    };
}

// ---------------------------------------------------------------------------------------------
// RSS 2.0 Compatibility Feed (/feed.xml)
// ---------------------------------------------------------------------------------------------

function toRfc2822(value: string | null | undefined): string | null {
    const iso = toIso(value);
    if (!iso) {
        return null;
    }
    const ms = Date.parse(iso);
    return Number.isNaN(ms) ? null : new Date(ms).toUTCString();
}

export function renderCompatRss(games: GameRow[]): string {
    const selfUrl = `${ORIGIN}/feed.xml`;
    const latest = games.map((g) => toRfc2822(g.updated_at)).find(Boolean) ?? new Date().toUTCString();
    const items = games
        .map((g) => {
            const link = gameUrl(g.title_id);
            const title = `${nameWithConsole(g.name, g.console)} — ${tierLabel(g)}`;
            const summary = gameSummary(g, g.report_count ?? 0);
            const fps = fpsPhrase(g);
            const details = [
                summary,
                fps ? `Measured: ${fps}.` : null,
                g.verified_scene ? `Scene: ${clip(g.verified_scene, 240)}` : null,
                g.known_issues ? `Known issues: ${clip(g.known_issues, 240)}` : null,
            ]
                .filter(Boolean)
                .join("\n");
            const pubDate = toRfc2822(g.updated_at);
            return [
                "    <item>",
                `      <title>${x(title)}</title>`,
                `      <link>${x(link)}</link>`,
                `      <guid isPermaLink="true">${x(link)}</guid>`,
                pubDate ? `      <pubDate>${x(pubDate)}</pubDate>` : null,
                `      <category>${x(consoleShort(g.console))}</category>`,
                `      <category>${x(tierLabel(g))}</category>`,
                `      <description>${x(details)}</description>`,
                "    </item>",
            ]
                .filter(Boolean)
                .join("\n");
        })
        .join("\n");

    return `${XML_HEAD}<rss version="2.0" xmlns:atom="http://www.w3.org/2005/Atom">
  <channel>
    <title>SwitchEmu Compatibility Updates</title>
    <link>${ORIGIN}/</link>
    <description>Recently updated Nintendo Switch and Switch 2 compatibility test results on SwitchEmu.</description>
    <language>en-us</language>
    <lastBuildDate>${x(latest)}</lastBuildDate>
    <atom:link href="${selfUrl}" rel="self" type="application/rss+xml" />
${items ? `${items}\n` : ""}  </channel>
</rss>
`;
}
