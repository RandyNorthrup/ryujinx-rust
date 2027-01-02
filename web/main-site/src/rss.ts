// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup
// Live RSS 2.0 release feeds for switchemu.dev (/feed.xml, /nightly.xml, /releases.xml).
// Reads directly from GitHub Releases with automatic failover to the self-hosted Forgejo mirror.

import { clip, escapeXml as x } from "../../compat-portal/src/lib/text.ts";
import { LINKS, SITE_ORIGIN } from "./facts.ts";

const GITHUB_RELEASES_BASE = "https://api.github.com/repos/RandyNorthrup/switchemu/releases";
const FORGEJO_RELEASES_BASE = "https://git.switchemu.dev/api/v1/repos/RandyNorthrup/switchemu/releases";
const MAX_API_BYTES = 1024 * 1024;
const UPSTREAM_TIMEOUT_MS = 8000;
const STABLE_MIN_ITEMS = 10;
const MAX_STABLE_PAGES = 5;

export type RssFeedKind = "stable" | "nightly" | "all";

export interface ReleaseAsset {
    name: string;
    size: number;
    downloadUrl: string;
}

export interface ReleaseItem {
    tagName: string;
    name: string;
    htmlUrl: string;
    body: string;
    publishedAt: string;
    prerelease: boolean;
    draft: boolean;
    assets: ReleaseAsset[];
}

interface FeedMeta {
    path: string;
    title: string;
    link: string;
    description: string;
}

const FEED_META: Record<RssFeedKind, FeedMeta> = {
    stable: {
        path: "/feed.xml",
        title: "SwitchEmu Releases & Announcements",
        link: LINKS.releases,
        description:
            "Official stable releases and announcements for SwitchEmu, the open-source Rust Nintendo Switch and Switch 2 emulator.",
    },
    nightly: {
        path: "/nightly.xml",
        title: "SwitchEmu Nightly Pre-Releases",
        link: LINKS.nightly,
        description:
            "Automated CI-verified rolling nightly pre-release builds from SwitchEmu main for Windows, Linux, and macOS (MoltenVK).",
    },
    all: {
        path: "/releases.xml",
        title: "SwitchEmu All Releases (Stable & Nightly)",
        link: LINKS.releases,
        description: "Every published SwitchEmu stable release and rolling nightly pre-release.",
    },
};

async function readTextBounded(res: Response, maxBytes: number): Promise<string | null> {
    if (!res.body) {
        return "";
    }
    const reader = res.body.getReader();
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

function normalizeRelease(raw: unknown, fallbackOrigin: string): ReleaseItem | null {
    if (!raw || typeof raw !== "object") {
        return null;
    }
    const r = raw as Record<string, unknown>;
    const tagName = String(r.tag_name ?? "").trim();
    if (!tagName) {
        return null;
    }
    const draft = Boolean(r.draft);
    const prerelease = Boolean(r.prerelease);
    const name = String(r.name ?? "").trim() || `SwitchEmu ${tagName}`;
    const htmlUrl =
        typeof r.html_url === "string" && r.html_url.startsWith("https://")
            ? r.html_url
            : `${fallbackOrigin}/releases/tag/${encodeURIComponent(tagName)}`;
    const body = typeof r.body === "string" ? r.body.replace(/\r\n/g, "\n").trim() : "";
    const publishedAt = String(r.published_at ?? r.created_at ?? "").trim();
    const rawAssets = Array.isArray(r.assets) ? r.assets : [];
    const assets: ReleaseAsset[] = [];
    for (const entry of rawAssets) {
        if (!entry || typeof entry !== "object") {
            continue;
        }
        const a = entry as Record<string, unknown>;
        const assetName = String(a.name ?? "").trim();
        const downloadUrl = String(a.browser_download_url ?? "").trim();
        const size = Number(a.size ?? 0);
        if (assetName && downloadUrl.startsWith("https://")) {
            assets.push({ name: assetName, size: Number.isFinite(size) ? size : 0, downloadUrl });
        }
    }
    return { tagName, name, htmlUrl, body, publishedAt, prerelease, draft, assets };
}

async function fetchReleaseList(
    url: string,
    accept: string,
    fallbackOrigin: string,
    fetchImpl: typeof fetch
): Promise<{ items: ReleaseItem[]; rawCount: number } | null> {
    try {
        const res = await fetchImpl(url, {
            headers: {
                Accept: accept,
                "User-Agent": "SwitchEmu-Site-RSS/1.0",
            },
            signal: AbortSignal.timeout(UPSTREAM_TIMEOUT_MS),
        });
        if (!res.ok) {
            return null;
        }
        const rawText = await readTextBounded(res, MAX_API_BYTES);
        if (rawText === null) {
            return null;
        }
        const parsed = JSON.parse(rawText) as unknown;
        if (!Array.isArray(parsed)) {
            return null;
        }
        const items = parsed
            .map((item) => normalizeRelease(item, fallbackOrigin))
            .filter((item): item is ReleaseItem => item !== null && !item.draft);
        return { items, rawCount: parsed.length };
    } catch {
        return null;
    }
}

async function fetchSingleRelease(
    url: string,
    accept: string,
    fallbackOrigin: string,
    fetchImpl: typeof fetch
): Promise<ReleaseItem | null> {
    try {
        const res = await fetchImpl(url, {
            headers: {
                Accept: accept,
                "User-Agent": "SwitchEmu-Site-RSS/1.0",
            },
            signal: AbortSignal.timeout(UPSTREAM_TIMEOUT_MS),
        });
        if (!res.ok) {
            return null;
        }
        const rawText = await readTextBounded(res, MAX_API_BYTES);
        if (rawText === null) {
            return null;
        }
        const item = normalizeRelease(JSON.parse(rawText) as unknown, fallbackOrigin);
        return item && !item.draft ? item : null;
    } catch {
        return null;
    }
}

async function fetchProviderReleases(
    kind: RssFeedKind,
    provider: "github" | "forgejo",
    fetchImpl: typeof fetch
): Promise<ReleaseItem[] | null> {
    const isGitHub = provider === "github";
    const base = isGitHub ? GITHUB_RELEASES_BASE : FORGEJO_RELEASES_BASE;
    const accept = isGitHub ? "application/vnd.github+json" : "application/json";
    const fallbackOrigin = isGitHub ? LINKS.github : LINKS.forgejo;
    const pageSize = kind === "stable" ? (isGitHub ? 100 : 50) : 30;
    const maxPages = kind === "stable" ? MAX_STABLE_PAGES : 1;

    const all: ReleaseItem[] = [];
    const seenTags = new Set<string>();
    let stableCount = 0;

    for (let page = 1; page <= maxPages; page++) {
        const query = isGitHub
            ? `?per_page=${pageSize}&page=${page}`
            : `?limit=${pageSize}&page=${page}`;
        const batch = await fetchReleaseList(`${base}${query}`, accept, fallbackOrigin, fetchImpl);
        if (batch === null) {
            return page === 1 ? null : all;
        }
        for (const item of batch.items) {
            if (!seenTags.has(item.tagName)) {
                seenTags.add(item.tagName);
                all.push(item);
                if (!item.prerelease) {
                    stableCount++;
                }
            }
        }
        if (batch.rawCount < pageSize || (kind === "stable" && stableCount >= STABLE_MIN_ITEMS)) {
            break;
        }
    }

    // Even if hundreds of nightlies pushed every stable release past MAX_STABLE_PAGES,
    // ensure /feed.xml always includes at least the current latest stable release.
    if (kind === "stable" && stableCount === 0) {
        const latest = await fetchSingleRelease(`${base}/latest`, accept, fallbackOrigin, fetchImpl);
        if (latest && !latest.prerelease && !seenTags.has(latest.tagName)) {
            all.push(latest);
        }
    }
    return all;
}

export async function loadReleases(
    kind: RssFeedKind = "all",
    fetchImpl: typeof fetch = fetch
): Promise<{ releases: ReleaseItem[]; degraded: boolean }> {
    const fromGitHub = await fetchProviderReleases(kind, "github", fetchImpl);
    if (fromGitHub !== null) {
        return { releases: fromGitHub, degraded: false };
    }
    const fromForgejo = await fetchProviderReleases(kind, "forgejo", fetchImpl);
    if (fromForgejo !== null) {
        return { releases: fromForgejo, degraded: false };
    }
    return { releases: [], degraded: true };
}

function toRfc2822(iso: string): string | null {
    const ms = Date.parse(iso);
    return Number.isNaN(ms) ? null : new Date(ms).toUTCString();
}

function fmtSizeMb(bytes: number): string {
    if (bytes >= 1024 * 1024) {
        return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
    }
    if (bytes >= 1024) {
        return `${Math.round(bytes / 1024)} KB`;
    }
    return `${bytes} B`;
}

function summarizeRelease(item: ReleaseItem): string {
    const lines: string[] = [];
    if (item.body) {
        lines.push(clip(item.body.replace(/\n{3,}/g, "\n\n"), 2200));
    } else {
        lines.push(
            `${item.name} (${item.prerelease ? "Nightly Pre-Release" : "Stable Release"}) is now available on GitHub Releases and the Forgejo mirror.`
        );
    }
    if (item.assets.length > 0) {
        lines.push(
            "",
            "Downloads:",
            ...item.assets.map((a) => `- ${a.name} (${fmtSizeMb(a.size)}): ${a.downloadUrl}`)
        );
    }
    lines.push(
        "",
        `Mirror: ${LINKS.forgejoReleases}/tag/${encodeURIComponent(item.tagName)}`,
        `Compatibility DB: ${LINKS.compat}`
    );
    return lines.join("\n");
}

export function filterReleasesForFeed(kind: RssFeedKind, releases: ReleaseItem[]): ReleaseItem[] {
    const published = releases.filter((r) => !r.draft);
    if (kind === "stable") {
        return published.filter((r) => !r.prerelease);
    }
    if (kind === "nightly") {
        return published.filter((r) => r.prerelease);
    }
    return published;
}

export function renderReleasesRss(kind: RssFeedKind, releases: ReleaseItem[], now = new Date()): string {
    const meta = FEED_META[kind];
    const selfUrl = `${SITE_ORIGIN}${meta.path}`;
    const filtered = filterReleasesForFeed(kind, releases);
    const lastBuild =
        filtered.map((r) => toRfc2822(r.publishedAt)).find(Boolean) ?? now.toUTCString();

    const items = filtered
        .map((r) => {
            const pubDate = toRfc2822(r.publishedAt);
            const category = r.prerelease ? "Nightly" : "Stable";
            // Keep GUID canonical across GitHub <-> Forgejo failover so RSS readers never duplicate entries.
            const canonicalGuid = `${LINKS.releases}/tag/${encodeURIComponent(r.tagName)}`;
            return [
                "    <item>",
                `      <title>${x(r.name)}</title>`,
                `      <link>${x(r.htmlUrl)}</link>`,
                `      <guid isPermaLink="true">${x(canonicalGuid)}</guid>`,
                pubDate ? `      <pubDate>${x(pubDate)}</pubDate>` : null,
                `      <category>${x(category)}</category>`,
                `      <description>${x(summarizeRelease(r))}</description>`,
                "    </item>",
            ]
                .filter(Boolean)
                .join("\n");
        })
        .join("\n");

    return `<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:atom="http://www.w3.org/2005/Atom">
  <channel>
    <title>${x(meta.title)}</title>
    <link>${x(meta.link)}</link>
    <description>${x(meta.description)}</description>
    <language>en-us</language>
    <lastBuildDate>${x(lastBuild)}</lastBuildDate>
    <atom:link href="${x(selfUrl)}" rel="self" type="application/rss+xml" />
${items ? `${items}\n` : ""}  </channel>
</rss>
`;
}
