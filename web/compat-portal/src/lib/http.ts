// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup
// Response helpers for the public, read-only discovery surface: security headers, CORS, ETag
// revalidation, HEAD support and a per-deployment edge cache.

/**
 * The one external script host is Cloudflare Web Analytics: the zone injects its beacon into HTML
 * responses, and blocking it would log a CSP error on every page. It reports to /cdn-cgi/rum.
 */
export const HTML_CSP =
    "default-src 'self'; img-src 'self' data: https://img-eshop.cdn.nintendo.net https://assets.nintendo.com https://atum-img-lp1.cdn.nintendo.net https://www.nintendo.com; style-src 'self' 'unsafe-inline'; script-src 'self' https://static.cloudflareinsights.com; connect-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'";

/** Browser: 5 minutes. Edge: 15 minutes. */
export const PUBLIC_CACHE = "public, max-age=300, s-maxage=900";
/** Sitemaps and other slow-moving files. Browser: 1 hour. Edge: 1 day. */
export const SITEMAP_CACHE = "public, max-age=3600, s-maxage=86400";

export function baseSecurityHeaders(): Headers {
    const h = new Headers();
    h.set("X-Content-Type-Options", "nosniff");
    h.set("X-Frame-Options", "DENY");
    h.set("Referrer-Policy", "no-referrer");
    h.set("Permissions-Policy", "camera=(), microphone=(), geolocation=()");
    return h;
}

export interface Payload {
    body: string;
    type: string;
    status?: number;
    cache?: string;
    headers?: Record<string, string>;
}

export const HTML_TYPE = "text/html; charset=utf-8";
export const MD_TYPE = "text/markdown; charset=utf-8";
export const TEXT_TYPE = "text/plain; charset=utf-8";
export const XML_TYPE = "application/xml; charset=utf-8";
export const RSS_TYPE = "application/rss+xml; charset=utf-8";
export const JSON_TYPE = "application/json; charset=utf-8";

async function etagFor(body: string): Promise<string> {
    const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(body));
    const hex = Array.from(new Uint8Array(digest).slice(0, 12))
        .map((b) => b.toString(16).padStart(2, "0"))
        .join("");
    // Weak, because Cloudflare may recompress the body on its way to the client.
    return `W/"${hex}"`;
}

export function etagMatches(ifNoneMatch: string | null, etag: string | null): boolean {
    if (!ifNoneMatch || !etag) {
        return false;
    }
    if (ifNoneMatch.trim() === "*") {
        return true;
    }
    const strip = (t: string): string => t.trim().replace(/^W\//, "");
    return ifNoneMatch.split(",").some((t) => strip(t) === strip(etag));
}

async function buildResponse(p: Payload): Promise<Response> {
    const h = baseSecurityHeaders();
    h.set("Content-Type", p.type);
    h.set("Cache-Control", p.cache ?? PUBLIC_CACHE);
    h.set("Access-Control-Allow-Origin", "*");
    h.set("Access-Control-Expose-Headers", "ETag, Link");
    h.set("ETag", await etagFor(p.body));
    if (p.type === HTML_TYPE) {
        h.set("Content-Security-Policy", HTML_CSP);
    }
    for (const [k, v] of Object.entries(p.headers ?? {})) {
        h.set(k, v);
    }
    return new Response(p.body, { status: p.status ?? 200, headers: h });
}

/** Apply conditional-request and HEAD semantics to a complete GET response. */
function finalize(request: Request, res: Response): Response {
    if (res.status === 200 && etagMatches(request.headers.get("If-None-Match"), res.headers.get("ETag"))) {
        const h = new Headers(res.headers);
        h.delete("Content-Type");
        h.delete("Content-Length");
        return new Response(null, { status: 304, headers: h });
    }
    if (request.method === "HEAD") {
        return new Response(null, { status: res.status, headers: res.headers });
    }
    return res;
}

export async function respond(request: Request, payload: Payload): Promise<Response> {
    return finalize(request, await buildResponse(payload));
}

/** Holds the intended Cache-Control inside the cache. Never sent to clients. */
const STORED_CACHE_CONTROL = "X-Stored-Cache-Control";

/** The zone's "Browser Cache TTL" setting rewrites Cache-Control on Cache API hits, so put ours back. */
export function restoreCached(hit: Response): Response {
    const res = new Response(hit.body, hit);
    const intended = res.headers.get(STORED_CACHE_CONTROL);
    if (intended) {
        res.headers.set("Cache-Control", intended);
        res.headers.delete(STORED_CACHE_CONTROL);
        res.headers.delete("Expires");
    }
    return res;
}

/**
 * Serve from the colo cache when possible. Workers run in front of Cloudflare's CDN cache, so
 * `s-maxage` only takes effect through the Cache API. Keys include the deployment id, which makes
 * every deploy start cold, and callers pass a normalized key so junk query strings cannot fragment
 * the cache. Clients can force a rebuild with `Cache-Control: no-cache` (the portal does this right
 * after a report is submitted).
 */
export async function respondCached(
    request: Request,
    ctx: ExecutionContext,
    deployId: string,
    key: string,
    produce: () => Promise<Payload>
): Promise<Response> {
    const cache = caches.default;
    const cacheKey = new Request(`https://compat.switchemu.dev/__edge/${encodeURIComponent(deployId)}/${key}`);
    const bypass = /\bno-cache\b/i.test(request.headers.get("Cache-Control") ?? "");

    if (!bypass) {
        const hit = await cache.match(cacheKey);
        if (hit) {
            return finalize(request, restoreCached(hit));
        }
    }
    const res = await buildResponse(await produce());
    if (res.status === 200 && !res.headers.get("Cache-Control")?.includes("no-store")) {
        const stored = new Response(res.clone().body, res);
        stored.headers.set(STORED_CACHE_CONTROL, res.headers.get("Cache-Control") ?? PUBLIC_CACHE);
        ctx.waitUntil(cache.put(cacheKey, stored));
    }
    return finalize(request, res);
}

export function redirect(location: string, status: 301 | 302 | 308 = 301): Response {
    const h = baseSecurityHeaders();
    h.set("Location", location);
    h.set("Cache-Control", "public, max-age=3600");
    return new Response(null, { status, headers: h });
}

/** Preflight reply for the read-only endpoints. Writes are deliberately not opened to other origins. */
export function corsPreflight(): Response {
    const h = baseSecurityHeaders();
    h.set("Access-Control-Allow-Origin", "*");
    h.set("Access-Control-Allow-Methods", "GET, HEAD, OPTIONS");
    h.set("Access-Control-Allow-Headers", "Accept, If-None-Match");
    h.set("Access-Control-Max-Age", "86400");
    return new Response(null, { status: 204, headers: h });
}

/** True when the client ranks `text/markdown` at least as high as `text/html`. */
export function prefersMarkdown(accept: string | null): boolean {
    if (!accept) {
        return false;
    }
    let md = 0;
    let html = 0;
    for (const part of accept.toLowerCase().split(",")) {
        const [type, ...params] = part.split(";").map((s) => s.trim());
        const qRaw = params.find((p) => p.startsWith("q="));
        const q = qRaw ? Number(qRaw.slice(2)) : 1;
        const weight = Number.isFinite(q) ? q : 0;
        if (type === "text/markdown") {
            md = Math.max(md, weight);
        } else if (type === "text/html" || type === "application/xhtml+xml") {
            html = Math.max(html, weight);
        }
    }
    return md > 0 && md >= html;
}
