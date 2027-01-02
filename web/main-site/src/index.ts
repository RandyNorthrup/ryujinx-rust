// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup
// switchemu.dev: the project landing page plus its crawler and AI agent files.

import {
    HTML_TYPE,
    MD_TYPE,
    prefersMarkdown,
    redirect,
    respond,
    respondCached,
    RSS_TYPE,
    SITEMAP_CACHE,
    TEXT_TYPE,
    XML_TYPE,
} from "../../compat-portal/src/lib/http.ts";
import type { Payload } from "../../compat-portal/src/lib/http.ts";
import { DISCOVERY_LINK, LINKS, SITE_ORIGIN } from "./facts.ts";
import { loadLive } from "./live.ts";
import { renderHome, renderLlms, renderNotFound, renderRobots, renderSitemap } from "./page.ts";
import { loadReleases, renderReleasesRss } from "./rss.ts";
import type { RssFeedKind } from "./rss.ts";

const HOST = new URL(SITE_ORIGIN).host;
/** Used while the portal or release API cannot be reached, so the page recovers immediately. */
const DEGRADED_CACHE = "no-store";
/** Release RSS feeds refresh every 5 minutes at the edge so new releases appear promptly. */
const RSS_CACHE = "public, max-age=300, s-maxage=300";

const SHORTCUTS: Record<string, string> = {
    "/download": LINKS.releases,
    "/nightly": LINKS.nightly,
    "/github": LINKS.github,
    "/wiki": LINKS.wiki,
    "/discord": LINKS.discord,
    "/compat": "https://compat.switchemu.dev/",
};

async function route(request: Request, env: MainEnv, ctx: ExecutionContext): Promise<Response> {
    const url = new URL(request.url);
    if (url.host !== HOST || url.protocol !== "https:") {
        return redirect(`${SITE_ORIGIN}${url.pathname}${url.search}`);
    }
    if (request.method !== "GET" && request.method !== "HEAD") {
        return new Response("Method not allowed", { status: 405, headers: { Allow: "GET, HEAD" } });
    }

    const link = { Link: DISCOVERY_LINK };
    const serve = (key: string, produce: () => Promise<Payload>): Promise<Response> =>
        respondCached(request, ctx, `main-${env.CF_VERSION_METADATA.id}`, key, produce);
    const llms = (): Promise<Response> =>
        serve("llms", async () => {
            const live = await loadLive(env.COMPAT);
            return { body: renderLlms(live), type: MD_TYPE, headers: link, ...(live ? {} : { cache: DEGRADED_CACHE }) };
        });

    const serveRss = (key: string, kind: RssFeedKind): Promise<Response> =>
        serve(key, async () => {
            const { releases, degraded } = await loadReleases(kind);
            return {
                body: renderReleasesRss(kind, releases),
                type: RSS_TYPE,
                headers: link,
                cache: degraded ? DEGRADED_CACHE : RSS_CACHE,
            };
        });

    switch (url.pathname) {
        case "/": {
            if (prefersMarkdown(request.headers.get("Accept"))) {
                const res = await llms();
                const varied = new Response(res.body, res);
                varied.headers.set("Vary", "Accept");
                return varied;
            }
            return serve("home", async () => {
                const live = await loadLive(env.COMPAT);
                const { html, csp } = await renderHome(live);
                return {
                    body: html,
                    type: HTML_TYPE,
                    headers: { ...link, "Content-Security-Policy": csp, Vary: "Accept" },
                    ...(live ? {} : { cache: DEGRADED_CACHE }),
                };
            });
        }
        case "/llms.txt":
            return llms();
        case "/.well-known/llms.txt":
            return redirect(`${SITE_ORIGIN}/llms.txt`);
        case "/llms-full.txt":
            return redirect("https://compat.switchemu.dev/llms-full.txt", 302);
        case "/robots.txt":
            return respond(request, { body: renderRobots(), type: TEXT_TYPE, cache: SITEMAP_CACHE });
        case "/feed.xml":
            return serveRss("rss-stable", "stable");
        case "/nightly.xml":
            return serveRss("rss-nightly", "nightly");
        case "/releases.xml":
            return serveRss("rss-all", "all");
        case "/rss.xml":
            return redirect(`${SITE_ORIGIN}/feed.xml`);
        case "/sitemap.xml":
            return serve("sitemap", async () => {
                const live = await loadLive(env.COMPAT);
                return {
                    body: renderSitemap(live),
                    type: XML_TYPE,
                    cache: live ? SITEMAP_CACHE : DEGRADED_CACHE,
                };
            });
    }

    const shortcut = SHORTCUTS[url.pathname.replace(/\/$/, "")];
    if (shortcut) {
        return redirect(shortcut, 302);
    }
    const { html, csp } = await renderNotFound();
    return respond(request, {
        body: html,
        type: HTML_TYPE,
        status: 404,
        cache: "public, max-age=60",
        headers: { "Content-Security-Policy": csp, "X-Robots-Tag": "noindex" },
    });
}

export default {
    async fetch(request, env, ctx): Promise<Response> {
        try {
            return await route(request, env, ctx);
        } catch (err) {
            console.error(
                JSON.stringify({
                    event: "unhandled_error",
                    path: new URL(request.url).pathname,
                    message: err instanceof Error ? err.message : String(err),
                })
            );
            return new Response("Something went wrong. Please try again.", {
                status: 500,
                headers: { "Content-Type": "text/plain; charset=utf-8", "Cache-Control": "no-store" },
            });
        }
    },
} satisfies ExportedHandler<MainEnv>;
