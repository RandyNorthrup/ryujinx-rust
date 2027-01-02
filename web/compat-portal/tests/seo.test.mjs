// SPDX-License-Identifier: MIT
// Integration tests for the crawler- and agent-facing surface, run against the real Worker.

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test, { after, before } from "node:test";

import { buildBatches, collectUrls, readKey } from "../scripts/indexnow.mjs";
import { COMMUNITY_ID, FILLER_COUNT, FOLD_ID, FOLD_NAME, rootDir, startWorker, XSS_ID } from "./helpers.mjs";

const ORIGIN = "https://compat.switchemu.dev";
let worker;
let stats;

const get = (p, init = {}) => fetch(`${worker.base}${p}`, { redirect: "manual", ...init });
const text = async (p, init) => (await get(p, init)).text();

/** Parse every JSON-LD block the way a crawler does: up to the first closing script tag. */
function jsonLd(html) {
    return [...html.matchAll(/<script type="application\/ld\+json">([\s\S]*?)<\/script>/g)].map((m) => JSON.parse(m[1]));
}
const node = (html, type) => jsonLd(html).flatMap((d) => d["@graph"]).find((n) => n["@type"] === type);
const locs = (xml) => [...xml.matchAll(/<loc>([^<]+)<\/loc>/g)].map((m) => m[1]);
const count = (s, needle) => s.split(needle).length - 1;

/** Minimal well-formedness check: declaration, balanced tags, no bare ampersands. */
function assertWellFormedXml(xml) {
    assert.ok(xml.startsWith('<?xml version="1.0" encoding="UTF-8"?>'));
    assert.doesNotMatch(xml, /&(?!(amp|lt|gt|quot|#39);)/);
    const stack = [];
    for (const [, close, name, self] of xml.matchAll(/<(\/?)([a-zA-Z:]+)[^>]*?(\/?)>/g)) {
        if (close) assert.equal(stack.pop(), name);
        else if (!self) stack.push(name);
    }
    assert.deepEqual(stack, []);
}

function assertSecurityHeaders(res, { html = false } = {}) {
    assert.equal(res.headers.get("x-content-type-options"), "nosniff");
    assert.equal(res.headers.get("x-frame-options"), "DENY");
    assert.match(res.headers.get("permissions-policy") ?? "", /camera=\(\)/);
    if (html) {
        const csp = res.headers.get("content-security-policy") ?? "";
        assert.match(csp, /default-src 'self'/);
        // Exact on purpose: no inline scripts, and no host beyond the injected analytics beacon.
        assert.match(csp, /script-src 'self' https:\/\/static\.cloudflareinsights\.com;/);
    }
}

before(async () => {
    worker = await startWorker();
    stats = await (await get("/api/stats")).json();
}, { timeout: 180_000 });
after(() => worker?.stop());

test("robots.txt welcomes search and AI crawlers and names the sitemap", async () => {
    const res = await get("/robots.txt");
    assert.equal(res.status, 200);
    assert.match(res.headers.get("content-type"), /^text\/plain/);
    const body = await res.text();
    for (const ua of [
        "*", "Googlebot", "Bingbot", "DuckDuckBot", "OAI-SearchBot", "ChatGPT-User", "ClaudeBot",
        "Claude-SearchBot", "PerplexityBot", "Applebot", "Google-Extended",
    ]) {
        assert.ok(body.includes(`User-agent: ${ua}\n`), ua);
    }
    // Crawlers obey only their own group, so each group must carry the full rule set.
    assert.equal(count(body, "Allow: /\n"), 2);
    assert.equal(count(body, "Disallow: /api/dumps\n"), 2);
    assert.doesNotMatch(body, /Disallow: \/(api\/games|api\/stats)?\n/);
    assert.ok(body.includes(`Sitemap: ${ORIGIN}/sitemap.xml`));
    assert.ok(body.includes(`${ORIGIN}/llms.txt`));
});

test("sitemap index lists every shard, and shards cover the catalog exactly once", async () => {
    const res = await get("/sitemap.xml");
    assert.equal(res.status, 200);
    assert.match(res.headers.get("content-type"), /^application\/xml/);
    assert.match(res.headers.get("cache-control"), /max-age=3600, s-maxage=86400/);
    const index = await res.text();
    assertWellFormedXml(index);
    const shards = Math.ceil((stats.total_games - 1) / 5000); // minus the non-catalog fixture
    assert.ok(shards >= 2, "fixtures must span more than one shard");
    assert.deepEqual(locs(index), [
        ...["core", "tested", "switch2"].map((n) => `${ORIGIN}/sitemaps/${n}.xml`),
        ...Array.from({ length: shards }, (_, i) => `${ORIGIN}/sitemaps/catalog-${i + 1}.xml`),
    ]);

    const all = [];
    for (let i = 1; i <= shards; i++) {
        const xml = await text(`/sitemaps/catalog-${i}.xml`);
        assertWellFormedXml(xml);
        const urls = locs(xml).filter((u) => u.includes("/game/"));
        assert.ok(urls.length <= 5000);
        all.push(...urls);
    }
    assert.equal(all.length, stats.total_games - 1);
    assert.equal(new Set(all).size, all.length);
    assert.ok(all.length > FILLER_COUNT);
    assert.equal((await get(`/sitemaps/catalog-${shards + 1}.xml`)).status, 404);
    assert.equal((await get("/sitemaps/nope.xml")).status, 404);
});

test("tested and switch2 sitemaps match D1 and carry lastmod and priority", async () => {
    const tested = await text("/sitemaps/tested.xml");
    assertWellFormedXml(tested);
    assert.equal(count(tested, "<url>"), stats.tested_games - 1); // minus the non-catalog fixture
    assert.equal(count(tested, "<priority>0.9</priority>"), count(tested, "<url>"));
    assert.match(tested, /<lastmod>\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ<\/lastmod>/);
    assert.ok(!tested.includes(COMMUNITY_ID));

    const s2 = await text("/sitemaps/switch2.xml");
    assertWellFormedXml(s2);
    assert.equal(count(s2, "<url>"), stats.consoles.switch2);

    const core = locs(await text("/sitemaps/core.xml"));
    for (const url of core) {
        const res = await get(url.replace(ORIGIN, ""));
        assert.equal(res.status, 200, url);
    }
});

test("every tested page in the sitemap returns 200 with its own canonical and a unique title", async () => {
    const titles = new Set();
    const urls = locs(await text("/sitemaps/tested.xml")).filter((u) => u.includes("/game/"));
    for (const url of urls) {
        const res = await get(url.replace(ORIGIN, ""));
        assert.equal(res.status, 200, url);
        const html = await res.text();
        assert.ok(html.includes(`<link rel="canonical" href="${url}" />`), url);
        titles.add(/<title>([^<]+)<\/title>/.exec(html)[1]);
    }
    assert.equal(titles.size, urls.length);
});

test("game page serves complete HTML without JavaScript", async () => {
    const { games } = await (await get("/api/games?console=switch2&tested=only&limit=100")).json();
    const g = games.find((x) => x.verified_fps_unbounded != null && x.screenshot_url && x.known_issues);
    const res = await get(`/game/${g.title_id}`);
    assert.equal(res.status, 200);
    assertSecurityHeaders(res, { html: true });
    assert.match(res.headers.get("vary"), /Accept/);
    assert.match(res.headers.get("link"), /llms\.txt>; rel="describedby"/);
    assert.match(res.headers.get("link"), /openapi\.json>; rel="service-desc"/);
    const html = await res.text();

    assert.match(html, /<title>[^<]+ Compatibility on SwitchEmu — Playable \| compat\.switchemu\.dev<\/title>/);
    assert.equal(count(html, "<h1"), 1);
    assert.ok(html.includes(`<meta property="og:image" content="${ORIGIN}${g.screenshot_url}" />`));
    assert.ok(html.includes('<meta name="twitter:card" content="summary_large_image" />'));
    assert.ok(html.includes(`${g.verified_fps_unbounded} FPS`));
    assert.ok(html.includes('id="telemetry"'));
    assert.ok(html.includes("Known issues"));
    assert.ok(html.includes(`href="/?game=${g.title_id}"`));

    assert.equal(node(html, "VideoGame").gamePlatform, "Nintendo Switch 2");
    assert.equal(node(html, "BreadcrumbList").itemListElement.length, 3);
    assert.equal(node(html, "SoftwareApplication").name, "SwitchEmu");
    // No invented ratings: the database has no user review scores.
    assert.doesNotMatch(html, /aggregateRating|ratingValue|"Review"/);
});

test("slow titles are flagged so Playable is not read as full speed", async () => {
    const { games } = await (await get("/api/games?tested=only&limit=100&sort=fps")).json();
    const more = await (await get("/api/games?tested=only&limit=100&sort=fps&page=2")).json();
    const slow = [...games, ...more.games].find(
        (g) => g.verified_fps_unbounded != null && g.verified_fps_unbounded < g.switch_hw_target_hz / 2
    );
    assert.ok(slow, "seed data should contain a slow title");
    assert.match(await text(`/game/${slow.title_id}`), /less than half of the game&#39;s \d+ Hz target/);
    assert.match(await text(`/game/${slow.title_id}.md`), /less than half of the game's \d+ Hz target/);
});

test("untested pages say so and never invent results", async () => {
    const html = await text("/game/nsuid-70020000000001");
    assert.match(html, /Not tested yet\./);
    assert.match(html, /Compatibility on SwitchEmu — Untested \|/);
    assert.ok(!html.includes('id="telemetry"'));
    // One community report is shown, but it does not rate the title.
    const reported = await text(`/game/${XSS_ID}`);
    assert.match(reported, /No rating yet\./);
    assert.match(reported, /Compatibility on SwitchEmu — Untested \|/);
    assert.match(reported, /1 community report so far/);
});

test("ratings with no frame rate or screenshot behind them are marked provisional", async () => {
    const { games } = await (await get("/api/games?tested=only&sort=name&limit=100")).json();
    const thin = games.find(
        (g) => g.verified_scene && !g.screenshot_url && g.verified_fps_unbounded == null && g.verified_fps_switch == null
    );
    assert.ok(thin, "seed data should contain an initial check");
    const html = await text(`/game/${thin.title_id}`);
    assert.match(html, /Playable \(initial check only\)/);
    assert.match(html, /treat this rating as provisional/);
    assert.ok(!(await text("/game/0100535012974000")).includes("initial check only)"), "Hades is measured");
    assert.ok(stats.initial_check_games > 0 && stats.measured_games > 0);
    assert.ok(stats.initial_check_games + stats.measured_games <= stats.tested_games);
    const sentence = `${stats.measured_games} have a measured frame rate and ${stats.initial_check_games} have had only`;
    for (const p of ["/", "/llms.txt", "/llms-full.txt"]) {
        assert.ok((await text(p)).includes(sentence), p);
    }
});

test("a run rated above the title's tier never reads as the current tier", async () => {
    const id = "0400c3f00006e000";
    const { game, reports } = await (await get(`/api/games/${id}`)).json();
    assert.notEqual(game.status, "perfect");
    assert.ok(reports.some((r) => r.status === "perfect"), "fixture needs an older run rated Perfect");
    const note = "The current tier for this title is Playable.";
    assert.ok((await text(`/game/${id}`)).includes(note));
    assert.ok((await text(`/game/${id}.md`)).includes(note));
    // No note when every run agrees with the title.
    const agreeing = await (await get("/api/games/040041e0212ae000")).json();
    assert.ok(agreeing.reports.length > 0 && agreeing.reports.every((r) => r.status === agreeing.game.status));
    assert.ok(!(await text("/game/040041e0212ae000")).includes("The current tier for this title is"));
});

test("a name that already ends with its console is not suffixed twice", async () => {
    for (const p of ["/game/0400486024dec000", "/game/0400486024dec000.md", "/llms-full.txt"]) {
        assert.doesNotMatch(await text(p), /\(Switch 2\) \(Switch 2\)/, p);
    }
});

test("hostile names and notes are escaped in HTML and JSON-LD", async () => {
    const html = await text(`/game/${XSS_ID}`);
    assert.ok(!html.includes("<script>alert"));
    assert.ok(!html.includes("<img src=x"));
    assert.ok(!html.includes("<b>7800"));
    const game = node(html, "VideoGame");
    assert.ok(game.name.startsWith("</script><script>alert(1)</script>"), "JSON-LD must round-trip the real name");
    assert.equal(game.publisher.name, "A & B <Studio>");
    // Only the theme script and JSON-LD may exist.
    assert.equal(count(html, "<script"), 2);

    const home = await text("/");
    assert.ok(!home.includes("<script>alert"));
    assert.ok(!(await text("/games/switch1")).includes("<script>alert"));
});

test("hostile notes stay inert in Markdown", async () => {
    const md = await text(`/game/${XSS_ID}.md`);
    assert.doesNotMatch(md, /\n# Heading/);
    assert.ok(!md.includes("[click](https://evil.example)"));
    assert.ok(!md.includes("<script>"));
    assert.match(md, /anonymous and unverified/);
    assert.match(md, /Community report/);
});

test("titles that exist only through the report form are not indexable or promoted", async () => {
    const res = await get(`/game/${COMMUNITY_ID}`);
    assert.equal(res.status, 200);
    assert.equal(res.headers.get("x-robots-tag"), "noindex");
    const html = await res.text();
    assert.match(html, /<meta name="robots" content="noindex, follow" \/>/);
    assert.match(html, /Perfect \(community-reported\)/);
    for (const p of ["/llms.txt", "/llms-full.txt", "/games/tested", "/sitemaps/tested.xml"]) {
        assert.ok(!(await text(p)).includes(COMMUNITY_ID), p);
    }
});

test("Markdown is served by extension and by Accept header", async () => {
    const id = XSS_ID;
    const byExt = await get(`/game/${id}.md`);
    assert.equal(byExt.status, 200);
    assert.match(byExt.headers.get("content-type"), /^text\/markdown/);
    assert.ok(byExt.headers.get("link").includes(`<${ORIGIN}/api/games/${id}>; rel="alternate"; type="application/json"`));
    const body = await byExt.text();
    assert.equal(await text(`/game/${id}`, { headers: { Accept: "text/markdown, text/html;q=0.8" } }), body);
    const browser = await get(`/game/${id}`, {
        headers: { Accept: "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8" },
    });
    assert.match(browser.headers.get("content-type"), /^text\/html/);
});

test("unknown and malformed game ids return 404, and variants redirect to one URL", async () => {
    for (const p of ["/game/ffffffffffffffff", "/game/not-an-id", "/game/%E0%A4%A", "/game/%3Cscript%3Ealert(1)%3C%2Fscript%3E"]) {
        const res = await get(p);
        assert.equal(res.status, 404, p);
        assert.equal(res.headers.get("x-robots-tag"), "noindex");
        assert.ok(!(await res.text()).includes("<script>alert"));
    }
    assert.equal((await get("/game/ffffffffffffffff.md")).status, 404);
    for (const [from, to] of [
        [`/game/${XSS_ID.toUpperCase()}`, `/game/${XSS_ID}`],
        [`/game/${XSS_ID}/`, `/game/${XSS_ID}`],
        [`/games/${XSS_ID}`, `/game/${XSS_ID}`],
        ["/games/", "/games/tested"],
        ["/games/tested?page=1", "/games/tested"],
        ["/.well-known/llms.txt", "/llms.txt"],
    ]) {
        const res = await get(from);
        assert.equal(res.status, 301, from);
        assert.equal(res.headers.get("location"), `${ORIGIN}${to}`);
    }
    // The old SPA fallback answered 200 for any path.
    assert.equal((await get("/no-such-page")).status, 404);
    assert.equal((await get("/api/games/%E0%A4%A")).status, 400);
});

test("browse lists paginate with crawlable links", async () => {
    const first = await get("/games/switch1");
    assert.equal(first.status, 200);
    assertSecurityHeaders(first, { html: true });
    const html = await first.text();
    assert.ok(html.includes('href="/games/switch1?page=2"'));
    assert.equal(count(html, "<tr><td>") + count(html, "<tr>\n                <td>"), 100);
    const second = await text("/games/switch1?page=2");
    assert.ok(second.includes(`<link rel="canonical" href="${ORIGIN}/games/switch1?page=2" />`));
    for (const p of ["/games/switch1?page=9999", "/games/switch1?page=0", "/games/switch1?page=abc", "/games/other"]) {
        assert.equal((await get(p)).status, 404, p);
    }
});

test("homepage is server-rendered with live numbers, links and structured data", async () => {
    const res = await get("/");
    assert.equal(res.status, 200);
    assertSecurityHeaders(res, { html: true });
    const html = await res.text();
    assert.ok(!html.includes("<!--ssr:"), "every marker must be filled");
    assert.equal(count(html, "<h1"), 1);
    assert.ok(html.includes(`<link rel="canonical" href="${ORIGIN}/" />`));
    assert.equal(count(html, 'class="game-card'), 48);
    assert.ok(html.includes(`id="statTotal">${stats.total_games.toLocaleString("en-US")}<`));

    assert.equal(
        node(html, "WebSite").potentialAction.target.urlTemplate,
        `${ORIGIN}/?q={search_term_string}`
    );
    assert.ok(node(html, "Dataset").description.includes(stats.tested_games.toLocaleString("en-US")));
    assert.equal(node(html, "SoftwareApplication").offers.price, "0");
    const faq = node(html, "FAQPage").mainEntity;
    assert.equal(faq.length, 5);
    const visible = html.replace(/<script[\s\S]*?<\/script>/g, "");
    for (const q of faq) assert.ok(visible.includes(`<h3>${q.name}</h3>`), "FAQ markup must match visible text");
});

test("homepage variants: filters skip default cards, one-off views are noindex, agents get Markdown", async () => {
    const filtered = await text("/?q=zelda");
    assert.equal(count(filtered, 'class="game-card'), 0);
    assert.ok(filtered.includes(`<link rel="canonical" href="${ORIGIN}/" />`));
    for (const p of ["/?dump=DUMP-20261222-ABC123", "/?submit=1"]) {
        assert.equal((await get(p)).headers.get("x-robots-tag"), "noindex");
    }
    assert.equal((await get("/")).headers.get("x-robots-tag"), null);
    const md = await get("/", { headers: { Accept: "text/markdown" } });
    assert.match(md.headers.get("content-type"), /^text\/markdown/);
    assert.match(await md.text(), /^# SwitchEmu\n/);
});

test("llms.txt follows the llmstxt.org layout with live numbers", async () => {
    const res = await get("/llms.txt");
    assert.equal(res.status, 200);
    assert.match(res.headers.get("content-type"), /^text\/markdown/);
    assert.equal(res.headers.get("access-control-allow-origin"), "*");
    const body = await res.text();
    const lines = body.split("\n");
    assert.match(lines[0], /^# SwitchEmu$/);
    assert.match(lines[2], /^> /);
    assert.equal(count(body, "\n# "), 0);
    assert.ok(body.includes(`${stats.tested_games} of ${stats.total_games.toLocaleString("en-US")} catalog titles`));
    for (const url of [
        "https://github.com/RandyNorthrup/switchemu", "https://git.switchemu.dev/RandyNorthrup/switchemu",
        "https://discord.gg/UJwzDaa5aY", "https://www.bestpractices.dev/projects/19156", `${ORIGIN}/openapi.json`,
        `${ORIGIN}/llms-full.txt`,
    ]) {
        assert.ok(body.includes(`(${url})`), url);
    }
    for (const [, url] of body.matchAll(/\]\((https:\/\/compat\.switchemu\.dev\/game\/[^)]+)\)/g)) {
        assert.equal((await get(url.replace(ORIGIN, ""))).status, 200, url);
    }
});

test("llms-full.txt has tier definitions, CLI flags and one row per tested catalog title", async () => {
    const body = await text("/llms-full.txt");
    for (const tier of ["Perfect", "Playable", "In-Game", "Menus", "Boots", "Nothing", "Untested"]) {
        assert.ok(body.includes(`- **${tier}**: `), tier);
    }
    assert.ok(body.includes("`--big-picture`"));
    const rows = body.split("\n").filter((l) => l.startsWith(`| [`));
    assert.equal(rows.length, stats.tested_games - 1);
    for (const row of rows) {
        assert.equal(row.replace(/\\\|/g, "").split("|").length, 9, row);
    }
});

test("documented CLI flags exist in src/cli.rs", async () => {
    const cli = fs.readFileSync(path.join(rootDir, "..", "..", "src", "cli.rs"), "utf8");
    const section = (await text("/llms-full.txt")).split("## Command-line flags")[1].split("\n## ")[0];
    const flags = new Set([...section.matchAll(/--[a-z0-9][a-z0-9-]+/g)].map((m) => m[0]));
    flags.delete("--help");
    assert.ok(flags.size > 25);
    for (const flag of flags) {
        const field = flag.slice(2).replace(/-/g, "_");
        assert.ok(cli.includes(`pub ${field}:`) || cli.includes(`long = "${flag.slice(2)}"`), flag);
    }
});

test("openapi.json is OpenAPI 3.1, resolves its references and matches live responses", async () => {
    const res = await get("/openapi.json");
    assert.match(res.headers.get("content-type"), /^application\/json/);
    const doc = await res.json();
    assert.equal(doc.openapi, "3.1.0");
    assert.deepEqual(Object.keys(doc.paths).sort(), [
        "/api/games", "/api/games/{title_id}", "/api/reports", "/api/stats", "/game/{title_id}.md",
    ]);
    const params = doc.paths["/api/games"].get.parameters.map((p) => p.name);
    assert.deepEqual(params, ["q", "console", "status", "tested", "gpu", "sort", "page", "limit"]);

    const refs = [...JSON.stringify(doc).matchAll(/"\$ref":"#\/components\/schemas\/(\w+)"/g)].map((m) => m[1]);
    for (const ref of refs) assert.ok(doc.components.schemas[ref], ref);

    // Every field the API returns must be documented.
    const props = (name) => Object.keys(doc.components.schemas[name].properties);
    const undocumented = (obj, name) => Object.keys(obj).filter((k) => !props(name).includes(k));
    const list = await (await get("/api/games?limit=12")).json();
    const detail = await (await get(`/api/games/${XSS_ID}`)).json();
    assert.deepEqual(undocumented(stats, "Stats"), []);
    assert.deepEqual(undocumented(list, "GameList"), []);
    assert.deepEqual(undocumented(list.games[0], "Game"), []);
    assert.deepEqual(undocumented(detail.reports[0], "Report"), []);
    assert.equal((await (await get("/api/games?limit=1")).json()).limit, 12);
    assert.equal((await (await get("/api/games?limit=999")).json()).limit, 100);
});

test("list requests that mean different things never share a cache entry", async () => {
    const list = async (qs) => (await get(`/api/games?${qs}`)).json();
    // An empty or invalid number means the default, whichever request fills the cache first.
    for (const [first, second] of [["sort=name&limit=", "sort=name"], ["sort=fps", "sort=fps&limit=&page="], ["sort=console&limit=x&page=0", "sort=console"]]) {
        const [a, b] = [await list(first), await list(second)];
        assert.equal(a.limit, 48, first);
        assert.equal(a.page, 1, first);
        assert.deepEqual(a, b, `${first} and ${second}`);
    }
    // Spaces and case do not change a filter.
    const plain = await list("console=switch2&tested=only&sort=release");
    assert.deepEqual(await list("sort=release&tested=%20ONLY&console=Switch2%20"), plain);
    assert.ok(plain.games.length > 0 && plain.games.every((g) => g.console === "switch2"));
    assert.equal((await get("/api/games?page=1e300")).status, 200);
});

test("search accepts a full game name of any length and treats symbols as text", async () => {
    const name = "The Legend of Zelda: Tears of the Kingdom - Nintendo Switch 2 Edition";
    const res = await get(`/api/games?q=${encodeURIComponent(name)}`);
    assert.equal(res.status, 200);
    assert.equal((await get(`/api/games?q=${"x".repeat(5000)}`)).status, 200);
    assert.ok((await (await get("/api/games?q=mario%20kart")).json()).total > 0);
    assert.equal((await (await get("/api/games?q=mario%25kart")).json()).total, 0);
});

test("search ignores accents and curly apostrophes", async () => {
    const list = async (q) => (await get(`/api/games?q=${encodeURIComponent(q)}`)).json();
    const plain = await list("pokemon");
    assert.ok(plain.games.some((g) => g.name.includes("Pokémon")));
    for (const q of ["pokémon", "POKÉMON", "poke\u0301mon"]) assert.deepEqual(await list(q), plain, q);
    assert.deepEqual((await list("shin'en")).games, (await list("shin’en")).games);
    assert.ok((await list("shin'en")).total > 0);
    for (const q of [FOLD_NAME, "schrodinger's sno lodz strasse", "SCHRÖDINGER’S SNØ ŁÓDŹ"]) {
        assert.deepEqual((await list(q)).games.map((g) => g.title_id), [FOLD_ID], q);
    }
    // Marks that change the letter in other scripts still count.
    assert.equal((await list("ガイア")).total, 1);
    assert.equal((await list("カイア")).total, 0);
});

test("read endpoints send cache, CORS and ETag headers and support 304 and HEAD", async () => {
    for (const p of ["/api/stats", "/api/games", `/api/games/${XSS_ID}`, "/llms.txt", "/llms-full.txt", "/openapi.json"]) {
        const res = await get(p);
        assert.equal(res.headers.get("cache-control"), "public, max-age=300, s-maxage=900", p);
        assert.equal(res.headers.get("access-control-allow-origin"), "*", p);
        assertSecurityHeaders(res);
        const etag = res.headers.get("etag");
        assert.ok(etag, p);
        const again = await get(p, { headers: { "If-None-Match": etag } });
        assert.equal(again.status, 304, p);
        const hit = await get(p);
        assert.equal(hit.headers.get("cache-control"), "public, max-age=300, s-maxage=900", `${p} from cache`);
        assert.equal(hit.headers.get("x-stored-cache-control"), null, p);
        assert.equal((await again.text()).length, 0);
        const head = await get(p, { method: "HEAD" });
        assert.equal(head.status, 200, p);
        assert.equal(head.headers.get("etag"), etag, p);
    }
});

test("writes stay uncached and closed to other origins", async () => {
    const post = await get("/api/reports", { method: "POST", body: "{}" });
    assert.equal(post.status, 400);
    assert.equal(post.headers.get("cache-control"), "no-store");
    assert.equal(post.headers.get("access-control-allow-origin"), null);
    const preflight = await get("/api/reports", {
        method: "OPTIONS",
        headers: { Origin: "https://evil.example", "Access-Control-Request-Method": "POST" },
    });
    assert.equal(preflight.headers.get("access-control-allow-origin"), null);
    const read = await get("/api/stats", { method: "OPTIONS" });
    assert.equal(read.status, 204);
    assert.equal(read.headers.get("access-control-allow-methods"), "GET, HEAD, OPTIONS");
    assert.equal((await get("/api/dumps/recent")).headers.get("access-control-allow-origin"), null);
});

test("stats separate project lab runs from community reports", () => {
    assert.equal(stats.community_reports, 1); // the fixture
    assert.equal(stats.lab_reports + stats.community_reports, stats.total_reports);
    assert.equal(
        Object.values(stats.statuses).reduce((a, b) => a + b, 0),
        stats.total_games
    );
});

test("a new report shows up at once when the client bypasses the cache", async () => {
    await get("/api/stats"); // warm
    const res = await get("/api/reports", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            title_id: XSS_ID, title_name: "Fixture", console: "switch1", status: "menus",
            emulator_version: "0.4.0", os: "Linux", gpu_model: "RX 7800 XT",
        }),
    });
    assert.equal(res.status, 201);
    const fresh = await (await get("/api/stats", { headers: { "Cache-Control": "no-cache" } })).json();
    assert.equal(fresh.total_reports, stats.total_reports + 1);
    // The same person reporting again never adds up to a rating.
    assert.match(await text(`/game/${XSS_ID}`), /No rating yet\./);
    assert.equal(fresh.tested_games, stats.tested_games);
});

test("three separate reporters give an untested title a community rating, never Perfect", async () => {
    const id = "nsuid-70020000000002";
    const report = (ip, status, title_id = id) =>
        get("/api/reports", {
            method: "POST",
            headers: { "Content-Type": "application/json", "CF-Connecting-IP": ip, "X-Forwarded-For": ip },
            body: JSON.stringify({
                title_id, title_name: "Fixture", console: "switch1", status,
                emulator_version: "0.4.0", os: "Linux", gpu_model: "RX 7800 XT",
            }),
        });
    const current = async (title) => (await (await get(`/api/games/${title}`)).json()).game;
    for (const ip of ["198.51.100.1", "198.51.100.1", "198.51.100.2"]) {
        assert.equal((await report(ip, "perfect")).status, 201);
        assert.equal((await current(id)).status, "untested");
    }
    assert.equal((await report("198.51.100.3", "perfect")).status, 201);
    assert.equal((await current(id)).status, "playable");
    assert.match(await text(`/game/${id}`), /Playable \(community-reported\)/);

    // A tier set by project testing is never moved by reports.
    const hades = "0100535012974000";
    for (const ip of ["198.51.100.1", "198.51.100.2", "198.51.100.3"]) {
        assert.equal((await report(ip, "nothing", hades)).status, 201);
    }
    assert.equal((await current(hades)).status, "playable");
});

test("static files carry security headers, and the IndexNow key file matches the configured key", async () => {
    for (const p of ["/styles.css", "/app.js", "/page.js", "/branding/social-preview.jpg"]) {
        const res = await get(p);
        assert.equal(res.status, 200, p);
        assertSecurityHeaders(res);
    }
    const cfg = JSON.parse(fs.readFileSync(path.join(rootDir, "wrangler.jsonc"), "utf8"));
    const key = cfg.vars.INDEXNOW_KEY;
    assert.match(key, /^[0-9a-f]{32}$/);
    assert.equal((await text(`/${key}.txt`)).trim(), key);
});

test("the IndexNow script sends live sitemap pages for one host only", async () => {
    const read = (url) => text(new URL(url).pathname);
    const urls = await collectUrls(ORIGIN, { read });
    assert.ok(urls.includes(`${ORIGIN}/`));
    assert.ok(urls.includes(`${ORIGIN}/game/0400c3f00006e000`));
    assert.ok(urls.every((u) => u.startsWith(ORIGIN)), "image hosts must not be submitted");
    assert.ok(urls.length < stats.total_games, "untested catalog pages need --all");

    const all = await collectUrls(ORIGIN, { all: true, read });
    const batches = buildBatches(ORIGIN, readKey(), [...all, ...all]);
    assert.ok(batches.length > 1 && batches.every((b) => b.urlList.length <= 10_000));
    assert.equal(batches[0].keyLocation, `${ORIGIN}/${readKey()}.txt`);
    assert.throws(() => buildBatches(ORIGIN, readKey(), ["https://example.com/"]), /not on/);
});

test("compatibility RSS 2.0 feed is valid XML, excludes spam titles, and /rss.xml redirects", async () => {
    const res = await get("/feed.xml");
    assert.equal(res.status, 200);
    assert.match(res.headers.get("content-type"), /^application\/rss\+xml/);
    assert.equal(res.headers.get("access-control-allow-origin"), "*");
    assertSecurityHeaders(res);
    const xml = await res.text();
    assertWellFormedXml(xml);
    assert.ok(xml.includes(`<atom:link href="${ORIGIN}/feed.xml" rel="self" type="application/rss+xml" />`));
    assert.ok(xml.includes("<item>"));
    assert.ok(!xml.includes(COMMUNITY_ID), "non-catalog community-only entries must stay out of public RSS");

    const alias = await get("/rss.xml");
    assert.equal(alias.status, 301);
    assert.equal(alias.headers.get("location"), `${ORIGIN}/feed.xml`);
});
