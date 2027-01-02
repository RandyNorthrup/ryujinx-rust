// SPDX-License-Identifier: MIT
// Runs the landing page Worker together with the real portal Worker and a temporary D1 database.

import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import { registerHooks } from "node:module";
import path from "node:path";
import test, { after, before } from "node:test";
import { fileURLToPath } from "node:url";

import { COMMUNITY_ID, startWorker } from "../../compat-portal/tests/helpers.mjs";

// Wrangler bundles the stylesheet as text. Do the same here so the renderer can be tested directly.
registerHooks({
    load(url, context, next) {
        if (!url.endsWith(".css")) return next(url, context);
        const source = `export default ${JSON.stringify(fs.readFileSync(new URL(url), "utf8"))};`;
        return { format: "module", shortCircuit: true, source };
    },
});
const { renderHome } = await import("../src/page.ts");

const dir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const ORIGIN = "https://switchemu.dev";
const CONFIG = ["-c", "wrangler.jsonc", "--upstream-protocol", "https"];
/** Pinned, because wrangler otherwise infers the origin from either of the two configs. */
const APEX = ["--local-upstream", "switchemu.dev"];
let site;
let html;

const get = (p, init = {}) => fetch(`${site.base}${p}`, { redirect: "manual", ...init });
const text = async (p, init) => (await get(p, init)).text();
const graph = (page) => JSON.parse(/<script type="application\/ld\+json">([\s\S]*?)<\/script>/.exec(page)[1])["@graph"];

before(async () => {
    site = await startWorker({
        dir,
        args: [...CONFIG, ...APEX, "-c", "../compat-portal/wrangler.jsonc"],
        ready: "/robots.txt",
    });
    html = await text("/");
}, { timeout: 180_000 });
after(() => site?.stop());

test("home page has unique metadata, one h1 and valid structured data", () => {
    assert.equal(html.match(/<h1[ >]/g).length, 1);
    assert.match(html, /<title>SwitchEmu: Open-Source Nintendo Switch &amp; Switch 2 Emulator<\/title>/);
    assert.ok(html.includes(`<link rel="canonical" href="${ORIGIN}/" />`));
    for (const p of ["og:title", "og:description", "og:image", "og:url"]) {
        assert.ok(html.includes(`property="${p}"`), p);
    }
    const nodes = graph(html);
    assert.deepEqual(
        nodes.map((n) => n["@type"]).sort(),
        ["FAQPage", "Organization", "SoftwareApplication", "WebPage", "WebSite"]
    );
    // Every FAQ answer in the markup must also be visible on the page.
    const visible = html.replace(/<script[\s\S]*?<\/script>/g, "").replaceAll("&#39;", "'");
    for (const f of nodes.find((n) => n["@type"] === "FAQPage").mainEntity) {
        assert.ok(visible.includes(f.acceptedAnswer.text), f.name);
    }
    assert.match(html, /<a class="star" href="https:\/\/github\.com\/RandyNorthrup\/switchemu"><svg .*?<\/svg>Star on GitHub<\/a>/);
    const app = nodes.find((n) => n["@type"] === "SoftwareApplication");
    assert.ok(!("aggregateRating" in app), "no invented ratings");
});

test("numbers on the page come from the portal", async () => {
    // The fixtures add 5,102 rows, so these totals can only come from the database.
    assert.match(html, /<strong>120 of 5,222<\/strong> cataloged games have been tested/);
    assert.match(html, /119 are rated Playable and 1 Perfect/);
    assert.equal(html.match(/<th scope="row"><a href="https:\/\/compat\.switchemu\.dev\/game\//g).length, 17);
    assert.match(html, /Mario Kart World<\/a><\/th><td class="tier">Playable<\/td><td class="num">21\.43 FPS/);
    assert.ok(html.includes('href="https://github.com/RandyNorthrup/switchemu/releases?q=nightly&expanded=true"'));
    assert.ok(!html.includes(COMMUNITY_ID));

    const sources = ["src/page.ts", "src/facts.ts"].map((f) => fs.readFileSync(path.join(dir, f), "utf8")).join("\n");
    assert.doesNotMatch(sources, /\d+(\.\d+)? FPS|25,?394|\b119\b|\b17 ?\/ ?17\b/, "counts and FPS must not be hardcoded");
});

test("CSP allows the inline stylesheet by hash and no inline script", async () => {
    // Rendered directly: wrangler dev rewrites known origins in response headers.
    const { html: page, csp } = await renderHome(null);
    const style = /<style>([\s\S]*?)<\/style>/.exec(page)[1];
    const hash = createHash("sha256").update(style).digest("base64");
    assert.ok(csp.includes(`style-src 'sha256-${hash}'`), csp);
    assert.ok(!csp.includes("unsafe-inline"));
    assert.ok(csp.includes("form-action https://compat.switchemu.dev"), csp);
    assert.doesNotMatch(html, / style="/, "style attributes would be blocked");
    const res = await get("/");
    assert.ok(res.headers.get("content-security-policy").includes(`'sha256-${hash}'`));
    assert.equal(res.headers.get("x-frame-options"), "DENY");
    assert.equal(res.headers.get("x-content-type-options"), "nosniff");
    assert.match(res.headers.get("permissions-policy"), /camera=\(\)/);
});

test("every local image exists, and has a size and alt text", async () => {
    const imgs = [...html.matchAll(/<img [^>]+>/g)].map((x) => x[0]);
    assert.ok(imgs.length >= 6);
    for (const tag of imgs) {
        assert.match(tag, / width="\d+" height="\d+"/, tag);
        assert.match(tag, / alt="/, tag);
    }
    const files = new Set([...html.matchAll(/\/img\/[\w.-]+/g)].map((x) => x[0]));
    for (const f of [...files, "/logo.png", "/favicon.png", "/social-preview.jpg"]) {
        const res = await get(f);
        assert.equal(res.status, 200, f);
        assert.match(res.headers.get("content-type"), /^image\//, f);
        assert.equal(res.headers.get("x-content-type-options"), "nosniff", f);
    }
});

test("robots, sitemap, llms.txt and the IndexNow key are served", async () => {
    const robots = await get("/robots.txt");
    assert.match(robots.headers.get("content-type"), /^text\/plain/);
    assert.ok((await robots.text()).includes(`Sitemap: ${ORIGIN}/sitemap.xml`));

    const sitemap = await get("/sitemap.xml");
    assert.match(sitemap.headers.get("content-type"), /^application\/xml/);
    assert.ok((await sitemap.text()).includes(`<loc>${ORIGIN}/</loc>`));

    const llms = await get("/llms.txt");
    assert.match(llms.headers.get("content-type"), /^text\/markdown/);
    const body = await llms.text();
    assert.match(body, /^# SwitchEmu\n\n> /);
    assert.match(body, /Tested titles: 120 of 5,222/);
    assert.equal(await text("/", { headers: { Accept: "text/markdown" } }), body);

    const portalConfig = fs.readFileSync(path.join(dir, "../compat-portal/wrangler.jsonc"), "utf8");
    const key = /"INDEXNOW_KEY":\s*"([0-9a-f]{32})"/.exec(portalConfig)[1];
    assert.equal((await text(`/${key}.txt`)).trim(), key);
});

test("unknown paths are 404, shortcuts redirect, and writes are refused", async () => {
    const missing = await get("/no-such-page");
    assert.equal(missing.status, 404);
    assert.equal(missing.headers.get("x-robots-tag"), "noindex");
    const discord = await get("/discord");
    assert.equal(discord.status, 302);
    assert.equal(discord.headers.get("location"), "https://discord.gg/UJwzDaa5aY");
    const nightly = await get("/nightly");
    assert.equal(nightly.status, 302);
    assert.equal(
        nightly.headers.get("location"),
        "https://github.com/RandyNorthrup/switchemu/releases?q=nightly&expanded=true",
    );
    assert.equal((await get("/", { method: "POST" })).status, 405);
    const etag = (await get("/")).headers.get("etag");
    assert.equal((await get("/", { headers: { "If-None-Match": etag } })).status, 304);
});

test("www redirects to the apex, and the page never shows stale numbers without the portal", async () => {
    // This variant redirects every page, so a static file tells us when it is ready.
    const www = await startWorker({
        dir,
        args: [...CONFIG, "--local-upstream", "www.switchemu.dev"],
        ready: "/favicon.png",
        seed: false,
    });
    try {
        const res = await fetch(`${www.base}/x?y=1`, { redirect: "manual" });
        assert.equal(res.headers.get("location"), `${ORIGIN}/x?y=1`);
    } finally {
        await www.stop();
    }
    // No portal config is passed here, so the service binding has nothing to connect to.
    const alone = await startWorker({ dir, args: [...CONFIG, ...APEX], ready: "/robots.txt", seed: false });
    try {
        const res = await fetch(`${alone.base}/`);
        assert.equal(res.status, 200);
        assert.equal(res.headers.get("cache-control"), "no-store");
        const page = await res.text();
        assert.doesNotMatch(page, /FPS<|cataloged games have been tested|softwareVersion/);
        assert.match(page, /An open-source Nintendo Switch and Switch 2 emulator/);
    } finally {
        await alone.stop();
    }
});
