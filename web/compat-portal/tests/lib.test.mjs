// SPDX-License-Identifier: MIT
// Unit tests for the escaping and HTTP helpers.

import assert from "node:assert/strict";
import test from "node:test";

import { COMMUNITY_QUORUM, communityTier } from "../src/data.ts";
import { etagMatches, prefersMarkdown, restoreCached } from "../src/lib/http.ts";
import { clip, escapeMd, escapeXml, jsonLdScript, toIso } from "../src/lib/text.ts";

test("jsonLdScript cannot be closed early and round-trips its value", () => {
    const value = { name: "</script><!-- <script>\u2028 & \"q\"" };
    const html = jsonLdScript(value);
    const inner = html.slice('<script type="application/ld+json">'.length, -"</script>".length);
    assert.doesNotMatch(inner, /[<>&\u2028]/);
    assert.deepEqual(JSON.parse(inner), value);
});

test("escapeXml drops characters XML 1.0 forbids", () => {
    assert.equal(escapeXml("a\u0000\u0008b & <c>"), "ab &amp; &lt;c&gt;");
});

test("escapeMd keeps values on one line and disarms links, tables and HTML", () => {
    assert.equal(escapeMd("a\n# b | [x](y) <i>"), "a \\# b \\| \\[x\\](y) &lt;i&gt;");
});

test("clip never splits a surrogate pair and marks truncation", () => {
    assert.equal(clip("short", 10), "short");
    const out = clip("😀".repeat(20), 10);
    assert.equal(Array.from(out).length, 10);
    assert.ok(out.endsWith("…"));
    assert.doesNotMatch(out, /[\ud800-\udbff](?![\udc00-\udfff])/);
});

test("toIso converts D1 timestamps and rejects junk", () => {
    assert.equal(toIso("2026-12-24 09:23:16"), "2026-12-24T09:23:16Z");
    assert.equal(toIso("2026-12-24"), "2026-12-24T00:00:00Z");
    for (const bad of ["", null, undefined, "yesterday", "2026-99-99"]) assert.equal(toIso(bad), null);
});

test("prefersMarkdown honors q values and never surprises browsers", () => {
    assert.equal(prefersMarkdown("text/markdown"), true);
    assert.equal(prefersMarkdown("text/markdown, text/html, */*"), true);
    assert.equal(prefersMarkdown("text/html, text/markdown;q=0.5"), false);
    assert.equal(prefersMarkdown("text/markdown;q=0"), false);
    assert.equal(prefersMarkdown("text/html,application/xhtml+xml,*/*;q=0.8"), false);
    assert.equal(prefersMarkdown("*/*"), false);
    assert.equal(prefersMarkdown(null), false);
});

test("etagMatches handles lists, weak tags and wildcards", () => {
    assert.equal(etagMatches('"a", W/"b"', 'W/"b"'), true);
    assert.equal(etagMatches('"b"', 'W/"b"'), true);
    assert.equal(etagMatches("*", '"x"'), true);
    assert.equal(etagMatches('"c"', '"b"'), false);
    assert.equal(etagMatches(null, '"b"'), false);
});

test("restoreCached undoes the zone's browser TTL override and hides the helper header", () => {
    const hit = new Response("x", {
        headers: {
            "Cache-Control": "public, max-age=14400, s-maxage=900",
            "X-Stored-Cache-Control": "public, max-age=300, s-maxage=900",
        },
    });
    const res = restoreCached(hit);
    assert.equal(res.headers.get("cache-control"), "public, max-age=300, s-maxage=900");
    assert.equal(res.headers.get("x-stored-cache-control"), null);
});

test("communityTier needs a quorum, takes the middle rating and ignores repeats and lab runs", () => {
    const uuid = (n) => `00000000-0000-4000-8000-${String(n).padStart(12, "0")}`;
    const reports = (...rows) => rows.map(([who, status], i) => ({ id: uuid(i), status, reporter_hash: who }));
    assert.equal(COMMUNITY_QUORUM, 3);
    assert.equal(communityTier(reports(["a", "playable"], ["b", "playable"])), null);
    assert.equal(communityTier(reports(["a", "playable"], ["a", "playable"], ["a", "playable"])), null);
    assert.equal(communityTier(reports(["a", "perfect"], ["b", "menus"], ["c", "ingame"])), "ingame");
    assert.equal(communityTier(reports(["a", "perfect"], ["b", "perfect"], ["c", "nothing"])), "playable");
    // Only the latest report from each person counts.
    assert.equal(communityTier(reports(["a", "nothing"], ["b", "playable"], ["c", "boots"], ["a", "playable"])), "playable");
    // An even number of reporters rounds down.
    assert.equal(communityTier(reports(["a", "boots"], ["b", "menus"], ["c", "ingame"], ["d", "playable"])), "menus");
    const lab = [{ id: "v040-lab", status: "playable", reporter_hash: "lab" }];
    assert.equal(communityTier([...lab, ...reports(["a", "playable"], ["b", "playable"])]), null);
});
