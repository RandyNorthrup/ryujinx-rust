// SPDX-License-Identifier: MIT
// Unit tests for the escaping and HTTP helpers.

import assert from "node:assert/strict";
import test from "node:test";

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
