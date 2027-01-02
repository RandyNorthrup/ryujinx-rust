// SPDX-License-Identifier: MIT
// Unit tests for the escaping and HTTP helpers.

import assert from "node:assert/strict";
import test from "node:test";

import { COMMUNITY_QUORUM, communityTier } from "../src/data.ts";
import {
    buildDumpWebhookPayload,
    buildReportWebhookPayload,
    isValidDiscordWebhook,
    notifyDiscordDump,
    notifyDiscordReport,
} from "../src/discord.ts";
import { renderCompatRss } from "../src/feeds.ts";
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

test("Discord webhook helpers validate URLs, suppress mentions, and build rich payloads", async () => {
    assert.equal(isValidDiscordWebhook(undefined), false);
    assert.equal(isValidDiscordWebhook("https://evil.example/api/webhooks/1/abc"), false);
    const fakeHook = "https://discord.com/api/webhooks/123456789012345678/test-token-value-123456";
    assert.equal(isValidDiscordWebhook(fakeHook), true);

    const reportPayload = buildReportWebhookPayload({
        id: "00000000-0000-4000-8000-000000000001",
        titleId: "0400c3f00006e000",
        titleName: "Mario Kart World",
        console: "switch2",
        status: "playable",
        emulatorVersion: "0.6.0",
        gameVersion: "1.0.0",
        os: "Windows",
        gpuModel: "RTX 4070",
        graphicsBackend: "Vulkan",
        docked: true,
        resolutionScale: 2,
        vsyncMode: "Switch",
        avgFps: 59.4,
        notes: "Smooth 4K race @everyone",
        hasLog: true,
    });
    assert.deepEqual(reportPayload.allowed_mentions, { parse: [] });
    assert.equal(reportPayload.username, "SwitchEmu Compatibility");
    assert.equal(reportPayload.embeds[0].url, "https://compat.switchemu.dev/game/0400c3f00006e000");

    const dumpPayload = buildDumpWebhookPayload({
        dumpId: "DUMP-20270102-ABCDEF",
        kind: "crash_dump",
        emulatorVersion: "0.6.0",
        console: "switch2",
        titleId: "0400c3f00006e000",
        titleName: "Mario Kart World",
        os: "Linux",
        cpuArch: "x86_64",
        gpuModel: "RX 7800 XT",
        graphicsBackend: "Vulkan",
        summary: "Crash entering knockout tour",
        hasPanic: true,
        hasLog: true,
        viewUrl: "https://compat.switchemu.dev/?dump=DUMP-20270102-ABCDEF",
        expiresAt: "2027-02-01 00:00:00",
    });
    assert.deepEqual(dumpPayload.allowed_mentions, { parse: [] });
    assert.equal(dumpPayload.username, "SwitchEmu Diagnostics");
    assert.ok(JSON.stringify(dumpPayload).includes("template=crash_dump.yml"));

    // Long multi-byte non-ASCII titles must keep the Actions field strictly within Discord's 1,024-char limit.
    const longCjkDump = buildDumpWebhookPayload({
        dumpId: "DUMP-20270102-ABCDEF",
        kind: "crash_dump",
        emulatorVersion: "0.6.0",
        console: "switch2",
        titleId: "0400c3f00006e000",
        titleName: "ゼルダの伝説ティアーズオブザキングダム".repeat(6).slice(0, 120),
        os: "Windows",
        cpuArch: "x86_64",
        gpuModel: "RTX 4070",
        graphicsBackend: "Vulkan",
        summary: "Test",
        hasPanic: true,
        hasLog: true,
        viewUrl: "https://compat.switchemu.dev/?dump=DUMP-20270102-ABCDEF",
        expiresAt: "2027-02-01 00:00:00",
    });
    const actionsField = longCjkDump.embeds[0].fields.find((f) => f.name === "Actions");
    assert.ok(actionsField.value.length <= 1024, `Actions field exceeded 1024 chars: ${actionsField.value.length}`);
    assert.ok(actionsField.value.includes("[Inspect Dump](https://compat.switchemu.dev/?dump=DUMP-20270102-ABCDEF)"));
    assert.ok(actionsField.value.includes("[Compat DB](https://compat.switchemu.dev/)"));

    const calls = [];
    const mockFetch = async (url, init) => {
        calls.push({ url, init });
        return new Response(null, { status: 204 });
    };
    await notifyDiscordReport({ DISCORD_COMPAT_WEBHOOK_URL: undefined }, {
        id: "1", titleId: "0400c3f00006e000", titleName: "Test", console: "switch2", status: "playable",
        emulatorVersion: "0.6.0", gameVersion: "1.0.0", os: "Linux", gpuModel: "GPU", graphicsBackend: "Vulkan",
        docked: true, resolutionScale: 1, vsyncMode: "Switch", avgFps: null, notes: "", hasLog: false,
    }, mockFetch);
    assert.equal(calls.length, 0);

    await notifyDiscordDump({ DISCORD_CRASH_DUMPS_WEBHOOK_URL: fakeHook }, {
        dumpId: "DUMP-20270102-ABCDEF", kind: "bug_report", emulatorVersion: "0.6.0", console: "switch1",
        titleId: "", titleName: "", os: "Windows", cpuArch: "x86_64", gpuModel: "GPU", graphicsBackend: "Vulkan",
        summary: "Test", hasPanic: false, hasLog: false, viewUrl: "https://compat.switchemu.dev/?dump=DUMP-20270102-ABCDEF",
        expiresAt: "2027-02-01 00:00:00",
    }, mockFetch);
    assert.equal(calls.length, 1);
    assert.equal(calls[0].url, fakeHook);
    assert.equal(calls[0].init.headers["User-Agent"], "SwitchEmu-Compat-Portal/1.0");
});

test("renderCompatRss produces valid XML with escaped titles and links", () => {
    const xml = renderCompatRss([
        {
            title_id: "0400c3f00006e000",
            nsuid: "70010000000001",
            name: "Mario & Luigi <Test>",
            publisher: "Nintendo",
            console: "switch2",
            format: "NUP (S2)",
            status: "playable",
            display_version: "1.0.0",
            switch_hw_target_hz: 60,
            verified_fps_switch: 60,
            verified_fps_unbounded: 65.2,
            verified_p50_ms: null,
            verified_p99_ms: null,
            verified_low1_fps: null,
            verified_jitter_ms: null,
            verified_peak_ram_mb: null,
            verified_resolution: "3840x2160",
            verified_scene: "Live 3D",
            screenshot_url: null,
            box_art_url: null,
            banner_url: null,
            release_date: "2025-06-05",
            genres: "Racing",
            notes: "",
            known_issues: "",
            verified_version: "0.6.0",
            tested: 1,
            updated_at: "2027-01-02 18:00:00",
        },
    ]);
    assert.ok(xml.startsWith('<?xml version="1.0" encoding="UTF-8"?>'));
    assert.ok(xml.includes("<rss version=\"2.0\" xmlns:atom=\"http://www.w3.org/2005/Atom\">"));
    assert.ok(xml.includes("Mario &amp; Luigi &lt;Test&gt; (Switch 2) — Playable"));
    assert.ok(xml.includes("<guid isPermaLink=\"true\">https://compat.switchemu.dev/game/0400c3f00006e000</guid>"));
    assert.ok(xml.includes("<pubDate>Sat, 02 Jan 2027 18:00:00 GMT</pubDate>"));
});
