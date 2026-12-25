// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup
// Submits live sitemap URLs to IndexNow (Bing, Yandex, Seznam, Naver and other participants).
//
//   npm run indexnow                                     core, tested and Switch 2 pages
//   npm run indexnow -- --all                            every URL in the sitemap index
//   npm run indexnow -- --origin https://switchemu.dev   another host that serves the same key file
//   npm run indexnow -- https://compat.switchemu.dev/game/0400c3f00006e000
//   Add --dry-run to print what would be sent.

import fs from "node:fs";
import { pathToFileURL } from "node:url";
import { parseArgs } from "node:util";

const ENDPOINT = "https://api.indexnow.org/indexnow";
const BATCH_SIZE = 10_000;
const DEFAULT_ORIGIN = "https://compat.switchemu.dev";
/** Untested catalog pages rarely change, so they are only sent with --all. */
const CATALOG_SHARD = /\/catalog-\d+\.xml$/;

export function readKey() {
    const config = fs.readFileSync(new URL("../wrangler.jsonc", import.meta.url), "utf8");
    const key = /"INDEXNOW_KEY":\s*"([0-9a-f]{32})"/.exec(config)?.[1];
    if (!key) {
        throw new Error("INDEXNOW_KEY is missing from wrangler.jsonc");
    }
    return key;
}

const unescapeXml = (s) =>
    s
        .replaceAll("&lt;", "<")
        .replaceAll("&gt;", ">")
        .replaceAll("&quot;", '"')
        .replaceAll("&#39;", "'")
        .replaceAll("&amp;", "&");

async function getText(url) {
    const res = await fetch(url);
    if (!res.ok) {
        throw new Error(`GET ${url} returned ${res.status}`);
    }
    return res.text();
}

/** Page URLs from a sitemap or sitemap index. Image locations are skipped. */
export async function collectUrls(origin, { all = false, read = getText } = {}) {
    const urls = new Set();
    const visit = async (sitemap) => {
        const xml = await read(sitemap);
        const locs = [...xml.matchAll(/<loc>([^<]+)<\/loc>/g)].map((m) => unescapeXml(m[1].trim()));
        if (!xml.includes("<sitemapindex")) {
            locs.forEach((u) => urls.add(u));
            return;
        }
        for (const child of locs) {
            if (all || !CATALOG_SHARD.test(child)) {
                await visit(child);
            }
        }
    };
    await visit(`${origin}/sitemap.xml`);
    return [...urls];
}

export function buildBatches(origin, key, urls) {
    const { host } = new URL(origin);
    const foreign = urls.find((u) => new URL(u).host !== host);
    if (foreign) {
        throw new Error(`${foreign} is not on ${host}`);
    }
    const batches = [];
    for (let i = 0; i < urls.length; i += BATCH_SIZE) {
        batches.push({ host, key, keyLocation: `${origin}/${key}.txt`, urlList: urls.slice(i, i + BATCH_SIZE) });
    }
    return batches;
}

async function main() {
    const { values, positionals } = parseArgs({
        allowPositionals: true,
        options: {
            all: { type: "boolean", default: false },
            "dry-run": { type: "boolean", default: false },
            origin: { type: "string", default: DEFAULT_ORIGIN },
        },
    });
    const origin = new URL(values.origin).origin;
    const key = readKey();
    const urls = positionals.length ? positionals : await collectUrls(origin, { all: values.all });
    const batches = buildBatches(origin, key, urls);
    console.log(`${urls.length} URLs in ${batches.length} request(s) for ${origin}`);
    if (values["dry-run"]) {
        console.log(urls.slice(0, 10).join("\n"));
        return;
    }
    // Engines fetch this file to check ownership, so stop early when it is not live.
    if ((await getText(`${origin}/${key}.txt`)).trim() !== key) {
        throw new Error(`${origin}/${key}.txt does not contain the key`);
    }
    for (const body of batches) {
        const res = await fetch(ENDPOINT, {
            method: "POST",
            headers: { "Content-Type": "application/json; charset=utf-8" },
            body: JSON.stringify(body),
        });
        // 200 = accepted, 202 = accepted while the key is still being checked.
        console.log(`IndexNow answered ${res.status} for ${body.urlList.length} URLs`);
        if (!res.ok) {
            throw new Error(await res.text());
        }
    }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
    await main();
}
