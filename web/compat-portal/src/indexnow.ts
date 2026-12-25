// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup
// IndexNow: tells Bing, Yandex, Seznam, Naver and other participating engines about changed pages.
// The key is public by design; it only proves control of the host through /<key>.txt.

import type { AppEnv } from "./index.ts";
import { HOST, ORIGIN } from "./site.ts";

const ENDPOINT = "https://api.indexnow.org/indexnow";
const MAX_URLS = 10_000;

/** Best effort: a failed ping is logged and never affects the caller. */
export async function pingIndexNow(env: AppEnv, urls: string[]): Promise<void> {
    const key = env.INDEXNOW_KEY;
    if (!key || urls.length === 0) {
        return;
    }
    try {
        const res = await fetch(ENDPOINT, {
            method: "POST",
            headers: { "Content-Type": "application/json; charset=utf-8" },
            body: JSON.stringify({
                host: HOST,
                key,
                keyLocation: `${ORIGIN}/${key}.txt`,
                urlList: urls.slice(0, MAX_URLS),
            }),
        });
        console.log(JSON.stringify({ event: "indexnow_ping", status: res.status, urls: urls.length }));
    } catch (err) {
        console.error(
            JSON.stringify({
                event: "indexnow_error",
                urls: urls.length,
                message: err instanceof Error ? err.message : String(err),
            })
        );
    }
}
