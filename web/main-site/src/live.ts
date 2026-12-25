// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup
// Reads counts, tiers and measurements from the compatibility portal over a service binding.

import { isCatalogTitle } from "../../compat-portal/src/data.ts";
import type { PortalStats } from "../../compat-portal/src/data.ts";
import type { GameRow } from "../../compat-portal/src/index.ts";
import { ORIGIN as COMPAT_ORIGIN } from "../../compat-portal/src/site.ts";
import { CAPTURES } from "./facts.ts";

export interface LiveData {
    stats: PortalStats;
    /** Every tested Switch 2 catalog title, by name. Never a hand-picked subset. */
    switch2: GameRow[];
    /** Rows for the gallery, keyed by Title ID. */
    captures: Map<string, GameRow>;
}

async function getJson<T>(compat: Fetcher, path: string): Promise<T> {
    const res = await compat.fetch(`${COMPAT_ORIGIN}${path}`);
    if (!res.ok) {
        throw new Error(`${path} returned ${res.status}`);
    }
    return res.json<T>();
}

/** Null when the portal cannot be read. Callers then leave numbers out instead of showing old ones. */
export async function loadLive(compat: Fetcher): Promise<LiveData | null> {
    try {
        const [stats, list, ...details] = await Promise.all([
            getJson<PortalStats>(compat, "/api/stats"),
            getJson<{ total: number; games: GameRow[] }>(
                compat,
                "/api/games?tested=only&console=switch2&sort=name&limit=100"
            ),
            ...CAPTURES.map((c) => getJson<{ game: GameRow }>(compat, `/api/games/${c.titleId}`)),
        ]);
        return {
            stats,
            switch2: list.games.filter(isCatalogTitle),
            captures: new Map(details.map((d) => [d.game.title_id, d.game])),
        };
    } catch (err) {
        console.error(
            JSON.stringify({ event: "live_data_error", message: err instanceof Error ? err.message : String(err) })
        );
        return null;
    }
}
