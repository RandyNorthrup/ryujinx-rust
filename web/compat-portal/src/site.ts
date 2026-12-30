// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup
// Canonical URLs, tier definitions and fixed project facts shared by every discovery surface.
// Anything that can change with testing (counts, tiers, FPS) must come from D1, never from here.

export const HOST = "compat.switchemu.dev";
export const ORIGIN = `https://${HOST}`;

/** Star icon for the "Star on GitHub" links. Same shape as in public/index.html. */
export const STAR_ICON =
    '<svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true"><path fill="currentColor" d="M8 1l2.2 4.5 4.9.7-3.6 3.5.9 4.9L8 12.3l-4.4 2.3.9-4.9L.9 6.2l4.9-.7z"/></svg>';

export const LINKS = {
    site: "https://switchemu.dev/",
    github: "https://github.com/RandyNorthrup/ryujinx-rust",
    releases: "https://github.com/RandyNorthrup/ryujinx-rust/releases",
    nightly: "https://github.com/RandyNorthrup/ryujinx-rust/releases/tag/nightly",
    nightlyBranch: "https://github.com/RandyNorthrup/ryujinx-rust/tree/nightly",
    issues: "https://github.com/RandyNorthrup/ryujinx-rust/issues/new/choose",
    wiki: "https://github.com/RandyNorthrup/ryujinx-rust/wiki",
    forgejo: "https://git.switchemu.dev/RandyNorthrup/ryujinx-rust",
    discord: "https://discord.gg/UJwzDaa5aY",
    openssf: "https://www.bestpractices.dev/projects/18269",
    license: "https://github.com/RandyNorthrup/ryujinx-rust/blob/main/LICENSE",
} as const;

export const SOCIAL_IMAGE = {
    url: `${ORIGIN}/branding/social-preview.jpg`,
    width: 1280,
    height: 640,
    alt: "SwitchEmu logo: Rust Nintendo Switch emulator with Vulkan and an AArch64 JIT",
} as const;

export interface Tier {
    label: string;
    desc: string;
}

export const TIER_ORDER = ["perfect", "playable", "ingame", "menus", "boots", "nothing", "untested"] as const;
export type TierKey = (typeof TIER_ORDER)[number];

export const TIERS: Record<TierKey, Tier> = {
    perfect: {
        label: "Perfect",
        desc: "Strictly reserved for games verified 100% start-to-finish with zero issues.",
    },
    playable: {
        label: "Playable",
        desc: "Playable in live gameplay; may have minor glitches, performance dips, or untested late-game areas.",
    },
    ingame: {
        label: "In-Game",
        desc: "Enters live gameplay but exhibits notable visual, audio, or progression bugs.",
    },
    menus: {
        label: "Menus",
        desc: "Reaches title screen, menus, or loading screens without entering playable gameplay yet.",
    },
    boots: {
        label: "Boots",
        desc: "Displays boot logos or crashes/hangs shortly after launch.",
    },
    nothing: {
        label: "Nothing",
        desc: "Black screen or fails to boot.",
    },
    untested: {
        label: "Untested",
        desc: "In the official library, not yet tested on SwitchEmu.",
    },
};

export function tierOf(status: string): Tier {
    return TIERS[status as TierKey] ?? { label: status, desc: "" };
}

export function consoleShort(key: string): string {
    return key === "switch2" ? "Switch 2" : "Switch 1";
}

export function consoleLong(key: string): string {
    return key === "switch2" ? "Nintendo Switch 2" : "Nintendo Switch";
}

/** "Hades (Switch 1)". Skips the suffix when the official name already ends with it. */
export function nameWithConsole(name: string, key: string): string {
    const suffix = `(${consoleShort(key)})`;
    return name.toLowerCase().endsWith(suffix.toLowerCase()) ? name : `${name} ${suffix}`;
}

/** Where the code comes from. Matches LICENSE, FAITHFULNESS_AUDIT.md, and the notes in the source files. */
export const LINEAGE =
    "The Switch 1 core is a Rust port of Ryujinx, the MIT-licensed emulator written in C#, which was also the reference for testing and debugging. Switch 2 support, native 4K mode, Big Picture mode, and the cheat engine are clean-room work added on top: they were not ported from Ryujinx. The Switch 2 GPU code follows public NVIDIA documentation and the MIT-licensed Mesa drivers.";

export const LEGAL_NOTE =
    "SwitchEmu ships no Nintendo code, firmware, keys, or games. You need keys, firmware, and titles dumped from your own console.";

/** Discovery links advertised on every HTML, Markdown and API response. */
export const DISCOVERY_LINK = [
    `<${ORIGIN}/llms.txt>; rel="describedby"; type="text/markdown"`,
    `<${ORIGIN}/openapi.json>; rel="service-desc"; type="application/openapi+json"`,
].join(", ");

export const gameUrl = (titleId: string): string => `${ORIGIN}/game/${titleId}`;
export const gameMdUrl = (titleId: string): string => `${ORIGIN}/game/${titleId}.md`;
export const gameApiUrl = (titleId: string): string => `${ORIGIN}/api/games/${titleId}`;

export function absoluteUrl(url: string): string {
    return url.startsWith("/") ? `${ORIGIN}${url}` : url;
}
