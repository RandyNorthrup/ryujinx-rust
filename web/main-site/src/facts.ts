// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup
// Fixed project facts and copy. Counts, tiers, FPS and the version come from live.ts, never from here.

import { LINKS as COMPAT_LINKS, ORIGIN as COMPAT_ORIGIN } from "../../compat-portal/src/site.ts";

export const SITE_ORIGIN = "https://switchemu.dev";

export const LINKS = {
    ...COMPAT_LINKS,
    nightly: `${COMPAT_LINKS.releases}?q=nightly&expanded=true`,
    compat: `${COMPAT_ORIGIN}/`,
    gettingStarted: `${COMPAT_LINKS.wiki}/Getting-Started`,
    controls: `${COMPAT_LINKS.wiki}/User-Guide-and-Controls`,
    tuning: `${COMPAT_LINKS.wiki}/Graphics-and-Performance-Tuning`,
    troubleshooting: `${COMPAT_LINKS.wiki}/Troubleshooting-and-FAQ`,
    security: `${COMPAT_LINKS.github}/blob/main/SECURITY.md`,
    contributing: `${COMPAT_LINKS.github}/blob/main/CONTRIBUTING.md`,
    forgejoReleases: `${COMPAT_LINKS.forgejo}/releases`,
    rssStable: `${SITE_ORIGIN}/feed.xml`,
    rssNightly: `${SITE_ORIGIN}/nightly.xml`,
    rssAll: `${SITE_ORIGIN}/releases.xml`,
    rssCompat: `${COMPAT_ORIGIN}/feed.xml`,
} as const;

export const DISCOVERY_LINK = [
    `<${SITE_ORIGIN}/llms.txt>; rel="describedby"; type="text/markdown"`,
    `<${COMPAT_ORIGIN}/openapi.json>; rel="service-desc"; type="application/openapi+json"`,
    `<${SITE_ORIGIN}/feed.xml>; rel="alternate"; type="application/rss+xml"`,
].join(", ");

export const TITLE = "SwitchEmu: Open-Source Nintendo Switch & Switch 2 Emulator";
export const DESCRIPTION =
    "SwitchEmu is a free, MIT-licensed Nintendo Switch and Switch 2 emulator written in Rust for Windows, Linux, and macOS (MoltenVK). Download stable or nightly builds, check your games, and read the setup guide.";

export const SOCIAL_IMAGE = {
    url: `${SITE_ORIGIN}/social-preview.jpg`,
    width: 1280,
    height: 640,
    alt: "SwitchEmu logo: Rust Nintendo Switch emulator",
} as const;

export interface Capture {
    titleId: string;
    file: string;
    alt: string;
}

/** Screenshots taken in SwitchEmu. Names, tiers and speeds are read live by Title ID. */
export const CAPTURES: Capture[] = [
    {
        titleId: "040041e0212ae000",
        file: "s2-fast-fusion",
        alt: "Fast Fusion race in SwitchEmu, with a hover car on a city track",
    },
    {
        titleId: "01007ef00011e000",
        file: "game-botw",
        alt: "The Legend of Zelda: Breath of the Wild in SwitchEmu, with Link in a pine forest",
    },
    {
        titleId: "040015100b514001",
        file: "s2-wonder",
        alt: "Super Mario Bros. Wonder in SwitchEmu, showing a bright flower field level",
    },
    {
        titleId: "0400e88025b1a000",
        file: "s2-starfox",
        alt: "Star Fox in SwitchEmu, with an Arwing flying over a neon grid",
    },
];

export const FEATURES: { title: string; text: string }[] = [
    {
        title: "Switch and Switch 2 software",
        text: "Loads NSP, XCI, NSZ, and NRO files for Switch, and NUP packages for Switch 2. Updates, DLC, and mods are supported.",
    },
    {
        title: "Vulkan and OpenGL",
        text: "The Vulkan renderer uses graphics pipeline libraries where the driver has them, which reduces shader stutter. OpenGL 4.6 is available as an alternative.",
    },
    {
        title: "Two interfaces",
        text: "A desktop library for mouse and keyboard, and a Big Picture mode built for a controller and a TV. Press F11 in the library to switch.",
    },
    {
        title: "Bring your saves",
        text: "Import saves, keys, and firmware from an existing Eden, Yuzu, Citron, or Sudachi install.",
    },
    {
        title: "Reports without your personal data",
        text: "Crash dumps and test reports have user names, file paths, and keys removed before they leave your PC. Nothing is sent unless you choose to.",
    },
    {
        title: "Builds you can verify",
        text: "Every release has SHA-256 checksums, an SPDX software bill of materials, and GitHub build attestations.",
    },
];

export const REQUIREMENTS: [string, string, string][] = [
    ["System", "Windows 10/11 (64-bit), Linux x86_64 (glibc 2.31+), or macOS 13+ (MoltenVK)", "Windows 11, Ubuntu 24.04, or macOS 15 (Apple Silicon / Intel)"],
    ["CPU", "x86_64 or arm64 (macOS) with 4 threads", "8 threads or more (AVX2 on x86_64)"],
    ["GPU", "Vulkan 1.2 (MoltenVK on macOS) or OpenGL 4.6", "Vulkan 1.3 with VK_EXT_graphics_pipeline_library"],
    ["Memory", "8 GB", "16 GB, especially for Switch 2 titles"],
];
