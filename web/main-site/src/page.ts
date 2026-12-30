// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup
// Renders the landing page, 404 page, robots.txt, sitemap.xml and llms.txt.

import { evidenceSentence, fpsPhrase, measuredFps, resolutionLabel, tierLabel } from "../../compat-portal/src/data.ts";
import type { GameRow } from "../../compat-portal/src/index.ts";
import {
    escapeHtml as h,
    escapeMd as m,
    escapeXml as x,
    fmtInt,
    jsonLdScript,
    toIso,
} from "../../compat-portal/src/lib/text.ts";
import { organizationNode, softwareNode } from "../../compat-portal/src/pages.ts";
import {
    consoleShort,
    gameMdUrl,
    gameUrl,
    LEGAL_NOTE,
    LINEAGE,
    ORIGIN as COMPAT,
    STAR_ICON,
    TIERS,
} from "../../compat-portal/src/site.ts";
import {
    CAPTURES,
    DESCRIPTION,
    FEATURES,
    LINKS,
    REQUIREMENTS,
    SITE_ORIGIN,
    SOCIAL_IMAGE,
    TITLE,
} from "./facts.ts";
import type { LiveData } from "./live.ts";
import rawStyles from "./styles.css";
const styles = rawStyles.replace(/\r\n?/g, "\n");

const NOT_NINTENDO =
    "SwitchEmu is not affiliated with or endorsed by Nintendo. Nintendo Switch is a trademark of Nintendo. Game names and images belong to their owners.";
const HERO_SIZES = "(max-width: 860px) calc(100vw - 2.5rem), 610px";
const srcset = (name: string, ext: string, widths: number[]): string =>
    widths.map((w) => `/img/${name}-${w}.${ext} ${w}w`).join(", ");

interface Page {
    html: string;
    csp: string;
}

interface Faq {
    q: string;
    a: string;
}

function buildFaq(live: LiveData | null): Faq[] {
    const s2 = live
        ? ` ${fmtInt(live.stats.tested_consoles.switch2 ?? 0)} of the ${fmtInt(live.stats.consoles.switch2 ?? 0)} Switch 2 titles in the compatibility database have been tested so far, and ${fmtInt(live.stats.by_console.switch2?.playable ?? 0)} of those are rated Playable. The rest are untested.`
        : "";
    return [
        {
            q: "Can SwitchEmu run Nintendo Switch 2 games?",
            a: `Yes, some of them.${s2} Playable means live gameplay works. It does not mean full speed, so check the measured frame rate for the game you want.`,
        },
        {
            q: "Is SwitchEmu the same as Ryujinx?",
            a: `No. SwitchEmu (repository name ryujinx-rust) is a separate project, and the Ryujinx team does not run or support it. ${LINEAGE}`,
        },
        {
            q: "Is it free?",
            a: "Yes. The source code and the builds are free under the MIT license. No account is needed.",
        },
        {
            q: "Where do I get keys, firmware, and games?",
            a: "From your own console. SwitchEmu contains no Nintendo code, firmware, keys, or games, and the project does not link to places that offer them. Rules on copying software you own differ between countries, so check the law where you live.",
        },
        {
            q: "What is the difference between Stable and Nightly builds?",
            a: "Stable releases are tagged versions cut after major compatibility and performance milestones. Nightly builds are rolling pre-releases built automatically from main (and tracked on the nightly branch) after CI passes, so you can try recent improvements before the next stable release.",
        },
        {
            q: "Does it run on macOS, Android, or Steam Deck?",
            a: "Stable releases target 64-bit Windows and Linux PCs, and experimental macOS builds (Apple Silicon and Intel, using MoltenVK) are published on the Nightly channel. There are no Android builds. Steam Deck runs x86_64 Linux, but the project has not published test results for it.",
        },
        {
            q: "How do I report a game that works or breaks?",
            a: "Submit a test report on the compatibility site or from inside the emulator. No account is needed, and user names, file paths, and keys are removed from logs before upload.",
        },
    ];
}

async function sha256(text: string): Promise<string> {
    const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
    return btoa(String.fromCharCode(...new Uint8Array(digest)));
}

/** The one stylesheet is inlined for a fast first paint and allowed by hash, not by 'unsafe-inline'. */
async function contentSecurityPolicy(): Promise<string> {
    return [
        "default-src 'none'",
        "img-src 'self' data:",
        `style-src 'sha256-${await sha256(styles)}'`,
        // Cloudflare Web Analytics, injected by the zone. It reports to /cdn-cgi/rum on this host.
        "script-src https://static.cloudflareinsights.com",
        "connect-src 'self'",
        `form-action ${COMPAT}`,
        "frame-ancestors 'none'",
        "base-uri 'none'",
    ].join("; ");
}

const HEADER = `<a class="skip" href="#main">Skip to content</a>
<header class="wrap top">
    <a class="brand" href="/"><img src="/img/logo-96.webp" alt="" width="40" height="40" />SwitchEmu</a>
    <nav aria-label="Main">
        <a href="${COMPAT}/">Compatibility</a>
        <a href="${LINKS.releases}">Download</a>
        <a href="${LINKS.nightly}">Nightly</a>
        <a href="${LINKS.wiki}">Wiki</a>
        <a href="${LINKS.discord}">Discord</a>
        <a class="star" href="${LINKS.github}">${STAR_ICON}Star on GitHub</a>
    </nav>
</header>`;

const FOOTER = `<footer><div class="wrap">
    <p>${h(LEGAL_NOTE)}</p>
    <p>${h(NOT_NINTENDO)}</p>
    <p>MIT license. For AI agents: <a href="/llms.txt">llms.txt</a> and the <a href="${COMPAT}/openapi.json">compatibility API</a>.</p>
</div></footer>`;

function statusLine(live: LiveData | null): string {
    if (!live) {
        return `<p>Look a game up before you set anything up.</p>`;
    }
    const s = live.stats;
    return `<p><strong>${fmtInt(s.tested_games)} of ${fmtInt(s.total_games)}</strong> cataloged games have been tested: ${fmtInt(s.tested_consoles.switch1 ?? 0)} for Switch and ${fmtInt(s.tested_consoles.switch2 ?? 0)} for Switch 2. ${fmtInt(s.statuses.playable ?? 0)} are rated Playable and ${fmtInt(s.statuses.perfect ?? 0)} Perfect. ${h(evidenceSentence(s))} Everything else is listed as untested.</p>`;
}

function switch2Section(live: LiveData | null): string {
    if (!live || live.switch2.length === 0) {
        return "";
    }
    const rows = live.switch2
        .map((g) => {
            const fps = measuredFps(g);
            return `<tr><th scope="row"><a href="${h(gameUrl(g.title_id))}">${h(g.name)}</a></th><td class="tier">${h(tierLabel(g))}</td><td class="num">${fps ? `${fps.fps} FPS` : "Not measured"}</td><td class="num">${g.verified_resolution && fps ? h(resolutionLabel(g.verified_resolution)) : "-"}</td></tr>`;
        })
        .join("\n");
    return `<section aria-labelledby="switch2"><div class="wrap">
    <h2 id="switch2">Switch 2 games tested so far</h2>
    <p class="muted">Average frame rates from the project's own runs with the frame limit off. Many of these games run well below full speed at this resolution. Each game's page names the graphics card, the scene, and the known issues.</p>
    <div class="table"><table>
        <thead><tr><th scope="col">Game</th><th scope="col">Tier</th><th scope="col" class="num">Average</th><th scope="col" class="num">Resolution</th></tr></thead>
        <tbody>${rows}</tbody>
    </table></div>
    <p class="note"><a href="${COMPAT}/games/tested">All tested Switch and Switch 2 games</a></p>
</div></section>`;
}

function gallery(live: LiveData | null): string {
    const items = CAPTURES.map((c) => {
        const g = live?.captures.get(c.titleId);
        const caption = g
            ? `<a href="${h(gameUrl(c.titleId))}">${h(g.name)}</a><span>${h([consoleShort(g.console), tierLabel(g), fpsPhrase(g)].filter(Boolean).join(", "))}</span>`
            : `<a href="${h(gameUrl(c.titleId))}">Compatibility details</a>`;
        return `<figure><picture><source type="image/avif" srcset="/img/${c.file}-720.avif" /><img src="/img/${c.file}-720.webp" alt="${h(c.alt)}" width="720" height="405" loading="lazy" decoding="async" /></picture><figcaption>${caption}</figcaption></figure>`;
    });
    return `<div class="gallery">${items.join("\n")}</div>`;
}

function structuredData(live: LiveData | null, faq: Faq[]): unknown {
    const software = softwareNode(live?.stats.portal_version ?? "");
    if (!live) {
        delete software.softwareVersion;
    }
    return {
        "@context": "https://schema.org",
        "@graph": [
            {
                "@type": "WebSite",
                "@id": `${SITE_ORIGIN}/#website`,
                name: "SwitchEmu",
                alternateName: "ryujinx-rust",
                url: `${SITE_ORIGIN}/`,
                inLanguage: "en",
                publisher: { "@id": `${SITE_ORIGIN}/#organization` },
            },
            {
                "@type": "WebPage",
                "@id": `${SITE_ORIGIN}/#page`,
                url: `${SITE_ORIGIN}/`,
                name: TITLE,
                description: DESCRIPTION,
                inLanguage: "en",
                isPartOf: { "@id": `${SITE_ORIGIN}/#website` },
                about: { "@id": `${SITE_ORIGIN}/#software` },
                primaryImageOfPage: SOCIAL_IMAGE.url,
            },
            { ...software, image: SOCIAL_IMAGE.url, screenshot: `${SITE_ORIGIN}/img/big-picture-1280.webp` },
            { ...organizationNode(), logo: `${SITE_ORIGIN}/logo.png` },
            {
                "@type": "FAQPage",
                "@id": `${SITE_ORIGIN}/#faq`,
                mainEntity: faq.map((f) => ({
                    "@type": "Question",
                    name: f.q,
                    acceptedAnswer: { "@type": "Answer", text: f.a },
                })),
            },
        ],
    };
}

export async function renderHome(live: LiveData | null): Promise<Page> {
    const faq = buildFaq(live);
    const version = live ? `Version ${h(live.stats.portal_version)}. ` : "";
    const html = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>${h(TITLE)}</title>
<meta name="description" content="${h(DESCRIPTION)}" />
<meta name="robots" content="index, follow, max-image-preview:large, max-snippet:-1" />
<link rel="canonical" href="${SITE_ORIGIN}/" />
<link rel="preload" as="image" type="image/avif" imagesrcset="${srcset("big-picture", "avif", [640, 960, 1280])}" imagesizes="${HERO_SIZES}" fetchpriority="high" />
<meta name="theme-color" content="#0b0e14" />
<meta property="og:site_name" content="SwitchEmu" />
<meta property="og:type" content="website" />
<meta property="og:title" content="${h(TITLE)}" />
<meta property="og:description" content="${h(DESCRIPTION)}" />
<meta property="og:url" content="${SITE_ORIGIN}/" />
<meta property="og:image" content="${SOCIAL_IMAGE.url}" />
<meta property="og:image:width" content="${SOCIAL_IMAGE.width}" />
<meta property="og:image:height" content="${SOCIAL_IMAGE.height}" />
<meta property="og:image:alt" content="${h(SOCIAL_IMAGE.alt)}" />
<meta name="twitter:card" content="summary_large_image" />
<meta name="twitter:title" content="${h(TITLE)}" />
<meta name="twitter:description" content="${h(DESCRIPTION)}" />
<meta name="twitter:image" content="${SOCIAL_IMAGE.url}" />
<link rel="icon" type="image/png" href="/favicon.png" />
<link rel="alternate" type="text/markdown" href="${SITE_ORIGIN}/llms.txt" title="llms.txt" />
<style>${styles}</style>
${jsonLdScript(structuredData(live, faq))}
</head>
<body>
${HEADER}
<main id="main">
<div class="wrap hero">
    <div class="hero-copy">
        <h1>An open-source Nintendo Switch and Switch 2 emulator</h1>
        <p>SwitchEmu is written in Rust and runs games dumped from your own console on Windows and Linux PCs. It is a young project: speed varies a lot from game to game, and every test result is public.</p>
        <div class="actions">
            <a class="btn btn-red" href="${LINKS.releases}/latest">Download SwitchEmu</a>
            <a class="btn btn-line" href="${LINKS.nightly}">Nightly builds</a>
            <a class="btn btn-line" href="${LINKS.gettingStarted}">Setup guide</a>
        </div>
        <p class="small">${version}Windows, Linux, and experimental macOS (Nightly). Free under the MIT license.</p>
    </div>
    <figure class="shot">
        <picture>
            <source type="image/avif" srcset="${srcset("big-picture", "avif", [640, 960, 1280])}" sizes="${HERO_SIZES}" />
            <img src="/img/big-picture-960.webp" srcset="${srcset("big-picture", "webp", [640, 960, 1280])}" sizes="${HERO_SIZES}" alt="SwitchEmu's Big Picture mode showing a row of games with large box art and controller button hints" width="1280" height="819" fetchpriority="high" />
        </picture>
        <figcaption class="muted small">Big Picture mode, for a controller and a TV</figcaption>
    </figure>
</div>

<div class="lookup"><div class="wrap">
    <form action="${COMPAT}/" method="get" role="search">
        <label for="q">Does your game run?</label>
        <div class="field"><input id="q" name="q" type="search" placeholder="Game name or Title ID" required /><button class="btn btn-cyan" type="submit">Check</button></div>
    </form>
    ${statusLine(live)}
</div></div>

<section aria-labelledby="features"><div class="wrap">
    <h2 id="features">What it does</h2>
    <dl class="features">${FEATURES.map((f) => `<div><dt>${h(f.title)}</dt><dd>${h(f.text)}</dd></div>`).join("\n")}</dl>
    ${gallery(live)}
</div></section>

${switch2Section(live)}

<section aria-labelledby="start"><div class="wrap start">
    <div>
        <h2 id="start">Set it up</h2>
        <ol class="steps">
            <li><h3>Download a build</h3><p>Get the latest stable archive from <a href="${LINKS.releases}/latest">GitHub Releases</a>, try rolling <a href="${LINKS.nightly}">Nightly builds</a> built from <code>main</code> (<a href="${LINKS.nightlyBranch}">nightly branch</a>), or use the <a href="${LINKS.forgejoReleases}">Forgejo mirror</a>.</p></li>
            <li><h3>Add your keys and firmware</h3><p>Dump them from your own console, then install both under Settings, System.</p></li>
            <li><h3>Point it at your games</h3><p>Choose Add Folder in the library and select the folder with your dumped titles.</p></li>
            <li><h3>Tune it for your PC</h3><p>Start at 1080p and raise the resolution from there. The <a href="${LINKS.tuning}">graphics guide</a> explains each setting.</p></li>
        </ol>
    </div>
    <div>
        <h2 id="requirements">System requirements</h2>
        <div class="table"><table>
            <thead><tr><td></td><th scope="col">Minimum</th><th scope="col">Recommended</th></tr></thead>
            <tbody>${REQUIREMENTS.map(([k, min, rec]) => `<tr><th scope="row">${h(k)}</th><td>${h(min)}</td><td>${h(rec)}</td></tr>`).join("\n")}</tbody>
        </table></div>
        <p class="note small muted">Check that a download is genuine:</p>
        <pre tabindex="0" aria-label="Verification commands"><code>sha256sum -c SHA256SUMS.txt
gh attestation verify ryujinx-rust-windows-x86_64.zip --owner RandyNorthrup</code></pre>
    </div>
</div></section>

<section aria-labelledby="faq"><div class="wrap">
    <h2 id="faq">Questions</h2>
    <div class="faq">${faq.map((f) => `<div><h3>${h(f.q)}</h3><p>${h(f.a)}</p></div>`).join("\n")}</div>
</div></section>

<section aria-labelledby="project"><div class="wrap">
    <h2 id="project">Follow the project</h2>
    <ul class="links">
        <li><a href="${COMPAT}/">Compatibility database</a><span>Search the catalog, read test reports, submit your own</span></li>
        <li><a href="${LINKS.github}">Source code on GitHub</a><span>Issues, discussions, and releases</span></li>
        <li><a href="${LINKS.forgejo}">Forgejo mirror</a><span>A self-hosted copy of the repository and wiki</span></li>
        <li><a href="${LINKS.wiki}">Wiki</a><span>Setup, <a href="${LINKS.controls}">controls</a>, and <a href="${LINKS.troubleshooting}">troubleshooting</a></span></li>
        <li><a href="${LINKS.discord}">Discord</a><span>Setup help and testing</span></li>
        <li><a href="${LINKS.security}">Security policy</a><span>Private reporting, plus the <a href="${LINKS.openssf}">OpenSSF Best Practices</a> entry</span></li>
    </ul>
</div></section>
</main>
${FOOTER}
</body>
</html>`;
    return { html, csp: await contentSecurityPolicy() };
}

export async function renderNotFound(): Promise<Page> {
    const html = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Page not found | SwitchEmu</title>
<meta name="robots" content="noindex, follow" />
<link rel="icon" type="image/png" href="/favicon.png" />
<style>${styles}</style>
</head>
<body>
${HEADER}
<main id="main"><section><div class="wrap">
    <h1>Page not found</h1>
    <p class="note">There is nothing at this address. Try the <a href="/">home page</a>, the <a href="${COMPAT}/">compatibility database</a>, or the <a href="${LINKS.wiki}">wiki</a>.</p>
</div></section></main>
${FOOTER}
</body>
</html>`;
    return { html, csp: await contentSecurityPolicy() };
}

export function renderRobots(): string {
    return `# SwitchEmu project site
# Summary for AI agents: ${SITE_ORIGIN}/llms.txt

# Search and AI retrieval crawlers are welcome.
User-agent: *
Allow: /

Sitemap: ${SITE_ORIGIN}/sitemap.xml
`;
}

export function renderSitemap(live: LiveData | null): string {
    const updated = live ? toIso(live.stats.updated_at) : undefined;
    const images = [
        `${SITE_ORIGIN}/img/big-picture-1280.webp`,
        ...CAPTURES.map((c) => `${SITE_ORIGIN}/img/${c.file}-720.webp`),
    ];
    return `<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" xmlns:image="http://www.google.com/schemas/sitemap-image/1.1">
  <url>
    <loc>${SITE_ORIGIN}/</loc>${updated ? `\n    <lastmod>${x(updated)}</lastmod>` : ""}
${images.map((i) => `    <image:image><image:loc>${x(i)}</image:loc></image:image>`).join("\n")}
  </url>
</urlset>
`;
}

export function renderLlms(live: LiveData | null): string {
    const s = live?.stats;
    const status =
        live && s
            ? `## Current status

- Version: SwitchEmu ${m(s.portal_version)}
- Tested titles: ${fmtInt(s.tested_games)} of ${fmtInt(s.total_games)} in the catalog (Switch 2: ${fmtInt(s.tested_consoles.switch2 ?? 0)} of ${fmtInt(s.consoles.switch2 ?? 0)}; Switch 1: ${fmtInt(s.tested_consoles.switch1 ?? 0)} of ${fmtInt(s.consoles.switch1 ?? 0)})
- Tiers: ${(["perfect", "playable", "ingame", "menus", "boots", "nothing", "untested"] as const).map((t) => `${TIERS[t].label} ${fmtInt(s.statuses[t] ?? 0)}`).join(", ")}
- Database last updated: ${toIso(s.updated_at) ?? "unknown"}

"Playable" is not the same as full speed. Quote the measured FPS and resolution with the tier.

## Tested Switch 2 titles

${live.switch2.map((g: GameRow) => `- [${m(g.name)}](${gameMdUrl(g.title_id)}): ${m(tierLabel(g))}, ${m(fpsPhrase(g) ?? "no FPS measured")}`).join("\n")}

`
            : `## Current status

Live counts are unavailable right now. Read them from ${COMPAT}/api/stats.

`;
    return `# SwitchEmu

> SwitchEmu (repository name: ryujinx-rust) is a free, MIT-licensed emulator for Nintendo Switch and Nintendo Switch 2 software. It is written in Rust and runs on 64-bit Windows and Linux PCs.

- ${m(LINEAGE)}
- Not affiliated with Nintendo or the Ryujinx team
- ${m(LEGAL_NOTE)}
- Experimental macOS (MoltenVK) builds are published on the rolling Nightly pre-release channel; there are no Android builds

${status}## System requirements

${REQUIREMENTS.map(([k, min, rec]) => `- ${m(k)}: ${m(min)} (recommended: ${m(rec)})`).join("\n")}

## Compatibility data

- [Compatibility summary for agents](${COMPAT}/llms.txt): tiers, measured titles, and API links
- [Every tested title](${COMPAT}/llms-full.txt): full table, tier definitions, and CLI flags
- [OpenAPI description](${COMPAT}/openapi.json): search and read any title as JSON

## Project

- [Stable downloads](${LINKS.releases}/latest): tagged Windows and Linux x86_64 releases with checksums and attestations
- [Nightly pre-releases](${LINKS.nightly}): automated rolling builds synced from main (nightly branch) for Windows, Linux, and experimental macOS (MoltenVK)
- [Setup guide](${LINKS.gettingStarted}): keys, firmware, and first launch
- [Wiki](${LINKS.wiki}): controls, graphics settings, and troubleshooting
- [GitHub repository](${LINKS.github}): source code and issues
- [Forgejo mirror](${LINKS.forgejo}): self-hosted copy
- [Discord](${LINKS.discord}): community support
- [Security policy](${LINKS.security}): private vulnerability reporting
`;
}
