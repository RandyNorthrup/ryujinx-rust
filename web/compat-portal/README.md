# SwitchEmu Compatibility Database & Community Report Portal

Full-stack Switch 1 & Switch 2 compatibility database and zero-account community report portal for **SwitchEmu (`ryujinx-rust`)**, deployed on Cloudflare Workers + D1 (`https://compat.switchemu.dev`).

## Architecture

- **Runtime**: Cloudflare Worker (`src/index.ts`) with static SPA assets (`public/`) and D1 SQLite database (`migrations/`).
- **Rendering**: the Worker renders the homepage, game pages, and browse lists as complete HTML from D1; `public/app.js` adds filtering, dialogs, and report submission on top.
- **Observability**: Workers Logs + Traces enabled (`observability.enabled = true`, `observability.traces.enabled = true`) with structured JSON telemetry.
- **Privacy & Security**:
  - Zero user accounts required; no raw IP addresses stored (rate-limiting uses a salted SHA-256 hash).
  - Client-side **and** server-side log sanitization strips local home paths (`C:\Users\<user>`, `/home/<user>`, `/Users/<user>`), `prod.keys` assignments, and 32+ hex secrets while preserving 16-hex Title IDs.
  - Uploaded report log excerpts automatically expire after **90 days** and uploaded diagnostic/crash dumps (`POST /api/dumps`, `256 KiB` cap) automatically expire after **30 days** via the daily `scheduled()` Worker cron trigger.
  - Strict CSP, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, and `Permissions-Policy` headers on every response.
  - 64 KiB JSON body cap for `/api/reports`, 256 KiB cap for `/api/dumps`, and 12 submissions/hour/IP sliding-window rate limit.
- **Catalog & Downloads**:
  - Hosts the full Switch 1 & Switch 2 catalog (live counts: [`/api/stats`](https://compat.switchemu.dev/api/stats)) with official box art, honest Lichii-style status tiers (`Playable`, `In-Game`, `Menus`, `Boots`, `Nothing`, `Untested`, `Perfect`), and the official MIT clean-room Switch 1 & Switch 2 Cheat Archive (`/downloads/switchemu-cheats-archive.zip`).

## Search Engine and AI Agent Surface

Every number on these pages comes from D1 at request time. Never hardcode counts, tiers, or FPS in templates.

| Route | Content | Source |
|---|---|---|
| `/` | Homepage with first page of titles, FAQ, and JSON-LD | `src/pages.ts`, `public/index.html` |
| `/game/{title_id}` | One title as HTML; Markdown with `.md` or `Accept: text/markdown` | `src/pages.ts` |
| `/games/tested`, `/games/switch2`, `/games/switch1` | Paginated browse lists | `src/pages.ts` |
| `/robots.txt`, `/sitemap.xml`, `/sitemaps/*.xml` | Crawl rules, sitemap index, and shards (5,000 URLs or fewer per catalog shard) | `src/feeds.ts` |
| `/llms.txt`, `/llms-full.txt` | Project and compatibility summary for AI agents | `src/feeds.ts` |
| `/openapi.json`, `/.well-known/api-catalog` | OpenAPI 3.1 description of the public API | `src/feeds.ts` |

- **Honesty rules** live in `src/data.ts`: one report never rates a title (`communityTier()` needs three separate reporters, takes the middle rating, and never awards `Perfect`), community tiers are labeled "community-reported", project ratings with no frame rate or screenshot are labeled "initial check only", results under half of the console's refresh target carry a caveat, and titles without official catalog metadata are `noindex` and left out of sitemaps.
- **Caching**: pages and read endpoints send `max-age=300, s-maxage=900` and use the Workers Cache API, keyed per deployment. A request with `Cache-Control: no-cache` skips that cache.
- **IndexNow**: the Worker pings participating search engines when a catalog title gets a report and once a day for changed tested titles. After a content change, run `npm run indexnow` (add `-- --dry-run` to preview or `-- --all` for the whole catalog).

## Deep-Link Integration with SwitchEmu Desktop & Big Picture Mode

SwitchEmu's Desktop GUI (`Content` tab) and Switch 2–inspired Big Picture Mode (`Game Options -> Submit Compatibility Report`) open:

```text
https://compat.switchemu.dev/?submit=1&title_id=<16hex>&title_name=<name>&console=<switch1|switch2>&...
```

The portal automatically opens the submission modal pre-populated with the game and hardware metadata so users can review, attach an optional locally-sanitized log, and publish in one click.

## Local Development

```bash
npm install
npm run db:migrate:local
npm run dev
```

## Production Deployment

`npm test` starts the real Worker with a temporary local D1 database, so it needs no Cloudflare access.

```bash
npm run typecheck
npm test
npm run db:migrate:remote
npm run deploy
```

Corrections to rows that a migration already inserted live in `scripts/data-fixes/`. Each file explains what was wrong and how to apply it. A database built from the migrations alone needs them too.
