# SwitchEmu Compatibility Database & Community Report Portal

Full-stack Switch 1 & Switch 2 compatibility database and zero-account community report portal for **SwitchEmu (`ryujinx-rust`)**, deployed on Cloudflare Workers + D1 (`https://compat.switchemu.dev`).

## Architecture

- **Runtime**: Cloudflare Worker (`src/index.ts`) with static SPA assets (`public/`) and D1 SQLite database (`migrations/`).
- **Observability**: Workers Logs + Traces enabled (`observability.enabled = true`, `observability.traces.enabled = true`) with structured JSON telemetry.
- **Privacy & Security**:
  - Zero user accounts required; no raw IP addresses stored (rate-limiting uses a salted SHA-256 hash).
  - Client-side **and** server-side log sanitization strips local home paths (`C:\Users\<user>`, `/home/<user>`, `/Users/<user>`), `prod.keys` assignments, and 32+ hex secrets while preserving 16-hex Title IDs.
  - Uploaded log excerpts automatically expire after **90 days** via the daily `scheduled()` Worker cron trigger.
  - Strict CSP, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, and `Permissions-Policy` headers on every response.
  - 64 KiB JSON request body cap and 12 reports/hour/IP sliding-window rate limit.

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

```bash
npm run typecheck
npm run db:migrate:remote
npm run deploy
```
