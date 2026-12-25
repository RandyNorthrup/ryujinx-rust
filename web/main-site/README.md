# SwitchEmu Main Site

Landing page for [switchemu.dev](https://switchemu.dev), deployed as the Cloudflare Worker `switchemu-main-site`.

- **No client JavaScript.** The Worker renders one HTML page with an inlined, hash-allowed stylesheet (`src/styles.css`).
- **No copied numbers.** Counts, tiers, FPS, and the version come from the compatibility portal through the `COMPAT` service binding (`src/live.ts`). When the portal cannot be read, the page leaves those parts out and is not cached.
- **Fixed copy** (features, requirements, links) lives in `src/facts.ts`.
- **Shared code**: HTTP, escaping, and wording helpers are imported from `../compat-portal/src`.

| Route | Content |
|---|---|
| `/` | Landing page, or Markdown with `Accept: text/markdown` |
| `/llms.txt`, `/robots.txt`, `/sitemap.xml` | Agent and crawler files |
| `/download`, `/github`, `/wiki`, `/discord`, `/compat` | Short links |
| `www.switchemu.dev/*` | 301 to `https://switchemu.dev` |

## Development

```bash
npm install
(cd ../compat-portal && npm install && npm run db:migrate:local)
npm run dev        # runs this Worker and the portal together
npm run typecheck
npm test           # needs no Cloudflare access
npm run deploy
```

Images in `public/img` are generated from `assets/screenshots` as AVIF and WebP. The IndexNow key file in `public/` matches the portal's `INDEXNOW_KEY`; submit this host with `npm run indexnow -- --origin https://switchemu.dev` in `../compat-portal`.
