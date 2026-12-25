# Project Governance

This document defines how **SwitchEmu (`ryujinx-rust`)** is governed, how technical decisions are made, the roles and responsibilities of participants, and how long-term repository continuity is protected.

## Governance Model

**SwitchEmu (`ryujinx-rust`)** follows a transparent, maintainer-led open-source governance model hosted publicly on GitHub (`https://github.com/RandyNorthrup/ryujinx-rust`). All roadmap planning, architecture discussions, bug triage, code changes, and release notes are conducted in public via GitHub Issues, Discussions, and Pull Requests (except private security vulnerability disclosures handled under [SECURITY.md](SECURITY.md)).

## Roles and Responsibilities

### Lead Maintainer (`@RandyNorthrup`)
- Holds administrative and merge authority for the repository, releases, CI/CD configuration, and security advisories.
- Sets overall technical direction and ensures strict adherence to quality, faithfulness, performance, and security gates.
- Reviews and merges pull requests, coordinates releases, and enforces the [Code of Conduct](CODE_OF_CONDUCT.md).

### Security Responder
- Currently fulfilled by the Lead Maintainer (`@RandyNorthrup`).
- Monitors GitHub Private Vulnerability Reporting advisories, Dependabot alerts, CodeQL alerts, and OpenSSF Scorecard findings.
- Triages incoming reports within 72 hours, coordinates fixes, publishes advisories/CVEs, and credits reporters per [SECURITY.md](SECURITY.md).

### Contributors
- Anyone who reports bugs, proposes improvements, updates documentation, writes tests, or submits pull requests.
- Follow the standards in [CONTRIBUTING.md](CONTRIBUTING.md), including DCO sign-off and mandatory test coverage.
- Consistent, high-quality contributors may be invited to become Triagers or Co-Maintainers with scoped write permissions.

## Decision-Making Process

- **Routine fixes and improvements**: Reviewed and merged via Pull Requests once all automated CI, CodeQL, formatting, documentation, and test checks pass.
- **Architectural or breaking changes**: Discussed publicly via a GitHub Issue or Discussion before implementation, with clear rationale recorded in [`PLANNING.md`](PLANNING.md) and [`CHANGELOG.md`](CHANGELOG.md).
- **Release cadence**: Tagged using [Semantic Versioning 2.0.0](https://semver.org/) (`vMAJOR.MINOR.PATCH`) with documented release notes, SHA-256 checksums, SBOMs, and build provenance attestations.

## Access, Infrastructure & Credential Continuity Plan

To prevent single-point-of-failure lockout or hosting loss if the Lead Maintainer becomes unavailable or a hosting provider shuts down:

- **Credential continuity**: A trusted designated successor has been provided secure emergency access to the maintainer's repository, hosting, domain, and release credentials (protected under strong authentication and offline backup procedures).
- **Multi-provider repository redundancy**:
  - **Primary**: GitHub (`https://github.com/RandyNorthrup/ryujinx-rust`) — runs CI, CodeQL, OpenSSF Scorecard, and release provenance.
  - **Self-hosted public mirror**: Forgejo at `https://git.switchemu.dev/RandyNorthrup/ryujinx-rust` (linked from the project site at `https://switchemu.dev`, hosted on Railway with persistent volume + PostgreSQL) — push-mirrored automatically (all branches, tags, and full Wiki + images) on every push, tag, release, wiki edit, and 6-hour schedule via [`.github/workflows/mirror.yml`](.github/workflows/mirror.yml), ready to accept commits immediately if GitHub is ever unavailable.
  - **Independent 3rd Git backup**: Cloudflare Artifacts (`switchemu/ryujinx-rust` & `switchemu/ryujinx-rust-wiki`) — push-mirrored automatically on every push and every 6 hours via GitHub Actions, completely independent of both GitHub and Railway.
  - **Live Compatibility Portal & Community**: Edge-hosted Cloudflare Workers + D1 portal (`https://compat.switchemu.dev`, source in `web/compat-portal/`), landing site (`https://switchemu.dev`, source in `web/main-site/`), and official Discord community (`https://discord.gg/UJwzDaa5aY`).
- In the event of prolonged unavailability, the designated successor can restore repository administration, respond to critical security advisories, promote the `git.switchemu.dev` mirror to primary if GitHub is unavailable, transfer stewardship to an active community co-maintainer, or formally archive the repository with a clear notice.
- All active maintainer accounts enforce GitHub Two-Factor Authentication (2FA).

## Amendment Process

Changes to this governance document are proposed via Pull Request and recorded in version control history with clear justification.
