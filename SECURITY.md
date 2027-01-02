# Security Policy

## Supported Versions

**SwitchEmu** is under active development on the `main` branch. Security fixes are always landed on `main` and shipped in the next nightly and stable release.

| Version | Supported |
| ------- | --------- |
| `0.6.x` / `main` / `nightly` | Yes |
| `< 0.6.0` | No |

## Reporting a Vulnerability Privately

Please report suspected security vulnerabilities **privately** using GitHub's
[Private Vulnerability Reporting](https://github.com/RandyNorthrup/switchemu/security/advisories/new)
for this repository rather than opening a public GitHub issue.

When submitting a report, please include:

- Affected crate(s), subsystem(s), or file path(s)
- Minimal reproduction steps or proof-of-concept input (e.g. malformed ROM header, IPC message, or shader binary)
- Impact assessment (memory corruption, path traversal, host escape, denial of service, credential exposure)
- Whether you would like public attribution/credit in the advisory and release notes

## Vulnerability Response Process & Timelines

1. **Acknowledgement**: The Security Responder acknowledges receipt of private reports within **72 hours** (and always well within 14 days).
2. **Triage & Assessment**: We reproduce the report, determine severity using CVSS v3.1/v4.0, and identify all affected crates.
3. **Remediation Targets**:
   - **Critical / High severity** (host code execution, sandbox escape, arbitrary file read/write, memory corruption): target fix within **14 days**.
   - **Medium / Low severity**: target fix within **60 days**.
4. **Coordinated Disclosure & Credit**: Once a patch and regression test are verified, we publish a GitHub Security Advisory (requesting a CVE identifier when applicable), tag a new SemVer release, document the vulnerability fix explicitly in [`CHANGELOG.md`](CHANGELOG.md) and GitHub Release notes, and credit the reporter (unless anonymity is requested).

## Secure Engineering & Cryptographic Architecture

For the complete threat model, trust boundaries, and security assurance case, see [`docs/ASSURANCE_CASE.md`](docs/ASSURANCE_CASE.md).

### Memory Safety & Sandboxing
- The frontend binary (`src/main.rs`) and untrusted-input parser crates enforce `#![deny(unsafe_code)]`.
- Guest memory is isolated inside dedicated mapped address spaces; guest virtual paths in `fsp-srv` and save-data services are normalized and confined to configured per-title data directories to prevent path traversal (`..` / symlink escapes).
- All `unsafe` blocks required for JIT code mapping, Vulkan/OpenGL FFI, or OS interop are audited and accompanied by explicit `// SAFETY:` invariants.
- JIT frames emit inline 4 KiB stack probes (`enable_probestack`) to prevent guard-page bypass on Windows and Unix hosts.

### Cryptography & Transport Security
- **Host Network / TLS**: All host TLS connections use [`rustls`](https://crates.io/crates/rustls) (`0.23`, `ring` backend) enforcing TLS 1.2+ and TLS 1.3 with Perfect Forward Secrecy (ECDHE), AEAD ciphers, and standard WebPKI certificate verification. Weak algorithms (MD5, SHA-1, RC4, DES, 3DES, SSLv3, TLS 1.0/1.1) are not used for host security.
- **Cryptographic Agility & Credentials**: Cipher suites are negotiated dynamically by `rustls`; user-supplied console keys (`prod.keys`, `title.keys`) and certificates are read from external user-configured paths and never hardcoded or committed to source control.
- **Console Interoperability Primitives**: Decryption of Nintendo Switch 1 & Switch 2 content formats (NCA/XCI/NSP/NUP) uses audited RustCrypto crates (`aes`, `ctr`, `xts-mode`, `sha2`, `cmac`, `hmac`) strictly matching console format specifications.
- **Randomness**: Guest CSPRNG (`spl` / `csrng`) draws directly from the host OS cryptographic PRNG via `rustls`/`ring` `SystemRandom`, and host diagnostic/report IDs use `uuid` v4 (`getrandom`); no user passwords are stored by this application.

### Automated Security Scanning & Hardening
- **Static Analysis**: GitHub CodeQL (`+security-extended,security-and-quality` across Rust, Python, and GitHub Actions), `cargo clippy --workspace --all-targets --locked` (`#![deny(warnings)]`), and OpenSSF Scorecard run automatically on pushes, pull requests, and weekly schedules.
- **Dynamic Analysis**: Automated CI runs debug-assertion tests (with Rust integer overflow and bounds checks active), `proptest` property-based fuzzing, and AddressSanitizer (`-Zsanitizer=address`) on untrusted-input parser and memory crates.
- **Supply Chain & Dependency Monitoring**: `cargo-deny` (`bans`, `licenses`, `sources`, `advisories`), Dependabot security updates (`cargo` + `github-actions`), GitHub Secret Scanning with Push Protection, SHA-pinned GitHub Actions, SSH-signed release tags (`v0.4.0+`) verified as `origin/main` ancestors matching `Cargo.toml`, Windows Authenticode signing via Azure Artifact Signing (`CN=Randy Northrup`), and Sigstore/GitHub Release provenance attestations + **SPDX 2.3** SBOMs.

## Secure Configuration Guidance for Users

- Obtain `prod.keys`, `title.keys`, and firmware exclusively from your own Nintendo Switch / Switch 2 hardware and keep your data directory (`~/.config/SwitchEmu` or `%APPDATA%\SwitchEmu`) readable only by your OS user account.
- Download release binaries only over HTTPS from official [GitHub Releases](https://github.com/RandyNorthrup/switchemu/releases) or our [Self-Hosted Forgejo Mirror](https://git.switchemu.dev/RandyNorthrup/switchemu/releases) and verify their `SHA256SUMS.txt` digest and GitHub Artifact Attestation (`gh attestation verify`).
- Only install mods, cheats, or LAN LDN rooms from trusted sources.
