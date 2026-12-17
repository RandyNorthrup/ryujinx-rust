## Summary

Describe the change, motivation, and affected crate(s) or subsystem(s).

Fixes #(issue)

## Verification & Testing

- [ ] Added unit, integration, or regression tests covering this change (required for new features and bug fixes per `CONTRIBUTING.md`)
- [ ] `cargo fmt --all --check` passes
- [ ] `cargo clippy --workspace --all-targets` passes with zero warnings
- [ ] `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps` passes
- [ ] `cargo test --workspace` passes

## Security & Licensing Checklist

- [ ] All commits include a `Signed-off-by:` Developer Certificate of Origin (DCO) trailer (`git commit -s`)
- [ ] Any new source files include top-of-file `SPDX-License-Identifier: MIT` and copyright headers
- [ ] Untrusted inputs (ROMs, guest memory, IPC, shaders, network) are bounds-checked; any new `unsafe` block includes a `// SAFETY:` invariant comment
- [ ] No proprietary keys, firmware, ROMs, or credentials are included
