// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Build script for the `ryujinx` binary.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    // Match Linux's default 8 MiB main-thread stack on Windows MSVC (which
    // defaults to 1 MiB and overflows in unoptimized debug builds during
    // ServiceHost/Cranelift initialization).
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        println!("cargo:rustc-link-arg-bins=/STACK:8388608");
    }
}
