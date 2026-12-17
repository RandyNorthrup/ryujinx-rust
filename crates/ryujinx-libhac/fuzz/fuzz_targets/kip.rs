// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

#![no_main]

use libfuzzer_sys::fuzz_target;

// Drives the BLZ backwards-LZ decompressor (the crate's most index-heavy code).
fuzz_target!(|data: &[u8]| {
    let _ = ryujinx_libhac::kip::Kip::read(data);
});
