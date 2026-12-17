// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

#![no_main]

use libfuzzer_sys::fuzz_target;
use ryujinx_libhac::keys::KeySet;
use ryujinx_libhac::nca::Nca;

fuzz_target!(|data: &[u8]| {
    // A key set with a header_key so the XTS header-decrypt path is exercised.
    let mut ks = KeySet::new();
    let _ = ks.load_keys(&format!("header_key = {}\n", "a".repeat(64)));
    let _ = Nca::read(data, &ks);
});
