// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let _ = ryujinx_libhac::fs::PartitionFileSystem::read(data);
});
