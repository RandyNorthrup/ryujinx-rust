// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

#![no_main]

use libfuzzer_sys::fuzz_target;
use ryujinx_libhac::romfs::RomFs;

fuzz_target!(|data: &[u8]| {
    if let Ok(romfs) = RomFs::read(data) {
        for file in romfs.files() {
            let _ = romfs.open(data, &file.path);
        }
    }
});
