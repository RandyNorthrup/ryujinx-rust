// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Game/content packages: NSP (submission package), NSZ (Zstd-compressed NSP),
//! and XCI (gamecard image).

mod nsp;
mod nsz;
mod xci;

pub use nsp::Nsp;
pub use nsz::{NCZ_HEADER_SIZE, Ncz, NczCompression, NczSection, Nsz, NszError};
pub use xci::{Xci, XciError};
