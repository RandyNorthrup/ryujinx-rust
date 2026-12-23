// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Game/content packages: NSP (submission package), NSZ (Zstd-compressed NSP),
//! XCI (gamecard image), and NUP (`NUP\x01` unencrypted multi-package container
//! used by Switch / Switch 2 titles).

mod nsp;
mod nsz;
mod nup;
mod xci;

pub use nsp::Nsp;
pub use nsz::{NCZ_HEADER_SIZE, Ncz, NczCompression, NczSection, Nsz, NszError};
pub use nup::{
    NUP_MAGIC, NUP_NO_DIR, NUP_SUPERBLOCK_SIZE, NUP_TOC_MAGIC, Nup, NupChild, NupCodec, NupDir,
    NupError, NupFile, NupMeta, NupPackage, NupPackageKind, NupSuperblock, VirtualRomFsExtent,
    VirtualRomFsLayout, copy_nup_extent_from_reader, copy_nup_extent_to_writer, read_nup_extent,
};
pub use xci::{Xci, XciError};
