// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Ryujinx `LibHac` port -- Nintendo Switch content handling.
//!
//! Corresponds to the C# `LibHac` library used by Ryujinx: cryptography, key
//! management, NCA/PFS/RomFS containers, executable formats (NSO/NRO/KIP), and
//! packages (NSP/XCI).
//!
//! This crate parses untrusted on-disk content, so (outside tests) it forbids
//! `unwrap`/`expect`: every fallible operation returns a `Result`.

#![deny(warnings)]
#![deny(clippy::all)]
#![deny(clippy::pedantic)]
#![deny(clippy::nursery)]
#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
#![deny(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

pub mod bktr;
pub mod cnmt;
pub mod crypto;
pub mod elf;
pub mod fs;
pub mod keys;
pub mod kip;
pub mod nacp;
pub mod nca;
pub mod npdm;
pub mod nro;
pub mod nso;
pub mod package;
pub mod romfs;
pub mod ticket;
pub mod zbic;
