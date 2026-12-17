// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Software decoders for block-compressed texture formats.
//!
//! Hosts whose GPU cannot sample a given compressed format natively (e.g. ASTC on
//! most desktop GPUs, or BC on some mobile parts) need the compressed texture
//! decoded to an uncompressed surface before upload. These are faithful ports of
//! the C# `Ryujinx.Graphics.Texture` software decoders.

pub mod astc;
pub mod bc6;
pub mod bc7;
pub mod bcn;
pub mod etc2;
