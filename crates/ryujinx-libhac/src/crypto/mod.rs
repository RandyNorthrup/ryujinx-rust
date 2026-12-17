// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Cryptographic primitives for Nintendo Switch content.
//!
//! Thin, audited wrappers over the `RustCrypto` crates, exposing exactly the
//! operations `LibHac` needs:
//! - AES-128 ECB (key derivation), CTR (NCA section bodies), CBC, and
//!   Nintendo-flavoured XTS (NCA headers -- big-endian tweak).
//! - SHA-256, AES-CMAC, HMAC-SHA-256.

mod aes;
mod mac;
mod rsa;

pub use aes::{
    aes128_cbc_decrypt, aes128_cbc_encrypt, aes128_ctr, aes128_ecb_decrypt_block,
    aes128_ecb_encrypt_block, aes128_xts_decrypt_nintendo, aes128_xts_encrypt_nintendo,
};
pub use mac::{aes128_cmac, hmac_sha256, sha256};
pub use rsa::verify_rsa2048_pss_sha256;

/// Errors returned by the crypto primitives.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum CryptoError {
    /// The input length is not valid for the requested operation (e.g. not a
    /// multiple of the AES block size, or not a multiple of the XTS sector
    /// size).
    #[error("invalid input length for crypto operation")]
    InvalidLength,
}
