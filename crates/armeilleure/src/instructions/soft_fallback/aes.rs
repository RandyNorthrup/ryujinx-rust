// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! AES soft-fallback wrappers (delegate to `crypto_helper`).

use crate::instructions::crypto_helper;
use crate::state::V128;

pub extern "C" fn sf_decrypt(value: V128, round_key: V128) -> V128 {
    crypto_helper::aes_inv_sub_bytes(crypto_helper::aes_inv_shift_rows(value ^ round_key))
}

pub extern "C" fn sf_encrypt(value: V128, round_key: V128) -> V128 {
    crypto_helper::aes_sub_bytes(crypto_helper::aes_shift_rows(value ^ round_key))
}

pub extern "C" fn sf_inverse_mix_columns(value: V128) -> V128 {
    crypto_helper::aes_inv_mix_columns(value)
}

pub extern "C" fn sf_mix_columns(value: V128) -> V128 {
    crypto_helper::aes_mix_columns(value)
}
