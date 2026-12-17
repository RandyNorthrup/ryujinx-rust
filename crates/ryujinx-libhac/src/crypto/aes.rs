// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! AES block-cipher modes used by Switch content crypto.

use aes::Aes128;
use cipher::block_padding::NoPadding;
use cipher::generic_array::GenericArray;
use cipher::{
    BlockDecrypt, BlockDecryptMut, BlockEncrypt, BlockEncryptMut, KeyInit, KeyIvInit, StreamCipher,
};
use xts_mode::Xts128;

use super::CryptoError;

type Aes128Ctr = ctr::Ctr128BE<Aes128>;
type Aes128CbcDec = cbc::Decryptor<Aes128>;
type Aes128CbcEnc = cbc::Encryptor<Aes128>;

/// Decrypt a single 16-byte block in place with AES-128-ECB.
pub fn aes128_ecb_decrypt_block(key: &[u8; 16], block: &mut [u8; 16]) {
    Aes128::new(GenericArray::from_slice(key)).decrypt_block(GenericArray::from_mut_slice(block));
}

/// Encrypt a single 16-byte block in place with AES-128-ECB.
pub fn aes128_ecb_encrypt_block(key: &[u8; 16], block: &mut [u8; 16]) {
    Aes128::new(GenericArray::from_slice(key)).encrypt_block(GenericArray::from_mut_slice(block));
}

/// Apply AES-128 in CTR mode (big-endian counter) to `data` in place.
///
/// CTR is symmetric, so this both encrypts and decrypts.
pub fn aes128_ctr(key: &[u8; 16], counter: &[u8; 16], data: &mut [u8]) {
    let mut cipher = Aes128Ctr::new(
        GenericArray::from_slice(key),
        GenericArray::from_slice(counter),
    );
    cipher.apply_keystream(data);
}

/// Decrypt `data` in place with AES-128-CBC (no padding).
///
/// # Errors
///
/// Returns [`CryptoError::InvalidLength`] if `data.len()` is not a multiple of
/// the 16-byte AES block size.
pub fn aes128_cbc_decrypt(
    key: &[u8; 16],
    iv: &[u8; 16],
    data: &mut [u8],
) -> Result<(), CryptoError> {
    Aes128CbcDec::new(GenericArray::from_slice(key), GenericArray::from_slice(iv))
        .decrypt_padded_mut::<NoPadding>(data)
        .map(|_| ())
        .map_err(|_| CryptoError::InvalidLength)
}

/// Encrypt `data` in place with AES-128-CBC (no padding).
///
/// # Errors
///
/// Returns [`CryptoError::InvalidLength`] if `data.len()` is not a multiple of
/// the 16-byte AES block size.
pub fn aes128_cbc_encrypt(
    key: &[u8; 16],
    iv: &[u8; 16],
    data: &mut [u8],
) -> Result<(), CryptoError> {
    let len = data.len();
    Aes128CbcEnc::new(GenericArray::from_slice(key), GenericArray::from_slice(iv))
        .encrypt_padded_mut::<NoPadding>(data, len)
        .map(|_| ())
        .map_err(|_| CryptoError::InvalidLength)
}

/// Nintendo's XTS tweak: the sector index as a 16-byte **big-endian** value
/// (standard XTS uses little-endian).
#[inline]
const fn nintendo_tweak(sector: u128) -> [u8; 16] {
    sector.to_be_bytes()
}

/// Decrypt `data` with Nintendo-flavoured AES-128-XTS.
///
/// `data` is processed in `sector_size`-byte sectors, numbered starting at
/// `first_sector`. Used for NCA headers.
///
/// # Errors
///
/// Returns [`CryptoError::InvalidLength`] if `sector_size` is zero or
/// `data.len()` is not a multiple of `sector_size`.
pub fn aes128_xts_decrypt_nintendo(
    key1: &[u8; 16],
    key2: &[u8; 16],
    data: &mut [u8],
    first_sector: u128,
    sector_size: usize,
) -> Result<(), CryptoError> {
    if sector_size == 0 || data.len() % sector_size != 0 {
        return Err(CryptoError::InvalidLength);
    }
    let xts = Xts128::new(
        Aes128::new(GenericArray::from_slice(key1)),
        Aes128::new(GenericArray::from_slice(key2)),
    );
    xts.decrypt_area(data, sector_size, first_sector, nintendo_tweak);
    Ok(())
}

/// Encrypt `data` with Nintendo-flavoured AES-128-XTS.
///
/// # Errors
///
/// Returns [`CryptoError::InvalidLength`] if `sector_size` is zero or
/// `data.len()` is not a multiple of `sector_size`.
pub fn aes128_xts_encrypt_nintendo(
    key1: &[u8; 16],
    key2: &[u8; 16],
    data: &mut [u8],
    first_sector: u128,
    sector_size: usize,
) -> Result<(), CryptoError> {
    if sector_size == 0 || data.len() % sector_size != 0 {
        return Err(CryptoError::InvalidLength);
    }
    let xts = Xts128::new(
        Aes128::new(GenericArray::from_slice(key1)),
        Aes128::new(GenericArray::from_slice(key2)),
    );
    xts.encrypt_area(data, sector_size, first_sector, nintendo_tweak);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    fn arr16(s: &str) -> [u8; 16] {
        hex(s).try_into().unwrap()
    }

    #[test]
    fn ecb_fips197_vector() {
        // FIPS-197 AES-128 example.
        let key = arr16("000102030405060708090a0b0c0d0e0f");
        let mut block = arr16("00112233445566778899aabbccddeeff");
        aes128_ecb_encrypt_block(&key, &mut block);
        assert_eq!(block, arr16("69c4e0d86a7b0430d8cdb78070b4c55a"));
        aes128_ecb_decrypt_block(&key, &mut block);
        assert_eq!(block, arr16("00112233445566778899aabbccddeeff"));
    }

    #[test]
    fn ctr_sp800_38a_vector() {
        // NIST SP800-38A F.5.1 CTR-AES128 (first two blocks).
        let key = arr16("2b7e151628aed2a6abf7158809cf4f3c");
        let ctr = arr16("f0f1f2f3f4f5f6f7f8f9fafbfcfdfeff");
        let mut data = hex("6bc1bee22e409f96e93d7e117393172aae2d8a571e03ac9c9eb76fac45af8e51");
        aes128_ctr(&key, &ctr, &mut data);
        assert_eq!(
            data,
            hex("874d6191b620e3261bef6864990db6ce9806f66b7970fdff8617187bb9fffdff"),
        );
        // CTR is symmetric: applying again restores the plaintext.
        aes128_ctr(&key, &ctr, &mut data);
        assert_eq!(
            data,
            hex("6bc1bee22e409f96e93d7e117393172aae2d8a571e03ac9c9eb76fac45af8e51"),
        );
    }

    #[test]
    fn cbc_roundtrip_and_length_check() {
        let key = arr16("000102030405060708090a0b0c0d0e0f");
        let iv = arr16("101112131415161718191a1b1c1d1e1f");
        let plain = hex("00112233445566778899aabbccddeeff0102030405060708090a0b0c0d0e0f10");
        let mut buf = plain.clone();
        aes128_cbc_encrypt(&key, &iv, &mut buf).unwrap();
        assert_ne!(buf, plain);
        aes128_cbc_decrypt(&key, &iv, &mut buf).unwrap();
        assert_eq!(buf, plain);

        // Non-block-aligned input is rejected.
        let mut bad = vec![0u8; 17];
        assert_eq!(
            aes128_cbc_decrypt(&key, &iv, &mut bad),
            Err(CryptoError::InvalidLength),
        );
    }

    #[test]
    fn xts_nintendo_roundtrip() {
        let key1 = arr16("000102030405060708090a0b0c0d0e0f");
        let key2 = arr16("101112131415161718191a1b1c1d1e1f");
        let plain: Vec<u8> = (0..=255u8).cycle().take(0x400).collect();
        let mut buf = plain.clone();
        aes128_xts_encrypt_nintendo(&key1, &key2, &mut buf, 0, 0x200).unwrap();
        assert_ne!(buf, plain);
        aes128_xts_decrypt_nintendo(&key1, &key2, &mut buf, 0, 0x200).unwrap();
        assert_eq!(buf, plain);

        // Length not a multiple of the sector size is rejected.
        let mut bad = vec![0u8; 0x200 + 1];
        assert_eq!(
            aes128_xts_decrypt_nintendo(&key1, &key2, &mut bad, 0, 0x200),
            Err(CryptoError::InvalidLength),
        );
    }
}
