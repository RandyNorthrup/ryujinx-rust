// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Pure-Rust RSA-2048-PSS (SHA-256) verification for Nintendo Switch NCA
//! headers and tickets.
//!
//! Zero external bigint/RSA dependencies, `#![deny(unsafe_code)]`, and no
//! `unwrap`/`expect`. Uses 32 x `u64` big-endian-converted limbs (2048 bits)
//! with schoolbook modular multiplication and square-and-multiply exponentiation
//! for the standard public exponent `e = 65537` (`0x10001`).

use super::sha256;

/// Number of 64-bit limbs in a 2048-bit integer (`32 * 64 = 2048`).
const LIMBS: usize = 32;

/// 2048-bit unsigned integer stored in little-endian limb order (`limbs[0]` is LSW).
#[derive(Clone, Copy, PartialEq, Eq)]
struct U2048([u64; LIMBS]);

impl U2048 {
    const ZERO: Self = Self([0; LIMBS]);

    fn from_be_bytes(bytes: &[u8; 256]) -> Self {
        let mut limbs = [0u64; LIMBS];
        for (i, chunk) in bytes.chunks_exact(8).enumerate() {
            let mut arr = [0u8; 8];
            arr.copy_from_slice(chunk);
            limbs[LIMBS - 1 - i] = u64::from_be_bytes(arr);
        }
        Self(limbs)
    }

    fn to_be_bytes(self) -> [u8; 256] {
        let mut out = [0u8; 256];
        for i in 0..LIMBS {
            let bytes = self.0[LIMBS - 1 - i].to_be_bytes();
            out[i * 8..i * 8 + 8].copy_from_slice(&bytes);
        }
        out
    }

    fn cmp_val(&self, other: &Self) -> core::cmp::Ordering {
        for i in (0..LIMBS).rev() {
            match self.0[i].cmp(&other.0[i]) {
                core::cmp::Ordering::Equal => {}
                ord => return ord,
            }
        }
        core::cmp::Ordering::Equal
    }

    /// Computes `(self + other) mod modulus` assuming `self < modulus`, `other < modulus`.
    fn add_mod(self, other: Self, modulus: &Self) -> Self {
        let mut sum = [0u64; LIMBS];
        let mut carry = 0u128;
        for (i, slot) in sum.iter_mut().enumerate() {
            let v = u128::from(self.0[i]) + u128::from(other.0[i]) + carry;
            *slot = u64::try_from(v & 0xFFFF_FFFF_FFFF_FFFF).unwrap_or(0);
            carry = v >> 64;
        }
        let mut res = Self(sum);
        if carry != 0 || res.cmp_val(modulus) != core::cmp::Ordering::Less {
            res = res.sub_wrapping(modulus);
        }
        res
    }

    fn sub_wrapping(self, rhs: &Self) -> Self {
        let mut out = [0u64; LIMBS];
        let mut borrow = 0i128;
        for (i, slot) in out.iter_mut().enumerate() {
            let v = i128::from(self.0[i]) - i128::from(rhs.0[i]) - borrow;
            if v < 0 {
                *slot = u64::try_from(v + (1i128 << 64)).unwrap_or(0);
                borrow = 1;
            } else {
                *slot = u64::try_from(v).unwrap_or(0);
                borrow = 0;
            }
        }
        Self(out)
    }

    /// Computes `(a * b) mod modulus` via binary double-and-add on `b` (fast
    /// enough for RSA-2048 verify with `e = 65537`: only 17 modular multiplications!).
    fn mul_mod(a: Self, b: Self, modulus: &Self) -> Self {
        let mut acc = Self::ZERO;
        let mut base = a;
        for limb in b.0 {
            for bit in 0..64 {
                if ((limb >> bit) & 1) != 0 {
                    acc = acc.add_mod(base, modulus);
                }
                base = base.add_mod(base, modulus);
            }
        }
        acc
    }

    /// Computes `base^65537 mod modulus` (`65537 = 2^16 + 1`: 16 squarings + 1 multiply).
    fn pow_e65537(self, modulus: &Self) -> Self {
        let mut x = self;
        for _ in 0..16 {
            x = Self::mul_mod(x, x, modulus);
        }
        Self::mul_mod(x, self, modulus)
    }
}

/// MGF1 with SHA-256 (RFC 8017 Appendix B.2.1).
fn mgf1_sha256(seed: &[u8], out: &mut [u8]) {
    let mut counter = 0u32;
    let mut pos = 0usize;
    let mut input = Vec::with_capacity(seed.len() + 4);
    while pos < out.len() {
        input.clear();
        input.extend_from_slice(seed);
        input.extend_from_slice(&counter.to_be_bytes());
        let digest = sha256(&input);
        let take = (out.len() - pos).min(digest.len());
        out[pos..pos + take].copy_from_slice(&digest[..take]);
        pos += take;
        counter = counter.wrapping_add(1);
    }
}

/// Verifies an RSA-2048-PSS (SHA-256, `e = 65537`, 32-byte salt) signature over
/// `message` using big-endian 256-byte `modulus` and `signature`.
///
/// Mirrors Nintendo Switch / `LibHac.Crypto.Rsa.VerifyRsa2048PssSha256`.
#[must_use]
pub fn verify_rsa2048_pss_sha256(
    signature: &[u8; 256],
    modulus: &[u8; 256],
    message: &[u8],
) -> bool {
    let n = U2048::from_be_bytes(modulus);
    if n == U2048::ZERO || (n.0[0] & 1) == 0 {
        return false;
    }
    let s = U2048::from_be_bytes(signature);
    if s.cmp_val(&n) != core::cmp::Ordering::Less {
        return false;
    }
    let em = s.pow_e65537(&n).to_be_bytes();
    verify_emsa_pss_sha256(&em, &sha256(message))
}

/// EMSA-PSS-VERIFY (RFC 8017 Section 9.1.2) for 2048-bit key (`emBits = 2047`,
/// SHA-256 `hLen = 32`, `sLen = 32`).
fn verify_emsa_pss_sha256(em: &[u8; 256], m_hash: &[u8; 32]) -> bool {
    const H_LEN: usize = 32;
    const S_LEN: usize = 32;
    const DB_LEN: usize = 256 - H_LEN - 1; // 223 bytes

    if em[255] != 0xBC {
        return false;
    }
    // Top bit of em[0] must be zero for emBits = 2047.
    if (em[0] & 0x80) != 0 {
        return false;
    }

    let masked_db = &em[..DB_LEN];
    let h = &em[DB_LEN..DB_LEN + H_LEN];

    let mut db_mask = [0u8; DB_LEN];
    mgf1_sha256(h, &mut db_mask);

    let mut db = [0u8; DB_LEN];
    for i in 0..DB_LEN {
        db[i] = masked_db[i] ^ db_mask[i];
    }
    db[0] &= 0x7F; // clear leftmost 1 bit

    // PS = DB_LEN - S_LEN - 1 zero bytes, followed by 0x01, followed by salt.
    let ps_len = DB_LEN - S_LEN - 1;
    if db[..ps_len].iter().any(|&b| b != 0) || db[ps_len] != 0x01 {
        return false;
    }
    let salt = &db[ps_len + 1..];

    let mut m_prime = [0u8; 8 + H_LEN + S_LEN];
    m_prime[8..8 + H_LEN].copy_from_slice(m_hash);
    m_prime[8 + H_LEN..].copy_from_slice(salt);
    let h_prime = sha256(&m_prime);
    h_prime.as_slice() == h
}

#[cfg(test)]
mod tests {
    use super::{U2048, verify_emsa_pss_sha256, verify_rsa2048_pss_sha256};
    use crate::crypto::sha256;

    #[test]
    fn u2048_be_round_trip_and_mod_math() {
        let mut m_bytes = [0u8; 256];
        m_bytes[255] = 97; // small prime modulus = 97
        let m = U2048::from_be_bytes(&m_bytes);
        assert_eq!(m.to_be_bytes(), m_bytes);

        let mut a_bytes = [0u8; 256];
        a_bytes[255] = 5;
        let a = U2048::from_be_bytes(&a_bytes);
        // 5^65537 mod 97: by Fermat's little theorem 5^96 == 1 (mod 97),
        // 65537 = 96 * 682 + 65 -> 5^65 mod 97.
        let got = a.pow_e65537(&m).0[0];
        let mut expected = 1u64;
        for _ in 0..65 {
            expected = (expected * 5) % 97;
        }
        assert_eq!(got, expected);
    }

    #[test]
    fn emsa_pss_accepts_valid_and_rejects_tampered() {
        let msg = b"Nintendo Switch NCA3 header test";
        let m_hash = sha256(msg);
        let salt = [0x42u8; 32];

        let mut m_prime = [0u8; 72];
        m_prime[8..40].copy_from_slice(&m_hash);
        m_prime[40..72].copy_from_slice(&salt);
        let h = sha256(&m_prime);

        let mut db = [0u8; 223];
        db[223 - 32 - 1] = 0x01;
        db[223 - 32..].copy_from_slice(&salt);

        let mut mask = [0u8; 223];
        super::mgf1_sha256(&h, &mut mask);
        let mut em = [0u8; 256];
        for i in 0..223 {
            em[i] = db[i] ^ mask[i];
        }
        em[0] &= 0x7F;
        em[223..255].copy_from_slice(&h);
        em[255] = 0xBC;

        assert!(verify_emsa_pss_sha256(&em, &m_hash));

        // Flipping any bit in message hash or EM fails verification.
        let mut bad_hash = m_hash;
        bad_hash[0] ^= 1;
        assert!(!verify_emsa_pss_sha256(&em, &bad_hash));

        let mut bad_em = em;
        bad_em[100] ^= 0x10;
        assert!(!verify_emsa_pss_sha256(&bad_em, &m_hash));

        // Zero modulus is rejected safely.
        assert!(!verify_rsa2048_pss_sha256(&[0; 256], &[0; 256], msg));
    }
}
