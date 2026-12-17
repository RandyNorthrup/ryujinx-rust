// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Ticket (`.tik`) parsing.
//!
//! A ticket authorises a title and, for "common" tickets, carries that title's
//! `titlekek`-encrypted title key. NSP packages embed a ticket per title, so the
//! title key needed to decrypt a retail title's NCAs lives inside the package
//! itself rather than in an external `title.keys` file. Corresponds to C#
//! `LibHac.Common.Keys` / `LibHac.Ticket`.
//!
//! A ticket begins with a signature whose size depends on the signature type at
//! offset 0; the ticket body (issuer, title-key block, rights id, …) follows at
//! a fixed offset past that signature.

/// Errors from parsing a ticket.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum TicketError {
    /// The ticket ended before a required field could be read.
    #[error("ticket data is truncated")]
    Truncated,
    /// The signature type at offset 0 was not a known value.
    #[error("unknown ticket signature type {0:#010x}")]
    UnknownSignatureType(u32),
}

/// How a ticket's title key is protected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TitleKeyType {
    /// Encrypted with the common `titlekek` (recoverable from `prod.keys`).
    Common,
    /// Encrypted with the console's personalised eTicket RSA key (needs console
    /// keys we don't have).
    Personalized,
    /// Any other value found in the `title_key_type` field.
    Unknown(u8),
}

impl From<u8> for TitleKeyType {
    fn from(value: u8) -> Self {
        match value {
            0 => Self::Common,
            1 => Self::Personalized,
            other => Self::Unknown(other),
        }
    }
}

/// A parsed ticket.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ticket {
    /// Signature type from offset 0 (e.g. `0x0001_0004` = RSA-2048/SHA-256).
    pub signature_type: u32,
    /// Rights id this ticket authorises; matches an NCA's rights id.
    pub rights_id: [u8; 16],
    /// First 16 bytes of the title-key block. For a [`TitleKeyType::Common`]
    /// ticket this is the `titlekek`-encrypted title key.
    pub title_key_block: [u8; 16],
    /// How the title key is protected.
    pub title_key_type: TitleKeyType,
    /// Master-key generation (`crypto revision`) the title key belongs to.
    pub key_generation: u8,
}

/// Returns the offset of the ticket body for a given signature type, i.e. the
/// size of the leading signature block (signature + alignment padding).
const fn body_offset(signature_type: u32) -> Option<usize> {
    Some(match signature_type {
        0x0001_0000 | 0x0001_0003 => 0x240, // RSA-4096
        0x0001_0001 | 0x0001_0004 => 0x140, // RSA-2048
        0x0001_0002 | 0x0001_0005 => 0x80,  // ECDSA
        0x0001_0006 => 0x40,                // HMAC-SHA1-160
        _ => return None,
    })
}

fn read_array<const N: usize>(data: &[u8], offset: usize) -> Result<[u8; N], TicketError> {
    data.get(offset..offset.checked_add(N).ok_or(TicketError::Truncated)?)
        .and_then(|s| s.try_into().ok())
        .ok_or(TicketError::Truncated)
}

impl Ticket {
    // Field offsets within the ticket body (past the signature block).
    const TITLE_KEY_BLOCK: usize = 0x40;
    const TITLE_KEY_TYPE: usize = 0x141;
    const KEY_GENERATION: usize = 0x145;
    const RIGHTS_ID: usize = 0x160;

    /// Parses a ticket from the start of `data`.
    ///
    /// # Errors
    ///
    /// Returns [`TicketError::UnknownSignatureType`] if the signature type is
    /// unrecognised, or [`TicketError::Truncated`] if a field is out of bounds.
    pub fn read(data: &[u8]) -> Result<Self, TicketError> {
        let signature_type = u32::from_le_bytes(read_array::<4>(data, 0)?);
        let body =
            body_offset(signature_type).ok_or(TicketError::UnknownSignatureType(signature_type))?;

        let title_key_block = read_array::<16>(data, body + Self::TITLE_KEY_BLOCK)?;
        let title_key_type = read_array::<1>(data, body + Self::TITLE_KEY_TYPE)?[0].into();
        let key_generation = read_array::<1>(data, body + Self::KEY_GENERATION)?[0];
        let rights_id = read_array::<16>(data, body + Self::RIGHTS_ID)?;

        Ok(Self {
            signature_type,
            rights_id,
            title_key_block,
            title_key_type,
            key_generation,
        })
    }

    /// The `titlekek`-encrypted title key, if this is a common ticket (the only
    /// kind whose key we can decrypt without console-specific keys).
    #[must_use]
    pub fn common_title_key(&self) -> Option<[u8; 16]> {
        (self.title_key_type == TitleKeyType::Common).then_some(self.title_key_block)
    }
}

#[cfg(test)]
mod tests {
    use super::{Ticket, TicketError, TitleKeyType};

    /// Builds a minimal RSA-2048/SHA-256 ticket (body at 0x140).
    fn build_ticket(rights_id: [u8; 16], key: [u8; 16], kind: u8, generation: u8) -> Vec<u8> {
        let body = 0x140usize;
        let mut data = vec![0u8; body + 0x180];
        data[0..4].copy_from_slice(&0x0001_0004u32.to_le_bytes());
        data[body + 0x40..body + 0x50].copy_from_slice(&key);
        data[body + 0x141] = kind;
        data[body + 0x145] = generation;
        data[body + 0x160..body + 0x170].copy_from_slice(&rights_id);
        data
    }

    #[test]
    fn parses_common_ticket() {
        let rights_id = [0xAB; 16];
        let key = [0xCD; 16];
        let data = build_ticket(rights_id, key, 0, 3);
        let ticket = Ticket::read(&data).unwrap();
        assert_eq!(ticket.signature_type, 0x0001_0004);
        assert_eq!(ticket.rights_id, rights_id);
        assert_eq!(ticket.title_key_type, TitleKeyType::Common);
        assert_eq!(ticket.key_generation, 3);
        assert_eq!(ticket.common_title_key(), Some(key));
    }

    #[test]
    fn personalized_ticket_has_no_recoverable_key() {
        let data = build_ticket([1; 16], [2; 16], 1, 0);
        let ticket = Ticket::read(&data).unwrap();
        assert_eq!(ticket.title_key_type, TitleKeyType::Personalized);
        assert_eq!(ticket.common_title_key(), None);
    }

    #[test]
    fn rejects_unknown_signature_and_truncation() {
        let mut data = vec![0u8; 0x300];
        data[0..4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        assert_eq!(
            Ticket::read(&data).unwrap_err(),
            TicketError::UnknownSignatureType(0xDEAD_BEEF),
        );
        // Valid signature type but body cut off.
        let mut short = vec![0u8; 0x140];
        short[0..4].copy_from_slice(&0x0001_0004u32.to_le_bytes());
        assert_eq!(Ticket::read(&short).unwrap_err(), TicketError::Truncated);
    }
}
