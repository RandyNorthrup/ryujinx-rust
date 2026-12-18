// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! NSZ / NCZ compressed Switch package support.
//!
//! An `.nsz` package is a standard `PFS0` container (identical to `.nsp`) in
//! which large `.nca` files are stored as Zstd-compressed `.ncz` entries:
//! - Bytes `0x0000..0x4000`: uncompressed NCA header (identical to the `.nca`).
//! - At `0x4000`: `NCZSECTN` table (`8B magic`, `u64 count`, `count * 0x40B`
//!   section descriptors carrying the plaintext section offsets, crypto types,
//!   keys, and CTR nonces).
//! - Followed by either:
//!   - `NCZBLOCK` (version 2 random-access Zstd blocks: O(1) seek decompression),
//!     or
//!   - a solid Zstd stream (decompressed sequentially from offset `0x4000`).
//!
//! Because `NCZ` compresses the *decrypted* section payloads (`crypto_type == 3`),
//! [`Ncz::read_nca_range`] can serve either reconstructed encrypted NCA bytes
//! (so standard [`crate::nca::Nca`] reads work transparently) or direct
//! decompressed plaintext section bytes!

use std::io::{Read, Write};
use std::path::Path;

use crate::crypto::aes128_ctr;
use crate::fs::{FsError, PartitionEntry, PartitionFileSystem, read_u32, read_u64};

/// Size of the uncompressed NCA header prefix in every NCZ file (`16 KiB`).
pub const NCZ_HEADER_SIZE: usize = 0x4000;
const NCZ_SECTION_MAGIC: &[u8; 8] = b"NCZSECTN";
const NCZ_BLOCK_MAGIC: &[u8; 8] = b"NCZBLOCK";

/// Errors from parsing or decompressing an NSZ / NCZ container.
#[derive(Debug, thiserror::Error)]
pub enum NszError {
    /// Outer PFS0 failed to parse.
    #[error(transparent)]
    Fs(#[from] FsError),
    /// The NCZ header is truncated or malformed.
    #[error("NCZ data is truncated or malformed")]
    MalformedNcz,
    /// Zstd decompression error.
    #[error("Zstd decompression failed: {0}")]
    Zstd(String),
}

/// One section entry inside an `NCZSECTN` header (`0x40` bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NczSection {
    /// Byte offset in the reconstructed NCA file.
    pub offset: u64,
    /// Size of this section in bytes.
    pub size: u64,
    /// Crypto type (`1` = None, `3` = AES-128-CTR, `4` = BKTR).
    pub crypto_type: u64,
    /// AES-128-CTR key used to re-encrypt this section (when `crypto_type == 3`).
    pub crypto_key: [u8; 16],
    /// AES-128-CTR counter nonce (upper 8 bytes big-endian in `crypto_counter[0..8]`).
    pub crypto_counter: [u8; 16],
}

/// Compression layout following `NCZSECTN`.
#[derive(Debug, Clone)]
pub enum NczCompression {
    /// Solid Zstd stream starting at `stream_offset` inside the `.ncz` slice.
    Solid {
        /// Byte offset of the Zstd stream inside the `.ncz` file.
        stream_offset: usize,
    },
    /// `NCZBLOCK` random-access Zstd blocks.
    Block {
        /// Uncompressed block size in bytes (`1 << block_size_exponent`).
        block_size: usize,
        /// Total decompressed payload size starting at [`NCZ_HEADER_SIZE`].
        decompressed_size: u64,
        /// `(file_offset, compressed_len)` for each block inside the `.ncz` slice.
        blocks: Vec<(usize, usize)>,
    },
}

/// Parsed metadata of one `.ncz` compressed NCA file.
#[derive(Debug, Clone)]
pub struct Ncz {
    /// Section descriptors from `NCZSECTN`.
    pub sections: Vec<NczSection>,
    /// Underlying Zstd compression layout (solid stream or random-access blocks).
    pub compression: NczCompression,
    /// Total reconstructed uncompressed NCA size in bytes.
    pub uncompressed_size: u64,
}

impl Ncz {
    /// Parses the `NCZSECTN` (and optional `NCZBLOCK`) metadata from `ncz_data`.
    ///
    /// # Errors
    ///
    /// Returns [`NszError::MalformedNcz`] if headers are truncated or invalid.
    pub fn parse(ncz_data: &[u8]) -> Result<Self, NszError> {
        if ncz_data.len() < NCZ_HEADER_SIZE + 16 {
            return Err(NszError::MalformedNcz);
        }
        if &ncz_data[NCZ_HEADER_SIZE..NCZ_HEADER_SIZE + 8] != NCZ_SECTION_MAGIC {
            return Err(NszError::MalformedNcz);
        }
        let count_u64 = read_u64(ncz_data, NCZ_HEADER_SIZE + 8).ok_or(NszError::MalformedNcz)?;
        let count = usize::try_from(count_u64).map_err(|_| NszError::MalformedNcz)?;
        let mut cursor = NCZ_HEADER_SIZE + 16;

        let mut sections = Vec::with_capacity(count);
        let mut max_end = NCZ_HEADER_SIZE as u64;
        for _ in 0..count {
            let entry = ncz_data
                .get(cursor..cursor + 0x40)
                .ok_or(NszError::MalformedNcz)?;
            let offset = read_u64(entry, 0x00).ok_or(NszError::MalformedNcz)?;
            let size = read_u64(entry, 0x08).ok_or(NszError::MalformedNcz)?;
            let crypto_type = read_u64(entry, 0x10).ok_or(NszError::MalformedNcz)?;
            let mut crypto_key = [0u8; 16];
            crypto_key.copy_from_slice(&entry[0x20..0x30]);
            let mut crypto_counter = [0u8; 16];
            crypto_counter.copy_from_slice(&entry[0x30..0x40]);
            max_end = max_end.max(offset.saturating_add(size));
            sections.push(NczSection {
                offset,
                size,
                crypto_type,
                crypto_key,
                crypto_counter,
            });
            cursor += 0x40;
        }

        let compression = if ncz_data.get(cursor..cursor + 8) == Some(NCZ_BLOCK_MAGIC.as_slice()) {
            let hdr = ncz_data
                .get(cursor..cursor + 24)
                .ok_or(NszError::MalformedNcz)?;
            let exp = hdr[11];
            let block_size = 1usize
                .checked_shl(u32::from(exp))
                .ok_or(NszError::MalformedNcz)?;
            let num_blocks = read_u32(hdr, 12).ok_or(NszError::MalformedNcz)? as usize;
            let decompressed_size = read_u64(hdr, 16).ok_or(NszError::MalformedNcz)?;
            cursor += 24;

            let sizes_len = num_blocks.checked_mul(4).ok_or(NszError::MalformedNcz)?;
            let sizes_slice = ncz_data
                .get(cursor..cursor + sizes_len)
                .ok_or(NszError::MalformedNcz)?;
            cursor += sizes_len;

            let mut blocks = Vec::with_capacity(num_blocks);
            let mut blk_off = cursor;
            for i in 0..num_blocks {
                let comp_sz = read_u32(sizes_slice, i * 4).ok_or(NszError::MalformedNcz)? as usize;
                if blk_off
                    .checked_add(comp_sz)
                    .is_none_or(|e| e > ncz_data.len())
                {
                    return Err(NszError::MalformedNcz);
                }
                blocks.push((blk_off, comp_sz));
                blk_off += comp_sz;
            }
            max_end = max_end.max((NCZ_HEADER_SIZE as u64).saturating_add(decompressed_size));
            NczCompression::Block {
                block_size,
                decompressed_size,
                blocks,
            }
        } else {
            NczCompression::Solid {
                stream_offset: cursor,
            }
        };

        Ok(Self {
            sections,
            compression,
            uncompressed_size: max_end,
        })
    }

    /// Reads the raw decompressed (post-`NCZ` plaintext for CTR sections) bytes
    /// covering NCA byte range `[offset, offset + out.len())`.
    ///
    /// For `NCZBLOCK` files, only the blocks overlapping the requested range are
    /// decompressed. For solid Zstd streams, only the prefix up to `offset + out.len()`
    /// is decompressed (fast for small `ExeFS` sections near the start of the NCA).
    ///
    /// # Errors
    ///
    /// Returns [`NszError`] if the range is out of bounds or Zstd decoding fails.
    pub fn read_decompressed_range(
        &self,
        ncz_data: &[u8],
        offset: u64,
        out: &mut [u8],
    ) -> Result<(), NszError> {
        let mut written = 0usize;
        let mut cur = offset;

        // Portion inside the uncompressed 0x4000-byte header prefix.
        if cur < NCZ_HEADER_SIZE as u64 {
            let start = usize::try_from(cur).map_err(|_| NszError::MalformedNcz)?;
            let take = (NCZ_HEADER_SIZE - start).min(out.len());
            let src = ncz_data
                .get(start..start + take)
                .ok_or(NszError::MalformedNcz)?;
            out[..take].copy_from_slice(src);
            written += take;
            cur += take as u64;
        }
        if written == out.len() {
            return Ok(());
        }

        let payload_off = cur - NCZ_HEADER_SIZE as u64;
        let need = out.len() - written;
        match &self.compression {
            NczCompression::Block {
                block_size,
                decompressed_size,
                blocks,
            } => {
                let mut pos = payload_off;
                let mut dst_pos = written;
                while dst_pos < out.len() {
                    let blk_idx = usize::try_from(pos / (*block_size as u64))
                        .map_err(|_| NszError::MalformedNcz)?;
                    let blk_in = usize::try_from(pos % (*block_size as u64))
                        .map_err(|_| NszError::MalformedNcz)?;
                    let &(file_off, comp_len) =
                        blocks.get(blk_idx).ok_or(NszError::MalformedNcz)?;
                    let comp = ncz_data
                        .get(file_off..file_off + comp_len)
                        .ok_or(NszError::MalformedNcz)?;
                    let block_start = (blk_idx as u64).saturating_mul(*block_size as u64);
                    let expected_uncomp = usize::try_from(
                        decompressed_size
                            .saturating_sub(block_start)
                            .min(*block_size as u64),
                    )
                    .unwrap_or(*block_size);
                    // Uncompressed literal block fallback per NCZBLOCK spec, including
                    // final tail blocks whose uncompressed length < block_size.
                    let is_zstd_frame = comp.starts_with(&[0x28, 0xB5, 0x2F, 0xFD]);
                    let decomp = if comp_len == *block_size
                        || (comp_len == expected_uncomp && !is_zstd_frame)
                    {
                        comp.to_vec()
                    } else {
                        zstd::bulk::decompress(comp, expected_uncomp.max(*block_size))
                            .map_err(|e| NszError::Zstd(e.to_string()))?
                    };
                    let take = (decomp.len().saturating_sub(blk_in)).min(out.len() - dst_pos);
                    if take == 0 {
                        return Err(NszError::MalformedNcz);
                    }
                    out[dst_pos..dst_pos + take].copy_from_slice(&decomp[blk_in..blk_in + take]);
                    dst_pos += take;
                    pos += take as u64;
                }
            }
            NczCompression::Solid { stream_offset } => {
                let stream = ncz_data
                    .get(*stream_offset..)
                    .ok_or(NszError::MalformedNcz)?;
                let mut decoder = zstd::stream::read::Decoder::new(stream)
                    .map_err(|e| NszError::Zstd(e.to_string()))?;
                // Skip `payload_off` bytes using a reusable stack/heap scratch buffer.
                let mut skip = payload_off;
                let mut scratch = vec![0u8; 64 * 1024];
                while skip > 0 {
                    let chunk = usize::try_from(skip.min(scratch.len() as u64))
                        .map_err(|_| NszError::MalformedNcz)?;
                    decoder
                        .read_exact(&mut scratch[..chunk])
                        .map_err(|e| NszError::Zstd(e.to_string()))?;
                    skip -= chunk as u64;
                }
                decoder
                    .read_exact(&mut out[written..written + need])
                    .map_err(|e| NszError::Zstd(e.to_string()))?;
            }
        }
        Ok(())
    }

    /// Streams the full decompressed NCA image (uncompressed `0x4000` header +
    /// plaintext Zstd payload) sequentially into `out` in a single pass.
    ///
    /// Returns total bytes written. For solid `.ncz` archives this avoids
    /// O(N^2) re-decompression on random `RomFS` / `BKTR` reads.
    ///
    /// # Errors
    ///
    /// Returns [`NszError`] if the NCZ is truncated or Zstd/I/O fails.
    pub fn decompress_to_writer<W: Write>(
        &self,
        ncz_data: &[u8],
        out: &mut W,
    ) -> Result<u64, NszError> {
        let header = ncz_data
            .get(..NCZ_HEADER_SIZE)
            .ok_or(NszError::MalformedNcz)?;
        out.write_all(header)
            .map_err(|e| NszError::Zstd(e.to_string()))?;
        let mut written = NCZ_HEADER_SIZE as u64;
        match &self.compression {
            NczCompression::Solid { stream_offset } => {
                let stream = ncz_data
                    .get(*stream_offset..)
                    .ok_or(NszError::MalformedNcz)?;
                let mut decoder = zstd::stream::read::Decoder::new(stream)
                    .map_err(|e| NszError::Zstd(e.to_string()))?;
                let mut buf = vec![0u8; 1024 * 1024];
                loop {
                    let n = decoder
                        .read(&mut buf)
                        .map_err(|e| NszError::Zstd(e.to_string()))?;
                    if n == 0 {
                        break;
                    }
                    out.write_all(&buf[..n])
                        .map_err(|e| NszError::Zstd(e.to_string()))?;
                    written = written.saturating_add(n as u64);
                }
            }
            NczCompression::Block {
                block_size,
                decompressed_size,
                blocks,
            } => {
                for (blk_idx, &(file_off, comp_len)) in blocks.iter().enumerate() {
                    let comp = ncz_data
                        .get(file_off..file_off + comp_len)
                        .ok_or(NszError::MalformedNcz)?;
                    let block_start = (blk_idx as u64).saturating_mul(*block_size as u64);
                    let expected_uncomp = usize::try_from(
                        decompressed_size
                            .saturating_sub(block_start)
                            .min(*block_size as u64),
                    )
                    .unwrap_or(*block_size);
                    let is_zstd_frame = comp.starts_with(&[0x28, 0xB5, 0x2F, 0xFD]);
                    if comp_len == *block_size || (comp_len == expected_uncomp && !is_zstd_frame) {
                        out.write_all(comp)
                            .map_err(|e| NszError::Zstd(e.to_string()))?;
                        written = written.saturating_add(comp.len() as u64);
                    } else {
                        let decomp = zstd::bulk::decompress(comp, expected_uncomp.max(*block_size))
                            .map_err(|e| NszError::Zstd(e.to_string()))?;
                        out.write_all(&decomp)
                            .map_err(|e| NszError::Zstd(e.to_string()))?;
                        written = written.saturating_add(decomp.len() as u64);
                    }
                }
            }
        }
        Ok(written)
    }

    /// Reconstructs an NCA prefix `[0..length)` (header + re-encrypted CTR
    /// sections) so standard [`crate::nca::Nca`] parsers and section decryptors
    /// can consume the prefix identically to an uncompressed `.nca`.
    ///
    /// # Errors
    ///
    /// Returns [`NszError`] if decompression fails.
    pub fn reconstruct_nca_prefix(
        &self,
        ncz_data: &[u8],
        length: usize,
    ) -> Result<Vec<u8>, NszError> {
        let mut buf = vec![0u8; length];
        self.read_decompressed_range(ncz_data, 0, &mut buf)?;
        self.apply_section_crypto(0, &mut buf);
        Ok(buf)
    }

    /// Re-applies AES-128-CTR encryption for any `crypto_type == 3` NCZ section
    /// overlapping `[nca_offset, nca_offset + buf.len())`.
    pub fn apply_section_crypto(&self, nca_offset: u64, buf: &mut [u8]) {
        let range_end = nca_offset.saturating_add(buf.len() as u64);
        for sec in &self.sections {
            if sec.crypto_type != 3 && sec.crypto_type != 4 {
                continue;
            }
            let sec_end = sec.offset.saturating_add(sec.size);
            let start = nca_offset.max(sec.offset);
            let end = range_end.min(sec_end);
            if start >= end {
                continue;
            }
            let aligned = start & !0xF;
            let lead = usize::try_from(start - aligned).unwrap_or(0);
            let dst_start = usize::try_from(start - nca_offset).unwrap_or(0);
            let len = usize::try_from(end - start).unwrap_or(0);
            let mut tmp = vec![0u8; lead + len];
            tmp[lead..].copy_from_slice(&buf[dst_start..dst_start + len]);
            let ctr_hi = u64::from_be_bytes([
                sec.crypto_counter[0],
                sec.crypto_counter[1],
                sec.crypto_counter[2],
                sec.crypto_counter[3],
                sec.crypto_counter[4],
                sec.crypto_counter[5],
                sec.crypto_counter[6],
                sec.crypto_counter[7],
            ]);
            let ctr = ((u128::from(ctr_hi) << 64) | u128::from(aligned >> 4)).to_be_bytes();
            aes128_ctr(&sec.crypto_key, &ctr, &mut tmp);
            buf[dst_start..dst_start + len].copy_from_slice(&tmp[lead..]);
        }
    }
}

/// A parsed NSZ package (`PFS0` containing `.ncz` and/or `.nca` entries).
#[derive(Debug, Clone)]
pub struct Nsz {
    pfs: PartitionFileSystem,
}

impl Nsz {
    /// Parses an NSZ package's outer `PFS0` header from `data`.
    ///
    /// # Errors
    ///
    /// Returns [`FsError`] if the outer PFS0 header is malformed.
    pub fn read(data: &[u8]) -> Result<Self, FsError> {
        Ok(Self {
            pfs: PartitionFileSystem::read(data)?,
        })
    }

    /// All entries in the NSZ package.
    #[must_use]
    pub fn entries(&self) -> &[PartitionEntry] {
        self.pfs.entries()
    }

    /// Returns the raw bytes of an entry named `name`.
    #[must_use]
    pub fn open<'a>(&self, data: &'a [u8], name: &str) -> Option<&'a [u8]> {
        self.pfs.open(data, name)
    }

    /// Opens an NCA by its canonical `<id>.nca` name, falling back to `<id>.ncz`.
    /// Returns `(is_ncz, bytes)`.
    #[must_use]
    pub fn open_nca_or_ncz<'a>(&self, data: &'a [u8], nca_name: &str) -> Option<(bool, &'a [u8])> {
        if let Some(raw) = self.pfs.open(data, nca_name) {
            return Some((false, raw));
        }
        let compressed_name = nca_name
            .strip_suffix(".nca")
            .map(|stem| format!("{stem}.ncz"))?;
        self.pfs.open(data, &compressed_name).map(|raw| (true, raw))
    }

    /// Iterates `.nca` and `.ncz` entries.
    pub fn nca_entries(&self) -> impl Iterator<Item = &PartitionEntry> {
        self.pfs.entries().iter().filter(|e| {
            matches!(
                Path::new(&e.name).extension().and_then(|s| s.to_str()),
                Some("nca" | "ncz")
            )
        })
    }

    /// Iterates `.tik` ticket entries.
    pub fn ticket_entries(&self) -> impl Iterator<Item = &PartitionEntry> {
        self.pfs
            .entries()
            .iter()
            .filter(|e| Path::new(&e.name).extension() == Some("tik".as_ref()))
    }
}

#[cfg(test)]
mod tests {
    use super::{NCZ_HEADER_SIZE, Ncz, NczCompression};

    #[test]
    fn round_trips_solid_and_block_ncz_streams() {
        // Synthetic NCZ payload after the 0x4000 header.
        let payload: Vec<u8> = (0..1024u32)
            .map(|i| u8::try_from(i % 251).unwrap())
            .collect();

        // 1. Solid Zstd NCZ
        let mut solid = vec![0xAAu8; NCZ_HEADER_SIZE];
        solid.extend_from_slice(b"NCZSECTN");
        solid.extend_from_slice(&1u64.to_le_bytes()); // 1 section
        solid.extend_from_slice(&(NCZ_HEADER_SIZE as u64).to_le_bytes()); // offset
        solid.extend_from_slice(&(payload.len() as u64).to_le_bytes()); // size
        solid.extend_from_slice(&1u64.to_le_bytes()); // crypto_type = None
        solid.extend_from_slice(&0u64.to_le_bytes());
        solid.extend_from_slice(&[0u8; 32]); // key + counter
        let compressed = zstd::bulk::compress(&payload, 3).unwrap();
        solid.extend_from_slice(&compressed);

        let ncz = Ncz::parse(&solid).unwrap();
        assert!(matches!(ncz.compression, NczCompression::Solid { .. }));
        let mut out = vec![0u8; 100];
        ncz.read_decompressed_range(&solid, NCZ_HEADER_SIZE as u64 + 50, &mut out)
            .unwrap();
        assert_eq!(out, payload[50..150]);

        let mut streamed = Vec::new();
        let total = ncz.decompress_to_writer(&solid, &mut streamed).unwrap();
        assert_eq!(total, (NCZ_HEADER_SIZE + payload.len()) as u64);
        assert_eq!(&streamed[..NCZ_HEADER_SIZE], &solid[..NCZ_HEADER_SIZE]);
        assert_eq!(&streamed[NCZ_HEADER_SIZE..], &payload[..]);

        // 2. NCZBLOCK random-access NCZ (2 blocks of 512 bytes each, exp = 9)
        let mut blocked = vec![0xBBu8; NCZ_HEADER_SIZE];
        blocked.extend_from_slice(b"NCZSECTN");
        blocked.extend_from_slice(&1u64.to_le_bytes());
        blocked.extend_from_slice(&(NCZ_HEADER_SIZE as u64).to_le_bytes());
        blocked.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        blocked.extend_from_slice(&1u64.to_le_bytes());
        blocked.extend_from_slice(&0u64.to_le_bytes());
        blocked.extend_from_slice(&[0u8; 32]);

        let b0 = zstd::bulk::compress(&payload[..512], 3).unwrap();
        let b1 = zstd::bulk::compress(&payload[512..], 3).unwrap();
        blocked.extend_from_slice(b"NCZBLOCK");
        blocked.extend_from_slice(&[2, 1, 0, 9]); // ver=2, type=1, unused=0, exp=9 (512B)
        blocked.extend_from_slice(&2u32.to_le_bytes()); // num_blocks = 2
        blocked.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        blocked.extend_from_slice(&u32::try_from(b0.len()).unwrap().to_le_bytes());
        blocked.extend_from_slice(&u32::try_from(b1.len()).unwrap().to_le_bytes());
        blocked.extend_from_slice(&b0);
        blocked.extend_from_slice(&b1);

        let ncz_b = Ncz::parse(&blocked).unwrap();
        assert!(matches!(ncz_b.compression, NczCompression::Block { .. }));
        // Cross-block read spanning block 0 and block 1.
        let mut cross = vec![0u8; 200];
        ncz_b
            .read_decompressed_range(&blocked, NCZ_HEADER_SIZE as u64 + 450, &mut cross)
            .unwrap();
        assert_eq!(cross, payload[450..650]);
    }
}
