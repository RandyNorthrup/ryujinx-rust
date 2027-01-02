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

use std::collections::HashMap;
use std::io::{Read, Write};
use std::ops::RangeInclusive;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use super::nsp::{has_extension, open_entry};
use crate::crypto::aes128_ctr;
use crate::fs::{FsError, PartitionEntry, PartitionFileSystem, read_u32, read_u64};

/// Size of the uncompressed NCA header prefix in every NCZ file (`16 KiB`).
pub const NCZ_HEADER_SIZE: usize = 0x4000;
const NCZ_SECTION_MAGIC: &[u8; 8] = b"NCZSECTN";
const NCZ_BLOCK_MAGIC: &[u8; 8] = b"NCZBLOCK";
/// Size of one section descriptor in the `NCZSECTN` table.
const NCZ_SECTION_ENTRY_SIZE: usize = 0x40;
/// Block-size exponents the `NCZBLOCK` format allows (16 KiB to 4 GiB).
const NCZ_BLOCK_EXPONENTS: RangeInclusive<u8> = 14..=32;
const ZSTD_FRAME_MAGIC: [u8; 4] = [0x28, 0xB5, 0x2F, 0xFD];
/// Upper bound on the decompressed bytes one [`Ncz`] keeps cached.
const NCZ_BLOCK_CACHE_BYTES: usize = 32 * 1024 * 1024;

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

/// Allocates a zeroed buffer, reporting failure instead of aborting when a
/// header asks for more memory than the host has.
fn try_zeroed(len: usize) -> Result<Vec<u8>, NszError> {
    let mut buf = Vec::new();
    buf.try_reserve_exact(len)
        .map_err(|_| NszError::MalformedNcz)?;
    buf.resize(len, 0);
    Ok(buf)
}

/// Decompresses one Zstd `NCZBLOCK` block that must yield `expected` bytes.
fn decompress_block(comp: &[u8], expected: usize) -> Result<Vec<u8>, NszError> {
    const MAX_INITIAL_RESERVE: usize = 16 * 1024 * 1024;
    // Check the size the frame declares before allocating for it.
    if let Ok(Some(declared)) = zstd::zstd_safe::get_frame_content_size(comp) {
        if declared != expected as u64 {
            return Err(NszError::MalformedNcz);
        }
    }
    let mut block = Vec::new();
    block
        .try_reserve_exact(expected.min(MAX_INITIAL_RESERVE))
        .map_err(|_| NszError::MalformedNcz)?;
    let limit = u64::try_from(expected)
        .unwrap_or(u64::MAX)
        .saturating_add(1);
    let mut reader = std::io::Read::take(
        zstd::stream::read::Decoder::new(comp).map_err(|e| NszError::Zstd(e.to_string()))?,
        limit,
    );
    std::io::Read::read_to_end(&mut reader, &mut block)
        .map_err(|e| NszError::Zstd(e.to_string()))?;
    if block.len() != expected {
        return Err(NszError::MalformedNcz);
    }
    Ok(block)
}

/// Stored form of one `NCZBLOCK` block.
enum StoredBlock<'a> {
    /// Uncompressed bytes, already trimmed to the block's decompressed length.
    Literal(&'a [u8]),
    /// A Zstd frame.
    Zstd {
        comp: &'a [u8],
        decompressed_len: usize,
    },
}

/// Least-recently-used cache of decompressed `NCZBLOCK` blocks, bounded by
/// [`NCZ_BLOCK_CACHE_BYTES`].
#[derive(Debug, Default)]
struct NczBlockCache {
    /// Block index to its bytes and the `clock` value of its last use.
    blocks: HashMap<usize, (Arc<Vec<u8>>, u64)>,
    bytes: usize,
    clock: u64,
    #[cfg(test)]
    decompressions: usize,
}

impl NczBlockCache {
    fn get(&mut self, index: usize) -> Option<Arc<Vec<u8>>> {
        self.clock += 1;
        let (block, last_use) = self.blocks.get_mut(&index)?;
        *last_use = self.clock;
        Some(Arc::clone(block))
    }

    fn insert(&mut self, index: usize, block: Arc<Vec<u8>>) {
        #[cfg(test)]
        {
            self.decompressions += 1;
        }
        // Another reader may have cached the same block in the meantime.
        if block.len() > NCZ_BLOCK_CACHE_BYTES || self.blocks.contains_key(&index) {
            return;
        }
        while self.bytes + block.len() > NCZ_BLOCK_CACHE_BYTES {
            let oldest = self
                .blocks
                .iter()
                .min_by_key(|(_, (_, last_use))| *last_use)
                .map(|(&oldest, _)| oldest);
            let Some((evicted, _)) = oldest.and_then(|oldest| self.blocks.remove(&oldest)) else {
                break;
            };
            self.bytes -= evicted.len();
        }
        self.clock += 1;
        self.bytes += block.len();
        self.blocks.insert(index, (block, self.clock));
    }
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
    /// Recently decompressed blocks, shared by all clones of this `Ncz`.
    block_cache: Arc<Mutex<NczBlockCache>>,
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
        if count > (ncz_data.len() - cursor) / NCZ_SECTION_ENTRY_SIZE {
            return Err(NszError::MalformedNcz);
        }

        let mut sections = Vec::new();
        sections
            .try_reserve_exact(count)
            .map_err(|_| NszError::MalformedNcz)?;
        let mut max_end = NCZ_HEADER_SIZE as u64;
        for _ in 0..count {
            let entry = ncz_data
                .get(cursor..cursor + NCZ_SECTION_ENTRY_SIZE)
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
            cursor += NCZ_SECTION_ENTRY_SIZE;
        }

        let compression = if ncz_data.get(cursor..cursor + 8) == Some(NCZ_BLOCK_MAGIC.as_slice()) {
            let hdr = ncz_data
                .get(cursor..cursor + 24)
                .ok_or(NszError::MalformedNcz)?;
            let exp = hdr[11];
            if !NCZ_BLOCK_EXPONENTS.contains(&exp) {
                return Err(NszError::MalformedNcz);
            }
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

            // `num_blocks` is bounded by the size table just read.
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
            block_cache: Arc::default(),
        })
    }

    fn lock_block_cache(&self) -> MutexGuard<'_, NczBlockCache> {
        // A panic in another reader leaves at worst a stale byte count, so the
        // cache stays usable.
        self.block_cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Locates `NCZBLOCK` block `index`, or fails if it lies outside `blocks`
    /// or past `decompressed_size`.
    fn stored_block<'a>(
        ncz_data: &'a [u8],
        blocks: &[(usize, usize)],
        block_size: usize,
        decompressed_size: u64,
        index: usize,
    ) -> Result<StoredBlock<'a>, NszError> {
        let &(file_off, comp_len) = blocks.get(index).ok_or(NszError::MalformedNcz)?;
        let comp = file_off
            .checked_add(comp_len)
            .and_then(|end| ncz_data.get(file_off..end))
            .ok_or(NszError::MalformedNcz)?;
        let block_start = (index as u64).saturating_mul(block_size as u64);
        let decompressed_len = usize::try_from(
            decompressed_size
                .saturating_sub(block_start)
                .min(block_size as u64),
        )
        .map_err(|_| NszError::MalformedNcz)?;
        if decompressed_len == 0 && comp_len != 0 {
            return Err(NszError::MalformedNcz);
        }
        // Uncompressed literal block fallback per NCZBLOCK spec, including
        // final tail blocks whose uncompressed length < block_size.
        if comp_len == block_size
            || (comp_len == decompressed_len && !comp.starts_with(&ZSTD_FRAME_MAGIC))
        {
            return Ok(StoredBlock::Literal(&comp[..decompressed_len]));
        }
        Ok(StoredBlock::Zstd {
            comp,
            decompressed_len,
        })
    }

    /// Returns the decompressed bytes of Zstd block `index`, from the cache when
    /// it was read recently.
    fn cached_block(
        &self,
        index: usize,
        comp: &[u8],
        decompressed_len: usize,
    ) -> Result<Arc<Vec<u8>>, NszError> {
        let cached = self.lock_block_cache().get(index);
        if let Some(block) = cached {
            return Ok(block);
        }
        // Decompress without the lock so readers of other blocks can proceed.
        let block = Arc::new(decompress_block(comp, decompressed_len)?);
        self.lock_block_cache().insert(index, Arc::clone(&block));
        Ok(block)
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
                    let decompressed;
                    let block = match Self::stored_block(
                        ncz_data,
                        blocks,
                        *block_size,
                        *decompressed_size,
                        blk_idx,
                    )? {
                        StoredBlock::Literal(bytes) => bytes,
                        StoredBlock::Zstd {
                            comp,
                            decompressed_len,
                        } => {
                            decompressed = self.cached_block(blk_idx, comp, decompressed_len)?;
                            decompressed.as_slice()
                        }
                    };
                    let take = block.len().saturating_sub(blk_in).min(out.len() - dst_pos);
                    if take == 0 {
                        return Err(NszError::MalformedNcz);
                    }
                    out[dst_pos..dst_pos + take].copy_from_slice(&block[blk_in..blk_in + take]);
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
                for blk_idx in 0..blocks.len() {
                    let decompressed;
                    let block = match Self::stored_block(
                        ncz_data,
                        blocks,
                        *block_size,
                        *decompressed_size,
                        blk_idx,
                    )? {
                        StoredBlock::Literal(bytes) => bytes,
                        StoredBlock::Zstd {
                            comp,
                            decompressed_len,
                        } => {
                            // Each block is visited once, so bypass the cache.
                            decompressed = decompress_block(comp, decompressed_len)?;
                            decompressed.as_slice()
                        }
                    };
                    out.write_all(block)
                        .map_err(|e| NszError::Zstd(e.to_string()))?;
                    written = written.saturating_add(block.len() as u64);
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
    /// Returns [`NszError`] if `length` runs past the NCA or decompression fails.
    pub fn reconstruct_nca_prefix(
        &self,
        ncz_data: &[u8],
        length: usize,
    ) -> Result<Vec<u8>, NszError> {
        if length as u64 > self.uncompressed_size {
            return Err(NszError::MalformedNcz);
        }
        let mut buf = try_zeroed(length)?;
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
        open_entry(&self.pfs, data, name)
    }

    /// Opens an NCA by its canonical `<id>.nca` name, falling back to `<id>.ncz`.
    /// Returns `(is_ncz, bytes)`.
    #[must_use]
    pub fn open_nca_or_ncz<'a>(&self, data: &'a [u8], nca_name: &str) -> Option<(bool, &'a [u8])> {
        if let Some(raw) = self.open(data, nca_name) {
            return Some((false, raw));
        }
        let compressed_name = nca_name
            .strip_suffix(".nca")
            .map(|stem| format!("{stem}.ncz"))?;
        self.open(data, &compressed_name).map(|raw| (true, raw))
    }

    /// Iterates `.nca` and `.ncz` entries.
    pub fn nca_entries(&self) -> impl Iterator<Item = &PartitionEntry> {
        self.pfs
            .entries()
            .iter()
            .filter(|e| has_extension(&e.name, "nca") || has_extension(&e.name, "ncz"))
    }

    /// Iterates `.tik` ticket entries.
    pub fn ticket_entries(&self) -> impl Iterator<Item = &PartitionEntry> {
        self.pfs
            .entries()
            .iter()
            .filter(|e| has_extension(&e.name, "tik"))
    }
}

#[cfg(test)]
mod tests {
    use super::{
        NCZ_BLOCK_CACHE_BYTES, NCZ_HEADER_SIZE, Ncz, NczBlockCache, NczCompression, Nsz, NszError,
    };
    use std::sync::Arc;

    /// Builds an `.ncz` with one unencrypted section and the given stored
    /// `NCZBLOCK` blocks.
    fn build_blocked(exp: u8, decompressed_size: u64, blocks: &[&[u8]]) -> Vec<u8> {
        let mut out = vec![0xBBu8; NCZ_HEADER_SIZE];
        out.extend_from_slice(b"NCZSECTN");
        out.extend_from_slice(&1u64.to_le_bytes());
        out.extend_from_slice(&(NCZ_HEADER_SIZE as u64).to_le_bytes());
        out.extend_from_slice(&decompressed_size.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes()); // crypto_type = None
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&[0u8; 32]); // key + counter
        out.extend_from_slice(b"NCZBLOCK");
        out.extend_from_slice(&[2, 1, 0, exp]); // ver=2, type=1, unused=0
        out.extend_from_slice(&u32::try_from(blocks.len()).unwrap().to_le_bytes());
        out.extend_from_slice(&decompressed_size.to_le_bytes());
        for block in blocks {
            out.extend_from_slice(&u32::try_from(block.len()).unwrap().to_le_bytes());
        }
        for block in blocks {
            out.extend_from_slice(block);
        }
        out
    }

    fn pattern(len: u32) -> Vec<u8> {
        (0..len).map(|i| u8::try_from(i % 251).unwrap()).collect()
    }

    fn decompressions(ncz: &Ncz) -> usize {
        ncz.lock_block_cache().decompressions
    }

    #[test]
    fn round_trips_solid_and_block_ncz_streams() {
        // Synthetic NCZ payload after the 0x4000 header.
        let payload = pattern(24 * 1024);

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

        // 2. NCZBLOCK random-access NCZ (16 KiB block plus an 8 KiB tail)
        let b0 = zstd::bulk::compress(&payload[..0x4000], 3).unwrap();
        let b1 = zstd::bulk::compress(&payload[0x4000..], 3).unwrap();
        let blocked = build_blocked(14, payload.len() as u64, &[&b0, &b1]);

        let ncz_b = Ncz::parse(&blocked).unwrap();
        assert!(matches!(ncz_b.compression, NczCompression::Block { .. }));
        // Cross-block read spanning block 0 and block 1.
        let mut cross = vec![0u8; 200];
        ncz_b
            .read_decompressed_range(&blocked, NCZ_HEADER_SIZE as u64 + 0x3F80, &mut cross)
            .unwrap();
        assert_eq!(cross, payload[0x3F80..0x3F80 + 200]);

        let mut streamed = Vec::new();
        let total = ncz_b.decompress_to_writer(&blocked, &mut streamed).unwrap();
        assert_eq!(total, (NCZ_HEADER_SIZE + payload.len()) as u64);
        assert_eq!(&streamed[NCZ_HEADER_SIZE..], &payload[..]);
    }

    #[test]
    fn rejects_section_count_larger_than_the_table() {
        let mut ncz = build_blocked(14, 4, &[b"abcd"]);
        for count in [u64::MAX, u64::MAX / 0x40, 1 << 40, 3] {
            ncz[NCZ_HEADER_SIZE + 8..NCZ_HEADER_SIZE + 16].copy_from_slice(&count.to_le_bytes());
            assert!(
                matches!(Ncz::parse(&ncz), Err(NszError::MalformedNcz)),
                "count {count:#x}"
            );
        }
    }

    #[test]
    fn rejects_block_exponents_outside_the_format_range() {
        for exp in [0, 9, 13, 33, 63, 64, 255] {
            let ncz = build_blocked(exp, 4, &[b"abcd"]);
            assert!(
                matches!(Ncz::parse(&ncz), Err(NszError::MalformedNcz)),
                "exponent {exp}"
            );
        }
        for exp in [14, 20, 31] {
            let ncz = build_blocked(exp, 4, &[b"abcd"]);
            let parsed = Ncz::parse(&ncz).unwrap();
            let mut out = [0u8; 4];
            parsed
                .read_decompressed_range(&ncz, NCZ_HEADER_SIZE as u64, &mut out)
                .unwrap();
            assert_eq!(&out, b"abcd", "exponent {exp}");
        }
    }

    #[test]
    fn rejects_blocks_with_the_wrong_decompressed_size() {
        // A bomb: the frame expands to 1 MiB where the header allows 16 KiB.
        let bomb = zstd::bulk::compress(&vec![0u8; 1024 * 1024], 3).unwrap();
        // A frame shorter than the block it should fill.
        let short = zstd::bulk::compress(&pattern(100), 3).unwrap();
        // The same bomb as a streamed frame, which declares no content size.
        let undeclared = zstd::stream::encode_all(&vec![0u8; 1024 * 1024][..], 3).unwrap();
        for block in [&bomb, &short, &undeclared] {
            let ncz = build_blocked(14, 0x4000, &[block]);
            let parsed = Ncz::parse(&ncz).unwrap();
            let mut out = [0u8; 16];
            assert!(
                parsed
                    .read_decompressed_range(&ncz, NCZ_HEADER_SIZE as u64, &mut out)
                    .is_err()
            );
            assert!(parsed.decompress_to_writer(&ncz, &mut Vec::new()).is_err());
        }
    }

    #[test]
    fn rejects_reads_past_the_decompressed_size() {
        let ncz = build_blocked(14, 4, &[b"abcd"]);
        let parsed = Ncz::parse(&ncz).unwrap();
        let mut out = [0u8; 5];
        assert!(
            parsed
                .read_decompressed_range(&ncz, NCZ_HEADER_SIZE as u64, &mut out)
                .is_err()
        );
        assert!(parsed.reconstruct_nca_prefix(&ncz, usize::MAX).is_err());
        assert_eq!(
            parsed
                .reconstruct_nca_prefix(&ncz, NCZ_HEADER_SIZE + 4)
                .unwrap()[NCZ_HEADER_SIZE..],
            *b"abcd"
        );
    }

    #[test]
    fn repeated_reads_in_one_block_decompress_it_once() {
        const READ: usize = 4 * 1024;
        let payload = pattern(1024 * 1024);
        let comp = zstd::bulk::compress(&payload, 3).unwrap();
        let ncz = build_blocked(20, payload.len() as u64, &[&comp]);
        let parsed = Ncz::parse(&ncz).unwrap();

        for i in 0..100 {
            // Clones share the cache, as `NczSliceRef` clones do in the HLE.
            let reader = parsed.clone();
            let at = i * (READ + 7);
            let mut out = vec![0u8; READ];
            reader
                .read_decompressed_range(&ncz, (NCZ_HEADER_SIZE + at) as u64, &mut out)
                .unwrap();
            assert_eq!(out, payload[at..at + READ], "read {i}");
        }
        assert_eq!(decompressions(&parsed), 1);
    }

    #[test]
    fn literal_blocks_are_read_without_decompressing() {
        let payload = pattern(0x4000 + 100);
        let ncz = build_blocked(
            14,
            payload.len() as u64,
            &[&payload[..0x4000], &payload[0x4000..]],
        );
        let parsed = Ncz::parse(&ncz).unwrap();
        let mut out = vec![0u8; payload.len()];
        parsed
            .read_decompressed_range(&ncz, NCZ_HEADER_SIZE as u64, &mut out)
            .unwrap();
        assert_eq!(out, payload);
        assert_eq!(decompressions(&parsed), 0);
    }

    #[test]
    fn block_cache_evicts_the_least_recently_used_block_within_its_cap() {
        let quarter = NCZ_BLOCK_CACHE_BYTES / 4;
        let mut cache = NczBlockCache::default();
        for index in 0..4 {
            cache.insert(index, Arc::new(vec![0u8; quarter]));
        }
        assert_eq!(cache.bytes, NCZ_BLOCK_CACHE_BYTES);
        assert!(cache.get(0).is_some());
        cache.insert(4, Arc::new(vec![0u8; quarter]));
        assert_eq!(cache.bytes, NCZ_BLOCK_CACHE_BYTES);
        assert!(cache.get(1).is_none());
        for index in [0, 2, 3, 4] {
            assert!(cache.get(index).is_some(), "block {index}");
        }

        // A block larger than the cap must not flush the others.
        cache.insert(5, Arc::new(vec![0u8; NCZ_BLOCK_CACHE_BYTES + 1]));
        assert!(cache.get(5).is_none());
        assert_eq!(cache.blocks.len(), 4);
    }

    #[test]
    fn nsz_entries_match_case_insensitively() {
        let names = b"AB.NCA\0CD.NCZ\0AB.TIK\0";
        let mut nsz = b"PFS0".to_vec();
        nsz.extend_from_slice(&3u32.to_le_bytes());
        nsz.extend_from_slice(&u32::try_from(names.len()).unwrap().to_le_bytes());
        nsz.extend_from_slice(&0u32.to_le_bytes());
        for i in 0..3u32 {
            nsz.extend_from_slice(&u64::from(i).to_le_bytes());
            nsz.extend_from_slice(&1u64.to_le_bytes());
            nsz.extend_from_slice(&(i * 7).to_le_bytes());
            nsz.extend_from_slice(&0u32.to_le_bytes());
        }
        nsz.extend_from_slice(names);
        nsz.extend_from_slice(b"123");

        let parsed = Nsz::read(&nsz).unwrap();
        assert_eq!(parsed.nca_entries().count(), 2);
        assert_eq!(parsed.ticket_entries().count(), 1);
        assert_eq!(
            parsed.open_nca_or_ncz(&nsz, "ab.nca"),
            Some((false, &b"1"[..]))
        );
        assert_eq!(
            parsed.open_nca_or_ncz(&nsz, "cd.nca"),
            Some((true, &b"2"[..]))
        );
    }
}
