// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! On-disk shader cache storage for guest code.
//!
//! Manages a table-of-contents (TOC) file and a data file that store
//! guest shader code and constant buffer data.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::Arc;

use ryujinx_common::hash::Hash128;

use super::binary_serializer::BinarySerializer;
use super::disk_cache_common;
use super::{DiskCacheLoadError, DiskCacheLoadResult, GuestCodeAndCbData};

const TOC_MAGIC: u32 =
    b'T' as u32 | ((b'O' as u32) << 8) | ((b'C' as u32) << 16) | ((b'G' as u32) << 24);
const VERSION_MAJOR: u16 = 1;
const VERSION_MINOR: u16 = 1;
const VERSION_PACKED: u32 = ((VERSION_MAJOR as u32) << 16) | VERSION_MINOR as u32;

const TOC_FILE_NAME: &str = "guest.toc";
const DATA_FILE_NAME: &str = "guest.data";

/// TOC (table of contents) file header.
#[derive(Clone, Copy)]
#[repr(C)]
struct TocHeader {
    magic: u32,
    version: u32,
    padding: u32,
    modifications_count: u32,
    reserved: u64,
    reserved2: u64,
}

/// TOC (table of contents) file entry.
#[derive(Clone, Copy)]
#[repr(C)]
struct TocEntry {
    offset: u32,
    code_size: u32,
    cb1_data_size: u32,
    hash: u32,
}

/// Memory-cached TOC entry.
#[derive(Clone)]
struct TocMemoryEntry {
    offset: u32,
    code_size: u32,
    cb1_data_size: u32,
    index: usize,
}

// ---------------------------------------------------------------------------
// Inline POD read/write helpers (avoids BinarySerializer borrow issues with File)
// ---------------------------------------------------------------------------

fn read_pod<T: Copy>(f: &mut File) -> Result<T, DiskCacheLoadError> {
    let size = core::mem::size_of::<T>();
    // Safety: T is Copy (POD-like), zero-init then overwrite.
    let mut val = unsafe { core::mem::zeroed::<T>() };
    let buf = unsafe {
        core::slice::from_raw_parts_mut(core::ptr::from_mut(&mut val).cast::<u8>(), size)
    };
    f.read_exact(buf)
        .map_err(|_| DiskCacheLoadResult::FileCorruptedGeneric)?;
    Ok(val)
}

fn try_read_pod<T: Copy>(f: &mut File) -> Result<Option<T>, DiskCacheLoadError> {
    let size = core::mem::size_of::<T>();
    let mut val = unsafe { core::mem::zeroed::<T>() };
    let buf = unsafe {
        core::slice::from_raw_parts_mut(core::ptr::from_mut(&mut val).cast::<u8>(), size)
    };
    match f.read_exact(buf) {
        Ok(()) => Ok(Some(val)),
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => Ok(None),
        Err(_) => Err(DiskCacheLoadResult::FileCorruptedGeneric.into()),
    }
}

fn write_pod<T: Copy>(f: &mut File, data: &T) -> Result<(), DiskCacheLoadError> {
    let size = core::mem::size_of::<T>();
    let buf = unsafe { core::slice::from_raw_parts(core::ptr::from_ref(data).cast::<u8>(), size) };
    f.write_all(buf).map_err(|_| io_err())
}

fn io_err() -> DiskCacheLoadError {
    DiskCacheLoadResult::FileCorruptedGeneric.into()
}

/// On-disk shader cache storage for guest code.
///
/// Stores guest shader code and CB1 data in a pair of files (TOC + data).
/// Provides deduplication via hash-based lookup.
pub struct DiskCacheGuestStorage {
    base_path: PathBuf,
    toc: Option<HashMap<u32, Vec<TocMemoryEntry>>>,
    toc_modifications_count: u32,
    cache: Option<Vec<Option<(Arc<[u8]>, Vec<u8>)>>>,
}

impl DiskCacheGuestStorage {
    /// Creates a new disk cache guest storage.
    pub fn new(base_path: impl Into<PathBuf>) -> Self {
        Self {
            base_path: base_path.into(),
            toc: None,
            toc_modifications_count: 0,
            cache: None,
        }
    }

    /// Checks if the TOC file exists.
    #[must_use]
    pub fn toc_file_exists(&self) -> bool {
        self.base_path.join(TOC_FILE_NAME).exists()
    }

    /// Checks if the data file exists.
    #[must_use]
    pub fn data_file_exists(&self) -> bool {
        self.base_path.join(DATA_FILE_NAME).exists()
    }

    /// Opens the guest cache TOC file for reading.
    ///
    /// # Errors
    /// Returns error if file cannot be opened.
    pub fn open_toc_file_stream(&self) -> Result<File, DiskCacheLoadError> {
        disk_cache_common::open_file(&self.base_path, TOC_FILE_NAME, false)
    }

    /// Opens the guest cache data file for reading.
    ///
    /// # Errors
    /// Returns error if file cannot be opened.
    pub fn open_data_file_stream(&self) -> Result<File, DiskCacheLoadError> {
        disk_cache_common::open_file(&self.base_path, DATA_FILE_NAME, false)
    }

    /// Clears all content from the guest cache files.
    ///
    /// # Errors
    /// Returns error if files cannot be opened or truncated.
    pub fn clear_cache(&self) -> Result<(), DiskCacheLoadError> {
        let toc = disk_cache_common::open_file(&self.base_path, TOC_FILE_NAME, true)?;
        let data = disk_cache_common::open_file(&self.base_path, DATA_FILE_NAME, true)?;
        toc.set_len(0).map_err(|_| io_err())?;
        data.set_len(0).map_err(|_| io_err())?;
        Ok(())
    }

    /// Loads a guest shader from file or memory cache.
    ///
    /// # Errors
    /// Returns error if data is corrupted or I/O fails.
    pub fn load_shader(
        &mut self,
        toc_file: &mut File,
        data_file: &mut File,
        index: usize,
    ) -> Result<GuestCodeAndCbData, DiskCacheLoadError> {
        let toc_len = toc_file.seek(SeekFrom::End(0)).map_err(|_| io_err())?;

        let cache_size = std::cmp::max(index + 1, get_shaders_count_from_length(toc_len as i64));
        let cache = self.cache.get_or_insert_with(|| vec![None; cache_size]);
        if cache.len() <= index {
            cache.resize(cache_size, None);
        }

        if let Some((code, cb1)) = &cache[index] {
            return Ok(GuestCodeAndCbData::new(Arc::clone(code), cb1.clone()));
        }

        let header_size = std::mem::size_of::<TocHeader>();
        let entry_size = std::mem::size_of::<TocEntry>();
        let seek_pos = header_size + index * entry_size;
        toc_file
            .seek(SeekFrom::Start(seek_pos as u64))
            .map_err(|_| io_err())?;

        let entry: TocEntry = read_pod(toc_file)?;

        if entry.cb1_data_size > super::MAX_GUEST_CB1_BYTES
            || entry.code_size > super::MAX_GUEST_CODE_BYTES
        {
            return Err(DiskCacheLoadResult::FileCorruptedInvalidLength.into());
        }

        let data_len = data_file.seek(SeekFrom::End(0)).map_err(|_| io_err())?;
        if u64::from(entry.offset) >= data_len {
            return Err(io_err());
        }

        data_file
            .seek(SeekFrom::Start(u64::from(entry.offset)))
            .map_err(|_| io_err())?;

        let mut cb1_data = vec![0u8; entry.cb1_data_size as usize];
        data_file.read_exact(&mut cb1_data).map_err(|_| io_err())?;

        let mut guest_code = vec![0u8; entry.code_size as usize];
        BinarySerializer::<File>::read_compressed(data_file, &mut guest_code)
            .map_err(|_| io_err())?;

        let guest_code: Arc<[u8]> = Arc::from(guest_code);
        let cache = self.cache.as_mut().unwrap();
        cache[index] = Some((Arc::clone(&guest_code), cb1_data.clone()));

        Ok(GuestCodeAndCbData::new(guest_code, cb1_data))
    }

    /// Clears guest code memory cache, forcing future loads from file.
    pub fn clear_memory_cache(&mut self) {
        self.cache = None;
    }

    /// Adds a guest shader to the cache.
    ///
    /// If the shader is already cached, the existing index is returned.
    ///
    /// # Errors
    /// Returns error on I/O failure.
    pub fn add_shader(
        &mut self,
        data: &[u8],
        cb1_data: &[u8],
    ) -> Result<usize, DiskCacheLoadError> {
        let mut toc_file = disk_cache_common::open_file(&self.base_path, TOC_FILE_NAME, true)?;
        let mut data_file = disk_cache_common::open_file(&self.base_path, DATA_FILE_NAME, true)?;

        let mut header = self.load_or_create_toc(&mut toc_file)?;
        let hash = calc_hash_pair(data, cb1_data);

        if let Some(list) = self.toc.as_ref().and_then(|t| t.get(&hash)) {
            for entry in list {
                if data.len() != entry.code_size as usize
                    || cb1_data.len() != entry.cb1_data_size as usize
                {
                    continue;
                }

                data_file
                    .seek(SeekFrom::Start(u64::from(entry.offset)))
                    .map_err(|_| io_err())?;

                let mut cached_cb1 = vec![0u8; entry.cb1_data_size as usize];
                data_file
                    .read_exact(&mut cached_cb1)
                    .map_err(|_| io_err())?;

                let mut cached_code = vec![0u8; entry.code_size as usize];
                BinarySerializer::<File>::read_compressed(&mut data_file, &mut cached_code)
                    .map_err(|_| io_err())?;

                if data == cached_code.as_slice() && cb1_data == cached_cb1.as_slice() {
                    return Ok(entry.index);
                }
            }
        }

        self.write_new_entry(
            &mut toc_file,
            &mut data_file,
            &mut header,
            data,
            cb1_data,
            hash,
        )
    }

    /// Loads or creates the TOC.
    fn load_or_create_toc(&mut self, toc_file: &mut File) -> Result<TocHeader, DiskCacheLoadError> {
        toc_file.seek(SeekFrom::Start(0)).map_err(|_| io_err())?;

        let header: Option<TocHeader> = try_read_pod(toc_file)?;
        let mut header = match header {
            Some(h) if h.magic == TOC_MAGIC && h.version == VERSION_PACKED => h,
            _ => return create_toc(toc_file),
        };

        if self.toc.is_none() || header.modifications_count != self.toc_modifications_count {
            if !self.load_toc_entries(toc_file)? {
                header = create_toc(toc_file)?;
                return Ok(header);
            }
            self.toc_modifications_count = header.modifications_count;
        }

        Ok(header)
    }

    /// Reads all TOC entries from the file.
    fn load_toc_entries(&mut self, toc_file: &mut File) -> Result<bool, DiskCacheLoadError> {
        let mut toc = HashMap::new();
        let mut index = 0usize;

        let file_len = toc_file.seek(SeekFrom::End(0)).map_err(|_| io_err())?;
        toc_file
            .seek(SeekFrom::Start(std::mem::size_of::<TocHeader>() as u64))
            .map_err(|_| io_err())?;

        while toc_file.stream_position().unwrap_or(file_len) < file_len {
            if let Some(e) = try_read_pod::<TocEntry>(toc_file)? {
                toc.entry(e.hash)
                    .or_insert_with(Vec::new)
                    .push(TocMemoryEntry {
                        offset: e.offset,
                        code_size: e.code_size,
                        cb1_data_size: e.cb1_data_size,
                        index,
                    });
                index += 1;
            } else {
                self.toc = Some(toc);
                return Ok(false);
            }
        }

        self.toc = Some(toc);
        Ok(true)
    }

    /// Writes a new guest code entry.
    fn write_new_entry(
        &mut self,
        toc_file: &mut File,
        data_file: &mut File,
        header: &mut TocHeader,
        data: &[u8],
        cb1_data: &[u8],
        hash: u32,
    ) -> Result<usize, DiskCacheLoadError> {
        data_file.seek(SeekFrom::End(0)).map_err(|_| io_err())?;
        let data_offset = data_file.stream_position().map_err(|_| io_err())? as u32;

        data_file.write_all(cb1_data).map_err(|_| io_err())?;
        BinarySerializer::<File>::write_compressed(
            data_file,
            data,
            disk_cache_common::get_compression_algorithm(),
        )
        .map_err(|_| io_err())?;

        header.modifications_count += 1;
        self.toc_modifications_count = header.modifications_count;

        // Rewrite header
        toc_file.seek(SeekFrom::Start(0)).map_err(|_| io_err())?;
        write_pod(toc_file, header)?;

        // Append entry at end of TOC
        toc_file.seek(SeekFrom::End(0)).map_err(|_| io_err())?;
        let toc_pos = toc_file.stream_position().map_err(|_| io_err())?;
        let index = ((toc_pos as usize) - std::mem::size_of::<TocHeader>())
            / std::mem::size_of::<TocEntry>();

        let entry = TocEntry {
            offset: data_offset,
            code_size: data.len() as u32,
            cb1_data_size: cb1_data.len() as u32,
            hash,
        };
        write_pod(toc_file, &entry)?;

        let toc = self.toc.get_or_insert_with(HashMap::new);
        toc.entry(hash).or_default().push(TocMemoryEntry {
            offset: data_offset,
            code_size: data.len() as u32,
            cb1_data_size: cb1_data.len() as u32,
            index,
        });

        Ok(index)
    }
}

/// Creates a new TOC file with a fresh header.
fn create_toc(toc_file: &mut File) -> Result<TocHeader, DiskCacheLoadError> {
    let header = TocHeader {
        magic: TOC_MAGIC,
        version: VERSION_PACKED,
        padding: 0,
        modifications_count: 0,
        reserved: 0,
        reserved2: 0,
    };

    let len = toc_file.seek(SeekFrom::End(0)).map_err(|_| io_err())?;
    if len > 0 {
        toc_file.seek(SeekFrom::Start(0)).map_err(|_| io_err())?;
        toc_file.set_len(0).map_err(|_| io_err())?;
    }

    write_pod(toc_file, &header)?;
    Ok(header)
}

/// Calculates the shaders count from the TOC file length.
fn get_shaders_count_from_length(length: i64) -> usize {
    let header_size = std::mem::size_of::<TocHeader>() as i64;
    let entry_size = std::mem::size_of::<TocEntry>() as i64;
    ((length - header_size) / entry_size).max(0) as usize
}

/// Calculates hash for code + CB1 data pair.
fn calc_hash_pair(data: &[u8], data2: &[u8]) -> u32 {
    calc_hash(data2).wrapping_mul(23) ^ calc_hash(data)
}

/// Calculates hash for a byte slice.
fn calc_hash(data: &[u8]) -> u32 {
    Hash128::compute(data).low as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::atomic::{AtomicU64, Ordering};

    fn temp_dir() -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "ryujinx_guest_storage_test_{}_{}",
            std::process::id(),
            id
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn cleanup(path: &std::path::Path) {
        let _ = std::fs::remove_dir_all(path);
    }

    #[test]
    fn add_and_load_shader() {
        let dir = temp_dir();
        let mut storage = DiskCacheGuestStorage::new(dir.clone());

        let code = b"shader_code_data";
        let cb1 = b"cb1_stuff";

        let idx = storage.add_shader(code, cb1).unwrap();
        assert_eq!(idx, 0);

        let mut toc = storage.open_toc_file_stream().unwrap();
        let mut data = storage.open_data_file_stream().unwrap();
        let loaded = storage.load_shader(&mut toc, &mut data, 0).unwrap();

        assert_eq!(loaded.code.as_ref(), code);
        assert_eq!(loaded.cb1_data.as_slice(), cb1);

        // Reloading the same shader index hits the memory cache and shares the Arc.
        let loaded_again = storage.load_shader(&mut toc, &mut data, 0).unwrap();
        assert!(Arc::ptr_eq(&loaded.code, &loaded_again.code));

        cleanup(&dir);
    }

    #[test]
    fn deduplication() {
        let dir = temp_dir();
        let mut storage = DiskCacheGuestStorage::new(dir.clone());

        let code = b"same_shader";
        let cb1 = b"same_cb1";

        let idx1 = storage.add_shader(code, cb1).unwrap();
        let idx2 = storage.add_shader(code, cb1).unwrap();
        assert_eq!(idx1, idx2, "duplicate shader should return same index");

        cleanup(&dir);
    }

    #[test]
    fn multiple_shaders() {
        let dir = temp_dir();
        let mut storage = DiskCacheGuestStorage::new(dir.clone());

        let idx0 = storage.add_shader(b"code_a", b"cb1_a").unwrap();
        let idx1 = storage.add_shader(b"code_b", b"cb1_b").unwrap();
        assert_eq!(idx0, 0);
        assert_eq!(idx1, 1);

        let mut toc = storage.open_toc_file_stream().unwrap();
        let mut data = storage.open_data_file_stream().unwrap();

        let loaded0 = storage.load_shader(&mut toc, &mut data, 0).unwrap();
        assert_eq!(loaded0.code.as_ref(), b"code_a");
        assert_eq!(loaded0.cb1_data.as_slice(), b"cb1_a");

        let loaded1 = storage.load_shader(&mut toc, &mut data, 1).unwrap();
        assert_eq!(loaded1.code.as_ref(), b"code_b");
        assert_eq!(loaded1.cb1_data.as_slice(), b"cb1_b");

        cleanup(&dir);
    }

    #[test]
    fn clear_memory_cache_forces_reload() {
        let dir = temp_dir();
        let mut storage = DiskCacheGuestStorage::new(dir.clone());

        storage.add_shader(b"code", b"cb1").unwrap();

        let mut toc = storage.open_toc_file_stream().unwrap();
        let mut data = storage.open_data_file_stream().unwrap();
        let _ = storage.load_shader(&mut toc, &mut data, 0).unwrap();

        storage.clear_memory_cache();
        assert!(storage.cache.is_none());

        let mut toc = storage.open_toc_file_stream().unwrap();
        let mut data = storage.open_data_file_stream().unwrap();
        let loaded = storage.load_shader(&mut toc, &mut data, 0).unwrap();
        assert_eq!(loaded.code.as_ref(), b"code");

        cleanup(&dir);
    }

    #[test]
    fn toc_and_data_file_exist() {
        let dir = temp_dir();
        let mut storage = DiskCacheGuestStorage::new(dir.clone());

        assert!(!storage.toc_file_exists());
        assert!(!storage.data_file_exists());

        storage.add_shader(b"x", b"y").unwrap();

        assert!(storage.toc_file_exists());
        assert!(storage.data_file_exists());

        cleanup(&dir);
    }
}
