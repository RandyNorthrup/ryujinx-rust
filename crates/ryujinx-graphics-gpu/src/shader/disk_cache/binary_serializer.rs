//! Binary serializer for structured disk cache I/O with optional compression.

use std::io::{self, Read, Write};

use flate2::Compression;
use flate2::read::DeflateDecoder;
use flate2::write::DeflateEncoder;

use crate::shader::disk_cache::CompressionAlgorithm;
use crate::shader::disk_cache::DiskCacheLoadError;
use crate::shader::disk_cache::DiskCacheLoadResult;

/// Binary data serializer that wraps a stream and provides typed read/write
/// operations with optional compression.
pub struct BinarySerializer<S> {
    /// Underlying stream.
    stream: S,
}

// ---------------------------------------------------------------------------
// Read helpers
// ---------------------------------------------------------------------------

impl<S: Read> BinarySerializer<S> {
    /// Creates a new binary serializer for reading.
    pub const fn new_reader(stream: S) -> Self {
        Self { stream }
    }

    /// Reads a `T` from the stream (raw bytes, little-endian layout).
    ///
    /// # Safety contract
    /// `T` must be a plain-old-data type where any bit pattern is valid
    /// (e.g. primitives, `#[repr(C)]` structs of primitives). The caller
    /// guarantees that the stream contains a valid `T`.
    ///
    /// # Errors
    /// Returns `io::Error` if reading fails.
    pub fn read_pod<T: Copy>(&mut self) -> io::Result<T> {
        let size = core::mem::size_of::<T>();
        // Safety: `T: Copy` and we fully initialize via `read_exact`.
        let mut val = core::mem::MaybeUninit::<T>::uninit();
        let buf = unsafe { core::slice::from_raw_parts_mut(val.as_mut_ptr().cast::<u8>(), size) };
        self.stream.read_exact(buf)?;
        Ok(unsafe { val.assume_init() })
    }

    /// Tries to read a `T`. Returns `Ok(None)` if not enough bytes remain.
    ///
    /// # Errors
    /// Returns `io::Error` on I/O failures other than unexpected EOF.
    pub fn try_read_pod<T: Copy>(&mut self) -> io::Result<Option<T>> {
        let size = core::mem::size_of::<T>();
        let mut val = core::mem::MaybeUninit::<T>::uninit();
        let buf = unsafe { core::slice::from_raw_parts_mut(val.as_mut_ptr().cast::<u8>(), size) };
        match self.stream.read_exact(buf) {
            Ok(()) => Ok(Some(unsafe { val.assume_init() })),
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// Reads a value prefixed with a `u32` magic and `i32` size, validating both.
    ///
    /// # Errors
    /// Returns `DiskCacheLoadError` if magic mismatches or size exceeds `T`.
    pub fn read_with_magic_and_size<T: Copy>(
        &mut self,
        expected_magic: u32,
    ) -> Result<T, DiskCacheLoadError> {
        let actual_magic: u32 = self
            .read_pod()
            .map_err(|_| DiskCacheLoadResult::FileCorruptedGeneric)?;
        let size: i32 = self
            .read_pod()
            .map_err(|_| DiskCacheLoadResult::FileCorruptedGeneric)?;

        if actual_magic != expected_magic {
            return Err(DiskCacheLoadResult::FileCorruptedInvalidMagic.into());
        }

        let t_size = core::mem::size_of::<T>();
        if (size as usize) > t_size {
            return Err(DiskCacheLoadResult::FileCorruptedInvalidLength.into());
        }

        // Zero the full buffer first, then read stored bytes into prefix.
        // Handles backward compatibility when new fields are added to T.
        let mut val = core::mem::MaybeUninit::<T>::zeroed();
        let buf = unsafe {
            core::slice::from_raw_parts_mut(val.as_mut_ptr().cast::<u8>(), size as usize)
        };
        self.stream
            .read_exact(buf)
            .map_err(|_| DiskCacheLoadResult::FileCorruptedGeneric)?;
        Ok(unsafe { val.assume_init() })
    }

    /// Reads compressed data from a stream (static one-shot helper).
    ///
    /// Reads a [`CompressionAlgorithm`] byte, then decompresses into `buf`.
    ///
    /// # Errors
    /// Returns `io::Error` on read failure.
    pub fn read_compressed(stream: &mut S, buf: &mut [u8]) -> io::Result<()> {
        let mut algo_byte = [0u8; 1];
        stream.read_exact(&mut algo_byte)?;
        let algo: CompressionAlgorithm = unsafe { core::mem::transmute(algo_byte[0]) };

        match algo {
            CompressionAlgorithm::None => {
                stream.read_exact(buf)?;
            }
            CompressionAlgorithm::Deflate => {
                let mut decoder = DeflateDecoder::new(stream.by_ref());
                decoder.read_exact(buf)?;
            }
            CompressionAlgorithm::Brotli => {
                let mut decoder = brotli::Decompressor::new(stream.by_ref(), 4096);
                decoder.read_exact(buf)?;
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Write helpers
// ---------------------------------------------------------------------------

impl<S: Write> BinarySerializer<S> {
    /// Creates a new binary serializer for writing.
    pub const fn new_writer(stream: S) -> Self {
        Self { stream }
    }

    /// Writes a `T` to the stream as raw bytes.
    ///
    /// # Errors
    /// Returns `io::Error` if writing fails.
    pub fn write_pod<T: Copy>(&mut self, data: &T) -> io::Result<()> {
        let size = core::mem::size_of::<T>();
        let buf =
            unsafe { core::slice::from_raw_parts(core::ptr::from_ref(data).cast::<u8>(), size) };
        self.stream.write_all(buf)
    }

    /// Writes a value prefixed with a `u32` magic and `i32` size.
    ///
    /// # Errors
    /// Returns `io::Error` if writing fails.
    pub fn write_with_magic_and_size<T: Copy>(&mut self, data: &T, magic: u32) -> io::Result<()> {
        let size = core::mem::size_of::<T>() as i32;
        self.write_pod(&magic)?;
        self.write_pod(&size)?;
        self.write_pod(data)
    }

    /// Compresses and writes data into a stream (static one-shot helper).
    ///
    /// Writes a [`CompressionAlgorithm`] byte, then the compressed data.
    ///
    /// # Errors
    /// Returns `io::Error` on write failure.
    pub fn write_compressed(
        stream: &mut S,
        data: &[u8],
        algorithm: CompressionAlgorithm,
    ) -> io::Result<()> {
        stream.write_all(&[algorithm as u8])?;

        match algorithm {
            CompressionAlgorithm::None => {
                stream.write_all(data)?;
            }
            CompressionAlgorithm::Deflate => {
                let mut encoder = DeflateEncoder::new(stream.by_ref(), Compression::fast());
                encoder.write_all(data)?;
                encoder.finish()?;
            }
            CompressionAlgorithm::Brotli => {
                let mut encoder = brotli::CompressorWriter::new(stream.by_ref(), 4096, 1, 22);
                encoder.write_all(data)?;
                drop(encoder);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn round_trip_pod() {
        let mut buf = Vec::new();
        {
            let mut w = BinarySerializer::new_writer(&mut buf);
            w.write_pod(&42u32).unwrap();
            w.write_pod(&(-7i16)).unwrap();
        }
        let mut r = BinarySerializer::new_reader(Cursor::new(&buf));
        assert_eq!(r.read_pod::<u32>().unwrap(), 42);
        assert_eq!(r.read_pod::<i16>().unwrap(), -7);
    }

    #[test]
    fn round_trip_magic_and_size() {
        let magic = 0xCAFE_BABE;
        let val: [u32; 3] = [1, 2, 3];

        let mut buf = Vec::new();
        {
            let mut w = BinarySerializer::new_writer(&mut buf);
            w.write_with_magic_and_size(&val, magic).unwrap();
        }
        let mut r = BinarySerializer::new_reader(Cursor::new(&buf));
        let got: [u32; 3] = r.read_with_magic_and_size(magic).unwrap();
        assert_eq!(got, [1, 2, 3]);
    }

    #[test]
    fn bad_magic_returns_error() {
        let mut buf = Vec::new();
        {
            let mut w = BinarySerializer::new_writer(&mut buf);
            w.write_with_magic_and_size(&0u32, 0xAAAA).unwrap();
        }
        let mut r = BinarySerializer::new_reader(Cursor::new(&buf));
        let res = r.read_with_magic_and_size::<u32>(0xBBBB);
        assert!(res.is_err());
        assert_eq!(
            res.unwrap_err().result,
            DiskCacheLoadResult::FileCorruptedInvalidMagic
        );
    }

    #[test]
    fn compressed_deflate_round_trip() {
        let data = b"hello compressed world! repeating repeating repeating";
        let mut buf = Vec::new();
        BinarySerializer::write_compressed(&mut buf, data, CompressionAlgorithm::Deflate).unwrap();

        let mut out = vec![0u8; data.len()];
        let mut cursor = Cursor::new(&buf);
        BinarySerializer::read_compressed(&mut cursor, &mut out).unwrap();
        assert_eq!(&out, data);
    }

    #[test]
    fn compressed_none_round_trip() {
        let data = b"plain data";
        let mut buf = Vec::new();
        BinarySerializer::write_compressed(&mut buf, data, CompressionAlgorithm::None).unwrap();

        let mut out = vec![0u8; data.len()];
        let mut cursor = Cursor::new(&buf);
        BinarySerializer::read_compressed(&mut cursor, &mut out).unwrap();
        assert_eq!(&out, &data[..]);
    }

    #[test]
    fn try_read_returns_none_on_empty() {
        let mut r = BinarySerializer::new_reader(Cursor::new(Vec::<u8>::new()));
        assert!(r.try_read_pod::<u32>().unwrap().is_none());
    }

    #[test]
    fn compressed_brotli_round_trip() {
        let data = b"brotli compressed data with some repetition repetition";
        let mut buf = Vec::new();
        BinarySerializer::write_compressed(&mut buf, data, CompressionAlgorithm::Brotli).unwrap();

        let mut out = vec![0u8; data.len()];
        let mut cursor = Cursor::new(&buf);
        BinarySerializer::read_compressed(&mut cursor, &mut out).unwrap();
        assert_eq!(&out, &data[..]);
    }
}
