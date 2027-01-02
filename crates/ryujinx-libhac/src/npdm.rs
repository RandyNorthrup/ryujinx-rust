// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! NPDM (`main.npdm`) parsing.
//!
//! The NPDM is a program's metadata: a `META` header plus two access-control
//! sections, `ACI0` (the actual capabilities granted to the process) and `ACID`
//! (the signed capabilities the program is allowed to request). Each carries the
//! program id, a service-access-control list, and a list of kernel-capability
//! descriptors. Corresponds to C# `LibHac.Loader.Npdm` / Ryujinx `Npdm`.

use crate::fs::{read_u32, read_u64};

const META_MAGIC: &[u8; 4] = b"META";
const ACI0_MAGIC: &[u8; 4] = b"ACI0";
const ACID_MAGIC: &[u8; 4] = b"ACID";

/// Errors from parsing an NPDM.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum NpdmError {
    /// The data ended before a required structure could be read.
    #[error("NPDM data is truncated")]
    Truncated,
    /// A section magic (`META`/`ACI0`) was wrong.
    #[error("NPDM has a bad magic")]
    BadMagic,
}

/// One entry in a service-access-control list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServiceAccess {
    /// Service name (up to 8 ASCII bytes).
    pub name: String,
    /// `true` if the process may host/register this service, `false` if it may
    /// only connect to it.
    pub is_server: bool,
}

/// The `ACI0` section: capabilities actually granted to the process.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Aci0 {
    /// Program id (title id) of the process.
    pub program_id: u64,
    /// Services the process may access.
    pub service_access: Vec<ServiceAccess>,
    /// Raw kernel-capability descriptors.
    pub kernel_capabilities: Vec<u32>,
}

/// The `ACID` section: capabilities the program is signed to request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Acid {
    /// Inclusive lower bound of the permitted program-id range.
    pub program_id_min: u64,
    /// Inclusive upper bound of the permitted program-id range.
    pub program_id_max: u64,
    /// ACID flags.
    pub flags: u32,
    /// Services the program is allowed to access.
    pub service_access: Vec<ServiceAccess>,
    /// Raw kernel-capability descriptors.
    pub kernel_capabilities: Vec<u32>,
}

/// A parsed NPDM.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Npdm {
    /// `true` if the process runs 64-bit (`AArch64`) code.
    pub is_64bit: bool,
    /// Address-space width selector from `META.Flags` bits `[3:1]`:
    /// `0` = 32-bit, `1` = 64-bit legacy (36-bit), `2` = 32-bit without alias,
    /// `3` = 64-bit (39-bit).
    pub address_space_type: u8,
    /// Main-thread priority (0-63).
    pub main_thread_priority: u8,
    /// Default core for the main thread.
    pub main_thread_core: u8,
    /// Main-thread stack size in bytes.
    pub main_thread_stack_size: u32,
    /// Extra system-resource heap size.
    pub system_resource_size: u32,
    /// Metadata version.
    pub version: u32,
    /// Program name (e.g. `Application`).
    pub title_name: String,
    /// Granted capabilities.
    pub aci0: Aci0,
    /// `ACID` section, or `None` if it could not be read.
    pub acid: Option<Acid>,
}

/// Reads a NUL-trimmed fixed-length ASCII field.
fn read_name(data: &[u8], off: usize, len: usize) -> Result<String, NpdmError> {
    let bytes = data
        .get(off..off.checked_add(len).ok_or(NpdmError::Truncated)?)
        .ok_or(NpdmError::Truncated)?;
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    Ok(String::from_utf8_lossy(&bytes[..end]).into_owned())
}

/// Parses a service-access-control blob: a sequence of (control byte, name)
/// entries where the control byte's bit 7 marks a server entry and its low 3
/// bits hold the name length minus one.
fn parse_sac(blob: &[u8]) -> Vec<ServiceAccess> {
    let mut entries = Vec::new();
    let mut off = 0usize;
    while off < blob.len() {
        let control = blob[off];
        off += 1;
        if control == 0 {
            break;
        }
        let len = (control & 0x07) as usize + 1;
        let Some(name_bytes) = blob.get(off..off + len) else {
            break;
        };
        off += len;
        entries.push(ServiceAccess {
            name: String::from_utf8_lossy(name_bytes).into_owned(),
            is_server: control & 0x80 != 0,
        });
    }
    entries
}

/// Parses a kernel-capability blob into its raw u32 descriptors.
fn parse_kac(blob: &[u8]) -> Vec<u32> {
    blob.chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Slices a `(offset, size)` region described by two u32 header fields at
/// `base + off_field` / `base + size_field`, relative to `base`.
fn sub_region(
    data: &[u8],
    base: usize,
    off_field: usize,
    size_field: usize,
) -> Result<&[u8], NpdmError> {
    let off = read_u32(data, base + off_field).ok_or(NpdmError::Truncated)? as usize;
    let size = read_u32(data, base + size_field).ok_or(NpdmError::Truncated)? as usize;
    let start = base.checked_add(off).ok_or(NpdmError::Truncated)?;
    let end = start.checked_add(size).ok_or(NpdmError::Truncated)?;
    data.get(start..end).ok_or(NpdmError::Truncated)
}

impl Npdm {
    /// Parses an NPDM from the start of `data`.
    ///
    /// Only `ACI0` grants capabilities, so an unreadable `ACID` leaves
    /// [`Self::acid`] empty instead of failing the whole file.
    ///
    /// # Errors
    ///
    /// Returns an [`NpdmError`] if the `META` or `ACI0` magic is wrong or their
    /// data is truncated.
    // `aci0`/`acid` are the format's own section names and unavoidably similar.
    #[allow(clippy::similar_names)]
    pub fn read(data: &[u8]) -> Result<Self, NpdmError> {
        if data.get(0..4).ok_or(NpdmError::Truncated)? != META_MAGIC {
            return Err(NpdmError::BadMagic);
        }
        let flags = *data.get(0x0C).ok_or(NpdmError::Truncated)?;
        let main_thread_priority = *data.get(0x0E).ok_or(NpdmError::Truncated)?;
        let main_thread_core = *data.get(0x0F).ok_or(NpdmError::Truncated)?;
        let system_resource_size = read_u32(data, 0x14).ok_or(NpdmError::Truncated)?;
        let version = read_u32(data, 0x18).ok_or(NpdmError::Truncated)?;
        let main_thread_stack_size = read_u32(data, 0x1C).ok_or(NpdmError::Truncated)?;
        let title_name = read_name(data, 0x20, 0x10)?;

        let aci0_off = read_u32(data, 0x70).ok_or(NpdmError::Truncated)? as usize;
        let acid_off = read_u32(data, 0x78).ok_or(NpdmError::Truncated)? as usize;

        let aci0 = Self::read_aci0(data, aci0_off)?;
        let acid = Self::read_acid(data, acid_off)
            .inspect_err(|error| tracing::warn!(%error, "ignoring unreadable NPDM ACID section"))
            .ok();

        Ok(Self {
            is_64bit: flags & 0x01 != 0,
            address_space_type: (flags >> 1) & 0x07,
            main_thread_priority,
            main_thread_core,
            main_thread_stack_size,
            system_resource_size,
            version,
            title_name,
            aci0,
            acid,
        })
    }

    fn read_aci0(data: &[u8], base: usize) -> Result<Aci0, NpdmError> {
        if data.get(base..base + 4).ok_or(NpdmError::Truncated)? != ACI0_MAGIC {
            return Err(NpdmError::BadMagic);
        }
        let program_id = read_u64(data, base + 0x10).ok_or(NpdmError::Truncated)?;
        let service_access = parse_sac(sub_region(data, base, 0x28, 0x2C)?);
        let kernel_capabilities = parse_kac(sub_region(data, base, 0x30, 0x34)?);
        Ok(Aci0 {
            program_id,
            service_access,
            kernel_capabilities,
        })
    }

    fn read_acid(data: &[u8], base: usize) -> Result<Acid, NpdmError> {
        // Switch 1 ACID begins with a 0x100 RSA-2048 signature + 0x100 public
        // key (magic at +0x200). Switch 2 (`Ounce`) ACID uses a 0x180 RSA-3072
        // signature + 0x180 public key (magic at +0x300).
        let magic_off = if data.get(base + 0x200..base + 0x204) == Some(ACID_MAGIC.as_slice()) {
            0x200usize
        } else if data.get(base + 0x300..base + 0x304) == Some(ACID_MAGIC.as_slice()) {
            0x300usize
        } else if base + 0x204 > data.len() {
            return Err(NpdmError::Truncated);
        } else {
            return Err(NpdmError::BadMagic);
        };
        let flags = read_u32(data, base + magic_off + 0x0C).ok_or(NpdmError::Truncated)?;
        let program_id_min = read_u64(data, base + magic_off + 0x10).ok_or(NpdmError::Truncated)?;
        let program_id_max = read_u64(data, base + magic_off + 0x18).ok_or(NpdmError::Truncated)?;
        // FAC/SAC/KAC offsets are relative to the ACID base (or header on Switch 2).
        let service_access = sub_region(data, base, magic_off + 0x28, magic_off + 0x2C)
            .or_else(|_| sub_region(data, base + magic_off, 0x28, 0x2C))
            .map(parse_sac)
            .unwrap_or_default();
        let kernel_capabilities = sub_region(data, base, magic_off + 0x30, magic_off + 0x34)
            .or_else(|_| sub_region(data, base + magic_off, 0x30, 0x34))
            .map(parse_kac)
            .unwrap_or_default();
        Ok(Acid {
            program_id_min,
            program_id_max,
            flags,
            service_access,
            kernel_capabilities,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::Npdm;

    fn put(buf: &mut [u8], off: usize, bytes: &[u8]) {
        buf[off..off + bytes.len()].copy_from_slice(bytes);
    }

    /// Encodes a SAC entry: control byte (server flag | len-1) then name.
    fn sac_entry(blob: &mut Vec<u8>, name: &str, server: bool) {
        let len_minus_one = u8::try_from(name.len() - 1).unwrap();
        let ctrl = (len_minus_one & 0x07) | if server { 0x80 } else { 0 };
        blob.push(ctrl);
        blob.extend_from_slice(name.as_bytes());
    }

    #[allow(clippy::cast_possible_truncation, clippy::similar_names)]
    fn build_npdm() -> Vec<u8> {
        // Layout: META(0x80), ACI0(0x40 + sac + kac), ACID(0x240 + sac + kac).
        let mut sac = Vec::new();
        sac_entry(&mut sac, "fsp-srv", false);
        sac_entry(&mut sac, "ldr:ro", true);
        let kac = [0x0000_0007u32, 0x07FF_FFFFu32];

        let aci0_off = 0x80usize;
        let aci0_header = 0x40usize;
        let aci0_sac_off = aci0_header;
        let aci0_kac_off = aci0_sac_off + sac.len();
        let aci0_size = aci0_kac_off + kac.len() * 4;

        let acid_off = aci0_off + aci0_size;
        let acid_header = 0x240usize;
        let acid_sac_off = acid_header;
        let acid_kac_off = acid_sac_off + sac.len();
        let acid_size = acid_kac_off + kac.len() * 4;

        let mut buf = vec![0u8; acid_off + acid_size];

        // META
        put(&mut buf, 0x00, b"META");
        buf[0x0C] = 0x01; // 64-bit
        buf[0x0E] = 40; // priority
        buf[0x0F] = 2; // core
        put(&mut buf, 0x1C, &0x4000u32.to_le_bytes());
        put(&mut buf, 0x20, b"Application\0");
        put(&mut buf, 0x70, &(aci0_off as u32).to_le_bytes());
        put(&mut buf, 0x74, &(aci0_size as u32).to_le_bytes());
        put(&mut buf, 0x78, &(acid_off as u32).to_le_bytes());
        put(&mut buf, 0x7C, &(acid_size as u32).to_le_bytes());

        // ACI0
        put(&mut buf, aci0_off, b"ACI0");
        put(
            &mut buf,
            aci0_off + 0x10,
            &0x0100_0000_0000_8000u64.to_le_bytes(),
        );
        put(
            &mut buf,
            aci0_off + 0x28,
            &(aci0_sac_off as u32).to_le_bytes(),
        );
        put(&mut buf, aci0_off + 0x2C, &(sac.len() as u32).to_le_bytes());
        put(
            &mut buf,
            aci0_off + 0x30,
            &(aci0_kac_off as u32).to_le_bytes(),
        );
        put(
            &mut buf,
            aci0_off + 0x34,
            &((kac.len() * 4) as u32).to_le_bytes(),
        );
        put(&mut buf, aci0_off + aci0_sac_off, &sac);
        for (i, k) in kac.iter().enumerate() {
            put(&mut buf, aci0_off + aci0_kac_off + i * 4, &k.to_le_bytes());
        }

        // ACID
        put(&mut buf, acid_off + 0x200, b"ACID");
        put(&mut buf, acid_off + 0x20C, &0x01u32.to_le_bytes());
        put(
            &mut buf,
            acid_off + 0x210,
            &0x0100_0000_0000_0000u64.to_le_bytes(),
        );
        put(
            &mut buf,
            acid_off + 0x218,
            &0x01ff_ffff_ffff_ffffu64.to_le_bytes(),
        );
        put(
            &mut buf,
            acid_off + 0x228,
            &(acid_sac_off as u32).to_le_bytes(),
        );
        put(
            &mut buf,
            acid_off + 0x22C,
            &(sac.len() as u32).to_le_bytes(),
        );
        put(
            &mut buf,
            acid_off + 0x230,
            &(acid_kac_off as u32).to_le_bytes(),
        );
        put(
            &mut buf,
            acid_off + 0x234,
            &((kac.len() * 4) as u32).to_le_bytes(),
        );
        put(&mut buf, acid_off + acid_sac_off, &sac);
        for (i, k) in kac.iter().enumerate() {
            put(&mut buf, acid_off + acid_kac_off + i * 4, &k.to_le_bytes());
        }

        buf
    }

    #[test]
    fn parses_meta_aci0_acid() {
        let npdm = Npdm::read(&build_npdm()).unwrap();
        assert!(npdm.is_64bit);
        assert_eq!(npdm.main_thread_priority, 40);
        assert_eq!(npdm.main_thread_core, 2);
        assert_eq!(npdm.title_name, "Application");

        assert_eq!(npdm.aci0.program_id, 0x0100_0000_0000_8000);
        assert_eq!(npdm.aci0.service_access.len(), 2);
        assert_eq!(npdm.aci0.service_access[0].name, "fsp-srv");
        assert!(!npdm.aci0.service_access[0].is_server);
        assert_eq!(npdm.aci0.service_access[1].name, "ldr:ro");
        assert!(npdm.aci0.service_access[1].is_server);
        assert_eq!(
            npdm.aci0.kernel_capabilities,
            vec![0x0000_0007, 0x07FF_FFFF]
        );

        let acid = npdm.acid.unwrap();
        assert_eq!(acid.program_id_min, 0x0100_0000_0000_0000);
        assert_eq!(acid.program_id_max, 0x01ff_ffff_ffff_ffff);
        assert_eq!(acid.service_access.len(), 2);
    }

    #[test]
    fn corrupt_acid_keeps_aci0() {
        let good = Npdm::read(&build_npdm()).unwrap();
        let acid_off = u32::from_le_bytes(build_npdm()[0x78..0x7C].try_into().unwrap()) as usize;

        let mut bad_magic = build_npdm();
        bad_magic[acid_off + 0x200] = b'X';
        let mut bad_offset = build_npdm();
        put(&mut bad_offset, 0x78, &u32::MAX.to_le_bytes());
        for raw in [bad_magic, bad_offset] {
            let npdm = Npdm::read(&raw).unwrap();
            assert_eq!(npdm.acid, None);
            assert_eq!(npdm.aci0, good.aci0);
            assert_eq!(npdm.main_thread_stack_size, good.main_thread_stack_size);
        }
    }

    #[test]
    fn corrupt_aci0_is_an_error() {
        let mut bad_magic = build_npdm();
        bad_magic[0x80] = b'X';
        assert_eq!(
            Npdm::read(&bad_magic).unwrap_err(),
            super::NpdmError::BadMagic
        );
        let mut bad_offset = build_npdm();
        put(&mut bad_offset, 0x70, &u32::MAX.to_le_bytes());
        assert_eq!(
            Npdm::read(&bad_offset).unwrap_err(),
            super::NpdmError::Truncated
        );
    }

    #[test]
    fn rejects_bad_magic() {
        let mut buf = build_npdm();
        buf[0] = b'X';
        assert_eq!(Npdm::read(&buf).unwrap_err(), super::NpdmError::BadMagic);
    }
}
