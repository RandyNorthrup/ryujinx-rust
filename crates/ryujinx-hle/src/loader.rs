// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Program loading: turn a program NCA's `ExeFS` (or a bare `NSO`) into a
//! laid-out, ready-to-map guest [`ProgramImage`].
//!
//! A Switch executable title ships its code in an `ExeFS` -- a `PFS0` inside the
//! program NCA's `PartitionFs` section -- holding `NSO` modules (`rtld`, `main`,
//! `subsdk0..9`, `sdk`) plus a `main.npdm` manifest. The modules load
//! consecutively from the process code base; the process entry point is the
//! start of the first module's `.text`. This module decrypts the `ExeFS`,
//! parses each `NSO`, and lays the modules out into one contiguous image with
//! per-segment permission metadata -- the input the [`crate::exec`] sysmodule
//! executor maps into a guest address space and runs on the JIT.

use ryujinx_kernel::memory::{KMemoryPermission, PAGE_SIZE};
use ryujinx_libhac::fs::PartitionFileSystem;
use ryujinx_libhac::nca::{FsType, Nca};
use ryujinx_libhac::npdm::Npdm;
use ryujinx_libhac::nro::Nro;
use ryujinx_libhac::nso::{MAX_IMAGE_SIZE, Nso};

use crate::mods::apply_ips;

/// Default guest base at which programs are laid out (the code region, well
/// clear of the heap/stack the executor maps after the image).
pub const PROGRAM_LOAD_BASE: u64 = 0;

/// `ExeFS` module names, in the order the loader maps them. The process entry
/// point is the start of the first present module.
pub const EXEFS_MODULE_ORDER: &[&str] = &[
    "rtld", "main", "subsdk0", "subsdk1", "subsdk2", "subsdk3", "subsdk4", "subsdk5", "subsdk6",
    "subsdk7", "subsdk8", "subsdk9", "sdk",
];

/// Errors from program loading.
#[derive(Debug, thiserror::Error)]
pub enum LoaderError {
    /// The NCA has no `PartitionFs` (`ExeFS`) section.
    #[error("program NCA has no ExeFS section")]
    NoExeFs,
    /// The `ExeFS` section could not be decrypted.
    #[error("ExeFS decrypt failed: {0}")]
    Decrypt(String),
    /// The `ExeFS` `PFS0` could not be parsed.
    #[error("ExeFS parse failed: {0}")]
    ExeFs(String),
    /// No loadable `NSO` module was found in the `ExeFS`.
    #[error("ExeFS contains no loadable NSO module")]
    NoModule,
    /// An `NSO` module failed to parse.
    #[error("NSO parse failed: {0}")]
    Nso(String),
    /// The modules together span more than [`MAX_IMAGE_SIZE`].
    #[error("program image is too large")]
    ImageTooLarge,
    /// The `ExeFS` has a `main.npdm`, but it is invalid.
    #[error("main.npdm parse failed: {0}")]
    Npdm(String),
}

/// The role of a laid-out segment, with its intended guest permission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SegmentKind {
    /// Executable code (`R-X`).
    Text,
    /// Read-only data (`R--`).
    Rodata,
    /// Writable data and `.bss` (`RW-`).
    Data,
}

impl SegmentKind {
    /// The guest memory permission this segment kind maps with.
    #[must_use]
    pub const fn permission(self) -> KMemoryPermission {
        match self {
            Self::Text => KMemoryPermission::READ_AND_EXECUTE,
            Self::Rodata => KMemoryPermission::READ,
            Self::Data => KMemoryPermission::READ_AND_WRITE,
        }
    }
}

/// A laid-out segment within a [`ProgramImage`].
#[derive(Debug, Clone, Copy)]
pub struct Segment {
    /// Segment role.
    pub kind: SegmentKind,
    /// Guest virtual address of the segment start.
    pub addr: u64,
    /// Segment size in bytes (the `Data` segment includes `.bss`).
    pub size: u64,
}

/// One laid-out NSO/NRO module recorded inside [`ProgramImage`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedModule {
    /// Module name in `ExeFS` (e.g. `"rtld"`, `"main"`, `"subsdk0"`, `"sdk"`).
    pub name: String,
    /// 32-byte NSO/NRO GNU build ID (`module_id`).
    pub build_id: [u8; 32],
    /// Byte offset of this module's start inside [`ProgramImage::bytes`].
    pub offset: usize,
    /// Byte length of this module's laid-out slice inside [`ProgramImage::bytes`].
    pub size: usize,
    /// Guest virtual base address (`ProgramImage::base + offset`).
    pub base_addr: u64,
}

impl LoadedModule {
    /// Full 64-character uppercase hex representation of `build_id`.
    #[must_use]
    pub fn build_id_hex(&self) -> String {
        let mut s = String::with_capacity(64);
        for b in &self.build_id {
            use std::fmt::Write;
            let _ = write!(&mut s, "{b:02X}");
        }
        s
    }

    /// Standard 16-character uppercase Atmosphère short build ID (first 8 bytes).
    #[must_use]
    pub fn build_id_short_hex(&self) -> String {
        let mut s = String::with_capacity(16);
        for b in &self.build_id[..8] {
            use std::fmt::Write;
            let _ = write!(&mut s, "{b:02X}");
        }
        s
    }

    /// Trimmed uppercase build ID with trailing zero bytes removed (matching
    /// `IPSwitch` `@nsobid-` and `<bid>.ips` filenames).
    #[must_use]
    pub fn build_id_trimmed_hex(&self) -> String {
        let end = self
            .build_id
            .iter()
            .rposition(|&b| b != 0)
            .map_or(0, |idx| idx + 1);
        let mut s = String::with_capacity(end * 2);
        for b in &self.build_id[..end] {
            use std::fmt::Write;
            let _ = write!(&mut s, "{b:02X}");
        }
        s
    }

    /// Returns `true` if `hex_query` matches this module's build ID (case-insensitive,
    /// ignoring trailing zero padding, supporting 16-char BIDs and full 64-char IDs).
    #[must_use]
    pub fn matches_build_id(&self, hex_query: &str) -> bool {
        let clean: String = hex_query
            .trim()
            .trim_start_matches("0x")
            .trim_start_matches("0X")
            .chars()
            .filter(char::is_ascii_hexdigit)
            .map(|c| c.to_ascii_uppercase())
            .collect();
        if clean.len() < 8 {
            return false;
        }
        let full = self.build_id_hex();
        let trimmed = self.build_id_trimmed_hex();
        let query_trimmed = clean.trim_end_matches('0');
        if full.starts_with(&clean) {
            return true;
        }
        !trimmed.is_empty() && trimmed.trim_end_matches('0') == query_trimmed
    }
}

/// A program laid out and ready to map into a guest address space.
#[derive(Debug, Clone)]
pub struct ProgramImage {
    /// Guest base address the image loads at.
    pub base: u64,
    /// Guest entry-point PC (start of the first module's `.text`).
    pub entry: u64,
    /// The contiguous image bytes (segment data placed at their guest offsets,
    /// `.bss` zeroed), spanning `[base, base + bytes.len())`.
    pub bytes: Vec<u8>,
    /// Per-segment layout/permission metadata.
    pub segments: Vec<Segment>,
    /// Per-NSO/NRO module metadata (name, build ID, image offset/size).
    pub loaded_modules: Vec<LoadedModule>,
    /// Number of NSO modules laid out.
    pub modules: usize,
    /// The granted kernel-capability descriptors from the `ExeFS` `main.npdm`
    /// (`ACI0`), as raw `u32`s -- the process's allowed CPU cores, thread
    /// priorities, and SVCs. Empty for a bare-`NSO` image (no manifest). Mirrors
    /// C# parsing the `Npdm` `KernelCapabilities` when creating the process.
    pub kernel_capabilities: Vec<u32>,
    /// The `main.npdm` main-thread stack size (bytes), or `0` for a bare-`NSO`
    /// image (the executor then falls back to a default). C# maps exactly this
    /// many bytes for the main thread's stack (`meta.MainThreadStackSize`).
    pub main_thread_stack_size: u32,
    /// The `main.npdm` main-thread priority, or `0` for a bare-`NSO` image.
    /// Mirrors C# `meta.MainThreadPriority`.
    pub main_thread_priority: u8,
    /// The `main.npdm` default CPU core (`meta.DefaultCpuId`), or `0` for a
    /// bare-`NSO` image. Used for the main thread and for
    /// `IDEAL_CORE_USE_PROCESS_VALUE` (`-2`).
    pub main_thread_core: u8,
    /// Whether the program is `AArch64` (`meta.Flags` bit 0). A bare-`NSO` image
    /// is assumed 64-bit. Selects the execution state (`AArch64` vs `AArch32`).
    pub is_64bit: bool,
    /// `main.npdm` `META.Flags` address-space type (`0` = 32-bit, `1` = 64-bit
    /// legacy, `2` = 32-bit without alias, `3` = 64-bit 39-bit).
    pub address_space_type: u8,
    /// Program id (title id) from `main.npdm` `ACI0`, or `0` for bare NSOs.
    pub title_id: u64,
    /// The `main.npdm` system-resource size (bytes): the personal-mm-heap pool the
    /// process reserves, reported by `svcGetInfo` `SystemResourceSizeTotal`. `0`
    /// for a bare-`NSO` image or a program that declares none. Mirrors C#
    /// `meta.SystemResourceSize`.
    pub system_resource_size: u32,
    /// Whether this image is the application (the booted title) rather than a
    /// bare test `NSO`. There is no NPDM bit for this -- C# sets
    /// `ProcessCreationFlags.IsApplication` at launch in the application loader --
    /// so a full program NCA loaded by this executor is the application; reported
    /// by `svcGetInfo` `IsApplication`.
    pub is_application: bool,
}

impl ProgramImage {
    /// Total mapped size in bytes (page-aligned).
    #[must_use]
    pub fn size(&self) -> u64 {
        let len = self.bytes.len() as u64;
        len.div_ceil(PAGE_SIZE) * PAGE_SIZE
    }

    /// Returns the primary `"main"` NSO module (or the first loaded module if
    /// no module is explicitly named `"main"`).
    #[must_use]
    pub fn main_module(&self) -> Option<&LoadedModule> {
        self.loaded_modules
            .iter()
            .find(|m| m.name == "main")
            .or_else(|| self.loaded_modules.first())
    }

    /// Finds the loaded NSO/NRO module whose build ID matches `bid_hex`.
    #[must_use]
    pub fn find_module_by_build_id(&self, bid_hex: &str) -> Option<&LoadedModule> {
        self.loaded_modules
            .iter()
            .find(|m| m.matches_build_id(bid_hex))
    }

    /// Build an image from a single already-parsed NSO at `base`.
    #[must_use]
    pub fn from_nso(nso: &Nso, base: u64) -> Self {
        let mut bytes = Vec::new();
        let mut segments = Vec::new();
        place_module(nso, base, base, &mut bytes, &mut segments);
        let size = bytes.len();
        Self {
            base,
            entry: base,
            bytes,
            segments,
            loaded_modules: vec![LoadedModule {
                name: "main".to_owned(),
                build_id: nso.module_id,
                offset: 0,
                size,
                base_addr: base,
            }],
            modules: 1,
            kernel_capabilities: Vec::new(),
            main_thread_stack_size: 0,
            main_thread_priority: 0,
            main_thread_core: 0,
            is_64bit: true,
            address_space_type: 3,
            title_id: 0,
            system_resource_size: 0,
            is_application: false,
        }
    }

    /// Build an image from a parsed homebrew [`Nro`] at `base`.
    #[must_use]
    pub fn from_nro(nro: &Nro, base: u64) -> Self {
        let bytes = nro.image();
        let mut segments = Vec::new();
        if !nro.text.data.is_empty() {
            segments.push(Segment {
                kind: SegmentKind::Text,
                addr: base + u64::from(nro.text.memory_offset),
                size: align_up(nro.text.data.len() as u64),
            });
        }
        if !nro.rodata.data.is_empty() {
            segments.push(Segment {
                kind: SegmentKind::Rodata,
                addr: base + u64::from(nro.rodata.memory_offset),
                size: align_up(nro.rodata.data.len() as u64),
            });
        }
        let data_size = nro.data.data.len() as u64 + u64::from(nro.bss_size);
        if data_size > 0 {
            segments.push(Segment {
                kind: SegmentKind::Data,
                addr: base + u64::from(nro.data.memory_offset),
                size: align_up(data_size),
            });
        }
        let size = bytes.len();
        Self {
            base,
            entry: base,
            bytes,
            segments,
            loaded_modules: vec![LoadedModule {
                name: "main".to_owned(),
                build_id: nro.module_id,
                offset: 0,
                size,
                base_addr: base,
            }],
            modules: 1,
            kernel_capabilities: Vec::new(),
            main_thread_stack_size: 0x0010_0000,
            main_thread_priority: 44,
            main_thread_core: 0,
            is_64bit: true,
            address_space_type: 3,
            title_id: 0x0100_0000_0000_100D,
            system_resource_size: 0,
            is_application: true,
        }
    }

    /// Build an image from a program NCA, decrypting its `ExeFS` and laying out
    /// every present module in [`EXEFS_MODULE_ORDER`] consecutively from `base`.
    ///
    /// # Errors
    ///
    /// Returns a [`LoaderError`] if the NCA has no `ExeFS`, it cannot be
    /// decrypted/parsed, no `NSO` module is present, or `main.npdm` is invalid.
    pub fn from_program_nca(nca: &Nca, data: &[u8], base: u64) -> Result<Self, LoaderError> {
        Self::from_program_nca_with_ips(nca, data, base, &[])
    }

    /// Build an image from a program NCA, optionally applying raw IPS patches
    /// (e.g. `exefs_patches`) to matching NSO modules before layout.
    ///
    /// # Errors
    ///
    /// Returns a [`LoaderError`] if the NCA has no `ExeFS`, it cannot be
    /// decrypted/parsed, no `NSO` module is present, or `main.npdm` is invalid.
    pub fn from_program_nca_with_ips(
        nca: &Nca,
        data: &[u8],
        base: u64,
        ips_patches: &[(&str, &[u8])],
    ) -> Result<Self, LoaderError> {
        let section = nca
            .sections
            .iter()
            .find(|s| s.fs_type == FsType::PartitionFs)
            .ok_or(LoaderError::NoExeFs)?;
        let exefs_bytes = nca
            .decrypt_section_fs(data, section.index)
            .map_err(|e| LoaderError::Decrypt(e.to_string()))?;
        Self::from_exefs_bytes(&exefs_bytes, base, ips_patches)
    }

    /// Build an image directly from decrypted `ExeFS` `PFS0` bytes.
    ///
    /// # Errors
    ///
    /// Returns a [`LoaderError`] if the `ExeFS` cannot be parsed, has no NSO, or
    /// has an invalid `main.npdm`.
    pub fn from_exefs_bytes(
        exefs_bytes: &[u8],
        base: u64,
        ips_patches: &[(&str, &[u8])],
    ) -> Result<Self, LoaderError> {
        let exefs = PartitionFileSystem::read(exefs_bytes)
            .map_err(|e| LoaderError::ExeFs(e.to_string()))?;
        Self::from_exefs_lookup(|name| exefs.open(exefs_bytes, name), base, ips_patches)
    }

    /// Build an image from loose `(name, bytes)` `ExeFS` entries (e.g. from a
    /// Switch / Switch 2 `.nup` container).
    ///
    /// # Errors
    ///
    /// Returns a [`LoaderError`] if no `NSO` module is present, or an `NSO` or
    /// `main.npdm` fails to parse.
    pub fn from_exefs_entries(
        entries: &[(String, Vec<u8>)],
        base: u64,
        ips_patches: &[(&str, &[u8])],
    ) -> Result<Self, LoaderError> {
        Self::from_exefs_lookup(
            |name| {
                entries
                    .iter()
                    .find(|(n, _)| n == name)
                    .map(|(_, bytes)| bytes.as_slice())
            },
            base,
            ips_patches,
        )
    }

    fn from_exefs_lookup<'a, F>(
        open: F,
        base: u64,
        ips_patches: &[(&str, &[u8])],
    ) -> Result<Self, LoaderError>
    where
        F: Fn(&str) -> Option<&'a [u8]>,
    {
        let mut bytes = Vec::new();
        let mut segments = Vec::new();
        let mut loaded_modules = Vec::new();
        let mut modules = 0;
        let mut module_base = base;
        for name in EXEFS_MODULE_ORDER {
            let Some(nso_bytes) = open(name) else {
                continue;
            };
            let nso = Nso::read(nso_bytes).map_err(|e| LoaderError::Nso(e.to_string()))?;
            if std::env::var_os("RYUJINX_LOAD_TRACE").is_some() {
                eprintln!(
                    "[load] module '{name}' @ {module_base:#x} (text {} ro {} data {} bss {})",
                    nso.text.data.len(),
                    nso.rodata.data.len(),
                    nso.data.data.len(),
                    nso.bss_size,
                );
            }
            let mod_start = usize::try_from(module_base - base).unwrap_or(0);
            if mod_start.saturating_add(nso.image_size()) > MAX_IMAGE_SIZE {
                return Err(LoaderError::ImageTooLarge);
            }
            place_module(&nso, base, module_base, &mut bytes, &mut segments);
            // Apply any IPS patches targeting this module name (e.g. "main").
            for &(target_mod, patch_bytes) in ips_patches {
                if target_mod == *name {
                    let mut slice = bytes[mod_start..].to_vec();
                    if apply_ips(patch_bytes, &mut slice).is_ok() {
                        if slice.len() > bytes.len() - mod_start {
                            bytes.resize(mod_start + slice.len(), 0);
                        }
                        bytes[mod_start..mod_start + slice.len()].copy_from_slice(&slice);
                    }
                }
            }
            let mod_size = bytes.len().saturating_sub(mod_start);
            loaded_modules.push(LoadedModule {
                name: (*name).to_owned(),
                build_id: nso.module_id,
                offset: mod_start,
                size: mod_size,
                base_addr: module_base,
            });
            module_base = base + align_up(bytes.len() as u64);
            modules += 1;
        }
        if modules == 0 {
            return Err(LoaderError::NoModule);
        }
        // Homebrew may ship without a manifest and runs with defaults. A broken
        // one means the title's identity and capabilities are unknown.
        let npdm = open("main.npdm")
            .map(Npdm::read)
            .transpose()
            .map_err(|e| LoaderError::Npdm(e.to_string()))?;
        let main_thread_stack_size = npdm.as_ref().map_or(0, |n| n.main_thread_stack_size);
        let main_thread_priority = npdm.as_ref().map_or(0, |n| n.main_thread_priority);
        let main_thread_core = npdm.as_ref().map_or(0, |n| n.main_thread_core);
        let is_64bit = npdm.as_ref().is_none_or(|n| n.is_64bit);
        let address_space_type = npdm.as_ref().map_or(3, |n| n.address_space_type);
        let title_id = npdm.as_ref().map_or(0, |n| n.aci0.program_id);
        let system_resource_size = npdm.as_ref().map_or(0, |n| n.system_resource_size);
        let kernel_capabilities = npdm
            .map(|npdm| npdm.aci0.kernel_capabilities)
            .unwrap_or_default();
        Ok(Self {
            base,
            entry: base,
            bytes,
            segments,
            loaded_modules,
            modules,
            kernel_capabilities,
            main_thread_stack_size,
            main_thread_priority,
            main_thread_core,
            is_64bit,
            address_space_type,
            title_id,
            system_resource_size,
            is_application: true,
        })
    }
}

/// Round `n` up to a page boundary.
const fn align_up(n: u64) -> u64 {
    n.div_ceil(PAGE_SIZE) * PAGE_SIZE
}

/// Place one `NSO` module's laid-out image into `bytes` at `module_base`
/// (relative to the image `base`), recording its segments.
fn place_module(
    nso: &Nso,
    base: u64,
    module_base: u64,
    bytes: &mut Vec<u8>,
    segments: &mut Vec<Segment>,
) {
    let image = nso.image();
    let start = usize::try_from(module_base - base).expect("module offset fits usize");
    let end = start + image.len();
    if bytes.len() < end {
        bytes.resize(end, 0);
    }
    bytes[start..end].copy_from_slice(&image);

    let seg = |kind: SegmentKind, off: u32, size: u64| Segment {
        kind,
        addr: module_base + u64::from(off),
        size,
    };
    segments.push(seg(
        SegmentKind::Text,
        nso.text.memory_offset,
        nso.text.data.len() as u64,
    ));
    segments.push(seg(
        SegmentKind::Rodata,
        nso.rodata.memory_offset,
        nso.rodata.data.len() as u64,
    ));
    segments.push(seg(
        SegmentKind::Data,
        nso.data.memory_offset,
        nso.data.data.len() as u64 + u64::from(nso.bss_size),
    ));
}

#[cfg(test)]
mod tests {
    use super::{LoaderError, ProgramImage, SegmentKind};
    use ryujinx_kernel::memory::KMemoryPermission;
    use ryujinx_libhac::nso::Nso;

    /// Build a minimal uncompressed NSO with the given `.text` bytes. The header
    /// is 0x100 bytes; `.text` is appended immediately after it (file offset
    /// `0x100`), `.rodata`/`.data` are empty, `.bss` is 0x1000.
    fn build_nso(text: &[u8]) -> Vec<u8> {
        let header_size = 0x100usize;
        let mut buf = vec![0u8; header_size];
        buf[0..4].copy_from_slice(b"NSO0"); // flags = 0 (uncompressed, no hash)
        let put = |b: &mut [u8], o: usize, v: usize| {
            b[o..o + 4].copy_from_slice(&u32::try_from(v).unwrap().to_le_bytes());
        };
        put(&mut buf, 0x10, header_size); // text file offset
        put(&mut buf, 0x14, 0); // text mem offset
        put(&mut buf, 0x18, text.len()); // text size
        put(&mut buf, 0x20, header_size + text.len()); // rodata file off
        put(&mut buf, 0x24, 0x1000); // rodata mem offset
        put(&mut buf, 0x28, 0); // rodata size
        put(&mut buf, 0x30, header_size + text.len()); // data file off
        put(&mut buf, 0x34, 0x2000); // data mem offset
        put(&mut buf, 0x38, 0); // data size
        put(&mut buf, 0x3C, 0x1000); // bss size
        put(&mut buf, 0x60, text.len()); // text compressed size
        buf.extend_from_slice(text);
        buf
    }

    #[test]
    fn lays_out_single_nso_with_segment_permissions() {
        let code = [0xC0, 0x03, 0x5F, 0xD6]; // RET
        let nso = Nso::read(&build_nso(&code)).expect("nso");
        let img = ProgramImage::from_nso(&nso, 0x8000);

        assert_eq!(img.base, 0x8000);
        assert_eq!(img.entry, 0x8000, "entry is the start of .text");
        assert_eq!(img.modules, 1);
        // .text bytes landed at the image base.
        assert_eq!(&img.bytes[0..4], &code);

        // Segment metadata carries the right permissions.
        let text = img
            .segments
            .iter()
            .find(|s| s.kind == SegmentKind::Text)
            .unwrap();
        assert_eq!(text.addr, 0x8000);
        assert_eq!(text.kind.permission(), KMemoryPermission::READ_AND_EXECUTE);
        let data = img
            .segments
            .iter()
            .find(|s| s.kind == SegmentKind::Data)
            .unwrap();
        assert_eq!(data.kind.permission(), KMemoryPermission::READ_AND_WRITE);
        // data segment includes .bss (0x1000).
        assert_eq!(data.size, 0x1000);
        // A bare NSO carries no manifest, so no kernel capabilities -- the
        // executor falls back to a permissive default for it.
        assert_eq!(img.kernel_capabilities, [] as [u32; 0]);
    }

    /// Builds a minimal NPDM for `program_id`, with a valid or corrupt `ACID`.
    fn build_npdm(program_id: u64, valid_acid: bool) -> Vec<u8> {
        let (aci0_pos, desc_pos) = (0x80usize, 0xC0usize);
        let mut buf = vec![0u8; desc_pos + 0x240];
        buf[0..4].copy_from_slice(b"META");
        buf[0x0C] = 1; // 64-bit
        buf[0x0E] = 40; // main thread priority
        buf[0x1C..0x20].copy_from_slice(&0x4000u32.to_le_bytes());
        buf[0x70..0x74].copy_from_slice(&u32::try_from(aci0_pos).unwrap().to_le_bytes());
        buf[0x78..0x7C].copy_from_slice(&u32::try_from(desc_pos).unwrap().to_le_bytes());
        buf[aci0_pos..aci0_pos + 4].copy_from_slice(b"ACI0");
        buf[aci0_pos + 0x10..aci0_pos + 0x18].copy_from_slice(&program_id.to_le_bytes());
        if valid_acid {
            buf[desc_pos + 0x200..desc_pos + 0x204].copy_from_slice(b"ACID");
        }
        buf
    }

    fn load_exefs(entries: &[(&str, Vec<u8>)]) -> Result<ProgramImage, LoaderError> {
        let entries: Vec<(String, Vec<u8>)> = entries
            .iter()
            .map(|(name, bytes)| ((*name).to_owned(), bytes.clone()))
            .collect();
        ProgramImage::from_exefs_entries(&entries, 0x8000, &[])
    }

    #[test]
    fn corrupt_acid_keeps_the_manifest() {
        const TITLE: u64 = 0x0100_1234_5678_0000;
        for valid_acid in [true, false] {
            let img = load_exefs(&[
                ("main", build_nso(&[0; 4])),
                ("main.npdm", build_npdm(TITLE, valid_acid)),
            ])
            .expect("load");
            assert_eq!(img.title_id, TITLE);
            assert_eq!(img.main_thread_priority, 40);
            assert_eq!(img.main_thread_stack_size, 0x4000);
        }
    }

    #[test]
    fn invalid_npdm_is_an_error_and_a_missing_one_uses_defaults() {
        let main = || ("main", build_nso(&[0; 4]));
        let mut bad_meta = build_npdm(1, true);
        bad_meta[0] = b'X';
        let mut bad_aci0 = build_npdm(1, true);
        bad_aci0[0x80] = b'X';
        for npdm in [bad_meta, bad_aci0, Vec::new()] {
            assert!(matches!(
                load_exefs(&[main(), ("main.npdm", npdm)]),
                Err(LoaderError::Npdm(_))
            ));
        }

        let img = load_exefs(&[main()]).expect("homebrew without a manifest");
        assert!(img.is_64bit);
        assert_eq!(img.title_id, 0);
        assert_eq!(img.address_space_type, 3);
    }

    #[test]
    fn rejects_modules_that_together_exceed_the_image_limit() {
        // Valid on its own, but not once it follows another module.
        let mut large = build_nso(&[0; 4]);
        large[0x3C..0x40].copy_from_slice(&(0x8000_0000u32 - 0x2000).to_le_bytes());
        assert!(Nso::read(&large).is_ok());
        assert!(matches!(
            load_exefs(&[("rtld", build_nso(&[0; 4])), ("main", large)]),
            Err(LoaderError::ImageTooLarge)
        ));

        let mut oversized = build_nso(&[0; 4]);
        oversized[0x3C..0x40].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(
            load_exefs(&[("main", oversized)]),
            Err(LoaderError::Nso(_))
        ));
    }
}
