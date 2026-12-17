// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Game mods: IPS binary patching and a layered (overlay) filesystem.
//!
//! [`apply_ips`] applies an IPS patch to a byte buffer (the executable-patch
//! path used by `MemPatch`). [`LayeredFileSystem`] overlays several filesystems
//! so a higher layer shadows files in a lower one -- the `LayeredFS` mechanism
//! used for title updates, DLC and romfs mods.
//!
//! Mirrors C# `Ryujinx.HLE.HOS.ModLoader` + `LibHac` `LayeredFS`.

use crate::fs::{DirectoryEntry, DirectoryEntryType, FsError, IFile, IFileSystem};

/// Error applying an IPS patch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum IpsError {
    /// Missing/!= `PATCH` magic.
    #[error("not an IPS patch (bad magic)")]
    BadMagic,
    /// The patch ended before a complete record / the `EOF` marker.
    #[error("truncated IPS patch")]
    Truncated,
}

const IPS_MAGIC: &[u8] = b"PATCH";
const IPS_EOF: &[u8] = b"EOF";

/// Apply an IPS patch to `target`, extending it as needed.
///
/// IPS records are `offset(3) size(2) data(size)`; a `size` of 0 is an RLE run
/// `rle_size(2) value(1)`. Terminated by the `EOF` marker.
///
/// # Errors
///
/// Returns [`IpsError`] if the magic is wrong or the patch is truncated.
pub fn apply_ips(patch: &[u8], target: &mut Vec<u8>) -> Result<(), IpsError> {
    if patch.len() < IPS_MAGIC.len() || &patch[..IPS_MAGIC.len()] != IPS_MAGIC {
        return Err(IpsError::BadMagic);
    }
    let mut pos = IPS_MAGIC.len();
    let be16 = |p: &[u8]| usize::from(u16::from_be_bytes([p[0], p[1]]));

    loop {
        // EOF marker (only when it isn't a real 3-byte offset followed by more).
        if patch.len() >= pos + IPS_EOF.len() && &patch[pos..pos + IPS_EOF.len()] == IPS_EOF {
            return Ok(());
        }
        let rec = patch.get(pos..pos + 3).ok_or(IpsError::Truncated)?;
        let offset = usize::from(rec[0]) << 16 | usize::from(rec[1]) << 8 | usize::from(rec[2]);
        pos += 3;
        let size = be16(patch.get(pos..pos + 2).ok_or(IpsError::Truncated)?);
        pos += 2;

        let chunk: Vec<u8> = if size == 0 {
            let rle = be16(patch.get(pos..pos + 2).ok_or(IpsError::Truncated)?);
            pos += 2;
            let value = *patch.get(pos).ok_or(IpsError::Truncated)?;
            pos += 1;
            vec![value; rle]
        } else {
            let data = patch.get(pos..pos + size).ok_or(IpsError::Truncated)?;
            pos += size;
            data.to_vec()
        };

        let end = offset + chunk.len();
        if end > target.len() {
            target.resize(end, 0);
        }
        target[offset..end].copy_from_slice(&chunk);
    }
}

/// A filesystem that overlays several layers.
///
/// `open`/`entry_type` consult the layers in order and the first match wins, so
/// an earlier layer shadows a later one. Used for `LayeredFS` mods, title
/// updates and DLC.
#[derive(Default)]
pub struct LayeredFileSystem {
    /// Layers in priority order (index 0 is highest).
    layers: Vec<Box<dyn IFileSystem>>,
}

impl LayeredFileSystem {
    /// Create an empty layered filesystem.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Push a layer; later pushes have *lower* priority than earlier ones.
    pub fn push_layer(&mut self, fs: Box<dyn IFileSystem>) {
        self.layers.push(fs);
    }
}

impl IFileSystem for LayeredFileSystem {
    fn open_file(&self, path: &str) -> Result<Box<dyn IFile>, FsError> {
        for layer in &self.layers {
            match layer.open_file(path) {
                Ok(f) => return Ok(f),
                Err(FsError::NotFound) => {}
                Err(e) => return Err(e),
            }
        }
        Err(FsError::NotFound)
    }

    fn entry_type(&self, path: &str) -> Result<DirectoryEntryType, FsError> {
        for layer in &self.layers {
            match layer.entry_type(path) {
                Ok(t) => return Ok(t),
                Err(FsError::NotFound) => {}
                Err(e) => return Err(e),
            }
        }
        Err(FsError::NotFound)
    }

    fn list(&self, path: &str) -> Result<Vec<DirectoryEntry>, FsError> {
        // Merge listings; a higher layer's entry shadows a lower one's by name.
        let mut seen = std::collections::BTreeMap::<String, DirectoryEntry>::new();
        let mut any = false;
        for layer in &self.layers {
            match layer.list(path) {
                Ok(entries) => {
                    any = true;
                    for e in entries {
                        seen.entry(e.name.clone()).or_insert(e);
                    }
                }
                Err(FsError::NotFound) => {}
                Err(e) => return Err(e),
            }
        }
        if any {
            Ok(seen.into_values().collect())
        } else {
            Err(FsError::NotFound)
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::cast_possible_truncation)]
    use super::{LayeredFileSystem, apply_ips};
    use crate::fs::{IFileSystem, RomFsFileSystem};

    #[test]
    fn ips_applies_literal_and_rle_records() {
        let mut target = vec![0u8; 8];
        // PATCH | offset=1 size=3 data=AA BB CC | offset=5 size=0 rle=2 val=FF | EOF
        let mut patch = b"PATCH".to_vec();
        patch.extend_from_slice(&[0x00, 0x00, 0x01]); // offset 1
        patch.extend_from_slice(&[0x00, 0x03]); // size 3
        patch.extend_from_slice(&[0xAA, 0xBB, 0xCC]);
        patch.extend_from_slice(&[0x00, 0x00, 0x05]); // offset 5
        patch.extend_from_slice(&[0x00, 0x00]); // size 0 -> RLE
        patch.extend_from_slice(&[0x00, 0x02]); // rle size 2
        patch.push(0xFF); // value
        patch.extend_from_slice(b"EOF");

        apply_ips(&patch, &mut target).unwrap();
        assert_eq!(target, vec![0x00, 0xAA, 0xBB, 0xCC, 0x00, 0xFF, 0xFF, 0x00]);
    }

    #[test]
    fn ips_extends_target_and_rejects_bad_magic() {
        let mut target = vec![0u8; 2];
        let mut patch = b"PATCH".to_vec();
        patch.extend_from_slice(&[0x00, 0x00, 0x04]); // offset 4 (past end)
        patch.extend_from_slice(&[0x00, 0x01, 0x99]); // size 1, data 0x99
        patch.extend_from_slice(b"EOF");
        apply_ips(&patch, &mut target).unwrap();
        assert_eq!(target, vec![0, 0, 0, 0, 0x99]);

        assert_eq!(
            apply_ips(b"NOPE", &mut target),
            Err(super::IpsError::BadMagic)
        );
    }

    #[test]
    fn layered_fs_higher_layer_shadows_lower() {
        let mut layered = LayeredFileSystem::new();
        // Top layer (mod): overrides a.bin, adds c.bin.
        layered.push_layer(Box::new(
            RomFsFileSystem::from_files(&[("a.bin", b"MOD"), ("c.bin", b"NEW")]).unwrap(),
        ));
        // Base layer: a.bin (shadowed), b.bin.
        layered.push_layer(Box::new(
            RomFsFileSystem::from_files(&[("a.bin", b"BASE"), ("b.bin", b"OLD")]).unwrap(),
        ));

        let read = |fs: &LayeredFileSystem, p: &str| {
            let f = fs.open_file(p).unwrap();
            let mut buf = vec![0u8; f.size() as usize];
            f.read(0, &mut buf).unwrap();
            buf
        };
        assert_eq!(read(&layered, "a.bin"), b"MOD"); // top layer wins
        assert_eq!(read(&layered, "b.bin"), b"OLD"); // only in base
        assert_eq!(read(&layered, "c.bin"), b"NEW"); // only in top
        assert!(layered.open_file("missing.bin").is_err());

        let names: Vec<_> = layered
            .list("")
            .unwrap()
            .into_iter()
            .map(|e| e.name)
            .collect();
        assert_eq!(names, vec!["a.bin", "b.bin", "c.bin"]);
    }
}
