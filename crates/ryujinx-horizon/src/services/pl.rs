// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! `pl:u`/`pl:s` -- the shared-font service (`ISharedFontManager`).
//!
//! The Switch ships its UI fonts as encrypted BFTTF archives inside six system
//! data titles. The OS decrypts them into one read-only "font shared memory"
//! block -- each font prefixed by an 8-byte `[magic | size]` header -- and hands
//! games a handle to that block; a game maps it and reads glyph data directly.
//! `pl:u` reports each font's size and in-block offset and vends the
//! shared-memory handle. Port of C#
//! `Ryujinx.HLE/HOS/Services/Sdb/Pl/ISharedFontManager` + `SharedFontManager`.
//!
//! Boot-critical for Pokemon Scarlet: it requests `pl:u` during early init, and
//! if the service is absent it proceeds with a null session handle and aborts
//! (`nn::sf` result module 11 / description 301).
//!
//! Accommodation (matching `hid`/`audren`): the block is built from the real
//! firmware fonts and exposed as a `KSharedMemory` the guest receives a handle
//! to, but actually mapping it into a running process needs the kernel
//! shared-memory <-> service bridge (the P14 stack-integration work); the IPC
//! surface + font data are fully handled. With no fonts injected (headless), the
//! block is empty.

use std::sync::Arc;

use parking_lot::Mutex;

use crate::services::UNKNOWN_COMMAND;
use crate::sf::memory::{MemorySource, ServiceMemory};
use crate::sf::service::{IpcService, RequestMemory, ServiceContext, ServiceReply};

/// Number of shared font types (`JapanUsEurope, SimplifiedChinese,
/// SimplifiedChineseEx, TraditionalChinese, Korean, NintendoEx, NintendoExtended2`).
pub const SHARED_FONT_COUNT: usize = 7;

/// The font shared-memory region size (C# `Horizon.FontSize`).
pub const FONT_SHARED_MEM_SIZE: usize = 0x0110_0000;

/// BFTTF container magic, recovered after key-decrypting the archive header.
const BFTTF_MAGIC: u32 = 0x1802_9a7f;
/// XOR key applied per-`u32` to decrypt a BFTTF payload (C# `FontKey`).
const FONT_KEY: u32 = 0x0618_6249;
/// XOR key for the per-font in-block size header (C# `WriteMagicAndSize.Key`).
const SIZE_KEY: u32 = 0x4962_1806;

/// `ISharedFontManager` command ids.
mod cmd {
    pub const REQUEST_LOAD: u32 = 0;
    pub const GET_LOAD_STATE: u32 = 1;
    pub const GET_FONT_SIZE: u32 = 2;
    pub const GET_SHARED_MEMORY_ADDRESS_OFFSET: u32 = 3;
    pub const GET_SHARED_MEMORY_NATIVE_HANDLE: u32 = 4;
    pub const GET_SHARED_FONT_IN_ORDER_OF_PRIORITY: u32 = 5;
    pub const GET_SHARED_FONT_IN_ORDER_OF_PRIORITY_FOR_SYSTEM: u32 = 6;
    /// Switch 2 (`Ounce`): `GetBuiltInFontSharedMemory() -> (u32 size, handle<copy>)`.
    pub const GET_BUILT_IN_FONT_SHARED_MEMORY: u32 = 2000;
    /// Switch 2 (`Ounce`): `GetBuiltInFontData(u8 type, u8 flag) -> (u8 loaded, entry)`.
    pub const GET_BUILT_IN_FONT_DATA: u32 = 2010;
    /// Switch 2 (`Ounce`): `GetBuiltInFontDataSet(types[], u64 lang, u8 flag) -> (u8 loaded, u32 count, entries[])`.
    pub const GET_BUILT_IN_FONT_DATA_SET: u32 = 2020;
    /// Switch 2 (`Ounce`): `RequestLoadNxFont(u8 flag, u32 tmem_size, handle<copy> tmem) -> object<INxFontLoader>`.
    pub const REQUEST_LOAD_NX_FONT: u32 = 2100;
}

/// A font's location within the shared-memory block: the byte `offset` of its
/// 8-byte header, and the decrypted `size` of the font data in bytes.
#[derive(Debug, Clone, Copy, Default)]
struct FontInfo {
    offset: u32,
    size: u32,
}

/// The shared-font block plus per-type metadata, shared (behind a `Mutex`)
/// between the `pl:u`/`pl:s` services and the firmware loader that fills it.
#[derive(Debug, Default)]
pub struct SharedFont {
    block: Vec<u8>,
    fonts: [FontInfo; SHARED_FONT_COUNT],
}

impl SharedFont {
    /// An empty block (no fonts) -- the headless default before firmware fonts
    /// are injected via [`ServiceHost::set_shared_font`].
    ///
    /// [`ServiceHost::set_shared_font`]: crate::boot::ServiceHost::set_shared_font
    #[must_use]
    pub fn empty() -> Self {
        Self::default()
    }

    /// Build the block from up to [`SHARED_FONT_COUNT`] raw BFTTF or plain
    /// TTF/OTF font archives in `SharedFontType` order (`0..=6`, including
    /// `NintendoExtended2`). Each archive is decrypted (or passed through
    /// untouched if already plain TTF/OTF), then laid out `[magic | size][data]`.
    /// Grows the block cleanly beyond [`FONT_SHARED_MEM_SIZE`] if needed so
    /// extended Switch 2 font packs are never truncated.
    #[must_use]
    pub fn from_bfttf_slice(raw_fonts: &[&[u8]]) -> Self {
        let mut decrypted: Vec<Vec<u8>> = Vec::with_capacity(SHARED_FONT_COUNT);
        let mut total_needed = 0usize;
        for i in 0..SHARED_FONT_COUNT {
            let data = raw_fonts
                .get(i)
                .map_or_else(Vec::new, |raw| decrypt_bfttf(raw));
            if !data.is_empty() {
                total_needed = total_needed.saturating_add(8).saturating_add(data.len());
            }
            decrypted.push(data);
        }
        let block_len = total_needed
            .next_multiple_of(0x1000)
            .max(FONT_SHARED_MEM_SIZE);
        let mut block = vec![0u8; block_len];
        let mut fonts = [FontInfo::default(); SHARED_FONT_COUNT];
        let mut offset: usize = 0;
        for (slot, data) in fonts.iter_mut().zip(decrypted) {
            if data.is_empty() {
                continue;
            }
            let size = u32::try_from(data.len()).unwrap_or(0);
            write_u32(&mut block, offset, BFTTF_MAGIC);
            write_u32(&mut block, offset + 4, (size ^ SIZE_KEY).swap_bytes());
            *slot = FontInfo {
                offset: u32::try_from(offset).unwrap_or(0),
                size,
            };
            offset += 8;
            block[offset..offset + data.len()].copy_from_slice(&data);
            offset += data.len();
        }
        Self { block, fonts }
    }

    /// Build the block from an array of [`SHARED_FONT_COUNT`] raw font archives.
    #[must_use]
    pub fn from_bfttf(raw_fonts: [&[u8]; SHARED_FONT_COUNT]) -> Self {
        Self::from_bfttf_slice(&raw_fonts)
    }

    /// The decrypted size in bytes of font `index` (C# `GetFontSize`), or `0` for
    /// an absent font / out-of-range index.
    fn font_size(&self, index: usize) -> u32 {
        self.fonts.get(index).map_or(0, |f| f.size)
    }

    /// The in-block offset of font `index`'s data (C#
    /// `GetSharedMemoryAddressOffset` = header offset + 8), or `0` for an absent
    /// font (`size == 0`) or out-of-range index.
    fn font_data_offset(&self, index: usize) -> u32 {
        self.fonts.get(index).map_or(0, |f| {
            if f.size == 0 {
                0
            } else {
                f.offset.wrapping_add(8)
            }
        })
    }

    /// Total allocated size of the shared font block (at least [`FONT_SHARED_MEM_SIZE`]).
    fn block_size(&self) -> usize {
        self.block.len().max(FONT_SHARED_MEM_SIZE)
    }
}

/// The font shared memory is a fixed block read by handle; its bytes are the
/// laid-out `SharedFont::block`.
impl MemorySource for Mutex<SharedFont> {
    fn read(&self) -> Vec<u8> {
        let guard = self.lock();
        if guard.block.is_empty() {
            vec![0u8; FONT_SHARED_MEM_SIZE]
        } else {
            guard.block.clone()
        }
    }

    fn is_static(&self) -> bool {
        true
    }

    fn copy_into(&self, dst: &mut [u8]) {
        let guard = self.lock();
        let n = guard.block.len().min(dst.len());
        dst[..n].copy_from_slice(&guard.block[..n]);
        drop(guard);
        if n < dst.len() {
            dst[n..].fill(0);
        }
    }
}

/// Decrypt a raw BFTTF archive or pass through an already-unencrypted TrueType
/// / OpenType (`.ttf`, `.otf`, `.ttc`) font untouched.
///
/// For BFTTF containers:
/// - Verifies `u32::from_le_bytes(raw[0..4]) ^ FONT_KEY == BFTTF_MAGIC`.
/// - Decrypts all payload bytes including any final 1–3 byte tail.
/// - Honors the header's obfuscated byte length `(u32::from_be_bytes(raw[4..8]) ^ SIZE_KEY)`
///   when non-zero and in bounds so trailing XOR padding is never appended to the TTF.
fn decrypt_bfttf(raw: &[u8]) -> Vec<u8> {
    if raw.len() >= 4 {
        let magic4 = &raw[0..4];
        if magic4 == [0x00, 0x01, 0x00, 0x00]
            || magic4 == b"OTTO"
            || magic4 == b"true"
            || magic4 == b"ttcf"
        {
            return raw.to_vec();
        }
    }
    if raw.len() < 8 {
        return Vec::new();
    }
    let dec_magic = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) ^ FONT_KEY;
    if dec_magic != BFTTF_MAGIC {
        return Vec::new();
    }
    let key_bytes = FONT_KEY.to_le_bytes();
    let payload = &raw[8..];
    let mut out = Vec::with_capacity(payload.len());
    for (i, &b) in payload.iter().enumerate() {
        out.push(b ^ key_bytes[i & 3]);
    }
    let raw_size_word = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
    if raw_size_word != 0 {
        let declared = (raw_size_word.swap_bytes() ^ SIZE_KEY) as usize;
        if declared > 0 && declared <= out.len() {
            out.truncate(declared);
        }
    }
    out
}

/// Write `value` little-endian at `offset` in `block`, ignoring an out-of-range
/// offset (callers bounds-check the font layout up front).
fn write_u32(block: &mut [u8], offset: usize, value: u32) {
    if let Some(slot) = block.get_mut(offset..offset + 4) {
        slot.copy_from_slice(&value.to_le_bytes());
    }
}

/// Read the `SharedFontType` argument (a `u32` at offset 0) from a request,
/// clamped to a usable index.
fn read_font_type(ctx: &ServiceContext) -> usize {
    let raw = ctx
        .input
        .get(0..4)
        .map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap_or([0; 4])));
    usize::try_from(raw).unwrap_or(usize::MAX)
}

/// The `pl:u`/`pl:s` shared-font service (`ISharedFontManager`).
pub struct SharedFontManager {
    state: Arc<Mutex<SharedFont>>,
    pending: Vec<ServiceMemory>,
    pending_objects: Vec<Box<dyn IpcService>>,
}

impl SharedFontManager {
    /// Create the service over the shared font block.
    #[must_use]
    pub const fn new(state: Arc<Mutex<SharedFont>>) -> Self {
        Self {
            state,
            pending: Vec::new(),
            pending_objects: Vec::new(),
        }
    }

    fn built_in_font_data(state: &Mutex<SharedFont>, ctx: &ServiceContext) -> ServiceReply {
        let font_type = ctx.input.first().copied().unwrap_or(0);
        let idx = usize::from(font_type);
        let (offset, size) = {
            let guard = state.lock();
            (guard.font_data_offset(idx), guard.font_size(idx))
        };
        let loaded = u8::from(idx < SHARED_FONT_COUNT && size > 0);
        let mut out = [0u8; 16];
        out[0] = loaded;
        out[4] = font_type;
        out[8..12].copy_from_slice(&offset.to_le_bytes());
        out[12..16].copy_from_slice(&size.to_le_bytes());
        ServiceReply::ok(out.to_vec())
    }

    fn built_in_font_data_set(state: &Mutex<SharedFont>, ctx: &ServiceContext) -> ServiceReply {
        let types = ctx.request.send_data.first().map_or(&[][..], Vec::as_slice);
        let max_bytes = ctx
            .request
            .out_buffer(0)
            .map_or(0, |(_, sz)| usize::try_from(sz).unwrap_or(0));
        let cap_entries = max_bytes / 12;
        let mut recv_data = Vec::with_capacity(cap_entries * 12);
        let mut count = 0u32;
        {
            let guard = state.lock();
            for &ty in types {
                if usize::try_from(count).unwrap_or(usize::MAX) >= cap_entries {
                    break;
                }
                let idx = usize::from(ty);
                if idx >= SHARED_FONT_COUNT {
                    continue;
                }
                let size = guard.font_size(idx);
                if size == 0 {
                    continue;
                }
                let mut entry = [0u8; 12];
                entry[0] = ty;
                entry[4..8].copy_from_slice(&guard.font_data_offset(idx).to_le_bytes());
                entry[8..12].copy_from_slice(&size.to_le_bytes());
                recv_data.extend_from_slice(&entry);
                count += 1;
            }
            drop(guard);
        }
        let mut out = [0u8; 8];
        out[0] = u8::from(count > 0);
        out[4..8].copy_from_slice(&count.to_le_bytes());
        ServiceReply {
            recv_data,
            ..ServiceReply::ok(out.to_vec())
        }
    }

    /// `GetSharedFontInOrderOfPriority` (cmd 5/6): fill the three receive buffers
    /// (font types, data offsets, sizes -- each a `u32` array) and reply with the
    /// loaded count and the total count. Mirrors C#
    /// `AddFontToOrderOfPriorityList`: stop at the first font that no longer fits
    /// every buffer.
    fn shared_font_in_order_of_priority(&self, ctx: &ServiceContext) -> ServiceReply {
        let buffer = |i| ctx.request.out_buffer(i).unwrap_or((0, 0));
        let (types_addr, types_size) = buffer(0);
        let (offsets_addr, offsets_size) = buffer(1);
        let (sizes_addr, sizes_size) = buffer(2);

        // Snapshot each font's (data offset, size), releasing the lock before the
        // guest-memory writes.
        let metadata: [(u32, u32); SHARED_FONT_COUNT] = {
            let state = self.state.lock();
            std::array::from_fn(|ty| (state.font_data_offset(ty), state.font_size(ty)))
        };

        // Order fonts by requested 8-byte `LanguageCode` (matching Horizon's
        // CJK glyph-priority rules for Simplified/Traditional Chinese & Korean).
        let lang_raw = ctx.input.get(0..8).unwrap_or(&[]);
        let lang_end = lang_raw
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(lang_raw.len());
        let lang = std::str::from_utf8(&lang_raw[..lang_end]).unwrap_or("");
        let order: [usize; SHARED_FONT_COUNT] = if lang.starts_with("zh-Hans") || lang == "zh-CN" {
            [1, 2, 0, 5, 3, 4, 6]
        } else if lang.starts_with("zh-Hant") || lang == "zh-TW" {
            [3, 0, 5, 1, 2, 4, 6]
        } else if lang.starts_with("ko") {
            [4, 0, 5, 1, 2, 3, 6]
        } else {
            [0, 5, 1, 2, 3, 4, 6]
        };

        let any_present = metadata.iter().any(|&(_, sz)| sz > 0);
        let mut writes: Vec<(u64, Vec<u8>)> = Vec::new();
        let mut loaded: u32 = 0;
        for (slot, &ty) in order.iter().enumerate() {
            let (offset, size) = metadata[ty];
            // Skip absent 7th slot (`NintendoExtended2`) when a Switch 1 firmware
            // didn't include it, while keeping the 6 classic slots ordered for
            // Switch 1 titles that inspect all 6 entries.
            if ty >= 6 && size == 0 {
                continue;
            }
            let off = u64::try_from(slot).unwrap_or(0) * 4;
            if off + 4 > types_size || off + 4 > offsets_size || off + 4 > sizes_size {
                break;
            }
            let ty_u32 = u32::try_from(ty).unwrap_or(0);
            writes.push((types_addr + off, ty_u32.to_le_bytes().to_vec()));
            writes.push((offsets_addr + off, offset.to_le_bytes().to_vec()));
            writes.push((sizes_addr + off, size.to_le_bytes().to_vec()));
            loaded += 1;
        }

        // First return value is `bool fonts_are_loaded` (`u8` padded to `u32`),
        // followed by `u32 font_count` (`loaded`).
        let loaded_flag = u32::from(any_present && loaded > 0);
        let mut output = loaded_flag.to_le_bytes().to_vec();
        output.extend_from_slice(&loaded.to_le_bytes());
        ServiceReply {
            guest_writes: writes,
            ..ServiceReply::ok(output)
        }
    }
}

impl IpcService for SharedFontManager {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // RequestLoad(u32): the fonts are already resident; nothing to do.
            cmd::REQUEST_LOAD => ServiceReply::ok(vec![]),
            // GetLoadState(u32) -> u32: 1 (loaded) for every font, as in C#.
            cmd::GET_LOAD_STATE => ServiceReply::ok(1u32.to_le_bytes().to_vec()),
            // GetFontSize(u32) -> u32.
            cmd::GET_FONT_SIZE => {
                let size = self.state.lock().font_size(read_font_type(ctx));
                ServiceReply::ok(size.to_le_bytes().to_vec())
            }
            // GetSharedMemoryAddressOffset(u32) -> u32.
            cmd::GET_SHARED_MEMORY_ADDRESS_OFFSET => {
                let offset = self.state.lock().font_data_offset(read_font_type(ctx));
                ServiceReply::ok(offset.to_le_bytes().to_vec())
            }
            // GetSharedMemoryNativeHandle() -> handle<copy> to the font block.
            cmd::GET_SHARED_MEMORY_NATIVE_HANDLE => {
                let mem = ServiceMemory::shared(Arc::clone(&self.state) as Arc<dyn MemorySource>);
                self.pending.push(mem);
                ServiceReply::ok(vec![])
            }
            // GetSharedFontInOrderOfPriority[ForSystem](bytes<8>) -> (u32, u32, 3x buffer<6>).
            cmd::GET_SHARED_FONT_IN_ORDER_OF_PRIORITY
            | cmd::GET_SHARED_FONT_IN_ORDER_OF_PRIORITY_FOR_SYSTEM => {
                self.shared_font_in_order_of_priority(ctx)
            }
            // Switch 2 (`Ounce`): GetBuiltInFontSharedMemory() -> (u32 size, handle<copy>).
            cmd::GET_BUILT_IN_FONT_SHARED_MEMORY => {
                let size = u32::try_from(self.state.lock().block_size()).unwrap_or(0x0110_0000);
                let mem = ServiceMemory::shared(Arc::clone(&self.state) as Arc<dyn MemorySource>);
                self.pending.push(mem);
                ServiceReply::ok(size.to_le_bytes().to_vec())
            }
            // Switch 2 (`Ounce`): GetBuiltInFontData(u8 font_type, u8 flag) ->
            // u8 loaded at +0, 12-byte entry {u8 type, u8 flag, u16 pad, u32 offset, u32 size} at +4.
            cmd::GET_BUILT_IN_FONT_DATA => Self::built_in_font_data(&self.state, ctx),
            // Switch 2 (`Ounce`): GetBuiltInFontDataSet(A buf u8 types, u64 lang, u8 flag) ->
            // B buf of 12-byte entries, u8 loaded at +0, u32 count at +4.
            cmd::GET_BUILT_IN_FONT_DATA_SET => Self::built_in_font_data_set(&self.state, ctx),
            cmd::REQUEST_LOAD_NX_FONT => {
                self.pending_objects
                    .push(Box::new(NxFontLoader::new(Arc::clone(&self.state))));
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn dispatch_with_memory(
        &mut self,
        ctx: &ServiceContext,
        _in_objects: &[&dyn IpcService],
        memory: Option<&dyn RequestMemory>,
    ) -> ServiceReply {
        if ctx.command_id == cmd::REQUEST_LOAD_NX_FONT {
            let mut guest_writes = Vec::new();
            if let (Some(&handle), Some(memory)) = (ctx.request.copy_handles.first(), memory) {
                #[allow(clippy::cast_possible_wrap)]
                if let Some((tmem_va, tmem_size)) = memory.resolve_transfer_memory(handle as i32) {
                    let guard = self.state.lock();
                    let used_end = guard
                        .fonts
                        .iter()
                        .map(|f| {
                            if f.size == 0 {
                                0usize
                            } else {
                                usize::try_from(f.offset)
                                    .unwrap_or(0)
                                    .saturating_add(8)
                                    .saturating_add(usize::try_from(f.size).unwrap_or(0))
                            }
                        })
                        .max()
                        .unwrap_or(0)
                        .min(guard.block.len());
                    let copy_len = used_end.min(usize::try_from(tmem_size).unwrap_or(usize::MAX));
                    if copy_len > 0 {
                        guest_writes.push((tmem_va, guard.block[..copy_len].to_vec()));
                    }
                }
            }
            self.pending_objects
                .push(Box::new(NxFontLoader::new(Arc::clone(&self.state))));
            return ServiceReply {
                guest_writes,
                ..ServiceReply::ok(vec![])
            };
        }
        self.dispatch(ctx)
    }

    fn take_pending_memories(&mut self) -> Vec<ServiceMemory> {
        std::mem::take(&mut self.pending)
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending_objects)
    }
}

/// Switch 2 (`Ounce`) `pl:u` NX-font session returned by `RequestLoadNxFont` (cmd 2100).
/// Exposes `cmd 0` (`GetNxFontData`, same wire layout as `pl::2010`) and
/// `cmd 1` (`GetNxFontDataSet`, same wire layout as `pl::2020`).
struct NxFontLoader {
    state: Arc<Mutex<SharedFont>>,
}

impl NxFontLoader {
    const fn new(state: Arc<Mutex<SharedFont>>) -> Self {
        Self { state }
    }
}

impl IpcService for NxFontLoader {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            0 => SharedFontManager::built_in_font_data(&self.state, ctx),
            1 => SharedFontManager::built_in_font_data_set(&self.state, ctx),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        BFTTF_MAGIC, FONT_KEY, SHARED_FONT_COUNT, SIZE_KEY, SharedFont, SharedFontManager,
        decrypt_bfttf,
    };
    use crate::sf::cmif::{self, CmifOutHeader};
    use crate::sf::hipc::HipcMessage;
    use crate::sf::server::{SM_HANDLE, ServerManager, service_name};
    use parking_lot::Mutex;
    use std::sync::Arc;

    /// Encrypt `data` into a raw BFTTF archive (the inverse of [`decrypt_bfttf`]):
    /// `magic ^ key`, a size field, then each `u32` combined by XOR with the key.
    fn encrypt_bfttf(data: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&(BFTTF_MAGIC ^ FONT_KEY).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // size field (ignored on decrypt)
        for chunk in data.chunks(4) {
            let mut word = [0u8; 4];
            word[..chunk.len()].copy_from_slice(chunk);
            let enc = u32::from_le_bytes(word) ^ FONT_KEY;
            out.extend_from_slice(&enc.to_le_bytes());
        }
        out
    }

    fn req(command_id: u32, args: &[u8]) -> Vec<u8> {
        HipcMessage {
            kind: 4,
            raw_data: cmif::build_request(command_id, args),
            ..HipcMessage::default()
        }
        .encode()
    }

    fn out_u32(reply: &[u8]) -> u32 {
        u32::from_le_bytes(
            HipcMessage::parse(reply).unwrap().raw_data[16..20]
                .try_into()
                .unwrap(),
        )
    }

    #[test]
    fn decrypt_round_trips_bfttf() {
        let payload: Vec<u8> = (0u32..64).flat_map(u32::to_le_bytes).collect();
        let archive = encrypt_bfttf(&payload);
        assert_eq!(decrypt_bfttf(&archive), payload);
        // A short archive yields nothing rather than panicking.
        assert_eq!(decrypt_bfttf(&[0u8; 4]), [] as [u8; 0]);
    }

    #[test]
    fn lays_out_fonts_with_headers() {
        // Two non-empty fonts; the rest empty.
        let f0: Vec<u8> = (0u32..16).flat_map(u32::to_le_bytes).collect(); // 64 bytes
        let f1: Vec<u8> = (100u32..108).flat_map(u32::to_le_bytes).collect(); // 32 bytes
        let a0 = encrypt_bfttf(&f0);
        let a1 = encrypt_bfttf(&f1);
        let empty = encrypt_bfttf(&[]);
        let font = SharedFont::from_bfttf([&a0, &a1, &empty, &empty, &empty, &empty, &empty]);

        // Font 0: header at offset 0, data at offset 8.
        assert_eq!(font.font_size(0), 64);
        assert_eq!(font.font_data_offset(0), 8);
        // Font 1: header right after font 0's data (8 + 64 = 72), data at 80.
        assert_eq!(font.font_size(1), 32);
        assert_eq!(font.font_data_offset(1), 80);

        // The block carries the BFTTF magic + byte-swapped (size ^ key) header,
        // then the decrypted data, for each font.
        assert_eq!(&font.block[0..4], &BFTTF_MAGIC.to_le_bytes());
        assert_eq!(
            &font.block[4..8],
            &(64u32 ^ SIZE_KEY).swap_bytes().to_le_bytes()
        );
        assert_eq!(&font.block[8..72], &f0[..]);
        assert_eq!(&font.block[72..76], &BFTTF_MAGIC.to_le_bytes());
        assert_eq!(&font.block[80..112], &f1[..]);

        // Out-of-range indices are zero, not a panic.
        assert_eq!(font.font_size(SHARED_FONT_COUNT), 0);
        assert_eq!(font.font_data_offset(SHARED_FONT_COUNT + 5), 0);
    }

    /// E2E: a guest opens `pl:u`, requests load, reads each font's size/offset,
    /// and fetches the shared-memory handle backing the real font block.
    #[test]
    fn guest_drives_shared_font_over_ipc() {
        let f0: Vec<u8> = (0u32..16).flat_map(u32::to_le_bytes).collect();
        let a0 = encrypt_bfttf(&f0);
        let empty = encrypt_bfttf(&[]);
        let state = Arc::new(Mutex::new(SharedFont::from_bfttf([
            &a0, &empty, &empty, &empty, &empty, &empty, &empty,
        ])));
        let mut server = ServerManager::new();
        server.register_service("pl:u", Box::new(SharedFontManager::new(Arc::clone(&state))));

        let get = req(1, &service_name("pl:u").to_le_bytes());
        let pl = HipcMessage::parse(&server.process(SM_HANDLE, &get).unwrap())
            .unwrap()
            .move_handles[0];

        // RequestLoad + GetLoadState: ack and "loaded".
        assert_eq!(
            CmifOutHeader::parse(
                &HipcMessage::parse(&server.process(pl, &req(0, &0u32.to_le_bytes())).unwrap())
                    .unwrap()
                    .raw_data
            )
            .unwrap()
            .result,
            0
        );
        let reply = server.process(pl, &req(1, &0u32.to_le_bytes())).unwrap();
        assert_eq!(out_u32(&reply), 1);

        // GetFontSize / GetSharedMemoryAddressOffset for font 0.
        let reply = server.process(pl, &req(2, &0u32.to_le_bytes())).unwrap();
        assert_eq!(out_u32(&reply), 64);
        let reply = server.process(pl, &req(3, &0u32.to_le_bytes())).unwrap();
        assert_eq!(out_u32(&reply), 8);

        // GetSharedMemoryNativeHandle -> a real handle backing the font block; the
        // bytes at the reported offset are the decrypted font 0 data.
        let reply = server.process(pl, &req(4, &[])).unwrap();
        let shm_handle = HipcMessage::parse(&reply).unwrap().copy_handles[0];
        let block = server
            .read_memory(shm_handle)
            .expect("real font shared memory");
        assert_eq!(&block[8..72], &f0[..]);
    }

    #[test]
    fn get_shared_font_in_order_of_priority_reports_loaded_flag() {
        use crate::sf::hipc::HipcBufferDescriptor;
        use crate::sf::service::{IpcService, ServiceContext};

        let f0 = encrypt_bfttf(&[0xABu8; 64]);
        let font = SharedFont::from_bfttf([&f0, &[], &[], &[], &[], &[], &[]]);
        let mut mgr = SharedFontManager::new(Arc::new(Mutex::new(font)));

        let lang_code = 1u64.to_le_bytes(); // en-US
        let mut msg = HipcMessage::default();
        msg.recv_buffers.push(HipcBufferDescriptor {
            address: 0x1000,
            size: 24,
            mode: 0,
        });
        msg.recv_buffers.push(HipcBufferDescriptor {
            address: 0x2000,
            size: 24,
            mode: 0,
        });
        msg.recv_buffers.push(HipcBufferDescriptor {
            address: 0x3000,
            size: 24,
            mode: 0,
        });
        let ctx = ServiceContext {
            command_id: 5,
            input: &lang_code,
            request: &msg,
        };

        let reply = mgr.dispatch(&ctx);
        assert_eq!(reply.result, 0);
        // Raw reply layout: [fonts_are_loaded: u32 (0/1), font_count: u32].
        let loaded = u32::from_le_bytes(reply.output[0..4].try_into().unwrap());
        let count = u32::from_le_bytes(reply.output[4..8].try_into().unwrap());
        assert_eq!(
            loaded, 1,
            "GetSharedFontInOrderOfPriority must report fonts_are_loaded == 1"
        );
        assert_eq!(count, 6);
        assert_eq!(reply.guest_writes.len(), 18);
    }
}
