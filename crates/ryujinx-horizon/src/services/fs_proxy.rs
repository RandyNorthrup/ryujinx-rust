// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! `fsp-srv` -- `IFileSystemProxy`, the file-system service the runtime's `fs`
//! library talks to.
//!
//! Every process's `fs` client library opens `fsp-srv`, calls
//! `SetCurrentProcess`, and queries the global access-log mode before doing any
//! file I/O; it then opens file systems / data storage as sub-interface
//! (`IFileSystem` / `IStorage` / `IFile`) objects. This is the faithful boot
//! handshake; the storage-opening commands are added as a booting guest reaches
//! them.
//!
//! Mirrors C# `Ryujinx.HLE.HOS.Services.Fs.IFileSystemProxy`.

use std::sync::Arc;

use parking_lot::Mutex;

use crate::services::save_data::{
    HostFileSystem, MultiCommitManager, SaveDataAttribute, SaveDataCreationInfo, SaveDataExtraData,
    SaveDataFilter, SaveDataInfoReader, SharedSaveData, rc as fs_rc,
};
use crate::services::{UNKNOWN_COMMAND, result};
use crate::sf::event::ServiceEvent;
use crate::sf::service::{
    ConcurrentIpcService, IpcService, RequestMemory, ServiceContext, ServiceReply,
};

/// A read-only data storage (an `IStorage` backing): the running program's `RomFS`.
///
/// Implemented either by an in-memory byte image (small system titles) or by an
/// on-demand reader that decrypts ranges of a multi-GB NCA `RomFS` section
/// straight from the memory-mapped package (so it is never read whole).
pub trait DataStorage: Send + Sync {
    /// Total size of the storage in bytes (the `IStorage::GetSize` value).
    fn size(&self) -> u64;
    /// Read `buf.len()` bytes starting at `offset` into `buf`. Returns `false`
    /// if the range is out of bounds or cannot be read.
    fn read(&self, offset: u64, buf: &mut [u8]) -> bool;
}

/// In-memory data storage over a fixed byte image (a small system title's
/// `RomFS`, or a test fixture).
pub struct InMemoryStorage {
    bytes: Arc<[u8]>,
}

impl InMemoryStorage {
    /// Wrap `bytes` as a read-only in-memory storage.
    #[must_use]
    pub const fn new(bytes: Arc<[u8]>) -> Self {
        Self { bytes }
    }
}

impl DataStorage for InMemoryStorage {
    fn size(&self) -> u64 {
        u64::try_from(self.bytes.len()).unwrap_or(u64::MAX)
    }

    fn read(&self, offset: u64, buf: &mut [u8]) -> bool {
        let Ok(start) = usize::try_from(offset) else {
            return false;
        };
        let Some(end) = start.checked_add(buf.len()) else {
            return false;
        };
        let Some(slice) = self.bytes.get(start..end) else {
            return false;
        };
        buf.copy_from_slice(slice);
        true
    }
}

/// Shared slot holding the running program's data-storage (`RomFS`).
///
/// Set by the loader once the program is known. `fsp-srv` is registered at boot
/// -- before any program is loaded -- so the storage arrives through this slot
/// rather than the constructor. `None` until a program with a `RomFS` is bound.
pub type DataStorageSlot = Arc<Mutex<Option<Arc<dyn DataStorage>>>>;

/// Dynamic resolver for `OpenDataStorageByDataId(storage_id, data_id)` (cmd 202),
/// opening firmware system-data archives (e.g. `0100000000000809`) or AOC data
/// storages on demand.
pub type SystemDataStorageLoader =
    Arc<dyn Fn(u8, u64) -> Option<Arc<dyn DataStorage>> + Send + Sync>;

/// Shared slot holding the optional [`SystemDataStorageLoader`].
pub type SystemDataStorageSlot = Arc<Mutex<Option<SystemDataStorageLoader>>>;

/// `fsp-srv` (`IFileSystemProxy`) command ids (port of the C# `CommandCmif`
/// attributes).
mod command {
    /// `SetCurrentProcess(u64, pid)` -- the `fs` client registers its process.
    pub const SET_CURRENT_PROCESS: u32 = 1;
    /// `OpenBisFileSystem(u32 partitionId, path) -> object<IFileSystem>`.
    pub const OPEN_BIS_FILE_SYSTEM: u32 = 11;
    /// `OpenSdCardFileSystem() -> object<IFileSystem>`.
    pub const OPEN_SD_CARD_FILE_SYSTEM: u32 = 18;
    /// `DeleteSaveDataFileSystem(u64 saveDataId)`.
    pub const DELETE_SAVE_DATA: u32 = 21;
    /// `CreateSaveDataFileSystem(SaveDataAttribute, SaveDataCreationInfo, SaveDataMetaInfo)`.
    pub const CREATE_SAVE_DATA: u32 = 22;
    /// `CreateSaveDataFileSystemBySystemSaveDataId(SaveDataAttribute, SaveDataCreationInfo)`.
    pub const CREATE_SYSTEM_SAVE_DATA: u32 = 23;
    /// `DeleteSaveDataFileSystemBySaveDataSpaceId(u8 spaceId, u64 saveDataId)`.
    pub const DELETE_SAVE_DATA_BY_SPACE_ID: u32 = 25;
    /// `IsExFatSupported() -> u8`.
    pub const IS_EX_FAT_SUPPORTED: u32 = 27;
    /// `DeleteSaveDataFileSystemBySaveDataAttribute(u8 spaceId, SaveDataAttribute)`.
    pub const DELETE_SAVE_DATA_BY_ATTRIBUTE: u32 = 28;
    /// `ExtendSaveDataFileSystem(u8 spaceId, u64 saveDataId, s64 dataSize, s64 journalSize)`.
    pub const EXTEND_SAVE_DATA: u32 = 32;
    /// `DeleteCacheStorage(u16 index)`.
    pub const DELETE_CACHE_STORAGE: u32 = 33;
    /// `GetCacheStorageSize(u16 index) -> (s64 dataSize, s64 journalSize)`.
    pub const GET_CACHE_STORAGE_SIZE: u32 = 34;
    /// `CreateSaveDataFileSystemWithHashSalt(SaveDataAttribute, SaveDataCreationInfo, SaveDataMetaInfo, HashSalt)`.
    pub const CREATE_SAVE_DATA_WITH_HASH_SALT: u32 = 35;
    /// `GetCacheStorageTargetMedia() -> u32 media` (`1` = Nand).
    pub const GET_CACHE_STORAGE_TARGET_MEDIA: u32 = 37;
    /// `OpenSaveDataFileSystem(u8 spaceId, SaveDataAttribute) -> object<IFileSystem>`.
    pub const OPEN_SAVE_DATA: u32 = 51;
    /// `OpenSaveDataFileSystemBySystemSaveDataId(u8 spaceId, SaveDataAttribute) -> object<IFileSystem>`.
    pub const OPEN_SYSTEM_SAVE_DATA: u32 = 52;
    /// `OpenReadOnlySaveDataFileSystem(u8 spaceId, SaveDataAttribute) -> object<IFileSystem>`.
    pub const OPEN_READ_ONLY_SAVE_DATA: u32 = 53;
    /// `ReadSaveDataFileSystemExtraDataBySaveDataSpaceId(u8, u64) -> buffer<0x200, 6>`.
    pub const READ_EXTRA_DATA_BY_SPACE_ID: u32 = 57;
    /// `ReadSaveDataFileSystemExtraData(u64) -> buffer<0x200, 6>`.
    pub const READ_EXTRA_DATA: u32 = 58;
    /// `WriteSaveDataFileSystemExtraData(u8, u64, buffer<0x200, 5>)` (flags only).
    pub const WRITE_EXTRA_DATA: u32 = 59;
    /// `OpenSaveDataInfoReader() -> object<ISaveDataInfoReader>`.
    pub const OPEN_SAVE_DATA_INFO_READER: u32 = 60;
    /// `OpenSaveDataInfoReaderBySaveDataSpaceId(u8) -> object<ISaveDataInfoReader>`.
    pub const OPEN_SAVE_DATA_INFO_READER_BY_SPACE_ID: u32 = 61;
    /// `OpenSaveDataInfoReaderOnlyCacheStorage() -> object<ISaveDataInfoReader>`.
    pub const OPEN_SAVE_DATA_INFO_READER_ONLY_CACHE_STORAGE: u32 = 62;
    /// `UpdateSaveDataMacForDebug(u8 spaceId, u64 saveDataId)`.
    pub const UPDATE_SAVE_DATA_MAC_FOR_DEBUG: u32 = 65;
    /// `WriteSaveDataFileSystemExtraDataWithMask(u64, u8, buffer data, buffer mask)`.
    pub const WRITE_EXTRA_DATA_WITH_MASK: u32 = 66;
    /// `FindSaveDataWithFilter(u8 spaceId, SaveDataFilter) -> (s64, buffer<0x60, 6>)`.
    pub const FIND_SAVE_DATA_WITH_FILTER: u32 = 67;
    /// `OpenSaveDataInfoReaderWithFilter(u8 spaceId, SaveDataFilter) -> object<ISaveDataInfoReader>`.
    pub const OPEN_SAVE_DATA_INFO_READER_WITH_FILTER: u32 = 68;
    /// `ReadSaveDataFileSystemExtraDataBySaveDataAttribute(u8, SaveDataAttribute) -> buffer`.
    pub const READ_EXTRA_DATA_BY_ATTRIBUTE: u32 = 69;
    /// `WriteSaveDataFileSystemExtraDataWithMaskBySaveDataAttribute(u8, attr, data, mask)`.
    pub const WRITE_EXTRA_DATA_WITH_MASK_BY_ATTRIBUTE: u32 = 70;
    /// `ReadSaveDataFileSystemExtraDataWithMaskBySaveDataAttribute(u8, attr, mask) -> buffer`.
    pub const READ_EXTRA_DATA_WITH_MASK_BY_ATTRIBUTE: u32 = 71;
    /// `OpenSaveDataMetaFile(u8 spaceId, SaveDataAttribute, u32 metaType) -> object<IFile>`.
    pub const OPEN_SAVE_DATA_META_FILE: u32 = 80;
    /// `ListAccessibleSaveDataOwnerId(...) -> (u32 count, buffer)`.
    pub const LIST_ACCESSIBLE_SAVE_DATA_OWNER_ID: u32 = 84;
    /// `OpenSaveDataTransferProhibiter(u64 applicationId) -> object`.
    pub const OPEN_SAVE_DATA_TRANSFER_PROHIBITER: u32 = 85;
    /// `OpenImageDirectoryFileSystem(u32 id) -> object<IFileSystem>`.
    pub const OPEN_IMAGE_DIRECTORY_FILE_SYSTEM: u32 = 100;
    /// `OpenContentStorageFileSystem(u32 id) -> object<IFileSystem>`.
    pub const OPEN_CONTENT_STORAGE_FILE_SYSTEM: u32 = 110;
    /// `OpenDataStorageByCurrentProcess() -> object<IStorage>` -- the running
    /// program's own `RomFS` as a raw storage stream.
    pub const OPEN_DATA_STORAGE_BY_CURRENT_PROCESS: u32 = 200;
    /// `OpenDataStorageByApplicationId(u64 applicationId) -> object<IStorage>`.
    pub const OPEN_DATA_STORAGE_BY_APPLICATION_ID: u32 = 201;
    /// `OpenDataStorageByDataId(u8 storage_id, u64 data_id) -> object<IStorage>`
    /// -- opens a firmware system-data archive or AOC data storage.
    pub const OPEN_DATA_STORAGE_BY_DATA_ID: u32 = 202;
    /// `OpenPatchDataStorageByCurrentProcess() -> object<IStorage>` -- the
    /// running program's patched `RomFS` storage (mirrors C# `IFileSystemProxy`
    /// cmd 203, which returns the process's `RomFS`).
    pub const OPEN_PATCH_DATA_STORAGE_BY_CURRENT_PROCESS: u32 = 203;
    /// `OpenDataStorageByProgramId(u64 programId) -> object<IStorage>`.
    pub const OPEN_DATA_STORAGE_BY_PROGRAM_ID: u32 = 204;
    /// `OpenDataStorageWithProgramIndex(u8 program_index) -> object<IStorage>`.
    pub const OPEN_DATA_STORAGE_WITH_PROGRAM_INDEX: u32 = 205;
    /// `OpenDeviceOperator() -> object<IDeviceOperator>`.
    pub const OPEN_DEVICE_OPERATOR: u32 = 400;
    /// `OpenSdCardDetectionEventNotifier() -> object<IEventNotifier>`.
    pub const OPEN_SD_CARD_DETECTION_EVENT_NOTIFIER: u32 = 500;
    /// `OpenGameCardDetectionEventNotifier() -> object<IEventNotifier>`.
    pub const OPEN_GAME_CARD_DETECTION_EVENT_NOTIFIER: u32 = 501;
    /// `SetSdCardEncryptionSeed(bytes<16> seed)`.
    pub const SET_SD_CARD_ENCRYPTION_SEED: u32 = 601;
    /// `DisableAutoSaveDataCreation()`.
    pub const DISABLE_AUTO_SAVE_DATA_CREATION: u32 = 1003;
    /// `SetGlobalAccessLogMode(u32 mode)`.
    pub const SET_GLOBAL_ACCESS_LOG_MODE: u32 = 1004;
    /// `GetGlobalAccessLogMode() -> u32 mode`.
    pub const GET_GLOBAL_ACCESS_LOG_MODE: u32 = 1005;
    /// `OutputAccessLogToSdCard(buffer<bytes, 5> log_text)`.
    pub const OUTPUT_ACCESS_LOG_TO_SD_CARD: u32 = 1006;
    /// `GetProgramIndexForAccessLog() -> (u32 index, u32 count)`.
    pub const GET_PROGRAM_INDEX_FOR_ACCESS_LOG: u32 = 1011;
    /// `OpenMultiCommitManager() -> object<IMultiCommitManager>` (6.0.0+).
    pub const OPEN_MULTI_COMMIT_MANAGER: u32 = 1200;
}

/// `IStorage` command ids (the raw storage interface a data-storage object
/// exposes; port of C# `StorageInterfaceAdapter`).
mod storage_command {
    /// `Read(s64 offset, s64 size) -> buffer<bytes, 0x46>`.
    pub const READ: u32 = 0;
    /// `GetSize() -> s64 size`.
    pub const GET_SIZE: u32 = 4;
    /// `OperateRange(u32 op_id, s64 offset, s64 size) -> QueryRangeInfo (0x40)`.
    pub const OPERATE_RANGE: u32 = 5;
}

/// Chunk size (1 MiB) for zero-copy streaming `IStorage::Read` directly into
/// guest memory via [`RequestMemory::write`], avoiding multi-megabyte per-read
/// heap allocations and copies while cutting storage read / syscall roundtrips
/// 4x on large Switch 2 asset streams.
const STORAGE_STREAM_CHUNK_SIZE: usize = 1024 * 1024;

thread_local! {
    /// Reusable per-thread up-to-1 MiB scratch buffer for [`StorageObject::read`].
    static STORAGE_READ_SCRATCH: std::cell::RefCell<Vec<u8>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// An `IStorage` over a [`DataStorage`] (the program's `RomFS`). Serves `Read`
/// and `GetSize`; the storage is read-only.
pub struct StorageObject {
    data: Arc<dyn DataStorage>,
}

impl StorageObject {
    /// Wrap `data` as a read-only `IStorage`.
    #[must_use]
    pub fn new(data: Arc<dyn DataStorage>) -> Self {
        Self { data }
    }

    /// `Read(s64 offset, s64 size)`: return `[offset, offset + size)` of the
    /// storage into the caller's receive buffer. The whole range must be in
    /// bounds (matching nnSDK `IStorage::Read`); an out-of-range request is the
    /// `fs` "out of range" result. Bounds the host allocation against both the
    /// backing storage size and the caller's declared output buffer so a
    /// malformed guest request cannot trigger an OOM abort.
    ///
    /// When `memory` supports direct guest writes ([`RequestMemory::write`])
    /// and an output buffer is present, streams directly into guest memory in
    /// 1 MiB chunks via a thread-local scratch buffer (returning empty
    /// `recv_data`), falling back to `ServiceReply::recv_data` otherwise.
    fn read(&self, ctx: &ServiceContext, memory: Option<&dyn RequestMemory>) -> ServiceReply {
        const MAX_UNBOUNDED_READ: u64 = 64 * 1024 * 1024;
        static SVC_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        static FS_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let Some(bytes) = ctx.input.get(0..16) else {
            return ServiceReply::err(result(2, 4));
        };
        let offset = u64::from_le_bytes(bytes[0..8].try_into().expect("8 bytes"));
        let size = u64::from_le_bytes(bytes[8..16].try_into().expect("8 bytes"));
        let out_buf = ctx.request.out_buffer(0);
        if let Some((_, buf_size)) = out_buf {
            if size > buf_size {
                return ServiceReply::err(fs_rc::OUT_OF_RANGE);
            }
        } else if size > MAX_UNBOUNDED_READ {
            return ServiceReply::err(fs_rc::OUT_OF_RANGE);
        }
        let Some(end) = offset.checked_add(size) else {
            return ServiceReply::err(result(2, 4));
        };
        if end > self.data.size() {
            return ServiceReply::err(result(2, 4));
        }
        let Ok(len) = usize::try_from(size) else {
            return ServiceReply::err(result(2, 4));
        };
        if len == 0 {
            return ServiceReply::ok_empty();
        }

        let svc_trace = *SVC_TRACE.get_or_init(|| std::env::var_os("RYUJINX_SVC_TRACE").is_some());
        let fs_trace = *FS_TRACE.get_or_init(|| std::env::var_os("RYUJINX_FS_TRACE").is_some());

        // Zero-copy 1 MiB chunked streaming directly into guest memory.
        if !svc_trace && !fs_trace {
            if let (Some(mem), Some((dst_va, _))) = (memory, out_buf) {
                return self.read_streaming(offset, len, dst_va, mem);
            }
        }

        let mut buf = vec![0u8; len];
        if self.data.read(offset, &mut buf) {
            if svc_trace {
                use std::fmt::Write as _;
                let mut head = String::new();
                for b in buf.iter().take(16) {
                    let _ = write!(head, "{b:02x}");
                }
                eprintln!(
                    "[fs] IStorage::Read(offset={offset:#x}, size={size:#x}) of {} -> [{head}]",
                    self.data.size()
                );
            }
            // A richer, dedicated read trace for the Oodle/archive frontier:
            // sequence number + head and tail bytes, so a compressed chunk fed to
            // the guest's Oodle decoder can be recognized (a valid OodleLZ stream
            // has a structured header) and correlated against the failing decode.
            if fs_trace {
                use std::fmt::Write as _;
                use std::sync::atomic::{AtomicU64, Ordering};
                static SEQ: AtomicU64 = AtomicU64::new(0);
                let seq = SEQ.fetch_add(1, Ordering::Relaxed);
                let mut head = String::new();
                for b in buf.iter().take(48) {
                    let _ = write!(head, "{b:02x}");
                }
                let mut tail = String::new();
                for b in buf.iter().rev().take(16).rev() {
                    let _ = write!(tail, "{b:02x}");
                }
                eprintln!(
                    "[fs-read] #{seq} offset={offset:#x} size={size:#x} head=[{head}] tail=[{tail}]"
                );
                // Optionally dump the whole buffer for offline analysis (locating
                // an embedded Oodle block / a FlatBuffer index entry) -- the Oodle
                // archive frontier needs the exact bytes, which are too large for a
                // log line.
                if let Some(dir) = std::env::var_os("RYUJINX_FS_DUMP_DIR") {
                    let path = std::path::Path::new(&dir)
                        .join(format!("read_{seq:03}_off_{offset:x}_sz_{size:x}.bin"));
                    let _ = std::fs::write(&path, &buf);
                }
            }
            ServiceReply {
                recv_data: buf,
                ..ServiceReply::ok(vec![])
            }
        } else {
            ServiceReply::err(result(2, 4))
        }
    }

    /// Streams `len` bytes from `offset` straight into guest `dst_va`, first
    /// attempting a zero-copy in-place read via [`RequestMemory::with_write_slice`]
    /// (bypassing the scratch copy when `[dst_va, dst_va + len)` is
    /// page-contiguous and not write-tracked) and falling back to 1 MiB chunked
    /// streaming through [`STORAGE_READ_SCRATCH`] + [`RequestMemory::write`]
    /// (or [`ServiceReply::recv_data`] if `mem.write` returns `false`).
    fn read_streaming(
        &self,
        offset: u64,
        len: usize,
        dst_va: u64,
        mem: &dyn RequestMemory,
    ) -> ServiceReply {
        enum StreamOutcome {
            Done,
            Error,
            Fallback(Vec<u8>),
        }

        if dst_va != 0
            && mem.with_write_slice(dst_va, len, &mut |dst| self.data.read(offset, dst))
                == Some(true)
        {
            return ServiceReply::ok_empty();
        }

        let outcome = STORAGE_READ_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let target_cap = len.min(STORAGE_STREAM_CHUNK_SIZE);
            if scratch.len() < target_cap {
                scratch.resize(target_cap, 0);
            }
            let mut done = 0usize;
            while done < len {
                let chunk = (len - done).min(STORAGE_STREAM_CHUNK_SIZE);
                let src_off = offset.saturating_add(u64::try_from(done).unwrap_or(0));
                if !self.data.read(src_off, &mut scratch[..chunk]) {
                    return StreamOutcome::Error;
                }
                let dst = dst_va.wrapping_add(u64::try_from(done).unwrap_or(0));
                if !mem.write(dst, &scratch[..chunk]) {
                    if done == 0 {
                        let mut buf = vec![0u8; len];
                        buf[..chunk].copy_from_slice(&scratch[..chunk]);
                        if chunk < len
                            && !self.data.read(
                                offset.saturating_add(u64::try_from(chunk).unwrap_or(0)),
                                &mut buf[chunk..],
                            )
                        {
                            return StreamOutcome::Error;
                        }
                        return StreamOutcome::Fallback(buf);
                    }
                    return StreamOutcome::Error;
                }
                done += chunk;
            }
            StreamOutcome::Done
        });

        match outcome {
            StreamOutcome::Done => ServiceReply::ok_empty(),
            StreamOutcome::Error => ServiceReply::err(result(2, 4)),
            StreamOutcome::Fallback(buf) => ServiceReply {
                recv_data: buf,
                ..ServiceReply::ok_empty()
            },
        }
    }
}

impl ConcurrentIpcService for StorageObject {
    fn as_service(&self) -> &dyn IpcService {
        self
    }

    fn dispatch_concurrent(
        &self,
        ctx: &ServiceContext,
        _in_objects: &[&dyn IpcService],
        memory: Option<&dyn RequestMemory>,
    ) -> ServiceReply {
        match ctx.command_id {
            storage_command::GET_SIZE => ServiceReply::ok_u64(self.data.size()),
            storage_command::READ => self.read(ctx, memory),
            storage_command::OPERATE_RANGE => ServiceReply::ok_inline(&[0u8; 0x40]),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

impl IpcService for StorageObject {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        self.dispatch_concurrent(ctx, &[], None)
    }

    fn dispatch_with_memory(
        &mut self,
        ctx: &ServiceContext,
        in_objects: &[&dyn IpcService],
        memory: Option<&dyn RequestMemory>,
    ) -> ServiceReply {
        self.dispatch_concurrent(ctx, in_objects, memory)
    }

    fn as_concurrent(&self) -> Option<Arc<dyn ConcurrentIpcService>> {
        Some(Arc::new(Self {
            data: Arc::clone(&self.data),
        }))
    }
}

/// `IDeviceOperator` (`fsp-srv` cmd 400): queries SD card / game-card insertion & sizing.
struct DeviceOperator {
    sd_root: std::path::PathBuf,
}

impl IpcService for DeviceOperator {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // IsSdCardInserted(0) -> u8 (true).
            0 => ServiceReply::ok(vec![1]),
            // GetSdCardSpeedMode(1) -> i64 (1 = SDR104).
            1 => ServiceReply::ok(1i64.to_le_bytes().to_vec()),
            // GetSdCardCid(2) -> buffer<16>.
            2 => {
                let sz = ctx
                    .request
                    .out_buffer(0)
                    .map_or(16, |(_, s)| usize::try_from(s.min(64)).unwrap_or(16));
                ServiceReply {
                    recv_data: vec![0u8; sz],
                    ..ServiceReply::ok(vec![])
                }
            }
            // GetSdCardUserAreaSize(3) / GetSdCardProtectedAreaSize(4) -> i64.
            3 => {
                let bytes = ryujinx_common::system_interop::host_volume_space(&self.sd_root, false)
                    .unwrap_or(32 * 1024 * 1024 * 1024);
                let sz = i64::try_from(bytes).unwrap_or(i64::MAX);
                ServiceReply::ok(sz.to_le_bytes().to_vec())
            }
            4 => ServiceReply::ok(0i64.to_le_bytes().to_vec()),
            // IsGameCardInserted(200) -> u8 (false).
            200 => ServiceReply::ok(vec![0]),
            // GetGameCardHandle(202) -> u32 (0).
            202 => ServiceReply::ok(0u32.to_le_bytes().to_vec()),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

/// `IEventNotifier` (`fsp-srv` cmds 500/501): vends a detection event handle.
struct EventNotifier {
    event: ServiceEvent,
    pending_events: Vec<ServiceEvent>,
}

impl EventNotifier {
    fn new() -> Self {
        Self {
            event: ServiceEvent::new(),
            pending_events: Vec::new(),
        }
    }
}

impl IpcService for EventNotifier {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // GetEventHandle(0) -> copy handle.
            0 => {
                self.pending_events.push(self.event.clone());
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }
}

/// `ISaveDataTransferProhibiter` (`fsp-srv` cmd 85): lifetime token object.
struct SaveDataTransferProhibiter;

impl IpcService for SaveDataTransferProhibiter {
    fn dispatch(&mut self, _ctx: &ServiceContext) -> ServiceReply {
        ServiceReply::ok(vec![])
    }
}

/// Shared slot for the running application's program id (`fsp-srv` and `am`
/// resolve a save attribute's `ProgramId == 0` to it; set by the loader).
pub type ProgramIdSlot = Arc<Mutex<u64>>;

/// `IFileSystemProxy` -- the `fsp-srv` service.
pub struct FileSystemProxy {
    /// The system-wide access-log mode (`Set`/`GetGlobalAccessLogMode`). The
    /// `fs` library reads this back during init to decide whether to emit access
    /// logs; we persist whatever it sets (default 0 = logging disabled).
    global_access_log_mode: u32,
    /// The running program's data-storage (`RomFS`) bytes, bound by the loader.
    data_storage: DataStorageSlot,
    /// Optional resolver for firmware system-data / AOC archives (`cmd 202`).
    system_data_loader: SystemDataStorageSlot,
    /// The save-data store (shared with `am`'s `EnsureSaveData`).
    save_data: SharedSaveData,
    /// The running application's program id (save-attribute auto-resolution).
    program_id: ProgramIdSlot,
    /// Sub-objects (`IStorage`) staged by the most recent command for the server
    /// to register and hand back as move handles.
    pending: Vec<Box<dyn IpcService>>,
}

impl FileSystemProxy {
    /// Create the file-system proxy over the shared data-storage `slot` (set by
    /// the loader once a program with a `RomFS` is bound), the boot's save-data
    /// store, and the running application's program-id slot.
    #[must_use]
    pub fn new(
        data_storage: DataStorageSlot,
        save_data: SharedSaveData,
        program_id: ProgramIdSlot,
    ) -> Self {
        Self {
            global_access_log_mode: 0,
            data_storage,
            system_data_loader: SystemDataStorageSlot::default(),
            save_data,
            program_id,
            pending: Vec::new(),
        }
    }

    /// Attach the shared [`SystemDataStorageSlot`] used by
    /// `OpenDataStorageByDataId` (cmd 202).
    #[must_use]
    pub fn with_system_data_loader(mut self, slot: SystemDataStorageSlot) -> Self {
        self.system_data_loader = slot;
        self
    }

    /// C# `ResolveDefaultSaveDataReferenceProgramId`: a zero `ProgramId` in a
    /// save attribute names the calling application.
    fn resolve_attribute(&self, mut attribute: SaveDataAttribute) -> SaveDataAttribute {
        if attribute.program_id == 0 {
            let pid = *self.program_id.lock();
            attribute.program_id = if attribute.ty
                == crate::services::save_data::save_data_type::SYSTEM
                || attribute.ty == crate::services::save_data::save_data_type::SYSTEM_BCAT
            {
                pid
            } else {
                pid & !0xF
            };
        }
        attribute
    }

    /// Parse the `(s64 spaceId, SaveDataAttribute)` layout of the save-data
    /// open/read commands.
    fn space_and_attribute(input: &[u8]) -> Result<(u8, SaveDataAttribute), u32> {
        let space = *input.first().ok_or(fs_rc::INVALID_ARGUMENT)?;
        let attribute = SaveDataAttribute::parse(input.get(8..).unwrap_or(&[]))
            .ok_or(fs_rc::INVALID_ARGUMENT)?;
        Ok((space, attribute))
    }

    /// `OpenSaveDataFileSystem` family (cmds 51/52/53): resolve the attribute,
    /// open the save through the store and stage the `IFileSystem` object.
    fn open_save_data(
        &mut self,
        ctx: &ServiceContext,
        system: bool,
        read_only: bool,
    ) -> ServiceReply {
        static FS_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let (space, attribute) = match Self::space_and_attribute(ctx.input) {
            Ok(v) => v,
            Err(e) => return ServiceReply::err(e),
        };
        let attribute = if system {
            // System saves are keyed by static id (bit 63 must be set); no
            // program-id resolution.
            if attribute.static_save_data_id & (1 << 63) == 0 {
                return ServiceReply::err(fs_rc::INVALID_ARGUMENT);
            }
            attribute
        } else {
            self.resolve_attribute(attribute)
        };
        let opened = self.save_data.open_with_mode(space, &attribute, read_only);
        if *FS_TRACE.get_or_init(|| std::env::var_os("RYUJINX_FS_TRACE").is_some()) {
            // The save-data frontier needs the identity of each open (redacting raw
            // user_id bytes to avoid logging user identifiers in cleartext).
            let has_user = attribute.user_id.0 != 0 || attribute.user_id.1 != 0;
            eprintln!(
                "[fs-save] open space={space:?} type={} program={:#x} has_user={has_user} \
                 static_id={:#x} index={} -> {}",
                attribute.ty,
                attribute.program_id,
                attribute.static_save_data_id,
                attribute.index,
                match &opened {
                    Ok(_) => "ok".to_owned(),
                    Err(e) => format!("err={e:#x}"),
                }
            );
        }
        match opened {
            Ok((_, journal)) => {
                self.pending
                    .push(Box::new(HostFileSystem::new(journal, read_only)));
                ServiceReply::ok(vec![])
            }
            Err(e) => ServiceReply::err(e),
        }
    }

    /// `CreateSaveDataFileSystem` (cmd 22) / `...BySystemSaveDataId` (cmd 23).
    fn create_save_data(&self, ctx: &ServiceContext, system: bool) -> ServiceReply {
        let Some(attribute) = SaveDataAttribute::parse(ctx.input) else {
            return ServiceReply::err(fs_rc::INVALID_ARGUMENT);
        };
        let Some(info) = SaveDataCreationInfo::parse(ctx.input.get(0x40..).unwrap_or(&[])) else {
            return ServiceReply::err(fs_rc::INVALID_ARGUMENT);
        };
        let attribute = if system {
            if attribute.static_save_data_id & (1 << 63) == 0 {
                return ServiceReply::err(fs_rc::INVALID_ARGUMENT);
            }
            attribute
        } else {
            self.resolve_attribute(attribute)
        };
        let mut info = info;
        if info.owner_id == 0 {
            // C#: a zero OwnerId is substituted with the caller's program id.
            info.owner_id = *self.program_id.lock();
        }
        let created = match self.save_data.create(info.space_id, &attribute, &info) {
            Ok(id) => id,
            Err(e) => return ServiceReply::err(e),
        };
        if !system {
            // SaveDataMetaInfo at +0x80: s32 size, u8 type (0 = None).
            let meta_size = ctx
                .input
                .get(0x80..0x84)
                .map_or(0, |b| i32::from_le_bytes(b.try_into().expect("4 bytes")));
            let meta_type = ctx.input.get(0x84).copied().unwrap_or(0);
            if meta_type != 0 {
                if let Err(e) = self.save_data.create_meta(
                    info.space_id,
                    attribute.ty,
                    created,
                    meta_type,
                    meta_size,
                ) {
                    return ServiceReply::err(e);
                }
            }
        }
        ServiceReply::ok(vec![])
    }

    /// The `(space, save id)`-keyed extra-data read (cmds 57/58): the receive
    /// buffer must be exactly one 0x200 `SaveDataExtraData` (C# checks null ->
    /// `NullptrArgument`, size -> `InvalidArgument`).
    fn read_extra_data(&self, ctx: &ServiceContext, space: Option<u8>, id: u64) -> ServiceReply {
        match Self::check_extra_buffer(ctx) {
            Ok(()) => {}
            Err(e) => return ServiceReply::err(e),
        }
        match self.save_data.read_extra_data(space, id) {
            Ok(extra) => ServiceReply {
                recv_data: extra.encode().to_vec(),
                ..ServiceReply::ok(vec![])
            },
            Err(e) => ServiceReply::err(e),
        }
    }

    /// The receive buffer of an extra-data read must hold exactly 0x200 bytes.
    fn check_extra_buffer(ctx: &ServiceContext) -> Result<(), u32> {
        let (address, size) = ctx.request.out_buffer(0).unwrap_or((0, 0));
        if address == 0 && size == 0 {
            return Err(fs_rc::NULLPTR_ARGUMENT);
        }
        if size != SaveDataExtraData::SIZE as u64 {
            return Err(fs_rc::INVALID_ARGUMENT);
        }
        Ok(())
    }

    /// Attribute-keyed extra-data commands (69/70/71): C# resolves the special
    /// `AutoResolveCallerProgramId` (`0xFFFF_FFFF_FFFF_FFFE`) then looks the save
    /// up via `GetSaveDataInfo`.
    fn attribute_save_id(&self, space: u8, mut attribute: SaveDataAttribute) -> Result<u64, u32> {
        if attribute.program_id == 0xFFFF_FFFF_FFFF_FFFE {
            attribute.program_id = *self.program_id.lock();
        }
        self.save_data.find_id(space, &attribute)
    }

    /// Find the cache-storage save (`SaveDataType::Cache`) belonging to the
    /// active program at `index` across `User` and `SdUser` spaces.
    fn find_cache_storage(&self, index: u16) -> Option<(u8, u64)> {
        use crate::services::save_data::{save_data_type, space_id};
        let program_id = *self.program_id.lock();
        let app_id = program_id & !0xF;
        for space in [space_id::USER, space_id::SD_USER] {
            for info in self.save_data.list(Some(space)) {
                if info.attribute.ty == save_data_type::CACHE
                    && info.attribute.index == index
                    && (program_id == 0
                        || info.attribute.program_id == program_id
                        || info.attribute.program_id == app_id)
                {
                    return Some((info.space_id, info.save_data_id));
                }
            }
        }
        None
    }

    /// The save-data create/open/delete/extend/cache commands
    /// (fsp-srv 21/22/23/25/28/32/33/34/35/51/52/53).
    fn save_data_management(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // DeleteSaveDataFileSystem(u64 saveDataId).
            command::DELETE_SAVE_DATA => {
                let Some(id) = ctx.input.get(0..8) else {
                    return ServiceReply::err(fs_rc::INVALID_ARGUMENT);
                };
                let id = u64::from_le_bytes(id.try_into().expect("8 bytes"));
                match self.save_data.delete(None, id) {
                    Ok(()) => ServiceReply::ok(vec![]),
                    Err(e) => ServiceReply::err(e),
                }
            }
            // DeleteSaveDataFileSystemBySaveDataSpaceId(s64 spaceId, u64 saveDataId).
            command::DELETE_SAVE_DATA_BY_SPACE_ID => {
                let (Some(&space), Some(id)) = (ctx.input.first(), ctx.input.get(8..16)) else {
                    return ServiceReply::err(fs_rc::INVALID_ARGUMENT);
                };
                let id = u64::from_le_bytes(id.try_into().expect("8 bytes"));
                match self.save_data.delete(Some(space), id) {
                    Ok(()) => ServiceReply::ok(vec![]),
                    Err(e) => ServiceReply::err(e),
                }
            }
            // DeleteSaveDataFileSystemBySaveDataAttribute(u8 spaceId, SaveDataAttribute).
            command::DELETE_SAVE_DATA_BY_ATTRIBUTE => {
                let (space, attribute) = match Self::space_and_attribute(ctx.input) {
                    Ok(v) => v,
                    Err(e) => return ServiceReply::err(e),
                };
                let attribute = self.resolve_attribute(attribute);
                match self
                    .save_data
                    .find_id(space, &attribute)
                    .and_then(|id| self.save_data.delete(Some(space), id))
                {
                    Ok(()) => ServiceReply::ok(vec![]),
                    Err(e) => ServiceReply::err(e),
                }
            }
            // ExtendSaveDataFileSystem(u8 spaceId, u64 saveDataId, s64 dataSize, s64 journalSize).
            command::EXTEND_SAVE_DATA => {
                let (Some(&space), Some(id), Some(data_sz), Some(journal_sz)) = (
                    ctx.input.first(),
                    ctx.input.get(8..16),
                    ctx.input.get(16..24),
                    ctx.input.get(24..32),
                ) else {
                    return ServiceReply::err(fs_rc::INVALID_ARGUMENT);
                };
                let id = u64::from_le_bytes(id.try_into().expect("8 bytes"));
                let data_size = i64::from_le_bytes(data_sz.try_into().expect("8 bytes"));
                let journal_size = i64::from_le_bytes(journal_sz.try_into().expect("8 bytes"));
                match self.save_data.extend(space, id, data_size, journal_size) {
                    Ok(()) => ServiceReply::ok(vec![]),
                    Err(e) => ServiceReply::err(e),
                }
            }
            // DeleteCacheStorage(u16 index) -> ().
            command::DELETE_CACHE_STORAGE => {
                let Some(idx_bytes) = ctx.input.get(0..2) else {
                    return ServiceReply::err(fs_rc::INVALID_ARGUMENT);
                };
                let index = u16::from_le_bytes([idx_bytes[0], idx_bytes[1]]);
                let Some((space, id)) = self.find_cache_storage(index) else {
                    return ServiceReply::err(fs_rc::TARGET_NOT_FOUND);
                };
                match self.save_data.delete(Some(space), id) {
                    Ok(()) => ServiceReply::ok(vec![]),
                    Err(e) => ServiceReply::err(e),
                }
            }
            // GetCacheStorageSize(u16 index) -> (s64 dataSize, s64 journalSize).
            command::GET_CACHE_STORAGE_SIZE => {
                let Some(idx_bytes) = ctx.input.get(0..2) else {
                    return ServiceReply::err(fs_rc::INVALID_ARGUMENT);
                };
                let index = u16::from_le_bytes([idx_bytes[0], idx_bytes[1]]);
                let Some((space, id)) = self.find_cache_storage(index) else {
                    return ServiceReply::err(fs_rc::TARGET_NOT_FOUND);
                };
                match self.save_data.read_extra_data(Some(space), id) {
                    Ok(extra) => {
                        let mut out = Vec::with_capacity(16);
                        out.extend_from_slice(&extra.data_size.to_le_bytes());
                        out.extend_from_slice(&extra.journal_size.to_le_bytes());
                        ServiceReply::ok(out)
                    }
                    Err(e) => ServiceReply::err(e),
                }
            }
            command::CREATE_SAVE_DATA | command::CREATE_SAVE_DATA_WITH_HASH_SALT => {
                self.create_save_data(ctx, false)
            }
            command::CREATE_SYSTEM_SAVE_DATA => self.create_save_data(ctx, true),
            command::OPEN_SAVE_DATA => self.open_save_data(ctx, false, false),
            command::OPEN_SYSTEM_SAVE_DATA => self.open_save_data(ctx, true, false),
            command::OPEN_READ_ONLY_SAVE_DATA => self.open_save_data(ctx, false, true),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    /// The save-data extra-data commands (fsp-srv 57/58/59/66/69/70/71).
    fn save_data_extra(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // ReadSaveDataFileSystemExtraDataBySaveDataSpaceId(s64 space, u64 id).
            command::READ_EXTRA_DATA_BY_SPACE_ID => {
                let (Some(&space), Some(id)) = (ctx.input.first(), ctx.input.get(8..16)) else {
                    return ServiceReply::err(fs_rc::INVALID_ARGUMENT);
                };
                let id = u64::from_le_bytes(id.try_into().expect("8 bytes"));
                self.read_extra_data(ctx, Some(space), id)
            }
            // ReadSaveDataFileSystemExtraData(u64 id) -- the space is inferred.
            command::READ_EXTRA_DATA => {
                let Some(id) = ctx.input.get(0..8) else {
                    return ServiceReply::err(fs_rc::INVALID_ARGUMENT);
                };
                let id = u64::from_le_bytes(id.try_into().expect("8 bytes"));
                self.read_extra_data(ctx, None, id)
            }
            // WriteSaveDataFileSystemExtraData(s64 space, u64 id, buffer<0x200, 5>):
            // C# masks the write down to the Flags field only.
            command::WRITE_EXTRA_DATA => {
                let (Some(&space), Some(id)) = (ctx.input.first(), ctx.input.get(8..16)) else {
                    return ServiceReply::err(fs_rc::INVALID_ARGUMENT);
                };
                let id = u64::from_le_bytes(id.try_into().expect("8 bytes"));
                let Some(data) = ctx.request.send_data.first() else {
                    return ServiceReply::err(fs_rc::NULLPTR_ARGUMENT);
                };
                if data.len() != SaveDataExtraData::SIZE {
                    return ServiceReply::err(fs_rc::INVALID_ARGUMENT);
                }
                let mut mask = [0u8; SaveDataExtraData::SIZE];
                mask[0x50..0x54].fill(0xFF); // Flags only
                match self
                    .save_data
                    .write_extra_data(Some(space), id, data, &mask)
                {
                    Ok(()) => ServiceReply::ok(vec![]),
                    Err(e) => ServiceReply::err(e),
                }
            }
            // WriteSaveDataFileSystemExtraDataWithMask(s64 space, u64 id, data, mask).
            command::WRITE_EXTRA_DATA_WITH_MASK => {
                let (Some(&space), Some(id)) = (ctx.input.first(), ctx.input.get(8..16)) else {
                    return ServiceReply::err(fs_rc::INVALID_ARGUMENT);
                };
                let id = u64::from_le_bytes(id.try_into().expect("8 bytes"));
                let (Some(data), Some(mask)) =
                    (ctx.request.send_data.first(), ctx.request.send_data.get(1))
                else {
                    return ServiceReply::err(fs_rc::NULLPTR_ARGUMENT);
                };
                if data.len() != SaveDataExtraData::SIZE || mask.len() != SaveDataExtraData::SIZE {
                    return ServiceReply::err(fs_rc::INVALID_ARGUMENT);
                }
                match self.save_data.write_extra_data(Some(space), id, data, mask) {
                    Ok(()) => ServiceReply::ok(vec![]),
                    Err(e) => ServiceReply::err(e),
                }
            }
            command::READ_EXTRA_DATA_BY_ATTRIBUTE
            | command::WRITE_EXTRA_DATA_WITH_MASK_BY_ATTRIBUTE
            | command::READ_EXTRA_DATA_WITH_MASK_BY_ATTRIBUTE => {
                self.save_data_extra_by_attribute(ctx)
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    /// The attribute-keyed extra-data commands (fsp-srv 69/70/71): resolve the
    /// attribute to its save id, then read/write as the id-keyed forms.
    fn save_data_extra_by_attribute(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // ReadSaveDataFileSystemExtraDataBySaveDataAttribute(s64 space, attr).
            command::READ_EXTRA_DATA_BY_ATTRIBUTE => {
                let (space, attribute) = match Self::space_and_attribute(ctx.input) {
                    Ok(v) => v,
                    Err(e) => return ServiceReply::err(e),
                };
                match self.attribute_save_id(space, attribute) {
                    Ok(id) => self.read_extra_data(ctx, Some(space), id),
                    Err(e) => ServiceReply::err(e),
                }
            }
            // ...WithMaskBySaveDataAttribute: write(70) takes (data, mask) send
            // buffers; read(71) takes a mask send buffer and masks the reply.
            command::WRITE_EXTRA_DATA_WITH_MASK_BY_ATTRIBUTE => {
                let (space, attribute) = match Self::space_and_attribute(ctx.input) {
                    Ok(v) => v,
                    Err(e) => return ServiceReply::err(e),
                };
                let (Some(data), Some(mask)) =
                    (ctx.request.send_data.first(), ctx.request.send_data.get(1))
                else {
                    return ServiceReply::err(fs_rc::NULLPTR_ARGUMENT);
                };
                if data.len() != SaveDataExtraData::SIZE || mask.len() != SaveDataExtraData::SIZE {
                    return ServiceReply::err(fs_rc::INVALID_ARGUMENT);
                }
                match self
                    .attribute_save_id(space, attribute)
                    .and_then(|id| self.save_data.write_extra_data(Some(space), id, data, mask))
                {
                    Ok(()) => ServiceReply::ok(vec![]),
                    Err(e) => ServiceReply::err(e),
                }
            }
            command::READ_EXTRA_DATA_WITH_MASK_BY_ATTRIBUTE => {
                let (space, attribute) = match Self::space_and_attribute(ctx.input) {
                    Ok(v) => v,
                    Err(e) => return ServiceReply::err(e),
                };
                match Self::check_extra_buffer(ctx) {
                    Ok(()) => {}
                    Err(e) => return ServiceReply::err(e),
                }
                let Some(mask) = ctx.request.send_data.first() else {
                    return ServiceReply::err(fs_rc::NULLPTR_ARGUMENT);
                };
                let extra = self
                    .attribute_save_id(space, attribute)
                    .and_then(|id| self.save_data.read_extra_data(Some(space), id));
                match extra {
                    Ok(extra) => {
                        let mut out = extra.encode();
                        for (i, byte) in out.iter_mut().enumerate() {
                            *byte &= mask.get(i).copied().unwrap_or(0);
                        }
                        ServiceReply {
                            recv_data: out.to_vec(),
                            ..ServiceReply::ok(vec![])
                        }
                    }
                    Err(e) => ServiceReply::err(e),
                }
            }
            // OpenMultiCommitManager() -> object<IMultiCommitManager>.
            command::OPEN_MULTI_COMMIT_MANAGER => {
                self.pending.push(Box::new(MultiCommitManager::new()));
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    /// The save-data enumeration commands + the multi-commit manager
    /// (fsp-srv 60/61/67/1200).
    fn save_data_discovery(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // OpenSaveDataInfoReader() -- the unfiltered System-space reader.
            command::OPEN_SAVE_DATA_INFO_READER => {
                let infos = self
                    .save_data
                    .list(Some(crate::services::save_data::space_id::SYSTEM));
                self.pending.push(Box::new(SaveDataInfoReader::new(infos)));
                ServiceReply::ok(vec![])
            }
            // OpenSaveDataInfoReaderBySaveDataSpaceId(u8 spaceId).
            command::OPEN_SAVE_DATA_INFO_READER_BY_SPACE_ID => {
                let Some(&space) = ctx.input.first() else {
                    return ServiceReply::err(fs_rc::INVALID_ARGUMENT);
                };
                let infos = self.save_data.list(Some(space));
                self.pending.push(Box::new(SaveDataInfoReader::new(infos)));
                ServiceReply::ok(vec![])
            }
            // OpenSaveDataInfoReaderOnlyCacheStorage() -> object<ISaveDataInfoReader>.
            // Lists only `SaveDataType::Cache` entries belonging to the active
            // program across User / SdUser spaces (matching LibHac).
            command::OPEN_SAVE_DATA_INFO_READER_ONLY_CACHE_STORAGE => {
                use crate::services::save_data::{save_data_type, space_id};
                let program_id = *self.program_id.lock();
                let app_id = program_id & !0xF;
                let mut infos = self.save_data.list(Some(space_id::USER));
                infos.extend(self.save_data.list(Some(space_id::SD_USER)));
                infos.retain(|info| {
                    info.attribute.ty == save_data_type::CACHE
                        && (program_id == 0
                            || info.attribute.program_id == program_id
                            || info.attribute.program_id == app_id)
                });
                self.pending.push(Box::new(SaveDataInfoReader::new(infos)));
                ServiceReply::ok(vec![])
            }
            // UpdateSaveDataMacForDebug(u8 spaceId, u64 saveDataId) -> ().
            command::UPDATE_SAVE_DATA_MAC_FOR_DEBUG => ServiceReply::ok(vec![]),
            // FindSaveDataWithFilter(s64 space, SaveDataFilter) -> (s64 count,
            // buffer<SaveDataInfo, 6>): the first match; Success with count 0
            // when nothing matches.
            command::FIND_SAVE_DATA_WITH_FILTER => {
                let Some(&space) = ctx.input.first() else {
                    return ServiceReply::err(fs_rc::INVALID_ARGUMENT);
                };
                let Some(mut filter) = SaveDataFilter::parse(ctx.input.get(8..).unwrap_or(&[]))
                else {
                    return ServiceReply::err(fs_rc::INVALID_ARGUMENT);
                };
                let (address, size) = ctx.request.out_buffer(0).unwrap_or((0, 0));
                if address == 0 && size == 0 {
                    return ServiceReply::err(fs_rc::NULLPTR_ARGUMENT);
                }
                if size < 0x60 {
                    return ServiceReply::err(fs_rc::INVALID_ARGUMENT);
                }
                if filter.by_program_id && filter.attribute.program_id == 0 {
                    filter.attribute.program_id = *self.program_id.lock();
                }
                let found = self
                    .save_data
                    .list(Some(space))
                    .into_iter()
                    .find(|info| filter.matches(info));
                found.map_or_else(
                    || ServiceReply::ok(0u64.to_le_bytes().to_vec()),
                    |info| ServiceReply {
                        recv_data: info.encode().to_vec(),
                        ..ServiceReply::ok(1u64.to_le_bytes().to_vec())
                    },
                )
            }
            // OpenSaveDataInfoReaderWithFilter(s64 space, SaveDataFilter)
            // -> object<ISaveDataInfoReader>.
            command::OPEN_SAVE_DATA_INFO_READER_WITH_FILTER => {
                let Some(&space) = ctx.input.first() else {
                    return ServiceReply::err(fs_rc::INVALID_ARGUMENT);
                };
                let Some(mut filter) = SaveDataFilter::parse(ctx.input.get(8..).unwrap_or(&[]))
                else {
                    return ServiceReply::err(fs_rc::INVALID_ARGUMENT);
                };
                if filter.by_program_id && filter.attribute.program_id == 0 {
                    filter.attribute.program_id = *self.program_id.lock();
                }
                let infos = self
                    .save_data
                    .list(Some(space))
                    .into_iter()
                    .filter(|info| filter.matches(info))
                    .collect();
                self.pending.push(Box::new(SaveDataInfoReader::new(infos)));
                ServiceReply::ok(vec![])
            }
            // OpenMultiCommitManager() -> object<IMultiCommitManager>.
            command::OPEN_MULTI_COMMIT_MANAGER => {
                self.pending.push(Box::new(MultiCommitManager::new()));
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

impl IpcService for FileSystemProxy {
    #[allow(clippy::too_many_lines)]
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // SetCurrentProcess(u64, pid): the pid arrives in the request's
            // special header; we model a single guest process. OutputAccessLogToSd
            // Card: the log text is a send buffer with no SD-card sink here. Both
            // are acknowledged with no output (a disabled access log).
            command::SET_CURRENT_PROCESS
            | command::OUTPUT_ACCESS_LOG_TO_SD_CARD
            | command::SET_SD_CARD_ENCRYPTION_SEED
            | command::DISABLE_AUTO_SAVE_DATA_CREATION => ServiceReply::ok(vec![]),
            command::GET_CACHE_STORAGE_TARGET_MEDIA => {
                ServiceReply::ok(1u32.to_le_bytes().to_vec())
            }
            command::OPEN_SAVE_DATA_META_FILE => ServiceReply::err(fs_rc::TARGET_NOT_FOUND),
            command::LIST_ACCESSIBLE_SAVE_DATA_OWNER_ID => {
                ServiceReply::ok(0u32.to_le_bytes().to_vec())
            }
            command::OPEN_SAVE_DATA_TRANSFER_PROHIBITER => {
                self.pending.push(Box::new(SaveDataTransferProhibiter));
                ServiceReply::ok(vec![])
            }
            command::OPEN_IMAGE_DIRECTORY_FILE_SYSTEM => {
                let id = ctx
                    .input
                    .get(0..4)
                    .map_or(0, |b| u32::from_le_bytes(b.try_into().expect("4 bytes")));
                let sub = match id {
                    0 => "bis/user/album",
                    1 => "sdcard/Nintendo/Album",
                    _ => return ServiceReply::err(fs_rc::INVALID_ARGUMENT),
                };
                match HostFileSystem::open_direct_directory(self.save_data.root().join(sub), false)
                {
                    Ok(fs) => {
                        self.pending.push(Box::new(fs));
                        ServiceReply::ok(vec![])
                    }
                    Err(e) => ServiceReply::err(e),
                }
            }
            command::OPEN_CONTENT_STORAGE_FILE_SYSTEM => {
                let id = ctx
                    .input
                    .get(0..4)
                    .map_or(0, |b| u32::from_le_bytes(b.try_into().expect("4 bytes")));
                let sub = match id {
                    0 => "bis/system/Contents",
                    1 => "bis/user/Contents",
                    2 => "sdcard/Nintendo/Contents",
                    _ => return ServiceReply::err(fs_rc::INVALID_ARGUMENT),
                };
                match HostFileSystem::open_direct_directory(self.save_data.root().join(sub), false)
                {
                    Ok(fs) => {
                        self.pending.push(Box::new(fs));
                        ServiceReply::ok(vec![])
                    }
                    Err(e) => ServiceReply::err(e),
                }
            }
            command::OPEN_DEVICE_OPERATOR => {
                let sd_root = self.save_data.root().join("sdcard");
                let _ = std::fs::create_dir_all(&sd_root);
                self.pending.push(Box::new(DeviceOperator { sd_root }));
                ServiceReply::ok(vec![])
            }
            command::OPEN_SD_CARD_DETECTION_EVENT_NOTIFIER
            | command::OPEN_GAME_CARD_DETECTION_EVENT_NOTIFIER => {
                self.pending.push(Box::new(EventNotifier::new()));
                ServiceReply::ok(vec![])
            }
            command::GET_PROGRAM_INDEX_FOR_ACCESS_LOG => {
                let mut out = Vec::with_capacity(8);
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&1u32.to_le_bytes());
                ServiceReply::ok(out)
            }
            // IsExFatSupported() -> u8: exFAT is part of every modern firmware (and
            // the standard Ryujinx setup reports it), so report supported. A
            // non-boot-critical SD-card query -- flip to `0` if a config ever needs
            // FAT32-only.
            command::IS_EX_FAT_SUPPORTED => ServiceReply::ok(vec![1]),
            // OpenBisFileSystem(u32 partition_id, path) -> object<IFileSystem>.
            command::OPEN_BIS_FILE_SYSTEM => {
                let Some(bytes) = ctx.input.get(0..4) else {
                    return ServiceReply::err(fs_rc::INVALID_ARGUMENT);
                };
                let partition_id = u32::from_le_bytes(bytes.try_into().expect("4 bytes"));
                let sub = match partition_id {
                    28 => "bis/cal",
                    29 => "bis/safe",
                    30 => "bis/user",
                    31 => "bis/system",
                    _ => return ServiceReply::err(fs_rc::INVALID_ARGUMENT),
                };
                let dir = self.save_data.root().join(sub);
                match HostFileSystem::open_direct_directory(dir, false) {
                    Ok(fs) => {
                        self.pending.push(Box::new(fs));
                        ServiceReply::ok(vec![])
                    }
                    Err(e) => ServiceReply::err(e),
                }
            }
            // OpenSdCardFileSystem() -> object<IFileSystem>.
            command::OPEN_SD_CARD_FILE_SYSTEM => {
                let dir = self.save_data.root().join("sdcard");
                match HostFileSystem::open_direct_directory(dir, false) {
                    Ok(fs) => {
                        self.pending.push(Box::new(fs));
                        ServiceReply::ok(vec![])
                    }
                    Err(e) => ServiceReply::err(e),
                }
            }
            // OpenDataStorageByCurrentProcess (200) /
            // OpenPatchDataStorageByCurrentProcess (203) -> object<IStorage>:
            // the running program's own RomFS (with any applied patch layered
            // into the storage) as a raw storage stream.
            command::OPEN_DATA_STORAGE_BY_CURRENT_PROCESS
            | command::OPEN_PATCH_DATA_STORAGE_BY_CURRENT_PROCESS => {
                let Some(data) = self.data_storage.lock().clone() else {
                    // No data storage bound: report the fs "not found" result.
                    return ServiceReply::err(result(2, 1));
                };
                self.pending.push(Box::new(StorageObject::new(data)));
                ServiceReply::ok(vec![])
            }
            // OpenDataStorageByDataId(u8 storage_id, u64 data_id) -> object<IStorage>:
            // opens a firmware system-data archive (e.g. ErrorMessage, MiiModel,
            // Font, TimeZone) or AOC data storage. Mirrors C# cmd 202.
            command::OPEN_DATA_STORAGE_BY_DATA_ID => {
                let Some(bytes) = ctx.input.get(0..16) else {
                    return ServiceReply::err(fs_rc::INVALID_ARGUMENT);
                };
                let storage_id = bytes[0];
                let data_id = u64::from_le_bytes(bytes[8..16].try_into().expect("8 bytes"));
                let loader = self.system_data_loader.lock().clone();
                let Some(storage) = loader.and_then(|f| f(storage_id, data_id)) else {
                    if std::env::var_os("RYUJINX_IPC_TRACE").is_some() {
                        eprintln!(
                            "[fs-data-miss] OpenDataStorageByDataId storage_id={storage_id} data_id={data_id:#018x}"
                        );
                    }
                    return ServiceReply::err(fs_rc::TARGET_NOT_FOUND);
                };
                self.pending.push(Box::new(StorageObject::new(storage)));
                ServiceReply::ok(vec![])
            }
            // OpenDataStorageByApplicationId(201) / OpenDataStorageByProgramId(204):
            // matches active process RomFS first, then falls back to `system_data_loader`.
            command::OPEN_DATA_STORAGE_BY_APPLICATION_ID
            | command::OPEN_DATA_STORAGE_BY_PROGRAM_ID => {
                let Some(bytes) = ctx.input.get(0..8) else {
                    return ServiceReply::err(fs_rc::INVALID_ARGUMENT);
                };
                let target_id = u64::from_le_bytes(bytes.try_into().expect("8 bytes"));
                let active_id = *self.program_id.lock();
                if target_id == active_id || (target_id & !0xF) == (active_id & !0xF) {
                    let existing = self.data_storage.lock().clone();
                    if let Some(data) = existing {
                        self.pending.push(Box::new(StorageObject::new(data)));
                        return ServiceReply::ok(vec![]);
                    }
                }
                let loader = self.system_data_loader.lock().clone();
                if let Some(storage) = loader.and_then(|f| f(3, target_id)) {
                    self.pending.push(Box::new(StorageObject::new(storage)));
                    return ServiceReply::ok(vec![]);
                }
                ServiceReply::err(fs_rc::TARGET_NOT_FOUND)
            }
            // OpenDataStorageWithProgramIndex(u8 program_index) -> object<IStorage>:
            // matches active program index first, then falls back to `system_data_loader`
            // for multi-program collections.
            command::OPEN_DATA_STORAGE_WITH_PROGRAM_INDEX => {
                let Some(&program_index) = ctx.input.first() else {
                    return ServiceReply::err(fs_rc::INVALID_ARGUMENT);
                };
                let active_pid = *self.program_id.lock();
                let active_index = (active_pid & 0xF) as u8;
                if active_index == program_index {
                    let Some(data) = self.data_storage.lock().clone() else {
                        return ServiceReply::err(result(2, 1));
                    };
                    self.pending.push(Box::new(StorageObject::new(data)));
                    return ServiceReply::ok(vec![]);
                }
                let sub_pid = (active_pid & !0xF) | u64::from(program_index);
                let loader = self.system_data_loader.lock().clone();
                if let Some(storage) = loader.and_then(|f| f(3, sub_pid)) {
                    self.pending.push(Box::new(StorageObject::new(storage)));
                    return ServiceReply::ok(vec![]);
                }
                ServiceReply::err(fs_rc::TARGET_NOT_FOUND)
            }
            command::SET_GLOBAL_ACCESS_LOG_MODE => {
                if let Some(bytes) = ctx.input.get(0..4) {
                    self.global_access_log_mode =
                        u32::from_le_bytes(bytes.try_into().expect("4 bytes"));
                }
                ServiceReply::ok(vec![])
            }
            command::GET_GLOBAL_ACCESS_LOG_MODE => {
                ServiceReply::ok(self.global_access_log_mode.to_le_bytes().to_vec())
            }

            // -- Save data (delegated; see `save_data_management` /
            // `save_data_extra` / `save_data_discovery`) ----------------------
            command::DELETE_SAVE_DATA
            | command::DELETE_SAVE_DATA_BY_SPACE_ID
            | command::DELETE_SAVE_DATA_BY_ATTRIBUTE
            | command::EXTEND_SAVE_DATA
            | command::DELETE_CACHE_STORAGE
            | command::GET_CACHE_STORAGE_SIZE
            | command::CREATE_SAVE_DATA
            | command::CREATE_SAVE_DATA_WITH_HASH_SALT
            | command::CREATE_SYSTEM_SAVE_DATA
            | command::OPEN_SAVE_DATA
            | command::OPEN_SYSTEM_SAVE_DATA
            | command::OPEN_READ_ONLY_SAVE_DATA => self.save_data_management(ctx),
            command::READ_EXTRA_DATA_BY_SPACE_ID
            | command::READ_EXTRA_DATA
            | command::WRITE_EXTRA_DATA
            | command::WRITE_EXTRA_DATA_WITH_MASK
            | command::READ_EXTRA_DATA_BY_ATTRIBUTE
            | command::WRITE_EXTRA_DATA_WITH_MASK_BY_ATTRIBUTE
            | command::READ_EXTRA_DATA_WITH_MASK_BY_ATTRIBUTE => self.save_data_extra(ctx),
            command::OPEN_SAVE_DATA_INFO_READER
            | command::OPEN_SAVE_DATA_INFO_READER_BY_SPACE_ID
            | command::OPEN_SAVE_DATA_INFO_READER_ONLY_CACHE_STORAGE
            | command::UPDATE_SAVE_DATA_MAC_FOR_DEBUG
            | command::FIND_SAVE_DATA_WITH_FILTER
            | command::OPEN_SAVE_DATA_INFO_READER_WITH_FILTER
            | command::OPEN_MULTI_COMMIT_MANAGER => self.save_data_discovery(ctx),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use parking_lot::Mutex;

    use super::{
        DataStorageSlot, FileSystemProxy, InMemoryStorage, StorageObject, command, storage_command,
    };
    use crate::sf::cmif;
    use crate::sf::hipc::HipcMessage;
    use crate::sf::service::{IpcService, dispatch_request, process_request};

    fn call(svc: &mut dyn IpcService, command_id: u32, args: &[u8]) -> (u32, Vec<u8>) {
        let request = HipcMessage {
            kind: 4,
            raw_data: cmif::build_request(command_id, args),
            ..HipcMessage::default()
        }
        .encode();
        let reply = process_request(svc, &request).expect("dispatch");
        let msg = HipcMessage::parse(&reply).expect("parse reply");
        let out = cmif::CmifOutHeader::parse(&msg.raw_data).expect("out header");
        (out.result, msg.raw_data[16..].to_vec())
    }

    /// A `FileSystemProxy` over `slot` and a temp-dir save store (nothing is
    /// created unless a test touches save data).
    fn proxy(slot: DataStorageSlot) -> FileSystemProxy {
        let store = Arc::new(crate::services::save_data::SaveDataStore::new(
            std::env::temp_dir().join(format!("ryujinx-fsp-test-{}", std::process::id())),
        ));
        FileSystemProxy::new(slot, store, Arc::new(Mutex::new(0)))
    }

    #[test]
    fn access_log_mode_round_trips() {
        let mut svc = proxy(DataStorageSlot::default());
        // SetCurrentProcess acks.
        assert_eq!(call(&mut svc, command::SET_CURRENT_PROCESS, &[]).0, 0);
        // Default mode is 0.
        let (result, out) = call(&mut svc, command::GET_GLOBAL_ACCESS_LOG_MODE, &[]);
        assert_eq!(result, 0);
        assert_eq!(u32::from_le_bytes(out[0..4].try_into().unwrap()), 0);
        // Set, then read back.
        assert_eq!(
            call(
                &mut svc,
                command::SET_GLOBAL_ACCESS_LOG_MODE,
                &2u32.to_le_bytes()
            )
            .0,
            0
        );
        let (_, out) = call(&mut svc, command::GET_GLOBAL_ACCESS_LOG_MODE, &[]);
        assert_eq!(u32::from_le_bytes(out[0..4].try_into().unwrap()), 2);

        // IsExFatSupported -> true (the bool byte; the reply data is 4-byte padded).
        let (result, out) = call(&mut svc, command::IS_EX_FAT_SUPPORTED, &[]);
        assert_eq!(result, 0);
        assert_eq!(out[0], 1);
    }

    #[test]
    fn open_data_storage_vends_a_sized_istorage() {
        let bytes: Arc<[u8]> = Arc::from(vec![7u8; 0x40]);
        let slot: DataStorageSlot =
            Arc::new(Mutex::new(Some(Arc::new(InMemoryStorage::new(bytes)))));
        let mut svc = proxy(slot);

        // With no storage bound, cmd 200 reports fs "not found".
        let mut empty = proxy(DataStorageSlot::default());
        assert_ne!(
            call(
                &mut empty,
                command::OPEN_DATA_STORAGE_BY_CURRENT_PROCESS,
                &[]
            )
            .0,
            0
        );

        // With storage bound, cmd 200 succeeds and stages an IStorage sub-object.
        let request = HipcMessage {
            kind: 4,
            raw_data: cmif::build_request(command::OPEN_DATA_STORAGE_BY_CURRENT_PROCESS, &[]),
            ..HipcMessage::default()
        }
        .encode();
        let (_, reply) = dispatch_request(&mut svc, &request).expect("dispatch");
        assert_eq!(reply.result, 0);
        let mut objects = svc.take_pending_objects();
        assert_eq!(objects.len(), 1);

        // The vended IStorage reports the storage size.
        let storage = objects.first_mut().expect("storage");
        let (result, out) = call(storage.as_mut(), storage_command::GET_SIZE, &[]);
        assert_eq!(result, 0);
        assert_eq!(u64::from_le_bytes(out[0..8].try_into().unwrap()), 0x40);
    }

    #[test]
    fn storage_object_serves_reads_and_rejects_out_of_range() {
        let bytes: Arc<[u8]> = Arc::from((0..64u8).collect::<Vec<u8>>());
        let mut storage = StorageObject::new(Arc::new(InMemoryStorage::new(bytes)));

        // GetSize -> 64.
        let (result, out) = call(&mut storage, storage_command::GET_SIZE, &[]);
        assert_eq!(result, 0);
        assert_eq!(u64::from_le_bytes(out[0..8].try_into().unwrap()), 64);

        // Read(offset = 16, size = 8) -> the receive-buffer holds bytes 16..24.
        let mut read = |offset: u64, size: u64| {
            let mut args = offset.to_le_bytes().to_vec();
            args.extend_from_slice(&size.to_le_bytes());
            let request = HipcMessage {
                kind: 4,
                raw_data: cmif::build_request(storage_command::READ, &args),
                ..HipcMessage::default()
            }
            .encode();
            dispatch_request(&mut storage, &request)
                .expect("dispatch")
                .1
        };
        let reply = read(16, 8);
        assert_eq!(reply.result, 0);
        assert_eq!(reply.recv_data, (16..24u8).collect::<Vec<u8>>());

        // A range past the end is the fs "out of range" result.
        assert_ne!(read(60, 10).result, 0);
    }

    #[test]
    fn unknown_command_is_rejected() {
        let mut svc = proxy(DataStorageSlot::default());
        assert_eq!(call(&mut svc, 9999, &[]).0, super::UNKNOWN_COMMAND);
    }

    /// The exact `nn::fs::IsSaveDataExisting` -> `EnsureSaveData` -> mount flow
    /// Let's Go drives: `OpenSaveDataFileSystem` (51) with a zero `ProgramId`
    /// (resolved to the running application) is `TargetNotFound` before
    /// creation, then `CreateSaveDataFileSystem` (22) + a re-open vends the
    /// `IFileSystem`.
    #[test]
    fn open_create_open_save_data_over_the_wire() {
        use crate::services::save_data::{rc as fs_rc, save_data_type, space_id};
        use crate::sf::service::dispatch_request;

        let store = Arc::new(crate::services::save_data::SaveDataStore::new(
            std::env::temp_dir().join(format!("ryujinx-fsp-wire-test-{}", std::process::id())),
        ));
        let program_id = Arc::new(Mutex::new(0x0100_0000_0000_2000u64));
        let mut svc =
            FileSystemProxy::new(DataStorageSlot::default(), store, Arc::clone(&program_id));

        // OpenSaveDataFileSystem(space=User, attr{ProgramId=0, Account, uid}).
        let mut open_args = vec![0u8; 8];
        open_args[0] = space_id::USER;
        let mut attribute = [0u8; 0x40];
        attribute[0x08..0x10].copy_from_slice(&0x1111u64.to_le_bytes()); // uid hi
        attribute[0x10..0x18].copy_from_slice(&0x2222u64.to_le_bytes()); // uid lo
        attribute[0x20] = save_data_type::ACCOUNT;
        open_args.extend_from_slice(&attribute);
        let (result, _) = call(&mut svc, command::OPEN_SAVE_DATA, &open_args);
        assert_eq!(result, fs_rc::TARGET_NOT_FOUND, "no save yet");

        // CreateSaveDataFileSystem(attr, creationInfo, metaInfo).
        let mut create_args = attribute.to_vec();
        let mut info = [0u8; 0x40];
        info[0x00..0x08].copy_from_slice(&0x4000u64.to_le_bytes()); // size
        info[0x08..0x10].copy_from_slice(&0x4000u64.to_le_bytes()); // journal
        info[0x10..0x18].copy_from_slice(&0x4000u64.to_le_bytes()); // block
        info[0x24] = space_id::USER;
        create_args.extend_from_slice(&info);
        create_args.extend_from_slice(&[0u8; 0x10]); // meta: none
        let (result, _) = call(&mut svc, command::CREATE_SAVE_DATA, &create_args);
        assert_eq!(result, 0, "create");

        // Re-open now vends an IFileSystem sub-object.
        let request = HipcMessage {
            kind: 4,
            raw_data: cmif::build_request(command::OPEN_SAVE_DATA, &open_args),
            ..HipcMessage::default()
        }
        .encode();
        let (_, reply) = dispatch_request(&mut svc, &request).expect("dispatch");
        assert_eq!(reply.result, 0, "open after create");
        assert_eq!(svc.take_pending_objects().len(), 1, "IFileSystem staged");
    }

    #[test]
    fn patch_storage_program_index_sdcard_bis_and_oom_guard() {
        use crate::sf::hipc::HipcBufferDescriptor;
        use crate::sf::service::ServiceContext;

        let bytes: Arc<[u8]> = Arc::from(vec![0x5Au8; 0x80]);
        let slot: DataStorageSlot =
            Arc::new(Mutex::new(Some(Arc::new(InMemoryStorage::new(bytes)))));
        let root = std::env::temp_dir().join(format!("ryujinx-fsp-ext-{}", std::process::id()));
        let store = Arc::new(crate::services::save_data::SaveDataStore::new(root.clone()));
        let pid = Arc::new(Mutex::new(0x0100_1520_0002_2000u64));
        let mut svc = FileSystemProxy::new(slot, store, pid);

        // Cmd 203 (OpenPatchDataStorageByCurrentProcess) vends the process RomFS.
        let req203 = HipcMessage {
            kind: 4,
            raw_data: cmif::build_request(command::OPEN_PATCH_DATA_STORAGE_BY_CURRENT_PROCESS, &[]),
            ..HipcMessage::default()
        }
        .encode();
        let (_, r203) = dispatch_request(&mut svc, &req203).expect("dispatch 203");
        assert_eq!(r203.result, 0);
        let mut storage = svc.take_pending_objects().pop().expect("patch IStorage");
        let (r_sz, out_sz) = call(storage.as_mut(), storage_command::GET_SIZE, &[]);
        assert_eq!(r_sz, 0);
        assert_eq!(u64::from_le_bytes(out_sz[0..8].try_into().unwrap()), 0x80);

        // OOM guard: requesting more than declared recv buffer returns error without allocating.
        let mut read_args = 0u64.to_le_bytes().to_vec();
        read_args.extend_from_slice(&0x1_0000_0000u64.to_le_bytes());
        let bad_req = HipcMessage {
            recv_buffers: vec![HipcBufferDescriptor {
                address: 0x1000,
                size: 16,
                mode: 0,
            }],
            ..HipcMessage::default()
        };
        let bad_reply = storage.dispatch(&ServiceContext {
            command_id: storage_command::READ,
            input: &read_args,
            request: &bad_req,
        });
        assert_ne!(
            bad_reply.result, 0,
            "read larger than output buffer rejected"
        );

        // Cmd 205 (OpenDataStorageWithProgramIndex) checks low nibble (0 matches, 1 fails).
        let req205_ok = HipcMessage {
            kind: 4,
            raw_data: cmif::build_request(command::OPEN_DATA_STORAGE_WITH_PROGRAM_INDEX, &[0]),
            ..HipcMessage::default()
        }
        .encode();
        assert_eq!(dispatch_request(&mut svc, &req205_ok).unwrap().1.result, 0);
        assert_eq!(svc.take_pending_objects().len(), 1);
        assert_ne!(
            call(
                &mut svc,
                command::OPEN_DATA_STORAGE_WITH_PROGRAM_INDEX,
                &[1]
            )
            .0,
            0
        );

        // Cmd 18 (OpenSdCardFileSystem) and Cmd 11 (OpenBisFileSystem) vend IFileSystems.
        let req18 = HipcMessage {
            kind: 4,
            raw_data: cmif::build_request(command::OPEN_SD_CARD_FILE_SYSTEM, &[]),
            ..HipcMessage::default()
        }
        .encode();
        assert_eq!(dispatch_request(&mut svc, &req18).unwrap().1.result, 0);
        assert_eq!(svc.take_pending_objects().len(), 1);

        let req11 = HipcMessage {
            kind: 4,
            raw_data: cmif::build_request(command::OPEN_BIS_FILE_SYSTEM, &30u32.to_le_bytes()),
            ..HipcMessage::default()
        }
        .encode();
        assert_eq!(dispatch_request(&mut svc, &req11).unwrap().1.result, 0);
        assert_eq!(svc.take_pending_objects().len(), 1);
        assert_ne!(
            call(
                &mut svc,
                command::OPEN_BIS_FILE_SYSTEM,
                &99u32.to_le_bytes()
            )
            .0,
            0
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn open_data_storage_by_data_id_dispatches_to_loader_and_returns_not_found() {
        let loader: super::SystemDataStorageLoader = Arc::new(|_storage_id, data_id| {
            (data_id == 0x0100_0000_0000_0809).then(|| {
                Arc::new(InMemoryStorage::new(Arc::from(&b"SYSVER"[..])))
                    as Arc<dyn super::DataStorage>
            })
        });
        let slot = super::SystemDataStorageSlot::default();
        *slot.lock() = Some(loader);
        let root = std::env::temp_dir().join(format!(
            "ryujinx_fs_proxy_data_id_test_{}",
            std::process::id()
        ));
        let mut svc = FileSystemProxy::new(
            DataStorageSlot::default(),
            Arc::new(crate::services::save_data::SaveDataStore::new(root.clone())),
            super::ProgramIdSlot::default(),
        )
        .with_system_data_loader(slot);

        let mut args = [0u8; 16];
        args[0] = 3; // BuiltInSystem
        args[8..16].copy_from_slice(&0x0100_0000_0000_0809u64.to_le_bytes());
        let (rc, _) = call(&mut svc, command::OPEN_DATA_STORAGE_BY_DATA_ID, &args);
        assert_eq!(rc, 0);
        assert_eq!(svc.take_pending_objects().len(), 1);

        args[8..16].copy_from_slice(&0x0100_DEAD_BEEF_0000u64.to_le_bytes());
        let (rc_miss, _) = call(&mut svc, command::OPEN_DATA_STORAGE_BY_DATA_ID, &args);
        assert_eq!(rc_miss, super::fs_rc::TARGET_NOT_FOUND);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn open_save_data_info_reader_only_cache_storage_and_with_filter() {
        let root = std::env::temp_dir().join(format!(
            "ryujinx_fs_proxy_cache_reader_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let store = Arc::new(crate::services::save_data::SaveDataStore::new(root.clone()));
        let program_id = 0x0100_F2C0_115B_6000u64;
        // Create one Account save and one Cache save for this program, plus a
        // Cache save for another program to verify filtering.
        store
            .ensure_application_save_data(program_id, (1, 2), 0x4000, 0x4000)
            .expect("account save");
        store
            .ensure_application_cache_storage_with_index(program_id, program_id, 0, 0x4000, 0x4000)
            .expect("cache save 0");
        store
            .ensure_application_cache_storage_with_index(
                0x0100_0000_0001_0000,
                0x0100_0000_0001_0000,
                0,
                0x4000,
                0x4000,
            )
            .expect("other cache save");

        let pid_slot = Arc::new(Mutex::new(program_id));
        let mut svc = FileSystemProxy::new(DataStorageSlot::default(), store, pid_slot);

        // Cmd 62: OpenSaveDataInfoReaderOnlyCacheStorage returns only our cache save.
        let (rc, _) = call(
            &mut svc,
            command::OPEN_SAVE_DATA_INFO_READER_ONLY_CACHE_STORAGE,
            &[],
        );
        assert_eq!(rc, 0);
        let mut pending = svc.take_pending_objects();
        assert_eq!(pending.len(), 1);
        let mut reader = pending.pop().unwrap();
        let read_req = HipcMessage {
            kind: 4,
            recv_buffers: vec![crate::sf::hipc::HipcBufferDescriptor {
                address: 0x1000,
                size: 0x60 * 4,
                mode: 0,
            }],
            raw_data: cmif::build_request(0, &[]),
            ..HipcMessage::default()
        }
        .encode();
        let (_, reply) = dispatch_request(reader.as_mut(), &read_req).unwrap();
        assert_eq!(reply.result, 0);
        let count = i64::from_le_bytes(reply.output[0..8].try_into().unwrap());
        assert_eq!(count, 1);

        // Cmd 68: OpenSaveDataInfoReaderWithFilter (space=User, by_program_id=true, program=0 -> active).
        let mut filter_args = [0u8; 8 + 0x48];
        filter_args[0] = crate::services::save_data::space_id::USER;
        filter_args[8] = 1; // by_program_id = true (program_id = 0 resolves to active)
        let (rc68, _) = call(
            &mut svc,
            command::OPEN_SAVE_DATA_INFO_READER_WITH_FILTER,
            &filter_args,
        );
        assert_eq!(rc68, 0);
        let mut pending68 = svc.take_pending_objects();
        assert_eq!(pending68.len(), 1);
        let mut reader68 = pending68.pop().unwrap();
        let (_, reply68) = dispatch_request(reader68.as_mut(), &read_req).unwrap();
        assert_eq!(reply68.result, 0);
        let count68 = i64::from_le_bytes(reply68.output[0..8].try_into().unwrap());
        // Both Account and Cache saves for our program match.
        assert_eq!(count68, 2);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn cache_storage_size_delete_and_extend_save_data() {
        let root = std::env::temp_dir().join(format!(
            "ryujinx_fs_proxy_cache_size_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let store = Arc::new(crate::services::save_data::SaveDataStore::new(root.clone()));
        let program_id = 0x0100_6560_184E_6000u64;
        store
            .ensure_application_cache_storage_with_index(
                program_id,
                program_id,
                0,
                0x0010_0000,
                0x0002_0000,
            )
            .expect("cache storage 0");
        let pid_slot = Arc::new(Mutex::new(program_id));
        let mut svc = FileSystemProxy::new(DataStorageSlot::default(), store.clone(), pid_slot);

        // Cmd 34: GetCacheStorageSize(0) returns (dataSize, journalSize).
        let (rc, out) = call(
            &mut svc,
            command::GET_CACHE_STORAGE_SIZE,
            &0u16.to_le_bytes(),
        );
        assert_eq!(rc, 0);
        assert!(out.len() >= 16);
        assert_eq!(
            i64::from_le_bytes(out[0..8].try_into().unwrap()),
            0x0010_0000
        );
        assert_eq!(
            i64::from_le_bytes(out[8..16].try_into().unwrap()),
            0x0002_0000
        );

        // Missing index returns TargetNotFound.
        let (rc_miss, _) = call(
            &mut svc,
            command::GET_CACHE_STORAGE_SIZE,
            &7u16.to_le_bytes(),
        );
        assert_eq!(rc_miss, super::fs_rc::TARGET_NOT_FOUND);

        // Cmd 32: ExtendSaveDataFileSystem updates sizes visible to GetCacheStorageSize.
        let save_id = store.list(Some(crate::services::save_data::space_id::USER))[0].save_data_id;
        let mut extend_args = Vec::with_capacity(32);
        extend_args.extend_from_slice(&[
            crate::services::save_data::space_id::USER,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ]);
        extend_args.extend_from_slice(&save_id.to_le_bytes());
        extend_args.extend_from_slice(&0x0020_0000i64.to_le_bytes());
        extend_args.extend_from_slice(&0x0004_0000i64.to_le_bytes());
        let (rc_ext, _) = call(&mut svc, command::EXTEND_SAVE_DATA, &extend_args);
        assert_eq!(rc_ext, 0);
        let (rc2, out2) = call(
            &mut svc,
            command::GET_CACHE_STORAGE_SIZE,
            &0u16.to_le_bytes(),
        );
        assert_eq!(rc2, 0);
        assert_eq!(
            i64::from_le_bytes(out2[0..8].try_into().unwrap()),
            0x0020_0000
        );
        assert_eq!(
            i64::from_le_bytes(out2[8..16].try_into().unwrap()),
            0x0004_0000
        );

        // Cmd 33: DeleteCacheStorage(0) removes the cache storage.
        let (rc_del, _) = call(&mut svc, command::DELETE_CACHE_STORAGE, &0u16.to_le_bytes());
        assert_eq!(rc_del, 0);
        let (rc_after, _) = call(
            &mut svc,
            command::GET_CACHE_STORAGE_SIZE,
            &0u16.to_le_bytes(),
        );
        assert_eq!(rc_after, super::fs_rc::TARGET_NOT_FOUND);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn storage_object_streams_large_read_via_request_memory_write_and_runs_concurrently() {
        use crate::sf::hipc::HipcBufferDescriptor;
        use crate::sf::service::{RequestMemory, ServiceContext};

        struct MockWritableMem {
            base: u64,
            data: Mutex<Vec<u8>>,
            allow_write: bool,
            write_calls: std::sync::atomic::AtomicUsize,
        }

        impl RequestMemory for MockWritableMem {
            fn read(&self, _address: u64, size: usize) -> Vec<u8> {
                vec![0u8; size]
            }

            fn write(&self, address: u64, src: &[u8]) -> bool {
                if !self.allow_write {
                    return false;
                }
                self.write_calls
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let off = usize::try_from(address - self.base).unwrap();
                let mut guard = self.data.lock();
                guard[off..off + src.len()].copy_from_slice(src);
                true
            }
        }

        // 2.5 MiB payload (> 2 × 1 MiB streaming chunks).
        let payload_len = 2 * 1024 * 1024 + 512 * 1024;
        let payload: Arc<[u8]> = Arc::from(
            (0..payload_len)
                .map(|i| u8::try_from((i * 31 + 7) & 0xFF).unwrap())
                .collect::<Vec<u8>>(),
        );
        let mut storage = StorageObject::new(Arc::new(InMemoryStorage::new(Arc::clone(&payload))));
        assert!(
            storage.as_concurrent().is_some(),
            "StorageObject must opt into lock-free concurrent IPC dispatch"
        );

        let dst_va = 0x10_0000u64;
        let mut req = HipcMessage::default();
        req.recv_buffers.push(HipcBufferDescriptor {
            address: dst_va,
            size: u64::try_from(payload_len).unwrap(),
            mode: 0,
        });
        let mut args = [0u8; 16];
        args[0..8].copy_from_slice(&0u64.to_le_bytes());
        args[8..16].copy_from_slice(&u64::try_from(payload_len).unwrap().to_le_bytes());
        let ctx = ServiceContext {
            command_id: storage_command::READ,
            input: &args,
            request: &req,
        };

        // 1. Direct streaming path (`RequestMemory::write` returns `true`):
        //    streams in 3 chunks (1 MiB + 1 MiB + 512 KiB) and leaves `recv_data` empty.
        let mem = MockWritableMem {
            base: dst_va,
            data: Mutex::new(vec![0u8; payload_len]),
            allow_write: true,
            write_calls: std::sync::atomic::AtomicUsize::new(0),
        };
        let reply = storage.dispatch_with_memory(&ctx, &[], Some(&mem));
        assert_eq!(reply.result, 0);
        assert!(
            reply.recv_data.is_empty(),
            "streaming write must return empty recv_data"
        );
        assert_eq!(
            mem.write_calls.load(std::sync::atomic::Ordering::Relaxed),
            3
        );
        assert_eq!(mem.data.lock().as_slice(), &*payload);

        // 2. Fallback when `RequestMemory::write` returns `false`: returns data in `recv_data`.
        let ro_mem = MockWritableMem {
            base: dst_va,
            data: Mutex::new(Vec::new()),
            allow_write: false,
            write_calls: std::sync::atomic::AtomicUsize::new(0),
        };
        let fallback_reply = storage.dispatch_with_memory(&ctx, &[], Some(&ro_mem));
        assert_eq!(fallback_reply.result, 0);
        assert_eq!(fallback_reply.recv_data.as_slice(), &*payload);
    }

    #[test]
    fn storage_object_reads_directly_into_guest_slice_and_falls_back_when_tracked() {
        use crate::sf::hipc::HipcBufferDescriptor;
        use crate::sf::service::{RequestMemory, ServiceContext};
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Clone, Copy)]
        enum SliceMode {
            Direct,
            TrackedNone,
            RacingFail,
        }

        struct DirectSliceMem {
            base: u64,
            data: Mutex<Vec<u8>>,
            mode: SliceMode,
            slice_calls: AtomicUsize,
            write_calls: AtomicUsize,
        }

        impl RequestMemory for DirectSliceMem {
            fn read(&self, _address: u64, size: usize) -> Vec<u8> {
                vec![0u8; size]
            }

            fn write(&self, address: u64, src: &[u8]) -> bool {
                self.write_calls.fetch_add(1, Ordering::Relaxed);
                let off = usize::try_from(address - self.base).unwrap();
                let mut guard = self.data.lock();
                guard[off..off + src.len()].copy_from_slice(src);
                true
            }

            fn with_write_slice(
                &self,
                address: u64,
                len: usize,
                writer: &mut dyn FnMut(&mut [u8]) -> bool,
            ) -> Option<bool> {
                self.slice_calls.fetch_add(1, Ordering::Relaxed);
                match self.mode {
                    SliceMode::Direct => {
                        let off = usize::try_from(address - self.base).unwrap();
                        let mut guard = self.data.lock();
                        Some(writer(&mut guard[off..off + len]))
                    }
                    SliceMode::TrackedNone => None,
                    SliceMode::RacingFail => Some(false),
                }
            }
        }

        let payload_len = 128 * 1024;
        let payload: Arc<[u8]> = Arc::from(
            (0..payload_len)
                .map(|i| u8::try_from((i * 17 + 3) & 0xFF).unwrap())
                .collect::<Vec<u8>>(),
        );
        let mut storage = StorageObject::new(Arc::new(InMemoryStorage::new(Arc::clone(&payload))));
        let dst_va = 0x20_0000u64;
        let mut req = HipcMessage::default();
        req.recv_buffers.push(HipcBufferDescriptor {
            address: dst_va,
            size: u64::try_from(payload_len).unwrap(),
            mode: 0,
        });
        let mut args = [0u8; 16];
        args[8..16].copy_from_slice(&u64::try_from(payload_len).unwrap().to_le_bytes());
        let ctx = ServiceContext {
            command_id: storage_command::READ,
            input: &args,
            request: &req,
        };

        // 1. Direct zero-copy slice write bypasses `STORAGE_READ_SCRATCH` + `mem.write`.
        let direct = DirectSliceMem {
            base: dst_va,
            data: Mutex::new(vec![0u8; payload_len]),
            mode: SliceMode::Direct,
            slice_calls: AtomicUsize::new(0),
            write_calls: AtomicUsize::new(0),
        };
        let r1 = storage.dispatch_with_memory(&ctx, &[], Some(&direct));
        assert_eq!(r1.result, 0);
        assert_eq!(r1.recv_data, [] as [u8; 0]);
        assert_eq!(direct.slice_calls.load(Ordering::Relaxed), 1);
        assert_eq!(direct.write_calls.load(Ordering::Relaxed), 0);
        assert_eq!(direct.data.lock().as_slice(), &*payload);

        // 2. Write-tracked range (`None`) falls back to scratch + `mem.write`.
        let tracked = DirectSliceMem {
            base: dst_va,
            data: Mutex::new(vec![0u8; payload_len]),
            mode: SliceMode::TrackedNone,
            slice_calls: AtomicUsize::new(0),
            write_calls: AtomicUsize::new(0),
        };
        let r2 = storage.dispatch_with_memory(&ctx, &[], Some(&tracked));
        assert_eq!(r2.result, 0);
        assert_eq!(r2.recv_data, [] as [u8; 0]);
        assert_eq!(tracked.slice_calls.load(Ordering::Relaxed), 1);
        assert_eq!(tracked.write_calls.load(Ordering::Relaxed), 1);
        assert_eq!(tracked.data.lock().as_slice(), &*payload);

        // 3. Direct slice read returning `Some(false)` (e.g. concurrent reprotect)
        //    cleanly falls back to scratch + `mem.write` and succeeds.
        let racing = DirectSliceMem {
            base: dst_va,
            data: Mutex::new(vec![0u8; payload_len]),
            mode: SliceMode::RacingFail,
            slice_calls: AtomicUsize::new(0),
            write_calls: AtomicUsize::new(0),
        };
        let r3 = storage.dispatch_with_memory(&ctx, &[], Some(&racing));
        assert_eq!(r3.result, 0);
        assert_eq!(r3.recv_data, [] as [u8; 0]);
        assert_eq!(racing.slice_calls.load(Ordering::Relaxed), 1);
        assert_eq!(racing.write_calls.load(Ordering::Relaxed), 1);
        assert_eq!(racing.data.lock().as_slice(), &*payload);
    }
}
