// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! `IStorage` / `IStorageAccessor` -- the am storage objects applets and the
//! system exchange. Port of C# `Ryujinx.HLE.HOS.Services.Am.AppletAE.IStorage`
//! + `IStorageAccessor`.
//!
//! An [`IStorage`] owns a byte buffer; `Open` vends an [`IStorageAccessor`] over
//! the same buffer to read/write it through guest-memory IPC buffers. Applets
//! exchange these as their input/output data (the payloads carried by
//! [`AppletSession`](crate::applets::AppletSession)).
//!
//! Buffer transport: `Read` returns its bytes as [`ServiceReply::recv_data`]
//! (the CPU<->service bridge copies them to the request's effective output
//! buffer -- the `B` descriptor, or the `C` recv-list entry a small
//! auto-select buffer travels by); `Write` consumes the request's resolved
//! input-buffer bytes ([`HipcMessage::send_data`], which the bridge reads from
//! the `X`/`A` descriptor the client sent). Writing through a service-held
//! memory handle instead used to land the launch parameter in a detached
//! buffer the guest never saw (Let's Go aborted 2162-0001 on its unwritten
//! launch-params magic).
//!
//! [`HipcMessage::send_data`]: crate::sf::hipc::HipcMessage

use std::sync::{Arc, Mutex};

use crate::services::UNKNOWN_COMMAND;
use crate::sf::service::{IpcService, ServiceContext, ServiceReply};

/// am result codes (module 128).
mod rc {
    use crate::services::result;
    /// The object is invalid (e.g. a write to a read-only storage).
    pub const OBJECT_INVALID: u32 = result(128, 500);
    /// The requested position is out of the storage bounds.
    pub const OUT_OF_BOUNDS: u32 = result(128, 503);
}

/// `IStorage` command ids.
mod storage_command {
    /// `Open() -> object<IStorageAccessor>`.
    pub const OPEN: u32 = 0;
}

/// `IStorageAccessor` command ids.
mod accessor_command {
    /// `GetSize() -> u64`.
    pub const GET_SIZE: u32 = 0;
    /// `Write(u64 position, buffer<0x21>)`.
    pub const WRITE: u32 = 10;
    /// `Read(u64 position) -> buffer<0x22>`.
    pub const READ: u32 = 11;
}

/// The shared byte buffer behind an `IStorage` and its accessors.
type SharedData = Arc<Mutex<Vec<u8>>>;

/// `IStorage` -- a byte buffer applets exchange. `Open` vends an
/// [`IStorageAccessor`] over the same buffer.
pub struct IStorage {
    data: SharedData,
    read_only: bool,
    pending: Vec<Box<dyn IpcService>>,
}

impl IStorage {
    /// Creates a storage over `data` (read-write unless `read_only`).
    #[must_use]
    pub fn new(data: Vec<u8>, read_only: bool) -> Self {
        Self {
            data: Arc::new(Mutex::new(data)),
            read_only,
            pending: Vec::new(),
        }
    }

    /// A copy of the storage payload (read by a command that receives this
    /// storage as an input object, e.g. `ILibraryAppletAccessor::PushInData`).
    ///
    /// # Panics
    ///
    /// Panics only if the internal lock is poisoned (a prior holder panicked).
    #[must_use]
    pub fn data(&self) -> Vec<u8> {
        self.data.lock().expect("storage").clone()
    }
}

impl IpcService for IStorage {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            storage_command::OPEN => {
                self.pending.push(Box::new(IStorageAccessor {
                    data: Arc::clone(&self.data),
                    read_only: self.read_only,
                }));
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_objects(&mut self) -> Vec<Box<dyn IpcService>> {
        std::mem::take(&mut self.pending)
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        // An `IStorage` may be passed as an input object (`PushInData`).
        Some(self)
    }
}

/// `IStorageAccessor` -- read/write access to an [`IStorage`]'s buffer.
pub struct IStorageAccessor {
    data: SharedData,
    read_only: bool,
}

impl IStorageAccessor {
    /// Reads the 8-byte position argument, if present.
    fn position(ctx: &ServiceContext) -> Option<u64> {
        ctx.input
            .get(0..8)
            .map(|b| u64::from_le_bytes(b.try_into().expect("8 bytes")))
    }

    /// `Write(position, buffer<0x21>)`: copy the request's resolved input
    /// buffer into the storage at `position` (clamped to the buffer end).
    fn write(&self, ctx: &ServiceContext) -> ServiceReply {
        if self.read_only {
            return ServiceReply::err(rc::OBJECT_INVALID);
        }
        let Some(position) = Self::position(ctx) else {
            return ServiceReply::err(rc::OUT_OF_BOUNDS);
        };
        {
            let mut data = self.data.lock().expect("storage");
            let len = data.len() as u64;
            if position > len {
                return ServiceReply::err(rc::OUT_OF_BOUNDS);
            }
            if let Some(bytes) = ctx.request.send_data.first() {
                let start = usize::try_from(position).unwrap_or(0);
                let n = bytes
                    .len()
                    .min(usize::try_from(len - position).unwrap_or(0));
                data[start..start + n].copy_from_slice(&bytes[..n]);
            }
        }
        ServiceReply::ok(vec![])
    }

    /// `Read(position) -> buffer<0x22>`: reply the storage bytes from
    /// `position` (clamped) as receive-buffer data -- the bridge copies them to
    /// the request's effective output buffer (`B` or `C` recv-list; C#
    /// `GetBufferType0x22`).
    fn read(&self, ctx: &ServiceContext) -> ServiceReply {
        let Some(position) = Self::position(ctx) else {
            return ServiceReply::err(rc::OUT_OF_BOUNDS);
        };
        let data = self.data.lock().expect("storage");
        let len = data.len() as u64;
        if position > len {
            return ServiceReply::err(rc::OUT_OF_BOUNDS);
        }
        let buffer_size = ctx.request.out_buffer(0).map_or(0, |(_, size)| size);
        let size = usize::try_from(buffer_size.min(len - position)).unwrap_or(0);
        let start = usize::try_from(position).unwrap_or(0);
        ServiceReply {
            recv_data: data[start..start + size].to_vec(),
            ..ServiceReply::ok(vec![])
        }
    }
}

impl IpcService for IStorageAccessor {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            accessor_command::GET_SIZE => {
                let size = self.data.lock().expect("storage").len() as u64;
                ServiceReply::ok(size.to_le_bytes().to_vec())
            }
            accessor_command::WRITE => self.write(ctx),
            accessor_command::READ => self.read(ctx),
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{IStorage, IStorageAccessor, accessor_command, rc, storage_command};
    use crate::sf::hipc::{HipcBufferDescriptor, HipcMessage, HipcRecvListDescriptor};
    use crate::sf::service::{IpcService, ServiceContext};
    use std::sync::{Arc, Mutex};

    fn buffer(address: u64, size: u64) -> HipcBufferDescriptor {
        HipcBufferDescriptor {
            address,
            size,
            mode: 0,
        }
    }

    fn accessor(data: Vec<u8>, read_only: bool) -> IStorageAccessor {
        IStorageAccessor {
            data: Arc::new(Mutex::new(data)),
            read_only,
        }
    }

    #[test]
    fn open_vends_an_accessor_sub_object() {
        let mut storage = IStorage::new(vec![1, 2, 3], false);
        let request = HipcMessage::default();
        let reply = storage.dispatch(&ServiceContext {
            command_id: storage_command::OPEN,
            input: &[],
            request: &request,
        });
        assert_eq!(reply.result, 0);
        assert_eq!(storage.take_pending_objects().len(), 1);
    }

    #[test]
    fn get_size_returns_buffer_length() {
        let mut acc = accessor(vec![0; 0x88], false);
        let request = HipcMessage::default();
        let reply = acc.dispatch(&ServiceContext {
            command_id: accessor_command::GET_SIZE,
            input: &[],
            request: &request,
        });
        assert_eq!(reply.output, 0x88u64.to_le_bytes());
    }

    #[test]
    fn write_then_read_round_trips_through_request_buffers() {
        let mut acc = accessor(vec![0u8; 8], false);

        // Write(position = 2, resolved input buffer of 4 bytes) -> storage[2..6].
        let write_req = HipcMessage {
            send_buffers: vec![buffer(0x1000, 4)],
            send_data: vec![vec![0xAA, 0xBB, 0xCC, 0xDD]],
            ..HipcMessage::default()
        };
        let reply = acc.dispatch(&ServiceContext {
            command_id: accessor_command::WRITE,
            input: &2u64.to_le_bytes(),
            request: &write_req,
        });
        assert_eq!(reply.result, 0);

        // Read(position = 2, recv buffer size 4) replies the bytes as recv_data
        // for the bridge to copy to the guest buffer.
        let read_req = HipcMessage {
            recv_buffers: vec![buffer(0x2000, 4)],
            ..HipcMessage::default()
        };
        let reply = acc.dispatch(&ServiceContext {
            command_id: accessor_command::READ,
            input: &2u64.to_le_bytes(),
            request: &read_req,
        });
        assert_eq!(reply.result, 0);
        assert_eq!(reply.recv_data, vec![0xAA, 0xBB, 0xCC, 0xDD]);
    }

    #[test]
    fn read_serves_a_recv_list_buffer_with_zero_b_placeholder() {
        // C# `GetBufferType0x22`: a small auto-select output buffer arrives as a
        // `C` recv-list descriptor plus a zero-address `B` placeholder. Reading
        // Let's Go's 0x88-byte launch-parameter storage takes exactly this path;
        // resolving only `B` descriptors hands the guest zeros and it asserts
        // on the launch-params magic (2162-0001).
        let payload: Vec<u8> = (0..0x88u32)
            .map(|i| u8::try_from(i & 0xFF).unwrap())
            .collect();
        let mut acc = accessor(payload.clone(), true);

        let read_req = HipcMessage {
            recv_buffers: vec![buffer(0, 0)], // zero `B` placeholder
            recv_list: vec![HipcRecvListDescriptor {
                address: 0x3000,
                size: 0x88,
            }],
            ..HipcMessage::default()
        };
        let reply = acc.dispatch(&ServiceContext {
            command_id: accessor_command::READ,
            input: &0u64.to_le_bytes(),
            request: &read_req,
        });
        assert_eq!(reply.result, 0);
        assert_eq!(
            reply.recv_data, payload,
            "the C descriptor's size bounds the read"
        );
    }

    #[test]
    fn write_to_read_only_storage_is_rejected() {
        let mut acc = accessor(vec![0u8; 4], true);
        let request = HipcMessage {
            send_buffers: vec![buffer(0, 4)],
            send_data: vec![vec![0u8; 4]],
            ..HipcMessage::default()
        };
        let reply = acc.dispatch(&ServiceContext {
            command_id: accessor_command::WRITE,
            input: &0u64.to_le_bytes(),
            request: &request,
        });
        assert_eq!(reply.result, rc::OBJECT_INVALID);
    }

    #[test]
    fn out_of_bounds_position_is_rejected() {
        let mut acc = accessor(vec![0u8; 4], false);
        let request = HipcMessage::default();
        let reply = acc.dispatch(&ServiceContext {
            command_id: accessor_command::READ,
            input: &99u64.to_le_bytes(),
            request: &request,
        });
        assert_eq!(reply.result, rc::OUT_OF_BOUNDS);
    }
}
