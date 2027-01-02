// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The Android binder transact path -- `IHOSBinderDriver::TransactParcel`.
//!
//! `vi` hands the guest's compositor an `IGraphicBufferProducer` over a binder.
//! The guest drives it by serialising a request into a *Parcel*, issuing a
//! `TransactParcel(code, parcel)`, and parsing the reply Parcel. This module
//! provides the Parcel codec and the producer transaction dispatch over a
//! [`BufferQueue`].
//!
//! Mirrors C# `Ryujinx.HLE.HOS.Services.SurfaceFlinger.IHOSBinderDriver` +
//! `GraphicBufferProducer`.

use std::collections::HashMap;
use std::sync::Arc;

use parking_lot::Mutex;

use super::buffer_queue::{
    BufferQueue, BufferQueueError, GraphicBufferInfo, QueueBufferMetadata, SlotFence,
};
use super::display::{SharedDisplay, SwapPacing};
use super::gpu_backend::{DisplayFrameRequest, GpuChannelBackend};
use super::nvmap::NvMap;
use super::syncpoints::GpuSyncpoints;
use crate::services::UNKNOWN_COMMAND;
use crate::sf::event::ServiceEvent;
use crate::sf::service::{IpcService, ServiceContext, ServiceReply};

/// `IGraphicBufferProducer` transaction codes (Android `BnGraphicBufferProducer`).
pub mod transaction {
    /// `RequestBuffer`.
    pub const REQUEST_BUFFER: u32 = 1;
    /// `SetBufferCount`.
    pub const SET_BUFFER_COUNT: u32 = 2;
    /// `DequeueBuffer`.
    pub const DEQUEUE_BUFFER: u32 = 3;
    /// `DetachBuffer`.
    pub const DETACH_BUFFER: u32 = 4;
    /// `DetachNextBuffer`.
    pub const DETACH_NEXT_BUFFER: u32 = 5;
    /// `AttachBuffer`.
    pub const ATTACH_BUFFER: u32 = 6;
    /// `QueueBuffer`.
    pub const QUEUE_BUFFER: u32 = 7;
    /// `CancelBuffer`.
    pub const CANCEL_BUFFER: u32 = 8;
    /// `Query`.
    pub const QUERY: u32 = 9;
    /// `Connect`.
    pub const CONNECT: u32 = 10;
    /// `Disconnect`.
    pub const DISCONNECT: u32 = 11;
    /// `SetPreallocatedBuffer`.
    pub const SET_PREALLOCATED_BUFFER: u32 = 14;
    /// `GetBufferHistory`.
    pub const GET_BUFFER_HISTORY: u32 = 17;
}

/// Android status codes (`android::status_t`); `0` is OK.
pub mod status {
    /// Success.
    pub const OK: i32 = 0;
    /// A blocking operation would block (no free buffer).
    pub const WOULD_BLOCK: i32 = -11;
    /// Out of memory / no populated slot available (`NO_MEMORY`).
    pub const NO_MEMORY: i32 = -12;
    /// Resource busy (`BUSY`).
    pub const BUSY: i32 = -16;
    /// Bad value / out-of-range argument.
    pub const BAD_VALUE: i32 = -22;
    /// The producer is not connected (`NO_INIT`).
    pub const NO_INIT: i32 = -19;
}

/// A serialised Android Parcel: a flat data blob with a 16-byte header
/// (`dataSize`, `dataOffset`, `objectsSize`, `objectsOffset`).
#[derive(Debug, Default, Clone)]
pub struct Parcel {
    data: Vec<u8>,
    read_pos: usize,
}

impl Parcel {
    /// An empty parcel ready to be written into.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Parse a flattened parcel (header + payload). Unknown/short input yields
    /// an empty readable payload rather than panicking.
    #[must_use]
    pub fn from_flattened(bytes: &[u8]) -> Self {
        if bytes.len() < 16 {
            return Self::new();
        }
        let data_size = read_le_u32(bytes, 0) as usize;
        let data_offset = read_le_u32(bytes, 4) as usize;
        let end = data_offset.saturating_add(data_size);
        let data = bytes.get(data_offset..end).unwrap_or(&[]).to_vec();
        Self { data, read_pos: 0 }
    }

    /// Serialise to a flattened parcel (header + payload, no binder objects).
    #[must_use]
    pub fn into_flattened(self) -> Vec<u8> {
        let data_offset: u32 = 16;
        let len = u32::try_from(self.data.len()).unwrap_or(u32::MAX);
        let mut out = Vec::with_capacity(16 + self.data.len());
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&data_offset.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // objectsSize
        out.extend_from_slice(&data_offset.saturating_add(len).to_le_bytes());
        out.extend_from_slice(&self.data);
        out
    }

    /// Read the next little-endian `i32` (0 if the payload is exhausted).
    pub fn read_i32(&mut self) -> i32 {
        let mut buf = [0u8; 4];
        if let Some(slice) = self.data.get(self.read_pos..self.read_pos + 4) {
            buf.copy_from_slice(slice);
            self.read_pos += 4;
        }
        i32::from_le_bytes(buf)
    }

    /// Read the next little-endian `u32` (0 if the payload is exhausted).
    pub fn read_u32(&mut self) -> u32 {
        let mut buf = [0u8; 4];
        if let Some(slice) = self.data.get(self.read_pos..self.read_pos + 4) {
            buf.copy_from_slice(slice);
            self.read_pos += 4;
        }
        u32::from_le_bytes(buf)
    }

    /// Read the next little-endian `i64` (0 if the payload is exhausted).
    /// C# `Parcel.ReadInt64` -- e.g. the flattened-object size that precedes a
    /// flattenable like `QueueBufferInput`.
    pub fn read_i64(&mut self) -> i64 {
        let mut buf = [0u8; 8];
        if let Some(slice) = self.data.get(self.read_pos..self.read_pos + 8) {
            buf.copy_from_slice(slice);
            self.read_pos += 8;
        }
        i64::from_le_bytes(buf)
    }

    /// Skip `count` bytes of payload (fields a transaction reads but this HLE
    /// does not consume).
    pub const fn skip(&mut self, count: usize) {
        self.read_pos = self.read_pos.saturating_add(count);
    }

    /// Append a little-endian `i32`.
    pub fn write_i32(&mut self, value: i32) {
        self.data.extend_from_slice(&value.to_le_bytes());
    }

    /// Append a little-endian `u32`.
    pub fn write_u32(&mut self, value: u32) {
        self.data.extend_from_slice(&value.to_le_bytes());
    }

    /// Append raw bytes -- a pre-flattened object echoed back verbatim (e.g. the
    /// `GraphicBuffer` strong pointer `RequestBuffer` returns).
    pub fn write_bytes(&mut self, bytes: &[u8]) {
        self.data.extend_from_slice(bytes);
    }

    /// The unread remainder of the payload. Used to capture a flattened object
    /// (an `AndroidStrongPointer<GraphicBuffer>`) without parsing it.
    #[must_use]
    pub fn remaining(&self) -> &[u8] {
        self.data.get(self.read_pos..).unwrap_or(&[])
    }

    /// Consume the binder interface token that precedes every transaction's
    /// payload: a strict-mode policy `i32` followed by a UTF-16 descriptor
    /// string (`ReadString16`). Mirrors C# `Parcel.ReadInterfaceToken`; the
    /// per-transaction fields (slot, `what`, ...) follow it.
    pub fn read_interface_token(&mut self) {
        let _strict_policy = self.read_i32();
        // ReadString16: an i32 length followed by (len + 1) UTF-16 code units
        // (the trailing null included). A negative length means an empty string.
        // Every parcel read advances 4-byte-aligned (C# `ReadInPlace` aligns the
        // position up to 4), so the string skip must round its byte count up.
        let len = self.read_i32();
        if let Ok(units) = usize::try_from(len) {
            let bytes = units.saturating_add(1).saturating_mul(2);
            let aligned = bytes.saturating_add(3) & !3usize;
            self.read_pos = self.read_pos.saturating_add(aligned);
        }
    }
}

/// The binder server: routes producer transactions to a buffer queue.
#[derive(Debug, Default)]
pub struct Binder {
    /// The connected producer api (C# `BufferQueueCore.ConnectedApi`;
    /// `None` = `NoApi`).
    connected_api: Option<i32>,
}

impl Binder {
    /// Create a disconnected binder.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            connected_api: None,
        }
    }

    /// Whether the producer side is connected.
    #[must_use]
    pub const fn is_connected(&self) -> bool {
        self.connected_api.is_some()
    }

    /// Handle a `TransactParcel(code, request)` against `queue`, returning the
    /// reply parcel. Mirrors `GraphicBufferProducer.OnTransact`.
    pub fn transact(&mut self, queue: &mut BufferQueue, code: u32, request: &[u8]) -> Vec<u8> {
        let mut input = Parcel::from_flattened(request);
        // Every transaction's payload is preceded by the interface token, which
        // the real `IBinder.OnTransact` wrapper reads before the per-code switch.
        input.read_interface_token();
        let mut reply = Parcel::new();
        match code {
            transaction::CONNECT => self.connect(queue, &mut input, &mut reply),
            transaction::DISCONNECT => {
                // Disconnect(api): C# returns BadValue unless `api` matches the
                // connected api (a disconnect-before-connect is BadValue too).
                let api = input.read_i32();
                if self.connected_api == Some(api) {
                    queue.free_all_buffers();
                    self.connected_api = None;
                    reply.write_i32(status::OK);
                } else {
                    reply.write_i32(status::BAD_VALUE);
                }
            }
            transaction::SET_BUFFER_COUNT => Self::set_buffer_count(queue, &mut input, &mut reply),
            transaction::DEQUEUE_BUFFER => self.dequeue(queue, &mut input, &mut reply),
            transaction::DETACH_BUFFER => Self::detach_buffer(queue, &mut input, &mut reply),
            transaction::DETACH_NEXT_BUFFER => Self::detach_next_buffer(queue, &mut reply),
            transaction::ATTACH_BUFFER => Self::attach_buffer(queue, &input, &mut reply),
            transaction::QUEUE_BUFFER => Self::queue(queue, &mut input, &mut reply),
            transaction::CANCEL_BUFFER => Self::cancel(queue, &mut input, &mut reply),
            transaction::QUERY => Self::query(queue, &mut input, &mut reply),
            transaction::REQUEST_BUFFER => self.request_buffer(queue, &mut input, &mut reply),
            transaction::SET_PREALLOCATED_BUFFER => {
                Self::set_preallocated_buffer(queue, &mut input, &mut reply);
            }
            transaction::GET_BUFFER_HISTORY => {
                let _count = input.read_i32();
                reply.write_i32(status::OK);
            }
            _ => {
                reply.write_i32(status::BAD_VALUE);
            }
        }
        reply.into_flattened()
    }

    fn set_buffer_count(queue: &mut BufferQueue, input: &mut Parcel, reply: &mut Parcel) {
        let count = input.read_i32();
        let status = usize::try_from(count)
            .map_err(|_| BufferQueueError::BadSlot)
            .and_then(|c| queue.set_buffer_count(c));
        reply.write_i32(to_status(status));
    }

    fn detach_buffer(queue: &mut BufferQueue, input: &mut Parcel, reply: &mut Parcel) {
        let slot = input.read_i32();
        let status = usize::try_from(slot)
            .map_err(|_| BufferQueueError::BadSlot)
            .and_then(|s| queue.detach_buffer(s));
        reply.write_i32(to_status(status));
    }

    fn detach_next_buffer(queue: &mut BufferQueue, reply: &mut Parcel) {
        if let Ok(buffer) = queue.detach_next_buffer() {
            reply.write_bytes(&buffer);
            write_no_fence(reply);
            reply.write_i32(status::OK);
        } else {
            reply.write_i32(0); // null GraphicBuffer strong pointer
            write_no_fence(reply);
            reply.write_i32(status::NO_MEMORY);
        }
    }

    fn attach_buffer(queue: &mut BufferQueue, input: &Parcel, reply: &mut Parcel) {
        let buffer = input.remaining().to_vec();
        if let Ok(slot) = queue.attach_buffer(&buffer) {
            reply.write_i32(i32::try_from(slot).unwrap_or(-1));
            reply.write_i32(status::OK);
        } else {
            reply.write_i32(-1);
            reply.write_i32(status::BUSY);
        }
    }

    fn connect(&mut self, queue: &BufferQueue, input: &mut Parcel, reply: &mut Parcel) {
        // [producerListener handle][api][producerControlledByApp]. A second
        // connect while one api is bound is BadValue (C# `ConnectedApi !=
        // NoApi`); the QueueBufferOutput is written on every path.
        let _listener = input.read_i32();
        let api = input.read_i32();
        write_queue_buffer_output(queue, reply);
        if self.connected_api.is_some() {
            reply.write_i32(status::BAD_VALUE);
        } else {
            self.connected_api = Some(api);
            reply.write_i32(status::OK);
        }
    }

    fn dequeue(&self, queue: &mut BufferQueue, input: &mut Parcel, reply: &mut Parcel) {
        // DequeueBuffer(async, width, height, format, usage). The reply is
        // [slot][AndroidStrongPointer<AndroidFence>][status] -- C#
        // `IGraphicBufferProducer.OnTransact` writes the fence strong pointer
        // unconditionally, before the status, on every path. A disconnected
        // producer reports NoInit.
        let _async = input.read_i32();
        let _width = input.read_u32();
        let _height = input.read_u32();
        let _format = input.read_u32();
        let _usage = input.read_u32();
        if self.connected_api.is_none() {
            reply.write_i32(-1);
            write_no_fence(reply);
            reply.write_i32(status::NO_INIT);
            return;
        }
        match queue.dequeue() {
            Ok(slot) => {
                reply.write_i32(i32::try_from(slot).unwrap_or(-1));
                write_no_fence(reply);
                reply.write_i32(status::OK);
            }
            Err(BufferQueueError::NoFreeSlot) => {
                reply.write_i32(-1);
                write_no_fence(reply);
                reply.write_i32(status::WOULD_BLOCK);
            }
            Err(_) => {
                reply.write_i32(-1);
                write_no_fence(reply);
                reply.write_i32(status::BAD_VALUE);
            }
        }
    }

    fn queue(queue: &mut BufferQueue, input: &mut Parcel, reply: &mut Parcel) {
        let slot = input.read_i32();
        let metadata = read_queue_buffer_input(input);
        let result = usize::try_from(slot)
            .map_err(|_| BufferQueueError::BadSlot)
            .and_then(|s| queue.queue_with_metadata(s, metadata));
        // C# writes NumPendingBuffers = Queue.Count right after queueing; the
        // consumer scan-out runs after the transaction (see
        // `HosBinderDriver::compose`), gated on the queued buffer's fence.
        write_queue_buffer_output(queue, reply);
        reply.write_i32(to_status(result));
    }

    fn cancel(queue: &mut BufferQueue, input: &mut Parcel, reply: &mut Parcel) {
        let slot = input.read_i32();
        let result = usize::try_from(slot)
            .map_err(|_| BufferQueueError::BadSlot)
            .and_then(|s| queue.cancel(s));
        reply.write_i32(to_status(result));
    }

    fn set_preallocated_buffer(queue: &mut BufferQueue, input: &mut Parcel, reply: &mut Parcel) {
        // [slot][AndroidStrongPointer<GraphicBuffer>]. We store the strong pointer
        // verbatim (we have no GPU to bind it to, but `RequestBuffer` must hand it
        // back to the producer). Mirrors C# `BufferQueueProducer.SetPreallocatedBuffer`.
        let slot = input.read_i32();
        let buffer = input.remaining().to_vec();
        let result = usize::try_from(slot)
            .map_err(|_| BufferQueueError::BadSlot)
            .and_then(|s| queue.set_preallocated(s, &buffer));
        reply.write_i32(to_status(result));
    }

    fn request_buffer(&self, queue: &BufferQueue, input: &mut Parcel, reply: &mut Parcel) {
        // Return the slot's preallocated `GraphicBuffer` strong pointer (which the
        // producer derefs), then the status. Mirrors C#
        // `BufferQueueProducer.RequestBuffer`: NoInit when disconnected, BadValue
        // (with a null strong pointer) for a slot that is not producer-owned or
        // has no registered buffer.
        let slot = input.read_i32();
        if self.connected_api.is_none() {
            reply.write_i32(0);
            reply.write_i32(status::NO_INIT);
            return;
        }
        match usize::try_from(slot) {
            Ok(s)
                if queue.state(s) == Some(super::buffer_queue::BufferState::Dequeued)
                    && !queue.graphic_buffer(s).is_empty() =>
            {
                reply.write_bytes(queue.graphic_buffer(s));
                reply.write_i32(status::OK);
            }
            _ => {
                // Not dequeued / no buffer registered: null pointer + BadValue.
                reply.write_i32(0);
                reply.write_i32(status::BAD_VALUE);
            }
        }
    }

    fn query(queue: &BufferQueue, input: &mut Parcel, reply: &mut Parcel) {
        // C# `BufferQueueProducer.Query` over `NativeWindowAttribute`: Width=0,
        // Height=1, Format=2, MinUnqueuedBuffers=3, ConsumerRunningBehind=9,
        // ConsumerUsageBits=10, MaxBufferCountAsync=12; anything else is
        // BadValue (with the 0 out-value still written).
        let (value, result) = match input.read_i32() {
            0 => (queue.default_width, status::OK),
            1 => (queue.default_height, status::OK),
            2 => (i32::try_from(queue.default_format).unwrap_or(0), status::OK),
            // MinUnqueuedBuffers: `GetMinUndequeuedBufferCountLocked(false)`
            // is 0 (`UseAsyncBuffer` is false on this path -- the ctor
            // default, and SetPreallocatedBuffer re-clears it).
            // ConsumerUsageBits: the consumer never sets them.
            3 | 10 => (0, status::OK),
            9 => (i32::from(queue.queued_count() > 1), status::OK),
            12 => (
                i32::try_from(queue.max_buffer_count()).unwrap_or(0),
                status::OK,
            ),
            _ => (0, status::BAD_VALUE),
        };
        reply.write_i32(value);
        reply.write_i32(result);
    }
}

/// `sizeof(AndroidFence)` -- `int FenceCount` followed by `NvFence[4]` (each
/// `NvFence` is `{ u32 Id; u32 Value }`, so `4 + 4 * 8 = 0x24`).
const ANDROID_FENCE_SIZE: u32 = 0x24;
/// `NvFence.InvalidSyncPointId` (`uint.MaxValue`) -- the `NoFence` sentinel id.
const NV_FENCE_INVALID_SYNCPOINT_ID: u32 = u32::MAX;

/// Parse the full `QueueBufferInput` flattenable positioned right after the
/// slot field in a `QueueBuffer` request parcel.
///
/// Mirrors C# `inputParcel.ReadFlattenable<QueueBufferInput>()`: an `i64`
/// flattened size, then the 0x54-byte struct -- `Timestamp` (i64),
/// `IsAutoTimestamp` (i32), `Crop` (`Left`, `Top`, `Right`, `Bottom` as 4 x i32),
/// `ScalingMode` (i32), `Transform` (u32), `StickyTransform` (u32),
/// `Async` (i32), `SwapInterval` (i32), and the 0x24-byte `AndroidFence`.
fn read_queue_buffer_input(input: &mut Parcel) -> QueueBufferMetadata {
    let _flattened_size = input.read_i64();
    let _timestamp = input.read_i64();
    let _is_auto_timestamp = input.read_i32();
    let crop_left = input.read_i32();
    let crop_top = input.read_i32();
    let crop_right = input.read_i32();
    let crop_bottom = input.read_i32();
    let _scaling_mode = input.read_i32();
    let transform = input.read_u32();
    let _sticky_transform = input.read_u32();
    let _is_async = input.read_i32();
    let swap_interval = input.read_i32();
    let count = input.read_u32();
    let mut fence = SlotFence {
        count: count.min(4),
        ..SlotFence::default()
    };
    for entry in &mut fence.fences {
        entry.id = input.read_u32();
        entry.value = input.read_u32();
    }
    QueueBufferMetadata {
        crop_left,
        crop_top,
        crop_right,
        crop_bottom,
        transform,
        swap_interval,
        fence,
    }
}

/// Write the dequeue reply's fence: an `AndroidStrongPointer<AndroidFence>`
/// wrapping `AndroidFence.NoFence`.
///
/// C# `DequeueBuffer` always hands back the slot's fence (here the reset
/// `NoFence`) via `Parcel.WriteStrongPointer`, which writes `hasObject = true`
/// then the flattened size and struct. Writing a bare `0` (a *null* strong
/// pointer) instead makes the producer build a null fence object and crash when
/// it later waits on the dequeued buffer before rendering. Mirrors C#
/// `Parcel.WriteStrongPointer(ref strongFence)` + `AndroidFence.NoFence`.
fn write_no_fence(reply: &mut Parcel) {
    // AndroidStrongPointer: hasObject (a bool padded to 4 bytes) + the i64
    // flattened size, then the flattened object.
    reply.write_i32(1);
    reply.write_u32(ANDROID_FENCE_SIZE);
    reply.write_u32(0);
    // AndroidFence::NoFence: FenceCount = 0 with NvFences[0].Id = the invalid
    // sentinel (so the producer treats it as "nothing to wait on"); the
    // remaining three NvFences are zero.
    reply.write_u32(0);
    reply.write_u32(NV_FENCE_INVALID_SYNCPOINT_ID);
    reply.write_u32(0);
    reply.write_bytes(&[0u8; 24]);
}

/// Write a `QueueBufferOutput` { width, height, transformHint, numPendingBuffers }.
fn write_queue_buffer_output(queue: &BufferQueue, reply: &mut Parcel) {
    // C# `QueueBufferOutput`: the queue's CURRENT defaults (1x1 until a
    // preallocated buffer overwrites them), the transform hint, and the
    // pending-buffer count.
    reply.write_i32(queue.default_width);
    reply.write_i32(queue.default_height);
    reply.write_u32(0); // transformHint
    reply.write_u32(u32::try_from(queue.queued_count()).unwrap_or(0)); // numPendingBuffers
}

/// Map a queue result to an Android status code.
const fn to_status(result: Result<(), BufferQueueError>) -> i32 {
    match result {
        Ok(()) => status::OK,
        Err(_) => status::BAD_VALUE,
    }
}

/// Read a little-endian `u32` at `offset` (0 if out of range).
fn read_le_u32(bytes: &[u8], offset: usize) -> u32 {
    let mut buf = [0u8; 4];
    if let Some(slice) = bytes.get(offset..offset + 4) {
        buf.copy_from_slice(slice);
    }
    u32::from_le_bytes(buf)
}

/// Read a little-endian `i32` at `offset` (0 if out of range).
fn read_le_i32(bytes: &[u8], offset: usize) -> i32 {
    let mut buf = [0u8; 4];
    if let Some(slice) = bytes.get(offset..offset + 4) {
        buf.copy_from_slice(slice);
    }
    i32::from_le_bytes(buf)
}

/// `IHOSBinderDriver` command ids (this HLE subset).
mod binder_command {
    /// `TransactParcel(s32 binder, u32 code, u32 flags, buffer<5> in) -> buffer<6> out`.
    pub const TRANSACT_PARCEL: u32 = 0;
    /// `AdjustRefcount(s32 binder, s32 addval, s32 type)`.
    pub const ADJUST_REFCOUNT: u32 = 1;
    /// `GetNativeHandle(s32 binder, u32 type) -> handle<copy, event>`.
    pub const GET_NATIVE_HANDLE: u32 = 2;
    /// `TransactParcelAuto(s32 binder, u32 code, u32 flags, buffer<0x21> in) -> buffer<0x22> out`.
    pub const TRANSACT_PARCEL_AUTO: u32 = 3;
}

/// The `IHOSBinderDriver` IPC service (C# `HOSBinderDriverServer`).
///
/// Hands the guest's compositor an `IGraphicBufferProducer` over a binder and
/// routes its `TransactParcel`s to the addressed layer's [`BufferQueue`].
/// A binder id selects a producer; here it is a layer id (the `vi` layer whose
/// queue the producer drives). The input parcel arrives in an `A`/`0x21` send
/// buffer (resolved by the CPU<->service bridge into
/// [`HipcMessage::send_data`](crate::sf::hipc::HipcMessage::send_data)); the
/// reply parcel is returned in the `B`/`0x22` receive buffer. Mirrors C#
/// `Ryujinx.HLE.HOS.Services.SurfaceFlinger.IHOSBinderDriver`.
pub struct HosBinderDriver {
    displays: SharedDisplay,
    /// Per-producer (binder id -> connection state).
    binders: HashMap<i32, Binder>,
    pending_events: Vec<ServiceEvent>,
}

impl HosBinderDriver {
    /// Create a binder relay over the shared display compositor.
    #[must_use]
    pub fn new(displays: SharedDisplay) -> Self {
        Self {
            displays,
            binders: HashMap::new(),
            pending_events: Vec::new(),
        }
    }

    /// Run a `TransactParcel`: route the input parcel to the addressed layer's
    /// buffer queue, returning the reply parcel as receive-buffer data.
    fn transact_parcel(&mut self, ctx: &ServiceContext) -> ServiceReply {
        let binder_id = read_le_i32(ctx.input, 0);
        let code = read_le_u32(ctx.input, 4);
        let parcel = ctx.request.send_data.first().map_or(&[][..], Vec::as_slice);

        let Ok(layer_id) = u64::try_from(binder_id) else {
            return ServiceReply::ok(vec![]);
        };
        let binder = self.binders.entry(binder_id).or_default();
        // The reply parcel (empty if there is no such producer); the compositor
        // lock is held only for the transaction, including its update of the
        // buffer-free event. Updating that after unlocking could clear the event
        // just after the consumer freed a slot and signalled it.
        let mut reply =
            self.displays
                .lock()
                .layer_queue_mut(layer_id)
                .map_or_else(Vec::new, |queue| {
                    let reply = binder.transact(queue, code, parcel);
                    match code {
                        // Mirrors C# `BufferQueueCore.CheckSystemEventsLocked`
                        // called at the end of `DequeueBuffer` and `QueueBuffer`:
                        // keep the buffer-free event clear whenever no free
                        // slots remain so a guest waiting on `GetNativeHandle`
                        // blocks until a slot becomes free again.
                        transaction::DEQUEUE_BUFFER | transaction::QUEUE_BUFFER => {
                            if queue.has_free_slot() {
                                queue.free_event().signal();
                            } else {
                                queue.free_event().clear();
                            }
                        }
                        // Mirrors C# `BufferQueueProducer`: `SetBufferCount`,
                        // `CancelBuffer`, `Disconnect`, `SetPreallocatedBuffer`,
                        // and detach operations make buffer slots free and must
                        // re-signal `WaitBufferFreeEvent` (otherwise a producer
                        // that previously exhausted all slots and then tears
                        // down / re-preallocates its swapchain deadlocks on
                        // `WaitSynchronization`).
                        transaction::SET_BUFFER_COUNT
                        | transaction::CANCEL_BUFFER
                        | transaction::DISCONNECT
                        | transaction::SET_PREALLOCATED_BUFFER
                        | transaction::DETACH_BUFFER
                        | transaction::DETACH_NEXT_BUFFER => queue.free_event().signal(),
                        _ => {}
                    }
                    reply
                });
        // When `VsyncCompositor` is driving `SurfaceFlinger` at 60 Hz /
        // `swap_interval`, defer scan-out to the compositor thread (waking it
        // immediately only in `swap_interval == 0` mode). Without a running
        // compositor (unit tests), fall back to immediate scan-out.
        if code == transaction::QUEUE_BUFFER {
            let compositor_active = {
                let displays = self.displays.lock();
                if displays.is_compositor_active() {
                    displays.notify_buffer_queued();
                    true
                } else {
                    false
                }
            };
            if !compositor_active {
                self.compose(layer_id);
            }
        }
        // C# builds the reply in a ZERO-INITIALISED buffer of the full
        // receive-buffer size and writes the whole thing back; the guest parcel
        // reader may touch bytes past the payload, so the tail must be zeros,
        // not stale memory from a previous transaction.
        if let Some((_, size)) = ctx.request.out_buffer(0) {
            let full = usize::try_from(size).unwrap_or(reply.len());
            if full > reply.len() {
                reply.resize(full, 0);
            }
        }
        ServiceReply {
            recv_data: reply,
            ..ServiceReply::ok(vec![])
        }
    }

    /// The consumer's scan-out of `layer_id`, draining every queued buffer
    /// immediately (used when no `VsyncCompositor` thread is active, e.g. in
    /// unit tests).
    ///
    /// Mirrors C# `SurfaceFlinger.Compose` + `PostFrameBuffer`
    /// (`SurfaceFlinger.cs:359-487`).
    fn compose(&self, layer_id: u64) {
        while compose_layer_once(&self.displays, layer_id, true).is_some() {}
    }

    fn try_enqueue_display_frame(
        backend: Option<&Arc<dyn GpuChannelBackend>>,
        nvmap: Option<&Arc<Mutex<NvMap>>>,
        syncpoints: Option<&Arc<dyn GpuSyncpoints>>,
        info: GraphicBufferInfo,
        meta: QueueBufferMetadata,
        release: &Arc<dyn Fn() + Send + Sync>,
    ) -> bool {
        let (Some(backend_arc), Some(nvmap_arc)) = (backend, nvmap) else {
            return false;
        };
        if info.width <= 0 || info.height <= 0 {
            return false;
        }
        let handle_key = if info.surface_nvmap_handle != 0 {
            info.surface_nvmap_handle
        } else {
            info.nvmap_id
        };
        let cpu_address = {
            let mut map = nvmap_arc.lock();
            let resolved = if map.get(handle_key).is_some() {
                Some(handle_key)
            } else {
                map.handle_from_id(handle_key)
            };
            resolved
                .and_then(|h| map.get(h))
                .filter(|h| h.allocated)
                .map(|h| h.address.wrapping_add(info.surface_offset))
        };
        let Some(cpu_address) = cpu_address else {
            return false;
        };
        let frame_req = DisplayFrameRequest {
            cpu_address,
            width: info.width,
            height: info.height,
            stride: 0,
            is_linear: false,
            gob_blocks_in_y: info.gob_blocks_in_y(),
            color_format: info.color_format,
            crop_left: meta.crop_left,
            crop_top: meta.crop_top,
            crop_right: meta.crop_right,
            crop_bottom: meta.crop_bottom,
            flip_x: meta.flip_x(),
            flip_y: meta.flip_y(),
        };
        if !backend_arc.enqueue_display_frame(frame_req, Arc::clone(release)) {
            return false;
        }
        let backend_weak = Arc::downgrade(backend_arc);
        let signal_ready = move || {
            if let Some(b) = backend_weak.upgrade() {
                b.signal_frame_ready();
                b.interrupt();
            }
        };
        match (syncpoints, meta.fence.last()) {
            (Some(sp), Some(last)) if last.is_valid() => {
                let _ = sp.register_callback(last.id as usize, last.value, Box::new(signal_ready));
            }
            _ => signal_ready(),
        }
        true
    }
}

/// Acquire and post at most one queued buffer from `layer_id`, returning its
/// requested `swap_interval` if a buffer was acquired. A buffer that is not
/// `visible` is released once rendered, without showing it.
fn compose_layer_once(displays: &SharedDisplay, layer_id: u64, visible: bool) -> Option<i32> {
    let mut guard = displays.lock();
    let syncpoints = guard.gpu_syncpoints();
    let backend = guard.gpu_backend();
    let nvmap = guard.nvmap();
    let queue = guard.layer_queue_mut(layer_id)?;
    let (slot, frame_number) = queue.acquire().ok()?;
    let meta = queue.queue_metadata(slot);
    let buffer_info = queue.graphic_buffer_info(slot);
    drop(guard);

    // For an enqueued frame this runs on the GPU thread, inside `present()`. That
    // thread is not dispatching then, so interrupting it here would only abort
    // its next `dispatch_calls()` before the first command.
    let release: Arc<dyn Fn() + Send + Sync> = {
        // Weak refs break the Arc cycle:
        // GpuExecutor -> SynchronizationManager / Window ->
        // release closure -> DisplayManager -> GpuExecutor.
        let displays_weak = Arc::downgrade(displays);
        Arc::new(move || {
            if let Some(displays) = displays_weak.upgrade() {
                let mut displays = displays.lock();
                if let Some(queue) = displays.layer_queue_mut(layer_id) {
                    // Fails if the producer took the slot back meanwhile (e.g. by
                    // disconnecting): it is not ours to free any more.
                    if queue.release(slot, frame_number).is_ok() {
                        queue.free_event().signal();
                    }
                }
            }
        })
    };

    let enqueued = buffer_info.filter(|_| visible).is_some_and(|info| {
        HosBinderDriver::try_enqueue_display_frame(
            backend.as_ref(),
            nvmap.as_ref(),
            syncpoints.as_ref(),
            info,
            meta,
            &release,
        )
    });

    if !enqueued {
        // Headless / no-GPU / unbacked / hidden buffer fallback: gate slot
        // release directly on the attached GPU fence.
        let backend_weak = backend.as_ref().map(Arc::downgrade);
        let release_and_interrupt = move || {
            release();
            if let Some(backend) = backend_weak.as_ref().and_then(std::sync::Weak::upgrade) {
                backend.interrupt();
            }
        };
        match (syncpoints, meta.fence.last()) {
            (Some(syncpoints), Some(last)) if last.is_valid() => {
                let _ = syncpoints.register_callback(
                    last.id as usize,
                    last.value,
                    Box::new(release_and_interrupt),
                );
            }
            _ => release_and_interrupt(),
        }
    }

    Some(meta.swap_interval)
}

/// Acquire and post at most one queued buffer of every layer in `displays` that is
/// due one, returning the number of refresh ticks until the next layer is due
/// (`0` = all of them asked for an unbounded `swap_interval`), or `None` if no
/// layer had a buffer.
///
/// The host window holds one image, so only the newest of these layers is shown;
/// the others still get their buffers back, or their producers would stall.
///
/// Called on each `VSync` cadence tick by [`VsyncCompositor`](super::display::VsyncCompositor)
/// to mirror C# `SurfaceFlinger.Compose` (`SurfaceFlinger.cs:403`).
pub(crate) fn compose_due_layers(displays: &SharedDisplay, pacing: SwapPacing) -> Option<i32> {
    let due = displays.lock().due_layers(pacing);
    let mut composed = Vec::new();
    for layer_id in due {
        if let Some(swap_interval) = compose_layer_once(displays, layer_id, composed.is_empty()) {
            composed.push((layer_id, swap_interval));
        }
    }
    if composed.is_empty() {
        return None;
    }
    Some(displays.lock().record_composed(&composed, pacing))
}

impl IpcService for HosBinderDriver {
    fn dispatch(&mut self, ctx: &ServiceContext) -> ServiceReply {
        match ctx.command_id {
            // TransactParcel / ...Auto differ only in buffer descriptor type
            // (A/B vs 0x21/0x22); both resolve to send_data/recv_data here.
            binder_command::TRANSACT_PARCEL | binder_command::TRANSACT_PARCEL_AUTO => {
                self.transact_parcel(ctx)
            }
            // AdjustRefcount: the producer is owned by the layer for its lifetime;
            // acknowledge the strong/weak ref change without reaping it.
            binder_command::ADJUST_REFCOUNT => ServiceReply::ok(vec![]),
            // GetNativeHandle: hand back the layer's buffer-release event (a copy
            // handle); the guest waits on it for a free buffer slot. Signalled up
            // front (every preallocated buffer starts free) and re-signalled each
            // time the consumer's scan-out releases a slot (C#
            // `BufferQueueCore.SignalWaitBufferFreeEvent`).
            binder_command::GET_NATIVE_HANDLE => {
                let layer_id = u64::try_from(read_le_i32(ctx.input, 0)).unwrap_or(u64::MAX);
                let mut displays = self.displays.lock();
                // An id without a layer still gets an event, which never blocks.
                let event = displays
                    .layer_queue_mut(layer_id)
                    .map_or_else(ServiceEvent::new, |queue| queue.free_event().clone());
                event.signal();
                drop(displays);
                self.pending_events.push(event);
                ServiceReply::ok(vec![])
            }
            _ => ServiceReply::err(UNKNOWN_COMMAND),
        }
    }

    fn take_pending_events(&mut self) -> Vec<ServiceEvent> {
        std::mem::take(&mut self.pending_events)
    }
}

#[cfg(test)]
mod tests {
    use super::{Binder, Parcel, status, transaction};
    use crate::services::buffer_queue::BufferQueue;

    /// Build a request parcel from a sequence of i32 fields, prefixed by the
    /// interface token every real transaction carries (and `transact` skips):
    /// a strict-mode policy word + a 1-char UTF-16 descriptor (its two code
    /// units packed into one word, keeping everything 4-byte aligned).
    fn request(fields: &[i32]) -> Vec<u8> {
        let mut p = Parcel::new();
        p.write_i32(0); // strict-mode policy
        p.write_i32(1); // descriptor length = 1 char -> skips (1 + 1) * 2 = 4 bytes
        p.write_i32(0); // the char + null terminator
        for &f in fields {
            p.write_i32(f);
        }
        p.into_flattened()
    }

    /// Read and discard the dequeue reply's fence -- an
    /// `AndroidStrongPointer<AndroidFence>`: `hasObject` + the i64 flattened size
    /// + the 36-byte `AndroidFence` = twelve `u32`s.
    fn skip_fence(reply: &mut Parcel) {
        for _ in 0..12 {
            reply.read_u32();
        }
    }

    #[test]
    fn parcel_round_trips_through_flattening() {
        let mut p = Parcel::new();
        p.write_i32(7);
        p.write_u32(0xDEAD_BEEF);
        let flat = p.into_flattened();

        let mut back = Parcel::from_flattened(&flat);
        assert_eq!(back.read_i32(), 7);
        assert_eq!(back.read_u32(), 0xDEAD_BEEF);
        // Reading past the end yields zero, not a panic.
        assert_eq!(back.read_i32(), 0);
    }

    #[test]
    fn connect_then_dequeue_queue_cycle() {
        let mut binder = Binder::new();
        let mut queue = BufferQueue::new(2);

        // Connect: api=2, producerControlledByApp=1 (listener handle first).
        // The C# defaults are 1x1 until a preallocated buffer overwrites them.
        let reply = binder.transact(&mut queue, transaction::CONNECT, &request(&[0, 2, 1]));
        let mut reply = Parcel::from_flattened(&reply);
        assert_eq!(reply.read_u32(), 1, "width reported (C# DefaultWidth)");
        assert_eq!(reply.read_u32(), 1, "height reported (C# DefaultHeight)");
        reply.read_u32(); // transformHint
        reply.read_u32(); // numPendingBuffers
        assert_eq!(reply.read_i32(), status::OK);
        assert!(binder.is_connected());

        // Dequeue a slot.
        let reply = binder.transact(&mut queue, transaction::DEQUEUE_BUFFER, &request(&[]));
        let mut reply = Parcel::from_flattened(&reply);
        let slot = reply.read_i32();
        assert_eq!(slot, 0);
        skip_fence(&mut reply);
        assert_eq!(reply.read_i32(), status::OK);

        // Queue that slot.
        let reply = binder.transact(&mut queue, transaction::QUEUE_BUFFER, &request(&[slot]));
        let mut reply = Parcel::from_flattened(&reply);
        for _ in 0..4 {
            reply.read_u32(); // QueueBufferOutput
        }
        assert_eq!(reply.read_i32(), status::OK);
        // The producer transaction leaves the frame pending (C# QueueBuffer
        // reports NumPendingBuffers = Queue.Count); the consumer scan-out is
        // the binder driver's `compose`, which runs after the transaction.
        assert_eq!(queue.queued_count(), 1);
    }

    #[test]
    fn dequeue_fence_is_a_non_null_no_fence_strong_pointer() {
        // The producer waits on the dequeue fence before rendering, so it must be
        // a *non-null* AndroidStrongPointer<AndroidFence> (hasObject=1) wrapping
        // NoFence -- a bare 0 (null pointer) makes the guest deref a null fence.
        let mut binder = Binder::new();
        let mut queue = BufferQueue::new(2);
        binder.transact(&mut queue, transaction::CONNECT, &request(&[0, 2, 1]));
        let reply = binder.transact(&mut queue, transaction::DEQUEUE_BUFFER, &request(&[]));
        let mut reply = Parcel::from_flattened(&reply);
        assert_eq!(reply.read_i32(), 0, "slot");
        assert_eq!(reply.read_i32(), 1, "hasObject = true (non-null fence)");
        assert_eq!(reply.read_u32(), 0x24, "flattened size low word");
        assert_eq!(reply.read_u32(), 0, "flattened size high word");
        assert_eq!(reply.read_u32(), 0, "FenceCount = 0 (NoFence)");
        assert_eq!(
            reply.read_u32(),
            u32::MAX,
            "NvFences[0].Id = invalid sentinel"
        );
        assert_eq!(reply.read_u32(), 0, "NvFences[0].Value");
        for _ in 0..6 {
            assert_eq!(reply.read_u32(), 0, "remaining NvFences are zero");
        }
        assert_eq!(reply.read_i32(), status::OK);
    }

    #[test]
    fn dequeue_reports_would_block_when_full() {
        let mut binder = Binder::new();
        let mut queue = BufferQueue::new(1);
        binder.transact(&mut queue, transaction::CONNECT, &request(&[0, 2, 1]));

        // Drain the only slot.
        binder.transact(&mut queue, transaction::DEQUEUE_BUFFER, &request(&[]));

        let reply = binder.transact(&mut queue, transaction::DEQUEUE_BUFFER, &request(&[]));
        let mut reply = Parcel::from_flattened(&reply);
        assert_eq!(reply.read_i32(), -1, "no slot");
        skip_fence(&mut reply);
        assert_eq!(reply.read_i32(), status::WOULD_BLOCK);
    }

    #[test]
    fn query_returns_surface_geometry() {
        let mut binder = Binder::new();
        let mut queue = BufferQueue::new(3);

        // Height starts at the C# default (1); Format at Rgba8888 (1);
        // MinUnqueuedBuffers is 0 (UseAsyncBuffer false); an unknown attribute
        // reports BadValue with a 0 out-value.
        let mut reply = Parcel::from_flattened(&binder.transact(
            &mut queue,
            transaction::QUERY,
            &request(&[1]),
        ));
        assert_eq!(reply.read_i32(), 1, "height query (C# DefaultHeight)");
        assert_eq!(reply.read_i32(), status::OK);

        let mut reply = Parcel::from_flattened(&binder.transact(
            &mut queue,
            transaction::QUERY,
            &request(&[2]),
        ));
        assert_eq!(reply.read_i32(), 1, "format query = Rgba8888");
        assert_eq!(reply.read_i32(), status::OK);

        let mut reply = Parcel::from_flattened(&binder.transact(
            &mut queue,
            transaction::QUERY,
            &request(&[3]),
        ));
        assert_eq!(reply.read_i32(), 0, "MinUnqueuedBuffers query");
        assert_eq!(reply.read_i32(), status::OK);

        let mut reply = Parcel::from_flattened(&binder.transact(
            &mut queue,
            transaction::QUERY,
            &request(&[7]),
        ));
        assert_eq!(reply.read_i32(), 0, "unknown attribute out-value");
        assert_eq!(
            reply.read_i32(),
            status::BAD_VALUE,
            "unknown attribute is BadValue"
        );

        // A preallocated buffer's header (width=1280, height=720, format=1)
        // overwrites the defaults, exactly as C# SetPreallocatedBuffer does.
        let mut prealloc = Parcel::new();
        prealloc.write_i32(0); // slot
        prealloc.write_i32(1); // strong pointer: hasObject
        prealloc.write_i32(0x16c); // flattened size (i64 low)
        prealloc.write_i32(0); // flattened size (i64 high)
        prealloc.write_i32(0x4247_4652); // header: magic 'GBFR'
        prealloc.write_i32(1280); // width
        prealloc.write_i32(720); // height
        prealloc.write_i32(1280); // stride
        prealloc.write_i32(1); // format Rgba8888
        let flat = {
            let mut with_token = Parcel::new();
            with_token.write_i32(0); // strict policy
            with_token.write_i32(-1); // empty interface token
            with_token.write_bytes(prealloc.remaining());
            with_token.into_flattened()
        };
        let _ = binder.transact(&mut queue, transaction::SET_PREALLOCATED_BUFFER, &flat);
        let mut reply = Parcel::from_flattened(&binder.transact(
            &mut queue,
            transaction::QUERY,
            &request(&[0]),
        ));
        assert_eq!(
            reply.read_i32(),
            1280,
            "width follows the preallocated buffer"
        );
    }

    #[test]
    fn set_preallocated_buffer_registers_the_slot() {
        let mut binder = Binder::new();
        let mut queue = BufferQueue::new(4);
        binder.transact(&mut queue, transaction::CONNECT, &request(&[0, 2, 1]));

        // SetPreallocatedBuffer(slot=2) [+ a GraphicBuffer strong pointer we
        // ignore]; the interface token is consumed first, so slot=2 reads cleanly.
        let mut reply = Parcel::from_flattened(&binder.transact(
            &mut queue,
            transaction::SET_PREALLOCATED_BUFFER,
            &request(&[2, 0]),
        ));
        assert_eq!(reply.read_i32(), status::OK, "preallocation acknowledged");

        // Once a slot is preallocated, dequeue only returns preallocated slots.
        let mut reply = Parcel::from_flattened(&binder.transact(
            &mut queue,
            transaction::DEQUEUE_BUFFER,
            &request(&[]),
        ));
        assert_eq!(reply.read_i32(), 2, "dequeue returns the preallocated slot");
        skip_fence(&mut reply);
        assert_eq!(reply.read_i32(), status::OK);

        // With its one preallocated slot taken, the next dequeue blocks.
        let mut reply = Parcel::from_flattened(&binder.transact(
            &mut queue,
            transaction::DEQUEUE_BUFFER,
            &request(&[]),
        ));
        assert_eq!(reply.read_i32(), -1);
        skip_fence(&mut reply);
        assert_eq!(reply.read_i32(), status::WOULD_BLOCK);
    }

    /// A fresh display manager with one layer, for driving the binder driver's
    /// consumer scan-out (`compose`) the way `transact_parcel` does.
    fn display_with_layer() -> (super::SharedDisplay, u64) {
        let displays: super::SharedDisplay = std::sync::Arc::new(parking_lot::Mutex::new(
            crate::services::display::DisplayManager::new(),
        ));
        let layer_id = {
            let mut d = displays.lock();
            let display_id = d.open_display("Default").expect("open display");
            d.open_layer(display_id).expect("open layer")
        };
        (displays, layer_id)
    }

    /// The buffer-free event of `layer_id`.
    fn free_event(
        displays: &super::SharedDisplay,
        layer_id: u64,
    ) -> crate::sf::event::ServiceEvent {
        let mut displays = displays.lock();
        displays
            .layer_queue_mut(layer_id)
            .expect("layer")
            .free_event()
            .clone()
    }

    /// Send one parcel through the driver, as a guest does.
    fn call_parcel(
        driver: &mut super::HosBinderDriver,
        layer_id: u64,
        code: u32,
        parcel: Vec<u8>,
    ) -> Vec<u8> {
        let mut input = i32::try_from(layer_id).unwrap().to_le_bytes().to_vec();
        input.extend_from_slice(&code.to_le_bytes());
        input.extend_from_slice(&0u32.to_le_bytes());
        let request = crate::sf::hipc::HipcMessage {
            send_data: vec![parcel],
            ..crate::sf::hipc::HipcMessage::default()
        };
        let ctx = crate::sf::service::ServiceContext {
            command_id: 0,
            input: &input,
            request: &request,
        };
        driver.transact_parcel(&ctx).recv_data
    }

    #[test]
    fn queue_recycles_the_buffer_so_dequeue_keeps_succeeding() {
        // With a single preallocated buffer and no GPU attached, the producer
        // can dequeue -> queue the same slot every frame: the driver's compose
        // scans it out and frees it immediately, so the next dequeue still
        // succeeds (rather than blocking the producer forever).
        let (displays, layer_id) = display_with_layer();
        let driver = super::HosBinderDriver::new(std::sync::Arc::clone(&displays));
        let buffer_event = free_event(&displays, layer_id);
        let mut binder = Binder::new();
        let mut d = displays.lock();
        let queue = d.layer_queue_mut(layer_id).unwrap();
        binder.transact(queue, transaction::CONNECT, &request(&[0, 2, 1]));
        binder.transact(
            queue,
            transaction::SET_PREALLOCATED_BUFFER,
            &request(&[0, 0]),
        );
        drop(d);

        for _ in 0..4 {
            let reply = binder.transact(
                displays.lock().layer_queue_mut(layer_id).unwrap(),
                transaction::DEQUEUE_BUFFER,
                &request(&[]),
            );
            let mut reply = Parcel::from_flattened(&reply);
            assert_eq!(reply.read_i32(), 0, "slot dequeued");
            skip_fence(&mut reply);
            assert_eq!(reply.read_i32(), status::OK);

            binder.transact(
                displays.lock().layer_queue_mut(layer_id).unwrap(),
                transaction::QUEUE_BUFFER,
                &request(&[0]),
            );
            driver.compose(layer_id);
            assert_eq!(
                displays
                    .lock()
                    .layer_queue_mut(layer_id)
                    .unwrap()
                    .queued_count(),
                0,
                "queued frame recycled by the compositor"
            );
            assert!(
                buffer_event.is_signaled(),
                "release signals the buffer-free event"
            );
            buffer_event.clear();
        }
    }

    #[test]
    fn queue_buffer_input_fence_is_parsed_and_stored() {
        // The QueueBuffer payload after the slot is C# ReadFlattenable
        // <QueueBufferInput>: an i64 flattened size, the 0x30 bytes of
        // timestamp/crop/transform fields, then the AndroidFence. The fence
        // must land on the queued slot for the consumer to gate on.
        let mut binder = Binder::new();
        let mut queue = BufferQueue::new(2);
        binder.transact(&mut queue, transaction::CONNECT, &request(&[0, 2, 1]));
        let reply = binder.transact(&mut queue, transaction::DEQUEUE_BUFFER, &request(&[]));
        let slot = Parcel::from_flattened(&reply).read_i32();

        let mut fields = vec![
            slot, 0x54, 0, // slot, flattened size (i64)
            0, 0, // Timestamp
            1, // IsAutoTimestamp
            0, 0, 1280, 720, // Crop
            0,   // ScalingMode
            0,   // Transform
            0,   // StickyTransform
            0,   // Async
            1,   // SwapInterval
            2,   // FenceCount
        ];
        fields.extend_from_slice(&[5, 100, 7, 200, 0, 0, 0, 0]); // NvFence[4]
        let reply = binder.transact(&mut queue, transaction::QUEUE_BUFFER, &request(&fields));
        let mut reply = Parcel::from_flattened(&reply);
        for _ in 0..4 {
            reply.read_u32(); // QueueBufferOutput
        }
        assert_eq!(reply.read_i32(), status::OK);

        let fence = queue.fence(0);
        assert_eq!(fence.count, 2);
        assert_eq!(
            fence.fences[0],
            super::super::buffer_queue::NvFence { id: 5, value: 100 }
        );
        assert_eq!(
            fence.fences[1],
            super::super::buffer_queue::NvFence { id: 7, value: 200 }
        );
        assert_eq!(
            fence.last(),
            Some(super::super::buffer_queue::NvFence { id: 7, value: 200 }),
            "the consumer gates on the LAST fence (C# NvFences[FenceCount - 1])"
        );
    }

    /// A recording [`GpuChannelBackend`](crate::services::gpu_backend::GpuChannelBackend)
    /// that counts `interrupt` calls; every other operation is inert.
    #[derive(Debug, Default)]
    struct RecordingBackend {
        interrupts: std::sync::atomic::AtomicUsize,
    }

    impl crate::services::gpu_backend::GpuChannelBackend for RecordingBackend {
        fn create_channel(&self) -> u64 {
            0
        }
        fn destroy_channel(&self, _channel: u64) {}
        fn create_address_space(&self) -> u64 {
            0
        }
        fn as_map(&self, _as_id: u64, _cpu_va: u64, _gpu_va: u64, _size: u64, _kind: u8) {}
        fn as_unmap(&self, _as_id: u64, _gpu_va: u64, _size: u64) {}
        fn bind_channel(&self, _channel: u64, _as_id: u64) {}
        fn push_entries(&self, _channel: u64, _entries: &[u64]) {}
        fn push_host_command_buffer(&self, _channel: u64, _words: &[u32]) {}
        fn signal_new_entries(&self) {}
        fn interrupt(&self) {
            self.interrupts
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
    }

    #[test]
    fn compose_gates_release_on_the_last_fence() {
        use std::sync::atomic::Ordering;

        use crate::services::syncpoints::GpuSyncpoints as _;

        let (displays, layer_id) = display_with_layer();
        let syncpoints =
            std::sync::Arc::new(crate::services::syncpoints::LocalSyncpoints::default());
        let backend = std::sync::Arc::new(RecordingBackend::default());
        displays.lock().set_gpu(
            std::sync::Arc::clone(&syncpoints) as _,
            std::sync::Arc::clone(&backend) as _,
        );
        let driver = super::HosBinderDriver::new(std::sync::Arc::clone(&displays));

        // Queue a buffer whose (last) fence is syncpoint 3 reaching 2.
        let fence = super::super::buffer_queue::SlotFence {
            count: 1,
            fences: [
                super::super::buffer_queue::NvFence { id: 3, value: 2 },
                super::super::buffer_queue::NvFence::default(),
                super::super::buffer_queue::NvFence::default(),
                super::super::buffer_queue::NvFence::default(),
            ],
        };
        let mut d = displays.lock();
        let queue = d.layer_queue_mut(layer_id).unwrap();
        let slot = queue.dequeue().expect("dequeue");
        queue.queue_with_fence(slot, fence).expect("queue");
        drop(d);
        let buffer_event = free_event(&displays, layer_id);
        buffer_event.clear();
        driver.compose(layer_id);

        // Unsignalled fence: acquired by the consumer, NOT released.
        assert_eq!(
            displays
                .lock()
                .layer_queue_mut(layer_id)
                .unwrap()
                .state(slot),
            Some(crate::services::buffer_queue::BufferState::Acquired),
            "slot held until the GPU reaches the fence"
        );
        assert!(!buffer_event.is_signaled());
        assert_eq!(backend.interrupts.load(Ordering::SeqCst), 0);

        // The GPU reaches the fence threshold: the callback releases the slot,
        // signals the buffer-free event, and interrupts the command processor.
        syncpoints.increment(3);
        syncpoints.increment(3);
        assert_eq!(
            displays
                .lock()
                .layer_queue_mut(layer_id)
                .unwrap()
                .state(slot),
            Some(crate::services::buffer_queue::BufferState::Free),
            "fence fire releases the slot"
        );
        assert!(
            buffer_event.is_signaled(),
            "release signals the buffer-free event"
        );
        assert_eq!(
            backend.interrupts.load(Ordering::SeqCst),
            1,
            "release interrupts the GPU"
        );
    }

    #[test]
    fn compose_releases_immediately_for_expired_or_invalid_fences() {
        use std::sync::atomic::Ordering;

        let (displays, layer_id) = display_with_layer();
        let syncpoints =
            std::sync::Arc::new(crate::services::syncpoints::LocalSyncpoints::default());
        let backend = std::sync::Arc::new(RecordingBackend::default());
        displays.lock().set_gpu(
            std::sync::Arc::clone(&syncpoints) as _,
            std::sync::Arc::clone(&backend) as _,
        );
        let driver = super::HosBinderDriver::new(std::sync::Arc::clone(&displays));

        // An already-expired fence (threshold 0 = current value) fires the
        // callback inline at registration, like C# RegisterCallbackOnSyncpoint.
        let fence = super::super::buffer_queue::SlotFence {
            count: 1,
            fences: [super::super::buffer_queue::NvFence { id: 3, value: 0 }; 4],
        };
        let mut d = displays.lock();
        let queue = d.layer_queue_mut(layer_id).unwrap();
        let expired = queue.dequeue().unwrap();
        queue.queue_with_fence(expired, fence).unwrap();
        drop(d);
        driver.compose(layer_id);
        assert_eq!(
            displays
                .lock()
                .layer_queue_mut(layer_id)
                .unwrap()
                .state(expired),
            Some(crate::services::buffer_queue::BufferState::Free),
            "expired fence releases inline"
        );

        // An invalid fence id is C# `AndroidFence.RegisterCallback`'s
        // `callback(null)` path: released immediately, never registered.
        let fence = super::super::buffer_queue::SlotFence {
            count: 1,
            fences: [super::super::buffer_queue::NvFence {
                id: u32::MAX,
                value: 0,
            }; 4],
        };
        let mut d = displays.lock();
        let queue = d.layer_queue_mut(layer_id).unwrap();
        let invalid = queue.dequeue().unwrap();
        queue.queue_with_fence(invalid, fence).unwrap();
        drop(d);
        driver.compose(layer_id);
        assert_eq!(
            displays
                .lock()
                .layer_queue_mut(layer_id)
                .unwrap()
                .state(invalid),
            Some(crate::services::buffer_queue::BufferState::Free),
            "invalid fence releases immediately"
        );
        assert_eq!(
            backend.interrupts.load(Ordering::SeqCst),
            2,
            "each release interrupts"
        );
    }

    #[test]
    fn request_buffer_returns_the_registered_graphic_buffer() {
        // A null reply here crashes the guest (it derefs the buffer pointer), so
        // RequestBuffer must echo back the strong pointer SetPreallocatedBuffer
        // stored. Register slot 0 with a recognisable "GraphicBuffer" payload.
        let mut binder = Binder::new();
        let mut queue = BufferQueue::new(2);
        binder.transact(&mut queue, transaction::CONNECT, &request(&[0, 2, 1]));
        // request(&[slot, hasObject, a, b]) -> after the slot, [hasObject,a,b] is
        // the stored strong pointer (hasObject=1 + two payload words).
        binder.transact(
            &mut queue,
            transaction::SET_PREALLOCATED_BUFFER,
            &request(&[0, 1, 0x1111, 0x2222]),
        );

        // RequestBuffer requires the slot to be producer-owned (C# checks the
        // Dequeued state), so dequeue it first.
        binder.transact(&mut queue, transaction::DEQUEUE_BUFFER, &request(&[]));
        let reply = binder.transact(&mut queue, transaction::REQUEST_BUFFER, &request(&[0]));
        let mut reply = Parcel::from_flattened(&reply);
        assert_eq!(reply.read_i32(), 1, "non-null strong pointer");
        assert_eq!(reply.read_i32(), 0x1111);
        assert_eq!(reply.read_i32(), 0x2222);
        assert_eq!(reply.read_i32(), status::OK);
    }

    #[test]
    fn set_preallocated_buffer_rejects_out_of_range_slot() {
        let mut binder = Binder::new();
        let mut queue = BufferQueue::new(2);
        let mut reply = Parcel::from_flattened(&binder.transact(
            &mut queue,
            transaction::SET_PREALLOCATED_BUFFER,
            &request(&[9]),
        ));
        assert_eq!(reply.read_i32(), status::BAD_VALUE);
    }

    #[test]
    fn unknown_transaction_is_rejected() {
        let mut binder = Binder::new();
        let mut queue = BufferQueue::new(2);
        let mut reply = Parcel::from_flattened(&binder.transact(&mut queue, 999, &request(&[])));
        assert_eq!(reply.read_i32(), status::BAD_VALUE);
    }

    #[test]
    fn binder_relay_transacts_to_the_addressed_layer_queue() {
        use super::{HosBinderDriver, transaction};
        use crate::services::display::DisplayManager;
        use crate::sf::hipc::HipcMessage;
        use crate::sf::service::{IpcService, ServiceContext};
        use parking_lot::Mutex;
        use std::sync::Arc;

        // A compositor with one open layer; the binder id selects it.
        let displays = Arc::new(Mutex::new(DisplayManager::new()));
        let layer_id = {
            let mut dm = displays.lock();
            let d = dm.open_display("Default").unwrap();
            dm.open_layer(d).unwrap()
        };
        let mut relay = HosBinderDriver::new(Arc::clone(&displays));

        // TransactParcel(binder=layer_id, code=Connect, flags=0) with the input
        // parcel in send_data; the reply parcel comes back in recv_data.
        let mut input = i32::try_from(layer_id).unwrap().to_le_bytes().to_vec();
        input.extend_from_slice(&transaction::CONNECT.to_le_bytes());
        input.extend_from_slice(&0u32.to_le_bytes());
        let connect_parcel = {
            let mut p = Parcel::new();
            p.write_i32(0); // listener
            p.write_i32(2); // api
            p.write_i32(1); // controlledByApp
            p.into_flattened()
        };
        let request = HipcMessage {
            send_data: vec![connect_parcel],
            ..HipcMessage::default()
        };
        let reply = relay.dispatch(&ServiceContext {
            command_id: 0,
            input: &input,
            request: &request,
        });
        assert_eq!(reply.result, 0);
        assert!(
            !reply.recv_data.is_empty(),
            "reply parcel returned in recv_data"
        );
        let mut out = Parcel::from_flattened(&reply.recv_data);
        assert_eq!(
            out.read_u32(),
            1,
            "QueueBufferOutput width (C# DefaultWidth)"
        );

        // GetNativeHandle (cmd 2) hands back the buffer-release event as a copy handle.
        let request = HipcMessage::default();
        let reply = relay.dispatch(&ServiceContext {
            command_id: 2,
            input: &i32::try_from(layer_id).unwrap().to_le_bytes(),
            request: &request,
        });
        assert_eq!(reply.result, 0);
        assert_eq!(
            relay.take_pending_events().len(),
            1,
            "native handle event vended"
        );

        // A binder id with no layer yields an empty reply rather than panicking.
        let request = HipcMessage {
            send_data: vec![vec![]],
            ..HipcMessage::default()
        };
        let mut input = 0x7777i32.to_le_bytes().to_vec();
        input.extend_from_slice(&transaction::QUERY.to_le_bytes());
        input.extend_from_slice(&0u32.to_le_bytes());
        let reply = relay.dispatch(&ServiceContext {
            command_id: 0,
            input: &input,
            request: &request,
        });
        assert_eq!(reply.result, 0);
        assert!(reply.recv_data.is_empty(), "no producer -> empty reply");
    }

    #[test]
    fn unfired_fence_callback_does_not_leak_display_or_gpu_backend() {
        use std::sync::Arc;

        let (displays, layer_id) = display_with_layer();
        let syncpoints = Arc::new(crate::services::syncpoints::LocalSyncpoints::default());
        let backend = Arc::new(RecordingBackend::default());
        displays
            .lock()
            .set_gpu(Arc::clone(&syncpoints) as _, Arc::clone(&backend) as _);
        let driver = super::HosBinderDriver::new(Arc::clone(&displays));

        let weak_displays = Arc::downgrade(&displays);
        let weak_backend = Arc::downgrade(&backend);

        let fence = super::super::buffer_queue::SlotFence {
            count: 1,
            fences: [super::super::buffer_queue::NvFence { id: 1, value: 99 }; 4],
        };
        {
            let mut d = displays.lock();
            let queue = d.layer_queue_mut(layer_id).unwrap();
            let slot = queue.dequeue().unwrap();
            queue.queue_with_fence(slot, fence).unwrap();
            drop(d);
        }
        driver.compose(layer_id);

        drop(driver);
        drop(displays);
        drop(backend);

        assert!(
            weak_displays.upgrade().is_none(),
            "DisplayManager must not leak via unfired fence callback"
        );
        assert!(
            weak_backend.upgrade().is_none(),
            "GpuChannelBackend must not leak via unfired fence callback"
        );
        drop(syncpoints);
    }

    #[test]
    fn set_buffer_count_attach_and_detach_transactions_succeed() {
        let mut queue = BufferQueue::new(64);
        let mut binder = Binder::new();

        // 1. Connect (api = 1) -> reply: [width, height, transform_hint, num_pending, status].
        let connect_out = binder.transact(&mut queue, transaction::CONNECT, &request(&[0, 1, 0]));
        let mut r = Parcel::from_flattened(&connect_out);
        let _w = r.read_u32();
        let _h = r.read_u32();
        let _hint = r.read_u32();
        let _pending = r.read_u32();
        assert_eq!(r.read_i32(), status::OK);

        // 2. SetBufferCount(3) -- required by Switch libvk vkCreateSwapchainKHR.
        let sbc_out = binder.transact(&mut queue, transaction::SET_BUFFER_COUNT, &request(&[3]));
        let mut r = Parcel::from_flattened(&sbc_out);
        assert_eq!(r.read_i32(), status::OK);

        // 3. AttachBuffer -> returns slot >= 0 and status OK.
        let mut attach_p = Parcel::new();
        attach_p.write_i32(0); // strict-mode policy
        attach_p.write_i32(1); // descriptor len = 1
        attach_p.write_i32(0); // descriptor + nul
        attach_p.write_i32(1); // present = 1
        attach_p.write_i32(16); // payload len
        attach_p.write_i32(0); // fd_count
        for _ in 0..4 {
            attach_p.write_u32(0xAAAA_AAAA);
        }
        let attach_out = binder.transact(
            &mut queue,
            transaction::ATTACH_BUFFER,
            &attach_p.into_flattened(),
        );
        let mut r = Parcel::from_flattened(&attach_out);
        let slot = r.read_i32();
        let st = r.read_i32();
        assert!(slot >= 0);
        assert_eq!(st, status::OK);

        // 4. DetachBuffer(slot) -> status OK.
        let detach_out = binder.transact(&mut queue, transaction::DETACH_BUFFER, &request(&[slot]));
        let mut r = Parcel::from_flattened(&detach_out);
        assert_eq!(r.read_i32(), status::OK);
    }

    #[test]
    fn swapchain_reinit_transactions_resignal_buffer_event() {
        let (displays, layer_id) = display_with_layer();
        let mut driver = super::HosBinderDriver::new(std::sync::Arc::clone(&displays));
        let buffer_event = free_event(&displays, layer_id);

        // Connect and preallocate one slot via transact_parcel.
        let _ = call_parcel(
            &mut driver,
            layer_id,
            transaction::CONNECT,
            request(&[0, 2, 1]),
        );
        buffer_event.clear();
        let _ = call_parcel(
            &mut driver,
            layer_id,
            transaction::SET_PREALLOCATED_BUFFER,
            request(&[0, 0]),
        );
        assert!(
            buffer_event.is_signaled(),
            "SetPreallocatedBuffer must signal buffer_event when a free slot is registered"
        );

        // Exhaust the single preallocated slot; next dequeue returns WOULD_BLOCK
        // and clears buffer_event.
        let _ = call_parcel(
            &mut driver,
            layer_id,
            transaction::DEQUEUE_BUFFER,
            request(&[]),
        );
        buffer_event.clear();
        let blocked = call_parcel(
            &mut driver,
            layer_id,
            transaction::DEQUEUE_BUFFER,
            request(&[]),
        );
        let mut r = Parcel::from_flattened(&blocked);
        assert_eq!(r.read_i32(), -1);
        skip_fence(&mut r);
        assert_eq!(r.read_i32(), status::WOULD_BLOCK);
        assert!(!buffer_event.is_signaled());

        // CancelBuffer returns slot 0 to Free and must re-signal buffer_event.
        let _ = call_parcel(
            &mut driver,
            layer_id,
            transaction::CANCEL_BUFFER,
            request(&[0]),
        );
        assert!(
            buffer_event.is_signaled(),
            "CancelBuffer must re-signal buffer_event"
        );

        // Exhaust again, then Disconnect + SetBufferCount must re-signal buffer_event.
        let _ = call_parcel(
            &mut driver,
            layer_id,
            transaction::DEQUEUE_BUFFER,
            request(&[]),
        );
        buffer_event.clear();
        let _ = call_parcel(
            &mut driver,
            layer_id,
            transaction::DISCONNECT,
            request(&[2]),
        );
        assert!(
            buffer_event.is_signaled(),
            "Disconnect must re-signal buffer_event so swapchain re-init never deadlocks"
        );
        buffer_event.clear();
        let _ = call_parcel(
            &mut driver,
            layer_id,
            transaction::CONNECT,
            request(&[0, 2, 1]),
        );
        let _ = call_parcel(
            &mut driver,
            layer_id,
            transaction::SET_BUFFER_COUNT,
            request(&[2]),
        );
        assert!(
            buffer_event.is_signaled(),
            "SetBufferCount must re-signal buffer_event"
        );
    }

    /// A backend that presents every frame it is given right away.
    #[derive(Debug, Default)]
    struct PresentingBackend {
        presented: std::sync::Mutex<Vec<u64>>,
    }

    impl crate::services::gpu_backend::GpuChannelBackend for PresentingBackend {
        fn create_channel(&self) -> u64 {
            0
        }
        fn destroy_channel(&self, _channel: u64) {}
        fn create_address_space(&self) -> u64 {
            0
        }
        fn as_map(&self, _as_id: u64, _cpu_va: u64, _gpu_va: u64, _size: u64, _kind: u8) {}
        fn as_unmap(&self, _as_id: u64, _gpu_va: u64, _size: u64) {}
        fn bind_channel(&self, _channel: u64, _as_id: u64) {}
        fn push_entries(&self, _channel: u64, _entries: &[u64]) {}
        fn push_host_command_buffer(&self, _channel: u64, _words: &[u32]) {}
        fn signal_new_entries(&self) {}
        fn interrupt(&self) {}
        fn enqueue_display_frame(
            &self,
            frame: crate::services::gpu_backend::DisplayFrameRequest,
            release: std::sync::Arc<dyn Fn() + Send + Sync>,
        ) -> bool {
            self.presented.lock().unwrap().push(frame.cpu_address);
            release();
            true
        }
    }

    #[test]
    fn every_due_layer_is_composed_but_only_the_newest_is_shown() {
        use super::{SwapPacing, compose_due_layers};
        use crate::services::buffer_queue::BufferState;
        use std::sync::Arc;

        let (displays, old_layer) = display_with_layer();
        let new_layer = displays.lock().create_stray_layer();
        let backend = Arc::new(PresentingBackend::default());
        let nvmap = Arc::new(parking_lot::Mutex::new(super::NvMap::default()));
        displays.lock().set_gpu(
            Arc::new(crate::services::syncpoints::LocalSyncpoints::default()),
            Arc::clone(&backend) as _,
        );
        displays.lock().set_nvmap(Arc::clone(&nvmap));

        let queue_frame = |layer_id: u64, address: u64| {
            let handle = nvmap.lock().create(0x1000).expect("handle");
            assert!(nvmap.lock().alloc(handle, 0x1000, 0, address));
            let mut buffer = vec![0u8; 0x90];
            buffer[0] = 1; // hasObject
            buffer[0x10..0x14].copy_from_slice(&64i32.to_le_bytes());
            buffer[0x14..0x18].copy_from_slice(&64i32.to_le_bytes());
            buffer[0x80..0x84].copy_from_slice(&handle.to_le_bytes());
            let mut displays = displays.lock();
            let queue = displays.layer_queue_mut(layer_id).unwrap();
            queue.set_preallocated(0, &buffer).unwrap();
            assert_eq!(queue.dequeue(), Ok(0));
            queue.queue(0).unwrap();
            drop(displays);
        };
        let state = |layer_id: u64| {
            let mut displays = displays.lock();
            displays.layer_queue_mut(layer_id).unwrap().state(0)
        };

        queue_frame(old_layer, 0xA000);
        queue_frame(new_layer, 0xB000);
        let composed = compose_due_layers(&displays, SwapPacing::Immediate);
        assert_eq!(composed, Some(0), "swap_interval 0");
        assert_eq!(state(old_layer), Some(BufferState::Free));
        assert_eq!(state(new_layer), Some(BufferState::Free));
        assert_eq!(*backend.presented.lock().unwrap(), [0xB000]);
        assert!(free_event(&displays, old_layer).is_signaled());

        // With nothing newer to show, the old layer is on screen.
        queue_frame(old_layer, 0xC000);
        assert!(compose_due_layers(&displays, SwapPacing::Immediate).is_some());
        assert_eq!(*backend.presented.lock().unwrap(), [0xB000, 0xC000]);
        assert_eq!(compose_due_layers(&displays, SwapPacing::Immediate), None);
    }

    #[test]
    fn layers_have_their_own_buffer_free_events() {
        use crate::sf::service::{IpcService, ServiceContext};

        let (displays, first) = display_with_layer();
        let second = displays.lock().create_stray_layer();
        let mut driver = super::HosBinderDriver::new(std::sync::Arc::clone(&displays));
        let native_handle = |driver: &mut super::HosBinderDriver, binder_id: i32| {
            let reply = driver.dispatch(&ServiceContext {
                command_id: 2,
                input: &binder_id.to_le_bytes(),
                request: &crate::sf::hipc::HipcMessage::default(),
            });
            assert_eq!(reply.result, 0);
            driver.take_pending_events().pop().expect("event")
        };
        let first_event = native_handle(&mut driver, i32::try_from(first).unwrap());
        let second_event = native_handle(&mut driver, i32::try_from(second).unwrap());
        assert!(first_event.is_signaled() && second_event.is_signaled());
        assert_ne!(first_event, second_event);
        assert_eq!(first_event, free_event(&displays, first));
        // An id without a layer is answered as well.
        assert!(native_handle(&mut driver, -1).is_signaled());

        for layer in [first, second] {
            call_parcel(
                &mut driver,
                layer,
                transaction::CONNECT,
                request(&[0, 2, 1]),
            );
            let prealloc = request(&[0, 0]);
            call_parcel(
                &mut driver,
                layer,
                transaction::SET_PREALLOCATED_BUFFER,
                prealloc,
            );
            call_parcel(
                &mut driver,
                layer,
                transaction::DEQUEUE_BUFFER,
                request(&[]),
            );
        }
        assert!(!first_event.is_signaled() && !second_event.is_signaled());

        // The second layer's buffer comes back; the first still has none.
        call_parcel(
            &mut driver,
            second,
            transaction::QUEUE_BUFFER,
            request(&[0]),
        );
        assert!(second_event.is_signaled());
        assert!(!first_event.is_signaled());

        // Closing a layer does not leave its producer waiting.
        displays.lock().close_layer(first).unwrap();
        assert!(first_event.is_signaled());
    }

    #[test]
    fn late_fence_of_a_torn_down_swapchain_leaves_the_new_one_alone() {
        use crate::services::buffer_queue::{BufferState, NvFence, SlotFence};
        use crate::services::syncpoints::GpuSyncpoints as _;
        use std::sync::Arc;

        let (displays, layer_id) = display_with_layer();
        let syncpoints = Arc::new(crate::services::syncpoints::LocalSyncpoints::default());
        displays.lock().set_gpu(
            Arc::clone(&syncpoints) as _,
            Arc::new(RecordingBackend::default()),
        );
        let driver = super::HosBinderDriver::new(Arc::clone(&displays));
        let buffer_event = free_event(&displays, layer_id);
        let present = |syncpoint: u32| {
            let fence = SlotFence {
                count: 1,
                fences: [NvFence {
                    id: syncpoint,
                    value: 1,
                }; 4],
            };
            let slot = {
                let mut displays = displays.lock();
                let queue = displays.layer_queue_mut(layer_id).unwrap();
                let slot = queue.dequeue().unwrap();
                queue.queue_with_fence(slot, fence).unwrap();
                drop(displays);
                slot
            };
            driver.compose(layer_id);
            slot
        };
        let state = |slot: usize| {
            let mut displays = displays.lock();
            displays.layer_queue_mut(layer_id).unwrap().state(slot)
        };

        let slot = present(3);
        {
            let mut displays = displays.lock();
            displays
                .layer_queue_mut(layer_id)
                .unwrap()
                .free_all_buffers();
        }
        assert_eq!(present(4), slot, "the new swapchain reuses the slot");
        buffer_event.clear();

        syncpoints.increment(3);
        assert_eq!(state(slot), Some(BufferState::Acquired), "still on screen");
        assert!(!buffer_event.is_signaled());

        syncpoints.increment(4);
        assert_eq!(state(slot), Some(BufferState::Free));
        assert!(buffer_event.is_signaled());
    }

    /// A release racing with a failing `DequeueBuffer` must leave the event
    /// signalled, or the producer sleeps although a slot is free.
    #[test]
    fn release_during_a_failing_dequeue_is_not_lost() {
        use crate::services::buffer_queue::{NvFence, SlotFence};
        use crate::services::syncpoints::GpuSyncpoints as _;
        use std::sync::{Arc, Barrier};

        const ROUNDS: u32 = 2000;

        let (displays, layer_id) = display_with_layer();
        let syncpoints = Arc::new(crate::services::syncpoints::LocalSyncpoints::default());
        displays.lock().set_gpu(
            Arc::clone(&syncpoints) as _,
            Arc::new(RecordingBackend::default()),
        );
        let mut driver = super::HosBinderDriver::new(Arc::clone(&displays));
        let buffer_event = free_event(&displays, layer_id);
        call_parcel(
            &mut driver,
            layer_id,
            transaction::CONNECT,
            request(&[0, 2, 1]),
        );
        let prealloc = request(&[0, 0]);
        call_parcel(
            &mut driver,
            layer_id,
            transaction::SET_PREALLOCATED_BUFFER,
            prealloc,
        );

        let start = Barrier::new(2);
        let end = Barrier::new(2);
        std::thread::scope(|s| {
            s.spawn(|| {
                for _ in 0..ROUNDS {
                    start.wait();
                    syncpoints.increment(3);
                    end.wait();
                }
            });
            let mut lost = 0;
            for round in 1..=ROUNDS {
                let fence = SlotFence {
                    count: 1,
                    fences: [NvFence {
                        id: 3,
                        value: round,
                    }; 4],
                };
                let mut locked = displays.lock();
                let queue = locked.layer_queue_mut(layer_id).unwrap();
                if queue.has_free_slot() {
                    queue.dequeue().unwrap();
                }
                queue.queue_with_fence(0, fence).unwrap();
                drop(locked);
                driver.compose(layer_id);
                start.wait();
                call_parcel(
                    &mut driver,
                    layer_id,
                    transaction::DEQUEUE_BUFFER,
                    request(&[]),
                );
                end.wait();
                let free = {
                    let mut displays = displays.lock();
                    displays.layer_queue_mut(layer_id).unwrap().has_free_slot()
                };
                lost += u32::from(free != buffer_event.is_signaled());
            }
            assert_eq!(lost, 0, "of {ROUNDS} rounds");
        });
    }
}
