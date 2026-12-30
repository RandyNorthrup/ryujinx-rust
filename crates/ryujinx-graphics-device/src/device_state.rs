// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Generic register file backed by a zero-initialized raw byte store.
//!
//! Mirrors C# `DeviceState<TState>` -- the guest-visible register file is a
//! flat array of 32-bit registers (C# backs it with `int[]`). The typed
//! `repr(C)` struct `T` is used purely as a *layout marker*: field byte
//! offsets (via [`std::mem::offset_of!`]) name individual registers, and
//! `size_of::<T>()` sizes the file.
//!
//! The struct value of `T` is never materialized at rest. This is essential
//! for soundness: guest code may write an arbitrary 32-bit pattern into any
//! register, and `T` may contain Rust `enum` fields whose set of valid
//! discriminants does not cover every bit pattern (and may not even include
//! zero -- e.g. `PrimitiveTypeOverride` starts at `1`). Holding such a `T`
//! by value -- including zero-initializing it -- would be undefined behavior.
//! Backing the file with [`MaybeUninit<T>`] lets it legally hold any bit
//! pattern while preserving `T`'s size and alignment, exactly mirroring the
//! semantics of the C# `int[]` storage. Typed reads of individual register
//! fields go through [`DeviceState::field`], which is gated by the
//! [`RegisterField`] marker so that only field types with no invalid bit
//! pattern can be read by value.

use std::collections::HashMap;
use std::mem::MaybeUninit;

/// Callback pair for a single register or field.
///
/// When a register is read, its `read` callback (if any) is invoked and
/// the return value is used instead of the raw backing value. When a
/// register is written, the raw value is stored first, then `write` is
/// invoked with the new value.
#[derive(Clone)]
pub struct RwCallback {
    /// Called after a register write. Receives the new value.
    pub write: Option<fn(i32)>,
    /// Called on register read. Return value overrides the raw read.
    pub read: Option<fn() -> i32>,
}

impl RwCallback {
    /// Create a callback with only a write hook.
    #[must_use]
    pub fn write_only(write: fn(i32)) -> Self {
        Self {
            write: Some(write),
            read: None,
        }
    }

    /// Create a callback with only a read hook.
    #[must_use]
    pub fn read_only(read: fn() -> i32) -> Self {
        Self {
            write: None,
            read: Some(read),
        }
    }

    /// Create a callback with both read and write hooks.
    #[must_use]
    pub fn new(write: fn(i32), read: fn() -> i32) -> Self {
        Self {
            write: Some(write),
            read: Some(read),
        }
    }
}

/// Marker for field types that are valid for *every* bit pattern.
///
/// A value of a `RegisterField` type can be safely produced from any
/// sequence of `size_of::<Self>()` bytes -- including the all-zero pattern
/// the register file is initialized with, and any pattern the guest may
/// write. This holds for the integer primitives and IEEE floats, and for
/// `repr(C)`/`repr(transparent)` aggregates composed solely of such types.
///
/// # Safety
///
/// Implementors must have no invalid bit patterns. It is undefined behavior
/// to implement this trait for `bool`, `char`, references, or any `enum`
/// with named discriminants (such types have bit patterns that are not
/// valid values).
pub unsafe trait RegisterField: Copy {}

macro_rules! impl_register_field {
    ($($t:ty),* $(,)?) => {
        $(
            // SAFETY: every bit pattern of this primitive is a valid value.
            unsafe impl RegisterField for $t {}
        )*
    };
}

impl_register_field!(
    u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize, f32, f64
);

// SAFETY: an array is a plain repetition of its element type with no padding
// of its own, so if every bit pattern is a valid `T`, every bit pattern of
// `size_of::<[T; N]>()` bytes is a valid `[T; N]`.
unsafe impl<T: RegisterField, const N: usize> RegisterField for [T; N] {}

/// Generic device register file.
///
/// Exposes a `repr(C)` struct `T`'s layout as an array of 32-bit registers.
/// Consumers register callbacks by int-aligned offset index, read/write raw
/// registers by byte offset, and read typed register fields via
/// [`DeviceState::field`].
///
/// # Type requirements
///
/// `T` must be `repr(C)` (for predictable, stable field offsets) and at
/// least `i32`-aligned (validated by the constructor). `T` need not be
/// `Default`: the register file is always zero-initialized at the byte
/// level, never via `T`'s `Default` impl.
pub struct DeviceState<T> {
    /// Raw register storage. Holds arbitrary guest-written bit patterns and
    /// is never interpreted as a `T` value by reference; typed access goes
    /// through [`DeviceState::field`]/[`DeviceState::get_ref`].
    state: MaybeUninit<T>,
    /// Read callbacks indexed by int-aligned register index.
    read_callbacks: Vec<Option<fn() -> i32>>,
    /// Write callbacks indexed by int-aligned register index.
    write_callbacks: Vec<Option<fn(i32)>>,
    /// Fast flags avoiding 28 KiB callback-array cache probes when unused.
    has_read_callbacks: bool,
    has_write_callbacks: bool,
    /// Number of 32-bit register slots.
    size: usize,
}

impl<T> Default for DeviceState<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> DeviceState<T> {
    /// Create a new register file, zero-initialized at the byte level.
    ///
    /// # Panics
    ///
    /// Panics if the state struct `T` is not at least `i32`-aligned, which is
    /// required for the int-aligned register indexing scheme.
    #[must_use]
    pub fn new() -> Self {
        let size = std::mem::size_of::<T>().div_ceil(4);
        assert!(
            std::mem::align_of::<T>() >= std::mem::align_of::<i32>(),
            "State struct must be at least i32-aligned"
        );
        Self {
            // The C# backing is a zeroed `int[]`; mirror that exactly. Using
            // `MaybeUninit::zeroed` (not `T::default`) keeps this sound even
            // when `T` has enum fields with no valid zero discriminant.
            state: MaybeUninit::zeroed(),
            read_callbacks: vec![None; size],
            write_callbacks: vec![None; size],
            has_read_callbacks: false,
            has_write_callbacks: false,
            size,
        }
    }

    /// Create a register file with callbacks keyed by int-aligned offset.
    ///
    /// The `HashMap` key is the byte offset of the field divided by 4
    /// (the int-aligned register index).
    #[must_use]
    pub fn with_callbacks(callbacks: HashMap<usize, RwCallback>) -> Self {
        let mut s = Self::new();
        for (idx, cb) in callbacks {
            if idx < s.size {
                if cb.read.is_some() {
                    s.has_read_callbacks = true;
                }
                if cb.write.is_some() {
                    s.has_write_callbacks = true;
                }
                s.read_callbacks[idx] = cb.read;
                s.write_callbacks[idx] = cb.write;
            }
        }
        s
    }

    /// Register a callback for a specific field byte offset.
    ///
    /// `byte_offset` is the byte offset of the field within the state struct.
    /// It will be divided by 4 to get the register index.
    // Takes ownership of `cb`: the boxed callbacks are moved into the register
    // file (or dropped when the offset is out of range).
    #[allow(clippy::needless_pass_by_value)]
    pub fn register_callback(&mut self, byte_offset: usize, cb: RwCallback) {
        let RwCallback { read, write } = cb;
        let idx = byte_offset / 4;
        if idx < self.size {
            if read.is_some() {
                self.has_read_callbacks = true;
            }
            if write.is_some() {
                self.has_write_callbacks = true;
            }
            self.read_callbacks[idx] = read;
            self.write_callbacks[idx] = write;
        }
    }

    /// Number of 32-bit register slots in this state.
    #[must_use]
    pub const fn register_count(&self) -> usize {
        self.size
    }

    /// Direct mutable pointer to the backing array of 32-bit registers.
    ///
    /// Valid for [`register_count`](Self::register_count) `i32` elements while
    /// `self` is exclusively borrowed and unmoved. Writing through this pointer
    /// bypasses write callbacks; the caller must only use it when no write
    /// callbacks are registered.
    #[inline]
    #[must_use]
    pub const fn as_mut_ptr(&mut self) -> *mut i32 {
        debug_assert!(
            !self.has_write_callbacks,
            "direct register pointer bypasses registered write callbacks"
        );
        self.state.as_mut_ptr().cast::<i32>()
    }

    /// Read register at the given byte offset.
    ///
    /// If a read callback is registered, it is invoked and its return
    /// value is returned. Otherwise, the raw value from the backing
    /// state is returned.
    #[inline]
    #[must_use]
    pub fn read(&self, offset: i32) -> i32 {
        let idx = offset as usize / 4;
        if idx >= self.size {
            return 0;
        }
        if self.has_read_callbacks {
            if let Some(cb) = self.read_callbacks[idx] {
                return cb();
            }
        }
        // SAFETY: idx < self.size, so the i32 slot at `idx` lies fully within
        // the `size_of::<T>()`-byte allocation. `i32` is valid for every bit
        // pattern, and the storage is always initialized (zeroed in `new`,
        // overwritten only with concrete values).
        unsafe {
            let ptr = self.state.as_ptr().cast::<i32>();
            std::ptr::read(ptr.add(idx))
        }
    }

    /// Write `data` to register at the given byte offset.
    ///
    /// The raw value is stored first, then the write callback (if any)
    /// is invoked with the new value.
    #[inline]
    pub fn write(&mut self, offset: i32, data: i32) {
        let idx = offset as usize / 4;
        if idx >= self.size {
            return;
        }
        // SAFETY: idx < self.size, so the i32 slot at `idx` lies fully within
        // the allocation and is correctly aligned for `i32`.
        unsafe {
            let ptr = self.state.as_mut_ptr().cast::<i32>();
            std::ptr::write(ptr.add(idx), data);
        }
        if self.has_write_callbacks {
            if let Some(cb) = self.write_callbacks[idx] {
                cb(data);
            }
        }
    }

    /// Write `data` to register, returning whether the value changed.
    #[inline]
    pub fn write_with_redundancy_check(&mut self, offset: i32, data: i32) -> bool {
        let idx = offset as usize / 4;
        if idx >= self.size {
            return false;
        }
        // SAFETY: idx < self.size, so the i32 slot at `idx` lies fully within
        // the allocation and is correctly aligned for `i32`.
        let changed = unsafe {
            let ptr = self.state.as_mut_ptr().cast::<i32>();
            let old = std::ptr::read(ptr.add(idx));
            std::ptr::write(ptr.add(idx), data);
            old != data
        };
        if self.has_write_callbacks {
            if let Some(cb) = self.write_callbacks[idx] {
                cb(data);
            }
        }
        changed
    }

    /// Read a typed register field of type `U` at the given byte offset.
    ///
    /// Returns a copy of the field. Because `U: RegisterField`, every bit
    /// pattern (including the zero-initialized state and any value the guest
    /// has written) is a valid `U`, so this is always sound.
    ///
    /// This is the typed analogue of [`DeviceState::read`]; it does not
    /// invoke read callbacks (it reads the raw backing field directly,
    /// matching C# field access on `DeviceState.State`).
    ///
    /// # Panics
    ///
    /// Panics if `byte_offset + size_of::<U>()` exceeds the state size.
    #[inline]
    #[must_use]
    pub fn field<U: RegisterField>(&self, byte_offset: usize) -> U {
        let state_size = std::mem::size_of::<T>();
        assert!(
            byte_offset + std::mem::size_of::<U>() <= state_size,
            "field: offset {byte_offset} + size {} exceeds state size {state_size}",
            std::mem::size_of::<U>()
        );
        // SAFETY: bounds checked above; `U: RegisterField` guarantees every
        // bit pattern is a valid `U`. `read_unaligned` tolerates any
        // alignment, so no alignment precondition is required.
        unsafe {
            let base = self.state.as_ptr().cast::<u8>();
            std::ptr::read_unaligned(base.add(byte_offset).cast::<U>())
        }
    }

    /// Get a mutable reference to a typed register field of type `U`.
    ///
    /// Writing through the returned reference mutates the raw register bytes
    /// directly and does *not* invoke write callbacks, mirroring direct field
    /// assignment on the C# `DeviceState.State` struct. Sound because
    /// `U: RegisterField` has no invalid bit patterns.
    ///
    /// # Panics
    ///
    /// Panics if `byte_offset + size_of::<U>()` exceeds the state size, or if
    /// the offset is not correctly aligned for `U`.
    #[inline]
    pub fn field_mut<U: RegisterField>(&mut self, byte_offset: usize) -> &mut U {
        let state_size = std::mem::size_of::<T>();
        assert!(
            byte_offset + std::mem::size_of::<U>() <= state_size,
            "field_mut: offset {byte_offset} + size {} exceeds state size {state_size}",
            std::mem::size_of::<U>()
        );
        let base = self.state.as_mut_ptr().cast::<u8>();
        // Field offsets within a `repr(C)` `T` are naturally aligned for the
        // field type; assert it to uphold the reference-alignment invariant.
        assert!(
            (base as usize).wrapping_add(byte_offset) % std::mem::align_of::<U>() == 0,
            "field_mut: offset {byte_offset} is misaligned for the field type"
        );
        // SAFETY: bounds and alignment checked above; `U: RegisterField` is
        // valid for all bit patterns, so the (initialized, zeroed) bytes are a
        // valid `U`. The borrow of `self` is exclusive for the reference's
        // lifetime.
        unsafe { &mut *base.add(byte_offset).cast::<U>() }
    }

    /// Get a typed reference into the state at the given byte offset.
    ///
    /// # Panics
    ///
    /// Panics if `offset + size_of::<U>()` exceeds the state size.
    ///
    /// # Safety
    ///
    /// The caller must ensure the offset is correctly aligned for `U`
    /// and that the bytes at that offset are a valid `U`.
    #[must_use]
    pub unsafe fn get_ref<U>(&self, byte_offset: usize) -> &U {
        let state_size = std::mem::size_of::<T>();
        assert!(
            byte_offset + std::mem::size_of::<U>() <= state_size,
            "get_ref: offset {byte_offset} + size {} exceeds state size {state_size}",
            std::mem::size_of::<U>()
        );
        // SAFETY: bounds checked above, caller guarantees alignment + validity.
        let base = self.state.as_ptr().cast::<u8>();
        unsafe { &*base.add(byte_offset).cast::<U>() }
    }

    /// Get a mutable typed reference into the state at the given byte offset.
    ///
    /// # Panics
    ///
    /// Panics if `offset + size_of::<U>()` exceeds the state size.
    ///
    /// # Safety
    ///
    /// The caller must ensure the offset is correctly aligned for `U`
    /// and that the bytes at that offset are a valid `U`.
    #[must_use]
    pub unsafe fn get_ref_mut<U>(&mut self, byte_offset: usize) -> &mut U {
        let state_size = std::mem::size_of::<T>();
        assert!(
            byte_offset + std::mem::size_of::<U>() <= state_size,
            "get_ref_mut: offset {byte_offset} + size {} exceeds state size {state_size}",
            std::mem::size_of::<U>()
        );
        // SAFETY: bounds checked above, caller guarantees alignment + validity.
        let base = self.state.as_mut_ptr().cast::<u8>();
        unsafe { &mut *base.add(byte_offset).cast::<U>() }
    }
}

/// Safe typed views of the whole register file.
///
/// Available only when `T: RegisterField`, i.e. when `T` (as a whole struct)
/// has no invalid bit patterns -- every field is itself a [`RegisterField`].
/// For such `T`, a `&T`/`&mut T` over the zero-initialized, guest-writable
/// backing store is always a valid reference, so these accessors are sound and
/// safe. State structs containing Rust `enum`/`bool`/`char` fields must NOT
/// implement `RegisterField` and therefore do not get these accessors;
/// their registers are accessed by offset via [`DeviceState::field`].
impl<T: RegisterField> DeviceState<T> {
    /// A shared typed view of the register file.
    #[must_use]
    pub const fn state(&self) -> &T {
        // SAFETY: `T: RegisterField` => every bit pattern is a valid `T`, and
        // the backing store is always initialized (zeroed in `new`).
        unsafe { &*self.state.as_ptr() }
    }

    /// A mutable typed view of the register file.
    ///
    /// Writes through the returned reference mutate the raw register bytes
    /// directly and do not invoke write callbacks (matching direct field
    /// assignment on the C# `DeviceState.State` struct).
    pub const fn state_mut(&mut self) -> &mut T {
        // SAFETY: `T: RegisterField` => every bit pattern is a valid `T`, and
        // the backing store is always initialized (zeroed in `new`).
        unsafe { &mut *self.state.as_mut_ptr() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[repr(C)]
    #[derive(Clone, Copy)]
    #[allow(clippy::struct_field_names)]
    struct TestRegs {
        reg_a: i32,
        reg_b: i32,
        reg_c: i32,
        reg_d: i32,
    }

    #[test]
    fn new_device_state_zeroed() {
        let ds = DeviceState::<TestRegs>::new();
        assert_eq!(ds.register_count(), 4);
        assert_eq!(ds.read(0), 0);
        assert_eq!(ds.read(4), 0);
        assert_eq!(ds.read(8), 0);
        assert_eq!(ds.read(12), 0);
    }

    #[test]
    fn write_then_read() {
        let mut ds = DeviceState::<TestRegs>::new();
        ds.write(0, 0x1234);
        ds.write(4, 0x5678);
        assert_eq!(ds.read(0), 0x1234);
        assert_eq!(ds.read(4), 0x5678);
        assert_eq!(
            ds.field::<i32>(std::mem::offset_of!(TestRegs, reg_a)),
            0x1234
        );
        assert_eq!(
            ds.field::<i32>(std::mem::offset_of!(TestRegs, reg_b)),
            0x5678
        );
    }

    #[test]
    fn out_of_bounds_read_returns_zero() {
        let ds = DeviceState::<TestRegs>::new();
        assert_eq!(ds.read(16), 0);
        assert_eq!(ds.read(100), 0);
    }

    #[test]
    fn out_of_bounds_write_ignored() {
        let mut ds = DeviceState::<TestRegs>::new();
        ds.write(16, 42);
        ds.write(100, 99);
        // Should not panic or corrupt.
    }

    #[test]
    fn redundancy_check_detects_change() {
        let mut ds = DeviceState::<TestRegs>::new();
        assert!(ds.write_with_redundancy_check(0, 42));
        assert!(!ds.write_with_redundancy_check(0, 42));
        assert!(ds.write_with_redundancy_check(0, 99));
    }

    #[test]
    fn field_typed_read() {
        let mut ds = DeviceState::<TestRegs>::new();
        ds.write(8, 0xABCD);
        assert_eq!(
            ds.field::<i32>(std::mem::offset_of!(TestRegs, reg_c)),
            0xABCD
        );
    }

    #[test]
    fn field_mut_typed_write() {
        let mut ds = DeviceState::<TestRegs>::new();
        *ds.field_mut::<i32>(std::mem::offset_of!(TestRegs, reg_c)) = 0xDEAD;
        assert_eq!(ds.read(8), 0xDEAD);
    }

    #[test]
    fn get_ref_typed() {
        let mut ds = DeviceState::<TestRegs>::new();
        ds.write(8, 0xABCD);
        // SAFETY: offset 8 is i32-aligned within `TestRegs`, and `i32` is
        // valid for all bit patterns.
        unsafe {
            let val: &i32 = ds.get_ref(8);
            assert_eq!(*val, 0xABCD);
        }
    }

    #[test]
    fn callback_registration_by_offset() {
        use std::sync::atomic::{AtomicI32, Ordering};

        static LAST_WRITE: AtomicI32 = AtomicI32::new(0);

        fn on_write(val: i32) {
            LAST_WRITE.store(val, Ordering::Relaxed);
        }

        let mut ds = DeviceState::<TestRegs>::new();
        ds.register_callback(4, RwCallback::write_only(on_write));
        ds.write(4, 0x42);
        assert_eq!(LAST_WRITE.load(Ordering::Relaxed), 0x42);
    }

    #[test]
    fn as_mut_ptr_reads_and_writes_registers() {
        let mut ds = DeviceState::<TestRegs>::new();
        let ptr = ds.as_mut_ptr();
        // SAFETY: `TestRegs` has 4 i32 slots and `ptr` is valid for all 4.
        unsafe {
            ptr.add(0).write(0x1111_2222);
            ptr.add(3).write(-7);
        }
        assert_eq!(ds.read(0), 0x1111_2222);
        assert_eq!(ds.read(12), -7);
    }
}
