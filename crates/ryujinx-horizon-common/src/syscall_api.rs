// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Syscall API trait.
//!
//! Defines the interface for Horizon OS system calls. The emulated
//! kernel implements this trait to provide syscall functionality.
//!
//! Corresponds to C# `Ryujinx.Horizon.Common.ISyscallApi`.

use crate::Result;
use crate::external_event::ExternalEvent;

/// Horizon OS syscall interface.
///
/// Each method corresponds to an HOS kernel system call. Implementations
/// provide the emulated behavior for the guest OS.
#[allow(clippy::too_many_arguments)]
pub trait SyscallApi: Send + Sync {
    /// Set the heap size for the current process.
    fn set_heap_size(&self, size: u64) -> (Result, u64);

    /// Put the current thread to sleep for the given timeout (nanoseconds).
    fn sleep_thread(&self, timeout: i64);

    /// Close a kernel handle.
    fn close_handle(&self, handle: i32) -> Result;

    /// Wait for any of the given handles to be signaled.
    ///
    /// Returns the result code and the index of the signaled handle.
    fn wait_synchronization(&self, handles: &[i32], timeout: i64) -> (Result, i32);

    /// Cancel a pending synchronization wait.
    fn cancel_synchronization(&self, handle: i32) -> Result;

    /// Get the process ID for a handle.
    fn get_process_id(&self, handle: i32) -> (Result, u64);

    /// Connect to a named port.
    fn connect_to_named_port(&self, name: &str) -> (Result, i32);

    /// Send a synchronous IPC request.
    fn send_sync_request(&self, handle: i32) -> Result;

    /// Create a new session pair.
    fn create_session(&self, is_light: bool, name: &str) -> (Result, i32, i32);

    /// Accept a session from a port.
    fn accept_session(&self, port_handle: i32) -> (Result, i32);

    /// Reply to and receive from IPC handles.
    fn reply_and_receive(
        &self,
        handles: &[i32],
        reply_target_handle: i32,
        timeout: i64,
    ) -> (Result, i32);

    /// Create an event pair (writable handle, readable handle).
    fn create_event(&self) -> (Result, i32, i32);

    /// Signal an event.
    fn signal_event(&self, handle: i32) -> Result;

    /// Clear an event.
    fn clear_event(&self, handle: i32) -> Result;

    /// Reset a signal.
    fn reset_signal(&self, handle: i32) -> Result;

    /// Create a port pair.
    fn create_port(&self, max_sessions: i32, is_light: bool, name: &str) -> (Result, i32, i32);

    /// Manage (register/unregister) a named port.
    fn manage_named_port(&self, name: &str, max_sessions: i32) -> (Result, i32);

    /// Connect to a port handle.
    fn connect_to_port(&self, client_port_handle: i32) -> (Result, i32);

    /// Get an external event for a handle.
    fn get_external_event(&self, handle: i32) -> Option<Box<dyn ExternalEvent>>;

    /// Get the transfer memory address for a handle.
    fn get_transfer_memory_address(&self, handle: i32) -> u64;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    #[test]
    fn trait_is_object_safe() {
        fn _accepts(_api: &dyn SyscallApi) {}
    }

    /// Minimal mock that verifies all 21 trait methods can be called.
    struct MockSyscall {
        signaled: AtomicBool,
    }

    impl MockSyscall {
        fn new() -> Self {
            Self {
                signaled: AtomicBool::new(false),
            }
        }
    }

    struct MockExternalEvent;
    impl ExternalEvent for MockExternalEvent {
        fn signal(&self) {}
        fn clear(&self) {}
    }

    impl SyscallApi for MockSyscall {
        fn set_heap_size(&self, _size: u64) -> (Result, u64) {
            (Result::SUCCESS, 0x1000)
        }
        fn sleep_thread(&self, _timeout: i64) {}
        fn close_handle(&self, _handle: i32) -> Result {
            Result::SUCCESS
        }
        fn wait_synchronization(&self, _handles: &[i32], _timeout: i64) -> (Result, i32) {
            (Result::SUCCESS, 0)
        }
        fn cancel_synchronization(&self, _handle: i32) -> Result {
            Result::SUCCESS
        }
        fn get_process_id(&self, _handle: i32) -> (Result, u64) {
            (Result::SUCCESS, 42)
        }
        fn connect_to_named_port(&self, _name: &str) -> (Result, i32) {
            (Result::SUCCESS, 1)
        }
        fn send_sync_request(&self, _handle: i32) -> Result {
            Result::SUCCESS
        }
        fn create_session(&self, _is_light: bool, _name: &str) -> (Result, i32, i32) {
            (Result::SUCCESS, 1, 2)
        }
        fn accept_session(&self, _port_handle: i32) -> (Result, i32) {
            (Result::SUCCESS, 3)
        }
        fn reply_and_receive(
            &self,
            _handles: &[i32],
            _reply_target_handle: i32,
            _timeout: i64,
        ) -> (Result, i32) {
            (Result::SUCCESS, 0)
        }
        fn create_event(&self) -> (Result, i32, i32) {
            (Result::SUCCESS, 4, 5)
        }
        fn signal_event(&self, _handle: i32) -> Result {
            self.signaled.store(true, Ordering::Release);
            Result::SUCCESS
        }
        fn clear_event(&self, _handle: i32) -> Result {
            self.signaled.store(false, Ordering::Release);
            Result::SUCCESS
        }
        fn reset_signal(&self, _handle: i32) -> Result {
            Result::SUCCESS
        }
        fn create_port(
            &self,
            _max_sessions: i32,
            _is_light: bool,
            _name: &str,
        ) -> (Result, i32, i32) {
            (Result::SUCCESS, 6, 7)
        }
        fn manage_named_port(&self, _name: &str, _max_sessions: i32) -> (Result, i32) {
            (Result::SUCCESS, 8)
        }
        fn connect_to_port(&self, _client_port_handle: i32) -> (Result, i32) {
            (Result::SUCCESS, 9)
        }
        fn get_external_event(&self, _handle: i32) -> Option<Box<dyn ExternalEvent>> {
            Some(Box::new(MockExternalEvent))
        }
        fn get_transfer_memory_address(&self, _handle: i32) -> u64 {
            0x8000_0000
        }
    }

    #[test]
    fn mock_exercises_all_methods() {
        let api = MockSyscall::new();

        let (res, addr) = api.set_heap_size(0x1000);
        assert!(res.is_success());
        assert_eq!(addr, 0x1000);

        api.sleep_thread(100);

        assert!(api.close_handle(1).is_success());

        let (res, idx) = api.wait_synchronization(&[1, 2], 1000);
        assert!(res.is_success());
        assert_eq!(idx, 0);

        assert!(api.cancel_synchronization(1).is_success());

        let (res, pid) = api.get_process_id(1);
        assert!(res.is_success());
        assert_eq!(pid, 42);

        let (res, handle) = api.connect_to_named_port("sm:");
        assert!(res.is_success());
        assert_eq!(handle, 1);

        assert!(api.send_sync_request(1).is_success());

        let (res, server, client) = api.create_session(false, "test");
        assert!(res.is_success());
        assert_eq!((server, client), (1, 2));

        let (res, accepted) = api.accept_session(1);
        assert!(res.is_success());
        assert_eq!(accepted, 3);

        let (res, idx) = api.reply_and_receive(&[1], 0, -1);
        assert!(res.is_success());
        assert_eq!(idx, 0);

        let (res, writable, readable) = api.create_event();
        assert!(res.is_success());
        assert_eq!((writable, readable), (4, 5));

        assert!(api.signal_event(4).is_success());
        assert!(api.signaled.load(Ordering::Acquire));
        assert!(api.clear_event(4).is_success());
        assert!(!api.signaled.load(Ordering::Acquire));

        assert!(api.reset_signal(1).is_success());

        let (res, server, client) = api.create_port(8, false, "test");
        assert!(res.is_success());
        assert_eq!((server, client), (6, 7));

        let (res, managed) = api.manage_named_port("sm:", 8);
        assert!(res.is_success());
        assert_eq!(managed, 8);

        let (res, connected) = api.connect_to_port(6);
        assert!(res.is_success());
        assert_eq!(connected, 9);

        let ext = api.get_external_event(1);
        assert!(ext.is_some());

        assert_eq!(api.get_transfer_memory_address(1), 0x8000_0000);
    }

    #[test]
    fn mock_usable_as_dyn() {
        let api: Box<dyn SyscallApi> = Box::new(MockSyscall::new());
        let (r, _) = api.set_heap_size(0);
        assert!(r.is_success());
    }
}
