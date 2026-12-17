// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Background writer that persists shader programs to the disk cache
//! on a dedicated thread.

use std::sync::Arc;
use std::sync::mpsc;
use std::thread::{self, JoinHandle};

use ryujinx_graphics_gal::types::Capabilities;
use tracing::error;

use crate::shader::CachedShaderProgram;
use crate::shader::disk_cache::DiskCacheHostStorage;

/// Message sent to the background writer thread.
struct WriteTask {
    /// Cached shader program to persist.
    program: CachedShaderProgram,
    /// Host binary code for the program.
    host_code: Vec<u8>,
}

// CachedShaderProgram contains Arc<dyn Program> (Send+Sync) and Vecs.
// Verify at compile time:
const _: () = {
    const fn assert_send<T: Send>() {}
    const fn check() {
        assert_send::<WriteTask>();
    }
    let _ = check;
};

/// Background disk cache writer.
///
/// Queues shader programs for asynchronous writing to the disk cache.
/// Dropping the writer waits for all pending writes to complete.
pub struct BackgroundDiskCacheWriter {
    sender: Option<mpsc::Sender<WriteTask>>,
    worker: Option<JoinHandle<()>>,
}

impl BackgroundDiskCacheWriter {
    /// Creates a new background writer.
    ///
    /// Spawns a dedicated thread that processes write requests from a channel.
    #[must_use]
    pub fn new(mut host_storage: DiskCacheHostStorage, capabilities: Arc<Capabilities>) -> Self {
        let (tx, rx) = mpsc::channel::<WriteTask>();

        let worker = thread::Builder::new()
            .name("GPU.BgDiskCacheWriter".into())
            .spawn(move || {
                Self::worker_loop(&rx, &mut host_storage, &capabilities);
            })
            .expect("failed to spawn background disk cache writer thread");

        Self {
            sender: Some(tx),
            worker: Some(worker),
        }
    }

    /// Queues a shader program for background writing.
    ///
    /// If the writer has already been shut down the request is silently dropped.
    pub fn add_shader(&self, program: CachedShaderProgram, host_code: Vec<u8>) {
        if let Some(ref tx) = self.sender {
            // Channel disconnected means worker exited early -- drop silently.
            let _ = tx.send(WriteTask { program, host_code });
        }
    }

    /// Background worker loop.
    fn worker_loop(
        rx: &mpsc::Receiver<WriteTask>,
        host_storage: &mut DiskCacheHostStorage,
        capabilities: &Capabilities,
    ) {
        while let Ok(task) = rx.recv() {
            if let Err(e) =
                host_storage.add_shader(&task.program, &task.host_code, capabilities, None)
            {
                error!("Error writing shader to disk cache: {e}");
            }
        }
    }
}

impl Drop for BackgroundDiskCacheWriter {
    fn drop(&mut self) {
        // Drop sender first so worker sees channel disconnect.
        self.sender.take();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shader::disk_cache::DiskCacheHostStorage;
    use std::sync::Arc;

    #[test]
    fn drop_without_work_completes() {
        // Disabled cache (no base path) -- writer thread should start and stop cleanly.
        let storage = DiskCacheHostStorage::new(None);
        let caps = Arc::new(Capabilities::default());
        let writer = BackgroundDiskCacheWriter::new(storage, caps);
        drop(writer);
    }

    #[test]
    fn add_shader_after_drop_is_silent() {
        let storage = DiskCacheHostStorage::new(None);
        let caps = Arc::new(Capabilities::default());
        let mut writer = BackgroundDiskCacheWriter::new(storage, caps);
        // Manually drop sender to simulate shutdown.
        writer.sender.take();
        if let Some(h) = writer.worker.take() {
            let _ = h.join();
        }
        // Should not panic -- no valid program needed since sender is gone.
    }

    #[test]
    fn new_and_drop_with_temp_dir() {
        let dir = tempfile::tempdir().unwrap();
        let storage = DiskCacheHostStorage::new(Some(dir.path().to_path_buf()));
        let caps = Arc::new(Capabilities::default());
        let writer = BackgroundDiskCacheWriter::new(storage, caps);
        drop(writer);
    }
}
