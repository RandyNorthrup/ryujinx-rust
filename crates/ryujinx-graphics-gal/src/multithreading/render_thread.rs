// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! The render-thread command-stream engine.
//!
//! A backend renderer (e.g. an OpenGL context) is often **thread-affine** -- its
//! handle is `!Send + !Sync`, so it can only be touched from the one thread that
//! created it. The GAL [`Renderer`](crate::traits::Renderer) trait, however, is
//! `Send + Sync`. [`RenderThread`] bridges the two: it spawns a dedicated render
//! thread that *owns* the (possibly `!Send`) renderer `R`, and exposes a
//! `Send + Sync` handle that ships closures to that thread to run against `R`.
//!
//! `RenderThread<R>` is `Send + Sync` **for any `R`** -- `R` itself never appears
//! in the handle (it lives only on the render thread); only a channel of
//! `Send` command closures crosses the boundary. This is the spine of the
//! multithreaded GAL command stream (C# `Ryujinx.Graphics.GAL.Multithreading`),
//! on which the per-resource command proxies are layered.

use std::sync::Mutex;
use std::sync::mpsc::{Sender, channel};
use std::thread::JoinHandle;

/// A command shipped to the render thread: a closure run against the renderer.
type Command<R> = Box<dyn FnOnce(&mut R) + Send>;

/// Owns a dedicated render thread that holds the renderer `R` and executes
/// commands against it in submission order.
///
/// Cloning is not provided; share via `Arc<RenderThread<R>>`.
pub struct RenderThread<R: 'static> {
    /// Command sender (taken on shutdown to close the channel). `Mutex` makes the
    /// otherwise-`!Sync` [`Sender`] usable from `&self` on multiple threads.
    sender: Mutex<Option<Sender<Command<R>>>>,
    /// The render thread's join handle (taken + joined on shutdown).
    handle: Mutex<Option<JoinHandle<()>>>,
}

impl<R: 'static> RenderThread<R> {
    /// Spawn the render thread. `factory` runs **on the render thread** and
    /// constructs the renderer there (so `R` need not be `Send`).
    ///
    /// # Panics
    ///
    /// Panics if the render thread cannot be spawned.
    #[must_use]
    pub fn new<F>(factory: F) -> Self
    where
        F: FnOnce() -> R + Send + 'static,
    {
        let (tx, rx) = channel::<Command<R>>();
        let handle = std::thread::Builder::new()
            .name("gal-render".to_owned())
            .spawn(move || {
                let mut renderer = factory();
                // Run commands until the channel closes (all senders dropped).
                while let Ok(command) = rx.recv() {
                    command(&mut renderer);
                }
            })
            .expect("spawn render thread");
        Self {
            sender: Mutex::new(Some(tx)),
            handle: Mutex::new(Some(handle)),
        }
    }

    /// Spawn the render thread, running fallible `factory` on the thread and
    /// returning its error without panicking if initialization fails.
    ///
    /// # Errors
    ///
    /// Returns the error produced by `factory` if renderer creation fails.
    ///
    /// # Panics
    ///
    /// Panics if the OS refuses to spawn the render thread.
    pub fn try_new<F, E>(factory: F) -> Result<Self, E>
    where
        F: FnOnce() -> Result<R, E> + Send + 'static,
        E: Send + 'static,
    {
        let (tx, rx) = channel::<Command<R>>();
        let (init_tx, init_rx) = channel::<Result<(), E>>();
        let handle = std::thread::Builder::new()
            .name("gal-render".to_owned())
            .spawn(move || match factory() {
                Ok(mut renderer) => {
                    let _ = init_tx.send(Ok(()));
                    while let Ok(command) = rx.recv() {
                        command(&mut renderer);
                    }
                }
                Err(err) => {
                    let _ = init_tx.send(Err(err));
                }
            })
            .expect("spawn render thread");
        match init_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                sender: Mutex::new(Some(tx)),
                handle: Mutex::new(Some(handle)),
            }),
            Ok(Err(err)) => {
                let _ = handle.join();
                Err(err)
            }
            Err(_) => {
                let _ = handle.join();
                unreachable!("render thread exited before sending init status");
            }
        }
    }

    /// Queue `command` to run against the renderer (fire-and-forget, preserving
    /// submission order). A no-op after [`shutdown`](Self::shutdown).
    ///
    /// # Panics
    ///
    /// Panics if the sender lock is poisoned.
    pub fn run<F>(&self, command: F)
    where
        F: FnOnce(&mut R) + Send + 'static,
    {
        // Clone the sender out and release the lock before sending (cloning a
        // `Sender` is a cheap refcount bump).
        let sender = self.sender.lock().expect("sender lock").clone();
        let Some(sender) = sender else { return };
        // Send only fails if the render thread has gone; drop the command then.
        let _ = sender.send(Box::new(command));
    }

    /// Queue `command` and block until the render thread produces its result.
    /// Used by read-back style operations (e.g. `get_buffer_data`).
    ///
    /// # Panics
    ///
    /// Panics if the render thread is shut down / dropped before producing the
    /// result, or if the sender lock is poisoned.
    pub fn invoke<T, F>(&self, command: F) -> T
    where
        F: FnOnce(&mut R) -> T + Send + 'static,
        T: Send + 'static,
    {
        let (result_tx, result_rx) = channel::<T>();
        self.run(move |renderer| {
            // If the receiver is gone the caller stopped waiting; ignore.
            let _ = result_tx.send(command(renderer));
        });
        result_rx
            .recv()
            .expect("render thread dropped before producing a result")
    }

    /// Stop the render thread: close the command channel (so the loop ends after
    /// draining queued commands) and join it. Idempotent.
    ///
    /// # Panics
    ///
    /// Panics if a lock is poisoned (a prior panic on the render thread).
    pub fn shutdown(&self) {
        // Dropping the sender closes the channel; the render thread finishes the
        // queued commands, sees `recv` return `Err`, and exits.
        drop(self.sender.lock().expect("sender lock").take());
        let handle = self.handle.lock().expect("handle lock").take();
        if let Some(handle) = handle {
            if handle.thread().id() != std::thread::current().id() {
                let _ = handle.join();
            }
        }
    }
}

impl<R: 'static> Drop for RenderThread<R> {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::RenderThread;
    use std::rc::Rc;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicI32, Ordering};

    /// A deliberately `!Send` renderer (holds an `Rc`), to prove the engine can
    /// own a thread-affine renderer while staying `Send + Sync` itself.
    struct ThreadAffineRenderer {
        log: Rc<std::cell::RefCell<Vec<i32>>>,
        value: i32,
    }

    #[test]
    fn runs_commands_in_order_on_the_render_thread() {
        let rt = RenderThread::new(|| ThreadAffineRenderer {
            log: Rc::new(std::cell::RefCell::new(Vec::new())),
            value: 0,
        });

        for i in 1..=5 {
            rt.run(move |r| {
                r.value += i;
                r.log.borrow_mut().push(r.value);
            });
        }
        // Read the accumulated state back synchronously.
        let (sum, log) = rt.invoke(|r| (r.value, r.log.borrow().clone()));
        assert_eq!(sum, 15);
        assert_eq!(
            log,
            vec![1, 3, 6, 10, 15],
            "commands ran in submission order"
        );
    }

    #[test]
    fn invoke_returns_values_from_the_render_thread() {
        let rt = RenderThread::new(|| 10i32);
        assert_eq!(rt.invoke(|r| *r * 2), 20);
        rt.run(|r| *r += 5);
        assert_eq!(rt.invoke(|r| *r), 15);
    }

    #[test]
    fn is_send_and_sync_even_for_a_non_send_renderer() {
        fn assert_send_sync<T: Send + Sync>() {}
        // `ThreadAffineRenderer` is `!Send` (it holds an `Rc`), yet the handle is
        // `Send + Sync` -- the key property the GAL `Renderer` bound needs.
        assert_send_sync::<RenderThread<ThreadAffineRenderer>>();
    }

    #[test]
    fn shared_across_threads_via_arc() {
        let rt = Arc::new(RenderThread::new(|| 0i32));
        let counter = Arc::new(AtomicI32::new(0));

        let mut joins = Vec::new();
        for _ in 0..4 {
            let rt = Arc::clone(&rt);
            let counter = Arc::clone(&counter);
            joins.push(std::thread::spawn(move || {
                for _ in 0..25 {
                    rt.run(|r| *r += 1);
                }
                counter.fetch_add(rt.invoke(|r| *r), Ordering::AcqRel);
            }));
        }
        for j in joins {
            j.join().unwrap();
        }
        // All 100 increments ran on the single render thread.
        assert_eq!(rt.invoke(|r| *r), 100);
    }

    #[test]
    fn shutdown_is_idempotent_and_drains_queued_commands() {
        let observed = Arc::new(AtomicI32::new(0));
        let seen = Arc::clone(&observed);
        let rt = RenderThread::new(|| 0i32);
        for _ in 0..10 {
            rt.run(|r| *r += 1);
        }
        rt.run(move |r| seen.store(*r, Ordering::Release));
        rt.shutdown();
        rt.shutdown(); // idempotent
        assert_eq!(
            observed.load(Ordering::Acquire),
            10,
            "queued commands drained before exit"
        );
    }
}
