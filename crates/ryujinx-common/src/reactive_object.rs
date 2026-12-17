// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Randy Northrup

//! Observable value that fires events on change.
//!
//! Corresponds to C# `Ryujinx.Common.ReactiveObject`.

use parking_lot::RwLock;
use std::sync::Arc;

/// Event data for a reactive value change.
#[derive(Debug, Clone)]
pub struct ReactiveEvent<T> {
    /// Previous value.
    pub old_value: T,
    /// New value.
    pub new_value: T,
}

type Listener<T> = Arc<dyn Fn(&ReactiveEvent<T>) + Send + Sync>;

/// A thread-safe observable value.
///
/// When the inner value changes, all registered listeners are called.
pub struct ReactiveObject<T: Clone + PartialEq + Send + Sync + 'static> {
    value: RwLock<T>,
    listeners: RwLock<Vec<Listener<T>>>,
    initialized: RwLock<bool>,
}

impl<T: Clone + PartialEq + Send + Sync + 'static> ReactiveObject<T> {
    /// Create a new reactive object with the given initial value.
    #[must_use]
    pub fn new(value: T) -> Self {
        Self {
            value: RwLock::new(value),
            listeners: RwLock::new(Vec::new()),
            initialized: RwLock::new(false),
        }
    }

    /// Get a clone of the current value.
    #[must_use]
    pub fn get(&self) -> T {
        self.value.read().clone()
    }

    /// Set the value. Fires listeners if the value changed or this is the
    /// first write.
    pub fn set(&self, new_value: T) {
        let event = {
            let mut val = self.value.write();
            let mut init = self.initialized.write();
            let old = val.clone();
            let changed = !*init || old != new_value;
            *val = new_value.clone();
            drop(val);
            *init = true;
            drop(init);
            if changed {
                Some(ReactiveEvent {
                    old_value: old,
                    new_value,
                })
            } else {
                None
            }
        };

        if let Some(event) = event {
            let listeners = self.listeners.read();
            for listener in listeners.iter() {
                listener(&event);
            }
        }
    }

    /// Register a listener that is called on value changes.
    pub fn subscribe<F: Fn(&ReactiveEvent<T>) + Send + Sync + 'static>(&self, f: F) {
        let mut listeners = self.listeners.write();
        listeners.push(Arc::new(f));
    }
}

impl<T: Clone + PartialEq + Send + Sync + Default + 'static> Default for ReactiveObject<T> {
    fn default() -> Self {
        Self::new(T::default())
    }
}

impl<T: Clone + PartialEq + Send + Sync + std::fmt::Debug + 'static> std::fmt::Debug
    for ReactiveObject<T>
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReactiveObject")
            .field("value", &self.get())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn get_and_set() {
        let obj = ReactiveObject::new(42);
        assert_eq!(obj.get(), 42);
        obj.set(99);
        assert_eq!(obj.get(), 99);
    }

    #[test]
    fn fires_on_change() {
        let count = Arc::new(AtomicUsize::new(0));
        let c = Arc::clone(&count);

        let obj = ReactiveObject::new(0);
        obj.subscribe(move |_| {
            c.fetch_add(1, Ordering::Relaxed);
        });

        obj.set(1);
        obj.set(2);
        assert_eq!(count.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn no_fire_on_same_value() {
        let count = Arc::new(AtomicUsize::new(0));
        let c = Arc::clone(&count);

        let obj = ReactiveObject::new(5);
        // First set initializes
        obj.set(5);
        let init_count = count.load(Ordering::Relaxed);

        obj.subscribe(move |_| {
            c.fetch_add(1, Ordering::Relaxed);
        });

        obj.set(5); // same value, should not fire
        assert_eq!(count.load(Ordering::Relaxed), init_count);
    }

    #[test]
    fn event_contains_old_new() {
        let captured = Arc::new(RwLock::new(None));
        let c = Arc::clone(&captured);

        let obj = ReactiveObject::new(10);
        obj.set(10); // initialize
        obj.subscribe(move |e| {
            *c.write() = Some((e.old_value, e.new_value));
        });

        obj.set(20);
        let (old, new) = captured.read().unwrap();
        assert_eq!(old, 10);
        assert_eq!(new, 20);
    }

    #[test]
    fn multiple_subscribers() {
        let count1 = Arc::new(AtomicUsize::new(0));
        let count2 = Arc::new(AtomicUsize::new(0));
        let c1 = Arc::clone(&count1);
        let c2 = Arc::clone(&count2);

        let obj = ReactiveObject::new(0);
        obj.subscribe(move |_| {
            c1.fetch_add(1, Ordering::Relaxed);
        });
        obj.subscribe(move |_| {
            c2.fetch_add(1, Ordering::Relaxed);
        });

        obj.set(1);
        assert_eq!(count1.load(Ordering::Relaxed), 1);
        assert_eq!(count2.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn default_impl() {
        let obj: ReactiveObject<i32> = ReactiveObject::default();
        assert_eq!(obj.get(), 0);
    }

    #[test]
    fn debug_impl() {
        let obj = ReactiveObject::new(42);
        let debug = format!("{obj:?}");
        assert!(debug.contains("42"));
    }
}
