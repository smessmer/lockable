//! `Hash`, `Eq` or `Clone` of a key panics while a locking call with a limit looks for entries to evict.
//!
//! The map calls them while it holds the mutex around all its entries, and at that point it has
//! locked an entry for eviction already. The panic must come out of the locking call. If the entry
//! that is locked already got unlocked through its guard while the panic unwinds, that would lock
//! the mutex of the map a second time, and the thread would hang forever.

#[cfg(feature = "lru")]
use lockable::LockableLruCache;
use lockable::{InfallibleUnwrap, LockableHashMap, SyncLimit};
use std::hash::{Hash, Hasher};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::Duration;

const PANIC_MESSAGE: &str = "The key panicked on purpose";

#[derive(Clone, Copy, PartialEq, Eq)]
enum KeyFn {
    Hash,
    Eq,
    Clone,
}

/// A key with one function that panics once [Key::make_it_panic] was called on the key or on one of its clones
struct Key {
    id: i64,
    panicking_fn: KeyFn,
    panics: Arc<AtomicBool>,
}

impl Key {
    fn new(id: i64, panicking_fn: KeyFn) -> Self {
        Self {
            id,
            panicking_fn,
            panics: Arc::new(AtomicBool::new(false)),
        }
    }

    fn make_it_panic(&self) {
        self.panics.store(true, Ordering::SeqCst);
    }

    fn called(&self, key_fn: KeyFn) {
        if key_fn == self.panicking_fn && self.panics.load(Ordering::SeqCst) {
            panic!("{PANIC_MESSAGE}");
        }
    }
}

impl Hash for Key {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.called(KeyFn::Hash);
        self.id.hash(state);
    }
}

impl PartialEq for Key {
    fn eq(&self, other: &Self) -> bool {
        self.called(KeyFn::Eq);
        other.called(KeyFn::Eq);
        self.id == other.id
    }
}

impl Eq for Key {}

impl Clone for Key {
    fn clone(&self) -> Self {
        self.called(KeyFn::Clone);
        Self {
            id: self.id,
            panicking_fn: self.panicking_fn,
            panics: Arc::clone(&self.panics),
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Outcome {
    Returned,
    Panicked(String),
    Hangs,
}

macro_rules! instantiate_tests {
    ($lockable_type:ident, $module_name:ident, $($key_fn:ident => $test_name:ident),+) => {
        mod $module_name {
            use super::*;

            /// The map has three entries. A locking call for a fourth key with a limit of two entries has to
            /// evict two of them. It locks the first one, and then the key of the second one panics.
            fn lock_with_a_limit_that_evicts_two_entries(panicking_fn: KeyFn) -> Outcome {
                let (sender, receiver) = mpsc::channel();
                std::thread::spawn(move || {
                    let map = $lockable_type::<Key, String>::new();
                    for id in 1..=3 {
                        map.blocking_lock(Key::new(id, panicking_fn), SyncLimit::no_limit())
                            .infallible_unwrap()
                            .insert(format!("Value {id}"));
                    }
                    // A [LockableHashMap] evicts in the order it has had since its first locking call with a limit
                    let limit = SyncLimit::SoftLimit {
                        max_entries: 3.try_into().unwrap(),
                        on_evict: |_| -> Result<(), !> { panic!("There is nothing to evict") },
                    };
                    std::mem::drop(map.blocking_lock(Key::new(1, panicking_fn), limit));
                    let keys = map.keys_with_entries_or_locked();
                    keys[1].make_it_panic();

                    let result = catch_unwind(AssertUnwindSafe(|| {
                        let limit = SyncLimit::SoftLimit {
                            max_entries: 2.try_into().unwrap(),
                            // The entries stay locked, so that the map doesn't call into their keys after the scan
                            on_evict: |entries| {
                                std::mem::forget(entries);
                                Ok::<(), !>(())
                            },
                        };
                        std::mem::forget(map.blocking_lock(Key::new(4, panicking_fn), limit));
                    }));

                    let outcome = match result {
                        Ok(()) => Outcome::Returned,
                        Err(payload) => {
                            let message = payload.downcast_ref::<String>();
                            Outcome::Panicked(message.cloned().unwrap_or_default())
                        }
                    };
                    let _ = sender.send(outcome);
                });
                receiver
                    .recv_timeout(Duration::from_secs(10))
                    .unwrap_or(Outcome::Hangs)
            }

            $(
                #[test]
                fn $test_name() {
                    assert_eq!(
                        Outcome::Panicked(String::from(PANIC_MESSAGE)),
                        lock_with_a_limit_that_evicts_two_entries(KeyFn::$key_fn),
                    );
                }
            )+
        }
    };
}

// The eviction scan of a [LockableHashMap] looks each entry up by its key, and both scans clone the keys
// of the entries they lock.
instantiate_tests!(
    LockableHashMap,
    lockable_hash_map,
    Hash => hash_panics,
    Eq => eq_panics,
    Clone => clone_panics
);
#[cfg(feature = "lru")]
instantiate_tests!(LockableLruCache, lockable_lru_cache, Clone => clone_panics);
