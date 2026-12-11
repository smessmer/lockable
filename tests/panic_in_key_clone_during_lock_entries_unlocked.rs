//! `Clone` of a key panics while `LockableLruCache::lock_entries_unlocked_for_at_least` goes through the
//! entries.
//!
//! The map clones the key of each entry that the call returns while it holds the mutex around all its
//! entries, and at that point it has guards for the entries before that one already. The panic must come
//! out of the call. If those guards got dropped while the thread still holds that mutex, they would lock
//! it a second time, and the thread would hang forever.
//!
//! The guards that the call had made before the panic must be gone afterwards, so that their entries are
//! unlocked. And the key panics while that mutex is locked, so the cache is poisoned afterwards and the next
//! call on it panics. It must not hang, which it would if the call had left the mutex locked.
//!
//! tests/panic_in_key_during_eviction.rs has a test like this for a locking call with a limit that looks
//! for entries to evict.

#![cfg(feature = "lru")]

use lockable::{InfallibleUnwrap, LockableLruCache, SyncLimit};
use std::any::Any;
use std::hash::{Hash, Hasher};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::time::Duration;

const PANIC_MESSAGE: &str = "Key::clone panicked on purpose";

/// A key whose `Clone` panics once [Key::make_clone_panic] was called on the key or on one of its clones
struct Key {
    id: i64,
    clone_panics: Arc<AtomicBool>,
}

impl Key {
    fn new(id: i64) -> Self {
        Self {
            id,
            clone_panics: Arc::new(AtomicBool::new(false)),
        }
    }

    fn make_clone_panic(&self) {
        self.clone_panics.store(true, Ordering::SeqCst);
    }

    /// How many instances of this key exist: the key that [Key::new] returned and its clones
    fn num_instances(&self) -> usize {
        Arc::strong_count(&self.clone_panics)
    }
}

impl Hash for Key {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.id.hash(state);
    }
}

impl PartialEq for Key {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl Eq for Key {}

impl Clone for Key {
    fn clone(&self) -> Self {
        if self.clone_panics.load(Ordering::SeqCst) {
            panic!("{PANIC_MESSAGE}");
        }
        Self {
            id: self.id,
            clone_panics: Arc::clone(&self.clone_panics),
        }
    }
}

/// What the call did
#[derive(Debug, PartialEq, Eq)]
enum Outcome {
    Returned,
    /// The call panicked with `message`
    Panicked {
        message: String,
        /// How many clones of the keys the call made and didn't drop. Each guard has a clone of its key.
        key_clones_left_behind: usize,
        /// What the next call on the cache did
        cache_afterwards: CacheAfterwards,
    },
    Hangs,
}

/// What a call on the cache did after the call that panicked
#[derive(Debug, PartialEq, Eq)]
enum CacheAfterwards {
    Works,
    /// It panicked, and the message says that the cache is poisoned
    Poisoned,
    PanicsWith(String),
    Hangs,
}

/// What the call is expected to do, whichever key panics
fn panics_and_leaves_the_cache_poisoned() -> Outcome {
    Outcome::Panicked {
        message: String::from(PANIC_MESSAGE),
        key_clones_left_behind: 0,
        cache_afterwards: CacheAfterwards::Poisoned,
    }
}

fn panic_message(payload: Box<dyn Any + Send>) -> String {
    match payload.downcast::<String>() {
        Ok(message) => *message,
        Err(payload) => payload
            .downcast_ref::<&str>()
            .map(ToString::to_string)
            .unwrap_or_default(),
    }
}

/// Waits for what the thread of a test reports. Returns `None` if nothing comes within ten seconds.
fn wait_for<T>(receiver: &mpsc::Receiver<T>) -> Option<T> {
    match receiver.recv_timeout(Duration::from_secs(10)) {
        Ok(report) => Some(report),
        Err(RecvTimeoutError::Timeout) => None,
        Err(RecvTimeoutError::Disconnected) => {
            panic!("The thread of the test ended without a report")
        }
    }
}

macro_rules! instantiate_tests {
    ($lock_fn:ident) => {
        mod $lock_fn {
            use super::*;

            /// The cache has two entries, and the call would return both. `Clone` of the key of the entry at
            /// `index_of_panicking_key`, in the order in which the call goes through the entries, panics.
            fn lock_both_entries(index_of_panicking_key: usize) -> Outcome {
                let (call_sender, call_receiver) = mpsc::channel();
                let (afterwards_sender, afterwards_receiver) = mpsc::channel();
                std::thread::spawn(move || {
                    let map = Arc::new(LockableLruCache::<Key, String>::new());
                    for id in 1..=2 {
                        map.blocking_lock(Key::new(id), SyncLimit::no_limit())
                            .infallible_unwrap()
                            .insert(format!("Value {id}"));
                    }
                    // This lists the keys in the order in which the call goes through the entries
                    let keys = map.keys_with_entries_or_locked();
                    assert_eq!(2, keys.len());
                    keys[index_of_panicking_key].make_clone_panic();
                    let num_key_instances = || keys.iter().map(Key::num_instances).sum::<usize>();
                    let num_key_instances_before = num_key_instances();

                    let result = catch_unwind(AssertUnwindSafe(|| {
                        let _guards: Vec<_> = map.$lock_fn(Duration::ZERO).collect();
                    }));

                    let key_clones_left_behind = num_key_instances() - num_key_instances_before;
                    let _ = call_sender.send(
                        result.map_err(|payload| (panic_message(payload), key_clones_left_behind)),
                    );

                    // If the call left the mutex around all entries locked, this thread waits for itself here
                    let result = catch_unwind(AssertUnwindSafe(|| map.num_entries_or_locked()));
                    let cache_afterwards = match result.map_err(panic_message) {
                        Ok(_) => CacheAfterwards::Works,
                        Err(message) if message.contains("is poisoned") => {
                            CacheAfterwards::Poisoned
                        }
                        Err(message) => CacheAfterwards::PanicsWith(message),
                    };
                    let _ = afterwards_sender.send(cache_afterwards);
                });

                match wait_for(&call_receiver) {
                    None => Outcome::Hangs,
                    Some(Ok(())) => Outcome::Returned,
                    Some(Err((message, key_clones_left_behind))) => Outcome::Panicked {
                        message,
                        key_clones_left_behind,
                        cache_afterwards: wait_for(&afterwards_receiver)
                            .unwrap_or(CacheAfterwards::Hangs),
                    },
                }
            }

            /// No guard exists yet when the key panics, so no guard gets dropped while the panic unwinds
            #[test]
            fn clone_of_the_first_key_panics() {
                assert_eq!(panics_and_leaves_the_cache_poisoned(), lock_both_entries(0));
            }

            /// The first entry has its guard already when the key panics
            #[test]
            fn clone_of_the_second_key_panics() {
                assert_eq!(panics_and_leaves_the_cache_poisoned(), lock_both_entries(1));
            }
        }
    };
}

instantiate_tests!(lock_entries_unlocked_for_at_least);
instantiate_tests!(lock_entries_unlocked_for_at_least_owned);
