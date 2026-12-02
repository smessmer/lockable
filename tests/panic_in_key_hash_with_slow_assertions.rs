//! A panic in `Hash` of the key while the map removes an entry that has no value must come through
//! as a panic, also with the `slow_assertions` feature.
//!
//! With `slow_assertions`, the map checks its invariants each time it releases the mutex that
//! protects the whole map. The map hashes the key while it holds that mutex, and at that moment the
//! entry is still in the map and nobody else references it. (A waiting lock request that gets
//! dropped still holds its own reference while the map hashes the key; the unwinding drops that
//! reference before the check runs.) If the check runs while the panic from `Hash` is unwinding, it
//! finds the entry without value and without references, panics a second time, and a panic during
//! unwinding aborts the process. That is why these tests have a test binary to themselves.
//!
//! The check only exists with `slow_assertions`, so without the feature there is nothing to test here.

#![cfg(feature = "slow_assertions")]

#[cfg(feature = "lru")]
use lockable::LockableLruCache;
use lockable::{AsyncLimit, InfallibleUnwrap, LockableHashMap, SyncLimit};
use std::any::Any;
use std::hash::{Hash, Hasher};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::task::{Context, Waker};

const HASH_PANIC_MESSAGE: &str = "Key::hash panicked on purpose";

/// A key whose `Hash` panics once [Key::make_hash_panic] was called on it or on one of its clones
#[derive(Clone)]
struct Key {
    id: i64,
    hash_panics: Arc<AtomicBool>,
}

impl Key {
    fn new(id: i64) -> Self {
        Self {
            id,
            hash_panics: Arc::new(AtomicBool::new(false)),
        }
    }

    fn make_hash_panic(&self) {
        self.hash_panics.store(true, Ordering::SeqCst);
    }
}

impl PartialEq for Key {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl Eq for Key {}

impl Hash for Key {
    fn hash<H: Hasher>(&self, state: &mut H) {
        if self.hash_panics.load(Ordering::SeqCst) {
            panic!("{HASH_PANIC_MESSAGE}");
        }
        self.id.hash(state);
    }
}

fn panic_message(payload: &(dyn Any + Send)) -> Option<&str> {
    if let Some(message) = payload.downcast_ref::<&str>() {
        Some(message)
    } else {
        payload.downcast_ref::<String>().map(String::as_str)
    }
}

macro_rules! instantiate_tests {
    ($lockable_type:ident, $module_name:ident) => {
        mod $module_name {
            use super::*;

            /// The guard is the only one who references the entry, so dropping it removes the entry.
            #[test]
            fn dropping_a_guard_for_a_key_without_value() {
                let map = $lockable_type::<Key, String>::new();
                let key = Key::new(1);
                let guard = map
                    .blocking_lock(key.clone(), SyncLimit::no_limit())
                    .infallible_unwrap();
                assert_eq!(None, guard.value());
                assert_eq!(1, map.num_entries_or_locked());

                key.make_hash_panic();
                let result = catch_unwind(AssertUnwindSafe(|| std::mem::drop(guard)));

                let payload =
                    result.expect_err("Dropping the guard was expected to panic in Key::hash");
                assert_eq!(Some(HASH_PANIC_MESSAGE), panic_message(&*payload));
            }

            /// Somebody waits for the lock of a key that has no value, and the holder of the lock unlocks it.
            /// Now the waiting request is the only one who references the entry, so dropping it removes the entry.
            #[test]
            fn dropping_a_waiting_lock_request_for_a_key_without_value() {
                let map = $lockable_type::<Key, String>::new();
                let key = Key::new(1);
                let holder = map
                    .blocking_lock(key.clone(), SyncLimit::no_limit())
                    .infallible_unwrap();
                assert_eq!(None, holder.value());
                let mut context = Context::from_waker(Waker::noop());
                let mut waiter = Box::pin(map.async_lock(key.clone(), AsyncLimit::no_limit()));
                assert!(waiter.as_mut().poll(&mut context).is_pending());
                std::mem::drop(holder);
                // Without the waiting request, the entry would be gone now
                assert_eq!(1, map.num_entries_or_locked());

                key.make_hash_panic();
                let result = catch_unwind(AssertUnwindSafe(|| std::mem::drop(waiter)));

                let payload = result.expect_err(
                    "Dropping the waiting lock request was expected to panic in Key::hash",
                );
                assert_eq!(Some(HASH_PANIC_MESSAGE), panic_message(&*payload));
            }
        }
    };
}

instantiate_tests!(LockableHashMap, lockable_hash_map);
#[cfg(feature = "lru")]
instantiate_tests!(LockableLruCache, lockable_lru_cache);
