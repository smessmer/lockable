//! `Clone` of a key panics while `LockableLruCache::lock_entries_unlocked_for_at_least` goes through
//! the entries.
//!
//! `LockableMapImpl::lock_all_unlocked` holds the mutex around all entries (`entries`) for the whole scan,
//! clones the key of each entry it returns (user code) and puts a `Guard` for that entry into a `Vec` right
//! away, while it still holds `entries`. If `K::clone` panics for a later entry, the unwinding drops that
//! `Vec` before it drops the lock on `entries`. Dropping a `Guard` locks `entries`, so the thread locks a
//! mutex that it holds already and hangs forever, and it never releases `entries`, so every other thread
//! that uses the map hangs as well.
//!
//! The eviction scan (`_lock_up_to_n_first_unlocked_entries`) has the same user code in its loop, but only
//! makes its guards once the loop is done, see tests/panic_in_key_during_eviction.rs. This is the same test
//! for the other scan.
//!
//! Uses only the public API. Run with:
//!   cargo test --test panic_in_key_clone_during_lock_entries_unlocked
//!   cargo test --all-features --test panic_in_key_clone_during_lock_entries_unlocked

#![cfg(feature = "lru")]

use lockable::{InfallibleUnwrap, LockableLruCache, SyncLimit};
use std::hash::{Hash, Hasher};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::Duration;

const PANIC_MESSAGE: &str = "Key::clone panicked on purpose";

/// A key whose `Clone` panics once [Key::make_clone_panic] was called on it or on one of its clones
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

#[derive(Debug, PartialEq, Eq)]
enum Outcome {
    Returned(usize),
    Panicked(String),
    Hangs,
}

/// The cache has two entries that were unlocked long enough ago, so the scan returns both.
/// `Clone` of the key of the entry at `index_of_panicking_key` (in the order of the scan) panics.
fn lock_entries_unlocked_for_at_least_zero(index_of_panicking_key: usize) -> Outcome {
    let (sender, receiver) = mpsc::channel();
    std::thread::spawn(move || {
        let map = LockableLruCache::<Key, String>::new();
        for id in 1..=2 {
            map.blocking_lock(Key::new(id), SyncLimit::no_limit())
                .infallible_unwrap()
                .insert(format!("Value {id}"));
        }
        // The keys in the order in which the scan goes through them (least recently used first)
        let keys = map.keys_with_entries_or_locked();
        assert_eq!(2, keys.len());
        keys[index_of_panicking_key].make_clone_panic();

        let result = catch_unwind(AssertUnwindSafe(|| {
            let guards: Vec<_> = map
                .lock_entries_unlocked_for_at_least(Duration::ZERO)
                .collect();
            let num_guards = guards.len();
            // The guards stay locked, so that the map doesn't call into their keys after the scan
            std::mem::forget(guards);
            num_guards
        }));

        let outcome = match result {
            Ok(num_guards) => Outcome::Returned(num_guards),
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

/// Control: the key of the first entry panics. No guard exists yet, so the panic comes out of the call.
#[test]
fn clone_of_the_first_key_panics() {
    assert_eq!(
        Outcome::Panicked(String::from(PANIC_MESSAGE)),
        lock_entries_unlocked_for_at_least_zero(0),
    );
}

/// The key of the second entry panics, when the guard for the first entry exists already.
/// The panic must come out of the call here too. At `5e4e2c2`, the call hangs instead.
#[test]
fn clone_of_the_second_key_panics() {
    assert_eq!(
        Outcome::Panicked(String::from(PANIC_MESSAGE)),
        lock_entries_unlocked_for_at_least_zero(1),
    );
}
