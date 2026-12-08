//! `K::hash` panics while the hash table behind the map rehashes in place, and a value that the hash table
//! then drops uses the map in its destructor.
//!
//! When a hash table has collected enough slots of removed entries, an insert rehashes it in place, which
//! calls `K::hash` for every entry. If that panics, hashbrown drops all entries that it hasn't rehashed yet.
//! In a `LockableHashMap`, an entry that nobody references takes its value with it. All of this happens inside
//! a locking call, while it holds the mutex around all entries (`entries`), so the destructor of the value runs
//! under that mutex. If it calls into the map, the thread deadlocks with itself: the panic of `K::hash` never
//! reaches the caller, and `entries` stays locked, so every later call on the map hangs as well.
//!
//! A `LockableLruCache` doesn't drop values there. The hash table of the `lru` crate holds pointers to the
//! entries, and those are what it drops.
//!
//! Uses only the public API. Run with:
//!   cargo test --test value_dropped_under_the_map_wide_mutex_after_a_rehash_panic -- --nocapture

#[cfg(feature = "lru")]
use lockable::LockableLruCache;
use lockable::{InfallibleUnwrap, LockableHashMap, SyncLimit};
use std::cell::Cell;
use std::hash::{Hash, Hasher};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Weak, mpsc};
use std::time::Duration;

thread_local! {
    static HASH_PANICS_ON_ITS_THIRD_CALL: Cell<bool> = const { Cell::new(false) };
    static HASH_CALLS: Cell<u32> = const { Cell::new(0) };
    static IN_LOCKING_CALL: Cell<bool> = const { Cell::new(false) };
}

/// A key whose `Hash` panics on its third call within one locking call, if that is switched on.
/// A locking call without a limit hashes its key once, or twice if the key is new in a `LockableLruCache`
/// that has entries. A third call comes from the hash table, when it hashes the keys that it has again: in
/// these tests to rehash in place. (A table that grows does that too. The tables of these tests don't grow
/// in that call.)
#[derive(Clone, PartialEq, Eq, Debug)]
struct Key(u64);

impl Hash for Key {
    fn hash<H: Hasher>(&self, state: &mut H) {
        if HASH_PANICS_ON_ITS_THIRD_CALL.get() {
            HASH_CALLS.set(HASH_CALLS.get() + 1);
            if HASH_CALLS.get() == 3 {
                HASH_PANICS_ON_ITS_THIRD_CALL.set(false);
                panic!("Key::hash panicked on purpose");
            }
        }
        self.0.hash(state);
    }
}

/// How often the destructor of a value started and finished inside a locking call
#[derive(Default)]
struct DroppedInLockingCall {
    started: AtomicUsize,
    finished: AtomicUsize,
}

/// What happened to the locking call in which `Key::hash` panicked
#[derive(Debug, PartialEq)]
enum LockingCall {
    Panicked,
    Hangs,
}

macro_rules! instantiate_tests {
    ($lockable_type:ident, $module_name:ident) => {
        mod $module_name {
            use super::*;

            type Map = $lockable_type<Key, Value>;

            struct Value {
                map: Weak<Map>,
                destructor_uses_the_map: bool,
                dropped: Arc<DroppedInLockingCall>,
            }

            impl Drop for Value {
                fn drop(&mut self) {
                    if !IN_LOCKING_CALL.get() {
                        return;
                    }
                    self.dropped.started.fetch_add(1, Ordering::SeqCst);
                    if self.destructor_uses_the_map
                        && let Some(map) = self.map.upgrade()
                    {
                        // If the map is poisoned by now, this panics. The thread is unwinding already.
                        let _ = catch_unwind(AssertUnwindSafe(|| map.num_entries_or_locked()));
                    }
                    self.dropped.finished.fetch_add(1, Ordering::SeqCst);
                }
            }

            /// Locks and unlocks `key`. Returns whether `Key::hash` panicked.
            fn lock_and_unlock(map: &Map, key: Key) -> bool {
                HASH_CALLS.set(0);
                HASH_PANICS_ON_ITS_THIRD_CALL.set(true);
                IN_LOCKING_CALL.set(true);
                let result = catch_unwind(AssertUnwindSafe(|| {
                    let guard = map
                        .blocking_lock(key, SyncLimit::no_limit())
                        .infallible_unwrap();
                    IN_LOCKING_CALL.set(false);
                    HASH_PANICS_ON_ITS_THIRD_CALL.set(false);
                    std::mem::drop(guard);
                }));
                IN_LOCKING_CALL.set(false);
                HASH_PANICS_ON_ITS_THIRD_CALL.set(false);
                result.is_err()
            }

            /// Returns whether `Key::hash` panicked. If not, the hash table of this map never got to rehash in
            /// place.
            fn attempt(
                destructor_uses_the_map: bool,
                dropped: &Arc<DroppedInLockingCall>,
                maps: &mpsc::Sender<Arc<Map>>,
            ) -> bool {
                let map = Arc::new(Map::new());
                maps.send(Arc::clone(&map)).unwrap();

                // 28 entries with values, then 18 of them removed again: 10 entries, and a hash table with
                // slots of removed entries
                for key in 0..28 {
                    map.blocking_lock(Key(key), SyncLimit::no_limit())
                        .infallible_unwrap()
                        .insert(Value {
                            map: Arc::downgrade(&map),
                            destructor_uses_the_map,
                            dropped: Arc::clone(dropped),
                        });
                }
                for key in 10..28 {
                    map.blocking_lock(Key(key), SyncLimit::no_limit())
                        .infallible_unwrap()
                        .remove();
                }
                assert_eq!(10, map.num_entries_or_locked());

                // Keys 0 to 4 are locked. Keys 5 to 9 have a value and aren't locked.
                let guards: Vec<_> = (0..5)
                    .map(|key| {
                        map.blocking_lock(Key(key), SyncLimit::no_limit())
                            .infallible_unwrap()
                    })
                    .collect();

                // Other keys get locked and unlocked, one at a time, like in a lock pool
                let hash_panicked =
                    (0..3000).any(|round| lock_and_unlock(&map, Key(1000 + round)));

                // The map may be poisoned. Nothing of it gets dropped, so that this test doesn't depend on
                // what dropping it does then.
                std::mem::forget(guards);
                hash_panicked
            }

            fn run(destructor_uses_the_map: bool) -> LockingCall {
                let dropped = Arc::new(DroppedInLockingCall::default());
                let (maps_sender, maps) = mpsc::channel();
                let (result_sender, result) = mpsc::channel();
                std::thread::spawn({
                    let dropped = Arc::clone(&dropped);
                    move || {
                        let hash_panicked = (0..200)
                            .any(|_| attempt(destructor_uses_the_map, &dropped, &maps_sender));
                        let _ = result_sender.send(hash_panicked);
                    }
                });
                let locking_call = match result.recv_timeout(Duration::from_secs(10)) {
                    Ok(true) => LockingCall::Panicked,
                    Ok(false) => panic!("The hash table never rehashed in place"),
                    Err(mpsc::RecvTimeoutError::Timeout) => LockingCall::Hangs,
                    Err(mpsc::RecvTimeoutError::Disconnected) => panic!("The test thread panicked"),
                };

                // Can another thread still use the map that this happened in?
                let maps: Vec<Arc<Map>> = maps.try_iter().collect();
                let last_map = Arc::clone(maps.last().unwrap());
                let (later_call_sender, later_call) = mpsc::channel();
                std::thread::spawn(move || {
                    let _ = catch_unwind(AssertUnwindSafe(|| last_map.num_entries_or_locked()));
                    let _ = later_call_sender.send(());
                    std::mem::forget(last_map);
                });
                let later_call = match later_call.recv_timeout(Duration::from_secs(5)) {
                    Ok(()) => "returns or panics",
                    Err(_) => "hangs",
                };
                std::mem::forget(maps);

                println!(
                    "{}, destructor of the value uses the map: {destructor_uses_the_map}. The locking call in \
                     which Key::hash panicked: {locking_call:?}. Destructors of values inside that call: {} \
                     started, {} finished. A call on the map from another thread afterwards {later_call}.",
                    stringify!($lockable_type),
                    dropped.started.load(Ordering::SeqCst),
                    dropped.finished.load(Ordering::SeqCst),
                );
                locking_call
            }

            /// Control: the destructor of the value doesn't use the map. The panic reaches the caller.
            #[test]
            fn destructor_of_the_value_does_not_use_the_map() {
                assert_eq!(LockingCall::Panicked, run(false));
            }

            /// The destructor of the value asks the map for its number of entries.
            /// At `5e4e2c2`, a `LockableHashMap` runs it while it holds `entries`, and the thread hangs.
            #[test]
            fn destructor_of_the_value_uses_the_map() {
                assert_eq!(LockingCall::Panicked, run(true));
            }
        }
    };
}

instantiate_tests!(LockableHashMap, lockable_hash_map);
#[cfg(feature = "lru")]
instantiate_tests!(LockableLruCache, lockable_lru_cache);
