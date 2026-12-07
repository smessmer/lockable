//! `K::hash` panics while the hash table behind the map rehashes in place, in a locking call that runs while
//! its thread is already unwinding from another panic.
//!
//! The map relies on std's poisoning to become unusable after a panic in user code that runs while it holds
//! the mutex around all entries (`entries`). std only poisons a mutex if the thread wasn't panicking yet when
//! it locked the mutex. So a map call that runs in a destructor while the thread unwinds from another panic,
//! and that panics itself in a way the destructor catches, leaves `entries` unpoisoned.
//!
//! What such a panic leaves behind depends on where it happens. The worst place is a rehash: when a hash table
//! has collected enough slots of removed entries, an insert rehashes it in place, which calls `K::hash` for
//! every entry. If that panics, hashbrown drops all entries that it hasn't rehashed yet ("We unfortunately
//! can't preserve the element since we lost their hash", `rehash_in_place` in hashbrown 0.17). The map then
//! has lost entries that guards point to, and the keys of those guards can be locked a second time. It has
//! also lost the values of entries that nobody had locked.
//!
//! On a thread that isn't unwinding, the same panic poisons the map, and the entries that the hash table
//! drops take their values with them while `entries` is locked (with `LockableHashMap`).
//!
//! Uses only the public API. Run with:
//!   cargo test --test key_hash_panics_in_a_rehash_while_the_thread_unwinds -- --nocapture

#[cfg(feature = "lru")]
use lockable::LockableLruCache;
use lockable::{InfallibleUnwrap, LockableHashMap, SyncLimit};
use std::cell::Cell;
use std::hash::{Hash, Hasher};
use std::panic::{AssertUnwindSafe, catch_unwind};

thread_local! {
    static HASH_PANICS_ON_ITS_THIRD_CALL: Cell<bool> = const { Cell::new(false) };
    static HASH_CALLS: Cell<u32> = const { Cell::new(0) };
    static IN_LOCKING_CALL: Cell<bool> = const { Cell::new(false) };
    static VALUES_DROPPED_IN_LOCKING_CALL: Cell<usize> = const { Cell::new(0) };
}

/// A key whose `Hash` panics on its third call within one locking call, if that is switched on.
/// A locking call hashes its key once. Only a rehash hashes more often.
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

/// A value that notices when it gets dropped inside a locking call
struct Value;

impl Drop for Value {
    fn drop(&mut self) {
        if IN_LOCKING_CALL.get() {
            VALUES_DROPPED_IN_LOCKING_CALL.set(VALUES_DROPPED_IN_LOCKING_CALL.get() + 1);
        }
    }
}

/// What the map looks like after `Key::hash` has panicked in a locking call
#[derive(Debug)]
#[allow(dead_code)] // Some of it only gets printed
struct Outcome {
    /// Whether calls on the map panic now. If they do, the rest wasn't looked at.
    map_panics: bool,
    num_entries: usize,
    /// Keys that had a value and weren't locked, and that don't have a value anymore
    unlocked_keys_that_lost_their_value: Vec<u64>,
    /// Keys that a guard existed for the whole time, and that could be locked a second time
    keys_with_two_guards: Vec<u64>,
    values_dropped_inside_the_locking_call: usize,
}

macro_rules! instantiate_tests {
    ($lockable_type:ident, $module_name:ident) => {
        mod $module_name {
            use super::*;

            type Map = $lockable_type<Key, Value>;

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

            /// The same, in a destructor that runs while the thread unwinds from another panic
            fn lock_and_unlock_while_unwinding(map: &Map, key: Key) -> bool {
                struct LocksWhenDropped<'a> {
                    map: &'a Map,
                    key: Key,
                    hash_panicked: &'a Cell<bool>,
                }
                impl Drop for LocksWhenDropped<'_> {
                    fn drop(&mut self) {
                        assert!(std::thread::panicking());
                        self.hash_panicked
                            .set(lock_and_unlock(self.map, self.key.clone()));
                    }
                }
                let hash_panicked = Cell::new(false);
                let result = catch_unwind(AssertUnwindSafe(|| {
                    let _locks_when_dropped = LocksWhenDropped {
                        map,
                        key,
                        hash_panicked: &hash_panicked,
                    };
                    panic!("The panic that the thread unwinds from");
                }));
                assert!(result.is_err());
                hash_panicked.get()
            }

            /// Returns `None` if the hash table of this map never got to rehash in place
            fn attempt(while_unwinding: bool) -> Option<Outcome> {
                VALUES_DROPPED_IN_LOCKING_CALL.set(0);
                let map = Map::new();

                // 28 entries with values, then 18 of them removed again: 10 entries, and a hash table with
                // slots of removed entries
                for key in 0..28 {
                    map.blocking_lock(Key(key), SyncLimit::no_limit())
                        .infallible_unwrap()
                        .insert(Value);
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
                let hash_panicked = (0..3000).any(|round| {
                    let key = Key(1000 + round);
                    if while_unwinding {
                        lock_and_unlock_while_unwinding(&map, key)
                    } else {
                        lock_and_unlock(&map, key)
                    }
                });

                let outcome = hash_panicked.then(|| {
                    let look_at_the_map = catch_unwind(AssertUnwindSafe(|| {
                        let num_entries = map.num_entries_or_locked();
                        let unlocked_keys_that_lost_their_value = (5..10)
                            .filter(|key| {
                                map.blocking_lock(Key(*key), SyncLimit::no_limit())
                                    .infallible_unwrap()
                                    .value()
                                    .is_none()
                            })
                            .collect();
                        let second_guards: Vec<_> = (0..5)
                            .filter_map(|key| {
                                map.try_lock(Key(key), SyncLimit::no_limit())
                                    .infallible_unwrap()
                            })
                            .collect();
                        let keys_with_two_guards =
                            second_guards.iter().map(|guard| guard.key().0).collect();
                        (
                            num_entries,
                            unlocked_keys_that_lost_their_value,
                            keys_with_two_guards,
                        )
                    }));
                    let map_panics = look_at_the_map.is_err();
                    let (num_entries, unlocked_keys_that_lost_their_value, keys_with_two_guards) =
                        look_at_the_map.unwrap_or_default();
                    Outcome {
                        map_panics,
                        num_entries,
                        unlocked_keys_that_lost_their_value,
                        keys_with_two_guards,
                        values_dropped_inside_the_locking_call: VALUES_DROPPED_IN_LOCKING_CALL
                            .get(),
                    }
                });

                // The map may be broken or poisoned. Nothing of it gets dropped, so that this test doesn't
                // depend on what dropping it does then.
                std::mem::forget(guards);
                std::mem::forget(map);
                outcome
            }

            fn outcome(while_unwinding: bool) -> Outcome {
                let outcome = (0..200)
                    .find_map(|_| attempt(while_unwinding))
                    .expect("The hash table never rehashed in place");
                println!("{}: {outcome:?}", stringify!($lockable_type));
                outcome
            }

            /// Control: the locking call runs on a thread that isn't unwinding. The map is unusable
            /// afterwards.
            #[test]
            fn locking_call_on_a_thread_that_is_not_unwinding() {
                assert!(outcome(false).map_panics);
            }

            /// The locking call runs while its thread unwinds from another panic.
            /// At `5e4e2c2`, the map goes on working, without the entries that the hash table dropped.
            #[test]
            fn locking_call_on_a_thread_that_is_unwinding() {
                let outcome = outcome(true);
                assert!(
                    outcome.map_panics || outcome.keys_with_two_guards.is_empty(),
                    "MUTUAL EXCLUSION BROKEN: these keys got a second guard while the first one \
                     existed: {:?}",
                    outcome.keys_with_two_guards,
                );
                assert!(
                    outcome.map_panics || outcome.unlocked_keys_that_lost_their_value.is_empty(),
                    "These keys lost their values: {:?}",
                    outcome.unlocked_keys_that_lost_their_value,
                );
            }
        }
    };
}

instantiate_tests!(LockableHashMap, lockable_hash_map);
#[cfg(feature = "lru")]
instantiate_tests!(LockableLruCache, lockable_lru_cache);
