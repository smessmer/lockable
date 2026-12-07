//! Mutual exclusion (invariant 1) rests on a fact that is not among the stated invariants: the key that
//! a guard carries (`EntryHandle::key`) is the key under which the guard's entry (`EntryHandle::mutex`) is stored
//! in the map. The cleanup of a guard removes "the entry of `handle.key`" (`entries.remove(&handle.key)`) and only
//! checks that *some* entry was removed, not that it is the entry the guard has a reference to.
//!
//! `Guard::key()` hands out `&K`, the guard's own copy of the key. With a key type that has interior mutability,
//! safe code can make the two disagree without touching the key that is in the map (so for a `std` `HashMap` this
//! wouldn't even be a logic error). The cleanup then removes the entry of *another* key while that key is locked,
//! and the next locking call for that key creates a second entry: two guards for the same key at the same time.

use lockable::{InfallibleUnwrap, LockableHashMap, SyncLimit};
use std::cell::Cell;
use std::hash::{Hash, Hasher};

struct Key(Cell<i64>);

impl Key {
    fn new(id: i64) -> Self {
        Self(Cell::new(id))
    }
}

impl Hash for Key {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.get().hash(state);
    }
}

impl PartialEq for Key {
    fn eq(&self, other: &Self) -> bool {
        self.0.get() == other.0.get()
    }
}

impl Eq for Key {}

impl Clone for Key {
    fn clone(&self) -> Self {
        Self::new(self.0.get())
    }
}

/// Without `slow_assertions`: the map hands out a second guard for key 2 while the first one still exists.
#[cfg(not(feature = "slow_assertions"))]
#[test]
fn changing_the_key_of_a_guard_breaks_mutual_exclusion_of_another_key() {
    let map = LockableHashMap::<Key, String>::new();
    let guard_1 = map
        .blocking_lock(Key::new(1), SyncLimit::no_limit())
        .infallible_unwrap();
    let guard_2 = map
        .blocking_lock(Key::new(2), SyncLimit::no_limit())
        .infallible_unwrap();
    assert_eq!(2, map.num_entries_or_locked());
    assert!(
        map.try_lock(Key::new(2), SyncLimit::no_limit())
            .infallible_unwrap()
            .is_none(),
        "Key 2 is locked"
    );

    // The logic error: the guard's copy of the key changes
    guard_1.key().0.set(2);
    // The cleanup of guard_1 removes the entry of key 2, which guard_2 has locked, and leaves the entry of key 1 behind
    std::mem::drop(guard_1);

    assert_eq!(
        vec![1],
        map.keys_with_entries_or_locked()
            .iter()
            .map(|key| key.0.get())
            .collect::<Vec<_>>(),
        "Expected: the entry of key 1 is left behind without value and without guard, and the entry of key 2 is gone"
    );

    // guard_2 still exists, and yet key 2 can be locked a second time
    let second_guard_for_key_2 = map
        .try_lock(Key::new(2), SyncLimit::no_limit())
        .infallible_unwrap();
    assert!(
        second_guard_for_key_2.is_none(),
        "MUTUAL EXCLUSION BROKEN: got a second guard for key 2 while guard_2 (key {}) is still alive",
        guard_2.key().0.get()
    );
}

/// With `slow_assertions`: the check of invariant 2 notices the entry of key 1 that was left behind, panics while
/// the map-wide mutex is locked and poisons it.
#[cfg(feature = "slow_assertions")]
#[test]
fn changing_the_key_of_a_guard_is_caught_by_slow_assertions() {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    let map = LockableHashMap::<Key, String>::new();
    let guard_1 = map
        .blocking_lock(Key::new(1), SyncLimit::no_limit())
        .infallible_unwrap();
    let guard_2 = map
        .blocking_lock(Key::new(2), SyncLimit::no_limit())
        .infallible_unwrap();

    guard_1.key().0.set(2);
    let result = catch_unwind(AssertUnwindSafe(|| std::mem::drop(guard_1)));
    let payload = result.expect_err("Expected the invariant check to panic");
    let message = payload
        .downcast_ref::<&str>()
        .map(|message| String::from(*message))
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_default();
    println!("panic message: {message}");
    assert!(message.contains("Invariant 2 violated"), "{message}");
    // Dropping it would panic because the map is poisoned now
    std::mem::forget(guard_2);
}
