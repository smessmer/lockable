//! A panic in user code that runs while the map holds the mutex around all its entries, here in `Hash` of a
//! key, poisons that mutex. From then on, every call on the map panics, and so does dropping a guard or a
//! lock request that waits for a key.
//!
//! That must stay one panic. And if a guard or a waiting lock request gets dropped while a panic is unwinding
//! already, dropping it must not panic. A panic during unwinding aborts the process, which is why these tests
//! have a test binary to themselves.

#[cfg(feature = "lru")]
use lockable::LockableLruCache;
use lockable::{AsyncLimit, InfallibleUnwrap, LockPool, LockableHashMap, SyncLimit};
use std::any::Any;
use std::hash::{Hash, Hasher};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::task::{Context, Waker};

/// A key whose `Hash` panics if its number is negative
#[derive(Clone, PartialEq, Eq)]
struct Key(i64);

impl Hash for Key {
    fn hash<H: Hasher>(&self, state: &mut H) {
        assert!(self.0 >= 0, "Key::hash panicked on purpose");
        self.0.hash(state);
    }
}

/// Runs `f`, which is expected to panic because the map is poisoned
fn assert_panics_because_the_map_is_poisoned(f: impl FnOnce()) {
    let payload: Box<dyn Any + Send> =
        catch_unwind(AssertUnwindSafe(f)).expect_err("This was expected to panic");
    let message = payload.downcast_ref::<String>().map_or("", String::as_str);
    assert!(
        message.contains("is poisoned"),
        "This was expected to panic because the map is poisoned, but the panic was: {message}"
    );
}

macro_rules! instantiate_tests {
    ($lockable_type:ident, $module_name:ident) => {
        mod $module_name {
            use super::*;

            /// A locking call hashes its key while the map holds its mutex
            fn poison(map: &$lockable_type<Key, String>) {
                let result = catch_unwind(AssertUnwindSafe(|| {
                    let _ = map.blocking_lock(Key(-1), SyncLimit::no_limit());
                }));
                assert!(result.is_err(), "Key::hash didn't panic");
                assert_panics_because_the_map_is_poisoned(|| {
                    map.num_entries_or_locked();
                });
            }

            #[test]
            fn dropping_a_guard_that_nobody_waits_for() {
                let map = $lockable_type::<Key, String>::new();
                let mut guard = map
                    .blocking_lock(Key(1), SyncLimit::no_limit())
                    .infallible_unwrap();
                guard.insert(String::from("Value"));
                poison(&map);

                assert_panics_because_the_map_is_poisoned(|| std::mem::drop(guard));
            }

            #[test]
            fn dropping_a_guard_that_a_lock_request_waits_for() {
                let map = $lockable_type::<Key, String>::new();
                let guard = map
                    .blocking_lock(Key(1), SyncLimit::no_limit())
                    .infallible_unwrap();
                let mut lock_request = Box::pin(map.async_lock(Key(1), AsyncLimit::no_limit()));
                let mut context = Context::from_waker(Waker::noop());
                assert!(lock_request.as_mut().poll(&mut context).is_pending());
                poison(&map);

                assert_panics_because_the_map_is_poisoned(|| std::mem::drop(guard));

                // The lock request has the lock now. Giving it up needs the mutex of the map as well.
                assert_panics_because_the_map_is_poisoned(|| std::mem::drop(lock_request));
            }

            #[test]
            fn a_guard_gets_dropped_while_a_panic_unwinds() {
                let map = $lockable_type::<Key, String>::new();

                assert_panics_because_the_map_is_poisoned(|| {
                    let _guard = map
                        .blocking_lock(Key(1), SyncLimit::no_limit())
                        .infallible_unwrap();
                    poison(&map);
                    // This panics, and the guard gets dropped while that panic unwinds
                    map.num_entries_or_locked();
                });
            }

            #[test]
            fn a_waiting_lock_request_gets_dropped_while_a_panic_unwinds() {
                let map = $lockable_type::<Key, String>::new();
                let guard = map
                    .blocking_lock(Key(1), SyncLimit::no_limit())
                    .infallible_unwrap();

                assert_panics_because_the_map_is_poisoned(|| {
                    let mut lock_request = Box::pin(map.async_lock(Key(1), AsyncLimit::no_limit()));
                    let mut context = Context::from_waker(Waker::noop());
                    assert!(lock_request.as_mut().poll(&mut context).is_pending());
                    poison(&map);
                    // This panics, and the lock request gets dropped while that panic unwinds
                    map.num_entries_or_locked();
                });

                // Dropping the guard would panic
                std::mem::forget(guard);
            }
        }
    };
}

instantiate_tests!(LockableHashMap, lockable_hash_map);
#[cfg(feature = "lru")]
instantiate_tests!(LockableLruCache, lockable_lru_cache);

mod lock_pool {
    use super::*;

    fn poison(pool: &LockPool<Key>) {
        let result = catch_unwind(AssertUnwindSafe(|| {
            let _ = pool.blocking_lock(Key(-1));
        }));
        assert!(result.is_err(), "Key::hash didn't panic");
        assert_panics_because_the_map_is_poisoned(|| {
            pool.num_locked();
        });
    }

    #[test]
    fn dropping_a_guard_that_nobody_waits_for() {
        let pool = LockPool::<Key>::new();
        let guard = pool.blocking_lock(Key(1));
        poison(&pool);

        assert_panics_because_the_map_is_poisoned(|| std::mem::drop(guard));
    }

    #[test]
    fn a_guard_gets_dropped_while_a_panic_unwinds() {
        let pool = LockPool::<Key>::new();

        assert_panics_because_the_map_is_poisoned(|| {
            let _guard = pool.blocking_lock(Key(1));
            poison(&pool);
            // This panics, and the guard gets dropped while that panic unwinds
            pool.num_locked();
        });
    }
}
