//! A lock request that is in line behind a `lock_all_entries` stream waits forever if the stream gets dropped
//! and dropping one of the stream's own lock requests panics.
//!
//! A stream holds one lock request for each entry that somebody else had locked when it got to it, in a
//! `FuturesUnordered`. When the stream gets dropped, `FuturesUnordered` drops these requests one by one, and
//! if dropping one of them panics, it leaks the ones that it hasn't dropped yet (futures-util 0.3.34,
//! `Drop for FuturesUnordered`: "If there is a panic before this completes, we leak the queue"). The stream
//! has no `Drop` of its own. A leaked request keeps its place in line, and it keeps the lock if tokio has
//! handed it the lock or does so later. Nothing polls or drops it anymore, so whoever is in line behind it
//! waits forever: it doesn't get the lock, and it doesn't panic either.
//!
//! Dropping a lock request panics
//!  - if the map is poisoned and the thread isn't unwinding. That is intended, see tests/poisoned_map.rs. So
//!    on a poisoned map, a stream that waits for several entries leaks all of its requests but one.
//!  - if `K::hash` or `K::eq` panics in the cleanup of the request, which removes the entry if it has no value
//!    and nobody else references it.
//!
//! (It also panics if `K::drop` or the waker of the next request in line panics. Those aren't shown here.)
//!
//! Uses only the public API. Run with:
//!   cargo test --test requests_behind_a_dropped_stream_wait_forever

use futures::Stream;
use futures::executor::block_on;
#[cfg(feature = "lru")]
use lockable::LockableLruCache;
use lockable::{AsyncLimit, InfallibleUnwrap, LockableHashMap, SyncLimit};
use std::cell::Cell;
use std::future::Future;
use std::hash::{Hash, Hasher};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::pin::Pin;
use std::task::{Context, Poll, Waker};

thread_local! {
    static NEXT_HASH_PANICS: Cell<bool> = const { Cell::new(false) };
}

/// A key whose `Hash` panics if its number is negative, or if [NEXT_HASH_PANICS] is set
#[derive(Clone, PartialEq, Eq, Debug)]
struct Key(i64);

impl Hash for Key {
    fn hash<H: Hasher>(&self, state: &mut H) {
        if NEXT_HASH_PANICS.replace(false) || self.0 < 0 {
            panic!("Key::hash panicked on purpose");
        }
        self.0.hash(state);
    }
}

/// What became of a lock request that was in line behind the stream, once the stream and all guards are gone
#[derive(Debug, PartialEq, Eq)]
enum Request {
    GotTheLock,
    Panicked,
    /// Its key is locked, and no guard, lock request or stream exists that could unlock it
    WaitsForever,
}

fn outcome_of<F: Future>(request: &mut Pin<Box<F>>, context: &mut Context<'_>) -> Request {
    // Nothing happens between the polls. More than one of them only shows that polling again doesn't help.
    for _ in 0..3 {
        match catch_unwind(AssertUnwindSafe(|| request.as_mut().poll(context))) {
            Ok(Poll::Ready(guard)) => {
                // Dropping a guard panics if the map is poisoned
                std::mem::forget(guard);
                return Request::GotTheLock;
            }
            Ok(Poll::Pending) => {}
            Err(_) => return Request::Panicked,
        }
    }
    Request::WaitsForever
}

macro_rules! instantiate_tests {
    ($lockable_type:ident, $module_name:ident) => {
        mod $module_name {
            use super::*;

            type Map = $lockable_type<Key, String>;

            /// A stream that has gotten in line for all entries of the map, which somebody else has locked
            fn stream_that_waits<'a>(
                map: &'a Map,
                context: &mut Context<'_>,
            ) -> Pin<Box<impl Stream + 'a>> {
                let mut stream = Box::pin(block_on(map.lock_all_entries()));
                assert!(stream.as_mut().poll_next(context).is_pending());
                stream
            }

            /// Somebody holds `num_keys` keys. A stream waits for all of them, and behind the stream one more
            /// lock request for each key. Then the map gets poisoned (or not), the stream gets dropped, and
            /// the holders unlock.
            fn stream_gets_dropped(num_keys: i64, poison_the_map: bool) -> Vec<Request> {
                let map = Map::new();
                let mut context = Context::from_waker(Waker::noop());

                let guards: Vec<_> = (0..num_keys)
                    .map(|key| {
                        map.blocking_lock(Key(key), SyncLimit::no_limit())
                            .infallible_unwrap()
                    })
                    .collect();
                let stream = stream_that_waits(&map, &mut context);
                let mut requests: Vec<_> = (0..num_keys)
                    .map(|key| {
                        let mut request =
                            Box::pin(map.async_lock(Key(key), AsyncLimit::no_limit()));
                        assert!(request.as_mut().poll(&mut context).is_pending());
                        request
                    })
                    .collect();

                if poison_the_map {
                    // A locking call hashes its key while the map holds its mutex
                    let result = catch_unwind(AssertUnwindSafe(|| {
                        let _ = map.blocking_lock(Key(-1), SyncLimit::no_limit());
                    }));
                    assert!(result.is_err(), "Key::hash didn't panic");
                }

                // The stream gets dropped, on a thread that isn't unwinding
                let result = catch_unwind(AssertUnwindSafe(|| std::mem::drop(stream)));
                assert_eq!(poison_the_map, result.is_err());

                // The holders unlock. If the map is poisoned, that panics after it has unlocked the key.
                for guard in guards {
                    let result = catch_unwind(AssertUnwindSafe(|| std::mem::drop(guard)));
                    assert_eq!(poison_the_map, result.is_err());
                }

                let outcomes = requests
                    .iter_mut()
                    .map(|request| outcome_of(request, &mut context))
                    .collect();
                // Dropping a lock request panics if the map is poisoned
                std::mem::forget(requests);
                std::mem::forget(map);
                outcomes
            }

            /// Control: nothing panics
            #[test]
            fn stream_gets_dropped_on_a_healthy_map() {
                let outcomes = stream_gets_dropped(4, false);
                assert!(
                    outcomes
                        .iter()
                        .all(|request| *request == Request::GotTheLock),
                    "{outcomes:?}",
                );
            }

            /// At `5e4e2c2`, three of the four lock requests that were in line behind the stream wait forever.
            #[test]
            fn stream_gets_dropped_on_a_poisoned_map() {
                let outcomes = stream_gets_dropped(4, true);
                assert!(!outcomes.contains(&Request::WaitsForever), "{outcomes:?}");
            }

            /// Somebody holds keys 0 and 1, which have no values. A stream waits for both, and behind the
            /// stream one more lock request, for the key that the stream gets to first or second. The
            /// holders unlock, so tokio hands both locks to the stream. Then the stream gets dropped. The
            /// cleanup of its request for the other key removes that key's entry, and `Key::hash` panics in
            /// there.
            fn key_hash_panics_when_the_stream_gets_dropped(
                position_of_the_key_with_a_request_behind_the_stream: usize,
            ) -> Request {
                let map = Map::new();
                let mut context = Context::from_waker(Waker::noop());

                let guards: Vec<_> = (0..2)
                    .map(|key| {
                        map.blocking_lock(Key(key), SyncLimit::no_limit())
                            .infallible_unwrap()
                    })
                    .collect();
                // The order in which the stream goes through the keys
                let keys = map.keys_with_entries_or_locked();
                assert_eq!(2, keys.len());
                let stream = stream_that_waits(&map, &mut context);
                let key = keys[position_of_the_key_with_a_request_behind_the_stream].clone();
                let mut request = Box::pin(map.async_lock(key, AsyncLimit::no_limit()));
                assert!(request.as_mut().poll(&mut context).is_pending());

                // The stream doesn't get polled, so its requests keep the locks they get handed
                std::mem::drop(guards);

                NEXT_HASH_PANICS.set(true);
                let result = catch_unwind(AssertUnwindSafe(|| std::mem::drop(stream)));
                let hash_panicked = !NEXT_HASH_PANICS.replace(false);
                assert!(result.is_err() && hash_panicked);

                let outcome = outcome_of(&mut request, &mut context);
                std::mem::forget(request);
                std::mem::forget(map);
                outcome
            }

            /// Which of the stream's requests gets dropped first is up to `FuturesUnordered`, so this looks
            /// at both cases.
            /// At `5e4e2c2`, the lock request waits forever in one of them.
            #[test]
            fn key_hash_panics_in_the_cleanup_of_a_dropped_stream() {
                let outcomes = [
                    key_hash_panics_when_the_stream_gets_dropped(0),
                    key_hash_panics_when_the_stream_gets_dropped(1),
                ];
                assert!(!outcomes.contains(&Request::WaitsForever), "{outcomes:?}");
            }
        }
    };
}

instantiate_tests!(LockableHashMap, lockable_hash_map);
#[cfg(feature = "lru")]
instantiate_tests!(LockableLruCache, lockable_lru_cache);
