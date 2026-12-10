//! When a locking call with a `SoftLimit` drops the `on_evict` closure of that limit.
//!
//! The closure and what it owns are the user's, and dropping them is user code. A locking call must not
//! run it under the mutex around all entries of the map (below: under the mutex), which the call holds while
//! it deals with the limit and looks up its entry:
//!  - If the closure owns a guard of the same map, dropping that guard locks the mutex. The thread would hold
//!    that mutex already, so it would hang forever, and it would never release the mutex, so every other
//!    thread that uses the map would hang as well. The same goes for a lock request that waits and for a
//!    stream of `lock_all_entries` that waits for an entry.
//!  - If a destructor panicked there, the mutex could stay locked for good: Rust doesn't drop the value of a
//!    block or of a match arm when the destructor of one of its variables panics, and the lock on the mutex
//!    can be that value. The map wouldn't be poisoned, every later call on it would hang.
//!  - Whatever else a destructor does, no other thread could use the map in the meantime.
//!
//! The tests say when a call has to drop the closure: after it has unlocked the mutex, once it has its
//! reference to the entry in something that cleans up after it, and before it waits for the entry.
//!  - In the tests of the first part, `on_evict` never gets called. Each test exists once for each of the
//!    eight calls, and there is one control.
//!  - The module `other_paths` is about calls that end in another way: `on_evict` returns an error or panics,
//!    or the future of the call gets dropped.
//!  - The module `lru_cache` makes the eight calls on a `LockableLruCache`.
//!  - The modules `key_panics` and `key_panics_lru_cache` are about the calls in which a method of the key
//!    panics, on a `LockableHashMap` and on a `LockableLruCache`.

use futures::Stream;
use futures::executor::block_on;
use lockable::{AsyncLimit, InfallibleUnwrap, LockableHashMap, SyncLimit};
use std::future::Future;
use std::num::NonZeroUsize;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, mpsc};
use std::task::Context;
use std::time::Duration;

type Map = LockableHashMap<i64, String>;

const PANIC_MESSAGE: &str = "Destructor panicked on purpose";

/// Something that an `on_evict` closure owns
trait Owned {}
impl<T> Owned for T {}

/// One of the eight calls that take a limit. It locks the key with a `SoftLimit` that is far away and whose
/// `on_evict` owns the given object, and unlocks the key again if it got it.
type Call = for<'a> fn(&'a Arc<Map>, i64, Box<dyn Owned + 'a>);

fn max_entries() -> NonZeroUsize {
    NonZeroUsize::new(10).unwrap()
}

/// Defines the function for one of the calls that take a [SyncLimit], see [Call]
macro_rules! sync_call {
    ($call:ident, $map:ty) => {
        fn $call<'a>(map: &'a Arc<$map>, key: i64, owned: Box<dyn Owned + 'a>) {
            let guard = map
                .$call(
                    key,
                    SyncLimit::SoftLimit {
                        max_entries: max_entries(),
                        on_evict: move |_evicted| {
                            let _owned_by_the_closure = &owned;
                            Ok::<(), ()>(())
                        },
                    },
                )
                .unwrap();
            drop(guard);
        }
    };
}

/// Defines the function for one of the calls that take an [AsyncLimit], see [Call]
macro_rules! async_call {
    ($call:ident, $map:ty) => {
        fn $call<'a>(map: &'a Arc<$map>, key: i64, owned: Box<dyn Owned + 'a>) {
            let guard = block_on(map.$call(
                key,
                AsyncLimit::SoftLimit {
                    max_entries: max_entries(),
                    on_evict: move |_evicted| {
                        let _owned_by_the_closure = &owned;
                        async { Ok::<(), ()>(()) }
                    },
                },
            ))
            .unwrap();
            drop(guard);
        }
    };
}

sync_call!(blocking_lock, Map);
sync_call!(blocking_lock_owned, Map);
sync_call!(try_lock, Map);
sync_call!(try_lock_owned, Map);
async_call!(async_lock, Map);
async_call!(async_lock_owned, Map);
async_call!(try_lock_async, Map);
async_call!(try_lock_owned_async, Map);

#[derive(Debug, PartialEq, Eq)]
enum Outcome<R> {
    Returned(R),
    Panicked,
    Hangs,
}

/// How long an object that looks at the map when it gets dropped waits for the thread that it starts for that.
/// This is shorter than the ten seconds that [outcome_of] waits for a call, so that a test can tell a call that
/// drops the closure while the mutex around all entries is locked from a call that hangs.
const TIME_TO_LOOK_AT_THE_MAP: Duration = Duration::from_secs(5);

/// Runs `scenario` in a thread of its own and says whether it came back
fn outcome_of<R: Send + 'static>(scenario: impl FnOnce() -> R + Send + 'static) -> Outcome<R> {
    let (sender, receiver) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = sender.send(scenario());
    });
    match receiver.recv_timeout(Duration::from_secs(10)) {
        Ok(result) => Outcome::Returned(result),
        Err(mpsc::RecvTimeoutError::Disconnected) => Outcome::Panicked,
        Err(mpsc::RecvTimeoutError::Timeout) => Outcome::Hangs,
    }
}

/// The message of the panic that came out of a call, if one did. It is empty if the payload of the panic isn't
/// a `String`.
fn panic_message_of(result: std::thread::Result<()>) -> Option<String> {
    result.err().map(|payload| {
        payload
            .downcast_ref::<String>()
            .cloned()
            .unwrap_or_default()
    })
}

/// The closure owns a guard for key 1, the call is for key 2.
/// A call that drops the closure under the mutex hangs.
fn closure_owns_a_guard_for_another_key(call: Call) {
    let outcome = outcome_of(move || {
        let map = Arc::new(Map::new());
        let guard_for_key_1 = map
            .blocking_lock_owned(1, SyncLimit::no_limit())
            .infallible_unwrap();
        call(&map, 2, Box::new(guard_for_key_1));
        assert_eq!(0, map.num_entries_or_locked());
    });
    assert_eq!(Outcome::Returned(()), outcome);
}

/// The closure owns the guard for the key that the call is for. Once the call has dealt with the limit, it
/// doesn't need the closure anymore, so it has to drop it before it waits for the key.
/// A call that drops the closure under the mutex hangs, and so does a call that waits for the key first.
fn closure_owns_the_guard_for_the_same_key(call: Call) {
    let outcome = outcome_of(move || {
        let map = Arc::new(Map::new());
        let guard_for_key_1 = map
            .blocking_lock_owned(1, SyncLimit::no_limit())
            .infallible_unwrap();
        call(&map, 1, Box::new(guard_for_key_1));
        assert_eq!(0, map.num_entries_or_locked());
    });
    assert_eq!(Outcome::Returned(()), outcome);
}

/// The closure owns a lock request that waits for key 1, the call is for key 2.
/// A call that drops the closure under the mutex hangs.
fn closure_owns_a_lock_request_that_waits(call: Call) {
    let outcome = outcome_of(move || {
        let map = Arc::new(Map::new());
        let guard_for_key_1 = map
            .blocking_lock(1, SyncLimit::no_limit())
            .infallible_unwrap();
        let mut request_for_key_1 = Box::pin(map.async_lock(1, AsyncLimit::no_limit()));
        let waker = futures::task::noop_waker();
        let is_waiting = request_for_key_1
            .as_mut()
            .poll(&mut Context::from_waker(&waker))
            .is_pending();
        assert!(is_waiting);

        call(&map, 2, Box::new(request_for_key_1));

        drop(guard_for_key_1);
        assert_eq!(0, map.num_entries_or_locked());
    });
    assert_eq!(Outcome::Returned(()), outcome);
}

/// The closure owns a `lock_all_entries` stream that waits for key 1, the call is for key 2.
/// A call that drops the closure under the mutex hangs.
fn closure_owns_a_stream_that_waits(call: Call) {
    let outcome = outcome_of(move || {
        let map = Arc::new(Map::new());
        let mut guard_for_key_1 = map
            .blocking_lock(1, SyncLimit::no_limit())
            .infallible_unwrap();
        guard_for_key_1.insert(String::from("Value"));
        let mut stream = Box::pin(block_on(map.lock_all_entries()));
        let waker = futures::task::noop_waker();
        let is_waiting = stream
            .as_mut()
            .poll_next(&mut Context::from_waker(&waker))
            .is_pending();
        assert!(is_waiting);

        call(&map, 2, Box::new(stream));

        drop(guard_for_key_1);
        assert_eq!(1, map.num_entries_or_locked());
    });
    assert_eq!(Outcome::Returned(()), outcome);
}

/// When it gets dropped, it lets another thread use the map and reports whether that thread got its answer
/// within [TIME_TO_LOOK_AT_THE_MAP]. `num_entries_or_locked` locks the mutex around all entries, so if it
/// doesn't answer, somebody holds that mutex, or the mutex is poisoned (the other thread panics then, and this
/// reports `false` at once). In the tests that use this, nothing poisons the mutex.
struct UsesTheMapWhenDropped {
    map: Arc<Map>,
    report_whether_the_map_was_usable: mpsc::Sender<bool>,
}

impl Drop for UsesTheMapWhenDropped {
    fn drop(&mut self) {
        let map = Arc::clone(&self.map);
        let (sender, receiver) = mpsc::channel();
        std::thread::spawn(move || {
            let _ = sender.send(map.num_entries_or_locked());
        });
        let map_was_usable = receiver.recv_timeout(TIME_TO_LOOK_AT_THE_MAP).is_ok();
        let _ = self.report_whether_the_map_was_usable.send(map_was_usable);
    }
}

/// Control: what [UsesTheMapWhenDropped] reports when no call is involved
#[test]
fn control_object_dropped_outside_of_a_call() {
    let map = Arc::new(Map::new());
    let (sender, receiver) = mpsc::channel();
    drop(UsesTheMapWhenDropped {
        map: Arc::clone(&map),
        report_whether_the_map_was_usable: sender,
    });
    assert_eq!(Ok(true), receiver.try_recv());
}

/// Other threads can use the map while the closure gets dropped.
fn map_is_usable_while_the_closure_gets_dropped(call: Call) {
    let outcome = outcome_of(move || {
        let map = Arc::new(Map::new());
        let (sender, receiver) = mpsc::channel();
        let owned = UsesTheMapWhenDropped {
            map: Arc::clone(&map),
            report_whether_the_map_was_usable: sender,
        };
        call(&map, 2, Box::new(owned));
        receiver.try_recv()
    });
    assert_eq!(
        Outcome::Returned(Ok(true)),
        outcome,
        "`Ok(false)`: the closure got dropped while the mutex around all entries was locked. `Err(Empty)`: it didn't get dropped. `Hangs`: the call didn't come back.",
    );
}

struct PanicsWhenDropped;

impl Drop for PanicsWhenDropped {
    fn drop(&mut self) {
        panic!("{PANIC_MESSAGE}");
    }
}

/// The destructor of something that the closure owns panics. The panic comes out of the call, and the map
/// still works afterwards and has the entries it had before.
///  - For a new key, the call has to have its reference to the entry in a guard when it drops the closure.
///    Otherwise an entry without a value stays behind.
///  - For a key that has a value, nothing stays behind either way. There the test checks that the mutex around
///    all entries is free when the destructor panics, and that the key isn't left locked.
///
/// If the destructor panics under the mutex, the map can't be used anymore: every call on it hangs.
fn destructor_of_what_the_closure_owns_panics(call: Call, key_has_a_value: bool) {
    let map = Arc::new(Map::new());
    if key_has_a_value {
        map.blocking_lock(2, SyncLimit::no_limit())
            .infallible_unwrap()
            .insert(String::from("Value"));
    }
    let expected_num_entries = if key_has_a_value { 1 } else { 0 };
    let expected_value = key_has_a_value.then(|| String::from("Value"));

    let came_out_of_the_call = {
        let map = Arc::clone(&map);
        outcome_of(move || {
            panic_message_of(catch_unwind(AssertUnwindSafe(|| {
                call(&map, 2, Box::new(PanicsWhenDropped));
            })))
        })
    };
    assert_eq!(
        Outcome::Returned(Some(String::from(PANIC_MESSAGE))),
        came_out_of_the_call,
        "`Hangs`: the call didn't come back.",
    );

    let num_entries = {
        let map = Arc::clone(&map);
        outcome_of(move || map.num_entries_or_locked())
    };
    assert_eq!(
        Outcome::Returned(expected_num_entries),
        num_entries,
        "`Returned(1)` for a new key: the call left an entry without a value behind. `Hangs`: the mutex around all entries is still locked. `Panicked`: the map is poisoned.",
    );
    let guard = map
        .try_lock(2, SyncLimit::no_limit())
        .infallible_unwrap()
        .expect("The key is still locked");
    assert_eq!(expected_value.as_ref(), guard.value());
}

/// The key of the call has an entry without a value, because the closure owns the guard for it. The closure
/// also owns something whose destructor panics, and that gets dropped after the guard. A call that waits for
/// its key (`blocking_lock`, `async_lock`) then has the last reference to an entry without a value when the
/// panic comes, and it has to remove the entry.
/// A call that drops the closure under the mutex hangs.
fn destructor_panics_after_the_closure_dropped_the_guard_for_the_same_key(call: Call) {
    let outcome = outcome_of(move || {
        let map = Arc::new(Map::new());
        let guard_for_key_1 = map
            .blocking_lock_owned(1, SyncLimit::no_limit())
            .infallible_unwrap();
        // The fields of a tuple get dropped in their order
        let owned = (guard_for_key_1, PanicsWhenDropped);
        let result = catch_unwind(AssertUnwindSafe(|| call(&map, 1, Box::new(owned))));
        (panic_message_of(result), map.num_entries_or_locked())
    });
    assert_eq!(
        Outcome::Returned((Some(String::from(PANIC_MESSAGE)), 0)),
        outcome,
        "(the panic that came out of the call, the number of entries afterwards). 1 entry: the call left an entry without a value behind that nobody has a reference to.",
    );
}

macro_rules! tests_for {
    ($call:ident) => {
        mod $call {
            #[test]
            fn closure_owns_a_guard_for_another_key() {
                super::closure_owns_a_guard_for_another_key(super::$call);
            }

            #[test]
            fn closure_owns_the_guard_for_the_same_key() {
                super::closure_owns_the_guard_for_the_same_key(super::$call);
            }

            #[test]
            fn closure_owns_a_lock_request_that_waits() {
                super::closure_owns_a_lock_request_that_waits(super::$call);
            }

            #[test]
            fn closure_owns_a_stream_that_waits() {
                super::closure_owns_a_stream_that_waits(super::$call);
            }

            #[test]
            fn map_is_usable_while_the_closure_gets_dropped() {
                super::map_is_usable_while_the_closure_gets_dropped(super::$call);
            }

            #[test]
            fn destructor_of_what_the_closure_owns_panics_for_a_new_key() {
                super::destructor_of_what_the_closure_owns_panics(super::$call, false);
            }

            #[test]
            fn destructor_of_what_the_closure_owns_panics_for_a_key_with_a_value() {
                super::destructor_of_what_the_closure_owns_panics(super::$call, true);
            }

            #[test]
            fn destructor_panics_after_the_closure_dropped_the_guard_for_the_same_key() {
                super::destructor_panics_after_the_closure_dropped_the_guard_for_the_same_key(
                    super::$call,
                );
            }
        }
    };
}

tests_for!(blocking_lock);
tests_for!(blocking_lock_owned);
tests_for!(try_lock);
tests_for!(try_lock_owned);
tests_for!(async_lock);
tests_for!(async_lock_owned);
tests_for!(try_lock_async);
tests_for!(try_lock_owned_async);

/// Calls that end in another way than the ones above: `on_evict` returns an error, `on_evict` or its future
/// panics, or the future of the call gets dropped before it is done. In each test the closure owns the guard
/// for key 3, so the thread hangs if the closure gets dropped under the mutex.
///
/// A locking call that drops the closure under the mutex once it is done with the limit still passes most of
/// these tests, because on these paths it doesn't get that far. (The two tests with a future that waits for
/// its key are the exception.) The tests are here so that these paths stay right.
mod other_paths {
    use super::{Map, Outcome, Owned, outcome_of};
    use futures::FutureExt;
    use futures::executor::block_on;
    use lockable::{AsyncLimit, InfallibleUnwrap, SyncLimit};
    use std::future::Future;
    use std::num::NonZeroUsize;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::pin::Pin;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::task::Context;

    const ERROR: &str = "on_evict failed on purpose";
    const ON_EVICT_PANIC_MESSAGE: &str = "on_evict panicked on purpose";

    #[derive(Clone, Copy, Debug)]
    enum OnEvict {
        ReturnsAnError,
        Panics,
        /// Only the async calls: the future that `on_evict` returns panics
        FuturePanics,
        /// Only the async calls: the future that `on_evict` returns keeps the evicted entries and never completes
        FutureIsPending,
    }

    fn one_entry() -> NonZeroUsize {
        NonZeroUsize::new(1).unwrap()
    }

    /// One of the eight calls, with a limit of one entry and an `on_evict` that owns the given object.
    /// It unlocks the key again if it got it.
    type Call = fn(&Arc<Map>, i64, Box<dyn Owned>, OnEvict) -> Result<(), &'static str>;
    type FutureOfCall<'a> = Pin<Box<dyn Future<Output = Result<(), &'static str>> + 'a>>;
    /// The future of one of the four async calls, see [Call]. Nobody has polled it yet.
    type AsyncCall = for<'a> fn(&'a Arc<Map>, i64, Box<dyn Owned>, OnEvict) -> FutureOfCall<'a>;

    /// Key 5 has a value, and key 3 is locked: the second value is its guard, for the closure to own. The
    /// limit of the calls is one entry, so a call for the new key 1 has to evict key 5 and calls `on_evict`.
    fn map_over_its_limit() -> (Arc<Map>, Box<dyn Owned>) {
        let map = Arc::new(Map::new());
        map.blocking_lock(5, SyncLimit::no_limit())
            .infallible_unwrap()
            .insert(String::from("Value 5"));
        let guard_for_key_3 = map
            .blocking_lock_owned(3, SyncLimit::no_limit())
            .infallible_unwrap();
        (map, Box::new(guard_for_key_3))
    }

    /// `on_evict` returns an error or panics. The call has to hand that on, and afterwards the map has to be
    /// usable and to have one entry: key 5 (`on_evict` didn't remove it), not key 3 (its guard is gone), not
    /// key 1 (the call didn't get that far).
    fn on_evict_fails(call: Call, on_evict: OnEvict, expected: &'static str) {
        let outcome = outcome_of(move || {
            let (map, owned) = map_over_its_limit();
            let result = catch_unwind(AssertUnwindSafe(|| call(&map, 1, owned, on_evict)));
            let came_out = match result {
                Ok(Ok(())) => String::from("the call returned without an error"),
                Ok(Err(error)) => String::from(error),
                Err(payload) => payload
                    .downcast_ref::<String>()
                    .cloned()
                    .unwrap_or_default(),
            };
            (came_out, map.keys_with_entries_or_locked())
        });
        assert_eq!(
            Outcome::Returned((String::from(expected), vec![5])),
            outcome,
            "(what came out of the call, the keys that have an entry afterwards)",
        );
    }

    /// The future of the call gets dropped before anybody polled it. Nothing of the call has run then, so this
    /// only fails if a call starts to work before its future gets polled.
    fn future_gets_dropped_before_its_first_poll(future_of: AsyncCall) {
        let outcome = outcome_of(move || {
            let (map, owned) = map_over_its_limit();
            let future = future_of(&map, 1, owned, OnEvict::Panics);
            drop(future);
            map.num_entries_or_locked()
        });
        assert_eq!(Outcome::Returned(1), outcome);
    }

    /// The future of the call gets dropped while it waits for the future of `on_evict`.
    fn future_gets_dropped_inside_on_evict(future_of: AsyncCall) {
        let outcome = outcome_of(move || {
            let (map, owned) = map_over_its_limit();
            let mut future = future_of(&map, 1, owned, OnEvict::FutureIsPending);
            let waker = futures::task::noop_waker();
            let is_waiting = future
                .as_mut()
                .poll(&mut Context::from_waker(&waker))
                .is_pending();
            drop(future);
            (is_waiting, map.num_entries_or_locked())
        });
        assert_eq!(Outcome::Returned((true, 1)), outcome);
    }

    struct SetsAFlagWhenDropped(Arc<AtomicBool>);

    impl Drop for SetsAFlagWhenDropped {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    /// Somebody else holds the lock for the key of the call, so the future of the call waits for it, and then
    /// gets dropped. The closure and the guard for key 3 that it owns have to be gone when the call starts to
    /// wait.
    /// With a call that drops the closure under the mutex, the first poll of the future hangs.
    fn future_gets_dropped_while_it_waits_for_its_key(future_of: AsyncCall) {
        let outcome = outcome_of(move || {
            let map = Arc::new(Map::new());
            let guard_for_key_1 = map
                .blocking_lock_owned(1, SyncLimit::no_limit())
                .infallible_unwrap();
            let guard_for_key_3 = map
                .blocking_lock_owned(3, SyncLimit::no_limit())
                .infallible_unwrap();
            let closure_is_gone = Arc::new(AtomicBool::new(false));
            let owned = (
                guard_for_key_3,
                SetsAFlagWhenDropped(Arc::clone(&closure_is_gone)),
            );
            // Both entries are locked, so there is nothing to evict and `on_evict` doesn't get called.
            let mut future = future_of(&map, 1, Box::new(owned), OnEvict::Panics);
            let waker = futures::task::noop_waker();
            let is_waiting = future
                .as_mut()
                .poll(&mut Context::from_waker(&waker))
                .is_pending();
            let closure_was_gone_while_it_waited = closure_is_gone.load(Ordering::SeqCst);
            let entries_while_it_waited = map.num_entries_or_locked();
            drop(future);
            let entries_after_the_drop = map.num_entries_or_locked();
            drop(guard_for_key_1);
            (
                is_waiting,
                closure_was_gone_while_it_waited,
                entries_while_it_waited,
                entries_after_the_drop,
                map.num_entries_or_locked(),
            )
        });
        assert_eq!(
            Outcome::Returned((true, true, 1, 1, 0)),
            outcome,
            "(the future waits, the closure was gone while it waited, the number of entries while it waited, after the future got dropped, and at the end)",
        );
    }

    macro_rules! sync_tests {
        ($call:ident) => {
            mod $call {
                use super::*;

                fn call(
                    map: &Arc<Map>,
                    key: i64,
                    owned: Box<dyn Owned>,
                    on_evict: OnEvict,
                ) -> Result<(), &'static str> {
                    map.$call(
                        key,
                        SyncLimit::SoftLimit {
                            max_entries: one_entry(),
                            on_evict: move |evicted: Vec<_>| {
                                let _owned_by_the_closure = &owned;
                                drop(evicted);
                                match on_evict {
                                    OnEvict::ReturnsAnError => Err(ERROR),
                                    _ => panic!("{ON_EVICT_PANIC_MESSAGE}"),
                                }
                            },
                        },
                    )
                    .map(drop)
                }

                #[test]
                fn on_evict_returns_an_error() {
                    on_evict_fails(call, OnEvict::ReturnsAnError, ERROR);
                }

                #[test]
                fn on_evict_panics() {
                    on_evict_fails(call, OnEvict::Panics, ON_EVICT_PANIC_MESSAGE);
                }
            }
        };
    }

    macro_rules! async_tests {
        ($call:ident) => {
            mod $call {
                use super::*;

                pub(super) fn future_of<'a>(
                    map: &'a Arc<Map>,
                    key: i64,
                    owned: Box<dyn Owned>,
                    on_evict: OnEvict,
                ) -> FutureOfCall<'a> {
                    Box::pin(
                        map.$call(
                            key,
                            AsyncLimit::SoftLimit {
                                max_entries: one_entry(),
                                on_evict: move |evicted: Vec<_>| {
                                    let _owned_by_the_closure = &owned;
                                    if matches!(on_evict, OnEvict::Panics) {
                                        panic!("{ON_EVICT_PANIC_MESSAGE}");
                                    }
                                    async move {
                                        match on_evict {
                                            OnEvict::ReturnsAnError => {
                                                drop(evicted);
                                                Err(ERROR)
                                            }
                                            OnEvict::FutureIsPending => {
                                                let _evicted = evicted;
                                                std::future::pending::<Result<(), &'static str>>()
                                                    .await
                                            }
                                            _ => {
                                                drop(evicted);
                                                panic!("{ON_EVICT_PANIC_MESSAGE}")
                                            }
                                        }
                                    }
                                },
                            },
                        )
                        .map(|result| result.map(drop)),
                    )
                }

                fn call(
                    map: &Arc<Map>,
                    key: i64,
                    owned: Box<dyn Owned>,
                    on_evict: OnEvict,
                ) -> Result<(), &'static str> {
                    block_on(future_of(map, key, owned, on_evict))
                }

                #[test]
                fn on_evict_returns_an_error() {
                    on_evict_fails(call, OnEvict::ReturnsAnError, ERROR);
                }

                #[test]
                fn on_evict_panics() {
                    on_evict_fails(call, OnEvict::Panics, ON_EVICT_PANIC_MESSAGE);
                }

                #[test]
                fn future_of_on_evict_panics() {
                    on_evict_fails(call, OnEvict::FuturePanics, ON_EVICT_PANIC_MESSAGE);
                }

                #[test]
                fn future_gets_dropped_before_its_first_poll() {
                    super::future_gets_dropped_before_its_first_poll(future_of);
                }

                #[test]
                fn future_gets_dropped_inside_on_evict() {
                    super::future_gets_dropped_inside_on_evict(future_of);
                }
            }
        };
    }

    sync_tests!(blocking_lock);
    sync_tests!(blocking_lock_owned);
    sync_tests!(try_lock);
    sync_tests!(try_lock_owned);
    async_tests!(async_lock);
    async_tests!(async_lock_owned);
    async_tests!(try_lock_async);
    async_tests!(try_lock_owned_async);

    #[test]
    fn future_of_async_lock_gets_dropped_while_it_waits_for_its_key() {
        future_gets_dropped_while_it_waits_for_its_key(async_lock::future_of);
    }

    #[test]
    fn future_of_async_lock_owned_gets_dropped_while_it_waits_for_its_key() {
        future_gets_dropped_while_it_waits_for_its_key(async_lock_owned::future_of);
    }
}

/// The first scenario again, for the eight calls of a `LockableLruCache`. Both kinds of maps make these calls
/// with the same code. These tests only show that a call of the cache for a new key, far from the limit,
/// doesn't drop the closure under the mutex.
#[cfg(feature = "lru")]
mod lru_cache {
    use super::{Outcome, Owned, max_entries, outcome_of};
    use futures::executor::block_on;
    use lockable::{AsyncLimit, InfallibleUnwrap, LockableLruCache, SyncLimit};
    use std::sync::Arc;

    type Cache = LockableLruCache<i64, String>;

    type Call = for<'a> fn(&'a Arc<Cache>, i64, Box<dyn Owned + 'a>);

    sync_call!(blocking_lock, Cache);
    sync_call!(blocking_lock_owned, Cache);
    sync_call!(try_lock, Cache);
    sync_call!(try_lock_owned, Cache);
    async_call!(async_lock, Cache);
    async_call!(async_lock_owned, Cache);
    async_call!(try_lock_async, Cache);
    async_call!(try_lock_owned_async, Cache);

    /// The closure owns a guard for key 1, the call is for key 2.
    fn closure_owns_a_guard_for_another_key(call: Call) {
        let outcome = outcome_of(move || {
            let cache = Arc::new(Cache::new());
            let guard_for_key_1 = cache
                .blocking_lock_owned(1, SyncLimit::no_limit())
                .infallible_unwrap();
            call(&cache, 2, Box::new(guard_for_key_1));
            assert_eq!(0, cache.num_entries_or_locked());
        });
        assert_eq!(Outcome::Returned(()), outcome);
    }

    macro_rules! test_for {
        ($call:ident) => {
            mod $call {
                #[test]
                fn closure_owns_a_guard_for_another_key() {
                    super::closure_owns_a_guard_for_another_key(super::$call);
                }
            }
        };
    }

    test_for!(blocking_lock);
    test_for!(blocking_lock_owned);
    test_for!(try_lock);
    test_for!(try_lock_owned);
    test_for!(async_lock);
    test_for!(async_lock_owned);
    test_for!(try_lock_async);
    test_for!(try_lock_owned_async);
}

/// A method of the key panics inside the call: `K::hash`, `K::eq` or `K::clone`, in its first call, in its
/// second call and so on, until the call gets through without a panic. In these tests the call runs them while
/// it holds the mutex around all entries, and the panic then unwinds through that place. In each of these runs,
/// the closure has to get dropped exactly once, and not while that mutex is locked: on a panic, the unwinding
/// has to release the mutex before it drops the closure.
///
/// And no run may leave an entry without a value in the map. A call that dropped its limit, or let a method of
/// the key run, at a place where its reference to the entry isn't in an `EntryHandle` or a `Guard` yet, would
/// do that when it panics there: nobody would clean up the entry that it made for its key.
///
/// Here `on_evict` does get called, in the setups in which the map is at or over its limit, in the runs that
/// get that far. Each test is for one of the four calls and its `_owned` variant.
///
/// The macro makes these tests for one kind of map. Its last three arguments: in how many runs `K::hash`,
/// `K::eq` and `K::clone` have to panic inside of the call at least, see the end of
/// `closure_is_dropped_once_and_not_under_the_mutex`.
macro_rules! tests_with_a_key_whose_methods_panic {
    ($module:ident, $map:ident, $runs_of_hash:expr, $runs_of_eq:expr, $runs_of_clone:expr) => {
        mod $module {
            use super::{Outcome, Owned, TIME_TO_LOOK_AT_THE_MAP, outcome_of};
            use futures::executor::block_on;
            use lockable::{AsyncLimit, InfallibleUnwrap, SyncLimit};
            use std::any::Any;
            use std::cell::Cell;
            use std::hash::{Hash, Hasher};
            use std::num::NonZeroUsize;
            use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
            use std::sync::atomic::{AtomicUsize, Ordering};
            use std::sync::{Arc, Mutex, Once, mpsc};

            const KEY_PANIC_MESSAGE: &str = "Method of the key panicked on purpose";

            #[derive(Clone, Copy, Debug, PartialEq, Eq)]
            enum Method {
                Hash,
                Eq,
                Clone,
            }

            thread_local! {
                /// The method of [Key] that panics on this thread, and how many calls of it go through before
                static PANICS: Cell<Option<(Method, usize)>> = const { Cell::new(None) };
            }

            fn called(method: Method) {
                PANICS.with(|panics| {
                    if let Some((panicking_method, calls_before_the_panic)) = panics.get()
                        && panicking_method == method
                    {
                        if calls_before_the_panic == 0 {
                            panics.set(None);
                            panic!("{KEY_PANIC_MESSAGE}: {method:?}");
                        }
                        panics.set(Some((panicking_method, calls_before_the_panic - 1)));
                    }
                });
            }

            #[derive(Debug)]
            struct Key(i64);

            impl Hash for Key {
                fn hash<H: Hasher>(&self, state: &mut H) {
                    called(Method::Hash);
                    self.0.hash(state);
                }
            }

            impl PartialEq for Key {
                fn eq(&self, other: &Self) -> bool {
                    called(Method::Eq);
                    self.0 == other.0
                }
            }

            impl Eq for Key {}

            impl Clone for Key {
                fn clone(&self) -> Self {
                    called(Method::Clone);
                    Key(self.0)
                }
            }

            type Map = lockable::$map<Key, String>;

            /// The name of the threads that [LooksAtTheMapWhenDropped] starts
            const THREAD_THAT_LOOKS_AT_THE_MAP: &str = "looks at the map";

            /// The panics of [Key] are expected, hundreds of them, and so are the panics of the threads that look at
            /// a poisoned map for [LooksAtTheMapWhenDropped]. Don't print them. With `RUST_BACKTRACE` set, printing
            /// one takes so long on a busy machine that [LooksAtTheMapWhenDropped] could give up waiting for its
            /// thread.
            fn dont_print_the_expected_panics() {
                static ONCE: Once = Once::new();
                ONCE.call_once(|| {
                    let print = std::panic::take_hook();
                    std::panic::set_hook(Box::new(move |panic_info| {
                        let payload = panic_info.payload();
                        let is_from_the_key = payload
                            .downcast_ref::<String>()
                            .is_some_and(|message| message.starts_with(KEY_PANIC_MESSAGE));
                        let is_from_a_look_at_a_poisoned_map = is_about_the_poisoned_mutex(payload)
                            && std::thread::current().name() == Some(THREAD_THAT_LOOKS_AT_THE_MAP);
                        if !is_from_the_key && !is_from_a_look_at_a_poisoned_map {
                            print(panic_info);
                        }
                    }));
                });
            }

            /// The state of the mutex around all entries
            #[derive(Clone, Copy, Debug, PartialEq, Eq)]
            enum MapWideMutex {
                Free,
                FreeAndPoisoned,
                /// Free, and the call that locked it panicked with something else than the message about a poisoned
                /// mutex. With the `slow_assertions` feature, that is the map's own check of its entries.
                FreeAndTheMapIsBroken,
                Locked,
            }

            /// Whether a panic that came out of a call on the map is the one about its poisoned mutex
            fn is_about_the_poisoned_mutex(payload: &(dyn Any + Send)) -> bool {
                payload
                    .downcast_ref::<String>()
                    .is_some_and(|message| message.contains("is poisoned"))
            }

            /// When it gets dropped, it lets another thread call `num_entries_or_locked`, which locks the mutex around
            /// all entries, and writes down what that thread found.
            struct LooksAtTheMapWhenDropped {
                map: Arc<Map>,
                seen: Arc<Mutex<Vec<MapWideMutex>>>,
            }

            impl Drop for LooksAtTheMapWhenDropped {
                fn drop(&mut self) {
                    let map = Arc::clone(&self.map);
                    let (sender, receiver) = mpsc::channel();
                    let look_at_the_map = move || {
                        let seen = match catch_unwind(AssertUnwindSafe(|| map.num_entries_or_locked())) {
                            Ok(_) => MapWideMutex::Free,
                            Err(payload) if is_about_the_poisoned_mutex(&*payload) => {
                                MapWideMutex::FreeAndPoisoned
                            }
                            Err(_) => MapWideMutex::FreeAndTheMapIsBroken,
                        };
                        drop(map);
                        let _ = sender.send(seen);
                    };
                    std::thread::Builder::new()
                        .name(String::from(THREAD_THAT_LOOKS_AT_THE_MAP))
                        .spawn(look_at_the_map)
                        .unwrap();
                    let seen = receiver
                        .recv_timeout(TIME_TO_LOOK_AT_THE_MAP)
                        .unwrap_or(MapWideMutex::Locked);
                    self.seen.lock().unwrap().push(seen);
                }
            }

            #[derive(Clone, Copy, Debug)]
            enum Call {
                BlockingLock,
                BlockingLockOwned,
                TryLock,
                TryLockOwned,
                AsyncLock,
                AsyncLockOwned,
                TryLockAsync,
                TryLockOwnedAsync,
            }

            /// The keys that have a value before the call, the key of the call, and the limit of the call
            #[derive(Clone, Copy, Debug)]
            struct Setup {
                name: &'static str,
                keys_with_values: &'static [i64],
                key: i64,
                max_entries: usize,
            }

            const SETUPS: [Setup; 6] = [
                Setup {
                    name: "new key, empty map",
                    keys_with_values: &[],
                    key: 1,
                    max_entries: 100,
                },
                Setup {
                    name: "new key, far from the limit",
                    keys_with_values: &[5, 6],
                    key: 1,
                    max_entries: 100,
                },
                Setup {
                    name: "key with a value, far from the limit",
                    keys_with_values: &[1, 5, 6],
                    key: 1,
                    max_entries: 100,
                },
                Setup {
                    name: "new key, at the limit",
                    keys_with_values: &[5, 6],
                    key: 1,
                    max_entries: 2,
                },
                Setup {
                    name: "key with a value, over the limit",
                    keys_with_values: &[1, 5, 6],
                    key: 1,
                    max_entries: 2,
                },
                // With Rust 1.100, the hash table of a `HashMap` has room for three entries at first. For the
                // fourth one it makes a larger table and hashes the keys that it has again.
                Setup {
                    name: "new key, the fourth entry",
                    keys_with_values: &[5, 6, 7],
                    key: 1,
                    max_entries: 100,
                },
            ];

            /// What a call returned
            fn returned<'a, T: 'a>(value: T) -> Box<dyn Owned + 'a> {
                Box::new(value)
            }

            /// How many entries of the map are locked or have no value. `None` if the mutex around all entries is
            /// poisoned. Any other panic of the map comes out of this: with the `slow_assertions` feature, the map
            /// checks its entries itself and panics if one of them has no value and nobody has a reference to it.
            fn num_entries_that_are_locked_or_have_no_value(map: &Map) -> Option<usize> {
                let result = catch_unwind(AssertUnwindSafe(|| {
                    map.keys_with_entries_or_locked()
                        .into_iter()
                        .filter(|key| {
                            let guard = map
                                .try_lock(key.clone(), SyncLimit::no_limit())
                                .infallible_unwrap();
                            !guard.is_some_and(|guard| guard.value().is_some())
                        })
                        .count()
                }));
                match result {
                    Ok(num_entries) => Some(num_entries),
                    Err(payload) if is_about_the_poisoned_mutex(&*payload) => None,
                    Err(payload) => resume_unwind(payload),
                }
            }

            /// One call, in which `method` panics after `calls_before_the_panic` calls that go through.
            /// Returns whether the method panicked in the call, what the object that the closure owns saw when it
            /// got dropped, how often the call has called `on_evict`, and what
            /// [num_entries_that_are_locked_or_have_no_value] says about the map after the call.
            fn run(
                call: Call,
                setup: Setup,
                method: Method,
                calls_before_the_panic: usize,
            ) -> (bool, Vec<MapWideMutex>, usize, Option<usize>) {
                let map = Arc::new(Map::new());
                for key in setup.keys_with_values {
                    map.blocking_lock(Key(*key), SyncLimit::no_limit())
                        .infallible_unwrap()
                        .insert(format!("Value {key}"));
                }
                let seen = Arc::new(Mutex::new(Vec::new()));
                let owned = LooksAtTheMapWhenDropped {
                    map: Arc::clone(&map),
                    seen: Arc::clone(&seen),
                };
                let max_entries = NonZeroUsize::new(setup.max_entries).unwrap();
                let key = Key(setup.key);
                let num_calls_of_on_evict = Arc::new(AtomicUsize::new(0));
                let on_evict_got_called = Arc::clone(&num_calls_of_on_evict);

                macro_rules! sync_limit {
                    () => {
                        SyncLimit::SoftLimit {
                            max_entries,
                            on_evict: move |evicted: Vec<_>| {
                                let _owned_by_the_closure = &owned;
                                on_evict_got_called.fetch_add(1, Ordering::SeqCst);
                                for mut entry in evicted {
                                    entry.remove();
                                }
                                Ok::<(), ()>(())
                            },
                        }
                    };
                }
                macro_rules! async_limit {
                    () => {
                        AsyncLimit::SoftLimit {
                            max_entries,
                            on_evict: move |evicted: Vec<_>| {
                                let _owned_by_the_closure = &owned;
                                on_evict_got_called.fetch_add(1, Ordering::SeqCst);
                                async move {
                                    for mut entry in evicted {
                                        entry.remove();
                                    }
                                    Ok::<(), ()>(())
                                }
                            },
                        }
                    };
                }

                PANICS.with(|panics| panics.set(Some((method, calls_before_the_panic))));
                let result = catch_unwind(AssertUnwindSafe(|| match call {
                    Call::BlockingLock => returned(map.blocking_lock(key, sync_limit!())),
                    Call::BlockingLockOwned => returned(map.blocking_lock_owned(key, sync_limit!())),
                    Call::TryLock => returned(map.try_lock(key, sync_limit!())),
                    Call::TryLockOwned => returned(map.try_lock_owned(key, sync_limit!())),
                    Call::AsyncLock => returned(block_on(map.async_lock(key, async_limit!()))),
                    Call::AsyncLockOwned => returned(block_on(map.async_lock_owned(key, async_limit!()))),
                    Call::TryLockAsync => returned(block_on(map.try_lock_async(key, async_limit!()))),
                    Call::TryLockOwnedAsync => {
                        returned(block_on(map.try_lock_owned_async(key, async_limit!())))
                    }
                }));
                // From here on the methods of the key don't panic anymore. Dropping the guard that the call returned
                // calls `K::hash` and `K::eq` too if the key has no value, and the runs are only about panics inside
                // of the call.
                PANICS.with(|panics| panics.set(None));
                let method_panicked = match result {
                    Ok(returned) => {
                        drop(returned);
                        false
                    }
                    Err(payload) => {
                        let is_from_the_key = payload
                            .downcast_ref::<String>()
                            .is_some_and(|message| message.starts_with(KEY_PANIC_MESSAGE));
                        if !is_from_the_key {
                            // The call panicked on its own. Let the test fail with that.
                            resume_unwind(payload);
                        }
                        true
                    }
                };

                // The call is over and what it returned is gone. Nothing is locked anymore, and each entry that is
                // still in the map has to have a value.
                let num_entries_left_behind = num_entries_that_are_locked_or_have_no_value(&map);

                let seen = seen.lock().unwrap().clone();
                (
                    method_panicked,
                    seen,
                    num_calls_of_on_evict.load(Ordering::SeqCst),
                    num_entries_left_behind,
                )
            }

            /// A locking call makes fewer calls of each method of the key than this, in each of the setups
            const MAX_CALLS_OF_A_METHOD: usize = 100;

            fn closure_is_dropped_once_and_not_under_the_mutex(calls: [Call; 2]) {
                dont_print_the_expected_panics();
                for call in calls {
                    for method in [Method::Hash, Method::Eq, Method::Clone] {
                        let mut num_runs_with_a_panic = 0;
                        for setup in SETUPS {
                            for calls_before_the_panic in 0.. {
                                assert!(
                                    calls_before_the_panic < MAX_CALLS_OF_A_METHOD,
                                    "{call:?}, {}: Key::{method:?} still panics in its call number {calls_before_the_panic}",
                                    setup.name,
                                );
                                let outcome =
                                    outcome_of(move || run(call, setup, method, calls_before_the_panic));
                                let Outcome::Returned((
                                    method_panicked,
                                    seen,
                                    num_calls_of_on_evict,
                                    num_entries_left_behind,
                                )) = outcome
                                else {
                                    panic!(
                                        "{call:?}, {}, Key::{method:?} panics after {calls_before_the_panic} calls: {outcome:?}",
                                        setup.name,
                                    );
                                };
                                assert!(
                                    matches!(
                                        seen[..],
                                        [MapWideMutex::Free | MapWideMutex::FreeAndPoisoned]
                                    ),
                                    "{call:?}, {}, Key::{method:?} panics after {calls_before_the_panic} calls (it panicked in the call: {method_panicked}). What the closure saw of the mutex around all entries, each time it got dropped: {seen:?}",
                                    setup.name,
                                );
                                // There is nothing to look at if the map is poisoned, and it is whenever the method
                                // panicked while the call held the mutex around all entries. With the
                                // `slow_assertions` feature, the map finds an entry that the call left behind
                                // before this does: the next call that locks the mutex fails its check of the
                                // entries. That is the call that the closure made when it got dropped, which then
                                // saw `FreeAndTheMapIsBroken` above, or the check of this test, which then panicked.
                                assert!(
                                    matches!(num_entries_left_behind, None | Some(0)),
                                    "{call:?}, {}, Key::{method:?} panics after {calls_before_the_panic} calls (it panicked in the call: {method_panicked}). Entries that are locked or have no value after the call: {num_entries_left_behind:?}",
                                    setup.name,
                                );
                                if !method_panicked {
                                    // The call makes fewer calls of that method than it takes to get to the panic.
                                    // It got through, so it has called `on_evict` if the map, with an entry for the
                                    // key of the call, had more entries than the limit allows, and `on_evict` has
                                    // removed the one entry that was too many.
                                    let key_is_new = !setup.keys_with_values.contains(&setup.key);
                                    let num_entries =
                                        setup.keys_with_values.len() + usize::from(key_is_new);
                                    let expected_calls = usize::from(num_entries > setup.max_entries);
                                    assert_eq!(
                                        expected_calls, num_calls_of_on_evict,
                                        "{call:?}, {}: the number of calls of `on_evict` in the run without a panic",
                                        setup.name,
                                    );
                                    break;
                                }
                                num_runs_with_a_panic += 1;
                            }
                        }
                        // Measured with Rust 1.100. For a `LockableHashMap`: 20 or 21 runs for `K::hash`, 9 to 12
                        // for `K::eq`, 25 for `K::clone`. For a `LockableLruCache`: 21 runs for `K::hash`, 8 for
                        // `K::clone`, and for `K::eq` 7 in 4682 of 4800 measurements and 8 to 26 in the 118
                        // others. The numbers that vary depend on the random seed of the hasher of the
                        // map. With either kind of map, the hash table now and then compares two different keys.
                        // And with a `LockableHashMap`, in the setup "key with a value, over the limit", the scan
                        // for an entry to evict looks up one more key when it comes to the entry of the key of
                        // the call first. If a method stopped panicking inside of the call, the test wouldn't
                        // test anything for it anymore.
                        let expected_at_least = match method {
                            Method::Hash => $runs_of_hash,
                            Method::Eq => $runs_of_eq,
                            Method::Clone => $runs_of_clone,
                        };
                        assert!(
                            num_runs_with_a_panic >= expected_at_least,
                            "{call:?}: Key::{method:?} panicked inside of the call in only {num_runs_with_a_panic} runs",
                        );
                    }
                }
            }

            #[test]
            fn blocking_lock() {
                closure_is_dropped_once_and_not_under_the_mutex([
                    Call::BlockingLock,
                    Call::BlockingLockOwned,
                ]);
            }

            #[test]
            fn try_lock() {
                closure_is_dropped_once_and_not_under_the_mutex([Call::TryLock, Call::TryLockOwned]);
            }

            #[test]
            fn async_lock() {
                closure_is_dropped_once_and_not_under_the_mutex([Call::AsyncLock, Call::AsyncLockOwned]);
            }

            #[test]
            fn try_lock_async() {
                closure_is_dropped_once_and_not_under_the_mutex([
                    Call::TryLockAsync,
                    Call::TryLockOwnedAsync,
                ]);
            }
        }
    };
}

tests_with_a_key_whose_methods_panic!(key_panics, LockableHashMap, 12, 6, 15);
#[cfg(feature = "lru")]
tests_with_a_key_whose_methods_panic!(key_panics_lru_cache, LockableLruCache, 12, 4, 5);
