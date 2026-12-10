//! A third set of tests for the drop of the `on_evict` closure of a locking call, in combinations that
//! `on_evict_closure_dropped_under_the_map_wide_mutex.rs` (below: the first file; it says what the defect is)
//! and `on_evict_closure_dropped_on_more_paths.rs` (the second file) don't have: scenarios of those two files
//! that exist for a `LockableHashMap` only, here for a `LockableLruCache` too; a third call of `on_evict`; an
//! `on_evict` or a future of `on_evict` that panics in its second call, or after it was pending; a future of
//! `on_evict` that is pending and then returns an error; a key that has an entry, after a call of `on_evict`;
//! more of what can go wrong when there is nothing to evict; a map that gets poisoned while `on_evict`
//! runs; a call that is made while its thread unwinds from a panic; and `blocking_lock` inside a tokio
//! runtime.
//!
//! They were written in two reviews of the tests of the fix, next to wrong variants of the fix. The ones
//! that matter here are y01 to y21, y17b, z04, z05, z07, z08 and z13 of the first of these reviews, which
//! `wrong-variants-of-the-on_evict-fix-from-the-sixth-review.py` writes, and q02, q07, q02x, q02k and e01 to
//! e06 of the second, which `wrong-variants-of-the-on_evict-fix-from-the-seventh-review.py` writes. All of
//! them but z13 passed the tests of the fix of that time: with z13 the run of the second file never ended.
//! (Two unit tests of the crate failed with y17.) The comment of each scenario names the ones that it
//! notices. (Tests of the first file fail with y05, y13 and y15 by now, in `key_panics_lru_cache`: with y13
//! and y15 because the closure gets dropped while the mutex around all entries is locked, with y05 because
//! the handler of the variant in the async calls panics on a poisoned map.) Eight of them aren't named
//! here. y11, y12, y20, y21, e01 and e02 are about a lock or an unlock of the mutex around all entries that
//! panics, and q07 never drops the key of the call when such an unlock panics: unit tests of the fix notice
//! these seven. e03 is about a key of a `LockableLruCache` whose method panics, and `key_panics_lru_cache`
//! in the first file notices it.
//!
//! (1) to (4) are the four things that a locking call has to make sure of for its limit, as the second
//! file lists them.
//!
//! At `5e4e2c2`, 212 of the 348 tests fail: 196 with `Hangs`, and the 16 `key_hash_panics_inside_the_call`
//! tests because the closure got dropped while the mutex around all entries was locked. The 136 that pass
//! are the scenarios in which `on_evict` or its future returns an error or panics, in which the future of
//! the call gets dropped, and in which the map is or gets poisoned: the code at `5e4e2c2` is right on these
//! paths, and the tests are there for a fix that gets them wrong.
//!
//! Uses only the public API. Run with:
//!   cargo test --test on_evict_closure_dropped_in_more_combinations

use futures::FutureExt;
use futures::executor::block_on;
use lockable::{AsyncLimit, InfallibleUnwrap, LockableHashMap, SyncLimit};
use std::future::Future;
use std::num::NonZeroUsize;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::pin::Pin;
use std::sync::{Arc, mpsc};
use std::task::{Context, Poll};
use std::time::Duration;

const PANIC_MESSAGE: &str = "Destructor panicked on purpose";
const ON_EVICT_PANIC_MESSAGE: &str = "on_evict panicked on purpose";
const ERROR: &str = "on_evict failed on purpose";

/// Something that an `on_evict` closure owns
trait Owned {}
impl<T> Owned for T {}

struct PanicsWhenDropped;

impl Drop for PanicsWhenDropped {
    fn drop(&mut self) {
        panic!("{PANIC_MESSAGE}");
    }
}

/// What `on_evict` does in one of its calls
#[derive(Clone, Copy, Debug)]
enum Step {
    /// It removes the entries that it got
    Removes,
    /// It leaves the entries that it got in the map, so the locking call has to call `on_evict` again
    KeepsTheEntries,
    /// It leaves the entries that it got in the map and returns an error
    ReturnsAnError,
    /// It keeps the guards that it got. The closure owns them from then on, so the entries stay locked
    /// until the closure gets dropped.
    KeepsTheGuards,
    /// The closure panics. In the async calls that is before it has returned its future.
    Panics,
    /// Only the async calls: the future that the closure returned panics
    FuturePanics,
    /// Only the async calls: its future is pending once and returns an error when it gets polled again
    IsPendingOnceAndReturnsAnError,
    /// Only the async calls: its future is pending once and panics when it gets polled again
    IsPendingOnceAndPanics,
    /// Only the async calls: its future keeps the entries that it got and is pending forever
    IsPendingForever,
}

/// A future that is pending once
struct PendingOnce {
    was_polled: bool,
}

impl Future for PendingOnce {
    type Output = ();

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        if self.was_polled {
            Poll::Ready(())
        } else {
            self.was_polled = true;
            cx.waker().wake_by_ref();
            Poll::Pending
        }
    }
}

/// One of the eight calls: it locks the key with a `SoftLimit` of `max_entries` (the third argument) whose
/// `on_evict` owns the given object and does, in its n-th call, what the n-th step says. It unlocks the key
/// again if it got it.
type Call<M> = for<'a> fn(
    &'a Arc<M>,
    i64,
    usize,
    Box<dyn Owned + 'a>,
    &'static [Step],
) -> Result<(), &'static str>;

type FutureOfCall<'a> = Pin<Box<dyn Future<Output = Result<(), &'static str>> + 'a>>;
/// The future of one of the four async calls, see [Call]. Nobody has polled it yet.
type AsyncCall<M> =
    for<'a> fn(&'a Arc<M>, i64, usize, Box<dyn Owned + 'a>, &'static [Step]) -> FutureOfCall<'a>;

fn step(plan: &'static [Step], num_calls: &mut usize) -> Step {
    let step = *plan
        .get(*num_calls)
        .expect("on_evict got called more often than the test expects");
    *num_calls += 1;
    step
}

macro_rules! sync_call {
    ($call:ident, $map:ty) => {
        pub(super) fn $call<'a>(
            map: &'a Arc<$map>,
            key: i64,
            max_entries: usize,
            owned: Box<dyn Owned + 'a>,
            plan: &'static [Step],
        ) -> Result<(), &'static str> {
            let mut num_calls = 0;
            let mut kept = Vec::new();
            map.$call(
                key,
                SyncLimit::SoftLimit {
                    max_entries: NonZeroUsize::new(max_entries).unwrap(),
                    on_evict: move |evicted: Vec<_>| {
                        let _owned_by_the_closure = &owned;
                        match step(plan, &mut num_calls) {
                            Step::KeepsTheGuards => {
                                kept.extend(evicted);
                                Ok(())
                            }
                            Step::Removes => {
                                for mut entry in evicted {
                                    entry.remove();
                                }
                                Ok(())
                            }
                            Step::KeepsTheEntries => {
                                drop(evicted);
                                Ok(())
                            }
                            Step::ReturnsAnError => {
                                drop(evicted);
                                Err(ERROR)
                            }
                            Step::Panics => {
                                drop(evicted);
                                panic!("{ON_EVICT_PANIC_MESSAGE}")
                            }
                            Step::FuturePanics
                            | Step::IsPendingOnceAndReturnsAnError
                            | Step::IsPendingOnceAndPanics
                            | Step::IsPendingForever => {
                                unreachable!("Only the async calls")
                            }
                        }
                    },
                },
            )
            .map(drop)
        }
    };
}

macro_rules! async_call {
    ($call:ident, $future_of:ident, $map:ty) => {
        pub(super) fn $future_of<'a>(
            map: &'a Arc<$map>,
            key: i64,
            max_entries: usize,
            owned: Box<dyn Owned + 'a>,
            plan: &'static [Step],
        ) -> FutureOfCall<'a> {
            let mut num_calls = 0;
            let mut kept = Vec::new();
            Box::pin(
                map.$call(
                    key,
                    AsyncLimit::SoftLimit {
                        max_entries: NonZeroUsize::new(max_entries).unwrap(),
                        on_evict: move |evicted: Vec<_>| {
                            let _owned_by_the_closure = &owned;
                            let step = step(plan, &mut num_calls);
                            if matches!(step, Step::Panics) {
                                drop(evicted);
                                panic!("{ON_EVICT_PANIC_MESSAGE}");
                            }
                            let evicted = if matches!(step, Step::KeepsTheGuards) {
                                kept.extend(evicted);
                                Vec::new()
                            } else {
                                evicted
                            };
                            async move {
                                match step {
                                    Step::KeepsTheGuards => Ok(()),
                                    Step::Removes => {
                                        for mut entry in evicted {
                                            entry.remove();
                                        }
                                        Ok(())
                                    }
                                    Step::KeepsTheEntries => {
                                        drop(evicted);
                                        Ok(())
                                    }
                                    Step::ReturnsAnError => {
                                        drop(evicted);
                                        Err(ERROR)
                                    }
                                    Step::Panics => unreachable!("The closure has panicked"),
                                    Step::FuturePanics => {
                                        drop(evicted);
                                        panic!("{ON_EVICT_PANIC_MESSAGE}")
                                    }
                                    Step::IsPendingOnceAndReturnsAnError => {
                                        PendingOnce { was_polled: false }.await;
                                        drop(evicted);
                                        Err(ERROR)
                                    }
                                    Step::IsPendingOnceAndPanics => {
                                        PendingOnce { was_polled: false }.await;
                                        drop(evicted);
                                        panic!("{ON_EVICT_PANIC_MESSAGE}")
                                    }
                                    Step::IsPendingForever => {
                                        let _evicted = evicted;
                                        std::future::pending::<Result<(), &'static str>>().await
                                    }
                                }
                            }
                        },
                    },
                )
                .map(|result| result.map(drop)),
            )
        }

        pub(super) fn $call<'a>(
            map: &'a Arc<$map>,
            key: i64,
            max_entries: usize,
            owned: Box<dyn Owned + 'a>,
            plan: &'static [Step],
        ) -> Result<(), &'static str> {
            block_on($future_of(map, key, max_entries, owned, plan))
        }
    };
}

/// What the scenarios need of a map, so that they can run on both kinds
trait TestMap: Sized + Send + Sync + 'static {
    fn new_map() -> Arc<Self>;
    /// Locks the key and returns the guard
    fn guard_for(map: &Arc<Self>, key: i64) -> Box<dyn Owned>;
    /// Gives the key the value "Value"
    fn insert(&self, key: i64);
    fn num_entries(&self) -> usize;
    /// `None`: somebody holds the key. `Some(value)`: nobody does, and that is its value.
    fn value_of(&self, key: i64) -> Option<Option<String>>;
}

macro_rules! impl_test_map {
    ($map:ty) => {
        impl TestMap for $map {
            fn new_map() -> Arc<Self> {
                Arc::new(<$map>::new())
            }

            fn guard_for(map: &Arc<Self>, key: i64) -> Box<dyn Owned> {
                Box::new(
                    map.blocking_lock_owned(key, SyncLimit::no_limit())
                        .infallible_unwrap(),
                )
            }

            fn insert(&self, key: i64) {
                self.blocking_lock(key, SyncLimit::no_limit())
                    .infallible_unwrap()
                    .insert(String::from("Value"));
            }

            fn num_entries(&self) -> usize {
                self.num_entries_or_locked()
            }

            fn value_of(&self, key: i64) -> Option<Option<String>> {
                self.try_lock(key, SyncLimit::no_limit())
                    .infallible_unwrap()
                    .map(|guard| guard.value().cloned())
            }
        }
    };
}

#[derive(Debug, PartialEq, Eq)]
enum Outcome<R> {
    Returned(R),
    Panicked,
    Hangs,
}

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

/// What came out of a call that ran inside of `catch_unwind`
fn came_out(result: std::thread::Result<Result<(), &'static str>>) -> String {
    match result {
        Ok(Ok(())) => String::from("the call returned without an error"),
        Ok(Err(error)) => format!("error: {error}"),
        Err(payload) => {
            let message = payload.downcast_ref::<String>().cloned().or_else(|| {
                payload
                    .downcast_ref::<&str>()
                    .map(|message| message.to_string())
            });
            format!("panic: {}", message.unwrap_or_default())
        }
    }
}

/// (3) after `on_evict` got called, for a key that has an entry without a value. The closure owns the guard
/// for key 1, the key of the call, and something whose destructor panics, which gets dropped after the guard.
/// Key 5 has a value and the limit is one entry, so the call calls `on_evict`, which removes key 5. A call
/// that waits for its key (`blocking_lock`, `async_lock`) has the last reference to the entry of key 1 when
/// the panic comes, and has to remove the entry.
/// Notices y01, and y02 on the `LockableLruCache` (both in `blocking_lock`, `async_lock` and their `_owned`
/// variants).
fn on_evict_got_called_and_the_destructor_panics_after_the_closure_dropped_the_guard_for_the_same_key<
    M: TestMap,
>(
    call: Call<M>,
) {
    let outcome = outcome_of(move || {
        let map = M::new_map();
        map.insert(5);
        let guard_for_key_1 = M::guard_for(&map, 1);
        // The fields of a tuple get dropped in their order
        let owned = (guard_for_key_1, PanicsWhenDropped);
        let result = catch_unwind(AssertUnwindSafe(|| {
            call(&map, 1, 1, Box::new(owned), &[Step::Removes])
        }));
        (came_out(result), map.num_entries())
    });
    assert_eq!(
        Outcome::Returned((format!("panic: {PANIC_MESSAGE}"), 0)),
        outcome,
        "(what came out of the call, the number of entries afterwards). 1 entry: the call left an entry without a value behind that nobody has a reference to.",
    );
}

/// (3) after `on_evict` got called, for a key that has a value and that nobody holds: the destructor of
/// something that the closure owns panics. Keys 5 and 1 have values and the limit is one entry, so the call for
/// key 1 calls `on_evict`, which removes key 5. Afterwards key 1 has to be free and to have its value.
/// Notices z07 (`blocking_lock`, `async_lock` and their `_owned` variants), and y17, y17b and z08 on the
/// `LockableLruCache`.
fn on_evict_got_called_and_the_destructor_panics_for_a_key_with_a_value<M: TestMap>(call: Call<M>) {
    let outcome = outcome_of(move || {
        let map = M::new_map();
        map.insert(5);
        map.insert(1);
        let result = catch_unwind(AssertUnwindSafe(|| {
            call(&map, 1, 1, Box::new(PanicsWhenDropped), &[Step::Removes])
        }));
        (came_out(result), map.num_entries(), map.value_of(1))
    });
    assert_eq!(
        Outcome::Returned((
            format!("panic: {PANIC_MESSAGE}"),
            1,
            Some(Some(String::from("Value")))
        )),
        outcome,
        "(what came out of the call, the number of entries afterwards, the value of key 1 if nobody holds it)",
    );
}

/// (3) far from the limit, for a key that has an entry without a value: as above, but `on_evict` doesn't get
/// called. (`destructor_panics_after_the_closure_dropped_the_guard_for_the_same_key` of the first file,
/// which exists for the `LockableHashMap` only.)
/// Notices y02 on the `LockableLruCache` (`blocking_lock`, `async_lock` and their `_owned` variants).
fn destructor_panics_after_the_closure_dropped_the_guard_for_the_same_key<M: TestMap>(
    call: Call<M>,
) {
    let outcome = outcome_of(move || {
        let map = M::new_map();
        let guard_for_key_1 = M::guard_for(&map, 1);
        let owned = (guard_for_key_1, PanicsWhenDropped);
        let result = catch_unwind(AssertUnwindSafe(|| call(&map, 1, 10, Box::new(owned), &[])));
        (came_out(result), map.num_entries())
    });
    assert_eq!(
        Outcome::Returned((format!("panic: {PANIC_MESSAGE}"), 0)),
        outcome,
        "(what came out of the call, the number of entries afterwards)",
    );
}

/// (2) when `on_evict` gets called three times in one locking call. The closure owns the guard for key 3,
/// key 5 has a value, and the limit is two entries. `on_evict` leaves key 5 in the map in its first two calls
/// and removes it in its third one.
/// Notices y03.
fn on_evict_gets_called_three_times<M: TestMap>(call: Call<M>) {
    let outcome = outcome_of(move || {
        let map = M::new_map();
        map.insert(5);
        let guard_for_key_3 = M::guard_for(&map, 3);
        let plan = &[Step::KeepsTheEntries, Step::KeepsTheEntries, Step::Removes];
        let result = call(&map, 1, 2, guard_for_key_3, plan);
        (result, map.num_entries())
    });
    assert_eq!(Outcome::Returned((Ok(()), 0)), outcome);
}

/// (2) when `on_evict` or its future panics, in the n-th call of `on_evict` that the plan has. The closure owns
/// the guard for key 3, key 5 has a value, and the limit is two entries. Afterwards the map has key 5 and
/// nothing else.
/// With a plan of one step: `other_paths::*::on_evict_panics` and `future_of_on_evict_panics` of the first
/// file, which exist for the `LockableHashMap` only. Notices y15 on the `LockableLruCache` when it is the
/// future of `on_evict` that panics.
/// With a plan of two steps, the panic comes in the second call of `on_evict`. Notices y09, and z05, which is
/// y09 for the sync calls only.
/// When the closure itself panics in an async call (`Step::Panics`), that notices y14, on the `LockableLruCache`
/// with a plan of one step and on both kinds of maps with a plan of two steps.
/// When the future of `on_evict` is pending once and then panics (`Step::IsPendingOnceAndPanics`), that notices
/// y19, and y15 on the `LockableLruCache`.
/// Every one of these plans notices y05 on the `LockableLruCache`, except when the closure itself panics in an
/// async call.
fn on_evict_panics<M: TestMap>(call: Call<M>, plan: &'static [Step]) {
    let outcome = outcome_of(move || {
        let map = M::new_map();
        map.insert(5);
        let guard_for_key_3 = M::guard_for(&map, 3);
        let result = catch_unwind(AssertUnwindSafe(|| call(&map, 1, 2, guard_for_key_3, plan)));
        (came_out(result), map.num_entries(), map.value_of(5))
    });
    assert_eq!(
        Outcome::Returned((
            format!("panic: {ON_EVICT_PANIC_MESSAGE}"),
            1,
            Some(Some(String::from("Value")))
        )),
        outcome,
        "(what came out of the call, the number of entries afterwards, the value of key 5 if nobody holds it)",
    );
}

/// (3) when the map is over its limit and there is nothing to evict, for a new key. The only other entry is
/// key 3, and the closure owns the guard for it and something whose destructor panics. The limit is one entry.
/// The call has to have its reference to the new entry in a guard when the panic comes, so that the entry goes
/// away again.
/// Notices y07.
fn nothing_to_evict_and_the_destructor_panics_for_a_new_key<M: TestMap>(call: Call<M>) {
    let outcome = outcome_of(move || {
        let map = M::new_map();
        let guard_for_key_3 = M::guard_for(&map, 3);
        let owned = (guard_for_key_3, PanicsWhenDropped);
        let result = catch_unwind(AssertUnwindSafe(|| call(&map, 1, 1, Box::new(owned), &[])));
        (came_out(result), map.num_entries(), map.value_of(1))
    });
    assert_eq!(
        Outcome::Returned((format!("panic: {PANIC_MESSAGE}"), 0, Some(None))),
        outcome,
        "(what came out of the call, the number of entries afterwards, the value of key 1 if nobody holds it). 1 entry: the call left an entry without a value behind that nobody has a reference to.",
    );
}

/// (4) when the map is over its limit and there is nothing to evict. The closure owns the guards for key 1,
/// the key of the call, and for key 3. The limit is one entry. The call has to drop the closure before it
/// waits for key 1.
/// Notices y08 (`blocking_lock` and `blocking_lock_owned`; the first file has this path with a key that
/// somebody else holds for `async_lock` and `async_lock_owned` only), y18 (the four `try_lock` calls, which
/// return `None` here: this is (2) for them), and z04 (the six calls other than `async_lock` and
/// `async_lock_owned`: (2) for a key that has an entry).
fn nothing_to_evict_and_the_closure_owns_the_guard_for_the_same_key<M: TestMap>(call: Call<M>) {
    let outcome = outcome_of(move || {
        let map = M::new_map();
        let guard_for_key_1 = M::guard_for(&map, 1);
        let guard_for_key_3 = M::guard_for(&map, 3);
        let owned = (guard_for_key_1, guard_for_key_3);
        let result = call(&map, 1, 1, Box::new(owned), &[]);
        (result, map.num_entries())
    });
    assert_eq!(Outcome::Returned((Ok(()), 0)), outcome);
}

/// (2) when the future of `on_evict` is pending once and then returns an error. The closure owns the guard for
/// key 3, key 5 has a value, and the limit is two entries. Afterwards the map has key 5 and nothing else.
/// Notices y04, and y16 on the `LockableLruCache`.
fn future_of_on_evict_is_pending_once_and_returns_an_error<M: TestMap>(call: Call<M>) {
    let outcome = outcome_of(move || {
        let map = M::new_map();
        map.insert(5);
        let guard_for_key_3 = M::guard_for(&map, 3);
        let plan = &[Step::IsPendingOnceAndReturnsAnError];
        let result = call(&map, 1, 2, guard_for_key_3, plan);
        (result, map.num_entries(), map.value_of(5))
    });
    assert_eq!(
        Outcome::Returned((Err(ERROR), 1, Some(Some(String::from("Value"))))),
        outcome
    );
}

/// (2) when `on_evict` returns an error in its first call. The closure owns the guard for key 3, key 5 has a
/// value, and the limit is two entries. Afterwards the map has key 5 and nothing else.
/// (`other_paths::*::on_evict_returns_an_error` of the first file, which exists for the `LockableHashMap`
/// only; the second file has an error in the second call for both kinds of maps.)
/// Notices y16 on the `LockableLruCache`.
fn on_evict_returns_an_error<M: TestMap>(call: Call<M>) {
    let outcome = outcome_of(move || {
        let map = M::new_map();
        map.insert(5);
        let guard_for_key_3 = M::guard_for(&map, 3);
        let result = call(&map, 1, 2, guard_for_key_3, &[Step::ReturnsAnError]);
        (result, map.num_entries(), map.value_of(5))
    });
    assert_eq!(
        Outcome::Returned((Err(ERROR), 1, Some(Some(String::from("Value"))))),
        outcome
    );
}

/// The Guard that the call returns must not get lost when the destructor of something that the closure owns
/// panics, for a key that has a value and that nobody holds. Far from the limit. Afterwards the key still has
/// its value and nobody holds it.
/// (`destructor_of_what_the_closure_owns_panics_for_a_key_with_a_value` of the first file, which exists for the
/// `LockableHashMap` only.)
/// Notices y17, y17b and z08 on the `LockableLruCache`.
fn destructor_panics_for_a_key_with_a_value<M: TestMap>(call: Call<M>) {
    let outcome = outcome_of(move || {
        let map = M::new_map();
        map.insert(1);
        let result = catch_unwind(AssertUnwindSafe(|| {
            call(&map, 1, 10, Box::new(PanicsWhenDropped), &[])
        }));
        (came_out(result), map.num_entries(), map.value_of(1))
    });
    assert_eq!(
        Outcome::Returned((
            format!("panic: {PANIC_MESSAGE}"),
            1,
            Some(Some(String::from("Value")))
        )),
        outcome,
        "(what came out of the call, the number of entries afterwards, the value of key 1 if nobody holds it)",
    );
}

/// (2) when the future of the call gets dropped while it waits for the future of the first call of
/// `on_evict`. The closure owns the guard for key 3, key 5 has a value, and the limit is two entries.
/// (`other_paths::*::future_gets_dropped_inside_on_evict` of the first file, which exists for the
/// `LockableHashMap` only; the second file has the second call of `on_evict` for both kinds of maps.)
/// Notices y15 on the `LockableLruCache`.
fn future_gets_dropped_inside_on_evict<M: TestMap>(future_of: AsyncCall<M>) {
    let outcome = outcome_of(move || {
        let map = M::new_map();
        map.insert(5);
        let guard_for_key_3 = M::guard_for(&map, 3);
        let mut future = future_of(&map, 1, 2, guard_for_key_3, &[Step::IsPendingForever]);
        let waker = futures::task::noop_waker();
        let is_waiting = future
            .as_mut()
            .poll(&mut Context::from_waker(&waker))
            .is_pending();
        drop(future);
        (is_waiting, map.num_entries(), map.value_of(5))
    });
    assert_eq!(
        Outcome::Returned((true, 1, Some(Some(String::from("Value"))))),
        outcome
    );
}

/// (2) when `on_evict` returns an error in its third call. The closure owns the guard for key 3, key 5 has a
/// value, and the limit is two entries. Afterwards the map has key 5 and nothing else.
/// Notices e06.
fn on_evict_returns_an_error_in_its_third_call<M: TestMap>(call: Call<M>) {
    let outcome = outcome_of(move || {
        let map = M::new_map();
        map.insert(5);
        let guard_for_key_3 = M::guard_for(&map, 3);
        let plan = &[
            Step::KeepsTheEntries,
            Step::KeepsTheEntries,
            Step::ReturnsAnError,
        ];
        let result = call(&map, 1, 2, guard_for_key_3, plan);
        (result, map.num_entries(), map.value_of(5))
    });
    assert_eq!(
        Outcome::Returned((Err(ERROR), 1, Some(Some(String::from("Value"))))),
        outcome
    );
}

/// (2) when the map is over its limit and there is nothing to evict anymore in the second round of the
/// eviction loop. The closure owns the guard for key 3, key 5 has a value, and the limit is two entries.
/// `on_evict` gets the guard for key 5 and keeps it, so in the second round all other entries are locked.
/// The closure then owns two guards when it gets dropped. Afterwards the map has key 5 and nothing else.
/// The scenario doesn't notice a call that never calls `on_evict`: what it compares would be the same.
/// (It does notice a second call of `on_evict`: the plan has one step, and a call beyond the plan panics.)
/// Notices e05.
fn nothing_to_evict_in_the_second_round<M: TestMap>(call: Call<M>) {
    let outcome = outcome_of(move || {
        let map = M::new_map();
        map.insert(5);
        let guard_for_key_3 = M::guard_for(&map, 3);
        let result = call(&map, 1, 2, guard_for_key_3, &[Step::KeepsTheGuards]);
        (result, map.num_entries(), map.value_of(5))
    });
    assert_eq!(
        Outcome::Returned((Ok(()), 1, Some(Some(String::from("Value"))))),
        outcome
    );
}

/// Makes the call in a destructor while the thread unwinds from a panic. Returns whether the thread was
/// unwinding when the call was made, and what came out of the call. The destructor catches a panic that comes
/// out of the call: a panic that leaves a destructor while the thread unwinds aborts the process, and that
/// would end the whole run.
fn make_the_call_while_the_thread_unwinds(
    call: impl FnOnce() -> Result<(), &'static str>,
) -> (bool, String) {
    struct CallsWhenDropped<F: FnOnce()>(Option<F>);

    impl<F: FnOnce()> Drop for CallsWhenDropped<F> {
        fn drop(&mut self) {
            if let Some(function) = self.0.take() {
                function()
            }
        }
    }

    let mut seen = (false, String::from("the call wasn't made"));
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let _calls_when_dropped = CallsWhenDropped(Some(|| {
            let is_unwinding = std::thread::panicking();
            seen = (is_unwinding, came_out(catch_unwind(AssertUnwindSafe(call))));
        }));
        panic!("Panic on purpose");
    }));
    seen
}

/// (1), (2) and (4) when the call is made while its thread unwinds from a panic, in a destructor. The closure
/// owns the guard for key 3. Key 1, the key of the call, is new, or it has a value, or it has a value and the
/// closure owns the guard for it too: the call then has to drop the closure before it waits for key 1.
/// Afterwards nobody holds a key anymore: the map has key 1 if that had a value, and nothing else.
/// Notices q02 and q02k, and q02x for a key that has a value (the last two only in `blocking_lock`,
/// `async_lock` and their `_owned` variants; q02k only when the closure owns the guard for the same key).
fn call_is_made_while_the_thread_unwinds<M: TestMap>(
    call: Call<M>,
    key_has_a_value: bool,
    closure_owns_the_guard_for_the_same_key: bool,
) {
    let outcome = outcome_of(move || {
        let map = M::new_map();
        if key_has_a_value {
            map.insert(1);
        }
        let guard_for_key_3 = M::guard_for(&map, 3);
        let owned: Box<dyn Owned> = if closure_owns_the_guard_for_the_same_key {
            Box::new((M::guard_for(&map, 1), guard_for_key_3))
        } else {
            guard_for_key_3
        };
        let seen = make_the_call_while_the_thread_unwinds(|| call(&map, 1, 10, owned, &[]));
        (seen, map.num_entries())
    });
    assert_eq!(
        Outcome::Returned((
            (true, String::from("the call returned without an error")),
            usize::from(key_has_a_value)
        )),
        outcome,
        "((the thread was unwinding when the call was made, what came out of the call), the number of entries afterwards)"
    );
}

/// (3) when the call is made while its thread unwinds from a panic, for a new key: the destructor of something
/// that the closure owns panics. If the call has made its entry when that panic comes, it has to have its
/// reference to the entry, and the lock on it, in a guard, so that the entry goes away again. The test sees
/// that the map is empty afterwards. It doesn't see whether the call had made its entry when the closure got
/// dropped: the two decisions in `variants-that-pass-the-tests-of-the-on_evict-fix/` drop the closure before
/// the call has made its entry, and they pass.
/// The panic has to come out of the call, as it does when the thread isn't unwinding: a call that catches
/// it and goes on fails this test too.
/// Notices q02, with which the destructor never runs, and q02k.
fn call_is_made_while_the_thread_unwinds_and_the_destructor_panics<M: TestMap>(call: Call<M>) {
    let outcome = outcome_of(move || {
        let map = M::new_map();
        let seen = make_the_call_while_the_thread_unwinds(|| {
            call(&map, 1, 10, Box::new(PanicsWhenDropped), &[])
        });
        (seen, map.num_entries(), map.value_of(1))
    });
    assert_eq!(
        Outcome::Returned(((true, format!("panic: {PANIC_MESSAGE}")), 0, Some(None))),
        outcome,
        "((the thread was unwinding when the call was made, what came out of the call), the number of entries afterwards, the value of key 1 if nobody holds it)"
    );
}

/// (1) and (2) when `blocking_lock` panics because it is called inside a tokio runtime, which it does when
/// the key has an entry. The closure owns the guard for key 3, and key 1, the key of the call, has a value.
/// The call has to panic like a `blocking_lock` of a tokio mutex does in that place. Afterwards the map has
/// key 1 and nothing else.
/// Notices e04, and y17 on the `LockableLruCache`, whose fast path returns here where the call has to panic.
fn blocking_lock_panics_in_an_async_context<M: TestMap>(call: Call<M>) {
    let outcome = outcome_of(move || {
        let map = M::new_map();
        map.insert(1);
        let guard_for_key_3 = M::guard_for(&map, 3);
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let (came_out_of_the_call, came_out_of_tokio) = runtime.block_on(async {
            let of_the_call =
                catch_unwind(AssertUnwindSafe(|| call(&map, 1, 10, guard_for_key_3, &[])));
            let of_tokio = catch_unwind(|| {
                drop(tokio::sync::Mutex::new(()).blocking_lock());
                Ok(())
            });
            (came_out(of_the_call), came_out(of_tokio))
        });
        (
            came_out_of_the_call,
            came_out_of_tokio,
            map.num_entries(),
            map.value_of(1),
        )
    });
    let Outcome::Returned((came_out_of_the_call, came_out_of_tokio, num_entries, value_of_key_1)) =
        outcome
    else {
        panic!("The scenario didn't come back: {outcome:?}");
    };
    assert!(
        came_out_of_tokio.starts_with("panic: ") && came_out_of_tokio != "panic: ",
        "A `blocking_lock` of a tokio mutex was expected to panic inside a runtime. What came out of it: {came_out_of_tokio}",
    );
    assert_eq!(
        (came_out_of_tokio, 1, Some(Some(String::from("Value")))),
        (came_out_of_the_call, num_entries, value_of_key_1),
        "(what came out of the call, the number of entries afterwards, the value of key 1 if nobody holds it)",
    );
}

macro_rules! tests_for {
    ($map:ty, $call:ident) => {
        mod $call {
            #[allow(unused_imports)]
            use super::super::*;
            use super::$call as call;

            #[test]
            fn on_evict_returns_an_error() {
                super::super::on_evict_returns_an_error::<$map>(call);
            }

            #[test]
            fn on_evict_returns_an_error_in_its_third_call() {
                super::super::on_evict_returns_an_error_in_its_third_call::<$map>(call);
            }

            #[test]
            fn nothing_to_evict_in_the_second_round() {
                super::super::nothing_to_evict_in_the_second_round::<$map>(call);
            }

            #[test]
            fn call_is_made_while_the_thread_unwinds_for_a_new_key() {
                super::super::call_is_made_while_the_thread_unwinds::<$map>(call, false, false);
            }

            #[test]
            fn call_is_made_while_the_thread_unwinds_for_a_key_with_a_value() {
                super::super::call_is_made_while_the_thread_unwinds::<$map>(call, true, false);
            }

            #[test]
            fn call_is_made_while_the_thread_unwinds_and_the_closure_owns_the_guard_for_the_same_key() {
                super::super::call_is_made_while_the_thread_unwinds::<$map>(call, true, true);
            }

            #[test]
            fn call_is_made_while_the_thread_unwinds_and_the_destructor_panics() {
                super::super::call_is_made_while_the_thread_unwinds_and_the_destructor_panics::<
                    $map,
                >(call);
            }

            #[test]
            fn destructor_panics_for_a_key_with_a_value() {
                super::super::destructor_panics_for_a_key_with_a_value::<$map>(call);
            }

            #[test]
            fn on_evict_got_called_and_the_destructor_panics_after_the_closure_dropped_the_guard_for_the_same_key()
             {
                super::super::on_evict_got_called_and_the_destructor_panics_after_the_closure_dropped_the_guard_for_the_same_key::<$map>(call);
            }

            #[test]
            fn on_evict_got_called_and_the_destructor_panics_for_a_key_with_a_value() {
                super::super::on_evict_got_called_and_the_destructor_panics_for_a_key_with_a_value::<
                    $map,
                >(call);
            }

            #[test]
            fn destructor_panics_after_the_closure_dropped_the_guard_for_the_same_key() {
                super::super::destructor_panics_after_the_closure_dropped_the_guard_for_the_same_key::<
                    $map,
                >(call);
            }

            #[test]
            fn on_evict_gets_called_three_times() {
                super::super::on_evict_gets_called_three_times::<$map>(call);
            }

            #[test]
            fn on_evict_panics() {
                super::super::on_evict_panics::<$map>(call, &[Step::Panics]);
            }

            #[test]
            fn on_evict_panics_in_its_second_call() {
                super::super::on_evict_panics::<$map>(
                    call,
                    &[Step::KeepsTheEntries, Step::Panics],
                );
            }

            #[test]
            fn nothing_to_evict_and_the_destructor_panics_for_a_new_key() {
                super::super::nothing_to_evict_and_the_destructor_panics_for_a_new_key::<$map>(
                    call,
                );
            }

            #[test]
            fn nothing_to_evict_and_the_closure_owns_the_guard_for_the_same_key() {
                super::super::nothing_to_evict_and_the_closure_owns_the_guard_for_the_same_key::<
                    $map,
                >(call);
            }
        }
    };
}

macro_rules! async_tests_for {
    ($map:ty, $call:ident, $future_of:ident, $module:ident) => {
        mod $module {
            #[allow(unused_imports)]
            use super::super::*;

            #[test]
            fn future_gets_dropped_inside_on_evict() {
                super::super::future_gets_dropped_inside_on_evict::<$map>(super::$future_of);
            }

            #[test]
            fn future_of_on_evict_is_pending_once_and_returns_an_error() {
                super::super::future_of_on_evict_is_pending_once_and_returns_an_error::<$map>(
                    super::$call,
                );
            }

            #[test]
            fn future_of_on_evict_panics() {
                super::super::on_evict_panics::<$map>(super::$call, &[Step::FuturePanics]);
            }

            #[test]
            fn future_of_on_evict_panics_in_its_second_call() {
                super::super::on_evict_panics::<$map>(
                    super::$call,
                    &[Step::KeepsTheEntries, Step::FuturePanics],
                );
            }

            #[test]
            fn future_of_on_evict_is_pending_once_and_panics() {
                super::super::on_evict_panics::<$map>(
                    super::$call,
                    &[Step::IsPendingOnceAndPanics],
                );
            }
        }
    };
}

macro_rules! tests_for_a_map {
    ($module:ident, $map:ty) => {
        mod $module {
            use super::*;

            impl_test_map!($map);

            sync_call!(blocking_lock, $map);
            sync_call!(blocking_lock_owned, $map);
            sync_call!(try_lock, $map);
            sync_call!(try_lock_owned, $map);
            async_call!(async_lock, future_of_async_lock, $map);
            async_call!(async_lock_owned, future_of_async_lock_owned, $map);
            async_call!(try_lock_async, future_of_try_lock_async, $map);
            async_call!(try_lock_owned_async, future_of_try_lock_owned_async, $map);

            mod in_an_async_context {
                #[allow(unused_imports)]
                use super::super::*;

                #[test]
                fn blocking_lock() {
                    super::super::blocking_lock_panics_in_an_async_context::<$map>(
                        super::blocking_lock,
                    );
                }

                #[test]
                fn blocking_lock_owned() {
                    super::super::blocking_lock_panics_in_an_async_context::<$map>(
                        super::blocking_lock_owned,
                    );
                }
            }

            tests_for!($map, blocking_lock);
            tests_for!($map, blocking_lock_owned);
            tests_for!($map, try_lock);
            tests_for!($map, try_lock_owned);
            tests_for!($map, async_lock);
            tests_for!($map, async_lock_owned);
            tests_for!($map, try_lock_async);
            tests_for!($map, try_lock_owned_async);

            async_tests_for!($map, async_lock, future_of_async_lock, async_lock_only);
            async_tests_for!(
                $map,
                async_lock_owned,
                future_of_async_lock_owned,
                async_lock_owned_only
            );
            async_tests_for!(
                $map,
                try_lock_async,
                future_of_try_lock_async,
                try_lock_async_only
            );
            async_tests_for!(
                $map,
                try_lock_owned_async,
                future_of_try_lock_owned_async,
                try_lock_owned_async_only
            );
        }
    };
}

tests_for_a_map!(hash_map, LockableHashMap<i64, String>);
#[cfg(feature = "lru")]
tests_for_a_map!(lru_cache, lockable::LockableLruCache<i64, String>);

/// Scenarios with a key whose `hash` panics when the test wants it to, for both kinds of maps:
///  - `map_is_poisoned_when_the_call_starts`: (2) on a map that is poisoned when the call starts. (For the
///    `LockableHashMap` this is `map_is_poisoned` of `on_evict_closure_dropped_on_more_paths.rs` again.)
///    Notices y10 on the `LockableLruCache`, and z13, with which the call never comes back, on both kinds of
///    maps.
///  - `map_gets_poisoned_while_on_evict_runs`: (2) when the map gets poisoned between two rounds of the
///    eviction loop: `on_evict` leaves the evicted entry in the map, poisons the map and returns `Ok`. The call
///    then panics when it locks the mutex around all entries again. Notices y06.
///  - `key_hash_panics_inside_the_call`: (1) and (2) when `Key::hash` panics in its first call inside the
///    locking call, in its second call and so on, for a key that has a value, far from the limit.
///    (One setup and one method of `key_panics` and `key_panics_lru_cache` of
///    `on_evict_closure_dropped_under_the_map_wide_mutex.rs`. When this scenario was written, that file had
///    `key_panics` for the `LockableHashMap` only.) Notices y13 on the `LockableLruCache`.
///
/// Like every other scenario, each call under test runs on a thread of its own, so that a call that doesn't
/// come back fails the test and doesn't stop the whole run.
macro_rules! tests_with_a_key_that_panics {
    ($module:ident, $map:ident) => {
        mod $module {
            use futures::executor::block_on;
            use lockable::{AsyncLimit, InfallibleUnwrap, SyncLimit};
            use std::cell::Cell;
            use std::hash::{Hash, Hasher};
            use std::num::NonZeroUsize;
            use std::panic::{AssertUnwindSafe, catch_unwind};
            use std::sync::{Arc, Mutex, mpsc};
            use std::time::Duration;

            const KEY_PANIC_MESSAGE: &str = "Key::hash panicked on purpose";

            thread_local! {
                /// How many calls of `Key::hash` on this thread go through before one panics
                static HASH_PANICS_AFTER: Cell<Option<usize>> = const { Cell::new(None) };
            }

            #[derive(Debug, PartialEq, Eq, Clone)]
            struct Key(i64);

            impl Hash for Key {
                fn hash<H: Hasher>(&self, state: &mut H) {
                    HASH_PANICS_AFTER.with(|hash_panics_after| match hash_panics_after.get() {
                        Some(0) => {
                            hash_panics_after.set(None);
                            panic!("{KEY_PANIC_MESSAGE}");
                        }
                        Some(calls) => hash_panics_after.set(Some(calls - 1)),
                        None => {}
                    });
                    self.0.hash(state);
                }
            }

            type Map = lockable::$map<Key, String>;

            /// The state of the mutex around all entries
            #[derive(Clone, Copy, Debug, PartialEq, Eq)]
            enum MapWideMutex {
                Free,
                FreeAndPoisoned,
                Locked,
            }

            /// When it gets dropped, it lets another thread call `num_entries_or_locked`, which locks the mutex
            /// around all entries, and writes down what that thread found.
            struct LooksAtTheMapWhenDropped {
                map: Arc<Map>,
                seen: Arc<Mutex<Vec<MapWideMutex>>>,
            }

            impl Drop for LooksAtTheMapWhenDropped {
                fn drop(&mut self) {
                    let map = Arc::clone(&self.map);
                    let (sender, receiver) = mpsc::channel();
                    std::thread::spawn(move || {
                        let answered =
                            catch_unwind(AssertUnwindSafe(|| map.num_entries_or_locked())).is_ok();
                        drop(map);
                        let _ = sender.send(answered);
                    });
                    let seen = match receiver.recv_timeout(Duration::from_secs(2)) {
                        Ok(true) => MapWideMutex::Free,
                        Ok(false) => MapWideMutex::FreeAndPoisoned,
                        Err(_) => MapWideMutex::Locked,
                    };
                    self.seen.lock().unwrap().push(seen);
                }
            }

            /// Poisons the map: `Key::hash` panics in a call while that call holds the mutex around all entries
            fn poison(map: &Map) {
                HASH_PANICS_AFTER.with(|hash_panics_after| hash_panics_after.set(Some(0)));
                let result = catch_unwind(AssertUnwindSafe(|| {
                    drop(map.blocking_lock(Key(7), SyncLimit::no_limit()));
                }));
                assert!(result.is_err(), "Key::hash didn't panic in the call");
                let is_poisoned =
                    catch_unwind(AssertUnwindSafe(|| map.num_entries_or_locked())).is_err();
                assert!(is_poisoned, "Key::hash panicked in the call, but the map still works");
            }

            fn insert(map: &Map, key: i64) {
                map.blocking_lock(Key(key), SyncLimit::no_limit())
                    .infallible_unwrap()
                    .insert(String::from("Value"));
            }

            /// One of the eight calls, for key 1, with a limit of `max_entries` (the second argument) and an
            /// `on_evict` that owns the given object. `on_evict` leaves the entries that it got in the map, and
            /// if the last argument says so, it poisons the map. The call unlocks the key again if it got it.
            type Call = fn(&Arc<Map>, usize, LooksAtTheMapWhenDropped, bool);

            macro_rules! sync_call {
                ($call:ident) => {
                    fn $call(
                        map: &Arc<Map>,
                        max_entries: usize,
                        owned: LooksAtTheMapWhenDropped,
                        on_evict_poisons_the_map: bool,
                    ) {
                        let _ = map.$call(
                            Key(1),
                            SyncLimit::SoftLimit {
                                max_entries: NonZeroUsize::new(max_entries).unwrap(),
                                on_evict: move |evicted: Vec<_>| {
                                    let _owned_by_the_closure = &owned;
                                    drop(evicted);
                                    if on_evict_poisons_the_map {
                                        poison(&owned.map);
                                    }
                                    Ok::<(), ()>(())
                                },
                            },
                        );
                    }
                };
            }

            macro_rules! async_call {
                ($call:ident) => {
                    fn $call(
                        map: &Arc<Map>,
                        max_entries: usize,
                        owned: LooksAtTheMapWhenDropped,
                        on_evict_poisons_the_map: bool,
                    ) {
                        let _ = block_on(map.$call(
                            Key(1),
                            AsyncLimit::SoftLimit {
                                max_entries: NonZeroUsize::new(max_entries).unwrap(),
                                on_evict: move |evicted: Vec<_>| {
                                    let _owned_by_the_closure = &owned;
                                    drop(evicted);
                                    if on_evict_poisons_the_map {
                                        poison(&owned.map);
                                    }
                                    async { Ok::<(), ()>(()) }
                                },
                            },
                        ));
                    }
                };
            }

            sync_call!(blocking_lock);
            sync_call!(blocking_lock_owned);
            sync_call!(try_lock);
            sync_call!(try_lock_owned);
            async_call!(async_lock);
            async_call!(async_lock_owned);
            async_call!(try_lock_async);
            async_call!(try_lock_owned_async);

            fn message_of(result: std::thread::Result<()>) -> Option<String> {
                result.err().map(|payload| {
                    payload
                        .downcast_ref::<String>()
                        .cloned()
                        .unwrap_or_default()
                })
            }

            /// Makes a map with `setup` and makes the call on it, on a thread of its own. `Key::hash` panics
            /// in the call after as many calls as the last argument says. Returns the message of the panic
            /// that came out of the call, if one did, and what the closure saw of the mutex around all entries
            /// each time it got dropped.
            fn run(
                setup: fn() -> Arc<Map>,
                call: Call,
                max_entries: usize,
                on_evict_poisons_the_map: bool,
                hash_panics_after: Option<usize>,
            ) -> (Option<String>, Vec<MapWideMutex>) {
                let outcome = super::outcome_of(move || {
                    let map = setup();
                    let seen = Arc::new(Mutex::new(Vec::new()));
                    let owned = LooksAtTheMapWhenDropped {
                        map: Arc::clone(&map),
                        seen: Arc::clone(&seen),
                    };

                    HASH_PANICS_AFTER.with(|after| after.set(hash_panics_after));
                    let result = catch_unwind(AssertUnwindSafe(|| {
                        call(&map, max_entries, owned, on_evict_poisons_the_map)
                    }));
                    HASH_PANICS_AFTER.with(|after| after.set(None));

                    let seen = seen.lock().unwrap().clone();
                    (message_of(result), seen)
                });
                let super::Outcome::Returned(came_out) = outcome else {
                    panic!("The call didn't come back, or the setup panicked: {outcome:?}");
                };
                came_out
            }

            fn map_is_poisoned_when_the_call_starts(call: Call) {
                fn poisoned_map() -> Arc<Map> {
                    let map = Arc::new(Map::new());
                    poison(&map);
                    map
                }
                let (message, seen) = run(poisoned_map, call, 10, false, None);
                assert!(
                    message
                        .as_ref()
                        .is_some_and(|message| message.contains("poisoned")),
                    "The panic that came out of the call: {message:?}",
                );
                assert_eq!(
                    vec![MapWideMutex::FreeAndPoisoned],
                    seen,
                    "What the closure saw of the mutex around all entries, each time it got dropped",
                );
            }

            fn map_gets_poisoned_while_on_evict_runs(call: Call) {
                fn map_with_key_5() -> Arc<Map> {
                    let map = Arc::new(Map::new());
                    insert(&map, 5);
                    map
                }
                // With an entry for key 1, the map has two entries, and the limit is one
                let (message, seen) = run(map_with_key_5, call, 1, true, None);
                assert!(
                    message
                        .as_ref()
                        .is_some_and(|message| message.contains("poisoned")),
                    "The panic that came out of the call: {message:?}",
                );
                assert_eq!(
                    vec![MapWideMutex::FreeAndPoisoned],
                    seen,
                    "What the closure saw of the mutex around all entries, each time it got dropped",
                );
            }

            fn key_hash_panics_inside_the_call(call: Call) {
                // Key 1, the key of the call, has a value, so the guard that the call returns doesn't call
                // `Key::hash` when it gets dropped
                fn map_with_three_keys() -> Arc<Map> {
                    let map = Arc::new(Map::new());
                    for key in [1, 5, 6] {
                        insert(&map, key);
                    }
                    map
                }
                let mut num_runs_with_a_panic = 0;
                for calls_before_the_panic in 0.. {
                    assert!(
                        calls_before_the_panic < 100,
                        "Key::hash still panics in its call number {calls_before_the_panic}"
                    );
                    let (message, seen) =
                        run(map_with_three_keys, call, 100, false, Some(calls_before_the_panic));
                    assert!(
                        message.as_ref().is_none_or(|message| message == KEY_PANIC_MESSAGE),
                        "Key::hash panics after {calls_before_the_panic} calls. The panic that came out of the call: {message:?}",
                    );
                    // `Key::hash` only gets called while the mutex around all entries is locked, so its panic
                    // poisons the mutex
                    let expected = if message.is_some() {
                        MapWideMutex::FreeAndPoisoned
                    } else {
                        MapWideMutex::Free
                    };
                    assert_eq!(
                        vec![expected],
                        seen,
                        "Key::hash panics after {calls_before_the_panic} calls (it panicked in the call: {}). What the closure saw of the mutex around all entries, each time it got dropped",
                        message.is_some(),
                    );
                    if message.is_none() {
                        break;
                    }
                    num_runs_with_a_panic += 1;
                }
                // The call hashes its key when it looks for the entry of the key and when it gets a reference
                // to that entry
                assert!(
                    num_runs_with_a_panic >= 2,
                    "Key::hash panicked inside of the call in only {num_runs_with_a_panic} runs",
                );
            }

            macro_rules! tests_for {
                ($call:ident) => {
                    mod $call {
                        #[test]
                        fn map_is_poisoned_when_the_call_starts() {
                            super::map_is_poisoned_when_the_call_starts(super::$call);
                        }

                        #[test]
                        fn map_gets_poisoned_while_on_evict_runs() {
                            super::map_gets_poisoned_while_on_evict_runs(super::$call);
                        }

                        #[test]
                        fn key_hash_panics_inside_the_call() {
                            super::key_hash_panics_inside_the_call(super::$call);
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
        }
    };
}

tests_with_a_key_that_panics!(key_that_panics_hash_map, LockableHashMap);
#[cfg(feature = "lru")]
tests_with_a_key_that_panics!(key_that_panics_lru_cache, LockableLruCache);
