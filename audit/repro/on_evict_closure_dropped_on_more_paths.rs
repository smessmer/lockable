//! More tests for the drop of the `on_evict` closure of a locking call, for what the tests of
//! `on_evict_closure_dropped_under_the_map_wide_mutex.rs` (below: the first file) don't notice: a fix that is
//! wrong on one of the paths below only, or only for a `LockableLruCache`. The first file says what the defect
//! is.
//!
//! What a locking call has to make sure of for its limit, which owns the closure:
//!  1. The limit gets dropped exactly once, on every path.
//!  2. It never gets dropped while the mutex around all entries is locked.
//!  3. When it gets dropped, the call has its reference to the entry, and the lock on the entry if it has
//!     that already, in something that cleans up after it if the drop panics: a guard, or what a lock
//!     request keeps its reference in, in a local variable of the call. (Not in the value that the call is
//!     about to return: that value doesn't get dropped when the destructor of a local variable panics.)
//!  4. It gets dropped before the call waits for its entry.
//!
//! The comments below call these (1) to (4). The paths are: a call that has called `on_evict`, once or twice;
//! an `on_evict` that returns an error in its second call; a future of `on_evict` that is pending once and
//! then finishes, or that is pending in the second call of `on_evict` when the future of the locking call
//! gets dropped; a call whose new key takes the map over its limit while there is nothing to evict; and a
//! map that is poisoned when the call starts. Each scenario exists for the eight calls (or the four async
//! ones) of a `LockableHashMap` and of a `LockableLruCache`, except for the poisoned map, which is a
//! `LockableHashMap`.
//!
//! The comment of each scenario names wrong variants of the fix that it notices and that the tests of the
//! first file didn't notice when this file was written. `more-wrong-variants-of-the-on_evict-fix.py` writes
//! these variants, except for z13, which `wrong-variants-of-the-on_evict-fix-from-the-sixth-review.py`
//! writes. (The first file notices a06 by now, in its tests `key_panics_lru_cache`.)
//!
//! At `5e4e2c2`, 120 of the 152 tests fail, all of them with `Hangs`. The 32 that pass are the scenarios
//! `on_evict_returns_an_error_in_its_second_call`, `future_gets_dropped_inside_the_second_call_of_on_evict`
//! and `map_is_poisoned`: the code at `5e4e2c2` is right on these paths, and the tests are there for a fix
//! that gets them wrong.
//!
//! Uses only the public API. Run with:
//!   cargo test --test on_evict_closure_dropped_on_more_paths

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
    /// It returns an error
    ReturnsAnError,
    /// Only the async calls: its future is pending once and removes the entries when it gets polled again
    IsPendingOnceAndRemoves,
    /// Only the async calls: its future keeps the entries and never completes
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
            map.$call(
                key,
                SyncLimit::SoftLimit {
                    max_entries: NonZeroUsize::new(max_entries).unwrap(),
                    on_evict: move |evicted: Vec<_>| {
                        let _owned_by_the_closure = &owned;
                        match step(plan, &mut num_calls) {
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
                            Step::IsPendingOnceAndRemoves | Step::IsPendingForever => {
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
            Box::pin(
                map.$call(
                    key,
                    AsyncLimit::SoftLimit {
                        max_entries: NonZeroUsize::new(max_entries).unwrap(),
                        on_evict: move |evicted: Vec<_>| {
                            let _owned_by_the_closure = &owned;
                            let step = step(plan, &mut num_calls);
                            async move {
                                match step {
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
                                    Step::IsPendingOnceAndRemoves => {
                                        PendingOnce { was_polled: false }.await;
                                        for mut entry in evicted {
                                            entry.remove();
                                        }
                                        Ok(())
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
            let message = payload.downcast_ref::<String>().cloned();
            format!("panic: {}", message.unwrap_or_default())
        }
    }
}

/// (3) after `on_evict` got called. Key 5 has a value and the limit is one entry, so the call for the new key 1
/// calls `on_evict`, which removes key 5. Then the destructor of something that the closure owns panics. The
/// call has to have its reference to the new entry in a guard by then, so that the entry goes away again.
/// Notices a01, and a04 on the `LockableLruCache`.
fn on_evict_got_called_and_the_destructor_panics_for_a_new_key<M: TestMap>(call: Call<M>) {
    let outcome = outcome_of(move || {
        let map = M::new_map();
        map.insert(5);
        let result = catch_unwind(AssertUnwindSafe(|| {
            call(&map, 1, 1, Box::new(PanicsWhenDropped), &[Step::Removes])
        }));
        (came_out(result), map.num_entries(), map.value_of(1))
    });
    assert_eq!(
        Outcome::Returned((format!("panic: {PANIC_MESSAGE}"), 0, Some(None))),
        outcome,
        "(what came out of the call, the number of entries afterwards, the value of key 1 if nobody holds it). 1 entry: the call left an entry without a value behind that nobody has a reference to. (`Panicked` with the feature `slow_assertions`, whose check finds that entry first.)",
    );
}

/// (4) after `on_evict` got called. The closure owns the guard for key 1, the key of the call. Key 5 has a
/// value and the limit is one entry, so the call calls `on_evict`, which removes key 5. The call has to drop
/// the closure before it waits for key 1. The four `try_lock` calls don't wait: they find the key held and
/// return `None`, which this test doesn't tell from a guard. For them this is a check of (2) on that path.
/// Notices a02 (`blocking_lock`, `async_lock` and their `_owned` variants), and on the `LockableLruCache` a05
/// (the same four calls) and a06.
fn on_evict_got_called_and_the_closure_owns_the_guard_for_the_same_key<M: TestMap>(call: Call<M>) {
    let outcome = outcome_of(move || {
        let map = M::new_map();
        map.insert(5);
        let guard_for_key_1 = M::guard_for(&map, 1);
        let result = call(&map, 1, 1, guard_for_key_1, &[Step::Removes]);
        (result, map.num_entries())
    });
    assert_eq!(Outcome::Returned((Ok(()), 0)), outcome);
}

/// (2) when `on_evict` gets called twice in one locking call. The closure owns the guard for key 3, key 5 has
/// a value, and the limit is two entries. `on_evict` leaves key 5 in the map in its first call and removes it
/// in its second one.
/// Notices a03b.
fn on_evict_gets_called_twice<M: TestMap>(call: Call<M>) {
    let outcome = outcome_of(move || {
        let map = M::new_map();
        map.insert(5);
        let guard_for_key_3 = M::guard_for(&map, 3);
        let plan = &[Step::KeepsTheEntries, Step::Removes];
        let result = call(&map, 1, 2, guard_for_key_3, plan);
        (result, map.num_entries())
    });
    assert_eq!(Outcome::Returned((Ok(()), 0)), outcome);
}

/// (2) when `on_evict` returns an error in its second call. As above, but the second call returns an error.
/// Afterwards the map has one entry.
/// Notices a08.
fn on_evict_returns_an_error_in_its_second_call<M: TestMap>(call: Call<M>) {
    let outcome = outcome_of(move || {
        let map = M::new_map();
        map.insert(5);
        let guard_for_key_3 = M::guard_for(&map, 3);
        let plan = &[Step::KeepsTheEntries, Step::ReturnsAnError];
        let result = call(&map, 1, 2, guard_for_key_3, plan);
        (result, map.num_entries())
    });
    assert_eq!(Outcome::Returned((Err(ERROR), 1)), outcome);
}

/// (2) when the new key of the call takes the map over its limit and there is nothing to evict: the only
/// other entry is key 3, and the closure owns the guard for it. The limit is one entry. `on_evict` doesn't
/// get called.
/// Notices a15s (the tests of the first file take this path only with `async_lock` and `async_lock_owned`).
fn map_is_over_its_limit_and_there_is_nothing_to_evict<M: TestMap>(call: Call<M>) {
    let outcome = outcome_of(move || {
        let map = M::new_map();
        let guard_for_key_3 = M::guard_for(&map, 3);
        let result = call(&map, 1, 1, guard_for_key_3, &[]);
        (result, map.num_entries())
    });
    assert_eq!(Outcome::Returned((Ok(()), 0)), outcome);
}

/// (3) far from the limit, for a new key: the destructor of something that the closure owns panics.
/// (`destructor_of_what_the_closure_owns_panics_for_a_new_key` of the first file, which exists for the
/// `LockableHashMap` only.)
/// Notices a04 on the `LockableLruCache`.
fn destructor_panics_for_a_new_key<M: TestMap>(call: Call<M>) {
    let outcome = outcome_of(move || {
        let map = M::new_map();
        let result = catch_unwind(AssertUnwindSafe(|| {
            call(&map, 2, 10, Box::new(PanicsWhenDropped), &[])
        }));
        (came_out(result), map.num_entries(), map.value_of(2))
    });
    assert_eq!(
        Outcome::Returned((format!("panic: {PANIC_MESSAGE}"), 0, Some(None))),
        outcome,
        "(what came out of the call, the number of entries afterwards, the value of key 2 if nobody holds it)",
    );
}

/// (4) far from the limit: the closure owns the guard for the key of the call. For the four `try_lock` calls,
/// which return `None` here, it is a check of (2).
/// (`closure_owns_the_guard_for_the_same_key` of the first file, which exists for the `LockableHashMap` only.)
/// Notices a05 (`blocking_lock`, `async_lock` and their `_owned` variants) and a06 on the `LockableLruCache`.
fn closure_owns_the_guard_for_the_same_key<M: TestMap>(call: Call<M>) {
    let outcome = outcome_of(move || {
        let map = M::new_map();
        let guard_for_key_1 = M::guard_for(&map, 1);
        let result = call(&map, 1, 10, guard_for_key_1, &[]);
        (result, map.num_entries())
    });
    assert_eq!(Outcome::Returned((Ok(()), 0)), outcome);
}

/// (2) far from the limit, for a key that has a value: the closure owns the guard for key 1, the call is for
/// key 2, which has a value.
/// Notices a06 on the `LockableLruCache`.
fn closure_owns_a_guard_for_another_key_and_the_key_has_a_value<M: TestMap>(call: Call<M>) {
    let outcome = outcome_of(move || {
        let map = M::new_map();
        map.insert(2);
        let guard_for_key_1 = M::guard_for(&map, 1);
        let result = call(&map, 2, 10, guard_for_key_1, &[]);
        (result, map.num_entries(), map.value_of(2))
    });
    assert_eq!(
        Outcome::Returned((Ok(()), 1, Some(Some(String::from("Value"))))),
        outcome
    );
}

/// (2) when the future of `on_evict` is pending once and then removes the entries. The closure owns the guard
/// for key 3, key 5 has a value, and the limit is two entries.
/// Notices a09.
fn future_of_on_evict_is_pending_once<M: TestMap>(call: Call<M>) {
    let outcome = outcome_of(move || {
        let map = M::new_map();
        map.insert(5);
        let guard_for_key_3 = M::guard_for(&map, 3);
        let plan = &[Step::IsPendingOnceAndRemoves];
        let result = call(&map, 1, 2, guard_for_key_3, plan);
        (result, map.num_entries())
    });
    assert_eq!(Outcome::Returned((Ok(()), 0)), outcome);
}

/// (2) when the future of the call gets dropped while it waits for the future of the second call of
/// `on_evict`. The closure owns the guard for key 3, key 5 has a value, and the limit is two entries.
/// Notices a10.
fn future_gets_dropped_inside_the_second_call_of_on_evict<M: TestMap>(future_of: AsyncCall<M>) {
    let outcome = outcome_of(move || {
        let map = M::new_map();
        map.insert(5);
        let guard_for_key_3 = M::guard_for(&map, 3);
        let plan = &[Step::KeepsTheEntries, Step::IsPendingForever];
        let mut future = future_of(&map, 1, 2, guard_for_key_3, plan);
        let waker = futures::task::noop_waker();
        let is_waiting = future
            .as_mut()
            .poll(&mut Context::from_waker(&waker))
            .is_pending();
        drop(future);
        (is_waiting, map.num_entries())
    });
    assert_eq!(Outcome::Returned((true, 1)), outcome);
}

macro_rules! tests_for {
    ($map:ty, $call:ident) => {
        mod $call {
            #[allow(unused_imports)]
            use super::super::*;
            use super::$call as call;

            #[test]
            fn on_evict_got_called_and_the_destructor_panics_for_a_new_key() {
                super::super::on_evict_got_called_and_the_destructor_panics_for_a_new_key::<$map>(
                    call,
                );
            }

            #[test]
            fn on_evict_got_called_and_the_closure_owns_the_guard_for_the_same_key() {
                super::super::on_evict_got_called_and_the_closure_owns_the_guard_for_the_same_key::<
                    $map,
                >(call);
            }

            #[test]
            fn on_evict_gets_called_twice() {
                super::super::on_evict_gets_called_twice::<$map>(call);
            }

            #[test]
            fn on_evict_returns_an_error_in_its_second_call() {
                super::super::on_evict_returns_an_error_in_its_second_call::<$map>(call);
            }

            #[test]
            fn map_is_over_its_limit_and_there_is_nothing_to_evict() {
                super::super::map_is_over_its_limit_and_there_is_nothing_to_evict::<$map>(call);
            }

            #[test]
            fn destructor_panics_for_a_new_key() {
                super::super::destructor_panics_for_a_new_key::<$map>(call);
            }

            #[test]
            fn closure_owns_the_guard_for_the_same_key() {
                super::super::closure_owns_the_guard_for_the_same_key::<$map>(call);
            }

            #[test]
            fn closure_owns_a_guard_for_another_key_and_the_key_has_a_value() {
                super::super::closure_owns_a_guard_for_another_key_and_the_key_has_a_value::<$map>(
                    call,
                );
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
            fn future_of_on_evict_is_pending_once() {
                super::super::future_of_on_evict_is_pending_once::<$map>(super::$call);
            }

            #[test]
            fn future_gets_dropped_inside_the_second_call_of_on_evict() {
                super::super::future_gets_dropped_inside_the_second_call_of_on_evict::<$map>(
                    super::$future_of,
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

/// (2) on a map that is poisoned when the call starts: a method of a key has panicked in an earlier call while
/// that call held the mutex around all entries. Locking that mutex panics then, and the closure has to get
/// dropped once, while the mutex is free.
/// Notices a13, and z13, with which the call never comes back: the test then fails after 10 seconds.
mod map_is_poisoned {
    use futures::executor::block_on;
    use lockable::{AsyncLimit, LockableHashMap, SyncLimit};
    use std::cell::Cell;
    use std::hash::{Hash, Hasher};
    use std::num::NonZeroUsize;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::{Arc, Mutex, mpsc};
    use std::time::Duration;

    thread_local! {
        /// The next call of `Key::hash` on this thread panics
        static HASH_PANICS: Cell<bool> = const { Cell::new(false) };
    }

    #[derive(Debug, PartialEq, Eq, Clone)]
    struct Key(i64);

    impl Hash for Key {
        fn hash<H: Hasher>(&self, state: &mut H) {
            if HASH_PANICS.with(|hash_panics| hash_panics.replace(false)) {
                panic!("Key::hash panicked on purpose");
            }
            self.0.hash(state);
        }
    }

    type Map = LockableHashMap<Key, String>;

    /// The state of the mutex around all entries
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum MapWideMutex {
        Free,
        FreeAndPoisoned,
        Locked,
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

    fn poisoned_map() -> Arc<Map> {
        let map = Arc::new(Map::new());
        HASH_PANICS.with(|hash_panics| hash_panics.set(true));
        let result = catch_unwind(AssertUnwindSafe(|| {
            drop(map.blocking_lock(Key(7), SyncLimit::no_limit()));
        }));
        assert!(result.is_err(), "Key::hash didn't panic in the call");
        let is_poisoned = catch_unwind(AssertUnwindSafe(|| map.num_entries_or_locked())).is_err();
        assert!(is_poisoned, "The map isn't poisoned");
        map
    }

    type Call = fn(&Arc<Map>, LooksAtTheMapWhenDropped);

    fn max_entries() -> NonZeroUsize {
        NonZeroUsize::new(10).unwrap()
    }

    macro_rules! sync_call {
        ($call:ident) => {
            fn $call(map: &Arc<Map>, owned: LooksAtTheMapWhenDropped) {
                let _ = map.$call(
                    Key(1),
                    SyncLimit::SoftLimit {
                        max_entries: max_entries(),
                        on_evict: move |_evicted| {
                            let _owned_by_the_closure = &owned;
                            Ok::<(), ()>(())
                        },
                    },
                );
            }
        };
    }

    macro_rules! async_call {
        ($call:ident) => {
            fn $call(map: &Arc<Map>, owned: LooksAtTheMapWhenDropped) {
                let _ = block_on(map.$call(
                    Key(1),
                    AsyncLimit::SoftLimit {
                        max_entries: max_entries(),
                        on_evict: move |_evicted| {
                            let _owned_by_the_closure = &owned;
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

    fn closure_is_dropped_once_and_not_under_the_mutex(call: Call) {
        // Like every other scenario, this one runs on a thread of its own, so that a call that doesn't come
        // back fails the test and doesn't stop the whole run
        let outcome = super::outcome_of(move || {
            let map = poisoned_map();
            let seen = Arc::new(Mutex::new(Vec::new()));
            let owned = LooksAtTheMapWhenDropped {
                map: Arc::clone(&map),
                seen: Arc::clone(&seen),
            };

            let result = catch_unwind(AssertUnwindSafe(|| call(&map, owned)));

            let message = result.err().map(|payload| {
                payload
                    .downcast_ref::<String>()
                    .cloned()
                    .unwrap_or_default()
            });
            let seen = seen.lock().unwrap().clone();
            (message, seen)
        });
        let super::Outcome::Returned((message, seen)) = outcome else {
            panic!("The call didn't come back, or the setup panicked: {outcome:?}");
        };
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

    macro_rules! test_for {
        ($call:ident) => {
            mod $call {
                #[test]
                fn closure_is_dropped_once_and_not_under_the_mutex() {
                    super::closure_is_dropped_once_and_not_under_the_mutex(super::$call);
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
