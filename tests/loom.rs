//! Model tests with [loom](https://docs.rs/loom).
//!
//! Each test is a small scenario of two or three threads that use one map. loom runs the scenario over and over,
//! each time with the steps of the threads in another order, until it has seen every order that makes a
//! difference. (A scenario with a preemption bound only gets the orders with at most that many preemptions.)
//! What counts as a step is in `src/utils/sync_loom.rs`: each operation on the reference count of an entry, on
//! the lock of an entry and on the mutex around the map.
//!
//! Each run checks:
//!
//! - P1: Only one guard at a time has a key locked ([acquire]).
//! - P2: Invariant 2 of the map, which the `slow_assertions` feature makes the map check each time it locks and
//!   unlocks its mutex, and that no entry without a value is left once all threads are done
//!   ([World::assert_quiescent]).
//! - P3: No assertion in the map fails.
//! - P4: The threads don't deadlock. loom panics if they do.
//! - P5: Invariant 3 of the map: no waker of a waiting lock request gets called by a thread that holds the mutex
//!   around the map ([Model::check]). The two scenarios with an eviction scan in them only count the runs that
//!   break it, see [Model::tolerate_wakers_under_map_mutex].
//! - P6: No value gets lost: a guard shows the value that the last guard for its key left ([acquire]), and
//!   in the end the map has the values that the guards left ([World::assert_quiescent]).
//!
//! Run them with
//!
//! ```text
//! RUSTFLAGS="--cfg lockable_loom" cargo test --release --features slow_assertions,loom --test loom -- --test-threads=1
//! ```
//!
//! Without `--cfg lockable_loom`, this file is empty, and with it, the other tests of the crate don't work. The
//! models don't get faster when they run next to each other, hence the one test thread.
//!
//! What each model cost goes to stdout (`-- --nocapture`), and to the file `$LOCKABLE_LOOM_STATS` if that is set.
//! With `LOCKABLE_LOOM_TRACE=1`, a failing run also prints the steps it took. With `LOCKABLE_LOOM_UNBOUNDED=1`,
//! the scenarios that have a preemption bound run without it: minutes instead of seconds for the ones with two
//! threads, and the one with three threads doesn't finish. The `LOOM_*` variables of loom work as usual.

#![cfg(lockable_loom)]

use std::future::Future;
use std::num::NonZeroUsize;
use std::pin::{Pin, pin};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize as Counter, Ordering::Relaxed};
use std::task::{Context, Poll, Wake, Waker};
use std::time::{Duration, Instant};

use futures::stream::{Stream, StreamExt};
use lockable::loom_support as support;
use lockable::{
    AsyncLimit, InfallibleUnwrap, LockPool, Lockable, LockableHashMap, LockableLruCache, SyncLimit,
};
use loom::sync::atomic::{AtomicUsize, Ordering::SeqCst};

// ---------------------------------------------------------------------------------------------------------------
// The harness
// ---------------------------------------------------------------------------------------------------------------

/// The stack size of the threads of a model, in machine words.
///
/// loom gives its threads 32 KiB (the default of the `generator` crate that they are made of) unless they ask
/// for more, and the thread that a model starts in can't ask. So a model only uses that one to start a thread
/// with this stack size, which then runs the scenario.
///
/// This is headroom, not a need: the scenarios in this file also pass with 32 KiB, in debug builds too.
const STACK_SIZE: usize = 1 << 16;

/// The longest run of a model, in scheduling decisions and atomic loads. loom's default is 1000, which is enough
/// for the scenarios in this file as well. A run that is longer than this fails the model.
const MAX_BRANCHES: usize = 20_000;

/// A scenario and how loom explores it
struct Model {
    name: String,
    preemption_bound: Option<usize>,
    tolerate_wakers_under_map_mutex: bool,
}

impl Model {
    fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            preemption_bound: None,
            tolerate_wakers_under_map_mutex: false,
        }
    }

    /// Only explore the runs in which loom takes the processor away from a thread that could go on at most
    /// `bound` times. Without this, loom explores all runs. `LOOM_MAX_PREEMPTIONS` overrides it, and
    /// `LOCKABLE_LOOM_UNBOUNDED` turns it off.
    fn preemption_bound(mut self, bound: usize) -> Self {
        self.preemption_bound = Some(bound);
        self
    }

    /// Don't check P5 in this model, only count the runs that break it.
    ///
    /// This is for the two scenarios with an eviction scan in them, and for the test of what a waker can do to
    /// a scan, whose runs have to go on after they broke P5. The scans of the map are known to break P5, see
    /// the TODO in invariant 3 of the map and the tests at the end of this file. The other scenarios with a
    /// scan in them check P5 like every other model: in them, nobody waits for an entry at the moment the scan
    /// unlocks it.
    fn tolerate_wakers_under_map_mutex(mut self) -> Self {
        self.tolerate_wakers_under_map_mutex = true;
        self
    }

    /// Lets loom run `scenario` in all the orders of its threads' steps.
    /// Panics with what went wrong in the first run in which a check fails.
    fn check(self, scenario: impl Fn() + Send + Sync + 'static) {
        print_trace_on_panic();
        let trace = std::env::var_os("LOCKABLE_LOOM_TRACE").is_some();

        let mut builder = loom::model::Builder::new();
        if builder.preemption_bound.is_none()
            && std::env::var_os("LOCKABLE_LOOM_UNBOUNDED").is_none()
        {
            builder.preemption_bound = self.preemption_bound;
        }
        if std::env::var_os("LOOM_MAX_BRANCHES").is_none() {
            builder.max_branches = MAX_BRANCHES;
        }
        if std::env::var_os("LOOM_CHECKPOINT_INTERVAL").is_none() {
            // loom only looks at `LOOM_MAX_DURATION` and `LOOM_MAX_PERMUTATIONS` once per interval
            builder.checkpoint_interval = 1000;
        }

        let runs = Arc::new(Counter::new(0));
        let runs_with_wakers_under_map_mutex = Arc::new(Counter::new(0));
        let scenario = Arc::new(scenario);
        let start = Instant::now();

        /// Says in which run a model has failed
        struct ReportFailure<'a> {
            name: &'a str,
            runs: &'a Counter,
            start: Instant,
        }
        impl Drop for ReportFailure<'_> {
            fn drop(&mut self) {
                if std::thread::panicking() {
                    report(&format!(
                        "loom model | {} | FAILED in run {} | seconds: {:.2}",
                        self.name,
                        self.runs.load(Relaxed),
                        self.start.elapsed().as_secs_f64(),
                    ));
                }
            }
        }
        let report_failure = ReportFailure {
            name: &self.name,
            runs: &runs,
            start,
        };

        builder.check({
            let runs = Arc::clone(&runs);
            let runs_with_wakers_under_map_mutex = Arc::clone(&runs_with_wakers_under_map_mutex);
            let tolerate_wakers_under_map_mutex = self.tolerate_wakers_under_map_mutex;
            move || {
                runs.fetch_add(1, Relaxed);
                support::start_iteration();
                support::set_trace(trace);

                let scenario = Arc::clone(&scenario);
                join(spawn(move || scenario()));

                // P5
                let wakers_under_map_mutex = support::wakers_called_under_map_mutex();
                if wakers_under_map_mutex > 0 {
                    runs_with_wakers_under_map_mutex.fetch_add(1, Relaxed);
                    assert!(
                        tolerate_wakers_under_map_mutex,
                        "P5 violated (invariant 3): {wakers_under_map_mutex} time(s), the waker of a waiting lock \
                         request was called by a thread that held the mutex around the map"
                    );
                }
            }
        });
        std::mem::drop(report_failure);
        let elapsed = start.elapsed();
        let runs = runs.load(Relaxed);

        // loom doesn't say whether it has seen all runs or stopped because of `LOOM_MAX_DURATION` or
        // `LOOM_MAX_PERMUTATIONS`. It only stops for them right before a run whose number is a multiple of the
        // checkpoint interval.
        let out_of_budget = builder.max_duration.is_some_and(|max| elapsed >= max)
            || builder.max_permutations.is_some_and(|max| runs + 1 >= max);
        let stopped_early = out_of_budget && (runs + 1).is_multiple_of(builder.checkpoint_interval);

        report(&format!(
            "loom model | {} | runs: {} | seconds: {:.2} | preemption bound: {} | {} | runs with a waker called under the map mutex: {}",
            self.name,
            runs,
            elapsed.as_secs_f64(),
            builder
                .preemption_bound
                .map_or_else(|| String::from("none"), |bound| bound.to_string()),
            if stopped_early {
                "STOPPED EARLY"
            } else {
                "complete"
            },
            runs_with_wakers_under_map_mutex.load(Relaxed),
        ));
        assert!(
            !stopped_early || std::env::var_os("LOCKABLE_LOOM_ALLOW_INCOMPLETE").is_some(),
            "loom ran out of its budget (LOOM_MAX_DURATION or LOOM_MAX_PERMUTATIONS) after {runs} runs of the model \
             `{}`, so it hasn't seen all of them. Set LOCKABLE_LOOM_ALLOW_INCOMPLETE to let that pass.",
            self.name
        );
    }
}

fn report(line: &str) {
    println!("{line}");
    if let Some(path) = std::env::var_os("LOCKABLE_LOOM_STATS") {
        use std::io::Write;
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path);
        // This also runs while a panic unwinds, so it doesn't panic itself
        match file.and_then(|mut file| writeln!(file, "{line}")) {
            Ok(()) => {}
            Err(error) => {
                eprintln!("Can't write to the file that LOCKABLE_LOOM_STATS names: {error}")
            }
        }
    }
}

/// With `LOCKABLE_LOOM_TRACE=1`, a panic in a model also prints the steps of the run that it happened in.
fn print_trace_on_panic() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let default_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            default_hook(info);
            if let Some(trace) = support::trace() {
                eprintln!(
                    "----- The steps of this run of the model, in the order in which they ran -----\n{trace}-----"
                );
            }
        }));
    });
}

/// Starts a thread of the model
fn spawn<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> loom::thread::JoinHandle<T> {
    loom::thread::Builder::new()
        .stack_size(STACK_SIZE)
        .spawn(f)
        .expect("loom can't fail to start a thread")
}

fn join<T>(thread: loom::thread::JoinHandle<T>) -> T {
    thread
        .join()
        .expect("A panic in a thread of a model doesn't get here, it ends the model")
}

/// Polls `future` once, with a waker that doesn't do anything.
fn poll_once<F: Future + ?Sized>(future: Pin<&mut F>) -> Poll<F::Output> {
    future.poll(&mut Context::from_waker(Waker::noop()))
}

// ---------------------------------------------------------------------------------------------------------------
// What the threads of a scenario share, and what they check while they have a key locked
// ---------------------------------------------------------------------------------------------------------------

/// The scenarios use the keys `0..NUM_KEYS`
const NUM_KEYS: usize = 3;

/// What the scenario knows about each key, next to the map
struct Keys {
    keys: [KeyState; NUM_KEYS],
}

struct KeyState {
    /// How many guards have the key locked at the moment (P1).
    ///
    /// This is a loom atomic so that loom tries to get a second thread in while the first one has the guard.
    guards: AtomicUsize,
    /// The value that the last guard for the key left (P6). Only a thread that has the key locked changes it.
    value: std::sync::Mutex<Option<u32>>,
}

impl Keys {
    fn new() -> Self {
        Self {
            keys: std::array::from_fn(|_| KeyState {
                guards: AtomicUsize::new(0),
                value: std::sync::Mutex::new(None),
            }),
        }
    }

    /// The keys that should have a value in the map, with their values, sorted by key
    fn values(&self) -> Vec<(u8, u32)> {
        (0u8..)
            .zip(&self.keys)
            .filter_map(|(key, state)| Some((key, (*state.value.lock().unwrap())?)))
            .collect()
    }
}

/// What a thread does with the value of a key while it has the key locked
#[derive(Clone, Copy)]
enum Action {
    /// Leave it as it is
    Keep,
    /// Add one to the value. A key without value gets the value 1.
    Increment,
    /// Remove the value
    Remove,
}

/// The guards of the maps in the scenarios: wrappers around a [lockable::Guard] for the key type `u8` and the
/// value type `u32`. (The trait can't be implemented for `<Map as Lockable<u8, u32>>::Guard<'_>` and
/// `<Map as Lockable<u8, u32>>::OwnedGuard` themselves: rustc takes two such impls for overlapping.)
trait Held {
    fn held_key(&self) -> u8;
    fn current_value(&self) -> Option<u32>;
    fn set_value(&mut self, value: Option<u32>);
}

macro_rules! impl_held {
    ($($guard:ty),* $(,)?) => {$(
        impl Held for $guard {
            fn held_key(&self) -> u8 {
                *self.0.key()
            }

            fn current_value(&self) -> Option<u32> {
                self.0.value().copied()
            }

            fn set_value(&mut self, value: Option<u32>) {
                match value {
                    Some(value) => {
                        self.0.insert(value);
                    }
                    None => {
                        self.0.remove();
                    }
                }
            }
        }
    )*};
}

/// What a thread does when it has gotten `guard`: checks P1 and P6 and does `action`.
/// It has the key locked until it calls [release] with the guard.
fn acquire<G: Held>(keys: &Keys, mut guard: G, action: Action) -> G {
    let key = &keys.keys[usize::from(guard.held_key())];
    assert_eq!(
        0,
        key.guards.fetch_add(1, SeqCst),
        "P1 violated: two guards have the same key locked at the same time"
    );
    let mut value = key.value.lock().unwrap();
    assert_eq!(
        *value,
        guard.current_value(),
        "P6 violated: the guard doesn't show the value that the last guard for the key left"
    );
    let new_value = match action {
        Action::Keep => return guard,
        Action::Increment => Some(value.unwrap_or(0) + 1),
        Action::Remove => None,
    };
    guard.set_value(new_value);
    *value = new_value;
    guard
}

/// Unlocks the key of `guard`, which went through [acquire]
fn release<G: Held>(keys: &Keys, guard: G) {
    let key = &keys.keys[usize::from(guard.held_key())];
    assert_eq!(
        1,
        key.guards.fetch_sub(1, SeqCst),
        "P1 violated: two guards have the same key locked at the same time"
    );
    std::mem::drop(guard);
}

/// [acquire] and [release]
fn hold<G: Held>(keys: &Keys, guard: G, action: Action) {
    release(keys, acquire(keys, guard, action));
}

/// The maps that the scenarios run on, with the key type `u8` and the value type `u32`
trait Subject: Default + Send + Sync + 'static {
    type Guard<'a>: Held;
    type OwnedGuard: Held + Send + 'static;

    fn len(&self) -> usize;
    fn into_entries(self) -> Vec<(u8, u32)>;

    /// `blocking_lock`
    fn lock(&self, key: u8) -> Self::Guard<'_>;
    /// `try_lock`
    fn lock_if_unlocked(&self, key: u8) -> Option<Self::Guard<'_>>;
    /// `async_lock`
    fn lock_async(&self, key: u8) -> impl Future<Output = Self::Guard<'_>>;
    /// `async_lock_owned`
    fn lock_async_owned(
        self: &Arc<Self>,
        key: u8,
    ) -> Pin<Box<dyn Future<Output = Self::OwnedGuard> + Send>>;
    /// `blocking_lock` with a limit of `max_entries` entries for the map. It removes the values of the entries
    /// that the map evicts for that.
    fn lock_with_limit(&self, keys: &Keys, key: u8, max_entries: usize) -> Self::Guard<'_>;
    /// `lock_all_entries`
    fn stream(&self) -> Pin<Box<dyn Stream<Item = Self::Guard<'_>> + '_>>;
    /// `lock_all_entries_owned`
    fn stream_owned(self: &Arc<Self>) -> Pin<Box<dyn Stream<Item = Self::OwnedGuard> + Send>>;
}

macro_rules! impl_subject {
    ($map:ty, $guard:ident, $owned_guard:ident) => {
        struct $guard<'a>(<$map as Lockable<u8, u32>>::Guard<'a>);
        struct $owned_guard(<$map as Lockable<u8, u32>>::OwnedGuard);

        impl_held!($guard<'_>, $owned_guard);

        impl Subject for $map {
            type Guard<'a> = $guard<'a>;
            type OwnedGuard = $owned_guard;

            fn len(&self) -> usize {
                self.num_entries_or_locked()
            }

            fn into_entries(self) -> Vec<(u8, u32)> {
                self.into_entries_unordered().collect()
            }

            fn lock(&self, key: u8) -> Self::Guard<'_> {
                $guard(
                    self.blocking_lock(key, SyncLimit::no_limit())
                        .infallible_unwrap(),
                )
            }

            fn lock_if_unlocked(&self, key: u8) -> Option<Self::Guard<'_>> {
                self.try_lock(key, SyncLimit::no_limit())
                    .infallible_unwrap()
                    .map($guard)
            }

            async fn lock_async(&self, key: u8) -> Self::Guard<'_> {
                $guard(
                    self.async_lock(key, AsyncLimit::no_limit())
                        .await
                        .infallible_unwrap(),
                )
            }

            fn lock_async_owned(
                self: &Arc<Self>,
                key: u8,
            ) -> Pin<Box<dyn Future<Output = Self::OwnedGuard> + Send>> {
                let request = self.async_lock_owned(key, AsyncLimit::no_limit());
                Box::pin(async move { $owned_guard(request.await.infallible_unwrap()) })
            }

            fn lock_with_limit(&self, keys: &Keys, key: u8, max_entries: usize) -> Self::Guard<'_> {
                $guard(
                    self.blocking_lock(
                        key,
                        SyncLimit::SoftLimit {
                            max_entries: NonZeroUsize::new(max_entries).unwrap(),
                            on_evict: |evicted: Vec<_>| {
                                for guard in evicted {
                                    hold(keys, $guard(guard), Action::Remove);
                                }
                                Ok::<(), !>(())
                            },
                        },
                    )
                    .infallible_unwrap(),
                )
            }

            fn stream(&self) -> Pin<Box<dyn Stream<Item = Self::Guard<'_>> + '_>> {
                // The future only makes the stream. It doesn't wait for anything.
                Box::pin(support::block_on(self.lock_all_entries()).map($guard))
            }

            fn stream_owned(
                self: &Arc<Self>,
            ) -> Pin<Box<dyn Stream<Item = Self::OwnedGuard> + Send>> {
                Box::pin(support::block_on(self.lock_all_entries_owned()).map($owned_guard))
            }
        }
    };
}

type Map = LockableHashMap<u8, u32>;
/// With a clock that doesn't depend on how fast the model runs, see [support::LogicalTime].
type Cache = LockableLruCache<u8, u32, support::LogicalTime>;

impl_subject!(Map, MapGuard, OwnedMapGuard);
impl_subject!(Cache, CacheGuard, OwnedCacheGuard);

/// How a thread locks a key
#[derive(Clone, Copy)]
enum Lock {
    Blocking,
    Async,
    Try,
}

/// A map and what the scenario knows about its keys. Each thread of a scenario has a clone of this.
struct World<M> {
    map: Arc<M>,
    keys: Arc<Keys>,
}

impl<M> Clone for World<M> {
    fn clone(&self) -> Self {
        Self {
            map: Arc::clone(&self.map),
            keys: Arc::clone(&self.keys),
        }
    }
}

impl<M: Subject> World<M> {
    fn new() -> Self {
        Self {
            map: Arc::new(M::default()),
            keys: Arc::new(Keys::new()),
        }
    }

    /// Gives `key` the value 1. This is for setting a scenario up, before it starts its other threads.
    fn insert(&self, key: u8) {
        hold(&self.keys, self.map.lock(key), Action::Increment);
    }

    /// Locks `key`, does `action` and unlocks `key`.
    /// Returns whether it got the lock, which only [Lock::Try] can fail to.
    fn lock_and_unlock(&self, lock: Lock, key: u8, action: Action) -> bool {
        let guard = match lock {
            Lock::Blocking => self.map.lock(key),
            Lock::Async => support::block_on(self.map.lock_async(key)),
            Lock::Try => match self.map.lock_if_unlocked(key) {
                Some(guard) => guard,
                None => return false,
            },
        };
        hold(&self.keys, guard, action);
        true
    }

    /// What has to be true once all threads of the scenario are done (P2 and P6)
    fn assert_quiescent(self) {
        let expected = self.keys.values();
        assert_eq!(
            expected.len(),
            self.map.len(),
            "P2 violated: the map has entries that it shouldn't have anymore, or it has lost some"
        );
        let map = Arc::into_inner(self.map)
            .expect("A thread of the scenario is still running or has leaked a guard");
        // This panics if the map still has an entry without a value
        let mut entries = map.into_entries();
        entries.sort_unstable();
        assert_eq!(
            expected, entries,
            "P6 violated: the map doesn't have the values that the guards left"
        );
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Two threads lock the same key
// ---------------------------------------------------------------------------------------------------------------

/// Two threads each lock key 1 once, do something with its value and unlock it.
fn two_threads_lock_the_same_key<M: Subject>(
    name: &str,
    key_has_value: bool,
    first: (Lock, Action),
    second: (Lock, Action),
) {
    Model::new(name).check(move || {
        let world = World::<M>::new();
        if key_has_value {
            world.insert(1);
        }
        let other = spawn({
            let world = world.clone();
            move || world.lock_and_unlock(second.0, 1, second.1)
        });
        let locked = world.lock_and_unlock(first.0, 1, first.1);
        let other_locked = join(other);
        assert!(
            locked || other_locked,
            "Both threads failed to lock the key, but a `try_lock` only fails if somebody else has the key locked"
        );
        world.assert_quiescent();
    });
}

#[test]
fn blocking_lock_vs_blocking_lock_on_a_key_without_value() {
    two_threads_lock_the_same_key::<Map>(
        "blocking_lock vs blocking_lock, the key never has a value",
        false,
        (Lock::Blocking, Action::Keep),
        (Lock::Blocking, Action::Keep),
    );
}

#[test]
fn blocking_lock_vs_async_lock_that_both_insert() {
    two_threads_lock_the_same_key::<Map>(
        "blocking_lock vs async_lock, both insert",
        false,
        (Lock::Blocking, Action::Increment),
        (Lock::Async, Action::Increment),
    );
}

#[test]
fn async_lock_vs_async_lock_where_one_removes_the_value() {
    two_threads_lock_the_same_key::<Map>(
        "async_lock vs async_lock, one removes the value",
        true,
        (Lock::Async, Action::Remove),
        (Lock::Async, Action::Increment),
    );
}

#[test]
fn try_lock_vs_try_lock() {
    two_threads_lock_the_same_key::<Map>(
        "try_lock vs try_lock, both insert",
        false,
        (Lock::Try, Action::Increment),
        (Lock::Try, Action::Increment),
    );
}

#[test]
fn try_lock_vs_blocking_lock_where_one_removes_the_value() {
    two_threads_lock_the_same_key::<Map>(
        "try_lock vs blocking_lock, one removes the value",
        true,
        (Lock::Try, Action::Remove),
        (Lock::Blocking, Action::Increment),
    );
}

#[test]
fn blocking_lock_vs_blocking_lock_in_a_cache() {
    two_threads_lock_the_same_key::<Cache>(
        "LockableLruCache: blocking_lock vs blocking_lock, one removes the value",
        true,
        (Lock::Blocking, Action::Remove),
        (Lock::Blocking, Action::Increment),
    );
}

// ---------------------------------------------------------------------------------------------------------------
// A thread unlocks a key while another thread does something with the same key
// ---------------------------------------------------------------------------------------------------------------

/// The first thread has key 1 locked and unlocks it while the second thread runs `other`.
/// With `key_has_value`, the key has a value all the time. Without, it never has one.
fn unlock_vs<M: Subject>(name: &str, key_has_value: bool, other: fn(&World<M>, Action)) {
    let name = format!(
        "{name}, the key {}",
        if key_has_value {
            "has a value"
        } else {
            "never has a value"
        }
    );
    // What the second thread does if it gets the key
    let action = if key_has_value {
        Action::Increment
    } else {
        Action::Keep
    };
    Model::new(name).check(move || {
        let world = World::<M>::new();
        if key_has_value {
            world.insert(1);
        }
        let guard = acquire(&world.keys, world.map.lock(1), Action::Keep);
        let other = spawn({
            let world = world.clone();
            move || other(&world, action)
        });
        release(&world.keys, guard);
        join(other);
        world.assert_quiescent();
    });
}

#[test]
fn unlock_vs_blocking_lock() {
    for key_has_value in [false, true] {
        unlock_vs::<Map>("unlock vs blocking_lock", key_has_value, |world, action| {
            world.lock_and_unlock(Lock::Blocking, 1, action);
        });
    }
}

#[test]
fn unlock_vs_try_lock() {
    for key_has_value in [false, true] {
        unlock_vs::<Map>("unlock vs try_lock", key_has_value, |world, action| {
            world.lock_and_unlock(Lock::Try, 1, action);
        });
    }
}

/// The second thread starts an `async_lock`, polls it once and gives up if it didn't get the key.
#[test]
fn unlock_vs_async_lock_that_gives_up() {
    for key_has_value in [false, true] {
        unlock_vs::<Map>(
            "unlock vs async_lock that gets polled once and dropped",
            key_has_value,
            |world, action| {
                let request = pin!(world.map.lock_async(1));
                if let Poll::Ready(guard) = poll_once(request) {
                    hold(&world.keys, guard, action);
                }
            },
        );
    }
}

/// The lock request waits for the key already when the first thread starts to unlock the key, and the second
/// thread only drops the request. So the request can get dropped right after it was handed the lock.
#[test]
fn unlock_vs_drop_of_a_waiting_async_lock() {
    for key_has_value in [false, true] {
        Model::new(format!(
            "unlock vs drop of a waiting async_lock, the key {}",
            if key_has_value {
                "has a value"
            } else {
                "never has a value"
            }
        ))
        .check(move || {
            let world = World::<Map>::new();
            if key_has_value {
                world.insert(1);
            }
            let guard = acquire(&world.keys, world.map.lock(1), Action::Keep);
            let mut request = world.map.lock_async_owned(1);
            assert!(poll_once(request.as_mut()).is_pending());
            let other = spawn(move || std::mem::drop(request));
            release(&world.keys, guard);
            join(other);
            world.assert_quiescent();
        });
    }
}

/// The second thread goes through all entries with a `lock_all_entries` stream.
#[test]
fn unlock_vs_lock_all_entries() {
    for key_has_value in [false, true] {
        unlock_vs::<Map>(
            "unlock vs lock_all_entries",
            key_has_value,
            |world, action| {
                let mut stream = world.map.stream();
                while let Some(guard) = support::block_on(stream.next()) {
                    hold(&world.keys, guard, action);
                }
            },
        );
    }
}

/// The second thread polls a `lock_all_entries` stream once and gives up if it didn't get the key.
#[test]
fn unlock_vs_lock_all_entries_that_gives_up() {
    for key_has_value in [false, true] {
        unlock_vs::<Map>(
            "unlock vs lock_all_entries that gets polled once and dropped",
            key_has_value,
            |world, action| {
                let mut stream = world.map.stream();
                if let Poll::Ready(Some(guard)) = poll_once(pin!(stream.next())) {
                    hold(&world.keys, guard, action);
                }
            },
        );
    }
}

/// The stream waits for the key already when the first thread starts to unlock the key, and the second thread
/// only drops the stream.
#[test]
fn unlock_vs_drop_of_a_waiting_lock_all_entries_stream() {
    for key_has_value in [false, true] {
        Model::new(format!(
            "unlock vs drop of a waiting lock_all_entries stream, the key {}",
            if key_has_value {
                "has a value"
            } else {
                "never has a value"
            }
        ))
        .check(move || {
            let world = World::<Map>::new();
            if key_has_value {
                world.insert(1);
            }
            let guard = acquire(&world.keys, world.map.lock(1), Action::Keep);
            let mut stream = world.map.stream_owned();
            assert!(poll_once(pin!(stream.next())).is_pending());
            let other = spawn(move || std::mem::drop(stream));
            release(&world.keys, guard);
            join(other);
            world.assert_quiescent();
        });
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Scans: a thread goes through the entries of the map while it holds the mutex around the map
// ---------------------------------------------------------------------------------------------------------------

/// Key 1 has a value. One thread locks key 2 with a limit of one entry, so the map looks for an entry to evict,
/// which can only be key 1. The other thread locks key 1 in the meantime.
fn eviction_vs_lock<M: Subject>(model: Model) {
    model.check(|| {
        let world = World::<M>::new();
        world.insert(1);
        let other = spawn({
            let world = world.clone();
            move || {
                let guard = world.map.lock_with_limit(&world.keys, 2, 1);
                hold(&world.keys, guard, Action::Increment);
            }
        });
        world.lock_and_unlock(Lock::Blocking, 1, Action::Increment);
        join(other);
        world.assert_quiescent();
    });
}

// Without the preemption bound, this model has 1.5 million runs.
#[test]
fn eviction_vs_blocking_lock() {
    eviction_vs_lock::<Map>(
        Model::new("blocking_lock with a limit that evicts vs blocking_lock")
            .preemption_bound(6)
            .tolerate_wakers_under_map_mutex(),
    );
}

#[test]
fn eviction_vs_blocking_lock_in_a_cache() {
    eviction_vs_lock::<Cache>(
        Model::new("LockableLruCache: blocking_lock with a limit that evicts vs blocking_lock")
            .preemption_bound(6)
            .tolerate_wakers_under_map_mutex(),
    );
}

/// Keys 1 and 2 have values. One thread locks all entries that are unlocked, with
/// `lock_entries_unlocked_for_at_least`, and removes their values. The other thread locks key 1 in the meantime.
///
/// With a duration of zero, the scan takes the entries that it finds unlocked. The only entry that it unlocks
/// again while it holds the mutex around the map is one that was unlocked after the scan read the clock, and in
/// this scenario nobody waits for the entry at that point. So P5 holds here.
#[test]
fn lock_entries_unlocked_for_at_least_vs_blocking_lock() {
    Model::new("LockableLruCache: lock_entries_unlocked_for_at_least(0) vs blocking_lock").check(
        || {
            let world = World::<Cache>::new();
            world.insert(1);
            world.insert(2);
            let other = spawn({
                let world = world.clone();
                move || {
                    for guard in world.map.lock_entries_unlocked_for_at_least(Duration::ZERO) {
                        hold(&world.keys, CacheGuard(guard), Action::Remove);
                    }
                }
            });
            world.lock_and_unlock(Lock::Blocking, 1, Action::Increment);
            join(other);
            world.assert_quiescent();
        },
    );
}

/// Further back than any entry of a model was unlocked. [support::LogicalTime] goes ahead by a nanosecond each
/// time it gets read.
const LONG_AGO: Duration = Duration::from_micros(1);

/// A scan that looks at an entry locks it for a moment. A `try_lock` at that moment must not fail because of that.
#[test]
fn try_lock_doesnt_fail_because_a_scan_looks_at_the_entry() {
    Model::new("LockableLruCache: lock_entries_unlocked_for_at_least that only looks vs try_lock")
        .check(|| {
            let world = World::<Cache>::new();
            world.insert(1);
            let other = spawn({
                let world = world.clone();
                move || {
                    let found = world.map.lock_entries_unlocked_for_at_least(LONG_AGO);
                    assert_eq!(0, found.count());
                }
            });
            assert!(
                world.lock_and_unlock(Lock::Try, 1, Action::Increment),
                "`try_lock` failed although nobody had the key locked"
            );
            join(other);
            world.assert_quiescent();
        });
}

// ---------------------------------------------------------------------------------------------------------------
// More threads, more keys, and the lock pool
// ---------------------------------------------------------------------------------------------------------------

/// One thread locks key 1 twice in a row, the other one once. The entry of the key can go away after the first
/// time and come back for the second, while the other thread still has the old one.
#[test]
fn blocking_lock_twice_vs_blocking_lock() {
    Model::new("blocking_lock twice vs blocking_lock, the key never has a value")
        .preemption_bound(6)
        .check(|| {
            let world = World::<Map>::new();
            let other = spawn({
                let world = world.clone();
                move || world.lock_and_unlock(Lock::Blocking, 1, Action::Keep)
            });
            world.lock_and_unlock(Lock::Blocking, 1, Action::Keep);
            world.lock_and_unlock(Lock::Blocking, 1, Action::Keep);
            join(other);
            world.assert_quiescent();
        });
}

// With a bound of 4, this model has 310 thousand runs, and with 5, 2.8 million.
#[test]
fn three_threads_lock_the_same_key() {
    Model::new("blocking_lock vs blocking_lock vs blocking_lock, the key never has a value")
        .preemption_bound(3)
        .check(|| {
            let world = World::<Map>::new();
            let others = [(); 2].map(|()| {
                spawn({
                    let world = world.clone();
                    move || world.lock_and_unlock(Lock::Blocking, 1, Action::Keep)
                })
            });
            world.lock_and_unlock(Lock::Blocking, 1, Action::Keep);
            for other in others {
                join(other);
            }
            world.assert_quiescent();
        });
}

#[test]
fn two_threads_lock_different_keys() {
    Model::new("blocking_lock vs blocking_lock on different keys, both insert").check(|| {
        let world = World::<Map>::new();
        let other = spawn({
            let world = world.clone();
            move || world.lock_and_unlock(Lock::Blocking, 2, Action::Increment)
        });
        world.lock_and_unlock(Lock::Blocking, 1, Action::Increment);
        join(other);
        world.assert_quiescent();
    });
}

#[test]
fn lock_pool() {
    Model::new("LockPool: blocking_lock vs async_lock").check(|| {
        let pool = Arc::new(LockPool::<u8>::new());
        let guards = Arc::new(AtomicUsize::new(0));
        let enter_and_leave = |guards: &AtomicUsize| {
            assert_eq!(0, guards.fetch_add(1, SeqCst), "P1 violated");
            assert_eq!(1, guards.fetch_sub(1, SeqCst), "P1 violated");
        };
        let other = spawn({
            let pool = Arc::clone(&pool);
            let guards = Arc::clone(&guards);
            move || {
                let guard = support::block_on(pool.async_lock(1));
                enter_and_leave(&guards);
                std::mem::drop(guard);
            }
        });
        let guard = pool.blocking_lock(1);
        enter_and_leave(&guards);
        std::mem::drop(guard);
        join(other);
        assert_eq!(0, pool.num_locked(), "P2 violated: a key is still locked");
    });
}

// ---------------------------------------------------------------------------------------------------------------
// The checks themselves. They have to fail when there is something to find, and no mutation of the map that
// was tried got as far as P1 or P6: an assertion of the map itself, P2 or P5 failed first.
// ---------------------------------------------------------------------------------------------------------------

/// Two threads lock key 1 in two different maps that share what the scenario knows about the keys. To the
/// checks, that looks like one map that gives out two guards for one key. loom has to find a run in which both
/// threads have their guard at the same time.
#[test]
#[should_panic(expected = "P1 violated")]
fn the_check_of_p1_fails_if_two_guards_have_the_same_key() {
    Model::new("self-test of P1: two maps that share the knowledge about the keys").check(|| {
        let world = World::<Map>::new();
        let other_world = World {
            map: Arc::new(Map::default()),
            keys: Arc::clone(&world.keys),
        };
        let other = spawn(move || {
            other_world.lock_and_unlock(Lock::Blocking, 1, Action::Keep);
        });
        world.lock_and_unlock(Lock::Blocking, 1, Action::Keep);
        join(other);
    });
}

/// The same with a value: the guard of the second map doesn't show the value that the guard of the first map
/// left.
#[test]
#[should_panic(expected = "P6 violated")]
fn the_check_of_p6_fails_if_a_guard_doesnt_show_the_last_value() {
    Model::new("self-test of P6: two maps that share the knowledge about the keys").check(|| {
        let world = World::<Map>::new();
        let other_world = World {
            map: Arc::new(Map::default()),
            keys: Arc::clone(&world.keys),
        };
        world.insert(1);
        other_world.lock_and_unlock(Lock::Blocking, 1, Action::Keep);
    });
}

// ---------------------------------------------------------------------------------------------------------------
// A known problem of the map: the TODO in invariant 3. These tests pass because the map fails them. Once the
// scans don't unlock entries under the mutex around the map anymore, these tests fail and can check for the
// opposite, and the scenarios above don't need `tolerate_wakers_under_map_mutex` anymore.
//
// They then need a replacement for one more thing they do today. loom only tries the orders of the steps that it
// gets told about, which `src/utils/sync_loom.rs` does with a `Probe` for the reference count and for the lock of
// each entry. If these stopped being steps for loom, the three tests here would be the only ones to fail. All the
// others would still pass, and fast, because loom would have hardly any orders left to try. A lower bound on the
// number of runs of a small model would notice that too.
// ---------------------------------------------------------------------------------------------------------------

/// The scan that looks for entries to evict unlocks entries while it holds the mutex around the map, in two
/// places: it tells whether an entry is locked by locking it for a moment, and it lets go of an entry again
/// that it has locked and found without a value. A lock request that looked the entry up before can start to
/// wait for it in such a moment. Then the scan hands it the lock when it unlocks the entry, and calls its waker.
///
/// The run that this test stops at is of the second kind (`LOCKABLE_LOOM_TRACE=1` with `-- --nocapture` shows
/// it): the value of key 1 got evicted, its entry is still in the map because the other thread has looked it
/// up, and so the scan comes by a second time.
#[test]
#[should_panic(expected = "P5 violated")]
fn eviction_scan_wakes_a_lock_request_under_the_map_mutex() {
    eviction_vs_lock::<Map>(Model::new(
        "Known problem: blocking_lock with a limit that evicts vs blocking_lock, with P5",
    ));
}

/// The same for the scan of `lock_entries_unlocked_for_at_least`, at the first entry that wasn't unlocked for
/// long enough.
#[test]
#[should_panic(expected = "P5 violated")]
fn lock_entries_unlocked_for_at_least_wakes_a_lock_request_under_the_map_mutex() {
    Model::new(
        "Known problem: lock_entries_unlocked_for_at_least that only looks vs blocking_lock, with P5",
    )
    .check(|| {
        let world = World::<Cache>::new();
        world.insert(1);
        let other = spawn({
            let world = world.clone();
            move || {
                let found = world.map.lock_entries_unlocked_for_at_least(LONG_AGO);
                assert_eq!(0, found.count());
            }
        });
        world.lock_and_unlock(Lock::Blocking, 1, Action::Increment);
        join(other);
        world.assert_quiescent();
    });
}

/// What that does to a waker that uses the map itself, like the waker of an executor that polls the task right
/// away: the thread of the scan locks the mutex around the map a second time.
#[test]
#[should_panic(expected = "deadlock")]
fn waker_that_uses_the_map_deadlocks_with_a_scan() {
    struct UsesTheMap {
        map: Arc<Cache>,
        woken: loom::sync::Notify,
    }

    impl Wake for UsesTheMap {
        fn wake(self: Arc<Self>) {
            self.wake_by_ref();
        }

        fn wake_by_ref(self: &Arc<Self>) {
            self.map.num_entries_or_locked();
            self.woken.notify();
        }
    }

    Model::new("Known problem: lock_entries_unlocked_for_at_least that only looks vs async_lock with a waker that uses the map")
        .tolerate_wakers_under_map_mutex()
        .check(|| {
            let world = World::<Cache>::new();
            world.insert(1);
            let other = spawn({
                let world = world.clone();
                move || {
                    let found = world.map.lock_entries_unlocked_for_at_least(LONG_AGO);
                    assert_eq!(0, found.count());
                }
            });
            {
                let uses_the_map = Arc::new(UsesTheMap {
                    map: Arc::clone(&world.map),
                    woken: loom::sync::Notify::new(),
                });
                let waker = Waker::from(Arc::clone(&uses_the_map));
                let mut request = pin!(world.map.lock_async(1));
                let guard = loop {
                    match request.as_mut().poll(&mut Context::from_waker(&waker)) {
                        Poll::Ready(guard) => break guard,
                        Poll::Pending => uses_the_map.woken.wait(),
                    }
                };
                hold(&world.keys, guard, Action::Increment);
            }
            join(other);
            world.assert_quiescent();
        });
}
