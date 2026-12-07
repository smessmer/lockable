//! The `on_evict` closure of a locking call gets dropped while the call holds the mutex around all entries.
//!
//! `LockableMapImpl::_lock_entries_for_key_sync` and `_lock_entries_for_key_async` take the limit by value. With
//! a `SoftLimit`, the match arm that has bound `on_evict` returns the lock on the mutex around all entries
//! (`entries`) to the caller, so the closure and everything it owns get dropped at the end of that arm, while
//! `entries` is locked. That happens in every call of `blocking_lock`, `try_lock`, `async_lock` and
//! `try_lock_async` (and of their `_owned` variants) with a `SoftLimit` that doesn't return an error, whether
//! or not anything had to be evicted.
//!
//! Dropping what the closure owns is user code:
//!  - If it owns a guard of the same map, dropping that guard locks `entries`. The thread holds that mutex
//!    already, so it hangs forever, and it never releases `entries`, so every other thread that uses the map
//!    hangs as well. The same goes for a lock request that waits and for a stream of `lock_all_entries` that
//!    waits for an entry.
//!  - If a destructor panics, `entries` stays locked for good: the lock on it is the value of that match arm,
//!    and Rust (1.100) doesn't drop the value of an arm when the destructor of one of the arm's variables
//!    panics. The map isn't poisoned, every later call on it hangs.
//!  - Whatever else a destructor does, no other thread can use the map in the meantime.
//!
//! In the tests of the first part, `on_evict` never gets called, and each test exists once for each of the four
//! calls. The module `key_panics` at the end is about the calls in which a method of the key panics.
//!
//! Uses only the public API. Run with:
//!   cargo test --test on_evict_closure_dropped_under_the_map_wide_mutex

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

/// One of the calls that take a limit. It locks the key with a `SoftLimit` that is far away and whose
/// `on_evict` owns the given object, and unlocks the key again if it got it.
type Call = for<'a> fn(&'a Map, i64, Box<dyn Owned + 'a>);

fn max_entries() -> NonZeroUsize {
    NonZeroUsize::new(10).unwrap()
}

fn blocking_lock<'a>(map: &'a Map, key: i64, owned: Box<dyn Owned + 'a>) {
    let guard = map
        .blocking_lock(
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

fn try_lock<'a>(map: &'a Map, key: i64, owned: Box<dyn Owned + 'a>) {
    let guard = map
        .try_lock(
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

fn async_lock<'a>(map: &'a Map, key: i64, owned: Box<dyn Owned + 'a>) {
    let guard = block_on(map.async_lock(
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

fn try_lock_async<'a>(map: &'a Map, key: i64, owned: Box<dyn Owned + 'a>) {
    let guard = block_on(map.try_lock_async(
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

/// The closure owns a guard for key 1, the call is for key 2.
/// At `5e4e2c2`, the call hangs.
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
/// doesn't need the closure anymore.
/// At `5e4e2c2`, the call hangs.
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
/// At `5e4e2c2`, the call hangs.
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
/// At `5e4e2c2`, the call hangs.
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

/// When it gets dropped, it lets another thread use the map and reports whether that thread got its answer.
/// `num_entries_or_locked` locks the mutex around all entries, so if it doesn't answer, somebody holds that
/// mutex.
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
        let map_was_usable = receiver.recv_timeout(Duration::from_secs(2)).is_ok();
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
/// At `5e4e2c2`, they can't.
fn map_is_usable_while_the_closure_gets_dropped(call: Call) {
    let map = Arc::new(Map::new());
    let (sender, receiver) = mpsc::channel();
    let owned = UsesTheMapWhenDropped {
        map: Arc::clone(&map),
        report_whether_the_map_was_usable: sender,
    };
    call(&map, 2, Box::new(owned));
    assert_eq!(
        Ok(true),
        receiver.try_recv(),
        "The closure got dropped while the mutex around all entries was locked",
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
/// At `5e4e2c2`, the map can't be used anymore: every call on it hangs.
fn destructor_of_what_the_closure_owns_panics(call: Call, key_has_a_value: bool) {
    let map = Arc::new(Map::new());
    if key_has_a_value {
        map.blocking_lock(2, SyncLimit::no_limit())
            .infallible_unwrap()
            .insert(String::from("Value"));
    }
    let expected_num_entries = if key_has_a_value { 1 } else { 0 };
    let expected_value = key_has_a_value.then(|| String::from("Value"));

    let result = catch_unwind(AssertUnwindSafe(|| {
        call(&map, 2, Box::new(PanicsWhenDropped));
    }));
    let panic_message = result.err().map(|payload| {
        payload
            .downcast_ref::<String>()
            .cloned()
            .unwrap_or_default()
    });
    assert_eq!(Some(String::from(PANIC_MESSAGE)), panic_message);

    let num_entries = {
        let map = Arc::clone(&map);
        outcome_of(move || map.num_entries_or_locked())
    };
    assert_eq!(
        Outcome::Returned(expected_num_entries),
        num_entries,
        "`Hangs`: the mutex around all entries is still locked. `Panicked`: the map is poisoned.",
    );
    let guard = map
        .try_lock(2, SyncLimit::no_limit())
        .infallible_unwrap()
        .expect("The key is still locked");
    assert_eq!(expected_value.as_ref(), guard.value());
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
        }
    };
}

tests_for!(blocking_lock);
tests_for!(try_lock);
tests_for!(async_lock);
tests_for!(try_lock_async);

/// A method of the key panics inside the call: `K::hash`, `K::eq` or `K::clone`, in its first call, in its
/// second call and so on, until the call gets through without a panic. The call runs most of them while it
/// holds the mutex around all entries, and the panic then unwinds through that place. In each of these runs,
/// the closure has to get dropped exactly once, and not while that mutex is locked: on a panic, the unwinding
/// has to release the mutex before it drops the closure.
///
/// Here `on_evict` does get called, in the runs in which the map is at its limit. Each test is for one of the
/// four calls and its `_owned` variant.
/// At `5e4e2c2`, each test fails in its first run, with the mutex locked.
mod key_panics {
    use super::{Outcome, outcome_of};
    use futures::executor::block_on;
    use lockable::{AsyncLimit, InfallibleUnwrap, LockableHashMap, SyncLimit};
    use std::cell::Cell;
    use std::hash::{Hash, Hasher};
    use std::num::NonZeroUsize;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::{Arc, Mutex, Once, mpsc};
    use std::time::Duration;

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

    type Map = LockableHashMap<Key, String>;

    /// The panics of [Key] are expected, hundreds of them. Don't print them.
    fn dont_print_the_panics_of_the_key() {
        static ONCE: Once = Once::new();
        ONCE.call_once(|| {
            let print = std::panic::take_hook();
            std::panic::set_hook(Box::new(move |panic_info| {
                let is_from_the_key = panic_info
                    .payload()
                    .downcast_ref::<String>()
                    .is_some_and(|message| message.starts_with(KEY_PANIC_MESSAGE));
                if !is_from_the_key {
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

    const SETUPS: [Setup; 5] = [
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
    ];

    /// One call, in which `method` panics after `calls_before_the_panic` calls that go through.
    /// Returns whether the call panicked, and what the object that the closure owns saw when it got dropped.
    fn run(
        call: Call,
        setup: Setup,
        method: Method,
        calls_before_the_panic: usize,
    ) -> (bool, Vec<MapWideMutex>) {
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

        macro_rules! sync_limit {
            () => {
                SyncLimit::SoftLimit {
                    max_entries,
                    on_evict: move |evicted: Vec<_>| {
                        let _owned_by_the_closure = &owned;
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
            Call::BlockingLock => drop(map.blocking_lock(key, sync_limit!())),
            Call::BlockingLockOwned => drop(map.blocking_lock_owned(key, sync_limit!())),
            Call::TryLock => drop(map.try_lock(key, sync_limit!())),
            Call::TryLockOwned => drop(map.try_lock_owned(key, sync_limit!())),
            Call::AsyncLock => drop(block_on(map.async_lock(key, async_limit!()))),
            Call::AsyncLockOwned => drop(block_on(map.async_lock_owned(key, async_limit!()))),
            Call::TryLockAsync => drop(block_on(map.try_lock_async(key, async_limit!()))),
            Call::TryLockOwnedAsync => {
                drop(block_on(map.try_lock_owned_async(key, async_limit!())))
            }
        }));
        PANICS.with(|panics| panics.set(None));

        let seen = seen.lock().unwrap().clone();
        (result.is_err(), seen)
    }

    fn closure_is_dropped_once_and_not_under_the_mutex(calls: [Call; 2]) {
        dont_print_the_panics_of_the_key();
        let mut num_runs_with_a_panic = 0;
        for call in calls {
            for setup in SETUPS {
                for method in [Method::Hash, Method::Eq, Method::Clone] {
                    for calls_before_the_panic in 0.. {
                        let outcome =
                            outcome_of(move || run(call, setup, method, calls_before_the_panic));
                        let Outcome::Returned((call_panicked, seen)) = outcome else {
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
                            "{call:?}, {}, Key::{method:?} panics after {calls_before_the_panic} calls (the call panicked: {call_panicked}). What the closure saw of the mutex around all entries, each time it got dropped: {seen:?}",
                            setup.name,
                        );
                        if !call_panicked {
                            // The call makes fewer calls of that method than it takes to get to the panic
                            break;
                        }
                        num_runs_with_a_panic += 1;
                    }
                }
            }
        }
        // 5 setups, 3 methods, 2 calls. `K::hash` gets called in each of them.
        assert!(
            num_runs_with_a_panic >= 10,
            "Only {num_runs_with_a_panic} runs with a panic",
        );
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
