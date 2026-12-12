//! When a `lock_all_entries` stream gets dropped, it has to drop all of its lock requests, also if dropping one
//! of them panics.
//!
//! A stream has one lock request for each entry that somebody else had locked when the stream got to it.
//! Dropping a lock request can panic, for example:
//!  - if the map is poisoned, see tests/poisoned_map.rs,
//!  - if the destructor of its key panics,
//!  - if `Hash` or `Eq` of its key panics in its cleanup, which removes the entry from the map if the entry has
//!    no value and nobody else has a reference to it,
//!  - if the request has the lock by then and the waker of the next lock request in line, which gets the lock
//!    at that point, panics.
//!
//! A lock request that the stream doesn't drop keeps its place in line, and it keeps the lock if it has the lock
//! or gets it later. Nothing polls it anymore, so whoever is in line behind it waits forever.
//!
//! The panic has to come out of the drop. And it has to stay one panic if only one thing panics: on a poisoned
//! map, dropping a lock request panics unless a panic is unwinding already, so the other lock requests of the
//! stream must not each add a panic of their own.
//!
//! If dropping another lock request panics while the first panic is unwinding, that panic must not come out of
//! the drop, which would abort the process. The stream still has to drop the lock requests that are left.

use futures::Stream;
use futures::executor::block_on;
#[cfg(feature = "lru")]
use lockable::LockableLruCache;
use lockable::{AsyncLimit, InfallibleUnwrap, LockableHashMap, SyncLimit};
use std::any::Any;
use std::cell::Cell;
use std::future::Future;
use std::hash::{Hash, Hasher};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::pin::Pin;
use std::sync::{Arc, Once};
use std::task::{Context, Poll, Wake, Waker};

/// The number of keys in the map. Somebody holds each of them when the stream gets made.
const NUM_KEYS: usize = 4;

/// The number of keys that the stream waits for in a [Scenario] in which it has a key left: all but the last
/// two. It has returned the entry of the key after them, and it hasn't gotten to the last key.
const NUM_KEYS_BEFORE_THE_RETURNED_ENTRY: usize = NUM_KEYS - 2;

/// What a poisoned map panics with, shortened by [message_of]
const MAP_IS_POISONED: &str = "The map is poisoned";

/// A method of [Key] that can be told to panic
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Method {
    Hash,
    Eq,
    Drop,
}

thread_local! {
    /// A method of [Key], and how many of its next calls on this thread panic
    static KEY_PANICS: Cell<Option<(Method, usize)>> = const { Cell::new(None) };
    /// Whether the next call of a [TestWaker] on this thread panics
    static NEXT_WAKE_PANICS: Cell<bool> = const { Cell::new(false) };
    /// The number of panics that have started on this thread, see [count_panics]
    static NUM_PANICS: Cell<usize> = const { Cell::new(0) };
}

fn panic_if_told_to(method: Method) {
    if let Some((panicking_method, times)) = KEY_PANICS.get()
        && panicking_method == method
    {
        KEY_PANICS.set((times > 1).then_some((method, times - 1)));
        panic!("{method:?} of a key panicked on purpose");
    }
}

/// A key whose `Hash`, `Eq` and destructor panic when [KEY_PANICS] tells them to
#[derive(Clone, Debug)]
struct Key(usize);

impl Hash for Key {
    fn hash<H: Hasher>(&self, state: &mut H) {
        panic_if_told_to(Method::Hash);
        self.0.hash(state);
    }
}

impl PartialEq for Key {
    fn eq(&self, other: &Self) -> bool {
        panic_if_told_to(Method::Eq);
        self.0 == other.0
    }
}

impl Eq for Key {}

impl Drop for Key {
    fn drop(&mut self) {
        panic_if_told_to(Method::Drop);
    }
}

/// A waker that does nothing, or panics if [NEXT_WAKE_PANICS] is set
struct TestWaker;

impl Wake for TestWaker {
    fn wake(self: Arc<Self>) {
        if NEXT_WAKE_PANICS.take() {
            panic!("The waker of a lock request panicked on purpose");
        }
    }
}

/// Makes the panic hook of this test binary count the panics of each thread in [NUM_PANICS].
/// A panic that gets caught still counts, and so does one that starts while another one is unwinding.
fn count_panics() {
    static HOOK: Once = Once::new();
    HOOK.call_once(|| {
        let previous_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            let _ = NUM_PANICS.try_with(|num_panics| num_panics.set(num_panics.get() + 1));
            previous_hook(info);
        }));
    });
}

/// The message of a panic. The message that a poisoned map panics with is long, so this replaces it with
/// [MAP_IS_POISONED].
fn message_of(panic: Box<dyn Any + Send>) -> String {
    let message = panic
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| panic.downcast_ref::<&str>().copied())
        .unwrap_or("A panic without a message");
    if message.contains("is poisoned") {
        String::from(MAP_IS_POISONED)
    } else {
        String::from(message)
    }
}

/// Drops `value`. Returns the message of the panic that came out of that, and the number of panics that
/// started in the meantime.
fn drop_and_catch<T>(value: T) -> (Option<String>, usize) {
    let num_panics_before = NUM_PANICS.get();
    let result = catch_unwind(AssertUnwindSafe(|| std::mem::drop(value)));
    let num_panics = NUM_PANICS.get() - num_panics_before;
    (result.err().map(message_of), num_panics)
}

/// Like [drop_and_catch], but `value` gets dropped while a panic is unwinding. If a panic came out of a
/// destructor then and nothing caught it, the process would abort. So `value` gets dropped inside a destructor
/// that catches it.
fn drop_and_catch_while_a_panic_unwinds<T>(value: T) -> (Option<String>, usize) {
    struct DropsAndCatches<'a, T> {
        value: Option<T>,
        result: &'a mut Option<(Option<String>, usize)>,
    }

    impl<T> Drop for DropsAndCatches<'_, T> {
        fn drop(&mut self) {
            *self.result = Some(drop_and_catch(self.value.take()));
        }
    }

    let mut result = None;
    let unwinding: Result<(), _> = catch_unwind(AssertUnwindSafe(|| {
        let _drops_and_catches = DropsAndCatches {
            value: Some(value),
            result: &mut result,
        };
        panic!("A panic that has nothing to do with the stream");
    }));
    assert!(unwinding.is_err());
    result.expect("The value didn't get dropped")
}

/// What panics in user code while the stream gets dropped
#[derive(Clone, Copy, Debug)]
enum Trigger {
    Nothing,
    /// A method of a key, in this many of its calls
    Key(Method, usize),
    /// The waker of the next lock request in line
    Waker,
}

/// What happens around the drop of the stream. `Scenario::new` is the plain case, and the tests change the
/// fields that they are about.
#[derive(Clone, Copy, Debug)]
struct Scenario {
    trigger: Trigger,
    /// Whether the holders of the keys unlock before the stream gets dropped. The stream's lock requests have
    /// the locks then. Otherwise they are still waiting.
    stream_has_the_locks: bool,
    /// Whether the map is poisoned when the stream gets dropped. Dropping a lock request panics then, unless a
    /// panic is unwinding already.
    map_is_poisoned: bool,
    /// The position of a key that has no lock request behind the stream, in the order in which the stream goes
    /// through the keys. Its entry is the one that the cleanup of the stream's lock request removes.
    key_without_a_request: Option<usize>,
    /// Whether the stream has gotten to a part of the keys only. It waits for the first
    /// [NUM_KEYS_BEFORE_THE_RETURNED_ENTRY] keys, has returned the entry of the next one, which nobody had
    /// locked, and hasn't gotten to the last one.
    stream_has_a_key_left: bool,
    /// Whether a panic is unwinding already when the stream gets dropped
    while_a_panic_unwinds: bool,
    /// Whether the stream is done with the first key before it gets dropped: it has gotten the lock that it
    /// waited for, found no value and given the lock up again. It has one lock request less to drop then.
    stream_is_done_with_a_key: bool,
}

impl Scenario {
    fn new(trigger: Trigger, stream_has_the_locks: bool) -> Self {
        Self {
            trigger,
            stream_has_the_locks,
            map_is_poisoned: false,
            key_without_a_request: None,
            stream_has_a_key_left: false,
            while_a_panic_unwinds: false,
            stream_is_done_with_a_key: false,
        }
    }
}

/// What became of a lock request that was in line behind the stream, once the stream is gone and the holders
/// of the keys have unlocked
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Request {
    GotTheLock,
    Panicked,
    /// Its key is locked, and nobody is left who could unlock it
    WaitsForever,
}

#[derive(Debug, PartialEq, Eq)]
struct Outcome {
    /// The message of the panic that came out of dropping the stream
    panic: Option<String>,
    /// The number of panics that started while the stream got dropped
    num_panics: usize,
    /// The lock requests that were in line behind the stream, in the order of their keys in the stream
    requests: Vec<Request>,
    /// The number of entries that are left in the map once the lock requests have given up their locks.
    /// `None` if the map is poisoned, which can't tell.
    entries_left: Option<usize>,
}

impl Outcome {
    /// The outcome if everything is as it should be: `panic` came out of the drop, and it is the only panic if
    /// there is one. The `num_requests` lock requests behind the stream got their locks.
    fn expected(panic: Option<&str>, num_requests: usize, entries_left: Option<usize>) -> Self {
        Self {
            panic: panic.map(String::from),
            num_panics: usize::from(panic.is_some()),
            requests: vec![Request::GotTheLock; num_requests],
            entries_left,
        }
    }
}

/// Tells what became of `request`, and returns what it returned if it got the lock
fn outcome_of<F: Future>(
    request: &mut Pin<Box<F>>,
    context: &mut Context<'_>,
) -> (Request, Option<F::Output>) {
    // Nothing happens between the polls. More than one of them only shows that polling again doesn't help.
    for _ in 0..3 {
        match catch_unwind(AssertUnwindSafe(|| request.as_mut().poll(context))) {
            Ok(Poll::Ready(lock)) => return (Request::GotTheLock, Some(lock)),
            Ok(Poll::Pending) => {}
            Err(_) => return (Request::Panicked, None),
        }
    }
    (Request::WaitsForever, None)
}

macro_rules! instantiate_tests {
    ($lockable_type:ident, $lock_all_entries:ident, $module_name:ident) => {
        mod $module_name {
            use super::*;

            type Map = $lockable_type<Key, String>;

            /// A lock request for `key`, which somebody else has locked, that is in line for it
            fn lock_request_that_waits<'a>(
                map: &'a Map,
                key: Key,
                context: &mut Context<'_>,
            ) -> Pin<Box<impl Future + use<'a>>> {
                let mut request = Box::pin(map.async_lock(key, AsyncLimit::no_limit()));
                assert!(request.as_mut().poll(context).is_pending());
                request
            }

            fn is_poisoned(map: &Map) -> bool {
                match catch_unwind(AssertUnwindSafe(|| map.num_entries_or_locked())) {
                    Ok(_) => false,
                    Err(panic) => {
                        assert_eq!(MAP_IS_POISONED, message_of(panic));
                        true
                    }
                }
            }

            /// A locking call hashes its key while the map holds the mutex around all its entries
            fn poison(map: &Map) {
                KEY_PANICS.set(Some((Method::Hash, 1)));
                let result = catch_unwind(AssertUnwindSafe(|| {
                    let _ = map.blocking_lock(Key(NUM_KEYS), SyncLimit::no_limit());
                }));
                assert!(result.is_err(), "Key::hash didn't panic");
                assert!(is_poisoned(map));
            }

            /// Somebody holds all keys. A stream waits for them, and behind the stream there is one more lock
            /// request for each key that the stream waits for. Then the stream gets dropped, and the holders
            /// unlock, before or after that.
            fn stream_gets_dropped(scenario: Scenario) -> Outcome {
                count_panics();
                let map = Arc::new(Map::new());
                let waker = Waker::from(Arc::new(TestWaker));
                let mut context = Context::from_waker(&waker);

                // Somebody holds each key. None of the keys has a value.
                let mut guards: Vec<_> = (0..NUM_KEYS)
                    .map(|key| {
                        let guard = map.blocking_lock(Key(key), SyncLimit::no_limit());
                        Some(guard.infallible_unwrap())
                    })
                    .collect();
                // The order in which the stream goes through the keys
                let keys = map.keys_with_entries_or_locked();
                assert_eq!(NUM_KEYS, keys.len());

                let num_keys_that_the_stream_waits_for = if scenario.stream_has_a_key_left {
                    // The key after the ones that the stream waits for gets a value, and its holder unlocks.
                    // That leaves the order of the keys as it is.
                    let key = &keys[NUM_KEYS_BEFORE_THE_RETURNED_ENTRY];
                    let mut guard = guards[key.0].take().unwrap();
                    guard.insert(String::from("A value"));
                    std::mem::drop(guard);
                    assert_eq!(keys, map.keys_with_entries_or_locked());
                    NUM_KEYS_BEFORE_THE_RETURNED_ENTRY
                } else {
                    NUM_KEYS
                };

                let mut stream = Box::pin(block_on(map.$lock_all_entries()));
                match stream.as_mut().poll_next(&mut context) {
                    // The stream is in line for all keys
                    Poll::Pending => assert!(!scenario.stream_has_a_key_left),
                    // The stream is in line for the keys before this entry, and it gets to the key after it
                    // when it gets polled again
                    Poll::Ready(Some(_entry)) => assert!(scenario.stream_has_a_key_left),
                    Poll::Ready(None) => panic!("The stream has ended"),
                }
                let first_key = keys[0].0;
                let mut requests = Vec::new();
                for (position, key) in keys
                    .into_iter()
                    .enumerate()
                    .take(num_keys_that_the_stream_waits_for)
                {
                    if Some(position) != scenario.key_without_a_request {
                        requests.push(lock_request_that_waits(&map, key, &mut context));
                    }
                }

                if scenario.stream_is_done_with_a_key {
                    // The holder of the first key unlocks, and the stream gets polled. It gets the lock, finds no
                    // value and gives the lock up again, which hands it to the lock request behind the stream.
                    guards[first_key] = None;
                    assert!(stream.as_mut().poll_next(&mut context).is_pending());
                }

                if scenario.stream_has_the_locks {
                    // The holders unlock. The stream doesn't get polled, so its lock requests keep the locks
                    // that they get handed here.
                    guards.clear();
                }

                if scenario.map_is_poisoned {
                    poison(&map);
                }
                match scenario.trigger {
                    Trigger::Nothing => {}
                    Trigger::Key(method, times) => KEY_PANICS.set(Some((method, times))),
                    Trigger::Waker => NEXT_WAKE_PANICS.set(true),
                }
                let (panic, num_panics) = if scenario.while_a_panic_unwinds {
                    drop_and_catch_while_a_panic_unwinds(stream)
                } else {
                    drop_and_catch(stream)
                };
                // Nothing is told to panic from here on, also if the stream didn't get to it
                KEY_PANICS.set(None);
                NEXT_WAKE_PANICS.set(false);

                // The holders unlock, if they haven't yet. If the map is poisoned, that panics, and the key is
                // unlocked all the same.
                let map_is_poisoned = is_poisoned(&map);
                for guard in guards.into_iter().flatten() {
                    let result = catch_unwind(AssertUnwindSafe(|| std::mem::drop(guard)));
                    assert_eq!(map_is_poisoned, result.is_err());
                }

                let (request_outcomes, locks): (Vec<_>, Vec<_>) = requests
                    .iter_mut()
                    .map(|request| outcome_of(request, &mut context))
                    .unzip();
                let entries_left = if map_is_poisoned {
                    // Dropping a guard or a lock request panics if the map is poisoned
                    std::mem::forget(locks);
                    std::mem::forget(requests);
                    None
                } else {
                    std::mem::drop(locks);
                    std::mem::drop(requests);
                    Some(map.num_entries_or_locked())
                };
                Outcome {
                    panic,
                    num_panics,
                    requests: request_outcomes,
                    entries_left,
                }
            }

            /// Control: dropping the stream gives up its place in line for each key, and the locks if it has
            /// them
            #[test]
            fn nothing_panics() {
                for stream_has_the_locks in [false, true] {
                    let scenario = Scenario::new(Trigger::Nothing, stream_has_the_locks);
                    assert_eq!(
                        Outcome::expected(None, NUM_KEYS, Some(0)),
                        stream_gets_dropped(scenario),
                        "{scenario:?}"
                    );
                }
            }

            /// Dropping a lock request panics if the map is poisoned
            #[test]
            fn the_map_is_poisoned() {
                for stream_has_the_locks in [false, true] {
                    let scenario = Scenario {
                        map_is_poisoned: true,
                        ..Scenario::new(Trigger::Nothing, stream_has_the_locks)
                    };
                    assert_eq!(
                        Outcome::expected(Some(MAP_IS_POISONED), NUM_KEYS, None),
                        stream_gets_dropped(scenario),
                        "{scenario:?}"
                    );
                }
            }

            /// A lock request has a clone of its key
            #[test]
            fn the_destructor_of_a_key_panics() {
                for stream_has_the_locks in [false, true] {
                    let scenario =
                        Scenario::new(Trigger::Key(Method::Drop, 1), stream_has_the_locks);
                    assert_eq!(
                        Outcome::expected(
                            Some("Drop of a key panicked on purpose"),
                            NUM_KEYS,
                            Some(0)
                        ),
                        stream_gets_dropped(scenario),
                        "{scenario:?}"
                    );
                }
            }

            /// Each panic after the first one starts while the first one is unwinding. If it came out of the
            /// drop of the stream, it would abort the process. So the first one comes out, and the stream
            /// still drops all of its lock requests.
            #[test]
            fn the_destructors_of_several_keys_panic() {
                for num_keys_that_panic in 2..=NUM_KEYS {
                    for stream_has_the_locks in [false, true] {
                        let scenario = Scenario::new(
                            Trigger::Key(Method::Drop, num_keys_that_panic),
                            stream_has_the_locks,
                        );
                        let expected = Outcome {
                            num_panics: num_keys_that_panic,
                            ..Outcome::expected(
                                Some("Drop of a key panicked on purpose"),
                                NUM_KEYS,
                                Some(0),
                            )
                        };
                        assert_eq!(expected, stream_gets_dropped(scenario), "{scenario:?}");
                    }
                }
            }

            /// The cleanup of a lock request removes its entry from the map if the entry has no value and
            /// nobody else has a reference to it. That is the case for the key that has no lock request behind
            /// the stream. The map hashes the key for that, while it holds the mutex around all its entries, so
            /// the map is poisoned afterwards.
            ///
            /// In which order the stream drops its lock requests is up to the stream, so the key is at each
            /// position once.
            #[test]
            fn hash_of_a_key_panics_in_the_cleanup() {
                for key_without_a_request in 0..NUM_KEYS {
                    let scenario = Scenario {
                        key_without_a_request: Some(key_without_a_request),
                        ..Scenario::new(Trigger::Key(Method::Hash, 1), true)
                    };
                    assert_eq!(
                        Outcome::expected(
                            Some("Hash of a key panicked on purpose"),
                            NUM_KEYS - 1,
                            None
                        ),
                        stream_gets_dropped(scenario),
                        "{scenario:?}"
                    );
                }
            }

            /// Like [hash_of_a_key_panics_in_the_cleanup]: the map compares the key with the one of the entry
            /// that it removes
            #[test]
            fn eq_of_a_key_panics_in_the_cleanup() {
                for key_without_a_request in 0..NUM_KEYS {
                    let scenario = Scenario {
                        key_without_a_request: Some(key_without_a_request),
                        ..Scenario::new(Trigger::Key(Method::Eq, 1), true)
                    };
                    assert_eq!(
                        Outcome::expected(
                            Some("Eq of a key panicked on purpose"),
                            NUM_KEYS - 1,
                            None
                        ),
                        stream_gets_dropped(scenario),
                        "{scenario:?}"
                    );
                }
            }

            /// A lock request of the stream that has the lock hands it to the next lock request in line when
            /// it gets dropped, and calls the waker of that lock request
            #[test]
            fn the_waker_of_the_next_lock_request_in_line_panics() {
                let scenario = Scenario::new(Trigger::Waker, true);
                assert_eq!(
                    Outcome::expected(
                        Some("The waker of a lock request panicked on purpose"),
                        NUM_KEYS,
                        Some(0)
                    ),
                    stream_gets_dropped(scenario),
                    "{scenario:?}"
                );
            }

            /// A stream that has a key left has fewer lock requests, and the entry that it has returned stays
            /// in the map
            #[test]
            fn the_stream_has_a_key_left() {
                for map_is_poisoned in [false, true] {
                    for stream_has_the_locks in [false, true] {
                        let scenario = Scenario {
                            map_is_poisoned,
                            stream_has_a_key_left: true,
                            ..Scenario::new(Trigger::Nothing, stream_has_the_locks)
                        };
                        let expected = if map_is_poisoned {
                            Outcome::expected(
                                Some(MAP_IS_POISONED),
                                NUM_KEYS_BEFORE_THE_RETURNED_ENTRY,
                                None,
                            )
                        } else {
                            Outcome::expected(None, NUM_KEYS_BEFORE_THE_RETURNED_ENTRY, Some(1))
                        };
                        assert_eq!(expected, stream_gets_dropped(scenario), "{scenario:?}");
                    }
                }
            }

            /// A stream that is done with one of the keys that it waited for still has to drop the lock requests
            /// for the other keys
            #[test]
            fn the_stream_is_done_with_a_key_that_it_waited_for() {
                for map_is_poisoned in [false, true] {
                    for stream_has_the_locks in [false, true] {
                        let scenario = Scenario {
                            map_is_poisoned,
                            stream_is_done_with_a_key: true,
                            ..Scenario::new(Trigger::Nothing, stream_has_the_locks)
                        };
                        let expected = if map_is_poisoned {
                            Outcome::expected(Some(MAP_IS_POISONED), NUM_KEYS, None)
                        } else {
                            Outcome::expected(None, NUM_KEYS, Some(0))
                        };
                        assert_eq!(expected, stream_gets_dropped(scenario), "{scenario:?}");
                    }
                }
            }

            /// Control: the stream drops the key that it has left before its lock requests. So they get
            /// dropped while the panic of its destructor is unwinding, and they don't panic then, also if the
            /// map is poisoned. A second panic would abort the process.
            #[test]
            fn the_destructor_of_the_key_that_the_stream_has_left_panics() {
                for map_is_poisoned in [false, true] {
                    for stream_has_the_locks in [false, true] {
                        let scenario = Scenario {
                            map_is_poisoned,
                            stream_has_a_key_left: true,
                            ..Scenario::new(Trigger::Key(Method::Drop, 1), stream_has_the_locks)
                        };
                        let entries_left = if map_is_poisoned { None } else { Some(1) };
                        assert_eq!(
                            Outcome::expected(
                                Some("Drop of a key panicked on purpose"),
                                NUM_KEYS_BEFORE_THE_RETURNED_ENTRY,
                                entries_left
                            ),
                            stream_gets_dropped(scenario),
                            "{scenario:?}"
                        );
                    }
                }
            }

            /// Control: while a panic is unwinding, a poisoned map doesn't make a lock request panic when it
            /// gets dropped
            #[test]
            fn the_stream_gets_dropped_while_a_panic_unwinds() {
                for map_is_poisoned in [false, true] {
                    for stream_has_the_locks in [false, true] {
                        let scenario = Scenario {
                            map_is_poisoned,
                            while_a_panic_unwinds: true,
                            ..Scenario::new(Trigger::Nothing, stream_has_the_locks)
                        };
                        let entries_left = if map_is_poisoned { None } else { Some(0) };
                        assert_eq!(
                            Outcome::expected(None, NUM_KEYS, entries_left),
                            stream_gets_dropped(scenario),
                            "{scenario:?}"
                        );
                    }
                }
            }

            /// If something catches the panic that comes out of the drop then, the process goes on. So the
            /// stream has to drop all of its lock requests also while a panic is unwinding.
            #[test]
            fn the_destructor_of_a_key_panics_while_a_panic_unwinds() {
                for stream_has_the_locks in [false, true] {
                    let scenario = Scenario {
                        while_a_panic_unwinds: true,
                        ..Scenario::new(Trigger::Key(Method::Drop, 1), stream_has_the_locks)
                    };
                    assert_eq!(
                        Outcome::expected(
                            Some("Drop of a key panicked on purpose"),
                            NUM_KEYS,
                            Some(0)
                        ),
                        stream_gets_dropped(scenario),
                        "{scenario:?}"
                    );
                }
            }
        }
    };
}

instantiate_tests!(LockableHashMap, lock_all_entries, lockable_hash_map);
instantiate_tests!(
    LockableHashMap,
    lock_all_entries_owned,
    lockable_hash_map_owned
);
#[cfg(feature = "lru")]
instantiate_tests!(LockableLruCache, lock_all_entries, lockable_lru_cache);
#[cfg(feature = "lru")]
instantiate_tests!(
    LockableLruCache,
    lock_all_entries_owned,
    lockable_lru_cache_owned
);
