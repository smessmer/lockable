//! What `fix-drop-of-on_evict-closure.patch` can't change.
//!
//! A locking call with a `SoftLimit` drops the caller's `on_evict` closure, with everything that the closure
//! owns. With the fix, it does that after it has released the mutex around all entries. But a new entry gets
//! locked while that mutex is held, and `try_lock` and `try_lock_async` lock under it on purpose. So on those
//! paths, the call already holds the lock for its key when it drops the closure, and a destructor in the
//! closure that locks that key waits for its own thread. `blocking_lock` and `async_lock` on a key that has an
//! entry drop the closure before they wait for the entry, so there it works.
//!
//! This test states that. With the fix it passes, after ten seconds, because six of its eight calls hang.
//! At `5e4e2c2` it fails, because all eight hang: there the closure is dropped under the mutex around all
//! entries, and any use of the map in a destructor hangs.
//!
//! Uses only the public API. Run with:
//!   cargo test --test destructor_in_an_on_evict_closure_locks_the_key_of_the_call -- --nocapture

use futures::executor::block_on;
use lockable::{AsyncLimit, InfallibleUnwrap, LockableHashMap, SyncLimit};
use std::num::NonZeroUsize;
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

type Map = LockableHashMap<i64, String>;

/// The key that the call locks, and that the destructor locks too
const KEY: i64 = 1;

/// Locks `KEY` in its destructor and unlocks it again
struct LocksTheKeyWhenDropped(Arc<Map>);

impl Drop for LocksTheKeyWhenDropped {
    fn drop(&mut self) {
        let guard = self
            .0
            .blocking_lock(KEY, SyncLimit::no_limit())
            .infallible_unwrap();
        std::mem::drop(guard);
    }
}

#[derive(Clone, Copy, Debug)]
enum Call {
    BlockingLock,
    TryLock,
    AsyncLock,
    TryLockAsync,
}

#[derive(Debug, PartialEq)]
enum Outcome {
    Returns,
    Hangs,
}

/// Makes `call` for `KEY`, with an `on_evict` closure that owns a [LocksTheKeyWhenDropped], and drops what the
/// call returns
fn make_call(call: Call, map: &Arc<Map>) {
    let owned = LocksTheKeyWhenDropped(Arc::clone(map));
    let max_entries = NonZeroUsize::new(10).unwrap();
    match call {
        Call::BlockingLock => {
            let on_evict = move |_evicted| {
                let _owned_by_the_closure = &owned;
                Ok::<(), ()>(())
            };
            let limit = SyncLimit::SoftLimit {
                max_entries,
                on_evict,
            };
            std::mem::drop(map.blocking_lock(KEY, limit).unwrap());
        }
        Call::TryLock => {
            let on_evict = move |_evicted| {
                let _owned_by_the_closure = &owned;
                Ok::<(), ()>(())
            };
            let limit = SyncLimit::SoftLimit {
                max_entries,
                on_evict,
            };
            std::mem::drop(map.try_lock(KEY, limit).unwrap());
        }
        Call::AsyncLock => {
            let on_evict = move |_evicted| {
                let _owned_by_the_closure = &owned;
                std::future::ready(Ok::<(), ()>(()))
            };
            let limit = AsyncLimit::SoftLimit {
                max_entries,
                on_evict,
            };
            std::mem::drop(block_on(map.async_lock(KEY, limit)).unwrap());
        }
        Call::TryLockAsync => {
            let on_evict = move |_evicted| {
                let _owned_by_the_closure = &owned;
                std::future::ready(Ok::<(), ()>(()))
            };
            let limit = AsyncLimit::SoftLimit {
                max_entries,
                on_evict,
            };
            std::mem::drop(block_on(map.try_lock_async(KEY, limit)).unwrap());
        }
    }
}

/// Makes `call` on a thread and a map of its own. The receiver gets a message when the call has returned.
fn start(call: Call, key_has_an_entry: bool) -> mpsc::Receiver<()> {
    let (sender, receiver) = mpsc::channel();
    std::thread::spawn(move || {
        let map = Arc::new(Map::new());
        if key_has_an_entry {
            map.blocking_lock(KEY, SyncLimit::no_limit())
                .infallible_unwrap()
                .insert(String::from("Value"));
        }
        make_call(call, &map);
        let _ = sender.send(());
    });
    receiver
}

#[test]
fn destructor_in_the_closure_locks_the_key_of_the_call() {
    use Call::{AsyncLock, BlockingLock, TryLock, TryLockAsync};
    use Outcome::{Hangs, Returns};

    // (the call, whether its key has an entry before the call, what the call does with the fix)
    let cases = [
        (BlockingLock, false, Hangs),
        (TryLock, false, Hangs),
        (AsyncLock, false, Hangs),
        (TryLockAsync, false, Hangs),
        (BlockingLock, true, Returns),
        (TryLock, true, Hangs),
        (AsyncLock, true, Returns),
        (TryLockAsync, true, Hangs),
    ];

    let running: Vec<_> = cases
        .iter()
        .map(|(call, key_has_an_entry, _)| start(*call, *key_has_an_entry))
        .collect();
    let deadline = Instant::now() + Duration::from_secs(10);
    let outcomes: Vec<_> = running
        .iter()
        .map(|returned| {
            let time_left = deadline.saturating_duration_since(Instant::now());
            match returned.recv_timeout(time_left) {
                Ok(()) => Returns,
                Err(mpsc::RecvTimeoutError::Timeout) => Hangs,
                Err(mpsc::RecvTimeoutError::Disconnected) => panic!("The call panicked"),
            }
        })
        .collect();

    let mut as_expected = true;
    for ((call, key_has_an_entry, expected), outcome) in cases.iter().zip(&outcomes) {
        let key = if *key_has_an_entry {
            "a key that has an entry"
        } else {
            "a new key"
        };
        println!("{call:?} for {key}: {outcome:?} (with the fix: {expected:?})");
        as_expected &= expected == outcome;
    }
    assert!(
        as_expected,
        "Some calls didn't do what they do with the fix, see the lines above"
    );
}
