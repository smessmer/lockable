//! Some generic tests applicable to all Lockable hash map types.

// TODO Add a test adding multiple entries and making sure all locking functions can read them
// TODO Add tests checking that the async_lock, lock_owned, lock methods all block each other. For lock and lock_owned that can probably go into common tests.rs
// TODO Test `limit` parameter of all locking functions
//      - and make sure that we also test eviction order

use crate::guard::TryInsertError;
use crate::lockable_map_impl::{LockableMapConfig, LockableMapImpl};
use std::borrow::Borrow;
use std::fmt::Debug;
use std::hash::Hash;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Wake, Waker};
use std::time::{Duration, Instant};

/// Asserts that both vectors have the same entries but they may have a different order
pub(crate) fn assert_vec_eq_unordered<T: Ord + Eq + Debug>(mut lhs: Vec<T>, mut rhs: Vec<T>) {
    lhs.sort();
    rhs.sort();
    assert_eq!(lhs, rhs);
}

pub(crate) fn wait_for(mut func: impl FnMut() -> bool, timeout: Duration) {
    let start = Instant::now();
    while !func() {
        if start.elapsed() > timeout {
            panic!("Timeout waiting for condition");
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

pub(crate) async fn wait_for_async(mut func: impl FnMut() -> bool, timeout: Duration) {
    let start = Instant::now();
    while !func() {
        if start.elapsed() > timeout {
            panic!("Timeout waiting for condition");
        }
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
}

/// Runs `scenario` on its own thread and returns its result.
///
/// If the scenario doesn't finish within `timeout`, this panics and leaves the thread behind.
/// A test for code that could deadlock should run that code in here, so that a deadlock makes
/// the test fail instead of blocking the whole test run.
pub(crate) fn run_with_timeout<T: Send + 'static>(
    timeout: Duration,
    scenario: impl FnOnce() -> T + Send + 'static,
) -> T {
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        // Sending can only fail if the receiver already ran into the timeout and is gone
        let _ = sender.send(scenario());
    });
    match receiver.recv_timeout(timeout) {
        Ok(result) => result,
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
            panic!("The scenario didn't finish within {timeout:?}, it is probably deadlocked")
        }
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
            panic!("The scenario panicked")
        }
    }
}

/// What the executor of an [InlineTask] does when the task gets woken.
#[derive(Clone, Copy)]
pub(crate) enum OnWake {
    /// Poll the task right away, on the thread that wakes it
    Poll,
    /// Drop the task, like an executor that is shutting down
    Drop,
    /// Panic and leave the task as it is
    Panic,
    /// Drop the task and then panic
    DropAndPanic,
}

/// A task of a minimal executor that does its work inside `wake()`, on the thread that wakes the task.
///
/// Unlocking an entry calls the waker of the task that waits for it. Tests use this to run code in the
/// middle of that unlock.
pub(crate) struct InlineTask {
    // `None` once the task has finished, has panicked or was dropped
    future: std::sync::Mutex<Option<Pin<Box<dyn Future<Output = ()> + Send>>>>,
    on_wake: OnWake,
}

impl InlineTask {
    pub(crate) fn new(
        on_wake: OnWake,
        future: impl Future<Output = ()> + Send + 'static,
    ) -> Arc<Self> {
        let task = Arc::new(Self {
            future: std::sync::Mutex::new(Some(Box::pin(future))),
            on_wake,
        });
        // The task is never freed, so that a failing test doesn't drop a future that still waits for an entry while
        // it unwinds: if dropping it panicked too, that would abort the test run.
        std::mem::forget(Arc::clone(&task));
        task
    }

    /// Polls the task, unless it is gone already. If the task panics, it is gone and the panic goes on to the caller.
    pub(crate) fn poll(self: &Arc<Self>) {
        let Some(mut future) = self.future.lock().unwrap().take() else {
            return;
        };
        let waker = Waker::from(Arc::clone(self));
        if future
            .as_mut()
            .poll(&mut Context::from_waker(&waker))
            .is_pending()
        {
            *self.future.lock().unwrap() = Some(future);
        }
    }

    /// Whether the task has finished, has panicked or was dropped
    pub(crate) fn is_gone(&self) -> bool {
        self.future.lock().unwrap().is_none()
    }

    fn drop_future(&self) {
        let future = self.future.lock().unwrap().take();
        std::mem::drop(future);
    }
}

impl Wake for InlineTask {
    fn wake(self: Arc<Self>) {
        match self.on_wake {
            OnWake::Poll => self.poll(),
            OnWake::Drop => self.drop_future(),
            OnWake::Panic => panic!("The waker panics on purpose"),
            OnWake::DropAndPanic => {
                self.drop_future();
                panic!("The waker panics on purpose");
            }
        }
    }
}

/// The message of a panic that was caught with [std::panic::catch_unwind]
pub(crate) fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        String::from(*message)
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        String::from("(a panic without a message)")
    }
}

/// Only compiles if the type of the argument is [Send].
pub(crate) fn assert_send<T: Send>(_: &T) {}

/// Only compiles if the type of the argument is [Sync].
pub(crate) fn assert_sync<T: Sync>(_: &T) {}

/// Only compiles if the type of the argument is [Unpin].
pub(crate) fn assert_unpin<T: Unpin>(_: &T) {}

/// Only compiles if the type of the argument is [UnwindSafe](std::panic::UnwindSafe).
pub(crate) fn assert_unwind_safe<T: std::panic::UnwindSafe>(_: &T) {}

/// Only compiles if `$type` does *not* implement `$trait`.
///
/// It names a function of a helper trait that has two impls: one for all types, and one for all types
/// that implement `$trait`. If `$type` implements `$trait`, both impls apply, and the compiler can't
/// tell which one is meant (error E0283, type annotations needed).
macro_rules! assert_not_impl {
    ($type:ty: $trait:path) => {
        const _: fn() = || {
            trait AmbiguousIfImpl<A> {
                fn some_item() {}
            }
            impl<T: ?Sized> AmbiguousIfImpl<()> for T {}
            struct Invalid;
            impl<T: ?Sized + $trait> AmbiguousIfImpl<Invalid> for T {}
            let _ = <$type as AmbiguousIfImpl<_>>::some_item;
        };
    };
}
pub(crate) use assert_not_impl;

/// A key type that is [Send] but not [Sync], for the tests that check which auto traits the maps need.
/// [Cell](std::cell::Cell) doesn't implement [Hash], so this implements [Hash], [Eq] and [Clone] by hand.
pub(crate) struct SendButNotSyncKey(std::cell::Cell<i64>);

impl SendButNotSyncKey {
    pub(crate) fn new(key: i64) -> Self {
        Self(std::cell::Cell::new(key))
    }
}

impl Clone for SendButNotSyncKey {
    fn clone(&self) -> Self {
        Self::new(self.0.get())
    }
}

impl PartialEq for SendButNotSyncKey {
    fn eq(&self, other: &Self) -> bool {
        self.0.get() == other.0.get()
    }
}

impl Eq for SendButNotSyncKey {}

impl Hash for SendButNotSyncKey {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.0.get().hash(state);
    }
}

// The tests that use these types rely on them being `Send` but not `Sync`.
// For `Cell`, the standard library guarantees that, `SendButNotSyncKey` gets it from its `Cell`.
const _: fn() = || {
    fn assert_send_type<T: Send>() {}
    assert_send_type::<SendButNotSyncKey>();
    assert_send_type::<std::cell::Cell<i64>>();
};
assert_not_impl!(SendButNotSyncKey: Sync);
assert_not_impl!(std::cell::Cell<i64>: Sync);

/// What [try_lock_while_another_thread_scans] saw.
#[derive(Debug)]
pub(crate) struct TryLockRace {
    /// How often `try_lock` was called
    pub num_calls: u64,
    /// Whether the last call didn't get the lock. The race stops at the first such call.
    pub last_call_failed: bool,
    /// How often the other thread scanned in that time
    pub num_scans: u64,
}

impl TryLockRace {
    #[track_caller]
    pub fn assert_every_call_got_the_lock(&self) {
        // The race only shows something if the other thread scanned in the meantime
        assert!(
            self.num_scans > 0,
            "The other thread didn't scan while try_lock was called"
        );
        assert!(
            !self.last_call_failed,
            "Call number {} didn't get the lock, although nobody else holds the key. The other thread scanned {} times until then.",
            self.num_calls, self.num_scans,
        );
    }
}

/// Calls `try_lock` over and over on this thread while another thread calls `scan` over and over.
/// `try_lock` returns whether it got the lock.
///
/// Both threads start at the same time. This stops at the first call of `try_lock` that doesn't get
/// the lock, or after two seconds, and the other thread scans until then.
///
/// This is for race tests. Whether a call of `try_lock` and a scan meet at the wrong moment depends
/// on timing, so a test for that doesn't necessarily fail in every run in which the bug is there.
pub(crate) fn try_lock_while_another_thread_scans(
    mut try_lock: impl FnMut() -> bool,
    scan: impl Fn() + Sync,
) -> TryLockRace {
    use std::sync::atomic::{AtomicBool, Ordering};

    const DURATION: Duration = Duration::from_secs(2);

    // Tells the other thread to stop when it gets dropped, also when `try_lock` panics.
    // The other thread has one too, so that this thread stops when `scan` panics.
    struct StopOnDrop<'a>(&'a AtomicBool);
    impl Drop for StopOnDrop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Relaxed);
        }
    }

    let stop = AtomicBool::new(false);
    let start = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        let scanning_thread = scope.spawn(|| {
            let _stop_on_drop = StopOnDrop(&stop);
            start.wait();
            let mut num_scans = 0;
            while !stop.load(Ordering::Relaxed) {
                scan();
                num_scans += 1;
            }
            num_scans
        });

        let stop_on_drop = StopOnDrop(&stop);
        start.wait();
        let start_time = Instant::now();
        let mut num_calls = 0;
        let mut last_call_failed = false;
        while !stop.load(Ordering::Relaxed) && start_time.elapsed() < DURATION {
            num_calls += 1;
            if !try_lock() {
                last_call_failed = true;
                break;
            }
        }
        std::mem::drop(stop_on_drop);

        let num_scans = scanning_thread
            .join()
            .expect("The scanning thread panicked");
        TryLockRace {
            num_calls,
            last_call_failed,
            num_scans,
        }
    })
}

pub(crate) trait Guard<K, V> {
    fn key(&self) -> &K;
    fn value(&self) -> Option<&V>;
    fn value_mut(&mut self) -> Option<&mut V>;
    fn value_or_insert(&mut self, value: V) -> &mut V;
    fn value_or_insert_with(&mut self, value_fn: impl FnOnce() -> V) -> &mut V;
    fn insert(&mut self, value: V) -> Option<V>;
    fn try_insert(&mut self, value: V) -> Result<&mut V, TryInsertError<V>>;
    fn remove(&mut self) -> Option<V>;
}
impl<K, V, C, P> Guard<K, V> for crate::guard::Guard<K, V, C, P>
where
    K: Eq + PartialEq + Hash + Clone,
    C: LockableMapConfig + Clone,
    P: Borrow<LockableMapImpl<K, V, C>>,
{
    fn key(&self) -> &K {
        crate::guard::Guard::key(self)
    }
    fn value(&self) -> Option<&V> {
        crate::guard::Guard::value(self)
    }
    fn value_mut(&mut self) -> Option<&mut V> {
        crate::guard::Guard::value_mut(self)
    }
    fn value_or_insert_with(&mut self, value_fn: impl FnOnce() -> V) -> &mut V {
        crate::guard::Guard::value_or_insert_with(self, value_fn)
    }
    fn value_or_insert(&mut self, value: V) -> &mut V {
        crate::guard::Guard::value_or_insert(self, value)
    }
    fn insert(&mut self, value: V) -> Option<V> {
        crate::guard::Guard::insert(self, value)
    }
    fn try_insert(&mut self, value: V) -> Result<&mut V, TryInsertError<V>> {
        crate::guard::Guard::try_insert(self, value)
    }
    fn remove(&mut self) -> Option<V> {
        crate::guard::Guard::remove(self)
    }
}

/// Instantiate tests for a lockable_type, with given functions for sync and async tests.
#[macro_export]
macro_rules! instantiate_lockable_tests {
    (@gen_tests, $lockable_type: ident, $test_sync_fn: ident, $test_async_fn: ident) => {
        #[tokio::test]
        async fn async_lock() {
            $test_async_fn(AsyncLock).await;
        }

        #[tokio::test]
        async fn async_lock_owned() {
            $test_async_fn(AsyncLockOwned).await;
        }

        #[tokio::test]
        async fn try_lock_async() {
            $test_async_fn(TryLockAsync).await;
        }

        #[tokio::test]
        async fn try_lock_owned_async() {
            $test_async_fn(TryLockOwnedAsync).await;
        }

        #[test]
        fn blocking_lock() {
            $test_sync_fn(BlockingLock);
        }

        #[test]
        fn blocking_lock_owned() {
            $test_sync_fn(BlockingLockOwned);
        }

        #[test]
        fn try_lock() {
            $test_sync_fn(TryLock);
        }

        #[test]
        fn try_lock_owned() {
            $test_sync_fn(TryLockOwned);
        }
    };
    ($lockable_type: ident) => {
        use std::ops::Deref;
        use std::sync::Arc;
        use tokio::sync::{Mutex, OwnedMutexGuard};
        use std::thread::{self, JoinHandle};
        use std::time::{Duration, Instant};
        use futures::{stream::StreamExt};
        use $crate::{Lockable, InfallibleUnwrap, TryInsertError, tests::Guard, utils::stream::MyStreamExt};

        /// A trait that allows our test cases to abstract over different sync locking methods
        /// (i.e. blocking_lock, blocking_lock_owned, try_lock, try_lock_owned)
        trait SyncLocking<S, K, V> : Clone + Send
        where
            S: Borrow<$lockable_type<K, V>>,
            K: Eq + PartialEq + Hash + Clone,
        {
            type Guard<'a> : $crate::tests::Guard<K, V> where S: 'a;

            fn new_lockable(&self) -> S;
            fn lock<'a>(&self, map: &'a S, key: K) -> Self::Guard<'a>;
            fn lock_waiting_is_ok<'a>(&self, map: &'a S, key: K) -> Self::Guard<'a> {
                self.lock(map, key)
            }
            /// Like [Self::lock], but with a limit of `max_entries`. Entries that get evicted because of the limit
            /// are removed from the map, and their keys are added to `evicted`.
            /// Returns `None` if the key is locked and this locking method doesn't wait for locks.
            fn lock_with_limit<'a>(&self, map: &'a S, key: K, max_entries: usize, evicted: &mut Vec<K>) -> Option<Self::Guard<'a>>;
            fn extract(&self, s: S) -> $lockable_type<K, V>;
        }
        #[derive(Clone, Copy)]
        struct BlockingLock;
        impl <K, V> SyncLocking<$lockable_type::<K, V>, K, V> for BlockingLock
        where
            K: Eq + PartialEq + Hash + Clone,
        {
            type Guard<'a> = <$lockable_type::<K, V> as Lockable<K, V>>::Guard<'a> where $lockable_type<K, V>: 'a;

            fn new_lockable(&self) -> $lockable_type<K, V> {
                $lockable_type::<K, V>::new()
            }
            fn lock<'a>(&self, map: &'a $lockable_type::<K, V>, key: K) -> Self::Guard<'a> {
                map.blocking_lock(key, SyncLimit::no_limit()).infallible_unwrap()
            }
            fn lock_with_limit<'a>(&self, map: &'a $lockable_type::<K, V>, key: K, max_entries: usize, evicted: &mut Vec<K>) -> Option<Self::Guard<'a>> {
                Some(map.blocking_lock(key, SyncLimit::SoftLimit {
                    max_entries: max_entries.try_into().unwrap(),
                    on_evict: |entries| {
                        for mut entry in entries {
                            evicted.push(entry.key().clone());
                            entry.remove();
                        }
                        Ok::<(), !>(())
                    },
                }).infallible_unwrap())
            }
            fn extract(&self, s: $lockable_type<K, V>) -> $lockable_type<K, V> {
                s
            }
        }
        #[derive(Clone, Copy)]
        struct BlockingLockOwned;
        impl <K, V> SyncLocking<Arc<$lockable_type::<K, V>>, K, V> for BlockingLockOwned
        where
            K: Eq + PartialEq + Hash + Clone + Debug + 'static,
            V: Debug + 'static,
        {
            type Guard<'a> = <$lockable_type::<K, V> as Lockable<K, V>>::OwnedGuard;

            fn new_lockable(&self) -> Arc<$lockable_type::<K, V>> {
                Arc::new($lockable_type::<K, V>::new())
            }
            fn lock<'a>(&self, map: &'a Arc<$lockable_type<K, V>>, key: K) -> Self::Guard<'a> {
                map.blocking_lock_owned(key, SyncLimit::no_limit()).infallible_unwrap()
            }
            fn lock_with_limit<'a>(&self, map: &'a Arc<$lockable_type<K, V>>, key: K, max_entries: usize, evicted: &mut Vec<K>) -> Option<Self::Guard<'a>> {
                Some(map.blocking_lock_owned(key, SyncLimit::SoftLimit {
                    max_entries: max_entries.try_into().unwrap(),
                    on_evict: |entries| {
                        for mut entry in entries {
                            evicted.push(entry.key().clone());
                            entry.remove();
                        }
                        Ok::<(), !>(())
                    },
                }).infallible_unwrap())
            }
            fn extract(&self, s: Arc<$lockable_type<K, V>>) -> $lockable_type<K, V> {
                Arc::into_inner(s).unwrap()
            }
        }
        #[derive(Clone, Copy)]
        struct TryLock;
        impl <K, V> SyncLocking<$lockable_type::<K, V>, K, V> for TryLock
        where
            K: Eq + PartialEq + Hash + Clone,
        {
            type Guard<'a> = <$lockable_type::<K, V> as Lockable<K, V>>::Guard<'a> where $lockable_type<K, V>: 'a;

            fn new_lockable(&self) -> $lockable_type<K, V> {
                $lockable_type::<K, V>::new()
            }
            fn lock<'a>(&self, map: &'a $lockable_type<K, V>, key: K) -> Self::Guard<'a> {
                map.try_lock(key, SyncLimit::no_limit()).infallible_unwrap().expect("Entry already locked")
            }
            fn lock_with_limit<'a>(&self, map: &'a $lockable_type<K, V>, key: K, max_entries: usize, evicted: &mut Vec<K>) -> Option<Self::Guard<'a>> {
                map.try_lock(key, SyncLimit::SoftLimit {
                    max_entries: max_entries.try_into().unwrap(),
                    on_evict: |entries| {
                        for mut entry in entries {
                            evicted.push(entry.key().clone());
                            entry.remove();
                        }
                        Ok::<(), !>(())
                    },
                }).infallible_unwrap()
            }
            fn lock_waiting_is_ok<'a>(&self, map: &'a $lockable_type<K, V>, key: K) -> Self::Guard<'a> {
                let start = Instant::now();
                loop {
                    if let Some(guard) = map.try_lock(key.clone(), SyncLimit::no_limit()).infallible_unwrap() {
                        break guard;
                    }
                    if Instant::now() - start > Duration::from_secs(10) {
                        panic!("Timeout trying to get lock in TryLock::lock_waiting_is_ok");
                    }
                }
            }
            fn extract(&self, s: $lockable_type<K, V>) -> $lockable_type<K, V> {
                s
            }
        }
        #[derive(Clone, Copy)]
        struct TryLockOwned;
        impl <K, V> SyncLocking<Arc<$lockable_type::<K, V>>, K, V> for TryLockOwned
        where
            K: Eq + PartialEq + Hash + Clone + Debug + 'static,
            V: Debug + 'static,
        {
            type Guard<'a> = <$lockable_type::<K, V> as Lockable<K, V>>::OwnedGuard;

            fn new_lockable(&self) -> Arc<$lockable_type::<K, V>> {
                Arc::new($lockable_type::<K, V>::new())
            }
            fn lock<'a>(&self, map: &'a Arc<$lockable_type<K, V>>, key: K) -> Self::Guard<'a> {
                map.try_lock_owned(key, SyncLimit::no_limit()).infallible_unwrap().expect("Entry already locked")
            }
            fn lock_with_limit<'a>(&self, map: &'a Arc<$lockable_type<K, V>>, key: K, max_entries: usize, evicted: &mut Vec<K>) -> Option<Self::Guard<'a>> {
                map.try_lock_owned(key, SyncLimit::SoftLimit {
                    max_entries: max_entries.try_into().unwrap(),
                    on_evict: |entries| {
                        for mut entry in entries {
                            evicted.push(entry.key().clone());
                            entry.remove();
                        }
                        Ok::<(), !>(())
                    },
                }).infallible_unwrap()
            }
            fn lock_waiting_is_ok<'a>(&self, map: &'a Arc<$lockable_type<K, V>>, key: K) -> Self::Guard<'a> {
                let start = Instant::now();
                loop {
                    if let Some(guard) = map.try_lock_owned(key.clone(), SyncLimit::no_limit()).infallible_unwrap() {
                        break guard;
                    }
                    if Instant::now() - start > Duration::from_secs(10) {
                        panic!("Timeout trying to get lock in TryLockOwned::lock_waiting_is_ok");
                    }
                }
            }
            fn extract(&self, s: Arc<$lockable_type<K, V>>) -> $lockable_type<K, V> {
                Arc::into_inner(s).unwrap()
            }
        }
        /// A trait that allows our test cases to abstract over different async locking methods
        /// (i.e. async_lock, async_lock_owned, try_lock_async, try_lock_owned_async)
        trait AsyncLocking<S, K, V> : Clone + Send
        where
            S: Borrow<$lockable_type::<K, V>> + Sync,
            K: Eq + PartialEq + Hash + Clone + Send + 'static,
        {
            type Guard<'a> : $crate::tests::Guard<K, V> where S: 'a;

            fn new_lockable(&self) -> S;
            async fn lock<'a>(&self, map: &'a S, key: K) -> Self::Guard<'a>;
            async fn lock_waiting_is_ok<'a>(&self, map: &'a S, key: K) -> Self::Guard<'a> {
                self.lock(map, key).await
            }
            /// Like [Self::lock], but with a limit of `max_entries`. Entries that get evicted because of the limit
            /// are removed from the map, and their keys are added to `evicted`.
            /// Returns `None` if the key is locked and this locking method doesn't wait for locks.
            async fn lock_with_limit<'a>(&self, map: &'a S, key: K, max_entries: usize, evicted: &mut Vec<K>) -> Option<Self::Guard<'a>>;
            fn extract(&self, s: S) -> $lockable_type<K, V>;
        }
        #[derive(Clone, Copy)]
        struct TryLockAsync;
        impl <K, V> AsyncLocking<$lockable_type::<K, V>, K, V> for TryLockAsync
        where
            K: Eq + PartialEq + Hash + Clone + Send + Sync + 'static,
            V: Send + Sync,
        {
            type Guard<'a> = <$lockable_type::<K, V> as Lockable<K, V>>::Guard<'a> where $lockable_type<K, V>: 'a;

            fn new_lockable(&self) -> $lockable_type<K, V> {
                $lockable_type::<K, V>::new()
            }
            async fn lock<'a>(&self, map: &'a $lockable_type::<K, V>, key: K) -> Self::Guard<'a> {
                map.try_lock_async(key, AsyncLimit::no_limit()).await.infallible_unwrap().expect("Entry already locked")
            }
            async fn lock_with_limit<'a>(&self, map: &'a $lockable_type::<K, V>, key: K, max_entries: usize, evicted: &mut Vec<K>) -> Option<Self::Guard<'a>> {
                map.try_lock_async(key, AsyncLimit::SoftLimit {
                    max_entries: max_entries.try_into().unwrap(),
                    on_evict: |entries| {
                        for mut entry in entries {
                            evicted.push(entry.key().clone());
                            entry.remove();
                        }
                        futures::future::ready(Ok::<(), !>(()))
                    },
                }).await.infallible_unwrap()
            }
            async fn lock_waiting_is_ok<'a>(&self, map: &'a $lockable_type::<K, V>, key: K) -> Self::Guard<'a> {
                let start = Instant::now();
                loop {
                    if let Some(guard) = map.try_lock_async(key.clone(), AsyncLimit::no_limit()).await.infallible_unwrap() {
                        break guard;
                    }
                    if Instant::now() - start > Duration::from_secs(10) {
                        panic!("Timeout trying to get lock in TryLockAsync::lock_waiting_is_ok");
                    }
                }
            }
            fn extract(&self, s: $lockable_type<K, V>) -> $lockable_type<K, V> {
                s
            }
        }
        #[derive(Clone, Copy)]
        struct TryLockOwnedAsync;
        impl <K, V> AsyncLocking<Arc<$lockable_type::<K, V>>, K, V> for TryLockOwnedAsync
        where
            K: Eq + PartialEq + Hash + Clone + Send + Sync + Debug + 'static,
            V: Send + Sync + Debug + 'static,
        {
            type Guard<'a> = <$lockable_type::<K, V> as Lockable<K, V>>::OwnedGuard;

            fn new_lockable(&self) -> Arc<$lockable_type::<K, V>> {
                Arc::new($lockable_type::<K, V>::new())
            }
            async fn lock<'a>(&self, map: &'a Arc<$lockable_type::<K, V>>, key: K) -> Self::Guard<'a> {
                map.try_lock_owned_async(key, AsyncLimit::no_limit()).await.infallible_unwrap().expect("Entry already locked")
            }
            async fn lock_with_limit<'a>(&self, map: &'a Arc<$lockable_type::<K, V>>, key: K, max_entries: usize, evicted: &mut Vec<K>) -> Option<Self::Guard<'a>> {
                map.try_lock_owned_async(key, AsyncLimit::SoftLimit {
                    max_entries: max_entries.try_into().unwrap(),
                    on_evict: |entries| {
                        for mut entry in entries {
                            evicted.push(entry.key().clone());
                            entry.remove();
                        }
                        futures::future::ready(Ok::<(), !>(()))
                    },
                }).await.infallible_unwrap()
            }
            async fn lock_waiting_is_ok<'a>(&self, map: &'a Arc<$lockable_type<K, V>>, key: K) -> Self::Guard<'a> {
                let start = Instant::now();
                loop {
                    if let Some(guard) = map.try_lock_owned_async(key.clone(), AsyncLimit::no_limit()).await.infallible_unwrap() {
                        break guard;
                    }
                    if Instant::now() - start > Duration::from_secs(10) {
                        panic!("Timeout trying to get lock in TryLockAsync::lock_waiting_is_ok");
                    }
                }
            }
            fn extract(&self, s: Arc<$lockable_type<K, V>>) -> $lockable_type<K, V> {
                Arc::into_inner(s).unwrap()
            }
        }
        #[derive(Clone, Copy)]
        struct AsyncLock;
        impl <K, V> AsyncLocking<$lockable_type::<K, V>, K, V> for AsyncLock
        where
            K: Eq + PartialEq + Hash + Clone + Send + Sync + 'static,
            V: Send + Sync,
        {
            type Guard<'a> = <$lockable_type::<K, V> as Lockable<K, V>>::Guard<'a> where $lockable_type<K, V>: 'a;

            fn new_lockable(&self) -> $lockable_type<K, V> {
                $lockable_type::<K, V>::new()
            }
            async fn lock<'a>(&self, map: &'a $lockable_type::<K, V>, key: K) -> Self::Guard<'a> {
                map.async_lock(key, AsyncLimit::no_limit()).await.infallible_unwrap()
            }
            async fn lock_with_limit<'a>(&self, map: &'a $lockable_type::<K, V>, key: K, max_entries: usize, evicted: &mut Vec<K>) -> Option<Self::Guard<'a>> {
                Some(map.async_lock(key, AsyncLimit::SoftLimit {
                    max_entries: max_entries.try_into().unwrap(),
                    on_evict: |entries| {
                        for mut entry in entries {
                            evicted.push(entry.key().clone());
                            entry.remove();
                        }
                        futures::future::ready(Ok::<(), !>(()))
                    },
                }).await.infallible_unwrap())
            }
            fn extract(&self, s: $lockable_type<K, V>) -> $lockable_type<K, V> {
                s
            }
        }
        #[derive(Clone, Copy)]
        struct AsyncLockOwned;
        impl <K, V> AsyncLocking<Arc<$lockable_type::<K, V>>, K, V> for AsyncLockOwned
        where
            K: Eq + PartialEq + Hash + Clone + Send + Sync + Debug + 'static,
            V: Send + Sync + Debug + 'static,
        {
            type Guard<'a> = <$lockable_type::<K, V> as Lockable<K, V>>::OwnedGuard;

            fn new_lockable(&self) -> Arc<$lockable_type::<K, V>> {
                Arc::new($lockable_type::<K, V>::new())
            }
            async fn lock<'a>(&self, map: &'a Arc<$lockable_type<K, V>>, key: K) -> Self::Guard<'a> {
                map.async_lock_owned(key, AsyncLimit::no_limit()).await.infallible_unwrap()
            }
            async fn lock_with_limit<'a>(&self, map: &'a Arc<$lockable_type<K, V>>, key: K, max_entries: usize, evicted: &mut Vec<K>) -> Option<Self::Guard<'a>> {
                Some(map.async_lock_owned(key, AsyncLimit::SoftLimit {
                    max_entries: max_entries.try_into().unwrap(),
                    on_evict: |entries| {
                        for mut entry in entries {
                            evicted.push(entry.key().clone());
                            entry.remove();
                        }
                        futures::future::ready(Ok::<(), !>(()))
                    },
                }).await.infallible_unwrap())
            }
            fn extract(&self, s: Arc<$lockable_type<K, V>>) -> $lockable_type<K, V> {
                Arc::into_inner(s).unwrap()
            }
        }

        struct LockingThread {
            join_handle: Option<JoinHandle<()>>,
            // A mutex that is locked only while the LockingThread hasn't acquired a lock yet
            acquire_barrier: Arc<Mutex<()>>,
            // A mutex that can be released to signal the LockingThread to release its lock
            release_barrier_guard: Option<OwnedMutexGuard<()>>,
        }

        impl LockingThread {
            // Launch a thread that
            // 1. locks the given key
            // 2. once it has the lock, increments a counter
            // 3. then waits until a barrier is released before it releases the lock
            pub fn launch_thread_sync_lock<S, L>(
                locking: &L,
                pool: &Arc<S>,
                key: isize,
            ) -> Self
            where
                S: Borrow<$lockable_type<isize, String>> + Send + Sync + 'static,
                L: SyncLocking<S, isize, String> + Sync + 'static,
            {
                Self::launch_thread_sync_lock_with_callback(locking, pool, key, |_| {})
            }

            pub fn launch_thread_sync_lock_with_callback<S, L>(
                locking: &L,
                pool: &Arc<S>,
                key: isize,
                callback: impl FnOnce(&mut L::Guard<'_>) + Send + 'static,
            ) -> Self
            where
                S: Borrow<$lockable_type<isize, String>> + Send + Sync + 'static,
                L: SyncLocking<S, isize, String> + Sync + 'static,
            {
                let locking = (*locking).clone();
                let pool = Arc::clone(pool);
                let acquire_barrier = Arc::new(Mutex::new(()));
                let acquire_barrier_guard = Arc::clone(&acquire_barrier).blocking_lock_owned();
                let release_barrier = Arc::new(Mutex::new(()));
                let release_barrier_guard = Some(Arc::clone(&release_barrier).blocking_lock_owned());
                let join_handle = Some(thread::spawn(move || {
                    let mut guard = locking.lock_waiting_is_ok(&pool, key);
                    callback(&mut guard);
                    drop(acquire_barrier_guard);
                    let _release_barrier = release_barrier.blocking_lock();
                }));
                Self {
                    join_handle,
                    acquire_barrier,
                    release_barrier_guard,
                }
            }

            pub async fn launch_thread_async_lock<S, L>(
                locking: &L,
                pool: &Arc<S>,
                key: isize,
            ) -> Self
            where
                S: Borrow<$lockable_type<isize, String>> + Send + Sync + 'static,
                L: AsyncLocking<S, isize, String> + Sync + 'static,
            {
                Self::launch_thread_async_lock_with_callback(locking, pool, key, |_| {}).await
            }

            pub async fn launch_thread_async_lock_with_callback<S, L>(
                locking: &L,
                pool: &Arc<S>,
                key: isize,
                callback: impl FnOnce(&mut L::Guard<'_>) + Send + 'static,
            ) -> Self
            where
                S: Borrow<$lockable_type<isize, String>> + Send + Sync + 'static,
                L: AsyncLocking<S, isize, String> + Sync + 'static,
            {
                let locking = (*locking).clone();
                let pool = Arc::clone(pool);
                let acquire_barrier = Arc::new(Mutex::new(()));
                let acquire_barrier_guard = Arc::clone(&acquire_barrier).lock_owned().await;
                let release_barrier = Arc::new(Mutex::new(()));
                let release_barrier_guard = Some(Arc::clone(&release_barrier).lock_owned().await);
                let join_handle = Some(thread::spawn(move || {
                    let runtime = tokio::runtime::Runtime::new().unwrap();
                    let mut guard = runtime.block_on(locking.lock_waiting_is_ok(&pool, key));
                    callback(&mut guard);
                    drop(acquire_barrier_guard);
                    let _release_barrier = release_barrier.blocking_lock();
                }));
                Self {
                    join_handle,
                    acquire_barrier,
                    release_barrier_guard,
                }
            }

            pub fn entered_lock_section(&self) -> bool {
                self.acquire_barrier.try_lock().is_ok()
            }

            pub fn wait_for_lock(&self) {
                $crate::tests::wait_for(|| self.entered_lock_section(), Duration::from_secs(1));
            }

            pub async fn wait_for_lock_async(&self) {
                $crate::tests::wait_for_async(|| self.entered_lock_section(), Duration::from_secs(1)).await;
            }

            pub fn release(&mut self) {
                if let Some(release_barrier_guard) = self.release_barrier_guard.take() {
                    drop(release_barrier_guard);
                }
            }

            pub fn release_and_wait(mut self) {
                self.release();
                self.join();
            }

            pub fn join(&mut self) {
                if let Some(join_handle) = self.join_handle.take() {
                    join_handle.join().unwrap();
                }
            }
        }

        impl Drop for LockingThread {
            fn drop(&mut self) {
                self.release();
                self.join();
            }
        }

        #[tokio::test]
        #[should_panic(
            expected = "Cannot block the current thread from within a runtime. This happens because a function attempted to block the current thread while the thread is being used to drive asynchronous tasks."
        )]
        async fn blocking_lock_from_async_context_with_sync_api_for_existing_entry() {
            let p = $lockable_type::<isize, String>::new();
            // First insert the entry to make sure it exists (otherwise, blocking_lock will succeed because it doesn't have to block to lock a newly created mutex)
            p.blocking_lock(3, SyncLimit::no_limit()).unwrap().insert(String::new());
            // Now run the actual test that we're expecting to panic
            let _ = p.blocking_lock(3, SyncLimit::no_limit());
        }

        #[tokio::test]
        async fn blocking_lock_from_async_context_with_sync_api_for_new_entry() {
            let p = $lockable_type::<isize, String>::new();
            // Calling blocking_lock from async context for a new entry is currently working fine because it doesn't actually need to execute async code.
            // This is not encouraged to be used by users but adding a test here so we notice if we break that behavior.
            let _ = p.blocking_lock(3, SyncLimit::no_limit());
        }

        #[tokio::test]
        #[should_panic(
            expected = "Cannot block the current thread from within a runtime. This happens because a function attempted to block the current thread while the thread is being used to drive asynchronous tasks."
        )]
        async fn blocking_lock_owned_from_async_context_with_sync_api_for_existing_entry() {
            let p = Arc::new($lockable_type::<isize, String>::new());
            // First insert the entry to make sure it exists (otherwise, blocking_lock will succeed because it doesn't have to block to lock a newly created mutex)
            p.blocking_lock(3, SyncLimit::no_limit()).unwrap().insert(String::new());
            // Now run the actual test that we're expecting to panic
            let _ = p.blocking_lock_owned(3, SyncLimit::no_limit());
        }

        #[tokio::test]
        async fn blocking_lock_owned_from_async_context_with_sync_api_for_new_entry() {
            let p = Arc::new($lockable_type::<isize, String>::new());
            // Calling blocking_lock from async context for a new entry is currently working fine because it doesn't actually need to execute async code.
            // This is not encouraged to be used by users but adding a test here so we notice if we break that behavior.
            let _ = p.blocking_lock_owned(3, SyncLimit::no_limit());
        }

        mod simple {
            use super::*;

            fn test_sync<S>(locking: impl SyncLocking<S, isize, String>)
            where
                S: Borrow<$lockable_type<isize, String>>,
            {
                let pool = locking.new_lockable();
                assert_eq!(0, pool.borrow().num_entries_or_locked());
                let guard = locking.lock(&pool, 4);
                assert!(guard.value().is_none());
                assert_eq!(1, pool.borrow().num_entries_or_locked());
                std::mem::drop(guard);
                assert_eq!(0, pool.borrow().num_entries_or_locked());
            }

            async fn test_async<S>(locking: impl AsyncLocking<S, isize, String>)
            where
                S: Borrow<$lockable_type<isize, String>> + Sync,
            {
                let pool = locking.new_lockable();
                assert_eq!(0, pool.borrow().num_entries_or_locked());
                let guard = locking.lock(&pool, 4).await;
                assert!(guard.value().is_none());
                assert_eq!(1, pool.borrow().num_entries_or_locked());
                std::mem::drop(guard);
                assert_eq!(0, pool.borrow().num_entries_or_locked());
            }

            $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
        }

        mod multi {
            use super::*;

            fn test_sync<S>(locking: impl SyncLocking<S, isize, String>)
            where
                S: Borrow<$lockable_type<isize, String>>,
            {
                let pool = locking.new_lockable();
                assert_eq!(0, pool.borrow().num_entries_or_locked());
                let guard1 = locking.lock(&pool, 1);
                assert!(guard1.value().is_none());
                assert_eq!(1, pool.borrow().num_entries_or_locked());
                let guard2 = locking.lock(&pool, 2);
                assert!(guard2.value().is_none());
                assert_eq!(2, pool.borrow().num_entries_or_locked());
                let guard3 = locking.lock(&pool, 3);
                assert!(guard3.value().is_none());
                assert_eq!(3, pool.borrow().num_entries_or_locked());

                std::mem::drop(guard2);
                assert_eq!(2, pool.borrow().num_entries_or_locked());
                std::mem::drop(guard1);
                assert_eq!(1, pool.borrow().num_entries_or_locked());
                std::mem::drop(guard3);
                assert_eq!(0, pool.borrow().num_entries_or_locked());
            }

            async fn test_async<S>(locking: impl AsyncLocking<S, isize, String>)
            where
                S: Borrow<$lockable_type<isize, String>> + Sync,
            {
                let pool = locking.new_lockable();
                assert_eq!(0, pool.borrow().num_entries_or_locked());
                let guard1 = locking.lock(&pool, 1).await;
                assert!(guard1.value().is_none());
                assert_eq!(1, pool.borrow().num_entries_or_locked());
                let guard2 = locking.lock(&pool, 2).await;
                assert!(guard2.value().is_none());
                assert_eq!(2, pool.borrow().num_entries_or_locked());
                let guard3 = locking.lock(&pool, 3).await;
                assert!(guard3.value().is_none());
                assert_eq!(3, pool.borrow().num_entries_or_locked());

                std::mem::drop(guard2);
                assert_eq!(2, pool.borrow().num_entries_or_locked());
                std::mem::drop(guard1);
                assert_eq!(1, pool.borrow().num_entries_or_locked());
                std::mem::drop(guard3);
                assert_eq!(0, pool.borrow().num_entries_or_locked());
            }

            $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
        }

        mod concurrent {
            use super::*;

            fn test_sync<S>(locking: impl SyncLocking<S, isize, String> + Sync + 'static)
            where
                S: Borrow<$lockable_type<isize, String>> + Send + Sync + 'static,
            {
                let pool = Arc::new(locking.new_lockable());
                let guard = locking.lock(&*pool, 5);

                let child = LockingThread::launch_thread_sync_lock(&locking, &pool, 5);

                // Check that even if we wait, the child thread won't get the lock
                std::thread::sleep(Duration::from_millis(1000));
                assert!(!child.entered_lock_section());

                // Check that we can still lock other locks while the child is waiting
                {
                    let _g = locking.lock(&*pool, 4);
                }

                // Now free the lock so the child can get it
                std::mem::drop(guard);

                // And check that the child got it
                child.wait_for_lock();
                child.release_and_wait();

                assert_eq!(0, (*pool).borrow().num_entries_or_locked());
            }

            async fn test_async<S>(locking: impl AsyncLocking<S, isize, String> + Sync + 'static)
            where
                S: Borrow<$lockable_type<isize, String>> + Send + Sync + 'static,
            {
                let pool = Arc::new(locking.new_lockable());
                let guard = locking.lock(&*pool, 5).await;

                let child = LockingThread::launch_thread_async_lock(&locking, &pool, 5).await;

                // Check that even if we wait, the child thread won't get the lock
                tokio::time::sleep(Duration::from_millis(1000)).await;
                assert!(!child.entered_lock_section());

                // Check that we can still lock other locks while the child is waiting
                {
                    let _g = locking.lock(&*pool, 4).await;
                }

                // Now free the lock so the child can get it
                std::mem::drop(guard);

                // And check that the child got it
                child.wait_for_lock_async().await;
                child.release_and_wait();

                assert_eq!(0, (*pool).borrow().num_entries_or_locked());
            }

            $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
        }

        mod multi_concurrent {
            use super::*;

            fn test_sync<S>(locking: impl SyncLocking<S, isize, String> + Sync + 'static)
            where
                S: Borrow<$lockable_type<isize, String>> + Send + Sync + 'static,
            {
                let pool = Arc::new(locking.new_lockable());
                let guard = locking.lock(&pool, 5);

                let mut child1 = LockingThread::launch_thread_sync_lock(&locking, &pool, 5);
                let mut child2 = LockingThread::launch_thread_sync_lock(&locking, &pool, 5);

                // Check that even if we wait, the child threads won't get the lock)
                thread::sleep(Duration::from_millis(1000));
                assert!(!child1.entered_lock_section());
                assert!(!child2.entered_lock_section());

                // Check that we can stil lock other locks while the children are waiting
                {
                    let _g = locking.lock(&pool, 4);
                }

                // Now free the lock so a child can get it
                std::mem::drop(guard);

                // Check that a child got it
                $crate::tests::wait_for(|| {
                    child1.entered_lock_section() ^ child2.entered_lock_section()
                }, Duration::from_secs(1));

                // Allow the child to free the lock
                child1.release();
                child2.release();

                // Check that the other child got it
                child1.wait_for_lock();
                child2.wait_for_lock();

                child1.release_and_wait();
                child2.release_and_wait();

                assert_eq!(0, (*pool).borrow().num_entries_or_locked());
            }

            async fn test_async<S>(locking: impl AsyncLocking<S, isize, String> + Sync + 'static)
            where
                S: Borrow<$lockable_type<isize, String>> + Send + Sync + 'static,
            {
                let pool = Arc::new(locking.new_lockable());
                let guard = locking.lock(&pool, 5).await;

                let mut child1 = LockingThread::launch_thread_async_lock(&locking, &pool, 5).await;
                let mut child2 = LockingThread::launch_thread_async_lock(&locking, &pool, 5).await;

                // Check that even if we wait, the child thread won't get the lock
                thread::sleep(Duration::from_millis(1000));
                assert!(!child1.entered_lock_section());
                assert!(!child2.entered_lock_section());

                // Check that we can stil lock other locks while the children are waiting
                {
                    let _g = locking.lock(&pool, 4).await;
                }

                // Now free the lock so a child can get it
                std::mem::drop(guard);

                // Check that a child got it
                $crate::tests::wait_for_async(|| {
                    child1.entered_lock_section() ^ child2.entered_lock_section()
                }, Duration::from_secs(1)).await;

                // Allow the child to free the lock
                child1.release();
                child2.release();

                // Check that the other child got it
                child1.wait_for_lock();
                child2.wait_for_lock();

                child1.release_and_wait();
                child2.release_and_wait();

                assert_eq!(0, (*pool).borrow().num_entries_or_locked());
            }

            $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
        }

        mod try_lock {
            use super::*;

            #[test]
            fn try_lock() {
                let pool = Arc::new($lockable_type::<isize, String>::new());
                let guard = pool.blocking_lock(5, SyncLimit::no_limit()).unwrap();

                let result = pool.try_lock(5, SyncLimit::no_limit()).unwrap();
                assert!(result.is_none());

                // Check that we can stil lock other locks while the child is waiting
                {
                    let _g = pool.try_lock(4, SyncLimit::no_limit()).unwrap().unwrap();
                }

                // Now free the lock so the we can get it again
                std::mem::drop(guard);

                // And check that we can get it again
                {
                    let _g = pool.try_lock(5, SyncLimit::no_limit()).unwrap().unwrap();
                }

                assert_eq!(0, pool.num_entries_or_locked());
            }

            #[test]
            fn try_lock_owned() {
                let pool = Arc::new($lockable_type::<isize, String>::new());
                let guard = pool.blocking_lock_owned(5, SyncLimit::no_limit()).unwrap();

                let result = pool.try_lock_owned(5, SyncLimit::no_limit()).unwrap();
                assert!(result.is_none());

                // Check that we can stil lock other locks while the child is waiting
                {
                    let _g = pool.try_lock_owned(4, SyncLimit::no_limit()).unwrap().unwrap();
                }

                // Now free the lock so the we can get it again
                std::mem::drop(guard);

                // And check that we can get it again
                {
                    let _g = pool.try_lock_owned(5, SyncLimit::no_limit()).unwrap().unwrap();
                }

                assert_eq!(0, pool.num_entries_or_locked());
            }

            #[tokio::test]
            async fn try_lock_async() {
                let pool = Arc::new($lockable_type::<isize, String>::new());
                let guard = pool.async_lock(5, AsyncLimit::no_limit()).await.unwrap();

                let result = pool.try_lock_async(5, AsyncLimit::no_limit()).await.unwrap();
                assert!(result.is_none());

                // Check that we can stil lock other locks while the child is waiting
                {
                    let _g = pool.try_lock_async(4, AsyncLimit::no_limit()).await.unwrap().unwrap();
                }

                // Now free the lock so the we can get it again
                std::mem::drop(guard);

                // And check that we can get it again
                {
                    let _g = pool.try_lock_async(5, AsyncLimit::no_limit()).await.unwrap().unwrap();
                }

                assert_eq!(0, pool.num_entries_or_locked());
            }

            #[tokio::test]
            async fn try_lock_owned_async() {
                let pool = Arc::new($lockable_type::<isize, String>::new());
                let guard = pool.async_lock_owned(5, AsyncLimit::no_limit()).await.unwrap();

                let result = pool.try_lock_owned_async(5, AsyncLimit::no_limit()).await.unwrap();
                assert!(result.is_none());

                // Check that we can stil lock other locks while the child is waiting
                {
                    let _g = pool.try_lock_owned_async(4, AsyncLimit::no_limit()).await.unwrap().unwrap();
                }

                // Now free the lock so the we can get it again
                std::mem::drop(guard);

                // And check that we can get it again
                {
                    let _g = pool.try_lock_owned_async(5, AsyncLimit::no_limit()).await.unwrap().unwrap();
                }

                assert_eq!(0, pool.num_entries_or_locked());
            }
        }

        mod try_lock_while_another_thread_looks_for_entries_to_evict {
            // A locking call with a limit, on a map that is at its limit, goes through the entries to find some to
            // evict. It locks entries without value for a moment to look at them, while it holds the map-wide lock,
            // and skips them. Nobody holds such an entry, so a `try_lock` for its key must still get the lock.
            //
            // An entry is in the map, isn't locked, and has no value for as long as somebody has a reference to it
            // but hasn't locked it. A locking call is in that state between looking the entry up and locking it.
            // The tests get there with `LockableMapImpl::hold_entry_without_locking_it`.
            //
            // A race test, see `try_lock_while_another_thread_scans`. It runs in `run_with_timeout`
            // because a mistake in the code that runs under the map-wide lock can deadlock.

            use super::*;

            type Map = $lockable_type<isize, String>;

            fn race(try_lock_key_1: fn(&Map) -> bool) -> $crate::tests::TryLockRace {
                $crate::tests::run_with_timeout(Duration::from_secs(60), move || {
                    let map = Arc::new(Map::new());
                    let guard = map.blocking_lock(1, SyncLimit::no_limit()).infallible_unwrap();
                    let reference_to_entry_1 = $crate::lockable_map_impl::LockableMapImpl::hold_entry_without_locking_it(Arc::clone(&map), &1)
                        .unwrap();
                    std::mem::drop(guard);

                    // Key 1 has an entry without value, and nobody holds it
                    assert_eq!(vec![1], map.keys_with_entries_or_locked());
                    assert_eq!(None, map.try_lock(1, SyncLimit::no_limit()).infallible_unwrap().expect("Key 1 is locked").value());

                    // The map is at its limit of one entry, so locking key 2 with that limit looks for an entry to
                    // evict. It doesn't find one, because entry 1 has no value, and goes above the limit.
                    let lock_key_2_with_a_limit = || {
                        let guard = map.try_lock(2, SyncLimit::SoftLimit {
                            max_entries: 1.try_into().unwrap(),
                            on_evict: |_entries| -> Result<(), !> {
                                panic!("There is no entry with a value that could be evicted")
                            },
                        }).infallible_unwrap();
                        assert!(guard.is_some(), "Nobody else locks key 2");
                    };
                    lock_key_2_with_a_limit();
                    assert_eq!(vec![1], map.keys_with_entries_or_locked());

                    let race = $crate::tests::try_lock_while_another_thread_scans(
                        || try_lock_key_1(&map),
                        lock_key_2_with_a_limit,
                    );

                    // Without the reference, the entry without value gets removed
                    std::mem::drop(reference_to_entry_1);
                    assert_eq!(Vec::<isize>::new(), map.keys_with_entries_or_locked());
                    race
                })
            }

            #[test]
            fn try_lock() {
                race(|map| map.try_lock(1, SyncLimit::no_limit()).infallible_unwrap().is_some())
                    .assert_every_call_got_the_lock();
            }

            #[test]
            fn try_lock_async() {
                race(|map| {
                    futures::executor::block_on(map.try_lock_async(1, AsyncLimit::no_limit()))
                        .infallible_unwrap()
                        .is_some()
                })
                .assert_every_call_got_the_lock();
            }
        }

        mod guard {
            use super::*;

            mod insert {
                use super::*;

                mod existing_entry {
                    use super::*;

                    fn test_sync<S>(locking: impl SyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>>,
                    {
                        let pool = locking.new_lockable();
                        let prev_value = locking.lock(&pool, 4).insert(String::from("Previous value"));
                        assert_eq!(None, prev_value);
                        assert_eq!(1, pool.borrow().num_entries_or_locked());

                        let mut guard = locking.lock(&pool, 4);
                        let prev_value = guard.insert(String::from("Cache Entry Value"));
                        assert_eq!(Some(String::from("Previous value")), prev_value);
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        std::mem::drop(guard);
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        assert_eq!(
                            locking.lock(&pool, 4).value(),
                            Some(&String::from("Cache Entry Value"))
                        );
                    }

                    async fn test_async<S>(locking: impl AsyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>> + Sync,
                    {
                        let pool = locking.new_lockable();
                        let prev_value = locking.lock(&pool, 4).await.insert(String::from("Previous value"));
                        assert_eq!(None, prev_value);
                        assert_eq!(1, pool.borrow().num_entries_or_locked());

                        let mut guard = locking.lock(&pool, 4).await;
                        let prev_value = guard.insert(String::from("Cache Entry Value"));
                        assert_eq!(Some(String::from("Previous value")), prev_value);
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        std::mem::drop(guard);
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        assert_eq!(
                            locking.lock(&pool, 4).await.value(),
                            Some(&String::from("Cache Entry Value"))
                        );
                    }

                    $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
                }

                mod nonexisting_entry {
                    use super::*;

                    fn test_sync<S>(locking: impl SyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>>,
                    {
                        let pool = locking.new_lockable();
                        assert_eq!(0, pool.borrow().num_entries_or_locked());

                        let mut guard = locking.lock(&pool, 4);
                        let prev_value = guard.insert(String::from("Cache Entry Value"));
                        assert_eq!(None, prev_value);
                        assert_eq!(1, pool.borrow().num_entries_or_locked());

                        std::mem::drop(guard);
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        assert_eq!(
                            locking.lock(&pool, 4).value(),
                            Some(&String::from("Cache Entry Value"))
                        );
                    }

                    async fn test_async<S>(locking: impl AsyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>> + Sync,
                    {
                        let pool = locking.new_lockable();
                        assert_eq!(0, pool.borrow().num_entries_or_locked());

                        let mut guard = locking.lock(&pool, 4).await;
                        let prev_value = guard.insert(String::from("Cache Entry Value"));
                        assert_eq!(None, prev_value);
                        assert_eq!(1, pool.borrow().num_entries_or_locked());

                        std::mem::drop(guard);
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        assert_eq!(
                            locking.lock(&pool, 4).await.value(),
                            Some(&String::from("Cache Entry Value"))
                        );
                    }

                    $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
                }
            }

            mod try_insert {
                use super::*;

                mod existing_entry {
                    use super::*;

                    fn test_sync<S>(locking: impl SyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>>,
                    {
                        let pool = locking.new_lockable();
                        locking.lock(&pool, 4).insert(String::from("Previous Value"));
                        assert_eq!(1, pool.borrow().num_entries_or_locked());

                        let mut guard = locking.lock(&pool, 4);
                        let result = guard.try_insert(String::from("Cache Entry Value"));
                        assert_eq!(Err(TryInsertError::AlreadyExists{value: String::from("Cache Entry Value")}), result);
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        std::mem::drop(guard);
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        assert_eq!(
                            locking.lock(&pool, 4).value(),
                            Some(&String::from("Previous Value"))
                        );
                    }

                    async fn test_async<S>(locking: impl AsyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>> + Sync,
                    {
                        let pool = locking.new_lockable();
                        locking.lock(&pool, 4).await.insert(String::from("Previous Value"));
                        assert_eq!(1, pool.borrow().num_entries_or_locked());

                        let mut guard = locking.lock(&pool, 4).await;
                        let result = guard.try_insert(String::from("Cache Entry Value"));
                        assert_eq!(Err(TryInsertError::AlreadyExists{value: String::from("Cache Entry Value")}), result);
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        std::mem::drop(guard);
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        assert_eq!(
                            locking.lock(&pool, 4).await.value(),
                            Some(&String::from("Previous Value"))
                        );
                    }

                    $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
                }

                mod nonexisting_entry {
                    use super::*;

                    fn test_sync<S>(locking: impl SyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>>,
                    {
                        let pool = locking.new_lockable();
                        assert_eq!(0, pool.borrow().num_entries_or_locked());

                        let mut guard = locking.lock(&pool, 4);
                        let new_entry = guard.try_insert(String::from("Cache Entry Value"));
                        assert_eq!(String::from("Cache Entry Value"), *new_entry.unwrap());
                        assert_eq!(1, pool.borrow().num_entries_or_locked());

                        std::mem::drop(guard);
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        assert_eq!(
                            locking.lock(&pool, 4).value(),
                            Some(&String::from("Cache Entry Value"))
                        );
                    }

                    async fn test_async<S>(locking: impl AsyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>> + Sync,
                    {
                        let pool = locking.new_lockable();
                        assert_eq!(0, pool.borrow().num_entries_or_locked());

                        let mut guard = locking.lock(&pool, 4).await;
                        let new_entry = guard.try_insert(String::from("Cache Entry Value"));
                        assert_eq!(String::from("Cache Entry Value"), *new_entry.unwrap());
                        assert_eq!(1, pool.borrow().num_entries_or_locked());

                        std::mem::drop(guard);
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        assert_eq!(
                            locking.lock(&pool, 4).await.value(),
                            Some(&String::from("Cache Entry Value"))
                        );
                    }

                    $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
                }

                mod nonexisting_entry_and_modify_it_through_the_returned_reference {
                    use super::*;

                    fn test_sync<S>(locking: impl SyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>>,
                    {
                        let pool = locking.new_lockable();
                        assert_eq!(0, pool.borrow().num_entries_or_locked());

                        let mut guard = locking.lock(&pool, 4);
                        let new_entry = guard.try_insert(String::from("Cache Entry Value"));
                        *new_entry.unwrap() = String::from("New Value");
                        assert_eq!(1, pool.borrow().num_entries_or_locked());

                        std::mem::drop(guard);
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        assert_eq!(
                            locking.lock(&pool, 4).value(),
                            Some(&String::from("New Value"))
                        );
                    }

                    async fn test_async<S>(locking: impl AsyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>> + Sync,
                    {
                        let pool = locking.new_lockable();
                        assert_eq!(0, pool.borrow().num_entries_or_locked());

                        let mut guard = locking.lock(&pool, 4).await;
                        let new_entry = guard.try_insert(String::from("Cache Entry Value"));
                        *new_entry.unwrap() = String::from("New Value");
                        assert_eq!(1, pool.borrow().num_entries_or_locked());

                        std::mem::drop(guard);
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        assert_eq!(
                            locking.lock(&pool, 4).await.value(),
                            Some(&String::from("New Value"))
                        );
                    }

                    $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
                }
            }

            mod remove {
                use super::*;

                mod existing_entry {
                    use super::*;

                    fn test_sync<S>(locking: impl SyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>>,
                    {
                        let pool = locking.new_lockable();
                        locking.lock(&pool, 4)
                            .insert(String::from("Cache Entry Value"));

                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        let mut guard = locking.lock(&pool, 4);
                        assert_eq!(Some("Cache Entry Value".into()), guard.remove());
                        std::mem::drop(guard);

                        assert_eq!(0, pool.borrow().num_entries_or_locked());
                        assert_eq!(locking.lock(&pool, 4).value(), None);
                    }

                    async fn test_async<S>(locking: impl AsyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>> + Sync,
                    {
                        let pool = locking.new_lockable();
                        locking.lock(&pool, 4)
                            .await
                            .insert(String::from("Cache Entry Value"));

                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        let mut guard = locking.lock(&pool, 4).await;
                        assert_eq!(Some("Cache Entry Value".into()), guard.remove());
                        std::mem::drop(guard);

                        assert_eq!(0, pool.borrow().num_entries_or_locked());
                        assert_eq!(locking.lock(&pool, 4).await.value(), None);
                    }

                    $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
                }

                mod nonexisting_entry_in_nonempty_map {
                    use super::*;

                    fn test_sync<S>(locking: impl SyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>>,
                    {
                        let pool = locking.new_lockable();
                        locking.lock(&pool, 4)
                            .insert(String::from("Cache Entry Value"));

                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        let mut guard = locking.lock(&pool, 5);
                        assert_eq!(None, guard.remove());
                        std::mem::drop(guard);

                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        assert_eq!(locking.lock(&pool, 4).value(), Some(&String::from("Cache Entry Value")));
                    }

                    async fn test_async<S>(locking: impl AsyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>> + Sync,
                    {
                        let pool = locking.new_lockable();
                        locking.lock(&pool, 4)
                            .await
                            .insert(String::from("Cache Entry Value"));

                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        let mut guard = locking.lock(&pool, 5).await;
                        assert_eq!(None, guard.remove());
                        std::mem::drop(guard);

                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        assert_eq!(locking.lock(&pool, 4).await.value(), Some(&String::from("Cache Entry Value")));
                    }

                    $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
                }

                mod nonexisting_entry_in_empty_map {
                    use super::*;

                    fn test_sync<S>(locking: impl SyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>>,
                    {
                        let pool = locking.new_lockable();
                        assert_eq!(0, pool.borrow().num_entries_or_locked());

                        let mut guard = locking.lock(&pool, 5);
                        assert_eq!(None, guard.remove());
                        std::mem::drop(guard);

                        assert_eq!(0, pool.borrow().num_entries_or_locked());
                        assert_eq!(locking.lock(&pool, 4).value(), None);
                    }

                    async fn test_async<S>(locking: impl AsyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>> + Sync,
                    {
                        let pool = locking.new_lockable();
                        assert_eq!(0, pool.borrow().num_entries_or_locked());

                        let mut guard = locking.lock(&pool, 5).await;
                        assert_eq!(None, guard.remove());
                        std::mem::drop(guard);

                        assert_eq!(0, pool.borrow().num_entries_or_locked());
                        assert_eq!(locking.lock(&pool, 4).await.value(), None);
                    }

                    $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
                }
            }

            mod value {
                use super::*;

                mod existing_entry {
                    use super::*;

                    fn test_sync<S>(locking: impl SyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>>,
                    {
                        let pool = locking.new_lockable();
                        let mut guard = locking.lock(&pool, 4);
                        guard.insert(String::from("Cache Entry Value"));
                        std::mem::drop(guard);

                        assert_eq!(
                            locking.lock(&pool, 4).value(),
                            Some(&String::from("Cache Entry Value"))
                        );
                    }

                    async fn test_async<S>(locking: impl AsyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>> + Sync,
                    {
                        let pool = locking.new_lockable();
                        let mut guard = locking.lock(&pool, 4).await;
                        guard.insert(String::from("Cache Entry Value"));
                        std::mem::drop(guard);

                        assert_eq!(
                            locking.lock(&pool, 4).await.value(),
                            Some(&String::from("Cache Entry Value"))
                        );
                    }

                    $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
                }

                mod nonexisting_entry {
                    use super::*;

                    fn test_sync<S>(locking: impl SyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>>,
                    {
                        let pool = locking.new_lockable();

                        assert_eq!(
                            locking.lock(&pool, 4).value(),
                            None,
                        );
                    }

                    async fn test_async<S>(locking: impl AsyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>> + Sync,
                    {
                        let pool = locking.new_lockable();

                        assert_eq!(
                            locking.lock(&pool, 4).await.value(),
                            None,
                        );
                    }

                    $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
                }
            }

            mod value_mut {
                use super::*;

                mod existing_entry {
                    use super::*;

                    fn test_sync<S>(locking: impl SyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>>,
                    {
                        let pool = locking.new_lockable();
                        assert_eq!(0, pool.borrow().num_entries_or_locked());
                        let mut guard = locking.lock(&pool, 4);
                        guard.insert(String::from("Cache Entry Value"));
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        std::mem::drop(guard);
                        assert_eq!(String::from("Cache Entry Value"), *locking.lock(&pool, 4).value_mut().unwrap());
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        assert_eq!(
                            locking.lock(&pool, 4).value(),
                            Some(&String::from("Cache Entry Value"))
                        );
                    }

                    async fn test_async<S>(locking: impl AsyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>> + Sync,
                    {
                        let pool = locking.new_lockable();
                        assert_eq!(0, pool.borrow().num_entries_or_locked());
                        let mut guard = locking.lock(&pool, 4).await;
                        guard.insert(String::from("Cache Entry Value"));
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        std::mem::drop(guard);
                        assert_eq!(String::from("Cache Entry Value"), *locking.lock(&pool, 4).await.value_mut().unwrap());
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        assert_eq!(
                            locking.lock(&pool, 4).await.value(),
                            Some(&String::from("Cache Entry Value"))
                        );
                    }

                    $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
                }

                mod existing_entry_modify_returned_reference {
                    use super::*;

                    fn test_sync<S>(locking: impl SyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>>,
                    {
                        let pool = locking.new_lockable();
                        assert_eq!(0, pool.borrow().num_entries_or_locked());
                        let mut guard = locking.lock(&pool, 4);
                        guard.insert(String::from("Cache Entry Value"));
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        std::mem::drop(guard);
                        *locking.lock(&pool, 4).value_mut().unwrap() = String::from("New Cache Entry Value");
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        assert_eq!(
                            locking.lock(&pool, 4).value(),
                            Some(&String::from("New Cache Entry Value"))
                        );
                    }

                    async fn test_async<S>(locking: impl AsyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>> + Sync,
                    {
                        let pool = locking.new_lockable();
                        assert_eq!(0, pool.borrow().num_entries_or_locked());
                        let mut guard = locking.lock(&pool, 4).await;
                        guard.insert(String::from("Cache Entry Value"));
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        std::mem::drop(guard);
                        *locking.lock(&pool, 4).await.value_mut().unwrap() = String::from("New Cache Entry Value");
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        assert_eq!(
                            locking.lock(&pool, 4).await.value(),
                            Some(&String::from("New Cache Entry Value"))
                        );
                    }

                    $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
                }

                mod nonexisting_entry {
                    use super::*;

                    fn test_sync<S>(locking: impl SyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>>,
                    {
                        let pool = locking.new_lockable();
                        assert_eq!(0, pool.borrow().num_entries_or_locked());
                        assert_eq!(None, locking.lock(&pool, 4).value_mut());
                    }

                    async fn test_async<S>(locking: impl AsyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>> + Sync,
                    {
                        let pool = locking.new_lockable();
                        assert_eq!(0, pool.borrow().num_entries_or_locked());
                        assert_eq!(None, locking.lock(&pool, 4).await.value_mut());
                    }

                    $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
                }
            }

            mod value_or_insert {
                use super::*;

                mod existing_entry {
                    use super::*;

                    fn test_sync<S>(locking: impl SyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>>,
                    {
                        let pool = locking.new_lockable();
                        assert_eq!(0, pool.borrow().num_entries_or_locked());
                        let mut guard = locking.lock(&pool, 4);
                        guard.insert(String::from("Cache Entry Value"));
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        std::mem::drop(guard);
                        assert_eq!(String::from("Cache Entry Value"), *locking.lock(&pool, 4).value_or_insert(String::from("New Value")));
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        assert_eq!(
                            locking.lock(&pool, 4).value(),
                            Some(&String::from("Cache Entry Value"))
                        );
                    }

                    async fn test_async<S>(locking: impl AsyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>> + Sync,
                    {
                        let pool = locking.new_lockable();
                        assert_eq!(0, pool.borrow().num_entries_or_locked());
                        let mut guard = locking.lock(&pool, 4).await;
                        guard.insert(String::from("Cache Entry Value"));
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        std::mem::drop(guard);
                        assert_eq!(String::from("Cache Entry Value"), *locking.lock(&pool, 4).await.value_or_insert(String::from("Unused New Value")));
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        assert_eq!(
                            locking.lock(&pool, 4).await.value(),
                            Some(&String::from("Cache Entry Value"))
                        );
                    }

                    $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
                }

                mod existing_entry_modify_returned_reference {
                    use super::*;

                    fn test_sync<S>(locking: impl SyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>>,
                    {
                        let pool = locking.new_lockable();
                        assert_eq!(0, pool.borrow().num_entries_or_locked());
                        let mut guard = locking.lock(&pool, 4);
                        guard.insert(String::from("Cache Entry Value"));
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        std::mem::drop(guard);
                        *locking.lock(&pool, 4).value_or_insert(String::from("Unused New Value")) = String::from("New Cache Entry Value");
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        assert_eq!(
                            locking.lock(&pool, 4).value(),
                            Some(&String::from("New Cache Entry Value"))
                        );
                    }

                    async fn test_async<S>(locking: impl AsyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>> + Sync,
                    {
                        let pool = locking.new_lockable();
                        assert_eq!(0, pool.borrow().num_entries_or_locked());
                        let mut guard = locking.lock(&pool, 4).await;
                        guard.insert(String::from("Cache Entry Value"));
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        std::mem::drop(guard);
                        *locking.lock(&pool, 4).await.value_or_insert(String::from("Unused New Value")) = String::from("New Cache Entry Value");
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        assert_eq!(
                            locking.lock(&pool, 4).await.value(),
                            Some(&String::from("New Cache Entry Value"))
                        );
                    }

                    $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
                }

                mod nonexisting_entry {
                    use super::*;

                    fn test_sync<S>(locking: impl SyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>>,
                    {
                        let pool = locking.new_lockable();
                        assert_eq!(0, pool.borrow().num_entries_or_locked());
                        assert_eq!(String::from("New Value"), *locking.lock(&pool, 4).value_or_insert(String::from("New Value")));
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        assert_eq!(
                            locking.lock(&pool, 4).value(),
                            Some(&String::from("New Value"))
                        );
                    }

                    async fn test_async<S>(locking: impl AsyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>> + Sync,
                    {
                        let pool = locking.new_lockable();
                        assert_eq!(0, pool.borrow().num_entries_or_locked());
                        assert_eq!(String::from("New Value"), *locking.lock(&pool, 4).await.value_or_insert(String::from("New Value")));
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        assert_eq!(
                            locking.lock(&pool, 4).await.value(),
                            Some(&String::from("New Value"))
                        );
                    }

                    $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
                }

                mod nonexisting_entry_modify_returned_reference {
                    use super::*;

                    fn test_sync<S>(locking: impl SyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>>,
                    {
                        let pool = locking.new_lockable();
                        assert_eq!(0, pool.borrow().num_entries_or_locked());
                        *locking.lock(&pool, 4).value_or_insert(String::from("New Value")) = String::from("Even Newer Value");
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        assert_eq!(
                            locking.lock(&pool, 4).value(),
                            Some(&String::from("Even Newer Value"))
                        );
                    }

                    async fn test_async<S>(locking: impl AsyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>> + Sync,
                    {
                        let pool = locking.new_lockable();
                        assert_eq!(0, pool.borrow().num_entries_or_locked());
                        *locking.lock(&pool, 4).await.value_or_insert(String::from("New Value")) = String::from("Even Newer Value");
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        assert_eq!(
                            locking.lock(&pool, 4).await.value(),
                            Some(&String::from("Even Newer Value"))
                        );
                    }

                    $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
                }
            }

            mod value_or_insert_with {
                use super::*;

                mod existing_entry {
                    use super::*;

                    fn test_sync<S>(locking: impl SyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>>,
                    {
                        let pool = locking.new_lockable();
                        assert_eq!(0, pool.borrow().num_entries_or_locked());
                        let mut guard = locking.lock(&pool, 4);
                        guard.insert(String::from("Cache Entry Value"));
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        std::mem::drop(guard);
                        assert_eq!(String::from("Cache Entry Value"), *locking.lock(&pool, 4).value_or_insert_with(|| String::from("New Value")));
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        assert_eq!(
                            locking.lock(&pool, 4).value(),
                            Some(&String::from("Cache Entry Value"))
                        );
                    }

                    async fn test_async<S>(locking: impl AsyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>> + Sync,
                    {
                        let pool = locking.new_lockable();
                        assert_eq!(0, pool.borrow().num_entries_or_locked());
                        let mut guard = locking.lock(&pool, 4).await;
                        guard.insert(String::from("Cache Entry Value"));
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        std::mem::drop(guard);
                        assert_eq!(String::from("Cache Entry Value"), *locking.lock(&pool, 4).await.value_or_insert_with(|| String::from("Unused New Value")));
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        assert_eq!(
                            locking.lock(&pool, 4).await.value(),
                            Some(&String::from("Cache Entry Value"))
                        );
                    }

                    $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
                }

                mod existing_entry_modify_returned_reference {
                    use super::*;

                    fn test_sync<S>(locking: impl SyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>>,
                    {
                        let pool = locking.new_lockable();
                        assert_eq!(0, pool.borrow().num_entries_or_locked());
                        let mut guard = locking.lock(&pool, 4);
                        guard.insert(String::from("Cache Entry Value"));
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        std::mem::drop(guard);
                        *locking.lock(&pool, 4).value_or_insert_with(|| String::from("Unused New Value")) = String::from("New Cache Entry Value");
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        assert_eq!(
                            locking.lock(&pool, 4).value(),
                            Some(&String::from("New Cache Entry Value"))
                        );
                    }

                    async fn test_async<S>(locking: impl AsyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>> + Sync,
                    {
                        let pool = locking.new_lockable();
                        assert_eq!(0, pool.borrow().num_entries_or_locked());
                        let mut guard = locking.lock(&pool, 4).await;
                        guard.insert(String::from("Cache Entry Value"));
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        std::mem::drop(guard);
                        *locking.lock(&pool, 4).await.value_or_insert_with(|| String::from("Unused New Value")) = String::from("New Cache Entry Value");
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        assert_eq!(
                            locking.lock(&pool, 4).await.value(),
                            Some(&String::from("New Cache Entry Value"))
                        );
                    }

                    $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
                }

                mod existing_entry_then_callback_isnt_called {
                    use super::*;

                    fn test_sync<S>(locking: impl SyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>>,
                    {
                        let pool = locking.new_lockable();
                        assert_eq!(0, pool.borrow().num_entries_or_locked());
                        let mut guard = locking.lock(&pool, 4);
                        guard.insert(String::from("Cache Entry Value"));
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        std::mem::drop(guard);
                        assert_eq!(String::from("Cache Entry Value"), *locking.lock(&pool, 4).value_or_insert_with(|| panic!("Callback called")));
                    }

                    async fn test_async<S>(locking: impl AsyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>> + Sync,
                    {
                        let pool = locking.new_lockable();
                        assert_eq!(0, pool.borrow().num_entries_or_locked());
                        let mut guard = locking.lock(&pool, 4).await;
                        guard.insert(String::from("Cache Entry Value"));
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        std::mem::drop(guard);
                        assert_eq!(String::from("Cache Entry Value"), *locking.lock(&pool, 4).await.value_or_insert_with(|| panic!("Callback called")));
                    }

                    $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
                }

                mod nonexisting_entry {
                    use super::*;

                    fn test_sync<S>(locking: impl SyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>>,
                    {
                        let pool = locking.new_lockable();
                        assert_eq!(0, pool.borrow().num_entries_or_locked());
                        assert_eq!(String::from("New Value"), *locking.lock(&pool, 4).value_or_insert_with(|| String::from("New Value")));
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        assert_eq!(
                            locking.lock(&pool, 4).value(),
                            Some(&String::from("New Value"))
                        );
                    }

                    async fn test_async<S>(locking: impl AsyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>> + Sync,
                    {
                        let pool = locking.new_lockable();
                        assert_eq!(0, pool.borrow().num_entries_or_locked());
                        assert_eq!(String::from("New Value"), *locking.lock(&pool, 4).await.value_or_insert_with(|| String::from("New Value")));
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        assert_eq!(
                            locking.lock(&pool, 4).await.value(),
                            Some(&String::from("New Value"))
                        );
                    }

                    $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
                }

                mod nonexisting_entry_modify_returned_reference {
                    use super::*;

                    fn test_sync<S>(locking: impl SyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>>,
                    {
                        let pool = locking.new_lockable();
                        assert_eq!(0, pool.borrow().num_entries_or_locked());
                        *locking.lock(&pool, 4).value_or_insert_with(|| String::from("New Value")) = String::from("Even Newer Value");
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        assert_eq!(
                            locking.lock(&pool, 4).value(),
                            Some(&String::from("Even Newer Value"))
                        );
                    }

                    async fn test_async<S>(locking: impl AsyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>> + Sync,
                    {
                        let pool = locking.new_lockable();
                        assert_eq!(0, pool.borrow().num_entries_or_locked());
                        *locking.lock(&pool, 4).await.value_or_insert_with(|| String::from("New Value")) = String::from("Even Newer Value");
                        assert_eq!(1, pool.borrow().num_entries_or_locked());
                        assert_eq!(
                            locking.lock(&pool, 4).await.value(),
                            Some(&String::from("Even Newer Value"))
                        );
                    }

                    $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
                }
            }

            mod key {
                use super::*;

                fn test_sync<S>(locking: impl SyncLocking<S, isize, String>)
                where
                    S: Borrow<$lockable_type<isize, String>>,
                {
                    let pool = locking.new_lockable();
                    assert_eq!(0, pool.borrow().num_entries_or_locked());
                    let mut guard = locking.lock(&pool, 4);
                    assert_eq!(4, *guard.key());  // key of nonexisting entry
                    guard.insert(String::from("Cache Entry Value"));
                    std::mem::drop(guard);
                    assert_eq!(4, *locking.lock(&pool, 4).key());  // key of existing entry
                }

                async fn test_async<S>(locking: impl AsyncLocking<S, isize, String>)
                where
                    S: Borrow<$lockable_type<isize, String>> + Sync,
                {
                    let pool = locking.new_lockable();
                    assert_eq!(0, pool.borrow().num_entries_or_locked());
                    let mut guard = locking.lock(&pool, 4).await;
                    assert_eq!(4, *guard.key());  // key of nonexisting entry
                    guard.insert(String::from("Cache Entry Value"));
                    std::mem::drop(guard);
                    assert_eq!(4, *locking.lock(&pool, 4).await.key()); // key of existing entry
                }

                $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
            }

            mod multiple_operations_on_same_guard {
                use super::*;

                fn test_sync<S>(locking: impl SyncLocking<S, isize, String>)
                where
                    S: Borrow<$lockable_type<isize, String>>,
                {
                    let pool = locking.new_lockable();
                    assert_eq!(0, pool.borrow().num_entries_or_locked());
                    let mut guard = locking.lock(&pool, 4);
                    assert_eq!(None, guard.value());

                    assert_eq!(None, guard.insert(String::from("Cache Entry Value")));
                    assert_eq!(&String::from("Cache Entry Value"), guard.value().unwrap());

                    *guard.value_mut().unwrap() = String::from("Another value");
                    assert_eq!(&String::from("Another value"), guard.value().unwrap());

                    assert_eq!(Some(String::from("Another value")), guard.remove());
                    assert_eq!(None, guard.value());

                    assert_eq!(None, guard.insert(String::from("Last Value")));

                    std::mem::drop(guard);
                    assert_eq!(String::from("Last Value"), *locking.lock(&pool, 4).value().unwrap());
                }

                async fn test_async<S>(locking: impl AsyncLocking<S, isize, String>)
                where
                    S: Borrow<$lockable_type<isize, String>> + Sync,
                {
                    let pool = locking.new_lockable();
                    assert_eq!(0, pool.borrow().num_entries_or_locked());
                    let mut guard = locking.lock(&pool, 4).await;
                    assert_eq!(None, guard.value());

                    assert_eq!(None, guard.insert(String::from("Cache Entry Value")));
                    assert_eq!(&String::from("Cache Entry Value"), guard.value().unwrap());

                    *guard.value_mut().unwrap() = String::from("Another value");
                    assert_eq!(&String::from("Another value"), guard.value().unwrap());

                    assert_eq!(Some(String::from("Another value")), guard.remove());
                    assert_eq!(None, guard.value());

                    assert_eq!(None, guard.insert(String::from("Last Value")));

                    std::mem::drop(guard);
                    assert_eq!(String::from("Last Value"), *locking.lock(&pool, 4).await.value().unwrap());
                }

                $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
            }
        }

        mod limit {
            // TODO More tests for limits, see the TODO at the top of this file

            use super::*;

            mod key_has_an_entry_and_the_map_is_at_the_limit {
                // Locking a key that already has an entry doesn't add an entry to the map, so nothing must get evicted for it

                use super::*;

                fn test_sync<S>(locking: impl SyncLocking<S, isize, String>)
                where
                    S: Borrow<$lockable_type<isize, String>>,
                {
                    let map = locking.new_lockable();
                    locking.lock(&map, 1).insert(String::from("Value 1"));
                    locking.lock(&map, 2).insert(String::from("Value 2"));

                    let mut evicted = vec![];
                    let guard = locking.lock_with_limit(&map, 1, 2, &mut evicted).expect("The key is locked");
                    assert_eq!(Vec::<isize>::new(), evicted);
                    assert_eq!(Some(&String::from("Value 1")), guard.value());
                    std::mem::drop(guard);

                    $crate::tests::assert_vec_eq_unordered(
                        vec![(1, String::from("Value 1")), (2, String::from("Value 2"))],
                        locking.extract(map).into_entries_unordered().collect(),
                    );
                }

                async fn test_async<S>(locking: impl AsyncLocking<S, isize, String>)
                where
                    S: Borrow<$lockable_type<isize, String>> + Sync,
                {
                    let map = locking.new_lockable();
                    locking.lock(&map, 1).await.insert(String::from("Value 1"));
                    locking.lock(&map, 2).await.insert(String::from("Value 2"));

                    let mut evicted = vec![];
                    let guard = locking.lock_with_limit(&map, 1, 2, &mut evicted).await.expect("The key is locked");
                    assert_eq!(Vec::<isize>::new(), evicted);
                    assert_eq!(Some(&String::from("Value 1")), guard.value());
                    std::mem::drop(guard);

                    $crate::tests::assert_vec_eq_unordered(
                        vec![(1, String::from("Value 1")), (2, String::from("Value 2"))],
                        locking.extract(map).into_entries_unordered().collect(),
                    );
                }

                $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
            }

            mod key_has_an_entry_and_the_map_is_above_the_limit {
                // A map can get above its limit, e.g. when all of its entries are locked while a new one gets added.
                // Locking a key that already has an entry then brings the map back to the limit, but not below it,
                // and it doesn't evict the entry that is being locked.

                use super::*;

                fn test_sync<S>(locking: impl SyncLocking<S, isize, String>)
                where
                    S: Borrow<$lockable_type<isize, String>>,
                {
                    let map = locking.new_lockable();
                    locking.lock(&map, 1).insert(String::from("Value 1"));
                    locking.lock(&map, 2).insert(String::from("Value 2"));
                    locking.lock(&map, 3).insert(String::from("Value 3"));

                    let mut evicted = vec![];
                    let guard = locking.lock_with_limit(&map, 1, 2, &mut evicted).expect("The key is locked");
                    assert_eq!(1, evicted.len());
                    assert_ne!(1, evicted[0]);
                    assert_eq!(Some(&String::from("Value 1")), guard.value());
                    std::mem::drop(guard);

                    // Which entry gets evicted depends on the type of the map
                    let mut expected_entries = vec![
                        (1, String::from("Value 1")),
                        (2, String::from("Value 2")),
                        (3, String::from("Value 3")),
                    ];
                    expected_entries.retain(|(key, _value)| *key != evicted[0]);
                    $crate::tests::assert_vec_eq_unordered(
                        expected_entries,
                        locking.extract(map).into_entries_unordered().collect(),
                    );
                }

                async fn test_async<S>(locking: impl AsyncLocking<S, isize, String>)
                where
                    S: Borrow<$lockable_type<isize, String>> + Sync,
                {
                    let map = locking.new_lockable();
                    locking.lock(&map, 1).await.insert(String::from("Value 1"));
                    locking.lock(&map, 2).await.insert(String::from("Value 2"));
                    locking.lock(&map, 3).await.insert(String::from("Value 3"));

                    let mut evicted = vec![];
                    let guard = locking.lock_with_limit(&map, 1, 2, &mut evicted).await.expect("The key is locked");
                    assert_eq!(1, evicted.len());
                    assert_ne!(1, evicted[0]);
                    assert_eq!(Some(&String::from("Value 1")), guard.value());
                    std::mem::drop(guard);

                    // Which entry gets evicted depends on the type of the map
                    let mut expected_entries = vec![
                        (1, String::from("Value 1")),
                        (2, String::from("Value 2")),
                        (3, String::from("Value 3")),
                    ];
                    expected_entries.retain(|(key, _value)| *key != evicted[0]);
                    $crate::tests::assert_vec_eq_unordered(
                        expected_entries,
                        locking.extract(map).into_entries_unordered().collect(),
                    );
                }

                $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
            }

            mod key_has_the_only_unlocked_entry_and_the_map_is_above_the_limit {
                // The entry of the key that is being locked is the only one that could get evicted. It must not be,
                // whatever the order is in which the map goes through its entries.

                use super::*;

                fn test_sync<S>(locking: impl SyncLocking<S, isize, String>)
                where
                    S: Borrow<$lockable_type<isize, String>>,
                {
                    let map = locking.new_lockable();
                    locking.lock(&map, 1).insert(String::from("Value 1"));
                    locking.lock(&map, 2).insert(String::from("Value 2"));
                    let other_guard = locking.lock(&map, 2);
                    assert_eq!(2, map.borrow().num_entries_or_locked());

                    let mut evicted = vec![];
                    let guard = locking.lock_with_limit(&map, 1, 1, &mut evicted).expect("The key is locked");
                    assert_eq!(Vec::<isize>::new(), evicted);
                    assert_eq!(Some(&String::from("Value 1")), guard.value());
                    std::mem::drop(guard);
                    std::mem::drop(other_guard);

                    $crate::tests::assert_vec_eq_unordered(
                        vec![(1, String::from("Value 1")), (2, String::from("Value 2"))],
                        locking.extract(map).into_entries_unordered().collect(),
                    );
                }

                async fn test_async<S>(locking: impl AsyncLocking<S, isize, String>)
                where
                    S: Borrow<$lockable_type<isize, String>> + Sync,
                {
                    let map = locking.new_lockable();
                    locking.lock(&map, 1).await.insert(String::from("Value 1"));
                    locking.lock(&map, 2).await.insert(String::from("Value 2"));
                    let other_guard = locking.lock(&map, 2).await;
                    assert_eq!(2, map.borrow().num_entries_or_locked());

                    let mut evicted = vec![];
                    let guard = locking.lock_with_limit(&map, 1, 1, &mut evicted).await.expect("The key is locked");
                    assert_eq!(Vec::<isize>::new(), evicted);
                    assert_eq!(Some(&String::from("Value 1")), guard.value());
                    std::mem::drop(guard);
                    std::mem::drop(other_guard);

                    $crate::tests::assert_vec_eq_unordered(
                        vec![(1, String::from("Value 1")), (2, String::from("Value 2"))],
                        locking.extract(map).into_entries_unordered().collect(),
                    );
                }

                $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
            }

            mod key_has_an_entry_and_the_limit_is_one {
                // With a limit of one, the only entry that could get evicted is the one that is being locked

                use super::*;

                fn test_sync<S>(locking: impl SyncLocking<S, isize, String>)
                where
                    S: Borrow<$lockable_type<isize, String>>,
                {
                    let map = locking.new_lockable();
                    locking.lock(&map, 1).insert(String::from("Value 1"));
                    assert_eq!(1, map.borrow().num_entries_or_locked());

                    let mut evicted = vec![];
                    let guard = locking.lock_with_limit(&map, 1, 1, &mut evicted).expect("The key is locked");
                    assert_eq!(Vec::<isize>::new(), evicted);
                    assert_eq!(Some(&String::from("Value 1")), guard.value());
                    std::mem::drop(guard);

                    $crate::tests::assert_vec_eq_unordered(
                        vec![(1, String::from("Value 1"))],
                        locking.extract(map).into_entries_unordered().collect(),
                    );
                }

                async fn test_async<S>(locking: impl AsyncLocking<S, isize, String>)
                where
                    S: Borrow<$lockable_type<isize, String>> + Sync,
                {
                    let map = locking.new_lockable();
                    locking.lock(&map, 1).await.insert(String::from("Value 1"));
                    assert_eq!(1, map.borrow().num_entries_or_locked());

                    let mut evicted = vec![];
                    let guard = locking.lock_with_limit(&map, 1, 1, &mut evicted).await.expect("The key is locked");
                    assert_eq!(Vec::<isize>::new(), evicted);
                    assert_eq!(Some(&String::from("Value 1")), guard.value());
                    std::mem::drop(guard);

                    $crate::tests::assert_vec_eq_unordered(
                        vec![(1, String::from("Value 1"))],
                        locking.extract(map).into_entries_unordered().collect(),
                    );
                }

                $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
            }

            mod key_is_locked_and_the_map_is_at_the_limit {
                // A try_lock that doesn't get the lock doesn't add an entry to the map either

                use super::*;

                fn test_sync<S>(locking: impl SyncLocking<S, isize, String>)
                where
                    S: Borrow<$lockable_type<isize, String>>,
                {
                    let map = locking.new_lockable();
                    locking.lock(&map, 1).insert(String::from("Value 1"));
                    locking.lock(&map, 2).insert(String::from("Value 2"));
                    let guard = locking.lock(&map, 1);

                    let mut evicted = vec![];
                    let second_guard = locking.lock_with_limit(&map, 1, 2, &mut evicted);
                    assert!(second_guard.is_none());
                    assert_eq!(Vec::<isize>::new(), evicted);
                    std::mem::drop(second_guard);
                    std::mem::drop(guard);

                    $crate::tests::assert_vec_eq_unordered(
                        vec![(1, String::from("Value 1")), (2, String::from("Value 2"))],
                        locking.extract(map).into_entries_unordered().collect(),
                    );
                }

                async fn test_async<S>(locking: impl AsyncLocking<S, isize, String>)
                where
                    S: Borrow<$lockable_type<isize, String>> + Sync,
                {
                    let map = locking.new_lockable();
                    locking.lock(&map, 1).await.insert(String::from("Value 1"));
                    locking.lock(&map, 2).await.insert(String::from("Value 2"));
                    let guard = locking.lock(&map, 1).await;

                    let mut evicted = vec![];
                    let second_guard = locking.lock_with_limit(&map, 1, 2, &mut evicted).await;
                    assert!(second_guard.is_none());
                    assert_eq!(Vec::<isize>::new(), evicted);
                    std::mem::drop(second_guard);
                    std::mem::drop(guard);

                    $crate::tests::assert_vec_eq_unordered(
                        vec![(1, String::from("Value 1")), (2, String::from("Value 2"))],
                        locking.extract(map).into_entries_unordered().collect(),
                    );
                }

                // Only for the locking functions that don't wait. The others would wait for the key forever.

                #[test]
                fn try_lock() {
                    test_sync(TryLock);
                }

                #[test]
                fn try_lock_owned() {
                    test_sync(TryLockOwned);
                }

                #[tokio::test]
                async fn try_lock_async() {
                    test_async(TryLockAsync).await;
                }

                #[tokio::test]
                async fn try_lock_owned_async() {
                    test_async(TryLockOwnedAsync).await;
                }
            }

            mod key_is_locked_and_the_map_is_above_the_limit {
                // A map that is above its limit gets brought back to the limit by every locking call with that limit,
                // also by a try_lock that doesn't get the lock. But not further than that.

                use super::*;

                fn test_sync<S>(locking: impl SyncLocking<S, isize, String>)
                where
                    S: Borrow<$lockable_type<isize, String>>,
                {
                    let map = locking.new_lockable();
                    locking.lock(&map, 1).insert(String::from("Value 1"));
                    locking.lock(&map, 2).insert(String::from("Value 2"));
                    locking.lock(&map, 3).insert(String::from("Value 3"));
                    let guard = locking.lock(&map, 1);

                    let mut evicted = vec![];
                    let second_guard = locking.lock_with_limit(&map, 1, 2, &mut evicted);
                    assert!(second_guard.is_none());
                    assert_eq!(1, evicted.len());
                    assert_ne!(1, evicted[0]);
                    std::mem::drop(second_guard);
                    std::mem::drop(guard);

                    // Which entry gets evicted depends on the type of the map
                    let mut expected_entries = vec![
                        (1, String::from("Value 1")),
                        (2, String::from("Value 2")),
                        (3, String::from("Value 3")),
                    ];
                    expected_entries.retain(|(key, _value)| *key != evicted[0]);
                    $crate::tests::assert_vec_eq_unordered(
                        expected_entries,
                        locking.extract(map).into_entries_unordered().collect(),
                    );
                }

                async fn test_async<S>(locking: impl AsyncLocking<S, isize, String>)
                where
                    S: Borrow<$lockable_type<isize, String>> + Sync,
                {
                    let map = locking.new_lockable();
                    locking.lock(&map, 1).await.insert(String::from("Value 1"));
                    locking.lock(&map, 2).await.insert(String::from("Value 2"));
                    locking.lock(&map, 3).await.insert(String::from("Value 3"));
                    let guard = locking.lock(&map, 1).await;

                    let mut evicted = vec![];
                    let second_guard = locking.lock_with_limit(&map, 1, 2, &mut evicted).await;
                    assert!(second_guard.is_none());
                    assert_eq!(1, evicted.len());
                    assert_ne!(1, evicted[0]);
                    std::mem::drop(second_guard);
                    std::mem::drop(guard);

                    // Which entry gets evicted depends on the type of the map
                    let mut expected_entries = vec![
                        (1, String::from("Value 1")),
                        (2, String::from("Value 2")),
                        (3, String::from("Value 3")),
                    ];
                    expected_entries.retain(|(key, _value)| *key != evicted[0]);
                    $crate::tests::assert_vec_eq_unordered(
                        expected_entries,
                        locking.extract(map).into_entries_unordered().collect(),
                    );
                }

                // Only for the locking functions that don't wait. The others would wait for the key forever.

                #[test]
                fn try_lock() {
                    test_sync(TryLock);
                }

                #[test]
                fn try_lock_owned() {
                    test_sync(TryLockOwned);
                }

                #[tokio::test]
                async fn try_lock_async() {
                    test_async(TryLockAsync).await;
                }

                #[tokio::test]
                async fn try_lock_owned_async() {
                    test_async(TryLockOwnedAsync).await;
                }
            }

            mod key_is_new_and_the_map_is_at_the_limit {
                // These tests pass without the fix too. They are here so that a new key still evicts an entry.

                use super::*;

                fn test_sync<S>(locking: impl SyncLocking<S, isize, String>)
                where
                    S: Borrow<$lockable_type<isize, String>>,
                {
                    let map = locking.new_lockable();
                    locking.lock(&map, 1).insert(String::from("Value 1"));
                    locking.lock(&map, 2).insert(String::from("Value 2"));

                    let mut evicted = vec![];
                    let mut guard = locking.lock_with_limit(&map, 3, 2, &mut evicted).expect("The key is locked");
                    assert_eq!(1, evicted.len());
                    assert_eq!(None, guard.value());
                    guard.insert(String::from("Value 3"));
                    std::mem::drop(guard);

                    // Which entry gets evicted depends on the type of the map
                    let mut expected_entries = vec![
                        (1, String::from("Value 1")),
                        (2, String::from("Value 2")),
                        (3, String::from("Value 3")),
                    ];
                    expected_entries.retain(|(key, _value)| *key != evicted[0]);
                    assert_eq!(2, expected_entries.len());
                    $crate::tests::assert_vec_eq_unordered(
                        expected_entries,
                        locking.extract(map).into_entries_unordered().collect(),
                    );
                }

                async fn test_async<S>(locking: impl AsyncLocking<S, isize, String>)
                where
                    S: Borrow<$lockable_type<isize, String>> + Sync,
                {
                    let map = locking.new_lockable();
                    locking.lock(&map, 1).await.insert(String::from("Value 1"));
                    locking.lock(&map, 2).await.insert(String::from("Value 2"));

                    let mut evicted = vec![];
                    let mut guard = locking.lock_with_limit(&map, 3, 2, &mut evicted).await.expect("The key is locked");
                    assert_eq!(1, evicted.len());
                    assert_eq!(None, guard.value());
                    guard.insert(String::from("Value 3"));
                    std::mem::drop(guard);

                    // Which entry gets evicted depends on the type of the map
                    let mut expected_entries = vec![
                        (1, String::from("Value 1")),
                        (2, String::from("Value 2")),
                        (3, String::from("Value 3")),
                    ];
                    expected_entries.retain(|(key, _value)| *key != evicted[0]);
                    assert_eq!(2, expected_entries.len());
                    $crate::tests::assert_vec_eq_unordered(
                        expected_entries,
                        locking.extract(map).into_entries_unordered().collect(),
                    );
                }

                $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
            }

            mod key_is_new_and_the_map_is_below_the_limit {
                // These tests pass without the fix too

                use super::*;

                fn test_sync<S>(locking: impl SyncLocking<S, isize, String>)
                where
                    S: Borrow<$lockable_type<isize, String>>,
                {
                    let map = locking.new_lockable();
                    locking.lock(&map, 1).insert(String::from("Value 1"));

                    let mut evicted = vec![];
                    let mut guard = locking.lock_with_limit(&map, 3, 2, &mut evicted).expect("The key is locked");
                    assert_eq!(Vec::<isize>::new(), evicted);
                    assert_eq!(None, guard.value());
                    guard.insert(String::from("Value 3"));
                    std::mem::drop(guard);

                    $crate::tests::assert_vec_eq_unordered(
                        vec![(1, String::from("Value 1")), (3, String::from("Value 3"))],
                        locking.extract(map).into_entries_unordered().collect(),
                    );
                }

                async fn test_async<S>(locking: impl AsyncLocking<S, isize, String>)
                where
                    S: Borrow<$lockable_type<isize, String>> + Sync,
                {
                    let map = locking.new_lockable();
                    locking.lock(&map, 1).await.insert(String::from("Value 1"));

                    let mut evicted = vec![];
                    let mut guard = locking.lock_with_limit(&map, 3, 2, &mut evicted).await.expect("The key is locked");
                    assert_eq!(Vec::<isize>::new(), evicted);
                    assert_eq!(None, guard.value());
                    guard.insert(String::from("Value 3"));
                    std::mem::drop(guard);

                    $crate::tests::assert_vec_eq_unordered(
                        vec![(1, String::from("Value 1")), (3, String::from("Value 3"))],
                        locking.extract(map).into_entries_unordered().collect(),
                    );
                }

                $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
            }

            mod entries_get_evicted_in_the_order_they_were_inserted {
                // Each key gets locked once, with the limit, and gets a value. Once the map is at the limit, each new
                // key has to evict the entry that was inserted first. In an LRU cache, that is the least recently used one.

                use super::*;

                const LIMIT: isize = 4;
                const NUM_KEYS: isize = 20;

                fn test_sync<S>(locking: impl SyncLocking<S, isize, String>)
                where
                    S: Borrow<$lockable_type<isize, String>>,
                {
                    let map = locking.new_lockable();
                    let mut evicted = vec![];
                    for key in 0..NUM_KEYS {
                        assert_eq!(key.min(LIMIT) as usize, map.borrow().num_entries_or_locked());
                        let mut guard = locking.lock_with_limit(&map, key, LIMIT as usize, &mut evicted).expect("The key is locked");
                        guard.insert(format!("Value {key}"));
                    }
                    assert_eq!((0..NUM_KEYS - LIMIT).collect::<Vec<_>>(), evicted);

                    $crate::tests::assert_vec_eq_unordered(
                        (NUM_KEYS - LIMIT..NUM_KEYS).map(|key| (key, format!("Value {key}"))).collect(),
                        locking.extract(map).into_entries_unordered().collect(),
                    );
                }

                async fn test_async<S>(locking: impl AsyncLocking<S, isize, String>)
                where
                    S: Borrow<$lockable_type<isize, String>> + Sync,
                {
                    let map = locking.new_lockable();
                    let mut evicted = vec![];
                    for key in 0..NUM_KEYS {
                        assert_eq!(key.min(LIMIT) as usize, map.borrow().num_entries_or_locked());
                        let mut guard = locking.lock_with_limit(&map, key, LIMIT as usize, &mut evicted).await.expect("The key is locked");
                        guard.insert(format!("Value {key}"));
                    }
                    assert_eq!((0..NUM_KEYS - LIMIT).collect::<Vec<_>>(), evicted);

                    $crate::tests::assert_vec_eq_unordered(
                        (NUM_KEYS - LIMIT..NUM_KEYS).map(|key| (key, format!("Value {key}"))).collect(),
                        locking.extract(map).into_entries_unordered().collect(),
                    );
                }

                $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
            }

            mod locked_entries_in_front_of_the_entry_to_evict {
                // A locking call with a limit goes through the entries in the order in which they get evicted, and it
                // steps over the ones that are locked. It holds the map-wide mutex while it does that, and there can be
                // many locked entries in front of the first one that it can evict. It must not make a reference to each
                // of them, which costs an atomic increment and decrement of the entry's reference count.
                //
                // The tests count these references: The locking call must make as many of them as the same call
                // makes in a map that has only the entry that gets evicted.

                use super::*;

                const NUM_LOCKED: isize = 100;

                /// Sets up a map with `num_locked` locked entries that come first in the order in which entries get
                /// evicted, and one unlocked entry after them. Then it locks a new key with a limit that makes the call
                /// evict one entry, which has to be the unlocked one.
                /// Returns the number of references to entries that the locking call made.
                fn evict_the_entry_behind_the_locked_ones_sync<S>(locking: &impl SyncLocking<S, isize, String>, num_locked: isize) -> usize
                where
                    S: Borrow<$lockable_type<isize, String>>,
                {
                    let map = locking.new_lockable();
                    for key in 0..=num_locked {
                        locking.lock(&map, key).insert(format!("Value {key}"));
                    }
                    let keys_in_eviction_order = map.borrow().keys_with_entries_or_locked();
                    let unlocked_key = *keys_in_eviction_order.last().unwrap();
                    let guards: Vec<_> = keys_in_eviction_order[..num_locked as usize]
                        .iter()
                        .map(|key| locking.lock(&map, *key))
                        .collect();
                    // In an LRU cache, locking the other entries made them the most recently used ones.
                    // Using the entry that stays unlocked puts it behind them again.
                    std::mem::drop(locking.lock(&map, unlocked_key));
                    assert_eq!(Some(&unlocked_key), map.borrow().keys_with_entries_or_locked().last());
                    assert_eq!(num_locked as usize + 1, map.borrow().num_entries_or_locked());

                    let mut evicted = vec![];
                    let replicas_before = $crate::utils::primary_arc::num_replicas_made_on_this_thread();
                    let guard = locking.lock_with_limit(&map, num_locked + 1, num_locked as usize + 1, &mut evicted).expect("The key is locked");
                    let replicas_made = $crate::utils::primary_arc::num_replicas_made_on_this_thread() - replicas_before;
                    assert_eq!(vec![unlocked_key], evicted);
                    std::mem::drop(guard);
                    std::mem::drop(guards);

                    $crate::tests::assert_vec_eq_unordered(
                        (0..=num_locked).filter(|key| *key != unlocked_key).map(|key| (key, format!("Value {key}"))).collect(),
                        locking.extract(map).into_entries_unordered().collect(),
                    );
                    replicas_made
                }

                /// See [evict_the_entry_behind_the_locked_ones_sync]
                async fn evict_the_entry_behind_the_locked_ones_async<S>(locking: &impl AsyncLocking<S, isize, String>, num_locked: isize) -> usize
                where
                    S: Borrow<$lockable_type<isize, String>> + Sync,
                {
                    let map = locking.new_lockable();
                    for key in 0..=num_locked {
                        locking.lock(&map, key).await.insert(format!("Value {key}"));
                    }
                    let keys_in_eviction_order = map.borrow().keys_with_entries_or_locked();
                    let unlocked_key = *keys_in_eviction_order.last().unwrap();
                    let mut guards = vec![];
                    for key in &keys_in_eviction_order[..num_locked as usize] {
                        guards.push(locking.lock(&map, *key).await);
                    }
                    // In an LRU cache, locking the other entries made them the most recently used ones.
                    // Using the entry that stays unlocked puts it behind them again.
                    std::mem::drop(locking.lock(&map, unlocked_key).await);
                    assert_eq!(Some(&unlocked_key), map.borrow().keys_with_entries_or_locked().last());
                    assert_eq!(num_locked as usize + 1, map.borrow().num_entries_or_locked());

                    let mut evicted = vec![];
                    let replicas_before = $crate::utils::primary_arc::num_replicas_made_on_this_thread();
                    let guard = locking.lock_with_limit(&map, num_locked + 1, num_locked as usize + 1, &mut evicted).await.expect("The key is locked");
                    let replicas_made = $crate::utils::primary_arc::num_replicas_made_on_this_thread() - replicas_before;
                    assert_eq!(vec![unlocked_key], evicted);
                    std::mem::drop(guard);
                    std::mem::drop(guards);

                    $crate::tests::assert_vec_eq_unordered(
                        (0..=num_locked).filter(|key| *key != unlocked_key).map(|key| (key, format!("Value {key}"))).collect(),
                        locking.extract(map).into_entries_unordered().collect(),
                    );
                    replicas_made
                }

                fn test_sync<S>(locking: impl SyncLocking<S, isize, String>)
                where
                    S: Borrow<$lockable_type<isize, String>>,
                {
                    let replicas_made_without_locked_entries = evict_the_entry_behind_the_locked_ones_sync(&locking, 0);
                    let replicas_made_with_locked_entries = evict_the_entry_behind_the_locked_ones_sync(&locking, NUM_LOCKED);
                    assert_eq!(
                        replicas_made_without_locked_entries,
                        replicas_made_with_locked_entries,
                        "The locking call made references to the {NUM_LOCKED} locked entries that it stepped over",
                    );
                }

                async fn test_async<S>(locking: impl AsyncLocking<S, isize, String>)
                where
                    S: Borrow<$lockable_type<isize, String>> + Sync,
                {
                    let replicas_made_without_locked_entries = evict_the_entry_behind_the_locked_ones_async(&locking, 0).await;
                    let replicas_made_with_locked_entries = evict_the_entry_behind_the_locked_ones_async(&locking, NUM_LOCKED).await;
                    assert_eq!(
                        replicas_made_without_locked_entries,
                        replicas_made_with_locked_entries,
                        "The locking call made references to the {NUM_LOCKED} locked entries that it stepped over",
                    );
                }

                $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
            }

            mod unlocked_entry_that_a_lock_request_has_a_reference_to {
                // A lock request that has looked an entry up but hasn't locked it yet has a reference to it.
                // That entry isn't locked, so it can get evicted. A LockableHashMap only does that if the entries
                // that nobody has a reference to aren't enough.
                // The tests get there with `LockableMapImpl::hold_entry_without_locking_it`.

                use super::*;

                fn test_sync<S>(locking: impl SyncLocking<S, isize, String>)
                where
                    S: Borrow<$lockable_type<isize, String>>,
                {
                    let map = locking.new_lockable();
                    locking.lock(&map, 1).insert(String::from("Value 1"));
                    locking.lock(&map, 2).insert(String::from("Value 2"));
                    let guard_2 = locking.lock(&map, 2);
                    // Somebody has a reference to entry 1 but hasn't locked it
                    let reference_to_entry_1 = $crate::lockable_map_impl::LockableMapImpl::hold_entry_without_locking_it(&map.borrow().map_impl, &1).unwrap();
                    assert_eq!(2, map.borrow().num_entries_or_locked());

                    // Entry 2 is locked, so entry 1 is the only one that can get evicted.
                    let mut evicted = vec![];
                    let guard_3 = locking.lock_with_limit(&map, 3, 2, &mut evicted).expect("The key is locked");
                    assert_eq!(vec![1], evicted);
                    std::mem::drop(guard_3);
                    std::mem::drop(reference_to_entry_1);
                    std::mem::drop(guard_2);

                    $crate::tests::assert_vec_eq_unordered(
                        vec![(2, String::from("Value 2"))],
                        locking.extract(map).into_entries_unordered().collect(),
                    );
                }

                async fn test_async<S>(locking: impl AsyncLocking<S, isize, String>)
                where
                    S: Borrow<$lockable_type<isize, String>> + Sync,
                {
                    let map = locking.new_lockable();
                    locking.lock(&map, 1).await.insert(String::from("Value 1"));
                    locking.lock(&map, 2).await.insert(String::from("Value 2"));
                    let guard_2 = locking.lock(&map, 2).await;
                    // Somebody has a reference to entry 1 but hasn't locked it
                    let reference_to_entry_1 = $crate::lockable_map_impl::LockableMapImpl::hold_entry_without_locking_it(&map.borrow().map_impl, &1).unwrap();
                    assert_eq!(2, map.borrow().num_entries_or_locked());

                    // Entry 2 is locked, so entry 1 is the only one that can get evicted.
                    let mut evicted = vec![];
                    let guard_3 = locking.lock_with_limit(&map, 3, 2, &mut evicted).await.expect("The key is locked");
                    assert_eq!(vec![1], evicted);
                    std::mem::drop(guard_3);
                    std::mem::drop(reference_to_entry_1);
                    std::mem::drop(guard_2);

                    $crate::tests::assert_vec_eq_unordered(
                        vec![(2, String::from("Value 2"))],
                        locking.extract(map).into_entries_unordered().collect(),
                    );
                }

                $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
            }

            mod unlocked_entry_without_value_in_front_of_the_entry_to_evict {
                // An entry that has no value and isn't locked is in the map while a lock request has a reference to
                // it. It doesn't count as an entry that can get evicted, so it gets skipped.

                use super::*;

                fn test_sync<S>(locking: impl SyncLocking<S, isize, String>)
                where
                    S: Borrow<$lockable_type<isize, String>>,
                {
                    let map = locking.new_lockable();
                    locking.lock(&map, 1).insert(String::from("Value 1"));
                    locking.lock(&map, 2).insert(String::from("Value 2"));
                    let keys_in_eviction_order = map.borrow().keys_with_entries_or_locked();
                    let (first_key, second_key) = (keys_in_eviction_order[0], keys_in_eviction_order[1]);
                    // Somebody has a reference to the first entry but hasn't locked it
                    let reference_to_first_entry = $crate::lockable_map_impl::LockableMapImpl::hold_entry_without_locking_it(&map.borrow().map_impl, &first_key).unwrap();
                    // The first entry loses its value. It still has to stay in the map for as long as somebody has a reference to it.
                    locking.lock(&map, first_key).remove();
                    // In an LRU cache, that made the first entry the most recently used one. Using the second entry puts it behind it again.
                    std::mem::drop(locking.lock(&map, second_key));
                    assert_eq!(vec![first_key, second_key], map.borrow().keys_with_entries_or_locked());

                    let mut evicted = vec![];
                    let guard_3 = locking.lock_with_limit(&map, 3, 2, &mut evicted).expect("The key is locked");
                    assert_eq!(vec![second_key], evicted);
                    std::mem::drop(guard_3);
                    std::mem::drop(reference_to_first_entry);

                    $crate::tests::assert_vec_eq_unordered(
                        vec![],
                        locking.extract(map).into_entries_unordered().collect(),
                    );
                }

                async fn test_async<S>(locking: impl AsyncLocking<S, isize, String>)
                where
                    S: Borrow<$lockable_type<isize, String>> + Sync,
                {
                    let map = locking.new_lockable();
                    locking.lock(&map, 1).await.insert(String::from("Value 1"));
                    locking.lock(&map, 2).await.insert(String::from("Value 2"));
                    let keys_in_eviction_order = map.borrow().keys_with_entries_or_locked();
                    let (first_key, second_key) = (keys_in_eviction_order[0], keys_in_eviction_order[1]);
                    // Somebody has a reference to the first entry but hasn't locked it
                    let reference_to_first_entry = $crate::lockable_map_impl::LockableMapImpl::hold_entry_without_locking_it(&map.borrow().map_impl, &first_key).unwrap();
                    // The first entry loses its value. It still has to stay in the map for as long as somebody has a reference to it.
                    locking.lock(&map, first_key).await.remove();
                    // In an LRU cache, that made the first entry the most recently used one. Using the second entry puts it behind it again.
                    std::mem::drop(locking.lock(&map, second_key).await);
                    assert_eq!(vec![first_key, second_key], map.borrow().keys_with_entries_or_locked());

                    let mut evicted = vec![];
                    let guard_3 = locking.lock_with_limit(&map, 3, 2, &mut evicted).await.expect("The key is locked");
                    assert_eq!(vec![second_key], evicted);
                    std::mem::drop(guard_3);
                    std::mem::drop(reference_to_first_entry);

                    $crate::tests::assert_vec_eq_unordered(
                        vec![],
                        locking.extract(map).into_entries_unordered().collect(),
                    );
                }

                $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
            }
        }

        mod keys_with_entries_or_locked {
            use super::*;

            fn test_sync<S>(locking: impl SyncLocking<S, isize, String>)
            where
                S: Borrow<$lockable_type<isize, String>>,
            {
                let pool = locking.new_lockable();
                assert_eq!(Vec::<isize>::new(), pool.borrow().keys_with_entries_or_locked());

                // Locking lists key, unlocking unlists key
                let guard = locking.lock(&pool, 4);
                assert_eq!(vec![4], pool.borrow().keys_with_entries_or_locked());
                std::mem::drop(guard);
                assert_eq!(Vec::<isize>::new(), pool.borrow().keys_with_entries_or_locked());

                // If entry is inserted, it remains listed after unlocking
                let mut guard = locking.lock(&pool, 4);
                guard.insert(String::from("Value"));
                assert_eq!(vec![4], pool.borrow().keys_with_entries_or_locked());
                std::mem::drop(guard);
                assert_eq!(vec![4], pool.borrow().keys_with_entries_or_locked());

                // If entry is removed, it is not listed anymore after unlocking
                let mut guard = locking.lock(&pool, 4);
                guard.remove();
                assert_eq!(vec![4], pool.borrow().keys_with_entries_or_locked());
                std::mem::drop(guard);
                assert_eq!(Vec::<isize>::new(), pool.borrow().keys_with_entries_or_locked());

                // Add multiple keys
                locking.lock(&pool, 4).insert(String::from("Content"));
                locking.lock(&pool, 5).insert(String::from("Content"));
                locking.lock(&pool, 6).insert(String::from("Content"));
                let mut keys = pool.borrow().keys_with_entries_or_locked();
                keys.sort();
                assert_eq!(vec![4, 5, 6], keys);
            }

            async fn test_async<S>(locking: impl AsyncLocking<S, isize, String>)
            where
                S: Borrow<$lockable_type<isize, String>> + Sync,
            {
                let pool = locking.new_lockable();
                assert_eq!(Vec::<isize>::new(), pool.borrow().keys_with_entries_or_locked());

                // Locking lists key, unlocking unlists key
                let guard = locking.lock(&pool, 4).await;
                assert_eq!(vec![4], pool.borrow().keys_with_entries_or_locked());
                std::mem::drop(guard);
                assert_eq!(Vec::<isize>::new(), pool.borrow().keys_with_entries_or_locked());

                // If entry is inserted, it remains listed after unlocking
                let mut guard = locking.lock(&pool, 4).await;
                guard.insert(String::from("Value"));
                assert_eq!(vec![4], pool.borrow().keys_with_entries_or_locked());
                std::mem::drop(guard);
                assert_eq!(vec![4], pool.borrow().keys_with_entries_or_locked());

                // If entry is removed, it is not listed anymore after unlocking
                let mut guard = locking.lock(&pool, 4).await;
                guard.remove();
                assert_eq!(vec![4], pool.borrow().keys_with_entries_or_locked());
                std::mem::drop(guard);
                assert_eq!(Vec::<isize>::new(), pool.borrow().keys_with_entries_or_locked());

                // Add multiple keys
                locking.lock(&pool, 4).await.insert(String::from("Content"));
                locking.lock(&pool, 5).await.insert(String::from("Content"));
                locking.lock(&pool, 6).await.insert(String::from("Content"));
                let mut keys = pool.borrow().keys_with_entries_or_locked();
                keys.sort();
                assert_eq!(vec![4, 5, 6], keys);
            }

            $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
        }

        mod into_entries_unordered {
            use super::*;

            mod map_with_0_entries {
                use super::*;

                fn test_sync<S>(locking: impl SyncLocking<S, isize, String>)
                where
                    S: Borrow<$lockable_type<isize, String>>,
                {
                    let pool = locking.new_lockable();
                    let iter = locking.extract(pool).into_entries_unordered().collect::<Vec<(isize, String)>>();
                    assert_eq!(Vec::<(isize, String)>::new(), iter);
                }

                async fn test_async<S>(locking: impl AsyncLocking<S, isize, String>)
                where
                    S: Borrow<$lockable_type<isize, String>> + Sync,
                {
                    let pool = locking.new_lockable();
                    let iter = locking.extract(pool).into_entries_unordered().collect::<Vec<(isize, String)>>();
                    assert_eq!(Vec::<(isize, String)>::new(), iter);
                }

                $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
            }

            mod map_with_1_entry {
                use super::*;

                fn test_sync<S>(locking: impl SyncLocking<S, isize, String>)
                where
                    S: Borrow<$lockable_type<isize, String>>,
                {
                    let pool = locking.new_lockable();
                    locking.lock(&pool, 4).insert(String::from("Value"));
                    let iter = locking.extract(pool).into_entries_unordered().collect::<Vec<(isize, String)>>();
                    $crate::tests::assert_vec_eq_unordered(vec![(4, String::from("Value"))], iter);
                }

                async fn test_async<S>(locking: impl AsyncLocking<S, isize, String>)
                where
                    S: Borrow<$lockable_type<isize, String>> + Sync,
                {
                    let pool = locking.new_lockable();
                    locking.lock(&pool, 4).await.insert(String::from("Value"));
                    let iter = locking.extract(pool).into_entries_unordered().collect::<Vec<(isize, String)>>();
                    $crate::tests::assert_vec_eq_unordered(vec![(4, String::from("Value"))], iter);
                }

                $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
            }

            mod map_with_multiple_entries {
                use super::*;

                fn test_sync<S>(locking: impl SyncLocking<S, isize, String>)
                where
                    S: Borrow<$lockable_type<isize, String>>,
                {
                    let pool = locking.new_lockable();
                    locking.lock(&pool, 4).insert(String::from("Value 4"));
                    locking.lock(&pool, 5).insert(String::from("Value 5"));
                    locking.lock(&pool, 3).insert(String::from("Value 3"));
                    let iter = locking.extract(pool).into_entries_unordered().collect::<Vec<(isize, String)>>();
                    $crate::tests::assert_vec_eq_unordered(vec![
                        (3, String::from("Value 3")),
                        (4, String::from("Value 4")),
                        (5, String::from("Value 5")),
                    ], iter);
                }

                async fn test_async<S>(locking: impl AsyncLocking<S, isize, String>)
                where
                    S: Borrow<$lockable_type<isize, String>> + Sync,
                {
                    let pool = locking.new_lockable();
                    locking.lock(&pool, 4).await.insert(String::from("Value 4"));
                    locking.lock(&pool, 5).await.insert(String::from("Value 5"));
                    locking.lock(&pool, 3).await.insert(String::from("Value 3"));
                    let iter = locking.extract(pool).into_entries_unordered().collect::<Vec<(isize, String)>>();
                    $crate::tests::assert_vec_eq_unordered(vec![
                        (3, String::from("Value 3")),
                        (4, String::from("Value 4")),
                        (5, String::from("Value 5")),
                    ], iter);
                }

                $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
            }

            mod after_a_leak {
                // A guard can get leaked, e.g. with `std::mem::forget`, and so can a future or stream that is waiting to lock an entry.
                // Their destructors never run, so they never give up their reference to the entry, and a leaked guard never unlocks it.
                // `into_entries_unordered` can't return such an entry. It panics when it gets to it, and the message has to say why.

                use super::*;

                #[test]
                #[should_panic(
                    expected = "into_entries_unordered can't return an entry of the map because a guard for it was leaked (e.g. with std::mem::forget) and still has it locked, or because a future or stream that was waiting to lock it was leaked"
                )]
                fn guard_of_an_entry_with_value() {
                    let map = $lockable_type::<isize, String>::new();
                    let mut guard = map.blocking_lock(4, SyncLimit::no_limit()).unwrap();
                    guard.insert(String::from("Value"));
                    std::mem::forget(guard);

                    // The entry is still in the map, and the leaked guard still has it locked
                    assert_eq!(vec![4], map.keys_with_entries_or_locked());
                    assert!(map.try_lock(4, SyncLimit::no_limit()).unwrap().is_none(), "The entry isn't locked anymore");

                    let _ = map.into_entries_unordered().count();
                }

                #[test]
                #[should_panic(
                    expected = "into_entries_unordered can't return an entry of the map because a guard for it was leaked (e.g. with std::mem::forget) and still has it locked, or because a future or stream that was waiting to lock it was leaked"
                )]
                fn guard_of_an_entry_without_value() {
                    let map = $lockable_type::<isize, String>::new();
                    let guard = map.blocking_lock(4, SyncLimit::no_limit()).unwrap();
                    assert!(guard.value().is_none());
                    std::mem::forget(guard);

                    // The entry is still in the map although it doesn't have a value, and the leaked guard still has it locked
                    assert_eq!(vec![4], map.keys_with_entries_or_locked());
                    assert!(map.try_lock(4, SyncLimit::no_limit()).unwrap().is_none(), "The entry isn't locked anymore");

                    let _ = map.into_entries_unordered().count();
                }

                #[tokio::test]
                #[should_panic(
                    expected = "into_entries_unordered can't return an entry of the map because a guard for it was leaked (e.g. with std::mem::forget) and still has it locked, or because a future or stream that was waiting to lock it was leaked"
                )]
                async fn async_lock_future_that_was_waiting_for_the_lock() {
                    let map = $lockable_type::<isize, String>::new();
                    let guard = map.async_lock(4, AsyncLimit::no_limit()).await.unwrap();

                    // Somebody else starts waiting for the same key, and that future gets leaked
                    let mut waiter = Box::pin(map.async_lock(4, AsyncLimit::no_limit()));
                    assert!(futures::poll!(waiter.as_mut()).is_pending());
                    std::mem::forget(waiter);

                    // The key gets unlocked without having gotten a value. Its entry stays in the map because the leaked
                    // future still has a reference to it.
                    std::mem::drop(guard);
                    assert_eq!(vec![4], map.keys_with_entries_or_locked());

                    let _ = map.into_entries_unordered().count();
                }

                #[tokio::test]
                #[should_panic(
                    expected = "into_entries_unordered can't return an entry of the map because a guard for it was leaked (e.g. with std::mem::forget) and still has it locked, or because a future or stream that was waiting to lock it was leaked"
                )]
                async fn lock_all_entries_stream_that_was_waiting_for_a_lock() {
                    let map = $lockable_type::<isize, String>::new();
                    let guard = map.async_lock(4, AsyncLimit::no_limit()).await.unwrap();

                    // A stream starts waiting for the key, and the stream gets leaked
                    let mut stream = map.lock_all_entries().await;
                    assert!(futures::poll!(stream.next()).is_pending());
                    std::mem::forget(stream);

                    // The key gets unlocked without having gotten a value. Its entry stays in the map because the leaked
                    // stream still has a reference to it.
                    std::mem::drop(guard);
                    assert_eq!(vec![4], map.keys_with_entries_or_locked());

                    let _ = map.into_entries_unordered().count();
                }

                #[test]
                fn owned_guard_keeps_the_map_in_its_arc() {
                    // An owned guard has a reference to the Arc of the map. After one got leaked, the map can't be
                    // taken out of its Arc anymore, so `into_entries_unordered` can't be called and can't panic for it.
                    let map = Arc::new($lockable_type::<isize, String>::new());
                    let mut guard = map.blocking_lock_owned(4, SyncLimit::no_limit()).unwrap();
                    guard.insert(String::from("Value"));
                    std::mem::forget(guard);

                    // The leaked guard still has the entry locked
                    assert!(map.try_lock(4, SyncLimit::no_limit()).unwrap().is_none(), "The entry isn't locked anymore");

                    assert!(Arc::into_inner(map).is_none(), "The map could be taken out of its Arc");
                }
            }
        }

        mod lock_all_entries {
            use super::*;

            mod when_all_are_unlocked {
                use super::*;

                mod map_with_0_entries {
                    use super::*;

                    fn test_sync<S>(locking: impl SyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>>,
                    {
                        let pool = locking.new_lockable();
                        let guards: Vec<(isize, Option<String>)> =
                            futures::executor::block_on(
                                futures::executor::block_on(pool.borrow().lock_all_entries())
                                    .map(|guard| (*guard.key(), guard.value().cloned()))
                                    .collect()
                            );
                        $crate::tests::assert_vec_eq_unordered(Vec::<(isize, Option<String>)>::new(), guards);
                    }

                    async fn test_async<S>(locking: impl AsyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>> + Sync,
                    {
                        let pool = locking.new_lockable();
                        let guards: Vec<(isize, Option<String>)> =
                            pool.borrow().lock_all_entries()
                                .await
                                .map(|guard| (*guard.key(), guard.value().cloned()))
                                .collect()
                                .await;
                        $crate::tests::assert_vec_eq_unordered(Vec::<(isize, Option<String>)>::new(), guards);
                    }

                    $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
                }

                mod map_with_1_entry {
                    use super::*;

                    fn test_sync<S>(locking: impl SyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>>,
                    {
                        let pool = locking.new_lockable();
                        locking.lock(&pool, 4).insert(String::from("Value"));

                        let guards: Vec<(isize, Option<String>)> =
                            futures::executor::block_on(
                                futures::executor::block_on(pool.borrow().lock_all_entries())
                                    .map(|guard| (*guard.key(), guard.value().cloned()))
                                    .collect()
                            );
                        $crate::tests::assert_vec_eq_unordered(vec![(4, Some(String::from("Value")))], guards);
                    }

                    async fn test_async<S>(locking: impl AsyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>> + Sync,
                    {
                        let pool = locking.new_lockable();
                        locking.lock(&pool, 4).await.insert(String::from("Value"));

                        let guards: Vec<(isize, Option<String>)> =
                            pool.borrow()
                                .lock_all_entries()
                                .await
                                .map(|guard| (*guard.key(), guard.value().cloned()))
                                .collect()
                                .await;
                        $crate::tests::assert_vec_eq_unordered(vec![(4, Some(String::from("Value")))], guards);
                    }

                    $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
                }

                mod map_with_multiple_entries {
                    use super::*;

                    fn test_sync<S>(locking: impl SyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>>,
                    {
                        let pool = locking.new_lockable();
                        locking.lock(&pool, 4).insert(String::from("Value 4"));
                        locking.lock(&pool, 5).insert(String::from("Value 5"));
                        locking.lock(&pool, 3).insert(String::from("Value 3"));

                        let guards: Vec<(isize, Option<String>)> =
                            futures::executor::block_on(
                                futures::executor::block_on(pool.borrow().lock_all_entries())
                                    .map(|guard| (*guard.key(), guard.value().cloned()))
                                    .collect()
                            );
                        $crate::tests::assert_vec_eq_unordered(vec![
                            (3, Some(String::from("Value 3"))),
                            (4, Some(String::from("Value 4"))),
                            (5, Some(String::from("Value 5"))),
                        ], guards);
                    }

                    async fn test_async<S>(locking: impl AsyncLocking<S, isize, String>)
                    where
                        S: Borrow<$lockable_type<isize, String>> + Sync,
                    {
                        let pool = locking.new_lockable();
                        locking.lock(&pool, 4).await.insert(String::from("Value 4"));
                        locking.lock(&pool, 5).await.insert(String::from("Value 5"));
                        locking.lock(&pool, 3).await.insert(String::from("Value 3"));

                        let guards: Vec<(isize, Option<String>)> =
                            pool.borrow().lock_all_entries()
                                .await
                                .map(|guard| (*guard.key(), guard.value().cloned()))
                                .collect()
                                .await;
                        $crate::tests::assert_vec_eq_unordered(vec![
                            (3, Some(String::from("Value 3"))),
                            (4, Some(String::from("Value 4"))),
                            (5, Some(String::from("Value 5"))),
                        ], guards);
                    }

                    $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
                }
            }

            mod when_some_are_locked {
                use super::*;

                mod map_with_1_entry {
                    use super::*;

                    fn test_sync<S>(locking: impl SyncLocking<S, isize, String> + Sync + 'static)
                    where
                        S: Borrow<$lockable_type<isize, String>> + Send + Sync + 'static,
                    {
                        let pool = Arc::new(locking.new_lockable());
                        locking.lock(&pool, 4).insert(String::from("Value"));

                        let child = LockingThread::launch_thread_sync_lock(&locking, &pool, 4);
                        child.wait_for_lock();

                        let mut guards_stream =
                            futures::executor::block_on(pool.deref().borrow().lock_all_entries())
                                .map(|guard| (*guard.key(), guard.value().cloned()));

                        // Check that the stream doesn't produce any value while the entry is locked
                        thread::sleep(Duration::from_millis(1000));
                        assert_eq!(None, guards_stream.next_if_ready());

                        // Unlock the entry
                        child.release_and_wait();

                        // Check the stream now produces the entry
                        assert_eq!(Some((4, Some(String::from("Value")))), guards_stream.next_if_ready());

                        // Assert there are no other entries
                        assert_eq!(None, futures::executor::block_on(guards_stream.next()));
                    }

                    async fn test_async<S>(locking: impl AsyncLocking<S, isize, String> + Sync + 'static)
                    where
                        S: Borrow<$lockable_type<isize, String>> + Send + Sync + 'static,
                    {
                        let pool = Arc::new(locking.new_lockable());
                        locking.lock(&pool, 4).await.insert(String::from("Value"));

                        let child = LockingThread::launch_thread_async_lock(&locking, &pool, 4).await;
                        child.wait_for_lock_async().await;

                        let mut guards_stream =
                            pool.deref().borrow().lock_all_entries()
                                .await
                                .map(|guard| (*guard.key(), guard.value().cloned()));

                        // Check that the stream doesn't produce any value while the entry is locked
                        thread::sleep(Duration::from_millis(1000));
                        assert_eq!(None, guards_stream.next_if_ready());

                        // Unlock the entry
                        child.release_and_wait();

                        // Check the stream now produces the entry
                        assert_eq!(Some((4, Some(String::from("Value")))), guards_stream.next_if_ready());

                        // Assert there are no other entries
                        assert_eq!(None, guards_stream.next().await);
                    }

                    $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
                }

                mod map_with_two_entries_all_are_locked {
                    use super::*;

                    fn test_sync<S>(locking: impl SyncLocking<S, isize, String> + Sync + 'static)
                    where
                        S: Borrow<$lockable_type<isize, String>> + Send + Sync + 'static,
                    {
                        let pool = Arc::new(locking.new_lockable());
                        locking.lock(&pool, 4).insert(String::from("Value 4"));
                        locking.lock(&pool, 5).insert(String::from("Value 5"));

                        let child1 = LockingThread::launch_thread_sync_lock(&locking, &pool, 4);
                        let child2 = LockingThread::launch_thread_sync_lock(&locking, &pool, 5);

                        child1.wait_for_lock();
                        child2.wait_for_lock();

                        let mut guards_stream =
                            futures::executor::block_on(pool.deref().borrow().lock_all_entries())
                                .map(|guard| (*guard.key(), guard.value().cloned()));

                        // Check that the stream doesn't produce any value while the entry is locked
                        thread::sleep(Duration::from_millis(1000));
                        assert_eq!(None, guards_stream.next_if_ready());

                        // Unlock one entry
                        child1.release_and_wait();
                        assert_eq!(Some((4, Some(String::from("Value 4")))), guards_stream.next_if_ready());
                        thread::sleep(Duration::from_millis(1000));
                        assert_eq!(None, guards_stream.next_if_ready());

                        // Unlock the other entry
                        child2.release_and_wait();
                        assert_eq!(Some((5, Some(String::from("Value 5")))), guards_stream.next_if_ready());

                        // Assert there are no other entries
                        assert_eq!(None, futures::executor::block_on(guards_stream.next()));
                    }

                    async fn test_async<S>(locking: impl AsyncLocking<S, isize, String> + Sync + 'static)
                    where
                        S: Borrow<$lockable_type<isize, String>> + Send + Sync + 'static,
                    {
                        let pool = Arc::new(locking.new_lockable());
                        locking.lock(&pool, 4).await.insert(String::from("Value 4"));
                        locking.lock(&pool, 5).await.insert(String::from("Value 5"));

                        let child1 = LockingThread::launch_thread_async_lock(&locking, &pool, 4).await;
                        let child2 = LockingThread::launch_thread_async_lock(&locking, &pool, 5).await;

                        child1.wait_for_lock_async().await;
                        child2.wait_for_lock_async().await;

                        let mut guards_stream =
                            pool.deref().borrow().lock_all_entries()
                                .await
                                .map(|guard| (*guard.key(), guard.value().cloned()));

                        // Check that the stream doesn't produce any value while the entry is locked
                        thread::sleep(Duration::from_millis(1000));
                        assert_eq!(None, guards_stream.next_if_ready());

                        // Unlock one entry
                        child1.release_and_wait();
                        assert_eq!(Some((4, Some(String::from("Value 4")))), guards_stream.next_if_ready());
                        thread::sleep(Duration::from_millis(1000));
                        assert_eq!(None, guards_stream.next_if_ready());

                        // Unlock the other entry
                        child2.release_and_wait();
                        assert_eq!(Some((5, Some(String::from("Value 5")))), guards_stream.next_if_ready());

                        // Assert there are no other entries
                        assert_eq!(None, guards_stream.next().await);
                    }

                    $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
                }

                mod map_with_two_entries_some_are_locked {
                    use super::*;

                    fn test_sync<S>(locking: impl SyncLocking<S, isize, String> + Sync + 'static)
                    where
                        S: Borrow<$lockable_type<isize, String>> + Send + Sync + 'static,
                    {
                        let pool = Arc::new(locking.new_lockable());
                        locking.lock(&pool, 3).insert(String::from("Value 3"));
                        locking.lock(&pool, 4).insert(String::from("Value 4"));
                        locking.lock(&pool, 5).insert(String::from("Value 5"));
                        locking.lock(&pool, 6).insert(String::from("Value 6"));

                        let child1 = LockingThread::launch_thread_sync_lock(&locking, &pool, 4);
                        let child2 = LockingThread::launch_thread_sync_lock(&locking, &pool, 5);

                        child1.wait_for_lock();
                        child2.wait_for_lock();

                        let mut guards_stream =
                            futures::executor::block_on(pool.deref().borrow().lock_all_entries())
                                .map(|guard| (*guard.key(), guard.value().cloned()));

                        // Check that the stream produces the unlocked values while some other entries are locked
                        let values = vec![
                            futures::executor::block_on(guards_stream.next()),
                            futures::executor::block_on(guards_stream.next()),
                        ];
                        $crate::tests::assert_vec_eq_unordered(
                            vec![
                                Some((3, Some(String::from("Value 3")))),
                                Some((6, Some(String::from("Value 6")))),
                            ],
                            values,
                        );

                        // Check that even if we wait, it doesn't get any other values
                        thread::sleep(Duration::from_millis(1000));
                        assert_eq!(None, guards_stream.next_if_ready());

                        // Unlock one entry
                        child1.release_and_wait();
                        assert_eq!(Some((4, Some(String::from("Value 4")))), guards_stream.next_if_ready());
                        thread::sleep(Duration::from_millis(1000));
                        assert_eq!(None, guards_stream.next_if_ready());

                        // Unlock the other entry
                        child2.release_and_wait();
                        assert_eq!(Some((5, Some(String::from("Value 5")))), guards_stream.next_if_ready());

                        // Assert there are no other entries
                        assert_eq!(None, futures::executor::block_on(guards_stream.next()));
                    }

                    async fn test_async<S>(locking: impl AsyncLocking<S, isize, String> + Sync + 'static)
                    where
                        S: Borrow<$lockable_type<isize, String>> + Send + Sync + 'static,
                    {
                        let pool = Arc::new(locking.new_lockable());
                        locking.lock(&pool, 3).await.insert(String::from("Value 3"));
                        locking.lock(&pool, 4).await.insert(String::from("Value 4"));
                        locking.lock(&pool, 5).await.insert(String::from("Value 5"));
                        locking.lock(&pool, 6).await.insert(String::from("Value 6"));

                        let child1 = LockingThread::launch_thread_async_lock(&locking, &pool, 4).await;
                        let child2 = LockingThread::launch_thread_async_lock(&locking, &pool, 5).await;

                        child1.wait_for_lock();
                        child2.wait_for_lock();

                        let mut guards_stream =
                            pool.deref().borrow().lock_all_entries()
                                .await
                                .map(|guard| (*guard.key(), guard.value().cloned()));

                        // Check that the stream produces the unlocked values while some other entries are locked
                        let values = vec![
                            guards_stream.next().await,
                            guards_stream.next().await,
                        ];
                        $crate::tests::assert_vec_eq_unordered(
                            vec![
                                Some((3, Some(String::from("Value 3")))),
                                Some((6, Some(String::from("Value 6")))),
                            ],
                            values,
                        );

                        // Check that even if we wait, it doesn't get any other values
                        thread::sleep(Duration::from_millis(1000));
                        assert_eq!(None, guards_stream.next_if_ready());

                        // Unlock one entry
                        child1.release_and_wait();
                        assert_eq!(Some((4, Some(String::from("Value 4")))), guards_stream.next_if_ready());
                        thread::sleep(Duration::from_millis(1000));
                        assert_eq!(None, guards_stream.next_if_ready());

                        // Unlock the other entry
                        child2.release_and_wait();
                        assert_eq!(Some((5, Some(String::from("Value 5")))), guards_stream.next_if_ready());

                        // Assert there are no other entries
                        assert_eq!(None, guards_stream.next().await);
                    }

                    $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
                }
            }

            mod locked_entry_existence {
                use super::*;

                mod given_preexisting_when_not_deleted_while_locked_then_is_returned {
                    use super::*;

                    fn test_sync<S>(locking: impl SyncLocking<S, isize, String> + Sync + 'static)
                    where
                        S: Borrow<$lockable_type<isize, String>> + Send + Sync + 'static,
                    {
                        let pool = Arc::new(locking.new_lockable());
                        locking.lock(&pool, 4).insert(String::from("Value 4"));

                        let child = LockingThread::launch_thread_sync_lock(&locking, &pool, 4);

                        child.wait_for_lock();

                        let mut guards_stream =
                            futures::executor::block_on(pool.deref().borrow().lock_all_entries())
                                .map(|guard| (*guard.key(), guard.value().cloned()));

                        // Check that even if we wait, we don't get the value
                        thread::sleep(Duration::from_millis(1000));
                        assert_eq!(None, guards_stream.next_if_ready());

                        // But we get it after releasing the lock
                        child.release_and_wait();
                        assert_eq!(Some((4, Some(String::from("Value 4")))), guards_stream.next_if_ready());

                        // Assert there are no other entries
                        assert_eq!(None, futures::executor::block_on(guards_stream.next()));
                    }

                    async fn test_async<S>(locking: impl AsyncLocking<S, isize, String> + Sync + 'static)
                    where
                        S: Borrow<$lockable_type<isize, String>> + Send + Sync + 'static,
                    {
                        let pool = Arc::new(locking.new_lockable());
                        locking.lock(&pool, 4).await.insert(String::from("Value 4"));

                        let child = LockingThread::launch_thread_async_lock(&locking, &pool, 4).await;

                        child.wait_for_lock();

                        let mut guards_stream =
                            pool.deref().borrow().lock_all_entries()
                                .await
                                .map(|guard| (*guard.key(), guard.value().cloned()));

                        // Check that even if we wait, we don't get the value
                        tokio::time::sleep(Duration::from_millis(1000)).await;
                        assert_eq!(None, guards_stream.next_if_ready());

                        // But we get it after releasing the lock
                        child.release_and_wait();
                        assert_eq!(Some((4, Some(String::from("Value 4")))), guards_stream.next_if_ready());

                        // Assert there are no other entries
                        assert_eq!(None, guards_stream.next().await);
                    }

                    $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
                }

                mod given_preexisting_when_deleted_while_locked_then_is_not_returned {
                    use super::*;

                    fn test_sync<S>(locking: impl SyncLocking<S, isize, String> + Sync + 'static)
                    where
                        S: Borrow<$lockable_type<isize, String>> + Send + Sync + 'static,
                    {
                        let pool = Arc::new(locking.new_lockable());
                        locking.lock(&pool, 4).insert(String::from("Value 4"));

                        let child = LockingThread::launch_thread_sync_lock_with_callback(&locking, &pool, 4, |guard| {
                            guard.remove();
                        });

                        child.wait_for_lock();

                        let mut guards_stream =
                            futures::executor::block_on(pool.deref().borrow().lock_all_entries())
                                .map(|guard| (*guard.key(), guard.value().cloned()));

                        // The stream gets to the entry while it is locked and waits for it
                        assert!(futures::executor::block_on(async { futures::poll!(guards_stream.next()) }).is_pending());

                        child.release_and_wait();

                        // Assert there are no entries
                        assert_eq!(None, futures::executor::block_on(guards_stream.next()));
                    }

                    async fn test_async<S>(locking: impl AsyncLocking<S, isize, String> + Sync + 'static)
                    where
                        S: Borrow<$lockable_type<isize, String>> + Send + Sync + 'static,
                    {
                        let pool = Arc::new(locking.new_lockable());
                        locking.lock(&pool, 4).await.insert(String::from("Value 4"));

                        let child = LockingThread::launch_thread_async_lock_with_callback(&locking, &pool, 4, |guard| {
                            guard.remove();
                        }).await;

                        child.wait_for_lock();

                        let mut guards_stream =
                            pool.deref().borrow().lock_all_entries()
                                .await
                                .map(|guard| (*guard.key(), guard.value().cloned()));

                        // The stream gets to the entry while it is locked and waits for it
                        assert!(futures::poll!(guards_stream.next()).is_pending());

                        child.release_and_wait();

                        // Assert there are no entries
                        assert_eq!(None, guards_stream.next().await);
                    }

                    $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
                }

                mod given_not_preexisting_when_not_created_while_locked_then_is_not_returned {
                    use super::*;

                    fn test_sync<S>(locking: impl SyncLocking<S, isize, String> + Sync + 'static)
                    where
                        S: Borrow<$lockable_type<isize, String>> + Send + Sync + 'static,
                    {
                        let pool = Arc::new(locking.new_lockable());

                        let child = LockingThread::launch_thread_sync_lock(&locking, &pool, 4);

                        child.wait_for_lock();

                        let mut guards_stream =
                            futures::executor::block_on(pool.deref().borrow().lock_all_entries())
                                .map(|guard| (*guard.key(), guard.value().cloned()));

                        // The stream gets to the entry while it is locked and waits for it
                        assert!(futures::executor::block_on(async { futures::poll!(guards_stream.next()) }).is_pending());

                        child.release_and_wait();

                        // Assert there are no entries
                        assert_eq!(None, futures::executor::block_on(guards_stream.next()));
                    }

                    async fn test_async<S>(locking: impl AsyncLocking<S, isize, String> + Sync + 'static)
                    where
                        S: Borrow<$lockable_type<isize, String>> + Send + Sync + 'static,
                    {
                        let pool = Arc::new(locking.new_lockable());

                        let child = LockingThread::launch_thread_async_lock(&locking, &pool, 4).await;

                        child.wait_for_lock();

                        let mut guards_stream =
                            pool.deref().borrow().lock_all_entries()
                                .await
                                .map(|guard| (*guard.key(), guard.value().cloned()));

                        // The stream gets to the entry while it is locked and waits for it
                        assert!(futures::poll!(guards_stream.next()).is_pending());

                        child.release_and_wait();

                        // Assert there are no entries
                        assert_eq!(None, guards_stream.next().await);
                    }

                    $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
                }

                mod given_not_preexisting_when_created_while_locked_then_is_returned {
                    use super::*;

                    fn test_sync<S>(locking: impl SyncLocking<S, isize, String> + Sync + 'static)
                    where
                        S: Borrow<$lockable_type<isize, String>> + Send + Sync + 'static,
                    {
                        let pool = Arc::new(locking.new_lockable());

                        let child = LockingThread::launch_thread_sync_lock_with_callback(&locking, &pool, 4, |guard| {
                            guard.insert(String::from("Value 4"));
                        });

                        child.wait_for_lock();

                        let mut guards_stream =
                            futures::executor::block_on(pool.deref().borrow().lock_all_entries())
                                .map(|guard| (*guard.key(), guard.value().cloned()));

                        // Check that even if we wait, we don't get the value
                        thread::sleep(Duration::from_millis(1000));
                        assert_eq!(None, guards_stream.next_if_ready());

                        // But we get it after releasing the lock
                        child.release_and_wait();
                        assert_eq!(Some((4, Some(String::from("Value 4")))), guards_stream.next_if_ready());

                        // Assert there are no other entries
                        assert_eq!(None, futures::executor::block_on(guards_stream.next()));
                    }

                    async fn test_async<S>(locking: impl AsyncLocking<S, isize, String> + Sync + 'static)
                    where
                        S: Borrow<$lockable_type<isize, String>> + Send + Sync + 'static,
                    {
                        let pool = Arc::new(locking.new_lockable());

                        let child = LockingThread::launch_thread_async_lock_with_callback(&locking, &pool, 4, |guard| {
                            guard.insert(String::from("Value 4"));
                        }).await;

                        child.wait_for_lock();

                        let mut guards_stream =
                            pool.deref().borrow().lock_all_entries()
                                .await
                                .map(|guard| (*guard.key(), guard.value().cloned()));

                        // Check that even if we wait, we don't get the value
                        tokio::time::sleep(Duration::from_millis(1000)).await;
                        assert_eq!(None, guards_stream.next_if_ready());

                        // But we get it after releasing the lock
                        child.release_and_wait();
                        assert_eq!(Some((4, Some(String::from("Value 4")))), guards_stream.next_if_ready());

                        // Assert there are no other entries
                        assert_eq!(None, guards_stream.next().await);
                    }

                    $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
                }
            }

            mod running_stream_doesnt_block_whole_map {
                // Test that lock_all_entries doesn't lock the whole map while the stream hasn't gotten all locks yet and still allows locking/unlocking locks.

                use super::*;

                fn test_sync<S>(locking: impl SyncLocking<S, isize, String> + Sync + 'static)
                where
                    S: Borrow<$lockable_type<isize, String>> + Send + Sync + 'static,
                {
                    let pool = Arc::new(locking.new_lockable());
                    locking.lock(&pool, 4).insert(String::from("Value 4"));

                    let child = LockingThread::launch_thread_sync_lock(&locking, &pool, 4);

                    child.wait_for_lock();

                    let mut guards_stream =
                        futures::executor::block_on(pool.deref().borrow().lock_all_entries())
                            .map(|guard| (*guard.key(), guard.value().cloned()));

                    // Check that even if we wait, we don't get the value
                    thread::sleep(Duration::from_millis(1000));
                    assert_eq!(None, guards_stream.next_if_ready());

                    // Check that we can lock other entries while the stream is running
                    let other_guard_1 = locking.lock(&pool, 5);
                    let _other_guard_2 = locking.lock(&pool, 6);
                    std::mem::drop(other_guard_1);

                    // Release the lock thread and check we can get that lock while the outer lock is still locked
                    child.release_and_wait();
                    assert_eq!(Some((4, Some(String::from("Value 4")))), guards_stream.next_if_ready());

                    // Assert there are no other entries
                    assert_eq!(None, futures::executor::block_on(guards_stream.next()));
                }

                async fn test_async<S>(locking: impl AsyncLocking<S, isize, String> + Sync + 'static)
                where
                    S: Borrow<$lockable_type<isize, String>> + Send + Sync + 'static,
                {
                    let pool = Arc::new(locking.new_lockable());
                    locking.lock(&pool, 4).await.insert(String::from("Value 4"));

                    let child = LockingThread::launch_thread_async_lock(&locking, &pool, 4).await;

                    child.wait_for_lock();

                    let mut guards_stream =
                        pool.deref().borrow().lock_all_entries()
                            .await
                            .map(|guard| (*guard.key(), guard.value().cloned()));

                    // Check that even if we wait, we don't get the value
                    tokio::time::sleep(Duration::from_millis(1000)).await;
                    assert_eq!(None, guards_stream.next_if_ready());

                    // Check that we can lock and unlock other entries while the stream is running
                    let other_guard_1 = locking.lock(&pool, 5).await;
                    let _other_guard_2 = locking.lock(&pool, 6).await;
                    std::mem::drop(other_guard_1);

                    // Release the lock thread and check we can get that lock while the outer lock is still locked
                    child.release_and_wait();
                    assert_eq!(Some((4, Some(String::from("Value 4")))), guards_stream.next_if_ready());

                    // Assert there are no other entries
                    assert_eq!(None, guards_stream.next().await);
                }

                $crate::instantiate_lockable_tests!(@gen_tests, $lockable_type, test_sync, test_async);
            }

            mod stream_only_locks_what_it_returns {
                // The stream must not lock an entry before it returns it, unless it had to wait for that entry.
                // Otherwise entries are locked for as long as the consumer takes for the entries before them, and
                // if the consumer stops in the middle and keeps the stream, they stay locked.
                //
                // A tokio task has a budget of operations per poll. When it has used up that budget, tokio's mutex
                // returns `Pending` to make the task yield, and since tokio 1.54 it has locked the mutex at that point.

                use super::*;

                async fn new_map_with_entries(num_entries: isize) -> $lockable_type<isize, String> {
                    let map = $lockable_type::<isize, String>::new();
                    for key in 0..num_entries {
                        map.async_lock(key, AsyncLimit::no_limit()).await.unwrap().insert(format!("Value {key}"));
                    }
                    map
                }

                /// The keys in `0..num_entries` that are locked at the moment, not counting `except`
                fn locked_keys(map: &$lockable_type<isize, String>, num_entries: isize, except: Option<isize>) -> Vec<isize> {
                    (0..num_entries)
                        .filter(|key| Some(*key) != except)
                        .filter(|key| map.try_lock(*key, SyncLimit::no_limit()).unwrap().is_none())
                        .collect()
                }

                /// The number of operations that tokio lets the current task do in one poll before it makes the task yield.
                /// When this returns, the task has a new budget.
                async fn budget_of_this_task() -> isize {
                    // Start with a new budget
                    tokio::task::yield_now().await;
                    let mut budget = 0;
                    while tokio::task::coop::has_budget_remaining() {
                        tokio::task::coop::consume_budget().await;
                        budget += 1;
                        assert!(budget < 100_000, "Test setup failed: The task doesn't seem to have a budget");
                    }
                    // And leave with a new budget
                    tokio::task::yield_now().await;
                    assert!(tokio::task::coop::has_budget_remaining(), "Test setup failed: The task didn't get a new budget");
                    budget
                }

                /// Uses up the budget that tokio gave the current task for this poll
                async fn use_up_the_budget_of_this_task() {
                    for _ in 0..100_000 {
                        if !tokio::task::coop::has_budget_remaining() {
                            break;
                        }
                        tokio::task::coop::consume_budget().await;
                    }
                    assert!(!tokio::task::coop::has_budget_remaining(), "Test setup failed: The task still has budget");
                }

                #[tokio::test]
                async fn while_it_gets_consumed() {
                    // More entries than the budget of a task
                    const NUM_ENTRIES: isize = 150;
                    let budget = budget_of_this_task().await;
                    assert!(budget + 10 <= NUM_ENTRIES, "Test setup failed: This test needs more entries than the budget of a task, which is {budget}");
                    let map = new_map_with_entries(NUM_ENTRIES).await;

                    let mut stream = map.lock_all_entries().await;
                    let mut num_returned = 0;
                    while let Some(guard) = stream.next().await {
                        num_returned += 1;
                        // We only look around the point where the task runs out of budget and after it. Looking is expensive.
                        if num_returned + 10 >= budget {
                            assert_eq!(
                                Vec::<isize>::new(),
                                locked_keys(&map, NUM_ENTRIES, Some(*guard.key())),
                                "The stream has returned {num_returned} entries so far, but it has locked other entries too",
                            );
                        }
                    }
                    assert_eq!(NUM_ENTRIES, num_returned);
                }

                #[tokio::test]
                async fn while_it_gets_consumed_owned() {
                    // More entries than the budget of a task
                    const NUM_ENTRIES: isize = 150;
                    let budget = budget_of_this_task().await;
                    assert!(budget + 10 <= NUM_ENTRIES, "Test setup failed: This test needs more entries than the budget of a task, which is {budget}");
                    let map = Arc::new(new_map_with_entries(NUM_ENTRIES).await);

                    let mut stream = map.lock_all_entries_owned().await;
                    let mut num_returned = 0;
                    while let Some(guard) = stream.next().await {
                        num_returned += 1;
                        // We only look around the point where the task runs out of budget and after it. Looking is expensive.
                        if num_returned + 10 >= budget {
                            assert_eq!(
                                Vec::<isize>::new(),
                                locked_keys(&map, NUM_ENTRIES, Some(*guard.key())),
                                "The stream has returned {num_returned} entries so far, but it has locked other entries too",
                            );
                        }
                    }
                    assert_eq!(NUM_ENTRIES, num_returned);
                }

                #[tokio::test]
                async fn when_the_task_has_used_up_its_budget() {
                    const NUM_ENTRIES: isize = 10;
                    let map = new_map_with_entries(NUM_ENTRIES).await;
                    let mut stream = map.lock_all_entries().await;

                    use_up_the_budget_of_this_task().await;

                    // Whether the stream returns an entry now or makes the task yield first, it must not lock more than it returns
                    let returned = futures::poll!(stream.next());
                    let returned_key = match &returned {
                        std::task::Poll::Ready(Some(guard)) => Some(*guard.key()),
                        std::task::Poll::Ready(None) => panic!("The stream ended without returning any entries"),
                        std::task::Poll::Pending => None,
                    };
                    assert_eq!(
                        Vec::<isize>::new(),
                        locked_keys(&map, NUM_ENTRIES, returned_key),
                        "The stream has locked entries that it hasn't returned",
                    );
                    std::mem::drop(returned);

                    // And it still returns all entries
                    let mut num_returned = if returned_key.is_some() { 1 } else { 0 };
                    while let Some(_guard) = stream.next().await {
                        num_returned += 1;
                    }
                    assert_eq!(NUM_ENTRIES, num_returned);
                }

                #[tokio::test]
                async fn when_the_consumer_stops_in_the_middle() {
                    // More entries than the budget of a task
                    const NUM_ENTRIES: isize = 150;
                    const NUM_ENTRIES_BEFORE_STOPPING: usize = 140;
                    let budget = budget_of_this_task().await;
                    assert!(budget + 10 <= NUM_ENTRIES_BEFORE_STOPPING as isize, "Test setup failed: This test needs more entries than the budget of a task, which is {budget}");
                    let map = new_map_with_entries(NUM_ENTRIES).await;

                    let mut stream = map.lock_all_entries().await;
                    let mut returned_keys = vec![];
                    while returned_keys.len() < NUM_ENTRIES_BEFORE_STOPPING {
                        returned_keys.push(*stream.next().await.unwrap().key());
                    }

                    // The consumer keeps the stream but doesn't hold any entry. Everybody else must be able to lock all entries now.
                    assert_eq!(
                        Vec::<isize>::new(),
                        locked_keys(&map, NUM_ENTRIES, None),
                        "The stream has locked entries that it hasn't returned",
                    );

                    // The stream returns the remaining entries when the consumer continues
                    while let Some(guard) = stream.next().await {
                        returned_keys.push(*guard.key());
                    }
                    $crate::tests::assert_vec_eq_unordered((0..NUM_ENTRIES).collect::<Vec<isize>>(), returned_keys);
                }

                #[tokio::test]
                async fn entries_it_has_to_wait_for_are_still_returned() {
                    // This test passes without the fix too. It is here so that the stream keeps waiting for entries that are locked.
                    const NUM_ENTRIES: isize = 150;
                    let map = new_map_with_entries(NUM_ENTRIES).await;
                    let guard_7 = map.async_lock(7, AsyncLimit::no_limit()).await.unwrap();
                    let guard_140 = map.async_lock(140, AsyncLimit::no_limit()).await.unwrap();

                    let mut stream = map.lock_all_entries().await;
                    let mut returned_keys = vec![];
                    while returned_keys.len() < 148 {
                        returned_keys.push(*stream.next().await.unwrap().key());
                    }
                    // The stream now waits for the two entries that are locked
                    assert!(futures::poll!(stream.next()).is_pending());
                    assert_eq!(vec![7, 140], locked_keys(&map, NUM_ENTRIES, None));

                    std::mem::drop(guard_140);
                    returned_keys.push(*stream.next().await.unwrap().key());
                    std::mem::drop(guard_7);
                    returned_keys.push(*stream.next().await.unwrap().key());
                    assert!(stream.next().await.is_none());

                    assert_eq!(vec![140, 7], returned_keys[148..].to_vec());
                    $crate::tests::assert_vec_eq_unordered((0..NUM_ENTRIES).collect::<Vec<isize>>(), returned_keys);
                }

                #[tokio::test]
                async fn entry_it_had_to_wait_for_is_still_returned_when_the_task_has_used_up_its_budget() {
                    // This test passes without the fix too. An entry that the stream had to wait for still goes
                    // through tokio's mutex, and so through the budget of the task.
                    const NUM_ENTRIES: isize = 10;
                    let map = new_map_with_entries(NUM_ENTRIES).await;
                    let guard_7 = map.async_lock(7, AsyncLimit::no_limit()).await.unwrap();

                    let mut stream = map.lock_all_entries().await;
                    let mut returned_keys = vec![];
                    while returned_keys.len() < 9 {
                        returned_keys.push(*stream.next().await.unwrap().key());
                    }
                    assert!(futures::poll!(stream.next()).is_pending());

                    std::mem::drop(guard_7);
                    use_up_the_budget_of_this_task().await;

                    returned_keys.push(*stream.next().await.unwrap().key());
                    assert!(stream.next().await.is_none());
                    assert_eq!(7, returned_keys[9]);
                    $crate::tests::assert_vec_eq_unordered((0..NUM_ENTRIES).collect::<Vec<isize>>(), returned_keys);
                }
            }

            mod stream_doesnt_keep_entries_in_the_map {
                // While a stream is alive, an entry that loses its value before the stream got to it must be gone
                // from the map, like it would be without the stream. If the stream kept it in the map, it would
                // still count as an entry: for `num_entries_or_locked`, for `keys_with_entries_or_locked`, and for
                // a locking call with a limit, which would see a map that doesn't get smaller when it evicts
                // something and would go on evicting.

                use super::*;

                async fn new_map_with_entries(num_entries: isize) -> $lockable_type<isize, String> {
                    let map = $lockable_type::<isize, String>::new();
                    for key in 0..num_entries {
                        map.async_lock(key, AsyncLimit::no_limit()).await.unwrap().insert(format!("Value {key}"));
                    }
                    map
                }

                async fn remove_entry(map: &$lockable_type<isize, String>, key: isize) {
                    let mut guard = map.async_lock(key, AsyncLimit::no_limit()).await.unwrap();
                    assert!(guard.remove().is_some(), "Test setup failed: Key {key} had no value");
                }

                mod when_an_entry_gets_removed {
                    use super::*;

                    #[tokio::test]
                    async fn it_isnt_counted_anymore() {
                        let map = new_map_with_entries(3).await;
                        let _stream = map.lock_all_entries().await;

                        remove_entry(&map, 1).await;

                        assert_eq!(2, map.num_entries_or_locked(), "The entry that was removed still counts");
                        $crate::tests::assert_vec_eq_unordered(vec![0, 2], map.keys_with_entries_or_locked());
                    }

                    #[tokio::test]
                    async fn it_isnt_counted_anymore_owned() {
                        let map = Arc::new(new_map_with_entries(3).await);
                        let _stream = map.lock_all_entries_owned().await;

                        remove_entry(&map, 1).await;

                        assert_eq!(2, map.num_entries_or_locked(), "The entry that was removed still counts");
                        $crate::tests::assert_vec_eq_unordered(vec![0, 2], map.keys_with_entries_or_locked());
                    }

                    #[tokio::test]
                    async fn it_isnt_counted_anymore_after_the_stream_returned_other_entries() {
                        let map = new_map_with_entries(4).await;
                        let mut stream = map.lock_all_entries().await;
                        let returned_key = *stream.next().await.unwrap().key();
                        // Any key that the stream hasn't returned yet
                        let key_to_remove = (0..4).find(|key| *key != returned_key).unwrap();

                        remove_entry(&map, key_to_remove).await;

                        assert_eq!(3, map.num_entries_or_locked(), "The entry that was removed still counts");
                        let expected_keys: Vec<isize> = (0..4).filter(|key| *key != key_to_remove).collect();
                        $crate::tests::assert_vec_eq_unordered(expected_keys, map.keys_with_entries_or_locked());
                    }

                    #[tokio::test]
                    async fn a_stream_that_gets_created_afterwards_doesnt_get_its_key() {
                        // A stream returns the entries of the keys that are in the map when it gets created.
                        // The key of the removed entry isn't in the map anymore then, also if an older stream is still alive.
                        let map = new_map_with_entries(3).await;
                        let _older_stream = map.lock_all_entries().await;

                        remove_entry(&map, 1).await;
                        let mut stream = map.lock_all_entries().await;
                        // The key gets an entry again, but that is after the stream got created.
                        map.async_lock(1, AsyncLimit::no_limit()).await.unwrap().insert(String::from("New value"));

                        let mut returned_keys = vec![];
                        while let Some(guard) = stream.next().await {
                            returned_keys.push(*guard.key());
                        }
                        $crate::tests::assert_vec_eq_unordered(vec![0, 2], returned_keys);
                    }

                    #[tokio::test]
                    async fn the_stream_doesnt_return_it() {
                        // This test passes without the fix too. It is here so that it stays that way.
                        let map = new_map_with_entries(3).await;
                        let mut stream = map.lock_all_entries().await;

                        remove_entry(&map, 1).await;

                        let mut returned_keys = vec![];
                        while let Some(guard) = stream.next().await {
                            returned_keys.push(*guard.key());
                        }
                        $crate::tests::assert_vec_eq_unordered(vec![0, 2], returned_keys);
                    }

                    #[tokio::test]
                    async fn the_stream_returns_the_new_entry_if_the_key_gets_one() {
                        // This test passes without the fix too. It is here so that it stays that way: The stream returns
                        // what a key has when the stream gets to it.
                        let map = new_map_with_entries(3).await;
                        let mut stream = map.lock_all_entries().await;

                        remove_entry(&map, 1).await;
                        map.async_lock(1, AsyncLimit::no_limit()).await.unwrap().insert(String::from("New value"));

                        let mut returned = vec![];
                        while let Some(guard) = stream.next().await {
                            returned.push((*guard.key(), guard.value().unwrap().clone()));
                        }
                        $crate::tests::assert_vec_eq_unordered(
                            vec![(0, String::from("Value 0")), (1, String::from("New value")), (2, String::from("Value 2"))],
                            returned,
                        );
                    }
                }

                mod when_a_locking_call_with_a_limit_has_to_evict {
                    // Five entries, a limit of five, and a new key gets locked: one entry has to go, not more.

                    use super::*;
                    use std::cell::RefCell;

                    const NUM_ENTRIES: isize = 5;

                    #[tokio::test]
                    async fn async_lock_evicts_one_entry() {
                        let map = new_map_with_entries(NUM_ENTRIES).await;
                        let _stream = map.lock_all_entries().await;

                        let evicted_keys = RefCell::new(vec![]);
                        let guard = map.async_lock(
                            NUM_ENTRIES,
                            AsyncLimit::SoftLimit {
                                max_entries: (NUM_ENTRIES as usize).try_into().unwrap(),
                                on_evict: async |entries| {
                                    for mut entry in entries {
                                        evicted_keys.borrow_mut().push(*entry.key());
                                        entry.remove();
                                    }
                                    Ok::<(), !>(())
                                },
                            },
                        ).await.infallible_unwrap();

                        assert_eq!(1, evicted_keys.borrow().len(), "Evicted the entries of the keys {:?}", evicted_keys.borrow());
                        assert_eq!(NUM_ENTRIES as usize, map.num_entries_or_locked());
                        std::mem::drop(guard);
                    }

                    #[tokio::test]
                    async fn async_lock_evicts_one_entry_owned() {
                        let map = Arc::new(new_map_with_entries(NUM_ENTRIES).await);
                        let _stream = map.lock_all_entries_owned().await;

                        let evicted_keys = RefCell::new(vec![]);
                        let guard = map.async_lock_owned(
                            NUM_ENTRIES,
                            AsyncLimit::SoftLimit {
                                max_entries: (NUM_ENTRIES as usize).try_into().unwrap(),
                                on_evict: async |entries| {
                                    for mut entry in entries {
                                        evicted_keys.borrow_mut().push(*entry.key());
                                        entry.remove();
                                    }
                                    Ok::<(), !>(())
                                },
                            },
                        ).await.infallible_unwrap();

                        assert_eq!(1, evicted_keys.borrow().len(), "Evicted the entries of the keys {:?}", evicted_keys.borrow());
                        assert_eq!(NUM_ENTRIES as usize, map.num_entries_or_locked());
                        std::mem::drop(guard);
                    }

                    #[tokio::test]
                    async fn try_lock_evicts_one_entry() {
                        let map = new_map_with_entries(NUM_ENTRIES).await;
                        let _stream = map.lock_all_entries().await;

                        let mut evicted_keys = vec![];
                        let guard = map.try_lock(
                            NUM_ENTRIES,
                            SyncLimit::SoftLimit {
                                max_entries: (NUM_ENTRIES as usize).try_into().unwrap(),
                                on_evict: |entries| {
                                    for mut entry in entries {
                                        evicted_keys.push(*entry.key());
                                        entry.remove();
                                    }
                                    Ok::<(), !>(())
                                },
                            },
                        ).infallible_unwrap().unwrap();

                        assert_eq!(1, evicted_keys.len(), "Evicted the entries of the keys {:?}", evicted_keys);
                        assert_eq!(NUM_ENTRIES as usize, map.num_entries_or_locked());
                        std::mem::drop(guard);
                    }

                    #[test]
                    fn blocking_lock_evicts_one_entry() {
                        let map = futures::executor::block_on(new_map_with_entries(NUM_ENTRIES));
                        let _stream = futures::executor::block_on(map.lock_all_entries());

                        let mut evicted_keys = vec![];
                        let guard = map.blocking_lock(
                            NUM_ENTRIES,
                            SyncLimit::SoftLimit {
                                max_entries: (NUM_ENTRIES as usize).try_into().unwrap(),
                                on_evict: |entries| {
                                    for mut entry in entries {
                                        evicted_keys.push(*entry.key());
                                        entry.remove();
                                    }
                                    Ok::<(), !>(())
                                },
                            },
                        ).infallible_unwrap();

                        assert_eq!(1, evicted_keys.len(), "Evicted the entries of the keys {:?}", evicted_keys);
                        assert_eq!(NUM_ENTRIES as usize, map.num_entries_or_locked());
                        std::mem::drop(guard);
                    }

                    #[tokio::test]
                    async fn async_lock_evicts_one_entry_while_the_consumer_of_the_stream_has_an_entry() {
                        let map = new_map_with_entries(NUM_ENTRIES).await;
                        let mut stream = map.lock_all_entries().await;
                        // The consumer of the stream is busy with the first entry. That one can't get evicted,
                        // so the entry to evict is one that the stream hasn't returned yet.
                        let _guard_of_the_consumer = stream.next().await.unwrap();

                        let evicted_keys = RefCell::new(vec![]);
                        let guard = map.async_lock(
                            NUM_ENTRIES,
                            AsyncLimit::SoftLimit {
                                max_entries: (NUM_ENTRIES as usize).try_into().unwrap(),
                                on_evict: async |entries| {
                                    for mut entry in entries {
                                        evicted_keys.borrow_mut().push(*entry.key());
                                        entry.remove();
                                    }
                                    Ok::<(), !>(())
                                },
                            },
                        ).await.infallible_unwrap();

                        assert_eq!(1, evicted_keys.borrow().len(), "Evicted the entries of the keys {:?}", evicted_keys.borrow());
                        assert_eq!(NUM_ENTRIES as usize, map.num_entries_or_locked());
                        std::mem::drop(guard);
                    }

                    #[tokio::test]
                    async fn async_lock_evicts_one_entry_when_there_is_no_stream() {
                        // This test passes without the fix too. It shows what the other tests in this module compare against.
                        let map = new_map_with_entries(NUM_ENTRIES).await;

                        let evicted_keys = RefCell::new(vec![]);
                        let guard = map.async_lock(
                            NUM_ENTRIES,
                            AsyncLimit::SoftLimit {
                                max_entries: (NUM_ENTRIES as usize).try_into().unwrap(),
                                on_evict: async |entries| {
                                    for mut entry in entries {
                                        evicted_keys.borrow_mut().push(*entry.key());
                                        entry.remove();
                                    }
                                    Ok::<(), !>(())
                                },
                            },
                        ).await.infallible_unwrap();

                        assert_eq!(1, evicted_keys.borrow().len(), "Evicted the entries of the keys {:?}", evicted_keys.borrow());
                        assert_eq!(NUM_ENTRIES as usize, map.num_entries_or_locked());
                        std::mem::drop(guard);
                    }
                }
            }

            mod stream_skips_entries_without_value {
                // The stream only returns entries that have a value. When it has locked an entry and finds no value,
                // it must unlock the entry without returning it and go on with the other entries. Unlocking removes
                // the entry from the map unless somebody else still has a reference to it.

                use super::*;

                #[tokio::test]
                async fn that_lost_its_value_while_the_stream_waited_for_it() {
                    // Somebody else has keys 1 and 2 locked when the stream gets to them, so the stream waits for both
                    let map = $lockable_type::<isize, String>::new();
                    let mut guard_1 = map.async_lock(1, AsyncLimit::no_limit()).await.unwrap();
                    guard_1.insert(String::from("Value 1"));
                    let mut guard_2 = map.async_lock(2, AsyncLimit::no_limit()).await.unwrap();
                    guard_2.insert(String::from("Value 2"));
                    let mut stream = map.lock_all_entries().await;
                    assert!(futures::poll!(stream.next()).is_pending());

                    // Key 1 loses its value, and both keys get unlocked. tokio hands both locks to the stream, key 1 first.
                    assert!(guard_1.remove().is_some());
                    std::mem::drop(guard_1);
                    std::mem::drop(guard_2);
                    assert!(
                        map.try_lock(1, SyncLimit::no_limit()).unwrap().is_none(),
                        "Test setup failed: The stream didn't wait for key 1"
                    );

                    // The stream skips key 1 and returns key 2 in the same poll. FuturesUnordered yields woken futures in
                    // the order they were woken, so the stream gets key 1 first; that's what makes a missing `continue`
                    // after skipping it show up here.
                    let std::task::Poll::Ready(Some(guard)) = futures::poll!(stream.next()) else {
                        panic!("The stream didn't return key 2 although it has its lock");
                    };
                    assert_eq!(2, *guard.key());
                    assert_eq!(Some(&String::from("Value 2")), guard.value());
                    std::mem::drop(guard);
                    assert!(stream.next().await.is_none());

                    assert_eq!(vec![2], map.keys_with_entries_or_locked(), "The stream kept the entry of key 1 in the map");
                }

                #[tokio::test]
                async fn that_nobody_has_locked() {
                    // An entry without value is only in the map while somebody has a reference to it. If nobody has it
                    // locked, then somebody has looked it up to lock it and hasn't locked it yet. Outside of tests, that
                    // is a locking call in another thread, or (before tokio 1.54) a task whose lock future ran out of
                    // its coop budget before it got in line. `hold_entry_without_locking_it` keeps the map in that state.
                    // This macro gets expanded in the module of `$lockable_type`, so the test can get to its `map_impl`.
                    let map = $lockable_type::<isize, String>::new();
                    let guard_1 = map.async_lock(1, AsyncLimit::no_limit()).await.unwrap();
                    let reference_to_entry_1 =
                        $crate::lockable_map_impl::LockableMapImpl::hold_entry_without_locking_it(&map.map_impl, &1).unwrap();
                    std::mem::drop(guard_1);
                    map.async_lock(2, AsyncLimit::no_limit()).await.unwrap().insert(String::from("Value 2"));
                    $crate::tests::assert_vec_eq_unordered(vec![1, 2], map.keys_with_entries_or_locked());

                    // The stream locks entry 1 right away, finds no value, and doesn't return it
                    let mut stream = map.lock_all_entries().await;
                    let mut returned = vec![];
                    while let Some(guard) = stream.next().await {
                        returned.push((*guard.key(), guard.value().cloned()));
                    }
                    assert_eq!(vec![(2, Some(String::from("Value 2")))], returned);

                    // It unlocked entry 1, so the entry goes away once nobody has a reference to it anymore
                    assert!(map.try_lock(1, SyncLimit::no_limit()).unwrap().is_some(), "The stream kept entry 1 locked");
                    std::mem::drop(reference_to_entry_1);
                    assert_eq!(vec![2], map.keys_with_entries_or_locked());
                }
            }

            mod size_hint_of_the_stream {
                // The upper bound is the number of keys that the stream hasn't gotten to yet plus the number of
                // entries that it waits for. The stream returns at most one entry for each of them.

                use super::*;
                use futures::stream::Stream;

                #[tokio::test]
                async fn counts_the_keys_that_are_left_and_the_entries_it_waits_for() {
                    let map = $lockable_type::<isize, String>::new();
                    for key in [1, 2, 3] {
                        map.async_lock(key, AsyncLimit::no_limit()).await.unwrap().insert(format!("Value {key}"));
                    }
                    let guard_1 = map.async_lock(1, AsyncLimit::no_limit()).await.unwrap();

                    let mut stream = map.lock_all_entries().await;
                    assert_eq!((0, Some(3)), stream.size_hint());

                    // Whatever the order of the keys, the stream returns keys 2 and 3 and waits for key 1
                    let first_key = *stream.next().await.unwrap().key();
                    assert_eq!((0, Some(2)), stream.size_hint());
                    let second_key = *stream.next().await.unwrap().key();
                    assert_eq!((0, Some(1)), stream.size_hint());
                    $crate::tests::assert_vec_eq_unordered(vec![2, 3], vec![first_key, second_key]);
                    assert!(futures::poll!(stream.next()).is_pending());
                    // No keys are left, and the stream waits for key 1
                    assert_eq!((0, Some(1)), stream.size_hint());

                    std::mem::drop(guard_1);
                    assert_eq!(1, *stream.next().await.unwrap().key());
                    assert_eq!((0, Some(0)), stream.size_hint());
                    assert!(stream.next().await.is_none());
                    assert_eq!((0, Some(0)), stream.size_hint());
                }
            }

            // TODO Duplicate the lock_all_entries test cases for lock_all_entries_owned (or use some macro to do it)
        }

        mod dropping_a_lock_request {
            // A future returned by `async_lock` and a stream returned by `lock_all_entries` can be dropped
            // before they locked what they were going to lock. They must not leave anything behind in the map.

            use super::*;

            mod async_lock {
                use super::*;

                #[tokio::test]
                async fn after_the_key_got_unlocked() {
                    let map = $lockable_type::<isize, String>::new();
                    let guard = map.async_lock(4, AsyncLimit::no_limit()).await.unwrap();

                    // Somebody else starts waiting for the same key
                    let mut waiter = Box::pin(map.async_lock(4, AsyncLimit::no_limit()));
                    assert!(futures::poll!(waiter.as_mut()).is_pending());

                    // The key gets unlocked without having gotten a value. Its entry has to stay in the map for the waiter.
                    std::mem::drop(guard);
                    assert_eq!(vec![4], map.keys_with_entries_or_locked());

                    // But the waiter gives up
                    std::mem::drop(waiter);

                    assert_eq!(Vec::<isize>::new(), map.keys_with_entries_or_locked());
                    assert_eq!(0, map.num_entries_or_locked());
                    assert_eq!(0, map.into_entries_unordered().count());
                }

                #[tokio::test]
                async fn after_the_key_got_unlocked_with_two_waiters() {
                    let map = $lockable_type::<isize, String>::new();
                    let guard = map.async_lock(4, AsyncLimit::no_limit()).await.unwrap();

                    let mut waiter1 = Box::pin(map.async_lock(4, AsyncLimit::no_limit()));
                    assert!(futures::poll!(waiter1.as_mut()).is_pending());
                    let mut waiter2 = Box::pin(map.async_lock(4, AsyncLimit::no_limit()));
                    assert!(futures::poll!(waiter2.as_mut()).is_pending());

                    std::mem::drop(guard);
                    assert_eq!(vec![4], map.keys_with_entries_or_locked());

                    // Both waiters give up, the one that was next in line first
                    std::mem::drop(waiter1);
                    assert_eq!(vec![4], map.keys_with_entries_or_locked());
                    std::mem::drop(waiter2);

                    assert_eq!(Vec::<isize>::new(), map.keys_with_entries_or_locked());
                    assert_eq!(0, map.num_entries_or_locked());
                }

                #[tokio::test]
                async fn while_the_key_is_still_locked() {
                    let map = $lockable_type::<isize, String>::new();
                    let guard = map.async_lock(4, AsyncLimit::no_limit()).await.unwrap();

                    let mut waiter = Box::pin(map.async_lock(4, AsyncLimit::no_limit()));
                    assert!(futures::poll!(waiter.as_mut()).is_pending());

                    std::mem::drop(waiter);
                    assert_eq!(vec![4], map.keys_with_entries_or_locked());

                    std::mem::drop(guard);
                    assert_eq!(Vec::<isize>::new(), map.keys_with_entries_or_locked());
                    assert_eq!(0, map.num_entries_or_locked());
                }

                #[tokio::test]
                async fn for_a_key_that_has_a_value() {
                    let map = $lockable_type::<isize, String>::new();
                    let mut guard = map.async_lock(4, AsyncLimit::no_limit()).await.unwrap();
                    guard.insert(String::from("Value"));

                    let mut waiter = Box::pin(map.async_lock(4, AsyncLimit::no_limit()));
                    assert!(futures::poll!(waiter.as_mut()).is_pending());

                    std::mem::drop(guard);
                    std::mem::drop(waiter);

                    // The entry is still there, it isn't locked anymore, and it kept its value
                    assert_eq!(vec![4], map.keys_with_entries_or_locked());
                    let guard = map.try_lock(4, SyncLimit::no_limit()).unwrap().expect("The key is still locked");
                    assert_eq!(Some(&String::from("Value")), guard.value());
                }

                #[tokio::test]
                async fn then_the_next_waiter_gets_the_lock() {
                    let map = $lockable_type::<isize, String>::new();
                    let guard = map.async_lock(4, AsyncLimit::no_limit()).await.unwrap();

                    let mut waiter1 = Box::pin(map.async_lock(4, AsyncLimit::no_limit()));
                    assert!(futures::poll!(waiter1.as_mut()).is_pending());
                    let mut waiter2 = Box::pin(map.async_lock(4, AsyncLimit::no_limit()));
                    assert!(futures::poll!(waiter2.as_mut()).is_pending());

                    // The lock goes to the first waiter, who gives up. That passes it on to the second waiter.
                    std::mem::drop(guard);
                    std::mem::drop(waiter1);
                    let std::task::Poll::Ready(guard) = futures::poll!(waiter2.as_mut()) else {
                        panic!("The second waiter didn't get the lock");
                    };
                    let guard = guard.unwrap();
                    assert_eq!(vec![4], map.keys_with_entries_or_locked());

                    std::mem::drop(guard);
                    assert_eq!(Vec::<isize>::new(), map.keys_with_entries_or_locked());
                    assert_eq!(0, map.num_entries_or_locked());
                }
            }

            mod async_lock_owned {
                use super::*;

                #[tokio::test]
                async fn after_the_key_got_unlocked() {
                    let map = Arc::new($lockable_type::<isize, String>::new());
                    let guard = map.async_lock_owned(4, AsyncLimit::no_limit()).await.unwrap();

                    // Somebody else starts waiting for the same key
                    let mut waiter = Box::pin(map.async_lock_owned(4, AsyncLimit::no_limit()));
                    assert!(futures::poll!(waiter.as_mut()).is_pending());

                    // The key gets unlocked without having gotten a value. Its entry has to stay in the map for the waiter.
                    std::mem::drop(guard);
                    assert_eq!(vec![4], map.keys_with_entries_or_locked());

                    // But the waiter gives up
                    std::mem::drop(waiter);

                    assert_eq!(Vec::<isize>::new(), map.keys_with_entries_or_locked());
                    assert_eq!(0, map.num_entries_or_locked());
                    assert_eq!(0, Arc::into_inner(map).unwrap().into_entries_unordered().count());
                }

                #[tokio::test]
                async fn while_the_key_is_still_locked() {
                    let map = Arc::new($lockable_type::<isize, String>::new());
                    let guard = map.async_lock_owned(4, AsyncLimit::no_limit()).await.unwrap();

                    let mut waiter = Box::pin(map.async_lock_owned(4, AsyncLimit::no_limit()));
                    assert!(futures::poll!(waiter.as_mut()).is_pending());

                    std::mem::drop(waiter);
                    assert_eq!(vec![4], map.keys_with_entries_or_locked());

                    std::mem::drop(guard);
                    assert_eq!(Vec::<isize>::new(), map.keys_with_entries_or_locked());
                    assert_eq!(0, map.num_entries_or_locked());
                }
            }

            mod lock_all_entries {
                use super::*;

                #[tokio::test]
                async fn after_an_entry_was_removed() {
                    let map = $lockable_type::<isize, String>::new();
                    map.async_lock(4, AsyncLimit::no_limit()).await.unwrap().insert(String::from("Value"));

                    // The stream is going to lock the entry, but not before it gets polled
                    let stream = map.lock_all_entries().await;

                    // The entry gets removed. The stream hasn't gotten to it yet, so the stream doesn't keep it in the map.
                    map.async_lock(4, AsyncLimit::no_limit()).await.unwrap().remove();
                    assert_eq!(Vec::<isize>::new(), map.keys_with_entries_or_locked());

                    // And the stream never gets polled
                    std::mem::drop(stream);

                    assert_eq!(Vec::<isize>::new(), map.keys_with_entries_or_locked());
                    assert_eq!(0, map.num_entries_or_locked());
                    assert_eq!(0, map.into_entries_unordered().count());
                }

                #[tokio::test]
                async fn after_a_key_without_value_got_unlocked() {
                    let map = $lockable_type::<isize, String>::new();
                    let guard = map.async_lock(4, AsyncLimit::no_limit()).await.unwrap();

                    let stream = map.lock_all_entries().await;

                    // The stream hasn't gotten to the key yet, so the stream doesn't keep it in the map.
                    std::mem::drop(guard);
                    assert_eq!(Vec::<isize>::new(), map.keys_with_entries_or_locked());

                    std::mem::drop(stream);

                    assert_eq!(Vec::<isize>::new(), map.keys_with_entries_or_locked());
                    assert_eq!(0, map.num_entries_or_locked());
                }

                #[tokio::test]
                async fn after_it_was_polled_while_the_key_was_locked() {
                    let map = $lockable_type::<isize, String>::new();
                    let guard = map.async_lock(4, AsyncLimit::no_limit()).await.unwrap();

                    // The stream starts waiting for the key
                    let mut stream = map.lock_all_entries().await;
                    assert!(futures::poll!(stream.next()).is_pending());

                    std::mem::drop(guard);
                    assert_eq!(vec![4], map.keys_with_entries_or_locked());

                    std::mem::drop(stream);

                    assert_eq!(Vec::<isize>::new(), map.keys_with_entries_or_locked());
                    assert_eq!(0, map.num_entries_or_locked());
                }

                #[tokio::test]
                async fn after_it_returned_some_of_the_entries() {
                    let map = $lockable_type::<isize, String>::new();
                    map.async_lock(4, AsyncLimit::no_limit()).await.unwrap().insert(String::from("Value 4"));
                    map.async_lock(5, AsyncLimit::no_limit()).await.unwrap().insert(String::from("Value 5"));

                    // The stream returns one of the two entries
                    let mut stream = map.lock_all_entries().await;
                    let returned_key = *stream.next().await.unwrap().key();
                    let other_key = if returned_key == 4 { 5 } else { 4 };

                    // The other entry gets removed. The stream hasn't gotten to it yet, so the stream doesn't keep it in the map.
                    map.async_lock(other_key, AsyncLimit::no_limit()).await.unwrap().remove();
                    assert_eq!(vec![returned_key], map.keys_with_entries_or_locked());

                    std::mem::drop(stream);

                    assert_eq!(vec![returned_key], map.keys_with_entries_or_locked());
                    assert_eq!(1, map.num_entries_or_locked());
                }

                #[tokio::test]
                async fn while_the_key_is_still_locked() {
                    let map = $lockable_type::<isize, String>::new();
                    let guard = map.async_lock(4, AsyncLimit::no_limit()).await.unwrap();

                    // The stream starts waiting for the key
                    let mut stream = map.lock_all_entries().await;
                    assert!(futures::poll!(stream.next()).is_pending());

                    std::mem::drop(stream);
                    assert_eq!(vec![4], map.keys_with_entries_or_locked());

                    std::mem::drop(guard);
                    assert_eq!(Vec::<isize>::new(), map.keys_with_entries_or_locked());
                    assert_eq!(0, map.num_entries_or_locked());
                }
            }

            mod lock_all_entries_owned {
                use super::*;

                #[tokio::test]
                async fn after_an_entry_was_removed() {
                    let map = Arc::new($lockable_type::<isize, String>::new());
                    map.async_lock(4, AsyncLimit::no_limit()).await.unwrap().insert(String::from("Value"));

                    // The stream is going to lock the entry, but not before it gets polled
                    let stream = map.lock_all_entries_owned().await;

                    // The entry gets removed. The stream hasn't gotten to it yet, so the stream doesn't keep it in the map.
                    map.async_lock(4, AsyncLimit::no_limit()).await.unwrap().remove();
                    assert_eq!(Vec::<isize>::new(), map.keys_with_entries_or_locked());

                    // And the stream never gets polled
                    std::mem::drop(stream);

                    assert_eq!(Vec::<isize>::new(), map.keys_with_entries_or_locked());
                    assert_eq!(0, map.num_entries_or_locked());
                    assert_eq!(0, Arc::into_inner(map).unwrap().into_entries_unordered().count());
                }

                #[tokio::test]
                async fn after_a_key_without_value_got_unlocked() {
                    let map = Arc::new($lockable_type::<isize, String>::new());
                    let guard = map.async_lock(4, AsyncLimit::no_limit()).await.unwrap();

                    let stream = map.lock_all_entries_owned().await;

                    // The stream hasn't gotten to the key yet, so the stream doesn't keep it in the map.
                    std::mem::drop(guard);
                    assert_eq!(Vec::<isize>::new(), map.keys_with_entries_or_locked());

                    std::mem::drop(stream);

                    assert_eq!(Vec::<isize>::new(), map.keys_with_entries_or_locked());
                    assert_eq!(0, map.num_entries_or_locked());
                }

                #[tokio::test]
                async fn after_it_was_polled_while_the_key_was_locked() {
                    let map = Arc::new($lockable_type::<isize, String>::new());
                    let guard = map.async_lock(4, AsyncLimit::no_limit()).await.unwrap();

                    // The stream starts waiting for the key
                    let mut stream = map.lock_all_entries_owned().await;
                    assert!(futures::poll!(stream.next()).is_pending());

                    std::mem::drop(guard);
                    assert_eq!(vec![4], map.keys_with_entries_or_locked());

                    std::mem::drop(stream);

                    assert_eq!(Vec::<isize>::new(), map.keys_with_entries_or_locked());
                    assert_eq!(0, map.num_entries_or_locked());
                }
            }
        }

        #[test]
        fn blocking_lock_owned_guards_can_be_passed_around() {
            let make_guard = || {
                let pool = Arc::new($lockable_type::<isize, String>::new());
                pool.blocking_lock_owned(5, SyncLimit::no_limit()).unwrap()
            };
            let _guard = make_guard();
        }

        #[tokio::test]
        async fn async_lock_owned_guards_can_be_passed_around() {
            let make_guard = async || {
                let pool = Arc::new($lockable_type::<isize, String>::new());
                pool.async_lock_owned(5, AsyncLimit::no_limit()).await.unwrap()
            };
            let _guard = make_guard().await;
        }

        #[test]
        fn test_try_lock_owned_guards_can_be_passed_around() {
            let make_guard = || {
                let pool = Arc::new($lockable_type::<isize, String>::new());
                pool.try_lock_owned(5, SyncLimit::no_limit()).unwrap()
            };
            let guard = make_guard();
            assert!(guard.is_some());
        }

        /// Unlocking a key that a task waits for calls the waker of that task. A waker can run any code: an executor
        /// may poll the task right there, on the thread that unlocks the key, or drop it, and both use the map again.
        /// A waker can also panic. These tests do that with an [InlineTask].
        ///
        /// The scenarios run in `run_with_timeout` because the map used to call the waker while it held the mutex
        /// around the whole map. A waker that used the map again deadlocked.
        mod unlocking_a_key_that_a_task_waits_for {
            use super::*;
            use std::panic::{catch_unwind, AssertUnwindSafe};
            use $crate::tests::{run_with_timeout, InlineTask, OnWake};

            type Map = $lockable_type<isize, String>;
            type MapGuard = <Map as Lockable<isize, String>>::OwnedGuard;

            struct Outcome {
                map: Arc<Map>,
                task: Arc<InlineTask>,
                /// The message of the panic that came out of unlocking the key, if one did
                unlock_panic: Option<String>,
            }

            /// Locks key 4, gives it `value` if there is one, and makes a task wait for the key. Once the task
            /// has the lock, it calls `with_lock` and unlocks the key.
            /// Then this unlocks key 4, which wakes the task. `on_wake` is what the waker does.
            fn unlock_while_a_task_waits(
                value: Option<&str>,
                on_wake: OnWake,
                with_lock: impl FnOnce(&mut MapGuard) + Send + 'static,
            ) -> Outcome {
                let value = value.map(String::from);
                run_with_timeout(Duration::from_secs(10), move || {
                    let map = Arc::new(Map::new());
                    let mut holder = map.blocking_lock_owned(4, SyncLimit::no_limit()).unwrap();
                    if let Some(value) = value {
                        holder.insert(value);
                    }
                    let task = InlineTask::new(on_wake, {
                        let map = Arc::clone(&map);
                        async move {
                            let mut guard = map.async_lock_owned(4, AsyncLimit::no_limit()).await.unwrap();
                            with_lock(&mut guard);
                        }
                    });
                    task.poll();
                    assert!(!task.is_gone(), "The task must be waiting for the key now");

                    let unlock_panic = catch_unwind(AssertUnwindSafe(move || std::mem::drop(holder)))
                        .err()
                        .map(|payload| $crate::tests::panic_message(&*payload));
                    Outcome { map, task, unlock_panic }
                })
            }

            /// Returns what is in the map at the end. The task must be gone by then. `into_entries_unordered`
            /// panics if a key still has an entry without a value.
            fn entries_at_the_end(outcome: Outcome) -> Vec<(isize, String)> {
                assert!(outcome.task.is_gone(), "The task is still there");
                Arc::into_inner(outcome.map)
                    .expect("Somebody still has a reference to the map")
                    .into_entries_unordered()
                    .collect()
            }

            #[test]
            fn waker_polls_the_task() {
                let outcome = unlock_while_a_task_waits(None, OnWake::Poll, |_guard| {});
                assert_eq!(None, outcome.unlock_panic);
                assert_eq!(Vec::<(isize, String)>::new(), entries_at_the_end(outcome));
            }

            #[test]
            fn waker_polls_the_task_and_the_key_has_a_value() {
                let outcome = unlock_while_a_task_waits(Some("Value"), OnWake::Poll, |_guard| {});
                assert_eq!(None, outcome.unlock_panic);
                assert_eq!(vec![(4, String::from("Value"))], entries_at_the_end(outcome));
            }

            #[test]
            fn waker_polls_the_task_which_inserts_a_value() {
                let outcome = unlock_while_a_task_waits(None, OnWake::Poll, |guard| {
                    guard.insert(String::from("Value"));
                });
                assert_eq!(None, outcome.unlock_panic);
                assert_eq!(vec![(4, String::from("Value"))], entries_at_the_end(outcome));
            }

            #[test]
            fn waker_polls_the_task_which_removes_the_value() {
                let outcome = unlock_while_a_task_waits(Some("Value"), OnWake::Poll, |guard| {
                    guard.remove();
                });
                assert_eq!(None, outcome.unlock_panic);
                assert_eq!(Vec::<(isize, String)>::new(), entries_at_the_end(outcome));
            }

            #[test]
            fn waker_polls_the_task_which_panics_while_it_has_the_lock() {
                let outcome = unlock_while_a_task_waits(None, OnWake::Poll, |_guard| {
                    panic!("The task panics on purpose")
                });
                assert_eq!(Some(String::from("The task panics on purpose")), outcome.unlock_panic);
                assert_eq!(Vec::<(isize, String)>::new(), entries_at_the_end(outcome));
            }

            #[test]
            fn waker_drops_the_task() {
                let outcome = unlock_while_a_task_waits(None, OnWake::Drop, |_guard| {});
                assert_eq!(None, outcome.unlock_panic);
                assert_eq!(Vec::<(isize, String)>::new(), entries_at_the_end(outcome));
            }

            #[test]
            fn waker_drops_the_task_and_panics() {
                let outcome = unlock_while_a_task_waits(None, OnWake::DropAndPanic, |_guard| {});
                assert_eq!(Some(String::from("The waker panics on purpose")), outcome.unlock_panic);
                assert_eq!(Vec::<(isize, String)>::new(), entries_at_the_end(outcome));
            }

            #[test]
            fn waker_panics() {
                let outcome = unlock_while_a_task_waits(None, OnWake::Panic, |_guard| {});
                assert_eq!(Some(String::from("The waker panics on purpose")), outcome.unlock_panic);

                // The task wasn't polled, but the lock is its lock now
                assert!(!outcome.task.is_gone());
                outcome.task.poll();
                assert_eq!(Vec::<(isize, String)>::new(), entries_at_the_end(outcome));
            }
        }

        /// The futures returned by the `_owned` functions have a reference to the map of their own.
        /// They don't borrow the [Arc] that they were called on, so they can be spawned as tasks.
        mod owned_futures_can_be_spawned {
            use super::*;

            #[tokio::test]
            async fn async_lock_owned() {
                let map = Arc::new($lockable_type::<isize, String>::new());
                let task = tokio::spawn(map.async_lock_owned(4, AsyncLimit::no_limit()));
                let guard = task.await.unwrap().infallible_unwrap();
                assert_eq!(4, *guard.key());
                assert_eq!(vec![4], map.keys_with_entries_or_locked());
            }

            #[tokio::test]
            async fn try_lock_owned_async() {
                let map = Arc::new($lockable_type::<isize, String>::new());
                let task = tokio::spawn(map.try_lock_owned_async(4, AsyncLimit::no_limit()));
                let guard = task.await.unwrap().infallible_unwrap().expect("Nobody else has the key locked");
                assert_eq!(4, *guard.key());
                assert_eq!(vec![4], map.keys_with_entries_or_locked());
            }

            #[tokio::test]
            async fn lock_all_entries_owned() {
                let map = Arc::new($lockable_type::<isize, String>::new());
                map.async_lock(4, AsyncLimit::no_limit()).await.unwrap().insert(String::from("Value 4"));
                map.async_lock(5, AsyncLimit::no_limit()).await.unwrap().insert(String::from("Value 5"));
                let task = tokio::spawn(map.lock_all_entries_owned());
                let stream = task.await.unwrap();
                let keys: Vec<isize> = stream.map(|guard| *guard.key()).collect().await;
                $crate::tests::assert_vec_eq_unordered(vec![4, 5], keys);
            }
        }

        #[test]
        fn debug_doesnt_need_the_key_and_value_to_be_debug() {
            #[derive(PartialEq, Eq, Hash, Clone)]
            struct NotDebug;

            let map = $lockable_type::<NotDebug, NotDebug>::new();
            assert_eq!(
                format!("{} {{ map_impl: LockableMapImpl }}", stringify!($lockable_type)),
                format!("{map:?}"),
            );
        }

        fn assert_is_send(_v: impl Send) {}

        #[tokio::test]
        async fn async_lock_guards_can_be_held_across_await_points() {
            let task = async {
                let pool = $lockable_type::<isize, String>::new();
                let guard = pool.async_lock(3, AsyncLimit::no_limit()).await.unwrap();
                tokio::time::sleep(Duration::from_millis(10)).await;
                std::mem::drop(guard);
            };

            assert_is_send(task);
        }

        #[tokio::test]
        async fn async_lock_owned_guards_can_be_held_across_await_points() {
            let task = async {
                let pool = Arc::new($lockable_type::<isize, String>::new());
                let guard = pool.async_lock_owned(3, AsyncLimit::no_limit()).await.unwrap();
                tokio::time::sleep(Duration::from_millis(10)).await;
                std::mem::drop(guard);
            };

            assert_is_send(task);
        }

        #[tokio::test]
        async fn try_lock_async_guards_can_be_held_across_await_points() {
            let task = async {
                let pool = $lockable_type::<isize, String>::new();
                let guard = pool.try_lock_async(3, AsyncLimit::no_limit()).await.unwrap();
                tokio::time::sleep(Duration::from_millis(10)).await;
                std::mem::drop(guard);
            };

            assert_is_send(task);
        }

        #[tokio::test]
        async fn try_lock_owned_async_guards_can_be_held_across_await_points() {
            let task = async {
                let pool = Arc::new($lockable_type::<isize, String>::new());
                let guard = pool.try_lock_owned_async(3, AsyncLimit::no_limit()).await.unwrap();
                tokio::time::sleep(Duration::from_millis(10)).await;
                std::mem::drop(guard);
            };

            assert_is_send(task);
        }

        /// The map only accesses the keys and values in it while it holds a lock: a std mutex around the whole
        /// map, and a tokio mutex around each value. So the map, its guards, and the futures and streams of its
        /// async functions only need `K: Send` and `V: Send` to be shared with or moved to another thread.
        /// A guard hands out `&K` and `&V`, so it may only be `Sync` if `K` and `V` are.
        ///
        /// These tests check that at compile time, with key and value types that are `Send` but not `Sync`
        /// (`SendButNotSyncKey` and `Cell`). They create the futures of the locking functions and the
        /// `lock_all_entries` streams, but don't poll them.
        mod send_and_sync {
            use super::*;
            use std::cell::Cell;
            use std::num::NonZeroUsize;
            use std::rc::Rc;
            use $crate::tests::{assert_not_impl, assert_send, assert_sync, SendButNotSyncKey};

            #[test]
            fn map_of_values_that_are_send_but_not_sync() {
                let map = $lockable_type::<i64, Cell<i64>>::new();
                assert_send(&map);
                assert_sync(&map);
                let map = Arc::new(map);
                assert_send(&map);
                assert_sync(&map);
            }

            #[test]
            fn map_of_keys_that_are_send_but_not_sync() {
                let map = $lockable_type::<SendButNotSyncKey, String>::new();
                assert_send(&map);
                assert_sync(&map);
                let map = Arc::new(map);
                assert_send(&map);
                assert_sync(&map);
            }

            #[test]
            fn guards_of_values_that_are_send_but_not_sync() {
                let map = Arc::new($lockable_type::<i64, Cell<i64>>::new());
                let guard = map.blocking_lock(1, SyncLimit::no_limit()).infallible_unwrap();
                assert_send(&guard);
                std::mem::drop(guard);
                let guard = map.blocking_lock_owned(1, SyncLimit::no_limit()).infallible_unwrap();
                assert_send(&guard);

                // A guard hands out `&V`
                assert_not_impl!(<$lockable_type<i64, Cell<i64>> as Lockable<i64, Cell<i64>>>::Guard<'static>: Sync);
                assert_not_impl!(<$lockable_type<i64, Cell<i64>> as Lockable<i64, Cell<i64>>>::OwnedGuard: Sync);
            }

            #[test]
            fn guards_of_keys_that_are_send_but_not_sync() {
                let map = Arc::new($lockable_type::<SendButNotSyncKey, String>::new());
                let guard = map.blocking_lock(SendButNotSyncKey::new(1), SyncLimit::no_limit()).infallible_unwrap();
                assert_send(&guard);
                std::mem::drop(guard);
                let guard = map.blocking_lock_owned(SendButNotSyncKey::new(1), SyncLimit::no_limit()).infallible_unwrap();
                assert_send(&guard);

                // A guard hands out `&K`
                assert_not_impl!(<$lockable_type<SendButNotSyncKey, String> as Lockable<SendButNotSyncKey, String>>::Guard<'static>: Sync);
                assert_not_impl!(<$lockable_type<SendButNotSyncKey, String> as Lockable<SendButNotSyncKey, String>>::OwnedGuard: Sync);
            }

            /// An `on_evict` for [AsyncLimit::SoftLimit] that only drops the guards it gets.
            async fn drop_guards<G>(guards: Vec<G>) -> Result<(), !> {
                std::mem::drop(guards);
                Ok(())
            }

            #[tokio::test]
            async fn futures_and_streams_of_values_that_are_send_but_not_sync() {
                let map = $lockable_type::<i64, Cell<i64>>::new();
                assert_send(&map.async_lock(1, AsyncLimit::no_limit()));
                assert_send(&map.async_lock(1, AsyncLimit::SoftLimit { max_entries: NonZeroUsize::MIN, on_evict: drop_guards }));
                assert_send(&map.try_lock_async(1, AsyncLimit::no_limit()));
                assert_send(&map.try_lock_async(1, AsyncLimit::SoftLimit { max_entries: NonZeroUsize::MIN, on_evict: drop_guards }));
                assert_send(&map.lock_all_entries());
                assert_send(&map.lock_all_entries().await);

                let map = Arc::new(map);
                assert_send(&map.async_lock_owned(1, AsyncLimit::no_limit()));
                assert_send(&map.async_lock_owned(1, AsyncLimit::SoftLimit { max_entries: NonZeroUsize::MIN, on_evict: drop_guards }));
                assert_send(&map.try_lock_owned_async(1, AsyncLimit::no_limit()));
                assert_send(&map.try_lock_owned_async(1, AsyncLimit::SoftLimit { max_entries: NonZeroUsize::MIN, on_evict: drop_guards }));
                assert_send(&map.lock_all_entries_owned());
                assert_send(&map.lock_all_entries_owned().await);
            }

            #[tokio::test]
            async fn futures_and_streams_of_keys_that_are_send_but_not_sync() {
                let key = || SendButNotSyncKey::new(1);
                let map = $lockable_type::<SendButNotSyncKey, String>::new();
                assert_send(&map.async_lock(key(), AsyncLimit::no_limit()));
                assert_send(&map.async_lock(key(), AsyncLimit::SoftLimit { max_entries: NonZeroUsize::MIN, on_evict: drop_guards }));
                assert_send(&map.try_lock_async(key(), AsyncLimit::no_limit()));
                assert_send(&map.try_lock_async(key(), AsyncLimit::SoftLimit { max_entries: NonZeroUsize::MIN, on_evict: drop_guards }));
                assert_send(&map.lock_all_entries());
                assert_send(&map.lock_all_entries().await);

                let map = Arc::new(map);
                assert_send(&map.async_lock_owned(key(), AsyncLimit::no_limit()));
                assert_send(&map.async_lock_owned(key(), AsyncLimit::SoftLimit { max_entries: NonZeroUsize::MIN, on_evict: drop_guards }));
                assert_send(&map.try_lock_owned_async(key(), AsyncLimit::no_limit()));
                assert_send(&map.try_lock_owned_async(key(), AsyncLimit::SoftLimit { max_entries: NonZeroUsize::MIN, on_evict: drop_guards }));
                assert_send(&map.lock_all_entries_owned());
                assert_send(&map.lock_all_entries_owned().await);
            }

            // What must not change: With values or keys that aren't `Send`, the map isn't `Send` or `Sync`,
            // and its guards aren't `Send`.

            #[test]
            fn map_of_values_that_are_not_send_is_neither_send_nor_sync() {
                assert_not_impl!($lockable_type<i64, Rc<i64>>: Send);
                assert_not_impl!($lockable_type<i64, Rc<i64>>: Sync);
                assert_not_impl!(<$lockable_type<i64, Rc<i64>> as Lockable<i64, Rc<i64>>>::Guard<'static>: Send);
                assert_not_impl!(<$lockable_type<i64, Rc<i64>> as Lockable<i64, Rc<i64>>>::OwnedGuard: Send);
            }

            #[test]
            fn map_of_keys_that_are_not_send_is_neither_send_nor_sync() {
                assert_not_impl!($lockable_type<Rc<i64>, String>: Send);
                assert_not_impl!($lockable_type<Rc<i64>, String>: Sync);
                assert_not_impl!(<$lockable_type<Rc<i64>, String> as Lockable<Rc<i64>, String>>::Guard<'static>: Send);
                assert_not_impl!(<$lockable_type<Rc<i64>, String> as Lockable<Rc<i64>, String>>::OwnedGuard: Send);
            }
        }

        /// A guard doesn't contain the value, the value stays in the entry of the map. So whether a guard is
        /// [Unpin] doesn't depend on the value type. This checks that at compile time, with a value type that isn't.
        #[test]
        fn guards_of_values_that_are_not_unpin_are_unpin() {
            use std::marker::PhantomPinned;
            use $crate::tests::assert_unpin;

            let map = Arc::new($lockable_type::<i64, PhantomPinned>::new());
            let guard = map.blocking_lock(1, SyncLimit::no_limit()).infallible_unwrap();
            assert_unpin(&guard);
            std::mem::drop(guard);
            let guard = map.blocking_lock_owned(1, SyncLimit::no_limit()).infallible_unwrap();
            assert_unpin(&guard);
        }

        /// The futures of `try_lock_async` and `try_lock_owned_async` can be `UnwindSafe`, and are for the types
        /// here, so that they can be used with `FutureExt::catch_unwind`. A `&mut` that lives across an `.await`
        /// in them would take that away. This is checked at compile time, the futures don't get polled.
        #[test]
        fn futures_of_try_lock_async_are_unwind_safe() {
            use $crate::tests::assert_unwind_safe;

            let map = Arc::new($lockable_type::<i64, String>::new());
            assert_unwind_safe(&map.try_lock_async(1, AsyncLimit::no_limit()));
            assert_unwind_safe(&map.try_lock_owned_async(1, AsyncLimit::no_limit()));
        }
    }
}
