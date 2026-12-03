//! Tests for [LockPool]: locking with each of its locking functions, `num_locked` and `locked_keys`,
//! waiting for a key that another thread or task has locked, and dropping a pending `async_lock`.
//!
//! They only use the public API of [LockPool], and of its guards only the key and dropping them.

use lockable::{LockPool, Lockable};
use std::fmt::Debug;
use std::sync::Arc;
use std::sync::mpsc::{self, RecvTimeoutError};
use std::task::Poll;
use std::thread;
use std::time::Duration;

type PoolGuard<'a> = <LockPool<isize> as Lockable<isize, ()>>::Guard<'a>;

/// Asserts that both vectors have the same entries but they may have a different order
fn assert_vec_eq_unordered<T: Ord + Eq + Debug>(mut lhs: Vec<T>, mut rhs: Vec<T>) {
    lhs.sort();
    rhs.sort();
    assert_eq!(lhs, rhs);
}

/// Runs `scenario` on its own thread and returns its result.
///
/// If the scenario doesn't finish within `timeout`, this panics and leaves the thread behind,
/// so that a lock that never gets handed over makes the test fail instead of blocking the test run.
fn run_with_timeout<T: Send + 'static>(
    timeout: Duration,
    scenario: impl FnOnce() -> T + Send + 'static,
) -> T {
    let (sender, receiver) = mpsc::channel();
    thread::spawn(move || {
        // Sending can only fail if the receiver already ran into the timeout and is gone
        let _ = sender.send(scenario());
    });
    match receiver.recv_timeout(timeout) {
        Ok(result) => result,
        Err(RecvTimeoutError::Timeout) => {
            panic!("The scenario didn't finish within {timeout:?}, it is probably deadlocked")
        }
        Err(RecvTimeoutError::Disconnected) => panic!("The scenario panicked"),
    }
}

/// Checks that `guard`, a guard for key 4 and the only lock in `pool`, keeps key 4 locked until it gets dropped
fn check_key_4_is_locked_until_the_guard_is_dropped(pool: &LockPool<isize>, guard: PoolGuard<'_>) {
    assert_eq!(4, *guard.key());
    assert_eq!(1, pool.num_locked());
    assert_eq!(vec![4], pool.locked_keys());
    assert!(pool.try_lock(4).is_none(), "Key 4 could be locked twice");

    // Other keys aren't locked
    assert!(pool.try_lock(5).is_some(), "Key 5 is locked");
    assert_eq!(1, pool.num_locked());
    assert_eq!(vec![4], pool.locked_keys());

    std::mem::drop(guard);
    assert_eq!(0, pool.num_locked());
    assert_eq!(Vec::<isize>::new(), pool.locked_keys());
    assert!(pool.try_lock(4).is_some(), "Key 4 is still locked");
}

#[test]
fn blocking_lock_locks_the_key_until_the_guard_is_dropped() {
    let pool = LockPool::<isize>::new();
    let guard = pool.blocking_lock(4);
    check_key_4_is_locked_until_the_guard_is_dropped(&pool, guard);
}

#[test]
fn try_lock_locks_the_key_until_the_guard_is_dropped() {
    let pool = LockPool::<isize>::new();
    let guard = pool.try_lock(4).expect("Key 4 is locked");
    check_key_4_is_locked_until_the_guard_is_dropped(&pool, guard);
}

#[tokio::test]
async fn async_lock_locks_the_key_until_the_guard_is_dropped() {
    let pool = LockPool::<isize>::new();
    let guard = pool.async_lock(4).await;
    check_key_4_is_locked_until_the_guard_is_dropped(&pool, guard);
}

#[test]
fn num_locked_and_locked_keys_count_the_locked_keys() {
    let pool = LockPool::<isize>::new();
    assert_eq!(0, pool.num_locked());
    assert_eq!(Vec::<isize>::new(), pool.locked_keys());

    let guard4 = pool.blocking_lock(4);
    let guard5 = pool.try_lock(5).expect("Key 5 is locked");
    let guard6 = futures::executor::block_on(pool.async_lock(6));
    assert_eq!(3, pool.num_locked());
    assert_vec_eq_unordered(vec![4, 5, 6], pool.locked_keys());

    // A try_lock that fails doesn't change them
    assert!(pool.try_lock(5).is_none(), "Key 5 could be locked twice");
    assert_eq!(3, pool.num_locked());
    assert_vec_eq_unordered(vec![4, 5, 6], pool.locked_keys());

    std::mem::drop(guard5);
    assert_eq!(2, pool.num_locked());
    assert_vec_eq_unordered(vec![4, 6], pool.locked_keys());

    std::mem::drop(guard4);
    assert_eq!(1, pool.num_locked());
    assert_eq!(vec![6], pool.locked_keys());

    std::mem::drop(guard6);
    assert_eq!(0, pool.num_locked());
    assert_eq!(Vec::<isize>::new(), pool.locked_keys());
}

#[test]
fn blocking_lock_waits_until_another_thread_unlocks_the_key() {
    run_with_timeout(Duration::from_secs(60), || {
        let pool = Arc::new(LockPool::<isize>::new());
        let guard = pool.blocking_lock(4);

        let (locked_sender, locked_receiver) = mpsc::channel();
        let (unlock_sender, unlock_receiver) = mpsc::channel::<()>();
        let other_thread = thread::spawn({
            let pool = Arc::clone(&pool);
            move || {
                let guard = pool.blocking_lock(4);
                locked_sender.send(*guard.key()).unwrap();
                // Keep the lock until the test is done looking at it
                unlock_receiver.recv().unwrap();
                std::mem::drop(guard);
            }
        });

        // The other thread doesn't get the lock while this thread has it
        assert_eq!(
            Err(RecvTimeoutError::Timeout),
            locked_receiver.recv_timeout(Duration::from_millis(500)),
            "The other thread didn't wait for the lock",
        );
        assert_eq!(vec![4], pool.locked_keys());

        // When this thread unlocks the key, the other thread gets the lock
        std::mem::drop(guard);
        assert_eq!(
            Ok(4),
            locked_receiver.recv_timeout(Duration::from_secs(10)),
            "The other thread didn't get the lock",
        );
        assert_eq!(1, pool.num_locked());
        assert_eq!(vec![4], pool.locked_keys());
        assert!(
            pool.try_lock(4).is_none(),
            "The other thread has the lock, but key 4 could be locked"
        );

        unlock_sender.send(()).unwrap();
        other_thread.join().unwrap();
        assert_eq!(0, pool.num_locked());
        assert_eq!(Vec::<isize>::new(), pool.locked_keys());
        assert!(pool.try_lock(4).is_some(), "Key 4 is still locked");
    });
}

#[tokio::test]
async fn async_lock_waits_until_another_task_unlocks_the_key() {
    let pool = Arc::new(LockPool::<isize>::new());
    let guard = pool.async_lock(4).await;

    let (locked_sender, mut locked_receiver) = tokio::sync::mpsc::unbounded_channel();
    let (unlock_sender, unlock_receiver) = tokio::sync::oneshot::channel::<()>();
    let other_task = tokio::spawn({
        let pool = Arc::clone(&pool);
        async move {
            let guard = pool.async_lock(4).await;
            locked_sender.send(*guard.key()).unwrap();
            // Keep the lock until the test is done looking at it
            unlock_receiver.await.unwrap();
            std::mem::drop(guard);
        }
    });

    // The other task doesn't get the lock while this task has it
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert_eq!(
        Err(tokio::sync::mpsc::error::TryRecvError::Empty),
        locked_receiver.try_recv(),
        "The other task didn't wait for the lock",
    );
    assert_eq!(vec![4], pool.locked_keys());

    // When this task unlocks the key, the other task gets the lock
    std::mem::drop(guard);
    let locked_key = tokio::time::timeout(Duration::from_secs(10), locked_receiver.recv())
        .await
        .expect("The other task didn't get the lock");
    assert_eq!(Some(4), locked_key);
    assert_eq!(1, pool.num_locked());
    assert_eq!(vec![4], pool.locked_keys());
    assert!(
        pool.try_lock(4).is_none(),
        "The other task has the lock, but key 4 could be locked"
    );

    unlock_sender.send(()).unwrap();
    other_task.await.unwrap();
    assert_eq!(0, pool.num_locked());
    assert_eq!(Vec::<isize>::new(), pool.locked_keys());
    assert!(pool.try_lock(4).is_some(), "Key 4 is still locked");
}

#[tokio::test]
async fn async_lock_gets_the_lock_when_the_key_gets_unlocked() {
    let pool = LockPool::<isize>::new();
    let guard = pool.async_lock(4).await;

    let mut waiter = Box::pin(pool.async_lock(4));
    assert!(futures::poll!(waiter.as_mut()).is_pending());

    // Unlocking the key hands the lock over to the waiter. Nobody else can take it in the meantime.
    std::mem::drop(guard);
    assert!(
        pool.try_lock(4).is_none(),
        "Key 4 could be locked although the waiter was first in line"
    );
    assert_eq!(vec![4], pool.locked_keys());

    let Poll::Ready(guard) = futures::poll!(waiter.as_mut()) else {
        panic!("The waiter didn't get the lock");
    };
    assert_eq!(4, *guard.key());
    assert_eq!(1, pool.num_locked());

    std::mem::drop(guard);
    assert_eq!(0, pool.num_locked());
    assert_eq!(Vec::<isize>::new(), pool.locked_keys());
}

/// A pending `async_lock` that gets dropped must not leave anything behind. The case where it gets dropped after the
/// key got unlocked is a unit test in `src/lockpool.rs`, `dropping_a_pending_async_lock_after_the_key_got_unlocked`.
mod dropping_a_pending_async_lock {
    use super::*;

    #[tokio::test]
    async fn while_the_key_is_still_locked() {
        let pool = LockPool::<isize>::new();
        let guard = pool.async_lock(4).await;

        let mut waiter = Box::pin(pool.async_lock(4));
        assert!(futures::poll!(waiter.as_mut()).is_pending());

        // The waiter gives up while the key is still locked
        std::mem::drop(waiter);
        assert_eq!(1, pool.num_locked());
        assert_eq!(vec![4], pool.locked_keys());

        // So when the key gets unlocked, nobody has it locked
        std::mem::drop(guard);
        assert_eq!(0, pool.num_locked());
        assert_eq!(Vec::<isize>::new(), pool.locked_keys());
        assert!(pool.try_lock(4).is_some(), "Key 4 is still locked");
    }

    #[tokio::test]
    async fn then_the_next_waiter_gets_the_lock() {
        let pool = LockPool::<isize>::new();
        let guard = pool.async_lock(4).await;

        let mut waiter1 = Box::pin(pool.async_lock(4));
        assert!(futures::poll!(waiter1.as_mut()).is_pending());
        let mut waiter2 = Box::pin(pool.async_lock(4));
        assert!(futures::poll!(waiter2.as_mut()).is_pending());

        // The first waiter gives up, so when the key gets unlocked, the lock goes to the second waiter
        std::mem::drop(waiter1);
        std::mem::drop(guard);
        let Poll::Ready(guard) = futures::poll!(waiter2.as_mut()) else {
            panic!("The second waiter didn't get the lock");
        };
        assert_eq!(4, *guard.key());
        assert_eq!(vec![4], pool.locked_keys());

        std::mem::drop(guard);
        assert_eq!(0, pool.num_locked());
        assert_eq!(Vec::<isize>::new(), pool.locked_keys());
    }
}
