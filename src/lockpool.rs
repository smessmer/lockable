use std::fmt::{self, Debug};
use std::hash::Hash;

use super::guard::Guard;
use super::limit::{AsyncLimit, SyncLimit};
use super::lockable_hash_map::{LockableHashMap, LockableHashMapConfig};
use super::lockable_map_impl::LockableMapImpl;
use super::lockable_trait::Lockable;
use super::utils::never::InfallibleUnwrap;

/// A pool of locks where individual locks can be locked/unlocked by key.
/// It initially considers all keys as "unlocked", but they can be locked
/// and if a second thread tries to acquire a lock for the same key, they will have to wait.
///
/// ```
/// use lockable::LockPool;
///
/// let pool = LockPool::new();
/// # tokio::runtime::Runtime::new().unwrap().block_on(async {
/// let guard1 = pool.async_lock(4).await;
/// let guard2 = pool.async_lock(5).await;
///
/// // This next line would cause a deadlock or panic because `4` is already locked on this thread
/// // let guard3 = pool.async_lock(4).await;
///
/// // After dropping the corresponding guard, we can lock it again
/// std::mem::drop(guard1);
/// let guard3 = pool.async_lock(4).await;
/// # Ok::<(), !>(())}).unwrap();
/// ```
///
/// You can use an arbitrary type to index locks by, as long as that type implements [PartialEq] + [Eq] + [Hash] + [Clone].
///
/// ```
/// use lockable::LockPool;
///
/// #[derive(PartialEq, Eq, Hash, Clone)]
/// struct CustomLockKey(u32);
///
/// let pool = LockPool::new();
/// # tokio::runtime::Runtime::new().unwrap().block_on(async {
/// let guard = pool.async_lock(CustomLockKey(4)).await;
/// # Ok::<(), !>(())}).unwrap();
/// ```
///
/// It is a logic error for a key to be modified in such a way that its hash, as determined by the [Hash] trait,
/// or its equality, as determined by the [Eq] trait, changes while it is in the pool, in a guard, or in a
/// locking call that hasn't finished. This is normally only possible through [Cell](std::cell::Cell),
/// [RefCell](std::cell::RefCell), global state, I/O, or unsafe code. It is also a logic error for [Clone] to
/// return a key that isn't equal to the one it was called on. Each guard has its own key, separate from the one
/// in the pool: [LockPoolGuard::key] returns a reference to the guard's key, and what the guard does when it
/// gets dropped depends on that key.
///
/// The behavior resulting from such a logic error is not specified, but it will not be undefined behavior.
/// It isn't limited to the lock of that key: the pool can forget that another key is locked, and then let a
/// second caller lock that key at the same time. This could also include panics, after which every call on
/// the pool panics as well, incorrect results such as a key that is counted as locked but isn't, aborts,
/// memory leaks, and non-termination.
///
/// Under the hood, a [LockPool] is a [LockableHashMap] with `()` as a value type, i.e. `LockPool<K>` is just a wrapper
/// around `LockableHashMap<K, ()>` with a simpler API. If you need more complex functionalities, please look at
/// [LockableHashMap].
///
/// A guard of a [LockPool] only holds the lock for its key. Unlike a guard of a [LockableHashMap], it has no value
/// that could be read, inserted or removed:
///
/// ```compile_fail,E0599
/// use lockable::LockPool;
///
/// let pool = LockPool::new();
/// let mut guard = pool.blocking_lock(4);
/// guard.insert(());
/// ```
pub struct LockPool<K>
where
    K: Eq + PartialEq + Hash + Clone,
{
    map: LockableHashMap<K, ()>,
}

impl<K> Lockable<K, ()> for LockPool<K>
where
    K: Eq + PartialEq + Hash + Clone,
{
    /// The guard returned by [LockPool::blocking_lock], [LockPool::try_lock] and [LockPool::async_lock],
    /// see [LockPoolGuard].
    type Guard<'a>
        = LockPoolGuard<'a, K>
    where
        K: 'a;

    // Owned locking functions would need a guard type of their own that wraps the owned guard of the
    // map, as LockPoolGuard does for the borrowed one, so that they don't hand out its value API.
    /// [LockPool] has no functions that return an owned guard, so this is the never type `!`.
    type OwnedGuard = !;

    /// The functions of [LockPool] don't take a limit, so this is the never type `!`.
    type SyncLimit<'a, OnEvictFn, E>
        = !
    where
        OnEvictFn: FnMut(Vec<Self::Guard<'a>>) -> Result<(), E>,
        K: 'a;

    /// The functions of [LockPool] don't take a limit, so this is the never type `!`.
    type SyncLimitOwned<OnEvictFn, E>
        = !
    where
        OnEvictFn: FnMut(Vec<Self::OwnedGuard>) -> Result<(), E>;

    /// The functions of [LockPool] don't take a limit, so this is the never type `!`.
    type AsyncLimit<'a, OnEvictFn, E, F>
        = !
    where
        F: Future<Output = Result<(), E>>,
        OnEvictFn: FnMut(Vec<Self::Guard<'a>>) -> F,
        K: 'a;

    /// The functions of [LockPool] don't take a limit, so this is the never type `!`.
    type AsyncLimitOwned<OnEvictFn, E, F>
        = !
    where
        F: Future<Output = Result<(), E>>,
        OnEvictFn: FnMut(Vec<Self::OwnedGuard>) -> F;
}

impl<K> LockPool<K>
where
    K: Eq + PartialEq + Hash + Clone,
{
    /// Create a new lock pool with no locked keys.
    ///
    /// Examples
    /// -----
    /// ```
    /// use lockable::LockPool;
    ///
    /// let pool = LockPool::new();
    /// # tokio::runtime::Runtime::new().unwrap().block_on(async {
    /// let guard = pool.async_lock(4).await;
    /// # Ok::<(), !>(())}).unwrap();
    /// ```
    #[inline]
    pub fn new() -> Self {
        Self {
            map: LockableHashMap::new(),
        }
    }

    /// Return the number of locked keys in the pool.
    /// A key that several calls wanted to lock at the same time can still be counted for a moment after
    /// the last of them has unlocked it.
    ///
    /// Examples
    /// -----
    /// ```
    /// use lockable::LockPool;
    ///
    /// # tokio::runtime::Runtime::new().unwrap().block_on(async {
    /// let pool = LockPool::new();
    ///
    /// // Lock two entries
    /// let guard1 = pool
    ///     .async_lock(4)
    ///     .await;
    /// let guard2 = pool
    ///     .async_lock(5)
    ///     .await;
    ///
    /// // Now we have two locked entries
    /// assert_eq!(2, pool.num_locked());
    /// # Ok::<(), !>(())}).unwrap();
    /// ```
    #[inline]
    pub fn num_locked(&self) -> usize {
        self.map.num_entries_or_locked()
    }

    /// Lock a key and return a [LockPoolGuard] for it.
    ///
    /// Locking a key prevents any other threads from locking the same key.
    /// If the lock with this key is currently locked by a different thread, then the current thread blocks until it becomes available.
    /// Upon returning, the thread is the only thread with the lock held. A RAII guard is returned to allow scoped unlock
    /// of the lock. When the guard goes out of scope, the lock will be unlocked.
    ///
    /// Don't call this function from async code, use [LockPool::async_lock] there. A call from async code doesn't
    /// reliably panic, see below. When it has to wait and doesn't panic, it blocks a thread of the async runtime.
    ///
    /// The exact behavior on locking a lock in the thread which already holds the lock is left unspecified.
    /// However, this function will not return on the second call (it might panic or deadlock, for example).
    ///
    /// Panics
    /// -----
    /// - This function might panic when called if the lock is already held by the current thread.
    /// - Called from async code that runs on a tokio runtime (in a task, or in a future that `Runtime::block_on` runs),
    ///   this function panics if the key has an entry in the [LockableHashMap] that the pool is built on, because it then
    ///   locks the entry with [tokio::sync::Mutex::blocking_lock_owned], which panics there. A key has an entry while it
    ///   is locked and while other calls wait for it, and it can still have one for a moment after that. For a key
    ///   without an entry, the function creates the entry and locks it without waiting, and doesn't panic. Under other
    ///   async runtimes, it doesn't panic.
    ///
    /// Examples
    /// -----
    /// ```
    /// use lockable::LockPool;
    ///
    /// # (|| {
    /// let pool = LockPool::new();
    /// let guard1 = pool.blocking_lock(4);
    /// let guard2 = pool.blocking_lock(5);
    ///
    /// // This next line would cause a deadlock or panic because `4` is already locked on this thread
    /// // let guard3 = pool.blocking_lock(4);
    ///
    /// // After dropping the corresponding guard, we can lock it again
    /// std::mem::drop(guard1);
    /// let guard3 = pool.blocking_lock(4);
    /// # Ok::<(), !>(())})().unwrap();
    /// ```
    #[inline]
    pub fn blocking_lock(&self, key: K) -> <Self as Lockable<K, ()>>::Guard<'_> {
        LockPoolGuard::new(
            self.map
                .blocking_lock(key, SyncLimit::no_limit())
                .infallible_unwrap(),
        )
    }

    // TOOD Add this
    // /// Lock a key and return a guard for it.
    // ///
    // /// This is identical to [LockPool::blocking_lock], please see documentation for that function for more information.
    // /// But different to [LockPool::blocking_lock], [LockPool::blocking_lock_owned] works on an `Arc<LockPool>`
    // /// instead of a [LockPool] and returns a [Lockable::OwnedGuard] that binds its lifetime to the [LockPool] in that [Arc].
    // /// Such a [Lockable::OwnedGuard] can be more easily moved around than the [Lockable::Guard] returned by [LockPool::blocking_lock].
    // ///
    // /// Examples
    // /// -----
    // /// ```
    // /// use lockable::LockPool;
    // /// use std::sync::Arc;
    // ///
    // /// # (|| {
    // /// let pool = Arc::new(LockPool::new());
    // /// let guard1 = pool.blocking_lock_owned(4);
    // /// let guard2 = pool.blocking_lock_owned(5);
    // ///
    // /// // This next line would cause a deadlock or panic because `4` is already locked on this thread
    // /// // let guard3 = pool.blocking_lock_owned(4);
    // ///
    // /// // After dropping the corresponding guard, we can lock it again
    // /// std::mem::drop(guard1);
    // /// let guard3 = pool.blocking_lock_owned(4);
    // /// # Ok::<(), !>(())})().unwrap();
    // /// ```
    // #[inline]
    // pub fn blocking_lock_owned(self: &Arc<Self>, key: K) -> <Self as Lockable<K, ()>>::OwnedGuard {
    //     self.map
    //         .blocking_lock_owned(key, SyncLimit::no_limit())
    //         .infallible_unwrap()
    // }

    /// Attempts to acquire the lock with the given key and to return a [LockPoolGuard] for it.
    /// Locking a key prevents any other threads or tasks from locking the same key.
    ///
    /// If the lock could not be acquired because it is already locked, then [None] is returned. Otherwise, a RAII guard is returned.
    /// The lock will be unlocked when the guard is dropped.
    ///
    /// This function does not block and can be used from both async and non-async contexts.
    ///
    /// Examples
    /// -----
    /// ```
    /// use lockable::LockPool;
    ///
    /// # (|| {
    /// let pool = LockPool::new();
    /// let guard1 = pool.blocking_lock(4);
    /// let guard2 = pool.blocking_lock(5);
    ///
    /// // This next line cannot acquire the lock because `4` is already locked on this thread
    /// let guard3 = pool.try_lock(4);
    /// assert!(guard3.is_none());
    ///
    /// // After dropping the corresponding guard, we can lock it again
    /// std::mem::drop(guard1);
    /// let guard3 = pool.try_lock(4);
    /// assert!(guard3.is_some());
    /// # Ok::<(), !>(())})().unwrap();
    /// ```
    #[inline]
    pub fn try_lock(&self, key: K) -> Option<<Self as Lockable<K, ()>>::Guard<'_>> {
        self.map
            .try_lock(key, SyncLimit::no_limit())
            .infallible_unwrap()
            .map(LockPoolGuard::new)
    }

    // TODO Add this
    // /// Attempts to acquire the lock with the given key.
    // ///
    // /// This is identical to [LockPool::try_lock], please see documentation for that function for more information.
    // /// But different to [LockPool::try_lock], [LockPool::try_lock_owned] works on an `Arc<LockPool>`
    // /// instead of a [LockPool] and returns a [Lockable::OwnedGuard] that binds its lifetime to the [LockPool] in that [Arc].
    // /// Such a [Lockable::OwnedGuard] can be more easily moved around than the [Lockable::Guard] returned by [LockPool::try_lock].
    // ///
    // /// Examples
    // /// -----
    // /// ```
    // /// use lockable::LockPool;
    // /// use std::sync::Arc;
    // ///
    // /// # (||{
    // /// let pool = Arc::new(LockPool::new());
    // /// let guard1 = pool.blocking_lock(4);
    // /// let guard2 = pool.blocking_lock(5);
    // ///
    // /// // This next line cannot acquire the lock because `4` is already locked on this thread
    // /// let guard3 = pool.try_lock_owned(4);
    // /// assert!(guard3.is_none());
    // ///
    // /// // After dropping the corresponding guard, we can lock it again
    // /// std::mem::drop(guard1);
    // /// let guard3 = pool.try_lock_owned(4);
    // /// assert!(guard3.is_some());
    // /// # Ok::<(), !>(())})().unwrap();
    // /// ```
    // #[inline]
    // pub fn try_lock_owned(
    //     self: &Arc<Self>,
    //     key: K,
    // ) -> Option<<Self as Lockable<K, ()>>::OwnedGuard> {
    //     self.map
    //         .try_lock_owned(key, SyncLimit::no_limit())
    //         .infallible_unwrap()
    // }

    /// Lock a key and return a [LockPoolGuard] for it.
    ///
    /// Locking a key prevents any other tasks from locking the same key.
    ///
    /// If the lock with this key is currently locked by a different task, then the current tasks `await`s until it becomes available.
    /// Upon returning, the task is the only task with the lock held. A RAII guard is returned to allow scoped unlock
    /// of the lock. When the guard goes out of scope, the lock will be unlocked.
    ///
    /// Examples
    /// -----
    /// ```
    /// use lockable::LockPool;
    ///
    /// # tokio::runtime::Runtime::new().unwrap().block_on(async {
    /// let pool = LockPool::new();
    /// let guard1 = pool.async_lock(4).await;
    /// let guard2 = pool.async_lock(5).await;
    ///
    /// // This next line would cause a deadlock or panic because `4` is already locked on this thread
    /// // let guard3 = pool.async_lock(4).await;
    ///
    /// // After dropping the corresponding guard, we can lock it again
    /// std::mem::drop(guard1);
    /// let guard3 = pool.async_lock(4).await;
    /// # Ok::<(), !>(())}).unwrap();
    /// ```
    #[inline]
    pub async fn async_lock(&self, key: K) -> <Self as Lockable<K, ()>>::Guard<'_> {
        LockPoolGuard::new(
            self.map
                .async_lock(key, AsyncLimit::no_limit())
                .await
                .infallible_unwrap(),
        )
    }

    // TODO Add this
    // /// Lock a key and return a guard for it.
    // ///
    // /// This is identical to [LockPool::async_lock], please see documentation for that function for more information.
    // /// But different to [LockPool::async_lock], [LockPool::async_lock_owned] works on an `Arc<LockPool>`
    // /// instead of a [LockPool] and returns a [Lockable::OwnedGuard] that binds its lifetime to the [LockPool] in that [Arc].
    // /// Such a [Lockable::OwnedGuard] can be more easily moved around than the [Lockable::Guard] returned by [LockPool::async_lock].
    // ///
    // /// Examples
    // /// -----
    // /// ```
    // /// use lockable::LockPool;
    // /// use std::sync::Arc;
    // ///
    // /// # tokio::runtime::Runtime::new().unwrap().block_on(async {
    // /// let pool = Arc::new(LockPool::new());
    // /// let guard1 = pool
    // ///     .async_lock_owned(4)
    // ///     .await;
    // /// let guard2 = pool
    // ///     .async_lock_owned(5)
    // ///     .await;
    // ///
    // /// // This next line would cause a deadlock or panic because `4` is already locked on this thread
    // /// // let guard3 = pool.async_lock_owned(4).await;
    // ///
    // /// // After dropping the corresponding guard, we can lock it again
    // /// std::mem::drop(guard1);
    // /// let guard3 = pool
    // ///     .async_lock_owned(4)
    // ///     .await;
    // /// # Ok::<(), !>(())}).unwrap();
    // /// ```
    // #[inline]
    // pub async fn async_lock_owned(
    //     self: &Arc<Self>,
    //     key: K,
    // ) -> <Self as Lockable<K, ()>>::OwnedGuard {
    //     self.map
    //         .async_lock_owned(key, AsyncLimit::no_limit())
    //         .await
    //         .infallible_unwrap()
    // }

    /// Returns all of the keys that are currently locked.
    /// A key that several calls wanted to lock at the same time can still be listed for a moment after
    /// the last of them has unlocked it.
    ///
    /// This function has a high performance cost because it needs to lock the whole
    /// map to get a consistent snapshot and clone all the keys.
    ///
    /// Examples
    /// -----
    /// ```
    /// use lockable::LockPool;
    ///
    /// # tokio::runtime::Runtime::new().unwrap().block_on(async {
    /// let pool = LockPool::new();
    ///
    /// // Lock two keys
    /// let guard1 = pool
    ///     .async_lock(4)
    ///     .await;
    /// let guard2 = pool
    ///     .async_lock(5)
    ///     .await;
    ///
    /// let keys: Vec<i64> = pool.locked_keys();
    ///
    /// // `keys` now contains both keys
    /// assert_eq!(2, keys.len());
    /// assert!(keys.contains(&4));
    /// assert!(keys.contains(&5));
    /// # Ok::<(), !>(())}).unwrap();
    /// ```
    #[inline]
    pub fn locked_keys(&self) -> Vec<K> {
        self.map.keys_with_entries_or_locked()
    }
}

impl<K> Default for LockPool<K>
where
    K: Eq + PartialEq + Hash + Clone,
{
    fn default() -> Self {
        Self::new()
    }
}

// Not derived: `#[derive(Debug)]` would require `K: Debug`, but the output doesn't show any keys.
// The output is the same as that of a derived implementation.
impl<K> Debug for LockPool<K>
where
    K: Eq + PartialEq + Hash + Clone,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LockPool").field("map", &self.map).finish()
    }
}

/// A RAII implementation of a scoped lock for a key in a [LockPool]. When this instance is dropped (falls out of scope),
/// the key will be unlocked.
///
/// This is the guard type of [LockPool], `<LockPool<K> as Lockable<K, ()>>::Guard<'a>`. It is returned by
/// [LockPool::blocking_lock], [LockPool::try_lock] and [LockPool::async_lock]. While it exists, its key
/// is counted by [LockPool::num_locked] and listed by [LockPool::locked_keys].
///
/// It only holds the lock. Unlike a [Guard](crate::Guard) of a [LockableHashMap], it has no value.
#[must_use = "if unused the Mutex will immediately unlock"]
pub struct LockPoolGuard<'a, K>
where
    K: Eq + PartialEq + Hash + Clone + 'a,
{
    // This is `<LockableHashMap<K, ()> as Lockable<K, ()>>::Guard<'a>` written out. With the projection as its
    // field type, this struct would be invariant in 'a, but it should be covariant in 'a like the guard of the
    // map. `new` takes the projection, so this doesn't compile if the two types ever differ.
    guard: Guard<K, (), LockableHashMapConfig, &'a LockableMapImpl<K, (), LockableHashMapConfig>>,
}

impl<'a, K> LockPoolGuard<'a, K>
where
    K: Eq + PartialEq + Hash + Clone + 'a,
{
    #[inline]
    fn new(guard: <LockableHashMap<K, ()> as Lockable<K, ()>>::Guard<'a>) -> Self {
        Self { guard }
    }

    /// Returns the key that was locked with this guard.
    ///
    /// This is the guard's own key, not the one in the pool. Modifying it through this reference in such a way
    /// that its hash or its equality changes, which takes interior mutability, is a logic error, see [LockPool].
    ///
    /// Examples
    /// -----
    /// ```
    /// use lockable::LockPool;
    ///
    /// # tokio::runtime::Runtime::new().unwrap().block_on(async {
    /// let pool = LockPool::<i64>::new();
    /// let guard = pool.async_lock(4).await;
    ///
    /// assert_eq!(4, *guard.key());
    /// # Ok::<(), !>(())}).unwrap();
    /// ```
    #[inline]
    pub fn key(&self) -> &K {
        self.guard.key()
    }
}

impl<'a, K> Debug for LockPoolGuard<'a, K>
where
    K: Eq + PartialEq + Hash + Clone + Debug + 'a,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Same output as the guards of the maps
        Debug::fmt(&self.guard, f)
    }
}

// TODO More tests for `LockPool`
#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::assert_vec_eq_unordered;
    use std::time::Duration;

    type PoolGuard<'a> = <LockPool<isize> as Lockable<isize, ()>>::Guard<'a>;

    /// Checks what users of a [LockPool] rely on, given two guards of `pool` for the keys 4 and 5:
    /// While a guard exists, its key counts as locked and can't be locked again.
    /// Dropping the guard unlocks the key, and then it doesn't count as locked anymore.
    fn check_guards_for_4_and_5(
        pool: &LockPool<isize>,
        guard4: PoolGuard<'_>,
        guard5: PoolGuard<'_>,
    ) {
        assert_eq!(4, *guard4.key());
        assert_eq!(5, *guard5.key());
        assert_eq!(2, pool.num_locked());
        assert_vec_eq_unordered(vec![4, 5], pool.locked_keys());
        assert!(pool.try_lock(4).is_none());
        assert!(pool.try_lock(5).is_none());

        std::mem::drop(guard4);
        assert_eq!(1, pool.num_locked());
        assert_eq!(vec![5], pool.locked_keys());
        assert!(pool.try_lock(5).is_none());

        std::mem::drop(guard5);
        assert_eq!(0, pool.num_locked());
        assert_eq!(Vec::<isize>::new(), pool.locked_keys());

        // Both keys can be locked again
        let guard4 = pool.try_lock(4).expect("Key 4 should be unlocked");
        let guard5 = pool.try_lock(5).expect("Key 5 should be unlocked");
        assert_eq!(2, pool.num_locked());
        std::mem::drop(guard4);
        std::mem::drop(guard5);
        assert_eq!(0, pool.num_locked());
    }

    #[test]
    fn blocking_lock_locks_until_the_guard_is_dropped() {
        let pool = LockPool::<isize>::new();
        assert_eq!(0, pool.num_locked());
        let guard4 = pool.blocking_lock(4);
        let guard5 = pool.blocking_lock(5);
        check_guards_for_4_and_5(&pool, guard4, guard5);
    }

    #[test]
    fn try_lock_locks_until_the_guard_is_dropped() {
        let pool = LockPool::<isize>::new();
        assert_eq!(0, pool.num_locked());
        let guard4 = pool.try_lock(4).expect("Key 4 should be unlocked");
        let guard5 = pool.try_lock(5).expect("Key 5 should be unlocked");
        check_guards_for_4_and_5(&pool, guard4, guard5);
    }

    #[tokio::test]
    async fn async_lock_locks_until_the_guard_is_dropped() {
        let pool = LockPool::<isize>::new();
        assert_eq!(0, pool.num_locked());
        let guard4 = pool.async_lock(4).await;
        let guard5 = pool.async_lock(5).await;
        check_guards_for_4_and_5(&pool, guard4, guard5);
    }

    #[tokio::test]
    async fn async_lock_waits_until_the_key_is_unlocked() {
        let pool = LockPool::<isize>::new();
        let guard = pool.async_lock(4).await;

        let mut waiter = Box::pin(pool.async_lock(4));
        assert!(futures::poll!(waiter.as_mut()).is_pending());
        assert_eq!(1, pool.num_locked());
        assert_eq!(vec![4], pool.locked_keys());

        // Unlocking passes the lock on to the waiter
        std::mem::drop(guard);
        let guard = tokio::time::timeout(Duration::from_secs(10), waiter)
            .await
            .expect("async_lock should get the lock once the key is unlocked");
        assert_eq!(4, *guard.key());
        assert_eq!(1, pool.num_locked());
        assert_eq!(vec![4], pool.locked_keys());

        std::mem::drop(guard);
        assert_eq!(0, pool.num_locked());
        assert_eq!(Vec::<isize>::new(), pool.locked_keys());
    }

    #[test]
    fn guard_debug_output() {
        let pool = LockPool::<isize>::new();
        let guard = pool.blocking_lock(4);
        assert_eq!("Guard(4)", format!("{guard:?}"));
    }

    #[test]
    fn guard_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<PoolGuard<'static>>();
    }

    #[test]
    fn guard_is_covariant_in_its_lifetime() {
        // A guard can be used where a guard with a shorter lifetime is expected, as with the guards of
        // the maps, e.g. a `PoolGuard<'static>` of a pool in a `static` together with the guards of a
        // local pool in one `Vec`. This only compiles if the guard type is covariant in its lifetime.
        fn shorten<'s, 'l: 's>(guard: PoolGuard<'l>) -> PoolGuard<'s> {
            guard
        }
        let pool = LockPool::<isize>::new();
        let guard = shorten(pool.blocking_lock(4));
        assert_eq!(4, *guard.key());
    }

    #[test]
    fn async_lock_future_is_send() {
        fn assert_send<T: Send>(_: &T) {}
        let pool = LockPool::<isize>::new();
        assert_send(&pool.async_lock(4));
    }

    #[tokio::test]
    async fn dropping_a_pending_async_lock_after_the_key_got_unlocked() {
        let pool = LockPool::<isize>::new();
        let guard = pool.async_lock(4).await;

        // Somebody else starts waiting for the same key
        let mut waiter = Box::pin(pool.async_lock(4));
        assert!(futures::poll!(waiter.as_mut()).is_pending());

        // The key gets unlocked, which passes the lock on to the waiter
        std::mem::drop(guard);
        assert_eq!(vec![4], pool.locked_keys());

        // But the waiter gives up
        std::mem::drop(waiter);

        assert_eq!(Vec::<isize>::new(), pool.locked_keys());
        assert_eq!(0, pool.num_locked());
    }

    #[test]
    fn debug_doesnt_need_the_key_to_be_debug() {
        #[derive(PartialEq, Eq, Hash, Clone)]
        struct NotDebug;

        let pool = LockPool::<NotDebug>::new();
        assert_eq!(
            "LockPool { map: LockableHashMap { map_impl: LockableMapImpl } }",
            format!("{pool:?}"),
        );
    }

    /// Like the tests of the same name for [LockableHashMap]: Unlocking a key calls the waker of the task that
    /// waits for the key, and here that waker polls the task on the thread that unlocks the key.
    mod unlocking_a_key_that_a_task_waits_for {
        use super::*;
        use crate::tests::{InlineTask, OnWake, run_with_timeout};
        use std::panic::{AssertUnwindSafe, catch_unwind};
        use std::sync::Arc;

        #[test]
        fn waker_polls_the_task_which_panics_while_it_has_the_lock() {
            let (pool, unlock_panic) = run_with_timeout(Duration::from_secs(10), || {
                let pool = Arc::new(LockPool::<isize>::new());
                let holder = pool.blocking_lock(4);
                let task = InlineTask::new(OnWake::Poll, {
                    let pool = Arc::clone(&pool);
                    async move {
                        let _guard = pool.async_lock(4).await;
                        panic!("The task panics on purpose");
                    }
                });
                task.poll();
                assert!(!task.is_gone(), "The task must be waiting for the key now");

                let unlock_panic = catch_unwind(AssertUnwindSafe(move || std::mem::drop(holder)))
                    .err()
                    .map(|payload| crate::tests::panic_message(&*payload));
                (pool, unlock_panic)
            });
            assert_eq!(
                Some(String::from("The task panics on purpose")),
                unlock_panic
            );
            assert_eq!(0, pool.num_locked());
        }
    }

    /// Like the tests of the same name for [LockableHashMap]: The pool, its guards and its futures only need
    /// `K: Send` to be shared with or moved to another thread. A guard hands out `&K`, so it may only be `Sync`
    /// if `K` is. These tests check that at compile time, with a key type that is `Send` but not `Sync`.
    mod send_and_sync {
        use super::*;
        use crate::tests::{SendButNotSyncKey, assert_not_impl, assert_send, assert_sync};
        use std::rc::Rc;
        use std::sync::Arc;

        #[test]
        fn pool_of_keys_that_are_send_but_not_sync() {
            let pool = LockPool::<SendButNotSyncKey>::new();
            assert_send(&pool);
            assert_sync(&pool);
            let pool = Arc::new(pool);
            assert_send(&pool);
            assert_sync(&pool);
        }

        #[test]
        fn guards_of_keys_that_are_send_but_not_sync() {
            let pool = LockPool::<SendButNotSyncKey>::new();
            let guard = pool.blocking_lock(SendButNotSyncKey::new(1));
            assert_send(&guard);

            // A guard hands out `&K`
            assert_not_impl!(<LockPool<SendButNotSyncKey> as Lockable<SendButNotSyncKey, ()>>::Guard<'static>: Sync);
        }

        #[test]
        fn future_of_keys_that_are_send_but_not_sync() {
            let pool = LockPool::<SendButNotSyncKey>::new();
            assert_send(&pool.async_lock(SendButNotSyncKey::new(1)));
        }

        // What must not change: With keys that aren't `Send`, the pool isn't `Send` or `Sync`, and its guards aren't `Send`.
        #[test]
        fn pool_of_keys_that_are_not_send_is_neither_send_nor_sync() {
            assert_not_impl!(LockPool<Rc<i64>>: Send);
            assert_not_impl!(LockPool<Rc<i64>>: Sync);
            assert_not_impl!(<LockPool<Rc<i64>> as Lockable<Rc<i64>, ()>>::Guard<'static>: Send);
        }
    }
}
