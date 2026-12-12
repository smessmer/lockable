use futures::stream::Stream;
use lru::LruCache;
use std::borrow::Borrow;
use std::fmt::Debug;
use std::hash::Hash;
use std::iter::Rev;
use std::sync::Arc;
use tokio::sync::Mutex;
use tokio::time::{Duration, Instant};

use crate::lockable_map_impl::{Entry, EntryValue, LockableMapConfig};
use crate::utils::primary_arc::PrimaryArc;

use super::guard::Guard;
use super::limit::{AsyncLimit, SyncLimit};
use super::lockable_map_impl::LockableMapImpl;
use super::lockable_trait::Lockable;
use super::map_like::{GetOrInsertNoneResult, MapLike};
use super::utils::time::{RealTime, TimeProvider};

// The MapLike implementation here allows LockableMapImpl to
// work with LruCache as an underlying map
impl<K, V> MapLike<K, Entry<V>> for LruCache<K, Entry<V>>
where
    K: Eq + PartialEq + Hash + Clone,
{
    type ItemIter<'a>
        = Rev<lru::Iter<'a, K, Entry<V>>>
    where
        K: 'a,
        V: 'a;

    fn new() -> Self {
        Self::unbounded()
    }

    fn len(&self) -> usize {
        self.iter().len()
    }

    fn get_or_insert_none(&mut self, key: &K) -> GetOrInsertNoneResult<'_, Entry<V>> {
        // TODO Is there a way to only clone the key when the entry doesn't already exist?
        //      Might be possible with a RawEntry-like API. If we do that, we may
        //      even be able to remove the `Clone` bound from `K` everywhere in this library.
        // TODO This bool is a bad workaround. We should find a better way.
        let mut was_inserted = false;
        let entry = self.get_or_insert(key.clone(), || {
            was_inserted = true;
            PrimaryArc::new(Mutex::new(EntryValue { value: None }))
        });
        if was_inserted {
            GetOrInsertNoneResult::Inserted(entry)
        } else {
            GetOrInsertNoneResult::Existing(entry)
        }
    }

    fn peek(&self, key: &K) -> Option<&Entry<V>> {
        // Unlike [LruCache::get], this doesn't change the LRU order
        LruCache::peek(self, key)
    }

    fn remove(&mut self, key: &K) -> Option<Entry<V>> {
        self.pop(key)
    }

    fn iter(&self) -> Self::ItemIter<'_> {
        LruCache::iter(self).rev()
    }
}

pub struct LockableLruCacheConfig<Time>
where
    Time: TimeProvider + Clone,
{
    time_provider: Time,
}

impl<Time> Clone for LockableLruCacheConfig<Time>
where
    Time: TimeProvider + Clone,
{
    fn clone(&self) -> Self {
        Self {
            time_provider: self.time_provider.clone(),
        }
    }
}

impl<Time> LockableMapConfig for LockableLruCacheConfig<Time>
where
    Time: TimeProvider + Clone,
{
    type WrappedV<V> = CacheEntry<V>;
    type MapImpl<K, V>
        = LruCache<K, Entry<CacheEntry<V>>>
    where
        K: Eq + PartialEq + Hash + Clone;

    fn borrow_value<V>(v: &CacheEntry<V>) -> &V {
        &v.value
    }

    fn borrow_value_mut<V>(v: &mut CacheEntry<V>) -> &mut V {
        &mut v.value
    }

    fn wrap_value<V>(&self, value: V) -> CacheEntry<V> {
        CacheEntry {
            value,
            // last_unlocked is now since the entry was just freshly inserted
            last_unlocked: self.time_provider.now(),
        }
    }
    fn unwrap_value<V>(v: CacheEntry<V>) -> V {
        v.value
    }

    // on_unlock ensures that whenever the guard for an entry gets dropped, its last_unlocked
    // timestamp gets updated. A scan that only looks at an entry (see [LockableMapImpl::lock_all_unlocked])
    // doesn't count as unlocking it.
    fn on_unlock<V>(&self, v: Option<&mut CacheEntry<V>>) {
        if let Some(v) = v {
            v.last_unlocked = self.time_provider.now();
        }
    }
}

// The LRUCache actually stores <K, CacheEntry<V>> instead of <K, V> so that we can
// remember a last_unlocked timestamp for each entry.
// The timestamps don't always follow the LRU order of the map: An entry gets its place in the LRU order when a
// locking call looks it up ([MapLike::get_or_insert_none]) and its timestamp when its guard gets dropped
// ([LockableLruCacheConfig::on_unlock]). Guards from [LockableMapImpl::lock_all_unlocked],
// [LockableMapImpl::lock_all_entries] and `on_evict` set the timestamp too, but leave the entry at its place.
// See [LockableLruCache::lock_entries_unlocked_for_at_least] for what that means for its result.
#[derive(Debug)]
pub struct CacheEntry<V> {
    value: V,
    last_unlocked: Instant,
}

/// A threadsafe LRU cache where individual keys can be locked/unlocked, even if there is no entry for this key in the cache.
/// It initially considers all keys as "unlocked", but they can be locked and if a second thread tries to acquire a lock
/// for the same key, they will have to wait.
///
/// This class is only available if the `lru` crate feature is enabled.
///
/// An entry becomes the most recently used one when a locking function is called for its key. Unlocking it
/// doesn't change its place in the LRU order, so an entry that was locked for a long time can be the least
/// recently used one right after it gets unlocked.
///
/// ```
/// use lockable::{AsyncLimit, LockableLruCache};
///
/// let lockable_cache: LockableLruCache<i64, String> = LockableLruCache::new();
/// # tokio::runtime::Runtime::new().unwrap().block_on(async {
/// let entry1 = lockable_cache.async_lock(4, AsyncLimit::no_limit()).await?;
/// let entry2 = lockable_cache.async_lock(5, AsyncLimit::no_limit()).await?;
///
/// // This next line would cause a deadlock or panic because `4` is already locked on this thread
/// // let entry3 = lockable_cache.async_lock(4, AsyncLimit::no_limit()).await?;
///
/// // After dropping the corresponding guard, we can lock it again
/// std::mem::drop(entry1);
/// let entry3 = lockable_cache.async_lock(4, AsyncLimit::no_limit()).await?;
/// # Ok::<(), !>(())}).unwrap();
/// ```
///
/// The guards holding a lock for an entry can be used to insert that entry to the cache, remove
/// it from the cache, or to modify the value of an existing entry.
///
/// ```
/// use lockable::{AsyncLimit, LockableLruCache};
///
/// # tokio::runtime::Runtime::new().unwrap().block_on(async {
/// async fn insert_entry(
///     lockable_cache: &LockableLruCache<i64, String>,
/// ) -> Result<(), !> {
///     let mut entry_guard = lockable_cache.async_lock(4, AsyncLimit::no_limit()).await?;
///     entry_guard.insert(String::from("Hello World"));
///     Ok(())
/// }
///
/// async fn remove_entry(
///     lockable_cache: &LockableLruCache<i64, String>,
/// ) -> Result<(), !> {
///     let mut entry_guard = lockable_cache.async_lock(4, AsyncLimit::no_limit()).await?;
///     entry_guard.remove();
///     Ok(())
/// }
///
/// let lockable_cache: LockableLruCache<i64, String> = LockableLruCache::new();
/// assert_eq!(
///     None,
///     lockable_cache
///         .async_lock(4, AsyncLimit::no_limit())
///         .await?
///         .value()
/// );
/// insert_entry(&lockable_cache).await;
/// assert_eq!(
///     Some(&String::from("Hello World")),
///     lockable_cache
///         .async_lock(4, AsyncLimit::no_limit())
///         .await?
///         .value()
/// );
/// remove_entry(&lockable_cache).await;
/// assert_eq!(
///     None,
///     lockable_cache
///         .async_lock(4, AsyncLimit::no_limit())
///         .await?
///         .value()
/// );
/// # Ok::<(), !>(())}).unwrap();
/// ```
///
///
/// You can use an arbitrary type to index cache entries by, as long as that type implements [PartialEq] + [Eq] + [Hash] + [Clone].
///
/// ```
/// use lockable::{AsyncLimit, LockableLruCache};
///
/// #[derive(PartialEq, Eq, Hash, Clone)]
/// struct CustomLockKey(u32);
///
/// let lockable_cache: LockableLruCache<CustomLockKey, String> = LockableLruCache::new();
/// # tokio::runtime::Runtime::new().unwrap().block_on(async {
/// let guard = lockable_cache
///     .async_lock(CustomLockKey(4), AsyncLimit::no_limit())
///     .await?;
/// # Ok::<(), !>(())}).unwrap();
/// ```
///
/// It is a logic error for a key to be modified in such a way that its hash, as determined by the [Hash] trait,
/// or its equality, as determined by the [Eq] trait, changes while it is in the cache, in a guard, or in a
/// locking call that hasn't finished. This is normally only possible through [Cell](std::cell::Cell),
/// [RefCell](std::cell::RefCell), global state, I/O, or unsafe code. It is also a logic error for [Clone] to
/// return a key that isn't equal to the one it was called on. Each guard has its own key, separate from the one
/// in the cache: [Guard::key](crate::Guard::key) returns a reference to the guard's key, and what the guard does
/// when it gets dropped depends on that key.
///
/// The behavior resulting from such a logic error is not specified, but it will not be undefined behavior.
/// It isn't limited to the entry of that key: the cache can remove the entry of another key, with its value and
/// even while that key is locked, and then let a second caller lock that key at the same time. This could
/// also include panics, after which every call on the cache panics as well, incorrect results, aborts, memory
/// leaks, and non-termination.
///
/// Under the hood, a [LockableLruCache] is a [lru::LruCache] of [Mutex](tokio::sync::Mutex)es, with some logic making sure that
/// empty entries can also be locked and that there aren't any race conditions when adding or removing entries.
pub struct LockableLruCache<K, V, Time = RealTime>
where
    K: Eq + PartialEq + Hash + Clone,
    Time: TimeProvider + Default + Clone,
{
    map_impl: LockableMapImpl<K, V, LockableLruCacheConfig<Time>>,
}

impl<K, V, Time> Lockable<K, V> for LockableLruCache<K, V, Time>
where
    K: Eq + PartialEq + Hash + Clone,
    Time: TimeProvider + Default + Clone,
{
    type Guard<'a>
        = Guard<
        K,
        V,
        LockableLruCacheConfig<Time>,
        &'a LockableMapImpl<K, V, LockableLruCacheConfig<Time>>,
    >
    where
        K: 'a,
        V: 'a,
        Time: 'a;

    type OwnedGuard = Guard<K, V, LockableLruCacheConfig<Time>, Arc<LockableLruCache<K, V, Time>>>;

    type SyncLimit<'a, OnEvictFn, E>
        = SyncLimit<
        K,
        V,
        LockableLruCacheConfig<Time>,
        &'a LockableMapImpl<K, V, LockableLruCacheConfig<Time>>,
        E,
        OnEvictFn,
    >
    where
        OnEvictFn: FnMut(Vec<Self::Guard<'a>>) -> Result<(), E>,
        K: 'a,
        V: 'a,
        Time: 'a;

    type SyncLimitOwned<OnEvictFn, E>
        = SyncLimit<
        K,
        V,
        LockableLruCacheConfig<Time>,
        Arc<LockableLruCache<K, V, Time>>,
        E,
        OnEvictFn,
    >
    where
        OnEvictFn: FnMut(Vec<Self::OwnedGuard>) -> Result<(), E>;

    type AsyncLimit<'a, OnEvictFn, E, F>
        = AsyncLimit<
        K,
        V,
        LockableLruCacheConfig<Time>,
        &'a LockableMapImpl<K, V, LockableLruCacheConfig<Time>>,
        E,
        F,
        OnEvictFn,
    >
    where
        F: Future<Output = Result<(), E>>,
        OnEvictFn: FnMut(Vec<Self::Guard<'a>>) -> F,
        K: 'a,
        V: 'a,
        Time: 'a;

    type AsyncLimitOwned<OnEvictFn, E, F>
        = AsyncLimit<
        K,
        V,
        LockableLruCacheConfig<Time>,
        Arc<LockableLruCache<K, V, Time>>,
        E,
        F,
        OnEvictFn,
    >
    where
        F: Future<Output = Result<(), E>>,
        OnEvictFn: FnMut(Vec<Self::OwnedGuard>) -> F;
}

impl<K, V, Time> LockableLruCache<K, V, Time>
where
    K: Eq + PartialEq + Hash + Clone,
    Time: TimeProvider + Default + Clone,
{
    /// Create a new cache with no entries and no locked keys.
    ///
    /// Examples
    /// -----
    /// ```
    /// use lockable::{AsyncLimit, LockableLruCache};
    ///
    /// let lockable_map: LockableLruCache<i64, String> = LockableLruCache::new();
    /// # tokio::runtime::Runtime::new().unwrap().block_on(async {
    /// let guard = lockable_map.async_lock(4, AsyncLimit::no_limit()).await?;
    /// # Ok::<(), !>(())}).unwrap();
    /// ```
    #[inline]
    pub fn new() -> Self {
        let time_provider = Time::default();
        Self {
            map_impl: LockableMapImpl::new(LockableLruCacheConfig { time_provider }),
        }
    }

    /// Return the number of cache entries.
    ///
    /// Corner case: Currently locked keys are counted even if they don't have any data in the cache.
    /// A key that several calls wanted to lock at the same time can still be counted for a moment after
    /// the last of them has unlocked it.
    ///
    /// Examples
    /// -----
    /// ```
    /// use lockable::{AsyncLimit, LockableLruCache};
    ///
    /// # tokio::runtime::Runtime::new().unwrap().block_on(async {
    /// let lockable_map = LockableLruCache::<i64, String>::new();
    ///
    /// // Insert two entries
    /// lockable_map
    ///     .async_lock(4, AsyncLimit::no_limit())
    ///     .await?
    ///     .insert(String::from("Value 4"));
    /// lockable_map
    ///     .async_lock(5, AsyncLimit::no_limit())
    ///     .await?
    ///     .insert(String::from("Value 5"));
    /// // Keep a lock on a third entry but don't insert it
    /// let guard = lockable_map.async_lock(6, AsyncLimit::no_limit()).await?;
    ///
    /// // Now we have two entries and one additional locked guard
    /// assert_eq!(3, lockable_map.num_entries_or_locked());
    /// # Ok::<(), !>(())}).unwrap();
    /// ```
    #[inline]
    pub fn num_entries_or_locked(&self) -> usize {
        self.map_impl.num_entries_or_locked()
    }

    /// Lock a key and return a guard with any potential cache entry for that key.
    /// Any changes to that entry will be persisted in the cache.
    /// Locking a key prevents any other threads from locking the same key, but the action of locking a key doesn't insert
    /// a cache entry by itself. Cache entries can be inserted and removed using [Guard::insert] and [Guard::remove] on the returned entry guard.
    ///
    /// If the lock with this key is currently locked by a different thread, then the current thread blocks until it becomes available.
    /// Upon returning, the thread is the only thread with the lock held. A RAII guard is returned to allow scoped unlock
    /// of the lock. When the guard goes out of scope, the lock will be unlocked.
    ///
    /// Don't call this function from async code, use [LockableLruCache::async_lock] there. A call from async code doesn't
    /// reliably panic, see below. When it has to wait and doesn't panic, it blocks a thread of the async runtime.
    ///
    /// The exact behavior on locking a lock in the thread which already holds the lock is left unspecified.
    /// However, this function will not return on the second call (it might panic or deadlock, for example).
    ///
    /// The `limit` parameter can be used to set a limit on the number of entries in the cache, see the documentation of [SyncLimit]
    /// for an explanation of how exactly it works.
    ///
    /// Panics
    /// -----
    /// - This function might panic when called if the lock is already held by the current thread.
    /// - Called from async code that runs on a tokio runtime (in a task, or in a future that `Runtime::block_on` runs),
    ///   this function panics if the key has a value in the cache, or is locked, or other calls are waiting to lock it.
    ///   It then locks the key with [tokio::sync::Mutex::blocking_lock_owned], which panics there, also if the key isn't
    ///   locked. A key without a value that nobody has locked or is waiting for gets locked without waiting, and then
    ///   this function doesn't panic. For a moment after several calls wanted to lock the key at the same time, it
    ///   can still panic. Under other async runtimes, it doesn't panic.
    ///
    /// Examples
    /// -----
    /// ```
    /// use lockable::{LockableLruCache, SyncLimit};
    ///
    /// # (||{
    /// let lockable_cache = LockableLruCache::<i64, String>::new();
    /// let guard1 = lockable_cache.blocking_lock(4, SyncLimit::no_limit())?;
    /// let guard2 = lockable_cache.blocking_lock(5, SyncLimit::no_limit())?;
    ///
    /// // This next line would cause a deadlock or panic because `4` is already locked on this thread
    /// // let guard3 = lockable_cache.blocking_lock(4, SyncLimit::no_limit())?;
    ///
    /// // After dropping the corresponding guard, we can lock it again
    /// std::mem::drop(guard1);
    /// let guard3 = lockable_cache.blocking_lock(4, SyncLimit::no_limit())?;
    /// # Ok::<(), !>(())})().unwrap();
    /// ```
    #[inline]
    pub fn blocking_lock<'a, E, OnEvictFn>(
        &'a self,
        key: K,
        limit: <Self as Lockable<K, V>>::SyncLimit<'a, OnEvictFn, E>,
    ) -> Result<<Self as Lockable<K, V>>::Guard<'a>, E>
    where
        OnEvictFn: FnMut(Vec<<Self as Lockable<K, V>>::Guard<'a>>) -> Result<(), E>,
    {
        LockableMapImpl::blocking_lock(&self.map_impl, key, limit)
    }

    /// Lock a lock by key and return a guard with any potential cache entry for that key.
    ///
    /// This is identical to [LockableLruCache::blocking_lock], please see documentation for that function for more information.
    /// But different to [LockableLruCache::blocking_lock], [LockableLruCache::blocking_lock_owned] works on an `Arc<LockableLruCache>`
    /// instead of a [LockableLruCache] and returns a [Lockable::OwnedGuard] that binds its lifetime to the [LockableLruCache] in that [Arc].
    /// Such a [Lockable::OwnedGuard] can be more easily moved around than the [Lockable::Guard] returned by [LockableLruCache::blocking_lock].
    ///
    /// Examples
    /// -----
    /// ```
    /// use lockable::{LockableLruCache, SyncLimit};
    /// use std::sync::Arc;
    ///
    /// # (||{
    /// let lockable_cache = Arc::new(LockableLruCache::<i64, String>::new());
    /// let guard1 = lockable_cache.blocking_lock_owned(4, SyncLimit::no_limit())?;
    /// let guard2 = lockable_cache.blocking_lock_owned(5, SyncLimit::no_limit())?;
    ///
    /// // This next line would cause a deadlock or panic because `4` is already locked on this thread
    /// // let guard3 = lockable_cache.blocking_lock_owned(4, SyncLimit::no_limit())?;
    ///
    /// // After dropping the corresponding guard, we can lock it again
    /// std::mem::drop(guard1);
    /// let guard3 = lockable_cache.blocking_lock_owned(4, SyncLimit::no_limit())?;
    /// # Ok::<(), !>(())})().unwrap();
    /// ```
    #[inline]
    pub fn blocking_lock_owned<E, OnEvictFn>(
        self: &Arc<Self>,
        key: K,
        limit: <Self as Lockable<K, V>>::SyncLimitOwned<OnEvictFn, E>,
    ) -> Result<<Self as Lockable<K, V>>::OwnedGuard, E>
    where
        OnEvictFn: FnMut(Vec<<Self as Lockable<K, V>>::OwnedGuard>) -> Result<(), E>,
    {
        LockableMapImpl::blocking_lock(Arc::clone(self), key, limit)
    }

    /// Attempts to acquire the lock with the given key and if successful, returns a guard with any potential cache entry for that key.
    /// Any changes to that entry will be persisted in the cache.
    /// Locking a key prevents any other threads from locking the same key, but the action of locking a key doesn't insert
    /// a cache entry by itself. Cache entries can be inserted and removed using [Guard::insert] and [Guard::remove] on the returned entry guard.
    ///
    /// If the lock could not be acquired because it is already locked, then [Ok](Ok)([None]) is returned. Otherwise, a RAII guard is returned.
    /// The lock will be unlocked when the guard is dropped.
    ///
    /// This function does not block and can be used from both async and non-async contexts.
    ///
    /// The `limit` parameter can be used to set a limit on the number of entries in the cache, see the documentation of [SyncLimit]
    /// for an explanation of how exactly it works.
    ///
    /// Examples
    /// -----
    /// ```
    /// use lockable::{LockableLruCache, SyncLimit};
    ///
    /// # (||{
    /// let lockable_cache: LockableLruCache<i64, String> = LockableLruCache::new();
    /// let guard1 = lockable_cache.blocking_lock(4, SyncLimit::no_limit())?;
    /// let guard2 = lockable_cache.blocking_lock(5, SyncLimit::no_limit())?;
    ///
    /// // This next line cannot acquire the lock because `4` is already locked on this thread
    /// let guard3 = lockable_cache.try_lock(4, SyncLimit::no_limit())?;
    /// assert!(guard3.is_none());
    ///
    /// // After dropping the corresponding guard, we can lock it again
    /// std::mem::drop(guard1);
    /// let guard3 = lockable_cache.try_lock(4, SyncLimit::no_limit())?;
    /// assert!(guard3.is_some());
    /// # Ok::<(), !>(())})().unwrap();
    /// ```
    #[inline]
    pub fn try_lock<'a, E, OnEvictFn>(
        &'a self,
        key: K,
        limit: <Self as Lockable<K, V>>::SyncLimit<'a, OnEvictFn, E>,
    ) -> Result<Option<<Self as Lockable<K, V>>::Guard<'a>>, E>
    where
        OnEvictFn: FnMut(Vec<<Self as Lockable<K, V>>::Guard<'a>>) -> Result<(), E>,
    {
        LockableMapImpl::try_lock(&self.map_impl, key, limit)
    }

    /// Attempts to acquire the lock with the given key and if successful, returns a guard with any potential cache entry for that key.
    ///
    /// This is identical to [LockableLruCache::try_lock], please see documentation for that function for more information.
    /// But different to [LockableLruCache::try_lock], [LockableLruCache::try_lock_owned] works on an `Arc<LockableLruCache>`
    /// instead of a [LockableLruCache] and returns a [Lockable::OwnedGuard] that binds its lifetime to the [LockableLruCache] in that [Arc].
    /// Such a [Lockable::OwnedGuard] can be more easily moved around than the [Lockable::Guard] returned by [LockableLruCache::try_lock].
    ///
    /// Examples
    /// -----
    /// ```
    /// use lockable::{LockableLruCache, SyncLimit};
    /// use std::sync::Arc;
    ///
    /// # (||{
    /// let lockable_cache = Arc::new(LockableLruCache::<i64, String>::new());
    /// let guard1 = lockable_cache.blocking_lock(4, SyncLimit::no_limit())?;
    /// let guard2 = lockable_cache.blocking_lock(5, SyncLimit::no_limit())?;
    ///
    /// // This next line cannot acquire the lock because `4` is already locked on this thread
    /// let guard3 = lockable_cache.try_lock_owned(4, SyncLimit::no_limit())?;
    /// assert!(guard3.is_none());
    ///
    /// // After dropping the corresponding guard, we can lock it again
    /// std::mem::drop(guard1);
    /// let guard3 = lockable_cache.try_lock_owned(4, SyncLimit::no_limit())?;
    /// assert!(guard3.is_some());
    /// # Ok::<(), !>(())})().unwrap();
    /// ```
    #[inline]
    pub fn try_lock_owned<E, OnEvictFn>(
        self: &Arc<Self>,
        key: K,
        limit: <Self as Lockable<K, V>>::SyncLimitOwned<OnEvictFn, E>,
    ) -> Result<Option<<Self as Lockable<K, V>>::OwnedGuard>, E>
    where
        OnEvictFn: FnMut(Vec<<Self as Lockable<K, V>>::OwnedGuard>) -> Result<(), E>,
    {
        LockableMapImpl::try_lock(Arc::clone(self), key, limit)
    }

    /// Attempts to acquire the lock with the given key and if successful, returns a guard with any potential map entry for that key.
    ///
    /// This is identical to [LockableLruCache::try_lock], please see documentation for that function for more information.
    /// But different to [LockableLruCache::try_lock], [LockableLruCache::try_lock_async] takes an [AsyncLimit] instead of a [SyncLimit]
    /// and therefore allows an `async` callback to be specified for when the cache reaches its limit.
    ///
    /// This function does not block and can be used in async contexts.
    ///
    /// Examples
    /// -----
    /// ```
    /// use lockable::{AsyncLimit, LockableLruCache};
    /// use std::sync::Arc;
    ///
    /// # tokio::runtime::Runtime::new().unwrap().block_on(async {
    /// let lockable_cache = LockableLruCache::<i64, String>::new();
    /// let guard1 = lockable_cache.async_lock(4, AsyncLimit::no_limit()).await?;
    /// let guard2 = lockable_cache.async_lock(5, AsyncLimit::no_limit()).await?;
    ///
    /// // This next line cannot acquire the lock because `4` is already locked on this thread
    /// let guard3 = lockable_cache
    ///     .try_lock_async(4, AsyncLimit::no_limit())
    ///     .await?;
    /// assert!(guard3.is_none());
    ///
    /// // After dropping the corresponding guard, we can lock it again
    /// std::mem::drop(guard1);
    /// let guard3 = lockable_cache
    ///     .try_lock_async(4, AsyncLimit::no_limit())
    ///     .await?;
    /// assert!(guard3.is_some());
    /// # Ok::<(), !>(())}).unwrap();
    /// ```
    #[inline]
    pub async fn try_lock_async<'a, E, F, OnEvictFn>(
        &'a self,
        key: K,
        limit: <Self as Lockable<K, V>>::AsyncLimit<'a, OnEvictFn, E, F>,
    ) -> Result<Option<<Self as Lockable<K, V>>::Guard<'a>>, E>
    where
        F: Future<Output = Result<(), E>>,
        OnEvictFn: FnMut(Vec<<Self as Lockable<K, V>>::Guard<'a>>) -> F,
    {
        LockableMapImpl::try_lock_async(&self.map_impl, key, limit).await
    }

    /// Attempts to acquire the lock with the given key and if successful, returns a guard with any potential map entry for that key.
    ///
    /// This is identical to [LockableLruCache::try_lock_async], please see documentation for that function for more information.
    /// But different to [LockableLruCache::try_lock_async], [LockableLruCache::try_lock_owned_async] works on an `Arc<LockableLruCache>`
    /// instead of a [LockableLruCache] and returns a [Lockable::OwnedGuard] that binds its lifetime to the [LockableLruCache] in that [Arc].
    /// Such a [Lockable::OwnedGuard] can be more easily moved around than the [Lockable::Guard] returned by [LockableLruCache::try_lock_async].
    ///
    /// This is identical to [LockableLruCache::try_lock_owned], please see documentation for that function for more information.
    /// But different to [LockableLruCache::try_lock_owned], [LockableLruCache::try_lock_owned_async] takes an [AsyncLimit] instead of a [SyncLimit]
    /// and therefore allows an `async` callback to be specified for when the cache reaches its limit.
    ///
    /// Examples
    /// -----
    /// ```
    /// use lockable::{AsyncLimit, LockableLruCache};
    /// use std::sync::Arc;
    ///
    /// # tokio::runtime::Runtime::new().unwrap().block_on(async {
    /// let lockable_cache = Arc::new(LockableLruCache::<i64, String>::new());
    /// let guard1 = lockable_cache.async_lock(4, AsyncLimit::no_limit()).await?;
    /// let guard2 = lockable_cache.async_lock(5, AsyncLimit::no_limit()).await?;
    ///
    /// // This next line cannot acquire the lock because `4` is already locked on this thread
    /// let guard3 = lockable_cache
    ///     .try_lock_owned_async(4, AsyncLimit::no_limit())
    ///     .await?;
    /// assert!(guard3.is_none());
    ///
    /// // After dropping the corresponding guard, we can lock it again
    /// std::mem::drop(guard1);
    /// let guard3 = lockable_cache
    ///     .try_lock_owned_async(4, AsyncLimit::no_limit())
    ///     .await?;
    /// assert!(guard3.is_some());
    /// # Ok::<(), !>(())}).unwrap();
    /// ```
    #[inline]
    pub fn try_lock_owned_async<E, F, OnEvictFn>(
        self: &Arc<Self>,
        key: K,
        limit: <Self as Lockable<K, V>>::AsyncLimitOwned<OnEvictFn, E, F>,
    ) -> impl Future<Output = Result<Option<<Self as Lockable<K, V>>::OwnedGuard>, E>>
    + use<K, V, Time, E, F, OnEvictFn>
    where
        F: Future<Output = Result<(), E>>,
        OnEvictFn: FnMut(Vec<<Self as Lockable<K, V>>::OwnedGuard>) -> F,
    {
        // This isn't an `async fn` because its future would borrow `self`. This future has its own clone of the [Arc].
        LockableMapImpl::try_lock_async(Arc::clone(self), key, limit)
    }

    /// Lock a key and return a guard with any potential map entry for that key.
    /// Any changes to that entry will be persisted in the map.
    /// Locking a key prevents any other tasks from locking the same key, but the action of locking a key doesn't insert
    /// a map entry by itself. Map entries can be inserted and removed using [Guard::insert] and [Guard::remove] on the returned entry guard.
    ///
    /// If the lock with this key is currently locked by a different task, then the current tasks `await`s until it becomes available.
    /// Upon returning, the task is the only task with the lock held. A RAII guard is returned to allow scoped unlock
    /// of the lock. When the guard goes out of scope, the lock will be unlocked.
    ///
    /// The `limit` parameter can be used to set a limit on the number of entries in the cache, see the documentation of [AsyncLimit]
    /// for an explanation of how exactly it works.
    ///
    /// Examples
    /// -----
    /// ```
    /// use lockable::{AsyncLimit, LockableLruCache};
    ///
    /// # tokio::runtime::Runtime::new().unwrap().block_on(async {
    /// let lockable_map = LockableLruCache::<i64, String>::new();
    /// let guard1 = lockable_map.async_lock(4, AsyncLimit::no_limit()).await?;
    /// let guard2 = lockable_map.async_lock(5, AsyncLimit::no_limit()).await?;
    ///
    /// // This next line would cause a deadlock or panic because `4` is already locked on this thread
    /// // let guard3 = lockable_map.async_lock(4, AsyncLimit::no_limit()).await?;
    ///
    /// // After dropping the corresponding guard, we can lock it again
    /// std::mem::drop(guard1);
    /// let guard3 = lockable_map.async_lock(4, AsyncLimit::no_limit()).await?;
    /// # Ok::<(), !>(())}).unwrap();
    /// ```
    #[inline]
    pub async fn async_lock<'a, E, F, OnEvictFn>(
        &'a self,
        key: K,
        limit: <Self as Lockable<K, V>>::AsyncLimit<'a, OnEvictFn, E, F>,
    ) -> Result<<Self as Lockable<K, V>>::Guard<'a>, E>
    where
        F: Future<Output = Result<(), E>>,
        OnEvictFn: FnMut(Vec<<Self as Lockable<K, V>>::Guard<'a>>) -> F,
    {
        LockableMapImpl::async_lock(&self.map_impl, key, limit).await
    }

    /// Lock a key and return a guard with any potential map entry for that key.
    /// Any changes to that entry will be persisted in the map.
    /// Locking a key prevents any other tasks from locking the same key, but the action of locking a key doesn't insert
    /// a map entry by itself. Map entries can be inserted and removed using [Guard::insert] and [Guard::remove] on the returned entry guard.
    ///
    /// This is identical to [LockableLruCache::async_lock], please see documentation for that function for more information.
    /// But different to [LockableLruCache::async_lock], [LockableLruCache::async_lock_owned] works on an `Arc<LockableLruCache>`
    /// instead of a [LockableLruCache] and returns a [Lockable::OwnedGuard] that binds its lifetime to the [LockableLruCache] in that [Arc].
    /// Such a [Lockable::OwnedGuard] can be more easily moved around than the [Lockable::Guard] returned by [LockableLruCache::async_lock].
    ///
    /// Examples
    /// -----
    /// ```
    /// use lockable::{AsyncLimit, LockableLruCache};
    /// use std::sync::Arc;
    ///
    /// # tokio::runtime::Runtime::new().unwrap().block_on(async {
    /// let lockable_map = Arc::new(LockableLruCache::<i64, String>::new());
    /// let guard1 = lockable_map
    ///     .async_lock_owned(4, AsyncLimit::no_limit())
    ///     .await?;
    /// let guard2 = lockable_map
    ///     .async_lock_owned(5, AsyncLimit::no_limit())
    ///     .await?;
    ///
    /// // This next line would cause a deadlock or panic because `4` is already locked on this thread
    /// // let guard3 = lockable_map.async_lock_owned(4, AsyncLimit::no_limit()).await?;
    ///
    /// // After dropping the corresponding guard, we can lock it again
    /// std::mem::drop(guard1);
    /// let guard3 = lockable_map
    ///     .async_lock_owned(4, AsyncLimit::no_limit())
    ///     .await?;
    /// # Ok::<(), !>(())}).unwrap();
    /// ```
    #[inline]
    pub fn async_lock_owned<E, F, OnEvictFn>(
        self: &Arc<Self>,
        key: K,
        limit: <Self as Lockable<K, V>>::AsyncLimitOwned<OnEvictFn, E, F>,
    ) -> impl Future<Output = Result<<Self as Lockable<K, V>>::OwnedGuard, E>>
    + use<K, V, Time, E, F, OnEvictFn>
    where
        F: Future<Output = Result<(), E>>,
        OnEvictFn: FnMut(Vec<<Self as Lockable<K, V>>::OwnedGuard>) -> F,
    {
        // This isn't an `async fn` because its future would borrow `self`. This future has its own clone of the [Arc].
        LockableMapImpl::async_lock(Arc::clone(self), key, limit)
    }

    /// Consumes the cache and returns an iterator over all of its entries.
    ///
    /// Panics
    /// -----
    /// - The returned iterator panics when it gets to an entry whose [Guard] was leaked, e.g. with [std::mem::forget].
    ///   A leaked guard never unlocks its entry, so the entry can't be returned. This also happens if the key of the guard has no value.
    ///   A guard is also leaked if a future that holds it is leaked. For example, with an [AsyncLimit::SoftLimit], a future returned by
    ///   [LockableLruCache::async_lock] or [LockableLruCache::try_lock_async] can evict other entries: it passes their guards to `on_evict`
    ///   and waits for the future that `on_evict` returns. If it is leaked while that future still holds the guards, they are leaked with it.
    /// - It also panics when it gets to an entry that a future returned by [LockableLruCache::async_lock] or a stream returned by
    ///   [LockableLruCache::lock_all_entries] was waiting to lock when that future or stream was leaked.
    ///
    /// Examples
    /// -----
    /// ```
    /// use lockable::{AsyncLimit, LockableLruCache};
    ///
    /// # tokio::runtime::Runtime::new().unwrap().block_on(async {
    /// let lockable_map = LockableLruCache::<i64, String>::new();
    ///
    /// // Insert two entries
    /// lockable_map
    ///     .async_lock(4, AsyncLimit::no_limit())
    ///     .await?
    ///     .insert(String::from("Value 4"));
    /// lockable_map
    ///     .async_lock(5, AsyncLimit::no_limit())
    ///     .await?
    ///     .insert(String::from("Value 5"));
    ///
    /// let entries: Vec<(i64, String)> = lockable_map.into_entries_unordered().collect();
    ///
    /// // `entries` now contains both entries, but in an arbitrary order
    /// assert_eq!(2, entries.len());
    /// assert!(entries.contains(&(4, String::from("Value 4"))));
    /// assert!(entries.contains(&(5, String::from("Value 5"))));
    /// # Ok::<(), !>(())}).unwrap();
    /// ```
    #[inline]
    pub fn into_entries_unordered(self) -> impl Iterator<Item = (K, V)> {
        self.map_impl
            .into_entries_unordered()
            .map(|(k, v)| (k, v.value))
    }

    /// Returns all of the keys that currently have an entry in the map.
    /// Caveat: Currently locked keys are listed even if they don't carry a value.
    /// A key that several calls wanted to lock at the same time can still be listed for a moment after
    /// the last of them has unlocked it.
    ///
    /// This function has a high performance cost because it needs to lock the whole
    /// map to get a consistent snapshot and clone all the keys.
    ///
    /// Examples
    /// -----
    /// ```
    /// use lockable::{AsyncLimit, LockableLruCache};
    ///
    /// # tokio::runtime::Runtime::new().unwrap().block_on(async {
    /// let lockable_map = LockableLruCache::<i64, String>::new();
    ///
    /// // Insert two entries
    /// lockable_map
    ///     .async_lock(4, AsyncLimit::no_limit())
    ///     .await?
    ///     .insert(String::from("Value 4"));
    /// lockable_map
    ///     .async_lock(5, AsyncLimit::no_limit())
    ///     .await?
    ///     .insert(String::from("Value 5"));
    /// // Keep a lock on a third entry but don't insert it
    /// let guard = lockable_map.async_lock(6, AsyncLimit::no_limit()).await?;
    ///
    /// let keys: Vec<i64> = lockable_map.keys_with_entries_or_locked();
    ///
    /// // `keys` now contains all three keys
    /// assert_eq!(3, keys.len());
    /// assert!(keys.contains(&4));
    /// assert!(keys.contains(&5));
    /// assert!(keys.contains(&6));
    /// # Ok::<(), !>(())}).unwrap();
    /// ```
    #[inline]
    pub fn keys_with_entries_or_locked(&self) -> Vec<K> {
        self.map_impl.keys_with_entries_or_locked()
    }

    /// Lock all entries of the cache once. The result of this is a [Stream] that will
    /// produce the corresponding lock guards. If items are locked, the [Stream] will
    /// produce them as they become unlocked and can be locked by the stream.
    ///
    /// The returned stream is `async` and therefore may return items much later than
    /// when this function was called, but it only returns an entry if it existed
    /// or was locked at the time this function was called, and still exists when
    /// the stream is returning the entry.
    /// For any entry currently locked by another thread or task while this function
    /// is called, the following rules apply:
    /// - If that thread/task creates the entry => the stream will return it
    /// - If that thread/task removes the entry => the stream will not return it
    /// - If the entry was not pre-existing and that thread/task does not create it => the stream will not return it.
    ///
    /// The stream doesn't make your task yield between entries that it can lock right away. A loop over
    /// the stream that doesn't await anything else therefore runs until the stream is over or every entry
    /// that is left is locked by somebody else. In that time, other tasks on the same thread don't get to
    /// run and a timeout around the loop can't interrupt it. If you process many entries this way, yield
    /// now and then, for example with `tokio::task::yield_now().await`.
    ///
    /// *Warning:* This function is risky for deadlocks since it locks in an arbitrary order.
    /// This is fine if you process all stream entries without waiting for other locks and immedately
    /// free the locked entries, but if processing a stream entry waits for other locks (or you do
    /// something like `collect()` on the stream, which waits for all locks to be locked, in that
    /// arbitrary order)`, you likely bought a one way ticket to deadlock hell.
    ///
    /// Examples
    /// -----
    /// ```
    /// use futures::stream::StreamExt;
    /// use lockable::{AsyncLimit, LockableLruCache};
    ///
    /// # tokio::runtime::Runtime::new().unwrap().block_on(async {
    /// let lockable_map = LockableLruCache::<i64, String>::new();
    ///
    /// // Insert two entries
    /// lockable_map
    ///     .async_lock(4, AsyncLimit::no_limit())
    ///     .await?
    ///     .insert(String::from("Value 4"));
    /// lockable_map
    ///     .async_lock(5, AsyncLimit::no_limit())
    ///     .await?
    ///     .insert(String::from("Value 5"));
    ///
    /// // Lock all entries and add them to an `entries` vector
    /// let mut entries: Vec<(i64, String)> = Vec::new();
    /// let mut stream = lockable_map.lock_all_entries().await;
    /// while let Some(guard) = stream.next().await {
    ///     entries.push((*guard.key(), guard.value().unwrap().clone()));
    /// }
    ///
    /// // `entries` now contains both entries, but in an arbitrary order
    /// assert_eq!(2, entries.len());
    /// assert!(entries.contains(&(4, String::from("Value 4"))));
    /// assert!(entries.contains(&(5, String::from("Value 5"))));
    /// # Ok::<(), !>(())}).unwrap();
    /// ```
    pub async fn lock_all_entries(
        &self,
    ) -> impl Stream<Item = <Self as Lockable<K, V>>::Guard<'_>> {
        LockableMapImpl::lock_all_entries(&self.map_impl).await
    }

    /// Lock all entries of the cache once. The result of this is a [Stream] that will
    /// produce the corresponding lock guards. If items are locked, the [Stream] will
    /// produce them as they become unlocked and can be locked by the stream.
    ///
    /// This is identical to [LockableLruCache::lock_all_entries], but it works on
    /// an `Arc<LockableLruCache>` instead of a [LockableLruCache] and returns a
    /// [Lockable::OwnedGuard] that binds its lifetime to the [LockableLruCache] in that
    /// [Arc]. Such a [Lockable::OwnedGuard] can be more easily moved around.
    ///
    /// The stream doesn't make your task yield between entries that it can lock right away. A loop over
    /// the stream that doesn't await anything else therefore runs until the stream is over or every entry
    /// that is left is locked by somebody else. In that time, other tasks on the same thread don't get to
    /// run and a timeout around the loop can't interrupt it. If you process many entries this way, yield
    /// now and then, for example with `tokio::task::yield_now().await`.
    ///
    /// *Warning:* This function is risky for deadlocks since it locks in an arbitrary order.
    /// This is fine if you process all stream entries without waiting for other locks and immedately
    /// free the locked entries, but if processing a stream entry waits for other locks (or you do
    /// something like `collect()` on the stream, which waits for all locks to be locked, in that
    /// arbitrary order)`, you likely bought a one way ticket to deadlock hell.
    ///
    /// Examples
    /// -----
    /// ```
    /// use futures::stream::StreamExt;
    /// use lockable::{AsyncLimit, LockableLruCache};
    /// use std::sync::Arc;
    ///
    /// # tokio::runtime::Runtime::new().unwrap().block_on(async {
    /// let lockable_map = Arc::new(LockableLruCache::<i64, String>::new());
    ///
    /// // Insert two entries
    /// lockable_map
    ///     .async_lock(4, AsyncLimit::no_limit())
    ///     .await?
    ///     .insert(String::from("Value 4"));
    /// lockable_map
    ///     .async_lock(5, AsyncLimit::no_limit())
    ///     .await?
    ///     .insert(String::from("Value 5"));
    ///
    /// // Lock all entries and add them to an `entries` vector
    /// let mut entries: Vec<(i64, String)> = Vec::new();
    /// let mut stream = lockable_map.lock_all_entries_owned().await;
    /// while let Some(guard) = stream.next().await {
    ///     entries.push((*guard.key(), guard.value().unwrap().clone()));
    /// }
    ///
    /// // `entries` now contains both entries, but in an arbitrary order
    /// assert_eq!(2, entries.len());
    /// assert!(entries.contains(&(4, String::from("Value 4"))));
    /// assert!(entries.contains(&(5, String::from("Value 5"))));
    /// # Ok::<(), !>(())}).unwrap();
    /// ```
    pub fn lock_all_entries_owned(
        self: &Arc<Self>,
    ) -> impl Future<
        Output = impl Stream<Item = <Self as Lockable<K, V>>::OwnedGuard> + use<K, V, Time>,
    > + use<K, V, Time> {
        // This isn't an `async fn` because its future would borrow `self`. This future has its own clone of the [Arc].
        LockableMapImpl::lock_all_entries(Arc::clone(self))
    }

    /// Lock entries that are currently unlocked and that were unlocked for at least
    /// the given `duration`.
    ///
    /// The function goes through the entries from the least recently used one (see [LockableLruCache]), skips locked
    /// entries, and stops at the first unlocked entry that was unlocked less than `duration` ago. It doesn't return
    /// the entries behind that one, even if they were unlocked for at least `duration`. That can happen, for example,
    /// behind an entry that was locked for a long time, or that this function returned and that is still in the cache.
    ///
    /// The times it compares come from [tokio::time::Instant::now], taken when a guard of this cache is dropped and when
    /// this function is called. In tests with tokio's paused clock, do both on threads in the runtime's context, not on
    /// threads started with [std::thread::spawn], which read the real clock.
    ///
    /// Examples
    /// -----
    /// ```
    /// use lockable::{AsyncLimit, LockableLruCache};
    /// use tokio::time::{self, Duration};
    ///
    /// # tokio::runtime::Runtime::new().unwrap().block_on(async {
    /// let lockable_map = LockableLruCache::<i64, String>::new();
    /// lockable_map
    ///     .async_lock(1, AsyncLimit::no_limit())
    ///     .await?
    ///     .insert(String::from("Value 1"));
    /// lockable_map
    ///     .async_lock(2, AsyncLimit::no_limit())
    ///     .await?
    ///     .insert(String::from("Value 2"));
    ///
    /// time::sleep(Duration::from_secs(1)).await;
    ///
    /// // Lock and unlock entry 1
    /// lockable_map.async_lock(1, AsyncLimit::no_limit()).await?;
    ///
    /// // Only entry 2 was unlocked more than half a second ago
    ///
    /// let unlocked_for_at_least_half_a_sec: Vec<(i64, String)> = lockable_map
    ///     .lock_entries_unlocked_for_at_least(Duration::from_millis(500))
    ///     .map(|guard| (*guard.key(), guard.value().cloned().unwrap()))
    ///     .collect();
    /// assert_eq!(
    ///     vec![(2, String::from("Value 2"))],
    ///     unlocked_for_at_least_half_a_sec
    /// );
    /// # Ok::<(), !>(())}).unwrap();
    /// ```
    pub fn lock_entries_unlocked_for_at_least(
        &self,
        duration: Duration,
    ) -> impl Iterator<Item = <Self as Lockable<K, V>>::Guard<'_>> {
        Self::_lock_entries_unlocked_for_at_least(
            &self.map_impl,
            self.map_impl.config().time_provider.now(),
            duration,
        )
    }

    /// Lock entries that are currently unlocked and that were unlocked for at least
    /// the given `duration`.
    ///
    /// This is identical to [LockableLruCache::lock_entries_unlocked_for_at_least], but it works on
    /// an `Arc<LockableLruCache>` instead of a [LockableLruCache] and returns a
    /// [Lockable::OwnedGuard] that binds its lifetime to the [LockableLruCache] in that
    /// [Arc]. Such a [Lockable::OwnedGuard] can be more easily moved around.
    ///
    /// See [LockableLruCache::lock_entries_unlocked_for_at_least] for tests with tokio's paused clock.
    ///
    /// Examples
    /// -----
    /// ```
    /// use lockable::{AsyncLimit, LockableLruCache};
    /// use std::sync::Arc;
    /// use tokio::time::{self, Duration};
    ///
    /// # tokio::runtime::Runtime::new().unwrap().block_on(async {
    /// let lockable_map = Arc::new(LockableLruCache::<i64, String>::new());
    /// lockable_map
    ///     .async_lock(1, AsyncLimit::no_limit())
    ///     .await?
    ///     .insert(String::from("Value 1"));
    /// lockable_map
    ///     .async_lock(2, AsyncLimit::no_limit())
    ///     .await?
    ///     .insert(String::from("Value 2"));
    ///
    /// time::sleep(Duration::from_secs(1)).await;
    ///
    /// // Lock and unlock entry 1
    /// lockable_map.async_lock(1, AsyncLimit::no_limit()).await?;
    ///
    /// // Only entry 2 was unlocked more than half a second ago
    ///
    /// let unlocked_for_at_least_half_a_sec: Vec<(i64, String)> = lockable_map
    ///     .lock_entries_unlocked_for_at_least_owned(Duration::from_millis(500))
    ///     .map(|guard| (*guard.key(), guard.value().cloned().unwrap()))
    ///     .collect();
    /// assert_eq!(
    ///     vec![(2, String::from("Value 2"))],
    ///     unlocked_for_at_least_half_a_sec
    /// );
    /// # Ok::<(), !>(())}).unwrap();
    /// ```
    pub fn lock_entries_unlocked_for_at_least_owned(
        self: &Arc<Self>,
        duration: Duration,
    ) -> impl Iterator<Item = <Self as Lockable<K, V>>::OwnedGuard> + use<K, V, Time> {
        Self::_lock_entries_unlocked_for_at_least(
            Arc::clone(self),
            self.map_impl.config().time_provider.now(),
            duration,
        )
    }

    fn _lock_entries_unlocked_for_at_least<
        S: Borrow<LockableMapImpl<K, V, LockableLruCacheConfig<Time>>> + Clone,
    >(
        this: S,
        now: Instant,
        duration: Duration,
    ) -> impl Iterator<Item = Guard<K, V, LockableLruCacheConfig<Time>, S>> {
        // An [Instant] can't go back from `now` by an arbitrary duration. How far it can go depends on the platform,
        // and `now - duration` panics if it can't, for example for [Duration::MAX]. The cutoff would then be earlier
        // than any [Instant] that an entry can carry, so no entry was unlocked for that long.
        let Some(cutoff) = now.checked_sub(duration) else {
            return Vec::new().into_iter();
        };
        LockableMapImpl::lock_all_unlocked(this, &move |entry: &CacheEntry<V>| {
            entry.last_unlocked <= cutoff
        })
        .into_iter()
    }

    #[cfg(test)]
    fn time_provider(&self) -> &Time {
        &self.map_impl.config().time_provider
    }
}

impl<K, V, Time> Default for LockableLruCache<K, V, Time>
where
    K: Eq + PartialEq + Hash + Clone,
    Time: TimeProvider + Default + Clone,
{
    fn default() -> Self {
        Self::new()
    }
}

// Not derived: `#[derive(Debug)]` would require `K: Debug` and `V: Debug`, but the output shows neither keys nor values.
// The output is the same as that of the derived implementation. It must not lock the map-wide mutex, because `Debug`
// can get called from anywhere, also from code that runs while that mutex is locked.
impl<K, V, Time> Debug for LockableLruCache<K, V, Time>
where
    K: Eq + PartialEq + Hash + Clone,
    Time: TimeProvider + Default + Clone,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LockableLruCache")
            .field("map_impl", &self.map_impl)
            .finish()
    }
}

// We implement Borrow<LockableMapImpl> for Arc<LockableLruCache<K, V>> because that's the way, our LockableMapImpl can "see through" an instance
// of LockableLruCache to get to its "self" parameter in calls like the one in LockableLruCache::blocking_lock_owned.
// Since LockableMapImpl is a type private to this crate, this Borrow doesn't escape crate boundaries.
impl<K, V, Time> Borrow<LockableMapImpl<K, V, LockableLruCacheConfig<Time>>>
    for Arc<LockableLruCache<K, V, Time>>
where
    K: Eq + PartialEq + Hash + Clone,
    Time: TimeProvider + Default + Clone,
{
    fn borrow(&self) -> &LockableMapImpl<K, V, LockableLruCacheConfig<Time>> {
        &self.map_impl
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::instantiate_lockable_tests;
    use crate::utils::time::MockTime;

    instantiate_lockable_tests!(LockableLruCache);

    macro_rules! instantiate_lock_entries_unlocked_for_at_least_tests {
        ($create_map:expr, $lock_entries_unlocked_for_at_least:ident) => {
            #[test]
            fn zero_entries() {
                let map = $create_map;
                let old_enough: Vec<(i64, String)> = map
                    .$lock_entries_unlocked_for_at_least(Duration::from_millis(500))
                    .map(|guard| (*guard.key(), guard.value().cloned().unwrap()))
                    .collect();
                assert_eq!(Vec::<(i64, String)>::new(), old_enough);
            }

            #[tokio::test]
            async fn one_entry_not_old_enough() {
                let map = $create_map;
                map.async_lock(1, AsyncLimit::no_limit())
                    .await
                    .unwrap()
                    .insert(String::from("Value 1"));

                let old_enough: Vec<(i64, String)> = map
                    .$lock_entries_unlocked_for_at_least(Duration::from_millis(500))
                    .map(|guard| (*guard.key(), guard.value().cloned().unwrap()))
                    .collect();
                assert_eq!(Vec::<(i64, String)>::new(), old_enough);
            }

            #[tokio::test]
            async fn one_entry_old_enough() {
                let map = $create_map;
                map.async_lock(1, AsyncLimit::no_limit())
                    .await
                    .unwrap()
                    .insert(String::from("Value 1"));

                map.time_provider().advance_time(Duration::from_secs(1));

                let old_enough: Vec<(i64, String)> = map
                    .$lock_entries_unlocked_for_at_least(Duration::from_millis(500))
                    .map(|guard| (*guard.key(), guard.value().cloned().unwrap()))
                    .collect();
                crate::tests::assert_vec_eq_unordered(
                    vec![(1, String::from("Value 1"))],
                    old_enough,
                );
            }

            #[tokio::test]
            async fn one_entry_locked() {
                let map = $create_map;
                map.async_lock(1, AsyncLimit::no_limit())
                    .await
                    .unwrap()
                    .insert(String::from("Value 1"));

                map.time_provider().advance_time(Duration::from_secs(1));

                let _guard = map.async_lock(1, AsyncLimit::no_limit()).await.unwrap();

                let old_enough: Vec<(i64, String)> = map
                    .$lock_entries_unlocked_for_at_least(Duration::from_millis(500))
                    .map(|guard| (*guard.key(), guard.value().cloned().unwrap()))
                    .collect();
                crate::tests::assert_vec_eq_unordered(vec![], old_enough);
            }

            #[tokio::test]
            async fn two_entries_zero_old_enough_zero_locked() {
                let map = $create_map;
                map.async_lock(1, AsyncLimit::no_limit())
                    .await
                    .unwrap()
                    .insert(String::from("Value 1"));
                map.async_lock(2, AsyncLimit::no_limit())
                    .await
                    .unwrap()
                    .insert(String::from("Value 2"));

                let old_enough: Vec<(i64, String)> = map
                    .$lock_entries_unlocked_for_at_least(Duration::from_millis(500))
                    .map(|guard| (*guard.key(), guard.value().cloned().unwrap()))
                    .collect();
                assert_eq!(Vec::<(i64, String)>::new(), old_enough);
            }

            #[tokio::test]
            async fn two_entries_one_old_enough() {
                let map = $create_map;
                map.async_lock(1, AsyncLimit::no_limit())
                    .await
                    .unwrap()
                    .insert(String::from("Value 1"));
                map.time_provider().advance_time(Duration::from_secs(1));
                map.async_lock(2, AsyncLimit::no_limit())
                    .await
                    .unwrap()
                    .insert(String::from("Value 2"));

                let old_enough: Vec<(i64, String)> = map
                    .$lock_entries_unlocked_for_at_least(Duration::from_millis(500))
                    .map(|guard| (*guard.key(), guard.value().cloned().unwrap()))
                    .collect();
                crate::tests::assert_vec_eq_unordered(
                    vec![(1, String::from("Value 1"))],
                    old_enough,
                );
            }

            #[tokio::test]
            async fn two_entries_one_old_enough_and_locked() {
                let map = $create_map;
                map.async_lock(1, AsyncLimit::no_limit())
                    .await
                    .unwrap()
                    .insert(String::from("Value 1"));
                map.time_provider().advance_time(Duration::from_secs(1));
                map.async_lock(2, AsyncLimit::no_limit())
                    .await
                    .unwrap()
                    .insert(String::from("Value 2"));

                let _guard = map.async_lock(1, AsyncLimit::no_limit()).await.unwrap();

                let old_enough: Vec<(i64, String)> = map
                    .$lock_entries_unlocked_for_at_least(Duration::from_millis(500))
                    .map(|guard| (*guard.key(), guard.value().cloned().unwrap()))
                    .collect();
                crate::tests::assert_vec_eq_unordered(vec![], old_enough);
            }

            #[tokio::test]
            async fn two_entries_both_old_enough() {
                let map = $create_map;
                map.async_lock(1, AsyncLimit::no_limit())
                    .await
                    .unwrap()
                    .insert(String::from("Value 1"));
                map.async_lock(2, AsyncLimit::no_limit())
                    .await
                    .unwrap()
                    .insert(String::from("Value 2"));
                map.time_provider().advance_time(Duration::from_secs(1));

                let old_enough: Vec<(i64, String)> = map
                    .$lock_entries_unlocked_for_at_least(Duration::from_millis(500))
                    .map(|guard| (*guard.key(), guard.value().cloned().unwrap()))
                    .collect();
                crate::tests::assert_vec_eq_unordered(
                    vec![(1, String::from("Value 1")), (2, String::from("Value 2"))],
                    old_enough,
                );
            }

            #[tokio::test]
            async fn two_entries_both_old_enough_one_locked_1() {
                let map = $create_map;
                map.async_lock(1, AsyncLimit::no_limit())
                    .await
                    .unwrap()
                    .insert(String::from("Value 1"));
                map.async_lock(2, AsyncLimit::no_limit())
                    .await
                    .unwrap()
                    .insert(String::from("Value 2"));
                map.time_provider().advance_time(Duration::from_secs(1));

                let _guard = map.async_lock(1, AsyncLimit::no_limit()).await.unwrap();

                let old_enough: Vec<(i64, String)> = map
                    .$lock_entries_unlocked_for_at_least(Duration::from_millis(500))
                    .map(|guard| (*guard.key(), guard.value().cloned().unwrap()))
                    .collect();
                crate::tests::assert_vec_eq_unordered(
                    vec![(2, String::from("Value 2"))],
                    old_enough,
                );
            }

            #[tokio::test]
            async fn two_entries_both_old_enough_one_locked_2() {
                let map = $create_map;
                map.async_lock(1, AsyncLimit::no_limit())
                    .await
                    .unwrap()
                    .insert(String::from("Value 1"));
                map.async_lock(2, AsyncLimit::no_limit())
                    .await
                    .unwrap()
                    .insert(String::from("Value 2"));
                map.time_provider().advance_time(Duration::from_secs(1));

                let _guard = map.async_lock(2, AsyncLimit::no_limit()).await.unwrap();

                let old_enough: Vec<(i64, String)> = map
                    .$lock_entries_unlocked_for_at_least(Duration::from_millis(500))
                    .map(|guard| (*guard.key(), guard.value().cloned().unwrap()))
                    .collect();
                crate::tests::assert_vec_eq_unordered(
                    vec![(1, String::from("Value 1"))],
                    old_enough,
                );
            }

            #[tokio::test]
            async fn two_entries_both_old_enough_both_locked() {
                let map = $create_map;
                map.async_lock(1, AsyncLimit::no_limit())
                    .await
                    .unwrap()
                    .insert(String::from("Value 1"));
                map.async_lock(2, AsyncLimit::no_limit())
                    .await
                    .unwrap()
                    .insert(String::from("Value 2"));
                map.time_provider().advance_time(Duration::from_secs(1));

                let _guard1 = map.async_lock(1, AsyncLimit::no_limit()).await.unwrap();
                let _guard2 = map.async_lock(2, AsyncLimit::no_limit()).await.unwrap();

                let old_enough: Vec<(i64, String)> = map
                    .$lock_entries_unlocked_for_at_least(Duration::from_millis(500))
                    .map(|guard| (*guard.key(), guard.value().cloned().unwrap()))
                    .collect();
                crate::tests::assert_vec_eq_unordered(vec![], old_enough);
            }

            #[tokio::test]
            async fn three_entries_zero_old_enough() {
                let map = $create_map;
                map.async_lock(1, AsyncLimit::no_limit())
                    .await
                    .unwrap()
                    .insert(String::from("Value 1"));
                map.async_lock(2, AsyncLimit::no_limit())
                    .await
                    .unwrap()
                    .insert(String::from("Value 2"));
                map.async_lock(3, AsyncLimit::no_limit())
                    .await
                    .unwrap()
                    .insert(String::from("Value 3"));

                let old_enough: Vec<(i64, String)> = map
                    .$lock_entries_unlocked_for_at_least(Duration::from_millis(500))
                    .map(|guard| (*guard.key(), guard.value().cloned().unwrap()))
                    .collect();
                assert_eq!(Vec::<(i64, String)>::new(), old_enough);
            }

            #[tokio::test]
            async fn three_entries_one_old_enough() {
                let map = $create_map;
                map.async_lock(1, AsyncLimit::no_limit())
                    .await
                    .unwrap()
                    .insert(String::from("Value 1"));
                map.time_provider().advance_time(Duration::from_secs(1));
                map.async_lock(2, AsyncLimit::no_limit())
                    .await
                    .unwrap()
                    .insert(String::from("Value 2"));
                map.async_lock(3, AsyncLimit::no_limit())
                    .await
                    .unwrap()
                    .insert(String::from("Value 3"));

                let old_enough: Vec<(i64, String)> = map
                    .$lock_entries_unlocked_for_at_least(Duration::from_millis(500))
                    .map(|guard| (*guard.key(), guard.value().cloned().unwrap()))
                    .collect();
                crate::tests::assert_vec_eq_unordered(
                    vec![(1, String::from("Value 1"))],
                    old_enough,
                );
            }

            #[tokio::test]
            async fn three_entries_two_old_enough() {
                let map = $create_map;
                map.async_lock(1, AsyncLimit::no_limit())
                    .await
                    .unwrap()
                    .insert(String::from("Value 1"));
                map.async_lock(2, AsyncLimit::no_limit())
                    .await
                    .unwrap()
                    .insert(String::from("Value 2"));
                map.time_provider().advance_time(Duration::from_secs(1));
                map.async_lock(3, AsyncLimit::no_limit())
                    .await
                    .unwrap()
                    .insert(String::from("Value 3"));

                let old_enough: Vec<(i64, String)> = map
                    .$lock_entries_unlocked_for_at_least(Duration::from_millis(500))
                    .map(|guard| (*guard.key(), guard.value().cloned().unwrap()))
                    .collect();
                crate::tests::assert_vec_eq_unordered(
                    vec![(1, String::from("Value 1")), (2, String::from("Value 2"))],
                    old_enough,
                );
            }

            #[tokio::test]
            async fn three_entries_three_old_enough() {
                let map = $create_map;
                map.async_lock(1, AsyncLimit::no_limit())
                    .await
                    .unwrap()
                    .insert(String::from("Value 1"));
                map.async_lock(2, AsyncLimit::no_limit())
                    .await
                    .unwrap()
                    .insert(String::from("Value 2"));
                map.async_lock(3, AsyncLimit::no_limit())
                    .await
                    .unwrap()
                    .insert(String::from("Value 3"));
                map.time_provider().advance_time(Duration::from_secs(1));

                let old_enough: Vec<(i64, String)> = map
                    .$lock_entries_unlocked_for_at_least(Duration::from_millis(500))
                    .map(|guard| (*guard.key(), guard.value().cloned().unwrap()))
                    .collect();
                crate::tests::assert_vec_eq_unordered(
                    vec![
                        (1, String::from("Value 1")),
                        (2, String::from("Value 2")),
                        (3, String::from("Value 3")),
                    ],
                    old_enough,
                );
            }

            #[tokio::test]
            async fn locking_an_entry_makes_it_not_old_enough_anymore_1() {
                let map = $create_map;
                map.async_lock(1, AsyncLimit::no_limit())
                    .await
                    .unwrap()
                    .insert(String::from("Value 1"));
                map.async_lock(2, AsyncLimit::no_limit())
                    .await
                    .unwrap()
                    .insert(String::from("Value 2"));
                map.async_lock(3, AsyncLimit::no_limit())
                    .await
                    .unwrap()
                    .insert(String::from("Value 3"));
                map.time_provider().advance_time(Duration::from_secs(1));

                let guard = map.async_lock(1, AsyncLimit::no_limit()).await.unwrap();
                std::mem::drop(guard);

                map.time_provider().advance_time(Duration::from_millis(100));

                let old_enough: Vec<(i64, String)> = map
                    .$lock_entries_unlocked_for_at_least(Duration::from_millis(500))
                    .map(|guard| (*guard.key(), guard.value().cloned().unwrap()))
                    .collect();
                crate::tests::assert_vec_eq_unordered(
                    vec![(2, String::from("Value 2")), (3, String::from("Value 3"))],
                    old_enough,
                );
            }

            #[tokio::test]
            async fn locking_an_entry_makes_it_not_old_enough_anymore_2() {
                let map = $create_map;
                map.async_lock(1, AsyncLimit::no_limit())
                    .await
                    .unwrap()
                    .insert(String::from("Value 1"));
                map.async_lock(2, AsyncLimit::no_limit())
                    .await
                    .unwrap()
                    .insert(String::from("Value 2"));
                map.async_lock(3, AsyncLimit::no_limit())
                    .await
                    .unwrap()
                    .insert(String::from("Value 3"));
                map.time_provider().advance_time(Duration::from_secs(1));

                let guard = map.async_lock(2, AsyncLimit::no_limit()).await.unwrap();
                std::mem::drop(guard);

                map.time_provider().advance_time(Duration::from_millis(100));

                let old_enough: Vec<(i64, String)> = map
                    .$lock_entries_unlocked_for_at_least(Duration::from_millis(500))
                    .map(|guard| (*guard.key(), guard.value().cloned().unwrap()))
                    .collect();
                crate::tests::assert_vec_eq_unordered(
                    vec![(1, String::from("Value 1")), (3, String::from("Value 3"))],
                    old_enough,
                );
            }

            #[tokio::test]
            async fn locking_an_entry_makes_it_not_old_enough_anymore_3() {
                let map = $create_map;
                map.async_lock(1, AsyncLimit::no_limit())
                    .await
                    .unwrap()
                    .insert(String::from("Value 1"));
                map.async_lock(2, AsyncLimit::no_limit())
                    .await
                    .unwrap()
                    .insert(String::from("Value 2"));
                map.async_lock(3, AsyncLimit::no_limit())
                    .await
                    .unwrap()
                    .insert(String::from("Value 3"));
                map.time_provider().advance_time(Duration::from_secs(1));

                let guard = map.async_lock(3, AsyncLimit::no_limit()).await.unwrap();
                std::mem::drop(guard);

                map.time_provider().advance_time(Duration::from_millis(100));

                let old_enough: Vec<(i64, String)> = map
                    .$lock_entries_unlocked_for_at_least(Duration::from_millis(500))
                    .map(|guard| (*guard.key(), guard.value().cloned().unwrap()))
                    .collect();
                crate::tests::assert_vec_eq_unordered(
                    vec![(1, String::from("Value 1")), (2, String::from("Value 2"))],
                    old_enough,
                );
            }

            #[tokio::test]
            async fn can_lock_other_elements_while_iterator_is_running() {
                let map = $create_map;
                map.async_lock(1, AsyncLimit::no_limit())
                    .await
                    .unwrap()
                    .insert(String::from("Value 1"));
                map.time_provider().advance_time(Duration::from_secs(1));
                map.async_lock(2, AsyncLimit::no_limit())
                    .await
                    .unwrap()
                    .insert(String::from("Value 2"));

                map.time_provider().advance_time(Duration::from_millis(100));

                let old_enough_iterator =
                    map.$lock_entries_unlocked_for_at_least(Duration::from_millis(500));

                // Locking another entry should work and not interfere with the iterator
                let guard = map.async_lock(2, AsyncLimit::no_limit()).await.unwrap();
                std::mem::drop(guard);

                let old_enough: Vec<(i64, String)> = old_enough_iterator
                    .map(|guard| (*guard.key(), guard.value().cloned().unwrap()))
                    .collect();
                crate::tests::assert_vec_eq_unordered(
                    vec![(1, String::from("Value 1"))],
                    old_enough,
                );
            }

            // The following tests are about entries that are in the map, are not locked, and
            // don't have a value. Such an entry exists for as long as somebody has a reference to
            // an entry without value but hasn't locked it. A locking call is in that state between
            // looking the entry up and locking it. The tests get there with
            // `LockableMapImpl::hold_entry_without_locking_it`. Those entries are not
            // entries that "were unlocked for at least the given duration", they don't even
            // carry a timestamp, so they must be skipped.
            //
            // The scenarios run in `run_with_timeout` because the bug they are regression tests
            // for was a deadlock.

            #[test]
            fn entry_without_value_because_it_was_removed() {
                let (old_enough, keys_afterwards) =
                    crate::tests::run_with_timeout(Duration::from_secs(10), || {
                        futures::executor::block_on(async {
                            let map = $create_map;
                            map.async_lock(1, AsyncLimit::no_limit())
                                .await
                                .unwrap()
                                .insert(String::from("Value 1"));
                            map.async_lock(2, AsyncLimit::no_limit())
                                .await
                                .unwrap()
                                .insert(String::from("Value 2"));

                            // Somebody has a reference to entry 1 but hasn't locked it
                            let reference_to_entry_1 =
                                LockableMapImpl::hold_entry_without_locking_it(&map.map_impl, &1)
                                    .unwrap();

                            // Entry 1 loses its value. It still has to stay in the map
                            // for as long as somebody has a reference to it.
                            map.async_lock(1, AsyncLimit::no_limit())
                                .await
                                .unwrap()
                                .remove();
                            assert_eq!(2, map.num_entries_or_locked());

                            map.time_provider().advance_time(Duration::from_secs(1));

                            let old_enough: Vec<(i64, String)> = map
                                .$lock_entries_unlocked_for_at_least(Duration::from_millis(500))
                                .map(|guard| (*guard.key(), guard.value().cloned().unwrap()))
                                .collect();

                            // And the map still works afterwards
                            std::mem::drop(reference_to_entry_1);
                            (old_enough, map.keys_with_entries_or_locked())
                        })
                    });
                crate::tests::assert_vec_eq_unordered(
                    vec![(2, String::from("Value 2"))],
                    old_enough,
                );
                assert_eq!(vec![2], keys_afterwards);
            }

            #[test]
            fn entry_without_value_because_it_was_only_locked() {
                let (old_enough, keys_afterwards) =
                    crate::tests::run_with_timeout(Duration::from_secs(10), || {
                        futures::executor::block_on(async {
                            let map = $create_map;
                            map.async_lock(2, AsyncLimit::no_limit())
                                .await
                                .unwrap()
                                .insert(String::from("Value 2"));

                            // Key 1 gets locked, which creates an entry for it, but it never
                            // gets a value. Unlocking it can't remove that entry from the map
                            // because by then somebody else has a reference to it.
                            let guard = map.async_lock(1, AsyncLimit::no_limit()).await.unwrap();
                            let reference_to_entry_1 =
                                LockableMapImpl::hold_entry_without_locking_it(&map.map_impl, &1)
                                    .unwrap();
                            std::mem::drop(guard);
                            assert_eq!(2, map.num_entries_or_locked());

                            map.time_provider().advance_time(Duration::from_secs(1));

                            let old_enough: Vec<(i64, String)> = map
                                .$lock_entries_unlocked_for_at_least(Duration::from_millis(500))
                                .map(|guard| (*guard.key(), guard.value().cloned().unwrap()))
                                .collect();

                            // And the map still works afterwards
                            std::mem::drop(reference_to_entry_1);
                            (old_enough, map.keys_with_entries_or_locked())
                        })
                    });
                crate::tests::assert_vec_eq_unordered(
                    vec![(2, String::from("Value 2"))],
                    old_enough,
                );
                assert_eq!(vec![2], keys_afterwards);
            }

            #[test]
            fn entries_behind_an_entry_without_value_are_still_returned() {
                let old_enough = crate::tests::run_with_timeout(Duration::from_secs(10), || {
                    futures::executor::block_on(async {
                        let map = $create_map;
                        for key in [1, 2, 3] {
                            map.async_lock(key, AsyncLimit::no_limit())
                                .await
                                .unwrap()
                                .insert(format!("Value {key}"));
                        }

                        // Somebody has a reference to entry 1 but hasn't locked it
                        let reference_to_entry_1 =
                            LockableMapImpl::hold_entry_without_locking_it(&map.map_impl, &1)
                                .unwrap();

                        // Entry 1 loses its value, and then entry 3 gets used.
                        // That makes entry 2 the least recently used one, followed by 1 and 3.
                        map.async_lock(1, AsyncLimit::no_limit())
                            .await
                            .unwrap()
                            .remove();
                        std::mem::drop(map.async_lock(3, AsyncLimit::no_limit()).await.unwrap());
                        assert_eq!(vec![2, 1, 3], map.keys_with_entries_or_locked());

                        map.time_provider().advance_time(Duration::from_secs(1));

                        let old_enough: Vec<(i64, String)> = map
                            .$lock_entries_unlocked_for_at_least(Duration::from_millis(500))
                            .map(|guard| (*guard.key(), guard.value().cloned().unwrap()))
                            .collect();

                        // Dropping the reference removes the entry without value
                        std::mem::drop(reference_to_entry_1);
                        assert_eq!(vec![2, 3], map.keys_with_entries_or_locked());
                        old_enough
                    })
                });
                crate::tests::assert_vec_eq_unordered(
                    vec![(2, String::from("Value 2")), (3, String::from("Value 3"))],
                    old_enough,
                );
            }

            // The call has to look at the first entry that isn't old enough to know where to stop.
            // The following tests are about that entry: Looking at it must not count as having unlocked it.

            #[tokio::test]
            async fn entry_that_is_not_old_enough_keeps_its_age() {
                let map = $create_map;
                map.async_lock(1, AsyncLimit::no_limit())
                    .await
                    .unwrap()
                    .insert(String::from("Value 1"));

                // The entry was unlocked 400ms ago, which isn't old enough
                map.time_provider().advance_time(Duration::from_millis(400));
                let old_enough: Vec<i64> = map
                    .$lock_entries_unlocked_for_at_least(Duration::from_millis(500))
                    .map(|guard| *guard.key())
                    .collect();
                assert_eq!(Vec::<i64>::new(), old_enough);

                // Now it was unlocked 800ms ago
                map.time_provider().advance_time(Duration::from_millis(400));
                let old_enough: Vec<i64> = map
                    .$lock_entries_unlocked_for_at_least(Duration::from_millis(500))
                    .map(|guard| *guard.key())
                    .collect();
                assert_eq!(vec![1], old_enough);
            }

            #[tokio::test]
            async fn entry_behind_the_returned_ones_keeps_its_age() {
                let map = $create_map;
                map.async_lock(1, AsyncLimit::no_limit())
                    .await
                    .unwrap()
                    .insert(String::from("Value 1"));
                map.time_provider().advance_time(Duration::from_millis(300));
                map.async_lock(2, AsyncLimit::no_limit())
                    .await
                    .unwrap()
                    .insert(String::from("Value 2"));
                map.time_provider().advance_time(Duration::from_millis(300));

                // Entry 1 was unlocked 600ms ago and entry 2 300ms ago.
                // The call returns entry 1, which we remove, and stops at entry 2.
                let old_enough: Vec<i64> = map
                    .$lock_entries_unlocked_for_at_least(Duration::from_millis(500))
                    .map(|mut guard| {
                        guard.remove();
                        *guard.key()
                    })
                    .collect();
                assert_eq!(vec![1], old_enough);

                // Now entry 2 was unlocked 600ms ago
                map.time_provider().advance_time(Duration::from_millis(300));
                let old_enough: Vec<i64> = map
                    .$lock_entries_unlocked_for_at_least(Duration::from_millis(500))
                    .map(|guard| *guard.key())
                    .collect();
                assert_eq!(vec![2], old_enough);
            }

            #[tokio::test]
            async fn calling_it_more_often_than_the_duration() {
                let map = $create_map;
                for key in [1, 2, 3] {
                    map.async_lock(key, AsyncLimit::no_limit())
                        .await
                        .unwrap()
                        .insert(format!("Value {key}"));
                }

                // Every 100ms, remove the entries that were unlocked for at least 500ms
                let mut removed = vec![];
                for round in 1..=10 {
                    map.time_provider().advance_time(Duration::from_millis(100));
                    for mut guard in
                        map.$lock_entries_unlocked_for_at_least(Duration::from_millis(500))
                    {
                        removed.push((round, *guard.key()));
                        guard.remove();
                    }
                }
                // Nothing in the first four rounds, and everything in the fifth one
                crate::tests::assert_vec_eq_unordered(vec![(5, 1), (5, 2), (5, 3)], removed);
            }

            #[tokio::test]
            async fn entry_behind_a_locked_entry_keeps_its_age() {
                let map = $create_map;
                // Entry 1 stays locked and is in front of entry 2 in the LRU order
                let mut guard1 = map.async_lock(1, AsyncLimit::no_limit()).await.unwrap();
                guard1.insert(String::from("Value 1"));
                map.async_lock(2, AsyncLimit::no_limit())
                    .await
                    .unwrap()
                    .insert(String::from("Value 2"));
                assert_eq!(vec![1, 2], map.keys_with_entries_or_locked());

                // Entry 2 was unlocked 400ms ago, which isn't old enough
                map.time_provider().advance_time(Duration::from_millis(400));
                let old_enough: Vec<i64> = map
                    .$lock_entries_unlocked_for_at_least(Duration::from_millis(500))
                    .map(|guard| *guard.key())
                    .collect();
                assert_eq!(Vec::<i64>::new(), old_enough);

                // Now it was unlocked 800ms ago. The call skips entry 1, which is locked, and returns entry 2.
                map.time_provider().advance_time(Duration::from_millis(400));
                let old_enough: Vec<i64> = map
                    .$lock_entries_unlocked_for_at_least(Duration::from_millis(500))
                    .map(|guard| *guard.key())
                    .collect();
                assert_eq!(vec![2], old_enough);
            }

            #[tokio::test]
            async fn returned_entry_counts_as_unlocked_when_its_guard_gets_dropped() {
                // Unlike an entry that the call only looked at, an entry that it returned was locked for the caller
                let map = $create_map;
                map.async_lock(1, AsyncLimit::no_limit())
                    .await
                    .unwrap()
                    .insert(String::from("Value 1"));
                map.time_provider().advance_time(Duration::from_secs(1));

                let guards: Vec<_> = map
                    .$lock_entries_unlocked_for_at_least(Duration::from_millis(500))
                    .collect();
                assert_eq!(1, guards.len());
                map.time_provider().advance_time(Duration::from_millis(300));
                std::mem::drop(guards);

                // 300ms after the guard got dropped, the entry isn't old enough
                map.time_provider().advance_time(Duration::from_millis(300));
                let old_enough: Vec<i64> = map
                    .$lock_entries_unlocked_for_at_least(Duration::from_millis(500))
                    .map(|guard| *guard.key())
                    .collect();
                assert_eq!(Vec::<i64>::new(), old_enough);
            }

            #[tokio::test]
            async fn duration_longer_than_the_clock_can_go_back() {
                // No clock can go back from now by `Duration::MAX`, so `now - duration` can't be computed.
                // No entry can have been unlocked for that long, and the call has to return nothing.
                let map = $create_map;
                for key in [1, 2] {
                    map.async_lock(key, AsyncLimit::no_limit())
                        .await
                        .unwrap()
                        .insert(format!("Value {key}"));
                }
                map.time_provider().advance_time(Duration::from_secs(1));

                let old_enough: Vec<i64> = map
                    .$lock_entries_unlocked_for_at_least(Duration::MAX)
                    .map(|guard| *guard.key())
                    .collect();
                assert_eq!(Vec::<i64>::new(), old_enough);

                // And that call left the entries as they were
                let old_enough: Vec<i64> = map
                    .$lock_entries_unlocked_for_at_least(Duration::from_millis(500))
                    .map(|guard| *guard.key())
                    .collect();
                crate::tests::assert_vec_eq_unordered(vec![1, 2], old_enough);
            }
        };
    }

    mod lock_entries_unlocked_for_at_least {
        use super::*;

        instantiate_lock_entries_unlocked_for_at_least_tests!(
            LockableLruCache::<i64, String, MockTime>::new(),
            lock_entries_unlocked_for_at_least
        );
    }

    mod lock_entries_unlocked_for_at_least_owned {
        use super::*;

        instantiate_lock_entries_unlocked_for_at_least_tests!(
            Arc::new(LockableLruCache::<i64, String, MockTime>::new()),
            lock_entries_unlocked_for_at_least_owned
        );
    }

    #[test]
    fn lock_entries_unlocked_for_at_least_owned_doesnt_borrow_the_arc() {
        // The returned iterator has a reference to the map of its own, so it can be moved to another thread
        let map = Arc::new(LockableLruCache::<i64, String>::new());
        map.blocking_lock(1, SyncLimit::no_limit())
            .unwrap()
            .insert(String::from("Value 1"));

        let guards = map.lock_entries_unlocked_for_at_least_owned(Duration::ZERO);
        let thread =
            std::thread::spawn(move || guards.map(|guard| *guard.key()).collect::<Vec<_>>());
        assert_eq!(vec![1], thread.join().unwrap());
    }

    /// Unlocking an entry counts as unlocking it also if a lock request waits for the entry at that moment.
    /// The request here gives up after it was handed the lock, so the unlock of the guard stays the last one.
    #[test]
    fn unlocking_an_entry_that_a_lock_request_waits_for_sets_the_time_of_the_last_unlock() {
        use std::future::Future;
        use std::task::{Context, Waker};

        let map = LockableLruCache::<i64, String, MockTime>::new();
        let mut holder = map.blocking_lock(1, SyncLimit::no_limit()).unwrap();
        holder.insert(String::from("Value 1"));

        let mut request = Box::pin(map.async_lock(1, AsyncLimit::no_limit()));
        assert!(
            request
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop()))
                .is_pending(),
            "The request must be waiting for the key now"
        );

        // The entry gets unlocked one second after it got its value. The request is handed the lock and gives
        // it up without having used the entry.
        map.time_provider().advance_time(Duration::from_secs(1));
        std::mem::drop(holder);
        std::mem::drop(request);

        // 400ms after the unlock, the entry isn't old enough. Counted from when it got its value, it would be.
        map.time_provider().advance_time(Duration::from_millis(400));
        let old_enough: Vec<i64> = map
            .lock_entries_unlocked_for_at_least(Duration::from_millis(500))
            .map(|guard| *guard.key())
            .collect();
        assert_eq!(Vec::<i64>::new(), old_enough);

        // 800ms after the unlock, it is
        map.time_provider().advance_time(Duration::from_millis(400));
        let old_enough: Vec<i64> = map
            .lock_entries_unlocked_for_at_least(Duration::from_millis(500))
            .map(|guard| *guard.key())
            .collect();
        assert_eq!(vec![1], old_enough);
    }

    mod try_lock_while_another_thread_calls_lock_entries_unlocked_for_at_least {
        // `lock_entries_unlocked_for_at_least` locks some entries for a moment to look at them, while it holds the
        // map-wide lock: the first unlocked entry that isn't old enough, where it stops, and entries without value,
        // which it skips. Nobody holds such an entry, so a `try_lock` for its key must still get the lock.
        //
        // A race test, see `try_lock_while_another_thread_scans`. It runs in `run_with_timeout`
        // because a mistake in the code that runs under the map-wide lock can deadlock.

        use super::*;
        use crate::InfallibleUnwrap;

        // The mocked clock doesn't advance, so no entry is ever old enough
        type Map = LockableLruCache<i64, String, MockTime>;

        fn scan(map: &Map) {
            let returned = map
                .lock_entries_unlocked_for_at_least(Duration::from_millis(500))
                .count();
            assert_eq!(0, returned);
        }

        fn try_lock(map: &Map) -> bool {
            map.try_lock(1, SyncLimit::no_limit())
                .infallible_unwrap()
                .is_some()
        }

        fn try_lock_async(map: &Map) -> bool {
            futures::executor::block_on(map.try_lock_async(1, AsyncLimit::no_limit()))
                .infallible_unwrap()
                .is_some()
        }

        fn race_on_the_entry_it_stops_at(
            try_lock_key_1: fn(&Map) -> bool,
        ) -> crate::tests::TryLockRace {
            crate::tests::run_with_timeout(Duration::from_secs(60), move || {
                let map = Map::new();
                map.blocking_lock(1, SyncLimit::no_limit())
                    .infallible_unwrap()
                    .insert(String::from("Value 1"));

                // Key 1 has a value and nobody holds it. It isn't old enough, so the scan stops at it.
                assert_eq!(
                    Some(&String::from("Value 1")),
                    map.try_lock(1, SyncLimit::no_limit())
                        .infallible_unwrap()
                        .expect("Key 1 is locked")
                        .value()
                );
                scan(&map);

                let race = crate::tests::try_lock_while_another_thread_scans(
                    || try_lock_key_1(&map),
                    || scan(&map),
                );

                assert_eq!(vec![1], map.keys_with_entries_or_locked());
                race
            })
        }

        fn race_on_an_entry_without_value(
            try_lock_key_1: fn(&Map) -> bool,
        ) -> crate::tests::TryLockRace {
            crate::tests::run_with_timeout(Duration::from_secs(60), move || {
                let map = Arc::new(Map::new());
                let guard = map
                    .blocking_lock(1, SyncLimit::no_limit())
                    .infallible_unwrap();
                let reference_to_entry_1 =
                    LockableMapImpl::hold_entry_without_locking_it(Arc::clone(&map), &1).unwrap();
                std::mem::drop(guard);

                // Key 1 has an entry without value, and nobody holds it
                assert_eq!(vec![1], map.keys_with_entries_or_locked());
                assert_eq!(
                    None,
                    map.try_lock(1, SyncLimit::no_limit())
                        .infallible_unwrap()
                        .expect("Key 1 is locked")
                        .value()
                );
                scan(&map);

                let race = crate::tests::try_lock_while_another_thread_scans(
                    || try_lock_key_1(&map),
                    || scan(&map),
                );

                // Without the reference, the entry without value gets removed
                std::mem::drop(reference_to_entry_1);
                assert_eq!(Vec::<i64>::new(), map.keys_with_entries_or_locked());
                race
            })
        }

        #[test]
        fn try_lock_on_the_entry_it_stops_at() {
            race_on_the_entry_it_stops_at(try_lock).assert_every_call_got_the_lock();
        }

        #[test]
        fn try_lock_async_on_the_entry_it_stops_at() {
            race_on_the_entry_it_stops_at(try_lock_async).assert_every_call_got_the_lock();
        }

        #[test]
        fn try_lock_on_an_entry_without_value() {
            race_on_an_entry_without_value(try_lock).assert_every_call_got_the_lock();
        }

        #[test]
        fn try_lock_async_on_an_entry_without_value() {
            race_on_an_entry_without_value(try_lock_async).assert_every_call_got_the_lock();
        }
    }

    #[tokio::test]
    async fn lock_all_entries_doesnt_change_the_lru_order() {
        use futures::stream::StreamExt;

        // A stream going through all entries isn't a use of those entries. Only locking an entry by its key is.
        let map = LockableLruCache::<i64, String>::new();
        for key in [1, 2, 3] {
            map.async_lock(key, AsyncLimit::no_limit())
                .await
                .unwrap()
                .insert(format!("Value {key}"));
        }
        assert_eq!(vec![1, 2, 3], map.keys_with_entries_or_locked());

        // The stream returns the least recently used entry first, and that entry stays the least recently used one
        let mut stream = map.lock_all_entries().await;
        assert_eq!(1, *stream.next().await.unwrap().key());
        assert_eq!(vec![1, 2, 3], map.keys_with_entries_or_locked());

        // And the same after the stream returned all entries
        assert_eq!(2, stream.count().await);
        assert_eq!(vec![1, 2, 3], map.keys_with_entries_or_locked());
    }

    #[tokio::test]
    async fn unlocking_a_key_doesnt_change_the_lru_order() {
        // Only locking an entry by its key is a use of it. Unlocking it isn't, also not for a key without a value
        // whose entry stays in the cache because another lock request waits for it.
        let map = LockableLruCache::<i64, String>::new();
        let guard = map.async_lock(1, AsyncLimit::no_limit()).await.unwrap();
        let mut lock_request = Box::pin(map.async_lock(1, AsyncLimit::no_limit()));
        assert!(futures::poll!(lock_request.as_mut()).is_pending());
        map.async_lock(2, AsyncLimit::no_limit())
            .await
            .unwrap()
            .insert(String::from("Value 2"));
        assert_eq!(vec![1, 2], map.keys_with_entries_or_locked());

        std::mem::drop(guard);
        assert_eq!(vec![1, 2], map.keys_with_entries_or_locked());

        // And the same for the lock request, which gives the key a value
        lock_request.await.unwrap().insert(String::from("Value 1"));
        assert_eq!(vec![1, 2], map.keys_with_entries_or_locked());
    }

    #[tokio::test]
    async fn lock_all_entries_returns_an_entry_it_waited_for_before_the_keys_that_are_left() {
        use futures::stream::StreamExt;

        // The stream holds the lock of an entry that it waited for from the moment the entry gets unlocked.
        // It must not hold it while it goes on with other keys. This test needs the order of the LRU cache:
        // the stream goes through the keys in that order, so the entry it waits for can be in the middle.
        let map = LockableLruCache::<i64, String>::new();
        let mut guard_1 = map.async_lock(1, AsyncLimit::no_limit()).await.unwrap();
        guard_1.insert(String::from("Value 1"));
        for key in [2, 3] {
            map.async_lock(key, AsyncLimit::no_limit())
                .await
                .unwrap()
                .insert(format!("Value {key}"));
        }
        assert_eq!(vec![1, 2, 3], map.keys_with_entries_or_locked());

        // Key 1 is locked, so the stream starts waiting for it and returns key 2
        let mut stream = map.lock_all_entries().await;
        assert_eq!(2, *stream.next().await.unwrap().key());

        // Key 1 gets unlocked. The stream was waiting for it, so it has its lock now. It hasn't locked key 3.
        std::mem::drop(guard_1);
        assert!(
            map.try_lock(1, SyncLimit::no_limit()).unwrap().is_none(),
            "Test setup failed: The stream didn't wait for key 1"
        );
        assert!(
            map.try_lock(3, SyncLimit::no_limit()).unwrap().is_some(),
            "Test setup failed: Key 3 is locked"
        );

        // The stream returns key 1 before it goes on with key 3
        let guard = stream.next().await.unwrap();
        assert_eq!(
            1,
            *guard.key(),
            "The stream went on with the keys that are left while it had the lock of key 1"
        );
        assert!(
            map.try_lock(3, SyncLimit::no_limit()).unwrap().is_some(),
            "The stream has locked key 3, which it hasn't returned"
        );
        std::mem::drop(guard);
        assert_eq!(3, *stream.next().await.unwrap().key());
        assert!(stream.next().await.is_none());
    }

    #[test]
    fn test_default() {
        let lockable_map: LockableLruCache<i64, String> = Default::default();
        assert_eq!(0, lockable_map.num_entries_or_locked());
    }

    /// The iterators of guards that only [LockableLruCache] has. See the module `send_and_sync` of the test macro
    /// for the rest of the API.
    mod lock_entries_unlocked_for_at_least_send_and_sync {
        use super::*;
        use crate::tests::{SendButNotSyncKey, assert_send};
        use std::cell::Cell;

        #[test]
        fn values_that_are_send_but_not_sync() {
            let map = Arc::new(LockableLruCache::<i64, Cell<i64>>::new());
            assert_send(&map.lock_entries_unlocked_for_at_least(Duration::ZERO));
            assert_send(&map.lock_entries_unlocked_for_at_least_owned(Duration::ZERO));
        }

        #[test]
        fn keys_that_are_send_but_not_sync() {
            let map = Arc::new(LockableLruCache::<SendButNotSyncKey, String>::new());
            assert_send(&map.lock_entries_unlocked_for_at_least(Duration::ZERO));
            assert_send(&map.lock_entries_unlocked_for_at_least_owned(Duration::ZERO));
        }
    }
}
