use futures::stream::Stream;
use std::borrow::Borrow;
use std::collections::VecDeque;
use std::collections::hash_map::{self, HashMap};
use std::fmt::Debug;
use std::hash::Hash;
use std::sync::Arc;
use tokio::sync::Mutex;

use super::guard::Guard;
use super::limit::{AsyncLimit, SyncLimit};
use super::lockable_map_impl::LockableMapImpl;
use super::lockable_trait::Lockable;
use super::map_like::MapLike;
use crate::lockable_map_impl::{Entry, EntryValue, LockableMapConfig};
use crate::map_like::GetOrInsertNoneResult;
use crate::utils::primary_arc::{PrimaryArc, WeakArc};

/// The map behind a [LockableHashMap]: a [HashMap] that also knows in which order its entries were inserted,
/// which is the order in which a limit evicts them.
pub struct HashMapWithInsertionOrder<K, V> {
    entries: HashMap<K, Entry<V>>,
    /// `None` until the first call of [MapLike::track_eviction_order], so that a map that never gets locked with a
    /// limit doesn't pay for it.
    ///
    /// Each entry of the map has one item here, with its key and a [WeakArc] to it, in the order in which the
    /// entries were inserted. Entries from before that first call come first, in the order of [HashMap::iter].
    ///
    /// The item of an entry that gets removed is stale. It keeps the allocation of that entry and the clone of its
    /// key alive, and it can be told apart from the item of a new entry of the same key because it doesn't point to
    /// that entry. [MapLike::remove] drops the stale items at the two ends of the queue. The others stay until
    /// [MapLike::eviction_order] gets to them, or until there are more of them than entries plus
    /// [MAX_EXTRA_STALE_ITEMS]: [MapLike::remove] drops all of them then. So the queue never has more than
    /// `2 * entries + MAX_EXTRA_STALE_ITEMS` items.
    insertion_order: Option<InsertionOrder<K, V>>,
}

type InsertionOrder<K, V> = VecDeque<(K, WeakArc<Mutex<EntryValue<V>>>)>;

/// So that a map with few entries doesn't go through its whole queue on every other [MapLike::remove]
const MAX_EXTRA_STALE_ITEMS: usize = 16;

impl<K, V> MapLike<K, Entry<V>> for HashMapWithInsertionOrder<K, V>
where
    K: Eq + PartialEq + Hash + Clone,
{
    type ItemIter<'a>
        = hash_map::Iter<'a, K, Entry<V>>
    where
        K: 'a,
        V: 'a;

    fn new() -> Self {
        Self {
            entries: HashMap::new(),
            insertion_order: None,
        }
    }

    fn len(&self) -> usize {
        self.entries.len()
    }

    fn get_or_insert_none(&mut self, key: &K) -> GetOrInsertNoneResult<'_, Entry<V>> {
        // TODO Is there a way to only clone the key when the entry doesn't already exist?
        //      Might be possible with the upcoming RawEntry API. If we do that, we may
        //      even be able to remove the `Clone` bound from `K` everywhere in this library.
        match self.entries.entry(key.clone()) {
            hash_map::Entry::Occupied(entry) => GetOrInsertNoneResult::Existing(entry.into_mut()),
            hash_map::Entry::Vacant(entry) => {
                let value = PrimaryArc::new(Mutex::new(EntryValue { value: None }));
                if let Some(insertion_order) = &mut self.insertion_order {
                    insertion_order.push_back((key.clone(), value.downgrade()));
                }
                let new_entry = entry.insert(value);
                GetOrInsertNoneResult::Inserted(new_entry)
            }
        }
    }

    fn peek(&self, key: &K) -> Option<&Entry<V>> {
        self.entries.get(key)
    }

    fn remove(&mut self, key: &K) -> Option<Entry<V>> {
        let removed = self.entries.remove(key)?;
        if let Some(insertion_order) = &mut self.insertion_order {
            // Whoever removes an entry from the map has the last reference to it. So the entries of the other stale
            // items don't exist anymore.
            let is_stale =
                |item: &(K, WeakArc<_>)| !item.1.is_alive() || item.1.points_to(&removed);
            // The stale items at the two ends go right away. That takes care of a key that gets locked and unlocked
            // without getting a value, and of the entries that a limit evicts, unless older ones are locked.
            while insertion_order.back().is_some_and(is_stale) {
                insertion_order.pop_back();
            }
            while insertion_order.front().is_some_and(is_stale) {
                insertion_order.pop_front();
            }
            if insertion_order.len() > 2 * self.entries.len() + MAX_EXTRA_STALE_ITEMS {
                insertion_order.retain(|item| !is_stale(item));
            }
        }
        Some(removed)
    }

    fn iter(&self) -> Self::ItemIter<'_> {
        self.entries.iter()
    }

    fn track_eviction_order(&mut self) {
        if self.insertion_order.is_none() {
            let entries = self.entries.iter();
            let insertion_order = entries.map(|(key, entry)| (key.clone(), entry.downgrade()));
            self.insertion_order = Some(insertion_order.collect());
        }
    }

    fn eviction_order<'a>(&'a mut self) -> impl Iterator<Item = (&'a K, &'a Entry<V>)>
    where
        K: 'a,
        V: 'a,
    {
        let insertion_order = self
            .insertion_order
            .as_mut()
            .expect("track_eviction_order must be called before eviction_order");
        InsertionOrderIter {
            entries: &self.entries,
            num_unvisited: insertion_order.len(),
            num_kept: 0,
            insertion_order,
            referenced_entries: self.entries.iter(),
        }
    }

    #[cfg(any(test, feature = "slow_assertions"))]
    fn assert_invariant(&self) {
        if let Some(insertion_order) = &self.insertion_order {
            // This runs when the map-wide mutex gets locked or unlocked. An entry that was removed from the map
            // doesn't exist anymore then, see [Self::remove]. So the items that are alive are the ones of the entries.
            let num_alive = insertion_order
                .iter()
                .filter(|(_key, entry)| entry.is_alive())
                .count();
            assert_eq!(
                self.entries.len(),
                num_alive,
                "Each entry must have exactly one item in the insertion order"
            );
            assert!(
                insertion_order.len() <= 2 * self.entries.len() + MAX_EXTRA_STALE_ITEMS,
                "Too many stale items in the insertion order"
            );
        }
    }
}

impl<K, V> IntoIterator for HashMapWithInsertionOrder<K, V> {
    type Item = (K, Entry<V>);
    type IntoIter = hash_map::IntoIter<K, Entry<V>>;

    fn into_iter(self) -> Self::IntoIter {
        self.entries.into_iter()
    }
}

/// The iterator of [HashMapWithInsertionOrder::eviction_order].
///
/// It takes the items from the front of `insertion_order` one by one, drops the stale ones and puts the others
/// to the back. When it gets dropped, it rotates those to the front again, so the order stays as it was.
///
/// It returns the entry of an item only if nobody but the map has a reference to it, which the item tells
/// without a lookup in the map. The other entries are locked, or somebody is about to lock them or has just
/// unlocked them and hasn't done the cleanup yet. They come last, in the order of the [HashMap].
struct InsertionOrderIter<'a, K, V> {
    entries: &'a HashMap<K, Entry<V>>,
    insertion_order: &'a mut InsertionOrder<K, V>,
    /// The number of items at the front that the iterator hasn't taken yet
    num_unvisited: usize,
    /// The number of items that the iterator has put to the back
    num_kept: usize,
    /// Where the iterator is in the map, once it is through with `insertion_order`
    referenced_entries: hash_map::Iter<'a, K, Entry<V>>,
}

impl<'a, K, V> Iterator for InsertionOrderIter<'a, K, V>
where
    K: Eq + Hash,
{
    type Item = (&'a K, &'a Entry<V>);

    fn next(&mut self) -> Option<Self::Item> {
        let entries = self.entries;
        while self.num_unvisited > 0 {
            self.num_unvisited -= 1;
            let item = self.insertion_order.pop_front()?;
            let entry = match item.1.num_references() {
                // The entry doesn't exist anymore, so the item is stale
                0 => continue,
                // Only the map has a reference to the entry, if it is still in the map.
                // If it isn't, or if its key has a new entry by now, the item is stale.
                1 => {
                    let entry = entries.get_key_value(&item.0);
                    let entry = entry.filter(|(_key, entry)| item.1.points_to(entry));
                    if entry.is_none() {
                        continue;
                    }
                    entry
                }
                _ => None,
            };
            self.insertion_order.push_back(item);
            self.num_kept += 1;
            if entry.is_some() {
                return entry;
            }
        }
        self.referenced_entries
            .find(|(_key, entry)| entry.num_replicas() > 0)
    }
}

impl<K, V> Drop for InsertionOrderIter<'_, K, V> {
    fn drop(&mut self) {
        self.insertion_order.rotate_right(self.num_kept);
    }
}

#[derive(Clone)]
pub struct LockableHashMapConfig;

impl LockableMapConfig for LockableHashMapConfig {
    type WrappedV<V> = V;
    type MapImpl<K, V>
        = HashMapWithInsertionOrder<K, V>
    where
        K: Eq + PartialEq + Hash + Clone;

    fn borrow_value<V>(v: &V) -> &V {
        v
    }
    fn borrow_value_mut<V>(v: &mut V) -> &mut V {
        v
    }
    fn wrap_value<V>(&self, v: V) -> V {
        v
    }
    fn unwrap_value<V>(v: V) -> V {
        v
    }
    fn on_unlock<V>(&self, _v: Option<&mut V>) {
        // no-op
    }
}

/// A threadsafe hash map where individual keys can be locked/unlocked, even if there is no entry for this key in the map.
/// It initially considers all keys as "unlocked", but they can be locked and if a second thread tries to acquire a lock
/// for the same key, they will have to wait.
///
/// ```
/// use lockable::{AsyncLimit, LockableHashMap};
///
/// let lockable_map: LockableHashMap<i64, String> = LockableHashMap::new();
/// # tokio::runtime::Runtime::new().unwrap().block_on(async {
/// let entry1 = lockable_map.async_lock(4, AsyncLimit::no_limit()).await?;
/// let entry2 = lockable_map.async_lock(5, AsyncLimit::no_limit()).await?;
///
/// // This next line would cause a deadlock or panic because `4` is already locked on this thread
/// // let entry3 = lockable_map.async_lock(4, AsyncLimit::no_limit()).await?;
///
/// // After dropping the corresponding guard, we can lock it again
/// std::mem::drop(entry1);
/// let entry3 = lockable_map.async_lock(4, AsyncLimit::no_limit()).await?;
/// # Ok::<(), !>(())}).unwrap();
/// ```
///
/// The guards holding a lock for an entry can be used to insert that entry to the hash map, remove
/// it from the hash map, or to modify the value of an existing entry.
///
/// ```
/// use lockable::{AsyncLimit, LockableHashMap};
///
/// # tokio::runtime::Runtime::new().unwrap().block_on(async {
/// async fn insert_entry(
///     lockable_map: &LockableHashMap<i64, String>,
/// ) -> Result<(), !> {
///     let mut entry_guard = lockable_map.async_lock(4, AsyncLimit::no_limit()).await?;
///     entry_guard.insert(String::from("Hello World"));
///     Ok(())
/// }
///
/// async fn remove_entry(
///     lockable_map: &LockableHashMap<i64, String>,
/// ) -> Result<(), !> {
///     let mut entry_guard = lockable_map.async_lock(4, AsyncLimit::no_limit()).await?;
///     entry_guard.remove();
///     Ok(())
/// }
///
/// let lockable_map: LockableHashMap<i64, String> = LockableHashMap::new();
/// assert_eq!(
///     None,
///     lockable_map
///         .async_lock(4, AsyncLimit::no_limit())
///         .await?
///         .value()
/// );
/// insert_entry(&lockable_map).await;
/// assert_eq!(
///     Some(&String::from("Hello World")),
///     lockable_map
///         .async_lock(4, AsyncLimit::no_limit())
///         .await?
///         .value()
/// );
/// remove_entry(&lockable_map).await;
/// assert_eq!(
///     None,
///     lockable_map
///         .async_lock(4, AsyncLimit::no_limit())
///         .await?
///         .value()
/// );
/// # Ok::<(), !>(())}).unwrap();
/// ```
///
///
/// You can use an arbitrary type to index hash map entries by, as long as that type implements [PartialEq] + [Eq] + [Hash] + [Clone].
///
/// ```
/// use lockable::{AsyncLimit, LockableHashMap};
///
/// #[derive(PartialEq, Eq, Hash, Clone)]
/// struct CustomLockKey(u32);
///
/// let lockable_map: LockableHashMap<CustomLockKey, String> = LockableHashMap::new();
/// # tokio::runtime::Runtime::new().unwrap().block_on(async {
/// let guard = lockable_map
///     .async_lock(CustomLockKey(4), AsyncLimit::no_limit())
///     .await?;
/// # Ok::<(), !>(())}).unwrap();
/// ```
///
/// It is a logic error for a key to be modified in such a way that its hash, as determined by the [Hash] trait,
/// or its equality, as determined by the [Eq] trait, changes while it is in the map, in a guard, or in a
/// locking call that hasn't finished. This is normally only possible through [Cell](std::cell::Cell),
/// [RefCell](std::cell::RefCell), global state, I/O, or unsafe code. It is also a logic error for [Clone] to
/// return a key that isn't equal to the one it was called on. Each guard has its own key, separate from the one
/// in the map: [Guard::key](crate::Guard::key) returns a reference to the guard's key, and what the guard does
/// when it gets dropped depends on that key.
///
/// The behavior resulting from such a logic error is not specified, but it will not be undefined behavior.
/// It isn't limited to the entry of that key: the map can remove the entry of another key, with its value and
/// even while that key is locked, and then let a second caller lock that key at the same time. This could
/// also include panics, after which every call on the map panics as well, incorrect results, aborts, memory
/// leaks, and non-termination.
///
/// Under the hood, a [LockableHashMap] is a [std::collections::HashMap] of [Mutex](tokio::sync::Mutex)es, with some logic making sure that
/// empty entries can also be locked and that there aren't any race conditions when adding or removing entries.
pub struct LockableHashMap<K, V>
where
    K: Eq + PartialEq + Hash + Clone,
{
    map_impl: LockableMapImpl<K, V, LockableHashMapConfig>,
}

impl<K, V> Lockable<K, V> for LockableHashMap<K, V>
where
    K: Eq + PartialEq + Hash + Clone,
{
    type Guard<'a>
        = Guard<K, V, LockableHashMapConfig, &'a LockableMapImpl<K, V, LockableHashMapConfig>>
    where
        K: 'a,
        V: 'a;

    type OwnedGuard = Guard<K, V, LockableHashMapConfig, Arc<LockableHashMap<K, V>>>;

    type SyncLimit<'a, OnEvictFn, E>
        = SyncLimit<
        K,
        V,
        LockableHashMapConfig,
        &'a LockableMapImpl<K, V, LockableHashMapConfig>,
        E,
        OnEvictFn,
    >
    where
        OnEvictFn: FnMut(Vec<Self::Guard<'a>>) -> Result<(), E>,
        K: 'a,
        V: 'a;

    type SyncLimitOwned<OnEvictFn, E>
        = SyncLimit<K, V, LockableHashMapConfig, Arc<LockableHashMap<K, V>>, E, OnEvictFn>
    where
        OnEvictFn: FnMut(Vec<Self::OwnedGuard>) -> Result<(), E>;

    type AsyncLimit<'a, OnEvictFn, E, F>
        = AsyncLimit<
        K,
        V,
        LockableHashMapConfig,
        &'a LockableMapImpl<K, V, LockableHashMapConfig>,
        E,
        F,
        OnEvictFn,
    >
    where
        F: Future<Output = Result<(), E>>,
        OnEvictFn: FnMut(Vec<Self::Guard<'a>>) -> F,
        K: 'a,
        V: 'a;

    type AsyncLimitOwned<OnEvictFn, E, F>
        = AsyncLimit<K, V, LockableHashMapConfig, Arc<LockableHashMap<K, V>>, E, F, OnEvictFn>
    where
        F: Future<Output = Result<(), E>>,
        OnEvictFn: FnMut(Vec<Self::OwnedGuard>) -> F;
}

impl<K, V> LockableHashMap<K, V>
where
    K: Eq + PartialEq + Hash + Clone,
{
    /// Create a new hash map with no entries and no locked keys.
    ///
    /// Examples
    /// -----
    /// ```
    /// use lockable::{AsyncLimit, LockableHashMap};
    ///
    /// let lockable_map: LockableHashMap<i64, String> = LockableHashMap::new();
    /// # tokio::runtime::Runtime::new().unwrap().block_on(async {
    /// let guard = lockable_map.async_lock(4, AsyncLimit::no_limit()).await?;
    /// # Ok::<(), !>(())}).unwrap();
    /// ```
    #[inline]
    pub fn new() -> Self {
        Self {
            map_impl: LockableMapImpl::new(LockableHashMapConfig),
        }
    }

    /// Return the number of map entries.
    ///
    /// Corner case: Currently locked keys are counted even if they don't exist in the map.
    /// A key that several calls wanted to lock at the same time can still be counted for a moment after
    /// the last of them has unlocked it.
    ///
    /// Examples
    /// -----
    /// ```
    /// use lockable::{AsyncLimit, LockableHashMap};
    ///
    /// # tokio::runtime::Runtime::new().unwrap().block_on(async {
    /// let lockable_map = LockableHashMap::<i64, String>::new();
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

    /// Lock a key and return a guard with any potential map entry for that key.
    /// Any changes to that entry will be persisted in the map.
    /// Locking a key prevents any other threads from locking the same key, but the action of locking a key doesn't insert
    /// a map entry by itself. Map entries can be inserted and removed using [Guard::insert] and [Guard::remove] on the returned entry guard.
    ///
    /// If the lock with this key is currently locked by a different thread, then the current thread blocks until it becomes available.
    /// Upon returning, the thread is the only thread with the lock held. A RAII guard is returned to allow scoped unlock
    /// of the lock. When the guard goes out of scope, the lock will be unlocked.
    ///
    /// Don't call this function from async code, use [LockableHashMap::async_lock] there. A call from async code doesn't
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
    ///   this function panics if the key has a value in the map, or is locked, or other calls are waiting to lock it.
    ///   It then locks the key with [tokio::sync::Mutex::blocking_lock_owned], which panics there, also if the key isn't
    ///   locked. A key without a value that nobody has locked or is waiting for gets locked without waiting, and then
    ///   this function doesn't panic. For a moment after several calls wanted to lock the key at the same time, it
    ///   can still panic. Under other async runtimes, it doesn't panic.
    ///
    /// Examples
    /// -----
    /// ```
    /// use lockable::{LockableHashMap, SyncLimit};
    ///
    /// # (|| {
    /// let lockable_map = LockableHashMap::<i64, String>::new();
    /// let guard1 = lockable_map.blocking_lock(4, SyncLimit::no_limit())?;
    /// let guard2 = lockable_map.blocking_lock(5, SyncLimit::no_limit())?;
    ///
    /// // This next line would cause a deadlock or panic because `4` is already locked on this thread
    /// // let guard3 = lockable_map.blocking_lock(4, SyncLimit::no_limit())?;
    ///
    /// // After dropping the corresponding guard, we can lock it again
    /// std::mem::drop(guard1);
    /// let guard3 = lockable_map.blocking_lock(4, SyncLimit::no_limit())?;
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

    /// Lock a lock by key and return a guard with any potential map entry for that key.
    ///
    /// This is identical to [LockableHashMap::blocking_lock], please see documentation for that function for more information.
    /// But different to [LockableHashMap::blocking_lock], [LockableHashMap::blocking_lock_owned] works on an `Arc<LockableHashMap>`
    /// instead of a [LockableHashMap] and returns a [Lockable::OwnedGuard] that binds its lifetime to the [LockableHashMap] in that [Arc].
    /// Such a [Lockable::OwnedGuard] can be more easily moved around than the [Lockable::Guard] returned by [LockableHashMap::blocking_lock].
    ///
    /// Examples
    /// -----
    /// ```
    /// use lockable::{LockableHashMap, SyncLimit};
    /// use std::sync::Arc;
    ///
    /// # (|| {
    /// let lockable_map = Arc::new(LockableHashMap::<i64, String>::new());
    /// let guard1 = lockable_map.blocking_lock_owned(4, SyncLimit::no_limit())?;
    /// let guard2 = lockable_map.blocking_lock_owned(5, SyncLimit::no_limit())?;
    ///
    /// // This next line would cause a deadlock or panic because `4` is already locked on this thread
    /// // let guard3 = lockable_map.blocking_lock_owned(4, SyncLimit::no_limit())?;
    ///
    /// // After dropping the corresponding guard, we can lock it again
    /// std::mem::drop(guard1);
    /// let guard3 = lockable_map.blocking_lock_owned(4, SyncLimit::no_limit())?;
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

    /// Attempts to acquire the lock with the given key and if successful, returns a guard with any potential map entry for that key.
    /// Any changes to that entry will be persisted in the map.
    /// Locking a key prevents any other threads from locking the same key, but the action of locking a key doesn't insert
    /// a map entry by itself. Map entries can be inserted and removed using [Guard::insert] and [Guard::remove] on the returned entry guard.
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
    /// use lockable::{LockableHashMap, SyncLimit};
    ///
    /// # (|| {
    /// let lockable_map: LockableHashMap<i64, String> = LockableHashMap::new();
    /// let guard1 = lockable_map.blocking_lock(4, SyncLimit::no_limit())?;
    /// let guard2 = lockable_map.blocking_lock(5, SyncLimit::no_limit())?;
    ///
    /// // This next line cannot acquire the lock because `4` is already locked on this thread
    /// let guard3 = lockable_map.try_lock(4, SyncLimit::no_limit())?;
    /// assert!(guard3.is_none());
    ///
    /// // After dropping the corresponding guard, we can lock it again
    /// std::mem::drop(guard1);
    /// let guard3 = lockable_map.try_lock(4, SyncLimit::no_limit())?;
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

    /// Attempts to acquire the lock with the given key and if successful, returns a guard with any potential map entry for that key.
    ///
    /// This is identical to [LockableHashMap::try_lock], please see documentation for that function for more information.
    /// But different to [LockableHashMap::try_lock], [LockableHashMap::try_lock_owned] works on an `Arc<LockableHashMap>`
    /// instead of a [LockableHashMap] and returns a [Lockable::OwnedGuard] that binds its lifetime to the [LockableHashMap] in that [Arc].
    /// Such a [Lockable::OwnedGuard] can be more easily moved around than the [Lockable::Guard] returned by [LockableHashMap::try_lock].
    ///
    /// Examples
    /// -----
    /// ```
    /// use lockable::{LockableHashMap, SyncLimit};
    /// use std::sync::Arc;
    ///
    /// # (||{
    /// let lockable_map = Arc::new(LockableHashMap::<i64, String>::new());
    /// let guard1 = lockable_map.blocking_lock(4, SyncLimit::no_limit())?;
    /// let guard2 = lockable_map.blocking_lock(5, SyncLimit::no_limit())?;
    ///
    /// // This next line cannot acquire the lock because `4` is already locked on this thread
    /// let guard3 = lockable_map.try_lock_owned(4, SyncLimit::no_limit())?;
    /// assert!(guard3.is_none());
    ///
    /// // After dropping the corresponding guard, we can lock it again
    /// std::mem::drop(guard1);
    /// let guard3 = lockable_map.try_lock_owned(4, SyncLimit::no_limit())?;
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
    /// This is identical to [LockableHashMap::try_lock], please see documentation for that function for more information.
    /// But different to [LockableHashMap::try_lock], [LockableHashMap::try_lock_async] takes an [AsyncLimit] instead of a [SyncLimit]
    /// and therefore allows an `async` callback to be specified for when the cache reaches its limit.
    ///
    /// This function does not block and can be used in async contexts.
    ///
    /// Examples
    /// -----
    /// ```
    /// use lockable::{AsyncLimit, LockableHashMap};
    /// use std::sync::Arc;
    ///
    /// # tokio::runtime::Runtime::new().unwrap().block_on(async {
    /// let lockable_map = LockableHashMap::<i64, String>::new();
    /// let guard1 = lockable_map.async_lock(4, AsyncLimit::no_limit()).await?;
    /// let guard2 = lockable_map.async_lock(5, AsyncLimit::no_limit()).await?;
    ///
    /// // This next line cannot acquire the lock because `4` is already locked on this thread
    /// let guard3 = lockable_map
    ///     .try_lock_async(4, AsyncLimit::no_limit())
    ///     .await?;
    /// assert!(guard3.is_none());
    ///
    /// // After dropping the corresponding guard, we can lock it again
    /// std::mem::drop(guard1);
    /// let guard3 = lockable_map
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
    /// This is identical to [LockableHashMap::try_lock_async], please see documentation for that function for more information.
    /// But different to [LockableHashMap::try_lock_async], [LockableHashMap::try_lock_owned_async] works on an `Arc<LockableHashMap>`
    /// instead of a [LockableHashMap] and returns a [Lockable::OwnedGuard] that binds its lifetime to the [LockableHashMap] in that [Arc].
    /// Such a [Lockable::OwnedGuard] can be more easily moved around than the [Lockable::Guard] returned by [LockableHashMap::try_lock_async].
    ///
    /// This is identical to [LockableHashMap::try_lock_owned], please see documentation for that function for more information.
    /// But different to [LockableHashMap::try_lock_owned], [LockableHashMap::try_lock_owned_async] takes an [AsyncLimit] instead of a [SyncLimit]
    /// and therefore allows an `async` callback to be specified for when the cache reaches its limit.
    ///
    /// Examples
    /// -----
    /// ```
    /// use lockable::{AsyncLimit, LockableHashMap};
    /// use std::sync::Arc;
    ///
    /// # tokio::runtime::Runtime::new().unwrap().block_on(async {
    /// let lockable_map = Arc::new(LockableHashMap::<i64, String>::new());
    /// let guard1 = lockable_map.async_lock(4, AsyncLimit::no_limit()).await?;
    /// let guard2 = lockable_map.async_lock(5, AsyncLimit::no_limit()).await?;
    ///
    /// // This next line cannot acquire the lock because `4` is already locked on this thread
    /// let guard3 = lockable_map
    ///     .try_lock_owned_async(4, AsyncLimit::no_limit())
    ///     .await?;
    /// assert!(guard3.is_none());
    ///
    /// // After dropping the corresponding guard, we can lock it again
    /// std::mem::drop(guard1);
    /// let guard3 = lockable_map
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
    + use<K, V, E, F, OnEvictFn>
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
    /// use lockable::{AsyncLimit, LockableHashMap};
    ///
    /// # tokio::runtime::Runtime::new().unwrap().block_on(async {
    /// let lockable_map = LockableHashMap::<i64, String>::new();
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
    /// This is identical to [LockableHashMap::async_lock], please see documentation for that function for more information.
    /// But different to [LockableHashMap::async_lock], [LockableHashMap::async_lock_owned] works on an `Arc<LockableHashMap>`
    /// instead of a [LockableHashMap] and returns a [Lockable::OwnedGuard] that binds its lifetime to the [LockableHashMap] in that [Arc].
    /// Such a [Lockable::OwnedGuard] can be more easily moved around than the [Lockable::Guard] returned by [LockableHashMap::async_lock].
    ///
    /// Examples
    /// -----
    /// ```
    /// use lockable::{AsyncLimit, LockableHashMap};
    /// use std::sync::Arc;
    ///
    /// # tokio::runtime::Runtime::new().unwrap().block_on(async {
    /// let lockable_map = Arc::new(LockableHashMap::<i64, String>::new());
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
    ) -> impl Future<Output = Result<<Self as Lockable<K, V>>::OwnedGuard, E>> + use<K, V, E, F, OnEvictFn>
    where
        F: Future<Output = Result<(), E>>,
        OnEvictFn: FnMut(Vec<<Self as Lockable<K, V>>::OwnedGuard>) -> F,
    {
        // This isn't an `async fn` because its future would borrow `self`. This future has its own clone of the [Arc].
        LockableMapImpl::async_lock(Arc::clone(self), key, limit)
    }

    /// Consumes the hash map and returns an iterator over all of its entries.
    ///
    /// Panics
    /// -----
    /// - The returned iterator panics when it gets to an entry whose [Guard] was leaked, e.g. with [std::mem::forget].
    ///   A leaked guard never unlocks its entry, so the entry can't be returned. This also happens if the key of the guard has no value.
    ///   A guard is also leaked if a future that holds it is leaked. For example, with an [AsyncLimit::SoftLimit], a future returned by
    ///   [LockableHashMap::async_lock] or [LockableHashMap::try_lock_async] can evict other entries: it passes their guards to `on_evict`
    ///   and waits for the future that `on_evict` returns. If it is leaked while that future still holds the guards, they are leaked with it.
    /// - It also panics when it gets to an entry that a future returned by [LockableHashMap::async_lock] or a stream returned by
    ///   [LockableHashMap::lock_all_entries] was waiting to lock when that future or stream was leaked.
    ///
    /// Examples
    /// -----
    /// ```
    /// use lockable::{AsyncLimit, LockableHashMap};
    ///
    /// # tokio::runtime::Runtime::new().unwrap().block_on(async {
    /// let lockable_map = LockableHashMap::<i64, String>::new();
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
        self.map_impl.into_entries_unordered()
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
    /// use lockable::{AsyncLimit, LockableHashMap};
    ///
    /// # tokio::runtime::Runtime::new().unwrap().block_on(async {
    /// let lockable_map = LockableHashMap::<i64, String>::new();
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
    /// use lockable::{AsyncLimit, LockableHashMap};
    ///
    /// # tokio::runtime::Runtime::new().unwrap().block_on(async {
    /// let lockable_map = LockableHashMap::<i64, String>::new();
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
    /// This is identical to [LockableHashMap::lock_all_entries], but it works on
    /// an `Arc<LockableHashMap>` instead of a [LockableHashMap] and returns a
    /// [Lockable::OwnedGuard] that binds its lifetime to the [LockableHashMap] in that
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
    /// use lockable::{AsyncLimit, LockableHashMap};
    /// use std::sync::Arc;
    ///
    /// # tokio::runtime::Runtime::new().unwrap().block_on(async {
    /// let lockable_map = Arc::new(LockableHashMap::<i64, String>::new());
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
    ) -> impl Future<Output = impl Stream<Item = <Self as Lockable<K, V>>::OwnedGuard> + use<K, V>>
    + use<K, V> {
        // This isn't an `async fn` because its future would borrow `self`. This future has its own clone of the [Arc].
        LockableMapImpl::lock_all_entries(Arc::clone(self))
    }
}

impl<K, V> Default for LockableHashMap<K, V>
where
    K: Eq + PartialEq + Hash + Clone,
{
    fn default() -> Self {
        Self::new()
    }
}

// Not derived: `#[derive(Debug)]` would require `K: Debug` and `V: Debug`, but the output shows neither keys nor values.
// The output is the same as that of the derived implementation. It must not lock the map-wide mutex, because `Debug`
// can get called from anywhere, also from code that runs while that mutex is locked.
impl<K, V> Debug for LockableHashMap<K, V>
where
    K: Eq + PartialEq + Hash + Clone,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LockableHashMap")
            .field("map_impl", &self.map_impl)
            .finish()
    }
}

// We implement Borrow<LockableMapImpl> for Arc<LockableHashMap> because that's the way, our LockableMapImpl can "see through" an instance
// of LockableHashMap to get to its "self" parameter in calls like the one in LockableHashMap::blocking_lock_owned.
// Since LockableMapImpl is a type private to this crate, this Borrow doesn't escape crate boundaries.
impl<K, V> Borrow<LockableMapImpl<K, V, LockableHashMapConfig>> for Arc<LockableHashMap<K, V>>
where
    K: Eq + PartialEq + Hash + Clone,
{
    fn borrow(&self) -> &LockableMapImpl<K, V, LockableHashMapConfig> {
        &self.map_impl
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::instantiate_lockable_tests;

    instantiate_lockable_tests!(LockableHashMap);

    #[test]
    fn test_default() {
        let lockable_map: LockableHashMap<i64, String> = Default::default();
        assert_eq!(0, lockable_map.num_entries_or_locked());
    }

    /// With a limit, a [LockableHashMap] evicts the entries that were inserted first.
    mod eviction_order {
        use super::*;
        use crate::tests::assert_vec_eq_unordered;

        type Map = LockableHashMap<i64, String>;

        /// Locks `key` with a limit of `max_entries` and removes the entries that get evicted for it.
        /// Returns the guard and the keys of the evicted entries, in the order in which `on_evict` got them.
        fn lock_with_limit(
            map: &Map,
            key: i64,
            max_entries: usize,
        ) -> (<Map as Lockable<i64, String>>::Guard<'_>, Vec<i64>) {
            let mut evicted = vec![];
            let guard = map
                .blocking_lock(
                    key,
                    SyncLimit::SoftLimit {
                        max_entries: max_entries.try_into().unwrap(),
                        on_evict: |entries| {
                            for mut entry in entries {
                                evicted.push(*entry.key());
                                entry.remove();
                            }
                            Ok::<(), !>(())
                        },
                    },
                )
                .infallible_unwrap();
            (guard, evicted)
        }

        /// Like [lock_with_limit], and gives `key` a value.
        fn insert_with_limit(map: &Map, key: i64, max_entries: usize) -> Vec<i64> {
            let (mut guard, evicted) = lock_with_limit(map, key, max_entries);
            guard.insert(format!("Value {key}"));
            evicted
        }

        fn insert_without_limit(map: &Map, key: i64) {
            map.blocking_lock(key, SyncLimit::no_limit())
                .infallible_unwrap()
                .insert(format!("Value {key}"));
        }

        fn remove(map: &Map, key: i64) {
            let removed = map
                .blocking_lock(key, SyncLimit::no_limit())
                .infallible_unwrap()
                .remove();
            assert_eq!(Some(format!("Value {key}")), removed);
        }

        /// A map with the keys `0..num_entries`, inserted in that order with a limit that they don't reach.
        fn map_with_entries(num_entries: i64) -> Map {
            let map = Map::new();
            for key in 0..num_entries {
                let evicted = insert_with_limit(&map, key, num_entries as usize);
                assert_eq!(Vec::<i64>::new(), evicted);
            }
            map
        }

        /// Evicts the entries of the map one by one and returns their keys in that order.
        fn evict_all(map: &Map) -> Vec<i64> {
            let mut evicted = vec![];
            for _ in 0..map.num_entries_or_locked() {
                // Key -1 has no entry and needs space for one. With a limit of as many entries as the map has,
                // that takes one eviction.
                let (guard, evicted_by_this_call) =
                    lock_with_limit(map, -1, map.num_entries_or_locked());
                assert_eq!(None, guard.value());
                evicted.extend(evicted_by_this_call);
            }
            evicted
        }

        /// A map with a limit of 16 entries gets 2000 keys, one after the other. Each of them has to evict the
        /// oldest entry and not the one that was inserted right before it, so that the newest 16 are left in the end.
        #[test]
        fn evicts_old_entries_and_not_the_one_that_was_inserted_last() {
            const LIMIT: usize = 16;
            const INSERTS: i64 = 2000;
            let map = Map::new();

            let mut evictions = 0;
            let mut evictions_of_the_newest_entry = 0;
            for key in 0..INSERTS {
                for evicted_key in insert_with_limit(&map, key, LIMIT) {
                    evictions += 1;
                    if evicted_key == key - 1 {
                        evictions_of_the_newest_entry += 1;
                    }
                }
            }
            assert_eq!(INSERTS as usize - LIMIT, evictions);

            // The keys are numbered in the order in which they were inserted
            let mut keys = map.keys_with_entries_or_locked();
            keys.sort();
            let num_old_keys = keys.iter().filter(|key| **key < INSERTS / 2).count();
            assert!(
                evictions_of_the_newest_entry == 0 && num_old_keys == 0,
                "{evictions_of_the_newest_entry} of {evictions} evictions removed the entry that had just been \
                 inserted, and {num_old_keys} of the {LIMIT} entries that are left are from the first {} of \
                 {INSERTS} inserts: {keys:?}",
                INSERTS / 2,
            );
            assert_vec_eq_unordered(
                (INSERTS - LIMIT as i64..INSERTS)
                    .map(|key| (key, format!("Value {key}")))
                    .collect(),
                map.into_entries_unordered().collect(),
            );
        }

        #[test]
        fn an_entry_that_was_removed_and_inserted_again_counts_as_new() {
            let map = map_with_entries(8);
            remove(&map, 0);
            remove(&map, 3);
            insert_without_limit(&map, 0);
            assert_eq!(7, map.num_entries_or_locked());

            assert_eq!(vec![1, 2, 4, 5, 6, 7, 0], evict_all(&map));
        }

        /// Unlike in an LRU cache, using an entry doesn't move it to the back.
        #[test]
        fn an_entry_keeps_its_place_for_as_long_as_it_is_in_the_map() {
            let map = map_with_entries(8);
            // Locking it again, with or without a limit
            std::mem::drop(lock_with_limit(&map, 0, 8));
            std::mem::drop(
                map.blocking_lock(1, SyncLimit::no_limit())
                    .infallible_unwrap(),
            );
            // Replacing its value
            insert_without_limit(&map, 2);
            // Removing its value and giving it a new one under the same lock, so that the key never is without entry
            let mut guard = map
                .blocking_lock(3, SyncLimit::no_limit())
                .infallible_unwrap();
            guard.remove();
            guard.insert(String::from("New value"));
            std::mem::drop(guard);
            assert_eq!(8, map.num_entries_or_locked());

            assert_eq!((0..8).collect::<Vec<_>>(), evict_all(&map));
        }

        #[test]
        fn locked_entries_get_stepped_over_and_keep_their_place() {
            let map = map_with_entries(8);
            let guard_0 = map
                .blocking_lock(0, SyncLimit::no_limit())
                .infallible_unwrap();
            let guard_2 = map
                .blocking_lock(2, SyncLimit::no_limit())
                .infallible_unwrap();

            assert_eq!(vec![1], insert_with_limit(&map, 8, 8));
            assert_eq!(vec![3], insert_with_limit(&map, 9, 8));
            std::mem::drop(guard_0);
            std::mem::drop(guard_2);

            assert_eq!(vec![0, 2, 4, 5, 6, 7, 8, 9], evict_all(&map));
        }

        /// The map is above the limit of a locking call for the key that has the oldest entry.
        #[test]
        fn the_entry_that_gets_locked_is_stepped_over_and_keeps_its_place() {
            let map = map_with_entries(8);

            let (guard, evicted) = lock_with_limit(&map, 0, 6);
            assert_eq!(vec![1, 2], evicted);
            assert_eq!(Some(&String::from("Value 0")), guard.value());
            std::mem::drop(guard);

            assert_eq!(vec![0, 3, 4, 5, 6, 7], evict_all(&map));
        }

        /// A lock request that has looked an entry up but hasn't locked it yet has a reference to it. The map
        /// evicts the entries that nobody has a reference to first.
        #[test]
        fn an_entry_that_somebody_is_about_to_lock_is_stepped_over_and_keeps_its_place() {
            let map = map_with_entries(8);
            let reference_to_entry_0 =
                LockableMapImpl::hold_entry_without_locking_it(&map.map_impl, &0).unwrap();

            assert_eq!(vec![1], insert_with_limit(&map, 8, 8));
            std::mem::drop(reference_to_entry_0);

            assert_eq!(vec![0, 2, 3, 4, 5, 6, 7, 8], evict_all(&map));
        }

        /// Once the scan is through the entries that nobody has a reference to, it gets the others, and the entry
        /// it has just locked itself is one of them.
        #[test]
        fn a_scan_that_cant_get_enough_entries_steps_over_the_one_it_has_locked() {
            let map = map_with_entries(2);
            let guard_0 = map
                .blocking_lock(0, SyncLimit::no_limit())
                .infallible_unwrap();

            // A third key with a limit of one entry takes two evictions, but only entry 1 isn't locked
            let (guard_2, evicted) = lock_with_limit(&map, 2, 1);
            assert_eq!(vec![1], evicted);
            std::mem::drop(guard_2);
            std::mem::drop(guard_0);

            assert_eq!(vec![0], map.keys_with_entries_or_locked());
        }

        /// The map only knows the order of the entries that were inserted since its first locking call with a
        /// limit. The entries it had before that get evicted first.
        #[test]
        fn entries_from_before_the_first_locking_call_with_a_limit_get_evicted_first() {
            let map = Map::new();
            for key in 0..6 {
                insert_without_limit(&map, key);
            }
            for key in 6..12 {
                assert_eq!(Vec::<i64>::new(), insert_with_limit(&map, key, 12));
            }

            let evicted = evict_all(&map);
            assert_eq!(12, evicted.len());
            assert_vec_eq_unordered((0..6).collect(), evicted[..6].to_vec());
            assert_eq!((6..12).collect::<Vec<_>>(), evicted[6..]);
        }

        /// The number of items that the map keeps for the insertion order, `None` if it doesn't keep track of it
        fn num_insertion_order_items(map: &Map) -> Option<usize> {
            map.map_impl
                .inspect_map(|map| map.insertion_order.as_ref().map(VecDeque::len))
        }

        #[test]
        fn a_map_only_keeps_track_of_the_order_once_it_was_locked_with_a_limit() {
            let map = Map::new();
            for key in 0..6 {
                insert_without_limit(&map, key);
            }
            remove(&map, 0);
            std::mem::drop(map.try_lock(1, SyncLimit::no_limit()).infallible_unwrap());
            assert_eq!(None, num_insertion_order_items(&map));

            std::mem::drop(lock_with_limit(&map, 1, 100));
            assert_eq!(Some(5), num_insertion_order_items(&map));
        }

        /// The item of an entry keeps the memory of that entry alive, also once the entry is removed.
        /// So the map drops the item together with the entry where that is cheap.
        #[test]
        fn removing_the_newest_or_the_oldest_entry_leaves_no_item_behind() {
            let map = map_with_entries(8);
            for key in 8..100 {
                // A key that gets locked and unlocked without getting a value is the newest entry
                std::mem::drop(lock_with_limit(&map, key, 100));
                assert_eq!(Some(8), num_insertion_order_items(&map));

                // The entry that gets evicted is the oldest one
                assert_eq!(vec![key - 8], insert_with_limit(&map, key, 8));
                assert_eq!(Some(8), num_insertion_order_items(&map));
            }
        }

        /// The item of an entry that gets removed from the middle stays behind. Without evictions, which drop the
        /// items they get to, the map has to drop them at some point.
        #[test]
        fn items_of_removed_entries_dont_pile_up() {
            let map = map_with_entries(8);
            let max_items = 2 * 9 + MAX_EXTRA_STALE_ITEMS;
            let mut max_items_seen = 0;
            insert_without_limit(&map, 8);
            for key in 9..1000 {
                insert_without_limit(&map, key);
                // Not the newest entry anymore
                remove(&map, key - 1);
                assert_eq!(9, map.num_entries_or_locked());
                max_items_seen = max_items_seen.max(num_insertion_order_items(&map).unwrap());
            }
            assert_eq!(
                max_items, max_items_seen,
                "The map has 9 entries and kept up to {max_items_seen} items",
            );

            // and removing them left the order of the others as it was
            assert_eq!(vec![0, 1, 2, 3, 4, 5, 6, 7, 999], evict_all(&map));
        }
    }

    /// [HashMapWithInsertionOrder] on its own, for what the tests above can't get to through a [LockableHashMap]
    mod hash_map_with_insertion_order {
        use super::*;
        use crate::tests::assert_vec_eq_unordered;

        type Map = HashMapWithInsertionOrder<i64, String>;

        fn map_with_entries(keys: impl IntoIterator<Item = i64>) -> Map {
            let mut map = Map::new();
            map.track_eviction_order();
            for key in keys {
                insert(&mut map, key);
            }
            map
        }

        fn insert(map: &mut Map, key: i64) {
            let result = map.get_or_insert_none(&key);
            assert!(matches!(result, GetOrInsertNoneResult::Inserted(_)));
        }

        fn eviction_order(map: &mut Map) -> Vec<i64> {
            map.eviction_order().map(|(key, _entry)| *key).collect()
        }

        fn num_items(map: &Map) -> usize {
            map.insertion_order.as_ref().unwrap().len()
        }

        #[test]
        fn eviction_order_returns_each_entry_once_and_removes_the_stale_items() {
            let mut map = map_with_entries(0..8);
            for key in [1, 3, 6] {
                assert!(map.remove(&key).is_some());
            }
            insert(&mut map, 3);
            assert_eq!(9, num_items(&map));

            assert_eq!(vec![0, 2, 4, 5, 7, 3], eviction_order(&mut map));
            assert_eq!(6, num_items(&map));
            // and the order is the same the next time
            assert_eq!(vec![0, 2, 4, 5, 7, 3], eviction_order(&mut map));
            map.assert_invariant();
        }

        #[test]
        fn eviction_order_that_stops_early_leaves_the_order_as_it_is() {
            let mut map = map_with_entries(0..8);
            assert!(map.remove(&1).is_some());

            let first_three: Vec<i64> = map.eviction_order().take(3).map(|(key, _)| *key).collect();
            assert_eq!(vec![0, 2, 3], first_three);
            assert_eq!(7, num_items(&map));

            assert_eq!(vec![0, 2, 3, 4, 5, 6, 7], eviction_order(&mut map));
            map.assert_invariant();
        }

        #[test]
        fn entries_that_somebody_else_has_a_reference_to_come_last() {
            let mut map = map_with_entries(0..6);
            let references = [0, 3].map(|key| PrimaryArc::clone(map.peek(&key).unwrap()));

            let order = eviction_order(&mut map);
            assert_eq!(vec![1, 2, 4, 5], order[..4]);
            assert_vec_eq_unordered(vec![0, 3], order[4..].to_vec());
            // An iterator that doesn't get to them doesn't change their place either
            let first = map.eviction_order().next().map(|(key, _entry)| *key);
            assert_eq!(Some(1), first);

            std::mem::drop(references);
            assert_eq!(vec![0, 1, 2, 3, 4, 5], eviction_order(&mut map));
        }

        /// In a [LockableHashMap], an entry that gets removed from the map doesn't exist anymore afterwards.
        /// Here it still does when its key gets a new entry, so the map can only tell the two items of the key
        /// apart by the entry they point to.
        #[test]
        fn the_item_of_a_removed_entry_is_stale_also_while_that_entry_still_exists() {
            let mut map = map_with_entries(0..4);
            let removed = map.remove(&1).unwrap();
            insert(&mut map, 1);
            assert_eq!(5, num_items(&map));

            assert_eq!(vec![0, 2, 3, 1], eviction_order(&mut map));
            assert_eq!(4, num_items(&map));
            std::mem::drop(removed);
        }

        #[test]
        fn remove_removes_the_stale_items_at_the_ends_right_away() {
            let mut map = map_with_entries(0..8);
            // The newest and the oldest entry
            assert!(map.remove(&7).is_some());
            assert_eq!(7, num_items(&map));
            assert!(map.remove(&0).is_some());
            assert_eq!(6, num_items(&map));

            // The item of an entry in the middle stays behind until it is at one of the ends
            assert!(map.remove(&5).is_some());
            assert!(map.remove(&2).is_some());
            assert_eq!(6, num_items(&map));
            assert!(map.remove(&6).is_some());
            assert_eq!(4, num_items(&map));
            assert!(map.remove(&1).is_some());
            assert_eq!(2, num_items(&map));

            assert_eq!(vec![3, 4], eviction_order(&mut map));
            map.assert_invariant();
        }

        #[test]
        fn a_map_that_gets_emptied_has_no_items_left() {
            let mut map = map_with_entries(0..8);
            for key in [3, 0, 6, 1, 7, 5, 2, 4] {
                assert!(map.remove(&key).is_some());
            }
            assert_eq!(0, num_items(&map));
        }

        #[test]
        fn remove_removes_the_stale_items_in_the_middle_once_there_are_too_many() {
            let mut map = map_with_entries(0..5);
            let max_items = 2 * 5 + MAX_EXTRA_STALE_ITEMS;
            let mut max_items_seen = 0;
            let keys = 5..5 + 3 * max_items as i64;
            for key in keys.clone() {
                insert(&mut map, key);
                // Not the newest entry anymore
                assert!(map.remove(&(key - 1)).is_some());
                max_items_seen = max_items_seen.max(num_items(&map));
                map.assert_invariant();
            }
            assert_eq!(max_items, max_items_seen);
            assert_eq!(vec![0, 1, 2, 3, keys.end - 1], eviction_order(&mut map));
        }
    }
}
