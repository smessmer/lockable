use futures::stream::{FuturesUnordered, Stream, StreamExt};
use std::borrow::Borrow;
use std::fmt::Debug;
use std::hash::Hash;
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};
use std::pin::Pin;
use std::task::{Context, Poll};

use super::guard::Guard;
use super::limit::{AsyncLimit, SyncLimit};
use super::map_like::{GetOrInsertNoneResult, MapLike};
use super::utils::primary_arc::PrimaryArc;
use crate::utils::primary_arc::{ReplicaArc, ReplicaOwnedMutexGuard};

// TODO Does it make sense to make the inner Mutex (i.e. tokio::sync::Mutex) a template parameter with a Mutex trait? It could allow user code to select std::sync::Mutex if they don't need the async_lock functions, or maybe even use their own mutex type if we make the trait public.

pub trait LockableMapConfig {
    type MapImpl<K, V>: MapLike<K, Entry<Self::WrappedV<V>>>
    where
        K: Eq + PartialEq + Hash + Clone;
    type WrappedV<V>;

    fn borrow_value<V>(v: &Self::WrappedV<V>) -> &V;
    fn borrow_value_mut<V>(v: &mut Self::WrappedV<V>) -> &mut V;
    fn wrap_value<V>(&self, v: V) -> Self::WrappedV<V>;
    fn unwrap_value<V>(v: Self::WrappedV<V>) -> V;

    /// This gets executed every time a [Guard] gets dropped, i.e. when the user unlocks an entry.
    /// It doesn't get executed when [LockableMapImpl] itself locks an entry for a moment just to look at it.
    /// The `v` parameter is the value that is being unlocked.
    /// It is `None` if we locked and then unlocked a key that
    /// actually doesn't have an entry in the map.
    fn on_unlock<V>(&self, v: Option<&mut Self::WrappedV<V>>);
}

#[derive(Debug)]
pub struct EntryValue<V> {
    // This is None if the key doesn't have a value in the map but still needs an entry, because we enter
    // None values into the map to lock keys that actually don't exist in the map.
    // Note that a None entry isn't necessarily locked. It stays in the map for as long as somebody has
    // a [ReplicaArc] for it, e.g. because they are about to lock it. See invariant 2 in [LockableMapImpl].
    pub(super) value: Option<V>,
}

pub(super) type Entry<V> = PrimaryArc<tokio::sync::Mutex<EntryValue<V>>>;

/// A reference to an [Entry], see invariant 2 in [LockableMapImpl].
type EntryReplica<V> = ReplicaArc<tokio::sync::Mutex<EntryValue<V>>>;

/// An [Entry] that we have locked.
struct LockedEntry<V> {
    /// Our reference to the entry
    mutex: EntryReplica<V>,
    /// The result of locking `mutex`
    guard: ReplicaOwnedMutexGuard<EntryValue<V>>,
}

pub struct LockableMapImpl<K, V, C>
where
    K: Eq + PartialEq + Hash + Clone,
    C: LockableMapConfig + Clone,
{
    // We always use std::sync::Mutex for protecting the whole map since its guards
    // never have to be kept across await boundaries, and std::sync::Mutex is faster
    // than tokio::sync::Mutex. But the inner per-key locks use tokio::sync::Mutex
    // because they need to be kept across await boundaries.
    //
    // We never hand the inner Arc around a map entry out of the encapsulation of this class,
    // except through non-cloneable Guard objects encapsulating those Arcs.
    // This allows us to reason about which threads can or cannot increase the refcounts.
    //
    // Invariants:
    //   1) Every key can only be locked once at the same time, even if the key has no value in the map.
    //      -> This is fulfilled by inserting `None` values into the map for locking keys that don't have a value.
    //   2) An entry can only be `None` if there is a [ReplicaArc] for it (e.g. in a [Guard]), or if `entries` is locked (e.g. we're currently running some code that will reinstate the invariant before unlocking `entries`).
    //      This invariant ensures we don't accidentally leave `None` entries behind when we don't need them anymore.
    //      It is fulfilled through the following rules
    //      2A) Any of the [PrimaryArc] entries in the map can only be cloned (i.e. have the refcount increased) while `entries` is locked. Cloning them will create a [ReplicaArc] that cannot be cloned further.
    //          However, while holding a [ReplicaArc], other threads can come in, lock `entries`, and create their own [ReplicaArc] to the same entry.
    //          Exception: Whoever has a [ReplicaArc] may make a temporary clone of its `Arc` without having `entries` locked, to hand it to tokio for locking,
    //          see [ReplicaArc::lock_owned], [ReplicaArc::blocking_lock_owned] and [ReplicaArc::try_lock_owned]. That clone only exists next to the [ReplicaArc]
    //          it was made from, also once it has become the [ReplicaOwnedMutexGuard]: it gets dropped before that [ReplicaArc]. So while `entries` is locked,
    //          the exact refcount of an entry can change, but not whether somebody else has a reference to it.
    //      2B) Code creating a new `None` [PrimaryArc] in the map must always create a [ReplicaArc] for it.
    //      2C) Anybody dropping a [ReplicaArc] must first get a lock on `entries`, then drop the [ReplicaArc], then, if it was the last one and the entry is `None`,
    //          remove the entry from the map. [Self::_delete_if_unlocked_none_and_nobody_waiting_for_lock] does that. It has to look at the value at that point:
    //          the entry was unlocked before `entries` got locked (see 3), and others can have locked it and changed it in between.
    //          [Self::_unlock] does it too if nobody else has a [ReplicaArc] for the entry. It still has the entry locked then and knows the value.
    //          The easiest way to do this is to put the [ReplicaArc] into an [EntryHandle] object that will do this correctly in its [Drop]. A [Guard] has one.
    //          Exception: If the same lock on `entries` that was present when the [ReplicaArc] was created is still held, i.e. no other thread could have dropped their instance of the [ReplicaArc] inbetween, then it's ok to just drop it without any `None` checks.
    //      (2C) means that it isn't necessarily the [ReplicaArc] created in (2B) that will clean up the `None` entry, since there could still be other [ReplicaArc]s, but the last [ReplicaArc] will clean it up.
    //   3) An entry must not be unlocked while `entries` is locked if a lock request may be waiting for it. Unlocking it hands the lock to the next waiting request
    //      and calls its waker right there. A waker is user code: an executor may poll the task in it or drop it, both of which can lock `entries` again and
    //      deadlock, and a panic in it would poison `entries`. So if somebody else has a [ReplicaArc] for the entry, [Self::_unlock] unlocks the entry first
    //      and `entries` gets locked afterwards, for the cleanup from 2C.
    //      Exception: While `entries` is locked and nobody else has a [ReplicaArc] for the entry, nobody waits for it and nobody can start to, because a waiting
    //      lock request has a [ReplicaArc] and getting one needs `entries`. Unlocking the entry then doesn't wake anybody.
    //      TODO The scans, [Self::lock_all_unlocked] and [Self::_lock_up_to_n_first_unlocked_entries], still lock entries for a moment and unlock them while they hold
    //           `entries`. A lock request that looked such an entry up before can start to wait for it in that moment, and its waker then runs under `entries`.
    //           The same happens to the entries that [Self::_lock_up_to_n_first_unlocked_entries] has locked for eviction if `K::hash`, `K::eq` or `K::clone`
    //           panics in its loop.
    entries: std::sync::Mutex<C::MapImpl<K, V>>,

    config: C,
    // The keys and values of the map only live in `entries`, so the map is `Send` and `Sync` if they are `Send` (and `C`
    // is), like a [std::sync::Mutex] around them. A `PhantomData<K>` or `PhantomData<V>` field would make it `Sync` only
    // if they are `Sync` too.
}

enum LoadOrInsertMutexResult<V> {
    Existing { mutex: EntryReplica<V> },
    Inserted(LockedEntry<V>),
}

impl<K, V, C> LockableMapImpl<K, V, C>
where
    K: Eq + PartialEq + Hash + Clone,
    C: LockableMapConfig + Clone,
{
    #[inline]
    pub fn new(config: C) -> Self {
        Self {
            entries: std::sync::Mutex::new(C::MapImpl::<K, V>::new()),
            config,
        }
    }

    #[inline]
    pub fn config(&self) -> &C {
        &self.config
    }

    #[cfg(test)]
    #[inline]
    pub fn config_mut(&mut self) -> &mut C {
        &mut self.config
    }

    /// Gets a reference to the entry that `key` has, the way a locking call does it before it locks the entry,
    /// and holds on to it until the returned object gets dropped. It doesn't lock the entry.
    /// Returns `None` if `key` doesn't have an entry.
    ///
    /// This is for tests that need an entry that is in the map, isn't locked and doesn't have a value.
    /// An entry that loses its value stays in the map for as long as somebody has a reference to it.
    /// Outside of tests, a locking call has such a reference between looking an entry up and locking it, and a
    /// [Guard] that is being dropped can have one between unlocking the entry and its cleanup.
    #[cfg(test)]
    pub fn hold_entry_without_locking_it<S: Borrow<Self> + Clone>(
        this: S,
        key: &K,
    ) -> Option<impl Sized> {
        let mutex = {
            let entries = this.borrow()._entries();
            entries.peek(key).map(PrimaryArc::clone)
        }?;
        Some(EntryHandle::new(this, key.clone(), mutex))
    }

    /// Runs `f` on the map while `entries` is locked, for tests that look at what the map keeps besides its entries.
    #[cfg(test)]
    pub fn inspect_map<R>(&self, f: impl FnOnce(&C::MapImpl<K, V>) -> R) -> R {
        f(&self._entries())
    }

    #[inline]
    pub fn num_entries_or_locked(&self) -> usize {
        self._entries().len()
    }

    fn _entries(&self) -> EntriesGuard<'_, K, V, C> {
        EntriesGuard::new(self.entries
            .lock()
            .expect("The global mutex protecting the LockableCache is poisoned. This shouldn't happen since there shouldn't be any user code running while this lock is held so no thread should ever panic with it"))
    }

    /// Locks `entries` for the cleanup that runs when a [Guard] or an [EntryHandle] gets dropped.
    ///
    /// If `entries` is poisoned, this panics like [Self::_entries], unless the thread is unwinding from a panic
    /// already. A second panic would abort the process, so this returns `None` then and the caller skips its
    /// cleanup. Nobody can use a poisoned map anymore.
    fn _entries_for_drop(&self) -> Option<EntriesGuard<'_, K, V, C>> {
        if std::thread::panicking() {
            match self.entries.lock() {
                Ok(entries) => Some(EntriesGuard::new(entries)),
                Err(_) => None,
            }
        } else {
            Some(self._entries())
        }
    }

    /// Locks `entries` for a locking call for `key`.
    ///
    /// With [AsyncLimit::SoftLimit], it first evicts entries if the map, with an entry for `key`, has more than `max_entries` entries.
    /// `on_evict` runs while `entries` isn't locked, and the lock on `entries` that this returns is the one it got after that.
    ///
    /// Unlike [Self::_lock_entries_for_key_sync], this takes the key by value and hands it back. An async fn
    /// captures its arguments into its future, so with a `&K` argument, this future would be `Send` only if `K` is
    /// `Sync`, whether or not the key is used after an `.await`. And so would the futures of [Self::async_lock] and
    /// [Self::try_lock_async], which hold this future while they await it.
    ///
    /// The caller gets the limit back, because `on_evict` and what it owns are the user's and dropping them is user
    /// code. It must not run while `entries` is locked: if `on_evict` owns a [Guard] of this map, dropping it locks
    /// `entries`. So the caller must not drop the limit before it has unlocked the `entries` that this returns. And if
    /// it has a [ReplicaArc] at that point, that one must be in an [EntryHandle] or a [Guard] first, because dropping
    /// the limit can panic (see invariant 2C).
    async fn _lock_entries_for_key_async<'s, S, E, F, OnEvictFn>(
        this: &'s S,
        key: K,
        mut limit: AsyncLimit<K, V, C, S, E, F, OnEvictFn>,
    ) -> Result<
        (
            K,
            AsyncLimit<K, V, C, S, E, F, OnEvictFn>,
            EntriesGuard<'s, K, V, C>,
        ),
        E,
    >
    where
        K: 's,
        V: 's,
        C: 's,
        S: Borrow<Self> + Clone,
        F: Future<Output = Result<(), E>>,
        OnEvictFn: FnMut(Vec<Guard<K, V, C, S>>) -> F,
    {
        // Note: this logic is duplicated in _lock_entries_for_key_sync without the .await calls
        // We only borrow the limit for a moment and never across an `.await`: a `&mut` that lives in this future
        // would make it, and the future of [Self::try_lock_async], which holds it, `!UnwindSafe`. (The future of
        // [Self::async_lock] isn't `UnwindSafe` to begin with.) And we don't move anything out of the limit, so
        // that it gets dropped as a whole: by the caller, or, if this returns an error or panics, here, after
        // `entries` got unlocked.
        let max_entries = match &limit {
            AsyncLimit::NoLimit { .. } => None,
            AsyncLimit::SoftLimit { max_entries, .. } => Some(*max_entries),
        };
        let entries = match max_entries {
            None => {
                // do nothing
                this.borrow()._entries()
            }
            Some(max_entries) => {
                // free up space for the new entry if necessary
                loop {
                    let locked = {
                        let mut entries = this.borrow()._entries();
                        entries.track_eviction_order();
                        // We only need space for a new entry if the key doesn't have one yet.
                        // If it has one, locking it doesn't add anything to the map.
                        let existing_entry = entries.peek(&key).map(PrimaryArc::as_ptr);
                        let num_new_entries = if existing_entry.is_some() { 0 } else { 1 };
                        let num_overlimit_entries =
                            (entries.len() + num_new_entries).saturating_sub(max_entries.get());
                        if num_overlimit_entries == 0 {
                            // There is enough space, no need to free up space
                            break entries;
                        }
                        // There is not enough space, free up some.
                        // The entry for `key` itself, if there is one, isn't up for eviction. We're about to lock it.
                        let locked = Self::_lock_up_to_n_first_unlocked_entries(
                            this,
                            &mut entries,
                            num_overlimit_entries,
                            existing_entry,
                        );

                        // If we couldn't lock any entries to free their space up, then
                        // all cache entries that we could evict are currently locked
                        // (the entry for `key` itself isn't up for eviction, see above). If we just waited
                        // until we lock one, there would be a potential dead lock
                        // if multiple threads hold locks and try to get more locks.
                        // Let's avoid that deadlock and allow the current locking
                        // request, even though the map is or goes above the limit.
                        // This is why we call [AsyncLimit::SoftLimit] a "soft" limit.
                        if locked.is_empty() {
                            // TODO Test that this works, i.e. that the map still correctly works when it's full and doesn't deadlock (and same for the _lock_entries_for_key_sync version)
                            break entries;
                        }

                        // We now have some entries locked that may free up enough space.
                        // Let's evict them. We have to free up the entries lock for that
                        // so that the on_evict user code can call back into Self::_unlock()
                        // for those entries. Additionally, we don't want `entries` to stay locked
                        // since user eviction code may write the entry back to an underlying
                        // storage layer and take some time.
                        //
                        // We do want to keep the entry itself locked and pass the guard to user code,
                        // because if user code does do writebacks, it probably needs the entry to be
                        // locked until the writeback is complete.
                        //
                        // However, unlocking entries means other user code may also run and cause
                        // race conditions, e.g. add new entries into the space we just created.
                        // Because of that, once on_evict returns, we'll check take the lock again
                        // in the next loop iteration and check again if we now have enough space.
                        std::mem::drop(entries);
                        locked
                    };
                    let evicting = match &mut limit {
                        AsyncLimit::SoftLimit { on_evict, .. } => on_evict(locked),
                        AsyncLimit::NoLimit { .. } => {
                            unreachable!("We only get here with a soft limit")
                        }
                    };
                    evicting.await?;
                }
            }
        };
        Ok((key, limit, entries))
    }

    /// Locks `entries` for a locking call for `key`.
    ///
    /// With [SyncLimit::SoftLimit], it first evicts entries if the map, with an entry for `key`, has more than `max_entries` entries.
    /// `on_evict` runs while `entries` isn't locked, and the lock on `entries` that this returns is the one it got after that.
    ///
    /// The limit stays with the caller. See [Self::_lock_entries_for_key_async] for why, and for when the caller may
    /// drop it.
    fn _lock_entries_for_key_sync<'s, S, E, OnEvictFn>(
        this: &'s S,
        key: &K,
        limit: &mut SyncLimit<K, V, C, S, E, OnEvictFn>,
    ) -> Result<EntriesGuard<'s, K, V, C>, E>
    where
        K: 's,
        V: 's,
        C: 's,
        S: Borrow<Self> + Clone,
        OnEvictFn: FnMut(Vec<Guard<K, V, C, S>>) -> Result<(), E>,
    {
        // Note: this logic is duplicated in _lock_entries_for_key_async with some .await calls
        let entries = match limit {
            SyncLimit::NoLimit { .. } => {
                // do nothing
                this.borrow()._entries()
            }
            SyncLimit::SoftLimit {
                max_entries,
                on_evict,
            } => {
                // free up space for the new entry if necessary
                loop {
                    let locked = {
                        let mut entries = this.borrow()._entries();
                        entries.track_eviction_order();
                        // We only need space for a new entry if the key doesn't have one yet.
                        // If it has one, locking it doesn't add anything to the map.
                        let existing_entry = entries.peek(key).map(PrimaryArc::as_ptr);
                        let num_new_entries = if existing_entry.is_some() { 0 } else { 1 };
                        let num_overlimit_entries =
                            (entries.len() + num_new_entries).saturating_sub(max_entries.get());
                        if num_overlimit_entries == 0 {
                            // There is enough space, no need to free up space
                            break entries;
                        }
                        // There is not enough space, free up some.
                        // The entry for `key` itself, if there is one, isn't up for eviction. We're about to lock it.
                        let locked = Self::_lock_up_to_n_first_unlocked_entries(
                            this,
                            &mut entries,
                            num_overlimit_entries,
                            existing_entry,
                        );

                        // If we couldn't lock any entries to free their space up, then
                        // all cache entries that we could evict are currently locked
                        // (the entry for `key` itself isn't up for eviction, see above). If we just waited
                        // until we lock one, there would be a potential dead lock
                        // if multiple threads hold locks and try to get more locks.
                        // Let's avoid that deadlock and allow the current locking
                        // request, even though the map is or goes above the limit.
                        // This is why we call [AsyncLimit::SoftLimit] a "soft" limit.
                        if locked.is_empty() {
                            break entries;
                        }

                        // We now have some entries locked that may free up enough space.
                        // Let's evict them. We have to free up the entries lock for that
                        // so that the on_evict user code can call back into Self::_unlock()
                        // for those entries. Additionally, we don't want `entries` to stay locked
                        // since user eviction code may write the entry back to an underlying
                        // storage layer and take some time.
                        //
                        // We do want to keep the entry itself locked and pass the guard to user code,
                        // because if user code does do writebacks, it probably needs the entry to be
                        // locked until the writeback is complete.
                        //
                        // However, unlocking entries means other user code may also run and cause
                        // race conditions, e.g. add new entries into the space we just created.
                        // Because of that, once on_evict returns, we'll check take the lock again
                        // in the next loop iteration and check again if we now have enough space.
                        std::mem::drop(entries);
                        locked
                    };
                    on_evict(locked)?;
                }
            }
        };
        Ok(entries)
    }

    /// Gets a reference to the entry of `key`, under the lock on `entries` that the caller holds.
    /// If `key` doesn't have an entry, this inserts one without value and locks it.
    // WARNING: Call site must be very careful to always fulfill invariant 2C with the returned [ReplicaArc].
    fn _load_or_insert_mutex_for_key(
        entries: &mut EntriesGuard<'_, K, V, C>,
        key: &K,
    ) -> LoadOrInsertMutexResult<C::WrappedV<V>> {
        match entries.get_or_insert_none(key) {
            GetOrInsertNoneResult::Existing(mutex) => LoadOrInsertMutexResult::Existing {
                // The call site needs to make sure it fulfills invariant 2C when dropping this [ReplicaArc].
                mutex: PrimaryArc::clone(mutex),
            },
            GetOrInsertNoneResult::Inserted(mutex) => {
                // If we just inserted the new entry, it'll have a `None` value. To fulfill invariant 2B, we need to create a [ReplicaArc] for it.
                // We lock the entry through it right away.
                // The call site needs to make sure it fulfills invariant 2C when dropping that [ReplicaArc].
                let mutex = PrimaryArc::clone(mutex);
                let Some(guard) = mutex.try_lock_owned() else {
                    panic!(
                        "We're the only one who has seen this mutex so far. Locking can't fail."
                    );
                };
                LoadOrInsertMutexResult::Inserted(LockedEntry { mutex, guard })
            }
        }
    }

    /// Locks the entry of `key` if nobody holds it, under the lock on `entries` that the caller holds.
    /// If `key` doesn't have an entry, this inserts one without value and locks it.
    /// Returns `None` if somebody holds the entry.
    ///
    /// The scans ([Self::lock_all_unlocked] and [Self::_lock_up_to_n_first_unlocked_entries]) lock some entries for a moment
    /// to look at them, while they hold `entries`. Because this tries to lock the entry while it holds `entries` too, it can't
    /// see such a lock, so it only returns `None` if somebody really holds the entry. If it unlocked `entries` between looking
    /// the entry up and trying to lock it, a scan could lock the entry in between.
    fn _try_lock_mutex_for_key(
        entries: &mut EntriesGuard<'_, K, V, C>,
        key: &K,
    ) -> Option<LockedEntry<C::WrappedV<V>>> {
        match Self::_load_or_insert_mutex_for_key(entries, key) {
            LoadOrInsertMutexResult::Existing { mutex } => match mutex.try_lock_owned() {
                Some(guard) => Some(LockedEntry { mutex, guard }),
                None => {
                    // Somebody else holds the entry.
                    // Just dropping the [ReplicaArc] here without calling [Self::_delete_if_unlocked_none_and_nobody_waiting_for_lock]
                    // is fine despite invariant 2C, because we hold a lock on `entries` and had that lock since the call to [PrimaryArc::clone].
                    std::mem::drop(mutex);
                    None
                }
            },
            LoadOrInsertMutexResult::Inserted(locked_entry) => Some(locked_entry),
        }
    }

    fn _make_guard<S: Borrow<Self>>(
        this: S,
        key: K,
        locked_entry: LockedEntry<C::WrappedV<V>>,
    ) -> Guard<K, V, C, S> {
        EntryHandle::new(this, key, locked_entry.mutex).into_guard(locked_entry.guard)
    }

    #[inline]
    pub fn blocking_lock<S, E, OnEvictFn>(
        this: S,
        key: K,
        mut limit: SyncLimit<K, V, C, S, E, OnEvictFn>,
    ) -> Result<Guard<K, V, C, S>, E>
    where
        S: Borrow<Self> + Clone,
        OnEvictFn: FnMut(Vec<Guard<K, V, C, S>>) -> Result<(), E>,
    {
        let mutex = {
            let mut entries = Self::_lock_entries_for_key_sync(&this, &key, &mut limit)?;
            Self::_load_or_insert_mutex_for_key(&mut entries, &key)
        };
        // Now we have an Arc::clone of the mutex for this key, and the global mutex is already unlocked so other threads can access the cache.

        match mutex {
            LoadOrInsertMutexResult::Existing { mutex } => {
                // To fulfill invariant 2C, we immediately put the [ReplicaArc] into an [EntryHandle] object.
                // It cleans up if we don't get the lock, i.e. if the following panics because we're in an async context.
                let handle = EntryHandle::new(this, key, mutex);
                // Dropping `on_evict` is user code. We do it here, where `entries` isn't locked and the [EntryHandle]
                // cleans up if it panics, and before we wait for the entry, which something that it owns may have locked.
                std::mem::drop(limit);
                // The following blocks the thread until the mutex for this key is acquired.
                let guard = handle.mutex().blocking_lock_owned();
                Ok(handle.into_guard(guard))
            }
            LoadOrInsertMutexResult::Inserted(locked_entry) => {
                // To fulfill invariant 2C, we immediately put the [ReplicaArc] into a [Guard] object.
                let guard = Self::_make_guard(this, key, locked_entry);
                // Dropping `on_evict` is user code. We do it here, where `entries` isn't locked and the [Guard]
                // cleans up if it panics.
                std::mem::drop(limit);
                Ok(guard)
            }
        }
    }

    #[inline]
    pub async fn async_lock<S, E, F, OnEvictFn>(
        this: S,
        key: K,
        limit: AsyncLimit<K, V, C, S, E, F, OnEvictFn>,
    ) -> Result<Guard<K, V, C, S>, E>
    where
        S: Borrow<Self> + Clone,
        F: Future<Output = Result<(), E>>,
        OnEvictFn: FnMut(Vec<Guard<K, V, C, S>>) -> F,
    {
        let (key, limit, entries) = Self::_lock_entries_for_key_async(&this, key, limit).await?;
        let mutex = {
            // `entries` lives in this block, `limit` and `key` outside of it. So `entries` gets unlocked before
            // `limit` gets dropped if the following panics. And `limit` and `key` still get dropped if unlocking
            // panics, which it can with the checks of `slow_assertions`: Rust doesn't drop the value of a block
            // when a destructor of the block's variables panics, so they must not be part of it.
            let mut entries = entries;
            Self::_load_or_insert_mutex_for_key(&mut entries, &key)
        };
        // Now we have an Arc::clone of the mutex for this key, and the global mutex is already unlocked so other threads can access the cache.

        match mutex {
            LoadOrInsertMutexResult::Existing { mutex } => {
                // To fulfill invariant 2C, we immediately put the [ReplicaArc] into an [EntryHandle] object.
                // It cleans up if we don't get the lock, i.e. if this future gets dropped while it is waiting.
                let handle = EntryHandle::new(this, key, mutex);
                // Dropping `on_evict` is user code. We do it here, where `entries` isn't locked and the [EntryHandle]
                // cleans up if it panics, and before we wait for the entry, which something that it owns may have locked.
                std::mem::drop(limit);
                // The following blocks the task until the mutex for this key is acquired.
                let guard = handle.mutex().lock_owned().await;
                Ok(handle.into_guard(guard))
            }
            LoadOrInsertMutexResult::Inserted(locked_entry) => {
                // To fulfill invariant 2C, we immediately put the [ReplicaArc] into a [Guard] object.
                let guard = Self::_make_guard(this, key, locked_entry);
                // Dropping `on_evict` is user code. We do it here, where `entries` isn't locked and the [Guard]
                // cleans up if it panics.
                std::mem::drop(limit);
                Ok(guard)
            }
        }
    }

    #[inline]
    pub fn try_lock<S, E, OnEvictFn>(
        this: S,
        key: K,
        mut limit: SyncLimit<K, V, C, S, E, OnEvictFn>,
    ) -> Result<Option<Guard<K, V, C, S>>, E>
    where
        S: Borrow<Self> + Clone,
        OnEvictFn: FnMut(Vec<Guard<K, V, C, S>>) -> Result<(), E>,
    {
        let locked_entry = {
            let mut entries = Self::_lock_entries_for_key_sync(&this, &key, &mut limit)?;
            Self::_try_lock_mutex_for_key(&mut entries, &key)
        };
        // Now the global mutex is unlocked again so other threads can access the cache.
        // To fulfill invariant 2C, we immediately put the [ReplicaArc] into a [Guard] object.
        // We couldn't do that before unlocking `entries`, because dropping a [Guard] locks `entries`.
        let guard = locked_entry.map(|locked_entry| Self::_make_guard(this, key, locked_entry));
        // Dropping `on_evict` is user code. We do it here, where `entries` isn't locked and the [Guard]
        // cleans up if it panics.
        std::mem::drop(limit);
        Ok(guard)
    }

    #[inline]
    pub async fn try_lock_async<S, E, F, OnEvictFn>(
        this: S,
        key: K,
        limit: AsyncLimit<K, V, C, S, E, F, OnEvictFn>,
    ) -> Result<Option<Guard<K, V, C, S>>, E>
    where
        S: Borrow<Self> + Clone,
        F: Future<Output = Result<(), E>>,
        OnEvictFn: FnMut(Vec<Guard<K, V, C, S>>) -> F,
    {
        let (key, limit, entries) = Self::_lock_entries_for_key_async(&this, key, limit).await?;
        let locked_entry = {
            // `entries` lives in this block, `limit` and `key` outside of it. So `entries` gets unlocked before
            // `limit` gets dropped if the following panics. And `limit` and `key` still get dropped if unlocking
            // panics, which it can with the checks of `slow_assertions`: Rust doesn't drop the value of a block
            // when a destructor of the block's variables panics, so they must not be part of it.
            let mut entries = entries;
            Self::_try_lock_mutex_for_key(&mut entries, &key)
        };
        // Now the global mutex is unlocked again so other threads can access the cache.
        // To fulfill invariant 2C, we immediately put the [ReplicaArc] into a [Guard] object.
        // We couldn't do that before unlocking `entries`, because dropping a [Guard] locks `entries`.
        let guard = locked_entry.map(|locked_entry| Self::_make_guard(this, key, locked_entry));
        // Dropping `on_evict` is user code. We do it here, where `entries` isn't locked and the [Guard]
        // cleans up if it panics.
        std::mem::drop(limit);
        Ok(guard)
    }

    /// Goes through the entries in the iteration order of the map and locks the ones that are currently unlocked,
    /// for as long as their values fulfill `take_while_condition`. It stops at the first unlocked entry whose value
    /// doesn't fulfill the condition and returns the guards for the entries before it.
    ///
    /// Entries that are currently locked are skipped, and so are entries that don't have a value.
    ///
    /// The entry it stops at is only looked at. It doesn't get a [Guard], so [LockableMapConfig::on_unlock] isn't called for it.
    pub fn lock_all_unlocked<S: Borrow<Self> + Clone>(
        this: S,
        take_while_condition: &impl Fn(&C::WrappedV<V>) -> bool,
    ) -> Vec<Guard<K, V, C, S>> {
        let entries = this.borrow()._entries();
        let mut previously_unlocked_entries = Vec::new();
        for (key, mutex) in entries.iter() {
            let mutex = PrimaryArc::clone(mutex);
            match mutex.try_lock_owned() {
                Some(guard) => match guard.value.as_ref().map(take_while_condition) {
                    Some(true) => {
                        previously_unlocked_entries.push(Self::_make_guard(
                            this.clone(),
                            key.clone(),
                            LockedEntry { mutex, guard },
                        ));
                    }
                    Some(false) => {
                        // This is the entry we stop at. We must not put it into a [Guard] for that. Dropping a [Guard] locks `entries`,
                        // which we're holding, and it counts as the user having unlocked the entry.
                        // Just dropping the [ReplicaOwnedMutexGuard] and the [ReplicaArc] here without calling [Self::_delete_if_unlocked_none_and_nobody_waiting_for_lock]
                        // is fine despite invariant 2C, because we hold a lock on `entries` and had that lock since the call to [PrimaryArc::clone].
                        // Note that we did lock the entry for a moment. [Self::try_lock] and [Self::try_lock_async] can't see that, because
                        // they try to lock an entry while they hold `entries` too. A lock request that looked the entry up before and locks
                        // it without holding `entries`, e.g. [Self::async_lock], can find it locked and then waits for that moment.
                        break;
                    }
                    None => {
                        // This entry is unlocked but doesn't have a value. Invariant 2 allows that if somebody else has a [ReplicaArc]
                        // for it, e.g. because they looked it up and are about to lock it. Such an entry semantically doesn't exist
                        // in the map, so we skip it. What the comment above says about just dropping the [ReplicaOwnedMutexGuard]
                        // and the [ReplicaArc] applies here too.
                    }
                },
                None => {
                    // The entry is locked, we skip it.
                    // Just dropping the [ReplicaArc] here without calling [Self::_delete_if_unlocked_none_and_nobody_waiting_for_lock] is fine
                    // despite invariant 2C, because we hold a lock on `entries` and had that lock since the call to [PrimaryArc::clone].
                }
            }
        }

        // We return a Vec and not an iterator so that we don't have to keep `entries` locked while the caller goes through the result.
        previously_unlocked_entries
    }

    /// Locks all entries in the cache and returns their guards as a stream.
    /// For entries that are locked by other threads or tasks, the stream will wait until they are unlocked.
    /// If that other thread or task having a lock for an entry
    /// - creates the entry => the stream will return them
    /// - removes the entry => the stream will not return them
    /// - entries that were locked by another thread or task but don't have a value will not be returned
    ///
    /// *Warning*: This locks in an arbitrary order and is prone to deadlocks if processing any stream entry
    /// waits for other locks. A common pitfall is calling `.collect()` on the stream, which holds locks until
    /// all locks, in an arbitrary order, are locked.
    ///
    /// The stream only locks an entry when it returns it, unless it has to wait for the entry. And it doesn't make
    /// the task yield between entries that it can lock right away.
    ///
    /// The stream goes through the keys that are in the map when this function is called, and for each key it takes
    /// the entry that the key has when the stream gets to it. It doesn't keep entries in the map until then.
    ///
    /// The stream holds the list of these keys, and a future for each entry that it waits for. It doesn't allocate
    /// anything for the other entries. When it has gotten an entry that it waited for, it returns that entry before
    /// it goes on with the keys, unless the task has used up its tokio budget at that moment.
    pub async fn lock_all_entries<S: Borrow<Self> + Clone>(
        this: S,
    ) -> impl Stream<Item = Guard<K, V, C, S>> {
        // The stream only remembers the keys that are in the map now. It doesn't create [ReplicaArc]s for their entries
        // until it gets to them. If it had a [ReplicaArc] for each entry from the start, an entry that loses its value
        // before the stream gets to it would have to stay in the map without a value until then (invariant 2), and
        // it would still count as an entry, e.g. towards a limit.
        let keys = this.borrow().keys_with_entries_or_locked();

        LockAllEntriesStream {
            map: this,
            keys: keys.into_iter(),
            waiting: FuturesUnordered::new(),
            wait_for_entry: Self::_wait_for_entry,
        }
    }

    /// Waits until the entry of `handle` can be locked, through tokio's lock future, and locks it.
    async fn _wait_for_entry<S: Borrow<Self>>(
        handle: EntryHandle<K, V, C, S>,
    ) -> Guard<K, V, C, S> {
        // If this future gets dropped while it waits, `handle` fulfills invariant 2C.
        let guard = handle.mutex().lock_owned().await;
        handle.into_guard(guard)
    }

    /// Unlocks the entry of a [Guard] that is being dropped. `handle` and `guard` are what the [Guard] holds.
    /// The [Guard] drops `handle` right after this, which does the cleanup from invariant 2C unless this did it.
    pub(super) fn _unlock<S: Borrow<Self>>(
        handle: &mut EntryHandle<K, V, C, S>,
        mut guard: ReplicaOwnedMutexGuard<EntryValue<C::WrappedV<V>>>,
    ) {
        let this = handle.map.borrow();
        this.config.on_unlock(guard.value.as_mut());

        // If nobody else has a reference to the entry, nobody waits for it, and while we hold `entries`, nobody can
        // start to. So we can unlock it under `entries` (the exception in invariant 3) and do the cleanup from 2C
        // right away: we still know the value, and nobody gets to see the entry unlocked and without one.
        // The [ReplicaArc] in `handle` and `guard` are our two references. Only the second check counts. The first
        // one, without `entries`, tells us whether this path is worth trying.
        const OUR_REFERENCES: usize = 2;
        if handle.mutex().num_replicas() == OUR_REFERENCES {
            #[cfg(test)]
            run_hook_before_unlock_locks_entries();
            if let Some(mut entries) = this._entries_for_drop()
                && handle.mutex().num_replicas() == OUR_REFERENCES
            {
                let entry_carries_a_value = guard.value.is_some();
                std::mem::drop(guard);
                std::mem::drop(handle.mutex.take());
                if !entry_carries_a_value {
                    let remove_result = entries.remove(&handle.key);
                    assert!(
                        remove_result.is_some(),
                        "Nobody else removes an entry while we have a [ReplicaArc] for it"
                    );
                }
                return;
            }
            // Somebody got a reference to the entry between the two checks. They may be waiting for it already.
            // `entries` isn't locked anymore at this point.
        }

        // Unlock the entry while `entries` isn't locked, see invariant 3. If lock requests are waiting for it, the
        // next one gets the lock right here, and its waker gets called.
        // `handle` still has our [ReplicaArc], which keeps the entry in the map. It does the cleanup from 2C when
        // the [Guard] drops it, also if a panic comes out of that waker.
        std::mem::drop(guard);
    }

    /// Drops `entry`, the caller's [ReplicaArc], and removes the entry from the map if that was the last [ReplicaArc]
    /// and the entry is `None`. This is the cleanup from invariant 2C. The caller must not have the entry locked.
    fn _delete_if_unlocked_none_and_nobody_waiting_for_lock(
        entries: &mut EntriesGuard<'_, K, V, C>,
        key: &K,
        entry: EntryReplica<C::WrappedV<V>>,
    ) {
        // We have a lock on `entries` and invariant 2A ensures that no other threads or tasks can currently
        // create a [ReplicaArc] for this entry, and a temporary clone can only be made by somebody who has one. This means that
        // if num_replicas == 1, we know that we are the only ones with a handle to this `Arc` and we can clean it up without race conditions.
        if entry.num_replicas() == 1 {
            // Nobody else has the entry locked or waits for it. So locking it can't fail, and unlocking it again
            // doesn't wake anybody (invariant 3).
            let locked = entry
                .try_lock()
                .expect("We're the only one who has access to this mutex. Locking can't fail.");
            if locked.value.is_none() {
                let remove_result = entries.remove(key);
                assert!(
                    remove_result.is_some(),
                    "Nobody else removes an entry while we have a [ReplicaArc] for it"
                );
            }
        } else {
            // Another task or thread currently has a [ReplicaArc] for this entry, it may or may not be locked. We cannot clean up yet.
            // With invariant 2C, we know that thread or task hasn't cleaned up yet but will wait for us to release the `entries`
            // lock and then eventually do this cleanup itself.
            // We can just exit and let them deal with it.
        }
    }

    pub fn into_entries_unordered(self) -> impl Iterator<Item = (K, C::WrappedV<V>)> {
        let entries: C::MapImpl<K, V> = self.entries.into_inner().expect("Lock poisoned");

        #[cfg(any(test, feature = "slow_assertions"))]
        EntriesGuard::<K, V, C>::assert_invariant(&entries);

        // We now have exclusive access to the LockableMapImpl object. Nobody can use a Guard, an [EntryHandle] or a lock future for one of
        // its entries anymore: The ones that borrow the map are bound to its lifetime, and the owned ones have a reference to the Arc of the
        // map, which user code had to unwrap with Arc::into_inner or something similar to call this function.
        // But such an object can have been leaked, e.g. with std::mem::forget. Its destructor never runs, so it never gives up its reference
        // to the entry, and a leaked Guard never unlocks the entry. We can't take the value out of such an entry, so we panic when we get to it.
        // The message can't name the key, since K doesn't have to implement Debug.
        // A leak can only keep a reference alive. An entry that nobody else has a reference to has a value because of invariant 2.

        entries
            .into_iter()
            .map(|(key, value)| {
                let value = PrimaryArc::into_inner(value)
                    .unwrap_or_else(|| panic!("into_entries_unordered can't return an entry of the map because a guard for it was leaked (e.g. with std::mem::forget) and still has it locked, or because a future or stream that was waiting to lock it was leaked"));
                let value = value.into_inner().value.expect("Invariant 2 violated. There shouldn't be any `None` entries since there aren't any ReplicaArcs.");
                (key, value)
            })
    }

    // Caveat: Locked keys are listed even if they don't carry a value
    #[inline]
    pub fn keys_with_entries_or_locked(&self) -> Vec<K> {
        let entries = self._entries();
        entries.iter().map(|(key, _value)| key).cloned().collect()
    }

    /// Locks the first `num_entries` entries, in the order of [MapLike::eviction_order], that are unlocked and have a value.
    /// It returns fewer if there aren't that many. The entry at the address `except_entry` (see [PrimaryArc::as_ptr]),
    /// if given, is never among them.
    fn _lock_up_to_n_first_unlocked_entries<S: Borrow<Self> + Clone>(
        this: &S,
        entries: &mut EntriesGuard<'_, K, V, C>,
        num_entries: usize,
        except_entry: Option<*const tokio::sync::Mutex<EntryValue<C::WrappedV<V>>>>,
    ) -> Vec<Guard<K, V, C, S>> {
        // User code runs in this loop: the iterator can call `K::hash` and `K::eq`, and we call `K::clone`. If it
        // panics, the entries we have locked so far get unlocked while we hold `entries`. A [Guard] would lock
        // `entries` again for that and deadlock, so we only make the [Guard]s once the loop is done.
        let mut locked = Vec::with_capacity(num_entries);
        for (key, mutex) in entries.eviction_order() {
            // We compare the addresses of the entries and not their keys, which would be one more call into
            // the key type while we hold `entries`.
            if except_entry.is_some_and(|except_entry| std::ptr::eq(except_entry, mutex.as_ptr())) {
                continue;
            }
            // There can be many locked entries in front of the first one that we can evict, and we hold `entries` while
            // we go through them. So we skip locked entries without making a [ReplicaArc] for them and trying to lock
            // them through it, which would cost two atomic increments and two decrements of their reference count.
            // [PrimaryArc::is_locked] only looks at the state of their lock.
            // An entry that nobody else has a reference to isn't locked: whoever locks an entry has a [ReplicaArc]
            // for it, and while we hold `entries`, nobody who doesn't have one can get one (invariant 2A). For those
            // entries we skip the check, which would lock and unlock them once more, and lock them right away below.
            if mutex.num_replicas() > 0 && mutex.is_locked() {
                continue;
            }
            let replica = PrimaryArc::clone(mutex);
            match replica.try_lock_owned() {
                Some(guard) => {
                    if guard.value.is_some() {
                        let key = key.clone();
                        let locked_entry = LockedEntry {
                            mutex: replica,
                            guard,
                        };
                        locked.push((key, locked_entry));
                    } else {
                        // We have not created this `None` entry and according to invariant 2, we know that there is
                        // a [ReplicaArc] for it somewhere. Even though it seems to be unlocked, we know it exists.
                        // Because we have a lock on `entries`, invariant 2C tells us that this [ReplicaArc]'s destruction
                        // will wait for us before cleaning up the `None`.
                        // We don't need to worry about cleaning up the `None` ourselves.
                        // `replica` and `guard` are our two references, the others are somebody else's.
                        assert!(mutex.num_replicas() > 2, "Invariant violated");
                    }
                }
                None => {
                    // The entry wasn't locked when we checked above, but somebody who has a reference to it, e.g. a lock
                    // request that looked it up before we locked `entries`, locked it since. We skip it like the
                    // locked entries above.
                    //
                    // Invariant 2C:
                    // A failed try_lock means somebody else has the entry locked, and they have an [EntryHandle]
                    // for it, in their [Guard] or, if they are a waiting lock request that was just handed the
                    // lock, on its own. Dropping that deletes the entry if it is None. So we don't need
                    // to create a guard object here. Because we have a lock on `entries`, there are no
                    // race conditions with that cleanup.
                    // It's ok to just drop the [ReplicaArc] without calling _delete_if_unlocked_none_and_nobody_waiting_for_lock
                    // because we have a lock on `entries` and had that lock since the call to [PrimaryArc::clone].
                    assert!(mutex.num_replicas() > 1, "Invariant violated");
                }
            }
            if locked.len() >= num_entries {
                break;
            }
        }
        locked
            .into_iter()
            .map(|(key, locked_entry)| Self::_make_guard(this.clone(), key, locked_entry))
            .collect()
    }
}

/// A handle to an entry of the map that was looked up to get locked. A lock request has one while it waits for
/// the entry, and the [Guard] keeps it while it has the entry locked.
///
/// It holds the [ReplicaArc] for the entry and fulfills invariant 2C when it gets dropped: It locks `entries`,
/// drops the [ReplicaArc], and removes the entry from the map if it is `None` and nobody else has a [ReplicaArc] for it.
/// That is what happens if a lock request ends without having gotten the lock, e.g. because the future returned by
/// [LockableMapImpl::async_lock] or the stream returned by [LockableMapImpl::lock_all_entries] gets dropped,
/// or because [LockableMapImpl::blocking_lock] panics. And it is what happens when a [Guard] gets dropped, after
/// [LockableMapImpl::_unlock] has unlocked the entry, unless `_unlock` did the cleanup itself.
///
/// If the lock request does get the lock, [Self::try_lock] or [Self::into_guard] turns the [EntryHandle] into a [Guard].
///
/// Dropping an [EntryHandle] locks `entries`, so it must not get dropped while the current thread holds a lock on `entries`.
/// That includes user code that runs while we hold `entries`, e.g. a waker that a scan calls (see the TODO in invariant 3):
/// If it dropped a waiting lock request for this map, that would deadlock.
/// And dropping an [EntryHandle] panics if `entries` is poisoned, see [LockableMapImpl::_entries_for_drop].
pub(super) struct EntryHandle<K, V, C, S>
where
    K: Eq + PartialEq + Hash + Clone,
    C: LockableMapConfig + Clone,
    S: Borrow<LockableMapImpl<K, V, C>>,
{
    map: S,
    key: K,
    // Invariant: Is always Some unless [LockableMapImpl::_unlock] did the cleanup itself or this is in the middle of destruction
    mutex: Option<EntryReplica<C::WrappedV<V>>>,
}

impl<K, V, C, S> EntryHandle<K, V, C, S>
where
    K: Eq + PartialEq + Hash + Clone,
    C: LockableMapConfig + Clone,
    S: Borrow<LockableMapImpl<K, V, C>>,
{
    #[inline]
    fn new(map: S, key: K, mutex: EntryReplica<C::WrappedV<V>>) -> Self {
        Self {
            map,
            key,
            mutex: Some(mutex),
        }
    }

    #[inline]
    pub(super) fn map(&self) -> &S {
        &self.map
    }

    #[inline]
    pub(super) fn key(&self) -> &K {
        &self.key
    }

    /// The mutex of the entry. Lock it with [ReplicaArc::lock_owned], [ReplicaArc::blocking_lock_owned] or
    /// [ReplicaArc::try_lock_owned], which leave the [ReplicaArc] in this handle, and then call [Self::into_guard]
    /// with the result.
    #[inline]
    fn mutex(&self) -> &EntryReplica<C::WrappedV<V>> {
        self.mutex
            .as_ref()
            .expect("The self.mutex field must always be set unless this was already destructed")
    }

    /// Lock the entry if it isn't locked at the moment and turn the handle into a [Guard].
    /// If the entry is locked, this returns the handle unchanged.
    #[inline]
    fn try_lock(self) -> Result<Guard<K, V, C, S>, Self> {
        match self.mutex().try_lock_owned() {
            Some(guard) => Ok(self.into_guard(guard)),
            None => Err(self),
        }
    }

    /// Turn the handle into a [Guard]. `guard` must be the result of locking [Self::mutex].
    #[inline]
    fn into_guard(
        self,
        guard: ReplicaOwnedMutexGuard<EntryValue<C::WrappedV<V>>>,
    ) -> Guard<K, V, C, S> {
        Guard::new(self, guard)
    }
}

impl<K, V, C, S> Drop for EntryHandle<K, V, C, S>
where
    K: Eq + PartialEq + Hash + Clone,
    C: LockableMapConfig + Clone,
    S: Borrow<LockableMapImpl<K, V, C>>,
{
    #[inline]
    fn drop(&mut self) {
        if let Some(mutex) = self.mutex.take() {
            // To fulfill invariant 2C, we get the lock on `entries` first, then drop the [ReplicaArc] and clean up.
            if let Some(mut entries) = self.map.borrow()._entries_for_drop() {
                LockableMapImpl::_delete_if_unlocked_none_and_nobody_waiting_for_lock(
                    &mut entries,
                    &self.key,
                    mutex,
                );
            }
        }
    }
}

/// The stream that [LockableMapImpl::lock_all_entries] returns.
///
/// It goes through `keys` and looks up each key when it gets to it. If nobody else has the entry locked, it locks the
/// entry and returns it right away. If somebody else has it locked, it puts a future that waits for the entry into
/// `waiting` and goes on with the next key. When it has gotten an entry that it waited for, it returns that entry before
/// it goes on with the keys, unless the task has used up its tokio budget at that moment.
///
/// `F` is the type of `wait_for_entry`, which is always [LockableMapImpl::_wait_for_entry], and `Fut` is the type of
/// the future that it returns. That type can't be named because `_wait_for_entry` is an `async fn`, so the stream
/// takes both as type parameters.
struct LockAllEntriesStream<S, K, F, Fut> {
    map: S,
    // The keys that the stream hasn't gotten to yet
    keys: std::vec::IntoIter<K>,
    // One future for each entry that somebody else had locked when the stream got to it.
    // Each of them holds an [EntryHandle] for its entry and turns it into a [Guard] once it has the lock.
    waiting: FuturesUnordered<Fut>,
    wait_for_entry: F,
}

// Nothing in the stream is pinned: [FuturesUnordered] is [Unpin] and the futures in it have allocations of their own.
// Without this, the stream would only be [Unpin] if the key type is.
impl<S, K, F, Fut> Unpin for LockAllEntriesStream<S, K, F, Fut> {}

impl<K, V, C, S, F, Fut> Stream for LockAllEntriesStream<S, K, F, Fut>
where
    K: Eq + PartialEq + Hash + Clone,
    C: LockableMapConfig + Clone,
    S: Borrow<LockableMapImpl<K, V, C>> + Clone,
    F: Fn(EntryHandle<K, V, C, S>) -> Fut,
    Fut: Future<Output = Guard<K, V, C, S>>,
{
    type Item = Guard<K, V, C, S>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let stream = self.get_mut();
        loop {
            // Entries that the stream waited for and has gotten in the meantime come first. The stream holds their
            // locks already, and this way it doesn't hold them for longer than it has to.
            // If none of them is ready, polling `waiting` makes sure that we get woken when one of them is, and it
            // polls the future that was put in last for the first time, which gets that future in line for its entry.
            // (Before tokio 1.54, only if the task has budget left. Otherwise it gets in line on a later poll.)
            // We don't poll it when it's empty, because an empty [FuturesUnordered] returns `Ready(None)`, and that's
            // not the end of this stream if there are keys left.
            if !stream.waiting.is_empty()
                && let Poll::Ready(Some(guard)) = stream.waiting.poll_next_unpin(cx)
            {
                if guard.value().is_some() {
                    return Poll::Ready(Some(guard));
                }
                // The entry lost its value while the stream waited for it, there is nothing to return for this key.
                // Dropping the guard fulfills invariant 2C.
                std::mem::drop(guard);
                continue;
            }

            let Some(key) = stream.keys.next() else {
                // No keys left. If the stream still waits for entries, `waiting` was polled right above, after the
                // last future was put in, and none of them was ready.
                return if stream.waiting.is_empty() {
                    Poll::Ready(None)
                } else {
                    Poll::Pending
                };
            };

            // The stream gets to this key now. Look up the entry that the key has at this moment.
            // If it doesn't have one anymore, there is nothing to return for this key.
            let map = stream.map.clone();
            let mutex = {
                let entries = map.borrow()._entries();
                // Concurrency: [PrimaryArc::clone] happens while we have the lock on `entries`, see invariant 2A.
                // And we look the entry up with [MapLike::peek], which leaves the order of an LRU cache
                // as it is. A stream going through all entries isn't a use of those entries.
                entries.peek(&key).map(PrimaryArc::clone)
            };
            let Some(mutex) = mutex else {
                continue;
            };
            // To fulfill invariant 2C, we immediately put the [ReplicaArc] into an [EntryHandle] object.
            // That takes care of it if the stream gets dropped while it waits for this entry.
            let handle = EntryHandle::new(map, key, mutex);

            // If nobody else has the entry locked, lock it right away instead of going through tokio's lock future.
            // tokio's lock future makes the task yield when the task has used up its cooperative budget, and
            // since tokio 1.54 it has already locked the mutex when it does that. The stream would then hold the lock
            // of an entry that it hasn't returned. A try-lock doesn't use the budget, so the stream doesn't make the
            // task yield between entries that it can lock right away (the public functions document that).
            match handle.try_lock() {
                Ok(guard) => {
                    if guard.value().is_some() {
                        return Poll::Ready(Some(guard));
                    }
                    // The key has an entry but no value, and nobody has it locked. Somebody has a [ReplicaArc] for it
                    // (invariant 2): they looked it up and haven't locked it yet, or they have unlocked it and haven't
                    // dropped their [EntryHandle] yet. There is nothing to return for this key.
                    // Dropping the guard fulfills invariant 2C.
                    std::mem::drop(guard);
                }
                Err(handle) => {
                    // Somebody else has the entry locked. The stream waits for it in `waiting`, through tokio's lock
                    // future, and goes on with the next key. tokio hands the lock to the stream when the other side
                    // unlocks the entry, and the stream returns it the next time it gets polled, or later if the task
                    // has no budget left then.
                    // The next iteration of the loop polls the new future for the first time.
                    stream.waiting.push((stream.wait_for_entry)(handle));
                }
            }
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        // At most one entry for each key that is left and for each entry that the stream waits for
        (0, Some(self.keys.len() + self.waiting.len()))
    }
}

impl<K, V, C> Debug for LockableMapImpl<K, V, C>
where
    K: Eq + PartialEq + Hash + Clone,
    C: LockableMapConfig + Clone,
{
    fn fmt(&self, fmt: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        fmt.debug_struct("LockableMapImpl").finish()
    }
}

/// Simple wrapper around `MutexGuard<C::MapImpl<K, V>>`.
/// In the unit tests of this crate and with the `slow_assertions` feature, it checks invariant 2 when it gets created
/// and when it gets dropped. Otherwise, it doesn't do anything else.
struct EntriesGuard<'a, K, V, C>
where
    K: Eq + PartialEq + Hash + Clone,
    C: LockableMapConfig + Clone,
{
    entries: std::sync::MutexGuard<'a, C::MapImpl<K, V>>,
    _k: PhantomData<K>,
    _v: PhantomData<V>,
    _c: PhantomData<C>,
}

impl<'a, K, V, C> EntriesGuard<'a, K, V, C>
where
    K: Eq + PartialEq + Hash + Clone,
    C: LockableMapConfig + Clone,
{
    #[track_caller]
    fn new(entries: std::sync::MutexGuard<'a, C::MapImpl<K, V>>) -> Self {
        #[cfg(any(test, feature = "slow_assertions"))]
        Self::assert_invariant(&entries);

        Self {
            entries,
            _k: PhantomData,
            _v: PhantomData,
            _c: PhantomData,
        }
    }

    #[cfg(any(test, feature = "slow_assertions"))]
    #[track_caller]
    fn assert_invariant(entries: &C::MapImpl<K, V>) {
        MapLike::assert_invariant(entries);
        for (_key, entry) in entries.iter() {
            if entry.num_replicas() == 0 {
                let replica = PrimaryArc::clone(entry);
                let Ok(guard) = replica.try_lock() else {
                    panic!("We're the only one with access, locking can't fail");
                };
                assert!(
                    guard.value.is_some(),
                    "Invariant 2 violated. Found an entry without ReplicaArcs that is None."
                );
            }
        }
    }
}

impl<K, V, C> Deref for EntriesGuard<'_, K, V, C>
where
    K: Eq + PartialEq + Hash + Clone,
    C: LockableMapConfig + Clone,
{
    type Target = C::MapImpl<K, V>;

    fn deref(&self) -> &Self::Target {
        &self.entries
    }
}

impl<K, V, C> DerefMut for EntriesGuard<'_, K, V, C>
where
    K: Eq + PartialEq + Hash + Clone,
    C: LockableMapConfig + Clone,
{
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.entries
    }
}

#[cfg(any(test, feature = "slow_assertions"))]
impl<K, V, C> Drop for EntriesGuard<'_, K, V, C>
where
    K: Eq + PartialEq + Hash + Clone,
    C: LockableMapConfig + Clone,
{
    fn drop(&mut self) {
        // Not while a panic is unwinding. User code runs while we hold `entries`, e.g. `K::hash` when we remove an entry
        // that has no value and that nobody else references. If it panics there, the entry is still in the map, which
        // invariant 2 only allows while `entries` is locked. The check would panic again, and a panic while unwinding
        // aborts the process.
        if !std::thread::panicking() {
            Self::assert_invariant(&self.entries);
        }
    }
}

#[cfg(test)]
thread_local! {
    static HOOK_BEFORE_UNLOCK_LOCKS_ENTRIES: std::cell::RefCell<Option<Box<dyn FnOnce()>>> = const { std::cell::RefCell::new(None) };
}

/// The next time [LockableMapImpl::_unlock] is about to lock `entries` on the current thread, it calls `hook` first.
/// Tests use this to make a lock request arrive at that moment, which is where a request of another thread could arrive.
#[cfg(test)]
fn set_hook_before_unlock_locks_entries(hook: impl FnOnce() + 'static) {
    HOOK_BEFORE_UNLOCK_LOCKS_ENTRIES.with(|cell| *cell.borrow_mut() = Some(Box::new(hook)));
}

#[cfg(test)]
fn run_hook_before_unlock_locks_entries() {
    let hook = HOOK_BEFORE_UNLOCK_LOCKS_ENTRIES.with(|cell| cell.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lockable_hash_map::LockableHashMapConfig;

    #[test]
    fn test_debug() {
        let map = LockableMapImpl::<i64, String, LockableHashMapConfig>::new(LockableHashMapConfig);
        assert_eq!("LockableMapImpl", format!("{:?}", map));
    }

    /// One thread keeps dropping an `async_lock` future right after that future was handed the lock.
    /// Another thread keeps making locking calls with a limit, so it keeps looking for entries to evict.
    /// The key always has a value, so no entry without value is involved.
    ///
    /// This is a regression test for a race: The eviction scan found the entry locked, then the lock
    /// future gave up the lock and its handle to the entry without synchronizing with the scan, and the
    /// scan then saw an entry that seemed locked but that nobody had a handle to.
    ///
    /// The race doesn't hit every time. The test gives it two seconds. Without the fix, that was enough
    /// in every run on an idle machine and in about three of four runs on a busy one.
    #[test]
    fn dropping_a_pending_async_lock_while_another_thread_looks_for_entries_to_evict() {
        use crate::{AsyncLimit, InfallibleUnwrap, LockableHashMap, SyncLimit};
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::task::Context;
        use std::time::{Duration, Instant};

        let map = Arc::new(LockableHashMap::<i64, String>::new());
        let stop = Arc::new(AtomicBool::new(false));

        let dropping_thread = std::thread::spawn({
            let map = Arc::clone(&map);
            let stop = Arc::clone(&stop);
            move || {
                let waker = futures::task::noop_waker();
                let mut context = Context::from_waker(&waker);
                let mut round = 0u32;
                while !stop.load(Ordering::Relaxed) {
                    round = round.wrapping_add(1);
                    let mut guard = map
                        .blocking_lock(1, SyncLimit::no_limit())
                        .infallible_unwrap();
                    guard.insert(String::from("value"));
                    let mut waiter = Box::pin(map.async_lock(1, AsyncLimit::no_limit()));
                    assert!(waiter.as_mut().poll(&mut context).is_pending());
                    // The lock goes to the waiter ...
                    std::mem::drop(guard);
                    for _ in 0..(round % 32) {
                        std::hint::spin_loop();
                    }
                    // ... who gives up
                    std::mem::drop(waiter);
                }
            }
        });
        let evicting_thread = std::thread::spawn({
            let map = Arc::clone(&map);
            let stop = Arc::clone(&stop);
            move || {
                while !stop.load(Ordering::Relaxed) {
                    let _ = map.try_lock(
                        2,
                        SyncLimit::SoftLimit {
                            max_entries: 1.try_into().unwrap(),
                            // Keep the entry and give up on locking key 2
                            on_evict: |_entries| Err::<(), ()>(()),
                        },
                    );
                }
            }
        });

        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(2)
            && !dropping_thread.is_finished()
            && !evicting_thread.is_finished()
        {
            std::thread::sleep(Duration::from_millis(10));
        }
        stop.store(true, Ordering::Relaxed);

        let evicting_thread_result = evicting_thread.join();
        let dropping_thread_result = dropping_thread.join();
        assert!(
            evicting_thread_result.is_ok(),
            "The thread making locking calls with a limit panicked"
        );
        assert!(
            dropping_thread_result.is_ok(),
            "The thread dropping lock futures panicked"
        );
    }

    /// The eviction scan of a locking call with a limit looks at whether an entry is locked before it makes a reference
    /// to it and locks it. Somebody who already has a reference to the entry, e.g. a lock request that looked the entry
    /// up before the scan locked `entries`, can lock it between that check and the scan's own attempt to lock it. The
    /// scan then has to skip the entry like any other locked entry. The test locks the entry at that moment, with a hook
    /// that only exists in tests.
    mod entry_that_gets_locked_right_after_the_scan_found_it_unlocked {
        use super::*;
        use crate::utils::primary_arc::set_hook_after_is_locked_found_a_mutex_unlocked;
        use crate::{InfallibleUnwrap, SyncLimit};
        use std::cell::RefCell;
        use std::sync::Arc;

        type Map = LockableMapImpl<i64, String, LockableHashMapConfig>;
        type MapGuard = Guard<i64, String, LockableHashMapConfig, Arc<Map>>;

        /// A map with two entries that have values.
        /// Returns the map and its two keys in the order of the map, which is the order in which the eviction scan
        /// goes through them if somebody has a reference to both.
        fn map_with_two_entries() -> (Arc<Map>, i64, i64) {
            let map = Arc::new(Map::new(LockableHashMapConfig));
            for key in [1, 2] {
                Map::blocking_lock(Arc::clone(&map), key, SyncLimit::no_limit())
                    .infallible_unwrap()
                    .insert(format!("Value {key}"));
            }
            let keys = map.keys_with_entries_or_locked();
            (map, keys[0], keys[1])
        }

        /// Gets a reference to the entry of `key` the way a lock request does when it looks the entry up.
        /// The next time [PrimaryArc::is_locked] finds an entry unlocked on this thread, the entry of `key` gets
        /// locked through that reference.
        ///
        /// Returns the place where the guard for that lock goes. It is leaked, so that a failing test doesn't drop the
        /// guard while it unwinds: if dropping it panicked too, that would abort the test run.
        fn lock_entry_right_after_the_scan_found_it_unlocked(
            map: &Arc<Map>,
            key: i64,
        ) -> &'static RefCell<Option<MapGuard>> {
            let mutex = PrimaryArc::clone(map._entries().peek(&key).unwrap());
            let handle = EntryHandle::new(Arc::clone(map), key, mutex);
            let guard: &'static RefCell<Option<MapGuard>> = Box::leak(Box::new(RefCell::new(None)));
            set_hook_after_is_locked_found_a_mutex_unlocked(move || match handle.try_lock() {
                Ok(locked) => *guard.borrow_mut() = Some(locked),
                Err(handle) => {
                    // Dropping the handle would lock `entries`, which the scan holds
                    std::mem::forget(handle);
                    panic!("Nobody else has the entry locked, locking it can't fail");
                }
            });
            guard
        }

        #[test]
        fn locking_call_with_a_limit() {
            let (map, first_key, second_key) = map_with_two_entries();
            let guard_of_first_entry =
                lock_entry_right_after_the_scan_found_it_unlocked(&map, first_key);
            // The scan only looks at whether an entry that somebody has a reference to is locked if there aren't
            // enough entries that nobody has a reference to. So somebody has a reference to the second entry as well.
            let reference_to_second_entry =
                Map::hold_entry_without_locking_it(Arc::clone(&map), &second_key).unwrap();

            // The map is at its limit of two entries, so locking a third key has to evict one. The scan finds the
            // first entry unlocked, but it gets locked before the scan can lock it.
            let mut evicted = vec![];
            let guard_3 = Map::try_lock(
                Arc::clone(&map),
                3,
                SyncLimit::SoftLimit {
                    max_entries: 2.try_into().unwrap(),
                    on_evict: |entries| {
                        for mut entry in entries {
                            evicted.push(*entry.key());
                            entry.remove();
                        }
                        Ok::<(), !>(())
                    },
                },
            )
            .infallible_unwrap()
            .expect("Nobody else has key 3 locked");
            let guard_of_first_entry = guard_of_first_entry
                .borrow_mut()
                .take()
                .expect("The hook didn't run");
            assert_eq!(vec![second_key], evicted);
            assert_eq!(
                Some(&format!("Value {first_key}")),
                guard_of_first_entry.value()
            );
            std::mem::drop(guard_of_first_entry);
            std::mem::drop(guard_3);
            std::mem::drop(reference_to_second_entry);

            assert_eq!(vec![first_key], map.keys_with_entries_or_locked());
        }
    }

    /// A lock request can look an entry up and start to wait for it while the entry is being unlocked, right before
    /// [LockableMapImpl::_unlock] locks `entries`. Unlocking the entry then wakes that request, and its waker must not
    /// run while `entries` is locked: the waker here polls its task right away, and the task uses the map again.
    /// The test makes the request arrive at that moment, with a hook that only exists in tests.
    #[test]
    fn lock_request_that_arrives_while_the_entry_is_being_unlocked() {
        use crate::tests::{InlineTask, OnWake, run_with_timeout};
        use crate::{AsyncLimit, InfallibleUnwrap, LockableHashMap, SyncLimit};
        use std::sync::Arc;
        use std::time::Duration;

        let (map, task) = run_with_timeout(Duration::from_secs(10), || {
            let map = Arc::new(LockableHashMap::<i64, String>::new());
            let holder = map
                .blocking_lock_owned(1, SyncLimit::no_limit())
                .infallible_unwrap();
            let task = InlineTask::new(OnWake::Poll, {
                let map = Arc::clone(&map);
                async move {
                    let guard = map
                        .async_lock_owned(1, AsyncLimit::no_limit())
                        .await
                        .infallible_unwrap();
                    std::mem::drop(guard);
                }
            });
            set_hook_before_unlock_locks_entries({
                let task = Arc::clone(&task);
                move || {
                    task.poll();
                    assert!(!task.is_gone(), "The task must be waiting for the key now");
                }
            });

            std::mem::drop(holder);
            (map, task)
        });
        assert!(task.is_gone(), "The task didn't get the lock");
        assert_eq!(0, map.num_entries_or_locked());
    }

    /// Like [lock_request_that_arrives_while_the_entry_is_being_unlocked], but at that moment the lock request has only
    /// looked the entry up. It has a reference to the entry and doesn't wait for it yet. The entry has to stay in the
    /// map for that request.
    #[test]
    fn lock_request_that_looks_the_entry_up_while_the_entry_is_being_unlocked() {
        use crate::{InfallibleUnwrap, SyncLimit};
        use std::cell::RefCell;
        use std::rc::Rc;
        use std::sync::Arc;

        type Map = LockableMapImpl<i64, String, LockableHashMapConfig>;

        let map = Arc::new(Map::new(LockableHashMapConfig));
        let holder =
            Map::blocking_lock(Arc::clone(&map), 1, SyncLimit::no_limit()).infallible_unwrap();
        let request = Rc::new(RefCell::new(None));
        set_hook_before_unlock_locks_entries({
            let map = Arc::clone(&map);
            let request = Rc::clone(&request);
            move || {
                let reference = Map::hold_entry_without_locking_it(Arc::clone(&map), &1)
                    .expect("Key 1 is locked, so it has an entry");
                *request.borrow_mut() = Some(reference);
            }
        });

        std::mem::drop(holder);
        let request = request.borrow_mut().take().expect("The hook didn't run");

        // The request has a reference to the entry, so the entry is still in the map ...
        assert_eq!(vec![1], map.keys_with_entries_or_locked());
        // ... and it goes away with the request
        std::mem::drop(request);
        assert_eq!(0, map.num_entries_or_locked());
    }

    /// In tests and with the `slow_assertions` feature, the map checks invariant 2 each time it locks `entries`.
    /// If that check fails while a guard gets dropped, that has to be one panic. The check panics while it holds
    /// `entries`, which poisons it. A second panic from the cleanup of the guard, while the first one unwinds,
    /// would abort the process and with it this test binary.
    #[test]
    fn invariant_check_that_fails_while_a_guard_gets_dropped() {
        use crate::{InfallibleUnwrap, SyncLimit};
        use std::panic::{AssertUnwindSafe, catch_unwind};
        use std::sync::Arc;

        type Map = LockableMapImpl<i64, String, LockableHashMapConfig>;

        let map = Arc::new(Map::new(LockableHashMapConfig));
        let guard =
            Map::blocking_lock(Arc::clone(&map), 1, SyncLimit::no_limit()).infallible_unwrap();
        // Break invariant 2: an entry without a value that nobody has a [ReplicaArc] for
        let _ = map.entries.lock().unwrap().get_or_insert_none(&2);

        let result = catch_unwind(AssertUnwindSafe(|| std::mem::drop(guard)));

        let payload = result.expect_err("Dropping the guard didn't panic");
        let message = payload.downcast_ref::<&str>().copied().unwrap_or_default();
        assert!(message.contains("Invariant 2 violated"), "{message}");
        assert!(map.entries.is_poisoned());
    }

    /// A locking call still drops its limit if unlocking `entries` panics: once, and after `entries` got unlocked.
    /// Unlocking can panic in the unit tests of this crate and with the `slow_assertions` feature, when one of
    /// the checks fails that run then: the check of invariant 2, which these tests break, or the map's own
    /// `assert_invariant`. `on_evict` and what it owns are the user's, so the call must not lose them then
    /// either. The same goes for the key of the call: each of these tests also counts how often it got dropped.
    ///
    /// A call unlocks `entries` in two places while it has its limit. This one is the end of the block in which
    /// it looks up its entry.
    ///
    /// Rust doesn't drop the value of a block when a destructor of the block's variables panics. So the limit
    /// must not be part of the value of the block that holds `entries`, and this test fails if it is.
    #[test]
    fn limit_gets_dropped_if_unlocking_entries_panics() {
        use limit_and_a_panic_of_entries::{HashMap, Place, check};
        check::<HashMap>(Place::EndOfTheBlock);
    }

    /// See [limit_gets_dropped_if_unlocking_entries_panics]. This is the other place: the map is at the limit of
    /// the call (it has as many entries as the limit allows, and the key of the call is new) and has an entry to
    /// evict, so the call unlocks `entries` in the eviction loop, before it calls `on_evict`.
    #[test]
    fn limit_gets_dropped_if_unlocking_entries_panics_in_the_eviction_loop() {
        use limit_and_a_panic_of_entries::{HashMap, Place, check};
        check::<HashMap>(Place::FirstRoundOfTheEvictionLoop);
    }

    /// As [limit_gets_dropped_if_unlocking_entries_panics_in_the_eviction_loop], but `on_evict` leaves the entry
    /// that it got in the map. So the eviction loop has a second round, and it is the unlock of that round that
    /// panics.
    #[test]
    fn limit_gets_dropped_if_unlocking_entries_panics_in_the_second_round_of_the_eviction_loop() {
        use limit_and_a_panic_of_entries::{HashMap, Place, check};
        check::<HashMap>(Place::SecondRoundOfTheEvictionLoop);
    }

    /// The checks of [limit_gets_dropped_if_unlocking_entries_panics] also run when `entries` gets locked. Here
    /// invariant 2 is broken before the call starts, so the call panics when it locks `entries` for the first
    /// time. It still has to drop its limit once, and after that panic has unlocked `entries`.
    #[test]
    fn limit_gets_dropped_if_locking_entries_panics() {
        use limit_and_a_panic_of_entries::{HashMap, Place, check};
        check::<HashMap>(Place::FirstLock);
    }

    /// As [limit_gets_dropped_if_locking_entries_panics], but it is the lock of the second round of the eviction
    /// loop that panics: `on_evict` breaks invariant 2 while `entries` isn't locked.
    #[test]
    fn limit_gets_dropped_if_locking_entries_panics_in_the_second_round_of_the_eviction_loop() {
        use limit_and_a_panic_of_entries::{HashMap, Place, check};
        check::<HashMap>(Place::LockOfTheSecondRound);
    }

    /// As [limit_gets_dropped_if_unlocking_entries_panics], but the call has called `on_evict` before it gets
    /// to the block in which it looks up its entry.
    #[test]
    fn limit_gets_dropped_if_unlocking_entries_panics_after_a_call_of_on_evict() {
        use limit_and_a_panic_of_entries::{HashMap, Place, check};
        check::<HashMap>(Place::EndOfTheBlockAfterOnEvict);
    }

    /// The six tests above, for the map of a [LockableLruCache](crate::LockableLruCache). Both kinds of maps
    /// make their locking calls with the same code, and this test notices if that stops being true for what
    /// happens to the limit in these six cases.
    #[cfg(feature = "lru")]
    #[test]
    fn limit_gets_dropped_if_locking_or_unlocking_entries_of_a_cache_panics() {
        use limit_and_a_panic_of_entries::{LruCache, Place, check};
        check::<LruCache>(Place::EndOfTheBlock);
        check::<LruCache>(Place::FirstRoundOfTheEvictionLoop);
        check::<LruCache>(Place::SecondRoundOfTheEvictionLoop);
        check::<LruCache>(Place::FirstLock);
        check::<LruCache>(Place::LockOfTheSecondRound);
        check::<LruCache>(Place::EndOfTheBlockAfterOnEvict);
    }

    /// What the `limit_gets_dropped_if_...` tests above share
    mod limit_and_a_panic_of_entries {
        use super::*;
        use crate::{AsyncLimit, SyncLimit};
        use futures::executor::block_on;
        use std::cell::{Cell, RefCell};
        use std::hash::Hasher;
        use std::num::NonZeroUsize;
        use std::panic::{AssertUnwindSafe, catch_unwind};
        use std::sync::{Arc, Mutex, TryLockError};

        thread_local! {
            /// The next call of `K::hash` on this thread runs this first
            static HOOK_IN_HASH: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
            /// The next call of `on_evict` on this thread puts this into [HOOK_IN_HASH] when it is done
            static HOOK_IN_HASH_AFTER_ON_EVICT: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
            /// The next call of `on_evict` on this thread runs this when it has let go of the entries that it got
            static HOOK_IN_ON_EVICT: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
            /// Whether `on_evict` removes the entries that it gets, on this thread
            static ON_EVICT_REMOVES: Cell<bool> = const { Cell::new(false) };
            /// The limit of the calls on this thread
            static MAX_ENTRIES: Cell<usize> = const { Cell::new(0) };
            static NUM_CALLS_OF_ON_EVICT: Cell<usize> = const { Cell::new(0) };
            /// How many keys that a test made got dropped on this thread. Their clones don't count.
            static KEYS_OF_THE_TEST_DROPPED: Cell<usize> = const { Cell::new(0) };
        }

        /// The second field says whether this is a clone. It is not part of the key.
        pub(super) struct Key(i64, bool);

        impl PartialEq for Key {
            fn eq(&self, other: &Self) -> bool {
                self.0 == other.0
            }
        }

        impl Eq for Key {}

        impl Clone for Key {
            fn clone(&self) -> Self {
                Key(self.0, true)
            }
        }

        impl Drop for Key {
            fn drop(&mut self) {
                if !self.1 {
                    KEYS_OF_THE_TEST_DROPPED.set(KEYS_OF_THE_TEST_DROPPED.get() + 1);
                }
            }
        }

        impl Hash for Key {
            fn hash<H: Hasher>(&self, state: &mut H) {
                let hook = HOOK_IN_HASH.with(|hook| hook.borrow_mut().take());
                if let Some(hook) = hook {
                    hook();
                }
                self.0.hash(state);
            }
        }

        type MapImpl<M> = LockableMapImpl<Key, String, <M as TestMap>::Config>;

        /// A map of one of the two kinds, in an `Arc`
        pub(super) trait TestMap: Borrow<MapImpl<Self>> + Clone + 'static {
            type Config: LockableMapConfig + Clone + 'static;
            fn new_map() -> Self;
        }

        /// The map of a [LockableHashMap](crate::LockableHashMap)
        pub(super) type HashMap = Arc<LockableMapImpl<Key, String, LockableHashMapConfig>>;

        impl TestMap for HashMap {
            type Config = LockableHashMapConfig;

            fn new_map() -> Self {
                Arc::new(LockableMapImpl::new(LockableHashMapConfig))
            }
        }

        #[cfg(feature = "lru")]
        pub(super) type LruCache = Arc<crate::LockableLruCache<Key, String>>;

        #[cfg(feature = "lru")]
        impl TestMap for LruCache {
            type Config =
                crate::lockable_lru_cache::LockableLruCacheConfig<crate::utils::time::RealTime>;

            fn new_map() -> Self {
                Arc::new(crate::LockableLruCache::new())
            }
        }

        fn map_impl<M: TestMap>(map: &M) -> &MapImpl<M> {
            <M as Borrow<MapImpl<M>>>::borrow(map)
        }

        /// Something that `on_evict` owns. When it gets dropped, it writes down what state `entries` is in.
        struct LooksAtEntriesWhenDropped<M: TestMap> {
            map: M,
            seen: Arc<Mutex<Vec<&'static str>>>,
        }

        impl<M: TestMap> Drop for LooksAtEntriesWhenDropped<M> {
            fn drop(&mut self) {
                let state = match map_impl(&self.map).entries.try_lock() {
                    Ok(_) => "unlocked",
                    Err(TryLockError::Poisoned(_)) => "unlocked and poisoned",
                    Err(TryLockError::WouldBlock) => "locked",
                };
                self.seen.lock().unwrap().push(state);
            }
        }

        /// One of the eight calls that take a limit. The `on_evict` of the limit owns the given object.
        type Call<M> = fn(&M, LooksAtEntriesWhenDropped<M>);

        fn max_entries() -> NonZeroUsize {
            NonZeroUsize::new(MAX_ENTRIES.get()).unwrap()
        }

        /// What `on_evict` does when it has left the entries that it got in the map, or has removed them
        fn on_evict_got_called<T>(evicted: Vec<T>) {
            std::mem::drop(evicted);
            NUM_CALLS_OF_ON_EVICT.set(NUM_CALLS_OF_ON_EVICT.get() + 1);
            let hook = HOOK_IN_ON_EVICT.with(|hook| hook.borrow_mut().take());
            if let Some(hook) = hook {
                hook();
            }
            let hook = HOOK_IN_HASH_AFTER_ON_EVICT.with(|hook| hook.borrow_mut().take());
            if let Some(hook) = hook {
                HOOK_IN_HASH.with(|hook_in_hash| *hook_in_hash.borrow_mut() = Some(hook));
            }
        }

        macro_rules! sync_limit {
            ($owned:ident) => {
                SyncLimit::SoftLimit {
                    max_entries: max_entries(),
                    on_evict: move |mut evicted: Vec<_>| {
                        let _owned_by_the_closure = &$owned;
                        if ON_EVICT_REMOVES.get() {
                            for entry in evicted.iter_mut() {
                                entry.remove();
                            }
                        }
                        on_evict_got_called(evicted);
                        Ok::<(), ()>(())
                    },
                }
            };
        }
        macro_rules! async_limit {
            ($owned:ident) => {
                AsyncLimit::SoftLimit {
                    max_entries: max_entries(),
                    on_evict: move |mut evicted: Vec<_>| {
                        let _owned_by_the_closure = &$owned;
                        if ON_EVICT_REMOVES.get() {
                            for entry in evicted.iter_mut() {
                                entry.remove();
                            }
                        }
                        on_evict_got_called(evicted);
                        async { Ok::<(), ()>(()) }
                    },
                }
            };
        }

        /// Where the call locks or unlocks `entries` and that panics
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(super) enum Place {
            /// The map is far from the limit. It is the unlock at the end of the block in which the call looks
            /// up its entry.
            EndOfTheBlock,
            /// The map is at the limit of the call and has an entry to evict. It is the unlock in the eviction
            /// loop, before the call calls `on_evict` for the first time.
            FirstRoundOfTheEvictionLoop,
            /// As before, but `on_evict` leaves the entry in the map, so the loop has a second round, and it is
            /// the unlock of that round.
            SecondRoundOfTheEvictionLoop,
            /// The map is far from the limit, and invariant 2 is broken before the call starts. It is the first
            /// time that the call locks `entries`: the check of invariant 2 that runs then panics, and that
            /// panic unlocks `entries`.
            FirstLock,
            /// The map is at the limit of the call and has an entry to evict. `on_evict` leaves the entry in the
            /// map and breaks invariant 2, while `entries` isn't locked. It is the lock of the second round of
            /// the eviction loop: the check of invariant 2 that runs then panics.
            LockOfTheSecondRound,
            /// The map is at the limit of the call and has an entry to evict, and `on_evict` removes it. It is
            /// the unlock at the end of the block in which the call looks up its entry, after that call of
            /// `on_evict`.
            EndOfTheBlockAfterOnEvict,
        }

        pub(super) fn check<M: TestMap>(place: Place) {
            // Each of the four calls that take a limit, for a map that is borrowed and for one in an `Arc`.
            // The key of the call is not a clone, so [KEYS_OF_THE_TEST_DROPPED] counts it.
            let calls: [(&str, Call<M>); 8] = [
                ("blocking_lock", |map, owned| {
                    std::mem::drop(MapImpl::<M>::blocking_lock(
                        map_impl(map),
                        Key(1, false),
                        sync_limit!(owned),
                    ));
                }),
                ("blocking_lock, Arc", |map, owned| {
                    std::mem::drop(MapImpl::<M>::blocking_lock(
                        M::clone(map),
                        Key(1, false),
                        sync_limit!(owned),
                    ));
                }),
                ("try_lock", |map, owned| {
                    std::mem::drop(MapImpl::<M>::try_lock(
                        map_impl(map),
                        Key(1, false),
                        sync_limit!(owned),
                    ));
                }),
                ("try_lock, Arc", |map, owned| {
                    std::mem::drop(MapImpl::<M>::try_lock(
                        M::clone(map),
                        Key(1, false),
                        sync_limit!(owned),
                    ));
                }),
                ("async_lock", |map, owned| {
                    std::mem::drop(block_on(MapImpl::<M>::async_lock(
                        map_impl(map),
                        Key(1, false),
                        async_limit!(owned),
                    )));
                }),
                ("async_lock, Arc", |map, owned| {
                    std::mem::drop(block_on(MapImpl::<M>::async_lock(
                        M::clone(map),
                        Key(1, false),
                        async_limit!(owned),
                    )));
                }),
                ("try_lock_async", |map, owned| {
                    std::mem::drop(block_on(MapImpl::<M>::try_lock_async(
                        map_impl(map),
                        Key(1, false),
                        async_limit!(owned),
                    )));
                }),
                ("try_lock_async, Arc", |map, owned| {
                    std::mem::drop(block_on(MapImpl::<M>::try_lock_async(
                        M::clone(map),
                        Key(1, false),
                        async_limit!(owned),
                    )));
                }),
            ];

            for (name, call) in calls {
                let name = format!("{name}, {place:?}");
                let map = M::new_map();
                let in_the_loop = matches!(
                    place,
                    Place::FirstRoundOfTheEvictionLoop
                        | Place::SecondRoundOfTheEvictionLoop
                        | Place::LockOfTheSecondRound
                        | Place::EndOfTheBlockAfterOnEvict
                );
                ON_EVICT_REMOVES.set(place == Place::EndOfTheBlockAfterOnEvict);
                if in_the_loop {
                    // Key 3 has a value, and its entry was made in a call with a limit. It is the first entry
                    // that a limit evicts: a hash map keeps track of the order in which entries get inserted
                    // from its first call with a limit on, so key 3 comes before key 2 below, and in a cache
                    // key 3 is the entry that wasn't used for the longest time.
                    MAX_ENTRIES.set(100);
                    let mut guard = MapImpl::<M>::blocking_lock(
                        map_impl(&map),
                        Key(3, false),
                        SyncLimit::SoftLimit {
                            max_entries: max_entries(),
                            on_evict: |_evicted| Ok::<(), ()>(()),
                        },
                    )
                    .unwrap();
                    guard.insert(String::from("Value"));
                }
                // In the loop: with the entry for key 2 below, the map has as many entries as this limit allows,
                // so the new key of the call needs an eviction
                MAX_ENTRIES.set(if in_the_loop { 2 } else { 100 });
                NUM_CALLS_OF_ON_EVICT.set(0);
                // An entry without a value, and a [ReplicaArc] for it that isn't in an [EntryHandle]
                let replica = match map_impl(&map)
                    .entries
                    .lock()
                    .unwrap()
                    .get_or_insert_none(&Key(2, false))
                {
                    GetOrInsertNoneResult::Existing(entry)
                    | GetOrInsertNoneResult::Inserted(entry) => PrimaryArc::clone(entry),
                };
                let num_entries_before_the_call = map_impl(&map).entries.lock().unwrap().len();
                assert_eq!(
                    if in_the_loop { 2 } else { 1 },
                    num_entries_before_the_call,
                    "{name}: the number of entries before the call"
                );
                // When the [ReplicaArc] goes away without the cleanup of invariant 2C, invariant 2 is broken:
                // there is an entry without a value that nobody has a [ReplicaArc] for. The next check of the
                // invariant panics, and the checks run when `entries` gets locked and when it gets unlocked.
                let break_invariant_2: Box<dyn FnOnce()> =
                    Box::new(move || std::mem::drop(replica));
                match place {
                    // The call hashes its key while it holds `entries`, and the [ReplicaArc] goes away in
                    // there. So the first unlock of the call is what panics.
                    Place::EndOfTheBlock | Place::FirstRoundOfTheEvictionLoop => {
                        HOOK_IN_HASH.with(|hook| *hook.borrow_mut() = Some(break_invariant_2));
                    }
                    // The same, in the first call of `K::hash` after `on_evict` got called
                    // (For `EndOfTheBlockAfterOnEvict`: the second round has room for the key of the call, so the
                    // next unlock is the one at the end of the block.)
                    Place::SecondRoundOfTheEvictionLoop | Place::EndOfTheBlockAfterOnEvict => {
                        HOOK_IN_HASH_AFTER_ON_EVICT
                            .with(|hook| *hook.borrow_mut() = Some(break_invariant_2));
                    }
                    // The [ReplicaArc] goes away in `on_evict`, while `entries` isn't locked
                    Place::LockOfTheSecondRound => {
                        HOOK_IN_ON_EVICT.with(|hook| *hook.borrow_mut() = Some(break_invariant_2));
                    }
                    // The [ReplicaArc] goes away right here, before the call
                    Place::FirstLock => break_invariant_2(),
                }
                let seen = Arc::new(Mutex::new(Vec::new()));
                let owned = LooksAtEntriesWhenDropped {
                    map: map.clone(),
                    seen: Arc::clone(&seen),
                };

                KEYS_OF_THE_TEST_DROPPED.set(0);
                let result = catch_unwind(AssertUnwindSafe(|| call(&map, owned)));
                assert_eq!(
                    1,
                    KEYS_OF_THE_TEST_DROPPED.get(),
                    "{name}: how often the key of the call got dropped"
                );

                assert!(
                    HOOK_IN_HASH.with(|hook| hook.borrow().is_none())
                        && HOOK_IN_HASH_AFTER_ON_EVICT.with(|hook| hook.borrow().is_none())
                        && HOOK_IN_ON_EVICT.with(|hook| hook.borrow().is_none()),
                    "{name}: the hook that breaks invariant 2 didn't run"
                );
                let payload = result.expect_err("The call didn't panic");
                let message = payload.downcast_ref::<&str>().copied().unwrap_or_default();
                assert!(
                    message.contains("Invariant 2 violated"),
                    "{name}: {message}"
                );
                assert_eq!(
                    vec!["unlocked and poisoned"],
                    *seen.lock().unwrap(),
                    "{name}: the state of `entries` each time the limit got dropped",
                );
                assert_eq!(
                    usize::from(matches!(
                        place,
                        Place::SecondRoundOfTheEvictionLoop
                            | Place::LockOfTheSecondRound
                            | Place::EndOfTheBlockAfterOnEvict
                    )),
                    NUM_CALLS_OF_ON_EVICT.get(),
                    "{name}: the number of calls of `on_evict`"
                );
                // This is what tells the places apart. At the end of the block, the call has made its entry when
                // unlocking panics. In the eviction loop and at the first lock, the panic comes before that.
                let entries = match map_impl(&map).entries.lock() {
                    Ok(entries) => entries,
                    Err(poisoned) => poisoned.into_inner(),
                };
                assert_eq!(
                    matches!(
                        place,
                        Place::EndOfTheBlock | Place::EndOfTheBlockAfterOnEvict
                    ),
                    entries.peek(&Key(1, false)).is_some(),
                    "{name}: whether the call has made its entry"
                );
                // After a call of `on_evict` that has removed an entry, the map has one entry less and the entry
                // of the call more
                assert_eq!(
                    num_entries_before_the_call + usize::from(place == Place::EndOfTheBlock),
                    entries.len(),
                    "{name}: the number of entries after the call"
                );
            }
        }
    }
}
