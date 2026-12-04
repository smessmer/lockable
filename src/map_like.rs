use std::hash::Hash;

pub enum GetOrInsertNoneResult<'a, V> {
    Existing(&'a V),
    Inserted(&'a V),
}

/// [MapLike] needs to be implemented for each kind of map we want to support, e.g.
/// for [LruCache] and [HashMap]. This is the basis for that map becoming usable in a [LockableMapImpl]
/// instance.
pub trait MapLike<K, V>: IntoIterator<Item = (K, V)>
where
    K: Eq + PartialEq + Hash + Clone,
{
    type ItemIter<'a>: Iterator<Item = (&'a K, &'a V)>
    where
        Self: 'a,
        K: 'a,
        V: 'a;

    fn new() -> Self;

    fn len(&self) -> usize;

    fn get_or_insert_none<'s>(&'s mut self, key: &K) -> GetOrInsertNoneResult<'s, V>;

    fn get(&mut self, key: &K) -> Option<&V>;

    /// Like [Self::get], but this doesn't count as using the entry.
    fn peek(&self, key: &K) -> Option<&V>;

    fn remove(&mut self, key: &K) -> Option<V>;

    fn iter(&self) -> Self::ItemIter<'_>;

    /// Every locking call with a limit calls this before it looks at the entries. A map that needs bookkeeping for
    /// [Self::eviction_order] starts it here, so that a map that never gets locked with a limit doesn't pay for it.
    fn track_eviction_order(&mut self) {}

    /// The entries in the order in which a limit evicts them, which isn't necessarily the order of [Self::iter].
    /// The iterator can return an entry a second time if the caller has locked it in the meantime.
    /// [Self::track_eviction_order] must have been called before.
    fn eviction_order<'a>(&'a mut self) -> impl Iterator<Item = (&'a K, &'a V)>
    where
        K: 'a,
        V: 'a,
    {
        self.iter()
    }

    /// Panics if the map violates an invariant of its own. It must not call into the key type: it also runs when
    /// a guard gets dropped while a panic is unwinding, and a second panic there aborts the process.
    #[cfg(any(test, feature = "slow_assertions"))]
    fn assert_invariant(&self) {}
}
