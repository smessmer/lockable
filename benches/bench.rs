use criterion::{Criterion, criterion_group, criterion_main};
use futures::StreamExt;
#[cfg(feature = "lru")]
use lockable::LockableLruCache;
use lockable::{InfallibleUnwrap, LockPool, LockableHashMap, SyncLimit};
use std::hint::black_box;
use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex};
use std::thread;

pub fn hashmap(c: &mut Criterion) {
    let mut g = c.benchmark_group("hashmap (insert + remove)");
    g.bench_function("std::HashMap", |b| {
        let mut hashmap = std::collections::HashMap::<i64, ()>::new();
        b.iter(|| {
            hashmap.insert(4, ());
            hashmap.remove(&4);
        })
    });
    g.finish();
}

pub fn single_thread_lock_unlock(c: &mut Criterion) {
    let mut g = c.benchmark_group("single thread lock unlock");
    g.bench_function("std::Mutex", |b| {
        let mutex = Mutex::new(());
        b.iter(|| {
            let _g = mutex.lock().unwrap();
        })
    });
    g.bench_function("tokio::Mutex (blocking_lock)", |b| {
        let mutex = tokio::sync::Mutex::new(());
        b.iter(|| {
            let _g = mutex.blocking_lock();
        })
    });
    g.bench_function("tokio::Mutex (async_lock)", |b| {
        let mutex = tokio::sync::Mutex::new(());
        b.to_async(tokio::runtime::Runtime::new().unwrap())
            .iter(|| async {
                let _g = mutex.lock().await;
            })
    });
    g.bench_function("LockPool (blocking_lock)", |b| {
        let pool = LockPool::new();
        b.iter(|| {
            let _g = pool.blocking_lock(black_box(3));
        })
    });
    // TODO add _owned methods once they're implemented
    g.bench_function("LockPool (try_lock)", |b| {
        let pool = LockPool::new();
        b.iter(|| {
            let _g = pool.try_lock(black_box(3)).unwrap();
        })
    });
    g.bench_function("LockPool (async_lock)", |b| {
        let pool = LockPool::new();
        b.to_async(tokio::runtime::Runtime::new().unwrap())
            .iter(|| async {
                let _g = pool.async_lock(black_box(3)).await;
            })
    });
    g.finish();
}

pub fn multi_thread_lock_unlock(c: &mut Criterion) {
    const NUM_THREADS: usize = 500;
    const NUM_LOCKS_PER_THREAD: usize = 1000;

    let mut g = c.benchmark_group("multi thread lock unlock");
    g.bench_function("std::Mutex", |b| {
        let mutex = Arc::new(Mutex::new(()));
        b.iter(move || {
            spawn_threads(NUM_THREADS, |_| {
                for _ in 0..NUM_LOCKS_PER_THREAD {
                    let _g = mutex.lock().unwrap();
                }
            });
        })
    });
    g.bench_function("tokio::Mutex (blocking_lock)", |b| {
        let mutex = Arc::new(tokio::sync::Mutex::new(()));
        b.iter(move || {
            spawn_threads(NUM_THREADS, |_| {
                for _ in 0..NUM_LOCKS_PER_THREAD {
                    let _g = mutex.blocking_lock();
                }
            });
        })
    });
    g.bench_function("LockPool (blocking_lock)", |b| {
        let pool = LockPool::new();
        b.iter(move || {
            spawn_threads(NUM_THREADS, |_| {
                for _ in 0..NUM_LOCKS_PER_THREAD {
                    let _g = pool.blocking_lock(black_box(3));
                }
            });
        })
    });
}

pub fn lock_all_entries(c: &mut Criterion) {
    const NUM_ENTRIES: i64 = 1000;

    let mut g = c.benchmark_group("lock_all_entries (1000 entries, consume the stream)");
    g.bench_function("LockableHashMap", |b| {
        let map = hash_map_with_entries(NUM_ENTRIES);
        b.iter(|| {
            futures::executor::block_on(async {
                let stream = map.lock_all_entries().await;
                black_box(stream.count().await)
            })
        })
    });
    #[cfg(feature = "lru")]
    g.bench_function("LockableLruCache", |b| {
        let cache = lru_cache_with_entries(NUM_ENTRIES);
        b.iter(|| {
            futures::executor::block_on(async {
                let stream = cache.lock_all_entries().await;
                black_box(stream.count().await)
            })
        })
    });
    // In a tokio task, the task's cooperative budget comes into play
    g.bench_function("LockableHashMap (owned, in a tokio task)", |b| {
        let map = Arc::new(hash_map_with_entries(NUM_ENTRIES));
        b.to_async(tokio::runtime::Runtime::new().unwrap())
            .iter(|| {
                let map = Arc::clone(&map);
                async move {
                    let task = tokio::spawn(async move {
                        let stream = map.lock_all_entries_owned().await;
                        stream.count().await
                    });
                    black_box(task.await.unwrap())
                }
            })
    });
    g.finish();
}

/// A [SyncLimit::SoftLimit] of `$max_entries` entries. The entries that it evicts get removed.
macro_rules! soft_limit {
    ($max_entries: expr) => {
        SyncLimit::SoftLimit {
            max_entries: $max_entries,
            on_evict: |entries| {
                for mut entry in entries {
                    entry.remove();
                }
                Ok::<(), !>(())
            },
        }
    };
}

pub fn lock_with_soft_limit(c: &mut Criterion) {
    const NUM_ENTRIES: i64 = 1000;
    let limit = NonZeroUsize::new(NUM_ENTRIES as usize).unwrap();

    let mut g = c.benchmark_group("blocking_lock with SoftLimit (1000 entries, limit 1000)");
    g.bench_function("LockableHashMap (new key, evicts one)", |b| {
        let map = hash_map_with_entries(NUM_ENTRIES);
        let mut next_key = NUM_ENTRIES;
        b.iter(|| {
            let mut guard = map
                .blocking_lock(black_box(next_key), soft_limit!(limit))
                .infallible_unwrap();
            guard.insert(next_key);
            next_key += 1;
        })
    });
    // Locking a key that has an entry doesn't add an entry, so nothing gets evicted
    g.bench_function("LockableHashMap (existing key)", |b| {
        let map = hash_map_with_entries(NUM_ENTRIES);
        let mut key = 0;
        b.iter(|| {
            let guard = map
                .blocking_lock(black_box(key), soft_limit!(limit))
                .infallible_unwrap();
            black_box(guard.value());
            key = (key + 1) % NUM_ENTRIES;
        })
    });
    g.bench_function("LockableHashMap (new key, 500 locked)", |b| {
        let map = LockableHashMap::<i64, i64>::new();
        // The first 500 keys stay locked. They are the entries that were inserted first, so each call
        // steps over them before it finds an entry that it can evict.
        let locked_guards: Vec<_> = (0..NUM_ENTRIES / 2)
            .map(|key| {
                let mut guard = map
                    .blocking_lock(key, soft_limit!(limit))
                    .infallible_unwrap();
                guard.insert(key);
                guard
            })
            .collect();
        for key in NUM_ENTRIES / 2..NUM_ENTRIES {
            map.blocking_lock(key, soft_limit!(limit))
                .infallible_unwrap()
                .insert(key);
        }
        let mut next_key = NUM_ENTRIES;
        b.iter(|| {
            let mut guard = map
                .blocking_lock(black_box(next_key), soft_limit!(limit))
                .infallible_unwrap();
            guard.insert(next_key);
            next_key += 1;
        });
        std::mem::drop(locked_guards);
    });
    #[cfg(feature = "lru")]
    g.bench_function("LockableLruCache (new key, evicts one)", |b| {
        let cache = lru_cache_with_entries(NUM_ENTRIES);
        let mut next_key = NUM_ENTRIES;
        b.iter(|| {
            let mut guard = cache
                .blocking_lock(black_box(next_key), soft_limit!(limit))
                .infallible_unwrap();
            guard.insert(next_key);
            next_key += 1;
        })
    });
    #[cfg(feature = "lru")]
    g.bench_function("LockableLruCache (existing key)", |b| {
        let cache = lru_cache_with_entries(NUM_ENTRIES);
        let mut key = 0;
        b.iter(|| {
            let guard = cache
                .blocking_lock(black_box(key), soft_limit!(limit))
                .infallible_unwrap();
            black_box(guard.value());
            key = (key + 1) % NUM_ENTRIES;
        })
    });
    #[cfg(feature = "lru")]
    g.bench_function("LockableLruCache (new key, 500 locked)", |b| {
        let cache = LockableLruCache::<i64, i64>::new();
        // The first 500 keys stay locked. They are the least recently used entries, so each call
        // steps over them before it finds an entry that it can evict.
        let locked_guards: Vec<_> = (0..NUM_ENTRIES / 2)
            .map(|key| {
                let mut guard = cache
                    .blocking_lock(key, SyncLimit::no_limit())
                    .infallible_unwrap();
                guard.insert(key);
                guard
            })
            .collect();
        for key in NUM_ENTRIES / 2..NUM_ENTRIES {
            cache
                .blocking_lock(key, SyncLimit::no_limit())
                .infallible_unwrap()
                .insert(key);
        }
        let mut next_key = NUM_ENTRIES;
        b.iter(|| {
            let mut guard = cache
                .blocking_lock(black_box(next_key), soft_limit!(limit))
                .infallible_unwrap();
            guard.insert(next_key);
            next_key += 1;
        });
        std::mem::drop(locked_guards);
    });
    g.finish();
}

fn spawn_threads(num: usize, func: impl Fn(usize) + Send + Sync) {
    thread::scope(|s| {
        for _ in 0..num {
            s.spawn(|| func(num));
        }
    });
}

/// A map with the keys `0..num_entries`, each with its key as value
fn hash_map_with_entries(num_entries: i64) -> LockableHashMap<i64, i64> {
    let map = LockableHashMap::new();
    for key in 0..num_entries {
        map.blocking_lock(key, SyncLimit::no_limit())
            .infallible_unwrap()
            .insert(key);
    }
    map
}

/// A cache with the keys `0..num_entries`, each with its key as value
#[cfg(feature = "lru")]
fn lru_cache_with_entries(num_entries: i64) -> LockableLruCache<i64, i64> {
    let cache = LockableLruCache::new();
    for key in 0..num_entries {
        cache
            .blocking_lock(key, SyncLimit::no_limit())
            .infallible_unwrap()
            .insert(key);
    }
    cache
}

criterion_group!(
    benches,
    hashmap,
    single_thread_lock_unlock,
    multi_thread_lock_unlock,
    lock_all_entries,
    lock_with_soft_limit,
);
criterion_main!(benches);
