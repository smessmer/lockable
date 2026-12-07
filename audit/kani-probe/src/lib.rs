// Kani 0.68.0 probe against lockable's real code (2026-12-07, 4-core shared machine).
// Observed:
// - arc_and_std_mutex_sequential: VERIFICATION SUCCESSFUL in 0.87 s (11 s incl. build); Kani warns
//   "Kani currently does not support concurrency ... treated as sequential operations"
//   (atomic_load/store/cxchg/xadd/...).
// - racy_increment_threads (cfg(probe_threads)): Kani ICE at kani-compiler/src/intrinsics.rs:243
//   (catch_unwind intrinsic signature assertion) - std::thread::spawn cannot even be compiled.
// - lockable_blocking_sequential: same ICE (code reachable from blocking_lock hits catch_unwind).
// - lockable_async_sequential (-Z async-lib): compiles, CBMC symbolic execution still running
//   after 900 s at ~4.5 GB RSS; killed by timeout, no verdict.
#[cfg(kani)]
mod proofs {
    use lockable::{AsyncLimit, LockableHashMap, SyncLimit};
    use std::sync::{
        atomic::{AtomicU32, Ordering},
        Arc, Mutex,
    };

    #[kani::proof]
    fn arc_and_std_mutex_sequential() {
        let a = Arc::new(Mutex::new(0u8));
        let b = Arc::clone(&a);
        assert_eq!(Arc::strong_count(&a), 2);
        *b.lock().unwrap() += 1;
        drop(b);
        assert_eq!(Arc::strong_count(&a), 1);
        assert_eq!(*a.lock().unwrap(), 1);
    }

    // Lost update: can fail on real hardware under some interleavings.
    #[cfg(probe_threads)]
    #[kani::proof]
    fn racy_increment_threads() {
        let c = Arc::new(AtomicU32::new(0));
        let c2 = Arc::clone(&c);
        let t = std::thread::spawn(move || {
            let v = c2.load(Ordering::SeqCst);
            c2.store(v + 1, Ordering::SeqCst);
        });
        let v = c.load(Ordering::SeqCst);
        c.store(v + 1, Ordering::SeqCst);
        t.join().unwrap();
        assert_eq!(c.load(Ordering::SeqCst), 2);
    }

    #[kani::proof]
    #[kani::unwind(4)]
    fn lockable_blocking_sequential() {
        let map = LockableHashMap::<u8, u8>::new();
        let k: u8 = kani::any();
        {
            let mut g = map.blocking_lock(k, SyncLimit::no_limit()).unwrap();
            g.insert(1);
        }
        {
            let _g = map
                .blocking_lock(k.wrapping_add(1), SyncLimit::no_limit())
                .unwrap();
        }
        assert_eq!(map.num_entries_or_locked(), 1);
    }

    #[kani::proof]
    #[kani::unwind(4)]
    fn lockable_async_sequential() {
        let map = LockableHashMap::<u8, u8>::new();
        kani::block_on(async {
            let g = map.async_lock(1, AsyncLimit::no_limit()).await.unwrap();
            drop(g);
        });
        assert_eq!(map.num_entries_or_locked(), 0);
    }
}
