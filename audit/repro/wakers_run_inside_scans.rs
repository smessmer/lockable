//! The TODO in invariant 3, with the public API only and without any instrumentation in the crate.
//!
//! One thread calls a function that scans the cache again and again, and does nothing else:
//! - [LockableLruCache::lock_entries_unlocked_for_at_least], which holds the lock on the map (`entries`) from its
//!   first to its last instruction that can unlock an entry, or
//! - [LockableLruCache::try_lock] with a limit, for a key that nobody else uses, while no entry has a value. It
//!   unlocks entries only in its scan for entries to evict, which holds `entries` too.
//!
//! So if a waker runs on that thread inside such a call, it runs while the thread holds `entries`.
//! Tasks on other threads lock one key again and again with `async_lock_owned`.
//!
//! Run each test on its own, e.g.
//!   cargo test --release --test wakers_run_inside_scans tokio_wakers_run_inside_lock_entries_unlocked_for_at_least -- --exact --nocapture

#![cfg(feature = "lru")]

use lockable::{AsyncLimit, InfallibleUnwrap, LockableLruCache, SyncLimit};
use std::cell::Cell;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Wake, Waker};
use std::time::{Duration, Instant};

type Cache = LockableLruCache<i64, String>;

const KEY: i64 = 1;
const OTHER_KEY: i64 = 2;

thread_local! {
    static THIS_THREAD_IS_INSIDE_A_SCAN: Cell<bool> = const { Cell::new(false) };
}

#[derive(Default)]
struct Counters {
    scans: AtomicUsize,
    locks: AtomicUsize,
    wakes: AtomicUsize,
    wakes_inside_a_scan: AtomicUsize,
}

impl Counters {
    fn count_wake(&self) {
        self.wakes.fetch_add(1, Ordering::Relaxed);
        if THIS_THREAD_IS_INSIDE_A_SCAN.with(Cell::get) {
            self.wakes_inside_a_scan.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn numbers(&self, start: Instant) -> Numbers {
        Numbers {
            seconds: start.elapsed().as_secs_f64(),
            scans: self.scans.load(Ordering::Relaxed),
            locks: self.locks.load(Ordering::Relaxed),
            wakes: self.wakes.load(Ordering::Relaxed),
            wakes_inside_a_scan: self.wakes_inside_a_scan.load(Ordering::Relaxed),
        }
    }
}

#[derive(Debug)]
#[allow(dead_code)]
struct Numbers {
    seconds: f64,
    scans: usize,
    locks: usize,
    wakes: usize,
    wakes_inside_a_scan: usize,
}

/// Stands in front of the waker of an executor: counts, then calls the waker of the executor on the same thread.
struct SpyWaker {
    inner: Waker,
    counters: Arc<Counters>,
}

impl Wake for SpyWaker {
    fn wake(self: Arc<Self>) {
        self.counters.count_wake();
        self.inner.wake_by_ref();
    }
}

/// Polls `future` with a [SpyWaker] in front of the waker of its executor
struct WithSpyWaker<F> {
    future: Pin<Box<F>>,
    counters: Arc<Counters>,
}

impl<F: Future> Future for WithSpyWaker<F> {
    type Output = F::Output;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<F::Output> {
        let this = self.get_mut();
        let waker = Waker::from(Arc::new(SpyWaker {
            inner: cx.waker().clone(),
            counters: Arc::clone(&this.counters),
        }));
        this.future.as_mut().poll(&mut Context::from_waker(&waker))
    }
}

/// Returns `Pending` once, after it woke its task
async fn yield_now() {
    let mut yielded = false;
    std::future::poll_fn(|cx| {
        if yielded {
            Poll::Ready(())
        } else {
            yielded = true;
            cx.waker().wake_by_ref();
            Poll::Pending
        }
    })
    .await
}

/// What the tasks do: lock [KEY], unlock it, yield.
async fn lock_again_and_again(cache: Arc<Cache>, stop: Arc<AtomicBool>, counters: Arc<Counters>) {
    while !stop.load(Ordering::Relaxed) {
        let guard = WithSpyWaker {
            future: Box::pin(cache.async_lock_owned(KEY, AsyncLimit::no_limit())),
            counters: Arc::clone(&counters),
        }
        .await
        .infallible_unwrap();
        std::mem::drop(guard);
        counters.locks.fetch_add(1, Ordering::Relaxed);
        yield_now().await;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Scan {
    /// The entry of [KEY] has a value and is in use all the time
    UnlockedEntries,
    /// The entry of [KEY] has no value, it exists while tasks have it locked or are about to lock it
    Eviction,
    None,
}

fn scan_until_stopped(cache: &Cache, scan: Scan, stop: &AtomicBool, counters: &Counters) {
    while !stop.load(Ordering::Relaxed) {
        match scan {
            Scan::UnlockedEntries => {
                THIS_THREAD_IS_INSIDE_A_SCAN.set(true);
                let guards = cache.lock_entries_unlocked_for_at_least(Duration::from_secs(3600));
                THIS_THREAD_IS_INSIDE_A_SCAN.set(false);
                assert_eq!(0, guards.count());
            }
            Scan::Eviction => {
                THIS_THREAD_IS_INSIDE_A_SCAN.set(true);
                let guard = cache
                    .try_lock(
                        OTHER_KEY,
                        SyncLimit::SoftLimit {
                            max_entries: 1.try_into().unwrap(),
                            on_evict: |entries: Vec<_>| -> Result<(), !> {
                                panic!("No entry has a value, but got {} entries", entries.len())
                            },
                        },
                    )
                    .infallible_unwrap();
                THIS_THREAD_IS_INSIDE_A_SCAN.set(false);
                std::mem::drop(guard);
            }
            Scan::None => std::thread::yield_now(),
        }
        counters.scans.fetch_add(1, Ordering::Relaxed);
    }
}

fn new_cache(scan: Scan) -> Arc<Cache> {
    let cache = Arc::new(Cache::new());
    if scan == Scan::UnlockedEntries {
        cache
            .blocking_lock(KEY, SyncLimit::no_limit())
            .infallible_unwrap()
            .insert(String::from("Value"));
    }
    cache
}

// ---------------------------------------------------------------------------------------------------------------
// tokio
// ---------------------------------------------------------------------------------------------------------------

/// 4 tasks on a multi-thread tokio runtime with 2 workers, and a thread that scans, for 4 seconds
fn tokio_tasks_and_a_scanning_thread(scan: Scan) -> Numbers {
    let cache = new_cache(scan);
    let stop = Arc::new(AtomicBool::new(false));
    let counters = Arc::new(Counters::default());
    let start = Instant::now();
    let scanner = std::thread::spawn({
        let (cache, stop, counters) =
            (Arc::clone(&cache), Arc::clone(&stop), Arc::clone(&counters));
        move || scan_until_stopped(&cache, scan, &stop, &counters)
    });
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .build()
        .unwrap();
    let tasks: Vec<_> = (0..4)
        .map(|_| {
            runtime.spawn(lock_again_and_again(
                Arc::clone(&cache),
                Arc::clone(&stop),
                Arc::clone(&counters),
            ))
        })
        .collect();
    std::thread::sleep(Duration::from_secs(4));
    stop.store(true, Ordering::Relaxed);
    scanner.join().unwrap();
    runtime.block_on(async {
        for task in tasks {
            task.await.unwrap();
        }
    });
    let numbers = counters.numbers(start);
    println!("tokio, scan {scan:?}: {numbers:?}");
    numbers
}

#[test]
fn tokio_wakers_run_inside_lock_entries_unlocked_for_at_least() {
    let numbers = tokio_tasks_and_a_scanning_thread(Scan::UnlockedEntries);
    assert_eq!(
        0, numbers.wakes_inside_a_scan,
        "The scans called wakers of tokio tasks while they held the lock on the map: {numbers:?}"
    );
}

#[test]
fn tokio_wakers_run_inside_a_locking_call_with_a_limit() {
    let numbers = tokio_tasks_and_a_scanning_thread(Scan::Eviction);
    assert_eq!(
        0, numbers.wakes_inside_a_scan,
        "The scans called wakers of tokio tasks while they held the lock on the map: {numbers:?}"
    );
}

#[test]
fn tokio_wakers_do_not_run_inside_a_scan_that_does_nothing() {
    let numbers = tokio_tasks_and_a_scanning_thread(Scan::None);
    assert_eq!(0, numbers.wakes_inside_a_scan, "{numbers:?}");
}

// ---------------------------------------------------------------------------------------------------------------
// An executor that polls a task on the thread that wakes it
// ---------------------------------------------------------------------------------------------------------------

const IDLE: usize = 0;
const POLLING: usize = 1;
const POLLING_AND_WOKEN: usize = 2;
const DONE: usize = 3;

/// A task of an executor that polls a task right away on the thread that wakes it. If the task is being polled
/// at that moment, whoever polls it does it once more, so no wake-up gets lost.
struct InlineTask {
    future: Mutex<Option<Pin<Box<dyn Future<Output = ()> + Send>>>>,
    state: AtomicUsize,
}

impl InlineTask {
    fn run(self: &Arc<Self>) {
        loop {
            match self
                .state
                .compare_exchange(IDLE, POLLING, Ordering::SeqCst, Ordering::SeqCst)
            {
                Ok(_) => break,
                Err(POLLING) => {
                    let woken = self.state.compare_exchange(
                        POLLING,
                        POLLING_AND_WOKEN,
                        Ordering::SeqCst,
                        Ordering::SeqCst,
                    );
                    if woken.is_ok() {
                        return;
                    }
                }
                Err(_) => return,
            }
        }
        let waker = Waker::from(Arc::clone(self));
        loop {
            // Only the thread that set the state to POLLING gets here
            let mut future = self.future.lock().unwrap();
            let is_ready = future
                .as_mut()
                .expect("The task isn't done")
                .as_mut()
                .poll(&mut Context::from_waker(&waker))
                .is_ready();
            if is_ready {
                *future = None;
                self.state.store(DONE, Ordering::SeqCst);
                return;
            }
            std::mem::drop(future);
            if self
                .state
                .compare_exchange(POLLING, IDLE, Ordering::SeqCst, Ordering::SeqCst)
                .is_ok()
            {
                return;
            }
            // It was woken while we polled it
            self.state.store(POLLING, Ordering::SeqCst);
        }
    }
}

impl Wake for InlineTask {
    fn wake(self: Arc<Self>) {
        self.run();
    }
}

#[derive(Debug)]
#[allow(dead_code)]
enum Outcome {
    RanFine(Numbers),
    /// Neither the scans nor the tasks made any progress for 5 seconds. The numbers are from the start of that time.
    Hangs(Numbers),
}

/// Two threads that start one task each on the inline executor, and a thread that scans, for up to 20 seconds.
/// If they hang, they are left behind.
fn inline_tasks_and_a_scanning_thread(scan: Scan, duration: Duration) -> Outcome {
    let cache = new_cache(scan);
    let stop = Arc::new(AtomicBool::new(false));
    let counters = Arc::new(Counters::default());
    let start = Instant::now();
    let mut threads = vec![std::thread::spawn({
        let (cache, stop, counters) =
            (Arc::clone(&cache), Arc::clone(&stop), Arc::clone(&counters));
        move || scan_until_stopped(&cache, scan, &stop, &counters)
    })];
    for _ in 0..2 {
        let (cache, stop, counters) =
            (Arc::clone(&cache), Arc::clone(&stop), Arc::clone(&counters));
        threads.push(std::thread::spawn(move || {
            let task = Arc::new(InlineTask {
                future: Mutex::new(Some(Box::pin(lock_again_and_again(cache, stop, counters)))),
                state: AtomicUsize::new(IDLE),
            });
            task.run();
            while task.state.load(Ordering::SeqCst) != DONE {
                std::thread::sleep(Duration::from_millis(1));
            }
        }));
    }

    let progress = || {
        (
            counters.scans.load(Ordering::Relaxed),
            counters.locks.load(Ordering::Relaxed),
        )
    };
    let mut last_progress = progress();
    let mut last_progress_at = Instant::now();
    let mut numbers_at_last_progress = counters.numbers(start);
    while start.elapsed() < duration {
        std::thread::sleep(Duration::from_millis(1));
        if progress() != last_progress {
            last_progress = progress();
            last_progress_at = Instant::now();
            numbers_at_last_progress = counters.numbers(start);
        } else if last_progress_at.elapsed() > Duration::from_secs(5) {
            return Outcome::Hangs(numbers_at_last_progress);
        }
    }
    stop.store(true, Ordering::Relaxed);
    for thread in threads {
        thread.join().unwrap();
    }
    Outcome::RanFine(counters.numbers(start))
}

#[test]
fn inline_executor_and_lock_entries_unlocked_for_at_least() {
    let outcome =
        inline_tasks_and_a_scanning_thread(Scan::UnlockedEntries, Duration::from_secs(20));
    println!("inline executor, scan UnlockedEntries: {outcome:?}");
    assert!(matches!(outcome, Outcome::RanFine(_)), "{outcome:?}");
}

#[test]
fn inline_executor_and_a_locking_call_with_a_limit() {
    let outcome = inline_tasks_and_a_scanning_thread(Scan::Eviction, Duration::from_secs(20));
    println!("inline executor, scan Eviction: {outcome:?}");
    assert!(matches!(outcome, Outcome::RanFine(_)), "{outcome:?}");
}

/// The control: the inline executor runs fine if nothing scans
#[test]
fn inline_executor_and_a_scan_that_does_nothing() {
    let outcome = inline_tasks_and_a_scanning_thread(Scan::None, Duration::from_secs(8));
    println!("inline executor, scan None: {outcome:?}");
    assert!(matches!(outcome, Outcome::RanFine(_)), "{outcome:?}");
}
