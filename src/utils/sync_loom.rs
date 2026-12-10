//! What [crate::utils::sync] is with `--cfg lockable_loom`: the synchronization primitives of the map for the model
//! tests in `tests/loom.rs`. See [crate::utils::sync] for what that means for the rest of the crate.
//!
//! # What loom sees
//!
//! loom runs the threads of a test on one OS thread and switches between them only inside operations on its own
//! types. [std::sync::Arc] and [tokio::sync::Mutex] aren't loom types (tokio only uses loom in its own tests, and
//! it is built here exactly as in a normal build, see [crate::utils::sync] about the name of the flag), so
//! each operation on them runs as one step that no other thread can get into. That is how these operations behave:
//! each of them takes effect at one point in time. What loom has to be told is that it may switch threads between
//! two of them, and which of them touch the same thing, because it only tries another order for operations that do.
//!
//! So every [Arc] and every [Mutex] has a [Probe], a loom atomic that stands for the state loom can't see: the
//! reference count of the [Arc], or the lock and the queue of waiting lock requests of the [Mutex]. Right before
//! an operation on the real object, the wrapper reads the [Probe] if the operation only looks at that state
//! ([Arc::strong_count], [Weak::strong_count]) and writes it otherwise. That access is the scheduling point, and
//! loom's partial order reduction then explores both orders of two operations exactly if they are on the same
//! [Probe] and at least one of them writes.
//!
//! An operation that is two steps in reality is two steps here: dropping an [OwnedMutexGuard] unlocks the mutex
//! and then gives up its reference, and so does a lock request that gets dropped while it waits.
//!
//! The mutex around the map is a [loom::sync::Mutex], and blocking on an entry ([Arc::blocking_lock_owned]) is
//! [block_on] instead of tokio's, which would park the OS thread that all the threads of the model run on.
//!
//! # What loom doesn't see
//!
//! - The inside of an operation of [std::sync::Arc], [tokio::sync::Mutex] or
//!   [futures::stream::FuturesUnordered]. They are taken to work as documented.
//! - Poisoning. A [loom::sync::Mutex] doesn't get poisoned.
//! - Unwinding. While a thread is panicking, the wrappers don't tell loom anything anymore and [StdMutex::lock]
//!   fails, see [unwinding]. A model that panics is a model that has failed, and this keeps a second panic from
//!   loom from aborting the process before the first one is reported.
//!
//! # What the wrappers check
//!
//! Invariant 3 of [crate::lockable_map_impl::LockableMapImpl]: the waker of a waiting lock request must not be
//! called by a thread that holds the mutex around the map. Each waker that goes to tokio is wrapped into a
//! [MonitoredWaker], which counts the calls that break this, for [support::wakers_called_under_map_mutex].

use std::cell::{Cell, RefCell};
use std::fmt::Write as _;
use std::future::Future;
use std::ops::{Deref, DerefMut};
use std::pin::Pin;
use std::task::{Context, Poll, Wake, Waker};

use loom::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use tokio::sync::TryLockError;

thread_local! {
    // These are real thread-locals, not loom's. loom runs all the threads of a model on the OS thread of the test,
    // so each test has its own, and all the threads of its model share them.

    /// Greater than zero while the current thread runs code that isn't part of the model, see `not_part_of_the_model`
    static NOT_PART_OF_THE_MODEL: Cell<usize> = const { Cell::new(0) };
    /// See [support::wakers_called_under_map_mutex]
    static WAKERS_CALLED_UNDER_MAP_MUTEX: Cell<usize> = const { Cell::new(0) };
    /// The number that the next [Probe] gets, which only serves to tell them apart in the trace
    static NEXT_PROBE_ID: Cell<usize> = const { Cell::new(0) };
    /// See [support::set_trace]. `None` if the trace is off.
    static TRACE: RefCell<Option<Vec<Event>>> = const { RefCell::new(None) };
}

loom::thread_local! {
    /// How many [StdMutexGuard]s the current thread of the model has. The map has one [StdMutex], so this is 1 while
    /// the thread holds the mutex around a map and 0 otherwise.
    static MAP_MUTEXES_HELD: Cell<usize> = Cell::new(0);
}

/// One line of the trace, see [support::set_trace]
struct Event {
    thread: loom::thread::ThreadId,
    /// The kind of object and its number, e.g. `("refcount", 2)`
    object: (&'static str, usize),
    action: &'static str,
}

fn record(object: (&'static str, usize), action: &'static str) {
    TRACE.with(|trace| {
        if let Some(trace) = trace.borrow_mut().as_mut() {
            trace.push(Event {
                thread: loom::thread::current().id(),
                object,
                action,
            });
        }
    });
}

/// Whether the current thread is unwinding from a panic.
///
/// After a panic, the model has failed and all that is left to do is to report it. loom itself panics when it finds
/// a deadlock, and it would do so again at the next scheduling point, i.e. in a destructor that runs while the
/// first panic unwinds, which aborts the process. So the wrappers keep away from loom then.
fn unwinding() -> bool {
    std::thread::panicking()
}

/// Whether the wrappers tell loom about the operations of the current thread at the moment.
/// They don't inside `not_part_of_the_model` and while the thread is [unwinding].
fn scheduling_enabled() -> bool {
    NOT_PART_OF_THE_MODEL.get() == 0 && !unwinding()
}

/// Until the returned object gets dropped, the wrappers don't tell loom about the operations of the current thread,
/// so loom doesn't switch threads in them and they don't count as steps of the model.
///
/// This is for the invariant check that the map runs each time it locks or unlocks its mutex (with the
/// `slow_assertions` feature). The check isn't part of the algorithm. It looks at the map at that one moment, which
/// is what the model needs to be checked at, and the only entries it does more to than reading their reference
/// count are entries that no other thread has a reference to.
///
/// The code that runs in the meantime must not block or use loom types itself.
#[cfg(any(test, feature = "slow_assertions"))]
pub fn not_part_of_the_model() -> impl Drop {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            NOT_PART_OF_THE_MODEL.set(NOT_PART_OF_THE_MODEL.get() - 1);
        }
    }
    NOT_PART_OF_THE_MODEL.set(NOT_PART_OF_THE_MODEL.get() + 1);
    Reset
}

/// Stands for state that loom can't see, see the documentation of this module.
struct Probe {
    // `None` if this was made while the wrappers keep away from loom, see [unwinding]
    state: Option<AtomicUsize>,
    kind: &'static str,
    id: usize,
}

impl Probe {
    fn new(kind: &'static str) -> Self {
        let state = if unwinding() {
            None
        } else {
            let state = AtomicUsize::new(0);
            if scheduling_enabled() {
                // loom doesn't take the initial value of an atomic for a `SeqCst` store. A thread that reads the
                // atomic later could get that value or the one of a write that it hasn't synchronized with, and
                // loom would run the model once for each of them, although nobody looks at the value. With this
                // store, and with [Self::write] being a read-modify-write, there is always exactly one value that
                // an access can see.
                state.store(1, SeqCst);
            }
            Some(state)
        };
        let id = NEXT_PROBE_ID.get();
        NEXT_PROBE_ID.set(id + 1);
        Self { state, kind, id }
    }

    /// A scheduling point before an operation that only reads the state this stands for
    fn read(&self, action: &'static str) {
        if let Some(state) = &self.state
            && scheduling_enabled()
        {
            state.load(SeqCst);
            record((self.kind, self.id), action);
        }
    }

    /// A scheduling point before an operation that changes the state this stands for, or might
    fn write(&self, action: &'static str) {
        if let Some(state) = &self.state
            && scheduling_enabled()
        {
            state.fetch_add(1, SeqCst);
            record((self.kind, self.id), action);
        }
    }
}

/// [std::sync::Arc] with a scheduling point before each operation on its strong reference count.
///
/// It only has the operations that [crate::utils::primary_arc] uses.
pub struct Arc<T> {
    // Declared before `inner`, so that it gets dropped first: the scheduling point comes before the reference count
    // goes down. This isn't a [Drop] implementation of [Arc] itself so that [Arc::into_inner] and the lock
    // functions can take an [Arc] apart.
    refcount: DropPoint,
    inner: std::sync::Arc<T>,
}

/// The [Probe] for the reference count of an allocation, in an [Arc] of that allocation.
/// Dropping it is the scheduling point for dropping that [Arc].
struct DropPoint(std::sync::Arc<Probe>);

impl Drop for DropPoint {
    fn drop(&mut self) {
        self.0.write("drop Arc");
    }
}

impl<T> Arc<T> {
    pub fn new(value: T) -> Self {
        Self {
            refcount: DropPoint(std::sync::Arc::new(Probe::new("refcount"))),
            inner: std::sync::Arc::new(value),
        }
    }

    pub fn strong_count(this: &Self) -> usize {
        this.refcount.0.read("strong_count");
        std::sync::Arc::strong_count(&this.inner)
    }

    pub fn into_inner(this: Self) -> Option<T> {
        let Self { refcount, inner } = this;
        std::mem::drop(refcount);
        std::sync::Arc::into_inner(inner)
    }

    pub fn as_ptr(this: &Self) -> *const T {
        std::sync::Arc::as_ptr(&this.inner)
    }

    pub fn downgrade(this: &Self) -> Weak<T> {
        // Not a scheduling point. This changes the weak reference count, which nothing looks at.
        Weak {
            refcount: std::sync::Arc::clone(&this.refcount.0),
            inner: std::sync::Arc::downgrade(&this.inner),
        }
    }
}

impl<T> Clone for Arc<T> {
    fn clone(&self) -> Self {
        self.refcount.0.write("clone Arc");
        Self {
            refcount: DropPoint(std::sync::Arc::clone(&self.refcount.0)),
            inner: std::sync::Arc::clone(&self.inner),
        }
    }
}

impl<T> Deref for Arc<T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.inner
    }
}

/// [std::sync::Weak] with a scheduling point before it reads the strong reference count.
pub struct Weak<T> {
    refcount: std::sync::Arc<Probe>,
    inner: std::sync::Weak<T>,
}

impl<T> Weak<T> {
    pub fn strong_count(&self) -> usize {
        self.refcount.read("Weak::strong_count");
        self.inner.strong_count()
    }

    pub fn as_ptr(&self) -> *const T {
        self.inner.as_ptr()
    }
}

/// [tokio::sync::Mutex] with a scheduling point before each operation on it.
///
/// The real mutex has an [std::sync::Arc] of its own, because [tokio::sync::Mutex::lock_owned] needs one and
/// can't take the [Arc] of this module. Nothing looks at the reference count of that inner one. The reference
/// count that the map looks at is the one of the [Arc] around this [Mutex], and the lock functions keep the
/// clone they are called on for as long as tokio keeps its clone: while the lock request waits and while the guard
/// exists.
///
/// It only has the operations that the crate uses.
pub struct Mutex<T> {
    tokio: std::sync::Arc<tokio::sync::Mutex<T>>,
    /// Stands for the lock and the queue of the lock requests that wait for it
    lock: Probe,
}

impl<T> Mutex<T> {
    pub fn new(value: T) -> Self {
        Self {
            tokio: std::sync::Arc::new(tokio::sync::Mutex::new(value)),
            lock: Probe::new("lock"),
        }
    }

    pub fn try_lock(&self) -> Result<MutexGuard<'_, T>, TryLockError> {
        self.lock.write("try_lock");
        let guard = self.tokio.try_lock()?;
        Ok(MutexGuard {
            guard: Some(guard),
            lock: &self.lock,
        })
    }

    pub fn into_inner(self) -> T {
        std::sync::Arc::into_inner(self.tokio)
            .expect("A guard or a lock request for this mutex still exists")
            .into_inner()
    }
}

/// [tokio::sync::MutexGuard] with a scheduling point before it unlocks the mutex.
pub struct MutexGuard<'a, T> {
    // Always `Some` until this gets dropped
    guard: Option<tokio::sync::MutexGuard<'a, T>>,
    lock: &'a Probe,
}

impl<T> Deref for MutexGuard<'_, T> {
    type Target = T;

    fn deref(&self) -> &T {
        self.guard.as_ref().expect("Only `None` in drop")
    }
}

impl<T> Drop for MutexGuard<'_, T> {
    fn drop(&mut self) {
        self.lock.write("unlock");
        // If a lock request waits for the mutex, tokio hands it the lock and calls its waker in here
        std::mem::drop(self.guard.take());
    }
}

/// [tokio::sync::OwnedMutexGuard] with a scheduling point before it unlocks the mutex, and another one before it
/// gives up its reference to the mutex after that.
pub struct OwnedMutexGuard<T> {
    // Always `Some` until this gets dropped
    guard: Option<tokio::sync::OwnedMutexGuard<T>>,
    // The [Arc] that the lock function was called on. It gets dropped after [Self::drop] has unlocked the mutex.
    mutex: Arc<Mutex<T>>,
}

impl<T> Deref for OwnedMutexGuard<T> {
    type Target = T;

    fn deref(&self) -> &T {
        self.guard.as_ref().expect("Only `None` in drop")
    }
}

impl<T> DerefMut for OwnedMutexGuard<T> {
    fn deref_mut(&mut self) -> &mut T {
        self.guard.as_mut().expect("Only `None` in drop")
    }
}

impl<T> Drop for OwnedMutexGuard<T> {
    fn drop(&mut self) {
        self.mutex.lock.write("unlock");
        // If a lock request waits for the mutex, tokio hands it the lock and calls its waker in here
        std::mem::drop(self.guard.take());
    }
}

impl<T> Arc<Mutex<T>> {
    /// [tokio::sync::Mutex::lock_owned]
    pub async fn lock_owned(self) -> OwnedMutexGuard<T> {
        let tokio_lock = std::pin::pin!(std::sync::Arc::clone(&self.tokio).lock_owned());
        let guard = LockRequest {
            tokio_lock,
            lock: &self.lock,
            waiting: false,
        }
        .await;
        // If this future gets dropped while it waits, the [LockRequest] goes first, with its scheduling point,
        // then tokio's future, which takes the request out of the queue, and then `self`, with the scheduling
        // point of an [Arc] that gets dropped. tokio does these two things in the same order.
        OwnedMutexGuard {
            guard: Some(guard),
            mutex: self,
        }
    }

    /// [tokio::sync::Mutex::blocking_lock_owned], which is tokio's `block_on` around
    /// [tokio::sync::Mutex::lock_owned]. That one parks the OS thread, this one blocks the thread of the model.
    pub fn blocking_lock_owned(self) -> OwnedMutexGuard<T> {
        block_on(self.lock_owned())
    }

    /// [tokio::sync::Mutex::try_lock_owned]
    pub fn try_lock_owned(self) -> Result<OwnedMutexGuard<T>, TryLockError> {
        self.lock.write("try_lock_owned");
        // If this fails, `self` gets dropped, with the scheduling point of an [Arc] that gets dropped
        let guard = std::sync::Arc::clone(&self.tokio).try_lock_owned()?;
        Ok(OwnedMutexGuard {
            guard: Some(guard),
            mutex: self,
        })
    }
}

/// The future of [tokio::sync::Mutex::lock_owned] with a scheduling point before each time it gets polled and
/// before it gets dropped while it waits.
struct LockRequest<'a, F> {
    tokio_lock: Pin<&'a mut F>,
    lock: &'a Probe,
    /// Whether tokio's future is in the queue of the mutex, or was handed the lock there and doesn't know it yet
    waiting: bool,
}

impl<F: Future> Future for LockRequest<'_, F> {
    type Output = F::Output;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        this.lock.write("poll lock request");
        let waker = MonitoredWaker::wrap(cx.waker());
        let result = this
            .tokio_lock
            .as_mut()
            .poll(&mut Context::from_waker(&waker));
        this.waiting = result.is_pending();
        result
    }
}

impl<F> Drop for LockRequest<'_, F> {
    fn drop(&mut self) {
        if self.waiting {
            // tokio's future gets dropped right after this. It leaves the queue, and if it was handed the lock
            // already, it hands the lock on and calls the waker of the next lock request.
            self.lock.write("drop waiting lock request");
        }
    }
}

/// The waker that tokio gets for a lock request, around the waker the request was polled with.
///
/// Its clones are clones of an [std::sync::Arc], which matters because tokio clones the waker while it holds its
/// internal lock on the queue of the mutex. The waker of `loom::future::block_on` is a [loom::sync::Arc], whose
/// clone is a scheduling point. If loom switched threads there, the next thread that needs the queue would block
/// the OS thread for good.
///
/// And it checks invariant 3 when it is called, see the documentation of this module.
struct MonitoredWaker {
    // Always `Some` until this gets dropped
    waker: Option<Waker>,
}

impl MonitoredWaker {
    fn wrap(waker: &Waker) -> Waker {
        Waker::from(std::sync::Arc::new(Self {
            waker: Some(waker.clone()),
        }))
    }
}

impl Wake for MonitoredWaker {
    fn wake(self: std::sync::Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &std::sync::Arc<Self>) {
        if !scheduling_enabled() {
            // Unwinding from a panic, see [unwinding]. The waker could be a scheduling point too.
            return;
        }
        if MAP_MUTEXES_HELD.with(Cell::get) > 0 {
            WAKERS_CALLED_UNDER_MAP_MUTEX.set(WAKERS_CALLED_UNDER_MAP_MUTEX.get() + 1);
            record(("waker", 0), "CALLED WHILE THIS THREAD HOLDS THE MAP MUTEX");
        } else {
            record(("waker", 0), "called");
        }
        self.waker
            .as_ref()
            .expect("Only `None` in drop")
            .wake_by_ref();
    }
}

impl Drop for MonitoredWaker {
    fn drop(&mut self) {
        if !scheduling_enabled() {
            // Unwinding from a panic, see [unwinding]. Dropping the waker could be a scheduling point too.
            std::mem::forget(self.waker.take());
        }
    }
}

/// [std::sync::Mutex] for the mutex around the map, as a [loom::sync::Mutex].
///
/// It only has the operations that [crate::lockable_map_impl::LockableMapImpl] uses.
pub struct StdMutex<T> {
    inner: loom::sync::Mutex<T>,
    id: usize,
}

/// What [StdMutex::lock] fails with while the thread is unwinding from a panic, see [unwinding].
/// That is the only case. loom doesn't poison its mutexes.
#[derive(Debug)]
pub struct Poisoned;

impl<T> StdMutex<T> {
    pub fn new(value: T) -> Self {
        let id = NEXT_PROBE_ID.get();
        NEXT_PROBE_ID.set(id + 1);
        Self {
            inner: loom::sync::Mutex::new(value),
            id,
        }
    }

    pub fn lock(&self) -> Result<StdMutexGuard<'_, T>, Poisoned> {
        if unwinding() {
            return Err(Poisoned);
        }
        let inner = self.inner.lock().expect("loom doesn't poison its mutexes");
        MAP_MUTEXES_HELD.with(|held| held.set(held.get() + 1));
        record(("map mutex", self.id), "locked");
        Ok(StdMutexGuard { inner, id: self.id })
    }

    pub fn into_inner(self) -> Result<T, Poisoned> {
        Ok(self
            .inner
            .into_inner()
            .expect("loom doesn't poison its mutexes"))
    }
}

/// [std::sync::MutexGuard] for [StdMutex]
pub struct StdMutexGuard<'a, T> {
    inner: loom::sync::MutexGuard<'a, T>,
    id: usize,
}

impl<T> Deref for StdMutexGuard<'_, T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.inner
    }
}

impl<T> DerefMut for StdMutexGuard<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.inner
    }
}

impl<T> Drop for StdMutexGuard<'_, T> {
    fn drop(&mut self) {
        // Not while a panic unwinds, see [unwinding]. After loom has found a deadlock, it doesn't have a current
        // thread anymore, and looking at a thread-local of that thread would panic again.
        if !unwinding() {
            MAP_MUTEXES_HELD.with(|held| held.set(held.get() - 1));
            if scheduling_enabled() {
                record(("map mutex", self.id), "unlock");
            }
        }
        // `inner` gets dropped after this, which unlocks the mutex. That isn't a scheduling point of its own, and
        // loom can do it after a deadlock.
    }
}

/// Runs a future to completion on the current thread of the model, like `loom::future::block_on`.
///
/// The waker of that one is a [loom::sync::Arc], so cloning and dropping it are scheduling points. This one is a
/// [std::sync::Arc], which keeps the model smaller and, more importantly, doesn't run into loom when a future
/// that holds a clone of the waker gets dropped while a panic unwinds (the wrappers keep away from loom then,
/// see `unwinding` in this file).
pub fn block_on<F: Future>(future: F) -> F::Output {
    struct Unpark(loom::sync::Notify);

    impl Wake for Unpark {
        fn wake(self: std::sync::Arc<Self>) {
            self.wake_by_ref();
        }

        fn wake_by_ref(self: &std::sync::Arc<Self>) {
            if scheduling_enabled() {
                self.0.notify();
            }
        }
    }

    let mut future = std::pin::pin!(future);
    let unpark = std::sync::Arc::new(Unpark(loom::sync::Notify::new()));
    let waker = Waker::from(std::sync::Arc::clone(&unpark));
    let mut cx = Context::from_waker(&waker);
    loop {
        if let Poll::Ready(output) = future.as_mut().poll(&mut cx) {
            return output;
        }
        // loom also tries a spurious wakeup here, once for each call of `block_on`. The future gets polled again then
        // although nobody has called its waker.
        unpark.0.wait();
    }
}

/// The clock of a [crate::LockableLruCache] in a model, in place of the real one: `LockableLruCache<K, V, LogicalTime>`.
///
/// It is one nanosecond later each time somebody reads it, so what a model does doesn't depend on how fast it runs.
/// Reading it is a scheduling point, and all the threads of a model read the same clock, so loom runs two threads
/// that read it in both orders. Two reads never give the same time.
#[cfg(feature = "lru")]
#[derive(Clone)]
pub struct LogicalTime {
    start: tokio::time::Instant,
    clock: std::sync::Arc<Clock>,
}

#[cfg(feature = "lru")]
struct Clock {
    probe: Probe,
    // How often the clock was read. A [std::sync::atomic] and not the [Probe] itself, which can't be read while
    // the wrappers keep away from loom, see [scheduling_enabled].
    reads: std::sync::atomic::AtomicU64,
}

#[cfg(feature = "lru")]
impl Default for LogicalTime {
    fn default() -> Self {
        Self {
            start: tokio::time::Instant::now(),
            clock: std::sync::Arc::new(Clock {
                probe: Probe::new("clock"),
                reads: std::sync::atomic::AtomicU64::new(0),
            }),
        }
    }
}

#[cfg(feature = "lru")]
impl crate::utils::time::TimeProvider for LogicalTime {
    fn now(&self) -> tokio::time::Instant {
        self.clock.probe.write("read");
        let reads = self
            .clock
            .reads
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.start + std::time::Duration::from_nanos(reads + 1)
    }
}

/// What the model tests in `tests/loom.rs` need from the crate besides its public API.
/// It is public as `lockable::loom_support`, with `--cfg lockable_loom` only.
pub mod support {
    use super::*;

    #[cfg(feature = "lru")]
    pub use super::LogicalTime;
    pub use super::block_on;

    /// Resets what the functions of this module report. A model calls this at the start of each of its runs.
    pub fn start_iteration() {
        WAKERS_CALLED_UNDER_MAP_MUTEX.set(0);
        NEXT_PROBE_ID.set(0);
        TRACE.with(|trace| {
            if let Some(trace) = trace.borrow_mut().as_mut() {
                trace.clear();
            }
        });
    }

    /// How often the waker of a waiting lock request was called by a thread that held the mutex around a map at
    /// that moment, since the last call of [start_iteration]. Invariant 3 of the map says that this doesn't happen.
    pub fn wakers_called_under_map_mutex() -> usize {
        WAKERS_CALLED_UNDER_MAP_MUTEX.get()
    }

    /// Whether the current thread of the model holds the mutex around a map
    pub fn current_thread_holds_map_mutex() -> bool {
        MAP_MUTEXES_HELD.with(Cell::get) > 0
    }

    /// Turns the trace on or off: the list of the operations of the current run of the model, in the order in which
    /// they ran. It is for looking at a failing run and slows the model down.
    pub fn set_trace(enabled: bool) {
        TRACE.with(|trace| {
            let mut trace = trace.borrow_mut();
            if enabled && trace.is_none() {
                *trace = Some(Vec::new());
            } else if !enabled {
                *trace = None;
            }
        });
    }

    /// Adds a line to the trace
    pub fn note(note: &'static str) {
        if scheduling_enabled() {
            record(("test", 0), note);
        }
    }

    /// The trace of the current run of the model so far, one operation per line, or `None` if the trace is off.
    pub fn trace() -> Option<String> {
        TRACE.with(|trace| {
            let trace = trace.try_borrow().ok()?;
            let trace = trace.as_ref()?;
            let mut result = String::new();
            for event in trace {
                let (kind, id) = event.object;
                let _ = writeln!(result, "{:?}  {kind} #{id}: {}", event.thread, event.action);
            }
            Some(result)
        })
    }
}
