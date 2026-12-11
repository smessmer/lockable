use std::ops::{Deref, DerefMut};

// [std::sync::Arc], [std::sync::Weak], [tokio::sync::Mutex] and [tokio::sync::OwnedMutexGuard],
// except in the loom model tests, see there
use crate::utils::sync::{Arc, Mutex, OwnedMutexGuard, Weak};

/// A [PrimaryArc] is an [Arc] that can only be cloned from the [PrimaryArc] instance. Each clone will be a [ReplicaArc] that cannot be cloned further.
pub struct PrimaryArc<T> {
    inner: Arc<T>,
}

impl<T> PrimaryArc<T> {
    /// Create a new [PrimaryArc] from a value.
    #[inline]
    pub fn new(value: T) -> Self {
        Self {
            inner: Arc::new(value),
        }
    }

    /// Clone the [PrimaryArc] into a [ReplicaArc].
    #[inline]
    pub fn clone(&self) -> ReplicaArc<T> {
        #[cfg(test)]
        NUM_REPLICAS_MADE_ON_THIS_THREAD.with(|num| num.set(num.get() + 1));
        ReplicaArc {
            inner: Arc::clone(&self.inner),
        }
    }

    #[inline]
    pub fn num_replicas(&self) -> usize {
        Arc::strong_count(&self.inner) - 1
    }

    #[inline]
    pub fn into_inner(this: Self) -> Option<T> {
        Arc::into_inner(this.inner)
    }

    /// The address of the value, which tells this [PrimaryArc] apart from all others that exist at the same time.
    #[inline]
    pub fn as_ptr(&self) -> *const T {
        Arc::as_ptr(&self.inner)
    }

    #[inline]
    pub fn downgrade(&self) -> WeakArc<T> {
        WeakArc {
            inner: Arc::downgrade(&self.inner),
        }
    }
}

/// A [Weak] made from a [PrimaryArc]. It can't be turned into a reference to the value. It only tells whether the
/// value still exists and which [PrimaryArc] it was made from.
pub struct WeakArc<T> {
    inner: Weak<T>,
}

impl<T> WeakArc<T> {
    /// The number of [Arc]s that the value has: 0 if it doesn't exist anymore, 1 if only the [PrimaryArc] has it,
    /// more if somebody else has a reference to it.
    #[inline]
    pub fn num_references(&self) -> usize {
        self.inner.strong_count()
    }

    /// Whether the value still exists
    #[inline]
    pub fn is_alive(&self) -> bool {
        self.num_references() > 0
    }

    /// Whether this was made from `arc`. The [WeakArc] keeps the allocation of its [PrimaryArc], so a [PrimaryArc]
    /// that was created later can't have the same address.
    #[inline]
    pub fn points_to(&self, arc: &PrimaryArc<T>) -> bool {
        std::ptr::eq(self.inner.as_ptr(), arc.as_ptr())
    }
}

impl<T> PrimaryArc<Mutex<T>> {
    /// Tells whether the mutex is locked at the moment, without making a [ReplicaArc] for it.
    ///
    /// It tries to lock the mutex through a plain reference, which doesn't need a clone of the [Arc]. If the mutex is
    /// locked, that is a single atomic load. If it isn't locked, this locks it and unlocks it again, and others can
    /// notice that: a `try_lock` of the mutex in that moment fails, and a task that started to wait for the mutex in
    /// that moment gets it when this unlocks it. That task's waker runs in this call, so under `entries` if the caller
    /// holds it.
    #[inline]
    pub fn is_locked(&self) -> bool {
        let is_locked = self.inner.try_lock().is_err();
        #[cfg(test)]
        if !is_locked {
            run_hook_after_is_locked_found_a_mutex_unlocked();
        }
        is_locked
    }
}

#[cfg(test)]
thread_local! {
    static NUM_REPLICAS_MADE_ON_THIS_THREAD: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static HOOK_AFTER_IS_LOCKED_FOUND_A_MUTEX_UNLOCKED: std::cell::RefCell<Option<Box<dyn FnOnce()>>> = const { std::cell::RefCell::new(None) };
}

/// The next time [PrimaryArc::is_locked] finds a mutex unlocked on the current thread, it calls `hook` right before it
/// returns. Tests use this to lock the mutex between that check and what the caller does next, which is where another
/// thread could lock it.
#[cfg(test)]
pub fn set_hook_after_is_locked_found_a_mutex_unlocked(hook: impl FnOnce() + 'static) {
    HOOK_AFTER_IS_LOCKED_FOUND_A_MUTEX_UNLOCKED
        .with(|cell| *cell.borrow_mut() = Some(Box::new(hook)));
}

#[cfg(test)]
fn run_hook_after_is_locked_found_a_mutex_unlocked() {
    let hook = HOOK_AFTER_IS_LOCKED_FOUND_A_MUTEX_UNLOCKED.with(|cell| cell.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

/// The number of [ReplicaArc]s that [PrimaryArc::clone] has made on the current thread so far.
///
/// Each of them costs an atomic increment and later an atomic decrement of the reference count of an entry.
/// Tests use this to find out for how many entries some code did that.
#[cfg(test)]
pub fn num_replicas_made_on_this_thread() -> usize {
    NUM_REPLICAS_MADE_ON_THIS_THREAD.with(|num| num.get())
}

/// A [ReplicaArc] is an [Arc] that cannot be cloned further.
pub struct ReplicaArc<T> {
    inner: Arc<T>,
}

impl<T> ReplicaArc<T> {
    #[inline]
    pub fn num_replicas(&self) -> usize {
        Arc::strong_count(&self.inner) - 1
    }
}

impl<T> Deref for ReplicaArc<T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl<T> ReplicaArc<Mutex<T>> {
    /// Lock the mutex and return a [ReplicaOwnedMutexGuard].
    ///
    /// This doesn't consume the [ReplicaArc]. The caller keeps it while waiting for the lock, so they
    /// are still the one responsible for it if waiting ends without getting the lock, i.e. if the
    /// returned future gets dropped.
    #[inline]
    pub async fn lock_owned(&self) -> ReplicaOwnedMutexGuard<T> {
        // This `Arc::clone` isn't a [ReplicaArc] of its own, see the exception in invariant 2A in [LockableMapImpl].
        // While we wait for the lock, `self` still exists next to it and is the one that is responsible for
        // the cleanup. And if we get the lock, the clone becomes the [ReplicaOwnedMutexGuard].
        ReplicaOwnedMutexGuard {
            inner: Arc::clone(&self.inner).lock_owned().await,
        }
    }

    /// Like [Self::lock_owned] but blocks the thread while waiting for the lock.
    /// The caller is still responsible for the [ReplicaArc] if this panics.
    #[inline]
    pub fn blocking_lock_owned(&self) -> ReplicaOwnedMutexGuard<T> {
        // This `Arc::clone` isn't a [ReplicaArc] of its own, see the exception in invariant 2A in [LockableMapImpl].
        // While we wait for the lock, `self` still exists next to it and is the one that is responsible for
        // the cleanup. And if we get the lock, the clone becomes the [ReplicaOwnedMutexGuard].
        ReplicaOwnedMutexGuard {
            inner: Arc::clone(&self.inner).blocking_lock_owned(),
        }
    }

    /// Lock the mutex if it isn't locked at the moment. Like [Self::lock_owned], this doesn't consume the [ReplicaArc].
    #[inline]
    pub fn try_lock_owned(&self) -> Option<ReplicaOwnedMutexGuard<T>> {
        // This `Arc::clone` isn't a [ReplicaArc] of its own, see the exception in invariant 2A in [LockableMapImpl].
        // If we don't get the lock, it gets dropped right here. If we get the lock, it becomes the [ReplicaOwnedMutexGuard].
        let inner = Arc::clone(&self.inner).try_lock_owned().ok()?;
        Some(ReplicaOwnedMutexGuard { inner })
    }
}

/// A [OwnedMutexGuard] that can only be created from a `PrimaryArc<Mutex>`.
/// It holds a clone of the original [PrimaryArc] but cannot be cloned further.
pub struct ReplicaOwnedMutexGuard<T> {
    inner: OwnedMutexGuard<T>,
}

impl<T> Deref for ReplicaOwnedMutexGuard<T> {
    type Target = OwnedMutexGuard<T>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl<T> DerefMut for ReplicaOwnedMutexGuard<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner
    }
}
