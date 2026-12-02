use std::ops::{Deref, DerefMut};
use std::sync::Arc;
use tokio::sync::{Mutex, OwnedMutexGuard};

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
}

#[cfg(test)]
thread_local! {
    static NUM_REPLICAS_MADE_ON_THIS_THREAD: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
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

    #[inline]
    pub fn try_lock_owned(self) -> Result<ReplicaOwnedMutexGuard<T>, Self> {
        // This `Arc::clone` isn't a [ReplicaArc] of its own, see the exception in invariant 2A in [LockableMapImpl].
        // If we don't get the lock, it gets dropped right here and the caller gets `self` back and is still responsible for it.
        // If we get the lock, the clone becomes the [ReplicaOwnedMutexGuard] and `self` isn't needed anymore.
        let locked = Arc::clone(&self.inner).try_lock_owned();
        match locked {
            Ok(inner) => Ok(ReplicaOwnedMutexGuard { inner }),
            Err(_) => Err(self),
        }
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
