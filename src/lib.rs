//! The [lockable](https://crates.io/crates/lockable) library offers thread-safe
//! HashMap (see [LockableHashMap](crate::lockable_hash_map::LockableHashMap)),
//! LruCache (see [LockableLruCache])
//! and LockPool (see [LockPool](crate::lockpool::LockPool)) types. In all of these
//! data types, individual keys can be locked/unlocked, even if there is no entry
//! for this key in the map or cache.
//!
//! This can be very useful for synchronizing access to an underlying key-value
//! store or for building cache data structures on top of such a key-value store.
//!
//! ## LRU cache example
//! This example builds a simple LRU cache and locks some entries.
//! ```
//! # #[cfg(feature = "lru")] {
//! use lockable::{AsyncLimit, LockableLruCache};
//!
//! let lockable_cache = LockableLruCache::<i64, String>::new();
//! # tokio::runtime::Runtime::new().unwrap().block_on(async {
//!
//! // Insert an entry
//! lockable_cache.async_lock(4, AsyncLimit::no_limit())
//!     .await?
//!     .insert(String::from("Value"));
//!
//! // Hold a lock on a different entry
//! let guard = lockable_cache.async_lock(5, AsyncLimit::no_limit())
//!     .await?;
//!
//! // This next line would wait until the lock gets released,
//! // which in this case would cause a deadlock because we're
//! // on the same thread
//! // let guard2 = lockable_cache.async_lock(5, AsyncLimit::no_limit())
//! //    .await?;
//!
//! // After dropping the corresponding guard, we can lock it again
//! std::mem::drop(guard);
//! let guard2 = lockable_cache.async_lock(5, AsyncLimit::no_limit())
//!     .await?;
//! # Ok::<(), !>(())}).unwrap();
//! # }
//! ```
//!
//! ## Lockpool example
//! This example builds a simple lock pool using the [LockPool](crate::lockpool::LockPool)
//! data structure. A lock pool is a pool of keyable locks. This can be used if
//! you don't need a cache but just some way to synchronize access to an underlying
//! resource.
//! ```
//! use lockable::LockPool;
//!
//! let lockpool = LockPool::new();
//! # tokio::runtime::Runtime::new().unwrap().block_on(async {
//! let guard1 = lockpool.async_lock(4).await;
//! let guard2 = lockpool.async_lock(5).await;
//!
//! // This next line would wait until the lock gets released,
//! // which in this case would cause a deadlock because we're
//! // on the same thread.
//! // let guard3 = lockpool.async_lock(4).await;
//!
//! // After dropping the corresponding guard, we can lock it again
//! std::mem::drop(guard1);
//! let guard3 = lockpool.async_lock(4).await;
//! # Ok::<(), !>(())}).unwrap();
//! ```
//!
//! ## HashMap example
//! If you need a lockable key-value store but don't need the LRU ordering,
//! you can use [LockableHashMap](crate::lockable_hash_map::LockableHashMap).
//! ```
//! use lockable::{AsyncLimit, LockableHashMap};
//!
//! let lockable_map = LockableHashMap::<i64, String>::new();
//! # tokio::runtime::Runtime::new().unwrap().block_on(async {
//!
//! // Insert an entry
//! lockable_map.async_lock(4, AsyncLimit::no_limit())
//!     .await?
//!     .insert(String::from("Value"));
//!
//! // Hold a lock on a different entry
//! let guard = lockable_map.async_lock(5, AsyncLimit::no_limit())
//!     .await?;
//!
//! // This next line would wait until the lock gets released,
//! // which in this case would cause a deadlock because we're
//! // on the same thread
//! // let guard2 = lockable_map.async_lock(5, AsyncLimit::no_limit())
//! //    .await?;
//!
//! // After dropping the corresponding guard, we can lock it again
//! std::mem::drop(guard);
//! let guard2 = lockable_map.async_lock(5, AsyncLimit::no_limit())
//!     .await?;
//! # Ok::<(), !>(())}).unwrap();
//! ```
//!
//! ## WARNING: Deadlocks
//! This data structure is powerful and with great power comes great danger (or something like that).
//! Having concurrent threads or tasks lock keys in an arbitrary order can easily lead to deadlocks
//! where one thread is waiting for a lock held by another thread, while the second thread is
//! waiting for a lock held by the first thread.
//! Be careful and apply common deadlock prevention strategies, e.g. always lock keys in the same order.
//!
//! ## Crate Features
//! - `lru`: Enables the [LockableLruCache]
//!   type which adds a dependency on the [lru](https://crates.io/crates/lru) crate.
//! - `slow_assertions`: Enables slow assertions. Don't use this in production code. It is *very* slow.
//!   This is useful to assert invariants and search for bugs within the `lockable` crate.
//!   It is not helpful in finding bugs in user code. If you do enable this and encounter an
//!   assertion failing, please report it in a GitHub issue.
//! - `loom`: Only for the tests of the `lockable` crate itself. It adds a dependency on the
//!   [loom](https://crates.io/crates/loom) crate for the model tests in `tests/loom.rs` and doesn't
//!   do anything unless the crate is built with `RUSTFLAGS="--cfg lockable_loom"`. It is not part of
//!   the public API and can change or go away in any release.
//!
// If a link label is defined twice, the first definition counts. So without the `lru` feature,
// `LockableLruCache` links to the list of crate features above. The second definition must not be
// in a `cfg_attr`, because gen_readme.sh (cargo-rdme) ignores `cfg_attr`: it reads only `//!`
// lines and `#![doc = "..."]` attributes with a literal value.
#![cfg_attr(not(feature = "lru"), doc = "[LockableLruCache]: crate#crate-features")]
//! [LockableLruCache]: crate::lockable_lru_cache::LockableLruCache

// TODO Figure out which functions actually should or shouldn't be #[inline]

#![forbid(unsafe_code)]
#![deny(missing_docs)]
// We need to add explicit links because our `gen_readme.sh` script requires them.
#![allow(rustdoc::redundant_explicit_links)]

mod guard;
mod limit;
mod lockable_map_impl;
mod lockable_trait;
mod map_like;
mod utils;

#[cfg(test)]
mod tests;

mod lockable_hash_map;
// Without the `lru` feature, LockableLruCache doesn't exist and intra-doc links to it can't be
// resolved. The docs of items that exist in both cases write such a link with the path as the
// label, `[text][crate::LockableLruCache]`, and include doc_links_without_lru.md without the
// feature. Its definitions point these labels to the list of crate features instead.
#[cfg(feature = "lru")]
mod lockable_lru_cache;
mod lockpool;

pub use guard::{Guard, TryInsertError};
pub use limit::{AsyncLimit, SyncLimit};
pub use lockable_hash_map::LockableHashMap;
#[cfg(feature = "lru")]
pub use lockable_lru_cache::LockableLruCache;
pub use lockable_trait::Lockable;
pub use lockpool::{LockPool, LockPoolGuard};
pub use utils::never::InfallibleUnwrap;

/// What the loom model tests in `tests/loom.rs` need from the crate besides its public API.
/// This only exists with `RUSTFLAGS="--cfg lockable_loom"`, which is only for these tests.
#[cfg(lockable_loom)]
#[doc(hidden)]
pub mod loom_support {
    pub use crate::utils::sync::support::*;
}
