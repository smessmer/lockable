//! The synchronization primitives that the map is built from: the mutex around the whole map ([StdMutex]), the
//! reference-counted pointers to its entries ([Arc], [Weak]) and the mutex of an entry ([Mutex], [OwnedMutexGuard]).
//!
//! In a normal build, these are the types of [std::sync] and [tokio::sync] themselves. This module only gives
//! them one place to come from and doesn't add any code.
//!
//! With `RUSTFLAGS="--cfg lockable_loom"`, they are the wrappers in `sync_loom.rs` instead, for the model tests in
//! `tests/loom.rs`. (The `loom` feature has to be on then as well. It is what makes loom a dependency.)
//! The wrappers still use [std::sync::Arc] and [tokio::sync::Mutex] underneath, but they tell
//! [loom](https://docs.rs/loom) about each operation on them, so that loom can run the threads of a test in every
//! order that makes a difference. They offer exactly the operations that the crate uses. Code that starts to use
//! another one doesn't compile with `--cfg lockable_loom` until the wrappers know it too, which is what keeps
//! operations from slipping past loom. (Code that takes its types from [std::sync] or [tokio::sync] directly
//! does slip past it.)
//!
//! The flag has a name of its own and isn't loom's usual `--cfg loom`: `RUSTFLAGS` reach every crate of a build,
//! so a crate that depends on this one and tests its own code with loom would switch this crate into its model
//! test mode too, and tokio is compiled differently in a few places with `--cfg loom`.

#[cfg(all(lockable_loom, not(feature = "loom")))]
compile_error!(
    "`--cfg lockable_loom` needs the `loom` feature, see tests/loom.rs for the command that runs the model tests"
);

#[cfg(not(lockable_loom))]
pub use std::sync::{Arc, Mutex as StdMutex, MutexGuard as StdMutexGuard, Weak};
#[cfg(not(lockable_loom))]
pub use tokio::sync::{Mutex, OwnedMutexGuard};

#[cfg(lockable_loom)]
#[path = "sync_loom.rs"]
mod loom_impl;
#[cfg(lockable_loom)]
pub use loom_impl::{Arc, Mutex, OwnedMutexGuard, StdMutex, StdMutexGuard, Weak, support};
// Only the invariant check of the map uses this one, and that check only exists with the same condition
#[cfg(all(lockable_loom, any(test, feature = "slow_assertions")))]
pub use loom_impl::not_part_of_the_model;
