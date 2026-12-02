//! `blocking_lock` panics when it is called in an async context for a key that has an entry.
//! This test is about what that panic leaves behind in the map.
//!
//! It needs a panic hook to get the timing right, and a panic hook is global to the process.
//! That is why this test has a test binary to itself.

use lockable::{InfallibleUnwrap, LockableHashMap, SyncLimit};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex};

#[test]
fn panicking_blocking_lock_leaves_nothing_behind() {
    let map = Arc::new(LockableHashMap::<i64, String>::new());

    // Somebody has locked a key that doesn't have a value ...
    let holder = map
        .blocking_lock_owned(1, SyncLimit::no_limit())
        .infallible_unwrap();
    let holder = Arc::new(Mutex::new(Some(holder)));

    // ... and unlocks it at the moment the panic starts. At that point, `blocking_lock` has
    // looked up the entry and is not done unwinding yet.
    let previous_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new({
        let holder = Arc::clone(&holder);
        move |panic_info| {
            std::mem::drop(holder.lock().unwrap().take());
            previous_hook(panic_info);
        }
    }));

    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let result = catch_unwind(AssertUnwindSafe(|| {
        runtime.block_on(async {
            let _ = map.blocking_lock(1, SyncLimit::no_limit());
        })
    }));
    // Back to the default panic hook
    let _ = std::panic::take_hook();

    assert!(result.is_err(), "blocking_lock was expected to panic");
    assert!(
        holder.lock().unwrap().is_none(),
        "The key was expected to be unlocked by the panic hook"
    );

    // Nobody has the key locked and it doesn't have a value, so it must be gone
    assert_eq!(Vec::<i64>::new(), map.keys_with_entries_or_locked());
    assert_eq!(0, map.num_entries_or_locked());
}
