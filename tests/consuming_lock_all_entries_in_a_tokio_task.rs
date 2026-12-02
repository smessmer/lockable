//! Consuming a `lock_all_entries` stream must take about as long in an ordinary tokio task as in a
//! task that is exempt from tokio's cooperative budget.
//!
//! This is a regression test. Each time the consuming task had used up its budget, which is after
//! every 128 entries, the stream polled the lock futures of all remaining entries again. For n
//! entries that made about n*n/256 wasted polls. They can't be counted from the outside, so this
//! test compares two timings. It only fails on a gap that is far outside of measurement noise:
//! the gap was a factor of about 15 to 40, and the test fails from a factor of 5.
//!
//! The test is about entries that nobody else has locked. Entries that the stream has to wait for
//! still go through tokio's mutex and its budget.
//!
//! It has a test binary to itself because the unit tests of the crate check all entries of a map
//! on every access to it, and because nothing else should run in the same process while it
//! measures.

// With `slow_assertions`, every access to the map checks all of its entries.
// Both timings would mostly measure that, and the test would take minutes.
#![cfg(not(feature = "slow_assertions"))]

use futures::stream::StreamExt;
use lockable::{InfallibleUnwrap, LockableHashMap, SyncLimit};
use std::sync::Arc;
use std::time::{Duration, Instant};

const NUM_ENTRIES: usize = 20_000;

async fn consume(map: Arc<LockableHashMap<usize, usize>>) -> usize {
    let mut stream = map.lock_all_entries().await;
    let mut num_entries = 0;
    while let Some(guard) = stream.next().await {
        num_entries += 1;
        std::mem::drop(guard);
    }
    num_entries
}

#[test]
fn takes_about_as_long_as_in_a_task_without_budget() {
    let map = Arc::new(LockableHashMap::<usize, usize>::new());
    for key in 0..NUM_ENTRIES {
        map.blocking_lock(key, SyncLimit::no_limit())
            .infallible_unwrap()
            .insert(key);
    }
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();

    // Best of three for each, to keep scheduling noise out of the comparison
    let mut ordinary_task = Duration::MAX;
    let mut task_without_budget = Duration::MAX;
    for _ in 0..3 {
        let start = Instant::now();
        let task = runtime.spawn(tokio::task::coop::unconstrained(consume(Arc::clone(&map))));
        assert_eq!(NUM_ENTRIES, runtime.block_on(task).unwrap());
        task_without_budget = task_without_budget.min(start.elapsed());

        let start = Instant::now();
        let task = runtime.spawn(consume(Arc::clone(&map)));
        assert_eq!(NUM_ENTRIES, runtime.block_on(task).unwrap());
        ordinary_task = ordinary_task.min(start.elapsed());
    }

    assert!(
        ordinary_task < task_without_budget * 5,
        "Consuming the stream over {NUM_ENTRIES} entries took {ordinary_task:?} in an ordinary tokio task, but {task_without_budget:?} in a task without budget",
    );
}
