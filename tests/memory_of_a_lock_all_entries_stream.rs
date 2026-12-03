//! A `lock_all_entries` stream must not allocate memory for each entry of the map. It needs the list
//! of the keys, and a future for each entry that it has to wait for because somebody else has it
//! locked, but nothing for the other entries.
//!
//! This is a regression test. The stream used to create one future for each entry when it got
//! created, each of them in an allocation of its own. For a `LockableHashMap<usize, usize>` on a
//! 64-bit target, that was 256 bytes per entry, next to the 8 bytes per entry for the list of keys.
//!
//! The test counts allocations with a global allocator. That is why it has a test binary to itself,
//! and why it is one test: nothing else may allocate in the process while it counts.

use futures::FutureExt;
use futures::stream::StreamExt;
use lockable::{InfallibleUnwrap, LockableHashMap, SyncLimit};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Forwards to the system allocator and counts the allocations.
/// `realloc` and `alloc_zeroed` go through `alloc` (the default implementations of `GlobalAlloc`),
/// so they are counted too.
struct CountingAllocator;

static NUM_ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
static NUM_ALLOCATED_BYTES: AtomicUsize = AtomicUsize::new(0);

// SAFETY: Every call is forwarded to the system allocator with the same arguments.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        NUM_ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        NUM_ALLOCATED_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        // SAFETY: Our caller fulfills the contract of `GlobalAlloc::alloc`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Our caller fulfills the contract of `GlobalAlloc::dealloc`, and `ptr` came from `System`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

#[derive(Debug)]
struct Allocations {
    count: usize,
    bytes: usize,
}

fn count_allocations<T>(func: impl FnOnce() -> T) -> (T, Allocations) {
    let count_before = NUM_ALLOCATIONS.load(Ordering::Relaxed);
    let bytes_before = NUM_ALLOCATED_BYTES.load(Ordering::Relaxed);
    let result = func();
    let allocations = Allocations {
        count: NUM_ALLOCATIONS.load(Ordering::Relaxed) - count_before,
        bytes: NUM_ALLOCATED_BYTES.load(Ordering::Relaxed) - bytes_before,
    };
    (result, allocations)
}

// With `slow_assertions`, every access to the map checks all of its entries. With 10,000 entries,
// filling the map alone would take more than half a minute. Those checks don't allocate, so the
// test checks the same with fewer entries.
const NUM_ENTRIES: usize = if cfg!(feature = "slow_assertions") {
    1_000
} else {
    10_000
};

/// The list of keys takes `size_of::<usize>()` bytes per entry, which is 8 bytes on a 64-bit target.
/// This allows twice that, e.g. for a list that has room for more keys than it holds. The stream
/// used to allocate 264 bytes per entry there, the list of keys included.
const MAX_BYTES_PER_ENTRY: usize = 2 * std::mem::size_of::<usize>();

/// For allocations whose number doesn't depend on the number of entries, e.g. the list of keys or
/// the parts of the stream that exist once. That is one allocation per 100 entries. The stream used
/// to make one allocation per entry.
const MAX_ALLOCATIONS_THAT_DONT_DEPEND_ON_THE_NUMBER_OF_ENTRIES: usize = NUM_ENTRIES / 100;

fn new_map_with_entries() -> LockableHashMap<usize, usize> {
    let map = LockableHashMap::<usize, usize>::new();
    for key in 0..NUM_ENTRIES {
        map.blocking_lock(key, SyncLimit::no_limit())
            .infallible_unwrap()
            .insert(key);
    }
    assert_eq!(NUM_ENTRIES, map.num_entries_or_locked());
    map
}

#[test]
fn the_stream_only_allocates_for_entries_it_has_to_wait_for() {
    // Part 1: Nobody else has an entry locked.
    let map = new_map_with_entries();
    // Room for all keys, so that recording them doesn't allocate while we count
    let mut returned_keys = Vec::with_capacity(NUM_ENTRIES);

    // Creating the stream
    let (mut stream, allocations) = count_allocations(|| {
        map.lock_all_entries()
            .now_or_never()
            .expect("lock_all_entries doesn't wait for anything")
    });
    assert!(
        allocations.bytes <= MAX_BYTES_PER_ENTRY * NUM_ENTRIES,
        "Creating a stream over {NUM_ENTRIES} entries allocated {} bytes per entry ({allocations:?})",
        allocations.bytes as f64 / NUM_ENTRIES as f64,
    );
    assert!(
        allocations.count <= MAX_ALLOCATIONS_THAT_DONT_DEPEND_ON_THE_NUMBER_OF_ENTRIES,
        "Creating a stream over {NUM_ENTRIES} entries made {} allocations",
        allocations.count,
    );

    // Consuming it. A guard doesn't need an allocation.
    let ((), allocations) = count_allocations(|| {
        while let Some(guard) = stream
            .next()
            .now_or_never()
            .expect("The stream waits for something although nobody else has an entry locked")
        {
            returned_keys.push(*guard.key());
        }
    });
    assert_eq!(NUM_ENTRIES, returned_keys.len());
    assert!(
        allocations.count <= MAX_ALLOCATIONS_THAT_DONT_DEPEND_ON_THE_NUMBER_OF_ENTRIES,
        "Consuming a stream over {NUM_ENTRIES} entries made {} allocations ({allocations:?})",
        allocations.count,
    );
    std::mem::drop(stream);
    returned_keys.sort();
    assert_eq!((0..NUM_ENTRIES).collect::<Vec<usize>>(), returned_keys);

    // Part 2: Somebody else has every tenth entry locked when the stream gets to it.
    // The stream may allocate for each of these, but not for the others.
    let map = new_map_with_entries();
    let locked_keys: Vec<usize> = (0..NUM_ENTRIES).step_by(10).collect();
    let guards: Vec<_> = locked_keys
        .iter()
        .map(|key| {
            map.blocking_lock(*key, SyncLimit::no_limit())
                .infallible_unwrap()
        })
        .collect();
    let mut returned_keys = Vec::with_capacity(NUM_ENTRIES);

    // Creating the stream and consuming it until only the locked entries are left
    let (mut stream, allocations) = count_allocations(|| {
        let mut stream = map
            .lock_all_entries()
            .now_or_never()
            .expect("lock_all_entries doesn't wait for anything");
        while let Some(guard) = stream.next().now_or_never() {
            let guard = guard.expect("The stream ended without returning the locked entries");
            returned_keys.push(*guard.key());
        }
        stream
    });
    // The stream waits for the locked entries now
    assert_eq!(NUM_ENTRIES - locked_keys.len(), returned_keys.len());
    assert!(
        allocations.count
            <= locked_keys.len() + MAX_ALLOCATIONS_THAT_DONT_DEPEND_ON_THE_NUMBER_OF_ENTRIES,
        "Creating a stream over {NUM_ENTRIES} entries of which {} are locked, and consuming the others, made {} allocations ({allocations:?})",
        locked_keys.len(),
        allocations.count,
    );

    // The locked entries get unlocked, and the stream returns them
    std::mem::drop(guards);
    let ((), allocations) = count_allocations(|| {
        while let Some(guard) = stream
            .next()
            .now_or_never()
            .expect("The stream waits for something although nobody else has an entry locked")
        {
            returned_keys.push(*guard.key());
        }
    });
    assert_eq!(NUM_ENTRIES, returned_keys.len());
    assert!(
        allocations.count <= MAX_ALLOCATIONS_THAT_DONT_DEPEND_ON_THE_NUMBER_OF_ENTRIES,
        "Consuming the {} entries that the stream waited for made {} allocations ({allocations:?})",
        locked_keys.len(),
        allocations.count,
    );
    std::mem::drop(stream);
    returned_keys.sort();
    assert_eq!((0..NUM_ENTRIES).collect::<Vec<usize>>(), returned_keys);
}
