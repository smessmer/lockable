# Invariant audit, December 2026

Material behind an audit of the invariants documented on `LockableMapImpl::entries`
(`src/lockable_map_impl.rs:68-97`), taken at commit `5e4e2c2`. The three questions were: is that the right
set of invariants, does the code keep them, and can a tool check them on CI.

Nothing in this folder is compiled as part of the crate, and nothing outside this folder was changed.
`Cargo.toml` has no `include` or `exclude`, so if this folder ever gets merged, add `exclude = ["/audit"]`
to keep it out of the published crate.

| | |
|---|---|
| [`proposed-invariants.md`](proposed-invariants.md) | A list of invariants, rules and assumptions that the guarantees do follow from, with what today's comment says about each item and whether the code keeps it. |
| `repro/` | Ten integration tests on the public API. Seven show a finding each, two show the finding about the `on_evict` closure on more paths and in more combinations, and one states what a candidate fix leaves. |
| `fix-lock_all_unlocked.patch`, `fix-drop-of-on_evict-closure.patch` | Candidate fixes for two of the hangs that were found. |
| `auto-trait-probes/` | 2113 compile probes for the auto traits of the futures that the async locking calls return, to see whether a change to these calls changes any of them. |
| `wrong-variants-of-the-on_evict-fix.py`, `more-wrong-variants-of-the-on_evict-fix.py`, `wrong-variants-of-the-on_evict-fix-from-the-sixth-review.py`, `wrong-variants-of-the-on_evict-fix-from-the-seventh-review.py` | Write 17, 28, 31 and 15 wrong variants of `fix-drop-of-on_evict-closure.patch`, to see whether the tests of the fix notice them. (The first writes two more that aren't in these numbers: `m13`, which is an experiment and not a wrong variant, and `m15`, which the crate's own tests notice.) |
| `variants-that-pass-the-tests-of-the-on_evict-fix/` | Eight more variants of the patched `src/lockable_map_impl.rs`, as diffs with a description on top: two decisions about a call that is made while its thread unwinds, five artificial variants, and one slip. The tests of the fix and the crate's own tests pass with each of them. |
| `stack_and_future_sizes.rs` | A measurement of the stack that the locking calls use for a large `on_evict` closure, and of the sizes of the futures of the async calls, to compare before and after a change to these calls. |
| `tests-*.patch`, `stress-test.patch`, `fault-injection-sweep.py` | Tests that look at one area each: what the crate assumes about tokio and `futures`, cancellation and streams, panics in user code, the two map backends and the limits, and a stress test. |
| `model/` | An abstract model of the locking protocol, checked exhaustively with stateright. |
| `loom-prototype.patch`, `shuttle-prototype.patch`, `miri-prototype.patch` | Three ways to check the real code on CI, as prototypes. |
| `runtime-invariant-checks-prototype.patch` | Debug-only checks for the rules that `slow_assertions` doesn't check today. |
| `experiment-scans-skip-referenced-entries.patch` | An experiment about the TODO of invariant 3. Not a fix. |
| `kani-probe/` | What Kani does with the crate. |

All patches apply to `5e4e2c2` with `git apply`. (The eight `.diff` files apply to a tree that has
`fix-drop-of-on_evict-closure.patch`.) `Cargo.lock` is not part of them; cargo adds the new
dev-dependencies on the first build. Several of the test patches contain tests that **fail on purpose**: each
of them states what a reader of the docs or comments would expect, and fails because the crate does something
else. The sections below say which. The `l5` to `l9` in file and test names are the numbers that the areas of
the audit had and mean nothing else.

## Pull requests

Six pull requests came out of this folder. Each is against `master` at `f9ebcca`, so the code in them is
ported from `5e4e2c2` to what #36 made of it.

| | What it does | What it takes from this folder |
|---|---|---|
| [#37](https://github.com/smessmer/lockable/pull/37) | Fixes the hang of `lock_entries_unlocked_for_at_least` when `K::clone` panics. | The test is `repro/panic_in_key_clone_during_lock_entries_unlocked.rs` with stricter expectations: the panic comes out, the guards made before it are gone, and the cache is poisoned and not locked. The fix is **not** `fix-lock_all_unlocked.patch`. A review of the branch found a smaller one: the scan declares its list of guards before it locks `entries`, so unwinding unlocks `entries` first and drops the guards after that. That needs no second pass over the result, and the guards don't get dropped under the mutex. |
| [#38](https://github.com/smessmer/lockable/pull/38) | Fixes the locking calls that drop the `on_evict` closure under the map-wide mutex. | `fix-drop-of-on_evict-closure.patch` with its unit tests, and `repro/on_evict_closure_dropped_under_the_map_wide_mutex.rs` as the test on the public API. There, the `key_panics` tests also look at the entries of the map after each run, which notices the slip among the variants that passed every test (`variants-that-pass-the-tests-of-the-on_evict-fix/key-cloned-after-the-block-that-holds-the-mutex.diff`). The two other reproductions about the closure are not in the pull request. |
| [#39](https://github.com/smessmer/lockable/pull/39) | Adds the model tests with loom and the CI job. | `loom-prototype.patch`. What is different: loom is an optional dependency with a feature `loom`, so that it stays out of the lockfiles of crates that depend on this one; the test target names the features it needs; and the job has a step that fails if no test ran. |
| [#40](https://github.com/smessmer/lockable/pull/40) | Fixes the lock requests that wait forever behind a dropped `lock_all_entries` stream. | The scenario of `repro/requests_behind_a_dropped_stream_wait_forever.rs`, in a test file that also lets the drop of a lock request panic in the other ways there are (`K::eq`, the destructor of a key, a waker). The fix keeps the stream's lock requests in a type of its own, whose `Drop` drops them one by one. If dropping one of them panics, the others get dropped while that panic unwinds. Nothing gets caught: a second panic then aborts the process, as it does for the elements of a `Vec`. |
| [#41](https://github.com/smessmer/lockable/pull/41) | Documents that a key must not change its hash or its equality while the map, a guard or a locking call has it. | No code. `repro/key_with_interior_mutability.rs` shows a mistake in the key type, so the docs of the three types now call it a logic error and say what can happen, in the way std does it for the keys of a `HashMap`. |
| [#42](https://github.com/smessmer/lockable/pull/42) | Documents that `Hash`, `PartialEq`, `Clone` and the destructor of a key must not panic and must not call into the map. | No code, apart from the panic message of a poisoned map: it said that no user code runs while the map-wide mutex is locked, and now says that a thread panicked under it, for example in one of these four. The documentation is the answer to `repro/key_hash_panics_in_a_rehash_while_the_thread_unwinds.rs` and `repro/value_dropped_under_the_map_wide_mutex_after_a_rehash_panic.rs`. The alternative was to store the hash of each key, so that a rehash never runs user code, at a cost in memory for each entry. |

One finding in the table below has no pull request: the TODO of invariant 3
(`repro/wakers_run_inside_scans.rs`).

## Reproductions

Each file in `repro/` is an integration test that uses only the public API. To run one, copy it into
`tests/` and call `cargo test --test <name>`.

| File | Shows | Result at `5e4e2c2` |
|---|---|---|
| `repro/panic_in_key_clone_during_lock_entries_unlocked.rs` | `LockableLruCache::lock_entries_unlocked_for_at_least` hangs forever, with the map-wide mutex held, when `K::clone` panics for the second or a later entry it returns. | `clone_of_the_second_key_panics` fails after its 10 s timeout with `Hangs`. Passes with `fix-lock_all_unlocked.patch`. |
| `repro/wakers_run_inside_scans.rs` | The TODO of invariant 3 with real executors: wakers of tokio tasks run while a scan holds the map-wide mutex. Harmless with tokio's wakers; an executor that polls inside `wake()` deadlocks the cache. Run with `--release -- --nocapture`, one test at a time. | The four tests that expect no waker inside a scan fail; the tokio ones print how often it happened, the inline-executor ones hang within a fraction of a second. |
| `repro/on_evict_closure_dropped_under_the_map_wide_mutex.rs` | A locking call with a `SoftLimit` drops the caller's `on_evict` closure while it holds the map-wide mutex, whether or not it evicted anything. Every such call does, unless it ends before it gets that far: `on_evict` returns an error, something panics before (for example `on_evict` or its future, a method of the key, or locking the mutex of a poisoned map), or the future of the call gets dropped before. If the closure owns a guard, a waiting lock request or a waiting `lock_all_entries` stream of the same map, the call hangs forever with the mutex held. If a destructor in the closure panics, the mutex stays locked for good and isn't poisoned (Rust doesn't drop the value of a match arm, here the lock, when a destructor of the arm's variables panics). The file is also the regression test of the fix, so it has more in it than the finding: 64 tests for the eight calls (in 32 the closure owns a guard, a waiting lock request or a waiting stream; in 24 something whose destructor panics, in 8 of them together with the guard for the key of the call; in 8 an object whose destructor reports whether another thread can use the map), and a control for that object; 30 for calls that end in another way (`on_evict` returns an error or panics, the future of the call gets dropped); 8 for a `LockableLruCache`; and 8 (`key_panics` and `key_panics_lru_cache`, 4 for each kind of map) that let each call of `K::hash`, `K::eq` and `K::clone` inside a locking call panic, one at a time, and look at the mutex when the closure gets dropped. | 82 of the 111 tests fail, 66 of them with `Hangs`, after about three minutes. The 29 that pass are the control and 28 of the 30 tests of `other_paths`: on those paths the code is right. Same with `--all-features`. With `--no-default-features` the 8 tests of `lru_cache` and the 4 of `key_panics_lru_cache` don't exist, and 70 of 99 fail. All pass with `fix-drop-of-on_evict-closure.patch`. |
| `repro/on_evict_closure_dropped_on_more_paths.rs` | The same defect on paths that the file above doesn't take, or takes in a few tests only: a call that has called `on_evict` and goes on, once (above only in `key_panics` and `key_panics_lru_cache`) or twice; an `on_evict` that returns an error in its second call; a future of `on_evict` that is pending once and then finishes, or that is pending in the second call when the future of the locking call gets dropped; a call whose new key takes the map over its limit while there is nothing to evict (above only a call for a key that has an entry, in a map that is over its limit already, and only with `async_lock` and `async_lock_owned`); and a map that is poisoned when the call starts. Two scenarios of the file above are in it again, and a third with a key that has a value where the file above has a new key, and every scenario but the poisoned map runs on a `LockableHashMap` and on a `LockableLruCache`, which the file above has only 12 tests for. It was written after a review of the tests of the fix: wrong variants of the fix that are wrong on one of these paths only had passed every test. 11 scenarios, 152 tests: 72 for each kind of map and 8 for the poisoned map. | 120 of the 152 tests fail, all of them with `Hangs`, after about five minutes. The 32 that pass are three scenarios in which the code is right: `on_evict` returns an error in its second call, the future of the call gets dropped inside the second call of `on_evict`, and the map is poisoned. Same with `--all-features`. With `--no-default-features` the 72 tests of `lru_cache` don't exist, and 60 of 80 fail. All pass with `fix-drop-of-on_evict-closure.patch`. |
| `repro/on_evict_closure_dropped_in_more_combinations.rs` | The same defect in combinations that the two files above don't have: scenarios that they have for a `LockableHashMap` only, here for a `LockableLruCache` too; a third call of `on_evict`; an `on_evict` or a future of `on_evict` that panics in its second call, or after it was pending; a future of `on_evict` that is pending and then returns an error; a key that has an entry, after a call of `on_evict`; more of what can go wrong when there is nothing to evict; a map that gets poisoned while `on_evict` runs; a call that is made in a destructor while its thread unwinds from a panic; and a `blocking_lock` that panics because it is called inside a tokio runtime. It comes from the next two reviews of these tests, which wrote more wrong variants of the fix that the tests that existed then didn't notice. 25 scenarios, 348 tests: 150 for each kind of map, and 24 for each kind with a key whose `hash` panics when the test wants it to. | 212 of the 348 tests fail after about eight minutes: 196 with `Hangs`, and the 16 of `key_hash_panics_inside_the_call` because the closure got dropped while the mutex was locked. The 136 that pass are the scenarios in which `on_evict` or its future returns an error or panics, in which the future of the call gets dropped, and in which the map is or gets poisoned: on those paths the code is right. Same with `--all-features`. With `--no-default-features` the tests for the `LockableLruCache` don't exist, and 106 of 174 fail. All pass with `fix-drop-of-on_evict-closure.patch`. |
| `repro/destructor_in_an_on_evict_closure_locks_the_key_of_the_call.rs` | What that fix can't change: where the call already holds the lock for its key when it drops the closure (a new key, and `try_lock` and `try_lock_async` whenever they get the lock), a destructor in the closure that locks that key waits for its own thread. `blocking_lock` and `async_lock` on a key that has an entry drop the closure before they wait. | Fails: all eight calls hang. With the fix it passes, after ten seconds: it expects the two calls of the last sentence to return and the six others to hang. |
| `repro/requests_behind_a_dropped_stream_wait_forever.rs` | A `lock_all_entries` stream that waits for several entries gets dropped, and dropping one of its lock requests panics: because the map is poisoned (every such stream then), or because `K::hash` panics in the cleanup. `FuturesUnordered` leaks the stream's other requests, and a lock request that is in line behind one of them waits forever instead of getting the lock or panicking. | The two controls pass. `stream_gets_dropped_on_a_poisoned_map` fails with three of four requests in `WaitsForever`, `key_hash_panics_in_the_cleanup_of_a_dropped_stream` with one of two. Same for both map types and with `--all-features`. |
| `repro/key_hash_panics_in_a_rehash_while_the_thread_unwinds.rs` | A locking call that runs in a destructor while its thread unwinds from another panic, with `K::hash` panicking while the hash table rehashes in place. std doesn't poison the mutex then, the hash table has dropped the entries it hadn't rehashed yet, and the map goes on working without them: keys that guards exist for get a second guard, and unlocked entries have lost their values. Run with `-- --nocapture` to see the state of the map. | The two controls pass (on a thread that isn't unwinding, the map is unusable afterwards). `locking_call_on_a_thread_that_is_unwinding` fails with `MUTUAL EXCLUSION BROKEN` for both map types, also with `--all-features`. |
| `repro/value_dropped_under_the_map_wide_mutex_after_a_rehash_panic.rs` | The same panic of `K::hash` in a rehash, on a thread that isn't unwinding. Of the entries that the hash table drops, a `LockableHashMap` drops the values of those that nobody references, inside the locking call, while it holds the map-wide mutex. If the destructor of such a value uses the map, the thread deadlocks with itself: the panic never reaches the caller, and every later call on the map hangs. A `LockableLruCache` doesn't drop values there. Run with `-- --nocapture` to see how many destructors ran inside the call. | `lockable_hash_map::destructor_of_the_value_uses_the_map` fails with `Hangs` after 15 s. The control and both tests of the LRU cache pass. Same with `--all-features`. With `--no-default-features` there are only the two tests of `LockableHashMap`, with the same results. |
| `repro/key_with_interior_mutability.rs` | A key whose `Hash`/`Eq` changes through `Guard::key()` makes the guard's cleanup remove the entry of another key, which can then be locked twice. A user error, but one the map does not notice. | Fails with `MUTUAL EXCLUSION BROKEN` without `slow_assertions`; with `--all-features` the invariant-2 check catches it. |

## Candidate fixes

`fix-lock_all_unlocked.patch`: `lock_all_unlocked` collects what the guards are made of, like
`_lock_up_to_n_first_unlocked_entries` already does, and creates the guards after it has released the
map-wide mutex.
With it, `cargo test --all-features`, `cargo test --no-default-features` and
`cargo clippy --all-features --all-targets -- -D warnings` pass, and so does the reproduction.

`fix-drop-of-on_evict-closure.patch`: the limit, and with it the closure, stays with `blocking_lock`,
`async_lock`, `try_lock` and `try_lock_async`. `_lock_entries_for_key_sync` borrows it, and
`_lock_entries_for_key_async` takes it and hands it back. The four calls drop it once they have released the
map-wide mutex and have put their `ReplicaArc` into an `EntryHandle` or a `Guard` (which cleans up if a
destructor in the closure panics), and before they wait for the entry. With it, the same three commands pass
(1143 and 563 unit tests, nine and seven more than without it), and so do the 111, 152 and 348 tests of the
three reproductions about the closure.

The crate's own tests don't tell a right version of this patch from a wrong one, so the patch needs tests of
its own: the three reproductions about the closure, which should go into `tests/` with it, and the unit
tests that it adds. Three earlier versions were wrong, and all three passed the crate's test suite. (The
first isn't in the history of this folder: the oldest version there is the second.) The first dropped the
limit right after the block that holds the map-wide mutex: the `ReplicaArc` isn't in an `EntryHandle` yet at
that point, and a panic in a destructor of the closure would have left an entry without a value behind. The
second let `_lock_entries_for_key_async` borrow the limit too. A `&mut` that lives across an `.await` is
part of the future, and `&mut T` is never `UnwindSafe`, so the futures of `try_lock_async` and
`try_lock_owned_async` lost `UnwindSafe`, and a `FutureExt::catch_unwind` on them stopped compiling. Now
nothing borrows the limit across an `.await`, and the patch adds a test that checks `UnwindSafe` for these
two futures at compile time. The third had the limit and the key in the value of the block that holds the
map-wide mutex, in `async_lock` and `try_lock_async`. Rust doesn't drop the value of a block when a
destructor of the block's variables panics, so these two calls leaked the closure and the key if unlocking
the mutex panicked. Unlocking only panics when one of the checks fails that run then, with `slow_assertions`
and in the crate's unit tests: the check of invariant 2, and the check of a `LockableHashMap` on its
insertion order. So that took a map that was broken already, and the tests on the public API don't get
there. Now the limit and the key live outside of that block, and the patch adds seven unit tests, in which
the check of invariant 2 fails while a call that has the limit locks or unlocks the mutex:

1. `limit_gets_dropped_if_unlocking_entries_panics`: the unlock at the end of the block in which the call
   looks up its entry.
2. `limit_gets_dropped_if_unlocking_entries_panics_in_the_eviction_loop`: the unlock before `on_evict` gets
   called.
3. `limit_gets_dropped_if_unlocking_entries_panics_in_the_second_round_of_the_eviction_loop`: that unlock
   again, after a call of `on_evict` that left its entry in the map.
4. `limit_gets_dropped_if_locking_entries_panics`: the first lock. The same checks run when the mutex gets
   locked, so a call can also panic there.
5. `limit_gets_dropped_if_locking_entries_panics_in_the_second_round_of_the_eviction_loop`: the lock at the
   start of the second round of the eviction loop, after a call of `on_evict` that left its entry in the
   map.
6. `limit_gets_dropped_if_unlocking_entries_panics_after_a_call_of_on_evict`: the unlock of the first test,
   in a call that has called `on_evict` before.
7. `limit_gets_dropped_if_locking_or_unlocking_entries_of_a_cache_panics`: these six cases for the map of a
   `LockableLruCache`. The six tests above use the map of a `LockableHashMap`.

They break invariant 2 with a `ReplicaArc` that only code inside the crate can have: from inside `K::hash`
while the call holds the mutex; in the fifth case from inside `on_evict`, while the mutex isn't locked; and
in the fourth before the call starts. Each test also counts how often the key of the call gets dropped. The
six cases are not all there are: no test lets a check fail in a third round of the eviction loop, for
example.

To see what these tests notice, wrong variants of the patch were made, each a small change to the patched
`src/lockable_map_impl.rs`. `wrong-variants-of-the-on_evict-fix.py` writes 17 of them, the three earlier
versions among them; its first lines say how to use it. The crate's own unit tests pass with every one of
them (the second version doesn't compile with the `unwind_safe` tests of the patch; without them it passes
too). In the tables, "Unit tests" has the numbers of the seven unit tests above that fail. The three columns
behind it say how many of the 111, 152 and 348 tests of the three reproductions about the closure fail, in
the order in which the table of the reproductions has them.

| | Wrong variant | Unit tests | First file | Second file | Third file |
|---|---|---|---|---|---|
| `m1` | The limit gets dropped while the map-wide mutex is locked, in all four functions | 1, 6, 7 | 82 | 120 | 212 |
| `m6b` | The same, only in the four `_owned` calls | 1, 6, 7 | 45 | 60 | 98 |
| `m12` | The same, only for a `LockableLruCache` | 7 | 12 | 60 | 98 |
| `m14` | The same, only when `on_evict` returns an error | – | 8 | 16 | 40 |
| `m16` | The same, only when `on_evict` panics, in `blocking_lock` and `try_lock` | – | 4 | – | 16 |
| `m5` | The sync half of the patch is missing | 1, 6, 7 | 40 | 56 | 108 |
| `m5a` | The async half of the patch is missing | 1, 6, 7 | 42 | 64 | 104 |
| `m2` | The limit gets dropped right after the block that holds the mutex, before the `EntryHandle` or `Guard` exists (the first version) | – | 12 | 32 | 48 |
| `m2a` | The same, only for a key that has an entry, in `blocking_lock` and `async_lock` | – | 4 | – | 16 |
| `m11` | The same, only in the four `_owned` calls | – | 6 | 16 | 24 |
| `m7` | The same, only in `try_lock` | – | 2 | 8 | 8 |
| `m3` | `blocking_lock` and `async_lock` keep the limit until they have waited for the entry | – | 10 | 16 | 32 |
| `m6a` | The same, only in the two `_owned` calls | – | 5 | 8 | 16 |
| `m10` | No drop where the call has the lock already: the limit goes out of scope after the `Guard` has become the return value | – | 12 | 32 | 48 |
| `m9` | The second version | the `unwind_safe` tests don't compile | – | – | – |
| `m4` | The third version | 1, 6, 7 | – | – | – |
| `m8` | The third version with the limit declared after the lock on the mutex: a panic inside the block then drops it under the mutex | 1, 6, 7 | 4 | – | 8 |

A review of these tests wrote 28 more variants, which `more-wrong-variants-of-the-on_evict-fix.py` writes: 8
mistakes that somebody who changes these calls could make (`n01` to `n08`), and 20 artificial ones: 19 that
are wrong in one situation only (on one path, in one call, or for one kind of map), to see whether a test
gets there, and `n09`, which shows what a hang inside the unwinding of a panic does to a test run. The tests
of the patch that existed then noticed the 8, and 8 of the 20. (Four unit tests of the crate notice `n04`
too: they expect `blocking_lock` to panic in an async context, and with the fast path of `n04` it returns
when the key has an entry that nobody holds.) The 12 others passed them, and the crate's own tests too:
`a01`, `a02`, `a03b`, `a04`, `a05`, `a06`, `a08`, `a09`, `a10`, `a12`, `a13` and `a15s`. No
test looked at what these 12 get wrong: whether a call that has called `on_evict` has its `EntryHandle` or
`Guard` when it drops the limit, and whether it drops the limit before it waits; a second call of
`on_evict`; a future of `on_evict` that is pending first; a map that is over its limit with nothing to
evict, in six of the eight calls; a map that is poisoned when the call starts; the unlock inside the
eviction loop; and a `LockableLruCache` in all but one scenario. The second unit test and
`repro/on_evict_closure_dropped_on_more_paths.rs` were written for that. They take each of these paths in
one or two situations and not in every one, as the next review showed. And with `n09`, one of the artificial
variants that were noticed, the run of `repro/on_evict_closure_dropped_under_the_map_wide_mutex.rs` never
ended: 24 of its tests made the call under test on the thread of the test, and a call that hangs there stops
the whole run. They make it on a thread with a timeout now.

| | Wrong variant | Unit tests | First file | Second file | Third file |
|---|---|---|---|---|---|
| `n01` | The mistake of the third version, made in the sync calls: `blocking_lock` and `try_lock` have the limit in the value of the block that holds the mutex | 1, 6, 7 | – | – | – |
| `n02` | The helpers hand back the lock first and the limit second, and the calls unlock with an explicit drop instead of a block: a panic of a method of the key then drops the limit first, under the mutex | the crate's unit tests don't compile: the futures of `async_lock` and `async_lock_owned` aren't `Send` | 8 | – | 16 |
| `n02s` | The same, only in the sync calls | – | 4 | – | 8 |
| `n03` | `try_lock` and `try_lock_async` return from inside the block when somebody else holds the key, and drop the limit before that, under the mutex | – | 8 | 16 | 32 |
| `n04` | A fast path in `blocking_lock` and `async_lock` for a key whose entry is free, without the drop of the limit: it goes out of scope after the `Guard` has become the return value | – | 4 | – | 20 (16, and the 4 of `in_an_async_context`, in which the fast path returns where `blocking_lock` has to panic) |
| `n05` | `blocking_lock` and `try_lock` keep the limit in a `ManuallyDrop` and drop it where the patch does: on the paths that leave earlier it never gets dropped | 1, 2, 3, 4, 5, 6, 7 | 12 | 12 | 56 |
| `n07` | As `n02`, in `try_lock_async` only | – | 2 | – | 4 |
| `n08` | `let _ = limit;` in the place of `std::mem::drop(limit);`, which drops nothing: the same tests fail as with `m3`, `m10` and `n04` together, apart from the 4 that fail with `n04` because of what its fast path does in an async context | – | 26 | 48 | 96 |
| `a01` | After a call of `on_evict`: the limit gets dropped before the `EntryHandle` or `Guard` exists | – | – | 16 | 8 |
| `a02` | After a call of `on_evict`: `blocking_lock` and `async_lock` keep the limit until they have waited for the entry | – | – | 8 | 8 |
| `a03` | After a call of `on_evict`: the limit gets dropped under the mutex | 6, 7 | 8 | 56 | 64 |
| `a03b` | The same, only after two calls of `on_evict` | – | – | 16 | 16 |
| `a04` | For a `LockableLruCache`: the limit gets dropped before the `EntryHandle` or `Guard` exists | – | – | 16 | 24 |
| `a05` | For a `LockableLruCache`: `blocking_lock` and `async_lock` keep the limit until they have waited for the entry | – | – | 8 | 16 |
| `a06` | For a `LockableLruCache` and a key that has an entry: the limit gets dropped under the mutex | – | 4 | 24 | 66 |
| `a08` | `on_evict` returns an error in its second or a later call: the limit gets dropped under the mutex | – | – | 16 | 16 |
| `a09` | A future of `on_evict` was pending once: the limit gets dropped under the mutex | – | – | 8 | – |
| `a10` | The future of the call gets dropped inside the second or a later call of `on_evict`, or the future of `on_evict` panics in such a call: the limit gets dropped under the mutex | – | – | 8 | 8 |
| `a11` | A method of the key panics in the scan for entries to evict: the limit gets dropped under the mutex | – | 8 | – | – |
| `a12` | Unlocking the mutex panics inside the eviction loop: the limit never gets dropped | 2, 3, 7 | – | – | – |
| `a13` | The map is poisoned when the call starts: the limit gets dropped under the mutex | – | – | 8 | 16 |
| `a14` | `async_lock_owned` alone keeps the limit until it has waited for the entry | – | 3 | 4 | 8 |
| `a15` | The map, with an entry for the key of the call, is over its limit and there is nothing to evict: the limit gets dropped under the mutex | – | 2 | 16 | 48 |
| `a15s` | The same, but not in `async_lock` and `async_lock_owned` | – | – | 12 | 36 |
| `a16` | The future of an async call gets dropped while the future of `on_evict` is pending: the limit never gets dropped | – | 4 | 8 | 8 |
| `a17` | `on_evict` panics in an async call: the limit gets dropped under the mutex | the `unwind_safe` tests don't compile | 4 | – | 16 |
| `a18` | The future of `on_evict` panics: the limit gets dropped under the mutex | – | 8 (4 `future_of_on_evict_panics`, and 2 each of `key_panics` and `key_panics_lru_cache` because the handler of the variant panics on a poisoned map) | – | 24 |
| `n09` | `try_lock` makes the `Guard` and drops the limit while the mutex is still locked | 1, 6, 7 | 20 | 28 | 52 |

The next review, the sixth of this audit, wrote 31 more, which
`wrong-variants-of-the-on_evict-fix-from-the-sixth-review.py` writes: 4 mistakes that somebody could make
(`p01` to `p04`), and 27 artificial ones (`y01` to `y21`, `y17b`, `z04`, `z05`, `z07`, `z08` and `z13`),
most of them an earlier variant that is wrong in fewer situations: for one kind of map only, in a second or
third call of `on_evict`, after a future was pending, for a key that has an entry. The tests of the patch
that existed then noticed the 4. Of the 27, 25 passed every test, and the crate's own tests too. `y17`
passed the tests of the patch and failed two unit tests of the crate, because it lets `blocking_lock` return
in an async context where these two expect a panic; `y17b` is `y17` without that. And with `z13` the run of
`repro/on_evict_closure_dropped_on_more_paths.rs` never ended: its 8 tests for a poisoned map made the call
under test on the thread of the test. They make it on a thread with a timeout now. The third and the fourth
unit test, the one for the `LockableLruCache` (the seventh in the list above) and
`repro/on_evict_closure_dropped_in_more_combinations.rs` were written for these 27.

| | Wrong variant | Unit tests | First file | Second file | Third file |
|---|---|---|---|---|---|
| `p01` | `blocking_lock` and `async_lock` put the `ReplicaArc` into an `EntryHandle` in both arms and drop the limit behind them. The lock that a new entry came with is in a variable of its own then, declared before the handle: if the drop panics, the cleanup of the handle runs while the entry is still locked, and leaves it in the map | – | 4 | 16 | 16 |
| `p02` | `try_lock` has the lock on the mutex in a temporary of an `if let` and no block around it: when it gets the lock for the key, it drops the limit under the mutex | 1, 6, 7 | 16 | 20 | 36 |
| `p03` | For a new key, `blocking_lock` and `async_lock` drop the limit before the `Guard` exists | – | 4 | 16 | 16 |
| `p04` | `try_lock_async` drops the limit before the `Guard` exists | – | 2 | 8 | 8 |
| `y01` | After a call of `on_evict`, for a key that has an entry, in `blocking_lock` and `async_lock`: the limit gets dropped before the `EntryHandle` exists | – | – | – | 8 |
| `y02` | For a `LockableLruCache` and a key that has an entry, in `blocking_lock` and `async_lock`: the limit gets dropped before the `EntryHandle` exists | – | – | – | 8 |
| `y03` | After three calls of `on_evict`: the limit gets dropped under the mutex | – | – | – | 16 |
| `y04` | A future of `on_evict` was pending and then returns an error: the limit gets dropped under the mutex | – | – | – | 8 |
| `y05` | For a `LockableLruCache`: `on_evict` panics in `blocking_lock` or `try_lock`, or its future panics in an async call, and the limit gets dropped under the mutex | – | 2 (of `key_panics_lru_cache`, because the handler of the variant in the async calls panics on a poisoned map) | – | 20 |
| `y06` | The map gets poisoned while `on_evict` runs: the limit gets dropped under the mutex | – | – | – | 16 |
| `y07` | The map, with an entry for the key of the call, is over its limit and there is nothing to evict: the limit gets dropped before the `EntryHandle` or `Guard` exists | – | – | – | 16 |
| `y08` | The map is over its limit and there is nothing to evict: `blocking_lock` keeps the limit until it has waited for the entry | – | – | – | 4 |
| `y09` | In the second or a later call of `on_evict`: `on_evict` panics in `blocking_lock` or `try_lock`, or its future panics in an async call, and the limit gets dropped under the mutex | – | – | – | 16 |
| `y10` | For a `LockableLruCache` that is poisoned when the call starts: the limit gets dropped under the mutex | – | – | – | 8 |
| `y11` | For a `LockableLruCache`: unlocking the mutex panics inside the eviction loop, and the limit never gets dropped | 7 | – | – | – |
| `y12` | Unlocking the mutex panics in the second or a later round of the eviction loop: the limit never gets dropped | 3, 7 | – | – | – |
| `y13` | For a `LockableLruCache`: a method of the key panics while the call looks up or inserts its entry, after the eviction loop, and the limit gets dropped under the mutex | – | 4 | – | 8 |
| `y14` | `on_evict` panics in an async call, for a `LockableLruCache` or in its second or a later call: the limit gets dropped under the mutex | – | – | – | 12 |
| `y15` | For a `LockableLruCache`: the future of the call gets dropped inside the first call of `on_evict`, or the future of `on_evict` panics in that call, and the limit gets dropped under the mutex | – | 2 | – | 12 |
| `y16` | For a `LockableLruCache`: `on_evict` returns an error in its first call, and the limit gets dropped under the mutex | – | – | – | 12 |
| `y17` | For a `LockableLruCache` and a key that has an entry: no drop where the call has the lock already, with the fast path of `n04` in `blocking_lock` and `async_lock` | – | – | – | 18 (16, and 2 of `in_an_async_context`, in which the fast path returns where `blocking_lock` has to panic) |
| `y17b` | The same without the fast path in `blocking_lock` | – | – | – | 12 |
| `y18` | The map is over its limit, there is nothing to evict, and `try_lock` or `try_lock_async` finds that somebody else holds the key: the limit gets dropped under the mutex | – | – | – | 8 |
| `y19` | A future of `on_evict` was pending and then panics: the limit gets dropped under the mutex | – | – | – | 8 |
| `y20` | For a `LockableLruCache`: unlocking the mutex panics at the end of the block in which the call looks up its entry, and the limit never gets dropped | 7 | – | – | – |
| `y21` | A call with a `SoftLimit` locks the mutex and one of the checks that run then panics: the limit never gets dropped | 4, 5, 7 | – | – | – |
| `z04` | As `a15s`, only for a key that has an entry | – | – | – | 12 |
| `z05` | `on_evict` panics in its second or a later call, in `blocking_lock` and `try_lock`: the limit gets dropped under the mutex | – | – | – | 8 |
| `z07` | As `n04`, only after a call of `on_evict` | – | – | – | 8 |
| `z08` | As `n04`, only for a `LockableLruCache` and in `async_lock` | – | – | – | 4 |
| `z13` | As `a13`, but the call still holds the mutex when it locks it again, so it never comes back | – | – | 8 | 16 |

The seventh review wrote 15 more, which `wrong-variants-of-the-on_evict-fix-from-the-seventh-review.py`
writes. Seven are changes that somebody could make. Six of them are slips, and the tests of the patch that
existed then noticed five of the six: `q01`, `q03`, `q04`, `q06` and `q08`. (The crate's own tests notice
`q01` too: two of its test programs never end with it, and a test of a third one fails after a minute.) The
sixth, `q07`, passed every test, and the crate's own tests too. It is the mistake of the third version, made
with the key alone: the key of the call, and not its limit, is in the value of the block that holds the
mutex, so the key never gets dropped if unlocking the mutex panics. The unit tests that were written after
the third version looked at the limit and not at the key. The seventh, `q02`, is a decision that somebody
could take, and not a slip: a call that is made while its thread unwinds from a panic forgets its limit,
because a panic in a destructor of the closure could abort the process then. It passed everything too: no
test looked at what a locking call does with its limit when its thread unwinds. The 8 others are artificial:
`q02x` and `q02k`, which are `q02` in two of its six places and `q02` with a limit that is kept and not
forgotten, and `e01` to `e06`, each of them wrong in one situation that no test got to. All 8 passed every
test, and the crate's own tests too. The fifth and the sixth unit test, the count of the keys in all seven,
`key_panics_lru_cache` in the first file and seven more scenarios in the third file were written for these
10.

| | Wrong variant | Unit tests | First file | Second file | Third file |
|---|---|---|---|---|---|
| `q01` | `blocking_lock` has the lock on the mutex in a temporary of the scrutinee of its `match` and no block around it: both arms run under the mutex, so the limit gets dropped under it, and the call waits for an entry under it | 1, 6, 7 | 20 | 28 | 56 |
| `q02` | In the six places where the patch drops the limit, the call forgets it if its thread is unwinding from a panic: the limit never gets dropped | – | – | – | 64 |
| `q03` | The mistake of `p01`, made in `try_lock` and `try_lock_async`: they put the `ReplicaArc` into an `EntryHandle`, drop the limit and make the `Guard` afterwards, with the lock in a variable that is declared before the handle | – | 4 | 16 | 16 |
| `q04` | `try_lock` is one expression, without the drop of the limit: it goes out of scope after the `Guard` has become the return value. If unlocking the mutex panics, the `Guard` is lost and the key of the call with it, which is what the unit tests notice | 1, 6, 7 | 4 | 8 | 16 |
| `q06` | `_lock_entries_for_key_async` also looks up the entry and returns the limit with what it found: the mistake of the third version, with the return value of a function in the place of the value of a block | 1, 6, 7 | – | – | – |
| `q07` | The key of the call, and not its limit, is in the value of the block that holds the mutex, in `async_lock` and `try_lock_async`: if unlocking the mutex panics, the key never gets dropped | 1, 6, 7 | – | – | – |
| `q08` | `let _limit = limit;` in the place of `std::mem::drop(limit);`: the limit lives until the end of the arm or of the function. The same tests fail as with `n08` | – | 26 | 48 | 96 |
| `q02x` | As `q02`, only for a key that has an entry, in `blocking_lock` and `async_lock` | – | – | – | 16 |
| `q02k` | As `q02`, but the call keeps the limit until it returns | – | – | – | 24 |
| `e01` | After a call of `on_evict`: locking the mutex panics in one of its checks, and the limit never gets dropped | 5, 7 | – | – | – |
| `e02` | After a call of `on_evict`: unlocking the mutex panics at the end of the block in which the call looks up its entry, and the limit never gets dropped | 6, 7 | – | – | – |
| `e03` | As `a11`, only for a `LockableLruCache` | – | 4 | – | – |
| `e04` | `blocking_lock` gets called in an async context, for a key that has an entry, and panics: the limit never gets dropped | – | – | – | 4 |
| `e05` | As `a15`, only when there is nothing to evict anymore after a call of `on_evict` | – | – | – | 16 |
| `e06` | `on_evict` returns an error in its third or a later call: the limit gets dropped under the mutex | – | – | – | 16 |

Every one of the 91 variants fails a test now. That says less than it seems to. The tests notice the
mistakes that somebody has thought of: three reviews in a row wrote artificial variants, most of them wrong
in one situation only, and 12, then 25 and then 8 of them passed everything. A next review can do that
again, because the tests take each path of the patched code in some situations, and not in every combination
of the kind of map, the call, whether the key of the call is new, has a value or is held by somebody, the
number of calls of `on_evict`, what the closure owns, what panics (a destructor of something that the
closure owns, `on_evict`, a method of the key, a lock or an unlock of the mutex) and where the call is made
(in a destructor while its thread unwinds, inside a tokio runtime). For example, a closure that owns a
waiting lock request or a waiting stream is only tested with a `LockableHashMap`, for a new key and far from
the limit. What speaks for the tests: 45 of the 47 variants that passed were artificial ones. And of the 18
slips that the three reviews thought somebody could make (`n01` to `n08`, `p01` to `p04`, and `q01`, `q03`,
`q04`, `q06`, `q07` and `q08`), the tests that existed when they were written noticed 17. What speaks
against them: the 18th, `q07`, repeats a mistake that this patch had made before, and it passed, as did
`q02`, which is a decision and not a slip.

With the 47 that had passed, what fails now is newer than they are: tests that were written after them, and
in the unit tests the count of the keys and the two new cases of the test for the `LockableLruCache`. No
test of `repro/on_evict_closure_dropped_under_the_map_wide_mutex.rs` that existed then fails with the 12,
none of that file or of `repro/on_evict_closure_dropped_on_more_paths.rs` with the 25, and none of the three
files with the 10. The crate's own tests (1226 with all features) pass with all 47. The tables also show how
few tests stand between some of the variants and a green run. Eleven variants fail unit tests and nothing
else: `m4`, `n01`, `q06` and `q07` the first, the sixth and the seventh, `a12` the second, the third and the
seventh, `y11` and `y20` the seventh, `y12` the third and the seventh, `y21` the fourth, the fifth and the
seventh, `e01` the fifth and the seventh, and `e02` the sixth and the seventh. `m9` is only noticed because
the `unwind_safe` tests don't compile with it. `n02s` and `n07` only fail tests in which a method of the key
panics: `key_panics` and `key_panics_lru_cache` in the first file and `key_hash_panics_inside_the_call` in
the third. (`a17` keeps the `unwind_safe` tests from compiling too, because of the way it is written: it
holds a caught panic.)

The eighth review looked at the tests as they are now, and it too wrote variants that pass them. Its variants
are not in the generators, and no test for them was added to this folder. Of its 41 variants, nine pass every
test. Eight of the nine are in this folder; the ninth isn't wrong (see below). Eight of the 41 are slips that
somebody could make: the mistake of `q07` made in `blocking_lock` and `try_lock`, each of the six drops of
the limit left out, one at a time, and `try_lock_async` without the block around the lock on the mutex. All
eight fail tests of the patch (the crate's own tests pass with all eight).

Eight others pass every test of the patch and the crate's own tests too. They are in
`variants-that-pass-the-tests-of-the-on_evict-fix/`, as diffs against the patched file. Five of the eight are
artificial: `m2a` only in a call that is made while its thread unwinds; a limit that such a call drops under
the mutex after a call of `on_evict`; `y12` from the third round of the eviction loop on; `e04` only after a
call of `on_evict`; and `q07` with a clone of the key in the place of the key (the unit tests count how often
the key of the call gets dropped, and not what happens to its clones). (The first four get through for these
reasons. In the tests that make a call while its thread unwinds, a destructor panics only for a new key, and
`on_evict` never gets called. No test lets a check fail in a third round of the eviction loop. And of the
tests in which `blocking_lock` panics inside a tokio runtime, the crate's own have no limit and those of the
third file have a limit of 10 entries, so `on_evict` doesn't get called there either.)

Two are decisions of the kind of `q02`, for a call that is made while its thread unwinds. With the first,
such a call drops its limit before it does anything else and goes on without one. With the second, it unlocks
the mutex when the eviction loop is done, drops its limit and locks the mutex again to look up its entry.
Both keep what the patch is for: the limit doesn't get dropped under the mutex (with the first, except in a
call that user code makes under the mutex, which hangs with the patch too), and the call has no reference to
an entry yet when it drops the limit, so there is nothing to clean up if that panics. (The test files say
that a call has its reference to the entry when it drops the limit. No test checks that for a call that is
made while its thread unwinds.) But with the first, `on_evict` never gets called in such a call, so the map
goes over its limit where there is something to evict. No test notices that: the tests that make a call while
its thread unwinds have a limit of 10 entries and two entries in the map at most. With the second, another
thread can take the room that the eviction made. No test notices that either. The tests that fail when every
call does this make no call while a thread unwinds, and the tests that make such a call don't look at the map
when the closure gets dropped. And with both, `try_lock`, `try_lock_async` and their `_owned` variants get
the key in such a call when the closure owns the guard for that key, because the guard is gone before they
look for the entry. With the patch they return `None`. The scenario of the third file that has such a closure
doesn't see that: its calls don't report whether they got the key.

The last of the eight is a slip too. The review wrote it as a change that isn't wrong, and the next review
found that it is: in `async_lock` and `try_lock_async`, the call clones its key and drops the key right after
the block that holds the mutex. The `ReplicaArc` isn't in an `EntryHandle` or a `Guard` yet at that point, so
if that `K::clone` or the destructor of the key panics for a new key, an entry without a value that nobody
has a reference to stays in the map (unless somebody else has looked the key up in the meantime and still has
a reference to the entry when the unwinding drops the call's). That is the mistake of the first version of
this patch, with a method of the key in the place of a destructor of the closure. `key_panics` and
`key_panics_lru_cache` let that `K::clone` panic, but they look at the closure and not at the entries of the
map. So a slip passes today's tests, as `q07` passed the tests of its time, and it too repeats a mistake that
this patch had made before.

Two more variants of the review are decisions too, and they fail tests. One is the second decision made in
every call, and not only while a thread unwinds: it fails the first, the sixth and the seventh unit test and
the 16 tests `key_hash_panics_inside_the_call` of the third file, which expect a call to look up its entry
before it unlocks the mutex and drops the limit. The other is a call that is made while its thread unwinds
and catches a panic that comes out of the drop of its limit: it fails the 16 tests
`call_is_made_while_the_thread_unwinds_and_the_destructor_panics` of the third file, and nothing else. The
review wrote 23 more variants: 21 fail tests of the patch, one doesn't compile, and one isn't wrong. That one
awaits the future of `on_evict` inside the `match` that borrows the limit. The borrow isn't used after the
call of `on_evict`, so the compiler doesn't keep it in the future. (With one more use of it behind the
`.await`, the futures of `try_lock_async` and `try_lock_owned_async` lose `UnwindSafe`, as they did with the
second version of the patch.) The limit gets dropped where the patch drops it, every test passes, and none of
the 2113 probes of `auto-trait-probes/` changes.

Here is what a test would have to do to notice each of the eight. None of these tests is in this folder. All
of them were tried in files outside of it: each fails with its variant and passes with the patch.

- `m2a` in a call that is made while its thread unwinds: make such a call for a key that has an entry without
  a value, with a closure that owns the guard for that key and something whose destructor panics. Expect that
  the key has no entry afterwards.
- The limit dropped under the mutex after a call of `on_evict`, and the first decision: make a call while its
  thread unwinds, with a limit that makes it evict and a closure that owns a guard of the map. Expect that
  the call comes back and that the evicted key is gone.
- `y12` from the third round on: a unit test in which unlocking the mutex panics in the third round of the
  eviction loop, and the same case in the unit test for the `LockableLruCache`.
- `e04` after a call of `on_evict`: call `blocking_lock` inside a tokio runtime for a key that has an entry,
  so that it panics, with a limit that makes it evict first and with a closure that owns the guard for
  another key, one that has no value. Expect that this other key has no entry afterwards.
- `q07` with a clone of the key: in the unit tests, count the keys that exist, clones included, and expect
  none when the map is gone.
- The two decisions: make a call while its thread unwinds, for a new key, with a closure that owns something
  that counts the entries of the map when it gets dropped. Expect that it counts one entry, the one of the
  call.
- The key cloned after the block: in `key_panics` and `key_panics_lru_cache`, look at the map after each run,
  and expect that it is poisoned or that each of its entries has a value and isn't locked. With
  `slow_assertions` that isn't enough: the check of invariant 2 panics in the call on the map that gets made
  when the closure gets dropped, and that poisons the map. So also expect that, when this call panics, it is
  the panic about the poisoned mutex.

`auto-trait-probes/` asks the same kind of question 2113 times, each in a test target of its own: is the
future of this call `Send`, `Sync`, `UnwindSafe`, `RefUnwindSafe`, `Unpin`, `'static`, and does it compile
in a spawned task, in a `Box<dyn Future + Send>`, with `catch_unwind` and so on, for keys, values, closures
and `on_evict` futures that are `Send + Sync`, only one of the two, or neither. 931 probes compile at
`5e4e2c2` and 1182 don't, and a change to the locking calls shouldn't move a probe from one side to the
other:

```
python3 audit/auto-trait-probes/probe.py run <checkout of 5e4e2c2> /tmp/probes-before
python3 audit/auto-trait-probes/probe.py run <checkout with the change> /tmp/probes-after
python3 audit/auto-trait-probes/probe.py compare /tmp/probes-before/results.tsv /tmp/probes-after/results.tsv
```

One run takes about 40 seconds on four idle cores (about two minutes of CPU time). With this version of the
patch no probe differs, and the ones that don't compile fail with the same first error. With the second
version, 38 probes that compile at `5e4e2c2` didn't anymore, and 215 others failed with another first error,
all 253 of them about `UnwindSafe` or `catch_unwind`. 144 of the probes that don't compile can't be made to
compile by a change to the bodies of these calls: they pass an `async move` closure that uses what it owns.
The future of such a closure borrows from the closure, so it isn't an `FnMut` that returns a future, and the
signature turns it down. (Their first error can still change: with the second version it did for 32 of them,
which are among the 215.) And the probes only look at types.

What they don't see is the stack. In a build without optimizations, the patch makes the async calls move
the limit around more often. `stack_and_future_sizes.rs` makes each call from a function that does nothing
else, with a closure that owns 64 KiB, and measures two things in units of that size: how deep the call
writes into the stack below that function, and how large the frame of that function is. That frame is where
the object, the limit and a future that gets polled where it was made live. Below the function, with such a
future: `async_lock` 25 instead of 15, `try_lock_async` 24 instead of 15, `async_lock_owned` 17 instead of
7, `try_lock_owned_async` 16 instead of 7. The frame is 13 for the first two and 11 for the other two, with
and without the patch. So in all, `async_lock` takes 2.49 MB of stack there instead of 1.84 MB.
`blocking_lock` stays at 3 below the function and 5 in its frame, and `try_lock` goes from 3 to 2 below it.
`futures::executor::block_on` takes the future by value: 3 or 4 of the units of the frame are below the
function then, and the sum stays the same. With optimizations the numbers are the same with and without the
patch: nothing below the function with a future that gets polled in place, and a frame of 4 units for
`async_lock` and `try_lock_async`, of 3 for their `_owned` variants (the sizes of these futures) and of 1
for the sync calls. With `block_on` it is 4 to 8 units in all. The futures themselves get up to 32 bytes
larger or up to 16 bytes smaller, depending on the call, the key, and what the closure and its future own:
of 340 combinations, 212 get larger, 70 keep their size and 58 get smaller.

What the patch can't change: a new entry gets locked while the map-wide mutex is held, and `try_lock` and
`try_lock_async` lock under it on purpose. On those paths the call holds the lock for its key when it drops
the closure, so a destructor in the closure that locks that key, or that waits for somebody who does, still
hangs. The patch says so in the docs of `on_evict`, and
`repro/destructor_in_an_on_evict_closure_locks_the_key_of_the_call.rs` states which calls that is, for a
destructor that locks the key.

Both patches apply together, in either order, with the same result. With both, the same three commands
pass, and so do the five reproductions that belong to them. Neither patch adds a line to `ChangeLog.txt`.

There is no patch for three reproductions that were added later: the requests behind a dropped stream, and
the two with a panic of `K::hash` in a rehash. What would close them:

- For the stream: a `Drop` for it that goes on dropping its other requests when dropping one of them panics.
  Or, for the poisoned map only, a cleanup that skips its work on a poisoned map instead of panicking, as it
  already does while the thread unwinds.
- For a panic on a thread that is unwinding already: a poison flag of the map's own, set by every critical
  section that doesn't run to its end, instead of std's poisoning, which doesn't notice such a panic.
- For the rehash: keys that are stored together with their hash, which gets computed once, before the table
  is touched. A rehash then doesn't call `K::hash`, and neither do the two other places where a panic of
  `K::hash` leaves the map behind `entries` inconsistent (see A2 in `proposed-invariants.md`). Those two
  still call `K::eq`, and a panic of `K::eq` leaves the same states there, so this closes the rehash only.

None of these was tried.

`experiment-scans-skip-referenced-entries.patch` contains the same change plus one that makes both scans skip
every entry that somebody else has a reference to, which is the simplest way to never unlock an entry under
`entries` while a lock request may wait for it. It is here to show what that costs: 17 of the 1134 unit tests
fail with it, 16 that are called `unlocked_entry_that_a_lock_request_has_a_reference_to` and expect the scans
to return or evict such entries, and `entry_that_gets_locked_right_after_the_scan_found_it_unlocked`.

## Tests

### What the crate assumes about tokio and `futures`

`tests-tokio-and-futures-assumptions.patch` adds `tests/audit_l5_tokio_facts.rs` and
`src/audit_l5_tests.rs`, with a few `#[cfg(test)]` hooks in the library for the latter.

- `cargo test --all-features --test audit_l5_tokio_facts -- --test-threads=1`: 14 tests that pin the
  behaviour of `tokio::sync::Mutex` and `FuturesUnordered` that the map relies on (the hand-off to the request
  that waited longest, the waker being called on the unlocking thread, one `Arc` clone per guard and per lock
  future, what a dropped lock future does with a lock it was handed, a request that was handed the lock
  keeping it over a poll without budget and its task getting woken again, `try_lock` never failing on a free
  mutex, what `FuturesUnordered` polls, that it has woken its task when it stops early, and what its `Drop`
  does if dropping a future panics). They pass with tokio 1.45.0 (the minimum in `Cargo.toml`), 1.53.3 and
  1.54.1 (`cargo update -p tokio --precise <version>`), with one fact that is different on purpose: with
  1.54.1, a lock future for a free mutex that gets polled in a task without budget returns `Pending` with
  the lock taken, and with the two older versions it doesn't take the lock.
- `cargo test --all-features --lib audit_l5 -- --test-threads=1 --nocapture`: 5 pass, 3 fail on purpose.
  The failing ones: two in which a `lock_all_entries` stream that waits for two entries gets dropped and the
  waker of one of them panics (`FuturesUnordered` then leaks the other futures, their keys stay locked for
  good and the map isn't poisoned), and one in which a waker that polls its task inline deadlocks a scan.
- `RUSTFLAGS="--cfg tokio_unstable" cargo test --all-features --lib audit_l5_f3 -- --test-threads=1 --nocapture`:
  with tokio's `tracing` feature, tokio calls the tracing subscriber from `try_lock` and from unlock, which
  the map does under `entries`. A subscriber that panics there poisons the map.

### Cancellation and streams

`tests-cancellation-and-streams.patch` adds `src/lockable_map_impl/audit_l6.rs` and four files below it.
`cargo test --all-features --lib audit_l6:: -- --test-threads=2 --nocapture`: 15 pass, 5 fail on purpose.

- The passing ones include a sweep that drops `async_lock` futures, locking calls with a limit and an async
  `on_evict`, and `lock_all_entries` streams after every possible number of polls, in 2172 scenarios per map
  type, and checks after each that no entry stays locked or referenced, that the request behind it got woken
  exactly once and that the limit still counts right. Two others show a stream that keeps an entry locked
  that it was handed and hasn't returned yet, and a task that then locks that key and deadlocks with its own
  stream on a `current_thread` runtime.
- The failing ones: `try_lock` and `try_lock_async` return `None` for a key that nobody holds while a stream
  of another thread looks at its entry (four tests, two of them races over two seconds), and a stream returns
  an entry before it has polled the future it put in last, so a request that came after the stream gets that
  entry first.

### Panics in user code

`tests-panics-in-user-code.patch` adds `tests/l7_audit.rs` and `examples/l7_fi.rs`.

- `cargo test --test l7_audit -- --test-threads=1`: 2 pass, 6 fail on purpose. The failing ones show what
  happens when a map call runs while its thread is unwinding from another panic (in a destructor that
  catches the second panic) and `K::hash` panics under `entries`: std doesn't poison the mutex then, and the
  map keeps working with an entry without a value that nobody references, with an LRU node that isn't in
  its hash map, or with an entry that a limit only evicts while somebody else has a reference to it and it
  isn't locked: a `blocking_lock` or `async_lock` for its key, or a `lock_all_entries` stream, that has
  looked the entry up and hasn't locked it yet, or a guard, a lock request or a stream that is being dropped
  and still has its reference. (The tests of this patch show the entry while nobody has a reference to it.
  That a limit evicts it while one of these six has a reference was checked with tests that aren't in this
  folder, for five of the six: all but the stream that hasn't locked the entry yet.) (If the hash table
  rehashes at that moment, it is worse, see
  `repro/key_hash_panics_in_a_rehash_while_the_thread_unwinds.rs`.) One shows
  `K::drop` panicking while a waiting stream gets dropped, which leaves a key locked for good, and one shows
  that `slow_assertions` turns such a state into an abort of the process.
- `examples/l7_fi.rs` runs one operation in a child process with a panic injected into the n-th call of
  `K::hash`, `K::eq`, `K::clone`, `K::drop`, a waker or `on_evict`, and reports whether the map ended up
  poisoned, consistent, or neither. `fault-injection-sweep.py` drives it through all combinations:
  `cargo build --example l7_fi && python3 audit/fault-injection-sweep.py target/debug/examples/l7_fi out.txt`.
  At `5e4e2c2` with default features: 5374 runs in about 30 s. In 2607 the injected call is never reached,
  2016 end with a poisoned map, 695 with a map that is consistent and not poisoned, 44 are in calls that
  consume the map, 4 hang and 8 leave the map inconsistent and not poisoned. The 4 hangs are all
  `lock_entries_unlocked_for_at_least` with `K::clone` panicking on the second or a later entry (the hang of
  `repro/panic_in_key_clone_during_lock_entries_unlocked.rs`). The 8 others are all a stream being dropped
  with `K::drop` panicking.
  With `nested` as a third argument, the operation runs in a destructor while the thread unwinds from
  another panic, which is where std doesn't poison the mutex.
  The sweep looks at one operation on a map with up to six keys and at the map afterwards. It doesn't look
  at lock requests of other tasks that are waiting when the panic happens, it doesn't inject into the
  destructors of what an `on_evict` closure owns, and it didn't come across a rehash. So it found none of the
  four findings that were added later (the `on_evict` closure, the requests behind a dropped stream,
  the two with a rehash).

### The two map backends and the limits

`tests-backends-and-limits.patch` adds three test files that are mounted into the library
(`src/l8_hashmap_tests.rs`, `src/l8_api_tests.rs`, `src/l8_panic_in_key.rs`) and `tests/l8_limit_claims.rs`.
Everything in it runs on one thread.

- `cargo test --all-features --lib l8_ -- --nocapture`: 6 pass, in about 6 s. Four of them are randomized
  comparisons with a small exact model: `HashMapWithInsertionOrder` and the `MapLike` implementation of
  `lru::LruCache` step by step (same entries at the same addresses, same order of the queue, same eviction
  order), and the locking API of both map types with and without limits (which entries a call hands to
  `on_evict`, in which order, when it goes over the limit, what streams and scans return). More steps with
  `L8_SEEDS=<n> L8_STEPS=<n> L8_BASE=<first seed>`. Two tests show that a panic of `K::hash` or of `K::eq`
  inside the iterator of the eviction order loses the item of an entry, and that the iterator then returns
  the entry only while somebody other than the map has a reference to it. Normally nobody gets to see that,
  because the same panic poisons `entries`.
- `cargo test --all-features --test l8_limit_claims -- --nocapture`: 12 pass. They state what a locking call
  with a limit does when `on_evict` doesn't do what the limit loop needs. If `on_evict` removes the entries
  but the guards live on after it returns (kept in a `Vec`, or moved into a spawned task), the entries still
  count, and one locking call hands every unlocked entry of the map to `on_evict`, one per call, and ends
  above the limit. The others: an `on_evict` that drops the guards without removing anything gets the same
  entries again and again, a `try_lock` with a limit that doesn't get the lock still evicts, the age of a
  hash map entry counts from the first lock of its key and not from the insertion of its value, and a
  `try_lock` that fails still makes the entry the most recently used one.

### Stress test

`stress-test.patch` adds `src/audit_l9_stress.rs`, which `tests/audit_l9_it.rs` runs as an integration test
(without the `cfg(test)` checks of the crate), and `tests/audit_l9_targeted.rs`.

- `L9_SECS=15 cargo test --release --test audit_l9_it -- --nocapture --test-threads=1` runs plain threads,
  tasks on a multi-thread runtime and tasks on a current-thread runtime against one map, in rounds with a
  fresh map and a fresh seed each: all locking calls with and without limits, lock requests and streams that
  get dropped half-way, scans, guards dropped on other threads, `on_evict` callbacks that remove, keep, fail
  or panic. It checks that no key has two guards at once, that every guard sees the value that was written
  last, that no entry is left at the end of a round, and that nothing panics or stops. The header of the file
  lists the environment variables for the numbers of threads, tasks and keys, the limit and the seed. Over 76
  runs in 63 minutes with different settings and features (368 million guards, 26 million dropped lock
  requests, 24 million dropped streams) no check fired. With the second `num_replicas()` check of `_unlock`
  removed it reports two guards for a key within 20 s if it runs with two keys or more, and not with one.
- `cargo test --release --test audit_l9_targeted -- --nocapture --test-threads=1`: two loops of two threads
  each, one for each scan, with a waker that calls `num_entries_or_locked()`. Both **deadlock** within about
  a second; a watchdog then prints the backtraces of all threads with gdb and aborts the process. In the
  mixed stress test the same waker (`L9_REACTIVE_WAKER=1`) didn't deadlock in two minutes.

## Tools

Four seeded bugs were used to see what each tool finds. All four are also caught by the crate's existing
tests, so they show that a tool would notice such a regression, not that it finds something the test suite
misses.

| | Change |
|---|---|
| MUT-A | `_unlock` doesn't check `num_replicas()` again after it has locked `entries` |
| MUT-B | `Drop for EntryHandle` just drops the `ReplicaArc` |
| MUT-C | `_delete_if_unlocked_none_and_nobody_waiting_for_lock` removes the entry with `num_replicas() <= 2` instead of `== 1` |
| MUT-D | `async_lock` awaits the lock on a bare `ReplicaArc` instead of one in an `EntryHandle` |

### loom, on the real code

`loom-prototype.patch`. The map code stays as it is, with the real `tokio::sync::Mutex` and the real `Arc`
underneath. A facade (`src/utils/sync_loom.rs`, 717 lines, only compiled with `--cfg lockable_loom`) puts a
loom scheduling point in front of every operation on a reference count and on an entry lock, and makes
`entries` a loom mutex. loom then goes through every order of these steps for small scenarios
(`tests/loom.rs`: two threads, three in one; one or two keys).

```
RUSTFLAGS="--cfg lockable_loom" cargo test --release --features slow_assertions --test loom -- --test-threads=1
```

At `5e4e2c2`: 26 pass, 1 ignored, about 16 s after a build of under a minute. Three of the 26 are
`should_panic` tests that document the TODO of invariant 3: loom finds the waker under `entries` in both
scans by itself. With a seeded bug applied (`loom-mutations/`): MUT-A 15 tests fail, MUT-B 17, MUT-C 18,
MUT-D 2, most of them within the first ten runs of a model. 24 of the models are explored completely, the
others up to a preemption bound; all two-thread models also finish without a bound in about 6.5 minutes
(`LOCKABLE_LOOM_UNBOUNDED=1`, `--skip three_threads_lock_the_same_key`).

What it doesn't cover: anything inside one operation of tokio's mutex, `Arc` or `FuturesUnordered` (each is
one step, and where the steps are comes from reading tokio 1.54.1), scenarios that nobody wrote, panics and
poisoning, and code that takes a primitive from `std::sync` or `tokio::sync` directly instead of from
`crate::utils::sync` (nothing enforces that yet; a clippy `disallowed-types` rule could).

A CI job in the style of `.github/workflows/ci.yml`. Its commands were run locally, the job itself never ran
on GitHub:

```yaml
  loom:
    name: Model tests (loom)
    runs-on: ubuntu-latest
    timeout-minutes: 15
    steps:
      - uses: actions/checkout@v7
      - uses: dtolnay/rust-toolchain@stable
        with:
          components: clippy
      # tests/loom.rs is empty without the cfg, so without RUSTFLAGS this passes with 0 tests
      - run: cargo test --release --features slow_assertions --test loom -- --test-threads=1
        env:
          RUSTFLAGS: --cfg lockable_loom
          RUST_BACKTRACE: '1'
          # A failing run of a model prints its steps
          LOCKABLE_LOOM_TRACE: '1'
      # The clippy job doesn't see the code behind the cfg
      - run: cargo clippy --features slow_assertions --lib --test loom -- -D warnings
        env:
          RUSTFLAGS: --cfg lockable_loom
```

### Shuttle, on the real code

`shuttle-prototype.patch`. Same idea with Shuttle 0.9 behind `--cfg shuttle`, with two differences. The entry
mutex is a 468-line model of tokio's mutex and not tokio's own (shuttle-tokio has no `blocking_lock_owned`),
pinned to tokio by five conformance tests. And Shuttle samples schedules (random and PCT) for larger
scenarios, next to a depth-first search that is exhaustive for 18 two-actor tests.

```
RUSTFLAGS="--cfg shuttle" cargo test --release --lib --all-features
```

At `5e4e2c2`: 70 pass, 1 ignored, about 20 s. With MUT-A applied, 50 of them fail within a third of a second
(`mutations/`); the other three seeded bugs fail 51, 51 and 14 tests. A failing schedule can be replayed
with `LOCKABLE_SHUTTLE_REPLAY`.

### An abstract model, with stateright

`model/` is a standalone cargo project (`lockable-model`), not part of the crate's workspace. It is a
hand-written transcription of the locking protocol: who holds `entries`, the entries with their lock, queue
and value, and for each actor where it is in `async_lock`, `try_lock`, a guard's drop, a scan or an eviction.
Each rule of the protocol can be switched off.

```
cd audit/model
cargo test --release --locked                          # 8 tests, under a minute
cargo test --release --locked -- --include-ignored     # 10 tests, the largest needs 1.3 GiB
cargo run --release --locked -- matrix                 # what each switched-off rule breaks, and after how many steps
cargo run --release --locked -- check core 2 1 --mutant MUT-A
```

The protocol as it is passes every property for up to 3 actors and 2 keys (15 million states), except that
the scans call a waker under `entries`, which the model finds by itself. Each of the 15 rules that can be
switched off breaks a property within 1 to 13 steps. The model says nothing about the code: a change of
`src/lockable_map_impl.rs` that isn't repeated in the model leaves it green. It is what
`proposed-invariants.md` was checked against.

As a CI job it would be (`working-directory` is where the model lives; not run on GitHub):

```yaml
  model:
    name: Model of the locking protocol
    runs-on: ubuntu-latest
    timeout-minutes: 15
    defaults:
      run:
        working-directory: audit/model
    steps:
      - uses: actions/checkout@v7
      - uses: dtolnay/rust-toolchain@stable
      - run: cargo test --release --locked -- --include-ignored
        env:
          RUST_BACKTRACE: '1'
      - run: cargo run --release --locked -- matrix
```

### Runtime checks

`runtime-invariant-checks-prototype.patch` adds debug-only checks for what `slow_assertions` doesn't check
today: rules 2A and 2C, invariant 3, no second lock of `entries` on the same thread, that an entry that gets
removed is the one the guard has, that a guard's lock belongs to its entry, and that the decisions taken from
reference counts are exact. They record and count and never panic; with `LOCKABLE_AUDIT_LOG=<file>` each
violation becomes a line in that file. The patch comes with a stress test:

```
AUDIT_STRESS_SECS=20 cargo test --all-features --lib audit_stress -- --nocapture --test-threads=1
```

Over the crate's unit tests and that stress test the checks saw 47 million clones and drops of
`ReplicaArc`s, 11.8 million checks of entry identity and 245 million decisions from reference counts without a violation,
apart from the tests that break a rule on purpose and from invariant 3 in the scans. Invariant 3 is not
rare there: in 16 seconds of the stress test, a scan unlocked an entry under `entries` about 32,000 times
while somebody else had a reference to it, and 6 times a waker ran.

### Miri, on the real code

`miri-prototype.patch` adds `tests/schedules.rs` (17 scenarios with two or three threads on one or two keys,
public API only, no change to the crate), four patches with the seeded bugs and a script that runs them
(`verification/miri/`), and the CI job below. Miri interprets the real code with the real tokio, picks a
different thread interleaving for every seed, and reports a deadlock with the backtrace of every thread, where
a normal test run just hangs. It also reports undefined behaviour and data races in the dependencies.

```
cargo +nightly miri test --features slow_assertions --test schedules      # one seed, about half a minute
MIRIFLAGS=-Zmiri-many-seeds=0..32 cargo +nightly miri test --features slow_assertions --test schedules
verification/miri/run-mutants.sh 2      # the four seeded bugs, two seeds each
```

At `5e4e2c2`: all 32 seeds pass (17 tests, 3 ignored; about 9 minutes on four busy cores). Each of the four
seeded bugs fails in every one of 16 seeds. The three ignored tests are the known problems: the hang of
`repro/panic_in_key_clone_during_lock_entries_unlocked.rs` is reported as a deadlock within 2 s, the waker
under `entries` in `lock_entries_unlocked_for_at_least` deadlocks in 15 of 32 seeds, and the one in the
eviction scan in none of 64 seeds with the flags of the CI job (5 of 64 with `-Zmiri-preemption-rate=0.004`
and without `slow_assertions`).

So this is random testing with a very good failure report, not a proof: a schedule that Miri doesn't pick
isn't checked, and the narrow windows need many seeds. The same file also runs in a normal `cargo test`
(300 rounds per test, about 2 s) and catches the four seeded bugs there as well, one of them as a hang. The
crate's own unit tests are too slow for Miri as they are: 743 of the 1134 were run (no report), and about ten
of them take between 45 seconds and 14 minutes each, because `cfg(test)` checks all entries at every lock of
`entries`.

The CI job of the patch (not run on GitHub; the nightly toolchain is only needed here):

```yaml
  miri:
    name: Miri (tests/schedules.rs, 32 seeds)
    runs-on: ubuntu-latest
    timeout-minutes: 30
    steps:
      - uses: actions/checkout@v7
      - uses: dtolnay/rust-toolchain@nightly
        with:
          components: miri
      - run: cargo miri setup
      - run: cargo miri test --features slow_assertions --test schedules
        env:
          MIRIFLAGS: -Zmiri-many-seeds=0..32
          RUST_BACKTRACE: '1'
```

### Tools that don't fit

- **Kani** 0.68.0 (`kani-probe/`, a small cargo project that depends on the crate): it prints "Kani currently
  does not support concurrency" and treats atomics as sequential code. A harness with `std::thread::spawn`
  and a single-threaded one that calls `blocking_lock` both crash the Kani compiler
  (`kani-compiler/src/intrinsics.rs:243`). A single-threaded harness with one `async_lock` compiles and got
  no verdict within 15 minutes.
- **Verus, Creusot, Prusti, Aeneas, Flux**: not run. Going by their documentation and the sources of their
  standard-library specifications (vstd of 2026-12-06, creusot-std 0.16.0), they verify sequential code, or
  concurrent code that is written against their own atomics and locks. None of them has a specification of
  `Arc::strong_count`, `std::sync::Mutex` or anything of tokio, which is what the map is made of.
- **Miri's GenMC mode** would go through all interleavings, but the Miri that rustup installs is built
  without it ("GenMC is not supported on this target"), and it doesn't support `cargo miri test`.
- **ThreadSanitizer** (`RUSTFLAGS=-Zsanitizer=thread cargo +nightly test -Zbuild-std --target
  x86_64-unknown-linux-gnu --all-features --lib --tests`): the 1134 unit tests and the integration tests pass
  without a report. It only sees data races, which safe Rust can't have, and a test that deadlocks on
  `entries` just hangs under it.
