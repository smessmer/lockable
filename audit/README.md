# Invariant audit, December 2026

Material behind the audit of the invariants documented on `LockableMapImpl::entries`
(`src/lockable_map_impl.rs`), taken at commit `5e4e2c2`. Nothing in this folder is compiled as part of
the crate, and nothing outside this folder was changed.

## Reproductions

Each file in `repro/` is an integration test that uses only the public API. To run one, copy it into
`tests/` and call `cargo test --test <name>`.

| File | Shows | Result at `5e4e2c2` |
|---|---|---|
| `repro/panic_in_key_clone_during_lock_entries_unlocked.rs` | `LockableLruCache::lock_entries_unlocked_for_at_least` hangs forever, with the map-wide mutex held, when `K::clone` panics for the second or a later entry it returns. | `clone_of_the_second_key_panics` fails after its 10 s timeout with `Hangs`. Passes with `fix-lock_all_unlocked.patch`. |
| `repro/wakers_run_inside_scans.rs` | The TODO of invariant 3 with real executors: wakers of tokio tasks run while a scan holds the map-wide mutex. Harmless with tokio's wakers; an executor that polls inside `wake()` deadlocks the cache. Run with `--release -- --nocapture`, one test at a time. | The four tests that expect no waker inside a scan fail; the tokio ones print how often it happened, the inline-executor ones hang within a fraction of a second. |
| `repro/key_with_interior_mutability.rs` | A key whose `Hash`/`Eq` changes through `Guard::key()` makes the guard's cleanup remove the entry of another key, which can then be locked twice. A user error, but one the map does not notice. | Fails with `MUTUAL EXCLUSION BROKEN` without `slow_assertions`; with `--all-features` the invariant-2 check catches it. |

## Patches

All of them apply to `5e4e2c2` with `git apply`. `Cargo.lock` is not part of the patches; cargo adds
the new dev-dependencies on the first build.

| File | What it is |
|---|---|
| `fix-lock_all_unlocked.patch` | Candidate fix for the hang above: `lock_all_unlocked` collects what the guards are made of and creates the guards after it has released the map-wide mutex, like `_lock_up_to_n_first_unlocked_entries` already does. With it, `cargo test --all-features`, `cargo test --no-default-features` and `cargo clippy --all-features --all-targets -- -D warnings` pass, and so does the reproduction. |
| `runtime-invariant-checks-prototype.patch` | Debug-only runtime checks for the invariants that `slow_assertions` does not check today (rules 2A and 2C, invariant 3, no re-entrance on the map-wide mutex, entry identity, guard pairing, exactness of the reference-count decisions), plus a multi-threaded stress test with independent oracles. The checks only record and count; they never panic. |
| `loom-prototype.patch` | Model checking of the real map code with loom 0.7 behind `--cfg lockable_loom`. Run: `RUSTFLAGS="--cfg lockable_loom" cargo test --release --features slow_assertions --test loom -- --test-threads=1` (26 tests, about 16 s after the build). The four seeded bugs it was measured against are in `loom-mutations/`. |
| `shuttle-prototype.patch` | Schedule exploration of the real map code with Shuttle 0.9 behind `--cfg shuttle`. Run: `RUSTFLAGS="--cfg shuttle" cargo test --release --lib --all-features` (70 tests, about 20 s after the build). The four seeded bugs are in `mutations/`. |

The remaining material (the abstract model, the Miri harness, the tests that pin the tokio behaviour the
crate relies on, and the proposed invariant list) is added when those runs have finished.
