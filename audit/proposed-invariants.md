# A set of invariants that the guarantees follow from

The comment on `LockableMapImpl::entries` (`src/lockable_map_impl.rs:68-97` at `5e4e2c2`) lists three
invariants: 1 (every key is locked at most once), 2 with its rules 2A-2C (no entry without a value unless
somebody references it), and 3 (no entry gets unlocked under `entries` while somebody may wait for it).

That list is the goal (1), the state invariant behind "no leftover entries" (2), and a rule against one way
to deadlock (3). Mutual exclusion does not follow from it. Invariant 2 keeps an entry without a value from
staying in the map when nobody references it. Mutual exclusion rests on the other direction: an entry
*stays* in the map for as long as somebody references it. Nothing in 2, 2A-2C or 3 says so; the code says it
in two assert messages. The abstract model in `model/` shows what happens without it: if an entry can leave
the map while somebody else references it (removed, or replaced by a new one), two guards for one key exist
after 9 to 12 steps. With the second `num_replicas()` check of `_unlock` removed, the shortest way there
takes 9 steps, and on it invariant 2 holds in every state and no assert fires, so `slow_assertions` stays
silent on that schedule (`cargo run --release -- check core 2 1 --mutant MUT-A` in `model/` prints it).
Other schedules of the same bug do hit an assert, after 8 steps.

Below is a list that the guarantees do follow from, with what each item is in today's comment and whether the
code at `5e4e2c2` keeps it. Line numbers are `src/lockable_map_impl.rs` unless a file is named.

## What is to be guaranteed

These are theorems, not invariants. Today's invariant 1 is G1.

| | Guarantee |
|---|---|
| G1 | **Mutual exclusion.** At most one `Guard` exists per key at any time, whether or not the key has a value. |
| G2 | **A guard is about the map's entry.** While a `Guard` or a waiting lock request for a key exists, the map has an entry for that key and it is the one the guard has locked, or the request waits for. What a guard inserts or removes is what the next guard sees. |
| G3 | **No leftover entries.** Once all guards, lock futures and streams are gone, the map has exactly the entries that have a value. |
| G4 | **The map itself doesn't deadlock.** A thread that holds `entries` gives it up without waiting for anybody. Every deadlock is one between the user's own guards, lock requests and streams: a lock request or a stream that tokio has handed a lock to holds that lock until it gets polled or dropped. |
| G5 | **Cancellation safety.** Dropping a lock future or a stream at any await point keeps all invariants and gives up what it had: no entry stays locked or referenced. |
| G6 | **Fail-stop on panics.** If code that the map calls panics, the panic reaches the caller, and either all invariants still hold or `entries` is poisoned and every later call panics. Nothing hangs. |

## State invariants

They hold whenever `entries` isn't locked (and isn't poisoned).

| | Invariant | In today's comment | At `5e4e2c2` |
|---|---|---|---|
| S1 | **Entry identity.** Every `ReplicaArc` points to the entry that the map has under the key it was looked up with, which is the key of its `EntryHandle`. Put differently: the map never removes or replaces an entry that somebody references. | Missing. Only the assert messages at :675 and :711 say it. | Holds, given A1 and A2. The asserts check that *an* entry was removed, not that it was this one. |
| S2 | **No entry without a value unless somebody references it.** An entry whose value is `None` has a `ReplicaArc`. | Invariant 2 | Holds on every path that doesn't panic. Checked by `slow_assertions`. |
| S3 | **Who holds or waits for an entry references it.** tokio's guard and tokio's lock future each hold a clone of the entry's `Arc`. So under `entries`, an entry that nobody else references is unlocked, nobody waits for it, a `try_lock` on it succeeds, and unlocking it wakes nobody. | Missing as an invariant. The exception of 3 and comments at :702 and :776 use it. | Holds: only a `ReplicaArc` has lock functions (`src/utils/primary_arc.rs`). The one place that locks an entry without one, `PrimaryArc::is_locked`, does it for a moment under `entries`. The cleanup (:705) and the check of invariant 2 (:1094) lock through their `ReplicaArc` without a clone for tokio, also for a moment under `entries`. |
| S4 | **Reference accounting.** The strong count of an entry is 1 for the map, plus its `ReplicaArc`s, plus the clones that tokio holds: one per guard and one per lock request that has been polled. So a `Guard` is two references, a waiting lock request two, an `EntryHandle` on its own one. Each of tokio's clones was made from a `ReplicaArc` by its owner, and outside of `entries` it doesn't outlive that `ReplicaArc`. So under `entries`, "nobody else references this entry" is exactly "the count is my own references plus one", and it stays true or false until `entries` is unlocked. | The exception in 2A, with a stronger claim that isn't true (see below). The numbers are the constants at :661, :701, :794 and :810. | Holds. |
| S5 | **Guards are well-formed.** The tokio guard in a `Guard` is the lock of the entry that its `EntryHandle` points to. | Missing. A precondition in the docs of `_make_guard` and `EntryHandle::into_guard`. | Holds. Not checked. |
| S6 | **A value is only read or changed by who holds the lock of its entry**, and it only changes between `Some` and `None` through a `Guard`. | Missing | Holds by the types: the value is inside the tokio mutex. |
| S7 | **Who has an entry locked.** A `Guard`; a lock request that tokio handed the lock to and that hasn't been polled since, including the ones inside a `lock_all_entries` stream; and for a moment, a thread that holds `entries` (the scans, the cleanup, `assert_invariant`). Nobody else. | Missing. The comment at :406-409 and the docs at :612 rely on it. | Two more cases exist. The stream locks an entry without a value for a moment *outside* of `entries` (:1016-1025), which `try_lock` of another thread can see. And since tokio 1.54, a lock request for an unlocked entry that gets polled in a task without budget returns `Pending` with the lock taken (:495). Both are cancel-safe and neither breaks G1-G6. |

## Rules

The rules are how the code keeps the state invariants.

| | Rule | In today's comment | At `5e4e2c2` |
|---|---|---|---|
| R1 | A `ReplicaArc` is only made from the `PrimaryArc` in the map, while `entries` is locked. It can't be cloned. | 2A | Holds (:385, :391, :561, :782, :1002; the check of invariant 2 at :1093; a helper for tests at :156). |
| R2 | Whoever puts an entry without a value into the map, or takes the value out of an entry, has a `ReplicaArc` for it at that time. | 2B, which only covers new entries. `Guard::remove` is the other way an entry gets to be `None`. | Holds (:387-397, S5 + S6). |
| R3 | A `ReplicaArc` is only dropped while `entries` is locked, and whoever drops it then removes the entry if nobody else references it and it has no value. Exceptions: (a) the `ReplicaArc` was made for an entry that was in the map already, under the same lock on `entries`, and its owner didn't change the value; (b) the map is poisoned and the thread is unwinding; (c) the map is owned (`into_entries_unordered`). | 2C. Its exception also allows dropping the `ReplicaArc` of an entry that was *inserted* under the same lock, which would leave that entry behind, and (b) and (c) aren't mentioned. | Holds at every site. The sites that use (a) are :421, :572-593 and :787-811, all for entries that existed before, and the check of invariant 2 (:1093-1101). |
| R4 | An entry is only removed while `entries` is locked, by the owner of the last reference to it, if it has no value. An entry is only inserted if the key has none. Entries are never replaced. | Missing | Holds (:672 after the check at :666, :708 after :701; `get_or_insert_none`). |
| R5 | **`entries` is a leaf lock.** A thread that holds `entries` doesn't (a) unlock an entry that somebody else references, (b) drop a `Guard`, an `EntryHandle`, a lock future or a stream of this map, also not by unwinding, (c) wait for anything: entries are only try-locked, and `entries` is never held over an `.await`, (d) run code that isn't the map's, except `K::hash`, `K::eq`, `K::clone` and `K::drop`, which can panic, so (b) has to hold at each of their calls. | (a) is invariant 3. (b) is in the docs of `EntryHandle` and in comments at :521, :573 and :762. (c) and (d) are missing; the panic message of `_entries` claims that no user code runs under `entries`, which isn't true. | (a) is broken in both scans, as the TODO says (:562-593, :779-811). (b) is broken in `lock_all_unlocked` (:565-570): if `K::clone` panics, the guards made so far get dropped under `entries`, and the thread deadlocks with itself. (c) holds. (d) is broken where (a) is, by the wakers, and with `--cfg tokio_unstable` and tokio's `tracing` feature, tokio calls the tracing subscriber from `try_lock` and unlock under `entries`. |
| R6 | **Lock requests are cancel-safe by how they are built.** At every `.await`, and whenever user code runs outside of `entries`, each `ReplicaArc` is in an `EntryHandle` or a `Guard`, and a tokio lock future borrows the `ReplicaArc` it waits with, so it gets dropped first. | Missing as a rule. 2C recommends the `EntryHandle`. | Holds. The await points are :281 (which :483 and :537 wait for), :495 and :643. |
| R7 | **A panic under `entries` makes the map unusable.** Every later call panics, and a guard that gets dropped while its thread unwinds skips its cleanup. This is what allows `K`'s methods to panic under `entries`. | In the docs of `_entries_for_drop`. Not among the invariants. | Holds if the thread wasn't unwinding already when it locked `entries`. std only poisons a mutex in that case. A map call that runs while its thread unwinds from another panic (in a destructor that catches the second panic) and panics in `K::hash` under `entries` leaves an entry without a value and without a reference behind, or an LRU node that isn't in its hash map, and the map keeps working (`tests/l7_audit.rs` in `tests-panics-in-user-code.patch`). With `slow_assertions`, `_entries_for_drop` checks invariant 2 while the thread unwinds (:186), which turns a broken invariant into an abort of the process. |

## What the map assumes about other code

| | Assumption | In today's comment | At `5e4e2c2` |
|---|---|---|---|
| A1 | **Keys.** `Hash` and `Eq` of a key are deterministic and never change, also not through the `&K` that `Guard::key()` hands out, and a clone is equal to its original. `K`'s methods don't call into the map and don't wait for a thread that does. | Missing | Not checked. With a key that breaks it, a guard's cleanup removes the entry of another key, and that key can then be locked twice (`repro/key_with_interior_mutability.rs`). Comparing the address of the removed entry with the guard's own would turn that into a panic. |
| A2 | **`MapLike`.** `get_or_insert_none` returns the entry that the key has, or inserts a new one that nobody has seen yet. `remove` removes the entry of that key and nothing else. The iterators return each entry with its own key. Nothing else adds, removes or replaces entries, and the methods call no code of the user but `K`'s. | Missing. The trait in `src/map_like.rs` says none of it. | Holds for both implementations (`LruCache::unbounded` never evicts). Checked against a model in `tests-backends-and-limits.patch`. |
| A3 | **tokio's mutex.** It is exclusive. `try_lock` only fails if the lock is held or was handed to a waiting request. Unlocking hands the lock to the request that waited longest and calls its waker on the unlocking thread, and without a waiting request it calls no user code. A guard and a lock future hold one clone of the `Arc` each and drop it after they have unlocked or left the queue. A lock future that gets dropped hands on a lock that it was given. | In invariant 3 and in comments | Pinned by `tests/audit_l5_tokio_facts.rs` in `tests-tokio-and-futures-assumptions.patch`, for tokio 1.45.0, 1.53.3 and 1.54.1. "No user code" isn't true with `tokio_unstable` and `tracing`, see R5 (d). |
| A4 | **Wakers**, for as long as R5 (a) is broken: the waker of a task that waits for an entry only schedules the task. It doesn't poll or drop the task, it doesn't block, and it doesn't panic. | The TODO of invariant 3 says what happens otherwise. | True for tokio's and `futures`' wakers. An executor that polls inside `wake()` deadlocks the map within milliseconds (`repro/wakers_run_inside_scans.rs`). |
| A5 | **No leaks.** Guards, lock futures and streams get dropped. | In `into_entries_unordered` | A leaked one keeps its entry locked or referenced forever. `FuturesUnordered` leaks the futures it hasn't dropped yet if dropping one of them panics. So a stream that waits for two or more entries and gets dropped leaves entries locked for good, without poisoning the map, if a waker panics when it gets handed the lock, or if `K::drop` panics. |

## How the guarantees follow

- **G1** Two guards for one key hold the locks of the entries their `ReplicaArc`s point to (S5). Both are the
  entry that the map has for that key (S1, A1, A2). So they hold the same tokio mutex, which is exclusive (A3).
  S1 holds when a `ReplicaArc` is made (R1: from the entry in the map, under the key that was just looked up)
  and is kept by R4: an entry only leaves the map when nobody else references it, which the remover decides
  exactly (S4) and which can't change while it holds `entries` (R1, R3). "Even if the key has no value": the
  first lock request inserts an entry without a value (R2), and S1 keeps it there.
- **G2** S1 and S5, for guards and for waiting lock requests. Values only change under the lock (S6), and an
  entry is never replaced (R4).
- **G3** S2 by induction over the critical sections of `entries`: an entry without a value comes with a
  reference (R2), and the last reference to go removes it (R3), which it may decide by looking at the value
  because nobody else can have it locked then (S3). Every reference does go when its guard or request gets
  dropped (R6, A5).
- **G4** The map never waits for an entry while it holds `entries` (R5 c), and nothing that runs under
  `entries` locks `entries` again or waits (R5 a, b, d, with A1). So `entries` is a leaf in the lock order.
- **G5** R6: the only things that live across an `.await` are an `EntryHandle` with a tokio lock future
  next to it, or the user's `on_evict` future with its guards. Dropping them runs the cleanup of R3, and
  tokio hands on a lock that the future was given already (A3).
- **G6** A panic outside of `entries` (`on_evict`, a waker that an unlock outside of `entries` calls) leaves
  the cleanup to the `EntryHandle`s, which keeps the invariants. A panic under `entries` makes the map
  unusable (R7), if the unwinding gets to the lock on `entries` without locking it again, which is R5 (b).

## What today's comment says that isn't accurate

- **2A**, "That clone only exists next to the `ReplicaArc` it was made from [...]: it gets dropped before
  that `ReplicaArc`". Three aggregates drop the `ReplicaArc` first: the tuple `(key, replica, guard)` at
  :786 if a panic unwinds through it, `LockedEntry`, and `LoadOrInsertMutexResult::Inserted`. All three only
  exist under `entries` or until the guard is made right after, so nothing depends on it. What the code needs
  is the weaker S4: *outside of `entries`*, the clone doesn't outlive the `ReplicaArc`.
- **2C**, the exception. See R3.
- **3** is one case of R5. The case that has caused a deadlock that is in the code today is (b), not (a).
- **`_entries`** panics with "there shouldn't be any user code running while this lock is held". `K::hash`,
  `K::eq`, `K::clone` and `K::drop` run under it, and so do the wakers of the TODO.
- **`_try_lock_mutex_for_key`** (:406-409), "it only returns `None` if somebody really holds the entry". The
  stream of `lock_all_entries` locks an entry without a value for a moment, outside of `entries` (:1016-1025),
  and `try_lock` returns `None` for that key in that moment. The docs of `lock_all_entries` (:612) say that
  the stream only locks an entry when it returns it.

## Not covered here

The limits. Whether a locking call may go over `max_entries` and which entries `on_evict` gets is decided
under the same lock on `entries` as the lookup of the key, and it rests on something that `on_evict` has to
do: remove the entries it gets and drop their guards before it returns. If the guards live on, the entries
still count, and the call goes on handing out further entries until none are left. See
`tests/l8_limit_claims.rs` in `tests-backends-and-limits.patch`.
