# A set of invariants that the guarantees follow from

The comment on `LockableMapImpl::entries` (`src/lockable_map_impl.rs:68-97` at `5e4e2c2`) lists three
invariants: 1 (every key is locked at most once), 2 with its rules 2A-2C (no entry without a value unless
somebody references it), and 3 (no entry gets unlocked under `entries` while somebody may wait for it).

That list is the goal (1), the state invariant behind "no leftover entries" (2), and a rule against one way
to deadlock (3). 1 can't be derived from 2 and 3. Invariant 2 keeps an entry without a value from staying in
the map when nobody references it. Mutual exclusion needs the other direction: an entry *stays* in the map,
as the entry of its key, for as long as somebody references it. Nothing in 2, 2A-2C or 3 says so. The code
says it in comments outside of the list (:41-42, :146, :686-687, `src/lockable_hash_map.rs:88-89`) and in two
assert messages. The abstract model in `model/` shows that it doesn't follow: a variant of the protocol that
replaces an entry while somebody else references it never breaks 2 or 3, and it has two lock owners for one
key after 7 steps (`cargo run --release -- check core 3 1 --mutant P3-replace-entry` in `model/`; 9 steps
with two actors, 12 for the variant that removes such an entry). With the second `num_replicas()` check of
`_unlock` removed, the shortest way to two lock owners takes 9 steps, and on it invariant 2 holds in every
state and none of the asserts of `lockable_map_impl.rs` fires, so the checks that `slow_assertions` adds
there stay silent on that schedule (`check core 2 1 --mutant MUT-A` prints it). Other schedules of the same
bug do hit an assert, after 8 steps.

Mutual exclusion also needs things that the list doesn't mention: that a guard is built around the lock of
its own entry, what the map expects of keys and of the map behind it, and what a panic leaves behind. About
wakers, the body of invariant 3 says what a waker may do, and its TODO says where the code still calls wakers
under `entries`. What the map has to expect of wakers because of that is A4 below. It belongs to the other
guarantees: no deadlocks, and what happens after a panic.

Below is a list that the guarantees do follow from, with what each item is in today's comment and whether the
code at `5e4e2c2` keeps it. Line numbers are `src/lockable_map_impl.rs` unless a file is named.

## What is to be guaranteed

These are theorems, not invariants. Today's invariant 1 is G1.

| | Guarantee | At `5e4e2c2` |
|---|---|---|
| G1 | **Mutual exclusion.** At most one `Guard` exists per key at any time, whether or not the key has a value. | Holds, given A1. Not in the corner of R7. |
| G2 | **A guard is about the map's entry.** While a `Guard` or a waiting lock request for a key exists, the map has an entry for that key and it is the one the guard has locked, or the request waits for. What a guard inserts or removes is what the next guard sees. | As G1. And not after a panic of `K::hash` in a rehash, whichever thread it happens on: the map has then lost entries that guards and waiting requests still reference (A2). Outside of the corner of R7, it is unusable by then. |
| G3 | **No leftover entries.** Once all guards, lock futures and streams are gone, the map has exactly the entries that have a value. | Holds if nothing panics. See R9 and R7 for what a panic can leave behind. |
| G4 | **The map itself doesn't deadlock.** A thread that holds `entries` gives it up without waiting for anybody. Every other wait is for an entry that a guard, a lock request or a stream of the user has locked: a lock request that has the lock keeps it until it has returned its guard or gets dropped, and so does a stream. | Broken, see R5. A locking call with a `SoftLimit` hangs if its `on_evict` closure owns a guard, a waiting lock request or a waiting stream of the map, and it leaves `entries` locked for good if a destructor in that closure panics. `lock_all_unlocked` hangs if `K::clone` panics after the scan has made its first guard. A locking call on a `LockableHashMap` hangs if `K::hash` panics in a rehash and a value that the hash table then drops uses the map in its destructor. Both scans can hang with a waker that does more than A4 allows. With `tokio_unstable` and tokio's `tracing` feature, a tracing subscriber that uses the map would be one more (not run). |
| G5 | **Cancellation safety.** Dropping a lock future or a stream at any await point keeps all invariants and gives up what it had: no entry stays locked or referenced. | Holds unless dropping one of a stream's lock requests panics (R9). |
| G6 | **Fail-stop on panics.** If code that the map calls panics, the panic reaches the caller, and either all invariants still hold, or the map is unusable from then on (R7). Nothing hangs: a lock request that waits at that time gets the lock or panics. | Broken. Lock requests wait forever behind a stream whose drop panicked (R9). Three panics end in a hang (R5 b, d): the one of `K::clone` in `lock_all_unlocked`, for the second or a later entry, never reaches the caller; neither does one of `K::hash` in a rehash of a `LockableHashMap`, if a value that the hash table then drops uses the map in its destructor; and after one in a destructor of an `on_evict` closure, every later call hangs. And in the corner of R7, the map goes on working in a broken state. |

## State invariants

They hold from the creation of the map until a panic under `entries` (R7 says what holds after that), at all
times, except for the entry that a thread that holds `entries` is working on.

| | Invariant | In today's comment | At `5e4e2c2` |
|---|---|---|---|
| S1 | **Entry identity.** Every `ReplicaArc` points to the entry that the map has under the key that it was looked up with, and that key is the key of the `EntryHandle` or `Guard` that it is in. Put differently: the map never removes or replaces an entry that somebody else references. | Missing from the list. Comments at :41-42, :146, :686-687 and `src/lockable_hash_map.rs:88-89` say it, and the assert messages at :675 and :711. | Holds, given A1 and A2. The asserts check that *an* entry was removed, not that it was this one. |
| S2 | **No entry without a value unless somebody references it.** An entry whose value is `None` has a `ReplicaArc`. | Invariant 2 | Holds on every path that doesn't panic. Checked by `slow_assertions`. |
| S3 | **Who holds or waits for an entry references it.** Under `entries`, an entry that nobody else references is unlocked, nobody waits for it, a `try_lock` on it succeeds, and unlocking it wakes nobody. This follows from S4 and A3. | Missing as an invariant. The exception of 3 and comments at :702 and :776 use it. | Holds: only a `ReplicaArc` has lock functions (`src/utils/primary_arc.rs`). The one place that locks an entry without one, `PrimaryArc::is_locked`, does it for a moment under `entries`. The cleanup (:705) and the check of invariant 2 (:1094) lock through their `ReplicaArc` without a clone for tokio, for a moment, under `entries` or on the owned map. |
| S4 | **Reference accounting.** The strong count of an entry is 1 for the map, plus its `ReplicaArc`s, plus the clones that tokio holds: one per guard and one per lock request that has been polled. So a `Guard` is two references, a waiting lock request two, an `EntryHandle` on its own one. Each of tokio's clones was made from a `ReplicaArc` by its owner, and outside of `entries` it doesn't outlive that `ReplicaArc`. So under `entries`, "nobody else references this entry" is exactly "the count is my own references plus one", and it stays true or false until `entries` is unlocked. | The exception in 2A, with a stronger claim that isn't true under `entries` (see below). The numbers are the constants at :661, :701, :794 and :810. | Holds. |
| S5 | **Guards are well-formed.** The tokio guard in a `Guard` is the lock of the entry that its `EntryHandle` points to. | Missing. A precondition in the docs of `_make_guard` (:429) and `EntryHandle::into_guard` (:897). | Holds, by R8. Not checked. |
| S6 | **A value is only read by who has its entry locked or owns the map, and it only changes through a `Guard`.** The scans, the cleanup, the stream and the check of invariant 2 lock entries and only look. | Missing | The first half holds by the types: the value is inside the tokio mutex. The second half holds by reading: the field is `pub(super)` (:43), nothing in `lockable_map_impl.rs` assigns it, and `_unlock` hands a value that is there to `LockableMapConfig::on_unlock` (:654) when its guard gets dropped. |
| S7 | **Who has an entry locked.** A `Guard`, and for a few instructions before it exists, the tokio guard that it is made of. A lock request that has the lock and hasn't returned its guard yet: tokio handed it the lock, or it took the free lock when it got polled in a task without budget (tokio 1.54.1 does that, 1.53.3 and 1.45.0 don't). It keeps the lock until it gets polled in a task with budget or dropped. That includes the requests inside a `lock_all_entries` stream, which returns one entry per poll. And for a moment, a thread that holds `entries` (the scans, the cleanup, the check of invariant 2). Nobody else. | Missing. The comment at :406-409 and the docs at :612 rely on a shorter list. Comments at :619-620 and :1029-1031 mention the budget. | Holds as stated here. One case isn't obvious: the stream locks an entry for a moment *outside* of `entries`, as a `Guard` that it drops again if the entry has no value (:1016-1025), and a `try_lock` of another thread can see that. |

## Rules

The rules are how the code keeps the state invariants.

| | Rule | In today's comment | At `5e4e2c2` |
|---|---|---|---|
| R1 | A `ReplicaArc` is only made from the `PrimaryArc` in the map, while `entries` is locked or on the owned map. It can't be cloned. | 2A | Holds (:385, :391, :561, :782, :1002; the check of invariant 2 at :1093, which also runs on the owned map, :726; a helper for tests at :156). |
| R2 | Whoever puts an entry without a value into the map, or takes the value out of an entry, has a `ReplicaArc` for it at that time. | 2B, which only covers new entries. `Guard::remove` is the other way an entry gets to be `None`. | Holds (:387-397, S5 + S6). |
| R3 | A `ReplicaArc` is only dropped while `entries` is locked, and whoever drops it then removes the entry if nobody else references it and it has no value. Exceptions: (a) the `ReplicaArc` was made for an entry that was in the map already, under the same lock on `entries`, and its owner didn't change the value; (b) the map is poisoned and the thread is unwinding; (c) the map is owned (`into_entries_unordered`). | 2C. Its exception also allows dropping the `ReplicaArc` of an entry that was *inserted* under the same lock, which would leave that entry behind, and (b) and (c) aren't mentioned. | Holds at every site outside of tests. The sites that use (a) are :421, :572-593 and :787-811, all for entries that existed before, the check of invariant 2 (:1093-1101), and what the unwinding drops if `K::hash`, `K::eq` or `K::clone` panics in a scan (the `ReplicaArc` of :561, the tuples of :786). The helper for tests at :154-158 calls `key.clone()` outside of `entries` while its `ReplicaArc` isn't in an `EntryHandle` yet. |
| R4 | An entry is only removed while `entries` is locked, by the owner of the last reference to it, if it has no value, or from the owned map. An entry is only inserted if the key has none. Entries are never replaced. | Missing | Holds in the map's own code (:672 after the check at :666, :708 after :701; `get_or_insert_none`; :736-743 on the owned map). The hash table behind it removes entries on its own if `K::hash` panics in a rehash, see A2. |
| R5 | **`entries` is a leaf lock.** A thread that holds `entries` doesn't (a) unlock an entry that somebody else references, (b) drop a `Guard`, an `EntryHandle`, a lock future or a stream of this map, also not by unwinding, (c) wait for anything: entries are only try-locked, and `entries` is never held over an `.await`, (d) run code that isn't the map's, except `K::hash`, `K::eq`, `K::clone` and `K::drop`, which can panic, so (b) has to hold at each of their calls. | (a) is invariant 3. (b) is in the docs of `EntryHandle` and in comments at :521, :573 and :762. Of (c), :59-60 say that `entries` is never held over an `.await`; that entries are only try-locked under it is missing. (d) is missing, and the panic message of `_entries` claims that no user code runs under `entries`. | (a) is broken in both scans, as the TODO says (:562-593, :779-811). (b) is broken in `lock_all_unlocked` (:565-570): if `K::clone` panics, the guards made so far get dropped under `entries`, and the thread deadlocks with itself (`repro/panic_in_key_clone_during_lock_entries_unlocked.rs`). (b) and (d) are broken in `_lock_entries_for_key_sync` and `_lock_entries_for_key_async` (:305-371, :217-284): a locking call with a `SoftLimit` that doesn't end with an error drops the caller's `on_evict` closure, with everything the closure owns, while it holds the lock on `entries` that it returns. A guard, a waiting lock request or a stream that waits for an entry in there deadlocks the thread with itself. (A request or a stream that hasn't been polled yet holds nothing of the map, and neither does a stream that is finished.) A destructor that panics in there leaves `entries` locked for good, because Rust doesn't drop the value of a match arm, here the lock, when a destructor of the arm's variables panics (`repro/on_evict_closure_dropped_under_the_map_wide_mutex.rs`). (c) holds. (d) is also broken where (a) is, by the wakers; by `V::drop`, when the hash table of a `LockableHashMap` drops entries after a panic in a rehash (A2), where a destructor that uses the map deadlocks the thread with itself (`repro/value_dropped_under_the_map_wide_mutex_after_a_rehash_panic.rs`); and with `--cfg tokio_unstable` and tokio's `tracing` feature, by the tracing subscriber, which tokio calls from `try_lock` and from unlock, and when an entry's mutex is created or dropped. |
| R6 | **Lock requests are cancel-safe by how they are built.** At every `.await`, and whenever user code runs outside of `entries`, each `ReplicaArc` is in an `EntryHandle` or a `Guard`, and a tokio lock future borrows the `ReplicaArc` it waits with, so it gets dropped first. | Missing as a rule. 2C recommends the `EntryHandle`. | Holds. The await points are :281 (which :483 and :537 wait for), :495 and :643. For a few instructions after a locking call has unlocked `entries`, its `ReplicaArc` isn't in an `EntryHandle` yet (:452-466, :486-500, :518-522, :540-544). No user code runs there. |
| R7 | **A panic under `entries` makes the map unusable.** `entries` is poisoned, and every call that locks it panics from then on: locking calls, scans, `lock_all_entries`, the functions that count or list the entries, `into_entries_unordered`, and the cleanup of a guard or lock request that gets dropped on a thread that isn't unwinding, after it has unlocked its entry. On a thread that is unwinding, the cleanup is skipped. Nothing makes a `ReplicaArc` anymore, and nothing changes which entries the map has after the panic. The panic itself can have taken entries out of the map that somebody references (a rehash, A2), so S1 as it is stated ends there. What G1 needs of it goes on holding: all `ReplicaArc`s of a key point to one entry, the one that the map had for the key when they were made. So does S5. Lock requests that are waiting still get their locks and return guards, and guards can still read and change values. This is what allows `K`'s methods to panic under `entries`. | In the docs of `_entries_for_drop` and of `EntryHandle` (:839). Not among the invariants. | Holds if the thread wasn't unwinding already when it locked `entries`, and if the unwinding gets to drop the lock (R5 b, d). std only poisons a mutex in the first case. The corner: a map call that runs while its thread unwinds from another panic (in a destructor that catches the second panic) and panics in `K::hash` or `K::eq` under `entries`. The map goes on working with what the panic left: an entry without a value and without a reference, an LRU node that isn't in its hash map, or an entry that a limit only evicts if a scan finds it referenced and unlocked, in a race with a call for its key (`tests/l7_audit.rs` in `tests-panics-in-user-code.patch`, where it is `K::hash` that panics), or, if the panic came out of a rehash (A2), without the entries that the hash table dropped. Keys that guards exist for can then be locked a second time, with both map types, also with `slow_assertions` (`repro/key_hash_panics_in_a_rehash_while_the_thread_unwinds.rs`). With `slow_assertions`, `_entries_for_drop` checks invariant 2 while the thread unwinds (:186), which turns a broken invariant into an abort of the process. |
| R8 | **A reference stays with what it was looked up with.** A `ReplicaArc` goes into an `EntryHandle` or a `Guard` together with the key that it was looked up under, or a clone of that key, and with the map that it was looked up in. A tokio guard or lock future is only combined with the `EntryHandle` whose `ReplicaArc` it was made from. | Missing. Preconditions in the docs of `_make_guard` (:429) and `EntryHandle::into_guard` (:897). | Holds, by reading each site (:436, :459-466, :493-500, :522, :544, :565-570, :643-644, :819, :891-892, :1009; in tests :158 and :1300). Not checked. |
| R9 | **A stream that gets dropped drops all of its lock requests**, also if dropping one of them panics. | Missing | Broken. The stream keeps its requests in a `FuturesUnordered` and has no `Drop` of its own (:938-946). If dropping one request panics, `FuturesUnordered` leaks the ones it hasn't dropped yet (A6), with their places in line and the locks that they have or get. Dropping a request panics if the map is poisoned and the thread isn't unwinding (intended, :839), which goes for every stream that waits for several entries on a poisoned map; if `K::hash` or `K::eq` panics in its cleanup (:708); if `K::drop` panics; or if the waker of the next request in line panics. Whoever is in line behind a leaked request waits forever (`repro/requests_behind_a_dropped_stream_wait_forever.rs`). |
| R10 | **The stream polls what it waits for, or wakes its task.** When it returns `Pending`, it has polled each of its lock requests since that request was put in or last woken, or its task has been woken to poll it again. | Comments at :967-969 and :985-986, without the second half | Holds: after the stream has put a request in (:1033), its loop polls `waiting` (:972-973) before it can return. `FuturesUnordered` can end that poll before it has polled every request, and wakes the task then (A6). That happens when two of the stream's requests have their locks and the task has no budget, if tokio wakes the task during that poll and not after it. tokio 1.54.1 does that where the thread that polls isn't running the scheduler of a runtime at that time (`context::defer` in its `runtime/context.rs`), for example in the root future of `Runtime::block_on` of a multi-thread runtime (so in the body of `#[tokio::main]`) and in `Handle::block_on`. It doesn't in a `tokio::spawn` task, or in the root future of the `Runtime::block_on` that drives a current-thread runtime. A request that the stream has just put in then gets in line for its entry on a later poll. |

## What the map assumes about other code

| | Assumption | In today's comment | At `5e4e2c2` |
|---|---|---|---|
| A1 | **Keys.** `Hash` and `Eq` of a key are what a hash map asks for: equal keys hash equally, and `Eq` is an equivalence relation. They are deterministic and never change, also not through the `&K` that `Guard::key()` hands out, and a clone is equal to its original. `K`'s methods don't call into the map and don't wait for a thread that does. They may panic (R7). | Missing | Not checked. With a key that breaks it, a guard's cleanup removes the entry of another key, and that key can then be locked twice (`repro/key_with_interior_mutability.rs`), or two equal keys get an entry each. Comparing the address of the removed entry with the guard's own would turn the first into a panic. |
| A2 | **`MapLike`.** `get_or_insert_none` returns the entry that the key has, or inserts a new one that nobody has seen yet. `peek` returns the entry that the key has. `remove` removes the entry of that key and nothing else. The iterators return each entry with its own key. Nothing else adds, removes or replaces entries, also not if a method panics in `K`'s code, and the methods call no code of the user but `K`'s. | Missing. The trait in `src/map_like.rs` says none of it. | Holds for both implementations (`LruCache::unbounded` never evicts) as long as neither `K::hash` nor `K::eq` panics. That much is checked against a model in `tests-backends-and-limits.patch`, with keys that don't panic. A panic of `K::hash` breaks it in three places, a panic of `K::eq` in the last two. In a rehash: when a hash table has collected enough slots of removed entries, an insert rehashes it in place, and if `K::hash` panics in there, hashbrown drops the entries that it hasn't rehashed yet, whether or not somebody references them. With `LockableHashMap`, the values of the unreferenced ones get dropped with them, under `entries`. In the insert of `LruCache::get_or_insert` (its second hash of the key, or a comparison with another key), which leaves a node in the LRU list that the hash map doesn't have: once another entry has been used after that, the iterators return a key that `peek` doesn't find, and leave out the entry that was used last. And in the lookup of the hash map's `eviction_order` (its hash of the key, or a comparison), which loses the item of an entry: the eviction order then returns that entry only while somebody else references it (`src/l8_panic_in_key.rs` in the same patch, for both methods). All three normally poison `entries` (R7). |
| A3 | **tokio's mutex.** It is exclusive. `try_lock` only fails if a guard or a lock request has the lock (S7). Unlocking hands the lock to the request that waited longest and calls its waker on the unlocking thread, and without a waiting request it calls no user code. A request that has the lock returns its guard when it gets polled in a task with budget. Polled in a task without budget, it stays pending and keeps the lock, and tokio wakes the task again, during that poll or once the task has yielded. A guard and a lock future hold one clone of the `Arc` each and drop it after they have unlocked or left the queue. A lock future that gets dropped hands on a lock that it has. | In invariant 3 and in comments | Pinned by `tests/audit_l5_tokio_facts.rs` in `tests-tokio-and-futures-assumptions.patch`, for tokio 1.45.0, 1.53.3 and 1.54.1. The sentence about a poll without budget is pinned for a request that was handed the lock, in all three. "No user code" isn't true with `tokio_unstable` and `tracing`, see R5 (d). |
| A4 | **Wakers.** The waker of a task that waits for an entry doesn't panic, and neither does its `clone`. For as long as R5 (a) is broken, it also only schedules the task: it doesn't poll or drop the task and it doesn't block. Its `clone` doesn't wait for a thread that uses the map either: tokio calls it while it holds the lock of the entry's wait list, which an unlock needs. | The body of invariant 3 (:88-90) says what a waker may do. The TODO says where the code still relies on this. | True for tokio's and `futures`' wakers. An executor that polls inside `wake()` deadlocks the map within milliseconds (`repro/wakers_run_inside_scans.rs`). A waker that panics when a request that is being dropped passes its lock on is one of the triggers of R9. |
| A5 | **No leaks.** The user drops guards, lock futures and streams and doesn't leak them. | In `into_entries_unordered` | A leaked one keeps its entry locked or referenced forever. |
| A6 | **`FuturesUnordered`.** When it gets polled, it polls the futures that were put in or whose waker was called since they were last polled. It can stop before it has polled all of them, after two futures that woke themselves while they got polled: then it has woken the task that polled it, and it goes on with the rest on later polls. It passes wake-ups on to the task that polled it. When it gets dropped, it drops the futures it has, unless dropping one of them panics: then it leaks the others. | Missing | Pinned by the same test file as A3, for futures-util 0.3.34 (`Cargo.toml` allows any 0.3). Going by its code, it also stops early, with the same wake, while another thread is in the middle of waking one of its futures. That wasn't run. R10 has its second half because of the second sentence, and R9 is needed because of the last one. |

## How the guarantees follow

- **G1** Two guards for one key hold the locks of the entries that their `ReplicaArc`s point to (S5, which R8
  keeps). Both are the entry that the map has for that key (S1, A1, A2). So they hold the same tokio mutex,
  which is exclusive (A3). S1 holds when a `ReplicaArc` is made (R1 and R8: from the entry in the map, under
  the key that was just looked up) and is kept by R4: an entry only leaves the map when nobody else
  references it, which the remover decides exactly (S4) and which can't change while it holds `entries` (R1,
  R3). "Even if the key has no value": the first lock request inserts an entry without a value (R2), and S1
  keeps it there. After a panic under `entries`, nothing makes a `ReplicaArc` anymore (R7), so every guard
  goes back to a `ReplicaArc` that was made while S1 held, and all of those for one key point to the same
  entry.
- **G2** S1 and S5 for guards, and with R6 for waiting lock requests. Values only change through a guard
  (S6), and an entry is never replaced (R4). A panic under `entries` ends this where it takes entries out of
  the map (R7, A2).
- **G3** S2 by induction over the critical sections of `entries`: an entry without a value comes with a
  reference (R2), and the last reference to go removes it (R3), which it may decide by looking at the value
  because nobody else can have it locked then (S3). Every reference does go when its guard, request or
  stream gets dropped (R6, R9, A5).
- **G4** The map never waits for an entry while it holds `entries` (R5 c), and nothing that runs under
  `entries` locks `entries` again or waits (R5 a, b, d, with A1 and A4). So `entries` is a leaf in the lock
  order. Outside of `entries`, the map only waits for the lock of an entry, and S7 says who can have that: a
  guard, which the user drops (A5), or a lock request, which returns its guard when its task polls it with
  budget. tokio wakes that task when it hands the lock over, and again after a poll without budget (A3). A
  stream polls the requests it holds when it gets polled itself, or wakes its task to get polled again (R10,
  A6).
- **G5** R6: the only things that live across an `.await` are an `EntryHandle` with a tokio lock future
  next to it, or the user's `on_evict` future with its guards. Dropping them runs the cleanup of R3, tokio
  hands on a lock that the future has (A3), and a stream drops all the requests it holds (R9).
- **G6** A panic outside of `entries` (`on_evict`, a waker that an unlock outside of `entries` calls, the
  cleanup on a poisoned map) leaves the cleanup to the `EntryHandle`s, which keeps the invariants if all of
  them get dropped (R9). A panic under `entries` makes the map unusable (R7), if the unwinding gets to
  unlock `entries`. For that, what it drops must not lock `entries` again (R5 b), and no code of the user's
  other than `K`'s methods may run under `entries` (R5 d): a destructor that uses the map blocks there, and
  one that panics can do so where Rust then doesn't drop the lock. Lock requests that are waiting then still
  get their locks, because what they wait for still gets dropped or polled (S7, R9).

## What today's comment says that isn't accurate

- **2A**, "That clone only exists next to the `ReplicaArc` it was made from [...]: it gets dropped before
  that `ReplicaArc`". The tuples `(key, replica, guard)` of :786 drop the `ReplicaArc` first, when `K::hash`,
  `K::eq` or `K::clone` panics in the scan and the unwinding drops the ones collected so far. That happens
  under `entries`, so nothing depends on it. What the code needs is the weaker S4: *outside of `entries`*,
  the clone doesn't outlive the `ReplicaArc`.
- **2C**, the exception. See R3.
- **3** is one case of R5. (a), (b) and (d) all deadlock today's code. (b) and (d) do within the
  assumptions: in `lock_all_unlocked` when `K::clone` panics after the first guard was made, in a locking
  call whose `on_evict` closure owns a guard of the map or something whose destructor panics, and in a rehash
  that drops a value whose destructor uses the map. (a) does with a waker that breaks A4.
- **`_entries`** panics with "there shouldn't be any user code running while this lock is held". `K::hash`,
  `K::eq`, `K::clone` and `K::drop` run under it, and so do the wakers of the TODO, the destructor of an
  `on_evict` closure, and `V::drop` after a panic in a rehash.
- **`_entries_for_drop`**, "Nobody can use a poisoned map anymore". Lock requests that are waiting still get
  guards, and guards still read and change values (R7).
- **`_try_lock_mutex_for_key`** (:406-409), "it only returns `None` if somebody really holds the entry". The
  stream of `lock_all_entries` locks an entry without a value for a moment, outside of `entries` (:1016-1025),
  and `try_lock` returns `None` for that key in that moment. The docs of `lock_all_entries` (:612) say that
  the stream only locks an entry when it returns it.
- **The stream** (:967-969), "polling `waiting` [...] polls the future that was put in last for the first
  time". Not if two of the stream's other futures wake themselves in that poll: `FuturesUnordered` then
  returns without polling the rest and wakes the task instead (R10, A6). The new future gets polled, and
  gets in line for its entry, on a later poll. The comments at :985-986 and :1032 say the same.

## Not covered here

The limits. Whether a locking call may go ahead is decided under the same lock on `entries` as the lookup of
its key. Which entries `on_evict` gets is decided under an earlier lock on `entries`, which the call gives up
before `on_evict` runs. Both rest on something that `on_evict` has to do: remove the entries it gets and
drop their guards before it returns. The docs of the limits only name the first. If the guards live on, the
entries still count, and the call goes on handing out further entries until none are left. See
`tests/l8_limit_claims.rs` in `tests-backends-and-limits.patch`.

The order in which waiting lock requests and streams get an entry.
