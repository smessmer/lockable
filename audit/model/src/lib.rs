//! An abstract model of the locking protocol of the `lockable` crate (`src/lockable_map_impl.rs`,
//! `src/utils/primary_arc.rs`, `src/guard.rs`), to be checked exhaustively with [stateright].
//!
//! This is a *model*: nothing here is compiled from the crate. Each transition is a hand-written
//! transcription of a piece of the crate, and the comments name that piece.
//!
//! # What the model assumes and nothing checks
//!
//! * The transcription itself: that the crate takes these steps, in this order, and no others.
//!   A change of `src/lockable_map_impl.rs`, `src/utils/primary_arc.rs` or `src/guard.rs` that
//!   isn't repeated here leaves the model checking the old protocol.
//! * tokio's mutex: `try_lock` succeeds if and only if nobody holds the lock; an unlock hands the
//!   lock to the first waiter in line before that waiter runs and calls its waker inside the
//!   unlock; a lock future that is dropped leaves the queue and passes on a lock that it was
//!   handed (`tokio-1.54.1/src/sync/batch_semaphore.rs`: `add_permits_locked`, `Acquire::drop`).
//! * Reference counts are exact and sequentially consistent, and every reference is one of the
//!   kinds in [`St::refs`]. Nothing else clones or leaks an `Arc` (no `mem::forget`).
//! * The map does what the crate's `MapLike` trait says and nothing else: it never adds, removes or
//!   replaces an entry on its own. Keys behave (`Hash`/`Eq`/`Clone` are pure and don't panic,
//!   except where [`Config::key_clone_panics`] says so).
//! * A panic ends the path (it is an *event*). Poisoning of `entries` and what the map does after
//!   a panic are not modelled.
//! * A waker that runs outside of `entries` is covered as the steps of another actor. A waker
//!   under `entries` is an event; what it could do there is not followed.
//! * The bounds: at most [`MAXA`] actors, [`MAXK`] keys, one lock request or guard per actor and
//!   key, `SoftLimit(1)`. Values are "present or not".
//!
//! # What is in the state
//!
//! * `entries`, the `std::sync::Mutex` around the whole map: who holds it ([`State::eh`]).
//! * For each key the entry that is in the map, if any, and entries that were removed from the map
//!   but that somebody still has a reference to (they can only exist if the protocol is broken, and
//!   they are what makes that observable). Each entry has: value present or not, the holder of its
//!   `tokio::sync::Mutex`, and the FIFO queue of waiting lock requests. Unlocking hands the lock to
//!   the first waiter, who then holds it before it runs (tokio's semantics).
//! * The reference count of an entry is not stored. It is the sum of what the actors hold, which
//!   follows from where they are in the code ([`St::refs`], [`Op::refs`]).
//! * For each actor and key a *slot*: the state of the actor's lock request or guard for that key,
//!   which doubles as the program counter of the code that works on it ([`St`]). And for each actor
//!   the state of a call that goes through several entries ([`Op`]): the scan of
//!   `LockableLruCache::lock_entries_unlocked_for_at_least` and the eviction scan of a locking call
//!   with a `SoftLimit`.
//!
//! # Actors
//!
//! An actor is a thread or task. It runs one piece of code at a time (at most one of its slots is
//! in a *transient* state), but it can hold guards for several keys and can have lock requests for
//! other keys pending in the meantime (slots that are `Queued` or `Handed`), like a task that
//! polls several lock futures or a `lock_all_entries` stream. Guards can be dropped at any time.
//! That is the most permissive client, and it means that a client can't deadlock itself in the
//! model: every stuck state is the crate's fault.
//!
//! # Steps
//!
//! A step is the code between two operations that other threads can observe: locking or unlocking
//! `entries`, an operation on the mutex of an entry, a change or a read of a reference count.
//! Locking `entries` is merged into the step after it and unlocking into the step before it
//! (they are movers in the sense of Lipton's reduction). See [`LockableModel::slot_step`].

use stateright::{Model, Property, Representative};
use std::fmt::Write as _;

pub mod explore;

/// Maximal number of actors, keys, and entry objects per key (one in the map plus removed ones).
pub const MAXA: usize = 4;
pub const MAXK: usize = 2;
pub const MAXO: usize = 3;
pub const NONE: u8 = u8::MAX;

// ---------------------------------------------------------------------------------------------
// Events: things that are a violation when they happen, not a property of a state. They are
// recorded in `State::err` (if armed in the config), and a state with an event has no successors.
// ---------------------------------------------------------------------------------------------

/// Invariant 3: a lock request was handed the lock (its waker runs inside the unlock) by a thread
/// that holds `entries`.
pub const EV_WAKE_UNDER_ENTRIES: u16 = 1 << 0;
/// `_load_or_insert_mutex_for_key`: "We're the only one who has seen this mutex so far. Locking can't fail."
pub const EV_ASSERT_FRESH_LOCK: u16 = 1 << 1;
/// `_unlock`: "Nobody else removes an entry while we have a [ReplicaArc] for it"
pub const EV_ASSERT_UNLOCK_REMOVE: u16 = 1 << 2;
/// `_delete_if_unlocked_none_and_nobody_waiting_for_lock`: "We're the only one who has access to this mutex. Locking can't fail."
pub const EV_ASSERT_DELETE_TRY_LOCK: u16 = 1 << 3;
/// `_delete_if_unlocked_none_and_nobody_waiting_for_lock`: "Nobody else removes an entry while we have a [ReplicaArc] for it"
pub const EV_ASSERT_DELETE_REMOVE: u16 = 1 << 4;
/// `_lock_up_to_n_first_unlocked_entries`: `assert!(mutex.num_replicas() > 2, "Invariant violated")`
pub const EV_ASSERT_EVICT_NONE: u16 = 1 << 5;
/// `_lock_up_to_n_first_unlocked_entries`: `assert!(mutex.num_replicas() > 1, "Invariant violated")`
pub const EV_ASSERT_EVICT_LOCKED: u16 = 1 << 6;
/// An entry with a value was removed from the map, or stopped existing.
pub const EV_VALUE_LOST: u16 = 1 << 7;
/// The model ran out of entry objects, or a scan would give an actor a second guard for a key.
/// Not a property of the protocol: if this is reachable, the run doesn't cover everything.
pub const EV_MODEL_BOUND: u16 = 1 << 8;
/// `entries.remove(key)` removed an entry that is not the one the caller has its reference to.
/// The asserts in the code (`remove_result.is_some()`) can't see that.
pub const EV_FOREIGN_REMOVE: u16 = 1 << 9;

pub const EV_ASSERTS: u16 = EV_ASSERT_FRESH_LOCK
    | EV_ASSERT_UNLOCK_REMOVE
    | EV_ASSERT_DELETE_TRY_LOCK
    | EV_ASSERT_DELETE_REMOVE
    | EV_ASSERT_EVICT_NONE
    | EV_ASSERT_EVICT_LOCKED;
pub const EV_ALL: u16 =
    EV_WAKE_UNDER_ENTRIES | EV_ASSERTS | EV_VALUE_LOST | EV_MODEL_BOUND | EV_FOREIGN_REMOVE;

pub fn event_names(err: u16) -> Vec<&'static str> {
    let names = [
        (
            EV_WAKE_UNDER_ENTRIES,
            "waker called while `entries` is held",
        ),
        (EV_ASSERT_FRESH_LOCK, "panic: locking a new entry failed"),
        (
            EV_ASSERT_UNLOCK_REMOVE,
            "assert in _unlock: entry to remove is gone",
        ),
        (
            EV_ASSERT_DELETE_TRY_LOCK,
            "expect in _delete_if_...: try_lock failed",
        ),
        (
            EV_ASSERT_DELETE_REMOVE,
            "assert in _delete_if_...: entry to remove is gone",
        ),
        (
            EV_ASSERT_EVICT_NONE,
            "assert in eviction scan: num_replicas() > 2",
        ),
        (
            EV_ASSERT_EVICT_LOCKED,
            "assert in eviction scan: num_replicas() > 1",
        ),
        (
            EV_VALUE_LOST,
            "an entry with a value was removed or dropped",
        ),
        (EV_MODEL_BOUND, "model bound hit"),
        (
            EV_FOREIGN_REMOVE,
            "removed another entry than its own from the map",
        ),
    ];
    names
        .iter()
        .filter(|(bit, _)| err & bit != 0)
        .map(|(_, name)| *name)
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Config {
    pub actors: usize,
    pub keys: usize,

    // ----- what the clients do -----
    /// A lock request can be given up while it waits and after it was handed the lock
    /// (`async_lock` future or `lock_all_entries` stream dropped), or before it started to wait.
    pub cancel: bool,
    /// `try_lock` / `try_lock_async`
    pub try_lock: bool,
    /// A step of a `lock_all_entries` stream: look an existing entry up (never insert one),
    /// try to lock it without `entries`, wait for it otherwise.
    pub stream: bool,
    /// `LockableLruCache::lock_entries_unlocked_for_at_least` -> `lock_all_unlocked`
    pub scan: bool,
    /// Locking calls with `SoftLimit { max_entries }` -> `_lock_up_to_n_first_unlocked_entries`
    pub limit: Option<u8>,
    /// `K::clone` can panic in `lock_all_unlocked` once the scan has collected a guard (REAL-2)
    pub key_clone_panics: bool,

    // ----- the rules of the protocol. `true` is what the code at `5e4e2c2` does. -----
    /// 2A: a reference to an entry is only made from the map's `PrimaryArc` while `entries` is locked.
    /// `false`: the lock request looks the entry up under `entries` and makes its reference afterwards.
    pub rule_2a: bool,
    /// 2B: whoever inserts an entry without value makes a reference to it under the same lock on `entries`.
    /// `false`: the lock request inserts the entry and gets its reference in a second critical section.
    pub rule_2b: bool,
    /// 2C, first half: `EntryHandle::drop` locks `entries` before it drops its `ReplicaArc`.
    /// `false`: `drop(self.mutex.take())` and nothing else (MUT-B).
    pub rule_2c_lock: bool,
    /// 2C, second half: ... and removes the entry if it has no value and that was the last reference.
    /// `false`: it locks `entries`, drops the reference and leaves the entry alone.
    pub rule_2c_cleanup: bool,
    /// 2C, the order: `EntryHandle::drop` looks at the reference count once it holds `entries`.
    /// `false`: it looks at the count first and locks `entries` only if it has the last reference,
    /// to remove the entry. Otherwise it drops its reference without `entries`.
    pub rule_2c_check_locked: bool,
    /// `_unlock` checks the reference count a second time once it holds `entries`. `false`: MUT-A.
    pub recheck: bool,
    /// `_delete_if_unlocked_none_and_nobody_waiting_for_lock` tests `num_replicas() <= 2`
    /// instead of `== 1` (MUT-C).
    pub last_ref_off_by_one: bool,
    /// A lock request keeps its `ReplicaArc` in an `EntryHandle` while it waits.
    /// `false`: it waits on the bare `ReplicaArc`, which nothing cleans up if the wait is given up (MUT-D).
    pub waiter_has_handle: bool,
    /// Invariant 3: if somebody else has a reference, `_unlock` unlocks the entry before it locks `entries`.
    /// `false`: that path locks `entries` first, like the code before PR #34.
    pub unlock_outside: bool,

    // ----- rules that the crate follows but doesn't state. `false` is what the code at `5e4e2c2` does. -----
    /// P3 (entry identity): the cleanup of `EntryHandle::drop` removes an entry without value that
    /// it can lock, whether or not somebody else has a reference to it.
    pub remove_referenced: bool,
    /// P3 (entry identity): a locking call that finds an unlocked entry without value (which
    /// "semantically doesn't exist") puts a new entry in its place.
    pub replace_entry: bool,
    /// P6: a lock request waits for the entry through a plain reference, without a `ReplicaArc`
    /// and without tokio's `Arc` clone. It makes its references when it has the lock.
    pub waiter_without_ref: bool,
    /// P5/P11 (the order): the `ReplicaArc` is dropped (under `entries`, with the cleanup of 2C)
    /// before the `Arc` clone that tokio's guard or lock future holds, not after it.
    pub clone_outlives_handle: bool,
    /// P11: a lock request that is given up after it was handed the lock keeps the lock
    /// (what tokio's `Acquire::drop` prevents; a leaked lock future does this).
    pub cancel_keeps_lock: bool,
    /// P9b: `_try_lock_mutex_for_key` has its `ReplicaArc` in an `EntryHandle` and drops that
    /// when the entry is locked, while it holds `entries`.
    pub try_drops_handle: bool,

    // ----- checking -----
    /// The events that get recorded, a mask of `EV_*`. An event that isn't armed has no effect.
    pub armed: u16,
    /// Run consecutive steps of an actor as one step while it holds `entries` and works on an entry
    /// that no other actor can reach. This is a sound reduction, see [`LockableModel::collapse`].
    pub collapse: bool,
}

impl Config {
    /// The protocol as it is in the crate, with lock, unlock, insert and remove only.
    pub fn base(actors: usize, keys: usize) -> Self {
        assert!((1..=MAXA).contains(&actors) && (1..=MAXK).contains(&keys));
        Config {
            actors,
            keys,
            cancel: false,
            try_lock: false,
            stream: false,
            scan: false,
            limit: None,
            key_clone_panics: false,
            rule_2a: true,
            rule_2b: true,
            rule_2c_lock: true,
            rule_2c_cleanup: true,
            rule_2c_check_locked: true,
            recheck: true,
            last_ref_off_by_one: false,
            waiter_has_handle: true,
            unlock_outside: true,
            remove_referenced: false,
            replace_entry: false,
            waiter_without_ref: false,
            clone_outlives_handle: false,
            cancel_keeps_lock: false,
            try_drops_handle: false,
            armed: EV_ALL,
            collapse: true,
        }
    }

    /// Everything a client can do except the scans: lock, try_lock, stream steps, cancellation.
    pub fn core(actors: usize, keys: usize) -> Self {
        Config {
            cancel: true,
            try_lock: true,
            stream: true,
            ..Self::base(actors, keys)
        }
    }

    /// [`Self::core`] plus the scan of the LRU cache.
    pub fn with_scan(actors: usize, keys: usize) -> Self {
        Config {
            scan: true,
            ..Self::core(actors, keys)
        }
    }

    /// [`Self::core`] plus locking calls with a limit of one entry.
    pub fn with_limit(actors: usize, keys: usize) -> Self {
        Config {
            limit: Some(1),
            ..Self::core(actors, keys)
        }
    }

    /// Everything.
    pub fn full(actors: usize, keys: usize) -> Self {
        Config {
            scan: true,
            limit: Some(1),
            ..Self::core(actors, keys)
        }
    }

    pub fn by_name(name: &str, actors: usize, keys: usize) -> Option<Self> {
        Some(match name {
            "base" => Self::base(actors, keys),
            "core" => Self::core(actors, keys),
            "scan" => Self::with_scan(actors, keys),
            "limit" => Self::with_limit(actors, keys),
            "full" => Self::full(actors, keys),
            _ => return None,
        })
    }

    /// Applies a named change of the protocol. The first four are the common bug corpus.
    pub fn mutate(mut self, mutant: &str) -> Option<Self> {
        match mutant {
            "none" => {}
            "MUT-A" | "no-recheck" => self.recheck = false,
            "MUT-B" | "handle-drop-unsynchronised" => self.rule_2c_lock = false,
            "MUT-C" | "last-ref-off-by-one" => self.last_ref_off_by_one = true,
            "MUT-D" | "waiter-without-handle" => {
                self.waiter_has_handle = false;
                self.cancel = true;
            }
            "no-2A" => self.rule_2a = false,
            "no-2B" => self.rule_2b = false,
            "no-2C-cleanup" => self.rule_2c_cleanup = false,
            "2C-check-outside" => self.rule_2c_check_locked = false,
            "unlock-under-entries" => self.unlock_outside = false,
            "P3-remove-referenced" => self.remove_referenced = true,
            "P3-replace-entry" => self.replace_entry = true,
            "P6-waiter-without-ref" => self.waiter_without_ref = true,
            "P5-clone-outlives-handle" => self.clone_outlives_handle = true,
            "P11-cancel-keeps-lock" => {
                self.cancel_keeps_lock = true;
                self.cancel = true;
            }
            "P9b-try-drops-handle" => {
                self.try_drops_handle = true;
                self.try_lock = true;
            }
            "REAL-2" | "key-clone-panics" => {
                self.key_clone_panics = true;
                self.scan = true;
            }
            _ => return None,
        }
        Some(self)
    }

    pub const MUTANTS: [&'static str; 15] = [
        "MUT-A",
        "MUT-B",
        "MUT-C",
        "MUT-D",
        "no-2A",
        "no-2B",
        "no-2C-cleanup",
        "2C-check-outside",
        "unlock-under-entries",
        "P3-remove-referenced",
        "P3-replace-entry",
        "P5-clone-outlives-handle",
        "P6-waiter-without-ref",
        "P9b-try-drops-handle",
        "P11-cancel-keeps-lock",
    ];
}

// ---------------------------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------------------------

/// Where an actor is with its lock request or guard for one key. The comments give the number of
/// references to the entry that the actor holds in that state (`ReplicaArc` plus the `Arc` clone
/// that tokio's lock future or `OwnedMutexGuard` holds), whether it owns the entry's mutex, and
/// whether it holds `entries`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
#[repr(u8)]
pub enum St {
    /// Nothing. 0 refs.
    Idle,

    // ----- lock request: blocking_lock / async_lock / _wait_for_entry -----
    /// Only without rule 2A: looked the entry up, has no reference yet. 0 refs.
    FoundA,
    /// Only without rule 2B: inserted an entry without value and has no reference to it. 0 refs.
    FoundB,
    /// Has a `ReplicaArc` in an `EntryHandle` (`LoadOrInsertMutexResult::Existing`). 1 ref.
    Handle,
    /// `ReplicaArc::lock_owned`/`blocking_lock_owned` has cloned the `Arc` for tokio. 2 refs.
    Cloned,
    /// In the wait queue of the entry's mutex. 2 refs. The actor can do other things meanwhile.
    Queued,
    /// Has the lock (tokio assigned it the permit), the lock future has not returned yet. 2 refs, lock.
    Handed,

    // ----- lock_all_entries stream: handle.try_lock() without `entries` -----
    /// Has a `ReplicaArc` in an `EntryHandle`, about to try. 1 ref.
    SHandle,
    /// `try_lock_owned` has cloned the `Arc`. 2 refs.
    STry,

    /// A [Guard]: `EntryHandle` plus `ReplicaOwnedMutexGuard`. 2 refs, lock.
    Guard,

    // ----- try_lock on a key that has an entry: _try_lock_mutex_for_key, all under `entries` -----
    /// Has a `ReplicaArc`. 1 ref, entries.
    TryIn,
    /// The entry was locked; the clone is gone, the `ReplicaArc` not yet. 1 ref, entries.
    TryFailed,

    // ----- Guard::drop -> _unlock -> EntryHandle::drop -----
    /// The first count check saw `OUR_REFERENCES`. About to lock `entries`. 2 refs, lock.
    UnlFast,
    /// Holds `entries`, the second check passed. About to unlock the entry. 2 refs, lock, entries.
    UnlFastIn1,
    /// Entry unlocked, the guard's `Arc` is gone; the entry had a value. 1 ref, entries.
    UnlFastIn2V,
    /// Same, the entry had no value: it gets removed from the map. 1 ref, entries.
    UnlFastIn2N,
    /// One of the checks failed. About to unlock the entry without `entries`. 2 refs, lock.
    UnlSlow,
    /// Entry unlocked, the guard's `Arc` still exists. 2 refs.
    Unlocked,
    /// A lock request that was given up: out of the queue (or lock given back), the `Arc` clone
    /// of the lock future still exists. 2 refs.
    Cancelled,
    /// `EntryHandle::drop`: about to lock `entries`. 1 ref.
    DropHandle,
    /// Only without `rule_2c_check_locked`: the count said "last reference" while `entries`
    /// wasn't locked. About to lock `entries` and to remove the entry. 1 ref.
    DropDecided,
    /// Holds `entries` and the `ReplicaArc`, about to look at the count
    /// (only reached when the entry is unlocked under `entries`). 1 ref, entries.
    DropHeld,
    /// `_delete_if_...`: the count said this is the last reference. About to `try_lock`. 1 ref, entries.
    DropIn1,
    /// Holds the entry's lock through a plain reference. 1 ref, lock (not as a guard), entries.
    DropIn2,
    /// Entry unlocked again (and removed if it had no value). About to drop the `ReplicaArc`. 1 ref, entries.
    DropIn3,
    /// Only MUT-D: a bare `ReplicaArc` that gets dropped without `entries`. 1 ref.
    DropBare,

    // ----- only with `waiter_without_ref` (P6 off): a lock request without references -----
    /// Looked the entry up, has a plain reference to its mutex. 0 refs.
    NoRefWait,
    /// In the wait queue. 0 refs.
    NoRefQueued,
    /// Has the lock. 0 refs, lock.
    NoRefHanded,

    /// Only with `clone_outlives_handle`: the `ReplicaArc` is gone, tokio's `Arc` clone is not. 1 ref.
    LateClone,
}

impl St {
    /// Number of references to the entry that the actor holds in this state.
    pub fn refs(self) -> u8 {
        use St::*;
        match self {
            Idle | FoundA | FoundB | NoRefWait | NoRefQueued | NoRefHanded => 0,
            Handle | SHandle | TryIn | TryFailed | UnlFastIn2V | UnlFastIn2N | DropHandle
            | DropDecided | DropHeld | DropIn1 | DropIn2 | DropIn3 | DropBare | LateClone => 1,
            Cloned | Queued | Handed | STry | Guard | UnlFast | UnlFastIn1 | UnlSlow | Unlocked
            | Cancelled => 2,
        }
    }

    /// The actor uses the entry without having a reference to it (only with `waiter_without_ref`).
    /// The entry object exists for as long as it does, like behind a borrow.
    pub fn pins(self) -> bool {
        use St::*;
        matches!(self, NoRefWait | NoRefQueued | NoRefHanded)
    }

    /// The request is in the wait queue of the entry's mutex.
    pub fn queued(self) -> bool {
        matches!(self, St::Queued | St::NoRefQueued)
    }

    /// The lock of the entry belongs to this request or guard.
    pub fn owns_lock(self) -> bool {
        use St::*;
        matches!(
            self,
            Handed | NoRefHanded | Guard | UnlFast | UnlFastIn1 | UnlSlow
        )
    }

    /// The user has a [Guard] object for the key (possibly in the middle of dropping it).
    pub fn is_guard(self) -> bool {
        use St::*;
        matches!(self, Guard | UnlFast | UnlFastIn1 | UnlSlow)
    }

    /// The actor holds the entry's tokio mutex in this state, as a guard or for a moment.
    pub fn holds_mutex(self) -> bool {
        self.owns_lock() || self == St::DropIn2
    }

    pub fn holds_entries(self) -> bool {
        use St::*;
        matches!(
            self,
            TryIn
                | TryFailed
                | UnlFastIn1
                | UnlFastIn2V
                | UnlFastIn2N
                | DropHeld
                | DropIn1
                | DropIn2
                | DropIn3
        )
    }

    /// The actor is in the middle of code that works on this slot and can't do anything else
    /// until that code is through.
    pub fn transient(self) -> bool {
        use St::*;
        !matches!(
            self,
            Idle | Guard | Queued | Handed | NoRefQueued | NoRefHanded
        )
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub struct Slot {
    pub st: St,
    /// The entry object that the references point to (index into [`Key::objs`]), `NONE` if `Idle`.
    pub obj: u8,
}

pub const IDLE: Slot = Slot {
    st: St::Idle,
    obj: NONE,
};

/// `lock_all_unlocked`, per entry. `entries` is held in all phases.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub enum ScanPh {
    /// Between entries
    Pick,
    /// `PrimaryArc::clone` and the clone inside `try_lock_owned` are made. 2 refs.
    Cloned,
    /// Has the entry locked. 2 refs, lock.
    Locked,
    /// Not locked (anymore), about to drop the `ReplicaArc`. 1 ref.
    Release,
    /// Like `Release`, after `break`: the scan ends.
    ReleaseEnd,
}

/// `_lock_up_to_n_first_unlocked_entries`, per entry. `entries` is held in all phases.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub enum EvPh {
    /// Between entries
    Pick,
    /// `PrimaryArc::is_locked` found the entry unlocked and has it locked for a moment. 0 refs, lock.
    ProbeHeld,
    /// `is_locked` returned false. 0 refs.
    AfterProbe,
    /// `PrimaryArc::clone` and the clone inside `try_lock_owned` are made. 2 refs.
    Cloned,
    /// Has an entry without value locked. 2 refs, lock.
    LockedNone,
    /// `try_lock_owned` failed, the `ReplicaArc` still exists. 1 ref.
    FailedTry,
    /// Unlocked the entry without value, the `ReplicaArc` still exists. 1 ref.
    Release,
}

/// A call of an actor that goes through several entries.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub enum Op {
    None,
    /// `lock_all_unlocked`. `visited` is a bit mask of keys, `cur` the key of the current entry.
    /// `took`: it has made at least one guard (`previously_unlocked_entries` isn't empty).
    Scan {
        visited: u8,
        cur: u8,
        ph: ScanPh,
        took: bool,
    },
    /// The eviction scan of a locking call (`try_`: try_lock) for `key` with a limit.
    Evict {
        key: u8,
        try_: bool,
        visited: u8,
        cur: u8,
        ph: EvPh,
        need: u8,
        got: u8,
    },
    /// `on_evict` is running, `entries` isn't locked. The actor can use its guards.
    EvictUser {
        key: u8,
        try_: bool,
    },
    /// `on_evict` has returned `Ok`: the loop in `_lock_entries_for_key_*` is about to lock `entries` again.
    LimitWait {
        key: u8,
        try_: bool,
    },
    /// The thread waits for `entries`, which it holds itself.
    Stuck,
}

impl Op {
    /// The key of the entry that the scan is working on, and the references it has to it.
    pub fn refs(self) -> Option<(usize, u8)> {
        match self {
            Op::Scan { cur, ph, .. } if cur != NONE => Some((
                cur as usize,
                match ph {
                    ScanPh::Pick => 0,
                    ScanPh::Cloned | ScanPh::Locked => 2,
                    ScanPh::Release | ScanPh::ReleaseEnd => 1,
                },
            )),
            Op::Evict { cur, ph, .. } if cur != NONE => Some((
                cur as usize,
                match ph {
                    EvPh::Pick | EvPh::ProbeHeld | EvPh::AfterProbe => 0,
                    EvPh::Cloned | EvPh::LockedNone => 2,
                    EvPh::FailedTry | EvPh::Release => 1,
                },
            )),
            _ => None,
        }
    }

    pub fn holds_entries(self) -> bool {
        matches!(self, Op::Scan { .. } | Op::Evict { .. } | Op::Stuck)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub struct Actor {
    pub slots: [Slot; MAXK],
    pub op: Op,
}

/// One `PrimaryArc<tokio::sync::Mutex<EntryValue<V>>>`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub struct Obj {
    /// `EntryValue::value.is_some()`
    pub value: bool,
    /// The actor that holds the tokio mutex, or `NONE`
    pub holder: u8,
    /// The lock requests that wait for the mutex, first in line first
    pub queue: [u8; MAXA],
    pub qlen: u8,
}

/// [`Obj::holder`] of a mutex whose lock was given up without being released (only with
/// `cancel_keeps_lock`): it stays locked for good.
pub const LOST: u8 = u8::MAX - 1;

pub const NO_ACTOR: Actor = Actor {
    slots: [IDLE; MAXK],
    op: Op::None,
};

pub const NO_OBJ: Obj = Obj {
    value: false,
    holder: NONE,
    queue: [NONE; MAXA],
    qlen: 0,
};

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub struct Key {
    /// Index of the entry object that the map has for this key, or `NONE`
    pub map: u8,
    /// The entry objects of this key that exist: the one in the map and those that were removed
    /// from the map while somebody had a reference. An object that isn't in the map and that
    /// nobody has a reference to doesn't exist and is `NO_OBJ`.
    pub objs: [Obj; MAXO],
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct State {
    /// The actor whose thread holds `entries`, or `NONE`
    pub eh: u8,
    pub keys: [Key; MAXK],
    pub actors: [Actor; MAXA],
    /// Events that have happened, see `EV_*`
    pub err: u16,
}

impl State {
    pub fn new() -> Self {
        State {
            eh: NONE,
            keys: [Key {
                map: NONE,
                objs: [NO_OBJ; MAXO],
            }; MAXK],
            actors: [NO_ACTOR; MAXA],
            err: 0,
        }
    }

    /// `Arc::strong_count - 1` of an entry object, the value of `num_replicas()`.
    pub fn count(&self, k: usize, o: usize) -> u8 {
        let mut n = 0;
        for actor in &self.actors {
            let slot = actor.slots[k];
            if slot.obj as usize == o {
                n += slot.st.refs();
            }
            if let Some((cur, refs)) = actor.op.refs()
                && cur == k
                && self.keys[k].map as usize == o
            {
                n += refs;
            }
        }
        n
    }

    /// The number of references to an entry object that actors other than `a` have.
    pub fn count_others(&self, a: usize, k: usize, o: usize) -> u8 {
        let mut n = 0;
        for (b, actor) in self.actors.iter().enumerate() {
            if b == a {
                continue;
            }
            let slot = actor.slots[k];
            if slot.obj as usize == o {
                n += slot.st.refs();
            }
            if let Some((cur, refs)) = actor.op.refs()
                && cur == k
                && self.keys[k].map as usize == o
            {
                n += refs;
            }
        }
        n
    }

    /// The entry object exists: it is in the map, or somebody has a reference to it or uses it.
    pub fn alive(&self, k: usize, o: usize) -> bool {
        self.keys[k].map as usize == o
            || self.count(k, o) > 0
            || self
                .actors
                .iter()
                .any(|actor| actor.slots[k].obj as usize == o && actor.slots[k].st.pins())
    }

    /// Nobody is doing anything and nobody has a lock request or a guard.
    pub fn quiescent(&self) -> bool {
        self.eh == NONE
            && self
                .actors
                .iter()
                .all(|actor| actor.op == Op::None && actor.slots.iter().all(|slot| *slot == IDLE))
    }

    pub fn num_entries(&self) -> usize {
        self.keys.iter().filter(|key| key.map != NONE).count()
    }
}

impl Default for State {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------------------------
// Actions
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Act {
    // ----- an actor that isn't in the middle of something starts something -----
    /// `blocking_lock` / `async_lock` without a limit: the critical section that looks the key up
    Lock(u8),
    /// `try_lock` / `try_lock_async` without a limit
    TryLock(u8),
    /// A `lock_all_entries` stream gets to a key that has an entry
    PeekLock(u8),
    /// `blocking_lock` / `async_lock` with `SoftLimit`
    LockLimit(u8),
    /// `try_lock` / `try_lock_async` with `SoftLimit`
    TryLockLimit(u8),
    /// `Guard::insert`
    Insert(u8),
    /// `Guard::remove`
    Remove(u8),
    /// `Guard::drop`: the first, unsynchronised count check of `_unlock`
    Unlock(u8),
    /// The lock future of a request that was handed the lock returns, the request becomes a guard
    Complete(u8),
    /// The lock request is given up (future or stream dropped)
    Cancel(u8),
    /// `lock_entries_unlocked_for_at_least`: lock `entries`
    Scan,

    // ----- choices inside a scan -----
    /// The scan gets to the entry of this key next
    ScanVisit(u8),
    /// `take_while_condition` is true: the scan keeps the entry locked and makes a guard
    ScanTake,
    /// `take_while_condition` is false: the scan stops at this entry
    ScanStop,
    /// `K::clone` panics while the scan makes the guard
    ScanPanic,
    /// The eviction scan gets to the entry of this key next
    EvictVisit(u8),
    /// `on_evict` returns `Ok`
    EvictReturnOk,
    /// `on_evict` returns `Err`
    EvictReturnErr,

    /// The actor goes on with the code it is in the middle of
    Step,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Action {
    pub actor: u8,
    pub act: Act,
}

/// Collects a description of what a step does, for traces. The checker runs with [`NoLog`].
pub trait Log {
    fn on(&self) -> bool;
    fn push(&mut self, text: String);
}

pub struct NoLog;

impl Log for NoLog {
    #[inline]
    fn on(&self) -> bool {
        false
    }
    #[inline]
    fn push(&mut self, _text: String) {}
}

impl Log for Vec<String> {
    fn on(&self) -> bool {
        true
    }
    fn push(&mut self, text: String) {
        Vec::push(self, text)
    }
}

macro_rules! log {
    ($log:expr, $($arg:tt)*) => {
        if $log.on() {
            $log.push(format!($($arg)*));
        }
    };
}

// ---------------------------------------------------------------------------------------------
// The model
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct LockableModel {
    pub cfg: Config,
    /// The properties that [`Model::properties`] returns, by name. Empty: all of them.
    pub only: Vec<&'static str>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Flavor {
    Lock,
    Try,
}

impl LockableModel {
    pub fn new(cfg: Config) -> Self {
        LockableModel {
            cfg,
            only: Vec::new(),
        }
    }

    pub fn only(mut self, names: &[&'static str]) -> Self {
        self.only = names.to_vec();
        self
    }

    // ----- primitives -----

    fn event(&self, s: &mut State, ev: u16, log: &mut impl Log) {
        if (self.cfg.armed | EV_MODEL_BOUND) & ev != 0 {
            s.err |= ev;
            log!(log, "!!! {}", event_names(ev).join(", "));
        }
    }

    fn e_lock(&self, s: &mut State, a: usize, log: &mut impl Log) {
        debug_assert_eq!(s.eh, NONE, "the action must not be enabled");
        s.eh = a as u8;
        log!(log, "locks `entries`");
    }

    fn e_unlock(&self, s: &mut State, a: usize, log: &mut impl Log) {
        debug_assert_eq!(s.eh, a as u8);
        s.eh = NONE;
        log!(log, "unlocks `entries`");
    }

    /// `Mutex::try_lock` and friends: succeeds if and only if nobody holds the lock. A waiter that
    /// was handed the lock holds it, so with waiters in the queue this fails.
    fn m_try(&self, s: &mut State, a: usize, k: usize, o: usize) -> bool {
        let obj = &mut s.keys[k].objs[o];
        if obj.holder == NONE {
            debug_assert_eq!(obj.qlen, 0);
            obj.holder = a as u8;
            true
        } else {
            false
        }
    }

    /// Releases the entry's mutex. If lock requests wait for it, the first one in line gets the
    /// lock right here and its waker is called, on the thread of `a`.
    fn m_unlock(&self, s: &mut State, a: usize, k: usize, o: usize, log: &mut impl Log) {
        let obj = &mut s.keys[k].objs[o];
        debug_assert_eq!(obj.holder, a as u8);
        if obj.qlen > 0 {
            let w = obj.queue[0] as usize;
            for i in 1..obj.qlen as usize {
                obj.queue[i - 1] = obj.queue[i];
            }
            obj.qlen -= 1;
            obj.queue[obj.qlen as usize] = NONE;
            obj.holder = w as u8;
            let slot = &mut s.actors[w].slots[k];
            debug_assert!(slot.st.queued() && slot.obj as usize == o);
            slot.st = if slot.st == St::Queued {
                St::Handed
            } else {
                St::NoRefHanded
            };
            log!(
                log,
                "unlocks e{o} of k{k}: the lock goes to A{w}, whose waker is called"
            );
            if s.eh == a as u8 {
                self.event(s, EV_WAKE_UNDER_ENTRIES, log);
            }
        } else {
            obj.holder = NONE;
            log!(log, "unlocks e{o} of k{k}");
        }
    }

    fn m_enqueue(&self, s: &mut State, a: usize, k: usize, o: usize) {
        let obj = &mut s.keys[k].objs[o];
        obj.queue[obj.qlen as usize] = a as u8;
        obj.qlen += 1;
    }

    fn m_dequeue(&self, s: &mut State, a: usize, k: usize, o: usize) {
        let obj = &mut s.keys[k].objs[o];
        let pos = obj.queue[..obj.qlen as usize]
            .iter()
            .position(|w| *w == a as u8)
            .expect("the request is in the queue");
        for i in pos + 1..obj.qlen as usize {
            obj.queue[i - 1] = obj.queue[i];
        }
        obj.qlen -= 1;
        obj.queue[obj.qlen as usize] = NONE;
    }

    /// `entries.remove(key)` followed by the assert that it returned an entry. It removes whatever
    /// entry the key has, which is the caller's own one only if the protocol is intact.
    fn map_remove(&self, s: &mut State, k: usize, own: usize, ev: u16, log: &mut impl Log) {
        let o = s.keys[k].map;
        if o == NONE {
            log!(log, "wants to remove the entry of k{k}, which has none");
            self.event(s, ev, log);
        } else {
            s.keys[k].map = NONE;
            if o as usize == own {
                log!(log, "removes e{o} of k{k} from the map");
            } else {
                log!(
                    log,
                    "removes the entry of k{k} from the map, which is e{o} and not its own e{own}"
                );
                self.event(s, EV_FOREIGN_REMOVE, log);
            }
        }
    }

    /// The lowest object index of `k` that isn't in use.
    fn alloc_obj(&self, s: &State, k: usize) -> Option<usize> {
        (0..MAXO).find(|&o| !s.alive(k, o))
    }

    /// Entry objects that aren't in the map and that nobody has a reference to don't exist anymore.
    fn normalize(&self, s: &mut State, log: &mut impl Log) {
        for k in 0..self.cfg.keys {
            for o in 0..MAXO {
                if s.keys[k].objs[o] != NO_OBJ && !s.alive(k, o) {
                    if s.keys[k].objs[o].value {
                        log!(log, "e{o} of k{k} had a value and doesn't exist anymore");
                        self.event(s, EV_VALUE_LOST, log);
                    }
                    s.keys[k].objs[o] = NO_OBJ;
                }
            }
        }
    }

    // ----- the critical section of a locking call: _load_or_insert_mutex_for_key / _try_lock_mutex_for_key -----

    /// `a` holds `entries`. For `Flavor::Lock` this unlocks `entries` at the end, for `Flavor::Try`
    /// only if the key had no entry.
    fn lookup(&self, s: &mut State, a: usize, k: usize, flavor: Flavor, log: &mut impl Log) {
        let mut o = s.keys[k].map;
        if self.cfg.replace_entry && o != NONE {
            let obj = &s.keys[k].objs[o as usize];
            if !obj.value && obj.holder == NONE {
                log!(
                    log,
                    "finds e{o} for k{k} unlocked and without value: puts a new entry in its place [P3 off]"
                );
                s.keys[k].map = NONE;
                o = NONE;
            }
        }
        if o == NONE {
            // GetOrInsertNoneResult::Inserted
            let Some(o) = self.alloc_obj(s, k) else {
                self.event(s, EV_MODEL_BOUND, log);
                self.e_unlock(s, a, log);
                return;
            };
            s.keys[k].map = o as u8;
            if flavor == Flavor::Lock && !self.cfg.rule_2b {
                log!(
                    log,
                    "inserts e{o} for k{k} without value and without a reference to it [2B off]"
                );
                s.actors[a].slots[k] = Slot {
                    st: St::FoundB,
                    obj: o as u8,
                };
            } else {
                // Rule 2B: PrimaryArc::clone, and try_lock_owned right away
                if !self.m_try(s, a, k, o) {
                    self.event(s, EV_ASSERT_FRESH_LOCK, log);
                }
                log!(
                    log,
                    "inserts e{o} for k{k} without value, makes a ReplicaArc and locks it: guard"
                );
                s.actors[a].slots[k] = Slot {
                    st: St::Guard,
                    obj: o as u8,
                };
            }
            self.e_unlock(s, a, log);
        } else {
            // GetOrInsertNoneResult::Existing
            match flavor {
                Flavor::Lock => {
                    if self.cfg.waiter_without_ref {
                        log!(
                            log,
                            "finds e{o} for k{k}, keeps a plain reference to its mutex and no ReplicaArc [P6 off]"
                        );
                        s.actors[a].slots[k] = Slot {
                            st: St::NoRefWait,
                            obj: o,
                        };
                    } else if self.cfg.rule_2a {
                        log!(log, "finds e{o} for k{k} and makes a ReplicaArc");
                        s.actors[a].slots[k] = Slot {
                            st: St::Handle,
                            obj: o,
                        };
                    } else {
                        log!(log, "finds e{o} for k{k}, no reference yet [2A off]");
                        s.actors[a].slots[k] = Slot {
                            st: St::FoundA,
                            obj: o,
                        };
                    }
                    self.e_unlock(s, a, log);
                }
                Flavor::Try => {
                    log!(
                        log,
                        "finds e{o} for k{k} and makes a ReplicaArc, keeps `entries`"
                    );
                    s.actors[a].slots[k] = Slot {
                        st: St::TryIn,
                        obj: o,
                    };
                }
            }
        }
    }

    /// `_lock_entries_for_key_*` with `SoftLimit`: one iteration of the loop, up to the point where
    /// it either goes on to look the key up or starts the eviction scan.
    fn limit_enter(&self, s: &mut State, a: usize, k: usize, try_: bool, log: &mut impl Log) {
        let max = self.cfg.limit.expect("limit is configured") as usize;
        self.e_lock(s, a, log);
        let num_new_entries = if s.keys[k].map == NONE { 1 } else { 0 };
        let over = (s.num_entries() + num_new_entries).saturating_sub(max);
        if over == 0 {
            log!(log, "there is space for k{k}");
            s.actors[a].op = Op::None;
            let flavor = if try_ { Flavor::Try } else { Flavor::Lock };
            self.lookup(s, a, k, flavor, log);
        } else {
            log!(
                log,
                "{over} entries over the limit: starts the eviction scan"
            );
            s.actors[a].op = Op::Evict {
                key: k as u8,
                try_,
                visited: 0,
                cur: NONE,
                ph: EvPh::Pick,
                need: over as u8,
                got: 0,
            };
        }
    }

    // ----- the code that works on one slot -----

    /// Whether the next step of the code on a slot in state `st` starts with locking `entries`.
    fn slot_needs_entries(&self, st: St) -> bool {
        match st {
            St::FoundB | St::UnlFast | St::DropDecided => true,
            St::Unlocked | St::Cancelled => self.cfg.clone_outlives_handle,
            St::DropHandle => self.cfg.rule_2c_lock && self.cfg.rule_2c_check_locked,
            St::UnlSlow => !self.cfg.unlock_outside,
            _ => false,
        }
    }

    /// The next step of the code that actor `a` is in the middle of for key `k`.
    fn slot_step(&self, s: &mut State, a: usize, k: usize, log: &mut impl Log) {
        let Slot { st, obj } = s.actors[a].slots[k];
        let o = obj as usize;
        macro_rules! set {
            ($st:expr) => {
                s.actors[a].slots[k].st = $st
            };
        }
        match st {
            St::Idle | St::Guard | St::Queued | St::Handed | St::NoRefQueued | St::NoRefHanded => {
                unreachable!("no code is running on this slot")
            }

            // ----- P6 off: waiting without a reference -----
            St::NoRefWait => {
                if self.m_try(s, a, k, o) {
                    log!(log, "lock future of e{o}: gets the lock right away");
                    set!(St::NoRefHanded);
                } else {
                    self.m_enqueue(s, a, k, o);
                    log!(log, "lock future of e{o}: locked, gets in line");
                    set!(St::NoRefQueued);
                }
            }
            St::LateClone => {
                log!(
                    log,
                    "drops tokio's Arc of e{o}, after its ReplicaArc [P5/P11 order off]"
                );
                s.actors[a].slots[k] = IDLE;
            }

            // ----- variants of the lookup -----
            St::FoundA => {
                // Without rule 2A: the reference is made here, without `entries`. Like upgrading a
                // `Weak`, this fails if the entry doesn't exist anymore.
                if s.keys[k].map as usize == o || s.count(k, o) > 0 {
                    log!(log, "makes its reference to e{o} of k{k} without `entries`");
                    set!(St::Handle);
                } else {
                    log!(log, "e{o} of k{k} is gone, gives up");
                    s.actors[a].slots[k] = IDLE;
                }
            }
            St::FoundB => {
                // Without rule 2B: a second critical section gets the reference.
                self.e_lock(s, a, log);
                let o2 = s.keys[k].map;
                if o2 == NONE {
                    log!(log, "k{k} has no entry anymore, gives up");
                    s.actors[a].slots[k] = IDLE;
                } else {
                    log!(log, "finds e{o2} for k{k} and makes a ReplicaArc");
                    s.actors[a].slots[k] = Slot {
                        st: St::Handle,
                        obj: o2,
                    };
                }
                self.e_unlock(s, a, log);
            }

            // ----- waiting for the lock: ReplicaArc::lock_owned / blocking_lock_owned -----
            St::Handle => {
                // `Arc::clone(&self.inner)` (the exception in 2A)
                log!(log, "clones the Arc of e{o} for tokio's lock future");
                set!(St::Cloned);
            }
            St::Cloned => {
                // First poll of tokio's `Acquire`: takes the permit or gets in line
                if self.m_try(s, a, k, o) {
                    log!(log, "lock future of e{o}: gets the lock right away");
                    set!(St::Handed);
                } else {
                    self.m_enqueue(s, a, k, o);
                    log!(log, "lock future of e{o}: locked, gets in line");
                    set!(St::Queued);
                }
            }

            // ----- lock_all_entries stream: EntryHandle::try_lock without `entries` -----
            St::SHandle => {
                log!(log, "clones the Arc of e{o} for try_lock_owned");
                set!(St::STry);
            }
            St::STry => {
                if self.m_try(s, a, k, o) {
                    log!(log, "try_lock_owned of e{o} succeeds: guard");
                    set!(St::Guard);
                } else {
                    log!(
                        log,
                        "try_lock_owned of e{o} fails, drops the clone; will wait for the entry"
                    );
                    set!(St::Handle);
                }
            }

            // ----- _try_lock_mutex_for_key, Existing -----
            St::TryIn => {
                if self.m_try(s, a, k, o) {
                    log!(log, "try_lock_owned of e{o} succeeds: guard");
                    set!(St::Guard);
                    self.e_unlock(s, a, log);
                } else {
                    log!(log, "try_lock_owned of e{o} fails, drops the clone");
                    set!(St::TryFailed);
                }
            }
            St::TryFailed if self.cfg.try_drops_handle => {
                log!(
                    log,
                    "drops the EntryHandle of e{o} while it holds `entries`: EntryHandle::drop locks `entries` [P9b off]"
                );
                s.actors[a].op = Op::Stuck;
            }
            St::TryFailed => {
                // "Just dropping the [ReplicaArc] here ... is fine despite invariant 2C, because
                // we hold a lock on `entries` and had that lock since the call to [PrimaryArc::clone]."
                log!(log, "drops its ReplicaArc of e{o}");
                s.actors[a].slots[k] = IDLE;
                self.e_unlock(s, a, log);
            }

            // ----- _unlock, the path under `entries` -----
            St::UnlFast => {
                // `if let Some(mut entries) = this._entries_for_drop() && handle.mutex().num_replicas() == OUR_REFERENCES`
                self.e_lock(s, a, log);
                if !self.cfg.recheck {
                    log!(log, "doesn't check the count of e{o} again [MUT-A]");
                    set!(St::UnlFastIn1);
                } else if s.count(k, o) == 2 {
                    log!(log, "second check: nobody else has a reference to e{o}");
                    set!(St::UnlFastIn1);
                } else {
                    log!(
                        log,
                        "second check: somebody else has a reference to e{o} now ({} in total)",
                        s.count(k, o)
                    );
                    self.e_unlock(s, a, log);
                    set!(St::UnlSlow);
                }
            }
            St::UnlFastIn1 => {
                // `let entry_carries_a_value = guard.value.is_some(); std::mem::drop(guard);`
                let value = s.keys[k].objs[o].value;
                self.m_unlock(s, a, k, o, log);
                log!(log, "drops the guard's Arc");
                set!(if value {
                    St::UnlFastIn2V
                } else {
                    St::UnlFastIn2N
                });
            }
            St::UnlFastIn2V => {
                // `std::mem::drop(handle.mutex.take());`
                log!(
                    log,
                    "drops its ReplicaArc of e{o}; the entry had a value and stays"
                );
                s.actors[a].slots[k] = IDLE;
                self.e_unlock(s, a, log);
            }
            St::UnlFastIn2N => {
                // `std::mem::drop(handle.mutex.take()); if !entry_carries_a_value { entries.remove(&handle.key) ... }`
                log!(log, "drops its ReplicaArc of e{o}; the entry had no value");
                s.actors[a].slots[k] = IDLE;
                self.map_remove(s, k, o, EV_ASSERT_UNLOCK_REMOVE, log);
                self.e_unlock(s, a, log);
            }

            // ----- _unlock, the other path -----
            St::UnlSlow => {
                if self.cfg.unlock_outside {
                    // `std::mem::drop(guard);` while `entries` isn't locked: release ...
                    self.m_unlock(s, a, k, o, log);
                    set!(St::Unlocked);
                } else {
                    // The code before PR #34: lock `entries`, then drop the guard
                    self.e_lock(s, a, log);
                    log!(log, "[unlock under `entries`]");
                    self.m_unlock(s, a, k, o, log);
                    log!(log, "drops the guard's Arc");
                    set!(St::DropHeld);
                }
            }
            St::Unlocked | St::Cancelled if self.cfg.clone_outlives_handle => {
                // The whole of `EntryHandle::drop` in one step, while tokio's `Arc` clone still exists.
                // The count includes that clone, so this is never "the last reference".
                self.e_lock(s, a, log);
                let count = s.count(k, o);
                log!(
                    log,
                    "EntryHandle::drop first [P5/P11 order off]: e{o} has {count} references, somebody else will clean up; drops its ReplicaArc"
                );
                set!(St::LateClone);
                self.e_unlock(s, a, log);
            }
            St::Unlocked => {
                // ... and then the `Arc` inside the OwnedMutexGuard
                log!(log, "drops the guard's Arc of e{o}");
                set!(St::DropHandle);
            }
            St::Cancelled => {
                log!(log, "drops the lock future's Arc of e{o}");
                set!(if self.cfg.waiter_has_handle {
                    St::DropHandle
                } else {
                    St::DropBare
                });
            }

            // ----- EntryHandle::drop -> _delete_if_unlocked_none_and_nobody_waiting_for_lock -----
            St::DropHandle => {
                if self.cfg.rule_2c_lock && !self.cfg.rule_2c_check_locked {
                    // The count check of `_delete_if_...` moved in front of `_entries()`
                    let count = s.count(k, o);
                    if count == 1 {
                        log!(
                            log,
                            "e{o} has 1 reference, checked without `entries`: takes this for the last one [2C check outside]"
                        );
                        set!(St::DropDecided);
                    } else {
                        log!(
                            log,
                            "e{o} has {count} references, checked without `entries`: drops its ReplicaArc [2C check outside]"
                        );
                        s.actors[a].slots[k] = IDLE;
                    }
                } else if self.cfg.rule_2c_lock {
                    self.e_lock(s, a, log);
                    self.drop_check(s, a, k, log);
                } else {
                    log!(
                        log,
                        "drops its ReplicaArc of e{o} without `entries` and without cleanup [MUT-B]"
                    );
                    s.actors[a].slots[k] = IDLE;
                }
            }
            St::DropDecided => {
                self.e_lock(s, a, log);
                set!(St::DropIn1);
            }
            St::DropHeld => self.drop_check(s, a, k, log),
            St::DropIn1 => {
                // `entry.try_lock().expect("We're the only one who has access to this mutex. Locking can't fail.")`
                if self.m_try(s, a, k, o) {
                    log!(log, "locks e{o} through a plain reference");
                    set!(St::DropIn2);
                } else if self.cfg.remove_referenced {
                    log!(log, "e{o} is locked, leaves it alone; drops its ReplicaArc");
                    s.actors[a].slots[k] = IDLE;
                    self.e_unlock(s, a, log);
                } else {
                    log!(log, "try_lock of e{o} fails");
                    self.event(s, EV_ASSERT_DELETE_TRY_LOCK, log);
                    s.actors[a].slots[k] = IDLE;
                    self.e_unlock(s, a, log);
                }
            }
            St::DropIn2 => {
                // `if locked.value.is_none() { entries.remove(key) ... }`, then `locked` gets dropped
                if !s.keys[k].objs[o].value {
                    log!(log, "e{o} has no value");
                    self.map_remove(s, k, o, EV_ASSERT_DELETE_REMOVE, log);
                } else {
                    log!(log, "e{o} has a value and stays");
                }
                self.m_unlock(s, a, k, o, log);
                set!(St::DropIn3);
            }
            St::DropIn3 => {
                log!(log, "drops its ReplicaArc of e{o}");
                s.actors[a].slots[k] = IDLE;
                self.e_unlock(s, a, log);
            }
            St::DropBare => {
                log!(
                    log,
                    "drops its bare ReplicaArc of e{o} without `entries` and without cleanup [MUT-D]"
                );
                s.actors[a].slots[k] = IDLE;
            }
        }
    }

    /// `_delete_if_unlocked_none_and_nobody_waiting_for_lock` up to the count check.
    /// `a` holds `entries` and one reference.
    fn drop_check(&self, s: &mut State, a: usize, k: usize, log: &mut impl Log) {
        let o = s.actors[a].slots[k].obj as usize;
        if !self.cfg.rule_2c_cleanup {
            log!(
                log,
                "drops its ReplicaArc of e{o}, no cleanup [2C cleanup off]"
            );
            s.actors[a].slots[k] = IDLE;
            self.e_unlock(s, a, log);
            return;
        }
        let count = s.count(k, o);
        let last = if self.cfg.remove_referenced {
            // No count check: remove the entry if it can be locked and has no value
            true
        } else if self.cfg.last_ref_off_by_one {
            count <= 2
        } else {
            count == 1
        };
        if last && self.cfg.remove_referenced {
            log!(
                log,
                "e{o} has {count} reference(s): doesn't look at the count [P3 off]"
            );
            s.actors[a].slots[k].st = St::DropIn1;
        } else if last {
            log!(
                log,
                "e{o} has {count} reference(s): takes this for the last one"
            );
            s.actors[a].slots[k].st = St::DropIn1;
        } else {
            log!(
                log,
                "e{o} has {count} references: somebody else will clean up; drops its ReplicaArc"
            );
            s.actors[a].slots[k] = IDLE;
            self.e_unlock(s, a, log);
        }
    }

    // ----- lock_all_unlocked -----

    fn scan_step(&self, s: &mut State, a: usize, act: Act, log: &mut impl Log) {
        let Op::Scan {
            visited,
            cur,
            ph,
            took,
        } = s.actors[a].op
        else {
            unreachable!()
        };
        let set = |s: &mut State, visited: u8, cur: u8, ph: ScanPh, took: bool| {
            s.actors[a].op = Op::Scan {
                visited,
                cur,
                ph,
                took,
            };
        };
        match (ph, act) {
            (ScanPh::Pick, Act::ScanVisit(k)) => {
                // `let mutex = PrimaryArc::clone(mutex); match mutex.try_lock_owned() {`: the two clones
                log!(
                    log,
                    "scan gets to k{k}: makes a ReplicaArc of e{} and the clone for try_lock_owned",
                    s.keys[k as usize].map
                );
                set(s, visited | (1 << k), k, ScanPh::Cloned, took);
            }
            (ScanPh::Pick, Act::Step) => {
                log!(log, "scan is through");
                s.actors[a].op = Op::None;
                self.e_unlock(s, a, log);
            }
            (ScanPh::Cloned, Act::Step) => {
                let k = cur as usize;
                let o = s.keys[k].map as usize;
                if self.m_try(s, a, k, o) {
                    log!(log, "scan locks e{o} of k{k}");
                    set(s, visited, cur, ScanPh::Locked, took);
                } else {
                    log!(log, "scan finds e{o} of k{k} locked, drops the clone");
                    set(s, visited, cur, ScanPh::Release, took);
                }
            }
            (ScanPh::Locked, Act::Step) => {
                // The entry has no value: "we skip it"
                let k = cur as usize;
                let o = s.keys[k].map as usize;
                log!(log, "e{o} of k{k} has no value, scan skips it:");
                self.m_unlock(s, a, k, o, log);
                set(s, visited, cur, ScanPh::Release, took);
            }
            (ScanPh::Locked, Act::ScanTake) => {
                let k = cur as usize;
                let o = s.keys[k].map;
                log!(log, "scan keeps e{o} of k{k} locked: guard");
                s.actors[a].slots[k] = Slot {
                    st: St::Guard,
                    obj: o,
                };
                set(s, visited, NONE, ScanPh::Pick, true);
            }
            (ScanPh::Locked, Act::ScanStop) => {
                let k = cur as usize;
                let o = s.keys[k].map as usize;
                log!(log, "scan stops at e{o} of k{k}:");
                self.m_unlock(s, a, k, o, log);
                set(s, visited, cur, ScanPh::ReleaseEnd, took);
            }
            (ScanPh::Locked, Act::ScanPanic) => {
                // `_make_guard(this.clone(), key.clone(), mutex, guard)`: K::clone panics. Unwinding
                // drops `guard` and `mutex`, then `previously_unlocked_entries` with the guards made
                // so far, and only then `entries`. Guard::drop locks `entries`.
                let k = cur as usize;
                let o = s.keys[k].map as usize;
                log!(
                    log,
                    "K::clone panics while the scan makes the guard for k{k}:"
                );
                self.m_unlock(s, a, k, o, log);
                log!(
                    log,
                    "unwinding drops the guards the scan has made, which locks `entries` on the thread that holds it"
                );
                s.actors[a].op = Op::Stuck;
            }
            (ScanPh::Release, Act::Step) => {
                log!(log, "scan drops its ReplicaArc of the entry of k{cur}");
                set(s, visited, NONE, ScanPh::Pick, took);
            }
            (ScanPh::ReleaseEnd, Act::Step) => {
                log!(
                    log,
                    "scan drops its ReplicaArc of the entry of k{cur} and ends"
                );
                s.actors[a].op = Op::None;
                self.e_unlock(s, a, log);
            }
            other => unreachable!("{other:?}"),
        }
    }

    // ----- _lock_up_to_n_first_unlocked_entries -----

    /// The keys whose entries the eviction scan can still get to.
    fn evict_candidates(&self, s: &State, key: u8, visited: u8) -> impl Iterator<Item = usize> {
        let keys = self.cfg.keys;
        let in_map: [bool; MAXK] = std::array::from_fn(|k| s.keys[k].map != NONE);
        (0..keys).filter(move |&k| k as u8 != key && visited & (1 << k) == 0 && in_map[k])
    }

    fn evict_step(&self, s: &mut State, a: usize, act: Act, log: &mut impl Log) {
        let Op::Evict {
            key,
            try_,
            visited,
            cur,
            ph,
            need,
            got,
        } = s.actors[a].op
        else {
            unreachable!()
        };
        let set = |s: &mut State, visited: u8, cur: u8, ph: EvPh, got: u8| {
            s.actors[a].op = Op::Evict {
                key,
                try_,
                visited,
                cur,
                ph,
                need,
                got,
            };
        };
        match (ph, act) {
            (EvPh::Pick, Act::EvictVisit(k)) => {
                let o = s.keys[k as usize].map as usize;
                let visited = visited | (1 << k);
                // `if mutex.num_replicas() > 0 && mutex.is_locked() { continue; }`
                if s.count(k as usize, o) > 0 {
                    if self.m_try(s, a, k as usize, o) {
                        log!(
                            log,
                            "eviction scan gets to k{k}: e{o} is referenced; is_locked() locks it for a moment"
                        );
                        set(s, visited, k, EvPh::ProbeHeld, got);
                    } else {
                        log!(
                            log,
                            "eviction scan gets to k{k}: e{o} is referenced and locked, skips it"
                        );
                        set(s, visited, NONE, EvPh::Pick, got);
                    }
                } else {
                    log!(
                        log,
                        "eviction scan gets to k{k}: nobody has a reference to e{o}; makes a ReplicaArc and the clone for try_lock_owned"
                    );
                    set(s, visited, k, EvPh::Cloned, got);
                }
            }
            (EvPh::Pick, Act::Step) => {
                // The loop is done
                if got == 0 {
                    // `if locked.is_empty() { break entries; }`
                    log!(
                        log,
                        "eviction scan got nothing, the call goes on over the limit"
                    );
                    s.actors[a].op = Op::None;
                    let flavor = if try_ { Flavor::Try } else { Flavor::Lock };
                    self.lookup(s, a, key as usize, flavor, log);
                } else {
                    log!(log, "eviction scan is done, on_evict gets {got} guard(s)");
                    s.actors[a].op = Op::EvictUser { key, try_ };
                    self.e_unlock(s, a, log);
                }
            }
            (EvPh::ProbeHeld, Act::Step) => {
                // The temporary MutexGuard of `self.inner.try_lock()` in `PrimaryArc::is_locked`
                let k = cur as usize;
                let o = s.keys[k].map as usize;
                log!(log, "is_locked() of e{o}:");
                self.m_unlock(s, a, k, o, log);
                set(s, visited, cur, EvPh::AfterProbe, got);
            }
            (EvPh::AfterProbe, Act::Step) => {
                log!(
                    log,
                    "eviction scan makes a ReplicaArc of the entry of k{cur} and the clone for try_lock_owned"
                );
                set(s, visited, cur, EvPh::Cloned, got);
            }
            (EvPh::Cloned, Act::Step) => {
                let k = cur as usize;
                let o = s.keys[k].map as usize;
                if self.m_try(s, a, k, o) {
                    if s.keys[k].objs[o].value {
                        if s.actors[a].slots[k] == IDLE {
                            log!(log, "eviction scan locks e{o} of k{k} for eviction");
                            s.actors[a].slots[k] = Slot {
                                st: St::Guard,
                                obj: o as u8,
                            };
                            set(s, visited, NONE, EvPh::Pick, got + 1);
                        } else {
                            // The actor has a reference to another entry object of this key.
                            // That needs a broken protocol; the model doesn't follow it further.
                            self.event(s, EV_MODEL_BOUND, log);
                        }
                    } else {
                        log!(log, "eviction scan locks e{o} of k{k}, which has no value");
                        set(s, visited, cur, EvPh::LockedNone, got);
                    }
                } else {
                    log!(
                        log,
                        "eviction scan finds e{o} of k{k} locked by now, drops the clone"
                    );
                    set(s, visited, cur, EvPh::FailedTry, got);
                }
            }
            (EvPh::LockedNone, Act::Step) => {
                // `assert!(mutex.num_replicas() > 2, "Invariant violated");`
                let k = cur as usize;
                let o = s.keys[k].map as usize;
                if s.count(k, o) <= 2 {
                    log!(log, "num_replicas() of e{o} is {}", s.count(k, o));
                    self.event(s, EV_ASSERT_EVICT_NONE, log);
                }
                self.m_unlock(s, a, k, o, log);
                set(s, visited, cur, EvPh::Release, got);
            }
            (EvPh::FailedTry, Act::Step) => {
                // `assert!(mutex.num_replicas() > 1, "Invariant violated");`
                let k = cur as usize;
                let o = s.keys[k].map as usize;
                if s.count(k, o) <= 1 {
                    log!(log, "num_replicas() of e{o} is {}", s.count(k, o));
                    self.event(s, EV_ASSERT_EVICT_LOCKED, log);
                }
                log!(log, "eviction scan drops its ReplicaArc of e{o}");
                set(s, visited, NONE, EvPh::Pick, got);
            }
            (EvPh::Release, Act::Step) => {
                log!(
                    log,
                    "eviction scan drops its ReplicaArc of the entry of k{cur}"
                );
                set(s, visited, NONE, EvPh::Pick, got);
            }
            other => unreachable!("{other:?}"),
        }
    }

    // ----- enabled actions -----

    /// The actions that actor `a` can take in state `s`.
    pub fn actor_actions(&self, s: &State, a: usize, out: &mut Vec<Act>) {
        if s.err != 0 {
            return;
        }
        let cfg = &self.cfg;
        let actor = &s.actors[a];
        match actor.op {
            Op::Stuck => return,
            Op::Scan {
                visited,
                cur,
                ph,
                took,
            } => {
                match ph {
                    ScanPh::Pick => {
                        let before = out.len();
                        for k in 0..cfg.keys {
                            if visited & (1 << k) == 0 && s.keys[k].map != NONE {
                                out.push(Act::ScanVisit(k as u8));
                            }
                        }
                        if out.len() == before {
                            out.push(Act::Step);
                        }
                    }
                    ScanPh::Cloned | ScanPh::Release | ScanPh::ReleaseEnd => out.push(Act::Step),
                    ScanPh::Locked => {
                        let k = cur as usize;
                        let o = s.keys[k].map as usize;
                        if s.keys[k].objs[o].value {
                            // The scan can only make a guard for an actor that has nothing for the key.
                            // Otherwise the try_lock above fails, unless the protocol is broken.
                            if actor.slots[k] == IDLE {
                                out.push(Act::ScanTake);
                                if cfg.key_clone_panics && took {
                                    out.push(Act::ScanPanic);
                                }
                            }
                            out.push(Act::ScanStop);
                        } else {
                            out.push(Act::Step);
                        }
                    }
                }
                return;
            }
            Op::Evict {
                key,
                visited,
                ph,
                need,
                got,
                ..
            } => {
                match ph {
                    EvPh::Pick => {
                        let before = out.len();
                        if got < need {
                            for k in self.evict_candidates(s, key, visited) {
                                out.push(Act::EvictVisit(k as u8));
                            }
                        }
                        if out.len() == before {
                            out.push(Act::Step);
                        }
                    }
                    _ => out.push(Act::Step),
                }
                return;
            }
            Op::LimitWait { .. } => {
                if s.eh == NONE {
                    out.push(Act::Step);
                }
                return;
            }
            Op::None | Op::EvictUser { .. } => {}
        }

        // In the middle of code on one of the slots?
        if let Some(k) = (0..cfg.keys).find(|&k| actor.slots[k].st.transient()) {
            let st = actor.slots[k].st;
            if !self.slot_needs_entries(st) || s.eh == NONE {
                out.push(Act::Step);
            }
            if st == St::Handle && cfg.cancel && cfg.waiter_has_handle {
                // The request ends before it started to wait: blocking_lock panics in an async
                // context, or a stream is dropped before it polled the future it just made.
                out.push(Act::Cancel(k as u8));
            }
            return;
        }

        for k in 0..cfg.keys {
            let slot = actor.slots[k];
            let k8 = k as u8;
            match slot.st {
                St::Idle => {
                    if actor.op == Op::None && s.eh == NONE {
                        out.push(Act::Lock(k8));
                        if cfg.try_lock {
                            out.push(Act::TryLock(k8));
                        }
                        if cfg.stream && s.keys[k].map != NONE {
                            out.push(Act::PeekLock(k8));
                        }
                        if cfg.limit.is_some() {
                            out.push(Act::LockLimit(k8));
                            if cfg.try_lock {
                                out.push(Act::TryLockLimit(k8));
                            }
                        }
                    }
                }
                St::Guard => {
                    if s.keys[k].objs[slot.obj as usize].value {
                        out.push(Act::Remove(k8));
                    } else {
                        out.push(Act::Insert(k8));
                    }
                    out.push(Act::Unlock(k8));
                }
                St::Queued | St::NoRefQueued => {
                    if cfg.cancel {
                        out.push(Act::Cancel(k8));
                    }
                }
                St::Handed | St::NoRefHanded => {
                    out.push(Act::Complete(k8));
                    if cfg.cancel {
                        out.push(Act::Cancel(k8));
                    }
                }
                _ => unreachable!("transient slots are handled above"),
            }
        }
        match actor.op {
            Op::None => {
                if cfg.scan && s.eh == NONE {
                    out.push(Act::Scan);
                }
            }
            Op::EvictUser { .. } => {
                out.push(Act::EvictReturnOk);
                out.push(Act::EvictReturnErr);
            }
            _ => {}
        }
    }

    // ----- one step -----

    fn apply(&self, s: &mut State, a: usize, act: Act, log: &mut impl Log) {
        match act {
            Act::Lock(k) => {
                self.e_lock(s, a, log);
                self.lookup(s, a, k as usize, Flavor::Lock, log);
            }
            Act::TryLock(k) => {
                self.e_lock(s, a, log);
                self.lookup(s, a, k as usize, Flavor::Try, log);
            }
            Act::PeekLock(k) => {
                // `entries.peek(&key).map(PrimaryArc::clone)` in LockAllEntriesStream::poll_next
                let o = s.keys[k as usize].map;
                self.e_lock(s, a, log);
                log!(log, "stream finds e{o} for k{k} and makes a ReplicaArc");
                s.actors[a].slots[k as usize] = Slot {
                    st: St::SHandle,
                    obj: o,
                };
                self.e_unlock(s, a, log);
            }
            Act::LockLimit(k) => self.limit_enter(s, a, k as usize, false, log),
            Act::TryLockLimit(k) => self.limit_enter(s, a, k as usize, true, log),
            Act::Insert(k) => {
                let o = s.actors[a].slots[k as usize].obj as usize;
                log!(log, "inserts a value into e{o} of k{k}");
                s.keys[k as usize].objs[o].value = true;
            }
            Act::Remove(k) => {
                let o = s.actors[a].slots[k as usize].obj as usize;
                log!(log, "removes the value of e{o} of k{k}");
                s.keys[k as usize].objs[o].value = false;
            }
            Act::Unlock(k) => {
                // `if handle.mutex().num_replicas() == OUR_REFERENCES {`, without `entries`
                let o = s.actors[a].slots[k as usize].obj as usize;
                let count = s.count(k as usize, o);
                if count == 2 {
                    log!(
                        log,
                        "drops its guard for k{k}; first check: nobody else has a reference to e{o}"
                    );
                    s.actors[a].slots[k as usize].st = St::UnlFast;
                } else {
                    log!(
                        log,
                        "drops its guard for k{k}; first check: e{o} has {count} references"
                    );
                    s.actors[a].slots[k as usize].st = St::UnlSlow;
                }
            }
            Act::Complete(k) => {
                if s.actors[a].slots[k as usize].st == St::NoRefHanded {
                    log!(
                        log,
                        "its lock future for k{k} returns; makes its ReplicaArc and the guard's Arc now [P6 off]: guard"
                    );
                } else {
                    log!(log, "its lock future for k{k} returns: guard");
                }
                s.actors[a].slots[k as usize].st = St::Guard;
            }
            Act::Cancel(k) => {
                let Slot { st, obj } = s.actors[a].slots[k as usize];
                match st {
                    St::Handle => {
                        log!(log, "gives up its lock request for k{k} before it waits");
                        s.actors[a].slots[k as usize].st = St::DropHandle;
                    }
                    St::Queued => {
                        // tokio's `Acquire::drop`: out of the queue
                        log!(log, "gives up its lock request for k{k}: leaves the queue");
                        self.m_dequeue(s, a, k as usize, obj as usize);
                        s.actors[a].slots[k as usize].st = St::Cancelled;
                    }
                    St::Handed if self.cfg.cancel_keeps_lock => {
                        log!(
                            log,
                            "gives up its lock request for k{k}, which has the lock already, and doesn't release it [P11 off]"
                        );
                        s.keys[k as usize].objs[obj as usize].holder = LOST;
                        s.actors[a].slots[k as usize].st = St::Cancelled;
                    }
                    St::Handed => {
                        // tokio's `Acquire::drop`: gives the permit back, which can wake the next one
                        log!(
                            log,
                            "gives up its lock request for k{k}, which has the lock already:"
                        );
                        self.m_unlock(s, a, k as usize, obj as usize, log);
                        s.actors[a].slots[k as usize].st = St::Cancelled;
                    }
                    St::NoRefQueued => {
                        log!(log, "gives up its lock request for k{k}: leaves the queue");
                        self.m_dequeue(s, a, k as usize, obj as usize);
                        s.actors[a].slots[k as usize] = IDLE;
                    }
                    St::NoRefHanded => {
                        log!(
                            log,
                            "gives up its lock request for k{k}, which has the lock already:"
                        );
                        self.m_unlock(s, a, k as usize, obj as usize, log);
                        s.actors[a].slots[k as usize] = IDLE;
                    }
                    other => unreachable!("{other:?}"),
                }
            }
            Act::Scan => {
                self.e_lock(s, a, log);
                log!(log, "starts lock_all_unlocked");
                s.actors[a].op = Op::Scan {
                    visited: 0,
                    cur: NONE,
                    ph: ScanPh::Pick,
                    took: false,
                };
            }
            Act::ScanVisit(_) | Act::ScanTake | Act::ScanStop | Act::ScanPanic => {
                self.scan_step(s, a, act, log)
            }
            Act::EvictVisit(_) => self.evict_step(s, a, act, log),
            Act::EvictReturnOk => {
                let Op::EvictUser { key, try_ } = s.actors[a].op else {
                    unreachable!()
                };
                log!(log, "on_evict returns Ok");
                s.actors[a].op = Op::LimitWait { key, try_ };
            }
            Act::EvictReturnErr => {
                log!(log, "on_evict returns Err, the locking call ends");
                s.actors[a].op = Op::None;
            }
            Act::Step => match s.actors[a].op {
                Op::Scan { .. } => self.scan_step(s, a, act, log),
                Op::Evict { .. } => self.evict_step(s, a, act, log),
                Op::LimitWait { key, try_ } => self.limit_enter(s, a, key as usize, try_, log),
                Op::None | Op::EvictUser { .. } => {
                    let k = (0..self.cfg.keys)
                        .find(|&k| s.actors[a].slots[k].st.transient())
                        .expect("Step is only enabled if code is running");
                    self.slot_step(s, a, k, log);
                }
                Op::Stuck => unreachable!(),
            },
        }
    }

    /// The entry object that the code of `a` is working on while it holds `entries`, if any.
    fn object_in_work(&self, s: &State, a: usize) -> Option<(usize, usize)> {
        let actor = &s.actors[a];
        match actor.op {
            Op::Scan { cur, .. } | Op::Evict { cur, .. } => {
                if cur == NONE {
                    None
                } else {
                    Some((cur as usize, s.keys[cur as usize].map as usize))
                }
            }
            _ => (0..self.cfg.keys)
                .find(|&k| actor.slots[k].st.transient())
                .map(|k| (k, actor.slots[k].obj as usize)),
        }
    }

    /// Reduction: goes on with the steps of `a` for as long as `a` holds `entries`, has no choice,
    /// and works on an entry object that no other actor has in a slot.
    ///
    /// Such steps commute with every step of every other actor: the others can't get at the entry
    /// (they have no reference, and a lookup needs `entries`; an actor that has only looked the
    /// entry up without rule 2A has it in a slot and counts), and what the steps do to the map is
    /// under `entries`. So running them right away loses no behaviour of the others, and the states
    /// in between only differ in the private part of `a`.
    fn collapse(&self, s: &mut State, a: usize, log: &mut impl Log) {
        let mut acts = Vec::new();
        loop {
            if s.err != 0 || s.eh != a as u8 {
                return;
            }
            acts.clear();
            self.actor_actions(s, a, &mut acts);
            if acts.len() != 1 || acts[0] != Act::Step {
                return;
            }
            let Some((k, o)) = self.object_in_work(s, a) else {
                // Between two entries of a scan. If all that is left is to unlock `entries`, that
                // can go into this step as well: unlocking is a left mover.
                let only_unlocks_entries = match s.actors[a].op {
                    Op::Scan { .. } => true,
                    Op::Evict { got, .. } => got > 0,
                    _ => false,
                };
                if only_unlocks_entries {
                    self.apply(s, a, Act::Step, log);
                }
                return;
            };
            let reachable_by_others = s
                .actors
                .iter()
                .enumerate()
                .any(|(b, actor)| b != a && actor.slots[k].obj as usize == o);
            if reachable_by_others {
                return;
            }
            self.apply(s, a, Act::Step, log);
        }
    }

    /// The state after `action`, and a description of what the action did.
    pub fn step(&self, last: &State, action: Action, log: &mut impl Log) -> State {
        let mut s = last.clone();
        let a = action.actor as usize;
        self.apply(&mut s, a, action.act, log);
        if self.cfg.collapse {
            self.collapse(&mut s, a, log);
        }
        self.normalize(&mut s, log);
        s
    }

    /// Whether actor `a` has an enabled action.
    pub fn can_move(&self, s: &State, a: usize) -> bool {
        let mut acts = Vec::new();
        self.actor_actions(s, a, &mut acts);
        !acts.is_empty()
    }
}

// ---------------------------------------------------------------------------------------------
// Properties
// ---------------------------------------------------------------------------------------------

pub const P_S1: &str = "S1 a key has at most one lock owner";
pub const P_S2: &str = "S2 references point to the entry that is in the map";
pub const P_REMOVE: &str = "REMOVE an entry is only removed through a reference to it";
pub const P_INV2: &str = "INV2 an entry without value is referenced (or `entries` is locked)";
pub const P_CLEAN: &str = "CLEAN no entry without value when nobody is active";
pub const P_INV3: &str = "INV3 no waker is called while `entries` is held";
pub const P_ASSERT: &str = "ASSERT no internal assert/expect fires";
pub const P_VALUE: &str = "VALUE no value is lost";
pub const P_DEADLOCK: &str = "DEADLOCK the holder of `entries` can always go on";
pub const P_FREE: &str = "FREE no entry is locked when nobody is active";
pub const P_BOUND: &str = "BOUND the model's bounds are not hit";
pub const P_SANE: &str = "SANE the model state is consistent";

/// The safety properties, in the order of [`Model::properties`].
pub const SAFETY: [&str; 12] = [
    P_S1, P_S2, P_REMOVE, P_INV2, P_CLEAN, P_FREE, P_INV3, P_ASSERT, P_VALUE, P_DEADLOCK, P_BOUND,
    P_SANE,
];

fn p_s1(m: &LockableModel, s: &State) -> bool {
    (0..m.cfg.keys).all(|k| {
        s.actors
            .iter()
            .filter(|actor| actor.slots[k].st.owns_lock())
            .count()
            <= 1
    })
}

fn p_s2(m: &LockableModel, s: &State) -> bool {
    // `DropIn3` is the one place where the code holds a reference to an entry that isn't in the
    // map (anymore): the cleanup that has just removed it, under `entries`.
    (0..m.cfg.keys).all(|k| {
        s.actors.iter().all(|actor| {
            let slot = actor.slots[k];
            (slot.st.refs() == 0 && !slot.st.pins())
                || slot.st == St::DropIn3
                || slot.obj == s.keys[k].map
        })
    })
}

fn p_remove(_m: &LockableModel, s: &State) -> bool {
    s.err & EV_FOREIGN_REMOVE == 0
}

fn p_inv2(m: &LockableModel, s: &State) -> bool {
    s.eh != NONE
        || (0..m.cfg.keys).all(|k| {
            let o = s.keys[k].map;
            o == NONE || s.keys[k].objs[o as usize].value || s.count(k, o as usize) > 0
        })
}

fn p_clean(m: &LockableModel, s: &State) -> bool {
    !s.quiescent()
        || (0..m.cfg.keys).all(|k| {
            let o = s.keys[k].map;
            (o == NONE || s.keys[k].objs[o as usize].value)
                && (0..MAXO).all(|i| i == o as usize || s.keys[k].objs[i] == NO_OBJ)
        })
}

fn p_free(m: &LockableModel, s: &State) -> bool {
    !s.quiescent() || (0..m.cfg.keys).all(|k| s.keys[k].objs.iter().all(|obj| obj.holder == NONE))
}

fn p_inv3(_m: &LockableModel, s: &State) -> bool {
    s.err & EV_WAKE_UNDER_ENTRIES == 0
}

fn p_assert(_m: &LockableModel, s: &State) -> bool {
    s.err & EV_ASSERTS == 0
}

fn p_value(m: &LockableModel, s: &State) -> bool {
    // A value in an entry that isn't in the map is lost: no later lock request can find it.
    s.err & EV_VALUE_LOST == 0
        && (0..m.cfg.keys)
            .all(|k| (0..MAXO).all(|o| !s.keys[k].objs[o].value || s.keys[k].map as usize == o))
}

fn p_deadlock(m: &LockableModel, s: &State) -> bool {
    // The code never waits for anything while it holds `entries`. If the holder can't go on,
    // nobody who needs `entries` ever can.
    s.eh == NONE || s.err != 0 || m.can_move(s, s.eh as usize)
}

fn p_bound(_m: &LockableModel, s: &State) -> bool {
    s.err & EV_MODEL_BOUND == 0
}

/// Checks that the redundant parts of the state agree. This is about the model, not the crate.
fn p_sane(m: &LockableModel, s: &State) -> bool {
    if s.err & EV_MODEL_BOUND != 0 {
        // The step that hit the bound was not carried out in full. `P_BOUND` reports the state.
        return true;
    }
    let n = m.cfg.actors;
    let keys = m.cfg.keys;
    // `entries` is held by exactly the actor whose code says so
    let mut holders = 0;
    for (a, actor) in s.actors.iter().enumerate() {
        let in_slot = (0..keys).any(|k| actor.slots[k].st.holds_entries());
        let holds = actor.op.holds_entries() || in_slot;
        if holds {
            holders += 1;
            if s.eh != a as u8 {
                return false;
            }
        }
        // at most one piece of code per actor
        let transient = (0..keys).filter(|&k| actor.slots[k].st.transient()).count();
        // (`Stuck` keeps the slot or scan state of the code that got stuck)
        let in_scan = matches!(
            actor.op,
            Op::Scan { .. } | Op::Evict { .. } | Op::LimitWait { .. }
        );
        if transient + in_scan as usize > 1 {
            return false;
        }
        if a >= n && *actor != NO_ACTOR {
            return false;
        }
    }
    if (s.eh != NONE) != (holders == 1) {
        return false;
    }
    for k in 0..keys {
        for o in 0..MAXO {
            let obj = &s.keys[k].objs[o];
            let exists = s.alive(k, o);
            if !exists && *obj != NO_OBJ {
                return false;
            }
            // the holder of the mutex is the actor whose code says so
            let mut holder = NONE;
            for (a, actor) in s.actors.iter().enumerate() {
                let by_slot = actor.slots[k].obj as usize == o && actor.slots[k].st.holds_mutex();
                let by_scan = s.keys[k].map as usize == o
                    && match actor.op {
                        Op::Scan { cur, ph, .. } => cur as usize == k && ph == ScanPh::Locked,
                        Op::Evict { cur, ph, .. } => {
                            cur as usize == k && matches!(ph, EvPh::ProbeHeld | EvPh::LockedNone)
                        }
                        _ => false,
                    };
                if by_slot || by_scan {
                    if holder != NONE {
                        return false;
                    }
                    holder = a as u8;
                }
            }
            if obj.holder != holder && !(obj.holder == LOST && holder == NONE) {
                return false;
            }
            // the queue holds exactly the actors that are `Queued` on this object, and only if it is locked
            if obj.qlen > 0 && obj.holder == NONE {
                return false;
            }
            for (a, actor) in s.actors.iter().enumerate() {
                let queued = actor.slots[k].obj as usize == o && actor.slots[k].st.queued();
                let in_queue = obj.queue[..obj.qlen as usize].contains(&(a as u8));
                if queued != in_queue {
                    return false;
                }
            }
        }
    }
    true
}

// Reachability witnesses: the checker must find an example for each of them, otherwise the model
// doesn't do what it is supposed to model and the safety results mean nothing.
pub const W_HANDOFF: &str = "a waiting lock request is handed the lock";
pub const W_QUEUE2: &str = "two lock requests wait for the same entry";
pub const W_FAST: &str = "an unlock takes the path under `entries`";
pub const W_SLOW: &str = "an unlock takes the path that unlocks without `entries`";
pub const W_RECHECK: &str = "the second count check of an unlock fails";
pub const W_CLEANUP: &str = "an EntryHandle removes an entry without value";
pub const W_VALUE: &str = "an entry with a value that nobody references";
pub const W_SCAN_TAKE: &str = "the scan returns a guard";
pub const W_SCAN_MOMENT: &str =
    "the scan has an entry locked that another actor has a reference to";
pub const W_EVICT: &str = "the eviction scan hands entries to on_evict";
pub const W_EVICT_PROBE: &str = "is_locked() of the eviction scan has an entry locked";
pub const W_STUCK: &str = "a thread waits for `entries` while it holds it";
// The places where the scans call a waker under `entries` (the TODO at invariant 3), one each
pub const W_INV3_SCAN_STOP: &str = "waker under `entries`: lock_all_unlocked stops at an entry";
pub const W_INV3_SCAN_SKIP: &str =
    "waker under `entries`: lock_all_unlocked skips an entry without value";
pub const W_INV3_EVICT_PROBE: &str = "waker under `entries`: is_locked() of the eviction scan";
pub const W_INV3_EVICT_SKIP: &str =
    "waker under `entries`: the eviction scan unlocks an entry without value";

/// A waker was called under `entries` by the step that took the holder of `entries` to `phase`.
fn woke_in(s: &State, phase: impl Fn(Op) -> bool) -> bool {
    s.err & EV_WAKE_UNDER_ENTRIES != 0 && s.eh != NONE && phase(s.actors[s.eh as usize].op)
}

fn any_slot(s: &State, f: impl Fn(St) -> bool) -> bool {
    s.actors
        .iter()
        .any(|actor| actor.slots.iter().any(|slot| f(slot.st)))
}

impl Model for LockableModel {
    type State = State;
    type Action = Action;

    fn init_states(&self) -> Vec<State> {
        vec![State::new()]
    }

    fn actions(&self, s: &State, actions: &mut Vec<Action>) {
        let mut acts = Vec::new();
        for a in 0..self.cfg.actors {
            acts.clear();
            self.actor_actions(s, a, &mut acts);
            actions.extend(acts.iter().map(|&act| Action {
                actor: a as u8,
                act,
            }));
        }
    }

    fn next_state(&self, last: &State, action: Action) -> Option<State> {
        Some(self.step(last, action, &mut NoLog))
    }

    fn format_action(&self, action: &Action) -> String {
        format!("A{} {:?}", action.actor, action.act)
    }

    fn format_step(&self, last: &State, action: Action) -> Option<String> {
        let mut log = Vec::new();
        let next = self.step(last, action, &mut log);
        Some(format!(
            "{}\n    => {}",
            log.join("; "),
            fmt_state(self, &next)
        ))
    }

    fn properties(&self) -> Vec<Property<Self>> {
        let cfg = &self.cfg;
        let mut properties = vec![
            Property::<Self>::always(P_S1, p_s1),
            Property::<Self>::always(P_S2, p_s2),
            Property::<Self>::always(P_REMOVE, p_remove),
            Property::<Self>::always(P_INV2, p_inv2),
            Property::<Self>::always(P_CLEAN, p_clean),
            Property::<Self>::always(P_FREE, p_free),
            Property::<Self>::always(P_INV3, p_inv3),
            Property::<Self>::always(P_ASSERT, p_assert),
            Property::<Self>::always(P_VALUE, p_value),
            Property::<Self>::always(P_DEADLOCK, p_deadlock),
            Property::<Self>::always(P_BOUND, p_bound),
            Property::<Self>::always(P_SANE, p_sane),
        ];
        if cfg.actors >= 2 {
            properties.push(Property::<Self>::sometimes(W_HANDOFF, |m, s| {
                // A guard that is about to unlock its entry without `entries` while a request waits
                (0..m.cfg.keys).any(|k| {
                    s.actors.iter().any(|actor| {
                        let slot = actor.slots[k];
                        slot.st == St::UnlSlow && s.keys[k].objs[slot.obj as usize].qlen > 0
                    })
                })
            }));
            properties.push(Property::<Self>::sometimes(W_SLOW, |_, s| {
                any_slot(s, |st| st == St::UnlSlow)
            }));
            properties.push(Property::<Self>::sometimes(W_CLEANUP, |_, s| {
                // A handle that is the last reference to an entry without value
                s.actors.iter().any(|actor| {
                    actor.slots.iter().enumerate().any(|(k, slot)| {
                        slot.st == St::DropHandle
                            && s.count(k, slot.obj as usize) == 1
                            && !s.keys[k].objs[slot.obj as usize].value
                    })
                })
            }));
        }
        if cfg.actors >= 3 {
            properties.push(Property::<Self>::sometimes(W_QUEUE2, |_, s| {
                s.keys
                    .iter()
                    .any(|key| key.objs.iter().any(|obj| obj.qlen >= 2))
            }));
        }
        properties.push(Property::<Self>::sometimes(W_FAST, |_, s| {
            any_slot(s, |st| st == St::UnlFast)
        }));
        properties.push(Property::<Self>::sometimes(W_VALUE, |m, s| {
            (0..m.cfg.keys).any(|k| {
                let o = s.keys[k].map;
                o != NONE && s.keys[k].objs[o as usize].value && s.count(k, o as usize) == 0
            })
        }));
        if cfg.actors >= 2 && cfg.recheck {
            properties.push(Property::<Self>::sometimes(W_RECHECK, |m, s| {
                // An unlock that saw 2 references and waits for `entries` while somebody else has got one
                (0..m.cfg.keys).any(|k| {
                    s.actors.iter().any(|actor| {
                        actor.slots[k].st == St::UnlFast
                            && s.count(k, actor.slots[k].obj as usize) > 2
                    })
                })
            }));
        }
        if cfg.scan {
            if cfg.keys >= 2 {
                // With one key the scan is through after its first guard, and that step ends
                // in a state without a scan.
                properties.push(Property::<Self>::sometimes(W_SCAN_TAKE, |_, s| {
                    s.actors
                        .iter()
                        .any(|actor| matches!(actor.op, Op::Scan { took: true, .. }))
                }));
            }
            if cfg.actors >= 2 {
                properties.push(Property::<Self>::sometimes(W_SCAN_MOMENT, |_, s| {
                    s.actors
                        .iter()
                        .enumerate()
                        .any(|(a, actor)| match actor.op {
                            Op::Scan {
                                cur,
                                ph: ScanPh::Locked,
                                ..
                            } => {
                                s.count_others(a, cur as usize, s.keys[cur as usize].map as usize)
                                    > 0
                            }
                            _ => false,
                        })
                }));
            }
        }
        if cfg.limit.is_some() && cfg.keys >= 2 {
            properties.push(Property::<Self>::sometimes(W_EVICT, |_, s| {
                s.actors
                    .iter()
                    .any(|actor| matches!(actor.op, Op::EvictUser { .. }))
            }));
            if cfg.actors >= 2 {
                properties.push(Property::<Self>::sometimes(W_EVICT_PROBE, |_, s| {
                    s.actors.iter().any(|actor| {
                        matches!(
                            actor.op,
                            Op::Evict {
                                ph: EvPh::ProbeHeld,
                                ..
                            }
                        )
                    })
                }));
            }
        }
        let wakers_armed = cfg.armed & EV_WAKE_UNDER_ENTRIES != 0 && cfg.actors >= 2;
        if wakers_armed && cfg.scan {
            properties.push(Property::<Self>::sometimes(W_INV3_SCAN_STOP, |_, s| {
                woke_in(s, |op| {
                    matches!(
                        op,
                        Op::Scan {
                            ph: ScanPh::ReleaseEnd,
                            ..
                        }
                    )
                })
            }));
            properties.push(Property::<Self>::sometimes(W_INV3_SCAN_SKIP, |_, s| {
                woke_in(s, |op| {
                    matches!(
                        op,
                        Op::Scan {
                            ph: ScanPh::Release,
                            ..
                        }
                    )
                })
            }));
        }
        if wakers_armed && cfg.limit.is_some() && cfg.keys >= 2 {
            properties.push(Property::<Self>::sometimes(W_INV3_EVICT_PROBE, |_, s| {
                woke_in(s, |op| {
                    matches!(
                        op,
                        Op::Evict {
                            ph: EvPh::AfterProbe,
                            ..
                        }
                    )
                })
            }));
            properties.push(Property::<Self>::sometimes(W_INV3_EVICT_SKIP, |_, s| {
                woke_in(s, |op| {
                    matches!(
                        op,
                        Op::Evict {
                            ph: EvPh::Release,
                            ..
                        }
                    )
                })
            }));
        }
        if cfg.key_clone_panics && cfg.keys >= 2 {
            properties.push(Property::<Self>::sometimes(W_STUCK, |_, s| {
                s.actors.iter().any(|actor| actor.op == Op::Stuck)
            }));
        }
        if !self.only.is_empty() {
            properties.retain(|property| self.only.contains(&property.name));
        }
        properties
    }
}

// ---------------------------------------------------------------------------------------------
// Symmetry: actors are interchangeable, and so are keys.
// ---------------------------------------------------------------------------------------------

impl State {
    /// Renames keys (`key_perm[old] = new`) and actors (`actor_perm[old] = new`).
    fn permuted(&self, key_perm: &[usize; MAXK], actor_perm: &[usize; MAXA]) -> State {
        let rename_actor = |a: u8| {
            if a == NONE || a == LOST {
                a
            } else {
                actor_perm[a as usize] as u8
            }
        };
        let rename_key = |k: u8| {
            if k == NONE {
                NONE
            } else {
                key_perm[k as usize] as u8
            }
        };
        let rename_mask = |mask: u8| {
            let mut out = 0;
            for (old, new) in key_perm.iter().enumerate() {
                if mask & (1 << old) != 0 {
                    out |= 1 << new;
                }
            }
            out
        };
        let mut out = State::new();
        out.eh = rename_actor(self.eh);
        out.err = self.err;
        for (old_k, key) in self.keys.iter().enumerate() {
            let mut key = *key;
            for obj in &mut key.objs {
                obj.holder = rename_actor(obj.holder);
                for w in &mut obj.queue {
                    *w = rename_actor(*w);
                }
            }
            out.keys[key_perm[old_k]] = key;
        }
        for (old_a, actor) in self.actors.iter().enumerate() {
            let mut slots = [IDLE; MAXK];
            for (old_k, slot) in actor.slots.iter().enumerate() {
                slots[key_perm[old_k]] = *slot;
            }
            let op = match actor.op {
                Op::Scan {
                    visited,
                    cur,
                    ph,
                    took,
                } => Op::Scan {
                    visited: rename_mask(visited),
                    cur: rename_key(cur),
                    ph,
                    took,
                },
                Op::Evict {
                    key,
                    try_,
                    visited,
                    cur,
                    ph,
                    need,
                    got,
                } => Op::Evict {
                    key: rename_key(key),
                    try_,
                    visited: rename_mask(visited),
                    cur: rename_key(cur),
                    ph,
                    need,
                    got,
                },
                Op::EvictUser { key, try_ } => Op::EvictUser {
                    key: rename_key(key),
                    try_,
                },
                Op::LimitWait { key, try_ } => Op::LimitWait {
                    key: rename_key(key),
                    try_,
                },
                Op::None | Op::Stuck => actor.op,
            };
            out.actors[actor_perm[old_a]] = Actor { slots, op };
        }
        out
    }

    /// The state with its actors sorted, for a given renaming of the keys.
    fn with_sorted_actors(&self, key_perm: &[usize; MAXK]) -> State {
        // An actor is told apart from the others by its own state and by its place in the
        // wait queues. Everything else that names an actor follows from the actor's own state.
        let identity: [usize; MAXA] = std::array::from_fn(|a| a);
        let renamed = self.permuted(key_perm, &identity);
        let mut order: [usize; MAXA] = identity;
        let sort_key = |a: usize| {
            let actor = renamed.actors[a];
            let mut places = [NONE; MAXK];
            for k in 0..MAXK {
                let slot = actor.slots[k];
                if slot.st.queued() {
                    let obj = &renamed.keys[k].objs[slot.obj as usize];
                    places[k] = obj.queue[..obj.qlen as usize]
                        .iter()
                        .position(|w| *w == a as u8)
                        .map_or(NONE, |p| p as u8);
                }
            }
            // Actors that do nothing come last, so that the others keep indices below `cfg.actors`
            // and the result is a state of the model again.
            (actor == NO_ACTOR, actor, places)
        };
        order.sort_by_key(|&a| sort_key(a));
        let mut actor_perm = [0; MAXA];
        for (new, old) in order.iter().enumerate() {
            actor_perm[*old] = new;
        }
        let no_key_perm: [usize; MAXK] = std::array::from_fn(|k| k);
        renamed.permuted(&no_key_perm, &actor_perm)
    }

    fn order_key(&self) -> (u8, [Key; MAXK], [Actor; MAXA], u16) {
        (self.eh, self.keys, self.actors, self.err)
    }
}

const _: () = assert!(
    MAXK == 2,
    "State::representative goes through the two orders of two keys"
);

impl Representative for State {
    fn representative(&self) -> Self {
        // MAXK is 2: the identity and the swap.
        let a = self.with_sorted_actors(&[0, 1]);
        let b = self.with_sorted_actors(&[1, 0]);
        if a.order_key() <= b.order_key() { a } else { b }
    }
}

// ---------------------------------------------------------------------------------------------
// Printing
// ---------------------------------------------------------------------------------------------

pub fn fmt_state(m: &LockableModel, s: &State) -> String {
    let mut out = String::new();
    if s.eh == NONE {
        out.push_str("entries free");
    } else {
        let _ = write!(out, "entries held by A{}", s.eh);
    }
    for k in 0..m.cfg.keys {
        let key = &s.keys[k];
        let _ = write!(out, " | k{k}:");
        let mut any = false;
        for o in 0..MAXO {
            let in_map = key.map as usize == o;
            let count = s.count(k, o);
            if !s.alive(k, o) {
                continue;
            }
            any = true;
            let obj = &key.objs[o];
            let _ = write!(
                out,
                " e{o}[{}{}, refs {count}",
                if in_map { "in map" } else { "REMOVED" },
                if obj.value { ", value" } else { ", no value" },
            );
            if obj.holder == LOST {
                out.push_str(", locked for good (the lock was given up without being released)");
            } else if obj.holder != NONE {
                let _ = write!(out, ", locked by A{}", obj.holder);
            }
            if obj.qlen > 0 {
                let waiters: Vec<String> = obj.queue[..obj.qlen as usize]
                    .iter()
                    .map(|w| format!("A{w}"))
                    .collect();
                let _ = write!(out, ", waiting: {}", waiters.join(" "));
            }
            out.push(']');
        }
        if !any {
            out.push_str(" no entry");
        }
    }
    out.push_str(" ||");
    for a in 0..m.cfg.actors {
        let actor = &s.actors[a];
        let _ = write!(out, " A{a}:");
        let mut any = false;
        for k in 0..m.cfg.keys {
            let slot = actor.slots[k];
            if slot != IDLE {
                any = true;
                let _ = write!(out, " k{k}={:?}(e{})", slot.st, slot.obj);
            }
        }
        match actor.op {
            Op::None => {}
            Op::Scan { cur, ph, .. } => {
                any = true;
                if cur == NONE {
                    let _ = write!(out, " scan:{ph:?}");
                } else {
                    let _ = write!(out, " scan:{ph:?}(k{cur})");
                }
            }
            Op::Evict {
                key, cur, ph, got, ..
            } => {
                any = true;
                if cur == NONE {
                    let _ = write!(out, " evict-for-k{key}:{ph:?} got={got}");
                } else {
                    let _ = write!(out, " evict-for-k{key}:{ph:?}(k{cur}) got={got}");
                }
            }
            Op::EvictUser { key, .. } => {
                any = true;
                let _ = write!(out, " in-on_evict-for-k{key}");
            }
            Op::LimitWait { key, .. } => {
                any = true;
                let _ = write!(out, " limit-loop-for-k{key}");
            }
            Op::Stuck => {
                any = true;
                out.push_str(" STUCK(waits for `entries`, which it holds)");
            }
        }
        if !any {
            out.push_str(" -");
        }
    }
    if s.err != 0 {
        let _ = write!(out, " || EVENT: {}", event_names(s.err).join(", "));
    }
    out
}

/// Renders a trace: one line per step with what the step does, and the state after it.
pub fn fmt_trace(m: &LockableModel, actions: &[Action]) -> String {
    let mut out = String::new();
    let mut s = State::new();
    for (i, action) in actions.iter().enumerate() {
        let mut log = Vec::new();
        let next = m.step(&s, *action, &mut log);
        let _ = writeln!(
            out,
            "{:>3}. A{} {:?}: {}",
            i + 1,
            action.actor,
            action.act,
            log.join("; ")
        );
        let _ = writeln!(out, "       {}", fmt_state(m, &next));
        s = next;
    }
    out
}
