#!/usr/bin/env python3
"""A third set of wrong variants of fix-drop-of-on_evict-closure.patch, from the sixth review of the patch and
its tests.

    wrong-variants-of-the-on_evict-fix-from-the-sixth-review.py <name> <patched src/lockable_map_impl.rs> <output file>
    wrong-variants-of-the-on_evict-fix-from-the-sixth-review.py list

It works like more-wrong-variants-of-the-on_evict-fix.py and uses the texts and the helpers of that file and of
wrong-variants-of-the-on_evict-fix.py, which both have to be in the same folder. It writes the variant to the
output file and prints what the variant does. Each variant is the patched file with exact text replacements,
so this only works on the version of the patch that is in this folder.

The descriptions name the four things that the patch makes sure of for the limit of a locking call, (1) to
(4) in the header of more-wrong-variants-of-the-on_evict-fix.py, and other variants: m1 to m16 are the ones of
wrong-variants-of-the-on_evict-fix.py, n01 to n09 and a01 to a18 the ones of
more-wrong-variants-of-the-on_evict-fix.py.

Two reviewers wrote these variants to see what the tests of the patch don't notice. At that time the tests
were the unit tests `limit_gets_dropped_if_unlocking_entries_panics`, `..._in_the_eviction_loop` and
`unwind_safe::futures_of_try_lock_async`, and the files
repro/on_evict_closure_dropped_under_the_map_wide_mutex.rs and repro/on_evict_closure_dropped_on_more_paths.rs.

 - p01 to p04 are mistakes that somebody who changes these calls could make. The tests of that time notice
   them.
 - y01 to y21 and y17b are artificial: each is wrong in one combination only, for example on one path and
   only for a `LockableLruCache`, or only after a call of `on_evict`. The patched code has no branch in these
   places, so nobody would write them by accident. All of them passed the tests of that time. y17 is the only
   one that the crate's own tests notice.
 - z04, z05, z07, z08 and z13 are artificial too, from the second reviewer, whose five other variants were
   the same as y01, y02, y07 and y08, and the fast path that y17 has in `blocking_lock` and `async_lock`.
   z04 to z08 passed the tests of that time. With z13 the call never comes back on a poisoned map, and the
   8 tests of that time for a poisoned map made the call on the thread of the test, so the run of their
   file never ended.

The tests that came out of this review are more unit tests in the patch (`limit_gets_dropped_if_...`) and the
file repro/on_evict_closure_dropped_in_more_combinations.rs. The README says which tests notice which
variant now. wrong-variants-of-the-on_evict-fix-from-the-seventh-review.py writes 15 more variants, from the
review after this one.
"""
import importlib.util
import os
import sys

# The texts and the helpers of the two other generators. Loading them must not leave a `__pycache__` in this
# folder.
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, file))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


k = load("wrong_variants_of_the_on_evict_fix", "wrong-variants-of-the-on_evict-fix.py")
g = load("more_wrong_variants_of_the_on_evict_fix", "more-wrong-variants-of-the-on_evict-fix.py")
replace, function, in_function = k.replace, k.function, g.in_function

LOCK_IN_LOOP = "                        let mut entries = this.borrow()._entries();\n"


# ---------------------------------------------------------------------------------------------------------
# Plumbing that several variants share
# ---------------------------------------------------------------------------------------------------------

def set_flag_when_nothing_to_evict(t):
    """`num_calls` becomes 1000 in the branch `if locked.is_empty()` of both helpers: the map, with an entry
    for the key of the call, is over the limit of the call and the scan found nothing to evict (as in a15).
    Needs g.count_on_evict_calls."""
    t = in_function(t, k.SYNC_HELPER, lambda body: replace(
        body, g.NOTHING_TO_EVICT, g.NOTHING_TO_EVICT + "                            *num_calls = 1000;\n"))
    t = in_function(t, k.ASYNC_HELPER, lambda body: replace(
        body, g.NOTHING_TO_EVICT, g.NOTHING_TO_EVICT + "                            num_calls = 1000;\n"))
    return t


def before_handle_in_existing_arm_if(t, condition):
    """In the arm `Existing` of blocking_lock and async_lock (the key has an entry): the limit is dropped
    before the EntryHandle exists if `condition` holds."""
    new = f"""                let mut limit = Some(limit);
                if {condition} {{
                    std::mem::drop(limit.take());
                }}
""" + k.HANDLE + k.DROP
    return replace(t, g.EXISTING_HEAD, new, 2)


FAST_PATH = """                // Fast path: if nobody holds the entry, we don't have to wait for it
                let handle = if CONDITION {
                    match handle.try_lock() {
                        Ok(guard) => return Ok(guard),
                        Err(handle) => handle,
                    }
                } else {
                    handle
                };
"""


# ---------------------------------------------------------------------------------------------------------
# Mistakes that a maintainer could make
# ---------------------------------------------------------------------------------------------------------

def tail_of(body, name):
    where = f"`{name}` of the patched file"
    start = k.position(body, "        match mutex {\n", where=where)
    end = "        }\n    }\n\n"
    if not body.endswith(end):
        sys.exit(f"{where} doesn't end with {end!r} but with {body[-60:]!r}")
    return start, len(body) - len("    }\n\n")


def p01(t):
    """PLAUSIBLE. `blocking_lock` and `async_lock` have one tail for both arms: the [ReplicaArc] goes into an
    [EntryHandle] in both, then the limit gets dropped, then the call locks the entry if it doesn't have the
    lock yet. The lock that a new entry came with is in a variable that is declared before the handle,
    `let (guard, handle) = ...`. If a destructor in the closure panics, the handle gets dropped first, while
    the entry is still locked through that variable, so its cleanup finds a second reference and leaves the
    entry in the map; then the lock gets dropped. An entry without a value that nobody has a reference to
    stays behind. The [ReplicaArc] is in an [EntryHandle] when the limit gets dropped, but the lock on the
    entry isn't.
    Breaks (3) for a new key: blocking_lock, blocking_lock_owned, async_lock, async_lock_owned."""
    new_sync = """        // To fulfill invariant 2C, we immediately put the [ReplicaArc] into an [EntryHandle] object.
        let (guard, handle) = match mutex {
            LoadOrInsertMutexResult::Existing { mutex } => {
                (None, EntryHandle::new(this, key, mutex))
            }
            LoadOrInsertMutexResult::Inserted { mutex, guard } => {
                (Some(guard), EntryHandle::new(this, key, mutex))
            }
        };
        // Dropping `on_evict` is user code. We do it here, where `entries` isn't locked and the [EntryHandle]
        // cleans up if it panics, and before we wait for the entry, which something that it owns may have locked.
        std::mem::drop(limit);
        let guard = match guard {
            Some(guard) => guard,
            // The following blocks the thread until the mutex for this key is acquired.
            None => handle.mutex().blocking_lock_owned(),
        };
        Ok(handle.into_guard(guard))
"""

    def edit_sync(body):
        s, e = tail_of(body, "blocking_lock")
        return body[:s] + new_sync + body[e:]

    def edit_async(body):
        s, e = tail_of(body, "async_lock")
        new = new_sync.replace("blocks the thread", "blocks the task").replace(
            "handle.mutex().blocking_lock_owned()", "handle.mutex().lock_owned().await")
        assert new != new_sync
        return body[:s] + new + body[e:]

    t = in_function(t, k.BLOCKING_LOCK, edit_sync)
    t = in_function(t, k.ASYNC_LOCK, edit_async)
    return t


def p02(t):
    """PLAUSIBLE in part (the borrow checker asks for the `this.clone()`). `try_lock` has no block around the
    lock on `entries`: that lock is a temporary in the scrutinee of an `if let`. In the 2024 edition such a
    temporary lives through the `if` block and is gone before the `else` block. So when `try_lock` gets the
    lock for the key, it makes the [Guard] and drops the limit while `entries` is still locked; when somebody
    else holds the key, it drops the limit after `entries` got unlocked.
    Breaks (2) in try_lock and try_lock_owned whenever they get the lock. (n09 also breaks it when they
    don't.)"""
    return in_function(t, k.TRY_LOCK, lambda body: replace(body, """        let guard = {
            let mut entries = Self::_lock_entries_for_key_sync(&this, &key, &mut limit)?;
            Self::_try_lock_mutex_for_key(&mut entries, &key)
        };
        // Now the global mutex is unlocked again so other threads can access the cache.
        // To fulfill invariant 2C, we immediately put the [ReplicaArc] into a [Guard] object.
        // We couldn't do that before unlocking `entries`, because dropping a [Guard] locks `entries`.
        let guard = guard.map(|(mutex, guard)| Self::_make_guard(this, key, mutex, guard));
        // Dropping `on_evict` is user code. We do it here, where `entries` isn't locked and the [Guard]
        // cleans up if it panics.
        std::mem::drop(limit);
        Ok(guard)
""", """        if let Some((mutex, guard)) = Self::_try_lock_mutex_for_key(
            &mut Self::_lock_entries_for_key_sync(&this, &key, &mut limit)?,
            &key,
        ) {
            // To fulfill invariant 2C, we immediately put the [ReplicaArc] into a [Guard] object.
            let guard = Self::_make_guard(this.clone(), key, mutex, guard);
            // Dropping `on_evict` is user code.
            std::mem::drop(limit);
            Ok(Some(guard))
        } else {
            // Somebody else holds the entry. Dropping `on_evict` is user code.
            std::mem::drop(limit);
            Ok(None)
        }
"""))


def p03(t):
    """PLAUSIBLE. Only for a new key, in `blocking_lock` and `async_lock`: the arm `Inserted` drops the limit
    first and makes the [Guard] in the expression that it returns (somebody who tidies the arm into
    `std::mem::drop(limit); Ok(Self::_make_guard(..))`). The [ReplicaArc] and the lock are not in a [Guard]
    yet when the limit gets dropped. m2 does this in both arms, m2a in the arm `Existing` and m7 in
    `try_lock`; no other variant does it in this arm alone.
    Breaks (3) for a new key: blocking_lock, blocking_lock_owned, async_lock, async_lock_owned."""
    old = """                let guard = Self::_make_guard(this, key, mutex, guard);
                // Dropping `on_evict` is user code. We do it here, where `entries` isn't locked and the [Guard]
                // cleans up if it panics.
                std::mem::drop(limit);
                Ok(guard)
"""
    new = """                std::mem::drop(limit);
                Ok(Self::_make_guard(this, key, mutex, guard))
"""
    return replace(t, old, new, 2)


def p04(t):
    """PLAUSIBLE. Only in `try_lock_async` (not `try_lock`): the limit is dropped before the [Guard] exists
    (m7 does this in `try_lock` only).
    Breaks (3) in try_lock_async and try_lock_owned_async."""
    def edit(body):
        body = replace(body, k.MAP_GUARD, "        std::mem::drop(limit);\n" + k.MAP_GUARD)
        body = replace(body, k.DROP_TRY, "        Ok(guard)\n")
        return body
    return in_function(t, k.TRY_LOCK_ASYNC, edit)


# ---------------------------------------------------------------------------------------------------------
# Artificial variants: is this combination tested at all?
# ---------------------------------------------------------------------------------------------------------

def y01(t):
    """ARTIFICIAL. Only when the call has called `on_evict` at least once, and only for a key that has an
    entry, in `blocking_lock` and `async_lock`: the limit is dropped before the EntryHandle exists (m2a, only
    after a call of `on_evict`; a01, only in this arm).
    Breaks (3) on the path 'on_evict got called', key with an entry: blocking_lock, blocking_lock_owned,
    async_lock, async_lock_owned."""
    t = g.count_on_evict_calls(t)
    return before_handle_in_existing_arm_if(t, "num_calls > 0")


def y02(t):
    """ARTIFICIAL. Only for a LockableLruCache, and only for a key that has an entry, in `blocking_lock` and
    `async_lock`: the limit is dropped before the EntryHandle exists (m2a, only for the LRU cache).
    Breaks (3) for LockableLruCache, key with an entry: blocking_lock, blocking_lock_owned, async_lock,
    async_lock_owned."""
    return before_handle_in_existing_arm_if(t, k.IS_LRU)


def y03(t):
    """ARTIFICIAL. Only when the call has called `on_evict` at least three times (and it returned `Ok` each
    time): the limit is dropped inside the block that holds `entries` (a03b with three in the place of two).
    Breaks (2) on the path 'on_evict got called three times in one call', all eight calls."""
    t = g.under_mutex_if(t, "num_calls >= 3")
    return g.count_on_evict_calls(t, sync_arg="limit.as_mut().unwrap()")


def y04(t):
    """ARTIFICIAL. Only in the four async calls, and only when a future of `on_evict` was pending at least
    once and then completed with an error: the limit is dropped while `entries` is locked (m14, only after a
    pending future).
    Breaks (2) on the path 'on_evict returns an error', after its future was pending."""
    def edit(body):
        return replace(body, "                    evicting.await?;\n", """                    let (result, was_pending) = RecordsPending {
                        future: Box::pin(evicting),
                        was_pending: false,
                    }
                    .await;
                    if let Err(err) = result {
                        if was_pending {
                            // VARIANT y04: an error after a pending future. Drop the limit while `entries` is locked.
                            let _entries = this.borrow()._entries();
                            std::mem::drop(limit);
                        }
                        return Err(err);
                    }
""")
    t = in_function(t, k.ASYNC_HELPER, edit)
    return replace(t, g.TYPES_ANCHOR, g.RECORDS_PENDING.lstrip("\n") + "\n" + g.TYPES_ANCHOR)


def y05(t):
    """ARTIFICIAL. Only for a LockableLruCache: when `on_evict` panics in `blocking_lock` or `try_lock`, or
    when the future of `on_evict` panics in `async_lock` or `try_lock_async`, the call catches the panic,
    locks `entries`, drops the limit while it holds that lock, and resumes the panic (m16 and a18, only for
    the LRU cache). (Its handler in the async calls is the one of a18 and locks with `_entries()`, which
    panics on a poisoned map. key_panics_lru_cache::async_lock and key_panics_lru_cache::try_lock_async fail
    for that reason, and not because they see the limit dropped under the mutex.)
    Breaks (2) on the path 'on_evict or its future panics' for LockableLruCache, all eight calls."""
    t = replace(t, k.SYNC_LOCK_ENTRIES, f"""            let locked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {{
                Self::_lock_entries_for_key_sync(&this, &key, &mut limit)
            }}));
            let mut entries = match locked {{
                Ok(entries) => entries?,
                Err(panic) => {{
                    if {k.IS_LRU} {{
                        // VARIANT y05
                        match this.borrow().entries.lock() {{
                            Ok(_entries) => std::mem::drop(limit),
                            Err(poisoned) => {{
                                std::mem::drop(poisoned);
                                std::mem::drop(limit);
                            }}
                        }}
                    }}
                    std::panic::resume_unwind(panic)
                }}
            }};
""", 2)
    return in_function(t, k.ASYNC_HELPER, lambda body: replace(body, "                    evicting.await?;\n", f"""                    let evicted =
                        futures::FutureExt::catch_unwind(std::panic::AssertUnwindSafe(evicting)).await;
                    let evicted = match evicted {{
                        Ok(evicted) => evicted,
                        Err(payload) => {{
                            if {k.IS_LRU} {{
                                // VARIANT y05: the future of `on_evict` panicked. Drop the limit while
                                // `entries` is locked.
                                let entries = this.borrow()._entries();
                                std::mem::drop(limit);
                                std::mem::drop(entries);
                            }}
                            std::panic::resume_unwind(payload);
                        }}
                    }};
                    evicted?;
"""))


def y06(t):
    """ARTIFICIAL. Only when `entries` got poisoned while `on_evict` ran (the call has called `on_evict` at
    least once, it returned `Ok`, and the map is poisoned when the call wants to lock `entries` again), all
    eight calls: the limit is dropped while `entries` is locked, and then the call panics as in the patch
    (a13, for a map that gets poisoned during the call and not before it).
    Breaks (2) on the path 'locking `entries` panics because the map is poisoned', in the second or a later
    round of the eviction loop."""
    t = g.count_on_evict_calls(t)
    poisoned = """                        if NUM_CALLS >= 1 && this.borrow().entries.is_poisoned() {
                            // VARIANT y06: the map got poisoned while `on_evict` ran
                            {
                                let _entries = this.borrow().entries.lock();
                                DROP_THE_LIMIT
                            }
                            std::mem::drop(this.borrow()._entries());
                            unreachable!("Locking `entries` panics on a poisoned map");
                        }
"""
    t = in_function(t, k.SYNC_HELPER, lambda body: replace(
        body, LOCK_IN_LOOP, poisoned.replace("NUM_CALLS", "*num_calls").replace(
            "DROP_THE_LIMIT", f"std::mem::drop(std::mem::replace(limit, {g.NO_SYNC_LIMIT}));") + LOCK_IN_LOOP))
    t = in_function(t, k.ASYNC_HELPER, lambda body: replace(
        body, LOCK_IN_LOOP, poisoned.replace("NUM_CALLS", "num_calls").replace(
            "DROP_THE_LIMIT", "std::mem::drop(limit);") + LOCK_IN_LOOP))
    return t


def y07(t):
    """ARTIFICIAL. Only when the map, with an entry for the key of the call, is over the limit of the call and
    the scan finds nothing to evict, all eight calls: the limit is dropped right after the block that holds
    `entries`, before the EntryHandle or the Guard exists (a01 and a04 do that in other situations).
    (Like a15, the variant marks this case with the value 1000 in its count of the calls of `on_evict`. So it
    does the same in a locking call that has called `on_evict` 1000 times or more.)
    Breaks (3) on the path 'over the limit, nothing to evict'."""
    t = g.count_on_evict_calls(t)
    t = set_flag_when_nothing_to_evict(t)
    return g.before_handle_if(t, "num_calls >= 1000")


def y08(t):
    """ARTIFICIAL. Only when the map is over the limit of the call and the scan finds nothing to evict, and
    only in `blocking_lock`: it keeps the limit until it has waited for the entry. `async_lock` is as in the
    patch.
    (Like a15, the variant marks this case with the value 1000 in its count of the calls of `on_evict`. So it
    does the same in a locking call that has called `on_evict` 1000 times or more.)
    Breaks (4) on the path 'over the limit, nothing to evict': blocking_lock, blocking_lock_owned."""
    t = g.count_on_evict_calls(t)
    t = set_flag_when_nothing_to_evict(t)

    def edit(body):
        body = replace(body, g.EXISTING_HEAD, k.HANDLE + """                let limit = if num_calls >= 1000 {
                    Some(limit)
                } else {
                    std::mem::drop(limit);
                    None
                };
""")
        body = replace(body, k.EXISTING_SYNC_TAIL, """                let guard = handle.mutex().blocking_lock_owned();
                let guard = handle.into_guard(guard);
                std::mem::drop(limit);
                Ok(guard)
""")
        return body
    return in_function(t, k.BLOCKING_LOCK, edit)


def y09(t):
    """ARTIFICIAL. Only in the second or a later call of `on_evict` within one locking call: when `on_evict`
    panics in `blocking_lock` or `try_lock`, or when the future of `on_evict` panics in `async_lock` or
    `try_lock_async`, the call catches the panic, locks `entries`, drops the limit while it holds that lock,
    and resumes the panic (m16 and a18, but not for the first call of `on_evict`; a08 does this for an
    error. a10 drops the limit under the mutex in the second or a later call when the future of the locking
    call gets dropped and also when the future of `on_evict` panics, in the async calls; the tests of the
    time of the review noticed a10 through the dropped future only).
    Breaks (2) on the path 'on_evict or its future panics', from the second call on, all eight calls."""
    t = g.count_on_evict_calls(t)
    t = replace(t, "            let mut entries = Self::_lock_entries_for_key_sync(&this, &key, &mut limit, &mut num_calls)?;\n",
                """            let locked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                Self::_lock_entries_for_key_sync(&this, &key, &mut limit, &mut num_calls)
            }));
            let mut entries = match locked {
                Ok(entries) => entries?,
                Err(panic) => {
                    if num_calls >= 2 {
                        // VARIANT y09
                        match this.borrow().entries.lock() {
                            Ok(_entries) => std::mem::drop(limit),
                            Err(poisoned) => {
                                std::mem::drop(poisoned);
                                std::mem::drop(limit);
                            }
                        }
                    }
                    std::panic::resume_unwind(panic)
                }
            };
""", 2)
    return in_function(t, k.ASYNC_HELPER, lambda body: replace(body, "                    num_calls += 1;\n                    evicting.await?;\n", """                    num_calls += 1;
                    let evicted =
                        futures::FutureExt::catch_unwind(std::panic::AssertUnwindSafe(evicting)).await;
                    let evicted = match evicted {
                        Ok(evicted) => evicted,
                        Err(payload) => {
                            if num_calls >= 2 {
                                // VARIANT y09: the future of `on_evict` panicked in its second or a later
                                // call. Drop the limit while `entries` is locked.
                                let entries = this.borrow()._entries();
                                std::mem::drop(limit);
                                std::mem::drop(entries);
                            }
                            std::panic::resume_unwind(payload);
                        }
                    };
                    evicted?;
"""))


def y10(t):
    """ARTIFICIAL. Only for a LockableLruCache whose `entries` is poisoned when the call starts, all eight
    calls: the limit is dropped while `entries` is locked, and then the call panics as in the patch (a13,
    only for the LRU cache).
    Breaks (2) on the path 'locking `entries` panics because the map is poisoned' for LockableLruCache."""
    early = f"""        if {k.IS_LRU} && this.borrow().entries.is_poisoned() {{
            {{
                let _entries = this.borrow().entries.lock();
                std::mem::drop(limit);
            }}
            std::mem::drop(this.borrow()._entries());
            unreachable!("Locking `entries` panics on a poisoned map");
        }}
"""
    for markers, head in [(k.BLOCKING_LOCK, "        let mutex = {\n"), (k.TRY_LOCK, "        let guard = {\n")]:
        t = in_function(t, markers, lambda body, head=head: replace(body, head, early + head))
    t = replace(t, g.ASYNC_CALL, early + g.ASYNC_CALL, 2)
    return t


def y11(t):
    """ARTIFICIAL. Only for a LockableLruCache: when unlocking `entries` panics inside the eviction loop,
    right before `on_evict` gets called, the limit is never dropped (a12, only for the LRU cache).
    Breaks (1) on the path 'unlocking `entries` panics', in the loop, for LockableLruCache, all eight
    calls."""
    caught = f"""                        if let Err(panic) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {{
                            std::mem::drop(entries)
                        }})) {{
                            if {k.IS_LRU} {{
                                LOSE_THE_LIMIT
                            }}
                            std::panic::resume_unwind(panic);
                        }}
                        locked
"""
    t = in_function(t, k.SYNC_HELPER, lambda body: replace(
        body, g.UNLOCK_IN_LOOP, caught.replace("LOSE_THE_LIMIT", f"std::mem::forget(std::mem::replace(limit, {g.NO_SYNC_LIMIT}));")))
    t = in_function(t, k.ASYNC_HELPER, lambda body: replace(
        body, g.UNLOCK_IN_LOOP, caught.replace("LOSE_THE_LIMIT", "std::mem::forget(limit);")))
    return t


def y12(t):
    """ARTIFICIAL. Only when unlocking `entries` panics inside the eviction loop in the second or a later
    round of the loop (the call has called `on_evict` at least once), all eight calls: the limit is never
    dropped (a12, but not in the first round).
    Breaks (1) on the path 'unlocking `entries` panics', in the loop, after a call of `on_evict`."""
    t = g.count_on_evict_calls(t)
    caught = """                        if let Err(panic) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            std::mem::drop(entries)
                        })) {
                            if NUM_CALLS >= 1 {
                                LOSE_THE_LIMIT
                            }
                            std::panic::resume_unwind(panic);
                        }
                        locked
"""
    t = in_function(t, k.SYNC_HELPER, lambda body: replace(
        body, g.UNLOCK_IN_LOOP, caught.replace("NUM_CALLS", "*num_calls").replace(
            "LOSE_THE_LIMIT", f"std::mem::forget(std::mem::replace(limit, {g.NO_SYNC_LIMIT}));")))
    t = in_function(t, k.ASYNC_HELPER, lambda body: replace(
        body, g.UNLOCK_IN_LOOP, caught.replace("NUM_CALLS", "num_calls").replace(
            "LOSE_THE_LIMIT", "std::mem::forget(limit);")))
    return t


def y13(t):
    """ARTIFICIAL. Only for a LockableLruCache: when a method of the key panics while the call looks up or
    inserts its entry (`get_or_insert_none`), the call catches the panic, drops the limit right there, while
    `entries` is locked, and resumes the panic (what m8 and n02 do on this path, only for the LRU cache).
    Breaks (2) on the path 'a method of the key panics' for LockableLruCache, all eight calls."""
    def caught(call):
        return f"""            let looked_up = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {{
                {call}
            }}));
            match looked_up {{
                Ok(looked_up) => looked_up,
                Err(panic) => {{
                    if {k.IS_LRU} {{
                        // VARIANT y13: a method of the key panicked. Drop the limit while `entries` is locked.
                        std::mem::drop(limit);
                    }}
                    std::panic::resume_unwind(panic)
                }}
            }}
"""
    load_ = "            Self::_load_or_insert_mutex_for_key(&mut entries, &key)\n"
    try_ = "            Self::_try_lock_mutex_for_key(&mut entries, &key)\n"
    t = replace(t, load_, caught(load_.strip()), 2)
    t = replace(t, try_, caught(try_.strip()), 2)
    return t


ON_EVICT_PANICS = """                    let evicting = {
                        let caught = match &mut limit {
                            AsyncLimit::SoftLimit { on_evict, .. } => {
                                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| on_evict(locked)))
                            }
                            AsyncLimit::NoLimit { .. } => {
                                unreachable!("We only get here with a soft limit")
                            }
                        };
                        match caught {
                            Ok(evicting) => evicting,
                            Err(payload) => {
                                if CONDITION {
                                    // VARIANT: `on_evict` panicked. Drop the limit while `entries` is locked.
                                    let entries = this.borrow()._entries();
                                    std::mem::drop(limit);
                                    std::mem::drop(entries);
                                }
                                std::panic::resume_unwind(payload);
                            }
                        }
                    };
                    evicting.await?;
"""


def y14(t):
    """ARTIFICIAL. Only in the four async calls, when the closure `on_evict` panics (not its future), and
    only for a LockableLruCache or in the second or a later call of `on_evict`: the call catches the panic,
    locks `entries`, drops the limit while it holds that lock, and resumes the panic (a17, but not for the
    first call of `on_evict` on a LockableHashMap). Unlike a17, it compiles with the unit tests of the patch:
    the result of `catch_unwind` is a variable of a block that ends before the `.await`, so it is no part of
    the future.
    Breaks (2) on the path 'on_evict panics' for the async calls: for LockableLruCache in every call of
    `on_evict`, for LockableHashMap from the second call on."""
    t = in_function(t, k.ASYNC_HELPER, lambda body: replace(
        body, g.ON_EVICT_CALL, ON_EVICT_PANICS.replace("CONDITION", f"{k.IS_LRU} || num_calls >= 1")))
    return g.count_on_evict_calls(t)


def y15(t):
    """ARTIFICIAL. Only for a LockableLruCache, in the four async calls, and only in the first call of
    `on_evict` within one locking call: if the future of the locking call gets dropped while it waits for the
    future of `on_evict` (or if that future panics), the limit is dropped while `entries` is locked (a10, for
    the first call and the LRU cache).
    Breaks (2) on the path 'the future of the call gets dropped inside on_evict', first call, for
    LockableLruCache."""
    t = g.a10(t)
    return replace(t, "                    if num_calls >= 2 {\n", f"                    if {k.IS_LRU} && num_calls == 1 {{\n")


def y16(t):
    """ARTIFICIAL. Only for a LockableLruCache, and only when `on_evict` returns an error in its first call,
    all eight calls: the limit is dropped while `entries` is locked (m14, for the LRU cache and the first
    call; a08 does it from the second call on).
    Breaks (2) on the path 'on_evict returns an error', first call, for LockableLruCache."""
    t = g.a08(t)
    return replace(t, "if num_calls >= 2 {\n", f"if {k.IS_LRU} && num_calls == 1 {{\n", 3)


def y17(t):
    """ARTIFICIAL, and the crate's own unit tests notice it: with its fast path, `blocking_lock` doesn't
    panic anymore in an async context when nobody holds the entry, and two unit tests of the LRU cache expect
    that panic. y17b is the same without that fast path.
    Only for a LockableLruCache, and only for a key that has an entry: `blocking_lock` and `async_lock` try
    to lock the entry through the [EntryHandle] and return the guard right away if that works, and `try_lock`
    and `try_lock_async` return what they got, all without the explicit drop of the limit. The limit then
    goes out of scope after the Guard has become the return value, and if a destructor in the closure panics,
    the Guard is lost and the key stays locked (n04 and m10, for the LRU cache and a key with an entry).
    Breaks (3) as m10 does, for LockableLruCache, key with an entry, all eight calls."""
    return _y17(t, True)


def y17b(t):
    """ARTIFICIAL. y17 without its change of `blocking_lock`. Only for a LockableLruCache, and only for a key
    that has an entry: `async_lock` tries to lock the entry through the [EntryHandle] and returns the guard
    right away if that works, and `try_lock` and `try_lock_async` return what they got, all without the
    explicit drop of the limit. The limit then goes out of scope after the Guard has become the return value,
    and if a destructor in the closure panics, the Guard is lost and the key stays locked.
    Breaks (3) as m10 does, for LockableLruCache, key with an entry: async_lock, async_lock_owned,
    try_lock, try_lock_owned, try_lock_async, try_lock_owned_async."""
    return _y17(t, False)


def _y17(t, with_blocking_lock):
    new = k.HANDLE + f"""                // VARIANT y17
                let handle = if {k.IS_LRU} {{
                    match handle.try_lock() {{
                        Ok(guard) => return Ok(guard),
                        Err(handle) => handle,
                    }}
                }} else {{
                    handle
                }};
""" + k.DROP
    if with_blocking_lock:
        t = replace(t, g.EXISTING_HEAD, new, 2)
    else:
        t = in_function(t, k.ASYNC_LOCK, lambda body: replace(body, g.EXISTING_HEAD, new))
    early = f"""        if {k.IS_LRU} && had_entry {{
            // VARIANT y17
            return Ok(guard.map(|(mutex, guard)| Self::_make_guard(this, key, mutex, guard)));
        }}
"""
    t = replace(t, "        let guard = {\n" + k.SYNC_BLOCK_TRY + "        };\n", """        let (had_entry, guard) = {
            let mut entries = Self::_lock_entries_for_key_sync(&this, &key, &mut limit)?;
            let had_entry = entries.peek(&key).is_some();
            (had_entry, Self::_try_lock_mutex_for_key(&mut entries, &key))
        };
""" + early)
    t = replace(t, "        let guard = {\n" + k.TRY_LOCK_ASYNC_HEAD.split("        let guard = {\n", 1)[1], """        let (had_entry, guard) = {
            let mut entries = entries;
            let had_entry = entries.peek(&key).is_some();
            (had_entry, Self::_try_lock_mutex_for_key(&mut entries, &key))
        };
""" + early)
    return t


def y18(t):
    """ARTIFICIAL. Only when the map is over the limit of the call and the scan finds nothing to evict, and
    only when `try_lock` or `try_lock_async` finds that somebody else holds the key: the limit is dropped
    inside the block that holds `entries` (n03, only on the path 'nothing to evict').
    (Like a15, the variant marks this case with the value 1000 in its count of the calls of `on_evict`. So it
    does the same in a locking call that has called `on_evict` 1000 times or more.)
    Breaks (2) on the path 'over the limit, nothing to evict', when the call returns `None`: try_lock,
    try_lock_owned, try_lock_async, try_lock_owned_async."""
    early = """            match Self::_try_lock_mutex_for_key(&mut entries, &key) {
                Some(guard) => Some(guard),
                None => {
                    if num_calls >= 1000 {
                        // VARIANT y18
                        std::mem::drop(limit);
                        return Ok(None);
                    }
                    None
                }
            }
"""
    t = replace(t, k.SYNC_BLOCK_TRY, k.SYNC_BLOCK_TRY.split("\n", 1)[0] + "\n" + early)
    t = replace(t, k.ASYNC_BLOCK_TRY, k.ASYNC_BLOCK_TRY.split("\n", 1)[0] + "\n" + early)
    t = g.count_on_evict_calls(t)
    return set_flag_when_nothing_to_evict(t)


RECORDS_PENDING_IN = """/// (Variant) Polls a future and sets `was_pending` when the future is pending.
struct RecordsPendingIn<Fut> {
    future: Pin<Box<Fut>>,
    was_pending: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

impl<Fut: Future> Future for RecordsPendingIn<Fut> {
    type Output = Fut::Output;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let polled = self.future.as_mut().poll(cx);
        if polled.is_pending() {
            self.was_pending
                .store(true, std::sync::atomic::Ordering::SeqCst);
        }
        polled
    }
}
"""


def y19(t):
    """ARTIFICIAL. Only in the four async calls, and only when a future of `on_evict` was pending at least
    once and then panics: the call catches the panic, locks `entries`, drops the limit while it holds that
    lock (if `entries` is poisoned, after it has let go of it), and resumes the panic (a18, only after a
    pending future; a09 and y04 do this for a pending future that returns `Ok` or an error).
    Breaks (2) on the path 'the future of on_evict panics', after it was pending."""
    def edit(body):
        return replace(body, "                    evicting.await?;\n", """                    let was_pending = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
                    let evicted = futures::FutureExt::catch_unwind(std::panic::AssertUnwindSafe(RecordsPendingIn {
                        future: Box::pin(evicting),
                        was_pending: std::sync::Arc::clone(&was_pending),
                    }))
                    .await;
                    let evicted = match evicted {
                        Ok(evicted) => evicted,
                        Err(payload) => {
                            if was_pending.load(std::sync::atomic::Ordering::SeqCst) {
                                // VARIANT y19: the future of `on_evict` panicked after it was pending. Drop the
                                // limit while `entries` is locked.
                                match this.borrow().entries.lock() {
                                    Ok(_entries) => std::mem::drop(limit),
                                    Err(poisoned) => {
                                        std::mem::drop(poisoned);
                                        std::mem::drop(limit);
                                    }
                                }
                            }
                            std::panic::resume_unwind(payload);
                        }
                    };
                    evicted?;
""")
    t = in_function(t, k.ASYNC_HELPER, edit)
    return replace(t, g.TYPES_ANCHOR, RECORDS_PENDING_IN + "\n" + g.TYPES_ANCHOR)


def y20(t):
    """ARTIFICIAL. Only for a LockableLruCache: when unlocking `entries` panics at the end of the block in
    which the call looks up its entry, the limit is never dropped (what m4 and n01 do on this path, only for
    the LRU cache; y11 is the same for the unlock inside the eviction loop).
    Breaks (1) on the path 'unlocking `entries` panics', at the end of the block, for LockableLruCache, all
    eight calls."""
    for block in [k.SYNC_BLOCK_LOAD, k.SYNC_BLOCK_TRY, k.ASYNC_BLOCK_LOAD, k.ASYNC_BLOCK_TRY]:
        first_line, lookup = block.split("\n", 1)
        lookup = lookup.strip()
        new = first_line + f"""
            let found = {lookup};
            if {k.IS_LRU} {{
                // VARIANT y20
                if let Err(panic) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {{
                    std::mem::drop(entries)
                }})) {{
                    std::mem::forget(limit);
                    std::panic::resume_unwind(panic);
                }}
            }}
            found
"""
        t = replace(t, block, new)
    return t


def y21(t):
    """ARTIFICIAL. Only when a call with a `SoftLimit` locks `entries` and that panics on a map that wasn't
    poisoned before that lock, all eight calls: the limit is never dropped. With a `SoftLimit` the helpers
    lock `entries` in one place only, at the start of each round of the eviction loop, so the first lock of
    the call is one of them. Such a panic comes from the checks that `EntriesGuard::new` makes when `entries`
    gets locked, in the unit tests of the crate and with the `slow_assertions` feature: the map's own
    `assert_invariant` and the check of invariant 2. (a13 and y10 are about a lock that panics because the
    map is poisoned already; m4, n01, a12, y11, y12 and y20 are about the unlock.)
    Breaks (1) on the path 'locking `entries` panics in one of its checks'."""
    caught = """                        let was_poisoned = this.borrow().entries.is_poisoned();
                        let mut entries = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            this.borrow()._entries()
                        })) {
                            Ok(entries) => entries,
                            Err(panic) => {
                                if !was_poisoned {
                                    // VARIANT y21
                                    LOSE_THE_LIMIT
                                }
                                std::panic::resume_unwind(panic);
                            }
                        };
"""
    t = in_function(t, k.SYNC_HELPER, lambda body: replace(
        body, LOCK_IN_LOOP, caught.replace("LOSE_THE_LIMIT", f"std::mem::forget(std::mem::replace(limit, {g.NO_SYNC_LIMIT}));")))
    t = in_function(t, k.ASYNC_HELPER, lambda body: replace(
        body, LOCK_IN_LOOP, caught.replace("LOSE_THE_LIMIT", "std::mem::forget(limit);")))
    return t


# ---------------------------------------------------------------------------------------------------------
# Artificial variants of the second reviewer
# ---------------------------------------------------------------------------------------------------------

def z04(t):
    """ARTIFICIAL. Only when the map is over the limit of the call, the scan finds nothing to evict and the
    key of the call has an entry already, in the six calls other than `async_lock` and `async_lock_owned`:
    the limit is dropped inside the block that holds `entries` (a15s, but not for a new key).
    (Like a15, the variant marks this case with the value 1000 in its count of the calls of `on_evict`. So it
    does the same in a locking call that has called `on_evict` 1000 times or more.)
    Breaks (2) on the path 'over the limit, nothing to evict', for a key that has an entry."""
    t = g.under_mutex_if(t, "num_calls >= 1000 && entries.peek(&key).is_some()", async_lock=False)
    t = g.count_on_evict_calls(t, sync_arg="limit.as_mut().unwrap()")
    return set_flag_when_nothing_to_evict(t)


def z05(t):
    """ARTIFICIAL. Only when `on_evict` panics in its second or a later call within one locking call, in
    `blocking_lock` and `try_lock`: the call catches the panic, locks `entries`, drops the limit while it
    holds that lock, and resumes the panic (m16, but not for the first call of `on_evict`; the sync half of
    y09).
    Breaks (2) on the path 'on_evict panics', from the second call on: blocking_lock, blocking_lock_owned,
    try_lock, try_lock_owned."""
    t = g.count_on_evict_calls(t)
    return replace(t, "            let mut entries = Self::_lock_entries_for_key_sync(&this, &key, &mut limit, &mut num_calls)?;\n",
                   """            let locked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                Self::_lock_entries_for_key_sync(&this, &key, &mut limit, &mut num_calls)
            }));
            let mut entries = match locked {
                Ok(entries) => entries?,
                Err(panic) => {
                    if num_calls >= 2 {
                        match this.borrow().entries.lock() {
                            Ok(_entries) => std::mem::drop(limit),
                            Err(poisoned) => {
                                std::mem::drop(poisoned);
                                std::mem::drop(limit);
                            }
                        }
                    }
                    std::panic::resume_unwind(panic)
                }
            };
""", 2)


def z07(t):
    """ARTIFICIAL. n04, but only when the call has called `on_evict` at least once: `blocking_lock` and
    `async_lock` then try to lock the entry through the [EntryHandle] and return the guard right away if that
    works, without the explicit drop of the limit, which goes out of scope after the Guard has become the
    return value.
    Breaks (3) as m10 does on the path 'on_evict got called', for a key that has an entry which
    nobody holds: blocking_lock, blocking_lock_owned, async_lock, async_lock_owned."""
    t = g.count_on_evict_calls(t)
    new = k.HANDLE + FAST_PATH.replace("CONDITION", "num_calls > 0") + g.EXISTING_HEAD[len(k.HANDLE):]
    return replace(t, g.EXISTING_HEAD, new, 2)


def z08(t):
    """ARTIFICIAL. n04, but only for a LockableLruCache and only in `async_lock`: it tries to lock the entry
    through the [EntryHandle] and returns the guard right away if that works, without the explicit drop of
    the limit (a part of y17b).
    Breaks (3) as m10 does for LockableLruCache, for a key that has an entry which nobody holds:
    async_lock, async_lock_owned."""
    new = k.HANDLE + FAST_PATH.replace("CONDITION", k.IS_LRU) + g.EXISTING_HEAD[len(k.HANDLE):]
    return in_function(t, k.ASYNC_LOCK, lambda body: replace(body, g.EXISTING_HEAD, new))


def z13(t):
    """ARTIFICIAL. a13 without its inner block: only on a map whose `entries` is poisoned when the call
    starts, all eight calls: the limit is dropped while `entries` is locked, and the call then locks
    `entries` again while it still holds it, so the thread waits for itself.
    Breaks (2) on the path 'locking `entries` panics because the map is poisoned', and the call never comes
    back. A test that makes the call on the thread of the test never ends."""
    early = """        if this.borrow().entries.is_poisoned() {
            let _entries = this.borrow().entries.lock();
            std::mem::drop(limit);
            std::mem::drop(this.borrow()._entries());
            unreachable!("Locking `entries` panics on a poisoned map");
        }
"""
    for markers, head in [(k.BLOCKING_LOCK, "        let mutex = {\n"), (k.TRY_LOCK, "        let guard = {\n")]:
        t = in_function(t, markers, lambda body, head=head: replace(body, head, early + head))
    t = replace(t, g.ASYNC_CALL, early + g.ASYNC_CALL, 2)
    return t


VARIANTS = {f.__name__: f for f in [p01, p02, p03, p04, y01, y02, y03, y04, y05, y06, y07, y08, y09, y10, y11, y12, y13, y14, y15, y16, y17, y17b, y18, y19, y20, y21, z04, z05, z07, z08, z13]}

if __name__ == "__main__":
    if sys.argv[1:] == ["list"]:
        print(" ".join(VARIANTS))
        sys.exit(0)
    if len(sys.argv) != 4 or sys.argv[1] not in VARIANTS:
        sys.exit(__doc__)
    name, patched, out = sys.argv[1:4]
    text = k.read_input(patched)
    mutated = VARIANTS[name](text)
    assert mutated != text
    k.write_file(out, mutated)
    print(" ".join(VARIANTS[name].__doc__.split()))
