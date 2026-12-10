#!/usr/bin/env python3
"""A fourth set of wrong variants of fix-drop-of-on_evict-closure.patch, from the seventh review of the patch
and its tests.

    wrong-variants-of-the-on_evict-fix-from-the-seventh-review.py <name> <patched src/lockable_map_impl.rs> <output file>
    wrong-variants-of-the-on_evict-fix-from-the-seventh-review.py list

It works like wrong-variants-of-the-on_evict-fix-from-the-sixth-review.py and uses the texts and the helpers of
that file, of more-wrong-variants-of-the-on_evict-fix.py and of wrong-variants-of-the-on_evict-fix.py, which
all have to be in the same folder. It writes the variant to the output file and prints what the variant does.
Each variant is the patched file with exact text replacements, so this only works on the version of the patch
that is in this folder.

The descriptions name the four things that the patch makes sure of for the limit of a locking call, (1) to
(4) in the header of more-wrong-variants-of-the-on_evict-fix.py, and variants of the three other files (m.. of
wrong-variants-of-the-on_evict-fix.py, n.. and a.. of more-wrong-variants-of-the-on_evict-fix.py, p.., y..
and z.. of wrong-variants-of-the-on_evict-fix-from-the-sixth-review.py).

A reviewer wrote these variants to see what the tests of the patch don't notice. At that time the tests were
five unit tests `limit_gets_dropped_if_...` and `unwind_safe::futures_of_try_lock_async` in the patch, and the
files repro/on_evict_closure_dropped_under_the_map_wide_mutex.rs, repro/on_evict_closure_dropped_on_more_paths.rs
and repro/on_evict_closure_dropped_in_more_combinations.rs.

 - q01, q03, q04, q06 and q08 are mistakes that somebody who changes these calls could make. The tests of
   that time notice them.
 - q02 is not a slip but a decision that somebody could take: a call that is made while its thread unwinds
   from a panic doesn't run the destructors of the closure. It passed the tests of that time, which didn't
   look at what a locking call does with its limit when its thread unwinds.
 - q07 loses the key of the call and not its limit, so it breaks none of (1) to (4). It breaks what a
   comment of the patch says about the key. It passed the tests of that time, which didn't look at the key.
 - q02x, q02k and e01 to e06 are artificial: each is wrong in one combination only. The patched code has no
   branch in these places, so nobody would write them by accident. All of them passed the tests of that
   time, and the crate's own tests.

There is no q05 and no q09: the reviewer's q05 doesn't compile (the borrow checker stops it), and q09 was a
change that isn't wrong.

The tests that came out of this review are two more unit tests in the patch and a count of how often the key
of the call gets dropped in all of them, the `key_panics` tests of the first file for a `LockableLruCache`,
and more scenarios in repro/on_evict_closure_dropped_in_more_combinations.rs. The README says which tests
notice which variant now.
"""
import importlib.util
import os
import sys

# The texts and the helpers of the three other generators. Loading them must not leave a `__pycache__` in
# this folder.
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, file))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


s = load("wrong_variants_of_the_on_evict_fix_from_the_sixth_review",
         "wrong-variants-of-the-on_evict-fix-from-the-sixth-review.py")
k, g = s.k, s.g
replace, in_function = k.replace, g.in_function

# The end of `try_lock` and of `try_lock_async`
TRY_TAIL = k.MAP_GUARD.join([
    """        // Now the global mutex is unlocked again so other threads can access the cache.
        // To fulfill invariant 2C, we immediately put the [ReplicaArc] into a [Guard] object.
        // We couldn't do that before unlocking `entries`, because dropping a [Guard] locks `entries`.
""",
    """        // Dropping `on_evict` is user code. We do it here, where `entries` isn't locked and the [Guard]
        // cleans up if it panics.
""" + k.DROP_TRY,
])

WHILE_UNWINDING = """if std::thread::panicking() {
    // A panic in a destructor of the closure would abort the process now
    std::mem::forget(limit);
} else {
    std::mem::drop(limit);
}"""


def indented(statement, indent):
    return "".join(" " * indent + line + "\n" for line in statement.split("\n"))


def in_the_place_of_the_drops(t, statement):
    """Puts `statement` into the six places where the patch drops the limit."""
    t = replace(t, k.DROP, indented(statement, 16), 4)
    return replace(t, k.DROP_TRY, indented(statement, 8) + "        Ok(guard)\n", 2)


# ---------------------------------------------------------------------------------------------------------
# Changes that somebody could make
# ---------------------------------------------------------------------------------------------------------

def q01(t):
    """PLAUSIBLE (the borrow checker asks for the two `this.clone()`). `blocking_lock` has no block around the
    lock on `entries`: the lookup is the scrutinee of the `match`, and the lock is a temporary in it. A
    temporary of a `match` scrutinee lives until the end of the `match`, so both arms run while `entries` is
    locked: the limit gets dropped under `entries`, and for a key that has an entry the call waits for the
    entry under `entries`. Nobody else can use the map while it waits. Whoever holds the entry can still
    unlock it: a [Guard] unlocks its entry without `entries` when somebody else has a reference to the entry,
    and the waiting call has one. But the call never gets the entry if the holder makes another call on the
    map before it unlocks, or if the holder had begun to unlock before the call looked the entry up (the
    holder then locks `entries` for the unlock). And if the wait panics because the call is made in an async
    context, the cleanup of the [EntryHandle] locks `entries` a second time on the same thread and never
    comes back. (p02 has such a temporary in an `if let` of `try_lock`.) The crate's own tests notice it too:
    tests of its unit tests and of tests/blocking_lock_in_async_context.rs deadlock, so these two test
    programs don't end, and a test of tests/lockpool.rs fails after the 60 seconds that it waits. If unlocking
    `entries` panics at the end of the `match`, the [Guard] that the arm made is lost, and the key of the
    call in it never gets dropped.
    Breaks (2) in blocking_lock and blocking_lock_owned, in both arms of the `match`, so whenever the lookup
    returns. (If a method of the key panics in the lookup, the temporary gets dropped before the limit.)"""
    def edit(body):
        body = replace(body, "        let mutex = {\n" + k.SYNC_BLOCK_LOAD + "        };\n" + k.MATCH,
                       """        match Self::_load_or_insert_mutex_for_key(
            &mut Self::_lock_entries_for_key_sync(&this, &key, &mut limit)?,
            &key,
        ) {
""")
        body = replace(body, k.HANDLE, "                let handle = EntryHandle::new(this.clone(), key, mutex);\n")
        body = replace(body, "                let guard = Self::_make_guard(this, key, mutex, guard);\n",
                       "                let guard = Self::_make_guard(this.clone(), key, mutex, guard);\n")
        return body
    return in_function(t, k.BLOCKING_LOCK, edit)


def q02(t):
    """PLAUSIBLE as a decision, not as a slip: in the six places where the patch drops the limit, the call
    forgets it if the thread is unwinding from a panic, so that a destructor of the closure can't panic there
    and abort the process. (The crate has a special case for a thread that unwinds in `_entries_for_drop`.)
    The closure and what it owns then never get dropped: a guard that the closure owns keeps its key locked
    forever.
    Breaks (1) for a locking call that is made while its thread unwinds from a panic (a call in a
    destructor), all eight calls, on the paths on which the call gets to one of the six places."""
    return in_the_place_of_the_drops(t, WHILE_UNWINDING)


def q03(t):
    """PLAUSIBLE. The mistake of p01, made in `try_lock` and `try_lock_async`: when they got the lock, they put
    the [ReplicaArc] into an [EntryHandle] first, drop the limit, and make the [Guard] from the handle and
    the lock afterwards. The lock is in a variable that is declared before the handle. If a destructor in
    the closure panics, the handle gets dropped first, while the entry is still locked through that
    variable: its cleanup finds a second reference and leaves the entry in the map. For a new key, an entry
    without a value that nobody has a reference to stays behind, and that is what the tests notice. For a key
    that has a value, the entry gets unlocked without `on_unlock`, so a LockableLruCache keeps the old time of
    the entry's last unlock.
    Breaks (3) in try_lock, try_lock_owned, try_lock_async and try_lock_owned_async whenever they get the
    lock."""
    new = """        let Some((mutex, guard)) = guard else {
            // Somebody else holds the entry. Dropping `on_evict` is user code.
            std::mem::drop(limit);
            return Ok(None);
        };
        // To fulfill invariant 2C, we immediately put the [ReplicaArc] into an [EntryHandle] object.
        let handle = EntryHandle::new(this, key, mutex);
        // Dropping `on_evict` is user code. We do it here, where `entries` isn't locked and the [EntryHandle]
        // cleans up if it panics.
        std::mem::drop(limit);
        Ok(Some(handle.into_guard(guard)))
"""
    return replace(t, TRY_TAIL, new, 2)


def q04(t):
    """PLAUSIBLE (the borrow checker asks for the `this.clone()`). `try_lock` is one expression, with the lock
    on `entries` as a temporary of it: no block, no variable, no explicit drop of the limit. The limit is a
    parameter of the function, and the temporaries of the last expression of a function get dropped before
    its parameters, so `entries` is unlocked when the limit goes out of scope. But the [Guard] is the return
    value by then (as with m10, here in `try_lock` only and without a block), and it is lost if a destructor
    in the closure panics. It is lost too if unlocking `entries` panics: Rust doesn't drop the value of an
    expression when a destructor of its temporaries panics. The [Guard] and the key in it then never get
    dropped. (With the patch the lock on the entry is lost in that case too, because it is in the value of
    the block that holds `entries`. What this variant loses on top of that is the key of the call and the
    clone of `this`, which is an `Arc` of the map in `try_lock_owned`. The unit tests notice the key.)
    Breaks (3) in try_lock and try_lock_owned whenever they get the lock."""
    def edit(body):
        return replace(body, "        let guard = {\n" + k.SYNC_BLOCK_TRY + "        };\n" + TRY_TAIL,
                       """        Ok(Self::_try_lock_mutex_for_key(
            &mut Self::_lock_entries_for_key_sync(&this, &key, &mut limit)?,
            &key,
        )
        .map(|(mutex, guard)| Self::_make_guard(this.clone(), key, mutex, guard)))
""")
    return in_function(t, k.TRY_LOCK, edit)


def q06(t):
    """PLAUSIBLE. The lookup moves into `_lock_entries_for_key_async`, so that the lock on `entries` doesn't
    leave the helper: the helper takes the lookup as a function, calls it under `entries` and returns
    `(key, limit, what the lookup found)`. The limit is then a part of the helper's return value when the
    helper's `entries` gets unlocked. Rust doesn't drop the return value of a function when a destructor of
    its variables panics, so the limit, and the key, never get dropped if that unlock panics. This is the
    mistake of the third version of the patch (m4) with the return value of a function in the place of the
    value of a block.
    Breaks (1) on the path 'unlocking `entries` panics', at the end of the lookup: async_lock,
    async_lock_owned, try_lock_async, try_lock_owned_async."""
    def edit_helper(body):
        body = replace(body, "    async fn _lock_entries_for_key_async<'s, S, E, F, OnEvictFn>(\n",
                       "    async fn _lock_entries_for_key_async<'s, S, E, F, OnEvictFn, R>(\n")
        body = replace(body, """        mut limit: AsyncLimit<K, V, C, S, E, F, OnEvictFn>,
    ) -> Result<
        (
            K,
            AsyncLimit<K, V, C, S, E, F, OnEvictFn>,
            EntriesGuard<'s, K, V, C>,
        ),
        E,
    >
""", """        mut limit: AsyncLimit<K, V, C, S, E, F, OnEvictFn>,
        lookup: fn(&mut EntriesGuard<'_, K, V, C>, &K) -> R,
    ) -> Result<(K, AsyncLimit<K, V, C, S, E, F, OnEvictFn>, R), E>
""")
        body = replace(body, "        let entries = match max_entries {\n", "        let mut entries = match max_entries {\n")
        body = replace(body, "        Ok((key, limit, entries))\n",
                       "        let found = lookup(&mut entries, &key);\n        Ok((key, limit, found))\n")
        return body
    t = in_function(t, k.ASYNC_HELPER, edit_helper)
    t = replace(t, k.ASYNC_LOCK_HEAD, """        let (key, limit, mutex) = Self::_lock_entries_for_key_async(
            &this,
            key,
            limit,
            Self::_load_or_insert_mutex_for_key,
        )
        .await?;
""")
    t = replace(t, k.TRY_LOCK_ASYNC_HEAD, """        let (key, limit, guard) =
            Self::_lock_entries_for_key_async(&this, key, limit, Self::_try_lock_mutex_for_key)
                .await?;
""")
    return t


def q07(t):
    """PLAUSIBLE. It loses the key of the call, not its limit: the key is in the value of the block that holds
    `entries`, in `async_lock` and `try_lock_async`. The limit stays outside of the block, as in the patch.
    If unlocking `entries` panics at the end of the block, the key never gets dropped. The comment of the
    patch in that block says that `limit` and `key` still get dropped then.
    Breaks none of (1) to (4), which are about the limit. The key is lost on the path 'unlocking `entries`
    panics', at the end of the block: async_lock, async_lock_owned, try_lock_async, try_lock_owned_async."""
    t = replace(t, k.ASYNC_LOCK_HEAD, """        let (key, limit, entries) = Self::_lock_entries_for_key_async(&this, key, limit).await?;
        let (key, mutex) = {
            let mut entries = entries;
            let mutex = Self::_load_or_insert_mutex_for_key(&mut entries, &key);
            (key, mutex)
        };
""")
    t = replace(t, k.TRY_LOCK_ASYNC_HEAD, """        let (key, limit, entries) = Self::_lock_entries_for_key_async(&this, key, limit).await?;
        let (key, guard) = {
            let mut entries = entries;
            let guard = Self::_try_lock_mutex_for_key(&mut entries, &key);
            (key, guard)
        };
""")
    return t


def q08(t):
    """PLAUSIBLE. `let _limit = limit;` in the place of `std::mem::drop(limit);` in all six places (somebody
    who knows that `let _ = limit;` doesn't drop the limit, see n08, and gives the variable a name). That
    moves the limit into a new variable, which lives until the end of the arm or of the function. So
    `blocking_lock` and `async_lock` keep the limit while they wait for the entry, and in all six places
    the [Guard] is the value of the arm or of the function by the time the limit gets dropped.
    Breaks (4) in blocking_lock, blocking_lock_owned, async_lock, async_lock_owned, and (3) in all eight
    calls."""
    return in_the_place_of_the_drops(t, "let _limit = limit;")


# ---------------------------------------------------------------------------------------------------------
# Artificial variants: is this combination tested at all?
# ---------------------------------------------------------------------------------------------------------

def q02x(t):
    """ARTIFICIAL. q02 in two of its six places only: `blocking_lock` and `async_lock` forget the limit if
    the thread is unwinding from a panic and the key has an entry. For a new key, and in `try_lock` and
    `try_lock_async`, everything is as in the patch.
    Breaks (1) for a locking call that is made while its thread unwinds from a panic, for a key that has an
    entry: blocking_lock, blocking_lock_owned, async_lock, async_lock_owned."""
    old = "may have locked.\n" + k.DROP
    assert g.EXISTING_HEAD.endswith(old)
    return replace(t, old, "may have locked.\n" + indented(WHILE_UNWINDING, 16), 2)


def q02k(t):
    """ARTIFICIAL. q02 with a limit that is kept and not forgotten: in the six places where the patch drops
    the limit, the call doesn't if the thread is unwinding from a panic. The limit then gets dropped when
    the function returns: after `blocking_lock` and `async_lock` have waited for the entry, and in all
    four functions after the [Guard] has become the return value (as with m3 and m10).
    Breaks (4) in blocking_lock, blocking_lock_owned, async_lock, async_lock_owned, and (3) in all eight
    calls, for a locking call that is made while its thread unwinds from a panic."""
    return in_the_place_of_the_drops(t, "if !std::thread::panicking() {\n    std::mem::drop(limit);\n}")


def e01(t):
    """ARTIFICIAL. y21, but not for the first lock of the call: only when the call has called `on_evict` at
    least once and locking `entries` at the start of the next round of the eviction loop then panics on a
    map that wasn't poisoned before that lock, all eight calls: the limit is never dropped. Such a panic
    comes from the checks that run when `entries` gets locked, in the unit tests of the crate and with the
    `slow_assertions` feature.
    Breaks (1) on the path 'locking `entries` panics in one of its checks', after a call of on_evict."""
    t = g.count_on_evict_calls(t)
    caught = """                        let was_poisoned = this.borrow().entries.is_poisoned();
                        let mut entries = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            this.borrow()._entries()
                        })) {
                            Ok(entries) => entries,
                            Err(panic) => {
                                if !was_poisoned && NUM_CALLS >= 1 {
                                    // VARIANT e01
                                    LOSE_THE_LIMIT
                                }
                                std::panic::resume_unwind(panic);
                            }
                        };
"""
    t = in_function(t, k.SYNC_HELPER, lambda body: replace(
        body, s.LOCK_IN_LOOP, caught.replace("NUM_CALLS", "*num_calls").replace(
            "LOSE_THE_LIMIT", f"std::mem::forget(std::mem::replace(limit, {g.NO_SYNC_LIMIT}));")))
    t = in_function(t, k.ASYNC_HELPER, lambda body: replace(
        body, s.LOCK_IN_LOOP, caught.replace("NUM_CALLS", "num_calls").replace(
            "LOSE_THE_LIMIT", "std::mem::forget(limit);")))
    return t


def e02(t):
    """ARTIFICIAL. y20 with another condition: only when the call has called `on_evict` at least once and
    unlocking `entries` then panics at the end of the block in which the call looks up its entry, all eight
    calls: the limit is never dropped.
    Breaks (1) on the path 'unlocking `entries` panics', at the end of the block, after a call of
    on_evict."""
    t = g.count_on_evict_calls(t)
    for block in [k.SYNC_BLOCK_LOAD.replace("&mut limit)", "&mut limit, &mut num_calls)"),
                  k.SYNC_BLOCK_TRY.replace("&mut limit)", "&mut limit, &mut num_calls)"),
                  k.ASYNC_BLOCK_LOAD, k.ASYNC_BLOCK_TRY]:
        first_line, lookup = block.split("\n", 1)
        lookup = lookup.strip()
        new = first_line + f"""
            let found = {lookup};
            if num_calls >= 1 {{
                // VARIANT e02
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


def e03(t):
    """ARTIFICIAL. a11, only for a LockableLruCache: when a panic comes out of the scan for entries to evict,
    the call catches it, drops the limit right there, while `entries` is locked, and resumes the panic. The
    scan of a LockableLruCache calls one method of the key, `K::clone`.
    Breaks (2) on the path 'a method of the key panics in the scan' for LockableLruCache, all eight
    calls."""
    caught = f"""                        let scanned = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {{
                            Self::_lock_up_to_n_first_unlocked_entries(
                                this,
                                &mut entries,
                                num_overlimit_entries,
                                existing_entry,
                            )
                        }}));
                        let locked = match scanned {{
                            Ok(locked) => locked,
                            Err(panic) => {{
                                if {k.IS_LRU} {{
                                    // VARIANT e03
                                    DROP_THE_LIMIT
                                }}
                                std::panic::resume_unwind(panic)
                            }}
                        }};
"""
    t = in_function(t, k.SYNC_HELPER, lambda body: replace(
        body, g.SCAN_CALL, caught.replace(
            "DROP_THE_LIMIT", f"std::mem::drop(std::mem::replace(limit, {g.NO_SYNC_LIMIT}));")))
    t = in_function(t, k.ASYNC_HELPER, lambda body: replace(
        body, g.SCAN_CALL, caught.replace("DROP_THE_LIMIT", "std::mem::drop(limit);")))
    return t


def e04(t):
    """ARTIFICIAL. Only in `blocking_lock`, for a key that has an entry, when the call is made in an async
    context (on a thread that runs tokio tasks, for example inside `block_on` or in a spawned task, where
    waiting for the entry panics): the limit is never dropped. The variant finds out with a probe:
    `blocking_lock` of a new tokio mutex panics in an async context.
    Breaks (1) on the path 'blocking_lock panics because it is called in an async context':
    blocking_lock, blocking_lock_owned."""
    def edit(body):
        return replace(body, g.EXISTING_HEAD, k.HANDLE + """                let in_async_context = std::panic::catch_unwind(|| {
                    std::mem::drop(tokio::sync::Mutex::new(()).blocking_lock());
                })
                .is_err();
                if in_async_context {
                    // VARIANT e04: the wait below is going to panic
                    std::mem::forget(limit);
                } else {
                    std::mem::drop(limit);
                }
""")
    return in_function(t, k.BLOCKING_LOCK, edit)


def e05(t):
    """ARTIFICIAL. a15, but not in the first round of the eviction loop: only when the call has called
    `on_evict` at least once and the scan of a later round finds nothing to evict (the map, with an entry
    for the key of the call, is still over the limit, and no other entry is unlocked and has a value by
    then, for example because `on_evict` kept the guards that it got), all eight calls: the limit is dropped
    inside the block that holds `entries`. (Like a15, the variant marks this case with the value 1000 in its
    count of the calls of `on_evict`. So it does the same in a locking call that has called `on_evict` 1000
    times or more.)
    Breaks (2) on the path 'over the limit, nothing to evict', after a call of on_evict."""
    t = g.under_mutex_if(t, "num_calls >= 1000")
    t = g.count_on_evict_calls(t, sync_arg="limit.as_mut().unwrap()")
    t = in_function(t, k.SYNC_HELPER, lambda body: replace(
        body, g.NOTHING_TO_EVICT, g.NOTHING_TO_EVICT
        + "                            if *num_calls >= 1 {\n                                *num_calls = 1000;\n                            }\n"))
    t = in_function(t, k.ASYNC_HELPER, lambda body: replace(
        body, g.NOTHING_TO_EVICT, g.NOTHING_TO_EVICT
        + "                            if num_calls >= 1 {\n                                num_calls = 1000;\n                            }\n"))
    return t


def e06(t):
    """ARTIFICIAL. a08 with three in the place of two: only when `on_evict` returns an error in its third or
    a later call within one locking call, all eight calls: the limit is dropped while `entries` is locked.
    Breaks (2) on the path 'on_evict returns an error', from the third call on."""
    t = g.a08(t)
    return replace(t, "if num_calls >= 2 {\n", "if num_calls >= 3 {\n", 3)


VARIANTS = {f.__name__: f for f in [q01, q02, q03, q04, q06, q07, q08, q02x, q02k, e01, e02, e03, e04, e05, e06]}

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
