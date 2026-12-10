#!/usr/bin/env python3
"""Wrong variants of fix-drop-of-on_evict-closure.patch, to see whether the tests of the patch notice them.

    wrong-variants-of-the-on_evict-fix.py <name> <patched src/lockable_map_impl.rs> <src/lockable_map_impl.rs of 5e4e2c2> <output file>
    wrong-variants-of-the-on_evict-fix.py list

It writes the variant to the output file and prints what the variant does. Put the output in the place of
src/lockable_map_impl.rs in a tree that has the patch and that has the three test files of the patch,
repro/on_evict_closure_dropped_under_the_map_wide_mutex.rs, repro/on_evict_closure_dropped_on_more_paths.rs
and repro/on_evict_closure_dropped_in_more_combinations.rs, in tests/, and run the tests of the patch:

    cargo test --all-features --lib -- limit_gets_dropped unwind_safe
    cargo test --test on_evict_closure_dropped_under_the_map_wide_mutex
    cargo test --test on_evict_closure_dropped_on_more_paths
    cargo test --test on_evict_closure_dropped_in_more_combinations

Each variant is the patched file with a few exact text replacements, so this only works on the version of the
patch that is in this folder. The generators check their input first: it has to have every change that the
patch of this folder makes to the code in front of the unit tests, or they stop with a message. They compare
the lines in the hunks of the patch and not the rest of the file. So don't run a generator on a file that has
other changes or that already is a variant: it can pass the check. A replacement whose old text isn't found
exactly once (or the stated number of times), a function that isn't found, or a function that doesn't end the
way a variant expects, is an error too.

This file writes 19 variants. m13 is not a wrong variant, and m15 is one that the crate's own tests notice.
The 17 others are the ones in the first table of the README. more-wrong-variants-of-the-on_evict-fix.py
writes 28 more, wrong-variants-of-the-on_evict-fix-from-the-sixth-review.py 31 more, and
wrong-variants-of-the-on_evict-fix-from-the-seventh-review.py 15 more.
"""
import os
import re
import sys

PATCH = "fix-drop-of-on_evict-closure.patch"
UNIT_TESTS = "#[cfg(test)]\nmod tests {\n"


def read_file(path):
    try:
        with open(path, encoding="utf-8") as file:
            return file.read()
    except OSError as error:
        sys.exit(f"Can't read {path}: {error.strerror}")
    except UnicodeDecodeError:
        sys.exit(f"Can't read {path}: it isn't UTF-8 text")


def write_file(path, text):
    try:
        file = open(path, "w", encoding="utf-8")
    except OSError as error:
        sys.exit(f"Can't write {path}: {error.strerror}")
    try:
        with file:
            file.write(text)
    except OSError as error:
        sys.exit(f"Can't write {path}: {error.strerror}. A part of the variant may be in that file now.")


def read_input(path, patched=True):
    """Reads `path` and makes sure that it has the changes that the patch of this folder makes to the code of
    src/lockable_map_impl.rs in front of the unit tests (with `patched=False`: that it doesn't have them yet).
    Each hunk of the patch for that part of the file has to be in it, the way the patch leaves it (with
    `patched=False`: the way the patch finds it). The unit tests of the file can be other ones: a hunk is left
    out if it starts behind the code of the file and has the heading of the module of the unit tests.

    Only the lines in the hunks of the patch are compared: the changed lines and the context lines around
    them. A change in another line of the code isn't noticed. A file that already is a variant passes if the
    variant left these lines alone (a11, e03 and y21 do). The unit tests aren't compared."""
    text = read_file(path)
    patch = read_file(os.path.join(os.path.dirname(os.path.abspath(__file__)), PATCH))
    code = text.split(UNIT_TESTS)[0]
    num_lines = code.count("\n") if UNIT_TESTS in text else 0
    hunks, in_file, old_left, new_left, line_number, too_short = [], False, 0, 0, 0, False
    for line in patch.splitlines(keepends=True):
        if old_left > 0 or new_left > 0:
            # A line of a hunk: " " is in the file before and after the patch, "-" before, "+" after
            kind = " " if line == "\n" else line[0]
            old_left -= kind in " -"
            new_left -= kind in " +"
            if kind in (" +" if patched else " -"):
                if in_file and line_number <= num_lines:
                    hunks[-1] += line[1:] or line
                line_number += 1
            continue
        header = re.match(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", line)
        if line.startswith("diff --git "):
            in_file = line.split()[-1] == "b/src/lockable_map_impl.rs"
        elif header:
            old_start, old_left, new_start, new_left = (1 if n is None else int(n) for n in header.groups())
            line_number = new_start if patched else old_start
            if in_file and line_number <= num_lines:
                hunks.append("")
            elif in_file and not line.rstrip("\n").endswith("@@ " + UNIT_TESTS.split("\n")[1]):
                # A hunk for the code in front of the unit tests, and the file doesn't have that many lines
                too_short = True
    if too_short or not hunks or not all(hunk in code for hunk in hunks):
        sys.exit(f"{path} is not src/lockable_map_impl.rs of 5e4e2c2 {'with' if patched else 'without'} {PATCH} "
                 "of this folder. The variants are exact text replacements, so they need exactly that code.")
    return text


def replace(text, old, new, count=1):
    found = text.count(old)
    if found != count:
        sys.exit(f"expected {count} occurrence(s), found {found}: {old[:90]!r}")
    return text.replace(old, new)


def position(text, marker, start=0, where="the patched file"):
    found = text.find(marker, start)
    if found < 0:
        sys.exit(f"not found in {where}: {marker[:90]!r}")
    return found


def function(text, start_marker, end_marker, where="the patched file"):
    start = position(text, start_marker, 0, where)
    end = position(text, end_marker, start, where)
    return start, end


DROP = "                std::mem::drop(limit);\n"          # in the arms of blocking_lock and async_lock (4x)
DROP_TRY = "        std::mem::drop(limit);\n        Ok(guard)\n"  # in try_lock and try_lock_async (2x)

SYNC_BLOCK_LOAD = """            let mut entries = Self::_lock_entries_for_key_sync(&this, &key, &mut limit)?;
            Self::_load_or_insert_mutex_for_key(&mut entries, &key)
"""
SYNC_BLOCK_TRY = """            let mut entries = Self::_lock_entries_for_key_sync(&this, &key, &mut limit)?;
            Self::_try_lock_mutex_for_key(&mut entries, &key)
"""
ASYNC_BLOCK_LOAD = """            let mut entries = entries;
            Self::_load_or_insert_mutex_for_key(&mut entries, &key)
"""
ASYNC_BLOCK_TRY = """            let mut entries = entries;
            Self::_try_lock_mutex_for_key(&mut entries, &key)
"""
MATCH = """        // Now we have an Arc::clone of the mutex for this key, and the global mutex is already unlocked so other threads can access the cache.

        match mutex {
"""
MAP_GUARD = "        let guard = guard.map(|(mutex, guard)| Self::_make_guard(this, key, mutex, guard));\n"
HANDLE = "                let handle = EntryHandle::new(this, key, mutex);\n"
EXISTING_SYNC_TAIL = """                // The following blocks the thread until the mutex for this key is acquired.
                let guard = handle.mutex().blocking_lock_owned();
                Ok(handle.into_guard(guard))
"""
EXISTING_ASYNC_TAIL = """                // The following blocks the task until the mutex for this key is acquired.
                let guard = handle.mutex().lock_owned().await;
                Ok(handle.into_guard(guard))
"""
IS_OWNED = 'std::any::type_name::<S>().starts_with("alloc::sync::Arc")'


def m1(t, base):
    """The limit is declared after `entries` inside the block that holds it, in all four functions (all eight
    calls). It gets dropped at the end of the block, before `entries`."""
    t = replace(t, SYNC_BLOCK_LOAD, SYNC_BLOCK_LOAD.replace("?;\n", "?;\n            let _limit = limit;\n", 1))
    t = replace(t, SYNC_BLOCK_TRY, SYNC_BLOCK_TRY.replace("?;\n", "?;\n            let _limit = limit;\n", 1))
    t = replace(t, ASYNC_BLOCK_LOAD, ASYNC_BLOCK_LOAD.replace("entries;\n", "entries;\n            let _limit = limit;\n", 1))
    t = replace(t, ASYNC_BLOCK_TRY, ASYNC_BLOCK_TRY.replace("entries;\n", "entries;\n            let _limit = limit;\n", 1))
    t = replace(t, DROP, "", 4)
    t = replace(t, DROP_TRY, "        Ok(guard)\n", 2)
    return t


def m2(t, base):
    """The limit is dropped right after the block that holds `entries`, before the EntryHandle or Guard exists,
    in all four functions (all eight calls). (The first version of the patch, which is not in the history of
    this repository: the oldest version there is the second.)"""
    t = replace(t, MATCH, MATCH.replace("        match mutex {", "        std::mem::drop(limit);\n        match mutex {"), 2)
    t = replace(t, DROP, "", 4)
    t = replace(t, MAP_GUARD, "        std::mem::drop(limit);\n" + MAP_GUARD, 2)
    t = replace(t, DROP_TRY, "        Ok(guard)\n", 2)
    return t


def m2a(t, base):
    """Only where the key has an entry, in blocking_lock and async_lock: the limit is dropped before the
    EntryHandle exists."""
    old_sync = HANDLE + """                // Dropping `on_evict` is user code. We do it here, where `entries` isn't locked and the [EntryHandle]
                // cleans up if it panics, and before we wait for the entry, which something that it owns may have locked.
""" + DROP
    new = DROP + HANDLE
    t = replace(t, old_sync, new, 2)
    return t


def m3(t, base):
    """The limit is kept until the call has waited for its entry, in blocking_lock and async_lock."""
    old = HANDLE + """                // Dropping `on_evict` is user code. We do it here, where `entries` isn't locked and the [EntryHandle]
                // cleans up if it panics, and before we wait for the entry, which something that it owns may have locked.
""" + DROP
    t = replace(t, old, HANDLE, 2)
    t = replace(t, EXISTING_SYNC_TAIL, """                let guard = handle.mutex().blocking_lock_owned();
                let guard = handle.into_guard(guard);
                std::mem::drop(limit);
                Ok(guard)
""")
    t = replace(t, EXISTING_ASYNC_TAIL, """                let guard = handle.mutex().lock_owned().await;
                let guard = handle.into_guard(guard);
                std::mem::drop(limit);
                Ok(guard)
""")
    return t


ASYNC_LOCK_HEAD = """        let (key, limit, entries) = Self::_lock_entries_for_key_async(&this, key, limit).await?;
        let mutex = {
            // `entries` lives in this block, `limit` and `key` outside of it. So `entries` gets unlocked before
            // `limit` gets dropped if the following panics. And `limit` and `key` still get dropped if unlocking
            // panics, which it can with the checks of `slow_assertions`: Rust doesn't drop the value of a block
            // when a destructor of the block's variables panics, so they must not be part of it.
            let mut entries = entries;
            Self::_load_or_insert_mutex_for_key(&mut entries, &key)
        };
"""
TRY_LOCK_ASYNC_HEAD = ASYNC_LOCK_HEAD.replace("let mutex = {", "let guard = {").replace(
    "Self::_load_or_insert_mutex_for_key(&mut entries, &key)", "Self::_try_lock_mutex_for_key(&mut entries, &key)")


def m4(t, base):
    """The third version: the limit and the key are in the value of the block that holds `entries`, in
    async_lock and try_lock_async."""
    t = replace(t, ASYNC_LOCK_HEAD, """        let (key, limit, mutex) = {
            let (key, limit, mut entries) =
                Self::_lock_entries_for_key_async(&this, key, limit).await?;
            let mutex = Self::_load_or_insert_mutex_for_key(&mut entries, &key);
            (key, limit, mutex)
        };
""")
    t = replace(t, TRY_LOCK_ASYNC_HEAD, """        let (key, limit, guard) = {
            let (key, limit, mut entries) =
                Self::_lock_entries_for_key_async(&this, key, limit).await?;
            let guard = Self::_try_lock_mutex_for_key(&mut entries, &key);
            (key, limit, guard)
        };
""")
    return t


def m8(t, base):
    """The third version with the limit declared after `entries`: the limit is in the value of the block and is
    declared after `entries`, in async_lock and try_lock_async. A panic inside the block then drops it while
    `entries` is locked."""
    t = replace(t, ASYNC_LOCK_HEAD, """        let (key, limit, mutex) = {
            let (key, limit, entries) = Self::_lock_entries_for_key_async(&this, key, limit).await?;
            let mut entries = entries;
            let limit = limit;
            let mutex = Self::_load_or_insert_mutex_for_key(&mut entries, &key);
            (key, limit, mutex)
        };
""")
    t = replace(t, TRY_LOCK_ASYNC_HEAD, """        let (key, limit, guard) = {
            let (key, limit, entries) = Self::_lock_entries_for_key_async(&this, key, limit).await?;
            let mut entries = entries;
            let limit = limit;
            let guard = Self::_try_lock_mutex_for_key(&mut entries, &key);
            (key, limit, guard)
        };
""")
    return t


SYNC_HELPER = ("    /// Locks `entries` for a locking call for `key`.\n    ///\n    /// With [SyncLimit::SoftLimit]",
               "    /// Gets a reference to the entry of `key`, under the lock on `entries` that the caller holds.\n    /// If `key` doesn't have an entry, this inserts one without value and locks it.\n    // WARNING")
ASYNC_HELPER = ("    /// Locks `entries` for a locking call for `key`.\n    ///\n    /// With [AsyncLimit::SoftLimit]",
                SYNC_HELPER[0])
BLOCKING_LOCK = ("    #[inline]\n    pub fn blocking_lock<S, E, OnEvictFn>(", "    #[inline]\n    pub async fn async_lock<S, E, F, OnEvictFn>(")
ASYNC_LOCK = (BLOCKING_LOCK[1], "    #[inline]\n    pub fn try_lock<S, E, OnEvictFn>(")
TRY_LOCK = (ASYNC_LOCK[1], "    #[inline]\n    pub async fn try_lock_async<S, E, F, OnEvictFn>(")
TRY_LOCK_ASYNC = (TRY_LOCK[1], "    /// Goes through the entries in the iteration order of the map and locks the ones that are currently unlocked,")


def from_base(t, base, functions):
    for markers in functions:
        s, e = function(t, *markers)
        bs, be = function(base, *markers, where="the file of 5e4e2c2")
        t = t[:s] + base[bs:be] + t[e:]
    return t


def m5(t, base):
    """The sync half of the patch is missing: _lock_entries_for_key_sync takes the limit and drops it before it
    returns, as at 5e4e2c2. The async calls are as in the patch."""
    return from_base(t, base, [SYNC_HELPER, BLOCKING_LOCK, TRY_LOCK])


def m5a(t, base):
    """The async half of the patch is missing: _lock_entries_for_key_async drops the limit before it returns,
    as at 5e4e2c2. The sync calls are as in the patch."""
    return from_base(t, base, [ASYNC_HELPER, ASYNC_LOCK, TRY_LOCK_ASYNC])


def m6a(t, base):
    """Only in the _owned calls (S is an Arc): blocking_lock_owned and async_lock_owned keep the limit until
    they have waited for the entry."""
    old = HANDLE + """                // Dropping `on_evict` is user code. We do it here, where `entries` isn't locked and the [EntryHandle]
                // cleans up if it panics, and before we wait for the entry, which something that it owns may have locked.
""" + DROP
    new = HANDLE + f"""                let limit = if {IS_OWNED} {{
                    Some(limit)
                }} else {{
                    std::mem::drop(limit);
                    None
                }};
"""
    t = replace(t, old, new, 2)
    t = replace(t, EXISTING_SYNC_TAIL, """                let guard = handle.mutex().blocking_lock_owned();
                let guard = handle.into_guard(guard);
                std::mem::drop(limit);
                Ok(guard)
""")
    t = replace(t, EXISTING_ASYNC_TAIL, """                let guard = handle.mutex().lock_owned().await;
                let guard = handle.into_guard(guard);
                std::mem::drop(limit);
                Ok(guard)
""")
    return t


def under_mutex_if(t, condition):
    early = f"""            if {condition} {{
                std::mem::drop(limit.take());
            }}
"""
    for markers, block in [(BLOCKING_LOCK, SYNC_BLOCK_LOAD), (TRY_LOCK, SYNC_BLOCK_TRY)]:
        s, e = function(t, *markers)
        body = t[s:e]
        first_line, rest = block.split("\n", 1)
        new_first = first_line.replace("&mut limit", "limit.as_mut().unwrap()")
        body = replace(body, block, new_first + "\n" + early + rest)
        head = "        let mutex = {\n" if "load_or_insert" in block else "        let guard = {\n"
        body = replace(body, head, "        let mut limit = Some(limit);\n" + head)
        t = t[:s] + body + t[e:]
    for markers, block in [(ASYNC_LOCK, ASYNC_BLOCK_LOAD), (TRY_LOCK_ASYNC, ASYNC_BLOCK_TRY)]:
        s, e = function(t, *markers)
        body = t[s:e]
        first_line, rest = block.split("\n", 1)
        body = replace(body, block, first_line + "\n" + early + rest)
        head = "        let mutex = {\n" if "load_or_insert" in block else "        let guard = {\n"
        body = replace(body, head, "        let mut limit = Some(limit);\n" + head)
        t = t[:s] + body + t[e:]
    return t


def m6b(t, base):
    """Only in the four _owned calls (S is an Arc): the limit is dropped inside the block that holds
    `entries`. The other four calls are as in the patch."""
    return under_mutex_if(t, IS_OWNED)


IS_LRU = 'std::any::type_name::<C>().contains("LockableLruCacheConfig")'


def m12(t, base):
    """Only for LockableLruCache (C is its config), all eight calls: the limit is dropped inside the block that
    holds `entries`. For LockableHashMap everything is as in the patch."""
    return under_mutex_if(t, IS_LRU)


def m11(t, base):
    """Only in the four _owned calls (S is an Arc): the limit is dropped right after the block that holds
    `entries`, before the EntryHandle or Guard exists (variant m2, but only for the _owned calls)."""
    early = f"""        let mut limit = Some(limit);
        if {IS_OWNED} {{
            std::mem::drop(limit.take());
        }}
"""
    t = replace(t, MATCH, MATCH.replace("        match mutex {", early + "        match mutex {"), 2)
    t = replace(t, MAP_GUARD, early + MAP_GUARD, 2)
    return t


def m9(t, base):
    """The second version: _lock_entries_for_key_async borrows the limit (&mut) like the sync one, and
    async_lock and try_lock_async keep it and drop it where the patch does."""
    s, e = function(t, *ASYNC_HELPER)
    body = t[s:e]
    body = replace(body, "        mut limit: AsyncLimit<K, V, C, S, E, F, OnEvictFn>,\n", "        limit: &mut AsyncLimit<K, V, C, S, E, F, OnEvictFn>,\n")
    body = replace(body, """    ) -> Result<
        (
            K,
            AsyncLimit<K, V, C, S, E, F, OnEvictFn>,
            EntriesGuard<'s, K, V, C>,
        ),
        E,
    >
""", "    ) -> Result<(K, EntriesGuard<'s, K, V, C>), E>\n")
    body = replace(body, "        let max_entries = match &limit {\n", "        let max_entries = match &*limit {\n")
    body = replace(body, "                    let evicting = match &mut limit {\n", "                    let evicting = match &mut *limit {\n")
    body = replace(body, "        Ok((key, limit, entries))\n", "        Ok((key, entries))\n")
    t = t[:s] + body + t[e:]
    for markers in [ASYNC_LOCK, TRY_LOCK_ASYNC]:
        s, e = function(t, *markers)
        body = t[s:e]
        body = replace(body, "        limit: AsyncLimit<K, V, C, S, E, F, OnEvictFn>,\n", "        mut limit: AsyncLimit<K, V, C, S, E, F, OnEvictFn>,\n")
        body = replace(body, "        let (key, limit, entries) = Self::_lock_entries_for_key_async(&this, key, limit).await?;\n",
                       "        let (key, entries) =\n            Self::_lock_entries_for_key_async(&this, key, &mut limit).await?;\n")
        t = t[:s] + body + t[e:]
    return t


def m13(t, base):
    """Not a wrong drop order: blocking_lock always panics, before it does anything (the limit gets dropped by
    the unwinding, the map-wide mutex isn't locked). An experiment: run only the tests of key_panics on it.
    Their sweep has to fail and not run forever. (A whole test file aborts on it: in other tests the closure
    owns something whose destructor panics, and that panic comes while the panic of the call unwinds.)"""
    s, e = function(t, *BLOCKING_LOCK)
    body = t[s:e]
    body = replace(body, "    {\n        let mutex = {\n",
                   '    {\n        if true {\n            panic!("This call always panics");\n        }\n        let mutex = {\n')
    return t[:s] + body + t[e:]


def m7(t, base):
    """Only in try_lock (not try_lock_async): the limit is dropped before the Guard exists."""
    s, e = function(t, *TRY_LOCK)
    body = t[s:e]
    body = replace(body, MAP_GUARD, "        std::mem::drop(limit);\n" + MAP_GUARD)
    body = replace(body, DROP_TRY, "        Ok(guard)\n")
    return t[:s] + body + t[e:]


def m10(t, base):
    """No explicit drop where the call has the lock already (new key in blocking_lock and async_lock, and
    try_lock and try_lock_async): the limit goes out of scope when the function returns, after the Guard has
    become the return value."""
    old = """                let guard = Self::_make_guard(this, key, mutex, guard);
                // Dropping `on_evict` is user code. We do it here, where `entries` isn't locked and the [Guard]
                // cleans up if it panics.
                std::mem::drop(limit);
                Ok(guard)
"""
    t = replace(t, old, "                Ok(Self::_make_guard(this, key, mutex, guard))\n", 2)
    old = MAP_GUARD + """        // Dropping `on_evict` is user code. We do it here, where `entries` isn't locked and the [Guard]
        // cleans up if it panics.
        std::mem::drop(limit);
        Ok(guard)
"""
    t = replace(t, old, "        Ok(guard.map(|(mutex, guard)| Self::_make_guard(this, key, mutex, guard)))\n", 2)
    return t


SYNC_LOCK_ENTRIES = "            let mut entries = Self::_lock_entries_for_key_sync(&this, &key, &mut limit)?;\n"


def m14(t, base):
    """Only when `on_evict` returns an error, in all four functions (all eight calls): the limit is dropped
    while `entries` is locked (the call locks `entries` again for it). Every other path is as in the patch.
    An artificial variant: it asks whether any test takes the path on which `on_evict` returns an error."""
    t = replace(t, SYNC_LOCK_ENTRIES, """            let mut entries = match Self::_lock_entries_for_key_sync(&this, &key, &mut limit) {
                Ok(entries) => entries,
                Err(err) => {
                    let _entries = this.borrow()._entries();
                    std::mem::drop(limit);
                    return Err(err);
                }
            };
""", 2)
    s, e = function(t, *ASYNC_HELPER)
    body = t[s:e]
    body = replace(body, "                    evicting.await?;\n", """                    if let Err(err) = evicting.await {
                        let _entries = this.borrow()._entries();
                        std::mem::drop(limit);
                        return Err(err);
                    }
""")
    return t[:s] + body + t[e:]


def m15(t, base):
    """Only when `on_evict` panics, in blocking_lock and try_lock: the limit is dropped while `entries` is
    locked (the call catches the panic, locks `entries`, drops the limit and resumes the panic). Every other
    path is as in the patch. An artificial variant: it asks whether any test takes the path on which
    `on_evict` panics. It also turns the panic of a key method into another panic, which
    tests/panic_in_key_during_eviction.rs of the crate notices. m16 doesn't."""
    t = replace(t, SYNC_LOCK_ENTRIES, """            let locked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                Self::_lock_entries_for_key_sync(&this, &key, &mut limit)
            }));
            let mut entries = match locked {
                Ok(entries) => entries?,
                Err(panic) => {
                    let _entries = this.borrow()._entries();
                    std::mem::drop(limit);
                    std::panic::resume_unwind(panic)
                }
            };
""", 2)
    return t


def m16(t, base):
    """Like m15, but the panic of a key method still comes out of the call as it is: only when `on_evict`
    panics (the map-wide mutex isn't poisoned then), blocking_lock and try_lock drop the limit while they hold
    that mutex. When a key method panicked under the mutex (it is poisoned then), the limit is dropped after
    the mutex was released, as in the patch."""
    t = replace(t, SYNC_LOCK_ENTRIES, """            let locked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                Self::_lock_entries_for_key_sync(&this, &key, &mut limit)
            }));
            let mut entries = match locked {
                Ok(entries) => entries?,
                Err(panic) => {
                    match this.borrow().entries.lock() {
                        Ok(_entries) => std::mem::drop(limit),
                        Err(poisoned) => {
                            std::mem::drop(poisoned);
                            std::mem::drop(limit);
                        }
                    }
                    std::panic::resume_unwind(panic)
                }
            };
""", 2)
    return t


MUTANTS = {"m1": m1, "m2": m2, "m2a": m2a, "m3": m3, "m4": m4, "m5": m5, "m5a": m5a, "m6a": m6a, "m6b": m6b,
           "m7": m7, "m8": m8, "m10": m10, "m9": m9, "m11": m11, "m12": m12, "m13": m13, "m14": m14, "m15": m15, "m16": m16}

if __name__ == "__main__":
    if sys.argv[1:] == ["list"]:
        print(" ".join(MUTANTS))
        sys.exit(0)
    if len(sys.argv) != 5 or sys.argv[1] not in MUTANTS:
        sys.exit(__doc__)
    name, patched, base, out = sys.argv[1:5]
    text = read_input(patched)
    base_text = read_input(base, patched=False)
    mutated = MUTANTS[name](text, base_text)
    assert mutated != text
    write_file(out, mutated)
    print(MUTANTS[name].__doc__)
