#!/usr/bin/env python3
"""More wrong variants of fix-drop-of-on_evict-closure.patch, from a review of the tests of the patch.

    more-wrong-variants-of-the-on_evict-fix.py <name> <patched src/lockable_map_impl.rs> <output file>
    more-wrong-variants-of-the-on_evict-fix.py list

It works like wrong-variants-of-the-on_evict-fix.py, which has to be in the same folder, because this file uses
its texts. It writes the variant to the output file and prints what the variant does. Each variant is the
patched file with exact text replacements, so this only works on the version of the patch that is in this
folder. wrong-variants-of-the-on_evict-fix-from-the-sixth-review.py writes 31 more variants, and
wrong-variants-of-the-on_evict-fix-from-the-seventh-review.py 15 more.

The descriptions name the four things that the patch makes sure of for the limit of a locking call:
 (1) it gets dropped exactly once, on every path;
 (2) it never gets dropped while `entries`, the mutex around all entries, is locked;
 (3) when it gets dropped, the call's reference to its entry, and the lock on the entry if the call has it,
     are in an EntryHandle or a Guard that is still a local variable of the call (not the value that the
     call is about to return), so that they get cleaned up if dropping the limit panics;
 (4) it gets dropped before the call waits for its entry.

The eight variants n01 to n08 (there is no n06) are mistakes that somebody who changes these calls could make.
The 20 others, a01 to a18 and n09, are artificial: each breaks one of the four in one situation only (on one
path, for one kind of map or in one call; n09 in every call of `try_lock`), to see whether a test goes
there. The patched code has no branch in these places, so nobody would write a01 to a18 by accident.
"""
import importlib.util
import os
import sys

# The texts and the helpers of the other generator. Loading it must not leave a `__pycache__` in this folder.
sys.dont_write_bytecode = True
_spec = importlib.util.spec_from_file_location(
    "wrong_variants_of_the_on_evict_fix",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "wrong-variants-of-the-on_evict-fix.py"),
)
k = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(k)
replace, function = k.replace, k.function

NO_SYNC_LIMIT = "SyncLimit::NoLimit { _k: PhantomData, _v: PhantomData, _c: PhantomData, _p: PhantomData }"

EXISTING_HEAD = k.HANDLE + """                // Dropping `on_evict` is user code. We do it here, where `entries` isn't locked and the [EntryHandle]
                // cleans up if it panics, and before we wait for the entry, which something that it owns may have locked.
""" + k.DROP

ASYNC_CALL = "        let (key, limit, entries) = Self::_lock_entries_for_key_async(&this, key, limit).await?;\n"


def in_function(t, markers, edit):
    s, e = function(t, *markers)
    return t[:s] + edit(t[s:e]) + t[e:]


# ---------------------------------------------------------------------------------------------------------
# Plumbing that several variants share
# ---------------------------------------------------------------------------------------------------------

def sync_helper_by_value(t, result):
    """_lock_entries_for_key_sync takes the limit by value and hands it back. `result` is the tuple that it
    returns, "(limit, entries)" or "(entries, limit)"."""
    types = {"(limit, entries)": "(SyncLimit<K, V, C, S, E, OnEvictFn>, EntriesGuard<'s, K, V, C>)",
             "(entries, limit)": "(EntriesGuard<'s, K, V, C>, SyncLimit<K, V, C, S, E, OnEvictFn>)"}[result]

    def edit(body):
        body = replace(body, "        limit: &mut SyncLimit<K, V, C, S, E, OnEvictFn>,\n    ) -> Result<EntriesGuard<'s, K, V, C>, E>\n",
                       f"        mut limit: SyncLimit<K, V, C, S, E, OnEvictFn>,\n    ) -> Result<{types}, E>\n")
        body = replace(body, "        let entries = match limit {\n", "        let entries = match &mut limit {\n")
        body = replace(body, "        Ok(entries)\n", f"        Ok({result})\n")
        return body
    t = in_function(t, k.SYNC_HELPER, edit)
    for markers in [k.BLOCKING_LOCK, k.TRY_LOCK]:
        t = in_function(t, markers, lambda body: replace(
            body, "        mut limit: SyncLimit<K, V, C, S, E, OnEvictFn>,\n", "        limit: SyncLimit<K, V, C, S, E, OnEvictFn>,\n"))
    return t


def count_on_evict_calls(t, sync_arg="&mut limit"):
    """`num_calls` in the four functions: how often the call has called `on_evict`. The count goes up right
    before `on_evict` gets called in the sync calls, and in the async calls when `on_evict` has returned its
    future, before that future gets awaited. So in the sync calls it includes the call of `on_evict` that is
    running. In the async calls it includes that call while its future runs, and not yet while the closure
    itself runs (y14 uses that)."""
    def edit_sync_helper(body):
        body = replace(body, "        limit: &mut SyncLimit<K, V, C, S, E, OnEvictFn>,\n",
                       "        limit: &mut SyncLimit<K, V, C, S, E, OnEvictFn>,\n        num_calls: &mut usize,\n")
        body = replace(body, "                    on_evict(locked)?;\n",
                       "                    *num_calls += 1;\n                    on_evict(locked)?;\n")
        return body
    t = in_function(t, k.SYNC_HELPER, edit_sync_helper)
    for markers, head in [(k.BLOCKING_LOCK, "        let mutex = {\n"), (k.TRY_LOCK, "        let guard = {\n")]:
        def edit(body, head=head):
            body = replace(body, f"Self::_lock_entries_for_key_sync(&this, &key, {sync_arg})",
                           f"Self::_lock_entries_for_key_sync(&this, &key, {sync_arg}, &mut num_calls)")
            body = replace(body, head, "        let mut num_calls = 0usize;\n" + head)
            return body
        t = in_function(t, markers, edit)

    def edit_async_helper(body):
        body = replace(body, """            AsyncLimit<K, V, C, S, E, F, OnEvictFn>,
            EntriesGuard<'s, K, V, C>,
        ),
""", """            AsyncLimit<K, V, C, S, E, F, OnEvictFn>,
            EntriesGuard<'s, K, V, C>,
            usize,
        ),
""")
        body = replace(body, "        let max_entries = match &limit {\n", "        let mut num_calls = 0usize;\n        let max_entries = match &limit {\n")
        body = replace(body, "                    evicting.await?;\n", "                    num_calls += 1;\n                    evicting.await?;\n")
        body = replace(body, "        Ok((key, limit, entries))\n", "        Ok((key, limit, entries, num_calls))\n")
        return body
    t = in_function(t, k.ASYNC_HELPER, edit_async_helper)
    t = replace(t, ASYNC_CALL, "        let (key, limit, entries, num_calls) =\n            Self::_lock_entries_for_key_async(&this, key, limit).await?;\n", 2)
    return t


def under_mutex_if(t, condition, sync=True, async_=True, async_lock=True):
    """Like under_mutex_if of the known generator: the limit is dropped inside the block that holds `entries`
    if `condition` holds there. `entries` and `key` are in scope of the condition."""
    early = f"""            if {condition} {{
                std::mem::drop(limit.take());
            }}
"""
    if sync:
        for markers, block in [(k.BLOCKING_LOCK, k.SYNC_BLOCK_LOAD), (k.TRY_LOCK, k.SYNC_BLOCK_TRY)]:
            def edit(body, block=block):
                first_line, rest = block.split("\n", 1)
                new_first = first_line.replace("&mut limit", "limit.as_mut().unwrap()")
                body = replace(body, block, new_first + "\n" + early + rest)
                head = "        let mutex = {\n" if "load_or_insert" in block else "        let guard = {\n"
                body = replace(body, head, "        let mut limit = Some(limit);\n" + head)
                return body
            t = in_function(t, markers, edit)
    if async_:
        for markers, block in [(k.ASYNC_LOCK, k.ASYNC_BLOCK_LOAD), (k.TRY_LOCK_ASYNC, k.ASYNC_BLOCK_TRY)]:
            if markers is k.ASYNC_LOCK and not async_lock:
                continue

            def edit(body, block=block):
                first_line, rest = block.split("\n", 1)
                body = replace(body, block, first_line + "\n" + early + rest)
                head = "        let mutex = {\n" if "load_or_insert" in block else "        let guard = {\n"
                body = replace(body, head, "        let mut limit = Some(limit);\n" + head)
                return body
            t = in_function(t, markers, edit)
    return t


def before_handle_if(t, condition):
    """The limit is dropped right after the block that holds `entries`, before the EntryHandle or the Guard
    exists, if `condition` holds (variant m11 of the known generator with another condition)."""
    early = f"""        let mut limit = Some(limit);
        if {condition} {{
            std::mem::drop(limit.take());
        }}
"""
    t = replace(t, k.MATCH, k.MATCH.replace("        match mutex {", early + "        match mutex {"), 2)
    t = replace(t, k.MAP_GUARD, early + k.MAP_GUARD, 2)
    return t


def keep_until_waited_if(t, condition):
    """blocking_lock and async_lock keep the limit until they have waited for the entry if `condition` holds
    (variant m6a of the known generator with another condition)."""
    new = k.HANDLE + f"""                let limit = if {condition} {{
                    Some(limit)
                }} else {{
                    std::mem::drop(limit);
                    None
                }};
"""
    t = replace(t, EXISTING_HEAD, new, 2)
    t = replace(t, k.EXISTING_SYNC_TAIL, """                let guard = handle.mutex().blocking_lock_owned();
                let guard = handle.into_guard(guard);
                std::mem::drop(limit);
                Ok(guard)
""")
    t = replace(t, k.EXISTING_ASYNC_TAIL, """                let guard = handle.mutex().lock_owned().await;
                let guard = handle.into_guard(guard);
                std::mem::drop(limit);
                Ok(guard)
""")
    return t


# ---------------------------------------------------------------------------------------------------------
# Mistakes that a maintainer could make
# ---------------------------------------------------------------------------------------------------------

def n01(t):
    """PLAUSIBLE. The mistake of the third version of the patch, made in the sync calls (the third version
    made it in the async calls, see m4): `_lock_entries_for_key_sync` takes the
    limit by value and hands it back, like the async one, and `blocking_lock` and `try_lock` have the limit
    in the value of the block that holds `entries`. They lose the limit if unlocking `entries` panics.
    Breaks (1) on the path 'unlocking `entries` panics', in blocking_lock, blocking_lock_owned, try_lock,
    try_lock_owned."""
    t = sync_helper_by_value(t, "(limit, entries)")
    t = replace(t, "        let mutex = {\n" + k.SYNC_BLOCK_LOAD + "        };\n", """        let (limit, mutex) = {
            let (limit, mut entries) = Self::_lock_entries_for_key_sync(&this, &key, limit)?;
            let mutex = Self::_load_or_insert_mutex_for_key(&mut entries, &key);
            (limit, mutex)
        };
""")
    t = replace(t, "        let guard = {\n" + k.SYNC_BLOCK_TRY + "        };\n", """        let (limit, guard) = {
            let (limit, mut entries) = Self::_lock_entries_for_key_sync(&this, &key, limit)?;
            let guard = Self::_try_lock_mutex_for_key(&mut entries, &key);
            (limit, guard)
        };
""")
    return t


def n02(t):
    """PLAUSIBLE. Both helpers hand back `(.., entries, limit)`, and the four calls bind them in that order
    and unlock `entries` with an explicit drop instead of a block. On the normal paths everything is as in
    the patch. But the limit is declared after `entries`, so a panic between the two (a method of the key in
    `get_or_insert_none`) drops the limit first, while `entries` is locked. Unlike m8, the limit isn't part
    of the value of a block, so it still gets dropped if unlocking panics.
    Breaks (2) on the path 'a method of the key panics', all eight calls."""
    t = sync_helper_by_value(t, "(entries, limit)")
    t = replace(t, "        let mutex = {\n" + k.SYNC_BLOCK_LOAD + "        };\n", """        let (mut entries, limit) = Self::_lock_entries_for_key_sync(&this, &key, limit)?;
        let mutex = Self::_load_or_insert_mutex_for_key(&mut entries, &key);
        // Unlock `entries` before we do anything else
        std::mem::drop(entries);
""")
    t = replace(t, "        let guard = {\n" + k.SYNC_BLOCK_TRY + "        };\n", """        let (mut entries, limit) = Self::_lock_entries_for_key_sync(&this, &key, limit)?;
        let guard = Self::_try_lock_mutex_for_key(&mut entries, &key);
        // Unlock `entries` before we do anything else
        std::mem::drop(entries);
""")

    def edit_async_helper(body):
        body = replace(body, """            K,
            AsyncLimit<K, V, C, S, E, F, OnEvictFn>,
            EntriesGuard<'s, K, V, C>,
        ),
""", """            K,
            EntriesGuard<'s, K, V, C>,
            AsyncLimit<K, V, C, S, E, F, OnEvictFn>,
        ),
""")
        body = replace(body, "        Ok((key, limit, entries))\n", "        Ok((key, entries, limit))\n")
        return body
    t = in_function(t, k.ASYNC_HELPER, edit_async_helper)
    t = replace(t, k.ASYNC_LOCK_HEAD, """        let (key, mut entries, limit) =
            Self::_lock_entries_for_key_async(&this, key, limit).await?;
        let mutex = Self::_load_or_insert_mutex_for_key(&mut entries, &key);
        // Unlock `entries` before we do anything else
        std::mem::drop(entries);
""")
    t = replace(t, k.TRY_LOCK_ASYNC_HEAD, """        let (key, mut entries, limit) =
            Self::_lock_entries_for_key_async(&this, key, limit).await?;
        let guard = Self::_try_lock_mutex_for_key(&mut entries, &key);
        // Unlock `entries` before we do anything else
        std::mem::drop(entries);
""")
    return t


def n02s(t):
    """PLAUSIBLE. Like n02, but only in the sync calls (the futures of `async_lock` and `async_lock_owned` are
    not `Send` anymore with n02, and the crate's unit tests don't compile): `_lock_entries_for_key_sync`
    takes the limit by value and hands back `(entries, limit)`, and `blocking_lock` and `try_lock` bind them
    in that order and unlock `entries` with an explicit drop instead of a block. The limit is declared after
    `entries`, so a panic between the two (a method of the key in `get_or_insert_none`) drops the limit
    first, while `entries` is locked. The limit isn't part of the value of a block, so it still gets dropped
    if unlocking panics.
    Breaks (2) on the path 'a method of the key panics': blocking_lock, blocking_lock_owned, try_lock,
    try_lock_owned."""
    t = sync_helper_by_value(t, "(entries, limit)")
    t = replace(t, "        let mutex = {\n" + k.SYNC_BLOCK_LOAD + "        };\n", """        let (mut entries, limit) = Self::_lock_entries_for_key_sync(&this, &key, limit)?;
        let mutex = Self::_load_or_insert_mutex_for_key(&mut entries, &key);
        // Unlock `entries` before we do anything else
        std::mem::drop(entries);
""")
    t = replace(t, "        let guard = {\n" + k.SYNC_BLOCK_TRY + "        };\n", """        let (mut entries, limit) = Self::_lock_entries_for_key_sync(&this, &key, limit)?;
        let guard = Self::_try_lock_mutex_for_key(&mut entries, &key);
        // Unlock `entries` before we do anything else
        std::mem::drop(entries);
""")
    return t


def n03(t):
    """PLAUSIBLE. `try_lock` and `try_lock_async` return early, from inside the block that holds `entries`,
    when somebody else holds the key, and drop the limit explicitly before that `return` (a copy of the
    explicit drop of the other paths, in a place where `entries` is still locked).
    Breaks (2), only when the call returns `None`: try_lock, try_lock_owned, try_lock_async,
    try_lock_owned_async."""
    early = """            match Self::_try_lock_mutex_for_key(&mut entries, &key) {
                Some(guard) => Some(guard),
                None => {
                    // Somebody else holds the entry and we're done. Dropping `on_evict` is user code.
                    std::mem::drop(limit);
                    return Ok(None);
                }
            }
"""
    t = replace(t, k.SYNC_BLOCK_TRY, k.SYNC_BLOCK_TRY.split("\n", 1)[0] + "\n" + early)
    t = replace(t, k.ASYNC_BLOCK_TRY, k.ASYNC_BLOCK_TRY.split("\n", 1)[0] + "\n" + early)
    return t


def n04(t):
    """PLAUSIBLE. A fast path in `blocking_lock` and `async_lock` for a key that has an entry: they try to
    lock the entry through the [EntryHandle] first and return the guard right away if that works, without
    the explicit drop of the limit. The limit then goes out of scope after the Guard has become the return
    value, and if a destructor in the closure panics, the Guard is lost and the key stays locked. (Variant
    m10 does this where the patch has the lock already; this is a path that the patch doesn't have.)
    Breaks (3) as m10 does, only for a key that has an entry which nobody holds: blocking_lock,
    blocking_lock_owned, async_lock, async_lock_owned.
    The crate's own unit tests notice this variant too: with the fast path, `blocking_lock` doesn't panic
    anymore in an async context when nobody holds the entry, and four unit tests expect that panic (two for
    each kind of map). The four `in_an_async_context` tests of
    repro/on_evict_closure_dropped_in_more_combinations.rs fail for the same reason."""
    new = k.HANDLE + """                // Fast path: if nobody holds the entry, we don't have to wait for it
                let handle = match handle.try_lock() {
                    Ok(guard) => return Ok(guard),
                    Err(handle) => handle,
                };
                // Dropping `on_evict` is user code. We do it here, where `entries` isn't locked and the [EntryHandle]
                // cleans up if it panics, and before we wait for the entry, which something that it owns may have locked.
""" + k.DROP
    return replace(t, EXISTING_HEAD, new, 2)


def n05(t):
    """PLAUSIBLE (somebody who wants full control over when the limit gets dropped). `blocking_lock` and
    `try_lock` put the limit into a `ManuallyDrop` and drop it where the patch drops it. On every path that
    leaves the function earlier (`on_evict` returns an error or panics, a method of the key panics, locking
    `entries` panics, on a poisoned map or in one of the checks that run then, unlocking `entries` panics)
    the limit is never dropped.
    Breaks (1) on these paths, in blocking_lock, blocking_lock_owned, try_lock, try_lock_owned."""
    for markers, head in [(k.BLOCKING_LOCK, "        let mutex = {\n"), (k.TRY_LOCK, "        let guard = {\n")]:
        def edit(body, head=head):
            body = replace(body, "        mut limit: SyncLimit<K, V, C, S, E, OnEvictFn>,\n", "        limit: SyncLimit<K, V, C, S, E, OnEvictFn>,\n")
            body = replace(body, head, "        let mut limit = std::mem::ManuallyDrop::new(limit);\n" + head)
            n = body.count("std::mem::drop(limit);")
            if n not in (1, 2):
                sys.exit(f"expected 1 or 2 occurrence(s), found {n}: 'std::mem::drop(limit);'")
            body = body.replace("std::mem::drop(limit);", "std::mem::drop(std::mem::ManuallyDrop::into_inner(limit));")
            return body
        t = in_function(t, markers, edit)
    return t


# ---------------------------------------------------------------------------------------------------------
# Artificial variants: is this path tested at all?
# ---------------------------------------------------------------------------------------------------------

def a01(t):
    """ARTIFICIAL. Only when the call has called `on_evict` at least once (and it returned `Ok`): the limit
    is dropped right after the block that holds `entries`, before the EntryHandle or the Guard exists.
    Breaks (3) on the path 'on_evict got called', all eight calls."""
    t = count_on_evict_calls(t)
    return before_handle_if(t, "num_calls > 0")


def a02(t):
    """ARTIFICIAL. Only when the call has called `on_evict` at least once: `blocking_lock` and `async_lock`
    keep the limit until they have waited for the entry.
    Breaks (4) on the path 'on_evict got called': blocking_lock, blocking_lock_owned, async_lock,
    async_lock_owned."""
    t = count_on_evict_calls(t)
    return keep_until_waited_if(t, "num_calls > 0")


def a03(t):
    """ARTIFICIAL, a control that should be noticed. Only when the call has called `on_evict` at least once
    (and it returned `Ok`): the limit is dropped inside the block that holds `entries`.
    Breaks (2) on the path 'on_evict got called', all eight calls."""
    t = under_mutex_if(t, "num_calls >= 1")
    return count_on_evict_calls(t, sync_arg="limit.as_mut().unwrap()")


def a03b(t):
    """ARTIFICIAL. Only when the call has called `on_evict` at least twice (and it returned `Ok` both times):
    the limit is dropped inside the block that holds `entries`.
    Breaks (2) on the path 'on_evict got called twice in one call', all eight calls."""
    t = under_mutex_if(t, "num_calls >= 2")
    return count_on_evict_calls(t, sync_arg="limit.as_mut().unwrap()")


def a04(t):
    """ARTIFICIAL. Only for a LockableLruCache, all eight calls: the limit is dropped right after the block
    that holds `entries`, before the EntryHandle or the Guard exists (variant m2, only for the LRU cache).
    Breaks (3) for LockableLruCache."""
    return before_handle_if(t, k.IS_LRU)


def a05(t):
    """ARTIFICIAL. Only for a LockableLruCache: `blocking_lock` and `async_lock` keep the limit until they
    have waited for the entry (variant m3, only for the LRU cache).
    Breaks (4) for LockableLruCache."""
    return keep_until_waited_if(t, k.IS_LRU)


def a06(t):
    """ARTIFICIAL. Only for a LockableLruCache and only for a key that has an entry already, all eight
    calls: the limit is dropped inside the block that holds `entries` (variant m12, but not for a new key).
    Breaks (2) for LockableLruCache, key with an entry."""
    return under_mutex_if(t, f"{k.IS_LRU} && entries.peek(&key).is_some()")


def a08(t):
    """ARTIFICIAL. Only when `on_evict` returns an error in its second or a later call within one locking
    call, all eight calls: the limit is dropped while `entries` is locked (variant m14, but not for the
    first call of `on_evict`).
    Breaks (2) on the path 'on_evict returns an error', from the second call on."""
    t = count_on_evict_calls(t)
    t = replace(t, "            let mut entries = Self::_lock_entries_for_key_sync(&this, &key, &mut limit, &mut num_calls)?;\n",
                """            let mut entries = match Self::_lock_entries_for_key_sync(&this, &key, &mut limit, &mut num_calls) {
                Ok(entries) => entries,
                Err(err) => {
                    if num_calls >= 2 {
                        let _entries = this.borrow()._entries();
                        std::mem::drop(limit);
                    }
                    return Err(err);
                }
            };
""", 2)

    def edit(body):
        return replace(body, "                    evicting.await?;\n", """                    if let Err(err) = evicting.await {
                        if num_calls >= 2 {
                            let _entries = this.borrow()._entries();
                            std::mem::drop(limit);
                        }
                        return Err(err);
                    }
""")
    return in_function(t, k.ASYNC_HELPER, edit)


RECORDS_PENDING = '''
/// (Variant) Polls a future and tells with its output whether the future was pending at least once.
struct RecordsPending<Fut> {
    future: Pin<Box<Fut>>,
    was_pending: bool,
}

impl<Fut: Future> Future for RecordsPending<Fut> {
    type Output = (Fut::Output, bool);

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        match self.future.as_mut().poll(cx) {
            Poll::Ready(output) => Poll::Ready((output, self.was_pending)),
            Poll::Pending => {
                self.was_pending = true;
                Poll::Pending
            }
        }
    }
}
'''

TYPES_ANCHOR = "enum LoadOrInsertMutexResult<V> {\n"


def a09(t):
    """ARTIFICIAL. Only in the four async calls, and only when a future of `on_evict` was pending at least
    once and then completed with `Ok`: the limit is dropped inside the block that holds `entries`.
    Breaks (2) on the path 'the future of on_evict was pending once'."""
    t = under_mutex_if(t, "num_calls >= 1", sync=False)

    def edit_async_helper(body):
        body = replace(body, """            AsyncLimit<K, V, C, S, E, F, OnEvictFn>,
            EntriesGuard<'s, K, V, C>,
        ),
""", """            AsyncLimit<K, V, C, S, E, F, OnEvictFn>,
            EntriesGuard<'s, K, V, C>,
            usize,
        ),
""")
        body = replace(body, "        let max_entries = match &limit {\n", "        let mut num_calls = 0usize;\n        let max_entries = match &limit {\n")
        body = replace(body, "                    evicting.await?;\n", """                    let (result, was_pending) = RecordsPending {
                        future: Box::pin(evicting),
                        was_pending: false,
                    }
                    .await;
                    result?;
                    if was_pending {
                        num_calls += 1;
                    }
""")
        body = replace(body, "        Ok((key, limit, entries))\n", "        Ok((key, limit, entries, num_calls))\n")
        return body
    t = in_function(t, k.ASYNC_HELPER, edit_async_helper)
    t = replace(t, ASYNC_CALL, "        let (key, limit, entries, num_calls) =\n            Self::_lock_entries_for_key_async(&this, key, limit).await?;\n", 2)
    t = replace(t, TYPES_ANCHOR, RECORDS_PENDING.lstrip("\n") + "\n" + TYPES_ANCHOR)
    return t


ON_DROP_OF = '''
/// (Variant) Owns a value. If this gets dropped without [Self::defuse], `on_drop` gets the value.
struct OnDropOf<T, G: FnOnce(T)> {
    value: Option<T>,
    on_drop: Option<G>,
}

impl<T, G: FnOnce(T)> OnDropOf<T, G> {
    fn defuse(mut self) -> T {
        self.on_drop = None;
        self.value.take().expect("The value is there until this gets dropped")
    }
}

impl<T, G: FnOnce(T)> Drop for OnDropOf<T, G> {
    fn drop(&mut self) {
        if let (Some(value), Some(on_drop)) = (self.value.take(), self.on_drop.take()) {
            on_drop(value);
        }
    }
}
'''


def a10(t):
    """ARTIFICIAL. Only in the four async calls, and only in the second or a later call of `on_evict`
    within one locking call: if the future of the locking call gets dropped while it waits for the future of
    `on_evict` (or if that future panics), the limit is dropped while `entries` is locked.
    Breaks (2) on the path 'the future of the call gets dropped inside on_evict', from the second call on."""
    def edit_async_helper(body):
        body = replace(body, "        let max_entries = match &limit {\n", "        let mut num_calls = 0usize;\n        let max_entries = match &limit {\n")
        body = replace(body, "                    evicting.await?;\n", """                    num_calls += 1;
                    if num_calls >= 2 {
                        let armed = OnDropOf {
                            value: Some(limit),
                            on_drop: Some(|limit| {
                                let _entries = this.borrow().entries.lock();
                                std::mem::drop(limit);
                            }),
                        };
                        let result = evicting.await;
                        limit = armed.defuse();
                        result?;
                    } else {
                        evicting.await?;
                    }
""")
        return body
    t = in_function(t, k.ASYNC_HELPER, edit_async_helper)
    t = replace(t, TYPES_ANCHOR, ON_DROP_OF.lstrip("\n") + "\n" + TYPES_ANCHOR)
    return t


SCAN_CALL = """                        let locked = Self::_lock_up_to_n_first_unlocked_entries(
                            this,
                            &mut entries,
                            num_overlimit_entries,
                            existing_entry,
                        );
"""


def a11(t):
    """ARTIFICIAL, a control that should be noticed. Only when a panic comes out of the scan for entries to
    evict (`_lock_up_to_n_first_unlocked_entries`, which calls `K::clone`, `K::hash` and `K::eq`), all eight
    calls: the limit is dropped right there, while `entries` is locked.
    Breaks (2) on the path 'a method of the key panics', only for the calls of the key inside the scan."""
    caught = """                        let scanned = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            Self::_lock_up_to_n_first_unlocked_entries(
                                this,
                                &mut entries,
                                num_overlimit_entries,
                                existing_entry,
                            )
                        }));
                        let locked = match scanned {
                            Ok(locked) => locked,
                            Err(panic) => {
                                DROP_THE_LIMIT
                                std::panic::resume_unwind(panic)
                            }
                        };
"""
    t = in_function(t, k.SYNC_HELPER, lambda body: replace(
        body, SCAN_CALL, caught.replace("DROP_THE_LIMIT", f"std::mem::drop(std::mem::replace(limit, {NO_SYNC_LIMIT}));")))
    t = in_function(t, k.ASYNC_HELPER, lambda body: replace(
        body, SCAN_CALL, caught.replace("DROP_THE_LIMIT", "std::mem::drop(limit);")))
    return t


UNLOCK_IN_LOOP = """                        std::mem::drop(entries);
                        locked
"""


def a12(t):
    """ARTIFICIAL. Only when unlocking `entries` panics inside the eviction loop, right before `on_evict`
    gets called (the other place where a call unlocks `entries` while it has the limit), all eight calls: the
    limit is never dropped.
    Breaks (1) on the path 'unlocking `entries` panics', in the loop."""
    caught = """                        if let Err(panic) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            std::mem::drop(entries)
                        })) {
                            LOSE_THE_LIMIT
                            std::panic::resume_unwind(panic);
                        }
                        locked
"""
    t = in_function(t, k.SYNC_HELPER, lambda body: replace(
        body, UNLOCK_IN_LOOP, caught.replace("LOSE_THE_LIMIT", f"std::mem::forget(std::mem::replace(limit, {NO_SYNC_LIMIT}));")))
    t = in_function(t, k.ASYNC_HELPER, lambda body: replace(
        body, UNLOCK_IN_LOOP, caught.replace("LOSE_THE_LIMIT", "std::mem::forget(limit);")))
    return t


def a13(t):
    """ARTIFICIAL. Only on a map whose `entries` is poisoned when the call starts, all eight calls: the limit
    is dropped while `entries` is locked, and then the call panics as in the patch.
    Breaks (2) on the path 'locking `entries` panics because the map is poisoned'."""
    early = """        if this.borrow().entries.is_poisoned() {
            {
                let _entries = this.borrow().entries.lock();
                std::mem::drop(limit);
            }
            std::mem::drop(this.borrow()._entries());
            unreachable!("Locking `entries` panics on a poisoned map");
        }
"""
    for markers, head in [(k.BLOCKING_LOCK, "        let mutex = {\n"), (k.TRY_LOCK, "        let guard = {\n")]:
        t = in_function(t, markers, lambda body, head=head: replace(body, head, early + head))
    t = replace(t, ASYNC_CALL, early + ASYNC_CALL, 2)
    return t


def a14(t):
    """ARTIFICIAL, a control that should be noticed. Only in `async_lock_owned` (S is an Arc), not in the
    three other calls that can wait: it keeps the limit until it has waited for the entry (variant m6a for
    one call).
    Breaks (4) in async_lock_owned."""
    new = k.HANDLE + f"""                let limit = if {k.IS_OWNED} {{
                    Some(limit)
                }} else {{
                    std::mem::drop(limit);
                    None
                }};
"""
    def edit(body):
        body = replace(body, EXISTING_HEAD, new)
        body = replace(body, k.EXISTING_ASYNC_TAIL, """                let guard = handle.mutex().lock_owned().await;
                let guard = handle.into_guard(guard);
                std::mem::drop(limit);
                Ok(guard)
""")
        return body
    return in_function(t, k.ASYNC_LOCK, edit)


NOTHING_TO_EVICT = "                        if locked.is_empty() {\n"


def nothing_to_evict(t, async_lock):
    t = under_mutex_if(t, "num_calls >= 1000", async_lock=async_lock)
    t = count_on_evict_calls(t, sync_arg="limit.as_mut().unwrap()")
    t = in_function(t, k.SYNC_HELPER, lambda body: replace(
        body, NOTHING_TO_EVICT, NOTHING_TO_EVICT + "                            *num_calls = 1000;\n"))
    t = in_function(t, k.ASYNC_HELPER, lambda body: replace(
        body, NOTHING_TO_EVICT, NOTHING_TO_EVICT + "                            num_calls = 1000;\n"))
    return t


def a15(t):
    """ARTIFICIAL. Only when the map, with an entry for the key of the call, is over the limit of the call and
    the scan finds nothing to evict (no other entry is unlocked and has a value, the branch
    `if locked.is_empty() { break entries; }`), all eight calls: the limit is dropped inside the block that
    holds `entries`. (The variant marks this case with the value 1000 in its count of the calls of
    `on_evict`. So it does the same in a locking call that has called `on_evict` 1000 times or more.)
    Breaks (2) on the path 'over the limit, nothing to evict'."""
    return nothing_to_evict(t, async_lock=True)


def a15s(t):
    """ARTIFICIAL. Like a15, but not in `async_lock` and `async_lock_owned`: only when the map, with an entry
    for the key of the call, is over the limit of the call and the scan finds nothing to evict, in
    blocking_lock, blocking_lock_owned, try_lock, try_lock_owned, try_lock_async, try_lock_owned_async, the
    limit is dropped inside the block that holds `entries`. (As a15 does, the variant marks this case with
    the value 1000 in its count of the calls of `on_evict`. So it does the same in one of these six calls
    that has called `on_evict` 1000 times or more.)
    Breaks (2) on the path 'over the limit, nothing to evict', six of the eight calls."""
    return nothing_to_evict(t, async_lock=False)


def n07(t):
    """PLAUSIBLE. `_lock_entries_for_key_async` hands back `(key, entries, limit)` instead of
    `(key, limit, entries)`. `async_lock` has the block of the patch and is right with either order. But
    `try_lock_async` has no `.await` after the lookup, so its future stays `Send` without the block, and here
    it unlocks `entries` with an explicit drop after the lookup. The limit is declared after `entries` there,
    so if a method of the key panics in the lookup, the limit gets dropped first, while `entries` is locked.
    Breaks (2) on the path 'a method of the key panics', only in try_lock_async and try_lock_owned_async.
    (With the limit and `entries` in one tuple that gets taken apart after the lookup, the borrow checker
    turns it down, error E0505.)"""
    def edit_async_helper(body):
        body = replace(body, """            K,
            AsyncLimit<K, V, C, S, E, F, OnEvictFn>,
            EntriesGuard<'s, K, V, C>,
        ),
""", """            K,
            EntriesGuard<'s, K, V, C>,
            AsyncLimit<K, V, C, S, E, F, OnEvictFn>,
        ),
""")
        body = replace(body, "        Ok((key, limit, entries))\n", "        Ok((key, entries, limit))\n")
        return body
    t = in_function(t, k.ASYNC_HELPER, edit_async_helper)
    t = in_function(t, k.ASYNC_LOCK, lambda body: replace(
        body, ASYNC_CALL, "        let (key, entries, limit) = Self::_lock_entries_for_key_async(&this, key, limit).await?;\n"))
    return replace(t, k.TRY_LOCK_ASYNC_HEAD, """        let (key, mut entries, limit) =
            Self::_lock_entries_for_key_async(&this, key, limit).await?;
        let guard = Self::_try_lock_mutex_for_key(&mut entries, &key);
        // Unlock `entries` before we do anything else
        std::mem::drop(entries);
""")


ON_EVICT_CALL = """                    let evicting = match &mut limit {
                        AsyncLimit::SoftLimit { on_evict, .. } => on_evict(locked),
                        AsyncLimit::NoLimit { .. } => {
                            unreachable!("We only get here with a soft limit")
                        }
                    };
                    evicting.await?;
"""

LEAKS_WHEN_DROPPED = '''
/// (Variant) Holds a value while a future waits. If the future gets dropped in that time (and no panic is
/// unwinding), the value is leaked.
struct LeaksWhenTheFutureGetsDropped<T>(Option<T>);

impl<T> Drop for LeaksWhenTheFutureGetsDropped<T> {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            std::mem::forget(self.0.take());
        }
    }
}
'''


def n08(t):
    """PLAUSIBLE. `let _ = limit;` instead of `std::mem::drop(limit);` in all six places. That looks like a
    drop and isn't one: the pattern `_` doesn't move the value, so the limit lives until the function returns
    or unwinds. blocking_lock and async_lock then keep it while they wait for the entry (breaks (4)), and on
    every path the limit gets dropped after the Guard has become the return value. In behaviour this is the
    known variants m3 and m10 together, and one thing more, which n04 does on its fast path: for a key that
    has an entry, in blocking_lock and async_lock, the Guard is the return value already when the limit gets
    dropped. The same tests fail as with m3, m10 and n04 together, apart from the four tests that fail with
    n04 because its fast path keeps `blocking_lock` from panicking in an async context: n08 has no fast path
    and passes them. It is here because it is an easy mistake to make."""
    return replace(t, "std::mem::drop(limit);", "let _ = limit;", count=6)


def a16(t):
    """ARTIFICIAL. Only in the four async calls, and only when the future of the call gets dropped while the
    future of `on_evict` is pending: the limit is leaked, the closure and what it owns never get dropped.
    Breaks (1) on the path 'the future of an async call gets dropped at an await point'. A control: the four
    tests other_paths::*::future_gets_dropped_inside_on_evict failed on no other variant."""
    t = replace(t, TYPES_ANCHOR, LEAKS_WHEN_DROPPED.lstrip("\n") + "\n" + TYPES_ANCHOR)
    return in_function(t, k.ASYNC_HELPER, lambda body: replace(body, "                    evicting.await?;\n", """                    // VARIANT a16: the limit is leaked if this future gets dropped while it waits here
                    let mut held = LeaksWhenTheFutureGetsDropped(Some(limit));
                    let evicted = evicting.await;
                    limit = held.0.take().expect("The limit is still there");
                    evicted?;
"""))


def a17(t):
    """ARTIFICIAL. Only in the four async calls, and only when the closure `on_evict` panics (not its future):
    the call catches the panic, locks `entries`, drops the limit while it holds that lock, and resumes the
    panic. Breaks (2) on the path 'on_evict panics' for the async calls (the known variant m16 does this for
    blocking_lock and try_lock, but the handler here locks with `_entries()` like m15, which panics on a
    poisoned map). A control: the four tests other_paths::*::on_evict_panics of the async calls
    failed on no other variant. (The unit tests of the patch don't compile with it: the compiler takes the
    result of `catch_unwind`, which can hold a caught panic, for a part of the futures of the async calls,
    and a caught panic isn't `UnwindSafe`. That says nothing about the drop of the limit.)"""
    return in_function(t, k.ASYNC_HELPER, lambda body: replace(body, ON_EVICT_CALL, """                    let evicting = match &mut limit {
                        AsyncLimit::SoftLimit { on_evict, .. } => {
                            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| on_evict(locked)))
                        }
                        AsyncLimit::NoLimit { .. } => {
                            unreachable!("We only get here with a soft limit")
                        }
                    };
                    let evicting = match evicting {
                        Ok(evicting) => evicting,
                        Err(payload) => {
                            // VARIANT a17: `on_evict` panicked. Drop the limit while `entries` is locked.
                            let entries = this.borrow()._entries();
                            std::mem::drop(limit);
                            std::mem::drop(entries);
                            std::panic::resume_unwind(payload);
                        }
                    };
                    evicting.await?;
"""))


def a18(t):
    """ARTIFICIAL. Only in the four async calls, and only when the future that `on_evict` returned panics:
    the call catches the panic, locks `entries`, drops the limit while it holds that lock, and resumes the
    panic. Breaks (2) on the path 'the future of on_evict panics'. A control: the four tests
    other_paths::*::future_of_on_evict_panics failed on no other variant. (Like m15, its handler locks with
    `_entries()`, which panics on a poisoned map: when a method of the key panics under the mutex inside the
    future of `on_evict`, the call comes out with the panic about the poisoned mutex and not with the one of
    the key. key_panics::async_lock, key_panics::try_lock_async and the same two tests of
    key_panics_lru_cache fail for that reason.)"""
    return in_function(t, k.ASYNC_HELPER, lambda body: replace(body, "                    evicting.await?;\n", """                    let evicted =
                        futures::FutureExt::catch_unwind(std::panic::AssertUnwindSafe(evicting)).await;
                    let evicted = match evicted {
                        Ok(evicted) => evicted,
                        Err(payload) => {
                            // VARIANT a18: the future of `on_evict` panicked. Drop the limit while `entries`
                            // is locked.
                            let entries = this.borrow()._entries();
                            std::mem::drop(limit);
                            std::mem::drop(entries);
                            std::panic::resume_unwind(payload);
                        }
                    };
                    evicted?;
"""))


def n09(t):
    """ARTIFICIAL (it shows what a hang inside the unwinding does to the test run; a maintainer who wants the
    [Guard] to exist as early as invariant 2C asks for could write it). `try_lock` makes the [Guard] while
    `entries` is still locked (it clones `this`, which the borrow checker asks for), drops the limit right
    behind it as the patch does, and unlocks `entries` after that. Breaks (2) in try_lock and try_lock_owned.
    If a destructor in the closure panics, the unwinding drops the [Guard] while `entries` is locked, and
    dropping a [Guard] locks `entries`: the thread waits for itself forever."""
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
""", """        let mut entries = Self::_lock_entries_for_key_sync(&this, &key, &mut limit)?;
        let guard = Self::_try_lock_mutex_for_key(&mut entries, &key);
        // VARIANT n09: the [Guard] is made and the limit is dropped while `entries` is still locked
        let guard = guard.map(|(mutex, guard)| Self::_make_guard(this.clone(), key, mutex, guard));
        std::mem::drop(limit);
        std::mem::drop(entries);
        Ok(guard)
"""))


VARIANTS = {f.__name__: f for f in [n01, n02, n02s, n03, n04, n05, n07, a01, a02, a03, a03b, a04, a05, a06, a08, a09, a10, a11, a12, a13, a14, a15, a15s, n08, a16, a17, a18, n09]}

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
