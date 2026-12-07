#!/usr/bin/env python3
"""Generates compile probes for the auto traits of the futures of the async locking functions.
Usage: gen.py <outdir>   (writes tests/probe_*.rs files into <outdir>)"""
import sys, os, itertools

out = sys.argv[1]
os.makedirs(out, exist_ok=True)

PRELUDE = r'''
#![allow(unused, clippy::all)]
use lockable::{AsyncLimit, SyncLimit, Guard, Lockable, LockPool, LockableHashMap, LockableLruCache};
use std::cell::Cell;
use std::future::Future;
use std::hash::{Hash, Hasher};
use std::num::NonZeroUsize;
use std::panic::{RefUnwindSafe, UnwindSafe};
use std::pin::Pin;
use std::rc::Rc;
use std::sync::Arc;

fn assert_send<T: Send>(_: T) {}
fn assert_sync<T: Sync>(_: T) {}
fn assert_unwind_safe<T: UnwindSafe>(_: T) {}
fn assert_ref_unwind_safe<T: RefUnwindSafe>(_: T) {}
fn assert_unpin<T: Unpin>(_: T) {}
fn assert_static<T: 'static>(_: T) {}
fn assert_any<T>(_: T) {}

fn max_entries() -> NonZeroUsize { NonZeroUsize::new(2).unwrap() }

trait Make { fn make() -> Self; }
impl Make for i64 { fn make() -> Self { 1 } }
impl Make for String { fn make() -> Self { String::new() } }

/// Send + Sync + UnwindSafe
type KSync = i64;

/// Send but not Sync
#[derive(Clone)]
struct KSendNotSync(Cell<i64>);
impl PartialEq for KSendNotSync { fn eq(&self, o: &Self) -> bool { self.0.get() == o.0.get() } }
impl Eq for KSendNotSync {}
impl Hash for KSendNotSync { fn hash<H: Hasher>(&self, h: &mut H) { self.0.get().hash(h) } }
impl Make for KSendNotSync { fn make() -> Self { KSendNotSync(Cell::new(1)) } }

/// Not Send (and not Sync)
#[derive(Clone, PartialEq, Eq, Hash)]
struct KNotSend(Rc<i64>);
impl Make for KNotSend { fn make() -> Self { KNotSend(Rc::new(1)) } }

/// Sync but not Send: a guard-like thing
struct SyncNotSend(std::marker::PhantomData<std::sync::MutexGuard<'static, i64>>);

type VSync = String;
type VSendNotSync = Cell<i32>;
type VNotSend = Rc<i32>;
'''

probes = {}
def add(name, body):
    assert name not in probes, name
    probes[name] = PRELUDE + "\n" + body + "\n"

MAPS = {
    "hm": "LockableHashMap",
    "lru": "LockableLruCache",
}
# (call id, owned?, expression template) ; {map} is a variable `map`
CALLS = [
    ("async_lock", False, "map.async_lock(key, {limit})"),
    ("try_lock_async", False, "map.try_lock_async(key, {limit})"),
    ("async_lock_owned", True, "map.async_lock_owned(key, {limit})"),
    ("try_lock_owned_async", True, "map.try_lock_owned_async(key, {limit})"),
]

# limit variants: (id, setup code, limit expr)
SOFT = "AsyncLimit::SoftLimit {{ max_entries: max_entries(), on_evict: {closure} }}"
LIMITS = [
    ("nolimit", "", "AsyncLimit::no_limit()"),
    ("c0_plain", "", SOFT.format(closure="|_evicted| async { Ok::<(), ()>(()) }")),
    ("c1_removes", "", SOFT.format(closure="|evicted| async move { for mut e in evicted { e.remove(); } Ok::<(), ()>(()) }")),
    ("c2_owns_send_not_sync", "let c = Cell::new(0);",
        SOFT.format(closure="move |_evicted| { c.set(c.get() + 1); async { Ok::<(), ()>(()) } }")),
    ("c3_owns_not_send", "let rc = Rc::new(0);",
        SOFT.format(closure="move |_evicted| { let _rc = &rc; async { Ok::<(), ()>(()) } }")),
    ("c4_borrows_not_sync", "let c = Cell::new(0);",
        SOFT.format(closure="|_evicted| { c.set(c.get() + 1); async { Ok::<(), ()>(()) } }")),
    ("c5_future_not_send", "",
        SOFT.format(closure="|_evicted| async { let rc = Rc::new(0); std::future::ready(()).await; drop(rc); Ok::<(), ()>(()) }")),
    ("c6_future_send_not_sync", "",
        SOFT.format(closure="|_evicted| async { let c = Cell::new(0); std::future::ready(()).await; c.set(1); Ok::<(), ()>(()) }")),
    ("c7_future_holds_guards", "",
        SOFT.format(closure="|evicted| async move { std::future::ready(()).await; drop(evicted); Ok::<(), ()>(()) }")),
    ("c8_borrows_mut", "let mut count = 0usize;",
        SOFT.format(closure="|_evicted| { count += 1; async { Ok::<(), ()>(()) } }")),
    ("c9_owns_sync_not_send", "let g = SyncNotSend(std::marker::PhantomData);",
        SOFT.format(closure="move |_evicted| { let _g = &g; async { Ok::<(), ()>(()) } }")),
    ("c10_future_owns_sync_not_send", "",
        SOFT.format(closure="|_evicted| async { let g = SyncNotSend(std::marker::PhantomData); std::future::ready(()).await; drop(g); Ok::<(), ()>(()) }")),
]
TRAITS = ["send", "sync", "unwind_safe", "ref_unwind_safe", "unpin", "any"]

def body(mapty, k, v, owned, call, setup, limit, check):
    mk = f"Arc::new({mapty}::<{k}, {v}>::new())" if owned else f"{mapty}::<{k}, {v}>::new()"
    return f'''
fn probe() {{
    let map = {mk};
    let key = <{k} as Make>::make();
    {setup}
    let fut = {call.format(limit=limit)};
    {check}
}}
'''

# Group A: concrete types, every call x limit x trait
for (mid, mapty) in MAPS.items():
    for (cid, owned, call) in CALLS:
        for (lid, setup, limit) in LIMITS:
            for t in TRAITS:
                add(f"a_{mid}_{cid}_{lid}_{t}", body(mapty, "KSync", "VSync", owned, call, setup, limit, f"assert_{t}(fut);"))

# LockPool: only async_lock
for t in TRAITS:
    add(f"a_pool_async_lock_{t}", f'''
fn probe() {{
    let pool = LockPool::<KSync>::new();
    let fut = pool.async_lock(1);
    assert_{t}(fut);
}}
''')
for (kid, k) in [("ksync", "KSync"), ("ksendnotsync", "KSendNotSync"), ("knotsend", "KNotSend")]:
    for t in ["send", "sync", "any"]:
        add(f"b_pool_async_lock_{kid}_{t}", f'''
fn probe() {{
    let pool = LockPool::<{k}>::new();
    let fut = pool.async_lock(<{k} as Make>::make());
    assert_{t}(fut);
}}
''')

# Group B: key and value types
KEYS = [("ksync", "KSync"), ("ksendnotsync", "KSendNotSync"), ("knotsend", "KNotSend")]
VALS = [("vsync", "VSync"), ("vsendnotsync", "VSendNotSync"), ("vnotsend", "VNotSend")]
for (mid, mapty) in MAPS.items():
    for (cid, owned, call) in CALLS:
        for (kid, k) in KEYS:
            for (vid, v) in VALS:
                if kid == "ksync" and vid == "vsync":
                    continue
                for (lid, setup, limit) in [LIMITS[0], LIMITS[2], LIMITS[7]]:
                    for t in ["send", "sync", "any"]:
                        add(f"b_{mid}_{cid}_{kid}_{vid}_{lid}_{t}", body(mapty, k, v, owned, call, setup, limit, f"assert_{t}(fut);"))

# Group C: generic functions, which state the conditions exactly
GEN_HDR = '''
type OwnedGuardOf<M, K, V> = <M as Lockable<K, V>>::OwnedGuard;
'''
def generic(name, mapty, cid, owned, kbounds, vbounds, fnbounds, futbounds, check, soft=True):
    if owned:
        guard = f"<{mapty}<K, V> as Lockable<K, V>>::OwnedGuard"
        maparg = f"map: Arc<{mapty}<K, V>>"
        lt = ""
        callexpr = {"async_lock_owned": "map.async_lock_owned", "try_lock_owned_async": "map.try_lock_owned_async"}[cid]
    else:
        guard = f"<{mapty}<K, V> as Lockable<K, V>>::Guard<'a>"
        maparg = f"map: &'a {mapty}<K, V>"
        lt = "'a, "
        callexpr = {"async_lock": "map.async_lock", "try_lock_async": "map.try_lock_async"}[cid]
    kb = " + ".join(["Eq", "Hash", "Clone"] + kbounds + ([] if owned else ["'a"]))
    vb = " + ".join(vbounds + ([] if owned else ["'a"])) or "Sized"
    if soft:
        fb = " + ".join([f"FnMut(Vec<{guard}>) -> Fut"] + fnbounds)
        ub = " + ".join(["Future<Output = Result<(), E>>"] + futbounds)
        add(name, f'''
fn probe<{lt}K, V, OnEvict, Fut, E>({maparg}, key: K, on_evict: OnEvict)
where
    K: {kb},
    V: {vb},
    OnEvict: {fb},
    Fut: {ub},
    E: Send + Sync + 'static,
{{
    let fut = {callexpr}(key, AsyncLimit::SoftLimit {{ max_entries: max_entries(), on_evict }});
    {check}
}}
''')
    else:
        add(name, f'''
fn probe<{lt}K, V>({maparg}, key: K)
where
    K: {kb},
    V: {vb},
{{
    let fut = {callexpr}(key, AsyncLimit::no_limit());
    {check}
}}
''')

for (mid, mapty) in MAPS.items():
    for (cid, owned, call) in CALLS:
        st = ["'static"] if owned else []
        # Send
        base = dict(kbounds=["Send"] + st, vbounds=["Send"] + st, fnbounds=["Send"], futbounds=["Send"])
        generic(f"c_{mid}_{cid}_send_exact", mapty, cid, owned, check="assert_send(fut);", **base)
        generic(f"c_{mid}_{cid}_send_nolimit_exact", mapty, cid, owned, base["kbounds"], base["vbounds"], [], [], "assert_send(fut);", soft=False)
        for missing in ["kbounds", "vbounds", "fnbounds", "futbounds"]:
            b = {k: list(v) for k, v in base.items()}
            b[missing] = [x for x in b[missing] if x != "Send"]
            generic(f"c_{mid}_{cid}_send_without_{missing}", mapty, cid, owned, check="assert_send(fut);", **b)
        for missing in ["kbounds", "vbounds"]:
            b = {k: list(v) for k, v in base.items()}
            b[missing] = [x for x in b[missing] if x != "Send"]
            generic(f"c_{mid}_{cid}_send_nolimit_without_{missing}", mapty, cid, owned, b["kbounds"], b["vbounds"], [], [], "assert_send(fut);", soft=False)
        # Sync
        sbase = dict(kbounds=["Send", "Sync"] + st, vbounds=["Send", "Sync"] + st, fnbounds=["Send", "Sync"], futbounds=["Send", "Sync"])
        generic(f"c_{mid}_{cid}_sync_all_sync", mapty, cid, owned, check="assert_sync(fut);", **sbase)
        generic(f"c_{mid}_{cid}_sync_nolimit_all_sync", mapty, cid, owned, sbase["kbounds"], sbase["vbounds"], [], [], "assert_sync(fut);", soft=False)
        for missing in ["kbounds", "vbounds", "fnbounds", "futbounds"]:
            b = {k: list(v) for k, v in sbase.items()}
            b[missing] = [x for x in b[missing] if x != "Sync"]
            generic(f"c_{mid}_{cid}_sync_without_{missing}", mapty, cid, owned, check="assert_sync(fut);", **b)
        if owned:
            sb = {k: list(v) for k, v in base.items()}
            sb["fnbounds"] = sb["fnbounds"] + ["'static"]
            sb["futbounds"] = sb["futbounds"] + ["'static"]
            generic(f"c_{mid}_{cid}_spawn_exact", mapty, cid, owned,
                    check="let _ = tokio::spawn(async move { let _g = fut.await; });", **sb)
            generic(f"c_{mid}_{cid}_static_exact", mapty, cid, owned, check="assert_static(fut);", **sb)
            # is the future 'static without the closure being 'static? must fail
            generic(f"c_{mid}_{cid}_static_without_fn_static", mapty, cid, owned, check="assert_static(fut);", **base)

# Group D: contexts
for (mid, mapty) in MAPS.items():
    for (lid, setup, limit) in [LIMITS[0], LIMITS[1], LIMITS[2], LIMITS[3], LIMITS[7]]:
        # owned call in a spawned task
        for cid, call in [("async_lock_owned", "map.async_lock_owned(1, {limit})"), ("try_lock_owned_async", "map.try_lock_owned_async(1, {limit})")]:
            add(f"d_{mid}_{cid}_{lid}_spawn", f'''
fn probe() {{
    let map = Arc::new({mapty}::<KSync, VSync>::new());
    {setup}
    let _ = tokio::spawn(async move {{
        let guard = {call.format(limit=limit)}.await;
        tokio::task::yield_now().await;
        drop(guard);
    }});
}}
''')
            add(f"d_{mid}_{cid}_{lid}_boxed", f'''
fn probe() {{
    let map = Arc::new({mapty}::<KSync, VSync>::new());
    {setup}
    let fut = {call.format(limit=limit)};
    let _boxed: Pin<Box<dyn Future<Output = _> + Send>> = Box::pin(fut);
}}
''')
        # borrowed call inside a spawned task that owns the Arc
        for cid, call in [("async_lock", "map.async_lock(1, {limit})"), ("try_lock_async", "map.try_lock_async(1, {limit})")]:
            add(f"d_{mid}_{cid}_{lid}_spawn_borrowing_in_task", f'''
fn probe() {{
    let map = Arc::new({mapty}::<KSync, VSync>::new());
    let _ = tokio::spawn(async move {{
        {setup}
        let guard = {call.format(limit=limit)}.await;
        tokio::task::yield_now().await;
        drop(guard);
    }});
}}
''')
            add(f"d_{mid}_{cid}_{lid}_boxed_borrowing", f'''
fn probe() {{
    let map = {mapty}::<KSync, VSync>::new();
    {setup}
    let fut = {call.format(limit=limit)};
    let _boxed: Pin<Box<dyn Future<Output = _> + Send + '_>> = Box::pin(fut);
}}
''')
            # an async fn that takes the map by reference and is required to be Send by its caller
            add(f"d_{mid}_{cid}_{lid}_in_async_fn", f'''
async fn uses_the_map(map: &{mapty}<KSync, VSync>) {{
    {setup}
    let guard = {call.format(limit=limit)}.await;
    tokio::task::yield_now().await;
    drop(guard);
}}
fn probe() {{
    let map = Arc::new({mapty}::<KSync, VSync>::new());
    let _ = tokio::spawn(async move {{ uses_the_map(&map).await }});
}}
''')
    # dyn closure, fn item
    add(f"d_{mid}_async_lock_owned_boxed_dyn_closure_send", f'''
type G = <{mapty}<KSync, VSync> as Lockable<KSync, VSync>>::OwnedGuard;
type BoxFut = Pin<Box<dyn Future<Output = Result<(), ()>> + Send>>;
fn probe(on_evict: Box<dyn FnMut(Vec<G>) -> BoxFut + Send>) {{
    let map = Arc::new({mapty}::<KSync, VSync>::new());
    let fut = map.async_lock_owned(1, AsyncLimit::SoftLimit {{ max_entries: max_entries(), on_evict }});
    let _ = tokio::spawn(async move {{ let _g = fut.await; }});
}}
''')
    add(f"d_{mid}_async_lock_owned_boxed_dyn_closure_not_send", f'''
type G = <{mapty}<KSync, VSync> as Lockable<KSync, VSync>>::OwnedGuard;
type BoxFut = Pin<Box<dyn Future<Output = Result<(), ()>> + Send>>;
fn probe(on_evict: Box<dyn FnMut(Vec<G>) -> BoxFut>) {{
    let map = Arc::new({mapty}::<KSync, VSync>::new());
    let fut = map.async_lock_owned(1, AsyncLimit::SoftLimit {{ max_entries: max_entries(), on_evict }});
    let _ = tokio::spawn(async move {{ let _g = fut.await; }});
}}
''')
    add(f"d_{mid}_async_lock_borrowed_dyn_closure_ref_send", f'''
type M = {mapty}<KSync, VSync>;
type BoxFut<'a> = Pin<Box<dyn Future<Output = Result<(), ()>> + Send + 'a>>;
fn probe<'a>(map: &'a M, on_evict: &'a mut (dyn FnMut(Vec<<M as Lockable<KSync, VSync>>::Guard<'a>>) -> BoxFut<'a> + Send)) {{
    let fut = map.async_lock(1, AsyncLimit::SoftLimit {{ max_entries: max_entries(), on_evict }});
    assert_send(fut);
}}
''')
    add(f"d_{mid}_async_lock_owned_fn_item", f'''
type G = <{mapty}<KSync, VSync> as Lockable<KSync, VSync>>::OwnedGuard;
async fn evict(evicted: Vec<G>) -> Result<(), ()> {{
    for mut e in evicted {{ e.remove(); tokio::task::yield_now().await; }}
    Ok(())
}}
fn probe() {{
    let map = Arc::new({mapty}::<KSync, VSync>::new());
    let _ = tokio::spawn(async move {{
        let _g = map.async_lock_owned(1, AsyncLimit::SoftLimit {{ max_entries: max_entries(), on_evict: evict }}).await;
    }});
}}
''')
    add(f"d_{mid}_async_lock_borrowed_fn_item_generic_lifetime", f'''
type M = {mapty}<KSync, VSync>;
async fn evict<'a>(evicted: Vec<<M as Lockable<KSync, VSync>>::Guard<'a>>) -> Result<(), ()> {{
    for mut e in evicted {{ e.remove(); tokio::task::yield_now().await; }}
    Ok(())
}}
fn probe() {{
    let map = Arc::new(M::new());
    let _ = tokio::spawn(async move {{
        let _g = map.async_lock(1, AsyncLimit::SoftLimit {{ max_entries: max_entries(), on_evict: evict }}).await;
        let _h = map.try_lock_async(2, AsyncLimit::SoftLimit {{ max_entries: max_entries(), on_evict: evict }}).await;
    }});
}}
''')
    # catch_unwind of futures-util requires UnwindSafe
    for cid, call in [("try_lock_async", "map.try_lock_async(1, AsyncLimit::no_limit())"), ("async_lock", "map.async_lock(1, AsyncLimit::no_limit())")]:
        add(f"d_{mid}_{cid}_nolimit_futures_catch_unwind", f'''
use futures::FutureExt;
fn probe() {{
    let map = {mapty}::<KSync, VSync>::new();
    let fut = {call}.catch_unwind();
    assert_any(fut);
}}
''')

for name, code in probes.items():
    with open(os.path.join(out, f"probe_{name}.rs"), "w") as f:
        f.write(code)
print(len(probes), "probes")
