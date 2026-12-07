#!/usr/bin/env python3
"""Probes with `async |..|` closures as `on_evict` (the form the documentation of AsyncLimit uses)."""
import sys, os
out = sys.argv[1]
os.makedirs(out, exist_ok=True)
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gen.py")).read()
PRELUDE = src.split("PRELUDE = r'''")[1].split("'''")[0]
probes = {}
def add(name, body):
    assert name not in probes
    probes[name] = PRELUDE + "\nuse futures::{FutureExt, StreamExt};\nuse std::sync::atomic::{AtomicUsize, Ordering};\n" + body + "\n"

SOFT = "AsyncLimit::SoftLimit { max_entries: max_entries(), on_evict: %s }"
CLOSURES = [
    ("f0_plain", "", "async |_evicted| Ok::<(), ()>(())"),
    ("f1_removes", "", "async |evicted| { for mut e in evicted { e.remove(); } Ok::<(), ()>(()) }"),
    ("f2_holds_guards_across_await", "", "async |evicted| { tokio::task::yield_now().await; drop(evicted); Ok::<(), ()>(()) }"),
    ("f3_future_not_send", "", "async |_evicted| { let rc = Rc::new(0); std::future::ready(()).await; drop(rc); Ok::<(), ()>(()) }"),
    ("f4_future_send_not_sync", "", "async |_evicted| { let c = Cell::new(0); std::future::ready(()).await; c.set(1); Ok::<(), ()>(()) }"),
    ("f5_move_uses_capture", "let counter = Arc::new(AtomicUsize::new(0));",
        "async move |_evicted| { counter.fetch_add(1, Ordering::Relaxed); Ok::<(), ()>(()) }"),
    ("f6_borrows_capture", "let counter = AtomicUsize::new(0);",
        "async |_evicted| { counter.fetch_add(1, Ordering::Relaxed); Ok::<(), ()>(()) }"),
    ("f7_borrows_not_sync", "let c = Cell::new(0);",
        "async |_evicted| { c.set(c.get() + 1); Ok::<(), ()>(()) }"),
    ("f8_move_owns_not_send", "let rc = Rc::new(0);",
        "async move |_evicted| { let _n = *rc; Ok::<(), ()>(()) }"),
]
TRAITS = ["send", "sync", "unwind_safe", "ref_unwind_safe", "unpin", "static", "any"]
CALLS = [
    ("async_lock", False),
    ("try_lock_async", False),
    ("async_lock_owned", True),
    ("try_lock_owned_async", True),
]
for mid, mapty in [("hm", "LockableHashMap"), ("lru", "LockableLruCache")]:
    M = f"{mapty}<KSync, VSync>"
    for cid, owned in CALLS:
        mk = f"Arc::new(<{M}>::new())" if owned else f"<{M}>::new()"
        for lid, setup, closure in CLOSURES:
            for t in TRAITS:
                add(f"f_{mid}_{cid}_{lid}_{t}", f'''
fn probe() {{
    let map = {mk};
    {setup}
    let fut = map.{cid}(1, {SOFT % closure});
    assert_{t}(fut);
}}
''')
            if owned:
                add(f"f_{mid}_{cid}_{lid}_spawn", f'''
fn probe() {{
    let map = Arc::new(<{M}>::new());
    {setup}
    let _ = tokio::spawn(async move {{
        let guard = map.{cid}(1, {SOFT % closure}).await;
        tokio::task::yield_now().await;
        drop(guard);
    }});
}}
''')
                add(f"f_{mid}_{cid}_{lid}_catch_unwind", f'''
fn probe() {{
    let map = Arc::new(<{M}>::new());
    {setup}
    let fut = map.{cid}(1, {SOFT % closure}).catch_unwind();
    assert_any(fut);
}}
''')
            else:
                add(f"f_{mid}_{cid}_{lid}_spawn_borrowing_in_task", f'''
fn probe() {{
    let map = Arc::new(<{M}>::new());
    let _ = tokio::spawn(async move {{
        {setup}
        let guard = map.{cid}(1, {SOFT % closure}).await;
        tokio::task::yield_now().await;
        drop(guard);
    }});
}}
''')
                add(f"f_{mid}_{cid}_{lid}_catch_unwind", f'''
fn probe() {{
    let map = <{M}>::new();
    {setup}
    let fut = map.{cid}(1, {SOFT % closure}).catch_unwind();
    assert_any(fut);
}}
''')

for name, text in probes.items():
    with open(os.path.join(out, f"probe_{name}.rs"), "w") as f:
        f.write(text)
print(len(probes), "probes")
