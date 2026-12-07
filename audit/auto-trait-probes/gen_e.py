#!/usr/bin/env python3
"""More contexts in which callers need the futures to be Send (higher-ranked lifetimes, combinators, wrappers)."""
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
for mid, mapty in [("hm", "LockableHashMap"), ("lru", "LockableLruCache")]:
    M = f"{mapty}<KSync, VSync>"
    G = f"<{M} as Lockable<KSync, VSync>>::Guard"
    for cid in ["async_lock", "try_lock_async"]:
        unwrap = ".unwrap()" if cid == "async_lock" else ".unwrap().unwrap()"
        # E1: closure borrows a local of the task mutably, future borrows another local of the task
        add(f"e1_{mid}_{cid}_closure_and_future_borrow_task_locals", f'''
fn probe() {{
    let map = Arc::new(<{M}>::new());
    let _ = tokio::spawn(async move {{
        let mut evicted_keys: Vec<i64> = Vec::new();
        let counter = AtomicUsize::new(0);
        let guard = map.{cid}(1, {SOFT % """|evicted| {
            for e in &evicted { evicted_keys.push(*e.key()); }
            let counter = &counter;
            async move {
                tokio::task::yield_now().await;
                counter.fetch_add(1, Ordering::Relaxed);
                for mut e in evicted { e.remove(); }
                Ok::<(), ()>(())
            }
        }"""}).await;
        tokio::task::yield_now().await;
        drop(guard);
        drop(evicted_keys);
    }});
}}
''')
        # E2: on_evict writes the evicted entries into another map (nested locking calls in the future)
        add(f"e2_{mid}_{cid}_on_evict_locks_in_another_map", f'''
fn probe() {{
    let map = Arc::new(<{M}>::new());
    let other = Arc::new(<{M}>::new());
    let _ = tokio::spawn(async move {{
        let guard = map.{cid}(1, {SOFT % """|evicted| {
            let other = &other;
            async move {
                for mut e in evicted {
                    let mut target = other.async_lock(*e.key(), AsyncLimit::no_limit()).await.unwrap();
                    if let Some(value) = e.remove() { target.insert(value); }
                }
                Ok::<(), ()>(())
            }
        }"""}).await;
        tokio::task::yield_now().await;
        drop(guard);
    }});
}}
''')
        # E3: stream combinator inside a spawned task
        add(f"e3_{mid}_{cid}_for_each_concurrent", f'''
fn probe() {{
    let map = Arc::new(<{M}>::new());
    let _ = tokio::spawn(async move {{
        let map = &map;
        futures::stream::iter(0..10i64).for_each_concurrent(4, |key| async move {{
            let guard = map.{cid}(key, {SOFT % "|evicted| async move { for mut e in evicted { e.remove(); } Ok::<(), ()>(()) }"}).await;
            tokio::task::yield_now().await;
            drop(guard);
        }}).await;
    }});
}}
''')
        # E4: boxed future with a lifetime, as async-trait makes them
        add(f"e4_{mid}_{cid}_boxed_method_like_async_trait", f'''
struct Service {{ map: {M} }}
impl Service {{
    fn lock<'a>(&'a self, key: i64, evicted_keys: &'a mut Vec<i64>) -> Pin<Box<dyn Future<Output = usize> + Send + 'a>> {{
        Box::pin(async move {{
            let guard = self.map.{cid}(key, {SOFT % """|evicted| {
                for e in &evicted { evicted_keys.push(*e.key()); }
                async move { for mut e in evicted { e.remove(); } Ok::<(), ()>(()) }
            }"""}).await;
            tokio::task::yield_now().await;
            drop(guard);
            1
        }})
    }}
}}
fn probe() {{}}
''')
        # E7: join_all
        add(f"e7_{mid}_{cid}_join_all", f'''
fn probe() {{
    let map = Arc::new(<{M}>::new());
    let _ = tokio::spawn(async move {{
        let guards = futures::future::join_all((0..10i64).map(|key| map.{cid}(key, {SOFT % "|evicted| async move { for mut e in evicted { e.remove(); } Ok::<(), ()>(()) }"}))).await;
        tokio::task::yield_now().await;
        drop(guards);
    }});
}}
''')
        # E8: timeout
        add(f"e8_{mid}_{cid}_timeout", f'''
fn probe() {{
    let map = Arc::new(<{M}>::new());
    let _ = tokio::spawn(async move {{
        let guard = tokio::time::timeout(std::time::Duration::from_secs(1), map.{cid}(1, {SOFT % "|evicted| async move { for mut e in evicted { e.remove(); } Ok::<(), ()>(()) }"})).await;
        tokio::task::yield_now().await;
        drop(guard);
    }});
}}
''')
        # E10: function returning impl Future + Send
        add(f"e10_{mid}_{cid}_fn_returning_impl_future_send", f'''
fn lock<'a>(map: &'a {M}, key: i64) -> impl Future<Output = bool> + Send + 'a {{
    let fut = map.{cid}(key, {SOFT % "move |evicted| async move { for mut e in evicted { e.remove(); } Ok::<(), ()>(()) }"});
    async move {{ fut.await.is_ok() }}
}}
fn probe() {{}}
''')
        # E11: the future of on_evict holds a std MutexGuard across an await: not Send, must fail
        add(f"e11_{mid}_{cid}_future_holds_std_mutex_guard", f'''
fn probe() {{
    let map = Arc::new(<{M}>::new());
    let shared = Arc::new(std::sync::Mutex::new(Vec::<i64>::new()));
    let _ = tokio::spawn(async move {{
        let guard = map.{cid}(1, {SOFT % """|evicted| {
            let shared = Arc::clone(&shared);
            async move {
                let mut keys = shared.lock().unwrap();
                tokio::task::yield_now().await;
                for e in &evicted { keys.push(*e.key()); }
                Ok::<(), ()>(())
            }
        }"""}).await;
        drop(guard);
    }});
}}
''')
        # E12: a generic wrapper around the call, used inside a spawned task
        ret = f"Result<{G}<'a>, ()>" if cid == "async_lock" else f"Result<Option<{G}<'a>>, ()>"
        add(f"e12_{mid}_{cid}_generic_wrapper_in_task", f'''
async fn lock_with_eviction<'a, OnEvict, Fut>(map: &'a {M}, key: i64, on_evict: OnEvict) -> {ret}
where
    OnEvict: FnMut(Vec<{G}<'a>>) -> Fut + Send,
    Fut: Future<Output = Result<(), ()>> + Send,
{{
    map.{cid}(key, AsyncLimit::SoftLimit {{ max_entries: max_entries(), on_evict }}).await
}}
fn probe() {{
    let map = Arc::new(<{M}>::new());
    let _ = tokio::spawn(async move {{
        let mut count = 0usize;
        let guard = lock_with_eviction(&map, 1, |evicted| {{ count += evicted.len(); async move {{ for mut e in evicted {{ e.remove(); }} Ok(()) }} }}).await;
        tokio::task::yield_now().await;
        drop(guard);
        count
    }});
}}
''')
        # E13: nested: on_evict itself makes a locking call with a limit
        add(f"e13_{mid}_{cid}_nested_limit", f'''
fn probe() {{
    let map = Arc::new(<{M}>::new());
    let other = Arc::new(<{M}>::new());
    let _ = tokio::spawn(async move {{
        let guard = map.{cid}(1, {SOFT % """|evicted| {
            let other = &other;
            async move {
                for mut e in evicted {
                    let target = other.try_lock_async(*e.key(), AsyncLimit::SoftLimit { max_entries: max_entries(), on_evict: |inner| async move { for mut i in inner { i.remove(); } Ok::<(), ()>(()) } }).await?;
                    drop(target);
                    e.remove();
                }
                Ok::<(), ()>(())
            }
        }"""}).await;
        drop(guard);
    }});
}}
''')
        # E14: the future as a field of a struct that has to be Send + Sync + 'static after boxing
        add(f"e14_{mid}_{cid}_owned_in_tokio_select", f'''
fn probe() {{
    let map = Arc::new(<{M}>::new());
    let _ = tokio::spawn(async move {{
        tokio::select! {{
            guard = map.{cid}(1, {SOFT % "|evicted| async move { for mut e in evicted { e.remove(); } Ok::<(), ()>(()) }"}) => {{ drop(guard); }}
            _ = tokio::task::yield_now() => {{}}
        }}
    }});
}}
''')
    for cid in ["async_lock_owned", "try_lock_owned_async"]:
        add(f"e15_{mid}_{cid}_future_stored_and_spawned_later", f'''
fn probe() {{
    let map = Arc::new(<{M}>::new());
    let pending: Vec<Pin<Box<dyn Future<Output = bool> + Send + 'static>>> = (0..4i64)
        .map(|key| {{
            let fut = map.{cid}(key, {SOFT % "|evicted| async move { for mut e in evicted { e.remove(); } Ok::<(), ()>(()) }"});
            Box::pin(async move {{ fut.await.is_ok() }}) as Pin<Box<dyn Future<Output = bool> + Send + 'static>>
        }})
        .collect();
    for fut in pending {{ let _ = tokio::spawn(fut); }}
}}
''')
        add(f"e16_{mid}_{cid}_catch_unwind_with_assert_unwind_safe", f'''
fn probe() {{
    let map = Arc::new(<{M}>::new());
    let fut = std::panic::AssertUnwindSafe(map.{cid}(1, AsyncLimit::no_limit())).catch_unwind();
    let _ = tokio::spawn(async move {{ let _ = fut.await; }});
}}
''')
        # an async block that awaits the call and doesn't keep the guard over an await: UnwindSafe?
        add(f"e17_{mid}_{cid}_async_block_around_it_unwind_safe", f'''
fn probe() {{
    let map = Arc::new(<{M}>::new());
    let fut = async move {{
        let guard = map.{cid}(1, AsyncLimit::no_limit()).await;
        drop(guard);
        std::future::ready(()).await;
    }};
    assert_unwind_safe(fut);
}}
''')
        add(f"e18_{mid}_{cid}_async_block_around_it_catch_unwind", f'''
fn probe() {{
    let map = Arc::new(<{M}>::new());
    let fut = async move {{
        let guard = map.{cid}(1, AsyncLimit::no_limit()).await;
        drop(guard);
        std::future::ready(()).await;
    }}.catch_unwind();
    let _ = tokio::spawn(fut);
}}
''')
for name, code in probes.items():
    with open(os.path.join(out, f"probe_{name}.rs"), "w") as f:
        f.write(code)
print(len(probes), "probes")
