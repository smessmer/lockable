//! How much stack the locking calls use for a limit whose closure owns 64 KiB, and how large the futures of
//! the async calls are. This is a measurement and not a test: it expects nothing about the numbers and prints
//! them. Run it at two commits and compare what it prints.
//!
//! Method: a thread with a large stack paints the 16 MiB below the measuring function, makes the call, and then
//! looks at that memory: how deep the call wrote (below the stack pointer of the function that makes the call),
//! how large the frame of that function is (it holds the future of an async call that gets polled in place),
//! and how many copies of the 64 KiB object are there. The object starts with 16 bytes that exist nowhere else.
//!
//! It reads the stack pointer, so it is for x86_64 only. Copy it into `tests/` and run it without and with
//! `--release`:
//!   cargo test --test stack_and_future_sizes -- --nocapture --test-threads=1

#![cfg(target_arch = "x86_64")]

use futures::executor::block_on;
use lockable::{AsyncLimit, LockableHashMap, SyncLimit};
use std::future::Future;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

type Map = LockableHashMap<i64, String>;

/// A function that makes one locking call
type Call = fn(&Arc<Map>);

const PAYLOAD: usize = 64 * 1024;
const PAINT: u8 = 0xEE;
const REGION: usize = 16 * 1024 * 1024;

/// The stack pointer of the function that makes the call
static CALLER_SP: AtomicUsize = AtomicUsize::new(0);

fn magic_byte(i: usize) -> u8 {
    0xC3u8.wrapping_add((i as u8).wrapping_mul(37))
}

#[repr(C)]
struct Owned {
    magic: [u8; 16],
    rest: [u8; PAYLOAD - 16],
}

macro_rules! new_owned {
    () => {{
        let mut owned = Owned {
            magic: [0; 16],
            rest: [0x77; PAYLOAD - 16],
        };
        // The magic gets written once the object is where it lives, so no temporary has it
        for i in 0..16 {
            owned.magic[i] = magic_byte(i);
        }
        owned
    }};
}

#[inline(always)]
fn stack_pointer() -> usize {
    let sp: usize;
    unsafe {
        core::arch::asm!("mov {0}, rsp", out(reg) sp, options(nomem, nostack, preserves_flags));
    }
    sp
}

fn max_entries() -> NonZeroUsize {
    NonZeroUsize::new(10).unwrap()
}

#[inline(never)]
fn paint(top: usize) {
    let low = top - REGION;
    // Far enough below this function and what it calls
    let mut p = stack_pointer() - 16384;
    while p >= low {
        unsafe { (p as *mut u8).write_volatile(PAINT) };
        p -= 1;
    }
}

struct Measured {
    depth_below_the_caller: usize,
    /// From the stack pointer of [measure] down to the stack pointer of the function that makes the call: the
    /// frame of that function and its return address.
    ///
    /// With `--release` this number can be 8 bytes, the return address alone (with rustc 1.100.1 it is for
    /// `async_lock_owned` and `try_lock_owned_async` with `block_on`): the stack pointer that the function
    /// reports is then the one that it was called with, and what it puts on the stack counts as below the
    /// caller. The sum of the two numbers is right in both cases.
    frame_of_the_caller: usize,
    copies_below_the_caller: usize,
    copies_in_the_frame_of_the_caller: usize,
}

#[inline(never)]
fn scan(top: usize) -> Measured {
    let caller_sp = CALLER_SP.load(Ordering::Relaxed);
    let low = top - REGION;
    let read = |p: usize| unsafe { (p as *const u8).read_volatile() };
    let mut deepest = top;
    let mut p = low;
    while p < top {
        if read(p) != PAINT {
            deepest = p;
            break;
        }
        p += 1;
    }
    let mut copies_below_the_caller = 0;
    let mut copies_in_the_frame_of_the_caller = 0;
    let mut p = low;
    while p + 16 <= top {
        if read(p) == magic_byte(0) && (1..16).all(|i| read(p + i) == magic_byte(i)) {
            if p < caller_sp {
                copies_below_the_caller += 1;
            } else {
                copies_in_the_frame_of_the_caller += 1;
            }
            p += 16;
        } else {
            p += 1;
        }
    }
    Measured {
        depth_below_the_caller: caller_sp.saturating_sub(deepest),
        frame_of_the_caller: top.saturating_sub(caller_sp),
        copies_below_the_caller,
        copies_in_the_frame_of_the_caller,
    }
}

#[inline(never)]
fn measure(call: Call) -> Measured {
    let map = Arc::new(Map::new());
    let top = stack_pointer();
    paint(top);
    call(&map);
    scan(top)
}

macro_rules! sync_call {
    ($fname:ident, $method:ident) => {
        #[inline(never)]
        fn $fname(map: &Arc<Map>) {
            CALLER_SP.store(stack_pointer(), Ordering::Relaxed);
            let owned = new_owned!();
            let guard = map.$method(
                1,
                SyncLimit::SoftLimit {
                    max_entries: max_entries(),
                    on_evict: move |_evicted| {
                        let _owned_by_the_closure = &owned;
                        Ok::<(), ()>(())
                    },
                },
            );
            drop(guard);
        }
    };
}

macro_rules! async_call {
    ($fname:ident, $method:ident) => {
        #[inline(never)]
        fn $fname(map: &Arc<Map>) {
            CALLER_SP.store(stack_pointer(), Ordering::Relaxed);
            let owned = new_owned!();
            let guard = block_on(map.$method(
                1,
                AsyncLimit::SoftLimit {
                    max_entries: max_entries(),
                    on_evict: move |_evicted| {
                        let _owned_by_the_closure = &owned;
                        async { Ok::<(), ()>(()) }
                    },
                },
            ));
            drop(guard);
        }
    };
}

/// Like `async_call`, but the future stays in the frame of the function that makes the call and gets polled
/// there, once. (`block_on` moves the future into its own frame, which is below the caller.)
macro_rules! async_call_polled_in_place {
    ($fname:ident, $method:ident) => {
        #[inline(never)]
        fn $fname(map: &Arc<Map>) {
            CALLER_SP.store(stack_pointer(), Ordering::Relaxed);
            let owned = new_owned!();
            let mut future = std::pin::pin!(map.$method(
                1,
                AsyncLimit::SoftLimit {
                    max_entries: max_entries(),
                    on_evict: move |_evicted| {
                        let _owned_by_the_closure = &owned;
                        async { Ok::<(), ()>(()) }
                    },
                },
            ));
            let waker = futures::task::noop_waker();
            let guard = future
                .as_mut()
                .poll(&mut std::task::Context::from_waker(&waker));
            assert!(guard.is_ready());
            drop(guard);
        }
    };
}

async_call_polled_in_place!(async_lock_polled_in_place, async_lock);
async_call_polled_in_place!(async_lock_owned_polled_in_place, async_lock_owned);
async_call_polled_in_place!(try_lock_async_polled_in_place, try_lock_async);
async_call_polled_in_place!(try_lock_owned_async_polled_in_place, try_lock_owned_async);

sync_call!(blocking_lock, blocking_lock);
sync_call!(blocking_lock_owned, blocking_lock_owned);
sync_call!(try_lock, try_lock);
sync_call!(try_lock_owned, try_lock_owned);
async_call!(async_lock, async_lock);
async_call!(async_lock_owned, async_lock_owned);
async_call!(try_lock_async, try_lock_async);
async_call!(try_lock_owned_async, try_lock_owned_async);

#[test]
fn stack_use_in_copies_of_what_the_closure_owns() {
    let calls: [(&str, Call); 12] = [
        ("async_lock, polled in place", async_lock_polled_in_place),
        (
            "async_lock_owned, polled in place",
            async_lock_owned_polled_in_place,
        ),
        (
            "try_lock_async, polled in place",
            try_lock_async_polled_in_place,
        ),
        (
            "try_lock_owned_async, polled in place",
            try_lock_owned_async_polled_in_place,
        ),
        ("blocking_lock", blocking_lock),
        ("blocking_lock_owned", blocking_lock_owned),
        ("try_lock", try_lock),
        ("try_lock_owned", try_lock_owned),
        ("async_lock", async_lock),
        ("async_lock_owned", async_lock_owned),
        ("try_lock_async", try_lock_async),
        ("try_lock_owned_async", try_lock_owned_async),
    ];
    println!();
    for (name, call) in calls {
        let measured = std::thread::Builder::new()
            .stack_size(64 * 1024 * 1024)
            .spawn(move || measure(call))
            .unwrap()
            .join()
            .unwrap();
        let both = measured.depth_below_the_caller + measured.frame_of_the_caller;
        println!(
            "STACK {name:38} copies below the caller: {:3}   in the caller's frame: {:2}   deepest write below the caller: {:8} bytes = {:.2} MB = {:.1} x 64 KiB   frame of the caller: {:8} bytes = {:.1} x 64 KiB   both: {:8} bytes = {:.2} MB = {:.1} x 64 KiB",
            measured.copies_below_the_caller,
            measured.copies_in_the_frame_of_the_caller,
            measured.depth_below_the_caller,
            measured.depth_below_the_caller as f64 / 1e6,
            measured.depth_below_the_caller as f64 / PAYLOAD as f64,
            measured.frame_of_the_caller,
            measured.frame_of_the_caller as f64 / PAYLOAD as f64,
            both,
            both as f64 / 1e6,
            both as f64 / PAYLOAD as f64,
        );
    }
}

fn size_of<F: Future>(future: F) -> usize {
    std::mem::size_of_val(&future)
}

#[test]
fn sizes_of_the_futures() {
    // In a build without optimizations, the frame of this function has a slot for each of these objects
    std::thread::Builder::new()
        .stack_size(64 * 1024 * 1024)
        .spawn(print_sizes_of_the_futures)
        .unwrap()
        .join()
        .unwrap();
}

fn print_sizes_of_the_futures() {
    println!();
    // SIZE <call> <key type> <what the closure owns>: <size of the future in bytes>
    macro_rules! sizes_for_key {
        ($method:ident, $keyty:ty, $key:expr) => {{
            let map = Arc::new(LockableHashMap::<$keyty, String>::new());
            println!(
                "SIZE {} {} no_limit: {}",
                stringify!($method),
                stringify!($keyty),
                size_of(map.$method($key, AsyncLimit::no_limit()))
            );
            println!(
                "SIZE {} {} nothing: {}",
                stringify!($method),
                stringify!($keyty),
                size_of(map.$method(
                    $key,
                    AsyncLimit::SoftLimit {
                        max_entries: max_entries(),
                        on_evict: |_evicted| async { Ok::<(), ()>(()) },
                    }
                ))
            );
            macro_rules! owns {
                ($name:expr, $value:expr) => {{
                    let owned = $value;
                    println!(
                        "SIZE {} {} {}: {}",
                        stringify!($method),
                        stringify!($keyty),
                        $name,
                        size_of(map.$method(
                            $key,
                            AsyncLimit::SoftLimit {
                                max_entries: max_entries(),
                                on_evict: move |_evicted| {
                                    let _owned_by_the_closure = &owned;
                                    async { Ok::<(), ()>(()) }
                                },
                            }
                        ))
                    );
                }};
            }
            owns!("u8", 7u8);
            owns!("u16", 7u16);
            owns!("u32", 7u32);
            owns!("u64", 7u64);
            owns!("u128", 7u128);
            owns!("[u8; 3]", [7u8; 3]);
            owns!("[u8; 9]", [7u8; 9]);
            owns!("[u8; 17]", [7u8; 17]);
            owns!("(u8, u64)", (7u8, 7u64));
            owns!("[u64; 3]", [7u64; 3]);
            owns!("Arc", Arc::new(AtomicUsize::new(0)));
            owns!("String", String::from("owned"));
            owns!("64 KiB", new_owned!());
            // the future that on_evict returns keeps something across an await
            println!(
                "SIZE {} {} nothing, future keeps a u8 across an await: {}",
                stringify!($method),
                stringify!($keyty),
                size_of(map.$method(
                    $key,
                    AsyncLimit::SoftLimit {
                        max_entries: max_entries(),
                        on_evict: |_evicted| async {
                            let kept = 7u8;
                            std::future::ready(()).await;
                            let _ = kept;
                            Ok::<(), ()>(())
                        },
                    }
                ))
            );
            println!(
                "SIZE {} {} nothing, future keeps a u128 across an await: {}",
                stringify!($method),
                stringify!($keyty),
                size_of(map.$method(
                    $key,
                    AsyncLimit::SoftLimit {
                        max_entries: max_entries(),
                        on_evict: |_evicted| async {
                            let kept = 7u128;
                            std::future::ready(()).await;
                            let _ = kept;
                            Ok::<(), ()>(())
                        },
                    }
                ))
            );
        }};
    }
    macro_rules! sizes {
        ($method:ident) => {{
            sizes_for_key!($method, i64, 1);
            sizes_for_key!($method, u8, 1);
            sizes_for_key!($method, u128, 1);
            sizes_for_key!($method, String, String::from("key"));
            sizes_for_key!($method, [u8; 33], [1u8; 33]);
        }};
    }
    sizes!(async_lock);
    sizes!(async_lock_owned);
    sizes!(try_lock_async);
    sizes!(try_lock_owned_async);
}
