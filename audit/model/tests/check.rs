//! What CI runs: `cargo test --release -- --include-ignored` in `model/`.
//!
//! * The protocol as it is in the crate fulfills every property, in every state that the given
//!   number of actors and keys can get into (`unmodified_*`), and the checker has found an example
//!   for every situation that the model is supposed to cover (the `sometimes` properties).
//! * The gap that the crate documents is there (`scans_call_wakers_under_entries`), and so is the
//!   deadlock after a panic in `K::clone` (`panic_in_key_clone_deadlocks_the_scan`). These tests
//!   assert that the checker *finds* them: when the crate fixes one, the model has to follow, and
//!   the test has to be turned around.
//! * Every rule of the protocol that gets switched off breaks exactly the properties listed in
//!   `MUTANTS`. This is what shows that the properties can fail at all.

use lockable_model::explore::{Options, Report, explore};
use lockable_model::*;
use stateright::{Checker, Expectation, HasDiscoveries, Model};
use std::collections::BTreeSet;

/// The protocol of the crate. The scans call wakers under `entries` (the TODO at invariant 3);
/// that event is ignored here so that the states behind it get explored too.
fn unmodified(name: &str, actors: usize, keys: usize) -> Config {
    let mut cfg = Config::by_name(name, actors, keys).unwrap();
    if cfg.scan || cfg.limit.is_some() {
        cfg.armed &= !EV_WAKE_UNDER_ENTRIES;
    }
    cfg
}

fn short(name: &str) -> &str {
    name.split(' ').next().unwrap()
}

/// Runs stateright's breadth-first checker and fails with readable traces if a property is
/// violated or an example is missing. Returns the number of states.
fn stateright_bfs(model: &LockableModel) -> usize {
    let checker = model.clone().checker().spawn_bfs().join();
    assert!(checker.is_done());
    let mut failures = String::new();
    for property in model.properties() {
        let found = checker.discovery(property.name);
        match (property.expectation, found) {
            (Expectation::Always | Expectation::Eventually, Some(path)) => {
                failures.push_str(&format!(
                    "VIOLATED: {}\n{}\n",
                    property.name,
                    fmt_trace(model, &path.into_actions())
                ));
            }
            (Expectation::Sometimes, None) => {
                failures.push_str(&format!("NO EXAMPLE FOR: {}\n", property.name));
            }
            _ => {}
        }
    }
    assert!(failures.is_empty(), "{:?}\n{failures}", model.cfg);
    checker.unique_state_count()
}

/// Runs the explorer of `explore.rs`, which also checks that nobody can get stuck.
fn own(model: &LockableModel, symmetry: bool) -> Report {
    let report = explore(
        model,
        Options {
            symmetry,
            liveness: true,
            max_states: 30_000_000,
        },
    );
    assert!(!report.incomplete, "{:?}: too many states", model.cfg);
    report
}

fn assert_clean(model: &LockableModel, report: &Report) {
    let mut failures = String::new();
    for (name, (_len, trace)) in &report.violations {
        failures.push_str(&format!("VIOLATED: {name}\n"));
        if let Some(trace) = trace {
            failures.push_str(&fmt_trace(model, trace));
        }
    }
    for name in &report.unreachable {
        failures.push_str(&format!("NO EXAMPLE FOR: {name}\n"));
    }
    if report.traps > 0 {
        failures.push_str(&format!(
            "{} states from which no quiescent state can be reached\n",
            report.traps
        ));
        if let Some((_len, Some(trace))) = &report.trap {
            failures.push_str(&fmt_trace(model, trace));
        }
    }
    if report.stuck > 0 {
        failures.push_str(&format!(
            "{} states in which nobody can move\n",
            report.stuck
        ));
    }
    assert!(failures.is_empty(), "{:?}\n{failures}", model.cfg);
}

fn violated(report: &Report) -> BTreeSet<&'static str> {
    let mut names: BTreeSet<&'static str> = report.violations.keys().copied().map(short).collect();
    if report.traps > 0 {
        names.insert("LIVE");
    }
    names
}

// ----- the protocol as it is -----

#[test]
fn unmodified_protocol_stateright_bfs() {
    for (name, actors, keys) in [
        ("base", 3, 1),
        ("core", 2, 1),
        ("core", 3, 1),
        ("core", 4, 1),
        ("core", 2, 2),
        ("scan", 2, 2),
        ("limit", 2, 2),
        ("full", 2, 2),
        ("core", 3, 2),
    ] {
        stateright_bfs(&LockableModel::new(unmodified(name, actors, keys)));
    }
}

/// Everything the model has, three actors, two keys: 15.1 million states, about 45 seconds, 1.3 GiB.
#[test]
#[ignore = "slow"]
fn unmodified_protocol_stateright_bfs_everything() {
    stateright_bfs(&LockableModel::new(unmodified("full", 3, 2)));
}

#[test]
fn unmodified_protocol_nobody_gets_stuck() {
    for (name, actors, keys) in [
        ("core", 4, 1),
        ("core", 3, 2),
        ("scan", 3, 2),
        ("limit", 3, 2),
        ("full", 3, 2),
    ] {
        let model = LockableModel::new(unmodified(name, actors, keys));
        let report = own(&model, true);
        assert_clean(&model, &report);
    }
}

/// Four actors on two keys, without the scans: 2 million states up to symmetry, about 10 seconds.
#[test]
#[ignore = "slow"]
fn unmodified_protocol_four_actors() {
    let model = LockableModel::new(unmodified("core", 4, 2));
    let report = own(&model, true);
    assert_clean(&model, &report);
}

// ----- cross-checks of the checkers and of the reductions -----

#[test]
fn engines_agree() {
    for (name, actors, keys) in [("core", 3, 1), ("core", 2, 2), ("full", 2, 2)] {
        let model = LockableModel::new(unmodified(name, actors, keys));
        // Full states against stateright's 64-bit fingerprints
        let plain = own(&model, false);
        assert_clean(&model, &plain);
        assert_eq!(
            plain.states,
            stateright_bfs(&model),
            "{name} {actors}x{keys}"
        );
        // Symmetry reduction: the explorer against stateright's depth-first checker
        let reduced = own(&model, true);
        assert_clean(&model, &reduced);
        let dfs = model.clone().checker().symmetry().spawn_dfs().join();
        dfs.assert_properties();
        assert_eq!(
            reduced.states,
            dfs.unique_state_count(),
            "{name} {actors}x{keys}"
        );
        assert!(reduced.states < plain.states);
    }
}

#[test]
fn collapsing_steps_does_not_change_the_verdict() {
    let mutants = std::iter::once("none").chain(Config::MUTANTS);
    for mutant in mutants {
        for (name, actors, keys) in [("core", 2, 1), ("core", 3, 1), ("limit", 2, 2)] {
            let cfg = unmodified(name, actors, keys).mutate(mutant).unwrap();
            let collapsed = own(&LockableModel::new(cfg.clone()), false);
            let stepwise = own(
                &LockableModel::new(Config {
                    collapse: false,
                    ..cfg
                }),
                false,
            );
            assert_eq!(
                violated(&collapsed),
                violated(&stepwise),
                "{mutant} on {name} {actors}x{keys}"
            );
            assert!(stepwise.states >= collapsed.states);
        }
    }
}

// ----- known problems of the crate: the checker has to find them -----

/// REAL-1, the TODO at invariant 3: a scan locks an entry for a moment while it holds `entries`.
/// A lock request that has looked the entry up before gets in line in that moment, and the
/// scan's unlock calls its waker under `entries`.
#[test]
fn scans_call_wakers_under_entries() {
    for (name, actors, keys, steps) in [("scan", 2, 1, 11), ("limit", 2, 2, 10)] {
        let model = LockableModel::new(Config::by_name(name, actors, keys).unwrap());
        let report = own(&model, false);
        assert_eq!(violated(&report), BTreeSet::from(["INV3"]), "{name}");
        assert_eq!(report.violations[P_INV3].0, steps, "{name}");
        assert!(
            report.unreachable.is_empty(),
            "{name}: {:?}",
            report.unreachable
        );
        // stateright finds it too. Its counterexample is not always the shortest one: within a
        // batch of states, a later violation of the same property replaces the earlier one.
        let checker = model
            .clone()
            .checker()
            .finish_when(HasDiscoveries::AnyFailures)
            .spawn_bfs()
            .join();
        let path = checker.assert_any_discovery(P_INV3);
        assert_ne!(path.last_state().err & EV_WAKE_UNDER_ENTRIES, 0);
        assert!(path.into_actions().len() >= steps, "{name}");
    }

    // Each of the four places in the two scans that unlock an entry, with the shortest schedule
    let model = LockableModel::new(Config::full(2, 2));
    let report = own(&model, false);
    assert!(report.unreachable.is_empty(), "{:?}", report.unreachable);
    for (site, steps) in [
        (W_INV3_EVICT_PROBE, 10),
        (W_INV3_SCAN_STOP, 11),
        (W_INV3_SCAN_SKIP, 12),
        (W_INV3_EVICT_SKIP, 14),
    ] {
        assert_eq!(report.witnesses[site].0, steps, "{site}");
    }
}

/// REAL-2: `K::clone` panics in `lock_all_unlocked` after the scan has made a guard. Unwinding
/// drops that guard while the thread holds `entries`, and `Guard::drop` locks `entries`.
#[test]
fn panic_in_key_clone_deadlocks_the_scan() {
    let cfg = unmodified("scan", 2, 2).mutate("REAL-2").unwrap();
    let model = LockableModel::new(cfg);
    let report = own(&model, false);
    assert_eq!(violated(&report), BTreeSet::from(["DEADLOCK", "LIVE"]));
    assert!(report.unreachable.is_empty());
    // One thread is enough, and 13 steps: two entries with values, scan, guard, panic.
    assert_eq!(report.violations[P_DEADLOCK].0, 13);
    let one = LockableModel::new(unmodified("scan", 1, 2).mutate("REAL-2").unwrap());
    assert!(own(&one, false).violated(P_DEADLOCK));
}

// ----- every rule is needed -----

/// What breaks when a rule of the protocol is switched off, with all events armed.
/// `core`: two actors and one key, no scans. `limit`: two actors, two keys, `SoftLimit(1)`,
/// where the asserts of the eviction scan come in.
const MUTANTS: [(&str, &[&str], &[&str]); 15] = [
    // (mutant, broken in core 2x1, broken in limit 2x2 in addition to that)
    (
        "MUT-A",
        &["S1", "S2", "REMOVE", "VALUE", "ASSERT", "INV3"],
        &["BOUND"],
    ),
    ("MUT-B", &["INV2", "CLEAN"], &["ASSERT"]),
    (
        "MUT-C",
        &["S1", "S2", "REMOVE", "VALUE", "ASSERT", "INV3"],
        &["BOUND"],
    ),
    ("MUT-D", &["INV2", "CLEAN"], &["ASSERT"]),
    (
        "no-2A",
        &["S1", "S2", "REMOVE", "VALUE", "ASSERT", "INV3"],
        &["BOUND"],
    ),
    ("no-2B", &["INV2"], &["ASSERT"]),
    ("no-2C-cleanup", &["INV2", "CLEAN"], &["ASSERT"]),
    (
        "2C-check-outside",
        &[
            "S1", "S2", "REMOVE", "VALUE", "ASSERT", "INV3", "INV2", "CLEAN",
        ],
        &["BOUND"],
    ),
    ("unlock-under-entries", &["INV3"], &[]),
    // ----- rules that the crate follows without stating them -----
    // P3, entry identity: an entry is removed although somebody else references it ...
    (
        "P3-remove-referenced",
        &["S1", "S2", "REMOVE", "VALUE", "ASSERT", "INV3"],
        &["BOUND"],
    ),
    // ... or replaced
    (
        "P3-replace-entry",
        &["S1", "S2", "REMOVE", "VALUE", "ASSERT"],
        &["BOUND"],
    ),
    // P5/P11: tokio's clone of the `Arc` outlives the `ReplicaArc` it was made from
    ("P5-clone-outlives-handle", &["INV2", "CLEAN"], &["ASSERT"]),
    // P6: a lock request waits without a reference
    (
        "P6-waiter-without-ref",
        &["S1", "S2", "REMOVE", "VALUE", "ASSERT", "INV3", "INV2"],
        &["BOUND"],
    ),
    // P9b: an `EntryHandle` is dropped under `entries`
    ("P9b-try-drops-handle", &["DEADLOCK", "LIVE"], &[]),
    // P11: a lock request that was handed the lock is given up without passing the lock on
    (
        "P11-cancel-keeps-lock",
        &["ASSERT", "INV2", "CLEAN", "FREE"],
        &[],
    ),
];

#[test]
fn every_rule_is_needed() {
    for (mutant, core, limit) in MUTANTS {
        let model = LockableModel::new(Config::core(2, 1).mutate(mutant).unwrap());
        let report = own(&model, false);
        let expected: BTreeSet<&str> = core.iter().copied().collect();
        assert_eq!(violated(&report), expected, "{mutant} on core 2x1");

        // stateright stops at the first violation it sees, which has to be one of them
        let checker = model
            .clone()
            .checker()
            .finish_when(HasDiscoveries::AnyFailures)
            .spawn_bfs()
            .join();
        let found: Vec<&str> = checker.discoveries().into_keys().map(short).collect();
        assert!(
            found.iter().any(|name| expected.contains(name)),
            "{mutant}: stateright found {found:?}"
        );

        let model = LockableModel::new(unmodified("limit", 2, 2).mutate(mutant).unwrap());
        let report = own(&model, false);
        let mut expected: BTreeSet<&str> = core.iter().chain(limit.iter()).copied().collect();
        // The waker event is ignored in this configuration because of REAL-1
        expected.remove("INV3");
        assert_eq!(violated(&report), expected, "{mutant} on limit 2x2");
    }
}

/// Mutual exclusion does not follow from the invariants that the crate checks at run time
/// (`EntriesGuard::assert_invariant` checks invariant 2) or from its asserts: with the second
/// count check of `_unlock` gone, two guards for one key exist in a state in which invariant 2
/// holds and no assert has fired on the way.
#[test]
fn mutual_exclusion_breaks_without_invariant_2_or_an_assert_noticing() {
    let cfg = Config {
        armed: 0,
        ..Config::core(2, 1).mutate("MUT-A").unwrap()
    };
    let model = LockableModel::new(cfg).only(&[P_S1]);
    let report = own(&model, false);
    let (steps, trace) = &report.violations[P_S1];
    assert_eq!(*steps, 9);
    // Replay the trace with everything armed: nothing but S2 is violated before the last state.
    let armed = LockableModel::new(Config::core(2, 1).mutate("MUT-A").unwrap());
    let mut state = State::new();
    for action in trace.as_ref().unwrap() {
        assert_eq!(state.err, 0);
        for property in armed.properties() {
            if matches!(property.expectation, Expectation::Always)
                && property.name != P_S2
                && property.name != P_S1
            {
                assert!((property.condition)(&armed, &state), "{}", property.name);
            }
        }
        state = armed.next_state(&state, *action).unwrap();
    }
    assert_eq!(state.err, 0);
}
