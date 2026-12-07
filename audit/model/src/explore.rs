//! A plain breadth-first exploration of the model that keeps the whole state graph.
//!
//! stateright's own checkers are what CI is meant to run (see `tests/check.rs`). This explorer
//! exists for three things that they don't do:
//!
//! * It reports the *shortest* trace for every violated property in one pass. stateright's BFS
//!   keeps the last counterexample it sees for an `always` property, not the first, unless it is
//!   told to stop at the first failure of any property.
//! * It checks that from every reachable state a state is reachable in which nobody is active
//!   (`AG EF quiescent` in CTL), which is the model's notion of "no deadlock and no livelock
//!   that the clients can't get out of". stateright has `always`, `sometimes` and an `eventually`
//!   that is only sound on acyclic state graphs, and this model has cycles everywhere.
//! * It compares states for equality instead of 64-bit fingerprints, so its state counts are a
//!   cross-check of stateright's.

use crate::{Action, LockableModel, State};
use hashbrown::HashTable;
use stateright::{Expectation, Model, Representative};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// Explore one state per class of states that only differ in the names of actors and keys.
    /// Traces are only available without this.
    pub symmetry: bool,
    /// Check that a quiescent state stays reachable from every state.
    pub liveness: bool,
    /// Give up after this many states.
    pub max_states: usize,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            symmetry: false,
            liveness: true,
            max_states: 50_000_000,
        }
    }
}

#[derive(Debug, Default)]
pub struct Report {
    pub states: usize,
    pub transitions: usize,
    pub depth: usize,
    /// The exploration stopped at `max_states`.
    pub incomplete: bool,
    /// Violated `always` properties with the number of steps of the shortest counterexample and,
    /// without symmetry, the counterexample.
    pub violations: BTreeMap<&'static str, (usize, Option<Vec<Action>>)>,
    /// `sometimes` properties for which an example was found, with the length of the shortest one.
    pub witnesses: BTreeMap<&'static str, (usize, Option<Vec<Action>>)>,
    /// `sometimes` properties for which no example exists.
    pub unreachable: Vec<&'static str>,
    /// States without an event from which no quiescent state can be reached.
    pub traps: usize,
    /// The shortest way into such a state.
    pub trap: Option<(usize, Option<Vec<Action>>)>,
    /// States without an event in which no actor can do anything although somebody is active.
    pub stuck: usize,
    pub quiescent: usize,
}

impl Report {
    pub fn violated(&self, property: &str) -> bool {
        self.violations.contains_key(property)
    }
}

pub fn explore(model: &LockableModel, options: Options) -> Report {
    let hasher = ahash::RandomState::with_seeds(1, 2, 3, 4);
    let mut table: HashTable<u32> = HashTable::new();
    let mut states: Vec<State> = Vec::new();
    let mut parent: Vec<(u32, Action)> = Vec::new();
    let mut depth: Vec<u32> = Vec::new();
    // Successor lists in CSR form, filled in the order in which states are expanded (= by id)
    let mut succ_start: Vec<u32> = Vec::new();
    let mut succ: Vec<u32> = Vec::new();

    let properties = model.properties();
    let mut report = Report::default();
    let mut first_hit: Vec<Option<u32>> = vec![None; properties.len()];

    let canonical = |s: State| {
        if options.symmetry {
            s.representative()
        } else {
            s
        }
    };

    for init in model.init_states() {
        let init = canonical(init);
        let hash = hasher.hash_one(&init);
        if table
            .find(hash, |&id| states[id as usize] == init)
            .is_none()
        {
            let id = states.len() as u32;
            states.push(init);
            parent.push((
                u32::MAX,
                Action {
                    actor: 0,
                    act: crate::Act::Step,
                },
            ));
            depth.push(0);
            table.insert_unique(hash, id, |&id| hasher.hash_one(&states[id as usize]));
        }
    }

    let mut actions = Vec::new();
    let mut next = 0usize;
    while next < states.len() {
        let id = next as u32;
        next += 1;
        let state = states[id as usize].clone();
        for (i, property) in properties.iter().enumerate() {
            if first_hit[i].is_some() {
                continue;
            }
            let holds = (property.condition)(model, &state);
            let hit = match property.expectation {
                Expectation::Always => !holds,
                Expectation::Sometimes => holds,
                Expectation::Eventually => unreachable!("the model has no such properties"),
            };
            if hit {
                first_hit[i] = Some(id);
            }
        }
        succ_start.push(succ.len() as u32);
        actions.clear();
        model.actions(&state, &mut actions);
        if actions.is_empty() && state.err == 0 && !state.quiescent() {
            report.stuck += 1;
        }
        for &action in &actions {
            let Some(next_state) = model.next_state(&state, action) else {
                continue;
            };
            let next_state = canonical(next_state);
            let hash = hasher.hash_one(&next_state);
            let next_id = match table.find(hash, |&id| states[id as usize] == next_state) {
                Some(&next_id) => next_id,
                None => {
                    let next_id = states.len() as u32;
                    states.push(next_state);
                    parent.push((id, action));
                    depth.push(depth[id as usize] + 1);
                    table.insert_unique(hash, next_id, |&id| hasher.hash_one(&states[id as usize]));
                    next_id
                }
            };
            succ.push(next_id);
        }
        if states.len() > options.max_states {
            report.incomplete = true;
            break;
        }
    }
    succ_start.push(succ.len() as u32);

    report.states = states.len();
    report.transitions = succ.len();
    report.depth = depth.iter().copied().max().unwrap_or(0) as usize;
    report.quiescent = states.iter().filter(|s| s.quiescent()).count();

    let trace = |id: u32| -> Option<Vec<Action>> {
        if options.symmetry {
            return None;
        }
        let mut actions = Vec::new();
        let mut id = id;
        while parent[id as usize].0 != u32::MAX {
            actions.push(parent[id as usize].1);
            id = parent[id as usize].0;
        }
        actions.reverse();
        Some(actions)
    };

    for (i, property) in properties.iter().enumerate() {
        match (&property.expectation, first_hit[i]) {
            (Expectation::Always, Some(id)) => {
                report
                    .violations
                    .insert(property.name, (depth[id as usize] as usize, trace(id)));
            }
            (Expectation::Sometimes, Some(id)) => {
                report
                    .witnesses
                    .insert(property.name, (depth[id as usize] as usize, trace(id)));
            }
            (Expectation::Sometimes, None) => report.unreachable.push(property.name),
            _ => {}
        }
    }

    if options.liveness && !report.incomplete {
        // Backward reachability from the quiescent states over the reversed graph
        let n = states.len();
        let mut pred_count = vec![0u32; n + 1];
        for &to in &succ {
            pred_count[to as usize + 1] += 1;
        }
        for i in 0..n {
            pred_count[i + 1] += pred_count[i];
        }
        let pred_start = pred_count.clone();
        let mut fill = pred_start.clone();
        let mut pred = vec![0u32; succ.len()];
        for from in 0..n {
            for &to in &succ[succ_start[from] as usize..succ_start[from + 1] as usize] {
                pred[fill[to as usize] as usize] = from as u32;
                fill[to as usize] += 1;
            }
        }
        let mut can_reach = vec![false; n];
        let mut work: Vec<u32> = Vec::new();
        // A state with an event has no successors by construction. It is a violation of the
        // property of that event and gets reported as such, so it counts as a way out here:
        // otherwise every state that can only go on into the event would be reported again.
        for (id, state) in states.iter().enumerate() {
            if state.quiescent() || state.err != 0 {
                can_reach[id] = true;
                work.push(id as u32);
            }
        }
        while let Some(id) = work.pop() {
            for &from in
                &pred[pred_start[id as usize] as usize..pred_start[id as usize + 1] as usize]
            {
                if !can_reach[from as usize] {
                    can_reach[from as usize] = true;
                    work.push(from);
                }
            }
        }
        let mut best: Option<u32> = None;
        for id in 0..n {
            if !can_reach[id] && states[id].err == 0 {
                report.traps += 1;
                if best.is_none_or(|b| depth[id] < depth[b as usize]) {
                    best = Some(id as u32);
                }
            }
        }
        report.trap = best.map(|id| (depth[id as usize] as usize, trace(id)));
    }

    report
}
