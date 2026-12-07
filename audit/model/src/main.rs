//! Command line front end of the model. `cargo run --release -- help` lists the commands.

use lockable_model::explore::{self, Options};
use lockable_model::*;
use stateright::{Checker, Expectation, HasDiscoveries, Model};
use std::collections::BTreeMap;
use std::time::Instant;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Engine {
    /// stateright, breadth first
    Bfs,
    /// stateright, depth first
    Dfs,
    /// stateright, depth first with symmetry reduction
    Sym,
    /// `explore.rs`, breadth first on full states, with the liveness check
    Own,
    /// `explore.rs` with symmetry reduction
    OwnSym,
}

struct Outcome {
    unique: usize,
    generated: usize,
    depth: usize,
    secs: f64,
    /// Violated `always` properties, each with a counterexample if the engine has one
    violations: BTreeMap<&'static str, Option<Vec<Action>>>,
    /// `sometimes` properties without an example
    unreachable: Vec<&'static str>,
    /// Only `Own`/`OwnSym`: `sometimes` properties with the length of the shortest example
    witnesses: Vec<(&'static str, usize)>,
    /// Only `Own`/`OwnSym`: states from which nobody can get back to a quiescent state, shortest way in
    traps: Option<(usize, Option<Vec<Action>>)>,
    stuck: usize,
    incomplete: bool,
}

fn run(
    model: &LockableModel,
    engine: Engine,
    threads: usize,
    stop_at_first_failure: bool,
) -> Outcome {
    let start = Instant::now();
    match engine {
        Engine::Bfs | Engine::Dfs | Engine::Sym => {
            let mut builder = model.clone().checker().threads(threads);
            if stop_at_first_failure {
                builder = builder.finish_when(HasDiscoveries::AnyFailures);
            }
            let checker = match engine {
                Engine::Bfs => Box::new(builder.spawn_bfs().join()) as Box<dyn CheckerDyn>,
                Engine::Dfs => Box::new(builder.spawn_dfs().join()),
                Engine::Sym => Box::new(builder.symmetry().spawn_dfs().join()),
                _ => unreachable!(),
            };
            let secs = start.elapsed().as_secs_f64();
            let discoveries = checker.discovered();
            let mut violations = BTreeMap::new();
            let mut unreachable = Vec::new();
            for property in model.properties() {
                let found = discoveries.get(property.name);
                match property.expectation {
                    Expectation::Always | Expectation::Eventually => {
                        if let Some(actions) = found {
                            violations.insert(property.name, Some(actions.clone()));
                        }
                    }
                    Expectation::Sometimes => {
                        if found.is_none() {
                            unreachable.push(property.name);
                        }
                    }
                }
            }
            Outcome {
                unique: checker.unique(),
                generated: checker.generated(),
                depth: checker.depth(),
                secs,
                violations,
                unreachable,
                witnesses: Vec::new(),
                traps: None,
                stuck: 0,
                incomplete: false,
            }
        }
        Engine::Own | Engine::OwnSym => {
            let report = explore::explore(
                model,
                Options {
                    symmetry: engine == Engine::OwnSym,
                    ..Options::default()
                },
            );
            let secs = start.elapsed().as_secs_f64();
            Outcome {
                unique: report.states,
                generated: report.transitions,
                depth: report.depth,
                secs,
                violations: report
                    .violations
                    .into_iter()
                    .map(|(name, (_len, trace))| (name, trace))
                    .collect(),
                unreachable: report.unreachable,
                witnesses: report
                    .witnesses
                    .iter()
                    .map(|(name, (len, _))| (*name, *len))
                    .collect(),
                traps: if report.traps > 0 {
                    report.trap.map(|(_len, trace)| (report.traps, trace))
                } else {
                    None
                },
                stuck: report.stuck,
                incomplete: report.incomplete,
            }
        }
    }
}

/// The part of a stateright checker that this program uses, without the type of the checker.
trait CheckerDyn {
    fn unique(&self) -> usize;
    fn generated(&self) -> usize;
    fn depth(&self) -> usize;
    fn discovered(&self) -> BTreeMap<&'static str, Vec<Action>>;
}

impl<C: Checker<LockableModel>> CheckerDyn for C {
    fn unique(&self) -> usize {
        self.unique_state_count()
    }
    fn generated(&self) -> usize {
        self.state_count()
    }
    fn depth(&self) -> usize {
        self.max_depth()
    }
    fn discovered(&self) -> BTreeMap<&'static str, Vec<Action>> {
        self.discoveries()
            .into_iter()
            .map(|(name, path)| (name, path.into_actions()))
            .collect()
    }
}

fn describe(cfg: &Config) -> String {
    let mut parts = vec![format!("{} actors, {} keys", cfg.actors, cfg.keys)];
    let mut features = vec!["lock/unlock/insert/remove"];
    if cfg.cancel {
        features.push("cancel");
    }
    if cfg.try_lock {
        features.push("try_lock");
    }
    if cfg.stream {
        features.push("stream");
    }
    if cfg.scan {
        features.push("LRU scan");
    }
    if cfg.limit.is_some() {
        features.push("SoftLimit(1)");
    }
    if cfg.key_clone_panics {
        features.push("K::clone panics");
    }
    parts.push(features.join("+"));
    parts.join(", ")
}

fn print_outcome(model: &LockableModel, outcome: &Outcome, traces: bool) {
    println!(
        "    states: {} unique, {} generated, depth {}, {:.2}s{}",
        outcome.unique,
        outcome.generated,
        outcome.depth,
        outcome.secs,
        if outcome.incomplete {
            "  INCOMPLETE"
        } else {
            ""
        }
    );
    for (name, trace) in &outcome.violations {
        match trace {
            Some(trace) => println!("    VIOLATED: {name}  ({} steps)", trace.len()),
            None => println!("    VIOLATED: {name}"),
        }
        if traces && let Some(trace) = trace {
            print!("{}", indent(&fmt_trace(model, trace), 8));
        }
    }
    for name in &outcome.unreachable {
        println!("    NOT REACHABLE (the model is too weak): {name}");
    }
    if traces {
        for (name, len) in &outcome.witnesses {
            println!("    reachable in {len} steps: {name}");
        }
    }
    if let Some((count, trace)) = &outcome.traps {
        println!("    NO WAY BACK to a quiescent state from {count} states");
        if traces && let Some(trace) = trace {
            print!("{}", indent(&fmt_trace(model, trace), 8));
        }
    }
    if outcome.stuck > 0 {
        println!(
            "    {} states in which nobody can do anything",
            outcome.stuck
        );
    }
}

fn indent(text: &str, by: usize) -> String {
    text.lines()
        .map(|line| format!("{}{line}\n", " ".repeat(by)))
        .collect()
}

fn arg_value<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter()
        .position(|arg| arg == name)
        .and_then(|i| args.get(i + 1))
        .map(String::as_str)
}

fn parse_engine(args: &[String], default: Engine) -> Engine {
    match arg_value(args, "--engine") {
        None => default,
        Some("bfs") => Engine::Bfs,
        Some("dfs") => Engine::Dfs,
        Some("sym") => Engine::Sym,
        Some("own") => Engine::Own,
        Some("own-sym") => Engine::OwnSym,
        Some(other) => panic!("unknown engine {other}"),
    }
}

fn cmd_check(args: &[String]) -> bool {
    let name = args.first().map(String::as_str).unwrap_or("core");
    let actors: usize = args.get(1).map_or(2, |a| a.parse().expect("actors"));
    let keys: usize = args.get(2).map_or(1, |a| a.parse().expect("keys"));
    let mut cfg = Config::by_name(name, actors, keys).expect("config: base|core|scan|limit|full");
    if let Some(mutant) = arg_value(args, "--mutant") {
        cfg = cfg.mutate(mutant).expect("unknown mutant");
    }
    if args.iter().any(|arg| arg == "--no-collapse") {
        cfg.collapse = false;
    }
    if args.iter().any(|arg| arg == "--ignore-inv3") {
        cfg.armed &= !EV_WAKE_UNDER_ENTRIES;
    }
    if args.iter().any(|arg| arg == "--ignore-events") {
        cfg.armed = 0;
    }
    let engine = parse_engine(args, Engine::Own);
    let threads: usize = arg_value(args, "--threads").map_or(1, |t| t.parse().expect("threads"));
    let traces = !args.iter().any(|arg| arg == "--no-traces");
    let model = LockableModel::new(cfg);
    println!(
        "{name}: {}  [engine {engine:?}, {threads} thread(s)]",
        describe(&model.cfg)
    );
    let outcome = run(&model, engine, threads, false);
    print_outcome(&model, &outcome, traces);
    outcome.violations.is_empty() && outcome.unreachable.is_empty() && outcome.traps.is_none()
}

/// What each change of the protocol breaks: the unmodified protocol and every mutant on small
/// configurations, with the length of the shortest counterexample for each property.
/// `check <config> <actors> <keys> --mutant NAME` prints the counterexamples themselves.
fn cmd_matrix(_args: &[String]) -> bool {
    let configs: Vec<(&str, usize, usize)> = vec![
        ("core", 2, 1),
        ("core", 3, 1),
        ("core", 2, 2),
        ("scan", 2, 2),
        ("limit", 2, 2),
    ];
    // Twice: with the events armed (an event ends the path), and with the events ignored,
    // which shows what else goes wrong on the paths behind an event.
    let modes = [("events end the path", EV_ALL), ("events ignored", 0)];
    let mut baseline: BTreeMap<(usize, u16), Vec<String>> = BTreeMap::new();
    let mut ok = true;
    let mutants: Vec<&str> = std::iter::once("none")
        .chain(Config::MUTANTS)
        .chain(std::iter::once("REAL-2"))
        .collect();
    for mutant in mutants {
        println!("=== {mutant} ===");
        let mut detected = false;
        for (index, &(name, actors, keys)) in configs.iter().enumerate() {
            for (label, armed) in modes {
                let mut cfg = Config::by_name(name, actors, keys)
                    .unwrap()
                    .mutate(mutant)
                    .unwrap();
                cfg.armed = armed;
                let model = LockableModel::new(cfg);
                let start = Instant::now();
                let report = explore::explore(
                    &model,
                    Options {
                        max_states: 4_000_000,
                        ..Options::default()
                    },
                );
                let secs = start.elapsed().as_secs_f64();
                let mut names: Vec<String> = report
                    .violations
                    .keys()
                    .map(|name| short(name).to_string())
                    .collect();
                let mut broken: Vec<String> = report
                    .violations
                    .iter()
                    .map(|(name, (len, _))| format!("{} ({len})", short(name)))
                    .collect();
                if report.traps > 0 {
                    names.push("LIVE".to_string());
                    broken.push(format!(
                        "LIVE ({}; {} states)",
                        report.trap.as_ref().map_or(0, |(len, _)| *len),
                        report.traps
                    ));
                }
                if mutant == "none" {
                    baseline.insert((index, armed), names);
                } else {
                    let known = &baseline[&(index, armed)];
                    let new = names.iter().any(|name| !known.contains(name));
                    detected |= new;
                    if !known.is_empty() {
                        broken.push(format!("[unmodified: {}]", known.join(", ")));
                    }
                }
                println!(
                    "  {name} {actors}x{keys}, {label}: {} states{}, {secs:.2}s: {}",
                    report.states,
                    if report.incomplete { " (gave up)" } else { "" },
                    if broken.is_empty() {
                        "nothing".to_string()
                    } else {
                        broken.join(", ")
                    }
                );
            }
        }
        if mutant != "none" && !detected {
            println!("  NOT DETECTED");
            ok = false;
        }
    }
    ok
}

fn short(name: &str) -> &str {
    name.split(' ').next().unwrap_or(name)
}

/// State counts and run times of the unmodified protocol for a range of configurations and engines.
fn cmd_table(args: &[String]) -> bool {
    let big = args.iter().any(|arg| arg == "--big");
    let mut configs: Vec<(&str, usize, usize)> = vec![
        ("base", 2, 1),
        ("base", 3, 1),
        ("base", 2, 2),
        ("core", 2, 1),
        ("core", 3, 1),
        ("core", 2, 2),
        ("scan", 2, 1),
        ("scan", 2, 2),
        ("limit", 2, 2),
        ("full", 2, 2),
    ];
    if big {
        configs.extend([
            ("base", 3, 2),
            ("core", 4, 1),
            ("core", 3, 2),
            ("scan", 3, 2),
            ("limit", 3, 2),
            ("full", 3, 2),
        ]);
    }
    let engines: Vec<Engine> = match arg_value(args, "--engine") {
        Some(_) => vec![parse_engine(args, Engine::Own)],
        None => vec![Engine::Own, Engine::OwnSym, Engine::Bfs, Engine::Sym],
    };
    let threads: usize = arg_value(args, "--threads").map_or(1, |t| t.parse().expect("threads"));
    let mut ok = true;
    for (name, actors, keys) in configs {
        let mut cfg = Config::by_name(name, actors, keys).unwrap();
        // The scans call wakers under `entries` (the TODO at invariant 3). That is checked on its
        // own; here the event is ignored so that the paths behind it get explored too.
        cfg.armed &= !EV_WAKE_UNDER_ENTRIES;
        let model = LockableModel::new(cfg);
        println!("{name} {actors}x{keys}: {}", describe(&model.cfg));
        for &engine in &engines {
            let outcome = run(&model, engine, threads, false);
            let verdict = if outcome.violations.is_empty()
                && outcome.unreachable.is_empty()
                && outcome.traps.is_none()
            {
                "ok"
            } else {
                ok = false;
                "FAILED"
            };
            println!(
                "    {:<7} {:>10} unique {:>11} generated  depth {:>3}  {:>7.2}s  {verdict}",
                format!("{engine:?}"),
                outcome.unique,
                outcome.generated,
                outcome.depth,
                outcome.secs
            );
            if verdict != "ok" {
                print_outcome(&model, &outcome, false);
            }
        }
    }
    ok
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let ok = match args.first().map(String::as_str) {
        Some("check") => cmd_check(&args[1..]),
        Some("matrix") => cmd_matrix(&args[1..]),
        Some("table") => cmd_table(&args[1..]),
        _ => {
            println!(
                "usage:
  lockable-model check <base|core|scan|limit|full> <actors> <keys> [--mutant NAME] [--engine own|own-sym|bfs|dfs|sym]
                       [--threads N] [--ignore-inv3] [--ignore-events] [--no-collapse] [--no-traces]
  lockable-model matrix                what each change of the protocol breaks
  lockable-model table [--big] [--engine E] [--threads N]    state counts and run times

mutants: {} REAL-2",
                Config::MUTANTS.join(" ")
            );
            true
        }
    };
    if !ok {
        std::process::exit(1);
    }
}
