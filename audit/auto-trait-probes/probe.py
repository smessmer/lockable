#!/usr/bin/env python3
"""Compile probes for the auto traits of the futures that the async locking calls return.

Each probe is a test target of its own that asks one question, for example whether the future of
`try_lock_async` with a closure that owns an `Rc` is `Send`. A probe either compiles or it doesn't. A change
to the crate must not change that for any of them, unless it means to.

    probe.py run <lockable checkout> <work dir> [cargo arguments, for example --offline]
        Generates the probes into <work dir>/pkg, checks them against the checkout and writes
        <work dir>/results.tsv: probe, PASS or FAIL, error codes, number of errors, first error.
    probe.py compare <results.tsv> <results.tsv>
        Prints the probes whose result or first error differs. Exits with 1 if there are any.

`gen.py`, `gen_e.py` and `gen_f.py` say what the probes are.
"""
import collections
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

CARGO_TOML = """[package]
name = "probes"
version = "0.0.0"
edition = "2024"
publish = false

[dependencies]
lockable = {{ path = "{checkout}" }}
tokio = {{ version = "^1.45", features = ["sync", "time", "macros", "rt-multi-thread"] }}
futures = "^0.3"

[lib]
doctest = false
"""


def run(checkout, workdir, cargo_args):
    checkout = os.path.abspath(checkout)
    workdir = os.path.abspath(workdir)
    pkg = os.path.join(workdir, "pkg")
    if os.path.exists(pkg):
        shutil.rmtree(pkg)
    os.makedirs(os.path.join(pkg, "src"))
    with open(os.path.join(pkg, "src", "lib.rs"), "w"):
        pass
    with open(os.path.join(pkg, "Cargo.toml"), "w") as f:
        f.write(CARGO_TOML.format(checkout=checkout))
    # Start from the versions that the crate's lock file selects
    lock = os.path.join(checkout, "Cargo.lock")
    if os.path.exists(lock):
        shutil.copy(lock, os.path.join(pkg, "Cargo.lock"))
    for generator in ["gen.py", "gen_e.py", "gen_f.py"]:
        subprocess.run([sys.executable, os.path.join(HERE, generator), os.path.join(pkg, "tests")], check=True)

    env = dict(os.environ, CARGO_TARGET_DIR=os.path.join(workdir, "target"))
    command = ["cargo", "check", "--tests", "--keep-going", "--message-format=json"] + cargo_args
    with open(os.path.join(workdir, "cargo-stderr.txt"), "w") as stderr:
        cargo = subprocess.run(command, cwd=pkg, env=env, stdout=subprocess.PIPE, stderr=stderr, text=True)

    compiled = set()
    errors = collections.defaultdict(list)
    for line in cargo.stdout.splitlines():
        if not line.startswith("{"):
            continue
        message = json.loads(line)
        name = message.get("target", {}).get("name", "")
        if message.get("reason") == "compiler-artifact" and "test" in message["target"].get("kind", []):
            compiled.add(name)
        elif message.get("reason") == "compiler-message" and message["message"].get("level") == "error":
            text = message["message"].get("message", "")
            if not text.startswith("aborting due to"):
                code = (message["message"].get("code") or {}).get("code")
                errors[name].append((str(code), text.replace("\n", " ")[:300]))

    expected = sorted(name[: -len(".rs")] for name in os.listdir(os.path.join(pkg, "tests")))
    missing = [name for name in expected if name not in compiled and name not in errors]
    if missing:
        sys.exit(
            f"{len(missing)} probes were neither compiled nor rejected, for example {missing[0]}. "
            f"See {os.path.join(workdir, 'cargo-stderr.txt')}"
        )
    with open(os.path.join(workdir, "results.tsv"), "w") as f:
        for name in expected:
            if name in errors:
                codes = ",".join(sorted(set(code for code, _ in errors[name])))
                f.write(f"{name}\tFAIL\t{codes}\t{len(errors[name])}\t{errors[name][0][1]}\n")
            else:
                f.write(f"{name}\tPASS\t\t0\t\n")
    failed = sum(1 for name in expected if name in errors)
    print(f"{len(expected)} probes: {len(expected) - failed} compile, {failed} don't")


def load(path):
    results = {}
    with open(path) as f:
        for line in f:
            name, status, _codes, _count, first_error = line.rstrip("\n").split("\t")
            results[name] = (status, first_error)
    return results


def compare(path_a, path_b):
    a, b = load(path_a), load(path_b)
    different = [name for name in sorted(set(a) | set(b)) if a.get(name) != b.get(name)]
    print(f"{len(set(a) | set(b))} probes, {len(different)} differ")
    for name in different:
        print(f"  {name}\n    {a.get(name, ('MISSING', ''))}\n    {b.get(name, ('MISSING', ''))}")
    sys.exit(1 if different else 0)


if len(sys.argv) >= 4 and sys.argv[1] == "run":
    run(sys.argv[2], sys.argv[3], sys.argv[4:])
elif len(sys.argv) == 4 and sys.argv[1] == "compare":
    compare(sys.argv[2], sys.argv[3])
else:
    sys.exit(__doc__)
