#!/usr/bin/env python3
"""Runs examples/l7_fi.rs (from tests-panics-in-user-code.patch) for every combination of
map type, state, operation, kind of injected panic and the call it gets injected into,
and classifies what the map looks like afterwards.

usage: fault-injection-sweep.py <path to the l7_fi binary> <outfile> [nested]

With `nested`, each operation runs in a destructor while its thread unwinds from another panic."""
import subprocess, sys, itertools, concurrent.futures, collections, signal

BIN = sys.argv[1]
OUT = sys.argv[2]
NESTED = len(sys.argv) > 3 and sys.argv[3] == "nested"

MAPS = ["hash", "lru"]
OPS_MAP = [
    "bl1", "bl4", "bl1L", "bl4L", "tl1", "tl2", "tl4", "tl5", "tl1L", "tl2L", "tl4L",
    "al1", "al4", "al1L", "al4L", "tla1", "tla2", "tla4", "tla1L", "tla4L",
    "al2drop", "al5drop", "al2Ldrop", "lae", "laeD", "laeW", "leu", "keys",
    "rem1", "ins4", "ins1", "voiw4", "vecG", "dropG2", "dropG5", "dropW", "dropW5", "pollW", "pollW5",
]
OPS_OWNED = ["into", "intopartial", "dropmap"]
FAULTS = ["hash", "eq", "clone", "kdrop", "vdrop", "evict", "aevict", "evictmid", "waker", "wakerclone", "closure"]
MAXN = 80


def run(mapty, state, op, fault, n):
    args = [BIN, mapty, state, op, fault, str(n)] + (["nested"] if NESTED else [])
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=20)
    except subprocess.TimeoutExpired:
        return ("DRIVER_TIMEOUT", "", "", "")
    out = p.stdout
    lines = out.splitlines()
    opline = next((l for l in lines if l.startswith("op=")), "")
    post = next((l for l in lines if l.startswith("post=")), "")
    final = next((l for l in lines if l.startswith("final=")), "")
    extra = [l for l in lines if l.startswith("anomaly=")]
    if p.returncode < 0:
        cls = "ABORT(sig%d)" % (-p.returncode)
        if opline:
            cls += "_AFTER_OP"
        tail = " ; ".join(p.stderr.strip().splitlines()[-4:])
        return (cls, opline, post + " " + " ".join(extra), tail[:600])
    if p.returncode == 3:
        cls = "HANG_IN_OP" if not opline else "HANG_IN_POSTCHECK"
        tail = " ; ".join(p.stderr.strip().splitlines()[-3:])
        return (cls, opline, post, tail[:400])
    if p.returncode != 0:
        return ("EXIT%d" % p.returncode, opline, post, p.stderr[-300:])
    if extra:
        return ("ANOMALY_POISONED_DROP", opline, post + " " + " ".join(extra), final)
    fired = "fired=true" in opline
    if opline.startswith("op=OK"):
        if not fired:
            cls = "NOFIRE"
        elif post.startswith("post=CLEAN") or post.startswith("post=OWNED"):
            cls = "FIRED_BUT_OP_OK_CLEAN"
        elif post.startswith("post=POISONED"):
            cls = "FIRED_BUT_OP_OK_POISONED"
        else:
            cls = "FIRED_BUT_OP_OK_ANOMALY"
    else:
        if post.startswith("post=POISONED"):
            cls = "PANIC_POISONED"
        elif post.startswith("post=CLEAN"):
            cls = "PANIC_CONSISTENT"
        elif post.startswith("post=OWNED"):
            cls = "PANIC_OWNED"
        else:
            cls = "PANIC_ANOMALY"
        if not fired:
            cls += "_NOTFIRED"
    return (cls, opline, post, final)


def sweep_case(case):
    mapty, state, op, fault = case
    res = []
    base = run(mapty, state, op, "none", 0)
    res.append((0, base))
    for n in range(1, MAXN + 1):
        r = run(mapty, state, op, fault, n)
        res.append((n, r))
        if r[0] == "NOFIRE":
            break
    return case, res


cases = []
for mapty in MAPS:
    for state in ["s0", "s1", "s2"]:
        for op in OPS_MAP:
            if op == "leu" and mapty == "hash":
                continue
            for fault in FAULTS:
                cases.append((mapty, state, op, fault))
    for op in OPS_OWNED:
        for fault in FAULTS:
            cases.append((mapty, "s0", op, fault))

summary = collections.Counter()
with open(OUT, "w") as f, concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
    for case, res in ex.map(sweep_case, cases):
        mapty, state, op, fault = case
        base = res[0][1]
        for n, r in res[1:]:
            cls = r[0]
            note = ""
            if cls == "PANIC_CONSISTENT" and r[3] != base[3]:
                note = " DIFF_FROM_BASELINE(base %s)" % base[3]
            if cls == "FIRED_BUT_OP_OK_CLEAN" and r[3] != base[3]:
                note = " DIFF_FROM_BASELINE(base %s)" % base[3]
            summary[cls] += 1
            f.write("%s %s %-9s %-10s n=%-2d -> %s | %s | %s | %s%s\n" % (mapty, state, op, fault, n, cls, r[1], r[2], r[3], note))
        if base[0] != "NOFIRE":
            f.write("%s %s %-9s BASELINE -> %s | %s | %s | %s\n" % (mapty, state, op, base[0], base[1], base[2], base[3]))
            summary["BASELINE_" + base[0]] += 1
        f.flush()
    f.write("SUMMARY %s\n" % dict(summary))
print(dict(summary))
