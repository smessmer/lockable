#!/bin/bash
# usage: runkani.sh <harness> <timeout_s>
# Env: KANI_EXTRA (e.g. "-Z async-lib"), KANI_BIN (dir containing cargo-kani), KANI_HOME.
# Example:
#   KANI_EXTRA="-Z async-lib" RUSTFLAGS="-Zcrate-attr=feature(never_type)" ./runkani.sh proofs::lockable_async_sequential 900
D=$(cd "$(dirname "$0")" && pwd)
[ -n "$KANI_BIN" ] && export PATH=$KANI_BIN:$PATH
cd "$D"
start=$(date +%s)
timeout --kill-after=10 "$2" cargo kani --harness "$1" --exact $KANI_EXTRA > "$D/$1.log" 2>&1
rc=$?
end=$(date +%s)
echo "harness $1 rc=$rc secs=$((end-start))" | tee -a "$D/$1.log"
