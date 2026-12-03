#!/bin/bash
#
# This script generates the README.md file based on the rustdoc documentation of the crate.
#
# Note that this currently only supports the following types of links:
# - [Name](crate::...)
# - [Name], with a definition `[Name]: crate::...` on a `//!` line (not in a `cfg_attr`, which
#   cargo-rdme ignores)
#
set -e

cd "$(dirname "$0")"

# "cargo rdme" needs a nightly toolchain to resolve intralinks. It uses the one that
# `rustdoc-toolchain` in .cargo-rdme.toml names (see there for why we set it), or, without that
# setting, the one that cargo-rdme pins itself. Make sure that toolchain is installed.
TOOLCHAIN=""
if [ -f .cargo-rdme.toml ]; then
    TOOLCHAIN=$(sed -n 's/^rustdoc-toolchain *= *"\(.*\)"$/\1/p' .cargo-rdme.toml)
fi
if [ -n "$TOOLCHAIN" ]; then
    rustup toolchain install "$TOOLCHAIN" --profile minimal --no-self-update
else
    cargo rdme install-rust-toolchain-for-intralinks
fi

# Use "cargo rdme" to generate the README.md file
cargo rdme --force

echo Success
