#!/bin/bash

set -e
set -v

# Change the version together with `rustdoc-toolchain` in .cargo-rdme.toml (see there).
cargo install cargo-rdme --version 2.2.3 --locked
