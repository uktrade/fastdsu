#!/usr/bin/env just --justfile

# Unit testing
mod test 'tests/justfile'

# List all commands
default:
    just --list

# Reformat and lint
format:
    uv run ruff format .
    uv run ruff check . --fix
    uv run ruff format benchmarks/
    uv run ruff check benchmarks/ --fix
    uv run cargo fmt
    uv run cargo clippy --fix --allow-dirty --all-targets --all-features

# Run type checking
check *ARGS:
    uv run ty check --output-format concise {{ARGS}}
    uv run cargo check

# Run benchmarks
bench:
    uv run benchmarks/arrow.py
