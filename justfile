# Single executable source of truth for local development and CI.
set shell := ["bash", "-euo", "pipefail", "-c"]

# Prepend rustup proxy directory on NixOS and user cargo bin for cargo-dylint.
rust_env := 'PATH="$HOME/.cargo/bin:/run/current-system/sw/bin:$PATH"'
nightly_fmt_cmd := 'PATH="/run/current-system/sw/bin:$PATH" RUSTFMT="$(PATH="/run/current-system/sw/bin:$PATH" rustup which --toolchain nightly rustfmt)" rustup run nightly cargo fmt'
wasm_check_cmd := 'PATH="/run/current-system/sw/bin:$PATH" rustup run stable cargo check --target wasm32-unknown-unknown'
dylint_cmd := 'PATH="$HOME/.cargo/bin:/run/current-system/sw/bin:$PATH" cargo dylint'

# List available recipes.
default:
    @just --list

# Format the workspace with nightly rustfmt.
fmt:
    {{nightly_fmt_cmd}} --all

# Check workspace formatting with nightly rustfmt.
fmt-check:
    {{nightly_fmt_cmd}} --all -- --check

# Run Clippy across the workspace in a single pass.
clippy:
    {{rust_env}} cargo clippy --workspace --all-targets --all-features -- -D warnings

# Run custom workspace Dylint lints (pinned to nightly-2026-11-12 via tools/dylint).
dylint:
    @if [ -d tools/dylint ]; then \
        {{dylint_cmd}} --all --workspace; \
    else \
        echo "tools/dylint not present yet; skipping dylint."; \
    fi

# Run custom Dylint lint UI tests (pinned to nightly-2026-11-12 via tools/dylint).
dylint-test:
    @# Non-TTY stdout keeps compiletest_rs AutoColor from aborting under TERM=dumb.
    @if [ -d tools/dylint ]; then \
        (cd tools/dylint && {{rust_env}} cargo test -- --nocapture) | cat; \
    else \
        echo "tools/dylint not present yet; skipping dylint-test."; \
    fi

# Enforce the 6-crate dependency DAG and feature-isolation rules via cargo tree.
check-boundaries:
    #!/usr/bin/env bash
    set -euo pipefail
    export {{rust_env}}
    if ! ls crates/*/Cargo.toml >/dev/null 2>&1; then
        echo "No workspace crates present yet; skipping check-boundaries."
        exit 0
    fi
    fail=0
    has_pkg() { cargo metadata --no-deps --format-version 1 | jq -e --arg p "$1" '.packages[] | select(.name == $p)' >/dev/null 2>&1; }
    forbid_dep() {
        local pkg="$1" flags="$2" pattern="$3" msg="$4"
        if has_pkg "$pkg"; then
            local -a flag_arr=()
            if [ -n "$flags" ]; then
                read -r -a flag_arr <<< "$flags"
            fi
            local tree_out out
            tree_out="$(cargo tree -p "$pkg" "${flag_arr[@]}" --edges normal --prefix none)"
            out="$(printf '%s\n' "$tree_out" | grep -E "^(${pattern}) " || true)"
            if [ -n "$out" ]; then
                echo "BOUNDARY VIOLATION ($pkg $flags): $msg"
                echo "$out"
                fail=1
            fi
        fi
    }

    # milp-exact must have zero default dependencies (excluding itself).
    if has_pkg milp-exact; then
        exact_tree="$(cargo tree -p milp-exact --edges normal --depth 1 --prefix none)"
        exact_deps="$(printf '%s\n' "$exact_tree" | tail -n +2)"
        if [ -n "$exact_deps" ]; then
            echo "BOUNDARY VIOLATION (milp-exact): expected zero default dependencies, found:"
            echo "$exact_deps"
            fail=1
        fi
    fi

    # Keep heavy/optional crates out of core and default solver graphs.
    forbid_dep milp-core "" "num-bigint|flate2|serde|clap" "forbidden dependency leak into milp-core"
    forbid_dep milp-simplex "" "num-bigint|flate2|serde|clap" "forbidden dependency leak into milp-simplex"
    forbid_dep milp-format "" "clap" "clap must not leak into milp-format"
    forbid_dep milp "" "milp-format|serde|clap|tracing|num-bigint|flate2" "default milp features must exclude format/serde/clap/tracing/num-bigint/flate2"

    # No testkit or bench crate in normal deps of any published crate.
    for pub_crate in milp-exact milp-core milp-format milp-simplex milp milp-cli; do
        forbid_dep "$pub_crate" "--all-features" "milp-testkit|milp-bench" "unpublished helper crate must not be a normal dependency of $pub_crate"
    done

    # Optional module graph check when cargo-modules is installed.
    if command -v cargo-modules >/dev/null 2>&1; then
        for pub_crate in milp-exact milp-core milp-format milp-simplex milp; do
            if has_pkg "$pub_crate"; then
                cargo modules dependencies --package "$pub_crate" --no-externs --no-sysroot --no-fns >/dev/null
            fi
        done
    else
        echo "cargo-modules not installed; skipping optional module graph check."
    fi
    exit "$fail"

# Check all wasm32-compatible library crates with default features disabled.
wasm:
    #!/usr/bin/env bash
    set -euo pipefail
    for pkg in milp-exact milp-core milp-format milp-simplex milp; do
        if [ -f "crates/${pkg}/Cargo.toml" ]; then
            {{wasm_check_cmd}} -p "$pkg" --no-default-features
        else
            echo "crates/${pkg} not present yet; skipping."
        fi
    done

# Check or build the examples/wasm crate targeting wasm32-unknown-unknown.
wasm-demo:
    #!/usr/bin/env bash
    set -euo pipefail
    if [ ! -f examples/wasm/Cargo.toml ]; then
        echo "examples/wasm not present yet; skipping wasm-demo."
        exit 0
    fi
    if command -v wasm-pack >/dev/null 2>&1; then
        PATH="/run/current-system/sw/bin:$PATH" wasm-pack build examples/wasm --target web --out-dir pkg
    else
        {{wasm_check_cmd}} --manifest-path examples/wasm/Cargo.toml
    fi

# Enforce strict clean-room rules across the repository and recent commits.
check-clean-room base="":
    #!/usr/bin/env bash
    set -euo pipefail
    # Character classes prevent this script from matching its own patterns.
    solver_re='\b([g]urobi|[c]plex|[h]ighs|[s]cip|[c]bc|[g]lpk|[x]press|[m]osek|[s]oplex|[g]lop|[o]r-tools|[c]oin-or|[p]dlp)\b'
    agent_re='\b([a]nthropic|[o]penai|[c]laude|[c]odex|[g]emini|[c]hatgpt|[g]pt-[0-9]|[c]opilot)\b'
    path_re='(/[h]ome/|/[U]sers/|[C-Z]:\\[U]sers\\)'
    jargon_re='\b([a]rch-v2|[o]ption[ _-]a-(full|lite)|[w]t-0|r(1[1-9]|2[0-9]))\b'
    combined_re="(${solver_re}|${agent_re}|${path_re}|${jargon_re})"

    fail=0
    if rg -i -n --hidden \
        --glob '!.git/**' \
        --glob '!target/**' \
        --glob '!.direnv/**' \
        --glob '!scratch/**' \
        --glob '!**/target/**' \
        --glob '!examples/wasm/pkg/**' \
        --glob '!fuzz/artifacts/**' \
        --glob '!Cargo.lock' \
        --glob '!**/Cargo.lock' \
        -e "$combined_re" .; then
        echo "CLEAN-ROOM VIOLATION: forbidden term found in repository files."
        fail=1
    fi

    commit_range=""
    if [ -n "{{base}}" ]; then
        commit_range="{{base}}..HEAD"
    elif git rev-parse --verify origin/main >/dev/null 2>&1; then
        mb="$(git merge-base origin/main HEAD 2>/dev/null || true)"
        if [ -n "$mb" ]; then
            commit_range="${mb}..HEAD"
        fi
    fi

    if [ -n "$commit_range" ]; then
        log_out="$(git log --format='%h %s%n%b' "$commit_range" || true)"
        if [ -n "$log_out" ] && printf '%s\n' "$log_out" | rg -i -n -e "$combined_re"; then
            echo "CLEAN-ROOM VIOLATION: forbidden term found in commit messages (${commit_range})."
            fail=1
        fi
    fi
    exit "$fail"

# Check repository hygiene invariants.
check-hygiene:
    #!/usr/bin/env bash
    set -euo pipefail
    fail=0

    # No tracked MPS data files or proptest regression files.
    tracked_bad="$(git ls-files | grep -E '(\.mps(\.gz)?$|^proptest-regressions/|/proptest-regressions/)' || true)"
    if [ -n "$tracked_bad" ]; then
        echo "HYGIENE VIOLATION: forbidden tracked files:"
        echo "$tracked_bad"
        fail=1
    fi

    # Ban hardcoded proptest case counts/fixed seeds and unconditional debug_assert!(false).
    pat_re='(ProptestConfig::with_cases|RngSeed::Fixed|debug_assert!\s*\(\s*false\s*\))'
    if rg -n --glob '*.rs' --glob '!.git/**' --glob '!target/**' --glob '!scratch/**' --glob '!**/target/**' -e "$pat_re" . ; then
        echo "HYGIENE VIOLATION: banned test or assertion pattern found."
        fail=1
    fi

    # Ban silent try_from(...).unwrap_or* fallbacks in production src/.
    try_from_re='\b(usize|isize|u8|u16|u32|u64|u128|i8|i16|i32|i64|i128)::try_from\([^)]*\)\.unwrap_or'
    if rg -n --glob 'crates/*/src/**/*.rs' -e "$try_from_re" . ; then
        echo "HYGIENE VIOLATION: silent try_from(...).unwrap_or* fallback in src/ (use milp_core::util or return Result)."
        fail=1
    fi
    exit "$fail"

# Internal helper: run workspace or single-crate tests under a nextest profile (`fast` or `ci`).
_nextest profile="fast" crate="":
    @default_cases={{ if profile == "fast" { "32" } else { "128" } }}; \
    export PROPTEST_CASES="${PROPTEST_CASES:-$default_cases}"; \
    {{rust_env}} cargo nextest run {{ if crate == "" { "--workspace" } else { "-p " + crate } }} --all-features --profile {{profile}} --cargo-profile ci --no-tests=pass

# Run all tests for the workspace or a single crate under the `ci` nextest profile.
test crate="": (_nextest "ci" crate)

# Build rustdoc with warnings denied, including private items.
doc:
    {{rust_env}} RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --document-private-items --all-features

# Build all workspace examples.
examples:
    {{rust_env}} cargo build --workspace --examples --all-features

# Run cargo-deny security, license, ban, and source checks.
deny:
    {{rust_env}} cargo deny check

# Fast pre-commit verification loop.
fast: check-clean-room check-hygiene fmt-check clippy dylint dylint-test _nextest

# Full architectural, portability, documentation, and dependency checks.
verify: check-boundaries wasm doc deny

# Complete CI gate.
ci: fast verify test examples
