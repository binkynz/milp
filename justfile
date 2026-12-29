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
        {{dylint_cmd}} --all --workspace -- --all-features; \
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

# Check wasm32 SIMD128 compilation with opt-in safe SIMD kernels enabled (no relaxed-simd).
wasm-simd:
    #!/usr/bin/env bash
    set -euo pipefail
    RUSTFLAGS="-C target-feature=+simd128" {{wasm_check_cmd}} -p milp-core --no-default-features --features simd
    RUSTFLAGS="-C target-feature=+simd128" {{wasm_check_cmd}} -p milp-simplex --no-default-features --features simd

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
        --glob '!.git' \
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

    # Production-file LOC ratchet (warn > 650, fail > 800 outside temporary allowlist).
    if ! python3 - <<'PY'
    import pathlib, re, sys

    warn_limit = 650
    hard_limit = 800
    allowlist = set()

    def count_braces(text: str, state: dict) -> tuple[int, int]:
        """Count non-comment, non-string `{` and `}` characters in one line."""
        opens = 0
        closes = 0
        i = 0
        n = len(text)
        while i < n:
            if state["block_comment"] > 0:
                if text.startswith("/*", i):
                    state["block_comment"] += 1
                    i += 2
                elif text.startswith("*/", i):
                    state["block_comment"] -= 1
                    i += 2
                else:
                    i += 1
                continue
            if state["raw_hashes"] is not None:
                closing = '"' + "#" * state["raw_hashes"]
                if text.startswith(closing, i):
                    i += len(closing)
                    state["raw_hashes"] = None
                else:
                    i += 1
                continue
            if state["in_str"]:
                if text[i] == "\\":
                    i += 2
                elif text[i] == '"':
                    state["in_str"] = False
                    i += 1
                else:
                    i += 1
                continue
            if text.startswith("//", i):
                break
            if text.startswith("/*", i):
                state["block_comment"] += 1
                i += 2
                continue
            if text[i] == "r" and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")):
                k = i + 1
                while k < n and text[k] == "#":
                    k += 1
                if k < n and text[k] == '"':
                    state["raw_hashes"] = k - i - 1
                    i = k + 1
                    continue
            if text[i] == '"':
                state["in_str"] = True
                i += 1
                continue
            if text[i] == "'":
                if i + 2 < n and text[i + 1] == "\\":
                    end_q = text.find("'", i + 2)
                    if end_q != -1 and end_q - i <= 10:
                        i = end_q + 1
                        continue
                elif i + 2 < n and text[i + 2] == "'":
                    i += 3
                    continue
            if text[i] == "{":
                opens += 1
            elif text[i] == "}":
                closes += 1
            i += 1
        return opens, closes

    def skip_attr_and_trivia(lines: list[str], idx: int) -> int:
        """Advance past blank lines, comments, and (possibly multi-line) `#[...]` attributes."""
        n = len(lines)
        bracket_depth = 0
        block_depth = 0
        while idx < n:
            s = lines[idx].strip()
            if block_depth > 0:
                block_depth += s.count("/*") - s.count("*/")
                idx += 1
                continue
            if bracket_depth > 0:
                bracket_depth += s.count("[") - s.count("]")
                idx += 1
                continue
            if not s or s.startswith("//"):
                idx += 1
                continue
            if s.startswith("/*"):
                block_depth += s.count("/*") - s.count("*/")
                idx += 1
                continue
            if s.startswith("#["):
                bracket_depth += s.count("[") - s.count("]")
                idx += 1
                continue
            break
        return idx

    def prod_loc(path: pathlib.Path) -> int:
        lines = path.read_text(encoding="utf-8").splitlines()
        n = len(lines)
        test_lines = 0
        i = 0
        mod_re = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+\w+\b")
        cfg_re = re.compile(r"^\s*#\[cfg\(test\)\](.*)$")
        while i < n:
            m = cfg_re.match(lines[i])
            if not m:
                i += 1
                continue
            rest = m.group(1).strip()
            if rest:
                mod_line = i
                mod_text = rest
            else:
                mod_line = skip_attr_and_trivia(lines, i + 1)
                if mod_line >= n:
                    break
                mod_text = lines[mod_line]
            if not mod_re.match(mod_text):
                i += 1
                continue
            brace_line = mod_line
            if "{" not in mod_text:
                if ";" in mod_text:
                    i = mod_line + 1
                    continue
                next_line = skip_attr_and_trivia(lines, mod_line + 1)
                if next_line < n and lines[next_line].lstrip().startswith("{"):
                    brace_line = next_line
                else:
                    i = mod_line + 1
                    continue
            state = {"block_comment": 0, "raw_hashes": None, "in_str": False}
            depth = 0
            started = False
            j = brace_line
            while j < n:
                slice_text = mod_text if (j == mod_line and rest) else lines[j]
                opens, closes = count_braces(slice_text, state)
                if opens > 0:
                    started = True
                depth += opens - closes
                if started and depth <= 0:
                    break
                j += 1
            if started and depth <= 0:
                test_lines += j - i + 1
                i = j + 1
            else:
                i = mod_line + 1
        return n - test_lines

    seen_allowlisted = set()
    failed = False
    for base in ("crates", "dev"):
        for p in sorted(pathlib.Path(base).glob("*/src/**/*.rs")):
            rel = p.as_posix()
            if "tests" in p.parts or p.name in {"tests.rs", "fixtures.rs"}:
                continue
            loc = prod_loc(p)
            if loc > warn_limit:
                print(f"WARN: prod file > {warn_limit} LOC: {rel} ({loc} LOC)")
            if rel in allowlist:
                seen_allowlisted.add(rel)
                if loc <= hard_limit:
                    print(f"HYGIENE VIOLATION: allowlisted file is now <= {hard_limit} LOC ({loc}); remove from allowlist: {rel}")
                    failed = True
            elif loc > hard_limit:
                print(f"HYGIENE VIOLATION: prod file > {hard_limit} LOC ({loc}): {rel}")
                failed = True

    for rel in sorted(allowlist - seen_allowlisted):
        print(f"HYGIENE VIOLATION: allowlisted file is missing; remove from allowlist: {rel}")
        failed = True

    sys.exit(1 if failed else 0)
    PY
    then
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
