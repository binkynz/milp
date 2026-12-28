# Developer and CI entry points. `just --list` shows every public recipe.

set shell := ["bash", "-euo", "pipefail", "-c"]
set script-interpreter := ["bash", "-euo", "pipefail"]

# On Linux, link with mold (else lld) when installed. Set RUSTFLAGS yourself to override.
fast_link := if os() == "linux" { ```
    for ld in mold lld; do
      if command -v "ld.$ld" >/dev/null; then
        echo "-C link-arg=-fuse-ld=$ld -C split-debuginfo=unpacked"
        break
      fi
    done
``` } else { "" }
export RUSTFLAGS := env("RUSTFLAGS", fast_link)

# Banned text. Character classes keep this file from matching itself.
paths := '/ho[m]e/|/Use[r]s/|(?i:c:[\\/]+users[\\/])|/tmp/ag[y]-solver'
ai := '(?i:cla[u]de-session:|cla[u]de\.ai/|anth[r]opic\.com|ope[n]ai\.com)'
jargon := '(?i:option a-(ful[l]|lit[e])|arc[h][/-]v2)'
solvers := '(?i:\b(gur[o]bi|cp[l]ex|xpr[e]ss|mos[e]k|hig[h]s|sc[i]p|sop[l]ex|pap[i]lo|zim[p]l|cb[c]|cl[p]|coi[n]-?or|gl[p]k|o[r]-?tools|qso[p]t(_ex)?|symp[h]ony|bon[m]in|cou[e]nne|ip[o]pt|cu[o]pt|cup[d]lp|pd[l]p|lin[d]o|kni[t]ro|bar[o]n|octe[r]act|co[p]t|mind[o]pt|mip[c]l|ec[o]s|clara[b]el|os[q]p|mino[t]aur|anti[g]one)\b)'
milestones := '\br(1[1-9]|2[0-9])([^-\w]|$)|(?i:\b(r[12][0-9]([a-z]+|-[a-z0-9-]+)|wt-[0-9]+)\b)'

[private]
default:
    @just --list --unsorted

# Inner loop: hygiene, format, clippy, and workspace tests without doctests
fast: check-clean-room check-hygiene fmt-check clippy _nextest

# Everything CI runs except TLA+, MSRV, and Nix
ci: check-clean-room check-hygiene fmt-check clippy check-features doc test check-package examples deny

# Unit, integration, and doc tests for one crate, or the whole workspace
[script]
test crate="": (_nextest crate)
    crate={{ quote(crate) }}
    if [ -z "$crate" ]; then
      cargo test --profile ci --workspace --all-features --doc
    elif cargo metadata --no-deps --format-version 1 \
      | jq -e --arg c "$crate" 'any(.packages[] | select(.name == $c) | .targets[]; .kind | index("lib"))' >/dev/null; then
      cargo test --profile ci -p "$crate" --all-features --doc
    fi

# nextest skips doctests, so `test` runs those separately.
[script]
_nextest crate="":
    crate={{ quote(crate) }}
    scope=(--workspace)
    if [ -n "$crate" ]; then scope=(-p "$crate"); fi
    if command -v cargo-nextest >/dev/null; then
      cargo nextest run --profile ci --cargo-profile ci "${scope[@]}" --all-features
    else
      cargo test --profile ci "${scope[@]}" --all-features --lib --bins --tests
    fi

# Format the workspace
fmt:
    cargo fmt --all

# Check formatting
fmt-check:
    cargo fmt --all --check

# Lint every target with warnings denied, and deny >100-line prod/bin/example functions
clippy:
    cargo clippy --workspace --all-targets --all-features -- -D warnings
    cargo clippy --workspace --lib --bins --examples --all-features -- -D clippy::too_many_lines

# Build rustdoc with warnings denied
doc:
    RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --document-private-items --all-features

# Licenses, advisories, bans, and sources
deny:
    cargo deny check

# List functions over 100 lines, longest first, with a total
[script]
lint-fns:
    out="$(cargo clippy --workspace --all-features --message-format short -- -W clippy::too_many_lines 2>&1)" \
      || { echo "$out" >&2; exit 1; }
    fns="$(sed -nE 's|^([^ ]+): warning: .*too many lines \(([0-9]+)/[0-9]+\).*|\2 \1|p' <<<"$out" | sort -u | sort -k1,1nr -k2)"
    if [ -n "$fns" ]; then echo "$fns"; fi
    echo "functions over 100 lines: $(grep -c . <<<"$fns" || true)"

# Crate boundaries, then each optional feature on its own
[script]
check-features: check-boundaries
    cargo metadata --no-deps --format-version 1 \
      | jq -r '.packages[] | select(any(.targets[]; .kind | index("lib"))) | ((.features | keys) - ["default"]) as $f | select($f != []) | [.name] + $f | join(" ")' \
      | while read -r crate features; do
          for feature in "" $features; do
            echo "==> $crate ${feature:-(no features)}"
            cargo check -p "$crate" --no-default-features ${feature:+--features "$feature"} </dev/null
          done
        done

# Forbidden dependency edges between workspace crates
[script]
check-boundaries:
    fail=0
    # forbid "<regex of crate names>" <cargo tree args>
    forbid() {
      local names="$1" hits; shift
      hits="$(cargo tree --locked --prefix none "$@" | awk '{print $1}' | sort -u)"
      hits="$(grep -xE "$names" <<<"$hits" || true)"
      if [ -n "$hits" ]; then echo "error: \`cargo tree $*\` must not contain:" $hits >&2; fail=1; fi
    }
    leaves='milp-presolve|milp-cuts|milp-sym|milp-heur|milp-cert'
    upper="$leaves|milp-search|milp-cli|milp-bench|milp-testkit"
    big='num-bigint|num-rational'

    deps="$(cargo tree --locked -p milp-exact -e normal)"
    if [ "$(wc -l <<<"$deps")" -ne 1 ]; then echo "error: milp-exact must have no default dependencies" >&2; fail=1; fi
    forbid "$big|milp-simplex|milp-format|milp-lp|milp-model|$upper" -e normal -p milp-core
    forbid "$big|milp-format|milp-lp|milp-model|$upper" -e normal -p milp-simplex
    forbid "milp-simplex|milp-lp|milp-model|$upper" -e normal -p milp-format
    forbid "flate2" -e normal -p milp-format --no-default-features --features vipr
    forbid "milp-format|milp-model|serde|flate2|clap|rayon|tokio|$upper" -e normal -p milp-lp
    forbid "milp-format|flate2|$upper" -e normal -p milp-model
    for leaf in ${leaves//|/ }; do
      others="$(tr '|' '\n' <<<"$leaves|milp-search" | grep -vx "$leaf" | paste -sd'|' -)"
      forbid "$others" -e normal -p "$leaf"
      forbid "$others" -e dev -p "$leaf"
    done
    forbid "flate2" -e normal -p milp-cert
    forbid "milp-format|flate2|serde|clap|rayon|tokio" -e normal -p milp
    forbid "proptest|milp-testkit|milp-bench" -e normal -p milp-cli
    forbid "milp-simplex" -e normal --depth 1 -p milp-cli
    for crate in $(just _published); do
      forbid "milp-testkit|milp-cli|milp-bench" -e normal -p "$crate"
    done
    exit "$fail"

_published:
    @cargo metadata --no-deps --format-version 1 | jq -r '.packages[] | select(.publish == null) | .name'

# No solver, vendor, or AI-tool names, local paths, or planning jargon in files or commits
[script]
check-clean-room range="":
    range={{ quote(range) }}
    fail=0
    ban() {
      local rc=0
      rg --no-config -n -e {{ quote(paths) }} -e {{ quote(ai) }} -e {{ quote(jargon) }} \
        -e {{ quote(solvers) }} -e {{ quote(milestones) }} "$@" || rc=$?
      case "$rc" in 0) fail=1 ;; 1) ;; *) exit "$rc" ;; esac
    }
    ban --hidden --glob '!.git' .
    if [ -z "$range" ] && base="$(git merge-base main HEAD 2>/dev/null)"; then range="$base..HEAD"; fi
    if [ -n "$range" ]; then
      log="$(git log --format='%h %B' "$range")"
      ban - <<<"$log"
    fi
    if [ "$fail" -ne 0 ]; then echo "error: clean-room violations above" >&2; fi
    exit "$fail"

# Tracked fixtures, TLA+ configs, wall-clock reads, and property-test overrides
[script]
check-hygiene:
    fail=0
    ban() {
      local why="$1" rc=0; shift
      rg --no-config -n "$@" || rc=$?
      case "$rc" in 0) echo "error: $why" >&2; fail=1 ;; 1) ;; *) exit "$rc" ;; esac
    }
    tracked="$(git ls-files)"
    ban "fixtures and proptest regressions must not be tracked" '\.mps(\.gz)?$|proptest-regressions' - <<<"$tracked"
    ban "property tests must honor PROPTEST_CASES" '\b(ProptestConfig::with_cases|RngSeed::Fixed)\s*\(' \
      -t rust -g '!crates/milp-testkit/src/**' crates fuzz
    ban "return a typed error instead of debug_assert!(false)" 'debug_assert!\s*\(\s*false\b' -t rust -g '**/src/**' crates
    ban "algorithmic crates must not read wall-clock time" '\b(Instant|SystemTime)::now\b' \
      -t rust -g '!**/tests/**' -g '!**/tests.rs' -g '!**/*_tests.rs' \
      crates/milp-{exact,simplex,lp,model,presolve,cuts,sym,heur,cert,search}/src
    shopt -s nullglob
    specs=(specs/*.tla)
    if [ "${#specs[@]}" -ne 5 ]; then echo "error: expected 5 TLA+ specs, found ${#specs[@]}" >&2; fail=1; fi
    for spec in "${specs[@]}"; do
      if [ ! -f "${spec%.tla}.cfg" ]; then echo "error: missing ${spec%.tla}.cfg" >&2; fail=1; fi
    done
    exit "$fail"

# Published tarballs must not contain MPS fixtures
[script]
check-package:
    for crate in $(just _published); do
      files="$(cargo package --list --locked --allow-dirty -p "$crate")"
      if grep -E '\.mps(\.gz)?$' <<<"$files"; then echo "error: $crate packages MPS fixtures" >&2; exit 1; fi
    done

# Build and run every example
[script]
examples:
    cargo build --profile ci --workspace --examples --all-features
    meta="$(cargo metadata --no-deps --format-version 1)"
    dir="$(jq -r .target_directory <<<"$meta")/ci/examples"
    for example in $(jq -r '.packages[].targets[] | select(.kind | index("example")) | .name' <<<"$meta"); do
      echo "==> $example"
      "$dir/$example" >/dev/null
    done

# Model-check every TLA+ spec with TLC
[script]
tla: check-hygiene
    if command -v tlc >/dev/null; then tlc=(tlc); else tlc=(nix shell nixpkgs#tlaplus -c tlc); fi
    work="$(mktemp -d)"
    trap 'rm -rf "$work"' EXIT
    for spec in specs/*.tla; do
      echo "==> $spec"
      "${tlc[@]}" -workers auto -metadir "$work" -config "${spec%.tla}.cfg" "$spec"
    done

# Build a release package tuned for x86-64-v3 (AVX2+FMA) into a separate target directory
[script]
build-v3 pkg="milp-cli":
    target="$(cargo metadata --no-deps --format-version 1 | jq -r .target_directory)/v3"
    RUSTFLAGS="${RUSTFLAGS:+$RUSTFLAGS }-C target-cpu=x86-64-v3" \
      cargo build --release --target-dir "$target" -p {{ quote(pkg) }}

# Fetch-free benchmark run diffed against the published baseline
[script]
canary:
    cargo build --release -p milp-bench --bin milp-bench
    target="$(cargo metadata --no-deps --format-version 1 | jq -r .target_directory)"
    mkdir -p "$target/canary"
    "$target/release/milp-bench" run --suite canary --raw-work-limit 200000 \
      --phases-out "$target/canary/phases.tsv" --out "$target/canary/canary.tsv"
    "$target/release/milp-bench" diff bench/baselines/canary.tsv "$target/canary/canary.tsv"
