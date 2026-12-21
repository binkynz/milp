#!/usr/bin/env bash
# Local mirror of .github/workflows/ci.yml.
# Usage:
#   ./scripts/ci.sh              # full local CI (hygiene, fmt, clippy, docs, nextest, boundaries, tarballs, examples, deny)
#   ./scripts/ci.sh --fast       # fast inner loop (hygiene, fmt, clippy, single workspace test pass)
#   ./scripts/ci.sh --docs-only  # hygiene + deduplicated rustdoc + optional-feature doctest matrix
#   ./scripts/ci.sh --with-tla   # also run `./scripts/tla.sh` (TLC model checking)
#   ./scripts/ci.sh --with-nix   # also run `nix flake check` at the end

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

FAST_ONLY=0
DOCS_ONLY=0
WITH_TLA=0
WITH_NIX=0
for arg in "$@"; do
  case "$arg" in
    --fast) FAST_ONLY=1 ;;
    --docs-only) DOCS_ONLY=1 ;;
    --with-tla) WITH_TLA=1 ;;
    --with-nix) WITH_NIX=1 ;;
    *)
      echo "usage: $0 [--fast | --docs-only] [--with-tla] [--with-nix]" >&2
      exit 2
      ;;
  esac
done

if [ "$FAST_ONLY" -eq 1 ] && [ "$DOCS_ONLY" -eq 1 ]; then
  echo "error: --fast and --docs-only cannot be combined" >&2
  exit 2
fi

PUBLISHED_CRATES=(
  milp-exact
  milp-core
  milp-format
  milp-simplex
  milp-lp
  milp-model
  milp-presolve
  milp-cuts
  milp-sym
  milp-heur
  milp-cert
  milp-search
  milp
)

step() {
  printf '\n==> %s\n' "$1"
}

check_hygiene() {
  step "Repository hygiene"
  if git ls-files | grep -Eq '\.(mps|mps\.gz)$'; then
    echo "error: tracked .mps/.mps.gz fixtures are forbidden in git" >&2
    exit 1
  fi
  diff -u README.md crates/milp/README.md
  python3 -m py_compile scripts/check_arch.py scripts/check_imports.py scripts/check_clean_room.py
  python3 scripts/check_imports.py
  python3 scripts/check_arch.py
  python3 scripts/check_clean_room.py
  if [ -n "${CI_COMMIT_RANGE:-}" ]; then
    python3 scripts/check_clean_room.py --commits "$CI_COMMIT_RANGE"
  elif git show-ref --verify --quiet refs/heads/main; then
    clean_base="$(git merge-base refs/heads/main HEAD)"
    if [ "$clean_base" != "$(git rev-parse HEAD)" ]; then
      python3 scripts/check_clean_room.py --commits "${clean_base}..HEAD"
    fi
  fi
  bash -n scripts/ci.sh
  bash -n scripts/dev.sh
  bash -n scripts/tla.sh

  shopt -s nullglob
  tla_specs=(specs/*.tla)
  if [ "${#tla_specs[@]}" -ne 5 ]; then
    echo "error: expected 5 TLA+ specifications under specs/, found ${#tla_specs[@]}" >&2
    exit 1
  fi
  for tla in "${tla_specs[@]}"; do
    cfg="specs/$(basename "$tla" .tla).cfg"
    if [ ! -f "$cfg" ]; then
      echo "error: missing TLC config $cfg for $tla" >&2
      exit 1
    fi
  done
  shopt -u nullglob
}

run_docs() {
  step "Rustdoc (workspace all features)"
  RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --document-private-items --all-features

  step "Doctests (workspace all features)"
  cargo test --workspace --doc --all-features

  step "Optional-feature check matrix"
  cargo metadata --no-deps --format-version 1 \
    | jq -r '.packages[] | select(any(.targets[]; .kind | index("lib") or index("proc-macro"))) | ((.features | keys) - ["default"]) as $feats | select(($feats | length) > 0) | [.name] + $feats | join(" ")' \
    | while read -r crate features; do
        for feature in "" $features; do
          echo "  -> $crate ${feature:-(no features)}"
          cargo check -p "$crate" --no-default-features ${feature:+--features "$feature"} </dev/null
        done
      done
}

run_tests() {
  step "Tests (profile.ci, workspace all-features)"
  if command -v cargo-nextest >/dev/null 2>&1; then
    cargo nextest run --profile ci --cargo-profile ci --workspace --all-features
  else
    echo "warning: cargo-nextest not installed; falling back to cargo test" >&2
    cargo test --profile ci --workspace --all-features
  fi
}

check_hygiene

if [ "$DOCS_ONLY" -eq 1 ]; then
  run_docs
  echo ""
  echo "ci.sh (--docs-only): PASS"
  exit 0
fi

step "Formatting"
cargo fmt --all --check

step "Clippy"
cargo clippy --workspace --all-targets --all-features -- -D warnings

if [ "$FAST_ONLY" -eq 1 ]; then
  run_tests
  echo ""
  echo "ci.sh (--fast): PASS"
  exit 0
fi

run_docs
run_tests

step "13-crate boundary assertions"
test "$(cargo tree -p milp-exact -e normal --locked | wc -l)" -eq 1
! cargo tree -p milp-core -e normal --locked | grep -Eq '\b(num-bigint|num-rational|milp-simplex|milp-format|milp-lp|milp-model|milp-presolve|milp-cuts|milp-sym|milp-heur|milp-cert|milp-search|milp-cli|milp-bench)\b'
! cargo tree -p milp-format --no-default-features --features vipr -e normal --locked | grep -Eq '\bflate2\b'
! cargo tree -p milp-format -e normal --locked | grep -Eq '\b(milp-simplex|milp-lp|milp-model|milp-presolve|milp-cuts|milp-sym|milp-heur|milp-cert|milp-search|milp-cli|milp-bench)\b'
! cargo tree -p milp-simplex -e normal --locked | grep -Eq '\b(num-bigint|num-rational|milp-format|milp-lp|milp-model|milp-presolve|milp-cuts|milp-sym|milp-heur|milp-cert|milp-search|milp-cli|milp-bench)\b'
! cargo tree -p milp-lp -e normal --locked | grep -Eq '\b(milp-format|milp-model|milp-presolve|milp-cuts|milp-sym|milp-heur|milp-cert|milp-search|serde|flate2|clap|rayon|tokio|milp-cli|milp-bench|milp-testkit)\b'
! cargo tree -p milp-model -e normal --locked | grep -Eq '\b(milp-format|flate2|milp-presolve|milp-cuts|milp-sym|milp-heur|milp-cert|milp-search|milp-cli|milp-bench)\b'
for leaf in milp-presolve milp-cuts milp-sym milp-heur milp-cert; do
  others="$(printf '%s\n' milp-presolve milp-cuts milp-sym milp-heur milp-cert milp-search | grep -vx "$leaf" | paste -sd'|' -)"
  ! cargo tree -p "$leaf" -e normal --locked | grep -Eq "\\b(${others})\\b"
  ! cargo tree -p "$leaf" -e dev --locked | grep -Eq "\\b(${others})\\b"
done
! cargo tree -p milp-cert -e normal --locked | grep -Eq '\bflate2\b'
! cargo tree -p milp -e normal --locked | grep -Eq '\b(milp-format|flate2|serde|clap|rayon|tokio|milp-cli|milp-bench)\b'
! cargo tree -p milp-cli -e normal --locked | grep -Eq '\b(proptest|milp-bench)\b'
! cargo tree -p milp-cli -e normal --depth 1 --locked | grep -Eq '\bmilp-simplex\b'
! cargo tree \
  -p milp-exact -p milp-core -p milp-format -p milp-simplex -p milp-lp \
  -p milp-model -p milp-presolve -p milp-cuts -p milp-sym -p milp-heur \
  -p milp-cert -p milp-search -p milp \
  -e normal --locked | grep -Eq '\b(milp-testkit|milp-cli|milp-bench)\b'

step "Published crate tarball hygiene"
for crate in "${PUBLISHED_CRATES[@]}"; do
  if cargo package --list --locked --allow-dirty -p "$crate" | grep -Eq '\.(mps|mps\.gz)$'; then
    echo "error: $crate tarball contains .mps/.mps.gz fixtures" >&2
    exit 1
  fi
done

step "Curated examples (build once, run all)"
cargo build --profile ci --examples --all-features
target_dir="$(cargo metadata --no-deps --format-version 1 | jq -r '.target_directory')"
ex_dir="${target_dir}/ci/examples"
for ex in \
  exact_linear problem_and_clock incremental certificates \
  mps_round_trip vipr_verify solve_levels \
  indicators multi_objective incremental_lp parallel \
  lazy_constraints vipr_proof mps_solve; do
  "${ex_dir}/${ex}" >/dev/null
done
cargo run --profile ci -p milp-simplex --example simplex_quickstart >/dev/null
cargo run --profile ci -p milp --all-features --example quickstart >/dev/null

step "cargo-deny"
if command -v cargo-deny >/dev/null 2>&1; then
  cargo deny check
else
  echo "skipping cargo-deny (not installed in PATH; available via 'nix develop')"
fi

if [ "$WITH_TLA" -eq 1 ]; then
  step "TLA+ model checking"
  ./scripts/tla.sh
fi

if [ "$WITH_NIX" -eq 1 ]; then
  step "Nix flake check"
  nix flake check
fi

echo ""
echo "ci.sh: PASS"
