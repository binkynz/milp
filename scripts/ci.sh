#!/usr/bin/env bash
# Local mirror of .github/workflows/ci.yml.
# Usage:
#   ./scripts/ci.sh              # full local CI (hygiene, fmt, clippy, docs, nextest, boundaries, examples, deny)
#   ./scripts/ci.sh --docs-only  # hygiene + rustdoc + per-feature doctests only
#   ./scripts/ci.sh --with-tla   # also run `./scripts/tla.sh` (TLC model checking)
#   ./scripts/ci.sh --with-nix   # also run `nix flake check` at the end

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

DOCS_ONLY=0
WITH_TLA=0
WITH_NIX=0
for arg in "$@"; do
  case "$arg" in
    --docs-only) DOCS_ONLY=1 ;;
    --with-tla) WITH_TLA=1 ;;
    --with-nix) WITH_NIX=1 ;;
    *)
      echo "usage: $0 [--docs-only] [--with-tla] [--with-nix]" >&2
      exit 2
      ;;
  esac
done

PUBLISHED_CRATES=(
  milp-exact
  milp-core
  milp-simplex
  milp-format
  milp-lp
  milp-presolve
  milp-cuts
  milp-mip
  milp
)

step() {
  printf '\n==> %s\n' "$1"
}

step "Repository hygiene"
if [ -d docs ]; then
  echo "error: docs/ directory is forbidden; document modules with //! rustdoc" >&2
  exit 1
fi
if [ -d crates/milp-search ]; then
  echo "error: crates/milp-search must remain deleted" >&2
  exit 1
fi
if git ls-files | grep -Eq '\.(mps|mps\.gz)$'; then
  echo "error: tracked .mps/.mps.gz fixtures are forbidden in git" >&2
  exit 1
fi
diff -u README.md crates/milp/README.md
bash -n scripts/tla.sh
shopt -s nullglob
tla_specs=(specs/*.tla)
if [ "${#tla_specs[@]}" -eq 0 ]; then
  echo "error: expected TLA+ specifications under specs/" >&2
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

run_docs() {
  step "Rustdoc (all features)"
  RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --all-features

  step "Rustdoc (private items)"
  RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --all-features --document-private-items

  step "Doctests (workspace all features)"
  cargo test --workspace --doc --all-features

  step "Rustdoc and doctests per crate and feature"
  cargo metadata --no-deps --format-version 1 \
    | jq -r '.packages[] | select(any(.targets[]; .kind | index("lib") or index("proc-macro"))) | [.name] + (.features | keys - ["default"]) | join(" ")' \
    | while read -r crate features; do
        for feature in "" $features; do
          echo "  -> $crate ${feature:-(no features)}"
          RUSTDOCFLAGS="-D warnings" cargo doc -p "$crate" --no-deps --no-default-features ${feature:+--features "$feature"} </dev/null
          cargo test -p "$crate" --doc --no-default-features ${feature:+--features "$feature"} </dev/null
        done
      done
}

if [ "$DOCS_ONLY" -eq 1 ]; then
  run_docs
  echo "ci.sh (--docs-only): PASS"
  exit 0
fi

step "Formatting"
cargo fmt --all --check

step "Clippy"
cargo clippy --workspace --all-targets --all-features -- -D warnings

run_docs

step "Tests (profile.ci, workspace all-features)"
if command -v cargo-nextest >/dev/null 2>&1; then
  cargo nextest run --profile ci --cargo-profile ci --workspace --all-features
  step "Tests (profile.ci, published crate defaults)"
  cargo nextest run --profile ci --cargo-profile ci \
    -p milp-exact -p milp-core -p milp-simplex -p milp-format -p milp-lp -p milp-presolve -p milp-cuts -p milp-mip -p milp
else
  echo "warning: cargo-nextest not installed; falling back to cargo test" >&2
  cargo test --profile ci --workspace --all-features
  step "Tests (profile.ci, published crate defaults)"
  cargo test --profile ci \
    -p milp-exact -p milp-core -p milp-simplex -p milp-format -p milp-lp -p milp-presolve -p milp-cuts -p milp-mip -p milp
fi

step "Crate boundary assertions"
test "$(cargo tree -p milp-exact -e normal --locked | wc -l)" -eq 1
! cargo tree -p milp-core -e normal --locked | grep -Eq '\b(num-bigint|num-rational|milp-simplex|milp-format|milp-testkit)\b'
! cargo tree -p milp-simplex -e normal --locked | grep -Eq '\b(num-bigint|num-rational|milp-format|milp-testkit)\b'
! cargo tree -p milp-format -e normal --locked | grep -Eq '\b(milp-simplex|milp-lp|milp-presolve|milp-cuts|milp-mip|milp-testkit)\b'
! cargo tree -p milp-presolve -e normal --depth 1 --locked | grep -Eq '\bmilp-simplex\b'
! cargo tree -p milp-mip -e normal --depth 1 --locked | grep -Eq '\bmilp-simplex\b'
! cargo tree -p milp -e normal --locked | grep -Eq '\b(milp-format|flate2|serde|clap|milp-testkit|rayon|tokio)\b'
! cargo tree -p milp-cli -e normal --locked | grep -Eq '\b(milp-testkit|proptest)\b'
! cargo tree -p milp-cli -e normal --depth 1 --locked | grep -Eq '\bmilp-simplex\b'
! cargo tree --workspace --locked | grep -Eq '\bmilp-search\b'
! cargo tree \
  -p milp-exact -p milp-core -p milp-simplex -p milp-format -p milp-lp \
  -p milp-presolve -p milp-cuts -p milp-mip -p milp \
  -e normal --locked | grep -Eq '\b(milp-testkit|milp-cli|milp-bench)\b'

step "Published crate tarball hygiene"
for crate in "${PUBLISHED_CRATES[@]}"; do
  if cargo package --list --locked --allow-dirty -p "$crate" | grep -Eq '\.(mps|mps\.gz)$'; then
    echo "error: $crate tarball contains .mps/.mps.gz fixtures" >&2
    exit 1
  fi
done

if [ -f crates/milp-testkit/tests/fuzz_corpus.rs ]; then
  step "Fuzz corpus replay"
  if command -v cargo-nextest >/dev/null 2>&1; then
    cargo nextest run --profile ci --cargo-profile ci -p milp-testkit --test fuzz_corpus
  else
    cargo test --profile ci -p milp-testkit --test fuzz_corpus
  fi
fi

step "Runnable examples (all 9 published crates)"
cargo run --profile ci -p milp-exact --features bigint --example exact_linear >/dev/null
cargo run --profile ci -p milp-core --features bigint --example clock_and_scale >/dev/null
for ex in quickstart branching certificate levels; do
  cargo run --profile ci -p milp-simplex --example "$ex" >/dev/null
done
cargo run --profile ci -p milp-format --example round_trip >/dev/null
cargo run --profile ci -p milp-format --features vipr --example vipr_verify >/dev/null
for ex in incremental_lp exact_completion; do
  cargo run --profile ci -p milp-lp --example "$ex" >/dev/null
done
cargo run --profile ci -p milp-presolve --example presolve_roundtrip >/dev/null
cargo run --profile ci -p milp-cuts --example separate_cuts >/dev/null
cargo run --profile ci -p milp-mip --all-features --example executive >/dev/null
for ex in lp milp lexicographic lazy check warm_start certified mps; do
  cargo run --profile ci -p milp --all-features --example "$ex" >/dev/null
done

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
