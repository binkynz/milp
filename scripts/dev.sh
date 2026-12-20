#!/usr/bin/env bash
# Fast developer helper commands for `milp`.
# Usage:
#   ./scripts/dev.sh fast
#   ./scripts/dev.sh test <crate>
#   ./scripts/dev.sh canary

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

usage() {
  echo "usage: $0 {fast | test <crate> | canary}" >&2
  exit 2
}

if [ "$#" -lt 1 ]; then
  usage
fi

cmd="$1"
shift

case "$cmd" in
  fast)
    if [ "$#" -ne 0 ]; then
      usage
    fi
    python3 scripts/check_arch.py
    ./scripts/ci.sh --fast
    ;;
  test)
    if [ "$#" -ne 1 ]; then
      usage
    fi
    crate="$1"
    if command -v cargo-nextest >/dev/null 2>&1; then
      cargo nextest run --profile ci --cargo-profile ci -p "$crate" --all-features
    else
      echo "warning: cargo-nextest not installed; falling back to cargo test" >&2
      cargo test --profile ci -p "$crate" --all-features
    fi
    ;;
  canary)
    if [ "$#" -ne 0 ]; then
      usage
    fi
    target_dir="${CARGO_TARGET_DIR:-target}"
    out_dir="${target_dir}/canary"
    mkdir -p "$out_dir"
    out_tsv="${out_dir}/milp-canary.tsv"
    phases_tsv="${out_dir}/milp-canary-phases.tsv"
    cargo build --release -p milp-bench --bin milp-bench
    bench_bin="${target_dir}/release/milp-bench"
    "$bench_bin" run \
      --suite canary \
      --raw-work-limit 200000 \
      --phases-out "$phases_tsv" \
      --out "$out_tsv"
    if [ -f bench/baselines/canary.tsv ]; then
      "$bench_bin" diff bench/baselines/canary.tsv "$out_tsv"
    else
      echo "note: bench/baselines/canary.tsv not found; wrote $out_tsv and $phases_tsv"
    fi
    ;;
  *)
    usage
    ;;
esac
