#!/usr/bin/env bash
# Model-check every TLA+ specification under specs/ with TLC.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

METADIR_BASE="${TMPDIR:-/tmp}/agy-solver/tlc-work"
mkdir -p "$METADIR_BASE"

run_tlc() {
  if command -v tlc >/dev/null 2>&1; then
    tlc "$@"
  else
    nix shell nixpkgs#tlaplus -c tlc "$@"
  fi
}

shopt -s nullglob
specs=(specs/*.tla)
if [ "${#specs[@]}" -eq 0 ]; then
  echo "error: no .tla specifications found under specs/" >&2
  exit 1
fi

for tla in "${specs[@]}"; do
  name="$(basename "$tla" .tla)"
  cfg="specs/${name}.cfg"
  if [ ! -f "$cfg" ]; then
    echo "error: missing TLC config $cfg for $tla" >&2
    exit 1
  fi
  workdir="$(mktemp -d "${METADIR_BASE}/${name}.XXXXXX")"
  trap 'rm -rf "$workdir"' EXIT
  echo "==> Checking $tla ($cfg)"
  run_tlc -workers auto -metadir "$workdir" -config "$cfg" "$tla"
  rm -rf "$workdir"
  trap - EXIT
done

echo "tla.sh: PASS"
