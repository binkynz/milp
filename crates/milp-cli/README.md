# milp-cli

Standalone command-line binary (`milp`, `publish = false`) built over the `milp` facade (`mps`,
`vipr`, `num-rational-interop`) and `milp-format`/`milp-exact` without test dependencies.

## Commands

- **`milp solve <file>`**: Solves `.mps` or `.mps.gz` instances (`--mode auto|lp|milp`,
  `--budget <work-units>`, `--time-limit <secs>`, `--threads <N>`, `--seed <u64>`,
  `--solution <path>` (`.sol`, `.sol.gz`, `.json`, or `.json.gz`), `--vipr <path>`, `--proof-memory-mib <N>`,
  `--json`).
- **`milp check <file> <solution>`**: Independently verifies `.sol`, `.sol.gz`, `.json`, or
  `.json.gz` solutions in exact rational arithmetic (`--relaxed`, `--json`).
- **`milp verify <file> <proof.vipr>`**: Verifies VIPR 1.0 certificates against the original MPS
  formulation (`--json`).

All outputs and status verdicts are checked in exact rational arithmetic before writing `.sol`/`.json`
solutions (`--mode auto` dispatches continuous models straight to the LP engine with automatic method selection).

## Examples

```sh
cargo run -p milp-cli -- solve model.mps.gz --threads 4 --solution out.sol --vipr proof.vipr
cargo run -p milp-cli -- check model.mps.gz out.sol
cargo run -p milp-cli -- verify model.mps.gz proof.vipr
```

## License

Dual-licensed under [MIT](../../LICENSE-MIT) or [Apache-2.0](../../LICENSE-APACHE), at your option.
