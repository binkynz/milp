# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `milp-exact`: zero-default-dependency `Wide` (384-bit), `Vast`, `Value`, `Dyadic`, `Integer`, `Mersenne61`, `Fraction`, and `bigint`-gated `Rational`, `PositiveRational`, `Decimal`, and exact sparse linear solver (`SquareSystem`, Markowitz + Dixon *p*-adic lifting).
- `milp-core`: typed `IndexVec`/`BitSet`, `DeterministicRng`, dimensional `Work`/`WorkMark`/`Ops`/`BudgetCap`/`StopCap` clock stack (Stateright-verified), `domain`/`units` (including `Peak`), `sparse` CSC/CSR/scattered buffers, exact scaling (`scale_problem`), `space` (`HoldValidity`, Stateright-verified), and unified VIPR 1.0 proof IR & checker.
- `milp-format`: exact streaming MPS, `.sol`, and VIPR 1.0 codecs with gzip decompression size guards.
- `milp-simplex`: exact-certified LP engine with presolve/postsolve, dual simplex, primal simplex, sifting, homogeneous self-dual barrier + crossover, incremental warm-start `Session`, and `Method::Auto` dispatch.
- `milp-testkit`: shared IEEE-754 boundary-value alphabets and deterministic multi-scale LP generators.
- Tooling: 11 custom Dylint structural lints with UI tests, strict `clippy.toml`/`deny.toml`/nightly `rustfmt`, `fuzz/` targets for MPS and VIPR, Nix devShell, and CI/stress/pages workflows.
- Documentation: `ARCHITECTURE.md`, `CONTRIBUTING.md`, `AGENTS.md`, and `README.md`.
