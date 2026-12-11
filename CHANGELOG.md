# Changelog

All notable changes to the `milp` workspace crates. All published crates release together at one
workspace version. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
the crates follow [Semantic Versioning](https://semver.org/) as Cargo applies it before 1.0.

## [Unreleased]

### Added

- **Kernel v3 solver engine (`milp-mip`):** Unified mixed-integer programming engine across ten
  two-level subsystems (`policy`, `kernel`, `lp_bridge`, `presolve`, `symmetry`, `cuts`, `branch`,
  `heur`, `search`, `cert`), enforcing `#![deny(dead_code)]` on `policy::MipPolicy`, six-phase
  native indicator/disjunctive presolve (`Indicator` + `Cardinality` + `Postsolve`/`Replay`),
  tolerance-free bipartite symmetry breaking, nine exact cutting-plane families with smooth
  `DetClock`-metered `CutLoopController`, 49-slot `HeuristicLedger` across 25 primal heuristic rules,
  1-UIP conflict clause learning, epoch-synchronized `LexLevelCoordinator` with optimal-face tie
  collapse, and parallel VIPR 1.0 `ProofDag` fragment stitching (`vipr`).
- **Unified `DetClock` & immutable `Problem` IR (`milp-core`):** Added fixed-point worker clocks
  (`2^20` sub-ticks per coarse tick; `1 WorkUnit = 1,024` sub-ticks), read-only `ClockView`, nested
  `ClockFrame` stack, decimal-bucketed `QuantizedCap`, and RAII `DummyClockGuard` probe isolation,
  paired with immutable `Problem` IR preserving native linear, `Indicator`, and `Cardinality` rows.
- **Standalone benchmark harness & Tier-1 canary (`bench/`):** Extracted benchmark execution into
  `milp-bench` (`netlib`, `miplib`, `multilevel`, and curated `--suite canary`), adding 11-phase
  `--phases-out` deterministic telemetry and paired regression gates (`--gate-netlib`,
  `--gate-miplib`, `--gate-panel`, `--gate-low-budget`).
- **Tiered CI verification (`scripts/ci.sh`, `.github/workflows/ci.yml`):** Added `--fast`
  inner-loop mode alongside `--docs-only`, full CI, `--with-tla`, and `--with-nix` verification
  tiers, plus curated v3 facade examples (`quickstart`, `indicators`, `multi_objective`,
  `incremental_lp`, `parallel`, `lazy_constraints`, `vipr_proof`, `mps_solve`) and five
  TLC-verified TLA+ specifications under `specs/`.

### Changed

- **Breaking v3 public facade (`crates/milp`):** Rebuilt `milp` as a thin zero-engine-leak facade
  over `model`, `options`, `outcome`, `lp`, `exact`, `exec`, `lazy`, `check`, `certificate`, and
  optional `mps`/`vipr`/`num-rational-interop`. Replaced legacy builders with operator-overloaded
  `model::Model`, `milp::constraint!`, native `Trigger`/`IndicatorMode`/`CardinalitySense` rows,
  minimal user-intent `options::Options` mapped purely via exhaustive `#![deny(dead_code)]`
  `derive_policies`, compile-time macros (`work_units!`, `time_limit!`, `tree_memory!`,
  `proof_memory!`, `tolerance_ratio!`), and strongly typed `outcome::Outcome`.
- **Consolidated `milp-simplex` & `milp-format`:** Consolidated `milp-simplex` into eight cohesive
  two-level modules (`model`, `policy`, `session`, `solve`, `bound`, `cert`, `presolve`, `counter`)
  with `#![deny(dead_code)]` `SimplexPolicy` and unified `DetClock`/`DummyClockGuard` metering;
  updated `milp-format::mps::to_problem` to lower `INDICATORS` and `SOS` `S1` directly into
  canonical `Problem` IR.
- **Uniform 2-level module hierarchy & import hygiene:** Enforced `src/<subsystem>.rs` +
  `src/<subsystem>/<module>.rs` (zero `mod.rs`, zero 3rd-level nesting) and 4-group module-level
  imports workspace-wide via `scripts/check_imports.py`.
- **Lean `milp-cli`:** Updated the `milp` binary (`solve`, `check`, `verify`) directly onto the
  v3 `milp` facade API.

### Fixed

- **Honest work metering in walk-based repair and clique presolve (`milp-mip`):** the walk-based
  repair heuristic now stops at its first feasible point (after a metered objective polish and
  equality two-opt descent) instead of spinning with a dense objective re-evaluation per lap, and
  charges every scan, re-landing, delta evaluation and setup loop to `DetClock` in proportion to the
  entries it touches. Row clique grouping in presolve is now a sorted-run partition with near-linear,
  metered work instead of a per-row rescan, and stops smoothly on frame expiry.
- **Integral nodes accepted from the node LP (`milp-mip`):** an LP-integral node is certified
  exactly from the node LP's own basis instead of rebuilding and cold-starting a separate completion
  LP on an uncharged clock lane. When exact certification from the basis fails, the fixed-integer
  re-solve warm-starts on the working LP under a charged frame and resumes from its saved basis on
  the next visit. Candidate verification, indicator and cardinality checks, lazy-family checks and
  reduced-cost scans are now charged to `DetClock`; only proof emission and debug-only re-checks stay
  muted.

### Removed

- Consolidated and retired legacy transitional crates (`milp-lp`, `milp-presolve`, `milp-cuts`,
  `milp-testkit`, `milp-search`) into `milp-mip`, `milp`, and standalone `bench/`.
