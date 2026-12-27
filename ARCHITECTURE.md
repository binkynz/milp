# Architecture

`milp` is an exact, deterministic mixed-integer solver in safe Rust. This file maps the crates and
the rules that hold between them. Algorithms and derivations are documented in each module's
rustdoc.

## Crates

```text
milp-exact            fixed-width integers and rationals; optional bigint, exact linear solves
  └─ milp-core        Problem IR, DetClock, thread pool, exact checking, proof DAG
      ├─ milp-format  MPS, solution, and VIPR codecs
      ├─ milp-simplex i64 LP engine with exact certificates
      │   └─ milp-lp  exact-rational LP sessions, basis reconstruction, recession cones
      └─ milp-model   policies, propagation, conflicts, pseudocosts, LP bridge (uses milp-lp)
          ├─ milp-presolve  reductions, postsolve, replay
          ├─ milp-cuts      nine cut families, cut pool, scheduling
          ├─ milp-sym       symmetry detection, orbitopes, orbital fixing
          ├─ milp-heur      primal heuristics and sub-MIP neighborhoods
          ├─ milp-cert      proof stitching and VIPR emission (uses milp-format)
          └─────┬─────
            milp-search     branch and cut, parallel epochs, lexicographic levels
                └─ milp     public API
```

These 13 crates are published together. `milp-cli` (the `milp` binary), `milp-testkit` (test
oracle and macros), and `bench` are workspace members that are never published. `fuzz` is a separate
workspace.

`just check-boundaries` enforces these rules:

- `milp-exact` has no default dependencies. `milp-core` and `milp-simplex` do not pull in big
  integers by default.
- `milp-lp` handles only linear problems and never depends on `milp-model`. Indicator and
  cardinality checks live in `milp-model` and `milp_core::check`.
- The five leaf crates (`presolve`, `cuts`, `sym`, `heur`, `cert`) never depend on each other or on
  `milp-search`, including in tests. Shared types move down into `milp-model`. Heuristics solve
  sub-MIPs through an injected `SubSolveRunner`.
- `milp-cert` uses only the `vipr` feature of `milp-format`, so certification never links gzip or
  MPS code.
- The default features of `milp` exclude file formats, `serde`, and command-line dependencies.

## Data layers

A solve moves through four representations:

1. **`milp_core::problem::Problem`** is the immutable input. It keeps linear, indicator, and
   cardinality constraints in their native form.
2. **`milp_presolve::working::Working`** is the mutable form used only during presolve. It yields a
   reduced `Problem` and a `Postsolve` that maps solutions back.
3. **`milp_model::kernel::model::Model`**, with its `Structure` index, is the compiled `i128` form
   that symmetry, cuts, heuristics, branching, and certification share read-only.
4. **`milp_model::kernel::propagation`** holds incremental row activities for propagation and local
   search.

## Extension points

| Trait | Crate | Role |
|---|---|---|
| `ExactLpRelaxation` | `milp-lp` | Solve, tighten, add cut rows, mark, and restore an exact LP |
| `PresolveRule` | `milp-presolve` | One reduction, paced by its measured yield |
| `CutSeparator`, `CutSink` | `milp-cuts` | One cut family; the sink validates each cut and records its derivation |
| `PrimalHeuristic` | `milp-heur` | One heuristic, budgeted by `HeurScheduler` |
| `SolveDriver`, `LevelCoordinator`, `SearchObserver` | `milp-search` | Solve entry point, level transitions, and progress events |

[CONTRIBUTING.md](CONTRIBUTING.md) explains how to add a component.

## Configuration

1. **`milp::options::Options`** is public and expresses intent: emphasis, limits, seed, execution,
   certification, and per-level overrides.
2. **`milp_model::policy::MipPolicy`** is internal and derived deterministically from `Options`.
3. **`milp_model::ablation::AblationOverrides`** is for benchmarking. It turns any registered
   presolve rule, cut family, heuristic, or symmetry method off, or scales its effort, from JSON.

## Exactness

- Floating point chooses pivots, scores, and candidates. Every bound, cut, prune, ray, and solution
  is then proved in integer or rational arithmetic.
- Simplex proofs (`milp_simplex::cert`, `milp_simplex::bound::Safe`) have private checked
  constructors, and each one is bound to the bounds and rows it was proved against.
- Running out of work, time, or memory is an outcome, not an error. Internal faults are typed errors
  (`milp_core::invariant::Error`, `milp_simplex::session::InvariantError`) and are never swallowed
  or flattened to strings.
- `TrailScope` and `PropagationScope` roll back on drop, so an early return cannot leak bounds.

## Determinism

Work is counted in deterministic `DetClock` units. Raising a work limit extends a run without
changing its earlier steps, and results do not depend on thread timing.

The specs under `specs/` are model-checked by `just tla`:

| Spec | Invariant |
|---|---|
| `ClockStackPrefix` | Decisions depend on committed work, the model, and policy, never on the remaining budget or wall-clock time. |
| `EpochCoordinator` | Workers read only state committed at the last barrier plus their own changes. Changes merge in worker order. |
| `PoolExecutionLifecycle` | Workers never re-enter the thread pool. Sub-MIPs run inline, one level deep, with a separate proof. |
| `ViprTreeStitching` | Proof fragments merge to the same valid tree in any arrival order, even after cuts are evicted. |
| `LexHoldAndValidity` | Clauses, cuts, and fixings carried between levels are filtered by the same dropped-hold rule. |

## Checks

| Command | Covers |
|---|---|
| `just fast` | Hygiene, format, clippy, workspace tests |
| `just ci` | Adds crate boundaries, single-feature builds, docs, doctests, packaging, examples, and dependency policy |
| `just tla` | TLC on every spec |
| `just canary` | A small deterministic benchmark compared with the published baseline |

A nightly workflow runs 10,000-case property tests and all fuzz targets.
[bench/README.md](bench/README.md) covers the full benchmark suites.

## References

- Achterberg, T. (2007). *Constraint Integer Programming*. PhD thesis, TU Berlin.
- Achterberg, T., Bixby, R. E., Gu, Z., Rothberg, E., & Weninger, D. (2020). Presolve reductions in
  mixed integer programming. *INFORMS Journal on Computing*, 32(2), 473–506.
- Balas, E., Ceria, S., & Cornuéjols, G. (1996). Mixed 0-1 programming by lift-and-project in a
  branch-and-cut framework. *Management Science*, 42(9), 1229–1246.
- Eifler, L., & Gleixner, A. (2024). Safe and verified Gomory mixed-integer cuts in a rational MIP
  framework. *Mathematical Programming*, 204, 1–30.
- Gu, Z., Nemhauser, G. L., & Savelsbergh, M. W. P. (1999). Lifted flow cover inequalities for
  mixed 0-1 integer programs. *Mathematical Programming*, 85, 439–467.
- Marchand, H., & Wolsey, L. A. (2001). Aggregation and mixed integer rounding to solve MIPs.
  *Operations Research*, 49(3), 363–371.
- Savelsbergh, M. W. P. (1994). Preprocessing and probing techniques for mixed integer programming
  problems. *ORSA Journal on Computing*, 6(4), 445–454.
