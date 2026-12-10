# Changelog

All notable changes to the `milp` workspace crates. All published crates release together at one
workspace version. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
the crates follow [Semantic Versioning](https://semver.org/) as Cargo applies it before 1.0.

## [Unreleased]

### Changed

- `feat(mip,facade,bench)!`: implemented Kernel v3 search engine (`branch`, `heur`, `search`, unified `#![deny(dead_code)]` `policy`) in `milp-mip` with strict prefix-deterministic `DetClock` budgeting, conditional-covering presolve, and `DropHold` unsettled level guards; rebuilt `crates/milp` as a thin zero-engine-leak facade over `model`, `options`, `outcome`, `lp`, `exact`, `exec`, `lazy`, `check`, `certificate`, and optional `mps`/`vipr`; updated `milp-cli` onto the facade API; and moved benchmark/multilevel/canary runners and Criterion microbenches to standalone `bench/` and `benches/`.
- `perf(cuts,mip)`: gated concurrent root heuristic and auxiliary-LP dispatch on static problem dimensions (`solve::root_tasks::{ProblemShape, is_task_eligible, allow_periodic_refresh}` and `solve::root::{aux_root_lp_eligible, RootTaskSelectCtx}`), and activated `active_level`'s objective in `solve::root::build_aux_root_lp`; replaced linear `BaseInequality` scans and allocating `exact::Derivation::of_problem_row` fallbacks in `milp_cuts::separate` (`clique`, `flow`, `knapsack`) with lazy CSR `RowBaseIndex` + `SupportBaseLookup` and zero-allocation row-term sign matching; and wired certified-mode `OwnedLeafHint` basis-partition and Farkas leaf hints from `node::run_node_step` and `solve::root` into `vipr::leaf::derive_exact_leaf_with_hint_into_{dag,fragment}` with zero non-certified overhead.
- `docs(workspace)`: synchronized `README.md`, `crates/milp/README.md`, `ARCHITECTURE.md`, and `crates/milp-{simplex,lp,presolve,cuts,mip,bench}/README.md` with current simplex, presolve, cutting-plane, primal heuristic, parallel epoch/VIPR, and multilevel benchmark behavior.
- `perf(presolve,cuts,mip)`: incrementalized parallel epoch synchronization via delta cut and clause snapshots (`CutRevDelta`, `ClauseRevDelta`, `EpochDeltaSync`) with monotonic global fixing compaction, zigzag strong-branching probe lane balancing, and single-heuristic-slot epoch gating; tightened presolve and cut-selection hotspots (`MergeLog` bulk sorting, stamp-filtered dominance/probing scans, sorted-slice implied-free pivot screening, incremental indicator counting, and reused cut-selection scratch vectors); switched node LP re-solves onto `BoundEvaluationPolicy::Direct` with continuous-safe objective cutoff propagation (`WorkerState::propagate_objective_cutoff`); added concurrent root LP racing and parallel pre-frontier root constructive heuristic epochs (`ConcurrentRootTask`); and added fast exact VIPR dual-bound derivation from cached simplex basis partitions and dual hints (`BasisPartition`, `LeafHint`, `try_derive_dual_bound_from_duals_with`, `try_derive_dual_bound_from_basis_with`).
- `perf(simplex,lp)`: added a bounded Phase-II primal simplex cleanup fallback (`dual::cleanup`) when unperturbed dual-cleanup rounds exhaust (`Basis::recompute_duals`, `Pivoting::{ftran_column, ftran_flip, pivot_row, primal_exchange}`), division-free cross-multiplied CHUZR selection (`CrossBest`) for un-shortlisted candidate scans (`dual::pricing_selection`), wide-aspect exact DSE locking (`Account::for_shape`), clamped cancellation-aware weight updates (`dual::pricing_weight`), incremental `Breakpoints` passes (`dual::ratio_collect`, `dual::ratio_dense`), `Optimum::get_direct` / `Solution::safe_direct` direct safe-bound queries (`BoundEvaluationPolicy::{OnDemand, SteeringOnly}` in `milp_lp::node`), `Crash::Auto` initial completion pass (`completion::solve`), and row-ray `Ray` emission (`Solution::{row_ray_candidates, row_ray}`).
- `perf(presolve)`: added triggered indicator bound promotion (`pass::indicator::{promote_triggered_indicator_row, promote_triggered_for_literal}`, `IndicatorIndex`), row-switch priority candidate selection, two-literal and disjunctive covering probing (`DisjunctiveScratch`, `check_disjunctive_covering`, `extract_probe_at_most_one`), and full `replay` dependency/contradiction verification across `pass::probe` and `pass::indicator`.
- `perf(cuts,mip)`: added fallback VUB/VLB elimination of unbounded remainder columns during exact cut relaxation (`exact::{FallbackContext, RemainderSub}`, `Derivation::{build_cut_with_fallback, build_cut_bounded_dynamism_with_fallback}`, `separate::finalize_cut_with_fallback`), GUB-link implied-bound cut emission (`separate::implied::{emit_gub_link_cuts, emit_upper_gub_form}`), triplet partner aggregation (`separate::mir`), quantile divisor sampling in `separate::strong_cg` (`StrongCgConfig::max_divisors` increased from `8` to `25`), `u64`-packed GF(2) parity elimination (`separate::zerohalf`), and expanded `StrongCg`/`Implied` family gating in `milp_mip::schedule::effective_cut_families`.
- `perf(lp,mip)`: wired `CliqueRecord` and `ImplicationRecord` watch-list propagation into `milp_lp::propagation::activity::ActivityPropagator` (`from_problem_with_structure`, `with_cliques`, `with_implications`, `with_structure`), added coupled-equality 2-opt repair (`repair_coupled_equality_two_opt`) in `primal::jump_walk`, unlocked extended `DiveStrategy::{BasisRoom, Conflict, Pseudocost}` (`DiveStrategy::COUNT = 8`) strategies in `DiveBanditLedger`, added structure-propagated restarts and mid-round repair to `FeasibilityPump`, and added `is_sparse_wide_mip` fast pre-LP budgeting in `solve::root_heuristics`.

- `perf(presolve,lp,cuts,mip)`: extracted generalized upper bound (`GubTerm`, `GubLink`, `GubLinks`) epigraph and negated-clique structures in `milp_presolve::structure` (`MAX_GUB_LINKS`, `MAX_GUB_ROW_LEN`) and `milp_lp::structure::tables`, wired two-way GUB propagation into `milp_lp::propagation::activity::ActivityPropagator` (`from_problem_with_gub_links`, `with_gub_links`, `PropagationOrigin`), projected facility-style VUB bases into `milp_cuts::round::CutRound` and GUB-partitioned DP lifting into `milp_cuts::separate::knapsack`, and added GUB implication conflict explanations (`milp_mip::node::explain::explain_gub_implication`).
- `perf(mip)`: upgraded `milp_mip::node::conflict` with flat CSR conflict clause storage (`ConflictClause`, `DEFAULT_MAX_CLAUSES`, `DEFAULT_MAX_WIDTH`), separate lower/upper watched-literal propagation, activity/LBD clause management, and recursive clause minimization; added generalized-integer/continuous relaxation contributors (`RelaxContributor`) in `milp_mip::node::explain` and `ResolutionContext::resolve_1uip_in`, per-side symmetry taint tracking (`lower_depth`, `upper_depth`, `lower_reason`, `upper_reason`, `earliest_symmetry_depth`) in `DomainTrail`, GCD-reduced fractional hold scaling (`scale_fractional_hold_row`) in `solve::holds_apply`, and multi-start four-pass sorted-breakpoint `i128` repair in `primal::shift::ShiftPropagate`.
- `perf(presolve)`: tracked mutable `WorkingIndicator` lifecycles in `working::Working` without blocking indicator rows as `Protected` `Aside`, wired exact integer indicator resolution, big-M tightening, and complementary binary-branch pairing (`pass::indicator`, `PassKind::Indicators`, `YieldSettings::indicators`), and added `exact_partition_literals` clique extraction.

- `perf(presolve)`: tracked per-level objective guards and tolerance-aware dominance in `working::objective` (`ObjectiveMetadata`, `LexCostProfile`, `dominates_cost_vector`), expanded `pass::dominated` (`ShiftDirection`, `shift_dominates`), `pass::dual_fix` (`run_marginal_singletons`), and `pass::substitute` with full `replay` verification across `replay::{contradiction, probe, substitutions}`.
- `feat(presolve,mip)`: added connected-component block decomposition and trivial-block solving (`milp_presolve::component::{decompose, solve_trivial, ComponentSlice, Decomposition, TrivialVerdict}`), optimal-face reduced-cost fixing (`SafeReducedCostTable::exact_optimal_face_fixings`), idempotent `Origin::Level` hold simplification in `solve::holds_apply`, and component-decomposed multi-level scheduling in `solve::levels`.
- `perf(exact,lp,mip)`: added `linear::DixonPolicy::{UnlimitedOnly, AlwaysFirst}` (`solve_rational_with`, `solve_rational_scaled_with`) in `milp-exact` wired into `completion::certify::reconstruct_exact_completion`, added `CandidatePoint::ReducedRational`, and wired `CandidateEvaluator::has_fractional_families` fractional/root lazy separation across `solve::root_cuts` and node LP evaluation.
- `perf(presolve,cuts,mip)`: added free-slot incremental clique reclamation in `milp_presolve::clique`, normalized-direction cut deduplication and in-place tightening in `milp_cuts::pool`, orthogonality-steered selection in `pool::selection`, and re-offered/tightened cut replacement in `round::CutRound`.
- `perf(mip)`: extended `LocalBranching` and `Proximity` neighborhood sub-MIPs onto bounded general integers (`neighborhood::collect_distance_slacks`), preserved exact rational sub-MIP solutions in `SubMipIncumbent`, and tuned `FeasibilityPump` and root/tree heuristic pacing across `schedule::heuristics`, `solve::root_heuristics`, and `solve::tree_heur`.
- `perf(mip)`: scaled root and in-tree heuristic budgets proportionally to `reference_work_anchor(node_lp_raw, problem_nnz)` and LP-earned allowance (`HeuristicManager::{earned_allowance, available_allowance_in_stage, has_amortized_allowance_in_stage}`) with lowered `HeurPaceConfig` floors (`root_inc_floor`, `root_no_inc_floor`, `root_parallel_worker_floor`, `deferred_root_floor`), `single_role_cap` / `root_role_budget` proportional role caps, and `2x` amortized failure gating.
- `perf(simplex,lp,mip)`: added `solve::Bound::Direct` (`CorrectionPolicy::Skip`) and `lp::node::BoundEvaluationPolicy::Direct` with adaptive chunk-level `CorrectorThrottle` and monotonic `ChunkBoundTracker` bound retention across root and tree chunked LP solves (`ReducedCostBoundPairing`).
- `perf(lp,mip)`: enabled default dynamic orbital symmetry propagation gated by `SymmetryConfig::{orbital_gate, orbital_backoff}` (`SymmetryGateMode::AnyOf { min_nodes: 16, min_depth: 4 }`, `SymmetryBackoffConfig`), canonical-side dirty component tracking (`SymmetryModel::{is_orbital_component, orbital_branch_side}`), and per-component status reporting (`propagate_symmetry_with_statuses`, `ComponentStepStatus`), preserving `SymmetryGateMode::Off` under `SymmetryConfig::off()`.
- `perf(cuts)`: expanded `mir` separation with floating-point steered divisor selection across `{1, 2, 4}` scaling, greedy complementation, `f0` rescue, and scored multi-row partner-scale aggregation; added VUB substitution on continuous tableau columns in `gomory` (with global `RowPremise` fallback in `find_vub_row_premise_with_scope` and checked `i128` arithmetic); and added dynamism-bounded cut construction (`Derivation::{relax_tiny_terms, into_cut_bounded_dynamism}`).
- `perf(presolve)`: added exact marginal degree-1 singleton fixing in `pass::dual_fix` and degree-`<= 2` continuous inequality slack folding (`Record::SlackFolded`, `working::substitute::FoldDirection`) in `pass::substitute` with full `replay` verification and `Postsolve` reconstruction.
- `perf(exact)`: added secondary 61-bit prime fallback (`dixon::SECONDARY_PRIME = 2^61 - 31`) when `det(A) == 0 mod PRIME`, bidirectional Markowitz pivoting in `dixon::modular::Factor`, relaxed hint-seeded `sub_digits` clamping, and Hadamard-derived adaptive lifting step ceilings (`HARD_MAX_STEPS = 8192`).
- `perf(presolve,simplex)`: enabled bounded non-unit continuous equality substitutions up to `MAX_PIVOT_DENOM = 64` (`Record::ScaledSubstituted`) with exact GCD-reduced `Postsolve` rational/scaled-row lifting and `replay` verification, and relaxed the equilibration column-exponent floor on zero-finite half-steered columns while preserving wide-box margin on doubly-steered free columns.
- `perf(lp,mip)`: added `S_k` subgroup block closure verified against adjacent block transpositions, canonical-direction (`Upper` vs `Lower`) dynamic orbital fixing, CSR column-to-generator stabilizer indexing, precomputed `OrbitopalSpec::adjacent_rules`, `SymmetryModel::{component_index_of, is_packing_orbitopal_component}`, `PropagationContext::{dirty_components, work_cap, with_dirty_components, with_work_cap}`, `DEFAULT_PROPAGATION_WORK_CAP`, and `propagate_symmetry_with_work` with worker-reused `SymmetryScratch`.
- `perf(cuts,mip)!`: enabled default shallow tree-cut slice bypass (`CutScheduleConfig::{node_shallow_depth, node_parallel_shallow_depth}` defaulted to `4` matching `node_max_depth`) and removed unused speculative zero-default cut-scheduling knobs (`CutScheduleConfig::{node_depth_stride, node_epoch_depth_factor, node_epoch_depth_stride}` and `CutFamilyBoost::Adaptive` `cglp_*` fields / `allows_cglp_{root,node}`).
- `perf(cuts,mip)`: synchronized worker `CutPool` overlay lifecycle transitions (`BaseSlotOverride`, `PoolDelta`, `OverlayMergeOutcome`, `CutPool::merge_overlay_deltas`) and `CutScheduler::sync_from_coordinator` across epoch barriers, updated rolling LP work across rounds, wired root-cut round outcomes into `CutScheduler`, and enabled multi-round tree-node separation bounded by `CutScheduleConfig::{node_work_share_denom, node_work_floor}`.
- `perf(mip)`: added cross-node zero-gain strong-branching cooldown (`StrongBranchBackoffConfig`, `PseudocostTable::{record_sb_round, is_sb_in_cooldown, merge_deltas_with_backoff}`) alongside configurable probe soft/hard work budgets, depth-based share aborts, and score-improvement thresholds (`ProbeBudgetConfig::{min_work, hard_work_mult, shallow_probe_mult, share_abort_factor}`, `LookaheadConfig::{share_abort_min_depth, score_improve_abs_picos, score_improve_rel_ppm}`).
- `perf(mip)`: isolated root exploration from in-tree heuristic ROI pacing (`ExecutionStage`, `LedgerCounts::{tree_calls, tree_consecutive_misses}`, `LedgerWork::{tree_work_raw, tree_failed_work_raw}`, `HeurRoiConfig`), gated `ProgressSignal::DualBoundImproved` miss resets, and added adaptive projection/completion LP pivot caps, stall limits, and objective-blend decay schedules (`PumpPivotConfig`, `PumpBlendConfig`, `PumpBoundsConfig::{binary_stall, integer_stall}`) to `FeasibilityPump`.
- `perf(cuts)`: added `KnapsackConfig` and `BoundSubstitution` in `milp_cuts::settings` and extended lifted 0-1 knapsack cover separation with variable upper/lower bound substitution and DP-first lifting (`milp_cuts::separate::knapsack`).
- `feat(bench)`: added dual/primal win-loss tallies (`WinLossComparison`), shifted geometric mean optimality-gap comparisons (`GapComparison`), multi-permutation instance aggregation (`PermutationInstanceAggregate`), near-optimal panel filtering (`--only near-opt`), incumbent-drop tolerance (`Gate::MiplibWithIncDrop`), and compensated panel gating (`Gate::Panel`) to `milp-bench`.
- `feat(core,presolve,mip)`: added default `false` `is_equivariant()` hooks on `milp_core::space::{hold::HoldLowering, lazy::LazyFamily}` (and forwarded `ReducedFamily::is_equivariant` in `milp-presolve`), wired lazy symmetry detection and per-node symmetry propagation with activity re-sweeps into `milp-mip` (setting `SymmetryConfig::off()` on `EngineConfig::certified_with_cap` and skipping symmetry when `RuntimeConfig::certified` is enabled), preserved symmetry-support columns across root restarts via `Presolve::run_scheduled_with_kept`, and guarded conflict-clause learning in `ConflictAnalyzer` against symmetry-tainted premises (`premise_tainted_by_symmetry`, `earliest_symmetry_depth`).
- `feat(milp)!`: generalized `model::Bounds<T = i64>`, `model::Builder::{add_var, add_named_var, add_continuous}`, `lp::Builder::{add_var, add_bounded, set_objective, set_objective_with_offset}`, `lp::Solver::{tighten, tighten_lower, tighten_upper}`, and `lazy::LazyCut::{try_le, try_ge, try_eq, try_between}` onto `exact::Scalar`, added `model::BoundsError::CrossedRange`, `lp::Error::CrossedRange`, `lp::Solver::bounds_rational`, and `lp::Ray::{get_rational, exact_entries}`, enabled `Model::{to_lp_solver, into_lp_solver}` / `lp::Solver::from_model` and `lp::{Builder, Solver}` column/row/objective/dual/reduced-cost/Farkas/ray rescaling on fractional models, unscaled `check_point` / `WarmStart` / `RelaxedPoint` coordinates, fail-fast `Model::solve_certified` rejection of non-identity rescaling, refreshed `README.md`, `crates/milp/README.md`, `crates/milp/src/lib.rs`, and `examples/lp.rs`, and removed the duplicate `exact::Rational::as_ratio` (keeping `as_i128_ratio`).
- `feat(core,mip,milp)!`: added exact rational absolute hold tolerances via `options::AbsoluteTolerance` (`From<u64>`, `new`, `from_scalar`, `TryFrom<{i64, exact::Rational, exact::Decimal}>`, `ToleranceError::{Negative, OutOfRange}`), `HoldRule::absolute`, and `milp_core::model::level::Rule::AbsoluteRatio` across lowering, rescaling, hold application, verification, and certificates; breaking change: `model::HoldRule::AbsoluteTolerance` now wraps `options::AbsoluteTolerance` instead of `u64`.
- `refactor(milp)!`: unified `model::Builder` and `lp::{Builder, Solver}` row, indicator, objective, and lexicographic level methods onto the sealed `exact::Scalar` trait (`i64`, `exact::Rational`, `exact::Decimal`) and `model::LinearRange<T>` (plus `lp::Solver::add_range` and fluent `options::LevelOptions` builders), retired `model::{LinearLe, LevelRule, Error}`, `Builder::add_objective`, and `_{rational,decimal}` typed-suffix builder methods, and refreshed `README.md`, `crates/milp/README.md`, `milp` crate docs, and `examples/{milp,lexicographic,lp}.rs`.
- `refactor(simplex,lp,cuts)!`: consolidated `milp-simplex` from 24 top-level public modules into 6 cohesive public subsystems (`model`, `engine`, `solve`, `bound`, `presolve`, `counter`) — folding `column`/`row`/`objective`/`term` (+ `coefficient`) into `model`, `tolerance`/`basis`/`trail`/`hot` (as `hold`)/`cut`/`crossover` (+ `invariant::Error` as `InvariantError`) into `engine`, `solution` (+ `iterate`)/`tableau`/`ray` (+ `outcome`) into `solve`, and `certificate` into `bound` — and updated `milp-lp`, `milp-cuts`, tests, examples, benchmarks, and docs accordingly with zero algorithmic changes.
- `refactor(workspace)!`: tightened `clippy.toml` back to default line/complexity limits, added `#[non_exhaustive]` across published option/outcome/settings/counter/error/plan/scope types, decomposed monolithic modules (`milp-presolve`, `milp-cuts`, `milp-mip`, `milp-simplex`, `milp-bench`, `milp-testkit`) under 800 production lines without micro-wrappers, decomposed remaining `>= 9`-field structs and tuple-heavy signatures into lifecycle records, replaced remaining bare `bool` domain flags/callbacks with two-variant enums, hoisted magic solver literals and constant bounded integers (`const`), updated `milp-bench` onto `work_unit_budget`, extended `scripts/check_imports.py` to enforce Rule-4 4-group ordering without blank-line splits across `crates/`, `benches/`, and `fuzz/fuzz_targets/`, synced `.github/workflows/ci.yml` (`check_imports.py`, `solve_levels` example), added `//!` headers to all examples, and synchronized `.agents/skills/` and `ARCHITECTURE.md`.
- `refactor(workspace)!`: renamed `milp::options::WorkTicks` (`work_ticks!`, `Budget::Ticks`) to `WorkUnits` (`work_units!`, `Budget::Units`), replaced boolean flags and multi-concept tuple fields in public/internal APIs across `milp`, `milp-lp`, `milp-cuts`, `milp-presolve`, and `milp-mip` with domain-named two-variant enums and record structs, deduplicated exact `gcd_bigint`/`lcm_bigint`, `CancelToken` helpers, clamping/rounding helpers, and `PPM_SCALE`, decomposed `Outcome::Counts`, `working::Journal`, `Parser`, `SolveSummary`, and `scheduler` statistics, flattened wrapper modules, and added missing module docstrings across `milp-presolve`.

- `refactor(mip,milp)!`: redesigned `milp-mip` into a max-2-level layout (`config`, `metrics`, `solve`, `schedule`, `node`, `primal`, `vipr`), extracted a pure-policy `schedule::plan_epoch` returning a data-only `EpochPlan`, unified node execution into `node::run_node_step`, decomposed oversized state/input/metrics structs into `<= 4` lifecycle sub-structs (`LevelState`, `EpochInput`, `SearchMetrics`, `MetricsDelta`, `SubMipSession`, `NodeStore`, `LevelContext`, `SharedState`, `WorkerState`), replaced raw inline work/dimension overrides with centralized named constants and explicit `CutFamilyBoost`/`ParallelThreshold`/`DiveBatchPolicy` enums; streamlined `crates/milp` by replacing `bridge` and `OutcomeParts` with `solve::{driver, lazy}`, splitting `lp::Builder` into `lp/builder`, moving `CancelToken` into `exec`, grouping `options::Options` (`limits`, `strategy`, `runtime`, `level_overrides`) and `solve::Stats` (`work`, `tree`, `cuts`, `gap`), and unifying `solve::Status` and `lp::Status`; and enforced workspace-wide module-level imports via `scripts/check_imports.py` in CI.
- `refactor(core,lp,cuts)`: added `milp_core::clock::{NODE_BASE_OPS, SIMPLEX_PIVOT_OPS}`, flattened `milp_core::certificate::proof` directly into `milp_core::certificate`, split `milp_core::scale` into `scale/{equilibrate,exact,rescale}.rs`, decomposed `LpSolver`, `NodeLp`, `CutScheduler`, and `SeparationEnv` into lifecycle sub-structs (`ModelContext`, `RelaxationState`, `SeparationScope`, `PassControl`), and smoothed the Gomory row-count support bonus taper.
- `refactor(workspace)!`: deleted the transitional `milp-search` crate; decoupled `milp-core` from `milp-simplex` and switched `milp-core` to zero-`bigint` defaults (gating exact big-integer models, scaling, verification, search-node state, and certificates behind feature `bigint`); wired `milp-simplex` onto `milp-core` default `index` and `domain` types; wired `milp-format` onto `milp-core/bigint` with direct `RawModel` conversion in `milp_format::mps`; and retired legacy `milp_format::{entry, instance}` and transitional `milp_lp::mps`.
- `refactor(milp)`: replaced `crates/milp` internal solver/LP duplicates (`engine/*`) with a thin public facade delegating directly to `milp-core`, `milp-lp`, `milp-mip`, and `milp-exact`, removing direct `milp-simplex`, `milp-search`, and default `milp-format`/`flate2` dependencies from `milp`.
- `docs(workspace)`: synchronized all 9 published crate `README.md` files, root `README.md`, `ARCHITECTURE.md`, `AGENTS.md`, `scripts/ci.sh`, `.github/workflows/{ci,release}.yml`, and `flake.nix` with the 12-crate dependency graph, `ThreadPool` execution, parallel VIPR subtree stitching, TLA+ formal specifications, and curated examples across all 9 published crates.

### Fixed

- `fix(presolve,mip)`: stopped passing fired cooperative `CancelToken` instances into post-solve incumbent reassembly (`solve::levels::reassemble_parent_incumbent`) and added a fail-closed single-parent contract guard so `Status::Feasible`/`Optimal` outcomes always retain `Some(solution)`; added bounded permutation-invariant linearized big-M switch detection and disjunctive covering probing (`pass::probe::{detect_row_big_m_switch, probe_big_m_disjunctive_switches}`, `MAX_BIG_M_SWITCH_COUNT = 16`) with exact `replay` verification and public-API integration coverage.
- `fix(mip,docs)`: restored `schedule::is_large_mip` pre-LP constructive gating in `solve::root` and `solve::root_heuristics`, added `schedule::PRE_LP_WIDE_GAP_PPM` (`200_000`) wide-gap pre-LP incumbent exemption (`classify_pre_lp_incumbent`), skipped redundant sequential `RootHeurRole::LpFreeWalk` when an incumbent is already present, moved `SetCover` to a post-`Breakout` fallback in `solve::walk_tasks`, added `crates/milp-bench/README.md`, and synchronized `ARCHITECTURE.md` and workspace crate `README.md` documentation.
- `fix(mip)`: fixed negative-denominator remainder rounding and overflow guards in `primal::{exact_interval_floor, exact_interval_ceil}`, restored undo-log assignments across `primal::lock_fixing` backtracking, preserved exact remaining-RHS bounds (`PreScaledHoldSpec`) when tightening `Origin::Level` holds in `solve::holds_apply`, and made `HeuristicLedger::merge_from` order-independent across parallel worker miss counts.

- `fix(simplex,lp,mip)`: enabled multi-level pure-LP dispatch and cross-level warm-start/incumbent handoff across `LexOrchestrator` levels — added `Snapshot::{columns, rows, base_rows, column_status_at, row_status_at}` and `basis::build_adapted_statuses` / `LpSolver::load_basis_or_adapt` for extended row formulations, gated `pure_lp::{is_pure_lp, can_dispatch}` on `HoldLowering::Lowered` with empty tie entries and fixed-integer/empty-objective hold checks, carried and re-evaluated incumbents (`reevaluate_incumbent_for_level`, `is_prev_better_at_tied_active`, `incumbent_satisfies_holds`) across consecutive levels with `ClockFrame`-bounded root exact dual polish, and added integration coverage in `crates/milp-mip/tests/{multilevel_handoff,multilevel_pace}.rs`.
- `fix(mip)`: ordered single-level incumbent comparisons from `active_level` (`IncumbentState::{cmp_for_level, is_better_for_level}`, `SharedState::{with_active_level, offer_incumbent_for_level}`) across coordinator setup, barrier commits, and primal candidate submission so strict objective improvements at later lexicographic levels under settled tolerant or absolute holds are accepted consistently with active-level cutoffs and dual bounds.
- `fix(cuts)`: tracked exact non-zero variable lower-bound shifts in `flow` separation (`BoundRecord` outflow handling) and recorded explicit `ColumnPremise` and `validity::Region` scopes across node-local `flow`, `mir`, `strong_cg`, `gomory`, `clique`, `implied`, and `cglp_solve` cuts while avoiding near-`i128::MAX` overflow in `Derivation::relax_to_limits`.
- `fix(mip)`: guarded `1-UIP` and conflict-clause learning in `ConflictAnalyzer` against continuous premises (`has_continuous_premise`), assigned true asserting and conflict trail depths in `ConflictClauseStore` for accurate `compute_clause_lbd_if_untainted` and propagation depths, and added exact rational dual basis polish near zero gap (`NodeLp::exact_dual_polish` / `verify_duals_and_bound`, `polish_optimal_dual_bound`, and `polish_root_{slot,runner}_dual_bound`).
- `fix(presolve,simplex,lp)`: updated zero-cost column tracking when objective substitutions cancel or fix terms in `Objective::prepare_patch`, avoided false infeasibility on `Free`-sided wide bounds while catching exact `i128` contradictions (`check_side_bound`, `probe`), dropped `probe_observations` referencing merged heads in `structure::extract`, recomputed integer `grid` steps and filtered invalid indicators in `emit::run`; cleared stale dual-simplex `shortlist` caches on `Dual::resume`, blocked/forbidden recovery, and `Recovery` tabu-clear escalation; and restricted `build_omega_order` in `milp_lp::symmetry` to `nonfixed_tie_entries` so invariant tie coordinates do not invert `tau_sign` or misorder `omega_rank`.
- `fix(mip)`: resolve lexicographic `tie::Order` coordinates via exact sequential post-optimality
  passes (`solve::tie_passes`) in `LexOrchestrator` after all declared levels prove optimal: strip
  tie orders from declared-level solves, capture uncrushed optimal-face reduced-cost fixings
  (`SafeReducedCostTable::exact_zero_gap_fixings` -> `LevelWarmResult::optimal_face_fixings`),
  apply exact integer bound propagation and domain-bound fast-collapse on the held optimal face,
  decompose wide superincreasing tie weights into GCD-reduced range-safe chunks, and crush
  separated original-space lazy rows through `postsolve` in `eval::lazy_rows_to_cuts`
  (`LazyCutConversion`).
- `perf(simplex,lp,mip)`: defaulted `DualRules::refactor` to `Trigger::Amortised` and lowered `LpOptions::DEFAULT_AMORTISED_ROWS` / `LpConfig::refactor_amortised_rows` from `10_000` to `4_000` (keeping `Trigger::UpdateLimit` below the row threshold in `milp-lp`), refactored unfactored or stale LU bases and recomputed primal basic values (`Basis::refactor`, `Basis::primal`, `State::lose_moved`) when `Dual::unconfirmed` escalates from `Strictness::Loose` to `Strictness::Strict`, and routed `Cause::Numerical(Trouble::Dual | Trouble::Vertex)` under `PolishMode::Auto` to `DirectStop::Optimal(BasisCheck::InvalidBasis)` in `solve_scaled_impl` for exact-polish recovery.
- `perf(presolve)`: incrementalized presolve dirty tracking, probing/activity span updates, and per-pass yield gating (`YieldSettings`, `YieldGateMode`, `EntryFloor`, `CliqueLimit`, `Settings::with_yield_settings`, `IncrementalSettings`, `IncrementalCap`, `PrescreenBits`, `Settings::with_incremental`): replaced `BTreeSet` dirty-row tracking in `DirtyQueue` with bitset-deduplicated row/column queues, `BinaryDirty` clique-rebuild gating, and `Working::consume_rewritten`; added O(1) incremental `Span::update_term` updates across `Activity`, `ProbeEngine`, `pass::coefficient`, and `CliquePass::tighten_bounds` plus bounded `coeff_tighten_sweeps`, `RowMath::{gcd_u64, prescreen_divides_i128}` fast paths, precomputed `emit::run` column flag tables, and per-pass `YieldController` gating across presolve stages.
- `feat(cuts)`: generalized lifted flow-cover and strong Chvátal-Gomory separation over `milp-cuts` (`FlowConfig`, `StrongCgConfig`, and `CutSettings::{flow, strong_cg}`): indexed variable upper and lower bounds from `Structure::{vubs, implications}` and two-variable base rows over `BinaryLiteral`s (`VarBoundsIndex`, `VarBoundLink`), supported non-zero variable lower bounds, variable-bound offsets, and VLB-bounded inflow/outflow terms via capacity/breakpoint-shift/lower-bound-jump decomposition (`SlackKind::{LowerBound, VlbResidual}`), and extended `strong_cg` continuous elimination to support non-zero/negative-factor VUBs and finite column lower/upper bounds.
- `perf(mip)`: added cut-aware global Farkas conflict clause learning and propagation (`ConflictLimits::max_learned_clause_len` default `16`, `ConflictAnalyzer::{analyze_farkas_with_cuts, farkas_row_to_clause_with_trail, farkas_row_to_clause_with_lp}`) across node LP infeasibility and non-certified strong-branching probe closures, forwarded clause-propagated trail tightenings into `NodeLp::tighten`, skipped empty-trail watched-clause sweeps in `ConflictClauseStore::propagate`, and cached epoch-synchronized `WorkerClauseSync` state across parallel worker slots (`SharedArcCache::clauses_rev`).
- `perf(simplex)`: added configurable bounded power-of-two Ruiz equilibration (`tolerance::Equilibration`, `Scaling::equilibrated_with`) with early stopping on `target_spread` or non-improving passes, exposed `wide_aspect_ratio` and `cs_bound_scale` on `tolerance::Pricing`, and expanded exact `i128` LP presolve (`PresolveConfig`, `presolve_with_config`) with continuous row-activity bound propagation (`RowStats::activity_tightenings`), inequality/dual implied-free column singleton substitution (`ColumnStats::dual_col_singletons`, `Reduction::SubstitutedScaledCol` with exact `milp-lp` postsolve reconstruction), hypersparse density gating on equality doubletons, and multi-objective GCD/offset tracking (`PostsolveStack::{objective_gcds, objective_offsets}`).
- `perf(simplex,exact)`: added 4-row-blocked dense trailing-block LU elimination (`eliminate_block_{4,3,2,1}`), raised default `DENSE_BUMP_MAX_ROWS` to `256` with configurable `tolerance::{DenseBump, DensityRatio}` on `tolerance::Pivoting`, switched `upper_table::Order` to lazy `> 25%`-hole compaction (`DenseSource`) with inline hole skipping in `Upper` sweeps, reused `Shortlist` scratch buffers in `pricing_selection` with direct child frontier seeding in `Ranking::top`, cached a resizable `tableau_workspace` on `Engine` across repeated `Engine::tableau` views (`Scattered::resize` / `Bitmap::resize`), and replaced `BTreeMap`/`BTreeSet` Markowitz elimination in `milp_exact::linear` with sorted `Vec` row/pivot buffers (`DenseEquation`, `PivotRow`, `MarkowitzState`, reusable `merge_buf`, and dense back-substitution).
- `perf(cuts,mip)`: added immutable per-level `separate::BaseCache`, copy-on-write `CutPool::fork_overlay` (fixing `LocalCutStore` sibling-branch ref aliasing), `ProofRetention` (`LiveOnly` vs `ArchiveOnEvict`), cached `Cut::norm` / precomputed cut hash and tombstone-free `CutPool` storage, `LpSolver::replace_objective` / persistent `InteriorPumpLp`, `CandidateEvaluator` integral pre-screening, `HeurClockMark` split metering, local node primal routing to tree `Rins`, and typed `SelectionConfig`, `CutScheduleConfig`, `CutFamilyBoost::Adaptive`, and `HeurPaceConfig` controls.
- `fix(core,mip,milp)`: evaluated `Rule::Tolerance` holds in exact rational arithmetic without integer flooring, evaluated rescaled level tolerances in unscaled original objective space (`ObjectiveRescale::{rule_tolerance, hold_limit}`, `Rescale::hold_limit`) across `HoldTable`, `Certificate`, `check_point`, and standalone `with_rescale` solving (mapping `ViprError::NonIdentityScaling` to `SolveError::IncompatibleOptions`), tightened fractional holds onto integral objective grids and validated scaled coefficients, RHS, and clipped row activities without `ceil` relaxation in `apply_exact_holds_to_problem`, stopped unsettled `Exact` levels by default (`UnsettledExactPolicy::Stop`) while preserving `first_unsettled_stop` across subsequent completed levels, clamped per-level `LevelOptions::work_limit` to the remaining global `work_limit` while blocking unsettled advancement once exhausted, and validated clipped row and non-steered objective activities against `±2^53` in `model::Builder::build` (`BuildError::ActivityLimitExceeded`).
- `perf(lp,cuts,mip)`: added `NodeLp::load_basis_or_adapt` for cross-worker warm-start basis adaptation (preserving `load_basis` as the zero-overhead fast path), deduplicated global cuts across workers with `CutPool::commit_cut_dedup`, restored depth/budget-gated local-subtree tree cuts with `sync_subtree_node_cuts`, removed the parallel `cglp.stall_limit = 1` clamp, and scaled frontier pop cadence via `select_pop_strategy_for_workers`.
- `perf(mip)`: restricted parallel shallow strong branching to single-node frontiers (`frontier_len <= 1`) and `>= 2` probe candidates, bounded `run_strong_branch_probe_task` within a deterministic `ClockFrame` (`probing.budget.work`) while skipping basis reloads on empty probe batches, and passed pre-ordered candidates into `spawn::branch_fractional_inline` (`select_branch_ordered_into_delta` / `InlineBranchInput`) to avoid redundant candidate sorting.
- `perf(cuts,mip)`: reactivated deactivated pooled cuts when re-offered in `CutRound::run` instead of re-appending duplicate row references, added `CutPool::active_cuts_valid_at` so `SharedArcCache::refresh_cuts` omits parked `Pooled` cuts, added O(1) zero-VUB early exit in `flow::separate`, and allowed bounded degenerate root-cut stall rounds in `run_root_cuts` (`ROOT_CUT_STALL_LIMIT = 2`, `ROOT_CUT_STALL_MIN_APPLIED = 16`, `ROOT_CUT_RESOLVE_FLOOR = 262_144`).
- `perf(mip)`: eliminated parallel startup and barrier bottlenecks in `milp-mip` by upgrading `Execution::Dedicated` to a solve-scoped persistent `ThreadPool` with lazy parallel helper slot initialization (`BarrierRunner`), running root rounding inline before parallel root dispatch with canonical worker slot mapping and post-incumbent root/tree heuristic budgeting (`<= 1` tree heuristic and `<= 1` sub-MIP per epoch), and batching post-incumbent multi-worker search with `10_000`-pivot / `16x`-slice parallel LP chunks and up to `12`-node work-sliced local worker subtrees.
- `fix(core,lp,mip)`: calibrated `WorkClock` default simplex-pivot and node weights against calibrated deterministic work scaling; bound completion dual-simplex calls and root node LP solves into `ClockFrame` chunks so `WorkLimit` and cancellation react deterministically inside large LPs; added O(1) maximum-term-spread slack pruning in `ActivityState::propagate`; upgraded `lp_free` (`lock_fixing_detailed` exact 1-opt interval sweep plus multi-pass propagation dives and `FeasibilityJump` convex piecewise-linear landing with incremental conflict/gradient tables and `JumpRowMode::{WidenedContinuous, UnwidenedAllColumns, PureIntegerRows}`); fixed `DivingDriver::run_inner` batch-retry undo order plus early tree diving cooldown handling and `Rens` fractional-box fallback; bounded sub-MIP child presolve frames and transferred presolve work counts; enforced root-heuristic and LP-free walk caps with redundant post-LP walk skipping when a pre-LP incumbent already exists; and balanced post-incumbent `Plunge`/`Policy` frontier alternation and tight-gap tree-heuristic throttling.
- `fix(workspace,mip,milp,cli)`: enforced `Budget::Ticks` via `ClockFrame` and post-chunk checking in pure-LP auto-dispatch, cleared denominators via LCM/GCD in `Rescale::unscale_integral_ray` for scaled unbounded MPS rays, enabled `milp solve --vipr` and full problem-header `milp verify` on unscaled `MAXIMIZE` MPS inputs, added `Options::pure_lp_dispatch` so `--mode milp` executes the branch-and-cut executive on pure LPs, dropped `milp-core` from `milp-cli` and unused `milp` from `milp-bench`, disabled default `rayon` on `criterion` and banned `rayon` in `deny.toml`, synchronized `fuzz/Cargo.lock`, isolated default-feature CI test runs per published crate, and tightened `specs/LexHoldAndValidity.tla` for exhaustive TLC verification.
- `fix(mip,presolve,milp)`: enabled working multi-level `Options::level_overrides`, preserved lazy-family fixed columns in presolve emission, uncrushed/recomputed root recession rays in original coordinates, set exact `dual_bound` upon `LevelVerdict::Optimal`, detected contradictory exact root lazy cuts cleanly, ensured tie-breaking branches unfixed tie columns when vertices are integral, and propagated cumulative work limits across lexicographic levels.
- `fix(mip)`: tightened parallel VIPR 1.0 certification and coordinator barrier state across
  `is_gap_closed` open leaves, strong-branching `BranchChoice::Prune` dual-side closures,
  `pending_sb` / `paused_nodes` barrier cutoff pruning, full `StepScope` / ancestor-ownership
  validation in `stitch_epoch_fragments`, and per-level `LevelOutcomeRecord::vipr_proof`
  retention in `LexOrchestrator`.

### Added

- `feat(mip,bench)`: added deterministic phase work-share telemetry accessors (`SearchMetrics::{phase_share_pct, all_phase_raw, all_phase_shares_pct}`) in `milp-mip` and `--phases-out` per-instance phase share export (`RunArgs::phases_out`) in `milp-bench`.
- `feat(mip)`: added LP-free binary implication dependency-graph (`milp_mip::primal::dep_graph::{DepGraphSearch, DepGraphRequest}`) and bounded MRV clique/set-partitioning (`milp_mip::primal::rapid_clique::{RapidCliqueDfs, RapidCliqueRequest, RapidCliqueMode}`) constructive heuristics, top-4 `SubMipIncumbent::pool` (`record_solution`), `SubMipHints::solution_pool` (`with_solution_pool`), and `SubMipRunner::{build_crossover, build_dins, start_crossover_session_with_cancel, start_dins_session_with_cancel}` neighborhoods.

- `feat(bench)`: expanded `SuiteKind::Multilevel` (`crates/milp-bench/src/multilevel.rs`) from 16 to 22 deterministic instances across 6 general OR families by adding `cond_card_cover` (`cond_card_cover_{30x15,60x25,100x30}` with complemented `v == 0` cardinality-violation indicator, VUB linking, global cardinality cap, min-max resource epigraph, and 3 lexicographic levels) and `wide_sparse_assign` (`wide_sparse_assign_{200,500,1000}` with wide sparse block partitioning, shared group load totals and activity VUB indicators, and 2 lexicographic levels), updating suite docs and tests accordingly.
- `feat(presolve)`: added complementary binary-branch tightening and branch-elimination records (`Record::ComplementaryTightened`, `Record::ComplementaryBranchEliminated`, `Contradiction::ComplementaryPair`) with `replay` dependency/contradiction verification and integration coverage in `crates/milp-presolve/tests/indicator_presolve.rs`.
- `feat(mip)`: added the Balas-Carrera Lagrangian set-covering and set-partitioning constructive heuristic (`milp_mip::primal::set_cover::{SetCover, SetCoverRequest, SetCoverOutcome}`, `HeuristicId::SetCover`) wired into root walk repair and in-tree heuristic dispatch.

- `feat(bench,mip)`: added the deterministic 16-instance `SuiteKind::Multilevel` benchmark suite (`crates/milp-bench/src/multilevel.rs`) across four general OR multi-objective families (`block_assign_part`, `fac_cap_minmax`, `sparse_bundle_setpack`, `multi_knap_fixed`; `500–5,000` variables, `2–8` lexicographic levels, `builder.indicator` / big-M VUB linking, and `holds::LevelOptions` overrides via `SolveOptions::level_overrides`) with deterministic row/column permutation and `--only` filtering; added `--raw-work-limit` (`RunExecArgs::raw_work_limit`), anytime telemetry (`BenchAnytime`: `levels_done`, `has_incumbent`, `root_heur_pct`, `root_lp_pct`, `rel_gap`, and `BenchRow::nodes_processed`), and smooth aggregate `--gate-low-budget` (`Gate::LowBudget`, `AnytimeComparison`) in `milp-bench`; and expanded `crates/milp-mip/tests/differential_oracle.rs` with 16 compact (`40–120` variables, `2–5` levels) multi-level OR family instances across `bare_reference_config()`, `maximal_config(1, seed)`, and `maximal_config(4, seed)`.
- `test(mip,milp)`: added deterministic `SplitMix64` differential oracle stress suites in `crates/milp-mip/tests/differential_oracle.rs` (64 compact 3–8 variable instances across mixed-integer/continuous constraints, `Side::Free`/wide boxes, shifted outflow VUB/VLB rows, parallel zero-cancelling substitutions, multi-level `Exact`/`Tolerance`/`AbsoluteRatio` + `TieOrder`, and symmetric blocks comparing bare reference vs maximal all-features at `workers = 1` and `workers = 4` with exact repeatability) and `crates/milp/tests/differential_oracle.rs` (32 `milp::Model` instances covering multi-level holds and tie-breaking, `IntegralOnly` and `Fractional` `LazyFamily` constraints under presolve and cuts, and `solve_certified` VIPR verification agreement).
- `feat(lp,mip)`: added exact colored bipartite symmetry detection and component-separated symmetry handling:
  - Added `milp_lp::symmetry` (`detect_symmetries`, `SymmetryOptions`, `SymmetryDetectionOutcome`, `SymmetryModel`, `FactorOptions`, `ColumnBox`, `propagate_symmetry`, `PropagationContext`, `SymmetryOutcome`, `Tightening`, `PropagateReason`, `TieAction`) constructing an exact colored bipartite graph `(V_col U V_row U V_tie, E)` without floating-point tolerances, performing smaller-half `1-WL` equitable partition refinement and deterministic leftmost-trace DFS generator search with pointwise-stabilizer-safe union-find orbit pruning, verifying candidate automorphisms against column boxes, integrality, lexicographic objectives, indicators, equivariant holds/lazy families, and `TieOrder`, partitioning moved columns into connected components, and assigning at most one symmetry-handling method per component (`Orbitopal` walk-consistent block `S_k` fixing, `Lex` propagation along the canonical `Omega` walk, or dynamic `Orbital` fixing on `tie-fixing` components).
  - Added `SymmetryConfig`, `SymmetryDetectionPoint` (`FirstBranch`, `Root`), `TrailReason::{Symmetry, Order}`, `NodeStepKind::Narrowed`, and integration coverage in `crates/milp-mip/tests/symmetry.rs`.
- `feat(core,mip,milp)`: added exact rational/decimal builder and diagnostic APIs — `model::LinearRange<T>`, `Builder::add_indicator_{rational,decimal}`, `Builder::add_level_{rational,decimal}`, `options::UnsettledExactPolicy` / `LevelOptions::with_unsettled_exact`, `solve::HoldKind` / `LevelOutcome::hold_kind`, `Rational::{is_positive, is_negative, as_i128_ratio, numerator_string, denominator_string, to_decimal_string, abs, checked_div}`, `ScaleError::{InvalidHoldRule, ZeroObjectiveScale}`, and `with_rescale` on `milp_mip::solve::{SolveRequest, SolveOptions, holds::ComponentInput}`.
- `feat(cli,bench,testkit)`: extracted Netlib and MIPLIB 2017 benchmark fetching, execution, and paired regression diff gating into the dedicated unpublished `milp-bench` crate (`fetch`, `run`, `diff`), slimmed `milp-cli` to `solve`, `check`, and `verify` without `milp-testkit` or `proptest` dependencies, and rewired `milp-testkit` and `benches/` onto the 12-crate workspace graph.
- `feat(milp)`: added `milp::check` (`check_model`, `check_point`, `check_mps`), `milp::exec` (`Execution`, `ThreadPool`, `WorkerCount`), `Options::cancel` / `Options::seed` / `Model::solve_with_cancel`, parallel `CertifiedOptions::execution`, and `examples/check.rs` / `examples/warm_start.rs`.
- `feat(mip)`: enabled parallel `workers = N` certified VIPR 1.0 subtree stitching in `milp-mip`
  (`vipr::stitch` with worker-local `WorkerProofFragment`s, `ViprEpochSnapshot`, `ProblemBasis`,
  `ProofSink`, and canonical `WorkerId`-ordered epoch-barrier stitching into `ProofDag`), lifting
  the single-worker prerequisite restriction across `Inline`, `Dedicated(N)`, and `Pool`
  backends while preserving gridded `CutoffRef` discharge across `Optimal`, `Infeasible`,
  `WorkLimit`, `MemoryLimit`, and `Cancelled` outcomes and byte-exact determinism across worker
  schedules.

- `feat(mip,lp,cuts,presolve)`: hardened executive concurrency/conservation invariants and expanded
  root/tree separation and primal heuristics:
  - Conserved global lower bounds across `NodeStore::take_paused`/`resume_paused` and
    `SharedState::commit_epoch_barrier`, prevented silent drops of unsolved/budget/cancelled nodes
    or empty strong-branching reductions, preserved strict `ClockStackPrefix` invariance across
    `Dedicated`/`Pool`/`Inline` dispatch and pure-LP chunking, enforced single shallow strong
    branching per epoch and full frontier restoration/state clearing on `CleanFrontier`/`RestartRoot`,
    and enforced full `HoldTable`/`After(k)` validity checks across lexicographic components,
    `WarmStartHandoff`, `LevelContext`, and conflict-clause premise strengthening.
  - Added exact reduced-cost collection (`CollectReducedCosts`, `SafeReducedCostTable`) for
    safe domain fixing, dimension-gated root `StrongCg`/`Implied` separation, `PopStrategy::PlungeUp`
    and periodic best-bound interleaving, deferred heavy root heuristics (`Pump`/`Sprint`),
    expanded LP-free rounding/lock-fixing/propagation/sweep/jump heuristics (`Rounding`,
    `lock_fixing_detailed`, `ShiftPropagate`), shallow tree `ShiftPropagate`, post-root subtree
    `Rens` retries, and early `stop_on_first` completion in `SubMipSession::step`.
  - Added `Send + Sync` compile-time assertions for public executive/lex types, checked conversions,
    and deterministic `Dedicated(4)` strict-prefix and restart/lex coverage in `tests/determinism.rs`.

- `feat(mip)`: completed `milp-mip` with the deterministic epoch-synchronized branch-and-cut
  executive (`executive` with `EpochCoordinator`, inline fast-path, pure-LP direct dispatch,
  parallel root heuristics and shallow strong branching, intra-epoch chunking with lower-bound
  conservation, `CutPool`/`CutScheduler` barrier synchronization, fixed-coordinate restarts,
  distributed `TreeMemoryLimit` halting, worker-strided `NodeId` allocation, and cooperative
  `CancelToken` propagation via `milp_core::clock::CancelToken::as_atomic`), outer
  lexicographic orchestrator (`lex::LexOrchestrator` with `Exact`/`Relative`/`Drop` holds over
  `Sum`/`Max` components, `Validity` filtering, basis/crossover handoff, and exact twin
  verification), optional single-worker iterative VIPR 1.0 proof emission (`vipr` behind the
  `vipr` feature flag, with explicit workstacks and stack-safe 25,000-depth emission),
  doctested `README.md`, `examples/executive.rs`, `tests/determinism.rs`, and
  `tests/miplib_gate.rs`.

- `fix(presolve,cuts,lp,simplex,spec)`: resolved soundness, validity-join, slot-alignment,
  replay, deterministic work-accounting, clean-room citation, module-level import hygiene, and
  TLA+ invariant/state-space findings across `milp-presolve` (VUB direction/sign extraction,
  fixed/substituted objective offset emission, parallel-column tie ordering and cascading merges,
  protected row/pinned objective guards, open-endpoint `Implied::of` spans, work-budget stop
  propagation, `BoundSubstituted`/`ProbedSubstituted`/record replay checks, and general-integer
  property enumeration), `milp-cuts`/`milp-lp` (negative non-VUB lower-bound relaxation in
  `flow`, VUB validity joins in `flow`/`mir`/`strong_cg`, `Origin::Level` and
  `GomoryScope::Level` validity derivation in `cglp`/`gomory`, actual row-side premises in
  `implied`, local cut proof preservation in `CutPool`, held-row clamping and 1-to-1 bound-side
  slot alignment/authority gating in `NodeLp`), `milp-simplex` (exact subnormal construction in
  debug builds and module-level test imports), and `specs/` (`EpochCoordinator`,
  `LexHoldAndValidity`).
- `feat(cuts)`: added the published `milp-cuts` crate with zero `milp-simplex` types in its public
  API, implementing nine exact cutting-plane separators (`Knapsack`, `Mir`, `Clique` with
  odd-cycles over `milp_lp::structure::Structure`, `ZeroHalf`, `Flow`, `StrongCg`, `Gomory`,
  `Implied`, and cooperative-cancellation `Cglp` via `Engine::solve_with_cancel`), exact
  `i64`/`i128` validation and eviction-safe `CutProof` derivation archives, a `Validity`-scoped
  persistent `CutPool`, a persistent cross-node `CutScheduler` with canonical
  `WorkerCutSnapshot` synchronization, and simplex-free `milp_lp::node::NodeLp` opaque iterate,
  tableau, bound-authority, and active-cut read views.
- `feat(presolve)`: added the standalone `milp-presolve` crate with zero `milp-simplex`
  dependency, implementing exact `i128`/rational MILP reductions (activity tightening, implied
  integers, GCD scaling, binary coefficient tightening, parallel rows, equality/singleton
  substitutions, clique extraction/subsumption, probing and 2-SAT SCCs, parallel column
  merging, dominance, and dual fixing), `Postsolve` uncrushing (integral, scaled, and exact
  rational), independent infeasibility `Replay` verification, deterministic `PresolveScheduler`
  work-clock and cooperative cancellation control, and `Validity`-tagged `milp_lp::structure::Structure`
  population.
- `feat(format,lp)`: added direct `milp_core::raw::RawModel` conversion and deterministic permutation
  (`milp_lp::mps::{to_raw, to_raw_permuted, from_raw}` behind the `mps` feature), `OBJNAME`
  parsing and writing in `milp_format::mps`, and `#[non_exhaustive]` on `mps::Error`.
- `feat(simplex)`: added cooperative cancellation (`Engine::solve_with_cancel`,
  `presolve_with_cancel`, `outcome::Cause::Cancelled`) with sound LU invalidation on
  mid-factorisation cancellation and `StartBasis::Crashed` fallback preservation at zero pivots,
  and exposed `crossover::EngineSnapshot` (`Engine::crossover_snapshot`,
  `Engine::restore_crossover`) for preserving adaptive selector state across lexicographic levels.
- `perf(exact,core,lp)`: added multi-limb Lehmer GCD (`Rational::gcd`,
  `Rational::from_bigint_parts`) and `i128` ratio fast paths in `milp_exact`, unit-scale fast paths
  in `milp_core::scale`, common-denominator verification in `milp_core::check::check_raw`, and
  direct scaled basis verification in `milp_lp` presolve postsolve.
- `fix(lp)`: enforced outward rounding on continuous bounds in `ActivityPropagator`, returned
  `NodeError::Invariant` on invalid Farkas lineage joins, classified unreachable completion rows as
  infeasible with activity-clipped nonbasic intervals, honoured cooperative cancellation across direct,
  session, presolved, and polished LP paths, and hardened crate boundary isolation.
- `feat(format)`: added exact rational `.sol`, `.sol.gz`, and `.json` solution codec (`sol`)
  backed by `milp_exact::number::Rational` and a runnable `vipr_verify` example, and removed dead
  `expected` and `reference` modules.

- `feat(core)`: added backend-free domain bounds/ranges (`domain`), lightweight row origin
  identifiers (`row_origin`), worker-local deterministic `WorkClock` / `ClockView` / `ClockFrame`
  stacks and `GlobalClock` (`clock`), bounded `ThreadPool` epoch execution (`exec`), unscaled
  exact-decimal `RawModel` (`raw`), `ExactScaler` with lossless `Rescale` (`scale`), and
  independent exact verification (`check`), plus the `clock_and_scale` example.

- `feat(simplex,testkit)`: added exact equality doubleton elimination (`presolve::Stats::doubletons`),
  Dixon $p$-adic basis reconstruction fallback in `milp::lp`, and lossless published MPS row
  splitting and slack/surplus normalization in `PublishedMps::read`.
- `feat(presolve)`: added generalized unit-span `[l, l + 1]` probing and clique/implication
  extraction, sparse VUB/VLB `ImpliedBound` and knapsack star-clique extraction, small-integer
  probing and boundary shaving, single- and multi-clique row subsumption
  (`Record::{CliqueRowRemoved, CliqueSideDropped}`), and `Stage` slack-side lock skipping with
  `Replay` and `Chain` verification.
- `feat(cut)`: added localized lift-and-project disjunctive split cuts (`cut::cglp`,
  `SplitTrace`, `Proof::Split`) with Balas-Ceria-Cornuejols modular split strengthening and VIPR
  `Split` derivation support, root Gomory work budgeting (`GridProgress`, `ResolveSource`), and
  semi-bounded column handling in `exact` and `zerohalf` separation.
- `feat(search)`: added depth `<= 4` reduced-cost bound propagation, scaled incumbent polish and
  cutoff-jump intermediate retries, two-node `early_rins`, soft-RINS (`Neighbourhood::soft_of`),
  `LocalBranching` (`neighbourhood::Radius`), and `Proximity` child neighbourhoods, plus public
  settings and controls (`HybridMode`, `NodeCutGate`, `RootCutProgress`, `StartSet`,
  `ShiftPropagate::run_with_set`).
- `feat(simplex,exact)`: added exact `i128` LP presolve (`milp_simplex::presolve`) with
  generalized implied-free column singletons, dual variable fixing, steering-safe row bound
  retention, and primal postsolve reconstruction (`PostsolveStack::restore_dyadic`),
  `Builder<Pending>::lp_objective` for wide single-level LP objectives, `Crash::Auto`, and exact
  `Value` arithmetic helpers (`Value::{ZERO, from_i128, checked_add, checked_sub, checked_mul_i128}`).
- `feat(presolve)`: added multi-round adaptive binary probing, work-capped binary clique and
  implication graph passes with iterative Tarjan SCC harvesting, single-side `Between` drops,
  shifted-binary `[l, l + 1]` coefficient tightening, mixed-row GCD scaling, hub-aware
  `Substitute` batching and relaxed degree-2 equality substitution, 256-bit `Canonical`
  parallel-row merging with dominance fallback, and unboxed presolve staging with full `Replay`
  proof verification.
- `feat(search)`: added sound 1-UIP conflict learning and minimization (`AnalyzeClosed`), hybrid
  conflict-driven reliability branching, and bounded root restarts (`Restarts::Bounded`).
- `fix(search)`: stopped first-level portfolio execution as soon as a level closes as tied
  (`Closure::Tied`), preserving strict prefix determinism under larger work budgets.
- `fix(completion)`: added a `1e-12` strict-tolerance retry in continuous completion when an
  equilibrated optimal basis fails exact row/bound verification due to scaled feasibility slack.
- `feat(cut)`: added `milp_core::cut::scheduler` (`FamilyScheduler`, `RoundAllocation`,
  `DensityControl`, `FamilyTelemetry`, `Slot`, `ContextMode`, `CglpMode`, `GridStep`,
  `FamilyState`) for online per-family bandit budgeting, exponential cooldowns, rolling LP-tick
  pool density control, and marginal dual-gain-per-tick round termination.
- `feat(search)`: added work-driven adaptive effort control (`milp_search::effort`,
  `tree::settings::Settings::effort`, `tree::settings::Level::root_sprint`,
  `settings::written::search_modes::{Effort, EffortSpec}`) and a post-root-cut early primal sprint
  (`FirstPoint`, `FastDive`, `RootRens`, `ShortJump`).

- `feat(presolve)`: added `BTreeMap`-backed incremental `WorkingObjective` patching and `ObjHit`
  substitution pivot ordering, sparse-first clique/implication extraction lifted to 100,000 rows
  with `SccWorkBudget` and clique bound tightening (`Record::CliqueTightened`,
  `Contradiction::{CliqueRow, CliqueColumn}`) verified in `Replay`/`Chain`, yield-gated unit and
  integer probing, and divisible non-unit equality substitution (`extract_divisible_formula`).
- `feat(cut)`: generalized integer lift-and-project split cuts (`SplitDomain::IntegerFloorCeil`,
  `NormKind::Structural`, `TightBucket`-ordered disjunctions, `CglpPass`), added knapsack GCD
  weight/capacity pre-scaling and descending-ratio `F_1` fixing, expanded C-MIR pairwise-GCD
  scaling divisors, added stall-throttled large-LP separation
  (`RoundReadingPolicy::ThrottledOnStall`), and widened the orthogonality selection window.
- `feat(search)`: decoupled structural polish budgets (`PassOutcome`) with `Past::Unbounded`
  default share, enabled `HybridMode::Always`, `within_gap` no-incumbent plunging,
  `RapidStarts::Extended`, `Thrift::Share(1/2, 8)`, and fixing-only `Restarts::Bounded`, and
  added pump stage stall abort with feasibility-jump repair, expanded `lp_jump` schedule, and
  `Landing::of_biased` objective/LP tie-breaking.
- `fix(simplex,core,search)`: reset `Breakpoints::merge_overflow` sort state when `overflow` is
  empty, excluded lazy dense caches from `Order::PartialEq` and dirtied cache on diagonal test
  overrides, guarded `Etas` link sentinels and sorted `ReducedRow.terms`, tracked dead-row
  removal dependencies in `Chain`, accumulated `WorkingObjective` terms in exact `i128`, retired
  clique witnesses on all incident bound changes, gated `CglpPass` transitions on actual CGLP
  execution, and tightened strict prefix budget accounting across `Steered`, `Cutoff`, and
  `Rescue`.

- `feat(simplex,milp)`: added GCD-normalized scaled-parallel LP column merging
  (`presolve::ParallelKind`, `presolve::Reduction::ParallelScaledMerged`) with exact rational
  postsolve reconstruction (`PostsolveStack::restore_dyadic`) and `BigInt` verification.
- `feat(presolve)`: added dual-fix-before-clique ordering, pre-parallel equality doubleton
  contraction, live-column clique gating (`ColumnScope::Live`) with enlarged clique/row limits and
  `ProbeYieldGate(32)`, and singleton equality bound-to-range substitution
  (`Record::BoundSubstituted`, `Change::BoundSubstitute`) with full `Replay` and `Chain`
  verification.
- `feat(cut)`: expanded CGLP disjunction/column/pivot caps with Gomory cut deduplication and
  stall stopping, added pure-continuous chain bases and unbounded continuous elimination in C-MIR
  with fractional divisor seeding, added bounded-first one-sided unbounded `ZeroHalf` separation,
  and added selective multi-divisor `StrongCg` integer strengthening.
- `feat(search)`: added depth-decayed lookahead (`LookaheadSchedule`, keeping default
  `LookaheadSchedule::Fixed`), per-node probe work caps (`NodeProbeCap::DepthScaled` default),
  `PreLpScope`, `WalkFocus`, and Phase-II objective polishing (`PhaseTwoResult`),
  switched defaults to `HybridMode::UnobservedOnly` and `Thrift::Share(7/8, 8)`, added
  batch-confidence mixed LP diving, and distinguished node-leaf completion proof obligations
  (`proof::Optimality`, `Refusal::undecided`, `Acceptor::accept_source`) so unproved or
  undecided exhausted leaves remain `Visited::Stuck` and preserve valid LP dual bounds.
- `fix(simplex,core,search)`: bounded Devex stall cooldown (`Standing::Cooling`), added dense
  trailing-block LU factorization (`16..=128` rows, `>= 75%` density), guarded `NaN`/non-finite
  entries and scan accounting in `DenseBump`, added `NodeLp::reset_on_fault` (`Engine::renew`)
  for sound single-node `Solved::Broken` recovery, added root retry fallback branching on
  unfinished root LP solves, and avoided duplicate selective `StrongCg` runs when
  `Family::StrongCg` is enabled.

### Changed

- `perf(simplex,lp)`: added a bounded Phase-II primal simplex cleanup fallback (`dual::cleanup`) when unperturbed dual-cleanup rounds exhaust (`Basis::recompute_duals`, `Pivoting::{ftran_column, ftran_flip, pivot_row, primal_exchange}`), division-free cross-multiplied CHUZR selection (`CrossBest`) for un-shortlisted candidate scans (`dual::pricing_selection`), wide-aspect exact DSE locking (`Account::for_shape`), clamped cancellation-aware weight updates (`dual::pricing_weight`), incremental `Breakpoints` passes (`dual::ratio_collect`, `dual::ratio_dense`), `Optimum::get_direct` / `Solution::safe_direct` direct safe-bound queries (`BoundEvaluationPolicy::{OnDemand, SteeringOnly}` in `milp_lp::node`), `Crash::Auto` initial completion pass (`completion::solve`), and row-ray `Ray` emission (`Solution::{row_ray_candidates, row_ray}`).
- `perf(presolve)`: added triggered indicator bound promotion (`pass::indicator::{promote_triggered_indicator_row, promote_triggered_for_literal}`, `IndicatorIndex`), row-switch priority candidate selection, two-literal and disjunctive covering probing (`DisjunctiveScratch`, `check_disjunctive_covering`, `extract_probe_at_most_one`), and full `replay` dependency/contradiction verification across `pass::probe` and `pass::indicator`.
- `perf(cuts,mip)`: added fallback VUB/VLB elimination of unbounded remainder columns during exact cut relaxation (`exact::{FallbackContext, RemainderSub}`, `Derivation::{build_cut_with_fallback, build_cut_bounded_dynamism_with_fallback}`, `separate::finalize_cut_with_fallback`), GUB-link implied-bound cut emission (`separate::implied::{emit_gub_link_cuts, emit_upper_gub_form}`), triplet partner aggregation (`separate::mir`), quantile divisor sampling in `separate::strong_cg` (`StrongCgConfig::max_divisors` increased from `8` to `25`), `u64`-packed GF(2) parity elimination (`separate::zerohalf`), and expanded `StrongCg`/`Implied` family gating in `milp_mip::schedule::effective_cut_families`.
- `perf(lp,mip)`: wired `CliqueRecord` and `ImplicationRecord` watch-list propagation into `milp_lp::propagation::activity::ActivityPropagator` (`from_problem_with_structure`, `with_cliques`, `with_implications`, `with_structure`), added coupled-equality 2-opt repair (`repair_coupled_equality_two_opt`) in `primal::jump_walk`, unlocked extended `DiveStrategy::{BasisRoom, Conflict, Pseudocost}` (`DiveStrategy::COUNT = 8`) strategies in `DiveBanditLedger`, added structure-propagated restarts and mid-round repair to `FeasibilityPump`, and added `is_sparse_wide_mip` fast pre-LP budgeting in `solve::root_heuristics`.

- `perf(presolve,lp,cuts,mip)`: extracted generalized upper bound (`GubTerm`, `GubLink`, `GubLinks`) epigraph and negated-clique structures in `milp_presolve::structure` (`MAX_GUB_LINKS`, `MAX_GUB_ROW_LEN`) and `milp_lp::structure::tables`, wired two-way GUB propagation into `milp_lp::propagation::activity::ActivityPropagator` (`from_problem_with_gub_links`, `with_gub_links`, `PropagationOrigin`), projected facility-style VUB bases into `milp_cuts::round::CutRound` and GUB-partitioned DP lifting into `milp_cuts::separate::knapsack`, and added GUB implication conflict explanations (`milp_mip::node::explain::explain_gub_implication`).
- `perf(mip)`: upgraded `milp_mip::node::conflict` with flat CSR conflict clause storage (`ConflictClause`, `DEFAULT_MAX_CLAUSES`, `DEFAULT_MAX_WIDTH`), separate lower/upper watched-literal propagation, activity/LBD clause management, and recursive clause minimization; added generalized-integer/continuous relaxation contributors (`RelaxContributor`) in `milp_mip::node::explain` and `ResolutionContext::resolve_1uip_in`, per-side symmetry taint tracking (`lower_depth`, `upper_depth`, `lower_reason`, `upper_reason`, `earliest_symmetry_depth`) in `DomainTrail`, GCD-reduced fractional hold scaling (`scale_fractional_hold_row`) in `solve::holds_apply`, and multi-start four-pass sorted-breakpoint `i128` repair in `primal::shift::ShiftPropagate`.
- `perf(presolve)`: tracked mutable `WorkingIndicator` lifecycles in `working::Working` without blocking indicator rows as `Protected` `Aside`, wired exact integer indicator resolution, big-M tightening, and complementary binary-branch pairing (`pass::indicator`, `PassKind::Indicators`, `YieldSettings::indicators`), and added `exact_partition_literals` clique extraction.

- `perf(simplex,milp)!`: replaced dimension-threshold cliffs with prefix-deterministic work-driven
  `Crossover` controllers across FTRAN/BTRAN solve routing, refactor-boundary DSE/Devex pricing,
  CHUZR scan/heap selection, LU rebuild scheduling, solve-error hysteresis, active-block density,
  `Crash::Auto` triangularity, and `O(nnz)` LP presolve yield gating; removed 12 obsolete
  threshold fields (`dse_recompute_rows`, `heap_rows`, `devex_window`, `devex_windows`,
  `devex_above`, `devex_below`, `devex_row_above`, `devex_row_floor`, `devex_row_rows`,
  `devex_stall`, `devex_stall_pivots`, `devex_stall_multiple`) from
  `milp_simplex::tolerance::Pricing`.
- `perf(presolve)`: replaced problem-wide row, column, and nonzero lockouts with deterministic
  `YieldController` complexity budgeting and priority ordering across clique extraction,
  implication graphs, bound tightening, subsumption removal, coefficient strengthening, probing,
  parallel-row merging, and equality substitution while preserving `Replay` parity.
- `perf(cut)!`: replaced generator size and round-count cliffs across CGLP, C-MIR, Strong-CG,
  Zero-Half, Clique, Gomory, and `Round` with `FamilyScheduler`-paced continuous work budgets and
  rolling LP-pressure pool density filtering (removing `Standing::ROUNDS` and `Ending::Rounds`).
- `feat(search)!`: updated `Settings::default()` to `EffortMode::Adaptive`,
  `level.root_sprint = Switch::On`, `thrift = Thrift::Off`, and
  `node_probe_cap = NodeProbeCap::Off`; replaced node-modulo and size-cliff heuristic schedules
  with LP-tick cooldowns, exponential backoff, and progress resets; and guarded strong-branching
  probe floors and stale hot-start recovery.

- `perf(simplex,lp)`: added sparse `Etas` row/pivot linking, dense/hole-compacted `Upper` order
  sweeps across solve routes, lazy `Ranking` shortlist bitsets and `max_dirty` pricing, dynamic
  two-bucket ratio windowing and `REACH_DENSITY`/`WALK_CROSSOVER_ROWS` thresholds, degree-2
  doubleton LP presolve, and a `128x128` LP presolve gate.

- `perf(simplex)`: added LU base-threshold promotion after repeated solve errors on large bases,
  `Upper` column/row compaction across solve routes, `O(1)` submatrix drop unlinking, paired
  `Lower` links, deferred CHUZR shortlist pricing (`Ranking::top`), and wide-matrix dense pricing
  and dynamic ratio probe tuning.
- `perf(simplex,lp)`: raised `Coefficient::LIMIT` (and `PublishedMps::COEFFICIENT`) from `2^40` to
  `2^46`; wired exact LP presolve, `BigInt` primal postsolve verification, `1e-12` basis polishing,
  and `>10k`-row `Trigger::Amortised` refactorisation into `direct_lp` and the benchmark runner;
  and added `Nonbasic::empty`, lazy `Vertex` allocation, pooled `Proof` scratch, and small-vec
  `Upper::replace` fast paths.
- `perf(cut)`: improved `Flow` cover lifting, extended Gomory `k in [1, 2, 3]` with `RelaxedTrace`
  VIPR support and premise deduplication, added capped C-MIR multi-row aggregation, Letchford-Lodi
  k-split `StrongCG` integer strengthening, and capped general-integer `ZeroHalf` separation, and
  added `Score::Integral` scaling and `O(K)` orthogonality selection presets (`Settings::balanced`).
- `perf(simplex)`: added reverse-rank packed rows in `Upper` (`ftran`/`btran`), `O(1)` twin-indexed
  LU table removals, 512-eta `[u128; 4]` `ftran_row` bitmask walks, `Trigger::Amortised` rebuild
  cost accounting, sparse general ratio scans and sampled Pass-2 slope-absorbing window collection,
  branch-free dense chunk and fused lower/general ratio scanning, SIMD `step_dense_lower`,
  branchless `Upper::ftran`/`btran` walks, hoisted Forrest-Tomlin replacement work buffers, and
  row-GCD / column-GCD / coupled `[10, 2, 5]` MPS scaling with common-denominator
  `LpChecker::optimum_scaled_with_primals` verification in `milp-testkit`.
- `perf(exact)`: added branchless Mersenne prime division, cache-striped transpose, zero-allocation
  recursive base-$p$ Karatsuba multiplication in `milp_exact::dixon` reconstruction, fast
  short-token parsing in `Decimal::from_str`, and zero/unit fast paths in common-denominator
  verification.
- `perf(format)`: added deterministic open-addressed symbol lookup (`NameMap`) and direct fixed-field
  parsing in `milp_format::mps`, plus direct base-10 integer scaling in `milp-testkit`.
- `perf(lp)`: enabled `Scaling::Equilibrated` by default on `Model::solve` (`direct_lp`) and
  `milp::lp::Solver`, removed unnecessary `BigInt`/Dixon allocations for zero-structural bases and
  `i128`-verified solutions, and eliminated per-row term copies in pure-LP completion.
- `perf(cut)`: upgraded knapsack cover separation with exact sequential DP up-lifting, `F_1` fixing
  and down-lifting, dual cover ordering, and Balas descending-prefix lifting for large covers; fixed
  unit-binary packing and covering detection in `ClassBases::packing`; and added an optional
  `max_depth` filter on node-level cut rounds.
- `perf(search)`: enabled incumbent-seeded objective-cutoff jump polishing and root LP-jump polishing
  for near-proven mixed models (`gap <= 20`) via exact continuous completion, added LP-steered
  rescue fallback after unseeded feasibility jump, added post-rescue `TreeRens` fallback and
  heuristic backoff, and scaled no-incumbent dive limits on wide models (`rows >= 1,500`, `cols <= 8,192`).
- `refactor(cli)`: added structured `milp bench diff` summary output and `Gate` regression checks.
- `ci(workflows)`: installed the `rust-src` rustup component in CI workflows matching `flake.nix`.
- `refactor(facade)`: unified `milp::exact::Rational` and `milp::solve::Value` into a single
  canonical `exact::Rational` with a fast 128-bit reduced-fraction path and transparent
  arbitrary-precision promotion.
- `refactor(lp)`: removed redundant `Lp*` prefixes in `milp::lp` (`Status`, `Outcome`, `Error`,
  `Ray`) and added `Model::to_lp_solver` / `Model::into_lp_solver` with `Solver::var_for` and
  `Solver::row_for` handle mapping.
- `refactor(facade)`: trimmed domain-specific `options` (`PostPolish`, `TieBudget`), `solve`
  (`PolishHook`, `PolishContext`), and `lazy` (`LazyCapabilities`, `LazyLockDirection`) hooks
  from the public `milp` facade while keeping calibrated defaults internally.
- `refactor(core)`: collapsed tiny sibling shards in `milp-core` (`lp/{hold,trail,accounting}.rs`
  and `cut/{separation,node}.rs`) to maintain a pragmatic max-2-level module layout.

### Added

- `feat(mip)`: added LP-free binary implication dependency-graph (`milp_mip::primal::dep_graph::{DepGraphSearch, DepGraphRequest}`) and bounded MRV clique/set-partitioning (`milp_mip::primal::rapid_clique::{RapidCliqueDfs, RapidCliqueRequest, RapidCliqueMode}`) constructive heuristics, top-4 `SubMipIncumbent::pool` (`record_solution`), `SubMipHints::solution_pool` (`with_solution_pool`), and `SubMipRunner::{build_crossover, build_dins, start_crossover_session_with_cancel, start_dins_session_with_cancel}` neighborhoods.

- `feat(presolve)`: added complementary binary-branch tightening and branch-elimination records (`Record::ComplementaryTightened`, `Record::ComplementaryBranchEliminated`, `Contradiction::ComplementaryPair`) with `replay` dependency/contradiction verification and integration coverage in `crates/milp-presolve/tests/indicator_presolve.rs`.
- `feat(mip)`: added the Balas-Carrera Lagrangian set-covering and set-partitioning constructive heuristic (`milp_mip::primal::set_cover::{SetCover, SetCoverRequest, SetCoverOutcome}`, `HeuristicId::SetCover`) wired into root walk repair and in-tree heuristic dispatch. (`0.1.0-dev`)

- `milp-exact`: zero-dependency exact fixed-width wide integers, unbounded big integers, exact
  `Rational` and `Decimal` arithmetic, Dixon $p$-adic linear system solving, and optional `bigint`
  interoperability.
- `milp-simplex`: exact-certified, deterministic bounded-variable dual simplex LP engine with sparse
  LU factorization, dual steepest-edge pricing, equilibration scaling, trailed bound tightening,
  exact primals/duals, Farkas infeasibility proofs, and unbounded recession rays.
- `milp-format`: `.mps` and `.mps.gz` reader/writer, exact rational boxing/scaling/snapping, and
  optional `vipr` VIPR 1.0 proof formatting and independent verification.
- `milp-core`: canonical MILP model, reversible domain/bound trail, node LP wrapper, deterministic
  work budgets, exact presolve/postsolve, exact cutting-plane separation, and exact continuous
  completion.
- `milp-search`: deterministic branch-and-cut search, conflict analysis, primal heuristics,
  lexicographic multi-objective orchestration, exact proof ledgers, and optional `serde` reporting.
- `milp`: caller-facing facade crate with unified LP/MILP modeling (`model`), incremental
  warm-started LP (`lp`), deterministic lazy constraints (`lazy`), transparent options (`options`),
  six runnable examples, and opt-in `vipr`, `mps`, and `num-rational-interop` features.
- `milp-testkit` and `milp-cli` *(unpublished)*: independent exact LP/MILP/MPS checkers,
  brute-force oracle, seeded generators, Netlib+Kennington (109) and MIPLIB 2017 (185) SHA-256
  manifests, and the `milp` CLI (`solve`, `check`, `verify`, `bench`).
- Native Nix flake (`flake.nix`, `.envrc`), GitHub Actions workflows (`ci.yml`, `stress.yml`,
  `release.yml`), and local CI mirror (`scripts/ci.sh`).
- Structure-aware `cargo-fuzz` workspace (`fuzz/` with `mps_parse`, `lp_exact`, `milp_exact`,
  `cut_validity`, and `vipr_verify`), 30 committed regression seeds (`fuzz/corpus/*`) replayed on
  stable Rust via `crates/milp-testkit/tests/fuzz_corpus.rs`, and Criterion microbenchmarks
  (`benches/` covering `exact_math`, `simplex_kernels`, and `cut_separation`).
