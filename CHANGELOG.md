# Changelog

All notable changes to the `milp` workspace crates. All published crates release together at one
workspace version. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
the crates follow [Semantic Versioning](https://semver.org/) as Cargo applies it before 1.0.

## [Unreleased]

### Added

- **Development benchmark panels, node-limit execution, published dual-gap reporting, and statistical dev gate (`milp-bench`):**
  - Added curated MIPLIB development panels `DEV_CORE_PANEL` (`--only dev-core`, 45 instances), `CUT_DEV_PANEL` (`--only cut-dev`, 26 instances), and `FEAS_DEV_PANEL` (`--only feas-dev`, 20 instances) with filter expansion in `milp-bench run` and `milp-bench fetch`.
  - Added `--node-limit <N>` to `milp-bench run` (mapping directly to `milp::options::Budget::Nodes`, with `--node-limit 1` for root-only evaluation and `Horizon::WorkUsed` integral normalization).
  - Added `DualGapComparison` (`published_dual_gap` / `dual_gap_to_opt`) measuring `|opt - bound| / max(1.0, |opt|)` over paired bounded rows with published `opt:<val>` references, and added `--gate-dev` (`diff::Gate::Dev`) enforcing hard soundness/boundedness invariants with multi-permutation statistical compensation.

### Changed

- **Deferred root dual-bound polish, active-spread objective cutoff propagation, conflict-recording attribution, and deep strong-branching share moderation (`milp-mip`):**
  - Preserved `root_deltas` and active global `root_cuts` in `RootReadyState` and `DeferredRootPolish` so `maybe_polish_deferred_root_dual_bound` runs a one-shot exact root dual polish (`eval::polish_optimal_dual_bound`) once a later tree incumbent brings `best_dual_bound` within `eval::should_polish_dual_bound`, avoiding repeated child-node dual polishes when the global bound is still unpolished root LP.
  - Indexed non-fixed terms in `ObjectiveCutoffCache::active_spreads` (`BTreeSet<(Option<Reverse<i128>>, u32)>`) sorted by descending live spread so `propagate_objective_cutoff` visits only infinite or above-gap objective terms instead of scanning all objective terms after tightening.
  - Attributed `learn::ConflictAnalyzer::record_conflict` under `metrics::Phase::PropagationConflict` in `branch::explain` rather than leaking conflict resolution into `Phase::NodeOverhead`, and lowered deep `MIN_SHARE_PPM` / `MIN_SB_SCALE_PPM` floors (`250_000 -> 100_000`) in `branch::select` while keeping `MIN_SB_WORK_CAP_SUB_TICKS` intact.
- **Bounded single-thread LP-pause steering, pre-LP seed propagation, and Stage-4 phase accounting (`milp-mip`):**
  - Thread partial `BeforeLpOutcome::pre_lp_seed` into `par_root::run_par_root_with_pre_lp_seed` and Stage-4 `HeurSuite`, add LP-free fallback restarts (`PassSeed::LpFree` bounded for root `!has_incumbent` discovery via `RelaxedPassReserve::ReserveLpFree`) and mixed skeleton early returns (`ExecutionStage::Root`) in `heur::walk_sat`, and short-circuit redundant Stage-4/pass-2 LP resolves once dual bounds match the incumbent without fractional lazy constraints.
  - Replace unbounded per-pass completion headroom in `par_root` single-thread steering with cumulative episode (`STEERING_TOTAL_CAP_TICKS`) and shared sibling-completion (`STEERING_COMP_CAP_TICKS`) `DetClock` budgets while preserving LP-guided `LockFixing` seeds across passes.
  - Balance `BeforeLpGate` (`total_work_cap = 5_632` ticks, `EARLY_CAP_PERCENT = 66`, `(10, 7, 7, 1)` non-inflating `.min(raw)` early clipping with `1:1` `BoxRepair`), raise `!has_incumbent` `RootRolePolicy::constructive` cap to `4_096` ticks, give partial `root_heur_spent / 2` credit in `effective_stage4_phase_cap` when `!has_incumbent`, and tighten `CutLoopController` `zero_gain_resolve_cap` to `root_lp_work.max(work_cap_floor / 2)` once two consecutive strict-zero-gain root rounds stagnate.
- **Adapted steepest-edge weight carrying across presolve uncrushing and Pass-1 budget-paused warm start (`milp-simplex`, `milp-mip`):** Extended `PostsolveStack::restore_basis` to carry clamped surviving reduced DSE weights via `Snapshot::from_statuses_and_adapted_weights` while selectively marking only non-bijective or substituted basic positions as stale, switched `LpSession` presolve warm starts/resumes to `Weights::Keep`, and explicitly applied pending partial uncrushed bases before Pass-1 polish when `PresolveWarmStatus::BudgetPaused` runs without single-thread steering.
- **Failure-gated VLB substitution rescue in c-MIR separation (`milp-mip`):** When primary `MirTransformed::from_base_with_mode` fails on an unbounded continuous column or pure-continuous row with available `env.vlbs()` entries, retry with VLB substitution (`x = vlb.factor * y + vlb.offset + s_vlb`), handling `SlackOrigin::Vlb` restoration, steering, and `derived_vlb_premise` validation for `CertifiedMode::Vipr` while preserving zero `DetClock` drift on rows already transformed by the primary path.
- **Static pairwise binary lexicographic cuts for non-orbitope symmetric component factors (`milp-mip`):** Extracted canonical `y_{follower} - y_{leader} <= 0` ordering pairs from single-binary-orbit non-orbitope `S_2`/`S_k` components (preserving continuous shadows and avoiding double-breaking in dynamic orbital fixing), emitting sticky global LP cuts and 2-literal clauses at `FirstBranch` while skipping under `CertifiedMode::Vipr`.
- **Degree-2 conservation-chain telescoping into knapsack and MIR bases (`milp-mip`):**
  - Added budgeted `cuts::mir_aggr::collect_conservation_chain_bases` with cycle guards, exact `i128` cancellation, finite-bound endpoint `ColumnPremise` substitution, and lazy zero-objective filtering for implied-integer linking columns, cached across rounds via `cuts::scheduler::ConservationPresence` and fed to `Knapsack`, `Mir`, and `StrongCg` in `cuts::round`.
- **Selective stale-cut DSE reweighing and crossover restoration on adapted basis loads (`milp-simplex`, `milp-mip`):**
  - Added `Snapshot::from_statuses_and_adapted_weights` in `milp_simplex::session::snapshot` and updated `lp_bridge::basis::apply_or_adapt_tracked` to preserve carried weight provenance while marking only newly inserted unmatched basic cut positions as stale when `basic_count == nrows`, and to restore `state.crossover` when present.
- **Fixed-binary substitution and general weighted packings in clique separation (`milp-mip`):**
  - Extended `cuts::clique::extract_binary_packing` to fold `0`/`1`-fixed columns out of base inequalities with exact `ColumnPremise` and node-validity tracking, admit general weighted binary packings (`min_w > 0`, `min_w <= rhs < 2 * min_w`) with rank-1 `divisor = min_w` Chvátal-Gomory proofs in Pass 1 and linear `rhs == min_w` row divisors for Pass 2/3 conflict edges, and isolate rounded `rhs > min_w` edges under `CertifiedMode::Vipr`.
- **Bidirectional binary equivalence harvesting in probing (`milp-mip`):**
  - Removed the `ch1.col > probe_col` asymmetry in `presolve::probing::harvest_common_and_equiv` by deduplicating `(min, max)` pairs via `BTreeSet<(u32, u32)>` on `ProbeLoopState`, allowing `(Open, Protected)` pairs with `BinaryEquivalent.target` assigned to the `Open` column (`ch1.col` preferred when both are `Open`) and canonical slot-sorted equality rows.
- **Prefix packing/partitioning & `S_2` orbitopes and sound dynamic orbital isolation (`milp-mip`):**
  - Partitioned orbitope rows into `[part_rows..., pack_rows..., other_rows...]` (`staircase_rows`, `partitioning_rows`) with negated unit-row (`coeff == -1`) packing/partitioning extraction and multi-row `S_2` (`k == 2`) alignment in `symmetry::orbitope` and `symmetry::orbitope_fix`, and isolated `symmetry::propagate::propagate_orbital_group` from orbitope-covered generators while checking non-branch-path `bounds[src] == bounds[dst]` and recording orbit-fixed members in `stabilized_set`.
- **Complemented `AtLeast` linear and cardinality covering groups (`milp-mip`):**
  - Extended `presolve::cover::extract_covering_groups` to complement `CardinalitySense::AtLeast` constraints into `GroupSense::AtMost` switch budgets (`sum (1 - x_i) <= n - eff_rhs`) and refactored `extract_linear_covering_group` around a shared `extract_linear_covering_side` polarity helper falling back from `Upper` to `Lower` bounds (including ranged rows with loose upper and tight lower bounds).
- **Ordered knapsack cover lifting (`N \ C \ F0 \ F1 -> F1 -> F0`) and distinct plain + GUB cut emission (`milp-mip`):**
  - Reordered DP lifting in `cuts::knapsack::lift_cover` and `cuts::knapsack_gub::lift_gub_cover` to down-lift `F1` variables before up-lifting `F0` variables (avoiding `F0` table inflation before `F1` down-lifting), and retained both the best plain cover cut and the best GUB-lifted cover cut per row in `cuts::knapsack::separate_knapsack` when GUB produces a distinct inequality.
- **Non-linear kernel conflict learning, `TrailReason::Clique`, and mixed-row 1-UIP explanation (`milp-mip`):**
  - Added `kernel::trail::TrailReason::Clique` for cliques without a direct constraint support identifier (including `ExactlyOne` propagation when `members.len() >= 3` and `non_false == 1`) and `kernel::propagation::ConflictWitness` on `PropagateOutcome::Conflict`.
  - Extended `branch::explain::{run_kernel_propagation_pass, explain_propagation_conflict, explain_trail_bound}` to resolve `Cardinality`, `Indicator`, `Clique`, and `Implication` conflicts in `O(1)` via `Model::constraint_slot` and omit continuous columns sitting at un-steered global root bounds in `explain_linear_terms`.
- **Unconditional global-root scale-aware Gomory multiplier fallback with extended contribution range (`milp-mip`):**
  - Removed the deep-drop gate in `cuts::gomory::derive_gmi_cut` so the global-root 52-bit scale-aware multiplier fallback runs whenever primary and extended 30-bit quantization passes fail within budget, and permitted `EXTENDED_WEIGHT_RANGE` (`1_000_000`) inside `derive_gmi_cut_scale_aware` when tight `weight_range` rejects wide row-norm disparities.
- **Superadditive VUB lifting for positive offset gaps in generalized flow covers (`milp-mip`):**
  - Enabled superadditive variable upper bound lifting in `cuts::flow::separate_cover` when `group.offset_gap > 0`, accounting for `group.u0_shift`, group flow terms, `-alpha * group.literal`, and exact `RoundMode::Exact` row/column proof premises with parametric validity tests.
- **Zero-drift simplex price-loading and primal/residual recomputation loops (`milp-simplex`):**
  - Specialized `state::price::Price::load_with_costs` for `(ColumnScope::All, DotMode::Plain, CostSource::Working)` with upfront slice validation and added `if let Some` chunked column accumulation in `basis::recompute::Recompute::{primal_with_settle, basic_residual}` with identical IEEE 754 evaluation order and work-unit accounting.
- **Clean-refactor update-window recovery (`milp-simplex`):**
  - Tracked consecutive clean routine LU refactorizations (`CLEAN_LIMIT_RECOVERY_STREAK = 8`) in `factor::policy::Policy` and `basis::verify::Basis::run_verification`, doubling halved update limits back toward the row-scaled ceiling without lowering `thresholds.base` or `current` and with zero drift when singularity halving never fired.
- **Incremental probing span refresh and full reduction accounting (`milp-mip`):**
  - Replaced per-fixing full `O(nnz)` span rescans in `presolve::disjunctive::SparseBranchEngine` with `O(sum deg(c))` incremental updates (`refresh_changed_cols` / `refresh_incremental`) and counted all implied bound tightenings and `BinaryEquivalent` deductions toward `slice_reductions` in `presolve::probing::probe_candidate_slice`.
- **Closed-subtree and dead-on-arrival local conflict-clause pruning (`milp-mip`):**
  - Tracked exact `local_units` / `local_clauses` counters in `kernel::conflict::ConflictStore` and `WatchArena` for O(1) Global-only fast-path pruning, added `prune_closed_node` and `retain_for_open_lineage{,s}` with `Below(_)`-before-`Global` capacity eviction, and pruned dead `Below(node_id)` clauses immediately on node closure in `branch::worker` and on sibling/batch completion in `search::node_tasks`.
- **Pass-2 reduced LP budget retention and budget-pause bound certification (`milp-mip`):**
  - Allocated `total_sub - min(total_sub / 16, 2_048 ticks)` to resumed presolved LP sessions in `search::par_root` and tracked `PresolveWarmStatus` in `lp_bridge::session_warm` so `Cause::Budget` pauses uncrush the basis/primals and certify a lifted exact dual bound via `certify_pending_presolve_bound` before dropping `Pending` instead of cold-factorizing the unpresolved LP.
- **Disjunctive bound harvesting and sole-survivor fixings for `ExactlyOne` covering groups (`milp-mip`):**
  - Classified exact `== 1` binary covering groups as `GroupSense::ExactlyOne` in `presolve::cover`, tightening non-group columns to the intersection of active branch intervals across all surviving switches (`harvest_exactly_one_bounds`), fixing sole surviving switches, and applying forced-branch implications with `DetClock` propagation accounting.
- **Preserved Primal simplex edge weights across objective replacement and L1 projection penalties for one-sided-locked binaries (`milp-simplex`, `milp-mip`):**
  - Preserved initialized Primal steepest-edge/Devex weights and factored basis across pure `Session::replace_objective` updates (`Method::Primal` / `Method::Auto` with `WarmMethod::Strict`), and retained L1 distance penalties on one-sided-locked binary columns in `heur::pump_lp::ProjectionLp::solve_projection`.
- **Persistent reduced LP presolve warm-start across root steering checkpoints (`milp-mip`):**
  - Preserved paused `PresolveWarmState::Pending` reduced LP sessions across single-thread root steering heuristics in `lp_bridge::session_warm` and `search::par_root` so Pass 2 resumes the reduced LP in-place with live LU factorization and dual weights before uncrushing once, while uncrushing pending steering primals, certifying lifted emergency bounds, and invalidating pending warm-start on session mutations.
- **Ranked branch-candidate reuse and single-lookup steering updates (`milp-mip`):**
  - Added `branch::select::select_near_best_from_ranked` to reuse pre-scored `ranked_all` candidates and early-stop at `band_threshold` when `probes_done == 0`, and deduplicated `SteeringTable::{bump_conflict, record_inference}` `BTreeMap` lookups on the non-rescaling fast path with identical `DetClock` accounting and tie-breaking.
- **Direct entering-column FTRAN loading and Sweep spike extraction (`milp-simplex`):**
  - Added `scattered::Scattered::{load_sorted_column_for_mode, extract_tidy_entries_into}` and `factor::Factor::ftran_entering` (forwarded through `Inverse` and `Workspace`) to load sorted logical/structural entering columns directly into factor scratch without intermediate `rhs` scatter/tidy passes and extract Sweep spikes without redundant bitmap/index population.
- **Failure-gated single-variable complementation rescue in Strong-CG separation (`milp-mip`):**
  - Added a budget-bounded single-variable complementation rescue pass in `cuts::strong_cg::separate_pure_row` using an O(1) `has_valid_remainder` pre-check whenever uncomplemented divisors yield no cut, seeding multi-variable complementation without altering uncomplemented-success `DetClock` trajectories.
- **Variable lower bound substitution in Gomory tableau cuts (`milp-mip`):**
  - Parameterized `cuts::gomory_tableau::find_vub_substitution` and `cuts::gomory::derive_gmi_cut_from_multipliers` over `VarBoundKind::{Vub, Vlb}` so continuous tableau columns without tighter box or VUB slacks substitute against `DerivedVubIndex` VLBs (`s_vlb >= 0`) with exact row/binary proof premises.
- **Zero-allocation 1-UIP conflict resolution and in-place disjunction normalization (`milp-mip`):**
  - Added `kernel::trail::normalize_disjunction_into` (sorting and coalescing adjacent `(column, side)` pairs in place without `BTreeMap`), exposed read-only `clause_slice` borrows on `ConflictStore`/`WatchArena`, and reused hoisted scratch buffers (`combined`, `next_resolvent`, `depths`, sorted `seen_resolvents`, and in-place LBD depth counting) in `ConflictStore::resolve_1uip` with identical `DetClock` accounting and learned clauses.
- **Two-level bitset propagation queues and O(1) objective-cutoff term lookup (`milp-mip`):**
  - Replaced the `BTreeSet` linear, indicator, cardinality, and column-structure dirty queues in `kernel::propagation::Propagation` with a two-level `BitQueue` (`words` + `summary` with `trailing_zeros()` minimum-index popping and summary-driven clearing), and added a dense `col_to_term` lookup table to `ObjectiveCutoffCache` while preserving identical `DetClock` accounting and propagation ordering.
- **Sub-MIP reliability-filtered strong branching and lookahead probe bounds (`milp-mip`):**
  - Updated `heur::submip::pick_submip_branch` with `SubPseudocosts::is_reliable`, skipping redundant strong-branching probes on reliable variables while retaining their pseudocost scores, skipping probe setup entirely when all candidates are reliable, and bounding unreliable probing by consecutive non-improving lookahead stalls (`4`) and per-node probe count (`8`).
- **Global-root scale-aware Gomory multiplier fallback (`milp-mip`):**
  - Added a global-root fallback pass in `cuts::gomory` that weights `B^{-1}` tableau multipliers by row infinity norm, scales up to 52-bit precision, and reduces integer multipliers by `gcd_u64` whenever raw truncation drops deeply scaled entries below the extended share, recovering cuts on mixed-scale constraints without altering well-scaled or tree-node trajectories.
- **Routine refactor fast path on perturbed bases, bounded DSE renewal, and zero-cost dual perturbation (`milp-simplex`):**
  - Enabled `Basis::health` routine refactors (`UpdateLimit`, `Amortised`, `FillGrowth`) with altered working costs to use `Recompute::check_routine`'s `O(nnz(B))` basic residual check (falling back to full `primal_residual` only if exceeded) rather than forcing full matrix residual scans on every perturbed routine refactor.
  - Bounded `Weights::renew` under `DSE_INIT_WORK_BUDGET` instead of running an unbounded synchronous `O(m)` BTRAN sweep when recalling steepest edge from Devex on large bases, keeping finite weights as `Provenance::Unweighed` for lazy per-pivot exact BTRAN refresh.
  - Floored the cost magnitude scale in `Perturbation::apply` at `1.0` (`state.costs().largest().max(1.0)`) so zero-objective feasibility models receive non-zero anti-degeneracy perturbation.
- **Exact c-MIR sub-divisors and scaled divisor deduplication (`milp-mip`):**
  - Extended `cuts::mir::collect_candidate_divisors` to include exact integer sub-divisors (`a / 2`, `a / 4`) alongside full interior integer coefficients, and deduplicated scaled candidate divisors in `cuts::mir::select_divisor_steering` with a deterministic `BTreeSet<i128>` to avoid redundant work across overlapping scale multiples.
- **Global-bounds Crossover relaxation, native Local Branching cutoff, and exact integer sub-LP cutoff (`milp-mip`):**
  - Updated `search::node_tasks` so tree `Crossover` and `Rens` execute against global bounds without inheriting conflicting node-local branching deltas, while local-neighborhood heuristics (`Rins`, `Dins`, `LocalBranching`, `Proximity`) retain node bounds.
  - Updated `heur::neighborhood::run_crossover_with_context` to order agreements by zero-cost and restricting-lock safety, leave an unfixed free core on multi-integer problems, and smoothly halve fixings under `DetClock` when presolve or the sub-MIP proves empty.
  - Removed the dense floored objective-cutoff constraint row from `heur::neighborhood::run_local_branching_with_context` (relying on native `cutoff_objective_upper` so fractional continuous improvements are preserved), and tightened `heur::submip::compute_sub_lp_cutoff` to `ceil(shifted) - 1` on pure-integer last-level objectives.
- **Pre-incumbent feasibility-first RENS sub-MIP ordering and relaxation (`milp-mip`):**
  - Order pre-incumbent RENS integral fixings by zero-cost and restricting-lock safety with budget-bounded infeasibility relaxation, and run pre-incumbent RENS auxiliary sub-MIPs in feasibility-first mode until the first incumbent is discovered.
- **256-bit split vertex accumulation and fast-path exact integer divisions (`milp-exact`, `milp-simplex`, `milp-mip`):**
  - Added `Wide::from_split` in `milp_exact::wide` and extended `milp_simplex::bound::vertex::Vertex` with direct `(whole: i128, frac: u128)` column classification and 256-bit activity accumulation for `shift < 128` dyadic coordinates, `trunc`-free `exact_i64` classification, and zero-value scaling short-circuits.
  - Added `i64` / unit-denominator Euclidean division fast paths with checked `i128` fallbacks in `milp_mip::heur::walk_sat`, `milp_mip::heur::interval_sweep`, and `milp_mip::kernel::propagation`, reused `JumpScratch` buffers across `JumpScores::reland`, and specialized `IncrementalRows::{delta_weighted_violation, update_column}` in `milp_mip::heur::row_eval` with hoisted slices and unchanged-row short circuits.
- **Single-lookup branch candidate scoring and slice-hoisted simplex optimality/bound verification (`milp-simplex`, `milp-mip`):**
  - Precomputed global directional pseudocost priors once per node and pre-fetched `PseudocostTable` / `SteeringTable` column records once per candidate in `milp_mip::branch::select` (`pseudocost::{resolved_global_priors, estimate_with_entries, score_from_gains_with_col}`), eliminating redundant per-candidate `BTreeMap` lookups and `u128` global-mean divisions.
  - Added slice accessors on `Domain` and `Scaling` (`Domain::boxes_slice`, `Scaling::{column_exponents_slice, row_exponents_slice, row_raw_exponents_slice}`) and specialized `Vertex::check`, `Unscaled` (`Finding::of`), `Evaluation`, and `Multipliers::round` with hoisted slice reads, early non-violated sign skips, and zero-multiplier/zero-bound short circuits.
- **Direct dyadic vertex accumulation, single-limb 384-bit multiply fast path, and hoisted LU factor solve views (`milp-exact`, `milp-simplex`):**
  - Added `Wide::checked_add_u128_shl_signed` and single-limb / unit fast paths in `Wide::checked_mul_i128` in `milp-exact::wide`.
  - Replaced 48-byte `Wide` entries for exact dyadic vertex coordinates in `milp_simplex::bound::vertex::Vertex` with compact `(mantissa, shift, negative)` descriptors accumulated via `checked_add_u128_shl_signed`, alongside unit-coefficient fast paths on rounded interval terms.
  - Added borrowed `arena::LineView` / `ExploreParts` views and hoisted flat-queue / slice lookups out of `Upper` and `Lower` FTRAN/BTRAN `Walk` and `Reach` inner loops in `milp-simplex::factor`.
- **Exact shift constructors, extended integer/one-sided vertex bounds checks, and flat-queue `Upper` walks (`milp-exact`, `milp-simplex`):**
  - Added direct 384-bit shift constructors `Wide::from_i128_shl128` and `Wide::from_u64_shl_signed` in `milp-exact::wide`.
  - Extended `milp_simplex::bound::vertex::Vertex` exact `i128` fast paths (`fits_whole`, `near_sides`) to exponents `0..=125` and one-sided bounds, kept `ColTag::Int` terms accumulated in `i128` across mixed rows using direct slice iteration, and specialized `Evaluation::narrow_reduced_cost` to skip zero multipliers and `+1`/`-1` coefficients.
  - Added `HierBitmap::clear` to reuse allocation across LU refactorisations and specialized `Upper::ftran`/`btran` `Route::Walk` flat-queue loops with bitwise zero checks and bounds-aligned slices.
- **Compact integer/point exact vertex verification and balanced rational objective evaluation (`milp-simplex`, `milp-mip`):**
  - Replaced dense 96-byte `Wide` interval vectors in `milp_simplex::bound::vertex::Vertex::check` with compact L1-friendly column tags (`Zero`, `Int`, `Point`, `Range`) and checked `i128` whole-unit activity/fit paths matching the full 384-bit interval check.
  - Updated `heur::verify::evaluate_level_objective_exact` with zero-skipping, `i128` integer and common-denominator fast paths, and balanced pairwise `BigRational` reduction over remaining arbitrary-precision terms.
- **Per-row exact rational verification and warm strict integral-node polish (`milp-mip`):**
  - Replaced global whole-vector LCM denominator scaling in `lp_bridge::verify::verify_exact_rational_candidate` with per-row local denominators (`i128` fast path over row nonzeros with per-row `BigInt` fallback), preventing cross-row denominator explosion on scaled rational completions.
  - Added in-place warm strict tolerance polish (`LpSession::solve_warm_strict` in `lp_bridge::session_warm`) inside `complete_on_working_lp_with_cutoff` and on rejected integral nodes in `branch::worker::handle_optimal_node`, settling borderline relaxed solutions warmly without falling through to repeated cold completion LPs.
  - Updated `branch::integral::fallback_branch_rejected_integral` to pass node primals and branch on the unfixed integer column with largest strictly positive residual fractionality rather than fixed column-index order.
- **Gap-responsive post-incumbent plunge tolerance and adaptive best-bound dip cadence (`milp-mip`):**
  - Tightened `FrontierQueue::plunge_bound_tolerance` in `branch::store` from `0.40 + 0.50 * gap` to `0.08 + 0.82 * gap` so tight-gap post-incumbent subtrees track close to the dual frontier while preserving wide-gap / absent-incumbent plunging (`0.90`).
  - Replaced the fixed modulo-4 best-lower dip period in `FrontierQueue::pick_best_open` with `FrontierQueue::best_bound_dip_period`, scaling continuously with `(gap, stall_factor)` from `4` (absent or wide-gap) down to `1` on narrow-gap dual closure.
- **Feasibility pump primal-basis preservation, objective normalization, cycle escape, and zero-objective sub-MIP search (`milp-mip`):**
  - Preserved primal simplex method (`Method::Primal` + `WarmMethod::Strict`) across consecutive feasibility-pump projection LP re-solves in `heur::pump_lp::ProjectionLp`, dropping temporarily to `Method::Auto` on column fixings and restoring `Method::Primal` on optimality while threading LP cost hints into `proj_work_wu`.
  - Updated `heur::pump` with Euclidean $\sqrt{n_I}$ objective normalization (immediate pure-$L_1$ projection when the objective is zero), smooth $0.9\times$ geometric $\alpha$ decay, frame-proportional stall patience, quadratic bimodal randomized rounding on stall/cycle iterations, and escalated cycle perturbations culminating in stochastic shift restarts.
  - Updated `heur::submip` so zero-objective auxiliary sub-MIPs skip uninformative strong-branching probes, order candidates by lock difficulty and fractional balance, and break equal-bound BFS ties deepest-first / fewest-fractionals.
- **Root Gomory bound-range/precision handling and proportional root cut-loop pacing (`milp-mip`):**
  - Raised `BOUND_MAGNITUDE_LIMIT` in `cuts::gomory` from `2^30` to `2^50` so scaled integerized constraints with large RHS/bound magnitudes derive exact Gomory cuts via checked `i128` arithmetic instead of dropping silently.
  - Added a root-scoped two-stage multiplier precision fallback in `cuts::gomory::derive_gmi_cut` that tries default `min_weight`/`weight_range` conditioning first and retries with extended range (`1e-6` share, `1_000_000` range) only at global root scope when the tighter pass fails, `raw_rho` spans below the primary threshold, and `DetClock` budget remains — recovering wide-scaling root Gomory cuts without perturbing local tree-node conditioning.
  - Guarded `CutLoopController`'s root `cut_dominated` early stop on `!tail_eval.strict_positive_gain` so strictly climbing root dual bounds continue under `resolve_stall_cap` while zero-gain flat rounds still exit promptly, scaled root per-round cut caps proportionally (`(row_count / 64).clamp(base_cuts, 2 * base_cuts)`) without modifying tree-node caps, and raised default root pass allowance (`CutsPolicy::root_rounds`, `CutLoopPolicy::adaptive_root_pass_base`) from `16` to `24`.
- **Active/dormant cut-pool residency, oversize efficacy scaling, affine LP nonzero guards, and end-of-root purge (`milp-mip`):**
  - Split [`milp_mip::cuts::pool::CutPool`] into `PoolEntryState::{ActiveInLp, Dormant}` with dedicated `active_ids`, `dormant_ids`, `reusable_dormant_ids`, and `active_by_digest` indices plus `probe_violated_budgeted` prioritizing previously active/sticky dormant cuts before unselected dormant entries, eliminating `O(total_pool)` tree-node cut scans.
  - Added affine+floor active-LP nonzero soft/hard guards (`8 * orig_nnz + 1_000_000` / `10 * orig_nnz + 5_000_000`) and pool nonzero capping (`2 * orig_nnz + 100_000`) in `cuts::pool_select` and `cuts::round`, with `PoolDedupScope::ActiveOnly` and in-place dormant tightening (`replaced_pool_refs`).
  - Fixed `oversize_efficacy_mult` scaling in `search::root_cuts::apply_oversize_pool_filtering` and added unconditional end-of-root basic/stale cut purging (`purge_basic_and_slack_root_cuts_at_exit`) before branch-and-bound handoff even when `defer_purge_to_next_round` is enabled.
- **Uniform amortised LP refactorization, in-session polish, and chunked-8 pricing (`milp-simplex`, `milp`):**
  - Removed the fixed `rows.len() <= 4_000` `RefactorTrigger::UpdateLimit` threshold in `milp::lp::{presolve, session}` so pure LP solves uniformly inherit `RefactorTrigger::Amortised`.
  - Added `PolishBackup`, `PolishBasisSource`, and `Session::{begin_polish, apply_polish_step, finish_polish, refine_primals_with_clock}` in `milp-simplex::session` for in-session iterative LP polishing without rebuilding fresh sessions per ladder rung while restoring caller policy, scaling, and pre-polish bases across failed and completed passes.
  - Updated `State::reposition_for_primal_cold` in `milp-simplex::state` to compute effective steering via `column::Steering::in_force` against current reshaped `Domain` bounds.
  - Extracted cache-friendly deterministic chunked-8 PRICE kernels (`basis::price::{select_best_chunked8, ...}`) out of `basis::workspace` and added contiguous chunked-8 `CHUZC` scoring (`scan_contiguous_chunk8`) in `primal::pricing`, preserving bit-identical IEEE 754 results and canonical tie-breaking.
- **Pricing-weighted LU warmup, warm-dual fast probe, basis epochs, and integral-node early cutoff (`milp-simplex`, `milp-mip`, breaking):**
  - Tracked LU check origins via `CheckTrigger` (`FreshOrLoad`, `Cut`, `ResidualOrDrift`) in `milp-simplex::basis::maintenance` alongside cut-specific distrust (`distrust_for_cut`) and `Basis::rebuild` / `verify_primal` cadence, and decomposed `milp-simplex::basis` into sibling `basis::refine` and `basis::verify` modules.
  - Added `WarmProbeMode` (`arm_warm_probe`, `disarm_warm_probe`) in `milp-simplex::dual` and clean warm-dual recovery orchestration in `session::driver::SolveDriver::drive_warm_dual` preserving initial bounds across budget exits.
  - Added `BasisEpoch`, `StructureEpoch`, and `LpSession::{basis_epoch, structure_epoch, has_loaded_basis}` in `milp-mip::lp_bridge::session`, and replaced bare boolean weight-capture flags in `BasisState::capture` and `LpSession::capture_basis` with `CaptureWeights`.
  - Added `CompletionCutoff` (`complete_on_working_lp_with_cutoff`), `ObjectiveState::safe_lp_cutoff_without_ties`, `Model::{num_continuous_cols, check_candidate_counted}`, partial integer objective lower bounds, and pure-integer fast-path checks in `branch::integral::evaluate_integral_node` while guarding `IntegralNodeDisposition::CutoffRejected` on full trail fixity (`Rejected` when integer columns remain unfixed).
  - Extracted 2-level sibling modules `lp_bridge::{completion_working, session_cuts, session_exact, session_warm}` and `branch::{integral, tree_cuts}` cleanly.
- **Cap LNS useful-call admission & budget gates consistently at `submip_work_cap` (`milp-mip`):**
  - Updated `search::root::{lns_useful_need_sub_ticks, stage4_role_rules}` and `heur::suite::{HeurSuite::run_rules_with_live_lp, SuiteTreeCostModel}` (both budgeted and unbudgeted paths) to bound LNS useful-call costs with `heur::scheduler::capped_lns_useful`, matching `search::epoch::tree_lns_need_sub_ticks` instead of using uncapped `setup + 2 * RootLp` or `ExpiredBeforeRoot` estimates.
  - Updated `heur::scheduler::capped_lns_useful` and Stage-4 rule filtering to return `0` / omit disabled or zero-capped sub-MIP roles (`heur.submip.enabled == Off || submip_work_cap == 0`) instead of starving sibling Stage-4 passes.
- **2-level hierarchical 64-ary bitsets for sparse simplex factor solves & vector sorting (`milp-simplex`):**
  - Added `bitmap::HierBitmap` (`O(N / 4096)` summary words), upgrading `factor::route::Reach::sort` and large `Queue` walks (`active_len >= 1024`) to skip empty 4,096-slot intervals.
  - Added summary-accelerated scatter-drain sorting in `sparse::scattered::Scattered::{sort_listed, tidy}` across large sparse vectors while preserving identical output order and `DetClock` work accounting.
- **Zero-allocation fused limb Lehmer GCD & sparse exact LP dual verification (`milp-exact`, `milp`):**
  - Replaced per-step `BigUint` allocations in `milp_exact::rational` Lehmer GCD with a reusable `GcdScratch` 64-bit limb workspace (`fused_sub_mul_limbs`, in-place trailing-zero stripping, and binary Stein `gcd_u128`), wired `integer::gcd_bigint` to Lehmer GCD, and added `Rational::from_bigint_parts_with_scratch` in `milp_exact::number`.
  - Updated `lp::verify_exact::{verify_primals_big, verify_duals_big}` in `milp` to reuse `GcdScratch`, accumulate `A^T y` sparsely without upfront `c * y_den` multiplications, and emit exact integer reduced costs `c_j` directly on unperturbed columns (`at_y == 0`) or zero numerators without invoking `BigInt` GCD.
- **Exact Farkas general-integer bound widening & bound-widened 1-UIP resolution (`milp-mip`):**
  - Added `Trail::premise_reason` and upgraded `ConflictStore::resolve_1uip` (`LearnedClause::resolved_clauses`) to resolve bound-widened general-integer conflict literals at the exact falsifying trail entry while composing full `Reach`/`Region` validity across resolved clauses.
  - Added exact `u128`/`BigInt` general-integer bound widening, steered non-exact bound relaxation, threshold-accurate `premise_reason` validity narrowing, and a zero-slack fast path in `branch::learn::widen_farkas_candidates`.
- **Strong-branching exact arm fathoming, disjunctive bound lifting, and child lower-bound propagation (`milp-mip`):**
  - Preserved the distinction between unproved and exact-bounds infeasible strong-branching probe arms in `CachedArmOutcome::from_probe_arm` (`exact_bounds_only`) and added optional rational bound accessors (`model_bound_opt`, `peek_child_bounds_opt`, `is_exact_infeasible`) in `branch::strong_cache`.
  - Wired `DominanceTarget` (respecting `TiePruning` and disabled under `CertifiedMode::Vipr`) and monotonic `StrongBranchProofBounds` disjunctive parent lower-bound lifting into `ReliabilitySelector::select_with_lp_with_learning` so exact rational and lattice-snapped probe cutoffs trigger single-arm fixings or immediate node pruning while preserving proved zero child bounds across negative-objective branches in `branch::spawn`.
- **Direct `i64` Dixon/Markowitz exact vertex & completion solves (`milp-exact`, `milp-mip`):**
  - Added `linear::{solve_i64_scaled_with, solve_bigint_scaled_with}` in `milp-exact` supporting `DixonPolicy::AlwaysFirst` directly over flat `Vec<(u32, i64)>` rows without intermediate `BigRational` maps.
  - Rewrote `LpSession::exact_primal_vertex` and square `reconstruct_exact_continuous_vertex` systems in `milp-mip` to construct flat `i64` rows (lazily widening only on rare `i64` overflow), accumulate RHS in `i128`, and move scaled numerators directly without `BTreeMap<usize, BigRational>` allocations.
- **Zero-heap dyadic Farkas conflict extraction (`milp-mip`):**
  - Stored Farkas row multipliers inline as normalized `(numerator, exponent)` dyadics (`DyadicMultiplier`) in `LpSession::build_farkas_ray` and added a checked `i128` fast path (with direct-shift `BigInt` fallback) in `ConflictAnalyzer::record_farkas_infeasible`, eliminating per-entry `BigRational` / `BigInt::lcm` allocations.
- **`O(min(m, n))` basic-column candidate collection & single-shot root LP presolve (`milp-simplex`, `milp-mip`):**
  - Added `Session::basic_columns` (`milp-simplex`) and `LpSession::{basic_row_count, basic_mip_columns}` (`milp-mip`) so optimal relaxation candidate checks scan only basic structural columns when `rows < cols`, avoiding full `O(n)` column sweeps on wide models while preserving identical canonical candidate lists.
  - Added `PresolveWarmState` in `LpSession::presolve_warm_start` so zero-pivot or skipped (`<5%` reduction) bounded LP presolve probes run at most once per session across root LP burst rounds.
- **Incremental `ActivePathCache` checkpointing across budget-expired propagation (`milp-mip`):**
  - Removed the over-strict `!propagator.has_pending_work()` prerequisite when recording `ActivePathCache` plunge checkpoints in `branch::worker::run_node_step_inner`, relying on `Propagation::rollback_to` during `rewind_to_lca`/`restore_active_tip` to clear any undrained queues deterministically across plunged depths.
  - Preserved valid `objective_cache` state in `Propagation::rollback_to` when only pending queues are cleared without rolling back column boxes or synced trail history.
- **Zero-heap exact reduced-cost extraction & conservative pre-screen (`milp-simplex`, `milp-mip`, breaking):**
  - Added read-only `solve::solution::View::column_bounds` in `milp-simplex`.
  - Stored exact nonbasic reduced-cost magnitudes inline via `verify::ReducedCostMagnitude` (`value::Value` without per-column `Rational` heap allocations), added cutoff-aware filtering (`extract_safe_reduced_costs_filtered` / `LpSession::solve_with_rc_cutoff`) skipping dominated node solves and fixed/non-tightening columns before rational conversion or propagation scans, and added a conservative `f64` span pre-screen in `SafeReducedCostTable::exact_optimal_face_fixings` before exact `BigRational` division.
- **Session module decomposition and `session::basis` promotion (`milp-simplex`, `milp-mip`, `milp`, breaking):**
  - Moved the generic multi-arm empirical selector (`Crossover`, `Arm`, `Spec`, `Observation`) down to internal `milp_simplex::crossover`.
  - Extracted public `session::{rowset, solve, trail}` and internal `session::{auto, checkpoint, driver, engine, modify, root}` into flat 2-level sibling modules under `milp_simplex::session`, flattening `rowset::cut` into `session::rowset` (`Charge`, `Error`, `BatchError`) and `bound::correction::listing` into `bound::listing`, and eliminating remaining 3rd-level and inline non-test modules across `milp-simplex`.
  - Replaced `milp_simplex::session::basis` with flat sibling modules `milp_simplex::session::{snapshot, hold, crossover, rebuilt}` (`Snapshot`, `Weights`, `Status`, `Error` in `session::snapshot`; `Hold`, `Error` in `session::hold`; `CrossoverSnapshot` in `session::crossover`; `Rebuilt`, `Start` in `session::rebuilt`).
- **Work-budgeted exact DSE initialization & smooth Devex fallback (`milp-simplex`):**
  - Replaced the binary `REWEIGH_FACTOR_NNZ_BUDGET` cliff in `milp-simplex::dual::{devex,pricing,basis}` with continuous `DetClock`-aligned BTRAN work budgeting (`DSE_INIT_WORK_BUDGET = 64_000`, `estimated_dse_init_work`) via `Weights::reweigh_within_budget`, retaining already-computed exact prefix norms and transitioning `Devex::{Account,Rows}` smoothly to Devex upon exhaustion while preserving strict prefix determinism.
- **Continuous analytical `Method::Auto` dispatch & decoupled root LP cost scaling (`milp-simplex`, `milp-mip`, `milp`, `milp-bench`, breaking):**
  - Updated `policy::Method` with `Method::Sifting` alongside `SiftingStrategy` and `SiftingPolicy`, and moved `LpBridgePolicy::default().method` to `SimplexMethodMode::Auto` (with `WarmMethod::PreferDualOnWarm` retaining Dual on warm tree nodes, strong branching, and post-cut resolves).
  - Replaced cold aspect heuristic thresholds in `milp-simplex::session::auto` with a continuous analytical work-unit ratio model across Dual Simplex, Primal Simplex, and Column Sifting (`EstWorkDirect / (setup_overhead + EstWorkSift) > break_even_ratio`).
  - Extended `milp-mip::kernel::lp_cost::LpCostRecord` with `effective_resolve_sub_ticks` (seeded via `Session::last_solve_baseline_scale`) so accelerated sifted cold root LPs never starve root cut loops, completion anchors, or restart pacing.
- **Continuous `DetClock` presolve pacing, `O(1)` incremental updates, and exact arithmetic (`milp-mip`, breaking):**
  - Replaced `sqrt(nnz)` pass saturation with sublinear nonzeros work-scaling anchors across presolve rounds, cumulative ROI pacing (`PresolvePolicy::probing_roi`, bypassed cleanly when `Switch::Off`) with `24`-probe / `1,024`-WU warmup floors in probing and covering, non-decaying plus recent-window ROI pacing in column dominance, and exact degree candidate ranking.
  - Restricted automatic presolve column dominance (`dual_fix_with_policy`) to `DominanceScope::OpenOnly` while retaining `OpenAndBounded` on direct `reduce::fix_dominated_cols` calls, switched `reduce::tighten_coefficients` to `O(1)` incremental `Span::adjust_term_coeff` updates, maintained `O(1)` incremental `Working::live_nnz` alongside append-only `Working::row_inc`, preserved pure-linear 2-variable complementary branch pairing regardless of native indicator count, priced parallel-column transposes cleanly without mid-sweep truncation, generalized multi-term payload Farkas checks, metered `eliminate_trivial_columns` while guarding `level_cols`, and replaced saturating `i128` sums in `trivial` with overflow-checked summation.
  - Added general shifted-box `[lo, hi]` parallel column merging (`Working`/`ParallelMerge::rep_lower`, LIFO exact `Postsolve` uncrush/replay), bounded-dominator row-slack proofs in `reduce::fix_dominated_cols`, fixpoint general divisibility `infer_implied_integers` (`clean`), multi-term indicator payload slack tightening (`indicator`), and cached clique-group weights in `clique::tighten_row_coefficients` without duplicate sweep-0 `DetClock` charging, while restoring standard sublinear probing pass budgets.
- **Budget-guarded root dual-bound reporting and exact merged-run hold bounds (`milp-mip`):**
  - Guarded `search::report_dual_bound` calls across `search::{root,par_root,root_cuts}` behind `search::check_budget` (and budget-expired cut-loop exits) so root dual bounds are not reported after deterministic work-budget exhaustion or cancellation.
  - Verified exact representative and member `[lower, upper]` hints in `search::holds_apply::invert_merged_run_fixing` before inverting shifted parallel-run bounds.
- **Rebalanced pre-LP primal gate and bounded `LockFixing` backtrack revisit (`milp-mip`, breaking):**
  - Rebalanced `BeforeLpGatePolicy::default()` to `total_work_cap: 13_312` ticks (`~13.63M` WU, down from `16_384`), `box_repair: PreLpStageLimit::new(2_048, 6, 2)`, `fix_propagate: PreLpStageLimit::new(16_384, 9, 4)`, `constructive: PreLpStageLimit::new(8_192, 6, 2)`, and `walk_repair: PreLpStageLimit::new(12_288, 36, 4)` (down from `40`).
  - Scaled early pre-LP stages (`Propagation` capped at `1/8` of the early share alongside `BoxRepair`, `FixPropagate`, and `Constructive`) proportionally within `60%` of `BeforeLpGatePolicy::total_work_cap` in `BeforeLpGate::decide`, while reserving the remaining `40%` floor (plus unused early slack) for `WalkRepair` in `BeforeLpGate::execute`.
  - Added a continuous `DetClock` chronological backtrack revisit budget (`prop_budget_sub_ticks / 16`) in `LockFixing` charging unwind and `in_backtrack_revisit` propagation sub-ticks cleanly without synthetic floors so local conflict clusters stop thrashing and advance forward cleanly.
- **Unified heuristic scheduler and clean-slate config (`milp-mip`, `milp`, breaking):** Replaced
  the 49-slot `HeuristicLedger`/`LedgerDelta`, `DiveBandit`/`BanditWindowRing`, `HeurContext`,
  `LedgerPolicy`, `HeuristicSlot`/`HeuristicMask`, `GapStatus`/`DualStagnationState`, and redundant
  `HeurPolicy`/`DiveAndPumpPolicy`/per-heuristic `*Config` fields with `heur::RuleFamily`,
  `heur::pool::CandidatePool`, and the unified `heur::scheduler::{HeurScheduler, SchedulerDelta}`
  managing ROI EMA, diving arm selection, LP-work credits, and cost-proportional cooldowns.

### Added

- **Markowitz equality aggregation and non-binary probing reductions (`milp-mip`, breaking):**
  - Added `presolve::aggregate::substitute_equalities_with_policy` (`PassGate`-gated multi-round equality substitution bounded by `PresolvePolicy::aggregate_fill_per_mille = 200` cumulative net-fill budget, `PresolvePolicy::aggregate_max_dynamism = 1_000_000`, single-row implied-free witnesses with uniform degree metering, singleton bound folding, and exact doubleton box-image projection).
  - Materialized non-binary probing affine aggregations (`Record::ProbingAggregated`) in `presolve::probing` with full `Postsolve` and `replay::verify_replay` verification.

- **Clean-room In-Place Primal Sifting with optional Dual subproblem mode (`milp-simplex`, `milp`, `milp-mip`, `milp-bench`):**
  - Added `milp-simplex::sifting` (`working_set`, `pricing`, `dual_sub`) sharing immutable parent `Model`, `Scaling`, `Basis`, `State`, and `Primal` via `ColumnScope::WorkingSet`, preserving warm primal feasibility across outer rounds, certifying Phase I infeasibility with exact `cert::Farkas` proofs, and maintaining `QuantizedCap::from_ticks(1)` chunk bit-determinism.
  - Wired `--method sifting` into `milp::lp::LpMethod::Sifting`, `milp-mip::policy::SimplexMethodMode::Sifting`, and `milp-bench`.
- **Exact-certified two-phase Primal Simplex engine & multi-method dispatch (`milp-simplex`, `milp`, `milp-mip`, breaking):**
  - Extracted shared `basis` infrastructure (`Inverse`, `Workspace`, `Maintenance`, `Recovery`, and `Verification`) with compensated RHS accumulation for steered bounds and unified `Session` ownership across Dual and Primal Simplex.
  - Added the two-phase exact-certified `primal` simplex engine featuring piecewise-linear sum-of-infeasibilities Phase I with exact `Farkas` certification, bound-flipping Harris/EXPAND Phase II, exact Primal Steepest Edge & Primal Devex (`PrimalPricing::{Auto, SteepestEdge, Devex}`), cyclic partial pricing, adaptive perturbation with unperturbed polish, and compensated iterative refinement.
  - Added `policy::Method::{Dual, Primal, Auto}` and `policy::WarmMethod::{PreferDualOnWarm, Strict}` wired through `milp::lp`, `milp-mip` (`LpBridgePolicy::method` / `SimplexMethodMode`), and `milp-bench --method`.
- **Hyper-sparse dual pricing, cost-aware refactor scheduling, and condition-bounded LP aggregation (`milp-simplex`, breaking):**
  - Replaced `PricingPolicy::wide_aspect_ratio` with a unified work-cost comparison (`W_row <= W_col`)
    across row-wise and column-wise dual `PRICE`, added compact `nonbasic_structurals` tracking in
    `Partition`, preserved sparse `Index::Listed` tracking after post-cancellation dense
    accumulation, retained canonical `(score, row)` ties across `Shortlist::LIMIT`, and amortized
    heap restaging cost across `Regime::observe`.
  - Included static verification scan cost in `RefactorTrigger::Amortised` (via
    `Policy::restart_with_verify`) and checked clean routine refactors via basic-column
    `B x_B - rhs` consistency before falling back to full-matrix residuals.
  - Separated `ftran_entering`, `ftran_edge`, and `ftran_moved` density predictors, removed
    artificial `Walk`/`Reach` scaling multipliers, relaxed `Reach` fill gating to `count * 8 < rows`,
    guarded duplicate `Walk` queue lookups, preserved sparse output indexing across dense
    `Upper::btran`, and fused `Lower::btran_walked` link accounting with early sweep fallback.
  - Added coefficient expansion and cumulative growth bounds in LP presolve multi-term aggregation
    to prevent ill-conditioned `SubstitutedScaledCol` chains.
- **General LP aggregation, parallel-row merging, and delayed perturbation (`milp-simplex`, `milp`, breaking):**
  - Replaced `presolve::PresolveConfig::doubleton_hypersparse_density` with
    `aggr_max_pivot_mult` and `aggr_max_net_fill`, raised default `max_rounds` to `12`,
    and added `presolve::RowStats::parallel_rows`, `presolve::ColumnStats::aggregations`,
    and `presolve::Reduction::ParallelRowMerged` with exact `PostsolveStack::restore_basis`
    bound-ownership uncrushing and `DetClock`-metered multi-term (`k >= 2`) aggregation.
  - Added dual-aware structural crash guards and finite-bound resting initialization for
    displaced inequality logicals in `milp-simplex`.
  - Added `policy::Perturbation::Auto` (now `#[default]`) deferring working-cost
    perturbation on cold dual simplex starts until stalling or sustained degeneracy.
- **Exact basis uncrushing & metered LP presolve (`milp-simplex`, `milp-mip`):** Added
  `presolve::PostsolveStack::row_map()`, `presolve::PostsolveStack::restore_basis`,
  `presolve::RowRestSide`, and `row` / `row_side` fields on `#[non_exhaustive]`
  `presolve::Reduction::{SubstitutedCol, SubstitutedScaledCol}`, with per-pass `DetClock`
  scan metering and frame cutoff handling in `presolve::presolve_with_clock`. Wired cold Node-0
  Root-LP presolve handoff and decoupled single-thread burst limits (`SINGLE_THREAD_LP_BURST_TICKS`)
  in `milp-mip` alongside `lp_bridge::session::LpSession::last_solve_pivots` telemetry across
  root search and strong branching.
- **Cost-share & progress-guarded Adaptive Devex (`milp-simplex`):** Switched Devex eligibility
  from structural density ratios to normalized `tau` work-share accounting with a non-degenerate
  progress-per-work recall guard and stall bar persistence across `crossover_snapshot` /
  `restore_crossover` resets.
- **Dynamic barrier-synchronized search control (`milp-mip`):** Added `kernel::regime::SearchRegime`
  continuous normalized-gap and search-steering weights synced deterministically at coordinator
  barriers into heuristics, tree cuts, strong-branching selection, node frontier scoring, and
  restarts.
- **Work-credit tree heuristic scheduler & isolated live diving (`milp-mip`):** Added
  `heur::scheduler::HeurScheduler` replacing hard miss/node cutoffs with continuous LP-work
  credits, ROI EMA scoring, incumbent-pool `Crossover` gating, and isolated live-node dive work
  accounting with unused-budget refunds.
- **Per-node strong-branching cache & S/L ramp (`milp-mip`):** Added `branch::strong_cache::NodeProbeCache`
  for deterministic single-side/full probe cache reuse, exponential pseudocost forgetting, and
  continuous `S/L` depth/node reliability ramping.
- **Adaptive tree-node cutting-plane policy (`milp-mip`, breaking):** Added
  `cuts::tree_policy::TreeCutPolicy` replacing hard depth walls (`CutsPolicy::node_max_depth`)
  with bound-distance horizon curves, work-budget shares, density/ROI backoff, and zero scan
  overhead on dominated/disabled nodes.
- **Continuous gap-aware node selection & clairvoyant restarts (`milp-mip`):** Scaled frontier
  plunge/projection scoring smoothly with relative gap and primal stall EMA, and added stall-EMA
  and remaining-work (`tree_progress()`) clairvoyant restart triggers in
  `search::restart::RestartMonitor`.

- **Work-stamped progress events and gap integrals (`milp`, `milp-mip`, `bench/`, breaking):**
  `ProgressEvent::IncumbentAccepted` / `EpochCommitted` (and the matching `SearchEvent` variants)
  carry the cumulative deterministic work at the event; `milp-bench run --out` appends
  `gap_integral` and `primal_integral` columns (Berthold 2013), normalized by the work budget.
- **Online tree-size estimate (`milp-mip`, `milp`, breaking):** the coordinator tracks the
  closed `2^-depth` tree weight exactly in fixed point, the sum of subtree gaps (`O(1)` per frontier
  change), and the leaf frequency, forecasts each by double exponential smoothing over tree work,
  and uses the forecast revised least over the last doubling of work (Hendel et al. 2022);
  `Stats` reports `tree_progress_ppm` as `w / (w + R)`, exactly `1,000,000` only once the tree
  closes (a proof with open nodes closes them), and `tree_remaining_work_units`.
  `TreeProgress::fraction()` is renamed `tree_weight()`. Computed deterministically from
  committed frontier and phase work (and consulted by `search::restart` clairvoyant restart
  gating).
- **Root dual-bound events (`milp`, `milp-mip`, `bench/`, breaking):**
  `ProgressEvent::DualBoundImproved` (and `SearchEvent::DualBoundImproved`) reports work-stamped
  root bounds after the root LP, each root cut round, root proofs and restarts, capped at the
  incumbent and strictly improving per level; `milp-bench` counts them in `gap_integral`.
- **Clean-room hygiene gate & diff integral reporting (`scripts/check_clean_room.py`, `bench/`):**
  Added clean-room scanner checks for workspace files and commit messages in CI, and extended
  `milp-bench diff` (`IntegralComparison`, `TreeEstimateComparison`, `evaluate_diff_with_budget`)
  to report paired gap/primal integrals, tree-estimate errors, and budget overruns.
- **Tree estimate on progress events (`milp`, `milp-mip`, `bench/`, breaking):**
  `ProgressEvent::EpochCommitted` carries `tree_progress_ppm` and `tree_remaining_work_units` (and
  `SearchEvent::EpochCommitted` the `TreeProgress` snapshot); `milp-bench run --out` appends
  `tree_progress_final` and `tree_estimate_error`, the work-weighted mean `|log2|` ratio of predicted
  to actual total work on trees that close.
- **Incumbent attribution telemetry:** Every solve records the producer (node LP, warm start,
  caller, or heuristic rule), search stage, and cumulative work of its first and final incumbent
  (`milp_mip::search::LevelOutcome::incumbent_trail`, `milp::outcome::Stats::first_incumbent` /
  `final_incumbent`). Bookkeeping is `O(1)` per incumbent, charges no work, and never steers
  search. `milp-bench run --out` appends `first_inc_source`, `first_inc_stage`, `first_inc_work`,
  and `final_inc_source` columns.
- **Solver engine (`milp-mip`):** Unified mixed-integer programming engine across ten
  two-level subsystems (`policy`, `kernel`, `lp_bridge`, `presolve`, `symmetry`, `cuts`, `branch`,
  `heur`, `search`, `cert`), enforcing `#![deny(dead_code)]` on `policy::MipPolicy`, six-phase
  native indicator/disjunctive presolve (`Indicator` + `Cardinality` + `Postsolve`/`Replay`),
  tolerance-free bipartite symmetry breaking, nine exact cutting-plane families with smooth
  `DetClock`-metered `CutLoopController`, 25 primal heuristic rules steered by `HeurScheduler`,
  1-UIP conflict clause learning, epoch-synchronized `LexLevelCoordinator` with optimal-face tie
  collapse, and parallel VIPR 1.0 `ProofDag` fragment stitching (`vipr`).
- **Unified `DetClock` & immutable `Problem` IR (`milp-core`):** Added fixed-point worker clocks
  (`2^20` sub-ticks per coarse tick; `1 WorkUnit = 1,024` sub-ticks), read-only `ClockView`, nested
  `ClockFrame` stack, decimal-bucketed `QuantizedCap`, and RAII `DummyClockGuard` probe isolation,
  paired with immutable `Problem` IR preserving native linear, `Indicator`, and `Cardinality` rows.
- **Standalone benchmark harness & Tier-1 canary (`bench/`):** Extracted benchmark execution into
  `milp-bench` (`netlib`, `miplib`, `multilevel`, and curated `--suite canary`), adding 12-phase
  `--phases-out` deterministic telemetry and paired regression gates (`--gate-netlib`,
  `--gate-miplib`, `--gate-panel`, `--gate-low-budget`).
- **Tiered CI verification (`scripts/ci.sh`, `.github/workflows/ci.yml`):** Added `--fast`
  inner-loop mode alongside `--docs-only`, full CI, `--with-tla`, and `--with-nix` verification
  tiers, plus curated facade examples (`quickstart`, `indicators`, `multi_objective`,
  `incremental_lp`, `parallel`, `lazy_constraints`, `vipr_proof`, `mps_solve`) and five
  TLC-verified TLA+ specifications under `specs/`.

### Changed

- **Tree-entry root restart (`milp-mip`, breaking):** the root restart is decided once the root cut
  loop and heuristics commit their fixings, by the in-tree fixing rule without its work delay; the
  pre-cut trigger and `CutLoopPolicy::adaptive_root_pass_restart_mult` are removed, and a restarted
  level hands the entry root's reduced costs to the next lexicographic level.
- **Near-linear hot spots (`milp-core`, `milp-mip`):** lineage ancestor queries use skew-binary jump
  pointers (Myers 1983), and flow cover literal counting, presolve substitution lookup and support
  row coverage drop their super-linear scans; results and work are unchanged.
- **Funded root cut families (`milp-mip`):** a root cut family whose last yielding round cleared
  tail-off is funded with at least its measured cost per accepted cut until it yields nothing or
  tails off; the total root cut budget scales from the measured root LP cost.
- **Root re-solve after restart (`milp-mip`, breaking):** a root restart re-runs the root LP, cut
  loop and heuristics on the restarted formulation (resumable across slices), keeping pseudocosts
  of surviving columns; an infeasible fixed formulation closes the level as optimal with an
  incumbent, and restarted reduced costs no longer drive next-level face fixings.
- **Measured tree LNS sizing (`milp-mip`, breaking):** tree LNS is gated and sized by the measured
  cost of one useful sub-MIP call instead of 32k/131k WU floors and nnz clamps, and tree-measured
  costs feed `SchedulerDelta` / `HeurScheduler` (`LnsCostPrior` and `tree_lp_axis_sub_ticks`).
- **Measured sub-MIP pricing (`milp-mip`):** root LNS admission and grants come from each rule's
  measured entry and dive cost (no 32,768 WU floor); sub-MIP strong-branching probes are priced from
  measured warm-LP and probe cost with doubling; plunging uses a measured gap/work-share band.
- **Star-family GUB cover index (`milp-mip`, breaking):** presolve GUB linking finds covering cliques
  through per-knapsack-row star families filtered by heavy items (Chvátal, Hammer 1977), matching a
  full scan in far less work; `presolve::clique::CliqueAnalysis` gains a crate-private field.
- **LP-guided shift (`milp-mip`):** after the root LP, shift runs in the fractional dive role and its
  LP-confidence start keeps the remaining slice instead of an even share.

- **Measured root completion budgets (`milp-mip`):** completion budgets come from the measured cold
  root LP cost, carried across slices and restarts; attempts resume from their investment (cold
  reduced-LP completions included, across root-to-tree hand-off), and root stage-4 shares use
  measured or priced costs instead of constant clamps.
- **Walk idle rule (`milp-mip`):** a walk sweep counts `min(movable columns, rows)` steps, so
  long-row models with few rows stop stalling the pre-LP budget; breakout repair idles after sweeps
  of its own measured setup work instead of a share of the remaining budget.
- **Plunging after an incumbent (`milp-mip`, breaking):** node selection plunges until each plunge
  is fathomed and picks the child by inference history once an incumbent exists (Achterberg, Koch,
  Martin 2005), pseudocost otherwise and breaking ties;
  `NodeSelectionPolicy::post_incumbent_plunge_limit` is removed.
- **Pre-incumbent plunge restarts (`milp-mip`):** before the first incumbent, a plunge whose child
  and sibling are both closed restarts from the best-estimate node instead of backtracking to the
  deepest open node.
- **Honest work pricing (`milp-core`, `milp-simplex`, `milp-mip`):** Work that previously ran
  unpriced or under-priced is charged where it happens, so one work unit tracks a similar amount of
  computation across subsystems: propagation charges every dequeue, activity update, rollback and
  resync; LP hold, resume, load, renew and basis capture charge the entries they copy; exact-bound
  passes and auxiliary LP solves charge the main clock instead of a muted lane; branching charges
  candidate scoring and child construction; conflict analysis charges trail visits and merged
  antecedents; heuristics charge model, trail and propagator setup; cut separation charges
  derivation merges (`O(n)` plus comparisons at their measured price) and each lumped round step.
  The same `--budget` now spends roughly two-thirds of the previous wall time.
- **Budget versus stop frames (`milp-core` clock):** `DetClock::push_stop_frame_sub_ticks` and
  `push_bounded_frame_sub_ticks` separate hard stops derived from the global work limit from
  planning budgets, and `DetClock::frame_budget_remaining_sub_ticks` exposes the remaining
  deterministic budget (never the global limit). Propagation-based heuristics price their `O(nnz)`
  setup up front (`Propagation::setup_ops_for`) and decline when it cannot fit the frame instead of
  overshooting it, and reuse the shared kernel model instead of deep-cloning it.
- **Prefix-deterministic pre-LP pipeline (`milp-mip`):** Pre-LP stage and job budgets no longer
  depend on the remaining global work; the global limit only stops jobs and drops candidates found
  past it. Every pre-LP stage limit is derived from the priced per-nonzero cost of one pass of its
  jobs (documented on `BeforeLpGatePolicy`): fix-and-propagate grows from `2` to `6` work units per
  nonzero, box repair from `1` to `6` (and `1` to `2` per integer), and rapid constructive search
  from `1` to `4`.
- **Priced heuristic propagation caps (`milp-mip`):** Lock fixing and shift-and-propagate cap
  their initial propagation at the priced cost of one root sweep (or one fixing pass when replaying
  local boxes) instead of a fixed column-count clamp, and LP-guided root roles (dives and the
  pump) receive their priced `O(nnz)` setup on top of their policy share. Rapid clique search
  refreshes its partial-solution snapshot incrementally (work proportional to the trail entries
  changed since the last refresh, not the whole trail) and charges long heap drains and forced
  literal cascades in chunks so it observes its frame deadline.

- **Breaking public facade (`crates/milp`):** Rebuilt `milp` as a thin zero-engine-leak facade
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
  `milp` facade API.
- **Staged pre-LP primal pipeline (`milp-mip`, breaking policy):** The pre-LP block runs only
  while no incumbent exists, executes box/lock rounding with one-opt repair, fix-and-propagate,
  rapid constructive search, and jump/walk repair in canonical order, and stops at the first
  verified incumbent. Each stage has its own size-relative limit
  (`policy::BeforeLpGatePolicy::{propagation, box_repair, fix_propagate, constructive,
  walk_repair}`, typed `policy::PreLpStageLimit`), and global limits are checked between
  stages. Concurrent stage jobs merge at a barrier in canonical order and charge the sum of all
  worker work. Removed `BeforeLpGatePolicy::{ring_capacity, scale_min, scale_max, work_ceiling,
  heavy_int_density_per_mille}`.
- **Root heuristic roles (`milp-mip`):** Post-LP constructive rules are chosen by incumbent state
  (fix-and-propagate, implication-graph, and rapid constructive rules keep running after the LP
  while no incumbent exists); concurrent root heuristic workers receive the same per-role share
  of one anchor as the main thread (`policy::SearchPolicy::root_roles`,
  `policy::RootRolePolicy`), and the remaining sequential roles still run after the concurrent
  batch instead of ending root heuristics.

- **No-incumbent root primal pipeline (`milp-mip`):** before the root LP, a fixed-order pipeline
  (box and lock repair, fix-and-propagate, constructive, walk repair) runs only while there is no
  incumbent and stops at the first one; each stage is bounded by a policy limit that scales with
  non-zeros and integer columns instead of a fixed ceiling or a share of the remaining budget, and
  concurrent stage jobs merge in job order with every worker's work charged. After the root LP,
  rule choice follows incumbent state rather than LP availability, the parallel path keeps running
  while there is no incumbent, and each role gets the same share of one anchor at any thread count.
- **Superlinear hot paths made near-linear with identical output (`milp-mip`):** Conflict
  analysis finds falsifying bound depths by walking per-(column, side) trail back-links instead of
  rescanning the whole trail, caches resolvent depths, and looks up units and constraints by id in
  `O(log n)` / `O(1)` (`kernel::model::Model::constraint_slot`). Weighted GUB extraction makes one
  pass per row over a dense clique incidence table. Partition refinement selects cells from an
  ordered queue. Presolve builds column profiles in one transposed sweep, memoizes live degrees,
  and stores implication graphs as CSR. Rapid-clique nogood dedup uses an epoch-stamped marker.
  Flow-cover link selection and the final branching score pass are linear. Results, work charges,
  and search paths are bit-identical; wall time drops up to 3.5x on instances that hit these paths.
- **Lock fixing priced per pass (`milp-mip`, breaking policy):** each fixing order gets one priced
  fixing pass with unused work rolling forward (stage limit 9 WU per nonzero, was 6), deepest boxes
  are copied only when backtracking below them, and exactly-one cliques use two watched members.
  Removed `BeforeLpGatePolicy::fix_propagate_max_attempts`.
- **Idle-stopped walk passes (`milp-mip`, breaking):** walk passes end after
  `WalkSatConfig::idle_sweeps` sweeps without progress (replaces `step_multiplier`) with unspent
  budget rolling forward; points get a cheap full-row screen before exact certification, skeletons
  are deduplicated per run, and guard escapes are near-linear (walk-repair limit 36 WU per nonzero).
- **Cost-derived tree heuristic budgets (`milp-mip`):** Standard rules wait until the tree pool can
  pay their smallest useful call, failing rules get doubling budgets at lower frequency (served
  least-recently-run first), and per-call ceilings derive from LP share and dive planning horizon
  instead of fixed 131,072 / 1,048,576 / 2,048 WU constants.
- **Spread-gated row propagation (`milp-mip`):** linear rows keep an upper bound on their largest
  term spread, refreshed by scans and raised by widenings, so rows that cannot tighten are no longer
  rescanned per fixing; pre-LP completion leaves the following partial-fixing sub-MIP its budget.
- **Feasibility walk kernel (`milp-mip`):** every movable column gets a jump landing, all moves keep
  neighbour scores incremental, picks and escapes follow the feasibility-jump kernel, and failed
  guard-escape searches may cost at most what the moves have.
- **Shift-and-propagate starts (`milp-mip`):** starts split the remaining budget evenly with unused
  work flowing forward, and fixing uses depth-bounded discrepancy search instead of a fixed
  per-step propagation cap.
- **Tree heuristic accounting (`milp-mip`):** dive steps scan only still-open columns, miss backoff
  accumulates across tree epochs, and the deferred root heuristic pass is charged as root work.
- **Phase attribution closes on the clock (`milp`, `milp-mip`, `milp-simplex`, `milp-bench`):**
  worker work no phase records lands in a new `node_overhead` phase (`--phases-out` TSV grows from
  33 to 35 columns). Basis capture is
  linear-time and charged once, propagator backtracks cost only the changes undone, and
  fractional-node boxes are built only when a heuristic uses them. Sub-MIP plunging now syncs the
  propagator to the plunged child.
- **Cheaper presolve on long rows (`milp-mip`):** weighted GUB search charges each clique once
  instead of a row scan per target; presolve passes re-run only when they yielded or the model
  changed, and probing declines probes whose projected cost exceeds the remaining budget.
- **Lock-fixing orders stop on their fix rate (`milp-mip`):** an order that has backtracked stops
  once its cost per fixed integer can no longer finish within its pass, leaving the budget to later
  orders; rolling back an order is charged to the stage clock.
- **Strong branching throttles smoothly (`milp-mip`):** strong branching is no longer switched off
  when its work share exceeds a third of LP work; the existing share scaling throttles it instead.
- **GUB-link row tightening (`milp-mip` presolve):** each GUB-link row is tightened by its covering
  clique in a separately budgeted pass after the clique pass, and the covering-clique search is a
  fully charged sorted-list intersection, strengthening root bounds when the clique pass runs out.
- **Sub-MIP leaf recovery spacing (`milp-mip`):** fractional leaf recovery is spaced by its own
  measured cost instead of the node LP cost, so full-model completions no longer dominate work in
  mixed neighbourhoods.

### Fixed

- **Epoch level unscaling, dual-bound events, and tree estimator (`milp`, `milp-mip`, `bench/`, breaking):**
  `SearchEvent::EpochCommitted` and `ProgressEvent::EpochCommitted` now carry `level` so
  multi-objective bounds unscale with the active level's sense, scale, and offset, and
  `GapRecorder`/`TreeRecorder` filter `level.index() == 0`; parallel root workers merge clock
  deltas before announcing incumbents and gate round emissions on `round_budget_ok`; the tree
  forecast anchors its series at positive origin with adaptive `cur_off/16` power-of-two
  resolution, scales `BoundSum` dynamically, prunes dominated paused tasks, defers closed
  progress until all blocks settle, and includes post-commit proof work in `TreeRecorder`.
- **Benchmark integral horizon and work accounting (`bench/`):** Enforced strict `Horizon`
  clamping so post-budget overruns cannot improve or dilute `gap_integral` and `primal_integral`,
  and unified `clock_work` accounting across benchmark suites.
- **Steered vertex confirmation and exact LP/MIP soundness (`milp-simplex`, `milp-core`, `milp-mip`, `milp`, breaking):**
  Added `solve::solution::VertexConfirmation` and `View::vertex_confirmation()` so steered
  stand-in optima are never mistaken for primal-confirmed vertices, bounded simplex cold starts by
  the frame clock, and enforced exact primal-dual feasibility before reporting `Optimal` or
  `Unbounded` (`proof::HeldLevels` and `DropHold` recession checks, `LeafClosureProof` leaf
  closure tracking, `OnlyIf`/`Iff` ray and presolve fixes, steering-row dual bounds, cut frame
  budgets, `OnlyIf` 1-UIP polarity, rational base points, exact open-domain splitting, and
  `milp::check` surrogate/indicator verification).
- **Unbounded rays on steered optima (`milp`, `milp-mip`, `milp-simplex`):** optima resting on
  outward `2^53` stand-ins settle instead of aborting, and when no single edge carries a ray both
  entry points solve a recession LP for an exactly verified one rather than erroring or reporting
  `Optimal` at the stand-ins; rays from presolved or decomposed MIPs are reported in model columns.
- **Optimal on a starved recession LP (`milp-mip`):** a tree exhausted on a level with unboxed
  columns and no safe root bound keeps `Optimal` only if the recession LP proves the relaxation
  bounded; otherwise it reports `Unbounded` with a verified ray or stops with the recession LP's
  work-limit or fault reason. A root ray that does not verify in the block's columns stops the
  level instead of reporting `Unbounded` without a ray.
- **Pure-LP dispatch recovery (`milp-mip`, `milp-simplex`):** the MIP engine's pure-LP dispatch
  re-solves faulted or unverified LPs along the LP path's polish ladder (`Polish::LADDER`,
  `LpSession::reseat`); unverified infeasibility is a fault, and an unverified optimal basis gives
  `Unknown` an exact dual bound.
- **Lexicographic objectives past `2^53` (`milp-simplex`, `milp-mip`, breaking):** open row sides
  past the magnitude limit steer instead of being refused, so levels whose objective activity range
  passes `2^53` lower; `Builder::lp_objective` and `builder::Error::ObjectiveNotRepresentable` are
  removed. Fractional holds past the row-side limit are refused where they are built.
- **Integer-coefficient refusal before scaling (`milp-core`):** models whose integer-column
  coefficients cannot fit in `2^46` under any scaling are refused in `O(nnz)` before the coupled
  scaling passes.
- **Bounds past the bound limit (`milp-mip`):** reduced-cost fixing and propagation no longer store
  bounds past `2^53` on a free side (a "bound would widen" abort); such bounds are dropped as a
  valid relaxation.
- **Lifted-cover table pricing (`milp-mip`):** knapsack cover lifting sizes and prices its DP table
  by the reachable lifted range instead of the configured cap, so small rows no longer exhaust the
  family's root budget.
- **Progress events on decomposed levels (`milp-mip`):** incumbents and dual bounds of a level
  solved as independent blocks are reported in full-model objective space (fixed-column offset plus
  every block) and only once every block has one, instead of as one block's partial objective;
  incumbents adopted by root heuristics, the root portfolio, and pure-LP blocks are announced, and
  optimal-face tie passes emit no events.
- **Pure LPs on the MIP entry point (`milp`, `milp-mip`):** `Model::solve` and `LoadedMps::solve`
  run pure LPs on the exact LP path (presolve plus exact basis reconstruction) instead of
  reporting an exhausted work budget; the MIP pure-LP dispatch for lexicographic levels and fixed
  integers claims `Optimal` only with an exact dual proof and reports unverified stops faithfully.
- **Later-level claim validity (`milp-mip`):** in lexicographic solves, cuts, pool re-entry,
  reduced-cost fixings and conflicts derived at a level after the first are valid at that level,
  not only at later ones.
- **Pre-LP pipeline in decomposed solves (`milp-mip`):** root-init slices run the pre-LP gate under
  the caller's root stage cap, so multi-block models no longer skip it.
- **Propagator sync on diverged trails (`milp-mip`):** trail entries carry never-reused serials and
  `Propagation::mark` returns a `Checkpoint` of the synced history, so bounds pushed while the
  propagator lagged (rapid clique search, dives and pump steps over local boxes) are replayed.
- **Completion and probe budgets hold (`milp-mip`, `milp-simplex`, breaking):** completion attempts
  price their hold, load, restore and fixing scans up front, so an expired attempt overruns its grant
  by at most one simplex check; probing projects whole candidates; multi-worker strong branching
  counts in-flight probes instead of clamping at LP/3; `solve_exact_completion_metered` honours the
  caller's `work_cap`. `Session::hold_footprint`/`resume_footprint` are added; `ProbeCost`,
  `WorkingCompletion` and related completion items are now crate-private.
- **Clique-implied row sides (`milp-mip` presolve):** a row side is dropped only when every backing
  clique comes from a live row that keeps its own side, so overlapping rows can no longer drop each
  other's side and let the reduced model accept points the original rejects.
- **Warm heuristic completions on the live LP (`milp-mip`, `milp-simplex`):** mixed-model skeletons
  are completed by a warm fixed-integer re-solve with budgets from measured re-solve cost, resuming
  from the reached basis; their work and copies (`Session::settle_copies`) are charged to the
  completion, and root cut-loop LP budgets use the measured root LP cost only.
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
- **Unrepresentable dynamic-cut compaction (`milp-mip`, `milp-simplex`):**
  - `lp_bridge::session::LpSession::{deactivate_dynamic_cuts,deactivate_dynamic_cuts_since}` now fall back to atomic `compact_dynamic_cuts` when `simplex::deactivate` reports `DeactivationError::Unrepresentable`, resetting column and base-row bounds to `LoweredModel` bounds while preserving the active objective, surviving dynamic cuts, pool row references, and `DetClock` scan/copy accounting.
  - Added `milp_simplex::session::Session::pending_copies` and carried pending basis-copy debt across `Session::rebuild`.

### Removed

- Removed `policy::CutsPolicy::node_max_depth` (`milp-mip`, breaking); replaced by continuous
  bound-distance and work-budget gating in `cuts::tree_policy::TreeCutPolicy`.
- Consolidated and retired legacy transitional crates (`milp-lp`, `milp-presolve`, `milp-cuts`,
  `milp-testkit`, `milp-search`) into `milp-mip`, `milp`, and standalone `bench/`.
