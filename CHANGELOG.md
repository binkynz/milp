# Changelog

All notable **user-facing** changes to the `milp` workspace crates. Published crates share one
workspace version and release together. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/) as Cargo applies it before 1.0.

Record only public API, CLI, format, certification, or observable solver-contract changes here —
never internal refactors, threshold tuning, or private module reorganizations.

## [Unreleased]

### Added

- **Exact arbitrary-precision & fixed-width arithmetic (`milp-exact`):** Checked 384-bit and
  3,584-bit integer/rational primitives with zero default dependencies, plus optional `bigint`
  rationals, dyadic arithmetic, multi-prime Dixon lifting, and sparse rational Markowitz solving.
  Plain GCD uses half-word unimodular reductions with sign-safe combining, and Dixon lifting uses
  finer checkpointing past 256 steps with wider Karatsuba leaves.
- **Deterministic problem IR & exact checker (`milp-core`):** Immutable `Problem` IR supporting
  `Linear`, native `Indicator`, and native `Cardinality` constraints, `DetClock` deterministic work
  accounting, bounded parallel execution, and exact rational feasibility/objective verification.
  Added `Execution::sub_executor`, `BudgetFrame`, `StopFrame`, `GlobalClock::absorb`,
  `DetClock::record_scan`, `DetClock::with_optional_stop_frame`, `clock::Budgeted<T>` (keeping
  budget exhaustion and cancellation, with any partial result, distinct from a completed answer),
  `row_origin::StampedPoolRef`, and shared `util` helpers. `milp_heur::row_eval::count_widened_row_violations`
  now returns `milp_core::clock::Budgeted<usize>` instead of `Option<usize>`. `ThreadPool::next_solve_id` now allocates above the `u32` range to avoid
  colliding with caller-chosen IDs; cancelled or aborted pool epochs release tasks before returning;
  and building models with rational coefficients no longer emits spurious internal error logs.
  Common-denominator exact verification scales its bit limit with the widest coordinate denominator
  and accumulates rows without per-term big-integer allocations.
- **Exact-certified simplex LP engine (`milp-simplex`):** Dual simplex, two-phase primal simplex,
  and in-place sifting solvers with steepest-edge/Devex pricing, bound-flipping ratio tests, and
  unforgeable primal/dual/Farkas/ray certificates. Cold automatic LP solves may race an
  interior-point barrier with crossover against the selected simplex engine deterministically
  (`SimplexPolicy::race` disables it; `Session::set_execution` configures thread execution).
  Added `Session::with_method` (RAII guard), `Session::apply_config`, and
  `View::safe_repaired_with_clock` (an exact safe bound that keeps dyadic multipliers and reduced
  costs readable on columns without finite bounds); a failed
  `Session::set_scaling` now preserves the previous scaling. Barrier solves use minimum-fill
  ordering, 8-column dense kernels, and merged panels. `Session::new` now initializes scaling,
  state, basis, and engines lazily on first use (reporting any build fault on first use and every
  subsequent solve). `RaceBudget::early` now defaults to `Some(EarlyStart::default())` for
  cost-forecasted barrier head starts on dense-column LPs (with `EarlyStart::column_nonzeros`
  replacing `EarlyStart::pace`). Basis refactorization peels column singletons directly into upper
  storage before loading any remaining active submatrix. The interior-point method now keeps long
  columns as vertices of a quasidefinite factorization instead of a dense Schur complement, and
  cold races that run out of budget now report the better proved bound between the simplex and
  interior-point arms while keeping the simplex arm advancing during the interior-point head
  start, including models with a few one-sided open columns. Added `Session::held_bound` and
  `LpSession::held_pending_presolve_bound` so budget-paused solves surface already-proved exact
  bounds without running another evaluation.
- **Exact LP/MIP session execution wiring (`milp-lp`, `milp-model`, `milp-search`):** Added
  `LpSession::set_execution`, `LpSession::race_report`, and `ExactLpSession::set_execution` with
  results independent of execution mode. Concurrent solves sharing one `ThreadPool` no longer
  collide on `DuplicateSolve`. Replaced `milp_cuts::pool::StampedRowRef` with
  `milp_core::row_origin::StampedPoolRef` and added `ActiveDynamicCutRow::row_ref`. Added
  `LpSolver::set_execution` and `LpOptions::with_duals`; pure-LP `Model` solves now honor
  `Options::execution` and skip unused dual reduction, and exact LP solves defer safe-bound
  evaluation until basis verification fails. Pre-LP primal search now runs only core rules before
  the opening LP, leaving set-cover, shift-and-propagate, and implication-graph fixing for the root
  suite and omitting interval sweep prior to the root LP. Exact-basis polishing raised its
  default per-rung pivot ceiling to `200_000` so simplex restart fallbacks complete on larger
  LPs, and Gomory separation charges `DetClock` incrementally with abort-only stop-frame checks.
  LP duals and Farkas multipliers now only price declared row sides; bound-implied sides are
  reported through reduced costs. Fixed LP solves that could stop without an answer on
  ill-conditioned bases, and stale dual pricing or resumed peer iterates after switching simplex
  methods in a session. Parallel root dive workers now seed their heuristic pool from the carried
  incumbent, and accepted leaves without a dual closure proof split their open integers instead of
  closing unproved. Primal simplex now enforces phase-spanning handoff and stall guards with
  alternating Bland pricing, idle `Session::undo` calls keep paused sifting stages, and
  infeasibility rays fall back to small-denominator rounding under exact verification. Bound
  certification now keeps planning allowances separate from outer stop frames so stop limits
  preempt work without altering planning decisions, and primal stall state resets cleanly across
  phase handoffs. Dual ratio walks treat cancelled slopes within `16 * f64::EPSILON` as rounding,
  and an uncertified ray on an updated factor triggers one refactorization before forbidding the
  row. Discovery RENS plunges now use `DiveArm::BasisRoom` instead of repeating `Coefficient`.
  Tied free nonbasic columns now retreat to interior zero instead of remaining on stand-in bounds,
  simplex objectives use compensated summation when terms risk cancellation, and parallel root
  heuristic batches preserve completion headroom, pre-stop incumbents, and serial wave prefixes.
  Exact LP sessions (`milp-lp`) now enable opt-in simplex sharpness refinement (`Sharpness::On`)
  while keeping internal MIP steering at `Sharpness::Off`, and parallel root rounds merge in
  canonical worker order so pre-stop incumbents are retained. Added `VertexConfirmation::Doubted`
  so an accepted optimum restored after strict sharpening fails is never misreported as
  `Confirmed`; `shift`, `lock_fixing`, and `rounding` now complete exact integer verification on
  candidates already found at frame expiry; opening parallel-root LP bursts extend past `2_048`
  ticks only while the certified dual bound rises; removed the unused `ParRootPolicy::canonical_ordinal_merge`
  field; and `milp-bench` `--settings` JSON rejects unknown top-level and `ablation` fields.
  Parallel tree epochs now settle at the work limit in canonical worker order (keeping only
  incumbents stamped within the remaining budget and reopening cut workers' nodes), and expired
  mixed-integer heuristic frames skip speculative LP completions while still certifying exact
  all-integer candidates. Sifting outer pricing now checks cancellation between batches and
  refactorizes via direct polish when final duals exceed tolerance; the feasibility pump stops on
  explicit work-cap truncation with a fixed `25%` completion reserve and adds L1 epigraph support
  for half-bounded integers. Added `presolve::Outcome::Fault` so internal simplex presolve faults
  report typed errors instead of silent fallbacks; `milp-lp` and `milp-model` now propagate those
  faults loudly. Exact basis reconstruction in `milp-lp` now peels triangular singleton rows and
  columns before p-adic lifting. Discovery RENS now uses `StopOnFirst` with at most `3` retries
  and hands deferred dive skeletons straight to completion without launching a cold sub-MIP;
  present-incumbent RENS retries at most once to roll back speculative fractional fixings.
  Tableau cut rounds now enforce a smooth round- and depth-adaptive Gomory support cap, and
  zero-gain root cut rounds stop once cut work exceeds `5/16` of cumulative LP work (was `5/8`).
  Removed the unused `milp_cuts::control::BranchTransition::final_strategy` and
  `CutLoopDecision::Continue::strategy` fields; `CutSchedulerState::strategy` now returns the
  configured static strategy without escalation. Global reduced-cost fixing now uses strict
  integral cutoffs on final untied all-integer levels (while keeping tie-preserving level
  transitions non-strict), presolve generalizes coefficient tightening to general integers with
  closed binding bounds and meters covering-group extraction, `milp_cuts::pool::CutPool` returns
  `Inserted::{New, Existing}` (aging only on new cuts and resetting age on duplicates) with
  identity-anchored dormant probe cursors, conservation-base aggregation adds breadth-first
  multi-node cut-set rows, and barrier dense updates cache-block targets in 4-column tiles with
  reused solve buffers. Multi-objective level transitions now carry
  non-symmetry, uncertified cuts across presolve boundaries (and no longer carry symmetry-breaking
  cuts or clauses across levels even when presolve is identity). Fixed-denominator GCD in
  `milp-exact` now reuses cached divisor factors across consecutive calls with exact small-ratio
  certification and zero-alloc `u64`-limb remainder fallback. Exposed `milp_lp::presolve::ReducedLp`
  as the shared LP presolve/postsolve driver reused by `milp-model` (and propagated reduced-solve
  invariant faults loudly during warm starts). Gap-weighted strong-branching overflow now grants
  matching tree sub-MIP budget as the optimality gap closes; starved root cut escalation stops once
  selection accepts a cut, preserves skipped families' next-round turn, skips escalation after
  dense rounds, and uses widened `u128` LP-to-cut rate scaling; plain integer GCD lowers its
  single-word Euclid stop to `2^31` with two packing stages up to `256` limbs. Truncated radix-`2^61`
  Dixon multiplication now uses a `3/5` short-product split above `128` digits. LP, simplex, and
  bridge errors now preserve typed `InvariantError` payloads via `engine_fault()` (including
  `milp_lp::recession::try_settle()` and strict polish/presolve/cut-batch fault separation).
  Renamed `HeurScheduler::refresh_credits`'s exempt-spend parameter to `exempt_sub_mip_sub_ticks`.
  Added `milp_presolve::Postsolve::forward()` and composable `ForwardMap` (plus
  `Postsolve::with_reduced`) mapping original columns and rows into reduced coordinates.
  Added parallel 2-fold pseudo-Mersenne carry folding in `milp-exact` Dixon schoolbook leaves and
  cached radix-`2^61` Karatsuba divide-and-conquer Mersenne digit evaluation above 160 digits
  (with fail-loud fallback to Horner evaluation). Added `milp_presolve::postsolve::ProblemBasis`,
  `LpBasis`, and `ForwardMap::crush_basis()` for capturing, crushing, balancing, and lowering
  warm bases across presolve boundaries without extra crate dependencies. Single-thread root
  steering heuristics now scale their allowance to `2x` prior root LP work (with a 512-tick
  warmup floor and the existing 32,768-tick ceiling) so paused root LPs resume promptly. Sub-MIPs
  and root restarts now crush and load parent warm bases through `ForwardMap` and `ProblemBasis`.
  Added lazy exact cutoff dual-proof certificates (`milp_simplex::cert::Cutoff`,
  `Session::cutoff_certificate()`, `LpSession::cutoff_proof()`) sharing verification and lifting
  with `Farkas`. Fixed three presolve replay/confirmation bugs for fixed columns under
  `BoundSubstituted`, complementary indicator branch pairing, and folded clique conflicts.
  Added lazy exact dual-bound certificates (`milp_simplex::cert::DualBound`,
  `Session::bound_certificate()`, `Session::verify_bound()`, `LpSession::bound_proof()`,
  `CutoffProof::bound()`, `VerifyError::BoundRejected`), and tightened shared weak-duality
  verification across `Farkas`, `Cutoff`, `DualBound`, and `PrimalDual` to reject duplicate,
  out-of-order, unknown, deactivated, or steering-side multipliers. Made
  `LpSession::settle_pending_presolve_warm` public (fixing its intra-doc link) and marked
  `CutoffProof::safe_bound` `#[must_use]`. Override-objective sub-MIPs now start cold instead of
  loading parent warm bases, `milp-search` now routes engine faults through `SearchError::Invariant`
  across recession, polish, cut sync, and pure-LP ray paths, and `SolveOutcome.closes` exposes
  per-reason node and probe-arm closure counts. Hardened presolve replay confirmation paths to
  fold live rows before clique probes without mutating caller state.
  Tightened shared weak-duality verification to skip steering scans on unsteered models and reject
  explicit zero-numerator multipliers. Presolve replay now confirms trailing clique contradictions
  from the pass-start snapshot, folds only non-parallel terms before parallel row merges, and tries
  each redundant side during `CoefficientTightened` replay. Single-thread opening root warm starts
  now propagate engine faults through `settle_pending_presolve_warm()`, and Farkas conflict
  extraction omits open-side rows before resolving them.
  Single-thread root steering heuristics now cap each pass to a fixed share of the episode's
  LP-scaled allowance (returning unused work to the paused LP). Barrier panel subtraction now
  validates contiguous source lengths once per panel without altering floating-point order, and
  cached-factor GCD reduction uses exact division for the small-ratio divisor step.
  `Devex::Account` now selects `Devex::Always` on tall models (`rows > 10 * columns`). Adapted
  all-slack bases skip DSE BTRAN norm recomputation and take exact unit weights, and root opening
  skips redundant LP-level presolve after a completed linear MIP presolve leaves fewer than 1 in 20
  singleton columns (and fewer than the row count).
  Presolve row cleaning now processes dirty rows in FIFO order (`VecDeque`) instead of LIFO,
  probing skips linear row scans when exact slack precludes tightening and stops a probing loop
  after spending `1/8` of its budget without a reduction, and `cover/refute` now preserves
  mid-group progress when its frame expires. Multi-level solves no longer return a non-optimal
  point or a false `Infeasible` when presolve merges parallel columns and then fixes their sum.
  Mixed-integer solves with a continuous objective no longer stop as feasible with a near-zero gap
  when the last leaf's LP basis misses the exact optimum by less than the simplex tolerance.
  Added `EarlyStart::sample` for smooth barrier-race forecasting, enabled cold races under a
  cutoff (keeping the cutoff strictly on the simplex arm and updating `cutoff_certificate()` when
  resumed with a different cutoff), and added read-only `Session::best_interior_primal()`.
  Multi-level solves whose exact hold exceeds the row limits now return the settled levels'
  solution as `Feasible` (`Aborted`) instead of failing with `InvalidOptions`.
  Added `milp_model::policy::LexMode` (`Off`, `Pairs` default, `Full`) replacing
  `SymmetryPolicy::lex: Switch` (so `static_lex` ablation disables static pair cuts cleanly while
  keeping default pair symmetry breaking), plus `SymmetryPropagator::enforced_lex_pairs`.
  Added `milp_simplex::barrier::solve_with_execution` for deterministic parallel elimination-tree
  subtree refactorization (bit-exact `value`, `pivot`, and `DetClock` across worker counts).
  Added `milp_model::lp_bridge::completion::try_solve_exact_completion_resumable`; removed
  `milp_lp::recession::settle` (use `try_settle`) and `LpSession::apply_pending_presolve_warm`
  (use `settle_pending_presolve_warm`). Preserved paused reduced-basis warm starts on transient
  cancel/expiry during `resume_presolve_warm`, guarded `primal_iterate` against non-finite values,
  and propagated basis-load engine faults in cold completion. Certified flow-cover separation now
  emits exact two-arm integer split proofs (`cut_vipr` verified), symmetry propagation skips
  orbital passes with no explored sibling branch, barrier conditioning repair retries the
  next-longest row when the longest fails to exchange, single-thread steering drops unused absolute
  per-pass tick caps in favor of LP-scaled shares, and multi-worker clause synchronization replays
  bounded delta logs in steady state instead of copying the full store. Added
  `SelectionRequest::with_pool_hits` and `SelectedCuts::reactivated` so dormant cut-pool hits
  compete fairly with new cuts on efficacy, dynamism, and orthogonality (preventing duplicate
  entries in tree rounds), propagated cancellation through derived-VUB static merges, shared
  barrier factorizations across spare workers in `session/race` without changing outcomes or work,
  carried valid global cuts across non-symmetry root restarts, and mapped cold-completion engine
  faults to `SolveError::Invariant` instead of `InvalidOptions`. Barrier solves now take about
  10-20% less time on large LPs with identical results, and multi-level solves now carry normalized
  pseudocost gains across levels as intended (fixing a bug where level transitions dropped them).
- **Exact file codecs & VIPR 1.0 verification (`milp-format`):** Decimal-preserving `.mps`/`.mps.gz`
  and `.sol`/`.json` readers/writers with deterministic permutation, plus VIPR 1.0 proof formatting
  and checking.
- **Exact branch-and-cut MIP solver (`milp`):** Public Rust API supporting single- and
  multi-objective lexicographic solves, presolve with lossless postsolve replay, symmetry breaking,
  nine exact cutting-plane families, primal heuristics, 1-UIP conflict learning, parallel
  deterministic search, and optional VIPR 1.0 proof generation.
- **Command-line tool (`milp-cli`):** `milp solve`, `milp check`, and `milp verify` commands with
  exact rational verification and JSON telemetry output.
