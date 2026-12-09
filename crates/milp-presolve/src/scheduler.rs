//! Deterministic yield-controlled multi-round pass scheduler backed by [`clock::WorkClock`]
//! ticks (`ClockFrame` / `ClockView::spent_*`) and cooperative [`AtomicBool`] cancellation polling.
//!
//! Every budget decision depends solely on deterministic problem size and cumulative work ticks
//! recorded on [`clock::WorkClock`], guaranteeing strict prefix determinism across solve runs.
//!
//! # References
//!
//! - Martin W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer
//!   programming problems. ORSA Journal on Computing 6(4):445-454.
//! - Tobias Achterberg, Daniel Junglas, Roland Wunderling (2012). Deterministic parallelization
//!   through atomic task computation. US Patent 8,601,486 B2.
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, Dieter Weninger (2020).
//!   Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

use std::sync::atomic::AtomicBool;

use milp_core::clock;

/// Reason presolve scheduling halted early.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StopCause {
    /// Cooperative cancellation flag was signaled.
    Cancelled,
    /// Active [`clock::ClockFrame`] deadline or deterministic tick cap was reached.
    WorkLimit,
}

/// Continuation status returned by [`PresolveScheduler::poll`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScheduleStatus {
    /// Execution may proceed.
    Continue,
    /// Execution must stop early (caller preserves already-journaled reductions on `WorkLimit`).
    Stop(StopCause),
}

impl ScheduleStatus {
    /// Returns `true` when execution may continue.
    #[must_use]
    pub const fn is_continue(self) -> bool {
        matches!(self, Self::Continue)
    }

    pub(crate) const fn is_running(self) -> bool {
        self.is_continue()
    }

    /// Returns `Some(cause)` when halted, or `None` when continuing.
    #[must_use]
    pub const fn cause(self) -> Option<StopCause> {
        match self {
            Self::Continue => None,
            Self::Stop(cause) => Some(cause),
        }
    }
}

#[derive(Clone, Debug)]
struct PassGateSet {
    primal_fixpoint: YieldController,
    empty_columns: YieldController,
    row_gcd: YieldController,
    implied_integers: YieldController,
    indicators: YieldController,
    coefficient_strengthen: YieldController,
    parallel_rows: YieldController,
    clique_extract: YieldController,
    implication_graph: YieldController,
    probe: YieldController,
    scc: YieldController,
    doubleton_substitute: YieldController,
    column_stage: YieldController,
}

impl PassGateSet {
    fn new(nonzeros: u64, specs: [EffortSpec; PassKind::COUNT]) -> Self {
        let [s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12] = specs;
        Self {
            primal_fixpoint: YieldController::with_spec(PassKind::PrimalFixpoint, nonzeros, s0),
            empty_columns: YieldController::with_spec(PassKind::EmptyColumns, nonzeros, s1),
            row_gcd: YieldController::with_spec(PassKind::RowGcd, nonzeros, s2),
            implied_integers: YieldController::with_spec(PassKind::ImpliedIntegers, nonzeros, s3),
            indicators: YieldController::with_spec(PassKind::Indicators, nonzeros, s4),
            coefficient_strengthen: YieldController::with_spec(
                PassKind::CoefficientStrengthen,
                nonzeros,
                s5,
            ),
            parallel_rows: YieldController::with_spec(PassKind::ParallelRows, nonzeros, s6),
            clique_extract: YieldController::with_spec(PassKind::CliqueExtract, nonzeros, s7),
            implication_graph: YieldController::with_spec(PassKind::ImplicationGraph, nonzeros, s8),
            probe: YieldController::with_spec(PassKind::Probe, nonzeros, s9),
            scc: YieldController::with_spec(PassKind::Scc, nonzeros, s10),
            doubleton_substitute: YieldController::with_spec(
                PassKind::DoubletonSubstitute,
                nonzeros,
                s11,
            ),
            column_stage: YieldController::with_spec(PassKind::ColumnStage, nonzeros, s12),
        }
    }

    const fn get(&self, kind: PassKind) -> &YieldController {
        match kind {
            PassKind::PrimalFixpoint => &self.primal_fixpoint,
            PassKind::EmptyColumns => &self.empty_columns,
            PassKind::RowGcd => &self.row_gcd,
            PassKind::ImpliedIntegers => &self.implied_integers,
            PassKind::Indicators => &self.indicators,
            PassKind::CoefficientStrengthen => &self.coefficient_strengthen,
            PassKind::ParallelRows => &self.parallel_rows,
            PassKind::CliqueExtract => &self.clique_extract,
            PassKind::ImplicationGraph => &self.implication_graph,
            PassKind::Probe => &self.probe,
            PassKind::Scc => &self.scc,
            PassKind::DoubletonSubstitute => &self.doubleton_substitute,
            PassKind::ColumnStage => &self.column_stage,
        }
    }

    const fn get_mut(&mut self, kind: PassKind) -> &mut YieldController {
        match kind {
            PassKind::PrimalFixpoint => &mut self.primal_fixpoint,
            PassKind::EmptyColumns => &mut self.empty_columns,
            PassKind::RowGcd => &mut self.row_gcd,
            PassKind::ImpliedIntegers => &mut self.implied_integers,
            PassKind::Indicators => &mut self.indicators,
            PassKind::CoefficientStrengthen => &mut self.coefficient_strengthen,
            PassKind::ParallelRows => &mut self.parallel_rows,
            PassKind::CliqueExtract => &mut self.clique_extract,
            PassKind::ImplicationGraph => &mut self.implication_graph,
            PassKind::Probe => &mut self.probe,
            PassKind::Scc => &mut self.scc,
            PassKind::DoubletonSubstitute => &mut self.doubleton_substitute,
            PassKind::ColumnStage => &mut self.column_stage,
        }
    }
}

/// Shared deterministic multi-round pass scheduler reading only [`clock::WorkClock`] spent work
/// (`ClockFrame` / `ClockView::spent_*`) and polling an optional cooperative [`AtomicBool`] cancel
/// token.
#[non_exhaustive]
#[derive(Debug)]
pub struct PresolveScheduler<'a> {
    clock: &'a mut clock::WorkClock,
    cancel: Option<&'a AtomicBool>,
    start_raw: u64,
    tick_cap: Option<clock::WorkTicks>,
    weighted_yield: u64,
    pass_gates: Option<PassGateSet>,
    active_pass: Option<(PassKind, bool)>,
    pass_throttled: bool,
}

impl<'a> PresolveScheduler<'a> {
    /// Creates a scheduler driving `clock` and polling optional `cancel`.
    #[must_use]
    pub fn new(clock: &'a mut clock::WorkClock, cancel: Option<&'a AtomicBool>) -> Self {
        let start_raw = clock.view().spent_raw();

        Self {
            clock,
            cancel,
            start_raw,
            tick_cap: None,
            weighted_yield: 0,
            pass_gates: None,
            active_pass: None,
            pass_throttled: false,
        }
    }

    /// Attaches a deterministic coarse-tick ceiling relative to scheduler creation.
    #[must_use]
    pub const fn with_tick_cap(self, ticks: clock::WorkTicks) -> Self {
        Self {
            tick_cap: Some(ticks),
            ..self
        }
    }

    /// Returns a read-only [`clock::ClockView`] over the underlying worker clock.
    #[must_use]
    pub fn view(&self) -> clock::ClockView<'_> {
        self.clock.view()
    }

    /// Returns cumulative priced raw work units elapsed since this scheduler was created.
    #[must_use]
    pub fn elapsed_raw(&self) -> u64 {
        self.clock.view().spent_raw().saturating_sub(self.start_raw)
    }

    /// Returns cumulative coarse ticks elapsed since this scheduler was created.
    #[must_use]
    pub fn elapsed_ticks(&self) -> clock::WorkTicks {
        clock::WorkTicks::from_raw(self.elapsed_raw())
    }

    /// Records `count` deterministic operations in `family` on the underlying worker clock.
    pub fn record(&mut self, family: clock::CounterFamily, count: u64) {
        self.clock.record(family, count);
    }

    /// Records `count` linear scan operations (`CounterFamily::Scan`).
    pub fn record_scan(&mut self, count: u64) {
        self.clock.record(clock::CounterFamily::Scan, count);
    }

    /// Records `count` structure/classification operations (`CounterFamily::Detection`).
    pub fn record_detection(&mut self, count: u64) {
        self.clock.record(clock::CounterFamily::Detection, count);
    }

    /// Records `count` bound/probing propagation operations (`CounterFamily::Propagation`).
    pub fn record_propagation(&mut self, count: u64) {
        self.clock.record(clock::CounterFamily::Propagation, count);
    }

    /// Records `count` setup/screening/emission operations (`CounterFamily::Setup`).
    pub fn record_setup(&mut self, count: u64) {
        self.clock.record(clock::CounterFamily::Setup, count);
    }

    /// Returns `true` if cooperative cancellation has been requested.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        clock::CancelToken::flag_cancelled(self.cancel)
    }

    /// Polls cooperative cancellation, active [`clock::ClockFrame`] expiration, and optional
    /// deterministic tick cap.
    #[must_use]
    pub fn poll(&self) -> ScheduleStatus {
        if self.is_cancelled() {
            return ScheduleStatus::Stop(StopCause::Cancelled);
        }
        if self.clock.is_frame_expired() {
            return ScheduleStatus::Stop(StopCause::WorkLimit);
        }
        if self.tick_cap.is_some_and(|cap| self.elapsed_ticks() >= cap) {
            return ScheduleStatus::Stop(StopCause::WorkLimit);
        }

        ScheduleStatus::Continue
    }

    /// Records `count` operations in `family` and immediately polls continuation status.
    #[must_use]
    pub fn step(&mut self, family: clock::CounterFamily, count: u64) -> ScheduleStatus {
        self.clock.record(family, count);
        self.poll()
    }

    /// Opens a nested [`clock::ClockFrame`] capped at `min(parent_deadline, now + own_cap_raw)`.
    pub fn push_frame(&mut self, own_cap_raw: u64) -> clock::ClockFrame<'_> {
        self.clock.push_frame(own_cap_raw)
    }

    /// Borrows the underlying [`clock::WorkClock`] mutably.
    pub fn clock_mut(&mut self) -> &mut clock::WorkClock {
        self.clock
    }

    /// Returns the cooperative cancellation token, if any.
    #[must_use]
    pub const fn cancel_token(&self) -> Option<&'a AtomicBool> {
        self.cancel
    }

    pub(crate) fn flag_cancelled(cancel: Option<&AtomicBool>) -> bool {
        clock::CancelToken::flag_cancelled(cancel)
    }

    pub(crate) fn init_pass_gates(&mut self, nonzeros: u64, specs: [EffortSpec; PassKind::COUNT]) {
        self.pass_gates = Some(PassGateSet::new(nonzeros, specs));
        self.active_pass = None;
        self.pass_throttled = false;
    }

    pub(crate) fn pass_allows_more(&self, kind: PassKind) -> bool {
        self.pass_gates
            .as_ref()
            .is_none_or(|gates| gates.get(kind).status().allows_more())
    }

    pub(crate) fn begin_pass(&mut self, kind: PassKind, enforce_yield_stop: bool) -> bool {
        self.pass_throttled = false;
        if enforce_yield_stop && !self.pass_allows_more(kind) {
            self.active_pass = None;
            return false;
        }
        self.active_pass = Some((kind, enforce_yield_stop));

        true
    }

    pub(crate) fn end_pass(&mut self) {
        self.active_pass = None;
        self.pass_throttled = false;
    }

    pub(crate) const fn is_pass_throttled(&self) -> bool {
        self.pass_throttled
    }

    pub(crate) fn charge_pass(&mut self, kind: PassKind, ticks: u64) {
        if let Some(gates) = &mut self.pass_gates {
            gates.get_mut(kind).charge_work(ticks);
        }
    }

    fn record_pass_step(&mut self, count: u64) -> ScheduleStatus {
        let poll = self.poll();
        if !poll.is_continue() {
            return poll;
        }
        if let Some((kind, enforce)) = self.active_pass
            && let Some(gates) = &mut self.pass_gates
        {
            let gate = gates.get_mut(kind);
            if count <= 1 {
                gate.record_item(count);
            } else {
                gate.charge_work(count);
            }
            if enforce && !gate.status().allows_more() {
                self.pass_throttled = true;
                return ScheduleStatus::Stop(StopCause::WorkLimit);
            }
        }

        ScheduleStatus::Continue
    }

    pub(crate) fn record_work(&mut self, count: u64) -> ScheduleStatus {
        self.clock.record(clock::CounterFamily::Propagation, count);
        self.record_pass_step(count)
    }

    pub(crate) fn step_detection(&mut self, count: u64) -> ScheduleStatus {
        self.clock.record(clock::CounterFamily::Detection, count);
        self.record_pass_step(count)
    }

    /// Returns cumulative weighted reduction yield recorded by presolve passes.
    #[must_use]
    pub const fn weighted_yield(&self) -> u64 {
        self.weighted_yield
    }

    pub(crate) fn record_yield(&mut self, kind: ReductionYield, count: u64) {
        self.weighted_yield = self
            .weighted_yield
            .saturating_add(kind.weight().saturating_mul(count));
        if let Some((active, _)) = self.active_pass
            && let Some(gates) = &mut self.pass_gates
        {
            gates.get_mut(active).record_yield(kind, count);
        }
    }
}

/// Presolve pass family governed by a [`YieldController`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PassKind {
    /// Iterative activity-propagation and row clean-up fixpoint.
    PrimalFixpoint,
    /// Empty-column bound fixing.
    EmptyColumns,
    /// Row GCD scaling and integer RHS tightening.
    RowGcd,
    /// Implied-integer column upgrading from equality rows.
    ImpliedIntegers,
    /// Indicator resolution, big-M coefficient tightening, and complementary binary-pair propagation.
    Indicators,
    /// Binary literal clique extraction and subsumption.
    CliqueExtract,
    /// Two-literal and VUB implication graph construction.
    ImplicationGraph,
    /// Iterative Tarjan SCC compression over implications.
    Scc,
    /// Speculative binary and small-integer probing.
    Probe,
    /// Binary coefficient tightening in one-sided rows.
    CoefficientStrengthen,
    /// Parallel constraint row merging.
    ParallelRows,
    /// Implied-free equality substitution.
    DoubletonSubstitute,
    /// Lock-based dual fixing, dominance, and parallel column merging.
    ColumnStage,
}

impl PassKind {
    pub(crate) const COUNT: usize = 13;

    /// Returns the default deterministic effort specification for this pass family.
    #[must_use]
    pub const fn default_spec(self) -> EffortSpec {
        match self {
            Self::PrimalFixpoint => EffortSpec {
                min_floor: 4_096,
                nnz_multiplier: 4,
                hard_multiplier: 12,
                min_samples: 4,
                min_yield_milli: 1,
            },
            Self::EmptyColumns => EffortSpec {
                min_floor: 4_096,
                nnz_multiplier: 1,
                hard_multiplier: 2,
                min_samples: 64,
                min_yield_milli: 1,
            },
            Self::RowGcd => EffortSpec {
                min_floor: 4_096,
                nnz_multiplier: 1,
                hard_multiplier: 2,
                min_samples: 32,
                min_yield_milli: 1,
            },
            Self::ImpliedIntegers => EffortSpec {
                min_floor: 4_096,
                nnz_multiplier: 1,
                hard_multiplier: 2,
                min_samples: 32,
                min_yield_milli: 1,
            },
            Self::Indicators => EffortSpec {
                min_floor: 4_096,
                nnz_multiplier: 1,
                hard_multiplier: 2,
                min_samples: 32,
                min_yield_milli: 2,
            },
            Self::CliqueExtract => EffortSpec {
                min_floor: 4_096,
                nnz_multiplier: 1,
                hard_multiplier: 2,
                min_samples: 32,
                min_yield_milli: 2,
            },
            Self::ImplicationGraph => EffortSpec {
                min_floor: 4_096,
                nnz_multiplier: 1,
                hard_multiplier: 2,
                min_samples: 32,
                min_yield_milli: 2,
            },
            Self::Scc => EffortSpec {
                min_floor: 2_048,
                nnz_multiplier: 1,
                hard_multiplier: 2,
                min_samples: 8,
                min_yield_milli: 2,
            },
            Self::Probe => EffortSpec {
                min_floor: 4_096,
                nnz_multiplier: 1,
                hard_multiplier: 4,
                min_samples: 16,
                min_yield_milli: 2,
            },
            Self::CoefficientStrengthen => EffortSpec {
                min_floor: 4_096,
                nnz_multiplier: 1,
                hard_multiplier: 2,
                min_samples: 16,
                min_yield_milli: 3,
            },
            Self::ParallelRows => EffortSpec {
                min_floor: 4_096,
                nnz_multiplier: 1,
                hard_multiplier: 2,
                min_samples: 32,
                min_yield_milli: 2,
            },
            Self::DoubletonSubstitute => EffortSpec {
                min_floor: 4_096,
                nnz_multiplier: 1,
                hard_multiplier: 4,
                min_samples: 32,
                min_yield_milli: 3,
            },
            Self::ColumnStage => EffortSpec {
                min_floor: 4_096,
                nnz_multiplier: 2,
                hard_multiplier: 6,
                min_samples: 256,
                min_yield_milli: 1,
            },
        }
    }
}

/// Deterministic effort parameters scaling a pass budget from problem nonzeros.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct EffortSpec {
    /// Minimum base work budget regardless of problem size.
    pub min_floor: u64,
    /// Linear multiplier on effective nonzeros for the base budget.
    pub nnz_multiplier: u64,
    /// Linear multiplier on effective nonzeros for the hard ceiling.
    pub hard_multiplier: u64,
    /// Minimum items inspected during warmup before checking yield rate.
    pub min_samples: u64,
    /// Minimum weighted yield per 1,000 work units to justify scaling past base budget.
    pub min_yield_milli: u64,
}

impl EffortSpec {
    /// Constructs an [`EffortSpec`].
    #[must_use]
    pub const fn new(
        min_floor: u64,
        nnz_multiplier: u64,
        hard_multiplier: u64,
        min_samples: u64,
        min_yield_milli: u64,
    ) -> Self {
        Self {
            min_floor,
            nnz_multiplier,
            hard_multiplier,
            min_samples,
            min_yield_milli,
        }
    }
}

impl Default for EffortSpec {
    fn default() -> Self {
        PassKind::PrimalFixpoint.default_spec()
    }
}

/// Current continuation state returned by [`YieldController::status`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateStatus {
    /// Inside minimum sample warmup window.
    Warmup,
    /// Yield rate justifies continuing up to the scaled effective budget.
    Productive,
    /// Marginal yield dropped below threshold after warmup.
    YieldExhausted,
    /// Reached hard deterministic work ceiling.
    BudgetExhausted,
}

impl GateStatus {
    /// Returns whether the pass may inspect another item.
    #[must_use]
    pub const fn allows_more(self) -> bool {
        matches!(self, Self::Warmup | Self::Productive)
    }
}

/// Weighted deterministic reduction event recorded on a [`YieldController`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReductionYield {
    /// Variable fixed to a single value.
    Fix,
    /// Variable bound tightened.
    Bound,
    /// Matrix coefficient tightened.
    Coefficient,
    /// Row removed or merged.
    RowElim,
    /// Clique or implication edge discovered.
    EdgeOrClique,
}

impl ReductionYield {
    /// Deterministic integer yield weight for this reduction category.
    #[must_use]
    pub const fn weight(self) -> u64 {
        match self {
            Self::Fix => 8,
            Self::Bound => 4,
            Self::Coefficient => 2,
            Self::RowElim => 6,
            Self::EdgeOrClique => 1,
        }
    }
}

const SATURATION_NNZ: u64 = 24_576;
const SUBLINEAR_SLOPE: u64 = 64;

fn integer_sqrt(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let mut lo = 1_u64;
    let mut hi = n.min(1_u64 << 32);
    while lo < hi {
        let mid = lo.saturating_add(hi.saturating_sub(lo).saturating_add(1) / 2);
        if mid.saturating_mul(mid) <= n {
            lo = mid;
        } else {
            hi = mid.saturating_sub(1);
        }
    }

    lo
}

fn effective_nonzeros(nonzeros: u64) -> u64 {
    let nnz = nonzeros.max(1);
    if nnz <= SATURATION_NNZ {
        return nnz;
    }
    let tail = integer_sqrt(nnz).saturating_sub(integer_sqrt(SATURATION_NNZ));

    SATURATION_NNZ.saturating_add(tail.saturating_mul(SUBLINEAR_SLOPE))
}

/// Deterministic complexity-metered budget and marginal-yield gate for a presolve pass.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct YieldController {
    pass: PassKind,
    spec: EffortSpec,
    nonzeros: u64,
    base_budget: u64,
    hard_budget: u64,
    work_spent: u64,
    items_inspected: u64,
    weighted_yield: u64,
}

impl YieldController {
    /// Creates a yield controller for `pass` sized from `nonzeros` using `pass.default_spec()`.
    #[must_use]
    pub fn new(pass: PassKind, nonzeros: u64) -> Self {
        Self::with_spec(pass, nonzeros, pass.default_spec())
    }

    /// Creates a yield controller for `pass` with an explicit [`EffortSpec`].
    #[must_use]
    pub fn with_spec(pass: PassKind, nonzeros: u64, spec: EffortSpec) -> Self {
        let nnz = nonzeros.max(1);
        let scaled = effective_nonzeros(nnz);
        let base_budget = spec
            .min_floor
            .max(scaled.saturating_mul(spec.nnz_multiplier));
        let hard_budget = base_budget.max(scaled.saturating_mul(spec.hard_multiplier));

        Self {
            pass,
            spec,
            nonzeros: nnz,
            base_budget,
            hard_budget,
            work_spent: 0,
            items_inspected: 0,
            weighted_yield: 0,
        }
    }

    /// Returns the pass kind governed by this controller.
    #[must_use]
    pub const fn pass(&self) -> PassKind {
        self.pass
    }

    /// Returns the base work budget floored by `min_floor`.
    #[must_use]
    pub const fn base_budget(&self) -> u64 {
        self.base_budget
    }

    /// Returns the maximum hard work budget `max(base_budget, scaled_nnz * hard_multiplier)`.
    #[must_use]
    pub const fn hard_budget(&self) -> u64 {
        self.hard_budget
    }

    /// Returns the deterministic remaining hard-budget headroom for single-step guards.
    #[must_use]
    pub const fn remaining_hard_budget(&self) -> u64 {
        self.hard_budget.saturating_sub(self.work_spent)
    }

    /// Returns total complexity ticks charged so far.
    #[must_use]
    pub const fn work_spent(&self) -> u64 {
        self.work_spent
    }

    /// Returns total candidate items inspected so far.
    #[must_use]
    pub const fn items_inspected(&self) -> u64 {
        self.items_inspected
    }

    /// Returns cumulative integer weighted yield observed so far.
    #[must_use]
    pub const fn weighted_yield(&self) -> u64 {
        self.weighted_yield
    }

    /// Returns the problem nonzero count recorded on creation.
    #[must_use]
    pub const fn nonzeros(&self) -> u64 {
        self.nonzeros
    }

    /// Records one inspected candidate item and charges `ticks` complexity work units.
    pub fn record_item(&mut self, ticks: u64) {
        self.items_inspected = self.items_inspected.saturating_add(1);
        self.work_spent = self.work_spent.saturating_add(ticks);
    }

    /// Charges additional `ticks` complexity work units without advancing `items_inspected`.
    pub fn charge_work(&mut self, ticks: u64) {
        self.work_spent = self.work_spent.saturating_add(ticks);
    }

    /// Records `count` reductions of kind `kind` into `weighted_yield`.
    pub fn record_yield(&mut self, kind: ReductionYield, count: u64) {
        let delta = count.saturating_mul(kind.weight());
        self.weighted_yield = self.weighted_yield.saturating_add(delta);
    }

    /// Evaluates whether the pass is still in warmup, productive, yield-exhausted, or at hard budget.
    #[must_use]
    pub fn status(&self) -> GateStatus {
        if self.work_spent >= self.hard_budget {
            return GateStatus::BudgetExhausted;
        }
        if self.items_inspected < self.spec.min_samples || self.work_spent < self.base_budget {
            return GateStatus::Warmup;
        }
        let effective = self.effective_budget_u128();
        if effective == 0 || u128::from(self.work_spent) >= effective {
            GateStatus::YieldExhausted
        } else {
            GateStatus::Productive
        }
    }

    /// Returns the current effective budget in ticks.
    #[must_use]
    pub fn effective_budget(&self) -> u64 {
        u64::try_from(self.effective_budget_u128()).unwrap_or(self.hard_budget)
    }

    fn effective_budget_u128(&self) -> u128 {
        if self.weighted_yield == 0 {
            return 0;
        }
        let denom = self.work_spent.max(1);
        let rate_milli = u128::from(self.weighted_yield).saturating_mul(1_000) / u128::from(denom);
        let min_milli = u128::from(self.spec.min_yield_milli);
        if rate_milli < min_milli {
            return 0;
        }

        u128::from(self.base_budget)
            .saturating_mul(rate_milli)
            .checked_div(min_milli)
            .unwrap_or(u128::from(self.hard_budget))
            .clamp(u128::from(self.base_budget), u128::from(self.hard_budget))
    }
}
