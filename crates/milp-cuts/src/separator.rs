//! Uniform cutting-plane separator trait, cut sink abstraction, and shared pass budget.
//!
//! Binds all nine canonical separator families behind [`CutSeparator`], routes emitted
//! inequalities through [`CutSink`], and tracks monotonically decrementing
//! `(remaining_cuts, remaining_nnz, work_cap)` limits via [`CutPassBudget`].

use std::collections::BTreeSet;
use std::fmt;

use milp_core::{clock, row_origin};
use milp_model::ablation;
use milp_model::kernel::{cut, cut_proof as cp, enum_table};
use milp_model::policy;

use crate::control::round;
use crate::env as separate;
use crate::families::cglp;
use crate::families::clique;
use crate::families::flow;
use crate::families::gomory;
use crate::families::implied;
use crate::families::knapsack;
use crate::families::mir;
use crate::families::strong_cg;
use crate::families::zerohalf;
use crate::pool;

/// Pipeline phase classifying when a cutting-plane separator executes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CutPhase {
    /// Simplex tableau row separator requiring a live LP session and row mapping.
    Tableau,
    /// Structural single-row and combinatorial inequality separator.
    Structural,
    /// Multi-row aggregation and parity separator that may consume rank-1 active cuts.
    Aggregation,
    /// Disjunctive lift-and-project separator solving localized CGLP subproblems.
    Disjunctive,
}

/// Error returned by a [`CutSeparator`] execution or [`CutSink`] submission.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CutError {
    /// A separator family lookup or index invariant failed.
    UnknownFamily {
        /// Canonical index that failed lookup.
        index: usize,
    },
    /// Emitted cut violated structural or proof validity requirements.
    InvalidCut(&'static str),
    /// Sink rejected a cut due to a hard invariant violation.
    SinkRejected(&'static str),
}

impl fmt::Display for CutError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownFamily { index } => {
                write!(formatter, "cut separator index out of range: {index}")
            }
            Self::InvalidCut(msg) => write!(formatter, "invalid cut: {msg}"),
            Self::SinkRejected(msg) => write!(formatter, "cut sink rejected cut: {msg}"),
        }
    }
}

impl std::error::Error for CutError {}

/// Maps a canonical [`cut::SeparatorSlot`] to [`ablation::CutFamily`].
#[must_use]
pub const fn slot_to_family(slot: cut::SeparatorSlot) -> ablation::CutFamily {
    match slot {
        cut::SeparatorSlot::Knapsack => ablation::CutFamily::Knapsack,
        cut::SeparatorSlot::Mir => ablation::CutFamily::Mir,
        cut::SeparatorSlot::Clique => ablation::CutFamily::Clique,
        cut::SeparatorSlot::ZeroHalf => ablation::CutFamily::ZeroHalf,
        cut::SeparatorSlot::Flow => ablation::CutFamily::Flow,
        cut::SeparatorSlot::StrongCg => ablation::CutFamily::StrongCg,
        cut::SeparatorSlot::Gomory => ablation::CutFamily::Gomory,
        cut::SeparatorSlot::Implied => ablation::CutFamily::Implied,
        cut::SeparatorSlot::Cglp => ablation::CutFamily::Cglp,
    }
}

/// Maps an [`ablation::CutFamily`] to the canonical [`cut::SeparatorSlot`].
#[must_use]
pub const fn family_to_slot(family: ablation::CutFamily) -> cut::SeparatorSlot {
    match family {
        ablation::CutFamily::Knapsack => cut::SeparatorSlot::Knapsack,
        ablation::CutFamily::Mir => cut::SeparatorSlot::Mir,
        ablation::CutFamily::Clique => cut::SeparatorSlot::Clique,
        ablation::CutFamily::ZeroHalf => cut::SeparatorSlot::ZeroHalf,
        ablation::CutFamily::Flow => cut::SeparatorSlot::Flow,
        ablation::CutFamily::StrongCg => cut::SeparatorSlot::StrongCg,
        ablation::CutFamily::Gomory => cut::SeparatorSlot::Gomory,
        ablation::CutFamily::Implied => cut::SeparatorSlot::Implied,
        ablation::CutFamily::Cglp => cut::SeparatorSlot::Cglp,
    }
}

/// Shared monotonically decrementing `(remaining_cuts, remaining_nnz, work_cap)` pass budget.
///
/// Every deduction saturates at zero and never increases remaining capacity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CutPassBudget {
    remaining_cuts: usize,
    remaining_nnz: usize,
    work_cap: u64,
    consumed_cuts: usize,
    consumed_nnz: usize,
    consumed_work: u64,
}

impl CutPassBudget {
    /// Creates a new [`CutPassBudget`] with initial cut, nonzero, and work sub-tick limits.
    #[must_use]
    pub const fn new(remaining_cuts: usize, remaining_nnz: usize, work_cap: u64) -> Self {
        Self {
            remaining_cuts,
            remaining_nnz,
            work_cap,
            consumed_cuts: 0,
            consumed_nnz: 0,
            consumed_work: 0,
        }
    }

    /// Remaining cut slots available in this pass.
    #[must_use]
    pub const fn remaining_cuts(&self) -> usize {
        self.remaining_cuts
    }

    /// Remaining matrix nonzeros available in this pass.
    #[must_use]
    pub const fn remaining_nnz(&self) -> usize {
        self.remaining_nnz
    }

    /// Remaining deterministic work sub-ticks allotted to this pass.
    #[must_use]
    pub const fn work_cap(&self) -> u64 {
        self.work_cap
    }

    /// Total cuts consumed through this budget so far.
    #[must_use]
    pub const fn consumed_cuts(&self) -> usize {
        self.consumed_cuts
    }

    /// Total matrix nonzeros consumed through this budget so far.
    #[must_use]
    pub const fn consumed_nnz(&self) -> usize {
        self.consumed_nnz
    }

    /// Total deterministic work sub-ticks consumed through this budget so far.
    #[must_use]
    pub const fn consumed_work(&self) -> u64 {
        self.consumed_work
    }

    /// Returns `true` when cut slots or deterministic work allowance reached zero.
    #[must_use]
    pub const fn exhausted(&self) -> bool {
        self.remaining_cuts == 0 || self.work_cap == 0
    }

    /// Returns `true` when one cut with `nnz` nonzeros fits within remaining cut and nonzero caps.
    #[must_use]
    pub const fn can_accept_cut(&self, nnz: usize) -> bool {
        self.remaining_cuts > 0 && nnz <= self.remaining_nnz
    }

    /// Deducts one cut with `nnz` nonzeros monotonically (saturating at zero).
    pub fn consume_cut(&mut self, nnz: usize) {
        self.consume_cuts(1, nnz);
    }

    /// Deducts `cuts` entries totaling `nnz` nonzeros monotonically (saturating at zero).
    pub fn consume_cuts(&mut self, cuts: usize, nnz: usize) {
        self.remaining_cuts = self.remaining_cuts.saturating_sub(cuts);
        self.remaining_nnz = self.remaining_nnz.saturating_sub(nnz);
        self.consumed_cuts = self.consumed_cuts.saturating_add(cuts);
        self.consumed_nnz = self.consumed_nnz.saturating_add(nnz);
    }

    /// Deducts `work_sub_ticks` monotonically from `work_cap` (saturating at zero).
    pub fn consume_work(&mut self, work_sub_ticks: u64) {
        self.work_cap = self.work_cap.saturating_sub(work_sub_ticks);
        self.consumed_work = self.consumed_work.saturating_add(work_sub_ticks);
    }

    /// Returns a child budget sharing cut/nonzero limits with `work_cap` clamped to this budget.
    #[must_use]
    pub const fn with_work_cap(self, work_cap: u64) -> Self {
        let cap = if work_cap < self.work_cap {
            work_cap
        } else {
            self.work_cap
        };
        Self::new(self.remaining_cuts, self.remaining_nnz, cap)
    }
}

/// Sink receiving exact cutting planes emitted by a [`CutSeparator`].
pub trait CutSink {
    /// Submits a candidate valid inequality together with its exact proof metadata.
    ///
    /// Returns `Ok(true)` when accepted, `Ok(false)` when filtered (for example under strict
    /// certification mode), or `Err(CutError)` on a hard invariant violation.
    fn push_cut(&mut self, candidate: cut::Cut) -> Result<bool, CutError>;

    /// Returns the number of cuts accepted by this sink so far.
    fn accepted_count(&self) -> usize;

    /// Returns the total nonzeros across cuts accepted by this sink so far.
    fn accepted_nnz(&self) -> usize;
}

/// Collecting [`CutSink`] that buffers accepted candidates for cross-family pool selection.
#[derive(Clone, Debug)]
pub struct CandidateSink {
    cuts: Vec<cut::Cut>,
    accepted_nnz: usize,
    certified: policy::CertifiedMode,
    limits: Option<(usize, usize)>,
}

impl CandidateSink {
    /// Creates an empty [`CandidateSink`] honoring `certified` proof filtering.
    #[must_use]
    pub const fn new(certified: policy::CertifiedMode) -> Self {
        Self {
            cuts: Vec::new(),
            accepted_nnz: 0,
            certified,
            limits: None,
        }
    }

    /// Attaches hard `(max_cuts, max_nnz)` acceptance limits enforced by [`CutSink::push_cut`].
    #[must_use]
    pub const fn with_limits(mut self, max_cuts: usize, max_nnz: usize) -> Self {
        self.limits = Some((max_cuts, max_nnz));
        self
    }

    /// Consumes the sink and returns all accepted candidate cuts.
    #[must_use]
    pub fn into_cuts(self) -> Vec<cut::Cut> {
        self.cuts
    }

    /// Borrows the accepted candidate cuts collected so far.
    #[must_use]
    pub fn cuts(&self) -> &[cut::Cut] {
        &self.cuts
    }

    /// Drains accepted candidates from this sink and resets its counters.
    pub fn drain_cuts(&mut self) -> Vec<cut::Cut> {
        self.accepted_nnz = 0;
        std::mem::take(&mut self.cuts)
    }
}

impl CutSink for CandidateSink {
    fn push_cut(&mut self, candidate: cut::Cut) -> Result<bool, CutError> {
        let nnz = candidate.support();
        if nnz == 0 {
            return Err(CutError::InvalidCut("empty cut support"));
        }
        if matches!(self.certified, policy::CertifiedMode::Vipr)
            && matches!(
                candidate.proof().evidence,
                cp::ProofEvidence::Relaxed(_) | cp::ProofEvidence::Uncertified
            )
        {
            return Ok(false);
        }
        if let Some((max_cuts, max_nnz)) = self.limits
            && (self.cuts.len() >= max_cuts || self.accepted_nnz.saturating_add(nnz) > max_nnz)
        {
            return Ok(false);
        }
        self.accepted_nnz = self.accepted_nnz.saturating_add(nnz);
        self.cuts.push(candidate);
        Ok(true)
    }

    fn accepted_count(&self) -> usize {
        self.cuts.len()
    }

    fn accepted_nnz(&self) -> usize {
        self.accepted_nnz
    }
}

/// Pool-committing [`CutSink`] backed by [`pool::CutPool`] and a shared [`CutPassBudget`].
pub(super) struct PoolCutSink<'a> {
    cut_pool: &'a mut pool::CutPool,
    budget: &'a mut CutPassBudget,
    accepted: Vec<cut::Cut>,
    pool_refs: Vec<pool::StampedRowRef>,
    accepted_rrefs: BTreeSet<row_origin::RowRef>,
}

impl<'a> PoolCutSink<'a> {
    pub(super) fn new(
        cut_pool: &'a mut pool::CutPool,
        budget: &'a mut CutPassBudget,
        capacity: usize,
    ) -> Self {
        Self {
            cut_pool,
            budget,
            accepted: Vec::with_capacity(capacity),
            pool_refs: Vec::with_capacity(capacity),
            accepted_rrefs: BTreeSet::new(),
        }
    }

    pub(super) fn finish(
        self,
    ) -> (
        Vec<cut::Cut>,
        Vec<pool::StampedRowRef>,
        BTreeSet<row_origin::RowRef>,
    ) {
        (self.accepted, self.pool_refs, self.accepted_rrefs)
    }
}

impl CutSink for PoolCutSink<'_> {
    fn push_cut(&mut self, candidate: cut::Cut) -> Result<bool, CutError> {
        let nnz = candidate.support();
        if nnz == 0 {
            return Err(CutError::InvalidCut("empty cut support"));
        }
        if !self.budget.can_accept_cut(nnz) {
            return Ok(false);
        }
        let Some(sref) = self.cut_pool.insert(candidate.clone()) else {
            return Ok(false);
        };
        self.budget.consume_cut(nnz);
        self.accepted_rrefs.insert(sref.row_ref);
        self.pool_refs.push(sref);
        self.accepted.push(candidate);
        Ok(true)
    }

    fn accepted_count(&self) -> usize {
        self.accepted.len()
    }

    fn accepted_nnz(&self) -> usize {
        self.accepted.iter().map(cut::Cut::support).sum()
    }
}

/// Read-only separation inputs plus optional live LP tableau handle for a [`CutSeparator`].
pub struct SeparatorView<'a, 'env, 's, 'm> {
    /// Shared read-only model, relaxation, scope, and pass-control environment.
    pub env: &'a separate::SeparationEnv<'env>,
    /// Pre-collected canonical base inequalities routed to this separator family.
    pub bases: &'a [separate::BaseInequality],
    /// Optional live LP session and row mapping (used by [`ablation::CutFamily::Gomory`]).
    pub tableau: Option<&'a mut round::TableauInput<'s, 'm>>,
}

impl<'a, 'env, 's, 'm> SeparatorView<'a, 'env, 's, 'm> {
    /// Builds a [`SeparatorView`] without an attached simplex tableau.
    #[must_use]
    pub const fn new(
        env: &'a separate::SeparationEnv<'env>,
        bases: &'a [separate::BaseInequality],
    ) -> Self {
        Self {
            env,
            bases,
            tableau: None,
        }
    }

    /// Attaches an optional live LP session and row mapping for tableau separation.
    #[must_use]
    pub const fn with_tableau(
        mut self,
        tableau: Option<&'a mut round::TableauInput<'s, 'm>>,
    ) -> Self {
        self.tableau = tableau;
        self
    }
}

/// Summary returned by a single [`CutSeparator::separate`] execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SeparatorOutcome {
    /// Number of cuts emitted and accepted by the [`CutSink`].
    pub emitted_cuts: usize,
    /// Total nonzeros across accepted cuts emitted to the [`CutSink`].
    pub emitted_nnz: usize,
    /// Raw deterministic cut work units reported by the family separator.
    pub raw_work: u64,
    /// Deterministic sub-ticks charged onto [`clock::DetClock`] for this pass.
    pub work_sub_ticks: u64,
    /// Completion or cancellation status.
    pub status: separate::SeparationStatus,
}

/// Uniform cutting-plane separator interface for all nine canonical families.
pub trait CutSeparator {
    /// Canonical ablation and telemetry family identifier.
    fn family(&self) -> ablation::CutFamily;

    /// Pipeline execution phase for this separator.
    fn phase(&self) -> CutPhase;

    /// Runs one deterministic separation pass within `budget`, emitting valid cuts to `sink`
    /// and charging all algorithmic work onto `clock`.
    fn separate(
        &self,
        view: &mut SeparatorView<'_, '_, '_, '_>,
        budget: &mut CutPassBudget,
        sink: &mut dyn CutSink,
        clock: &mut clock::DetClock,
    ) -> Result<SeparatorOutcome, CutError>;
}

fn dispatch_separator(
    budget: &mut CutPassBudget,
    sink: &mut dyn CutSink,
    clock: &mut clock::DetClock,
    run_fn: impl FnOnce() -> separate::SeparationResult,
) -> Result<SeparatorOutcome, CutError> {
    if budget.exhausted() {
        return Ok(SeparatorOutcome {
            emitted_cuts: 0,
            emitted_nnz: 0,
            raw_work: 0,
            work_sub_ticks: 0,
            status: separate::SeparationStatus::Completed,
        });
    }
    let frame_cap = budget.work_cap();
    let mut fam_frame = clock.push_frame_sub_ticks(frame_cap);
    let res = run_fn();
    let f_clk = fam_frame.clock_mut();
    let raw_work = res.work;
    f_clk.record(clock::CounterFamily::Cut, raw_work);
    let work_sub_ticks = f_clk
        .weights()
        .charge_for(clock::CounterFamily::Cut, raw_work);
    let _ = fam_frame.finish();
    budget.consume_work(work_sub_ticks);

    let mut emitted_cuts = 0_usize;
    let mut emitted_nnz = 0_usize;
    for candidate in res.cuts {
        let nnz = candidate.support();
        if nnz == 0 {
            return Err(CutError::InvalidCut("separator emitted empty cut"));
        }
        if !budget.can_accept_cut(nnz) {
            continue;
        }
        if sink.push_cut(candidate)? {
            budget.consume_cut(nnz);
            emitted_cuts = emitted_cuts.saturating_add(1);
            emitted_nnz = emitted_nnz.saturating_add(nnz);
        }
    }

    Ok(SeparatorOutcome {
        emitted_cuts,
        emitted_nnz,
        raw_work,
        work_sub_ticks,
        status: res.status,
    })
}

macro_rules! define_base_separator {
    ($name:ident, $doc:literal, $family:expr, $phase:expr, $func:path) => {
        #[doc = $doc]
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
        pub struct $name;

        impl CutSeparator for $name {
            fn family(&self) -> ablation::CutFamily {
                $family
            }

            fn phase(&self) -> CutPhase {
                $phase
            }

            fn separate(
                &self,
                view: &mut SeparatorView<'_, '_, '_, '_>,
                budget: &mut CutPassBudget,
                sink: &mut dyn CutSink,
                clock: &mut clock::DetClock,
            ) -> Result<SeparatorOutcome, CutError> {
                let env = view.env;
                let bases = view.bases;
                dispatch_separator(budget, sink, clock, || $func(env, bases))
            }
        }
    };
}

define_base_separator!(
    KnapsackSeparator,
    "Lifted 0-1 knapsack cover [`CutSeparator`].",
    ablation::CutFamily::Knapsack,
    CutPhase::Structural,
    knapsack::separate
);
define_base_separator!(
    MirSeparator,
    "Complemented mixed-integer rounding [`CutSeparator`].",
    ablation::CutFamily::Mir,
    CutPhase::Aggregation,
    mir::separate
);
define_base_separator!(
    CliqueSeparator,
    "Violated binary clique [`CutSeparator`].",
    ablation::CutFamily::Clique,
    CutPhase::Structural,
    clique::separate
);
define_base_separator!(
    ZeroHalfSeparator,
    "Mod-2 `{0, 1/2}` Chvatal-Gomory [`CutSeparator`].",
    ablation::CutFamily::ZeroHalf,
    CutPhase::Aggregation,
    zerohalf::separate
);
define_base_separator!(
    FlowSeparator,
    "Lifted generalized flow cover [`CutSeparator`].",
    ablation::CutFamily::Flow,
    CutPhase::Structural,
    flow::separate
);
define_base_separator!(
    StrongCgSeparator,
    "Strong Chvatal-Gomory rank-1 [`CutSeparator`].",
    ablation::CutFamily::StrongCg,
    CutPhase::Aggregation,
    strong_cg::separate
);
define_base_separator!(
    ImpliedSeparator,
    "Implication and GUB-implied variable-bound [`CutSeparator`].",
    ablation::CutFamily::Implied,
    CutPhase::Structural,
    implied::separate
);
define_base_separator!(
    CglpSeparator,
    "Localized lift-and-project disjunctive CGLP [`CutSeparator`].",
    ablation::CutFamily::Cglp,
    CutPhase::Disjunctive,
    cglp::separate
);

/// Gomory mixed-integer tableau [`CutSeparator`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GomorySeparator;

impl CutSeparator for GomorySeparator {
    fn family(&self) -> ablation::CutFamily {
        ablation::CutFamily::Gomory
    }

    fn phase(&self) -> CutPhase {
        CutPhase::Tableau
    }

    fn separate(
        &self,
        view: &mut SeparatorView<'_, '_, '_, '_>,
        budget: &mut CutPassBudget,
        sink: &mut dyn CutSink,
        clock: &mut clock::DetClock,
    ) -> Result<SeparatorOutcome, CutError> {
        let env = view.env;
        let tableau = view.tableau.as_mut();
        dispatch_separator(budget, sink, clock, || {
            if let Some(tab) = tableau {
                gomory::separate_session(tab.session, tab.mapping, env)
            } else {
                separate::SeparationResult::completed(Vec::new(), 0)
            }
        })
    }
}

static KNAPSACK_SEP: KnapsackSeparator = KnapsackSeparator;
static MIR_SEP: MirSeparator = MirSeparator;
static CLIQUE_SEP: CliqueSeparator = CliqueSeparator;
static ZEROHALF_SEP: ZeroHalfSeparator = ZeroHalfSeparator;
static FLOW_SEP: FlowSeparator = FlowSeparator;
static STRONG_CG_SEP: StrongCgSeparator = StrongCgSeparator;
static GOMORY_SEP: GomorySeparator = GomorySeparator;
static IMPLIED_SEP: ImpliedSeparator = ImpliedSeparator;
static CGLP_SEP: CglpSeparator = CglpSeparator;

/// Returns the dense [`enum_table::EnumTable`] mapping every [`ablation::CutFamily`] to its
/// canonical [`CutSeparator`] implementation in index order.
#[must_use]
pub const fn builtin_separators() -> enum_table::EnumTable<
    ablation::CutFamily,
    &'static dyn CutSeparator,
    { ablation::CutFamily::COUNT },
> {
    enum_table::EnumTable::new([
        &KNAPSACK_SEP,
        &MIR_SEP,
        &CLIQUE_SEP,
        &ZEROHALF_SEP,
        &FLOW_SEP,
        &STRONG_CG_SEP,
        &GOMORY_SEP,
        &IMPLIED_SEP,
        &CGLP_SEP,
    ])
}

#[cfg(test)]
mod tests {
    use milp_core::problem::column;
    use milp_core::space::{node, validity};
    use milp_model::kernel::{cut, cut_proof as cp};
    use milp_model::policy;

    use super::{CandidateSink, CutPassBudget, CutSink, PoolCutSink};
    use crate::pool;

    fn sample_cut(col_indices: &[u32], upper: i64) -> cut::Cut {
        let terms: Vec<_> = col_indices
            .iter()
            .map(|&idx| (column::Id::new(idx), 1_i64))
            .collect();
        let proof = cp::CutProof::combined(
            validity::Validity::below(node::NodeId::new(0, 0)),
            cp::CombinedProof::new(Vec::new(), Vec::new(), 1, cp::RoundMode::Exact),
        );
        cut::Cut::new(cut::SeparatorSlot::Knapsack, terms, upper, proof).expect("cut")
    }

    #[test]
    fn candidate_sink_enforces_cut_and_nnz_limits() {
        let mut sink = CandidateSink::new(policy::CertifiedMode::Off).with_limits(2, 3);
        assert_eq!(sink.push_cut(sample_cut(&[0, 1], 1)), Ok(true));
        assert_eq!(sink.accepted_count(), 1);
        assert_eq!(sink.accepted_nnz(), 2);

        // Exceeds NNZ cap (2 + 2 > 3).
        assert_eq!(sink.push_cut(sample_cut(&[2, 3], 1)), Ok(false));
        assert_eq!(sink.accepted_count(), 1);
        assert_eq!(sink.accepted_nnz(), 2);

        // Fits within both caps (2 + 1 == 3).
        assert_eq!(sink.push_cut(sample_cut(&[4], 1)), Ok(true));
        assert_eq!(sink.accepted_count(), 2);
        assert_eq!(sink.accepted_nnz(), 3);

        // Exceeds cut count cap.
        assert_eq!(sink.push_cut(sample_cut(&[5], 1)), Ok(false));
        assert_eq!(sink.accepted_count(), 2);
    }

    #[test]
    fn pool_cut_sink_checks_budget_before_inserting_into_pool() {
        let mut cut_pool = pool::CutPool::with_capacity(8);
        let mut budget = CutPassBudget::new(1, 2, 100);

        {
            let mut sink = PoolCutSink::new(&mut cut_pool, &mut budget, 4);
            // Oversized cut must be rejected without entering the pool.
            assert_eq!(sink.push_cut(sample_cut(&[0, 1, 2], 1)), Ok(false));
            assert_eq!(sink.accepted_count(), 0);
        }
        assert_eq!(budget.consumed_cuts(), 0);
        assert_eq!(budget.consumed_nnz(), 0);
        assert_eq!(cut_pool.len(), 0);

        {
            let mut sink = PoolCutSink::new(&mut cut_pool, &mut budget, 4);
            // Cut fitting within budget is accepted and charged.
            assert_eq!(sink.push_cut(sample_cut(&[0, 1], 1)), Ok(true));
            assert_eq!(sink.accepted_count(), 1);
            assert_eq!(sink.accepted_nnz(), 2);
        }
        assert_eq!(budget.consumed_cuts(), 1);
        assert_eq!(budget.consumed_nnz(), 2);
        assert_eq!(cut_pool.len(), 1);

        {
            let mut sink = PoolCutSink::new(&mut cut_pool, &mut budget, 4);
            // Subsequent cut exceeds remaining cut count and must not enter the pool.
            assert_eq!(sink.push_cut(sample_cut(&[2], 1)), Ok(false));
            assert_eq!(sink.accepted_count(), 0);
        }
        assert_eq!(cut_pool.len(), 1);
    }
}
