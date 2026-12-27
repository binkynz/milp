//! Uniform cutting-plane separator trait, cut sink abstraction, and shared pass budget.
//!
//! Binds all nine canonical separator families behind [`CutSeparator`], routes emitted
//! inequalities through [`CutSink`], and tracks monotonically decrementing
//! `(remaining_cuts, remaining_nnz, work_cap)` limits via [`CutPassBudget`].

use std::collections::BTreeSet;
use std::fmt;

use milp_core::space::validity;
use milp_core::{clock, row_origin};
use milp_model::ablation;
use milp_model::kernel::{cut, cut_proof as cp};
use milp_model::policy;

use crate::control::round;
use crate::env as separate;
use crate::pool;

mod builtins;

pub use self::builtins::{
    CglpSeparator, CliqueSeparator, FlowSeparator, GomorySeparator, ImpliedSeparator,
    KnapsackSeparator, MirSeparator, StrongCgSeparator, ZeroHalfSeparator, builtin_separators,
};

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
    /// certification mode), or `Err(CutError)` on a hard invariant violation, such as a cut
    /// claiming to hold beyond the separation scope.
    fn push_cut(&mut self, candidate: cut::Cut) -> Result<bool, CutError>;

    /// Returns the number of cuts accepted by this sink so far.
    fn accepted_count(&self) -> usize;

    /// Returns the total nonzeros across cuts accepted by this sink so far.
    fn accepted_nnz(&self) -> usize;
}

fn check_candidate(candidate: &cut::Cut, scope: validity::Validity) -> Result<usize, CutError> {
    let nnz = candidate.support();
    if nnz == 0 {
        return Err(CutError::InvalidCut("empty cut support"));
    }
    if !scope.covers(candidate.validity()) {
        return Err(CutError::SinkRejected("cut is wider than its scope"));
    }

    Ok(nnz)
}

/// Collecting [`CutSink`] that buffers accepted candidates for cross-family pool selection.
#[derive(Clone, Debug)]
pub struct CandidateSink {
    cuts: Vec<cut::Cut>,
    accepted_nnz: usize,
    certified: policy::CertifiedMode,
    scope: validity::Validity,
    limits: Option<(usize, usize)>,
}

impl CandidateSink {
    /// Creates an empty [`CandidateSink`] honoring `certified` proof filtering and rejecting cuts
    /// not covered by `scope`.
    #[must_use]
    pub const fn new(certified: policy::CertifiedMode, scope: validity::Validity) -> Self {
        Self {
            cuts: Vec::new(),
            accepted_nnz: 0,
            certified,
            scope,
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
        let nnz = check_candidate(&candidate, self.scope)?;
        if matches!(self.certified, policy::CertifiedMode::Vipr)
            && matches!(
                candidate.proof().evidence,
                cp::ProofEvidence::Relaxed(_)
                    | cp::ProofEvidence::Lazy
                    | cp::ProofEvidence::Uncertified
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
    pool_refs: Vec<row_origin::StampedPoolRef>,
    protected: BTreeSet<row_origin::RowRef>,
    scope: validity::Validity,
}

impl<'a> PoolCutSink<'a> {
    pub(super) fn new(
        cut_pool: &'a mut pool::CutPool,
        budget: &'a mut CutPassBudget,
        capacity: usize,
        scope: validity::Validity,
        protected: BTreeSet<row_origin::RowRef>,
    ) -> Self {
        Self {
            cut_pool,
            budget,
            accepted: Vec::with_capacity(capacity),
            pool_refs: Vec::with_capacity(capacity),
            protected,
            scope,
        }
    }

    pub(super) fn finish(
        self,
    ) -> (
        Vec<cut::Cut>,
        Vec<row_origin::StampedPoolRef>,
        BTreeSet<row_origin::RowRef>,
    ) {
        (self.accepted, self.pool_refs, self.protected)
    }
}

impl CutSink for PoolCutSink<'_> {
    fn push_cut(&mut self, candidate: cut::Cut) -> Result<bool, CutError> {
        let nnz = check_candidate(&candidate, self.scope)?;
        if !self.budget.can_accept_cut(nnz) {
            return Ok(false);
        }
        let Some(sref) = self
            .cut_pool
            .insert_protecting(candidate.clone(), &self.protected)
        else {
            return Ok(false);
        };
        self.budget.consume_cut(nnz);
        self.protected.insert(sref.row_ref);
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
    pub bases: separate::BaseSlices<'a>,
    /// Optional live LP session and row mapping (used by [`ablation::CutFamily::Gomory`]).
    pub tableau: Option<&'a mut round::TableauInput<'s, 'm>>,
}

impl<'a, 'env, 's, 'm> SeparatorView<'a, 'env, 's, 'm> {
    /// Builds a [`SeparatorView`] without an attached simplex tableau.
    #[must_use]
    pub const fn new(
        env: &'a separate::SeparationEnv<'env>,
        bases: separate::BaseSlices<'a>,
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

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use milp_core::problem::{column, objective};
    use milp_core::space::{node, validity};
    use milp_model::kernel::{cut, cut_proof as cp};
    use milp_model::policy;

    use super::CutSink;
    use crate::pool;

    fn sample_scope() -> validity::Validity {
        validity::Validity::below(node::NodeId::new(0, 0))
    }

    fn sample_cut(col_indices: &[u32], upper: i64) -> cut::Cut {
        let terms: Vec<_> = col_indices
            .iter()
            .map(|&idx| (column::Id::new(idx), 1_i64))
            .collect();
        let proof = cp::CutProof::combined(
            validity::ValidityGuard::from_authorized(sample_scope(), false),
            cp::CombinedProof::new(Vec::new(), Vec::new(), 1, cp::RoundMode::Exact),
        );
        cut::Cut::new(cut::SeparatorSlot::Knapsack, terms, upper, proof).expect("cut")
    }

    #[test]
    fn candidate_sink_enforces_cut_and_nnz_limits() {
        let mut sink =
            super::CandidateSink::new(policy::CertifiedMode::Off, sample_scope()).with_limits(2, 3);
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
        let mut budget = super::CutPassBudget::new(1, 2, 100);

        {
            let mut sink = super::PoolCutSink::new(
                &mut cut_pool,
                &mut budget,
                4,
                sample_scope(),
                BTreeSet::new(),
            );
            // Oversized cut must be rejected without entering the pool.
            assert_eq!(sink.push_cut(sample_cut(&[0, 1, 2], 1)), Ok(false));
            assert_eq!(sink.accepted_count(), 0);
        }
        assert_eq!(budget.consumed_cuts(), 0);
        assert_eq!(budget.consumed_nnz(), 0);
        assert_eq!(cut_pool.len(), 0);

        {
            let mut sink = super::PoolCutSink::new(
                &mut cut_pool,
                &mut budget,
                4,
                sample_scope(),
                BTreeSet::new(),
            );
            // Cut fitting within budget is accepted and charged.
            assert_eq!(sink.push_cut(sample_cut(&[0, 1], 1)), Ok(true));
            assert_eq!(sink.accepted_count(), 1);
            assert_eq!(sink.accepted_nnz(), 2);
        }
        assert_eq!(budget.consumed_cuts(), 1);
        assert_eq!(budget.consumed_nnz(), 2);
        assert_eq!(cut_pool.len(), 1);

        {
            let mut sink = super::PoolCutSink::new(
                &mut cut_pool,
                &mut budget,
                4,
                sample_scope(),
                BTreeSet::new(),
            );
            // Subsequent cut exceeds remaining cut count and must not enter the pool.
            assert_eq!(sink.push_cut(sample_cut(&[2], 1)), Ok(false));
            assert_eq!(sink.accepted_count(), 0);
        }
        assert_eq!(cut_pool.len(), 1);
    }

    #[test]
    fn sinks_reject_cuts_wider_than_their_scope() {
        let sibling = validity::Validity::below(node::NodeId::new(0, 1));
        let level =
            objective::View::new(objective::LevelId::new(0), objective::Position::Last).at_cutoff();
        let global = validity::ValidityGuard::global().validity();
        let widened = Err(super::CutError::SinkRejected("cut is wider than its scope"));

        for scope in [sibling, level, sample_scope().join(level).expect("scope")] {
            let mut sink = super::CandidateSink::new(policy::CertifiedMode::Off, scope);
            assert_eq!(sink.push_cut(sample_cut(&[0, 1], 1)), widened);
            assert_eq!(sink.accepted_count(), 0);

            let mut cut_pool = pool::CutPool::with_capacity(8);
            let mut budget = super::CutPassBudget::new(4, 8, 100);
            let mut sink =
                super::PoolCutSink::new(&mut cut_pool, &mut budget, 4, scope, BTreeSet::new());
            assert_eq!(sink.push_cut(sample_cut(&[0, 1], 1)), widened);
            assert_eq!(cut_pool.len(), 0);
        }
        let mut sink = super::CandidateSink::new(policy::CertifiedMode::Off, global);
        assert_eq!(sink.push_cut(sample_cut(&[0, 1], 1)), Ok(true));
    }
}
