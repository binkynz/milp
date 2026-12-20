//! Compact simplex basis snapshots, crossover snapshots, and settled auxiliary
//! LP result carriers used for race-free basis synchronization.

use std::collections::BTreeMap;
use std::sync::Arc;

use thiserror::Error;

use milp_core::{domain, problem, row_origin};
use milp_exact::value;
use milp_simplex::bound;
use milp_simplex::model as simplex_model;
use milp_simplex::session::{
    self as simplex_session, crossover as simplex_crossover, snapshot as simplex_snapshot,
};

use crate::lp_bridge::direct;
use crate::policy;

/// Errors raised when capturing or restoring simplex basis state.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum BridgeBasisError {
    /// Underlying simplex session rejected the basis snapshot or crossover state.
    #[error("failed to apply basis snapshot onto simplex session: {error}")]
    RestoreFailed {
        /// Underlying basis validation error.
        #[from]
        error: simplex_snapshot::Error,
    },
}

/// Simplex partition status of a MIP column or constraint logical variable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BasisStatus {
    /// Column or logical variable belongs to the active simplex basis.
    Basic,
    /// Nonbasic variable resting at its lower bound.
    Lower,
    /// Nonbasic variable resting at its upper bound.
    Upper,
}

impl BasisStatus {
    /// Returns `true` when this status indicates membership in the active basis.
    #[must_use]
    pub const fn is_basic(self) -> bool {
        matches!(self, Self::Basic)
    }

    pub(crate) const fn from_simplex(status: simplex_snapshot::Status) -> Self {
        match status {
            simplex_snapshot::Status::Basic => Self::Basic,
            simplex_snapshot::Status::Lower => Self::Lower,
            simplex_snapshot::Status::Upper => Self::Upper,
        }
    }
}

/// Opaque handle identifying a dynamic row appended to an [`crate::lp_bridge::session::LpSession`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DynamicRowId(simplex_model::row::Id);

impl DynamicRowId {
    /// Returns the raw zero-based simplex row slot index for deterministic ordering.
    #[must_use]
    pub fn raw_slot(self) -> u32 {
        self.0.get()
    }

    pub(crate) const fn from_simplex(id: simplex_model::row::Id) -> Self {
        Self(id)
    }

    pub(crate) const fn into_simplex(self) -> simplex_model::row::Id {
        self.0
    }
}

/// Controls whether basis capture clones pricing edge weights (`Include`) or stores only
/// compact partition statuses (`Omit`) to avoid weight-vector cloning during immediate dives.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CaptureWeights {
    /// Omit pricing edge-weight cloning and retain only basis partition statuses.
    Omit,
    /// Include full pricing edge-weight cloning alongside basis partition statuses.
    #[default]
    Include,
}

impl From<policy::Switch> for CaptureWeights {
    fn from(value: policy::Switch) -> Self {
        match value {
            policy::Switch::On => Self::Include,
            policy::Switch::Off => Self::Omit,
        }
    }
}

/// Compact basis partition and optional crossover pricing snapshot.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct BasisState {
    /// Dense 2-bit-per-variable basis partition and optional steepest-edge weights.
    pub snapshot: Arc<simplex_snapshot::Snapshot>,
    /// Optional crossover perturbation snapshot matching the settled solve.
    pub crossover: Option<Arc<simplex_crossover::CrossoverSnapshot>>,
    /// Active dynamic cut row origin references aligned to dynamic row slots (`base_rows..rows`).
    pub cut_refs: Arc<[Option<row_origin::RowRef>]>,
}

impl BasisState {
    /// Captures the current basis snapshot from `session`, leaving crossover capture off.
    #[must_use]
    pub fn capture(session: &simplex_session::Session, capture_weights: CaptureWeights) -> Self {
        Self::capture_with_crossover(session, capture_weights, policy::Switch::Off)
    }

    /// Captures the current basis snapshot and optionally the crossover snapshot from `session`.
    #[must_use]
    pub fn capture_with_crossover(
        session: &simplex_session::Session,
        capture_weights: CaptureWeights,
        capture_crossover: policy::Switch,
    ) -> Self {
        let weights = match capture_weights {
            CaptureWeights::Include => simplex_snapshot::Weights::Keep,
            CaptureWeights::Omit => simplex_snapshot::Weights::Drop,
        };
        let crossover = capture_crossover
            .is_on()
            .then(|| Arc::new(session.crossover_snapshot()));

        Self {
            snapshot: Arc::new(session.basis(weights)),
            crossover,
            cut_refs: Arc::from([]),
        }
    }

    /// Returns `true` when `self` and `other` share the exact same underlying simplex
    /// basis snapshot allocation via [`Arc::ptr_eq`].
    #[must_use]
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.snapshot, &other.snapshot)
    }

    /// Restores the captured basis (and optional crossover snapshot) onto `session`.
    pub fn apply(&self, session: &mut simplex_session::Session) -> Result<(), BridgeBasisError> {
        session.load(&self.snapshot)?;
        if let Some(cross) = &self.crossover {
            session.restore_crossover(cross);
        }

        Ok(())
    }

    /// Returns basis status count and carried weight count `(statuses, weights)`.
    #[must_use]
    pub fn footprint(&self) -> (u32, u32) {
        self.snapshot.footprint()
    }

    /// Returns the total number of constraint rows (base rows plus dynamic cuts) in this snapshot.
    #[must_use]
    pub fn rows(&self) -> usize {
        usize::try_from(self.snapshot.rows()).unwrap_or(usize::MAX)
    }

    /// Returns domain-owned [`BasisStatus`] for canonical MIP `col` in `lowered`.
    #[must_use]
    pub fn column_basis_status(
        &self,
        lowered: &direct::LoweredModel,
        col: problem::column::Id,
    ) -> Option<BasisStatus> {
        let sid = lowered.col_map.get(col.slot())?;

        self.snapshot.status(*sid).map(BasisStatus::from_simplex)
    }

    /// Returns domain-owned [`BasisStatus`] for canonical linear row `row_slot` in `lowered`.
    #[must_use]
    pub fn linear_row_basis_status(
        &self,
        lowered: &direct::LoweredModel,
        row_slot: usize,
    ) -> Option<BasisStatus> {
        let rid = (*lowered.linear_row_map.get(row_slot)?)?;

        self.snapshot.row_status(rid).map(BasisStatus::from_simplex)
    }

    /// Returns basis status of `col` in the snapshot, if present.
    #[must_use]
    pub fn column_status(
        &self,
        col: simplex_model::column::Id,
    ) -> Option<simplex_snapshot::Status> {
        self.snapshot.status(col)
    }

    /// Returns basis status of `row` in the snapshot, if present.
    #[must_use]
    pub fn row_status(&self, row: simplex_model::row::Id) -> Option<simplex_snapshot::Status> {
        self.snapshot.row_status(row)
    }

    /// Wraps a raw simplex basis snapshot without crossover or cut-row references.
    pub fn from_snapshot_only(snapshot: simplex_snapshot::Snapshot) -> Self {
        Self {
            snapshot: Arc::new(snapshot),
            crossover: None,
            cut_refs: Arc::from([]),
        }
    }

    pub(crate) fn with_cut_refs(mut self, cut_refs: Vec<Option<row_origin::RowRef>>) -> Self {
        self.cut_refs = if cut_refs.is_empty() {
            Arc::from([])
        } else {
            Arc::from(cut_refs)
        };

        self
    }
}

/// Applies `state` directly onto `session`, or adapts its column and base row statuses
/// when row lineage or dynamic cut counts differ across solves of the same lowered model.
pub fn apply_or_adapt(
    state: &BasisState,
    lowered: &direct::LoweredModel,
    session: &mut simplex_session::Session,
) -> Result<(), BridgeBasisError> {
    let _ = apply_or_adapt_tracked(state, lowered, session, &[])?;

    Ok(())
}

/// Applies `state` directly onto `session` (`Ok(true)`) or adapts column/row statuses
/// (`Ok(false)`) when row lineage or dynamic cut counts differ, matching dynamic cut rows
/// by [`row_origin::RowRef`] when `dst_cut_refs` is supplied.
pub(crate) fn apply_or_adapt_tracked(
    state: &BasisState,
    lowered: &direct::LoweredModel,
    session: &mut simplex_session::Session,
    dst_cut_refs: &[Option<row_origin::RowRef>],
) -> Result<bool, BridgeBasisError> {
    match state.apply(session) {
        Ok(()) => return Ok(true),
        Err(BridgeBasisError::RestoreFailed {
            error: simplex_snapshot::Error::Foreign | simplex_snapshot::Error::Rows { .. },
        }) => {}
        Err(other) => return Err(other),
    }

    let model = session.model();
    let Ok(ncols) = usize::try_from(model.columns()) else {
        return Err(BridgeBasisError::RestoreFailed {
            error: simplex_snapshot::Error::Foreign,
        });
    };
    let Ok(nrows) = usize::try_from(model.rows()) else {
        return Err(BridgeBasisError::RestoreFailed {
            error: simplex_snapshot::Error::Foreign,
        });
    };
    if usize::try_from(state.snapshot.columns()).ok() != Some(ncols)
        || lowered.col_map.len() != ncols
    {
        return Err(BridgeBasisError::RestoreFailed {
            error: simplex_snapshot::Error::Foreign,
        });
    }

    let total = ncols.saturating_add(nrows);
    let mut col_fixed = vec![false; ncols];
    let mut default_col = vec![simplex_snapshot::Status::Lower; ncols];
    for (slot, &sid) in lowered.col_map.iter().enumerate() {
        if let Some(b) = session.bounds(bound::Target::Column(sid)) {
            if let Some(f) = col_fixed.get_mut(slot) {
                *f = b.lower() == b.upper();
            }
            if let Some(d) = default_col.get_mut(slot) {
                *d = default_status_for_bounds(b, None);
            }
        }
    }

    let mut statuses = Vec::with_capacity(total);
    for slot in 0..ncols {
        let def = default_col
            .get(slot)
            .copied()
            .unwrap_or(simplex_snapshot::Status::Lower);
        let st = u32::try_from(slot)
            .ok()
            .and_then(|s| state.snapshot.column_status_at(s))
            .unwrap_or(def);
        statuses.push(st);
    }
    statuses.resize(total, simplex_snapshot::Status::Basic);

    let src_rows = usize::try_from(state.snapshot.rows()).unwrap_or(0);
    let lowered_base_rows = usize::try_from(lowered.simplex_model.rows()).unwrap_or(nrows);
    let dst_base_rows = if dst_cut_refs.is_empty() {
        nrows.min(lowered_base_rows)
    } else {
        nrows.saturating_sub(dst_cut_refs.len())
    };
    let src_base_rows = if state.cut_refs.is_empty() {
        usize::try_from(state.snapshot.base_rows())
            .unwrap_or(src_rows)
            .min(src_rows)
    } else {
        src_rows.saturating_sub(state.cut_refs.len())
    };
    let copy_rows = dst_base_rows.min(src_base_rows);

    let mut matched_src_row = vec![None; nrows];
    for r_slot in 0..copy_rows {
        if let Ok(r_u32) = u32::try_from(r_slot)
            && let Some(st) = state.snapshot.row_status_at(r_u32)
            && let Some(entry) = statuses.get_mut(ncols.saturating_add(r_slot))
        {
            *entry = st;
            if let Some(m) = matched_src_row.get_mut(r_slot) {
                *m = Some(r_slot);
            }
        }
    }

    if !state.cut_refs.is_empty() && !dst_cut_refs.is_empty() {
        let mut src_by_ref: BTreeMap<row_origin::RowRef, Vec<usize>> = BTreeMap::new();
        for (idx, &maybe_src) in state.cut_refs.iter().enumerate().rev() {
            if let Some(src_ref) = maybe_src {
                src_by_ref.entry(src_ref).or_default().push(idx);
            }
        }
        for (dst_idx, &maybe_ref) in dst_cut_refs.iter().enumerate() {
            let Some(target_ref) = maybe_ref else {
                continue;
            };
            let dst_r_slot = dst_base_rows.saturating_add(dst_idx);
            if dst_r_slot >= nrows {
                break;
            }
            let Some(src_idx) = src_by_ref.get_mut(&target_ref).and_then(Vec::pop) else {
                continue;
            };
            let src_r_slot = src_base_rows.saturating_add(src_idx);
            if let Ok(r_u32) = u32::try_from(src_r_slot)
                && let Some(st) = state.snapshot.row_status_at(r_u32)
                && let Some(entry) = statuses.get_mut(ncols.saturating_add(dst_r_slot))
            {
                *entry = st;
                if let Some(m) = matched_src_row.get_mut(dst_r_slot) {
                    *m = Some(src_r_slot);
                }
            }
        }
    }

    let basic_count = statuses
        .iter()
        .filter(|&&st| st == simplex_snapshot::Status::Basic)
        .count();

    let balanced = basic_count == nrows;
    if basic_count > nrows {
        balance_excess_basics(
            model,
            session,
            &mut statuses,
            &col_fixed,
            &default_col,
            basic_count.saturating_sub(nrows),
        );
    } else if basic_count < nrows {
        balance_deficit_basics(&mut statuses, ncols, nrows.saturating_sub(basic_count));
    }

    let adapted = match adapt_dse_weights(state, &statuses, ncols, nrows, &matched_src_row) {
        Some(AdaptedDseWeights {
            weights,
            stale_positions,
        }) => {
            let built = if balanced {
                simplex_snapshot::Snapshot::from_statuses_and_adapted_weights(
                    model,
                    &statuses,
                    &weights,
                    &stale_positions,
                    Some(&state.snapshot),
                )
            } else {
                simplex_snapshot::Snapshot::from_statuses_and_weights(model, &statuses, &weights)
            };
            match built {
                Ok(snapshot) => snapshot,
                Err(_) => simplex_snapshot::Snapshot::from_statuses(model, &statuses)?,
            }
        }
        None => simplex_snapshot::Snapshot::from_statuses(model, &statuses)?,
    };
    session.load(&adapted)?;
    if let Some(cross) = &state.crossover {
        session.restore_crossover(cross);
    }

    Ok(false)
}

fn default_status_for_bounds(
    bounds: simplex_model::column::Bounds,
    steering: Option<simplex_model::column::Steering>,
) -> simplex_snapshot::Status {
    if let Some(st) = steering {
        if st.lower.is_steering() && !st.upper.is_steering() {
            return simplex_snapshot::Status::Upper;
        }
        if st.upper.is_steering() && !st.lower.is_steering() {
            return simplex_snapshot::Status::Lower;
        }
    }
    if bounds.lower() > -domain::BOUND_LIMIT || bounds.upper() >= domain::BOUND_LIMIT {
        simplex_snapshot::Status::Lower
    } else {
        simplex_snapshot::Status::Upper
    }
}

fn balance_excess_basics(
    model: &simplex_model::Model,
    session: &simplex_session::Session,
    statuses: &mut [simplex_snapshot::Status],
    col_fixed: &[bool],
    default_col: &[simplex_snapshot::Status],
    mut excess: usize,
) {
    let ncols = col_fixed.len();
    let nrows = statuses.len().saturating_sub(ncols);

    for slot in 0..ncols {
        if excess == 0 {
            return;
        }
        if col_fixed.get(slot).copied().unwrap_or(false)
            && let Some(entry) = statuses.get_mut(slot)
            && *entry == simplex_snapshot::Status::Basic
        {
            *entry = default_col
                .get(slot)
                .copied()
                .unwrap_or(simplex_snapshot::Status::Lower);
            excess = excess.saturating_sub(1);
        }
    }

    for want_equality in [false, true] {
        for r_slot in 0..nrows {
            if excess == 0 {
                return;
            }
            let Some(entry) = statuses.get_mut(ncols.saturating_add(r_slot)) else {
                continue;
            };
            if *entry != simplex_snapshot::Status::Basic {
                continue;
            }
            let Ok(r_u32) = u32::try_from(r_slot) else {
                continue;
            };
            let Some(rid) = model.row_id(r_u32) else {
                continue;
            };
            if session.row_deactivated(rid) {
                continue;
            }
            let Some(b) = session.bounds(bound::Target::Row(rid)) else {
                continue;
            };
            if (b.lower() == b.upper()) != want_equality {
                continue;
            }
            *entry = default_status_for_bounds(b, model.steering(bound::Target::Row(rid)));
            excess = excess.saturating_sub(1);
        }
    }

    for slot in 0..ncols {
        if excess == 0 {
            return;
        }
        if let Some(entry) = statuses.get_mut(slot)
            && *entry == simplex_snapshot::Status::Basic
        {
            *entry = default_col
                .get(slot)
                .copied()
                .unwrap_or(simplex_snapshot::Status::Lower);
            excess = excess.saturating_sub(1);
        }
    }

    for r_slot in 0..nrows {
        if excess == 0 {
            return;
        }
        let is_deactivated = u32::try_from(r_slot)
            .ok()
            .and_then(|r_u32| model.row_id(r_u32))
            .is_some_and(|rid| session.row_deactivated(rid));
        if is_deactivated {
            continue;
        }
        if let Some(entry) = statuses.get_mut(ncols.saturating_add(r_slot))
            && *entry == simplex_snapshot::Status::Basic
        {
            *entry = simplex_snapshot::Status::Lower;
            excess = excess.saturating_sub(1);
        }
    }
}

fn balance_deficit_basics(
    statuses: &mut [simplex_snapshot::Status],
    ncols: usize,
    mut deficit: usize,
) {
    for entry in statuses.iter_mut().skip(ncols) {
        if deficit == 0 {
            return;
        }
        if *entry != simplex_snapshot::Status::Basic {
            *entry = simplex_snapshot::Status::Basic;
            deficit = deficit.saturating_sub(1);
        }
    }
    for entry in statuses.iter_mut().take(ncols) {
        if deficit == 0 {
            return;
        }
        if *entry != simplex_snapshot::Status::Basic {
            *entry = simplex_snapshot::Status::Basic;
            deficit = deficit.saturating_sub(1);
        }
    }
}

// Minimum and maximum finite DSE weights accepted by `Snapshot::from_statuses_and_weights`.
const DSE_WEIGHT_FLOOR: f64 = 1e-4;
const DSE_WEIGHT_CEILING: f64 = f64::from_bits(0x7E70_0000_0000_0000);

fn sanitize_dse_weight(weight: f64) -> f64 {
    if weight.is_finite() {
        weight.clamp(DSE_WEIGHT_FLOOR, DSE_WEIGHT_CEILING)
    } else {
        1.0
    }
}

struct AdaptedDseWeights {
    weights: Vec<f64>,
    stale_positions: Vec<u32>,
}

fn adapt_dse_weights(
    state: &BasisState,
    statuses: &[simplex_snapshot::Status],
    ncols: usize,
    nrows: usize,
    matched_src_row: &[Option<usize>],
) -> Option<AdaptedDseWeights> {
    let src_weights = state.snapshot.carried_weights()?;
    let src_rows = usize::try_from(state.snapshot.rows()).ok()?;
    if src_weights.len() != src_rows {
        return None;
    }

    let mut adapted = Vec::with_capacity(nrows);
    let mut stale_positions = Vec::new();
    let mut src_basic_idx = 0_usize;

    for slot in 0..ncols {
        let was_basic = u32::try_from(slot)
            .ok()
            .and_then(|s| state.snapshot.column_status_at(s))
            == Some(simplex_snapshot::Status::Basic);
        let src_weight = if was_basic {
            let weight = src_weights.get(src_basic_idx).copied();
            src_basic_idx = src_basic_idx.saturating_add(1);
            weight
        } else {
            None
        };
        if statuses.get(slot).copied() == Some(simplex_snapshot::Status::Basic) {
            adapted.push(sanitize_dse_weight(src_weight.unwrap_or(1.0)));
        }
    }

    let mut src_row_weights = vec![None; src_rows];
    for r_slot in 0..src_rows {
        let was_basic = u32::try_from(r_slot)
            .ok()
            .and_then(|r| state.snapshot.row_status_at(r))
            == Some(simplex_snapshot::Status::Basic);
        if was_basic {
            if let Some(dst) = src_row_weights.get_mut(r_slot) {
                *dst = src_weights.get(src_basic_idx).copied();
            }
            src_basic_idx = src_basic_idx.saturating_add(1);
        }
    }

    for r_slot in 0..nrows {
        if statuses.get(ncols.saturating_add(r_slot)).copied()
            == Some(simplex_snapshot::Status::Basic)
        {
            let matched = matched_src_row.get(r_slot).copied().flatten();
            let src_weight =
                matched.and_then(|src_r| src_row_weights.get(src_r).copied().flatten());
            if matched.is_none()
                && let Ok(pos) = u32::try_from(adapted.len())
            {
                stale_positions.push(pos);
            }
            adapted.push(sanitize_dse_weight(src_weight.unwrap_or(1.0)));
        }
    }

    (adapted.len() == nrows).then_some(AdaptedDseWeights {
        weights: adapted,
        stale_positions,
    })
}

/// Terminal dual outcome carried by a settled auxiliary LP solve.
#[derive(Clone, Debug, PartialEq)]
pub enum SettledOutcome {
    /// Auxiliary LP reached an exact primal/dual optimum.
    Optimal {
        /// Exact safe dual lower bound, when reconstructed.
        safe_bound: Option<bound::Safe>,
        /// Floating-point primal objective summary for steering comparisons.
        objective_approx: f64,
        /// Column primal values in canonical index order `(slot, value)`.
        primal_values: Vec<(u32, f64)>,
    },
    /// Auxiliary LP proved exact dual infeasibility via verified Farkas margin.
    Infeasible {
        /// Exact positive infeasibility margin.
        margin: value::Value,
    },
    /// Auxiliary LP proved an exact cutoff exceedence.
    Cutoff {
        /// Exact safe cutoff lower bound.
        bound: bound::Safe,
    },
}

/// Settled auxiliary LP outcome paired with its basis snapshot so primary
/// synchronization never drops a proved auxiliary LP settlement.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct AuxSettlement {
    /// Proven terminal outcome from the auxiliary relaxation solve.
    pub outcome: SettledOutcome,
    /// Captured basis state enabling warm synchronization on primary workers.
    pub basis: BasisState,
    /// Deterministic sub-ticks expended settling the auxiliary worker.
    pub work_sub_ticks: u64,
}

impl AuxSettlement {
    /// Creates an [`AuxSettlement`] binding a settled outcome and basis state.
    #[must_use]
    pub const fn new(outcome: SettledOutcome, basis: BasisState, work_sub_ticks: u64) -> Self {
        Self {
            outcome,
            basis,
            work_sub_ticks,
        }
    }

    /// Always returns `true`, confirming this settlement carries a definitive
    /// proven relaxation result (`Optimal`, `Infeasible`, or `Cutoff`).
    #[must_use]
    pub const fn is_settled(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_core::domain;
    use milp_core::problem::{builder, column, constraint, objective};
    use milp_core::row_origin;

    use crate::lp_bridge::{basis, direct, session};
    use crate::policy;

    #[test]
    fn apply_or_adapt_preserves_dse_weights_across_divergent_cut_sets() {
        let mut mb = builder::Builder::new();
        let x0 = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
            .unwrap();
        let x1 = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
            .unwrap();
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtLeast(2),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 3)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();

        let lp_pol = policy::LpBridgePolicy::default();
        let mut lp1 = session::LpSession::from_problem(&prob, lp_pol).unwrap();
        let mut lp2 = session::LpSession::from_problem(&prob, lp_pol).unwrap();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let req = session::LpRequest::from_policy(&lp_pol);

        let _ = lp1
            .append_global_integer_row(&[(x0, 1), (x1, 1)], domain::Range::AtLeast(3))
            .unwrap();
        assert!(matches!(
            lp1.solve(req, None, &mut clk).unwrap(),
            session::LpOutcome::Optimal { .. }
        ));
        let cut_basis = lp1.capture_basis(basis::CaptureWeights::Include);

        // Adapting cut-carrying basis onto base session preserves weights and skips reweighing.
        let before_updates = lp2.counters().touched.linear.update;
        lp2.load_basis_or_adapt(&cut_basis).unwrap();
        assert_eq!(lp2.counters().touched.linear.update, before_updates);
        let loaded_on_base = lp2.capture_basis(basis::CaptureWeights::Include);
        assert_eq!(loaded_on_base.footprint().1, 1);

        assert!(matches!(
            lp2.solve(req, None, &mut clk).unwrap(),
            session::LpOutcome::Optimal { .. }
        ));
        let base_basis = lp2.capture_basis(basis::CaptureWeights::Include);

        // Adapting base basis onto cut-augmented session also preserves weights without reweighing.
        let before_updates_1 = lp1.counters().touched.linear.update;
        lp1.load_basis_or_adapt(&base_basis).unwrap();
        assert_eq!(lp1.counters().touched.linear.update, before_updates_1);
        let loaded_on_cut = lp1.capture_basis(basis::CaptureWeights::Include);
        assert_eq!(loaded_on_cut.footprint().1, 2);

        // Dropping weights via CaptureWeights::Omit omits retained weights cleanly.
        let dropped = lp1.capture_basis(basis::CaptureWeights::Omit);
        assert!(dropped.crossover.is_none());
        assert_eq!(dropped.footprint().1, 0);
        assert!(cut_basis.ptr_eq(&cut_basis.clone()));
        assert!(!cut_basis.ptr_eq(&base_basis));
        let lowered = direct::lower_problem(&prob).unwrap();
        let mut fresh_sess = milp_simplex::session::Session::new(
            std::sync::Arc::clone(&lowered.simplex_model),
            lp_pol.to_simplex_policy(),
        );
        assert!(matches!(
            basis::apply_or_adapt(&dropped, &lowered, &mut fresh_sess),
            Ok(())
        ));
        let with_cross = basis::BasisState::capture_with_crossover(
            &fresh_sess,
            basis::CaptureWeights::Omit,
            policy::Switch::On,
        );
        assert!(with_cross.crossover.is_some());
        assert_eq!(with_cross.footprint().1, 0);
    }

    #[test]
    fn basis_state_rows_reports_total_rows_independent_of_weights() {
        let mut mb = builder::Builder::new();
        let x0 = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
            .unwrap();
        let x1 = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
            .unwrap();
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtLeast(2),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 3)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();

        let lp_pol = policy::LpBridgePolicy::default();
        let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
        let base = lp.capture_basis(basis::CaptureWeights::Omit);
        assert_eq!(base.rows(), 1);
        assert_eq!(base.footprint().1, 0);
        assert!(base.cut_refs.is_empty());

        let _ = lp
            .append_integer_rows(&[
                (&[(x0, 1), (x1, 1)], domain::Range::AtLeast(3)),
                (&[(x0, 2), (x1, 1)], domain::Range::AtLeast(4)),
            ])
            .unwrap();
        let after = lp.capture_basis(basis::CaptureWeights::Omit);
        assert_eq!(after.rows(), 3);
        assert_eq!(after.footprint().1, 0);
    }

    #[test]
    fn apply_or_adapt_matches_foreign_dynamic_cuts_without_column_eviction() {
        let mut mb = builder::Builder::new();
        let x0 = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        let x1 = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        let x2 = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 1), (x2, 1)],
            domain::Range::AtLeast(3),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 2)],
            domain::Range::AtLeast(2),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 1), (x2, 5)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();

        let lp_pol = policy::LpBridgePolicy::default();
        let mut lp1 = session::LpSession::from_problem(&prob, lp_pol).unwrap();
        let mut lp2 = session::LpSession::from_problem(&prob, lp_pol).unwrap();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let req = session::LpRequest::from_policy(&lp_pol);

        let rref_a = row_origin::RowRef::Pool(row_origin::PoolRef::new(10));
        let rref_b = row_origin::RowRef::Pool(row_origin::PoolRef::new(11));

        let ids1 = lp1
            .append_integer_rows(&[
                (&[(x0, 1), (x2, 1)], domain::Range::AtLeast(4)),
                (&[(x1, 1), (x2, 1)], domain::Range::AtLeast(5)),
            ])
            .unwrap();
        let id1_a = ids1.first().copied().flatten().unwrap();
        let id1_b = ids1.get(1).copied().flatten().unwrap();
        lp1.set_dynamic_cut_ref(id1_a, rref_a);
        lp1.set_dynamic_cut_ref(id1_b, rref_b);

        assert!(matches!(
            lp1.solve(req, None, &mut clk).unwrap(),
            session::LpOutcome::Optimal { .. }
        ));
        let basis1 = lp1.capture_basis(basis::CaptureWeights::Include);
        assert_eq!(basis1.rows(), 4);
        assert_eq!(basis1.cut_refs.as_ref(), &[Some(rref_a), Some(rref_b)]);
        assert_eq!(
            basis1.column_basis_status(lp1.lowered(), x0),
            Some(basis::BasisStatus::Basic)
        );
        assert_eq!(
            basis1.column_basis_status(lp1.lowered(), x1),
            Some(basis::BasisStatus::Basic)
        );

        // Append the same two cuts in reverse order on an independent session (`Error::Foreign`).
        let ids2 = lp2
            .append_integer_rows(&[
                (&[(x1, 1), (x2, 1)], domain::Range::AtLeast(5)),
                (&[(x0, 1), (x2, 1)], domain::Range::AtLeast(4)),
            ])
            .unwrap();
        let id2_b = ids2.first().copied().flatten().unwrap();
        let id2_a = ids2.get(1).copied().flatten().unwrap();
        lp2.set_dynamic_cut_ref(id2_b, rref_b);
        lp2.set_dynamic_cut_ref(id2_a, rref_a);

        assert!(lp2.load_basis(&basis1).is_err());
        lp2.load_basis_or_adapt(&basis1).unwrap();
        let adapted = lp2.capture_basis(basis::CaptureWeights::Include);
        assert_eq!(
            adapted.column_basis_status(lp2.lowered(), x0),
            Some(basis::BasisStatus::Basic)
        );
        assert_eq!(
            adapted.column_basis_status(lp2.lowered(), x1),
            Some(basis::BasisStatus::Basic)
        );
        assert_eq!(
            adapted.column_basis_status(lp2.lowered(), x2),
            basis1.column_basis_status(lp1.lowered(), x2)
        );

        let pivots_before = lp2.counters().pivots;
        assert!(matches!(
            lp2.solve(req, None, &mut clk).unwrap(),
            session::LpOutcome::Optimal { .. }
        ));
        assert_eq!(lp2.counters().pivots, pivots_before);

        // When target has fewer rows, excess basics evict inequality rows before structural columns.
        let mut lp3 = session::LpSession::from_problem(&prob, lp_pol).unwrap();
        lp3.load_basis_or_adapt(&basis1).unwrap();
        let shrunk = lp3.capture_basis(basis::CaptureWeights::Include);
        assert_eq!(
            shrunk.column_basis_status(lp3.lowered(), x0),
            Some(basis::BasisStatus::Basic)
        );
        assert_eq!(
            shrunk.column_basis_status(lp3.lowered(), x1),
            Some(basis::BasisStatus::Basic)
        );
    }

    #[test]
    fn apply_or_adapt_reweighs_only_new_cut_slots_and_restores_crossover() {
        let mut mb = builder::Builder::new();
        let x0 = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
            .unwrap();
        let x1 = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
            .unwrap();
        let x2 = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
            .unwrap();
        mb.add_linear_domain(
            vec![(x0, 2), (x1, 1), (x2, 1)],
            domain::Range::AtLeast(4),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 3)],
            domain::Range::AtLeast(3),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 2), (x2, 5)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();

        let lp_pol = policy::LpBridgePolicy::default();
        let req = session::LpRequest::from_policy(&lp_pol);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let r_keep = row_origin::RowRef::Pool(row_origin::PoolRef::new(1));
        let r_drop = row_origin::RowRef::Pool(row_origin::PoolRef::new(2));

        let mut lp_src = session::LpSession::from_problem(&prob, lp_pol).unwrap();
        let src_ids = lp_src
            .append_integer_rows(&[
                (&[(x0, 1), (x1, 1)], domain::Range::AtLeast(3)),
                (&[(x0, 1), (x2, 1)], domain::Range::AtLeast(1)),
            ])
            .unwrap();
        lp_src.set_dynamic_cut_ref(src_ids.first().copied().flatten().unwrap(), r_keep);
        lp_src.set_dynamic_cut_ref(src_ids.get(1).copied().flatten().unwrap(), r_drop);
        assert!(matches!(
            lp_src.solve(req, None, &mut clk).unwrap(),
            session::LpOutcome::Optimal { .. }
        ));
        let src_basis = lp_src.capture_basis(basis::CaptureWeights::Include);
        let src_weights = src_basis.snapshot.carried_weights().unwrap();

        // Across a ladder of added cut counts, only newly inserted unmatched basic cuts are
        // BTRAN-reweighed while surviving basic weights stay identical and non-unit.
        for new_cuts in [1_usize, 2, 4] {
            let mut lp_dst = session::LpSession::from_problem(&prob, lp_pol).unwrap();
            let keep_id = lp_dst
                .append_integer_rows(&[(&[(x0, 1), (x1, 1)], domain::Range::AtLeast(3))])
                .unwrap()
                .first()
                .copied()
                .flatten()
                .unwrap();
            lp_dst.set_dynamic_cut_ref(keep_id, r_keep);
            for k in 0..new_cuts {
                let c0 = i64::try_from(k).unwrap() + 2;
                let cut_id = lp_dst
                    .append_integer_rows(&[(&[(x0, c0), (x1, 1)], domain::Range::AtLeast(0))])
                    .unwrap()
                    .first()
                    .copied()
                    .flatten()
                    .unwrap();
                let r_new = row_origin::RowRef::Pool(row_origin::PoolRef::new(
                    100 + u32::try_from(k).unwrap(),
                ));
                lp_dst.set_dynamic_cut_ref(cut_id, r_new);
            }

            let btran_before = lp_dst.counters().touched.linear.by_purpose.btran.unit;
            lp_dst.load_basis_or_adapt(&src_basis).unwrap();
            let adapted_btran_delta = lp_dst
                .counters()
                .touched
                .linear
                .by_purpose
                .btran
                .unit
                .saturating_sub(btran_before);
            assert!(adapted_btran_delta > 0, "new_cuts={new_cuts}");

            // Compare against adapting the same partition without carried weights (full BTRAN sweep).
            let mut lp_full = session::LpSession::from_problem(&prob, lp_pol).unwrap();
            let full_keep_id = lp_full
                .append_integer_rows(&[(&[(x0, 1), (x1, 1)], domain::Range::AtLeast(3))])
                .unwrap()
                .first()
                .copied()
                .flatten()
                .unwrap();
            lp_full.set_dynamic_cut_ref(full_keep_id, r_keep);
            for k in 0..new_cuts {
                let c0 = i64::try_from(k).unwrap() + 2;
                let cut_id = lp_full
                    .append_integer_rows(&[(&[(x0, c0), (x1, 1)], domain::Range::AtLeast(0))])
                    .unwrap()
                    .first()
                    .copied()
                    .flatten()
                    .unwrap();
                let r_new = row_origin::RowRef::Pool(row_origin::PoolRef::new(
                    100 + u32::try_from(k).unwrap(),
                ));
                lp_full.set_dynamic_cut_ref(cut_id, r_new);
            }
            let src_omitted = lp_src.capture_basis(basis::CaptureWeights::Omit);
            let full_before = lp_full.counters().touched.linear.by_purpose.btran.unit;
            lp_full.load_basis_or_adapt(&src_omitted).unwrap();
            let full_btran_delta = lp_full
                .counters()
                .touched
                .linear
                .by_purpose
                .btran
                .unit
                .saturating_sub(full_before);
            assert!(
                adapted_btran_delta < full_btran_delta,
                "new_cuts={new_cuts}: adapted={adapted_btran_delta} vs full={full_btran_delta}"
            );

            let adapted = lp_dst.capture_basis(basis::CaptureWeights::Include);
            let adapted_weights = adapted.snapshot.carried_weights().unwrap();
            let exact_weights = lp_full
                .capture_basis(basis::CaptureWeights::Include)
                .snapshot
                .carried_weights()
                .unwrap()
                .to_vec();
            let surviving = src_weights.len().saturating_sub(1);
            assert_eq!(
                adapted_weights.get(..surviving).unwrap(),
                src_weights.get(..surviving).unwrap(),
                "new_cuts={new_cuts}"
            );
            for (slot, (&ours, &exact)) in adapted_weights.iter().zip(&exact_weights).enumerate() {
                assert!(
                    (ours - exact).abs() <= 1e-9 * exact.abs().max(1.0),
                    "new_cuts={new_cuts} slot {slot}: {ours} vs {exact}"
                );
            }
            for &new_w in adapted_weights.get(surviving..).unwrap() {
                assert!(
                    new_w > 1.0,
                    "new_cuts={new_cuts} expected non-unit cut norm, got {new_w}"
                );
            }
            assert!(matches!(
                lp_dst.solve(req, None, &mut clk).unwrap(),
                session::LpOutcome::Optimal { .. }
            ));
        }

        // Verify crossover preservation when adapting onto a session with changed dynamic cuts.
        let lowered = direct::lower_problem(&prob).unwrap();
        let mut cross_src = milp_simplex::session::Session::new(
            std::sync::Arc::clone(&lowered.simplex_model),
            lp_pol.to_simplex_policy(),
        );
        let c1 = milp_simplex::model::term::Coefficient::new(1).unwrap();
        let c2 = milp_simplex::model::term::Coefficient::new(2).unwrap();
        let _ = cross_src
            .append_row(
                milp_simplex::model::term::Terms::new([
                    (lowered.col_map.first().copied().unwrap(), c1),
                    (lowered.col_map.get(1).copied().unwrap(), c1),
                ])
                .unwrap(),
                milp_simplex::model::row::Range::AtLeast(3),
            )
            .unwrap();
        let _ = cross_src
            .solve(milp_simplex::solve::Request::new(
                milp_simplex::solve::Budget::new(milp_simplex::solve::Pivots::new(100)),
            ))
            .unwrap();
        let with_cross = basis::BasisState::capture_with_crossover(
            &cross_src,
            basis::CaptureWeights::Include,
            policy::Switch::On,
        )
        .with_cut_refs(vec![Some(r_keep)]);
        let expected_cross = **with_cross.crossover.as_ref().unwrap();

        let mut cross_dst = milp_simplex::session::Session::new(
            std::sync::Arc::clone(&lowered.simplex_model),
            lp_pol.to_simplex_policy(),
        );
        let r_extra = row_origin::RowRef::Pool(row_origin::PoolRef::new(999));
        let _ = cross_dst
            .append_row(
                milp_simplex::model::term::Terms::new([
                    (lowered.col_map.first().copied().unwrap(), c2),
                    (lowered.col_map.get(1).copied().unwrap(), c1),
                ])
                .unwrap(),
                milp_simplex::model::row::Range::between(0, 100).unwrap(),
            )
            .unwrap();
        let _ = cross_dst
            .append_row(
                milp_simplex::model::term::Terms::new([
                    (lowered.col_map.first().copied().unwrap(), c1),
                    (lowered.col_map.get(1).copied().unwrap(), c2),
                ])
                .unwrap(),
                milp_simplex::model::row::Range::between(0, 100).unwrap(),
            )
            .unwrap();
        assert_ne!(cross_dst.crossover_snapshot(), expected_cross);
        assert!(
            !basis::apply_or_adapt_tracked(
                &with_cross,
                &lowered,
                &mut cross_dst,
                &[Some(r_keep), Some(r_extra)],
            )
            .unwrap()
        );
        assert_eq!(cross_dst.crossover_snapshot(), expected_cross);
    }
}
