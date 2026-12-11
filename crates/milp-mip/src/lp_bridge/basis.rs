//! Compact simplex basis snapshots, crossover snapshots, and settled auxiliary
//! LP result carriers used for race-free basis synchronization.

use thiserror::Error;

use milp_core::{domain, problem};
use milp_exact::value;
use milp_simplex::bound;
use milp_simplex::model as simplex_model;
use milp_simplex::session::{self as simplex_session, basis as simplex_basis};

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
        error: simplex_basis::Error,
    },
}

/// Simplex partition status of a MIP column or constraint logical variable.
#[non_exhaustive]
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

    pub(crate) const fn from_simplex(status: simplex_basis::Status) -> Self {
        match status {
            simplex_basis::Status::Basic => Self::Basic,
            simplex_basis::Status::Lower => Self::Lower,
            simplex_basis::Status::Upper => Self::Upper,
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
}

/// Compact basis partition and optional crossover pricing snapshot.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct BasisState {
    /// Dense 2-bit-per-variable basis partition and optional steepest-edge weights.
    pub snapshot: simplex_basis::Snapshot,
    /// Optional crossover perturbation snapshot matching the settled solve.
    pub crossover: Option<simplex_basis::crossover::CrossoverSnapshot>,
    /// Retained steepest-edge weights in basic-variable order when captured with `Switch::On`.
    weights: Option<Box<[f64]>>,
}

impl BasisState {
    /// Captures the current basis and crossover snapshot from `session`.
    #[must_use]
    pub fn capture(session: &simplex_session::Session, keep_weights: policy::Switch) -> Self {
        let weights = match keep_weights {
            policy::Switch::On => simplex_basis::Weights::Keep,
            policy::Switch::Off => simplex_basis::Weights::Drop,
        };
        let retained_weights = match keep_weights {
            policy::Switch::On => session
                .iterate()
                .and_then(|iter| iter.basis_weights())
                .map(Vec::into_boxed_slice),
            policy::Switch::Off => None,
        };

        Self {
            snapshot: session.basis(weights),
            crossover: Some(session.crossover_snapshot()),
            weights: retained_weights,
        }
    }

    /// Restores the captured basis (and optional crossover snapshot) onto `session`.
    pub fn apply(&self, session: &mut simplex_session::Session) -> Result<(), BridgeBasisError> {
        session.load(&self.snapshot)?;
        if let Some(cross) = &self.crossover {
            session.restore_crossover(cross);
        }

        Ok(())
    }

    /// Returns basis column and row counts `(columns, rows)`.
    #[must_use]
    pub fn footprint(&self) -> (u32, u32) {
        self.snapshot.footprint()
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
    pub fn column_status(&self, col: simplex_model::column::Id) -> Option<simplex_basis::Status> {
        self.snapshot.status(col)
    }

    /// Returns basis status of `row` in the snapshot, if present.
    #[must_use]
    pub fn row_status(&self, row: simplex_model::row::Id) -> Option<simplex_basis::Status> {
        self.snapshot.row_status(row)
    }

    pub(crate) const fn from_snapshot_only(snapshot: simplex_basis::Snapshot) -> Self {
        Self {
            snapshot,
            crossover: None,
            weights: None,
        }
    }
}

/// Applies `state` directly onto `session`, or adapts its column and base row statuses
/// when row lineage or dynamic cut counts differ across solves of the same lowered model.
pub fn apply_or_adapt(
    state: &BasisState,
    lowered: &direct::LoweredModel,
    session: &mut simplex_session::Session,
) -> Result<(), BridgeBasisError> {
    match state.apply(session) {
        Err(BridgeBasisError::RestoreFailed {
            error: simplex_basis::Error::Foreign | simplex_basis::Error::Rows { .. },
        }) => {}
        other => return other,
    }

    let model = session.model();
    let Ok(ncols) = usize::try_from(model.columns()) else {
        return Err(BridgeBasisError::RestoreFailed {
            error: simplex_basis::Error::Foreign,
        });
    };
    let Ok(nrows) = usize::try_from(model.rows()) else {
        return Err(BridgeBasisError::RestoreFailed {
            error: simplex_basis::Error::Foreign,
        });
    };
    if usize::try_from(state.snapshot.columns()).ok() != Some(ncols)
        || lowered.col_map.len() != ncols
    {
        return Err(BridgeBasisError::RestoreFailed {
            error: simplex_basis::Error::Foreign,
        });
    }

    let total = ncols.saturating_add(nrows);
    let mut col_fixed = vec![false; ncols];
    let mut default_col = vec![simplex_basis::Status::Lower; ncols];
    for (slot, &sid) in lowered.col_map.iter().enumerate() {
        if let Some(b) = session.bounds(bound::Target::Column(sid)) {
            if let Some(f) = col_fixed.get_mut(slot) {
                *f = b.lower() == b.upper();
            }
            if let Some(d) = default_col.get_mut(slot) {
                *d = if b.lower() > -domain::BOUND_LIMIT || b.upper() >= domain::BOUND_LIMIT {
                    simplex_basis::Status::Lower
                } else {
                    simplex_basis::Status::Upper
                };
            }
        }
    }

    let mut statuses = Vec::with_capacity(total);
    for slot in 0..ncols {
        let def = default_col
            .get(slot)
            .copied()
            .unwrap_or(simplex_basis::Status::Lower);
        let st = u32::try_from(slot)
            .ok()
            .and_then(|s| state.snapshot.column_status_at(s))
            .unwrap_or(def);
        statuses.push(st);
    }
    statuses.resize(total, simplex_basis::Status::Basic);

    let copy_rows = nrows.min(usize::try_from(state.snapshot.base_rows()).unwrap_or(nrows));
    for r_slot in 0..copy_rows {
        if let Ok(r_u32) = u32::try_from(r_slot)
            && let Some(st) = state.snapshot.row_status_at(r_u32)
            && let Some(entry) = statuses.get_mut(ncols.saturating_add(r_slot))
        {
            *entry = st;
        }
    }

    let basic_count = statuses
        .iter()
        .filter(|&&st| st == simplex_basis::Status::Basic)
        .count();

    if basic_count > nrows {
        let mut excess = basic_count.saturating_sub(nrows);
        for slot in 0..ncols {
            if excess == 0 {
                break;
            }
            if col_fixed.get(slot).copied().unwrap_or(false)
                && let Some(entry) = statuses.get_mut(slot)
                && *entry == simplex_basis::Status::Basic
            {
                *entry = default_col
                    .get(slot)
                    .copied()
                    .unwrap_or(simplex_basis::Status::Lower);
                excess = excess.saturating_sub(1);
            }
        }
        for slot in 0..ncols {
            if excess == 0 {
                break;
            }
            if let Some(entry) = statuses.get_mut(slot)
                && *entry == simplex_basis::Status::Basic
            {
                *entry = default_col
                    .get(slot)
                    .copied()
                    .unwrap_or(simplex_basis::Status::Lower);
                excess = excess.saturating_sub(1);
            }
        }
        for r_slot in 0..nrows {
            if excess == 0 {
                break;
            }
            if let Some(entry) = statuses.get_mut(ncols.saturating_add(r_slot))
                && *entry == simplex_basis::Status::Basic
            {
                *entry = simplex_basis::Status::Lower;
                excess = excess.saturating_sub(1);
            }
        }
    } else if basic_count < nrows {
        let mut deficit = nrows.saturating_sub(basic_count);
        for entry in statuses.iter_mut().skip(ncols) {
            if deficit == 0 {
                break;
            }
            if *entry != simplex_basis::Status::Basic {
                *entry = simplex_basis::Status::Basic;
                deficit = deficit.saturating_sub(1);
            }
        }
        for entry in statuses.iter_mut().take(ncols) {
            if deficit == 0 {
                break;
            }
            if *entry != simplex_basis::Status::Basic {
                *entry = simplex_basis::Status::Basic;
                deficit = deficit.saturating_sub(1);
            }
        }
    }

    let adapted = match adapt_dse_weights(state, &statuses, ncols, nrows, copy_rows) {
        Some(weights) => {
            match simplex_basis::Snapshot::from_statuses_and_weights(model, &statuses, &weights) {
                Ok(snapshot) => snapshot,
                Err(_) => simplex_basis::Snapshot::from_statuses(model, &statuses)?,
            }
        }
        None => simplex_basis::Snapshot::from_statuses(model, &statuses)?,
    };
    session.load(&adapted)?;

    Ok(())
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

fn adapt_dse_weights(
    state: &BasisState,
    statuses: &[simplex_basis::Status],
    ncols: usize,
    nrows: usize,
    copy_rows: usize,
) -> Option<Vec<f64>> {
    let src_weights = state.weights.as_deref()?;
    if src_weights.len() != usize::try_from(state.snapshot.rows()).ok()? {
        return None;
    }

    let mut adapted = Vec::with_capacity(nrows);
    let mut src_basic_idx = 0_usize;

    for slot in 0..ncols {
        let was_basic = u32::try_from(slot)
            .ok()
            .and_then(|s| state.snapshot.column_status_at(s))
            == Some(simplex_basis::Status::Basic);
        let src_weight = if was_basic {
            let weight = src_weights.get(src_basic_idx).copied();
            src_basic_idx = src_basic_idx.saturating_add(1);
            weight
        } else {
            None
        };
        if statuses.get(slot).copied() == Some(simplex_basis::Status::Basic) {
            adapted.push(sanitize_dse_weight(src_weight.unwrap_or(1.0)));
        }
    }

    for r_slot in 0..nrows {
        let was_basic = if r_slot < copy_rows {
            u32::try_from(r_slot)
                .ok()
                .and_then(|r| state.snapshot.row_status_at(r))
                == Some(simplex_basis::Status::Basic)
        } else {
            false
        };
        let src_weight = if was_basic {
            let weight = src_weights.get(src_basic_idx).copied();
            src_basic_idx = src_basic_idx.saturating_add(1);
            weight
        } else {
            None
        };
        if statuses.get(ncols.saturating_add(r_slot)).copied() == Some(simplex_basis::Status::Basic)
        {
            adapted.push(sanitize_dse_weight(src_weight.unwrap_or(1.0)));
        }
    }

    (adapted.len() == nrows).then_some(adapted)
}

/// Terminal dual outcome carried by a settled auxiliary LP solve.
#[non_exhaustive]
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
        let cut_basis = lp1.capture_basis(policy::Switch::On);

        // Adapting cut-carrying basis onto base session preserves weights and skips reweighing.
        let before_updates = lp2.counters().touched.linear.update;
        lp2.load_basis_or_adapt(&cut_basis).unwrap();
        assert_eq!(lp2.counters().touched.linear.update, before_updates);
        let loaded_on_base = lp2.capture_basis(policy::Switch::On);
        assert_eq!(loaded_on_base.footprint().1, 1);

        assert!(matches!(
            lp2.solve(req, None, &mut clk).unwrap(),
            session::LpOutcome::Optimal { .. }
        ));
        let base_basis = lp2.capture_basis(policy::Switch::On);

        // Adapting base basis onto cut-augmented session also preserves weights without reweighing.
        let before_updates_1 = lp1.counters().touched.linear.update;
        lp1.load_basis_or_adapt(&base_basis).unwrap();
        assert_eq!(lp1.counters().touched.linear.update, before_updates_1);
        let loaded_on_cut = lp1.capture_basis(policy::Switch::On);
        assert_eq!(loaded_on_cut.footprint().1, 2);

        // Dropping weights via Switch::Off omits retained weights cleanly.
        let dropped = lp1.capture_basis(policy::Switch::Off);
        assert_eq!(dropped.footprint().1, 0);
        let lowered = direct::lower_problem(&prob).unwrap();
        assert!(matches!(
            basis::apply_or_adapt(&dropped, &lowered, &mut {
                milp_simplex::session::Session::new(
                    std::sync::Arc::clone(&lowered.simplex_model),
                    lp_pol.to_simplex_policy(),
                )
            }),
            Ok(())
        ));
    }
}
