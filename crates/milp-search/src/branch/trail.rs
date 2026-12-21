//! Node-level reversible domain trail wrapping [`milp_model::kernel::trail::Trail`] with
//! exact-vs-steering origin metadata, symmetry taint bits, and pending bound delta records.

use milp_core::domain;
use milp_core::problem::{self, column, objective};
use milp_core::space::validity;
use milp_model::kernel::{model, trail as kernel_trail};
use milp_model::lp_bridge::session;

use crate::branch;

/// Whether an active variable bound rests on exact deduction or finite steering limits.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BoxOrigin {
    /// Bound proved valid by problem definition, branching, exact propagation, or exact LP cuts.
    #[default]
    Exact,
    /// Steering-only bound introduced on a free variable side or non-certified reduction.
    Steered,
}

/// Origin category for global or search-node bound tightenings applied to the trail.
#[non_exhaustive]
#[expect(dead_code, reason = "retained fixing-origin contract enum")]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FixingOrigin {
    /// Root relaxation or branching-node reduced-cost domain tightening.
    ReducedCost,
    /// Global unary conflict clause.
    GlobalClause,
    /// Static orbitopal or lexicographic symmetry breaking.
    SymmetryOrder,
    /// Dynamic orbital symmetry stabilization along the search path.
    SymmetryDynamic,
}

impl FixingOrigin {
    /// Returns whether this origin introduces subtree/orbital symmetry taint.
    #[expect(dead_code, reason = "retained fixing-origin helper")]
    #[must_use]
    pub const fn is_symmetry_tainted(self) -> bool {
        matches!(self, Self::SymmetryOrder | Self::SymmetryDynamic)
    }

    /// Maps into [`kernel_trail::TrailReason`] for unified conflict analysis.
    #[expect(dead_code, reason = "retained fixing-origin helper")]
    #[must_use]
    pub const fn to_trail_reason(
        self,
        active_level: objective::LevelId,
    ) -> kernel_trail::TrailReason {
        match self {
            Self::ReducedCost => kernel_trail::TrailReason::ObjectiveCutoff {
                level: active_level,
            },
            Self::GlobalClause | Self::SymmetryOrder | Self::SymmetryDynamic => {
                kernel_trail::TrailReason::Decision
            }
        }
    }
}

/// Serializable domain delta applied when descending from a parent node to a child node.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PendingBoundDelta {
    /// Target column identifier.
    pub column: column::Id,
    /// Bound side (`Lower` or `Upper`) tightened at the child step.
    pub side: domain::Side,
    /// Exact integer bound endpoint.
    pub value: i64,
    /// Exactness classification of the bound change.
    pub origin: BoxOrigin,
    /// Decision depth at which this delta is pushed (`None` infers depth during replay).
    pub depth: Option<u32>,
    /// Whether the opposite sibling subtree at this branching decision has been closed.
    pub sibling_explored: bool,
}

impl PendingBoundDelta {
    /// Creates an exact pending bound delta with optional explicit depth.
    #[must_use]
    pub const fn new(
        column: column::Id,
        side: domain::Side,
        value: i64,
        origin: BoxOrigin,
    ) -> Self {
        Self {
            column,
            side,
            value,
            origin,
            depth: None,
            sibling_explored: false,
        }
    }

    /// Attaches explicit replay depth to this bound delta.
    #[must_use]
    pub const fn with_depth(mut self, depth: u32) -> Self {
        self.depth = Some(depth);
        self
    }

    /// Records whether the sibling subtree opposite this decision delta has been closed.
    #[expect(dead_code, reason = "retained bound-delta builder")]
    #[must_use]
    pub const fn with_sibling_explored(mut self, sibling_explored: bool) -> Self {
        self.sibling_explored = sibling_explored;
        self
    }

    /// Resolves effective depth given delta index `idx`, running `prev_depth`, and target `node_depth`.
    #[must_use]
    pub fn resolved_depth(self, idx: usize, prev_depth: u32, node_depth: u32) -> u32 {
        match self.depth {
            Some(d) => d.min(node_depth),
            None if node_depth == 0 => 0,
            None => prev_depth.max(
                u32::try_from(idx.saturating_add(1))
                    .unwrap_or(node_depth)
                    .min(node_depth),
            ),
        }
    }
}

/// Returns `(idx, column, side, value)` for the decision delta at `depth` when it is a binary
/// split (`Upper 0` or `Lower 1`).
#[must_use]
pub fn binary_decision_at_depth(
    deltas: &[PendingBoundDelta],
    depth: u32,
) -> Option<(usize, column::Id, domain::Side, i64)> {
    let mut prev_depth = 0_u32;
    let mut found = None;
    for (idx, &delta) in deltas.iter().enumerate() {
        let target_depth = delta.resolved_depth(idx, prev_depth, depth);
        let is_decision = target_depth > prev_depth;
        prev_depth = target_depth;
        if is_decision && target_depth == depth {
            let is_binary_split = matches!(
                (delta.side, delta.value),
                (domain::Side::Upper, 0) | (domain::Side::Lower, 1)
            );
            found = is_binary_split.then_some((idx, delta.column, delta.side, delta.value));
        }
    }
    found
}

/// Marks the opposite binary decision delta in `sibling_deltas` as having an explored sibling
/// subtree when `closed_deltas` closed at `depth`.
pub fn mark_opposite_binary_sibling_explored(
    closed_deltas: &[PendingBoundDelta],
    sibling_deltas: &mut [PendingBoundDelta],
    depth: u32,
) -> bool {
    let Some((_, col, side, _)) = binary_decision_at_depth(closed_deltas, depth) else {
        return false;
    };
    let Some((sib_idx, sib_col, sib_side, _)) = binary_decision_at_depth(sibling_deltas, depth)
    else {
        return false;
    };
    if sib_col != col || sib_side != side.other() {
        return false;
    }
    if let Some(delta) = sibling_deltas.get_mut(sib_idx) {
        delta.sibling_explored = true;
        return true;
    }
    false
}

/// Rollback snapshot pairing a [`kernel_trail::TrailMark`] with node-origin/taint undo length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BranchTrailMark {
    kernel_mark: kernel_trail::TrailMark,
    meta_len: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct SideMeta {
    origin: BoxOrigin,
    sym_tainted: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ColSideMeta {
    lower: SideMeta,
    upper: SideMeta,
}

#[derive(Clone, Copy, Debug)]
struct MetaUndo {
    col_slot: usize,
    side: domain::Side,
    previous: SideMeta,
}

/// Reversible branch-and-bound domain trail delegating core interval mechanics to
/// [`kernel_trail::Trail`] while tracking bound exactness origins and symmetry taint.
#[derive(Clone, Debug)]
pub struct BranchTrail {
    inner: kernel_trail::Trail,
    col_meta: Vec<ColSideMeta>,
    meta_undo: Vec<MetaUndo>,
    #[expect(dead_code, reason = "retained root validity anchor on trail")]
    base_validity: validity::Validity,
}

impl BranchTrail {
    /// Initializes a root trail from a lowered canonical [`model::Model`].
    #[must_use]
    pub fn from_model(km: &model::Model, base_validity: validity::Validity) -> Self {
        let col_meta = km
            .columns()
            .iter()
            .map(|c| {
                let lo_origin = if c.lower.is_free() {
                    BoxOrigin::Steered
                } else {
                    BoxOrigin::Exact
                };
                let hi_origin = if c.upper.is_free() {
                    BoxOrigin::Steered
                } else {
                    BoxOrigin::Exact
                };

                ColSideMeta {
                    lower: SideMeta {
                        origin: lo_origin,
                        sym_tainted: false,
                    },
                    upper: SideMeta {
                        origin: hi_origin,
                        sym_tainted: false,
                    },
                }
            })
            .collect();

        Self {
            inner: kernel_trail::Trail::from_model(km),
            col_meta,
            meta_undo: Vec::new(),
            base_validity,
        }
    }

    /// Initializes a root trail directly from a [`problem::Problem`].
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "test compatibility entry point")
    )]
    pub fn from_problem(prob: &problem::Problem) -> Result<Self, model::ModelError> {
        let km = model::Model::from_problem(prob)?;

        Ok(Self::from_model(&km, prob.validity()))
    }

    /// Borrows the underlying [`kernel_trail::Trail`].
    #[must_use]
    pub const fn kernel(&self) -> &kernel_trail::Trail {
        &self.inner
    }

    /// Mutably borrows the underlying [`kernel_trail::Trail`].
    #[must_use]
    pub fn kernel_mut(&mut self) -> &mut kernel_trail::Trail {
        &mut self.inner
    }

    /// Returns the root [`validity::Validity`] anchored to this trail.
    #[expect(dead_code, reason = "retained trail validity accessor")]
    #[must_use]
    pub const fn base_validity(&self) -> validity::Validity {
        self.base_validity
    }

    /// Current decision level depth (`0` at root).
    #[must_use]
    pub const fn depth(&self) -> u32 {
        self.inner.depth()
    }

    /// Number of columns tracked.
    #[must_use]
    pub fn num_cols(&self) -> usize {
        self.inner.num_cols()
    }

    /// Active column interval for `column`, if valid.
    #[must_use]
    pub fn box_of(&self, column: column::Id) -> Option<kernel_trail::ColBox> {
        self.inner.box_of(column)
    }

    /// Returns finite steered/exact [`domain::Bounds`] for `column`, placing free endpoints at `±BOUND_LIMIT`.
    #[must_use]
    pub fn bounds(&self, column: column::Id) -> Option<domain::Bounds> {
        let cbox = self.inner.box_of(column)?;

        domain::Bounds::steered(cbox.lower, cbox.upper).ok()
    }

    /// Returns all active intervals as finite `(lower, upper)` pairs in column slot order.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "test compatibility entry point")
    )]
    #[must_use]
    pub fn all_finite_bounds(&self) -> Vec<(i64, i64)> {
        self.inner
            .boxes()
            .iter()
            .map(|cb| {
                let lo = cb.lower.finite().unwrap_or(-domain::BOUND_LIMIT);
                let hi = cb.upper.finite().unwrap_or(domain::BOUND_LIMIT);
                (lo, hi)
            })
            .collect()
    }

    /// Returns whether `(column, side)` carries [`BoxOrigin::Steered`] or [`BoxOrigin::Exact`].
    #[must_use]
    pub fn origin_of(&self, column: column::Id, side: domain::Side) -> BoxOrigin {
        let Some(meta) = self.col_meta.get(column.slot()) else {
            return BoxOrigin::Exact;
        };
        match side {
            domain::Side::Lower => meta.lower.origin,
            domain::Side::Upper => meta.upper.origin,
        }
    }

    /// Returns `true` if `(column, side)` was tightened via a symmetry-breaking rule.
    #[must_use]
    pub fn is_sym_tainted(&self, column: column::Id, side: domain::Side) -> bool {
        let Some(meta) = self.col_meta.get(column.slot()) else {
            return false;
        };
        match side {
            domain::Side::Lower => meta.lower.sym_tainted,
            domain::Side::Upper => meta.upper.sym_tainted,
        }
    }

    /// Captures a rollback checkpoint synchronizing kernel and metadata stacks.
    #[must_use]
    pub fn mark(&self) -> BranchTrailMark {
        BranchTrailMark {
            kernel_mark: self.inner.mark(),
            meta_len: self.meta_undo.len(),
        }
    }

    /// Pushes a new branching decision level onto the trail.
    pub fn push_decision(
        &mut self,
        literal: kernel_trail::Literal,
        origin: BoxOrigin,
    ) -> Result<kernel_trail::TightenOutcome, kernel_trail::TrailError> {
        let outcome = self.inner.push_decision(literal)?;
        if outcome == kernel_trail::TightenOutcome::Tightened {
            self.record_side_meta(literal.column, literal.side, origin, false);
        }

        Ok(outcome)
    }

    /// Applies a deduced or global domain tightening with origin and symmetry-taint metadata.
    pub fn tighten(
        &mut self,
        column: column::Id,
        side: domain::Side,
        value: i64,
        reason: kernel_trail::TrailReason,
        origin: BoxOrigin,
        sym_taint: bool,
    ) -> Result<kernel_trail::TightenOutcome, kernel_trail::TrailError> {
        let outcome = self
            .inner
            .propagate(kernel_trail::Literal::new(column, side, value), reason)?;
        if outcome == kernel_trail::TightenOutcome::Tightened {
            self.record_side_meta(column, side, origin, sym_taint);
        }

        Ok(outcome)
    }

    /// Synchronizes metadata for newly pushed entries on `self.inner` (e.g., after kernel propagation).
    pub fn sync_propagated_entries_from(&mut self, start_entry_idx: usize, origin: BoxOrigin) {
        self.sync_propagated_entries_with_taint(start_entry_idx, origin, false);
    }

    /// Synchronizes metadata and symmetry-taint tracking for newly pushed entries on `self.inner`.
    pub fn sync_propagated_entries_with_taint(
        &mut self,
        start_entry_idx: usize,
        origin: BoxOrigin,
        sym_taint: bool,
    ) {
        let entries_len = self.inner.len();
        for idx in start_entry_idx..entries_len {
            let Some(entry) = self.inner.entries().get(idx).copied() else {
                continue;
            };
            self.record_side_meta(entry.column, entry.side, origin, sym_taint);
        }
    }

    /// Rolls back both the underlying kernel trail and side origin/symmetry metadata to `mark`.
    pub fn rollback_to(&mut self, mark: BranchTrailMark) {
        self.inner.rollback_to(mark.kernel_mark);
        while self.meta_undo.len() > mark.meta_len {
            let Some(undo) = self.meta_undo.pop() else {
                break;
            };
            if let Some(cm) = self.col_meta.get_mut(undo.col_slot) {
                match undo.side {
                    domain::Side::Lower => cm.lower = undo.previous,
                    domain::Side::Upper => cm.upper = undo.previous,
                }
            }
        }
    }

    fn record_side_meta(
        &mut self,
        column: column::Id,
        side: domain::Side,
        origin: BoxOrigin,
        sym_taint: bool,
    ) {
        let slot = column.slot();
        let Some(cm) = self.col_meta.get_mut(slot) else {
            return;
        };
        let target = match side {
            domain::Side::Lower => &mut cm.lower,
            domain::Side::Upper => &mut cm.upper,
        };
        let previous = *target;
        self.meta_undo.push(MetaUndo {
            col_slot: slot,
            side,
            previous,
        });
        target.origin = origin;
        target.sym_tainted = target.sym_tainted || sym_taint;
    }
}

/// Applies a single bound tightening onto both `trail` and `lp`, returning `Ok(false)` on conflict.
pub fn tighten_trail_and_lp(
    trail: &mut BranchTrail,
    lp: &mut session::LpSession,
    tightenings_metric: &mut u64,
    change: (column::Id, domain::Side, i64),
    reason: kernel_trail::TrailReason,
    origin: BoxOrigin,
) -> Result<bool, branch::BranchError> {
    let (col, side, val) = change;
    let out = trail
        .tighten(col, side, val, reason, origin, false)
        .map_err(|_| branch::BranchError::InvalidDomainBound {
            col,
            lower: val,
            upper: val,
        })?;
    if out == kernel_trail::TightenOutcome::Conflict {
        return Ok(false);
    }
    if out == kernel_trail::TightenOutcome::Tightened {
        *tightenings_metric = tightenings_metric.saturating_add(1);
        if lp_would_cross(lp, col, side, val) {
            return Ok(false);
        }
        let _ = lp
            .tighten_column(col, side, val)
            .map_err(branch::BranchError::Session)?;
    }

    Ok(true)
}

/// Mirrors newly appended kernel trail entries starting at `start_idx` onto active `lp` bounds.
pub fn sync_trail_entries_to_lp(
    trail: &BranchTrail,
    start_idx: usize,
    lp: &mut session::LpSession,
    tightenings_metric: &mut u64,
) -> Result<bool, branch::BranchError> {
    let new_len = trail.kernel().len();
    for idx in start_idx..new_len {
        let Some(entry) = trail.kernel().entries().get(idx).copied() else {
            continue;
        };
        *tightenings_metric = tightenings_metric.saturating_add(1);
        if lp_would_cross(lp, entry.column, entry.side, entry.applied) {
            return Ok(false);
        }
        let _ = lp
            .tighten_column(entry.column, entry.side, entry.applied)
            .map_err(branch::BranchError::Session)?;
    }

    Ok(true)
}

fn lp_would_cross(lp: &session::LpSession, col: column::Id, side: domain::Side, val: i64) -> bool {
    lp.column_bounds(col).is_some_and(|cur| match side {
        domain::Side::Lower => val > cur.upper(),
        domain::Side::Upper => val < cur.lower(),
    })
}

#[cfg(test)]
mod tests {
    use milp_core::domain;
    use milp_core::problem::{builder, column, objective};
    use milp_model::kernel::trail as kernel_trail;

    use crate::branch::trail;

    #[test]
    fn branch_trail_rolls_back_origins_and_symmetry_taint_cleanly() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_integer(0, 10).unwrap();
        let x1 = mb
            .add_column(
                column::Column::sided(
                    column::Side::Free,
                    column::Side::Finite(5),
                    column::Integrality::Continuous,
                )
                .unwrap(),
            )
            .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();

        let mut tr = trail::BranchTrail::from_problem(&prob).unwrap();
        assert_eq!(
            tr.origin_of(x0, domain::Side::Lower),
            trail::BoxOrigin::Exact
        );
        assert_eq!(
            tr.origin_of(x1, domain::Side::Lower),
            trail::BoxOrigin::Steered
        );
        assert_eq!(
            tr.origin_of(x1, domain::Side::Upper),
            trail::BoxOrigin::Exact
        );
        assert!(!tr.is_sym_tainted(x0, domain::Side::Upper));

        let mark = tr.mark();
        let _ = tr
            .push_decision(kernel_trail::Literal::lower(x0, 3), trail::BoxOrigin::Exact)
            .unwrap();
        let _ = tr
            .tighten(
                x0,
                domain::Side::Upper,
                7,
                kernel_trail::TrailReason::Decision,
                trail::BoxOrigin::Exact,
                true,
            )
            .unwrap();
        assert_eq!(tr.bounds(x0), Some(domain::Bounds::new(3, 7).unwrap()));
        assert!(tr.is_sym_tainted(x0, domain::Side::Upper));
        assert_eq!(tr.depth(), 1);

        tr.rollback_to(mark);
        assert_eq!(tr.bounds(x0), Some(domain::Bounds::new(0, 10).unwrap()));
        assert!(!tr.is_sym_tainted(x0, domain::Side::Upper));
        assert_eq!(tr.depth(), 0);
    }
}
