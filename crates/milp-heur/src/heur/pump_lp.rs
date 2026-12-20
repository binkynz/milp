//! Warm-started dual-simplex projection LP driver for the feasibility pump.
//!
//! Uses `lp_bridge::direct::lower_kernel_model` paired with persistent
//! [`simplex_session::Session`] objective replacement so feasibility-pump
//! L1-distance projection LPs preserve their simplex basis, factorization, and
//! steepest-edge weights across pump rounds while honoring [`clock::DetClock`].

use std::sync::Arc;

use milp_core::{clock, domain, problem};
use milp_model::kernel::{model, structure};
use milp_model::lp_bridge::{basis, direct, session};
use milp_model::policy;
use milp_simplex::session::snapshot as simplex_snapshot;
use milp_simplex::{
    bound, model as simplex_model, policy as simplex_policy, session as simplex_session, solve,
};

use crate::heur;
use crate::heur::verify;

/// Scale factor multiplying fractional projection coefficients into `i64`
/// objective terms (`10_000` provides smooth sub-percent EMA blending).
const PROJ_WEIGHT_SCALE: f64 = 10_000.0;

#[derive(Clone, Copy, Debug)]
struct InteriorPair {
    target_col: simplex_model::column::Id,
    dist_col: simplex_model::column::Id,
}

struct InteriorSession {
    orig_col_map: Vec<simplex_model::column::Id>,
    pairs: Vec<Option<InteriorPair>>,
    simplex: Box<simplex_session::Session>,
}

/// Persistent warm-started dual-simplex projection LP engine.
pub struct ProjectionLp {
    lowered: Arc<direct::LoweredModel>,
    simplex: Box<simplex_session::Session>,
    interior: Option<Box<InteriorSession>>,
    lp_policy: policy::LpBridgePolicy,
    projection_work_cap: Option<clock::QuantizedCap>,
}

impl ProjectionLp {
    /// Lowers `km` once and initializes a persistent dual simplex session.
    pub fn new(
        km: &model::Model,
        lp_policy: policy::LpBridgePolicy,
    ) -> Result<Self, heur::HeurError> {
        let lowered = Arc::new(direct::lower_kernel_model(km)?);

        Ok(Self::from_lowered(lowered, lp_policy))
    }

    /// Initializes a persistent dual simplex session reusing a pre-lowered LP model.
    #[must_use]
    pub fn from_lowered(
        lowered: Arc<direct::LoweredModel>,
        lp_policy: policy::LpBridgePolicy,
    ) -> Self {
        let simplex = Box::new(simplex_session::Session::new(
            Arc::clone(&lowered.simplex_model),
            projection_simplex_policy(lp_policy, true),
        ));

        Self {
            lowered,
            simplex,
            interior: None,
            lp_policy,
            projection_work_cap: None,
        }
    }

    /// Sets the deterministic per-projection LP work cap.
    pub(crate) const fn set_projection_work_cap(&mut self, cap: clock::QuantizedCap) {
        self.projection_work_cap = Some(cap);
    }

    /// Switches the active original objective on the projection LP session to `obj_slot`.
    pub(crate) fn activate_objective(&mut self, obj_slot: usize) -> Result<(), heur::HeurError> {
        let oid = self
            .lowered
            .objective_ids
            .get(obj_slot)
            .copied()
            .ok_or(session::SessionError::InvalidObjective { slot: obj_slot })?;
        self.simplex.activate(oid).map_err(|_| {
            heur::HeurError::from(session::SessionError::InvalidObjective { slot: obj_slot })
        })?;

        Ok(())
    }

    /// Attempts to install `state` onto the underlying projection simplex session.
    pub fn load_basis(&mut self, state: &basis::BasisState) {
        let _ = state.apply(&mut self.simplex);
    }

    /// Attempts to install or adapt `state` onto the underlying projection simplex session.
    pub fn load_basis_or_adapt(&mut self, state: &basis::BasisState) {
        let _ = basis::apply_or_adapt(state, &self.lowered, &mut self.simplex);
    }

    /// Captures a reversible simplex trail mark before fixing Stage-A columns.
    pub fn mark(&self) -> simplex_session::trail::Mark {
        self.simplex.mark()
    }

    /// Rewinds simplex column bounds back to `mark`.
    pub fn undo(&mut self, mark: simplex_session::trail::Mark) {
        let _ = self.simplex.undo(mark);
    }

    /// Fixes MIP column `col` permanently within the current mark scope.
    pub fn fix_column(&mut self, col: problem::column::Id, val: i64) {
        if let Some(&sid) = self.lowered.col_map.get(col.slot()) {
            let low = self.simplex.tighten(sid, domain::Side::Lower, val);
            let high = self.simplex.tighten(sid, domain::Side::Upper, val);
            if matches!(low, Ok(bound::Tightened::Applied))
                || matches!(high, Ok(bound::Tightened::Applied))
            {
                // Bound tightenings can introduce primal infeasibility, so let Auto/Strict
                // recover via dual until the next optimal projection solve restores Primal.
                self.simplex.set_method(simplex_policy::Method::Auto);
            }
        }
        if let Some(ref mut interior) = self.interior
            && let Some(&sid) = interior.orig_col_map.get(col.slot())
        {
            let _ = interior.simplex.tighten(sid, domain::Side::Lower, val);
            let _ = interior.simplex.tighten(sid, domain::Side::Upper, val);
        }
    }

    /// Solves the original primary relaxation LP once to obtain a warm starting iterate.
    pub fn solve_original(
        &mut self,
        max_pivots: u32,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<Option<Vec<f64>>, heur::HeurError> {
        let req = solve::Request::new(
            solve::Budget::new(solve::Pivots::new(max_pivots.max(1)))
                .with_work(self.lp_policy.node_work_cap.as_cap()),
        )
        .with_bound(solve::Bound::SteeringOnly);

        let cancel_flag = cancel.map(clock::CancelToken::as_atomic);
        let out = self
            .simplex
            .solve_with_clock(req, cancel_flag, clock)
            .map_err(direct::DirectError::from)?;
        let action = classify_outcome(&self.lowered.col_map, out);

        Ok(finish_primal_extract(
            &self.lowered.col_map,
            &self.simplex,
            action,
        ))
    }

    /// Replaces the active objective with a convex blend `(1 - alpha) * L1_dist(x, target)`
    /// plus `alpha * normalized_orig_obj` over `active_mask` and solves warm-started.
    ///
    /// Bounded non-binary integer columns with strictly interior targets use auxiliary
    /// epigraph variables `d_j >= x_j - t_j`, `d_j >= t_j - x_j` so interior targets
    /// receive exact L1 centering gradients rather than zero slopes or box-extreme pushes.
    pub fn solve_projection(
        &mut self,
        proj: ProjectionObjective<'_>,
        max_pivots: u32,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<Option<Vec<f64>>, heur::HeurError> {
        let alpha = (f64::from(proj.alpha_ppm.min(1_000)) / 1_000.0).clamp(0.0, 1.0);
        let dist_w = 1.0 - alpha;
        let safe_norm = if proj.obj_norm > 1e-9 {
            proj.obj_norm
        } else {
            1.0
        };
        let obj_lo = domain::Endpoint::Finite(-1_000_000_000);
        let obj_hi = domain::Endpoint::Finite(1_000_000_000);

        let has_active_bounded_non_bin =
            proj.km
                .columns()
                .iter()
                .enumerate()
                .any(|(col_slot, spec)| {
                    proj.active_mask.get(col_slot).copied().unwrap_or(false)
                        && is_bounded_non_binary_int(spec)
                });
        let needs_interior = dist_w > 0.0
            && proj
                .km
                .columns()
                .iter()
                .enumerate()
                .any(|(col_slot, spec)| {
                    if !proj.active_mask.get(col_slot).copied().unwrap_or(false)
                        || !is_bounded_non_binary_int(spec)
                        || is_one_sided_lock(proj.locks, spec.id)
                    {
                        return false;
                    }
                    let t_v = proj.target.get(col_slot).copied().unwrap_or(0);
                    match (spec.lower.finite(), spec.upper.finite()) {
                        (Some(lo), Some(hi)) => lo < t_v && t_v < hi,
                        _ => false,
                    }
                });

        if needs_interior && self.interior.is_none() {
            self.interior = build_interior_session(
                proj.km,
                self.lp_policy,
                &self.simplex,
                proj.target,
                proj.prev_lp,
                clock,
            )?;
        }

        if has_active_bounded_non_bin && let Some(ref mut interior) = self.interior {
            let mark = interior.simplex.mark();
            let mut terms: Vec<(simplex_model::column::Id, i64)> =
                Vec::with_capacity(interior.orig_col_map.len().saturating_mul(2));

            for (col_slot, spec) in proj.km.columns().iter().enumerate() {
                let Some(&sid) = interior.orig_col_map.get(col_slot) else {
                    continue;
                };
                let orig_c = proj.obj_coeffs.get(col_slot).copied().unwrap_or(0.0);
                let mut coeff_f = alpha * (orig_c / safe_norm) * PROJ_WEIGHT_SCALE;
                let active = proj.active_mask.get(col_slot).copied().unwrap_or(false);
                let is_active_int = is_l1_active_int(spec, active, proj.locks, dist_w);
                let t_v = verify::clamp_i64_to_box(
                    spec.lower,
                    spec.upper,
                    proj.target.get(col_slot).copied().unwrap_or(0),
                );

                if let Some(pair) = interior.pairs.get(col_slot).copied().flatten() {
                    if interior
                        .simplex
                        .tighten(pair.target_col, domain::Side::Lower, t_v)
                        .is_err()
                        || interior
                            .simplex
                            .tighten(pair.target_col, domain::Side::Upper, t_v)
                            .is_err()
                    {
                        let _ = interior.simplex.undo(mark);
                        return Ok(None);
                    }
                    if is_active_int {
                        match (spec.lower.finite(), spec.upper.finite()) {
                            (Some(lo), Some(hi)) if lo >= hi => {}
                            (Some(lo), _) if t_v <= lo => {
                                coeff_f += dist_w * PROJ_WEIGHT_SCALE;
                            }
                            (_, Some(hi)) if t_v >= hi => {
                                coeff_f -= dist_w * PROJ_WEIGHT_SCALE;
                            }
                            _ => {
                                let d_coeff = verify::round_f64_in_box(
                                    obj_lo,
                                    obj_hi,
                                    dist_w * PROJ_WEIGHT_SCALE,
                                );
                                if d_coeff != 0 {
                                    terms.push((pair.dist_col, d_coeff));
                                }
                            }
                        }
                    }
                } else if is_active_int {
                    coeff_f += dist_w
                        * linear_orientation(spec, t_v, proj.prev_lp.get(col_slot).copied())
                        * PROJ_WEIGHT_SCALE;
                }

                let clamped = verify::round_f64_in_box(obj_lo, obj_hi, coeff_f);
                if clamped != 0 {
                    terms.push((sid, clamped));
                }
            }

            let simplex_terms = simplex_model::term::Terms::from_values(terms)
                .map_err(direct::DirectError::from)?;
            if interior.simplex.replace_objective(simplex_terms).is_err() {
                let _ = interior.simplex.undo(mark);
                return Ok(None);
            }

            let req =
                projection_solve_request(max_pivots, self.lp_policy, self.projection_work_cap);
            let cancel_flag = cancel.map(clock::CancelToken::as_atomic);
            let out = interior
                .simplex
                .solve_with_clock(req, cancel_flag, clock)
                .map_err(direct::DirectError::from)?;
            let action = classify_outcome(&interior.orig_col_map, out);
            let res = finish_primal_extract(&interior.orig_col_map, &interior.simplex, action);
            let _ = interior.simplex.undo(mark);

            return Ok(res);
        }

        let mut terms: Vec<(simplex_model::column::Id, i64)> =
            Vec::with_capacity(self.lowered.col_map.len());

        for (col_slot, spec) in proj.km.columns().iter().enumerate() {
            let Some(&sid) = self.lowered.col_map.get(col_slot) else {
                continue;
            };
            let orig_c = proj.obj_coeffs.get(col_slot).copied().unwrap_or(0.0);
            let mut coeff_f = alpha * (orig_c / safe_norm) * PROJ_WEIGHT_SCALE;

            let active = proj.active_mask.get(col_slot).copied().unwrap_or(false);
            let is_active_int = is_l1_active_int(spec, active, proj.locks, dist_w);
            if is_active_int {
                let t_v = proj.target.get(col_slot).copied().unwrap_or(0);
                coeff_f += dist_w
                    * linear_orientation(spec, t_v, proj.prev_lp.get(col_slot).copied())
                    * PROJ_WEIGHT_SCALE;
            }

            let clamped = verify::round_f64_in_box(obj_lo, obj_hi, coeff_f);
            if clamped != 0 {
                terms.push((sid, clamped));
            }
        }

        let simplex_terms =
            simplex_model::term::Terms::from_values(terms).map_err(direct::DirectError::from)?;
        if self.simplex.replace_objective(simplex_terms).is_err() {
            return Ok(None);
        }

        let req = projection_solve_request(max_pivots, self.lp_policy, self.projection_work_cap);
        let cancel_flag = cancel.map(clock::CancelToken::as_atomic);
        let out = self
            .simplex
            .solve_with_clock(req, cancel_flag, clock)
            .map_err(direct::DirectError::from)?;
        let is_opt = matches!(out, solve::Outcome::Optimal(_));
        let action = classify_outcome(&self.lowered.col_map, out);
        if is_opt {
            self.simplex.set_method(simplex_policy::Method::Primal);
        }

        Ok(finish_primal_extract(
            &self.lowered.col_map,
            &self.simplex,
            action,
        ))
    }
}

fn projection_simplex_policy(
    lp_policy: policy::LpBridgePolicy,
    objective_only: bool,
) -> simplex_policy::SimplexPolicy {
    let mut simplex = lp_policy.to_simplex_policy();
    simplex.warm_method = simplex_policy::WarmMethod::Strict;
    if objective_only {
        simplex.method = simplex_policy::Method::Primal;
    }
    simplex
}

fn is_l1_active_int(
    spec: &model::ColumnSpec,
    active: bool,
    locks: Option<&structure::LockTable>,
    dist_w: f64,
) -> bool {
    spec.integrality == problem::column::Integrality::Integer
        && active
        && dist_w > 0.0
        && (spec.binary || !is_one_sided_lock(locks, spec.id))
}

fn is_one_sided_lock(locks: Option<&structure::LockTable>, id: problem::column::Id) -> bool {
    locks.is_some_and(|table| {
        let lc = table.get(id);
        (lc.down == 0) != (lc.up == 0)
    })
}

fn projection_solve_request(
    max_pivots: u32,
    lp_policy: policy::LpBridgePolicy,
    work_cap: Option<clock::QuantizedCap>,
) -> solve::Request {
    let default_cap =
        clock::QuantizedCap::from_sub_ticks(clock::DetClock::work_units_to_sub_ticks(262_144))
            .min(lp_policy.node_work_cap.as_cap());
    let cap = work_cap
        .unwrap_or(default_cap)
        .min(lp_policy.node_work_cap.as_cap());

    solve::Request::new(solve::Budget::new(solve::Pivots::new(max_pivots.max(1))).with_work(cap))
        .with_bound(solve::Bound::SteeringOnly)
}

fn is_bounded_non_binary_int(spec: &model::ColumnSpec) -> bool {
    if spec.integrality != problem::column::Integrality::Integer || spec.binary {
        return false;
    }
    match (spec.lower.finite(), spec.upper.finite()) {
        (Some(lo), Some(hi)) if lo < hi && !(lo >= 0 && hi <= 1) => hi
            .checked_sub(lo)
            .is_some_and(|span| span > 1 && span <= domain::BOUND_LIMIT / 2),
        _ => false,
    }
}

fn linear_orientation(spec: &model::ColumnSpec, t_v: i64, prev_lp: Option<f64>) -> f64 {
    match (spec.lower.finite(), spec.upper.finite()) {
        (Some(lo), Some(hi)) if lo >= hi => 0.0,
        (Some(lo), _) if t_v <= lo => 1.0,
        (_, Some(hi)) if t_v >= hi => -1.0,
        _ => {
            let lp_v = prev_lp.unwrap_or(t_v as f64);
            if lp_v > (t_v as f64) + 1e-6 {
                1.0
            } else if lp_v < (t_v as f64) - 1e-6 {
                -1.0
            } else {
                0.0
            }
        }
    }
}

fn side_role(ep: domain::Endpoint) -> simplex_model::column::SideRole {
    match ep {
        domain::Endpoint::Finite(_) => simplex_model::column::SideRole::Owned,
        domain::Endpoint::Free => simplex_model::column::SideRole::Steering,
    }
}

#[inline(never)]
fn build_interior_session(
    km: &model::Model,
    lp_policy: policy::LpBridgePolicy,
    base_simplex: &simplex_session::Session,
    target: &[i64],
    prev_lp: &[f64],
    clock: &mut clock::DetClock,
) -> Result<Option<Box<InteriorSession>>, heur::HeurError> {
    if clock.is_frame_expired() {
        return Ok(None);
    }
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(km.num_cols().saturating_mul(2).div_ceil(8).max(1)).unwrap_or(1),
    );
    let mut pb = simplex_model::builder::Builder::new();
    let mut orig_col_map = Vec::with_capacity(km.num_cols());
    for col_spec in km.columns() {
        let bounds = domain::Bounds::steered(col_spec.lower, col_spec.upper)
            .map_err(direct::DirectError::from)?;
        let steering = simplex_model::column::Steering::of(
            side_role(col_spec.lower),
            side_role(col_spec.upper),
        );
        let sid = pb
            .steered(bounds, steering)
            .map_err(direct::DirectError::from)?;
        orig_col_map.push(sid);
    }

    let mut pairs: Vec<Option<InteriorPair>> = vec![None; km.num_cols()];
    let mut active_pairs: Vec<(usize, InteriorPair)> = Vec::new();
    for (col_slot, col_spec) in km.columns().iter().enumerate() {
        if !is_bounded_non_binary_int(col_spec) {
            continue;
        }
        let (Some(lo), Some(hi)) = (col_spec.lower.finite(), col_spec.upper.finite()) else {
            continue;
        };
        let Some(span) = hi.checked_sub(lo) else {
            continue;
        };
        let t_bounds = domain::Bounds::new(lo, hi).map_err(direct::DirectError::from)?;
        let d_bounds = domain::Bounds::new(0, span).map_err(direct::DirectError::from)?;
        let Ok(target_col) = pb.steered(t_bounds, simplex_model::column::Steering::NONE) else {
            return Ok(None);
        };
        let Ok(dist_col) = pb.steered(d_bounds, simplex_model::column::Steering::NONE) else {
            return Ok(None);
        };
        let pair = InteriorPair {
            target_col,
            dist_col,
        };
        if let Some(slot_ref) = pairs.get_mut(col_slot) {
            *slot_ref = Some(pair);
        }
        active_pairs.push((col_slot, pair));
    }

    if active_pairs.is_empty() {
        return Ok(None);
    }

    let empty_terms =
        simplex_model::term::Terms::new(std::iter::empty()).map_err(direct::DirectError::from)?;
    let (mut ob, _) = pb
        .objective(empty_terms)
        .map_err(|rej| direct::DirectError::Builder { error: rej.error() })?;

    let mut row_scan_ops = 0_usize;
    let mut base_rows = 0_usize;
    for (row_slot, row_spec) in km.linear_rows().iter().enumerate() {
        let terms_slice = km.linear_terms(row_slot);
        if terms_slice.is_empty() {
            continue;
        }
        row_scan_ops = row_scan_ops.saturating_add(terms_slice.len().max(1));
        if row_scan_ops >= 64 {
            clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(row_scan_ops.div_ceil(8)).unwrap_or(1),
            );
            row_scan_ops = 0;
            if clock.is_frame_expired() {
                return Ok(None);
            }
        }
        let mapped = terms_slice.iter().filter_map(|term| {
            orig_col_map
                .get(term.column.slot())
                .copied()
                .map(|sid| (sid, term.coeff))
        });
        let terms =
            simplex_model::term::Terms::from_values(mapped).map_err(direct::DirectError::from)?;
        if terms.is_empty() {
            continue;
        }
        ob.row(terms, row_spec.range)
            .map_err(direct::DirectError::from)?;
        base_rows = base_rows.saturating_add(1);
    }

    for (card_slot, card_spec) in km.cardinalities().iter().enumerate() {
        let cols_slice = km.cardinality_columns(card_slot);
        if cols_slice.is_empty() {
            continue;
        }
        row_scan_ops = row_scan_ops.saturating_add(cols_slice.len().max(1));
        if row_scan_ops >= 64 {
            clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(row_scan_ops.div_ceil(8)).unwrap_or(1),
            );
            row_scan_ops = 0;
            if clock.is_frame_expired() {
                return Ok(None);
            }
        }
        let mapped = cols_slice.iter().filter_map(|col| {
            orig_col_map
                .get(col.slot())
                .copied()
                .map(|sid| (sid, 1_i64))
        });
        let terms =
            simplex_model::term::Terms::from_values(mapped).map_err(direct::DirectError::from)?;
        if terms.is_empty() {
            continue;
        }
        ob.row(terms, card_spec.sense.to_domain_range(card_spec.rhs))
            .map_err(direct::DirectError::from)?;
        base_rows = base_rows.saturating_add(1);
    }

    for &(col_slot, pair) in &active_pairs {
        let Some(&x_col) = orig_col_map.get(col_slot) else {
            continue;
        };
        let pos_terms = simplex_model::term::Terms::from_values([
            (pair.dist_col, 1_i64),
            (x_col, -1_i64),
            (pair.target_col, 1_i64),
        ])
        .map_err(direct::DirectError::from)?;
        if ob.row(pos_terms, domain::Range::AtLeast(0)).is_err() {
            return Ok(None);
        }
        let neg_terms = simplex_model::term::Terms::from_values([
            (pair.dist_col, 1_i64),
            (x_col, 1_i64),
            (pair.target_col, -1_i64),
        ])
        .map_err(direct::DirectError::from)?;
        if ob.row(neg_terms, domain::Range::AtLeast(0)).is_err() {
            return Ok(None);
        }
    }
    let rem_ops = row_scan_ops.saturating_add(active_pairs.len().saturating_mul(2));
    if rem_ops > 0 {
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(rem_ops.div_ceil(8).max(1)).unwrap_or(1),
        );
    }
    if clock.is_frame_expired() {
        return Ok(None);
    }

    let interior_model = Arc::new(ob.build());
    let mut int_simplex = simplex_session::Session::new(
        Arc::clone(&interior_model),
        projection_simplex_policy(lp_policy, false),
    );

    let base_snap = base_simplex.basis(simplex_snapshot::Weights::Drop);
    if usize::try_from(base_snap.columns()) == Ok(orig_col_map.len())
        && usize::try_from(base_snap.rows()) == Ok(base_rows)
    {
        let total = usize::try_from(interior_model.columns())
            .unwrap_or(0)
            .saturating_add(usize::try_from(interior_model.rows()).unwrap_or(0));
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(total.div_ceil(8).max(1)).unwrap_or(1),
        );
        let mut statuses = Vec::with_capacity(total);
        for c_idx in 0..orig_col_map.len() {
            let st = u32::try_from(c_idx)
                .ok()
                .and_then(|u| base_snap.column_status_at(u))
                .unwrap_or(simplex_snapshot::Status::Lower);
            statuses.push(st);
        }
        for _ in &active_pairs {
            statuses.push(simplex_snapshot::Status::Lower);
            statuses.push(simplex_snapshot::Status::Basic);
        }
        for r_idx in 0..base_rows {
            let st = u32::try_from(r_idx)
                .ok()
                .and_then(|u| base_snap.row_status_at(u))
                .unwrap_or(simplex_snapshot::Status::Basic);
            statuses.push(st);
        }
        for &(col_slot, _) in &active_pairs {
            let t_v = target.get(col_slot).copied().unwrap_or(0) as f64;
            let lp_v = prev_lp.get(col_slot).copied().unwrap_or(t_v);
            if lp_v >= t_v {
                statuses.push(simplex_snapshot::Status::Lower);
                statuses.push(simplex_snapshot::Status::Basic);
            } else {
                statuses.push(simplex_snapshot::Status::Basic);
                statuses.push(simplex_snapshot::Status::Lower);
            }
        }
        if let Ok(snap) = simplex_snapshot::Snapshot::from_statuses(&interior_model, &statuses) {
            let _ = int_simplex.load(&snap);
        }
    }

    Ok(Some(Box::new(InteriorSession {
        orig_col_map,
        pairs,
        simplex: Box::new(int_simplex),
    })))
}

/// Parameters describing one weighted L1-plus-objective projection LP solve.
#[non_exhaustive]
#[derive(Clone, Copy, Debug)]
pub struct ProjectionObjective<'a> {
    /// Canonical working kernel model.
    pub km: &'a model::Model,
    /// Current rounded integer target vector.
    pub target: &'a [i64],
    /// Previous LP relaxation iterate used to orient interior integer variables.
    pub prev_lp: &'a [f64],
    /// Boolean mask indicating which integer columns participate in the projection norm.
    pub active_mask: &'a [bool],
    /// Optional column lock table used to exclude one-sided-lock variables from L1 penalties.
    pub locks: Option<&'a structure::LockTable>,
    /// Blending weight on the normalized original objective in per-mille units (`0..=1_000`).
    pub alpha_ppm: u32,
    /// Dense original objective coefficients for the active objective level.
    pub obj_coeffs: &'a [f64],
    /// Euclidean norm of `obj_coeffs` for normalization.
    pub obj_norm: f64,
}

enum PrimalExtract {
    Ready(Vec<f64>),
    TryIterate,
    None,
}

fn classify_outcome(
    col_map: &[simplex_model::column::Id],
    out: solve::Outcome<'_>,
) -> PrimalExtract {
    match out {
        solve::Outcome::Optimal(view) => PrimalExtract::Ready(
            col_map
                .iter()
                .map(|&sid| view.value(sid).unwrap_or(0.0))
                .collect(),
        ),
        solve::Outcome::Unsolved(u) if !matches!(u.cause, solve::Cause::Cancelled) => {
            PrimalExtract::TryIterate
        }
        solve::Outcome::Infeasible(_)
        | solve::Outcome::Cutoff(_)
        | solve::Outcome::Unsolved(_)
        | _ => PrimalExtract::None,
    }
}

fn finish_primal_extract(
    col_map: &[simplex_model::column::Id],
    simplex: &simplex_session::Session,
    action: PrimalExtract,
) -> Option<Vec<f64>> {
    match action {
        PrimalExtract::Ready(vals) => Some(vals),
        PrimalExtract::TryIterate => {
            let iter = simplex.iterate()?;
            let mut vals = Vec::with_capacity(col_map.len());
            for &sid in col_map {
                let v = iter.value(sid)?;
                if !v.is_finite() {
                    return None;
                }
                vals.push(v);
            }

            Some(vals)
        }
        PrimalExtract::None => None,
    }
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, problem};
    use milp_model::kernel::model;
    use milp_model::policy;

    #[test]
    fn projection_lp_warm_replaces_objective_deterministically() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cover");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 5_i64), (x1, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut lp =
            super::ProjectionLp::new(&km, policy::LpBridgePolicy::default()).expect("lp init");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let orig = lp
            .solve_original(64, None, &mut clk)
            .expect("orig")
            .expect("opt");
        let proj = lp
            .solve_projection(
                super::ProjectionObjective {
                    km: &km,
                    target: &[1, 0],
                    prev_lp: &orig,
                    active_mask: &[true, true],
                    locks: None,
                    alpha_ppm: 0,
                    obj_coeffs: &[5.0, 1.0],
                    obj_norm: 5.1,
                },
                64,
                None,
                &mut clk,
            )
            .expect("proj")
            .expect("proj opt");
        assert!(proj.first().copied().unwrap_or(0.0) >= 0.9);
    }

    #[test]
    fn interior_l1_projection_centers_bounded_non_binary_integers() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_integer(0, 10).expect("x0");
        let x1 = b.add_integer(0, 10).expect("x1");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(8_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cover");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 5_i64), (x1, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut lp =
            super::ProjectionLp::new(&km, policy::LpBridgePolicy::default()).expect("lp init");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let _orig = lp
            .solve_original(64, None, &mut clk)
            .expect("orig")
            .expect("opt");

        // Target [3, 4] is strictly interior in [0, 10]; L1 projection onto x0 + x1 >= 8
        // must achieve L1 distance 1.0 (not push x0 -> 0 and x1 -> 10).
        let proj = lp
            .solve_projection(
                super::ProjectionObjective {
                    km: &km,
                    target: &[3, 4],
                    prev_lp: &[3.2, 3.8],
                    active_mask: &[true, true],
                    locks: None,
                    alpha_ppm: 0,
                    obj_coeffs: &[5.0, 1.0],
                    obj_norm: 5.1,
                },
                128,
                None,
                &mut clk,
            )
            .expect("proj")
            .expect("proj opt");
        let l1 = (proj.first().copied().unwrap_or(0.0) - 3.0).abs()
            + (proj.get(1).copied().unwrap_or(0.0) - 4.0).abs();
        assert!(
            (l1 - 1.0).abs() <= 1e-4,
            "expected minimal interior L1 distance 1.0, got {l1} at {proj:?}"
        );
    }

    #[test]
    fn one_sided_lock_non_binary_variables_are_excluded_from_l1_objective() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_integer(0, 10).expect("x0");
        let x1 = b.add_binary().expect("x1");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cover");
        b.add_linear(
            [(x1, 1_i64)],
            problem::scalar::LinearRange::le(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("ub_x1");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 10_i64), (x1, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let st = milp_model::kernel::structure::Structure::extract_from_model(&km, &mut clk);
        let mut lp =
            super::ProjectionLp::new(&km, policy::LpBridgePolicy::default()).expect("lp init");
        let _orig = lp
            .solve_original(64, None, &mut clk)
            .expect("orig")
            .expect("opt");

        // Target [5, 0], alpha = 950‰: non-binary integer x0 has one-sided lock (down=1, up=0),
        // so L1 does NOT pull x0 -> 5; blended original obj (10*x0 + x1) keeps x0 = 0, x1 = 1.
        let proj = lp
            .solve_projection(
                super::ProjectionObjective {
                    km: &km,
                    target: &[5, 0],
                    prev_lp: &[0.0, 1.0],
                    active_mask: &[true, true],
                    locks: Some(&st.locks),
                    alpha_ppm: 950,
                    obj_coeffs: &[10.0, 1.0],
                    obj_norm: 10.05,
                },
                64,
                None,
                &mut clk,
            )
            .expect("proj")
            .expect("proj opt");
        assert!(
            proj.first().copied().unwrap_or(1.0) <= 1e-6,
            "one-sided lock non-binary x0 must not be pulled toward 5 by L1 penalty: {proj:?}"
        );
    }

    #[test]
    fn one_sided_lock_binary_variables_receive_l1_penalty_when_dist_w_positive() {
        for with_interior_int in [false, true] {
            let mut b = problem::builder::Builder::new();
            let x0 = b.add_binary().expect("x0");
            let x1 = b.add_binary().expect("x1");
            let x2 = with_interior_int.then(|| b.add_integer(0, 10).expect("x2"));
            b.add_linear(
                [(x0, 1_i64), (x1, 1_i64)],
                problem::scalar::LinearRange::ge(1_i64),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
            )
            .expect("cover");
            b.add_linear(
                [(x1, 1_i64)],
                problem::scalar::LinearRange::le(1_i64),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
            )
            .expect("ub_x1");
            let mut obj_terms = vec![(x0, 10_i64), (x1, 1_i64)];
            if let Some(z) = x2 {
                b.add_linear(
                    [(z, 1_i64)],
                    problem::scalar::LinearRange::ge(2_i64),
                    problem::constraint::Origin::Model(problem::constraint::Tag::new(2)),
                )
                .expect("lb_x2");
                b.add_linear(
                    [(z, 1_i64)],
                    problem::scalar::LinearRange::le(8_i64),
                    problem::constraint::Origin::Model(problem::constraint::Tag::new(3)),
                )
                .expect("ub_x2");
                obj_terms.push((z, 1_i64));
            }
            b.add_level(
                problem::objective::Sense::Minimize,
                obj_terms,
                0_i64,
                problem::objective::HoldRule::Exact,
            )
            .expect("obj");

            let prob = b.build().expect("prob");
            let km = model::Model::from_problem(&prob).expect("km");
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let st = milp_model::kernel::structure::Structure::extract_from_model(&km, &mut clk);
            let mut lp =
                super::ProjectionLp::new(&km, policy::LpBridgePolicy::default()).expect("lp init");
            let _orig = lp
                .solve_original(64, None, &mut clk)
                .expect("orig")
                .expect("opt");

            let target = if with_interior_int {
                vec![1_i64, 0, 5]
            } else {
                vec![1_i64, 0]
            };
            let prev_lp = if with_interior_int {
                vec![0.0_f64, 1.0, 4.5]
            } else {
                vec![0.0_f64, 1.0]
            };
            let active_mask = vec![true; km.num_cols()];
            let obj_coeffs = if with_interior_int {
                vec![10.0_f64, 1.0, 1.0]
            } else {
                vec![10.0_f64, 1.0]
            };
            let obj_norm = obj_coeffs.iter().map(|c| c * c).sum::<f64>().sqrt();

            // Pure L1 projection (alpha = 0, dist_w = 1.0): x0 has a one-sided down lock,
            // yet as a binary variable it must still be penalized and pulled to target[0] = 1.
            let proj_l1 = lp
                .solve_projection(
                    super::ProjectionObjective {
                        km: &km,
                        target: &target,
                        prev_lp: &prev_lp,
                        active_mask: &active_mask,
                        locks: Some(&st.locks),
                        alpha_ppm: 0,
                        obj_coeffs: &obj_coeffs,
                        obj_norm,
                    },
                    64,
                    None,
                    &mut clk,
                )
                .expect("proj")
                .expect("proj opt");
            assert!(
                proj_l1.first().copied().unwrap_or(0.0) >= 1.0 - 1e-6,
                "one-sided lock binary x0 must be pulled toward target 1 when dist_w > 0 (interior={with_interior_int}): {proj_l1:?}"
            );

            // Pure original objective (alpha = 1000, dist_w = 0.0): no L1 term applies, so x0 = 0.
            let proj_orig = lp
                .solve_projection(
                    super::ProjectionObjective {
                        km: &km,
                        target: &target,
                        prev_lp: &prev_lp,
                        active_mask: &active_mask,
                        locks: Some(&st.locks),
                        alpha_ppm: 1_000,
                        obj_coeffs: &obj_coeffs,
                        obj_norm,
                    },
                    64,
                    None,
                    &mut clk,
                )
                .expect("proj orig")
                .expect("proj orig opt");
            assert!(
                proj_orig.first().copied().unwrap_or(1.0) <= 1e-6,
                "when dist_w == 0.0, original objective must keep x0 = 0 (interior={with_interior_int}): {proj_orig:?}"
            );
        }
    }

    #[test]
    fn projection_lp_preserves_primal_feasibility_across_repeated_replaces_and_sizes() {
        for n in [4_usize, 16, 64] {
            let mut b = problem::builder::Builder::new();
            let cols: Vec<_> = (0..n).filter_map(|_| b.add_binary().ok()).collect();
            let cover_terms: Vec<_> = cols.iter().map(|&c| (c, 1_i64)).collect();
            let rhs = i64::try_from(n / 2).unwrap_or(1);
            b.add_linear(
                cover_terms,
                problem::scalar::LinearRange::ge(rhs),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
            )
            .expect("cover");
            let obj_terms: Vec<_> = cols
                .iter()
                .enumerate()
                .map(|(i, &c)| (c, i64::try_from(i + 1).unwrap_or(1)))
                .collect();
            let obj_coeffs: Vec<f64> = (1..=n).map(|i| i as f64).collect();
            let obj_norm = obj_coeffs.iter().map(|c| c * c).sum::<f64>().sqrt();
            b.add_level(
                problem::objective::Sense::Minimize,
                obj_terms,
                0_i64,
                problem::objective::HoldRule::Exact,
            )
            .expect("obj");

            let prob = b.build().expect("prob");
            let km = model::Model::from_problem(&prob).expect("km");
            let st = milp_model::kernel::structure::Structure::extract_from_model(
                &km,
                &mut clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default()),
            );
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let mut lp =
                super::ProjectionLp::new(&km, policy::LpBridgePolicy::default()).expect("lp init");
            let mut cur_lp = lp
                .solve_original(512, None, &mut clk)
                .expect("orig")
                .expect("orig opt");
            let active_mask = vec![true; n];

            let high_target: Vec<i64> = (0..n).map(|i| i64::from(i >= n / 2)).collect();
            let low_target: Vec<i64> = (0..n).map(|i| i64::from(i < n / 2)).collect();
            for target in [&high_target, &low_target, &high_target] {
                let proj = lp
                    .solve_projection(
                        super::ProjectionObjective {
                            km: &km,
                            target,
                            prev_lp: &cur_lp,
                            active_mask: &active_mask,
                            locks: Some(&st.locks),
                            alpha_ppm: 0,
                            obj_coeffs: &obj_coeffs,
                            obj_norm,
                        },
                        512,
                        None,
                        &mut clk,
                    )
                    .expect("proj ok")
                    .expect("proj opt");
                let sum: f64 = proj.iter().sum();
                assert!(
                    sum >= (rhs as f64) - 1e-5,
                    "projection must stay primal feasible at n={n}: sum={sum} < {rhs}"
                );
                assert!(
                    proj.iter()
                        .all(|&v| v.is_finite() && (-1e-5..=1.0 + 1e-5).contains(&v)),
                    "projection bounds violated at n={n}"
                );
                cur_lp = proj;
            }
        }
    }
}
