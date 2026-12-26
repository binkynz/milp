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
use milp_simplex::{
    bound, model as simplex_model, policy as simplex_policy, session as simplex_session, solve,
};

use crate as heur;

mod interior;
mod objective;
/// Scale factor multiplying fractional projection coefficients into `i64`
/// objective terms (`10_000` provides smooth sub-percent EMA blending).
pub(super) const PROJ_WEIGHT_SCALE: f64 = 10_000.0;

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

/// Reversible checkpoint spanning the base simplex session and any active interior session.
#[derive(Clone, Copy, Debug)]
pub struct ProjectionMark {
    base: simplex_session::trail::Mark,
    interior: Option<simplex_session::trail::Mark>,
    bound_epoch: u64,
}

/// Result of one projection LP solve, distinguishing optimal points from budget stops.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProjectionStatus {
    /// The projection solved to optimality.
    Optimal,
    /// The projection stopped on its work or pivot budget before proving optimality.
    Truncated,
    /// The projection stopped without hitting its work or pivot budget.
    Stopped,
}

/// Output of one projection LP solve.
#[derive(Clone, Debug)]
pub(crate) struct ProjectionSolve {
    /// Optimal point or last usable iterate when available.
    pub(crate) point: Option<Vec<f64>>,
    /// How the simplex solve terminated.
    pub(crate) status: ProjectionStatus,
}

impl ProjectionSolve {
    pub(crate) const fn stopped_none() -> Self {
        Self {
            point: None,
            status: ProjectionStatus::Stopped,
        }
    }
}

/// What moved on a projection session since the solve its basis comes from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum ProjectionDispatch {
    /// Coefficients of the distance objective at most, which the configured method takes.
    #[default]
    Configured,
    /// The whole distance objective. It leaves the basis far from dual feasible, which on boxed
    /// columns the dual simplex repairs by bound flips instead of primal pivots.
    FreshObjective,
    /// Column bounds, which may leave the basis primal infeasible: the engine picks its repair.
    MovedBounds,
}

impl ProjectionDispatch {
    /// Puts `simplex` under the method this calls for while the guard lives. Replacing or
    /// activating an objective and loading a basis depend on the method as a solve does.
    fn engage(
        self,
        simplex: &mut simplex_session::Session,
    ) -> Result<simplex_session::MethodGuard<'_>, direct::DirectError> {
        let method = match self {
            ProjectionDispatch::Configured => simplex.policy().dispatch.method,
            ProjectionDispatch::FreshObjective => simplex_policy::Method::Dual,
            ProjectionDispatch::MovedBounds => simplex_policy::Method::Auto,
        };
        simplex
            .with_method(method)
            .map_err(|err| solve::Error::Invariant(err).into())
    }
}

/// Persistent warm-started dual-simplex projection LP engine.
pub struct ProjectionLp {
    lowered: Arc<direct::LoweredModel>,
    simplex: Box<simplex_session::Session>,
    interior: Option<Box<interior::InteriorSession>>,
    lp_policy: policy::LpBridgePolicy,
    projection_work_cap: Option<clock::QuantizedCap>,
    dispatch: ProjectionDispatch,
    bound_epoch: u64,
}

fn undo_simplex(
    simplex: &mut simplex_session::Session,
    mark: simplex_session::trail::Mark,
) -> Result<(), session::SessionError> {
    Ok(simplex.undo(mark)?)
}

// Tightens the finite endpoints of `column`'s box; returns whether either side moved.
fn tighten_box_on_session(
    simplex: &mut simplex_session::Session,
    column: simplex_model::column::Id,
    (lower, upper): (domain::Endpoint, domain::Endpoint),
) -> Result<bool, session::SessionError> {
    let mut moved = false;
    for (side, endpoint) in [(domain::Side::Lower, lower), (domain::Side::Upper, upper)] {
        if let Some(value) = endpoint.finite() {
            moved |= simplex.tighten(column, side, value)? == bound::Tightened::Applied;
        }
    }
    Ok(moved)
}

fn is_fatal_trail_error(err: &session::SessionError) -> bool {
    matches!(
        err,
        session::SessionError::Trail {
            error: simplex_session::trail::Error::Invariant(_)
                | simplex_session::trail::Error::Stale { .. }
                | simplex_session::trail::Error::Foreign { .. },
        }
    )
}

fn resolve_interior_unwind(
    err: direct::DirectError,
    undo: Result<(), session::SessionError>,
) -> heur::HeurError {
    if let Err(undo_err) = undo
        && is_fatal_trail_error(&undo_err)
    {
        return undo_err.into();
    }
    err.into()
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
            objective::projection_simplex_policy(lp_policy, true),
        ));

        Self {
            lowered,
            simplex,
            interior: None,
            lp_policy,
            projection_work_cap: None,
            dispatch: ProjectionDispatch::default(),
            bound_epoch: 0,
        }
    }

    /// Sets the deterministic per-projection LP work cap.
    pub(crate) const fn set_projection_work_cap(&mut self, cap: clock::QuantizedCap) {
        self.projection_work_cap = Some(cap);
    }

    /// Switches the active original objective on the projection LP session to `obj_slot`.
    pub(crate) fn activate_objective(&mut self, obj_slot: usize) -> Result<(), heur::HeurError> {
        let oid = self.lowered.objective_ids.get(obj_slot).copied().ok_or(
            session::SessionError::InvalidObjective {
                slot: Some(obj_slot),
            },
        )?;
        let mut simplex = self.dispatch.engage(&mut self.simplex)?;
        simplex.activate(oid).map_err(|_| {
            heur::HeurError::from(session::SessionError::InvalidObjective {
                slot: Some(obj_slot),
            })
        })?;

        Ok(())
    }

    /// Attempts to install or adapt `state` onto the underlying projection simplex session.
    ///
    /// Returns `Ok(true)` if the basis snapshot was applied or adapted, `Ok(false)` if it was
    /// incompatible with this lowered model (leaving the current basis intact), or `Err` on an
    /// internal simplex invariant failure.
    pub fn load_basis_or_adapt(
        &mut self,
        state: &basis::BasisState,
    ) -> Result<bool, session::SessionError> {
        let mut simplex = self.dispatch.engage(&mut self.simplex)?;
        match basis::apply_or_adapt(state, &self.lowered, &mut simplex) {
            Ok(()) => Ok(true),
            Err(
                err @ basis::BridgeBasisError::RestoreFailed {
                    error: simplex_session::snapshot::Error::Invariant(_),
                },
            ) => Err(err.into()),
            Err(_) => Ok(false),
        }
    }

    /// Starts the next projections with the dual simplex; the first optimal one restores primal.
    pub(crate) const fn start_dual(&mut self) {
        self.dispatch = ProjectionDispatch::FreshObjective;
    }

    /// Captures a reversible simplex trail mark covering the base and active interior sessions.
    pub fn mark(&self) -> ProjectionMark {
        ProjectionMark {
            base: self.simplex.mark(),
            interior: self.interior.as_ref().map(|int| int.simplex.mark()),
            bound_epoch: self.bound_epoch,
        }
    }

    /// Rewinds simplex column bounds back to `mark`, keeping the interior session synchronized.
    pub fn undo(&mut self, mark: ProjectionMark) -> Result<(), session::SessionError> {
        if let Err(err) = undo_simplex(&mut self.simplex, mark.base) {
            // Only an invariant failure may have partially mutated `self.simplex`;
            // `Stale` and `Foreign` marks are rejected before touching the trail.
            if matches!(
                err,
                session::SessionError::Trail {
                    error: simplex_session::trail::Error::Invariant(_),
                }
            ) {
                self.interior = None;
            }
            return Err(err);
        }
        let prev_epoch = self.bound_epoch;
        self.bound_epoch = mark.bound_epoch;
        if let Some(int_mark) = mark.interior {
            if let Some(ref mut interior) = self.interior
                && let Err(err) = undo_simplex(&mut interior.simplex, int_mark)
            {
                // Do not leave a live desynchronized interior session beside a rewound base session.
                self.interior = None;
                return Err(err);
            }
        } else if self.interior.as_ref().is_some_and(|int| {
            prev_epoch != mark.bound_epoch || int.built_at_epoch != mark.bound_epoch
        }) {
            // Interior session was built or tightened after bounds changed inside this undone scope.
            self.interior = None;
        }
        Ok(())
    }

    /// Tightens MIP column `col`'s finite endpoint bounds atomically across base and interior sessions.
    pub(crate) fn tighten_column_bounds(
        &mut self,
        col: problem::column::Id,
        lower: domain::Endpoint,
        upper: domain::Endpoint,
    ) -> Result<(), session::SessionError> {
        let guard = self.mark();
        let res = (|| -> Result<(), session::SessionError> {
            let endpoints = (lower, upper);
            let base_moved = match self.lowered.col_map.get(col.slot()) {
                Some(&sid) => tighten_box_on_session(&mut self.simplex, sid, endpoints)?,
                None => false,
            };
            if let Some(ref mut interior) = self.interior
                && let Some(&sid) = interior.orig_col_map.get(col.slot())
                && tighten_box_on_session(&mut interior.simplex, sid, endpoints)?
            {
                interior.dispatch = ProjectionDispatch::MovedBounds;
            }
            if base_moved {
                self.dispatch = ProjectionDispatch::MovedBounds;
                self.bound_epoch = self.bound_epoch.wrapping_add(1);
            }
            Ok(())
        })();
        if let Err(err) = res {
            if let Err(undo_err) = self.undo(guard)
                && is_fatal_trail_error(&undo_err)
            {
                return Err(undo_err);
            }
            return Err(err);
        }
        Ok(())
    }

    /// Solves the original primary relaxation LP once to obtain a warm starting iterate.
    pub(crate) fn solve_original(
        &mut self,
        max_pivots: u32,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<ProjectionSolve, heur::HeurError> {
        let req = solve::Request::new(
            solve::Budget::new(solve::Pivots::new(max_pivots.max(1)))
                .with_work(self.lp_policy.node_work_cap.as_cap()),
        )
        .with_bound(solve::Bound::SteeringOnly);

        let action = {
            let mut simplex = self.dispatch.engage(&mut self.simplex)?;
            let out = simplex
                .solve_with_clock(req, cancel, clock)
                .map_err(direct::DirectError::from)?;
            objective::classify_outcome(&self.lowered.col_map, out)
        };

        Ok(objective::finish_projection_solve(
            &self.lowered.col_map,
            &self.simplex,
            action,
        ))
    }

    /// Replaces the active objective with a convex blend `(1 - alpha) * L1_dist(x, target)`
    /// plus `alpha * normalized_orig_obj` over `active_mask` and solves warm-started.
    ///
    /// Non-binary integer columns with strictly interior targets use auxiliary
    /// epigraph variables `d_j >= x_j - t_j`, `d_j >= t_j - x_j` so interior targets
    /// receive exact L1 centering gradients rather than zero slopes or box-extreme pushes.
    pub(crate) fn solve_projection(
        &mut self,
        proj: ProjectionObjective<'_>,
        max_pivots: u32,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<ProjectionSolve, heur::HeurError> {
        let alpha = (f64::from(proj.alpha_ppm.min(1_000)) / 1_000.0).clamp(0.0, 1.0);
        let dist_w = 1.0 - alpha;
        let safe_norm = if proj.obj_norm > 1e-9 {
            proj.obj_norm
        } else {
            1.0
        };
        let obj_lo = domain::Endpoint::Finite(-1_000_000_000);
        let obj_hi = domain::Endpoint::Finite(1_000_000_000);

        let weights = objective::ProjectionWeights {
            alpha,
            dist_w,
            safe_norm,
            obj_lo,
            obj_hi,
        };
        let run = objective::ProjectionRunParams {
            max_pivots,
            lp_policy: self.lp_policy,
            work_cap: self.projection_work_cap,
        };

        let has_active_wide_int = proj
            .km
            .columns()
            .iter()
            .enumerate()
            .any(|(col_slot, spec)| {
                proj.active_mask.get(col_slot).copied().unwrap_or(false)
                    && objective::is_wide_int(spec)
            });
        let needs_interior = dist_w > 0.0
            && proj
                .km
                .columns()
                .iter()
                .enumerate()
                .any(|(col_slot, spec)| {
                    if !proj.active_mask.get(col_slot).copied().unwrap_or(false)
                        || !objective::is_wide_int(spec)
                        || objective::is_one_sided_lock(proj.locks, spec.id)
                    {
                        return false;
                    }
                    let (live_lo, live_hi) = objective::live_col_bounds(
                        &self.simplex,
                        &self.lowered.col_map,
                        col_slot,
                        spec,
                    );
                    let t_v = proj.target.get(col_slot).copied().unwrap_or(0);
                    live_lo.finite().is_none_or(|lo| lo < t_v)
                        && live_hi.finite().is_none_or(|hi| t_v < hi)
                });

        let base_view = interior::BaseSimplexView {
            simplex: &self.simplex,
            col_map: &self.lowered.col_map,
            bound_epoch: self.bound_epoch,
        };
        if needs_interior && self.interior.is_none() {
            self.interior = interior::build_interior_session(
                proj.km,
                self.lp_policy,
                base_view,
                proj.target,
                proj.prev_lp,
                clock,
            )?;
        }

        if has_active_wide_int && self.interior.is_some() {
            let base_view = interior::BaseSimplexView {
                simplex: &self.simplex,
                col_map: &self.lowered.col_map,
                bound_epoch: self.bound_epoch,
            };
            return objective::solve_interior_projection(
                &mut self.interior,
                base_view,
                &proj,
                &weights,
                &run,
                cancel,
                clock,
            );
        }

        objective::solve_direct_projection(
            objective::DirectSession {
                simplex: &mut self.simplex,
                col_map: &self.lowered.col_map,
                dispatch: &mut self.dispatch,
            },
            &proj,
            &weights,
            &run,
            cancel,
            clock,
        )
    }
}

#[cfg(test)]
mod tests;
