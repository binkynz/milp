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
mod tests {
    use milp_core::{clock, domain, problem};
    use milp_model::kernel::model;
    use milp_model::lp_bridge::{basis, direct, session};
    use milp_model::policy;
    use milp_simplex::policy as simplex_policy;

    use super::ProjectionDispatch;
    use crate as heur;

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
            .point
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
            .point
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
            .point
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
            .point
            .expect("proj opt");
        let l1 = (proj.first().copied().unwrap_or(0.0) - 3.0).abs()
            + (proj.get(1).copied().unwrap_or(0.0) - 4.0).abs();
        assert!(
            (l1 - 1.0).abs() <= 1e-4,
            "expected minimal interior L1 distance 1.0, got {l1} at {proj:?}"
        );
    }

    #[test]
    fn interior_l1_projection_centers_integers_with_open_sides() {
        for (lower, upper) in [
            (
                problem::column::Side::Finite(0),
                problem::column::Side::Free,
            ),
            (
                problem::column::Side::Free,
                problem::column::Side::Finite(1_000),
            ),
            (problem::column::Side::Free, problem::column::Side::Free),
        ] {
            let mut b = problem::builder::Builder::new();
            let x = b
                .add_column(
                    problem::column::Column::sided(
                        lower,
                        upper,
                        problem::column::Integrality::Integer,
                    )
                    .expect("column"),
                )
                .expect("x");
            b.add_linear(
                [(x, 1_i64)],
                problem::scalar::LinearRange::between(1_i64, 900_i64).expect("range"),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
            )
            .expect("row");
            let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
            let mut lp =
                super::ProjectionLp::new(&km, policy::LpBridgePolicy::default()).expect("lp init");
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            // One slope would push `x` from 7.4 past the feasible target 7 to its row's end.
            let proj = lp
                .solve_projection(
                    super::ProjectionObjective {
                        km: &km,
                        target: &[7],
                        prev_lp: &[7.4],
                        active_mask: &[true],
                        locks: None,
                        alpha_ppm: 0,
                        obj_coeffs: &[0.0],
                        obj_norm: 1.0,
                    },
                    128,
                    None,
                    &mut clk,
                )
                .expect("proj")
                .point
                .expect("proj opt");
            assert!(
                (proj.first().copied().unwrap_or(0.0) - 7.0).abs() <= 1e-6,
                "{lower:?}..{upper:?}: {proj:?}"
            );
        }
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
            .point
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
            .point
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
                .point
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
                .point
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
                .point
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
                .point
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
                    .point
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

    #[test]
    fn load_basis_or_adapt_distinguishes_compatible_and_incompatible_snapshots() {
        let mut b1 = problem::builder::Builder::new();
        let x0 = b1.add_binary().expect("x0");
        let x1 = b1.add_binary().expect("x1");
        b1.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cover");
        b1.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64), (x1, 2_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let km1 = model::Model::from_problem(&b1.build().expect("p1")).expect("km1");
        let mut lp1 =
            super::ProjectionLp::new(&km1, policy::LpBridgePolicy::default()).expect("lp1");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let _opt = lp1
            .solve_original(64, None, &mut clk)
            .expect("opt ok")
            .point
            .expect("opt");
        let compat = basis::BasisState::capture(&lp1.simplex, basis::CaptureWeights::Include);
        assert!(
            lp1.load_basis_or_adapt(&compat)
                .expect("compatible basis loads")
        );

        let mut b2 = problem::builder::Builder::new();
        let y0 = b2.add_binary().expect("y0");
        b2.add_linear(
            [(y0, 1_i64)],
            problem::scalar::LinearRange::ge(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("r0");
        b2.add_level(
            problem::objective::Sense::Minimize,
            [(y0, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj2");
        let km2 = model::Model::from_problem(&b2.build().expect("p2")).expect("km2");
        let lp2 = super::ProjectionLp::new(&km2, policy::LpBridgePolicy::default()).expect("lp2");
        let foreign = basis::BasisState::capture(&lp2.simplex, basis::CaptureWeights::Include);
        assert!(
            !lp1.load_basis_or_adapt(&foreign)
                .expect("foreign basis returns Ok(false)")
        );
    }

    #[test]
    fn fix_column_propagates_widening_bound_error() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        b.add_linear(
            [(x0, 1_i64)],
            problem::scalar::LinearRange::ge(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("r0");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
        let mut lp = super::ProjectionLp::new(&km, policy::LpBridgePolicy::default()).expect("lp");

        let err = lp
            .tighten_column_bounds(x0, domain::Endpoint::Finite(2), domain::Endpoint::Finite(2))
            .expect_err("fixing binary column outside [0, 1] must return Bound error");
        assert!(
            matches!(err, session::SessionError::Bound { .. }),
            "{err:?}"
        );
    }

    #[test]
    fn resolve_interior_unwind_preserves_trail_errors() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        b.add_linear(
            [(x0, 1_i64)],
            problem::scalar::LinearRange::ge(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("r0");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
        let mut lp1 =
            super::ProjectionLp::new(&km, policy::LpBridgePolicy::default()).expect("lp1");
        let lp2 = super::ProjectionLp::new(&km, policy::LpBridgePolicy::default()).expect("lp2");
        let foreign = lp2.mark();
        let trail_err = lp1.undo(foreign).expect_err("foreign mark");
        assert!(matches!(
            trail_err,
            session::SessionError::Trail {
                error: milp_simplex::session::trail::Error::Foreign { .. }
            }
        ));

        let solve_err = direct::DirectError::UnexpectedOutcome;
        let out = super::resolve_interior_unwind(solve_err.clone(), Err(trail_err));
        assert!(matches!(
            out,
            heur::HeurError::LpSession(session::SessionError::Trail {
                error: milp_simplex::session::trail::Error::Foreign { .. }
            })
        ));

        let ok_unwind = super::resolve_interior_unwind(solve_err, Ok(()));
        assert!(matches!(ok_unwind, heur::HeurError::LpDirect(_)));
    }

    #[test]
    fn interior_projection_respects_tightened_local_bounds_and_pairs_mark_undo() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_integer(0, 10).expect("x0");
        let x1 = b.add_integer(0, 10).expect("x1");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(4_i64),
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

        let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
        let mut lp =
            super::ProjectionLp::new(&km, policy::LpBridgePolicy::default()).expect("lp init");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());

        // Apply non-fixed tightening [3, 7] on x0 and fixing [2, 2] on x1 before interior exists.
        lp.tighten_column_bounds(x0, domain::Endpoint::Finite(3), domain::Endpoint::Finite(7))
            .expect("tighten x0");
        lp.tighten_column_bounds(x1, domain::Endpoint::Finite(2), domain::Endpoint::Finite(2))
            .expect("fix x1");

        // Target [5, 2] is strictly interior for tightened x0 in [3, 7].
        let proj = lp
            .solve_projection(
                super::ProjectionObjective {
                    km: &km,
                    target: &[5, 2],
                    prev_lp: &[5.0, 2.0],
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
            .expect("proj ok")
            .point
            .expect("proj opt");
        assert!(
            proj.first()
                .copied()
                .is_some_and(|v| (3.0 - 1e-5..=7.0 + 1e-5).contains(&v)),
            "x0 outside tightened box [3, 7]: {proj:?}"
        );
        assert!(
            proj.get(1)
                .copied()
                .is_some_and(|v| (v - 2.0).abs() <= 1e-5),
            "x1 dropped local fixing 2: {proj:?}"
        );

        let interior = lp.interior.as_ref().expect("interior built");
        let x0_sid = interior.orig_col_map.first().copied().expect("x0 sid");
        let x1_sid = interior.orig_col_map.get(1).copied().expect("x1 sid");
        assert_eq!(
            interior
                .simplex
                .bounds(milp_simplex::bound::Target::Column(x0_sid)),
            Some(milp_core::domain::Bounds::new(3, 7).expect("b0"))
        );
        assert_eq!(
            interior
                .simplex
                .bounds(milp_simplex::bound::Target::Column(x1_sid)),
            Some(milp_core::domain::Bounds::new(2, 2).expect("b1"))
        );

        // Paired mark/undo must rewind both base simplex and interior simplex.
        let m1 = lp.mark();
        lp.tighten_column_bounds(x0, domain::Endpoint::Finite(4), domain::Endpoint::Finite(4))
            .expect("fix x0 inside mark");
        let base_x0_sid = lp.lowered.col_map.first().copied().expect("base x0 sid");
        assert_eq!(
            lp.simplex
                .bounds(milp_simplex::bound::Target::Column(base_x0_sid)),
            Some(milp_core::domain::Bounds::new(4, 4).expect("fixed"))
        );
        assert_eq!(
            lp.interior
                .as_ref()
                .expect("int")
                .simplex
                .bounds(milp_simplex::bound::Target::Column(x0_sid)),
            Some(milp_core::domain::Bounds::new(4, 4).expect("fixed"))
        );
        lp.undo(m1).expect("undo paired");
        assert_eq!(
            lp.simplex
                .bounds(milp_simplex::bound::Target::Column(base_x0_sid)),
            Some(milp_core::domain::Bounds::new(3, 7).expect("restored"))
        );
        assert_eq!(
            lp.interior
                .as_ref()
                .expect("int kept")
                .simplex
                .bounds(milp_simplex::bound::Target::Column(x0_sid)),
            Some(milp_core::domain::Bounds::new(3, 7).expect("restored"))
        );

        // Building interior after tightening inside a mark scope must drop stale interior on undo.
        let mut lp2 =
            super::ProjectionLp::new(&km, policy::LpBridgePolicy::default()).expect("lp2 init");
        let m0 = lp2.mark();
        lp2.tighten_column_bounds(x1, domain::Endpoint::Finite(3), domain::Endpoint::Finite(3))
            .expect("fix x1");
        let _ = lp2
            .solve_projection(
                super::ProjectionObjective {
                    km: &km,
                    target: &[5, 3],
                    prev_lp: &[5.0, 3.0],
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
            .expect("proj2 ok");
        assert!(lp2.interior.is_some());
        lp2.undo(m0).expect("undo drops stale interior");
        assert!(lp2.interior.is_none());
        let base_x1_sid = lp2.lowered.col_map.get(1).copied().expect("base x1 sid");
        assert_eq!(
            lp2.simplex
                .bounds(milp_simplex::bound::Target::Column(base_x1_sid)),
            Some(milp_core::domain::Bounds::new(0, 10).expect("root bounds"))
        );

        // Building interior at mark.bound_epoch and then tightening before undo must also drop it.
        let mut lp3 =
            super::ProjectionLp::new(&km, policy::LpBridgePolicy::default()).expect("lp3 init");
        let m3 = lp3.mark();
        assert!(lp3.interior.is_none());
        let _ = lp3
            .solve_projection(
                super::ProjectionObjective {
                    km: &km,
                    target: &[5, 5],
                    prev_lp: &[5.0, 5.0],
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
            .expect("proj3 ok");
        assert!(lp3.interior.is_some());
        assert_eq!(
            lp3.interior.as_ref().expect("int3").built_at_epoch,
            m3.bound_epoch
        );
        lp3.tighten_column_bounds(x1, domain::Endpoint::Finite(3), domain::Endpoint::Finite(3))
            .expect("tighten x1 after build");
        lp3.undo(m3).expect("undo drops tightened interior");
        assert!(lp3.interior.is_none());
        let base3_x1_sid = lp3.lowered.col_map.get(1).copied().expect("base3 x1 sid");
        assert_eq!(
            lp3.simplex
                .bounds(milp_simplex::bound::Target::Column(base3_x1_sid)),
            Some(milp_core::domain::Bounds::new(0, 10).expect("root bounds"))
        );
    }

    #[test]
    fn undo_restores_epoch_and_drops_interior_when_interior_undo_fails() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_integer(0, 10).expect("x0");
        let x1 = b.add_integer(0, 10).expect("x1");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(4_i64),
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
        let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut lp1 =
            super::ProjectionLp::new(&km, policy::LpBridgePolicy::default()).expect("lp1");
        let mut lp2 =
            super::ProjectionLp::new(&km, policy::LpBridgePolicy::default()).expect("lp2");
        lp1.tighten_column_bounds(x0, domain::Endpoint::Finite(3), domain::Endpoint::Finite(7))
            .expect("tighten x0");
        let proj_obj = super::ProjectionObjective {
            km: &km,
            target: &[5, 5],
            prev_lp: &[5.0, 5.0],
            active_mask: &[true, true],
            locks: None,
            alpha_ppm: 0,
            obj_coeffs: &[5.0, 1.0],
            obj_norm: 5.1,
        };
        let _ = lp1
            .solve_projection(proj_obj, 128, None, &mut clk)
            .expect("lp1 proj");
        let _ = lp2
            .solve_projection(proj_obj, 128, None, &mut clk)
            .expect("lp2 proj");
        assert!(lp1.interior.is_some());
        assert!(lp2.interior.is_some());

        // A foreign base mark is rejected before mutating `self.simplex`, so interior stays live.
        let foreign = lp2.mark();
        let err_base = lp1.undo(foreign).expect_err("foreign base");
        assert!(matches!(
            err_base,
            session::SessionError::Trail {
                error: milp_simplex::session::trail::Error::Foreign { .. }
            }
        ));
        assert!(lp1.interior.is_some());

        // A valid base mark paired with a foreign interior mark rewinds base, restores
        // bound_epoch, and drops the desynchronized interior session.
        let m1 = lp1.mark();
        lp1.tighten_column_bounds(x0, domain::Endpoint::Finite(4), domain::Endpoint::Finite(4))
            .expect("fix x0");
        assert_ne!(lp1.bound_epoch, m1.bound_epoch);
        let bad = super::ProjectionMark {
            base: m1.base,
            interior: foreign.interior,
            bound_epoch: m1.bound_epoch,
        };
        let err = lp1.undo(bad).expect_err("foreign interior");
        assert!(matches!(
            err,
            session::SessionError::Trail {
                error: milp_simplex::session::trail::Error::Foreign { .. }
            }
        ));
        let base_x0_sid = lp1.lowered.col_map.first().copied().expect("base x0 sid");
        assert_eq!(
            lp1.simplex
                .bounds(milp_simplex::bound::Target::Column(base_x0_sid)),
            Some(milp_core::domain::Bounds::new(3, 7).expect("restored"))
        );
        assert_eq!(lp1.bound_epoch, m1.bound_epoch);
        assert!(lp1.interior.is_none());
    }

    #[test]
    fn tighten_column_bounds_is_atomic_on_partial_error() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_integer(0, 10).expect("x0");
        b.add_linear(
            [(x0, 1_i64)],
            problem::scalar::LinearRange::ge(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("r0");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(x0, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut lp = super::ProjectionLp::new(&km, policy::LpBridgePolicy::default()).expect("lp");
        let _ = lp
            .solve_projection(
                super::ProjectionObjective {
                    km: &km,
                    target: &[5],
                    prev_lp: &[5.0],
                    active_mask: &[true],
                    locks: None,
                    alpha_ppm: 0,
                    obj_coeffs: &[1.0],
                    obj_norm: 1.0,
                },
                128,
                None,
                &mut clk,
            )
            .expect("proj");
        assert!(lp.interior.is_some());
        let base_x0_sid = lp.lowered.col_map.first().copied().expect("base x0 sid");
        let int_x0_sid = lp
            .interior
            .as_ref()
            .expect("int")
            .orig_col_map
            .first()
            .copied()
            .expect("int x0 sid");
        let dispatch_before = lp.dispatch;
        let epoch_before = lp.bound_epoch;

        // Case 1: base Lower succeeds, base Upper fails (Widens) -> everything rolls back.
        let err1 = lp
            .tighten_column_bounds(
                x0,
                domain::Endpoint::Finite(5),
                domain::Endpoint::Finite(12),
            )
            .expect_err("widening upper bound must fail");
        assert!(matches!(err1, session::SessionError::Bound { .. }));
        assert_eq!(
            lp.simplex
                .bounds(milp_simplex::bound::Target::Column(base_x0_sid)),
            Some(milp_core::domain::Bounds::new(0, 10).expect("root"))
        );
        assert_eq!(lp.dispatch, dispatch_before);
        assert_eq!(lp.bound_epoch, epoch_before);
        assert_eq!(
            lp.interior
                .as_ref()
                .expect("int")
                .simplex
                .bounds(milp_simplex::bound::Target::Column(int_x0_sid)),
            Some(milp_core::domain::Bounds::new(0, 10).expect("root"))
        );

        // Case 2: base succeeds, interior fails (Widens) -> base, dispatch, epoch, and interior roll back.
        let _ = lp
            .interior
            .as_mut()
            .expect("int")
            .simplex
            .tighten(int_x0_sid, milp_core::domain::Side::Upper, 8)
            .expect("narrow interior");
        let err2 = lp
            .tighten_column_bounds(x0, domain::Endpoint::Finite(2), domain::Endpoint::Finite(9))
            .expect_err("interior widen must fail");
        assert!(matches!(err2, session::SessionError::Bound { .. }));
        assert_eq!(
            lp.simplex
                .bounds(milp_simplex::bound::Target::Column(base_x0_sid)),
            Some(milp_core::domain::Bounds::new(0, 10).expect("root"))
        );
        assert_eq!(lp.dispatch, dispatch_before);
        assert_eq!(lp.bound_epoch, epoch_before);
        assert_eq!(
            lp.interior
                .as_ref()
                .expect("int")
                .simplex
                .bounds(milp_simplex::bound::Target::Column(int_x0_sid)),
            Some(milp_core::domain::Bounds::new(0, 8).expect("pre-call interior"))
        );
    }

    #[test]
    fn dispatch_follows_what_moved_and_leaves_the_configured_method() {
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
        let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
        let proj = super::ProjectionObjective {
            km: &km,
            target: &[1, 0],
            prev_lp: &[1.0, 0.0],
            active_mask: &[true, true],
            locks: None,
            alpha_ppm: 0,
            obj_coeffs: &[5.0, 1.0],
            obj_norm: 5.1,
        };
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut lp = super::ProjectionLp::new(&km, policy::LpBridgePolicy::default()).expect("lp");
        let configured = lp.simplex.policy().dispatch.method;
        assert_eq!(configured, simplex_policy::Method::Primal);
        assert_eq!(lp.dispatch, ProjectionDispatch::Configured);

        lp.start_dual();
        assert_eq!(
            lp.dispatch
                .engage(&mut lp.simplex)
                .expect("engage")
                .policy()
                .dispatch
                .method,
            simplex_policy::Method::Dual
        );
        let cancelled = clock::CancelToken::new();
        cancelled.cancel();
        assert!(
            lp.solve_projection(proj, 64, Some(&cancelled), &mut clk)
                .expect("cancelled")
                .point
                .is_none()
        );
        assert_eq!(lp.dispatch, ProjectionDispatch::FreshObjective);
        assert!(
            lp.solve_projection(proj, 64, None, &mut clk)
                .expect("proj")
                .point
                .is_some()
        );
        assert_eq!(lp.dispatch, ProjectionDispatch::Configured);

        // A box that does not move calls for no repair.
        lp.tighten_column_bounds(x0, domain::Endpoint::Finite(0), domain::Endpoint::Free)
            .expect("unmoved");
        assert_eq!(lp.dispatch, ProjectionDispatch::Configured);
        lp.tighten_column_bounds(x0, domain::Endpoint::Finite(1), domain::Endpoint::Free)
            .expect("moved");
        assert_eq!(lp.dispatch, ProjectionDispatch::MovedBounds);
        assert!(
            lp.solve_original(64, None, &mut clk)
                .expect("orig")
                .point
                .is_some()
        );
        assert_eq!(lp.dispatch, ProjectionDispatch::MovedBounds);
        assert_eq!(lp.simplex.policy().dispatch.method, configured);
    }

    #[test]
    fn undo_keeps_interior_on_stale_base_mark_and_unwinds_on_early_error() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_integer(0, 10).expect("x0");
        let x1 = b.add_integer(0, 10).expect("x1");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(4_i64),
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
        let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut lp = super::ProjectionLp::new(&km, policy::LpBridgePolicy::default()).expect("lp");
        let proj_obj = super::ProjectionObjective {
            km: &km,
            target: &[5, 5],
            prev_lp: &[5.0, 5.0],
            active_mask: &[true, true],
            locks: None,
            alpha_ppm: 0,
            obj_coeffs: &[5.0, 1.0],
            obj_norm: 5.1,
        };
        let _ = lp
            .solve_projection(proj_obj, 128, None, &mut clk)
            .expect("proj");
        assert!(lp.interior.is_some());

        // Early error inside `run_with_interior_mark` must unwind tightened target_col bounds.
        let (target_col, orig_sid) = {
            let int = lp.interior.as_ref().expect("int");
            let pair = int
                .pairs
                .first()
                .copied()
                .flatten()
                .expect("pair for bounded non-binary x0");
            let sid = int.orig_col_map.first().copied().expect("x0 sid");
            (pair.target_col, sid)
        };
        let root_target_bounds = lp
            .interior
            .as_ref()
            .expect("int")
            .simplex
            .bounds(milp_simplex::bound::Target::Column(target_col))
            .expect("target bounds");
        let err = super::interior::run_with_interior_mark(&mut lp.interior, |interior| {
            let _ = interior
                .simplex
                .tighten(target_col, milp_core::domain::Side::Lower, 5)
                .expect("lo");
            let _ = interior
                .simplex
                .tighten(target_col, milp_core::domain::Side::Upper, 5)
                .expect("hi");
            let _ = milp_simplex::model::term::Terms::from_values(vec![
                (orig_sid, 1_i64),
                (orig_sid, 2_i64),
            ])?;
            Ok(None::<()>)
        })
        .expect_err("duplicate term must fail");
        assert!(matches!(err, heur::HeurError::LpDirect(_)));
        assert_eq!(
            lp.interior
                .as_ref()
                .expect("int")
                .simplex
                .bounds(milp_simplex::bound::Target::Column(target_col)),
            Some(root_target_bounds),
            "target_col bounds leaked across early error"
        );

        // Stale base mark is rejected before mutating `self.simplex`, so interior stays live.
        let m0 = lp.mark();
        lp.tighten_column_bounds(x0, domain::Endpoint::Finite(3), domain::Endpoint::Finite(7))
            .expect("tighten");
        let stale = lp.mark();
        lp.undo(m0).expect("rewind to m0");
        let _ = lp
            .solve_projection(proj_obj, 128, None, &mut clk)
            .expect("rebuild interior");
        assert!(lp.interior.is_some());
        let stale_err = lp.undo(stale).expect_err("stale mark must fail");
        assert!(super::is_fatal_trail_error(&stale_err));
        assert!(lp.interior.is_some());
    }

    #[test]
    fn resolving_after_tightened_boxes_keeps_pivot_capped_projections_feasible() {
        for n in [60_usize, 120, 240] {
            let mut b = problem::builder::Builder::new();
            let cols: Vec<_> = (0..n).map(|_| b.add_binary().expect("x")).collect();
            for (i, window) in cols.windows(3).enumerate() {
                b.add_linear(
                    window.iter().map(|&c| (c, 1_i64)),
                    problem::scalar::LinearRange::ge(1_i64),
                    problem::constraint::Origin::Model(problem::constraint::Tag::new(
                        u32::try_from(i).expect("tag"),
                    )),
                )
                .expect("cover");
            }
            b.add_level(
                problem::objective::Sense::Minimize,
                cols.iter()
                    .enumerate()
                    .map(|(i, &c)| (c, if i % 3 == 0 { 1_i64 } else { 5 })),
                0_i64,
                problem::objective::HoldRule::Exact,
            )
            .expect("obj");
            let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            // Largest row shortfall of a one-pivot projection from the pre-tightening basis.
            let mut shortfall = |resolve: bool| {
                let mut lp =
                    super::ProjectionLp::new(&km, policy::LpBridgePolicy::default()).expect("lp");
                assert!(
                    lp.solve_original(10_000, None, &mut clk)
                        .expect("root")
                        .point
                        .is_some()
                );
                for &c in cols.iter().step_by(3) {
                    lp.tighten_column_bounds(
                        c,
                        domain::Endpoint::Free,
                        domain::Endpoint::Finite(0),
                    )
                    .expect("tighten");
                }
                if resolve {
                    assert!(
                        lp.solve_original(10_000, None, &mut clk)
                            .expect("resolve")
                            .point
                            .is_some()
                    );
                }
                let x = lp
                    .solve_projection(
                        super::ProjectionObjective {
                            km: &km,
                            target: &vec![0; n],
                            prev_lp: &vec![0.0; n],
                            active_mask: &vec![true; n],
                            locks: None,
                            obj_coeffs: &vec![0.0; n],
                            alpha_ppm: 0,
                            obj_norm: 1.0,
                        },
                        1,
                        None,
                        &mut clk,
                    )
                    .expect("projection")
                    .point
                    .expect("iterate");
                x.windows(3)
                    .map(|w| 1.0 - w.iter().sum::<f64>())
                    .fold(0.0_f64, f64::max)
            };
            assert!(shortfall(true) <= 1e-6, "n={n}");
            assert!(
                shortfall(false) > 0.5,
                "n={n}: the stale basis is infeasible"
            );
        }
    }

    #[test]
    fn dual_start_reaches_the_same_projection_distance() {
        for n in [4_usize, 16, 64] {
            let mut b = problem::builder::Builder::new();
            let cols: Vec<_> = (0..n).map(|_| b.add_binary().expect("x")).collect();
            for (tag, window) in cols.windows(3).enumerate() {
                b.add_linear(
                    window.iter().map(|&c| (c, 2_i64)),
                    problem::scalar::LinearRange::ge(3_i64),
                    problem::constraint::Origin::Model(problem::constraint::Tag::new(
                        u32::try_from(tag).expect("tag"),
                    )),
                )
                .expect("cover");
            }
            b.add_level(
                problem::objective::Sense::Minimize,
                cols.iter().map(|&c| (c, 1_i64)),
                0_i64,
                problem::objective::HoldRule::Exact,
            )
            .expect("obj");
            let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
            let mask = vec![true; n];
            let coeffs = vec![1.0; n];
            let distances = |dual: bool| -> Vec<f64> {
                let mut lp = super::ProjectionLp::new(&km, policy::LpBridgePolicy::default())
                    .expect("lp init");
                let mut clk =
                    clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
                let mut cur = lp
                    .solve_original(4_096, None, &mut clk)
                    .expect("orig")
                    .point
                    .expect("opt");
                if dual {
                    lp.start_dual();
                }
                // The second target projects from the basis the first one left behind.
                [4_usize, 5]
                    .into_iter()
                    .map(|period| {
                        let target: Vec<i64> = (0..n).map(|i| i64::from(i % period == 0)).collect();
                        cur = lp
                            .solve_projection(
                                super::ProjectionObjective {
                                    km: &km,
                                    target: &target,
                                    prev_lp: &cur,
                                    active_mask: &mask,
                                    locks: None,
                                    alpha_ppm: 0,
                                    obj_coeffs: &coeffs,
                                    obj_norm: 1.0,
                                },
                                4_096,
                                None,
                                &mut clk,
                            )
                            .expect("proj")
                            .point
                            .expect("proj opt");
                        cur.iter()
                            .zip(&target)
                            .map(|(&v, &t)| (v - t as f64).abs())
                            .sum()
                    })
                    .collect()
            };
            for (d, p) in distances(true).iter().zip(distances(false)) {
                assert!((d - p).abs() <= 1e-6, "n={n}: dual {d} vs primal {p}");
            }
        }
    }

    #[test]
    fn open_sided_integer_tightened_to_huge_or_unit_span_skips_epigraph() {
        for (lo, hi, target) in [
            (-domain::BOUND_LIMIT + 10, domain::BOUND_LIMIT - 10, 7_i64),
            (0_i64, 1_i64, 1_i64),
        ] {
            let mut b = problem::builder::Builder::new();
            let x = b
                .add_column(
                    problem::column::Column::sided(
                        problem::column::Side::Free,
                        problem::column::Side::Free,
                        problem::column::Integrality::Integer,
                    )
                    .expect("col"),
                )
                .expect("x");
            b.add_linear(
                [(x, 1_i64)],
                problem::scalar::LinearRange::between(0_i64, 1_000_i64).expect("range"),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
            )
            .expect("row");
            let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
            let mut lp =
                super::ProjectionLp::new(&km, policy::LpBridgePolicy::default()).expect("lp");
            lp.tighten_column_bounds(
                x,
                domain::Endpoint::Finite(lo),
                domain::Endpoint::Finite(hi),
            )
            .expect("tighten");
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let out = lp
                .solve_projection(
                    super::ProjectionObjective {
                        km: &km,
                        target: &[target],
                        prev_lp: &[0.4],
                        active_mask: &[true],
                        locks: None,
                        alpha_ppm: 0,
                        obj_coeffs: &[0.0],
                        obj_norm: 1.0,
                    },
                    64,
                    None,
                    &mut clk,
                )
                .expect("proj ok");
            assert_eq!(
                out.status,
                super::ProjectionStatus::Optimal,
                "span {lo}..={hi}: expected Optimal, got {out:?}"
            );
            assert!(
                lp.interior.is_none(),
                "span {lo}..={hi}: must not allocate epigraph interior session"
            );
        }
    }

    #[test]
    fn optimal_projection_is_never_truncated_when_interior_build_exceeds_cap() {
        let mut b = problem::builder::Builder::new();
        let x = b
            .add_column(
                problem::column::Column::sided(
                    problem::column::Side::Finite(0),
                    problem::column::Side::Free,
                    problem::column::Integrality::Integer,
                )
                .expect("col"),
            )
            .expect("x");
        let y: Vec<_> = (0..64)
            .map(|_| b.add_continuous(0, 10).expect("y"))
            .collect();
        let origin = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
        b.add_linear(
            [(x, 1_i64)],
            problem::scalar::LinearRange::between(1_i64, 100_i64).expect("range"),
            origin,
        )
        .expect("x_range");
        for chunk in y.chunks(4) {
            b.add_linear(
                chunk.iter().map(|&c| (c, 1_i64)),
                problem::scalar::LinearRange::ge(0_i64),
                origin,
            )
            .expect("pad");
        }
        let km = model::Model::from_problem(&b.build().expect("prob")).expect("km");
        let mut lp = super::ProjectionLp::new(&km, policy::LpBridgePolicy::default()).expect("lp");
        let n = km.num_cols();
        let mut target = vec![0_i64; n];
        if let Some(slot) = target.first_mut() {
            *slot = 5;
        }
        let mut prev_lp = vec![0.0_f64; n];
        if let Some(slot) = prev_lp.first_mut() {
            *slot = 5.4;
        }
        let mut active_mask = vec![false; n];
        if let Some(slot) = active_mask.first_mut() {
            *slot = true;
        }
        let obj_coeffs = vec![0.0_f64; n];

        // Find a work cap large enough for the simplex solve to finish Optimal, yet smaller than
        // total call elapsed sub-ticks including `build_interior_session` scan overhead.
        let mut probe_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut probe_lp =
            super::ProjectionLp::new(&km, policy::LpBridgePolicy::default()).expect("probe lp");
        let total_out = probe_lp
            .solve_projection(
                super::ProjectionObjective {
                    km: &km,
                    target: &target,
                    prev_lp: &prev_lp,
                    active_mask: &active_mask,
                    locks: None,
                    alpha_ppm: 0,
                    obj_coeffs: &obj_coeffs,
                    obj_norm: 1.0,
                },
                64,
                None,
                &mut probe_clk,
            )
            .expect("probe ok");
        assert_eq!(total_out.status, super::ProjectionStatus::Optimal);
        let total_spent = probe_clk.spent_sub_ticks();
        let tight_cap = clock::QuantizedCap::from_sub_ticks(total_spent.saturating_sub(1).max(1));
        lp.set_projection_work_cap(tight_cap);

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let out = lp
            .solve_projection(
                super::ProjectionObjective {
                    km: &km,
                    target: &target,
                    prev_lp: &prev_lp,
                    active_mask: &active_mask,
                    locks: None,
                    alpha_ppm: 0,
                    obj_coeffs: &obj_coeffs,
                    obj_norm: 1.0,
                },
                64,
                None,
                &mut clk,
            )
            .expect("proj ok");
        let elapsed = clk.spent_sub_ticks();
        assert_eq!(
            out.status,
            super::ProjectionStatus::Optimal,
            "Optimal solve must never be flagged Truncated (elapsed={elapsed}, cap={})",
            tight_cap.sub_ticks()
        );
        let vals = out.point.expect("optimal point");
        assert!((vals.first().copied().unwrap_or(0.0) - 5.0).abs() <= 1e-6);
    }
}
