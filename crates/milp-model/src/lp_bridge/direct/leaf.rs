//! Certified leaf LP solve and exact simplex multiplier conversion.

use std::collections::BTreeMap;
use std::sync::Arc;

use milp_core::{clock, domain, problem};
use milp_exact::number;
use milp_lp::dyadic;
use milp_simplex::session::snapshot as simplex_snapshot;
use milp_simplex::{bound, model as simplex_model, session, solve};

use crate::kernel::model;
use crate::lp_bridge::{basis, fault};
use crate::policy;

/// Request parameters for certified leaf LP solve via [`solve_leaf_lp`].
#[non_exhaustive]
pub struct LeafSolveRequest<'a> {
    /// Canonical kernel model backing `lowered`.
    pub model: &'a model::Model,
    /// Lowered simplex model matching `model`.
    pub lowered: &'a super::LoweredModel,
    /// Active objective level identifier.
    pub active_level: problem::objective::LevelId,
    /// LP bridge policy governing simplex tolerances and budgets.
    pub lp_policy: &'a policy::LpBridgePolicy,
    /// Active node column bound tightenings `(col, side, bound)`.
    pub tightenings: &'a [(problem::column::Id, domain::Side, i64)],
    /// Optional warm-start basis snapshot.
    pub warm_state: Option<&'a basis::BasisState>,
}

impl<'a> LeafSolveRequest<'a> {
    /// Creates a [`LeafSolveRequest`].
    #[must_use]
    pub const fn new(
        model: &'a model::Model,
        lowered: &'a super::LoweredModel,
        active_level: problem::objective::LevelId,
        lp_policy: &'a policy::LpBridgePolicy,
        tightenings: &'a [(problem::column::Id, domain::Side, i64)],
        warm_state: Option<&'a basis::BasisState>,
    ) -> Self {
        Self {
            model,
            lowered,
            active_level,
            lp_policy,
            tightenings,
            warm_state,
        }
    }
}

/// Outcome returned by [`solve_leaf_lp`].
#[derive(Clone, Debug)]
pub enum LeafSolveOutcome {
    /// Exact dual Farkas multipliers mapped back to canonical problem constraints.
    Infeasible(Vec<(problem::constraint::Id, number::Rational)>),
    /// Optimal relaxation outcome with optional safe dual multipliers and captured basis.
    Optimal {
        /// Exact dual multipliers when reconstructed directly by simplex.
        duals: Option<Vec<(problem::constraint::Id, number::Rational)>>,
        /// Captured optimal basis snapshot.
        basis_state: Box<basis::BasisState>,
    },
    /// Leaf LP did not yield a certifiable terminal state.
    NonCertifiable(&'static str),
}

/// Solves a leaf LP relaxation inside a [`clock::DummyClockGuard`] returning exact Farkas rays,
/// safe dual multipliers, or basis partition state without exposing `milp_simplex` types.
pub fn solve_leaf_lp(
    request: &LeafSolveRequest<'_>,
    clock: &mut clock::DetClock,
) -> Result<LeafSolveOutcome, super::DirectError> {
    let km = request.model;
    let lowered = request.lowered;
    let obj_slot = km
        .levels()
        .iter()
        .position(|lvl| lvl.id == request.active_level)
        .ok_or(super::DirectError::InvalidObjectiveSlot {
            slot: 0,
            available: lowered.objective_ids.len(),
        })?;

    let row_to_cid = constraint_rows(km, lowered);
    let Some(mut sess) = open_leaf_session(request, obj_slot)? else {
        return Ok(LeafSolveOutcome::NonCertifiable(
            "conflicting leaf tightening",
        ));
    };

    let mut dummy = clock.enter_dummy();
    let simplex_req = solve::Request::new(
        solve::Budget::new(solve::Pivots::new(request.lp_policy.max_node_pivots.get()))
            .with_work(request.lp_policy.node_work_cap.as_cap()),
    )
    .with_bound(solve::Bound::Each);

    enum RawLeaf {
        Infeasible(Vec<(problem::constraint::Id, number::Rational)>),
        Optimal(Option<Vec<(problem::constraint::Id, number::Rational)>>),
        NonCertifiable(&'static str),
    }

    let raw = {
        let outcome = sess.solve_with_clock(simplex_req, None, dummy.clock_mut())?;
        match outcome {
            solve::Outcome::Infeasible(farkas) => RawLeaf::Infeasible(
                multipliers_to_constraint_rationals(farkas.multipliers(), &row_to_cid)?,
            ),
            solve::Outcome::Optimal(view) => {
                let duals = match view.safe_multipliers() {
                    Ok(Some((_, slice))) => {
                        Some(multipliers_to_constraint_rationals(slice, &row_to_cid)?)
                    }
                    Ok(None) => None,
                    Err(fault) => {
                        let _ = dummy.finish();
                        return Err(fault.into());
                    }
                };
                RawLeaf::Optimal(duals)
            }
            solve::Outcome::Cutoff(_) => RawLeaf::NonCertifiable("unexpected cutoff without bound"),
            solve::Outcome::Unsolved(_) => {
                RawLeaf::NonCertifiable("lp relaxation did not reach optimality or infeasibility")
            }
            _ => RawLeaf::NonCertifiable("unsupported simplex outcome"),
        }
    };
    let _ = dummy.finish();

    match raw {
        RawLeaf::Infeasible(mults) => Ok(LeafSolveOutcome::Infeasible(mults)),
        RawLeaf::Optimal(duals) => {
            let snap = sess.basis(simplex_snapshot::Weights::Drop);
            Ok(LeafSolveOutcome::Optimal {
                duals,
                basis_state: Box::new(basis::BasisState::from_snapshot_only(snap)),
            })
        }
        RawLeaf::NonCertifiable(reason) => Ok(LeafSolveOutcome::NonCertifiable(reason)),
    }
}

fn constraint_rows(
    km: &model::Model,
    lowered: &super::LoweredModel,
) -> BTreeMap<simplex_model::row::Id, problem::constraint::Id> {
    let linear = km
        .linear_rows()
        .iter()
        .map(|spec| spec.id)
        .zip(&lowered.linear_row_map);
    let cards = km
        .cardinalities()
        .iter()
        .map(|spec| spec.id)
        .zip(&lowered.card_row_map);
    linear
        .chain(cards)
        .filter_map(|(cid, rid)| rid.map(|rid| (rid, cid)))
        .collect()
}

/// Session at the leaf's objective, warm basis, and boxes, or `None` when a tightening empties a
/// box.
fn open_leaf_session(
    request: &LeafSolveRequest<'_>,
    obj_slot: usize,
) -> Result<Option<session::Session>, super::DirectError> {
    let lowered = request.lowered;
    let mut sess = session::Session::new(
        Arc::clone(&lowered.simplex_model),
        request.lp_policy.to_simplex_policy(),
    );
    if obj_slot > 0 {
        let invalid_slot = || super::DirectError::InvalidObjectiveSlot {
            slot: obj_slot,
            available: lowered.objective_ids.len(),
        };
        let &oid = lowered
            .objective_ids
            .get(obj_slot)
            .ok_or_else(invalid_slot)?;
        sess.activate(oid)
            .map_err(|error| fault::activation(error, invalid_slot()))?;
    }
    if let Some(warm) = request.warm_state {
        match sess.load(&warm.snapshot) {
            Ok(()) | Err(simplex_snapshot::Error::Foreign) => {}
            Err(error) => return Err(super::DirectError::Snapshot { error }),
        }
    }
    for &(col, side, val) in request.tightenings {
        let &sid = lowered
            .col_map
            .get(col.slot())
            .ok_or(super::DirectError::UnexpectedOutcome)?;
        let tightened = sess.tighten(sid, side, val).map_err(|error| match error {
            bound::Error::Invariant(fault) => fault.into(),
            _ => super::DirectError::UnexpectedOutcome,
        })?;
        match tightened {
            bound::Tightened::Empty => return Ok(None),
            bound::Tightened::Applied | bound::Tightened::Unchanged => {}
        }
    }
    Ok(Some(sess))
}

fn multipliers_to_constraint_rationals(
    mults: &[(simplex_model::row::Id, bound::Multiplier)],
    row_to_cid: &BTreeMap<simplex_model::row::Id, problem::constraint::Id>,
) -> Result<Vec<(problem::constraint::Id, number::Rational)>, super::DirectError> {
    let mut out = Vec::with_capacity(mults.len());
    for &(rid, mult) in mults {
        let Some(&cid) = row_to_cid.get(&rid) else {
            return Err(super::DirectError::UnknownRowReference);
        };
        let rational = if mult.numerator() == 0 {
            if mult.exponent().unsigned_abs() > dyadic::MAX_EXPONENT {
                return Err(super::DirectError::MultiplierExponentOverflow);
            }
            number::Rational::from(0_i64)
        } else {
            dyadic::DyadicMultiplier::from_simplex(mult)
                .ok_or(super::DirectError::MultiplierExponentOverflow)?
                .to_rational()
        };
        out.push((cid, rational));
    }

    Ok(out)
}
