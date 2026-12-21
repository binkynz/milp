//! Certified leaf LP solve and exact simplex multiplier conversion.

use std::collections::BTreeMap;
use std::sync::Arc;

use milp_core::{clock, domain, problem};
use milp_exact::number;
use milp_simplex::session::snapshot as simplex_snapshot;
use milp_simplex::{bound, model as simplex_model, session, solve};

use crate::kernel::model;
use crate::lp_bridge::basis;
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

    let mut row_to_cid: BTreeMap<simplex_model::row::Id, problem::constraint::Id> = BTreeMap::new();
    for (slot, spec) in km.linear_rows().iter().enumerate() {
        if let Some(Some(rid)) = lowered.linear_row_map.get(slot) {
            row_to_cid.insert(*rid, spec.id);
        }
    }
    for (slot, spec) in km.cardinalities().iter().enumerate() {
        if let Some(Some(rid)) = lowered.card_row_map.get(slot) {
            row_to_cid.insert(*rid, spec.id);
        }
    }

    let mut dummy = clock.enter_dummy();
    let mut sess = session::Session::new(
        Arc::clone(&lowered.simplex_model),
        request.lp_policy.to_simplex_policy(),
    );
    if obj_slot > 0 {
        let &oid = lowered.objective_ids.get(obj_slot).ok_or(
            super::DirectError::InvalidObjectiveSlot {
                slot: obj_slot,
                available: lowered.objective_ids.len(),
            },
        )?;
        sess.activate(oid)
            .map_err(|_| super::DirectError::InvalidObjectiveSlot {
                slot: obj_slot,
                available: lowered.objective_ids.len(),
            })?;
    }
    if let Some(warm) = request.warm_state {
        match sess.load(&warm.snapshot) {
            Ok(()) | Err(simplex_snapshot::Error::Foreign) => {}
            Err(error) => {
                let _ = dummy.finish();
                return Err(super::DirectError::Snapshot { error });
            }
        }
    }
    for &(col, side, val) in request.tightenings {
        let &sid = lowered
            .col_map
            .get(col.slot())
            .ok_or(super::DirectError::UnexpectedOutcome)?;
        match sess
            .tighten(sid, side, val)
            .map_err(|_| super::DirectError::UnexpectedOutcome)?
        {
            bound::Tightened::Empty => {
                let _ = dummy.finish();
                return Ok(LeafSolveOutcome::NonCertifiable(
                    "conflicting leaf tightening",
                ));
            }
            bound::Tightened::Applied | bound::Tightened::Unchanged => {}
        }
    }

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
                    Err(_) => {
                        let _ = dummy.finish();
                        return Err(super::DirectError::UnexpectedOutcome);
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

fn multipliers_to_constraint_rationals(
    mults: &[(simplex_model::row::Id, bound::Multiplier)],
    row_to_cid: &BTreeMap<simplex_model::row::Id, problem::constraint::Id>,
) -> Result<Vec<(problem::constraint::Id, number::Rational)>, super::DirectError> {
    let mut out = Vec::with_capacity(mults.len());
    for &(rid, mult) in mults {
        let Some(&cid) = row_to_cid.get(&rid) else {
            return Err(super::DirectError::UnknownRowReference);
        };
        out.push((cid, multiplier_to_rational(mult)?));
    }

    Ok(out)
}

fn multiplier_to_rational(mult: bound::Multiplier) -> Result<number::Rational, super::DirectError> {
    let num = num_bigint::BigInt::from(mult.numerator());
    let exp = mult.exponent();
    let rational = if exp >= 0 {
        let shift =
            usize::try_from(exp).map_err(|_| super::DirectError::MultiplierExponentOverflow)?;
        if shift > 1024 {
            return Err(super::DirectError::MultiplierExponentOverflow);
        }
        let den = num_bigint::BigInt::from(1_u8) << shift;
        num_rational::BigRational::new(num, den)
    } else {
        let shift = usize::try_from(-i32::from(exp))
            .map_err(|_| super::DirectError::MultiplierExponentOverflow)?;
        if shift > 1024 {
            return Err(super::DirectError::MultiplierExponentOverflow);
        }
        let scale = num_bigint::BigInt::from(1_u8) << shift;
        num_rational::BigRational::from_integer(num * scale)
    };

    Ok(number::Rational::from_big(rational))
}
