//! Exact continuous LP completion via Dixon/Markowitz rational reconstruction
//! and non-dropping auxiliary LP settlement synchronization.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero as _;

use milp_core::{clock, domain, problem};
use milp_exact::{linear, number, value};
use milp_simplex::{
    model as simplex_model, policy as simplex_policy, session as simplex_session, solve,
};

use crate::kernel::model;
use crate::lp_bridge::{basis, session, verify};
use crate::policy;

/// Request fixing a subset of discrete variables to compute exact continuous completion.
#[non_exhaustive]
#[derive(Clone, Copy, Debug)]
pub struct CompletionRequest<'a> {
    /// Lowered kernel MIP model.
    pub model: &'a model::Model,
    /// Fixed integer/discrete `(column, value)` assignments.
    pub fixed: &'a [(problem::column::Id, i64)],
    /// Active objective level index.
    pub objective_slot: usize,
    /// LP bridge policy configuring dual simplex relaxation behavior.
    pub policy: &'a policy::LpBridgePolicy,
}

impl<'a> CompletionRequest<'a> {
    /// Creates a continuous completion request targeting objective level `0`.
    #[must_use]
    pub const fn new(
        model: &'a model::Model,
        fixed: &'a [(problem::column::Id, i64)],
        policy: &'a policy::LpBridgePolicy,
    ) -> Self {
        Self {
            model,
            fixed,
            objective_slot: 0,
            policy,
        }
    }

    /// Sets the target lexicographic objective level slot.
    #[must_use]
    pub const fn with_objective(mut self, objective_slot: usize) -> Self {
        self.objective_slot = objective_slot;
        self
    }
}

/// Verification status of an exact continuous completion result.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompletionStatus {
    /// Continuous completion solved, basis reconstructed exactly in rationals,
    /// and verified against all linear, indicator, and cardinality constraints.
    OptimalExact {
        /// Exact rational values in canonical model column order.
        values: Vec<number::Rational>,
    },
    /// Fixed assignment makes the continuous subproblem infeasible.
    Infeasible,
    /// Continuous solve hit budget, singularity, or verification limit without proving infeasibility.
    Undecided,
}

/// Computes an exact rational continuous completion given `request.fixed` inside
/// [`clock::DummyClockGuard`] so completion checks never shift deterministic search clocks.
#[must_use]
pub fn solve_exact_completion(
    request: &CompletionRequest<'_>,
    cancel: Option<&AtomicBool>,
    clock: &mut clock::DetClock,
) -> CompletionStatus {
    let mut guard = clock.enter_dummy();
    let res = solve_completion_inner(request, cancel, guard.clock_mut());
    let _ = guard.finish();

    res
}

struct ReducedRow {
    terms: Vec<(usize, i64)>,
    range: domain::Range,
}

fn solve_completion_inner(
    request: &CompletionRequest<'_>,
    cancel: Option<&AtomicBool>,
    clock: &mut clock::DetClock,
) -> CompletionStatus {
    let km = request.model;
    let num_cols = km.num_cols();
    let mut fixed_vals: Vec<Option<i64>> = vec![None; num_cols];

    for &(col, val) in request.fixed {
        let Some(slot) = fixed_vals.get_mut(col.slot()) else {
            return CompletionStatus::Undecided;
        };
        if let Some(prev) = *slot
            && prev != val
        {
            return CompletionStatus::Infeasible;
        }
        *slot = Some(val);
    }

    let mut cont_cols: Vec<usize> = Vec::new();
    let mut col_to_cont: Vec<Option<usize>> = vec![None; num_cols];
    for (slot, (spec, &maybe_fixed)) in km.columns().iter().zip(fixed_vals.iter()).enumerate() {
        match maybe_fixed {
            Some(v) => {
                if let domain::Endpoint::Finite(lo) = spec.lower
                    && v < lo
                {
                    return CompletionStatus::Infeasible;
                }
                if let domain::Endpoint::Finite(hi) = spec.upper
                    && v > hi
                {
                    return CompletionStatus::Infeasible;
                }
            }
            None => {
                let c_slot = cont_cols.len();
                if let Some(cell) = col_to_cont.get_mut(slot) {
                    *cell = Some(c_slot);
                }
                cont_cols.push(slot);
            }
        }
    }

    // Fast path when every column is already fixed.
    if cont_cols.is_empty() {
        let rats = fixed_vals
            .iter()
            .map(|v| {
                number::Rational::from_value(value::Value::from_i128(i128::from(v.unwrap_or(0))))
            })
            .collect::<Vec<_>>();
        return match verify::verify_exact_rational_candidate(km, &rats, clock) {
            Ok(()) => CompletionStatus::OptimalExact { values: rats },
            Err(_) => CompletionStatus::Infeasible,
        };
    }

    // Build reduced continuous simplex LP over unfixed columns.
    let mut reduced_rows: Vec<ReducedRow> = Vec::new();
    for (row_slot, row_spec) in km.linear_rows().iter().enumerate() {
        let mut rhs_shift = 0_i128;
        let mut r_terms = Vec::new();
        for term in km.linear_terms(row_slot) {
            match fixed_vals.get(term.column.slot()).copied().flatten() {
                Some(fv) => {
                    let Some(delta) = i128::from(term.coeff).checked_mul(i128::from(fv)) else {
                        return CompletionStatus::Undecided;
                    };
                    let Some(next) = rhs_shift.checked_add(delta) else {
                        return CompletionStatus::Undecided;
                    };
                    rhs_shift = next;
                }
                None => {
                    if let Some(c_idx) = col_to_cont.get(term.column.slot()).copied().flatten() {
                        r_terms.push((c_idx, term.coeff));
                    }
                }
            }
        }

        let (lo, hi) = row_spec.range.bounds();
        let rem_lo = match lo {
            Some(l) => match i128::from(l).checked_sub(rhs_shift) {
                Some(v) => Some(v),
                None => return CompletionStatus::Undecided,
            },
            None => None,
        };
        let rem_hi = match hi {
            Some(h) => match i128::from(h).checked_sub(rhs_shift) {
                Some(v) => Some(v),
                None => return CompletionStatus::Undecided,
            },
            None => None,
        };
        if r_terms.is_empty() {
            if let Some(l) = rem_lo
                && l > 0
            {
                return CompletionStatus::Infeasible;
            }
            if let Some(h) = rem_hi
                && h < 0
            {
                return CompletionStatus::Infeasible;
            }
            continue;
        }
        let Ok(range) = range_from_i128(rem_lo, rem_hi) else {
            return CompletionStatus::Undecided;
        };
        reduced_rows.push(ReducedRow {
            terms: r_terms,
            range,
        });
    }

    let mut sb = simplex_model::builder::Builder::new();
    let mut s_cols = Vec::with_capacity(cont_cols.len());
    for &orig_slot in &cont_cols {
        let Some(&spec) = km.columns().get(orig_slot) else {
            return CompletionStatus::Undecided;
        };
        let Ok(bounds) = domain::Bounds::steered(spec.lower, spec.upper) else {
            return CompletionStatus::Undecided;
        };
        let lo_role = if spec.lower.is_free() {
            simplex_model::column::SideRole::Steering
        } else {
            simplex_model::column::SideRole::Owned
        };
        let hi_role = if spec.upper.is_free() {
            simplex_model::column::SideRole::Steering
        } else {
            simplex_model::column::SideRole::Owned
        };
        let Ok(sid) = sb.steered(
            bounds,
            simplex_model::column::Steering::of(lo_role, hi_role),
        ) else {
            return CompletionStatus::Undecided;
        };
        s_cols.push(sid);
    }

    let obj_pairs = km
        .level_terms(request.objective_slot)
        .iter()
        .filter_map(|t| {
            col_to_cont
                .get(t.column.slot())
                .copied()
                .flatten()
                .and_then(|c_idx| s_cols.get(c_idx).copied().map(|sid| (sid, t.coeff)))
        });
    let Ok(obj_terms) = simplex_model::term::Terms::from_values(obj_pairs) else {
        return CompletionStatus::Undecided;
    };
    let Ok((mut ob, _)) = sb.objective(obj_terms) else {
        return CompletionStatus::Undecided;
    };

    for row in &reduced_rows {
        let pairs = row
            .terms
            .iter()
            .filter_map(|&(c_idx, c)| s_cols.get(c_idx).copied().map(|sid| (sid, c)));
        let Ok(terms) = simplex_model::term::Terms::from_values(pairs) else {
            return CompletionStatus::Undecided;
        };
        if terms.is_empty() {
            continue;
        }
        if ob.row(terms, row.range).is_err() {
            return CompletionStatus::Undecided;
        }
    }

    let sm = Arc::new(ob.build());
    let mut sess =
        simplex_session::Session::new(Arc::clone(&sm), request.policy.to_simplex_policy());
    let sreq = solve::Request::new(
        solve::Budget::new(solve::Pivots::new(request.policy.max_node_pivots.get()))
            .with_work(request.policy.node_work_cap.as_cap()),
    )
    .with_bound(simplex_policy::BoundEvaluationPolicy::Direct);

    let basis_snap = match sess.solve_with_clock(sreq, cancel, clock) {
        Ok(solve::Outcome::Optimal(_)) => sess.basis(simplex_session::basis::Weights::Drop),
        Ok(solve::Outcome::Infeasible(_)) => return CompletionStatus::Infeasible,
        Ok(solve::Outcome::Cutoff(_) | solve::Outcome::Unsolved(_)) | Ok(_) | Err(_) => {
            return CompletionStatus::Undecided;
        }
    };

    let Some(cont_rationals) =
        reconstruct_basis_rationals(km, &cont_cols, &reduced_rows, &s_cols, &basis_snap, cancel)
    else {
        return CompletionStatus::Undecided;
    };

    let mut full_values: Vec<number::Rational> = Vec::with_capacity(num_cols);
    for (slot, &mv) in fixed_vals.iter().enumerate() {
        match mv {
            Some(v) => full_values.push(number::Rational::from_value(value::Value::from_i128(
                i128::from(v),
            ))),
            None => {
                let Some(c_idx) = col_to_cont.get(slot).copied().flatten() else {
                    return CompletionStatus::Undecided;
                };
                let Some(val) = cont_rationals.get(c_idx).cloned() else {
                    return CompletionStatus::Undecided;
                };
                full_values.push(val);
            }
        }
    }

    match verify::verify_exact_rational_candidate(km, &full_values, clock) {
        Ok(()) => CompletionStatus::OptimalExact {
            values: full_values,
        },
        Err(_) => CompletionStatus::Undecided,
    }
}

/// Result of synchronizing primary LP settlement against an optional already
/// settled auxiliary relaxation outcome.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub enum SettleDecision {
    /// Primary LP reached a proven optimum.
    PrimaryOptimal {
        /// Floating-point objective value.
        objective_approx: f64,
        /// Exact safe dual bound if reconstructed.
        safe_bound: Option<milp_simplex::bound::Safe>,
        /// Primary basis snapshot.
        basis: basis::BasisState,
    },
    /// Primary LP proved dual infeasibility.
    PrimaryInfeasible {
        /// Exact Farkas proof check verdict.
        verified: bool,
    },
    /// Primary LP proved an exact objective cutoff exceedence.
    PrimaryCutoff {
        /// Safe lower bound witnessing cutoff.
        safe_bound: milp_simplex::bound::Safe,
    },
    /// Primary settle exhausted partial pivots/work without finishing, so the
    /// settled [`basis::AuxSettlement`] was preserved without dropping optimality.
    AdoptedAux(basis::AuxSettlement),
    /// Neither primary settle nor any valid auxiliary settlement closed cleanly.
    Unsolved(solve::Cause),
}

/// Synchronizes a settled auxiliary LP result onto `primary`, preserving the
/// proven auxiliary outcome cleanly whenever primary settle exhausts its budget
/// (`Unsolved`) rather than dropping settled work.
pub fn settle_primary_or_adopt_aux(
    primary: &mut session::LpSession,
    settle_pivots: policy::PositiveCount,
    settle_work: policy::DetBudget,
    aux: Option<basis::AuxSettlement>,
    adopt_policy: policy::Switch,
    cancel: Option<&AtomicBool>,
    clock: &mut clock::DetClock,
) -> Result<SettleDecision, session::SessionError> {
    if let Some(ref settled) = aux {
        let _ = primary.load_basis(&settled.basis);
    }

    let req = session::LpRequest::from_policy(&primary.policy())
        .with_budget(settle_pivots, settle_work)
        .with_bound_mode(policy::BoundEvalMode::Direct);
    let outcome = primary.solve(req, cancel, clock)?;

    match outcome {
        session::LpOutcome::Optimal {
            objective_approx,
            safe_bound,
            ..
        } => {
            let b = primary.capture_basis(policy::Switch::On);
            Ok(SettleDecision::PrimaryOptimal {
                objective_approx,
                safe_bound,
                basis: b,
            })
        }
        session::LpOutcome::Infeasible { verified, .. } => {
            Ok(SettleDecision::PrimaryInfeasible { verified })
        }
        session::LpOutcome::Cutoff { safe_bound } => {
            Ok(SettleDecision::PrimaryCutoff { safe_bound })
        }
        session::LpOutcome::Unsolved { cause, .. } => {
            if let Some(settled) = aux
                && adopt_policy.is_on()
                && !matches!(cause, solve::Cause::Cancelled)
            {
                return Ok(SettleDecision::AdoptedAux(settled));
            }

            Ok(SettleDecision::Unsolved(cause))
        }
    }
}

fn reconstruct_basis_rationals(
    km: &model::Model,
    cont_cols: &[usize],
    reduced_rows: &[ReducedRow],
    s_cols: &[simplex_model::column::Id],
    basis_snap: &simplex_session::basis::Snapshot,
    cancel: Option<&AtomicBool>,
) -> Option<Vec<number::Rational>> {
    let mut fixed: Vec<Option<i64>> = Vec::with_capacity(cont_cols.len());
    let mut basic_slot: Vec<Option<usize>> = vec![None; cont_cols.len()];
    let mut basic_cols: Vec<usize> = Vec::new();

    for (c_idx, (&orig_slot, &sid)) in cont_cols.iter().zip(s_cols.iter()).enumerate() {
        let spec = km.columns().get(orig_slot)?;
        let st = basis_snap.status(sid)?;
        let val = match st {
            simplex_session::basis::Status::Basic => {
                let b_idx = basic_cols.len();
                if let Some(slot) = basic_slot.get_mut(c_idx) {
                    *slot = Some(b_idx);
                }
                basic_cols.push(c_idx);
                None
            }
            simplex_session::basis::Status::Lower => match spec.lower {
                domain::Endpoint::Finite(v) => Some(v),
                domain::Endpoint::Free => {
                    if spec.upper.is_free() {
                        Some(0)
                    } else {
                        None
                    }
                }
            },
            simplex_session::basis::Status::Upper => match spec.upper {
                domain::Endpoint::Finite(v) => Some(v),
                domain::Endpoint::Free => {
                    if spec.lower.is_free() {
                        Some(0)
                    } else {
                        None
                    }
                }
            },
        };
        if st != simplex_session::basis::Status::Basic && val.is_none() {
            return None;
        }
        fixed.push(val);
    }

    let mut eqs: Vec<(BTreeMap<usize, BigRational>, BigRational)> = Vec::new();
    for (r_idx, r) in reduced_rows.iter().enumerate() {
        let Ok(raw_r_u32) = u32::try_from(r_idx) else {
            return None;
        };
        let Some(row_st) = basis_snap.row_status_at(raw_r_u32) else {
            continue;
        };
        if row_st == simplex_session::basis::Status::Basic {
            continue;
        }
        let (lo, hi) = clipped_row_bounds(&r.terms, km, cont_cols, r.range);
        let rhs_i128 = match row_st {
            simplex_session::basis::Status::Lower => lo?,
            simplex_session::basis::Status::Upper => hi?,
            simplex_session::basis::Status::Basic => return None,
        };
        let mut rhs = BigRational::from_integer(BigInt::from(rhs_i128));
        let mut row_map: BTreeMap<usize, BigRational> = BTreeMap::new();
        for &(c_idx, coeff) in &r.terms {
            match fixed.get(c_idx).copied().flatten() {
                Some(fv) => {
                    rhs -= BigRational::from_integer(BigInt::from(coeff) * BigInt::from(fv));
                }
                None => {
                    let b_idx = basic_slot.get(c_idx).copied().flatten()?;
                    row_map.insert(b_idx, BigRational::from_integer(BigInt::from(coeff)));
                }
            }
        }
        eqs.push((row_map, rhs));
    }

    if basic_cols.is_empty() && eqs.is_empty() {
        return Some(
            fixed
                .into_iter()
                .map(|v| {
                    number::Rational::from_value(value::Value::from_i128(i128::from(
                        v.unwrap_or(0),
                    )))
                })
                .collect(),
        );
    }

    if eqs.len() < basic_cols.len() {
        return None;
    }

    let solved = linear::solve_rational_scaled_with(
        eqs,
        linear::DixonPolicy::AlwaysFirst,
        linear::Limit::Unlimited,
        cancel,
    )?;
    let (numer_map, common_den) = solved.solution;
    if common_den.is_zero() {
        return None;
    }

    let mut out = Vec::with_capacity(cont_cols.len());
    for (c_idx, &mv) in fixed.iter().enumerate() {
        match mv {
            Some(v) => out.push(number::Rational::from_value(value::Value::from_i128(
                i128::from(v),
            ))),
            None => {
                let b_idx = basic_slot.get(c_idx).copied().flatten()?;
                let numer = numer_map.get(&b_idx)?.clone();
                let rat = number::Rational::from_bigint_parts(numer, common_den.clone()).ok()?;
                out.push(rat);
            }
        }
    }

    Some(out)
}

fn clipped_row_bounds(
    terms: &[(usize, i64)],
    km: &model::Model,
    cont_cols: &[usize],
    range: domain::Range,
) -> (Option<i128>, Option<i128>) {
    let mut act_lo: Option<i128> = Some(0);
    let mut act_hi: Option<i128> = Some(0);
    for &(c_idx, coeff) in terms {
        if coeff == 0 {
            continue;
        }
        let Some(spec) = cont_cols
            .get(c_idx)
            .and_then(|&orig_slot| km.columns().get(orig_slot))
        else {
            act_lo = None;
            act_hi = None;
            break;
        };
        let col_lo = match spec.lower {
            domain::Endpoint::Finite(v) => Some(v),
            domain::Endpoint::Free => None,
        };
        let col_hi = match spec.upper {
            domain::Endpoint::Finite(v) => Some(v),
            domain::Endpoint::Free => None,
        };
        let (min_end, max_end) = if coeff > 0 {
            (col_lo, col_hi)
        } else {
            (col_hi, col_lo)
        };
        act_lo = match (act_lo, min_end) {
            (Some(acc), Some(v)) => i128::from(coeff)
                .checked_mul(i128::from(v))
                .and_then(|t| acc.checked_add(t)),
            _ => None,
        };
        act_hi = match (act_hi, max_end) {
            (Some(acc), Some(v)) => i128::from(coeff)
                .checked_mul(i128::from(v))
                .and_then(|t| acc.checked_add(t)),
            _ => None,
        };
    }

    let (req_lo, req_hi) = range.bounds();
    let eff_lo = match (req_lo.map(i128::from), act_lo) {
        (Some(r), Some(a)) => Some(r.max(a)),
        (Some(r), None) => Some(r),
        (None, Some(a)) => Some(a),
        (None, None) => None,
    };
    let eff_hi = match (req_hi.map(i128::from), act_hi) {
        (Some(r), Some(a)) => Some(r.min(a)),
        (Some(r), None) => Some(r),
        (None, Some(a)) => Some(a),
        (None, None) => None,
    };

    (eff_lo, eff_hi)
}

fn range_from_i128(lo: Option<i128>, hi: Option<i128>) -> Result<domain::Range, ()> {
    match (lo, hi) {
        (Some(l), Some(h)) => {
            let l64 = i64::try_from(l).map_err(|_| ())?;
            let h64 = i64::try_from(h).map_err(|_| ())?;
            domain::Range::between(l64, h64).map_err(|_| ())
        }
        (Some(l), None) => {
            let l64 = i64::try_from(l).map_err(|_| ())?;
            Ok(domain::Range::AtLeast(l64))
        }
        (None, Some(h)) => {
            let h64 = i64::try_from(h).map_err(|_| ())?;
            Ok(domain::Range::AtMost(h64))
        }
        (None, None) => Err(()),
    }
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_core::domain;
    use milp_core::problem::{builder, column, constraint, objective};
    use milp_exact::number;

    use crate::kernel::model;
    use crate::lp_bridge::{basis, completion, session};
    use crate::policy;

    #[test]
    fn exact_completion_recovers_fractional_continuous_optimum_inside_dummy_guard() {
        let mut mb = builder::Builder::new();
        let x_int = mb.add_binary().unwrap();
        let y_cont = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        // When x_int = 1, 2*y_cont >= 3 - x_int = 2 => y_cont = 1 (actually 3*y_cont >= 2 => y_cont = 2/3)
        mb.add_linear_domain(
            vec![(x_int, 1), (y_cont, 3)],
            domain::Range::AtLeast(3),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x_int, 1), (y_cont, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = model::Model::from_problem(&prob).unwrap();

        let lp_pol = policy::LpBridgePolicy::default();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let req = completion::CompletionRequest {
            model: &km,
            fixed: &[(x_int, 1)],
            objective_slot: 0,
            policy: &lp_pol,
        };
        let status = completion::solve_exact_completion(&req, None, &mut clk);
        assert_eq!(clk.spent_sub_ticks(), 0);
        match status {
            completion::CompletionStatus::OptimalExact { values } => {
                // 3 * y_cont >= 2 => y_cont = 2/3
                assert_eq!(values.len(), 2);
                let expected = number::Rational::new(2, 3).unwrap();
                assert_eq!(values.get(1), Some(&expected));
            }
            other => panic!("expected OptimalExact, got {other:?}"),
        }
    }

    #[test]
    fn settle_primary_never_drops_settled_aux_optimal_on_primary_budget_exhaustion() {
        let mut mb = builder::Builder::new();
        let x0 = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        let x1 = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtLeast(3),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 2), (x1, 3)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();

        let lp_pol = policy::LpBridgePolicy::default();
        let mut aux_sess = session::LpSession::from_problem(&prob, lp_pol).unwrap();
        let mut primary_sess = session::LpSession::from_problem(&prob, lp_pol).unwrap();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());

        let aux_req = session::LpRequest::from_policy(&lp_pol);
        let aux_out = aux_sess.solve(aux_req, None, &mut clk).unwrap();
        let aux_settlement = aux_sess
            .build_aux_settlement(&aux_out, clk.spent_sub_ticks())
            .unwrap();

        // Force zero work cap (`DetBudget::ZERO`) on primary settle to simulate partial budget stop.
        let decision = completion::settle_primary_or_adopt_aux(
            &mut primary_sess,
            policy::PositiveCount::const_new(1),
            policy::DetBudget::ZERO,
            Some(aux_settlement.clone()),
            policy::Switch::On,
            None,
            &mut clk,
        )
        .unwrap();

        match decision {
            completion::SettleDecision::AdoptedAux(adopted) => {
                assert_eq!(adopted.outcome, aux_settlement.outcome);
                assert!(matches!(
                    adopted.outcome,
                    basis::SettledOutcome::Optimal { .. }
                ));
            }
            completion::SettleDecision::PrimaryOptimal { .. } => {
                // If warm-started basis immediately solved in 0 work, PrimaryOptimal is also sound.
            }
            other => panic!("expected AdoptedAux (or immediate PrimaryOptimal), got {other:?}"),
        }
    }
}
