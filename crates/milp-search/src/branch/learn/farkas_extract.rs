//! Narrow `i128` fast path and exact `BigInt` fallback for Farkas dual-infeasibility conflict
//! clause extraction.

use std::collections::BTreeMap;

use num_traits::Zero as _;

use milp_core::clock;
use milp_core::problem::{column, objective};
use milp_core::space::validity;
use milp_exact::integer;
use milp_model::kernel::{conflict, model};

use super::farkas;
use crate::branch::trail;

/// Ray rows summed into one inequality `terms <= rhs`, with the validity they share.
struct Aggregate<Terms, Weight> {
    terms: Terms,
    rhs: Weight,
    validity: validity::Validity,
}

/// Integer columns among `cols`, in their given order.
fn integer_support(km: &model::Model, cols: impl Iterator<Item = column::Id>) -> Vec<column::Id> {
    cols.filter(|col| {
        km.columns()
            .get(col.slot())
            .is_some_and(|c| c.integrality == column::Integrality::Integer)
    })
    .collect()
}

/// Widens `candidates` into a clause by `slack`, or keeps only the support when there is none.
fn widen_and_finalize<W: farkas::ExactWeight>(
    env: farkas::WidenEnv<'_>,
    candidates: Vec<farkas::DualProofCandidate<W>>,
    slack: Option<W>,
    support_columns: Vec<column::Id>,
    validity: validity::Validity,
    ops: &mut u64,
) -> farkas::FarkasConflictAnalysis {
    let widened = slack
        .and_then(|slack| farkas::widen_farkas_candidates(env, candidates, slack, validity, ops));
    let (status, lits, validity) = match widened {
        Some((lits, narrowed)) => (
            farkas::FarkasClauseStatus::StrictlyInfeasible,
            lits,
            narrowed,
        ),
        None => (farkas::FarkasClauseStatus::Excluded, Vec::new(), validity),
    };

    farkas::finalize_farkas_analysis(
        status,
        env.ctx.max_clause_len,
        &lits,
        support_columns,
        validity,
    )
}

/// Why the `i128` path ends without an analysis.
enum NarrowStop {
    NoConflict,
    Overflow,
}

pub(super) fn extract_farkas_narrow(
    ctx: super::LearnContext<'_>,
    active_position: objective::Position,
    charged: &farkas::ChargedRows<'_>,
    branch_trail: &trail::BranchTrail,
    clauses: &conflict::ConflictStore,
) -> farkas::NarrowFarkas {
    let env = farkas::WidenEnv {
        ctx,
        active_position,
        branch_trail,
        clauses,
    };
    let mut ops = 0_u64;

    match analyze_narrow(env, charged, &mut ops) {
        Ok(analysis) => farkas::NarrowFarkas::Done {
            analysis: Some(analysis),
            ops,
        },
        Err(NarrowStop::NoConflict) => farkas::NarrowFarkas::Done {
            analysis: None,
            ops,
        },
        Err(NarrowStop::Overflow) => farkas::NarrowFarkas::Overflow { ops },
    }
}

fn analyze_narrow(
    env: farkas::WidenEnv<'_>,
    charged: &farkas::ChargedRows<'_>,
    ops: &mut u64,
) -> Result<farkas::FarkasConflictAnalysis, NarrowStop> {
    let km = env.ctx.kernel_model;
    let mut sum = aggregate_narrow(env.ctx, charged, ops)?;
    let acc = eliminate_continuous_narrow(km, &mut sum, ops)?;
    if acc.is_empty() {
        return Err(NarrowStop::NoConflict);
    }

    let support_columns = integer_support(km, acc.iter().map(|&(col, _)| col));
    if support_columns.len() != acc.len() {
        return Ok(farkas::FarkasConflictAnalysis {
            support_columns,
            initial_literals: Vec::new(),
            validity: sum.validity,
        });
    }

    let mut g = 0_u128;
    for &(_, coeff) in &acc {
        *ops = ops.saturating_add(1);
        let abs = coeff.unsigned_abs();
        g = if g == 0 {
            abs
        } else {
            integer::gcd_u128(g, abs)
        };
    }
    if g == 0 {
        return Err(NarrowStop::NoConflict);
    }
    let g = i128::try_from(g).map_err(|_| NarrowStop::Overflow)?;
    let final_rhs = sum.rhs.checked_div_euclid(g).ok_or(NarrowStop::Overflow)?;

    let mut min_act = 0_i128;
    let mut candidates = Vec::new();
    for &(col, coeff) in &acc {
        *ops = ops.saturating_add(1);
        let reduced = coeff / g;
        let bound =
            farkas::read_farkas_candidate_bound(env.ctx, col, reduced > 0, env.branch_trail)
                .ok_or(NarrowStop::NoConflict)?;
        min_act = reduced
            .checked_mul(i128::from(bound.bound_val))
            .and_then(|term| min_act.checked_add(term))
            .ok_or(NarrowStop::Overflow)?;
        if !bound.at_root {
            candidates.push(farkas::DualProofCandidate {
                col,
                side_used: bound.side_used,
                bound_val: bound.bound_val,
                root_bound: bound.root_bound,
                abs_coeff: reduced.unsigned_abs(),
                origin: bound.origin,
            });
        }
    }

    let slack = if env.ctx.max_clause_len > 0 && min_act > final_rhs {
        let slack = min_act
            .checked_sub(final_rhs)
            .and_then(|d| d.checked_sub(1))
            .and_then(|d| u128::try_from(d).ok())
            .ok_or(NarrowStop::Overflow)?;
        Some(slack)
    } else {
        None
    };

    Ok(widen_and_finalize(
        env,
        candidates,
        slack,
        support_columns,
        sum.validity,
        ops,
    ))
}

/// Sums the charged rows over their common power-of-two denominator, leaving repeated columns
/// unmerged.
fn aggregate_narrow(
    ctx: super::LearnContext<'_>,
    charged: &farkas::ChargedRows<'_>,
    ops: &mut u64,
) -> Result<Aggregate<Vec<(column::Id, i128)>, i128>, NarrowStop> {
    let mut validity_scope = ctx.base_validity;
    let mut terms_buf: Vec<(column::Id, i128)> = Vec::new();
    let mut rhs = 0_i128;

    for row in &charged.rows {
        *ops = ops.saturating_add(1);
        let neg_mult = u32::try_from(charged.max_exp - i32::from(row.multiplier.exponent))
            .ok()
            .and_then(|shift| {
                farkas::checked_mul_pow2_i128(i128::from(row.multiplier.numerator), shift)
            })
            .and_then(i128::checked_neg)
            .ok_or(NarrowStop::Overflow)?;

        let (joined, terms, row_ops) =
            farkas::resolve_farkas_row(ctx, ctx.active_level, row.origin, validity_scope)
                .ok_or(NarrowStop::NoConflict)?;
        validity_scope = joined;
        *ops = ops.saturating_add(row_ops);

        rhs = neg_mult
            .checked_mul(i128::from(row.rhs))
            .and_then(|term| rhs.checked_add(term))
            .ok_or(NarrowStop::Overflow)?;

        let mut push_term = |col: column::Id, coeff: i64| -> bool {
            if coeff == 0 {
                return true;
            }
            let Some(prod) = neg_mult.checked_mul(i128::from(coeff)) else {
                return false;
            };
            terms_buf.push((col, prod));
            true
        };
        let terms_ok = match terms {
            farkas::ResolvedRowTerms::Linear(slice) => {
                slice.iter().all(|t| push_term(t.column, t.coeff))
            }
            farkas::ResolvedRowTerms::Unit(cols) => cols.iter().all(|&c| push_term(c, 1_i64)),
            farkas::ResolvedRowTerms::Pairs(pairs) => pairs.iter().all(|&(c, w)| push_term(c, w)),
        };
        if !terms_ok {
            return Err(NarrowStop::Overflow);
        }
    }

    Ok(Aggregate {
        terms: terms_buf,
        rhs,
        validity: validity_scope,
    })
}

/// Merges repeated columns and moves bounded continuous ones into the right-hand side.
fn eliminate_continuous_narrow(
    km: &model::Model,
    sum: &mut Aggregate<Vec<(column::Id, i128)>, i128>,
    ops: &mut u64,
) -> Result<Vec<(column::Id, i128)>, NarrowStop> {
    sum.terms.sort_unstable_by_key(|&(col, _)| col);
    let mut acc: Vec<(column::Id, i128)> = Vec::new();
    for run in sum.terms.chunk_by(|a, b| a.0 == b.0) {
        let Some(&(col, _)) = run.first() else {
            continue;
        };
        let coeff = run
            .iter()
            .try_fold(0_i128, |total, &(_, val)| total.checked_add(val))
            .ok_or(NarrowStop::Overflow)?;
        *ops = ops.saturating_add(1);
        if coeff == 0 {
            continue;
        }
        let col_spec = km.columns().get(col.slot()).ok_or(NarrowStop::NoConflict)?;
        if col_spec.integrality != column::Integrality::Integer {
            let bound = if coeff > 0 {
                col_spec.lower.finite()
            } else {
                col_spec.upper.finite()
            };
            if let Some(b) = bound {
                sum.rhs = coeff
                    .checked_mul(i128::from(b))
                    .and_then(|prod| sum.rhs.checked_sub(prod))
                    .ok_or(NarrowStop::Overflow)?;
                continue;
            }
        }
        acc.push((col, coeff));
    }

    Ok(acc)
}

pub(super) fn extract_farkas_wide(
    ctx: super::LearnContext<'_>,
    active_position: objective::Position,
    charged: &farkas::ChargedRows<'_>,
    branch_trail: &trail::BranchTrail,
    clauses: &conflict::ConflictStore,
    clock: &mut clock::DetClock,
) -> Option<farkas::FarkasConflictAnalysis> {
    let env = farkas::WidenEnv {
        ctx,
        active_position,
        branch_trail,
        clauses,
    };
    let mut ops = 0_u64;
    let analysis = analyze_wide(env, charged, &mut ops);
    clock.record(clock::CounterFamily::CorrectionWide, ops.max(1));

    analysis
}

fn analyze_wide(
    env: farkas::WidenEnv<'_>,
    charged: &farkas::ChargedRows<'_>,
    ops: &mut u64,
) -> Option<farkas::FarkasConflictAnalysis> {
    let km = env.ctx.kernel_model;
    let mut sum = aggregate_wide(env.ctx, charged, ops)?;
    eliminate_continuous_wide(km, &mut sum, ops)?;
    let acc = &sum.terms;
    if acc.is_empty() {
        return None;
    }

    let support_columns = integer_support(km, acc.keys().copied());
    if support_columns.len() != acc.len() {
        return Some(farkas::FarkasConflictAnalysis {
            support_columns,
            initial_literals: Vec::new(),
            validity: sum.validity,
        });
    }

    let mut g = num_bigint::BigInt::from(0_i64);
    for coeff in acc.values() {
        *ops = ops.saturating_add(coeff.bits().div_ceil(64).max(1));
        let abs = num_bigint::BigInt::from(coeff.magnitude().clone());
        g = if g.is_zero() {
            abs
        } else {
            integer::gcd_bigint(&g, &abs)
        };
    }
    if g.is_zero() {
        return None;
    }
    let final_rhs = integer::bigint_floor_div(&sum.rhs, &g);

    let mut min_act = num_bigint::BigInt::from(0_i64);
    let mut candidates = Vec::new();
    for (col, coeff) in acc {
        *ops = ops.saturating_add(1);
        let reduced = coeff / &g;
        let bound = farkas::read_farkas_candidate_bound(
            env.ctx,
            *col,
            reduced.sign() == num_bigint::Sign::Plus,
            env.branch_trail,
        )?;
        min_act += &reduced * num_bigint::BigInt::from(bound.bound_val);
        if !bound.at_root {
            candidates.push(farkas::DualProofCandidate {
                col: *col,
                side_used: bound.side_used,
                bound_val: bound.bound_val,
                root_bound: bound.root_bound,
                abs_coeff: num_bigint::BigInt::from(reduced.magnitude().clone()),
                origin: bound.origin,
            });
        }
    }

    let slack = (env.ctx.max_clause_len > 0 && min_act > final_rhs)
        .then(|| &min_act - &final_rhs - num_bigint::BigInt::from(1_i8));

    Some(widen_and_finalize(
        env,
        candidates,
        slack,
        support_columns,
        sum.validity,
        ops,
    ))
}

/// Sums the charged rows over their common power-of-two denominator.
fn aggregate_wide(
    ctx: super::LearnContext<'_>,
    charged: &farkas::ChargedRows<'_>,
    ops: &mut u64,
) -> Option<Aggregate<BTreeMap<column::Id, num_bigint::BigInt>, num_bigint::BigInt>> {
    let mut validity_scope = ctx.base_validity;
    let mut acc: BTreeMap<column::Id, num_bigint::BigInt> = BTreeMap::new();
    let mut rhs = num_bigint::BigInt::from(0_i64);

    for row in &charged.rows {
        *ops = ops.saturating_add(1);
        // `max_exp` is the largest exponent in `rows`, so the shift is never negative.
        let shift = usize::try_from(charged.max_exp - i32::from(row.multiplier.exponent)).ok()?;
        let neg_mult = -(num_bigint::BigInt::from(row.multiplier.numerator) << shift);

        let (joined, terms, row_ops) =
            farkas::resolve_farkas_row(ctx, ctx.active_level, row.origin, validity_scope)?;
        validity_scope = joined;
        *ops = ops.saturating_add(row_ops);

        match terms {
            farkas::ResolvedRowTerms::Linear(slice) => farkas::accumulate_farkas_row(
                &mut acc,
                &mut rhs,
                &neg_mult,
                row.rhs,
                slice.iter().map(|t| (t.column, t.coeff)),
            ),
            farkas::ResolvedRowTerms::Unit(cols) => farkas::accumulate_farkas_row(
                &mut acc,
                &mut rhs,
                &neg_mult,
                row.rhs,
                cols.iter().map(|&c| (c, 1_i64)),
            ),
            farkas::ResolvedRowTerms::Pairs(pairs) => farkas::accumulate_farkas_row(
                &mut acc,
                &mut rhs,
                &neg_mult,
                row.rhs,
                pairs.iter().copied(),
            ),
        }
    }

    Some(Aggregate {
        terms: acc,
        rhs,
        validity: validity_scope,
    })
}

/// Drops cancelled columns and moves bounded continuous ones into the right-hand side.
fn eliminate_continuous_wide(
    km: &model::Model,
    sum: &mut Aggregate<BTreeMap<column::Id, num_bigint::BigInt>, num_bigint::BigInt>,
    ops: &mut u64,
) -> Option<()> {
    let mut to_remove = Vec::new();
    for (col, coeff) in &sum.terms {
        *ops = ops.saturating_add(1);
        if coeff.is_zero() {
            to_remove.push(*col);
            continue;
        }
        let col_spec = km.columns().get(col.slot())?;
        if col_spec.integrality != column::Integrality::Integer {
            let bound = if coeff.sign() == num_bigint::Sign::Plus {
                col_spec.lower.finite()
            } else {
                col_spec.upper.finite()
            };
            if let Some(b) = bound {
                sum.rhs -= coeff * num_bigint::BigInt::from(b);
                to_remove.push(*col);
            }
        }
    }
    for col in to_remove {
        sum.terms.remove(&col);
    }

    Some(())
}
