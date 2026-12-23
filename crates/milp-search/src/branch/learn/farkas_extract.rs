//! Narrow `i128` fast path and exact `BigInt` fallback for Farkas dual-infeasibility conflict
//! clause extraction.

use std::collections::BTreeMap;

use num_traits::Zero as _;

use milp_core::clock;
use milp_core::problem::{column, objective};
use milp_exact::integer;
use milp_model::kernel::conflict;
use milp_model::lp_bridge::session;

use super::farkas;
use crate::bigint_math;
use crate::branch::trail;

pub(super) fn extract_farkas_narrow(
    ctx: super::LearnContext<'_>,
    active_position: objective::Position,
    max_exp: i32,
    ray: &session::FarkasRay,
    branch_trail: &trail::BranchTrail,
    clauses: &conflict::ConflictStore,
) -> farkas::NarrowFarkas {
    let km = ctx.kernel_model;
    let mut ops = 0_u64;
    let mut validity_scope = ctx.base_validity;
    let mut terms_buf: Vec<(column::Id, i128)> = Vec::new();
    let mut rhs = 0_i128;

    for entry in &ray.entries {
        ops = ops.saturating_add(1);
        if entry.multiplier.numerator == 0 {
            continue;
        }
        let Ok(shift) = u32::try_from(max_exp - i32::from(entry.multiplier.exponent)) else {
            return farkas::NarrowFarkas::Overflow { ops };
        };
        let Some(int_mult) =
            farkas::checked_mul_pow2_i128(i128::from(entry.multiplier.numerator), shift)
        else {
            return farkas::NarrowFarkas::Overflow { ops };
        };
        let Some(neg_mult) = int_mult.checked_neg() else {
            return farkas::NarrowFarkas::Overflow { ops };
        };

        let Some((joined, range, terms, row_ops)) =
            farkas::resolve_farkas_row(ctx, ctx.active_level, &entry.origin, validity_scope)
        else {
            return farkas::NarrowFarkas::Done {
                analysis: None,
                ops,
            };
        };
        validity_scope = joined;
        ops = ops.saturating_add(row_ops);

        let (lo, hi) = range.bounds();
        let side_rhs = if neg_mult < 0 { lo } else { hi };
        let Some(row_rhs) = side_rhs else {
            return farkas::NarrowFarkas::Done {
                analysis: None,
                ops,
            };
        };
        let Some(rhs_term) = neg_mult.checked_mul(i128::from(row_rhs)) else {
            return farkas::NarrowFarkas::Overflow { ops };
        };
        let Some(next_rhs) = rhs.checked_add(rhs_term) else {
            return farkas::NarrowFarkas::Overflow { ops };
        };
        rhs = next_rhs;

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
            return farkas::NarrowFarkas::Overflow { ops };
        }
    }

    if terms_buf.is_empty() {
        return farkas::NarrowFarkas::Done {
            analysis: None,
            ops,
        };
    }

    terms_buf.sort_unstable_by_key(|&(col, _)| col);
    let mut acc: Vec<(column::Id, i128)> = Vec::new();
    let mut cur_col = None;
    let mut cur_val = 0_i128;

    enum FlushCol {
        Ok,
        Overflow,
        Invalid,
    }

    let mut flush_col = |col: column::Id, coeff: i128, rhs: &mut i128| -> FlushCol {
        ops = ops.saturating_add(1);
        if coeff == 0 {
            return FlushCol::Ok;
        }
        let Some(col_spec) = km.columns().get(col.slot()) else {
            return FlushCol::Invalid;
        };
        if col_spec.integrality != column::Integrality::Integer {
            let bound = if coeff > 0 {
                col_spec.lower.finite()
            } else {
                col_spec.upper.finite()
            };
            if let Some(b) = bound {
                let Some(prod) = coeff.checked_mul(i128::from(b)) else {
                    return FlushCol::Overflow;
                };
                let Some(next_rhs) = rhs.checked_sub(prod) else {
                    return FlushCol::Overflow;
                };
                *rhs = next_rhs;
                return FlushCol::Ok;
            }
        }
        acc.push((col, coeff));
        FlushCol::Ok
    };

    for &(col, val) in &terms_buf {
        if cur_col == Some(col) {
            let Some(sum) = cur_val.checked_add(val) else {
                return farkas::NarrowFarkas::Overflow { ops };
            };
            cur_val = sum;
        } else {
            if let Some(prev) = cur_col {
                match flush_col(prev, cur_val, &mut rhs) {
                    FlushCol::Ok => {}
                    FlushCol::Overflow => return farkas::NarrowFarkas::Overflow { ops },
                    FlushCol::Invalid => {
                        return farkas::NarrowFarkas::Done {
                            analysis: None,
                            ops,
                        };
                    }
                }
            }
            cur_col = Some(col);
            cur_val = val;
        }
    }
    if let Some(prev) = cur_col {
        match flush_col(prev, cur_val, &mut rhs) {
            FlushCol::Ok => {}
            FlushCol::Overflow => return farkas::NarrowFarkas::Overflow { ops },
            FlushCol::Invalid => {
                return farkas::NarrowFarkas::Done {
                    analysis: None,
                    ops,
                };
            }
        }
    }

    if acc.is_empty() {
        return farkas::NarrowFarkas::Done {
            analysis: None,
            ops,
        };
    }

    let support_columns: Vec<column::Id> = acc
        .iter()
        .map(|&(col, _)| col)
        .filter(|col| {
            km.columns()
                .get(col.slot())
                .is_some_and(|c| c.integrality == column::Integrality::Integer)
        })
        .collect();
    if support_columns.len() != acc.len() {
        return farkas::NarrowFarkas::Done {
            analysis: Some(farkas::FarkasConflictAnalysis {
                support_columns,
                initial_literals: Vec::new(),
                validity: validity_scope,
            }),
            ops,
        };
    }

    let mut g = 0_u128;
    for &(_, coeff) in &acc {
        ops = ops.saturating_add(1);
        let abs = coeff.unsigned_abs();
        g = if g == 0 {
            abs
        } else {
            integer::gcd_u128(g, abs)
        };
    }
    if g == 0 {
        return farkas::NarrowFarkas::Done {
            analysis: None,
            ops,
        };
    }
    let Ok(g_i128) = i128::try_from(g) else {
        return farkas::NarrowFarkas::Overflow { ops };
    };
    let Some(final_rhs) = rhs.checked_div_euclid(g_i128) else {
        return farkas::NarrowFarkas::Overflow { ops };
    };

    let mut min_act = 0_i128;
    let mut candidates = Vec::new();
    for &(col, coeff) in &acc {
        ops = ops.saturating_add(1);
        let reduced = coeff / g_i128;
        let Some(bound) = farkas::read_farkas_candidate_bound(ctx, col, reduced > 0, branch_trail)
        else {
            return farkas::NarrowFarkas::Done {
                analysis: None,
                ops,
            };
        };
        let Some(term) = reduced.checked_mul(i128::from(bound.bound_val)) else {
            return farkas::NarrowFarkas::Overflow { ops };
        };
        let Some(next_act) = min_act.checked_add(term) else {
            return farkas::NarrowFarkas::Overflow { ops };
        };
        min_act = next_act;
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

    let strictly_infeasible = min_act > final_rhs;
    let mut lits = Vec::new();
    let mut clause_ok = ctx.max_clause_len > 0 && strictly_infeasible;
    if clause_ok {
        let Some(slack_i128) = min_act
            .checked_sub(final_rhs)
            .and_then(|d| d.checked_sub(1))
        else {
            return farkas::NarrowFarkas::Overflow { ops };
        };
        let Ok(slack_u128) = u128::try_from(slack_i128) else {
            return farkas::NarrowFarkas::Overflow { ops };
        };
        if let Some((widened_lits, narrowed_val)) = farkas::widen_farkas_candidates(
            farkas::WidenEnv {
                ctx,
                active_position,
                branch_trail,
                clauses,
            },
            candidates,
            slack_u128,
            validity_scope,
            &mut ops,
        ) {
            lits = widened_lits;
            validity_scope = narrowed_val;
        } else {
            clause_ok = false;
        }
    }

    farkas::NarrowFarkas::Done {
        analysis: Some(farkas::finalize_farkas_analysis(
            if clause_ok && strictly_infeasible {
                farkas::FarkasClauseStatus::StrictlyInfeasible
            } else {
                farkas::FarkasClauseStatus::Excluded
            },
            ctx.max_clause_len,
            &lits,
            support_columns,
            validity_scope,
        )),
        ops,
    }
}

pub(super) fn extract_farkas_wide(
    ctx: super::LearnContext<'_>,
    active_position: objective::Position,
    max_exp: i32,
    ray: &session::FarkasRay,
    branch_trail: &trail::BranchTrail,
    clauses: &conflict::ConflictStore,
    clock: &mut clock::DetClock,
) -> Option<farkas::FarkasConflictAnalysis> {
    let km = ctx.kernel_model;
    let mut ops = 0_u64;
    let mut validity_scope = ctx.base_validity;
    let mut acc: BTreeMap<column::Id, num_bigint::BigInt> = BTreeMap::new();
    let mut rhs = num_bigint::BigInt::from(0_i64);

    for entry in &ray.entries {
        ops = ops.saturating_add(1);
        if entry.multiplier.numerator == 0 {
            continue;
        }
        let shift = usize::try_from(max_exp - i32::from(entry.multiplier.exponent)).ok()?;
        let neg_mult = -(num_bigint::BigInt::from(entry.multiplier.numerator) << shift);

        let Some((joined, range, terms, row_ops)) =
            farkas::resolve_farkas_row(ctx, ctx.active_level, &entry.origin, validity_scope)
        else {
            clock.record(clock::CounterFamily::CorrectionWide, ops.max(1));
            return None;
        };
        validity_scope = joined;
        ops = ops.saturating_add(row_ops);

        let ok = match terms {
            farkas::ResolvedRowTerms::Linear(slice) => farkas::accumulate_farkas_row(
                &mut acc,
                &mut rhs,
                &neg_mult,
                range,
                slice.iter().map(|t| (t.column, t.coeff)),
            ),
            farkas::ResolvedRowTerms::Unit(cols) => farkas::accumulate_farkas_row(
                &mut acc,
                &mut rhs,
                &neg_mult,
                range,
                cols.iter().map(|&c| (c, 1_i64)),
            ),
            farkas::ResolvedRowTerms::Pairs(pairs) => farkas::accumulate_farkas_row(
                &mut acc,
                &mut rhs,
                &neg_mult,
                range,
                pairs.iter().copied(),
            ),
        }
        .is_some();
        if !ok {
            clock.record(clock::CounterFamily::CorrectionWide, ops.max(1));
            return None;
        }
    }

    let mut to_remove = Vec::new();
    for (col, coeff) in &acc {
        ops = ops.saturating_add(1);
        if coeff.is_zero() {
            to_remove.push(*col);
            continue;
        }
        let Some(col_spec) = km.columns().get(col.slot()) else {
            clock.record(clock::CounterFamily::CorrectionWide, ops.max(1));
            return None;
        };
        if col_spec.integrality != column::Integrality::Integer {
            let bound = if coeff.sign() == num_bigint::Sign::Plus {
                col_spec.lower.finite()
            } else {
                col_spec.upper.finite()
            };
            if let Some(b) = bound {
                rhs -= coeff * num_bigint::BigInt::from(b);
                to_remove.push(*col);
            }
        }
    }
    for col in to_remove {
        acc.remove(&col);
    }
    if acc.is_empty() {
        clock.record(clock::CounterFamily::CorrectionWide, ops.max(1));
        return None;
    }

    let support_columns: Vec<column::Id> = acc
        .keys()
        .copied()
        .filter(|col| {
            km.columns()
                .get(col.slot())
                .is_some_and(|c| c.integrality == column::Integrality::Integer)
        })
        .collect();
    if support_columns.len() != acc.len() {
        clock.record(clock::CounterFamily::CorrectionWide, ops.max(1));
        return Some(farkas::FarkasConflictAnalysis {
            support_columns,
            initial_literals: Vec::new(),
            validity: validity_scope,
        });
    }

    let mut g = num_bigint::BigInt::from(0_i64);
    for coeff in acc.values() {
        ops = ops.saturating_add(coeff.bits().div_ceil(64).max(1));
        let abs = num_bigint::BigInt::from(coeff.magnitude().clone());
        g = if g.is_zero() {
            abs
        } else {
            integer::gcd_bigint(&g, &abs)
        };
    }
    if g.is_zero() {
        clock.record(clock::CounterFamily::CorrectionWide, ops.max(1));
        return None;
    }
    let final_rhs = bigint_math::floor_div(&rhs, &g);

    let mut min_act = num_bigint::BigInt::from(0_i64);
    let mut candidates = Vec::new();
    for (col, coeff) in &acc {
        ops = ops.saturating_add(1);
        let reduced = coeff / &g;
        let Some(bound) = farkas::read_farkas_candidate_bound(
            ctx,
            *col,
            reduced.sign() == num_bigint::Sign::Plus,
            branch_trail,
        ) else {
            clock.record(clock::CounterFamily::CorrectionWide, ops.max(1));
            return None;
        };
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

    let strictly_infeasible = min_act > final_rhs;
    let mut lits = Vec::new();
    let mut clause_ok = ctx.max_clause_len > 0 && strictly_infeasible;
    if clause_ok {
        let slack = &min_act - &final_rhs - num_bigint::BigInt::from(1_i8);
        if let Some((widened_lits, narrowed_val)) = farkas::widen_farkas_candidates(
            farkas::WidenEnv {
                ctx,
                active_position,
                branch_trail,
                clauses,
            },
            candidates,
            slack,
            validity_scope,
            &mut ops,
        ) {
            lits = widened_lits;
            validity_scope = narrowed_val;
        } else {
            clause_ok = false;
        }
    }

    clock.record(clock::CounterFamily::CorrectionWide, ops.max(1));

    Some(farkas::finalize_farkas_analysis(
        if clause_ok && strictly_infeasible {
            farkas::FarkasClauseStatus::StrictlyInfeasible
        } else {
            farkas::FarkasClauseStatus::Excluded
        },
        ctx.max_clause_len,
        &lits,
        support_columns,
        validity_scope,
    ))
}
