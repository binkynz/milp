//! Rational fallback primal-dual basis reconstruction for non-square active partitions.

use std::collections::BTreeMap;

use num_traits::{One as _, Zero as _};

use milp_core::clock;
use milp_exact::linear;

use crate::verify;

pub(super) fn reconstruct_rational_fallback_deferred(
    ctx: &verify::EvalContext<'_>,
    nonbasic_vals: &[i64],
    limit: linear::Limit,
    abort: Option<&clock::CancelToken>,
) -> Option<super::DeferredBasis> {
    let basic_count = ctx.col_to_basic.iter().filter(|&&b| b != u32::MAX).count();
    if basic_count == 0 && ctx.nonbasic_rows.is_empty() {
        let one = num_bigint::BigInt::one();
        let duals = verify::dual::verify_duals_deferred(ctx, &[], &one)?;
        let obj = verify::primal::verify_primals_deferred(ctx, nonbasic_vals, &[], &one)?;
        let primal = super::pack_deferred_primal(
            nonbasic_vals.to_vec(),
            ctx.col_to_basic.to_vec(),
            Vec::new(),
            one,
            obj,
        );
        return Some(super::DeferredBasis { primal, duals });
    }
    if ctx.nonbasic_rows.len() < basic_count {
        return None;
    }

    let mut eqs: Vec<(
        BTreeMap<usize, num_rational::BigRational>,
        num_rational::BigRational,
    )> = Vec::with_capacity(ctx.nonbasic_rows.len());
    for &r_slot in ctx.nonbasic_rows {
        let r_idx = r_slot as usize;
        let row = ctx.rows.get(r_idx)?;
        let status = *ctx.row_statuses.get(r_idx)?;
        let side = verify::nonbasic_row_side(row, status)?;
        let mut rhs = super::RhsAcc::new(i128::from(side));
        let mut map = BTreeMap::new();
        for &(c_idx, coeff) in row.terms {
            let &b_slot = ctx.col_to_basic.get(c_idx)?;
            if b_slot == u32::MAX {
                let &nb_val = nonbasic_vals.get(c_idx)?;
                if nb_val != 0 {
                    rhs.sub_prod(coeff, nb_val);
                }
            } else {
                *map.entry(b_slot as usize)
                    .or_insert_with(num_rational::BigRational::zero) +=
                    num_rational::BigRational::from_integer(num_bigint::BigInt::from(coeff));
            }
        }
        eqs.push((
            map,
            num_rational::BigRational::from_integer(rhs.into_bigint()),
        ));
    }

    let flag = abort.map(clock::CancelToken::as_atomic);
    let solved =
        linear::solve_rational_scaled_with(eqs, linear::DixonPolicy::AlwaysFirst, limit, flag)?;
    let (numer_map, mut common_den) = solved.solution;
    if common_den.is_zero() {
        return None;
    }
    let mut x_b_nums = Vec::with_capacity(basic_count);
    for b_idx in 0..basic_count {
        x_b_nums.push(numer_map.get(&b_idx)?.clone());
    }
    verify::normalize_positive_den(&mut x_b_nums, &mut common_den);
    let obj = verify::primal::verify_primals_deferred(ctx, nonbasic_vals, &x_b_nums, &common_den)?;

    let (y_n_nums, y_den) = solve_fallback_duals(ctx, basic_count, limit, flag)?;
    let duals = verify::dual::verify_duals_deferred(ctx, &y_n_nums, &y_den)?;
    let primal = super::pack_deferred_primal(
        nonbasic_vals.to_vec(),
        ctx.col_to_basic.to_vec(),
        x_b_nums,
        common_den,
        obj,
    );

    Some(super::DeferredBasis { primal, duals })
}

fn solve_fallback_duals(
    ctx: &verify::EvalContext<'_>,
    basic_count: usize,
    limit: linear::Limit,
    abort: Option<&std::sync::atomic::AtomicBool>,
) -> Option<(Vec<num_bigint::BigInt>, num_bigint::BigInt)> {
    let nb_count = ctx.nonbasic_rows.len();
    if basic_count == 0 {
        return Some((
            vec![num_bigint::BigInt::zero(); nb_count],
            num_bigint::BigInt::one(),
        ));
    }

    let mut dual_rows: Vec<BTreeMap<usize, num_rational::BigRational>> =
        vec![BTreeMap::new(); basic_count];
    let mut dual_rhs: Vec<num_rational::BigRational> =
        vec![num_rational::BigRational::zero(); basic_count];
    for (c_idx, &b_slot) in ctx.col_to_basic.iter().enumerate() {
        if b_slot == u32::MAX {
            continue;
        }
        let cost = ctx.costs_min.get(c_idx).copied()?;
        if let Some(dst) = dual_rhs.get_mut(b_slot as usize) {
            *dst = num_rational::BigRational::from_integer(num_bigint::BigInt::from(cost));
        }
    }

    for (n_slot, &r_slot) in ctx.nonbasic_rows.iter().enumerate() {
        let row = ctx.rows.get(r_slot as usize)?;
        for &(c_idx, coeff) in row.terms {
            if coeff == 0 {
                continue;
            }
            let &b_slot = ctx.col_to_basic.get(c_idx)?;
            if b_slot == u32::MAX {
                continue;
            }
            let map = dual_rows.get_mut(b_slot as usize)?;
            *map.entry(n_slot)
                .or_insert_with(num_rational::BigRational::zero) +=
                num_rational::BigRational::from_integer(num_bigint::BigInt::from(coeff));
        }
    }

    let eqs: Vec<_> = dual_rows.into_iter().zip(dual_rhs).collect();
    let solved = if nb_count <= basic_count {
        linear::solve_rational_scaled_with(eqs, linear::DixonPolicy::AlwaysFirst, limit, abort)?
    } else {
        linear::solve_rational_scaled_with(
            eqs.clone(),
            linear::DixonPolicy::AlwaysFirst,
            limit,
            abort,
        )
        .or_else(|| {
            let restricted = eqs
                .into_iter()
                .map(|(mut map, rhs)| {
                    map.retain(|&n_slot, _| n_slot < basic_count);
                    (map, rhs)
                })
                .collect();
            linear::solve_rational_scaled_with(
                restricted,
                linear::DixonPolicy::AlwaysFirst,
                limit,
                abort,
            )
        })?
    };
    let (numer_map, mut common_den) = solved.solution;
    if common_den.is_zero() {
        return None;
    }
    let mut y_n_nums = Vec::with_capacity(nb_count);
    for n_idx in 0..nb_count {
        y_n_nums.push(
            numer_map
                .get(&n_idx)
                .cloned()
                .unwrap_or_else(num_bigint::BigInt::zero),
        );
    }
    verify::normalize_positive_den(&mut y_n_nums, &mut common_den);
    Some((y_n_nums, common_den))
}

#[cfg(test)]
mod tests {
    use milp_core::domain;
    use milp_exact::linear;
    use milp_simplex::session::snapshot as simplex_snapshot;

    use crate::verify;

    #[test]
    fn reconstruct_rational_fallback_requires_dual_verification() {
        // One variable x in [0, 10], minimize x, two redundant active equality rows:
        // x = 5 and x = 5. Non-square (2 nonbasic rows, 1 basic col).
        // Primal x = 5 is feasible; with c = 1, y1 + y2 = 1 is dual feasible for any y1, y2
        // (both rows are equalities), so let's instead make both rows AtLeast(5):
        // Then primal x = 5 is optimal (y = (1, 0) >= 0, rc = 0).
        // Whereas with c = -1, y1 + y2 = -1 has NO solution with y >= 0 (dual infeasible!).
        let cols = [verify::ActiveCol {
            lower: 0,
            upper: 10,
            free_lower: verify::SideFreedom::Bounded,
            free_upper: verify::SideFreedom::Bounded,
        }];
        let terms = [(0_usize, 1_i64)];
        let rows = [
            verify::RowInfo {
                terms: &terms,
                range: Some(domain::Range::AtLeast(5)),
                box_lower: 5,
                box_upper: 10,
                free_lower: verify::SideFreedom::Bounded,
                free_upper: verify::SideFreedom::Free,
            },
            verify::RowInfo {
                terms: &terms,
                range: Some(domain::Range::AtLeast(5)),
                box_lower: 5,
                box_upper: 10,
                free_lower: verify::SideFreedom::Bounded,
                free_upper: verify::SideFreedom::Free,
            },
        ];
        let col_statuses = [simplex_snapshot::Status::Basic];
        let row_statuses = [
            simplex_snapshot::Status::Lower,
            simplex_snapshot::Status::Lower,
        ];
        let col_to_basic = [0_u32];
        let nonbasic_rows = [0_u32, 1_u32];
        let nonbasic_vals = [0_i64];

        let bad_costs = [-1_i64];
        let bad_ctx = verify::EvalContext {
            cols: &cols,
            rows: &rows,
            costs_min: &bad_costs,
            offset_min: 0,
            col_statuses: &col_statuses,
            row_statuses: &row_statuses,
            col_to_basic: &col_to_basic,
            nonbasic_rows: &nonbasic_rows,
            need_duals: verify::NeedDuals::ScaledOnly,
        };
        assert!(
            super::reconstruct_rational_fallback_deferred(
                &bad_ctx,
                &nonbasic_vals,
                linear::Limit::Unlimited,
                None,
            )
            .is_none(),
            "primal-feasible non-square basis with infeasible duals must be rejected"
        );

        let good_costs = [1_i64];
        let good_ctx = verify::EvalContext {
            costs_min: &good_costs,
            need_duals: verify::NeedDuals::Yes,
            ..bad_ctx
        };
        let ok = super::reconstruct_rational_fallback_deferred(
            &good_ctx,
            &nonbasic_vals,
            linear::Limit::Unlimited,
            None,
        )
        .expect("dual-feasible non-square basis must verify");
        let verify::DualCheck::Exact {
            duals_min,
            reduced_costs_min,
        } = ok.duals.materialize(rows.len()).expect("materialize duals")
        else {
            panic!("expected exact dual check");
        };
        assert_eq!(duals_min.len(), 2);
        assert_eq!(reduced_costs_min.len(), 1);
    }
}
