//! Exact basis solve orchestration (`B x_B = b`, `B^T y_N = c_B`).

use std::sync::atomic::AtomicBool;

use num_bigint::BigInt;
use num_traits::One as _;

use milp_exact::{linear, number};
use milp_simplex::engine::basis as simplex_basis;
use milp_simplex::solve::solution as simplex_solution;

use crate::solver::{verify, verify_dual, verify_primal};

#[derive(Clone, Copy)]
enum MatrixCollect {
    WithBasic,
    RhsOnly,
}

pub(crate) fn reconstruct_basis_exact(
    view: &simplex_solution::View<'_>,
    cols: &[verify::ActiveCol],
    rows: &[verify::RowView<'_>],
    costs_min: &[i64],
    offset_min: i128,
    need_duals: verify::NeedDuals,
    cancel: Option<&AtomicBool>,
) -> verify::BasisCheck {
    let Some(col_statuses) = cols
        .iter()
        .map(|col| view.status(col.id))
        .collect::<Option<Vec<_>>>()
    else {
        return verify::BasisCheck::InvalidBasis;
    };
    let Some(row_statuses) = rows
        .iter()
        .map(|row| view.row_status(row.id))
        .collect::<Option<Vec<_>>>()
    else {
        return verify::BasisCheck::InvalidBasis;
    };

    let mut col_to_basic = vec![u32::MAX; cols.len()];
    let mut basic_cols = Vec::new();
    let mut singly_steered = false;
    let mut doubly_steered_nonzero = false;
    for (c_idx, (col, &status)) in cols.iter().zip(&col_statuses).enumerate() {
        match status {
            simplex_basis::Status::Basic => {
                let (Ok(b_slot), Ok(c_slot)) =
                    (u32::try_from(basic_cols.len()), u32::try_from(c_idx))
                else {
                    return verify::BasisCheck::InvalidBasis;
                };
                if let Some(dst) = col_to_basic.get_mut(c_idx) {
                    *dst = b_slot;
                }
                basic_cols.push(c_slot);
            }
            simplex_basis::Status::Lower if col.free_lower.is_free() => {
                if !col.free_upper.is_free() {
                    singly_steered = true;
                } else if col.lower != 0 {
                    doubly_steered_nonzero = true;
                }
            }
            simplex_basis::Status::Upper if col.free_upper.is_free() => {
                if !col.free_lower.is_free() {
                    singly_steered = true;
                } else if col.upper != 0 {
                    doubly_steered_nonzero = true;
                }
            }
            simplex_basis::Status::Lower | simplex_basis::Status::Upper => {}
        }
    }

    let mut nonbasic_rows = Vec::new();
    for (r_idx, &status) in row_statuses.iter().enumerate() {
        if status != simplex_basis::Status::Basic {
            let Ok(r_slot) = u32::try_from(r_idx) else {
                return verify::BasisCheck::InvalidBasis;
            };
            nonbasic_rows.push(r_slot);
        }
    }
    if basic_cols.len() != nonbasic_rows.len() {
        return verify::BasisCheck::InvalidBasis;
    }

    let initial_steering = if singly_steered {
        verify::SteeringMode::AllowSteered
    } else {
        verify::SteeringMode::ExactOnly
    };
    let Some(nonbasic_vals) = verify::collect_nonbasic_vals(cols, &col_statuses, initial_steering)
    else {
        return verify::BasisCheck::InvalidBasis;
    };
    let ctx = verify::EvalContext {
        problem: verify::VerifyProblem {
            cols,
            rows,
            costs_min,
            offset_min,
        },
        basis: verify::BasisStatuses {
            col_statuses: &col_statuses,
            row_statuses: &row_statuses,
            col_to_basic: &col_to_basic,
            nonbasic_rows: &nonbasic_rows,
        },
        need_duals,
    };

    let k = basic_cols.len();
    if k == 0 {
        let one = BigInt::one();
        let Some(Some((duals_min, reduced_costs_min))) =
            verify_dual::verify_duals_fast(&ctx, &[], &one)
        else {
            return verify::BasisCheck::InvalidBasis;
        };
        let primal_out = verify_primal::verify_primals_fast(&ctx, &nonbasic_vals, &[], &one)
            .or_else(|| {
                if singly_steered || !doubly_steered_nonzero {
                    return None;
                }
                let steered = verify::collect_nonbasic_vals(
                    cols,
                    &col_statuses,
                    verify::SteeringMode::AllowSteered,
                )?;
                verify_primal::verify_primals_fast(&ctx, &steered, &[], &one)
            });
        let Some(primal_check) = primal_out else {
            return verify::BasisCheck::InvalidBasis;
        };
        return verified_optimal_from_check(primal_check, duals_min, reduced_costs_min);
    }

    let Some(NonbasicRhs {
        rhs: primal_rhs,
        basic_rows: primal_rows,
    }) = build_nonbasic_rhs(
        rows,
        &nonbasic_rows,
        &row_statuses,
        &col_to_basic,
        &nonbasic_vals,
        MatrixCollect::WithBasic,
    )
    else {
        return verify::BasisCheck::InvalidBasis;
    };
    let dual_rhs: Vec<BigInt> = basic_cols
        .iter()
        .map(|&c_slot| {
            let cost = usize::try_from(c_slot)
                .ok()
                .and_then(|i| costs_min.get(i).copied())
                .unwrap_or(0);
            BigInt::from(cost)
        })
        .collect();

    let Some(pair) = linear::solve_pair_i64_scaled(
        k,
        &primal_rows,
        &primal_rhs,
        &dual_rhs,
        linear::Limit::Unlimited,
        cancel,
    ) else {
        return verify::BasisCheck::InvalidBasis;
    };
    let ((mut x_b_nums, mut x_den), (mut y_n_nums, mut y_den)) = pair.solution;
    verify::normalize_positive_den(&mut x_b_nums, &mut x_den);
    verify::normalize_positive_den(&mut y_n_nums, &mut y_den);

    let Some(Some((duals_min, reduced_costs_min))) =
        verify_dual::verify_duals_fast(&ctx, &y_n_nums, &y_den)
    else {
        return verify::BasisCheck::InvalidBasis;
    };

    if let Some(primal_check) =
        verify_primal::verify_primals_fast(&ctx, &nonbasic_vals, &x_b_nums, &x_den)
    {
        return verified_optimal_from_check(primal_check, duals_min, reduced_costs_min);
    }

    if !singly_steered && doubly_steered_nonzero {
        let Some(steered_vals) =
            verify::collect_nonbasic_vals(cols, &col_statuses, verify::SteeringMode::AllowSteered)
        else {
            return verify::BasisCheck::InvalidBasis;
        };
        let Some(NonbasicRhs {
            rhs: steered_rhs, ..
        }) = build_nonbasic_rhs(
            rows,
            &nonbasic_rows,
            &row_statuses,
            &col_to_basic,
            &steered_vals,
            MatrixCollect::RhsOnly,
        )
        else {
            return verify::BasisCheck::InvalidBasis;
        };
        let Some(solved) = linear::solve_i64_scaled(
            k,
            &primal_rows,
            &steered_rhs,
            linear::Limit::Unlimited,
            cancel,
        ) else {
            return verify::BasisCheck::InvalidBasis;
        };
        let (mut x2_nums, mut x2_den) = solved.solution;
        verify::normalize_positive_den(&mut x2_nums, &mut x2_den);
        if let Some(primal_check) =
            verify_primal::verify_primals_fast(&ctx, &steered_vals, &x2_nums, &x2_den)
        {
            return verified_optimal_from_check(primal_check, duals_min, reduced_costs_min);
        }
    }

    verify::BasisCheck::InvalidBasis
}

fn verified_optimal_from_check(
    primal_check: verify::PrimalCheck,
    duals_min: Vec<number::Rational>,
    reduced_costs_min: Vec<number::Rational>,
) -> verify::BasisCheck {
    let opt = match primal_check {
        verify::PrimalCheck::Exact {
            objective_min,
            primals,
        } => verify::VerifiedOptimal {
            objective_min,
            primals,
            duals_min,
            reduced_costs_min,
            scaled_parts: None,
        },
        verify::PrimalCheck::Scaled {
            primal_nums,
            objective_min_num,
            common_den,
        } => verify::VerifiedOptimal {
            objective_min: number::Rational::zero(),
            primals: Vec::new(),
            duals_min,
            reduced_costs_min,
            scaled_parts: Some(verify::ScaledDualParts {
                primal_nums,
                objective_min_num,
                common_den,
            }),
        },
    };

    verify::BasisCheck::Optimal(Box::new(opt))
}

struct NonbasicRhs {
    rhs: Vec<BigInt>,
    basic_rows: Vec<Vec<(u32, i64)>>,
}

fn build_nonbasic_rhs(
    rows: &[verify::RowView<'_>],
    nonbasic_rows: &[u32],
    row_statuses: &[simplex_basis::Status],
    col_to_basic: &[u32],
    nonbasic_vals: &[i64],
    collect: MatrixCollect,
) -> Option<NonbasicRhs> {
    let want_basic = matches!(collect, MatrixCollect::WithBasic);
    let mut primal_rhs = Vec::with_capacity(nonbasic_rows.len());
    let mut primal_rows = if want_basic {
        Vec::with_capacity(nonbasic_rows.len())
    } else {
        Vec::new()
    };
    for &r_slot in nonbasic_rows {
        let r_idx = usize::try_from(r_slot).ok()?;
        let row = rows.get(r_idx)?;
        let status = *row_statuses.get(r_idx)?;
        let side = match verify::nonbasic_row_side(row, status) {
            Some(s) => s,
            None => {
                return None;
            }
        };
        let mut rhs_small = Some(i128::from(side));
        let mut rhs_big: Option<BigInt> = None;
        let mut b_terms = Vec::new();

        for &(c_slot, coeff) in row.terms {
            let c_idx = usize::try_from(c_slot).ok()?;
            let &b_slot = col_to_basic.get(c_idx)?;
            if b_slot != u32::MAX {
                if want_basic {
                    b_terms.push((b_slot, coeff));
                }
                continue;
            }
            let &nb_val = nonbasic_vals.get(c_idx)?;
            if nb_val == 0 {
                continue;
            }
            if let Some(acc) = rhs_small {
                if let Some(prod) = i128::from(coeff).checked_mul(i128::from(nb_val))
                    && let Some(next) = acc.checked_sub(prod)
                {
                    rhs_small = Some(next);
                    continue;
                }
                rhs_big = Some(BigInt::from(acc) - BigInt::from(coeff) * BigInt::from(nb_val));
                rhs_small = None;
            } else if let Some(ref mut big) = rhs_big {
                *big -= BigInt::from(coeff) * BigInt::from(nb_val);
            }
        }
        if want_basic {
            primal_rows.push(b_terms);
        }
        primal_rhs.push(match (rhs_small, rhs_big) {
            (Some(s), _) => BigInt::from(s),
            (None, Some(b)) => b,
            (None, None) => return None,
        });
    }

    Some(NonbasicRhs {
        rhs: primal_rhs,
        basic_rows: primal_rows,
    })
}
