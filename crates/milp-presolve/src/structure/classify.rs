use milp_core::domain;
use milp_core::model::{column, problem};
use milp_lp::structure::tables;

use crate::scheduler;
use crate::working::row as working_row;

/// Populates [`tables::RowClasses`] for every finite side of every row in `problem`, tagged
/// with `problem.validity()`, returning `false` if cancelled or stopped.
pub(crate) fn classify_problem_rows(
    problem: &problem::MipProblem,
    out: &mut tables::RowClasses,
    scheduler: &mut scheduler::PresolveScheduler<'_>,
) -> bool {
    let boxes: Vec<domain::Bounds> = problem
        .columns()
        .iter()
        .map(|(_, c)| c.domain_bounds())
        .collect();
    let opens: Vec<working_row::Open> = problem
        .columns()
        .iter()
        .map(|(_, c)| working_row::Open::from_column(c))
        .collect();
    let kinds: Vec<column::Integrality> = problem
        .columns()
        .iter()
        .map(|(_, c)| c.integrality())
        .collect();
    let validity = problem.validity();

    for (row_id, listed) in problem.rows().iter() {
        if !scheduler.step_detection(1).is_continue() {
            return false;
        }
        let terms: Vec<(u32, i64)> = listed.terms().iter().map(|&(c, a)| (c.get(), a)).collect();
        let mut length = 0_usize;
        let mut binaries = 0_usize;
        let mut integers = 0_usize;
        let mut all_unit = true;
        for &(col_slot, coeff) in &terms {
            if coeff == 0 {
                continue;
            }
            let Ok(idx) = usize::try_from(col_slot) else {
                continue;
            };
            let (Some(&b), Some(&o), Some(&k)) = (boxes.get(idx), opens.get(idx), kinds.get(idx))
            else {
                continue;
            };
            if o.both_bounded() && b.is_fixed() {
                continue;
            }
            length = length.saturating_add(1);
            if coeff.unsigned_abs() != 1 {
                all_unit = false;
            }
            if k == column::Integrality::Integer {
                integers = integers.saturating_add(1);
                if o.both_bounded() && b.lower() == 0 && b.upper() == 1 {
                    binaries = binaries.saturating_add(1);
                }
            }
        }

        let span = working_row::Span::over(&terms, &boxes, &opens);
        let (lo_opt, hi_opt) = listed.domain_range().bounds();
        for (side, bound_opt) in [(domain::Side::Lower, lo_opt), (domain::Side::Upper, hi_opt)] {
            let Some(rhs) = bound_opt else {
                continue;
            };
            let rhs_128 = i128::from(rhs);
            let (standing, unbounded_act) = match span {
                None => (tables::RowStanding::Unrepresentable, false),
                Some(s) => {
                    let (open_lo, open_hi) = s.open();
                    match side {
                        domain::Side::Lower => {
                            if open_hi == 0 && s.most() < rhs_128 {
                                (tables::RowStanding::Infeasible, false)
                            } else if open_lo == 0 && s.least() >= rhs_128 {
                                (tables::RowStanding::Redundant, false)
                            } else if length <= 1 {
                                (tables::RowStanding::Bound, open_hi > 0)
                            } else {
                                (tables::RowStanding::Candidate, open_hi > 0)
                            }
                        }
                        domain::Side::Upper => {
                            if open_lo == 0 && s.least() > rhs_128 {
                                (tables::RowStanding::Infeasible, false)
                            } else if open_hi == 0 && s.most() <= rhs_128 {
                                (tables::RowStanding::Redundant, false)
                            } else if length <= 1 {
                                (tables::RowStanding::Bound, open_lo > 0)
                            } else {
                                (tables::RowStanding::Candidate, open_lo > 0)
                            }
                        }
                    }
                }
            };
            let mut props = Vec::new();
            if length > 0 && binaries == length {
                props.push(tables::RowProperty::Binary);
                if all_unit {
                    props.push(tables::RowProperty::UnitBinary);
                }
                if length >= 2 {
                    props.push(tables::RowProperty::Knapsack);
                }
            } else if binaries > 0 && binaries < length {
                props.push(tables::RowProperty::MixedBinary);
                if length == 2 {
                    props.push(tables::RowProperty::VariableBound);
                }
            } else if integers == length && length >= 2 {
                props.push(tables::RowProperty::IntegerKnapsack);
            } else {
                props.push(tables::RowProperty::General);
            }
            if unbounded_act {
                props.push(tables::RowProperty::Unbounded);
            }
            out.insert(tables::RowClassRecord::new(
                row_id,
                side,
                standing,
                props,
                (length, binaries, integers),
                validity,
            ));
        }
    }

    true
}
