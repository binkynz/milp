//! Implied-free equality substitution, inequality slack folding, and singleton bound substitution.
//!
//! # References
//!
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, Dieter Weninger (2020).
//!   Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

use std::sync::atomic::AtomicBool;

use milp_core::domain;
use milp_core::model::{column, row};
use milp_core::space::acceptor;

use crate::outcome;
use crate::postsolve::map;
use crate::protected;
use crate::record;
use crate::scheduler;
use crate::working;
use crate::working::{objective, row as working_row, strengthen, substitute};

const MAX_SUBSTITUTE_DEGREE: usize = 16;
const MAX_SUBSTITUTE_FILL: i64 = 12;
const MAX_SCALED_SUBSTITUTE_DEGREE: usize = 8;
const MAX_SCALED_SUBSTITUTE_FILL: i64 = 8;
const MAX_FOLD_DEGREE: usize = 2;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct ImpliedPivotKey {
    scaled: bool,
    denom: i64,
    degree: usize,
    col_slot: u32,
}

#[derive(Clone, Copy)]
struct RowIncident {
    idx: usize,
    slot: u32,
    coeff: i64,
}

/// Substitutes implied-free equality pivots, degree-`<= 2` continuous inequality slacks,
/// and zero-cost column singletons out of the working matrix and objectives.
pub(crate) fn run(
    working: &mut working::Working,
    acceptance: acceptor::Acceptance,
    scheduler: &mut scheduler::PresolveScheduler<'_>,
    cancel: Option<&AtomicBool>,
) -> Result<bool, outcome::Contradiction> {
    for row_idx in 0..working.matrix.rows.len() {
        if scheduler::PresolveScheduler::flag_cancelled(cancel)
            || !scheduler.record_work(1).is_running()
        {
            return Ok(false);
        }
        let Ok(row_slot) = u32::try_from(row_idx) else {
            break;
        };
        let Some(listed) = working.matrix.rows.get(row_idx) else {
            continue;
        };
        if listed.liveness() != working_row::Liveness::Live
            || listed.guard() != working_row::Guard::Open
        {
            continue;
        }
        let (Some(lo), Some(hi)) = (listed.lower(), listed.upper()) else {
            continue;
        };
        if lo != hi || listed.terms().len() < 2 {
            continue;
        }
        let row_id = row::Id::new(row_slot);
        let terms = listed.terms().to_vec();
        working.charge(u64::try_from(terms.len()).unwrap_or(u64::MAX));

        if let Some((col_slot, formula, is_singleton_bound)) =
            select_pivot(working, row_id, &terms, lo)
        {
            let col_id = column::Id::new(col_slot);
            if is_singleton_bound {
                commit_singleton_bound(working, col_id, row_id, &terms, lo, formula, scheduler);
            } else {
                let (rec, max_deg, max_fill) = if formula.denom == 1 {
                    (
                        record::Record::Substituted {
                            column: col_id,
                            row: row_id,
                        },
                        MAX_SUBSTITUTE_DEGREE,
                        MAX_SUBSTITUTE_FILL,
                    )
                } else {
                    (
                        record::Record::ScaledSubstituted {
                            column: col_id,
                            row: row_id,
                            denom: formula.denom,
                        },
                        MAX_SCALED_SUBSTITUTE_DEGREE,
                        MAX_SCALED_SUBSTITUTE_FILL,
                    )
                };
                if working.commit_substitution(
                    col_id,
                    Some(row_id),
                    formula,
                    rec,
                    max_deg,
                    max_fill,
                ) {
                    scheduler.record_yield(scheduler::ReductionYield::Fix, 1);
                }
            }
        }
    }

    fold_continuous_inequalities(working, acceptance, scheduler, cancel)
}

fn select_pivot(
    working: &working::Working,
    row_id: row::Id,
    terms: &[(u32, i64)],
    rhs: i128,
) -> Option<(u32, substitute::Formula, bool)> {
    let mut best_implied: Option<(ImpliedPivotKey, substitute::Formula)> = None;
    let mut best_singleton: Option<((bool, i64, u32), substitute::Formula)> = None;
    for &(col_slot, a_k) in terms {
        if a_k == 0 {
            continue;
        }
        let Ok(col_idx) = usize::try_from(col_slot) else {
            continue;
        };
        if working.is_eliminated(col_slot)
            || working.is_merged_head(col_slot)
            || working.guards.protected.column(col_idx) != protected::Guard::Open
            || objective::touches_pinned(&working.matrix.objectives, column::Id::new(col_slot))
        {
            continue;
        }
        let Some(formula) = substitute::SubMath::extract_equality_formula(
            terms,
            Some(rhs),
            Some(rhs),
            col_slot,
            &working.columns.kinds,
            substitute::Limits::Enforced,
        ) else {
            continue;
        };
        let (Some(&bounds), Some(&open)) = (
            working.columns.boxes.get(col_idx),
            working.columns.opens.get(col_idx),
        ) else {
            continue;
        };
        let span_ok = substitute::SubMath::is_implied_free_with_witness(
            &formula,
            bounds,
            open,
            &working.columns.boxes,
            &working.columns.opens,
            std::iter::empty(),
        );
        let degree = working.live_column_degree(col_slot);
        if formula.denom > 1 && degree > MAX_SCALED_SUBSTITUTE_DEGREE {
            // Non-unit pivots exceeding degree limit can still qualify as singleton bound pivots.
        } else if span_ok {
            let key = ImpliedPivotKey {
                scaled: formula.denom > 1,
                denom: formula.denom,
                degree,
                col_slot,
            };
            if best_implied.as_ref().is_none_or(|(k, _)| key < *k) {
                best_implied = Some((key, formula));
            }
            continue;
        }
        let zero_cost = !working
            .matrix
            .objectives
            .iter()
            .any(|obj| obj.contains(col_slot));
        let singleton = degree == 1
            && working
                .matrix
                .by_column
                .get(col_idx)
                .is_some_and(|inc| inc.iter().any(|&(r, c)| r == row_id.get() && c != 0));
        if zero_cost && singleton {
            let key = (formula.denom > 1, formula.denom, col_slot);
            if best_singleton.as_ref().is_none_or(|(k, _)| key < *k) {
                best_singleton = Some((key, formula));
            }
        }
    }

    if let Some((key, formula)) = best_implied {
        return Some((key.col_slot, formula, false));
    }

    best_singleton.map(|((_, _, col_slot), formula)| (col_slot, formula, true))
}

fn fold_continuous_inequalities(
    working: &mut working::Working,
    acceptance: acceptor::Acceptance,
    scheduler: &mut scheduler::PresolveScheduler<'_>,
    cancel: Option<&AtomicBool>,
) -> Result<bool, outcome::Contradiction> {
    if acceptance != acceptor::Acceptance::Every || working.matrix.objectives.len() > 1 {
        return Ok(true);
    }

    for col_idx in 0..working.columns.boxes.len() {
        if scheduler::PresolveScheduler::flag_cancelled(cancel)
            || !scheduler.record_work(1).is_running()
        {
            return Ok(false);
        }
        let Ok(col_slot) = u32::try_from(col_idx) else {
            break;
        };
        let (Some(&bounds), Some(&open), Some(&kind), Some(&cost)) = (
            working.columns.boxes.get(col_idx),
            working.columns.opens.get(col_idx),
            working.columns.kinds.get(col_idx),
            working.columns.costs.get(col_idx),
        ) else {
            continue;
        };
        if kind != column::Integrality::Continuous
            || working.is_eliminated(col_slot)
            || working.is_merged_head(col_slot)
            || working.guards.protected.column(col_idx) != protected::Guard::Open
            || (open.both_bounded() && bounds.is_fixed())
            || objective::touches_pinned(&working.matrix.objectives, column::Id::new(col_slot))
        {
            continue;
        }
        let cost_val = match cost {
            objective::Cost::Unset => 0,
            objective::Cost::Fixed(v) => v,
            objective::Cost::Named => continue,
        };

        let Some(incidents) = collect_open_pair(working, col_idx) else {
            continue;
        };
        let candidate_pairs: [(RowIncident, Option<RowIncident>); 2] = match incidents.as_slice() {
            [first] => [(*first, None), (*first, None)],
            [first, second] => [(*first, Some(*second)), (*second, Some(*first))],
            _ => continue,
        };
        let try_count = if incidents.len() == 1 { 1 } else { 2 };
        for &(def_inc, other_inc) in candidate_pairs.iter().take(try_count) {
            if let Some((def_row_id, formula, max_fill)) = prepare_fold(
                working, col_slot, bounds, open, cost_val, def_inc, other_inc,
            ) {
                let rec = record::Record::SlackFolded {
                    column: column::Id::new(col_slot),
                    row: def_row_id,
                    denom: formula.denom,
                };
                if working.commit_substitution(
                    column::Id::new(col_slot),
                    Some(def_row_id),
                    formula,
                    rec,
                    MAX_FOLD_DEGREE,
                    max_fill,
                ) {
                    scheduler.record_yield(scheduler::ReductionYield::Fix, 1);
                    break;
                }
            }
        }
    }

    Ok(true)
}

fn collect_open_pair(working: &working::Working, col_idx: usize) -> Option<Vec<RowIncident>> {
    let entries = working.matrix.by_column.get(col_idx)?;
    let mut live = Vec::with_capacity(MAX_FOLD_DEGREE);
    for &(r_slot, coeff) in entries {
        if coeff == 0 {
            continue;
        }
        let r_idx = usize::try_from(r_slot).ok()?;
        let listed = working.matrix.rows.get(r_idx)?;
        if listed.liveness() != working_row::Liveness::Live {
            continue;
        }
        if listed.guard() != working_row::Guard::Open
            || working.guards.protected.row(r_idx) != protected::Guard::Open
            || live.iter().any(|prev: &RowIncident| prev.slot == r_slot)
            || live.len() >= MAX_FOLD_DEGREE
        {
            return None;
        }
        live.push(RowIncident {
            idx: r_idx,
            slot: r_slot,
            coeff,
        });
    }
    if live.is_empty() { None } else { Some(live) }
}

fn prepare_fold(
    working: &working::Working,
    col_slot: u32,
    bounds: domain::Bounds,
    open: working_row::Open,
    cost_val: i64,
    def_inc: RowIncident,
    other_inc: Option<RowIncident>,
) -> Option<(row::Id, substitute::Formula, i64)> {
    let def_row = working.matrix.rows.get(def_inc.idx)?;
    if def_row.terms().len() < 2 {
        return None;
    }
    let (rhs, dir) =
        substitute::SubMath::fold_direction(def_inc.coeff, def_row.lower(), def_row.upper())?;
    let cost_ok = match dir {
        substitute::FoldDirection::Increase => cost_val <= 0,
        substitute::FoldDirection::Decrease => cost_val >= 0,
    };
    if !cost_ok {
        return None;
    }

    let other_row = match other_inc {
        Some(other_entry) => {
            let other = working.matrix.rows.get(other_entry.idx)?;
            if substitute::SubMath::row_blocks_fold(other, other_entry.coeff, dir) {
                return None;
            }
            Some(other)
        }
        None => None,
    };

    let formula = substitute::SubMath::extract_equality_formula(
        def_row.terms(),
        Some(rhs),
        Some(rhs),
        col_slot,
        &working.columns.kinds,
        substitute::Limits::Enforced,
    )?;
    if !substitute::SubMath::is_implied_free_with_witness(
        &formula,
        bounds,
        open,
        &working.columns.boxes,
        &working.columns.opens,
        other_row,
    ) {
        return None;
    }
    let max_fill = if formula.denom == 1 {
        MAX_SUBSTITUTE_FILL
    } else {
        MAX_SCALED_SUBSTITUTE_FILL
    };

    Some((row::Id::new(def_inc.slot), formula, max_fill))
}

fn commit_singleton_bound(
    working: &mut working::Working,
    col_id: column::Id,
    row_id: row::Id,
    terms: &[(u32, i64)],
    rhs: i128,
    formula: substitute::Formula,
    scheduler: &mut scheduler::PresolveScheduler<'_>,
) {
    let Some(&bounds) = working.columns.boxes.get(col_id.slot()) else {
        return;
    };
    let Some(&open) = working.columns.opens.get(col_id.slot()) else {
        return;
    };
    let Some(a_k) = terms
        .iter()
        .find(|&&(slot, _)| slot == col_id.get())
        .map(|&(_, a)| i128::from(a))
    else {
        return;
    };
    // From `a_k x_k + sum a_j x_j = rhs` and `lo <= x_k <= hi`:
    // `rhs - a_k * hi <= sum a_j x_j <= rhs - a_k * lo` when `a_k > 0`, flipped for `a_k < 0`.
    let lo_term = (!open.is_lower_open())
        .then(|| a_k.checked_mul(i128::from(bounds.lower())))
        .flatten();
    let hi_term = (!open.is_upper_open())
        .then(|| a_k.checked_mul(i128::from(bounds.upper())))
        .flatten();
    let (new_lo, new_hi) = if a_k > 0 {
        (
            hi_term.and_then(|t| rhs.checked_sub(t)),
            lo_term.and_then(|t| rhs.checked_sub(t)),
        )
    } else {
        (
            lo_term.and_then(|t| rhs.checked_sub(t)),
            hi_term.and_then(|t| rhs.checked_sub(t)),
        )
    };
    if (!open.is_upper_open() && a_k > 0 && new_lo.is_none())
        || (!open.is_lower_open() && a_k > 0 && new_hi.is_none())
        || (!open.is_lower_open() && a_k < 0 && new_lo.is_none())
        || (!open.is_upper_open() && a_k < 0 && new_hi.is_none())
    {
        return;
    }
    if new_lo.is_some_and(|v| !strengthen::side_fits(v))
        || new_hi.is_some_and(|v| !strengthen::side_fits(v))
    {
        return;
    }
    if new_lo.is_none() && new_hi.is_none() {
        let rec = record::Record::BoundSubstituted {
            column: col_id,
            row: row_id,
        };
        if working.commit_substitution(col_id, Some(row_id), formula, rec, 1, 0) {
            scheduler.record_yield(scheduler::ReductionYield::Fix, 1);
        }
        return;
    }
    let sub_idx = working.matrix.substitutions.len();
    let remaining: Vec<(u32, i64)> = terms
        .iter()
        .copied()
        .filter(|&(slot, a)| slot != col_id.get() && a != 0)
        .collect();
    let _check_domain = domain::BOUND_LIMIT;
    working.rewrite_row(row_id, remaining, new_lo, new_hi);
    let sub_terms = working.expand_formula_terms(&formula.terms);
    working.matrix.substitutions.push(map::Substitution::new(
        col_id,
        formula.denom,
        formula.rhs,
        sub_terms,
    ));
    if let Some(meta) = working.columns.meta.get_mut(col_id.slot()) {
        meta.substituted = Some(sub_idx);
    }
    working
        .journal
        .log
        .records
        .push(record::Record::BoundSubstituted {
            column: col_id,
            row: row_id,
        });
    scheduler.record_yield(scheduler::ReductionYield::Fix, 1);
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_core::domain;
    use milp_core::model::{builder, column, row};
    use milp_core::space::acceptor;
    use milp_exact::number;

    use crate::emit;
    use crate::outcome;
    use crate::pass::substitute;
    use crate::primal;
    use crate::record;
    use crate::replay;
    use crate::scheduler;
    use crate::working;
    use crate::working::row as working_row;

    #[test]
    fn slack_folding_and_witness_substitution_preserve_postsolve_and_replay() {
        let tag = row::Tag::new(0);

        // Case 1: Degree-2 continuous slack folding with witness on lower bound & zero upper lock:
        // r0 (def): 2*c + x0 <= 4  (push c UP to (4 - x0)/2, so upper bound c<=3 is implied: [1, 2])
        // r1 (other): c + x1 >= 3  (zero lock when increasing c; c >= 0 implied since x1 <= 3)
        // obj: min -2*c + x0 + x1 (`c_target=-2` divisible by denom=2).
        let mut pb = builder::Builder::new();
        let c = pb
            .column_domain(
                domain::Bounds::new(0, 3).unwrap(),
                column::Integrality::Continuous,
            )
            .unwrap();
        let x0 = pb
            .column_domain(
                domain::Bounds::new(0, 2).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let x1 = pb
            .column_domain(
                domain::Bounds::new(0, 3).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let r_def = pb
            .row_domain(
                vec![(c, 2), (x0, 1)],
                domain::Range::AtMost(4),
                row::Origin::Model(tag),
            )
            .unwrap();
        let r_other = pb
            .row_domain(
                vec![(c, 1), (x1, 1)],
                domain::Range::AtLeast(3),
                row::Origin::Model(tag),
            )
            .unwrap();
        pb.objective(vec![(c, -2), (x0, 1), (x1, 1)]).unwrap();
        let mip = pb.build();

        let mut work = working::Working::from_problem(&mip, &primal::NoHold::new());
        let mut wc =
            clock::WorkClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
        let mut sched = scheduler::PresolveScheduler::new(&mut wc, None);
        assert_eq!(
            substitute::run(&mut work, acceptor::Acceptance::Every, &mut sched, None),
            Ok(true)
        );
        assert!(work.is_eliminated(c.get()));
        assert_eq!(
            work.matrix
                .rows
                .get(r_def.slot())
                .map(working_row::Row::liveness),
            Some(working_row::Liveness::Removed)
        );
        assert!(work.journal.log.records.iter().any(|rec| matches!(
            rec,
            record::Record::SlackFolded { column, row, denom: 2 }
            if *column == c && *row == r_def
        )));
        let (_red, post) = emit::run(&work, &mip);
        assert!(!post.keeps_every_point());
        // With x0 = 1, x1 = 3: c = (4 - 1)/2 = 3/2 in [0, 3], satisfying r1 (3/2 + 3 = 9/2 >= 3).
        let uncrushed = post
            .uncrush_rational(&[number::Rational::from(1_i64), number::Rational::from(3_i64)])
            .unwrap();
        assert_eq!(
            uncrushed.get(c.slot()),
            Some(&number::Rational::new(3, 2).unwrap())
        );

        // Forged replay against blocked row direction (flip r1 to AtMost(3)) must fail replay!
        let mut pb_blk = builder::Builder::new();
        let cb = pb_blk
            .column_domain(
                domain::Bounds::new(0, 3).unwrap(),
                column::Integrality::Continuous,
            )
            .unwrap();
        let xb0 = pb_blk
            .column_domain(
                domain::Bounds::new(0, 2).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let xb1 = pb_blk
            .column_domain(
                domain::Bounds::new(0, 3).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let r_blk_def = pb_blk
            .row_domain(
                vec![(cb, 2), (xb0, 1)],
                domain::Range::AtMost(4),
                row::Origin::Model(tag),
            )
            .unwrap();
        pb_blk
            .row_domain(
                vec![(cb, 1), (xb1, 1)],
                domain::Range::AtMost(3),
                row::Origin::Model(tag),
            )
            .unwrap();
        pb_blk.objective(vec![(cb, -2), (xb0, 1)]).unwrap();
        let mip_blk = pb_blk.build();

        let mut work_blk = working::Working::from_problem(&mip_blk, &primal::NoHold::new());
        let mut wc_blk =
            clock::WorkClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
        let mut sched_blk = scheduler::PresolveScheduler::new(&mut wc_blk, None);
        assert_eq!(
            substitute::run(
                &mut work_blk,
                acceptor::Acceptance::Every,
                &mut sched_blk,
                None,
            ),
            Ok(true)
        );
        assert!(!work_blk.is_eliminated(cb.get()));
        assert!(!replay::check(
            &mip_blk,
            &[record::Record::SlackFolded {
                column: cb,
                row: r_blk_def,
                denom: 2,
            }],
            &outcome::Contradiction::Row(r_blk_def),
        ));
        assert_eq!(r_other.get(), 1);

        // Positive replay of SlackFolded on infeasible downstream constraint.
        let mut pb_fold_inf = builder::Builder::new();
        let cf = pb_fold_inf
            .column_domain(
                domain::Bounds::new(0, 3).unwrap(),
                column::Integrality::Continuous,
            )
            .unwrap();
        let xf0 = pb_fold_inf
            .column_domain(
                domain::Bounds::new(0, 2).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let xf1 = pb_fold_inf
            .column_domain(
                domain::Bounds::new(0, 3).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let pf = pb_fold_inf
            .column_domain(
                domain::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let u2 = pb_fold_inf
            .column_domain(
                domain::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let rf_def = pb_fold_inf
            .row_domain(
                vec![(cf, 2), (xf0, 1)],
                domain::Range::AtMost(4),
                row::Origin::Model(tag),
            )
            .unwrap();
        let rf_other = pb_fold_inf
            .row_domain(
                vec![(cf, 1), (xf1, 1)],
                domain::Range::AtLeast(3),
                row::Origin::Model(tag),
            )
            .unwrap();
        let rf_force = pb_fold_inf
            .row_domain(
                vec![(xf0, 1), (pf, 1)],
                domain::Range::AtLeast(3),
                row::Origin::Model(tag),
            )
            .unwrap();
        let rf_con = pb_fold_inf
            .row_domain(
                vec![(pf, 2), (u2, 2)],
                domain::Range::AtMost(1),
                row::Origin::Model(tag),
            )
            .unwrap();
        pb_fold_inf.objective(vec![(cf, -2)]).unwrap();
        let mip_fold_inf = pb_fold_inf.build();
        assert!(replay::check(
            &mip_fold_inf,
            &[
                record::Record::SlackFolded {
                    column: cf,
                    row: rf_def,
                    denom: 2,
                },
                record::Record::Tightened {
                    column: pf,
                    side: domain::Side::Lower,
                    value: 1,
                    row: rf_force,
                },
            ],
            &outcome::Contradiction::Row(rf_con),
        ));
        let _ = rf_other;
    }
}
