//! Variable-lock dual fixing and exact marginal degree-1 singleton fixing over live rows.
//!
//! Combines global lock dual fixing with exact marginal degree-1 singleton fixing using
//! worst-case non-singleton row activity and steepest cost-to-coefficient selection.
//!
//! # References
//!
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, Dieter Weninger (2020).
//!   Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

use std::cmp::Ordering;
use std::sync::atomic::AtomicBool;

use milp_core::domain;
use milp_core::model::{column, row};
use milp_core::space::acceptor;

use crate::outcome;
use crate::protected;
use crate::record;
use crate::scheduler;
use crate::settings;
use crate::working;
use crate::working::{objective, rewrite, row as working_row};

#[derive(Clone, Copy, PartialEq, Eq)]
enum RowSide {
    Lower,
    Upper,
}

#[derive(Clone, Copy)]
struct MarginalCandidate {
    col_slot: u32,
    target: i64,
    abs_cost: u64,
    abs_coeff: u64,
    cost_profile: objective::LexCostProfile,
    min_act: i128,
    max_act: i128,
    delta_act: i128,
}

/// Fixes variables whose objective and constraint locks are jointly monotonic on one bound,
/// followed by marginal degree-1 singleton fixing inside single open bounded rows.
pub(crate) fn run(
    working: &mut working::Working,
    mode: settings::DualFixMode,
    acceptance: acceptor::Acceptance,
    scheduler: &mut scheduler::PresolveScheduler<'_>,
    cancel: Option<&AtomicBool>,
) -> Result<bool, outcome::Contradiction> {
    if mode == settings::DualFixMode::Off || acceptance == acceptor::Acceptance::Refusing {
        return Ok(true);
    }
    working.recompute_locks();
    let allow_nonzero_cost = mode == settings::DualFixMode::On;

    for col_idx in 0..working.columns.boxes.len() {
        if scheduler::PresolveScheduler::flag_cancelled(cancel)
            || !scheduler.record_work(1).is_running()
        {
            return Ok(false);
        }
        let Ok(col_slot) = u32::try_from(col_idx) else {
            break;
        };
        if working.is_eliminated(col_slot)
            || working.guards.protected.column(col_idx) != protected::Guard::Open
            || objective::touches_pinned(&working.matrix.objectives, column::Id::new(col_slot))
        {
            continue;
        }
        let (Some(&bounds), Some(&open), Some(meta), Some(&cost)) = (
            working.columns.boxes.get(col_idx),
            working.columns.opens.get(col_idx),
            working.columns.meta.get(col_idx),
            working.columns.costs.get(col_idx),
        ) else {
            continue;
        };
        let locks = meta.locks;
        if open.both_bounded() && bounds.is_fixed() {
            continue;
        }
        if !allow_nonzero_cost && !cost.is_zero() {
            continue;
        }
        // Decreasing `x` is valid when `down == 0` and all objective coefficients are `>= 0`.
        // Increasing `x` is valid when `up == 0` and all objective coefficients are `<= 0`.
        let fix_target = if locks.down() == 0 && cost.is_nonnegative() && !open.is_lower_open() {
            Some(bounds.lower())
        } else if locks.up() == 0 && cost.is_nonpositive() && !open.is_upper_open() {
            Some(bounds.upper())
        } else {
            None
        };
        if let Some(target) = fix_target {
            match working.fix_column(col_slot, target, record::Fixing::Dual, None) {
                rewrite::BoundUpdate::Updated => {
                    scheduler.record_yield(scheduler::ReductionYield::Fix, 1);
                }
                rewrite::BoundUpdate::Infeasible => {
                    return Err(working.journal.log.contradiction.unwrap_or(
                        outcome::Contradiction::Column {
                            column: column::Id::new(col_slot),
                            row: row::Id::new(0),
                        },
                    ));
                }
                rewrite::BoundUpdate::Unchanged => {}
            }
        }
    }

    if !allow_nonzero_cost {
        return Ok(true);
    }

    run_marginal_singletons(working, scheduler, cancel)
}

fn run_marginal_singletons(
    working: &mut working::Working,
    scheduler: &mut scheduler::PresolveScheduler<'_>,
    cancel: Option<&AtomicBool>,
) -> Result<bool, outcome::Contradiction> {
    let live_degrees = count_live_degrees(working);
    let row_count = working.matrix.rows.len();
    let mut terms: Vec<(u32, i64)> = Vec::new();
    for row_idx in 0..row_count {
        if scheduler::PresolveScheduler::flag_cancelled(cancel)
            || !scheduler.record_work(1).is_running()
        {
            return Ok(false);
        }
        if working.guards.protected.row(row_idx) != protected::Guard::Open {
            continue;
        }
        let Some(listed) = working.matrix.rows.get(row_idx) else {
            continue;
        };
        if listed.liveness() != working_row::Liveness::Live
            || listed.guard() != working_row::Guard::Open
            || listed.terms().len() < 2
            || (listed.upper().is_none() && listed.lower().is_none())
        {
            continue;
        }
        let mut has_singleton = false;
        let mut has_coupled = false;
        for &(col_slot, coeff) in listed.terms() {
            if coeff != 0
                && let Ok(idx) = usize::try_from(col_slot)
                && let Some(&deg) = live_degrees.get(idx)
            {
                if deg == 1 {
                    has_singleton = true;
                } else if deg >= 2 {
                    has_coupled = true;
                }
            }
        }
        if !has_singleton || !has_coupled {
            continue;
        }

        terms.clear();
        terms.extend_from_slice(listed.terms());
        let upper = listed.upper();
        let lower = listed.lower();

        if let Some(rhs) = upper {
            fix_marginal_side(
                working,
                &live_degrees,
                &terms,
                RowSide::Upper,
                rhs,
                scheduler,
            )?;
        }
        if let Some(rhs) = lower {
            fix_marginal_side(
                working,
                &live_degrees,
                &terms,
                RowSide::Lower,
                rhs,
                scheduler,
            )?;
        }
    }

    Ok(true)
}

fn count_live_degrees(working: &working::Working) -> Vec<u32> {
    let mut degrees = vec![0_u32; working.columns.boxes.len()];
    for listed in &working.matrix.rows {
        if listed.liveness() != working_row::Liveness::Live {
            continue;
        }
        for &(col_slot, coeff) in listed.terms() {
            if coeff != 0
                && let Ok(col_idx) = usize::try_from(col_slot)
                && let Some(deg) = degrees.get_mut(col_idx)
            {
                *deg = deg.saturating_add(1);
            }
        }
    }
    degrees
}

fn term_activity(
    coeff: i64,
    bounds: domain::Bounds,
    open: working_row::Open,
) -> Option<(Option<i128>, Option<i128>)> {
    let a = i128::from(coeff);
    if coeff > 0 {
        let min = if open.is_lower_open() {
            None
        } else {
            Some(a.checked_mul(i128::from(bounds.lower()))?)
        };
        let max = if open.is_upper_open() {
            None
        } else {
            Some(a.checked_mul(i128::from(bounds.upper()))?)
        };
        Some((min, max))
    } else {
        let min = if open.is_upper_open() {
            None
        } else {
            Some(a.checked_mul(i128::from(bounds.upper()))?)
        };
        let max = if open.is_lower_open() {
            None
        } else {
            Some(a.checked_mul(i128::from(bounds.lower()))?)
        };
        Some((min, max))
    }
}

fn worst_act(cand: &MarginalCandidate, side: RowSide) -> i128 {
    match side {
        RowSide::Upper => cand.max_act,
        RowSide::Lower => cand.min_act,
    }
}

fn relax_act(cand: &MarginalCandidate, side: RowSide) -> i128 {
    match side {
        RowSide::Upper => cand.min_act,
        RowSide::Lower => cand.max_act,
    }
}

fn cmp_ratio_desc(
    lhs: &MarginalCandidate,
    rhs: &MarginalCandidate,
    objectives: &[objective::Objective],
    level_order: &[objective::LevelOrder],
) -> Ordering {
    if objectives.len() <= 1
        || (lhs.cost_profile.single_coeff().is_some()
            && lhs.cost_profile.single_coeff().map(|(i, _)| i)
                == rhs.cost_profile.single_coeff().map(|(i, _)| i))
    {
        let lhs_cross = u128::from(lhs.abs_cost) * u128::from(rhs.abs_coeff);
        let rhs_cross = u128::from(rhs.abs_cost) * u128::from(lhs.abs_coeff);
        return rhs_cross.cmp(&lhs_cross);
    }
    for lvl in level_order {
        let Some(obj) = objectives.get(lvl.obj_slot) else {
            continue;
        };
        let l_c = obj.coeff(lhs.col_slot).unsigned_abs();
        let r_c = obj.coeff(rhs.col_slot).unsigned_abs();
        let ord = (u128::from(r_c) * u128::from(lhs.abs_coeff))
            .cmp(&(u128::from(l_c) * u128::from(rhs.abs_coeff)));
        if ord != Ordering::Equal {
            return ord;
        }
    }

    Ordering::Equal
}

fn cmp_candidate_order(
    lhs: &MarginalCandidate,
    rhs: &MarginalCandidate,
    objectives: &[objective::Objective],
    level_order: &[objective::LevelOrder],
) -> Ordering {
    cmp_ratio_desc(lhs, rhs, objectives, level_order).then_with(|| lhs.col_slot.cmp(&rhs.col_slot))
}

fn shares_single_objective(
    continuous: &[MarginalCandidate],
    integers: &[MarginalCandidate],
) -> bool {
    let mut common: Option<usize> = None;
    for cand in continuous.iter().chain(integers) {
        let Some((obj_idx, _)) = cand.cost_profile.single_coeff() else {
            return false;
        };
        match common {
            None => common = Some(obj_idx),
            Some(prev) if prev != obj_idx => return false,
            _ => {}
        }
    }

    common.is_some()
}

fn fix_marginal_side(
    working: &mut working::Working,
    live_degrees: &[u32],
    terms: &[(u32, i64)],
    side: RowSide,
    rhs: i128,
    scheduler: &mut scheduler::PresolveScheduler<'_>,
) -> Result<(), outcome::Contradiction> {
    let mut rest_worst = 0_i128;
    let mut continuous = Vec::new();
    let mut integers = Vec::new();

    for &(col_slot, coeff) in terms {
        if coeff == 0 {
            continue;
        }
        let Ok(col_idx) = usize::try_from(col_slot) else {
            return Ok(());
        };
        let (Some(&bounds), Some(&open), Some(&kind), Some(&cost), Some(&deg)) = (
            working.columns.boxes.get(col_idx),
            working.columns.opens.get(col_idx),
            working.columns.kinds.get(col_idx),
            working.columns.costs.get(col_idx),
            live_degrees.get(col_idx),
        ) else {
            return Ok(());
        };
        let Some((min_opt, max_opt)) = term_activity(coeff, bounds, open) else {
            return Ok(());
        };
        let term_worst = match side {
            RowSide::Upper => max_opt,
            RowSide::Lower => min_opt,
        };
        let add_to_rest = |acc: i128| -> Option<i128> { acc.checked_add(term_worst?) };

        let open_singleton = deg == 1
            && !working.is_eliminated(col_slot)
            && !working.is_merged_head(col_slot)
            && working.guards.protected.column(col_idx) == protected::Guard::Open
            && !objective::touches_pinned(&working.matrix.objectives, column::Id::new(col_slot))
            && open.both_bounded()
            && bounds.lower() < bounds.upper();
        if !open_singleton {
            let Some(next) = add_to_rest(rest_worst) else {
                return Ok(());
            };
            rest_worst = next;
            continue;
        }

        if cost.is_zero() || matches!(cost, objective::LexCostProfile::Mixed) {
            let Some(next) = add_to_rest(rest_worst) else {
                return Ok(());
            };
            rest_worst = next;
            continue;
        }

        let cost_nonneg = cost.is_nonnegative();
        let profitable = match side {
            RowSide::Upper => (coeff > 0 && !cost_nonneg) || (coeff < 0 && cost_nonneg),
            RowSide::Lower => (coeff > 0 && cost_nonneg) || (coeff < 0 && !cost_nonneg),
        };
        if !profitable {
            let Some(next) = add_to_rest(rest_worst) else {
                return Ok(());
            };
            rest_worst = next;
            continue;
        }

        let (Some(min_act), Some(max_act)) = (min_opt, max_opt) else {
            return Ok(());
        };
        let Some(delta_act) = max_act.checked_sub(min_act) else {
            return Ok(());
        };
        let target = match side {
            RowSide::Upper => {
                if coeff > 0 {
                    bounds.upper()
                } else {
                    bounds.lower()
                }
            }
            RowSide::Lower => {
                if coeff > 0 {
                    bounds.lower()
                } else {
                    bounds.upper()
                }
            }
        };
        let abs_cost = cost.single_coeff().map_or(1, |(_, val)| val.unsigned_abs());
        let candidate = MarginalCandidate {
            col_slot,
            target,
            abs_cost,
            abs_coeff: coeff.unsigned_abs(),
            cost_profile: cost,
            min_act,
            max_act,
            delta_act,
        };
        match kind {
            column::Integrality::Continuous => continuous.push(candidate),
            column::Integrality::Integer => integers.push(candidate),
        }
    }

    if continuous.is_empty() && integers.is_empty() {
        return Ok(());
    }
    let total_cands = continuous.len().saturating_add(integers.len());
    if working.matrix.objectives.len() > 1
        && total_cands > 1
        && !shares_single_objective(&continuous, &integers)
        && objective::has_tolerance_before_last(
            &working.matrix.objectives,
            &working.guards.level_order,
        )
    {
        return Ok(());
    }

    let objectives = &working.matrix.objectives;
    let level_order = &working.guards.level_order;
    continuous.sort_by(|lhs, rhs| cmp_candidate_order(lhs, rhs, objectives, level_order));
    integers.sort_by(|lhs, rhs| cmp_candidate_order(lhs, rhs, objectives, level_order));

    // Sound greedy exchange needs continuous absorbers or integers sharing one uniform `|a|`.
    // When mixing continuous and integer singletons, only the steepest global integer can lead.
    let mut plan = Vec::with_capacity(continuous.len() + integers.len());
    if let Some(first_cont) = continuous.first() {
        let mut int_iter = integers.iter();
        if let Some(top_int) = int_iter.next() {
            if cmp_ratio_desc(top_int, first_cont, objectives, level_order) != Ordering::Greater {
                plan.push(*top_int);
            } else {
                let Some(next) = rest_worst.checked_add(worst_act(top_int, side)) else {
                    return Ok(());
                };
                rest_worst = next;
            }
            for rem in int_iter {
                let Some(next) = rest_worst.checked_add(worst_act(rem, side)) else {
                    return Ok(());
                };
                rest_worst = next;
            }
        }
        plan.extend_from_slice(&continuous);
    } else if let Some(top_int) = integers.first() {
        let weight = top_int.abs_coeff;
        for item in integers {
            if item.abs_coeff == weight {
                plan.push(item);
            } else {
                let Some(next) = rest_worst.checked_add(worst_act(&item, side)) else {
                    return Ok(());
                };
                rest_worst = next;
            }
        }
    }

    if plan.is_empty() {
        return Ok(());
    }

    let mut plan_relax = 0_i128;
    for cand in &plan {
        let Some(next) = plan_relax.checked_add(relax_act(cand, side)) else {
            return Ok(());
        };
        plan_relax = next;
    }

    let capacity = match side {
        RowSide::Upper => rhs
            .checked_sub(rest_worst)
            .and_then(|v| v.checked_sub(plan_relax)),
        RowSide::Lower => rest_worst
            .checked_add(plan_relax)
            .and_then(|v| v.checked_sub(rhs)),
    };
    let Some(mut remaining) = capacity else {
        return Ok(());
    };
    if remaining < 0 {
        return Ok(());
    }

    for cand in plan {
        if remaining < cand.delta_act {
            break;
        }
        match working.fix_column(cand.col_slot, cand.target, record::Fixing::Dual, None) {
            rewrite::BoundUpdate::Updated => {
                remaining -= cand.delta_act;
                scheduler.record_yield(scheduler::ReductionYield::Fix, 1);
            }
            rewrite::BoundUpdate::Unchanged => {
                remaining -= cand.delta_act;
            }
            rewrite::BoundUpdate::Infeasible => {
                return Err(working.journal.log.contradiction.unwrap_or(
                    outcome::Contradiction::Column {
                        column: column::Id::new(cand.col_slot),
                        row: row::Id::new(0),
                    },
                ));
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_core::domain;
    use milp_core::model::{builder, column, row};
    use milp_core::space::acceptor;

    use crate::outcome;
    use crate::pass::dual_fix;
    use crate::primal;
    use crate::record;
    use crate::replay;
    use crate::scheduler;
    use crate::settings;
    use crate::working;

    #[test]
    fn marginal_dual_fix_handles_continuous_mixed_and_uniform_integer_safely() {
        // Case 1: 2*c1 + 2*c2 + xr <= 5, c1 in [0, 2], c2 in [0, 2], xr in [0, 1] coupled.
        // Steepest c1 (|c/a|=5) is fixed to 2, leaving remaining capacity 0 so c2 stays open.
        let mut pb = builder::Builder::new();
        let c1 = pb
            .column_domain(
                domain::Bounds::new(0, 2).unwrap(),
                column::Integrality::Continuous,
            )
            .unwrap();
        let c2 = pb
            .column_domain(
                domain::Bounds::new(0, 2).unwrap(),
                column::Integrality::Continuous,
            )
            .unwrap();
        let xr = pb
            .column_domain(
                domain::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let y = pb
            .column_domain(
                domain::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let tag = row::Tag::new(0);
        pb.row_domain(
            vec![(c1, 2), (c2, 2), (xr, 1)],
            domain::Range::AtMost(5),
            row::Origin::Model(tag),
        )
        .unwrap();
        pb.row_domain(
            vec![(xr, 1), (y, 1)],
            domain::Range::AtMost(2),
            row::Origin::Model(tag),
        )
        .unwrap();
        pb.objective(vec![(c1, -10), (c2, -5)]).unwrap();
        let mip = pb.build();

        let mut work = working::Working::from_problem(&mip, &primal::NoHold::new());
        let mut wc =
            clock::WorkClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
        let mut sched = scheduler::PresolveScheduler::new(&mut wc, None);
        assert_eq!(
            dual_fix::run(
                &mut work,
                settings::DualFixMode::On,
                acceptor::Acceptance::Every,
                &mut sched,
                None,
            ),
            Ok(true)
        );
        assert_eq!(
            work.columns.boxes.get(c1.slot()),
            Some(&domain::Bounds::fixed(2).unwrap())
        );
        assert_eq!(
            work.columns.boxes.get(c2.slot()),
            Some(&domain::Bounds::new(0, 2).unwrap())
        );

        // Case 2: Mixed-weight integer knapsack counterexample:
        // 2*x1 + 3*x2 + xr <= 3 with x1,x2 in {0,1} Integer, coupled xr in {0,1},
        // c1=-10 (|c/a|=5) and c2=-12 (|c/a|=4). Fixing x1=1 would cut off optimal (0, 1, 0),
        // because xr worst-case=1 leaves only cap=2 vs max(3*x2)=3; placing x2 into rest blocks fixing x1.
        let mut pb_cnt = builder::Builder::new();
        let x1 = pb_cnt
            .column_domain(
                domain::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let x2 = pb_cnt
            .column_domain(
                domain::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let xrc = pb_cnt
            .column_domain(
                domain::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let yc = pb_cnt
            .column_domain(
                domain::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        pb_cnt
            .row_domain(
                vec![(x1, 2), (x2, 3), (xrc, 1)],
                domain::Range::AtMost(3),
                row::Origin::Model(tag),
            )
            .unwrap();
        pb_cnt
            .row_domain(
                vec![(xrc, 1), (yc, 1)],
                domain::Range::AtMost(2),
                row::Origin::Model(tag),
            )
            .unwrap();
        pb_cnt.objective(vec![(x1, -10), (x2, -12)]).unwrap();
        let mip_cnt = pb_cnt.build();

        let mut work_cnt = working::Working::from_problem(&mip_cnt, &primal::NoHold::new());
        let mut wc_cnt =
            clock::WorkClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
        let mut sched_cnt = scheduler::PresolveScheduler::new(&mut wc_cnt, None);
        assert_eq!(
            dual_fix::run(
                &mut work_cnt,
                settings::DualFixMode::On,
                acceptor::Acceptance::Every,
                &mut sched_cnt,
                None,
            ),
            Ok(true)
        );
        assert_eq!(
            work_cnt.columns.boxes.get(x1.slot()),
            Some(&domain::Bounds::new(0, 1).unwrap())
        );
        assert_eq!(
            work_cnt.columns.boxes.get(x2.slot()),
            Some(&domain::Bounds::new(0, 1).unwrap())
        );

        // Case 3: Uniform-weight coupled integer row + exact replay verification:
        // 2*i1 + 2*i2 + 2*z <= 4 with z in {0,1} coupled to z + w >= 2 and 2*z + 2*w + 2*y <= 3.
        // `A_rest_max = 2` allows fixing `i1 = 1`; forcing z=1 and w=1 contradicts row 2.
        let mut pb_rep = builder::Builder::new();
        let i1 = pb_rep
            .column_domain(
                domain::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let i2 = pb_rep
            .column_domain(
                domain::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let z = pb_rep
            .column_domain(
                domain::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let w = pb_rep
            .column_domain(
                domain::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let y = pb_rep
            .column_domain(
                domain::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        pb_rep
            .row_domain(
                vec![(i1, 2), (i2, 2), (z, 2)],
                domain::Range::AtMost(4),
                row::Origin::Model(tag),
            )
            .unwrap();
        let r_force = pb_rep
            .row_domain(
                vec![(z, 1), (w, 1)],
                domain::Range::AtLeast(2),
                row::Origin::Model(tag),
            )
            .unwrap();
        let r_inf = pb_rep
            .row_domain(
                vec![(z, 2), (w, 2), (y, 2)],
                domain::Range::AtMost(3),
                row::Origin::Model(tag),
            )
            .unwrap();
        pb_rep.objective(vec![(i1, -10), (i2, -4)]).unwrap();
        let mip_rep = pb_rep.build();

        let mut work_rep = working::Working::from_problem(&mip_rep, &primal::NoHold::new());
        let mut wc_rep =
            clock::WorkClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
        let mut sched_rep = scheduler::PresolveScheduler::new(&mut wc_rep, None);
        assert_eq!(
            dual_fix::run(
                &mut work_rep,
                settings::DualFixMode::On,
                acceptor::Acceptance::Every,
                &mut sched_rep,
                None,
            ),
            Ok(true)
        );
        assert_eq!(
            work_rep.columns.boxes.get(i1.slot()),
            Some(&domain::Bounds::fixed(1).unwrap())
        );
        let steps = [
            record::Record::Fixed {
                column: i1,
                value: 1,
                fixing: record::Fixing::Dual,
            },
            record::Record::Tightened {
                column: z,
                side: domain::Side::Lower,
                value: 1,
                row: r_force,
            },
            record::Record::Tightened {
                column: w,
                side: domain::Side::Lower,
                value: 1,
                row: r_force,
            },
        ];
        assert!(replay::check(
            &mip_rep,
            &steps,
            &outcome::Contradiction::Row(r_inf),
        ));
        // Forged marginal dual fix on the blocked mixed-weight knapsack (Case 2) must fail replay.
        assert!(!replay::check(
            &mip_cnt,
            &[record::Record::Fixed {
                column: x1,
                value: 1,
                fixing: record::Fixing::Dual,
            }],
            &outcome::Contradiction::Row(row::Id::new(0)),
        ));
    }
}
