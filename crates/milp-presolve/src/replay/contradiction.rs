//! Contradiction witness verification helpers for reduction log replay.

mod probes;

use milp_core::{clock, domain, problem, space};
use milp_model::{kernel, policy};

use super::super::{
    clean, clique, component, cover, disjunctive, indicator, math, record, reduce, trivial, working,
};

/// Replayed state in which the last clique pass started.
pub(super) struct CliquePassStart {
    state: working::Working,
}

impl CliquePassStart {
    pub(super) fn capture(ws: &working::Working) -> Self {
        Self {
            state: probes::clone_working(ws),
        }
    }

    /// Confirms `c` by rerunning that pass, or by closing its implications over the final `ws`.
    pub(super) fn confirm(
        &self,
        ws: &working::Working,
        c: &record::Contradiction,
        clock: &mut clock::DetClock,
    ) -> bool {
        probes::confirm_from_clique_pass_start(&self.state, ws, c, clock)
    }
}

pub(super) fn confirm_contradiction(
    ws: &mut working::Working,
    orig_problem: &problem::Problem,
    c: &record::Contradiction,
    big_m_limit: Option<u64>,
    clock: &mut clock::DetClock,
) -> bool {
    // Run confirmation on an unframed clock preserving worker/weights so an expired outer
    // frame cannot silently turn a valid witness into a false rejection.
    let mut local_clock = clock::DetClock::new(clock.worker(), clock.weights());
    let confirmed = confirm_contradiction_inner(ws, orig_problem, c, big_m_limit, &mut local_clock);
    clock.charge_sub_ticks(local_clock.spent_sub_ticks());
    confirmed
}

fn column_touches_constraint(
    ws: &working::Working,
    constraint: problem::constraint::Id,
    col_slot: usize,
) -> bool {
    if let Some(Some(r_idx)) = ws.form.orig_row_map.get(constraint.slot()).copied()
        && row_holds_column(ws, r_idx, col_slot)
    {
        return true;
    }
    if ws.form.indicators.iter().any(|ind| {
        ind.live
            && ind.orig_id == Some(constraint)
            && (ind.literal as usize == col_slot
                || ind
                    .terms
                    .iter()
                    .any(|&(s, c)| s as usize == col_slot && c != 0))
    }) {
        return true;
    }
    ws.form.cardinalities.iter().any(|card| {
        card.live
            && card.orig_id == Some(constraint)
            && card.columns.iter().any(|&s| s as usize == col_slot)
    })
}

fn row_holds_column(ws: &working::Working, r_idx: usize, col_idx: usize) -> bool {
    ws.form.rows.get(r_idx).is_some_and(|rw| {
        rw.live
            && rw
                .terms
                .iter()
                .any(|&(s, c)| s as usize == col_idx && c != 0)
    })
}

fn single_row_contradicts_column(ws: &working::Working, r_idx: usize, col_idx: usize) -> bool {
    let (Some(rw), Some(b), Some(o)) = (
        ws.form.rows.get(r_idx),
        ws.cols.boxes.get(col_idx),
        ws.cols.opens.get(col_idx),
    ) else {
        return false;
    };
    if !rw.live {
        return false;
    }
    let Some(span) = math::Span::over(&rw.terms, &ws.cols.boxes, &ws.cols.opens) else {
        return false;
    };
    if span.is_infeasible(rw.lower, rw.upper) {
        return true;
    }
    let mut unfixed_target = false;
    let mut other_unfixed = false;
    for &(slot, coeff) in &rw.terms {
        if coeff == 0 || ws.fixed_value(slot).is_some() {
            continue;
        }
        if slot as usize == col_idx {
            unfixed_target = true;
        } else {
            other_unfixed = true;
        }
    }
    if unfixed_target
        && !other_unfixed
        && matches!(
            math::RowMath::scale_row(
                &rw.terms,
                rw.lower,
                rw.upper,
                &ws.cols.boxes,
                &ws.cols.opens,
                &ws.cols.kinds,
            ),
            math::ScaleResult::Infeasible
        )
    {
        return true;
    }
    let mut implied = Vec::new();
    math::RowMath::collect_implied_bounds(
        &rw.terms,
        rw.lower,
        rw.upper,
        span,
        math::ColumnDomains {
            boxes: &ws.cols.boxes,
            opens: &ws.cols.opens,
            kinds: &ws.cols.kinds,
        },
        &mut implied,
    );
    let mut imp_lo = (!o.lower_open).then_some(b.lower());
    let mut imp_hi = (!o.upper_open).then_some(b.upper());
    for ib in implied {
        if ib.col as usize != col_idx {
            continue;
        }
        match ib.side {
            domain::Side::Lower => {
                imp_lo = Some(imp_lo.map_or(ib.value, |cur| cur.max(ib.value)));
            }
            domain::Side::Upper => {
                imp_hi = Some(imp_hi.map_or(ib.value, |cur| cur.min(ib.value)));
            }
        }
    }
    matches!((imp_lo, imp_hi), (Some(lo), Some(hi)) if lo > hi)
}

fn confirm_contradiction_inner(
    ws: &mut working::Working,
    orig_problem: &problem::Problem,
    c: &record::Contradiction,
    big_m_limit: Option<u64>,
    clock: &mut clock::DetClock,
) -> bool {
    match c {
        record::Contradiction::Column { column, row } => {
            let idx = column.slot();
            if let (Some(b), Some(o)) = (ws.cols.boxes.get(idx), ws.cols.opens.get(idx))
                && !o.lower_open
                && !o.upper_open
                && b.lower() > b.upper()
            {
                return true;
            }
            let col_touches_witness = row.is_some_and(|w| column_touches_constraint(ws, w, idx));
            if let Some(w_id) = row
                && col_touches_witness
                && let Some(Some(r_idx)) = ws.form.orig_row_map.get(w_id.slot()).copied()
                && single_row_contradicts_column(ws, r_idx, idx)
            {
                return true;
            }
            // A conflict on a synthesized or shadow row has no original constraint to name.
            if row.is_none()
                && ws.inc.row_inc.get(idx).is_some_and(|inc| {
                    inc.iter().any(|&r_idx| {
                        ws.form
                            .rows
                            .get(r_idx)
                            .is_some_and(|rw| rw.orig_id.is_none())
                            && row_holds_column(ws, r_idx, idx)
                            && single_row_contradicts_column(ws, r_idx, idx)
                    })
                })
            {
                return true;
            }
            let matches_col =
                |base_ws: &working::Working, deduced: &record::Contradiction| match deduced {
                    record::Contradiction::Column {
                        column: d_col,
                        row: d_row,
                    } => match row {
                        Some(w) => {
                            *d_row == Some(*w)
                                && (d_col.slot() == column.slot() || col_touches_witness)
                        }
                        None => d_col.slot() == column.slot(),
                    },
                    record::Contradiction::Row { row: d_row, .. } => match (row, d_row) {
                        (Some(w), record::RowRef::Original(d_orig)) => {
                            w == d_orig && col_touches_witness
                        }
                        (None, record::RowRef::Original(d_orig)) => {
                            base_ws.form.indicators.iter().any(|ind| {
                                ind.orig_id == Some(*d_orig)
                                    && ind.literal as usize == column.slot()
                            })
                        }
                        (_, record::RowRef::Synthetic(_)) => false,
                    },
                    _ => false,
                };
            // Probe isolated passes on cloned workspaces first so an unrelated contradiction
            // found earlier by another pass cannot preempt confirming the witnessed conflict.
            {
                let mut snap = probes::clone_working(ws);
                if let Err(ref deduced) =
                    clique::run(&mut snap, space::Acceptance::Every, None, clock)
                    && matches_col(&snap, deduced)
                {
                    return true;
                }
            }
            if probes::has_unfolded_live_row(ws, clock) {
                // `clean::run` may silently fold fixed columns out of live rows before `clique::run`
                // extracts binary conflicts; replay folds those rows on a clone so an earlier
                // unrelated row contradiction inside `clean::run` does not preempt `clique::run`.
                let mut snap = probes::clone_working(ws);
                if probes::fold_live_rows(&mut snap, clock)
                    && let Err(ref deduced) =
                        clique::run(&mut snap, space::Acceptance::Every, None, clock)
                    && matches_col(&snap, deduced)
                {
                    return true;
                }
            }
            {
                let mut snap = probes::clone_working(ws);
                if let Err(ref deduced) =
                    clean::run(&mut snap, space::Acceptance::Every, None, clock)
                    && matches_col(&snap, deduced)
                {
                    return true;
                }
            }
            {
                let mut snap = probes::clone_working(ws);
                match indicator::run(
                    &mut snap,
                    orig_problem,
                    policy::IndicatorPresolveMode::SixPhase,
                    big_m_limit,
                    space::Acceptance::Every,
                    None,
                    clock,
                ) {
                    Err(ref deduced) if matches_col(&snap, deduced) => return true,
                    Ok(_) => match clique::run(&mut snap, space::Acceptance::Every, None, clock) {
                        Err(ref deduced) if matches_col(&snap, deduced) => return true,
                        Ok(_) => {
                            if probes::has_unfolded_live_row(&snap, clock)
                                && probes::fold_live_rows(&mut snap, clock)
                                && let Err(ref deduced) =
                                    clique::run(&mut snap, space::Acceptance::Every, None, clock)
                                && matches_col(&snap, deduced)
                            {
                                return true;
                            }
                        }
                        Err(_) => {}
                    },
                    Err(_) => {}
                }
            }
            for _ in 0..2 {
                let ind_changed = match indicator::run(
                    ws,
                    orig_problem,
                    policy::IndicatorPresolveMode::SixPhase,
                    big_m_limit,
                    space::Acceptance::Every,
                    None,
                    clock,
                ) {
                    Ok(changed) => changed,
                    Err(ref deduced) => return matches_col(ws, deduced),
                };
                let clean_changed = match clean::run(ws, space::Acceptance::Every, None, clock) {
                    Ok(changed) => changed,
                    Err(ref deduced) => return matches_col(ws, deduced),
                };
                let clique_analysis = match clique::run(ws, space::Acceptance::Every, None, clock) {
                    Ok(analysis) => analysis,
                    Err(ref deduced) => return matches_col(ws, deduced),
                };
                if let Some(w_id) = row
                    && column_touches_constraint(ws, *w_id, idx)
                    && let Some(Some(r_idx)) = ws.form.orig_row_map.get(w_id.slot()).copied()
                    && let Some(rw) = ws.form.rows.get(r_idx)
                    && rw.live
                    && let Some(span) = math::Span::over(&rw.terms, &ws.cols.boxes, &ws.cols.opens)
                    && span.is_infeasible(rw.lower, rw.upper)
                {
                    return true;
                }
                if !(ind_changed || clean_changed || clique_analysis.modified) {
                    break;
                }
            }
            false
        }
        record::Contradiction::Row { row, .. } => {
            if probes::row_directly_infeasible(ws, *row)
                || probes::settled_indicator_infeasible(ws, *row)
            {
                return true;
            }
            let matches_row = |deduced: &record::Contradiction| matches!(deduced, record::Contradiction::Row { row: d_row, .. } if d_row == row);
            let initial_decomp = component::decompose(ws, clock);
            let target_only = component::Decomposition {
                components: initial_decomp
                    .components
                    .into_iter()
                    .filter(|comp| {
                        comp.rows.iter().any(|&r| ws.row_ref(r) == Some(*row))
                            || comp.indicators.iter().any(|&i| {
                                matches!(row, record::RowRef::Original(id)
                                    if ws.form.indicators.get(i).and_then(|ind| ind.orig_id) == Some(*id))
                            })
                            || comp.cardinalities.iter().any(|&k| {
                                matches!(row, record::RowRef::Original(id)
                                    if ws.form.cardinalities.get(k).and_then(|cd| cd.orig_id) == Some(*id))
                            })
                    })
                    .collect(),
            };
            // Probe isolated passes on cloned workspaces first so an unrelated contradiction
            // found earlier by another pass cannot preempt confirming the witnessed conflict.
            {
                let mut snap = probes::clone_working(ws);
                if matches!(
                    clean::run(&mut snap, space::Acceptance::Every, None, clock),
                    Err(ref deduced) if matches_row(deduced)
                ) {
                    return true;
                }
            }
            if probes::probe_fold_and_merge_row(ws, *row, clock) {
                return true;
            }
            {
                let mut snap = probes::clone_working(ws);
                match clique::run(&mut snap, space::Acceptance::Every, None, clock) {
                    Err(ref deduced) if matches_row(deduced) => return true,
                    Ok(_) if probes::row_directly_infeasible(&snap, *row) => return true,
                    _ => {}
                }
            }
            if probes::has_unfolded_live_row(ws, clock) {
                let mut snap = probes::clone_working(ws);
                if probes::fold_live_rows(&mut snap, clock) {
                    match clique::run(&mut snap, space::Acceptance::Every, None, clock) {
                        Err(ref deduced) if matches_row(deduced) => return true,
                        Ok(_) if probes::row_directly_infeasible(&snap, *row) => return true,
                        _ => {}
                    }
                }
            }
            // The block solver names the first row of a block without a point. A block it solved
            // before retired its rows unlogged; here those rows stay live with no free column.
            let free_only = probes::without_settled_constraints(ws, &target_only);
            for blocks in [&target_only, &free_only] {
                let mut snap = probes::clone_working(ws);
                if matches!(
                    trivial::solve_trivial_components(
                        &mut snap,
                        orig_problem,
                        blocks,
                        space::Acceptance::Every,
                        None,
                        clock,
                    ),
                    Err(ref deduced) if matches_row(deduced)
                ) {
                    return true;
                }
            }
            let max_iters = ws
                .cols
                .boxes
                .len()
                .saturating_add(ws.form.indicators.len())
                .saturating_add(4);
            for _ in 0..max_iters {
                let ind_changed = match indicator::run(
                    ws,
                    orig_problem,
                    policy::IndicatorPresolveMode::SixPhase,
                    big_m_limit,
                    space::Acceptance::Every,
                    None,
                    clock,
                ) {
                    Ok(changed) => changed,
                    Err(ref deduced) => return matches_row(deduced),
                };
                let clean_changed = match clean::run(ws, space::Acceptance::Every, None, clock) {
                    Ok(changed) => changed,
                    Err(ref deduced) => return matches_row(deduced),
                };
                let merge_changed =
                    match reduce::parallel_rows::merge_parallel_rows(ws, None, clock) {
                        Ok(changed) => changed,
                        Err(ref deduced) => return matches_row(deduced),
                    };
                let clique_analysis = match clique::run(ws, space::Acceptance::Every, None, clock) {
                    Ok(analysis) => analysis,
                    Err(ref deduced) => return matches_row(deduced),
                };
                if !(ind_changed || clean_changed || merge_changed || clique_analysis.modified) {
                    break;
                }
            }
            let decomp = component::decompose(ws, clock);
            matches!(
                trivial::solve_trivial_components(
                    ws,
                    orig_problem,
                    &decomp,
                    space::Acceptance::Every,
                    None,
                    clock,
                ),
                Err(ref deduced) if matches_row(deduced)
            )
        }
        record::Contradiction::Cardinality {
            constraint,
            min_sum,
            max_sum,
            rhs,
        } => ws
            .form
            .cardinalities
            .iter()
            .filter(|card| card.live && card.orig_id == Some(*constraint))
            .any(|card| {
                let mut fixed_ones = 0_u32;
                let mut max_ones = 0_u32;
                for &s in &card.columns {
                    match ws.fixed_value(s) {
                        Some(1) => {
                            fixed_ones = fixed_ones.saturating_add(1);
                            max_ones = max_ones.saturating_add(1);
                        }
                        Some(0) => {}
                        _ => max_ones = max_ones.saturating_add(1),
                    }
                }
                let violated = match card.sense {
                    problem::constraint::CardinalitySense::AtMost => fixed_ones > card.rhs,
                    problem::constraint::CardinalitySense::AtLeast => max_ones < card.rhs,
                    problem::constraint::CardinalitySense::Equal => {
                        fixed_ones > card.rhs || max_ones < card.rhs
                    }
                };
                violated && fixed_ones == *min_sum && max_ones == *max_sum && card.rhs == *rhs
            }),
        record::Contradiction::ProbeBothInfeasible { column, .. } => {
            confirm_probe_both_infeasible(ws, *column, clock)
        }
        record::Contradiction::DisjunctiveCover { row, budget_k, .. } => {
            // Fixings logged while the group was probed can leave no switch that moves `row`; then
            // the row fails on its own.
            if probes::row_directly_infeasible(ws, record::RowRef::Original(*row)) {
                return true;
            }
            let empty_imp = kernel::structure::ImplicationTable::new();
            if cover::refute::verify_disjunctive_cover(ws, &empty_imp, *row, *budget_k, clock) {
                return true;
            }
            {
                let mut snap = probes::clone_working(ws);
                if let Ok(ca) = clique::run(&mut snap, space::Acceptance::Every, None, clock)
                    && (!ca.implications.edges().is_empty() || ca.modified)
                    && cover::refute::verify_disjunctive_cover(
                        &snap,
                        &ca.implications,
                        *row,
                        *budget_k,
                        clock,
                    )
                {
                    return true;
                }
            }
            if !probes::has_unfolded_live_row(ws, clock) {
                return false;
            }
            let mut snap = probes::clone_working(ws);
            if !probes::fold_live_rows(&mut snap, clock) {
                return false;
            }
            let Ok(ca) = clique::run(&mut snap, space::Acceptance::Every, None, clock) else {
                return false;
            };
            if ca.implications.edges().is_empty() && !ca.modified {
                return false;
            }
            cover::refute::verify_disjunctive_cover(&snap, &ca.implications, *row, *budget_k, clock)
        }
    }
}

fn branch_refuted(
    ws: &working::Working,
    engine: &mut disjunctive::SparseBranchEngine,
    implications: &kernel::structure::ImplicationTable,
    col_slot: u32,
    val: i64,
    clock: &mut clock::DetClock,
) -> bool {
    match engine.probe_branch(ws, implications, col_slot, val, None, clock) {
        disjunctive::BranchOutcome::Infeasible { .. } => true,
        disjunctive::BranchOutcome::Feasible { changes } => {
            cover::conditional::check_conditional_covering_refutation(
                ws,
                engine,
                implications,
                cover::conditional::ProbeRefutationContext {
                    probe_col: col_slot,
                    probe_val: val,
                    changes: &changes,
                },
                None,
                clock,
            )
            .ok()
            .flatten()
            .is_some()
        }
        disjunctive::BranchOutcome::Interrupted => false,
    }
}

/// Whether `implications` and propagation from `ws` refute both values of binary `column`.
fn both_branches_refuted(
    ws: &working::Working,
    implications: &kernel::structure::ImplicationTable,
    column: problem::column::Id,
    clock: &mut clock::DetClock,
) -> bool {
    let Some(col_slot) = binary_slot(ws, column) else {
        return false;
    };
    let mut engine = disjunctive::SparseBranchEngine::new(ws, clock);
    branch_refuted(ws, &mut engine, implications, col_slot, 0, clock)
        && branch_refuted(ws, &mut engine, implications, col_slot, 1, clock)
}

/// Slot of `column` when it is an integer column within `[0, 1]`.
fn binary_slot(ws: &working::Working, column: problem::column::Id) -> Option<u32> {
    let slot = u32::try_from(column.slot()).ok()?;
    let integer =
        ws.cols.kinds.get(column.slot()).copied() == Some(problem::column::Integrality::Integer);
    let binary = ws.is_binary(slot) || ws.fixed_value(slot).is_some_and(|v| v == 0 || v == 1);
    (integer && binary).then_some(slot)
}

fn confirm_probe_both_infeasible(
    ws: &working::Working,
    column: problem::column::Id,
    clock: &mut clock::DetClock,
) -> bool {
    let empty_imp = kernel::structure::ImplicationTable::new();
    if (binary_slot(ws, column).is_some() && probes::any_row_infeasible(ws))
        || both_branches_refuted(ws, &empty_imp, column, clock)
    {
        return true;
    }
    {
        let mut snap = probes::clone_working(ws);
        if let Ok(ca) = clique::run(&mut snap, space::Acceptance::Every, None, clock)
            && (!ca.implications.edges().is_empty() || ca.modified)
            && both_branches_refuted(&snap, &ca.implications, column, clock)
        {
            return true;
        }
    }
    if !probes::has_unfolded_live_row(ws, clock) {
        return false;
    }
    let mut snap = probes::clone_working(ws);
    if !probes::fold_live_rows(&mut snap, clock) {
        return false;
    }
    let Ok(ca) = clique::run(&mut snap, space::Acceptance::Every, None, clock) else {
        return false;
    };
    if ca.implications.edges().is_empty() && !ca.modified {
        return false;
    }
    both_branches_refuted(&snap, &ca.implications, column, clock)
}

pub(super) fn is_same_contradiction_column(
    c: &record::Contradiction,
    col: problem::column::Id,
) -> bool {
    match c {
        record::Contradiction::Column { column, .. } => column.slot() == col.slot(),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem, space};
    use milp_model::policy;

    use crate::{record, replay};

    fn test_clock() -> clock::DetClock {
        clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform())
    }

    fn origin(tag: u32) -> problem::constraint::Origin {
        problem::constraint::Origin::Model(problem::constraint::Tag::new(tag))
    }

    #[test]
    fn unverified_probe_both_and_disjunctive_cover_contradictions_are_rejected() {
        let mut b = problem::builder::Builder::new();
        let x = b.add_binary().expect("x");
        let y = b.add_binary().expect("y");
        let r0 = b
            .add_linear_domain(vec![(x, 1), (y, 1)], domain::Range::AtLeast(1), origin(1))
            .expect("r0");
        b.objective(vec![(x, 1), (y, 1)]).expect("obj");
        let prob = b.build().expect("prob");

        let probe_fake = record::Contradiction::ProbeBothInfeasible {
            column: x,
            low_witness: None,
            high_witness: None,
        };
        let mut clk1 = test_clock();
        assert!(matches!(
            replay::verify_replay(&prob, &[], Some(&probe_fake), &mut clk1),
            Err(replay::ReplayError::UnconfirmedContradiction(_))
        ));

        let cover_fake = record::Contradiction::DisjunctiveCover {
            row: r0,
            budget_k: 1,
            reachable_bound: 0,
        };
        let mut clk2 = test_clock();
        assert!(matches!(
            replay::verify_replay(&prob, &[], Some(&cover_fake), &mut clk2),
            Err(replay::ReplayError::UnconfirmedContradiction(_))
        ));

        // A single-branch inconsistent bound tightening must not confirm ProbeBothInfeasible early.
        let recs = [record::Record::BoundTightened {
            column: x,
            lower: Some(2),
            upper: None,
            fixing: record::Fixing::Activity,
        }];
        let mut clk3 = test_clock();
        assert!(matches!(
            replay::verify_replay(&prob, &recs, Some(&probe_fake), &mut clk3),
            Err(replay::ReplayError::InconsistentBound {
                index: 0,
                column: 0,
            })
        ));
    }

    #[test]
    fn confirm_contradiction_filters_retired_cardinality_and_ignores_unrelated_failures() {
        // 1. Retired cardinality must not falsely confirm even if columns are later fixed to 1.
        let mut b = problem::builder::Builder::new();
        let x = b.add_binary().expect("x");
        let y = b.add_binary().expect("y");
        let card = b
            .add_cardinality(
                vec![x, y],
                problem::constraint::CardinalitySense::AtMost,
                1,
                origin(20),
            )
            .expect("card");
        b.objective(vec![(x, 1), (y, 1)]).expect("obj");
        let prob = b.build().expect("prob");

        let mut clk = test_clock();
        let mut ws = crate::working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        assert!(ws.retire_cardinality(0));
        let _ = ws.fix_column(
            u32::try_from(x.slot()).expect("x"),
            1,
            record::Fixing::FixedInitially,
            None,
        );
        let _ = ws.fix_column(
            u32::try_from(y.slot()).expect("y"),
            1,
            record::Fixing::FixedInitially,
            None,
        );
        let card_witness = record::Contradiction::Cardinality {
            constraint: card,
            min_sum: 2,
            max_sum: 2,
            rhs: 1,
        };
        assert!(!super::confirm_contradiction(
            &mut ws,
            &prob,
            &card_witness,
            Some(milp_model::policy::IndicatorPresolve::DEFAULT_BIG_M_NUMERIC_LIMIT.get()),
            &mut clk
        ));

        // 2. Unrelated infeasible row must not confirm a witness for a different row or column.
        let mut b2 = problem::builder::Builder::new();
        let a = b2.add_binary().expect("a");
        let c = b2.add_binary().expect("c");
        let r_bad = b2
            .add_linear_domain(vec![(a, 1), (c, 1)], domain::Range::AtLeast(2), origin(21))
            .expect("r_bad");
        let r_ok = b2
            .add_linear_domain(vec![(a, 1), (c, 1)], domain::Range::AtLeast(0), origin(22))
            .expect("r_ok");
        b2.objective(vec![(a, 1), (c, 1)]).expect("obj2");
        let prob2 = b2.build().expect("prob2");

        let wrong_row = record::Contradiction::Row {
            row: record::RowRef::Original(r_ok),
            least: 0,
            most: 0,
        };
        let mut clk2 = test_clock();
        let mut ws2 = crate::working::Working::from_problem(&prob2, None, &mut clk2).expect("ws2");
        let _ = ws2.fix_column(
            u32::try_from(a.slot()).expect("a"),
            0,
            record::Fixing::FixedInitially,
            None,
        );
        assert!(!super::confirm_contradiction(
            &mut ws2,
            &prob2,
            &wrong_row,
            Some(milp_model::policy::IndicatorPresolve::DEFAULT_BIG_M_NUMERIC_LIMIT.get()),
            &mut clk2
        ));

        let wrong_col = record::Contradiction::Column {
            column: a,
            row: Some(r_ok),
        };
        let mut clk3 = test_clock();
        let mut ws3 = crate::working::Working::from_problem(&prob2, None, &mut clk3).expect("ws3");
        let _ = ws3.fix_column(
            u32::try_from(a.slot()).expect("a"),
            0,
            record::Fixing::FixedInitially,
            None,
        );
        assert!(!super::confirm_contradiction(
            &mut ws3,
            &prob2,
            &wrong_col,
            Some(milp_model::policy::IndicatorPresolve::DEFAULT_BIG_M_NUMERIC_LIMIT.get()),
            &mut clk3
        ));

        // 3. Matching Row contradiction confirms even when the caller's clock frame is expired.
        let right_row = record::Contradiction::Row {
            row: record::RowRef::Original(r_bad),
            least: 0,
            most: 1,
        };
        let mut clk4 = test_clock();
        let mut frame = clk4.push_frame_sub_ticks(0);
        let mut ws4 =
            crate::working::Working::from_problem(&prob2, None, frame.clock_mut()).expect("ws4");
        let _ = ws4.fix_column(
            u32::try_from(a.slot()).expect("a"),
            0,
            record::Fixing::FixedInitially,
            None,
        );
        assert!(frame.clock_mut().is_frame_expired());
        assert!(super::confirm_contradiction(
            &mut ws4,
            &prob2,
            &right_row,
            Some(milp_model::policy::IndicatorPresolve::DEFAULT_BIG_M_NUMERIC_LIMIT.get()),
            frame.clock_mut()
        ));
    }

    #[test]
    fn unrelated_clique_error_does_not_confirm_disjunctive_cover_or_probe_both() {
        let mut b = problem::builder::Builder::new();
        let a = b.add_binary().expect("a");
        let c = b.add_binary().expect("c");
        let x = b.add_binary().expect("x");
        let y = b.add_binary().expect("y");
        // Contradictory pair forces `clique::run` to return `Err(_)` via Tarjan SCC.
        b.add_linear_domain(vec![(a, 1), (c, 1)], domain::Range::Equal(1), origin(30))
            .expect("eq_comp");
        b.add_linear_domain(vec![(a, 1), (c, -1)], domain::Range::Equal(0), origin(31))
            .expect("eq_same");
        let r_ok = b
            .add_linear_domain(vec![(x, 1), (y, 1)], domain::Range::AtLeast(1), origin(32))
            .expect("r_ok");
        b.objective(vec![(a, 1), (c, 1), (x, 1), (y, 1)])
            .expect("obj");
        let prob = b.build().expect("prob");

        // Guard: ensure the fixture genuinely hits `clique::run -> Err(_)`.
        let mut guard_clk = test_clock();
        let mut guard_ws =
            crate::working::Working::from_problem(&prob, None, &mut guard_clk).expect("guard_ws");
        assert!(
            crate::clique::run(
                &mut guard_ws,
                milp_core::space::Acceptance::Every,
                None,
                &mut guard_clk
            )
            .is_err(),
            "fixture must trigger Err(_) from clique::run"
        );

        let cover_fake = record::Contradiction::DisjunctiveCover {
            row: r_ok,
            budget_k: 1,
            reachable_bound: 0,
        };
        let mut clk_cover = test_clock();
        assert!(matches!(
            replay::verify_replay(&prob, &[], Some(&cover_fake), &mut clk_cover),
            Err(replay::ReplayError::UnconfirmedContradiction(_))
        ));

        let probe_fake = record::Contradiction::ProbeBothInfeasible {
            column: x,
            low_witness: None,
            high_witness: None,
        };
        let mut clk_probe = test_clock();
        assert!(matches!(
            replay::verify_replay(&prob, &[], Some(&probe_fake), &mut clk_probe),
            Err(replay::ReplayError::UnconfirmedContradiction(_))
        ));
    }

    #[test]
    fn unrelated_covering_group_early_exits_do_not_confirm_disjunctive_cover() {
        // Case 1 (budget exhausted via infeasible inactive branches, cover::refute line 579):
        // Native cardinality `a + b + c <= 1` with `a == 1` and `b == 1` forced indirectly via
        // linear rows so all three remain unfixed binaries until probed.
        let mut b = problem::builder::Builder::new();
        let a = b.add_binary().expect("a");
        let bv = b.add_binary().expect("b");
        let c = b.add_binary().expect("c");
        let d = b.add_binary().expect("d");
        let e = b.add_binary().expect("e");
        let x = b.add_binary().expect("x");
        let y = b.add_binary().expect("y");
        let card_bad = b
            .add_cardinality(
                vec![a, bv, c],
                problem::constraint::CardinalitySense::AtMost,
                1,
                origin(40),
            )
            .expect("card_bad");
        // a + d >= 1 and a - d >= 1 force a = 1 under probing without fixing a initially.
        b.add_linear_domain(vec![(a, 1), (d, 1)], domain::Range::AtLeast(1), origin(41))
            .expect("a_force_1");
        b.add_linear_domain(vec![(a, 1), (d, -1)], domain::Range::AtLeast(1), origin(42))
            .expect("a_force_2");
        // b + e >= 1 and b - e >= 1 force b = 1 under probing without fixing b initially.
        b.add_linear_domain(vec![(bv, 1), (e, 1)], domain::Range::AtLeast(1), origin(43))
            .expect("b_force_1");
        b.add_linear_domain(
            vec![(bv, 1), (e, -1)],
            domain::Range::AtLeast(1),
            origin(44),
        )
        .expect("b_force_2");
        let r_ok = b
            .add_linear_domain(vec![(x, 1), (y, 1)], domain::Range::AtLeast(1), origin(45))
            .expect("r_ok");
        b.objective(vec![(x, 1), (y, 1)]).expect("obj");
        let prob = b.build().expect("prob");

        let cover_fake = record::Contradiction::DisjunctiveCover {
            row: r_ok,
            budget_k: 1,
            reachable_bound: 0,
        };
        let mut clk_fake = test_clock();
        assert!(matches!(
            replay::verify_replay(&prob, &[], Some(&cover_fake), &mut clk_fake),
            Err(replay::ReplayError::UnconfirmedContradiction(_))
        ));

        let cover_real = record::Contradiction::DisjunctiveCover {
            row: card_bad,
            budget_k: 1,
            reachable_bound: 0,
        };
        let mut clk_real = test_clock();
        let rep = replay::verify_replay(&prob, &[], Some(&cover_real), &mut clk_real)
            .expect("matching covering group must confirm");
        assert!(rep.contradiction_confirmed);

        // Case 2 (both branches infeasible, cover::refute line 573):
        // Native cardinality `a + b + c <= 1` where `a` fails on both 0 and 1 via linear rows
        // (without contradicting `clique::run`).
        let mut b2 = problem::builder::Builder::new();
        let a2 = b2.add_binary().expect("a2");
        let b2v = b2.add_binary().expect("b2");
        let c2 = b2.add_binary().expect("c2");
        let d2 = b2.add_integer(0, 1).expect("d2");
        let x2 = b2.add_binary().expect("x2");
        let y2 = b2.add_binary().expect("y2");
        let card_both = b2
            .add_cardinality(
                vec![a2, b2v, c2],
                problem::constraint::CardinalitySense::AtMost,
                1,
                origin(50),
            )
            .expect("card_both");
        // a2 = 0 => d2 >= 2 (impossible); a2 = 1 => d2 <= -1 (impossible).
        b2.add_linear_domain(
            vec![(a2, 2), (d2, 1)],
            domain::Range::AtLeast(2),
            origin(51),
        )
        .expect("both_lo");
        b2.add_linear_domain(vec![(a2, 2), (d2, 1)], domain::Range::AtMost(1), origin(52))
            .expect("both_hi");
        let r_ok2 = b2
            .add_linear_domain(
                vec![(x2, 1), (y2, 1)],
                domain::Range::AtLeast(1),
                origin(53),
            )
            .expect("r_ok2");
        b2.objective(vec![(x2, 1), (y2, 1)]).expect("obj2");
        let prob2 = b2.build().expect("prob2");

        let cover_fake2 = record::Contradiction::DisjunctiveCover {
            row: r_ok2,
            budget_k: 1,
            reachable_bound: 0,
        };
        let mut clk_fake2 = test_clock();
        assert!(matches!(
            replay::verify_replay(&prob2, &[], Some(&cover_fake2), &mut clk_fake2),
            Err(replay::ReplayError::UnconfirmedContradiction(_))
        ));

        let cover_real2 = record::Contradiction::DisjunctiveCover {
            row: card_both,
            budget_k: 1,
            reachable_bound: 0,
        };
        let mut clk_real2 = test_clock();
        let rep2 = replay::verify_replay(&prob2, &[], Some(&cover_real2), &mut clk_real2)
            .expect("matching both-infeasible covering group must confirm");
        assert!(rep2.contradiction_confirmed);
    }

    #[test]
    fn retry_loop_span_check_rejects_unrelated_and_zero_coeff_column_witness() {
        let mut b = problem::builder::Builder::new();
        let x = b.add_binary().expect("x");
        let y = b.add_binary().expect("y");
        let z = b.add_integer(0, 2).expect("z");
        let t = b.add_integer(0, 2).expect("t");
        let r = b.add_integer(0, 2).expect("r");
        let u = b.add_continuous(0, 1).expect("u");
        let w_row = b
            .add_linear_domain(
                vec![(z, 1), (t, 1), (r, 1)],
                domain::Range::AtMost(2),
                origin(60),
            )
            .expect("w_row");
        b.add_linear_domain(vec![(x, 1), (y, 1)], domain::Range::Equal(1), origin(61))
            .expect("xy_eq_1");
        b.add_linear_domain(
            vec![(x, 2), (y, 2), (z, 1)],
            domain::Range::AtLeast(3),
            origin(62),
        )
        .expect("trig_z");
        b.add_linear_domain(
            vec![(x, 2), (y, 2), (t, 1)],
            domain::Range::AtLeast(3),
            origin(63),
        )
        .expect("trig_t");
        b.add_linear_domain(
            vec![(x, 2), (y, 2), (r, 1)],
            domain::Range::AtLeast(3),
            origin(64),
        )
        .expect("trig_r");
        b.add_linear_domain(vec![(u, 1)], domain::Range::AtLeast(0), origin(65))
            .expect("u_ok");
        b.objective(vec![(u, 1)]).expect("obj");
        let prob = b.build().expect("prob");

        // Verify non-vacuity: the loop passes all return Ok(_), yet `w_row` transitions from
        // span-feasible before the loop to span-infeasible right at the retry-loop span check.
        let mut clk_probe = test_clock();
        let mut ws_probe =
            crate::working::Working::from_problem(&prob, None, &mut clk_probe).expect("ws_probe");
        let r_idx = ws_probe
            .form
            .orig_row_map
            .get(w_row.slot())
            .copied()
            .flatten()
            .expect("w_row mapped");
        let init_row = ws_probe.form.rows.get(r_idx).expect("init_row");
        let init_span =
            crate::math::Span::over(&init_row.terms, &ws_probe.cols.boxes, &ws_probe.cols.opens)
                .expect("init_span");
        assert!(!init_span.is_infeasible(init_row.lower, init_row.upper));
        let big_m = milp_model::policy::IndicatorPresolve::DEFAULT_BIG_M_NUMERIC_LIMIT.get();
        let _ = crate::indicator::run(
            &mut ws_probe,
            &prob,
            milp_model::policy::IndicatorPresolveMode::SixPhase,
            Some(big_m),
            milp_core::space::Acceptance::Every,
            None,
            &mut clk_probe,
        )
        .expect("indicator returns Ok");
        let _ = crate::clean::run(
            &mut ws_probe,
            milp_core::space::Acceptance::Every,
            None,
            &mut clk_probe,
        )
        .expect("clean returns Ok");
        let _ = crate::clique::run(
            &mut ws_probe,
            milp_core::space::Acceptance::Every,
            None,
            &mut clk_probe,
        )
        .expect("clique returns Ok");
        let post_row = ws_probe.form.rows.get(r_idx).expect("post_row");
        let post_span =
            crate::math::Span::over(&post_row.terms, &ws_probe.cols.boxes, &ws_probe.cols.opens)
                .expect("post_span");
        assert!(
            post_span.is_infeasible(post_row.lower, post_row.upper),
            "fixture must make w_row span-infeasible during the retry loop"
        );

        // Unrelated column (both absent and with a dead zero-coefficient term) must be rejected.
        let mut clk = test_clock();
        let mut ws = crate::working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        ws.form
            .rows
            .get_mut(r_idx)
            .expect("w_row mut")
            .terms
            .push((u32::try_from(u.slot()).expect("u"), 0));
        assert!(!super::column_touches_constraint(&ws, w_row, u.slot()));
        assert!(super::column_touches_constraint(&ws, w_row, z.slot()));

        let wrong_col = record::Contradiction::Column {
            column: u,
            row: Some(w_row),
        };
        assert!(!super::confirm_contradiction(
            &mut ws,
            &prob,
            &wrong_col,
            Some(big_m),
            &mut clk
        ));
        let mut clk_replay = test_clock();
        assert!(matches!(
            replay::verify_replay(&prob, &[], Some(&wrong_col), &mut clk_replay),
            Err(replay::ReplayError::UnconfirmedContradiction(_))
        ));

        // Zero-coefficient term in an indicator payload must also be ignored.
        let mut b_ind = problem::builder::Builder::new();
        let a = b_ind.add_binary().expect("a");
        let c = b_ind.add_binary().expect("c");
        let d = b_ind.add_continuous(0, 1).expect("d");
        let ind_id = b_ind
            .add_indicator(
                a,
                problem::constraint::ActiveOn::One,
                problem::constraint::IndicatorMode::If,
                vec![(c, 1)],
                problem::scalar::LinearRange::ge(1),
                origin(70),
            )
            .expect("ind");
        b_ind.objective(vec![(a, 1)]).expect("obj_ind");
        let prob_ind = b_ind.build().expect("prob_ind");
        let mut clk_ind = test_clock();
        let mut ws_ind =
            crate::working::Working::from_problem(&prob_ind, None, &mut clk_ind).expect("ws_ind");
        ws_ind
            .form
            .indicators
            .get_mut(0)
            .expect("ind mut")
            .terms
            .push((u32::try_from(d.slot()).expect("d"), 0));
        assert!(!super::column_touches_constraint(&ws_ind, ind_id, d.slot()));
        assert!(super::column_touches_constraint(&ws_ind, ind_id, a.slot()));
        assert!(super::column_touches_constraint(&ws_ind, ind_id, c.slot()));
    }

    #[test]
    fn replay_config_big_m_limit_controls_indicator_shadow_confirmation() {
        let mut b = problem::builder::Builder::new();
        let z = b.add_binary().expect("z");
        let w = b.add_binary().expect("w");
        let u = b.add_binary().expect("u");
        let c = b.add_continuous(0, 1).expect("c");
        // Exact Big-M is 2_000_001, exceeding DEFAULT_BIG_M_NUMERIC_LIMIT (1_000_000).
        b.add_indicator(
            z,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::If,
            vec![(w, 2_000_000), (c, 1)],
            problem::scalar::LinearRange::le(0),
            origin(80),
        )
        .expect("ind");
        // Transitive implications force z = 1 and w = 1 without triggering 2-var pairing on z.
        b.add_linear_domain(vec![(u, 1), (w, 1)], domain::Range::AtLeast(1), origin(81))
            .expect("u_or_w");
        b.add_linear_domain(vec![(u, 1), (z, -1)], domain::Range::AtMost(0), origin(82))
            .expect("u_imp_z");
        b.add_linear_domain(vec![(w, 1), (z, -1)], domain::Range::AtMost(0), origin(83))
            .expect("w_imp_z");
        b.add_linear_domain(vec![(z, 1), (w, -1)], domain::Range::AtMost(0), origin(84))
            .expect("z_imp_w");
        b.objective(vec![(z, 1), (w, 1), (u, 1)]).expect("obj");
        let prob = b.build().expect("prob");

        // Guard: verify shadow materialization actually depends on `big_m_limit`,
        // and confirm the exact column deduced by `indicator::run` + `clique::run`.
        let mut g_clk = test_clock();
        let mut g_ws = crate::working::Working::from_problem(&prob, None, &mut g_clk).expect("ws");
        let _ = crate::indicator::run(
            &mut g_ws,
            &prob,
            milp_model::policy::IndicatorPresolveMode::SixPhase,
            Some(2_000_001),
            milp_core::space::Acceptance::Every,
            None,
            &mut g_clk,
        )
        .expect("indicator ok");
        assert!(
            g_ws.form
                .indicators
                .first()
                .and_then(|ind| ind.shadow_row)
                .is_some(),
            "raised big_m_limit must materialize shadow row"
        );
        let clique_err = crate::clique::run(
            &mut g_ws,
            milp_core::space::Acceptance::Every,
            None,
            &mut g_clk,
        );
        let witness = match clique_err {
            Err(c @ record::Contradiction::Column { .. }) => c,
            Err(other) => {
                panic!("expected clique::run Column contradiction, got {other:?}")
            }
            Ok(_) => {
                panic!("expected clique::run to fail after Big-M shadow materialization")
            }
        };
        let mut clk_disabled = test_clock();
        assert!(matches!(
            replay::verify_replay_with_config(
                &prob,
                &[],
                Some(&witness),
                replay::ReplayConfig::default().with_big_m_limit(None),
                &mut clk_disabled,
            ),
            Err(replay::ReplayError::UnconfirmedContradiction(_))
        ));
        let mut clk_default = test_clock();
        assert!(matches!(
            replay::verify_replay_with_config(
                &prob,
                &[],
                Some(&witness),
                replay::ReplayConfig::default(),
                &mut clk_default,
            ),
            Err(replay::ReplayError::UnconfirmedContradiction(_))
        ));
        let mut clk_high = test_clock();
        let rep = replay::verify_replay_with_config(
            &prob,
            &[],
            Some(&witness),
            replay::ReplayConfig::default().with_big_m_limit(Some(2_000_001)),
            &mut clk_high,
        )
        .expect("raised big_m_limit must materialize shadow and confirm conflict");
        assert!(rep.contradiction_confirmed);
    }

    #[test]
    fn synthetic_row_contradiction_typed_and_rejects_unconfirmed_witnesses() {
        let mut b = problem::builder::Builder::new();
        let x = b.add_binary().expect("x");
        let y = b.add_binary().expect("y");
        let z = b.add_binary().expect("z");
        let r0 = b
            .add_linear_domain(vec![(z, 1)], domain::Range::AtLeast(0), origin(90))
            .expect("r0");
        b.objective(vec![(x, 1), (y, 1), (z, 1)]).expect("obj");
        let prob = b.build().expect("prob");

        let recs = [
            record::Record::BoundTightened {
                column: z,
                lower: Some(0),
                upper: Some(1),
                fixing: record::Fixing::Activity,
            },
            record::Record::BinaryEquivalent {
                target: x,
                source: y,
                relation: record::Relation::Equal,
            },
            record::Record::BoundTightened {
                column: x,
                lower: Some(1),
                upper: Some(1),
                fixing: record::Fixing::Activity,
            },
            record::Record::BoundTightened {
                column: y,
                lower: Some(0),
                upper: Some(0),
                fixing: record::Fixing::Activity,
            },
        ];

        let syn_witness = record::Contradiction::Row {
            row: record::RowRef::Synthetic(record::SyntheticRow::new(0)),
            least: 1,
            most: 1,
        };
        let mut clk_ok = test_clock();
        let rep = replay::verify_replay(&prob, &recs, Some(&syn_witness), &mut clk_ok)
            .expect("synthetic row contradiction must confirm");
        assert!(rep.contradiction_confirmed);
        assert_eq!(rep.minimal_dependency, vec![1]);

        // Fake synthetic row id and feasible original row id must both be rejected.
        for bad_ref in [
            record::RowRef::Synthetic(record::SyntheticRow::new(99)),
            record::RowRef::Original(r0),
        ] {
            let fake = record::Contradiction::Row {
                row: bad_ref,
                least: 1,
                most: 1,
            };
            let mut clk_bad = test_clock();
            assert!(matches!(
                replay::verify_replay(&prob, &recs, Some(&fake), &mut clk_bad),
                Err(replay::ReplayError::UnconfirmedContradiction(_))
            ));
        }
    }

    #[test]
    fn row_contradiction_respects_big_m_limit_and_runs_clique_in_fixpoint_loop() {
        let mut b = problem::builder::Builder::new();
        let z = b.add_binary().expect("z");
        let w = b.add_binary().expect("w");
        let c = b.add_continuous(0, 1).expect("c");
        let t1 = b.add_integer(0, 2).expect("t1");
        let t2 = b.add_integer(0, 2).expect("t2");
        let t3 = b.add_integer(0, 2).expect("t3");
        // Exact Big-M is 2_000_001, exceeding DEFAULT_BIG_M_NUMERIC_LIMIT (1_000_000).
        // Shadow row yields z = 1 => w = 0; paired with z + w >= 1, clique deduces z + w == 1.
        b.add_indicator(
            z,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::If,
            vec![(w, 2_000_000), (c, 1)],
            problem::scalar::LinearRange::le(0),
            origin(95),
        )
        .expect("ind");
        b.add_linear_domain(vec![(z, 1), (w, 1)], domain::Range::AtLeast(1), origin(96))
            .expect("z_or_w");
        for (idx, ti) in [t1, t2, t3].into_iter().enumerate() {
            b.add_linear_domain(
                vec![(z, 2), (w, 2), (ti, 1)],
                domain::Range::AtLeast(3),
                origin(97 + u32::try_from(idx).expect("idx")),
            )
            .expect("trig_ti");
        }
        let target_row = b
            .add_linear_domain(
                vec![(t1, 1), (t2, 1), (t3, 1)],
                domain::Range::AtMost(2),
                origin(100),
            )
            .expect("target_row");
        b.objective(vec![(z, 1), (w, 1)]).expect("obj");
        let prob = b.build().expect("prob");

        // Guard: verify clique::run returns Ok with modified == true (not Err) after SixPhase
        // shadow materialization, and clean::run then detects the infeasible target_row span.
        let mut g_clk = test_clock();
        let mut g_ws = crate::working::Working::from_problem(&prob, None, &mut g_clk).expect("ws");
        let ind_ok = crate::indicator::run(
            &mut g_ws,
            &prob,
            milp_model::policy::IndicatorPresolveMode::SixPhase,
            Some(2_000_001),
            milp_core::space::Acceptance::Every,
            None,
            &mut g_clk,
        )
        .expect("indicator SixPhase ok");
        assert!(ind_ok, "indicator SixPhase must materialize shadow row");
        let ca = crate::clique::run(
            &mut g_ws,
            milp_core::space::Acceptance::Every,
            None,
            &mut g_clk,
        )
        .expect("clique must return Ok(modified)");
        assert!(ca.modified, "clique must modify ws without throwing");
        let r_idx = g_ws
            .form
            .orig_row_map
            .get(target_row.slot())
            .copied()
            .flatten()
            .expect("target_row mapped");
        let mut clean_err = None;
        for _ in 0..4 {
            match crate::clean::run(
                &mut g_ws,
                milp_core::space::Acceptance::Every,
                None,
                &mut g_clk,
            ) {
                Ok(changed) => {
                    let _ = crate::clique::run(
                        &mut g_ws,
                        milp_core::space::Acceptance::Every,
                        None,
                        &mut g_clk,
                    )
                    .expect("clique ok");
                    if !changed {
                        break;
                    }
                }
                Err(c) => {
                    clean_err = Some(c);
                    break;
                }
            }
        }
        let post_row = g_ws.form.rows.get(r_idx).expect("post_row");
        let post_span =
            crate::math::Span::over(&post_row.terms, &g_ws.cols.boxes, &g_ws.cols.opens)
                .expect("post_span");
        assert!(
            clean_err.is_some() || post_span.is_infeasible(post_row.lower, post_row.upper),
            "target_row must become infeasible: clean_err={clean_err:?} span={post_span:?} vs {:?} boxes={:?}",
            (post_row.lower, post_row.upper),
            g_ws.cols.boxes
        );

        let witness = record::Contradiction::Row {
            row: record::RowRef::Original(target_row),
            least: 3,
            most: 2,
        };
        let mut clk_disabled = test_clock();
        assert!(matches!(
            replay::verify_replay_with_config(
                &prob,
                &[],
                Some(&witness),
                replay::ReplayConfig::default().with_big_m_limit(None),
                &mut clk_disabled,
            ),
            Err(replay::ReplayError::UnconfirmedContradiction(_))
        ));
        let mut clk_default = test_clock();
        assert!(matches!(
            replay::verify_replay_with_config(
                &prob,
                &[],
                Some(&witness),
                replay::ReplayConfig::default(),
                &mut clk_default,
            ),
            Err(replay::ReplayError::UnconfirmedContradiction(_))
        ));
        let mut clk_high = test_clock();
        let rep = replay::verify_replay_with_config(
            &prob,
            &[],
            Some(&witness),
            replay::ReplayConfig::default().with_big_m_limit(Some(2_000_001)),
            &mut clk_high,
        )
        .expect("raised big_m_limit + clique fixpoint must confirm Row contradiction");
        assert!(rep.contradiction_confirmed);
    }

    #[test]
    fn row_confirmation_folds_live_rows_before_clique_probe() {
        let mut b = problem::builder::Builder::new();
        let z = b.add_binary().expect("z");
        let w = b.add_binary().expect("w");
        let s = b.add_binary().expect("s");
        let t = b.add_binary().expect("t");
        let f = b.add_binary().expect("f");
        let u = b.add_continuous(0, 1).expect("u");
        let p = b.add_binary().expect("p");
        let q = b.add_binary().expect("q");
        // Added first so FIFO `dirty_rows` makes `clean::run` fail on `r_unrelated` before `r_target`.
        let r_unrelated = b
            .add_linear_domain(vec![(p, 1), (q, 1)], domain::Range::AtLeast(2), origin(115))
            .expect("r_unrelated");
        // 3-term rows referencing fixed `f = 0` have `norm_rhs == 0`, so unfolded `clique::run`
        // skips them in both `extract_linear_cliques` (`norm_rhs > 0`) and
        // `populate_two_var_linear_implications` (`terms.len() != 2`).
        b.add_linear_domain(
            vec![(z, 1), (w, 1), (f, 1)],
            domain::Range::AtMost(0),
            origin(111),
        )
        .expect("r_imp1");
        b.add_linear_domain(
            vec![(s, 1), (t, 1), (f, 1)],
            domain::Range::AtMost(0),
            origin(112),
        )
        .expect("r_imp2");
        // Target row has no pairwise binary conflict (`(1-z)+(1-w)+(1-s) <= 2`), so it becomes
        // span-infeasible only once `z = w = s = 0` are deduced from the folded rows.
        let r_target = b
            .add_linear_domain(
                vec![(z, 1), (w, 1), (s, 1), (u, 1)],
                domain::Range::AtLeast(2),
                origin(113),
            )
            .expect("r_target");
        let r_ok = b
            .add_linear_domain(vec![(z, 1), (u, 1)], domain::Range::AtLeast(0), origin(114))
            .expect("r_ok");
        b.objective(vec![(z, 1), (w, 1), (u, 1)]).expect("obj");
        let prob = b.build().expect("prob");

        let mut clk = test_clock();
        let mut ws = crate::working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        let _ = ws.fix_column(
            u32::try_from(p.slot()).expect("p"),
            0,
            record::Fixing::FixedInitially,
            None,
        );
        let _ = ws.fix_column(
            u32::try_from(q.slot()).expect("q"),
            0,
            record::Fixing::FixedInitially,
            None,
        );
        let _ = ws.fix_column(
            u32::try_from(f.slot()).expect("f"),
            0,
            record::Fixing::FixedInitially,
            None,
        );
        let big_m = milp_model::policy::IndicatorPresolve::DEFAULT_BIG_M_NUMERIC_LIMIT.get();

        // Guard: `clean::run` fails on `r_unrelated`, and unfolded `clique::run` leaves `r_target` feasible.
        let mut snap_clean = super::probes::clone_working(&ws);
        assert!(matches!(
            crate::clean::run(
                &mut snap_clean,
                milp_core::space::Acceptance::Every,
                None,
                &mut clk,
            ),
            Err(record::Contradiction::Row {
                row: record::RowRef::Original(id),
                ..
            }) if id == r_unrelated
        ));
        let mut snap_unfolded = super::probes::clone_working(&ws);
        let ca_unfolded = crate::clique::run(
            &mut snap_unfolded,
            milp_core::space::Acceptance::Every,
            None,
            &mut clk,
        )
        .expect("unfolded clique ok");
        assert!(!ca_unfolded.modified);
        assert!(!super::probes::row_directly_infeasible(
            &snap_unfolded,
            record::RowRef::Original(r_target)
        ));

        let witness = record::Contradiction::Row {
            row: record::RowRef::Original(r_target),
            least: 0,
            most: 1,
        };
        assert!(super::confirm_contradiction(
            &mut ws,
            &prob,
            &witness,
            Some(big_m),
            &mut clk
        ));
        let wrong = record::Contradiction::Row {
            row: record::RowRef::Original(r_ok),
            least: 0,
            most: 1,
        };
        assert!(!super::confirm_contradiction(
            &mut ws,
            &prob,
            &wrong,
            Some(big_m),
            &mut clk
        ));
    }

    #[test]
    fn disjunctive_cover_and_probe_both_fold_live_rows_before_clique_fallback() {
        let mut b = problem::builder::Builder::new();
        let x = b.add_binary().expect("x");
        let b1 = b.add_binary().expect("b1");
        let b2 = b.add_binary().expect("b2");
        let f = b.add_binary().expect("f");
        let u = b.add_binary().expect("u");
        let v = b.add_binary().expect("v");
        let card_target = b
            .add_cardinality(
                vec![x, u, v],
                problem::constraint::CardinalitySense::AtMost,
                1,
                origin(120),
            )
            .expect("card_target");
        // 3-term row referencing fixed `f = 0` has `norm_rhs == 0`, so unfolded `clique::run`
        // skips it completely; once folded to `b1 + b2 <= 0`, `clique::run` fixes `b1 = b2 = 0`.
        b.add_linear_domain(
            vec![(b1, 1), (b2, 1), (f, 1)],
            domain::Range::AtMost(0),
            origin(121),
        )
        .expect("b1_b2_zero");
        // Neither row propagates `b1`/`b2` when `x` is probed on unfolded `ws`, yet both
        // `x = 0` and `x = 1` contradict immediately once folded `clique::run` fixes `b1 = 0, b2 = 0`.
        b.add_linear_domain(
            vec![(x, 1), (b1, 1), (b2, 1)],
            domain::Range::AtLeast(1),
            origin(125),
        )
        .expect("rx0");
        b.add_linear_domain(
            vec![(x, 1), (b1, -1), (b2, -1)],
            domain::Range::AtMost(0),
            origin(126),
        )
        .expect("rx1");
        let r_ok = b
            .add_linear_domain(vec![(u, 1), (v, 1)], domain::Range::AtLeast(0), origin(127))
            .expect("r_ok");
        b.objective(vec![(x, 1), (u, 1), (v, 1)]).expect("obj");
        let prob = b.build().expect("prob");

        let mut clk = test_clock();
        let mut ws = crate::working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        let _ = ws.fix_column(
            u32::try_from(f.slot()).expect("f"),
            0,
            record::Fixing::FixedInitially,
            None,
        );
        let big_m = milp_model::policy::IndicatorPresolve::DEFAULT_BIG_M_NUMERIC_LIMIT.get();
        let empty_imp = milp_model::kernel::structure::ImplicationTable::new();

        // Guards: fast paths and unfolded `clique::run` cannot refute `x` or `card_target`.
        assert!(!crate::cover::refute::verify_disjunctive_cover(
            &ws,
            &empty_imp,
            card_target,
            1,
            &mut clk,
        ));
        let mut eng_guard = crate::disjunctive::SparseBranchEngine::new(&ws, &mut clk);
        assert!(
            !(super::branch_refuted(
                &ws,
                &mut eng_guard,
                &empty_imp,
                u32::try_from(x.slot()).expect("x"),
                0,
                &mut clk,
            ) && super::branch_refuted(
                &ws,
                &mut eng_guard,
                &empty_imp,
                u32::try_from(x.slot()).expect("x"),
                1,
                &mut clk,
            ))
        );
        let mut snap_folded_no_clique = super::probes::clone_working(&ws);
        assert!(super::probes::fold_live_rows(
            &mut snap_folded_no_clique,
            &mut clk
        ));
        assert!(!crate::cover::refute::verify_disjunctive_cover(
            &snap_folded_no_clique,
            &empty_imp,
            card_target,
            1,
            &mut clk,
        ));
        let mut eng_folded_no_clique =
            crate::disjunctive::SparseBranchEngine::new(&snap_folded_no_clique, &mut clk);
        assert!(
            !(super::branch_refuted(
                &snap_folded_no_clique,
                &mut eng_folded_no_clique,
                &empty_imp,
                u32::try_from(x.slot()).expect("x"),
                0,
                &mut clk,
            ) && super::branch_refuted(
                &snap_folded_no_clique,
                &mut eng_folded_no_clique,
                &empty_imp,
                u32::try_from(x.slot()).expect("x"),
                1,
                &mut clk,
            ))
        );

        let mut snap_unfolded = super::probes::clone_working(&ws);
        let ca_unfolded = crate::clique::run(
            &mut snap_unfolded,
            milp_core::space::Acceptance::Every,
            None,
            &mut clk,
        )
        .expect("unfolded clique ok");
        assert!(!ca_unfolded.modified);
        assert!(!crate::cover::refute::verify_disjunctive_cover(
            &snap_unfolded,
            &ca_unfolded.implications,
            card_target,
            1,
            &mut clk,
        ));
        let mut eng_unfolded =
            crate::disjunctive::SparseBranchEngine::new(&snap_unfolded, &mut clk);
        assert!(
            !(super::branch_refuted(
                &snap_unfolded,
                &mut eng_unfolded,
                &ca_unfolded.implications,
                u32::try_from(x.slot()).expect("x"),
                0,
                &mut clk,
            ) && super::branch_refuted(
                &snap_unfolded,
                &mut eng_unfolded,
                &ca_unfolded.implications,
                u32::try_from(x.slot()).expect("x"),
                1,
                &mut clk,
            ))
        );

        // Both DisjunctiveCover and ProbeBothInfeasible confirm via folded `clique::run` without mutating `ws`.
        let snap_rows = |w: &crate::working::Working| {
            w.form
                .rows
                .iter()
                .map(|r| (r.terms.clone(), r.lower, r.upper, r.live))
                .collect::<Vec<_>>()
        };
        let ws_before_cols = ws.cols.boxes.clone();
        let ws_before_rows = snap_rows(&ws);
        let cover_w = record::Contradiction::DisjunctiveCover {
            row: card_target,
            budget_k: 1,
            reachable_bound: 0,
        };
        assert!(super::confirm_contradiction(
            &mut ws,
            &prob,
            &cover_w,
            Some(big_m),
            &mut clk
        ));
        assert_eq!(*ws.cols.boxes, *ws_before_cols);
        assert_eq!(snap_rows(&ws), ws_before_rows);

        let cover_wrong = record::Contradiction::DisjunctiveCover {
            row: r_ok,
            budget_k: 1,
            reachable_bound: 0,
        };
        assert!(!super::confirm_contradiction(
            &mut ws,
            &prob,
            &cover_wrong,
            Some(big_m),
            &mut clk
        ));

        let probe_w = record::Contradiction::ProbeBothInfeasible {
            column: x,
            low_witness: None,
            high_witness: None,
        };
        assert!(super::confirm_contradiction(
            &mut ws,
            &prob,
            &probe_w,
            Some(big_m),
            &mut clk
        ));
        assert_eq!(*ws.cols.boxes, *ws_before_cols);
        assert_eq!(snap_rows(&ws), ws_before_rows);
    }

    #[test]
    fn column_confirmation_indicator_then_fold_before_clique_probe() {
        let mut b = problem::builder::Builder::new();
        let f = b.add_binary().expect("f");
        let b1 = b.add_binary().expect("b1");
        let b2 = b.add_binary().expect("b2");
        let b3 = b.add_binary().expect("b3");
        let p = b.add_binary().expect("p");
        let q = b.add_binary().expect("q");
        // Infeasible active payload forces `indicator::run` to fix `f = 0` without folding linear rows.
        b.add_indicator_domain(
            f,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::If,
            vec![(b1, 1)],
            domain::Range::AtLeast(2),
            origin(130),
        )
        .expect("ind_fix_f");
        // Added first so FIFO `dirty_rows` makes `clean::run` fail on `r_unrelated` first
        // (both in the isolated `clean::run` probe and in the fixpoint retry loop).
        let r_unrelated = b
            .add_linear_domain(vec![(p, 1), (q, 1)], domain::Range::AtLeast(2), origin(133))
            .expect("r_unrelated");
        // Both rows have 3 terms and `norm_rhs == 0` referencing `f`, so `clique::run` skips them
        // until `indicator::run` fixes `f = 0` and `fold_live_rows` removes `f`.
        b.add_linear_domain(
            vec![(b1, 1), (b2, 1), (f, 1)],
            domain::Range::AtMost(0),
            origin(131),
        )
        .expect("r_zero");
        b.add_linear_domain(
            vec![(b1, 1), (b3, 1), (f, -1)],
            domain::Range::AtLeast(2),
            origin(132),
        )
        .expect("r_two");
        b.objective(vec![(f, 1), (b1, 1), (b2, 1), (b3, 1)])
            .expect("obj");
        let prob = b.build().expect("prob");

        let mut clk = test_clock();
        let mut ws = crate::working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        let _ = ws.fix_column(
            u32::try_from(p.slot()).expect("p"),
            0,
            record::Fixing::FixedInitially,
            None,
        );
        let _ = ws.fix_column(
            u32::try_from(q.slot()).expect("q"),
            0,
            record::Fixing::FixedInitially,
            None,
        );
        let big_m = milp_model::policy::IndicatorPresolve::DEFAULT_BIG_M_NUMERIC_LIMIT.get();

        // Guards: pre-indicator unfolded and folded `clique::run` cannot confirm,
        // `clean::run` fails on `r_unrelated`, and post-indicator unfolded `clique::run`
        // also leaves `ws` feasible.
        let mut snap_pre_u = super::probes::clone_working(&ws);
        assert!(
            crate::clique::run(
                &mut snap_pre_u,
                milp_core::space::Acceptance::Every,
                None,
                &mut clk,
            )
            .is_ok()
        );
        let mut snap_pre_f = super::probes::clone_working(&ws);
        let _ = super::probes::fold_live_rows(&mut snap_pre_f, &mut clk);
        assert!(
            crate::clique::run(
                &mut snap_pre_f,
                milp_core::space::Acceptance::Every,
                None,
                &mut clk,
            )
            .is_ok()
        );
        let mut snap_clean = super::probes::clone_working(&ws);
        assert!(matches!(
            crate::clean::run(
                &mut snap_clean,
                milp_core::space::Acceptance::Every,
                None,
                &mut clk,
            ),
            Err(record::Contradiction::Row {
                row: record::RowRef::Original(id),
                ..
            }) if id == r_unrelated
        ));
        let mut snap_ind = super::probes::clone_working(&ws);
        assert!(
            crate::indicator::run(
                &mut snap_ind,
                &prob,
                milp_model::policy::IndicatorPresolveMode::SixPhase,
                Some(big_m),
                milp_core::space::Acceptance::Every,
                None,
                &mut clk,
            )
            .is_ok()
        );
        assert_eq!(ws.fixed_value(u32::try_from(f.slot()).expect("f")), None);
        assert_eq!(
            snap_ind.fixed_value(u32::try_from(f.slot()).expect("f")),
            Some(0)
        );
        assert!(
            crate::clique::run(
                &mut snap_ind,
                milp_core::space::Acceptance::Every,
                None,
                &mut clk,
            )
            .is_ok()
        );

        let witness = record::Contradiction::Column {
            column: b1,
            row: None,
        };
        assert!(super::confirm_contradiction(
            &mut ws,
            &prob,
            &witness,
            Some(big_m),
            &mut clk
        ));
        let wrong = record::Contradiction::Column {
            column: b2,
            row: None,
        };
        assert!(!super::confirm_contradiction(
            &mut ws,
            &prob,
            &wrong,
            Some(big_m),
            &mut clk
        ));
    }

    /// Presolve folds the first row far enough to scale the second, whose coefficients share a
    /// divisor its side does not. Replay reaches a column conflict on that same row first, so the
    /// row witness must be confirmed from the row itself.
    #[test]
    fn indivisible_equality_confirms_row_witness_before_an_earlier_row_folds() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_integer(-3, 1).unwrap();
        let x1 = b.add_integer(0, 1).unwrap();
        b.add_continuous(0, 2).unwrap();
        let x3 = b.add_integer(-1, 3).unwrap();
        b.add_linear_domain(vec![(x3, -10), (x0, 1)], domain::Range::Equal(7), origin(0))
            .unwrap();
        let r1 = b
            .add_linear_domain(vec![(x1, 8), (x0, -8)], domain::Range::Equal(1), origin(1))
            .unwrap();
        b.objective(Vec::new()).unwrap();
        let prob = b.build().unwrap();

        let outcome = crate::Presolve::run(
            &prob,
            policy::PresolvePolicy::default(),
            space::Acceptance::Every,
            None,
            None,
            &mut test_clock(),
        )
        .unwrap();
        let record::Outcome::Infeasible {
            contradiction,
            records,
            ..
        } = outcome
        else {
            panic!("indivisible equality must be infeasible");
        };
        assert!(matches!(
            contradiction,
            record::Contradiction::Row { row: record::RowRef::Original(id), .. } if id == r1
        ));
        assert!(
            records
                .iter()
                .any(|r| matches!(r, record::Record::ColumnFixed { column, .. } if *column == x3))
        );
        let report =
            replay::verify_replay(&prob, &records, Some(&contradiction), &mut test_clock())
                .unwrap();
        assert!(report.contradiction_confirmed);
    }

    /// The divisibility argument needs integer columns and an indivisible side: a continuous
    /// column or a divisible side leaves the row satisfiable, so no witness on it is confirmed.
    #[test]
    fn row_witness_is_rejected_when_divisibility_proves_nothing() {
        for (continuous, rhs) in [(true, 1), (false, 8)] {
            let mut b = problem::builder::Builder::new();
            let x = b.add_integer(-3, 3).unwrap();
            let y = if continuous {
                b.add_continuous(-3, 3).unwrap()
            } else {
                b.add_integer(-3, 3).unwrap()
            };
            let row = b
                .add_linear_domain(vec![(x, 8), (y, -8)], domain::Range::Equal(rhs), origin(0))
                .unwrap();
            b.objective(vec![(x, 1)]).unwrap();
            let prob = b.build().unwrap();
            let witness = record::Contradiction::Row {
                row: record::RowRef::Original(row),
                least: 0,
                most: 0,
            };
            assert!(
                matches!(
                    replay::verify_replay(&prob, &[], Some(&witness), &mut test_clock()),
                    Err(replay::ReplayError::UnconfirmedContradiction(_))
                ),
                "continuous={continuous} rhs={rhs}"
            );
        }
    }
}
