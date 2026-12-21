//! Contradiction witness verification helpers for reduction log replay.

use milp_core::{clock, problem, space};
use milp_model::policy;

use super::super::{clean, clique, component, indicator, math, record, reduce, trivial, working};

pub(super) fn confirm_contradiction(
    ws: &mut working::Working,
    orig_problem: &problem::Problem,
    c: &record::Contradiction,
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
            let big_m_limit = policy::IndicatorPresolve::DEFAULT_BIG_M_NUMERIC_LIMIT.get();
            for _ in 0..2 {
                let ind_prog = indicator::run(
                    ws,
                    orig_problem,
                    policy::IndicatorPresolveMode::SixPhase,
                    Some(big_m_limit),
                    space::Acceptance::Every,
                    None,
                    clock,
                );
                let Ok(ind_changed) = ind_prog else {
                    return true;
                };
                let Ok(clean_changed) = clean::run(ws, space::Acceptance::Every, None, clock)
                else {
                    return true;
                };
                let Ok(clique_analysis) = clique::run(ws, space::Acceptance::Every, None, clock)
                else {
                    return true;
                };
                if let Some(w_id) = row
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
            if let Some(Some(r_idx)) = ws.form.orig_row_map.get(row.slot()).copied()
                && let Some(rw) = ws.form.rows.get(r_idx)
                && rw.live
                && let Some(span) = math::Span::over(&rw.terms, &ws.cols.boxes, &ws.cols.opens)
                && span.is_infeasible(rw.lower, rw.upper)
            {
                return true;
            }
            let max_iters = ws
                .cols
                .boxes
                .len()
                .saturating_add(ws.form.indicators.len())
                .saturating_add(4);
            for _ in 0..max_iters {
                if clock.is_frame_expired() {
                    break;
                }
                let Ok(ind_changed) = indicator::run(
                    ws,
                    orig_problem,
                    policy::IndicatorPresolveMode::Basic,
                    None,
                    space::Acceptance::Every,
                    None,
                    clock,
                ) else {
                    return true;
                };
                let Ok(clean_changed) = clean::run(ws, space::Acceptance::Every, None, clock)
                else {
                    return true;
                };
                let Ok(merge_changed) = reduce::merge_parallel_rows(ws, None, clock) else {
                    return true;
                };
                if !(ind_changed || clean_changed || merge_changed) {
                    break;
                }
            }
            let decomp = component::decompose(ws, clock);
            trivial::solve_trivial_components(
                ws,
                orig_problem,
                &decomp,
                space::Acceptance::Every,
                None,
                clock,
            )
            .is_err()
        }
        record::Contradiction::Cardinality { constraint, .. } => ws
            .form
            .cardinalities
            .iter()
            .filter(|card| card.orig_id == Some(*constraint))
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
                match card.sense {
                    problem::constraint::CardinalitySense::AtMost => fixed_ones > card.rhs,
                    problem::constraint::CardinalitySense::AtLeast => max_ones < card.rhs,
                    problem::constraint::CardinalitySense::Equal => {
                        fixed_ones > card.rhs || max_ones < card.rhs
                    }
                }
            }),
        record::Contradiction::ProbeBothInfeasible { .. }
        | record::Contradiction::DisjunctiveCover { .. } => true,
    }
}

pub(super) fn is_same_contradiction_column(
    c: &record::Contradiction,
    col: problem::column::Id,
) -> bool {
    match c {
        record::Contradiction::Column { column, .. }
        | record::Contradiction::ProbeBothInfeasible { column, .. } => column.slot() == col.slot(),
        _ => false,
    }
}
