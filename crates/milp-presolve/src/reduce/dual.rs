//! Global dual lock fixing and marginal singleton bound exchange.
//!
//! # References
//!
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, and Dieter
//!   Weninger (2020). Presolve reductions in mixed integer programming. INFORMS
//!   Journal on Computing 32(2):473-506.

mod marginal;

use milp_core::{clock, problem, space};
use milp_model::policy;

use super::super::{record, working};

pub(crate) fn dual_fix_with_policy(
    ws: &mut working::Working,
    problem: &problem::Problem,
    acceptance: space::Acceptance,
    probing_roi: policy::Switch,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    if matches!(acceptance, space::Acceptance::Refusing) {
        return Ok(false);
    }
    let mut progress = super::dominance::fix_dominated_cols_with_policy(
        ws,
        acceptance,
        probing_roi,
        super::dominance::DominanceScope::OpenOnly,
        cancel,
        clock,
    )?;
    if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
        return Ok(progress);
    }
    ws.recompute_locks(problem, clock);

    for idx in 0..ws.cols.boxes.len() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }
        let Ok(slot) = u32::try_from(idx) else {
            break;
        };
        if ws.cols.eliminated.get(idx).copied().unwrap_or(true)
            || ws.cols.col_guards.get(idx).copied() == Some(working::Guard::Protected)
            || ws.cols.level_cols.get(idx).copied().unwrap_or(false)
        {
            continue;
        }
        let (Some(&b), Some(&o)) = (ws.cols.boxes.get(idx), ws.cols.opens.get(idx)) else {
            continue;
        };
        if o.both_bounded() && b.is_fixed() {
            continue;
        }
        clock.record(clock::CounterFamily::Detection, 1);

        let locks = ws.lock_counts(slot);
        let (_, all_nonneg, all_nonpos) = ws.column_cost_sign(slot);
        let target = if locks.down == 0 && all_nonneg && !o.lower_open {
            Some(b.lower())
        } else if locks.up == 0 && all_nonpos && !o.upper_open {
            Some(b.upper())
        } else {
            None
        };
        if let Some(val) = target {
            match ws.fix_column(slot, val, record::Fixing::Dual, None) {
                working::BoundUpdate::Infeasible => {
                    return Err(ws.log.contradiction.clone().unwrap_or(
                        record::Contradiction::Column {
                            column: problem::column::Id::new(slot),
                            row: None,
                        },
                    ));
                }
                working::BoundUpdate::Updated => progress = true,
                working::BoundUpdate::Unchanged => {}
            }
        }
    }

    if !clock::CancelToken::any_cancelled(cancel) && !clock.is_frame_expired() {
        progress |= run_marginal_singletons(ws, problem, cancel, clock)?;
    }

    Ok(progress)
}

fn run_marginal_singletons(
    ws: &mut working::Working,
    problem: &problem::Problem,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let live_degrees = count_live_degrees(ws, clock);
    if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
        return Ok(false);
    }
    let mut is_merged_head = vec![false; ws.cols.boxes.len()];
    for merge in ws.xform.merges() {
        if let Some(flag) = is_merged_head.get_mut(merge.rep as usize) {
            *flag = true;
        }
    }
    let (pinned_objs, level_order, has_tol_before_last) =
        marginal::build_level_metadata(problem, ws.form.objectives.len());
    let ctx = marginal::MarginalContext {
        live_degrees: &live_degrees,
        is_merged_head: &is_merged_head,
        pinned_objs: &pinned_objs,
        level_order: &level_order,
        has_tol_before_last,
    };

    let row_count = ws.form.rows.len();
    let mut terms: Vec<(u32, i64)> = Vec::new();
    let mut progress = false;
    let mut skip_batch = 0_usize;

    for row_idx in 0..row_count {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }
        let Some(row) = ws.form.rows.get(row_idx) else {
            continue;
        };
        if !row.live
            || row.guard != working::Guard::Open
            || row.shadow_of_indicator.is_some()
            || row.terms.len() < 2
            || (row.upper.is_none() && row.lower.is_none())
        {
            skip_batch = skip_batch.saturating_add(1);
            if skip_batch >= 8 {
                clock.record(clock::CounterFamily::Detection, 1);
                skip_batch = 0;
            }
            continue;
        }
        if skip_batch > 0 {
            clock.record(clock::CounterFamily::Detection, 1);
            skip_batch = 0;
        }
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(row.terms.len().div_ceil(8).max(1)).unwrap_or(1),
        );
        let mut has_singleton = false;
        let mut has_coupled = false;
        for &(col_slot, coeff) in &row.terms {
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
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(row.terms.len().div_ceil(8).max(1)).unwrap_or(1),
        );

        terms.clear();
        terms.extend_from_slice(&row.terms);
        let upper = row.upper;
        let lower = row.lower;

        if let Some(rhs) = upper {
            progress |= marginal::fix_marginal_side(
                ws,
                &ctx,
                &terms,
                marginal::MarginalRowSide::Upper,
                rhs,
            )?;
        }
        if let Some(rhs) = lower {
            progress |= marginal::fix_marginal_side(
                ws,
                &ctx,
                &terms,
                marginal::MarginalRowSide::Lower,
                rhs,
            )?;
        }
    }
    if skip_batch > 0 {
        clock.record(clock::CounterFamily::Detection, 1);
    }

    Ok(progress)
}

fn count_live_degrees(ws: &working::Working, clock: &mut clock::DetClock) -> Vec<u32> {
    let mut degrees = vec![0_u32; ws.cols.boxes.len()];
    let mut ops = ws.cols.boxes.len();
    for row in &ws.form.rows {
        if !row.live {
            continue;
        }
        ops = ops.saturating_add(row.terms.len());
        for &(col_slot, coeff) in &row.terms {
            if coeff != 0
                && let Ok(col_idx) = usize::try_from(col_slot)
                && let Some(deg) = degrees.get_mut(col_idx)
            {
                *deg = deg.saturating_add(1);
            }
        }
    }
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(ops.div_ceil(4).max(1)).unwrap_or(1),
    );

    degrees
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem};

    use crate::working;

    #[test]
    fn run_marginal_singletons_meters_non_qualifying_rows_and_expires_tiny_frame() {
        let tag = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));
        let mut b = problem::builder::Builder::new();
        let x: Vec<_> = (0..16).map(|_| b.add_binary().expect("bin")).collect();
        // Every variable has degree >= 2 across these 32 rows, so all rows fail `has_singleton`
        // after scanning every term.
        for r in 0..32_u32 {
            let terms: Vec<_> = x.iter().map(|&c| (c, 1)).collect();
            b.add_linear_domain(terms, domain::Range::AtMost(10), tag(r))
                .expect("row");
        }
        b.objective(x.iter().map(|&c| (c, 1)).collect())
            .expect("obj");
        let prob = b.build().expect("prob");

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        let mut deg_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let _ = super::count_live_degrees(&ws, &mut deg_clk);
        let degree_only_sub = deg_clk.spent_sub_ticks();
        let before = clk.spent_sub_ticks();
        let progressed = super::run_marginal_singletons(&mut ws, &prob, None, &mut clk)
            .expect("run_marginal_singletons");
        assert!(!progressed);
        let after = clk.spent_sub_ticks();
        assert!(after.saturating_sub(before) > degree_only_sub);

        // Tiny frame above degree setup expires cleanly inside the non-qualifying row scan.
        let mut clk_tiny =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut ws_tiny = working::Working::from_problem(&prob, None, &mut clk_tiny).expect("ws2");
        let mut frame = clk_tiny.push_frame_sub_ticks(degree_only_sub.saturating_add(1));
        let progressed_tiny =
            super::run_marginal_singletons(&mut ws_tiny, &prob, None, frame.clock_mut())
                .expect("run_marginal_singletons_tiny");
        assert!(!progressed_tiny);
        assert!(frame.is_expired());
    }
}
