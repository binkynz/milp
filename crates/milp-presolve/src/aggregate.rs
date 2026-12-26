//! Equality pivot aggregation, doubleton box projection, and policy bounds.
//!
//! Provides `PassGate`-gated multi-round net-fill equality substitution
//! (`substitute_equalities_with_policy`) bounded by pivot dynamism, cumulative
//! net-fill limits, objective divisibility, cached row summaries, and
//! [`clock::DetClock`], alongside exact doubleton box projection.
//!
//! # References
//!
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, and Dieter
//!   Weninger (2020). Presolve reductions in mixed integer programming. INFORMS
//!   Journal on Computing 32(2):473-506.
//! - Harry M. Markowitz (1957). The elimination form of the inverse and its
//!   application to linear programming. Management Science 3(3):255-269.

mod doubleton;
mod pivot;

use milp_core::{clock, problem, space};
use milp_model::policy;

use super::{record, reduce, working};

struct RoundSweepCtx<'a> {
    max_cum_fill: i128,
    cum_net_fill: i128,
    max_dynamism: policy::PositiveU64,
    degrees: &'a mut reduce::subst::LiveDegreeMemo,
    row_spans: &'a mut reduce::spans::SpanCache,
    prefix_gcd: &'a mut Vec<u128>,
    suffix_gcd: &'a mut Vec<u128>,
}

enum RoundPivotChoice {
    Implied(working::Formula, i128),
    SingletonBound(working::Formula),
    Doubleton(working::Formula),
}

/// Runs deterministic `PassGate`-gated multi-round net-fill equality substitution with dynamism and fill policy bounds.
pub fn substitute_equalities_with_policy(
    ws: &mut working::Working,
    acceptance: space::Acceptance,
    fill_per_mille: policy::PerMille,
    max_dynamism: policy::PositiveU64,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    if matches!(acceptance, space::Acceptance::Refusing) {
        return Ok(false);
    }
    let mut row_edits = reduce::subst::edit::RowEdits::in_place(ws.form.rows.len());
    let swept = sweep_equalities(
        ws,
        fill_per_mille,
        max_dynamism,
        &mut row_edits,
        cancel,
        clock,
    );
    row_edits.compact(ws, clock);
    let mut progress = swept?;

    if !clock::CancelToken::any_cancelled(cancel) && !clock.is_frame_expired() {
        progress |=
            reduce::subst::fold::fold_continuous_inequalities(ws, acceptance, cancel, clock)?;
    }

    Ok(progress)
}

/// Equality row whose pivot column is being substituted out.
#[derive(Clone, Copy)]
struct PivotRowRef {
    index: usize,
    orig_id: Option<problem::constraint::Id>,
    rhs: i128,
}

/// What applying one pivot choice changed.
struct PivotApplication {
    substituted: bool,
    /// A doubleton projection tightened the surviving column.
    projected_bound: bool,
}

/// Applies the substitution selected for `row`, updating cumulative fill and cached row spans.
fn apply_pivot_choice(
    ws: &mut working::Working,
    row: PivotRowRef,
    choice: RoundPivotChoice,
    ctx: &mut RoundSweepCtx<'_>,
    terms_buf: &mut Vec<(u32, i64)>,
    row_edits: &mut reduce::subst::edit::RowEdits,
    clock: &mut clock::DetClock,
) -> Result<PivotApplication, record::Contradiction> {
    let (r_idx, orig_id) = (row.index, row.orig_id);
    let mut projected_bound = false;
    let substituted = match choice {
        RoundPivotChoice::Implied(formula, net_fill) => {
            let ok = reduce::subst::apply::apply_formula_substitution_tracking(
                ws,
                r_idx,
                orig_id,
                formula,
                reduce::subst::SubstitutionRecordKind::Equality,
                row_edits,
                clock,
            )?;
            if ok {
                ctx.cum_net_fill = ctx.cum_net_fill.saturating_add(net_fill);
            }
            ok
        }
        RoundPivotChoice::SingletonBound(formula) => {
            terms_buf.clear();
            if let Some(row_now) = ws.form.rows.get(r_idx) {
                terms_buf.extend_from_slice(&row_now.terms);
            }
            let ok = reduce::subst::apply_singleton_bound_substitution(
                ws, r_idx, orig_id, terms_buf, row.rhs, formula, clock,
            )?;
            if ok {
                row_edits.log_changed(r_idx);
            }
            ok
        }
        RoundPivotChoice::Doubleton(formula) => {
            let outcome = doubleton::apply_doubleton_substitution(
                ws, r_idx, orig_id, &formula, row_edits, clock,
            )?;
            if matches!(
                outcome.bound_projection,
                doubleton::BoundProjectionStatus::Updated
            ) {
                projected_bound = true;
                if let Some(inc) = ws.inc.row_inc.get(outcome.q_slot as usize) {
                    for &row in inc {
                        ctx.row_spans.forget(row);
                    }
                }
            }
            matches!(outcome.substitution, doubleton::SubstitutionStatus::Applied)
        }
    };
    Ok(PivotApplication {
        substituted,
        projected_bound,
    })
}
/// Substitutes along each equality row once, leaving holes in `row_edits` to compact.
fn sweep_equalities(
    ws: &mut working::Working,
    fill_per_mille: policy::PerMille,
    max_dynamism: policy::PositiveU64,
    row_edits: &mut reduce::subst::edit::RowEdits,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let initial_nnz = i128::try_from(ws.total_live_nnz()).unwrap_or(i128::MAX);
    let max_cum_fill = initial_nnz.saturating_mul(i128::from(fill_per_mille.get())) / 1_000;
    let mut progress = false;
    let mut degrees = reduce::subst::LiveDegreeMemo::new();
    let mut row_spans = reduce::spans::SpanCache::new(ws.form.rows.len());
    let mut prefix_gcd = Vec::new();
    let mut suffix_gcd = Vec::new();
    let mut terms_buf = Vec::new();
    let mut ctx = RoundSweepCtx {
        max_cum_fill,
        cum_net_fill: 0,
        max_dynamism,
        degrees: &mut degrees,
        row_spans: &mut row_spans,
        prefix_gcd: &mut prefix_gcd,
        suffix_gcd: &mut suffix_gcd,
    };
    let mut skip_batch = 0_usize;

    for r_idx in 0..ws.form.rows.len() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }
        row_edits.compact_row(ws, r_idx, clock);
        let Some(row_ref) = ws.form.rows.get(r_idx) else {
            continue;
        };
        let is_eq = row_ref.live
            && row_ref.guard != working::Guard::Protected
            && row_ref.shadow_of_indicator.is_none()
            && row_ref.terms.len() >= 2
            && matches!((row_ref.lower, row_ref.upper), (Some(lo), Some(hi)) if lo == hi);
        if !is_eq {
            skip_batch = skip_batch.saturating_add(1);
            if skip_batch >= 8 {
                clock.record(clock::CounterFamily::Scan, 1);
                skip_batch = 0;
            }
            continue;
        }
        if skip_batch > 0 {
            clock.record(clock::CounterFamily::Scan, 1);
            skip_batch = 0;
        }
        let Some(rhs) = row_ref.lower else {
            continue;
        };
        let orig_id = row_ref.orig_id;
        clock.record_scan(row_ref.terms.len());

        let Some(choice) = pivot::select_pivot_candidate_with_policy(
            ws,
            (r_idx, rhs),
            &row_ref.terms,
            &mut ctx,
            row_edits,
            cancel,
            clock,
        ) else {
            continue;
        };
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }

        row_edits.rewrites.clear();
        let row = PivotRowRef {
            index: r_idx,
            orig_id,
            rhs,
        };
        let applied =
            apply_pivot_choice(ws, row, choice, &mut ctx, &mut terms_buf, row_edits, clock)?;
        progress |= applied.projected_bound;
        let applied = applied.substituted;
        if applied {
            progress = true;
            if let Some(working::Transform::Substitute(f)) = ws.xform.transforms.last() {
                ctx.degrees.invalidate_formula(f);
            } else {
                ctx.degrees.invalidate();
            }
            ctx.row_spans.follow(ws, &row_edits.rewrites);
        }
    }
    if skip_batch > 0 {
        clock.record(clock::CounterFamily::Scan, 1);
    }

    Ok(progress)
}

pub(super) fn pivot_net_fill(row_len: usize, deg: usize) -> i128 {
    let added = i128::try_from(
        row_len
            .saturating_sub(1)
            .saturating_mul(deg.saturating_sub(1)),
    )
    .unwrap_or(i128::MAX);
    let removed =
        i128::try_from(row_len.saturating_add(deg.saturating_sub(1))).unwrap_or(i128::MAX);
    added.saturating_sub(removed)
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem, space};
    use milp_model::policy;

    use crate::{record, replay, working};

    fn test_clock() -> clock::DetClock {
        clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform())
    }

    fn origin(tag: u32) -> problem::constraint::Origin {
        problem::constraint::Origin::Model(problem::constraint::Tag::new(tag))
    }

    #[test]
    fn doubleton_open_upper_out_of_range_projection_is_feasible_and_preserves_bounds() {
        let mut b = problem::builder::Builder::new();
        let x_p = b.add_integer(0, domain::BOUND_LIMIT).expect("x_p");
        let x_q = b
            .add_column(
                problem::column::Column::sided(
                    problem::column::Side::Finite(0),
                    problem::column::Side::Free,
                    problem::column::Integrality::Integer,
                )
                .expect("x_q col"),
            )
            .expect("x_q");
        let aux = b.add_integer(0, 10).expect("aux");
        // Doubleton x_p - x_q = -10, plus a second row on x_p so `SingletonBound` does not preempt
        // doubleton projection when `x_q` is blocked from acting as the pivot.
        b.add_linear_domain(
            vec![(x_p, 1), (x_q, -1)],
            domain::Range::Equal(-10),
            origin(1),
        )
        .expect("eq");
        b.add_linear_domain(
            vec![(x_p, 1), (aux, 1)],
            domain::Range::AtLeast(0),
            origin(2),
        )
        .expect("extra_p");
        b.objective(vec![(x_q, 1), (aux, 1)]).expect("obj");
        let prob = b.build().expect("prob");

        let mut clk = test_clock();
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        // Block `x_q` as pivot so `select_pivot_candidate_with_policy` evaluates `x_p` via doubleton.
        if let Some(g) = ws.cols.col_guards.get_mut(x_q.slot()) {
            *g = working::Guard::Protected;
        }

        let formula = working::Formula {
            column: u32::try_from(x_p.slot()).expect("p slot"),
            denom: 1,
            rhs: -10,
            terms: vec![(u32::try_from(x_q.slot()).expect("q slot"), 1)],
        };
        assert_eq!(
            super::doubleton::doubleton_box_projection(&ws, &formula),
            None
        );

        // `tighten_bound` must not falsely declare open-sided columns infeasible past `BOUND_LIMIT`.
        let q_slot = u32::try_from(x_q.slot()).expect("q slot");
        assert_eq!(
            ws.tighten_bound(
                q_slot,
                domain::Side::Upper,
                domain::BOUND_LIMIT + 10,
                record::Fixing::Activity,
                None,
            ),
            working::BoundUpdate::Unchanged
        );
        assert_eq!(
            ws.tighten_bound(
                q_slot,
                domain::Side::Lower,
                domain::BOUND_LIMIT + 10,
                record::Fixing::Activity,
                None,
            ),
            working::BoundUpdate::Unchanged
        );
        assert!(ws.log.contradiction.is_none());

        let progressed = super::substitute_equalities_with_policy(
            &mut ws,
            space::Acceptance::Every,
            policy::PerMille::const_clamped(500),
            policy::PositiveU64::const_new(1_000_000),
            None,
            &mut clk,
        )
        .expect("feasible open-upper doubleton must not fail as infeasible");
        assert!(!progressed);
        assert!(ws.log.contradiction.is_none());
    }

    #[test]
    fn doubleton_open_lower_out_of_range_projection_is_feasible() {
        let mut b = problem::builder::Builder::new();
        let x_p = b.add_integer(-domain::BOUND_LIMIT, 0).expect("x_p");
        let x_q = b
            .add_column(
                problem::column::Column::sided(
                    problem::column::Side::Free,
                    problem::column::Side::Finite(0),
                    problem::column::Integrality::Integer,
                )
                .expect("x_q col"),
            )
            .expect("x_q");
        let aux = b.add_integer(0, 10).expect("aux");
        b.add_linear_domain(
            vec![(x_p, 1), (x_q, -1)],
            domain::Range::Equal(10),
            origin(10),
        )
        .expect("eq");
        b.add_linear_domain(
            vec![(x_p, 1), (aux, 1)],
            domain::Range::AtMost(10),
            origin(11),
        )
        .expect("extra_p");
        b.objective(vec![(x_q, -1), (aux, 1)]).expect("obj");
        let prob = b.build().expect("prob");

        let mut clk = test_clock();
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        if let Some(g) = ws.cols.col_guards.get_mut(x_q.slot()) {
            *g = working::Guard::Protected;
        }
        let progressed = super::substitute_equalities_with_policy(
            &mut ws,
            space::Acceptance::Every,
            policy::PerMille::const_clamped(500),
            policy::PositiveU64::const_new(1_000_000),
            None,
            &mut clk,
        )
        .expect("feasible open-lower doubleton must not fail as infeasible");
        assert!(!progressed);
        assert!(ws.log.contradiction.is_none());
    }

    #[test]
    fn doubleton_closed_slackening_out_of_range_drops_side_and_substitutes() {
        let mut b = problem::builder::Builder::new();
        let x_p = b.add_integer(0, domain::BOUND_LIMIT).expect("x_p");
        let x_q = b.add_integer(0, 100).expect("x_q");
        let aux = b.add_integer(0, 10).expect("aux");
        b.add_linear_domain(
            vec![(x_p, 1), (x_q, -1)],
            domain::Range::Equal(-10),
            origin(20),
        )
        .expect("eq");
        b.add_linear_domain(
            vec![(x_p, 1), (aux, 1)],
            domain::Range::AtLeast(0),
            origin(21),
        )
        .expect("extra_p");
        // High degree on `x_q` prevents `x_q` from being implied-free / lowest-degree pivot.
        let mut obj = vec![(x_q, 1), (aux, 1)];
        for r in 0..20_u32 {
            let s = b.add_integer(0, 5).expect("s");
            b.add_linear_domain(
                vec![(x_q, 1), (s, 1)],
                domain::Range::AtLeast(0),
                origin(30 + r),
            )
            .expect("extra_q");
            obj.push((s, 1));
        }
        b.objective(obj).expect("obj");
        let prob = b.build().expect("prob");

        let mut clk = test_clock();
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        let formula = working::Formula {
            column: u32::try_from(x_p.slot()).expect("p slot"),
            denom: 1,
            rhs: -10,
            terms: vec![(u32::try_from(x_q.slot()).expect("q slot"), 1)],
        };
        assert_eq!(
            super::doubleton::doubleton_box_projection(&ws, &formula),
            Some(super::doubleton::DoubletonProjection::Projected {
                q_slot: u32::try_from(x_q.slot()).expect("q slot"),
                q_lo: Some(10),
                q_hi: None,
            })
        );

        let progressed = super::substitute_equalities_with_policy(
            &mut ws,
            space::Acceptance::Every,
            policy::PerMille::const_clamped(500),
            policy::PositiveU64::const_new(1_000_000),
            None,
            &mut clk,
        )
        .expect("slackening closed-upper doubleton must succeed");
        assert!(progressed);
        assert!(ws.cols.eliminated.get(x_p.slot()).copied().unwrap_or(false));
        assert_eq!(
            ws.cols
                .boxes
                .get(x_q.slot())
                .map(|bx| (bx.lower(), bx.upper())),
            Some((10, 100))
        );

        let mut rclk = test_clock();
        replay::verify_replay(&prob, &ws.log.records, None, &mut rclk).expect("replay");
    }

    #[test]
    fn doubleton_out_of_range_opposing_closed_bound_reports_contradiction() {
        let mut b = problem::builder::Builder::new();
        let x_p = b
            .add_integer(-domain::BOUND_LIMIT, domain::BOUND_LIMIT)
            .expect("x_p");
        let x_q = b.add_integer(0, 5).expect("x_q");
        let aux = b.add_integer(0, 10).expect("aux");
        let r0 = b
            .add_linear_domain(
                vec![(x_p, 1), (x_q, -1)],
                domain::Range::Equal(-domain::BOUND_LIMIT),
                origin(40),
            )
            .expect("eq");
        b.add_linear_domain(
            vec![(x_p, 1), (aux, 1)],
            domain::Range::AtLeast(0),
            origin(41),
        )
        .expect("extra_p");
        b.objective(vec![(x_q, 1), (aux, 1)]).expect("obj");
        let prob = b.build().expect("prob");

        let mut clk = test_clock();
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        // Narrow `x_p >= 10` (e.g. from an earlier presolve pass) so the projected lower bound
        // on `x_q` becomes `BOUND_LIMIT + 10`, exceeding both `BOUND_LIMIT` and `b_q.upper() = 5`.
        assert_eq!(
            ws.tighten_bound(
                u32::try_from(x_p.slot()).expect("p slot"),
                domain::Side::Lower,
                10,
                record::Fixing::SingletonRow,
                Some(r0),
            ),
            working::BoundUpdate::Updated
        );
        let formula = working::Formula {
            column: u32::try_from(x_p.slot()).expect("p slot"),
            denom: 1,
            rhs: -i128::from(domain::BOUND_LIMIT),
            terms: vec![(u32::try_from(x_q.slot()).expect("q slot"), 1)],
        };
        assert_eq!(
            super::doubleton::doubleton_box_projection(&ws, &formula),
            Some(super::doubleton::DoubletonProjection::Infeasible {
                q_slot: u32::try_from(x_q.slot()).expect("q slot"),
            })
        );

        let res = super::substitute_equalities_with_policy(
            &mut ws,
            space::Acceptance::Every,
            policy::PerMille::const_clamped(500),
            policy::PositiveU64::const_new(1_000_000),
            None,
            &mut clk,
        );
        let contradiction = res.expect_err("doubleton projection must report contradiction");
        assert!(!ws.cols.eliminated.get(x_p.slot()).copied().unwrap_or(true));

        let mut rclk = test_clock();
        let rep = replay::verify_replay(&prob, &ws.log.records, Some(&contradiction), &mut rclk)
            .expect("replay");
        assert!(rep.contradiction_confirmed);
    }

    #[test]
    fn substitute_equalities_meters_skipped_rows_and_expires_tiny_frame() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        for i in 0..80_u32 {
            // Inequalities are skipped by equality substitution yet must charge `DetClock`.
            b.add_linear_domain(vec![(x0, 1), (x1, 1)], domain::Range::AtMost(2), origin(i))
                .expect("ineq");
        }
        b.objective(vec![(x0, 1), (x1, 1)]).expect("obj");
        let prob = b.build().expect("prob");

        let mut clk = test_clock();
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        let before = clk.spent_sub_ticks();
        let progressed = super::substitute_equalities_with_policy(
            &mut ws,
            space::Acceptance::Every,
            policy::PerMille::const_clamped(500),
            policy::PositiveU64::const_new(1_000_000),
            None,
            &mut clk,
        )
        .expect("aggregate");
        assert!(!progressed);
        assert!(clk.spent_sub_ticks() > before);

        let mut clk_tiny = test_clock();
        let mut ws_tiny = working::Working::from_problem(&prob, None, &mut clk_tiny).expect("ws2");
        let mut frame = clk_tiny.push_frame_sub_ticks(1);
        let progressed_tiny = super::substitute_equalities_with_policy(
            &mut ws_tiny,
            space::Acceptance::Every,
            policy::PerMille::const_clamped(500),
            policy::PositiveU64::const_new(1_000_000),
            None,
            frame.clock_mut(),
        )
        .expect("aggregate_tiny");
        assert!(!progressed_tiny);
        assert!(frame.is_expired());
    }

    #[test]
    fn live_degree_memo_targeted_eviction_matches_full_recompute() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_integer(0, 10).expect("x0");
        let x1 = b.add_integer(0, 10).expect("x1");
        let x2 = b.add_integer(0, 10).expect("x2");
        let x3 = b.add_integer(0, 10).expect("x3");
        let x4 = b.add_integer(0, 10).expect("x4");
        let x5 = b.add_integer(0, 10).expect("x5");
        let y0 = b.add_continuous(0, 10).expect("y0");
        let y1 = b.add_continuous(0, 10).expect("y1");
        // Pivot row 0 touches x0, x1 with cancellation against row 1 (x0 + x1 + x2 <= 10).
        b.add_linear_domain(vec![(x0, 1), (x1, 1)], domain::Range::Equal(4), origin(1))
            .expect("r0");
        b.add_linear_domain(
            vec![(x0, 1), (x1, 1), (x2, 1)],
            domain::Range::AtMost(10),
            origin(2),
        )
        .expect("r1");
        // Row 2 mixes x0 with x3 (fill-in of x1 into row 2).
        b.add_linear_domain(vec![(x0, 2), (x3, 1)], domain::Range::AtMost(12), origin(3))
            .expect("r2");
        // Disjoint rows touching x4, x5, y0, y1 whose cached degrees must remain exact.
        b.add_linear_domain(vec![(x4, 1), (x5, 1)], domain::Range::AtMost(8), origin(4))
            .expect("r3");
        // Continuous scaled pivot row touching y0, y1.
        b.add_linear_domain(vec![(y0, 2), (y1, -1)], domain::Range::Equal(1), origin(5))
            .expect("r4");
        b.add_linear_domain(vec![(y0, 3), (x4, 1)], domain::Range::AtMost(20), origin(6))
            .expect("r5");
        b.objective(vec![
            (x0, 1),
            (x1, 1),
            (x2, 1),
            (x3, 1),
            (x4, 1),
            (x5, 1),
            (y0, 2),
            (y1, 1),
        ])
        .expect("obj");
        let prob = b.build().expect("prob");

        let mut clk = test_clock();
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        let mut memo = crate::reduce::subst::LiveDegreeMemo::new();
        let no_edits = crate::reduce::subst::edit::RowEdits::rebuilding();
        let n = ws.cols.boxes.len();
        for idx in 0..n {
            let slot = u32::try_from(idx).expect("slot");
            assert_eq!(
                memo.degree_with_edits(&ws, &no_edits, idx, slot),
                crate::reduce::subst::live_degree(&ws, idx, slot)
            );
        }

        // Apply equality substitution on r0 (with cancellation in r1 and fill-in in r2).
        let r0_id = ws.form.rows.first().expect("r0").orig_id;
        let f0 = working::Formula {
            column: u32::try_from(x0.slot()).expect("x0"),
            denom: 1,
            rhs: 4,
            terms: vec![(u32::try_from(x1.slot()).expect("x1"), -1)],
        };
        let mut row_edits = crate::reduce::subst::edit::RowEdits::rebuilding();
        assert!(
            crate::reduce::subst::apply::apply_formula_substitution_tracking(
                &mut ws,
                0,
                r0_id,
                f0.clone(),
                crate::reduce::subst::SubstitutionRecordKind::Equality,
                &mut row_edits,
                &mut clk,
            )
            .expect("subst r0")
        );
        memo.invalidate_formula(&f0);
        for idx in 0..n {
            let slot = u32::try_from(idx).expect("slot");
            assert_eq!(
                memo.degree_with_edits(&ws, &no_edits, idx, slot),
                crate::reduce::subst::live_degree(&ws, idx, slot),
                "parity mismatch after r0 subst for col {idx}"
            );
        }

        // Apply scaled continuous substitution on r4.
        let r4_id = ws.form.rows.get(4).expect("r4").orig_id;
        let f4 = working::Formula {
            column: u32::try_from(y0.slot()).expect("y0"),
            denom: 2,
            rhs: 1,
            terms: vec![(u32::try_from(y1.slot()).expect("y1"), 1)],
        };
        assert!(
            crate::reduce::subst::apply::apply_formula_substitution_tracking(
                &mut ws,
                4,
                r4_id,
                f4.clone(),
                crate::reduce::subst::SubstitutionRecordKind::Equality,
                &mut row_edits,
                &mut clk,
            )
            .expect("subst r4")
        );
        memo.invalidate_formula(&f4);
        for idx in 0..n {
            let slot = u32::try_from(idx).expect("slot");
            assert_eq!(
                memo.degree_with_edits(&ws, &no_edits, idx, slot),
                crate::reduce::subst::live_degree(&ws, idx, slot),
                "parity mismatch after r4 subst for col {idx}"
            );
        }
    }

    #[test]
    fn substitute_equalities_skips_fixed_column_for_bound_substituted() {
        // Fixed zero-cost degree-1 column `x` in `x + 2*y == 6` must not be selected as a
        // `BoundSubstituted` pivot; `y` is integer with `denom == 2` so it is ineligible too.
        let mut b_fixed = problem::builder::Builder::new();
        let x_f = b_fixed.add_integer(2, 2).expect("x_f");
        let y_f = b_fixed.add_integer(0, 10).expect("y_f");
        b_fixed
            .add_linear_domain(vec![(x_f, 1), (y_f, 2)], domain::Range::Equal(6), origin(1))
            .expect("eq_f");
        b_fixed.objective(vec![(y_f, 1)]).expect("obj_f");
        let prob_fixed = b_fixed.build().expect("prob_fixed");

        let mut clk_f = test_clock();
        let mut ws_f = working::Working::from_problem(&prob_fixed, None, &mut clk_f).expect("ws_f");
        let progressed_f = super::substitute_equalities_with_policy(
            &mut ws_f,
            space::Acceptance::Every,
            policy::PerMille::const_clamped(500),
            policy::PositiveU64::const_new(1_000_000),
            None,
            &mut clk_f,
        )
        .expect("fixed aggregate");
        assert!(!progressed_f);
        assert!(
            !ws_f
                .cols
                .eliminated
                .get(x_f.slot())
                .copied()
                .unwrap_or(true),
            "fixed column must not be eliminated by equality substitution"
        );
        assert!(
            !ws_f
                .log
                .records
                .iter()
                .any(|rec| matches!(rec, record::Record::BoundSubstituted { .. })),
            "fixed column must not emit BoundSubstituted"
        );

        // Non-vacuity control: identical row with unfixed `x in [2, 3]` emits `BoundSubstituted`.
        let mut b_free = problem::builder::Builder::new();
        let x_u = b_free.add_integer(2, 3).expect("x_u");
        let y_u = b_free.add_integer(0, 10).expect("y_u");
        let r_u = b_free
            .add_linear_domain(vec![(x_u, 1), (y_u, 2)], domain::Range::Equal(6), origin(2))
            .expect("eq_u");
        b_free.objective(vec![(y_u, 1)]).expect("obj_u");
        let prob_free = b_free.build().expect("prob_free");

        let mut clk_u = test_clock();
        let mut ws_u = working::Working::from_problem(&prob_free, None, &mut clk_u).expect("ws_u");
        let progressed_u = super::substitute_equalities_with_policy(
            &mut ws_u,
            space::Acceptance::Every,
            policy::PerMille::const_clamped(500),
            policy::PositiveU64::const_new(1_000_000),
            None,
            &mut clk_u,
        )
        .expect("unfixed aggregate");
        assert!(progressed_u);
        assert!(
            ws_u.cols
                .eliminated
                .get(x_u.slot())
                .copied()
                .unwrap_or(false)
        );
        assert!(ws_u.log.records.iter().any(|rec| matches!(
            rec,
            record::Record::BoundSubstituted { column, row } if *column == x_u && *row == r_u
        )));
    }
}
