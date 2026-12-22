//! Linear matrix & column reductions: coefficient tightening, parallel rows/cols,
//! implied-free & scaled equality substitution, dominated columns, and dual fixing.
//!
//! Strictly honors `Acceptance::{Every, Refusing}`, `Guard::Protected`, native
//! indicator/cardinality incidence safety, exact `i128` arithmetic, and `DetClock`
//! metering without hard pair-count or dimension blacklists.
//!
//! # References
//!
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, and Dieter
//!   Weninger (2020). Presolve reductions in mixed integer programming. INFORMS
//!   Journal on Computing 32(2):473-506.
//! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed
//!   integer programming problems. ORSA Journal on Computing 6(4):445-454.

pub(crate) mod dominance;
pub(crate) mod dual;
pub(crate) mod parallel_cols;
pub(crate) mod parallel_rows;
pub(crate) mod subst;
pub(crate) mod witness;

use milp_core::{clock, problem};

use super::{math, record, working};

/// Runs Savelsbergh unit-span coefficient tightening on open linear constraints
/// to fixpoint per row under `DetClock` and cancellation.
pub fn tighten_coefficients(
    ws: &mut working::Working,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let mut progress = false;

    for r_idx in 0..ws.form.rows.len() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }
        let Some(row_ref) = ws.form.rows.get(r_idx) else {
            continue;
        };
        if !row_ref.live
            || row_ref.guard == working::Guard::Protected
            || row_ref.shadow_of_indicator.is_some()
            || row_ref.terms.len() < 2
            || matches!((row_ref.lower, row_ref.upper), (Some(_), Some(_)))
        {
            continue;
        }
        let Some(mut span) = math::Span::over(&row_ref.terms, &ws.cols.boxes, &ws.cols.opens)
        else {
            continue;
        };

        let orig_id = row_ref.orig_id;
        let mut lo = row_ref.lower;
        let mut hi = row_ref.upper;
        let terms_len = row_ref.terms.len();
        let mut owned_terms: Option<Vec<(u32, i64)>> = None;
        let mut changed = false;

        loop {
            if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                break;
            }
            clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(terms_len).unwrap_or(u64::MAX),
            );
            let mut sweep_changed = false;

            for pos in 0..terms_len {
                let term_opt = match (&owned_terms, ws.form.rows.get(r_idx)) {
                    (Some(t), _) => t.get(pos).copied(),
                    (None, Some(r)) => r.terms.get(pos).copied(),
                    (None, None) => None,
                };
                let Some((slot, coeff)) = term_opt else {
                    continue;
                };
                if !math::RowMath::is_unit_span_integer(
                    slot as usize,
                    &ws.cols.boxes,
                    &ws.cols.opens,
                    &ws.cols.kinds,
                ) {
                    continue;
                }
                let Some(&bounds) = ws.cols.boxes.get(slot as usize) else {
                    continue;
                };
                if let Some(step) =
                    math::RowMath::try_step_unit_span_tighten((lo, hi), span, bounds.lower(), coeff)
                {
                    let terms_mut = match owned_terms {
                        Some(ref mut t) => t,
                        None => {
                            let Some(cloned) = ws.form.rows.get(r_idx).map(|r| r.terms.clone())
                            else {
                                break;
                            };
                            owned_terms.insert(cloned)
                        }
                    };
                    if let Some(e) = terms_mut.get_mut(pos) {
                        e.1 = step.new_coeff;
                    }
                    lo = step.next_lower;
                    hi = step.next_upper;
                    let open = ws
                        .cols
                        .opens
                        .get(slot as usize)
                        .copied()
                        .unwrap_or_default();
                    if !span.adjust_term_coeff(coeff, step.new_coeff, bounds, open)
                        && let Some(next_span) =
                            math::Span::over(terms_mut, &ws.cols.boxes, &ws.cols.opens)
                    {
                        span = next_span;
                    }
                    debug_assert_eq!(
                        math::Span::over(terms_mut, &ws.cols.boxes, &ws.cols.opens),
                        Some(span)
                    );
                    sweep_changed = true;
                    changed = true;
                    ws.log.counts.coeffs_tightened =
                        ws.log.counts.coeffs_tightened.saturating_add(1);
                    if let Some(id) = orig_id {
                        ws.log.records.push(record::Record::CoefficientTightened {
                            row: id,
                            column: problem::column::Id::new(slot),
                            coeff: step.new_coeff,
                        });
                    }
                }
            }

            if !sweep_changed {
                break;
            }
        }

        if changed && let Some(terms) = owned_terms {
            if let Some(row_mut) = ws.form.rows.get_mut(r_idx) {
                row_mut.terms = terms;
                row_mut.lower = lo;
                row_mut.upper = hi;
            }
            ws.mark_row_dirty(r_idx);
            progress = true;
        }
    }

    Ok(progress)
}

pub(super) fn has_live_indicator_or_card(ws: &working::Working, idx: usize) -> bool {
    let in_lit = ws.inc.ind_lit_inc.get(idx).is_some_and(|v| {
        v.iter()
            .any(|&i| ws.form.indicators.get(i).is_some_and(|ind| ind.live))
    });
    let in_pay = ws.inc.ind_pay_inc.get(idx).is_some_and(|v| {
        v.iter()
            .any(|&i| ws.form.indicators.get(i).is_some_and(|ind| ind.live))
    });
    let in_card = ws.inc.card_inc.get(idx).is_some_and(|v| {
        v.iter()
            .any(|&k| ws.form.cardinalities.get(k).is_some_and(|c| c.live))
    });

    in_lit || in_pay || in_card
}
pub(super) fn row_coeff(terms: &[(u32, i64)], col_slot: u32) -> i64 {
    terms
        .binary_search_by_key(&col_slot, |&(c, _)| c)
        .ok()
        .and_then(|pos| terms.get(pos).map(|&(_, a)| a))
        .unwrap_or(0_i64)
}
#[cfg(test)]
mod tests {
    use milp_core::{check, clock, domain, problem, space};
    use milp_exact::number;
    use milp_model::policy;

    use crate::{self as presolve, record, reduce, working};

    fn test_clock() -> clock::DetClock {
        clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform())
    }

    #[test]
    fn dominated_cols_fix_decrease_and_increase_and_respect_acceptance() {
        let tag = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));

        // Minimize 5 x0 + 2 x1 + x2
        //   s.t. x0 + x1 >= 3, x0 in [0, 10], x1 in [0, +oo), x2 in [0, 5]
        //   and  -x2 - x3 <= -1, x3 in (-oo, 0] with cost: 3 x2 + 6 x3 (increasing x2 -> 5, x3 -> x3 - d).
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_integer(0, 10).unwrap();
        let x1 = b
            .add_column(
                problem::column::Column::sided(
                    problem::column::Side::Finite(0),
                    problem::column::Side::Free,
                    problem::column::Integrality::Integer,
                )
                .unwrap(),
            )
            .unwrap();
        let x2 = b.add_integer(0, 5).unwrap();
        let x3 = b
            .add_column(
                problem::column::Column::sided(
                    problem::column::Side::Free,
                    problem::column::Side::Finite(0),
                    problem::column::Integrality::Integer,
                )
                .unwrap(),
            )
            .unwrap();
        b.add_linear_domain(vec![(x0, 1), (x1, 1)], domain::Range::AtLeast(3), tag(0))
            .unwrap();
        b.add_linear_domain(vec![(x2, -1), (x3, -1)], domain::Range::AtMost(-1), tag(1))
            .unwrap();
        b.objective(vec![(x0, 5), (x1, 2), (x2, 3), (x3, 6)])
            .unwrap();
        let prob = b.build().unwrap();

        let mut clk_ref = test_clock();
        let mut ws_ref = working::Working::from_problem(&prob, None, &mut clk_ref).unwrap();
        assert!(
            !crate::tests::fix_dominated_cols(
                &mut ws_ref,
                space::Acceptance::Refusing,
                None,
                &mut clk_ref,
            )
            .unwrap()
        );

        let mut clk = test_clock();
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
        assert!(
            crate::tests::fix_dominated_cols(&mut ws, space::Acceptance::Every, None, &mut clk)
                .unwrap()
        );
        assert_eq!(ws.fixed_value(0), Some(0));
        assert_eq!(ws.fixed_value(2), Some(5));
        assert!(ws.log.records.iter().any(
            |r| matches!(r, record::Record::ColumnDominated { column, value: 0 } if *column == x0)
        ));
        assert!(ws.log.records.iter().any(
            |r| matches!(r, record::Record::ColumnDominated { column, value: 5 } if *column == x2)
        ));

        // Also run full presolve and verify postsolve feasibility & optimality!
        let mut pclk = test_clock();
        let out = presolve::Presolve::run(
            &prob,
            policy::PresolvePolicy::default(),
            space::Acceptance::Every,
            None,
            None,
            &mut pclk,
        )
        .unwrap();
        let record::Outcome::Reduced(red) = out else {
            panic!("expected Reduced");
        };
        let red_pt = space::Point::new(vec![0; red.problem.columns().len()]);
        let orig_pt = red.postsolve.try_uncrush(&red_pt).unwrap();
        let rats: Vec<number::Rational> = orig_pt
            .values()
            .iter()
            .map(|&v| number::Rational::from(v))
            .collect();
        check::check_problem(&prob, &rats, check::CheckMode::Integral).unwrap();
    }

    #[test]
    fn continuous_column_not_dominated_by_integer_column() {
        let tag = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));
        let mut b = problem::builder::Builder::new();
        let x_cont = b.add_continuous(0, 10).unwrap();
        let x_int = b
            .add_column(
                problem::column::Column::sided(
                    problem::column::Side::Finite(0),
                    problem::column::Side::Free,
                    problem::column::Integrality::Integer,
                )
                .unwrap(),
            )
            .unwrap();
        b.add_linear_domain(
            vec![(x_cont, 1), (x_int, 1)],
            domain::Range::AtLeast(1),
            tag(0),
        )
        .unwrap();
        b.objective(vec![(x_cont, 5), (x_int, 2)]).unwrap();
        let prob = b.build().unwrap();

        let mut clk = test_clock();
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
        assert!(
            !crate::tests::fix_dominated_cols(&mut ws, space::Acceptance::Every, None, &mut clk)
                .unwrap()
        );
    }

    #[test]
    fn zero_cost_equality_singleton_and_continuous_slack_fold_preserve_postsolve() {
        let tag = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));

        // 1. Zero-cost equality singleton bound substitution:
        //    s0 + x0 + x1 = 10, s0 in [0, 3] continuous, obj = 2*x0 + 3*x1 (zero cost on s0)
        //    x0 in [0, 10], x1 in [0, 10], x0 + 2*x1 >= 12 (non-redundant second row on x0, x1)
        //    s0 is degree 1 -> folded into 7 <= x0 + x1 <= 10.
        // 2. Degree-2 continuous slack folding:
        //    2*c + y0 <= 4 (push c UP, obj = -2*c), c + y1 >= 3 (y0 in [0, 2], y1 in [0, 3])
        //    c in [0, 3] continuous -> c folded into 2*y1 - y0 >= 2!
        let mut b = problem::builder::Builder::new();
        let s0 = b.add_continuous(0, 3).unwrap();
        let x0 = b.add_integer(0, 10).unwrap();
        let x1 = b.add_integer(0, 10).unwrap();
        let c = b.add_continuous(0, 3).unwrap();
        let y0 = b.add_integer(0, 2).unwrap();
        let y1 = b.add_integer(0, 3).unwrap();

        let r_eq = b
            .add_linear_domain(
                vec![(s0, 1), (x0, 1), (x1, 1)],
                domain::Range::Equal(10),
                tag(0),
            )
            .unwrap();
        b.add_linear_domain(vec![(x0, 1), (x1, 2)], domain::Range::AtLeast(12), tag(1))
            .unwrap();
        let r_def = b
            .add_linear_domain(vec![(c, 2), (y0, 1)], domain::Range::AtMost(4), tag(2))
            .unwrap();
        b.add_linear_domain(vec![(c, 1), (y1, 1)], domain::Range::AtLeast(3), tag(3))
            .unwrap();
        b.objective(vec![(x0, 2), (x1, 3), (c, -2), (y0, 1), (y1, 1)])
            .unwrap();
        let prob = b.build().unwrap();

        let mut clk_ref = test_clock();
        let mut ws_ref = working::Working::from_problem(&prob, None, &mut clk_ref).unwrap();
        assert!(
            !crate::tests::substitute_equalities(
                &mut ws_ref,
                space::Acceptance::Refusing,
                None,
                &mut clk_ref,
            )
            .unwrap()
        );

        let mut clk = test_clock();
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
        assert!(
            crate::tests::substitute_equalities(&mut ws, space::Acceptance::Every, None, &mut clk)
                .unwrap()
        );
        assert!(ws.cols.eliminated.get(s0.slot()).copied().unwrap_or(false));
        assert!(ws.cols.eliminated.get(c.slot()).copied().unwrap_or(false));
        assert!(
            ws.form
                .rows
                .get(r_eq.slot())
                .is_some_and(|r| r.live && r.terms.len() == 2)
        );
        assert!(ws.form.rows.get(r_def.slot()).is_some_and(|r| !r.live));
        assert!(ws.log.records.iter().any(|r| matches!(
            r,
            record::Record::BoundSubstituted { column, row } if *column == s0 && *row == r_eq
        )));
        assert!(ws.log.records.iter().any(|r| matches!(
            r,
            record::Record::SlackFolded { column, row } if *column == c && *row == r_def
        )));

        // Direct postsolve check of `substitute_equalities` + `emit_reduced` with fractional c = 3/2
        // (y0 = 1, y1 = 3, x0 = 4, x1 = 4 -> s0 = 2, c = 3/2).
        let emitted = crate::emit::emit_reduced(&ws, &prob, None, &mut clk).unwrap();
        let mut sub_vals = vec![number::Rational::from(0_i64); emitted.problem.columns().len()];
        for (orig_slot, fate) in emitted
            .postsolve
            .column_fates()
            .unwrap_or(&[])
            .iter()
            .enumerate()
        {
            if let crate::postsolve::Fate::Kept(rc) = fate
                && let Some(dst) = sub_vals.get_mut(rc.slot())
            {
                *dst = if orig_slot == x0.slot() || orig_slot == x1.slot() {
                    number::Rational::from(4_i64)
                } else if orig_slot == y0.slot() {
                    number::Rational::from(1_i64)
                } else if orig_slot == y1.slot() {
                    number::Rational::from(3_i64)
                } else {
                    number::Rational::from(0_i64)
                };
            }
        }
        let orig_from_sub = emitted.postsolve.uncrush_rational(&sub_vals).unwrap();
        assert_eq!(
            orig_from_sub.get(c.slot()),
            Some(&number::Rational::new(3, 2).unwrap())
        );
        assert_eq!(
            orig_from_sub.get(s0.slot()),
            Some(&number::Rational::from(2_i64))
        );
        check::check_problem(&prob, &orig_from_sub, check::CheckMode::Integral).unwrap();

        // Full presolve + exact rational uncrush check (dual fixing may fix y0 = 0, so c = 2).
        let mut pclk = test_clock();
        let out = presolve::Presolve::run(
            &prob,
            policy::PresolvePolicy::default(),
            space::Acceptance::Every,
            None,
            None,
            &mut pclk,
        )
        .unwrap();
        let record::Outcome::Reduced(red) = out else {
            panic!("expected Reduced");
        };
        let mut vals = vec![number::Rational::from(0_i64); red.problem.columns().len()];
        for (orig_slot, fate) in red
            .postsolve
            .column_fates()
            .unwrap_or(&[])
            .iter()
            .enumerate()
        {
            if let crate::postsolve::Fate::Kept(rc) = fate
                && let Some(dst) = vals.get_mut(rc.slot())
            {
                *dst = if orig_slot == x0.slot() || orig_slot == x1.slot() {
                    number::Rational::from(4_i64)
                } else if orig_slot == y0.slot() {
                    number::Rational::from(0_i64)
                } else if orig_slot == y1.slot() {
                    number::Rational::from(3_i64)
                } else {
                    number::Rational::from(0_i64)
                };
            }
        }
        let orig_rats = red.postsolve.uncrush_rational(&vals).unwrap();
        check::check_problem(&prob, &orig_rats, check::CheckMode::Integral).unwrap();
    }

    #[test]
    fn vub_cascade_parametric_ladder_from_singleton_bound_and_outer_rounding() {
        let tag = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));

        // Parametric ladder K = 1, 2, 4 of coupled blocks:
        // Each block k has:
        //   s_k (deg-1 cont, [0, 1], zero cost) + 2*x_k + z_k = 5, x_k in [0, 2], z_k in [0, 2]
        //   => clean tightens x_k in [1, 2] (outer-rounded from 2*x_k >= 2)
        //   => VUB row x_k - 3049*y_k <= 0 forces y_k = 1
        //   => neither x_k, z_k, nor s_k is implied-free, so s_k is BoundSubstituted into
        //      4 <= 2*x_k + z_k <= 5 while preserving fractional optimum x_k = 1.5, z_k = 1, s_k = 1!
        for k_count in [1_usize, 2, 4] {
            let mut b = problem::builder::Builder::new();
            let mut xs = Vec::with_capacity(k_count);
            let mut zs = Vec::with_capacity(k_count);
            let mut ys = Vec::with_capacity(k_count);
            let mut slacks = Vec::with_capacity(k_count);
            let mut obj_terms = Vec::new();
            for idx in 0..k_count {
                let s = b.add_continuous(0, 1).unwrap();
                let x = b.add_continuous(0, 2).unwrap();
                let z = b.add_integer(0, 2).unwrap();
                let y = b.add_binary().unwrap();
                b.add_linear_domain(
                    vec![(s, 1), (x, 2), (z, 1)],
                    domain::Range::Equal(5),
                    tag(u32::try_from(idx * 3).unwrap()),
                )
                .unwrap();
                b.add_linear_domain(
                    vec![(x, 1), (y, -3049)],
                    domain::Range::AtMost(0),
                    tag(u32::try_from(idx * 3 + 1).unwrap()),
                )
                .unwrap();
                b.add_linear_domain(
                    vec![(x, 1), (z, 1)],
                    domain::Range::AtLeast(2),
                    tag(u32::try_from(idx * 3 + 2).unwrap()),
                )
                .unwrap();
                obj_terms.push((x, 1));
                obj_terms.push((z, 3));
                obj_terms.push((y, 10));
                xs.push(x);
                zs.push(z);
                ys.push(y);
                slacks.push(s);
            }
            b.objective(obj_terms).unwrap();
            let prob = b.build().unwrap();

            let mut pclk = test_clock();
            let out = presolve::Presolve::run(
                &prob,
                policy::PresolvePolicy::default(),
                space::Acceptance::Every,
                None,
                None,
                &mut pclk,
            )
            .unwrap();
            let record::Outcome::Reduced(red) = out else {
                panic!("expected Reduced for K={k_count}");
            };
            let fates = red.postsolve.column_fates().unwrap();
            for &y in &ys {
                assert_eq!(
                    fates.get(y.slot()).copied(),
                    Some(crate::postsolve::Fate::Fixed {
                        value: 1,
                        fixing: record::Fixing::Activity,
                    }),
                    "binary VUB y must be fixed to 1 for K={k_count}"
                );
            }
            for &s in &slacks {
                assert!(
                    matches!(
                        fates.get(s.slot()),
                        Some(crate::postsolve::Fate::Substituted(_))
                    ),
                    "zero-cost equality singleton must be substituted for K={k_count}"
                );
            }
            let mut red_vals = vec![number::Rational::from(0_i64); red.problem.columns().len()];
            for &x in &xs {
                if let Some(crate::postsolve::Fate::Kept(rc)) = fates.get(x.slot())
                    && let Some(dst) = red_vals.get_mut(rc.slot())
                {
                    *dst = number::Rational::new(3, 2).unwrap();
                }
            }
            for &z in &zs {
                if let Some(crate::postsolve::Fate::Kept(rc)) = fates.get(z.slot())
                    && let Some(dst) = red_vals.get_mut(rc.slot())
                {
                    *dst = number::Rational::from(1_i64);
                }
            }
            let orig_vals = red.postsolve.uncrush_rational(&red_vals).unwrap();
            for (&x, &s) in xs.iter().zip(&slacks) {
                assert_eq!(
                    orig_vals.get(x.slot()),
                    Some(&number::Rational::new(3, 2).unwrap())
                );
                assert_eq!(
                    orig_vals.get(s.slot()),
                    Some(&number::Rational::from(1_i64))
                );
            }
            check::check_problem(&prob, &orig_vals, check::CheckMode::Integral).unwrap();
        }
    }

    #[test]
    fn marginal_dual_fix_handles_continuous_mixed_uniform_integer_lower_and_zero_cost() {
        let tag = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));

        // 1. Continuous: 2*c1 + 2*c2 + xr <= 5, c1,c2 in [0, 2] cont, xr in [0, 1] coupled.
        // Steepest c1 (|c/a|=5) fixes to 2, leaving remaining capacity 0 so c2 stays open.
        let mut pb = problem::builder::Builder::new();
        let c1 = pb.add_continuous(0, 2).unwrap();
        let c2 = pb.add_continuous(0, 2).unwrap();
        let xr = pb.add_integer(0, 1).unwrap();
        let y = pb.add_integer(0, 1).unwrap();
        pb.add_linear_domain(
            vec![(c1, 2), (c2, 2), (xr, 1)],
            domain::Range::AtMost(5),
            tag(0),
        )
        .unwrap();
        pb.add_linear_domain(vec![(xr, 1), (y, 1)], domain::Range::AtMost(2), tag(1))
            .unwrap();
        pb.objective(vec![(c1, -10), (c2, -5)]).unwrap();
        let prob = pb.build().unwrap();

        let mut clk_ref = test_clock();
        let mut ws_ref = working::Working::from_problem(&prob, None, &mut clk_ref).unwrap();
        assert!(
            !crate::tests::dual_fix(
                &mut ws_ref,
                &prob,
                space::Acceptance::Refusing,
                None,
                &mut clk_ref,
            )
            .unwrap()
        );

        let mut clk = test_clock();
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
        assert!(
            crate::tests::dual_fix(&mut ws, &prob, space::Acceptance::Every, None, &mut clk)
                .unwrap()
        );
        assert_eq!(ws.fixed_value(u32::try_from(c1.slot()).unwrap()), Some(2));
        assert_eq!(
            ws.cols.boxes.get(c2.slot()),
            Some(&domain::Bounds::new(0, 2).unwrap())
        );

        // 2. Mixed-weight integer knapsack counterexample:
        // 2*x1 + 3*x2 + xrc <= 3 with x1,x2 in {0,1} integer, coupled xrc in {0,1},
        // c1=-10 (|c/a|=5) and c2=-12 (|c/a|=4). Fixing x1=1 would cut off optimal (0, 1, 0).
        let mut pb_cnt = problem::builder::Builder::new();
        let x1 = pb_cnt.add_binary().unwrap();
        let x2 = pb_cnt.add_binary().unwrap();
        let xrc = pb_cnt.add_binary().unwrap();
        let yc = pb_cnt.add_binary().unwrap();
        pb_cnt
            .add_linear_domain(
                vec![(x1, 2), (x2, 3), (xrc, 1)],
                domain::Range::AtMost(3),
                tag(0),
            )
            .unwrap();
        pb_cnt
            .add_linear_domain(vec![(xrc, 2), (yc, 1)], domain::Range::AtMost(2), tag(1))
            .unwrap();
        pb_cnt
            .add_linear_domain(vec![(xrc, 2), (yc, 3)], domain::Range::AtLeast(1), tag(2))
            .unwrap();
        pb_cnt.objective(vec![(x1, -10), (x2, -12)]).unwrap();
        let prob_cnt = pb_cnt.build().unwrap();

        let mut clk_cnt = test_clock();
        let mut ws_cnt = working::Working::from_problem(&prob_cnt, None, &mut clk_cnt).unwrap();
        assert!(
            !crate::tests::dual_fix(
                &mut ws_cnt,
                &prob_cnt,
                space::Acceptance::Every,
                None,
                &mut clk_cnt,
            )
            .unwrap()
        );
        assert_eq!(
            ws_cnt.cols.boxes.get(x1.slot()),
            Some(&domain::Bounds::new(0, 1).unwrap())
        );
        assert_eq!(
            ws_cnt.cols.boxes.get(x2.slot()),
            Some(&domain::Bounds::new(0, 1).unwrap())
        );

        // 3. Lower-side marginal singleton fixing: x_a + x_b + z >= 1 with obj = 10*x_a + 3*x_b + z.
        // Steepest x_a (|c/a|=10) fixes to 0 while leaving x_b open.
        let mut pb_lo = problem::builder::Builder::new();
        let xa = pb_lo.add_binary().unwrap();
        let xb = pb_lo.add_binary().unwrap();
        let zl = pb_lo.add_binary().unwrap();
        let wl = pb_lo.add_binary().unwrap();
        pb_lo
            .add_linear_domain(
                vec![(xa, 1), (xb, 1), (zl, 1)],
                domain::Range::AtLeast(1),
                tag(0),
            )
            .unwrap();
        pb_lo
            .add_linear_domain(vec![(zl, 1), (wl, 1)], domain::Range::AtLeast(1), tag(1))
            .unwrap();
        pb_lo.objective(vec![(xa, 10), (xb, 3), (zl, 1)]).unwrap();
        let prob_lo = pb_lo.build().unwrap();

        let mut clk_lo = test_clock();
        let mut ws_lo = working::Working::from_problem(&prob_lo, None, &mut clk_lo).unwrap();
        assert!(
            crate::tests::dual_fix(
                &mut ws_lo,
                &prob_lo,
                space::Acceptance::Every,
                None,
                &mut clk_lo,
            )
            .unwrap()
        );
        assert_eq!(ws_lo.fixed_value(0), Some(0));
        assert_eq!(
            ws_lo.cols.boxes.get(xb.slot()),
            Some(&domain::Bounds::new(0, 1).unwrap())
        );

        // 4. Zero-cost ranged-row singleton: 1 <= x_zero + z <= 5, x_zero in [0, 2], z in [0, 3]
        // coupled via z + w <= 4 (obj = z). Global locks are non-zero on both sides, and
        // marginal dual fixing sets x_zero = 2 cleanly with exact postsolve + replay.
        let mut pb_z = problem::builder::Builder::new();
        let x_zero = pb_z.add_continuous(0, 2).unwrap();
        let zz = pb_z.add_integer(0, 3).unwrap();
        let wz = pb_z.add_integer(0, 4).unwrap();
        pb_z.add_linear_domain(
            vec![(x_zero, 1), (zz, 1)],
            domain::Range::between(1, 5).unwrap(),
            tag(0),
        )
        .unwrap();
        pb_z.add_linear_domain(vec![(zz, 1), (wz, 1)], domain::Range::AtMost(4), tag(1))
            .unwrap();
        pb_z.add_level(
            problem::objective::Sense::Minimize,
            vec![(zz, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .unwrap();
        let prob_z = pb_z.build().unwrap();

        let mut clk_z = test_clock();
        let mut ws_z = working::Working::from_problem(&prob_z, None, &mut clk_z).unwrap();
        assert!(
            crate::tests::dual_fix(
                &mut ws_z,
                &prob_z,
                space::Acceptance::Every,
                None,
                &mut clk_z,
            )
            .unwrap()
        );
        assert_eq!(ws_z.fixed_value(0), Some(2));

        let mut pclk = test_clock();
        let out = presolve::Presolve::run(
            &prob_z,
            policy::PresolvePolicy::default(),
            space::Acceptance::Every,
            None,
            None,
            &mut pclk,
        )
        .unwrap();
        let record::Outcome::Reduced(red) = out else {
            panic!("expected Reduced for zero-cost ranged singleton");
        };
        let mut rclk = test_clock();
        presolve::replay::verify_replay(&prob_z, &red.records, None, &mut rclk).unwrap();
        let red_pt = space::Point::new(vec![0; red.problem.columns().len()]);
        let orig_pt = red.postsolve.try_uncrush(&red_pt).unwrap();
        assert_eq!(orig_pt.values().first().copied(), Some(2));
        let rats: Vec<number::Rational> = orig_pt
            .values()
            .iter()
            .map(|&v| number::Rational::from(v))
            .collect();
        check::check_problem(&prob_z, &rats, check::CheckMode::Integral).unwrap();
    }

    #[test]
    fn marginal_dual_fix_respects_multilevel_tolerances_pinned_tie_and_shadow_guards() {
        let tag = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));

        // 1. Exact multi-level: Level 0 (-x1) strictly precedes Level 1 (-100*x2), so x1 + x2 + z <= 2
        // fixes x1 = 1 even though |c1| < |c2|.
        let mut b_exact = problem::builder::Builder::new();
        let x1 = b_exact.add_binary().unwrap();
        let x2 = b_exact.add_binary().unwrap();
        let z = b_exact.add_binary().unwrap();
        let w = b_exact.add_binary().unwrap();
        b_exact
            .add_linear_domain(
                vec![(x1, 1), (x2, 1), (z, 1)],
                domain::Range::AtMost(2),
                tag(0),
            )
            .unwrap();
        b_exact
            .add_linear_domain(vec![(z, 2), (w, 1)], domain::Range::AtMost(2), tag(1))
            .unwrap();
        b_exact
            .add_linear_domain(vec![(z, 2), (w, 3)], domain::Range::AtLeast(1), tag(2))
            .unwrap();
        let ex_o0 = b_exact.objective(vec![(x1, -1_i64)]).unwrap();
        let ex_o1 = b_exact.objective(vec![(x2, -100_i64)]).unwrap();
        b_exact
            .level(problem::objective::Level::new(
                ex_o0,
                0,
                None,
                problem::objective::HoldRule::Exact,
                None,
                problem::objective::Position::Earlier,
            ))
            .unwrap();
        b_exact
            .level(problem::objective::Level::new(
                ex_o1,
                0,
                None,
                problem::objective::HoldRule::Exact,
                None,
                problem::objective::Position::Last,
            ))
            .unwrap();
        let p_exact = b_exact.build().unwrap();

        let mut clk_ex = test_clock();
        let mut ws_ex = working::Working::from_problem(&p_exact, None, &mut clk_ex).unwrap();
        assert!(
            crate::tests::dual_fix(
                &mut ws_ex,
                &p_exact,
                space::Acceptance::Every,
                None,
                &mut clk_ex,
            )
            .unwrap()
        );
        assert_eq!(ws_ex.fixed_value(0), Some(1));
        assert_eq!(
            ws_ex.cols.boxes.get(x2.slot()),
            Some(&domain::Bounds::new(0, 1).unwrap())
        );

        // 2. Non-exact earlier tolerance (HoldRule::Absolute(5)) must block multi-candidate
        // cross-objective marginal fixing because Level 1 could prefer x2 = 1 over x1 = 1.
        let mut b_tol = problem::builder::Builder::new();
        let tx1 = b_tol.add_binary().unwrap();
        let tx2 = b_tol.add_binary().unwrap();
        let tz = b_tol.add_binary().unwrap();
        let tw = b_tol.add_binary().unwrap();
        b_tol
            .add_linear_domain(
                vec![(tx1, 1), (tx2, 1), (tz, 1)],
                domain::Range::AtMost(2),
                tag(0),
            )
            .unwrap();
        b_tol
            .add_linear_domain(vec![(tz, 2), (tw, 1)], domain::Range::AtMost(2), tag(1))
            .unwrap();
        b_tol
            .add_linear_domain(vec![(tz, 2), (tw, 3)], domain::Range::AtLeast(1), tag(2))
            .unwrap();
        b_tol
            .add_level(
                problem::objective::Sense::Minimize,
                vec![(tx1, -1_i64)],
                0_i64,
                problem::objective::HoldRule::absolute_i128(5).unwrap(),
            )
            .unwrap();
        b_tol
            .add_level(
                problem::objective::Sense::Minimize,
                vec![(tx2, -100_i64)],
                0_i64,
                problem::objective::HoldRule::Exact,
            )
            .unwrap();
        let p_tol = b_tol.build().unwrap();

        let mut clk_tol = test_clock();
        let mut ws_tol = working::Working::from_problem(&p_tol, None, &mut clk_tol).unwrap();
        assert!(
            !crate::tests::dual_fix(
                &mut ws_tol,
                &p_tol,
                space::Acceptance::Every,
                None,
                &mut clk_tol,
            )
            .unwrap()
        );
        assert_eq!(ws_tol.fixed_value(0), None);
        assert_eq!(ws_tol.fixed_value(1), None);

        // 3. Mixed-sign multi-objective cost profile, tie-order column, and pinned-grid level
        // must all be protected from marginal dual fixing.
        let mut b_guard = problem::builder::Builder::new();
        let gx_mixed = b_guard.add_binary().unwrap();
        let gx_tie = b_guard.add_binary().unwrap();
        let gx_grid = b_guard.add_binary().unwrap();
        let gz = b_guard.add_binary().unwrap();
        let gw = b_guard.add_binary().unwrap();
        b_guard
            .add_linear_domain(
                vec![(gx_mixed, 1), (gx_tie, 1), (gx_grid, 1), (gz, 1)],
                domain::Range::AtMost(4),
                tag(0),
            )
            .unwrap();
        b_guard
            .add_linear_domain(vec![(gz, 2), (gw, 1)], domain::Range::AtMost(2), tag(1))
            .unwrap();
        b_guard
            .add_linear_domain(vec![(gz, 2), (gw, 3)], domain::Range::AtLeast(1), tag(2))
            .unwrap();
        let o0 = b_guard
            .objective(vec![(gx_mixed, -5), (gx_tie, -5), (gx_grid, -5)])
            .unwrap();
        let o1 = b_guard.objective(vec![(gx_mixed, 10)]).unwrap();
        b_guard
            .level(problem::objective::Level::new(
                o0,
                0,
                Some(5),
                problem::objective::HoldRule::Exact,
                None,
                problem::objective::Position::Earlier,
            ))
            .unwrap();
        b_guard
            .level(problem::objective::Level::new(
                o1,
                0,
                None,
                problem::objective::HoldRule::Exact,
                None,
                problem::objective::Position::Last,
            ))
            .unwrap();
        b_guard
            .tie(problem::metadata::TieEntry::new(
                problem::metadata::TieCoordinate::new(0),
                gx_tie,
                1,
            ))
            .unwrap();
        let p_guard = b_guard.build().unwrap();

        let mut clk_g = test_clock();
        let mut ws_g = working::Working::from_problem(&p_guard, None, &mut clk_g).unwrap();
        assert!(
            !crate::tests::dual_fix(
                &mut ws_g,
                &p_guard,
                space::Acceptance::Every,
                None,
                &mut clk_g,
            )
            .unwrap()
        );
        assert_eq!(ws_g.fixed_value(0), None);
        assert_eq!(ws_g.fixed_value(1), None);
        assert_eq!(ws_g.fixed_value(2), None);
    }

    #[test]
    fn marginal_dual_fix_parametric_ladder_preserves_postsolve_and_replay() {
        let tag = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));

        for k_count in [1_usize, 2, 4] {
            let mut b = problem::builder::Builder::new();
            let mut c1s = Vec::with_capacity(k_count);
            let mut c2s = Vec::with_capacity(k_count);
            let mut zs = Vec::with_capacity(k_count);
            let mut obj_terms = Vec::new();

            for idx in 0..k_count {
                let c1 = b.add_continuous(0, 2).unwrap();
                let c2 = b.add_continuous(0, 2).unwrap();
                let z = b.add_integer(0, 1).unwrap();
                let w = b.add_integer(0, 1).unwrap();
                b.add_linear_domain(
                    vec![(c1, 2), (c2, 2), (z, 1)],
                    domain::Range::AtMost(5),
                    tag(u32::try_from(idx * 2).unwrap()),
                )
                .unwrap();
                b.add_linear_domain(
                    vec![(z, 1), (w, 1)],
                    domain::Range::AtLeast(1),
                    tag(u32::try_from(idx * 2 + 1).unwrap()),
                )
                .unwrap();
                obj_terms.push((c1, -10_i64));
                obj_terms.push((c2, -5_i64));
                obj_terms.push((z, 1_i64));
                obj_terms.push((w, 2_i64));
                c1s.push(c1);
                c2s.push(c2);
                zs.push(z);
            }
            b.add_level(
                problem::objective::Sense::Minimize,
                obj_terms,
                0_i64,
                problem::objective::HoldRule::Exact,
            )
            .unwrap();
            let prob = b.build().unwrap();

            let mut pclk = test_clock();
            let out = presolve::Presolve::run(
                &prob,
                policy::PresolvePolicy::default(),
                space::Acceptance::Every,
                None,
                None,
                &mut pclk,
            )
            .unwrap();
            let record::Outcome::Reduced(red) = out else {
                panic!("expected Reduced for K={k_count}");
            };
            let mut rclk = test_clock();
            presolve::replay::verify_replay(&prob, &red.records, None, &mut rclk).unwrap();

            let fates = red.postsolve.column_fates().unwrap();
            for &c1 in &c1s {
                assert_eq!(
                    fates.get(c1.slot()).copied(),
                    Some(crate::postsolve::Fate::Fixed {
                        value: 2,
                        fixing: record::Fixing::Dual,
                    }),
                    "steepest marginal singleton c1 must fix to 2 for K={k_count}"
                );
            }

            let mut red_vals = vec![number::Rational::from(0_i64); red.problem.columns().len()];
            for &z in &zs {
                if let Some(crate::postsolve::Fate::Kept(rc)) = fates.get(z.slot())
                    && let Some(dst) = red_vals.get_mut(rc.slot())
                {
                    *dst = number::Rational::from(1_i64);
                }
            }
            let orig_vals = red.postsolve.uncrush_rational(&red_vals).unwrap();
            for &c1 in &c1s {
                assert_eq!(
                    orig_vals.get(c1.slot()),
                    Some(&number::Rational::from(2_i64))
                );
            }
            for &c2 in &c2s {
                assert_eq!(
                    orig_vals.get(c2.slot()),
                    Some(&number::Rational::from(0_i64))
                );
            }
            check::check_problem(&prob, &orig_vals, check::CheckMode::Integral).unwrap();
        }
    }

    #[test]
    fn continuous_parallel_cols_merge_across_multi_objectives_and_uncrush_exactly() {
        let mut b = problem::builder::Builder::new();
        let c0 = b.add_continuous(0, 3).unwrap();
        let c1 = b.add_continuous(0, 5).unwrap();
        let d0 = b.add_continuous(0, 4).unwrap();
        let d1 = b.add_continuous(0, 4).unwrap();
        let h0 = b.add_binary().unwrap();
        let bin = b.add_binary().unwrap();
        let tag = problem::constraint::Tag::new(0);

        b.add_linear(
            [
                (c0, 2_i64),
                (c1, 2_i64),
                (d0, 1_i64),
                (d1, 1_i64),
                (h0, 1_i64),
                (bin, 1_i64),
            ],
            problem::scalar::LinearRange::ge(6_i64),
            problem::constraint::Origin::Model(tag),
        )
        .unwrap();
        // Level 0 (held): pins `h0`; leaves `c0, c1, d0, d1` outside its protected hold row.
        b.add_level(
            problem::objective::Sense::Minimize,
            [(h0, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .unwrap();
        // Level 1 (last, unheld): `c0/c1` share coeff `(1, 1)` while `d0 != d1` (`1` vs `2`).
        b.add_level(
            problem::objective::Sense::Minimize,
            [(c0, 1_i64), (c1, 1_i64), (d0, 1_i64), (d1, 2_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .unwrap();
        let prob = b.build().unwrap();

        let mut pclk = test_clock();
        let mut pol = policy::PresolvePolicy::default();
        pol.indicator = policy::IndicatorPresolve::Off;
        pol.trivial_block_solve = policy::Switch::Off;
        let out =
            presolve::Presolve::run(&prob, pol, space::Acceptance::Every, None, None, &mut pclk)
                .unwrap();
        let record::Outcome::Reduced(red) = out else {
            panic!("expected Reduced");
        };

        let mut rclk = test_clock();
        presolve::replay::verify_replay(&prob, &red.records, None, &mut rclk).unwrap();

        let fates = red.postsolve.column_fates().unwrap();
        let (c0_red, c1_merged) = match (fates.get(c0.slot()), fates.get(c1.slot())) {
            (
                Some(crate::postsolve::Fate::Kept(rc)),
                Some(crate::postsolve::Fate::Merged { into, .. }),
            ) => (*rc, *into == c0),
            _ => panic!("expected c1 merged into kept c0, got {fates:?}"),
        };
        assert!(c1_merged);
        assert!(
            matches!(fates.get(d0.slot()), Some(crate::postsolve::Fate::Kept(_)))
                && matches!(fates.get(d1.slot()), Some(crate::postsolve::Fate::Kept(_))),
            "d0 and d1 differ on level 1 and must remain separate"
        );

        let d0_red = match fates.get(d0.slot()) {
            Some(crate::postsolve::Fate::Kept(rc)) => *rc,
            _ => unreachable!(),
        };
        let d1_red = match fates.get(d1.slot()) {
            Some(crate::postsolve::Fate::Kept(rc)) => *rc,
            _ => unreachable!(),
        };

        // Reconstruct fractional continuous primal `c_merged = 11/2` (`c1 = 5`, `c0 = 1/2`).
        let mut red_vals = vec![number::Rational::from(0_i64); red.problem.columns().len()];
        if let Some(dst) = red_vals.get_mut(c0_red.slot()) {
            *dst = number::Rational::new(11, 2).unwrap();
        }
        if let Some(dst) = red_vals.get_mut(d0_red.slot()) {
            *dst = number::Rational::from(0_i64);
        }
        if let Some(dst) = red_vals.get_mut(d1_red.slot()) {
            *dst = number::Rational::from(0_i64);
        }

        let orig_vals = red.postsolve.uncrush_rational(&red_vals).unwrap();
        assert_eq!(
            orig_vals.get(c1.slot()),
            Some(&number::Rational::from(5_i64))
        );
        assert_eq!(
            orig_vals.get(c0.slot()),
            Some(&number::Rational::new(1, 2).unwrap())
        );
        check::check_problem(&prob, &orig_vals, check::CheckMode::Relaxed).unwrap();

        let recrushed = red.postsolve.crush_rational(&orig_vals).unwrap();
        assert_eq!(
            recrushed.get(c0_red.slot()),
            Some(&number::Rational::new(11, 2).unwrap())
        );

        let mut relaxed_vals = vec![0.0_f64; red.problem.columns().len()];
        if let Some(dst) = relaxed_vals.get_mut(c0_red.slot()) {
            *dst = 5.5;
        }
        let orig_relaxed = red
            .postsolve
            .uncrush_relaxed(&space::Relaxed::new(relaxed_vals))
            .unwrap();
        assert!((orig_relaxed.value(c1).unwrap_or(0.0) - 5.0).abs() < 1e-12);
        assert!((orig_relaxed.value(c0).unwrap_or(0.0) - 0.5).abs() < 1e-12);
    }

    #[test]
    fn row_coeff_and_doubleton_substitution_have_no_16_term_cliff() {
        let tag = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));

        // 1. row_coeff lookup continuity across len = 15, 16, 17, 64.
        for len in [15_usize, 16, 17, 64] {
            let terms: Vec<(u32, i64)> = (0..len)
                .map(|i| (u32::try_from(i * 2).unwrap(), i64::try_from(i + 1).unwrap()))
                .collect();
            assert_eq!(super::row_coeff(&terms, 0), 1);
            let last_slot = u32::try_from((len - 1) * 2).unwrap();
            assert_eq!(
                super::row_coeff(&terms, last_slot),
                i64::try_from(len).unwrap()
            );
            assert_eq!(super::row_coeff(&terms, last_slot + 1), 0);
        }

        // 2. Doubleton equality substitution continuity across incident degree 15, 16, 17, 24.
        for deg in [15_usize, 16, 17, 24] {
            let mut b = problem::builder::Builder::new();
            let free_var = b
                .add_column(
                    problem::column::Column::sided(
                        problem::column::Side::Free,
                        problem::column::Side::Free,
                        problem::column::Integrality::Continuous,
                    )
                    .unwrap(),
                )
                .unwrap();
            let partner = b.add_continuous(0, 100).unwrap();
            let aux = b.add_binary().unwrap();
            // Doubleton equality: free_var - partner == 0 (incident to 1 + (deg - 1) = deg rows).
            b.add_linear_domain(
                vec![(free_var, 1), (partner, -1)],
                domain::Range::Equal(0),
                tag(0),
            )
            .unwrap();
            for row_i in 1..deg {
                b.add_linear_domain(
                    vec![(free_var, 1), (aux, i64::try_from(row_i).unwrap())],
                    domain::Range::AtLeast(1),
                    tag(u32::try_from(row_i).unwrap()),
                )
                .unwrap();
            }
            b.objective(vec![(partner, 1), (aux, 2)]).unwrap();
            let prob = b.build().unwrap();
            let mut clk = test_clock();
            let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
            assert!(
                crate::tests::substitute_equalities(
                    &mut ws,
                    space::Acceptance::Every,
                    None,
                    &mut clk
                )
                .unwrap(),
                "doubleton equality substitution must succeed at deg={deg}"
            );
            assert!(
                ws.cols
                    .eliminated
                    .get(free_var.slot())
                    .copied()
                    .unwrap_or(false),
                "free_var must be eliminated at deg={deg}"
            );
        }

        // 3. Continuous slack folding continuity across defining row length 12, 13, 14, 20.
        for def_len in [12_usize, 13, 14, 20] {
            let mut b = problem::builder::Builder::new();
            let slack = b.add_continuous(0, 1_000).unwrap();
            let mut xs = Vec::with_capacity(def_len - 1);
            for _ in 0..(def_len - 1) {
                xs.push(b.add_binary().unwrap());
            }
            let mut def_terms = Vec::with_capacity(def_len);
            def_terms.push((slack, 1));
            for &x in &xs {
                def_terms.push((x, -2));
            }
            b.add_linear_domain(def_terms, domain::Range::AtLeast(0), tag(0))
                .unwrap();
            let x0 = *xs.first().unwrap();
            b.add_linear_domain(vec![(slack, 1), (x0, 1)], domain::Range::AtMost(10), tag(1))
                .unwrap();
            b.objective(
                std::iter::once((slack, 1))
                    .chain(xs.iter().map(|&x| (x, 1)))
                    .collect(),
            )
            .unwrap();
            let prob = b.build().unwrap();
            let mut clk = test_clock();
            let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
            assert!(
                crate::tests::substitute_equalities(
                    &mut ws,
                    space::Acceptance::Every,
                    None,
                    &mut clk
                )
                .unwrap(),
                "slack folding must succeed at def_len={def_len}"
            );
            assert!(
                ws.cols
                    .eliminated
                    .get(slack.slot())
                    .copied()
                    .unwrap_or(false),
                "slack must be folded at def_len={def_len}"
            );
        }
    }

    fn ladder_workspace(k: usize, seed: u64) -> working::Working {
        let tag = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));
        let mut state = seed;
        let mut next = |bound: u64| -> u64 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) % bound
        };
        let num_cols = 6 * k;
        let num_rows = 5 * k;
        let mut b = problem::builder::Builder::new();
        let cols: Vec<_> = (0..num_cols)
            .map(|_| b.add_integer(0, 3).unwrap())
            .collect();
        for r in 0..num_rows {
            let mut terms = Vec::new();
            for &col in &cols {
                if next(3) == 0 {
                    let coeff = match next(4) {
                        0 => -2,
                        1 => -1,
                        2 => 1,
                        _ => 2,
                    };
                    terms.push((col, coeff));
                }
            }
            if terms.is_empty() {
                continue;
            }
            let range = if r % 2 == 0 {
                domain::Range::Equal(1)
            } else {
                domain::Range::AtMost(4)
            };
            // Random sign patterns can make a row's range unreachable over the
            // column boxes; such rows are simply left out of the ladder model.
            if b.add_linear_domain(terms, range, tag(u32::try_from(r).unwrap()))
                .is_err()
            {
                continue;
            }
        }
        let prob = b.build().unwrap();
        let mut clk = test_clock();
        working::Working::from_problem(&prob, None, &mut clk).unwrap()
    }

    #[test]
    fn transposed_live_coefficients_match_per_row_scan_across_ladder() {
        for k in 1..=3_usize {
            let mut ws = ladder_workspace(k, 0x5eed_u64.wrapping_add(u64::try_from(k).unwrap()));
            if let Some(row) = ws.form.rows.get_mut(1) {
                row.live = false;
            }
            let n = ws.cols.boxes.len();
            let by_col = reduce::parallel_cols::live_row_coefficients_by_column(&ws, n);
            assert_eq!(by_col.len(), n);
            for idx in 0..n {
                let slot = u32::try_from(idx).unwrap();
                let inc = ws.inc.row_inc.get(idx).cloned().unwrap_or_default();
                let scanned: Vec<(usize, i64)> = inc
                    .iter()
                    .filter_map(|&r| {
                        let row = ws.form.rows.get(r)?;
                        if !row.live {
                            return None;
                        }
                        row.terms
                            .iter()
                            .find(|&&(s, _)| s == slot)
                            .map(|&(_, a)| (r, a))
                    })
                    .collect();
                let entries = by_col.get(idx).unwrap();
                let looked_up: Vec<(usize, i64)> = inc
                    .iter()
                    .filter_map(|&r| {
                        let pos = entries.binary_search_by_key(&r, |&(row, _)| row).ok()?;
                        entries.get(pos).copied()
                    })
                    .collect();
                assert_eq!(scanned, looked_up, "k={k} col={idx}");
                assert!(
                    entries
                        .windows(2)
                        .all(|w| w.first().unwrap().0 < w.get(1).unwrap().0)
                );
            }
        }
    }

    #[test]
    fn live_degree_memo_matches_direct_count_and_invalidates_on_rewrite() {
        for k in 1..=3_usize {
            let mut ws = ladder_workspace(k, 0xdec0_u64.wrapping_add(u64::try_from(k).unwrap()));
            let n = ws.cols.boxes.len();
            let mut memo = reduce::subst::LiveDegreeMemo::new();
            for _ in 0..2 {
                for idx in 0..n {
                    let slot = u32::try_from(idx).unwrap();
                    assert_eq!(
                        memo.degree(&ws, idx, slot),
                        reduce::subst::live_degree(&ws, idx, slot)
                    );
                }
            }
            for row in ws.form.rows.iter_mut().step_by(2) {
                row.live = false;
            }
            memo.invalidate();
            for idx in 0..n {
                let slot = u32::try_from(idx).unwrap();
                assert_eq!(
                    memo.degree(&ws, idx, slot),
                    reduce::subst::live_degree(&ws, idx, slot)
                );
            }
        }
    }

    #[test]
    fn merge_parallel_cols_charges_transpose_before_running() {
        let ws_init = ladder_workspace(2, 0xfeed_u64);
        let mut ws = ws_init;
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut frame = clk.push_frame_sub_ticks(1);
        let merged = reduce::parallel_cols::merge_parallel_cols(
            &mut ws,
            space::Acceptance::Every,
            None,
            frame.clock_mut(),
        )
        .expect("ok");
        assert!(!merged);
        assert!(frame.is_expired());
    }

    #[test]
    fn merge_parallel_rows_and_replay_skip_indicator_shadow_rows() {
        let tag = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));
        let mut b = problem::builder::Builder::new();
        let z = b.add_binary().unwrap();
        let x = b.add_integer(0, 10).unwrap();
        let y = b.add_integer(0, 10).unwrap();
        b.add_indicator_domain(
            z,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::If,
            vec![(x, 1), (y, 1)],
            domain::Range::AtMost(5),
            tag(0),
        )
        .unwrap();
        b.objective(vec![(x, 1), (y, 1), (z, 1)]).unwrap();
        let prob = b.build().unwrap();

        let z_slot = u32::try_from(z.slot()).unwrap();
        let x_slot = u32::try_from(x.slot()).unwrap();
        let y_slot = u32::try_from(y.slot()).unwrap();

        for shadow_first in [true, false] {
            let mut clk = test_clock();
            let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
            let shadow_row = working::WorkingRow {
                terms: vec![(z_slot, 15), (x_slot, 1), (y_slot, 1)],
                lower: None,
                upper: Some(20),
                live: true,
                guard: working::Guard::Open,
                origin: tag(0),
                orig_id: None,
                shadow_of_indicator: Some(0),
            };
            let promoted_row = working::WorkingRow {
                terms: vec![(z_slot, 15), (x_slot, 1), (y_slot, 1)],
                lower: None,
                upper: Some(18),
                live: true,
                guard: working::Guard::Open,
                origin: tag(1),
                orig_id: None,
                shadow_of_indicator: None,
            };
            let (shadow_idx, promoted_idx) = if shadow_first {
                let s = ws.push_linear_row(shadow_row);
                let p = ws.push_linear_row(promoted_row);
                (s, p)
            } else {
                let p = ws.push_linear_row(promoted_row);
                let s = ws.push_linear_row(shadow_row);
                (s, p)
            };
            if let Some(ind_mut) = ws.form.indicators.get_mut(0) {
                ind_mut.shadow_row = Some(shadow_idx);
            }

            let mut mclk = test_clock();
            assert!(!reduce::parallel_rows::merge_parallel_rows(&mut ws, None, &mut mclk).unwrap());
            assert!(ws.form.rows.get(shadow_idx).is_some_and(|r| r.live));
            assert!(ws.form.rows.get(promoted_idx).is_some_and(|r| r.live));
            assert_eq!(
                ws.form.rows.get(promoted_idx).and_then(|r| r.upper),
                Some(18),
                "promoted row must retain its tighter bound"
            );
            assert!(ws.log.records.is_empty());

            assert!(
                !reduce::parallel_rows::replay_merge_parallel_rows(
                    &mut ws,
                    shadow_idx,
                    promoted_idx
                )
                .unwrap()
            );
            assert!(
                !reduce::parallel_rows::replay_merge_parallel_rows(
                    &mut ws,
                    promoted_idx,
                    shadow_idx
                )
                .unwrap()
            );
            assert!(ws.form.rows.get(shadow_idx).is_some_and(|r| r.live));
            assert!(ws.form.rows.get(promoted_idx).is_some_and(|r| r.live));
        }
    }

    #[test]
    fn dominated_column_headroom_works_after_out_of_order_row_rewrite() {
        let tag = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_integer(0, 4).expect("x0");
        let x1 = b.add_integer(0, 4).expect("x1");
        let z = b.add_integer(0, 4).expect("z");
        // Row 0 initially omits x1; Row 1 mentions both x0 and x1 without headroom.
        b.add_linear_domain(vec![(x0, 1)], domain::Range::AtMost(3), tag(0))
            .expect("r0");
        b.add_linear_domain(
            vec![(x0, 1), (x1, 1), (z, 1)],
            domain::Range::AtMost(10),
            tag(1),
        )
        .expect("r1");
        // Objective favors x0 (coeff 1) over x1 (coeff 2).
        b.objective(vec![(x0, 1), (x1, 2), (z, 1)]).expect("obj");
        let prob = b.build().expect("prob");

        let mut clk = test_clock();
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        // Rewrite row 0 to `x0 + x1 <= 2`, which proves headroom for x0 over x1 (`x0 + x1 <= 2 < 0 + 4`).
        // Also reverse x1's row_inc manually to confirm dominator_headroom_ok does not assume sorted row_inc.
        ws.replace_row_terms(0, vec![(0, 1), (1, 1)]);
        if let Some(row0) = ws.form.rows.get_mut(0) {
            row0.upper = Some(2);
        }
        if let Some(inc) = ws.inc.row_inc.get_mut(x1.slot()) {
            inc.reverse();
        }

        assert!(
            reduce::dominance::fix_dominated_cols_with_policy(
                &mut ws,
                space::Acceptance::Every,
                policy::Switch::Off,
                false,
                None,
                &mut clk,
            )
            .expect("dominance"),
            "x1 should be dominated and fixed to 0 even when row_inc order was reversed"
        );
        assert_eq!(ws.fixed_value(1), Some(0));
    }

    #[test]
    fn rescale_parallel_sides_rejects_neg_and_mul_overflow() {
        // Unchecked negation of i128::MIN when flipping sign must abort cleanly.
        assert_eq!(
            super::parallel_rows::rescale_parallel_sides(Some(i128::MIN), None, false, 1, 1),
            None
        );
        assert_eq!(
            super::parallel_rows::rescale_parallel_sides(None, Some(i128::MIN), false, 1, 1),
            None
        );
        // Product overflows i128 even though i128::MIN is divisible by 4; must return None.
        let half_min_minus_1 = (i128::MIN / 2) - 1;
        assert_eq!(half_min_minus_1.saturating_mul(2) % 4, 0);
        assert_eq!(
            super::parallel_rows::rescale_parallel_sides(Some(half_min_minus_1), None, true, 2, 4),
            None
        );
        // Exact non-overflowing rescale still succeeds.
        assert_eq!(
            super::parallel_rows::rescale_parallel_sides(Some(-6), Some(12), false, 2, 3),
            Some((Some(-8), Some(4)))
        );
    }
}
