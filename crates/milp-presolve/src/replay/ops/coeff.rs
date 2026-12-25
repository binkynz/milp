//! Coefficient-tightening record replay helpers for linear rows and indicators.

use milp_core::{clock, domain, problem};

use super::super as replay;
use super::super::super::{clique, indicator_shadow, math, working};

struct TightenedRowPayload {
    terms: Vec<(u32, i64)>,
    lower: Option<i128>,
    upper: Option<i128>,
    old_coeff: i64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TightenScope {
    GeneralInt,
    UnitSpan,
}

fn compute_tightened_coeff_bounds(
    ws: &working::Working,
    terms: &[(u32, i64)],
    lower: Option<i128>,
    upper: Option<i128>,
    col_slot: u32,
    new_coeff: i64,
    scope: TightenScope,
) -> Option<TightenedRowPayload> {
    if lower.is_none() == upper.is_none() {
        return None;
    }
    let &(_, old_a) = terms.iter().find(|&&(s, c)| s == col_slot && c != 0)?;
    if old_a == new_coeff || new_coeff == 0 || !domain::Coefficient::admits(i128::from(new_coeff)) {
        return None;
    }
    let col_idx = usize::try_from(col_slot).ok()?;
    match scope {
        TightenScope::UnitSpan => {
            if !math::RowMath::is_unit_span_integer(
                col_idx,
                &ws.cols.boxes,
                &ws.cols.opens,
                &ws.cols.kinds,
            ) {
                return None;
            }
        }
        TightenScope::GeneralInt => {
            if ws.cols.kinds.get(col_idx).copied() != Some(problem::column::Integrality::Integer) {
                return None;
            }
        }
    }
    let col_box = ws.cols.boxes.get(col_idx)?;
    let col_open = ws.cols.opens.get(col_idx)?;
    if col_open.both_bounded() && col_box.is_fixed() {
        return None;
    }
    let l = i128::from(col_box.lower());
    let h = i128::from(col_box.upper());
    let (next_lo, next_hi) = match (lower, upper) {
        (None, Some(u)) => {
            let next_u = if old_a > 0 && new_coeff > 0 && new_coeff < old_a {
                if col_open.upper_open {
                    return None;
                }
                let d = i128::from(old_a).checked_sub(i128::from(new_coeff))?;
                d.checked_mul(h).and_then(|s| u.checked_sub(s))
            } else if old_a < 0 && new_coeff < 0 && new_coeff > old_a {
                if col_open.lower_open {
                    return None;
                }
                let d = i128::from(new_coeff).checked_sub(i128::from(old_a))?;
                d.checked_mul(l).and_then(|s| u.checked_add(s))
            } else {
                None
            };
            let nu = next_u.filter(|&v| math::side_fits(v))?;
            (None, Some(nu))
        }
        (Some(lo), None) => {
            let next_l = if old_a < 0 && new_coeff < 0 && new_coeff > old_a {
                if col_open.upper_open {
                    return None;
                }
                let d = i128::from(new_coeff).checked_sub(i128::from(old_a))?;
                d.checked_mul(h).and_then(|s| lo.checked_add(s))
            } else if old_a > 0 && new_coeff > 0 && new_coeff < old_a {
                if col_open.lower_open {
                    return None;
                }
                let d = i128::from(old_a).checked_sub(i128::from(new_coeff))?;
                d.checked_mul(l).and_then(|s| lo.checked_sub(s))
            } else {
                None
            };
            let nl = next_l.filter(|&v| math::side_fits(v))?;
            (Some(nl), None)
        }
        _ => return None,
    };

    let mut next_terms = Vec::with_capacity(terms.len());
    for &(s, c) in terms {
        if s == col_slot {
            next_terms.push((s, new_coeff));
        } else {
            next_terms.push((s, c));
        }
    }
    Some(TightenedRowPayload {
        terms: next_terms,
        lower: next_lo,
        upper: next_hi,
        old_coeff: old_a,
    })
}

fn matches_box_span_tighten(
    ws: &working::Working,
    terms: &[(u32, i64)],
    row_bounds: (Option<i128>, Option<i128>),
    col_slot: u32,
    old_coeff: i64,
    new_coeff: i64,
    scope: TightenScope,
) -> bool {
    let idx = col_slot as usize;
    let (Some(&col_box), Some(&col_open)) = (ws.cols.boxes.get(idx), ws.cols.opens.get(idx)) else {
        return false;
    };
    let Some(span) = math::Span::over(terms, &ws.cols.boxes, &ws.cols.opens) else {
        return false;
    };
    let step = match scope {
        TightenScope::GeneralInt => {
            math::RowMath::try_step_int_tighten(row_bounds, span, col_box, col_open, old_coeff)
        }
        TightenScope::UnitSpan => {
            math::RowMath::try_step_unit_span_tighten(row_bounds, span, col_box.lower(), old_coeff)
        }
    };
    step.is_some_and(|s| s.new_coeff == new_coeff)
}

fn try_apply_coefficient_tightened(
    ws: &mut working::Working,
    r_idx: usize,
    (lower, upper): (Option<i128>, Option<i128>),
    col_slot: u32,
    new_coeff: i64,
    clock: &mut clock::DetClock,
) -> bool {
    let Some(mut row) = ws.form.rows.get(r_idx).cloned() else {
        return false;
    };
    row.lower = lower;
    row.upper = upper;
    let Some(next) = compute_tightened_coeff_bounds(
        ws,
        &row.terms,
        lower,
        upper,
        col_slot,
        new_coeff,
        TightenScope::GeneralInt,
    ) else {
        return false;
    };
    if !matches_box_span_tighten(
        ws,
        &row.terms,
        (lower, upper),
        col_slot,
        next.old_coeff,
        new_coeff,
        TightenScope::GeneralInt,
    ) && !indicator_shadow::matches_indicator_big_m_tighten(ws, &row, col_slot, new_coeff)
        && !clique::coeff::verify_row_coeff_tighten_with_cliques(
            ws, &row, col_slot, new_coeff, clock,
        )
    {
        return false;
    }
    if let Some(row_mut) = ws.form.rows.get_mut(r_idx) {
        row_mut.lower = next.lower;
        row_mut.upper = next.upper;
    }
    ws.replace_row_terms(r_idx, next.terms);
    true
}

pub(super) fn replay_coefficient_tightened(
    ws: &mut working::Working,
    r_idx: usize,
    col_slot: u32,
    new_coeff: i64,
    clock: &mut clock::DetClock,
) -> bool {
    let row_sides = |ws: &working::Working| {
        ws.form
            .rows
            .get(r_idx)
            .filter(|row| super::is_open_linear_row(row))
            .map(|row| (row.lower, row.upper))
    };
    if ws.cols.eliminated.get(col_slot as usize).copied() != Some(false) {
        return false;
    }
    let Some(sides) = row_sides(ws) else {
        return false;
    };
    if try_apply_coefficient_tightened(ws, r_idx, sides, col_slot, new_coeff, clock) {
        return true;
    }
    // Presolve drops a redundant side without logging it. Bounds tightened since then can make
    // both sides redundant, so the log does not say which one went: either drop is exact, and
    // only the side matching the recorded coefficient verifies.
    if let (Some(lo), Some(hi)) = sides
        && let Some(row) = ws.form.rows.get(r_idx)
        && math::Span::over(&row.terms, &ws.cols.boxes, &ws.cols.opens)
            .is_some_and(|span| span.always_satisfied(Some(lo), Some(hi)))
    {
        return [(Some(lo), None), (None, Some(hi))]
            .into_iter()
            .any(|one_sided| {
                try_apply_coefficient_tightened(ws, r_idx, one_sided, col_slot, new_coeff, clock)
            });
    }
    clique::coeff::drop_redundant_row_side(ws, r_idx, clock)
        && row_sides(ws).is_some_and(|dropped| {
            try_apply_coefficient_tightened(ws, r_idx, dropped, col_slot, new_coeff, clock)
        })
}

pub(super) fn replay_indicator_coefficient_tightened(
    ws: &mut working::Working,
    i_idx: usize,
    col_slot: u32,
    new_coeff: i64,
) -> bool {
    let Some(ind) = ws.form.indicators.get(i_idx).cloned() else {
        return false;
    };
    if !ind.live
        || !matches!(ind.mode, problem::constraint::IndicatorMode::If)
        || ws.cols.eliminated.get(col_slot as usize).copied() != Some(false)
    {
        return false;
    }
    let Some(next) = compute_tightened_coeff_bounds(
        ws,
        &ind.terms,
        ind.lower,
        ind.upper,
        col_slot,
        new_coeff,
        TightenScope::UnitSpan,
    ) else {
        return false;
    };
    if !matches_box_span_tighten(
        ws,
        &ind.terms,
        (ind.lower, ind.upper),
        col_slot,
        next.old_coeff,
        new_coeff,
        TightenScope::UnitSpan,
    ) {
        return false;
    }
    if let Some(ind_mut) = ws.form.indicators.get_mut(i_idx) {
        ind_mut.lower = next.lower;
        ind_mut.upper = next.upper;
    }
    ws.replace_indicator_terms(i_idx, next.terms);
    true
}

type ScaledPayload = (Vec<(u32, i64)>, Option<i128>, Option<i128>);

fn match_scaled_payload(
    terms: &[(u32, i64)],
    lower: Option<i128>,
    upper: Option<i128>,
    gcd: u64,
    ws: &working::Working,
) -> Option<ScaledPayload> {
    match math::RowMath::scale_row(
        terms,
        lower,
        upper,
        &ws.cols.boxes,
        &ws.cols.opens,
        &ws.cols.kinds,
    ) {
        math::ScaleResult::Scaled {
            terms,
            lower,
            upper,
            gcd: exact_g,
        } if exact_g == gcd => Some((terms, lower, upper)),
        _ => None,
    }
}

pub(in super::super) fn replay_row_scaled_step(
    ws: &mut working::Working,
    row: problem::constraint::Id,
    gcd: u64,
    idx: usize,
) -> Result<(), replay::ReplayError> {
    if let Some(&r_idx) = ws
        .form
        .orig_row_map
        .get(row.slot())
        .and_then(|o| o.as_ref())
    {
        if !ws.form.rows.get(r_idx).is_some_and(|r| r.live) {
            return Err(replay::ReplayError::InvalidRecord { index: idx });
        }
        let mut scaled = ws
            .form
            .rows
            .get(r_idx)
            .and_then(|r| match_scaled_payload(&r.terms, r.lower, r.upper, gcd, ws));
        if scaled.is_none()
            && matches!(
                ws.fold_linear_row_in_place(r_idx),
                Some(working::BoundUpdate::Updated)
            )
        {
            scaled = ws
                .form
                .rows
                .get(r_idx)
                .and_then(|r| match_scaled_payload(&r.terms, r.lower, r.upper, gcd, ws));
        }
        let Some((terms, lower, upper)) = scaled else {
            return Err(replay::ReplayError::InvalidRecord { index: idx });
        };
        if let Some(dst) = ws.form.rows.get_mut(r_idx) {
            dst.lower = lower;
            dst.upper = upper;
        }
        ws.replace_row_terms(r_idx, terms);
        return Ok(());
    }

    if let Some(i_idx) = ws
        .form
        .indicators
        .iter()
        .position(|ind| ind.live && ind.orig_id == Some(row))
    {
        let Some((terms, lower, upper)) = ws
            .form
            .indicators
            .get(i_idx)
            .and_then(|ind| match_scaled_payload(&ind.terms, ind.lower, ind.upper, gcd, ws))
        else {
            return Err(replay::ReplayError::InvalidRecord { index: idx });
        };
        if let Some(dst) = ws.form.indicators.get_mut(i_idx) {
            dst.lower = lower;
            dst.upper = upper;
        }
        ws.replace_indicator_terms(i_idx, terms);
        return Ok(());
    }

    Err(replay::ReplayError::InvalidRecord { index: idx })
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use milp_core::{clock, domain, problem};

    use super::super::super as replay;
    use super::super::super::super::{math, record, reduce, working};

    fn origin(i: u32) -> problem::constraint::Origin {
        problem::constraint::Origin::Model(problem::constraint::Tag::new(i))
    }

    fn test_clock() -> clock::DetClock {
        clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default())
    }

    proptest! {
        #![proptest_config(milp_testkit::proptest_config(128))]

        #[test]
        fn general_integer_tightening_preserves_set_and_replays(
            lx in -3_i64..=2,
            sx in 1_i64..=4,
            ly in -3_i64..=2,
            sy in 1_i64..=4,
            a in prop_oneof![-8_i64..=-2, 2_i64..=8],
            c in prop_oneof![-6_i64..=-1, 1_i64..=6],
            is_upper in any::<bool>(),
            slack_shift in 0_i64..=8,
        ) {
            let hx = lx + sx;
            let hy = ly + sy;
            let mut b = problem::builder::Builder::new();
            let x = b.add_integer(lx, hx).expect("x");
            let y = b.add_integer(ly, hy).expect("y");
            let bx = domain::Bounds::new(lx, hx).expect("bx");
            let by = domain::Bounds::new(ly, hy).expect("by");
            let opens = [math::Open::default(), math::Open::default()];
            let span = math::Span::over(&[(0, a), (1, c)], &[bx, by], &opens).expect("span");
            let rhs_i128 = if is_upper {
                span.most - i128::from(slack_shift)
            } else {
                span.least + i128::from(slack_shift)
            };
            prop_assume!(rhs_i128 >= span.least && rhs_i128 <= span.most);
            let rhs = i64::try_from(rhs_i128).expect("small box rhs fits i64");
            let range = if is_upper {
                domain::Range::AtMost(rhs)
            } else {
                domain::Range::AtLeast(rhs)
            };
            let r0 = b
                .add_linear_domain(vec![(x, a), (y, c)], range, origin(0))
                .expect("r0");
            b.objective(vec![(x, 1)]).expect("obj");
            let prob = b.build().expect("prob");

            let mut clk = test_clock();
            let mut ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");
            let _ = reduce::tighten_coefficients(&mut ws, None, &mut clk).expect("tighten");

            let row = ws.form.rows.first().expect("row");
            let mut old_set = Vec::new();
            let mut new_set = Vec::new();
            for xv in lx..=hx {
                for yv in ly..=hy {
                    let old_lhs = i128::from(a) * i128::from(xv) + i128::from(c) * i128::from(yv);
                    let old_ok = if is_upper {
                        old_lhs <= i128::from(rhs)
                    } else {
                        old_lhs >= i128::from(rhs)
                    };
                    if old_ok {
                        old_set.push((xv, yv));
                    }
                    let new_lhs: i128 = row
                        .terms
                        .iter()
                        .map(|&(s, coeff)| {
                            let v = if s == 0 { xv } else { yv };
                            i128::from(coeff) * i128::from(v)
                        })
                        .sum();
                    let new_ok = row.lower.is_none_or(|lo| new_lhs >= lo)
                        && row.upper.is_none_or(|hi| new_lhs <= hi);
                    if new_ok {
                        new_set.push((xv, yv));
                    }
                }
            }
            prop_assert_eq!(old_set, new_set);

            let coeff_recs: Vec<_> = ws
                .log
                .records
                .iter()
                .filter(|r| matches!(r, record::Record::CoefficientTightened { row: id, .. } if *id == r0))
                .cloned()
                .collect();
            if !coeff_recs.is_empty() {
                let mut rclk = test_clock();
                let rep = replay::verify_replay(&prob, &coeff_recs, None, &mut rclk)
                    .expect("replay should accept emitted CoefficientTightened records");
                prop_assert_eq!(rep.records_checked, coeff_recs.len());
            }
        }
    }

    #[test]
    fn half_open_covering_row_updates_span_in_o1_and_replays() {
        // 5x + 3y >= 2 with x in [2, +oo) (half-open), y in [0, +oo) (half-open).
        // least = 10, m = 10 + 5 = 15 > 2, d = min(13, 4) = 4 -> x + 3y >= 2 - 4*2 = -6.
        let mut b = problem::builder::Builder::new();
        let x = b
            .add_var(
                problem::scalar::Bounds::at_least(2_i64),
                problem::column::Integrality::Integer,
            )
            .expect("x");
        let y = b
            .add_var(
                problem::scalar::Bounds::<i64>::nonnegative(),
                problem::column::Integrality::Integer,
            )
            .expect("y");
        let r0 = b
            .add_linear_domain(vec![(x, 5), (y, 3)], domain::Range::AtLeast(2), origin(10))
            .expect("r0");
        b.objective(vec![(x, 1)]).expect("obj");
        let prob = b.build().expect("prob");

        let mut clk = test_clock();
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        let row_before = ws.form.rows.first().expect("row");
        let mut span =
            math::Span::over(&row_before.terms, &ws.cols.boxes, &ws.cols.opens).expect("span");
        assert_eq!(span.open_least, 0);
        assert_eq!(span.open_most, 2);
        assert!(span.adjust_term_coeff(
            5,
            1,
            *ws.cols.boxes.first().expect("bx"),
            *ws.cols.opens.first().expect("ox"),
        ));
        assert_eq!(
            span,
            math::Span::over(&[(0, 1), (1, 3)], &ws.cols.boxes, &ws.cols.opens).expect("ref span")
        );
        // Changing sign on a half-open column must decline O(1) adjustment.
        assert!(!span.adjust_term_coeff(
            1,
            -1,
            *ws.cols.boxes.first().expect("bx"),
            *ws.cols.opens.first().expect("ox"),
        ));

        let _ = reduce::tighten_coefficients(&mut ws, None, &mut clk).expect("tighten");
        let coeff_recs: Vec<_> = ws
            .log
            .records
            .iter()
            .filter(
                |r| matches!(r, record::Record::CoefficientTightened { row: id, .. } if *id == r0),
            )
            .cloned()
            .collect();
        assert!(!coeff_recs.is_empty());
        let mut rclk = test_clock();
        let rep = replay::verify_replay(&prob, &coeff_recs, None, &mut rclk)
            .expect("half-open replay should succeed");
        assert_eq!(rep.records_checked, coeff_recs.len());
    }

    #[test]
    fn replay_rejects_continuous_and_non_unit_span_indicator_tightening() {
        let mut b = problem::builder::Builder::new();
        let trig = b.add_binary().expect("trig");
        let n = b.add_integer(0, 3).expect("n");
        let c = b.add_continuous(0, 3).expect("c");
        let y = b.add_integer(0, 2).expect("y");
        let r_cont = b
            .add_linear_domain(vec![(c, 5), (y, 3)], domain::Range::AtMost(18), origin(20))
            .expect("r_cont");
        let r_ind = b
            .add_indicator(
                trig,
                problem::constraint::ActiveOn::One,
                problem::constraint::IndicatorMode::If,
                vec![(n, 5), (y, 3)],
                problem::scalar::LinearRange::le(18),
                origin(21),
            )
            .expect("r_ind");
        b.objective(vec![(n, 1)]).expect("obj");
        let prob = b.build().expect("prob");

        for bad in [
            record::Record::CoefficientTightened {
                row: r_cont,
                column: c,
                coeff: 3,
            },
            record::Record::CoefficientTightened {
                row: r_ind,
                column: n,
                coeff: 3,
            },
        ] {
            let mut rclk = test_clock();
            assert!(matches!(
                replay::verify_replay(&prob, std::slice::from_ref(&bad), None, &mut rclk),
                Err(replay::ReplayError::InvalidRecord { index: 0 })
            ));
        }
    }
}
