use std::collections::BTreeSet;

use milp_core::check;
use milp_core::domain;
use milp_core::model::{builder, column, level, problem, row, tie};
use milp_core::space::{acceptor, point};
use milp_exact::number;
use milp_presolve::{outcome, primal, replay, settings};

fn check_rational_with_indicators(
    mip: &problem::MipProblem,
    values: &[number::Rational],
) -> Result<Vec<number::Rational>, String> {
    let levels = check::check_problem(mip, values, check::CheckMode::Integral)
        .map_err(|err| format!("check_problem violation: {err:?}"))?;
    let zero = number::Rational::zero();
    let one = number::Rational::one();
    for ind in mip.indicators().records() {
        let lit_val = values
            .get(ind.literal().slot())
            .ok_or_else(|| "missing indicator literal value".to_string())?;
        let forced_val = values
            .get(ind.forced().slot())
            .ok_or_else(|| "missing indicator forced value".to_string())?;
        if *lit_val == one && *forced_val > zero {
            return Err(format!(
                "indicator violated at col {:?}=1: forced {:?}={forced_val} > 0",
                ind.literal(),
                ind.forced()
            ));
        }
    }

    Ok(levels)
}

fn brute_force_lex_optimum(mip: &problem::MipProblem) -> Option<(Vec<i64>, Vec<number::Rational>)> {
    let ranges: Vec<Vec<i64>> = mip
        .columns()
        .iter()
        .map(|(_, col)| {
            let b = col.domain_bounds();
            let span = b.upper().saturating_sub(b.lower()).saturating_add(1);
            if span <= 0 || span > 200 {
                return None;
            }
            Some((b.lower()..=b.upper()).collect())
        })
        .collect::<Option<Vec<_>>>()?;
    let total_points: usize = ranges
        .iter()
        .try_fold(1_usize, |acc, r| acc.checked_mul(r.len()))?;
    if total_points > 50_000 {
        return None;
    }

    let mut best_pt: Option<Vec<i64>> = None;
    let mut best_vals: Option<Vec<number::Rational>> = None;
    for mut combo in 0..total_points {
        let mut pt = Vec::with_capacity(ranges.len());
        for col_vals in &ranges {
            let len = col_vals.len();
            pt.push(*col_vals.get(combo % len)?);
            combo /= len;
        }
        let rat: Vec<number::Rational> = pt.iter().copied().map(number::Rational::from).collect();
        let Ok(vals) = check_rational_with_indicators(mip, &rat) else {
            continue;
        };
        if best_vals.as_ref().is_none_or(|b| &vals < b) {
            best_vals = Some(vals);
            best_pt = Some(pt);
        }
    }

    best_pt.zip(best_vals)
}

fn verify_bare_vs_presolved(
    mip: &problem::MipProblem,
    accept: acceptor::Acceptance,
) -> Result<outcome::Outcome, Box<dyn std::error::Error>> {
    let orig_opt = brute_force_lex_optimum(mip);
    let out = primal::Presolve::run(
        mip,
        settings::Settings::strengthened(),
        &primal::NoHold::new(),
        accept,
    );
    match &out {
        outcome::Outcome::Reduced(reduced) => {
            let red_opt = brute_force_lex_optimum(reduced.problem());
            match (&orig_opt, &red_opt) {
                (Some((_op, orig_vals)), Some((rp, _red_vals))) => {
                    let red_pt = point::Point::new(rp.clone());
                    let uncrushed = reduced
                        .postsolve()
                        .try_uncrush(&red_pt)
                        .ok_or("try_uncrush failed")?;
                    let rat_orig: Vec<number::Rational> = uncrushed
                        .values()
                        .iter()
                        .copied()
                        .map(number::Rational::from)
                        .collect();
                    let lifted_vals = check_rational_with_indicators(mip, &rat_orig)?;
                    assert_eq!(&lifted_vals, orig_vals);

                    let rat_red: Vec<number::Rational> =
                        rp.iter().copied().map(number::Rational::from).collect();
                    let uncrushed_rat = reduced
                        .postsolve()
                        .uncrush_rational(&rat_red)
                        .ok_or("uncrush_rational returned None")?;
                    let lifted_rat_vals = check_rational_with_indicators(mip, &uncrushed_rat)?;
                    assert_eq!(&lifted_rat_vals, orig_vals);
                }
                (None, None) => {}
                _ => {
                    return Err(format!(
                        "feasibility mismatch: orig={orig_opt:?}, red={red_opt:?}"
                    )
                    .into());
                }
            }
        }
        outcome::Outcome::Infeasible(inf) => {
            assert!(
                orig_opt.is_none(),
                "feasible model proven infeasible: {orig_opt:?}"
            );
            assert!(replay::check(mip, inf.records(), &inf.contradiction()));
            assert!(replay::check(mip, inf.chain(), &inf.contradiction()));
        }
        outcome::Outcome::Unchanged(_) => {}
        other => return Err(format!("unexpected outcome: {other:?}").into()),
    }

    Ok(out)
}

#[test]
fn fixed_indicator_triggers_promote_or_eliminate_cleanly() -> Result<(), Box<dyn std::error::Error>>
{
    // 1. Trigger fixed ON (`b >= 1`): forces `x <= 0`, removes `b` and `ind_row`.
    let mut pb_on = builder::Builder::new();
    let b = pb_on.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let x = pb_on.column_domain(domain::Bounds::new(-2, 8)?, column::Integrality::Integer)?;
    let y = pb_on.column_domain(domain::Bounds::new(0, 4)?, column::Integrality::Integer)?;
    let tag = row::Tag::new(100);
    pb_on.row_domain(
        vec![(b, 1)],
        domain::Range::AtLeast(1),
        row::Origin::Model(tag),
    )?;
    let ind_row = pb_on.row_domain(
        vec![(x, 1), (b, 8)],
        domain::Range::AtMost(8),
        row::Origin::Model(tag),
    )?;
    pb_on.indicator(b, x, ind_row)?;
    pb_on.row_domain(
        vec![(x, 1), (y, 1)],
        domain::Range::AtLeast(1),
        row::Origin::Model(tag),
    )?;
    pb_on.objective(vec![(x, -3), (y, 2)])?;
    let mip_on = pb_on.build();
    let out_on = verify_bare_vs_presolved(&mip_on, acceptor::Acceptance::Every)?;
    let outcome::Outcome::Reduced(red_on) = out_on else {
        return Err("expected fixed-ON indicator problem to reduce".into());
    };
    assert!(red_on.problem().indicators().records().is_empty());

    // 2. Trigger fixed OFF (`b <= 0`): deletes redundant indicator & lets `x` reach upper `8`.
    let mut pb_off = builder::Builder::new();
    let b0 = pb_off.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let x0 = pb_off.column_domain(domain::Bounds::new(0, 8)?, column::Integrality::Integer)?;
    let y0 = pb_off.column_domain(domain::Bounds::new(0, 5)?, column::Integrality::Integer)?;
    pb_off.row_domain(
        vec![(b0, 1)],
        domain::Range::AtMost(0),
        row::Origin::Model(tag),
    )?;
    let ind_row0 = pb_off.row_domain(
        vec![(x0, 1), (b0, 8)],
        domain::Range::AtMost(8),
        row::Origin::Model(tag),
    )?;
    pb_off.indicator(b0, x0, ind_row0)?;
    pb_off.row_domain(
        vec![(x0, 1), (y0, -1)],
        domain::Range::AtMost(6),
        row::Origin::Model(tag),
    )?;
    pb_off.objective(vec![(x0, -4), (y0, 1)])?;
    let mip_off = pb_off.build();
    let out_off = verify_bare_vs_presolved(&mip_off, acceptor::Acceptance::Every)?;
    let outcome::Outcome::Reduced(red_off) = out_off else {
        return Err("expected fixed-OFF indicator problem to reduce".into());
    };
    assert!(red_off.problem().indicators().records().is_empty());

    Ok(())
}

#[test]
fn payload_bounds_contradict_or_satisfy_indicator_with_exact_replay()
-> Result<(), Box<dyn std::error::Error>> {
    let tag = row::Tag::new(101);

    // Payload `x >= 2` (`x in [2, 6]`) contradicts `b == 1 => x <= 0`, forcing `b = 0`.
    let mut pb_force_zero = builder::Builder::new();
    let b =
        pb_force_zero.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let x =
        pb_force_zero.column_domain(domain::Bounds::new(2, 6)?, column::Integrality::Integer)?;
    let z =
        pb_force_zero.column_domain(domain::Bounds::new(0, 4)?, column::Integrality::Integer)?;
    let ind_row = pb_force_zero.row_domain(
        vec![(x, 1), (b, 6)],
        domain::Range::AtMost(6),
        row::Origin::Model(tag),
    )?;
    pb_force_zero.indicator(b, x, ind_row)?;
    pb_force_zero.row_domain(
        vec![(x, 1), (z, 1)],
        domain::Range::AtMost(5),
        row::Origin::Model(tag),
    )?;
    pb_force_zero.objective(vec![(b, -10), (x, 1), (z, -2)])?;
    let mip_force_zero = pb_force_zero.build();
    let out_fz = verify_bare_vs_presolved(&mip_force_zero, acceptor::Acceptance::Every)?;
    let outcome::Outcome::Reduced(red_fz) = out_fz else {
        return Err("expected contradicting payload to reduce".into());
    };
    assert!(red_fz.problem().indicators().records().is_empty());

    // Combined with `b = 1`: must prove Infeasible and pass both full & chain replay.
    let mut pb_inf = builder::Builder::new();
    let bi = pb_inf.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let xi = pb_inf.column_domain(domain::Bounds::new(2, 6)?, column::Integrality::Integer)?;
    let yi = pb_inf.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let ind_inf = pb_inf.row_domain(
        vec![(xi, 1), (bi, 6)],
        domain::Range::AtMost(6),
        row::Origin::Model(tag),
    )?;
    pb_inf.indicator(bi, xi, ind_inf)?;
    pb_inf.row_domain(
        vec![(bi, 1), (yi, -1)],
        domain::Range::AtLeast(1),
        row::Origin::Model(tag),
    )?;
    pb_inf.objective(vec![(bi, 1), (xi, 1), (yi, 1)])?;
    let mip_inf = pb_inf.build();
    let out_inf = verify_bare_vs_presolved(&mip_inf, acceptor::Acceptance::Every)?;
    assert!(matches!(out_inf, outcome::Outcome::Infeasible(_)));

    Ok(())
}

#[test]
fn big_m_coefficient_tightening_preserves_live_indicator() -> Result<(), Box<dyn std::error::Error>>
{
    // `x in [0, 100]` with indicator `x + 100 * b <= 100`, plus coupling `x + 2 * z <= 12` (`z >= 0`)
    // and `x - z >= 1`. `Activity` shrinks `x <= 12`, indicator big-M shrinks `100 -> 12`, and
    // `emit` remaps the live indicator onto `(red_b, red_x, red_row)` cleanly without identity fallback.
    let mut pb = builder::Builder::new();
    let b = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let x = pb.column_domain(domain::Bounds::new(0, 100)?, column::Integrality::Integer)?;
    let z = pb.column_domain(domain::Bounds::new(0, 10)?, column::Integrality::Integer)?;
    let tag = row::Tag::new(102);
    let ind_row = pb.row_domain(
        vec![(x, 1), (b, 100)],
        domain::Range::AtMost(100),
        row::Origin::Model(tag),
    )?;
    pb.indicator(b, x, ind_row)?;
    pb.row_domain(
        vec![(x, 1), (z, 2)],
        domain::Range::AtMost(12),
        row::Origin::Model(tag),
    )?;
    pb.row_domain(
        vec![(b, 2), (z, 1)],
        domain::Range::AtLeast(2),
        row::Origin::Model(tag),
    )?;
    pb.objective(vec![(b, 5), (x, -3), (z, 1)])?;
    let mip = pb.build();

    let out = verify_bare_vs_presolved(&mip, acceptor::Acceptance::Refusing)?;
    let outcome::Outcome::Reduced(red) = out else {
        return Err("expected big-M tightening reduction".into());
    };
    assert_eq!(red.problem().indicators().records().len(), 1);
    let red_ind = red.problem().indicators().records().first().ok_or("ind")?;
    let red_row = red
        .problem()
        .rows()
        .get(red_ind.row())
        .ok_or("missing emitted indicator row")?;
    let domain::Range::AtMost(rhs) = red_row.domain_range() else {
        return Err("expected AtMost emitted indicator row".into());
    };
    assert!(rhs <= 12, "expected tightened big-M <= 12, got {rhs}");

    Ok(())
}

#[test]
fn complemented_literal_substitution_unlocks_vubs_and_rational_uncrush()
-> Result<(), Box<dyn std::error::Error>> {
    // Mirrors `y + y_off == 1` paired with `x + 8 * y_off <= 8` and `indicator(y_off, x, ind_row)`.
    let mut pb = builder::Builder::new();
    let y = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let y_off = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let x = pb.column_domain(domain::Bounds::new(0, 8)?, column::Integrality::Integer)?;
    let y2 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let tag = row::Tag::new(103);
    pb.row_domain(
        vec![(y, 1), (y_off, 1)],
        domain::Range::Equal(1),
        row::Origin::Model(tag),
    )?;
    let ind_row = pb.row_domain(
        vec![(x, 1), (y_off, 8)],
        domain::Range::AtMost(8),
        row::Origin::Model(tag),
    )?;
    pb.indicator(y_off, x, ind_row)?;
    pb.row_domain(
        vec![(x, 1), (y2, 3)],
        domain::Range::AtMost(9),
        row::Origin::Model(tag),
    )?;
    pb.row_domain(
        vec![(y, 1), (y2, 1)],
        domain::Range::AtLeast(1),
        row::Origin::Model(tag),
    )?;
    pb.objective(vec![(y, 6), (x, -2), (y2, 4)])?;
    let mip = pb.build();

    let out = verify_bare_vs_presolved(&mip, acceptor::Acceptance::Every)?;
    let outcome::Outcome::Reduced(red) = out else {
        return Err("expected complemented indicator problem to reduce".into());
    };
    assert!(
        matches!(
            red.postsolve().status(y_off),
            Some(milp_presolve::postsolve::Fate::Substituted(_))
        ) || matches!(
            red.postsolve().status(y),
            Some(milp_presolve::postsolve::Fate::Substituted(_))
        ),
        "complemented literal or partner must substitute instead of getting pinned Aside/Kept"
    );
    assert!(
        !red.structure().vubs.iter().collect::<Vec<_>>().is_empty(),
        "expected VUB extracted after complemented indicator rewriting"
    );

    Ok(())
}

#[test]
fn complementary_binary_pairs_tighten_eliminate_branch_and_prove_infeasible()
-> Result<(), Box<dyn std::error::Error>> {
    let tag = row::Tag::new(104);

    // 1. Complementary upper bounds:
    // `b = 0 => x <= 5` (`x - 100 b <= 5`) and `b = 1 => x <= 8` (`x + 100 b <= 108`) with `x in [0, 15]`.
    // Presolve tightens global `x <= 8`, drops `r2`, and tightens `r1` coefficient.
    let mut pb_tight = builder::Builder::new();
    let b = pb_tight.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let x = pb_tight.column_domain(domain::Bounds::new(0, 15)?, column::Integrality::Integer)?;
    let z = pb_tight.column_domain(domain::Bounds::new(0, 10)?, column::Integrality::Integer)?;
    pb_tight.row_domain(
        vec![(x, 1), (b, -100)],
        domain::Range::AtMost(5),
        row::Origin::Model(tag),
    )?;
    pb_tight.row_domain(
        vec![(x, 1), (b, 100)],
        domain::Range::AtMost(108),
        row::Origin::Model(tag),
    )?;
    pb_tight.row_domain(
        vec![(x, 1), (z, 1)],
        domain::Range::AtLeast(6),
        row::Origin::Model(tag),
    )?;
    pb_tight.objective(vec![(b, 3), (x, -2), (z, 1)])?;
    let mip_tight = pb_tight.build();
    let out_tight = verify_bare_vs_presolved(&mip_tight, acceptor::Acceptance::Refusing)?;
    let outcome::Outcome::Reduced(red_tight) = out_tight else {
        return Err("expected complementary pair to reduce".into());
    };
    let red_x = match red_tight.postsolve().status(x) {
        Some(milp_presolve::postsolve::Fate::Kept(k)) => k,
        _ => return Err("expected x kept under Acceptance::Refusing".into()),
    };
    assert!(
        red_tight
            .problem()
            .columns()
            .get(red_x)
            .ok_or("x")?
            .domain_bounds()
            .upper()
            <= 8
    );

    // 2. One infeasible binary branch (`b = 0 => x <= 2` and `b = 0 => x >= 5`): forces `b = 1`.
    let mut pb_branch = builder::Builder::new();
    let bb = pb_branch.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let xb = pb_branch.column_domain(domain::Bounds::new(0, 12)?, column::Integrality::Integer)?;
    let zb = pb_branch.column_domain(domain::Bounds::new(0, 6)?, column::Integrality::Integer)?;
    pb_branch.row_domain(
        vec![(xb, 1), (bb, -100)],
        domain::Range::AtMost(2),
        row::Origin::Model(tag),
    )?;
    pb_branch.row_domain(
        vec![(xb, 1), (bb, 100)],
        domain::Range::AtLeast(5),
        row::Origin::Model(tag),
    )?;
    pb_branch.row_domain(
        vec![(xb, 1), (zb, 1)],
        domain::Range::AtLeast(4),
        row::Origin::Model(tag),
    )?;
    pb_branch.objective(vec![(bb, 10), (xb, -1), (zb, 2)])?;
    let mip_branch = pb_branch.build();
    let out_branch = verify_bare_vs_presolved(&mip_branch, acceptor::Acceptance::Every)?;
    assert!(matches!(out_branch, outcome::Outcome::Reduced(_)));

    // 3. Both `b = 0` (`5 <= x <= 2`) and `b = 1` (`5 <= x <= 2` via contradictory slopes) empty:
    // proves global infeasibility cleanly with replay & dependency chain verification.
    let mut pb_inf = builder::Builder::new();
    let bi = pb_inf.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let xi = pb_inf.column_domain(domain::Bounds::new(0, 20)?, column::Integrality::Integer)?;
    pb_inf.row_domain(
        vec![(xi, 1), (bi, -3)],
        domain::Range::AtMost(2),
        row::Origin::Model(tag),
    )?;
    pb_inf.row_domain(
        vec![(xi, 1), (bi, -3)],
        domain::Range::AtLeast(5),
        row::Origin::Model(tag),
    )?;
    pb_inf.objective(vec![(bi, 1), (xi, 1)])?;
    let mip_inf = pb_inf.build();
    let out_inf = verify_bare_vs_presolved(&mip_inf, acceptor::Acceptance::Every)?;
    assert!(matches!(out_inf, outcome::Outcome::Infeasible(_)));

    // 4. Two-sided single integer row with one impossible branch: `2*x + 3*b == 4` => `b = 0, x = 2`.
    let mut pb_int_eq = builder::Builder::new();
    let bq = pb_int_eq.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let xq = pb_int_eq.column_domain(domain::Bounds::new(0, 5)?, column::Integrality::Integer)?;
    pb_int_eq.row_domain(
        vec![(xq, 2), (bq, 3)],
        domain::Range::Equal(4),
        row::Origin::Model(tag),
    )?;
    pb_int_eq.objective(vec![(bq, -5), (xq, 1)])?;
    let mip_int_eq = pb_int_eq.build();
    verify_bare_vs_presolved(&mip_int_eq, acceptor::Acceptance::Every)?;

    Ok(())
}

#[test]
fn multilevel_indicator_and_tie_order_preserve_exact_rational_lex_optimum()
-> Result<(), Box<dyn std::error::Error>> {
    let mut pb = builder::Builder::new();
    let y0 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let y0_off = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let y1 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let x0 = pb.column_domain(domain::Bounds::new(0, 6)?, column::Integrality::Integer)?;
    let x1 = pb.column_domain(domain::Bounds::new(0, 6)?, column::Integrality::Integer)?;
    let tag = row::Tag::new(105);

    pb.row_domain(
        vec![(y0, 1), (y0_off, 1)],
        domain::Range::Equal(1),
        row::Origin::Model(tag),
    )?;
    let ind0 = pb.row_domain(
        vec![(x0, 1), (y0_off, 6)],
        domain::Range::AtMost(6),
        row::Origin::Model(tag),
    )?;
    pb.indicator(y0_off, x0, ind0)?;
    let ind1 = pb.row_domain(
        vec![(x1, 1), (y1, 6)],
        domain::Range::AtMost(6),
        row::Origin::Model(tag),
    )?;
    pb.indicator(y1, x1, ind1)?;
    pb.row_domain(
        vec![(x0, 1), (x1, 1)],
        domain::Range::AtLeast(4),
        row::Origin::Model(tag),
    )?;

    let o0 = pb.objective(vec![(y0, 4), (y1, -2)])?;
    let o1 = pb.objective(vec![(x0, -2), (x1, -1)])?;
    pb.level(level::Level::new(
        o0,
        0,
        None,
        level::Rule::Exact,
        None,
        level::Position::Earlier,
    ))?;
    pb.level(level::Level::new(
        o1,
        0,
        None,
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))?;
    pb.tie(tie::Entry::new(tie::Coordinate::new(0), y0, 1))?;
    let mip = pb.build();

    let out = verify_bare_vs_presolved(&mip, acceptor::Acceptance::Every)?;
    let outcome::Outcome::Reduced(red) = out else {
        return Err("expected multi-level indicator model to reduce".into());
    };
    let kept_orig_rows: BTreeSet<u32> = (0..u32::try_from(mip.rows().len()).unwrap_or(0))
        .filter(|&r| {
            matches!(
                red.postsolve().row(row::Id::new(r)),
                Some(milp_presolve::postsolve::RowFate::Kept { .. })
            )
        })
        .collect();
    assert!(!kept_orig_rows.is_empty());

    Ok(())
}

#[test]
fn dual_fix_respects_indicator_direction_and_acceptance() -> Result<(), Box<dyn std::error::Error>>
{
    // `b in {0, 1}` with `x + 8 * b <= 8` (`b == 1 => x <= 0`) and `x >= 1` implied if `y = 0`:
    // `cost(b) = -10` pulls `b -> 1` and `cost(x) = +1`, `cost(y) = +3`.
    // Indicator row gives `b` and `x` upward locks (`up >= 1`), preventing unsafe `b = 1` dual fix
    // while allowing optimal exact reduction (`b = 1` at `x = 0` vs `y`).
    let mut pb = builder::Builder::new();
    let b = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let x = pb.column_domain(domain::Bounds::new(0, 8)?, column::Integrality::Integer)?;
    let y = pb.column_domain(domain::Bounds::new(0, 2)?, column::Integrality::Integer)?;
    let tag = row::Tag::new(106);
    let ind_row = pb.row_domain(
        vec![(x, 1), (b, 8)],
        domain::Range::AtMost(8),
        row::Origin::Model(tag),
    )?;
    pb.indicator(b, x, ind_row)?;
    pb.row_domain(
        vec![(x, 1), (y, 1)],
        domain::Range::AtLeast(1),
        row::Origin::Model(tag),
    )?;
    pb.objective(vec![(b, -10), (x, 1), (y, 3)])?;
    let mip = pb.build();

    let out_every = verify_bare_vs_presolved(&mip, acceptor::Acceptance::Every)?;
    let out_refusing = verify_bare_vs_presolved(&mip, acceptor::Acceptance::Refusing)?;
    if let outcome::Outcome::Reduced(red_refusing) = out_refusing {
        assert!(red_refusing.postsolve().keeps_every_point());
    }
    assert!(!matches!(out_every, outcome::Outcome::Infeasible(_)));

    Ok(())
}

#[test]
fn disjunctive_covering_b_zero_fixes_b_one_and_promotes_opposite_indicator()
-> Result<(), Box<dyn std::error::Error>> {
    // Triangle cover on 3 partition rows with 3 facility binaries u0, u1, u2:
    //   p0: x00 + x10 == 1,  p1: x01 + x21 == 1,  p2: x12 + x22 == 1
    //   x_{g,p} <= u_g
    // When b == 0 (via b + b_off == 1 and WorkingIndicator b_off == 1 => excess <= 0):
    //   u0 + u1 + u2 - excess <= 1  becomes  sum u_g <= 1, which cannot cover p0..p2.
    // Hence presolve proves b = 1, b_off = 0, and promotes the opposite indicator (b == 1 => z <= 0).
    let mut pb = builder::Builder::new();
    let b = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let b_off = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let excess = pb.column_domain(domain::Bounds::new(0, 2)?, column::Integrality::Integer)?;
    let z = pb.column_domain(domain::Bounds::new(0, 2)?, column::Integrality::Integer)?;
    let u0 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let u1 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let u2 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let x00 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let x10 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let x01 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let x21 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let x12 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let x22 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;

    let tag = row::Tag::new(201);
    pb.row_domain(
        vec![(b, 1), (b_off, 1)],
        domain::Range::Equal(1),
        row::Origin::Model(tag),
    )?;
    pb.row_domain(
        vec![(u0, 1), (u1, 1), (u2, 1), (excess, -1)],
        domain::Range::AtMost(1),
        row::Origin::Model(tag),
    )?;
    let ind_row = pb.row_domain(
        vec![(excess, 1), (b_off, 2)],
        domain::Range::AtMost(2),
        row::Origin::Model(tag),
    )?;
    pb.indicator(b_off, excess, ind_row)?;

    let opp_ind = pb.row_domain(
        vec![(z, 1), (b, 2)],
        domain::Range::AtMost(2),
        row::Origin::Model(tag),
    )?;
    pb.indicator(b, z, opp_ind)?;

    for (x, u) in [
        (x00, u0),
        (x10, u1),
        (x01, u0),
        (x21, u2),
        (x12, u1),
        (x22, u2),
    ] {
        pb.row_domain(
            vec![(x, 1), (u, -1)],
            domain::Range::AtMost(0),
            row::Origin::Model(tag),
        )?;
    }
    pb.row_domain(
        vec![(x00, 1), (x10, 1)],
        domain::Range::Equal(1),
        row::Origin::Model(tag),
    )?;
    pb.row_domain(
        vec![(x01, 1), (x21, 1)],
        domain::Range::Equal(1),
        row::Origin::Model(tag),
    )?;
    pb.row_domain(
        vec![(x12, 1), (x22, 1)],
        domain::Range::Equal(1),
        row::Origin::Model(tag),
    )?;

    // Objective prefers b = 0 and z = 2 if allowed, but b = 1 and z = 0 are forced.
    pb.objective(vec![(b, 10), (z, -3), (u0, 1), (u1, 1), (u2, 2)])?;
    let mip = pb.build();

    let out = verify_bare_vs_presolved(&mip, acceptor::Acceptance::Every)?;
    let outcome::Outcome::Reduced(red) = out else {
        return Err("expected reduced outcome for b == 0 disjunctive cover".into());
    };
    let reduced_opt = brute_force_lex_optimum(red.problem()).ok_or("missing reduced optimum")?;
    let red_pt = point::Point::new(reduced_opt.0);
    let uncrushed = red
        .postsolve()
        .try_uncrush(&red_pt)
        .ok_or("uncrush failed")?;
    assert_eq!(uncrushed.values().get(b.slot()).copied(), Some(1));
    assert_eq!(uncrushed.values().get(b_off.slot()).copied(), Some(0));
    assert_eq!(uncrushed.values().get(z.slot()).copied(), Some(0));
    assert_eq!(red.problem().indicators().records().len(), 0);

    Ok(())
}

#[test]
fn disjunctive_covering_b_one_fixes_b_zero() -> Result<(), Box<dyn std::error::Error>> {
    // Direct `b == 1 => excess <= 0` indicator triggering `sum u_g <= 1` against triangle cover.
    let mut pb = builder::Builder::new();
    let b = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let excess = pb.column_domain(domain::Bounds::new(0, 2)?, column::Integrality::Integer)?;
    let u0 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let u1 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let u2 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let x00 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let x10 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let x01 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let x21 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let x12 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let x22 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;

    let tag = row::Tag::new(202);
    pb.row_domain(
        vec![(u0, 1), (u1, 1), (u2, 1), (excess, -1)],
        domain::Range::AtMost(1),
        row::Origin::Model(tag),
    )?;
    let ind_row = pb.row_domain(
        vec![(excess, 1), (b, 2)],
        domain::Range::AtMost(2),
        row::Origin::Model(tag),
    )?;
    pb.indicator(b, excess, ind_row)?;

    for (x, u) in [
        (x00, u0),
        (x10, u1),
        (x01, u0),
        (x21, u2),
        (x12, u1),
        (x22, u2),
    ] {
        pb.row_domain(
            vec![(x, 1), (u, -1)],
            domain::Range::AtMost(0),
            row::Origin::Model(tag),
        )?;
    }
    pb.row_domain(
        vec![(x00, 1), (x10, 1)],
        domain::Range::Equal(1),
        row::Origin::Model(tag),
    )?;
    pb.row_domain(
        vec![(x01, 1), (x21, 1)],
        domain::Range::Equal(1),
        row::Origin::Model(tag),
    )?;
    pb.row_domain(
        vec![(x12, 1), (x22, 1)],
        domain::Range::Equal(1),
        row::Origin::Model(tag),
    )?;

    // Objective rewards b = 1, so presolve must fix b = 0 without losing feasibility or wrong optimum.
    pb.objective(vec![(b, -10), (u0, 1), (u1, 1), (u2, 2)])?;
    let mip = pb.build();

    let out = verify_bare_vs_presolved(&mip, acceptor::Acceptance::Every)?;
    let outcome::Outcome::Reduced(red) = out else {
        return Err("expected reduced outcome for b == 1 disjunctive cover".into());
    };
    let reduced_opt = brute_force_lex_optimum(red.problem()).ok_or("missing reduced optimum")?;
    let red_pt = point::Point::new(reduced_opt.0);
    let uncrushed = red
        .postsolve()
        .try_uncrush(&red_pt)
        .ok_or("uncrush failed")?;
    assert_eq!(uncrushed.values().get(b.slot()).copied(), Some(0));

    Ok(())
}

#[test]
fn disjunctive_covering_negative_cases_preserve_feasible_branch()
-> Result<(), Box<dyn std::error::Error>> {
    let tag = row::Tag::new(203);

    // Case A: Single facility u2 CAN cover all 3 rows, so b == 0 IS feasible!
    {
        let mut pb = builder::Builder::new();
        let b = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
        let b_off = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
        let excess = pb.column_domain(domain::Bounds::new(0, 2)?, column::Integrality::Integer)?;
        let u0 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
        let u1 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
        let u2 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
        let x00 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
        let x20 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
        let x11 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
        let x21 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;

        pb.row_domain(
            vec![(b, 1), (b_off, 1)],
            domain::Range::Equal(1),
            row::Origin::Model(tag),
        )?;
        pb.row_domain(
            vec![(u0, 1), (u1, 1), (u2, 1), (excess, -1)],
            domain::Range::AtMost(1),
            row::Origin::Model(tag),
        )?;
        let ind_row = pb.row_domain(
            vec![(excess, 1), (b_off, 2)],
            domain::Range::AtMost(2),
            row::Origin::Model(tag),
        )?;
        pb.indicator(b_off, excess, ind_row)?;

        for (x, u) in [(x00, u0), (x20, u2), (x11, u1), (x21, u2)] {
            pb.row_domain(
                vec![(x, 1), (u, -1)],
                domain::Range::AtMost(0),
                row::Origin::Model(tag),
            )?;
        }
        pb.row_domain(
            vec![(x00, 1), (x20, 1)],
            domain::Range::Equal(1),
            row::Origin::Model(tag),
        )?;
        pb.row_domain(
            vec![(x11, 1), (x21, 1)],
            domain::Range::Equal(1),
            row::Origin::Model(tag),
        )?;
        pb.objective(vec![(b, 10), (u0, 1), (u1, 1), (u2, 3)])?;
        let mip = pb.build();

        let out = verify_bare_vs_presolved(&mip, acceptor::Acceptance::Every)?;
        assert!(!matches!(out, outcome::Outcome::Infeasible(_)));
        let Some((opt_pt, _)) = brute_force_lex_optimum(&mip) else {
            return Err("expected feasible optimum in Case A".into());
        };
        assert_eq!(opt_pt.get(b.slot()).copied(), Some(0));
    }

    // Case B: No single u_j covers all rows, EXCEPT all u_j == 0 IS feasible via slack column w!
    {
        let mut pb = builder::Builder::new();
        let b = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
        let excess = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
        let u0 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
        let u1 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
        let w = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
        let x0 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
        let x1 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;

        pb.row_domain(
            vec![(u0, 1), (u1, 1), (excess, -1)],
            domain::Range::AtMost(1),
            row::Origin::Model(tag),
        )?;
        let ind_row = pb.row_domain(
            vec![(excess, 1), (b, 1)],
            domain::Range::AtMost(1),
            row::Origin::Model(tag),
        )?;
        pb.indicator(b, excess, ind_row)?;
        pb.row_domain(
            vec![(x0, 1), (u0, -1)],
            domain::Range::AtMost(0),
            row::Origin::Model(tag),
        )?;
        pb.row_domain(
            vec![(x1, 1), (u1, -1)],
            domain::Range::AtMost(0),
            row::Origin::Model(tag),
        )?;
        pb.row_domain(
            vec![(x0, 1), (w, 1)],
            domain::Range::Equal(1),
            row::Origin::Model(tag),
        )?;
        pb.row_domain(
            vec![(x1, 1), (w, 1)],
            domain::Range::Equal(1),
            row::Origin::Model(tag),
        )?;
        pb.objective(vec![(b, -10), (w, 2), (u0, 1), (u1, 1)])?;
        let mip = pb.build();

        let out = verify_bare_vs_presolved(&mip, acceptor::Acceptance::Every)?;
        assert!(!matches!(out, outcome::Outcome::Infeasible(_)));
        let Some((opt_pt, _)) = brute_force_lex_optimum(&mip) else {
            return Err("expected feasible optimum in Case B".into());
        };
        assert_eq!(opt_pt.get(b.slot()).copied(), Some(1));
    }

    Ok(())
}

#[test]
fn cond_card_cover_closes_level0_in_presolve_and_replays_infeasible_variant()
-> Result<(), Box<dyn std::error::Error>> {
    // Mirrors the two-level `cond_card_cover` structure:
    // Level 0 minimizes `v`, with `v + v_off == 1`, `sum u_g - excess <= 1`, and
    // `WorkingIndicator(v_off, excess, ind_row)`.
    // Level 1 minimizes covering costs over x_{g,p}.
    let build_model = |forbid_v_one: bool| -> Result<
        (problem::MipProblem, column::Id, column::Id),
        Box<dyn std::error::Error>,
    > {
        let mut pb = builder::Builder::new();
        let v_hi = i64::from(!forbid_v_one);
        let v = pb.column_domain(domain::Bounds::new(0, v_hi)?, column::Integrality::Integer)?;
        let v_off = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
        let excess = pb.column_domain(domain::Bounds::new(0, 2)?, column::Integrality::Integer)?;
        let u0 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
        let u1 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
        let u2 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
        let x00 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
        let x10 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
        let x01 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
        let x21 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
        let x12 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
        let x22 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;

        let tag = row::Tag::new(204);
        pb.row_domain(
            vec![(v, 1), (v_off, 1)],
            domain::Range::Equal(1),
            row::Origin::Model(tag),
        )?;
        pb.row_domain(
            vec![(u0, 1), (u1, 1), (u2, 1), (excess, -1)],
            domain::Range::AtMost(1),
            row::Origin::Model(tag),
        )?;
        let ind_row = pb.row_domain(
            vec![(excess, 1), (v_off, 2)],
            domain::Range::AtMost(2),
            row::Origin::Model(tag),
        )?;
        pb.indicator(v_off, excess, ind_row)?;
        pb.row_domain(
            vec![(u0, 1), (u1, 1), (u2, 1)],
            domain::Range::AtMost(2),
            row::Origin::Model(tag),
        )?;
        for (x, u) in [
            (x00, u0),
            (x10, u1),
            (x01, u0),
            (x21, u2),
            (x12, u1),
            (x22, u2),
        ] {
            pb.row_domain(
                vec![(x, 1), (u, -1)],
                domain::Range::AtMost(0),
                row::Origin::Model(tag),
            )?;
        }
        pb.row_domain(
            vec![(x00, 1), (x10, 1)],
            domain::Range::Equal(1),
            row::Origin::Model(tag),
        )?;
        pb.row_domain(
            vec![(x01, 1), (x21, 1)],
            domain::Range::Equal(1),
            row::Origin::Model(tag),
        )?;
        pb.row_domain(
            vec![(x12, 1), (x22, 1)],
            domain::Range::Equal(1),
            row::Origin::Model(tag),
        )?;

        let o0 = pb.objective(vec![(v, 1)])?;
        let o1 = pb.objective(vec![
            (x00, 5),
            (x10, 2),
            (x01, 3),
            (x21, 7),
            (x12, 6),
            (x22, 1),
            (u0, 2),
            (u1, 2),
            (u2, 2),
        ])?;
        pb.level(level::Level::new(
            o0,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Earlier,
        ))?;
        pb.level(level::Level::new(
            o1,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))?;
        pb.tie(tie::Entry::new(tie::Coordinate::new(0), v, 1))?;
        Ok((pb.build(), v, v_off))
    };

    // Feasible multi-level instance: Level 0 `v = 1` fixed in presolve!
    let (mip_ok, v, v_off) = build_model(false)?;
    let out_ok = verify_bare_vs_presolved(&mip_ok, acceptor::Acceptance::Every)?;
    let outcome::Outcome::Reduced(red) = out_ok else {
        return Err("expected cond_card_cover-style model to reduce in presolve".into());
    };
    let red_opt = brute_force_lex_optimum(red.problem()).ok_or("expected reduced optimum")?;
    let red_pt = point::Point::new(red_opt.0);
    let uncrushed = red
        .postsolve()
        .try_uncrush(&red_pt)
        .ok_or("expected try_uncrush success")?;
    assert_eq!(uncrushed.values().get(v.slot()).copied(), Some(1));
    assert_eq!(uncrushed.values().get(v_off.slot()).copied(), Some(0));

    // Infeasible variant (`v <= 0`): `v_off = 1` is forced, indicator triggers, replay verifies
    // both `records()` and minimal `chain()`.
    let (mip_inf, _, _) = build_model(true)?;
    let out_inf = verify_bare_vs_presolved(&mip_inf, acceptor::Acceptance::Every)?;
    assert!(matches!(out_inf, outcome::Outcome::Infeasible(_)));

    Ok(())
}

#[test]
fn big_m_linearized_switch_row_refutes_disjunctive_covering_and_replays()
-> Result<(), Box<dyn std::error::Error>> {
    let build = |allow_case0_with_slack: bool| -> Result<
        (problem::MipProblem, column::Id),
        Box<dyn std::error::Error>,
    > {
        let mut pb = builder::Builder::new();
        let v = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
        let u0 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
        let u1 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
        let u2 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
        let x00 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
        let x10 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
        let x01 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
        let x21 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
        let x12 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
        let x22 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;

        let tag = row::Tag::new(205);
        // Linearized form of `v == 0 => u0 + u1 + u2 <= 1` (`indicator: None`).
        pb.row_domain(
            vec![(u0, 1), (u1, 1), (u2, 1), (v, -2)],
            domain::Range::AtMost(1),
            row::Origin::Model(tag),
        )?;
        pb.row_domain(
            vec![(u0, 1), (u1, 1), (u2, 1)],
            domain::Range::AtMost(2),
            row::Origin::Model(tag),
        )?;
        for (x, u) in [
            (x00, u0),
            (x10, u1),
            (x01, u0),
            (x21, u2),
            (x12, u1),
            (x22, u2),
        ] {
            pb.row_domain(
                vec![(x, 1), (u, -1)],
                domain::Range::AtMost(0),
                row::Origin::Model(tag),
            )?;
        }
        let slack_hi = i64::from(allow_case0_with_slack);
        let slack =
            pb.column_domain(domain::Bounds::new(0, slack_hi)?, column::Integrality::Integer)?;
        pb.row_domain(
            vec![(x00, 1), (x10, 1), (slack, 1)],
            domain::Range::Equal(1),
            row::Origin::Model(tag),
        )?;
        pb.row_domain(
            vec![(x01, 1), (x21, 1), (slack, 1)],
            domain::Range::Equal(1),
            row::Origin::Model(tag),
        )?;
        pb.row_domain(
            vec![(x12, 1), (x22, 1), (slack, 1)],
            domain::Range::Equal(1),
            row::Origin::Model(tag),
        )?;
        pb.objective(vec![(v, 10), (slack, 5), (u0, 1), (u1, 1), (u2, 1)])?;
        Ok((pb.build(), v))
    };

    // Unconditional covering (`slack == 0`): probing `v = 0` refutes the big-M AtMostOne row
    // and fixes `v = 1` in presolve (`replay::check` verified by `verify_bare_vs_presolved`).
    let (mip_refute, v_refute) = build(false)?;
    let out_refute = verify_bare_vs_presolved(&mip_refute, acceptor::Acceptance::Every)?;
    let outcome::Outcome::Reduced(red) = out_refute else {
        return Err("expected big-M switch refutation to reduce in presolve".into());
    };
    let red_opt = brute_force_lex_optimum(red.problem()).ok_or("expected reduced optimum")?;
    let red_pt = point::Point::new(red_opt.0);
    let uncrushed = red
        .postsolve()
        .try_uncrush(&red_pt)
        .ok_or("expected uncrush success")?;
    assert_eq!(uncrushed.values().get(v_refute.slot()).copied(), Some(1));

    // Negative guard (`slack in {0, 1}`): setting all `u_g = 0` and `slack = 1` satisfies
    // covering rows, so `v = 0` must NOT be falsely refuted.
    let (mip_feas, v_feas) = build(true)?;
    let _ = verify_bare_vs_presolved(&mip_feas, acceptor::Acceptance::Every)?;
    let (opt_pt, _) = brute_force_lex_optimum(&mip_feas).ok_or("expected feasible optimum")?;
    assert_eq!(opt_pt.get(v_feas.slot()).copied(), Some(0));

    Ok(())
}
