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
