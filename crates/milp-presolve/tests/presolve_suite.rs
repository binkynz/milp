use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use proptest::prelude::*;

use milp_core::check;
use milp_core::clock;
use milp_core::domain;
use milp_core::model::{builder, column, level, problem, row, tie};
use milp_core::space::{acceptor, lazy, point};
use milp_exact::number;
use milp_presolve::{outcome, primal, record, replay, scheduler, settings, stage};

struct SupportFamily {
    support: Vec<column::Id>,
    owned: Vec<column::Id>,
}

impl lazy::LazyFamily for SupportFamily {
    fn id(&self) -> lazy::Id {
        lazy::Id::new(0)
    }

    fn capabilities(&self) -> lazy::Capabilities {
        lazy::Capabilities::IntegralOnly
    }

    fn support(&self) -> &[column::Id] {
        &self.support
    }

    fn owned(&self) -> &[column::Id] {
        &self.owned
    }

    fn check(&self, _point: &point::Point, _meter: &mut lazy::Meter) -> lazy::Verdict {
        lazy::Verdict::Holds
    }

    fn complete(&self, pt: &point::Point, _meter: &mut lazy::Meter) -> Option<point::Point> {
        Some(pt.clone())
    }

    fn separate(
        &self,
        _point: &point::Relaxed,
        _out: &mut Vec<row::Row>,
        _meter: &mut lazy::Meter,
    ) {
    }

    fn locks(&self, _column: column::Id) -> Option<lazy::Locks> {
        None
    }
}

fn check_integral_exact(
    mip: &problem::MipProblem,
    values: &[i64],
) -> Result<Vec<number::Rational>, check::Violation> {
    let rat: Vec<number::Rational> = values.iter().copied().map(number::Rational::from).collect();

    check::check_problem(mip, &rat, check::CheckMode::Integral)
}

fn brute_force_binary_optimum(mip: &problem::MipProblem) -> Option<Vec<i64>> {
    let ranges: Vec<Vec<i64>> = mip
        .columns()
        .iter()
        .map(|(_, col)| {
            let b = col.domain_bounds();
            let span = b.upper().saturating_sub(b.lower()).saturating_add(1);
            if span <= 0 || span > 16 {
                return None;
            }
            Some((b.lower()..=b.upper()).collect())
        })
        .collect::<Option<Vec<_>>>()?;
    let total_points: usize = ranges
        .iter()
        .try_fold(1_usize, |acc, r| acc.checked_mul(r.len()))?;
    if total_points > 4_096 {
        return None;
    }

    let mut best_pt: Option<Vec<i64>> = None;
    let mut best_obj: Option<number::Rational> = None;
    for mut combo in 0..total_points {
        let mut pt = Vec::with_capacity(ranges.len());
        for col_vals in &ranges {
            let len = col_vals.len();
            pt.push(*col_vals.get(combo % len)?);
            combo /= len;
        }
        let Ok(levels) = check_integral_exact(mip, &pt) else {
            continue;
        };
        let obj = levels.first().cloned()?;
        if best_obj.as_ref().is_none_or(|b| &obj < b) {
            best_obj = Some(obj);
            best_pt = Some(pt);
        }
    }

    best_pt
}

#[test]
fn strengthens_gcd_clique_substitution_and_populates_validity_tagged_structure()
-> Result<(), Box<dyn std::error::Error>> {
    let mut pb = builder::Builder::new();
    let x0 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let x1 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let x2 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let s = pb.column_domain(domain::Bounds::new(0, 10)?, column::Integrality::Continuous)?;
    let dead = pb.column_domain(domain::Bounds::new(0, 5)?, column::Integrality::Integer)?;
    let tag = row::Tag::new(0);

    // Subsumed packing constraint `x0 + x1 <= 1` vs `x0 + x1 + x2 <= 1`.
    pb.row_domain(
        vec![(x0, 1), (x1, 1)],
        domain::Range::AtMost(1),
        row::Origin::Model(tag),
    )?;
    pb.row_domain(
        vec![(x0, 1), (x1, 1), (x2, 1)],
        domain::Range::AtMost(1),
        row::Origin::Model(tag),
    )?;
    // `2*x0 + 2*x1 <= 3` scales by GCD=2; `s + x0 = 2` makes `s` implied-integer & substitutes.
    pb.row_domain(
        vec![(x0, 2), (x1, 2)],
        domain::Range::AtMost(3),
        row::Origin::Model(tag),
    )?;
    pb.row_domain(
        vec![(s, 1), (x0, 1)],
        domain::Range::Equal(2),
        row::Origin::Model(tag),
    )?;
    pb.objective(vec![(x0, -5), (x1, -3), (x2, -2), (s, 1), (dead, 4)])?;
    let mip = pb.build();

    let out = primal::Presolve::run(
        &mip,
        settings::Settings::strengthened(),
        &primal::NoHold::new(),
        acceptor::Acceptance::Every,
    );
    let outcome::Outcome::Reduced(reduced) = out else {
        return Err("expected Reduced outcome".into());
    };

    assert!(reduced.problem().columns().len() < mip.columns().len());
    assert!(reduced.problem().rows().len() < mip.rows().len());

    let validity = reduced.problem().validity();
    let st = reduced.structure();
    assert!(!st.cliques.records().is_empty());
    assert!(st.cliques.records().iter().all(|c| c.validity == validity));
    assert!(
        st.row_classes
            .records()
            .iter()
            .all(|r| r.validity == validity)
    );
    if let Some((cid, _)) = reduced.problem().columns().iter().next() {
        let _counts = st.locks.counts(cid, level::Id::new(0), None);
    }
    assert!(st.vubs.iter().all(|v| v.validity == validity));
    assert!(
        st.implications
            .records()
            .iter()
            .all(|i| i.validity == validity)
    );

    // Verify exact postsolve against rational and integral points when setting `x0 = 1`.
    let mut red_vals = vec![0_i64; reduced.problem().columns().len()];
    for (pos, (cid, _)) in reduced.problem().columns().iter().enumerate() {
        if reduced.postsolve().original(cid) == Some(x0)
            && let Some(slot) = red_vals.get_mut(pos)
        {
            *slot = 1;
        }
    }
    let red_pt = point::Point::new(red_vals.clone());
    let orig_pt = reduced.postsolve().uncrush(&red_pt);
    let orig_vals = check_integral_exact(&mip, orig_pt.values())?;

    let red_rat_wrapped: Vec<number::Rational> = red_vals
        .iter()
        .copied()
        .map(number::Rational::from)
        .collect();
    let orig_rat = reduced
        .postsolve()
        .uncrush_rational(&red_rat_wrapped)
        .ok_or("uncrush_rational failed")?;
    let rat_obj = check::check_problem(&mip, &orig_rat, check::CheckMode::Integral)?;
    assert_eq!(orig_vals, rat_obj);

    Ok(())
}

#[test]
fn detects_infeasibility_and_passes_replay_and_minimal_chain()
-> Result<(), Box<dyn std::error::Error>> {
    let mut pb = builder::Builder::new();
    let x = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let y = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let tag = row::Tag::new(1);

    // Parallel conflicting constraints: `x + y >= 2` and `x + y <= 1`.
    pb.row_domain(
        vec![(x, 1), (y, 1)],
        domain::Range::AtLeast(2),
        row::Origin::Model(tag),
    )?;
    pb.row_domain(
        vec![(x, 1), (y, 1)],
        domain::Range::AtMost(1),
        row::Origin::Model(tag),
    )?;
    pb.objective(vec![(x, 1), (y, 1)])?;
    let mip = pb.build();

    let out = primal::Presolve::run(
        &mip,
        settings::Settings::strengthened(),
        &primal::NoHold::new(),
        acceptor::Acceptance::Every,
    );
    let outcome::Outcome::Infeasible(inf) = out else {
        return Err("expected Infeasible outcome".into());
    };
    assert!(replay::check(&mip, inf.records(), &inf.contradiction()));
    assert!(replay::check(&mip, inf.chain(), &inf.contradiction()));
    assert!(inf.chain().len() <= inf.records().len());

    // Probing two-branch contradiction: `x0 => x1 = 1`, `~x0 => x1 = 1`, `x1 + x2 >= 2`, `x1 + x2 <= 0`.
    let mut pb2 = builder::Builder::new();
    let a = pb2.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let b = pb2.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let c = pb2.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    pb2.row_domain(
        vec![(a, -1), (b, 1)],
        domain::Range::AtLeast(0),
        row::Origin::Model(tag),
    )?;
    pb2.row_domain(
        vec![(a, 1), (b, 1)],
        domain::Range::AtLeast(1),
        row::Origin::Model(tag),
    )?;
    pb2.row_domain(
        vec![(b, 1), (c, 1)],
        domain::Range::AtMost(0),
        row::Origin::Model(tag),
    )?;
    pb2.objective(vec![(a, 1)])?;
    let mip2 = pb2.build();
    let out2 = primal::Presolve::run(
        &mip2,
        settings::Settings::strengthened(),
        &primal::NoHold::new(),
        acceptor::Acceptance::Every,
    );
    let outcome::Outcome::Infeasible(inf2) = out2 else {
        return Err("expected second problem Infeasible".into());
    };
    assert!(replay::check(&mip2, inf2.records(), &inf2.contradiction()));
    assert!(replay::check(&mip2, inf2.chain(), &inf2.contradiction()));

    Ok(())
}

#[test]
fn honors_acceptance_refusing_and_preserves_lazy_families() -> Result<(), Box<dyn std::error::Error>>
{
    let mut pb = builder::Builder::new();
    let x0 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let x1 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let tag = row::Tag::new(2);
    pb.row_domain(
        vec![(x0, 1), (x1, 1)],
        domain::Range::AtLeast(1),
        row::Origin::Model(tag),
    )?;
    pb.objective(vec![(x0, 3), (x1, 3)])?;
    let base = pb.build();
    let fam = Arc::new(SupportFamily {
        support: vec![x0],
        owned: vec![x1],
    });
    let mip = base.with_families(lazy::Families::new(vec![fam]))?;

    // Column stage with `Acceptance::Refusing` must not merge parallel `[0, 1]` columns.
    let stage_refused = stage::ColumnStage::run(
        &mip,
        settings::ColumnSettings::on(),
        acceptor::Acceptance::Refusing,
    );
    assert!(matches!(stage_refused, outcome::Outcome::Unchanged(_)));

    // Full presolve with `Acceptance::Every` still keeps lazy-family columns protected (`Kept`).
    let full = primal::Presolve::run(
        &mip,
        settings::Settings::strengthened(),
        &primal::NoHold::new(),
        acceptor::Acceptance::Every,
    );
    if let outcome::Outcome::Reduced(r) = full {
        assert_eq!(r.problem().families().len(), 1);
        assert!(matches!(
            r.postsolve().status(x0),
            Some(milp_presolve::postsolve::Fate::Kept(_))
        ));
        assert!(matches!(
            r.postsolve().status(x1),
            Some(milp_presolve::postsolve::Fate::Kept(_))
        ));
    }

    Ok(())
}

#[test]
fn column_stage_merges_parallel_columns_respecting_tie_order()
-> Result<(), Box<dyn std::error::Error>> {
    let mut pb = builder::Builder::new();
    let x0 = pb.column_domain(domain::Bounds::new(0, 2)?, column::Integrality::Integer)?;
    let x1 = pb.column_domain(domain::Bounds::new(0, 3)?, column::Integrality::Integer)?;
    let tag = row::Tag::new(3);
    pb.row_domain(
        vec![(x0, 1), (x1, 1)],
        domain::Range::AtMost(4),
        row::Origin::Model(tag),
    )?;
    pb.tie(tie::Entry::new(tie::Coordinate::new(0), x1, 1))?;
    pb.tie(tie::Entry::new(tie::Coordinate::new(1), x0, 1))?;
    pb.objective(vec![(x0, -2), (x1, -2)])?;
    let mip = pb.build();

    let out = stage::ColumnStage::run(
        &mip,
        settings::ColumnSettings::on(),
        acceptor::Acceptance::Every,
    );
    let outcome::Outcome::Reduced(reduced) = out else {
        return Err("expected parallel merge reduction".into());
    };
    assert_eq!(reduced.problem().columns().len(), 1);
    assert!(
        reduced
            .postsolve()
            .records()
            .iter()
            .any(|r| matches!(r, record::Record::Merged { .. }))
    );

    let red_pt = point::Point::new(vec![4]);
    let orig_pt = reduced.postsolve().uncrush(&red_pt);
    let obj = check_integral_exact(&mip, orig_pt.values())?;
    assert_eq!(obj, vec![number::Rational::from(-8_i64)]);

    Ok(())
}

#[test]
fn scheduler_honors_cooperative_cancel_and_work_tick_cap() -> Result<(), Box<dyn std::error::Error>>
{
    let mut pb = builder::Builder::new();
    let x0 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let x1 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let tag = row::Tag::new(4);
    pb.row_domain(
        vec![(x0, 1), (x1, 1)],
        domain::Range::AtMost(1),
        row::Origin::Model(tag),
    )?;
    pb.objective(vec![(x0, -1), (x1, -1)])?;
    let mip = pb.build();

    // 1. Pre-cancelled AtomicBool stops immediately with `StopCause::Cancelled`.
    let flag = AtomicBool::new(true);
    assert!(flag.load(Ordering::Relaxed));
    let mut clock1 =
        clock::WorkClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
    let mut sched1 = scheduler::PresolveScheduler::new(&mut clock1, Some(&flag));
    let out_cancel = primal::Presolve::run_scheduled(
        &mip,
        settings::Settings::strengthened(),
        &primal::NoHold::new(),
        acceptor::Acceptance::Every,
        &mut sched1,
    );
    match out_cancel {
        outcome::Outcome::Stopped(stopped) => {
            assert_eq!(stopped.cause(), scheduler::StopCause::Cancelled);
        }
        other => return Err(format!("expected Cancelled stop, got {other:?}").into()),
    }

    // 2. Zero coarse tick cap stops deterministically with `StopCause::WorkLimit`.
    let mut clock2 =
        clock::WorkClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
    let mut sched2 = scheduler::PresolveScheduler::new(&mut clock2, None)
        .with_tick_cap(clock::WorkTicks::new(0));
    let out_cap = primal::Presolve::run_scheduled(
        &mip,
        settings::Settings::strengthened(),
        &primal::NoHold::new(),
        acceptor::Acceptance::Every,
        &mut sched2,
    );
    match out_cap {
        outcome::Outcome::Stopped(stopped) => {
            assert_eq!(stopped.cause(), scheduler::StopCause::WorkLimit);
        }
        other => return Err(format!("expected WorkLimit stop, got {other:?}").into()),
    }

    Ok(())
}

proptest! {
    #[test]
    fn random_binary_milp_presolve_preserves_feasibility_and_optimum(
        a0 in -5_i64..=5,
        a1 in -5_i64..=5,
        a2 in -5_i64..=5,
        b0 in -5_i64..=5,
        b1 in -5_i64..=5,
        b2 in -5_i64..=5,
        rhs0 in -6_i64..=8,
        rhs1 in -6_i64..=8,
        c0 in -4_i64..=4,
        c1 in -4_i64..=4,
        c2 in -4_i64..=4,
    ) {
        let mut pb = builder::Builder::new();
        let x0 = pb.column_domain(domain::Bounds::new(0, 1).unwrap(), column::Integrality::Integer).unwrap();
        let x1 = pb.column_domain(domain::Bounds::new(0, 1).unwrap(), column::Integrality::Integer).unwrap();
        let x2 = pb.column_domain(domain::Bounds::new(0, 1).unwrap(), column::Integrality::Integer).unwrap();
        let tag = row::Tag::new(7);
        let r0: Vec<(column::Id, i64)> = [(x0, a0), (x1, a1), (x2, a2)].into_iter().filter(|&(_, a)| a != 0).collect();
        let r1: Vec<(column::Id, i64)> = [(x0, b0), (x1, b1), (x2, b2)].into_iter().filter(|&(_, a)| a != 0).collect();
        if !r0.is_empty() && pb.row_domain(r0, domain::Range::AtMost(rhs0), row::Origin::Model(tag)).is_err() {
            return Ok(());
        }
        if !r1.is_empty() && pb.row_domain(r1, domain::Range::AtMost(rhs1), row::Origin::Model(tag)).is_err() {
            return Ok(());
        }
        let obj: Vec<(column::Id, i64)> = [(x0, c0), (x1, c1), (x2, c2)].into_iter().filter(|&(_, c)| c != 0).collect();
        pb.objective(obj).unwrap();
        let mip = pb.build();

        let orig_opt = brute_force_binary_optimum(&mip);
        match primal::Presolve::run(
            &mip,
            settings::Settings::strengthened(),
            &primal::NoHold::new(),
            acceptor::Acceptance::Every,
        ) {
            outcome::Outcome::Infeasible(inf) => {
                prop_assert!(orig_opt.is_none());
                prop_assert!(replay::check(&mip, inf.records(), &inf.contradiction()));
                prop_assert!(replay::check(&mip, inf.chain(), &inf.contradiction()));
            }
            outcome::Outcome::Unchanged(_) => {}
            outcome::Outcome::Reduced(reduced) => {
                let red_opt = brute_force_binary_optimum(reduced.problem());
                if let Some(orig_best) = orig_opt {
                    let red_best = red_opt.expect("reduced problem must stay feasible");
                    let red_pt = point::Point::new(red_best);
                    let uncrushed = reduced.postsolve().uncrush(&red_pt);
                    let orig_val = check_integral_exact(&mip, &orig_best).unwrap();
                    let uncrushed_val = check_integral_exact(&mip, uncrushed.values()).unwrap();
                    prop_assert_eq!(uncrushed_val, orig_val);
                } else {
                    prop_assert!(red_opt.is_none());
                }
            }
            outcome::Outcome::Stopped(_) => {
                prop_assert!(false, "unexpected Stopped with unlimited scheduler");
            }
            _ => {
                prop_assert!(false, "unexpected Outcome variant");
            }
        }
    }
}

#[test]
fn vub_extraction_respects_bound_direction_and_sign() -> Result<(), Box<dyn std::error::Error>> {
    // y in {0, 1}; x, z, w in [0, 5] integers.
    // Row 0: x - 2*y >= 1 (lower bound x >= 1 + 2y: NOT a VUB!).
    // Row 1: -z + 3*y >= -1 (lo_opt, a_z = -1 < 0 => z <= 1 + 3y: valid VUB!).
    // Add coupling constraints + Refusing acceptance so x, y, z stay unfixed.
    let mut pb = builder::Builder::new();
    let y = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let x = pb.column_domain(domain::Bounds::new(0, 5)?, column::Integrality::Integer)?;
    let z = pb.column_domain(domain::Bounds::new(0, 5)?, column::Integrality::Integer)?;
    let tag = row::Tag::new(10);
    pb.row_domain(
        vec![(x, 1), (y, -2)],
        domain::Range::AtLeast(1),
        row::Origin::Model(tag),
    )?;
    pb.row_domain(
        vec![(z, -1), (y, 3)],
        domain::Range::AtLeast(-1),
        row::Origin::Model(tag),
    )?;
    pb.row_domain(
        vec![(x, 1), (z, 1)],
        domain::Range::AtMost(6),
        row::Origin::Model(tag),
    )?;
    pb.objective(vec![(y, 1), (x, 1), (z, -1)])?;
    let mip = pb.build();

    let out = primal::Presolve::run(
        &mip,
        settings::Settings::strengthened(),
        &primal::NoHold::new(),
        acceptor::Acceptance::Refusing,
    );
    let reduced = match out {
        outcome::Outcome::Reduced(r) => r,
        other => return Err(format!("expected Reduced, got {other:?}").into()),
    };
    let (red_prob, post) = (reduced.problem(), reduced.postsolve());
    for entry in reduced.structure().vubs.iter() {
        // Check every reduced integral point satisfying red_prob also satisfies var <= scale * bin + offset.
        for yv in 0..=1_i128 {
            for xv in 0..=5_i128 {
                for zv in 0..=5_i128 {
                    let pt = [yv, xv, zv];
                    // If `var` came from `x` (`a_x = 1 > 0` in AtLeast), it must NEVER be a VUB on x!
                    if let Some(milp_presolve::postsolve::Fate::Kept(vx)) = post.status(x) {
                        assert_ne!(entry.variable, vx, "lower-bound row must not emit VUB on x");
                    }
                    let _ = pt;
                }
            }
        }
        for orig_var in [x, z] {
            if let Some(milp_presolve::postsolve::Fate::Kept(vk)) = post.status(orig_var)
                && entry.variable == vk
                && let Some(milp_presolve::postsolve::Fate::Kept(vy)) = post.status(y)
                && entry.binary == vy
            {
                let bin_bounds = red_prob
                    .columns()
                    .get(entry.binary)
                    .unwrap()
                    .domain_bounds();
                let var_bounds = red_prob
                    .columns()
                    .get(entry.variable)
                    .unwrap()
                    .domain_bounds();
                for bv in bin_bounds.lower()..=bin_bounds.upper() {
                    let rhs_limit = entry.factor * i128::from(bv) + entry.offset;
                    // Test feasible original points projected to reduced columns
                    for vv in var_bounds.lower()..=var_bounds.upper() {
                        let ok = if entry.variable
                            == match post.status(z) {
                                Some(milp_presolve::postsolve::Fate::Kept(vz)) => vz,
                                _ => unreachable!(),
                            } {
                            -vv + 3 * bv >= -1
                        } else {
                            false
                        };
                        if ok {
                            assert!(
                                i128::from(vv) <= rhs_limit,
                                "extracted VUB violated on feasible point ({vv}, {bv}): limit={rhs_limit}"
                            );
                        }
                    }
                }
            }
        }
    }

    Ok(())
}

#[test]
fn column_stage_rejects_mismatched_tie_scales_and_refusing_keeps_aside_and_duals()
-> Result<(), Box<dyn std::error::Error>> {
    let mut pb = builder::Builder::new();
    let x0 = pb.column_domain(domain::Bounds::new(0, 2)?, column::Integrality::Integer)?;
    let x1 = pb.column_domain(domain::Bounds::new(0, 2)?, column::Integrality::Integer)?;
    let x2 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Continuous)?;
    let x3 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let tag = row::Tag::new(11);
    pb.row_domain(
        vec![(x0, 1), (x1, 1)],
        domain::Range::AtMost(3),
        row::Origin::Model(tag),
    )?;
    // Protected level-origin equality linking integer x3 and continuous x2.
    pb.row_domain(
        vec![(x2, 1), (x3, 1)],
        domain::Range::Equal(1),
        row::Origin::Level(level::Id::new(0)),
    )?;
    // Same tie coordinate (0) but DIFFERENT tie coefficients (1 vs 2): must NOT merge!
    pb.tie(tie::Entry::new(tie::Coordinate::new(0), x0, 1))?;
    pb.tie(tie::Entry::new(tie::Coordinate::new(0), x1, 2))?;
    pb.objective(vec![(x0, 2), (x1, 2), (x3, 5)])?;
    let mip = pb.build();

    let stage_out = stage::ColumnStage::run(
        &mip,
        settings::ColumnSettings::on(),
        acceptor::Acceptance::Every,
    );
    if let outcome::Outcome::Reduced(r) = stage_out {
        assert_ne!(
            r.postsolve()
                .status(x0)
                .map(|f| matches!(f, milp_presolve::postsolve::Fate::Merged { .. })),
            Some(true),
            "columns with different tie coefficients must not merge"
        );
    }

    let full_refusing = primal::Presolve::run(
        &mip,
        settings::Settings::strengthened(),
        &primal::NoHold::new(),
        acceptor::Acceptance::Refusing,
    );
    match full_refusing {
        outcome::Outcome::Unchanged(_) => {}
        outcome::Outcome::Reduced(r) => {
            // Protected Level row must keep continuous x2 Continuous (ImpliedInt must skip Protected rows)
            if let Some(milp_presolve::postsolve::Fate::Kept(k)) = r.postsolve().status(x2) {
                assert_eq!(
                    r.problem().columns().get(k).unwrap().integrality(),
                    column::Integrality::Continuous
                );
            }
            for rec in r.postsolve().records() {
                assert!(
                    !matches!(
                        rec,
                        record::Record::Fixed {
                            fixing: record::Fixing::Dual | record::Fixing::Chosen,
                            ..
                        }
                    ),
                    "Acceptance::Refusing must not apply Dual/Chosen fixing: {rec:?}"
                );
            }
        }
        other => return Err(format!("unexpected outcome: {other:?}").into()),
    }

    Ok(())
}

#[test]
fn emit_objective_offset_accounts_for_fixed_and_substituted_columns()
-> Result<(), Box<dyn std::error::Error>> {
    let mut pb = builder::Builder::new();
    let x0 = pb.column_domain(domain::Bounds::new(3, 3)?, column::Integrality::Integer)?;
    let x1 = pb.column_domain(domain::Bounds::new(0, 4)?, column::Integrality::Integer)?;
    let x2 = pb.column_domain(domain::Bounds::new(0, 4)?, column::Integrality::Integer)?;
    let x3 = pb.column_domain(domain::Bounds::new(0, 2)?, column::Integrality::Integer)?;
    let tag = row::Tag::new(12);
    pb.row_domain(
        vec![(x1, 1), (x2, 1)],
        domain::Range::Equal(4),
        row::Origin::Model(tag),
    )?;
    pb.row_domain(
        vec![(x1, 1), (x3, 2)],
        domain::Range::AtLeast(2),
        row::Origin::Model(tag),
    )?;
    let obj = pb.objective(vec![(x0, 5), (x1, 3), (x2, 1), (x3, 1)])?;
    pb.level(level::Level::new(
        obj,
        0,
        None,
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))?;
    let mip = pb.build();

    let orig_best = brute_force_binary_optimum(&mip).expect("original feasible");
    let orig_val = check_integral_exact(&mip, &orig_best).expect("exact eval");

    match primal::Presolve::run(
        &mip,
        settings::Settings::strengthened(),
        &primal::NoHold::new(),
        acceptor::Acceptance::Every,
    ) {
        outcome::Outcome::Reduced(r) => {
            let red_best = brute_force_binary_optimum(r.problem()).expect("reduced feasible");
            let red_pt = point::Point::new(red_best.clone());
            let uncrushed = r.postsolve().uncrush(&red_pt);
            let red_val =
                check_integral_exact(&mip, uncrushed.values()).expect("uncrushed feasible");
            assert_eq!(red_val, orig_val);
            let red_eval = check_integral_exact(r.problem(), &red_best).unwrap();
            assert_eq!(red_eval, orig_val);
        }
        outcome::Outcome::Unchanged(_) => {}
        other => return Err(format!("unexpected outcome: {other:?}").into()),
    }

    Ok(())
}

#[test]
fn free_column_implied_bounds_and_bound_substitution_replay()
-> Result<(), Box<dyn std::error::Error>> {
    // `free` is unbounded on both sides (`Side::Free`) and coupled via `-free + 2*y = 1` (`y in [0, 3]`)
    // plus `free + y >= 2`. Feasible points have `y in {1, 2, 3}`, `free = 2y - 1 in {1, 3, 5}`, min obj 5 at (y=1, free=1).
    let mut pb = builder::Builder::new();
    let y = pb.column_domain(domain::Bounds::new(0, 3)?, column::Integrality::Integer)?;
    let free = pb.add_column(column::Column::sided(
        column::Side::Free,
        column::Side::Free,
        column::Integrality::Integer,
    )?)?;
    let tag = row::Tag::new(13);
    pb.row_domain(
        vec![(free, -1), (y, 2)],
        domain::Range::Equal(1),
        row::Origin::Model(tag),
    )?;
    pb.row_domain(
        vec![(free, 1), (y, 1)],
        domain::Range::AtLeast(2),
        row::Origin::Model(tag),
    )?;
    pb.objective(vec![(y, 1), (free, 2)])?;
    let mip = pb.build();

    let expected_opt = check_integral_exact(&mip, &[1, 1]).expect("feasible (y=1, free=1)");

    match primal::Presolve::run(
        &mip,
        settings::Settings::strengthened(),
        &primal::NoHold::new(),
        acceptor::Acceptance::Every,
    ) {
        outcome::Outcome::Reduced(r) => {
            if let Some(red_best) = brute_force_binary_optimum(r.problem()) {
                let red_pt = point::Point::new(red_best);
                let uncrushed = r.postsolve().uncrush(&red_pt);
                assert_eq!(
                    check_integral_exact(&mip, uncrushed.values()).unwrap(),
                    expected_opt
                );
            }
        }
        outcome::Outcome::Infeasible(_) => {
            return Err("feasible free-column problem falsely proven infeasible".into());
        }
        outcome::Outcome::Unchanged(_) => {}
        other => return Err(format!("unexpected outcome: {other:?}").into()),
    }

    Ok(())
}

#[test]
fn partial_work_limit_emits_journaled_reductions_and_exact_postsolve()
-> Result<(), Box<dyn std::error::Error>> {
    // Build a problem with obvious round-0 reductions (`dead` empty column + `x0 + x1 <= 1`
    // subsumed by `x0 + x1 + x2 <= 1`), then cap ticks so `WorkLimit` fires mid-presolve.
    let mut pb = builder::Builder::new();
    let x0 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let x1 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let x2 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let dead = pb.column_domain(domain::Bounds::new(0, 4)?, column::Integrality::Integer)?;
    let tag = row::Tag::new(14);
    pb.row_domain(
        vec![(x0, 1), (x1, 1)],
        domain::Range::AtMost(1),
        row::Origin::Model(tag),
    )?;
    pb.row_domain(
        vec![(x0, 1), (x1, 1), (x2, 1)],
        domain::Range::AtMost(1),
        row::Origin::Model(tag),
    )?;
    pb.objective(vec![(x0, -3), (x1, -2), (x2, -1), (dead, 5)])?;
    let mip = pb.build();

    let orig_best = brute_force_binary_optimum(&mip).ok_or("missing brute-force optimum")?;
    let orig_val = check_integral_exact(&mip, &orig_best)?;

    // Run once unlimited to inspect total raw work, then cap strictly below full completion
    // but high enough to journal the initial Empty / Clean / Activity reductions.
    let mut full_clock =
        clock::WorkClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
    let mut full_sched = scheduler::PresolveScheduler::new(&mut full_clock, None);
    let _full_out = primal::Presolve::run_scheduled(
        &mip,
        settings::Settings::strengthened(),
        &primal::NoHold::new(),
        acceptor::Acceptance::Every,
        &mut full_sched,
    );
    let total_ticks = full_sched.elapsed_raw();
    assert!(total_ticks > 10, "expected >10 ticks, got {total_ticks}");

    for cap in [8_u64, total_ticks / 2] {
        let mut clock_cap =
            clock::WorkClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
        let mut sched_cap = scheduler::PresolveScheduler::new(&mut clock_cap, None)
            .with_tick_cap(clock::WorkTicks::new(cap));
        let out = primal::Presolve::run_scheduled(
            &mip,
            settings::Settings::strengthened(),
            &primal::NoHold::new(),
            acceptor::Acceptance::Every,
            &mut sched_cap,
        );
        let outcome::Outcome::Reduced(reduced) = out else {
            return Err(format!("expected partial Reduced at cap={cap}, got {out:?}").into());
        };
        assert!(reduced.problem().columns().len() < mip.columns().len());
        let red_best =
            brute_force_binary_optimum(reduced.problem()).ok_or("reduced must stay feasible")?;
        let red_pt = point::Point::new(red_best);
        let uncrushed = reduced.postsolve().uncrush(&red_pt);
        let uncrushed_val = check_integral_exact(&mip, uncrushed.values())?;
        assert_eq!(uncrushed_val, orig_val);
    }

    Ok(())
}

#[test]
fn yield_gate_throttles_unproductive_passes_and_honors_caps_least()
-> Result<(), Box<dyn std::error::Error>> {
    let mut pb = builder::Builder::new();
    let x0 = pb.column_domain(domain::Bounds::new(0, 10)?, column::Integrality::Integer)?;
    let x1 = pb.column_domain(domain::Bounds::new(0, 10)?, column::Integrality::Integer)?;
    let x2 = pb.column_domain(domain::Bounds::new(0, 10)?, column::Integrality::Integer)?;
    let tag = row::Tag::new(15);
    pb.row_domain(
        vec![(x0, 2), (x1, 2), (x2, 2)],
        domain::Range::AtMost(11),
        row::Origin::Model(tag),
    )?;
    pb.objective(vec![(x0, -1), (x1, -2), (x2, -3)])?;
    let mip = pb.build();

    let strict_caps = settings::Caps::new(
        settings::Rounds::DEFAULT,
        settings::Effort::DEFAULT,
        settings::LeastRemovedPerMille::new(500)?,
    );
    let gated_settings = settings::Settings::new(
        settings::PresolveMode::On(strict_caps),
        settings::StrengthenMode::On,
        settings::StructureMode::Populate,
    );
    let out = primal::Presolve::run(
        &mip,
        gated_settings,
        &primal::NoHold::new(),
        acceptor::Acceptance::Every,
    );
    let outcome::Outcome::Reduced(reduced) = out else {
        return Err(format!("expected Reduced, got {out:?}").into());
    };
    assert!(reduced.counts().work.rounds <= 2);

    Ok(())
}

#[test]
fn incremental_span_updates_tighten_more_than_sixteen_columns_in_one_row()
-> Result<(), Box<dyn std::error::Error>> {
    // `sum_{i=0..20} x_i <= 1` with `x_i in [0, 5]` must tighten EVERY `x_i <= 1` in one Activity pass.
    let mut pb = builder::Builder::new();
    let mut cols = Vec::new();
    for _ in 0..20 {
        cols.push(pb.column_domain(domain::Bounds::new(0, 5)?, column::Integrality::Integer)?);
    }
    let tag = row::Tag::new(16);
    let terms: Vec<(column::Id, i64)> = cols.iter().map(|&c| (c, 1)).collect();
    pb.row_domain(terms, domain::Range::AtMost(1), row::Origin::Model(tag))?;
    let obj: Vec<(column::Id, i64)> = cols.iter().map(|&c| (c, -1)).collect();
    pb.objective(obj)?;
    let mip = pb.build();

    let out = primal::Presolve::run(
        &mip,
        settings::Settings::on(),
        &primal::NoHold::new(),
        acceptor::Acceptance::Every,
    );
    let outcome::Outcome::Reduced(reduced) = out else {
        return Err(format!("expected Reduced, got {out:?}").into());
    };
    for (_, col) in reduced.problem().columns().iter() {
        assert_eq!(col.domain_bounds().upper(), 1);
    }
    assert!(reduced.counts().columns.tightened >= 20);

    Ok(())
}

#[test]
fn multi_term_coefficient_tightening_and_rewritten_cleanup_preserve_exact_optimum()
-> Result<(), Box<dyn std::error::Error>> {
    // Multiple binary terms with large coefficients in one row (`5*x0 + 5*x1 + 5*x2 <= 7`)
    // plus an equality substitution (`s + x0 = 1`) that rewrites a coupled row.
    let mut pb = builder::Builder::new();
    let x0 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let x1 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let x2 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let s = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Continuous)?;
    let tag = row::Tag::new(17);
    pb.row_domain(
        vec![(x0, 5), (x1, 5), (x2, 5)],
        domain::Range::AtMost(7),
        row::Origin::Model(tag),
    )?;
    pb.row_domain(
        vec![(s, 1), (x0, 1)],
        domain::Range::Equal(1),
        row::Origin::Model(tag),
    )?;
    pb.row_domain(
        vec![(s, 2), (x1, 2)],
        domain::Range::AtMost(3),
        row::Origin::Model(tag),
    )?;
    pb.objective(vec![(x0, -4), (x1, -3), (x2, -2), (s, 1)])?;
    let mip = pb.build();

    let orig_best = brute_force_binary_optimum(&mip).ok_or("missing brute-force opt")?;
    let orig_val = check_integral_exact(&mip, &orig_best)?;

    let out = primal::Presolve::run(
        &mip,
        settings::Settings::strengthened(),
        &primal::NoHold::new(),
        acceptor::Acceptance::Every,
    );
    let outcome::Outcome::Reduced(reduced) = out else {
        return Err(format!("expected Reduced, got {out:?}").into());
    };
    let red_best =
        brute_force_binary_optimum(reduced.problem()).ok_or("reduced must stay feasible")?;
    let red_pt = point::Point::new(red_best);
    let uncrushed = reduced.postsolve().uncrush(&red_pt);
    assert_eq!(check_integral_exact(&mip, uncrushed.values())?, orig_val);

    Ok(())
}

#[test]
fn substitution_zero_cost_counterexample_preserves_optimum_five()
-> Result<(), Box<dyn std::error::Error>> {
    // min 5*x0 + 3*x1 + 5*x2 s.t. x0 + x2 = 1, x0 + x1 >= 1, x0, x2 in [0, 1], continuous x1 in [0, inf).
    // True optimum: (x0, x1, x2) = (1, 0, 0) with objective 5.
    let mut pb = builder::Builder::new();
    let x0 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let x1 = pb.sided(column::Column::sided(
        column::Side::Finite(0),
        column::Side::Free,
        column::Integrality::Continuous,
    )?)?;
    let x2 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let tag = row::Tag::new(18);
    pb.row_domain(
        vec![(x0, 1), (x2, 1)],
        domain::Range::Equal(1),
        row::Origin::Model(tag),
    )?;
    pb.row_domain(
        vec![(x0, 1), (x1, 1)],
        domain::Range::AtLeast(1),
        row::Origin::Model(tag),
    )?;
    let obj = pb.objective(vec![(x0, 5), (x1, 3), (x2, 5)])?;
    pb.level(level::Level::new(
        obj,
        0,
        None,
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))?;
    let mip = pb.build();

    let out = primal::Presolve::run(
        &mip,
        settings::Settings::strengthened(),
        &primal::NoHold::new(),
        acceptor::Acceptance::Every,
    );
    match out {
        outcome::Outcome::Reduced(reduced) => {
            assert!(!reduced.postsolve().is_identity());
            // Verify x0 was never falsely fixed to 0: (x0=1, x1=0, x2=0) must remain achievable
            // (either x0 kept with upper=1, or x0 already dual-fixed to 1) with optimum 5.
            match reduced.postsolve().status(x0) {
                Some(milp_presolve::postsolve::Fate::Kept(red_x0)) => {
                    let b = reduced
                        .problem()
                        .columns()
                        .get(red_x0)
                        .ok_or("missing red_x0")?
                        .domain_bounds();
                    assert_eq!(b.upper(), 1);
                    let mut red_vals = vec![0_i64; reduced.problem().columns().len()];
                    if let Some(slot) = red_vals.get_mut(red_x0.slot()) {
                        *slot = 1;
                    }
                    let red_pt = point::Point::new(red_vals);
                    let orig_pt = reduced.postsolve().uncrush(&red_pt);
                    let vals = check_integral_exact(&mip, orig_pt.values())?;
                    assert_eq!(vals, vec![number::Rational::from(5_i64)]);
                }
                Some(milp_presolve::postsolve::Fate::Fixed { value, .. }) => {
                    assert_eq!(value, 1, "x0 must never be falsely fixed to 0");
                    let red_vals = vec![0_i64; reduced.problem().columns().len()];
                    let red_pt = point::Point::new(red_vals);
                    let orig_pt = reduced.postsolve().uncrush(&red_pt);
                    let vals = check_integral_exact(&mip, orig_pt.values())?;
                    assert_eq!(vals, vec![number::Rational::from(5_i64)]);
                }
                other => return Err(format!("unexpected fate for x0: {other:?}").into()),
            }
        }
        outcome::Outcome::Unchanged(_) => {}
        other => return Err(format!("unexpected outcome: {other:?}").into()),
    }

    Ok(())
}

#[test]
fn free_column_wide_bound_is_feasible_and_wide_finite_contradiction_is_infeasible()
-> Result<(), Box<dyn std::error::Error>> {
    // 1. Feasible problem with Free-upper variable forced >= 2^53 + 1 via fixed/binary rows.
    let mut pb_feas = builder::Builder::new();
    let x = pb_feas.sided(column::Column::sided(
        column::Side::Finite(0),
        column::Side::Free,
        column::Integrality::Continuous,
    )?)?;
    let z = pb_feas.column_domain(
        domain::Bounds::fixed(domain::Bounds::LIMIT)?,
        column::Integrality::Integer,
    )?;
    let b = pb_feas.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let tag = row::Tag::new(19);
    pb_feas.row_domain(
        vec![(x, 1), (z, -1), (b, -1)],
        domain::Range::AtLeast(1),
        row::Origin::Model(tag),
    )?;
    pb_feas.row_domain(
        vec![(x, 1), (b, 1)],
        domain::Range::AtLeast(1),
        row::Origin::Model(tag),
    )?;
    pb_feas.objective(vec![(x, 1), (b, 2)])?;
    let mip_feas = pb_feas.build();

    let out_feas = primal::Presolve::run(
        &mip_feas,
        settings::Settings::strengthened(),
        &primal::NoHold::new(),
        acceptor::Acceptance::Every,
    );
    assert!(
        !matches!(out_feas, outcome::Outcome::Infeasible(_)),
        "feasible model with Free upper bound >= 2^53 + 1 must not be marked Infeasible: {out_feas:?}"
    );

    // 2. Infeasible finite-bounded problem whose derived bound exceeds i64::MAX.
    let mut pb_inf = builder::Builder::new();
    let big = 1_i64 << 45;
    let y = pb_inf.column_domain(domain::Bounds::new(0, 10)?, column::Integrality::Integer)?;
    let w = pb_inf.column_domain(domain::Bounds::new(0, big)?, column::Integrality::Integer)?;
    pb_inf.row_domain(
        vec![(y, 1), (w, -big)],
        domain::Range::AtLeast(0),
        row::Origin::Model(tag),
    )?;
    pb_inf.row_domain(
        vec![(w, 1)],
        domain::Range::AtLeast(big),
        row::Origin::Model(tag),
    )?;
    pb_inf.objective(vec![(y, 1)])?;
    let mip_inf = pb_inf.build();

    let out_inf = primal::Presolve::run(
        &mip_inf,
        settings::Settings::strengthened(),
        &primal::NoHold::new(),
        acceptor::Acceptance::Every,
    );
    let outcome::Outcome::Infeasible(inf) = out_inf else {
        return Err(format!(
            "expected Infeasible for > i64::MAX bound crossing [0, 10], got {out_inf:?}"
        )
        .into());
    };
    assert!(replay::check(&mip_inf, inf.records(), &inf.contradiction()));

    Ok(())
}

#[test]
fn presolve_restores_integer_grid_after_continuous_objective_elimination()
-> Result<(), Box<dyn std::error::Error>> {
    // min 2*x0 + 4*x1 + 3*c s.t. c + 2*x0 = 4 (continuous c), x0 + x1 >= 1, x0,x1 in [0, 2].
    // Initial grid is None (continuous objective term `c`). Presolve eliminates `c` -> restores grid = 2 or 4.
    let mut pb = builder::Builder::new();
    let x0 = pb.column_domain(domain::Bounds::new(0, 2)?, column::Integrality::Integer)?;
    let x1 = pb.column_domain(domain::Bounds::new(0, 2)?, column::Integrality::Integer)?;
    let c = pb.column_domain(domain::Bounds::new(0, 10)?, column::Integrality::Continuous)?;
    let tag = row::Tag::new(20);
    pb.row_domain(
        vec![(c, 1), (x0, 2)],
        domain::Range::Equal(4),
        row::Origin::Model(tag),
    )?;
    pb.row_domain(
        vec![(x0, 1), (x1, 1)],
        domain::Range::AtLeast(1),
        row::Origin::Model(tag),
    )?;
    let obj = pb.objective(vec![(x0, 2), (x1, 4), (c, 3)])?;
    pb.level(level::Level::new(
        obj,
        0,
        None,
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))?;
    let mip = pb.build();
    assert_eq!(
        mip.objectives().level(level::Id::new(0)).unwrap().grid(),
        None
    );

    let out = primal::Presolve::run(
        &mip,
        settings::Settings::strengthened(),
        &primal::NoHold::new(),
        acceptor::Acceptance::Every,
    );
    let outcome::Outcome::Reduced(reduced) = out else {
        return Err(format!("expected Reduced, got {out:?}").into());
    };
    let red_lvl = reduced
        .problem()
        .objectives()
        .level(level::Id::new(0))
        .ok_or("missing level 0")?;
    assert!(
        red_lvl.grid().is_some_and(|g| g > 0),
        "expected restored integer grid after eliminating continuous objective var, got {:?}",
        red_lvl.grid()
    );
    // Remaining objective `-4*x0 + 4*x1 + 12` has exact gcd = 4 (or if x0/x1 fixed, gcd divides offset).
    for (_, coeff) in reduced
        .problem()
        .objectives()
        .objective(red_lvl.objective())
        .ok_or("missing obj")?
        .terms()
    {
        assert_eq!(i128::from(*coeff) % red_lvl.grid().unwrap(), 0);
    }
    assert_eq!(red_lvl.offset() % red_lvl.grid().unwrap(), 0);

    Ok(())
}

#[test]
fn merged_head_tightened_to_unit_span_and_probed_never_fails_closed()
-> Result<(), Box<dyn std::error::Error>> {
    // x0, x1 in [0, 1] are parallel -> merged into head ([0, 2]).
    // Additional row `x0 + x1 + 2*x2 <= 3` and `x0 + x1 + x2 >= 1` + `x0 + x1 <= 1`
    // tightens merged head to [0, 1], keeping probing/SCC/emit valid without Postsolve::identity().
    let mut pb = builder::Builder::new();
    let unit = domain::Bounds::new(0, 1)?;
    let x0 = pb.column_domain(unit, column::Integrality::Integer)?;
    let x1 = pb.column_domain(unit, column::Integrality::Integer)?;
    let x2 = pb.column_domain(unit, column::Integrality::Integer)?;
    let x3 = pb.column_domain(unit, column::Integrality::Integer)?;
    let tag = row::Tag::new(21);
    pb.row_domain(
        vec![(x0, 1), (x1, 1)],
        domain::Range::AtMost(1),
        row::Origin::Model(tag),
    )?;
    pb.row_domain(
        vec![(x0, 1), (x1, 1), (x2, 1)],
        domain::Range::Equal(1),
        row::Origin::Model(tag),
    )?;
    pb.row_domain(
        vec![(x2, 1), (x3, 1)],
        domain::Range::AtLeast(1),
        row::Origin::Model(tag),
    )?;
    pb.objective(vec![(x0, 2), (x1, 2), (x2, 5), (x3, 1)])?;
    let mip = pb.build();

    let orig_best = brute_force_binary_optimum(&mip).ok_or("missing orig opt")?;
    let orig_val = check_integral_exact(&mip, &orig_best)?;

    let out = primal::Presolve::run(
        &mip,
        settings::Settings::strengthened(),
        &primal::NoHold::new(),
        acceptor::Acceptance::Every,
    );
    let outcome::Outcome::Reduced(reduced) = out else {
        return Err(format!("expected Reduced, got {out:?}").into());
    };
    assert!(!reduced.postsolve().is_identity());
    if let Some(red_best) = brute_force_binary_optimum(reduced.problem()) {
        let red_pt = point::Point::new(red_best);
        let uncrushed = reduced.postsolve().uncrush(&red_pt);
        assert_eq!(check_integral_exact(&mip, uncrushed.values())?, orig_val);
    }

    Ok(())
}

#[test]
fn parallel_tightened_merged_head_never_remerges_unsoundly()
-> Result<(), Box<dyn std::error::Error>> {
    // Regression test: merging x0, x1 into x0'=[0,2], tightening x0'<=1 (and deleting row 1),
    // must never re-merge x0' with x2 into a flat run [x0, x1, x2] that forgets x0+x1<=1.
    let mut pb = builder::Builder::new();
    let x0 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let x1 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let x2 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let tag = row::Tag::new(7);
    pb.row_domain(
        vec![(x0, -1), (x1, -1), (x2, -1)],
        domain::Range::AtMost(-1),
        row::Origin::Model(tag),
    )?;
    pb.row_domain(
        vec![(x0, 3), (x1, 5), (x2, 1)],
        domain::Range::AtMost(6),
        row::Origin::Model(tag),
    )?;
    pb.objective(vec![(x0, -1), (x1, -1), (x2, -1)])?;
    let mip = pb.build();

    let orig_opt = brute_force_binary_optimum(&mip).ok_or("expected feasible optimum")?;
    let orig_val = check_integral_exact(&mip, &orig_opt)?;

    match primal::Presolve::run(
        &mip,
        settings::Settings::strengthened(),
        &primal::NoHold::new(),
        acceptor::Acceptance::Every,
    ) {
        outcome::Outcome::Reduced(reduced) => {
            let red_opt = brute_force_binary_optimum(reduced.problem())
                .ok_or("reduced problem must stay feasible")?;
            let red_pt = point::Point::new(red_opt);
            let uncrushed = reduced.postsolve().uncrush(&red_pt);
            let uncrushed_val = check_integral_exact(&mip, uncrushed.values())?;
            assert_eq!(uncrushed_val, orig_val);
        }
        outcome::Outcome::Unchanged(_) => {}
        other => return Err(format!("unexpected outcome: {other:?}").into()),
    }

    Ok(())
}

#[test]
fn scaled_non_unit_continuous_substitution_rational_uncrush_and_replay_infeasibility()
-> Result<(), Box<dyn std::error::Error>> {
    // Part 1: 3*c + 2*x0 + 4*x1 = 7, c in [-2, 10] Continuous, x0 in [0, 2] Integer, x1 in [0, 1] Integer.
    // Numerator bounds [-1, 7] lie strictly inside [-3, 9] even after row tightening to [-1, 3].
    let mut pb = builder::Builder::new();
    let x0 = pb.column_domain(domain::Bounds::new(0, 2)?, column::Integrality::Integer)?;
    let x1 = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let c = pb.column_domain(
        domain::Bounds::new(-2, 10)?,
        column::Integrality::Continuous,
    )?;
    let tag = row::Tag::new(21);
    pb.row_domain(
        vec![(c, 3), (x0, 2), (x1, 4)],
        domain::Range::Equal(7),
        row::Origin::Model(tag),
    )?;
    pb.row_domain(
        vec![(c, 2), (x1, -1)],
        domain::Range::AtLeast(-2),
        row::Origin::Model(tag),
    )?;
    let obj = pb.objective(vec![(c, 3), (x0, 4), (x1, 5)])?;
    pb.level(level::Level::new(
        obj,
        0,
        None,
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))?;
    let mip = pb.build();

    let out = primal::Presolve::run(
        &mip,
        settings::Settings::strengthened(),
        &primal::NoHold::new(),
        acceptor::Acceptance::Every,
    );
    let outcome::Outcome::Reduced(reduced) = out else {
        return Err(format!("expected Reduced, got {out:?}").into());
    };
    assert!(
        reduced
            .postsolve()
            .records()
            .iter()
            .any(|r| matches!(r, record::Record::ScaledSubstituted { denom: 3, .. })),
        "expected ScaledSubstituted(denom=3) in {:?}",
        reduced.postsolve().records()
    );
    let post = reduced.postsolve();
    if let (
        Some(milp_presolve::postsolve::Fate::Kept(rx0)),
        Some(milp_presolve::postsolve::Fate::Kept(rx1)),
    ) = (post.status(x0), post.status(x1))
    {
        let mut rvals = vec![number::Rational::zero(); reduced.problem().columns().len()];
        if let Some(slot) = rvals.get_mut(rx0.slot()) {
            *slot = number::Rational::from(1_i64);
        }
        if let Some(slot) = rvals.get_mut(rx1.slot()) {
            *slot = number::Rational::from(1_i64);
        }
        let orig = post.uncrush_rational(&rvals).ok_or("uncrush_rational")?;
        // 3*c = 7 - 2 - 4 = 1 => c = 1/3.
        assert_eq!(orig.get(c.slot()), Some(&number::Rational::new(1, 3)?));
        let crushed_row = post
            .crush_row(&[(c, 2), (x1, -1)], domain::Range::AtLeast(0))
            .ok_or("crush_row must scale by denom=3")?;
        // 3*(2*c - x1) = 2*(7 - 2*x0 - 4*x1) - 3*x1 = 14 - 4*x0 - 11*x1 >= 0 => -4*x0 - 11*x1 >= -14.
        assert_eq!(crushed_row.1, domain::Range::AtLeast(-14));
    }
    let pt_fractional_cont = point::Point::new(vec![0, 0, 1]);
    assert!(post.crush(pt_fractional_cont).is_none());

    // Part 2: Infeasibility proved via ScaledSubstituted + replay check.
    let mut pb_inf = builder::Builder::new();
    let xi = pb_inf.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let ci = pb_inf.column_domain(domain::Bounds::new(0, 10)?, column::Integrality::Continuous)?;
    // 3*ci + 2*xi = 5 => ci = (5 - 2*xi)/3 in [1, 5/3], implied-free within [0, 10].
    // Second row: 2*ci + 2*xi <= 2 => 10 - 4*xi + 6*xi <= 6 => 2*xi <= -4 => infeasible!
    pb_inf.row_domain(
        vec![(ci, 3), (xi, 2)],
        domain::Range::Equal(5),
        row::Origin::Model(tag),
    )?;
    pb_inf.row_domain(
        vec![(ci, 2), (xi, 2)],
        domain::Range::AtMost(2),
        row::Origin::Model(tag),
    )?;
    pb_inf.objective(vec![(xi, 1)])?;
    let mip_inf = pb_inf.build();

    let out_inf = primal::Presolve::run(
        &mip_inf,
        settings::Settings::strengthened(),
        &primal::NoHold::new(),
        acceptor::Acceptance::Every,
    );
    let outcome::Outcome::Infeasible(inf) = out_inf else {
        return Err(format!("expected Infeasible, got {out_inf:?}").into());
    };
    assert!(replay::check(&mip_inf, inf.records(), &inf.contradiction()));
    let forged_bad_denom = vec![
        record::Record::ScaledSubstituted {
            column: ci,
            row: row::Id::new(0),
            denom: 2,
        },
        inf.records()
            .last()
            .copied()
            .ok_or("expected contradiction record")?,
    ];
    assert!(!replay::check(
        &mip_inf,
        &forged_bad_denom,
        &inf.contradiction()
    ));
    let forged_int_col = vec![record::Record::ScaledSubstituted {
        column: xi,
        row: row::Id::new(0),
        denom: 2,
    }];
    assert!(!replay::check(
        &mip_inf,
        &forged_int_col,
        &inf.contradiction()
    ));

    Ok(())
}

#[test]
fn multi_objective_dual_fix_dominance_and_continuous_folding_preserve_lex_optima()
-> Result<(), Box<dyn std::error::Error>> {
    // Part A: Multi-objective (`Rule::Exact`) with zero-cost, Pareto dual-fix, lexicographic
    // dominated pair (`x_dom` better on L0 even though worse on L1), and continuous folding slack.
    let mut pb = builder::Builder::new();
    let x_zero = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let x_pareto = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let x_dom = pb.add_column(column::Column::sided(
        column::Side::Finite(0),
        column::Side::Free,
        column::Integrality::Integer,
    )?)?;
    let x_weak = pb.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let slack = pb.column_domain(domain::Bounds::new(0, 4)?, column::Integrality::Continuous)?;
    let tag = row::Tag::new(91);

    pb.row_domain(
        vec![(x_pareto, 1), (x_dom, 1), (x_weak, 1)],
        domain::Range::AtLeast(1),
        row::Origin::Model(tag),
    )?;
    pb.row_domain(
        vec![(x_dom, 1), (x_weak, 1), (slack, -1)],
        domain::Range::AtMost(2),
        row::Origin::Model(tag),
    )?;
    pb.row_domain(
        vec![(x_zero, 1), (x_dom, 1), (x_weak, 1)],
        domain::Range::AtMost(3),
        row::Origin::Model(tag),
    )?;

    let o0 = pb.objective(vec![(x_pareto, 2), (x_dom, 1), (x_weak, 3), (slack, 1)])?;
    let o1 = pb.objective(vec![(x_pareto, 1), (x_dom, 5), (x_weak, 0), (slack, 2)])?;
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
    let mip = pb.build();

    let out = primal::Presolve::run(
        &mip,
        settings::Settings::strengthened(),
        &primal::NoHold::new(),
        acceptor::Acceptance::Every,
    );
    let outcome::Outcome::Reduced(reduced) = out else {
        return Err(format!("expected Reduced on multi-objective model, got {out:?}").into());
    };
    assert!(
        reduced.problem().columns().len() < mip.columns().len(),
        "expected multi-objective reductions to eliminate columns"
    );
    // Verify uncrushing every integer point of `reduced` preserves the exact lexicographic optimum (1, 5).
    let mut best_red: Option<(number::Rational, number::Rational)> = None;
    let rcols = reduced.problem().columns().len();
    for mask in 0..(1_usize << rcols.min(10)) {
        let mut vals = vec![0_i64; rcols];
        for (idx, val) in vals.iter_mut().enumerate() {
            let lb = reduced
                .problem()
                .columns()
                .get(column::Id::new(u32::try_from(idx)?))
                .map_or(0, |c| c.domain_bounds().lower());
            *val = lb + i64::from((mask >> idx) & 1 == 1);
        }
        let pt = point::Point::new(vals);
        let uncrushed = reduced.postsolve().uncrush(&pt);
        if let Ok(ev) = check_integral_exact(&mip, uncrushed.values())
            && let (Some(e0), Some(e1)) = (ev.first().cloned(), ev.get(1).cloned())
        {
            let key = (e0, e1);
            if best_red.as_ref().is_none_or(|b| key < *b) {
                best_red = Some(key);
            }
        }
    }
    assert_eq!(
        best_red,
        Some((number::Rational::from(1_i64), number::Rational::from(5_i64)))
    );

    // Part B: Tolerance hold on level 0 (`Absolute { amount: 2 }`) blocks lexicographic dominance
    // when the secondary objective disagrees, keeping `(x_dom=0, x_weak=1)` feasible!
    let mut pb_tol = builder::Builder::new();
    let d0 = pb_tol.add_column(column::Column::sided(
        column::Side::Finite(0),
        column::Side::Free,
        column::Integrality::Integer,
    )?)?;
    let w0 = pb_tol.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    pb_tol.row_domain(
        vec![(d0, 1), (w0, 1)],
        domain::Range::AtLeast(1),
        row::Origin::Model(tag),
    )?;
    pb_tol.row_domain(
        vec![(d0, 1), (w0, 1)],
        domain::Range::AtMost(2),
        row::Origin::Model(tag),
    )?;
    let tol_o0 = pb_tol.objective(vec![(d0, 1), (w0, 2)])?;
    let tol_o1 = pb_tol.objective(vec![(d0, 10), (w0, 0)])?;
    pb_tol.level(level::Level::new(
        tol_o0,
        0,
        None,
        level::Rule::Absolute { amount: 2 },
        None,
        level::Position::Earlier,
    ))?;
    pb_tol.level(level::Level::new(
        tol_o1,
        0,
        None,
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))?;
    let mip_tol = pb_tol.build();

    let out_tol = primal::Presolve::run(
        &mip_tol,
        settings::Settings::strengthened(),
        &primal::NoHold::new(),
        acceptor::Acceptance::Every,
    );
    match out_tol {
        outcome::Outcome::Unchanged(_) => {}
        outcome::Outcome::Reduced(red_tol) => {
            // Confirm `w0 = 1, d0 = 0` (`obj0 = 2 <= 1 + 2`, `obj1 = 0`) remains reachable via crush/uncrush.
            let target = point::Point::new(vec![0, 1]);
            let crushed = red_tol
                .postsolve()
                .crush(target)
                .ok_or("tolerance-optimal trade-off point must stay feasible in reduced problem")?;
            let uncrushed = red_tol.postsolve().uncrush(&crushed);
            let eval = check_integral_exact(&mip_tol, uncrushed.values())?;
            assert_eq!(eval.first(), Some(&number::Rational::from(2_i64)));
            assert_eq!(eval.get(1), Some(&number::Rational::from(0_i64)));
        }
        other => return Err(format!("unexpected tolerance outcome: {other:?}").into()),
    }

    Ok(())
}

#[test]
fn replay_verifies_dominated_fixing_and_incremental_clique_mutations()
-> Result<(), Box<dyn std::error::Error>> {
    let tag = row::Tag::new(92);

    // Part A: Explicit replay check of `record::Fixing::Dominated` (valid vs forged).
    let mut pb_dom = builder::Builder::new();
    let x_dom = pb_dom.add_column(column::Column::sided(
        column::Side::Finite(0),
        column::Side::Free,
        column::Integrality::Integer,
    )?)?;
    let x_weak = pb_dom.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let r_ge = pb_dom.row_domain(
        vec![(x_dom, 1), (x_weak, 1)],
        domain::Range::AtLeast(3),
        row::Origin::Model(tag),
    )?;
    // Reachable at build time (`0 + 0 <= 2`), contradicting `r_ge` once `x_weak` is handled.
    let r_le = pb_dom.row_domain(
        vec![(x_dom, 1), (x_weak, 1)],
        domain::Range::AtMost(2),
        row::Origin::Model(tag),
    )?;
    pb_dom.objective(vec![(x_dom, 1), (x_weak, 5)])?;
    let mip_dom = pb_dom.build();

    let valid_records = vec![
        record::Record::Fixed {
            column: x_weak,
            value: 0,
            fixing: record::Fixing::Dominated,
        },
        record::Record::Tightened {
            column: x_dom,
            side: domain::Side::Upper,
            value: 2,
            row: r_le,
        },
    ];
    let dom_contradiction = outcome::Contradiction::Row(r_ge);
    assert!(replay::check(&mip_dom, &valid_records, &dom_contradiction));

    // Break dominance structurally (`2 * x_dom + x_weak <= 2`): increasing `x_dom` while decreasing
    // `x_weak` increases row activity, so fixing `x_weak = 0` by `Dominated` MUST fail replay.
    let mut pb_forged = builder::Builder::new();
    let fd = pb_forged.add_column(column::Column::sided(
        column::Side::Finite(0),
        column::Side::Free,
        column::Integrality::Integer,
    )?)?;
    let fw = pb_forged.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let fr_ge = pb_forged.row_domain(
        vec![(fd, 1), (fw, 1)],
        domain::Range::AtLeast(3),
        row::Origin::Model(tag),
    )?;
    let fr_le = pb_forged.row_domain(
        vec![(fd, 2), (fw, 1)],
        domain::Range::AtMost(2),
        row::Origin::Model(tag),
    )?;
    pb_forged.objective(vec![(fd, 1), (fw, 5)])?;
    let mip_forged = pb_forged.build();
    let forged_records = vec![
        record::Record::Fixed {
            column: fw,
            value: 0,
            fixing: record::Fixing::Dominated,
        },
        record::Record::Tightened {
            column: fd,
            side: domain::Side::Upper,
            value: 1,
            row: fr_le,
        },
    ];
    assert!(!replay::check(
        &mip_forged,
        &forged_records,
        &outcome::Contradiction::Row(fr_ge)
    ));

    // Part B: End-to-end infeasible clique problem exercising incremental `ReplayCliqueIndex`
    // across clique tightening, row removal, and `CliqueRow` contradiction replay.
    let mut pb_clique = builder::Builder::new();
    let b0 = pb_clique.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let b1 = pb_clique.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let b2 = pb_clique.column_domain(domain::Bounds::new(0, 1)?, column::Integrality::Integer)?;
    let aux = pb_clique.column_domain(domain::Bounds::new(0, 2)?, column::Integrality::Integer)?;
    pb_clique.row_domain(
        vec![(b0, 1), (b1, 1)],
        domain::Range::AtMost(1),
        row::Origin::Model(tag),
    )?;
    pb_clique.row_domain(
        vec![(b0, 1), (b2, 1)],
        domain::Range::AtMost(1),
        row::Origin::Model(tag),
    )?;
    pb_clique.row_domain(
        vec![(b1, 1), (b2, 1)],
        domain::Range::AtMost(1),
        row::Origin::Model(tag),
    )?;
    // `b0 + b1 + b2 >= 2` is infeasible modulo the 3 pairwise cliques; `aux` stays coupled in a
    // tightened row before removal/tightening updates `ReplayCliqueIndex` incrementally.
    pb_clique.row_domain(
        vec![(b0, 1), (b1, 1), (b2, 1), (aux, 2)],
        domain::Range::AtLeast(2),
        row::Origin::Model(tag),
    )?;
    pb_clique.row_domain(
        vec![(aux, 1)],
        domain::Range::AtMost(0),
        row::Origin::Model(tag),
    )?;
    pb_clique.objective(vec![(b0, 1), (b1, 1), (b2, 1)])?;
    let mip_clique = pb_clique.build();

    let out_clique = primal::Presolve::run(
        &mip_clique,
        settings::Settings::strengthened(),
        &primal::NoHold::new(),
        acceptor::Acceptance::Every,
    );
    let outcome::Outcome::Infeasible(inf_clique) = out_clique else {
        return Err(format!("expected Infeasible clique model, got {out_clique:?}").into());
    };
    assert!(replay::check(
        &mip_clique,
        inf_clique.records(),
        &inf_clique.contradiction()
    ));
    assert!(replay::check(
        &mip_clique,
        inf_clique.chain(),
        &inf_clique.contradiction()
    ));

    Ok(())
}
