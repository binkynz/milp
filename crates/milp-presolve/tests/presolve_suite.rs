use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use proptest::prelude::*;

use milp_core::check;
use milp_core::clock;
use milp_core::control::work;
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

    fn check(&self, _point: &point::Point, _meter: &mut work::Meter) -> lazy::Verdict {
        lazy::Verdict::Holds
    }

    fn complete(&self, pt: &point::Point, _meter: &mut work::Meter) -> Option<point::Point> {
        Some(pt.clone())
    }

    fn separate(
        &self,
        _point: &point::Relaxed,
        _out: &mut Vec<row::Row>,
        _meter: &mut work::Meter,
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
    let n = mip.columns().len();
    if n > 8 {
        return None;
    }
    let mut best_pt: Option<Vec<i64>> = None;
    let mut best_obj: Option<number::Rational> = None;
    for mask in 0..(1_usize << n) {
        let mut pt = Vec::with_capacity(n);
        let mut valid_box = true;
        for (i, (_, col)) in mip.columns().iter().enumerate() {
            let b = col.domain_bounds();
            let bit = i64::from(((mask >> i) & 1) == 1);
            let val = if b.lower() == b.upper() {
                b.lower()
            } else if b.contains(bit) {
                bit
            } else {
                valid_box = false;
                break;
            };
            pt.push(val);
        }
        if !valid_box {
            continue;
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
    assert!(replay::Replay::check(
        &mip,
        inf.records(),
        &inf.contradiction()
    ));
    assert!(replay::Replay::check(
        &mip,
        inf.chain(),
        &inf.contradiction()
    ));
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
    assert!(replay::Replay::check(
        &mip2,
        inf2.records(),
        &inf2.contradiction()
    ));
    assert!(replay::Replay::check(
        &mip2,
        inf2.chain(),
        &inf2.contradiction()
    ));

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
                prop_assert!(replay::Replay::check(&mip, inf.records(), &inf.contradiction()));
                prop_assert!(replay::Replay::check(&mip, inf.chain(), &inf.contradiction()));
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
