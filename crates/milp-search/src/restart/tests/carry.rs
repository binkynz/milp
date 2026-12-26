use std::sync::Arc;

use proptest::prelude::*;

use milp_core::problem::column;
use milp_core::space::{node, validity};
use milp_core::{domain, problem, space};
use milp_cuts::pool;
use milp_model::kernel::{cert_policy, cut, cut_proof, structure};
use milp_model::policy;
use milp_presolve::{self as presolve, postsolve, record};
use milp_testkit::{oracle, prng};

use super::super::{carry, root_restart};
use crate::branch::{reduced_costs, state};
use crate::coordinator::records;
use crate::cut_carry::tests as fixtures;

/// Context of `prob` after presolve, or `None` when presolve settles it.
fn reduced_context(prob: problem::Problem) -> Option<state::LevelContext> {
    let prob = Arc::new(prob);
    let outcome = presolve::Presolve::run(
        &prob,
        policy::PresolvePolicy::default(),
        space::Acceptance::Every,
        None,
        None,
        &mut fixtures::test_clock(),
    )
    .expect("presolve");
    let (small, ps, st) = match outcome {
        record::Outcome::Reduced(out) => (Arc::new(out.problem), out.postsolve, out.structure),
        record::Outcome::Unchanged {
            postsolve,
            structure,
            ..
        } => (Arc::clone(&prob), *postsolve, *structure),
        _ => return None,
    };
    Some(root_restart::build_level_ctx(small, prob, ps, st, 0).expect("context"))
}

/// Value of the first, minimized, objective at `point`.
fn level_value(prob: &problem::Problem, point: &[i64]) -> i128 {
    let first = prob.objectives().objectives().first().expect("objective");
    fixtures::activity(first.terms(), point)
}

/// Feasible points of the reduced problem of `ctx` whose original value beats `cutoff`.
fn improving_points(ctx: &state::LevelContext, cutoff: i128) -> Option<Vec<Vec<i64>>> {
    let mut points = fixtures::feasible_points(&ctx.problems.problem)?;
    points.retain(|pt| {
        let small = space::Point::new(pt.clone());
        let lifted = ctx.problems.postsolve.try_uncrush(&small).expect("uncrush");
        level_value(&ctx.problems.original_problem, lifted.values()) < cutoff
    });
    Some(points)
}

/// Restarts one model on bounds that every improving point meets, and returns how many cuts
/// the restart kept.
fn check_carry(spec: &oracle::SmallMilp, seed: u64) -> Option<usize> {
    let mut rng = prng::SplitMix64::new(seed);
    let prob = spec.to_problem()?;
    let mut feasible = fixtures::feasible_points(&prob)?;
    let incumbent = feasible.get(rng.range_usize(0, feasible.len().checked_sub(1)?))?;
    let cutoff = level_value(&prob, incumbent);
    feasible.retain(|pt| level_value(&prob, pt) < cutoff);

    let mut tightened = spec.clone();
    for (c, col) in tightened.columns.iter_mut().enumerate() {
        let seen = || feasible.iter().filter_map(|pt| pt.get(c).copied());
        if rng.coin(1, 2) {
            col.lower = seen().min()?;
        }
        if rng.coin(1, 2) {
            col.upper = seen().max()?;
        }
    }
    let old = reduced_context(prob)?;
    let tightened = tightened.to_problem()?;
    // A restart may run out of budget before its presolve repeats any reduction.
    let new = if rng.coin(1, 2) {
        let bundle = state::ProblemBundle::unreduced(Arc::new(tightened)).expect("bundle");
        state::LevelContext::new(bundle, 0, None).expect("context")
    } else {
        reduced_context(tightened)?
    };
    let before = improving_points(&old, cutoff)?;
    let after = improving_points(&new, cutoff)?;

    let small = &old.problems.problem;
    let cuts = fixtures::tight_cuts(small, &before, &mut rng);
    let clk = &mut fixtures::test_clock();
    let cert_pol = cert_policy::CertificationPolicy::default();
    let map = carry::RestartMap::between(&old, &new, cert_pol, clk)?;
    let kept_cuts = map.cuts(&cuts, 64, clk);
    for pt in &after {
        for c in kept_cuts.iter().map(pool::PoolEntry::cut) {
            assert!(
                fixtures::activity(c.terms(), pt) <= i128::from(c.upper()),
                "seed {seed}: {:?} <= {} cuts off {pt:?}",
                c.terms(),
                c.upper()
            );
        }
    }
    Some(kept_cuts.len())
}

#[test]
fn carried_cuts_keep_every_improving_point_on_a_fixed_sweep() {
    let mut cuts = 0;
    for seed in 0..3_000 {
        let spec = fixtures::random_spec(&mut prng::SplitMix64::new(seed));
        cuts += check_carry(&spec, seed).unwrap_or(0);
    }
    assert!(cuts > 300, "sweep kept only {cuts} cuts");
}

proptest! {
    #![proptest_config(milp_testkit::proptest_config(64))]
    #[test]
    fn carried_cuts_keep_every_improving_point(seed in any::<u64>()) {
        let _ = check_carry(&fixtures::random_spec(&mut prng::SplitMix64::new(seed)), seed);
    }
}

const fn col(slot: u32) -> column::Id {
    column::Id::new(slot)
}

/// Context over three binaries under `ps`, whose reduced problem has `kept` of them.
fn context_under(kept: u32, ps: postsolve::Postsolve) -> state::LevelContext {
    let model = |width: u32| {
        let mut b = problem::builder::Builder::new();
        let cols: Vec<_> = (0..width).map(|_| b.add_binary().expect("x")).collect();
        b.add_level(
            problem::objective::Sense::Minimize,
            cols.into_iter().map(|c| (c, 1)),
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("objective");
        Arc::new(b.build().expect("problem"))
    };
    let small = model(kept);
    let st = structure::Structure::new();
    root_restart::build_level_ctx(small, model(3), ps, st, 0).expect("context")
}

/// Postsolve that fixed column 0 of three at `value` for `fixing`.
fn first_fixed(value: i64, fixing: record::Fixing) -> postsolve::Postsolve {
    postsolve::Postsolve::from_map(
        postsolve::PostsolveMap {
            orig_cols: 3,
            reduced_cols: 2,
            col_fates: vec![
                postsolve::Fate::Fixed { value, fixing },
                postsolve::Fate::Kept(col(0)),
                postsolve::Fate::Kept(col(1)),
            ],
            row_fates: Vec::new(),
            reduced_to_orig: vec![col(1), col(2)],
            substitutions: Vec::new(),
            transforms: Vec::new(),
            obj_offsets: Vec::new(),
            runs: Vec::new(),
        },
        vec![record::Record::ColumnFixed {
            column: col(0),
            value,
            fixing,
            witness: None,
        }],
    )
}

fn map_between(old: &state::LevelContext, new: &state::LevelContext) -> Option<carry::RestartMap> {
    let cert_pol = cert_policy::CertificationPolicy::default();
    carry::RestartMap::between(old, new, cert_pol, &mut fixtures::test_clock())
}

#[test]
fn objective_based_fixings_carry_only_when_the_restart_repeats_them() {
    let identity = || context_under(3, postsolve::Postsolve::identity());
    for fixing in [record::Fixing::Dual, record::Fixing::TrivialBlock] {
        let old = context_under(2, first_fixed(0, fixing));
        let same = context_under(2, first_fixed(0, record::Fixing::Activity));
        let other = context_under(2, first_fixed(1, record::Fixing::Activity));
        assert!(map_between(&old, &same).is_some());
        assert!(map_between(&old, &other).is_none());
        assert!(map_between(&old, &identity()).is_none());
    }
    let exact = context_under(2, first_fixed(0, record::Fixing::Activity));
    assert!(map_between(&exact, &identity()).is_some());
}

#[test]
fn symmetric_and_certified_restarts_carry_nothing() {
    let new = context_under(3, postsolve::Postsolve::identity());
    let mut old = new.clone();
    let certified = cert_policy::CertificationPolicy::from_mode(policy::CertifiedMode::Vipr);
    let clk = &mut fixtures::test_clock();
    assert!(carry::RestartMap::between(&old, &new, certified, clk).is_none());
    assert!(map_between(&old, &new).is_some());
    let mip = policy::MipPolicy::default();
    let found = records::run_bounded_symmetry(&old.problems.problem, &mip, None, None, clk);
    old.symmetry = Some(Arc::new(found.expect("detection").propagator));
    assert!(map_between(&old, &new).is_none());
}

#[test]
fn fixed_columns_fold_into_carried_cuts_and_local_cuts_stay_behind() {
    let old = context_under(3, postsolve::Postsolve::identity());
    let new = context_under(2, first_fixed(1, record::Fixing::Activity));
    let map = map_between(&old, &new).expect("map");
    let clk = &mut fixtures::test_clock();
    let global = structure::global_validity();
    let local = validity::Validity::below(node::NodeId::new(0, 7));

    let mut cuts = pool::CutPool::with_capacity(4);
    for (upper, valid) in [(3, global), (2, local)] {
        let terms = vec![(col(0), 2), (col(1), 1), (col(2), 1)];
        let proof = cut_proof::CutProof::uncertified(valid);
        let cut = cut::Cut::new(cut::SeparatorSlot::Cglp, terms, upper, proof).expect("cut");
        let _ = cuts.insert(cut).expect("insert");
    }
    let moved: Vec<_> = map
        .cuts(&cuts, 4, clk)
        .iter()
        .map(|e| (e.cut().terms().to_vec(), e.cut().upper()))
        .collect();
    assert_eq!(moved, vec![(vec![(col(0), 1), (col(1), 1)], 1)]);
}

/// The odd-cycle cut `x0 + .. + x4 >= 3` lifts the root of a five-cycle cover from 2.5 to 3, so the
/// restarted root must load it from the pool.
#[test]
fn a_restarted_root_loads_a_carried_cut_it_violates() {
    let mut b = problem::builder::Builder::new();
    let cols: Vec<_> = (0..11).map(|_| b.add_binary().expect("x")).collect();
    let (cycle, rest) = cols.split_at(5);
    let edges = cycle.iter().zip(cycle.iter().cycle().skip(1));
    for (tag, (&u, &v)) in (0_u32..).zip(edges) {
        let origin = problem::constraint::Origin::Model(problem::constraint::Tag::new(tag));
        b.add_linear_domain(vec![(u, 1), (v, 1)], domain::Range::AtLeast(1), origin)
            .expect("edge");
    }
    let unit = cycle.iter().map(|&c| (c, 1_i64));
    let dear = rest.iter().map(|&c| (c, 10_i64));
    b.add_level(
        problem::objective::Sense::Minimize,
        unit.chain(dear),
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("objective");
    let valid = structure::global_validity();
    let mut fx = super::fixtures::restart_fixture_on(b.build().expect("problem"), |cols| {
        let fix = |&c| reduced_costs::GlobalFixing::new(c, domain::Side::Upper, 0, valid);
        cols.iter().skip(5).map(fix).collect()
    });
    let terms: Vec<_> = cycle.iter().map(|&c| (c, -1)).collect();
    let proof = cut_proof::CutProof::uncertified(valid);
    let odd = cut::Cut::new(cut::SeparatorSlot::ZeroHalf, terms, -3, proof).expect("cut");
    let _ = Arc::make_mut(&mut fx.coord.tables.cuts.table)
        .insert(odd)
        .expect("insert");

    let _ = super::fixtures::run_restart(&mut fx);
    let pool = &fx.coord.tables.cuts.table;
    let carried = pool.iter().min_by_key(|e| e.generation()).expect("carried");
    assert_eq!((carried.cut().support(), carried.cut().upper()), (5, -3));
    // Parking a carried cut counts as two activations; the root LP adds a third.
    assert!(carried.activations() > 2);
}
