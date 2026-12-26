use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use proptest::prelude::*;

use milp_core::problem::column;
use milp_core::space::{coord, node, validity};
use milp_core::{domain, problem, space};
use milp_cuts::pool;
use milp_exact::number;
use milp_model::kernel::{cut, cut_proof, structure};
use milp_model::policy;
use milp_presolve::{self as presolve, postsolve, record};
use milp_sym::propagate;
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
fn level_value(prob: &problem::Problem, point: &[number::Rational]) -> number::Rational {
    let first = prob.objectives().objectives().first().expect("objective");
    first
        .terms()
        .iter()
        .map(|&(col, a)| point.get(col.slot()).expect("column") * &number::Rational::from(a))
        .fold(number::Rational::from(0), |sum, term| &sum + &term)
}

/// Feasible points of the reduced problem of `ctx` that beat `cutoff` in the original space.
///
/// `original` is set to skip points that lift to values the enumeration of `ctx` cannot reach.
fn improving_points(
    ctx: &state::LevelContext,
    cutoff: &number::Rational,
    original: Original,
) -> Option<Vec<Vec<i64>>> {
    let mut points = fixtures::feasible_points(&ctx.problems.problem)?;
    points.retain(|pt| {
        let ps = &ctx.problems.postsolve;
        let lifted = match original {
            Original::Any => ps
                .uncrush_rational(&fixtures::rational_point(pt))
                .expect("uncrush"),
            Original::Enumerated => match fixtures::lifted_point(ps, pt) {
                Some(lifted) => lifted,
                None => return false,
            },
        };
        level_value(&ctx.problems.original_problem, &lifted) < *cutoff
    });
    Some(points)
}

/// Which original points [`improving_points`] accepts.
#[derive(Clone, Copy)]
enum Original {
    Any,
    Enumerated,
}

/// Attaches the symmetry that the search would detect on the reduced problem of `ctx`.
fn detect_symmetry(ctx: &mut state::LevelContext) {
    let mip = policy::MipPolicy::default();
    let clk = &mut fixtures::test_clock();
    let found = records::run_bounded_symmetry(&ctx.problems.problem, &mip, None, None, clk)
        .expect("detection")
        .propagator;
    ctx.symmetry = (!found.is_empty()).then(|| Arc::new(found));
}

/// Whether the static symmetry breaking of `ctx` keeps `point`.
fn survives_static_breaking(ctx: &state::LevelContext, point: &[i64]) -> bool {
    let Some(sym) = ctx.symmetry.as_deref() else {
        return true;
    };
    let pol = policy::MipPolicy::default().symmetry;
    let at = |c: column::Id| point.get(c.slot()).expect("column");
    let mut boxes: Vec<_> = point.iter().map(|&v| (v / 2, v / 2)).collect();
    let outcome = sym.clone().propagate_boxes(
        &pol,
        &mut boxes,
        propagate::BoxSearchContext::root(),
        None,
        &mut fixtures::test_clock(),
    );
    !matches!(outcome, propagate::PropagationOutcome::Infeasible)
        && sym
            .enforced_lex_pairs(&pol)
            .iter()
            .all(|pair| at(pair.follower) <= at(pair.leader))
}

/// Cuts one restart kept, and the reductions they passed through.
struct Carried {
    cuts: usize,
    projections: BTreeSet<&'static str>,
}

/// Restarts one model on bounds that every improving point meets.
fn check_carry(spec: &oracle::SmallMilp, seed: u64) -> Option<Carried> {
    let mut rng = prng::SplitMix64::new(seed);
    let prob = spec.to_problem()?;
    let mut feasible = fixtures::feasible_points(&prob)?;
    let value = |pt: &Vec<i64>| level_value(&prob, &fixtures::rational_point(pt));
    let cutoff = value(feasible.get(rng.range_usize(0, feasible.len().checked_sub(1)?))?);
    feasible.retain(|pt| value(pt) < cutoff);

    let mut tightened = spec.clone();
    for (c, col) in tightened.columns.iter_mut().enumerate() {
        let seen = || feasible.iter().filter_map(|pt| pt.get(c).copied());
        if rng.coin(1, 2) {
            col.lower = seen().min()?.div_euclid(2);
        }
        if rng.coin(1, 2) {
            col.upper = (seen().max()? + 1).div_euclid(2);
        }
    }
    let mut old = reduced_context(prob.clone())?;
    detect_symmetry(&mut old);
    let tightened = tightened.to_problem()?;
    // A restart may run out of budget before its presolve repeats any reduction.
    let new = if rng.coin(1, 2) {
        let bundle = state::ProblemBundle::unreduced(Arc::new(tightened)).expect("bundle");
        state::LevelContext::new(bundle, 0, None).expect("context")
    } else {
        reduced_context(tightened)?
    };
    let mut before = improving_points(&old, &cutoff, Original::Any)?;
    before.retain(|pt| survives_static_breaking(&old, pt));
    let after = improving_points(&new, &cutoff, Original::Enumerated)?;

    let small = &old.problems.problem;
    let cuts = fixtures::tight_cuts(small, &before, &mut rng);
    let clk = &mut fixtures::test_clock();
    let mip = policy::MipPolicy::default();
    let map = carry::RestartMap::between(&old, &new, &mip, clk)?;
    let kept_cuts = map.cuts(&cuts, 64, clk);
    for pt in &after {
        for c in kept_cuts.iter().map(pool::PoolEntry::cut) {
            assert!(
                !fixtures::cuts_off(c, pt),
                "seed {seed}: {:?} <= {} cuts off {pt:?} halves",
                c.terms(),
                c.upper()
            );
        }
    }
    Some(Carried {
        cuts: kept_cuts.len(),
        projections: fixtures::projections(old.problems.postsolve.records()),
    })
}

#[test]
fn carried_cuts_keep_every_improving_point_on_a_fixed_sweep() {
    let mut cuts = 0;
    for seed in 0..3_000 {
        let spec = fixtures::random_spec(&mut prng::SplitMix64::new(seed));
        cuts += check_carry(&spec, seed).map_or(0, |carried| carried.cuts);
    }
    assert!(cuts > 300, "sweep kept only {cuts} cuts");
}

/// Every reduction that projects columns out must be met by a restart that kept cuts.
#[test]
fn cuts_carry_through_every_projecting_reduction() {
    let mut kept = BTreeMap::<&str, usize>::new();
    for seed in 0..3_000 {
        let spec = fixtures::mixed_spec(&mut prng::SplitMix64::new(seed));
        if let Some(carried) = check_carry(&spec, seed) {
            for name in carried.projections {
                *kept.entry(name).or_default() += carried.cuts;
            }
        }
    }
    assert_eq!(kept.len(), 5, "{kept:?}");
    assert!(kept.values().all(|&cuts| cuts >= 20), "{kept:?}");
}

proptest! {
    #![proptest_config(milp_testkit::proptest_config(64))]
    #[test]
    fn carried_cuts_keep_every_improving_point(seed in any::<u64>()) {
        let _ = check_carry(&fixtures::random_spec(&mut prng::SplitMix64::new(seed)), seed);
        let _ = check_carry(&mirrored_spec(&mut prng::SplitMix64::new(seed)), seed);
        let _ = check_carry(&fixtures::mixed_spec(&mut prng::SplitMix64::new(seed)), seed);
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
                postsolve::Fate::Kept(coord::PresolvedCol::new(0)),
                postsolve::Fate::Kept(coord::PresolvedCol::new(1)),
            ],
            row_fates: Vec::new(),
            reduced_to_orig: vec![col(1).into(), col(2).into()],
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
    let mip = policy::MipPolicy::default();
    carry::RestartMap::between(old, new, &mip, &mut fixtures::test_clock())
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

/// Columns 0 and 1 merge into 0 and the sum is fixed at 0 for `fixing`; column 2 is kept.
fn merged_then_fixed(fixing: record::Fixing) -> postsolve::Postsolve {
    let mut records = vec![record::Record::ColumnsMerged {
        into: col(0),
        absorbed: col(1),
    }];
    records.extend_from_slice(first_fixed(0, fixing).records());
    postsolve::Postsolve::from_map(
        postsolve::PostsolveMap {
            orig_cols: 3,
            reduced_cols: 1,
            col_fates: vec![
                postsolve::Fate::Fixed { value: 0, fixing },
                postsolve::Fate::MergedEliminated {
                    rep: col(0).into(),
                    upper: 1,
                },
                postsolve::Fate::Kept(coord::PresolvedCol::new(0)),
            ],
            row_fates: Vec::new(),
            reduced_to_orig: vec![col(2).into()],
            substitutions: Vec::new(),
            transforms: Vec::new(),
            obj_offsets: Vec::new(),
            runs: Vec::new(),
        },
        records,
    )
}

/// A dual fixing of a merged column bounds the sum of its run. A restart that fixes only the
/// representative leaves the absorbed column free, so it does not repeat that fixing.
#[test]
fn a_dual_fixing_of_a_merged_run_is_never_taken_as_repeated() {
    let repeats_representative = context_under(2, first_fixed(0, record::Fixing::Activity));
    let old = context_under(1, merged_then_fixed(record::Fixing::Dual));
    assert!(map_between(&old, &repeats_representative).is_none());
    let exact = context_under(1, merged_then_fixed(record::Fixing::Activity));
    assert!(map_between(&exact, &repeats_representative).is_some());
}

#[test]
fn certified_restarts_carry_nothing() {
    let context = context_under(3, postsolve::Postsolve::identity());
    let mut mip = policy::MipPolicy::default();
    let clk = &mut fixtures::test_clock();
    assert!(carry::RestartMap::between(&context, &context, &mip, clk).is_some());
    mip.cert.mode = policy::CertifiedMode::Vipr;
    assert!(carry::RestartMap::between(&context, &context, &mip, clk).is_none());
}

/// A covering model over `n` binaries whose rows are the rotations of `x0 + x1 + x3 >= 1`.
fn cyclic_cover(n: usize) -> oracle::SmallMilp {
    let rotation = |i: usize| [0, 1, 3].map(|d| ((i + d) % n, 1)).to_vec();
    oracle::SmallMilp {
        name: "cyclic".to_owned(),
        columns: vec![
            oracle::ColumnSpec {
                lower: 0,
                upper: 1,
                kind: column::Integrality::Integer,
            };
            n
        ],
        rows: (0..n)
            .map(|i| oracle::RowSpec {
                terms: rotation(i),
                range: domain::Range::AtLeast(1),
            })
            .collect(),
        indicators: Vec::new(),
        cardinalities: Vec::new(),
        objectives: vec![oracle::ObjectiveSpec {
            sense: problem::objective::Sense::Minimize,
            terms: (0..n).map(|c| (c, 1)).collect(),
            offset: 0,
            hold: oracle::HoldSpec::Exact,
        }],
        ties: Vec::new(),
    }
}

/// Orbital fixing acts below a branching only, so global cuts survive it. Pair rows, orbitopes and
/// lex factors cut off points at the root, but only when the policy applies them.
#[test]
fn only_static_symmetry_breaking_blocks_the_carry() {
    let carries = |ctx: &state::LevelContext, lex, orbitopal| {
        let mut mip = policy::MipPolicy::default();
        (mip.symmetry.lex, mip.symmetry.orbitopal) = (lex, orbitopal);
        carry::RestartMap::between(ctx, ctx, &mip, &mut fixtures::test_clock()).is_some()
    };
    let (on, off) = (policy::Switch::On, policy::Switch::Off);

    let model = Arc::new(cyclic_cover(7).to_problem().expect("problem"));
    let bundle = state::ProblemBundle::unreduced(model).expect("bundle");
    let mut cyclic = state::LevelContext::new(bundle, 0, None).expect("context");
    detect_symmetry(&mut cyclic);
    let sym = cyclic.symmetry.as_deref().expect("symmetry");
    assert!(sym.static_lex_pairs().is_empty() && sym.orbitopes.is_empty());
    assert!(!sym.structure.lex_factors.is_empty());
    assert!(carries(&cyclic, policy::LexMode::Pairs, on));
    assert!(!carries(&cyclic, policy::LexMode::Full, on));

    let mut free = context_under(3, postsolve::Postsolve::identity());
    detect_symmetry(&mut free);
    let sym = free.symmetry.as_deref().expect("symmetry");
    let (paired, stacked) = (
        !sym.static_lex_pairs().is_empty(),
        !sym.orbitopes.is_empty(),
    );
    assert!(paired || stacked);
    assert_eq!(carries(&free, policy::LexMode::Pairs, off), !paired);
    assert_eq!(carries(&free, policy::LexMode::Off, on), !stacked);
    assert!(carries(&free, policy::LexMode::Off, off));
}

/// Copies every column of a small random model, so that swapping the copies is a symmetry.
fn mirrored_spec(rng: &mut prng::SplitMix64) -> oracle::SmallMilp {
    let mut spec = fixtures::random_spec(rng);
    spec.columns.truncate(3);
    let n = spec.columns.len();
    for col in &mut spec.columns {
        (col.lower, col.upper) = (0, 1);
    }
    let columns = spec.columns.clone();
    spec.columns.extend(columns);
    spec.indicators.clear();
    spec.cardinalities.clear();
    for objective in &mut spec.objectives {
        objective.terms.retain(|&(c, _)| c < n);
        let copy: Vec<_> = objective.terms.iter().map(|&(c, a)| (c + n, a)).collect();
        objective.terms.extend(copy);
    }
    let mut mirrored = Vec::new();
    for mut row in std::mem::take(&mut spec.rows) {
        row.terms.retain(|&(c, _)| c < n);
        let mut copy = row.clone();
        copy.terms.iter_mut().for_each(|(c, _)| *c += n);
        if rng.coin(1, 2) {
            row.terms.append(&mut copy.terms);
            mirrored.push(row);
        } else {
            mirrored.extend([row, copy]);
        }
    }
    mirrored.retain(|row| !row.terms.is_empty());
    spec.rows = mirrored;
    spec
}

#[test]
fn symmetric_models_keep_every_improving_point_on_a_fixed_sweep() {
    let mut symmetric = 0;
    for seed in 0..3_000 {
        let spec = mirrored_spec(&mut prng::SplitMix64::new(seed));
        let _ = check_carry(&spec, seed);
        let context = spec.to_problem().and_then(reduced_context);
        symmetric += usize::from(context.is_some_and(|mut ctx| {
            detect_symmetry(&mut ctx);
            ctx.symmetry.is_some()
        }));
    }
    assert!(symmetric > 100, "only {symmetric} symmetric models");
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
        let proof = cut_proof::CutProof::uncertified(validity::ValidityGuard::from_authorized(
            valid, false,
        ));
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
    let proof =
        cut_proof::CutProof::uncertified(validity::ValidityGuard::from_authorized(valid, false));
    let odd = cut::Cut::new(cut::SeparatorSlot::ZeroHalf, terms, -3, proof).expect("cut");
    let _ = fx
        .coord
        .tables
        .cuts
        .mutate(None, |pool| pool.insert(odd))
        .expect("insert");

    let _ = super::fixtures::run_restart(&mut fx);
    let pool = fx.coord.tables.cuts.shared();
    let carried = pool.iter().min_by_key(|e| e.generation()).expect("carried");
    assert_eq!((carried.cut().support(), carried.cut().upper()), (5, -3));
    // Parking a carried cut counts as two activations; the root LP adds a third.
    assert!(carried.activations() > 2);
}
