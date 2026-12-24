use std::sync::Arc;

use proptest::prelude::*;

use milp_core::problem::{column, objective};
use milp_core::space::node as space_node;
use milp_core::{clock, domain};
use milp_model::kernel::{conflict, metrics, trail as kernel_trail};
use milp_model::lp_bridge::session;
use milp_model::policy;
use milp_testkit::{oracle, prng};

use crate::branch::learn::{self, farkas, farkas_extract};
use crate::branch::{pseudocost, state, store, trail};

/// A dive over a small integer model: branches imposed on both the trail and the LP.
struct Dive {
    ctx: state::LevelContext,
    lp: session::LpSession,
    trail: trail::BranchTrail,
    clock: clock::DetClock,
}

fn random_spec(rng: &mut prng::SplitMix64) -> oracle::SmallMilp {
    let n = rng.range_usize(3, 6);
    let columns: Vec<_> = (0..n)
        .map(|_| oracle::ColumnSpec {
            lower: 0,
            upper: rng.range_i64(1, 3),
            kind: column::Integrality::Integer,
        })
        .collect();
    let rows = (0..rng.range_usize(1, 5))
        .map(|_| {
            let terms: Vec<_> = (0..n)
                .map(|col| (col, rng.range_i64(-2, 5)))
                .filter(|&(_, coeff)| coeff != 0)
                .collect();
            let range = if rng.coin(3, 4) {
                domain::Range::AtLeast(rng.range_i64(1, 8))
            } else {
                domain::Range::AtMost(rng.range_i64(2, 10))
            };
            oracle::RowSpec { terms, range }
        })
        .filter(|row| !row.terms.is_empty())
        .collect();

    oracle::SmallMilp {
        name: "dive".to_owned(),
        columns,
        rows,
        indicators: Vec::new(),
        cardinalities: Vec::new(),
        objectives: vec![oracle::ObjectiveSpec {
            sense: objective::Sense::Minimize,
            terms: (0..n).map(|col| (col, rng.range_i64(-1, 7))).collect(),
            offset: 0,
            hold: oracle::HoldSpec::Exact,
        }],
        ties: Vec::new(),
    }
}

impl Dive {
    fn new(spec: &oracle::SmallMilp) -> Option<Self> {
        let prob = Arc::new(spec.to_problem()?);
        let bundle = state::ProblemBundle::unreduced(prob.clone()).unwrap();
        let lp = session::LpSession::from_problem(&prob, policy::MipPolicy::default().lp_bridge);

        Some(Self {
            ctx: state::LevelContext::new(bundle, 0, None).unwrap(),
            lp: lp.unwrap(),
            trail: crate::branch::test_helpers::trail_from_problem(&prob).unwrap(),
            clock: fresh_clock(),
        })
    }

    fn branch(&mut self, lit: kernel_trail::Literal) {
        let _ = self
            .trail
            .push_decision(lit, trail::BoxOrigin::Exact)
            .unwrap();
        let _ = self
            .lp
            .tighten_column(lit.column, lit.side, lit.value)
            .unwrap();
    }

    /// Branches at random, always leaving every box nonempty.
    fn branch_at_random(&mut self, spec: &oracle::SmallMilp, rng: &mut prng::SplitMix64) {
        for (col, column) in spec.columns.iter().enumerate() {
            if !rng.coin(1, 2) {
                continue;
            }
            let id = column::Id::new(u32::try_from(col).unwrap());
            let at = rng.range_i64(1, column.upper + 1).min(column.upper);
            self.branch(if rng.coin(1, 2) {
                kernel_trail::Literal::upper(id, at - 1)
            } else {
                kernel_trail::Literal::lower(id, at)
            });
        }
    }

    fn solve(&mut self, cutoff: Option<i64>) -> session::LpOutcome {
        let req = session::LpRequest::from_policy(&policy::MipPolicy::default().lp_bridge)
            .with_cutoff(cutoff);
        self.lp.solve(req, None, &mut self.clock).unwrap()
    }

    /// Extracts from `ray`, asserting that both arithmetics agree. Returns the analysis and
    /// whether the narrow arithmetic sufficed.
    fn extract_ray(
        &self,
        ray: &session::FarkasRay,
    ) -> Option<(farkas::FarkasConflictAnalysis, bool)> {
        let node = store::StoredNode::root(space_node::NodeId::new(0, 0), 0);
        let l_ctx = learn::build_learn_context(&self.ctx, &node, policy::MipPolicy::default());
        let clauses = conflict::ConflictStore::with_limits(64, 16);
        let position = self.ctx.objective.position;
        let mut spent = fresh_clock();
        let either = farkas::extract_farkas_conflict(
            l_ctx,
            position,
            ray,
            &self.trail,
            &clauses,
            &mut spent,
        )?;
        let wide = farkas_extract::extract_farkas_wide(
            l_ctx,
            position,
            &farkas::ChargedRows::of_ray(l_ctx.kernel_model, ray).unwrap(),
            &self.trail,
            &clauses,
            &mut fresh_clock(),
        )
        .unwrap();
        assert_eq!(either.initial_literals, wide.initial_literals);
        assert_eq!(either.support_columns, wide.support_columns);
        assert_eq!(either.validity, wide.validity);

        let narrow = spent.family_count(clock::CounterFamily::CorrectionWide) == 0;
        Some((either, narrow))
    }
}

fn fresh_clock() -> clock::DetClock {
    clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform())
}

fn entry(row: usize, numerator: i64, exponent: i16) -> session::FarkasRayEntry {
    session::FarkasRayEntry {
        origin: session::FarkasRowOrigin::LinearRow(row),
        multiplier: session::DyadicMultiplier {
            numerator,
            exponent,
        },
    }
}

fn satisfies(literals: &[kernel_trail::Literal], point: &[i64]) -> bool {
    literals.iter().any(|lit| {
        let value = point
            .get(lit.column.slot())
            .copied()
            .expect("column in point");
        match lit.side {
            domain::Side::Lower => value >= lit.value,
            domain::Side::Upper => value <= lit.value,
        }
    })
}

/// A row charged on its open side is left out, without its size widening the arithmetic.
#[test]
fn a_ray_row_on_an_open_side_is_left_out() {
    let int = oracle::ColumnSpec {
        lower: 0,
        upper: 10,
        kind: column::Integrality::Integer,
    };
    let mut spec = random_spec(&mut prng::SplitMix64::new(0));
    spec.columns = vec![int, int];
    spec.rows = vec![
        oracle::RowSpec {
            terms: vec![(0, 1), (1, 1)],
            range: domain::Range::AtLeast(5),
        },
        oracle::RowSpec {
            terms: vec![(0, 1), (1, -1)],
            range: domain::Range::AtLeast(-10),
        },
    ];
    spec.objectives.get_mut(0).expect("one objective").terms = vec![(0, 1), (1, 1)];
    let mut dive = Dive::new(&spec).unwrap();
    let branched = [0, 1].map(|col| kernel_trail::Literal::upper(column::Id::new(col), 2));
    for lit in branched {
        dive.branch(lit);
    }
    let of = |entries| dive.extract_ray(&session::FarkasRay { entries });
    let (alone, _) = of(vec![entry(0, 1, 0)]).unwrap();
    assert_eq!(alone.initial_literals.len(), 2);

    for exponent in [0, 6, 130, 1_000] {
        let (beside, narrow) = of(vec![entry(0, 1, 0), entry(1, -1, exponent)]).unwrap();
        assert_eq!(beside.initial_literals, alone.initial_literals);
        assert_eq!(beside.support_columns, alone.support_columns);
        assert!(narrow, "exponent {exponent}");
    }
    // A slight multiplier the ray does rest on still needs the wide arithmetic.
    let (_, narrow) = of(vec![entry(0, 1, 0), entry(1, 1, 130)]).unwrap();
    assert!(!narrow);
    assert!(of(vec![entry(1, -1, 0)]).is_none(), "nothing is left");
    assert!(of(vec![entry(0, 1, 0), entry(2, 1, 0)]).is_none());
}

/// Checks each clause learned from the ray at `seed` against every feasible point. Returns
/// whether the LP was infeasible, and whether a clause was learned.
fn check_ray_clause(seed: u64) -> (bool, bool) {
    let rng = &mut prng::SplitMix64::new(seed);
    let spec = random_spec(rng);
    let points = spec.enumerate_feasible_integer_points(4_096);
    let (Some(points), Some(mut dive)) = (points, Dive::new(&spec)) else {
        return (false, false);
    };
    dive.branch_at_random(&spec, rng);
    if !matches!(
        dive.solve(None),
        session::LpOutcome::Infeasible { verified: true, .. }
    ) {
        return (false, false);
    }
    let ray = dive.lp.last_farkas_ray().cloned();
    let extracted = ray.as_ref().and_then(|ray| dive.extract_ray(ray));
    let node = store::StoredNode::root(space_node::NodeId::new(0, 0), 0);
    let mip = policy::MipPolicy::default();
    let mut exported = Vec::new();
    learn::ConflictAnalyzer::record_farkas_infeasible(
        (&dive.ctx, &node, mip),
        ray.as_ref(),
        &dive.trail,
        &mut conflict::ConflictStore::from_policy(&mip.kernel),
        learn::ConflictRecordingTargets {
            metrics: &mut metrics::MetricsDelta::default(),
            pseudocosts: &mut pseudocost::PendingPseudocostUpdates::new(),
            learned_clauses: &mut exported,
        },
        &mut dive.clock,
    );
    let raw = extracted
        .into_iter()
        .map(|(analysis, _)| analysis.initial_literals)
        .filter(|literals| !literals.is_empty());
    for literals in raw.chain(exported.iter().map(|clause| clause.literals.clone())) {
        for point in &points {
            assert!(
                satisfies(&literals, point),
                "seed {seed}: {literals:?} cuts off {point:?}"
            );
        }
    }

    (true, !exported.is_empty())
}

#[test]
fn ray_clauses_keep_every_feasible_point_on_a_fixed_sweep() {
    let (mut infeasible, mut learned) = (0, 0);
    for seed in 0..1_500 {
        let (empty, clause) = check_ray_clause(seed);
        infeasible += u32::from(empty);
        learned += u32::from(clause);
    }
    assert!(infeasible > 100, "only {infeasible} infeasible solves");
    assert!(learned > 100, "learned only {learned} clauses");
}

proptest! {
    #![proptest_config(milp_testkit::proptest_config(64))]
    #[test]
    fn ray_clauses_keep_every_feasible_point(seed in any::<u64>()) {
        let _ = check_ray_clause(seed);
    }
}
