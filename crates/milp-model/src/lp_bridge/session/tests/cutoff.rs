//! Cutoff proofs against big rationals summed from the model's own rows, cuts and objective.

use num_traits::{Signed as _, Zero as _};

use milp_core::problem::{self, builder, column, constraint, objective};
use milp_core::{clock, domain};
use milp_exact::number;

use crate::lp_bridge::session;
use crate::policy;

const COLUMNS: usize = 60;

// Unit columns in a path with one of every two neighbours chosen. Neighbouring pairs are linear
// rows, cardinality rows, global cuts and local rows in turn.
struct Path {
    columns: Vec<column::Id>,
    // Minimized costs by level.
    levels: [Vec<i64>; 2],
    linear: Vec<[column::Id; 2]>,
    cards: Vec<[column::Id; 2]>,
    lp: session::LpSession,
    fixed: Option<column::Id>,
}

impl Path {
    fn new() -> Path {
        let mut mb = builder::Builder::new();
        let columns: Vec<column::Id> = (0..COLUMNS)
            .map(|_| mb.add_integer(0, 1).unwrap())
            .collect();
        let pairs: Vec<[column::Id; 2]> = columns
            .windows(2)
            .map(|pair| pair.try_into().unwrap())
            .collect();
        let kind = |kind: usize| -> Vec<[column::Id; 2]> {
            pairs.iter().skip(kind).step_by(4).copied().collect()
        };
        let (linear, cards) = (kind(0), kind(1));
        for (tag, pair) in (0..).zip(&linear) {
            mb.add_linear_domain(
                pair.map(|column| (column, 1)).to_vec(),
                domain::Range::AtLeast(1),
                constraint::Origin::Model(constraint::Tag::new(tag)),
            )
            .unwrap();
        }
        for (tag, pair) in (1_000..).zip(&cards) {
            mb.add_cardinality(
                *pair,
                constraint::CardinalitySense::AtLeast,
                1,
                constraint::Origin::Model(constraint::Tag::new(tag)),
            )
            .unwrap();
        }
        let costs = |step: i64| -> Vec<i64> {
            (0..7_i64)
                .cycle()
                .map(|at| step * at % 7 + 1)
                .take(COLUMNS)
                .collect()
        };
        let levels = [costs(3), costs(5)];
        // The second level is maximized, so its minimized costs are the negated ones.
        for (sense, sign, costs) in [
            (objective::Sense::Minimize, 1, &levels[0]),
            (objective::Sense::Maximize, -1, &levels[1]),
        ] {
            let terms = columns
                .iter()
                .zip(costs)
                .map(|(&c, &cost)| (c, sign * cost));
            mb.add_level(sense, terms, 11_i64, objective::HoldRule::exact())
                .unwrap();
        }
        let prob: problem::Problem = mb.build().unwrap();
        let lp_pol = policy::LpBridgePolicy::default();
        let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
        for pair in kind(2) {
            let terms = pair.map(|column| (column, 1));
            lp.append_global_integer_row(&terms, domain::Range::AtLeast(1))
                .unwrap();
        }
        for pair in kind(3) {
            let terms = pair.map(|column| (column, 1));
            lp.append_integer_row(&terms, domain::Range::AtLeast(1))
                .unwrap();
        }
        Path {
            columns,
            levels,
            linear,
            cards,
            lp,
            fixed: None,
        }
    }

    // Holds `column` at one.
    fn fix(&mut self, column: column::Id) {
        let _ = self
            .lp
            .tighten_column(column, domain::Side::Lower, 1)
            .unwrap();
        self.fixed = Some(column);
    }

    fn solve(&mut self, cutoff: Option<i64>) -> session::LpOutcome {
        let req = session::LpRequest::from_policy(&self.lp.policy()).with_cutoff(cutoff);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let outcome = self.lp.solve(req, None, &mut clk).unwrap();
        // Reading the proof costs the search nothing.
        let (spent, counters) = (clk.spent_sub_ticks(), self.lp.counters());
        let _ = self.lp.cutoff_proof().unwrap();
        assert_eq!(
            (clk.spent_sub_ticks(), self.lp.counters()),
            (spent, counters)
        );
        outcome
    }

    // Checks the proof of a solve cut off at `cutoff` against sums over the rows it names; how many
    // were linear rows, cardinality rows, global cuts and local rows.
    fn check(&mut self, cutoff: i64) -> [u32; 4] {
        let safe_bound = match self.solve(Some(cutoff)) {
            session::LpOutcome::Cutoff { safe_bound } => safe_bound,
            other => panic!("expected a cutoff, got {other:?}"),
        };
        let proof = self.lp.cutoff_proof().unwrap().expect("a proof");
        assert_eq!(self.lp.cutoff_proof().unwrap().as_ref(), Some(&proof));
        assert_eq!((proof.cutoff(), proof.safe_bound()), (cutoff, safe_bound));
        assert_eq!(
            Some(proof.objective_slot()),
            self.lp.active_objective_slot()
        );

        let whole =
            |value: i64| num_rational::BigRational::from_integer(num_bigint::BigInt::from(value));
        let costs = self.levels.get(proof.objective_slot()).unwrap();
        let mut reduced: Vec<num_rational::BigRational> =
            costs.iter().map(|&cost| whole(cost)).collect();
        let mut total = num_rational::BigRational::zero();
        let mut kinds = [0; 4];
        for entry in proof.rows() {
            let (kind, pair) = match &entry.origin {
                session::FarkasRowOrigin::LinearRow(slot) => (0, *self.linear.get(*slot).unwrap()),
                session::FarkasRowOrigin::CardinalityRow(slot) => {
                    (1, *self.cards.get(*slot).unwrap())
                }
                session::FarkasRowOrigin::GlobalCut { terms, range } => (2, cut(terms, *range)),
                session::FarkasRowOrigin::NodeLocal { terms, range } => (3, cut(terms, *range)),
            };
            *kinds.get_mut(kind).unwrap() += 1;
            let y = entry.multiplier.to_rational().to_big_rational();
            // Two unit columns add up to 1 at least and to 2 at most.
            total += &y * whole(if y.is_positive() { 1 } else { 2 });
            for column in pair {
                *reduced.get_mut(column.slot()).unwrap() -= &y;
            }
        }
        for (column, cost) in self.columns.iter().zip(reduced) {
            let lower = i64::from(self.fixed == Some(*column));
            total += &cost * whole(if cost.is_positive() { lower } else { 1 });
        }

        let stated = number::Rational::from_value(safe_bound.value()).to_big_rational();
        assert_eq!(total, stated);
        assert!(total > whole(cutoff));
        kinds
    }

    // A cutoff at that share of the active level's optimum.
    fn cutoff(&mut self, share: f64) -> i64 {
        match self.solve(None) {
            session::LpOutcome::Optimal {
                objective_approx, ..
            } => (share * objective_approx).floor() as i64,
            other => panic!("expected an optimum, got {other:?}"),
        }
    }
}

fn cut(terms: &[(column::Id, i64)], range: domain::Range) -> [column::Id; 2] {
    assert_eq!(range, domain::Range::AtLeast(1));
    assert!(terms.iter().all(|&(_, value)| value == 1));
    let columns: Vec<column::Id> = terms.iter().map(|&(column, _)| column).collect();
    columns.try_into().unwrap()
}

// A fresh path cut off at `share` of the level in `slot`, a column fixed if `fixed`, its proof
// checked, with the rows it named.
fn cut_off(slot: usize, fixed: bool, share: f64) -> (Path, [u32; 4]) {
    let stand = || {
        let mut path = Path::new();
        path.lp.activate_objective(slot).unwrap();
        if fixed {
            path.fix(*path.columns.get(COLUMNS / 2).unwrap());
        }
        path
    };
    let cutoff = stand().cutoff(share);
    let mut path = stand();
    let kinds = path.check(cutoff);
    (path, kinds)
}

#[test]
fn a_cutoff_proof_names_its_rows_and_proves_its_bound_at_every_level() {
    for slot in [0, 1] {
        for fixed in [false, true] {
            let mut runs = [(); 2].map(|()| cut_off(slot, fixed, 0.7).0);
            let [first, second] = runs.each_mut().map(|path| path.lp.cutoff_proof().unwrap());
            assert!(first.is_some());
            assert_eq!(first, second);
        }
    }
}

#[test]
fn a_cutoff_proof_near_the_optimum_rests_on_every_kind_of_row() {
    let (_, kinds) = cut_off(0, false, 0.95);
    assert!(kinds.iter().all(|&count| count > 0), "{kinds:?}");
}

#[test]
fn only_a_standing_cutoff_has_a_proof() {
    let mut path = Path::new();
    assert_eq!(path.lp.cutoff_proof(), Ok(None));
    let _ = path.cutoff(0.7);
    assert_eq!(path.lp.cutoff_proof(), Ok(None));

    let changes: [fn(&mut Path); 7] = [
        |path| path.fix(*path.columns.first().unwrap()),
        |path| path.lp.activate_objective(1).unwrap(),
        |path| {
            let terms = [(*path.columns.first().unwrap(), 1)];
            path.lp
                .append_integer_row(&terms, domain::Range::AtLeast(1))
                .unwrap();
        },
        |path| {
            let _ = path
                .lp
                .restrict_linear_row(0, domain::Side::Upper, 1)
                .unwrap();
        },
        |path| {
            let hold = path.lp.hold();
            path.lp.resume(&hold).unwrap();
        },
        |path| {
            assert!(matches!(
                path.solve(None),
                session::LpOutcome::Optimal { .. }
            ))
        },
        |path| {
            for column in path.columns.iter().take(2) {
                let _ = path
                    .lp
                    .tighten_column(*column, domain::Side::Upper, 0)
                    .unwrap();
            }
            let outcome = path.solve(Some(1));
            assert!(matches!(outcome, session::LpOutcome::Infeasible { .. }));
            assert!(path.lp.last_farkas_ray().is_some());
        },
    ];
    for change in changes {
        let (mut path, _) = cut_off(0, false, 0.7);
        assert!(path.lp.last_farkas_ray().is_none());
        change(&mut path);
        assert_eq!(path.lp.cutoff_proof(), Ok(None));
    }
}

// The proof would name a row whose range is not the model's.
#[test]
fn a_restricted_base_row_leaves_a_cutoff_without_a_proof() {
    let cutoff = Path::new().cutoff(0.7);
    let mut path = Path::new();
    let _ = path
        .lp
        .restrict_linear_row(0, domain::Side::Upper, 1)
        .unwrap();
    let outcome = path.solve(Some(cutoff));
    assert!(matches!(outcome, session::LpOutcome::Cutoff { .. }));
    assert_eq!(path.lp.cutoff_proof(), Ok(None));
}
