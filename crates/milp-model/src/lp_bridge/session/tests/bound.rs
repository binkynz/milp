//! Bound proofs of optima against big rationals summed from the data each LP was written with.

use num_traits::{Signed as _, Zero as _};

use milp_core::problem::{builder, column, constraint, objective};
use milp_core::{clock, domain};
use milp_exact::number;

use crate::lp_bridge::{basis, session};
use crate::policy;

type Rational = num_rational::BigRational;
type Sides = (Option<i64>, Option<i64>);
type Terms = Vec<(column::Id, i64)>;

const BINARIES: usize = 4;

#[derive(Clone, Debug, PartialEq)]
struct Row {
    terms: Terms,
    range: domain::Range,
}

// An LP as it was written, with a point that meets every row and box, beside the session on it.
struct Node {
    built: Vec<Sides>,
    stood: Vec<Sides>,
    // Minimized costs by level, each over its greatest common divisor as a level keeps them.
    levels: [Vec<i64>; 2],
    linear: Vec<Row>,
    cards: Vec<Row>,
    global: Vec<Row>,
    local: Vec<Row>,
    witness: Vec<i64>,
    lp: session::LpSession,
}

// Names the case a failed check came from.
struct Case(u64);

impl Drop for Case {
    fn drop(&mut self) {
        if std::thread::panicking() {
            eprintln!("failed at case {}", self.0);
        }
    }
}

struct Draw(clock::DeterministicRng);

impl Draw {
    // One of `low..=high`.
    fn within(&mut self, low: i64, high: i64) -> i64 {
        let width = u64::try_from(high - low).unwrap() + 1;
        low + i64::try_from(self.0.next_bounded(width)).unwrap()
    }

    fn one_in(&mut self, among: i64) -> bool {
        self.within(1, among) == 1
    }

    fn scale(&mut self) -> i64 {
        1 << (12 * self.within(0, 2))
    }

    // A row over some of `columns` that the witness meets.
    fn row(&mut self, witness: &[i64], scale: i64) -> Row {
        let mut terms: Terms = Vec::new();
        for slot in 0..witness.len() {
            let value = if self.one_in(2) {
                self.within(-4, 5)
            } else {
                0
            };
            if value != 0 {
                terms.push((id(slot), value * scale));
            }
        }
        if terms.is_empty() {
            terms.push((id(0), scale));
        }
        let at = dot(&terms, witness);
        let (below, above) = (self.within(0, 2) * scale, self.within(0, 2) * scale);
        let range = match self.within(0, 4) {
            0 | 1 => domain::Range::AtLeast(at - below),
            2 => domain::Range::AtMost(at + above),
            3 => domain::Range::Equal(at),
            _ => domain::Range::between(at - below, at + above + 1).unwrap(),
        };
        Row { terms, range }
    }
}

fn id(slot: usize) -> column::Id {
    column::Id::new(u32::try_from(slot).unwrap())
}

fn whole(value: i64) -> Rational {
    Rational::from_integer(num_bigint::BigInt::from(value))
}

fn gcd(left: i64, right: i64) -> i64 {
    if right == 0 {
        left.abs()
    } else {
        gcd(right, left % right)
    }
}

fn dot(terms: &[(column::Id, i64)], point: &[i64]) -> i64 {
    terms
        .iter()
        .map(|&(column, value)| value * point.get(column.slot()).unwrap())
        .sum()
}

// The least of weight · x over the sides; the LP must have the side it is at.
fn least(weight: &Rational, (lower, upper): Sides) -> Rational {
    if weight.is_zero() {
        return Rational::zero();
    }
    let side = if weight.is_positive() { lower } else { upper };
    weight * whole(side.expect("a side the LP has"))
}

impl Node {
    // The LP numbered `case`, no column of it open unless `open`.
    fn new(case: u64, open: bool) -> Node {
        let rng = clock::DeterministicRng::new(case, 0, 0, clock::WorkerId::MAIN);
        let mut draw = Draw(rng);
        let mut mb = builder::Builder::new();
        let (mut built, mut witness) = (Vec::new(), Vec::new());
        for slot in 0..usize::try_from(draw.within(6, 10)).unwrap() {
            let binary = slot < BINARIES;
            let at = if binary {
                draw.within(0, 1)
            } else {
                draw.within(-6, 6)
            };
            let mut sides = if binary {
                (Some(0), Some(1))
            } else {
                (Some(at - draw.within(0, 5)), Some(at + draw.within(0, 5)))
            };
            if open && !binary {
                if draw.one_in(8) {
                    sides.0 = None;
                }
                if draw.one_in(8) {
                    sides.1 = None;
                }
            }
            let side = |side: Option<i64>| side.map_or(column::Side::Free, column::Side::Finite);
            let kind = if binary {
                column::Integrality::Integer
            } else {
                column::Integrality::Continuous
            };
            let column = column::Column::sided(side(sides.0), side(sides.1), kind).unwrap();
            assert_eq!(mb.add_column(column).unwrap(), id(slot));
            built.push(sides);
            witness.push(at);
        }

        let mut tag = 0;
        let mut origin = || {
            tag += 1;
            constraint::Origin::Model(constraint::Tag::new(tag))
        };
        let linear: Vec<Row> = (0..draw.within(1, 5))
            .map(|_| {
                let scale = draw.scale();
                draw.row(&witness, scale)
            })
            .collect();
        for row in &linear {
            mb.add_linear_domain(row.terms.clone(), row.range, origin())
                .unwrap();
        }
        let cards: Vec<Row> = (0..draw.within(0, 2))
            .map(|_| {
                let first = usize::try_from(draw.within(0, 1)).unwrap();
                let terms: Terms = (first..BINARIES).map(|slot| (id(slot), 1)).collect();
                let at = u32::try_from(dot(&terms, &witness)).unwrap();
                let sense = match draw.within(0, 3) {
                    0 | 1 => constraint::CardinalitySense::AtLeast,
                    2 => constraint::CardinalitySense::AtMost,
                    _ => constraint::CardinalitySense::Equal,
                };
                let columns = terms.iter().map(|&(column, _)| column);
                mb.add_cardinality(columns, sense, at, origin()).unwrap();
                let range = sense.to_domain_range(at);
                Row { terms, range }
            })
            .collect();

        // The second level is maximized, so its minimized costs are the negated ones.
        let levels = [
            (objective::Sense::Minimize, 1),
            (objective::Sense::Maximize, -1),
        ]
        .map(|(sense, sign)| -> Vec<i64> {
            let scale = draw.scale();
            let costs: Vec<i64> = built.iter().map(|_| draw.within(-9, 9) * scale).collect();
            let terms = (0..).map(id).zip(costs.iter().map(|cost| sign * cost));
            let offset = draw.within(-1_000, 1_000);
            mb.add_level(sense, terms, offset, objective::HoldRule::exact())
                .unwrap();
            let shared = costs.iter().fold(0, |shared, &cost| gcd(shared, cost));
            costs.iter().map(|cost| cost / shared.max(1)).collect()
        });
        // The problem keeps a row over the first level's costs, which holds nothing yet.
        let mut linear = linear;
        linear.push(Row {
            terms: (0..).map(id).zip(levels[0].iter().copied()).collect(),
            range: domain::Range::AtMost(i64::MAX),
        });
        let mut policy = policy::LpBridgePolicy::default();
        if draw.one_in(2) {
            policy.scaling = policy::ScalingMode::Equilibrated;
        }
        let lp = session::LpSession::from_problem(&mb.build().unwrap(), policy).unwrap();
        let mut node = Node {
            stood: built.clone(),
            built,
            levels,
            linear,
            cards,
            global: Vec::new(),
            local: Vec::new(),
            witness,
            lp,
        };
        node.cut(&mut draw);
        let slot = usize::from(draw.one_in(3));
        node.lp.activate_objective(slot).unwrap();
        node.tighten(&mut draw);
        node
    }

    // Adds global, local and rational cuts, and local ones that are dropped again: enough of those
    // to rebuild the engine, or one that stays deactivated.
    fn cut(&mut self, draw: &mut Draw) {
        let mut dropped: Vec<basis::DynamicRowId> = Vec::new();
        for _ in 0..if draw.one_in(6) {
            18
        } else {
            draw.within(0, 1)
        } {
            let row = draw.row(&self.witness, 1);
            let row = self.lp.append_integer_row(&row.terms, row.range);
            dropped.push(row.unwrap());
        }
        for _ in 0..draw.within(0, 2) {
            let scale = draw.scale();
            let row = draw.row(&self.witness, scale);
            self.lp
                .append_global_integer_row(&row.terms, row.range)
                .unwrap();
            self.global.push(row);
        }
        for _ in 0..draw.within(0, 2) {
            let row = draw.row(&self.witness, 1);
            self.lp.append_integer_row(&row.terms, row.range).unwrap();
            self.local.push(row);
        }
        if draw.one_in(2) {
            // The row over 6, whose terms the session brings back to whole numbers.
            let row = draw.row(&self.witness, 1);
            let sixth = |value: i64| whole(value) / whole(6);
            let terms: Vec<(column::Id, Rational)> = row
                .terms
                .iter()
                .map(|&(column, value)| (column, sixth(value)))
                .collect();
            let (lower, upper) = row.range.bounds();
            let (lower, upper) = (lower.map(sixth), upper.map(sixth));
            self.lp
                .append_scaled_cut(&terms, lower.as_ref(), upper.as_ref())
                .unwrap();
            let kept = self.lp.active_dynamic_cut_rows();
            let kept = kept.last().unwrap();
            let row = Row {
                terms: kept.terms.to_vec(),
                range: kept.range,
            };
            let at = dot(&row.terms, &self.witness);
            assert!(row.range.contains(i128::from(at)));
            self.local.push(row);
        }
        let _ = self.lp.deactivate_dynamic_cuts(&dropped).unwrap();
    }

    // Moves up to two sides nearer the witness.
    fn tighten(&mut self, draw: &mut Draw) {
        for _ in 0..draw.within(0, 2) {
            let slot = usize::try_from(draw.within(0, 5)).unwrap();
            let (at, slack) = (*self.witness.get(slot).unwrap(), draw.within(0, 2));
            let (lower, upper) = self.stood.get_mut(slot).unwrap();
            let (side, value) = if draw.one_in(2) {
                let value = lower.map_or(at - slack, |now| now.max(at - slack));
                *lower = Some(value);
                (domain::Side::Lower, value)
            } else {
                let value = upper.map_or(at + slack, |now| now.min(at + slack));
                *upper = Some(value);
                (domain::Side::Upper, value)
            };
            let _ = self.lp.tighten_column(id(slot), side, value).unwrap();
        }
    }

    fn open(&self) -> bool {
        self.built
            .iter()
            .any(|(lower, upper)| lower.is_none() || upper.is_none())
    }

    fn solve(&mut self, cutoff: Option<i64>, mode: policy::BoundEvalMode) -> session::LpOutcome {
        let req = session::LpRequest::from_policy(&self.lp.policy())
            .with_cutoff(cutoff)
            .with_bound_mode(mode);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        self.lp.solve(req, None, &mut clk).unwrap()
    }

    // The row's own sides, each narrowed to what the built boxes alone imply.
    fn sides(&self, row: &Row) -> Sides {
        let reach = |least: bool| {
            row.terms.iter().try_fold(0, |total, &(column, value)| {
                let (lower, upper) = *self.built.get(column.slot()).unwrap();
                let side = if (value > 0) == least { lower } else { upper };
                Some(total + value * side?)
            })
        };
        let (lower, upper) = row.range.bounds();
        (
            lower.max(reach(true)),
            [upper, reach(false)].into_iter().flatten().min(),
        )
    }

    // Checks by weak duality that `proof` proves its bound exactly, from the written rows it names;
    // how many were linear rows, cardinality rows, global cuts and local rows.
    fn check(&self, proof: &session::BoundProof) -> [u32; 4] {
        assert_eq!(
            Some(proof.objective_slot()),
            self.lp.active_objective_slot()
        );
        let costs = self.levels.get(proof.objective_slot()).unwrap();
        let mut reduced: Vec<Rational> = costs.iter().map(|&cost| whole(cost)).collect();
        let mut total = Rational::zero();
        let mut kinds = [0; 4];
        for entry in proof.rows() {
            let (kind, row) = match &entry.origin {
                session::FarkasRowOrigin::LinearRow(slot) => {
                    (0, self.linear.get(*slot).unwrap().clone())
                }
                session::FarkasRowOrigin::CardinalityRow(slot) => {
                    (1, self.cards.get(*slot).unwrap().clone())
                }
                session::FarkasRowOrigin::GlobalCut { terms, range } => {
                    (2, written(&self.global, terms, *range))
                }
                session::FarkasRowOrigin::NodeLocal { terms, range } => {
                    (3, written(&self.local, terms, *range))
                }
            };
            *kinds.get_mut(kind).unwrap() += 1;
            let y = entry.multiplier.to_rational().to_big_rational();
            assert!(!y.is_zero());
            total += least(&y, self.sides(&row));
            for (column, value) in row.terms {
                *reduced.get_mut(column.slot()).unwrap() -= &y * whole(value);
            }
        }
        for (cost, &sides) in reduced.iter().zip(&self.stood) {
            total += least(cost, sides);
        }

        let safe_bound = proof.safe_bound().value();
        assert_eq!(
            total,
            number::Rational::from_value(safe_bound).to_big_rational()
        );
        let paid: i64 = costs.iter().zip(&self.witness).map(|(c, x)| c * x).sum();
        assert!(total <= whole(paid));
        kinds
    }

    // Solves to an optimum and checks its proof, if the bound has one.
    fn optimum(&mut self, mode: policy::BoundEvalMode) -> Option<(f64, session::BoundProof)> {
        let session::LpOutcome::Optimal {
            objective_approx,
            safe_bound,
            ..
        } = self.solve(None, mode)
        else {
            // Only an open column leaves an LP that has a point without an optimum.
            assert!(self.open());
            assert_eq!(self.lp.bound_proof(), Ok(None));
            return None;
        };
        let counters = self.lp.counters();
        let proof = self.lp.bound_proof().unwrap();
        assert_eq!(self.lp.bound_proof().unwrap(), proof);
        assert_eq!(self.lp.counters(), counters);
        assert_eq!(self.lp.cutoff_proof(), Ok(None));
        let Some(proof) = proof else {
            // Only an open column needs a correction, whose multipliers are not dyadic.
            assert!(self.open());
            return None;
        };
        assert_eq!(Some(proof.safe_bound()), safe_bound);
        let _ = self.check(&proof);
        Some((objective_approx, proof))
    }
}

// The row of `rows` that a proof names by its terms and range.
fn written(rows: &[Row], terms: &[(column::Id, i64)], range: domain::Range) -> Row {
    let named = Row {
        terms: terms.to_vec(),
        range,
    };
    assert!(rows.contains(&named), "{named:?} is not a standing row");
    named
}

// What a run of cases met: the rows its proofs named by kind, its optima with a proof, those past
// their cutoff, and its cutoffs with one.
#[derive(Debug, Default)]
struct Met {
    kinds: [u32; 4],
    optima: u32,
    dominated: u32,
    cutoffs: u32,
}

fn run(case: u64, met: &mut Met) {
    let _case = Case(case);
    let mut node = Node::new(case, true);
    let modes = [
        policy::BoundEvalMode::Direct,
        policy::BoundEvalMode::Each,
        policy::BoundEvalMode::Asked,
    ];
    let mode = *modes
        .iter()
        .cycle()
        .nth(usize::try_from(case % 3).unwrap())
        .unwrap();
    let Some((objective, proof)) = node.optimum(mode) else {
        return;
    };
    met.optima += 1;
    for (total, count) in met.kinds.iter_mut().zip(node.check(&proof)) {
        *total += count;
    }

    // The same LP again under a cutoff below its optimum, then in a node below it.
    let cutoff = objective.floor() as i64 - 1;
    let mut again = Node::new(case, true);
    match again.solve(Some(cutoff), mode) {
        session::LpOutcome::Cutoff { safe_bound } => {
            assert_eq!(again.lp.bound_proof(), Ok(None));
            if let Some(proof) = again.lp.cutoff_proof().unwrap() {
                assert_eq!((proof.cutoff(), proof.safe_bound()), (cutoff, safe_bound));
                let _ = again.check(proof.bound());
                met.cutoffs += 1;
            }
        }
        session::LpOutcome::Optimal { safe_bound, .. } => {
            assert_eq!(again.lp.cutoff_proof(), Ok(None));
            let proof = again.lp.bound_proof().unwrap().expect("the proof above");
            assert_eq!(Some(proof.safe_bound()), safe_bound);
            let _ = again.check(&proof);
            met.dominated += u32::from(proof.safe_bound().exceeds(cutoff));
        }
        other => panic!("expected a bound, got {other:?}"),
    }
    let rng = clock::DeterministicRng::new(case, 1, 0, clock::WorkerId::MAIN);
    node.tighten(&mut Draw(rng));
    let _ = node.optimum(mode);
}

// Honors `PROPTEST_CASES`, as every property does.
fn cases() -> u64 {
    std::env::var("PROPTEST_CASES")
        .ok()
        .and_then(|cases| cases.parse().ok())
        .unwrap_or(256)
}

#[test]
fn every_bound_proof_proves_its_bound_from_the_written_rows() {
    std::thread::scope(|scope| {
        for lane in 0..4 {
            scope.spawn(move || {
                let mut met = Met::default();
                for case in (lane..cases()).step_by(4) {
                    run(case, &mut met);
                }
            });
        }
    });
}

// The property above says nothing if its proofs miss a kind of row or are never past a cutoff.
#[test]
fn sampled_optima_have_proofs_of_every_kind() {
    let mut met = Met::default();
    for case in 0..200 {
        run(case, &mut met);
    }
    assert!(met.kinds.iter().all(|&count| count >= 10), "{met:?}");
    assert!(
        met.optima >= 100
            && met.dominated >= 10
            && met.cutoffs >= 50
            && met.dominated + met.cutoffs >= 150,
        "{met:?}"
    );
}

// The first closed LP whose optimum rests on a row, solved.
fn stood() -> Node {
    (0..)
        .find_map(|case| {
            let mut node = Node::new(case, false);
            let (_, proof) = node.optimum(policy::BoundEvalMode::Direct).unwrap();
            (!proof.rows().is_empty()).then_some(node)
        })
        .unwrap()
}

#[test]
fn only_a_standing_optimum_has_a_proof() {
    assert_eq!(Node::new(0, false).lp.bound_proof(), Ok(None));

    let changes: [fn(&mut Node); 6] = [
        |node| {
            let at = *node.witness.last().unwrap();
            let last = id(node.witness.len() - 1);
            for side in [domain::Side::Lower, domain::Side::Upper] {
                let _ = node.lp.tighten_column(last, side, at).unwrap();
            }
        },
        |node| {
            let slot = 1 - node.lp.active_objective_slot().unwrap();
            node.lp.activate_objective(slot).unwrap();
        },
        |node| {
            let terms = [(id(0), 1)];
            node.lp
                .append_integer_row(&terms, domain::Range::AtLeast(0))
                .unwrap();
        },
        |node| {
            let hold = node.lp.hold();
            node.lp.resume(&hold).unwrap();
        },
        |node| {
            let mark = node.lp.mark();
            node.lp.undo(mark).unwrap();
        },
        |node| {
            // Nothing read a bound to prove.
            let outcome = node.solve(None, policy::BoundEvalMode::SteeringOnly);
            assert!(matches!(
                outcome,
                session::LpOutcome::Optimal {
                    safe_bound: None,
                    ..
                }
            ));
        },
    ];
    for change in changes {
        let mut node = stood();
        assert!(node.lp.bound_proof().unwrap().is_some());
        change(&mut node);
        assert_eq!(node.lp.bound_proof(), Ok(None));
    }
}

// The proof would name a row whose range is not the model's.
#[test]
fn a_restricted_base_row_leaves_an_optimum_without_a_proof() {
    let mut node = stood();
    let bounds = node.lp.linear_row_bounds(0).unwrap();
    let _ = node
        .lp
        .restrict_linear_row(0, domain::Side::Upper, bounds.upper())
        .unwrap();
    let outcome = node.solve(None, policy::BoundEvalMode::Direct);
    assert!(matches!(
        outcome,
        session::LpOutcome::Optimal {
            safe_bound: Some(_),
            ..
        }
    ));
    assert_eq!(node.lp.bound_proof(), Ok(None));
}
