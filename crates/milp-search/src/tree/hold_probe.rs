//! Exact cross-level domain propagation and bounded binary probing off newly installed held rows.
//!
//! # References
//!
//! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer programming problems. ORSA Journal on Computing 6(4):445-454.
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.

use std::cmp::Reverse;

use milp_core::control::work;
use milp_core::invariant;
use milp_core::lp::{self, change, column, domain, map, objective, propagation, row, trail};
use milp_core::model::column as core_column;
use milp_core::model::level;
use milp_core::space::{self, hold, shared, validity};
use milp_simplex::{bound, column as engine_column, row as engine_row};

use crate::tree::lowered;

/// Borrowed handles and parameters for one [`HoldProbe::run`] pass at a level transition.
pub(crate) struct Request<'a, S, A> {
    pub(crate) lp: &'a mut lp::NodeLp,
    pub(crate) shared: &'a mut S,
    pub(crate) domain: &'a A,
    pub(crate) applied_before: usize,
    pub(crate) level: level::Id,
    pub(crate) weights: work::Weights,
    pub(crate) grain: work::Grain,
}

/// Whether [`HoldProbe::run`] committed any bound tightening to the level base.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Effect {
    /// No bound tightening was committed (or the pass rolled back on infeasibility).
    #[default]
    Unchanged,
    /// At least one bound tightening was committed to the trail base and published.
    Applied,
}

/// Deterministic summary returned by [`HoldProbe::run`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Outcome {
    pub(crate) touched: u64,
    pub(crate) fixed: u64,
    pub(crate) effect: Effect,
}

/// Runs exact `i128` activity propagation and bounded binary probing off newly added held rows.
#[derive(Clone, Copy)]
pub(crate) struct HoldProbe {
    level: level::Id,
    weights: work::Weights,
    grain: work::Grain,
}

impl HoldProbe {
    const MAX_CANDIDATES: usize = 64;
    const MAX_PROBE_TOUCHED: u64 = 65_536;
    const MAX_SLACK_MULT: i128 = 4;

    pub(crate) fn run<S, A>(req: Request<'_, S, A>) -> Result<Outcome, invariant::Error>
    where
        S: shared::Shared<Witness = A::Witness>,
        A: lowered::Lowered,
    {
        let steering = req.lp.trail().steering();
        let map = req.lp.formulation().map();
        let Some(start) = domain::Domain::read(req.lp.engine(), map, steering.clone()) else {
            return Ok(Outcome::default());
        };
        let initial = req.lp.mark();
        let step_a =
            propagation::Propagator::new(req.lp.formulation(), req.level, req.weights, req.grain)
                .run_sided(req.lp.engine(), &start, &steering);
        let mut s = ProbeSession {
            probe: HoldProbe {
                level: req.level,
                weights: req.weights,
                grain: req.grain,
            },
            state: ProbeDomain {
                boxes: Vec::new(),
                steering,
                trial: Vec::new(),
            },
            stats: Outcome {
                touched: step_a.touched(),
                ..Outcome::default()
            },
            probe_touched: 0,
            published: Vec::new(),
        };
        let abort = |lp: &mut lp::NodeLp, touched| {
            lp.undo(initial)
                .map_err(|e| invariant::Error::engine(&"search::hold_probe::rollback", &e))?;
            let _ = (lp.take_trailed(), lp.take_untrailed());
            Ok(Outcome {
                touched,
                ..Outcome::default()
            })
        };
        match step_a {
            propagation::Propagated::Empty { .. } => return Ok(s.stats),
            propagation::Propagated::Tightened {
                domain,
                changes,
                log,
                ..
            } if !changes.is_empty() => {
                if s.apply_propagated(req.lp, domain, changes, log)? == lp::Arrival::Empty {
                    return abort(req.lp, s.stats.touched);
                }
            }
            propagation::Propagated::Tightened { .. } => s.state.boxes = start.into_parts().0,
        }

        // Step B: bounded binary probing on unfixed binary columns in newly held row(s).
        let newly_held = req.shared.held().get(req.applied_before..).unwrap_or(&[]);
        let candidates = collect_candidates(req.lp, newly_held, &s.state);
        s.state.trial = s.state.boxes.clone();
        for col in candidates {
            if s.probe_touched >= HoldProbe::MAX_PROBE_TOUCHED {
                break;
            }
            if s.probe_candidate(req.lp, col)? == lp::Arrival::Empty {
                return abort(req.lp, s.stats.touched);
            }
        }

        if s.stats.effect == Effect::Applied {
            req.lp.commit_base();
            let _ = (req.lp.take_trailed(), req.lp.take_untrailed());
            debug_assert!(req.lp.consistent(), "trail must match engine");
            publish_fixings(req.lp, req.shared, req.domain, req.level, &s.published);
        }

        Ok(s.stats)
    }
}

struct ProbeDomain {
    boxes: Vec<domain::Interval>,
    steering: Vec<engine_column::Steering>,
    trial: Vec<domain::Interval>,
}

impl ProbeDomain {
    fn is_binary(&self, col: column::Id, map: &map::Map) -> bool {
        let slot = col.slot();
        let int = map.integrality(col) == Some(core_column::Integrality::Integer);
        let bit = self
            .boxes
            .get(slot)
            .is_some_and(|i| i.lower() == 0 && i.upper() == 1);
        let free = self
            .steering
            .get(slot)
            .copied()
            .is_some_and(engine_column::Steering::any);
        int && bit && !free
    }
}

struct ProbeSession {
    probe: HoldProbe,
    state: ProbeDomain,
    stats: Outcome,
    probe_touched: u64,
    published: Vec<change::Change>,
}

impl ProbeSession {
    fn probe_candidate(
        &mut self,
        lp: &mut lp::NodeLp,
        col: column::Id,
    ) -> Result<lp::Arrival, invariant::Error> {
        if !self.state.is_binary(col, lp.formulation().map()) {
            return Ok(lp::Arrival::Ready);
        }
        let propagation::Propagated::Tightened {
            domain: d1,
            changes: c1,
            log: l1,
            ..
        } = self.run_trial(lp, col, Some(1))
        else {
            if self.apply_fix(lp, change::Change::new(col, bound::Side::Upper, 0))?
                == lp::Arrival::Empty
            {
                return Ok(lp::Arrival::Empty);
            }
            return match self.run_trial(lp, col, None) {
                propagation::Propagated::Empty { .. } => Ok(lp::Arrival::Empty),
                propagation::Propagated::Tightened {
                    domain,
                    changes,
                    log,
                    ..
                } if !changes.is_empty() => self.apply_propagated(lp, domain, changes, log),
                propagation::Propagated::Tightened { .. } => Ok(lp::Arrival::Ready),
            };
        };
        if self.probe_touched >= HoldProbe::MAX_PROBE_TOUCHED {
            return Ok(lp::Arrival::Ready);
        }
        let zero_empty = matches!(
            self.run_trial(lp, col, Some(0)),
            propagation::Propagated::Empty { .. }
        );
        if zero_empty {
            if self.apply_fix(lp, change::Change::new(col, bound::Side::Lower, 1))?
                == lp::Arrival::Empty
            {
                return Ok(lp::Arrival::Empty);
            }
            if !c1.is_empty() {
                return self.apply_propagated(lp, d1, c1, l1);
            }
        }
        Ok(lp::Arrival::Ready)
    }

    fn run_trial(
        &mut self,
        lp: &lp::NodeLp,
        col: column::Id,
        val: Option<i64>,
    ) -> propagation::Propagated {
        self.state.trial.clone_from(&self.state.boxes);
        if let Some((v, slot)) = val.zip(self.state.trial.get_mut(col.slot())) {
            *slot = domain::Interval::new(v, v);
        }
        let trial = domain::Domain::new(std::mem::take(&mut self.state.trial));
        let prop = propagation::Propagator::new(
            lp.formulation(),
            self.probe.level,
            self.probe.weights,
            self.probe.grain,
        )
        .run_sided_changed(lp.engine(), &trial, &self.state.steering, Some(&[col]));
        self.state.trial = trial.into_parts().0;
        self.probe_touched = self.probe_touched.saturating_add(prop.touched());
        self.stats.touched = self.stats.touched.saturating_add(prop.touched());

        prop
    }

    fn apply_fix(
        &mut self,
        lp: &mut lp::NodeLp,
        ch: change::Change,
    ) -> Result<lp::Arrival, invariant::Error> {
        let reason = trail::Reason::Fixing(trail::FixingRef::new(0));
        if lp.tighten(&[ch], reason, 0)? == lp::Arrival::Empty {
            return Ok(lp::Arrival::Empty);
        }
        self.stats.effect = Effect::Applied;
        self.stats.fixed = self.stats.fixed.saturating_add(1);
        self.published.push(ch);
        if let Some(slot) = self.state.boxes.get_mut(ch.column().slot()) {
            *slot = slot.narrowed(&ch);
        }
        self.state.steering = lp.trail().steering();
        Ok(lp::Arrival::Ready)
    }

    fn apply_propagated(
        &mut self,
        lp: &mut lp::NodeLp,
        tightened: domain::Domain,
        changes: Vec<change::Change>,
        log: Vec<propagation::Derived>,
    ) -> Result<lp::Arrival, invariant::Error> {
        if lp.propagate(&changes, &log, 0)? == lp::Arrival::Empty {
            return Ok(lp::Arrival::Empty);
        }
        self.stats.effect = Effect::Applied;
        self.published.extend(changes);
        self.state.boxes = tightened.into_parts().0;
        self.state.steering = lp.trail().steering();
        Ok(lp::Arrival::Ready)
    }
}

fn collect_candidates(
    lp: &lp::NodeLp,
    newly_held: &[hold::Hold],
    state: &ProbeDomain,
) -> Vec<column::Id> {
    let (f, sources) = (lp.formulation(), lp.trail().sources());
    let (rows, map) = (f.rows(), f.map());
    let find_row = |id| match rows.binary_search_by_key(&id, row::Row::id) {
        Ok(i) => rows.get(i),
        Err(_) => rows.iter().find(|r| r.id() == id),
    };
    let engine_row_bounds = |r: &row::Row| -> Option<(Option<i128>, Option<i128>)> {
        let bounds = lp.engine().bounds(bound::Target::Row(r.id()))?;
        let held = domain::Interval::new(bounds.lower(), bounds.upper());
        let steers = f.open(r.terms(), r.range(), held);

        Some((
            (!steers.lower).then_some(i128::from(bounds.lower())),
            (!steers.upper).then_some(i128::from(bounds.upper())),
        ))
    };
    let mut cols: Vec<(column::Id, i128)> = Vec::new();
    let mut collect = |terms: &[(column::Id, i64)], row_bounds: (Option<i128>, Option<i128>)| {
        let Some(min_slack) = row_min_slack(terms, row_bounds, state) else {
            return;
        };
        for &(col, c) in terms {
            let abs_c = i128::from(c).abs();
            if c != 0
                && state.is_binary(col, map)
                && min_slack <= abs_c.saturating_mul(HoldProbe::MAX_SLACK_MULT)
            {
                cols.push((col, abs_c));
            }
        }
    };
    for h in newly_held {
        if let Some(r) = f
            .objective(h.level())
            .and_then(objective::Objective::held_row)
            .and_then(find_row)
            && let Some(bounds) = engine_row_bounds(r)
        {
            collect(r.terms(), bounds);
        }
        let target = trail::RangeSource::Held(h.level());
        for &(prow, _) in sources.iter().filter(|(_, src)| *src == target) {
            if let Some(r) = f.ids().row(prow).and_then(find_row) {
                if let Some(bounds) = engine_row_bounds(r) {
                    collect(r.terms(), bounds);
                }
            } else if let Ok(i) = f.held().binary_search_by_key(&prow, |r| r.row())
                && let Some(r) = f.held().get(i)
            {
                collect(r.terms(), range_bounds(r.range()));
            }
        }
    }
    cols.sort_unstable_by_key(|&(col, abs_c)| (col, Reverse(abs_c)));
    cols.dedup_by_key(|(col, _)| *col);
    cols.sort_unstable_by_key(|&(col, abs_c)| (Reverse(abs_c), col));
    cols.truncate(HoldProbe::MAX_CANDIDATES);

    cols.into_iter().map(|(col, _)| col).collect()
}

fn range_bounds(range: engine_row::Range) -> (Option<i128>, Option<i128>) {
    match range {
        engine_row::Range::Equal(v) => (Some(i128::from(v)), Some(i128::from(v))),
        engine_row::Range::AtLeast(v) => (Some(i128::from(v)), None),
        engine_row::Range::AtMost(v) => (None, Some(i128::from(v))),
        engine_row::Range::Between(b) => (Some(i128::from(b.lower())), Some(i128::from(b.upper()))),
    }
}

fn row_min_slack(
    terms: &[(column::Id, i64)],
    (row_lo, row_hi): (Option<i128>, Option<i128>),
    state: &ProbeDomain,
) -> Option<i128> {
    let mut min_act = Some(0_i128);
    let mut max_act = Some(0_i128);
    for &(col, c) in terms {
        if c == 0 {
            continue;
        }
        let interval = state.boxes.get(col.slot())?;
        let steer = state
            .steering
            .get(col.slot())
            .copied()
            .unwrap_or(engine_column::Steering::NONE);
        let ci = i128::from(c);
        let (lo_side, lo_steered, hi_side, hi_steered) = match c > 0 {
            true => (interval.lower(), steer.lower, interval.upper(), steer.upper),
            false => (interval.upper(), steer.upper, interval.lower(), steer.lower),
        };
        min_act = match lo_steered {
            true => None,
            false => min_act.and_then(|acc| {
                ci.checked_mul(i128::from(lo_side))
                    .and_then(|term| acc.checked_add(term))
            }),
        };
        max_act = match hi_steered {
            true => None,
            false => max_act.and_then(|acc| {
                ci.checked_mul(i128::from(hi_side))
                    .and_then(|term| acc.checked_add(term))
            }),
        };
    }

    let slack_u = row_hi
        .zip(min_act)
        .and_then(|(hi, lo_act)| hi.checked_sub(lo_act));
    let slack_l = max_act
        .zip(row_lo)
        .and_then(|(hi_act, lo)| hi_act.checked_sub(lo));

    match (slack_u, slack_l) {
        (Some(u), Some(l)) => Some(u.min(l)),
        (Some(u), None) => Some(u),
        (None, Some(l)) => Some(l),
        (None, None) => None,
    }
}

fn publish_fixings<S, A>(
    lp: &lp::NodeLp,
    shared: &mut S,
    domain: &A,
    level: level::Id,
    published: &[change::Change],
) where
    S: shared::Shared<Witness = A::Witness>,
    A: lowered::Lowered,
{
    let after = |h: &hold::Hold| level::View::new(h.level(), level::Position::Earlier).after();
    let Some(val) = lp
        .validity()
        .and_then(|base| validity::Validity::joined(base, shared.held().iter().map(after)))
        .filter(|v| v.reach().holds_at(level))
    else {
        return;
    };
    for &ch in published {
        let Some(out) = space::Space::outward(domain, ch.problem()) else {
            continue;
        };
        let known = shared
            .fixings()
            .fixings()
            .iter()
            .any(|f| f.change() == out && f.validity().reach().covers(val.reach()));
        if !known {
            shared.fix(out, val);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::certificate::proof;
    use milp_core::control::{net, tally, work};
    use milp_core::cut::{families, gomory, settings as cut_settings};
    use milp_core::invariant;
    use milp_core::lp::structure::store;
    use milp_core::lp::{self, boxes, column as lp_column, domain, formulation};
    use milp_core::model::column as core_column;
    use milp_core::model::row as core_row;
    use milp_core::model::{builder, level, problem, value};
    use milp_core::space::{
        self, acceptor, hold, method, point, record, shared as core_shared, solution, validity,
    };
    use milp_core::testing::{rng, shared as test_shared};
    use milp_simplex::{bound, column as engine_column, row as engine_row};

    use crate::tree::{self, constants, hold_probe, propagate, settings};

    #[derive(Clone, Debug)]
    struct MultiOracle {
        problem: Arc<problem::MipProblem>,
    }

    impl MultiOracle {
        fn new(problem: Arc<problem::MipProblem>) -> MultiOracle {
            MultiOracle { problem }
        }

        fn level_value(&self, point: &point::Point, lvl: level::Id) -> i128 {
            let Some(level_def) = self.problem.objectives().level(lvl) else {
                return 0;
            };
            let Some(obj) = self.problem.objectives().objective(level_def.objective()) else {
                return level_def.offset();
            };
            let sum: i128 = obj
                .terms()
                .iter()
                .map(|(col, coeff)| {
                    let x = point.values().get(col.slot()).copied().unwrap_or(0);
                    i128::from(*coeff) * i128::from(x)
                })
                .sum();
            sum + level_def.offset()
        }

        fn feasible(&self, values: &[i64]) -> bool {
            for (id, col) in self.problem.columns().iter() {
                let Some(&x) = values.get(id.slot()) else {
                    return false;
                };
                if let Some(bounds) = col.finite()
                    && (x < bounds.lower() || x > bounds.upper())
                {
                    return false;
                }
            }
            for (_, row) in self.problem.rows().iter() {
                let lhs: i128 = row
                    .terms()
                    .iter()
                    .map(|(col, coeff)| {
                        let x = values.get(col.slot()).copied().unwrap_or(0);
                        i128::from(*coeff) * i128::from(x)
                    })
                    .sum();
                let ok = match row.range() {
                    engine_row::Range::Equal(v) => lhs == i128::from(v),
                    engine_row::Range::AtLeast(v) => lhs >= i128::from(v),
                    engine_row::Range::AtMost(v) => lhs <= i128::from(v),
                    engine_row::Range::Between(b) => {
                        lhs >= i128::from(b.lower()) && lhs <= i128::from(b.upper())
                    }
                };
                if !ok {
                    return false;
                }
            }
            true
        }
    }

    impl acceptor::Acceptor for MultiOracle {
        type Witness = point::Point;

        fn accept(
            &self,
            point: &point::Point,
            _meter: &mut work::Meter,
        ) -> Result<proof::Accepted<point::Point>, acceptor::Refusal> {
            if !self.feasible(point.values()) {
                return Err(acceptor::Refusal::new());
            }
            let rank = solution::Rank::new(
                vec![value::Value::from(
                    self.level_value(point, level::Id::new(0)),
                )],
                Vec::new(),
            );
            Ok(proof::Accepted::new(point.clone(), rank))
        }

        fn rank(&self, witness: &point::Point) -> solution::Rank {
            solution::Rank::new(
                vec![value::Value::from(
                    self.level_value(witness, level::Id::new(0)),
                )],
                Vec::new(),
            )
        }
    }

    impl hold::HoldLowering for MultiOracle {
        fn hold(&self, _level: level::Id, _value: i128) -> Result<hold::Effect, invariant::Error> {
            Ok(hold::Effect::new(Vec::new(), Vec::new()))
        }

        fn cap(&self, _level: level::Id, _value: i128) -> Result<hold::Effect, invariant::Error> {
            Ok(hold::Effect::new(Vec::new(), Vec::new()))
        }

        fn support(&self, _level: level::Id) -> (Vec<core_column::Id>, Vec<core_row::Id>) {
            (Vec::new(), Vec::new())
        }
    }

    impl milp_core::cut::base::BaseSource for MultiOracle {}
    impl space::Space for MultiOracle {}

    #[derive(Clone, Debug)]
    struct TestDomain {
        oracle: MultiOracle,
        counters: record::Counters,
    }

    impl TestDomain {
        fn new(oracle: MultiOracle) -> TestDomain {
            TestDomain {
                oracle,
                counters: record::Counters::default(),
            }
        }
    }

    impl record::Recorder for TestDomain {
        fn count(&mut self, _tally: tally::Tally) {}
        fn time(&mut self, _span: record::Span) {}
        fn event(&mut self, _event: record::Event) {}
    }

    impl test_shared::Domain for TestDomain {
        type Witness = point::Point;
        type Rank = solution::Rank;
        type Method = &'static str;

        fn rank(&self, witness: &point::Point, level: level::Id) -> Option<solution::Rank> {
            Some(solution::Rank::new(
                vec![value::Value::from(self.oracle.level_value(witness, level))],
                Vec::new(),
            ))
        }

        fn value(&self, rank: &solution::Rank) -> value::Value {
            rank.value().unwrap_or(value::Value::from(i128::MAX))
        }

        fn counters(&self) -> &record::Counters {
            &self.counters
        }
    }

    fn add_bin(b: &mut builder::Builder) -> core_column::Id {
        b.column(
            engine_column::Bounds::new(0, 1).unwrap(),
            core_column::Integrality::Integer,
        )
        .unwrap()
    }

    fn add_row(
        b: &mut builder::Builder,
        terms: Vec<(core_column::Id, i64)>,
        range: engine_row::Range,
        tag: u32,
    ) -> core_row::Id {
        b.row(
            terms,
            range,
            core_row::Origin::Model(core_row::Tag::new(tag)),
        )
        .unwrap()
    }

    fn build_cardinality_cover_problem() -> Arc<problem::MipProblem> {
        let mut b = builder::Builder::new();
        let x0 = add_bin(&mut b);
        let x1 = add_bin(&mut b);
        let x2 = add_bin(&mut b);
        let x3 = add_bin(&mut b);
        let x4 = add_bin(&mut b);

        // Cover rows + conflict rows: Step A tightens nothing at sum <= 2,
        // while Step B probes x4 = 1 => x0=0 => x1=1 and x2=0 => x3=1 => sum >= 3 > 2, fixing x4 = 0.
        add_row(
            &mut b,
            vec![(x0, 1), (x1, 1)],
            engine_row::Range::AtLeast(1),
            0,
        );
        add_row(
            &mut b,
            vec![(x2, 1), (x3, 1)],
            engine_row::Range::AtLeast(1),
            1,
        );
        add_row(
            &mut b,
            vec![(x0, 1), (x4, 1)],
            engine_row::Range::AtMost(1),
            2,
        );
        add_row(
            &mut b,
            vec![(x2, 1), (x4, 1)],
            engine_row::Range::AtMost(1),
            3,
        );
        let hold_row = add_row(
            &mut b,
            vec![(x0, 1), (x1, 1), (x2, 1), (x3, 1), (x4, 1)],
            engine_row::Range::AtMost(5),
            4,
        );

        let o0 = b
            .objective(vec![(x0, 1), (x1, 1), (x2, 1), (x3, 1), (x4, 1)])
            .unwrap();
        let o1 = b
            .objective(vec![(x0, 3), (x1, 1), (x2, 2), (x3, 4), (x4, -10)])
            .unwrap();
        b.level(level::Level::new(
            o0,
            0,
            Some(1),
            level::Rule::Exact,
            Some(hold_row),
            level::Position::Earlier,
        ))
        .unwrap();
        b.level(level::Level::new(
            o1,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();

        Arc::new(b.build())
    }

    #[test]
    fn cardinality_cover_held_row_probes_and_fixes_binary_columns() {
        let prob = build_cardinality_cover_problem();
        let form = formulation::Formulation::new(Arc::clone(&prob)).unwrap();
        let mut node_lp = lp::NodeLp::new(form);
        let oracle = MultiOracle::new(Arc::clone(&prob));
        let mut state = test_shared::State::new(
            TestDomain::new(oracle.clone()),
            level::View::new(level::Id::new(1), level::Position::Last),
            "search",
        );

        // Install hold: level 0 <= 2.
        state.hold(hold::Hold::new(level::Id::new(0), value::Value::from(2)));
        node_lp
            .hold(level::Id::new(0), 2, &hold::Effect::default())
            .unwrap();

        let outcome = hold_probe::HoldProbe::run(hold_probe::Request {
            lp: &mut node_lp,
            shared: &mut state,
            domain: &oracle,
            applied_before: 0,
            level: level::Id::new(1),
            weights: work::Weights::default(),
            grain: work::Grain::new(work::Units::new(8_192), work::Units::new(8_192)),
        })
        .unwrap();

        assert!(outcome.fixed > 0, "expected binary probing to fix x4 = 0");
        assert_eq!(outcome.effect, hold_probe::Effect::Applied);
        assert!(outcome.touched > 0);
        assert!(node_lp.consistent());
        assert!(node_lp.trail().entries().is_empty());

        let x4 = node_lp
            .formulation()
            .column(core_column::Id::new(4))
            .unwrap();
        let x4_bounds = node_lp
            .engine()
            .bounds(bound::Target::Column(x4.column()))
            .unwrap();
        assert_eq!((x4_bounds.lower(), x4_bounds.upper()), (0, 0));

        let fixings = core_shared::Shared::fixings(&state);
        assert!(
            fixings.fixings().iter().any(|f| {
                f.change().column() == core_column::Id::new(4)
                    && f.change().side() == bound::Side::Upper
                    && f.change().value() == 0
                    && f.validity().reach() == validity::Reach::After(level::Id::new(0))
            }),
            "expected published fixing x4 <= 0 with Reach::After(0), got {:?}",
            fixings.fixings()
        );
    }

    #[test]
    fn infeasible_held_row_rolls_back_cleanly_in_step_a_and_step_b() {
        // Case 1: Step A detects Empty immediately.
        {
            let mut b = builder::Builder::new();
            let x0 = add_bin(&mut b);
            let x1 = add_bin(&mut b);
            add_row(
                &mut b,
                vec![(x0, 1), (x1, 1)],
                engine_row::Range::AtLeast(2),
                0,
            );
            let hold_row = add_row(
                &mut b,
                vec![(x0, 1), (x1, 1)],
                engine_row::Range::AtMost(2),
                1,
            );
            let o0 = b.objective(vec![(x0, 1), (x1, 1)]).unwrap();
            let o1 = b.objective(vec![(x0, 1)]).unwrap();
            b.level(level::Level::new(
                o0,
                0,
                Some(1),
                level::Rule::Exact,
                Some(hold_row),
                level::Position::Earlier,
            ))
            .unwrap();
            b.level(level::Level::new(
                o1,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
            let prob = Arc::new(b.build());
            let mut node_lp =
                lp::NodeLp::new(formulation::Formulation::new(Arc::clone(&prob)).unwrap());
            let oracle = MultiOracle::new(Arc::clone(&prob));
            let mut state = test_shared::State::new(
                TestDomain::new(oracle.clone()),
                level::View::new(level::Id::new(1), level::Position::Last),
                "search",
            );
            state.hold(hold::Hold::new(level::Id::new(0), value::Value::from(1)));
            node_lp
                .hold(level::Id::new(0), 1, &hold::Effect::default())
                .unwrap();

            let outcome = hold_probe::HoldProbe::run(hold_probe::Request {
                lp: &mut node_lp,
                shared: &mut state,
                domain: &oracle,
                applied_before: 0,
                level: level::Id::new(1),
                weights: work::Weights::default(),
                grain: work::Grain::new(work::Units::new(8_192), work::Units::new(8_192)),
            })
            .unwrap();

            assert_eq!(outcome.effect, hold_probe::Effect::Unchanged);
            assert_eq!(outcome.fixed, 0);
            assert!(node_lp.consistent());
            assert!(node_lp.trail().entries().is_empty());
            assert!(core_shared::Shared::fixings(&state).is_empty());
        }

        // Case 2: Step A leaves [0,1]^5 untouched; Step B detects two-sided infeasibility and rolls back.
        {
            let mut b = builder::Builder::new();
            let x0 = add_bin(&mut b);
            let x1 = add_bin(&mut b);
            let x2 = add_bin(&mut b);
            let x3 = add_bin(&mut b);
            let x4 = add_bin(&mut b);
            add_row(
                &mut b,
                vec![(x0, 1), (x1, 1)],
                engine_row::Range::AtLeast(1),
                0,
            );
            add_row(
                &mut b,
                vec![(x2, 1), (x3, 1)],
                engine_row::Range::AtLeast(1),
                1,
            );
            add_row(
                &mut b,
                vec![(x0, 1), (x4, 1)],
                engine_row::Range::AtMost(1),
                2,
            );
            add_row(
                &mut b,
                vec![(x2, 1), (x4, 1)],
                engine_row::Range::AtMost(1),
                3,
            );
            add_row(
                &mut b,
                vec![(x1, 1), (x4, -1)],
                engine_row::Range::AtMost(0),
                4,
            );
            add_row(
                &mut b,
                vec![(x3, 1), (x4, -1)],
                engine_row::Range::AtMost(0),
                5,
            );
            add_row(
                &mut b,
                vec![(x0, 1), (x2, 1)],
                engine_row::Range::AtMost(1),
                6,
            );
            let hold_row = add_row(
                &mut b,
                vec![(x0, 1), (x1, 1), (x2, 1), (x3, 1), (x4, 1)],
                engine_row::Range::AtMost(5),
                7,
            );
            let o0 = b
                .objective(vec![(x0, 1), (x1, 1), (x2, 1), (x3, 1), (x4, 1)])
                .unwrap();
            let o1 = b.objective(vec![(x0, 1)]).unwrap();
            b.level(level::Level::new(
                o0,
                0,
                Some(1),
                level::Rule::Exact,
                Some(hold_row),
                level::Position::Earlier,
            ))
            .unwrap();
            b.level(level::Level::new(
                o1,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
            let prob = Arc::new(b.build());
            let mut node_lp =
                lp::NodeLp::new(formulation::Formulation::new(Arc::clone(&prob)).unwrap());
            let oracle = MultiOracle::new(Arc::clone(&prob));
            let mut state = test_shared::State::new(
                TestDomain::new(oracle.clone()),
                level::View::new(level::Id::new(1), level::Position::Last),
                "search",
            );
            state.hold(hold::Hold::new(level::Id::new(0), value::Value::from(2)));
            node_lp
                .hold(level::Id::new(0), 2, &hold::Effect::default())
                .unwrap();

            let outcome = hold_probe::HoldProbe::run(hold_probe::Request {
                lp: &mut node_lp,
                shared: &mut state,
                domain: &oracle,
                applied_before: 0,
                level: level::Id::new(1),
                weights: work::Weights::default(),
                grain: work::Grain::new(work::Units::new(8_192), work::Units::new(8_192)),
            })
            .unwrap();

            assert_eq!(outcome.effect, hold_probe::Effect::Unchanged);
            assert_eq!(outcome.fixed, 0);
            assert!(node_lp.consistent());
            assert!(node_lp.trail().entries().is_empty());
            assert!(core_shared::Shared::fixings(&state).is_empty());
            for slot in 0..5 {
                let col = node_lp
                    .formulation()
                    .column(core_column::Id::new(slot))
                    .unwrap();
                let bounds = node_lp
                    .engine()
                    .bounds(bound::Target::Column(col.column()))
                    .unwrap();
                assert_eq!((bounds.lower(), bounds.upper()), (0, 1));
            }
        }
    }

    #[test]
    fn three_level_hold_transition_rebases_cleanly_without_trail_violation() {
        let mut b = builder::Builder::new();
        let x0 = add_bin(&mut b);
        let x1 = add_bin(&mut b);
        let x2 = add_bin(&mut b);
        let x3 = add_bin(&mut b);
        let x4 = add_bin(&mut b);
        add_row(
            &mut b,
            vec![(x0, 1), (x1, 1)],
            engine_row::Range::AtLeast(1),
            0,
        );
        add_row(
            &mut b,
            vec![(x2, 1), (x3, 1)],
            engine_row::Range::AtLeast(1),
            1,
        );
        add_row(
            &mut b,
            vec![(x0, 1), (x4, 1)],
            engine_row::Range::AtMost(1),
            2,
        );
        add_row(
            &mut b,
            vec![(x2, 1), (x4, 1)],
            engine_row::Range::AtMost(1),
            3,
        );
        let r0 = add_row(
            &mut b,
            vec![(x0, 1), (x1, 1), (x2, 1), (x3, 1), (x4, 1)],
            engine_row::Range::AtMost(5),
            4,
        );
        let r1 = add_row(
            &mut b,
            vec![(x0, 2), (x1, 1), (x2, 1), (x3, 2)],
            engine_row::Range::AtMost(6),
            5,
        );
        let o0 = b
            .objective(vec![(x0, 1), (x1, 1), (x2, 1), (x3, 1), (x4, 1)])
            .unwrap();
        let o1 = b
            .objective(vec![(x0, 2), (x1, 1), (x2, 1), (x3, 2)])
            .unwrap();
        let o2 = b.objective(vec![(x1, 1), (x2, 3)]).unwrap();
        b.level(level::Level::new(
            o0,
            0,
            Some(1),
            level::Rule::Exact,
            Some(r0),
            level::Position::Earlier,
        ))
        .unwrap();
        b.level(level::Level::new(
            o1,
            0,
            Some(1),
            level::Rule::Exact,
            Some(r1),
            level::Position::Earlier,
        ))
        .unwrap();
        b.level(level::Level::new(
            o2,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let prob = Arc::new(b.build());
        let mut node_lp =
            lp::NodeLp::new(formulation::Formulation::new(Arc::clone(&prob)).unwrap());
        let oracle = MultiOracle::new(Arc::clone(&prob));
        let mut state = test_shared::State::new(
            TestDomain::new(oracle.clone()),
            level::View::new(level::Id::new(1), level::Position::Earlier),
            "search",
        );

        // Transition 0 -> 1.
        state.hold(hold::Hold::new(level::Id::new(0), value::Value::from(2)));
        node_lp
            .hold(level::Id::new(0), 2, &hold::Effect::default())
            .unwrap();
        let o_lvl1 = hold_probe::HoldProbe::run(hold_probe::Request {
            lp: &mut node_lp,
            shared: &mut state,
            domain: &oracle,
            applied_before: 0,
            level: level::Id::new(1),
            weights: work::Weights::default(),
            grain: work::Grain::new(work::Units::new(8_192), work::Units::new(8_192)),
        })
        .unwrap();
        assert!(o_lvl1.fixed > 0);
        let mark_lvl1 = node_lp.mark();
        assert!(node_lp.trail().entries().is_empty());

        // Transition 1 -> 2: undo to mark_lvl1, then install level 1 hold (triggers trail.rebase).
        node_lp.undo(mark_lvl1).unwrap();
        state.switch(level::View::new(level::Id::new(2), level::Position::Last));
        state.hold(hold::Hold::new(level::Id::new(1), value::Value::from(2)));
        node_lp
            .hold(level::Id::new(1), 2, &hold::Effect::default())
            .unwrap();
        let _o_lvl2 = hold_probe::HoldProbe::run(hold_probe::Request {
            lp: &mut node_lp,
            shared: &mut state,
            domain: &oracle,
            applied_before: 1,
            level: level::Id::new(2),
            weights: work::Weights::default(),
            grain: work::Grain::new(work::Units::new(8_192), work::Units::new(8_192)),
        })
        .unwrap();
        assert!(node_lp.consistent());
        assert!(node_lp.trail().entries().is_empty());
    }

    fn solve_multilevel(
        prob: &Arc<problem::MipProblem>,
        hold_propagate: settings::HoldPropagate,
    ) -> Option<Vec<i128>> {
        let levels = prob.objectives().levels().count();
        let oracle = MultiOracle::new(Arc::clone(prob));
        let mut state = test_shared::State::new(
            TestDomain::new(oracle.clone()),
            level::View::new(
                level::Id::new(0),
                match levels == 1 {
                    true => level::Position::Last,
                    false => level::Position::Earlier,
                },
            ),
            "search",
        );
        let mut search_settings = settings::Settings::default();
        search_settings.propagation.hold = hold_propagate;
        search_settings.propagation.conflict.proofs = crate::conflict::Switch::On;
        search_settings.propagation.conflict.objective = crate::conflict::Switch::On;
        search_settings.propagation.conflict.clauses = crate::conflict::Learning::On;
        search_settings.propagation.store.implications = crate::tree::propagate::Switch::On;
        search_settings.propagation.store.cliques = crate::tree::propagate::Switch::On;
        search_settings.propagation.store.level = crate::tree::propagate::Mode::Level;
        search_settings.propagation.store.build = crate::tree::propagate::Build::Tree;
        let consts = constants::Constants::new(
            families::Families::of(families::Mode::On),
            gomory::settings::Settings::default(),
            cut_settings::Settings::default(),
            search_settings,
            work::Weights::default(),
            work::Grain::new(work::Units::new(8_192), work::Units::new(8_192)),
            net::SafetyNet::Off,
        );
        let formed_prob = Arc::clone(prob);
        let formed_oracle = oracle.clone();
        let mut method = tree::Search::new(
            move || {
                Ok(method::Formed::Ready(
                    Arc::clone(&formed_prob),
                    formed_oracle.clone(),
                    method::Read::default(),
                ))
            },
            consts,
        );

        let mut optima = Vec::with_capacity(levels);
        for idx in 0..levels {
            let lvl = level::Id::new(u32::try_from(idx).unwrap());
            let pos = match idx + 1 == levels {
                true => level::Position::Last,
                false => level::Position::Earlier,
            };
            if idx > 0 {
                state.switch(level::View::new(lvl, pos));
            }
            loop {
                let progress =
                    method::Method::advance(&mut method, &mut state, work::Units::new(32_768))
                        .unwrap();
                match progress {
                    method::Progress::Finished { .. } => break,
                    method::Progress::Working { .. } => {
                        if let (Some(val), Some(proof::Proven::Bound(bnd))) =
                            (state.value(), state.bound())
                            && bnd >= val
                            && pos == level::Position::Earlier
                        {
                            break;
                        }
                    }
                    method::Progress::Stopped { .. } => panic!("unexpected stop in test"),
                }
            }
            if matches!(state.bound(), Some(proof::Proven::Infeasible))
                && state.incumbent().is_none()
            {
                return None;
            }
            let val = state.value().unwrap().integral().unwrap();
            optima.push(val);
            if pos == level::Position::Earlier {
                let rule = prob.objectives().level(lvl).unwrap().rule();
                let limit = rule.hold(value::Value::from(val)).unwrap();
                state.hold(hold::Hold::new(lvl, limit));
            }
        }

        Some(optima)
    }

    fn brute_force_multilevel(prob: &problem::MipProblem) -> Option<Vec<i128>> {
        let oracle = MultiOracle::new(Arc::new(prob.clone()));
        let n = prob.columns().len();
        let bounds: Vec<(i64, i64)> = prob
            .columns()
            .iter()
            .map(|(_, c)| {
                let b = c.finite().unwrap();
                (b.lower(), b.upper())
            })
            .collect();
        let mut feasible_points: Vec<Vec<i64>> = Vec::new();
        let mut cur = vec![0_i64; n];

        fn rec(
            idx: usize,
            bounds: &[(i64, i64)],
            cur: &mut [i64],
            oracle: &MultiOracle,
            out: &mut Vec<Vec<i64>>,
        ) {
            if idx == bounds.len() {
                if oracle.feasible(cur) {
                    out.push(cur.to_vec());
                }
                return;
            }
            let (lo, hi) = *bounds.get(idx).unwrap();
            for v in lo..=hi {
                *cur.get_mut(idx).unwrap() = v;
                rec(idx + 1, bounds, cur, oracle, out);
            }
        }
        rec(0, &bounds, &mut cur, &oracle, &mut feasible_points);

        if feasible_points.is_empty() {
            return None;
        }

        let levels = prob.objectives().levels().count();
        let mut survivors = feasible_points;
        let mut optima = Vec::with_capacity(levels);
        for idx in 0..levels {
            let lvl = level::Id::new(u32::try_from(idx).unwrap());
            let best = survivors
                .iter()
                .map(|p| oracle.level_value(&point::Point::new(p.clone()), lvl))
                .min()
                .unwrap();
            optima.push(best);
            let rule = prob.objectives().level(lvl).unwrap().rule();
            let limit = rule
                .hold(value::Value::from(best))
                .unwrap()
                .integral()
                .unwrap();
            survivors.retain(|p| oracle.level_value(&point::Point::new(p.clone()), lvl) <= limit);
        }

        Some(optima)
    }

    fn generate_random_multilevel(seed: u64) -> Arc<problem::MipProblem> {
        let mut r = rng::Rng::new(seed, 0x51A7_9C3B_2F11_004D);
        let mut b = builder::Builder::new();
        let num_bin = 5 + usize::try_from(r.range(0, 2)).unwrap(); // 5..=7 binaries
        let num_int = usize::try_from(r.range(0, 1)).unwrap(); // 0..=1 small int in [0, 2]
        let mut cols = Vec::with_capacity(num_bin + num_int);
        for _ in 0..num_bin {
            cols.push(add_bin(&mut b));
        }
        for _ in 0..num_int {
            cols.push(
                b.column(
                    engine_column::Bounds::new(0, 2).unwrap(),
                    core_column::Integrality::Integer,
                )
                .unwrap(),
            );
        }
        let total_cols = cols.len();
        let num_rows = 3 + usize::try_from(r.range(0, 4)).unwrap();
        for tag in 0..num_rows {
            let mut terms = Vec::new();
            for (idx, &col) in cols.iter().enumerate() {
                if r.range(0, 9) < 6 {
                    let coeff = match r.range(0, 3) {
                        0 => 1,
                        1 => 2,
                        2 => -1,
                        _ => {
                            if idx < num_bin {
                                1
                            } else {
                                2
                            }
                        }
                    };
                    terms.push((col, coeff));
                }
            }
            if terms.is_empty() {
                terms.push((*cols.first().unwrap(), 1));
            }
            let range = match r.range(0, 2) {
                0 => engine_row::Range::AtLeast(1 + i64::try_from(r.range(0, 1)).unwrap()),
                1 => engine_row::Range::AtMost(1 + i64::try_from(r.range(0, 2)).unwrap()),
                _ => engine_row::Range::Between(
                    engine_row::Between::new(0, 2 + i64::try_from(r.range(0, 2)).unwrap()).unwrap(),
                ),
            };
            let _ = b.row(
                terms,
                range,
                core_row::Origin::Model(core_row::Tag::new(u32::try_from(tag).unwrap())),
            );
        }

        let num_levels = match seed.is_multiple_of(3) {
            true => 3,
            false => 2,
        };
        let mut next_tag = u32::try_from(num_rows).unwrap();
        for lvl_idx in 0..num_levels {
            let mut terms = Vec::new();
            for (idx, &col) in cols.iter().enumerate() {
                let coeff = if lvl_idx == 0 {
                    // Tight cardinality or knapsack objective on level 0.
                    if idx < num_bin {
                        1 + i64::try_from(r.range(0, 1)).unwrap()
                    } else {
                        1 + i64::try_from(r.range(0, 2)).unwrap()
                    }
                } else {
                    // Conflicting signed costs on later levels.
                    i64::try_from(r.range(0, 8)).unwrap() - 4
                };
                if coeff != 0 {
                    terms.push((col, coeff));
                }
            }
            if terms.is_empty() {
                terms.push((*cols.get(lvl_idx % total_cols).unwrap(), 1));
            }
            let max_act: i64 = terms
                .iter()
                .map(|&(col, c)| {
                    let hi = if col.slot() < num_bin { 1 } else { 2 };
                    (c * hi).max(0)
                })
                .sum();
            let pos = match lvl_idx + 1 == num_levels {
                true => level::Position::Last,
                false => level::Position::Earlier,
            };
            let hold_row = match pos {
                level::Position::Earlier => {
                    let r_id = add_row(
                        &mut b,
                        terms.clone(),
                        engine_row::Range::AtMost(max_act.max(1)),
                        next_tag,
                    );
                    next_tag += 1;
                    Some(r_id)
                }
                level::Position::Last => None,
            };
            let rule = match (pos, r.range(0, 3)) {
                (level::Position::Earlier, 0) => level::Rule::Absolute { amount: 1 },
                _ => level::Rule::Exact,
            };
            let obj = b.objective(terms).unwrap();
            b.level(level::Level::new(obj, 0, Some(1), rule, hold_row, pos))
                .unwrap();
        }

        Arc::new(b.build())
    }

    #[test]
    fn randomized_1000_seed_multilevel_brute_force_parity_on_vs_off() {
        let mut feasible_count = 0_usize;
        let mut infeasible_count = 0_usize;
        for seed in 0_u64..1_000 {
            let prob = generate_random_multilevel(seed);
            let expected = brute_force_multilevel(&prob);
            let off = solve_multilevel(&prob, settings::HoldPropagate::Off);
            let on = solve_multilevel(&prob, settings::HoldPropagate::On);

            assert_eq!(
                on, expected,
                "seed {seed}: HoldPropagate::On disagreed with brute force"
            );
            assert_eq!(
                on, off,
                "seed {seed}: HoldPropagate::On disagreed with HoldPropagate::Off"
            );
            match expected {
                Some(_) => feasible_count += 1,
                None => infeasible_count += 1,
            }
        }
        assert!(
            feasible_count > 300,
            "too few feasible seeds: {feasible_count}"
        );
        assert!(
            infeasible_count > 50,
            "too few infeasible seeds: {infeasible_count}"
        );
    }

    #[test]
    fn stored_propagation_over_hold_probe_base_bounds_never_publishes_all_levels() {
        // Cardinality cover (x0..x4) where level-0 hold <= 2 fixes x4 = 0 via HoldProbe, followed by
        // a 5-step reverse-ordered implication chain y5 <= y4 <= y3 <= y2 <= y1 <= x4. Because row
        // propagation caps at 4 passes, HoldProbe commits x4 = y1 = y2 = y3 = y4 = 0 to trail.base()
        // while leaving y5 in [0, 1]. A structural store built over post-HoldProbe boxes then derives
        // y5 <= 0 from y4 <= 0 in trail.base(), and Propagate::share must stamp it Reach::After(0),
        // never Reach::AllLevels.
        let mut b = builder::Builder::new();
        let x0 = add_bin(&mut b);
        let x1 = add_bin(&mut b);
        let x2 = add_bin(&mut b);
        let x3 = add_bin(&mut b);
        let x4 = add_bin(&mut b);
        let y1 = add_bin(&mut b);
        let y2 = add_bin(&mut b);
        let y3 = add_bin(&mut b);
        let y4 = add_bin(&mut b);
        let y5 = add_bin(&mut b);
        // Reverse-ordered chain rows (indices 0..5) so each row-propagation pass advances one step.
        add_row(
            &mut b,
            vec![(y5, 1), (y4, -1)],
            engine_row::Range::AtMost(0),
            0,
        );
        add_row(
            &mut b,
            vec![(y4, 1), (y3, -1)],
            engine_row::Range::AtMost(0),
            1,
        );
        add_row(
            &mut b,
            vec![(y3, 1), (y2, -1)],
            engine_row::Range::AtMost(0),
            2,
        );
        add_row(
            &mut b,
            vec![(y2, 1), (y1, -1)],
            engine_row::Range::AtMost(0),
            3,
        );
        add_row(
            &mut b,
            vec![(y1, 1), (x4, -1)],
            engine_row::Range::AtMost(0),
            4,
        );
        // Cover and conflict rows for x0..x4.
        add_row(
            &mut b,
            vec![(x0, 1), (x1, 1)],
            engine_row::Range::AtLeast(1),
            5,
        );
        add_row(
            &mut b,
            vec![(x2, 1), (x3, 1)],
            engine_row::Range::AtLeast(1),
            6,
        );
        add_row(
            &mut b,
            vec![(x0, 1), (x4, 1)],
            engine_row::Range::AtMost(1),
            7,
        );
        add_row(
            &mut b,
            vec![(x2, 1), (x4, 1)],
            engine_row::Range::AtMost(1),
            8,
        );
        let hold_row = add_row(
            &mut b,
            vec![(x0, 1), (x1, 1), (x2, 1), (x3, 1), (x4, 1)],
            engine_row::Range::AtMost(5),
            9,
        );
        let o0 = b
            .objective(vec![(x0, 1), (x1, 1), (x2, 1), (x3, 1), (x4, 1)])
            .unwrap();
        let o1 = b
            .objective(vec![
                (x0, 3),
                (x1, 1),
                (x2, 2),
                (x3, 4),
                (x4, -10),
                (y5, -20),
            ])
            .unwrap();
        b.level(level::Level::new(
            o0,
            0,
            Some(1),
            level::Rule::Exact,
            Some(hold_row),
            level::Position::Earlier,
        ))
        .unwrap();
        b.level(level::Level::new(
            o1,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let prob = Arc::new(b.build());

        // Part 1: Direct HoldProbe -> post-HoldProbe store -> Propagate::Stored::run_changed check.
        {
            let form = formulation::Formulation::new(Arc::clone(&prob)).unwrap();
            let mut node_lp = lp::NodeLp::new(form);
            let oracle = MultiOracle::new(Arc::clone(&prob));
            let mut state = test_shared::State::new(
                TestDomain::new(oracle.clone()),
                level::View::new(level::Id::new(1), level::Position::Last),
                "search",
            );
            state.hold(hold::Hold::new(level::Id::new(0), value::Value::from(2)));
            node_lp
                .hold(level::Id::new(0), 2, &hold::Effect::default())
                .unwrap();

            // Capture a structural store containing the implication y4 = 0 => y5 = 0 (stamped
            // AllLevels), then run HoldProbe which commits y4 = 0 into trail.base() while leaving y5
            // unfixed at [0, 1] due to the 4-pass propagation cap.
            let pre_boxes = boxes::Boxes::read(&node_lp, &[]).unwrap();
            let built_store = store::Pass::new(node_lp.formulation().problem(), &pre_boxes).run();

            let outcome = hold_probe::HoldProbe::run(hold_probe::Request {
                lp: &mut node_lp,
                shared: &mut state,
                domain: &oracle,
                applied_before: 0,
                level: level::Id::new(1),
                weights: work::Weights::default(),
                grain: work::Grain::new(work::Units::new(8_192), work::Units::new(8_192)),
            })
            .unwrap();
            assert_eq!(outcome.effect, hold_probe::Effect::Applied);
            assert!(outcome.fixed > 0);

            // y4 is committed to trail.base() at [0, 0] while y5 is still [0, 1] after the 4-pass cap.
            let y4_col = node_lp.formulation().column(y4).unwrap().column();
            let y5_col = node_lp.formulation().column(y5).unwrap().column();
            let y4_b = node_lp
                .engine()
                .bounds(bound::Target::Column(y4_col))
                .unwrap();
            let y5_b = node_lp
                .engine()
                .bounds(bound::Target::Column(y5_col))
                .unwrap();
            assert_eq!((y4_b.lower(), y4_b.upper()), (0, 0));
            assert_eq!((y5_b.lower(), y5_b.upper()), (0, 1));

            // Sweep stored implications over the HoldProbe-committed trail.base(); Propagate::share
            // hits store.global(...) == Some(GlobalReason(AllLevels)) and must narrow it to After(0).
            let mut search_settings = settings::Settings::default();
            search_settings.propagation.hold = settings::HoldPropagate::On;
            search_settings.propagation.store.implications = propagate::Switch::On;
            search_settings.propagation.store.cliques = propagate::Switch::On;
            search_settings.propagation.store.build = propagate::Build::Tree;
            let consts = constants::Constants::new(
                families::Families::of(families::Mode::On),
                gomory::settings::Settings::default(),
                cut_settings::Settings::default(),
                search_settings,
                work::Weights::default(),
                work::Grain::new(work::Units::new(8_192), work::Units::new(8_192)),
                net::SafetyNet::Off,
            );
            let dom = domain::Domain::read(
                node_lp.engine(),
                node_lp.formulation().map(),
                node_lp.trail().steering(),
            )
            .unwrap();
            let (prop_out, _) = propagate::Stored::new(
                &mut node_lp,
                &mut state,
                &built_store,
                consts.context(&oracle),
            )
            .run_changed(dom, None, 0)
            .unwrap();
            assert!(matches!(prop_out, propagate::Outcome::Open { .. }));

            let fixings = core_shared::Shared::fixings(&state).fixings();
            assert!(
                fixings.iter().any(|f| {
                    f.change().column() == y5
                        && f.change().side() == bound::Side::Upper
                        && f.change().value() == 0
                        && f.validity().reach() == validity::Reach::After(level::Id::new(0))
                }),
                "expected y5 <= 0 published with Reach::After(0), got {fixings:?}"
            );
            assert!(
                fixings
                    .iter()
                    .all(|f| f.validity().reach() != validity::Reach::AllLevels),
                "no fixing derived under active holds may carry Reach::AllLevels: {fixings:?}"
            );
        }

        // Part 2: Full multi-level Search with propagate::{implications: On, cliques: On, build: Tree}.
        {
            let oracle = MultiOracle::new(Arc::clone(&prob));
            let mut state = test_shared::State::new(
                TestDomain::new(oracle.clone()),
                level::View::new(level::Id::new(0), level::Position::Earlier),
                "search",
            );
            let mut search_settings = settings::Settings::default();
            search_settings.propagation.hold = settings::HoldPropagate::On;
            search_settings.propagation.store.implications = propagate::Switch::On;
            search_settings.propagation.store.cliques = propagate::Switch::On;
            search_settings.propagation.store.level = propagate::Mode::Level;
            search_settings.propagation.store.build = propagate::Build::Tree;
            let consts = constants::Constants::new(
                families::Families::of(families::Mode::On),
                gomory::settings::Settings::default(),
                cut_settings::Settings::default(),
                search_settings,
                work::Weights::default(),
                work::Grain::new(work::Units::new(8_192), work::Units::new(8_192)),
                net::SafetyNet::Off,
            );
            let formed_prob = Arc::clone(&prob);
            let formed_oracle = oracle.clone();
            let mut method = tree::Search::new(
                move || {
                    Ok(method::Formed::Ready(
                        Arc::clone(&formed_prob),
                        formed_oracle.clone(),
                        method::Read::default(),
                    ))
                },
                consts,
            );
            for (idx, pos) in [
                (0_u32, level::Position::Earlier),
                (1_u32, level::Position::Last),
            ] {
                let lvl = level::Id::new(idx);
                if idx > 0 {
                    state.switch(level::View::new(lvl, pos));
                }
                loop {
                    let progress =
                        method::Method::advance(&mut method, &mut state, work::Units::new(32_768))
                            .unwrap();
                    match progress {
                        method::Progress::Finished { .. } => break,
                        method::Progress::Working { .. } => {
                            if let (Some(val), Some(proof::Proven::Bound(bnd))) =
                                (state.value(), state.bound())
                                && bnd >= val
                                && pos == level::Position::Earlier
                            {
                                break;
                            }
                        }
                        method::Progress::Stopped { .. } => panic!("unexpected stop"),
                    }
                }
                if idx == 0 {
                    let val = state.value().unwrap().integral().unwrap();
                    assert_eq!(val, 2);
                    state.hold(hold::Hold::new(lvl, value::Value::from(val)));
                }
            }
            assert_eq!(state.value().unwrap().integral().unwrap(), 3);
            let fixings = core_shared::Shared::fixings(&state).fixings();
            assert!(
                fixings
                    .iter()
                    .all(|f| f.validity().reach() != validity::Reach::AllLevels),
                "no fixing published under active holds may carry Reach::AllLevels: {fixings:?}"
            );
        }
    }

    #[test]
    fn free_sided_columns_skip_binary_probing_and_update_steering_on_commit_and_abort() {
        // Part 1: ProbeDomain::is_binary rejects free-sided columns even when their steering box is [0, 1].
        {
            let mut b = builder::Builder::new();
            let x0 = add_bin(&mut b);
            let x1 = b
                .sided(
                    core_column::Column::sided(
                        core_column::Side::Finite(0),
                        core_column::Side::Free,
                        core_column::Integrality::Integer,
                    )
                    .unwrap(),
                )
                .unwrap();
            add_row(
                &mut b,
                vec![(x0, 1), (x1, 1)],
                engine_row::Range::AtLeast(0),
                0,
            );
            let o0 = b.objective(vec![(x0, 1), (x1, 1)]).unwrap();
            b.level(level::Level::new(
                o0,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
            let prob = Arc::new(b.build());
            assert!(!prob.boxed());
            let form = formulation::Formulation::sided(prob).unwrap();
            let state = hold_probe::ProbeDomain {
                boxes: vec![domain::Interval::new(0, 1), domain::Interval::new(0, 1)],
                steering: vec![
                    engine_column::Steering::NONE,
                    engine_column::Steering {
                        lower: false,
                        upper: true,
                    },
                ],
                trial: Vec::new(),
            };
            let c0 = form.column(x0).unwrap();
            let c1 = form.column(x1).unwrap();
            assert!(state.is_binary(c0, form.map()));
            assert!(
                !state.is_binary(c1, form.map()),
                "free-sided column with [0, 1] steering box must not be probed as binary"
            );
        }

        // Part 2: Commit path — Step A tightens free upper side of `free_tight` while leaving
        // `free_kept` free, and Step B probes binary `x4 = 0`. `commit_base` updates `trail.steered`.
        {
            let mut b = builder::Builder::new();
            let x0 = add_bin(&mut b);
            let x1 = add_bin(&mut b);
            let x2 = add_bin(&mut b);
            let x3 = add_bin(&mut b);
            let x4 = add_bin(&mut b);
            let free_tight = b
                .sided(
                    core_column::Column::sided(
                        core_column::Side::Finite(0),
                        core_column::Side::Free,
                        core_column::Integrality::Integer,
                    )
                    .unwrap(),
                )
                .unwrap();
            let free_kept = b
                .sided(
                    core_column::Column::sided(
                        core_column::Side::Finite(0),
                        core_column::Side::Free,
                        core_column::Integrality::Integer,
                    )
                    .unwrap(),
                )
                .unwrap();
            add_row(
                &mut b,
                vec![(x0, 1), (x1, 1)],
                engine_row::Range::AtLeast(1),
                0,
            );
            add_row(
                &mut b,
                vec![(x2, 1), (x3, 1)],
                engine_row::Range::AtLeast(1),
                1,
            );
            add_row(
                &mut b,
                vec![(x0, 1), (x4, 1)],
                engine_row::Range::AtMost(1),
                2,
            );
            add_row(
                &mut b,
                vec![(x2, 1), (x4, 1)],
                engine_row::Range::AtMost(1),
                3,
            );
            add_row(
                &mut b,
                vec![(free_kept, 1), (x0, 1)],
                engine_row::Range::AtLeast(0),
                4,
            );
            // Model row linking free_tight to x4: Step A tightens free_tight from Free to 12, and
            // Step B's fixing x4 = 0 cascades to tighten free_tight to [0, 2].
            add_row(
                &mut b,
                vec![(free_tight, 1), (x4, -10)],
                engine_row::Range::AtMost(2),
                5,
            );
            let hold_row = add_row(
                &mut b,
                vec![(x0, 1), (x1, 1), (x2, 1), (x3, 1), (x4, 1)],
                engine_row::Range::AtMost(5),
                6,
            );
            let o0 = b
                .objective(vec![(x0, 1), (x1, 1), (x2, 1), (x3, 1), (x4, 1)])
                .unwrap();
            let o1 = b.objective(vec![(x4, -10), (free_tight, -1)]).unwrap();
            b.level(level::Level::new(
                o0,
                0,
                Some(1),
                level::Rule::Exact,
                Some(hold_row),
                level::Position::Earlier,
            ))
            .unwrap();
            b.level(level::Level::new(
                o1,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
            let prob = Arc::new(b.build());
            assert!(!prob.boxed());
            let mut node_lp =
                lp::NodeLp::new(formulation::Formulation::sided(Arc::clone(&prob)).unwrap());
            let ft_col: lp_column::Id = node_lp.formulation().column(free_tight).unwrap();
            let fk_col: lp_column::Id = node_lp.formulation().column(free_kept).unwrap();
            assert!(node_lp.trail().free());
            assert!(node_lp.trail().steered(ft_col).free());
            assert!(node_lp.trail().steered(fk_col).free());

            let oracle = MultiOracle::new(Arc::clone(&prob));
            let mut state = test_shared::State::new(
                TestDomain::new(oracle.clone()),
                level::View::new(level::Id::new(1), level::Position::Last),
                "search",
            );
            state.hold(hold::Hold::new(level::Id::new(0), value::Value::from(2)));
            node_lp
                .hold(level::Id::new(0), 2, &hold::Effect::default())
                .unwrap();

            let outcome = hold_probe::HoldProbe::run(hold_probe::Request {
                lp: &mut node_lp,
                shared: &mut state,
                domain: &oracle,
                applied_before: 0,
                level: level::Id::new(1),
                weights: work::Weights::default(),
                grain: work::Grain::new(work::Units::new(8_192), work::Units::new(8_192)),
            })
            .unwrap();

            assert_eq!(outcome.effect, hold_probe::Effect::Applied);
            assert!(outcome.fixed > 0);
            assert!(node_lp.consistent());
            assert!(node_lp.trail().entries().is_empty());
            assert!(
                !node_lp.trail().steered(ft_col).free(),
                "tightened free upper side must become finite in trail.steered after commit_base"
            );
            assert!(
                node_lp.trail().steered(fk_col).free(),
                "untouched free side must remain free in trail.steered after commit_base"
            );
            let ft_bounds = node_lp
                .engine()
                .bounds(bound::Target::Column(ft_col.column()))
                .unwrap();
            assert_eq!((ft_bounds.lower(), ft_bounds.upper()), (0, 2));
        }

        // Part 3: Abort path — Step A tightens free upper side of `free_tight`, then Step B detects
        // two-sided infeasibility and rolls back, restoring `trail.steered` and keeping `lp.consistent()`.
        {
            let mut b = builder::Builder::new();
            let x0 = add_bin(&mut b);
            let x1 = add_bin(&mut b);
            let x2 = add_bin(&mut b);
            let x3 = add_bin(&mut b);
            let x4 = add_bin(&mut b);
            let free_tight = b
                .sided(
                    core_column::Column::sided(
                        core_column::Side::Finite(0),
                        core_column::Side::Free,
                        core_column::Integrality::Integer,
                    )
                    .unwrap(),
                )
                .unwrap();
            add_row(
                &mut b,
                vec![(x0, 1), (x1, 1)],
                engine_row::Range::AtLeast(1),
                0,
            );
            add_row(
                &mut b,
                vec![(x2, 1), (x3, 1)],
                engine_row::Range::AtLeast(1),
                1,
            );
            add_row(
                &mut b,
                vec![(x0, 1), (x4, 1)],
                engine_row::Range::AtMost(1),
                2,
            );
            add_row(
                &mut b,
                vec![(x2, 1), (x4, 1)],
                engine_row::Range::AtMost(1),
                3,
            );
            add_row(
                &mut b,
                vec![(x1, 1), (x4, -1)],
                engine_row::Range::AtMost(0),
                4,
            );
            add_row(
                &mut b,
                vec![(x3, 1), (x4, -1)],
                engine_row::Range::AtMost(0),
                5,
            );
            add_row(
                &mut b,
                vec![(x0, 1), (x2, 1)],
                engine_row::Range::AtMost(1),
                6,
            );
            // Step A tightens free_tight from Free to 12; Step B then detects two-sided infeasibility
            // and aborts, restoring free_tight's free-side steering marker.
            add_row(
                &mut b,
                vec![(free_tight, 1), (x4, -10)],
                engine_row::Range::AtMost(2),
                7,
            );
            let hold_row = add_row(
                &mut b,
                vec![(x0, 1), (x1, 1), (x2, 1), (x3, 1), (x4, 1)],
                engine_row::Range::AtMost(5),
                8,
            );
            let o0 = b
                .objective(vec![(x0, 1), (x1, 1), (x2, 1), (x3, 1), (x4, 1)])
                .unwrap();
            let o1 = b.objective(vec![(x0, 1)]).unwrap();
            b.level(level::Level::new(
                o0,
                0,
                Some(1),
                level::Rule::Exact,
                Some(hold_row),
                level::Position::Earlier,
            ))
            .unwrap();
            b.level(level::Level::new(
                o1,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
            let prob = Arc::new(b.build());
            assert!(!prob.boxed());
            let mut node_lp =
                lp::NodeLp::new(formulation::Formulation::sided(Arc::clone(&prob)).unwrap());
            let ft_col = node_lp.formulation().column(free_tight).unwrap();
            let before_steering = node_lp.trail().steering();
            assert!(node_lp.trail().steered(ft_col).free());

            let oracle = MultiOracle::new(Arc::clone(&prob));
            let mut state = test_shared::State::new(
                TestDomain::new(oracle.clone()),
                level::View::new(level::Id::new(1), level::Position::Last),
                "search",
            );
            state.hold(hold::Hold::new(level::Id::new(0), value::Value::from(2)));
            node_lp
                .hold(level::Id::new(0), 2, &hold::Effect::default())
                .unwrap();

            let outcome = hold_probe::HoldProbe::run(hold_probe::Request {
                lp: &mut node_lp,
                shared: &mut state,
                domain: &oracle,
                applied_before: 0,
                level: level::Id::new(1),
                weights: work::Weights::default(),
                grain: work::Grain::new(work::Units::new(8_192), work::Units::new(8_192)),
            })
            .unwrap();

            assert_eq!(outcome.effect, hold_probe::Effect::Unchanged);
            assert_eq!(outcome.fixed, 0);
            assert!(node_lp.consistent());
            assert!(node_lp.trail().entries().is_empty());
            assert!(core_shared::Shared::fixings(&state).is_empty());
            assert!(
                node_lp.trail().steered(ft_col).free(),
                "abort rollback must restore free-sided steering marker"
            );
            assert_eq!(node_lp.trail().steering(), before_steering);
        }
    }

    #[test]
    fn fractional_hold_limit_uses_ceiling_and_never_excludes_ceiling_solutions() {
        // On build_cardinality_cover_problem(), x4 = 1 forces level-0 sum >= 3 (achieved by
        // x = (0, 1, 0, 1, 1)), whereas sum <= 2 forces x4 = 0. Under fractional hold limit 5/2 = 2.5,
        // Search::begin installs the relaxed integer ceiling ceil(5/2) = 3, so HoldProbe must leave
        // x4 unfixed and never exclude integer solutions with objective 3.
        let prob = build_cardinality_cover_problem();
        let frac = value::Value::ratio(5, 2).unwrap();
        assert_eq!(frac.ceil(), 3);

        // Part 1: Direct HoldProbe::run at hold.limit().ceil() == 3 leaves x4 unfixed.
        {
            let mut node_lp =
                lp::NodeLp::new(formulation::Formulation::new(Arc::clone(&prob)).unwrap());
            let oracle = MultiOracle::new(Arc::clone(&prob));
            let mut state = test_shared::State::new(
                TestDomain::new(oracle.clone()),
                level::View::new(level::Id::new(1), level::Position::Last),
                "search",
            );
            state.hold(hold::Hold::new(level::Id::new(0), frac));
            node_lp
                .hold(level::Id::new(0), frac.ceil(), &hold::Effect::default())
                .unwrap();

            let outcome = hold_probe::HoldProbe::run(hold_probe::Request {
                lp: &mut node_lp,
                shared: &mut state,
                domain: &oracle,
                applied_before: 0,
                level: level::Id::new(1),
                weights: work::Weights::default(),
                grain: work::Grain::new(work::Units::new(8_192), work::Units::new(8_192)),
            })
            .unwrap();

            assert_eq!(outcome.effect, hold_probe::Effect::Unchanged);
            assert_eq!(outcome.fixed, 0);
            assert!(node_lp.consistent());
            assert!(core_shared::Shared::fixings(&state).is_empty());
            let x4 = node_lp
                .formulation()
                .column(core_column::Id::new(4))
                .unwrap();
            let x4_bounds = node_lp
                .engine()
                .bounds(bound::Target::Column(x4.column()))
                .unwrap();
            assert_eq!(
                (x4_bounds.lower(), x4_bounds.upper()),
                (0, 1),
                "x4 must stay [0, 1] under ceil(5/2) = 3 so objective-3 point (0,1,0,1,1) stays feasible"
            );
        }

        // Part 2: Through Search::begin with Hold(0, 5/2), HoldProbe runs on ceil(5/2) = 3 and never
        // publishes x4 <= 0.
        {
            let oracle = MultiOracle::new(Arc::clone(&prob));
            let mut state = test_shared::State::new(
                TestDomain::new(oracle.clone()),
                level::View::new(level::Id::new(1), level::Position::Last),
                "search",
            );
            state.hold(hold::Hold::new(level::Id::new(0), frac));
            let search_settings = settings::Settings {
                propagation: settings::Propagation {
                    hold: settings::HoldPropagate::On,
                    ..settings::Propagation::default()
                },
                ..settings::Settings::default()
            };
            let consts = constants::Constants::new(
                families::Families::of(families::Mode::On),
                gomory::settings::Settings::default(),
                cut_settings::Settings::default(),
                search_settings,
                work::Weights::default(),
                work::Grain::new(work::Units::new(8_192), work::Units::new(8_192)),
                net::SafetyNet::Off,
            );
            let formed_prob = Arc::clone(&prob);
            let formed_oracle = oracle.clone();
            let mut method = tree::Search::new(
                move || {
                    Ok(method::Formed::Ready(
                        Arc::clone(&formed_prob),
                        formed_oracle.clone(),
                        method::Read::default(),
                    ))
                },
                consts,
            );
            // One advance runs formation + Search::begin (installing ceil(5/2) = 3 + HoldProbe).
            let _ =
                method::Method::advance(&mut method, &mut state, work::Units::new(32_768)).unwrap();
            let x4_excluded = core_shared::Shared::fixings(&state)
                .fixings()
                .iter()
                .any(|f| {
                    f.change().column() == core_column::Id::new(4)
                        && f.change().side() == bound::Side::Upper
                        && f.change().value() == 0
                });
            assert!(
                !x4_excluded,
                "Search::begin with fractional hold 5/2 must relax to ceil = 3 and never fix x4 = 0"
            );
        }
    }

    #[test]
    fn loose_held_row_skips_binary_probing() {
        let mut b = builder::Builder::new();
        let x0 = add_bin(&mut b);
        let x1 = add_bin(&mut b);
        let x2 = add_bin(&mut b);
        let x3 = add_bin(&mut b);
        let x4 = add_bin(&mut b);
        let x5 = add_bin(&mut b);
        // Cover constraints + loose held row: hold <= 5 has slack 5 > 4 * 1.
        add_row(
            &mut b,
            vec![(x1, 1), (x2, 1)],
            engine_row::Range::AtLeast(1),
            0,
        );
        add_row(
            &mut b,
            vec![(x3, 1), (x4, 1)],
            engine_row::Range::AtLeast(1),
            1,
        );
        let all = vec![(x0, 1), (x1, 1), (x2, 1), (x3, 1), (x4, 1), (x5, 1)];
        let hold_row = add_row(&mut b, all.clone(), engine_row::Range::AtMost(6), 2);
        let o0 = b.objective(all).unwrap();
        let o1 = b.objective(vec![(x0, 1)]).unwrap();
        b.level(level::Level::new(
            o0,
            0,
            Some(1),
            level::Rule::Exact,
            Some(hold_row),
            level::Position::Earlier,
        ))
        .unwrap();
        b.level(level::Level::new(
            o1,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let prob = Arc::new(b.build());
        let form = formulation::Formulation::new(Arc::clone(&prob)).unwrap();
        let mut node_lp = lp::NodeLp::new(form);
        let oracle = MultiOracle::new(Arc::clone(&prob));
        let mut state = test_shared::State::new(
            TestDomain::new(oracle.clone()),
            level::View::new(level::Id::new(1), level::Position::Last),
            "search",
        );
        state.hold(hold::Hold::new(level::Id::new(0), value::Value::from(5)));
        node_lp
            .hold(level::Id::new(0), 5, &hold::Effect::default())
            .unwrap();

        // Baseline Step A touched count alone (no Step B probing).
        let steering = node_lp.trail().steering();
        let start = domain::Domain::read(
            node_lp.engine(),
            node_lp.formulation().map(),
            steering.clone(),
        )
        .unwrap();
        let step_a = milp_core::lp::propagation::Propagator::new(
            node_lp.formulation(),
            level::Id::new(1),
            work::Weights::default(),
            work::Grain::new(work::Units::new(8_192), work::Units::new(8_192)),
        )
        .run_sided(node_lp.engine(), &start, &steering);

        let outcome = hold_probe::HoldProbe::run(hold_probe::Request {
            lp: &mut node_lp,
            shared: &mut state,
            domain: &oracle,
            applied_before: 0,
            level: level::Id::new(1),
            weights: work::Weights::default(),
            grain: work::Grain::new(work::Units::new(8_192), work::Units::new(8_192)),
        })
        .unwrap();

        assert_eq!(outcome.fixed, 0);
        assert_eq!(outcome.effect, hold_probe::Effect::Unchanged);
        assert_eq!(
            outcome.touched,
            step_a.touched(),
            "loose held row (slack 5 > 4*1) must skip Step B binary probing completely"
        );
    }

    #[test]
    fn mixed_coefficient_held_row_probes_tight_binaries_and_skips_loose_ones() {
        let mut b = builder::Builder::new();
        let y = add_bin(&mut b);
        let x0 = add_bin(&mut b);
        let x1 = add_bin(&mut b);
        let x2 = add_bin(&mut b);
        let x3 = add_bin(&mut b);
        let z0 = add_bin(&mut b);
        let z1 = add_bin(&mut b);

        // Cover + conflict clauses on {y, x0..x3}; z0, z1 are loose coeff-1 terms.
        // Hold <= 29 => slack = 29: coeff-10 binaries satisfy 29 <= 4*10=40 (probed -> y=0 fixed),
        // while coeff-1 binaries z0, z1 have 29 > 4*1=4 (skipped).
        add_row(
            &mut b,
            vec![(x0, 1), (x1, 1)],
            engine_row::Range::AtLeast(1),
            0,
        );
        add_row(
            &mut b,
            vec![(x2, 1), (x3, 1)],
            engine_row::Range::AtLeast(1),
            1,
        );
        add_row(
            &mut b,
            vec![(x0, 1), (y, 1)],
            engine_row::Range::AtMost(1),
            2,
        );
        add_row(
            &mut b,
            vec![(x2, 1), (y, 1)],
            engine_row::Range::AtMost(1),
            3,
        );
        let hold_row = add_row(
            &mut b,
            vec![
                (y, 10),
                (x0, 10),
                (x1, 10),
                (x2, 10),
                (x3, 10),
                (z0, 1),
                (z1, 1),
            ],
            engine_row::Range::AtMost(52),
            4,
        );
        let o0 = b
            .objective(vec![
                (y, 10),
                (x0, 10),
                (x1, 10),
                (x2, 10),
                (x3, 10),
                (z0, 1),
                (z1, 1),
            ])
            .unwrap();
        let o1 = b.objective(vec![(y, -5), (z0, 1)]).unwrap();
        b.level(level::Level::new(
            o0,
            0,
            Some(1),
            level::Rule::Exact,
            Some(hold_row),
            level::Position::Earlier,
        ))
        .unwrap();
        b.level(level::Level::new(
            o1,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let prob = Arc::new(b.build());
        let form = formulation::Formulation::new(Arc::clone(&prob)).unwrap();
        let mut node_lp = lp::NodeLp::new(form);
        let oracle = MultiOracle::new(Arc::clone(&prob));
        let mut state = test_shared::State::new(
            TestDomain::new(oracle.clone()),
            level::View::new(level::Id::new(1), level::Position::Last),
            "search",
        );
        state.hold(hold::Hold::new(level::Id::new(0), value::Value::from(29)));
        node_lp
            .hold(level::Id::new(0), 29, &hold::Effect::default())
            .unwrap();

        let outcome = hold_probe::HoldProbe::run(hold_probe::Request {
            lp: &mut node_lp,
            shared: &mut state,
            domain: &oracle,
            applied_before: 0,
            level: level::Id::new(1),
            weights: work::Weights::default(),
            grain: work::Grain::new(work::Units::new(8_192), work::Units::new(8_192)),
        })
        .unwrap();

        assert_eq!(outcome.effect, hold_probe::Effect::Applied);
        assert!(outcome.fixed > 0);
        let y_id = node_lp.formulation().column(y).unwrap();
        let y_bounds = node_lp
            .engine()
            .bounds(bound::Target::Column(y_id.column()))
            .unwrap();
        assert_eq!((y_bounds.lower(), y_bounds.upper()), (0, 0));
    }
}
