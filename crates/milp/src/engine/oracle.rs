//! Multi-level exact feasibility oracle, ranker, witness, and lexicographic level rules shared
//! across search members, heuristics, and polishing passes.

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::Arc;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::ToPrimitive as _;

use milp_core::certificate::proof;
use milp_core::control::{job, work};
use milp_core::cut::base;
use milp_core::invariant;
use milp_core::model::{column, level, problem, row, tie, value};
use milp_core::space::{self, acceptor, hold, lazy as core_lazy, method, point, solution};
use milp_search::ledger::{self, trace};
use milp_search::lex::{self, levels};
use milp_search::member;
use milp_simplex::counter;

use crate::engine::{completion, lazy, observer};
use crate::model;

#[derive(Clone, Debug, Default)]
pub(crate) struct Undecided {
    count: Rc<Cell<u64>>,
}

impl Undecided {
    pub(crate) fn add(&self) {
        self.count.set(self.count.get().saturating_add(1));
    }

    pub(crate) fn get(&self) -> u64 {
        self.count.get()
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ActiveState {
    pub(crate) level: level::Id,
    pub(crate) held: Vec<hold::Hold>,
}

#[derive(Clone, Debug)]
pub(crate) struct ActiveContext {
    state: Rc<RefCell<ActiveState>>,
}

impl ActiveContext {
    pub(crate) fn new(level: level::Id) -> Self {
        Self {
            state: Rc::new(RefCell::new(ActiveState {
                level,
                held: Vec::new(),
            })),
        }
    }

    pub(crate) fn set(&self, level: level::Id, held: Vec<hold::Hold>) {
        let mut guard = self.state.borrow_mut();
        guard.level = level;
        guard.held = held;
    }

    pub(crate) fn snapshot(&self) -> ActiveState {
        self.state.borrow().clone()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Witness {
    point: point::Point,
    values: observer::ExactPoint,
    levels: Vec<LevelValue>,
    ties: Vec<i64>,
}

impl Witness {
    pub(crate) fn from_exact(
        point: point::Point,
        values: observer::ExactPoint,
        exact_levels: Vec<BigRational>,
        ties: Vec<i64>,
    ) -> Self {
        let levels = exact_levels
            .into_iter()
            .map(|exact| {
                let internal = Oracle::rational_to_internal(&exact);
                LevelValue { exact, internal }
            })
            .collect();

        Self {
            point,
            values,
            levels,
            ties,
        }
    }

    pub(crate) fn point(&self) -> &point::Point {
        &self.point
    }

    pub(crate) fn exact_point(&self) -> &observer::ExactPoint {
        &self.values
    }

    pub(crate) fn values(&self) -> &[BigRational] {
        self.values.values()
    }

    pub(crate) fn exact_level(&self, level: level::Id) -> Option<&BigRational> {
        self.levels.get(level.slot()).map(|entry| &entry.exact)
    }

    pub(crate) fn internal_level(&self, level: level::Id) -> Option<value::Value> {
        self.levels
            .get(level.slot())
            .and_then(|entry| entry.internal)
    }

    pub(crate) fn ties(&self) -> &[i64] {
        &self.ties
    }
}

#[derive(Clone)]
pub(crate) struct Oracle {
    problem: Arc<problem::MipProblem>,
    context: ActiveContext,
    undecided: Undecided,
    fault: lazy::LazyFault,
}

impl Oracle {
    pub(crate) fn new(
        problem: Arc<problem::MipProblem>,
        context: ActiveContext,
        undecided: Undecided,
        fault: lazy::LazyFault,
    ) -> Self {
        Self {
            problem,
            context,
            undecided,
            fault,
        }
    }

    pub(crate) fn evaluate_levels(&self, values: &[BigRational]) -> Option<Vec<BigRational>> {
        self.problem
            .objectives()
            .levels()
            .map(|(_, listed)| {
                let obj = self.problem.objectives().objective(listed.objective())?;
                obj.terms().iter().try_fold(
                    BigRational::from_integer(BigInt::from(listed.offset())),
                    |sum, (id, c)| {
                        let v = values.get(id.slot())?;
                        Some(sum + v * BigRational::from_integer(BigInt::from(*c)))
                    },
                )
            })
            .collect()
    }

    pub(crate) fn compute_ties(&self, pt: &point::Point) -> Option<Vec<i64>> {
        let entries = self.problem.tie().entries();
        if entries.is_empty() {
            return Some(Vec::new());
        }
        let mut sums: BTreeMap<tie::Coordinate, i128> = BTreeMap::new();
        for entry in entries {
            let val = pt.value(entry.column())?;
            let term = i128::from(val).checked_mul(i128::from(entry.scale()))?;
            let slot = sums.entry(entry.coordinate()).or_insert(0);
            *slot = slot.checked_add(term)?;
        }

        sums.into_values()
            .map(|sum| i64::try_from(sum).ok())
            .collect()
    }

    fn rational_to_internal(r: &BigRational) -> Option<value::Value> {
        let num = r.numer().to_i128()?;
        let den = r.denom().to_i128()?;
        value::Value::ratio(num, den)
    }
}

impl acceptor::Acceptor for Oracle {
    type Witness = Witness;

    fn accept(
        &self,
        pt: &point::Point,
        meter: &mut work::Meter,
    ) -> Result<proof::Accepted<Witness>, acceptor::Refusal> {
        self.accept_paced(pt, meter, &mut job::Pace::idle())
    }

    fn accept_paced(
        &self,
        pt: &point::Point,
        meter: &mut work::Meter,
        pace: &mut job::Pace,
    ) -> Result<proof::Accepted<Witness>, acceptor::Refusal> {
        self.accept_source(pt, core_lazy::Source::Node, meter, pace)
    }

    fn accept_source(
        &self,
        pt: &point::Point,
        source: core_lazy::Source,
        meter: &mut work::Meter,
        pace: &mut job::Pace,
    ) -> Result<proof::Accepted<Witness>, acceptor::Refusal> {
        if self.fault.tripped() {
            return Err(acceptor::Refusal::unread());
        }
        let is_node = source == core_lazy::Source::Node;
        let active = self.context.snapshot();
        let mark_undecided = || {
            if is_node {
                self.undecided.add();
            }
            acceptor::Refusal::undecided()
        };
        let completed = completion::Completion::new(&self.problem, active.level, &active.held)
            .complete_paced(pt, pace);
        meter.charge(
            work::Units::new(0),
            completion::Completion::tally(counter::Counters::default(), completed.counters()),
        );
        let (values, least) = match completed.verdict() {
            completion::Verdict::Met(values) => (values, true),
            completion::Verdict::Feasible(values) => (values, false),
            completion::Verdict::Refuted => return Err(acceptor::Refusal::new()),
            completion::Verdict::Stopped => return Err(acceptor::Refusal::unread()),
            completion::Verdict::Undecided => return Err(mark_undecided()),
        };
        let exact_levels = self
            .evaluate_levels(values.values())
            .ok_or_else(mark_undecided)?;
        let levels: Vec<LevelValue> = exact_levels
            .into_iter()
            .map(|exact| {
                let internal = Self::rational_to_internal(&exact);
                LevelValue { exact, internal }
            })
            .collect();
        let active_val = levels
            .get(active.level.slot())
            .and_then(|entry| entry.internal)
            .ok_or_else(mark_undecided)?;
        for h in &active.held {
            let held_val = levels
                .get(h.level().slot())
                .and_then(|entry| entry.internal)
                .ok_or_else(mark_undecided)?;
            if held_val > h.limit() {
                return Err(acceptor::Refusal::new());
            }
        }
        let ties = self.compute_ties(pt).ok_or_else(mark_undecided)?;
        let witness = Witness {
            point: pt.clone(),
            values,
            levels,
            ties,
        };
        let rank = solution::Rank::new(vec![active_val], witness.ties.clone());

        if least {
            Ok(proof::Accepted::new(witness, rank))
        } else {
            if is_node {
                self.undecided.add();
            }
            Ok(proof::Accepted::unproved(witness, rank))
        }
    }

    fn rank(&self, witness: &Witness) -> solution::Rank {
        let active = self.context.snapshot();
        let val = witness
            .internal_level(active.level)
            .unwrap_or(value::Value::from(i128::MAX));

        solution::Rank::new(vec![val], witness.ties.clone())
    }
}

impl hold::HoldLowering for Oracle {
    fn hold(&self, _level: level::Id, _value: i128) -> Result<hold::Effect, invariant::Error> {
        Ok(hold::Effect::new(Vec::new(), Vec::new()))
    }

    fn cap(&self, _level: level::Id, _value: i128) -> Result<hold::Effect, invariant::Error> {
        Ok(hold::Effect::new(Vec::new(), Vec::new()))
    }

    fn support(&self, _level: level::Id) -> (Vec<column::Id>, Vec<row::Id>) {
        (Vec::new(), Vec::new())
    }
}

impl base::BaseSource for Oracle {}
impl space::Space for Oracle {}

#[derive(Clone)]
pub(crate) struct Accepting {
    oracle: Oracle,
    holds: Rc<member::Holds>,
}

impl Accepting {
    pub(crate) fn new(oracle: Oracle, holds: Rc<member::Holds>) -> Self {
        Self { oracle, holds }
    }
}

impl acceptor::Acceptor for Accepting {
    type Witness = Witness;

    fn accept(
        &self,
        pt: &point::Point,
        meter: &mut work::Meter,
    ) -> Result<proof::Accepted<Witness>, acceptor::Refusal> {
        self.oracle.accept(pt, meter)
    }

    fn accept_paced(
        &self,
        pt: &point::Point,
        meter: &mut work::Meter,
        pace: &mut job::Pace,
    ) -> Result<proof::Accepted<Witness>, acceptor::Refusal> {
        self.oracle.accept_paced(pt, meter, pace)
    }

    fn accept_source(
        &self,
        pt: &point::Point,
        source: core_lazy::Source,
        meter: &mut work::Meter,
        pace: &mut job::Pace,
    ) -> Result<proof::Accepted<Witness>, acceptor::Refusal> {
        self.oracle.accept_source(pt, source, meter, pace)
    }

    fn rank(&self, witness: &Witness) -> solution::Rank {
        self.oracle.rank(witness)
    }
}

impl hold::HoldLowering for Accepting {
    fn hold(&self, level: level::Id, value: i128) -> Result<hold::Effect, invariant::Error> {
        self.holds.hold(level, value)
    }

    fn cap(&self, level: level::Id, value: i128) -> Result<hold::Effect, invariant::Error> {
        self.holds.cap(level, value)
    }

    fn support(&self, level: level::Id) -> (Vec<column::Id>, Vec<row::Id>) {
        self.holds.support(level)
    }
}

impl base::BaseSource for Accepting {}
impl space::Space for Accepting {}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Ranker;

impl ledger::Hook for Ranker {
    type Witness = Witness;
    type Rank = solution::Rank;

    fn rank(&self, witness: &Witness, level: level::Id) -> Option<solution::Rank> {
        let val = witness.internal_level(level)?;
        Some(solution::Rank::new(vec![val], witness.ties().to_vec()))
    }

    fn value(&self, rank: &solution::Rank) -> value::Value {
        rank.value().unwrap_or(value::Value::from(i128::MAX))
    }

    fn participation(&self, _witness: &Witness) -> levels::Participation {
        levels::Participation::Taking
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Lowered {
    problem: Arc<problem::MipProblem>,
    read: u64,
}

impl Lowered {
    pub(crate) fn new(problem: Arc<problem::MipProblem>) -> Self {
        let read = problem
            .rows()
            .iter()
            .map(|(_, row)| u64::try_from(row.terms().len()).unwrap_or(u64::MAX))
            .fold(0_u64, u64::saturating_add);

        Self { problem, read }
    }
}

impl method::Emitted for Lowered {
    fn problem(&self) -> &problem::MipProblem {
        &self.problem
    }

    fn read(&self) -> u64 {
        self.read
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct LevelLabel(pub(crate) model::LevelId);

impl trace::Label for LevelLabel {
    const FIELD: &'static str = "level";
}

#[derive(Clone, Debug)]
pub(crate) struct Rules {
    problem: Arc<problem::MipProblem>,
}

impl Rules {
    pub(crate) fn new(problem: Arc<problem::MipProblem>) -> Self {
        Self { problem }
    }
}

impl lex::Plan<LevelLabel> for Rules {
    fn rule(&self, index: usize) -> Result<level::Rule, invariant::Error> {
        let id = level::Id::new(u32::try_from(index).unwrap_or(u32::MAX));
        self.problem
            .objectives()
            .level(id)
            .map(|lvl| lvl.rule())
            .ok_or_else(|| invariant::Error::new(&"milp::rules::unknown_level"))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct LevelValue {
    exact: BigRational,
    internal: Option<value::Value>,
}
