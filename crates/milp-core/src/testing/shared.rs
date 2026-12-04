//! Provide a self-contained shared level state harness for unit tests so lower layers remain acyclic and independent of outer orchestration.

use std::fmt;

use crate::certificate::proof;
use crate::control::{job, work};
use crate::model::{level, value};
use crate::space::{change, fixing, hold, record, shared, solution, validity};

// Minimal caller domain seam for lower-crate tests and examples running methods outside outer orchestration.
pub trait Domain: record::Recorder {
    type Witness;
    type Rank: Ord;
    type Method: Copy + fmt::Debug;

    fn rank(&self, witness: &Self::Witness, level: level::Id) -> Option<Self::Rank>;

    fn value(&self, rank: &Self::Rank) -> value::Value;

    fn counters(&self) -> &record::Counters;

    fn switched(&mut self, _level: level::View) {}

    fn found(&mut self, _by: Self::Method, _level: level::Id, _value: value::Value) {}

    fn proved(&mut self, _level: level::Id, _bound: proof::Proven) {}

    fn fixed(&mut self, _level: level::Id, _change: change::Change) {}
}

// Accepted witness and its rank at the running level.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Incumbent<W, R> {
    solution: solution::Solution<W>,
    rank: R,
}

impl<W, R> Incumbent<W, R> {
    fn new(solution: solution::Solution<W>, rank: R, value: value::Value) -> Incumbent<W, R> {
        let read = solution::Rank::new(vec![value], Vec::new());
        let (point, proof) = solution.into_parts();

        Incumbent {
            solution: solution::Solution::new(
                point,
                read.clone(),
                proof::Accepted::new(proof.into_witness(), read),
            ),
            rank,
        }
    }

    pub fn witness(&self) -> &W {
        self.solution.proof().witness()
    }

    pub fn rank(&self) -> &R {
        &self.rank
    }

    pub fn solution(&self) -> &solution::Solution<W> {
        &self.solution
    }

    fn into_solution(self) -> solution::Solution<W> {
        self.solution
    }
}

// Self-contained shared level state implementing `crate::space::shared::Shared` for tests and examples
// in crates below outer orchestration.
pub struct State<D: Domain> {
    domain: D,
    level: level::View,
    incumbent: Option<Incumbent<D::Witness, D::Rank>>,
    bound: Option<proof::Proven>,
    held: Vec<hold::Hold>,
    fixings: Vec<fixing::Fixing>,
    spent: work::Units,
    running: D::Method,
    share: Option<work::Units>,
    beyond: Option<work::Units>,
    job: Option<job::Job>,
}

impl<D: Domain> State<D> {
    pub fn new(domain: D, level: level::View, running: D::Method) -> State<D> {
        State {
            domain,
            level,
            incumbent: None,
            bound: None,
            held: Vec::new(),
            fixings: Vec::new(),
            spent: work::Units::new(0),
            running,
            share: None,
            beyond: None,
            job: None,
        }
    }

    pub fn domain(&self) -> &D {
        &self.domain
    }

    pub fn domain_mut(&mut self) -> &mut D {
        &mut self.domain
    }

    pub fn with_job(mut self, job: job::Job) -> State<D> {
        self.job = Some(job);
        self
    }

    pub fn incumbent(&self) -> Option<&Incumbent<D::Witness, D::Rank>> {
        self.incumbent.as_ref()
    }

    pub fn value(&self) -> Option<value::Value> {
        self.incumbent
            .as_ref()
            .map(|incumbent| self.domain.value(incumbent.rank()))
    }

    pub fn bound(&self) -> Option<proof::Proven> {
        self.bound
    }

    pub fn held(&self) -> &[hold::Hold] {
        &self.held
    }

    pub fn spent(&self) -> work::Units {
        self.spent
    }

    pub fn charge(&mut self, units: work::Units) {
        if let Some(job) = &self.job {
            job.charge(units);
        }
        self.spent = self.spent.add(units);
    }

    pub fn portion(&mut self, share: Option<work::Units>) {
        self.share = share;
    }

    pub fn allow_past(&mut self, beyond: Option<work::Units>) {
        self.beyond = beyond;
    }

    pub fn hold(&mut self, hold: hold::Hold) {
        self.held.push(hold);
    }

    pub fn switch(&mut self, level: level::View) {
        self.level = level;
        self.bound = None;
        self.share = None;
        self.fixings.retain(|entry| entry.holds(level.id()));
        self.domain.switched(level);
        self.incumbent = self.incumbent.take().and_then(|incumbent| {
            let rank = self.domain.rank(incumbent.witness(), level.id())?;
            let value = self.domain.value(&rank);

            Some(Incumbent::new(incumbent.into_solution(), rank, value))
        });
    }

    fn within(&self, witness: &D::Witness) -> bool {
        self.held.iter().all(|hold| {
            self.domain
                .rank(witness, hold.level())
                .is_some_and(|ranked| self.domain.value(&ranked) <= hold.limit())
        })
    }
}

impl<D: Domain> shared::Shared for State<D> {
    type Witness = D::Witness;

    fn offer(&mut self, solution: solution::Solution<D::Witness>) -> shared::Offered {
        let level = self.level.id();
        let witness = solution.proof().witness();
        let Some(rank) = self.domain.rank(witness, level) else {
            return shared::Offered::Kept;
        };
        if !self.within(witness) {
            return shared::Offered::Kept;
        }
        let value = self.domain.value(&rank);
        if self
            .incumbent
            .as_ref()
            .is_some_and(|incumbent| *incumbent.rank() <= rank)
        {
            return shared::Offered::Kept;
        }

        self.domain.found(self.running, level, value);
        self.incumbent = Some(Incumbent::new(solution, rank, value));

        shared::Offered::Improved
    }

    fn raise(&mut self, bound: proof::Proven) -> shared::Raised {
        if self.bound.is_some_and(|current| current >= bound) {
            return shared::Raised::Kept;
        }

        self.bound = Some(bound);
        self.domain.proved(self.level.id(), bound);

        shared::Raised::Raised
    }

    fn fix(&mut self, change: change::Change, validity: validity::Validity) {
        self.fixings.push(fixing::Fixing::new(change, validity));
        self.domain.fixed(self.level.id(), change);
    }

    fn incumbent(&self) -> Option<&solution::Solution<D::Witness>> {
        self.incumbent.as_ref().map(Incumbent::solution)
    }

    fn bound(&self) -> Option<proof::Proven> {
        self.bound
    }

    fn held(&self) -> &[hold::Hold] {
        &self.held
    }

    fn open(&self) -> bool {
        match (self.bound, self.value()) {
            (Some(proof::Proven::Infeasible), _) => false,
            (Some(proof::Proven::Bound(bound)), Some(value)) if bound >= value => false,
            _ => true,
        }
    }

    fn level(&self) -> level::View {
        self.level
    }

    fn share(&self) -> Option<work::Units> {
        self.share
    }

    fn beyond(&self) -> Option<work::Units> {
        self.beyond
    }

    fn job(&self) -> Option<&job::Job> {
        self.job.as_ref()
    }

    fn fixings(&self) -> fixing::View<'_> {
        fixing::View::new(&self.fixings)
    }

    fn record(&mut self) -> &mut dyn record::Recorder {
        &mut self.domain
    }

    fn counters(&self) -> &record::Counters {
        self.domain.counters()
    }

    fn resolve(&mut self) {}
}
