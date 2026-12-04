//! Bridge from internal lexicographic session callbacks to caller read-only `Observer`
//! notifications, per-level exact witness capture, lazy-fault abortion, and early recession-ray
//! detection.

use std::sync::Arc;

use num_rational::BigRational;

use milp_core::certificate::proof;
use milp_core::control::{job, net, stop};
use milp_core::model::{problem, value};
use milp_search::ledger::kept;
use milp_search::lex::{self, watch};
use milp_search::member;
use milp_search::portfolio::{self, method};
use milp_search::state;

use crate::engine::{lazy, oracle, runner, unbounded};
use crate::{exact, model, solve};

pub(crate) struct SolveObserver<'s, 'o> {
    spec: SolveSpec<'s>,
    hooks: SolveHooks<'o>,
    cursor: LevelCursor,
    unbounded: UnboundedCollector,
}

impl<'s, 'o> SolveObserver<'s, 'o> {
    pub(crate) fn new(spec: SolveSpec<'s>, hooks: SolveHooks<'o>, level_count: usize) -> Self {
        Self {
            spec,
            hooks,
            cursor: LevelCursor::new(),
            unbounded: UnboundedCollector::new(level_count),
        }
    }

    pub(crate) fn into_collected(self) -> UnboundedCollector {
        self.unbounded
    }
}

impl watch::Watch<runner::FacadeComponent> for SolveObserver<'_, '_> {
    fn start(&mut self, index: usize, components: &[runner::FacadeComponent]) {
        self.hooks.check_fault();
        let level = level_id_from_index(index);
        self.cursor.reset(level);
        if self.unbounded.early_ray.is_some() {
            return;
        }
        let held = components
            .first()
            .map_or_else(Vec::new, |c| c.case().shared().held().to_vec());
        let internal_level = level.to_internal();
        self.hooks.context.set(internal_level, held.clone());
        self.hooks
            .emit(&solve::ProgressEvent::LevelStarted { level });
        // Check for an exact recession ray when opening a level of an unboxed problem so an
        // unbounded level under Budget::Unlimited terminates immediately instead of branching
        // over steering bounds.
        if !self.spec.problem.boxed()
            && self.unbounded.early_ray.is_none()
            && self.hooks.job.stopped().is_none()
            && !self.hooks.net.fired()
            && !self.hooks.fault.tripped()
        {
            let holds_lowering = member::Holds::new(Arc::clone(&self.spec.problem));
            if let Some(ray) = unbounded::Checker::find_ray(
                &self.spec.problem,
                internal_level,
                &held,
                &holds_lowering,
            ) {
                self.unbounded.early_ray = Some(EarlyRay { level, ray });
                self.hooks.job.stop(stop::Cause::Abort);
            }
        }
    }

    fn running(&mut self, _index: usize) {
        self.hooks.check_fault();
    }

    fn ran(&mut self, _index: usize, _component: &runner::FacadeComponent) {
        self.hooks.check_fault();
    }

    fn end(&mut self, components: &[runner::FacadeComponent]) {
        self.hooks.check_fault();
        let level = self.cursor.level;
        if self
            .unbounded
            .early_ray
            .as_ref()
            .is_some_and(|found| level > found.level)
        {
            return;
        }
        if let Some(component) = components.first() {
            let shared = component.case().shared();
            if let Some(inc) = shared.incumbent() {
                self.unbounded
                    .witnesses
                    .record(level, inc.witness().exact_point().clone());
            }
            let status = if self
                .unbounded
                .early_ray
                .as_ref()
                .is_some_and(|found| found.level == level)
            {
                match shared.incumbent().is_some() {
                    true => solve::Status::Unbounded,
                    false => solve::Status::InfeasibleOrUnbounded,
                }
            } else {
                match (shared.bound(), shared.value()) {
                    (Some(proof::Proven::Infeasible), None) => solve::Status::Infeasible,
                    (Some(proof::Proven::Bound(b)), Some(v)) if b >= v => solve::Status::Optimal,
                    (_, Some(_)) => solve::Status::Feasible,
                    _ => solve::Status::Unknown,
                }
            };
            let work_units = self.hooks.job.measured().get();
            self.hooks.emit(&solve::ProgressEvent::LevelFinished {
                level,
                status,
                work_units,
            });
        }
    }
}

impl lex::Observer<oracle::Ranker> for SolveObserver<'_, '_> {
    fn slice(
        &mut self,
        state: &state::MipState<kept::Kept<oracle::Ranker>>,
        _given: portfolio::Given<method::Kind>,
    ) {
        self.hooks.check_fault();
        if self.unbounded.early_ray.is_some() {
            return;
        }
        let level = self.cursor.level;
        let work_units = self.hooks.job.measured().get();
        let next_inc = state
            .value()
            .filter(|&val| self.cursor.last_incumbent != Some(val));
        if let Some(val) = next_inc {
            self.cursor.last_incumbent = Some(val);
            let objective = self.spec.orient(level, val);
            self.hooks.emit(&solve::ProgressEvent::Incumbent {
                level,
                objective,
                work_units,
            });
        }
        let next_bound = match state.bound() {
            Some(proof::Proven::Bound(b)) if self.cursor.last_bound != Some(b) => Some(b),
            _ => None,
        };
        if let Some(b) = next_bound {
            self.cursor.last_bound = Some(b);
            let bound = self.spec.orient(level, b);
            self.hooks.emit(&solve::ProgressEvent::Bound {
                level,
                bound,
                work_units,
            });
        }
    }

    fn given(&mut self, _given: portfolio::Given<method::Kind>) {
        self.hooks.check_fault();
    }
}

pub(crate) struct SolveSpec<'s> {
    pub(crate) problem: Arc<problem::MipProblem>,
    pub(crate) senses: &'s [model::Sense],
}

impl SolveSpec<'_> {
    fn orient(&self, level: model::LevelId, val: value::Value) -> exact::Rational {
        let v = exact::Rational::from_internal(val);
        match self
            .senses
            .get(level.index())
            .copied()
            .unwrap_or(model::Sense::Minimize)
        {
            model::Sense::Minimize => v,
            model::Sense::Maximize => v.negated(),
        }
    }
}

pub(crate) struct SolveHooks<'o> {
    pub(crate) context: oracle::ActiveContext,
    pub(crate) fault: lazy::LazyFault,
    pub(crate) job: job::Job,
    pub(crate) net: net::SafetyNet,
    pub(crate) observer: Option<&'o mut dyn solve::Observer>,
}

impl SolveHooks<'_> {
    fn check_fault(&self) {
        if self.fault.tripped() {
            self.job.stop(stop::Cause::Abort);
        }
    }

    fn emit(&mut self, event: &solve::ProgressEvent) {
        if let Some(obs) = self.observer.as_deref_mut() {
            obs.on_event(event);
        }
    }
}

pub(crate) struct UnboundedCollector {
    pub(crate) witnesses: WitnessTable,
    pub(crate) early_ray: Option<EarlyRay>,
}

impl UnboundedCollector {
    fn new(level_count: usize) -> Self {
        Self {
            witnesses: WitnessTable::new(level_count),
            early_ray: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ExactPoint {
    values: Vec<BigRational>,
}

impl ExactPoint {
    pub(crate) fn new(values: Vec<BigRational>) -> Self {
        Self { values }
    }

    pub(crate) fn values(&self) -> &[BigRational] {
        &self.values
    }
}

#[derive(Clone, Debug)]
pub(crate) struct WitnessTable {
    entries: Vec<Option<ExactPoint>>,
}

impl WitnessTable {
    pub(crate) fn new(level_count: usize) -> Self {
        Self {
            entries: vec![None; level_count],
        }
    }

    pub(crate) fn record(&mut self, level: model::LevelId, point: ExactPoint) {
        if let Some(slot) = self.entries.get_mut(level.index()) {
            *slot = Some(point);
        }
    }

    pub(crate) fn fill_last_if_missing(&mut self, point: ExactPoint) {
        if let Some(last_slot) = self.entries.last_mut()
            && last_slot.is_none()
        {
            *last_slot = Some(point);
        }
    }

    pub(crate) fn get(&self, level: model::LevelId) -> Option<&ExactPoint> {
        self.entries.get(level.index()).and_then(Option::as_ref)
    }
}

#[derive(Clone, Debug)]
pub(crate) struct EarlyRay {
    pub(crate) level: model::LevelId,
    pub(crate) ray: solve::Ray,
}

struct LevelCursor {
    level: model::LevelId,
    last_incumbent: Option<value::Value>,
    last_bound: Option<value::Value>,
}

impl LevelCursor {
    fn new() -> Self {
        Self {
            level: model::LevelId::from_slot(0),
            last_incumbent: None,
            last_bound: None,
        }
    }

    fn reset(&mut self, level: model::LevelId) {
        self.level = level;
        self.last_incumbent = None;
        self.last_bound = None;
    }
}

fn level_id_from_index(index: usize) -> model::LevelId {
    model::LevelId::from_slot(u32::try_from(index).unwrap_or(u32::MAX))
}
