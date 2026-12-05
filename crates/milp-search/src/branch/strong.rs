//! Strong branching with hot start.
//!
//! # References
//!
//! - D. Applegate, R. Bixby, V. Chvátal, W. Cook (1995). Finding cuts in the TSP (A preliminary report). DIMACS Technical Report 95-05, Rutgers University.
//! - Tobias Achterberg, Thorsten Koch, Alexander Martin (2005). Branching rules revisited. Operations Research Letters 33(1):42-54.

use milp_core::control::{tally, work};
use milp_core::invariant;
use milp_core::lp::{self, accounting, change, column, objective, trail};
use milp_core::space::{record, shared};
use milp_simplex::bound::deferred;
use milp_simplex::{bound as engine_bound, hot, outcome, solve};

use crate::branch;
use crate::branch::pseudocost;
use crate::effort;
use crate::node::bound;
use crate::tree::closing;

// Strong branching from a node's optimum: the engine's state is anchored once, and each child is
// tightened, solved with a few pivots, undone and resumed from the hold, so no probe pays for a
// refactorisation and the node's state is the engine's again after every probe. Each probe keeps
// its pivots and, for a child it closed, where; what reads the level's closings, reads a closed child's
// proof before the engine is undone. A child left open keeps its exact bound unevaluated, its
// pass counted where the probe stands as an evaluation's would be, and the bound is evaluated
// over the anchored engine only for the children the node branches into.
pub(crate) struct Strong<'s> {
    spec: Spec<'s>,
    hooks: ProbeHooks<'s>,
    collector: ProbeCollector,
}

pub(crate) struct Spec<'s> {
    pub(crate) objective: &'s objective::Objective,
    pub(crate) cutoff: Option<i64>,
    pub(crate) pivots: solve::Pivots,
    pub(crate) weights: work::Weights,
    pub(crate) anchor: Anchor,
    pub(crate) depth: u32,
}

impl<'s> Strong<'s> {
    pub(crate) fn new(
        lp: &'s mut lp::NodeLp,
        closing: Option<&'s mut closing::Closing>,
        spec: Spec<'s>,
    ) -> Strong<'s> {
        let start = lp.counters();
        Strong {
            spec,
            hooks: ProbeHooks { lp, closing },
            collector: ProbeCollector {
                start,
                probes: Vec::new(),
                conflict_columns: Vec::new(),
                work: work::Units::new(0),
                analysed: 0,
                hot_hold: HotHold::Valid,
            },
        }
    }

    // Whether a probe solved over a fallback slack basis invalidated the node's hot-start hold.
    pub(crate) fn hot_hold(&self) -> HotHold {
        self.collector.hot_hold
    }

    // The work the probes so far took.
    pub(crate) fn work(&self) -> work::Units {
        self.collector.work
    }

    // Applies harvested learned-row conflict activity bumps to cross-level pseudocosts before
    // recording probe counters.
    pub(crate) fn apply_feedback(&mut self, pseudocosts: &mut pseudocost::Pseudocosts) {
        if !self.collector.conflict_columns.is_empty() {
            pseudocosts.step_conflict_decay();
            for column in self.collector.conflict_columns.drain(..) {
                pseudocosts.bump_conflict(column, 1.0);
            }
        }
    }

    // Records each probe side's observation outcome into the deterministic effort controller.
    pub(crate) fn record_effort(&self, controller: &mut effort::EffortController) {
        for record in &self.collector.probes {
            controller.record_probe_side(record.outcome);
        }
    }

    // Counts each probe and its pivots, each child it closed and where, and the work they took
    // at the node's depth; returns that work.
    pub(crate) fn record(self, shared: &mut impl shared::Shared) -> work::Units {
        let depth = self.spec.depth;
        for record in self.collector.probes {
            shared.record().event(record::Event::Probed {
                pivots: record.pivots,
            });
            if let Some(site) = record.closed {
                shared
                    .record()
                    .event(record::Event::Pruned(record::Prune { site, depth }));
            }
        }
        if self.collector.analysed > 0 {
            shared.count(tally::Tally::conflict(self.collector.analysed, 0));
        }
        if self.collector.work.get() > 0 {
            shared.record().event(record::Event::ProbeWork {
                units: self.collector.work.get(),
                depth,
            });
        }

        self.collector.work
    }

    // The engine's counts since the probes began, which the slice's settlement counts whole.
    pub(crate) fn spent(&self) -> accounting::Spent {
        self.hooks.lp.spent(self.spec.weights, self.collector.start)
    }
}

impl branch::Prober for Strong<'_> {
    type Kept = deferred::Deferred;

    fn probe(
        &mut self,
        column: column::Id,
        direction: branch::Direction,
        below: i64,
    ) -> Result<branch::Probe<deferred::Deferred>, invariant::Error> {
        let at = &"search::strong::probe";
        let (side, value) = match direction {
            branch::Direction::Down => (engine_bound::Side::Upper, below),
            branch::Direction::Up => (engine_bound::Side::Lower, below + 1),
        };
        let before = self.hooks.lp.counters();
        // The probe's bound is the floor or ceiling of a fractional value inside the box, never
        // looser than it, so the engine takes the call as it would directly.
        let arrival = self.hooks.lp.tighten(
            &[change::Change::new(column, side, value)],
            trail::Reason::Branch,
            self.spec.depth.saturating_add(1),
        )?;
        let (_, engine) = self.hooks.lp.parts();

        let mut closed = None;
        let probe = match arrival {
            lp::Arrival::Empty => {
                closed = Some((record::Site::StrongEmpty, None));
                branch::Probe::Empty
            }
            lp::Arrival::Ready => {
                let solved = engine
                    .solve(solve::Request {
                        budget: solve::Budget {
                            pivots: self.spec.pivots,
                        },
                        cutoff: self.spec.cutoff,
                        bound: solve::Bound::Asked,
                    })
                    .map_err(|error| invariant::Error::engine(at, &error))?;
                let anchor = self.spec.anchor.mark().engine();
                // An unfinished probe's bound is kept where the probe stopped, with its pass
                // counted there, inside the probe's charge, as when it was evaluated at once.
                match solved {
                    outcome::Outcome::Infeasible(farkas) => {
                        closed = Some((record::Site::StrongInfeasible, Some(farkas)));
                        branch::Probe::Infeasible
                    }
                    outcome::Outcome::Cutoff(_) => {
                        closed = Some((record::Site::StrongCutoff, None));
                        branch::Probe::Cutoff
                    }
                    outcome::Outcome::Unsolved(_) => branch::Probe::Unfinished {
                        kept: engine
                            .defer_bound(anchor)
                            .map_err(|error| invariant::Error::engine(at, &error))?,
                    },
                    outcome::Outcome::Optimal(view) => branch::Probe::Solved {
                        objective: view.objective(),
                        kept: view
                            .defer(anchor)
                            .map_err(|error| invariant::Error::engine(at, &error))?,
                    },
                }
            }
        };

        if let (Some(closing), Some((site, farkas))) = (self.hooks.closing.as_deref_mut(), &closed)
            && *site != record::Site::StrongEmpty
        {
            let proof = match farkas {
                Some(farkas) => Some((farkas.binding(), farkas.multipliers().to_vec())),
                None => self
                    .hooks
                    .lp
                    .engine()
                    .multipliers()
                    .map(|(binding, listed)| (binding, listed.to_vec())),
            };
            let against = match site {
                record::Site::StrongCutoff => self
                    .spec
                    .cutoff
                    .map(|cutoff| (self.spec.objective.id(), cutoff)),
                _ => None,
            };
            closing.proved(self.hooks.lp, *site, self.spec.depth, proof, against);
            if let Some(analyzer) = closing.analyzer() {
                let analysed = analyzer.take_analysed();
                let learned_cols = analyzer.take_learned_columns();
                self.collector.conflict_columns.extend(learned_cols);
                self.collector.analysed = self.collector.analysed.saturating_add(analysed);
                self.collector.work = self
                    .collector
                    .work
                    .add(self.spec.weights.propagation(analysed));
            }
        }

        let spent = self.hooks.lp.charge(self.spec.weights, before);
        self.hooks
            .lp
            .undo(self.spec.anchor.mark())
            .map_err(|error| invariant::Error::engine(at, &error))?;
        match self.hooks.lp.recover(self.spec.anchor.hold()) {
            Ok(()) => {}
            // If an engine fallback reset a crashed basis and cleared the hot-start slot, bounds at
            // `anchor.mark()` are already restored by `undo`; mark stale so this node finishes its
            // remaining scan by pseudocost estimates instead of abandoning the subtree.
            Err(hot::Error::Stale) => {
                self.collector.hot_hold = HotHold::Stale;
            }
            Err(error) => {
                return Err(invariant::Error::engine(at, &error));
            }
        }

        let outcome = match &probe {
            branch::Probe::Solved { .. } => effort::ProbeOutcome::Observed,
            branch::Probe::Unfinished { .. } => effort::ProbeOutcome::Unfinished,
            branch::Probe::Empty | branch::Probe::Infeasible | branch::Probe::Cutoff => {
                effort::ProbeOutcome::Closed
            }
        };

        self.collector.work = self.collector.work.add(spent.work());
        self.collector.probes.push(ProbeRecord {
            pivots: spent.pivots(),
            closed: closed.map(|(site, _)| site),
            outcome,
        });
        Ok(probe)
    }

    // Evaluated over the anchored engine, which counts no pass, since the probe counted it, but
    // counts an overflow as the probe's own evaluation did.
    fn bound(&mut self, kept: &deferred::Deferred) -> Result<bound::Bound, invariant::Error> {
        let safe = self
            .hooks
            .lp
            .engine_mut()
            .evaluate_deferred(kept)
            .map_err(|error| invariant::Error::engine(&"search::strong::bound", &error))?;

        Ok(bound::Bound::of(
            safe.and_then(|safe| self.spec.objective.bound(&safe)),
        ))
    }
}

// Engine mark and hot-start handle captured at a node's optimum before strong-branch probing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Anchor {
    mark: lp::Mark,
    hold: hot::Hold,
}

impl Anchor {
    // Captures the current trail mark and engine hot-start hold on `lp`.
    pub(crate) fn at(lp: &mut lp::NodeLp) -> Anchor {
        let mark = lp.mark();
        let (_, engine) = lp.parts();
        let hold = engine.hold();

        Anchor { mark, hold }
    }

    // Trail mark restored after each child probe.
    pub(crate) fn mark(&self) -> lp::Mark {
        self.mark
    }

    // Hot-start engine hold recovered after each child probe.
    pub(crate) fn hold(&self) -> &hot::Hold {
        &self.hold
    }
}

struct ProbeHooks<'s> {
    lp: &'s mut lp::NodeLp,
    closing: Option<&'s mut closing::Closing>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HotHold {
    Valid,
    Stale,
}

struct ProbeCollector {
    start: lp::Reading,
    probes: Vec<ProbeRecord>,
    conflict_columns: Vec<column::Id>,
    work: work::Units,
    analysed: u64,
    hot_hold: HotHold,
}

#[derive(Clone, Copy, Debug)]
struct ProbeRecord {
    pivots: u64,
    closed: Option<record::Site>,
    outcome: effort::ProbeOutcome,
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::control::work;
    use milp_core::lp::{self, change, column, formulation, objective, trail};
    use milp_core::model::{level, value};
    use milp_core::testing::{covering, mixed};
    use milp_simplex::{bound as engine_bound, outcome, solve};

    use crate::branch::Prober as _;
    use crate::branch::{self, strong};
    use crate::node::bound;

    // A probe's kind with its bound as the scan reads it.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Read {
        Infeasible,
        Cutoff,
        Empty,
        Solved(f64, bound::Bound),
        Unfinished(bound::Bound),
    }

    fn request(pivots: u32, cutoff: Option<i64>, bound: solve::Bound) -> solve::Request {
        solve::Request {
            budget: solve::Budget {
                pivots: solve::Pivots::new(pivots),
            },
            cutoff,
            bound,
        }
    }

    // A probe as strong branching took one before its bounds were kept for later: the child's
    // exact bound evaluated where the probe stopped, inside the probe's charge.
    fn eager(
        lp: &mut lp::NodeLp,
        objective: &objective::Objective,
        (pivots, cutoff): (u32, Option<i64>),
        anchor: strong::Anchor,
        change: change::Change,
    ) -> (Read, work::Units) {
        let before = lp.counters();
        let arrival = lp.tighten(&[change], trail::Reason::Branch, 1).unwrap();
        let (_, engine) = lp.parts();
        let read = match arrival {
            lp::Arrival::Empty => Read::Empty,
            lp::Arrival::Ready => match engine
                .solve(request(pivots, cutoff, solve::Bound::Asked))
                .unwrap()
            {
                outcome::Outcome::Infeasible(_) => Read::Infeasible,
                outcome::Outcome::Cutoff(_) => Read::Cutoff,
                outcome::Outcome::Unsolved(_) => Read::Unfinished(bound::Bound::of(
                    engine
                        .bound()
                        .unwrap()
                        .and_then(|safe| objective.bound(&safe)),
                )),
                outcome::Outcome::Optimal(view) => Read::Solved(
                    view.objective(),
                    bound::Bound::of(view.safe().unwrap().and_then(|safe| objective.bound(&safe))),
                ),
            },
        };
        let spent = lp.charge(work::Weights::default(), before);
        lp.undo(anchor.mark()).unwrap();
        lp.recover(anchor.hold()).unwrap();

        (read, spent.work())
    }

    // The same probe through `Strong`, its kept bound evaluated once the engine is back at the
    // anchor, as the scan evaluates its branching's.
    fn kept(
        lp: &mut lp::NodeLp,
        objective: &objective::Objective,
        (pivots, cutoff): (u32, Option<i64>),
        anchor: strong::Anchor,
        (column, direction, below): (column::Id, branch::Direction, i64),
    ) -> (Read, work::Units) {
        let mut strong = strong::Strong::new(
            lp,
            None,
            strong::Spec {
                objective,
                cutoff,
                pivots: solve::Pivots::new(pivots),
                weights: work::Weights::default(),
                anchor,
                depth: 0,
            },
        );
        let read = match strong.probe(column, direction, below).unwrap() {
            branch::Probe::Infeasible => Read::Infeasible,
            branch::Probe::Cutoff => Read::Cutoff,
            branch::Probe::Empty => Read::Empty,
            branch::Probe::Solved { objective, kept } => {
                Read::Solved(objective, strong.bound(&kept).unwrap())
            }
            branch::Probe::Unfinished { kept } => Read::Unfinished(
                kept.map_or(bound::Bound::Unknown, |kept| strong.bound(&kept).unwrap()),
            ),
        };

        (read, strong.work())
    }

    // The program's node LP solved to its optimum, with the objective of its first level and the
    // optimum's bound on it.
    fn node(
        problem: &Arc<milp_core::model::problem::MipProblem>,
    ) -> Option<(lp::NodeLp, objective::Objective, Option<i128>)> {
        let mut lp = lp::NodeLp::new(formulation::Formulation::new(Arc::clone(problem)).ok()?);
        let objective = lp.formulation().objective(level::Id::new(0))?.clone();
        let (_, engine) = lp.parts();
        let root = match engine
            .solve(request(u32::MAX, None, solve::Bound::Each))
            .ok()?
        {
            outcome::Outcome::Optimal(view) => view
                .safe()
                .ok()?
                .and_then(|safe| objective.bound(&safe).and_then(value::Value::integral)),
            _ => return None,
        };

        Some((lp, objective, root))
    }

    // Every probe of the open columns of small mixed programs and of covering programs large enough
    // for a cutoff check to come due, at a budget that leaves some unfinished and one that finishes
    // them, without a cutoff, at the root's bound and below it: kept and evaluated later, each probe
    // reads the bound it read when evaluated at once, charges the same work, and leaves every engine
    // counter, its bound's pass and overflows among them, where it was left.
    #[test]
    fn a_probe_charges_its_bound_pass_as_when_its_bound_was_evaluated_at_once() {
        let mut kinds = [0_u32; 5];

        let problems = (0..120)
            .map(|seed| (seed, mixed::Mixed::draw(seed).problem()))
            .chain((0..4).map(|seed| {
                let drawn = covering::Covering::draw(
                    seed,
                    120,
                    30,
                    covering::Mix::Many,
                    covering::Aim::Cost,
                );
                (1_000 + seed, drawn.problem())
            }));

        for (seed, problem) in problems {
            let Some(problem) = problem.map(Arc::new) else {
                continue;
            };
            let (Some((mut now, objective, root)), Some((mut later, ..))) =
                (node(&problem), node(&problem))
            else {
                continue;
            };
            let cutoffs = [
                None,
                root.and_then(|root| {
                    objective.cutoff(value::Value::from(root), level::Position::Last)
                }),
                root.and_then(|root| {
                    objective.cutoff(value::Value::from(root), level::Position::Earlier)
                }),
            ];
            let (anchored, kept_at) =
                (strong::Anchor::at(&mut now), strong::Anchor::at(&mut later));
            let columns: Vec<(column::Id, i64)> = now
                .formulation()
                .map()
                .columns()
                .filter_map(|(id, _)| {
                    let bounds = now
                        .engine()
                        .bounds(engine_bound::Target::Column(id.column()))?;
                    (bounds.lower() < bounds.upper()).then_some((id, bounds.lower()))
                })
                .take(40)
                .collect();

            for pivots in [1, 1_000] {
                for cutoff in cutoffs {
                    for &(id, below) in &columns {
                        for direction in [branch::Direction::Down, branch::Direction::Up] {
                            let change = match direction {
                                branch::Direction::Down => {
                                    change::Change::new(id, engine_bound::Side::Upper, below)
                                }
                                branch::Direction::Up => {
                                    change::Change::new(id, engine_bound::Side::Lower, below + 1)
                                }
                            };
                            let today =
                                eager(&mut now, &objective, (pivots, cutoff), anchored, change);
                            let deferred = kept(
                                &mut later,
                                &objective,
                                (pivots, cutoff),
                                kept_at,
                                (id, direction, below),
                            );

                            assert_eq!(today, deferred, "seed {seed}");
                            assert_eq!(
                                now.counters().counters(),
                                later.counters().counters(),
                                "seed {seed}"
                            );
                            let kind = match today.0 {
                                Read::Infeasible => 0,
                                Read::Cutoff => 1,
                                Read::Empty => 2,
                                Read::Solved(..) => 3,
                                Read::Unfinished(_) => 4,
                            };
                            *kinds.get_mut(kind).unwrap() += 1;
                        }
                    }
                }
            }
        }

        let [infeasible, cutoff, _, solved, unfinished] = kinds;
        assert!(
            infeasible > 0 && cutoff > 0 && solved > 0 && unfinished > 0,
            "{kinds:?}"
        );
    }
}
