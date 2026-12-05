//! Resumable branch-and-bound slice execution and level tree stepping.
//!
//! # References
//!
//! - A. H. Land, A. G. Doig (1960). An automatic method of solving discrete programming problems. Econometrica 28(3):497-520.
//! - J. T. Linderoth, M. W. P. Savelsbergh (1999). A computational study of search strategies for mixed integer programming. INFORMS Journal on Computing 11(2):173-187.

use std::time::Instant;

use milp_core::certificate::proof;
use milp_core::control::{self, job, stop, tally, work};
use milp_core::invariant;
use milp_core::lp::structure::store;
use milp_core::lp::{self, boxes};
use milp_core::model::level;
use milp_core::space::{self, method, record, shared};

use crate::tree::{self, closing, lowered, opening, propagate, settings, stage, walk};

impl<F, A> super::Search<F, A>
where
    F: FnMut() -> Result<method::Formed<A>, invariant::Error>,
    A: lowered::Lowered,
{
    // One action: the opening's next, or a node's once the tree is open; none before a level
    // begins or once no node is left to take.
    fn act<'r, S>(
        &mut self,
        shared: &mut S,
        rens: Option<
            &mut (
                     dyn FnMut(
                &mut S,
                level::Id,
                &milp_core::space::point::Relaxed,
                work::Units,
            ) -> Result<work::Units, invariant::Error>
                         + 'r
                 ),
        >,
    ) -> Result<Option<super::Acted>, invariant::Error>
    where
        S: shared::Shared<Witness = A::Witness>,
    {
        if let Some(sprinted) = self.try_sprint_act(shared, rens)? {
            return Ok(Some(sprinted));
        }
        let constants = self.spec.constants;
        let Some(ready) = self.stage.get() else {
            return Ok(None);
        };
        let (lp, pool, store, domain) = ready.parts();
        let context = constants.context(domain);
        let super::Begun::Level {
            opening,
            closing,
            pending_store,
            ..
        } = &mut self.begun
        else {
            return Ok(None);
        };

        if let opening::Phase::Open(tree) = opening.phase_mut() {
            if let Some(pending) = pending_store.as_ref()
                && !tree.exhausted()
                && !tree.has_in_process()
                && tree.nodes_processed() >= pending.min_nodes
                && let Some(pending) = pending_store.take()
            {
                let scoped = build_store(
                    lp,
                    store,
                    shared,
                    constants.weights(),
                    &pending.base,
                    pending.root.as_deref(),
                );
                tree.reset_propagation_fixpoint();
                return Ok(Some(super::Acted::ran(scoped)));
            }
            let visited = walk::Walk::new(
                walk::Engine {
                    lp,
                    pool,
                    store,
                    tree,
                },
                walk::Driver {
                    shared,
                    pseudocosts: &mut self.carry.pseudocosts,
                    context,
                    closing: closing.as_deref_mut(),
                },
            )
            .act()?;
            #[cfg(any(test, feature = "testing"))]
            if tree.recounted() != tree.bytes() || !tree.derived() || !tree.scanned() {
                return Err(invariant::Error::new(&"search::tree::account"));
            }
            if visited.is_some() {
                if constants
                    .settings()
                    .propagation
                    .cutoff
                    .admits(lp.formulation(), shared.level().id())
                {
                    super::Search::<F, A>::derive(lp, tree, domain, shared);
                }
                super::Search::<F, A>::report(tree, shared);
            } else if tree.exhausted() {
                super::Search::<F, A>::report(tree, shared);
            }
            return Ok(visited);
        }

        // The opening advances by value, through its phases; the level is begun again at once.
        let super::Begun::Level {
            held,
            opening,
            mut closing,
            mut pending_store,
        } = std::mem::replace(&mut self.begun, super::Begun::Idle)
        else {
            return Ok(None);
        };
        let (mut opening, taken) = opening.advance(
            lp,
            pool,
            shared,
            context,
            closing.as_deref_mut().and_then(closing::Closing::analyzer),
        )?;
        let mut scoped = work::Units::new(0);
        if let opening::Phase::Open(tree) = opening.phase() {
            super::Search::<F, A>::report(tree, shared);
            let propagating = context.settings().propagation.store;
            if let Some(mut pending) = pending_store.take() {
                if !tree.exhausted() {
                    let root = match propagating.level == propagate::Mode::Level {
                        true => Some(Box::new(
                            boxes::Boxes::read(lp, &[shared.at_cutoff()])
                                .ok_or_else(|| invariant::Error::new(&"search::act"))?,
                        )),
                        false => None,
                    };
                    if pending.min_nodes == 0 {
                        scoped = build_store(
                            lp,
                            store,
                            shared,
                            constants.weights(),
                            &pending.base,
                            root.as_deref(),
                        );
                    } else {
                        pending.root = root;
                        pending_store = Some(pending);
                    }
                }
            } else if propagating.on() && propagating.level == propagate::Mode::Level {
                // `Build::Begin` already populated the global store; append level-scoped records.
                let root = boxes::Boxes::read(lp, &[shared.at_cutoff()])
                    .ok_or_else(|| invariant::Error::new(&"search::act"))?;
                let found = store::Pass::new(lp.formulation().problem(), &root).run();
                shared.count(tally::Tally::store(found.read(), 0));
                scoped = constants.weights().propagation(found.read());
                *store = std::mem::take(store).scoped(found, root);
            }
        }
        // A switch replaced the engine the level's mark was taken on.
        let held = opening.take_held().unwrap_or(held);
        self.carry.vub_rows = opening.vub_rows();
        self.begun = super::Begun::Level {
            held,
            opening: Box::new(opening),
            closing,
            pending_store,
        };
        Ok(Some(super::Acted::Ran {
            units: taken.work().add(scoped),
            apart: taken.apart(),
        }))
    }

    fn report(tree: &tree::Tree, shared: &mut impl shared::Shared) {
        if !tree.exhausted() {
            if let Some(bound) = tree.bound() {
                shared.raise(bound);
            }
            return;
        }

        match shared.value() {
            Some(value) => {
                shared.raise(proof::Proven::Bound(value));
                if tree.position() == level::Position::Last {
                    shared.resolve();
                }
            }
            None => {
                shared.raise(proof::Proven::Infeasible);
            }
        }
    }

    // A better incumbent fixes more columns from the root's reduced costs, for the whole level,
    // each shared in the caller's columns.
    fn derive(
        lp: &lp::NodeLp,
        tree: &mut tree::Tree,
        domain: &A,
        shared: &mut impl shared::Shared,
    ) {
        let Some(value) = shared.value() else {
            return;
        };
        let validity = shared.at_cutoff();

        for change in tree.derive(lp.formulation(), value) {
            if let Some(change) = space::Space::outward(domain, change.problem()) {
                shared.fix(change, validity);
            }
        }
    }
}

impl<F, A> method::Method for super::Search<F, A>
where
    F: FnMut() -> Result<method::Formed<A>, invariant::Error>,
    A: lowered::Lowered,
{
    type Witness = A::Witness;

    fn applicability(&self, _level: level::Id) -> method::Applicability {
        method::Applicability::Exact
    }

    fn advance(
        &mut self,
        shared: &mut impl shared::Shared<Witness = A::Witness>,
        slice: work::Units,
    ) -> Result<method::Progress, invariant::Error> {
        self.advance_with(shared, slice, None)
    }
}

impl<F, A> super::Search<F, A>
where
    F: FnMut() -> Result<method::Formed<A>, invariant::Error>,
    A: lowered::Lowered,
{
    pub(crate) fn advance_with<'r, S>(
        &mut self,
        shared: &mut S,
        slice: work::Units,
        mut rens: Option<
            &mut (
                     dyn FnMut(
                &mut S,
                level::Id,
                &milp_core::space::point::Relaxed,
                work::Units,
            ) -> Result<work::Units, invariant::Error>
                         + 'r
                 ),
        >,
    ) -> Result<method::Progress, invariant::Error>
    where
        S: shared::Shared<Witness = A::Witness>,
    {
        let constants = self.spec.constants;
        let grained = constants.settings().level.opening == settings::Opening::Grained;
        if constants.net().fired() {
            return Ok(method::Progress::Stopped {
                spent: work::Units::new(0),
                apart: work::Units::new(0),
                cause: stop::Cause::Clock,
            });
        }
        if let Some(cause) = shared.job().and_then(job::Job::stopped) {
            return Ok(method::Progress::Stopped {
                spent: work::Units::new(0),
                apart: work::Units::new(0),
                cause,
            });
        }
        let started = Instant::now();
        let built = match &self.stage {
            stage::Stage::Pending(_) | stage::Stage::Building(_) => {
                let span = tracing::debug_span!(
                    "setup",
                    point = control::Point::Entry.name(),
                    work = tracing::field::Empty,
                );
                // The pieces one at a time, each one's work counted at the job's check once it is
                // built, so a stop between them leaves the stage building, with nothing claimed.
                // Under a limit each piece's counts, which the setup counts whole later, are
                // metered before its check, less what its own reading metered as it went.
                let built = span.in_scope(|| {
                    let mut built = tally::Tally::default();
                    loop {
                        let since = shared.job().map(job::Job::mark);
                        let read = shared.job().and_then(job::Job::measured_done);
                        let Some(piece) = self.stage.piece(
                            constants.weights().search_setup(),
                            &constants.settings(),
                            (shared.job(), constants.grain()),
                        )?
                        else {
                            break;
                        };
                        built = built.add(piece);
                        if let Some(job) = shared.job() {
                            job.meter_since(read, piece);
                        }
                        if job::Job::after(
                            shared.job(),
                            since,
                            piece.setup(),
                            control::Point::Setup,
                        )
                        .is_some()
                        {
                            break;
                        }
                    }
                    // A problem nothing can meet costs nothing: what its pieces counted at the
                    // check is never charged.
                    Ok::<_, invariant::Error>(match self.stage {
                        stage::Stage::Unreachable => {
                            if let Some(job) = shared.job() {
                                job.withdraw(built.setup());
                            }
                            tally::Tally::default()
                        }
                        stage::Stage::Pending(_)
                        | stage::Stage::Building(_)
                        | stage::Stage::Ready(_) => built,
                    })
                })?;
                span.record("work", built.setup().get());
                built
            }
            stage::Stage::Ready(_) | stage::Stage::Unreachable => tally::Tally::default(),
        };
        match grained {
            false => shared.count(built),
            true => self.carry.debt = self.carry.debt.owe(built, work::Units::new(0)),
        }
        let setup = built.setup();
        shared.record().time(record::Span::Setup(started.elapsed()));
        // The job stopped while the problem was formed, or between the engine's pieces, or a frame
        // holding the search ended there: nothing usable is built, and nothing proved. What the
        // pieces built cost is spent, or owed.
        if self.stage.building() {
            return Ok(method::Progress::Stopped {
                spent: match grained {
                    false => setup,
                    true => work::Units::new(0),
                },
                apart: work::Units::new(0),
                cause: shared
                    .job()
                    .and_then(job::Job::ended)
                    .unwrap_or(stop::Cause::Limit),
            });
        }
        if self.stage.pending() {
            return Ok(method::Progress::Stopped {
                spent: setup,
                apart: work::Units::new(0),
                cause: shared
                    .job()
                    .and_then(job::Job::ended)
                    .unwrap_or(stop::Cause::Limit),
            });
        }
        let Some(ready) = self.stage.get() else {
            shared.raise(proof::Proven::Infeasible);
            return Ok(method::Progress::Finished {
                spent: setup,
                apart: work::Units::new(0),
            });
        };
        let before = ready.lp().counters();
        let began = Instant::now();
        let since = shared.job().map(job::Job::mark);
        let (rebuilt, lowered) = match &self.begun {
            super::Begun::Level { opening, .. } if opening.level() == shared.level().id() => {
                opening.resume(shared);
                (tally::Tally::default(), 0)
            }
            super::Begun::Level { .. } | super::Begun::Idle => self.begin(shared)?,
        };
        // What the lowering read is setup, priced as propagation, as every member that asks for
        // the held limits charges it: it grows with the problem and is no piece of the opening,
        // which is sized to the grain.
        let lowering = constants.weights().propagation(lowered);
        let begun = rebuilt.setup().add(lowering);
        if !grained && (rebuilt != tally::Tally::default() || lowered > 0) {
            // What beginning the level cost is the slice's, outside every action: a span of its
            // own carries it, so the spans under a slice still sum to what the slice spent.
            tracing::debug_span!("setup", work = begun.get()).in_scope(|| ());
        }
        if lowered > 0 {
            let lowering = tally::Tally::propagation(lowered).add(tally::Tally::charged(lowering));
            match grained {
                false => shared.count(lowering),
                true => self.carry.debt = self.carry.debt.owe(lowering, work::Units::new(0)),
            }
            shared.record().time(record::Span::Setup(began.elapsed()));
        }
        // A rebuild at the hold is charged as a switch is, by the nonzeros it read.
        if rebuilt != tally::Tally::default() {
            let counted = tally::Tally::scan(rebuilt.scanned())
                .add(tally::Tally::store(rebuilt.stored(), 0))
                .add(tally::Tally::propagation(rebuilt.propagated()))
                .add(tally::Tally::opened(rebuilt.setup()));
            match grained {
                false => shared.count(counted),
                true => self.carry.debt = self.carry.debt.owe(counted, rebuilt.setup()),
            }
        }

        // Work an action set aside is charged but does not end the slice. What building the
        // engine and beginning the level cost is the slice's setup, which the scheduler may read
        // apart from the actions' progress; under a grained opening, the slice's instalment of it.
        let opened = match (grained, self.carry.debt.owing()) {
            (false, _) => setup.add(begun),
            (true, false) => work::Units::new(0),
            (true, true) => {
                let (debt, instalment, paid) = self.carry.debt.pay(constants.grain().units());
                self.carry.debt = debt;
                shared.count(instalment);
                tracing::debug_span!("setup", work = paid.get()).in_scope(|| ());
                paid
            }
        };
        // Beginning the level is work done now, whenever the schedule is charged it. A stop here
        // runs no action, but the slice still settles the engine work beginning the level did.
        let mut stopped = job::Job::after(shared.job(), since, begun, control::Point::Setup);
        let (mut spent, mut apart) = (opened, work::Units::new(0));
        let mut accrued = work::Units::new(0);
        // Under a limit the engine's counts since the slice began, which the slice's settlement
        // counts whole, are reached before each action's check, so the check reads them, and only
        // the settlement takes them back: the actions' own counts leave them in the reading.
        let mut reaching =
            job::Pace::new(shared.job(), control::Point::NodeAction, constants.grain());
        while stopped.is_none()
            && spent.less(apart) < slice
            && !self.carry.debt.owing()
            && !constants.net().fired()
        {
            let started = Instant::now();
            let since = shared.job().map(job::Job::mark);
            let span = tracing::trace_span!("action", work = tracing::field::Empty);
            let Some(acted) = ({
                let _entered = span.enter();
                self.act(shared, rens.as_deref_mut())?
            }) else {
                break;
            };
            if let super::Acted::Stopped(cause) = acted {
                stopped = Some(cause);
                break;
            }
            span.record("work", acted.units().get());
            shared
                .record()
                .time(record::Span::Action(started.elapsed()));
            shared.count(tally::Tally::action(acted.units()));
            spent = spent.add(acted.units());
            apart = apart.add(acted.apart());
            // The action's work counts at the job's check as soon as it is done, so the slice
            // stops at the action that reaches the limit, whatever work it set aside; so does the
            // engine work no action is charged for, as it stands after the action.
            let unsettled = match (shared.job(), self.stage.get()) {
                (Some(_), Some(ready)) => {
                    if reaching.active() {
                        reaching.reach(ready.lp().spent(constants.weights(), before).tally());
                    }
                    ready.lp().unpaid(constants.weights(), before)
                }
                (None, _) | (_, None) => work::Units::new(0),
            };
            let fresh = unsettled.less(accrued);
            accrued = accrued.max(unsettled);
            if let Some(cause) = job::Job::after(
                shared.job(),
                since,
                acted.units().add(fresh),
                control::Point::NodeAction,
            ) {
                stopped = Some(cause);
                break;
            }
            if let super::Acted::Yielded(_) = acted {
                break;
            }
            // A node that lent its optimum ends the slice, so the search beside the tree starts
            // from the same node under any budget, wherever the slice would have ended.
            if self.tree().is_some_and(tree::Tree::lending) {
                break;
            }
        }
        if let Some(ready) = self.stage.get() {
            let (engine, unpaid) = ready.lp().settle(constants.weights(), before);
            // The engine work no action was charged for, priced once for the whole slice, so it
            // belongs to the slice's span and to none of its actions'.
            tracing::Span::current().record("settled", unpaid.get());
            let settled = engine.tally().add(tally::Tally::action(unpaid));
            shared.record().count(settled);
            reaching.settle(settled);
            spent = spent.add(unpaid);
            // What the actions' estimates of it counted beyond the settled work leaves the job's
            // work in flight again.
            if let Some(job) = shared.job() {
                job.accrue(unpaid.less(accrued));
                job.withdraw(accrued.less(unpaid));
            }
        }

        let stalled = match &self.begun {
            super::Begun::Level { opening, .. } => {
                matches!(opening.phase(), opening::Phase::Open(tree) if tree.stalled())
            }
            super::Begun::Idle => false,
        };
        // A stop with nodes left never reads as a finished tree: the bound it raised stands.
        if let Some(cause) = stopped {
            return Ok(method::Progress::Stopped {
                spent,
                apart,
                cause,
            });
        }
        Ok(match (stalled, constants.net().fired()) {
            (true, _) => method::Progress::Finished { spent, apart },
            (false, true) => method::Progress::Stopped {
                spent,
                apart,
                cause: stop::Cause::Clock,
            },
            (false, false) if slice.get() == 0 => method::Progress::Finished { spent, apart },
            (false, false) => method::Progress::Working {
                spent,
                apart,
                setup: opened,
            },
        })
    }
}

fn build_store(
    lp: &lp::NodeLp,
    store: &mut store::Store,
    shared: &mut impl shared::Shared,
    weights: work::Weights,
    base: &boxes::Boxes,
    root: Option<&boxes::Boxes>,
) -> work::Units {
    let mut built = store::Pass::new(lp.formulation().problem(), base).run();
    shared.count(tally::Tally::store(built.read(), 0));
    let mut work = weights.propagation(built.read());
    if let Some(root) = root {
        let found = store::Pass::new(lp.formulation().problem(), root).run();
        shared.count(tally::Tally::store(found.read(), 0));
        work = work.add(weights.propagation(found.read()));
        built = built.scoped(found, root.clone());
    }
    *store = built;

    work
}
