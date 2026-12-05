//! Execute one resumable branch-and-bound step on the open tree—selecting or continuing a node, stepping its process, and acting on settled outcomes—because every action must stay metered under deterministic work units.

use milp_core::control::{self, stop, tally, work};
use milp_core::cut::pool;
use milp_core::invariant;
use milp_core::lp;
use milp_core::lp::structure::store;
use milp_core::space::{record, shared};

use crate::branch::pseudocost;
use crate::node::bound;
use crate::tree::{self, approach, closing, context, lowered, plunge, process, settings, visit};

// One action on a level's open tree: the node in process, else the next node, moved to and readied
// for its LP, which starts in the same action; once a node settles, what it came to is acted on.
// What reads the level's closings, when anything does, goes along to read what the action closes.
pub(crate) struct Walk<'w, 'c, S, A> {
    engine: Engine<'w>,
    driver: Driver<'w, 'c, S, A>,
}

pub(crate) struct Engine<'w> {
    pub(crate) lp: &'w mut lp::NodeLp,
    pub(crate) pool: &'w mut pool::CutPool,
    pub(crate) store: &'w store::Store,
    pub(crate) tree: &'w mut tree::Tree,
}

pub(crate) struct Driver<'w, 'c, S, A> {
    pub(crate) shared: &'w mut S,
    pub(crate) pseudocosts: &'w mut pseudocost::Pseudocosts,
    pub(crate) context: context::Context<'c, A>,
    pub(crate) closing: Option<&'w mut closing::Closing>,
}

impl<'w, 'c, S, A> Walk<'w, 'c, S, A>
where
    S: shared::Shared<Witness = A::Witness>,
    A: lowered::Lowered,
{
    pub(crate) fn new(engine: Engine<'w>, driver: Driver<'w, 'c, S, A>) -> Walk<'w, 'c, S, A> {
        Walk { engine, driver }
    }

    // The action and the work it took; none once no node is left to take. A node is one span
    // from the action that takes it to the one that settles it, every action between run in it.
    pub(crate) fn act(mut self) -> Result<Option<tree::Acted>, invariant::Error> {
        let (process, readied) = match self.engine.tree.take_process() {
            Some(process) => (process, work::Units::new(0)),
            None => {
                let next = match self.take(self.driver.context.settings().frontier.open_nodes)? {
                    Taken::Node(next) => *next,
                    Taken::Empty => return Ok(None),
                    Taken::Stopped(cause) => return Ok(Some(tree::Acted::Stopped(cause))),
                };
                let bound = next.node().bound();
                let mut stretch = record::Stretch::new(tracing::debug_span!(
                    "node",
                    point = control::Point::NodeAction.name(),
                    bound = ?bound,
                    depth = next.node().depth(),
                    work = tracing::field::Empty,
                ));
                let span = stretch.span().clone();
                let _entered = span.enter();
                let (prepared, units) = visit::Visit::new(visit::Request {
                    lp: self.engine.lp,
                    pool: self.engine.pool,
                    store: self.engine.store,
                    tree: self.engine.tree,
                    shared: self.driver.shared,
                    context: self.driver.context,
                    closing: self.driver.closing.as_deref_mut(),
                })
                .run(next);
                let resolved_cols = self.engine.tree.drain_conflict_columns();
                if !resolved_cols.is_empty() {
                    self.driver.pseudocosts.step_conflict_decay();
                    for col in resolved_cols {
                        self.driver.pseudocosts.bump_conflict(col, 1.0);
                    }
                }
                let inferred = self.engine.tree.take_last_inference();
                self.driver.shared.count(tally::Tally::settled(units));
                stretch.charge(units);
                let readied = match prepared {
                    Ok(visit::Prepared::Ready { node, domain }) => {
                        if inferred > 0
                            && let Some(origin) = node.origin()
                        {
                            let count = f64::from(u32::try_from(inferred).unwrap_or(u32::MAX));
                            self.driver
                                .pseudocosts
                                .record_inference(origin.column(), count);
                        }
                        process::Process::new(
                            node,
                            domain,
                            self.engine.lp,
                            self.driver.shared,
                            self.driver.context.settings(),
                            stretch,
                        )
                    }
                    Ok(visit::Prepared::Settled(visited)) => {
                        self.settled(Ok(visited), bound);
                        return Ok(Some(tree::Acted::ran(units)));
                    }
                    Err(error) => Err(error),
                };
                match readied {
                    Ok(process) => (process, units),
                    Err(error) => {
                        self.settled(Err(error), bound);
                        return Ok(Some(tree::Acted::ran(units)));
                    }
                }
            }
        };

        let bound = process.node().bound();
        let mut stretch = process.stretch().clone();
        let span = stretch.span().clone();
        let (advanced, taken) = span.in_scope(|| {
            process.advance(process::Step {
                lp: self.engine.lp,
                pool: self.engine.pool,
                tree: self.engine.tree,
                shared: self.driver.shared,
                pseudocosts: self.driver.pseudocosts,
                context: self.driver.context,
                closing: self.driver.closing.as_deref_mut(),
            })
        });
        stretch.charge(taken.work());
        // A node's cut loop sets apart what the root's would, so its tableau pass and its check
        // end no slice the same pass at the root would not.
        let ran = tree::Acted::Ran {
            units: readied.add(taken.work()),
            apart: taken.apart(),
        };
        // Only an action that reached the advance is tallied, with its visit's work; one whose node
        // settled at its visit returned above untallied.
        self.engine.tree.acted(ran.units());
        Ok(Some(match advanced {
            Ok(process::Advanced::Continuing(process)) => {
                self.engine.tree.hold_process(process.stretched(stretch));
                ran
            }
            Ok(process::Advanced::Yielded(process)) => {
                self.engine.tree.hold_process(process.stretched(stretch));
                tree::Acted::Yielded(ran.units())
            }
            Ok(process::Advanced::Settled(visited)) => {
                self.settled(Ok(visited), bound);
                ran
            }
            Err(error) => {
                self.settled(Err(error), bound);
                ran
            }
        }))
    }

    // The next node, with the engine moved back to the root first when it jumps; reaching a set
    // limit of open nodes leaves every one open for good. Before a node is taken, with none in
    // process, the tree reports its bytes to the job's memory frame: past the frame's hard budget
    // the search stops there, every node still where the tree keeps it, and a stop in the main
    // frame stops the job.
    fn take(&mut self, limit: settings::Nodes) -> Result<Taken, invariant::Error> {
        if limit.reached(self.engine.tree.open()) {
            tracing::debug!(open = self.engine.tree.open(), "nodes");
            self.engine.tree.abandon();
        }
        let memory = self.driver.context.settings().frontier.memory;
        let over =
            self.engine
                .tree
                .pressed(self.driver.shared.job(), self.driver.shared.value(), memory);
        self.engine
            .tree
            .switch(self.driver.shared.counters().nodes());
        let steps = self.engine.tree.take_steps();
        if steps > 0 {
            self.driver.shared.count(tally::Tally::queue(steps));
        }
        let (keyed, copied) = self.engine.tree.take_handled();
        if keyed > 0 || copied > 0 {
            self.driver.shared.count(tally::Tally::apart(
                tally::Apart::queue(keyed).add(tally::Apart::copy(copied)),
            ));
        }
        if over {
            if let Some(job) = self.driver.shared.job() {
                job.stop(stop::Cause::Memory);
            }
            tracing::debug!(bytes = self.engine.tree.bytes().get(), "memory");
            return Ok(Taken::Stopped(stop::Cause::Memory));
        }
        if self.driver.shared.record().sink().is_none() {
            let input = tree::RestartInput {
                policy: self.driver.context.settings().frontier.restarts,
                processed: self.driver.shared.counters().nodes(),
                incumbent: match self.driver.shared.incumbent() {
                    Some(_) => tree::IncumbentState::Present,
                    None => tree::IncumbentState::Absent,
                },
            };
            self.engine.tree.maybe_restart(
                self.engine.lp,
                self.driver.shared.fixings(),
                self.driver.context.domain(),
                self.driver.pseudocosts,
                input,
            )?;
        }
        let Some(next) = self.engine.tree.take(self.driver.shared.value()) else {
            return Ok(Taken::Empty);
        };
        if matches!(next.approach(), approach::Approach::Jump) {
            self.engine.tree.reroot(
                self.engine.lp,
                self.driver.shared.fixings(),
                self.driver.context.domain(),
            )?;
        }

        Ok(Taken::Node(Box::new(next)))
    }

    // Acts on what a node came to: the plunge goes on into a child or the sibling, or the node is
    // requeued for a retry, or stays open for good. The error was logged where it arose; a broken
    // engine proves nothing, so the node stays open and the level ends as cut rather than failing
    // the solve.
    fn settled(&mut self, visited: Result<visit::Visited, invariant::Error>, bound: bound::Bound) {
        let settings = self.driver.context.settings();
        let plunge = plunge::Plunge::new(settings.frontier.plunge, settings.frontier.plunging);
        let value = self.driver.shared.value();

        match visited {
            Ok(visit::Visited::Pruned) => {
                self.engine.tree.clear_current_fixpoint();
                plunge::Dive::new(self.engine.tree, self.driver.pseudocosts, plunge).follow(value)
            }
            Ok(visit::Visited::Branched(fork)) => {
                plunge::Dive::new(self.engine.tree, self.driver.pseudocosts, plunge).branch(
                    &fork,
                    self.engine.lp,
                    value,
                    self.driver.shared.record().sink(),
                )
            }
            Ok(visit::Visited::Retry(node)) => {
                self.engine.tree.clear_current_fixpoint();
                self.engine.tree.push(node);
            }
            Ok(visit::Visited::Stuck(bound)) => {
                self.engine.tree.clear_current_fixpoint();
                self.engine.tree.stick(bound);
            }
            Err(_) => {
                self.engine.tree.clear_current_fixpoint();
                self.engine.tree.stick(bound);
                self.engine.tree.abandon();
            }
        }
    }
}

// What taking the next node from a level's open tree came to.
enum Taken {
    Node(Box<approach::Next>),
    Empty,
    Stopped(stop::Cause),
}
