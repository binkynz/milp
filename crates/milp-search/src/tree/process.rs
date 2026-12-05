//! Resumable per-node processing state machine.

pub(crate) mod choosing {
    //! Reliability branching.
    //!
    //! # References
    //!
    //! - Tobias Achterberg, Thorsten Koch, Alexander Martin (2005). Branching rules revisited. Operations Research Letters 33(1):42-54.

    use milp_core::control::{self, clock, job, work};
    use milp_core::invariant;
    use milp_core::lp::{self, pivots};
    use milp_core::space::{record, shared};

    use crate::branch::reliability;
    use crate::branch::{self, pseudocost, strong};
    use crate::tree::{self, closing, context, lowered, process, settings, settle, visit};

    // Choosing a node's branching once its optimum decided what it could: by pseudocosts alone, or
    // by strong branching across actions, and solving the node again when probing narrowed it.
    pub(crate) struct Choosing<'v, 'c, S, A> {
        lp: &'v mut lp::NodeLp,
        tree: &'v mut tree::Tree,
        shared: &'v mut S,
        pseudocosts: &'v mut pseudocost::Pseudocosts,
        context: context::Context<'c, A>,
        closing: Option<&'v mut closing::Closing>,
    }

    impl<'v, 'c, S, A> Choosing<'v, 'c, S, A>
    where
        S: shared::Shared<Witness = A::Witness>,
        A: lowered::Lowered,
    {
        pub(crate) fn new(
            lp: &'v mut lp::NodeLp,
            tree: &'v mut tree::Tree,
            shared: &'v mut S,
            pseudocosts: &'v mut pseudocost::Pseudocosts,
            context: context::Context<'c, A>,
            closing: Option<&'v mut closing::Closing>,
        ) -> Choosing<'v, 'c, S, A> {
            Choosing {
                lp,
                tree,
                shared,
                pseudocosts,
                context,
                closing,
            }
        }

        // What is left once the optimum decided what it could: probing from the next action while
        // rounds of it remain, else the choice by pseudocosts alone; with the work narrowing the
        // node's domain took.
        pub(crate) fn branch(
            self,
            decided: settle::Decided,
            rounds: settle::Rounds,
            stretch: record::Stretch,
        ) -> (Result<process::Advanced, invariant::Error>, work::Units) {
            let none = work::Units::new(0);
            let (node, domain, optimum, pending) = match decided {
                settle::Decided::Settled(visited) => {
                    return (Ok(process::Advanced::Settled(visited)), none);
                }
                // Rows no engine took leave the point refused, as the decision without them reads.
                settle::Decided::Rejected { decided, .. } => {
                    return self.branch(*decided, rounds, stretch);
                }
                settle::Decided::Open {
                    node,
                    domain,
                    optimum,
                    pending,
                } => (node, domain, *optimum, pending),
            };
            let settings = self.context.settings();

            let choice = match pending {
                settle::Pending::Chosen(choice) => choice,
                // Closed as a node with nothing below it, as one with no branching left is.
                settle::Pending::Exhausted => None,
                settle::Pending::Stuck => {
                    return (
                        Ok(process::Advanced::Settled(visit::Visited::Stuck(
                            node.bound(),
                        ))),
                        none,
                    );
                }
                settle::Pending::Scan(candidates) => {
                    let reliable = branch::Scan::<()>::candidates_reliability(
                        &candidates,
                        self.pseudocosts,
                        settings.branching.reliability,
                    );
                    let decision = settings.branching.decision(
                        self.tree.effort(),
                        node.depth(),
                        reliable,
                        self.context.grain().units(),
                        self.tree.spent(),
                    );
                    if rounds.probes()
                        && decision.lookahead > 0
                        && decision.max_probes > 0
                        && decision.probe_pivots > 0
                    {
                        let reliability = reliability::Reliability::from_decision(
                            self.pseudocosts,
                            settings,
                            decision,
                        );
                        let scan = reliability.scan(&candidates, optimum.vertex());
                        let probing =
                            process::Probing::new(optimum, scan, strong::Anchor::at(self.lp));
                        let process = process::Process {
                            node,
                            domain,
                            rounds,
                            phase: process::Phase::Probing(Box::new(probing)),
                            stretch,
                            separating: process::Separating::Done,
                        };
                        return (Ok(process::Advanced::Continuing(process)), none);
                    }
                    let chosen = reliability::Reliability::new(self.pseudocosts, settings)
                        .choose::<strong::Strong<'_>>(
                        &candidates,
                        optimum.vertex(),
                        optimum.objective(),
                        None,
                    );
                    match chosen {
                        Ok(choice) => choice,
                        Err(error) => return (Err(error), none),
                    }
                }
            };

            let applied = settle::Settle::new(self.lp, self.tree, self.shared, self.context)
                .apply(node, domain, &optimum, choice);
            match applied {
                Ok((applied, narrowed)) => (
                    Self::narrow(applied, rounds, stretch, self.lp, self.shared, settings),
                    narrowed,
                ),
                Err(error) => (Err(error), none),
            }
        }

        // Strong branching from the node's anchored optimum, a candidate at a time, until the
        // branching is settled or the probes spent the probe budget, which yields the slice; each
        // child's pivots are the thrift's at what the level's tree has spent so far.
        pub(crate) fn probe(
            self,
            process: process::Process,
        ) -> (Result<process::Advanced, invariant::Error>, work::Units) {
            let at = || invariant::Error::new(&"search::process::probe");
            let none = work::Units::new(0);
            let process::Phase::Probing(probing) = process.phase else {
                return (Err(at()), none);
            };
            let mut probing = *probing;
            let Some(objective) = self.lp.formulation().objective(self.tree.level()).cloned()
            else {
                return (Err(at()), none);
            };
            let cutoff = self
                .shared
                .value()
                .and_then(|value| objective.cutoff(value, self.tree.position()));
            let settings = self.context.settings();
            let budget = settings
                .branching
                .probe_budget
                .min(self.context.grain().units());

            let depth = process.node.depth();
            let prior_spent = probing.spent();
            let anchor = probing.anchor();
            let (optimum, scan) = probing.parts();
            let reliable =
                scan.reliability_fraction(self.pseudocosts, settings.branching.reliability);
            let decision = settings.branching.decision(
                self.tree.effort(),
                depth,
                reliable,
                self.context.grain().units(),
                self.tree.spent(),
            );
            let node_cap =
                (decision.node_probe_cap.get() < u64::MAX).then_some(decision.node_probe_cap);
            let mut strong = strong::Strong::new(
                self.lp,
                self.closing,
                strong::Spec {
                    objective: &objective,
                    cutoff,
                    pivots: pivots::Pivots::new(decision.probe_pivots).into(),
                    weights: self.context.weights(),
                    anchor,
                    depth,
                },
            );
            let mut reliability =
                reliability::Reliability::from_decision(self.pseudocosts, settings, decision);
            // Under a limit, the main view checks after each step with the probes' engine counts so
            // far, which the slice meters and counts after the action, read beside the job's reading:
            // a stop yields the node as the probe budget does, and the slice's check finds it.
            let job = self
                .shared
                .job()
                .filter(|job| job.limit() != work::Limit::Off && job.scope() == job::Scope::Main);
            let mut stopped = false;
            let scanned = loop {
                if strong.hot_hold() == strong::HotHold::Stale
                    || node_cap.is_some_and(|cap| prior_spent.add(strong.work()) >= cap)
                {
                    break reliability
                        .finish_estimated(scan, Some(&mut strong))
                        .map(branch::Scanned::Done);
                }
                match reliability.step(
                    scan,
                    optimum.vertex(),
                    optimum.objective(),
                    Some(&mut strong),
                ) {
                    Ok(branch::Scanned::Continuing)
                        if strong.hot_hold() == strong::HotHold::Stale
                            || node_cap
                                .is_some_and(|cap| prior_spent.add(strong.work()) >= cap) =>
                    {
                        break reliability
                            .finish_estimated(scan, Some(&mut strong))
                            .map(branch::Scanned::Done);
                    }
                    Ok(branch::Scanned::Continuing)
                        if strong.work() >= budget || self.context.net().fired() =>
                    {
                        break Ok(branch::Scanned::Continuing);
                    }
                    Ok(branch::Scanned::Continuing) => {
                        let Some(job) = job else {
                            continue;
                        };
                        let ahead = clock::TickClock::units_of_tally(
                            clock::Rates::default(),
                            &strong.spent().tally(),
                        );
                        if job.at_ahead(control::Point::NodeAction, ahead) != job::Verdict::Go {
                            stopped = true;
                            break Ok(branch::Scanned::Continuing);
                        }
                    }
                    done => break done,
                }
            };
            let pause = match strong.work() >= budget || stopped {
                true => process::Pause::Budget,
                false => process::Pause::Clock,
            };
            strong.apply_feedback(self.pseudocosts);
            strong.record_effort(self.tree.effort_mut());
            if let Ok(branch::Scanned::Done(Some(branch::Choice::Fix(ref changes)))) = scanned {
                for change in changes {
                    self.pseudocosts.record_inference(change.column(), 1.0);
                }
            }
            let work = strong.record(self.shared);
            probing.charge(work);
            self.tree.probed(work);

            let (advanced, narrowed) =
                match scanned {
                    Err(error) => (Err(error), none),
                    Ok(branch::Scanned::Continuing) => {
                        if pause == process::Pause::Budget {
                            self.shared.record().event(record::Event::Yielded);
                        }
                        let process = process::Process {
                            phase: process::Phase::Probing(Box::new(probing)),
                            ..process
                        };
                        (Ok(process::Advanced::Yielded(process)), none)
                    }
                    Ok(branch::Scanned::Done(choice)) => {
                        let optimum = probing.into_optimum();
                        let applied =
                            settle::Settle::new(self.lp, self.tree, self.shared, self.context)
                                .apply(process.node, process.domain, &optimum, choice);
                        match applied {
                            Ok((applied, narrowed)) => (
                                Self::narrow(
                                    applied,
                                    process.rounds,
                                    process.stretch,
                                    self.lp,
                                    self.shared,
                                    settings,
                                ),
                                narrowed,
                            ),
                            Err(error) => (Err(error), none),
                        }
                    }
                };

            (advanced, work.add(narrowed))
        }

        // A node narrowed by probing is solved again, with one round of probing fewer.
        fn narrow(
            applied: settle::Applied,
            rounds: settle::Rounds,
            stretch: record::Stretch,
            lp: &mut lp::NodeLp,
            shared: &S,
            settings: settings::Settings,
        ) -> Result<process::Advanced, invariant::Error> {
            match applied {
                settle::Applied::Settled(visited) => Ok(process::Advanced::Settled(visited)),
                settle::Applied::Narrowed { node, domain } => {
                    let done = process::Separating::Done;
                    let pass = process::Process::pass(&node, rounds.next(), done);
                    process::Process::solving(
                        node,
                        domain,
                        process::SolveSetup {
                            rounds: rounds.next(),
                            separating: done,
                            pass,
                        },
                        lp,
                        shared,
                        settings,
                        stretch,
                    )
                    .map(process::Advanced::Continuing)
                }
            }
        }
    }
}
pub(crate) mod deciding {
    //! Evaluate a node's unguarded optimum across lazy-row checks, cut-loop transitions, and branching dispatch, because node separation and settlement must resume cleanly between work slices.

    use milp_core::control::{tally, work};
    use milp_core::cut::node as cut_node;
    use milp_core::cut::settings::node;
    use milp_core::invariant;
    use milp_core::lp::vertex;
    use milp_core::model::row;
    use milp_core::space::{lazy, record, shared};
    use milp_simplex::bound as engine_bound;

    use crate::node::{bound, start};
    use crate::tree::process::{choosing, guarding};
    use crate::tree::{lowered, process, settle, visit};

    // What a node's optimum decides, once no row held out of the engine is broken at it.
    pub(crate) struct Deciding<'v, 'c, S, A> {
        step: process::Step<'v, 'c, S, A>,
    }

    impl<'v, 'c, S, A> Deciding<'v, 'c, S, A>
    where
        S: shared::Shared<Witness = A::Witness>,
        A: lowered::Lowered,
    {
        pub(crate) fn new(step: process::Step<'v, 'c, S, A>) -> Deciding<'v, 'c, S, A> {
            Deciding { step }
        }

        // What the node's optimum decides once no row held out of the engine is broken at it: its
        // cut loop when one is due, or what settles it, with the branching left chosen. A node left
        // with every integer column fixed is read against the rows held out once more before it
        // closes. A node whose own point the lazy families rejected enters their rows and solves
        // again; where none of them enters the engine, it goes on as at any refused point.
        pub(crate) fn decide(
            self,
            standing: process::Standing,
            reached: process::Reached,
        ) -> (Result<process::Advanced, invariant::Error>, work::Units) {
            let none = work::Units::new(0);
            let Some(objective) = self
                .step
                .lp
                .formulation()
                .objective(self.step.tree.level())
                .cloned()
            else {
                return (Err(invariant::Error::new(&"search::process::decide")), none);
            };
            let (bound, value, values, costs, safe) = reached.into_parts();
            if let Some(round) = self.cutting(&standing, bound, safe, &values) {
                let process = process::Process::at(
                    process::Standing {
                        separating: process::Separating::Done,
                        ..standing
                    },
                    process::Phase::Cutting(Box::new(round)),
                );
                return (Ok(process::Advanced::Continuing(process)), none);
            }
            let basis = self.step.lp.keep(self.step.tree.weights());
            // The basis kept holds an entry per row and per column, and the optimum's values are
            // copied into its vertex: the step's bookkeeping, counted by what it copied.
            let kept = (self.step.lp.formulation().rows().len() as u64)
                .saturating_add((values.len() as u64).saturating_mul(2));
            self.step.shared.count(tally::Tally::keeping(kept));
            let kept = self.step.context.weights().kept(kept);
            let process::Standing {
                node,
                domain,
                rounds,
                separating,
                stretch,
            } = standing;
            if let (settle::Pass::First, Some(origin)) = (rounds.pass(), node.origin()) {
                self.step.pseudocosts.learn(origin, value);
            }
            let optimum =
                settle::Optimum::new(bound, value, vertex::Vertex::new(values), costs, basis);
            let (decided, more) = settle::Settle::new(
                self.step.lp,
                self.step.tree,
                self.step.shared,
                self.step.context,
            )
            .with_pseudocosts(self.step.pseudocosts)
            .decide(node, optimum, domain, &objective, rounds);
            let more = more.add(kept);
            let (decided, rows) = match decided {
                Ok(settle::Decided::Rejected { decided, rows }) => (Ok(*decided), rows),
                decided => (decided, Vec::new()),
            };
            if rows.is_empty() {
                return self.then(decided, rounds, separating, stretch, more);
            }

            self.rejected(decided, rows, rounds, separating, stretch, more)
        }

        // A node whose point the lazy families rejected: their rows entered through the pool, and,
        // with any in the engine, the node, as its optimum left it, solved again from the basis the
        // engine holds, a solve that counts only its pivots, its cap widened as after a load; with
        // none, what the optimum decided stands, as at any refused point, so the search ends whether
        // or not the engine takes rows. A node with every integer column fixed closes on that only
        // where each rejecting family reads and owns integer columns alone, so its verdict is one for
        // the box's every point; else the point is not cut off and no close is proved, an invariant
        // error. The appends' work and the settling's are counted as settled.
        fn rejected(
            self,
            decided: Result<settle::Decided, invariant::Error>,
            rows: Vec<(lazy::Id, row::Row)>,
            rounds: settle::Rounds,
            separating: process::Separating,
            stretch: record::Stretch,
            more: work::Units,
        ) -> (Result<process::Advanced, invariant::Error>, work::Units) {
            let decided = match decided {
                Ok(decided) => decided,
                Err(error) => return (Err(error), more),
            };
            let before = self.step.lp.counters();
            let mut entered = 0_usize;
            let mut unreachable = false;
            let mut start = 0;
            while let Some((family, _)) = rows.get(start) {
                let end = rows
                    .iter()
                    .skip(start)
                    .position(|(other, _)| other != family)
                    .map_or(rows.len(), |length| start.saturating_add(length));
                let stated: Vec<row::Row> = rows
                    .iter()
                    .take(end)
                    .skip(start)
                    .map(|(_, row)| row.clone())
                    .collect();
                match self.step.pool.lazy(self.step.lp, *family, &stated) {
                    Ok(answer) => {
                        entered = entered.saturating_add(answer.entered());
                        unreachable |= answer.unreachable();
                    }
                    Err(error) => {
                        self.step.lp.forget();
                        return (Err(error), more);
                    }
                }
                start = end;
            }
            let more = more.add(
                self.step
                    .lp
                    .charge(self.step.context.weights(), before)
                    .work(),
            );
            // A row the engine refused because no point of the node's boxes meets it holds at every
            // point the problem accepts, so the node holds none: it is pruned.
            if unreachable {
                return self.then(
                    Ok(settle::Decided::Settled(visit::Visited::Pruned)),
                    rounds,
                    separating,
                    stretch,
                    more,
                );
            }
            let problem = self.step.lp.formulation().problem();
            let unproved = matches!(
                decided,
                settle::Decided::Open {
                    pending: settle::Pending::Exhausted | settle::Pending::Stuck,
                    ..
                }
            ) && entered == 0
                && rows
                    .iter()
                    .any(|(family, _)| !problem.family_integral(*family));
            if unproved {
                return (
                    Err(invariant::Error::new(&"search::process::rejected")),
                    more,
                );
            }

            match decided {
                settle::Decided::Open { node, domain, .. } if entered > 0 => {
                    let node = node.rebased(self.step.lp.keep(self.step.tree.weights()));
                    let solving = process::Process::solving(
                        node,
                        domain,
                        process::SolveSetup {
                            rounds,
                            separating,
                            pass: settle::Pass::Again,
                        },
                        self.step.lp,
                        self.step.shared,
                        self.step.context.settings(),
                        stretch,
                    );
                    let solving = solving.map(|process| process.widened(entered));
                    self.step.shared.count(tally::Tally::settled(more));
                    (solving.map(process::Advanced::Continuing), more)
                }
                decided => self.then(Ok(decided), rounds, separating, stretch, more),
            }
        }

        // What settles the node once its optimum decided: the exact read of its boxes against the
        // rows held out when it is exhausted and some are, else the branching left chosen; `more`, the
        // work deciding took, counted as settled.
        fn then(
            self,
            decided: Result<settle::Decided, invariant::Error>,
            rounds: settle::Rounds,
            separating: process::Separating,
            stretch: record::Stretch,
            more: work::Units,
        ) -> (Result<process::Advanced, invariant::Error>, work::Units) {
            let none = work::Units::new(0);
            let held = !self.step.lp.formulation().held().is_empty();
            let (advanced, read) = match decided {
                Ok(settle::Decided::Open {
                    node,
                    domain,
                    optimum,
                    pending: settle::Pending::Exhausted,
                }) if held => {
                    self.step.shared.count(tally::Tally::settled(more));
                    let (advanced, read) = guarding::Guarding::new(self.step).exhausted(
                        process::Standing {
                            node,
                            domain,
                            rounds,
                            separating,
                            stretch,
                        },
                        optimum,
                    );
                    return (advanced, more.add(read));
                }
                Ok(decided) => choosing::Choosing::new(
                    self.step.lp,
                    self.step.tree,
                    self.step.shared,
                    self.step.pseudocosts,
                    self.step.context,
                    self.step.closing,
                )
                .branch(decided, rounds, stretch),
                Err(error) => (Err(error), none),
            };
            self.step.shared.count(tally::Tally::settled(more));

            (advanced, more.add(read))
        }

        // The node's cut loop at its first optimum, when node separation is on, the root's loop
        // read the level's separators, the local store has room, the tree's node rounds have not
        // spent the node settings' work share of its node work, and the node's bound is the tree's
        // least: no open node lies below it.
        fn cutting(
            &self,
            standing: &process::Standing,
            bound: bound::Bound,
            safe: Option<engine_bound::Safe>,
            values: &[f64],
        ) -> Option<cut_node::NodeRound> {
            let settings = self.step.context.cuts().settings().node;
            if standing.separating != process::Separating::Due
                || settings.separation != node::Separation::On
                || self.step.tree.nodes_processed() < settings.min_nodes
                || settings
                    .max_depth
                    .is_some_and(|max| standing.node.depth() > max)
                || self.step.tree.local().full()
                || settings.work.is_some_and(|share| {
                    self.step
                        .tree
                        .spent()
                        .cuts_reach(share.numerator(), share.denominator())
                })
                || !self.step.tree.admits_node_cuts(
                    bound,
                    self.step.shared.value(),
                    self.step.context.settings().frontier.node_cut_gate,
                )
            {
                return None;
            }
            let separators = self.step.tree.separators()?;
            let known = bound.known()?;
            if self
                .step
                .tree
                .least()
                .is_some_and(|least| least.known().is_none_or(|least| least < known))
            {
                return None;
            }
            let scoped = match self.step.shared.value() {
                Some(_) => self.step.shared.at_cutoff(),
                None => self.step.lp.formulation().problem().validity(),
            };
            let cap = self
                .step
                .context
                .settings()
                .cap(start::Start::root(self.step.lp.formulation()));

            cut_node::NodeRound::new(cut_node::Start {
                lp: self.step.lp,
                separators,
                scoped,
                point: vertex::Vertex::new(values.to_vec()),
                bound: safe?,
                cap,
                settings,
                depth: standing.node.depth(),
            })
        }
    }
}
pub(crate) mod guarding {
    //! Guard node optima against held-out rows and drive per-phase LP solving, scanning, and node cut-loop transitions of a node process.

    use milp_core::control::{tally, work};
    use milp_core::cut::{node as cut_node, pool, round};
    use milp_core::invariant;
    use milp_core::lp::{self, vertex};
    use milp_core::model::{column, row};
    use milp_core::space::shared;

    use crate::branch;
    use crate::node::{self, fork};
    use crate::tree::holdout::scan;
    use crate::tree::process::{choosing, deciding};
    use crate::tree::settle::solving;
    use crate::tree::{self, closing, context, lowered, process, settle, visit};

    // A node's optimum read against the problem rows held out of the engine. The rows its point
    // breaks are loaded, as rows of the problem that hold everywhere, and the node is solved again
    // from where it stands; with none broken the optimum decides as it would with no row held. A
    // node about to close with every integer column fixed is read once more, exactly, over the
    // boxes it closes on, which its fixings may have narrowed since: it closes only when no point of
    // them breaks a held row, so the LP that closed it is the full one there.
    pub(crate) struct Guarding<'v, 'c, S, A> {
        step: process::Step<'v, 'c, S, A>,
    }

    impl<'v, 'c, S, A> Guarding<'v, 'c, S, A>
    where
        S: shared::Shared<Witness = A::Witness>,
        A: lowered::Lowered,
    {
        pub(crate) fn new(step: process::Step<'v, 'c, S, A>) -> Guarding<'v, 'c, S, A> {
            Guarding { step }
        }

        // One step of the scan, of about a grain: more to read, the rows found loaded and the node
        // to solve again, or, with none found, what the optimum decides.
        pub(crate) fn scan(
            self,
            standing: process::Standing,
            scanning: process::Scanning,
        ) -> (Result<process::Advanced, invariant::Error>, work::Units) {
            let weights = self.step.context.weights();
            let (scan, reached) = scanning.into_parts();
            let (scanned, touched) = scan.advance(
                self.step.lp.formulation(),
                weights,
                self.step.context.grain().units(),
            );
            let read = weights.touched(touched);
            self.step
                .shared
                .count(tally::Tally::scan(touched).add(tally::Tally::settled(read)));

            let (advanced, more) = match scanned {
                Err(scan) => {
                    let scanning = process::Scanning::new(scan, reached);
                    let process = process::Process::at(
                        standing,
                        process::Phase::Scanning(Box::new(scanning)),
                    );
                    return (Ok(process::Advanced::Continuing(process)), read);
                }
                Ok(rows) if rows.is_empty() => {
                    deciding::Deciding::new(self.step).decide(standing, reached)
                }
                // The optimum's LP is a relaxation of the node's with the rows in, so the bound
                // it proved is the node's whatever the solve after the load reaches.
                Ok(rows) => {
                    let standing = process::Standing {
                        node: standing.node.raised(reached.bound()),
                        ..standing
                    };
                    self.load(standing, &rows)
                }
            };

            (advanced, read.add(more))
        }

        // A node its optimum left with every integer column fixed and nothing to branch on: read
        // exactly over its boxes as they now stand, then closed, or solved again with the rows a
        // point of them breaks loaded.
        pub(crate) fn exhausted(
            self,
            standing: process::Standing,
            optimum: Box<settle::Optimum>,
        ) -> (Result<process::Advanced, invariant::Error>, work::Units) {
            let weights = self.step.context.weights();
            let mut scan = scan::Scan::at(
                optimum.vertex().clone(),
                &standing.domain,
                self.step.lp.formulation().map(),
            );
            let mut touched: u64 = 0;
            let rows = loop {
                let (scanned, read) = scan.advance(
                    self.step.lp.formulation(),
                    weights,
                    work::Units::new(u64::MAX),
                );
                touched = touched.saturating_add(read);
                match scanned {
                    Ok(rows) => break rows,
                    Err(next) => scan = next,
                }
            };
            let read = weights.touched(touched);
            self.step
                .shared
                .count(tally::Tally::scan(touched).add(tally::Tally::settled(read)));
            if !rows.is_empty() {
                let (advanced, more) = self.load(standing, &rows);
                return (advanced, read.add(more));
            }
            let process::Standing {
                node,
                domain,
                rounds,
                stretch,
                ..
            } = standing;
            let decided = settle::Decided::Open {
                node,
                domain,
                optimum,
                pending: settle::Pending::Exhausted,
            };
            let (advanced, narrowed) = choosing::Choosing::new(
                self.step.lp,
                self.step.tree,
                self.step.shared,
                self.step.pseudocosts,
                self.step.context,
                self.step.closing,
            )
            .branch(decided, rounds, stretch);

            (advanced, read.add(narrowed))
        }

        // The rows loaded in one batch, the tree's and the shadow's boxes following the engine's
        // rows, and the node solved again from the basis the engine holds, the new rows' logicals
        // basic in it: a solve that counts only its pivots. Its cap is the node's and two pivots
        // more for each row loaded, as a root's cap counts its rows: the warm mean the node's cap
        // comes from was taken over solves that loaded none.
        fn load(
            self,
            standing: process::Standing,
            rows: &[row::Id],
        ) -> (Result<process::Advanced, invariant::Error>, work::Units) {
            let process::Standing {
                node,
                domain,
                rounds,
                separating,
                stretch,
            } = standing;
            let before = self.step.lp.counters();
            let loaded = match self.step.lp.reload(rows) {
                Ok(loaded) => loaded,
                Err(error) => {
                    self.step.lp.forget();
                    return (Err(error), work::Units::new(0));
                }
            };
            tracing::debug!(
                target: "holdout",
                loaded = loaded.len(),
                depth = node.depth(),
                "loaded at a node"
            );
            self.step.tree.loaded(&loaded);
            if let Some(closing) = self.step.closing {
                closing.loaded(&loaded);
            }
            let spent = self.step.lp.charge(self.step.context.weights(), before);
            let node = node.rebased(self.step.lp.keep(self.step.tree.weights()));
            let solving = process::Process::solving(
                node,
                domain,
                process::SolveSetup {
                    rounds,
                    separating,
                    pass: settle::Pass::Again,
                },
                self.step.lp,
                self.step.shared,
                self.step.context.settings(),
                stretch,
            );

            let solving = solving.map(|process| process.widened(loaded.len()));

            (solving.map(process::Advanced::Continuing), spent.work())
        }
    }

    impl super::Process {
        pub(super) fn solve<S, A>(
            self,
            mut step: super::Step<'_, '_, S, A>,
        ) -> (Result<super::Advanced, invariant::Error>, work::Units)
        where
            S: shared::Shared<Witness = A::Witness>,
            A: lowered::Lowered,
        {
            let at = || invariant::Error::new(&"search::process::solve");
            let none = work::Units::new(0);
            let super::Phase::Solving(effort) = self.phase else {
                return (Err(at()), none);
            };
            let Some(objective) = step.lp.formulation().objective(step.tree.level()).cloned()
            else {
                return (Err(at()), none);
            };
            let cutoff = step
                .shared
                .value()
                .and_then(|value| objective.cutoff(value, step.tree.position()));
            let shallow_rc = self.node.depth() <= 4
                && step.context.settings().propagation.rc_propagate
                    == crate::tree::propagate::Switch::On;
            let reading = match (cutoff, self.node.place()) {
                (None, node::Place::Child) if !shallow_rc => settle::Reading::Point,
                (Some(_), _) | (None, node::Place::Root) | (None, node::Place::Child) => {
                    settle::Reading::Costs
                }
            };

            let (solved, effort, work) = solving::Solving::new(
                step.lp,
                step.shared,
                step.context.weights(),
                step.closing.as_deref_mut(),
            )
            .solve(solving::Request {
                objective: &objective,
                domain: &self.domain,
                cutoff,
                reading,
                effort,
                chunk: step.tree.chunk_mut(),
                grain: step.context.grain(),
            });
            step.tree.node_lp(work);
            let settled = |visited| Ok(super::Advanced::Settled(visited));
            let advanced = match solved {
                settle::Solved::Continuing => Ok(super::Advanced::Continuing(super::Process {
                    phase: super::Phase::Solving(effort),
                    ..self
                })),
                settle::Solved::Broken => {
                    if self.node.depth() > 0
                        && step.tree.open() > 0
                        && let Some(snapshot) = self.node.basis()
                    {
                        match step.lp.reset_on_fault(step.tree.root().mark(), snapshot) {
                            Ok(()) => settled(visit::Visited::Stuck(self.node.bound())),
                            Err(_) => Err(at()),
                        }
                    } else {
                        step.lp.forget();
                        Err(at())
                    }
                }
                settle::Solved::Infeasible | settle::Solved::Cutoff => {
                    if let Some(analyzer) = step
                        .closing
                        .as_deref_mut()
                        .and_then(closing::Closing::analyzer)
                    {
                        let learned_cols = analyzer.take_learned_columns();
                        if !learned_cols.is_empty() {
                            step.pseudocosts.step_conflict_decay();
                            for col in learned_cols {
                                step.pseudocosts.bump_conflict(col, 1.0);
                            }
                        }
                    }
                    step.lp.forget();
                    settled(visit::Visited::Pruned)
                }
                settle::Solved::Unfinished(bound) => {
                    let branch_bound = self.node.bound().max(bound);
                    let fallback_branch = (self.node.attempt() == node::Attempt::Retry
                        && self.node.depth() == 0
                        && step.tree.open() == 0)
                        .then(|| {
                            let map = step.lp.formulation().map();
                            let values: Vec<f64> = if let Some(root_pt) = step.tree.root().point() {
                                map.columns()
                                    .map(|(col, _)| {
                                        u32::try_from(col.slot())
                                            .ok()
                                            .and_then(|slot| root_pt.value(column::Id::new(slot)))
                                            .unwrap_or(0.0)
                                    })
                                    .collect()
                            } else if let Some(iter) = step.lp.engine().iterate() {
                                map.columns()
                                    .map(|(col, _)| iter.value(col.column()).unwrap_or(0.0))
                                    .collect()
                            } else {
                                self.domain
                                    .boxes()
                                    .iter()
                                    .map(|interval| {
                                        0.5 * (interval.lower() as f64 + interval.upper() as f64)
                                    })
                                    .collect()
                            };
                            let vertex = vertex::Vertex::new(values);
                            branch::Branching::new(step.lp.formulation())
                                .fallback(&vertex, &self.domain)
                        })
                        .flatten();
                    if let Some(candidate) = fallback_branch {
                        let basis = step.lp.keep(step.tree.weights());
                        step.lp.forget();
                        settled(visit::Visited::Branched(fork::Fork::new(
                            self.node,
                            candidate,
                            basis,
                            fork::Child::new(branch_bound, None),
                            fork::Child::new(branch_bound, None),
                        )))
                    } else {
                        step.lp.forget();
                        settled(match self.node.attempt() {
                            node::Attempt::First => visit::Visited::Retry(self.node.retried(bound)),
                            node::Attempt::Retry => visit::Visited::Stuck(branch_bound),
                        })
                    }
                }
                settle::Solved::Optimal {
                    bound,
                    objective: value,
                    values,
                    costs,
                    safe,
                } => {
                    let reached = super::Reached::new(bound, value, values, costs, safe);
                    let standing = self.into_standing();
                    let (advanced, more) = match step.lp.formulation().held().is_empty() {
                        true => deciding::Deciding::new(step).decide(standing, reached),
                        false => {
                            let scanning = super::Scanning::new(
                                scan::Scan::at(
                                    vertex::Vertex::new(reached.values().to_vec()),
                                    &standing.domain,
                                    step.lp.formulation().map(),
                                ),
                                reached,
                            );
                            Guarding::new(step).scan(standing, scanning)
                        }
                    };
                    return (advanced, work.add(more));
                }
            };

            (advanced, work)
        }

        // One step of reading the node's optimum against the rows held out of the engine.
        pub(super) fn scan<S, A>(
            self,
            step: super::Step<'_, '_, S, A>,
        ) -> (Result<super::Advanced, invariant::Error>, work::Units)
        where
            S: shared::Shared<Witness = A::Witness>,
            A: lowered::Lowered,
        {
            let standing = super::Standing {
                node: self.node,
                domain: self.domain,
                rounds: self.rounds,
                separating: self.separating,
                stretch: self.stretch,
            };
            let super::Phase::Scanning(scanning) = self.phase else {
                return (
                    Err(invariant::Error::new(&"search::process::scan")),
                    work::Units::new(0),
                );
            };

            Guarding::new(step).scan(standing, *scanning)
        }

        // One action of the node's cut loop and what it took; once it ends, its purge list held for
        // the next node's batch, and the node solved again from the loop's last basis.
        pub(super) fn cut<S, A>(
            self,
            lp: &mut lp::NodeLp,
            pool: &mut pool::CutPool,
            tree: &mut tree::Tree,
            shared: &mut S,
            context: context::Context<'_, A>,
        ) -> (Result<super::Advanced, invariant::Error>, round::Taken)
        where
            S: shared::Shared<Witness = A::Witness>,
            A: lowered::Lowered,
        {
            let at = || invariant::Error::new(&"search::process::cut");
            let none = round::Taken::seen(work::Units::new(0));
            let super::Phase::Cutting(mut round) = self.phase else {
                return (Err(at()), none);
            };
            let Some(objective) = lp.formulation().objective(tree.level()).cloned() else {
                return (Err(at()), none);
            };
            let (local, chunk) = tree.cutting();
            let (advanced, taken) = match round.advance(cut_node::Step {
                lp,
                pool,
                local,
                objective: &objective,
                chunk,
                shared,
                context: context.cuts(),
            }) {
                Ok(advanced) => advanced,
                Err(error) => {
                    lp.forget();
                    return (Err(error), none);
                }
            };
            // The node rounds' share of the tree's work, which the node settings' work share reads.
            tree.cut(taken.work());
            if let round::Advanced::Continuing = advanced {
                let process = super::Process {
                    phase: super::Phase::Cutting(round),
                    ..self
                };
                return (Ok(super::Advanced::Continuing(process)), taken);
            }

            tree.purged(round.take_held());
            #[cfg(feature = "testing")]
            milp_core::cut::record::Record::keep_at(
                &lp.formulation().shared(),
                shared.held(),
                round.boxes(),
            );
            let node = self.node.rebased(lp.keep(tree.weights())).looped();
            let pass = super::Process::pass(&node, self.rounds, super::Separating::Done);
            let solving = super::Process::solving(
                node,
                self.domain,
                super::SolveSetup {
                    rounds: self.rounds,
                    separating: super::Separating::Done,
                    pass,
                },
                lp,
                shared,
                context.settings(),
                self.stretch,
            );
            (solving.map(super::Advanced::Continuing), taken)
        }
    }
}

use milp_core::control::work;
use milp_core::cut::{node as cut_node, pool, round};
use milp_core::invariant;
use milp_core::lp::{self, domain};
use milp_core::space::{record, shared};
use milp_simplex::bound as engine_bound;
use milp_simplex::bound::deferred;

use crate::branch::{self, pseudocost, strong};
use crate::node::{self, bound, start};
use crate::tree::holdout::scan;
use crate::tree::{self, closing, context, fixing, lowered, settings, settle, visit};

/// A node being settled across work slices.
///
/// The tree holds the active `Process` outside its open-node queue while counting its
/// bound toward the tree's lower bound, stalling, and abandonment. Each call to
/// [`Process::advance`] executes one work-metered step: an LP chunk, a held-row scan
/// step, a node cut-loop step, or a reliability-branching probe batch.
#[derive(Debug)]
pub struct Process {
    node: node::Node,
    domain: domain::Domain,
    rounds: settle::Rounds,
    phase: Phase,
    stretch: record::Stretch,
    separating: Separating,
}

/// Borrowed handles for one [`Process::advance`] call.
pub struct Step<'v, 'c, S, A> {
    /// Node LP engine and trail.
    pub lp: &'v mut lp::NodeLp,
    /// Shared cut pool.
    pub pool: &'v mut pool::CutPool,
    /// Active level search tree.
    pub tree: &'v mut tree::Tree,
    /// Shared level state.
    pub shared: &'v mut S,
    /// Cross-level pseudocost table.
    pub pseudocosts: &'v mut pseudocost::Pseudocosts,
    /// Immutable solve context.
    pub context: context::Context<'c, A>,
    /// Optional conflict and shadow closing observer.
    pub closing: Option<&'v mut closing::Closing>,
}

/// Outcome of one [`Process::advance`] call.
#[derive(Debug)]
pub enum Advanced {
    /// More work remains on this node in the current slice.
    Continuing(Process),
    /// Probing yielded the current work slice with candidates remaining.
    Yielded(Process),
    /// The node reached a terminal visit outcome.
    Settled(visit::Visited),
}

/// Current phase of a [`Process`].
#[derive(Debug)]
pub enum Phase {
    /// Solving the node LP in chunks with accumulated effort.
    Solving(settle::Effort),
    /// Scanning the LP optimum against problem rows held out of the engine.
    Scanning(Box<Scanning>),
    /// Running the node's local cut loop at its first optimum.
    Cutting(Box<cut_node::NodeRound>),
    /// Reliability branching across fractional integer candidates.
    Probing(Box<Probing>),
}

/// Resumable reliability-branching state between work slices.
#[derive(Clone, Debug)]
pub struct Probing {
    optimum: settle::Optimum,
    scan: branch::Scan<deferred::Deferred>,
    anchor: strong::Anchor,
    spent: work::Units,
}

/// Resumable held-row scan state paired with the reached LP optimum.
#[derive(Debug)]
pub struct Scanning {
    scan: scan::Scan,
    reached: Reached,
}

/// Why a node's probing paused with candidates still remaining.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Pause {
    Budget,
    Clock,
}

/// Whether a node in process may still run its local cut loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Separating {
    Due,
    Done,
}

/// Node LP optimum produced by the final chunk before decision logic runs.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Reached {
    bound: bound::Bound,
    objective: f64,
    values: Vec<f64>,
    costs: Option<fixing::ReducedCost>,
    safe: Option<engine_bound::Safe>,
}

/// Node state carried between phase transitions.
#[derive(Debug)]
pub(crate) struct Standing {
    pub(crate) node: node::Node,
    pub(crate) domain: domain::Domain,
    pub(crate) rounds: settle::Rounds,
    pub(crate) separating: Separating,
    pub(crate) stretch: record::Stretch,
}

/// Phase-transition metadata used when initializing a node LP solve.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SolveSetup {
    pub(crate) rounds: settle::Rounds,
    pub(crate) separating: Separating,
    pub(crate) pass: settle::Pass,
}

impl Process {
    /// Initializes processing for `node` with its narrowed `domain`, loading its warm start
    /// into `lp` and sizing its initial pivot cap.
    ///
    /// Fails with [`invariant::Error`] if `lp` rejects the node's warm basis.
    pub fn new(
        node: node::Node,
        domain: domain::Domain,
        lp: &mut lp::NodeLp,
        shared: &impl shared::Shared,
        settings: settings::Settings,
        stretch: record::Stretch,
    ) -> Result<Process, invariant::Error> {
        // A node retried after its loop runs no other, and its solve counts only pivots.
        let separating = match node.has_looped() {
            node::Looped::No => Separating::Due,
            node::Looped::Yes => Separating::Done,
        };
        let rounds = settle::Rounds::first();
        let pass = Process::pass(&node, rounds, separating);
        Process::solving(
            node,
            domain,
            SolveSetup {
                rounds,
                separating,
                pass,
            },
            lp,
            shared,
            settings,
            stretch,
        )
    }

    /// Returns the node currently being processed.
    pub fn node(&self) -> &node::Node {
        &self.node
    }

    pub(crate) fn into_node(self) -> node::Node {
        self.node
    }

    /// Returns the tracing span stretch attached to this node.
    pub fn stretch(&self) -> &record::Stretch {
        &self.stretch
    }

    /// Returns this process with its span stretch updated after an action.
    pub fn stretched(self, stretch: record::Stretch) -> Process {
        Process { stretch, ..self }
    }

    /// Returns the current phase of this node process.
    #[cfg(feature = "testing")]
    #[cfg_attr(docsrs, doc(cfg(feature = "testing")))]
    pub fn phase(&self) -> &Phase {
        &self.phase
    }

    /// Advances this node by one work-metered action and returns the outcome and work spent.
    pub fn advance<S, A>(
        self,
        step: Step<'_, '_, S, A>,
    ) -> (Result<Advanced, invariant::Error>, round::Taken)
    where
        S: shared::Shared<Witness = A::Witness>,
        A: lowered::Lowered,
    {
        let (advanced, work) = match self.phase {
            Phase::Solving(_) => self.solve(step),
            Phase::Scanning(_) => self.scan(step),
            Phase::Cutting(_) => {
                return self.cut(step.lp, step.pool, step.tree, step.shared, step.context);
            }
            Phase::Probing(_) => choosing::Choosing::new(
                step.lp,
                step.tree,
                step.shared,
                step.pseudocosts,
                step.context,
                step.closing,
            )
            .probe(self),
        };

        (advanced, round::Taken::seen(work))
    }

    // The node between two phases, the one it stood at left behind.
    pub(crate) fn into_standing(self) -> Standing {
        Standing {
            node: self.node,
            domain: self.domain,
            rounds: self.rounds,
            separating: self.separating,
            stretch: self.stretch,
        }
    }

    // The node at a phase.
    pub(crate) fn at(standing: Standing, phase: Phase) -> Process {
        Process {
            node: standing.node,
            domain: standing.domain,
            rounds: standing.rounds,
            phase,
            stretch: standing.stretch,
            separating: standing.separating,
        }
    }

    // The node about to solve again after `rows` rows were loaded into its LP, with two pivots
    // more for each under its cap.
    pub(crate) fn widened(self, rows: usize) -> Process {
        let phase = match self.phase {
            Phase::Solving(effort) => Phase::Solving(effort.widened(rows)),
            phase @ (Phase::Scanning(_) | Phase::Cutting(_) | Phase::Probing(_)) => phase,
        };

        Process { phase, ..self }
    }

    // Which solve of the node the next is: a retry after the node's loop counts only its
    // pivots, and otherwise the rounds of probing left say.
    pub(crate) fn pass(
        node: &node::Node,
        rounds: settle::Rounds,
        separating: Separating,
    ) -> settle::Pass {
        match (separating, node.warmed()) {
            (Separating::Done, true) => settle::Pass::Again,
            _ => rounds.pass(),
        }
    }

    // A node ready for its LP: its parent's basis loaded unless the engine holds it, a level's
    // root from whatever the engine holds, and its pivot cap from the warm mean so far, twice
    // that on a retry. `pass` says whether the solve counts the node or only its pivots.
    fn solving(
        node: node::Node,
        domain: domain::Domain,
        setup: SolveSetup,
        lp: &mut lp::NodeLp,
        shared: &impl shared::Shared,
        settings: settings::Settings,
        stretch: record::Stretch,
    ) -> Result<Process, invariant::Error> {
        let warmth = match node.warmed() {
            true => record::Warmth::Warm,
            false => record::Warmth::Root,
        };
        if lp.load(node.basis()).is_err() {
            lp.forget();
            return Err(invariant::Error::new(&"search::process::solving"));
        }
        let start = start::Start::new(warmth, *shared.counters(), lp.formulation());
        let cap = match node.attempt() {
            node::Attempt::First => settings.cap(start),
            node::Attempt::Retry => settings.cap(start).doubled(),
        };

        let depth = node.depth();

        Ok(Process {
            node,
            domain,
            rounds: setup.rounds,
            phase: Phase::Solving(settle::Effort::new(warmth, setup.pass, cap, depth)),
            stretch,
            separating: setup.separating,
        })
    }
}

impl Probing {
    pub(crate) fn new(
        optimum: settle::Optimum,
        scan: branch::Scan<deferred::Deferred>,
        anchor: strong::Anchor,
    ) -> Probing {
        Probing {
            optimum,
            scan,
            anchor,
            spent: work::Units::new(0),
        }
    }

    pub(crate) fn spent(&self) -> work::Units {
        self.spent
    }

    pub(crate) fn charge(&mut self, units: work::Units) {
        self.spent = self.spent.add(units);
    }

    pub(crate) fn anchor(&self) -> strong::Anchor {
        self.anchor
    }

    // The optimum probing reads, and the scan it moves along.
    pub(crate) fn parts(&mut self) -> (&settle::Optimum, &mut branch::Scan<deferred::Deferred>) {
        (&self.optimum, &mut self.scan)
    }

    pub(crate) fn into_optimum(self) -> settle::Optimum {
        self.optimum
    }
}

impl Scanning {
    pub(crate) fn new(scan: scan::Scan, reached: Reached) -> Scanning {
        Scanning { scan, reached }
    }

    pub(crate) fn into_parts(self) -> (scan::Scan, Reached) {
        (self.scan, self.reached)
    }
}

impl Reached {
    pub(crate) fn new(
        bound: bound::Bound,
        objective: f64,
        values: Vec<f64>,
        costs: Option<fixing::ReducedCost>,
        safe: Option<engine_bound::Safe>,
    ) -> Reached {
        Reached {
            bound,
            objective,
            values,
            costs,
            safe,
        }
    }

    pub(crate) fn bound(&self) -> bound::Bound {
        self.bound
    }

    pub(crate) fn values(&self) -> &[f64] {
        &self.values
    }

    pub(crate) fn into_parts(
        self,
    ) -> (
        bound::Bound,
        f64,
        Vec<f64>,
        Option<fixing::ReducedCost>,
        Option<engine_bound::Safe>,
    ) {
        (
            self.bound,
            self.objective,
            self.values,
            self.costs,
            self.safe,
        )
    }
}
