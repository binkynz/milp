//! Node optimum settlement, reduced-cost fixing dispatch, and chunked LP solve outcomes.

pub mod solving {
    //! Work-chunked node LP solver with proof recording and root bound fallback.

    use milp_core::certificate;
    use milp_core::control::{self, job, tally, work};
    use milp_core::lp::{self, accounting, chunk, domain, objective, stating};
    use milp_core::space::{record, shared};
    use milp_simplex::{outcome, solve};

    use crate::conflict;
    use crate::node::bound;
    use crate::tree::{closing, fixing, settle};

    /// Parameters for executing one work-targeted chunk of a node's LP solve.
    pub struct Request<'a> {
        /// Active level objective.
        pub objective: &'a objective::Objective,
        /// Active node variable domain.
        pub domain: &'a domain::Domain,
        /// Optional incumbent cutoff in engine objective units.
        pub cutoff: Option<i64>,
        /// Whether optimal solves extract only primal values or also reduced costs.
        pub reading: settle::Reading,
        /// Accumulated pivot effort and cap for this node solve.
        pub effort: settle::Effort,
        /// Adaptive work-per-pivot chunk estimator updated in place.
        pub chunk: &'a mut chunk::Chunk,
        /// Work grain sizing this chunk.
        pub grain: work::Grain,
    }

    /// Executes one chunk of a node's LP solve, recording proofs and node/resolve events on exit.
    pub struct Solving<'s, S> {
        lp: &'s mut lp::NodeLp,
        shared: &'s mut S,
        weights: work::Weights,
        closing: Option<&'s mut closing::Closing>,
    }

    impl<'s, S: shared::Shared> Solving<'s, S> {
        /// Creates a chunked LP solver over `lp`, `shared`, work `weights`, and optional `closing`
        /// observer.
        pub fn new(
            lp: &'s mut lp::NodeLp,
            shared: &'s mut S,
            weights: work::Weights,
            closing: Option<&'s mut closing::Closing>,
        ) -> Solving<'s, S> {
            Solving {
                lp,
                shared,
                weights,
                closing,
            }
        }

        /// Runs one work-sized simplex chunk according to `request`, returning `(outcome, effort,
        /// work)`.
        pub fn solve(self, request: Request<'_>) -> (settle::Solved, settle::Effort, work::Units) {
            let Request {
                objective,
                domain,
                cutoff,
                reading,
                effort,
                chunk,
                grain,
            } = request;
            let pace = job::Pace::new(self.shared.job(), control::Point::NodeAction, grain);
            let (pivots, sizing) = chunk.pivots(grain.units(), effort.left(), chunk.held(&pace));
            let before = self.lp.counters();

            // A caller that writes a proof takes the reading behind each node LP's end; with no sink
            // nothing is read.
            let stating = self.shared.record().sink().is_some();
            let mut stated: Option<stating::Stating> = None;
            let (formulation, engine) = self.lp.parts();
            let outcome = engine.solve(solve::Request {
                budget: solve::Budget { pivots },
                cutoff,
                bound: solve::Bound::Asked,
            });
            let stopped = matches!(
                &outcome,
                Ok(outcome::Outcome::Unsolved(outcome::Unsolved {
                    cause: outcome::Cause::Budget,
                    ..
                }))
            );
            let mut closed = None;
            let mut analysed = 0_u64;
            // The counters where the root request began, if it ran: its work is charged with the
            // chunk's, while the node's pivot effort, the chunk's pacing, its settled piece and its
            // refactor event read the chunk's alone.
            let mut rooted = None;
            let solved = match outcome {
                Err(_) => settle::Solved::Broken,
                Ok(outcome::Outcome::Infeasible(farkas)) => {
                    if stating {
                        stated = Some(stating::Stating::new(
                            certificate::Kind::Infeasible,
                            farkas.margin(),
                            farkas.binding(),
                            stating::Stating::dyadic(farkas.multipliers()),
                        ));
                    }
                    closed = Some((record::Site::NodeInfeasible, Some(farkas)));
                    settle::Solved::Infeasible
                }
                Ok(outcome::Outcome::Cutoff(safe)) => {
                    if stating {
                        stated = Solving::<S>::listed(engine, &safe);
                    }
                    closed = Some((record::Site::NodeCutoff, None));
                    settle::Solved::Cutoff
                }
                // Only the chunk that ends the node's solve hands on its bound, so only it asks for
                // one, while the engine stands where the chunk stopped. Asking adds no pivots, so the
                // chunk's pivots decide whether it ends before the bound is read.
                Ok(outcome::Outcome::Unsolved(_)) => {
                    let taken = engine
                        .counters()
                        .pivots
                        .saturating_sub(before.counters().pivots);
                    if stopped && effort.chunked(taken).left() > 0 {
                        settle::Solved::Continuing
                    } else {
                        let read = engine.bound();
                        let own = matches!(read, Ok(Some(_)));
                        match read.and_then(|safe| {
                            Solving::<S>::rooted(engine, safe, effort, &mut rooted)
                        }) {
                            Ok(safe) => {
                                if stating && let Some(safe) = &safe {
                                    stated = match own {
                                        true => Solving::<S>::listed(engine, safe),
                                        false => Solving::<S>::shifted(engine, safe),
                                    };
                                }
                                settle::Solved::Unfinished(bound::Bound::of(
                                    safe.and_then(|safe| objective.bound(&safe)),
                                ))
                            }
                            Err(_) => settle::Solved::Broken,
                        }
                    }
                }
                Ok(outcome::Outcome::Optimal(view)) => match view.safe() {
                    Ok(Some(safe)) => {
                        // A wide-pass list is read only where no exact list stands.
                        if stating {
                            let listed = match view.safe_correction() {
                                Ok(Some((_, correction))) => {
                                    Some(stating::Stating::exact(correction))
                                }
                                Ok(None) => match view.safe_wide_correction() {
                                    Ok(Some((_, listing))) => {
                                        Some(stating::Stating::wide(&listing))
                                    }
                                    Ok(None) => match view.safe_multipliers() {
                                        Ok(listed) => listed
                                            .map(|(_, listed)| stating::Stating::dyadic(listed)),
                                        Err(_) => None,
                                    },
                                    Err(_) => None,
                                },
                                Err(_) => None,
                            };
                            stated = listed.map(|listed| {
                                stating::Stating::new(
                                    certificate::Kind::Bound,
                                    safe.value(),
                                    safe.binding(),
                                    listed,
                                )
                            });
                        }
                        let costs = match reading {
                            settle::Reading::Point => Ok(None),
                            settle::Reading::Costs => {
                                fixing::ReducedCost::read(&view, &safe, formulation, domain)
                                    .map(Some)
                            }
                        };
                        match costs {
                            Ok(costs) => settle::Solved::Optimal {
                                bound: bound::Bound::of(objective.bound(&safe)),
                                objective: view.objective(),
                                values: view.values().map(|(_, value)| value).collect(),
                                costs,
                                safe: Some(safe),
                            },
                            Err(_) => settle::Solved::Broken,
                        }
                    }
                    Ok(None) => {
                        let value = view.objective();
                        let values = view.values().map(|(_, value)| value).collect();
                        match Solving::<S>::rooted(engine, None, effort, &mut rooted) {
                            Ok(safe) => {
                                if stating && let Some(safe) = &safe {
                                    stated = Solving::<S>::shifted(engine, safe);
                                }
                                settle::Solved::Optimal {
                                    bound: bound::Bound::of(
                                        safe.and_then(|safe| objective.bound(&safe)),
                                    ),
                                    objective: value,
                                    values,
                                    costs: None,
                                    safe: None,
                                }
                            }
                            Err(_) => settle::Solved::Broken,
                        }
                    }
                    Err(_) => settle::Solved::Broken,
                },
            };

            if let Some(reading) = stated.and_then(|stated| stated.reading(self.lp, objective))
                && let Some(sink) = self.shared.record().sink()
            {
                sink.read(reading);
            }
            if let Some((site, farkas)) = closed {
                let depth = effort.depth();
                self.shared
                    .record()
                    .event(record::Event::Pruned(record::Prune { site, depth }));
                if let Some(closing) = self.closing {
                    let proof = match farkas {
                        Some(farkas) => Some((farkas.binding(), farkas.multipliers().to_vec())),
                        None => self
                            .lp
                            .engine()
                            .multipliers()
                            .map(|(binding, listed)| (binding, listed.to_vec())),
                    };
                    let against = match site {
                        record::Site::NodeCutoff => cutoff.map(|cutoff| (objective.id(), cutoff)),
                        _ => None,
                    };
                    closing.proved(self.lp, site, depth, proof, against);
                    analysed = closing
                        .analyzer()
                        .map_or(0, conflict::Analyzer::take_analysed);
                    self.shared.count(tally::Tally::conflict(analysed, 0));
                }
            }

            let spent = self.lp.charge(self.weights, before);
            let own = match rooted {
                Some(began) => accounting::Spent::between(
                    before.counters(),
                    began,
                    self.weights,
                    u64::from(self.lp.engine().model().rows()),
                ),
                None => spent,
            };
            if own.refactors() > 0 {
                self.shared.record().event(record::Event::Refactored {
                    count: own.refactors(),
                });
            }
            chunk.learn(&own, &pace);
            if let Some(piece) = sizing.piece(&own) {
                self.shared.count(tally::Tally::settled(piece));
            }
            let effort = effort.chunked(own.pivots());
            let solved = match solved {
                settle::Solved::Continuing => {
                    self.lp.forget();
                    settle::Solved::Continuing
                }
                solved => {
                    effort.record(self.shared);
                    solved
                }
            };

            (
                solved,
                effort,
                spent.work().add(self.weights.propagation(analysed)),
            )
        }

        // The list behind the engine's last bound or cutoff check: an exact correction, else a
        // wide-pass list, else the rounded multipliers; none where the engine holds none.
        fn listed(
            engine: &milp_simplex::engine::Engine,
            safe: &milp_simplex::bound::Safe,
        ) -> Option<stating::Stating> {
            let listed = match engine.correction() {
                Some((_, correction)) => Some(stating::Stating::exact(correction)),
                None => match engine.wide_correction() {
                    Some((_, listing)) => Some(stating::Stating::wide(&listing)),
                    None => engine
                        .multipliers()
                        .map(|(_, listed)| stating::Stating::dyadic(listed)),
                },
            };

            listed.map(|listed| {
                stating::Stating::new(
                    certificate::Kind::Bound,
                    safe.value(),
                    safe.binding(),
                    listed,
                )
            })
        }

        // The list behind the root request's shifted bound, exact.
        fn shifted(
            engine: &milp_simplex::engine::Engine,
            safe: &milp_simplex::bound::Safe,
        ) -> Option<stating::Stating> {
            engine.root_multipliers().map(|(_, correction)| {
                stating::Stating::new(
                    certificate::Kind::Bound,
                    safe.value(),
                    safe.binding(),
                    stating::Stating::exact(&correction),
                )
            })
        }

        // The root's own reading, or where the root's reading came back with no bound, the engine's
        // root request for it within the root solve's own pivot cap.
        fn rooted(
            engine: &mut milp_simplex::engine::Engine,
            safe: Option<milp_simplex::bound::Safe>,
            effort: settle::Effort,
            rooted: &mut Option<milp_simplex::counter::Counters>,
        ) -> Result<Option<milp_simplex::bound::Safe>, solve::Error> {
            if safe.is_some() || effort.depth() > 0 {
                return Ok(safe);
            }
            let began = engine.counters();
            let cap = u32::try_from(effort.cap()).unwrap_or(u32::MAX);
            let shifted = engine.root_bound(solve::Pivots::new(cap));
            if engine.counters() != began {
                *rooted = Some(began);
            }
            shifted
        }
    }
}

mod closing {
    //! Node closing rules (domination, reduced-cost fixing, tie verdict, branching candidate selection, and neighbourhood lending) separated from the top-level settle entrypoints.

    use milp_core::control::{tally, work};
    use milp_core::invariant;
    use milp_core::lp::{self, change, column, domain, emptying, objective, propagation, trail};
    use milp_core::model::{row, value};
    use milp_core::space::{self, lazy, point, record, shared};

    use crate::branch;
    use crate::node::{self, bound};
    use crate::tree::settings::tree as tree_setting;
    use crate::tree::{self, diving as heuristic, fixing, lowered, propagate, settle, tie, visit};

    impl<'v, 'c, S, A> super::Settle<'v, 'c, S, A>
    where
        S: shared::Shared<Witness = A::Witness>,
        A: lowered::Lowered,
    {
        // What the node's optimum decides once its point was submitted: pruned on the bound, the
        // fixings or the tie order, or open with what branching still has to settle; with the rows
        // the lazy families stated at the node's own point and the work they priced.
        pub(super) fn settle(
            &mut self,
            node: node::Node,
            (mut optimum, domain): (settle::Optimum, domain::Domain),
            objective: &objective::Objective,
            (rounds, cutoff): (settle::Rounds, Option<i64>),
            (rows, attempt_cert): (Vec<(lazy::Id, row::Row)>, settle::Certification),
        ) -> (
            Result<settle::Decided, invariant::Error>,
            Vec<(lazy::Id, row::Row)>,
            work::Units,
        ) {
            let settled = |visited| Ok(settle::Decided::Settled(visited));
            let none = work::Units::new(0);
            // A refused point prunes nothing on its own account: the tests below read the incumbent
            // in force, and the node splits as at any integral point. A point the lazy families
            // rejected leaves the node to solve again with their rows, which the caller enters.
            let depth = node.depth();
            let dominated = self.tree.dominated(node.bound(), self.shared.value());
            self.lend(&node, &optimum, objective.grid(), rounds.pass(), dominated);
            if dominated {
                self.closed(record::Site::Dominated, depth);
                return (settled(visit::Visited::Pruned), rows, none);
            }

            let (fixed, charged) = self.fix(node, domain, optimum.take_costs(), objective);
            let (node, domain) = match fixed {
                Ok(Some(narrowed)) => narrowed,
                Ok(None) => {
                    self.closed(record::Site::BoxEmpty, depth);
                    return (settled(visit::Visited::Pruned), rows, charged);
                }
                Err(error) => return (Err(error), rows, charged),
            };
            let tied = match self.tied(node.bound(), &domain) {
                Some(tie::Verdict::Prune) => {
                    self.closed(record::Site::Tie, depth);
                    return (settled(visit::Visited::Pruned), rows, charged);
                }
                Some(tie::Verdict::Open(candidate)) => candidate,
                None => None,
            };

            let pending = self.pending(tied, &optimum, &domain);
            // An integral vertex was submitted above; one off a fixed column was not, and the node
            // may close only on the domain's verdict on its box's one assignment.
            let integral = optimum.vertex().integral(self.lp.formulation().map());
            let mut cert = attempt_cert;
            let (rows, more) = match pending == settle::Pending::Exhausted && !integral {
                true => {
                    let (exhausted, exh_cert, more) =
                        heuristic::Dive::new(self.lp, self.shared, cutoff, self.context)
                            .exhausted_certified(optimum.vertex(), &domain);
                    cert = exh_cert;
                    match exhausted {
                        Ok(exhausted) => (
                            rows.into_iter().chain(exhausted).collect(),
                            more.add(charged),
                        ),
                        Err(error) => return (Err(error), Vec::new(), more.add(charged)),
                    }
                }
                false => (rows, charged),
            };
            let pending = match (pending, rows.is_empty(), cert) {
                (settle::Pending::Exhausted, true, settle::Certification::Unproved) => {
                    settle::Pending::Stuck
                }
                (other, _, _) => other,
            };

            let open = settle::Decided::Open {
                node,
                domain,
                optimum: Box::new(optimum),
                pending,
            };
            (Ok(open), rows, more)
        }

        // The node narrowed to the bounds probing fixed, unless they leave no point, with the work
        // narrowing its domain took.
        pub(super) fn narrowed(
            &mut self,
            node: node::Node,
            domain: domain::Domain,
            changes: Vec<change::Change>,
        ) -> Result<(settle::Applied, work::Units), invariant::Error> {
            let depth = node.depth();

            match self.lp.tighten(&changes, trail::Reason::Branch, depth)? {
                lp::Arrival::Empty => {
                    self.closed(record::Site::BoxEmpty, depth);
                    Ok((
                        settle::Applied::Settled(visit::Visited::Pruned),
                        work::Units::new(0),
                    ))
                }
                lp::Arrival::Ready => {
                    let (domain, narrowed) = self.narrowing(domain, &changes);
                    Ok((
                        settle::Applied::Narrowed {
                            node: node.narrowed(&changes, trail::Reason::Branch),
                            domain,
                        },
                        narrowed,
                    ))
                }
            }
        }

        pub(super) fn closed(&mut self, site: record::Site, depth: u32) {
            self.shared
                .record()
                .event(record::Event::Pruned(record::Prune { site, depth }));
        }

        pub(super) fn cutoff(&self, objective: &objective::Objective) -> Option<i64> {
            self.shared
                .value()
                .and_then(|value| objective.cutoff(value, self.tree.position()))
        }

        // The domain narrowed by the changes, with what that cost, the boxes and changes it read
        // counted; no change leaves the domain as it is, reading and costing nothing.
        fn narrowing(
            &mut self,
            domain: domain::Domain,
            changes: &[change::Change],
        ) -> (domain::Domain, work::Units) {
            if changes.is_empty() {
                return (domain, work::Units::new(0));
            }
            let entries = domain.entries(changes);
            self.shared.count(tally::Tally::narrowing(entries));

            (
                domain.with(changes),
                self.context.weights().narrowed(entries),
            )
        }

        fn pending(
            &self,
            tied: Option<branch::Candidate>,
            optimum: &settle::Optimum,
            domain: &domain::Domain,
        ) -> settle::Pending {
            let branch = |candidate| branch::Choice::Branch {
                candidate,
                down: bound::Bound::Unknown,
                up: bound::Bound::Unknown,
            };
            let branching = branch::Branching::new(self.lp.formulation());
            let fallback = || match branching.fallback(optimum.vertex(), domain) {
                Some(candidate) => settle::Pending::Chosen(Some(branch(candidate))),
                None => settle::Pending::Exhausted,
            };
            if let Some(candidate) = tied {
                return settle::Pending::Chosen(Some(branch(candidate)));
            }

            if !optimum.vertex().integral(self.lp.formulation().map()) {
                let fractional = branching.fractional(optimum.vertex(), domain);
                return match fractional.is_empty() {
                    false => settle::Pending::Scan(fractional),
                    true => fallback(),
                };
            }

            match branching.integral(optimum.vertex(), domain) {
                Some(candidate) => settle::Pending::Chosen(Some(branch(candidate))),
                None => fallback(),
            }
        }

        fn fix(
            &mut self,
            node: node::Node,
            domain: domain::Domain,
            costs: Option<fixing::ReducedCost>,
            objective: &objective::Objective,
        ) -> (
            Result<Option<(node::Node, domain::Domain)>, invariant::Error>,
            work::Units,
        ) {
            let Some(mut costs) = costs else {
                return (Ok(Some((node, domain))), work::Units::new(0));
            };
            let admitted = self
                .context
                .settings()
                .propagation
                .cutoff
                .admits(self.lp.formulation(), objective.level());
            let (changes, walked) = match self.cutoff(objective) {
                Some(cutoff) if admitted => {
                    let walked = costs.walked(cutoff);
                    self.shared.count(tally::Tally::fixing(walked));
                    (costs.fixings(cutoff), self.context.weights().fixed(walked))
                }
                Some(_) | None => (Vec::new(), work::Units::new(0)),
            };

            match node.place() {
                node::Place::Root => {
                    let validity = self.shared.at_cutoff();
                    for change in &changes {
                        if let Some(change) =
                            space::Space::outward(self.context.domain(), change.problem())
                        {
                            self.shared.fix(change, validity);
                        }
                    }
                    self.tree.keep(costs);
                }
                node::Place::Child => self.shared.record().event(record::Event::Fixed {
                    count: changes.len() as u64,
                }),
            }

            let reason = trail::Reason::ReducedCost(self.shared.level().id());
            let arrival = match self.lp.tighten(&changes, reason, node.depth()) {
                Ok(arrival) => arrival,
                Err(error) => return (Err(error), walked),
            };

            match arrival {
                lp::Arrival::Empty => {
                    if self.shared.record().sink().is_some() {
                        let depth = node.depth();
                        let emptied = emptying::Emptying::new(self.lp)
                            .crossed(changes.iter().map(|change| (*change, reason, depth)));
                        let ids: Vec<milp_core::space::node::NodeId> =
                            node.lineage().ids().collect();
                        let own = match node.place() {
                            node::Place::Root => None,
                            node::Place::Child => node
                                .own()
                                .next()
                                .map(|decision| decision.change().problem()),
                        };
                        if let Some(sink) = self.shared.record().sink() {
                            sink.closed(&ids, own, record::Site::BoxEmpty, emptied);
                        }
                    }
                    (Ok(None), walked)
                }
                lp::Arrival::Ready => {
                    let (domain, narrowed) = self.narrowing(domain, &changes);
                    let node = node.narrowed(&changes, reason);
                    let mut total = walked.add(narrowed);
                    if changes.is_empty()
                        || self.context.settings().propagation.rc_propagate != propagate::Switch::On
                        || self.shared.record().sink().is_some()
                    {
                        return (Ok(Some((node, domain))), total);
                    }
                    let mut seed: Vec<column::Id> =
                        changes.iter().map(change::Change::column).collect();
                    if seed.len() > 1 {
                        seed.sort_unstable_by_key(|col| col.slot());
                        seed.dedup();
                    }
                    let level = self.shared.level().id();
                    let weights = self.context.weights();
                    let steering = self.lp.trail().steering();
                    let propagated = {
                        let (formulation, engine) = self.lp.parts();
                        propagation::Propagator::new(
                            formulation,
                            level,
                            weights,
                            self.context.grain(),
                        )
                        .run_sided_changed(
                            engine,
                            &domain,
                            &steering,
                            Some(&seed),
                        )
                    };
                    let touched = propagated.touched();
                    if touched > 0 {
                        self.shared.count(tally::Tally::propagation(touched));
                        total = total.add(weights.propagation(touched));
                    }
                    match propagated {
                        propagation::Propagated::Empty { .. } => (Ok(None), total),
                        propagation::Propagated::Tightened {
                            domain: prop_domain,
                            changes: prop_changes,
                            log,
                            ..
                        } => {
                            if prop_changes.is_empty() {
                                if let Some(origin) = node.origin()
                                    && let Some(pseudocosts) = self.pseudocosts.as_deref_mut()
                                {
                                    let count =
                                        f64::from(u32::try_from(changes.len()).unwrap_or(u32::MAX));
                                    pseudocosts.record_inference(origin.column(), count);
                                }
                                return (Ok(Some((node, prop_domain))), total);
                            }
                            if node.place() == node::Place::Root {
                                let validity = self.shared.at_cutoff();
                                for change in &prop_changes {
                                    if let Some(out) = space::Space::outward(
                                        self.context.domain(),
                                        change.problem(),
                                    ) {
                                        self.shared.fix(out, validity);
                                    }
                                }
                            }
                            match self.lp.propagate(&prop_changes, &log, node.depth()) {
                                Ok(lp::Arrival::Ready) => {
                                    if let Some(origin) = node.origin()
                                        && let Some(pseudocosts) = self.pseudocosts.as_deref_mut()
                                    {
                                        let count = f64::from(
                                            u32::try_from(
                                                changes.len().saturating_add(prop_changes.len()),
                                            )
                                            .unwrap_or(u32::MAX),
                                        );
                                        pseudocosts.record_inference(origin.column(), count);
                                    }
                                    (
                                        Ok(Some((
                                            node.narrowed(&prop_changes, reason),
                                            prop_domain,
                                        ))),
                                        total,
                                    )
                                }
                                Ok(lp::Arrival::Empty) => (Ok(None), total),
                                Err(error) => (Err(error), total),
                            }
                        }
                    }
                }
            }
        }

        fn tied(&self, bound: bound::Bound, domain: &domain::Domain) -> Option<tie::Verdict> {
            let incumbent = self.shared.incumbent()?;
            if !self.tree.contested(bound, self.shared.value()) {
                return None;
            }

            Some(
                tie::Test::new(domain).verdict(
                    tie::Order::new(
                        self.lp.formulation(),
                        &self.context.domain().rank(incumbent.proof().witness()),
                    )
                    .coordinates(),
                ),
            )
        }

        fn lend(
            &mut self,
            node: &node::Node,
            optimum: &settle::Optimum,
            grid: Option<i128>,
            pass: settle::Pass,
            dominated: bool,
        ) {
            let frontier = self.context.settings().frontier;
            let value = self.shared.value();
            let map = self.lp.formulation().map();
            let vertex = optimum.vertex();
            if value.is_none() {
                if frontier.tree_rens == tree_setting::TreeRens::Off {
                    return;
                }
                let lends = match pass == settle::Pass::First && !dominated && !vertex.integral(map)
                {
                    true => tree::Lends::Yes,
                    false => tree::Lends::No,
                };
                self.tree.due_rens(
                    frontier.tree_rens,
                    self.tree.nodes_processed(),
                    lends,
                    || {
                        point::Relaxed::new(
                            map.columns()
                                .map(|(column, _)| vertex.value(column))
                                .collect(),
                        )
                    },
                );
                return;
            }
            let settings = frontier.rins;
            if settings == tree_setting::Tree::Off {
                return;
            }
            let polish_gap = frontier.polish_gap == propagate::Switch::On;
            let open_gap = match polish_gap {
                true => self.tree.has_gap(node.bound(), value),
                false => self
                    .tree
                    .wide(node.bound(), value.and_then(value::Value::integral), grid),
            };
            let tight = polish_gap && self.tree.tight_gap(node.bound(), value);
            let nodes = self.shared.counters().nodes();
            let heavy_nodes =
                nodes >= 2 && self.tree.spent().node_work().get() >= nodes.saturating_mul(256_000);
            let early = frontier.early_rins == propagate::Switch::On && (tight || heavy_nodes);
            let policy = tree::DuePolicy {
                cadence: match tight {
                    true => tree::RinsCadence::TightGap,
                    false => tree::RinsCadence::Standard,
                },
                gate: match early {
                    true => tree::RinsGate::Early,
                    false => tree::RinsGate::Standard,
                },
            };
            let lends = match pass == settle::Pass::First
                && !dominated
                && !vertex.integral(map)
                && open_gap
            {
                true => tree::Lends::Yes,
                false => tree::Lends::No,
            };

            self.tree.due(settings, nodes, value, lends, policy, || {
                point::Relaxed::new(
                    map.columns()
                        .map(|(column, _)| vertex.value(column))
                        .collect(),
                )
            });
        }
    }
}

use std::sync::Arc;

use milp_core::control::work;
use milp_core::invariant;
use milp_core::lp::{self, domain, objective, pivots, vertex};
use milp_core::model::row;
use milp_core::space::{lazy, point, record, shared};
use milp_simplex::{basis, bound as engine_bound};

use crate::branch::{self, pseudocost};
use crate::node::{self, bound, fork};
use crate::tree::{self, context, diving as heuristic, fixing, lowered, pump, visit};

/// Acts on a node's LP optimum: submits or dives from its vertex, prunes on bound or tie order,
/// applies reduced-cost fixing, and selects or prepares branching.
pub struct Settle<'v, 'c, S, A> {
    lp: &'v mut lp::NodeLp,
    tree: &'v mut tree::Tree,
    shared: &'v mut S,
    context: context::Context<'c, A>,
    pseudocosts: Option<&'v mut pseudocost::Pseudocosts>,
}

impl<'v, 'c, S, A> Settle<'v, 'c, S, A>
where
    S: shared::Shared<Witness = A::Witness>,
    A: lowered::Lowered,
{
    /// Creates a settlement helper over `lp`, `tree`, `shared`, and `context`.
    pub fn new(
        lp: &'v mut lp::NodeLp,
        tree: &'v mut tree::Tree,
        shared: &'v mut S,
        context: context::Context<'c, A>,
    ) -> Settle<'v, 'c, S, A> {
        Settle {
            lp,
            tree,
            shared,
            context,
            pseudocosts: None,
        }
    }

    /// Attaches cross-level `pseudocosts` to guide unheld diving attempts and record inference.
    pub fn with_pseudocosts(
        mut self,
        pseudocosts: &'v mut pseudocost::Pseudocosts,
    ) -> Settle<'v, 'c, S, A> {
        self.pseudocosts = Some(pseudocosts);
        self
    }

    /// Evaluates a node's LP `optimum` over `domain` for `objective` with remaining probing
    /// `rounds`, returning the settlement decision and deterministic work spent.
    pub fn decide(
        &mut self,
        node: node::Node,
        optimum: Optimum,
        domain: domain::Domain,
        objective: &objective::Objective,
        rounds: Rounds,
    ) -> (Result<Decided, invariant::Error>, work::Units) {
        let node = node.raised(optimum.bound());
        let cutoff = self.cutoff(objective);
        // Read before the dive moves the engine off the root's optimum.
        let basis = match node.place() {
            node::Place::Root => self.lp.basis(),
            _ => None,
        };
        // A level whose cut loop ended before the pump's turn gives it here, at the root's first
        // settle, before the dive moves the engine.
        let mut pumped = work::Units::new(0);
        if node.place() == node::Place::Root
            && rounds.pass() == Pass::First
            && let Some(solved) = self.tree.take_pump()
            && pump::Pump::due(&self.context, &*self.shared)
        {
            let (ran, work) =
                pump::Pump::new(self.lp, self.shared, self.context, objective, solved).run();
            if let Err(error) = ran {
                return (Err(error), work);
            }
            pumped = work;
        }
        let (dived, attempt_cert, spent) =
            heuristic::Dive::new(self.lp, self.shared, cutoff, self.context)
                .with_pseudocosts(self.pseudocosts.as_deref())
                .with_fixpoint(self.tree.current_fixpoint())
                .attempt_certified(
                    &node,
                    optimum.vertex(),
                    self.tree,
                    objective.grid(),
                    rounds.pass(),
                );
        let spent = spent.add(pumped);
        let rows = match dived {
            Ok(rows) => rows,
            Err(error) => return (Err(error), spent),
        };
        if node.place() == node::Place::Root {
            let map = self.lp.formulation().map();
            self.tree.settled(
                point::Relaxed::new(
                    map.columns()
                        .map(|(column, _)| optimum.vertex().value(column))
                        .collect(),
                ),
                basis,
            );
        }
        let (decided, rows, more) = self.settle(
            node,
            (optimum, domain),
            objective,
            (rounds, cutoff),
            (rows, attempt_cert),
        );

        (
            decided.map(|decided| Decided::rejected(decided, rows)),
            spent.add(more),
        )
    }

    /// Applies a resolved branching `choice` at `node`, either settling it as pruned/branched or
    /// narrowing its domain with probe-discovered bound fixings.
    pub fn apply(
        &mut self,
        node: node::Node,
        domain: domain::Domain,
        optimum: &Optimum,
        choice: Option<branch::Choice>,
    ) -> Result<(Applied, work::Units), invariant::Error> {
        let settled = |visited| Ok((Applied::Settled(visited), work::Units::new(0)));
        let depth = node.depth();

        match choice {
            None => settled(visit::Visited::Pruned),
            Some(branch::Choice::Prune) => {
                self.closed(record::Site::StrongBoth, depth);
                settled(visit::Visited::Pruned)
            }
            Some(branch::Choice::Branch {
                candidate,
                down,
                up,
            }) => settled(visit::Visited::Branched(fork::Fork::split(
                node, candidate, optimum, down, up,
            ))),
            Some(branch::Choice::Fix(changes)) => {
                self.shared.record().event(record::Event::StrongFixed {
                    count: changes.len() as u64,
                    depth,
                });
                self.narrowed(node, domain, changes)
            }
        }
    }
}

/// Outcome of applying a branching [`branch::Choice`] to a node.
#[derive(Clone, Debug)]
pub enum Applied {
    /// Node reached a terminal visit outcome (pruned or branched).
    Settled(visit::Visited),
    /// Probing discovered forced bounds; node will re-solve under the tightened domain.
    Narrowed {
        /// Node record extended with the forced bounds.
        node: node::Node,
        /// Tightened variable domain.
        domain: domain::Domain,
    },
}

/// Decision reached after evaluating a node's LP optimum.
#[derive(Clone, Debug)]
pub enum Decided {
    /// Node settled without branching (pruned on bound, empty box, or tie order).
    Settled(visit::Visited),
    /// Node remains open and requires branching resolution via `pending`.
    Open {
        /// Node record after any reduced-cost narrowing.
        node: node::Node,
        /// Active domain after any reduced-cost narrowing.
        domain: domain::Domain,
        /// Captured LP optimum.
        optimum: Box<Optimum>,
        /// Remaining branching work to settle this node.
        pending: Pending,
    },
    /// Lazy families rejected the node's integral optimum and emitted separating `rows`.
    Rejected {
        /// Underlying decision if no lazy row enters the LP engine.
        decided: Box<Decided>,
        /// Separating rows stated by rejecting lazy families.
        rows: Vec<(lazy::Id, row::Row)>,
    },
}

impl Decided {
    /// Wraps `decided` in [`Decided::Rejected`] when `rows` is non-empty, otherwise returns
    /// `decided` unchanged.
    pub fn rejected(decided: Decided, rows: Vec<(lazy::Id, row::Row)>) -> Decided {
        match rows.is_empty() {
            true => decided,
            false => Decided::Rejected {
                decided: Box::new(decided),
                rows,
            },
        }
    }
}

/// Pivot-budget tracker across chunks of a single node LP solve.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Effort {
    warmth: record::Warmth,
    pass: Pass,
    cap: u64,
    pivots: u64,
    depth: u32,
}

impl Effort {
    /// Initializes pivot accounting for a solve of `warmth`, `pass`, pivot `cap`, and tree
    /// `depth`.
    pub fn new(warmth: record::Warmth, pass: Pass, cap: pivots::Pivots, depth: u32) -> Effort {
        Effort {
            warmth,
            pass,
            cap: u64::from(cap),
            pivots: 0,
            depth,
        }
    }

    /// Tree depth of the node being solved.
    pub fn depth(&self) -> u32 {
        self.depth
    }

    /// Total pivot cap allotted to this solve.
    pub fn cap(&self) -> u64 {
        self.cap
    }

    /// Remaining pivots before reaching [`Effort::cap`].
    pub fn left(&self) -> u64 {
        self.cap.saturating_sub(self.pivots)
    }

    /// Increases the pivot cap by two pivots for each of `rows` newly loaded rows.
    pub fn widened(self, rows: usize) -> Effort {
        let more = u64::try_from(rows).unwrap_or(u64::MAX).saturating_mul(2);

        Effort {
            cap: self.cap.saturating_add(more),
            ..self
        }
    }

    /// Returns an updated tracker with `pivots` added to the accumulated count.
    pub fn chunked(self, pivots: u64) -> Effort {
        Effort {
            pivots: self.pivots.saturating_add(pivots),
            ..self
        }
    }

    /// Emits the completion event (`Event::Node` on first pass, `Event::Resolved` on re-solves).
    pub fn record(&self, shared: &mut impl shared::Shared) {
        match self.pass {
            Pass::First => shared.record().event(record::Event::Node {
                pivots: self.pivots,
                warmth: self.warmth,
                depth: self.depth,
            }),
            Pass::Again => shared.record().event(record::Event::Resolved {
                pivots: self.pivots,
            }),
        }
    }
}

/// Captured node LP optimum retaining its bound, objective, vertex, reduced costs, and basis.
#[derive(Clone, Debug)]
pub struct Optimum {
    bound: bound::Bound,
    objective: f64,
    vertex: vertex::Vertex,
    costs: Option<fixing::ReducedCost>,
    basis: Arc<basis::Snapshot>,
}

impl Optimum {
    /// Creates an optimum record from its exact `bound`, float `objective`, primal `vertex`,
    /// optional reduced `costs`, and optimal `basis` snapshot.
    pub fn new(
        bound: bound::Bound,
        objective: f64,
        vertex: vertex::Vertex,
        costs: Option<fixing::ReducedCost>,
        basis: Arc<basis::Snapshot>,
    ) -> Optimum {
        Optimum {
            bound,
            objective,
            vertex,
            costs,
            basis,
        }
    }

    /// Exact proven lower bound at this optimum.
    pub fn bound(&self) -> bound::Bound {
        self.bound
    }

    /// Floating-point optimal objective in engine units.
    pub fn objective(&self) -> f64 {
        self.objective
    }

    /// Primal LP vertex at this optimum.
    pub fn vertex(&self) -> &vertex::Vertex {
        &self.vertex
    }

    /// Shared basis snapshot captured for child warm starts.
    pub fn basis(&self) -> &Arc<basis::Snapshot> {
        &self.basis
    }

    /// Takes the cached reduced-cost fixing table once.
    pub fn take_costs(&mut self) -> Option<fixing::ReducedCost> {
        self.costs.take()
    }
}

/// Whether a node LP solve is the node's first solve or a re-solve after narrowing/cuts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Pass {
    /// Initial solve, which increments the node counter.
    First,
    /// Follow-up solve after narrowing, cuts, or reloads, which counts only pivots.
    Again,
}

/// Whether a leaf node's domain point completion certified optimality or remained unproved.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Certification {
    /// Completion proved optimality (or the candidate did not originate from an exhausted node).
    Proved,
    /// Completion could not certify continuous optimality or decide feasibility; leaf stays stuck.
    Unproved,
}

/// Remaining branching work after a node's optimum has been settled.
#[derive(Clone, Debug, PartialEq)]
pub enum Pending {
    /// Branching already chosen without reliability probing.
    Chosen(Option<branch::Choice>),
    /// Every integer column is fixed; the node closes after exhausting its unique integer point.
    Exhausted,
    /// Every integer column is fixed, but completion remained unproved; node stays stuck at its bound.
    Stuck,
    /// Fractional candidates awaiting reliability branching / strong-branch probing.
    Scan(Vec<branch::Candidate>),
}

/// What information a node LP chunk should extract upon reaching optimality.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Reading {
    /// Extract primal values only.
    Point,
    /// Extract primal values and exact reduced costs for reduced-cost fixing.
    Costs,
}

/// Remaining strong-branching narrowing rounds permitted on one node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Rounds(u32);

impl Rounds {
    const FIRST: u32 = 4;

    /// Initial round budget for a freshly opened node (`4`).
    pub fn first() -> Rounds {
        Rounds(Rounds::FIRST)
    }

    /// Returns [`Pass::First`] before any narrowing round has been consumed, else [`Pass::Again`].
    pub fn pass(self) -> Pass {
        match self.0 < Rounds::FIRST {
            true => Pass::Again,
            false => Pass::First,
        }
    }

    /// Returns `true` while at least one probing round remains.
    pub fn probes(self) -> bool {
        self.0 > 0
    }

    /// Decrements the remaining round count by one, saturating at zero.
    pub fn next(self) -> Rounds {
        Rounds(self.0.saturating_sub(1))
    }
}

/// Result of one chunked node LP solve call.
#[derive(Clone, Debug, PartialEq)]
#[expect(
    clippy::large_enum_variant,
    reason = "one per node solve, moved twice; a box would allocate at every optimum"
)]
pub enum Solved {
    /// Chunk hit its per-chunk pivot target with node pivot cap remaining.
    Continuing,
    /// LP engine reported an error or invariant failure.
    Broken,
    /// Node LP proved infeasible.
    Infeasible,
    /// Node LP proved its dual bound exceeds the active cutoff.
    Cutoff,
    /// Node LP exhausted its pivot cap, optionally with a valid dual bound.
    Unfinished(bound::Bound),
    /// Node LP reached optimality.
    Optimal {
        /// Exact proven lower bound (or unknown if unavailable).
        bound: bound::Bound,
        /// Floating-point optimal objective in engine units.
        objective: f64,
        /// Primal column values in formulation order.
        values: Vec<f64>,
        /// Optional exact reduced-cost table when [`Reading::Costs`] was requested.
        costs: Option<fixing::ReducedCost>,
        /// Optional exact safe bound object for node cut loops.
        safe: Option<engine_bound::Safe>,
    },
}

#[cfg(test)]
mod tests {
    use milp_core::lp::pivots;
    use milp_core::space::record;

    use crate::tree::settle;

    // A solve after rows were loaded has two pivots more under its cap for each row, whatever its
    // chunks took so far, and none more with none loaded.
    #[test]
    fn a_solve_after_a_load_has_two_pivots_more_for_each_row() {
        let cap = pivots::Pivots::new(50);
        let first = settle::Effort::new(record::Warmth::Warm, settle::Pass::Again, cap, 3);
        assert_eq!(first.left(), 50);
        assert_eq!(first.widened(0), first);
        assert_eq!(first.widened(32).left(), 114);
        assert_eq!(first.chunked(40).widened(81).left(), 172);
        assert_eq!(first.widened(usize::MAX).left(), u64::MAX);
    }
}
