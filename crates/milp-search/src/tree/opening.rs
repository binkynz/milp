//! Open each level root in a fixed order (root LP, one dive, cut loop, tree), so every budget that finishes the root LP also gets the dive.

pub(crate) mod asking {
    //! Root-chunk bound proving, post-root dive/cut-loop transition, tree opening, and earlier-cut measurement for a level's opening.

    use std::ops;

    use milp_core::control::{self, tally, work};
    use milp_core::cut::round::preparation;
    use milp_core::cut::{local, round, separation};
    use milp_core::lp::{self, accounting, boxes, census, chunk, objective, vertex};
    use milp_core::model::{level, value};
    use milp_core::space::{node, point, record, shared};
    use milp_core::{cut, invariant};
    use milp_simplex::{bound as engine_bound, outcome, solve};

    use crate::node::{bound, pending};
    use crate::tree::{self, context, diving as heuristic, holdout, lowered, settings};

    // What a level's root LP asks of the chunk it just ran: the node LP, the shared state the bound
    // is raised on and the search's context.
    pub(crate) struct Asking<'v, 'c, S, A> {
        lp: &'v mut lp::NodeLp,
        shared: &'v mut S,
        context: context::Context<'c, A>,
    }

    // Inputs for asking an unfinished root chunk's exact bound.
    pub(crate) struct ChunkAsk<'a> {
        pub(crate) objective: &'a objective::Objective,
        pub(crate) position: level::Position,
        pub(crate) chunk: &'a chunk::Chunk,
        pub(crate) chunked: chunk::Chunked,
        pub(crate) spent: &'a accounting::Spent,
        pub(crate) left: u64,
        pub(crate) holdout: &'a holdout::Holdout,
    }

    // Inputs for opening a level's branch-and-bound tree from the root state.
    pub(super) struct Open<'a> {
        pub(super) level: level::Id,
        pub(super) position: level::Position,
        pub(super) objective: &'a objective::Objective,
        pub(super) reached: Option<value::Value>,
        pub(super) chunk: chunk::Chunk,
        pub(super) separators: Option<Box<separation::Separators>>,
        pub(super) local: local::Local,
    }

    // Inputs for finishing a level's root LP once an unguarded optimum is reached.
    pub(super) struct Finished<'a> {
        pub(super) objective: &'a objective::Objective,
        pub(super) position: level::Position,
        pub(super) chunk: &'a mut chunk::Chunk,
        pub(super) boxes: boxes::Boxes,
        pub(super) effort: record::Effort,
        pub(super) vertex: vertex::Vertex,
        pub(super) bound: engine_bound::Safe,
        pub(super) left: u64,
    }

    // The cut rows the level before this one appended: the active rows of the pool's records it
    // selected, which the node LP maps to their rows wherever a switch or a load moved them. Nothing
    // decides by it.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct Earlier {
        from: cut::PoolRef,
        to: cut::PoolRef,
    }

    impl<'v, 'c, S, A> Asking<'v, 'c, S, A>
    where
        S: shared::Shared<Witness = A::Witness>,
        A: lowered::Lowered,
    {
        pub(crate) fn new(
            lp: &'v mut lp::NodeLp,
            shared: &'v mut S,
            context: context::Context<'c, A>,
        ) -> Asking<'v, 'c, S, A> {
            Asking {
                lp,
                shared,
                context,
            }
        }

        // Under a rule that leaves a chunk's bound to be asked, the unfinished chunk's bound proved
        // where it is read, while the engine still stands where the chunk stopped: when the chunk
        // spent the root's pivot cap, so the tree opens from it; when the held-out family takes a
        // reading at its end; and under `Cutoff` when the iterate's floating-point objective has
        // reached the incumbent's cutoff. Returns the chunk with that bound, the work asking took and
        // whether a bound is left waiting. Under `Each` the chunk is as it came, with nothing asked.
        pub(crate) fn chunk(
            self,
            ask: ChunkAsk<'_>,
        ) -> Result<(chunk::Chunked, work::Units, pending::Pending), invariant::Error> {
            let none = work::Units::new(0);
            let proving = self.context.settings().lp.bound;
            if proving == settings::Proving::Each
                || !matches!(ask.chunked, chunk::Chunked::Unfinished(None))
            {
                return Ok((ask.chunked, none, pending::Pending::No));
            }
            let (near, read) = match proving {
                settings::Proving::Cutoff => self.near(ask.objective, ask.position),
                settings::Proving::Each | settings::Proving::Asked => (false, 0),
            };
            let watched = self.context.weights().touched(read);
            if read > 0 {
                self.shared.count(tally::Tally::objective(read));
            }
            if ask.spent.pivots() < ask.left
                && !near
                && !ask.holdout.reads(ask.spent.work().add(watched))
            {
                return Ok((ask.chunked, watched, pending::Pending::Chunk));
            }
            let (bound, asked) =
                ask.chunk
                    .ask(self.lp, ask.objective, self.shared, self.context.weights())?;
            tracing::debug!(
                level = ask.objective.level().get(),
                proved = bound.is_some(),
                near,
                "asked"
            );

            Ok((
                chunk::Chunked::Unfinished(bound),
                watched.add(asked.work()),
                pending::Pending::No,
            ))
        }

        // Whether the iterate the last chunk stopped at has a floating-point objective, the level's
        // engine costs over its values, at least the incumbent's cutoff, with the cost entries read;
        // none read with no incumbent or no iterate. It only steers when a bound is asked: the
        // proof decides what is raised.
        fn near(&self, objective: &objective::Objective, position: level::Position) -> (bool, u64) {
            let Some(cutoff) = self
                .shared
                .value()
                .and_then(|value| objective.cutoff(value, position))
            else {
                return (false, 0);
            };
            let engine = self.lp.engine();
            let (Some(iterate), Some(costs)) =
                (engine.iterate(), engine.model().costs(objective.id()))
            else {
                return (false, 0);
            };
            let (value, read) = costs.fold((0.0_f64, 0_u64), |(value, read), (column, cost)| {
                let at = iterate.value(column).unwrap_or(0.0);
                (value + cost as f64 * at, read.saturating_add(1))
            });

            (value >= cutoff as f64, read)
        }
    }

    impl super::Opening {
        // The bound the root LP's last chunk left to be asked, proved and raised before the level's
        // record is read, with the work it took; nothing when none waits. The engine answers for
        // the iterate that chunk stopped at only while nothing changed it since, so a bound asked
        // after a held-out family's action, a load or a replay is none, never a stale one.
        pub(crate) fn close(
            &mut self,
            lp: &mut lp::NodeLp,
            shared: &mut impl shared::Shared,
            weights: work::Weights,
        ) -> Result<work::Units, invariant::Error> {
            let super::Phase::Solving { pending, .. } = &mut self.state.phase else {
                return Ok(work::Units::new(0));
            };
            if *pending == pending::Pending::No {
                return Ok(work::Units::new(0));
            }
            *pending = pending::Pending::No;
            let span = tracing::debug_span!(
                "root",
                point = control::Point::RootChunk.name(),
                level = self.spec.level.get(),
                work = tracing::field::Empty,
            );
            let (bound, spent) = span.in_scope(|| {
                self.state
                    .chunk
                    .ask(lp, &self.spec.objective, shared, weights)
            })?;
            span.record("work", spent.work().get());
            tracing::debug!(
                level = self.spec.level.get(),
                proved = bound.is_some(),
                "asked at the end"
            );

            Ok(spent.work())
        }

        // A new slice: a cut round the last one ended in the middle of is taken up again.
        pub(crate) fn resume(&self, shared: &mut impl shared::Shared) {
            if let super::Phase::Cutting(round) = &self.state.phase
                && round.midway()
            {
                shared.record().event(record::Event::Resumed);
            }
        }

        // The level's local store, as many rows as the node settings allow for the problem's rows.
        pub(super) fn local(
            lp: &lp::NodeLp,
            settings: milp_core::cut::settings::Settings,
        ) -> local::Local {
            local::Local::new(
                settings
                    .node
                    .limit(lp.formulation().problem().rows().len() as u64),
            )
        }

        // The level's tree, its root node bounded by the best of the bound every point of the boxes
        // meets and the root's last solved bound; the engine's state now is where every jump starts.
        // Its node LPs are chunked from the root's last work per pivot. Its node loops separate from
        // `separators` into its local store, when the root's loop ran.
        pub(super) fn open(lp: &mut lp::NodeLp, open: Open<'_>) -> Box<tree::Tree> {
            let Open {
                level,
                position,
                objective,
                reached,
                chunk,
                separators,
                local,
            } = open;
            let trivial = lp
                .engine_mut()
                .safe_bound(std::iter::empty())
                .and_then(|safe| objective.bound(&safe));
            let bound = trivial.into_iter().chain(reached).max();
            lp.forget();

            Box::new(tree::Tree::new(tree::Init {
                level,
                position,
                root: lp.mark(),
                bound: bound::Bound::of(bound),
                chunk,
                epoch: node::NodeId::epoch_of(level, 0),
                separators,
                local,
            }))
        }

        // A tree with nothing left in it: the fixings left no point better than the incumbent.
        pub(super) fn empty(
            level: level::Id,
            position: level::Position,
            lp: &mut lp::NodeLp,
            chunk: chunk::Chunk,
        ) -> Box<tree::Tree> {
            lp.forget();
            let mut tree = tree::Tree::new(tree::Init {
                level,
                position,
                root: lp.mark(),
                bound: bound::Bound::Unknown,
                chunk,
                epoch: node::NodeId::epoch_of(level, 0),
                separators: None,
                local: local::Local::default(),
            });
            tree.clear();
            Box::new(tree)
        }
    }

    impl<'r, 'c, S, A> super::rooting::Rooting<'r, 'c, S, A>
    where
        S: shared::Shared<Witness = A::Witness>,
        A: lowered::Lowered,
    {
        // The root LP finished at `vertex` with no row to load: the dive, the root recorded, then
        // the cut loop's reading of its rows, or, with no separators or the safety net fired, the
        // tree. Returns the next phase, the dive's work and, where the settings lend it, the optimum's
        // point in the problem's column order, read as the root node's is once it settles.
        pub(super) fn finish(
            self,
            finished: Finished<'_>,
        ) -> Result<
            (
                super::Phase,
                work::Units,
                Option<point::Relaxed>,
                Option<value::Value>,
            ),
            invariant::Error,
        > {
            let Finished {
                objective,
                position,
                chunk,
                boxes,
                effort,
                vertex,
                bound,
                left,
            } = finished;
            let level = objective.level();
            let context = self.context;
            let lent = match context.settings().level.lend {
                settings::Lend::Open => None,
                settings::Lend::Finished | settings::Lend::Undecided => Some(point::Relaxed::new(
                    self.lp
                        .formulation()
                        .map()
                        .columns()
                        .map(|(column, _)| vertex.value(column))
                        .collect(),
                )),
            };
            self.earlier.show(self.lp, objective, &bound, left);
            // Whether the root's optimum was reached with an incumbent, and whether the formulation
            // ranks any branching class, read before the dive, which may find one.
            let held = self.shared.incumbent().is_some();
            let classed = !self
                .lp
                .formulation()
                .problem()
                .priorities()
                .ranked()
                .is_empty();
            let (dived, work) =
                super::rooting::Rooting::new(self.lp, self.shared, context, None, self.earlier)
                    .dive(objective, position, &vertex, &bound);
            // The root node settles from its own optimum in the tree, which submits an integral
            // point again.
            dived?;
            self.shared.record().event(record::Event::Rooted {
                before: bound.value(),
                offset: objective.offset(),
                effort,
                held,
                classed,
            });
            self.shared.record().event(record::Event::Solved);
            let pre_cut_bound = objective.bound(&bound);
            let next = match context.families().is_empty() || context.net().fired() {
                true => super::Phase::Open(super::Opening::open(
                    self.lp,
                    Open {
                        level,
                        position,
                        objective,
                        reached: pre_cut_bound,
                        chunk: *chunk,
                        separators: None,
                        local: local::Local::default(),
                    },
                )),
                false => super::Phase::Reading(Box::new(preparation::Preparation::new(
                    level, boxes, vertex, bound,
                ))),
            };

            Ok((next, work, lent, pre_cut_bound))
        }

        // The rounding dive from the root's first optimum. It runs in the action that finished the
        // root LP, so no budget that finishes the LP misses it.
        fn dive(
            self,
            objective: &objective::Objective,
            position: level::Position,
            vertex: &vertex::Vertex,
            bound: &engine_bound::Safe,
        ) -> (Result<(), invariant::Error>, work::Units) {
            let cutoff = self
                .shared
                .value()
                .and_then(|value| objective.cutoff(value, position));

            heuristic::Dive::new(self.lp, self.shared, cutoff, self.context).opening(
                vertex,
                objective.bound(bound).and_then(value::Value::integral),
                objective.grid(),
            )
        }
    }

    impl Earlier {
        pub(crate) fn new(from: cut::PoolRef, to: cut::PoolRef) -> Earlier {
            Earlier { from, to }
        }

        // A debug event at the level's first root optimum, before anything moves the engine: the
        // node LP's rows, its cut rows and how many of those the level before appended. Under a
        // profile, also how many of those are nonbasic at the optimum, and the bound a copy of the
        // node LP reaches with them deactivated, against the root's own.
        pub(crate) fn show(
            &self,
            lp: &lp::NodeLp,
            objective: &objective::Objective,
            bound: &engine_bound::Safe,
            cap: u64,
        ) {
            let earlier = self.active(lp);
            tracing::debug!(
                rows = lp.formulation().rows().len(),
                cuts = lp.formulation().cuts(objective.level()),
                earlier = earlier.len(),
                "cut_carried"
            );
            if earlier.is_empty() || !round::Profile::on() {
                return;
            }

            let read = census::Census::read(lp, self.records());
            let without = self.without(lp, objective, cap);
            tracing::debug!(
                nonbasic = read.map(|read| read.rows().saturating_sub(read.basic())),
                with = objective.bound(bound).and_then(value::Value::integral),
                without = without
                    .and_then(|safe| objective.bound(&safe).and_then(value::Value::integral)),
                raised_with = bound.value().approximate(),
                raised_without = without.map(|safe| safe.value().approximate()),
                "cut_earlier"
            );
        }

        fn records(&self) -> ops::Range<cut::PoolRef> {
            self.from..self.to
        }

        // The records' rows active in the node LP, in record order.
        fn active(&self, lp: &lp::NodeLp) -> Vec<cut::RowRef> {
            lp.records()
                .map(|(at, _)| at)
                .filter(|at| {
                    at.pool()
                        .is_some_and(|record| self.records().contains(&record))
                        && !lp.is_deactivated(*at)
                })
                .collect()
        }

        // The bound of a copy of the node LP with the earlier cut rows deactivated, solved from the
        // root's basis within `cap` pivots. The copy's engine is its own, so nothing here is charged
        // or reaches the node LP, and no bound is raised; a copy that cannot be made or solved to an
        // optimum gives none.
        fn without(
            &self,
            lp: &lp::NodeLp,
            objective: &objective::Objective,
            cap: u64,
        ) -> Option<engine_bound::Safe> {
            let mut copy = lp.trial(objective).ok()?;
            // The version moves on, which the copy alone sees.
            copy.deactivate(&self.active(&copy)).ok()?;
            let engine = copy.engine_mut();
            let pivots = solve::Pivots::new(u32::try_from(cap).unwrap_or(u32::MAX));

            match engine
                .solve(solve::Request {
                    budget: solve::Budget { pivots },
                    cutoff: None,
                    bound: solve::Bound::Asked,
                })
                .ok()?
            {
                outcome::Outcome::Optimal(view) => view.safe().ok().flatten(),
                outcome::Outcome::Infeasible(_)
                | outcome::Outcome::Cutoff(_)
                | outcome::Outcome::Unsolved(_) => None,
            }
        }
    }
}
pub(crate) mod rooting {
    //! Open the root from an unfinished LP at the highest bound its chunks proved, because fixings only tighten the LP so those bounds still hold.

    use milp_core::control::{self, job, tally, work};
    use milp_core::cut::local;
    use milp_core::invariant;
    use milp_core::lp::structure::classified;
    use milp_core::lp::{self, boxes, chunk, objective};
    use milp_core::model::{level, value};
    use milp_core::space::{point, record, shared};

    use crate::conflict;
    use crate::node::{path, pending};
    use crate::tree::holdout::run as holdout_run;
    use crate::tree::opening::asking;
    use crate::tree::{approach, context, holdout, lowered, opening};

    // A level's root LP, one chunk per action under the fixings found so far, all of its chunks in
    // one span, and the rounding dive from its first optimum in the action that finishes it, with the
    // cut rows the level before appended, read at that optimum for a measurement.
    pub(crate) struct Rooting<'v, 'c, S, A> {
        pub(super) lp: &'v mut lp::NodeLp,
        pub(super) shared: &'v mut S,
        pub(super) context: context::Context<'c, A>,
        pub(super) earlier: asking::Earlier,
        analyzer: Option<&'v mut conflict::Analyzer>,
    }

    // Mutable root LP solving state carried between chunks.
    pub(crate) struct SolvingState {
        pub(crate) boxes: boxes::Boxes,
        pub(crate) effort: record::Effort,
        pub(crate) reached: Option<value::Value>,
        pub(crate) pending: pending::Pending,
        pub(crate) stretch: record::Stretch,
        pub(crate) holdout: Box<holdout::Holdout>,
    }

    // Inputs for one root LP advance action.
    pub(crate) struct Advance<'a> {
        pub(super) spec: &'a super::OpeningSpec,
        pub(crate) chunk: &'a mut chunk::Chunk,
        pub(crate) fixed: usize,
        pub(crate) classified: &'a mut classified::Classified,
        pub(crate) solving: SolvingState,
    }

    // Outcome of one root LP advance action.
    pub(crate) struct Advanced {
        pub(crate) fixed: usize,
        pub(crate) phase: opening::Phase,
        pub(crate) work: work::Units,
        pub(crate) held: Option<lp::Mark>,
        pub(crate) lent: Option<point::Relaxed>,
        pub(crate) pre_cut_bound: Option<value::Value>,
    }

    impl<'v, 'c, S, A> Rooting<'v, 'c, S, A>
    where
        S: shared::Shared<Witness = A::Witness>,
        A: lowered::Lowered,
    {
        pub(crate) fn new(
            lp: &'v mut lp::NodeLp,
            shared: &'v mut S,
            context: context::Context<'c, A>,
            analyzer: Option<&'v mut conflict::Analyzer>,
            earlier: asking::Earlier,
        ) -> Rooting<'v, 'c, S, A> {
            Rooting {
                lp,
                shared,
                context,
                earlier,
                analyzer,
            }
        }

        // One action on the root LP: the fixings found since the last one tightened in, then a chunk
        // with what is left of the cap, or the tree opened once the fixings empty it or the cap is
        // spent. A tree opened from an unfinished root starts from the highest bound its chunks
        // proved: fixings only tighten the LP, so an earlier chunk's bound holds for the root node.
        // With rows held out, the held-out family's own actions come between chunks, and every row
        // a switch holds is loaded back before the tree opens. Returns how many fixings it has taken in, the
        // next phase, the work, the level's new mark after a switch and, where the settings lend it,
        // the point the root LP first finished at.
        pub(crate) fn advance(self, input: Advance<'_>) -> Result<Advanced, invariant::Error> {
            let Advance {
                spec,
                chunk,
                fixed,
                classified,
                solving,
            } = input;
            let level = spec.level;
            let position = spec.position;
            let objective = &spec.objective;
            let cap = spec.cap;
            let SolvingState {
                boxes,
                effort,
                reached,
                pending,
                stretch,
                holdout,
            } = solving;
            let fixings = self.shared.fixings();
            let decisions = path::Decision::fixings(
                fixings,
                fixed,
                self.context.domain(),
                self.lp.formulation(),
            )
            .ok_or_else(|| invariant::Error::new(&"search::opening::advance"))?;
            let fixed = fixings.len();
            let holdout = match decisions.is_empty() {
                true => holdout,
                false => Box::new(holdout.moved()),
            };
            let arrival = approach::Approach::replay(self.lp, decisions.iter().copied())?;
            let left = cap.saturating_sub(effort.pivots());

            let (phase, work, held, lent, pre_cut_bound) = match (arrival, left) {
                (lp::Arrival::Empty, _) => {
                    let (_, _, work) =
                        Rooting::<S, A>::restore(self.lp, *holdout, boxes, self.context)?;
                    (
                        opening::Phase::Open(opening::Opening::empty(
                            level, position, self.lp, *chunk,
                        )),
                        work,
                        None,
                        None,
                        None,
                    )
                }
                (_, 0) => {
                    let (_, _, work) =
                        Rooting::<S, A>::restore(self.lp, *holdout, boxes, self.context)?;
                    (
                        opening::Phase::Open(opening::Opening::open(
                            self.lp,
                            asking::Open {
                                level,
                                position,
                                objective,
                                reached,
                                chunk: *chunk,
                                separators: None,
                                local: local::Local::default(),
                            },
                        )),
                        work,
                        None,
                        None,
                        None,
                    )
                }
                _ if holdout.due() => {
                    let span = stretch.span().clone();
                    let before = self.lp.counters();
                    let (holdout, boxes, work, held) = span.in_scope(|| {
                        holdout.act(
                            self.lp,
                            self.shared,
                            self.context,
                            holdout_run::Act {
                                objective,
                                boxes,
                                fixed,
                                classified,
                            },
                        )
                    })?;
                    let mut stretch = stretch;
                    stretch.charge(work);
                    Rooting::<S, A>::engine(&mut stretch, self.lp, self.context, before);
                    // A chunk's bound left to be asked stays asked for: the engine tells whether this
                    // action changed it since.
                    let phase = opening::Phase::Solving {
                        boxes: Box::new(boxes),
                        effort,
                        reached,
                        stretch,
                        holdout: Box::new(holdout),
                        pending,
                    };
                    (phase, work, held, None, None)
                }
                _ => {
                    let mut stretch = stretch.begun(|| {
                        tracing::debug_span!(
                            "root",
                            point = control::Point::RootChunk.name(),
                            level = level.get(),
                            work = tracing::field::Empty,
                            pivots = tracing::field::Empty,
                            refactored = tracing::field::Empty,
                            touched = tracing::field::Empty,
                        )
                    });
                    let span = stretch.span().clone();
                    let before = self.lp.counters();
                    let Rooting {
                        lp,
                        shared,
                        context,
                        earlier,
                        analyzer,
                    } = self;
                    let (phase, work, lent, pre_cut_bound) = span.in_scope(|| {
                        Rooting::new(&mut *lp, &mut *shared, context, analyzer, earlier).solve(
                            SolveInput {
                                objective,
                                position,
                                chunk,
                                boxes,
                                effort,
                                reached,
                                left,
                                holdout,
                            },
                        )
                    })?;
                    stretch.charge(work);
                    Rooting::<S, A>::engine(&mut stretch, lp, context, before);
                    (
                        Self::carried(phase, stretch),
                        work,
                        None,
                        lent,
                        pre_cut_bound,
                    )
                }
            };
            Ok(Advanced {
                fixed,
                phase,
                work,
                held,
                lent,
                pre_cut_bound,
            })
        }

        // The engine's counts since `before` on the root's span, read only when a subscriber records
        // it, so a solve without one does no reading for it.
        fn engine(
            stretch: &mut record::Stretch,
            lp: &lp::NodeLp,
            context: context::Context<'_, A>,
            before: lp::Reading,
        ) {
            if stretch.span().is_disabled() {
                return;
            }
            let spent = lp.spent(context.weights(), before);
            stretch.engine(spent.pivots(), spent.refactored(), spent.touched());
        }

        // Every row a switch holds loaded back, charged for what the engine did. The family's state goes back
        // boxed into the phase.
        fn restore(
            lp: &mut lp::NodeLp,
            holdout: holdout::Holdout,
            boxes: boxes::Boxes,
            context: context::Context<'_, A>,
        ) -> Result<(Box<holdout::Holdout>, boxes::Boxes, work::Units), invariant::Error> {
            let before = lp.counters();
            let (holdout, boxes) = holdout.restore(lp, boxes)?;
            let spent = lp.charge(context.weights(), before);

            Ok((Box::new(holdout), boxes, spent.work()))
        }

        // The root LP's span goes on with its next chunk; any other phase ends it.
        fn carried(phase: opening::Phase, stretch: record::Stretch) -> opening::Phase {
            match phase {
                opening::Phase::Solving {
                    boxes,
                    effort,
                    reached,
                    holdout,
                    pending,
                    ..
                } => opening::Phase::Solving {
                    boxes,
                    effort,
                    reached,
                    stretch,
                    holdout,
                    pending,
                },
                opening::Phase::Reading(_)
                | opening::Phase::Cutting(_)
                | opening::Phase::Open(_) => phase,
            }
        }

        // One chunk of the root LP, with `left` of its cap's pivots left and `reached` the highest
        // bound an earlier unfinished chunk proved. The chunk that finishes it also runs the dive and
        // records the root, then the cut loop reads its rows, or, with no separators or the safety net
        // fired, the tree opens. An optimum with rows held out is scanned first, unless it is the
        // point a scan just found clean: with no row of a switch held the scan's first step runs in
        // the chunk's action, and a point that step finds clean finishes the root there; a fault
        // with rows a switch holds loads them all and solves on, and so does an unfinished chunk at
        // which the held-out family gives up holding them.
        fn solve(
            mut self,
            input: SolveInput<'_>,
        ) -> Result<
            (
                opening::Phase,
                work::Units,
                Option<point::Relaxed>,
                Option<value::Value>,
            ),
            invariant::Error,
        > {
            let SolveInput {
                objective,
                position,
                chunk,
                boxes,
                effort,
                reached,
                left,
                holdout,
            } = input;
            let level = objective.level();
            let settings = self.context.settings();
            let pace = job::Pace::new(
                self.shared.job(),
                control::Point::RootChunk,
                self.context.grain(),
            );
            let solved = chunk.solve(
                self.lp,
                objective,
                self.shared,
                chunk::Call {
                    weights: self.context.weights(),
                    target: settings
                        .lp
                        .scale
                        .under(self.shared.job().map(job::Job::limit))
                        .target(self.context.grain().units(), effort.chunks()),
                    left,
                    asking: settings.lp.bound.bound(),
                    pace: &pace,
                },
            )?;
            let (chunked, spent, refuted) = (solved.chunked, solved.spent, solved.refuted);
            let (chunked, asked, pending) =
                asking::Asking::new(&mut *self.lp, &mut *self.shared, self.context).chunk(
                    asking::ChunkAsk {
                        objective,
                        position,
                        chunk,
                        chunked,
                        spent: &spent,
                        left,
                        holdout: &holdout,
                    },
                )?;
            // A root LP with no point is a proof like a node's: its row is learned too. The root
            // solves against no cutoff, so it never ends past one.
            let mut learnt = work::Units::new(0);
            if let (Some(analyzer), Some(refuted)) = (self.analyzer.as_deref_mut(), refuted) {
                analyzer.proved(
                    self.lp,
                    Some((refuted.binding(), refuted.multipliers().to_vec())),
                    None,
                );
                let analysed = analyzer.take_analysed();
                let _ = analyzer.take_learned_columns();
                self.shared.count(tally::Tally::conflict(analysed, 0));
                learnt = self.context.weights().propagation(analysed);
            }
            self.shared.record().event(record::Event::Chunked {
                pivots: spent.pivots(),
            });
            let effort = effort.chunked(spent.pivots());
            let reached = match &chunked {
                chunk::Chunked::Unfinished(Some(safe)) => {
                    reached.into_iter().chain(objective.bound(safe)).max()
                }
                chunk::Chunked::Unfinished(None)
                | chunk::Chunked::Optimal { .. }
                | chunk::Chunked::Ended
                | chunk::Chunked::Faulted => reached,
            };
            let carried = holdout::Carried::of(self.lp);
            let scans = holdout.scans(self.lp, spent.pivots());

            match chunked {
                chunk::Chunked::Unfinished(_) if spent.pivots() < left => {
                    let (holdout, read) = holdout.unfinished(
                        self.lp,
                        spent.work().add(asked),
                        reached.and_then(value::Value::integral),
                    );
                    let reading = self.context.weights().touched(read);
                    if read > 0 {
                        self.shared
                            .count(tally::Tally::scan(read).add(tally::Tally::opened(reading)));
                    }
                    // The full LP goes on warm from here: loading rows keeps the engine and its mark.
                    let (holdout, boxes, restored) = match holdout.falls_back() {
                        true => Rooting::<S, A>::restore(self.lp, holdout, boxes, self.context)?,
                        false => (Box::new(holdout), boxes, work::Units::new(0)),
                    };
                    Ok((
                        opening::Phase::Solving {
                            boxes: Box::new(boxes),
                            effort,
                            reached,
                            stretch: record::Stretch::idle(),
                            holdout,
                            pending,
                        },
                        spent.work().add(asked).add(reading).add(restored),
                        None,
                        None,
                    ))
                }
                chunk::Chunked::Optimal { vertex, bound } if scans => {
                    tracing::debug!(
                        target: "holdout",
                        level = level.get(),
                        pivots = effort.pivots(),
                        held = self.lp.formulation().held().len(),
                        "optimal"
                    );
                    let proved = objective.bound(&bound);
                    let holdout = holdout.optimal(
                        &vertex,
                        spent.work(),
                        proved.and_then(value::Value::integral),
                    );
                    if carried == holdout::Carried::Held {
                        return Ok((
                            opening::Phase::Solving {
                                boxes: Box::new(boxes),
                                effort,
                                reached,
                                stretch: record::Stretch::idle(),
                                holdout: Box::new(holdout),
                                pending: pending::Pending::No,
                            },
                            spent.work(),
                            None,
                            None,
                        ));
                    }
                    // No switch holds a row, so this is the LP of the problem less the rows it was
                    // built without: its bound holds for the root whatever a load leads to, and the
                    // scan's first step runs here, so a point it finds clean in that step goes on in
                    // the action that reached it, as an optimum with no row held does.
                    let reached = reached.into_iter().chain(proved).max();
                    let (holdout, boxes, read) =
                        holdout.read(self.lp, self.shared, self.context, boxes)?;
                    if !holdout.clean() {
                        return Ok((
                            opening::Phase::Solving {
                                boxes: Box::new(boxes),
                                effort,
                                reached,
                                stretch: record::Stretch::idle(),
                                holdout: Box::new(holdout),
                                pending: pending::Pending::No,
                            },
                            spent.work().add(read),
                            None,
                            None,
                        ));
                    }
                    let (next, work, lent, pre_cut_bound) = self.finish(asking::Finished {
                        objective,
                        position,
                        chunk,
                        boxes,
                        effort,
                        vertex,
                        bound,
                        left,
                    })?;
                    Ok((next, spent.work().add(read).add(work), lent, pre_cut_bound))
                }
                chunk::Chunked::Faulted if carried == holdout::Carried::Held => {
                    let (holdout, boxes, work) =
                        Rooting::<S, A>::restore(self.lp, *holdout, boxes, self.context)?;
                    Ok((
                        opening::Phase::Solving {
                            boxes: Box::new(boxes),
                            effort,
                            reached,
                            stretch: record::Stretch::idle(),
                            holdout,
                            pending: pending::Pending::No,
                        },
                        spent.work().add(work),
                        None,
                        None,
                    ))
                }
                chunk::Chunked::Optimal { vertex, bound } => {
                    let (next, work, lent, pre_cut_bound) = self.finish(asking::Finished {
                        objective,
                        position,
                        chunk,
                        boxes,
                        effort,
                        vertex,
                        bound,
                        left,
                    })?;
                    Ok((next, spent.work().add(work), lent, pre_cut_bound))
                }
                chunk::Chunked::Unfinished(_) | chunk::Chunked::Ended | chunk::Chunked::Faulted => {
                    let (_, _, work) =
                        Rooting::<S, A>::restore(self.lp, *holdout, boxes, self.context)?;
                    Ok((
                        opening::Phase::Open(opening::Opening::open(
                            self.lp,
                            asking::Open {
                                level,
                                position,
                                objective,
                                reached,
                                chunk: *chunk,
                                separators: None,
                                local: local::Local::default(),
                            },
                        )),
                        spent.work().add(asked).add(work).add(learnt),
                        None,
                        None,
                    ))
                }
            }
        }
    }

    struct SolveInput<'a> {
        objective: &'a objective::Objective,
        position: level::Position,
        chunk: &'a mut chunk::Chunk,
        boxes: boxes::Boxes,
        effort: record::Effort,
        reached: Option<value::Value>,
        left: u64,
        holdout: Box<holdout::Holdout>,
    }
}

use milp_core::control::{self, tally, work};
use milp_core::cut::round::preparation;
use milp_core::cut::{pool, round};
use milp_core::invariant;
use milp_core::lp::structure::classified;
use milp_core::lp::{self, boxes, chunk, objective};
use milp_core::model::{level, value};
use milp_core::space::{point, record, shared, start as core_start};

use crate::conflict;
use crate::node::{pending, start};
use crate::tree::{self, context, holdout, lowered, pump};

// A level's root across slices, one action per call, in a fixed order: its LP in chunks, one
// rounding dive from its first optimum, the cut loop, then the tree, whose root node starts from
// the loop's optimal basis. The order never depends on the budget, and the dive runs in the
// action that finishes the LP, so every budget that finishes the root LP also gets the dive's
// incumbent. Nothing inside it reads the budget left, the cut loop's tableau pass included, so a
// smaller budget's actions begin a larger one's; the loop reads the work its LP's and its
// preparation's actions took, summed here.
pub(crate) struct Opening {
    spec: OpeningSpec,
    state: OpeningState,
    pump: PumpState,
    artifacts: OpeningArtifacts,
}

// Where a level's root stands: its LP solving in chunks, with what they took so far, the highest
// bound an unfinished chunk proved, the span its chunks run in, where the held-out row family
// stands and whether the last chunk's bound waits to be asked; the cut loop's rows read at its
// first optimum, in steps; the cut loop; or the tree, open.
pub(crate) enum Phase {
    Solving {
        boxes: Box<boxes::Boxes>,
        effort: record::Effort,
        reached: Option<value::Value>,
        stretch: record::Stretch,
        holdout: Box<holdout::Holdout>,
        pending: pending::Pending,
    },
    Reading(Box<preparation::Preparation>),
    Cutting(Box<round::Round>),
    Open(Box<tree::Tree>),
}

// Immutable per-level configuration carried throughout root opening.
pub(super) struct OpeningSpec {
    pub(super) level: level::Id,
    pub(super) position: level::Position,
    pub(super) objective: objective::Objective,
    pub(super) cap: u64,
    pub(super) earlier: asking::Earlier,
}

impl Opening {
    // Caps the level at the incumbent and activates its objective; the engine already holds
    // every limit, and `boxes` were read under them. Rows the last level left held out stay
    // held, of the `vub_rows` variable upper bound rows its switch read. `earlier` names the cut
    // rows the level before appended, for the root's measurement. Beside the opening, the entries
    // the cap's lowering read.
    pub(crate) fn new<A: lowered::Lowered>(
        lp: &mut lp::NodeLp,
        shared: &impl shared::Shared,
        objective: objective::Objective,
        boxes: boxes::Boxes,
        context: context::Context<'_, A>,
        vub_rows: holdout::Count,
        earlier: asking::Earlier,
    ) -> Result<(Opening, u64), invariant::Error> {
        let holdout = holdout::Holdout::new(
            context.settings().lp.holdout,
            lp,
            vub_rows,
            shared.value().and_then(value::Value::integral),
        );
        // A grid the check could not certify is counted, never charged; the cutoff keeps its margin.
        if objective.certified() == objective::Certified::No {
            tracing::debug!(state = "unchecked", "conflict_grid");
        }
        let mut lowered = 0_u64;
        let admitted = context
            .settings()
            .propagation
            .cutoff
            .admits(lp.formulation(), objective.level());
        if let Some(value) = shared
            .value()
            .and_then(value::Value::integral)
            .filter(|_| admitted)
        {
            let effect = context.domain().cap(objective.level(), value)?;
            lowered = effect.read();
            lp.cap(objective.level(), &effect)?;
        }
        lp.engine_mut()
            .activate(objective.id())
            .map_err(|error| invariant::Error::engine(&"search::opening::new", &error))?;
        let opening = Opening {
            spec: OpeningSpec {
                level: shared.level().id(),
                position: shared.level().position(),
                cap: u64::from(context.settings().cap(start::Start::root(lp.formulation()))),
                objective,
                earlier,
            },
            state: OpeningState {
                chunk: chunk::Chunk::new(lp, context.weights()),
                fixed: 0,
                phase: Phase::Solving {
                    boxes: Box::new(boxes),
                    effort: record::Effort::default(),
                    reached: None,
                    stretch: record::Stretch::idle(),
                    holdout: Box::new(holdout),
                    pending: pending::Pending::No,
                },
                classified: classified::Classified::default(),
                pre_cut_bound: None,
            },
            pump: PumpState {
                before: work::Units::new(0),
                solved: work::Units::new(0),
                turn: pump::Turn::Owed,
            },
            artifacts: OpeningArtifacts {
                held: None,
                vub_rows,
                rooted: None,
                lent: None,
            },
        };

        Ok((opening, lowered))
    }

    // The mark the level is undone to, once a switch replaced the engine it was taken on;
    // taken once.
    pub(crate) fn take_held(&mut self) -> Option<lp::Mark> {
        self.artifacts.held.take()
    }

    // The variable upper bound rows the last switch read, for the next level's opening.
    pub(crate) fn vub_rows(&self) -> holdout::Count {
        self.artifacts.vub_rows
    }

    pub(crate) fn level(&self) -> level::Id {
        self.spec.level
    }

    pub(crate) fn objective(&self) -> &objective::Objective {
        &self.spec.objective
    }

    // The basis the engine stood at once the root LP first finished, in the problem's ids,
    // which only a caller starting a related problem reads.
    pub(crate) fn rooted(&self) -> Option<&core_start::Start> {
        self.artifacts.rooted.as_ref()
    }

    // The point the root LP first finished at, in the problem's column order, where the settings
    // lend it; only the passes that steer by a point read it.
    pub(crate) fn lent(&self) -> Option<&point::Relaxed> {
        self.artifacts.lent.as_ref()
    }

    pub(crate) fn phase(&self) -> &Phase {
        &self.state.phase
    }

    pub(crate) fn phase_mut(&mut self) -> &mut Phase {
        &mut self.state.phase
    }

    pub(crate) fn root_cuts_settled(&self) -> bool {
        match &self.state.phase {
            Phase::Cutting(round) => round.rounds() >= 1 && !round.midway(),
            Phase::Open(_) => true,
            Phase::Solving { .. } | Phase::Reading(_) => false,
        }
    }

    pub(crate) fn root_lp_ticks(&self) -> work::Units {
        self.pump.solved
    }

    pub(crate) fn root_chunk(&self) -> chunk::Chunk {
        self.state.chunk
    }

    pub(crate) fn sprint_seed(
        &self,
        lp: &lp::NodeLp,
    ) -> Option<(lp::vertex::Vertex, point::Relaxed)> {
        let map = lp.formulation().map();
        let relaxed = match &self.state.phase {
            Phase::Cutting(round) if round.rounds() >= 1 && !round.midway() => {
                self.artifacts.lent.clone()?
            }
            Phase::Open(tree) => tree
                .root()
                .point()
                .cloned()
                .or_else(|| self.artifacts.lent.clone())?,
            Phase::Solving { .. } | Phase::Reading(_) | Phase::Cutting(_) => return None,
        };
        let mut slots = vec![0.0_f64; map.count()];
        for (column, _) in map.columns() {
            if let (Some(slot), Some(val)) = (
                slots.get_mut(column.slot()),
                relaxed.value(column.problem()),
            ) {
                *slot = val;
            }
        }

        Some((lp::vertex::Vertex::new(slots), relaxed))
    }

    // Whether the root LP's last chunk left a bound to be asked.
    pub(crate) fn pending(&self) -> pending::Pending {
        match &self.state.phase {
            Phase::Solving { pending, .. } => *pending,
            Phase::Reading(_) | Phase::Cutting(_) | Phase::Open(_) => pending::Pending::No,
        }
    }

    // One action of the opening and what it took; nothing once the tree is open. Only the cut
    // loop's actions set work aside from scheduling.
    pub(crate) fn advance<S, A>(
        self,
        lp: &mut lp::NodeLp,
        pool: &mut pool::CutPool,
        shared: &mut S,
        context: context::Context<'_, A>,
        analyzer: Option<&mut conflict::Analyzer>,
    ) -> Result<(Opening, round::Taken), invariant::Error>
    where
        S: shared::Shared<Witness = A::Witness>,
        A: lowered::Lowered,
    {
        let was_open = matches!(self.state.phase, Phase::Open(_));
        // The pump takes an action of its own at its seat: once the root LP has finished under
        // the variant seat, at the end of each cut round from the first, the first time it is due.
        let seated = match &self.state.phase {
            Phase::Reading(_) => context.settings().level.pump.seat == pump::Seat::RootLp,
            Phase::Cutting(round) => round.rounds() >= 1 && !round.midway(),
            Phase::Solving { .. } | Phase::Open(_) => false,
        };
        if self.pump.turn == pump::Turn::Owed && seated && pump::Pump::due(&context, shared) {
            let (pumped, work) =
                pump::Pump::new(lp, shared, context, &self.spec.objective, self.pump.solved).run();
            pumped?;
            return Ok((
                Opening {
                    pump: PumpState {
                        turn: pump::Turn::Given,
                        ..self.pump
                    },
                    ..self
                },
                round::Taken::seen(work),
            ));
        }
        let Opening {
            spec,
            mut state,
            pump,
            mut artifacts,
        } = self;
        let solving = matches!(state.phase, Phase::Solving { .. });
        let none = round::Taken::seen(work::Units::new(0));

        let (fixed, phase, taken) = match state.phase {
            Phase::Solving {
                boxes,
                effort,
                reached,
                stretch,
                holdout,
                pending,
            } => {
                artifacts.vub_rows = artifacts.vub_rows.max(holdout.vub_rows());
                let advanced = rooting::Rooting::new(lp, shared, context, analyzer, spec.earlier)
                    .advance(rooting::Advance {
                    spec: &spec,
                    chunk: &mut state.chunk,
                    fixed: state.fixed,
                    classified: &mut state.classified,
                    solving: rooting::SolvingState {
                        boxes: *boxes,
                        effort,
                        reached,
                        pending,
                        stretch,
                        holdout,
                    },
                })?;
                match &advanced.phase {
                    Phase::Solving { holdout, .. } => {
                        artifacts.vub_rows = artifacts.vub_rows.max(holdout.vub_rows());
                    }
                    Phase::Reading(_) | Phase::Cutting(_) | Phase::Open(_) => {
                        artifacts.rooted = lp.basis();
                    }
                }
                artifacts.held = advanced.held.or(artifacts.held);
                artifacts.lent = advanced.lent.or(artifacts.lent);
                state.pre_cut_bound = advanced.pre_cut_bound.or(state.pre_cut_bound);
                (
                    advanced.fixed,
                    advanced.phase,
                    round::Taken::seen(advanced.work),
                )
            }
            Phase::Reading(preparation) => {
                if context
                    .cuts()
                    .settings()
                    .work_cap
                    .exceeded(preparation.spent(), pump.solved)
                {
                    let bound = preparation.into_bound();
                    let tree = Opening::open(
                        lp,
                        asking::Open {
                            level: spec.level,
                            position: spec.position,
                            objective: &spec.objective,
                            reached: spec.objective.bound(&bound),
                            chunk: state.chunk,
                            separators: None,
                            local: milp_core::cut::local::Local::default(),
                        },
                    );
                    (state.fixed, Phase::Open(tree), none)
                } else {
                    // The rows the separators read are classed here, after the root LP, in actions
                    // of about a grain, each charged for what it read, all under the structure pass.
                    let span = tracing::debug_span!(
                        "structure",
                        point = control::Point::StructurePass.name(),
                        work = tracing::field::Empty,
                        separated = tracing::field::Empty,
                    );
                    let _entered = span.enter();
                    let cap = context.settings().cap(start::Start::root(lp.formulation()));
                    let preparation::Advanced {
                        prepared,
                        tally: read,
                        work,
                    } = preparation.advance(round::preparation::Advance {
                        lp,
                        cap,
                        source: context.domain(),
                        context: context.cuts(),
                        rooted: pump.before,
                        classified: &mut state.classified,
                        pacing: context.grain(),
                        job: shared.job(),
                    });
                    shared.count(read);
                    shared.count(tally::Tally::opened(work));
                    span.record("work", work.get());
                    span.record("separated", read.separated());
                    let phase = match prepared {
                        preparation::Prepared::Going(preparation) => Phase::Reading(preparation),
                        preparation::Prepared::Ready(round) => {
                            Phase::Cutting(Box::new(round.with_lp_rooted(pump.solved)))
                        }
                    };
                    (state.fixed, phase, round::Taken::seen(work))
                }
            }
            Phase::Cutting(mut round) => {
                let (advanced, taken) = round.advance(
                    lp,
                    pool,
                    &spec.objective,
                    &mut state.chunk,
                    shared,
                    context.cuts(),
                )?;
                #[cfg(debug_assertions)]
                Incumbent::check(&round, lp, &*shared, context.domain());
                let phase = match advanced {
                    round::Advanced::Continuing => Phase::Cutting(round),
                    round::Advanced::Ended(harvest) if harvest.is_empty() => {
                        let tree = Opening::empty(spec.level, spec.position, lp, state.chunk);
                        Phase::Open(tree)
                    }
                    round::Advanced::Ended(harvest) => {
                        #[cfg(feature = "testing")]
                        milp_core::cut::record::Record::keep(
                            &lp.formulation().shared(),
                            shared.held(),
                        );
                        let root_cut_progress = match (state.pre_cut_bound, harvest.bound()) {
                            (Some(pre), Some(post)) if post > pre => {
                                tree::RootCutProgress::Improved
                            }
                            (None, Some(_)) => tree::RootCutProgress::Improved,
                            _ => tree::RootCutProgress::Stalled,
                        };
                        let local = Opening::local(lp, context.cuts().settings());
                        let mut tree = Opening::open(
                            lp,
                            asking::Open {
                                level: spec.level,
                                position: spec.position,
                                objective: &spec.objective,
                                reached: harvest.bound(),
                                chunk: state.chunk,
                                separators: Some(Box::new(round.into_separators())),
                                local,
                            },
                        );
                        tree.set_root_cut_progress(root_cut_progress);
                        Phase::Open(tree)
                    }
                };
                (state.fixed, phase, taken)
            }
            Phase::Open(tree) => (state.fixed, Phase::Open(tree), none),
        };

        let solved = match solving {
            true => pump.solved.add(taken.work()),
            false => pump.solved,
        };
        // A tree opened with the turn still owed takes it to its root's first settle.
        let mut phase = phase;
        if !was_open && let Phase::Open(ref mut tree) = phase {
            tree.init_effort(context.settings().effort, solved);
            tree.observe_progress(shared.value());
        }
        let turn = match (&mut phase, pump.turn) {
            (Phase::Open(tree), pump::Turn::Owed) => {
                tree.owe(solved);
                pump::Turn::Given
            }
            (_, turn) => turn,
        };
        // The work the root took before its cut loop, which the loop reads.
        let before = match phase {
            Phase::Solving { .. } | Phase::Reading(_) => pump.before.add(taken.work()),
            Phase::Cutting(_) | Phase::Open(_) => pump.before,
        };
        // A switch or a row loaded back renumbers the engine's rows, the held row of the level's
        // objective among them.
        let objective = lp
            .formulation()
            .objective(spec.level)
            .cloned()
            .unwrap_or(spec.objective);

        Ok((
            Opening {
                spec: OpeningSpec { objective, ..spec },
                state: OpeningState {
                    fixed,
                    phase,
                    ..state
                },
                pump: PumpState {
                    before,
                    solved,
                    turn,
                },
                artifacts,
            },
            taken,
        ))
    }
}

struct OpeningState {
    chunk: chunk::Chunk,
    fixed: usize,
    phase: Phase,
    classified: classified::Classified,
    pre_cut_bound: Option<value::Value>,
}

struct PumpState {
    before: work::Units,
    // The work the root LP's own actions took, which sizes the pump, and whether the level still
    // owes the pump its turn.
    solved: work::Units,
    turn: pump::Turn,
}

struct OpeningArtifacts {
    held: Option<lp::Mark>,
    vub_rows: holdout::Count,
    rooted: Option<core_start::Start>,
    // The point the root LP first finished at, in the problem's column order, kept only where the
    // settings lend it before the tree opens.
    lent: Option<point::Relaxed>,
}

// The incumbent, mapped into the node LP's columns, meets every implied-bound row of every level
// the round chose.
#[cfg(debug_assertions)]
#[derive(Clone, Copy, Debug)]
struct Incumbent;

#[cfg(debug_assertions)]
impl Incumbent {
    fn check<S: shared::Shared>(
        round: &round::Round,
        lp: &lp::NodeLp,
        shared: &S,
        space: &impl milp_core::space::Space,
    ) {
        if round.implied().is_empty() {
            return;
        }
        let Some(point) = shared
            .incumbent()
            .and_then(|incumbent| space.exact_inward(incumbent.point().clone()))
        else {
            return;
        };
        let map = lp.formulation().map();
        let mut values: Vec<Option<i64>> = vec![None; map.count()];
        for (slot, value) in point.values().iter().enumerate() {
            let column = u32::try_from(slot)
                .ok()
                .and_then(|slot| map.column(milp_core::model::column::Id::new(slot)));
            if let Some(entry) = column.and_then(|column| values.get_mut(column.slot())) {
                *entry = Some(*value);
            }
        }
        for cut in round.implied() {
            debug_assert!(
                Incumbent::meets(cut, lp, &values),
                "the implied-bound row {cut:?} cuts off the incumbent"
            );
        }
    }

    // Integral points only claim integer columns; continuous columns hold rounded placeholders
    // while their exact rational completion lies inside the node LP's base box.
    fn meets(cut: &milp_core::cut::Cut, lp: &lp::NodeLp, values: &[Option<i64>]) -> bool {
        let map = lp.formulation().map();
        let activity = cut.terms().iter().try_fold(0_i128, |sum, (id, a)| {
            let term = match map.integrality(*id)? {
                milp_core::model::column::Integrality::Integer => {
                    let value = values.get(id.slot()).copied().flatten()?;
                    i128::from(*a).checked_mul(i128::from(value))?
                }
                milp_core::model::column::Integrality::Continuous => {
                    let (lower, upper) = lp.trail().base_sides(*id)?;
                    let side = match *a >= 0 {
                        true => lower,
                        false => upper,
                    };
                    let milp_core::model::column::Side::Finite(bound) = side else {
                        return None;
                    };
                    i128::from(*a).checked_mul(i128::from(bound))?
                }
            };
            sum.checked_add(term)
        });

        activity.is_none_or(|activity| activity <= i128::from(cut.upper()))
    }
}

#[cfg(all(test, debug_assertions))]
mod tests {
    use std::sync::Arc;

    use milp_core::cut;
    use milp_core::cut::exact;
    use milp_core::lp::{self, boxes, formulation};
    use milp_core::model::row as core_row;
    use milp_core::model::{builder, column, level};
    use milp_simplex::{column as engine_column, row as engine_row};

    use crate::tree::opening;

    fn two_column_lp(x_integrality: column::Integrality) -> Option<lp::NodeLp> {
        let mut model = builder::Builder::new();
        let y = model
            .column(
                engine_column::Bounds::new(0, 1).ok()?,
                column::Integrality::Integer,
            )
            .ok()?;
        let x = model
            .column(engine_column::Bounds::new(1242, 1380).ok()?, x_integrality)
            .ok()?;
        model
            .row(
                vec![(y, 1), (x, 1)],
                engine_row::Range::AtLeast(1242),
                core_row::Origin::Model(core_row::Tag::new(1)),
            )
            .ok()?;
        let objective = model.objective(vec![(y, 1)]).ok()?;
        model
            .level(level::Level::new(
                objective,
                0,
                None,
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .ok()?;
        let form = formulation::Formulation::new(Arc::new(model.build())).ok()?;

        Some(lp::NodeLp::new(form))
    }

    #[test]
    fn continuous_implied_cut_uses_base_box_and_integer_uses_exact_point() {
        let continuous_lp = two_column_lp(column::Integrality::Continuous);
        assert!(continuous_lp.is_some());
        let Some(continuous_lp) = continuous_lp else {
            return;
        };
        let boxes = boxes::Boxes::read(&continuous_lp, &[]);
        assert!(boxes.is_some());
        let Some(boxes) = boxes else {
            return;
        };
        let map = continuous_lp.formulation().map();
        let mapped = (
            map.column(column::Id::new(0)),
            map.column(column::Id::new(1)),
        );
        assert!(mapped.0.is_some() && mapped.1.is_some());
        let (Some(y), Some(x)) = mapped else {
            return;
        };
        let valid_mixed = exact::Derivation::new([(y, -171_531), (x, 10_000)], 13_628_469)
            .and_then(|d| d.cut(cut::Family::Implied, map, &boxes));
        let invalid_mixed = exact::Derivation::new([(y, -171_531), (x, 10_000)], 12_000_000)
            .and_then(|d| d.cut(cut::Family::Implied, map, &boxes));
        assert!(valid_mixed.is_some() && invalid_mixed.is_some());
        let (Some(valid_mixed), Some(invalid_mixed)) = (valid_mixed, invalid_mixed) else {
            return;
        };
        let mut values = vec![None; map.count()];
        if let Some(slot) = values.get_mut(y.slot()) {
            *slot = Some(0);
        }
        if let Some(slot) = values.get_mut(x.slot()) {
            *slot = Some(1363);
        }

        // With y = 0 and x = 1362.8469 (rounded to placeholder 1363), the valid continuous cut
        // holds over x in [1242, 1380], while an invalid cap below x's lower bound fails.
        assert!(opening::Incumbent::meets(
            &valid_mixed,
            &continuous_lp,
            &values
        ));
        assert!(!opening::Incumbent::meets(
            &invalid_mixed,
            &continuous_lp,
            &values
        ));

        let Some(integer_lp) = two_column_lp(column::Integrality::Integer) else {
            return;
        };
        let Some(int_boxes) = boxes::Boxes::read(&integer_lp, &[]) else {
            return;
        };
        let int_map = integer_lp.formulation().map();
        let (Some(iy), Some(ix)) = (
            int_map.column(column::Id::new(0)),
            int_map.column(column::Id::new(1)),
        ) else {
            return;
        };
        let Some(integer_cut) = exact::Derivation::new([(iy, -171_531), (ix, 10_000)], 13_628_469)
            .and_then(|d| d.cut(cut::Family::Implied, int_map, &int_boxes))
        else {
            return;
        };
        let mut int_values = vec![None; int_map.count()];
        if let Some(slot) = int_values.get_mut(iy.slot()) {
            *slot = Some(0);
        }
        if let Some(slot) = int_values.get_mut(ix.slot()) {
            *slot = Some(1363);
        }
        assert!(!opening::Incumbent::meets(
            &integer_cut,
            &integer_lp,
            &int_values
        ));
        if let Some(slot) = int_values.get_mut(ix.slot()) {
            *slot = Some(1362);
        }
        assert!(opening::Incumbent::meets(
            &integer_cut,
            &integer_lp,
            &int_values
        ));
    }
}
