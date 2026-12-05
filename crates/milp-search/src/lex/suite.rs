//! Unified post-member heuristic and polish pass coordinator for a single case.

use milp_core::certificate::proof;
use milp_core::control::{self, job, work};
use milp_core::invariant;
use milp_core::model::{level, value};
use milp_core::space::{self, acceptor, hold, solution};

use crate::ledger::{self, kept};
use crate::lex::{self, polished, post};
use crate::member::{
    self, coverdrop, guided_repair, improve, neighbourhood, opendrop, polish, rescue, seed, share,
    steered,
};
use crate::portfolio::method;
use crate::state;

pub(crate) struct SuitePasses<'p, A: acceptor::Acceptor, D: ledger::Hook> {
    pub(crate) seed: seed::Seed<'p, A>,
    pub(crate) improve: improve::Improve<'p, A>,
    pub(crate) coverdrop: coverdrop::CoverDrop<'p, A>,
    pub(crate) steered: Option<steered::Steered<'p, A>>,
    pub(crate) guided_repair: Option<guided_repair::GuidedRepair<'p, A>>,
    pub(crate) opendrop: Option<opendrop::OpenDrop<'p, A>>,
    pub(crate) neighbourhood: Option<Box<dyn neighbourhood::Polish<kept::Kept<D>> + 'p>>,
    pub(crate) rescue: Option<Box<dyn rescue::Polish<D> + 'p>>,
}

pub(crate) struct SuiteConfig {
    pub(crate) order: Vec<member::SteerKind>,
    pub(crate) passes: polish::Settings,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct PolishContext {
    pub(crate) opened_at: work::Units,
    pub(crate) inherited: Option<value::Value>,
    pub(crate) origin: steered::IncumbentOrigin,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct PolishBudget {
    pub(crate) left: work::Units,
    pub(crate) beyond: work::Units,
}

// Unified post-member heuristic and polish coordinator for one case: owns the passes, shared
// problem layout, steering preference order, pass settings, and optional post-schedule polish
// runner.
pub(crate) struct Suite<'p, A: acceptor::Acceptor, D: ledger::Hook> {
    passes: SuitePasses<'p, A, D>,
    share: share::Share,
    config: SuiteConfig,
    post_polish: Option<post::Runner<'p, A>>,
}

impl<'p, A, D> Suite<'p, A, D>
where
    A: acceptor::Acceptor + hold::HoldLowering + space::Space,
    D: ledger::Hook<Witness = A::Witness>,
{
    // With the drop pass given, the move notes where it leaves the incumbent, for the pass to
    // start there.
    pub(crate) fn new(mut passes: SuitePasses<'p, A, D>, config: SuiteConfig) -> Suite<'p, A, D> {
        if passes.opendrop.is_some() {
            passes.coverdrop = passes.coverdrop.leaves();
        }

        Suite {
            passes,
            share: share::Share::default(),
            config,
            post_polish: None,
        }
    }

    pub(crate) fn with_post_polish(self, runner: Option<post::Runner<'p, A>>) -> Suite<'p, A, D> {
        Suite {
            post_polish: runner,
            ..self
        }
    }

    pub(crate) fn with_guided_repair(
        self,
        guided_repair: Option<guided_repair::GuidedRepair<'p, A>>,
    ) -> Suite<'p, A, D> {
        Suite {
            passes: SuitePasses {
                guided_repair,
                ..self.passes
            },
            ..self
        }
    }

    pub(crate) fn with_rescue(
        self,
        rescue: Option<Box<dyn rescue::Polish<D> + 'p>>,
    ) -> Suite<'p, A, D> {
        Suite {
            passes: SuitePasses {
                rescue,
                ..self.passes
            },
            ..self
        }
    }

    pub(crate) fn has_post_polish(&self) -> bool {
        self.post_polish.is_some()
    }

    pub(crate) fn has_rescue(&self) -> bool {
        self.passes.rescue.is_some()
    }

    pub(crate) fn post_polish(
        &mut self,
        state: &mut state::MipState<kept::Kept<D>>,
        first_open: usize,
        open_rules: &[(level::Id, level::Rule)],
        budget: work::Units,
    ) -> Result<Option<Vec<value::Value>>, invariant::Error> {
        let Some(runner) = self.post_polish.as_mut() else {
            return Ok(None);
        };

        runner.run(state, first_open, open_rules, budget)
    }

    pub(crate) fn probe(
        &mut self,
        state: &mut state::MipState<kept::Kept<D>>,
        left: work::Units,
        bound: Option<proof::Proven>,
        offer: member::ProbeOffer,
        then: Option<level::Id>,
    ) -> Result<(work::Units, member::Trial), invariant::Error> {
        self.passes.seed.probe(state, left, bound, offer, then)
    }

    pub(crate) fn seed(
        &mut self,
        state: &mut state::MipState<kept::Kept<D>>,
        left: work::Units,
    ) -> Result<work::Units, invariant::Error> {
        self.passes.seed.seed(state, left)
    }

    pub(crate) fn release(
        &mut self,
        state: &mut state::MipState<kept::Kept<D>>,
    ) -> Result<(), invariant::Error> {
        self.passes.seed.release(state)
    }

    // Runs the post-member polish passes after a level's members and any rescue seed finish,
    // returning the work spent.
    pub(crate) fn polish(
        &mut self,
        state: &mut state::MipState<kept::Kept<D>>,
        lent: &[member::Steer],
        context: PolishContext,
        budget: PolishBudget,
    ) -> Result<polished::Polished, invariant::Error> {
        let steer = self
            .config
            .order
            .iter()
            .find_map(|kind| lent.iter().find(|steer| steer.kind() == *kind))
            .cloned();
        let draw = self.config.passes.draw;
        let mut drawing = lex::Drawing::new(
            draw,
            draw.gate.admits(state, context.opened_at),
            budget.beyond,
        );
        let first = Some(polish::Part::First);
        let mut spent = work::Units::new(0);
        if let Some(guided) = self.passes.guided_repair.as_mut()
            && !Suite::<A, D>::halted(state)
            && state.domain().collected().is_none()
        {
            let level_spent = state.spent().less(context.opened_at);
            let guided_spent = guided.polish(state, steer.as_ref(), level_spent)?;
            spent = spent.add(guided_spent);
        }
        if self.config.passes.order == polish::Order::Move {
            let room = Suite::<A, D>::room(state, drawing.room(first));
            let moved =
                self.passes
                    .coverdrop
                    .polish(state, &mut self.share, steer.as_ref(), room)?;
            spent = spent.add(drawing.spend(room, moved));
        }
        let room = Suite::<A, D>::room(state, drawing.room(first));
        let improved = self.passes.improve.polish(state, &mut self.share, room)?;
        spent = spent.add(drawing.spend(room, improved));
        let room = Suite::<A, D>::room(state, drawing.room(Some(polish::Part::Rival)));
        let (seeded, rivals) = self.passes.seed.improve(state, room)?;
        spent = spent.add(drawing.spend(room, seeded));
        for found in rivals {
            spent = spent.add(self.rival(
                state,
                found,
                RivalCall {
                    from: "rival",
                    steer: steer.as_ref(),
                    by: method::Kind::Construction,
                    part: Some(polish::Part::Rival),
                },
                &mut drawing,
            )?);
        }
        if self.config.passes.order == polish::Order::Improve {
            let room = Suite::<A, D>::room(state, drawing.room(first));
            let moved =
                self.passes
                    .coverdrop
                    .polish(state, &mut self.share, steer.as_ref(), room)?;
            spent = spent.add(drawing.spend(room, moved));
        }
        let moved = state.value();
        let opened = state.spent().less(context.opened_at);
        // On a level with no incumbent the steered constructions are what may still give it one,
        // so, like the seed, they run outside the allowance there; so they do on a level whose
        // incumbent their gate reads as none.
        let unheld = self
            .passes
            .steered
            .as_ref()
            .map_or(moved.is_none(), |steered| {
                steered.unheld(state, context.origin)
            });
        let stopped = Suite::<A, D>::halted(state);
        let steered_outcome = match self.passes.steered.as_mut().filter(|_| !stopped) {
            Some(steered) => Some(steered.polish(
                state,
                &mut self.share,
                lent,
                steered::PolishContext {
                    spent: opened,
                    inherited: context.inherited,
                    origin: context.origin,
                },
                steered::PolishBudget {
                    left: budget.left,
                    beyond: match unheld {
                        true => work::Units::new(u64::MAX),
                        false => budget.beyond.less(drawing.used()),
                    },
                },
            )?),
            None => None,
        };
        let finish = |made: polished::Polished,
                      spent: work::Units,
                      drawing: &lex::Drawing,
                      searched: work::Units| {
            made.add(polished::Polished::new(
                work::Units::new(0),
                spent.less(drawing.drawn()),
            ))
            .add(polished::Polished::drawing(drawing.drawn()))
            .add(polished::Polished::drawing(searched))
        };
        let (made, steered_exhausted) = match steered_outcome {
            Some(steered_res) => {
                // What they drew on a held level is gone from the allowance for the passes after.
                if !unheld {
                    drawing.took(steered_res.made.drawn());
                }
                let exhausted = !unheld && steered_res.outcome.is_exhausted_past();
                if exhausted {
                    let made = steered_res.made;
                    return Ok(finish(made, spent, &drawing, work::Units::new(0)));
                }
                // The best point comes first; only it is improved and moved.
                let mut ranked = steered_res.solutions.into_iter();
                if let Some(best) = ranked.next() {
                    spent = spent.add(self.rival(
                        state,
                        best,
                        RivalCall {
                            from: "steered",
                            steer: steer.as_ref(),
                            by: method::Kind::Improvement,
                            part: (!unheld).then_some(polish::Part::First),
                        },
                        &mut drawing,
                    )?);
                }
                for other in ranked {
                    member::Rival::new(other, method::Kind::Improvement).offer(state);
                }
                (steered_res.made, exhausted)
            }
            None => (polished::Polished::default(), false),
        };
        let made = match unheld {
            true => polished::Polished::new(made.within(), made.past()),
            false => made,
        };
        if steered_exhausted {
            return Ok(finish(made, spent, &drawing, work::Units::new(0)));
        }
        if self.passes.opendrop.is_some() {
            let room = Suite::<A, D>::room(state, drawing.room(first));
            let Some(opendrop) = self.passes.opendrop.as_mut() else {
                return Err(invariant::Error::new(&"suite::polish"));
            };
            let dropped =
                opendrop.finish(state, &mut self.share, &mut self.passes.coverdrop, room)?;
            spent = spent.add(drawing.spend(room, dropped));
        }
        let mut searched = work::Units::new(0);
        let stopped = Suite::<A, D>::halted(state);
        if let Some(neighbourhood) = self.passes.neighbourhood.as_mut().filter(|_| !stopped) {
            let opened = state.spent().less(context.opened_at);
            let neigh_outcome = neighbourhood.polish(
                state,
                steer.as_ref(),
                neighbourhood::Opening {
                    inherited: context.inherited,
                    spent: opened,
                },
                budget.beyond.less(drawing.used()),
            )?;
            let neigh_spent = neigh_outcome.spent();
            drawing.took(neigh_spent);
            searched = searched.add(neigh_spent);
            if neigh_outcome.is_exhausted_past() {
                return Ok(finish(made, spent, &drawing, searched));
            }
        }
        if let Some(rescue) = self
            .passes
            .rescue
            .as_mut()
            .filter(|_| !Suite::<A, D>::halted(state))
        {
            // On a level with no incumbent, feasibility rescue runs outside `budget.beyond`
            // (bounded by its own fixed reading caps and cooperative job limit checks).
            let rescue_unheld = state.value().is_none();
            let rescue_room = match rescue_unheld {
                true => work::Units::new(u64::MAX),
                false => budget.beyond.less(drawing.used()),
            };
            let rescue_outcome = rescue.polish(state, steer.as_ref(), rescue_room)?;
            let rescued = rescue_outcome.spent();
            if rescue_unheld {
                spent = spent.add(rescued);
            } else {
                drawing.took(rescued);
                searched = searched.add(rescued);
            }
            if !rescue_unheld && rescue_outcome.is_exhausted_past() {
                return Ok(finish(made, spent, &drawing, searched));
            }
        }
        if state.value().is_none()
            && state.domain().collected().is_none()
            && self.passes.rescue.is_some()
            && !Suite::<A, D>::halted(state)
            && let Some(neighbourhood) = self.passes.neighbourhood.as_mut()
        {
            let rens_outcome = neighbourhood.rescue_rens(
                state,
                steer.as_ref(),
                budget.beyond.less(drawing.used()),
            )?;
            let rens_spent = rens_outcome.spent();
            drawing.took(rens_spent);
            searched = searched.add(rens_spent);
            if rens_outcome.is_exhausted_past() {
                return Ok(finish(made, spent, &drawing, searched));
            }
        }
        let lowered = match (moved, state.value()) {
            (Some(moved), Some(value)) => value < moved,
            (None, Some(_)) => self.config.passes.first == polish::First::Lowered,
            (None, None) | (Some(_), None) => false,
        };
        // Only where the level held no incumbent at the move and the first one it got counts as
        // lowered may the drop's second run be skipped when it would start where its first did.
        let repeat = match (moved, self.config.passes.first) {
            (None, polish::First::Lowered) => opendrop::Repeat::Skipped,
            (Some(_), _) | (None, polish::First::Unlowered) => opendrop::Repeat::Run,
        };
        if self.config.passes.again != polish::Again::Off && lowered {
            spent = spent.add(self.again(state, steer.as_ref(), repeat, &mut drawing)?);
        }

        Ok(finish(made, spent, &drawing, searched))
    }

    fn again(
        &mut self,
        state: &mut state::MipState<kept::Kept<D>>,
        steer: Option<&member::Steer>,
        repeat: opendrop::Repeat,
        drawing: &mut lex::Drawing,
    ) -> Result<work::Units, invariant::Error> {
        let moves = self.config.passes.again == polish::Again::Improved;
        let part = Some(polish::Part::Again);
        let mut spent = match self.config.passes.order {
            polish::Order::Move if moves => {
                let room = Suite::<A, D>::room(state, drawing.room(part));
                let moved = self
                    .passes
                    .coverdrop
                    .polish(state, &mut self.share, steer, room)?;
                drawing.spend(room, moved)
            }
            polish::Order::Move | polish::Order::Improve => work::Units::new(0),
        };
        let room = Suite::<A, D>::room(state, drawing.room(part));
        let improved = self.passes.improve.polish(state, &mut self.share, room)?;
        spent = spent.add(drawing.spend(room, improved));
        if moves && self.config.passes.order == polish::Order::Improve {
            let room = Suite::<A, D>::room(state, drawing.room(part));
            let moved = self
                .passes
                .coverdrop
                .polish(state, &mut self.share, steer, room)?;
            spent = spent.add(drawing.spend(room, moved));
        }
        if self.passes.opendrop.is_some() {
            let room = Suite::<A, D>::room(state, drawing.room(part));
            let Some(opendrop) = self.passes.opendrop.as_mut() else {
                return Err(invariant::Error::new(&"suite::again"));
            };
            let dropped = opendrop.again(
                state,
                &mut self.share,
                &mut self.passes.coverdrop,
                repeat,
                room,
            )?;
            spent = spent.add(drawing.spend(room, dropped));
        }

        Ok(spent)
    }

    fn halted(state: &state::MipState<kept::Kept<D>>) -> bool {
        state
            .job()
            .is_some_and(|job| job.at(control::Point::Polish) != job::Verdict::Go)
    }

    fn room(
        state: &state::MipState<kept::Kept<D>>,
        room: Option<work::Units>,
    ) -> Option<work::Units> {
        match Suite::<A, D>::halted(state) {
            true => Some(work::Units::new(0)),
            false => room,
        }
    }

    fn rival(
        &mut self,
        state: &mut state::MipState<kept::Kept<D>>,
        found: solution::Solution<A::Witness>,
        call: RivalCall<'_>,
        drawing: &mut lex::Drawing,
    ) -> Result<work::Units, invariant::Error> {
        let room = Suite::<A, D>::room(state, drawing.room(call.part));
        let (improving, improved) =
            self.passes
                .improve
                .polish_from(state, &mut self.share, &found, call.from, room)?;
        let improving = drawing.spend(room, improving);
        let start = improved.as_ref().unwrap_or(&found);
        let room = Suite::<A, D>::room(state, drawing.room(call.part));
        let (moving, moved) = self.passes.coverdrop.polish_from(
            state,
            &mut self.share,
            coverdrop::RivalMove {
                rival: start,
                from: call.from,
                steer: call.steer,
            },
            room,
        )?;
        let moving = drawing.spend(room, moving);
        let raw = match call.from {
            "rival" => "seed",
            _ => call.from,
        };
        // A point the steered constructions hand back from a level with no incumbent is offered
        // first, as they would have offered it, so the points improved and moved from it are then
        // read against it.
        let found = match state.value() {
            Some(_) => Some(found),
            None => {
                let span = tracing::info_span!("polish", pass = raw, from = call.from);
                span.in_scope(|| {
                    state.advancing(method::Kind::Construction);
                    milp_core::space::shared::Shared::offer(state, found);
                });
                None
            }
        };
        for (point, kind, pass) in [
            (moved, method::Kind::Improvement, "move"),
            (improved, method::Kind::Improvement, "improvement"),
            (found, call.by, raw),
        ] {
            if let Some(point) = point {
                let span = tracing::info_span!("polish", pass = pass, from = call.from);
                span.in_scope(|| member::Rival::new(point, kind).offer(state));
            }
        }

        Ok(improving.add(moving))
    }
}

struct RivalCall<'a> {
    from: &'static str,
    steer: Option<&'a member::Steer>,
    by: method::Kind,
    part: Option<polish::Part>,
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use milp_core::certificate::proof;
    use milp_core::control::{net, work};
    use milp_core::invariant;
    use milp_core::model::{builder, column, level, problem, row, value};
    use milp_core::space::{self, acceptor, hold, point, solution};
    use milp_core::testing::lexicographic;
    use milp_simplex::{column as engine_column, row as engine_row};

    use crate::ledger::{self, kept};
    use crate::lex::levels;
    use crate::lex::suite;
    use crate::member::{self, coverdrop, guided_repair, improve, polish, seed, steered};
    use crate::portfolio::method;
    use crate::state;

    #[derive(Clone, Debug)]
    struct TestAcceptor(Arc<problem::MipProblem>);

    impl acceptor::Acceptor for TestAcceptor {
        type Witness = point::Point;

        fn accept(
            &self,
            point: &point::Point,
            _meter: &mut work::Meter,
        ) -> Result<proof::Accepted<point::Point>, acceptor::Refusal> {
            if !lexicographic::Lexicographic::new(&self.0).meets(point) {
                return Err(acceptor::Refusal::new());
            }
            let r = self.rank(point);

            Ok(proof::Accepted::new(point.clone(), r))
        }

        fn rank(&self, witness: &point::Point) -> solution::Rank {
            let levels = lexicographic::Lexicographic::new(&self.0)
                .values(witness)
                .into_iter()
                .map(value::Value::from)
                .collect();

            solution::Rank::new(levels, Vec::new())
        }
    }

    impl hold::HoldLowering for TestAcceptor {
        fn hold(
            &self,
            _level: level::Id,
            _limit: i128,
        ) -> Result<milp_core::space::hold::Effect, invariant::Error> {
            Ok(milp_core::space::hold::Effect::default())
        }

        fn cap(
            &self,
            _level: level::Id,
            _limit: i128,
        ) -> Result<milp_core::space::hold::Effect, invariant::Error> {
            Ok(milp_core::space::hold::Effect::default())
        }

        fn support(&self, _level: level::Id) -> (Vec<column::Id>, Vec<row::Id>) {
            (Vec::new(), Vec::new())
        }
    }

    impl space::Space for TestAcceptor {}

    #[derive(Clone, Debug)]
    struct TestHook(Arc<problem::MipProblem>);

    impl ledger::Hook for TestHook {
        type Witness = point::Point;
        type Rank = solution::Rank;

        fn rank(&self, witness: &point::Point, level: level::Id) -> Option<solution::Rank> {
            let values = lexicographic::Lexicographic::new(&self.0).values(witness);
            let at = values.get(level.slot()).copied()?;

            Some(solution::Rank::new(
                vec![value::Value::from(at)],
                Vec::new(),
            ))
        }

        fn value(&self, rank: &solution::Rank) -> value::Value {
            rank.value().unwrap_or(value::Value::from(i128::MAX))
        }

        fn participation(&self, _witness: &point::Point) -> levels::Participation {
            levels::Participation::Taking
        }
    }

    fn opener_problem() -> Arc<problem::MipProblem> {
        let mut b = builder::Builder::new();
        let bin = engine_column::Bounds::new(0, 1).unwrap();
        let qty = engine_column::Bounds::new(0, 3).unwrap();
        let y0 = b.column(bin, column::Integrality::Integer).unwrap();
        let y1 = b.column(bin, column::Integrality::Integer).unwrap();
        let x0 = b.column(qty, column::Integrality::Integer).unwrap();
        let x1 = b.column(qty, column::Integrality::Integer).unwrap();
        let orig = row::Origin::Model(row::Tag::new(0));
        b.row(vec![(x0, 1), (y0, -3)], engine_row::Range::AtMost(0), orig)
            .unwrap();
        b.row(vec![(x1, 1), (y1, -3)], engine_row::Range::AtMost(0), orig)
            .unwrap();
        b.row(vec![(x0, 1), (x1, 1)], engine_row::Range::AtLeast(2), orig)
            .unwrap();
        let obj = b
            .objective(vec![(y0, 10), (y1, 3), (x0, 1), (x1, 1)])
            .unwrap();
        b.level(level::Level::new(
            obj,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();

        Arc::new(b.build())
    }

    fn recording_build(
        problem: &Arc<problem::MipProblem>,
        log: &Arc<Mutex<Vec<&'static str>>>,
        tag_name: &'static str,
    ) -> member::Build<'static, TestAcceptor> {
        let p = Arc::clone(problem);
        let log = Arc::clone(log);
        Box::new(move || {
            log.lock().unwrap().push(tag_name);
            Ok(Some((Arc::clone(&p), TestAcceptor(Arc::clone(&p)), 0_u64)))
        })
    }

    #[test]
    fn suite_polish_runs_guided_repair_before_improve_and_coverdrop() {
        let prob = opener_problem();

        for pass_order in [polish::Order::Improve, polish::Order::Move] {
            let log: Arc<Mutex<Vec<&'static str>>> = Arc::new(Mutex::new(Vec::new()));
            let passes = polish::Settings {
                seed: polish::Switch::Off,
                improve: polish::Switch::On,
                moves: polish::Switch::On,
                order: pass_order,
                guided_repair: guided_repair::Switch::On,
                ..polish::Settings::default()
            };
            let weights = work::Weights::default();
            let grain = work::Units::new(8_192);
            let mut s = suite::Suite::<TestAcceptor, TestHook>::new(
                suite::SuitePasses {
                    seed: seed::Seed::new(
                        recording_build(&prob, &log, "seed"),
                        weights,
                        grain,
                        net::SafetyNet::Off,
                    )
                    .ruled(&passes),
                    improve: improve::Improve::new(
                        recording_build(&prob, &log, "improve"),
                        weights,
                        grain,
                        net::SafetyNet::Off,
                    )
                    .ruled(&passes),
                    coverdrop: coverdrop::CoverDrop::new(
                        recording_build(&prob, &log, "coverdrop"),
                        weights,
                        grain,
                        net::SafetyNet::Off,
                    )
                    .ruled(&passes),
                    steered: None,
                    guided_repair: None,
                    opendrop: None,
                    neighbourhood: None,
                    rescue: None,
                },
                suite::SuiteConfig {
                    order: Vec::new(),
                    passes,
                },
            )
            .with_guided_repair(Some(guided_repair::GuidedRepair::new(
                recording_build(&prob, &log, "guided_repair"),
                weights,
                grain,
                net::SafetyNet::Off,
            )));

            let first = level::Id::new(0);
            let mut st = state::MipState::new(
                kept::Kept::new(TestHook(Arc::clone(&prob)), first),
                level::View::new(first, level::Position::Last),
                method::Kind::BranchAndBound,
            );
            // Starts unheld: `improve` and `coverdrop` only run if `guided_repair` already installed
            // an incumbent before them.
            assert!(st.value().is_none());

            let polished = s
                .polish(
                    &mut st,
                    &[],
                    suite::PolishContext {
                        opened_at: work::Units::new(0),
                        inherited: None,
                        origin: steered::IncumbentOrigin::Other,
                    },
                    suite::PolishBudget {
                        left: work::Units::new(0),
                        beyond: work::Units::new(u64::MAX),
                    },
                )
                .unwrap();
            assert!(polished.past().get() > 0);
            assert_eq!(st.value(), Some(value::Value::from(5)));

            let calls = log.lock().unwrap().clone();
            assert_eq!(
                calls.first().copied(),
                Some("guided_repair"),
                "GuidedRepair must run first under {pass_order:?}; saw {calls:?}"
            );
            assert!(
                calls.contains(&"improve"),
                "improve must run on the incumbent recovered by GuidedRepair under {pass_order:?}; saw {calls:?}"
            );
            assert!(
                calls.contains(&"coverdrop"),
                "coverdrop must run on the incumbent recovered by GuidedRepair under {pass_order:?}; saw {calls:?}"
            );
        }
    }
}
