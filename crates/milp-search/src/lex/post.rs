//! Post-schedule polish seam, built-in LNS adapter, and exact single-gate runner.

use std::time::Instant;

use milp_core::control::{self, job, net, tally, work};
use milp_core::invariant;
use milp_core::model::{column, level, problem, value};
use milp_core::space::{self, acceptor, hold, point, record, shared};

use crate::heur::{candidate, evaluator, post};
use crate::ledger::{self, kept};
use crate::member;
use crate::portfolio::method;
use crate::state::{self, Domain as _};

/// Problem and suffix inputs passed to a [`PostPolish`] implementation.
#[derive(Clone, Copy, Debug)]
pub struct PolishRequest<'a> {
    /// Formed MIP problem in inner column coordinates.
    pub problem: &'a problem::MipProblem,
    /// Starting incumbent point in inner column coordinates.
    pub start: &'a point::Point,
    /// Proven prefix holds that every candidate must preserve.
    pub proven_holds: &'a [hold::Hold],
    /// Unproved suffix levels and their loosening rules.
    pub open_rules: &'a [(level::Id, level::Rule)],
    /// Deterministic work pricing weights.
    pub weights: work::Weights,
}

/// Deterministic budget and stop handles passed to a [`PostPolish`] implementation.
pub struct PolishLimits<'a> {
    /// Deterministic work cap for this polish pass.
    pub budget: work::Units,
    /// Cooperative safety net checked at grain boundaries.
    pub net: net::SafetyNet,
    /// Cooperative job pace handle.
    pub pace: &'a mut job::Pace,
    /// Work meter accumulating polish reads and evaluations.
    pub meter: &'a mut work::Meter,
}

/// Generic post-schedule polish hook over one component's unproved suffix `first_open..L`.
///
/// Implementations must be deterministic, read `limits.budget` solely as a stop threshold, respect
/// `limits.net` and `limits.pace` at move or grain boundaries, and charge every read and family
/// evaluation to `limits.meter` using `request.weights`.
pub trait PostPolish {
    /// Returns how dominance compares solutions past the first open level.
    ///
    /// Defaults to [`level::Order::FirstOpenOnly`], assuming nothing about out-of-hold tie-breaking.
    fn order(&self) -> level::Order {
        level::Order::FirstOpenOnly
    }

    /// Searches for an improving candidate point over the unproved suffix.
    fn polish(
        &mut self,
        request: PolishRequest<'_>,
        limits: PolishLimits<'_>,
    ) -> Option<point::Point>;
}

/// Default generic post-schedule LNS adapter delegating to [`post::Post`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Lns {
    order: level::Order,
}

impl Default for Lns {
    fn default() -> Lns {
        Lns::new(level::Order::FirstOpenOnly)
    }
}

impl Lns {
    /// Creates an LNS post-polish adapter using dominance `order`.
    pub fn new(order: level::Order) -> Lns {
        Lns { order }
    }
}

impl PostPolish for Lns {
    fn order(&self) -> level::Order {
        self.order
    }

    fn polish(
        &mut self,
        request: PolishRequest<'_>,
        limits: PolishLimits<'_>,
    ) -> Option<point::Point> {
        post::Post::new(request.weights, self.order).run(
            post::Request {
                problem: request.problem,
                start: request.start,
                proven_holds: request.proven_holds,
                open_rules: request.open_rules,
            },
            post::Limits {
                budget: limits.budget,
                net: limits.net,
                pace: limits.pace,
                meter: limits.meter,
            },
        )
    }
}

// Holds a case's post-schedule polish hook together with its lazy problem builder and accounting
// handles so every candidate goes through the single-gate evaluator and exact witness check.
pub(crate) struct Runner<'p, A: acceptor::Acceptor> {
    build: member::Build<'p, A>,
    weights: work::Weights,
    grain: work::Units,
    net: net::SafetyNet,
    order: level::Order,
    polish: Box<dyn PostPolish + 'p>,
}

impl<'p, A> Runner<'p, A>
where
    A: acceptor::Acceptor + hold::HoldLowering + space::Space,
{
    pub(crate) fn new(
        build: member::Build<'p, A>,
        weights: work::Weights,
        grain: work::Units,
        net: net::SafetyNet,
        order: level::Order,
        polish: Box<dyn PostPolish + 'p>,
    ) -> Runner<'p, A> {
        Runner {
            build,
            weights,
            grain,
            net,
            order,
            polish,
        }
    }

    // Runs post-schedule polish over the open suffix `first_open..L`, routing any returned point
    // through the single-gate evaluator, checking `proven_holds` and `Rule::dominates` from the
    // accepted witness, and replacing the incumbent if every check passes.
    pub(crate) fn run<D>(
        &mut self,
        state: &mut state::MipState<kept::Kept<D>>,
        first_open: usize,
        open_rules: &[(level::Id, level::Rule)],
        budget: work::Units,
    ) -> Result<Option<Vec<value::Value>>, invariant::Error>
    where
        D: ledger::Hook<Witness = A::Witness>,
    {
        if budget.get() == 0
            || open_rules.is_empty()
            || state.domain().collected().is_some()
            || self.net.fired()
        {
            return Ok(None);
        }
        let Some(base_incumbent) = state.incumbent() else {
            return Ok(None);
        };
        let base_point = base_incumbent.solution().point().clone();
        let base_witness = base_incumbent.witness();
        let base_open: Option<Vec<value::Value>> = open_rules
            .iter()
            .map(|(level_id, _)| {
                let rank = state.domain().rank(base_witness, *level_id)?;
                Some(state.domain().value(&rank))
            })
            .collect();
        let Some(base_open) = base_open else {
            return Ok(None);
        };
        let Some(proven_holds) = state.held().get(..first_open) else {
            return Err(invariant::Error::new(&"post::runner::holds"));
        };
        let proven_holds: Vec<hold::Hold> = proven_holds.to_vec();
        let Some((mip, acceptor, read)) = (self.build)()? else {
            return Ok(None);
        };
        let formed = self.weights.read(read);
        if read > 0 {
            milp_core::space::shared::Shared::count(
                state,
                tally::Tally::read(read).add(tally::Tally::charged(formed)),
            );
            state.charge_post(formed);
        }
        let Some(inner_start) = acceptor.exact_inward(base_point) else {
            return Ok(None);
        };
        let mut pace = job::Pace::new(
            state.job(),
            control::Point::Polish,
            work::Grain::new(self.grain, self.grain),
        );
        let mut meter = work::Meter::default();
        state.advancing(method::Kind::Improvement);
        let started = Instant::now();
        let candidate_point = self.polish.polish(
            PolishRequest {
                problem: &mip,
                start: &inner_start,
                proven_holds: &proven_holds,
                open_rules,
                weights: self.weights,
            },
            PolishLimits {
                budget,
                net: self.net,
                pace: &mut pace,
                meter: &mut meter,
            },
        );
        let has_continuous = mip
            .columns()
            .iter()
            .any(|(_, column)| column.integrality() == column::Integrality::Continuous);
        let mut eval_meter = work::Meter::default();
        let accepted_solution = candidate_point
            .filter(|cand| cand.values().len() == mip.columns().len())
            .and_then(|cand| {
                let candidate = match has_continuous {
                    true => candidate::Candidate::Integral(cand),
                    false => candidate::Candidate::Complete(cand),
                };
                let evaluated = evaluator::Evaluator
                    .evaluate_paced(
                        candidate,
                        &mip,
                        (&space::Identity, &acceptor),
                        None,
                        (&mut eval_meter, &mut pace),
                    )
                    .ok()?;
                evaluated.outward(&acceptor)
            });
        milp_core::space::record::Recorder::time(
            state.domain_mut(),
            record::Span::Action(started.elapsed()),
        );
        let spent = meter.spent().add(eval_meter.spent());
        milp_core::space::shared::Shared::count(
            state,
            meter
                .tally()
                .add(eval_meter.tally())
                .add(tally::Tally::improved(spent)),
        );
        state.charge_post(spent);

        let Some(solution) = accepted_solution else {
            return Ok(None);
        };
        let witness = solution.proof().witness();
        // Verify every proven prefix hold on the accepted witness rather than raw column values.
        let holds_ok = proven_holds.iter().all(|held| {
            state
                .domain()
                .rank(witness, held.level())
                .is_some_and(|rank| state.domain().value(&rank) <= held.limit())
        });
        if !holds_ok {
            return Ok(None);
        }
        let cand_open: Option<Vec<value::Value>> = open_rules
            .iter()
            .map(|(level_id, _)| {
                let rank = state.domain().rank(witness, *level_id)?;
                Some(state.domain().value(&rank))
            })
            .collect();
        let Some(cand_open) = cand_open else {
            return Ok(None);
        };
        let rules: Vec<level::Rule> = open_rules.iter().map(|(_, r)| *r).collect();
        if !level::Rule::dominates(&rules, &cand_open, &base_open, self.order)? {
            return Ok(None);
        }
        let suffix = match open_rules.len() > 1 {
            true => state::Suffix::InvalidateLast,
            false => state::Suffix::KeepLast,
        };
        if state.replace_incumbent(solution, first_open, suffix) != shared::Offered::Improved {
            return Ok(None);
        }

        Ok(Some(cand_open))
    }
}

#[cfg(test)]
mod tests {
    mod support {
        pub(super) mod fixture {
            use std::cell::Cell;
            use std::rc::Rc;
            use std::sync::Arc;

            use milp_core::certificate::proof;
            use milp_core::control::{tally, work};
            use milp_core::invariant;
            use milp_core::model::{builder, column, level, problem, row, value};
            use milp_core::space::acceptor::Acceptor as _;
            use milp_core::space::method as core_method;
            use milp_core::space::shared::Shared as _;
            use milp_core::space::{self, acceptor, hold, point, solution};
            use milp_simplex::{column as engine_column, row as engine_row};

            use crate::ledger::{self, kept};
            use crate::lex::levels;
            use crate::lex::{self, post};
            use crate::member;
            use crate::portfolio::method;
            use crate::state;

            // Four mutually exclusive binary choices (sum x_i == 1) across three levels:
            //   x0 ([1,0,0,0]): L0 = 0,  L1 = 1000, L2 = 5  (base incumbent)
            //   x1 ([0,1,0,0]): L0 = 0,  L1 = 970,  L2 = 6  (dominates x0 under 2% tolerance: H(970)=989<1000)
            //   x2 ([0,0,1,0]): L0 = 0,  L1 = 992,  L2 = 6  (within 2% tolerance: H(992)=1011>=1000 -> rejected)
            //   x3 ([0,0,0,1]): L0 = 10, L1 = 500,  L2 = 1  (violates proven prefix hold L0 <= 0)
            pub(in crate::lex::post::tests) const L0_COSTS: [i64; 4] = [0, 0, 0, 10];
            pub(in crate::lex::post::tests) const L1_COSTS: [i64; 4] = [1000, 970, 992, 500];
            pub(in crate::lex::post::tests) const L2_COSTS: [i64; 4] = [5, 6, 6, 1];

            pub(in crate::lex::post::tests) fn build_problem() -> Arc<problem::MipProblem> {
                let mut b = builder::Builder::new();
                let unit = engine_column::Bounds::new(0, 1).unwrap();
                let cols: Vec<_> = (0..4)
                    .map(|_| b.column(unit, column::Integrality::Integer).unwrap())
                    .collect();
                b.row(
                    cols.iter().copied().map(|c| (c, 1)).collect(),
                    engine_row::Range::Equal(1),
                    row::Origin::Model(row::Tag::new(0)),
                )
                .unwrap();
                let o0 = b
                    .objective(cols.iter().copied().zip(L0_COSTS).collect())
                    .unwrap();
                let o1 = b
                    .objective(cols.iter().copied().zip(L1_COSTS).collect())
                    .unwrap();
                let o2 = b
                    .objective(cols.iter().copied().zip(L2_COSTS).collect())
                    .unwrap();
                b.level(level::Level::new(
                    o0,
                    0,
                    Some(1),
                    level::Rule::Exact,
                    None,
                    level::Position::Earlier,
                ))
                .unwrap();
                b.level(level::Level::new(
                    o1,
                    0,
                    Some(1),
                    level::Rule::Tolerance {
                        numerator: 2,
                        denominator: 100,
                    },
                    None,
                    level::Position::Earlier,
                ))
                .unwrap();
                b.level(level::Level::new(
                    o2,
                    0,
                    Some(1),
                    level::Rule::Exact,
                    None,
                    level::Position::Last,
                ))
                .unwrap();

                Arc::new(b.build())
            }

            pub(in crate::lex::post::tests) fn eval_level(
                point: &point::Point,
                level_idx: u32,
            ) -> i128 {
                let costs = match level_idx {
                    0 => &L0_COSTS,
                    1 => &L1_COSTS,
                    _ => &L2_COSTS,
                };
                point
                    .values()
                    .iter()
                    .zip(costs)
                    .map(|(&v, &c)| i128::from(v) * i128::from(c))
                    .sum()
            }

            #[derive(Clone, Default)]
            pub(in crate::lex::post::tests) struct Oracle;

            impl acceptor::Acceptor for Oracle {
                type Witness = point::Point;

                fn accept(
                    &self,
                    point: &point::Point,
                    _meter: &mut work::Meter,
                ) -> Result<proof::Accepted<Self::Witness>, acceptor::Refusal> {
                    let sum: i64 = point.values().iter().copied().sum();
                    if sum != 1 || point.values().iter().any(|&v| v != 0 && v != 1) {
                        return Err(acceptor::Refusal::new());
                    }
                    let r = self.rank(point);

                    Ok(proof::Accepted::new(point.clone(), r))
                }

                fn rank(&self, witness: &Self::Witness) -> solution::Rank {
                    let levels = vec![
                        value::Value::from(eval_level(witness, 0)),
                        value::Value::from(eval_level(witness, 1)),
                        value::Value::from(eval_level(witness, 2)),
                    ];

                    solution::Rank::new(levels, Vec::new())
                }
            }

            impl hold::HoldLowering for Oracle {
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

            impl space::Space for Oracle {}

            impl milp_core::cut::base::BaseSource for Oracle {}

            #[derive(Clone, Default)]
            pub(in crate::lex::post::tests) struct TestHook;

            impl ledger::Hook for TestHook {
                type Witness = point::Point;
                type Rank = value::Value;

                fn rank(&self, witness: &Self::Witness, level_id: level::Id) -> Option<Self::Rank> {
                    Some(value::Value::from(eval_level(witness, level_id.get())))
                }

                fn value(&self, rank: &Self::Rank) -> value::Value {
                    *rank
                }

                fn participation(&self, _witness: &Self::Witness) -> levels::Participation {
                    levels::Participation::Taking
                }
            }

            pub(in crate::lex::post::tests) struct TestPlan;

            impl lex::Plan<usize> for TestPlan {
                fn rule(&self, index: usize) -> Result<level::Rule, invariant::Error> {
                    match index {
                        0 => Ok(level::Rule::Exact),
                        1 => Ok(level::Rule::Tolerance {
                            numerator: 2,
                            denominator: 100,
                        }),
                        2 => Ok(level::Rule::Exact),
                        _ => Err(invariant::Error::new(&"test_plan::rule")),
                    }
                }
            }

            #[derive(Clone, Copy, PartialEq, Eq)]
            pub(in crate::lex::post::tests) enum StubMode {
                // L0 proven (0), L1 open (1000, bound 900), L2 proven & resolved (5, bound 5, Canonical).
                OpenL1CanonicalL2,
                // L0 proven (0), L1 open (1000, bound 900), L2 tied & unresolved (5, bound 5, Unresolved).
                OpenL1TiedL2,
                // L0 proven (0), L1 proven (1000), L2 open (6, bound 5, Unresolved).
                OpenL2Only,
            }

            pub(in crate::lex::post::tests) struct StubMember {
                pub(in crate::lex::post::tests) base: point::Point,
                pub(in crate::lex::post::tests) mode: StubMode,
            }

            impl member::Member<kept::Kept<TestHook>> for StubMember {
                fn name(&self) -> method::Kind {
                    method::Kind::BranchAndBound
                }

                fn setup(&self) -> member::Setup {
                    member::Setup::Never
                }

                fn applicability(&self, _level: level::Id) -> core_method::Applicability {
                    core_method::Applicability::Exact
                }

                fn advance(
                    &mut self,
                    state: &mut state::MipState<kept::Kept<TestHook>>,
                    budget: work::Units,
                ) -> Result<core_method::Progress, invariant::Error> {
                    let mut m = work::Meter::default();
                    let acc = Oracle.accept(&self.base, &mut m).unwrap();
                    let sol = solution::Solution::new(self.base.clone(), acc.rank().clone(), acc);
                    let level_id = state.level().id().get();
                    let zero = work::Units::new(0);
                    match level_id {
                        0 => {
                            state.offer(sol);
                            state.raise(proof::Proven::Bound(value::Value::from(0)));
                            Ok(core_method::Progress::Finished {
                                spent: work::Units::new(10),
                                apart: zero,
                            })
                        }
                        1 => match self.mode {
                            StubMode::OpenL2Only => {
                                state.raise(proof::Proven::Bound(value::Value::from(1000)));
                                Ok(core_method::Progress::Finished {
                                    spent: work::Units::new(10),
                                    apart: zero,
                                })
                            }
                            StubMode::OpenL1CanonicalL2 | StubMode::OpenL1TiedL2 => {
                                state.raise(proof::Proven::Bound(value::Value::from(900)));
                                Ok(core_method::Progress::Working {
                                    spent: budget.max(work::Units::new(10)),
                                    apart: zero,
                                    setup: zero,
                                })
                            }
                        },
                        _ => match self.mode {
                            StubMode::OpenL2Only => {
                                state.raise(proof::Proven::Bound(value::Value::from(5)));
                                Ok(core_method::Progress::Working {
                                    spent: budget.max(work::Units::new(10)),
                                    apart: zero,
                                    setup: zero,
                                })
                            }
                            StubMode::OpenL1TiedL2 => {
                                state.raise(proof::Proven::Bound(value::Value::from(5)));
                                Ok(core_method::Progress::Finished {
                                    spent: work::Units::new(10),
                                    apart: zero,
                                })
                            }
                            StubMode::OpenL1CanonicalL2 => {
                                state.raise(proof::Proven::Bound(value::Value::from(5)));
                                state.resolve();
                                Ok(core_method::Progress::Finished {
                                    spent: work::Units::new(10),
                                    apart: zero,
                                })
                            }
                        },
                    }
                }
            }

            pub(in crate::lex::post::tests) struct MockPolish {
                pub(in crate::lex::post::tests) proposal: Option<point::Point>,
                pub(in crate::lex::post::tests) charge: u64,
                pub(in crate::lex::post::tests) called: Rc<Cell<usize>>,
                pub(in crate::lex::post::tests) seen_holds: Rc<Cell<usize>>,
                pub(in crate::lex::post::tests) seen_open: Rc<Cell<usize>>,
            }

            impl post::PostPolish for MockPolish {
                fn polish(
                    &mut self,
                    request: post::PolishRequest<'_>,
                    limits: post::PolishLimits<'_>,
                ) -> Option<point::Point> {
                    self.called.set(self.called.get() + 1);
                    self.seen_holds.set(request.proven_holds.len());
                    self.seen_open.set(request.open_rules.len());
                    if self.charge > 0 {
                        limits
                            .meter
                            .charge(work::Units::new(self.charge), tally::Tally::polished(10));
                    }

                    self.proposal.clone()
                }
            }
        }

        pub(super) mod harness {
            use std::cell::Cell;
            use std::rc::Rc;
            use std::sync::Arc;

            use milp_core::control::{job, memory, net, work};
            use milp_core::model::{level, problem};
            use milp_core::space::point;

            use crate::ledger::kept;
            use crate::lex::post::tests::support::fixture;
            use crate::lex::{self, case, component, post, session, split, watch};
            use crate::member::{self, coverdrop, first_point, improve, polish, seed};
            use crate::portfolio::method;
            use crate::{settings, state};

            pub(in crate::lex::post::tests) struct RunConfig {
                pub(in crate::lex::post::tests) base: Vec<i64>,
                pub(in crate::lex::post::tests) proposal: Option<point::Point>,
                pub(in crate::lex::post::tests) seat: bool,
                pub(in crate::lex::post::tests) mode: fixture::StubMode,
                pub(in crate::lex::post::tests) charge: u64,
                pub(in crate::lex::post::tests) ties: Option<work::Units>,
                pub(in crate::lex::post::tests) net: net::SafetyNet,
                pub(in crate::lex::post::tests) collect: bool,
            }

            impl Default for RunConfig {
                fn default() -> RunConfig {
                    RunConfig {
                        base: vec![1, 0, 0, 0],
                        proposal: None,
                        seat: true,
                        mode: fixture::StubMode::OpenL1CanonicalL2,
                        charge: 100,
                        ties: None,
                        net: net::SafetyNet::Off,
                        collect: false,
                    }
                }
            }

            pub(in crate::lex::post::tests) struct RunOutcome {
                pub(in crate::lex::post::tests) ended: lex::End,
                pub(in crate::lex::post::tests) case:
                    case::Case<'static, fixture::Oracle, fixture::TestHook>,
                pub(in crate::lex::post::tests) called: usize,
                pub(in crate::lex::post::tests) seen_holds: usize,
                pub(in crate::lex::post::tests) seen_open: usize,
            }

            pub(in crate::lex::post::tests) fn run_session(config: RunConfig) -> RunOutcome {
                let problem = fixture::build_problem();
                let called = Rc::new(Cell::new(0));
                let seen_holds = Rc::new(Cell::new(0));
                let seen_open = Rc::new(Cell::new(0));
                let first = level::Id::new(0);
                let mut kept_domain = kept::Kept::new(fixture::TestHook, first);
                if config.collect {
                    kept_domain.collect(memory::Bytes::new(1 << 20));
                }
                let shared = state::MipState::new(
                    kept_domain,
                    level::View::new(first, level::Position::Earlier),
                    method::Kind::BranchAndBound,
                );
                let make_build =
                    |p: Arc<problem::MipProblem>| -> member::Build<'static, fixture::Oracle> {
                        Box::new(move || Ok(Some((Arc::clone(&p), fixture::Oracle, 0_u64))))
                    };
                let polish_cfg = off_polish_settings();
                let base_settings = settings::Settings::default();
                let weights = work::Weights::default();
                let grain = work::Units::new(1_000);
                let runner_opt = config.seat.then(|| {
                    post::Runner::new(
                        make_build(Arc::clone(&problem)),
                        weights,
                        grain,
                        config.net,
                        level::Order::PureLexOutOfHold,
                        Box::new(fixture::MockPolish {
                            proposal: config.proposal,
                            charge: config.charge,
                            called: Rc::clone(&called),
                            seen_holds: Rc::clone(&seen_holds),
                            seen_open: Rc::clone(&seen_open),
                        }),
                    )
                });
                let passes = case::CasePasses {
                    seed: seed::Seed::new(
                        make_build(Arc::clone(&problem)),
                        weights,
                        grain,
                        config.net,
                    )
                    .ruled(&polish_cfg),
                    improve: improve::Improve::new(
                        make_build(Arc::clone(&problem)),
                        weights,
                        grain,
                        config.net,
                    )
                    .ruled(&polish_cfg),
                    coverdrop: coverdrop::CoverDrop::new(
                        make_build(Arc::clone(&problem)),
                        weights,
                        grain,
                        config.net,
                    )
                    .ruled(&polish_cfg),
                    steered: None,
                    opendrop: None,
                    neighbourhood: None,
                    order: Vec::new(),
                    settings: polish_cfg,
                };
                let case = case::Case::new(
                    shared,
                    vec![Box::new(fixture::StubMember {
                        base: point::Point::new(config.base),
                        mode: config.mode,
                    })],
                    passes,
                    1,
                    first_point::FirstPoint::new(
                        Box::new(|| Ok(None)),
                        make_build(Arc::clone(&problem)),
                        first_point::Settings::default(),
                        weights,
                        grain,
                        Box::new(first_point::spawn::Spawn::new(
                            make_build(Arc::clone(&problem)),
                            0,
                            milp_core::presolve::settings::Settings::off(),
                            crate::tree::constants::Constants::new(
                                base_settings.cuts,
                                base_settings.gomory,
                                base_settings.pool,
                                base_settings.search,
                                weights,
                                milp_core::control::work::Grain::new(grain, grain),
                                config.net,
                            ),
                            grain,
                        )),
                    ),
                )
                .with_post_polish(runner_opt);

                let levels = vec![
                    lex::LevelPlan::new(
                        split::Split::whole(),
                        level::Id::new(0),
                        level::Position::Earlier,
                        Vec::new(),
                        0,
                    ),
                    lex::LevelPlan::new(
                        split::Split::whole(),
                        level::Id::new(1),
                        level::Position::Earlier,
                        Vec::new(),
                        1,
                    ),
                    lex::LevelPlan::new(
                        split::Split::whole(),
                        level::Id::new(2),
                        level::Position::Last,
                        Vec::new(),
                        2,
                    ),
                ];
                let mut components = vec![component::Component::new(case)];
                let ended = session::Session::new(
                    &fixture::TestPlan,
                    &levels,
                    session::SessionConfig {
                        budget: work::Units::new(10_000),
                        remaining: work::Units::new(10_000),
                        slice: work::Units::new(1_000),
                        schedule: milp_core::control::schedule::Settings::default(),
                        ties: config.ties,
                    },
                    config.net,
                    &job::Job::new(work::Limit::Off, None),
                )
                .run(&mut components, None::<&mut watch::Logged>)
                .unwrap();

                let case = components.into_iter().next().unwrap().into_case();

                RunOutcome {
                    ended,
                    case,
                    called: called.get(),
                    seen_holds: seen_holds.get(),
                    seen_open: seen_open.get(),
                }
            }

            fn off_polish_settings() -> polish::Settings {
                polish::Settings {
                    seed: polish::Switch::Off,
                    improve: polish::Switch::Off,
                    moves: polish::Switch::Off,
                    ..polish::Settings::default()
                }
            }
        }

        pub(super) mod stub {
            use std::cell::Cell;
            use std::rc::Rc;
            use std::sync::Arc;

            use milp_core::certificate::proof;
            use milp_core::control::{job, net, schedule, work};
            use milp_core::invariant;
            use milp_core::model::{level, problem, value};
            use milp_core::space::acceptor::Acceptor as _;
            use milp_core::space::method as core_method;
            use milp_core::space::shared::Shared as _;
            use milp_core::space::{point, solution};

            use crate::ledger::kept;
            use crate::lex::post::tests::support::fixture;
            use crate::lex::{self, case, component, post, session, split, watch};
            use crate::member::{self, coverdrop, first_point, improve, polish, seed};
            use crate::portfolio::method;
            use crate::{settings, state};

            pub(in crate::lex::post::tests) struct BudgetObserver {
                pub(in crate::lex::post::tests) seen_budget: Rc<Cell<u64>>,
                pub(in crate::lex::post::tests) proposal: Option<point::Point>,
            }

            impl post::PostPolish for BudgetObserver {
                fn polish(
                    &mut self,
                    _request: post::PolishRequest<'_>,
                    limits: post::PolishLimits<'_>,
                ) -> Option<point::Point> {
                    self.seen_budget.set(limits.budget.get());
                    self.proposal.clone()
                }
            }

            pub(in crate::lex::post::tests) struct StubConfig {
                pub(in crate::lex::post::tests) past_requested: work::Units,
                pub(in crate::lex::post::tests) seen_beyond: Rc<Cell<Option<u64>>>,
                pub(in crate::lex::post::tests) weights: work::Weights,
                pub(in crate::lex::post::tests) order: level::Order,
                pub(in crate::lex::post::tests) polish: Option<Box<dyn post::PostPolish>>,
                pub(in crate::lex::post::tests) total_budget: work::Units,
                pub(in crate::lex::post::tests) past_setting: schedule::Past,
            }

            impl Default for StubConfig {
                fn default() -> StubConfig {
                    StubConfig {
                        past_requested: work::Units::new(0),
                        seen_beyond: Rc::new(Cell::new(None)),
                        weights: work::Weights::default(),
                        order: level::Order::PureLexOutOfHold,
                        polish: None,
                        total_budget: work::Units::new(10_000),
                        past_setting: schedule::Past::Budgets(1),
                    }
                }
            }

            pub(in crate::lex::post::tests) fn run_stub_session(
                problem: &Arc<problem::MipProblem>,
                cfg: StubConfig,
            ) -> lex::End {
                let first = level::Id::new(0);
                let shared = state::MipState::new(
                    kept::Kept::new(fixture::TestHook, first),
                    level::View::new(first, level::Position::Earlier),
                    method::Kind::BranchAndBound,
                );
                let make_build =
                    |p: Arc<problem::MipProblem>| -> member::Build<'static, fixture::Oracle> {
                        Box::new(move || Ok(Some((Arc::clone(&p), fixture::Oracle, 0_u64))))
                    };
                let polish_cfg = off_polish();
                let base_settings = settings::Settings::default();
                let grain = work::Units::new(1_000);
                let runner_opt = cfg.polish.map(|polish| {
                    post::Runner::new(
                        make_build(Arc::clone(problem)),
                        cfg.weights,
                        grain,
                        net::SafetyNet::Off,
                        cfg.order,
                        polish,
                    )
                });
                let passes = case::CasePasses {
                    seed: seed::Seed::new(
                        make_build(Arc::clone(problem)),
                        cfg.weights,
                        grain,
                        net::SafetyNet::Off,
                    )
                    .ruled(&polish_cfg),
                    improve: improve::Improve::new(
                        make_build(Arc::clone(problem)),
                        cfg.weights,
                        grain,
                        net::SafetyNet::Off,
                    )
                    .ruled(&polish_cfg),
                    coverdrop: coverdrop::CoverDrop::new(
                        make_build(Arc::clone(problem)),
                        cfg.weights,
                        grain,
                        net::SafetyNet::Off,
                    )
                    .ruled(&polish_cfg),
                    steered: None,
                    opendrop: None,
                    neighbourhood: None,
                    order: Vec::new(),
                    settings: polish_cfg,
                };
                let c = case::Case::new(
                    shared,
                    vec![Box::new(GreedyPastMember {
                        base: point::Point::new(vec![1, 0, 0, 0]),
                        past_requested: cfg.past_requested,
                        seen_beyond: cfg.seen_beyond,
                    })],
                    passes,
                    1,
                    first_point::FirstPoint::new(
                        Box::new(|| Ok(None)),
                        make_build(Arc::clone(problem)),
                        first_point::Settings::default(),
                        cfg.weights,
                        grain,
                        Box::new(first_point::spawn::Spawn::new(
                            make_build(Arc::clone(problem)),
                            0,
                            milp_core::presolve::settings::Settings::off(),
                            crate::tree::constants::Constants::new(
                                base_settings.cuts,
                                base_settings.gomory,
                                base_settings.pool,
                                base_settings.search,
                                cfg.weights,
                                milp_core::control::work::Grain::new(grain, grain),
                                net::SafetyNet::Off,
                            ),
                            grain,
                        )),
                    ),
                )
                .with_post_polish(runner_opt);
                let levels = vec![
                    lex::LevelPlan::new(
                        split::Split::whole(),
                        level::Id::new(0),
                        level::Position::Earlier,
                        Vec::new(),
                        0,
                    ),
                    lex::LevelPlan::new(
                        split::Split::whole(),
                        level::Id::new(1),
                        level::Position::Earlier,
                        Vec::new(),
                        1,
                    ),
                    lex::LevelPlan::new(
                        split::Split::whole(),
                        level::Id::new(2),
                        level::Position::Last,
                        Vec::new(),
                        2,
                    ),
                ];
                let mut components = vec![component::Component::new(c)];
                let sched = schedule::Settings {
                    past: cfg.past_setting,
                    ..schedule::Settings::default()
                };

                session::Session::new(
                    &fixture::TestPlan,
                    &levels,
                    session::SessionConfig {
                        budget: cfg.total_budget,
                        remaining: cfg.total_budget,
                        slice: work::Units::new(1_000),
                        schedule: sched,
                        ties: None,
                    },
                    net::SafetyNet::Off,
                    &job::Job::new(work::Limit::Off, None),
                )
                .run(&mut components, None::<&mut watch::Logged>)
                .unwrap()
            }

            // Stub member that consumes up to `past_requested` within `state.beyond()` at level 1 while
            // leaving level 1 open, recording the allowance it observed via `seen_beyond`.
            struct GreedyPastMember {
                base: point::Point,
                past_requested: work::Units,
                seen_beyond: Rc<Cell<Option<u64>>>,
            }

            impl member::Member<kept::Kept<fixture::TestHook>> for GreedyPastMember {
                fn name(&self) -> method::Kind {
                    method::Kind::BranchAndBound
                }

                fn setup(&self) -> member::Setup {
                    member::Setup::Never
                }

                fn applicability(&self, _level: level::Id) -> core_method::Applicability {
                    core_method::Applicability::Exact
                }

                fn advance(
                    &mut self,
                    state: &mut state::MipState<kept::Kept<fixture::TestHook>>,
                    budget: work::Units,
                ) -> Result<core_method::Progress, invariant::Error> {
                    let mut m = work::Meter::default();
                    let acc = fixture::Oracle.accept(&self.base, &mut m).unwrap();
                    let sol = solution::Solution::new(self.base.clone(), acc.rank().clone(), acc);
                    let level_id = state.level().id().get();
                    let zero = work::Units::new(0);
                    match level_id {
                        0 => {
                            state.offer(sol);
                            state.raise(proof::Proven::Bound(value::Value::from(0)));
                            Ok(core_method::Progress::Finished {
                                spent: work::Units::new(10),
                                apart: zero,
                            })
                        }
                        1 => {
                            state.raise(proof::Proven::Bound(value::Value::from(900)));
                            let beyond = state.beyond();
                            if self.seen_beyond.get().is_none() {
                                self.seen_beyond.set(beyond.map(work::Units::get));
                            }
                            let take =
                                beyond.map_or(self.past_requested, |b| self.past_requested.min(b));
                            if let Some(b) = beyond {
                                state.allow_past(Some(b.less(take)));
                            }
                            state.set_past(take);
                            Ok(core_method::Progress::Working {
                                spent: budget.max(work::Units::new(10)),
                                apart: zero,
                                setup: zero,
                            })
                        }
                        _ => {
                            state.raise(proof::Proven::Bound(value::Value::from(5)));
                            Ok(core_method::Progress::Finished {
                                spent: work::Units::new(10),
                                apart: zero,
                            })
                        }
                    }
                }
            }

            fn off_polish() -> polish::Settings {
                polish::Settings {
                    seed: polish::Switch::Off,
                    improve: polish::Switch::Off,
                    moves: polish::Switch::Off,
                    ..polish::Settings::default()
                }
            }
        }
    }

    use std::cell::Cell;
    use std::rc::Rc;
    use std::sync::Arc;

    use milp_core::control::{net, work};
    use milp_core::model::{level, value};
    use milp_core::space::method as core_method;
    use milp_core::space::point;

    use crate::ledger::kept;
    use crate::lex;
    use crate::lex::post::PostPolish as _;
    use crate::lex::post::tests::support::fixture;
    use crate::lex::post::tests::support::harness;
    use crate::lex::record;
    use crate::member;
    use crate::portfolio::{method, preset};
    use crate::settings;
    use crate::state;

    #[test]
    fn post_polish_replaces_incumbent_invalidates_suffix_and_resets_ties() {
        let out = harness::run_session(harness::RunConfig {
            proposal: Some(point::Point::new(vec![0, 1, 0, 0])),
            ..harness::RunConfig::default()
        });
        assert_eq!(out.called, 1);
        assert_eq!(out.seen_holds, 1);
        assert_eq!(out.seen_open, 2);

        let lex::End::Solved { records, .. } = out.ended else {
            panic!("expected solved, got {:?}", out.ended);
        };
        assert_eq!(records.len(), 3);
        // Level 0 stayed proven and untouched.
        assert_eq!(records.first().unwrap().status(), record::Status::Proven);
        assert_eq!(
            records.first().unwrap().value(),
            Some(value::Value::from(0))
        );
        assert_eq!(
            records.first().unwrap().bound(),
            Some(value::Value::from(0))
        );
        // Level 1 (first open) kept its valid bound 900 under the unchanged L0 hold, with value 970.
        assert_eq!(records.get(1).unwrap().status(), record::Status::Open);
        assert_eq!(
            records.get(1).unwrap().value(),
            Some(value::Value::from(970))
        );
        assert_eq!(
            records.get(1).unwrap().bound(),
            Some(value::Value::from(900))
        );
        // Level 2 (strictly after first open) had its stale Proven status and bound 5 invalidated.
        assert_eq!(records.get(2).unwrap().status(), record::Status::Open);
        assert_eq!(records.get(2).unwrap().value(), Some(value::Value::from(6)));
        assert_eq!(records.get(2).unwrap().bound(), None);
        assert!(!records.get(2).unwrap().settled());

        // State must drop stale suffix holds, bound, prover, tie search and ties.
        assert_eq!(out.case.shared().ties(), state::Ties::Unresolved);
        assert_eq!(out.case.shared().bound(), None);
        assert_eq!(out.case.shared().proved_by(), None);
        assert_eq!(out.case.shared().held().len(), 1);
        assert_eq!(out.case.shared().tie_search(), state::TieSearch::new(None));
        assert!(out.case.shared().guided().is_none());
        assert_eq!(
            out.case
                .shared()
                .incumbent()
                .unwrap()
                .solution()
                .point()
                .values(),
            &[0, 1, 0, 0]
        );
    }

    #[test]
    fn post_polish_refuses_non_dominating_hold_breaking_infeasible_and_wrong_length_proposals() {
        let cases = [
            // Non-dominating: inside 2% tolerance with worse L2.
            point::Point::new(vec![0, 0, 1, 0]),
            // Breaks proven prefix hold L0 <= 0.
            point::Point::new(vec![0, 0, 0, 1]),
            // Infeasible: breaks linear equality sum x_i == 1.
            point::Point::new(vec![0, 0, 0, 0]),
            // Wrong length: trailing coordinate past mip.columns().len().
            point::Point::new(vec![0, 1, 0, 0, 0]),
        ];

        for proposal in cases {
            let out = harness::run_session(harness::RunConfig {
                proposal: Some(proposal),
                ..harness::RunConfig::default()
            });
            assert_eq!(out.called, 1);
            let lex::End::Solved { records, .. } = out.ended else {
                panic!("expected solved, got {:?}", out.ended);
            };
            assert_eq!(records.first().unwrap().status(), record::Status::Proven);
            assert_eq!(
                records.get(1).unwrap().value(),
                Some(value::Value::from(1000))
            );
            assert_eq!(
                records.get(1).unwrap().bound(),
                Some(value::Value::from(900))
            );
            assert_eq!(records.get(2).unwrap().status(), record::Status::Proven);
            assert_eq!(records.get(2).unwrap().value(), Some(value::Value::from(5)));
            assert_eq!(records.get(2).unwrap().bound(), Some(value::Value::from(5)));
            assert_eq!(out.case.shared().ties(), state::Ties::Canonical);
            assert_eq!(
                out.case
                    .shared()
                    .incumbent()
                    .unwrap()
                    .solution()
                    .point()
                    .values(),
                &[1, 0, 0, 0]
            );
        }
    }

    #[test]
    fn post_polish_on_last_level_keeps_valid_bound_and_resets_ties() {
        // Base is x2 ([0,0,1,0], L0=0, L1=992, L2=6); L0 and L1 proven, L2 open with bound 5.
        // Proposing x0 ([1,0,0,0], L0=0, L1=1000 <= H(992)=1011, L2=5) satisfies proven holds L0 & L1
        // and strictly lowers L2 from 6 to 5 (hitting bound 5, settled, with Ties::Unresolved).
        let out = harness::run_session(harness::RunConfig {
            base: vec![0, 0, 1, 0],
            proposal: Some(point::Point::new(vec![1, 0, 0, 0])),
            mode: fixture::StubMode::OpenL2Only,
            ..harness::RunConfig::default()
        });
        assert_eq!(out.called, 1);
        assert_eq!(out.seen_holds, 2);
        assert_eq!(out.seen_open, 1);

        let lex::End::Solved { records, .. } = out.ended else {
            panic!("expected solved, got {:?}", out.ended);
        };
        assert_eq!(records.first().unwrap().status(), record::Status::Proven);
        assert_eq!(records.get(1).unwrap().status(), record::Status::Proven);
        assert_eq!(records.get(2).unwrap().status(), record::Status::Open);
        assert_eq!(records.get(2).unwrap().value(), Some(value::Value::from(5)));
        assert_eq!(records.get(2).unwrap().bound(), Some(value::Value::from(5)));
        assert!(records.get(2).unwrap().settled());
        assert_eq!(out.case.shared().ties(), state::Ties::Unresolved);
        assert_eq!(out.case.shared().held().len(), 2);
        assert!(out.case.shared().bound().is_some());
    }

    #[test]
    fn post_polish_none_runner_is_a_no_op_and_does_not_read_safety_net() {
        use std::sync::atomic::{AtomicU64, Ordering};

        static READS_NONE: AtomicU64 = AtomicU64::new(0);
        static READS_SEATED: AtomicU64 = AtomicU64::new(0);
        READS_NONE.store(0, Ordering::Relaxed);
        READS_SEATED.store(0, Ordering::Relaxed);

        // Measure exact `SafetyNet::Checks` reads during the session with `post_polish: None`.
        let count_a = net::Countdown::new(&READS_NONE, u64::MAX);
        let out = harness::run_session(harness::RunConfig {
            proposal: Some(point::Point::new(vec![0, 1, 0, 0])),
            seat: false,
            net: net::SafetyNet::Checks(count_a),
            ..harness::RunConfig::default()
        });
        assert_eq!(out.called, 0);
        assert!(!out.case.has_post_polish());
        let reads_none = READS_NONE.load(Ordering::Relaxed);
        let lex::End::Solved { records, .. } = out.ended else {
            panic!("expected solved, got {:?}", out.ended);
        };
        assert_eq!(
            records.get(1).unwrap().value(),
            Some(value::Value::from(1000))
        );
        assert_eq!(records.get(2).unwrap().status(), record::Status::Proven);
        assert_eq!(out.case.shared().ties(), state::Ties::Canonical);

        // Seating a post-polish runner adds the post-loop safety-net checks that `None` skipped.
        let count_b = net::Countdown::new(&READS_SEATED, u64::MAX);
        let _ = harness::run_session(harness::RunConfig {
            proposal: None,
            seat: true,
            net: net::SafetyNet::Checks(count_b),
            ..harness::RunConfig::default()
        });
        assert!(READS_SEATED.load(Ordering::Relaxed) > reads_none);
    }

    #[test]
    fn post_polish_charge_does_not_flip_unresolved_ties_to_cut() {
        let out = harness::run_session(harness::RunConfig {
            proposal: None,
            mode: fixture::StubMode::OpenL1TiedL2,
            charge: 500,
            ties: Some(work::Units::new(50)),
            ..harness::RunConfig::default()
        });
        assert_eq!(out.called, 1);
        assert_eq!(out.case.shared().ties(), state::Ties::Unresolved);
    }

    #[test]
    fn post_polish_skips_when_kept_is_collecting_proofs() {
        let out = harness::run_session(harness::RunConfig {
            proposal: Some(point::Point::new(vec![0, 1, 0, 0])),
            collect: true,
            ..harness::RunConfig::default()
        });
        assert_eq!(out.called, 0);
        assert_eq!(
            out.case
                .shared()
                .incumbent()
                .unwrap()
                .solution()
                .point()
                .values(),
            &[1, 0, 0, 0]
        );
    }

    #[test]
    fn post_polish_default_order_is_first_open_only() {
        let polish = fixture::MockPolish {
            proposal: None,
            charge: 0,
            called: Rc::new(Cell::new(0)),
            seen_holds: Rc::new(Cell::new(0)),
            seen_open: Rc::new(Cell::new(0)),
        };
        assert_eq!(polish.order(), level::Order::FirstOpenOnly);
    }

    #[test]
    fn portfolio_disables_post_polish_when_certificate_is_on() {
        let problem = fixture::build_problem();
        let make_portfolio = |called: Rc<Cell<usize>>| {
            let (p1, p2) = (Arc::clone(&problem), Arc::clone(&problem));
            preset::Portfolio {
                build: Rc::new(move || {
                    let p = Arc::clone(&p1);
                    Box::new(move || Ok(Some((Arc::clone(&p), fixture::Oracle, 0_u64))))
                        as member::Build<'static, fixture::Oracle>
                }),
                search: Box::new(move || {
                    Ok(core_method::Formed::Ready(
                        Arc::clone(&p2),
                        fixture::Oracle,
                        core_method::Read::default(),
                    ))
                }),
                last: Vec::new(),
                original: Box::new(|| Ok(None)),
                post_polish: Some(Box::new(fixture::MockPolish {
                    proposal: Some(point::Point::new(vec![0, 1, 0, 0])),
                    charge: 0,
                    called,
                    seen_holds: Rc::new(Cell::new(0)),
                    seen_open: Rc::new(Cell::new(0)),
                })),
            }
        };
        let make_state = || {
            let first = level::Id::new(0);
            state::MipState::new(
                kept::Kept::new(fixture::TestHook, first),
                level::View::new(first, level::Position::Earlier),
                method::Kind::BranchAndBound,
            )
        };

        let cert_on = settings::Settings::default()
            .certified(milp_core::control::memory::Bytes::new(1 << 20));
        let called_on = Rc::new(Cell::new(0));
        let case_on = make_portfolio(Rc::clone(&called_on)).case(
            make_state(),
            1,
            &cert_on,
            net::SafetyNet::Off,
        );
        assert!(!case_on.has_post_polish());
        assert_eq!(called_on.get(), 0);

        let cert_off = settings::Settings::default();
        let called_off = Rc::new(Cell::new(0));
        let case_off = make_portfolio(Rc::clone(&called_off)).case(
            make_state(),
            1,
            &cert_off,
            net::SafetyNet::Off,
        );
        assert!(case_off.has_post_polish());
    }

    mod lns {
        use std::cell::Cell;
        use std::rc::Rc;
        use std::sync::Arc;

        use milp_core::control::{net, schedule, work};
        use milp_core::model::column as core_column;
        use milp_core::model::row as core_row;
        use milp_core::model::{builder, level, problem, value};
        use milp_core::space::{acceptor, lazy, point};
        use milp_core::testing::{charge, lowered};
        use milp_simplex::{column, row};

        use crate::formation::{self, pipeline};
        use crate::ledger::kept;
        use crate::lex::post::PostPolish as _;
        use crate::lex::post::tests::support::{fixture, stub};
        use crate::lex::{self, post, record};
        use crate::portfolio::method;
        use crate::{settings, state};

        struct WeightsObserver {
            seen_weights: Rc<Cell<Option<work::Weights>>>,
        }

        impl post::PostPolish for WeightsObserver {
            fn polish(
                &mut self,
                request: post::PolishRequest<'_>,
                _limits: post::PolishLimits<'_>,
            ) -> Option<point::Point> {
                self.seen_weights.set(Some(request.weights));
                None
            }
        }

        #[test]
        fn pipeline_seats_lns_only_when_lazy_families_exist_and_certificate_off() {
            let make_problem = |with_family: bool| {
                let mut b = builder::Builder::new();
                let bin = column::Bounds::new(0, 1).unwrap();
                let chg = column::Bounds::new(0, 100).unwrap();
                let x0 = b.column(bin, core_column::Integrality::Integer).unwrap();
                let x1 = b.column(bin, core_column::Integrality::Integer).unwrap();
                let s = b.column(chg, core_column::Integrality::Integer).unwrap();
                b.row(
                    vec![(x0, 1), (x1, 1)],
                    row::Range::AtLeast(1),
                    core_row::Origin::Model(core_row::Tag::new(0)),
                )
                .unwrap();
                let o0 = b.objective(vec![(x0, 50), (x1, 10), (s, 1)]).unwrap();
                b.level(level::Level::new(
                    o0,
                    0,
                    Some(1),
                    level::Rule::Exact,
                    None,
                    level::Position::Last,
                ))
                .unwrap();
                let base = b.build();
                if with_family {
                    let fam =
                        charge::Charge::new(lazy::Id::new(0), vec![x0, x1], s, vec![0, 5, 10, 0])
                            .unwrap();
                    base.with_families(lazy::Families::new(vec![Arc::new(fam)]))
                        .unwrap()
                } else {
                    base
                }
            };

            let build_case = |prob: problem::MipProblem, cfg: &settings::Settings| {
                let prob_arc = Arc::new(prob);
                let low = Arc::new(lowered::Lowered::new((*prob_arc).clone(), 0));
                let built = Arc::clone(&low);
                let l: formation::Lower<'static, lowered::Lowered> =
                    Rc::new(move || Ok(Arc::clone(&built)));
                let st = formation::Stage::new(low, acceptor::Acceptance::Refusing);
                let f: formation::Factory<'static, lowered::Lowered, fixture::Oracle> =
                    Rc::new(move |_, _| Ok(fixture::Oracle));
                let pipe = pipeline::Pipeline::new(l, &st, cfg.presolve, f, (None, None));
                let portfolio = pipe.portfolio::<fixture::TestHook>(Vec::new());
                let seated_before_case = portfolio.post_polish.is_some();
                let first = level::Id::new(0);
                let state = state::MipState::new(
                    kept::Kept::new(fixture::TestHook, first),
                    level::View::new(first, level::Position::Last),
                    method::Kind::BranchAndBound,
                );
                let c = portfolio.case(state, 1, cfg, net::SafetyNet::Off);

                (seated_before_case, c.has_post_polish())
            };

            let cert_off = settings::Settings::default();
            let cert_on = settings::Settings::default()
                .certified(milp_core::control::memory::Bytes::new(1 << 20));

            let (plain_port, plain_case) = build_case(make_problem(false), &cert_off);
            assert!(!plain_port);
            assert!(!plain_case);

            let (lazy_port, lazy_case) = build_case(make_problem(true), &cert_off);
            assert!(lazy_port);
            assert!(lazy_case);

            let (cert_port, cert_case) = build_case(make_problem(true), &cert_on);
            assert!(cert_port);
            assert!(!cert_case);
        }

        #[test]
        fn lns_adapter_default_order_is_first_open_only() {
            let adapter = post::Lns::default();
            assert_eq!(adapter.order(), level::Order::FirstOpenOnly);
        }

        #[test]
        fn runner_passes_configured_weights_into_post_polish() {
            let problem = fixture::build_problem();
            let custom_weights = work::Weights {
                polish_per_64: 777,
                ..work::Weights::default()
            };
            let seen_weights = Rc::new(Cell::new(None));
            let _ = stub::run_stub_session(
                &problem,
                stub::StubConfig {
                    weights: custom_weights,
                    order: level::Order::FirstOpenOnly,
                    polish: Some(Box::new(WeightsObserver {
                        seen_weights: Rc::clone(&seen_weights),
                    })),
                    total_budget: work::Units::new(10_000),
                    past_setting: schedule::Past::Budgets(1),
                    ..stub::StubConfig::default()
                },
            );

            assert_eq!(seen_weights.get(), Some(custom_weights));
        }

        #[test]
        fn session_end_to_end_lns_improves_unproved_open_suffix() {
            let problem = fixture::build_problem();
            let ended = stub::run_stub_session(
                &problem,
                stub::StubConfig {
                    order: level::Order::FirstOpenOnly,
                    polish: Some(Box::new(post::Lns::default())),
                    total_budget: work::Units::new(50_000),
                    past_setting: schedule::Past::Budgets(1),
                    ..stub::StubConfig::default()
                },
            );

            let lex::End::Solved { records, .. } = ended else {
                panic!("expected solved");
            };
            assert_eq!(records.first().unwrap().status(), record::Status::Proven);
            assert_eq!(
                records.get(1).unwrap().value(),
                Some(value::Value::from(970))
            );
            assert_eq!(records.get(2).unwrap().value(), Some(value::Value::from(6)));
            assert_eq!(records.get(2).unwrap().bound(), None);
        }
    }

    mod reserve {
        use std::cell::Cell;
        use std::rc::Rc;

        use milp_core::control::{schedule, work};
        use milp_core::model::{ratio, value};
        use milp_core::space::point;

        use crate::lex::post::tests::support::fixture;
        use crate::lex::post::tests::support::stub;
        use crate::lex::{self, record};

        #[test]
        fn reserves_twenty_percent_tail_of_past_budgets_for_post_polish() {
            let problem = fixture::build_problem();
            let seen_budget = Rc::new(Cell::new(0));
            let seen_beyond = Rc::new(Cell::new(None));
            let total_budget = work::Units::new(10_000);
            let ended = stub::run_stub_session(
                &problem,
                stub::StubConfig {
                    past_requested: total_budget,
                    seen_beyond: Rc::clone(&seen_beyond),
                    polish: Some(Box::new(stub::BudgetObserver {
                        seen_budget: Rc::clone(&seen_budget),
                        proposal: Some(point::Point::new(vec![0, 1, 0, 0])),
                    })),
                    total_budget,
                    past_setting: schedule::Past::Budgets(1),
                    ..stub::StubConfig::default()
                },
            );

            assert_eq!(seen_beyond.get(), Some(8_000));
            assert_eq!(seen_budget.get(), 2_000);
            let lex::End::Solved { records, .. } = ended else {
                panic!("expected solved");
            };
            assert_eq!(records.first().unwrap().status(), record::Status::Proven);
            assert_eq!(
                records.get(1).unwrap().value(),
                Some(value::Value::from(970))
            );
        }

        #[test]
        fn plain_solve_without_post_polish_keeps_full_past_allowance() {
            let problem = fixture::build_problem();
            let seen_beyond = Rc::new(Cell::new(None));
            let total_budget = work::Units::new(10_000);
            let _ = stub::run_stub_session(
                &problem,
                stub::StubConfig {
                    past_requested: total_budget,
                    seen_beyond: Rc::clone(&seen_beyond),
                    polish: None,
                    total_budget,
                    past_setting: schedule::Past::Budgets(1),
                    ..stub::StubConfig::default()
                },
            );

            assert_eq!(seen_beyond.get(), Some(10_000));
        }

        #[test]
        fn small_past_share_leaves_eighty_percent_for_levels_and_twenty_percent_for_post_polish() {
            let problem = fixture::build_problem();
            let seen_budget = Rc::new(Cell::new(0));
            let seen_beyond = Rc::new(Cell::new(None));
            let total_budget = work::Units::new(10_000);
            let share = ratio::Ratio::new(1, 10).unwrap();
            let _ = stub::run_stub_session(
                &problem,
                stub::StubConfig {
                    past_requested: total_budget,
                    seen_beyond: Rc::clone(&seen_beyond),
                    polish: Some(Box::new(stub::BudgetObserver {
                        seen_budget: Rc::clone(&seen_budget),
                        proposal: None,
                    })),
                    total_budget,
                    past_setting: schedule::Past::Share(share),
                    ..stub::StubConfig::default()
                },
            );

            assert_eq!(seen_beyond.get(), Some(800));
            assert_eq!(seen_budget.get(), 200);
        }

        #[test]
        fn reserved_tail_under_past_budgets_zero_does_not_run_post_polish() {
            let problem = fixture::build_problem();
            let seen_budget = Rc::new(Cell::new(u64::MAX));
            let ended = stub::run_stub_session(
                &problem,
                stub::StubConfig {
                    polish: Some(Box::new(stub::BudgetObserver {
                        seen_budget: Rc::clone(&seen_budget),
                        proposal: Some(point::Point::new(vec![0, 1, 0, 0])),
                    })),
                    total_budget: work::Units::new(10_000),
                    past_setting: schedule::Past::Budgets(0),
                    ..stub::StubConfig::default()
                },
            );

            assert_eq!(seen_budget.get(), u64::MAX);
            let lex::End::Solved { records, .. } = ended else {
                panic!("expected solved");
            };
            assert_eq!(
                records.get(1).unwrap().value(),
                Some(value::Value::from(1000))
            );
        }
    }
}
