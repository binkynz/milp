//! Calibrated portfolio preset assembler (`Portfolio`) producing a [`case::Case`] from caller
//! formations and [`settings::Settings`].

use milp_core::control::{net, work};

use crate::ledger::{self, kept};
use crate::lex::{case, post};
use crate::member::neighbourhood::run;
use crate::member::{
    self, beside, blocks, coverdrop, first_point, guided_repair, improve, neighbourhood, opendrop,
    rescue, search, seed, steered,
};
use crate::portfolio::method;
use crate::tree::settings::tree;
use crate::tree::{constants, lowered};
use crate::{settings, state};

/// Caller-supplied formations and hooks assembled into a [`case::Case`] by [`Portfolio::case`].
pub struct Portfolio<'p, A: lowered::Lowered, D: ledger::Hook> {
    /// Factory making a fresh stage-level problem build for non-search members and passes.
    pub build: member::Maker<'p, A>,
    /// Deferred formation closure building the presolved branch-and-bound search problem.
    pub search: search::Form<'p, A>,
    /// Additional caller-supplied portfolio members appended after built-in members.
    pub last: Vec<Box<dyn member::Member<kept::Kept<D>> + 'p>>,
    /// Reader exposing the unstaged original lowering for first-point construction stages.
    pub original: member::Original<'p>,
    /// Optional post-schedule polish hook run after the level loop finishes.
    pub post_polish: Option<Box<dyn post::PostPolish + 'p>>,
}

impl<'p, A, D> Portfolio<'p, A, D>
where
    A: lowered::Lowered + 'p,
    D: ledger::Hook<Witness = A::Witness> + 'p,
{
    /// Builds a [`Portfolio`] from `build` and `search`, with no extra members,
    /// no original-problem reader, and no post-schedule polish hook.
    pub fn new(build: member::Maker<'p, A>, search: search::Form<'p, A>) -> Portfolio<'p, A, D> {
        Portfolio {
            build,
            search,
            last: Vec::new(),
            original: Box::new(|| Ok(None)),
            post_polish: None,
        }
    }

    /// Assembles the pre-search pass, sequential member line-up, and post-member heuristic and
    /// polish passes into a runnable [`case::Case`].
    pub fn case(
        self,
        mut state: state::MipState<kept::Kept<D>>,
        weight: u64,
        settings: &settings::Settings,
        net: net::SafetyNet,
    ) -> case::Case<'p, A, D> {
        let Portfolio {
            build,
            search,
            last,
            original,
            post_polish,
        } = self;
        if let settings::Certificate::On { cap } = settings.certificate {
            state.domain_mut().collect(cap);
            state.own(|method| method == method::Kind::BranchAndBound);
        }
        // The weighted-violation repair runs beside the core solve only when post-member guided
        // repair is inactive.
        let rescue_seated = matches!(
            (settings.certificate, settings.heuristics.polish.rescue),
            (settings::Certificate::Off, rescue::Switch::On)
        );
        let guided_repair_seated = matches!(
            (
                settings.certificate,
                settings.heuristics.polish.guided_repair
            ),
            (settings::Certificate::Off, guided_repair::Switch::On)
        );
        let mend = (!guided_repair_seated)
            .then(|| beside::Breakout::factory(member::Maker::clone(&build), settings.weights));
        let pre_search = settings.heuristics.blocks.on().then(|| {
            blocks::Blocks::new(
                build(),
                settings.heuristics.blocks,
                settings.weights,
                work::Grain::new(settings.slice, settings.grain),
            )
        });
        let search_settings = match settings.certificate {
            settings::Certificate::Off => settings.search,
            settings::Certificate::On { .. } => crate::tree::settings::Settings {
                frontier: crate::tree::settings::Frontier {
                    rins: tree::Tree::Off,
                    ..settings.search.frontier
                },
                ..settings.search
            },
        };
        let constants = |net| {
            constants::Constants::new(
                settings.cuts,
                settings.gomory,
                settings.pool,
                search_settings,
                settings.weights,
                work::Grain::new(settings.slice, settings.grain),
                net,
            )
        };
        let child = |net| {
            constants::Constants::new(
                settings.cuts,
                settings.gomory,
                settings.pool,
                crate::tree::settings::Settings {
                    level: crate::tree::settings::Level {
                        root_sprint: crate::tree::propagate::Switch::Off,
                        ..settings.search.level
                    },
                    frontier: crate::tree::settings::Frontier {
                        rins: tree::Tree::Off,
                        ..settings.search.frontier
                    },
                    ..settings.search
                },
                settings.weights,
                work::Grain::new(settings.slice, settings.grain),
                net,
            )
        };
        let first = |net| {
            constants::Constants::new(
                settings.cuts,
                settings.gomory,
                settings.pool,
                crate::tree::settings::Settings {
                    level: crate::tree::settings::Level {
                        root_sprint: crate::tree::propagate::Switch::Off,
                        ..settings.search.level
                    },
                    frontier: crate::tree::settings::Frontier {
                        rins: tree::Tree::Off,
                        tree_rens: tree::TreeRens::Off,
                        polish_gap: crate::tree::propagate::Switch::Off,
                        restarts: crate::tree::settings::Restarts::Off,
                        ..settings.search.frontier
                    },
                    diving: crate::tree::settings::Diving {
                        budget: milp_core::control::work::Units::new(0),
                        rapid: crate::tree::propagate::Switch::Off,
                        lp_jump: crate::tree::propagate::Switch::Off,
                        ..settings.search.diving
                    },
                    ..settings.search
                },
                settings.weights,
                work::Grain::new(settings.slice, settings.grain),
                net,
            )
        };
        let tree = match (settings.certificate, settings.search.frontier.rins) {
            (settings::Certificate::On { .. }, _) | (_, tree::Tree::Off) => None,
            (settings::Certificate::Off, tree::Tree::Rins { allowance, .. }) => {
                let mut tree = search::Tree::new(
                    run::Run::new(
                        build(),
                        settings.heuristics.neighbourhood,
                        settings.presolve,
                        child(net),
                        child(net),
                        settings.grain,
                    ),
                    allowance,
                    settings.weights,
                );
                if let tree::TreeRens::Periodic { grains, .. } = settings.search.frontier.tree_rens
                {
                    tree = tree.with_tree_rens_grains(u64::from(grains));
                }
                Some(tree)
            }
        };
        let search: Box<dyn member::Member<kept::Kept<D>> + 'p> =
            Box::new(search::Search::new(search, constants(net), mend, tree));

        let passes = case::CasePasses {
            seed: seed::Seed::new(build(), settings.weights, settings.grain, net)
                .ruled(&settings.heuristics.polish),
            improve: improve::Improve::new(build(), settings.weights, settings.grain, net)
                .ruled(&settings.heuristics.polish),
            coverdrop: coverdrop::CoverDrop::new(build(), settings.weights, settings.grain, net)
                .ruled(&settings.heuristics.polish),
            steered: settings.heuristics.steered.after().then(|| {
                steered::Steered::new(
                    build(),
                    steered::SteeredConfig {
                        order: Vec::new(),
                        need: steered::Need::Any,
                        gate: settings.heuristics.steered.gate,
                        held: settings.heuristics.steered.held,
                        pass: settings.heuristics.steered.pass,
                        weights: settings.weights,
                        net,
                    },
                )
            }),
            opendrop: settings.heuristics.opendrop.on().then(|| {
                opendrop::OpenDrop::new(
                    build(),
                    settings.heuristics.opendrop,
                    settings.weights,
                    net,
                )
            }),
            neighbourhood: settings.heuristics.neighbourhood.runs().then(|| {
                Box::new(neighbourhood::Neighbourhood::new(
                    build(),
                    settings.heuristics.neighbourhood,
                    settings.weights,
                    settings.grain,
                    settings.presolve,
                    child(net),
                    child(neighbourhood::Neighbourhood::<A>::aside(net)),
                )) as Box<dyn neighbourhood::Polish<kept::Kept<D>> + 'p>
            }),
            order: vec![member::SteerKind::Vertex],
            settings: settings.heuristics.polish,
        };

        case::Case::new(
            state,
            std::iter::once(search).chain(last).collect(),
            passes,
            weight,
            first_point::FirstPoint::new(
                original,
                build(),
                settings.heuristics.first_point,
                settings.weights,
                settings.grain,
                Box::new(first_point::spawn::Spawn::new(
                    build(),
                    settings.heuristics.first_point.child_nodes,
                    settings.presolve,
                    first(net),
                    settings.grain,
                )),
            ),
        )
        .with_pre_search(pre_search)
        // Disable post-schedule polish and guided repair while collecting proofs so written proofs
        // remain sound.
        .with_post_polish(match settings.certificate {
            settings::Certificate::Off => post_polish.map(|polish| {
                let order = polish.order();
                post::Runner::new(
                    build(),
                    settings.weights,
                    settings.grain,
                    net,
                    order,
                    polish,
                )
            }),
            settings::Certificate::On { .. } => None,
        })
        .with_guided_repair(guided_repair_seated.then(|| {
            guided_repair::GuidedRepair::new(build(), settings.weights, settings.grain, net)
        }))
        .with_rescue(rescue_seated.then(|| {
            Box::new(rescue::Rescue::new(
                build(),
                settings.weights,
                settings.grain,
                net,
            )) as Box<dyn rescue::Polish<D> + 'p>
        }))
    }
}

#[cfg(test)]
mod tests {
    use std::rc::Rc;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use milp_core::certificate::proof;
    use milp_core::control::{memory, net, work};
    use milp_core::cut::base;
    use milp_core::invariant;
    use milp_core::model::{column, level, problem, ratio, row, value};
    use milp_core::space::method as core_method;
    use milp_core::space::{self, acceptor, hold, point, solution};
    use milp_core::testing::{covering, lexicographic};

    use crate::heur::allowance;
    use crate::ledger::{self, kept};
    use crate::lex;
    use crate::lex::levels;
    use crate::member::{self, blocks, first_point, guided_repair, neighbourhood, polish, steered};
    use crate::portfolio::{method, preset, schedule};
    use crate::settings;
    use crate::state;
    use crate::tree::settings as search_settings;
    use crate::tree::settings::tree as search_tree;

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

    impl base::BaseSource for TestAcceptor {}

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

    fn run_search_and_count_beside_builds(
        prob: &Arc<problem::MipProblem>,
        guided: guided_repair::Switch,
        certificate: settings::Certificate,
    ) -> usize {
        let beside_builds = Arc::new(AtomicUsize::new(0));
        let build_prob = Arc::clone(prob);
        let build_counter = Arc::clone(&beside_builds);
        let build: member::Maker<'static, TestAcceptor> = Rc::new(move || {
            let p = Arc::clone(&build_prob);
            let c = Arc::clone(&build_counter);
            Box::new(move || {
                c.fetch_add(1, Ordering::Relaxed);
                Ok(Some((Arc::clone(&p), TestAcceptor(Arc::clone(&p)), 0_u64)))
            })
        });

        let search_prob = Arc::clone(prob);
        let search_form = Box::new(move || {
            Ok(core_method::Formed::Ready(
                Arc::clone(&search_prob),
                TestAcceptor(Arc::clone(&search_prob)),
                core_method::Read::default(),
            ))
        });
        let original = Box::new(|| Ok(None));

        let defaults = settings::Settings::default();
        let cfg = settings::Settings {
            heuristics: settings::Heuristics {
                blocks: blocks::Settings {
                    switch: blocks::Switch::Off,
                    ..defaults.heuristics.blocks
                },
                steered: steered::Settings::default(),
                first_point: first_point::Settings::default(),
                polish: polish::Settings {
                    guided_repair: guided,
                    ..defaults.heuristics.polish
                },
                ..defaults.heuristics
            },
            certificate,
            slice: work::Units::new(128),
            ..defaults
        };

        let first = level::Id::new(0);
        let st = state::MipState::new(
            kept::Kept::new(TestHook(Arc::clone(prob)), first),
            level::View::new(first, level::Position::Last),
            method::Kind::BranchAndBound,
        );
        let portfolio = preset::Portfolio::<TestAcceptor, TestHook> {
            build,
            search: search_form,
            last: Vec::new(),
            original,
            post_polish: None,
        };
        let mut case = portfolio.case(st, 1, &cfg, net::SafetyNet::Off);
        let weighted = schedule::Weighted::new(cfg.slice, cfg.schedule);
        // Run a short budget spanning multiple slices before the root finishes so `Beside::advance`
        // fires whenever `mend` is seated (and never fires when `mend` is suppressed).
        let _ = case
            .run(
                level::View::new(first, level::Position::Last),
                weighted,
                work::Units::new(2_048),
                None,
                lex::Entry::Fresh,
                None,
            )
            .unwrap();

        beside_builds.load(Ordering::Relaxed)
    }

    #[test]
    fn portfolio_case_suppresses_beside_breakout_when_guided_repair_is_on() {
        let prob = Arc::new(
            covering::Covering::draw(1, 25, 15, covering::Mix::Many, covering::Aim::Cost)
                .problem()
                .expect("drawn covering problem"),
        );

        let cert_off = settings::Certificate::Off;
        let cert_on = settings::Certificate::On {
            cap: memory::Bytes::new(1 << 20),
        };

        let with_mend =
            run_search_and_count_beside_builds(&prob, guided_repair::Switch::Off, cert_off);
        assert!(
            with_mend > 0,
            "expected beside Breakout to run when guided_repair is Off"
        );

        let suppressed_by_guided =
            run_search_and_count_beside_builds(&prob, guided_repair::Switch::On, cert_off);
        assert_eq!(
            suppressed_by_guided, 0,
            "beside Breakout must be suppressed when guided_repair is seated"
        );

        let cert_keeps_mend =
            run_search_and_count_beside_builds(&prob, guided_repair::Switch::On, cert_on);
        assert!(
            cert_keeps_mend > 0,
            "beside Breakout must remain seated when Certificate::On disables guided_repair"
        );
    }

    fn run_case_with_tree(
        prob: &Arc<problem::MipProblem>,
        tree: search_tree::Tree,
        certificate: settings::Certificate,
    ) -> (usize, work::Units) {
        let builds = Arc::new(AtomicUsize::new(0));
        let build_prob = Arc::clone(prob);
        let build_counter = Arc::clone(&builds);
        let build: member::Maker<'static, TestAcceptor> = Rc::new(move || {
            let p = Arc::clone(&build_prob);
            let c = Arc::clone(&build_counter);
            Box::new(move || {
                c.fetch_add(1, Ordering::Relaxed);
                Ok(Some((Arc::clone(&p), TestAcceptor(Arc::clone(&p)), 0_u64)))
            })
        });

        let search_prob = Arc::clone(prob);
        let search_form = Box::new(move || {
            Ok(core_method::Formed::Ready(
                Arc::clone(&search_prob),
                TestAcceptor(Arc::clone(&search_prob)),
                core_method::Read::default(),
            ))
        });

        let defaults = settings::Settings::default();
        let cfg = settings::Settings {
            heuristics: settings::Heuristics {
                blocks: blocks::Settings {
                    switch: blocks::Switch::Off,
                    ..defaults.heuristics.blocks
                },
                steered: steered::Settings::default(),
                first_point: first_point::Settings::default(),
                neighbourhood: neighbourhood::Settings {
                    floor: ratio::Ratio::new(1, 4).unwrap(),
                    ..defaults.heuristics.neighbourhood
                },
                ..defaults.heuristics
            },
            search: search_settings::Settings {
                diving: search_settings::Diving {
                    budget: work::Units::new(0),
                    ..defaults.search.diving
                },
                frontier: search_settings::Frontier {
                    rins: tree,
                    ..defaults.search.frontier
                },
                ..defaults.search
            },
            certificate,
            slice: work::Units::new(256),
            ..defaults
        };

        let first = level::Id::new(0);
        let st = state::MipState::new(
            kept::Kept::new(TestHook(Arc::clone(prob)), first),
            level::View::new(first, level::Position::Last),
            method::Kind::BranchAndBound,
        );
        let portfolio = preset::Portfolio::<TestAcceptor, TestHook>::new(build, search_form);
        let mut case = portfolio.case(st, 1, &cfg, net::SafetyNet::Off);
        let weighted = schedule::Weighted::new(cfg.slice, cfg.schedule);
        let _ = case
            .run(
                level::View::new(first, level::Position::Last),
                weighted,
                work::Units::new(65_536),
                None,
                lex::Entry::Fresh,
                None,
            )
            .unwrap();

        (builds.load(Ordering::Relaxed), case.shared().spent())
    }

    #[test]
    fn portfolio_case_suppresses_tree_when_certificate_is_on_directly() {
        let prob = Arc::new(
            covering::Covering::draw(7, 40, 30, covering::Mix::Many, covering::Aim::Cost)
                .problem()
                .expect("drawn covering problem"),
        );
        let rins = search_tree::Tree::Rins {
            period: search_settings::Nodes::new(1),
            min_nodes: search_settings::Nodes::new(0),
            wait: search_settings::Nodes::new(0),
            allowance: allowance::Allowance {
                share: ratio::Ratio::new(1, 1).unwrap(),
                offset: work::Units::new(1 << 16),
                boost: ratio::Ratio::ZERO,
                boost_cap: ratio::Ratio::ZERO,
                mult: 0,
                least: work::Units::new(0),
                most: work::Units::new(1 << 16),
            },
        };
        let cert_off = settings::Certificate::Off;
        let cert_on = settings::Certificate::On {
            cap: memory::Bytes::new(1 << 20),
        };

        let off_no_cert = run_case_with_tree(&prob, search_tree::Tree::Off, cert_off);
        let rins_no_cert = run_case_with_tree(&prob, rins, cert_off);
        assert_ne!(
            rins_no_cert, off_no_cert,
            "expected tree neighbourhood search to fire on the test instance when Certificate::Off"
        );

        let off_under_cert = run_case_with_tree(&prob, search_tree::Tree::Off, cert_on);
        let rins_under_cert = run_case_with_tree(&prob, rins, cert_on);
        assert_eq!(
            rins_under_cert, off_under_cert,
            "Certificate::On set directly on Settings must suppress search::Tree and tree lending"
        );
    }
}
