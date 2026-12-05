//! Core branch-and-bound portfolio member with side-by-side mend, root RENS, and tree-node RINS.
//!
//! # References
//!
//! - Emilie Danna, Edward Rothberg, Claude Le Pape (2005). Exploring relaxation induced neighborhoods to improve MIP solutions. Mathematical Programming 102(1):71-90.
//! - Timo Berthold (2014). RENS: the optimal rounding. Mathematical Programming Computation 6(1):33-54.
//! - T. Berthold (2006). Primal Heuristics for Mixed Integer Programs. Diploma thesis, Technische Universität Berlin (carried out at Zuse Institute Berlin).
//! - G. Hendel (2022). Adaptive large neighborhood search for mixed integer programming. Mathematical Programming Computation 14(2):185-221.

use std::sync::Arc;
use std::time::Instant;

use milp_core::control::{self, tally, work};
use milp_core::invariant;
use milp_core::model::{level, problem, value};
use milp_core::space::method as core_method;
use milp_core::space::{point, record, start};

use crate::heur::{allowance, ledger as heur_ledger};
use crate::member::neighbourhood::{child, run};
use crate::member::{self, beside};
use crate::node::pending;
use crate::portfolio::method;
use crate::state;
use crate::tree::{constants, lowered};

/// Lazy problem builder invoked on the core search member's first slice.
pub type Form<'p, H> = Box<dyn FnMut() -> Result<core_method::Formed<H>, invariant::Error> + 'p>;

/// Domain sink notified of remaining open branch-and-bound nodes after each search slice.
pub trait Outstanding {
    /// Records the current count of open nodes (`None` between levels) for progress reporting.
    fn outstanding(&mut self, open: Option<u64>);
}

/// Core branch-and-bound portfolio member hosting optional side-by-side repair, root RENS, and
/// tree-node RINS.
pub struct Search<'p, H: lowered::Lowered, D: state::Domain> {
    core: crate::tree::Search<Form<'p, H>, H>,
    beside: beside::Beside<'p, D>,
    tree: Option<Tree<'p, H>>,
}

impl<'p, H: lowered::Lowered, D: state::Domain> Search<'p, H, D> {
    /// Creates a branch-and-bound member from its problem builder, search constants, optional
    /// unheld repair factory, and optional root-RENS and tree-node RINS neighbourhood search.
    pub fn new(
        form: Form<'p, H>,
        constants: constants::Constants,
        mend: Option<beside::Factory<'p, D>>,
        tree: Option<Tree<'p, H>>,
    ) -> Search<'p, H, D> {
        Search {
            core: crate::tree::Search::new(form, constants),
            beside: beside::Beside::new(mend),
            tree,
        }
    }

    /// Exposes the underlying branch-and-bound tree for white-box tests.
    #[cfg(feature = "testing")]
    #[cfg_attr(docsrs, doc(cfg(feature = "testing")))]
    pub fn tree(&self) -> Option<&crate::tree::Tree> {
        self.core.tree()
    }
}

impl<'p, H, D> member::Member<D> for Search<'p, H, D>
where
    H: lowered::Lowered,
    D: state::Domain<Method = method::Kind, Witness = H::Witness> + Outstanding,
{
    fn name(&self) -> method::Kind {
        method::Kind::BranchAndBound
    }

    fn setup(&self) -> member::Setup {
        member::Setup::Never
    }

    fn close(&mut self, state: &mut state::MipState<D>) -> Result<work::Units, invariant::Error> {
        if self.core.pending() == pending::Pending::No {
            return Ok(work::Units::new(0));
        }
        state.advancing(method::Kind::BranchAndBound);

        self.core.close(state)
    }

    fn applicability(&self, level: level::Id) -> core_method::Applicability {
        milp_core::space::method::Method::applicability(&self.core, level)
    }

    fn advance(
        &mut self,
        state: &mut state::MipState<D>,
        slice: work::Units,
    ) -> Result<core_method::Progress, invariant::Error> {
        state.advancing(method::Kind::BranchAndBound);
        if let Some(spent) = self.beside.advance(state, slice)? {
            return Ok(core_method::Progress::Working {
                spent,
                apart: work::Units::new(0),
                setup: work::Units::new(0),
            });
        }
        if let Some(tree) = self.tree.as_mut()
            && let Some(spent) = tree.advance(state)?
        {
            return Ok(core_method::Progress::Working {
                spent,
                apart: work::Units::new(0),
                setup: work::Units::new(0),
            });
        }
        let progress = match self.tree.as_mut() {
            Some(tree) => {
                let mut run_rens = |state: &mut state::MipState<D>,
                                    level: level::Id,
                                    reference: &point::Relaxed,
                                    cap: work::Units| {
                    tree.advance_sprint_rens(state, level, reference, cap)
                };
                self.core.advance_with(state, slice, Some(&mut run_rens))
            }
            None => self.core.advance_with(state, slice, None),
        };
        state.domain_mut().outstanding(self.core.outstanding());
        if let Ok(
            core_method::Progress::Working { spent, apart, .. }
            | core_method::Progress::Finished { spent, apart }
            | core_method::Progress::Stopped { spent, apart, .. },
        ) = progress
        {
            if apart.get() > 0 {
                // Set-aside work (such as trial-LP work excluded from the slice budget) stays
                // outside the slice share and is booked into `tally.past()`.
                milp_core::space::shared::Shared::count(state, tally::Tally::passed(apart));
            }
            self.beside.core(spent);
            if let Some(tree) = self.tree.as_mut() {
                let level = milp_core::space::shared::Shared::level(state).id();
                let open = milp_core::space::shared::Shared::open(state);
                let node_point = self.core.node_point(level);
                let root_point = (open && state.incumbent().is_none() && tree.wants_root(level))
                    .then(|| self.core.root_point(level, open))
                    .flatten();
                tree.after(level, spent, node_point, root_point);
            }
        }

        progress
    }

    fn runs_on(&self, state: &state::MipState<D>) -> Option<work::Units> {
        self.core.runs_on(state)
    }

    fn steer(&self, state: &state::MipState<D>) -> Option<member::Steer> {
        self.core
            .root_point(
                milp_core::space::shared::Shared::level(state).id(),
                milp_core::space::shared::Shared::open(state),
            )
            .map(member::Steer::Vertex)
    }

    fn basis(&self, level: level::Id) -> Option<start::Start> {
        self.core.root_basis(level)
    }

    fn rescue_pump(
        &mut self,
        state: &mut state::MipState<D>,
        cap: work::Units,
    ) -> Result<work::Units, invariant::Error> {
        state.advancing(method::Kind::Construction);
        let took = Instant::now();
        let spent = self.core.rescue_pump(state, cap)?;
        milp_core::space::record::Recorder::time(
            state.domain_mut(),
            record::Span::Action(took.elapsed()),
        );
        state.charge(spent);

        Ok(spent)
    }
}

/// Root RENS and tree-node RINS neighbourhood search interleaved with [`Search`] slices under a
/// deterministic work allowance.
pub struct Tree<'p, A: lowered::Lowered> {
    run: run::Run<'p, A>,
    config: TreeConfig,
    formed: Option<FormedTree<A>>,
    cursor: TreeCursor,
}

impl<'p, A: lowered::Lowered> Tree<'p, A> {
    // Upper bound on root RENS work cap in multiples of `grain`.
    const RENS_MAX_GRAINS: u64 = 64;

    /// Creates a root-RENS and tree-node RINS neighbourhood search driven by `run`, `allowance`,
    /// and `weights`.
    pub fn new(
        run: run::Run<'p, A>,
        allowance: allowance::Allowance,
        weights: work::Weights,
    ) -> Tree<'p, A> {
        Tree {
            run,
            config: TreeConfig {
                allowance,
                weights,
                tree_rens_grains: Self::RENS_MAX_GRAINS,
            },
            formed: None,
            cursor: TreeCursor::default(),
        }
    }

    /// Configures the work cap in multiples of `grain` used by periodic no-incumbent tree RENS.
    pub fn with_tree_rens_grains(mut self, grains: u64) -> Tree<'p, A> {
        self.config.tree_rens_grains = grains.max(1);
        self
    }

    pub(crate) fn wants_root(&self, level: level::Id) -> bool {
        self.cursor.level != Some(level) || !matches!(self.cursor.rens, RensState::Done)
    }

    pub(crate) fn after(
        &mut self,
        level: level::Id,
        spent: work::Units,
        lent: Option<point::Relaxed>,
        root: Option<point::Relaxed>,
    ) {
        self.at(level);
        self.cursor.core = self.cursor.core.add(spent);
        if lent.is_some() {
            self.cursor.lent = lent;
        }
        if !matches!(self.cursor.rens, RensState::Done)
            && let Some(root) = root
        {
            self.cursor.rens = RensState::Ready(root);
        }
    }

    pub(crate) fn advance<K>(
        &mut self,
        state: &mut state::MipState<K>,
    ) -> Result<Option<work::Units>, invariant::Error>
    where
        K: state::Domain<Method = method::Kind, Witness = A::Witness>,
    {
        let level = milp_core::space::shared::Shared::level(state).id();
        self.at(level);
        if let Some(reference) = self.cursor.rens.take_ready()
            && state.incumbent().is_none()
            && milp_core::space::shared::Shared::open(state)
            && self.cursor.core.get() > 0
        {
            return self.advance_rens(state, level, reference, Self::RENS_MAX_GRAINS);
        }
        if state.incumbent().is_none()
            && milp_core::space::shared::Shared::open(state)
            && self.cursor.core.get() > 0
            && let Some(reference) = self.cursor.lent.take()
        {
            return self.advance_rens(state, level, reference, self.config.tree_rens_grains);
        }

        self.advance_rins(state, level)
    }

    pub(crate) fn advance_sprint_rens<K>(
        &mut self,
        state: &mut state::MipState<K>,
        level: level::Id,
        reference: &point::Relaxed,
        cap: work::Units,
    ) -> Result<work::Units, invariant::Error>
    where
        K: state::Domain<Method = method::Kind, Witness = A::Witness>,
    {
        let max_rens =
            work::Units::new(self.run.grain().get().saturating_mul(Self::RENS_MAX_GRAINS));
        let capped = cap.min(max_rens);
        self.cursor.rens = RensState::Done;
        Ok(self
            .advance_rens_within(
                state,
                level,
                reference,
                capped,
                child::ChildStop::FirstIncumbent,
            )?
            .unwrap_or_else(|| work::Units::new(0)))
    }

    fn advance_rens<K>(
        &mut self,
        state: &mut state::MipState<K>,
        level: level::Id,
        reference: point::Relaxed,
        max_grains: u64,
    ) -> Result<Option<work::Units>, invariant::Error>
    where
        K: state::Domain<Method = method::Kind, Witness = A::Witness>,
    {
        let max_rens = work::Units::new(self.run.grain().get().saturating_mul(max_grains));
        let cap = self
            .config
            .allowance
            .cap(&self.cursor.ledger, self.cursor.core)
            .unwrap_or_else(|| self.run.settings().cap(self.cursor.core, self.run.grain()))
            .min(self.config.allowance.most)
            .min(max_rens);
        self.advance_rens_within(state, level, &reference, cap, child::ChildStop::Best)
    }

    fn advance_rens_within<K>(
        &mut self,
        state: &mut state::MipState<K>,
        level: level::Id,
        reference: &point::Relaxed,
        cap: work::Units,
        stop: child::ChildStop,
    ) -> Result<Option<work::Units>, invariant::Error>
    where
        K: state::Domain<Method = method::Kind, Witness = A::Witness>,
    {
        self.at(level);
        if cap.get() == 0 {
            return Ok(None);
        }
        let Some(formed) = self.ensure_formed(state)? else {
            return Ok(None);
        };
        let Some(formed_tree) = self.formed.as_ref() else {
            return Ok(None);
        };

        let took = Instant::now();
        let searched = self.run.search_rens(
            state,
            run::RensRequest {
                mip: &formed_tree.mip,
                acceptor: &formed_tree.acceptor,
                reference,
                cap,
                stop,
                mode: run::RunMode::Active,
            },
        )?;
        tracing::info!(
            target: "crate::tree",
            level = level.get(),
            kind = "rens",
            integers = searched.integers(),
            fixed = searched.fixed(),
            cap = cap.get(),
            work = searched.spent().get(),
            nodes = searched.nodes(),
            worth = searched.worth().and_then(value::Value::integral),
            outcome = searched.outcome(),
            "tree"
        );
        if let Some(error) = searched.failed() {
            return Err(error);
        }
        milp_core::space::record::Recorder::time(
            state.domain_mut(),
            record::Span::Action(took.elapsed()),
        );
        milp_core::space::shared::Shared::count(
            state,
            searched
                .counted()
                .counts()
                .add(tally::Tally::improved(searched.spent())),
        );
        let ran = searched.spent();
        let spent = formed.add(ran);
        let made = searched.into_found();
        if ran.get() > 0 || made.is_some() {
            let outcome = match made.is_some() {
                true => heur_ledger::Found::Yes,
                false => heur_ledger::Found::Empty,
            };
            self.cursor.ledger = self.cursor.ledger.ran(spent, outcome);
        }
        if let Some(found) = made {
            let span = tracing::debug_span!(
                "heuristic",
                point = control::Point::Heuristic.name(),
                heuristic = "rens",
            );
            span.in_scope(|| milp_core::space::shared::Shared::offer(state, found.solution));
        }

        Ok((spent.get() > 0).then_some(spent))
    }

    fn advance_rins<K>(
        &mut self,
        state: &mut state::MipState<K>,
        level: level::Id,
    ) -> Result<Option<work::Units>, invariant::Error>
    where
        K: state::Domain<Method = method::Kind, Witness = A::Witness>,
    {
        let Some(reference) = self.cursor.lent.take() else {
            return Ok(None);
        };
        let Some(value) = milp_core::space::shared::Shared::value(state) else {
            return Ok(None);
        };
        if !milp_core::space::shared::Shared::open(state) {
            return Ok(None);
        }
        let Some(cap) = self
            .config
            .allowance
            .cap(&self.cursor.ledger, self.cursor.core)
        else {
            return Ok(None);
        };
        let Some(kept) = state
            .incumbent()
            .map(|incumbent| incumbent.solution().point().clone())
        else {
            return Ok(None);
        };
        let Some(formed) = self.ensure_formed(state)? else {
            return Ok(None);
        };
        let Some(formed_tree) = self.formed.as_ref() else {
            return Ok(None);
        };

        let took = Instant::now();
        let searched = self.run.search(
            state,
            run::SearchRequest {
                mip: &formed_tree.mip,
                acceptor: &formed_tree.acceptor,
                reference: &reference,
                kept: &kept,
                cap,
                mode: run::RunMode::Active,
            },
        )?;
        tracing::info!(
            target: "crate::tree",
            level = level.get(),
            kind = "rins",
            value = value.integral(),
            integers = searched.integers(),
            fixed = searched.fixed(),
            cap = cap.get(),
            work = searched.spent().get(),
            nodes = searched.nodes(),
            worth = searched.worth().and_then(value::Value::integral),
            outcome = searched.outcome(),
            "tree"
        );
        if let Some(error) = searched.failed() {
            return Err(error);
        }
        milp_core::space::record::Recorder::time(
            state.domain_mut(),
            record::Span::Action(took.elapsed()),
        );
        milp_core::space::shared::Shared::count(
            state,
            searched
                .counted()
                .counts()
                .add(tally::Tally::improved(searched.spent())),
        );
        let ran = searched.spent();
        let spent = formed.add(ran);
        let made = searched.into_found();
        let point = made.is_some();
        let found = made.filter(|found| found.worth < value);
        if ran.get() > 0 || found.is_some() {
            let outcome = match (found.is_some(), point) {
                (true, _) => heur_ledger::Found::Yes,
                (false, true) => heur_ledger::Found::Refused,
                (false, false) => heur_ledger::Found::Empty,
            };
            self.cursor.ledger = self.cursor.ledger.ran(spent, outcome);
        }
        if let Some(found) = found {
            // Offered as the search member's own, which hosts the run and pays for its slice.
            let span = tracing::debug_span!(
                "heuristic",
                point = control::Point::Heuristic.name(),
                heuristic = "tree",
            );
            span.in_scope(|| milp_core::space::shared::Shared::offer(state, found.solution));
        }

        Ok((spent.get() > 0).then_some(spent))
    }

    fn ensure_formed<K>(
        &mut self,
        state: &mut state::MipState<K>,
    ) -> Result<Option<work::Units>, invariant::Error>
    where
        K: state::Domain<Method = method::Kind, Witness = A::Witness>,
    {
        if self.formed.is_some() {
            return Ok(Some(work::Units::new(0)));
        }
        let Some((mip, acceptor, read)) = self.run.form()? else {
            return Ok(None);
        };
        self.formed = Some(FormedTree { mip, acceptor });
        let formed = self.config.weights.read(read);
        milp_core::space::shared::Shared::count(
            state,
            tally::Tally::read(read).add(tally::Tally::charged(formed)),
        );

        Ok(Some(formed))
    }

    fn at(&mut self, level: level::Id) {
        if self.cursor.level != Some(level) {
            self.cursor.level = Some(level);
            self.cursor.ledger = heur_ledger::Ledger::default();
            self.cursor.core = work::Units::new(0);
            self.cursor.lent = None;
            self.cursor.rens = RensState::Pending;
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct TreeConfig {
    allowance: allowance::Allowance,
    weights: work::Weights,
    tree_rens_grains: u64,
}

struct FormedTree<A> {
    mip: Arc<problem::MipProblem>,
    acceptor: A,
}

#[derive(Default)]
enum RensState {
    #[default]
    Pending,
    Ready(point::Relaxed),
    Done,
}

impl RensState {
    fn take_ready(&mut self) -> Option<point::Relaxed> {
        match self {
            RensState::Ready(_) => match std::mem::replace(self, RensState::Done) {
                RensState::Ready(point) => Some(point),
                RensState::Pending | RensState::Done => None,
            },
            RensState::Pending | RensState::Done => None,
        }
    }
}

#[derive(Default)]
struct TreeCursor {
    level: Option<level::Id>,
    ledger: heur_ledger::Ledger,
    core: work::Units,
    lent: Option<point::Relaxed>,
    rens: RensState,
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::Mutex;

    use tracing::field::{Field, Visit};
    use tracing::{Event, Metadata, Subscriber, span};

    use milp_core::certificate::proof;
    use milp_core::control::{job, net, work};
    use milp_core::cut::base;
    use milp_core::cut::families;
    use milp_core::cut::gomory::settings as gomory_settings;
    use milp_core::model::{builder, column, level, problem, ratio, row, value};
    use milp_core::space::method as core_method;
    use milp_core::space::method::Method as _;
    use milp_core::space::{self, acceptor, hold, point, solution};
    use milp_core::testing::lexicographic;
    use milp_core::{cut, invariant};
    use milp_simplex::{column as engine_column, row as engine_row};

    use crate::heur::allowance;
    use crate::ledger::{self, kept};
    use crate::lex::levels;
    use crate::member::Member as _;
    use crate::member::neighbourhood;
    use crate::member::neighbourhood::run as neighbourhood_run;
    use crate::member::search;
    use crate::portfolio::method;
    use crate::state;
    use crate::tree::constants;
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

    fn make_state(problem: &Arc<problem::MipProblem>) -> state::MipState<kept::Kept<TestHook>> {
        let first = level::Id::new(0);

        state::MipState::new(
            kept::Kept::new(TestHook(Arc::clone(problem)), first),
            level::View::new(first, level::Position::Last),
            method::Kind::BranchAndBound,
        )
    }

    fn gomory_apart_constants() -> constants::Constants {
        let families = families::Families::of(families::Mode::On).with(cut::Family::Gomory);
        let gomory = gomory_settings::Settings {
            limit: gomory_settings::Limit::Own(ratio::Ratio::new(1, 1).unwrap()),
            progress: gomory_settings::Progress::Grid,
            aside: gomory_settings::Aside::Apart,
            ..gomory_settings::Settings::default()
        };

        let search_settings = crate::tree::settings::Settings {
            diving: crate::tree::settings::Diving {
                budget: work::Units::new(0),
                ..crate::tree::settings::Diving::default()
            },
            ..crate::tree::settings::Settings::default()
        };

        constants::Constants::new(
            families,
            gomory,
            milp_core::cut::settings::Settings::default(),
            search_settings,
            work::Weights::default(),
            work::Grain::new(work::Units::new(1_000), work::Units::new(1_000)),
            net::SafetyNet::Off,
        )
    }

    fn form_ready(problem: &Arc<problem::MipProblem>) -> search::Form<'static, TestAcceptor> {
        let problem = Arc::clone(problem);

        Box::new(move || {
            Ok(core_method::Formed::Ready(
                Arc::clone(&problem),
                TestAcceptor(Arc::clone(&problem)),
                core_method::Read::default(),
            ))
        })
    }

    fn fractional_root_problem() -> Arc<problem::MipProblem> {
        // Symmetric 3-integer covering system whose LP optimum is x = y = z = 5/7 (value 15/7) and
        // whose integer optimum is 3, forcing root Gomory cuts and a trial LP check.
        let mut built = builder::Builder::new();
        let box_range = engine_column::Bounds::new(0, 5).unwrap();
        let x = built
            .column(box_range, column::Integrality::Integer)
            .unwrap();
        let y = built
            .column(box_range, column::Integrality::Integer)
            .unwrap();
        let z = built
            .column(box_range, column::Integrality::Integer)
            .unwrap();
        built
            .row(
                vec![(x, 2), (y, 3), (z, 2)],
                engine_row::Range::AtLeast(5),
                row::Origin::Model(row::Tag::new(0)),
            )
            .unwrap();
        built
            .row(
                vec![(x, 3), (y, 2), (z, 2)],
                engine_row::Range::AtLeast(5),
                row::Origin::Model(row::Tag::new(1)),
            )
            .unwrap();
        built
            .row(
                vec![(x, 2), (y, 2), (z, 3)],
                engine_row::Range::AtLeast(5),
                row::Origin::Model(row::Tag::new(2)),
            )
            .unwrap();
        let objective = built.objective(vec![(x, 1), (y, 1), (z, 1)]).unwrap();
        built
            .level(level::Level::new(
                objective,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();

        Arc::new(built.build())
    }

    // When `Search::advance` returns nonzero set-aside (`apart`) work from Gomory `Aside::Apart`,
    // `tally.past()` increases by the exact `apart` amount without altering `spent`, active
    // `Job::measured()` / `TickClock`, `state.past()`, or double-booking into `setup` or
    // `improvement`.
    #[test]
    fn search_advance_books_apart_work_into_tally_past() {
        let slice = work::Units::new(1_000);
        let constants = gomory_apart_constants();
        let problem = fractional_root_problem();

        let mut member = search::Search::new(form_ready(&problem), constants, None, None);
        let mut member_state = make_state(&problem);
        let member_job = job::Job::new(work::Limit::At(work::Units::new(u64::MAX)), None);
        member_state.lend(member_job.clone());

        let mut raw = crate::tree::Search::new(form_ready(&problem), constants);
        let mut raw_state = make_state(&problem);
        let raw_job = job::Job::new(work::Limit::At(work::Units::new(u64::MAX)), None);
        raw_state.lend(raw_job.clone());

        let mut total_apart = work::Units::new(0);
        let mut apart_slices = 0_usize;

        for _ in 0..32 {
            let before = member_state.domain().ledger().tally();
            let member_progress = member.advance(&mut member_state, slice).unwrap();
            let after = member_state.domain().ledger().tally();

            let raw_progress = raw.advance(&mut raw_state, slice).unwrap();
            let raw_after = raw_state.domain().ledger().tally();
            assert_eq!(
                member_progress, raw_progress,
                "tally booking must not alter progress or spent"
            );

            let (spent, apart, ended) = match member_progress {
                core_method::Progress::Working { spent, apart, .. } => (spent, apart, false),
                core_method::Progress::Finished { spent, apart }
                | core_method::Progress::Stopped { spent, apart, .. } => (spent, apart, true),
            };
            member_state.charge(spent);
            member_state.set_aside(apart);
            raw_state.charge(spent);
            raw_state.set_aside(apart);

            assert_eq!(
                after.past(),
                before.past().add(apart),
                "tally.past() must increase by exact apart"
            );
            assert_eq!(
                after.setup(),
                raw_after.setup(),
                "apart must not double-book into tally.setup()"
            );
            assert_eq!(
                after.improvement(),
                raw_after.improvement(),
                "apart must not double-book into tally.improvement()"
            );
            assert_eq!(
                after.counts(),
                raw_after.counts(),
                "apart booking must leave all raw tally counters identical"
            );
            assert_eq!(
                member_job.measured(),
                raw_job.measured(),
                "apart booking must leave active Job::measured() unchanged"
            );
            assert_eq!(
                member_job.tick_clock(),
                raw_job.tick_clock(),
                "apart booking must leave active Job::tick_clock() unchanged"
            );
            assert_eq!(
                member_state.past(),
                work::Units::new(0),
                "Search::advance must not mutate state.past()"
            );
            if apart.get() > 0 {
                apart_slices += 1;
                total_apart = total_apart.add(apart);
                assert_eq!(
                    raw_after.past(),
                    work::Units::new(0),
                    "raw core Search does not book tally.past() itself"
                );
            }

            if ended || !milp_core::space::shared::Shared::open(&member_state) {
                break;
            }
        }

        assert!(
            apart_slices > 0 && total_apart.get() > 0,
            "expected at least one Gomory Aside::Apart slice with apart > 0"
        );
    }

    #[derive(Clone, Debug, Default)]
    struct TreeEventRecord {
        kind: Option<String>,
        outcome: Option<String>,
    }

    struct TreeEventCapture {
        events: Arc<Mutex<Vec<TreeEventRecord>>>,
    }

    impl Subscriber for TreeEventCapture {
        fn enabled(&self, metadata: &Metadata<'_>) -> bool {
            metadata.target() == "crate::tree"
        }

        fn new_span(&self, _span: &span::Attributes<'_>) -> span::Id {
            span::Id::from_u64(1)
        }

        fn record(&self, _span: &span::Id, _values: &span::Record<'_>) {}

        fn record_follows_from(&self, _span: &span::Id, _follows: &span::Id) {}

        fn event(&self, event: &Event<'_>) {
            if event.metadata().target() != "crate::tree" {
                return;
            }
            struct Visitor(TreeEventRecord);
            impl Visit for Visitor {
                fn record_str(&mut self, field: &Field, value: &str) {
                    match field.name() {
                        "kind" => self.0.kind = Some(value.to_owned()),
                        "outcome" => self.0.outcome = Some(value.to_owned()),
                        _ => {}
                    }
                }

                fn record_debug(&mut self, _field: &Field, _value: &dyn std::fmt::Debug) {}
            }
            let mut visitor = Visitor(TreeEventRecord::default());
            event.record(&mut visitor);
            self.events.lock().unwrap().push(visitor.0);
        }

        fn enter(&self, _span: &span::Id) {}

        fn exit(&self, _span: &span::Id) {}
    }

    fn rens_target_problem() -> Arc<problem::MipProblem> {
        // Two binary columns (a, b) with high cost fix to 0 at the root LP, while three general
        // integers (x, y, z) in [0, 5] take fractional value 5/7: 2/5 = 40% >= 1/4 fixed and 3 free
        // narrowed to [0, 1], with integer optimum (0, 0, 1, 1, 1) of value 3.
        let mut built = builder::Builder::new();
        let binary = engine_column::Bounds::new(0, 1).unwrap();
        let general = engine_column::Bounds::new(0, 5).unwrap();
        let a = built.column(binary, column::Integrality::Integer).unwrap();
        let b = built.column(binary, column::Integrality::Integer).unwrap();
        let x = built.column(general, column::Integrality::Integer).unwrap();
        let y = built.column(general, column::Integrality::Integer).unwrap();
        let z = built.column(general, column::Integrality::Integer).unwrap();
        for (tag, coeffs) in [
            (0, [(x, 2), (y, 3), (z, 2)]),
            (1, [(x, 3), (y, 2), (z, 2)]),
            (2, [(x, 2), (y, 2), (z, 3)]),
        ] {
            built
                .row(
                    vec![(a, 1), (b, 1), coeffs[0], coeffs[1], coeffs[2]],
                    engine_row::Range::AtLeast(5),
                    row::Origin::Model(row::Tag::new(tag)),
                )
                .unwrap();
        }
        let objective = built
            .objective(vec![(a, 100), (b, 100), (x, 1), (y, 1), (z, 1)])
            .unwrap();
        built
            .level(level::Level::new(
                objective,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();

        Arc::new(built.build())
    }

    #[test]
    fn root_rens_finds_an_incumbent_and_runs_at_most_once_per_level() {
        let problem = rens_target_problem();
        let grain = work::Units::new(1_024);
        let search_cfg = search_settings::Settings {
            diving: search_settings::Diving {
                budget: work::Units::new(0),
                ..search_settings::Diving::default()
            },
            level: search_settings::Level {
                lend: search_settings::Lend::Undecided,
                ..search_settings::Level::default()
            },
            frontier: search_settings::Frontier {
                rins: search_tree::Tree::rins(
                    search_settings::Nodes::new(64),
                    search_settings::Nodes::new(32),
                    search_settings::Nodes::new(16),
                    ratio::Ratio::new(1, 10).unwrap(),
                    grain,
                ),
                ..search_settings::Frontier::default()
            },
            ..search_settings::Settings::default()
        };
        let parent_constants = constants::Constants::new(
            families::Families::of(families::Mode::Off),
            gomory_settings::Settings::default(),
            milp_core::cut::settings::Settings::default(),
            search_cfg,
            work::Weights::default(),
            work::Grain::new(grain, grain),
            net::SafetyNet::Off,
        );
        let child_constants = constants::Constants::new(
            families::Families::of(families::Mode::Off),
            gomory_settings::Settings::default(),
            milp_core::cut::settings::Settings::default(),
            search_settings::Settings {
                frontier: search_settings::Frontier {
                    rins: search_tree::Tree::Off,
                    ..search_cfg.frontier
                },
                ..search_cfg
            },
            work::Weights::default(),
            work::Grain::new(grain, grain),
            net::SafetyNet::Off,
        );
        let build_prob = Arc::clone(&problem);
        let build = Box::new(move || {
            Ok(Some((
                Arc::clone(&build_prob),
                TestAcceptor(Arc::clone(&build_prob)),
                0_u64,
            )))
        });
        let tree_run = neighbourhood_run::Run::new(
            build,
            neighbourhood::Settings {
                switch: neighbourhood::Switch::On,
                floor: ratio::Ratio::new(1, 4).unwrap(),
                ..neighbourhood::Settings::default()
            },
            milp_core::presolve::settings::Settings::on(),
            child_constants,
            child_constants,
            grain,
        );
        let tree_allow = allowance::Allowance {
            share: ratio::Ratio::new(1, 10).unwrap(),
            offset: work::Units::new(0),
            boost: ratio::Ratio::new(1, 1).unwrap(),
            boost_cap: ratio::Ratio::new(1, 1).unwrap(),
            mult: 2,
            least: grain,
            most: work::Units::new(grain.get().saturating_mul(128)),
        };
        let tree = search::Tree::new(tree_run, tree_allow, work::Weights::default());
        let mut member =
            search::Search::new(form_ready(&problem), parent_constants, None, Some(tree));
        let mut state = make_state(&problem);

        let captured = Arc::new(Mutex::new(Vec::new()));
        let subscriber = TreeEventCapture {
            events: Arc::clone(&captured),
        };
        let slice = work::Units::new(1);
        tracing::subscriber::with_default(subscriber, || {
            for _ in 0..256 {
                let progress = member.advance(&mut state, slice).unwrap();
                let (spent, ended) = match progress {
                    core_method::Progress::Working { spent, .. } => (spent, false),
                    core_method::Progress::Finished { spent, .. }
                    | core_method::Progress::Stopped { spent, .. } => (spent, true),
                };
                state.charge(spent);
                if ended || !milp_core::space::shared::Shared::open(&state) {
                    break;
                }
            }
        });

        let events = captured.lock().unwrap();
        let rens_events: Vec<&TreeEventRecord> = events
            .iter()
            .filter(|e| e.kind.as_deref() == Some("rens"))
            .collect();
        assert_eq!(
            rens_events.len(),
            1,
            "root RENS must run exactly once on the level, got {events:?}"
        );
        assert_eq!(
            rens_events.first().and_then(|e| e.outcome.as_deref()),
            Some("found"),
            "root RENS must find an incumbent on the fractional-root problem"
        );
        assert_eq!(state.value(), Some(value::Value::from(3)));
    }
}
