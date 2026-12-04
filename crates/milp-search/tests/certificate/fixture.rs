use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;

use milp_core::certificate::proof;
use milp_core::control::{job, net, work};
use milp_core::cut::base;
use milp_core::invariant;
use milp_core::lp::hold as lp_hold;
use milp_core::lp::structure::split;
use milp_core::lp::structure::split::restriction;
use milp_core::model::{column, level, problem, row, value};
use milp_core::space::{self, acceptor, hold, point, solution};
use milp_core::testing::{lexicographic, lowered};
use milp_search::certificate::manifest;
use milp_search::formation::{self, pipeline};
use milp_search::ledger::{self, kept};
use milp_search::lex::levels;
use milp_search::lex::{self, component, session, watch};
use milp_search::portfolio;
use milp_search::portfolio::method;
use milp_search::settings;
use milp_search::state;

// The budget every drawn program proves every level under.
pub const BUDGET: u64 = 8_000_000;

pub type Component = component::Component<'static, formation::Layered<Oracle>, Ranker>;

// A caller's exact acceptor over its own problem, whose holds are its level rows alone: holding
// a level changes no box and no other row, but for a level with no row that costs one column at
// one, held as that column's cap. Lowered by the engine's own reading instead, a hold caps what
// the problem's rows imply, and the running level is capped at an incumbent.
#[derive(Clone, Debug)]
pub struct Oracle {
    problem: Arc<problem::MipProblem>,
    implied: Option<Rc<lp_hold::Implied>>,
    capped: Lowering,
}

// How a drawn program's holds are lowered: on the level rows alone, by the engine's reading of
// each hold alone, or by the engine's reading of each hold and of the running level's cap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lowering {
    Rows,
    Holds,
    Implied,
}

impl acceptor::Acceptor for Oracle {
    type Witness = point::Point;

    fn accept(
        &self,
        point: &point::Point,
        _meter: &mut work::Meter,
    ) -> Result<proof::Accepted<point::Point>, acceptor::Refusal> {
        match lexicographic::Lexicographic::new(&self.problem).meets(point) {
            true => Ok(proof::Accepted::new(point.clone(), self.rank(point))),
            false => Err(acceptor::Refusal::new()),
        }
    }

    fn rank(&self, witness: &point::Point) -> solution::Rank {
        solution::Rank::new(
            lexicographic::Lexicographic::new(&self.problem).values(witness),
            Vec::new(),
        )
    }
}

impl hold::HoldLowering for Oracle {
    fn hold(&self, level: level::Id, value: i128) -> Result<hold::Effect, invariant::Error> {
        if let Some(implied) = &self.implied {
            return implied.hold(level, value);
        }
        let listed = self.problem.objectives().level(level).unwrap();
        let terms = self
            .problem
            .objectives()
            .objective(listed.objective())
            .unwrap();

        Ok(match (listed.row(), terms.terms()) {
            (None, [(column, 1)]) => {
                hold::Effect::new(vec![(*column, value - listed.offset())], Vec::new())
            }
            _ => hold::Effect::default(),
        })
    }

    fn cap(&self, level: level::Id, value: i128) -> Result<hold::Effect, invariant::Error> {
        match (&self.implied, self.capped) {
            (Some(implied), Lowering::Implied) => implied.cap(level, value),
            _ => Ok(hold::Effect::default()),
        }
    }

    fn support(&self, _level: level::Id) -> (Vec<column::Id>, Vec<row::Id>) {
        (Vec::new(), Vec::new())
    }
}

impl base::BaseSource for Oracle {}

impl space::Space for Oracle {}

// A point ranks at a level by its value there.
#[derive(Clone, Debug)]
pub struct Ranker {
    problem: Arc<problem::MipProblem>,
}

impl ledger::Hook for Ranker {
    type Witness = point::Point;
    type Rank = solution::Rank;

    fn rank(&self, witness: &point::Point, level: level::Id) -> Option<solution::Rank> {
        let values = lexicographic::Lexicographic::new(&self.problem).values(witness);

        Some(solution::Rank::new(
            vec![*values.get(level.slot())?],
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

// Each level held by the rule its problem states for it.
struct Rules {
    problem: Arc<problem::MipProblem>,
}

impl lex::Plan<usize> for Rules {
    fn rule(&self, index: usize) -> Result<milp_core::model::level::Rule, invariant::Error> {
        let id = level::Id::new(u32::try_from(index).unwrap());

        Ok(self.problem.objectives().level(id).unwrap().rule())
    }
}

struct Quiet;

impl<C> watch::Watch<C> for Quiet {
    fn start(&mut self, _index: usize, _components: &[C]) {}

    fn running(&mut self, _index: usize) {}

    fn ran(&mut self, _index: usize, _component: &C) {}

    fn end(&mut self, _components: &[C]) {}
}

impl lex::Observer<Ranker> for Quiet {
    fn slice(
        &mut self,
        _state: &state::MipState<kept::Kept<Ranker>>,
        _given: portfolio::Given<method::Kind>,
    ) {
    }

    fn given(&mut self, _given: portfolio::Given<method::Kind>) {}
}

// One component over its own problem, formed as the certificate asks: the column stage not run,
// so the search reads the caller's problem as given.
fn case(
    problem: &Arc<problem::MipProblem>,
    settings: &settings::Settings,
    by: Lowering,
) -> Component {
    let lowered = Arc::new(lowered::Lowered::new(
        problem::MipProblem::clone(problem),
        0,
    ));
    let built = Arc::clone(&lowered);
    let lower: formation::Lower<'static, lowered::Lowered> =
        Rc::new(move || Ok(Arc::clone(&built)));
    let staged = formation::Stage::unstaged(lowered);
    let own = Arc::clone(problem);
    let factory: formation::Factory<'static, lowered::Lowered, Oracle> = Rc::new(move |_, _| {
        Ok(Oracle {
            problem: Arc::clone(&own),
            implied: match by {
                Lowering::Rows => None,
                Lowering::Holds | Lowering::Implied => {
                    Some(Rc::new(lp_hold::Implied::new(Arc::clone(&own))))
                }
            },
            capped: by,
        })
    });
    let first = level::Id::new(0);
    let position = match problem.objectives().levels().count() {
        1 => level::Position::Last,
        _ => level::Position::Earlier,
    };
    let shared = state::MipState::new(
        kept::Kept::new(
            Ranker {
                problem: Arc::clone(problem),
            },
            first,
        ),
        level::View::new(first, position),
        method::Kind::BranchAndBound,
    );
    let weight = u64::try_from(problem.columns().len()).unwrap();
    let case = pipeline::Pipeline::new(lower, &staged, settings.presolve, factory, (None, None))
        .portfolio(Vec::new())
        .case(shared, weight, settings, net::SafetyNet::Off);

    component::Component::new(case)
}

// What a run under the certificate setting proved: how the session ended and the manifest it
// wrote to its directory.
pub struct Proved {
    pub end: lex::End,
    pub manifest: manifest::Manifest,
    pub dir: PathBuf,
}

// The whole problem solved as one component, or, split by its rows where `split` asks, one
// component per class, under `settings`, every level's proof written to a directory of its own.
pub fn proved(
    name: &str,
    problem: &Arc<problem::MipProblem>,
    settings: &settings::Settings,
    split: bool,
) -> Proved {
    held(name, problem, settings, split, Lowering::Rows)
}

// The same with the holds lowered as `by` says.
pub fn held(
    name: &str,
    problem: &Arc<problem::MipProblem>,
    settings: &settings::Settings,
    split: bool,
    by: Lowering,
) -> Proved {
    let read = milp_core::lp::structure::split::Split::new(problem, split::Leave::Exact);
    let ways: Vec<restriction::Restriction> = match split && read.classes().len() > 1 {
        true => (0..read.classes().len())
            .map(|class| restriction::Restriction::new(problem, &read, &[class]).unwrap())
            .collect(),
        false => Vec::new(),
    };
    let over = match ways.is_empty() {
        true => milp_search::lex::split::Split::whole(),
        false => milp_search::lex::split::Split::of(&read),
    };
    let count = problem.objectives().levels().count();
    let levels: Vec<lex::LevelPlan<usize>> = (0..count)
        .map(|at| {
            lex::LevelPlan::new(
                over,
                level::Id::new(u32::try_from(at).unwrap()),
                match at + 1 == count {
                    true => level::Position::Last,
                    false => level::Position::Earlier,
                },
                Vec::new(),
                at,
            )
        })
        .collect();
    let mut components: Vec<Component> = match ways.is_empty() {
        true => vec![case(problem, settings, by)],
        false => ways
            .iter()
            .map(|way| case(&Arc::new(way.problem().clone()), settings, by))
            .collect(),
    };
    let rules = Rules {
        problem: Arc::clone(problem),
    };
    let off = job::Job::new(work::Limit::Off, None);
    let end = session::Session::new(
        &rules,
        &levels,
        session::SessionConfig {
            budget: work::Units::new(BUDGET),
            remaining: work::Units::new(BUDGET),
            slice: settings.slice,
            schedule: settings.schedule,
            ties: settings.ties.allowance(),
        },
        net::SafetyNet::Off,
        &off,
    )
    .run(&mut components, Some(&mut Quiet))
    .unwrap();
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("certificate")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    let listed: Vec<Option<&restriction::Restriction>> = match ways.is_empty() {
        true => vec![None],
        false => ways.iter().map(Some).collect(),
    };
    let manifest =
        manifest::Manifest::write(problem, (&components, &levels), &end, &listed, &dir).unwrap();
    // A measurement keeps every manifest and proof in the directory it names.
    if let Ok(kept) = std::env::var("LEVELS_KEPT") {
        let kept = Path::new(&kept).join(name);
        std::fs::create_dir_all(&kept).unwrap();
        for entry in std::fs::read_dir(&dir).unwrap() {
            let entry = entry.unwrap();
            std::fs::copy(entry.path(), kept.join(entry.file_name())).unwrap();
        }
    }

    Proved { end, manifest, dir }
}
