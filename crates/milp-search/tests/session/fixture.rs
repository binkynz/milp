use std::rc::Rc;
use std::sync::Arc;

use milp_core::control::{job, net, work};
use milp_core::invariant;
use milp_core::model::{level, problem};
use milp_core::space::acceptor;
use milp_core::testing::{covering, lowered};
use milp_search::formation::{self, pipeline};
use milp_search::ledger::{kept, route};
use milp_search::lex::{self, component, session, split};
use milp_search::portfolio::method;
use milp_search::settings;
use milp_search::{member, state};

use crate::{event, idle, oracle, quiet, ran, recorder, rules, slices};

pub type Component =
    component::Component<'static, formation::Layered<oracle::Oracle>, recorder::Recorder>;

pub type State = state::MipState<kept::Kept<recorder::Recorder>>;

// What a case is formed with beside its portfolio: the caller's members after the others, and a
// test hook.
struct Hook {
    last: Vec<Box<dyn member::Member<kept::Kept<recorder::Recorder>>>>,
    tap: Option<Box<dyn lex::Tap<recorder::Recorder>>>,
}

impl Hook {
    fn none() -> Hook {
        Hook {
            last: Vec::new(),
            tap: None,
        }
    }
}

// A budget under which every drawn program up to 50 rows over 100 sites proves every level.
pub const PROVING: u64 = 40_000_000;

// A drawn covering program by its name.
#[derive(Clone, Debug)]
pub struct Program {
    pub name: String,
    pub problem: Arc<problem::MipProblem>,
}

impl Program {
    // Every mix and aim at `rows` rows asked over `sites` sites, under each of the seeds, with
    // `beside` programs of the same aim and size side by side as one more component each.
    pub fn drawn(rows: usize, sites: usize, seeds: &[u64], beside: usize) -> Vec<Vec<Program>> {
        let mut drawn = Vec::new();
        for seed in seeds {
            for mix in covering::Mix::ALL {
                for aim in covering::Aim::ALL {
                    let programs: Vec<Program> = (0..=beside as u64)
                        .filter_map(|at| {
                            let seed = seed + 1_000 * at;
                            let program = covering::Covering::draw(seed, rows, sites, mix, aim);
                            Some(Program {
                                name: format!(
                                    "{}-{rows}x{sites}-s{seed}-{}",
                                    mix.label(),
                                    aim.label()
                                ),
                                problem: Arc::new(program.problem()?),
                            })
                        })
                        .collect();
                    if programs.len() == beside + 1 {
                        drawn.push(programs);
                    }
                }
            }
        }

        drawn
    }
}

// Budgets doubling from `from` up to `to`, which ends the list.
pub fn budgets(from: u64, to: u64) -> Vec<u64> {
    std::iter::successors(Some(from), |units| Some(units * 2))
        .take_while(|units| *units < to)
        .chain([to])
        .collect()
}

// One program's formations as a caller forms them: the column stage over its lowering at the
// session's entry, every reader formed through the pipeline, the search's problem presolved as
// `presolve` says, and the exact acceptor over the program's own rows.
pub fn pipeline(
    problem: &Arc<problem::MipProblem>,
    presolve: milp_core::presolve::settings::Settings,
) -> pipeline::Pipeline<'static, lowered::Lowered, oracle::Oracle> {
    let lowered = Arc::new(lowered::Lowered::new(
        problem::MipProblem::clone(problem),
        0,
    ));
    let built = Arc::clone(&lowered);
    let lower: formation::Lower<'static, lowered::Lowered> =
        Rc::new(move || Ok(Arc::clone(&built)));
    let stage = formation::Stage::new(lowered, acceptor::Acceptance::Every);
    let problem = Arc::clone(problem);
    let factory: formation::Factory<'static, lowered::Lowered, oracle::Oracle> =
        Rc::new(move |_, holds| Ok(oracle::Oracle::new(Arc::clone(&problem), holds)));

    pipeline::Pipeline::new(lower, &stage, presolve, factory, (None, None))
}

// The state a program's first level reports to.
pub fn state(problem: &Arc<problem::MipProblem>) -> State {
    let first = level::Id::new(0);
    let position = match problem.objectives().levels().count() {
        1 => level::Position::Last,
        _ => level::Position::Earlier,
    };

    state::MipState::new(
        kept::Kept::new(recorder::Recorder::new(Arc::clone(problem)), first),
        level::View::new(first, position),
        method::Kind::BranchAndBound,
    )
}

// One program's case as a caller forms it, over its pipeline, with the caller's members `last`
// after the others and the test hook given, if any, its state lent the job given.
fn case(
    program: &Program,
    settings: &settings::Settings,
    hook: Hook,
    job: Option<&job::Job>,
) -> Component {
    let mut shared = state(&program.problem);
    if let Some(job) = job {
        shared.lend(job.clone());
    }
    let weight = u64::try_from(program.problem.columns().len()).unwrap();
    let mut case = pipeline(&program.problem, settings.presolve)
        .portfolio(hook.last)
        .case(shared, weight, settings, net::SafetyNet::Off);
    if let Some(tap) = hook.tap {
        case.tap(tap);
    }

    component::Component::new(case)
}

// Each component's events and the share of the first level it was given, solving the programs
// side by side under the budget.
pub fn run(
    programs: &[Program],
    settings: &settings::Settings,
    budget: u64,
) -> Vec<(Vec<event::Event>, work::Units)> {
    let (_, ran) = solve(programs, settings, budget);

    ran.into_iter().map(|ran| (ran.events, ran.share)).collect()
}

// The session's end and each component's run, solving the programs side by side under the budget.
pub fn solve(
    programs: &[Program],
    settings: &settings::Settings,
    budget: u64,
) -> (lex::End, Vec<ran::Ran>) {
    let hooks = programs.iter().map(|_| Hook::none()).collect();

    solved(programs, settings, budget, hooks, None)
}

// The session's end and each component's run, solving the programs side by side under the
// budget, every case's state lent the job, which the session stops by too.
pub fn jobbed(
    programs: &[Program],
    settings: &settings::Settings,
    budget: u64,
    job: &job::Job,
) -> (lex::End, Vec<ran::Ran>) {
    let hooks = programs.iter().map(|_| Hook::none()).collect();

    solved(programs, settings, budget, hooks, Some(job))
}

// The slices each component's runs handed out, with the idle member last in every component,
// solving the programs side by side under the budget.
pub fn sliced(
    programs: &[Program],
    settings: &settings::Settings,
    budget: u64,
) -> Vec<Vec<slices::Run>> {
    let recorders: Vec<slices::Slices> =
        programs.iter().map(|_| slices::Slices::default()).collect();
    let hooks = recorders
        .iter()
        .map(|slices| Hook {
            last: vec![Box::new(idle::Idle)],
            tap: Some(Box::new(slices.clone())),
        })
        .collect();
    let _ = solved(programs, settings, budget, hooks, None);

    recorders.iter().map(slices::Slices::runs).collect()
}

// The session's end and each component's run, solving the programs side by side under the
// budget, or the invariant error that ended the session.
pub fn attempted(
    programs: &[Program],
    settings: &settings::Settings,
    budget: u64,
) -> Result<(lex::End, Vec<ran::Ran>), invariant::Error> {
    let hooks = programs.iter().map(|_| Hook::none()).collect();

    attempt(programs, settings, budget, hooks, None)
}

// The session's end and each component's run, each case formed with its hook and lent the job,
// where one is given.
fn solved(
    programs: &[Program],
    settings: &settings::Settings,
    budget: u64,
    hooks: Vec<Hook>,
    job: Option<&job::Job>,
) -> (lex::End, Vec<ran::Ran>) {
    attempt(programs, settings, budget, hooks, job).unwrap()
}

fn attempt(
    programs: &[Program],
    settings: &settings::Settings,
    budget: u64,
    hooks: Vec<Hook>,
    job: Option<&job::Job>,
) -> Result<(lex::End, Vec<ran::Ran>), invariant::Error> {
    let first = programs.first().unwrap();
    let count = first.problem.objectives().levels().count();
    let levels: Vec<lex::LevelPlan<usize>> = (0..count)
        .map(|at| {
            lex::LevelPlan::new(
                split::Split::whole(),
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
    let mut components: Vec<Component> = programs
        .iter()
        .zip(hooks)
        .map(|(program, hook)| case(program, settings, hook, job))
        .collect();
    let plan = rules::Rules::new(Arc::clone(&first.problem));

    lex::Allotted::start();
    let off = job::Job::new(work::Limit::Off, None);
    let end = session::Session::new(
        &plan,
        &levels,
        session::SessionConfig {
            budget: work::Units::new(budget),
            remaining: work::Units::new(budget),
            slice: settings.slice,
            schedule: settings.schedule,
            ties: settings.ties.allowance(),
        },
        net::SafetyNet::Off,
        job.unwrap_or(&off),
    )
    .run(&mut components, Some(&mut quiet::Quiet));
    let shares = lex::Allotted::take();
    let end = end?;
    let ran = components
        .iter()
        .enumerate()
        .map(|(at, component)| {
            let case = component.case();
            let kept = case.shared().domain();
            ran::Ran {
                events: kept.hook().events(),
                share: shares
                    .get(at)
                    .and_then(|levels| levels.iter().find(|(level, _)| level.slot() == 0))
                    .map_or(work::Units::new(0), |(_, share)| *share),
                faulted: kept
                    .ledger()
                    .heuristics()
                    .route(route::Route::Dive)
                    .faulted(),
                spent: case.shared().spent(),
            }
        })
        .collect();

    Ok((end, ran))
}
