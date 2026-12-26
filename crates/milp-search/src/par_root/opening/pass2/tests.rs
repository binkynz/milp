//! Unit tests for what an incumbent lets pass 2 of the opening LP skip.

use std::sync::Arc;

use milp_core::problem::{self, builder, column, constraint};
use milp_core::space::{self, lazy};
use milp_core::{clock, domain, exec, proof};
use milp_exact::number;
use milp_heur::scheduler;
use milp_model::kernel::metrics;
use milp_model::lp_bridge::{direct, session};
use milp_model::policy;

use crate as search;
use crate::branch::{reduced_costs, state};
use crate::par_root;
use crate::par_root::tests::fixtures;

const CYCLE: usize = 9;
/// Fewest columns that cover every edge of the cycle; its root LP only proves 4.5.
const COVER: i64 = 5;

/// A family that may cut off the points of a root LP.
struct Separating;

impl lazy::LazyFamily for Separating {
    fn id(&self) -> lazy::Id {
        lazy::Id::new(0)
    }

    fn capabilities(&self) -> lazy::Capabilities {
        lazy::Capabilities::Fractional
    }

    fn support(&self) -> &[column::Id] {
        &[]
    }

    fn owned(&self) -> &[column::Id] {
        &[]
    }

    fn check(&self, _point: &space::Point, _meter: &mut lazy::Meter) -> lazy::Verdict {
        lazy::Verdict::Holds
    }

    fn complete(&self, point: &space::Point, _meter: &mut lazy::Meter) -> Option<space::Point> {
        Some(point.clone())
    }

    fn separate(
        &self,
        _point: &space::Relaxed,
        _out: &mut Vec<constraint::LinearConstraint>,
        _meter: &mut lazy::Meter,
    ) {
    }

    fn locks(&self, _column: column::Id) -> Option<lazy::Locks> {
        None
    }
}

fn cycle_cover() -> problem::Problem {
    let mut mb = builder::Builder::new();
    let vars: Vec<_> = (0..CYCLE).map(|_| mb.add_binary().expect("x")).collect();
    for (&a, &b) in vars.iter().zip(vars.iter().cycle().skip(1)) {
        fixtures::add_row(&mut mb, vec![(a, 1), (b, 1)], domain::Range::AtLeast(1));
    }

    fixtures::minimize(mb, vars.iter().map(|&v| (v, 1)).collect())
}

/// Runs pass 2 next to an incumbent worth [`COVER`] and a root bound of `bound`; also returns
/// how many LPs it solved.
fn run(ctx: &Arc<state::LevelContext>, bound: Option<i64>) -> (super::super::OpeningOutcome, u64) {
    let mip_policy = policy::MipPolicy::default();
    let weights = mip_policy.execution.family_weights();
    let lowered = Arc::new(direct::lower_kernel_model(&ctx.problems.kernel_model).expect("lower"));
    let mut delta = metrics::MetricsDelta::new();
    let out = super::run_opening_pass2(
        &par_root::ParRootRequest {
            ctx,
            mip_policy: &mip_policy,
            execution: &exec::Execution::Inline,
            carried_incumbent: None,
            exact_held: &[],
            held_levels: proof::HeldLevels::AllEarlier,
            root_prop: None,
            cancel: None,
        },
        &mut par_root::ParRootTargets {
            primary_lp: &mut session::LpSession::from_lowered(lowered, mip_policy.lp_bridge),
            cut_pool: &mut milp_cuts::pool::CutPool::with_capacity(16),
            fixings: &mut reduced_costs::GlobalFixingTable::new(),
            global_clock: &mut clock::GlobalClock::new(weights),
            det_clock: &mut clock::DetClock::new(clock::WorkerId::MAIN, weights),
            delta: &mut delta,
            heur_scheduler: &mut scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur),
            heur_delta: &mut scheduler::SchedulerDelta::new(),
            observer: &mut search::NullObserver,
        },
        None,
        par_root::ParRootState {
            best_incumbent: Some(Arc::new(fixtures::all_ones(CYCLE, COVER))),
            best_safe_bound: bound.map(number::Rational::from),
            ..par_root::ParRootState::default()
        },
    )
    .expect("pass 2");

    (out, delta.lp_solves)
}

#[test]
fn pass2_stops_the_root_lp_once_its_bound_proves_the_incumbent() {
    let (out, solves) = run(&fixtures::context(cycle_cover()), None);
    let super::super::OpeningOutcome::Continue(acc, false) = out else {
        panic!("the resumed LP ends the opening only on a stop or a ray");
    };

    assert!(matches!(
        acc.last_lp_outcome,
        Some(session::LpOutcome::Cutoff { .. })
    ));
    assert_eq!(acc.best_safe_bound, Some(number::Rational::from(COVER)));
    assert_eq!(solves, 1);
}

/// Presolve drops the lazy families from the reduced problem, and only the original one tells
/// that the points of the root LP still matter.
#[test]
fn pass2_solves_the_root_lp_out_for_a_family_only_the_original_problem_has() {
    let plain = Arc::new(cycle_cover());
    let lazy = plain
        .as_ref()
        .clone()
        .with_families(lazy::Families::new(vec![Arc::new(Separating)]))
        .expect("families");
    let mut bundle = state::ProblemBundle::unreduced(Arc::clone(&plain)).expect("bundle");
    let settled = Arc::new(state::LevelContext::new(bundle.clone(), 0, None).expect("context"));
    bundle.original_problem = Arc::new(lazy);
    let open = Arc::new(state::LevelContext::new(bundle, 0, None).expect("context"));

    let (out, solves) = run(&settled, Some(COVER));
    assert!(matches!(
        out,
        super::super::OpeningOutcome::Done(par_root::ParRootOutcome::ContinueToCuts(_))
    ));
    assert_eq!(solves, 0);

    let (out, solves) = run(&open, Some(COVER));
    let super::super::OpeningOutcome::Continue(acc, false) = out else {
        panic!("the resumed LP ends the opening only on a stop or a ray");
    };
    assert!(matches!(
        acc.last_lp_outcome,
        Some(session::LpOutcome::Optimal { .. })
    ));
    assert_eq!(solves, 1);
}
