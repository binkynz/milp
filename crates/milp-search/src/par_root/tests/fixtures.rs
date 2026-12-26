//! Small models, an event recorder, and one call that runs the whole parallel root.

use std::sync::Arc;

use milp_core::problem::{self, builder, column, constraint, objective};
use milp_core::{clock, domain, exec, proof, space};
use milp_cuts::pool;
use milp_exact::number;
use milp_heur::{self as heur, scheduler};
use milp_model::kernel::{metrics, propagation, trail};
use milp_model::lp_bridge::{direct, session};
use milp_model::policy;

use crate as search;
use crate::branch::{reduced_costs, state};
use crate::par_root;

/// Work stamps of the incumbents and dual bounds reported during a run.
#[derive(Debug, Default)]
pub(crate) struct EventTimes {
    pub(crate) incumbents: Vec<u64>,
    pub(crate) bounds: Vec<u64>,
}

impl EventTimes {
    /// Whether every event of `short` opens the matching list of this run.
    pub(crate) fn extends(&self, short: &Self) -> bool {
        self.bounds.starts_with(&short.bounds) && self.incumbents.starts_with(&short.incumbents)
    }
}

impl search::SearchObserver for EventTimes {
    fn on_event(&mut self, event: &search::SearchEvent) {
        match event {
            search::SearchEvent::IncumbentAccepted {
                cumulative_sub_ticks,
                ..
            } => self.incumbents.push(*cumulative_sub_ticks),
            search::SearchEvent::DualBoundImproved {
                cumulative_sub_ticks,
                ..
            } => self.bounds.push(*cumulative_sub_ticks),
            _ => {}
        }
    }
}

/// Everything one run of the parallel root leaves behind.
pub(crate) struct RootRun {
    pub(crate) out: par_root::ParRootOutcome,
    pub(crate) lp: session::LpSession,
    pub(crate) delta: metrics::MetricsDelta,
    /// Work merged into the global clock.
    pub(crate) work: u64,
}

impl RootRun {
    pub(crate) fn phase(&self, phase: metrics::Phase) -> u64 {
        phase_work(&self.delta, phase)
    }

    pub(crate) fn continues(&self) -> bool {
        matches!(self.out, par_root::ParRootOutcome::ContinueToCuts(_))
    }
}

pub(crate) fn phase_work(delta: &metrics::MetricsDelta, phase: metrics::Phase) -> u64 {
    delta
        .phase_sub_ticks
        .get(phase.index())
        .copied()
        .expect("phase")
}

/// Runs the opening LP and the parallel rounds of `ctx` on `workers` threads.
pub(crate) fn run_root(
    ctx: &Arc<state::LevelContext>,
    mip_policy: &policy::MipPolicy,
    workers: u16,
    carried_incumbent: Option<search::IncumbentRecord>,
    observer: &mut dyn search::SearchObserver,
) -> RootRun {
    let weights = mip_policy.execution.family_weights();
    let lowered = Arc::new(direct::lower_kernel_model(&ctx.problems.kernel_model).expect("lower"));
    let mut lp = session::LpSession::from_lowered(lowered, mip_policy.lp_bridge);
    let mut global_clock = clock::GlobalClock::new(weights);
    let mut delta = metrics::MetricsDelta::new();
    let execution = exec::Execution::Dedicated(exec::WorkerCount::new(workers).expect("workers"));
    let request = par_root::ParRootRequest {
        ctx,
        mip_policy,
        execution: &execution,
        carried_incumbent,
        exact_held: &[],
        held_levels: proof::HeldLevels::AllEarlier,
        root_prop: None,
        cancel: None,
    };
    let mut targets = par_root::ParRootTargets {
        primary_lp: &mut lp,
        cut_pool: &mut pool::CutPool::with_capacity(16),
        fixings: &mut reduced_costs::GlobalFixingTable::new(),
        global_clock: &mut global_clock,
        det_clock: &mut clock::DetClock::new(clock::WorkerId::MAIN, weights),
        delta: &mut delta,
        heur_scheduler: &mut scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur),
        heur_delta: &mut scheduler::SchedulerDelta::new(),
        observer,
    };
    let out = match par_root::run_opening_stage(&request, &mut targets).expect("opening") {
        par_root::OpeningStageOutcome::Done(out) => out,
        par_root::OpeningStageOutcome::Ready(opening) => {
            par_root::run_rounds_stage(&request, &mut targets, *opening, None).expect("rounds")
        }
    };
    let unmerged = targets.det_clock.take_delta().sub_ticks();
    let work = global_clock.cumulative_sub_ticks();
    assert_eq!(unmerged, 0, "every clock tick must reach the global clock");
    assert_eq!(
        work,
        delta.phase_sub_ticks.iter().sum::<u64>(),
        "phase work must match the global clock"
    );

    RootRun {
        out,
        lp,
        delta,
        work,
    }
}

pub(crate) fn context(prob: problem::Problem) -> Arc<state::LevelContext> {
    let bundle = state::ProblemBundle::unreduced(Arc::new(prob)).expect("bundle");
    Arc::new(state::LevelContext::new(bundle, 0, None).expect("context"))
}

pub(crate) fn add_row(
    mb: &mut builder::Builder,
    terms: Vec<(column::Id, i64)>,
    range: domain::Range,
) {
    mb.add_linear_domain(
        terms,
        range,
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .expect("row");
}

pub(crate) fn add_real(mb: &mut builder::Builder, lower: i64, upper: i64) -> column::Id {
    mb.add_column(
        column::Column::bounded(lower, upper, column::Integrality::Continuous).expect("column"),
    )
    .expect("column")
}

pub(crate) fn minimize(
    mut mb: builder::Builder,
    objective: Vec<(column::Id, i64)>,
) -> problem::Problem {
    mb.add_level(
        objective::Sense::Minimize,
        objective,
        0_i64,
        objective::HoldRule::exact(),
    )
    .expect("objective");

    mb.build().expect("problem")
}

/// `n` binaries under one covering row; weight and cost of a column follow from its index.
pub(crate) fn covering_row(
    n: usize,
    need: i64,
    weight: impl Fn(usize) -> usize,
    cost: impl Fn(usize) -> usize,
) -> problem::Problem {
    let mut mb = builder::Builder::new();
    let vars: Vec<_> = (0..n).map(|_| mb.add_binary().expect("x")).collect();
    let terms = |of: &dyn Fn(usize) -> usize| -> Vec<_> {
        (0..)
            .zip(&vars)
            .map(|(i, &v)| (v, i64::try_from(of(i)).expect("small")))
            .collect()
    };
    add_row(&mut mb, terms(&weight), domain::Range::AtLeast(need));
    let objective = terms(&cost);

    minimize(mb, objective)
}

/// Continuous covering blocks with a singleton row and an implied free column each, which the LP
/// presolve shrinks but does not solve.
pub(crate) fn coupled_blocks(blocks: usize) -> problem::Problem {
    let mut mb = builder::Builder::new();
    let mut obj = Vec::new();
    let (mut xs, mut ys) = (Vec::new(), Vec::new());
    for block in 0..blocks {
        let (x, y) = (add_real(&mut mb, 0, 10), add_real(&mut mb, 0, 10));
        let (p1, p2) = (add_real(&mut mb, 0, 4), add_real(&mut mb, 0, 4));
        let free = add_real(&mut mb, -50, 50);
        add_row(&mut mb, vec![(x, 2)], domain::Range::AtMost(14));
        add_row(&mut mb, vec![(free, 1), (x, 1)], domain::Range::Equal(8));
        add_row(
            &mut mb,
            vec![(x, 1), (p1, 1), (p2, 1)],
            domain::Range::AtLeast(5),
        );
        add_row(
            &mut mb,
            vec![(y, 1), (p1, 2), (p2, 2)],
            domain::Range::AtLeast(7),
        );
        let cost = i64::try_from(block + 4).expect("small");
        obj.extend([(x, cost), (y, 5), (p1, 2), (p2, 2), (free, 1)]);
        xs.push(x);
        ys.push(y);
    }
    for pair in xs.windows(2).chain(ys.windows(2)) {
        let terms = pair.iter().map(|&v| (v, 1)).collect();
        add_row(&mut mb, terms, domain::Range::AtLeast(5));
    }
    let coupling = xs.iter().zip(&ys).flat_map(|(&x, &y)| [(x, 1), (y, 1)]);
    let need = i64::try_from(blocks * 4).expect("small");
    add_row(&mut mb, coupling.collect(), domain::Range::AtLeast(need));

    minimize(mb, obj)
}

/// The point that sets each of `n` columns to one, with objective `objective`.
pub(crate) fn all_ones(n: usize, objective: i64) -> search::IncumbentRecord {
    let objective = number::Rational::from(objective);
    search::IncumbentRecord::new(
        heur::PrimalCandidate {
            values: vec![number::Rational::from(1_i64); n],
            objective: objective.clone(),
            source: heur::CandidateSource::Rounding,
            rule: None,
        },
        0,
        0,
        vec![objective],
        space::lazy::Source::Heuristic,
        search::Discovery::new(heur::ExecutionStage::PreLp, metrics::Phase::Presolve, 0),
    )
}

/// Propagates the root of `ctx` to its fixpoint.
pub(crate) fn settled_root(ctx: &Arc<state::LevelContext>) -> Arc<heur::RootPropagationSnapshot> {
    let km = &ctx.problems.kernel_model;
    let mut trail = trail::Trail::from_model(km);
    let mut prop = propagation::Propagation::new(Arc::clone(km));
    let weights = policy::MipPolicy::default().execution.family_weights();
    let settled = prop.propagate(
        &mut trail,
        &ctx.problems.structure,
        ctx.objective.active_level,
        None,
        &mut clock::DetClock::new(clock::WorkerId::MAIN, weights),
    );
    assert!(matches!(
        settled,
        propagation::PropagateOutcome::Consistent { .. }
    ));

    Arc::new(heur::RootPropagationSnapshot::new(
        trail,
        prop,
        ctx.objective.active_slot,
    ))
}
