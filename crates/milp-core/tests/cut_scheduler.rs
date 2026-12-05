//! Integration tests for adaptive `FamilyScheduler`, dynamic pool density, and strict prefix
//! determinism (`W` vs `8 * W`) across root cutting-plane rounds.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::Arc;

use milp_core::certificate::proof;
use milp_core::control::{job, net, tally, work};
use milp_core::cut::gomory::settings as gomory_settings;
use milp_core::cut::round::preparation;
use milp_core::cut::scheduler::{
    CglpMode, ContextMode, FamilyScheduler, FamilyState, GridStep, Slot,
};
use milp_core::cut::{base, context, families, pool, round, settings};
use milp_core::lp::structure::classified;
use milp_core::lp::{self, boxes, chunk, formulation, pivots, vertex};
use milp_core::model::{builder, column, level, row, value};
use milp_core::space::{change, fixing, hold, record, shared, solution, validity};
use milp_simplex::{column as engine_column, outcome, row as engine_row, solve};

#[derive(Debug)]
struct TestBoard {
    events: Vec<record::Event>,
    raised: Vec<i128>,
    counters: record::Counters,
    job: job::Job,
}

impl TestBoard {
    fn new(budget_limit: u64) -> TestBoard {
        TestBoard {
            events: Vec::new(),
            raised: Vec::new(),
            counters: record::Counters::default(),
            job: job::Job::new(work::Limit::At(work::Units::new(budget_limit)), None),
        }
    }
}

impl record::Recorder for TestBoard {
    fn count(&mut self, _tally: tally::Tally) {}

    fn time(&mut self, _span: record::Span) {}

    fn event(&mut self, event: record::Event) {
        self.events.push(event);
    }
}

impl shared::Shared for TestBoard {
    type Witness = ();

    fn offer(&mut self, _solution: solution::Solution<()>) -> shared::Offered {
        shared::Offered::Kept
    }

    fn raise(&mut self, bound: proof::Proven) -> shared::Raised {
        if let proof::Proven::Bound(bound) = bound
            && let Some(val) = bound.integral()
        {
            self.raised.push(val);
        }
        shared::Raised::Raised
    }

    fn fix(&mut self, _change: change::Change, _validity: validity::Validity) {}

    fn incumbent(&self) -> Option<&solution::Solution<()>> {
        None
    }

    fn bound(&self) -> Option<proof::Proven> {
        self.raised
            .iter()
            .max()
            .map(|bound| proof::Proven::Bound(value::Value::from(*bound)))
    }

    fn held(&self) -> &[hold::Hold] {
        &[]
    }

    fn open(&self) -> bool {
        true
    }

    fn level(&self) -> level::View {
        level::View::new(level::Id::new(0), level::Position::Last)
    }

    fn job(&self) -> Option<&job::Job> {
        Some(&self.job)
    }

    fn fixings(&self) -> fixing::View<'_> {
        fixing::View::new(&[])
    }

    fn record(&mut self) -> &mut dyn record::Recorder {
        self
    }

    fn counters(&self) -> &record::Counters {
        &self.counters
    }

    fn resolve(&mut self) {}
}

fn build_multi_family_problem() -> Arc<milp_core::model::problem::MipProblem> {
    let mut b = builder::Builder::new();
    let bin = engine_column::Bounds::new(0, 1).unwrap();
    let cont = engine_column::Bounds::new(0, 10).unwrap();

    let x0 = b.column(bin, column::Integrality::Integer).unwrap();
    let x1 = b.column(bin, column::Integrality::Integer).unwrap();
    let x2 = b.column(bin, column::Integrality::Integer).unwrap();
    let x3 = b.column(bin, column::Integrality::Integer).unwrap();
    let x4 = b.column(bin, column::Integrality::Integer).unwrap();
    let x5 = b.column(bin, column::Integrality::Integer).unwrap();
    let x6 = b.column(bin, column::Integrality::Integer).unwrap();
    let x7 = b.column(bin, column::Integrality::Integer).unwrap();
    let x8 = b.column(bin, column::Integrality::Integer).unwrap();
    let x9 = b.column(bin, column::Integrality::Integer).unwrap();
    let x10 = b.column(bin, column::Integrality::Integer).unwrap();
    let x11 = b.column(bin, column::Integrality::Integer).unwrap();
    let x = [x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11];
    let y0 = b.column(cont, column::Integrality::Continuous).unwrap();
    let y1 = b.column(cont, column::Integrality::Continuous).unwrap();

    // Knapsack cover constraints
    b.row(
        vec![(x0, 3), (x1, 3), (x2, 3), (x3, 2), (x4, 2), (x5, 2)],
        engine_row::Range::AtMost(7),
        row::Origin::Model(row::Tag::new(0)),
    )
    .unwrap();
    b.row(
        vec![(x6, 4), (x7, 4), (x8, 3), (x9, 3), (x10, 2), (x11, 2)],
        engine_row::Range::AtMost(8),
        row::Origin::Model(row::Tag::new(1)),
    )
    .unwrap();

    // Odd-parity / {0,1/2} structures
    b.row(
        vec![(x0, 1), (x1, 1), (x6, 1)],
        engine_row::Range::AtMost(1),
        row::Origin::Model(row::Tag::new(2)),
    )
    .unwrap();
    b.row(
        vec![(x2, 1), (x3, 1), (x7, 1)],
        engine_row::Range::AtMost(1),
        row::Origin::Model(row::Tag::new(3)),
    )
    .unwrap();
    b.row(
        vec![(x0, 1), (x2, 1), (x8, 1)],
        engine_row::Range::AtMost(1),
        row::Origin::Model(row::Tag::new(4)),
    )
    .unwrap();

    // Mixed continuous + integer MIR/VUB rows
    b.row(
        vec![(y0, -1), (x4, 5), (x5, 5)],
        engine_row::Range::AtMost(4),
        row::Origin::Model(row::Tag::new(5)),
    )
    .unwrap();
    b.row(
        vec![(y0, 1), (x9, -2), (x10, -2)],
        engine_row::Range::AtLeast(1),
        row::Origin::Model(row::Tag::new(6)),
    )
    .unwrap();
    b.row(
        vec![(y1, 1), (x10, 3), (x11, 3)],
        engine_row::Range::AtLeast(4),
        row::Origin::Model(row::Tag::new(7)),
    )
    .unwrap();
    b.row(
        vec![(x0, 2), (x1, 2), (x2, 2), (x3, 2)],
        engine_row::Range::AtLeast(3),
        row::Origin::Model(row::Tag::new(8)),
    )
    .unwrap();

    let mut obj_terms: Vec<(column::Id, i64)> = x.iter().map(|&id| (id, -5)).collect();
    obj_terms.push((y0, 2));
    obj_terms.push((y1, 3));
    let obj = b.objective(obj_terms).unwrap();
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

#[derive(Clone, Debug, PartialEq, Eq)]
struct TraceStep {
    cuts: milp_core::cut::Cuts,
    work: work::Units,
}

fn run_prefix_trace(budget_limit: u64) -> (Vec<TraceStep>, Option<i128>, u64) {
    let problem = build_multi_family_problem();
    let form = formulation::Formulation::new(problem).unwrap();
    let mut lp = lp::NodeLp::new(form);
    let boxes = boxes::Boxes::read(&lp, &[]).unwrap();

    let (point, bound) = match lp
        .engine_mut()
        .solve(solve::Request {
            budget: solve::Budget {
                pivots: solve::Pivots::new(10_000),
            },
            cutoff: None,
            bound: solve::Bound::Each,
        })
        .unwrap()
    {
        outcome::Outcome::Optimal(view) => (
            vertex::Vertex::new(view.values().map(|(_, val)| val).collect()),
            view.safe().unwrap().unwrap(),
        ),
        other => panic!("expected optimal root LP, got {other:?}"),
    };
    let objective = lp
        .formulation()
        .objective(level::Id::new(0))
        .unwrap()
        .clone();

    let weights = work::Weights::default();
    let grain = work::Grain::new(work::Units::new(256), work::Units::new(256));
    let families = families::Families::of(families::Mode::On).with(milp_core::cut::Family::Gomory);
    let gomory = gomory_settings::Settings {
        room: gomory_settings::Room::Stall,
        ..gomory_settings::Settings::default()
    };
    let cut_settings = settings::Settings {
        append: settings::Append::Batch,
        ..settings::Settings::default()
    };
    let context = context::Context::new(
        families,
        gomory,
        cut_settings,
        weights,
        grain,
        net::SafetyNet::Off,
    );

    let source = base::ClassBases::new();
    let mut classified = classified::Classified::default();
    let mut board = TestBoard::new(budget_limit);
    let mut prep = preparation::Preparation::new(level::Id::new(0), boxes.clone(), point, bound);

    let mut round = loop {
        if board.job.limit().reached(board.job.clock()) {
            return (Vec::new(), None, board.job.clock().get());
        }
        let adv = prep.advance(preparation::Advance {
            lp: &lp,
            cap: pivots::Pivots::new(10_000),
            source: &source,
            context,
            rooted: work::Units::new(0),
            classified: &mut classified,
            pacing: grain,
            job: Some(&board.job),
        });
        board.job.count(adv.tally);
        match adv.prepared {
            preparation::Prepared::Going(next) => prep = *next,
            preparation::Prepared::Ready(round) => break *round,
        }
    };

    let mut pool = pool::CutPool::new();
    pool.begin(level::Id::new(0), &boxes);
    let mut chunk = chunk::Chunk::new(&lp, weights);
    let mut trace = Vec::new();
    let mut final_bound = None;

    for _ in 0..1_000 {
        if board.job.limit().reached(board.job.clock()) {
            break;
        }
        let before_events = board.events.len();
        let (advanced, taken) = round
            .advance(
                &mut lp, &mut pool, &objective, &mut chunk, &mut board, context,
            )
            .unwrap();
        board.job.count(tally::Tally::opened(taken.work()));

        let mut step_cuts = milp_core::cut::Cuts::default();
        for ev in board.events.get(before_events..).unwrap_or_default() {
            if let record::Event::Cut(c) = ev {
                step_cuts = step_cuts.add(*c);
            }
        }
        trace.push(TraceStep {
            cuts: step_cuts,
            work: taken.work(),
        });
        if let round::Advanced::Ended(harvest) = advanced {
            final_bound = harvest.bound().and_then(value::Value::integral);
            break;
        }
    }

    (trace, final_bound, board.job.clock().get())
}

#[test]
fn strict_prefix_determinism_w_vs_8w_cut_loop() {
    let (trace_w, _, clock_w) = run_prefix_trace(4_096);
    let (trace_8w, bound_8w, clock_8w) = run_prefix_trace(32_768);
    let (trace_8w_repeat, bound_8w_repeat, clock_8w_repeat) = run_prefix_trace(32_768);

    assert_eq!(trace_8w, trace_8w_repeat);
    assert_eq!(bound_8w, bound_8w_repeat);
    assert_eq!(clock_8w, clock_8w_repeat);
    assert!(!trace_w.is_empty());
    assert!(trace_8w.len() >= trace_w.len());
    assert!(clock_8w >= clock_w);

    // Every action before the W limit stopped must match the 8*W run step-for-step.
    let prefix_len = trace_w.len().saturating_sub(1);
    assert!(prefix_len > 0);
    assert_eq!(
        trace_w.get(..prefix_len),
        trace_8w.get(..prefix_len),
        "W run must be an exact prefix of 8*W run"
    );
}

#[test]
fn family_scheduler_integration_cooldown_and_density_lifecycle() {
    let active = families::Families::of(families::Mode::On).with(milp_core::cut::Family::Gomory);
    let mut sched = FamilyScheduler::new(ContextMode::Root, work::Units::new(32_768));

    for r in 0..4 {
        let alloc = sched.allocate(active, CglpMode::Active);
        assert!(alloc.round_budget().get() > 0);
        if r < 2 {
            assert!(alloc.family_budget(Slot::Mir).get() > 0);
            assert!(alloc.family_budget(Slot::Cglp).get() > 0);
        }
        sched.observe_separation(Slot::Mir, work::Units::new(8_192), 4);
        sched.observe_separation(Slot::Cglp, work::Units::new(8_192), 0);
        sched.finish_round(work::Units::new(32_768), 2.0, 100.0, GridStep::None);
    }

    assert!(matches!(
        sched.telemetry(Slot::Cglp).state(),
        FamilyState::Cooldown { .. }
    ));
    assert_eq!(sched.telemetry(Slot::Mir).state(), FamilyState::Active);

    sched.reset();
    assert_eq!(sched.telemetry(Slot::Cglp).state(), FamilyState::Active);
}
