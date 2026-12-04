//! Criterion microbenchmarks for `milp-core` cutting-plane separation rounds.
//!
//! Measures root cutting-plane preparation and separation across standard cut families (lifted
//! knapsack cover, mixed-integer rounding, conflict-graph clique, and `{0, 1/2}` Chvatal-Gomory),
//! the full eight-family suite (adding flow cover, strong CG, Gomory mixed-integer tableau, and
//! implied-bound cuts), and isolated Gomory tableau separation on deterministic fractional roots.
//!
//! # References
//!
//! - Tobias Achterberg (2007), "Constraint Integer Programming", PhD thesis, Technische
//!   Universität Berlin, published by Cuvillier, Göttingen, 2009.
//! - Egon Balas, Sebastián Ceria, Gérard Cornuéjols, and N. Natraj (1996), "Gomory cuts
//!   revisited", Operations Research Letters 19(1):1-9.
//! - F. Wesselmann and U. H. Suhl (2012), "Implementing cutting plane management and selection
//!   techniques", Technical Report, University of Paderborn, Optimization Online 2012/12/3714.

use std::hint::black_box;
use std::sync::Arc;

use criterion::{BatchSize, Criterion, criterion_group, criterion_main};

use milp_core::certificate::proof;
use milp_core::control::{net, tally, work};
use milp_core::cut::{self, base, context, families, gomory, pool, round, settings};
use milp_core::lp::{self, boxes, chunk, formulation, pivots, row as lp_row, vertex};
use milp_core::model::{builder, column, level, problem, row};
use milp_core::space::{change, fixing, hold, record, shared, solution, validity};
use milp_simplex::{bound, column as simplex_column, outcome, row as simplex_row, solve};

/// Deterministic multi-knapsack + parity + continuous-slack MILP with a strongly fractional LP
/// root that exercises multiple cut families cleanly.
fn build_cut_benchmark_problem(n_bin: usize) -> Option<Arc<problem::MipProblem>> {
    let mut b = builder::Builder::new();
    let mut bins = Vec::with_capacity(n_bin);
    for _ in 0..n_bin {
        bins.push(
            b.column(
                simplex_column::Bounds::new(0, 1).ok()?,
                column::Integrality::Integer,
            )
            .ok()?,
        );
    }
    let slack = b
        .column(
            simplex_column::Bounds::new(0, 4).ok()?,
            column::Integrality::Continuous,
        )
        .ok()?;

    let mut row_tag = 0_u32;
    // Two dense knapsack rows with odd/prime weights plus continuous slack.
    let mut knap_a: Vec<(column::Id, i64)> = bins
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, 7 + i64::try_from((i * 5) % 19).unwrap_or(0)))
        .collect();
    knap_a.push((slack, -2));
    b.row(
        knap_a,
        simplex_row::Range::AtMost(i64::try_from(n_bin * 6).unwrap_or(60)),
        row::Origin::Model(row::Tag::new(row_tag)),
    )
    .ok()?;
    row_tag += 1;

    let knap_b: Vec<(column::Id, i64)> = bins
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, 5 + i64::try_from((i * 7 + 3) % 17).unwrap_or(0)))
        .collect();
    b.row(
        knap_b,
        simplex_row::Range::AtMost(i64::try_from(n_bin * 5 + 1).unwrap_or(51)),
        row::Origin::Model(row::Tag::new(row_tag)),
    )
    .ok()?;
    row_tag += 1;

    // Odd-cycle / clique / {0, 1/2} parity rows over overlapping triples.
    for i in 0..n_bin {
        let a = *bins.get(i)?;
        let b_col = *bins.get((i + 1) % n_bin)?;
        let c_col = *bins.get((i + 2) % n_bin)?;
        b.row(
            vec![(a, 2), (b_col, 2), (c_col, 2)],
            simplex_row::Range::AtMost(3),
            row::Origin::Model(row::Tag::new(row_tag)),
        )
        .ok()?;
        row_tag += 1;
    }

    // Minimization objective favoring high-weight items to create fractional LP vertices.
    let mut obj_terms: Vec<(column::Id, i64)> = bins
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, -(11 + i64::try_from((i * 3) % 13).unwrap_or(0))))
        .collect();
    obj_terms.push((slack, 9));
    let obj_id = b.objective(obj_terms).ok()?;
    b.level(level::Level::new(
        obj_id,
        0,
        None,
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .ok()?;

    Some(Arc::new(b.build()))
}

struct RootState {
    lp: lp::NodeLp,
    boxes: boxes::Boxes,
    point: vertex::Vertex,
    bound: bound::Safe,
}

fn solve_root_state(problem: &Arc<problem::MipProblem>) -> Option<RootState> {
    let form = formulation::Formulation::new(Arc::clone(problem)).ok()?;
    let mut lp = lp::NodeLp::new(form);
    let root_boxes = boxes::Boxes::read(&lp, &[])?;
    let req = solve::Request {
        budget: solve::Budget {
            pivots: solve::Pivots::new(20_000),
        },
        cutoff: None,
        bound: solve::Bound::Each,
    };
    let (point, safe) = match lp.engine_mut().solve(req).ok()? {
        outcome::Outcome::Optimal(view) => {
            let pt = vertex::Vertex::new(view.values().map(|(_, v)| v).collect());
            let safe = view.safe().ok()??;
            (pt, safe)
        }
        _ => return None,
    };

    Some(RootState {
        lp,
        boxes: root_boxes,
        point,
        bound: safe,
    })
}

fn run_cut_loop(mut state: RootState, fams: families::Families) -> usize {
    let Some(objective) = state.lp.formulation().objective(level::Id::new(0)).cloned() else {
        return 0;
    };
    let weights = work::Weights::default();
    let ctx = context::Context::new(
        fams,
        gomory::settings::Settings::default(),
        settings::Settings::default(),
        weights,
        work::Grain::new(
            work::Units::new(u64::MAX / 4),
            work::Units::new(u64::MAX / 4),
        ),
        net::SafetyNet::Off,
    );
    let mut cut_pool = pool::CutPool::new();
    cut_pool.begin(level::Id::new(0), &state.boxes);

    let Some(mut cut_round) = round::Round::new(round::Start {
        lp: &state.lp,
        level: level::Id::new(0),
        boxes: state.boxes,
        point: state.point,
        bound: state.bound,
        rooted: work::Units::new(0),
        cap: pivots::Pivots::new(10_000),
        source: &base::ClassBases,
        context: ctx,
    }) else {
        return 0;
    };

    let mut chunk_state = chunk::Chunk::new(&state.lp, weights);
    let mut board = BenchBoard::new();
    for _ in 0..5_000 {
        let Ok((advanced, _)) = cut_round.advance(
            &mut state.lp,
            &mut cut_pool,
            &objective,
            &mut chunk_state,
            &mut board,
            ctx,
        ) else {
            break;
        };
        if matches!(advanced, round::Advanced::Ended(_)) {
            break;
        }
    }

    state
        .lp
        .formulation()
        .rows()
        .iter()
        .filter(|r| r.origin() == lp_row::Origin::Cut)
        .count()
}

fn bench_cut_separation(c: &mut Criterion) {
    let Some(problem) = build_cut_benchmark_problem(16) else {
        return;
    };

    let mut group = c.benchmark_group("cut_separation");

    let standard = families::Families::of(families::Mode::On);
    group.bench_function("root_round_standard_4_families", |bencher| {
        bencher.iter_batched(
            || solve_root_state(&problem),
            |state| {
                let count = state.map_or(0, |s| run_cut_loop(s, standard));
                black_box(count)
            },
            BatchSize::SmallInput,
        );
    });

    let all_eight = cut::Family::ALL
        .into_iter()
        .fold(families::Families::of(families::Mode::Off), |f, fam| {
            f.with(fam)
        });
    group.bench_function("root_round_all_8_families", |bencher| {
        bencher.iter_batched(
            || solve_root_state(&problem),
            |state| {
                let count = state.map_or(0, |s| run_cut_loop(s, all_eight));
                black_box(count)
            },
            BatchSize::SmallInput,
        );
    });

    let gomory_only = families::Families::of(families::Mode::Off).with(cut::Family::Gomory);
    group.bench_function("root_round_gomory_tableau", |bencher| {
        bencher.iter_batched(
            || solve_root_state(&problem),
            |state| {
                let count = state.map_or(0, |s| run_cut_loop(s, gomory_only));
                black_box(count)
            },
            BatchSize::SmallInput,
        );
    });

    group.finish();
}

struct BenchBoard {
    recorder: BenchRecorder,
    counters: record::Counters,
    bound: Option<proof::Proven>,
    level: level::View,
    held: Vec<hold::Hold>,
}

impl BenchBoard {
    fn new() -> Self {
        Self {
            recorder: BenchRecorder,
            counters: record::Counters::default(),
            bound: None,
            level: level::View::new(level::Id::new(0), level::Position::Last),
            held: Vec::new(),
        }
    }
}

struct BenchRecorder;

impl record::Recorder for BenchRecorder {
    fn count(&mut self, _tally: tally::Tally) {}
    fn time(&mut self, _span: record::Span) {}
    fn event(&mut self, _event: record::Event) {}
}

impl shared::Shared for BenchBoard {
    type Witness = ();

    fn offer(&mut self, _solution: solution::Solution<Self::Witness>) -> shared::Offered {
        shared::Offered::Kept
    }

    fn raise(&mut self, bound: proof::Proven) -> shared::Raised {
        self.bound = Some(bound);
        shared::Raised::Raised
    }

    fn fix(&mut self, _change: change::Change, _validity: validity::Validity) {}

    fn incumbent(&self) -> Option<&solution::Solution<Self::Witness>> {
        None
    }

    fn bound(&self) -> Option<proof::Proven> {
        self.bound
    }

    fn held(&self) -> &[hold::Hold] {
        &self.held
    }

    fn open(&self) -> bool {
        true
    }

    fn level(&self) -> level::View {
        self.level
    }

    fn fixings(&self) -> fixing::View<'_> {
        fixing::View::new(&[])
    }

    fn record(&mut self) -> &mut dyn record::Recorder {
        &mut self.recorder
    }

    fn counters(&self) -> &record::Counters {
        &self.counters
    }

    fn resolve(&mut self) {}
}

criterion_group!(cut_separation_benches, bench_cut_separation);
criterion_main!(cut_separation_benches);
