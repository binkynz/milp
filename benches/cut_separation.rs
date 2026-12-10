//! Criterion microbenchmarks for `milp-mip` cutting-plane separation rounds over
//! [`session::LpSession`].
//!
//! Measures root cutting-plane preparation and separation across standard cut families (lifted
//! knapsack cover, mixed-integer rounding, conflict-graph clique, and `{0, 1/2}` Chvatal-Gomory),
//! the full nine-family suite (adding flow cover, strong CG, Gomory mixed-integer tableau,
//! implied-bound, and CGLP cuts), and isolated Gomory tableau separation on deterministic
//! fractional roots.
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

use milp_core::problem::{self, builder, column, constraint, objective};
use milp_core::{clock, domain};
use milp_mip::cuts::{cut, exact, gomory, pool, round, scheduler, separate, settings};
use milp_mip::kernel::{model as kernel_model, structure};
use milp_mip::lp_bridge::session;
use milp_mip::policy;

/// Deterministic multi-knapsack + parity + continuous-slack MILP with a strongly fractional LP
/// root that exercises multiple cut families cleanly.
fn build_cut_benchmark_problem(n_bin: usize) -> Option<Arc<problem::Problem>> {
    let mut b = builder::Builder::new();
    let mut bins = Vec::with_capacity(n_bin);
    for _ in 0..n_bin {
        bins.push(b.add_binary().ok()?);
    }
    let slack = b.add_continuous(0_i64, 4_i64).ok()?;

    let mut row_tag = 0_u32;
    let mut knap_a: Vec<(column::Id, i64)> = bins
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, 7 + i64::try_from((i * 5) % 19).unwrap_or(0)))
        .collect();
    knap_a.push((slack, -2));
    b.add_linear_domain(
        knap_a,
        domain::Range::AtMost(i64::try_from(n_bin * 6).unwrap_or(60)),
        constraint::Origin::Model(constraint::Tag::new(row_tag)),
    )
    .ok()?;
    row_tag += 1;

    let knap_b: Vec<(column::Id, i64)> = bins
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, 5 + i64::try_from((i * 7 + 3) % 17).unwrap_or(0)))
        .collect();
    b.add_linear_domain(
        knap_b,
        domain::Range::AtMost(i64::try_from(n_bin * 5 + 1).unwrap_or(51)),
        constraint::Origin::Model(constraint::Tag::new(row_tag)),
    )
    .ok()?;
    row_tag += 1;

    for i in 0..n_bin {
        let a = *bins.get(i)?;
        let b_col = *bins.get((i + 1) % n_bin)?;
        let c_col = *bins.get((i + 2) % n_bin)?;
        b.add_linear_domain(
            vec![(a, 2), (b_col, 2), (c_col, 2)],
            domain::Range::AtMost(3),
            constraint::Origin::Model(constraint::Tag::new(row_tag)),
        )
        .ok()?;
        row_tag += 1;
    }

    let mut obj_terms: Vec<(column::Id, i64)> = bins
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, -(11 + i64::try_from((i * 3) % 13).unwrap_or(0))))
        .collect();
    obj_terms.push((slack, 9));
    b.add_level(
        objective::Sense::Minimize,
        obj_terms,
        0_i64,
        objective::HoldRule::exact(),
    )
    .ok()?;

    Some(Arc::new(b.build().ok()?))
}

struct RootState {
    problem: Arc<problem::Problem>,
    structure: structure::Structure,
    lp: session::LpSession,
    primal: Vec<f64>,
    clock: clock::DetClock,
    level: objective::LevelId,
}

fn solve_root_state(problem: &Arc<problem::Problem>) -> Option<RootState> {
    let km = kernel_model::Model::from_problem(problem).ok()?;
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let extracted_struct = structure::Structure::extract_from_model(&km, &mut clk);
    let lp_policy = policy::LpBridgePolicy::default();
    let mut lp = session::LpSession::from_problem(problem, lp_policy).ok()?;
    let req = session::LpRequest::from_policy(&lp_policy);
    let session::LpOutcome::Optimal { primal, .. } = lp.solve(req, None, &mut clk).ok()? else {
        return None;
    };

    Some(RootState {
        problem: Arc::clone(problem),
        structure: extracted_struct,
        lp,
        primal,
        clock: clk,
        level: objective::LevelId::new(0),
    })
}

fn run_cut_loop(mut state: RootState, cut_settings: settings::CutSettings) -> usize {
    let validity = state.problem.validity();
    let mut cut_pool = pool::CutPool::from_settings(&cut_settings);
    let driver = round::CutRound::new(cut_settings.policy);
    let req = session::LpRequest::from_policy(&state.lp.policy());
    let use_tableau = cut_settings.families.contains(cut::SeparatorSlot::Gomory);
    let mut active_count = 0_usize;

    for _ in 0..3 {
        let col_sides = exact::read_session_col_bound_sides(&state.problem, &state.lp);
        let row_sides = exact::read_session_row_bound_sides(&state.problem, &state.lp);
        let model_ctx = separate::ModelContext::new(&state.problem, &state.structure);
        let relax_state = separate::RelaxationState::new(&col_sides, &row_sides, &state.primal);
        let scope = separate::SeparationScope::root(validity, state.level);
        let budget = scheduler::RoundBudget::new(64, 8_192, 50_000);
        let mapping = gomory::TableauRowMapping::empty();
        let tableau = if use_tableau {
            Some(round::TableauInput {
                session: &mut state.lp,
                mapping: &mapping,
            })
        } else {
            None
        };

        let out = driver.run(
            round::CutRoundInput::new(model_ctx, relax_state, scope, budget, cut_settings),
            &[],
            tableau,
            &mut cut_pool,
            &mut state.clock,
        );
        if out.accepted.is_empty() && out.pool_hits.is_empty() {
            break;
        }

        let mut appended = false;
        for cut_obj in &out.accepted {
            if state
                .lp
                .append_integer_row(cut_obj.terms(), domain::Range::AtMost(cut_obj.upper()))
                .is_ok()
            {
                active_count = active_count.saturating_add(1);
                appended = true;
            }
        }
        for sref in &out.pool_hits {
            if let Some(entry) = cut_pool.entry(sref.row_ref)
                && state
                    .lp
                    .append_integer_row(entry.cut.terms(), domain::Range::AtMost(entry.cut.upper()))
                    .is_ok()
            {
                active_count = active_count.saturating_add(1);
                appended = true;
            }
        }
        if !appended {
            break;
        }

        match state.lp.solve(req, None, &mut state.clock) {
            Ok(session::LpOutcome::Optimal { primal, .. }) => {
                state.primal = primal;
            }
            _ => break,
        }
    }

    active_count
}

fn family_mask_for(slots: &[cut::SeparatorSlot]) -> settings::FamilyMask {
    let mut bits = 0_u32;
    for slot in slots {
        bits |= 1_u32 << slot.bit();
    }

    settings::FamilyMask::new(bits)
}

fn bench_cut_separation(c: &mut Criterion) {
    let Some(problem) = build_cut_benchmark_problem(16) else {
        return;
    };

    let mut group = c.benchmark_group("cut_separation");

    let standard_mask = family_mask_for(&[
        cut::SeparatorSlot::Knapsack,
        cut::SeparatorSlot::Mir,
        cut::SeparatorSlot::Clique,
        cut::SeparatorSlot::ZeroHalf,
    ]);
    let mut standard = settings::CutSettings::default();
    standard.families = standard_mask;
    standard.policy.family_bits = standard_mask.bits();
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

    let all_nine = settings::CutSettings::default();
    group.bench_function("root_round_all_9_families", |bencher| {
        bencher.iter_batched(
            || solve_root_state(&problem),
            |state| {
                let count = state.map_or(0, |s| run_cut_loop(s, all_nine));
                black_box(count)
            },
            BatchSize::SmallInput,
        );
    });

    let gomory_mask = family_mask_for(&[cut::SeparatorSlot::Gomory]);
    let mut gomory_only = settings::CutSettings::default();
    gomory_only.families = gomory_mask;
    gomory_only.policy.family_bits = gomory_mask.bits();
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

criterion_group!(cut_separation_benches, bench_cut_separation);
criterion_main!(cut_separation_benches);
