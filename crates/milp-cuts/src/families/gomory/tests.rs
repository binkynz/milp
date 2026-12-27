use std::collections::BTreeMap;

use milp_core::problem::{self, builder, constraint, objective};
use milp_core::space::{node, validity};
use milp_core::{clock, domain, row_origin};
use milp_exact::number;
use milp_model::kernel::{cut, cut_proof, structure};
use milp_model::lp_bridge::{basis, session};
use milp_model::policy;

use crate::env as separate;
use crate::exact;
use crate::families::gomory;
use crate::families::gomory::tableau as gomory_tableau;
use crate::settings;

// Odd cycle `x_i + x_{i+1} <= 1` over three binaries, whose LP optimum is all-half, with each
// edge posed as a cardinality row or as an all-ones linear row.
fn odd_cycle(as_cardinality: bool) -> problem::Problem {
    let mut b = builder::Builder::new();
    let [x0, x1, x2] = std::array::from_fn(|_| b.add_binary().expect("bin"));
    for (ends, tag) in [[x0, x1], [x1, x2], [x2, x0]].into_iter().zip(0_u32..) {
        let origin = constraint::Origin::Model(constraint::Tag::new(tag));
        if as_cardinality {
            b.add_cardinality(ends, constraint::CardinalitySense::AtMost, 1, origin)
        } else {
            let terms = ends.into_iter().map(|c| (c, 1)).collect();
            b.add_linear_domain(terms, domain::Range::AtMost(1), origin)
        }
        .expect("edge");
    }
    b.add_level(
        objective::Sense::Maximize,
        [(x0, 1), (x1, 1), (x2, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .expect("obj");
    let prob = b.build().expect("prob");
    let is_cardinality = prob
        .constraints()
        .iter()
        .all(|(_, con)| matches!(con.kind(), constraint::ConstraintKind::Cardinality(_)));
    assert_eq!(is_cardinality, as_cardinality);
    prob
}

fn odd_cycle_env<'a>(
    prob: &'a problem::Problem,
    st: &'a structure::Structure,
    relaxation: separate::RelaxationState<'a>,
    scope: settings::GomoryScope,
) -> separate::SeparationEnv<'a> {
    let mut cfg = settings::CutSettings::default();
    cfg.gomory.scope = scope;
    separate::SeparationEnv::new(
        separate::ModelContext::new(prob, st),
        relaxation,
        separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
    )
    .with_control(separate::PassControl::new(cfg, u64::MAX, None))
}

// Cut for the first column from an explicit all-half tableau row.
fn odd_cycle_explicit_cut(as_cardinality: bool, scope: settings::GomoryScope) -> cut::Cut {
    let prob = odd_cycle(as_cardinality);
    let st = structure::Structure::new();
    let col_sides = exact::read_col_bound_sides(&prob);
    let row_sides = exact::read_row_bound_sides(&prob);
    let relaxation = separate::RelaxationState::new(&col_sides, &row_sides, &[0.5; 3]);
    let env = odd_cycle_env(&prob, &st, relaxation, scope);
    let rho: Vec<_> = prob
        .constraints()
        .iter()
        .zip([0.5, -0.5, 0.5])
        .map(|((cid, _), w)| (gomory_tableau::TableauRowOrigin::Problem(cid), w))
        .collect();
    let (x0, _) = prob.columns().iter().next().expect("x0");
    gomory::separate_explicit_row(
        &env,
        gomory_tableau::TableauVar::Column(x0),
        &rho,
        &[Some(basis::BasisStatus::Basic); 3],
        &[Some(basis::BasisStatus::Upper); 3],
        &[],
    )
    .expect("odd-cycle cut")
}

// Cuts and work of a clocked pass over the live tableau of the solved relaxation.
fn odd_cycle_session_pass(
    as_cardinality: bool,
    scope: settings::GomoryScope,
) -> separate::SeparationResult {
    let prob = odd_cycle(as_cardinality);
    let st = structure::Structure::new();
    let lp_pol = policy::LpBridgePolicy::default();
    let mut lp = session::LpSession::from_problem(&prob, lp_pol).expect("lp");
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let req = session::LpRequest::from_policy(&lp_pol);
    let session::LpOutcome::Optimal { primal, .. } = lp.solve(req, None, &mut clk).expect("solve")
    else {
        panic!("odd-cycle relaxation is feasible and bounded");
    };
    assert!(primal.iter().all(|v| (v - 0.5).abs() < 1e-9));
    let col_sides = exact::read_session_col_bound_sides(&prob, &lp);
    let row_sides = exact::read_session_row_bound_sides(&prob, &lp);
    let relaxation = separate::RelaxationState::new(&col_sides, &row_sides, &primal);
    let env = odd_cycle_env(&prob, &st, relaxation, scope);
    let before = clk.family_count(clock::CounterFamily::Cut);
    let mapping = gomory::TableauRowMapping::empty();
    let res = gomory::separate_session_clocked(&mut lp, &mapping, &env, Some(&mut clk));
    let recorded = clk.family_count(clock::CounterFamily::Cut) - before;
    assert_eq!(recorded, res.work);
    res
}

fn assert_same_cut(card: &cut::Cut, lin: &cut::Cut) {
    assert!(card.efficacy(&[0.5; 3]) > 0.0);
    assert_eq!(card.terms(), lin.terms());
    assert_eq!(card.upper(), lin.upper());
    assert_eq!(card.proof().evidence, lin.proof().evidence);
}

#[test]
fn cardinality_rows_derive_the_same_cut_as_all_ones_linear_rows() {
    for scope in [settings::GomoryScope::Node, settings::GomoryScope::Level] {
        assert_same_cut(
            &odd_cycle_explicit_cut(true, scope),
            &odd_cycle_explicit_cut(false, scope),
        );

        let card = odd_cycle_session_pass(true, scope);
        let lin = odd_cycle_session_pass(false, scope);
        assert!(!card.cuts.is_empty(), "{scope:?} dropped every row");
        assert_eq!(card.cuts.len(), lin.cuts.len());
        for (c, l) in card.cuts.iter().zip(&lin.cuts) {
            assert_same_cut(c, l);
        }
        assert_eq!(card.work, lin.work);
    }
}

#[test]
fn support_budget_policy_scales_smoothly_with_columns_without_truncation_cliff() {
    let low_row_medium_wide = gomory::SupportBudgetPolicy::DEFAULT.bonus(126, 2_700);
    assert_eq!(low_row_medium_wide, 2_700);

    let small_rows_wide_cols = gomory::SupportBudgetPolicy::DEFAULT.bonus(100, 127_000);
    assert_eq!(small_rows_wide_cols, 127_000);

    let mid_rows_wide_cols = gomory::SupportBudgetPolicy::DEFAULT.bonus(512, 127_000);
    assert_eq!(mid_rows_wide_cols, 127_000);

    let large_rows_mod_cols = gomory::SupportBudgetPolicy::DEFAULT.bonus(2_048, 8_000);
    assert_eq!(large_rows_mod_cols, 2_000);

    let large_rows_wide_cols = gomory::SupportBudgetPolicy::DEFAULT.bonus(2_048, 20_000);
    assert_eq!(large_rows_wide_cols, 5_000);

    let large_rows_wider_cols = gomory::SupportBudgetPolicy::DEFAULT.bonus(2_048, 40_000);
    assert_eq!(large_rows_wider_cols, 10_000);
}

#[test]
fn derive_gmi_cut_preserves_zero_work_when_primary_succeeds() {
    let mut b = builder::Builder::new();
    let x0 = b.add_integer(0, 10).expect("x0");
    let x1 = b.add_integer(0, 10).expect("x1");
    let r0 = b
        .add_linear_domain(
            vec![(x0, 2), (x1, 2)],
            domain::Range::AtMost(5),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("r0");
    b.add_level(
        objective::Sense::Maximize,
        [(x0, 1), (x1, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .expect("obj");
    let prob = b.build().expect("prob");
    let st = structure::Structure::new();
    let col_sides = exact::read_col_bound_sides(&prob);
    let row_sides = exact::read_row_bound_sides(&prob);
    let point = [2.5_f64, 0.0_f64];
    let env = separate::SeparationEnv::new(
        separate::ModelContext::new(&prob, &st),
        separate::RelaxationState::new(&col_sides, &row_sides, &point),
        separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
    );
    let active_cuts = BTreeMap::new();
    let col_statuses = [
        Some(basis::BasisStatus::Basic),
        Some(basis::BasisStatus::Lower),
    ];
    let row_statuses = [Some(basis::BasisStatus::Upper)];
    let ctx = gomory_tableau::GomoryContext {
        env: &env,
        statuses: gomory_tableau::TableauStatuses {
            active_cuts: &active_cuts,
            col_statuses: &col_statuses,
            row_statuses: &row_statuses,
        },
        limits: gomory_tableau::GomoryLimits {
            away_rhs: 1e-2,
            min_eff: 1e-6,
            max_support: 100,
            max_range: 1_000_000,
        },
    };
    let raw_rho = [(gomory_tableau::TableauRowOrigin::Problem(r0), 0.5_f64)];
    let cand = gomory::CandidateRow {
        position_slot: 0,
        var: gomory_tableau::TableauVar::Column(x0),
        score: 1.0,
    };
    let mut row_norms = BTreeMap::new();
    let mut meter = gomory::GomoryMeter::new(u64::MAX, None);
    let cut = match gomory::derive::derive_gmi_cut(
        &ctx,
        cand,
        &raw_rho,
        &col_sides,
        &mut row_norms,
        &mut meter,
    ) {
        gomory::DeriveOutcome::Cut(c) => c,
        _ => panic!("primary cut"),
    };
    assert!(
        row_norms.is_empty(),
        "primary success must not inspect row norms"
    );
    assert!(cut.efficacy(&point) > 0.0);
    assert!(meter.work > 0);
}

#[test]
fn gomory_does_not_double_count_restored_slack_row_premise() {
    let mut b = builder::Builder::new();
    let x0 = b.add_integer(0, 10).expect("x0");
    let x1 = b.add_integer(0, 10).expect("x1");
    let r0 = b
        .add_linear_domain(
            vec![(x0, 2), (x1, 2)],
            domain::Range::AtMost(5),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("r0");
    b.add_level(
        objective::Sense::Maximize,
        [(x0, 1), (x1, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .expect("obj");
    let prob = b.build().expect("prob");
    let st = structure::Structure::new();
    let col_sides = exact::read_col_bound_sides(&prob);
    let row_sides = exact::read_row_bound_sides(&prob);
    let point = [2.5_f64, 0.0_f64];
    let env = separate::SeparationEnv::new(
        separate::ModelContext::new(&prob, &st),
        separate::RelaxationState::new(&col_sides, &row_sides, &point),
        separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
    );
    let active_cuts = BTreeMap::new();
    let col_statuses = [
        Some(basis::BasisStatus::Basic),
        Some(basis::BasisStatus::Lower),
    ];
    let row_statuses = [Some(basis::BasisStatus::Upper)];
    let ctx = gomory_tableau::GomoryContext {
        env: &env,
        statuses: gomory_tableau::TableauStatuses {
            active_cuts: &active_cuts,
            col_statuses: &col_statuses,
            row_statuses: &row_statuses,
        },
        limits: gomory_tableau::GomoryLimits {
            away_rhs: 1e-2,
            min_eff: 1e-6,
            max_support: 100,
            max_range: 1_000_000,
        },
    };
    let raw_rho = [(gomory_tableau::TableauRowOrigin::Problem(r0), 0.5_f64)];
    let cand = gomory::CandidateRow {
        position_slot: 0,
        var: gomory_tableau::TableauVar::Column(x0),
        score: 1.0,
    };
    let mut row_norms = BTreeMap::new();
    let mut meter = gomory::GomoryMeter::new(u64::MAX, None);
    let cut = match gomory::derive::derive_gmi_cut(
        &ctx,
        cand,
        &raw_rho,
        &col_sides,
        &mut row_norms,
        &mut meter,
    ) {
        gomory::DeriveOutcome::Cut(c) => c,
        _ => panic!("cut"),
    };
    if let milp_model::kernel::cut_proof::ProofEvidence::Combined(comb) = &cut.proof().evidence {
        let r0_count = comb
            .rows
            .iter()
            .filter(|&&(rp, _)| {
                matches!(
                    rp,
                    milp_model::kernel::cut_proof::RowPremise::Problem { constraint, .. }
                        if constraint == r0
                )
            })
            .count();
        assert_eq!(
            r0_count, 1,
            "row premise r0 must appear exactly once: {:?}",
            comb.rows
        );
    } else {
        panic!("expected CombinedProof");
    }
}

#[test]
fn mixed_density_99_short_plus_1m_dense_runs_short_candidates() {
    let mut b = builder::Builder::new();
    let x0 = b.add_integer(0, 10).expect("x0");
    let x1 = b.add_integer(0, 10).expect("x1");
    let x2 = b.add_integer(0, 10).expect("x2");
    let mut short_rows = Vec::with_capacity(99);
    for idx in 0_u32..99 {
        let r = b
            .add_linear_domain(
                vec![(x0, 2), (x1, 2), (x2, 2)],
                domain::Range::AtMost(5),
                constraint::Origin::Model(constraint::Tag::new(idx)),
            )
            .expect("short row");
        short_rows.push(r);
    }
    // 1,000,000-nnz dense row using 1,000,000 columns.
    let mut dense_terms = Vec::with_capacity(1_000_000);
    dense_terms.push((x0, 1));
    for _ in 1..1_000_000 {
        let c = b.add_binary().expect("dense col");
        dense_terms.push((c, 1));
    }
    let dense_row = b
        .add_linear_domain(
            dense_terms,
            domain::Range::AtMost(500_000),
            constraint::Origin::Model(constraint::Tag::new(99)),
        )
        .expect("dense_row");
    b.add_level(
        objective::Sense::Maximize,
        [(x0, 1), (x1, 1), (x2, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .expect("obj");
    let prob = b.build().expect("prob");
    let st = structure::Structure::new();
    let col_sides = exact::read_col_bound_sides(&prob);
    let row_sides = exact::read_row_bound_sides(&prob);
    let mut point = vec![0.0_f64; prob.columns().len()];
    if let Some(p) = point.get_mut(x0.slot()) {
        *p = 2.5;
    }
    let budget = 10_000_u64;
    let env = separate::SeparationEnv::new(
        separate::ModelContext::new(&prob, &st),
        separate::RelaxationState::new(&col_sides, &row_sides, &point),
        separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
    )
    .with_control(separate::PassControl::new(
        crate::settings::CutSettings::default(),
        budget,
        None,
    ));
    let active_cuts = BTreeMap::new();
    let mut col_statuses = vec![Some(basis::BasisStatus::Lower); prob.columns().len()];
    if let Some(s) = col_statuses.get_mut(x0.slot()) {
        *s = Some(basis::BasisStatus::Basic);
    }
    let row_statuses = vec![Some(basis::BasisStatus::Upper); 100];
    let ctx = gomory_tableau::GomoryContext {
        env: &env,
        statuses: gomory_tableau::TableauStatuses {
            active_cuts: &active_cuts,
            col_statuses: &col_statuses,
            row_statuses: &row_statuses,
        },
        limits: gomory_tableau::GomoryLimits {
            away_rhs: 1e-2,
            min_eff: 1e-6,
            max_support: 100,
            max_range: 1_000_000,
        },
    };
    let mut row_norms = BTreeMap::new();
    let mut meter = gomory::GomoryMeter::new(budget, None);
    let dense_outcome = gomory::derive::derive_gmi_cut(
        &ctx,
        gomory::CandidateRow {
            position_slot: 0,
            var: gomory_tableau::TableauVar::Column(x0),
            score: 2.0,
        },
        &[(gomory_tableau::TableauRowOrigin::Problem(dense_row), 0.5)],
        &col_sides,
        &mut row_norms,
        &mut meter,
    );
    assert!(matches!(
        dense_outcome,
        gomory::DeriveOutcome::SkippedBudget
    ));
    assert_eq!(meter.work, 0);

    let mut emitted = 0_usize;
    for (i, r) in short_rows.iter().copied().enumerate() {
        let out = gomory::derive::derive_gmi_cut(
            &ctx,
            gomory::CandidateRow {
                position_slot: u32::try_from(i.saturating_add(1)).unwrap_or(0),
                var: gomory_tableau::TableauVar::Column(x0),
                score: 1.0,
            },
            &[(gomory_tableau::TableauRowOrigin::Problem(r), 0.5)],
            &col_sides,
            &mut row_norms,
            &mut meter,
        );
        let gomory::DeriveOutcome::Cut(cut) = out else {
            panic!("expected short row {i} to emit a cut");
        };
        assert!(cut.efficacy(&point) > 0.0);
        emitted = emitted.saturating_add(1);
    }
    assert_eq!(emitted, 99);
    assert!(meter.work < budget);
}

#[test]
fn mixed_density_5000_short_plus_600k_dense_skips_dense_without_overrun() {
    let mut b = builder::Builder::new();
    let x0 = b.add_integer(0, 10).expect("x0");
    let x1 = b.add_integer(0, 10).expect("x1");
    let x2 = b.add_integer(0, 10).expect("x2");
    let mut short_rows = Vec::with_capacity(5_000);
    for idx in 0_u32..5_000 {
        let r = b
            .add_linear_domain(
                vec![(x0, 2), (x1, 2), (x2, 2)],
                domain::Range::AtMost(5),
                constraint::Origin::Model(constraint::Tag::new(idx)),
            )
            .expect("short row");
        short_rows.push(r);
    }
    let mut dense_terms = Vec::with_capacity(600_000);
    dense_terms.push((x0, 1));
    for _ in 1..600_000 {
        let c = b.add_binary().expect("dense col");
        dense_terms.push((c, 1));
    }
    let dense_row = b
        .add_linear_domain(
            dense_terms,
            domain::Range::AtMost(300_000),
            constraint::Origin::Model(constraint::Tag::new(5_000)),
        )
        .expect("dense_row");
    b.add_level(
        objective::Sense::Maximize,
        [(x0, 1), (x1, 1), (x2, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .expect("obj");
    let prob = b.build().expect("prob");
    let st = structure::Structure::new();
    let col_sides = exact::read_col_bound_sides(&prob);
    let row_sides = exact::read_row_bound_sides(&prob);
    let mut point = vec![0.0_f64; prob.columns().len()];
    if let Some(p) = point.get_mut(x0.slot()) {
        *p = 2.5;
    }
    let budget = 2_000_u64;
    let env = separate::SeparationEnv::new(
        separate::ModelContext::new(&prob, &st),
        separate::RelaxationState::new(&col_sides, &row_sides, &point),
        separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
    )
    .with_control(separate::PassControl::new(
        crate::settings::CutSettings::default(),
        budget,
        None,
    ));
    let active_cuts = BTreeMap::new();
    let mut col_statuses = vec![Some(basis::BasisStatus::Lower); prob.columns().len()];
    if let Some(s) = col_statuses.get_mut(x0.slot()) {
        *s = Some(basis::BasisStatus::Basic);
    }
    let row_statuses = vec![Some(basis::BasisStatus::Upper); 5_001];
    let ctx = gomory_tableau::GomoryContext {
        env: &env,
        statuses: gomory_tableau::TableauStatuses {
            active_cuts: &active_cuts,
            col_statuses: &col_statuses,
            row_statuses: &row_statuses,
        },
        limits: gomory_tableau::GomoryLimits {
            away_rhs: 1e-2,
            min_eff: 1e-6,
            max_support: 100,
            max_range: 1_000_000,
        },
    };
    let mut row_norms = BTreeMap::new();
    let mut meter = gomory::GomoryMeter::new(budget, None);
    let dense_outcome = gomory::derive::derive_gmi_cut(
        &ctx,
        gomory::CandidateRow {
            position_slot: 0,
            var: gomory_tableau::TableauVar::Column(x0),
            score: 2.0,
        },
        &[(gomory_tableau::TableauRowOrigin::Problem(dense_row), 0.5)],
        &col_sides,
        &mut row_norms,
        &mut meter,
    );
    assert!(matches!(
        dense_outcome,
        gomory::DeriveOutcome::SkippedBudget
    ));
    assert_eq!(meter.work, 0);

    let mut emitted = 0_usize;
    for (i, r) in short_rows.iter().copied().enumerate() {
        match gomory::derive::derive_gmi_cut(
            &ctx,
            gomory::CandidateRow {
                position_slot: u32::try_from(i).unwrap_or(0),
                var: gomory_tableau::TableauVar::Column(x0),
                score: 1.0,
            },
            &[(gomory_tableau::TableauRowOrigin::Problem(r), 0.5)],
            &col_sides,
            &mut row_norms,
            &mut meter,
        ) {
            gomory::DeriveOutcome::Cut(_) => emitted = emitted.saturating_add(1),
            gomory::DeriveOutcome::SkippedBudget => break,
            gomory::DeriveOutcome::NoCut | gomory::DeriveOutcome::Stopped => {}
        }
        if meter.work >= budget {
            break;
        }
    }
    assert!(emitted > 0);
    // Loop checks `meter.work >= budget` after each short row, so overshoot is at most one
    // small row (~50 ops).
    assert!(
        meter.work <= budget.saturating_add(128),
        "expected bounded completion near budget: work={} budget={budget}",
        meter.work
    );
}

#[test]
fn check_step_stops_on_frame_expiry() {
    use milp_core::clock;

    let mut b = builder::Builder::new();
    let x0 = b.add_integer(0, 10).expect("x0");
    let x1 = b.add_integer(0, 10).expect("x1");
    let r0 = b
        .add_linear_domain(
            vec![(x0, 2), (x1, 2)],
            domain::Range::AtMost(5),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("r0");
    b.add_level(
        objective::Sense::Maximize,
        [(x0, 1), (x1, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .expect("obj");
    let prob = b.build().expect("prob");
    let st = structure::Structure::new();
    let col_sides = exact::read_col_bound_sides(&prob);
    let row_sides = exact::read_row_bound_sides(&prob);
    let point = [2.5_f64, 0.0_f64];
    let env = separate::SeparationEnv::new(
        separate::ModelContext::new(&prob, &st),
        separate::RelaxationState::new(&col_sides, &row_sides, &point),
        separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
    );
    let active_cuts = BTreeMap::new();
    let col_statuses = [
        Some(basis::BasisStatus::Basic),
        Some(basis::BasisStatus::Lower),
    ];
    let row_statuses = [Some(basis::BasisStatus::Upper)];
    let ctx = gomory_tableau::GomoryContext {
        env: &env,
        statuses: gomory_tableau::TableauStatuses {
            active_cuts: &active_cuts,
            col_statuses: &col_statuses,
            row_statuses: &row_statuses,
        },
        limits: gomory_tableau::GomoryLimits {
            away_rhs: 1e-2,
            min_eff: 1e-6,
            max_support: 100,
            max_range: 1_000_000,
        },
    };
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let cut_rate = u64::from(clk.weights().rate(clock::CounterFamily::Cut)).max(1);
    let stop_at = 10_u64;
    let mut frame = clk.push_stop_frame_sub_ticks(stop_at.saturating_mul(cut_rate));
    let mut meter = gomory::GomoryMeter::new(100, Some(frame.clock_mut()));
    let mut pending = stop_at - 1;
    assert!(!gomory::multipliers::check_step(
        &ctx,
        &mut meter,
        &mut pending
    ));
    assert_eq!(pending, 0);
    assert!(!meter.is_expired());
    pending = 1;
    assert!(gomory::multipliers::check_step(
        &ctx,
        &mut meter,
        &mut pending
    ));
    assert!(meter.is_expired());
    let _ = frame.finish();

    // Verify the row fixture itself produces a valid cut when unbounded.
    let cut = gomory::separate_explicit_row(
        &env,
        gomory_tableau::TableauVar::Column(x0),
        &[(gomory_tableau::TableauRowOrigin::Problem(r0), 0.5)],
        &col_statuses,
        &row_statuses,
        &[],
    );
    assert!(cut.is_some());
}

#[test]
fn gomory_incremental_charge_aborts_on_stop_frame_and_preserves_prefix_determinism() {
    use milp_core::clock;

    let mut b = builder::Builder::new();
    let x0 = b.add_integer(0, 10).expect("x0");
    let mut others = Vec::with_capacity(512);
    for _ in 0..512 {
        others.push(b.add_integer(0, 10).expect("xi"));
    }
    let mut rows = Vec::with_capacity(4);
    for tag in 0_u32..4 {
        let mut terms = Vec::with_capacity(513);
        terms.push((x0, 2));
        for &c in &others {
            terms.push((c, 2));
        }
        rows.push(
            b.add_linear_domain(
                terms,
                domain::Range::AtMost(5),
                constraint::Origin::Model(constraint::Tag::new(tag)),
            )
            .expect("row"),
        );
    }
    b.add_level(
        objective::Sense::Maximize,
        [(x0, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .expect("obj");
    let prob = b.build().expect("prob");
    let st = structure::Structure::new();
    let col_sides = exact::read_col_bound_sides(&prob);
    let row_sides = exact::read_row_bound_sides(&prob);
    let mut point = vec![0.0_f64; prob.columns().len()];
    if let Some(p) = point.get_mut(x0.slot()) {
        *p = 2.5;
    }
    let planning_budget = 500_000_u64;
    let env = separate::SeparationEnv::new(
        separate::ModelContext::new(&prob, &st),
        separate::RelaxationState::new(&col_sides, &row_sides, &point),
        separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
    )
    .with_control(separate::PassControl::new(
        crate::settings::CutSettings::default(),
        planning_budget,
        None,
    ));
    let active_cuts = BTreeMap::new();
    let mut col_statuses = vec![Some(basis::BasisStatus::Lower); prob.columns().len()];
    if let Some(s) = col_statuses.get_mut(x0.slot()) {
        *s = Some(basis::BasisStatus::Basic);
    }
    let row_statuses = vec![Some(basis::BasisStatus::Upper); rows.len()];
    let ctx = gomory_tableau::GomoryContext {
        env: &env,
        statuses: gomory_tableau::TableauStatuses {
            active_cuts: &active_cuts,
            col_statuses: &col_statuses,
            row_statuses: &row_statuses,
        },
        limits: gomory_tableau::GomoryLimits {
            away_rhs: 1e-2,
            min_eff: 1e-6,
            max_support: 1_000,
            max_range: 1_000_000,
        },
    };

    let run_with_stop = |stop_raw_ops: u64| {
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let cut_rate = u64::from(clk.weights().rate(clock::CounterFamily::Cut)).max(1);
        let mut frame = clk.push_stop_frame_sub_ticks(stop_raw_ops.saturating_mul(cut_rate));
        let mut meter = gomory::GomoryMeter::new(planning_budget, Some(frame.clock_mut()));
        let mut row_norms = BTreeMap::new();
        let mut emitted = Vec::new();
        let mut stopped = false;
        for (idx, &r) in rows.iter().enumerate() {
            match gomory::derive::derive_gmi_cut(
                &ctx,
                gomory::CandidateRow {
                    position_slot: u32::try_from(idx).unwrap_or(0),
                    var: gomory_tableau::TableauVar::Column(x0),
                    score: 1.0,
                },
                &[(gomory_tableau::TableauRowOrigin::Problem(r), 0.5)],
                &col_sides,
                &mut row_norms,
                &mut meter,
            ) {
                gomory::DeriveOutcome::Cut(c) => emitted.push(*c),
                gomory::DeriveOutcome::Stopped => {
                    stopped = true;
                    break;
                }
                gomory::DeriveOutcome::NoCut | gomory::DeriveOutcome::SkippedBudget => {}
            }
        }
        let work = meter.work;
        let recorded = frame.clock_mut().family_count(clock::CounterFamily::Cut);
        let _ = frame.finish();
        (emitted, work, recorded, stopped)
    };

    let (cuts_full, work_full, rec_full, stopped_full) = run_with_stop(1_000_000);
    assert!(!stopped_full);
    assert_eq!(work_full, rec_full);
    assert_eq!(cuts_full.len(), rows.len());
    let one_cand_cost = work_full / u64::try_from(rows.len()).unwrap_or(1);

    // Tight stop expires mid-candidate with prompt abort and exact incremental charging.
    let (cuts_tight, work_tight, rec_tight, stopped_tight) = run_with_stop(300);
    assert!(stopped_tight);
    assert_eq!(work_tight, rec_tight);
    assert!(work_tight < 1_000, "got {work_tight}");
    assert!(cuts_tight.is_empty());

    // Non-vacuous stops strictly above one candidate: stopped runs emit non-empty prefixes,
    // and doubling L preserves the exact prefix (including discarding mid-candidate work).
    let stop_l = one_cand_cost
        .saturating_mul(2)
        .saturating_sub(one_cand_cost / 10);
    let (cuts_l, work_l, rec_l, stopped_l) = run_with_stop(stop_l);
    assert!(stopped_l, "expected stop mid-way through second candidate");
    assert_eq!(work_l, rec_l);
    assert!(
        !cuts_l.is_empty() && cuts_l.len() < cuts_full.len(),
        "expected non-empty strict prefix at L={stop_l}, got {} of {}",
        cuts_l.len(),
        cuts_full.len()
    );
    assert_eq!(cuts_l.len(), 1, "in-progress candidate 2 must be discarded");
    assert_eq!(cuts_full.get(..cuts_l.len()), Some(cuts_l.as_slice()));

    let (cuts_2l, work_2l, rec_2l, stopped_2l) = run_with_stop(stop_l.saturating_mul(2));
    assert!(stopped_2l);
    assert_eq!(work_2l, rec_2l);
    assert!(cuts_2l.len() > cuts_l.len());
    assert_eq!(cuts_2l.get(..cuts_l.len()), Some(cuts_l.as_slice()));
    assert_eq!(cuts_full.get(..cuts_2l.len()), Some(cuts_2l.as_slice()));
}

#[test]
fn separate_session_clocked_records_incrementally_and_honors_stop_frame() {
    use milp_core::clock;
    use milp_model::lp_bridge::session;
    use milp_model::policy;

    use crate::separator::{self, CutSeparator as _};

    let mut b = builder::Builder::new();
    let x0 = b.add_integer(0, 10).expect("x0");
    let x1 = b.add_integer(0, 10).expect("x1");
    let x2 = b.add_integer(0, 10).expect("x2");
    for (tag, a, c) in [(0_u32, x0, x1), (1_u32, x0, x2), (2_u32, x1, x2)] {
        b.add_linear_domain(
            vec![(a, 2), (c, 2)],
            domain::Range::AtMost(5),
            constraint::Origin::Model(constraint::Tag::new(tag)),
        )
        .expect("row");
    }
    b.add_level(
        objective::Sense::Maximize,
        [(x0, 1), (x1, 1), (x2, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .expect("obj");
    let prob = b.build().expect("prob");
    let st = structure::Structure::new();
    let lp_pol = policy::LpBridgePolicy::default();
    let mut lp = session::LpSession::from_problem(&prob, lp_pol).expect("lp");
    let mut lp_clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let req = session::LpRequest::from_policy(&lp_pol);
    let outcome = lp.solve(req, None, &mut lp_clk).expect("solve");
    let session::LpOutcome::Optimal { primal, .. } = outcome else {
        panic!("expected Optimal LP, got {outcome:?}");
    };
    let col_sides = exact::read_session_col_bound_sides(&prob, &lp);
    let row_sides = exact::read_session_row_bound_sides(&prob, &lp);
    let env = separate::SeparationEnv::new(
        separate::ModelContext::new(&prob, &st),
        separate::RelaxationState::new(&col_sides, &row_sides, &primal),
        separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
    )
    .with_control(separate::PassControl::new(
        crate::settings::CutSettings::default(),
        100_000,
        None,
    ));
    let mapping = gomory::TableauRowMapping::empty();

    // Direct `separate_session_clocked` run with exact incremental clock accounting.
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let cut_rate = u64::from(clk.weights().rate(clock::CounterFamily::Cut)).max(1);
    let before = clk.family_count(clock::CounterFamily::Cut);
    let mut full_frame = clk.push_stop_frame_sub_ticks(1_000_000_u64.saturating_mul(cut_rate));
    let full_res =
        gomory::separate_session_clocked(&mut lp, &mapping, &env, Some(full_frame.clock_mut()));
    let recorded = full_frame
        .clock_mut()
        .family_count(clock::CounterFamily::Cut)
        .saturating_sub(before);
    let _ = full_frame.finish();
    assert!(!full_res.cuts.is_empty(), "expected fractional LP cuts");
    assert!(full_res.work > 0);
    assert_eq!(recorded, full_res.work);

    // Tight stop frame aborts promptly with exact incremental recording and prefix parity.
    let before_tight = clk.family_count(clock::CounterFamily::Cut);
    let mut tight_frame = clk.push_stop_frame_sub_ticks(cut_rate);
    let tight_res =
        gomory::separate_session_clocked(&mut lp, &mapping, &env, Some(tight_frame.clock_mut()));
    let tight_recorded = tight_frame
        .clock_mut()
        .family_count(clock::CounterFamily::Cut)
        .saturating_sub(before_tight);
    let _ = tight_frame.finish();
    assert_eq!(tight_recorded, tight_res.work);
    assert!(tight_res.work < full_res.work);
    assert_eq!(
        full_res.cuts.get(..tight_res.cuts.len()),
        Some(tight_res.cuts.as_slice())
    );

    // Through `GomorySeparator::separate`: exact single-charged work accounting.
    let sep = separator::GomorySeparator;
    let mut sep_clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let mut budget = separator::CutPassBudget::new(16, 4_096, 100_000_u64.saturating_mul(cut_rate));
    let mut sink = separator::CandidateSink::new(policy::CertifiedMode::Off, prob.validity());
    let mut tab = crate::control::round::TableauInput {
        session: &mut lp,
        mapping: &mapping,
    };
    let mut view = separator::SeparatorView::new(&env, separate::BaseSlices::default())
        .with_tableau(Some(&mut tab));
    let sep_out = sep
        .separate(&mut view, &mut budget, &mut sink, &mut sep_clk)
        .expect("GomorySeparator::separate");
    let sep_recorded = sep_clk.family_count(clock::CounterFamily::Cut);
    assert!(sep_out.emitted_cuts > 0);
    assert_eq!(sep_out.raw_work, sep_recorded);
    assert_eq!(
        sep_out.work_sub_ticks,
        sep_clk
            .weights()
            .charge_for(clock::CounterFamily::Cut, sep_out.raw_work)
    );

    // Mid-run stop frame through `GomorySeparator::separate`: partial work, non-empty prefix.
    let mid_limit = (full_res.work / 2).max(1).saturating_mul(cut_rate);
    let mut mid_clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let mut mid_frame = mid_clk.push_stop_frame_sub_ticks(mid_limit);
    let mut mid_budget =
        separator::CutPassBudget::new(16, 4_096, 100_000_u64.saturating_mul(cut_rate));
    let mut mid_sink = separator::CandidateSink::new(policy::CertifiedMode::Off, prob.validity());
    let mut mid_tab = crate::control::round::TableauInput {
        session: &mut lp,
        mapping: &mapping,
    };
    let mut mid_view = separator::SeparatorView::new(&env, separate::BaseSlices::default())
        .with_tableau(Some(&mut mid_tab));
    let mid_out = sep
        .separate(
            &mut mid_view,
            &mut mid_budget,
            &mut mid_sink,
            mid_frame.clock_mut(),
        )
        .expect("GomorySeparator::separate mid-stop");
    let mid_recorded = mid_frame
        .clock_mut()
        .family_count(clock::CounterFamily::Cut);
    let _ = mid_frame.finish();
    assert_eq!(mid_out.raw_work, mid_recorded);
    assert!(mid_out.raw_work < full_res.work);
    assert!(
        mid_out.emitted_cuts > 0 && mid_out.emitted_cuts <= sep_out.emitted_cuts,
        "expected non-empty prefix through driver, got {} of {}",
        mid_out.emitted_cuts,
        sep_out.emitted_cuts
    );
}

#[test]
fn gomory_reserves_derive_slice_when_budget_frame_is_smaller_than_env_budget() {
    use milp_core::clock;
    use milp_model::lp_bridge::session;
    use milp_model::policy;

    // Four disjoint 11-cycles: every variable sits at 1.25 with an 11-entry B^{-1} row,
    // so inverting all 44 candidates exhausts a tight 600-op frame before derive runs unless
    // inv_budget is clamped to the enclosing BudgetFrame.
    let blocks = 4_usize;
    let cycle = 11_usize;
    let mut b = builder::Builder::new();
    let mut vars = Vec::with_capacity(blocks * cycle);
    for _ in 0..(blocks * cycle) {
        vars.push(b.add_integer(0, 10).expect("xi"));
    }
    let mut tag = 0_u32;
    for blk in 0..blocks {
        let base = blk * cycle;
        for i in 0..cycle {
            let Some(&v0) = vars.get(base + i) else {
                continue;
            };
            let Some(&v1) = vars.get(base + (i + 1) % cycle) else {
                continue;
            };
            b.add_linear_domain(
                vec![(v0, 2), (v1, 2)],
                domain::Range::AtMost(5),
                constraint::Origin::Model(constraint::Tag::new(tag)),
            )
            .expect("row");
            tag = tag.saturating_add(1);
        }
    }
    let obj_terms: Vec<_> = vars.iter().map(|&v| (v, 1)).collect();
    b.add_level(
        objective::Sense::Maximize,
        obj_terms,
        0_i64,
        objective::HoldRule::exact(),
    )
    .expect("obj");
    let prob = b.build().expect("prob");
    let st = structure::Structure::new();
    let lp_pol = policy::LpBridgePolicy::default();
    let mut lp = session::LpSession::from_problem(&prob, lp_pol).expect("lp");
    let mut lp_clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let outcome = lp
        .solve(session::LpRequest::from_policy(&lp_pol), None, &mut lp_clk)
        .expect("solve");
    let session::LpOutcome::Optimal { primal, .. } = outcome else {
        panic!("expected Optimal LP, got {outcome:?}");
    };
    let col_sides = exact::read_session_col_bound_sides(&prob, &lp);
    let row_sides = exact::read_session_row_bound_sides(&prob, &lp);
    // Deliberately larger than the enclosing BudgetFrame so clamping must kick in.
    let env_budget = 100_000_u64;
    let env = separate::SeparationEnv::new(
        separate::ModelContext::new(&prob, &st),
        separate::RelaxationState::new(&col_sides, &row_sides, &primal),
        separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
    )
    .with_control(separate::PassControl::new(
        crate::settings::CutSettings::default(),
        env_budget,
        None,
    ));
    let mapping = gomory::TableauRowMapping::empty();

    let mut full_clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let full_res = gomory::separate_session_clocked(&mut lp, &mapping, &env, Some(&mut full_clk));
    assert!(full_res.cuts.len() >= 4, "expected many cuts on fixture");

    // Tight BudgetFrame strictly smaller than env_budget and smaller than full_res.work.
    // Without clamping header_budget/inv_budget, inverse_row consumes all 600 ops and emits 0.
    let cut_rate = u64::from(full_clk.weights().rate(clock::CounterFamily::Cut)).max(1);
    let frame_ops = 600_u64;
    assert!(frame_ops < env_budget && frame_ops < full_res.work);
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let mut frame = clk.push_frame_sub_ticks(frame_ops.saturating_mul(cut_rate));
    let bounded_res =
        gomory::separate_session_clocked(&mut lp, &mapping, &env, Some(frame.clock_mut()));
    let _ = frame.finish();
    assert!(
        !bounded_res.cuts.is_empty(),
        "expected Gomory to emit cuts under tight BudgetFrame ({frame_ops} ops < {env_budget}); \
         got 0 cuts with work={}",
        bounded_res.work
    );
    assert_eq!(
        full_res.cuts.get(..bounded_res.cuts.len()),
        Some(bounded_res.cuts.as_slice())
    );
    assert!(bounded_res.work < full_res.work);
}

// How a sweep cap limits one session pass, all in raw cut operations.
#[derive(Clone, Copy, Debug)]
enum CapKind {
    // Stop frame derived from an outer limit, invisible to planning.
    Stop,
    // Enclosing budget frame that sizes the scan and inversion slices.
    Frame,
    // The pass's own budget, with no clock attached.
    Pass,
}

// Two disjoint odd cycles over general integers whose rows leave every variable fractional,
// plus every feasible integer point.
fn odd_cycles_with_points() -> (problem::Problem, Vec<Vec<i64>>) {
    let prob = milp_testkit::test_model! {
        vars: {
            x0: int(0, 3), x1: int(0, 3), x2: int(0, 3),
            y0: int(0, 3), y1: int(0, 3), y2: int(0, 3),
        },
        rows: [
            [(x0, 2), (x1, 2)] <= 5,
            [(x1, 2), (x2, 2)] <= 5,
            [(x0, 2), (x2, 2)] <= 5,
            [(y0, 2), (y1, 2)] <= 3,
            [(y1, 2), (y2, 2)] <= 3,
            [(y0, 2), (y2, 2)] <= 3,
        ],
        obj: max [(x0, 1), (x1, 1), (x2, 1), (y0, 1), (y1, 1), (y2, 1)],
    };
    let points = (0..4_i64.pow(6))
        .map(|code| (0..6_u32).map(|i| code / 4_i64.pow(i) % 4).collect())
        .filter(|p: &Vec<i64>| {
            p.chunks(3).zip([5, 3]).all(|(cycle, cap)| {
                let sum: i64 = cycle.iter().sum();
                cycle.iter().all(|skipped| 2 * (sum - skipped) <= cap)
            })
        })
        .collect();
    (prob, points)
}

#[test]
fn budget_sweep_keeps_every_cut_valid_and_every_slice_within_its_cap() {
    let (prob, points) = odd_cycles_with_points();
    assert!(!points.is_empty());
    let st = structure::Structure::new();
    let lp_pol = policy::LpBridgePolicy::default();
    let mut lp = session::LpSession::from_problem(&prob, lp_pol).expect("lp");
    let mut lp_clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let session::LpOutcome::Optimal { primal, .. } = lp
        .solve(session::LpRequest::from_policy(&lp_pol), None, &mut lp_clk)
        .expect("solve")
    else {
        panic!("the relaxation is feasible and bounded");
    };
    let col_sides = exact::read_session_col_bound_sides(&prob, &lp);
    let row_sides = exact::read_session_row_bound_sides(&prob, &lp);
    let relaxation = separate::RelaxationState::new(&col_sides, &row_sides, &primal);
    let mapping = gomory::TableauRowMapping::empty();

    let mut pass = |kind: CapKind, cap: u64| {
        let pass_budget = match kind {
            CapKind::Pass => cap,
            CapKind::Stop | CapKind::Frame => 100_000,
        };
        let env = odd_cycle_env(&prob, &st, relaxation, settings::GomoryScope::Level).with_control(
            separate::PassControl::new(settings::CutSettings::default(), pass_budget, None),
        );
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let rate = u64::from(clk.weights().rate(clock::CounterFamily::Cut)).max(1);
        let limit = cap.saturating_mul(rate);
        let mut frame = match kind {
            CapKind::Stop => clk.push_stop_frame_sub_ticks(limit),
            CapKind::Frame => clk.push_frame_sub_ticks(limit),
            CapKind::Pass => clk.push_stop_frame_sub_ticks(u64::MAX),
        };
        let res =
            gomory::separate_session_clocked(&mut lp, &mapping, &env, Some(frame.clock_mut()));
        assert_eq!(
            frame.clock_mut().family_count(clock::CounterFamily::Cut),
            res.work,
            "{kind:?} at {cap} hides work from the clock"
        );
        res
    };

    let full = pass(CapKind::Stop, u64::MAX / 4);
    assert!(full.cuts.len() >= 4, "{}", full.cuts.len());
    // Work by which each cut was finished. A spent pass budget returns right after the
    // candidate in hand, so these stamps come from outside the stop-frame runs they judge. A
    // frame expires once work reaches its cap, hence the extra op.
    let mut finished = vec![0_u64; full.cuts.len()];
    for cap in 1..=full.work {
        let res = pass(CapKind::Pass, cap);
        if let Some(stamp) = res
            .cuts
            .len()
            .checked_sub(1)
            .and_then(|i| finished.get_mut(i))
        {
            *stamp = (*stamp).max(res.work + 1);
        }
    }
    assert!(
        finished.is_sorted_by(|a, b| 0 < *a && a < b),
        "{finished:?}"
    );

    // Longest uninterruptible charge: one `B^{-1}` row over the six rows, at two ops an entry.
    let step = 2 * u64::try_from(row_sides.len()).expect("rows");
    let per_cut = full.work / u64::try_from(full.cuts.len()).expect("cuts");
    let verify = |cap: u64, slack: u64, res: &separate::SeparationResult| {
        assert!(
            res.work <= cap.saturating_add(slack),
            "{} past {cap}",
            res.work
        );
        assert!(full.cuts.starts_with(&res.cuts), "cap {cap}");
        for cut in &res.cuts {
            for point in &points {
                let activity = cut
                    .terms()
                    .iter()
                    .map(|&(col, coeff)| {
                        let value = point.get(col.slot()).copied().expect("coordinate");
                        number::Rational::from(coeff) * number::Rational::from(value)
                    })
                    .fold(number::Rational::zero(), |sum, term| sum + term);
                assert!(
                    activity <= number::Rational::from(cut.upper()),
                    "cap {cap}: {cut:?} cuts off {point:?}"
                );
            }
        }
    };

    let compared = milp_testkit::sweep_budget_contract(
        &milp_testkit::BUDGET_SWEEP,
        |cap| pass(CapKind::Stop, cap),
        |cap, res| verify(cap, step, res),
        |res| finished.iter().copied().zip(res.cuts.clone()).collect(),
    );
    assert!(compared > full.cuts.len(), "{compared}");
    // Budget frames and pass budgets size the slices, so only soundness carries across caps. A
    // spent pass budget still finishes the candidate in hand.
    for (kind, slack) in [(CapKind::Frame, step), (CapKind::Pass, step + per_cut)] {
        let compared = milp_testkit::sweep_budget_contract(
            &milp_testkit::BUDGET_SWEEP,
            |cap| pass(kind, cap),
            |cap, res| verify(cap, slack, res),
            |_| Vec::<(u64, ())>::new(),
        );
        assert_eq!(compared, 0);
    }
}

#[test]
fn level_pass_leaves_out_a_local_cut_without_losing_the_row_it_binds() {
    let prob = milp_testkit::test_model! {
        vars: { v: int(0, 10), w: int(0, 10) },
        rows: [[(v, 2), (w, 1)] <= 5],
        obj: max [(v, 1), (w, 10)],
    };
    let cols: Vec<_> = prob.columns().iter().map(|(id, _)| id).collect();
    let [v, w]: [_; 2] = cols.try_into().expect("two columns");
    let lp_pol = policy::LpBridgePolicy::default();
    let req = session::LpRequest::from_policy(&lp_pol);
    let mut lp = session::LpSession::from_problem(&prob, lp_pol).expect("lp");
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    lp.solve(req, None, &mut clk).expect("solve");

    // A node-local `w <= 0` pushes the optimum to `v = 2.5`, so the tableau row of `v` uses it.
    let ids = lp
        .append_integer_rows(&[(&[(w, 1)], domain::Range::AtMost(0))])
        .expect("append");
    let row_id = ids.into_iter().flatten().next().expect("accepted row");
    let session::LpOutcome::Optimal { primal, .. } = lp.solve(req, None, &mut clk).expect("solve")
    else {
        panic!("the restricted relaxation is feasible and bounded");
    };
    assert_eq!(primal, [2.5, 0.0]);
    let local = validity::Validity::below(node::NodeId::new(0, 7));
    let proof =
        cut_proof::CutProof::uncertified(validity::ValidityGuard::from_authorized(local, false));
    let cut_obj = cut::Cut::new(cut::SeparatorSlot::Mir, vec![(w, 1)], 0, proof).expect("cut");
    let row_ref = row_origin::RowRef::Pool(row_origin::PoolRef::new(0));
    let snapshot =
        separate::ActiveCutSnapshot::new(row_ref, Some(&cut_obj), Some(cut_obj.proof()), local);
    let mapping = gomory::TableauRowMapping::new(vec![(row_id, snapshot)]);

    let st = structure::Structure::new();
    let col_sides = exact::read_session_col_bound_sides(&prob, &lp);
    let row_sides = exact::read_session_row_bound_sides(&prob, &lp);
    let relaxation = separate::RelaxationState::new(&col_sides, &row_sides, &primal);
    let env = odd_cycle_env(&prob, &st, relaxation, settings::GomoryScope::Level);
    let res = gomory::separate_session_clocked(&mut lp, &mapping, &env, None);

    // The model row alone still gives `v <= 2`, which holds outside the node as well.
    let [found] = res.cuts.as_slice() else {
        panic!("expected one cut, got {:?}", res.cuts);
    };
    assert_eq!((found.terms(), found.upper()), ([(v, 1)].as_slice(), 2));
}

#[test]
fn admits_cut_row_gates_tree_lineage_to_rank_one_and_lazy_only() {
    let prob = milp_testkit::test_model! {
        vars: { v: int(0, 10), w: int(0, 10) },
        rows: [[(v, 2), (w, 1)] <= 5],
        obj: max [(v, 1), (w, 10)],
    };
    let st = structure::Structure::new();
    let col_sides = exact::read_col_bound_sides(&prob);
    let row_sides = exact::read_row_bound_sides(&prob);
    let relaxation = separate::RelaxationState::new(&col_sides, &row_sides, &[0.0, 0.0]);
    let global = validity::ValidityGuard::global();
    let rank1 = cut_proof::CutProof::combined(
        global,
        cut_proof::CombinedProof {
            rows: vec![(
                cut_proof::RowPremise::problem(constraint::Id::new(0), domain::Side::Upper, 1, 5),
                1,
            )],
            columns: Vec::new(),
            divisor: 1,
            round: cut_proof::RoundMode::Exact,
        },
    );
    let rank2 = cut_proof::CutProof::combined(
        global,
        cut_proof::CombinedProof {
            rows: vec![(
                cut_proof::RowPremise::cut(
                    row_origin::RowRef::Pool(row_origin::PoolRef::new(0)),
                    0,
                ),
                1,
            )],
            columns: Vec::new(),
            divisor: 1,
            round: cut_proof::RoundMode::Exact,
        },
    );
    let lazy = cut_proof::CutProof::lazy(global);
    let uncert = cut_proof::CutProof::uncertified(global);

    let root_env = odd_cycle_env(&prob, &st, relaxation, settings::GomoryScope::Node);
    for p in [Some(&rank1), Some(&rank2), Some(&lazy), Some(&uncert), None] {
        assert!(gomory::admits_cut_row(&root_env, prob.validity(), p));
    }

    let root_id = node::NodeId::new(0, 1);
    let lineage = node::Lineage::root(root_id);
    let tree_env = separate::SeparationEnv::new(
        separate::ModelContext::new(&prob, &st),
        relaxation,
        separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0))
            .with_lineage(Some(&lineage)),
    )
    .with_control(separate::PassControl::new(
        settings::CutSettings::default(),
        10_000,
        None,
    ));
    assert!(gomory::admits_cut_row(
        &tree_env,
        prob.validity(),
        Some(&rank1)
    ));
    assert!(gomory::admits_cut_row(
        &tree_env,
        prob.validity(),
        Some(&lazy)
    ));
    assert!(!gomory::admits_cut_row(
        &tree_env,
        prob.validity(),
        Some(&rank2)
    ));
    assert!(!gomory::admits_cut_row(
        &tree_env,
        prob.validity(),
        Some(&uncert)
    ));
    assert!(!gomory::admits_cut_row(&tree_env, prob.validity(), None));
}

#[test]
fn tree_pass_omits_binding_rank_two_cut_without_citing_it() {
    let prob = milp_testkit::test_model! {
        vars: { v: int(0, 10), w: int(0, 10) },
        rows: [[(v, 2), (w, 1)] <= 5],
        obj: max [(v, 1), (w, 10)],
    };
    let cols: Vec<_> = prob.columns().iter().map(|(id, _)| id).collect();
    let [v, w]: [_; 2] = cols.try_into().expect("two columns");
    let lp_pol = policy::LpBridgePolicy::default();
    let req = session::LpRequest::from_policy(&lp_pol);
    let mut lp = session::LpSession::from_problem(&prob, lp_pol).expect("lp");
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    lp.solve(req, None, &mut clk).expect("solve");

    let ids = lp
        .append_integer_rows(&[(&[(w, 1)], domain::Range::AtMost(0))])
        .expect("append");
    let row_id = ids.into_iter().flatten().next().expect("accepted row");
    let session::LpOutcome::Optimal { primal, .. } = lp.solve(req, None, &mut clk).expect("solve")
    else {
        panic!("expected optimal relaxation");
    };
    assert_eq!(primal, [2.5, 0.0]);
    let global = validity::ValidityGuard::global();
    let rank2_ref = row_origin::RowRef::Pool(row_origin::PoolRef::new(9));
    let rank2_proof = cut_proof::CutProof::combined(
        global,
        cut_proof::CombinedProof {
            rows: vec![(cut_proof::RowPremise::cut(rank2_ref, 0), 1)],
            columns: Vec::new(),
            divisor: 1,
            round: cut_proof::RoundMode::Exact,
        },
    );
    let cut_obj =
        cut::Cut::new(cut::SeparatorSlot::Mir, vec![(w, 1)], 0, rank2_proof).expect("cut");
    let row_ref = row_origin::RowRef::Pool(row_origin::PoolRef::new(0));
    let snapshot = separate::ActiveCutSnapshot::new(
        row_ref,
        Some(&cut_obj),
        Some(cut_obj.proof()),
        prob.validity(),
    );
    let mapping = gomory::TableauRowMapping::new(vec![(row_id, snapshot)]);

    let st = structure::Structure::new();
    let col_sides = exact::read_session_col_bound_sides(&prob, &lp);
    let row_sides = exact::read_session_row_bound_sides(&prob, &lp);
    let relaxation = separate::RelaxationState::new(&col_sides, &row_sides, &primal);
    let lineage = node::Lineage::root(node::NodeId::new(0, 1));
    let env = separate::SeparationEnv::new(
        separate::ModelContext::new(&prob, &st),
        relaxation,
        separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0))
            .with_lineage(Some(&lineage)),
    )
    .with_control(separate::PassControl::new(
        settings::CutSettings::default(),
        10_000,
        None,
    ));
    let res = gomory::separate_session_clocked(&mut lp, &mapping, &env, None);
    let [found] = res.cuts.as_slice() else {
        panic!("expected one cut, got {:?}", res.cuts);
    };
    assert_eq!((found.terms(), found.upper()), ([(v, 1)].as_slice(), 2));
    assert!(found.proof().is_rank_one());
}
