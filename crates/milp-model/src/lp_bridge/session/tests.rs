//! Core unit tests for incremental [`session::LpSession`] operations.

use milp_core::clock;
use milp_core::domain;
use milp_core::problem::{builder, column, constraint, objective};
use milp_core::row_origin;
use milp_exact::number;

use crate::kernel::model;
use crate::lp_bridge::{basis, session};
use crate::policy;

mod bound;
mod cutoff;
mod execution;
mod steering;

#[test]
fn incremental_session_tightens_appends_cut_and_undoes_domain_cleanly() {
    let mut mb = builder::Builder::new();
    let x0 = mb
        .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
        .unwrap();
    let x1 = mb
        .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
        .unwrap();
    mb.add_linear_domain(
        vec![(x0, 1), (x1, 1)],
        domain::Range::AtLeast(2),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 1), (x1, 3)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();

    let lp_pol = policy::LpBridgePolicy::default();
    let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let req = session::LpRequest::from_policy(&lp_pol);

    let base = lp.solve(req, None, &mut clk).unwrap();
    match base {
        session::LpOutcome::Optimal { safe_bound, .. } => {
            // min x0 + 3 x1 s.t. x0 + x1 >= 2 -> x0=2, x1=0, obj=2.
            assert_eq!(safe_bound.unwrap().value().floor(), Some(2));
        }
        other => panic!("expected base Optimal, got {other:?}"),
    }

    let mark = lp.mark();
    let _ = lp.tighten_column(x0, domain::Side::Upper, 1).unwrap();
    let q = |n: i64, d: i64| {
        num_rational::BigRational::new(num_bigint::BigInt::from(n), num_bigint::BigInt::from(d))
    };
    // Cut: 1/2 x0 + 1/2 x1 >= 3/2  ==>  x0 + x1 >= 3
    let _ = lp
        .append_scaled_cut(&[(x0, q(1, 2)), (x1, q(1, 2))], Some(&q(3, 2)), None)
        .unwrap();
    assert_eq!(lp.dynamic_cut_count(), 1);

    let cut_out = lp.solve(req, None, &mut clk).unwrap();
    match cut_out {
        session::LpOutcome::Optimal { safe_bound, .. } => {
            // With x0 <= 1 and x0 + x1 >= 3 -> x0=1, x1=2 -> obj = 1 + 6 = 7!
            assert_eq!(safe_bound.unwrap().value().floor(), Some(7));
        }
        other => panic!("expected tighten+cut Optimal, got {other:?}"),
    }

    lp.undo(mark).unwrap();
    let restored = lp.solve(req, None, &mut clk).unwrap();
    match restored {
        session::LpOutcome::Optimal { safe_bound, .. } => {
            // Cut remains in rowset (x0 + x1 >= 3), while x0 <= 1 is undone -> x0=3, x1=0, obj=3.
            assert_eq!(safe_bound.unwrap().value().floor(), Some(3));
        }
        other => panic!("expected restored Optimal, got {other:?}"),
    }
}

/// Re-seating along every polish pass keeps the active objective level, and a warm pass
/// restarts from the optimal basis it was handed.
#[test]
fn reseat_keeps_the_active_level_and_warm_basis_across_the_polish_ladder() {
    let mut mb = builder::Builder::new();
    let cont = || column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap();
    let x0 = mb.add_column(cont()).unwrap();
    let x1 = mb.add_column(cont()).unwrap();
    mb.add_linear_domain(
        vec![(x0, 1), (x1, 2)],
        domain::Range::AtLeast(6),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    for terms in [vec![(x0, 1), (x1, 3)], vec![(x0, 2), (x1, 1)]] {
        mb.add_level(
            objective::Sense::Minimize,
            terms,
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
    }
    let prob = mb.build().unwrap();
    let lp_pol = policy::LpBridgePolicy::default();
    let req =
        session::LpRequest::from_policy(&lp_pol).with_bound_mode(policy::BoundEvalMode::Direct);
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let bound_of = |out: session::LpOutcome| match out {
        session::LpOutcome::Optimal { safe_bound, .. } => safe_bound.map(|b| b.value()),
        other => panic!("expected Optimal, got {other:?}"),
    };

    let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
    lp.activate_objective(1).unwrap();
    // Level 1: min 2 x0 + x1 s.t. x0 + 2 x1 >= 6 -> x1 = 3 (level 0 would give 6).
    let expected = bound_of(lp.solve(req, None, &mut clk).unwrap());
    assert_eq!(expected.and_then(|b| b.floor()), Some(3));
    for pass in milp_simplex::policy::Polish::LADDER {
        assert!(lp.reseat(pass, None).unwrap());
        let pivots = lp.counters().pivots;
        assert_eq!(bound_of(lp.solve(req, None, &mut clk).unwrap()), expected);
        if pass.start() == milp_simplex::policy::PolishStart::Warm {
            assert_eq!(lp.counters().pivots, pivots, "{pass:?}");
        }
    }
}

#[test]
fn deactivate_dynamic_cuts_since_unwinds_branch_local_rows_and_compacts() {
    let mut mb = builder::Builder::new();
    let x0 = mb
        .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
        .unwrap();
    let x1 = mb
        .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
        .unwrap();
    mb.add_linear_domain(
        vec![(x0, 1), (x1, 1)],
        domain::Range::AtLeast(2),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 1), (x1, 4)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();

    let lp_pol = policy::LpBridgePolicy::default();
    let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let req = session::LpRequest::from_policy(&lp_pol);

    // Repeat dynamic append + unwind past compaction threshold (`max(rows/4, 16) = 16`)
    // to ensure both deactivation and compaction restore baseline bound = 2 cleanly.
    for _ in 0..20 {
        let box_mark = lp.mark();
        let dyn_mark = lp.dynamic_cut_mark();
        let _ = lp
            .append_integer_row(&[(x0, 1), (x1, 1)], domain::Range::AtLeast(4))
            .unwrap();
        assert_eq!(lp.dynamic_cut_count(), 1);
        let cut_res = lp.solve(req, None, &mut clk).unwrap();
        match cut_res {
            session::LpOutcome::Optimal { safe_bound, .. } => {
                assert_eq!(safe_bound.unwrap().value().floor(), Some(4));
            }
            other => panic!("expected cut Optimal, got {other:?}"),
        }

        lp.undo(box_mark).unwrap();
        let outcome = lp.deactivate_dynamic_cuts_since(dyn_mark).unwrap();
        assert_eq!(outcome.is_compacted(), dyn_mark == 15);
        assert_eq!(lp.dynamic_cut_count(), 0);

        let restored = lp.solve(req, None, &mut clk).unwrap();
        match restored {
            session::LpOutcome::Optimal { safe_bound, .. } => {
                assert_eq!(safe_bound.unwrap().value().floor(), Some(2));
            }
            other => panic!("expected restored Optimal, got {other:?}"),
        }
    }
}

#[test]
fn load_basis_or_adapt_transfers_across_divergent_cut_sets() {
    let mut mb = builder::Builder::new();
    let x0 = mb
        .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
        .unwrap();
    let x1 = mb
        .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
        .unwrap();
    mb.add_linear_domain(
        vec![(x0, 1), (x1, 1)],
        domain::Range::AtLeast(2),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 1), (x1, 3)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();

    let lp_pol = policy::LpBridgePolicy::default();
    let mut lp1 = session::LpSession::from_problem(&prob, lp_pol).unwrap();
    let mut lp2 = session::LpSession::from_problem(&prob, lp_pol).unwrap();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let req = session::LpRequest::from_policy(&lp_pol);

    let _ = lp1
        .append_global_integer_row(&[(x0, 1), (x1, 1)], domain::Range::AtLeast(3))
        .unwrap();
    assert!(matches!(
        lp1.solve(req, None, &mut clk).unwrap(),
        session::LpOutcome::Optimal { .. }
    ));
    let cut_basis = lp1.capture_basis(basis::CaptureWeights::Include);

    // Restoring cut-carrying basis onto base model without cuts (fewer rows) adapts cleanly.
    assert!(lp2.load_basis(&cut_basis).is_err());
    lp2.load_basis_or_adapt(&cut_basis).unwrap();
    assert!(matches!(
        lp2.solve(req, None, &mut clk).unwrap(),
        session::LpOutcome::Optimal { .. }
    ));
    let base_basis = lp2.capture_basis(basis::CaptureWeights::Include);

    // Restoring base basis onto cut-augmented session adapts cleanly as well.
    lp1.load_basis_or_adapt(&base_basis).unwrap();
    assert!(matches!(
        lp1.solve(req, None, &mut clk).unwrap(),
        session::LpOutcome::Optimal { .. }
    ));
}

#[test]
fn compaction_preserves_surviving_active_cuts_and_warm_basis() {
    let mut mb = builder::Builder::new();
    let x0 = mb
        .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
        .unwrap();
    let x1 = mb
        .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
        .unwrap();
    let x2 = mb
        .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
        .unwrap();
    mb.add_linear_domain(
        vec![(x0, 1), (x1, 1), (x2, 1)],
        domain::Range::AtLeast(3),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 1), (x1, 3), (x2, 5)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();

    let lp_pol = policy::LpBridgePolicy::default();
    let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let req = session::LpRequest::from_policy(&lp_pol);

    // Append a surviving global cut (`x1 + x2 >= 2`) so optimal basis must keep x0=1, x1=2, x2=0.
    let _ = lp
        .append_global_integer_row(&[(x1, 1), (x2, 1)], domain::Range::AtLeast(2))
        .unwrap();
    match lp.solve(req, None, &mut clk).unwrap() {
        session::LpOutcome::Optimal { safe_bound, .. } => {
            // min x0 + 3 x1 + 5 x2 s.t. x0+x1+x2 >= 3, x1+x2 >= 2 -> x0=1, x1=2 -> obj=7.
            assert_eq!(safe_bound.unwrap().value().floor(), Some(7));
        }
        other => panic!("expected global-cut Optimal, got {other:?}"),
    }

    // Accumulate 16 inactive node-local cuts so compaction triggers right on the last iteration.
    for round in 1..=16 {
        let dyn_mark = lp.dynamic_cut_mark();
        let _ = lp
            .append_integer_row(&[(x0, 1), (x1, 1)], domain::Range::AtLeast(1))
            .unwrap();
        let expected = if round < 16 {
            session::DeactivateOutcome::InPlace
        } else {
            session::DeactivateOutcome::Compacted { surviving: 1 }
        };
        assert_eq!(
            lp.deactivate_dynamic_cuts_since(dyn_mark).unwrap(),
            expected
        );
    }
    assert_eq!(lp.dynamic_cut_count(), 1);
    assert_eq!(lp.dynamic_cut_mark(), 1);

    // Resolving immediately after compaction must preserve the global cut and take 0 pivots
    // via the warm basis, and the surviving global cut remains visible in the tableau.
    let pivots_before = lp.counters().pivots;
    match lp.solve(req, None, &mut clk).unwrap() {
        session::LpOutcome::Optimal { safe_bound, .. } => {
            assert_eq!(safe_bound.unwrap().value().floor(), Some(7));
        }
        other => panic!("expected compacted Optimal, got {other:?}"),
    }
    assert_eq!(lp.counters().pivots, pivots_before);

    let tab = lp.tableau(&prob).expect("tableau");
    assert_eq!(tab.dynamic_row_statuses().len(), 1);
}

#[test]
fn loaded_basis_elides_redundant_loads_across_undo_resume_and_records_farkas_ray() {
    let mut mb = builder::Builder::new();
    let x0 = mb
        .add_column(column::Column::bounded(0, 1, column::Integrality::Integer).unwrap())
        .unwrap();
    let x1 = mb
        .add_column(column::Column::bounded(0, 1, column::Integrality::Integer).unwrap())
        .unwrap();
    mb.add_linear_domain(
        vec![(x0, 2), (x1, 2)],
        domain::Range::AtLeast(3),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 1), (x1, 2)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();

    let lp_pol = policy::LpBridgePolicy::default();
    let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let req = session::LpRequest::from_policy(&lp_pol);

    assert!(matches!(
        lp.solve(req, None, &mut clk).unwrap(),
        session::LpOutcome::Optimal { .. }
    ));
    let captured = lp.capture_basis(basis::CaptureWeights::Include);
    let mark = lp.mark();
    let dyn_mark = lp.dynamic_cut_mark();
    let hold = lp.hold();

    // Short-circuits immediately when `loaded_basis` matches via `Arc::ptr_eq`, and survives
    // `undo`, no-op `deactivate_dynamic_cuts_since`, and `resume`.
    let factors_before = lp.counters().touched.linear.factor;
    lp.load_basis_or_adapt(&captured).unwrap();
    lp.undo(mark).unwrap();
    let noop = lp.deactivate_dynamic_cuts_since(dyn_mark).unwrap();
    assert_eq!(noop, session::DeactivateOutcome::InPlace);
    lp.load_basis_or_adapt(&captured).unwrap();
    assert_eq!(lp.counters().touched.linear.factor, factors_before);

    // Proving infeasibility populates `last_farkas_ray`; `resume` clears it and restores `loaded_basis`.
    let _ = lp.tighten_column(x0, domain::Side::Upper, 0).unwrap();
    let out = lp.solve(req, None, &mut clk).unwrap();
    assert!(matches!(
        out,
        session::LpOutcome::Infeasible { verified: true, .. }
    ));
    assert!(lp.last_farkas_ray().is_some());

    lp.undo(mark).unwrap();
    assert!(lp.last_farkas_ray().is_none());
    lp.resume(&hold).unwrap();
    let factors_after_resume = lp.counters().touched.linear.factor;
    lp.load_basis_or_adapt(&captured).unwrap();
    assert_eq!(lp.counters().touched.linear.factor, factors_after_resume);
}

#[test]
fn exact_dual_polish_recovers_exact_bound_from_non_dyadic_dual_basis() {
    let mut mb = builder::Builder::new();
    let x0 = mb
        .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
        .unwrap();
    let x1 = mb
        .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
        .unwrap();
    mb.add_linear_domain(
        vec![(x0, 4), (x1, 3)],
        domain::Range::AtMost(7),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_linear_domain(
        vec![(x0, 3), (x1, 4)],
        domain::Range::AtMost(7),
        constraint::Origin::Model(constraint::Tag::new(1)),
    )
    .unwrap();
    let obj_id = mb.objective(vec![(x0, -150), (x1, -159)]).unwrap();
    mb.level(objective::Level::new(
        obj_id,
        0_i128,
        None,
        objective::HoldRule::exact(),
        None,
        objective::Position::Last,
    ))
    .unwrap();
    let prob = mb.build().unwrap();
    let km = model::Model::from_problem(&prob).unwrap();

    let lp_pol = policy::LpBridgePolicy::default();
    let mut lp = session::LpSession::from_kernel_model(&km, lp_pol).unwrap();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let req = session::LpRequest::from_policy(&lp_pol);

    match lp.solve(req, None, &mut clk).unwrap() {
        session::LpOutcome::Optimal { safe_bound, .. } => {
            let sb_rat = number::Rational::from_value(safe_bound.unwrap().value());
            assert!(sb_rat <= number::Rational::from(-309_i128));
        }
        other => panic!("expected Optimal LP, got {other:?}"),
    }

    let polished = lp
        .exact_dual_polish(&km, lp.policy().node_work_cap, &mut clk, None)
        .unwrap();
    assert_eq!(polished, number::Rational::from(-309_i128));
}

#[test]
fn refactor_trigger_respects_policy_across_row_counts() {
    let build_lp = |rows: usize, refactor: policy::RefactorMode| {
        let mut mb = builder::Builder::new();
        let x0 = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        for r in 0..rows {
            mb.add_linear_domain(
                vec![(x0, 1)],
                domain::Range::AtLeast(1),
                constraint::Origin::Model(constraint::Tag::new(u32::try_from(r).unwrap())),
            )
            .unwrap();
        }
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let lp_pol = policy::LpBridgePolicy {
            refactor,
            ..policy::LpBridgePolicy::default()
        };
        session::LpSession::from_problem(&prob, lp_pol).unwrap()
    };

    for rows in [100, 4_000, 4_001] {
        let amort = build_lp(rows, policy::RefactorMode::Amortised);
        assert_eq!(
            amort.simplex.policy().refactor.trigger,
            milp_simplex::policy::RefactorTrigger::Amortised
        );
        let fixed = build_lp(rows, policy::RefactorMode::UpdateLimit);
        assert_eq!(
            fixed.simplex.policy().refactor.trigger,
            milp_simplex::policy::RefactorTrigger::UpdateLimit
        );
    }
}

#[test]
fn fast_paths_skip_primal_capture_and_read_dynamic_row_statuses() {
    let mut mb = builder::Builder::new();
    let x0 = mb
        .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
        .unwrap();
    let x1 = mb
        .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
        .unwrap();
    mb.add_linear_domain(
        vec![(x0, 1), (x1, 1)],
        domain::Range::AtLeast(2),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 1), (x1, 3)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();

    let lp_pol = policy::LpBridgePolicy::default();
    let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let cut_id = lp
        .append_integer_row(&[(x0, 1), (x1, 1)], domain::Range::AtLeast(3))
        .unwrap();

    let req = session::LpRequest::from_policy(&lp_pol).with_capture_primal(policy::Switch::Off);
    match lp.solve(req, None, &mut clk).unwrap() {
        session::LpOutcome::Optimal { primal, .. } => {
            assert!(primal.is_empty());
        }
        other => panic!("expected Optimal, got {other:?}"),
    }

    let dyn_statuses = lp.dynamic_row_statuses();
    let tab_statuses = lp
        .tableau(&prob)
        .expect("tableau")
        .dynamic_row_statuses()
        .to_vec();
    assert_eq!(dyn_statuses.len(), 1);
    assert_eq!(dyn_statuses.first().map(|&(id, _)| id), Some(cut_id));
    assert_eq!(dyn_statuses, tab_statuses);
}

#[test]
fn append_integer_rows_batches_cuts_and_filters_rejected_rows() {
    let mut mb = builder::Builder::new();
    let x0 = mb
        .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
        .unwrap();
    let x1 = mb
        .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
        .unwrap();
    mb.add_linear_domain(
        vec![(x0, 1), (x1, 1)],
        domain::Range::AtLeast(2),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 1), (x1, 3)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();

    let lp_pol = policy::LpBridgePolicy::default();
    let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let req = session::LpRequest::from_policy(&lp_pol);

    assert!(matches!(
        lp.solve(req, None, &mut clk).unwrap(),
        session::LpOutcome::Optimal { .. }
    ));
    assert!(lp.append_integer_rows(&[]).unwrap().is_empty());

    let cut_refactors_before = lp.counters().rebuilds.routine.cut;
    let ids = lp
        .append_integer_rows(&[
            (&[(x0, 1), (x1, 1)], domain::Range::AtLeast(4)),
            (&[(x0, 1), (x1, 1)], domain::Range::AtLeast(25)),
            (&[(x0, 1), (x1, 2)], domain::Range::AtLeast(6)),
        ])
        .unwrap();
    assert_eq!(ids.len(), 3);
    assert!(ids.first().copied().flatten().is_some());
    assert!(ids.get(1).copied().flatten().is_none());
    assert!(ids.get(2).copied().flatten().is_some());
    assert_eq!(lp.dynamic_cut_count(), 2);

    match lp.solve(req, None, &mut clk).unwrap() {
        session::LpOutcome::Optimal { safe_bound, .. } => {
            assert_eq!(safe_bound.unwrap().value().floor(), Some(6));
        }
        other => panic!("expected batch-cut Optimal, got {other:?}"),
    }
    assert_eq!(lp.counters().rebuilds.routine.cut, cut_refactors_before + 1);

    let unknown_col = column::Id::new(99);
    assert!(matches!(
        lp.append_integer_rows(&[(&[(unknown_col, 1)], domain::Range::AtLeast(1))]),
        Err(session::SessionError::UnknownColumn { slot: 99 })
    ));
    assert_eq!(lp.dynamic_cut_count(), 2);
}

#[test]
fn deactivate_dynamic_cuts_removes_interior_rows_and_tracks_refs() {
    let mut mb = builder::Builder::new();
    let x0 = mb
        .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
        .unwrap();
    let x1 = mb
        .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
        .unwrap();
    mb.add_linear_domain(
        vec![(x0, 1), (x1, 1)],
        domain::Range::AtLeast(2),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 1), (x1, 3)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();

    let lp_pol = policy::LpBridgePolicy::default();
    let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let req = session::LpRequest::from_policy(&lp_pol);

    let ids = lp
        .append_integer_rows(&[
            (&[(x0, 1), (x1, 1)], domain::Range::AtLeast(3)),
            (&[(x0, 1), (x1, 1)], domain::Range::AtLeast(5)),
            (&[(x0, 1)], domain::Range::AtLeast(4)),
        ])
        .unwrap();
    let id0 = ids.first().copied().flatten().unwrap();
    let id1 = ids.get(1).copied().flatten().unwrap();
    let id2 = ids.get(2).copied().flatten().unwrap();

    let r0 = row_origin::RowRef::Pool(row_origin::PoolRef::new(0));
    let r1 = row_origin::RowRef::Pool(row_origin::PoolRef::new(1));
    let r2 = row_origin::RowRef::Pool(row_origin::PoolRef::new(2));
    lp.set_dynamic_cut_ref(id0, row_origin::StampedPoolRef::new(r0, 0));
    lp.set_dynamic_cut_ref(id1, row_origin::StampedPoolRef::new(r1, 0));
    lp.set_dynamic_cut_ref(id2, row_origin::StampedPoolRef::new(r2, 0));
    assert_eq!(
        lp.active_dynamic_cut_refs(),
        vec![Some(r0), Some(r1), Some(r2)]
    );

    match lp.solve(req, None, &mut clk).unwrap() {
        session::LpOutcome::Optimal { safe_bound, .. } => {
            assert_eq!(safe_bound.unwrap().value().floor(), Some(5));
        }
        other => panic!("expected all-cuts Optimal, got {other:?}"),
    }

    // Deactivate only the interior cut (`id1`) while retaining `id0` and `id2`.
    let outcome = lp.deactivate_dynamic_cuts(&[id1]).unwrap();
    assert_eq!(outcome, session::DeactivateOutcome::InPlace);
    assert_eq!(lp.dynamic_cut_count(), 2);
    assert_eq!(lp.active_dynamic_cut_refs(), vec![Some(r0), None, Some(r2)]);

    match lp.solve(req, None, &mut clk).unwrap() {
        session::LpOutcome::Optimal { safe_bound, .. } => {
            assert_eq!(safe_bound.unwrap().value().floor(), Some(4));
        }
        other => panic!("expected interior-deactivated Optimal, got {other:?}"),
    }
}

#[test]
fn row_duals_extracts_linear_row_multipliers_in_model_order() {
    let mut mb = builder::Builder::new();
    let x0 = mb
        .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
        .unwrap();
    let x1 = mb
        .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
        .unwrap();
    // Row 0: x0 + x1 >= 3 (binding at optimum -> dual = 2)
    mb.add_linear_domain(
        vec![(x0, 1), (x1, 1)],
        domain::Range::AtLeast(3),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    // Row 1: x0 <= 10 (slack at optimum -> dual = 0)
    mb.add_linear_domain(
        vec![(x0, 1)],
        domain::Range::AtMost(10),
        constraint::Origin::Model(constraint::Tag::new(1)),
    )
    .unwrap();
    // min 2 x0 + 5 x1 -> x0 = 3, x1 = 0, y0 = 2, y1 = 0.
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 2), (x1, 5)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();

    let lp_pol = policy::LpBridgePolicy::default();
    let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let req = session::LpRequest::from_policy(&lp_pol);
    let outcome = lp.solve(req, None, &mut clk).unwrap();
    assert!(matches!(outcome, session::LpOutcome::Optimal { .. }));

    let duals = lp
        .row_duals(&prob)
        .expect("duals available after optimal solve");
    assert_eq!(duals.len(), 2);
    let d0 = duals.first().copied().unwrap_or(0.0);
    let d1 = duals.get(1).copied().unwrap_or(0.0);
    assert!((d0.abs() - 2.0).abs() < 1e-6, "unexpected row 0 dual: {d0}");
    assert!(d1.abs() < 1e-6, "unexpected row 1 dual: {d1}");
}

#[test]
fn solve_warm_strict_restores_base_policy_after_optimal_and_infeasible_solves() {
    let mut mb = builder::Builder::new();
    let x0 = mb
        .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
        .unwrap();
    let x1 = mb
        .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
        .unwrap();
    mb.add_linear_domain(
        vec![(x0, 1), (x1, 1)],
        domain::Range::AtLeast(3),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 2), (x1, 5)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();

    let lp_pol = policy::LpBridgePolicy::default();
    let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let req = session::LpRequest::from_policy(&lp_pol);

    let out_opt = lp.solve_warm_strict(req, None, &mut clk).unwrap();
    assert!(matches!(out_opt, session::LpOutcome::Optimal { .. }));
    assert_eq!(lp.policy(), lp_pol);

    let mark = lp.mark();
    let _ = lp.tighten_column(x0, domain::Side::Upper, 1).unwrap();
    let _ = lp.tighten_column(x1, domain::Side::Upper, 1).unwrap();
    let out_inf = lp.solve_warm_strict(req, None, &mut clk).unwrap();
    assert!(matches!(
        out_inf,
        session::LpOutcome::Infeasible { verified: true, .. }
    ));
    assert_eq!(lp.policy(), lp_pol);
    lp.undo(mark).unwrap();
    assert_eq!(lp.policy(), lp_pol);
}

#[test]
fn active_objective_slot_tracks_objective_switches() {
    let mut mb = builder::Builder::new();
    let x0 = mb.add_integer(0, 5).unwrap();
    let x1 = mb.add_integer(0, 5).unwrap();
    mb.add_linear_domain(
        vec![(x0, 1), (x1, 1)],
        domain::Range::AtLeast(1),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x1, 1)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let mut lp =
        session::LpSession::from_problem(&prob, policy::LpBridgePolicy::default()).unwrap();
    assert_eq!(lp.active_objective_slot(), Some(0));
    lp.activate_objective(1).unwrap();
    assert_eq!(lp.active_objective_slot(), Some(1));
    lp.activate_objective(0).unwrap();
    assert_eq!(lp.active_objective_slot(), Some(0));
}

#[test]
fn append_integer_rows_filters_multiple_unreachable_rows_in_one_refactor() {
    let mut mb = builder::Builder::new();
    let x0 = mb
        .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
        .unwrap();
    let x1 = mb
        .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
        .unwrap();
    mb.add_linear_domain(
        vec![(x0, 1), (x1, 1)],
        domain::Range::AtLeast(2),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 1), (x1, 2)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let lp_pol = policy::LpBridgePolicy::default();
    let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    let req = session::LpRequest::from_policy(&lp_pol);
    assert!(matches!(
        lp.solve(req, None, &mut clk).unwrap(),
        session::LpOutcome::Optimal { .. }
    ));

    let refactors_before = lp.counters().rebuilds.routine.cut;
    let ids = lp
        .append_integer_rows(&[
            (&[(x0, 1), (x1, 1)], domain::Range::AtLeast(4)),
            (&[(x0, 1), (x1, 1)], domain::Range::AtLeast(25)),
            (&[(x0, 1), (x1, 2)], domain::Range::AtLeast(6)),
            (&[(x0, 1), (x1, 1)], domain::Range::AtMost(-5)),
        ])
        .unwrap();
    assert_eq!(ids.len(), 4);
    assert!(ids.first().copied().flatten().is_some());
    assert!(ids.get(1).copied().flatten().is_none());
    assert!(ids.get(2).copied().flatten().is_some());
    assert!(ids.get(3).copied().flatten().is_none());
    assert_eq!(lp.dynamic_cut_count(), 2);
    assert_eq!(lp.counters().rebuilds.routine.cut, refactors_before + 1);
}

#[test]
fn deactivate_dynamic_cuts_sparse_fast_path_handles_edge_ids_and_preserves_order() {
    let mut mb = builder::Builder::new();
    let x0 = mb
        .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
        .unwrap();
    let x1 = mb
        .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
        .unwrap();
    mb.add_linear_domain(
        vec![(x0, 1), (x1, 1)],
        domain::Range::AtLeast(1),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    mb.add_level(
        objective::Sense::Minimize,
        vec![(x0, 1), (x1, 2)],
        0_i64,
        objective::HoldRule::exact(),
    )
    .unwrap();
    let prob = mb.build().unwrap();
    let lp_pol = policy::LpBridgePolicy::default();

    let mut lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
    let mut other_lp = session::LpSession::from_problem(&prob, lp_pol).unwrap();
    let total_cuts = 24_usize;
    let mut ids = Vec::with_capacity(total_cuts);
    let mut refs = Vec::with_capacity(total_cuts);
    for i in 0..total_cuts {
        let id = lp
            .append_integer_row(
                &[(x0, 1), (x1, 1)],
                domain::Range::AtLeast(i64::try_from(i % 2).unwrap()),
            )
            .unwrap();
        let rref = row_origin::RowRef::Pool(row_origin::PoolRef::new(u32::try_from(i).unwrap()));
        lp.set_dynamic_cut_ref(id, row_origin::StampedPoolRef::new(rref, 0));
        ids.push(id);
        refs.push(rref);
    }

    let mut unknown_id = None;
    for _ in 0..(total_cuts + 2) {
        unknown_id = Some(
            other_lp
                .append_integer_row(&[(x0, 1), (x1, 1)], domain::Range::AtLeast(0))
                .unwrap(),
        );
    }
    let unknown = unknown_id.unwrap();

    // Pre-deactivate cut 5 using the sparse path (1 * 4 < 24).
    let id2 = *ids.get(2).unwrap();
    let id5 = *ids.get(5).unwrap();
    let id9 = *ids.get(9).unwrap();
    let sparse = lp.deactivate_dynamic_cuts(&[id5]).unwrap();
    assert_eq!(sparse, session::DeactivateOutcome::InPlace);
    assert_eq!(lp.dynamic_cut_count(), total_cuts - 1);

    // Exercise the sparse fast path (5 * 4 < 24) with out-of-order, duplicate,
    // already-inactive, and unknown row IDs.
    let mixed = lp
        .deactivate_dynamic_cuts(&[id9, id2, id5, id9, unknown])
        .unwrap();
    assert_eq!(mixed, session::DeactivateOutcome::InPlace);
    assert_eq!(lp.dynamic_cut_count(), total_cuts - 3);

    let expected_refs: Vec<Option<row_origin::RowRef>> = refs
        .iter()
        .enumerate()
        .map(|(i, &r)| {
            if matches!(i, 2 | 5 | 9) {
                None
            } else {
                Some(r)
            }
        })
        .collect();
    assert_eq!(lp.active_dynamic_cut_refs(), expected_refs);

    let expected_ids: Vec<basis::DynamicRowId> = ids
        .iter()
        .enumerate()
        .filter_map(|(i, &id)| (!matches!(i, 2 | 5 | 9)).then_some(id))
        .collect();
    let actual_ids: Vec<basis::DynamicRowId> = lp
        .active_dynamic_cut_rows()
        .into_iter()
        .map(|row| row.row_id)
        .collect();
    assert_eq!(actual_ids, expected_ids);
    assert_eq!(
        lp.dynamic_cut_footprint(),
        (total_cuts - 3, (total_cuts - 3) * 2, total_cuts)
    );
}
