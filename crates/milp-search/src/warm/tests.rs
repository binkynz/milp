use milp_core::space::coord;
use milp_core::{clock, domain, problem};
use milp_heur::{self as heur, submip};
use milp_model::kernel::model;
use milp_model::lp_bridge::{basis, session};
use milp_model::policy;

use crate::{sub_presolve, warm};

fn det_clock() -> clock::DetClock {
    clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default())
}

/// Solves `lp` and returns its objective and pivots.
fn solve(lp: &mut session::LpSession) -> (f64, u64) {
    let request = session::LpRequest::from_policy(&policy::LpBridgePolicy::default());
    let outcome = lp.solve(request, None, &mut det_clock()).expect("solve");
    let session::LpOutcome::Optimal {
        objective_approx, ..
    } = outcome
    else {
        panic!("a covering relaxation has an optimum");
    };
    (objective_approx, lp.last_solve_pivots())
}

/// A solved covering relaxation and a neighborhood that fixes half of its columns at a bound.
struct Parent {
    km: model::Model,
    lp: session::LpSession,
    state: basis::BasisState,
    spec: submip::SubMipSpec,
}

impl Parent {
    fn cover(n: usize) -> Self {
        let km =
            model::Model::from_problem(&crate::test_support::cover_problem(n)).expect("kernel");
        let mut lp = session::LpSession::from_kernel_model(&km, policy::LpBridgePolicy::default())
            .expect("parent");
        solve(&mut lp);
        let state = lp.capture_basis(basis::CaptureWeights::Omit);
        let fixed = km
            .columns()
            .iter()
            .filter(|col| {
                state.column_basis_status(lp.lowered(), col.id) == Some(basis::BasisStatus::Lower)
            })
            .step_by(2)
            .map(|col| (col.id, 0))
            .collect();
        let spec = submip::SubMipSpec::from_fixed(
            fixed,
            heur::CandidateSource::Rens,
            Some(heur::RuleFamily::Rens),
        );
        Self {
            km,
            lp,
            state,
            spec,
        }
    }

    fn hint(&self) -> submip::WarmBasisHint<'_> {
        submip::WarmBasisHint {
            basis: &self.state,
            parent_lowered: Some(self.lp.lowered()),
        }
    }

    fn projection(&self, extra_cols: &[problem::column::Column]) -> submip::ProjectedSubModel {
        let mut clk = det_clock();
        let mut frame = clk.push_frame_sub_ticks(u64::MAX / 4);
        submip::ProjectedSubModel::build(&self.km, &self.spec, extra_cols, &mut frame)
            .expect("projection")
            .expect("feasible")
    }
}

#[test]
fn a_crushed_parent_basis_reaches_the_sub_root_optimum_in_fewer_pivots() {
    let mut pivots = [0_u64; 2];
    for n in [24_usize, 48, 96, 192] {
        let parent = Parent::cover(n);
        let proj = parent.projection(&[]);
        let projected = warm::project(
            &parent.hint(),
            &parent.km,
            &parent.spec,
            proj.sub_prob(),
            &mut det_clock(),
        )
        .expect("project")
        .expect("projected basis");

        // From no presolve at all, through one cut short, to a complete one.
        for cap in [1, 1 << 14, 1 << 18, u64::MAX / 4] {
            let reduced = sub_presolve::reduce(
                proj.sub_prob(),
                None,
                &milp_model::ablation::AblationOverrides::default(),
                cap,
                None,
                &mut det_clock(),
            );
            let sub_presolve::Reduced::Ready { problem, lift } = reduced.expect("presolve") else {
                panic!("the neighborhood keeps the feasible relaxation");
            };
            if problem.columns().is_empty() {
                continue;
            }
            let carried = lift
                .crush(&projected, &mut det_clock())
                .expect("crush")
                .expect("crushed basis");
            let km = model::Model::from_problem(&problem).expect("reduced kernel");
            let lp_pol = policy::LpBridgePolicy::default();
            let mut cold = session::LpSession::from_kernel_model(&km, lp_pol).expect("cold");
            let mut warm = session::LpSession::from_kernel_model(&km, lp_pol).expect("warm");
            let mut clk = det_clock();
            let loaded = warm::WarmBasis::Carried(&carried).load(&mut warm, &km, &mut clk);
            assert!(loaded.expect("load"));
            assert!(clk.spent_sub_ticks() > 0);
            // Weights stay behind.
            let start = warm.capture_basis(basis::CaptureWeights::Omit);
            assert_eq!(start.footprint().1, 0);

            let (cold_objective, cold_pivots) = solve(&mut cold);
            let (warm_objective, warm_pivots) = solve(&mut warm);
            assert!((cold_objective - warm_objective).abs() < 1e-6);
            let [cold_total, warm_total] = &mut pivots;
            *cold_total += cold_pivots;
            *warm_total += warm_pivots;
        }
    }
    let [cold, warm] = pivots;
    assert!(2 * warm < cold, "warm {warm} against cold {cold}");
}

#[test]
fn projection_follows_every_constraint_kind_past_dropped_ones() {
    let mut b = problem::builder::Builder::new();
    let [x0, x1, x2, x3, x4, x5] = [0; 6].map(|_| b.add_binary().expect("x"));
    let y = b.add_integer(0, 9).expect("y");
    let tag = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));
    let at_most = |b: &mut problem::builder::Builder, terms, rhs, i| {
        b.add_linear_domain(terms, domain::Range::AtMost(rhs), tag(i))
            .expect("row")
    };
    // Redundant once x0 is fixed; vanishes with x0 and x1; survives; repeats its projection.
    let slack = at_most(&mut b, vec![(x0, 5), (x2, 1)], 5, 0);
    let gone = at_most(&mut b, vec![(x0, 1), (x1, 1)], 1, 1);
    let kept = at_most(&mut b, vec![(x1, 2), (x2, 3), (y, 1)], 8, 2);
    let card_gone = b
        .add_cardinality(
            vec![x0, x1],
            problem::constraint::CardinalitySense::AtMost,
            1,
            tag(3),
        )
        .expect("card");
    let card_kept = b
        .add_cardinality(
            vec![x1, x3, x4, x5],
            problem::constraint::CardinalitySense::AtMost,
            2,
            tag(4),
        )
        .expect("card");
    let twin = at_most(&mut b, vec![(x2, 3), (y, 1)], 7, 5);
    b.add_level(
        problem::objective::Sense::Minimize,
        vec![(y, 1)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("objective");
    let km = model::Model::from_problem(&b.build().expect("problem")).expect("kernel");

    let mut spec = submip::SubMipSpec::from_fixed(
        vec![(x0, 0)],
        heur::CandidateSource::Rins,
        Some(heur::RuleFamily::Rins),
    );
    // A bound that closes the box fixes its column too.
    spec.tightened_bounds = vec![(x1, domain::Side::Upper, 0), (y, domain::Side::Upper, 8)];
    let mut clk = det_clock();
    let mut frame = clk.push_frame_sub_ticks(u64::MAX / 4);
    let proj = submip::ProjectedSubModel::build(&km, &spec, &[], &mut frame)
        .expect("projection")
        .expect("feasible");

    let cols = warm::projected_columns(&km, &spec);
    let id = |slot| Some(coord::PresolvedCol::new(slot));
    assert_eq!(cols, [None, None, id(0), id(1), id(2), id(3), id(4)]);
    let rows = warm::projected_rows(&km, &cols, proj.sub_prob());
    let image = |row: problem::constraint::Id| rows.get(row.slot()).copied().flatten();
    for row in [slack, gone, card_gone] {
        assert_eq!(image(row), None);
    }
    for row in [kept, card_kept, twin] {
        assert!(image(row).is_some());
    }
    assert_ne!(image(kept), image(twin));
    assert_eq!(
        rows.iter().flatten().count(),
        proj.sub_prob().constraints().len()
    );
}

#[test]
fn a_basis_that_does_not_fit_starts_cold() {
    let parent = Parent::cover(48);
    let other = Parent::cover(24);
    let proj = parent.projection(&[]);
    let project = |hint: submip::WarmBasisHint<'_>, sub_prob: &problem::Problem| {
        warm::project(&hint, &parent.km, &parent.spec, sub_prob, &mut det_clock()).expect("project")
    };

    // Hints of another model, or without the relaxation they were taken on.
    assert!(project(other.hint(), proj.sub_prob()).is_none());
    let mut unplaced = parent.hint();
    unplaced.parent_lowered = None;
    assert!(project(unplaced, proj.sub_prob()).is_none());
    // A projection with a column the parent never had.
    let extra = parent.projection(&[problem::column::Column::binary().expect("binary")]);
    assert!(project(parent.hint(), extra.sub_prob()).is_none());

    // A basis of another shape is refused on load and leaves the cold start as it was.
    let foreign = project(parent.hint(), proj.sub_prob()).expect("projected basis");
    let lp_pol = policy::LpBridgePolicy::default();
    let mut lp = session::LpSession::from_kernel_model(&other.km, lp_pol).expect("lp");
    let mut cold = session::LpSession::from_kernel_model(&other.km, lp_pol).expect("cold");
    let loaded = warm::WarmBasis::Carried(&foreign).load(&mut lp, &other.km, &mut det_clock());
    assert!(!loaded.expect("a mismatch is not a fault"));
    assert_eq!(solve(&mut lp), solve(&mut cold));
}

#[test]
fn a_sub_mip_with_its_own_objective_ignores_the_parent_basis() {
    use milp_heur::submip::SubSolveRunner as _;

    let heur_policy = policy::HeurPolicy::default();
    let lp_policy = policy::LpBridgePolicy::default();
    for n in [24_usize, 48, 96] {
        let mut parent = Parent::cover(n);
        let proj = parent.projection(&[]);
        let mut clk = det_clock();
        let project = |parent: &Parent, clk: &mut clock::DetClock| {
            warm::project(
                &parent.hint(),
                &parent.km,
                &parent.spec,
                proj.sub_prob(),
                clk,
            )
            .expect("project")
        };
        assert!(project(&parent, &mut clk).is_some());

        let costs = parent.km.columns().iter().map(|col| col.id);
        parent.spec.override_objective = Some(costs.zip((1_i64..=5).cycle()).collect());
        let before = clk.spent_sub_ticks();
        assert!(project(&parent, &mut clk).is_none());
        assert_eq!(clk.spent_sub_ticks(), before);

        let run = |warm_basis| {
            let mut clk = det_clock();
            let request = submip::SubSolveRequest {
                km: &parent.km,
                spec: &parent.spec,
                extras: submip::SubMipExtraInput {
                    warm_basis,
                    ..submip::SubMipExtraInput::default()
                },
                heur_policy: &heur_policy,
                lp_policy: &lp_policy,
            };
            let out = crate::sub_solve::SUB_SOLVER
                .solve_submip(request, None, &mut clk)
                .expect("sub-MIP");
            let values = out.candidate.expect("candidate").values;
            (clk.spent_sub_ticks(), out.lp_solves, out.reach, values)
        };
        assert_eq!(run(Some(parent.hint())), run(None));
    }
}

#[test]
fn a_sub_mip_with_a_parent_basis_spends_less_and_ignores_unreached_stops() {
    use milp_heur::submip::SubSolveRunner as _;

    let heur_policy = policy::HeurPolicy::default();
    let lp_policy = policy::LpBridgePolicy::default();
    let mut spent = [0_u64; 2];
    for n in [48_usize, 96, 192] {
        let parent = Parent::cover(n);
        let run = |warm_basis, stop: u64| {
            let mut clk = det_clock();
            let mut frame = clk.push_stop_frame_sub_ticks(stop);
            let request = submip::SubSolveRequest {
                km: &parent.km,
                spec: &parent.spec,
                extras: submip::SubMipExtraInput {
                    warm_basis,
                    ..submip::SubMipExtraInput::default()
                },
                heur_policy: &heur_policy,
                lp_policy: &lp_policy,
            };
            let out = crate::sub_solve::SUB_SOLVER
                .solve_submip(request, None, frame.clock_mut())
                .expect("sub-MIP");
            assert!(!frame.is_expired());
            let point = out.candidate.expect("candidate");
            (
                frame.finish(),
                out.lp_solves,
                out.reach,
                point.values,
                point.objective,
            )
        };
        let stop = 1_u64 << 50;
        let cold = run(None, stop);
        let warm = run(Some(parent.hint()), stop);
        assert_eq!(run(Some(parent.hint()), 2 * stop), warm);
        assert_eq!(cold.4, warm.4);
        let [cold_total, warm_total] = &mut spent;
        *cold_total += cold.0;
        *warm_total += warm.0;
    }
    let [cold, warm] = spent;
    assert!(warm < cold, "warm {warm} against cold {cold}");
}
