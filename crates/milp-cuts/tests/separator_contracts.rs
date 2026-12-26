//! Exact-witness property-based contract tests for all nine canonical cutting-plane separators,
//! `CutPassBudget`, `CutSink`, and `AblationOverrides`.

use proptest::prelude::*;

use milp_core::domain;
use milp_core::problem::{column, constraint, objective};
use milp_core::{clock, problem};
use milp_cuts::control::{self as scheduler, round};
use milp_cuts::env as separate;
use milp_cuts::exact;
use milp_cuts::pool;
use milp_cuts::separator;
use milp_cuts::separator::CutSink as _;
use milp_cuts::settings;
use milp_cuts::test_support;
use milp_model::ablation;
use milp_model::kernel::{cut, cut_proof as cp, model, structure};
use milp_model::lp_bridge::basis;
use milp_model::policy;
use milp_testkit::diverse;
use milp_testkit::oracle;

fn verify_cut_metadata_and_witnesses(
    candidate: &cut::Cut,
    expected_slot: cut::SeparatorSlot,
    witnesses: &[Vec<i128>],
) {
    assert_eq!(candidate.slot(), expected_slot);
    assert!(candidate.support() > 0, "cut must have non-empty support");

    let mut prev_col: Option<column::Id> = None;
    for &(col, coeff) in candidate.terms() {
        assert_ne!(coeff, 0, "canonical cut must omit zero coefficients");
        if let Some(prev) = prev_col {
            assert!(col > prev, "canonical cut terms must be strictly sorted");
        }
        prev_col = Some(col);
    }

    let meta = candidate.vipr_metadata();
    assert_eq!(meta.terms, candidate.terms());
    assert_eq!(meta.upper, candidate.upper());
    assert_eq!(meta.is_rank_one, candidate.proof().is_rank_one());
    match &candidate.proof().evidence {
        cp::ProofEvidence::Combined(comb) => {
            assert!(comb.divisor >= 1, "combined proof divisor must be >= 1");
            assert!(
                !comb.rows.is_empty() || !comb.columns.is_empty(),
                "combined proof must carry at least one premise"
            );
            assert!(matches!(
                meta.kind,
                cp::ViprDerivationKind::LinearOrRounded { .. }
            ));
        }
        cp::ProofEvidence::Split(split) => {
            assert!(
                !split.arms.is_empty(),
                "split proof must carry at least one arm"
            );
            assert!(matches!(
                meta.kind,
                cp::ViprDerivationKind::DisjunctiveUnsplit { .. }
            ));
        }
        cp::ProofEvidence::Relaxed(_) => {
            assert!(matches!(meta.kind, cp::ViprDerivationKind::Relaxed));
        }
        cp::ProofEvidence::Uncertified => {
            assert!(matches!(meta.kind, cp::ViprDerivationKind::Uncertified));
        }
        other => {
            unreachable!("unhandled ProofEvidence variant: {other:?}");
        }
    }

    for witness in witnesses {
        assert!(
            candidate.satisfies_exact(witness),
            "cut {:?} cut off feasible witness {witness:?}",
            candidate
        );
    }
}

fn prepare_context(
    prob: &problem::Problem,
) -> (
    structure::Structure,
    Vec<exact::BoundSides>,
    Vec<exact::BoundSides>,
    Vec<separate::BaseInequality>,
) {
    let mut det = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let km = match model::Model::from_problem(prob) {
        Ok(m) => m,
        Err(err) => unreachable!("model build failed: {err:?}"),
    };
    let st = structure::Structure::extract_from_model(&km, &mut det);
    let col_sides = exact::read_col_bound_sides(prob);
    let row_sides = exact::read_row_bound_sides(prob);
    let bases = separate::collect_base_inequalities(prob, &row_sides, prob.validity());
    (st, col_sides, row_sides, bases)
}

fn fractional_point_for(cols: &[oracle::ColumnSpec], seed: u64) -> Vec<f64> {
    cols.iter()
        .enumerate()
        .map(|(idx, col)| {
            let lo = col.lower as f64;
            let hi = col.upper as f64;
            let frac = 0.25 + 0.1 * (f64::from(((seed >> (idx % 8)) & 3) as u32));
            if hi <= lo {
                lo
            } else {
                lo + (hi - lo) * frac.clamp(0.15, 0.85)
            }
        })
        .collect()
}

fn build_mixed_spec(
    n_bin: usize,
    n_int: usize,
    has_cont: bool,
    coeffs: &[i64],
    rhs_slack: i64,
    include_indicator: bool,
    include_card: bool,
) -> (oracle::SmallMilp, Vec<Vec<i128>>) {
    let mut columns = Vec::new();
    for _ in 0..n_bin {
        columns.push(oracle::ColumnSpec {
            lower: 0,
            upper: 1,
            kind: column::Integrality::Integer,
        });
    }
    for _ in 0..n_int {
        columns.push(oracle::ColumnSpec {
            lower: 0,
            upper: 2,
            kind: column::Integrality::Integer,
        });
    }
    if has_cont {
        columns.push(oracle::ColumnSpec {
            lower: 0,
            upper: 4,
            kind: column::Integrality::Continuous,
        });
    }
    let total = columns.len();
    let cont_idx = if has_cont { Some(total - 1) } else { None };

    // Anchor feasible witness constructed directly so every randomized model stays feasible.
    let mut anchor: Vec<i64> = Vec::with_capacity(total);
    for (idx, col) in columns.iter().enumerate() {
        let val = if idx == 0 {
            0
        } else if col.kind == column::Integrality::Continuous {
            1
        } else {
            (idx as i64) % (col.upper - col.lower + 1) + col.lower
        };
        anchor.push(val);
    }

    let mut rows = Vec::new();
    let row0_terms: Vec<(usize, i64)> = (0..total)
        .map(|i| (i, coeffs.get(i).copied().unwrap_or(2)))
        .collect();
    let anchor_act0 = oracle::eval_terms_i128(&row0_terms, &anchor);
    rows.push(oracle::RowSpec {
        terms: row0_terms,
        range: domain::Range::AtMost(i64::try_from(anchor_act0).unwrap_or(0) + rhs_slack.max(0)),
    });

    if total >= 2 {
        let row1_terms: Vec<(usize, i64)> = (0..total.min(3))
            .map(|i| {
                let c = coeffs.get(i + 4).copied().unwrap_or(1).max(1);
                (i, c)
            })
            .collect();
        let anchor_act1 = oracle::eval_terms_i128(&row1_terms, &anchor);
        rows.push(oracle::RowSpec {
            terms: row1_terms,
            range: domain::Range::AtLeast((i64::try_from(anchor_act1).unwrap_or(0) - 1).max(0)),
        });
    }

    if let Some(ci) = cont_idx
        && n_bin >= 1
    {
        // VUB linking continuous variable to binary variable 0: x_cont <= 4 * b0 + 1.
        rows.push(oracle::RowSpec {
            terms: vec![(ci, 1), (0, -4)],
            range: domain::Range::AtMost(1),
        });
    }

    let mut indicators = Vec::new();
    if include_indicator && n_bin >= 2 {
        indicators.push(oracle::IndicatorSpec {
            literal: 0,
            active_on: constraint::ActiveOn::One,
            mode: constraint::IndicatorMode::If,
            terms: vec![(1, 1)],
            range: domain::Range::AtMost(1),
        });
    }

    let mut cardinalities = Vec::new();
    if include_card && n_bin >= 2 {
        let vars: Vec<usize> = (0..n_bin).collect();
        let active: u32 = vars
            .iter()
            .filter(|&&i| anchor.get(i).copied().unwrap_or(0) != 0)
            .count() as u32;
        cardinalities.push(oracle::CardinalitySpec {
            vars,
            sense: constraint::CardinalitySense::AtMost,
            rhs: active.saturating_add(1).min(n_bin as u32),
        });
    }

    let obj_terms: Vec<(usize, i64)> = (0..total).map(|i| (i, 1)).collect();
    let spec = oracle::SmallMilp {
        name: "contract_mixed".to_owned(),
        columns,
        rows,
        indicators,
        cardinalities,
        objectives: vec![oracle::ObjectiveSpec {
            sense: objective::Sense::Minimize,
            terms: obj_terms,
            offset: 0,
            hold: oracle::HoldSpec::Exact,
        }],
        ties: Vec::new(),
    };

    assert!(
        diverse::check_mixed_witness_feasible(&spec, &anchor),
        "anchor witness must satisfy generated spec"
    );

    let witnesses = diverse::collect_witnesses(&spec, &anchor);
    (spec, witnesses)
}

fn arb_small_mixed_model() -> impl Strategy<Value = (oracle::SmallMilp, Vec<Vec<i128>>, u64)> {
    (
        2_usize..=4,
        0_usize..=1,
        any::<bool>(),
        prop::collection::vec(1_i64..=5, 8),
        0_i64..=2,
        any::<bool>(),
        any::<bool>(),
        any::<u64>(),
    )
        .prop_map(
            |(n_bin, n_int, has_cont, coeffs, rhs_slack, include_ind, include_card, seed)| {
                let (spec, witnesses) = build_mixed_spec(
                    n_bin,
                    n_int,
                    has_cont,
                    &coeffs,
                    rhs_slack,
                    include_ind,
                    include_card,
                );
                (spec, witnesses, seed)
            },
        )
}

#[test]
fn builtin_separators_table_matches_all_nine_families() {
    let table = separator::builtin_separators();
    for (idx, family) in ablation::CutFamily::ALL.into_iter().enumerate() {
        assert_eq!(family.index(), idx);
        let sep = *table.get(family).expect("family entry present");
        assert_eq!(sep.family(), family);
        assert_eq!(
            separator::slot_to_family(separator::family_to_slot(family)),
            family
        );
    }
}

proptest! {
    #![proptest_config(milp_testkit::proptest_config(24))]

    #[test]
    fn all_nine_families_satisfy_soundness_metadata_budget_and_determinism(
        (spec, witnesses, seed) in arb_small_mixed_model()
    ) {
        let prob = spec.to_problem().expect("problem");
        let (st, col_sides, row_sides, bases) = prepare_context(&prob);
        let point = fractional_point_for(&spec.columns, seed);
        let mut cuts_pol = policy::CutsPolicy::default();
        cuts_pol.family_bits = settings::FamilyMask::ALL.bits();
        let cut_settings = settings::CutSettings::from_policy(cuts_pol);
        let sep_table = separator::builtin_separators();
        let work_cap = clock::DetClock::work_units_to_sub_ticks(64_000);

        for family in ablation::CutFamily::ALL {
            let slot = separator::family_to_slot(family);
            let sep = *sep_table.get(family).expect("separator");
            let env = separate::SeparationEnv::new(
                separate::ModelContext::new(&prob, &st),
                separate::RelaxationState::new(&col_sides, &row_sides, &point),
                separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
            )
            .with_control(separate::PassControl::new(cut_settings, 64_000, None));

            // Run 1 with bounded CutPassBudget.
            let mut clk1 =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let mut budget1 = separator::CutPassBudget::new(4, 24, work_cap);
            let mut sink1 = separator::CandidateSink::new(policy::CertifiedMode::Off, env.scope.validity);
            let mut view1 = separator::SeparatorView::new(&env, separate::BaseSlices::new(&bases));
            let out1 = sep
                .separate(&mut view1, &mut budget1, &mut sink1, &mut clk1)
                .expect("separate run 1");

            // Budget invariants: monotonic decrements and cap enforcement.
            prop_assert!(budget1.remaining_cuts() <= 4);
            prop_assert!(budget1.remaining_nnz() <= 24);
            prop_assert!(budget1.work_cap() <= work_cap);
            prop_assert_eq!(out1.emitted_cuts, sink1.accepted_count());
            prop_assert_eq!(out1.emitted_nnz, sink1.accepted_nnz());
            prop_assert_eq!(budget1.consumed_cuts(), out1.emitted_cuts);
            prop_assert_eq!(budget1.consumed_nnz(), out1.emitted_nnz);
            prop_assert_eq!(budget1.consumed_work(), out1.work_sub_ticks);
            prop_assert!(out1.emitted_cuts <= 4);
            prop_assert!(out1.emitted_nnz <= 24);

            for cut_obj in sink1.cuts() {
                verify_cut_metadata_and_witnesses(cut_obj, slot, &witnesses);
            }

            // Run 2: strict determinism check.
            let mut clk2 =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let mut budget2 = separator::CutPassBudget::new(4, 24, work_cap);
            let mut sink2 = separator::CandidateSink::new(policy::CertifiedMode::Off, env.scope.validity);
            let mut view2 = separator::SeparatorView::new(&env, separate::BaseSlices::new(&bases));
            let out2 = sep
                .separate(&mut view2, &mut budget2, &mut sink2, &mut clk2)
                .expect("separate run 2");

            prop_assert_eq!(out1, out2);
            prop_assert_eq!(sink1.cuts(), sink2.cuts());
            prop_assert_eq!(clk1.spent_sub_ticks(), clk2.spent_sub_ticks());

            // Zero-work and zero-cut budgets emit zero cuts.
            let mut clk0 =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let mut zero_work = separator::CutPassBudget::new(4, 24, 0);
            let mut sink0 = separator::CandidateSink::new(policy::CertifiedMode::Off, env.scope.validity);
            let mut view0 = separator::SeparatorView::new(&env, separate::BaseSlices::new(&bases));
            let out0 = sep
                .separate(&mut view0, &mut zero_work, &mut sink0, &mut clk0)
                .expect("separate zero work");
            prop_assert_eq!(out0.emitted_cuts, 0);
            prop_assert_eq!(sink0.accepted_count(), 0);

            let mut zero_cuts = separator::CutPassBudget::new(0, 24, work_cap);
            let mut sink_zc = separator::CandidateSink::new(policy::CertifiedMode::Off, env.scope.validity);
            let mut view_zc = separator::SeparatorView::new(&env, separate::BaseSlices::new(&bases));
            let out_zc = sep
                .separate(&mut view_zc, &mut zero_cuts, &mut sink_zc, &mut clk0)
                .expect("separate zero cuts");
            prop_assert_eq!(out_zc.emitted_cuts, 0);
            prop_assert_eq!(sink_zc.accepted_count(), 0);
        }

        // Exercise Gomory exact tableau cut derivation directly against the same exact witnesses.
        let linear_ids: Vec<constraint::Id> = prob
            .constraints()
            .iter()
            .filter_map(|(cid, con)| con.as_linear().map(|_| cid))
            .collect();
        if let Some(&r0) = linear_ids.first() {
            let env = separate::SeparationEnv::new(
                separate::ModelContext::new(&prob, &st),
                separate::RelaxationState::new(&col_sides, &row_sides, &point),
                separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
            )
            .with_control(separate::PassControl::new(cut_settings, 64_000, None));
            let col_statuses = vec![Some(basis::BasisStatus::Lower); prob.columns().len()];
            let row_statuses = vec![Some(basis::BasisStatus::Basic); linear_ids.len()];
            let rho = [(milp_cuts::TableauRowOrigin::Problem(r0), 0.5_f64)];
            if let Some(gmi_cut) = test_support::separate_explicit_gomory_row(
                &env,
                milp_cuts::TableauVar::ProblemRow(r0),
                &rho,
                &col_statuses,
                &row_statuses,
                &[],
            ) {
                verify_cut_metadata_and_witnesses(
                    &gmi_cut,
                    cut::SeparatorSlot::Gomory,
                    &witnesses,
                );
            }
        }
    }

    #[test]
    fn cut_round_honors_ablation_overrides_and_witness_soundness(
        (spec, witnesses, seed) in arb_small_mixed_model(),
        disabled_idx in 0_usize..ablation::CutFamily::COUNT,
    ) {
        let prob = spec.to_problem().expect("problem");
        let (st, col_sides, row_sides, _bases) = prepare_context(&prob);
        let point = fractional_point_for(&spec.columns, seed);
        let mut cuts_pol = policy::CutsPolicy::default();
        cuts_pol.family_bits = settings::FamilyMask::ALL.bits();
        let cut_settings = settings::CutSettings::from_policy(cuts_pol);
        let disabled_family = *ablation::CutFamily::ALL.get(disabled_idx).expect("family");
        let disabled_slot = separator::family_to_slot(disabled_family);

        let mut overrides = ablation::AblationOverrides::default();
        overrides.disable(ablation::ComponentId::Cut(disabled_family));
        overrides.set_scale(ablation::ComponentId::Cut(ablation::CutFamily::Mir), 500);

        let sub_tick_cap = clock::DetClock::work_units_to_sub_ticks(64_000);
        let budget = scheduler::RoundBudget::new(16, 256, sub_tick_cap);
        let driver = round::CutRound::new(cuts_pol);

        let run_once = || {
            let mut cut_pool = pool::CutPool::with_capacity(64);
            let mut det =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let mut ctrl = scheduler::CutLoopController::new(
                cuts_pol,
                scheduler::ContextMode::Root,
                prob.constraints().linear_count().max(1),
                prob.columns().len().max(1),
                sub_tick_cap,
                None,
            );
            let input = round::CutRoundInput::new(
                separate::ModelContext::new(&prob, &st),
                separate::RelaxationState::new(&col_sides, &row_sides, &point),
                separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
                budget,
                cut_settings,
            );
            let out = driver.run_with_controller(
                input.with_ablation(Some(&overrides)),
                &[],
                None,
                &mut cut_pool,
                &mut ctrl,
                &mut det,
            );
            (out, det.spent_sub_ticks())
        };

        let (out1, spent1) = run_once();
        let (out2, spent2) = run_once();

        prop_assert!(out1.error.is_none(), "unexpected cut round error: {:?}", out1.error);
        prop_assert_eq!(out1.work_spent, out2.work_spent);
        prop_assert_eq!(spent1, spent2);
        prop_assert_eq!(&out1.accepted, &out2.accepted);
        prop_assert_eq!(&out1.generated_by_family, &out2.generated_by_family);
        prop_assert_eq!(&out1.work_by_family, &out2.work_by_family);

        let disabled_idx = disabled_slot.bit() as usize;
        prop_assert_eq!(
            out1.generated_by_family.get(disabled_idx).copied().flatten(),
            None,
            "disabled family {} must not generate cuts",
            disabled_family
        );
        prop_assert_eq!(
            out1.work_by_family.get(disabled_idx).copied().flatten(),
            None,
            "disabled family {} must not consume work",
            disabled_family
        );
        prop_assert_ne!(
            out1.structural_skipped_mask & (1_u32 << disabled_slot.bit()),
            0,
            "disabled family {} must appear in skipped mask",
            disabled_family
        );

        for accepted in &out1.accepted {
            verify_cut_metadata_and_witnesses(accepted, accepted.slot(), &witnesses);
        }

        // Zero effort scale disables the family identically to `disable`.
        let mut zero_scale = ablation::AblationOverrides::default();
        zero_scale.set_scale(ablation::ComponentId::Cut(disabled_family), 0);
        let mut cut_pool = pool::CutPool::with_capacity(64);
        let mut det = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let out_zero = driver.run_with_ablation(
            round::CutRoundInput::new(
                separate::ModelContext::new(&prob, &st),
                separate::RelaxationState::new(&col_sides, &row_sides, &point),
                separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
                budget,
                cut_settings,
            ),
            &[],
            None,
            &mut cut_pool,
            &zero_scale,
            &mut det,
        );
        prop_assert_eq!(
            out_zero.generated_by_family.get(disabled_idx).copied().flatten(),
            None
        );
        prop_assert_eq!(
            out_zero.work_by_family.get(disabled_idx).copied().flatten(),
            None
        );
    }
}

fn arb_diverse_model() -> impl Strategy<
    Value = (
        diverse::DiverseArchetype,
        oracle::SmallMilp,
        Vec<Vec<i128>>,
        Vec<f64>,
    ),
> {
    (0_usize..diverse::DiverseArchetype::ALL.len(), any::<u64>()).prop_map(|(kind, seed)| {
        let archetype = diverse::DiverseArchetype::from_index(kind);
        let (spec, witnesses, point) = diverse::build_diverse_spec(archetype, seed);
        (archetype, spec, witnesses, point)
    })
}

#[test]
fn all_nine_families_emit_cuts_on_diverse_suite() {
    const SEEDS_PER_ARCHETYPE: u64 = 32;

    let mut cuts_pol = policy::CutsPolicy::default();
    cuts_pol.family_bits = settings::FamilyMask::ALL.bits();
    let cut_settings = settings::CutSettings::from_policy(cuts_pol);
    let sep_table = separator::builtin_separators();
    let work_cap = clock::DetClock::work_units_to_sub_ticks(64_000);
    let rho_choices = [0.5_f64, -0.5, 0.25, 0.75, 1.0 / 3.0];

    let mut off_counts = [0_usize; ablation::CutFamily::COUNT];
    let mut vipr_counts = [0_usize; ablation::CutFamily::COUNT];
    let mut off_implied_uncertified = 0_usize;

    for archetype in diverse::DiverseArchetype::ALL {
        for seed in 0_u64..SEEDS_PER_ARCHETYPE {
            let (spec, witnesses, point) = diverse::build_diverse_spec(archetype, seed);
            let prob = spec.to_problem().expect("problem");
            let (st, col_sides, row_sides, bases) = prepare_context(&prob);

            for mode in [policy::CertifiedMode::Off, policy::CertifiedMode::Vipr] {
                let env = separate::SeparationEnv::new(
                    separate::ModelContext::new(&prob, &st),
                    separate::RelaxationState::new(&col_sides, &row_sides, &point),
                    separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
                )
                .with_control(separate::PassControl::new(cut_settings, 64_000, None))
                .with_certified(mode);

                let counts = match mode {
                    policy::CertifiedMode::Off => &mut off_counts,
                    policy::CertifiedMode::Vipr => &mut vipr_counts,
                    _ => unreachable!("unexpected CertifiedMode"),
                };

                for family in ablation::CutFamily::ALL {
                    let slot = separator::family_to_slot(family);
                    if slot == cut::SeparatorSlot::Gomory {
                        continue;
                    }
                    let sep = *sep_table.get(family).expect("separator");
                    let mut clk = clock::DetClock::new(
                        clock::WorkerId::MAIN,
                        clock::FamilyWeights::default(),
                    );
                    let mut budget = separator::CutPassBudget::new(8, 64, work_cap);
                    let mut sink = separator::CandidateSink::new(mode, env.scope.validity);
                    let mut view =
                        separator::SeparatorView::new(&env, separate::BaseSlices::new(&bases));
                    let out = sep
                        .separate(&mut view, &mut budget, &mut sink, &mut clk)
                        .expect("separate");
                    assert_eq!(out.emitted_cuts, sink.accepted_count());
                    for cut_obj in sink.cuts() {
                        if matches!(mode, policy::CertifiedMode::Vipr) {
                            assert!(
                                !matches!(
                                    cut_obj.proof().evidence,
                                    cp::ProofEvidence::Relaxed(_) | cp::ProofEvidence::Uncertified
                                ),
                                "{archetype:?} {family:?} seed={seed} emitted uncertifiable proof in Vipr: {:?}",
                                cut_obj.proof().evidence
                            );
                        } else if slot == cut::SeparatorSlot::Implied
                            && matches!(cut_obj.proof().evidence, cp::ProofEvidence::Uncertified)
                        {
                            off_implied_uncertified = off_implied_uncertified.saturating_add(1);
                        }
                        verify_cut_metadata_and_witnesses(cut_obj, slot, &witnesses);
                    }
                    if let Some(c) = counts.get_mut(family.index()) {
                        *c = c.saturating_add(sink.accepted_count());
                    }
                }

                let linear_ids: Vec<constraint::Id> = prob
                    .constraints()
                    .iter()
                    .filter_map(|(cid, con)| con.as_linear().map(|_| cid))
                    .collect();
                if let Some(&r0) = linear_ids.first() {
                    let mut rng = milp_testkit::SplitMix64::new(seed);
                    let basic_col =
                        column::Id::new(rng.range_usize(0, prob.columns().len() - 1) as u32);
                    let col_statuses: Vec<Option<basis::BasisStatus>> = (0..prob.columns().len())
                        .map(|i| {
                            if i == basic_col.slot() {
                                Some(basis::BasisStatus::Basic)
                            } else if col_sides.get(i).and_then(|s| s.exact_lower()).is_some() {
                                Some(basis::BasisStatus::Lower)
                            } else if col_sides.get(i).and_then(|s| s.exact_upper()).is_some() {
                                Some(basis::BasisStatus::Upper)
                            } else {
                                None
                            }
                        })
                        .collect();
                    let row_statuses: Vec<Option<basis::BasisStatus>> = (0..linear_ids.len())
                        .map(|i| {
                            if row_sides.get(i).and_then(|s| s.exact_upper()).is_some() {
                                Some(basis::BasisStatus::Upper)
                            } else if row_sides.get(i).and_then(|s| s.exact_lower()).is_some() {
                                Some(basis::BasisStatus::Lower)
                            } else {
                                Some(basis::BasisStatus::Basic)
                            }
                        })
                        .collect();
                    let rho_w = rho_choices
                        .get(rng.range_usize(0, rho_choices.len() - 1))
                        .copied()
                        .unwrap_or(0.5);
                    let rho = [(milp_cuts::TableauRowOrigin::Problem(r0), rho_w)];
                    if let Some(gmi_cut) = test_support::separate_explicit_gomory_row(
                        &env,
                        milp_cuts::TableauVar::Column(basic_col),
                        &rho,
                        &col_statuses,
                        &row_statuses,
                        &[],
                    ) {
                        if matches!(mode, policy::CertifiedMode::Vipr) {
                            assert!(
                                !matches!(
                                    gmi_cut.proof().evidence,
                                    cp::ProofEvidence::Relaxed(_) | cp::ProofEvidence::Uncertified
                                ),
                                "{archetype:?} Gomory seed={seed} emitted uncertifiable proof in Vipr"
                            );
                        }
                        verify_cut_metadata_and_witnesses(
                            &gmi_cut,
                            cut::SeparatorSlot::Gomory,
                            &witnesses,
                        );
                        if let Some(c) = counts.get_mut(ablation::CutFamily::Gomory.index()) {
                            *c = c.saturating_add(1);
                        }
                    }
                }
            }
        }
    }

    for family in ablation::CutFamily::ALL {
        let off = off_counts.get(family.index()).copied().unwrap_or(0);
        let vipr = vipr_counts.get(family.index()).copied().unwrap_or(0);
        eprintln!("family={family:?} off={off} vipr={vipr}");
        assert!(
            off >= 1,
            "expected family {family:?} to emit >= 1 cut in Off mode across diverse suite (off={off}, vipr={vipr})"
        );
        assert!(
            vipr >= 1,
            "expected family {family:?} to emit >= 1 cut in Vipr mode across diverse suite (off={off}, vipr={vipr})"
        );
    }
    eprintln!("off_implied_uncertified={off_implied_uncertified}");
}

proptest! {
    #![proptest_config(milp_testkit::proptest_config(32))]

    #[test]
    fn all_nine_families_vipr_diverse_models_zero_relaxed_and_exact_valid(
        (archetype, spec, witnesses, point) in arb_diverse_model(),
        seed in any::<u64>(),
    ) {
        let prob = spec.to_problem().expect("problem");
        let (st, col_sides, row_sides, bases) = prepare_context(&prob);
        let mut cuts_pol = policy::CutsPolicy::default();
        cuts_pol.family_bits = settings::FamilyMask::ALL.bits();
        let cut_settings = settings::CutSettings::from_policy(cuts_pol);
        let sep_table = separator::builtin_separators();
        let work_cap = clock::DetClock::work_units_to_sub_ticks(64_000);

        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        )
        .with_control(separate::PassControl::new(cut_settings, 64_000, None))
        .with_certified(policy::CertifiedMode::Vipr);

        for family in ablation::CutFamily::ALL {
            let slot = separator::family_to_slot(family);
            // 1. Direct family separation under CertifiedMode::Vipr: zero Relaxed allowed.
            if slot != cut::SeparatorSlot::Gomory {
                let res = test_support::separate_family(slot, &env, &bases);
                for cut_obj in &res.cuts {
                    prop_assert!(
                        !matches!(
                            cut_obj.proof().evidence,
                            cp::ProofEvidence::Relaxed(_) | cp::ProofEvidence::Uncertified
                        ),
                        "{archetype:?} {family:?} emitted uncertifiable proof in CertifiedMode::Vipr: {:?}",
                        cut_obj.proof()
                    );
                    verify_cut_metadata_and_witnesses(cut_obj, slot, &witnesses);
                }
            }

            // 2. Uniform CutSeparator trait path with CandidateSink(Vipr).
            let sep = *sep_table.get(family).expect("separator");
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let mut budget = separator::CutPassBudget::new(8, 64, work_cap);
            let mut sink = separator::CandidateSink::new(policy::CertifiedMode::Vipr, env.scope.validity);
            let mut view = separator::SeparatorView::new(&env, separate::BaseSlices::new(&bases));
            let out = sep
                .separate(&mut view, &mut budget, &mut sink, &mut clk)
                .expect("vipr separate");
            prop_assert_eq!(out.emitted_cuts, sink.accepted_count());
            for cut_obj in sink.cuts() {
                prop_assert!(
                    !matches!(
                        cut_obj.proof().evidence,
                        cp::ProofEvidence::Relaxed(_) | cp::ProofEvidence::Uncertified
                    ),
                    "{archetype:?} {family:?} CutSeparator emitted uncertifiable proof in Vipr"
                );
                verify_cut_metadata_and_witnesses(cut_obj, slot, &witnesses);
            }
        }

        // 3. Explicit Gomory tableau row separation under CertifiedMode::Vipr.
        let linear_ids: Vec<constraint::Id> = prob
            .constraints()
            .iter()
            .filter_map(|(cid, con)| con.as_linear().map(|_| cid))
            .collect();
        if let Some(&r0) = linear_ids.first() {
            let mut rng = milp_testkit::SplitMix64::new(seed);
            let basic_col = column::Id::new(rng.range_usize(0, prob.columns().len() - 1) as u32);
            let col_statuses: Vec<Option<basis::BasisStatus>> = (0..prob.columns().len())
                .map(|i| {
                    if i == basic_col.slot() {
                        Some(basis::BasisStatus::Basic)
                    } else if col_sides.get(i).and_then(|s| s.exact_lower()).is_some() {
                        Some(basis::BasisStatus::Lower)
                    } else if col_sides.get(i).and_then(|s| s.exact_upper()).is_some() {
                        Some(basis::BasisStatus::Upper)
                    } else {
                        None
                    }
                })
                .collect();
            let row_statuses: Vec<Option<basis::BasisStatus>> = (0..linear_ids.len())
                .map(|i| {
                    if row_sides.get(i).and_then(|s| s.exact_upper()).is_some() {
                        Some(basis::BasisStatus::Upper)
                    } else if row_sides.get(i).and_then(|s| s.exact_lower()).is_some() {
                        Some(basis::BasisStatus::Lower)
                    } else {
                        Some(basis::BasisStatus::Basic)
                    }
                })
                .collect();
            let rho_choices = [0.5_f64, -0.5, 0.25, 0.75, 1.0 / 3.0];
            let rho_w = rho_choices
                .get(rng.range_usize(0, rho_choices.len() - 1))
                .copied()
                .unwrap_or(0.5);
            let rho = [(milp_cuts::TableauRowOrigin::Problem(r0), rho_w)];
            if let Some(gmi_cut) = test_support::separate_explicit_gomory_row(
                &env,
                milp_cuts::TableauVar::Column(basic_col),
                &rho,
                &col_statuses,
                &row_statuses,
                &[],
            ) {
                prop_assert!(
                    !matches!(
                        gmi_cut.proof().evidence,
                        cp::ProofEvidence::Relaxed(_) | cp::ProofEvidence::Uncertified
                    ),
                    "{archetype:?} Gomory emitted uncertifiable proof in Vipr"
                );
                verify_cut_metadata_and_witnesses(
                    &gmi_cut,
                    cut::SeparatorSlot::Gomory,
                    &witnesses,
                );
            }
        }
    }
}
