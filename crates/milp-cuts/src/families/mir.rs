//! Complemented mixed-integer rounding (c-MIR) separation over single-row and aggregated
//! bases.
//!
//! # References
//!
//! - Hugues Marchand, Laurence A. Wolsey (2001). Aggregation and mixed integer rounding to solve
//!   MIPs. Operations Research 49(3):363-371.
//! - George L. Nemhauser, Laurence A. Wolsey (1988). Integer and Combinatorial Optimization.
//!   Wiley, New York.
//! - Kati Wolter (2006). Implementation of Cutting Plane Separators for Mixed Integer Programs.
//!   Diplomarbeit, Technische Universität Berlin.

use std::collections::BTreeSet;

use milp_core::problem::column;
use milp_model::kernel::cut;

pub(crate) mod aggr;
mod steering;
mod transform;
mod vlb;

use self::aggr as mir_aggr;
use crate::env as separate;

pub use self::steering::collect_candidate_divisors_from_coeffs;

pub(super) const RESCUE_AWAY_FRAC: f64 = 0.01;
pub(super) const MIN_F0_FRAC: f64 = 1e-7;
const COMPLEMENT_IMPROVE_TOL: f64 = 1e-10;
pub(super) const MIN_EFFICACY: f64 = 1e-4;
pub(super) const MIN_STEERING_EFFICACY: f64 = 5e-5;
pub(super) const MAX_DYNAMISM: u128 = 1_000_000;
pub(super) const DIVISOR_SCALES: [i128; 3] = [1, 2, 4];

fn process_base_row(
    env: &separate::SeparationEnv<'_>,
    bases: separate::BaseSlices<'_>,
    base: &separate::BaseInequality,
    work: &mut u64,
    budget: u64,
    cuts: &mut Vec<cut::Cut>,
) {
    let base_len = u64::try_from(base.derivation.len()).unwrap_or(0).max(1);
    *work = work.saturating_add(base_len);
    match transform::MirTransformed::from_base_outcome(env, bases, base) {
        transform::BaseTransformOutcome::Transformed(transformed) => {
            *work = work.saturating_add(base_len.saturating_mul(5));
            if let Some(cut) = separate_transformed(env, bases, &transformed, work, budget) {
                cuts.push(cut);
            }
        }
        transform::BaseTransformOutcome::NeedsVlbRescue => {
            if *work >= budget {
                return;
            }
            *work = work.saturating_add(base_len);
            if let Some(transformed) =
                transform::MirTransformed::from_base_with_vlb(env, bases, base)
            {
                *work = work.saturating_add(base_len.saturating_mul(5));
                if let Some(cut) = separate_transformed(env, bases, &transformed, work, budget) {
                    cuts.push(cut);
                }
            }
        }
        transform::BaseTransformOutcome::Failed => {}
    }
}

/// Separates complemented mixed-integer rounding (c-MIR) cuts over single-row and aggregated bases.
#[must_use]
pub fn separate(
    env: &separate::SeparationEnv<'_>,
    bases: separate::BaseSlices<'_>,
) -> separate::SeparationResult {
    if env.control.budget == 0 {
        return separate::SeparationResult::completed(Vec::new(), 0);
    }
    let mut work = 0_u64;
    let mut local_derived: Option<crate::vub::DerivedVubIndex> = None;
    if env.vlbs().is_none() {
        let Some(mut built) = crate::vub::DerivedVubIndex::from_bases_budgeted(
            env.model.problem,
            env.relaxation.col_sides,
            env.scope,
            bases,
            crate::vub::derive::DerivedWorkMeter::new(
                env.control.budget,
                &mut work,
                env.control.cancel,
            ),
        ) else {
            return separate::SeparationResult::cancelled(Vec::new(), work);
        };
        if built
            .merge_vub_table_budgeted(
                env.model.problem,
                &env.model.structure.vubs,
                env.control.budget,
                &mut work,
                env.control.cancel,
            )
            .is_none()
        {
            return separate::SeparationResult::cancelled(Vec::new(), work);
        }
        if !env.is_certified_vipr()
            && !env.model.structure.implications.edges().is_empty()
            && built
                .seed_implications(
                    env.model,
                    env.relaxation.col_sides,
                    env.scope,
                    crate::vub::derive::DerivedWorkMeter::new(
                        env.control.budget,
                        &mut work,
                        env.control.cancel,
                    ),
                )
                .is_none()
        {
            return separate::SeparationResult::cancelled(Vec::new(), work);
        }
        local_derived = Some(built);
    }
    let eff_env = match local_derived.as_ref() {
        Some(vubs) => env.with_derived_vubs(vubs),
        None => *env,
    };
    let env = &eff_env;
    let mut cuts = Vec::new();

    let aggr_on = env.control.settings.mir.aggregation.is_on() && env.control.budget > 0;
    // Reserve budget for continuous-variable aggregation when enabled so dense pure-continuous
    // constraint prefixes never starve aggregated c-MIR generation.
    let direct_budget = if aggr_on {
        env.control
            .budget
            .saturating_mul(3)
            .checked_div(5)
            .unwrap_or(env.control.budget)
            .max(1)
    } else {
        env.control.budget
    };

    for base in bases {
        if env.is_cancelled() {
            return separate::SeparationResult::cancelled(cuts, work);
        }
        if work >= direct_budget {
            break;
        }
        process_base_row(env, bases, base, &mut work, direct_budget, &mut cuts);
        if work >= direct_budget {
            break;
        }
    }

    if aggr_on && work < env.control.budget && !env.is_cancelled() {
        let aggregated = mir_aggr::collect_aggregated_bases(env, bases, &mut work);
        for base in &aggregated {
            if env.is_cancelled() {
                return separate::SeparationResult::cancelled(cuts, work);
            }
            if work >= env.control.budget {
                break;
            }
            process_base_row(env, bases, base, &mut work, env.control.budget, &mut cuts);
        }
    }

    separate::SeparationResult::completed(cuts, work)
}

fn separate_transformed(
    env: &separate::SeparationEnv<'_>,
    bases: separate::BaseSlices<'_>,
    transformed: &transform::MirTransformed,
    work: &mut u64,
    budget: u64,
) -> Option<cut::Cut> {
    let mut steering = steering::MirSteering::from_transformed(transformed, env.relaxation.point)?;
    if transformed.slacks.is_empty()
        && let [only] = steering.ints.as_slice()
        && let Some(abs_c) = only.s_coeff.checked_abs()
        && abs_c > 0
        && steering.b_tilde.rem_euclid(abs_c) == 0
    {
        return None;
    }

    let rem = budget.saturating_sub(*work);
    let steer_budget = (*work)
        .saturating_add(rem.saturating_mul(2).div_ceil(3).max(1))
        .min(budget);
    let candidates = steering::select_divisor_steering(
        env,
        transformed,
        &steering,
        &DIVISOR_SCALES,
        work,
        steer_budget,
    );
    let &(mut best_eff_sq, best_divisor, best_rescue) = candidates.first()?;

    let mut flipped_cols: BTreeSet<column::Id> = BTreeSet::new();
    if let Some(r_idx) = best_rescue
        && let Some(col) = steering.flip_in_place(r_idx)
    {
        flipped_cols.insert(col);
    }

    let mut comp_order: Vec<(f64, column::Id, usize)> = steering
        .ints
        .iter()
        .enumerate()
        .filter(|(idx, t)| {
            t.complementable && t.is_interior && Some(*idx) != best_rescue && t.s_coeff != 0
        })
        .map(|(idx, t)| {
            let share = t.range.map_or(0.0, |rng| t.x_tilde / rng);
            (share, t.col, idx)
        })
        .collect();
    comp_order.sort_by(|l, r| r.0.total_cmp(&l.0).then_with(|| l.1.cmp(&r.1)));

    let eval_ops = u64::try_from(steering.ints.len().div_ceil(4).max(1)).unwrap_or(1);
    let round_ops = u64::try_from(transformed.integers.len().div_ceil(4).max(1)).unwrap_or(1);
    let comp_budget = (*work)
        .saturating_add(budget.saturating_sub(*work).div_ceil(2))
        .min(budget);

    for (_, _, idx) in comp_order {
        if env.is_cancelled() || *work >= comp_budget {
            break;
        }
        let Some(col) = steering.flip_in_place(idx) else {
            continue;
        };
        *work = work.saturating_add(eval_ops);
        if let Some(cand_eff_sq) = steering.evaluate(best_divisor, None)
            && cand_eff_sq > best_eff_sq + COMPLEMENT_IMPROVE_TOL
        {
            best_eff_sq = cand_eff_sq;
            flipped_cols.insert(col);
        } else {
            let _ = steering.flip_in_place(idx);
        }
    }

    if *work < budget && !env.is_cancelled() {
        *work = work.saturating_add(round_ops);
        if let Some(exact_comp) = transformed.complemented_cols(&flipped_cols)
            && let Some(cut) = exact_comp.round(env, bases, best_divisor, work)
        {
            return Some(cut);
        }
    }

    if *work < budget
        && !env.is_cancelled()
        && let Some(r_idx) = best_rescue
        && let Some(r_term) = steering.ints.get(r_idx)
    {
        *work = work.saturating_add(round_ops);
        let mut rescue_only = BTreeSet::new();
        rescue_only.insert(r_term.col);
        if let Some(exact_rescue) = transformed.complemented_cols(&rescue_only)
            && let Some(cut) = exact_rescue.round(env, bases, best_divisor, work)
        {
            return Some(cut);
        }
    }

    for &(_, fallback_divisor, fallback_rescue) in &candidates {
        if env.is_cancelled() || *work >= budget {
            break;
        }
        *work = work.saturating_add(round_ops);
        if let Some(r_idx) = fallback_rescue
            && let Some(r_term) = steering.ints.get(r_idx)
        {
            let mut rescue_only = BTreeSet::new();
            rescue_only.insert(r_term.col);
            if let Some(exact_rescue) = transformed.complemented_cols(&rescue_only)
                && let Some(cut) = exact_rescue.round(env, bases, fallback_divisor, work)
            {
                return Some(cut);
            }
        } else if let Some(cut) = transformed.round(env, bases, fallback_divisor, work) {
            return Some(cut);
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use milp_core::problem::{builder, column, constraint, objective};
    use milp_core::space::{node as space_node, validity};
    use milp_core::{clock, domain};
    use milp_model::kernel::{model, structure};

    use super::steering;
    use crate::env as separate;
    use crate::exact;
    use crate::families::mir;
    use crate::settings;

    #[test]
    fn mir_skips_single_int_zero_slack_exact_divisor_row() {
        let mut b = builder::Builder::new();
        let x = b.add_integer(0, 10).expect("x");
        b.add_linear_domain(
            vec![(x, 2)],
            domain::Range::AtMost(4),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("bound_row");
        b.add_level(
            objective::Sense::Minimize,
            [(x, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut det = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let st = structure::Structure::extract_from_model(&km, &mut det);
        let col_sides: Vec<_> = prob
            .columns()
            .iter()
            .map(|(_, c)| exact::BoundSides::from_column(c))
            .collect();
        let row_sides: Vec<_> = prob
            .constraints()
            .iter()
            .filter_map(|(_, c)| c.as_linear())
            .map(exact::BoundSides::from_linear_constraint)
            .collect();
        let point = vec![2.0_f64];
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let cfg = settings::CutSettings::default();
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        )
        .with_control(separate::PassControl::new(cfg, 5_000, None));

        let res = mir::separate(&env, separate::BaseSlices::new(&bases));
        assert!(res.cuts.is_empty());
    }

    #[test]
    fn mir_uses_derived_vub_index_when_structure_vubs_is_empty() {
        let mut b = builder::Builder::new();
        let y0 = b.add_binary().expect("y0");
        let x0 = b.add_continuous(0, 10).expect("x0");
        // x0 <= 4*y0 => derived VUB
        b.add_linear_domain(
            vec![(x0, 1), (y0, -4)],
            domain::Range::AtMost(0),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("vub");
        // x0 + 2*y0 >= 3 => -x0 - 2*y0 <= -3; eliminating x0 gives -6*y0 <= -3 => y0 >= 1
        b.add_linear_domain(
            vec![(x0, 1), (y0, 2)],
            domain::Range::AtLeast(3),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .expect("main");
        b.add_level(
            objective::Sense::Minimize,
            [(y0, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let st = structure::Structure::new();
        let col_sides: Vec<_> = prob
            .columns()
            .iter()
            .map(|(_, c)| exact::BoundSides::from_column(c))
            .collect();
        let row_sides: Vec<_> = prob
            .constraints()
            .iter()
            .filter_map(|(_, c)| c.as_linear())
            .map(exact::BoundSides::from_linear_constraint)
            .collect();
        let point = vec![0.5_f64, 2.0_f64];
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let derived = crate::vub::DerivedVubIndex::from_bases(
            &prob,
            &col_sides,
            prob.validity(),
            None,
            separate::BaseSlices::new(&bases),
        );
        let cfg = settings::CutSettings::default();
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        )
        .with_control(separate::PassControl::new(cfg, 10_000, None))
        .with_derived_vubs(&derived);

        let res = mir::separate(&env, separate::BaseSlices::new(&bases));
        assert!(
            !res.cuts.is_empty(),
            "MIR must separate violated inequality via DerivedVubIndex even when Structure::vubs is empty"
        );
    }

    #[test]
    fn mir_supports_complemented_negative_factor_vub_and_skips_unproven_vub() {
        let mut b = builder::Builder::new();
        let y_bad = b.add_binary().expect("y_bad");
        let y_good = b.add_binary().expect("y_good");
        let x = b.add_continuous(0, 100).expect("x");
        // Complemented VUB: x <= 4 * (1 - y_good) => x + 4*y_good <= 4 (factor = -4, offset = 4).
        b.add_linear_domain(
            vec![(x, 1), (y_good, 4)],
            domain::Range::AtMost(4),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("comp_vub");
        // x - 2*y_good >= 1 => -x + 2*y_good <= -1; substituting x <= -4*y_good + 4 gives 6*y_good <= 3 => y_good <= 0.
        b.add_linear_domain(
            vec![(x, 1), (y_good, -2)],
            domain::Range::AtLeast(1),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .expect("main");
        b.add_level(
            objective::Sense::Minimize,
            [(y_bad, 1), (y_good, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let mut st = structure::Structure::new();
        // Register an unbacked VUB on y_bad with tighter slack first, plus the backed negative-factor VUB on y_good.
        st.vubs.insert(structure::VubEntry {
            variable: x,
            binary: y_bad,
            factor: 10,
            offset: 0,
            validity: prob.validity(),
        });
        st.vubs.insert(structure::VubEntry {
            variable: x,
            binary: y_good,
            factor: -4,
            offset: 4,
            validity: prob.validity(),
        });
        let col_sides: Vec<_> = prob
            .columns()
            .iter()
            .map(|(_, c)| exact::BoundSides::from_column(c))
            .collect();
        let row_sides: Vec<_> = prob
            .constraints()
            .iter()
            .filter_map(|(_, c)| c.as_linear())
            .map(exact::BoundSides::from_linear_constraint)
            .collect();
        // At y_bad = 0.2, y_good = 0.5, x = 2.0: both VUBs have slack 0, y_bad < y_good so y_bad is tried first and fails find_vub_row_premise.
        let point = [0.2_f64, 0.5_f64, 2.0_f64];
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let cfg = settings::CutSettings::default();
        let env_vipr = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        )
        .with_control(separate::PassControl::new(cfg, 10_000, None))
        .with_certified(milp_model::policy::CertifiedMode::Vipr);

        let res_vipr = mir::separate(&env_vipr, separate::BaseSlices::new(&bases));
        assert!(
            !res_vipr.cuts.is_empty(),
            "MIR must fall through failed find_vub_row_premise on y_bad in VIPR mode and separate complemented VUB on y_good"
        );
        assert!(res_vipr.cuts.iter().any(|c| c.efficacy(&point) > 0.0));

        // Outside VIPR mode, non-VIPR fallback admits VUB entries without row premises too.
        let env_std = env_vipr.with_certified(milp_model::policy::CertifiedMode::Off);
        let res_std = mir::separate(&env_std, separate::BaseSlices::new(&bases));
        assert!(!res_std.cuts.is_empty());
    }

    #[test]
    fn mir_priority_iteration_scales_beyond_64_complements_and_bounds_on_budget() {
        for n_vars in [63_usize, 65, 80] {
            let mut b = builder::Builder::new();
            let mut cols = Vec::with_capacity(n_vars);
            for _ in 0..n_vars {
                cols.push(b.add_integer(0, 2).expect("col"));
            }
            let terms: Vec<_> = cols
                .iter()
                .enumerate()
                .map(|(i, &c)| {
                    if i + 1 == n_vars {
                        (c, 15_i64)
                    } else {
                        (c, 2_i64)
                    }
                })
                .collect();
            b.add_linear_domain(
                terms,
                domain::Range::AtMost(10),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("row");
            let first = *cols.first().expect("first");
            b.add_level(
                objective::Sense::Minimize,
                [(first, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .expect("obj");
            let prob = b.build().expect("prob");
            let km = model::Model::from_problem(&prob).expect("km");
            let mut det =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let st = structure::Structure::extract_from_model(&km, &mut det);
            let col_sides = exact::read_col_bound_sides(&prob);
            let row_sides = exact::read_row_bound_sides(&prob);
            let mut point = vec![0.01_f64; n_vars];
            let used = 2.0_f64 * 0.01_f64 * ((n_vars - 1) as f64);
            if let Some(last) = point.last_mut() {
                *last = (10.0_f64 - used) / 15.0_f64;
            }
            let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
            let cfg = settings::CutSettings::default();
            let env = separate::SeparationEnv::new(
                separate::ModelContext::new(&prob, &st),
                separate::RelaxationState::new(&col_sides, &row_sides, &point),
                separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
            )
            .with_control(separate::PassControl::new(cfg, 50_000, None));
            let res = mir::separate(&env, separate::BaseSlices::new(&bases));
            assert!(
                !res.cuts.is_empty(),
                "MIR must separate cleanly across n_vars={n_vars}"
            );

            // Tight budget stops smoothly without exceeding budget uncontrollably.
            let tight_env = env.with_control(separate::PassControl::new(cfg, 100, None));
            let tight_res = mir::separate(&tight_env, separate::BaseSlices::new(&bases));
            assert!(tight_res.work > 0);
        }
    }

    #[test]
    fn collect_candidate_divisors_includes_exact_sub_divisors_across_ladder() {
        for a in [2_i128, 4, 8, 12] {
            let x = column::Id::new(0);
            let transformed = super::transform::MirTransformed {
                integers: vec![exact::shifted::ShiftedIntVar {
                    col: x,
                    lower: Some(0),
                    upper: Some(10),
                    coeff: a,
                    shift: exact::Shift::Lower(0),
                    val: 0.5,
                }],
                slacks: Vec::new(),
                row_premises: Vec::new(),
                col_premises: Vec::new(),
                upper: 1,
                validity: validity::Validity::below(space_node::NodeId::new(0, 0)),
            };
            let divisors = steering::collect_candidate_divisors(&transformed);
            assert!(divisors.contains(&a));
            if a > 2 && a % 2 == 0 {
                assert!(divisors.contains(&(a / 2)), "missing {a}/2 in {divisors:?}");
            }
            if a > 4 && a % 4 == 0 {
                assert!(divisors.contains(&(a / 4)), "missing {a}/4 in {divisors:?}");
            }
        }
    }

    #[test]
    fn select_divisor_steering_deduplicates_scaled_divisors() {
        for a in [4_i128, 8, 12] {
            let mut b = builder::Builder::new();
            let x = b.add_integer(0, 10).expect("x");
            let y = b.add_integer(0, 10).expect("y");
            b.add_linear_domain(
                vec![
                    (x, i64::try_from(a).expect("a")),
                    (y, i64::try_from(a / 2).expect("half")),
                ],
                domain::Range::AtMost(5),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("row");
            b.add_level(
                objective::Sense::Minimize,
                [(x, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .expect("obj");
            let prob = b.build().expect("prob");
            let km = model::Model::from_problem(&prob).expect("km");
            let mut det =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let st = structure::Structure::extract_from_model(&km, &mut det);
            let col_sides = exact::read_col_bound_sides(&prob);
            let row_sides = exact::read_row_bound_sides(&prob);
            let point = vec![0.375_f64, 0.5_f64];
            let cfg = settings::CutSettings::default();
            let env = separate::SeparationEnv::new(
                separate::ModelContext::new(&prob, &st),
                separate::RelaxationState::new(&col_sides, &row_sides, &point),
                separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
            )
            .with_control(separate::PassControl::new(cfg, 50_000, None));

            let transformed = super::transform::MirTransformed {
                integers: vec![
                    exact::shifted::ShiftedIntVar {
                        col: x,
                        lower: Some(0),
                        upper: Some(10),
                        coeff: a,
                        shift: exact::Shift::Lower(0),
                        val: 0.375_f64,
                    },
                    exact::shifted::ShiftedIntVar {
                        col: y,
                        lower: Some(0),
                        upper: Some(10),
                        coeff: a / 2,
                        shift: exact::Shift::Lower(0),
                        val: 0.5_f64,
                    },
                ],
                slacks: Vec::new(),
                row_premises: Vec::new(),
                col_premises: Vec::new(),
                upper: 5,
                validity: prob.validity(),
            };
            let steering = super::steering::MirSteering::from_transformed(&transformed, &point)
                .expect("steering");
            let raw_divisors = steering::collect_candidate_divisors(&transformed);
            let mut expected_unique: BTreeSet<i128> = BTreeSet::new();
            for &d in &raw_divisors {
                for &m in &super::DIVISOR_SCALES {
                    expected_unique.insert(d * m);
                }
            }
            let total_pairs =
                u64::try_from(raw_divisors.len() * super::DIVISOR_SCALES.len()).expect("pairs");
            assert!(
                u64::try_from(expected_unique.len()).expect("uniq") < total_pairs,
                "expected overlapping divisor scales for a={a}"
            );

            let mut work = 0_u64;
            let scored = super::steering::select_divisor_steering(
                &env,
                &transformed,
                &steering,
                &super::DIVISOR_SCALES,
                &mut work,
                50_000,
            );
            let scored_divisors: BTreeSet<i128> = scored.iter().map(|&(_, d, _)| d).collect();
            assert_eq!(
                scored_divisors.len(),
                scored.len(),
                "duplicate divisor scored for a={a}: {scored:?}"
            );
            let unique_cnt = u64::try_from(expected_unique.len()).expect("uniq");
            let per_unique_max = u64::try_from(steering.ints.len().div_ceil(4).max(1))
                .expect("ops")
                + u64::try_from(steering.ints.len()).expect("rescue")
                + 1;
            assert!(work > 0 && work <= unique_cnt * per_unique_max);
        }
    }

    #[test]
    fn mir_failure_gated_vlb_rescues_unbounded_continuous_and_preserves_primary_zero_drift() {
        // Part 1: Unbounded continuous `x` with `coeff < 0` is discarded by primary
        // `from_base_with_mode`, then rescued via `from_base_with_vlb` across scales and
        // both uncomplemented (`factor > 0`) and complemented (`factor < 0`) VLBs.
        for factor_mag in [3_i64, 5] {
            for complemented in [false, true] {
                let mut b = builder::Builder::new();
                let y = b.add_binary().expect("y");
                let x = b
                    .add_column(
                        column::Column::sided(
                            column::Side::Free,
                            column::Side::Free,
                            column::Integrality::Continuous,
                        )
                        .expect("x"),
                    )
                    .expect("x_col");
                let vlb_terms = if complemented {
                    vec![(x, 1), (y, factor_mag)]
                } else {
                    vec![(x, 1), (y, -factor_mag)]
                };
                let vlb_rhs = if complemented { factor_mag + 2 } else { 2 };
                b.add_linear_domain(
                    vlb_terms,
                    domain::Range::AtLeast(vlb_rhs),
                    constraint::Origin::Model(constraint::Tag::new(0)),
                )
                .expect("vlb");
                // Main row: `(factor_mag + 2)*y - x <= -1` (uncomplemented) or
                // `-(factor_mag + 2)*y - x <= -(factor_mag + 3)` (complemented) so
                // substituting `x` yields `2*y - s_vlb <= 1` (or `-2*y - s_vlb <= -1`).
                let (main_y_coeff, main_rhs) = if complemented {
                    (-(factor_mag + 2), -(factor_mag + 3))
                } else {
                    (factor_mag + 2, -1)
                };
                b.add_linear_domain(
                    vec![(y, main_y_coeff), (x, -1)],
                    domain::Range::AtMost(main_rhs),
                    constraint::Origin::Model(constraint::Tag::new(1)),
                )
                .expect("main");
                b.add_level(
                    objective::Sense::Minimize,
                    [(y, 1)],
                    0_i64,
                    objective::HoldRule::exact(),
                )
                .expect("obj");
                let prob = b.build().expect("prob");
                let st = structure::Structure::new();
                let col_sides = exact::read_col_bound_sides(&prob);
                let row_sides = exact::read_row_bound_sides(&prob);
                let x_pt = 0.5_f64 * (factor_mag as f64) + 2.0_f64;
                let point = [0.5_f64, x_pt];
                let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
                let derived = crate::vub::DerivedVubIndex::from_bases(
                    &prob,
                    &col_sides,
                    prob.validity(),
                    None,
                    separate::BaseSlices::new(&bases),
                );
                let cfg = settings::CutSettings::default();
                let env = separate::SeparationEnv::new(
                    separate::ModelContext::new(&prob, &st),
                    separate::RelaxationState::new(&col_sides, &row_sides, &point),
                    separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
                )
                .with_control(separate::PassControl::new(cfg, 10_000, None))
                .with_derived_vubs(&derived);

                let main_base = bases
                    .iter()
                    .find(|base| {
                        base.derivation
                            .terms()
                            .any(|(c, a)| c == y && a == i128::from(main_y_coeff))
                    })
                    .expect("main base");
                assert!(
                    super::transform::MirTransformed::from_base_with_mode(
                        &env,
                        separate::BaseSlices::new(&bases),
                        main_base,
                        super::transform::PremiseMode::Exact,
                    )
                    .is_none(),
                    "primary from_base_with_mode must stay unchanged and return None"
                );

                let res = mir::separate(&env, separate::BaseSlices::new(&bases));
                assert!(
                    !res.cuts.is_empty(),
                    "VLB rescue must separate cut for factor={factor_mag}, complemented={complemented}"
                );
                assert!(
                    res.cuts.iter().any(|c| c.efficacy(&point) > 1e-4),
                    "expected violated VLB-rescued MIR cut"
                );
                for y_val in [0_i128, 1] {
                    let x_vlb = if complemented {
                        i128::from(factor_mag) * (1 - y_val) + 2
                    } else {
                        i128::from(factor_mag) * y_val + 2
                    };
                    let x_main = i128::from(main_y_coeff) * y_val - i128::from(main_rhs);
                    let x_min = x_vlb.max(x_main);
                    for x_val in [x_min, x_min + 3] {
                        let feas = [y_val, x_val];
                        for c in &res.cuts {
                            let lhs: i128 = c
                                .terms()
                                .iter()
                                .filter_map(|&(col, a)| {
                                    feas.get(col.slot()).map(|&v| i128::from(a) * v)
                                })
                                .sum();
                            assert!(
                                lhs <= i128::from(c.upper()),
                                "VLB-rescued cut invalid at y={y_val}, x={x_val}"
                            );
                        }
                    }
                }
            }
        }

        // Part 2: Primary-transformed row with static bound keeps exact 0 DetClock/work drift
        // even when a strictly tighter VLB exists.
        let mut b = builder::Builder::new();
        let y = b.add_binary().expect("y");
        let x = b.add_continuous(0, 100).expect("x");
        b.add_linear_domain(
            vec![(x, 1), (y, -10)],
            domain::Range::AtLeast(0),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("vlb");
        b.add_linear_domain(
            vec![(y, 12), (x, -1)],
            domain::Range::AtMost(1),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .expect("main");
        b.add_level(
            objective::Sense::Minimize,
            [(y, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let st = structure::Structure::new();
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let point = [0.5_f64, 5.0_f64];
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let with_vlbs = crate::vub::DerivedVubIndex::from_bases(
            &prob,
            &col_sides,
            prob.validity(),
            None,
            separate::BaseSlices::new(&bases),
        );
        let without_vlbs = crate::vub::DerivedVubIndex::default();
        let cfg = settings::CutSettings::default();
        let base_env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        )
        .with_control(separate::PassControl::new(cfg, 10_000, None));
        let res_with = mir::separate(
            &base_env.with_derived_vubs(&with_vlbs),
            separate::BaseSlices::new(&bases),
        );
        let res_without = mir::separate(
            &base_env.with_derived_vubs(&without_vlbs),
            separate::BaseSlices::new(&bases),
        );
        assert_eq!(res_with.cuts, res_without.cuts);
        assert_eq!(res_with.work, res_without.work);
    }

    #[test]
    fn vub_substitution_upper_overflow_fails_instead_of_dropping_term() {
        let mut b = builder::Builder::new();
        let y = b.add_binary().expect("y");
        let x = b.add_continuous(0, 10).expect("x");
        b.add_level(
            objective::Sense::Minimize,
            [(y, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let mut st = structure::Structure::new();
        st.vubs.insert(structure::VubEntry {
            variable: x,
            binary: y,
            factor: 1,
            offset: 2,
            validity: prob.validity(),
        });
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        // `upper = i128::MIN` with `coeff = 1, offset = 2`: `off_delta = 2` succeeds,
        // yet `upper.checked_sub(2)` overflows `i128` and must fail instead of dropping `x`.
        let deriv = exact::Derivation::raw_exact(vec![(x, 1)], i128::MIN).expect("deriv");
        let base = separate::BaseInequality::new(deriv, Vec::new(), prob.validity());
        let point = [0.5_f64, 1.0_f64];
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        );
        let transformed = super::transform::MirTransformed::from_base_with_mode(
            &env,
            separate::BaseSlices::new(std::slice::from_ref(&base)),
            &base,
            super::transform::PremiseMode::Exact,
        );
        assert!(
            transformed.is_none(),
            "overflow during VUB offset subtraction must reject instead of dropping the column"
        );
    }
}
