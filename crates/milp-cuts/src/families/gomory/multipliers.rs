//! Exact integer tableau row aggregation and Gomory Mixed-Integer cut derivation from multipliers.

mod trial;

use std::collections::BTreeMap;

use milp_core::problem::column;
use milp_core::space::{node as space_node, validity};
use milp_core::util;

use super::tableau as gomory_tableau;
use crate::{env as separate, exact, settings};

const CHECK_STRIDE: u64 = 64;

fn candidate_raw_terms(
    ctx: &gomory_tableau::GomoryContext<'_>,
    multipliers: &[(gomory_tableau::TableauRowOrigin, i64)],
) -> u64 {
    let mut raw_terms = 0_u64;
    for &(origin, _) in multipliers {
        raw_terms =
            raw_terms.saturating_add(util::sat_u64(gomory_tableau::row_term_count(ctx, origin)));
    }
    raw_terms
}

pub(super) fn check_step(
    ctx: &gomory_tableau::GomoryContext<'_>,
    meter: &mut super::GomoryMeter<'_>,
    pending: &mut u64,
) -> bool {
    if *pending > 0 {
        meter.charge(*pending);
        *pending = 0;
    }
    ctx.env.is_cancelled() || meter.is_expired()
}

pub(super) fn derive_gmi_cut_from_multipliers(
    ctx: &gomory_tableau::GomoryContext<'_>,
    cand: super::CandidateRow,
    multipliers: Vec<(gomory_tableau::TableauRowOrigin, i64)>,
    bound_sides: &[exact::BoundSides],
    meter: &mut super::GomoryMeter<'_>,
) -> super::DeriveOutcome {
    if ctx.env.is_cancelled() || meter.is_expired() {
        return super::DeriveOutcome::Stopped;
    }
    // Exact linear-scan floor: aggregation charges at least one op per input term, so a
    // candidate with more raw terms than the entire pass budget can never finish inside it.
    // Skipping only impossible outlier candidates lets cheap rows run in mixed-density models
    // without prematurely dropping valid wide-row cuts.
    let raw_terms = candidate_raw_terms(ctx, &multipliers);
    if !meter.fits_pass_budget(raw_terms) {
        return super::DeriveOutcome::SkippedBudget;
    }

    let cfg = ctx.env.control.settings.gomory;
    let mut terms: BTreeMap<gomory_tableau::TableauVar, i128> = BTreeMap::new();
    let mut activities: BTreeMap<
        gomory_tableau::TableauRowOrigin,
        gomory_tableau::RowActivityInfo<'_>,
    > = BTreeMap::new();
    let mut joined_validity = match cfg.scope {
        // Model-wide bounds hold everywhere, but the claim never leaves the scope it was made in.
        settings::GomoryScope::Level => ctx.env.scope.validity,
        settings::GomoryScope::Node => {
            if let Some(node) = ctx.env.scope.lineage.and_then(space_node::Lineage::node) {
                let Some(val) = separate::join_validity(
                    ctx.env.scope.validity,
                    validity::Validity::below(node),
                    ctx.env.scope.lineage,
                ) else {
                    return super::DeriveOutcome::NoCut;
                };
                val
            } else {
                ctx.env.scope.validity
            }
        }
    };
    let effective_lineage = if cfg.scope == settings::GomoryScope::Level {
        None
    } else {
        ctx.env.scope.lineage
    };

    let mut pending = 0_u64;
    let agg_res: Result<_, super::DeriveOutcome> = (|| {
        let mut merged_inputs = 0_usize;
        let mut charged_merge = 0_u64;
        for &(origin, mult) in &multipliers {
            if check_step(ctx, meter, &mut pending) {
                return Err(super::DeriveOutcome::Stopped);
            }
            let info = gomory_tableau::read_row_activity(ctx, origin)
                .ok_or(super::DeriveOutcome::NoCut)?;
            merged_inputs = merged_inputs
                .saturating_add(info.terms.len())
                .saturating_add(1);
            joined_validity =
                separate::join_validity(joined_validity, info.validity, effective_lineage)
                    .ok_or(super::DeriveOutcome::NoCut)?;
            let m128 = i128::from(mult);
            info.terms.try_for_each(|col, coeff| {
                let entry = terms
                    .entry(gomory_tableau::TableauVar::Column(col))
                    .or_insert(0);
                *entry = entry
                    .checked_add(
                        m128.checked_mul(i128::from(coeff))
                            .ok_or(super::DeriveOutcome::NoCut)?,
                    )
                    .ok_or(super::DeriveOutcome::NoCut)?;
                pending = pending.saturating_add(1);
                if pending >= CHECK_STRIDE && check_step(ctx, meter, &mut pending) {
                    return Err(super::DeriveOutcome::Stopped);
                }
                Ok(())
            })?;
            let row_var = match origin {
                gomory_tableau::TableauRowOrigin::Problem(id) => {
                    gomory_tableau::TableauVar::ProblemRow(id)
                }
                gomory_tableau::TableauRowOrigin::Cut(rref) => {
                    gomory_tableau::TableauVar::CutRow(rref)
                }
            };
            let entry = terms.entry(row_var).or_insert(0);
            *entry = entry
                .checked_sub(
                    m128.checked_mul(i128::from(info.divisor))
                        .ok_or(super::DeriveOutcome::NoCut)?,
                )
                .ok_or(super::DeriveOutcome::NoCut)?;
            activities.insert(origin, info);
            // Charge the incremental ordered-map merge delta per row so StopFrame aborts promptly.
            let next_merge = exact::merge_ops(merged_inputs);
            pending = pending.saturating_add(next_merge.saturating_sub(charged_merge));
            charged_merge = next_merge;
        }
        if check_step(ctx, meter, &mut pending) {
            return Err(super::DeriveOutcome::Stopped);
        }
        Ok(())
    })();
    meter.charge(pending);
    pending = 0;
    if let Err(stop) = agg_res {
        return stop;
    }
    terms.retain(|_, v| *v != 0);

    let own_coeff = terms.get(&cand.var).copied().unwrap_or(0);
    if own_coeff == 0 {
        return super::DeriveOutcome::NoCut;
    }
    let Some(divisor) = own_coeff.checked_abs() else {
        return super::DeriveOutcome::NoCut;
    };
    let sign = own_coeff.signum();

    let mut bound_terms: BTreeMap<gomory_tableau::TableauVar, (i128, exact::Shift)> =
        BTreeMap::new();
    let mut vub_int_deltas: BTreeMap<column::Id, i128> = BTreeMap::new();
    let mut vub_slacks: Vec<trial::VubSlackTerm> = Vec::new();
    let mut upper = 0_i128;

    let shift_res: Result<_, super::DeriveOutcome> = (|| {
        for (&var, &coeff) in &terms {
            let row_extra = match var {
                gomory_tableau::TableauVar::ProblemRow(cid) => activities
                    .get(&gomory_tableau::TableauRowOrigin::Problem(cid))
                    .map_or(0, |a| a.terms.len()),
                gomory_tableau::TableauVar::Column(_) | gomory_tableau::TableauVar::CutRow(_) => 0,
            };
            pending = pending.saturating_add(1_u64.saturating_add(util::sat_u64(row_extra)));
            if pending >= CHECK_STRIDE && check_step(ctx, meter, &mut pending) {
                return Err(super::DeriveOutcome::Stopped);
            }
            let signed_coeff = coeff.checked_mul(sign).ok_or(super::DeriveOutcome::NoCut)?;
            let shift_choice = gomory_tableau::determine_var_shift(
                ctx,
                &activities,
                var,
                cand.var,
                super::BOUND_MAGNITUDE_LIMIT,
            )
            .ok_or(super::DeriveOutcome::NoCut)?;
            match shift_choice {
                gomory_tableau::VarShift::Bound(shift) => {
                    bound_terms.insert(var, (signed_coeff, shift));
                }
                gomory_tableau::VarShift::Vub(sub) => {
                    joined_validity =
                        separate::join_validity(joined_validity, sub.validity, effective_lineage)
                            .ok_or(super::DeriveOutcome::NoCut)?;
                    upper = upper
                        .checked_sub(
                            signed_coeff
                                .checked_mul(sub.vub.offset)
                                .ok_or(super::DeriveOutcome::NoCut)?,
                        )
                        .ok_or(super::DeriveOutcome::NoCut)?;
                    let bin_delta = signed_coeff
                        .checked_mul(sub.vub.factor)
                        .ok_or(super::DeriveOutcome::NoCut)?;
                    let entry = vub_int_deltas.entry(sub.vub.binary).or_insert(0);
                    *entry = entry
                        .checked_add(bin_delta)
                        .ok_or(super::DeriveOutcome::NoCut)?;
                    vub_slacks.push(trial::VubSlackTerm {
                        col: sub.col,
                        kind: sub.kind,
                        vub: sub.vub,
                        signed_coeff,
                        row_premises: sub.row_premises,
                        col_premises: sub.col_premises,
                    });
                }
            }
        }
        if check_step(ctx, meter, &mut pending) {
            return Err(super::DeriveOutcome::Stopped);
        }
        Ok(())
    })();
    meter.charge(pending);
    if let Err(stop) = shift_res {
        return stop;
    }

    for (bin_col, delta) in vub_int_deltas {
        let key = gomory_tableau::TableauVar::Column(bin_col);
        if let Some((coeff_ref, _)) = bound_terms.get_mut(&key) {
            let Some(sum) = coeff_ref.checked_add(delta) else {
                return super::DeriveOutcome::NoCut;
            };
            *coeff_ref = sum;
        } else {
            let Some(shift) = gomory_tableau::determine_bound_shift(
                ctx,
                &activities,
                key,
                super::BOUND_MAGNITUDE_LIMIT,
            ) else {
                return super::DeriveOutcome::NoCut;
            };
            bound_terms.insert(key, (delta, shift));
        }
    }

    let mut shifted_terms = Vec::with_capacity(bound_terms.len());
    for (var, (signed_coeff, shift)) in bound_terms {
        let Some((s_coeff, constant)) = shift.apply(signed_coeff) else {
            return super::DeriveOutcome::NoCut;
        };
        let Some(next_upper) = upper.checked_sub(constant) else {
            return super::DeriveOutcome::NoCut;
        };
        upper = next_upper;
        shifted_terms.push((var, s_coeff, shift));
    }

    trial::search_best_k_cut(
        ctx,
        trial::TrialInputs {
            multipliers: &multipliers,
            activities: &activities,
            shifted_terms: &shifted_terms,
            vub_slacks: &vub_slacks,
            bound_sides,
            upper,
            divisor,
            sign,
            joined_validity,
        },
        meter,
    )
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use milp_core::problem::{builder, column, constraint, objective};
    use milp_core::{clock, domain};
    use milp_model::kernel::{cut_proof, model, structure};
    use milp_model::lp_bridge::basis;
    use milp_model::policy;

    use crate::env as separate;
    use crate::families::gomory;
    use crate::families::gomory::tableau as gomory_tableau;
    use crate::{exact, settings};

    #[test]
    fn finalize_repaired_vipr_preserves_divisor_and_round_mode_when_rem_comp_unscaled() {
        // 5*x0 + 500*x1 + 2*x2 <= 6, x in [0, 10] integer.
        // For k = 1, divisor = 5, rhs = 6 => q0 = 1, r0 = 1, rem_comp = 4.
        // MIR terms are 4*x0 + 400*x1 + 1*x2 <= 4 (unscale_rem_comp leaves terms scaled since 1 % 4 != 0).
        // With max_range = 100, finalize_repaired relaxes x2 >= 0 to 4*x0 + 400*x1 <= 4,
        // GCD-reduces by 4 to x0 + 100*x1 <= 1 with CombinedProof.divisor = 5 * 4 = 20,
        // rows = [(r0, 4)], and RoundMode::IntegerRounded.
        let mut b = builder::Builder::new();
        let x0 = b.add_integer(0, 10).expect("x0");
        let x1 = b.add_integer(0, 10).expect("x1");
        let x2 = b.add_integer(0, 10).expect("x2");
        let r0 = b
            .add_linear_domain(
                vec![(x0, 5), (x1, 500), (x2, 2)],
                domain::Range::AtMost(6),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("r0");
        b.add_level(
            objective::Sense::Maximize,
            [(x0, 1), (x1, 1), (x2, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let st = structure::Structure::extract_from_model(&km, &mut clk);
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let point = [0.2_f64, 0.01_f64, 0.0_f64];
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        )
        .with_certified(policy::CertifiedMode::Vipr);
        let col_statuses = [
            Some(basis::BasisStatus::Basic),
            Some(basis::BasisStatus::Lower),
            Some(basis::BasisStatus::Lower),
        ];
        let row_statuses = [Some(basis::BasisStatus::Upper)];
        let active_cuts = BTreeMap::new();
        let ctx = gomory_tableau::GomoryContext {
            env: &env,
            statuses: gomory_tableau::TableauStatuses {
                active_cuts: &active_cuts,
                col_statuses: &col_statuses,
                row_statuses: &row_statuses,
            },
            limits: gomory_tableau::GomoryLimits {
                away_rhs: 0.01,
                min_eff: 0.0,
                max_support: 10,
                max_range: 100,
            },
        };
        let cand = gomory::CandidateRow {
            position_slot: 0,
            var: gomory_tableau::TableauVar::Column(x0),
            score: 0.2,
        };
        let mut meter = gomory::GomoryMeter::new(u64::MAX, None);
        let cut = match super::derive_gmi_cut_from_multipliers(
            &ctx,
            cand,
            vec![(gomory_tableau::TableauRowOrigin::Problem(r0), 1)],
            &col_sides,
            &mut meter,
        ) {
            gomory::DeriveOutcome::Cut(c) => c,
            _ => panic!("VIPR must accept repaired GMI cut with rem_comp > 1 && !unscaled"),
        };

        assert_eq!(cut.terms(), &[(x0, 1), (x1, 100)]);
        assert_eq!(cut.upper(), 1);
        assert!(matches!(
            &cut.proof().evidence,
            cut_proof::ProofEvidence::Combined(_)
        ));
        if let cut_proof::ProofEvidence::Combined(comb) = &cut.proof().evidence {
            assert_eq!(comb.divisor, 20);
            assert_eq!(comb.round, cut_proof::RoundMode::IntegerRounded);
            assert_eq!(
                comb.rows,
                vec![(
                    cut_proof::RowPremise::problem(r0, domain::Side::Upper, 1, 6),
                    4
                )]
            );
            let terms_i128: Vec<(column::Id, i128)> = cut
                .terms()
                .iter()
                .map(|&(c, v)| (c, i128::from(v)))
                .collect();
            assert!(exact::coarsen::is_combined_proof_certifiable(
                &prob,
                &col_sides,
                cut.proof().validity(),
                &terms_i128,
                i128::from(cut.upper()),
                comb,
            ));
            // Double-counting rem_comp in the divisor (5 * 4 * 4 = 80) must fail exact verification.
            let mut wrong_div = comb.clone();
            wrong_div.divisor = 80;
            assert!(!exact::coarsen::is_combined_proof_certifiable(
                &prob,
                &col_sides,
                cut.proof().validity(),
                &terms_i128,
                i128::from(cut.upper()),
                &wrong_div,
            ));
        }
    }

    #[test]
    fn over_dense_cut_stops_the_scaling_trials() {
        // x0 + x1 + x2 <= 1.5 scaled by 2: both unit factors round it to a cut on all three columns.
        let mut b = builder::Builder::new();
        let xs: [_; 3] = std::array::from_fn(|_| b.add_integer(0, 10).expect("int"));
        let r0 = b
            .add_linear_domain(
                xs.iter().map(|&c| (c, 2)).collect(),
                domain::Range::AtMost(3),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("r0");
        b.objective(xs.iter().map(|&c| (c, 1)).collect())
            .expect("obj");
        let prob = b.build().expect("prob");
        let st = structure::Structure::new();
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &[0.5; 3]),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        );
        let derive = |max_support: usize| {
            let ctx = gomory_tableau::GomoryContext {
                env: &env,
                statuses: gomory_tableau::TableauStatuses {
                    active_cuts: &BTreeMap::new(),
                    col_statuses: &[Some(basis::BasisStatus::Basic); 3],
                    row_statuses: &[Some(basis::BasisStatus::Upper)],
                },
                limits: gomory_tableau::GomoryLimits {
                    away_rhs: 0.01,
                    min_eff: 0.0,
                    max_support,
                    max_range: 100,
                },
            };
            let cand = gomory::CandidateRow {
                position_slot: 0,
                var: gomory_tableau::TableauVar::Column(xs[0]),
                score: 0.5,
            };
            let mut meter = gomory::GomoryMeter::new(u64::MAX, None);
            let row = vec![(gomory_tableau::TableauRowOrigin::Problem(r0), 1)];
            let out =
                super::derive_gmi_cut_from_multipliers(&ctx, cand, row, &col_sides, &mut meter);
            (matches!(out, gomory::DeriveOutcome::Cut(_)), meter.work)
        };
        let (accepted, two_trials) = derive(3);
        let (over_dense, one_trial) = derive(2);
        assert!(accepted && !over_dense);
        assert!(one_trial < two_trials, "{one_trial} >= {two_trials}");
    }

    #[test]
    fn rounded_to_zero_col_premise_scales_by_rem_comp_and_cancels() {
        use milp_core::space::{node as space_node, validity};

        // 3*x0 + 1*x1 <= 5, x0 in [0, 10] int, x1 in [0, 10] int globally, locally x1 >= 1.
        // Shifting x1 = 1 + s1 gives 3*x0 + s1 <= 4.
        // With divisor = 3, k = 1: q0 = 1, r0 = 1, rem_comp = 2.
        // x0: s=3 -> rounded = 2. s1: s=1 -> rounded = 0 (non-global lower bound x1 >= 1).
        // With rem_comp scaling on col_premises: rows=[(r0, 2)], cols=[(x1>=1, 2), (x0>=0, 2)],
        // terms=[(x0, 2)], rhs=2 -> unscale_rem_comp divides all four by 2 to x0 <= 1!
        let mut b = builder::Builder::new();
        let x0 = b.add_integer(0, 10).expect("x0");
        let x1 = b.add_integer(0, 10).expect("x1");
        let r0 = b
            .add_linear_domain(
                vec![(x0, 3), (x1, 1)],
                domain::Range::AtMost(5),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("r0");
        b.add_level(
            objective::Sense::Maximize,
            [(x0, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let st = structure::Structure::extract_from_model(&km, &mut clk);
        let mut col_sides = exact::read_col_bound_sides(&prob);
        if let Some(slot) = col_sides.get_mut(x1.slot()) {
            *slot = exact::BoundSides::new(
                domain::Bounds::new(1, 10).expect("x1 bounds"),
                exact::SideAuthority::Exact,
                exact::SideAuthority::Exact,
            );
        }
        let row_sides = exact::read_row_bound_sides(&prob);
        let point = [1.3_f64, 1.0_f64];
        let root_id = space_node::NodeId::new(0, 0);
        let child_id = space_node::NodeId::new(0, 1);
        let local_val = validity::Validity::below(child_id);
        let root_lin = space_node::Lineage::root(root_id);
        let lineage = space_node::Lineage::below(&root_lin, child_id);
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(local_val, objective::LevelId::new(0))
                .with_lineage(Some(&lineage)),
        );
        let col_statuses = [
            Some(basis::BasisStatus::Basic),
            Some(basis::BasisStatus::Lower),
        ];
        let row_statuses = [Some(basis::BasisStatus::Upper)];
        let active_cuts = BTreeMap::new();
        let ctx = gomory_tableau::GomoryContext {
            env: &env,
            statuses: gomory_tableau::TableauStatuses {
                active_cuts: &active_cuts,
                col_statuses: &col_statuses,
                row_statuses: &row_statuses,
            },
            limits: gomory_tableau::GomoryLimits {
                away_rhs: 0.01,
                min_eff: 0.0,
                max_support: 10,
                max_range: 100,
            },
        };
        let cand = gomory::CandidateRow {
            position_slot: 0,
            var: gomory_tableau::TableauVar::Column(x0),
            score: 0.3,
        };
        let mut meter = gomory::GomoryMeter::new(u64::MAX, None);
        let cut = match super::derive_gmi_cut_from_multipliers(
            &ctx,
            cand,
            vec![(gomory_tableau::TableauRowOrigin::Problem(r0), 1)],
            &col_sides,
            &mut meter,
        ) {
            gomory::DeriveOutcome::Cut(c) => c,
            _ => panic!("GMI cut must be derived"),
        };
        // unscale_rem_comp must have cancelled rem_comp = 2 cleanly.
        assert_eq!(cut.terms(), &[(x0, 1)]);
        assert_eq!(cut.upper(), 1);
        let cut_proof::ProofEvidence::Combined(comb) = &cut.proof().evidence else {
            panic!("expected combined proof");
        };
        assert_eq!(
            comb.rows,
            vec![(
                cut_proof::RowPremise::problem(r0, domain::Side::Upper, 1, 5),
                1
            )]
        );
        assert!(
            comb.columns
                .contains(&(cut_proof::ColumnPremise::new(x1, domain::Side::Lower, 1), 1))
        );

        // Model-wide premises must not lift the cut out of the node scope it was separated in.
        let mut cfg = settings::CutSettings::default();
        cfg.gomory.scope = settings::GomoryScope::Level;
        let level_env = env.with_control(separate::PassControl::new(cfg, u64::MAX, None));
        let level_ctx = gomory_tableau::GomoryContext {
            env: &level_env,
            ..ctx
        };
        let gomory::DeriveOutcome::Cut(level_cut) = super::derive_gmi_cut_from_multipliers(
            &level_ctx,
            cand,
            vec![(gomory_tableau::TableauRowOrigin::Problem(r0), 1)],
            &exact::read_col_bound_sides(&prob),
            &mut meter,
        ) else {
            panic!("level-scoped GMI cut must be derived");
        };
        assert_eq!(level_cut.validity(), local_val);
    }

    #[test]
    fn gomory_mixed_integer_vub_is_uncertified_and_skipped_under_vipr() {
        // x continuous [0, 10], y binary, z integer [0, 10].
        // r_vub:  x - 3*y <= 0 (x <= 3*y).
        // r_main: x + 3*z <= 4.
        // With z basic (z != y), divisor = 3, k = 1, upper = 4 => q0 = 1, r0 = 1, rem_comp = 2.
        // Substituting x = 3*y - s_vub gives 3*y + 3*z - s_vub <= 4, scaled_s = -1, rounded_s = -1 != 0.
        // Expected cut: x - y + 2*z <= 2 (mixed integer, divisor = 3 > 1).
        // In non-VIPR mode it must NOT emit CombinedProof { round: Exact, divisor > 1 }.
        // In VIPR mode it must return None.
        let mut b = builder::Builder::new();
        let x = b.add_continuous(0, 10).expect("x");
        let y = b.add_binary().expect("y");
        let z = b.add_integer(0, 10).expect("z");
        let _r_vub = b
            .add_linear_domain(
                vec![(x, 1), (y, -3)],
                domain::Range::AtMost(0),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("r_vub");
        let r_main = b
            .add_linear_domain(
                vec![(x, 1), (z, 3)],
                domain::Range::AtMost(4),
                constraint::Origin::Model(constraint::Tag::new(1)),
            )
            .expect("r_main");
        b.add_level(
            objective::Sense::Maximize,
            [(x, 1), (y, 1), (z, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let st = structure::Structure::extract_from_model(&km, &mut clk);
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let point = [1.5_f64, 0.5_f64, 5.0 / 6.0];
        let col_statuses = [
            Some(basis::BasisStatus::Basic),
            Some(basis::BasisStatus::Basic),
            Some(basis::BasisStatus::Basic),
        ];
        let row_statuses = [
            Some(basis::BasisStatus::Upper),
            Some(basis::BasisStatus::Upper),
        ];
        let active_cuts = BTreeMap::new();

        let off_env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        );
        let off_ctx = gomory_tableau::GomoryContext {
            env: &off_env,
            statuses: gomory_tableau::TableauStatuses {
                active_cuts: &active_cuts,
                col_statuses: &col_statuses,
                row_statuses: &row_statuses,
            },
            limits: gomory_tableau::GomoryLimits {
                away_rhs: 0.01,
                min_eff: 0.0,
                max_support: 10,
                max_range: 100,
            },
        };
        let cand = gomory::CandidateRow {
            position_slot: 0,
            var: gomory_tableau::TableauVar::Column(z),
            score: 1.0 / 6.0,
        };
        let mut meter = gomory::GomoryMeter::new(u64::MAX, None);
        let cut = match super::derive_gmi_cut_from_multipliers(
            &off_ctx,
            cand,
            vec![(gomory_tableau::TableauRowOrigin::Problem(r_main), 1)],
            &col_sides,
            &mut meter,
        ) {
            gomory::DeriveOutcome::Cut(c) => c,
            _ => panic!("mixed-integer GMI cut"),
        };
        assert!(matches!(
            &cut.proof().evidence,
            cut_proof::ProofEvidence::Uncertified
        ));
        assert!(
            !matches!(
                &cut.proof().evidence,
                cut_proof::ProofEvidence::Combined(comb)
                    if comb.round == cut_proof::RoundMode::Exact && comb.divisor > 1
            ),
            "mixed-integer GMI cut must not claim RoundMode::Exact with divisor > 1: {:?}",
            cut.proof().evidence
        );

        let vipr_env = off_env.with_certified(policy::CertifiedMode::Vipr);
        let vipr_ctx = gomory_tableau::GomoryContext {
            env: &vipr_env,
            statuses: gomory_tableau::TableauStatuses {
                active_cuts: &active_cuts,
                col_statuses: &col_statuses,
                row_statuses: &row_statuses,
            },
            limits: gomory_tableau::GomoryLimits {
                away_rhs: 0.01,
                min_eff: 0.0,
                max_support: 10,
                max_range: 100,
            },
        };
        let mut vipr_meter = gomory::GomoryMeter::new(u64::MAX, None);
        assert!(matches!(
            super::derive_gmi_cut_from_multipliers(
                &vipr_ctx,
                cand,
                vec![(gomory_tableau::TableauRowOrigin::Problem(r_main), 1)],
                &col_sides,
                &mut vipr_meter,
            ),
            gomory::DeriveOutcome::NoCut
        ));
    }

    #[test]
    fn gomory_nonzero_rounded_s_records_vub_row_premise_scaled_by_r0() {
        // x continuous [0, 10], y binary, z integer [0, 10].
        // r_vub:    x - 3*y <= 0   (x <= 3*y).
        // r_cancel: x + 3*z >= 4   (Lower bound).
        // With z basic, divisor = 3, mult = 1, sign = 1, k = 1, upper = 4 => q0 = 1, r0 = 1, rem_comp = 2.
        // x is VUB-substituted (x = 3*y - s_vub) with rounded_s = -1 != 0.
        // s_row (Shift::Lower(4)) also gets rounded = -1, restoring -x - 3*z so continuous x cancels!
        // Final cut: -y - z <= -2 (y + z >= 2) with exact CombinedProof:
        //   1 * (r_cancel: Lower, 4) + 1 * (r_vub: Upper, 0), divisor = 3, IntegerRounded.
        let mut b = builder::Builder::new();
        let x = b.add_continuous(0, 10).expect("x");
        let y = b.add_binary().expect("y");
        let z = b.add_integer(0, 10).expect("z");
        let r_vub = b
            .add_linear_domain(
                vec![(x, 1), (y, -3)],
                domain::Range::AtMost(0),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("r_vub");
        let r_cancel = b
            .add_linear_domain(
                vec![(x, 1), (z, 3)],
                domain::Range::AtLeast(4),
                constraint::Origin::Model(constraint::Tag::new(1)),
            )
            .expect("r_cancel");
        b.add_level(
            objective::Sense::Minimize,
            [(y, 1), (z, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let derived = crate::vub::DerivedVubIndex::from_bases(
            &prob,
            &col_sides,
            prob.validity(),
            None,
            separate::BaseSlices::new(&bases),
        );
        let st = structure::Structure::new();
        let point = [1.5_f64, 0.5_f64, 5.0 / 6.0];
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        )
        .with_derived_vubs(&derived)
        .with_certified(policy::CertifiedMode::Vipr);
        let col_statuses = [
            Some(basis::BasisStatus::Basic),
            Some(basis::BasisStatus::Basic),
            Some(basis::BasisStatus::Basic),
        ];
        let row_statuses = [
            Some(basis::BasisStatus::Upper),
            Some(basis::BasisStatus::Lower),
        ];
        let active_cuts = BTreeMap::new();
        let ctx = gomory_tableau::GomoryContext {
            env: &env,
            statuses: gomory_tableau::TableauStatuses {
                active_cuts: &active_cuts,
                col_statuses: &col_statuses,
                row_statuses: &row_statuses,
            },
            limits: gomory_tableau::GomoryLimits {
                away_rhs: 0.01,
                min_eff: 0.0,
                max_support: 10,
                max_range: 100,
            },
        };
        let cand = gomory::CandidateRow {
            position_slot: 0,
            var: gomory_tableau::TableauVar::Column(z),
            score: 1.0 / 6.0,
        };
        let mut meter = gomory::GomoryMeter::new(u64::MAX, None);
        let cut = match super::derive_gmi_cut_from_multipliers(
            &ctx,
            cand,
            vec![(gomory_tableau::TableauRowOrigin::Problem(r_cancel), 1)],
            &col_sides,
            &mut meter,
        ) {
            gomory::DeriveOutcome::Cut(c) => c,
            _ => panic!("GMI cut with cancelled continuous x and VIPR proof"),
        };
        assert_eq!(cut.terms(), &[(y, -1), (z, -1)]);
        assert_eq!(cut.upper(), -2);
        let cut_proof::ProofEvidence::Combined(comb) = &cut.proof().evidence else {
            panic!("expected Combined proof, got {:?}", cut.proof().evidence);
        };
        assert_eq!(comb.divisor, 3);
        assert_eq!(comb.round, cut_proof::RoundMode::IntegerRounded);
        assert!(
            comb.rows.contains(&(
                cut_proof::RowPremise::problem(r_vub, domain::Side::Upper, 1, 0),
                1
            )),
            "expected r_vub with weight r0 = (3 - 2) * 1 = 1, got {:?}",
            comb.rows
        );
        assert!(
            comb.rows.contains(&(
                cut_proof::RowPremise::problem(r_cancel, domain::Side::Lower, 1, 4),
                1
            )),
            "expected r_cancel with weight 1, got {:?}",
            comb.rows
        );
        let terms_i128: Vec<(column::Id, i128)> = cut
            .terms()
            .iter()
            .map(|&(c, v)| (c, i128::from(v)))
            .collect();
        assert!(exact::coarsen::is_combined_proof_certifiable(
            &prob,
            &col_sides,
            cut.proof().validity(),
            &terms_i128,
            i128::from(cut.upper()),
            comb,
        ));

        // Case 2: r0 = 2 > 1 (rem_comp = 1 != r0).
        // r_cancel2: x + 3*z >= 5 => divisor = 3, k = 1, upper = 5 => q0 = 1, r0 = 2, rem_comp = 1.
        // MIR VUB premise weight must be r0 = 2 (not rem_comp = 1), giving:
        //   2 * (r_cancel2: Lower, 5) + 2 * (r_vub: Upper, 0), divisor = 6, IntegerRounded.
        let mut b2 = builder::Builder::new();
        let x2 = b2.add_continuous(0, 10).expect("x2");
        let y2 = b2.add_binary().expect("y2");
        let z2 = b2.add_integer(0, 10).expect("z2");
        let r_vub2 = b2
            .add_linear_domain(
                vec![(x2, 1), (y2, -3)],
                domain::Range::AtMost(0),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("r_vub2");
        let r_cancel2 = b2
            .add_linear_domain(
                vec![(x2, 1), (z2, 3)],
                domain::Range::AtLeast(5),
                constraint::Origin::Model(constraint::Tag::new(1)),
            )
            .expect("r_cancel2");
        b2.add_level(
            objective::Sense::Minimize,
            [(y2, 1), (z2, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj2");
        let prob2 = b2.build().expect("prob2");
        let col_sides2 = exact::read_col_bound_sides(&prob2);
        let row_sides2 = exact::read_row_bound_sides(&prob2);
        let bases2 = separate::collect_base_inequalities(&prob2, &row_sides2, prob2.validity());
        let derived2 = crate::vub::DerivedVubIndex::from_bases(
            &prob2,
            &col_sides2,
            prob2.validity(),
            None,
            separate::BaseSlices::new(&bases2),
        );
        let st2 = structure::Structure::new();
        let point2 = [1.5_f64, 0.5_f64, 7.0 / 6.0];
        let env2 = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob2, &st2),
            separate::RelaxationState::new(&col_sides2, &row_sides2, &point2),
            separate::SeparationScope::root(prob2.validity(), objective::LevelId::new(0)),
        )
        .with_derived_vubs(&derived2)
        .with_certified(policy::CertifiedMode::Vipr);
        let ctx2 = gomory_tableau::GomoryContext {
            env: &env2,
            statuses: gomory_tableau::TableauStatuses {
                active_cuts: &active_cuts,
                col_statuses: &col_statuses,
                row_statuses: &row_statuses,
            },
            limits: gomory_tableau::GomoryLimits {
                away_rhs: 0.01,
                min_eff: 0.0,
                max_support: 10,
                max_range: 100,
            },
        };
        let cand2 = gomory::CandidateRow {
            position_slot: 0,
            var: gomory_tableau::TableauVar::Column(z2),
            score: 1.0 / 6.0,
        };
        let mut meter2 = gomory::GomoryMeter::new(u64::MAX, None);
        let cut2 = match super::derive_gmi_cut_from_multipliers(
            &ctx2,
            cand2,
            vec![(gomory_tableau::TableauRowOrigin::Problem(r_cancel2), 1)],
            &col_sides2,
            &mut meter2,
        ) {
            gomory::DeriveOutcome::Cut(c) => c,
            _ => panic!("GMI cut with r0 = 2 > 1 and VIPR proof"),
        };
        assert_eq!(cut2.terms(), &[(y2, -1), (z2, -1)]);
        assert_eq!(cut2.upper(), -2);
        let cut_proof::ProofEvidence::Combined(comb2) = &cut2.proof().evidence else {
            panic!("expected Combined proof, got {:?}", cut2.proof().evidence);
        };
        assert_eq!(comb2.divisor, 6);
        assert_eq!(comb2.round, cut_proof::RoundMode::IntegerRounded);
        assert!(
            comb2.rows.contains(&(
                cut_proof::RowPremise::problem(r_vub2, domain::Side::Upper, 1, 0),
                2
            )),
            "expected r_vub2 with weight r0 = 2 (not rem_comp = 1), got {:?}",
            comb2.rows
        );
        assert!(
            comb2.rows.contains(&(
                cut_proof::RowPremise::problem(r_cancel2, domain::Side::Lower, 1, 5),
                2
            )),
            "expected r_cancel2 with weight 2, got {:?}",
            comb2.rows
        );
        let terms2_i128: Vec<(column::Id, i128)> = cut2
            .terms()
            .iter()
            .map(|&(c, v)| (c, i128::from(v)))
            .collect();
        assert!(exact::coarsen::is_combined_proof_certifiable(
            &prob2,
            &col_sides2,
            cut2.proof().validity(),
            &terms2_i128,
            i128::from(cut2.upper()),
            comb2,
        ));
    }
}
