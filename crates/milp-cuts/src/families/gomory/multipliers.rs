//! Exact integer tableau row aggregation and Gomory Mixed-Integer cut derivation from multipliers.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use milp_core::domain;
use milp_core::problem::column;
use milp_core::space::{node as space_node, validity};
use milp_model::kernel::{cut, cut_proof, structure};

use super::tableau as gomory_tableau;
use crate::{env as separate, exact, settings};

pub(super) fn derive_gmi_cut_from_multipliers(
    ctx: &gomory_tableau::GomoryContext<'_>,
    cand: super::CandidateRow,
    multipliers: Vec<(gomory_tableau::TableauRowOrigin, i64)>,
    bound_sides: &[exact::BoundSides],
    work: &mut u64,
) -> Option<cut::Cut> {
    let cfg = ctx.env.control.settings.gomory;
    let mut terms: BTreeMap<gomory_tableau::TableauVar, i128> = BTreeMap::new();
    let mut activities: BTreeMap<
        gomory_tableau::TableauRowOrigin,
        gomory_tableau::RowActivityInfo,
    > = BTreeMap::new();
    let mut joined_validity = match cfg.scope {
        settings::GomoryScope::Level => ctx.env.scope.validity.unscoped(),
        settings::GomoryScope::Node => {
            if let Some(node) = ctx.env.scope.lineage.and_then(space_node::Lineage::node) {
                separate::join_validity(
                    ctx.env.scope.validity,
                    validity::Validity::below(node),
                    ctx.env.scope.lineage,
                )?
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

    let mut merged_inputs = 0_usize;
    for &(origin, mult) in &multipliers {
        let info = gomory_tableau::read_row_activity(ctx, origin)?;
        merged_inputs = merged_inputs
            .saturating_add(info.terms.len())
            .saturating_add(1);
        joined_validity =
            separate::join_validity(joined_validity, info.validity, effective_lineage)?;
        *work = work.saturating_add(u64::try_from(info.terms.len()).unwrap_or(0));
        let m128 = i128::from(mult);
        for &(col, coeff) in &info.terms {
            let entry = terms
                .entry(gomory_tableau::TableauVar::Column(col))
                .or_insert(0);
            *entry = entry.checked_add(m128.checked_mul(i128::from(coeff))?)?;
        }
        let row_var = match origin {
            gomory_tableau::TableauRowOrigin::Problem(id) => {
                gomory_tableau::TableauVar::ProblemRow(id)
            }
            gomory_tableau::TableauRowOrigin::Cut(rref) => gomory_tableau::TableauVar::CutRow(rref),
        };
        let entry = terms.entry(row_var).or_insert(0);
        *entry = entry.checked_sub(m128.checked_mul(i128::from(info.divisor))?)?;
        activities.insert(origin, info);
    }
    // Every row term and slack went through an ordered-map insert into `terms`.
    *work = work.saturating_add(exact::merge_ops(merged_inputs));
    terms.retain(|_, v| *v != 0);

    let own_coeff = terms.get(&cand.var).copied().unwrap_or(0);
    if own_coeff == 0 {
        return None;
    }
    let divisor = own_coeff.checked_abs()?;
    let sign = own_coeff.signum();

    struct VubSlackTerm {
        col: column::Id,
        kind: gomory_tableau::VarBoundKind,
        vub: structure::VubEntry,
        signed_coeff: i128,
        row_premises: Vec<(cut_proof::RowPremise, i128)>,
        col_premises: Vec<(cut_proof::ColumnPremise, i128)>,
    }

    let mut bound_terms: BTreeMap<gomory_tableau::TableauVar, (i128, exact::Shift)> =
        BTreeMap::new();
    let mut vub_int_deltas: BTreeMap<column::Id, i128> = BTreeMap::new();
    let mut vub_slacks: Vec<VubSlackTerm> = Vec::new();
    let mut upper = 0_i128;

    let shift_ops = terms
        .keys()
        .map(|var| match var {
            gomory_tableau::TableauVar::ProblemRow(cid) => activities
                .get(&gomory_tableau::TableauRowOrigin::Problem(*cid))
                .map_or(0, |a| a.terms.len()),
            gomory_tableau::TableauVar::Column(_) | gomory_tableau::TableauVar::CutRow(_) => 0,
        })
        .fold(terms.len(), usize::saturating_add);
    *work = work.saturating_add(u64::try_from(shift_ops).unwrap_or(u64::MAX));
    for (&var, &coeff) in &terms {
        let signed_coeff = coeff.checked_mul(sign)?;
        match gomory_tableau::determine_var_shift(
            ctx,
            &activities,
            var,
            cand.var,
            super::BOUND_MAGNITUDE_LIMIT,
        )? {
            gomory_tableau::VarShift::Bound(shift) => {
                bound_terms.insert(var, (signed_coeff, shift));
            }
            gomory_tableau::VarShift::Vub(sub) => {
                joined_validity =
                    separate::join_validity(joined_validity, sub.validity, effective_lineage)?;
                upper = upper.checked_sub(signed_coeff.checked_mul(sub.vub.offset)?)?;
                let bin_delta = signed_coeff.checked_mul(sub.vub.factor)?;
                let entry = vub_int_deltas.entry(sub.vub.binary).or_insert(0);
                *entry = entry.checked_add(bin_delta)?;
                vub_slacks.push(VubSlackTerm {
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

    for (bin_col, delta) in vub_int_deltas {
        let key = gomory_tableau::TableauVar::Column(bin_col);
        if let Some((coeff_ref, _)) = bound_terms.get_mut(&key) {
            *coeff_ref = coeff_ref.checked_add(delta)?;
        } else {
            let shift = gomory_tableau::determine_bound_shift(
                ctx,
                &activities,
                key,
                super::BOUND_MAGNITUDE_LIMIT,
            )?;
            bound_terms.insert(key, (delta, shift));
        }
    }

    let mut shifted_terms = Vec::with_capacity(bound_terms.len());
    for (var, (signed_coeff, shift)) in bound_terms {
        let (s_coeff, constant) = shift.apply(signed_coeff)?;
        upper = upper.checked_sub(constant)?;
        shifted_terms.push((var, s_coeff, shift));
    }

    let mut best_cut: Option<cut::Cut> = None;
    for k in [1_i128, -1_i128, 2_i128, -2_i128, 3_i128, -3_i128] {
        if k.abs() > 1 && best_cut.is_some() {
            break;
        }
        let Some(k_upper) = upper.checked_mul(k) else {
            continue;
        };
        let rem = k_upper.rem_euclid(divisor);
        if rem == 0 {
            continue;
        }
        let rem_frac = (rem as f64) / (divisor as f64);
        if rem_frac < ctx.limits.away_rhs || (1.0 - rem_frac) < ctx.limits.away_rhs {
            continue;
        }
        let Some(rounding) = exact::MirRounding::new(k_upper, divisor) else {
            continue;
        };
        let rem_comp = rounding.rem_comp();
        let Some(mut rhs) = rounding.rhs() else {
            continue;
        };
        // The trial rounds every shifted term and every VUB slack once.
        *work = work.saturating_add(
            u64::try_from(shifted_terms.len().saturating_add(vub_slacks.len())).unwrap_or(u64::MAX),
        );
        let mut x_terms: Vec<(column::Id, i128)> = Vec::new();
        let mut col_premises: Vec<(cut_proof::ColumnPremise, i128)> = Vec::new();
        let mut local_row_premises = Vec::with_capacity(multipliers.len());
        let mut row_restored: BTreeMap<gomory_tableau::TableauRowOrigin, i128> = BTreeMap::new();
        let mut ok = true;

        for &(var, s_coeff, shift) in &shifted_terms {
            let Some(scaled) = s_coeff.checked_mul(k) else {
                ok = false;
                break;
            };
            let is_int = match var {
                gomory_tableau::TableauVar::Column(col) => ctx
                    .env
                    .model
                    .problem
                    .columns()
                    .get(col)
                    .is_some_and(|c| c.integrality() == column::Integrality::Integer),
                gomory_tableau::TableauVar::ProblemRow(cid) => activities
                    .get(&gomory_tableau::TableauRowOrigin::Problem(cid))
                    .is_some_and(|a| a.integrality == column::Integrality::Integer),
                gomory_tableau::TableauVar::CutRow(_) => false,
            };
            let rounded = if is_int {
                let Some(r) = rounding.integer_coeff(scaled) else {
                    ok = false;
                    break;
                };
                r
            } else {
                rounding.continuous_coeff(scaled)
            };
            if rounded == 0 {
                if scaled != 0
                    && let gomory_tableau::TableauVar::Column(col) = var
                {
                    let (side, val) = match shift {
                        exact::Shift::Lower(lo) => (domain::Side::Lower, lo),
                        exact::Shift::Upper(hi) => (domain::Side::Upper, hi),
                    };
                    if !separate::column_bound_is_global(ctx.env.model.problem, col, side, val) {
                        let Some(cw) = scaled.checked_abs().and_then(|a| a.checked_mul(rem_comp))
                        else {
                            ok = false;
                            break;
                        };
                        col_premises.push((shift.premise(col), cw));
                    }
                }
                continue;
            }
            let Some((restored_coeff, constant)) = shift.restore(rounded) else {
                ok = false;
                break;
            };
            let Some(next_rhs) = rhs.checked_sub(constant) else {
                ok = false;
                break;
            };
            rhs = next_rhs;
            match var {
                gomory_tableau::TableauVar::Column(col) => {
                    x_terms.push((col, restored_coeff));
                    col_premises.push((shift.premise(col), rounded.abs()));
                }
                gomory_tableau::TableauVar::ProblemRow(cid) => {
                    let Some(act) = activities.get(&gomory_tableau::TableauRowOrigin::Problem(cid))
                    else {
                        ok = false;
                        break;
                    };
                    let div = i128::from(act.divisor);
                    for &(col, a_coeff) in &act.terms {
                        let c_i128 = i128::from(a_coeff);
                        if c_i128.rem_euclid(div) != 0 {
                            ok = false;
                            break;
                        }
                        let Some(term_c) = restored_coeff.checked_mul(c_i128 / div) else {
                            ok = false;
                            break;
                        };
                        x_terms.push((col, term_c));
                    }
                    if !ok {
                        break;
                    }
                    let origin = gomory_tableau::TableauRowOrigin::Problem(cid);
                    let e = row_restored.entry(origin).or_insert(0);
                    let Some(sum) = e.checked_add(restored_coeff) else {
                        ok = false;
                        break;
                    };
                    *e = sum;
                }
                gomory_tableau::TableauVar::CutRow(rref) => {
                    let Some(act) = activities.get(&gomory_tableau::TableauRowOrigin::Cut(rref))
                    else {
                        ok = false;
                        break;
                    };
                    for &(col, a_coeff) in &act.terms {
                        let Some(term_c) = restored_coeff.checked_mul(i128::from(a_coeff)) else {
                            ok = false;
                            break;
                        };
                        x_terms.push((col, term_c));
                    }
                    if !ok || !matches!(shift, exact::Shift::Upper(_)) {
                        ok = false;
                        break;
                    }
                    let origin = gomory_tableau::TableauRowOrigin::Cut(rref);
                    let e = row_restored.entry(origin).or_insert(0);
                    let Some(sum) = e.checked_add(restored_coeff) else {
                        ok = false;
                        break;
                    };
                    *e = sum;
                }
            }
        }
        if !ok {
            continue;
        }
        for vs in &vub_slacks {
            let Some(scaled_s) = (match vs.kind {
                gomory_tableau::VarBoundKind::Vub => {
                    vs.signed_coeff.checked_neg().and_then(|v| v.checked_mul(k))
                }
                gomory_tableau::VarBoundKind::Vlb => vs.signed_coeff.checked_mul(k),
            }) else {
                ok = false;
                break;
            };
            let rounded_s = rounding.continuous_coeff(scaled_s);
            if rounded_s == 0 {
                let Some(vub_weight) = vs.signed_coeff.checked_mul(k).and_then(i128::checked_abs)
                else {
                    ok = false;
                    break;
                };
                for &(rp, w) in &vs.row_premises {
                    let Some(rw) = vub_weight.checked_mul(w) else {
                        ok = false;
                        break;
                    };
                    local_row_premises.push((rp, rw));
                }
                if !ok {
                    break;
                }
                for &(cp, w) in &vs.col_premises {
                    let Some(cw) = vub_weight
                        .checked_mul(w)
                        .and_then(|v| v.checked_mul(rem_comp))
                    else {
                        ok = false;
                        break;
                    };
                    col_premises.push((cp, cw));
                }
                if !ok {
                    break;
                }
            } else {
                let Some(by) = rounded_s.checked_mul(vs.vub.factor) else {
                    ok = false;
                    break;
                };
                let Some(constant) = rounded_s.checked_mul(vs.vub.offset) else {
                    ok = false;
                    break;
                };
                let (Some(x_coeff), Some(y_coeff), Some(next_rhs)) = (match vs.kind {
                    gomory_tableau::VarBoundKind::Vub => {
                        (rounded_s.checked_neg(), Some(by), rhs.checked_sub(constant))
                    }
                    gomory_tableau::VarBoundKind::Vlb => {
                        (Some(rounded_s), by.checked_neg(), rhs.checked_add(constant))
                    }
                }) else {
                    ok = false;
                    break;
                };
                rhs = next_rhs;
                x_terms.push((vs.col, x_coeff));
                x_terms.push((vs.vub.binary, y_coeff));
            }
        }
        if !ok {
            continue;
        }
        if rem_comp > 1 {
            let mut scaled_ok = true;
            for (_, w) in &mut local_row_premises {
                let Some(next) = w.checked_mul(rem_comp) else {
                    scaled_ok = false;
                    break;
                };
                *w = next;
            }
            if !scaled_ok {
                continue;
            }
        }
        if gomory_tableau::push_net_row_premises(
            &activities,
            &multipliers,
            &row_restored,
            gomory_tableau::RowPremiseScale {
                sign,
                k,
                rem_comp,
                divisor,
            },
            &mut local_row_premises,
        )
        .is_none()
        {
            continue;
        }

        // Slack-row expansion plus the sort-merge canonicalisation, and the premise lists that
        // are built here and copied into the proof.
        *work = work
            .saturating_add(exact::merge_ops(x_terms.len()))
            .saturating_add(
                u64::try_from(local_row_premises.len().saturating_add(col_premises.len()))
                    .unwrap_or(u64::MAX),
            );
        // Both branches keep denominator `divisor`: `unscale_rem_comp` either divides all four
        // arrays (`x_terms`, `rhs`, `col_premises`, `local_row_premises`) by `rem_comp` together
        // or leaves all four scaled by `rem_comp`.
        gomory_tableau::unscale_rem_comp(
            &mut x_terms,
            &mut rhs,
            &mut col_premises,
            &mut local_row_premises,
            rem_comp,
        );
        let Some(deriv) = exact::Derivation::raw_exact(x_terms, rhs) else {
            continue;
        };
        let finalize_ops = u64::try_from(deriv.len()).unwrap_or(u64::MAX);
        *work = work.saturating_add(finalize_ops);
        let round_mode = if deriv.all_integer(ctx.env.model.problem) {
            cut_proof::RoundMode::IntegerRounded
        } else {
            cut_proof::RoundMode::Exact
        };
        let proof = cut_proof::CutProof::combined(
            joined_validity,
            cut_proof::CombinedProof::new(
                local_row_premises.clone(),
                col_premises.clone(),
                divisor,
                round_mode,
            ),
        );
        let mut cut_opt = separate::finalize_cut_with_fallback(
            &deriv,
            cut::SeparatorSlot::Gomory,
            ctx.env,
            &[],
            proof.clone(),
        );
        if cut_opt
            .as_ref()
            .is_some_and(|c| c.dynamism().is_none_or(|d| d > ctx.limits.max_range))
            && let Some(repaired) = separate::finalize_repaired(
                &deriv,
                cut::SeparatorSlot::Gomory,
                ctx.env,
                separate::RepairContext {
                    bound_sides,
                    bases: &[],
                    max_dynamism: ctx.limits.max_range,
                    validity: joined_validity,
                    row_premises: local_row_premises,
                    col_premises,
                    divisor,
                    round_mode,
                },
                work,
            )
        {
            cut_opt = Some(repaired);
        }
        if cut_opt
            .as_ref()
            .is_none_or(|c| c.dynamism().is_none_or(|d| d > ctx.limits.max_range))
        {
            *work = work.saturating_add(finalize_ops);
            cut_opt = separate::finalize_cut_bounded_dynamism_with_fallback(
                &deriv,
                cut::SeparatorSlot::Gomory,
                ctx.env,
                &[],
                proof,
                ctx.limits.max_range,
            );
        }
        let Some(cut) = cut_opt else {
            continue;
        };
        if cut.support() > ctx.limits.max_support
            || cut.dynamism().is_none_or(|d| d > ctx.limits.max_range)
        {
            continue;
        }
        let eff = cut.efficacy(ctx.env.relaxation.point);
        if !eff.is_finite() || eff < ctx.limits.min_eff {
            continue;
        }
        let better = best_cut.as_ref().is_none_or(|prev| {
            eff.total_cmp(&prev.efficacy(ctx.env.relaxation.point)) == Ordering::Greater
        });
        if better {
            best_cut = Some(cut);
        }
    }

    best_cut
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
    use crate::exact;
    use crate::families::gomory;
    use crate::families::gomory::tableau as gomory_tableau;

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
        let mut work = 0_u64;
        let cut = super::derive_gmi_cut_from_multipliers(
            &ctx,
            cand,
            vec![(gomory_tableau::TableauRowOrigin::Problem(r0), 1)],
            &col_sides,
            &mut work,
        )
        .expect("VIPR must accept repaired GMI cut with rem_comp > 1 && !unscaled");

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
                cut.proof().validity,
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
                cut.proof().validity,
                &terms_i128,
                i128::from(cut.upper()),
                &wrong_div,
            ));
        }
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
        let mut work = 0_u64;
        let cut = super::derive_gmi_cut_from_multipliers(
            &ctx,
            cand,
            vec![(gomory_tableau::TableauRowOrigin::Problem(r0), 1)],
            &col_sides,
            &mut work,
        )
        .expect("GMI cut must be derived");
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
    }
}
