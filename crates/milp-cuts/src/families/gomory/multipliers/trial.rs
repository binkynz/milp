//! Per-scaling-factor (`k`) exact MIR rounding, proof assembly, and cut finalization trials
//! for Gomory mixed-integer cut derivation.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use milp_core::domain;
use milp_core::problem::column;
use milp_core::space::validity;
use milp_core::util;
use milp_model::kernel::{cut, cut_proof, structure};

use crate::env as separate;
use crate::exact;
use crate::families::gomory;
use crate::families::gomory::tableau as gomory_tableau;

pub(super) struct VubSlackTerm {
    pub(super) col: column::Id,
    pub(super) kind: gomory_tableau::VarBoundKind,
    pub(super) vub: structure::VubEntry,
    pub(super) signed_coeff: i128,
    pub(super) row_premises: Vec<(cut_proof::RowPremise, i128)>,
    pub(super) col_premises: Vec<(cut_proof::ColumnPremise, i128)>,
}

pub(super) struct TrialInputs<'a> {
    pub(super) multipliers: &'a [(gomory_tableau::TableauRowOrigin, i64)],
    pub(super) activities:
        &'a BTreeMap<gomory_tableau::TableauRowOrigin, gomory_tableau::RowActivityInfo>,
    pub(super) shifted_terms: &'a [(gomory_tableau::TableauVar, i128, exact::Shift)],
    pub(super) vub_slacks: &'a [VubSlackTerm],
    pub(super) bound_sides: &'a [exact::BoundSides],
    pub(super) upper: i128,
    pub(super) divisor: i128,
    pub(super) sign: i128,
    pub(super) joined_validity: validity::Validity,
    pub(super) cand_limit: u64,
}

pub(super) fn search_best_k_cut(
    ctx: &gomory_tableau::GomoryContext<'_>,
    inp: TrialInputs<'_>,
    meter: &mut gomory::GomoryMeter<'_>,
) -> gomory::DeriveOutcome {
    let mut best_cut: Option<cut::Cut> = None;
    'k_loop: for k in [1_i128, -1_i128, 2_i128, -2_i128, 3_i128, -3_i128] {
        if ctx.env.is_cancelled() {
            return gomory::DeriveOutcome::Stopped;
        }
        if meter.work >= inp.cand_limit {
            break;
        }
        if meter.is_expired() {
            return gomory::DeriveOutcome::Stopped;
        }
        if k.abs() > 1 && best_cut.is_some() {
            break;
        }
        let Some(k_upper) = inp.upper.checked_mul(k) else {
            continue;
        };
        let rem = k_upper.rem_euclid(inp.divisor);
        if rem == 0 {
            continue;
        }
        let rem_frac = (rem as f64) / (inp.divisor as f64);
        if rem_frac < ctx.limits.away_rhs || (1.0 - rem_frac) < ctx.limits.away_rhs {
            continue;
        }
        let Some(rounding) = exact::MirRounding::new(k_upper, inp.divisor) else {
            continue;
        };
        let rem_comp = rounding.rem_comp();
        let Some(mut rhs) = rounding.rhs() else {
            continue;
        };
        let mut x_terms: Vec<(column::Id, i128)> = Vec::new();
        let mut col_premises: Vec<(cut_proof::ColumnPremise, i128)> = Vec::new();
        let mut local_row_premises = Vec::with_capacity(inp.multipliers.len());
        let mut mir_vub_row_premises: Vec<(cut_proof::RowPremise, i128)> = Vec::new();
        let mut row_restored: BTreeMap<gomory_tableau::TableauRowOrigin, i128> = BTreeMap::new();
        let mut ok = true;
        let mut trial_pending = 0_u64;

        for &(var, s_coeff, shift) in inp.shifted_terms {
            trial_pending = trial_pending.saturating_add(1);
            if trial_pending >= super::CHECK_STRIDE
                && let Some(stop) =
                    super::check_step(ctx, meter, &mut trial_pending, inp.cand_limit)
            {
                if matches!(stop, gomory::DeriveOutcome::Stopped) {
                    return stop;
                }
                break 'k_loop;
            }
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
                gomory_tableau::TableauVar::ProblemRow(cid) => inp
                    .activities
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
                    let Some(act) = inp
                        .activities
                        .get(&gomory_tableau::TableauRowOrigin::Problem(cid))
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
                    let Some(act) = inp
                        .activities
                        .get(&gomory_tableau::TableauRowOrigin::Cut(rref))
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
            meter.charge(trial_pending);
            continue;
        }
        for vs in inp.vub_slacks {
            trial_pending = trial_pending.saturating_add(1);
            if trial_pending >= super::CHECK_STRIDE
                && let Some(stop) =
                    super::check_step(ctx, meter, &mut trial_pending, inp.cand_limit)
            {
                if matches!(stop, gomory::DeriveOutcome::Stopped) {
                    return stop;
                }
                break 'k_loop;
            }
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
                let Some(r0) = inp.divisor.checked_sub(rem_comp) else {
                    ok = false;
                    break;
                };
                let Some(vub_weight) = vs
                    .signed_coeff
                    .checked_mul(k)
                    .and_then(i128::checked_abs)
                    .and_then(|a| r0.checked_mul(a))
                else {
                    ok = false;
                    break;
                };
                for &(rp, w) in &vs.row_premises {
                    let Some(rw) = vub_weight.checked_mul(w) else {
                        ok = false;
                        break;
                    };
                    mir_vub_row_premises.push((rp, rw));
                }
                if !ok {
                    break;
                }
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
            meter.charge(trial_pending);
            continue;
        }
        meter.charge(trial_pending);
        trial_pending = 0;
        if let Some(stop) = super::check_step(ctx, meter, &mut trial_pending, inp.cand_limit) {
            if matches!(stop, gomory::DeriveOutcome::Stopped) {
                return stop;
            }
            break 'k_loop;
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
        // MIR slack rows already carry their `(divisor - rem_comp)` factor, so append them
        // after scaling the dropped-slack row premises by `rem_comp`.
        local_row_premises.extend(mir_vub_row_premises);
        if gomory_tableau::push_net_row_premises(
            inp.activities,
            inp.multipliers,
            &row_restored,
            gomory_tableau::RowPremiseScale {
                sign: inp.sign,
                k,
                rem_comp,
                divisor: inp.divisor,
            },
            &mut local_row_premises,
        )
        .is_none()
        {
            continue;
        }

        // Slack-row expansion plus the sort-merge canonicalisation, and the premise lists that
        // are built here and copied into the proof. Check the planning budget before charging
        // so an already-found `best_cut` from an earlier `k` is preserved.
        let merge_prem_ops = exact::merge_ops(x_terms.len()).saturating_add(util::sat_u64(
            local_row_premises.len().saturating_add(col_premises.len()),
        ));
        if best_cut.is_some() && meter.work.saturating_add(merge_prem_ops) > inp.cand_limit {
            break 'k_loop;
        }
        meter.charge(merge_prem_ops);
        if let Some(stop) = super::check_step(ctx, meter, &mut trial_pending, inp.cand_limit) {
            if matches!(stop, gomory::DeriveOutcome::Stopped) {
                return stop;
            }
            break 'k_loop;
        }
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
        let finalize_ops = util::sat_u64(deriv.len());
        if best_cut.is_some() && meter.work.saturating_add(finalize_ops) > inp.cand_limit {
            break 'k_loop;
        }
        meter.charge(finalize_ops);
        if let Some(stop) = super::check_step(ctx, meter, &mut trial_pending, inp.cand_limit) {
            if matches!(stop, gomory::DeriveOutcome::Stopped) {
                return stop;
            }
            break 'k_loop;
        }
        let all_int = deriv.all_integer(ctx.env.model.problem);
        if ctx.env.is_certified_vipr() && !all_int && inp.divisor > 1 {
            continue;
        }
        let proof = if all_int || inp.divisor == 1 {
            let round_mode = if all_int {
                cut_proof::RoundMode::IntegerRounded
            } else {
                cut_proof::RoundMode::Exact
            };
            cut_proof::CutProof::combined(
                inp.joined_validity,
                cut_proof::CombinedProof::new(
                    local_row_premises.clone(),
                    col_premises.clone(),
                    inp.divisor,
                    round_mode,
                ),
            )
        } else {
            cut_proof::CutProof::uncertified(inp.joined_validity)
        };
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
        {
            let mut repair_work = 0_u64;
            let repaired_opt = if all_int || inp.divisor == 1 {
                separate::finalize_repaired(
                    &deriv,
                    cut::SeparatorSlot::Gomory,
                    ctx.env,
                    separate::RepairContext {
                        bound_sides: inp.bound_sides,
                        bases: &[],
                        max_dynamism: ctx.limits.max_range,
                        validity: inp.joined_validity,
                        row_premises: local_row_premises,
                        col_premises,
                        divisor: inp.divisor,
                        round_mode: if all_int {
                            cut_proof::RoundMode::IntegerRounded
                        } else {
                            cut_proof::RoundMode::Exact
                        },
                    },
                    &mut repair_work,
                )
            } else {
                separate::finalize_repaired_uncertified(
                    &deriv,
                    cut::SeparatorSlot::Gomory,
                    ctx.env,
                    inp.bound_sides,
                    ctx.limits.max_range,
                    inp.joined_validity,
                    &mut repair_work,
                )
            };
            meter.charge(repair_work);
            if let Some(repaired) = repaired_opt {
                cut_opt = Some(repaired);
            }
            if let Some(stop) = super::check_step(ctx, meter, &mut trial_pending, inp.cand_limit) {
                if matches!(stop, gomory::DeriveOutcome::Stopped) {
                    return stop;
                }
                break 'k_loop;
            }
        }
        if cut_opt
            .as_ref()
            .is_none_or(|c| c.dynamism().is_none_or(|d| d > ctx.limits.max_range))
        {
            if best_cut.is_some() && meter.work.saturating_add(finalize_ops) > inp.cand_limit {
                break 'k_loop;
            }
            meter.charge(finalize_ops);
            if let Some(stop) = super::check_step(ctx, meter, &mut trial_pending, inp.cand_limit) {
                if matches!(stop, gomory::DeriveOutcome::Stopped) {
                    return stop;
                }
                break 'k_loop;
            }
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

    best_cut.map_or(gomory::DeriveOutcome::NoCut, |c| {
        gomory::DeriveOutcome::Cut(Box::new(c))
    })
}
