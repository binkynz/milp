//! Generalized upper bound (GUB) link epigraph and literal-elimination cuts.

use std::collections::BTreeMap;

use milp_core::domain;
use milp_core::problem::{column, constraint};
use milp_core::space::validity;
use milp_exact::integer;
use milp_model::kernel::{cut, cut_proof as pf, structure};

use super::MAX_DYNAMISM;
use crate::env as separate;
use crate::exact;

#[derive(Clone, Copy)]
struct TargetBoundSpec {
    col: column::Id,
    is_int: bool,
    coeff: i128,
    min_cy: Option<(i128, domain::Side, i64)>,
    max_cy: Option<(i128, domain::Side, i64)>,
}

#[derive(Clone, Copy)]
struct GubFormInput<'a> {
    clique: &'a structure::CliqueRecord,
    spec: TargetBoundSpec,
    upper: i128,
    weights: &'a [i128],
    rows: &'a [(pf::RowPremise, i128)],
    fixed_cols: &'a [(pf::ColumnPremise, i128)],
    validity_scope: validity::Validity,
    min_viol: f64,
    min_eff: f64,
}

pub(super) fn emit_gub_link_cuts(
    env: &separate::SeparationEnv<'_>,
    min_viol: f64,
    min_eff: f64,
    work: &mut u64,
    found: &mut Vec<cut::Cut>,
) {
    if env.is_certified_vipr() {
        return;
    }

    for link in env.model.structure.gubs.links() {
        if env.is_cancelled() || *work >= env.control.budget {
            break;
        }
        *work = work.saturating_add(1);
        if !structure::is_valid_at(link.validity, env.scope.level, env.scope.lineage) {
            continue;
        }
        let Some(row_id) = link.support else {
            continue;
        };
        let Some(rec) = env.model.structure.cliques.records().get(link.clique_index) else {
            continue;
        };
        if rec.members.len() < 2
            || !structure::is_valid_at(rec.validity, env.scope.level, env.scope.lineage)
        {
            continue;
        }
        let Some(joined) =
            separate::join_validity(env.scope.validity, link.validity, env.scope.lineage)
                .and_then(|v| separate::join_validity(v, rec.validity, env.scope.lineage))
        else {
            continue;
        };
        let Some(target_def) = env.model.problem.columns().get(link.target) else {
            continue;
        };
        let Some(&target_sides) = env.relaxation.col_sides.get(link.target.slot()) else {
            continue;
        };
        let all_bins_valid = rec.members.iter().all(|lit| {
            lit.column != link.target
                && separate::is_binary_column(
                    env.model.problem,
                    env.relaxation.col_sides,
                    lit.column,
                )
        });
        if !all_bins_valid {
            continue;
        }
        let Some(con) = env.model.problem.constraints().get(row_id) else {
            continue;
        };
        let constraint::ConstraintKind::Linear(lin) = con.kind() else {
            continue;
        };
        let Some(row_sides) = env.relaxation.row_sides.get(row_id.slot()) else {
            continue;
        };

        let mut target_coeff_opt = None;
        let mut bin_coeffs: BTreeMap<column::Id, i128> = BTreeMap::new();
        let mut fixed_shift = 0_i128;
        let mut fixed_cols: Vec<(pf::ColumnPremise, i128)> = Vec::new();
        let mut row_valid = true;
        for &(col, coeff) in lin.terms() {
            if coeff == 0 {
                continue;
            }
            if col == link.target {
                target_coeff_opt = Some(i128::from(coeff));
                continue;
            }
            if let Some(sides) = env.relaxation.col_sides.get(col.slot())
                && let (Some(lo), Some(hi)) = (sides.exact_lower(), sides.exact_upper())
                && lo == hi
            {
                let Some(prod) = i128::from(coeff).checked_mul(i128::from(lo)) else {
                    row_valid = false;
                    break;
                };
                let Some(next_shift) = fixed_shift.checked_add(prod) else {
                    row_valid = false;
                    break;
                };
                fixed_shift = next_shift;
                fixed_cols.push((
                    pf::ColumnPremise::new(col, domain::Side::Lower, lo),
                    i128::from(coeff).abs(),
                ));
                continue;
            }
            if rec.members.iter().any(|m| m.column == col) {
                bin_coeffs.insert(col, i128::from(coeff));
            } else {
                row_valid = false;
                break;
            }
        }
        let Some(mut a_x) = target_coeff_opt else {
            continue;
        };
        if !row_valid || a_x == 0 {
            continue;
        }

        let mut weights: Vec<i128> = Vec::with_capacity(rec.members.len());
        let mut lit_shift = 0_i128;
        let mut shift_ok = true;
        for &lit in &rec.members {
            let coeff = bin_coeffs.get(&lit.column).copied().unwrap_or(0);
            let (weight, delta_shift) = match lit.polarity {
                structure::BinaryPolarity::One => {
                    let Some(neg) = coeff.checked_neg() else {
                        shift_ok = false;
                        break;
                    };
                    (neg, 0_i128)
                }
                structure::BinaryPolarity::Zero => (coeff, coeff),
            };
            let Some(next_shift) = lit_shift.checked_add(delta_shift) else {
                shift_ok = false;
                break;
            };
            lit_shift = next_shift;
            weights.push(weight);
        }
        if !shift_ok {
            continue;
        }
        let Some(total_shift) = fixed_shift.checked_add(lit_shift) else {
            continue;
        };
        let mut eff_lo = match row_sides.exact_lower().map(i128::from) {
            Some(l) => match l.checked_sub(total_shift) {
                Some(v) => Some(v),
                None => continue,
            },
            None => None,
        };
        let mut eff_hi = match row_sides.exact_upper().map(i128::from) {
            Some(u) => match u.checked_sub(total_shift) {
                Some(v) => Some(v),
                None => continue,
            },
            None => None,
        };

        let mut gcd = a_x.unsigned_abs();
        for &w in &weights {
            gcd = integer::gcd_u128(gcd, w.unsigned_abs());
        }
        if gcd > 1
            && let Ok(g_i128) = i128::try_from(gcd)
            && eff_lo.is_none_or(|l| l % g_i128 == 0)
            && eff_hi.is_none_or(|u| u % g_i128 == 0)
        {
            a_x /= g_i128;
            for w in &mut weights {
                *w /= g_i128;
            }
            eff_lo = eff_lo.map(|l| l / g_i128);
            eff_hi = eff_hi.map(|u| u / g_i128);
        }

        let target_is_int = target_def.integrality() == column::Integrality::Integer;
        let lo_y = target_sides.exact_lower().map(i128::from);
        let hi_y = target_sides.exact_upper().map(i128::from);
        let (min_cy, max_cy) = if a_x > 0 {
            (
                lo_y.zip(target_sides.exact_lower())
                    .and_then(|(v, raw)| Some((a_x.checked_mul(v)?, domain::Side::Lower, raw))),
                hi_y.zip(target_sides.exact_upper())
                    .and_then(|(v, raw)| Some((a_x.checked_mul(v)?, domain::Side::Upper, raw))),
            )
        } else {
            (
                hi_y.zip(target_sides.exact_upper())
                    .and_then(|(v, raw)| Some((a_x.checked_mul(v)?, domain::Side::Upper, raw))),
                lo_y.zip(target_sides.exact_lower())
                    .and_then(|(v, raw)| Some((a_x.checked_mul(v)?, domain::Side::Lower, raw))),
            )
        };

        let clique_premise = rec.support.and_then(|crow| {
            let c_sides = env.relaxation.row_sides.get(crow.slot())?;
            if let Some(hi) = c_sides.exact_upper() {
                Some((
                    pf::RowPremise::problem(crow, domain::Side::Upper, 1, hi),
                    1_i128,
                ))
            } else {
                c_sides.exact_lower().map(|lo| {
                    (
                        pf::RowPremise::problem(crow, domain::Side::Lower, 1, lo),
                        1_i128,
                    )
                })
            }
        });

        let build_rows = |side: domain::Side| -> Option<Vec<(pf::RowPremise, i128)>> {
            let bound_val = match side {
                domain::Side::Upper => row_sides.exact_upper()?,
                domain::Side::Lower => row_sides.exact_lower()?,
            };
            let mut r = vec![(pf::RowPremise::problem(row_id, side, 1, bound_val), 1_i128)];
            if let Some(cp) = clique_premise {
                r.push(cp);
            }
            Some(r)
        };

        if let Some(u) = eff_hi
            && let Some(base_rows) = build_rows(domain::Side::Upper)
        {
            let spec = TargetBoundSpec {
                col: link.target,
                is_int: target_is_int,
                coeff: a_x,
                min_cy,
                max_cy,
            };
            emit_upper_gub_form(
                env,
                GubFormInput {
                    clique: rec,
                    spec,
                    upper: u,
                    weights: &weights,
                    rows: &base_rows,
                    fixed_cols: &fixed_cols,
                    validity_scope: joined,
                    min_viol,
                    min_eff,
                },
                found,
            );
        }
        if let Some(l) = eff_lo
            && let (Some(neg_c), Some(neg_l)) = (a_x.checked_neg(), l.checked_neg())
            && let Some(base_rows) = build_rows(domain::Side::Lower)
        {
            let neg_weights: Option<Vec<i128>> = weights.iter().map(|w| w.checked_neg()).collect();
            if let Some(neg_w) = neg_weights {
                let flipped_min = max_cy.and_then(|(v, s, raw)| Some((v.checked_neg()?, s, raw)));
                let flipped_max = min_cy.and_then(|(v, s, raw)| Some((v.checked_neg()?, s, raw)));
                let spec = TargetBoundSpec {
                    col: link.target,
                    is_int: target_is_int,
                    coeff: neg_c,
                    min_cy: flipped_min,
                    max_cy: flipped_max,
                };
                emit_upper_gub_form(
                    env,
                    GubFormInput {
                        clique: rec,
                        spec,
                        upper: neg_l,
                        weights: &neg_w,
                        rows: &base_rows,
                        fixed_cols: &fixed_cols,
                        validity_scope: joined,
                        min_viol,
                        min_eff,
                    },
                    found,
                );
            }
        }
    }
}

fn push_gub_literal_term(
    env: &separate::SeparationEnv<'_>,
    lit: structure::BinaryLiteral,
    coeff: i128,
    raw_terms: &mut Vec<(column::Id, i128)>,
    final_upper: &mut i128,
    cols: &mut Vec<(pf::ColumnPremise, i128)>,
) -> Option<()> {
    if coeff == 0 {
        return Some(());
    }
    let (lt, lc) = separate::literal_restore(lit, coeff)?;
    *final_upper = final_upper.checked_sub(lc)?;
    raw_terms.push(lt);
    let is_neg = lit.polarity == structure::BinaryPolarity::Zero;
    separate::push_local_binary_premises(env.model.problem, lit.column, is_neg, coeff.abs(), cols);
    Some(())
}

fn emit_upper_gub_form(
    env: &separate::SeparationEnv<'_>,
    input: GubFormInput<'_>,
    found: &mut Vec<cut::Cut>,
) {
    let GubFormInput {
        clique,
        spec,
        upper,
        weights,
        rows,
        fixed_cols,
        validity_scope,
        min_viol,
        min_eff,
    } = input;

    // Emit direct clique-literal elimination when minimum `c * y` already exceeds `upper + w_j`.
    if let Some((min_cy, min_side, min_raw)) = spec.min_cy {
        for (&lit, &w_j) in clique.members.iter().zip(weights.iter()) {
            let Some(rhs_j) = upper.checked_add(w_j) else {
                continue;
            };
            if min_cy <= rhs_j {
                continue;
            }
            let Some(((lit_col, lit_coeff), lit_const)) = separate::literal_restore(lit, 1) else {
                continue;
            };
            let Some(fix_upper) = 0_i128.checked_sub(lit_const) else {
                continue;
            };
            let Some(deriv) = exact::Derivation::raw_exact(vec![(lit_col, lit_coeff)], fix_upper)
            else {
                continue;
            };
            let mut cols = fixed_cols.to_vec();
            cols.push((pf::ColumnPremise::new(spec.col, min_side, min_raw), 1_i128));
            let is_neg = lit.polarity == structure::BinaryPolarity::Zero;
            separate::push_local_binary_premises(
                env.model.problem,
                lit.column,
                is_neg,
                1,
                &mut cols,
            );
            let proof = pf::CutProof::combined(
                validity_scope,
                pf::CombinedProof::new(rows.to_vec(), cols, 1, pf::RoundMode::IntegerRounded),
            );
            if let Some(cut) = separate::finalize_cut_with_fallback(
                &deriv,
                cut::SeparatorSlot::Implied,
                env,
                &[],
                proof,
            ) && cut.dynamism().is_some_and(|d| d <= MAX_DYNAMISM)
            {
                let viol = cut.activity(env.relaxation.point) - (cut.upper() as f64);
                let eff = cut.efficacy(env.relaxation.point);
                if viol.is_finite() && viol >= min_viol && eff.is_finite() && eff >= min_eff {
                    found.push(cut);
                }
            }
        }
    }

    let c_abs = spec.coeff.abs();
    if c_abs == 0 {
        return;
    }
    let y_sign = if spec.coeff > 0 { 1_i128 } else { -1_i128 };
    let cap_tightens_any = spec.max_cy.is_some_and(|(u_y, _, _)| {
        u_y < upper
            || weights
                .iter()
                .any(|&w_j| upper.checked_add(w_j).is_some_and(|v| u_y < v))
    });
    if !(spec.is_int && c_abs > 1) && !cap_tightens_any {
        return;
    }

    let effective_cap = |raw: i128, used_flag: &mut bool| -> i128 {
        let capped = match spec.max_cy {
            Some((u_y, _, _)) if u_y < raw => {
                *used_flag = true;
                u_y
            }
            _ => raw,
        };
        if spec.is_int {
            capped.div_euclid(c_abs)
        } else {
            capped
        }
    };

    let y_coeff = if spec.is_int { y_sign } else { spec.coeff };
    let mut raw_terms = Vec::with_capacity(clique.members.len().saturating_add(1));
    raw_terms.push((spec.col, y_coeff));
    let mut cols = fixed_cols.to_vec();
    let mut used_max_bound = false;
    let base_rhs = match clique.sense {
        structure::CliqueSense::ExactlyOne => 0_i128,
        structure::CliqueSense::AtMostOne => effective_cap(upper, &mut used_max_bound),
    };
    let mut final_upper = base_rhs;
    for (&lit, &w_j) in clique.members.iter().zip(weights.iter()) {
        let Some(u_sum) = upper.checked_add(w_j) else {
            return;
        };
        let eff_j = effective_cap(u_sum, &mut used_max_bound);
        let Some(delta) = eff_j.checked_sub(base_rhs) else {
            return;
        };
        let Some(neg_delta) = delta.checked_neg() else {
            return;
        };
        if push_gub_literal_term(
            env,
            lit,
            neg_delta,
            &mut raw_terms,
            &mut final_upper,
            &mut cols,
        )
        .is_none()
        {
            return;
        }
    }

    if used_max_bound && let Some((_, max_side, max_raw)) = spec.max_cy {
        cols.push((pf::ColumnPremise::new(spec.col, max_side, max_raw), 1));
    }

    let Some(deriv) = exact::Derivation::raw_exact(raw_terms, final_upper) else {
        return;
    };
    let round_mode = if spec.is_int {
        pf::RoundMode::IntegerRounded
    } else {
        pf::RoundMode::Exact
    };
    let proof = pf::CutProof::combined(
        validity_scope,
        pf::CombinedProof::new(rows.to_vec(), cols, 1, round_mode),
    );
    if let Some(cut) =
        separate::finalize_cut_with_fallback(&deriv, cut::SeparatorSlot::Implied, env, &[], proof)
        && cut.dynamism().is_some_and(|d| d <= MAX_DYNAMISM)
    {
        let viol = cut.activity(env.relaxation.point) - (cut.upper() as f64);
        let eff = cut.efficacy(env.relaxation.point);
        if viol.is_finite() && viol >= min_viol && eff.is_finite() && eff >= min_eff {
            found.push(cut);
        }
    }
}
