//! Implied-bound and variable-upper-bound cuts over [`milp_lp::structure::Structure`].
//!
//! # References
//!
//! - Karla L. Hoffman, Manfred Padberg (1991). Improving LP-representations of zero-one linear
//!   programs for branch-and-cut. ORSA Journal on Computing 3(2):121-134.
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität
//!   Berlin. Published by Cuvillier, Göttingen, 2009.

use std::collections::BTreeMap;

use milp_core::domain;
use milp_core::model::{column as model_col, row as model_row};
use milp_core::space::validity;
use milp_lp::structure::{self, graph, tables};

use crate::{cut, exact, separate, settings};

const STRICT_TOL: f64 = 1e-9;

#[derive(Clone, Copy)]
enum BinaryValue {
    Zero,
    One,
}

#[derive(Clone, Copy)]
struct BinaryTrigger {
    binary: model_col::Id,
    when: BinaryValue,
}

#[derive(Clone, Copy)]
struct BoundTarget {
    col: model_col::Id,
    side: domain::Side,
    implied_val: i64,
    global_end: i64,
}

#[derive(Clone, Copy)]
struct CandidateMeta {
    support_row: Option<model_row::Id>,
    validity: validity::Validity,
    score: f64,
}

#[derive(Clone, Copy)]
struct ImpliedCandidate {
    trigger: BinaryTrigger,
    target: BoundTarget,
    meta: CandidateMeta,
}

/// Separates violated implied-bound, probing, and variable-upper-bound inequalities from
/// [`milp_lp::structure::Structure`].
#[must_use]
pub fn separate(env: &separate::SeparationEnv<'_>) -> separate::SeparationResult {
    let mut work = 0_u64;
    let mut found = Vec::new();
    let mut by_side: BTreeMap<(model_col::Id, domain::Side), Vec<ImpliedCandidate>> =
        BTreeMap::new();

    // 1. VUB entries: `x <= factor * y + offset` => `x - factor * y <= offset`.
    for entry in env.model.structure.vubs.iter() {
        if env.is_cancelled() {
            return separate::SeparationResult::cancelled(found, work);
        }
        if work >= env.control.budget {
            break;
        }
        work = work.saturating_add(1);
        if !structure::is_valid_at(entry.validity, env.scope.level, env.scope.lineage) {
            continue;
        }
        if !separate::is_binary_column(env.model.problem, env.relaxation.col_sides, entry.binary) {
            continue;
        }
        let mut col_premises = Vec::new();
        separate::push_local_binary_premises(
            env.model.problem,
            entry.binary,
            false,
            entry.factor.abs(),
            &mut col_premises,
        );
        let (rows, row_val) = separate::find_vub_row_premise(env, &[], *entry)
            .unwrap_or((Vec::new(), entry.validity));
        if let Some(joined) =
            separate::join_validity(env.scope.validity, entry.validity, env.scope.lineage)
                .and_then(|v| separate::join_validity(v, row_val, env.scope.lineage))
            && let Some(neg_factor) = entry.factor.checked_neg()
            && let Some(deriv) = exact::Derivation::new(
                [(entry.variable, 1_i128), (entry.binary, neg_factor)],
                entry.offset,
            )
        {
            let proof = cut::CutProof::combined(
                joined,
                cut::CombinedProof::new(rows, col_premises, 1, cut::RoundMode::Exact),
            );
            if let Some(cut) = deriv.into_cut(
                cut::SeparatorSlot::Implied,
                env.model.problem,
                env.relaxation.col_sides,
                proof,
            ) && cut.activity(env.relaxation.point) > (cut.upper() as f64) + STRICT_TOL
            {
                found.push(cut);
            }
        }
    }

    // 2. Binary implications `y == 0/1 => x <=/>= b`.
    for rec in env.model.structure.implications.records() {
        if env.is_cancelled() {
            return separate::SeparationResult::cancelled(found, work);
        }
        if work >= env.control.budget {
            break;
        }
        work = work.saturating_add(1);
        if !structure::is_valid_at(rec.validity, env.scope.level, env.scope.lineage) {
            continue;
        }
        if !separate::is_binary_column(env.model.problem, env.relaxation.col_sides, rec.antecedent)
        {
            continue;
        }
        let Some(joined) =
            separate::join_validity(env.scope.validity, rec.validity, env.scope.lineage)
        else {
            continue;
        };
        for (when, imp_opt) in [
            (BinaryValue::One, rec.when_one),
            (BinaryValue::Zero, rec.when_zero),
        ] {
            let Some(imp) = imp_opt else {
                continue;
            };
            collect_implication_candidate(
                env,
                BinaryTrigger {
                    binary: rec.antecedent,
                    when,
                },
                imp,
                rec.support_row,
                joined,
                &mut by_side,
            );
        }
    }

    // 3. Binary probing deductions (infeasible branch fixings and implied tightenings).
    for probe in env.model.structure.probing.records() {
        if env.is_cancelled() {
            return separate::SeparationResult::cancelled(found, work);
        }
        if work >= env.control.budget {
            break;
        }
        work = work.saturating_add(1);
        if !structure::is_valid_at(probe.validity, env.scope.level, env.scope.lineage) {
            continue;
        }
        if !separate::is_binary_column(env.model.problem, env.relaxation.col_sides, probe.binary) {
            continue;
        }
        let Some(joined) =
            separate::join_validity(env.scope.validity, probe.validity, env.scope.lineage)
        else {
            continue;
        };
        match probe.outcome {
            graph::ProbingBranchOutcome::InfeasibleBranch => {
                let deriv = if probe.fixed_value == 0 {
                    exact::Derivation::new([(probe.binary, -1_i128)], -1)
                } else if probe.fixed_value == 1 {
                    exact::Derivation::new([(probe.binary, 1_i128)], 0)
                } else {
                    None
                };
                if let Some(deriv) = deriv {
                    let proof = cut::CutProof::combined(
                        joined,
                        cut::CombinedProof::new(
                            Vec::new(),
                            Vec::new(),
                            1,
                            cut::RoundMode::IntegerRounded,
                        ),
                    );
                    if let Some(cut) = deriv.into_cut(
                        cut::SeparatorSlot::Implied,
                        env.model.problem,
                        env.relaxation.col_sides,
                        proof,
                    ) && cut.activity(env.relaxation.point) > (cut.upper() as f64) + STRICT_TOL
                    {
                        found.push(cut);
                    }
                }
            }
            graph::ProbingBranchOutcome::Tightened => {
                let when = if probe.fixed_value == 1 {
                    BinaryValue::One
                } else {
                    BinaryValue::Zero
                };
                for &imp in &probe.implied {
                    collect_implication_candidate(
                        env,
                        BinaryTrigger {
                            binary: probe.binary,
                            when,
                        },
                        imp,
                        None,
                        joined,
                        &mut by_side,
                    );
                }
            }
            _ => {}
        }
    }

    // Emit per-side implied cuts according to `ImpliedConfig`.
    let per_side = env.control.settings.implied.per_side;
    for ((_, side), mut candidates) in by_side {
        candidates.sort_by(|l, r| match side {
            domain::Side::Upper => l
                .meta
                .score
                .total_cmp(&r.meta.score)
                .then_with(|| l.trigger.binary.cmp(&r.trigger.binary)),
            domain::Side::Lower => r
                .meta
                .score
                .total_cmp(&l.meta.score)
                .then_with(|| l.trigger.binary.cmp(&r.trigger.binary)),
        });
        if per_side == settings::ImpliedPerSide::Tightest {
            candidates.truncate(1);
        }
        for cand in candidates {
            if let Some(cut) = build_implication_cut(env, cand) {
                found.push(cut);
            }
        }
    }

    // 3. GUB links `target_coeff * target - sum(w_j * lit_j) in [lo, hi]` over cliques.
    emit_gub_link_cuts(env, &mut work, &mut found);

    let min_eff = env.control.settings.implied.min_efficacy.approximate();
    let mut ranked: Vec<(f64, usize, cut::Cut)> = found
        .into_iter()
        .enumerate()
        .filter_map(|(idx, cut)| {
            let eff = cut.efficacy(env.relaxation.point);
            (eff.is_finite() && eff >= min_eff).then_some((eff, idx, cut))
        })
        .collect();
    ranked.sort_by(|l, r| r.0.total_cmp(&l.0).then_with(|| l.1.cmp(&r.1)));
    ranked.truncate(env.control.settings.implied.per_round.as_usize());
    ranked.sort_by_key(|&(_, idx, _)| idx);

    separate::SeparationResult::completed(ranked.into_iter().map(|(_, _, cut)| cut).collect(), work)
}

fn collect_implication_candidate(
    env: &separate::SeparationEnv<'_>,
    trigger: BinaryTrigger,
    imp: graph::BoundImplication,
    support_row: Option<model_row::Id>,
    scope: validity::Validity,
    by_side: &mut BTreeMap<(model_col::Id, domain::Side), Vec<ImpliedCandidate>>,
) {
    if imp.column == trigger.binary {
        return;
    }
    let Some(col_sides) = env.relaxation.col_sides.get(imp.column.slot()) else {
        return;
    };
    if col_sides.bounds.is_fixed() {
        return;
    }
    let global_end = match imp.side {
        domain::Side::Upper => col_sides.exact_upper(),
        domain::Side::Lower => col_sides.exact_lower(),
    };
    let Some(end) = global_end else {
        return;
    };
    let y_val = env
        .relaxation
        .point
        .get(trigger.binary.slot())
        .copied()
        .unwrap_or(0.0);
    let x_val = env
        .relaxation
        .point
        .get(imp.column.slot())
        .copied()
        .unwrap_or(0.0);
    let false_by = match trigger.when {
        BinaryValue::One => 1.0 - y_val,
        BinaryValue::Zero => y_val,
    };
    let beta = imp.value as f64;
    let score = beta + (end as f64 - beta) * false_by;
    let broken = match imp.side {
        domain::Side::Upper => x_val > score + STRICT_TOL && imp.value < end,
        domain::Side::Lower => x_val < score - STRICT_TOL && imp.value > end,
    };
    if broken {
        by_side
            .entry((imp.column, imp.side))
            .or_default()
            .push(ImpliedCandidate {
                trigger,
                target: BoundTarget {
                    col: imp.column,
                    side: imp.side,
                    implied_val: imp.value,
                    global_end: end,
                },
                meta: CandidateMeta {
                    support_row,
                    validity: scope,
                    score,
                },
            });
    }
}

fn build_implication_cut(
    env: &separate::SeparationEnv<'_>,
    cand: ImpliedCandidate,
) -> Option<cut::Cut> {
    let end = i128::from(cand.target.global_end);
    let imp = i128::from(cand.target.implied_val);
    let (terms, upper) = match (cand.target.side, cand.trigger.when) {
        (domain::Side::Upper, BinaryValue::One) => {
            let delta = end.checked_sub(imp)?;
            (
                [(cand.target.col, 1_i128), (cand.trigger.binary, delta)],
                end,
            )
        }
        (domain::Side::Upper, BinaryValue::Zero) => {
            let delta = imp.checked_sub(end)?;
            (
                [(cand.target.col, 1_i128), (cand.trigger.binary, delta)],
                imp,
            )
        }
        (domain::Side::Lower, BinaryValue::One) => {
            let delta = imp.checked_sub(end)?;
            (
                [(cand.target.col, -1_i128), (cand.trigger.binary, delta)],
                end.checked_neg()?,
            )
        }
        (domain::Side::Lower, BinaryValue::Zero) => {
            let delta = end.checked_sub(imp)?;
            (
                [(cand.target.col, -1_i128), (cand.trigger.binary, delta)],
                imp.checked_neg()?,
            )
        }
    };
    let deriv = exact::Derivation::new(terms, upper)?;
    let rows = cand
        .meta
        .support_row
        .and_then(|row| {
            let row_def = env.model.problem.rows().get(row)?;
            let row_sides = env.relaxation.row_sides.get(row.slot())?;
            let coeff = row_def
                .terms()
                .iter()
                .find(|&&(c, _)| c == cand.target.col)
                .map(|&(_, a)| a)?;
            let same_sense = match cand.target.side {
                domain::Side::Upper => coeff > 0,
                domain::Side::Lower => coeff < 0,
            };
            let (row_side, row_rhs) = if same_sense {
                (domain::Side::Upper, row_sides.exact_upper()?)
            } else {
                (domain::Side::Lower, row_sides.exact_lower()?)
            };
            Some(vec![(
                cut::RowPremise::problem(row, row_side, 1, row_rhs),
                1,
            )])
        })
        .unwrap_or_default();
    let cols = vec![(
        cut::ColumnPremise::new(cand.target.col, cand.target.side, cand.target.global_end),
        1_i128,
    )];
    let proof = cut::CutProof::combined(
        cand.meta.validity,
        cut::CombinedProof::new(rows, cols, 1, cut::RoundMode::Exact),
    );

    deriv.into_cut(
        cut::SeparatorSlot::Implied,
        env.model.problem,
        env.relaxation.col_sides,
        proof,
    )
}

#[derive(Clone, Copy)]
struct TargetBoundSpec {
    col: model_col::Id,
    is_int: bool,
    coeff: i128,
    min_cy: Option<(i128, domain::Side, i64)>,
    max_cy: Option<(i128, domain::Side, i64)>,
}

#[derive(Clone, Copy)]
struct GubFormInput<'a> {
    link: &'a tables::GubLink,
    spec: TargetBoundSpec,
    upper: i128,
    weights: &'a [i128],
    rows: &'a [(cut::RowPremise, i128)],
    validity_scope: validity::Validity,
}

fn emit_gub_link_cuts(
    env: &separate::SeparationEnv<'_>,
    work: &mut u64,
    found: &mut Vec<cut::Cut>,
) {
    for link in env.model.structure.gub_links.records() {
        if env.is_cancelled() || *work >= env.control.budget {
            break;
        }
        *work = work.saturating_add(1);
        if link.target_coeff == 0
            || link.terms.is_empty()
            || !structure::is_valid_at(link.validity, env.scope.level, env.scope.lineage)
        {
            continue;
        }
        let Some(joined) =
            separate::join_validity(env.scope.validity, link.validity, env.scope.lineage)
        else {
            continue;
        };
        let Some(target_def) = env.model.problem.columns().get(link.target) else {
            continue;
        };
        let Some(&target_sides) = env.relaxation.col_sides.get(link.target.slot()) else {
            continue;
        };
        let all_bins_valid = link.terms.iter().all(|term| {
            term.literal.column != link.target
                && separate::is_binary_column(
                    env.model.problem,
                    env.relaxation.col_sides,
                    term.literal.column,
                )
        });
        if !all_bins_valid {
            continue;
        }

        let target_is_int = target_def.integrality() == model_col::Integrality::Integer;
        let lo_y = target_sides.exact_lower().map(i128::from);
        let hi_y = target_sides.exact_upper().map(i128::from);
        let (min_cy, max_cy) = if link.target_coeff > 0 {
            (
                lo_y.zip(target_sides.exact_lower()).and_then(|(v, raw)| {
                    Some((link.target_coeff.checked_mul(v)?, domain::Side::Lower, raw))
                }),
                hi_y.zip(target_sides.exact_upper()).and_then(|(v, raw)| {
                    Some((link.target_coeff.checked_mul(v)?, domain::Side::Upper, raw))
                }),
            )
        } else {
            (
                hi_y.zip(target_sides.exact_upper()).and_then(|(v, raw)| {
                    Some((link.target_coeff.checked_mul(v)?, domain::Side::Upper, raw))
                }),
                lo_y.zip(target_sides.exact_lower()).and_then(|(v, raw)| {
                    Some((link.target_coeff.checked_mul(v)?, domain::Side::Lower, raw))
                }),
            )
        };

        let Some(row_sides) = env.relaxation.row_sides.get(link.row.slot()) else {
            continue;
        };
        let Some(row_def) = env.model.problem.rows().get(link.row) else {
            continue;
        };
        let raw_c = row_def
            .terms()
            .iter()
            .find(|&&(c, _)| c == link.target)
            .map_or(0_i64, |&(_, a)| a);
        let same_sign = raw_c != 0 && (i128::from(raw_c) > 0) == (link.target_coeff > 0);
        let clique_premise = link.clique_row.and_then(|crow| {
            let c_sides = env.relaxation.row_sides.get(crow.slot())?;
            if let Some(hi) = c_sides.exact_upper() {
                Some((
                    cut::RowPremise::problem(crow, domain::Side::Upper, 1, hi),
                    1_i128,
                ))
            } else {
                c_sides.exact_lower().map(|lo| {
                    (
                        cut::RowPremise::problem(crow, domain::Side::Lower, 1, lo),
                        1_i128,
                    )
                })
            }
        });

        let build_rows = |side: domain::Side| -> Option<Vec<(cut::RowPremise, i128)>> {
            let bound_val = match side {
                domain::Side::Upper => row_sides.exact_upper()?,
                domain::Side::Lower => row_sides.exact_lower()?,
            };
            let mut r = vec![(
                cut::RowPremise::problem(link.row, side, 1, bound_val),
                1_i128,
            )];
            if let Some(cp) = clique_premise {
                r.push(cp);
            }
            Some(r)
        };

        if let Some(u) = link.upper {
            let side = if same_sign {
                domain::Side::Upper
            } else {
                domain::Side::Lower
            };
            if let Some(base_rows) = build_rows(side) {
                let weights: Vec<i128> = link.terms.iter().map(|t| t.weight).collect();
                let spec = TargetBoundSpec {
                    col: link.target,
                    is_int: target_is_int,
                    coeff: link.target_coeff,
                    min_cy,
                    max_cy,
                };
                emit_upper_gub_form(
                    env,
                    GubFormInput {
                        link,
                        spec,
                        upper: u,
                        weights: &weights,
                        rows: &base_rows,
                        validity_scope: joined,
                    },
                    found,
                );
            }
        }
        if let Some(l) = link.lower
            && let (Some(neg_c), Some(neg_l)) = (link.target_coeff.checked_neg(), l.checked_neg())
        {
            let side = if same_sign {
                domain::Side::Lower
            } else {
                domain::Side::Upper
            };
            if let Some(base_rows) = build_rows(side) {
                let neg_weights: Option<Vec<i128>> =
                    link.terms.iter().map(|t| t.weight.checked_neg()).collect();
                if let Some(weights) = neg_weights {
                    let flipped_min =
                        max_cy.and_then(|(v, s, raw)| Some((v.checked_neg()?, s, raw)));
                    let flipped_max =
                        min_cy.and_then(|(v, s, raw)| Some((v.checked_neg()?, s, raw)));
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
                            link,
                            spec,
                            upper: neg_l,
                            weights: &weights,
                            rows: &base_rows,
                            validity_scope: joined,
                        },
                        found,
                    );
                }
            }
        }
    }
}

fn push_gub_literal_term(
    env: &separate::SeparationEnv<'_>,
    lit: graph::BinaryLiteral,
    coeff: i128,
    raw_terms: &mut Vec<(model_col::Id, i128)>,
    final_upper: &mut i128,
    cols: &mut Vec<(cut::ColumnPremise, i128)>,
) -> Option<()> {
    if coeff == 0 {
        return Some(());
    }
    let (lt, lc) = separate::literal_restore(lit, coeff)?;
    *final_upper = final_upper.checked_sub(lc)?;
    raw_terms.push(lt);
    let is_neg = lit.polarity == graph::LiteralPolarity::Negative;
    separate::push_local_binary_premises(env.model.problem, lit.column, is_neg, coeff.abs(), cols);
    Some(())
}

fn emit_upper_gub_form(
    env: &separate::SeparationEnv<'_>,
    input: GubFormInput<'_>,
    found: &mut Vec<cut::Cut>,
) {
    let GubFormInput {
        link,
        spec,
        upper,
        weights,
        rows,
        validity_scope,
    } = input;

    // Emit direct clique-literal elimination when minimum `c * y` already exceeds `upper + w_j`.
    if let Some((min_cy, min_side, min_raw)) = spec.min_cy {
        for (term, &w_j) in link.terms.iter().zip(weights.iter()) {
            let Some(rhs_j) = upper.checked_add(w_j) else {
                continue;
            };
            if min_cy <= rhs_j {
                continue;
            }
            let Some(((lit_col, lit_coeff), lit_const)) =
                separate::literal_restore(term.literal, 1)
            else {
                continue;
            };
            let Some(fix_upper) = 0_i128.checked_sub(lit_const) else {
                continue;
            };
            let Some(deriv) = exact::Derivation::new([(lit_col, lit_coeff)], fix_upper) else {
                continue;
            };
            let mut cols = vec![(cut::ColumnPremise::new(spec.col, min_side, min_raw), 1_i128)];
            let is_neg = term.literal.polarity == graph::LiteralPolarity::Negative;
            separate::push_local_binary_premises(
                env.model.problem,
                term.literal.column,
                is_neg,
                1,
                &mut cols,
            );
            let proof = cut::CutProof::combined(
                validity_scope,
                cut::CombinedProof::new(rows.to_vec(), cols, 1, cut::RoundMode::IntegerRounded),
            );
            if let Some(cut) = deriv.into_cut(
                cut::SeparatorSlot::Implied,
                env.model.problem,
                env.relaxation.col_sides,
                proof,
            ) && cut.activity(env.relaxation.point) > (cut.upper() as f64) + STRICT_TOL
            {
                found.push(cut);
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
    let mut raw_terms = Vec::with_capacity(link.terms.len().saturating_add(1));
    raw_terms.push((spec.col, y_coeff));
    let mut cols = Vec::new();
    let mut used_max_bound = false;
    let base_rhs = match link.clique_sense {
        graph::CliqueSense::ExactlyOne => 0_i128,
        graph::CliqueSense::AtMostOne => effective_cap(upper, &mut used_max_bound),
        _ => return,
    };
    let mut final_upper = base_rhs;
    for (term, &w_j) in link.terms.iter().zip(weights.iter()) {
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
            term.literal,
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
        cols.push((cut::ColumnPremise::new(spec.col, max_side, max_raw), 1));
    }

    let Some(deriv) = exact::Derivation::new(raw_terms, final_upper) else {
        return;
    };
    let round_mode = if spec.is_int {
        cut::RoundMode::IntegerRounded
    } else {
        cut::RoundMode::Exact
    };
    let proof = cut::CutProof::combined(
        validity_scope,
        cut::CombinedProof::new(rows.to_vec(), cols, 1, round_mode),
    );
    if let Some(cut) = deriv.into_cut(
        cut::SeparatorSlot::Implied,
        env.model.problem,
        env.relaxation.col_sides,
        proof,
    ) && cut.activity(env.relaxation.point) > (cut.upper() as f64) + STRICT_TOL
    {
        found.push(cut);
    }
}
