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
use milp_lp::structure::{self, graph};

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
