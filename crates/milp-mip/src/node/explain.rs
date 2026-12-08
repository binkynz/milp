//! Exact integer row-implication and Farkas contradiction explanation helpers.

use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_traits::{Signed as _, Zero as _};

use milp_core::domain;
use milp_core::model::{column, level, problem, row};
use milp_core::space::validity;

use crate::node::{conflict, learn, trail};

pub(crate) fn empty_resolution() -> learn::ResolutionOutcome {
    learn::ResolutionOutcome {
        learned_clause: None,
        learned_columns: Vec::new(),
        lbd: 0,
        steps: 0,
    }
}

pub(crate) fn insert_premise(
    premises: &mut BTreeMap<(column::Id, domain::Side), i64>,
    lit: trail::Literal,
) {
    premises
        .entry((lit.column, lit.side))
        .and_modify(|v| match lit.side {
            domain::Side::Lower => *v = (*v).max(lit.value),
            domain::Side::Upper => *v = (*v).min(lit.value),
        })
        .or_insert(lit.value);
}

pub(crate) fn is_integer_column(problem: &problem::MipProblem, col: column::Id) -> bool {
    problem
        .columns()
        .get(col)
        .is_some_and(|c| c.integrality() == column::Integrality::Integer)
}

pub(crate) fn has_continuous_premise(
    premises: &BTreeMap<(column::Id, domain::Side), i64>,
    problem: &problem::MipProblem,
) -> bool {
    premises
        .keys()
        .any(|&(col, _)| !is_integer_column(problem, col))
}

pub(crate) fn is_root_bound(
    problem: &problem::MipProblem,
    col: column::Id,
    side: domain::Side,
    val: i64,
) -> bool {
    let Some(col_def) = problem.columns().get(col) else {
        return false;
    };
    match side {
        domain::Side::Lower => col_def
            .lower()
            .finite()
            .is_some_and(|root_lo| val <= root_lo),
        domain::Side::Upper => col_def
            .upper()
            .finite()
            .is_some_and(|root_hi| val >= root_hi),
    }
}

pub(crate) fn insert_non_root_premise(
    problem: &problem::MipProblem,
    premises: &mut BTreeMap<(column::Id, domain::Side), i64>,
    lit: trail::Literal,
) {
    if !is_root_bound(problem, lit.column, lit.side, lit.value) {
        insert_premise(premises, lit);
    }
}

pub(crate) const fn entry_establishes(entry: &trail::TrailEntry, val: i64) -> bool {
    let met_before = match entry.side {
        domain::Side::Lower => {
            matches!(entry.previous_origin.lower, trail::BoundOrigin::Exact)
                && entry.previous.lower() >= val
        }
        domain::Side::Upper => {
            matches!(entry.previous_origin.upper, trail::BoundOrigin::Exact)
                && entry.previous.upper() <= val
        }
    };
    let met_after = match entry.side {
        domain::Side::Lower => entry.new_value >= val,
        domain::Side::Upper => entry.new_value <= val,
    };

    !met_before && met_after
}

pub(crate) fn is_premise_at_current(
    col: column::Id,
    side: domain::Side,
    val: i64,
    entries: &[trail::TrailEntry],
    depth: u32,
) -> bool {
    premise_depth(col, side, val, entries) >= depth
}

pub(crate) fn count_at_current_depth(
    premises: &BTreeMap<(column::Id, domain::Side), i64>,
    entries: &[trail::TrailEntry],
    depth: u32,
) -> usize {
    premises
        .iter()
        .filter(|&(&(col, side), &val)| is_premise_at_current(col, side, val, entries, depth))
        .count()
}

pub(crate) fn premise_depth(
    col: column::Id,
    side: domain::Side,
    val: i64,
    entries: &[trail::TrailEntry],
) -> u32 {
    for entry in entries {
        if entry.column == col && entry.side == side && entry_establishes(entry, val) {
            return entry.depth;
        }
    }

    0
}

pub(crate) fn earliest_symmetry_depth(entries: &[trail::TrailEntry]) -> Option<u32> {
    entries
        .iter()
        .find(|e| {
            matches!(
                e.reason,
                trail::TrailReason::Symmetry | trail::TrailReason::Order
            )
        })
        .map(|e| e.depth)
}

pub(crate) fn premise_tainted_by_symmetry(
    col: column::Id,
    side: domain::Side,
    val: i64,
    entries: &[trail::TrailEntry],
    earliest_sym_depth: Option<u32>,
) -> bool {
    let matching_entry = entries
        .iter()
        .find(|entry| entry.column == col && entry.side == side && entry_establishes(entry, val));
    let Some(entry) = matching_entry else {
        return false;
    };
    if matches!(
        entry.reason,
        trail::TrailReason::Symmetry | trail::TrailReason::Order
    ) {
        return true;
    }
    if let Some(sym_d) = earliest_sym_depth {
        return entry.depth >= sym_d
            && !matches!(
                entry.reason,
                trail::TrailReason::Root
                    | trail::TrailReason::Branch
                    | trail::TrailReason::GlobalFixing
            );
    }

    false
}

pub(crate) fn compute_clause_lbd_if_untainted(
    lits: &[trail::Literal],
    problem: &problem::MipProblem,
    trail: &trail::DomainTrail,
    probe: Option<learn::ProbeLiteral>,
) -> Option<u16> {
    let entries = trail.entries();
    let earliest_sym = earliest_symmetry_depth(entries);
    let mut distinct_depths: BTreeSet<u32> = BTreeSet::new();
    let mut untracked = 0_usize;

    for &lit in lits {
        let neg = lit.negated_if_integer(problem)?;
        if premise_tainted_by_symmetry(neg.column, neg.side, neg.value, entries, earliest_sym) {
            return None;
        }
        let satisfied_on_trail = trail
            .bounds(neg.column)
            .zip(trail.origin(neg.column))
            .is_some_and(|(b, orig)| match neg.side {
                domain::Side::Lower => {
                    orig.lower == trail::BoundOrigin::Exact && b.lower() >= neg.value
                }
                domain::Side::Upper => {
                    orig.upper == trail::BoundOrigin::Exact && b.upper() <= neg.value
                }
            });
        if satisfied_on_trail {
            let d = premise_depth(neg.column, neg.side, neg.value, entries);
            if d > 0 {
                distinct_depths.insert(d);
            }
        } else if let Some(p) = probe
            && p.column == neg.column
            && p.side == neg.side
            && match neg.side {
                domain::Side::Lower => p.value >= neg.value,
                domain::Side::Upper => p.value <= neg.value,
            }
        {
            if p.depth > 0 {
                distinct_depths.insert(p.depth);
            }
        } else {
            untracked = untracked.saturating_add(1);
        }
    }

    let lbd = distinct_depths.len().saturating_add(untracked).max(1);

    Some(u16::try_from(lbd).unwrap_or(u16::MAX))
}

#[derive(Clone, Copy)]
pub(crate) struct RedundancyCheck<'a> {
    pub problem: &'a problem::MipProblem,
    pub entries: &'a [trail::TrailEntry],
    pub depth: u32,
    pub clauses: &'a conflict::ConflictClauseStore,
    pub premises: &'a BTreeMap<(column::Id, domain::Side), i64>,
    pub level: level::Id,
}

pub(crate) fn is_redundant_clause_premise(
    target: trail::Literal,
    ctx: RedundancyCheck<'_>,
    scope: &mut validity::Validity,
) -> bool {
    let key = (target.column, target.side);
    let val = target.value;
    let Some(entry) = ctx.entries.iter().find(|entry| {
        entry.column == key.0
            && entry.side == key.1
            && entry.depth < ctx.depth
            && entry_establishes(entry, val)
    }) else {
        return false;
    };
    if let trail::TrailReason::Clause { id } = entry.reason
        && let Some(clause) = ctx.clauses.get(id)
    {
        let Some(joined) = scope
            .join(clause.validity)
            .and_then(|s| s.join(entry.validity))
        else {
            return false;
        };
        if !joined.reach().holds_at(ctx.level) {
            return false;
        }
        let redundant = clause.literals.iter().all(|lit| {
            if lit.column == key.0 && lit.side == key.1 {
                return true;
            }
            lit.negated_if_integer(ctx.problem)
                .and_then(|neg| ctx.premises.get(&(neg.column, neg.side)).map(|&v| (neg, v)))
                .is_some_and(|(neg, pv)| match neg.side {
                    domain::Side::Lower => pv >= neg.value,
                    domain::Side::Upper => pv <= neg.value,
                })
        });
        if redundant {
            *scope = joined;
            return true;
        }
    }

    false
}

pub(crate) fn explain_row_contradiction(
    row_def: &row::Row,
    problem: &problem::MipProblem,
    trail: &trail::DomainTrail,
    out: &mut BTreeMap<(column::Id, domain::Side), i64>,
) -> bool {
    let (lo, hi) = row_def.bounds();
    if let Some(upper) = hi {
        let mut min_act = 0_i128;
        let mut ok = true;
        for &(col, coeff) in row_def.terms() {
            if coeff == 0 {
                continue;
            }
            let Some(b) = trail.bounds(col) else {
                ok = false;
                break;
            };
            let (v, exact) = if coeff > 0 {
                (b.lower(), trail.is_lower_exact(col))
            } else {
                (b.upper(), trail.is_upper_exact(col))
            };
            if !exact {
                ok = false;
                break;
            }
            if let Some(p) = i128::from(coeff).checked_mul(i128::from(v))
                && let Some(sum) = min_act.checked_add(p)
            {
                min_act = sum;
            } else {
                ok = false;
                break;
            }
        }
        if ok && min_act > i128::from(upper) {
            for &(col, coeff) in row_def.terms() {
                if coeff != 0
                    && let Some(b) = trail.bounds(col)
                {
                    if coeff > 0 {
                        insert_non_root_premise(
                            problem,
                            out,
                            trail::Literal::new(col, domain::Side::Lower, b.lower()),
                        );
                    } else {
                        insert_non_root_premise(
                            problem,
                            out,
                            trail::Literal::new(col, domain::Side::Upper, b.upper()),
                        );
                    }
                }
            }
            return true;
        }
    }
    if let Some(lower) = lo {
        let mut max_act = 0_i128;
        let mut ok = true;
        for &(col, coeff) in row_def.terms() {
            if coeff == 0 {
                continue;
            }
            let Some(b) = trail.bounds(col) else {
                ok = false;
                break;
            };
            let (v, exact) = if coeff > 0 {
                (b.upper(), trail.is_upper_exact(col))
            } else {
                (b.lower(), trail.is_lower_exact(col))
            };
            if !exact {
                ok = false;
                break;
            }
            if let Some(p) = i128::from(coeff).checked_mul(i128::from(v))
                && let Some(sum) = max_act.checked_add(p)
            {
                max_act = sum;
            } else {
                ok = false;
                break;
            }
        }
        if ok && max_act < i128::from(lower) {
            for &(col, coeff) in row_def.terms() {
                if coeff != 0
                    && let Some(b) = trail.bounds(col)
                {
                    if coeff > 0 {
                        insert_non_root_premise(
                            problem,
                            out,
                            trail::Literal::new(col, domain::Side::Upper, b.upper()),
                        );
                    } else {
                        insert_non_root_premise(
                            problem,
                            out,
                            trail::Literal::new(col, domain::Side::Lower, b.lower()),
                        );
                    }
                }
            }
            return true;
        }
    }

    false
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TargetIntegrality {
    Continuous,
    Integer,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RowTarget {
    pub column: column::Id,
    pub side: domain::Side,
    pub value: i64,
    pub integrality: TargetIntegrality,
}

pub(crate) fn explain_row_implication(
    problem: &problem::MipProblem,
    row_def: &row::Row,
    boxes: &[domain::Bounds],
    origins: &[trail::BoxOrigin],
    target: RowTarget,
    out: &mut BTreeMap<(column::Id, domain::Side), i64>,
) -> bool {
    let target_col = target.column;
    let target_side = target.side;
    let target_val = target.value;
    let target_integrality = target.integrality;
    let target_coeff = row_def
        .terms()
        .iter()
        .find(|&&(c, coeff)| c == target_col && coeff != 0)
        .map(|&(_, coeff)| coeff);
    let Some(a_t) = target_coeff else {
        return false;
    };
    let (lo, hi) = row_def.bounds();

    // Check upper row: sum a_j x_j <= upper.
    let upper_matches_side = matches!(
        (target_side, a_t > 0),
        (domain::Side::Upper, true) | (domain::Side::Lower, false)
    );
    if upper_matches_side && let Some(upper) = hi {
        let mut min_other = 0_i128;
        let mut ok = true;
        for &(col, coeff) in row_def.terms() {
            if col == target_col || coeff == 0 {
                continue;
            }
            let (Some(b), Some(orig)) = (
                boxes.get(col.slot()).copied(),
                origins.get(col.slot()).copied(),
            ) else {
                ok = false;
                break;
            };
            let (v, exact) = if coeff > 0 {
                (b.lower(), orig.lower == trail::BoundOrigin::Exact)
            } else {
                (b.upper(), orig.upper == trail::BoundOrigin::Exact)
            };
            if !exact {
                ok = false;
                break;
            }
            if let Some(p) = i128::from(coeff).checked_mul(i128::from(v))
                && let Some(sum) = min_other.checked_add(p)
            {
                min_other = sum;
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            let proves = match target_integrality {
                TargetIntegrality::Integer => {
                    let adj = match target_side {
                        domain::Side::Upper => i128::from(target_val).checked_add(1),
                        domain::Side::Lower => i128::from(target_val).checked_sub(1),
                    };
                    adj.and_then(|v| i128::from(a_t).checked_mul(v))
                        .and_then(|t| min_other.checked_add(t))
                        .is_some_and(|lhs| lhs > i128::from(upper))
                }
                TargetIntegrality::Continuous => i128::from(a_t)
                    .checked_mul(i128::from(target_val))
                    .and_then(|t| min_other.checked_add(t))
                    .is_some_and(|lhs| lhs >= i128::from(upper)),
            };
            if proves {
                for &(col, coeff) in row_def.terms() {
                    if col == target_col || coeff == 0 {
                        continue;
                    }
                    if let Some(b) = boxes.get(col.slot()).copied() {
                        if coeff > 0 {
                            insert_non_root_premise(
                                problem,
                                out,
                                trail::Literal::new(col, domain::Side::Lower, b.lower()),
                            );
                        } else {
                            insert_non_root_premise(
                                problem,
                                out,
                                trail::Literal::new(col, domain::Side::Upper, b.upper()),
                            );
                        }
                    }
                }
                return true;
            }
        }
    }

    // Check lower row: sum a_j x_j >= lower.
    let lower_matches_side = matches!(
        (target_side, a_t > 0),
        (domain::Side::Lower, true) | (domain::Side::Upper, false)
    );
    if lower_matches_side && let Some(lower) = lo {
        let mut max_other = 0_i128;
        let mut ok = true;
        for &(col, coeff) in row_def.terms() {
            if col == target_col || coeff == 0 {
                continue;
            }
            let (Some(b), Some(orig)) = (
                boxes.get(col.slot()).copied(),
                origins.get(col.slot()).copied(),
            ) else {
                ok = false;
                break;
            };
            let (v, exact) = if coeff > 0 {
                (b.upper(), orig.upper == trail::BoundOrigin::Exact)
            } else {
                (b.lower(), orig.lower == trail::BoundOrigin::Exact)
            };
            if !exact {
                ok = false;
                break;
            }
            if let Some(p) = i128::from(coeff).checked_mul(i128::from(v))
                && let Some(sum) = max_other.checked_add(p)
            {
                max_other = sum;
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            let proves = match target_integrality {
                TargetIntegrality::Integer => {
                    let adj = match target_side {
                        domain::Side::Upper => i128::from(target_val).checked_add(1),
                        domain::Side::Lower => i128::from(target_val).checked_sub(1),
                    };
                    adj.and_then(|v| i128::from(a_t).checked_mul(v))
                        .and_then(|t| max_other.checked_add(t))
                        .is_some_and(|lhs| lhs < i128::from(lower))
                }
                TargetIntegrality::Continuous => i128::from(a_t)
                    .checked_mul(i128::from(target_val))
                    .and_then(|t| max_other.checked_add(t))
                    .is_some_and(|lhs| lhs <= i128::from(lower)),
            };
            if proves {
                for &(col, coeff) in row_def.terms() {
                    if col == target_col || coeff == 0 {
                        continue;
                    }
                    if let Some(b) = boxes.get(col.slot()).copied() {
                        if coeff > 0 {
                            insert_non_root_premise(
                                problem,
                                out,
                                trail::Literal::new(col, domain::Side::Upper, b.upper()),
                            );
                        } else {
                            insert_non_root_premise(
                                problem,
                                out,
                                trail::Literal::new(col, domain::Side::Lower, b.lower()),
                            );
                        }
                    }
                }
                return true;
            }
        }
    }

    false
}

pub(crate) fn floor_div_bigint(a: &BigInt, b: &BigInt) -> BigInt {
    let (q, r) = (a / b, a % b);
    if !r.is_zero() && (a.is_negative() ^ b.is_negative()) {
        q - 1
    } else {
        q
    }
}
