//! Exact integer row-implication, slack-relaxed contradiction explanation, and `O(1)` trail
//! query helpers.

use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_traits::{Signed as _, Zero as _};

use milp_core::domain;
use milp_core::model::{column, level, problem, row};
use milp_core::space::validity;
use milp_lp::structure;

use crate::node::{conflict, learn, trail};

#[derive(Clone, Copy, Debug)]
pub(crate) struct RelaxContributor {
    pub column: column::Id,
    pub side: domain::Side,
    pub cur_val: i64,
    pub abs_coeff: i128,
    pub root_bound: Option<i64>,
    pub depth: u32,
    pub integer: bool,
    pub relax_partial: bool,
    pub drop_cost: Option<i128>,
    pub dropped: bool,
}

impl RelaxContributor {
    #[must_use]
    pub(crate) fn new(
        problem: &problem::MipProblem,
        trail: Option<&trail::DomainTrail>,
        col: column::Id,
        side: domain::Side,
        cur_val: i64,
        coeff: i64,
    ) -> Option<Self> {
        let col_def = problem.columns().get(col)?;
        let root_bound = match side {
            domain::Side::Lower => col_def.lower().finite(),
            domain::Side::Upper => col_def.upper().finite(),
        };
        let is_at_root = match (side, root_bound) {
            (domain::Side::Lower, Some(rb)) => cur_val <= rb,
            (domain::Side::Upper, Some(rb)) => cur_val >= rb,
            _ => false,
        };
        if is_at_root {
            return None;
        }
        let abs_coeff = i128::from(coeff).abs();
        let drop_cost = root_bound.and_then(|rb| {
            let delta = (i128::from(cur_val) - i128::from(rb)).abs();
            abs_coeff.checked_mul(delta)
        });
        let depth = trail.map_or(0, |tr| tr.premise_depth(col, side, cur_val));
        let integer = col_def.integrality() == column::Integrality::Integer;

        Some(Self {
            column: col,
            side,
            cur_val,
            abs_coeff,
            root_bound,
            depth,
            integer,
            relax_partial: integer && root_bound.is_some(),
            drop_cost,
            dropped: false,
        })
    }
}

pub(crate) fn relax_contributors(
    contributors: &mut [RelaxContributor],
    mut slack: i128,
    min_kept: usize,
) {
    if slack <= 0 || contributors.is_empty() {
        return;
    }

    // Order deepest-first and continuous-before-integer so shallow/unit integer clauses emerge
    // first, breaking ties by ascending drop cost and canonical column id.
    contributors.sort_by(|a, b| {
        b.depth
            .cmp(&a.depth)
            .then_with(|| a.integer.cmp(&b.integer))
            .then_with(|| match (a.drop_cost, b.drop_cost) {
                (Some(ca), Some(cb)) => ca.cmp(&cb),
                (Some(_), None) => std::cmp::Ordering::Less,
                (None, Some(_)) => std::cmp::Ordering::Greater,
                (None, None) => std::cmp::Ordering::Equal,
            })
            .then_with(|| a.column.cmp(&b.column))
            .then_with(|| a.side.cmp(&b.side))
    });

    let mut kept = contributors.len();
    for item in contributors.iter_mut() {
        if kept <= min_kept {
            break;
        }
        if let Some(cost) = item.drop_cost
            && cost <= slack
        {
            slack -= cost;
            item.dropped = true;
            kept = kept.saturating_sub(1);
        }
    }

    if slack <= 0 {
        return;
    }

    for item in contributors.iter_mut() {
        if slack <= 0 {
            break;
        }
        if item.dropped || !item.integer || !item.relax_partial {
            continue;
        }
        let Some(rb) = item.root_bound else {
            continue;
        };
        let dist = (i128::from(item.cur_val) - i128::from(rb)).abs();
        let max_steps = dist.saturating_sub(1);
        let steps = (slack / item.abs_coeff).min(max_steps);
        if steps <= 0 {
            continue;
        }
        let Ok(steps64) = i64::try_from(steps) else {
            continue;
        };
        let next_val = match item.side {
            domain::Side::Lower => item.cur_val.saturating_sub(steps64),
            domain::Side::Upper => item.cur_val.saturating_add(steps64),
        };
        if domain::Bounds::admits(i128::from(next_val)) {
            item.cur_val = next_val;
            slack -= steps * item.abs_coeff;
        }
    }
}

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

fn insert_non_root_premise(
    problem: &problem::MipProblem,
    premises: &mut BTreeMap<(column::Id, domain::Side), i64>,
    lit: trail::Literal,
) {
    if !is_root_bound(problem, lit.column, lit.side, lit.value) {
        insert_premise(premises, lit);
    }
}

pub(crate) const fn entry_establishes(entry: &trail::TrailEntry, val: i64) -> bool {
    trail::entry_establishes(entry, val)
}

pub(crate) fn is_premise_at_current(
    col: column::Id,
    side: domain::Side,
    val: i64,
    trail: &trail::DomainTrail,
    depth: u32,
) -> bool {
    trail.premise_depth(col, side, val) >= depth
}

pub(crate) fn count_at_current_depth(
    premises: &BTreeMap<(column::Id, domain::Side), i64>,
    trail: &trail::DomainTrail,
    depth: u32,
) -> usize {
    premises
        .iter()
        .filter(|&(&(col, side), &val)| is_premise_at_current(col, side, val, trail, depth))
        .count()
}

pub(crate) fn premise_tainted_by_symmetry(
    col: column::Id,
    side: domain::Side,
    val: i64,
    trail: &trail::DomainTrail,
    earliest_sym_depth: Option<u32>,
) -> bool {
    let Some(entry) = trail.establishing_entry(col, side, val) else {
        return false;
    };

    trail::is_sym_reason_or_depth(entry.reason, entry.depth, earliest_sym_depth)
}

pub(crate) fn compute_clause_lbd_if_untainted(
    lits: &[trail::Literal],
    problem: &problem::MipProblem,
    trail: &trail::DomainTrail,
    probe: Option<learn::ProbeLiteral>,
) -> Option<u16> {
    let earliest_sym = trail.earliest_symmetry_depth();
    let mut distinct_depths: BTreeSet<u32> = BTreeSet::new();
    let mut untracked = 0_usize;

    for &lit in lits {
        let neg = lit.negated_if_integer(problem)?;
        if premise_tainted_by_symmetry(neg.column, neg.side, neg.value, trail, earliest_sym) {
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
            let d = trail.premise_depth(neg.column, neg.side, neg.value);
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
    pub trail: &'a trail::DomainTrail,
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
    let Some(entry) = ctx.trail.establishing_entry(key.0, key.1, target.value) else {
        return false;
    };
    if entry.depth >= ctx.depth {
        return false;
    }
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

#[derive(Clone, Copy)]
enum RowSideKind {
    Upper,
    Lower,
}

impl RowSideKind {
    const fn contributing_side(self, coeff: i64) -> domain::Side {
        match self {
            Self::Upper => {
                if coeff > 0 {
                    domain::Side::Lower
                } else {
                    domain::Side::Upper
                }
            }
            Self::Lower => {
                if coeff > 0 {
                    domain::Side::Upper
                } else {
                    domain::Side::Lower
                }
            }
        }
    }
}

fn sum_row_activity<F>(
    terms: &[(column::Id, i64)],
    skip_col: Option<column::Id>,
    side_kind: RowSideKind,
    mut query_box: F,
) -> Option<i128>
where
    F: FnMut(column::Id) -> Option<(domain::Bounds, trail::BoxOrigin)>,
{
    let mut act = 0_i128;
    for &(col, coeff) in terms {
        if coeff == 0 || skip_col == Some(col) {
            continue;
        }
        let (b, orig) = query_box(col)?;
        let contrib_side = side_kind.contributing_side(coeff);
        let (v, exact) = match contrib_side {
            domain::Side::Lower => (b.lower(), orig.lower == trail::BoundOrigin::Exact),
            domain::Side::Upper => (b.upper(), orig.upper == trail::BoundOrigin::Exact),
        };
        if !exact {
            return None;
        }
        let prod = i128::from(coeff).checked_mul(i128::from(v))?;
        act = act.checked_add(prod)?;
    }

    Some(act)
}

struct RowPremiseSpec<'a> {
    terms: &'a [(column::Id, i64)],
    skip_col: Option<column::Id>,
    side_kind: RowSideKind,
    slack: i128,
}

fn collect_relaxed_row_premises<F>(
    problem: &problem::MipProblem,
    trail: Option<&trail::DomainTrail>,
    spec: RowPremiseSpec<'_>,
    mut query_box: F,
    out: &mut BTreeMap<(column::Id, domain::Side), i64>,
) where
    F: FnMut(column::Id) -> Option<(domain::Bounds, trail::BoxOrigin)>,
{
    if spec.slack <= 0 {
        for &(col, coeff) in spec.terms {
            if coeff == 0 || spec.skip_col == Some(col) {
                continue;
            }
            let Some((b, _)) = query_box(col) else {
                continue;
            };
            let contrib_side = spec.side_kind.contributing_side(coeff);
            let cur_val = match contrib_side {
                domain::Side::Lower => b.lower(),
                domain::Side::Upper => b.upper(),
            };
            if !is_root_bound(problem, col, contrib_side, cur_val) {
                insert_premise(out, trail::Literal::new(col, contrib_side, cur_val));
            }
        }
        return;
    }

    let mut contributors = Vec::new();
    for &(col, coeff) in spec.terms {
        if coeff == 0 || spec.skip_col == Some(col) {
            continue;
        }
        let Some((b, _)) = query_box(col) else {
            continue;
        };
        let contrib_side = spec.side_kind.contributing_side(coeff);
        let cur_val = match contrib_side {
            domain::Side::Lower => b.lower(),
            domain::Side::Upper => b.upper(),
        };
        if let Some(contrib) =
            RelaxContributor::new(problem, trail, col, contrib_side, cur_val, coeff)
        {
            contributors.push(contrib);
        }
    }

    relax_contributors(&mut contributors, spec.slack, 1);
    for item in contributors {
        if !item.dropped {
            insert_premise(
                out,
                trail::Literal::new(item.column, item.side, item.cur_val),
            );
        }
    }
}

pub(crate) fn explain_row_contradiction(
    row_def: &row::Row,
    problem: &problem::MipProblem,
    trail: &trail::DomainTrail,
    out: &mut BTreeMap<(column::Id, domain::Side), i64>,
) -> bool {
    let query = |col| trail.bounds(col).zip(trail.origin(col));
    let (lo, hi) = row_def.bounds();

    if let Some(upper) = hi
        && let Some(min_act) = sum_row_activity(row_def.terms(), None, RowSideKind::Upper, query)
        && min_act > i128::from(upper)
    {
        let slack = min_act.saturating_sub(i128::from(upper)).saturating_sub(1);
        collect_relaxed_row_premises(
            problem,
            Some(trail),
            RowPremiseSpec {
                terms: row_def.terms(),
                skip_col: None,
                side_kind: RowSideKind::Upper,
                slack,
            },
            query,
            out,
        );
        return true;
    }

    if let Some(lower) = lo
        && let Some(max_act) = sum_row_activity(row_def.terms(), None, RowSideKind::Lower, query)
        && max_act < i128::from(lower)
    {
        let slack = i128::from(lower).saturating_sub(max_act).saturating_sub(1);
        collect_relaxed_row_premises(
            problem,
            Some(trail),
            RowPremiseSpec {
                terms: row_def.terms(),
                skip_col: None,
                side_kind: RowSideKind::Lower,
                slack,
            },
            query,
            out,
        );
        return true;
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
    let query = |col: column::Id| {
        boxes
            .get(col.slot())
            .copied()
            .zip(origins.get(col.slot()).copied())
    };
    let (lo, hi) = row_def.bounds();

    let upper_matches_side = matches!(
        (target_side, a_t > 0),
        (domain::Side::Upper, true) | (domain::Side::Lower, false)
    );
    if upper_matches_side
        && let Some(upper) = hi
        && let Some(min_other) =
            sum_row_activity(row_def.terms(), Some(target_col), RowSideKind::Upper, query)
    {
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
            collect_relaxed_row_premises(
                problem,
                None,
                RowPremiseSpec {
                    terms: row_def.terms(),
                    skip_col: Some(target_col),
                    side_kind: RowSideKind::Upper,
                    slack: 0,
                },
                query,
                out,
            );
            return true;
        }
    }

    let lower_matches_side = matches!(
        (target_side, a_t > 0),
        (domain::Side::Lower, true) | (domain::Side::Upper, false)
    );
    if lower_matches_side
        && let Some(lower) = lo
        && let Some(max_other) =
            sum_row_activity(row_def.terms(), Some(target_col), RowSideKind::Lower, query)
    {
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
            collect_relaxed_row_premises(
                problem,
                None,
                RowPremiseSpec {
                    terms: row_def.terms(),
                    skip_col: Some(target_col),
                    side_kind: RowSideKind::Lower,
                    slack: 0,
                },
                query,
                out,
            );
            return true;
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

fn target_proves_bound(a_t: i128, bound_rhs: i128, from_upper: bool, target: RowTarget) -> bool {
    let target_val = target.value;
    match target.integrality {
        TargetIntegrality::Integer => {
            let adj = match target.side {
                domain::Side::Upper => i128::from(target_val).checked_add(1),
                domain::Side::Lower => i128::from(target_val).checked_sub(1),
            };
            let Some(val) = adj.and_then(|v| a_t.checked_mul(v)) else {
                return false;
            };
            if from_upper {
                val > bound_rhs
            } else {
                val < bound_rhs
            }
        }
        TargetIntegrality::Continuous => {
            let Some(val) = a_t.checked_mul(i128::from(target_val)) else {
                return false;
            };
            if from_upper {
                val >= bound_rhs
            } else {
                val <= bound_rhs
            }
        }
    }
}

pub(crate) fn explain_gub_implication(
    problem: &problem::MipProblem,
    link: &structure::tables::GubLink,
    boxes: &[domain::Bounds],
    origins: &[trail::BoxOrigin],
    target: RowTarget,
    out: &mut BTreeMap<(column::Id, domain::Side), i64>,
) -> bool {
    if link.target_coeff == 0 {
        return false;
    }
    if target.column == link.target {
        let mut fixed_one: Option<(column::Id, domain::Side, i64, i128)> = None;
        let mut active_count = 0_usize;
        let mut min_active_w = i128::MAX;
        let mut max_active_w = i128::MIN;
        let mut zero_premises: Vec<trail::Literal> = Vec::new();

        for term in &link.terms {
            let (Some(b), Some(orig)) = (
                boxes.get(term.literal.column.slot()).copied(),
                origins.get(term.literal.column.slot()).copied(),
            ) else {
                return false;
            };
            let (one_side, one_val, zero_side, zero_val) = match term.literal.polarity {
                structure::graph::LiteralPolarity::Positive => {
                    (domain::Side::Lower, 1_i64, domain::Side::Upper, 0_i64)
                }
                structure::graph::LiteralPolarity::Negative => {
                    (domain::Side::Upper, 0_i64, domain::Side::Lower, 1_i64)
                }
                _ => return false,
            };
            let is_one = match one_side {
                domain::Side::Lower => orig.lower == trail::BoundOrigin::Exact && b.lower() >= 1,
                domain::Side::Upper => orig.upper == trail::BoundOrigin::Exact && b.upper() <= 0,
            };
            if is_one {
                if fixed_one.is_some() {
                    return false;
                }
                fixed_one = Some((term.literal.column, one_side, one_val, term.weight));
                continue;
            }
            let is_zero = match zero_side {
                domain::Side::Lower => orig.lower == trail::BoundOrigin::Exact && b.lower() >= 1,
                domain::Side::Upper => orig.upper == trail::BoundOrigin::Exact && b.upper() <= 0,
            };
            if is_zero {
                zero_premises.push(trail::Literal::new(
                    term.literal.column,
                    zero_side,
                    zero_val,
                ));
            } else {
                active_count = active_count.saturating_add(1);
                min_active_w = min_active_w.min(term.weight);
                max_active_w = max_active_w.max(term.weight);
            }
        }

        let (s_min, s_max, emit_one) = if let Some((_, _, _, w)) = fixed_one {
            (w, w, true)
        } else if active_count == 0 {
            match link.clique_sense {
                structure::graph::CliqueSense::AtMostOne => (0, 0, false),
                structure::graph::CliqueSense::ExactlyOne | _ => return false,
            }
        } else {
            match link.clique_sense {
                structure::graph::CliqueSense::ExactlyOne => (min_active_w, max_active_w, false),
                structure::graph::CliqueSense::AtMostOne => {
                    (min_active_w.min(0), max_active_w.max(0), false)
                }
                _ => return false,
            }
        };

        let upper_matches = matches!(
            (target.side, link.target_coeff > 0),
            (domain::Side::Upper, true) | (domain::Side::Lower, false)
        );
        if upper_matches
            && let Some(hi) = link.upper
            && let Some(rhs_hi) = hi.checked_add(s_max)
            && target_proves_bound(link.target_coeff, rhs_hi, true, target)
        {
            if emit_one && let Some((col, side, val, _)) = fixed_one {
                insert_non_root_premise(problem, out, trail::Literal::new(col, side, val));
            } else {
                for lit in zero_premises {
                    insert_non_root_premise(problem, out, lit);
                }
            }
            return true;
        }

        let lower_matches = matches!(
            (target.side, link.target_coeff > 0),
            (domain::Side::Lower, true) | (domain::Side::Upper, false)
        );
        if lower_matches
            && let Some(lo) = link.lower
            && let Some(rhs_lo) = lo.checked_add(s_min)
            && target_proves_bound(link.target_coeff, rhs_lo, false, target)
        {
            if emit_one && let Some((col, side, val, _)) = fixed_one {
                insert_non_root_premise(problem, out, trail::Literal::new(col, side, val));
            } else {
                for lit in zero_premises {
                    insert_non_root_premise(problem, out, lit);
                }
            }
            return true;
        }

        return false;
    }

    let Some(term) = link
        .terms
        .iter()
        .find(|t| t.literal.column == target.column)
    else {
        return false;
    };
    let (zero_side, zero_val, one_side, one_val) = match term.literal.polarity {
        structure::graph::LiteralPolarity::Positive => {
            (domain::Side::Upper, 0_i64, domain::Side::Lower, 1_i64)
        }
        structure::graph::LiteralPolarity::Negative => {
            (domain::Side::Lower, 1_i64, domain::Side::Upper, 0_i64)
        }
        _ => return false,
    };
    if target.side == zero_side && target.value == zero_val {
        let (Some(b), Some(orig)) = (
            boxes.get(link.target.slot()).copied(),
            origins.get(link.target.slot()).copied(),
        ) else {
            return false;
        };
        let a_x = link.target_coeff;
        let lo_val = (orig.lower == trail::BoundOrigin::Exact).then_some(b.lower());
        let hi_val = (orig.upper == trail::BoundOrigin::Exact).then_some(b.upper());
        let (min_ax, min_side, min_bound) = if a_x > 0 {
            (
                lo_val.and_then(|v| a_x.checked_mul(i128::from(v))),
                domain::Side::Lower,
                b.lower(),
            )
        } else {
            (
                hi_val.and_then(|v| a_x.checked_mul(i128::from(v))),
                domain::Side::Upper,
                b.upper(),
            )
        };
        let (max_ax, max_side, max_bound) = if a_x > 0 {
            (
                hi_val.and_then(|v| a_x.checked_mul(i128::from(v))),
                domain::Side::Upper,
                b.upper(),
            )
        } else {
            (
                lo_val.and_then(|v| a_x.checked_mul(i128::from(v))),
                domain::Side::Lower,
                b.lower(),
            )
        };
        if let (Some(hi), Some(m)) = (link.upper, min_ax)
            && let Some(rhs) = hi.checked_add(term.weight)
            && m > rhs
        {
            insert_non_root_premise(
                problem,
                out,
                trail::Literal::new(link.target, min_side, min_bound),
            );
            return true;
        }
        if let (Some(lo), Some(m)) = (link.lower, max_ax)
            && let Some(rhs) = lo.checked_add(term.weight)
            && m < rhs
        {
            insert_non_root_premise(
                problem,
                out,
                trail::Literal::new(link.target, max_side, max_bound),
            );
            return true;
        }
    }

    if link.clique_sense == structure::graph::CliqueSense::ExactlyOne
        && target.side == one_side
        && target.value == one_val
    {
        let mut others = Vec::new();
        for other in &link.terms {
            if other.literal == term.literal {
                continue;
            }
            let (Some(b), Some(orig)) = (
                boxes.get(other.literal.column.slot()).copied(),
                origins.get(other.literal.column.slot()).copied(),
            ) else {
                return false;
            };
            let (z_side, z_val) = match other.literal.polarity {
                structure::graph::LiteralPolarity::Positive => (domain::Side::Upper, 0_i64),
                structure::graph::LiteralPolarity::Negative => (domain::Side::Lower, 1_i64),
                _ => return false,
            };
            let is_zero = match z_side {
                domain::Side::Upper => orig.upper == trail::BoundOrigin::Exact && b.upper() <= 0,
                domain::Side::Lower => orig.lower == trail::BoundOrigin::Exact && b.lower() >= 1,
            };
            if !is_zero {
                return false;
            }
            others.push(trail::Literal::new(other.literal.column, z_side, z_val));
        }
        for lit in others {
            insert_non_root_premise(problem, out, lit);
        }
        return true;
    }

    false
}
