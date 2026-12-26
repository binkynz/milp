//! Replay of row sides dropped under clique bounds, checked from the evidence in the record.

use std::collections::BTreeSet;

use milp_core::{clock, domain, problem};
use milp_model::kernel::structure;

use super::super as replay;
use super::super::super::{math, record, working};

/// Drops `side` of `row` after proving that column domains and `cliques` imply it.
///
/// Every clique must come from another live row that kept its sides, so that no two rows can justify
/// dropping each other's side.
pub(in super::super) fn replay_row_side_dropped(
    ws: &mut working::Working,
    row: problem::constraint::Id,
    side: domain::Side,
    cliques: &[record::CliqueSupport],
    idx: usize,
    clock: &mut clock::DetClock,
) -> Result<(), replay::ReplayError> {
    let invalid = replay::ReplayError::InvalidRecord { index: idx };
    let Some(r_idx) = original_row(ws, row) else {
        return Err(invalid);
    };
    let backing: Option<Vec<usize>> = cliques
        .iter()
        .map(|c| original_row(ws, c.row).filter(|s| *s != r_idx && !is_weakened(ws, *s)))
        .collect();
    let Some(backing) = backing else {
        return Err(invalid);
    };
    if ws.cliques.backing_rows.contains(&r_idx)
        || side_is_implied(ws, r_idx, side, cliques, &backing, clock) != Some(true)
        || !ws.drop_row_side(r_idx, side)
    {
        return Err(invalid);
    }
    ws.cliques.weakened_rows.insert(r_idx);
    ws.cliques.backing_rows.extend(backing);
    Ok(())
}

fn original_row(ws: &working::Working, row: problem::constraint::Id) -> Option<usize> {
    let r_idx = ws.form.orig_row_map.get(row.slot()).copied().flatten()?;
    ws.form.rows.get(r_idx).filter(|r| r.live)?;
    Some(r_idx)
}

fn is_weakened(ws: &working::Working, r_idx: usize) -> bool {
    ws.cliques.weakened_rows.contains(&r_idx)
}

/// Whether the activity of row `r_idx` cannot pass `side`, `None` when the evidence is malformed or
/// the arithmetic leaves `i128`.
fn side_is_implied(
    ws: &working::Working,
    r_idx: usize,
    side: domain::Side,
    cliques: &[record::CliqueSupport],
    backing: &[usize],
    clock: &mut clock::DetClock,
) -> Option<bool> {
    let row =
        ws.form.rows.get(r_idx).filter(|r| {
            r.guard == working::Guard::Open && r.lower.is_some() && r.upper.is_some()
        })?;
    // Work on `sign * activity <= limit`.
    let (sign, limit) = match side {
        domain::Side::Upper => (1_i128, row.upper?),
        domain::Side::Lower => (-1_i128, row.lower?.checked_neg()?),
    };
    clock.record_scan(row.terms.len());

    let mut covered: BTreeSet<u32> = BTreeSet::new();
    let mut most = 0_i128;
    for (clique, &support) in cliques.iter().zip(backing) {
        let support = ws.form.rows.get(support)?;
        clock.record_scan(support.terms.len());
        if !excludes_pairs(ws, support, &clique.members)? {
            return Some(false);
        }
        let mut offset = 0_i128;
        // At most one literal holds; none may hold unless the row forces one.
        let mut best = (!forces_a_member(ws, support, &clique.members)?).then_some(0_i128);
        for lit in &clique.members {
            let slot = lit.column.get();
            if !covered.insert(slot) {
                return None;
            }
            let coeff = sign.checked_mul(i128::from(coefficient(row, slot)?))?;
            let (constant, weight) = match lit.polarity {
                structure::BinaryPolarity::One => (0, coeff),
                structure::BinaryPolarity::Zero => (coeff, coeff.checked_neg()?),
            };
            offset = offset.checked_add(constant)?;
            if can_hold(ws, *lit)? {
                best = Some(best.map_or(weight, |b| b.max(weight)));
            }
        }
        // No literal can hold although one must: the model is infeasible, which proves any side.
        let Some(best) = best else {
            return Some(true);
        };
        most = most.checked_add(offset)?.checked_add(best)?;
    }
    for &(slot, coeff) in row.terms.iter().filter(|&&(s, _)| !covered.contains(&s)) {
        let coeff = sign.checked_mul(i128::from(coeff))?;
        let Some(extreme) = term_most(ws, slot, coeff)? else {
            return Some(false);
        };
        most = most.checked_add(extreme)?;
    }
    Some(most <= limit)
}

/// Coefficient of the only term of `row` on column `slot`.
fn coefficient(row: &working::WorkingRow, slot: u32) -> Option<i64> {
    let mut on_slot = row.terms.iter().filter(|&&(s, c)| s == slot && c != 0);
    let &(_, coeff) = on_slot.next()?;
    on_slot.next().is_none().then_some(coeff)
}

/// Whether the domain of the binary column of `lit` lets it hold.
fn can_hold(ws: &working::Working, lit: structure::BinaryLiteral) -> Option<bool> {
    let slot = lit.column.get();
    let (bounds, open) = domain_of(ws, slot)?;
    let binary = open.both_bounded()
        && bounds.lower() >= 0
        && bounds.upper() <= 1
        && ws.cols.kinds.get(slot as usize).copied() == Some(problem::column::Integrality::Integer);
    if !binary {
        return None;
    }
    Some(match lit.polarity {
        structure::BinaryPolarity::One => bounds.upper() == 1,
        structure::BinaryPolarity::Zero => bounds.lower() == 0,
    })
}

fn domain_of(ws: &working::Working, slot: u32) -> Option<(domain::Bounds, math::Open)> {
    let idx = slot as usize;
    Some((*ws.cols.boxes.get(idx)?, *ws.cols.opens.get(idx)?))
}

/// Greatest value of `coeff * x`: `Some(None)` when unbounded, `None` on overflow.
fn term_most(ws: &working::Working, slot: u32, coeff: i128) -> Option<Option<i128>> {
    if coeff == 0 {
        return Some(Some(0));
    }
    let (bounds, open) = domain_of(ws, slot)?;
    let (value, unbounded) = if coeff > 0 {
        (bounds.upper(), open.upper_open)
    } else {
        (bounds.lower(), open.lower_open)
    };
    if unbounded {
        return Some(None);
    }
    coeff.checked_mul(i128::from(value)).map(Some)
}

/// `support` as `sign * activity <= limit`, once per side it has.
fn normalized_sides(support: &working::WorkingRow) -> Option<Vec<(i128, i128)>> {
    let mut sides = Vec::with_capacity(2);
    if let Some(hi) = support.upper {
        sides.push((1, hi));
    }
    if let Some(lo) = support.lower {
        sides.push((-1, lo.checked_neg()?));
    }
    Some(sides)
}

/// Least `sign * activity` of `support` once `value_of` pins some columns: `Some(None)` when
/// unbounded, `None` on overflow.
fn least_activity(
    ws: &working::Working,
    support: &working::WorkingRow,
    sign: i128,
    value_of: impl Fn(u32) -> Option<i64>,
) -> Option<Option<i128>> {
    let mut least = 0_i128;
    for &(slot, coeff) in &support.terms {
        let coeff = sign.checked_mul(i128::from(coeff))?;
        let term = if let Some(value) = value_of(slot) {
            coeff.checked_mul(i128::from(value))?
        } else {
            let Some(neg) = term_most(ws, slot, coeff.checked_neg()?)? else {
                return Some(None);
            };
            neg.checked_neg()?
        };
        least = least.checked_add(term)?;
    }
    Some(Some(least))
}

const fn held(polarity: structure::BinaryPolarity) -> i64 {
    match polarity {
        structure::BinaryPolarity::One => 1,
        structure::BinaryPolarity::Zero => 0,
    }
}

/// Whether one side of `support` rules out every two of `members` holding together.
fn excludes_pairs(
    ws: &working::Working,
    support: &working::WorkingRow,
    members: &[structure::BinaryLiteral],
) -> Option<bool> {
    let mut possible = Vec::with_capacity(members.len());
    for &lit in members {
        if can_hold(ws, lit)? {
            possible.push(lit);
        }
    }
    if possible.len() < 2 {
        return Some(true);
    }
    for (sign, limit) in normalized_sides(support)? {
        let Some(least) = least_activity(ws, support, sign, |_| None)? else {
            continue;
        };
        // The pair adding least to the activity is the weakest conflict.
        let mut added = Vec::with_capacity(possible.len());
        for lit in &possible {
            let slot = lit.column.get();
            let coeff = sign.checked_mul(i128::from(coefficient(support, slot)?))?;
            let holding = coeff.checked_mul(i128::from(held(lit.polarity)))?;
            let floor = term_most(ws, slot, coeff.checked_neg()?)??.checked_neg()?;
            added.push(holding.checked_sub(floor)?);
        }
        added.sort_unstable();
        let weakest = added
            .iter()
            .take(2)
            .try_fold(least, |acc, &d| acc.checked_add(d))?;
        if weakest > limit {
            return Some(true);
        }
    }
    Some(false)
}

/// Whether `support` cannot hold while every one of `members` is false.
fn forces_a_member(
    ws: &working::Working,
    support: &working::WorkingRow,
    members: &[structure::BinaryLiteral],
) -> Option<bool> {
    let released = |slot: u32| {
        members
            .iter()
            .find(|lit| lit.column.get() == slot)
            .map(|lit| 1_i64.saturating_sub(held(lit.polarity)))
    };
    for (sign, limit) in normalized_sides(support)? {
        if least_activity(ws, support, sign, released)?.is_some_and(|least| least > limit) {
            return Some(true);
        }
    }
    Some(false)
}
