//! Lowering of presolved [`working::Working`] state into reduced [`problem::MipProblem`] and
//! [`postsolve::Postsolve`] uncrush maps.
//!
//! # References
//!
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, Dieter Weninger (2020).
//!   Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.
//! - Erling D. Andersen, Knud D. Andersen (1995). Presolving in linear programming. Mathematical
//!   Programming 71(2):221-245.

use milp_core::domain;
use milp_core::model::{annotation, builder, column, key, level, problem, row, tie};

use crate::postsolve;
use crate::postsolve::map;
use crate::protected;
use crate::record;
use crate::working;
use crate::working::{row as working_row, strengthen};

/// Lowers [`working::Working`] back into a canonical, zero-engine-dependency [`problem::MipProblem`] paired
/// with an exact [`postsolve::Postsolve`] mapping.
pub(crate) fn run(
    working: &working::Working,
    original: &problem::MipProblem,
) -> (problem::MipProblem, postsolve::Postsolve) {
    let num_cols = working.columns.boxes.len();
    let num_rows = working.matrix.rows.len();

    let mut merged_head_flags = vec![false; num_cols];
    for run in &working.journal.merges.runs {
        if let Ok(idx) = usize::try_from(run.head)
            && let Some(slot) = merged_head_flags.get_mut(idx)
        {
            *slot = true;
        }
    }
    let mut nonzero_tie_flags = vec![false; num_cols];
    for entry in original.tie().entries() {
        if entry.scale() != 0
            && let Some(slot) = nonzero_tie_flags.get_mut(entry.column().slot())
        {
            *slot = true;
        }
    }
    let mut lazy_col_flags = vec![false; num_cols];
    for family in original.families().iter() {
        for col in family.support().iter().chain(family.owned().iter()) {
            if let Some(slot) = lazy_col_flags.get_mut(col.slot()) {
                *slot = true;
            }
        }
    }

    let mut kept_col_map: Vec<Option<column::Id>> = vec![None; num_cols];
    let mut originals: Vec<column::Id> = Vec::new();
    let mut out_columns: Vec<column::Column> = Vec::new();

    for col_idx in 0..num_cols {
        let Ok(col_slot) = u32::try_from(col_idx) else {
            break;
        };
        if working.is_eliminated(col_slot) {
            continue;
        }
        let (Some(&b), Some(&open), Some(&kind)) = (
            working.columns.boxes.get(col_idx),
            working.columns.opens.get(col_idx),
            working.columns.kinds.get(col_idx),
        ) else {
            continue;
        };
        let is_merged_head = merged_head_flags.get(col_idx).copied().unwrap_or(false);
        let keep_for_interior_run = is_merged_head && b.lower() != 0;
        let keep_for_nonzero_tie = working.guards.protected.column(col_idx)
            == protected::Guard::Ranked
            && b.lower() != 0
            && nonzero_tie_flags.get(col_idx).copied().unwrap_or(false);
        let keep_for_lazy = lazy_col_flags.get(col_idx).copied().unwrap_or(false);
        let is_fixed_removed = open.both_bounded()
            && b.is_fixed()
            && !keep_for_interior_run
            && !keep_for_nonzero_tie
            && !keep_for_lazy
            && working
                .journal
                .merges
                .fixed_reasons
                .get(col_idx)
                .is_some_and(Option::is_some);
        if is_fixed_removed {
            continue;
        }
        let lo_side = if open.is_lower_open() {
            column::Side::Free
        } else {
            column::Side::Finite(b.lower())
        };
        let hi_side = if open.is_upper_open() {
            column::Side::Free
        } else {
            column::Side::Finite(b.upper())
        };
        let Ok(col_model) = column::Column::sided(lo_side, hi_side, kind) else {
            return (original.clone(), postsolve::Postsolve::identity());
        };
        let Ok(reduced_slot) = u32::try_from(out_columns.len()) else {
            return (original.clone(), postsolve::Postsolve::identity());
        };
        let red_id = column::Id::new(reduced_slot);
        if let Some(slot) = kept_col_map.get_mut(col_idx) {
            *slot = Some(red_id);
        }
        originals.push(column::Id::new(col_slot));
        out_columns.push(col_model);
    }

    let mut builder = builder::Builder::new();
    for col in &out_columns {
        if builder.add_column(*col).is_err() {
            return (original.clone(), postsolve::Postsolve::identity());
        }
    }

    let mut kept_row_map: Vec<Option<row::Id>> = vec![None; num_rows];
    let mut row_constants: Vec<i128> = vec![0; num_rows];
    let mut emitted_rows: Vec<(Vec<(column::Id, i64)>, domain::Range)> =
        Vec::with_capacity(num_rows);
    for (row_idx, listed) in working.matrix.rows.iter().enumerate() {
        if listed.liveness() != working_row::Liveness::Live {
            continue;
        }
        let orig_range = original
            .rows()
            .get(row::Id::new(u32::try_from(row_idx).unwrap_or(0)))
            .map(|r| r.domain_range());
        let mut terms: Vec<(column::Id, i64)> = Vec::with_capacity(listed.terms().len());
        let mut fixed_shift = 0_i128;
        for &(col_slot, coeff) in listed.terms() {
            if coeff == 0 {
                continue;
            }
            let Ok(ci) = usize::try_from(col_slot) else {
                return (original.clone(), postsolve::Postsolve::identity());
            };
            if let Some(red_col) = kept_col_map.get(ci).copied().flatten() {
                if coeff.unsigned_abs() > domain::Coefficient::LIMIT.unsigned_abs() {
                    return (original.clone(), postsolve::Postsolve::identity());
                }
                terms.push((red_col, coeff));
            } else if let (Some(&b), Some(&o)) =
                (working.columns.boxes.get(ci), working.columns.opens.get(ci))
                && o.both_bounded()
                && b.is_fixed()
            {
                let Some(prod) = i128::from(coeff).checked_mul(i128::from(b.lower())) else {
                    return (original.clone(), postsolve::Postsolve::identity());
                };
                let Some(next) = fixed_shift.checked_add(prod) else {
                    return (original.clone(), postsolve::Postsolve::identity());
                };
                fixed_shift = next;
            } else {
                return (original.clone(), postsolve::Postsolve::identity());
            }
        }
        let lo = listed.lower().and_then(|l| l.checked_sub(fixed_shift));
        let hi = listed.upper().and_then(|u| u.checked_sub(fixed_shift));
        let Some(range) = to_domain_range(lo, hi) else {
            return (original.clone(), postsolve::Postsolve::identity());
        };
        let Ok(red_row_id) = builder.row_domain(terms.clone(), range, listed.origin()) else {
            return (original.clone(), postsolve::Postsolve::identity());
        };
        emitted_rows.push((terms, range));
        if let Some(slot) = kept_row_map.get_mut(row_idx) {
            *slot = Some(red_row_id);
        }
        let orig_bounds = orig_range.map(|r| r.bounds());
        let total_constant = match (orig_bounds, range.bounds()) {
            (Some((Some(ol), _)), (Some(nl), _)) => i128::from(ol).saturating_sub(i128::from(nl)),
            (Some((_, Some(oh))), (_, Some(nh))) => i128::from(oh).saturating_sub(i128::from(nh)),
            _ => fixed_shift,
        };
        if let Some(c_slot) = row_constants.get_mut(row_idx) {
            *c_slot = total_constant;
        }
    }

    let mut fixed_obj_shifts = Vec::with_capacity(working.matrix.objectives.len());
    let mut emitted_obj_terms = Vec::with_capacity(working.matrix.objectives.len());
    for obj in &working.matrix.objectives {
        let mut terms: Vec<(column::Id, i64)> = Vec::new();
        let mut fixed_shift = 0_i128;
        for (col_slot, coeff) in obj.terms() {
            if coeff == 0 {
                continue;
            }
            let Ok(ci) = usize::try_from(col_slot) else {
                return (original.clone(), postsolve::Postsolve::identity());
            };
            if let Some(red_col) = kept_col_map.get(ci).copied().flatten() {
                if coeff.unsigned_abs() > domain::Coefficient::LIMIT.unsigned_abs() {
                    return (original.clone(), postsolve::Postsolve::identity());
                }
                terms.push((red_col, coeff));
            } else if let (Some(&b), Some(&o)) =
                (working.columns.boxes.get(ci), working.columns.opens.get(ci))
                && o.both_bounded()
                && b.is_fixed()
            {
                let Some(prod) = i128::from(coeff).checked_mul(i128::from(b.lower())) else {
                    return (original.clone(), postsolve::Postsolve::identity());
                };
                let Some(next) = fixed_shift.checked_add(prod) else {
                    return (original.clone(), postsolve::Postsolve::identity());
                };
                fixed_shift = next;
            } else {
                return (original.clone(), postsolve::Postsolve::identity());
            }
        }
        fixed_obj_shifts.push(fixed_shift);
        emitted_obj_terms.push(terms.clone());
        if builder.objective(terms).is_err() {
            return (original.clone(), postsolve::Postsolve::identity());
        }
    }

    for (lvl_idx, (_, lvl)) in original.objectives().levels().enumerate() {
        let mapped_row = match lvl.row() {
            None => None,
            Some(r) => match kept_row_map.get(r.slot()).copied().flatten() {
                Some(mapped) => Some(mapped),
                None => return (original.clone(), postsolve::Postsolve::identity()),
            },
        };
        let fixed_shift = fixed_obj_shifts
            .get(lvl.objective().slot())
            .copied()
            .unwrap_or(0);
        let base_offset = working
            .guards
            .level_offsets
            .get(lvl_idx)
            .copied()
            .unwrap_or_else(|| lvl.offset());
        let Some(new_offset) = base_offset.checked_add(fixed_shift) else {
            return (original.clone(), postsolve::Postsolve::identity());
        };
        let derived_grid = emitted_obj_terms
            .get(lvl.objective().slot())
            .and_then(|terms| derive_grid(&out_columns, terms, new_offset));
        let new_grid = match (lvl.grid(), derived_grid) {
            (Some(old_g), Some(new_g)) => Some(new_g.max(old_g)),
            (Some(old_g), None) => Some(old_g),
            (None, Some(new_g)) => Some(new_g),
            (None, None) => None,
        };
        let new_lvl = level::Level::new(
            lvl.objective(),
            new_offset,
            new_grid,
            lvl.rule(),
            mapped_row,
            lvl.position(),
        );
        if builder.level(new_lvl).is_err() {
            return (original.clone(), postsolve::Postsolve::identity());
        }
    }

    for ind in &working.matrix.indicators {
        if ind.liveness != working_row::Liveness::Live {
            continue;
        }
        let (Ok(lit_slot), Ok(forced_slot), Ok(row_slot)) = (
            usize::try_from(ind.literal),
            usize::try_from(ind.forced),
            usize::try_from(ind.row),
        ) else {
            continue;
        };
        let (Some(lit), Some(forced), Some(r)) = (
            kept_col_map.get(lit_slot).copied().flatten(),
            kept_col_map.get(forced_slot).copied().flatten(),
            kept_row_map.get(row_slot).copied().flatten(),
        ) else {
            continue;
        };
        if lit == forced {
            continue;
        }
        let lit_binary = out_columns.get(lit.slot()).is_some_and(|col| {
            col.integrality() == column::Integrality::Integer
                && col
                    .finite()
                    .is_some_and(|b| b.lower() == 0 && b.upper() == 1)
        });
        let forced_upper = out_columns
            .get(forced.slot())
            .and_then(column::Column::finite)
            .map(domain::Bounds::upper);
        let Some(upper) = forced_upper.filter(|&u| u > 0) else {
            continue;
        };
        let row_matches = emitted_rows.get(r.slot()).is_some_and(|(terms, range)| {
            let domain::Range::AtMost(scale) = *range else {
                return false;
            };
            scale >= upper
                && match terms.as_slice() {
                    [first, second] => {
                        [*first, *second] == [(forced, 1), (lit, scale)]
                            || [*first, *second] == [(lit, scale), (forced, 1)]
                    }
                    _ => false,
                }
        });
        if !lit_binary || !row_matches {
            continue;
        }
        if builder.indicator(lit, forced, r).is_err() {
            return (original.clone(), postsolve::Postsolve::identity());
        }
    }

    for entry in original.tie().entries() {
        if let Some(red_col) = kept_col_map.get(entry.column().slot()).copied().flatten() {
            let mapped_entry = tie::Entry::new(entry.coordinate(), red_col, entry.scale());
            if builder.tie(mapped_entry).is_err() {
                return (original.clone(), postsolve::Postsolve::identity());
            }
        }
    }

    let reduced_priorities: Vec<Option<_>> = originals
        .iter()
        .map(|orig_col| {
            original
                .priorities()
                .classes()
                .get(orig_col.slot())
                .copied()
                .flatten()
        })
        .collect();
    if builder
        .priorities(reduced_priorities, original.priorities().indicators())
        .is_err()
    {
        return (original.clone(), postsolve::Postsolve::identity());
    }

    let row_originals: Vec<row::Id> = (0..num_rows)
        .filter_map(|r_idx| {
            kept_row_map
                .get(r_idx)
                .copied()
                .flatten()
                .map(|_| row::Id::new(u32::try_from(r_idx).unwrap_or(0)))
        })
        .collect();
    for entry in original.annotations().entries() {
        let remapped_values = match entry.target() {
            annotation::Target::Columns => originals
                .iter()
                .map(|orig_col| entry.values().get(orig_col.slot()).copied().flatten())
                .collect(),
            annotation::Target::Rows => row_originals
                .iter()
                .map(|orig_row| entry.values().get(orig_row.slot()).copied().flatten())
                .collect(),
        };
        if builder
            .annotate(entry.key(), entry.target(), remapped_values)
            .is_err()
        {
            return (original.clone(), postsolve::Postsolve::identity());
        }
    }

    let mut col_fates = Vec::with_capacity(num_cols);
    for col_idx in 0..num_cols {
        let fate = if let Some(red_col) = kept_col_map.get(col_idx).copied().flatten() {
            postsolve::Fate::Kept(red_col)
        } else if let Some(sub_idx) = working
            .columns
            .meta
            .get(col_idx)
            .and_then(|meta| meta.substituted)
        {
            let Ok(idx_u32) = u32::try_from(sub_idx) else {
                return (original.clone(), postsolve::Postsolve::identity());
            };
            postsolve::Fate::Substituted(idx_u32)
        } else if let Some((mut into_slot, upper)) = working
            .journal
            .merges
            .merged_into
            .get(col_idx)
            .copied()
            .flatten()
        {
            let mut hops = 0_usize;
            while let Some((next_slot, _)) = usize::try_from(into_slot)
                .ok()
                .and_then(|idx| working.journal.merges.merged_into.get(idx))
                .copied()
                .flatten()
            {
                if hops >= num_cols {
                    return (original.clone(), postsolve::Postsolve::identity());
                }
                into_slot = next_slot;
                hops = hops.saturating_add(1);
            }
            let Ok(into_idx) = usize::try_from(into_slot) else {
                return (original.clone(), postsolve::Postsolve::identity());
            };
            if let Some(red_into) = kept_col_map.get(into_idx).copied().flatten() {
                postsolve::Fate::Merged {
                    into: red_into,
                    upper,
                }
            } else if working
                .columns
                .opens
                .get(into_idx)
                .is_some_and(|o| o.both_bounded())
                && working
                    .columns
                    .boxes
                    .get(into_idx)
                    .is_some_and(|b| b.is_fixed() && b.lower() == 0)
            {
                let fixing = working
                    .journal
                    .merges
                    .fixed_reasons
                    .get(into_idx)
                    .copied()
                    .flatten()
                    .unwrap_or(record::Fixing::Forced);
                postsolve::Fate::Fixed { value: 0, fixing }
            } else {
                return (original.clone(), postsolve::Postsolve::identity());
            }
        } else {
            let value = working.columns.boxes.get(col_idx).map_or(0, |b| b.lower());
            let fixing = working
                .journal
                .merges
                .fixed_reasons
                .get(col_idx)
                .copied()
                .flatten()
                .unwrap_or(record::Fixing::Forced);
            postsolve::Fate::Fixed { value, fixing }
        };
        col_fates.push(fate);
    }

    let mut row_fates = Vec::with_capacity(num_rows);
    for r_idx in 0..num_rows {
        let fate = if let Some(red_row) = kept_row_map.get(r_idx).copied().flatten() {
            postsolve::RowFate::Kept {
                row: red_row,
                constant: row_constants.get(r_idx).copied().unwrap_or(0),
            }
        } else if let Some(into_slot) = working
            .journal
            .merges
            .joined_rows
            .get(r_idx)
            .copied()
            .flatten()
        {
            let Ok(into_idx) = usize::try_from(into_slot) else {
                return (original.clone(), postsolve::Postsolve::identity());
            };
            if let Some(red_into) = kept_row_map.get(into_idx).copied().flatten() {
                postsolve::RowFate::Joined { into: red_into }
            } else {
                postsolve::RowFate::Removed
            }
        } else {
            postsolve::RowFate::Removed
        };
        row_fates.push(fate);
    }

    let mut runs = Vec::with_capacity(working.journal.merges.runs.len());
    for run in &working.journal.merges.runs {
        let Ok(h_idx) = usize::try_from(run.head) else {
            return (original.clone(), postsolve::Postsolve::identity());
        };
        if let Some(red_head) = kept_col_map.get(h_idx).copied().flatten() {
            runs.push(map::Run::new(red_head, run.members.clone()));
        } else if working
            .columns
            .opens
            .get(h_idx)
            .is_some_and(|o| o.both_bounded())
            && working
                .columns
                .boxes
                .get(h_idx)
                .is_some_and(|b| b.is_fixed() && b.lower() == 0)
        {
            continue;
        } else {
            return (original.clone(), postsolve::Postsolve::identity());
        }
    }
    runs.sort_by_key(map::Run::head);

    let map = map::Map::new(
        col_fates,
        row_fates,
        runs,
        working.matrix.substitutions.clone(),
    );
    let post = postsolve::Postsolve::new(map, working.journal.log.records.clone());

    let mut reduced = builder.build();
    let remapped_keys = carry_keys(original.keys(), &kept_col_map, &kept_row_map);
    if let Ok(keyed) = reduced.clone().keyed(remapped_keys) {
        reduced = keyed;
    }

    (reduced, post)
}

fn to_domain_range(lower: Option<i128>, upper: Option<i128>) -> Option<domain::Range> {
    match (lower, upper) {
        (Some(lo), Some(hi)) => {
            if lo > hi {
                return None;
            }
            let lo64 = i64::try_from(lo).ok()?;
            let hi64 = i64::try_from(hi).ok()?;
            if lo64.unsigned_abs() > domain::Bounds::LIMIT.unsigned_abs()
                || hi64.unsigned_abs() > domain::Bounds::LIMIT.unsigned_abs()
            {
                return None;
            }
            if lo64 == hi64 {
                Some(domain::Range::Equal(lo64))
            } else {
                domain::Range::between(lo64, hi64).ok()
            }
        }
        (Some(lo), None) => {
            let lo64 = i64::try_from(lo).ok()?;
            if lo64.unsigned_abs() > domain::Bounds::LIMIT.unsigned_abs() {
                return None;
            }
            Some(domain::Range::AtLeast(lo64))
        }
        (None, Some(hi)) => {
            let hi64 = i64::try_from(hi).ok()?;
            if hi64.unsigned_abs() > domain::Bounds::LIMIT.unsigned_abs() {
                return None;
            }
            Some(domain::Range::AtMost(hi64))
        }
        (None, None) => None,
    }
}

fn carry_keys(
    original: &key::Keys,
    col_map: &[Option<column::Id>],
    row_map: &[Option<row::Id>],
) -> key::Keys {
    let mut cols = vec![None; col_map.iter().filter(|m| m.is_some()).count()];
    for (idx, maybe_red) in col_map.iter().enumerate() {
        if let Some(red) = maybe_red
            && let Some(key_val) = original.column(column::Id::new(u32::try_from(idx).unwrap_or(0)))
            && let Some(slot) = cols.get_mut(red.slot())
        {
            *slot = Some(key_val);
        }
    }
    let mut rows = vec![None; row_map.iter().filter(|m| m.is_some()).count()];
    for (idx, maybe_red) in row_map.iter().enumerate() {
        if let Some(red) = maybe_red
            && let Some(key_val) = original.row(row::Id::new(u32::try_from(idx).unwrap_or(0)))
            && let Some(slot) = rows.get_mut(red.slot())
        {
            *slot = Some(key_val);
        }
    }

    key::Keys::new(cols, rows)
}

fn derive_grid(
    columns: &[column::Column],
    terms: &[(column::Id, i64)],
    offset: i128,
) -> Option<i128> {
    let mut gcd = 0_u128;
    for &(col, coeff) in terms {
        if coeff == 0 {
            continue;
        }
        let info = columns.get(col.slot())?;
        if info.integrality() != column::Integrality::Integer {
            return None;
        }
        gcd = strengthen::RowMath::gcd_u128(gcd, i128::from(coeff).unsigned_abs());
    }
    gcd = strengthen::RowMath::gcd_u128(gcd, offset.unsigned_abs());
    let step = if gcd == 0 { 1 } else { gcd };

    i128::try_from(step).ok()
}

#[cfg(test)]
mod tests {
    use milp_core::domain;
    use milp_core::model::{builder, column, level, row};

    use crate::emit;
    use crate::primal;
    use crate::record;
    use crate::working;
    use crate::working::substitute;

    #[test]
    fn emit_restores_integer_grid_after_continuous_objective_column_eliminated() {
        // min 2*x0 + 4*x1 + 3*c, with `c` continuous (`grid = None` originally) and `c + 2*x0 = 4`.
        // Substituting `c = 4 - 2*x0` eliminates `c`, leaving `-4*x0 + 4*x1 + 12` (all integer, gcd = 4).
        let mut pb = builder::Builder::new();
        let int_bounds = domain::Bounds::new(0, 3).unwrap();
        let x0 = pb
            .column_domain(int_bounds, column::Integrality::Integer)
            .unwrap();
        let x1 = pb
            .column_domain(int_bounds, column::Integrality::Integer)
            .unwrap();
        let c = pb
            .column_domain(
                domain::Bounds::new(0, 10).unwrap(),
                column::Integrality::Continuous,
            )
            .unwrap();
        let tag = row::Tag::new(0);
        let eq_row = pb
            .row_domain(
                vec![(c, 1), (x0, 2)],
                domain::Range::Equal(4),
                row::Origin::Model(tag),
            )
            .unwrap();
        let obj = pb.objective(vec![(x0, 2), (x1, 4), (c, 3)]).unwrap();
        pb.level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let mip = pb.build();
        assert_eq!(
            mip.objectives().level(level::Id::new(0)).unwrap().grid(),
            None
        );

        let mut work = working::Working::from_problem(&mip, &primal::NoHold::new());
        let formula = substitute::Formula {
            column: c.get(),
            denom: 1,
            rhs: 4,
            terms: vec![(x0.get(), -2)],
        };
        assert!(work.commit_substitution(
            c,
            Some(eq_row),
            formula,
            record::Record::Substituted {
                column: c,
                row: eq_row,
            },
            16,
            12,
        ));

        let (reduced, postsolve) = emit::run(&work, &mip);
        assert!(!postsolve.is_identity());
        let red_lvl = reduced.objectives().level(level::Id::new(0)).unwrap();
        assert_eq!(red_lvl.offset(), 12);
        assert_eq!(red_lvl.grid(), Some(4));
    }

    #[test]
    fn emit_skips_degenerate_indicator_instead_of_failing_closed() {
        let mut pb = builder::Builder::new();
        let lit = pb
            .column_domain(
                domain::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let forced = pb
            .column_domain(
                domain::Bounds::new(-2, 4).unwrap(),
                column::Integrality::Continuous,
            )
            .unwrap();
        let tag = row::Tag::new(0);
        let ind_row = pb
            .row_domain(
                vec![(forced, 1), (lit, 4)],
                domain::Range::AtMost(4),
                row::Origin::Model(tag),
            )
            .unwrap();
        pb.indicator(lit, forced, ind_row).unwrap();
        pb.objective(vec![(lit, 1), (forced, 1)]).unwrap();
        let mip = pb.build();

        let mut work = working::Working::from_problem(&mip, &primal::NoHold::new());
        // Tightening `forced <= 0` makes the indicator redundant (`upper <= 0`) without fixing `forced`.
        assert_eq!(
            work.apply_bound(
                forced.get(),
                domain::Side::Upper,
                0,
                Some(record::Record::Tightened {
                    column: forced,
                    side: domain::Side::Upper,
                    value: 0,
                    row: ind_row,
                }),
                Some(ind_row),
            ),
            working::rewrite::BoundUpdate::Updated
        );

        let (reduced, postsolve) = emit::run(&work, &mip);
        assert!(!postsolve.is_identity());
        assert!(reduced.indicators().records().is_empty());
        assert_eq!(reduced.rows().len(), 1);
    }

    #[test]
    fn emit_keeps_strengthened_indicator_and_does_not_fail_closed_when_merged() {
        let mut pb = builder::Builder::new();
        let lit = pb
            .column_domain(
                domain::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let forced = pb
            .column_domain(
                domain::Bounds::new(-2, 10).unwrap(),
                column::Integrality::Continuous,
            )
            .unwrap();
        let tag = row::Tag::new(1);
        let ind_row = pb
            .row_domain(
                vec![(forced, 1), (lit, 10)],
                domain::Range::AtMost(10),
                row::Origin::Model(tag),
            )
            .unwrap();
        pb.indicator(lit, forced, ind_row).unwrap();
        pb.objective(vec![(lit, 1), (forced, -1)]).unwrap();
        let mip = pb.build();

        // Case 1: Shrinking `forced <= 4` and coefficient `10 -> 4` preserves valid native indicator.
        let mut work_tight = working::Working::from_problem(&mip, &primal::NoHold::new());
        assert_eq!(
            work_tight.apply_bound(
                forced.get(),
                domain::Side::Upper,
                4,
                Some(record::Record::Tightened {
                    column: forced,
                    side: domain::Side::Upper,
                    value: 4,
                    row: ind_row,
                }),
                Some(ind_row),
            ),
            working::rewrite::BoundUpdate::Updated
        );
        work_tight.rewrite_row(
            ind_row,
            vec![(forced.get(), 1), (lit.get(), 4)],
            None,
            Some(4),
        );
        work_tight
            .journal
            .log
            .records
            .push(record::Record::CoefficientTightened {
                row: ind_row,
                column: lit,
                delta: 6,
            });
        let (reduced_tight, post_tight) = emit::run(&work_tight, &mip);
        assert!(!post_tight.is_identity());
        assert_eq!(reduced_tight.indicators().records().len(), 1);

        // Case 2: Rewriting `ind_row` RHS to `AtMost(7)` while keeping `lit` coeff `10` (e.g. via
        // parallel-row intersection) must keep the stronger linear row instead of returning identity.
        let mut work_merged = working::Working::from_problem(&mip, &primal::NoHold::new());
        work_merged.rewrite_row(
            ind_row,
            vec![(forced.get(), 1), (lit.get(), 10)],
            None,
            Some(7),
        );
        work_merged
            .journal
            .log
            .records
            .push(record::Record::RowRemoved { row: ind_row });
        let (reduced_merged, post_merged) = emit::run(&work_merged, &mip);
        assert!(!post_merged.is_identity());
        assert!(reduced_merged.indicators().records().is_empty());
        assert_eq!(reduced_merged.rows().len(), 1);
    }
}
