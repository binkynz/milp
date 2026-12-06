use milp_core::domain;
use milp_core::model::{annotation, builder, column, key, level, problem, row, tie};

use crate::postsolve;
use crate::postsolve::map;
use crate::protected;
use crate::record;
use crate::working;
use crate::working::row as working_row;

/// Lowers [`working::Working`] back into a canonical, zero-engine-dependency [`problem::MipProblem`] paired
/// with an exact [`postsolve::Postsolve`] mapping.
pub(crate) struct Emit;

impl Emit {
    pub(crate) fn run(
        working: &working::Working,
        original: &problem::MipProblem,
    ) -> (problem::MipProblem, postsolve::Postsolve) {
        let num_cols = working.columns.boxes.len();
        let num_rows = working.matrix.rows.len();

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
            let is_merged_head = working.is_merged_head(col_slot);
            let keep_for_interior_run = is_merged_head && b.lower() != 0;
            let keep_for_nonzero_tie = working.guards.protected.column(col_idx)
                == protected::Guard::Ranked
                && b.lower() != 0
                && original
                    .tie()
                    .entries()
                    .iter()
                    .any(|e| e.column().get() == col_slot && e.scale() != 0);
            let keep_for_lazy = original.families().iter().any(|family| {
                let col = column::Id::new(col_slot);
                family.support().contains(&col) || family.owned().contains(&col)
            });
            let is_fixed_removed = open.both_bounded()
                && b.is_fixed()
                && !keep_for_interior_run
                && !keep_for_nonzero_tie
                && !keep_for_lazy
                && working
                    .journal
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
            let Ok(red_row_id) = builder.row_domain(terms, range, listed.origin()) else {
                return (original.clone(), postsolve::Postsolve::identity());
            };
            if let Some(slot) = kept_row_map.get_mut(row_idx) {
                *slot = Some(red_row_id);
            }
            let orig_bounds = orig_range.map(|r| r.bounds());
            let total_constant = match (orig_bounds, range.bounds()) {
                (Some((Some(ol), _)), (Some(nl), _)) => {
                    i128::from(ol).saturating_sub(i128::from(nl))
                }
                (Some((_, Some(oh))), (_, Some(nh))) => {
                    i128::from(oh).saturating_sub(i128::from(nh))
                }
                _ => fixed_shift,
            };
            if let Some(c_slot) = row_constants.get_mut(row_idx) {
                *c_slot = total_constant;
            }
        }

        let mut fixed_obj_shifts = Vec::with_capacity(working.matrix.objectives.len());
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
            let new_lvl = level::Level::new(
                lvl.objective(),
                new_offset,
                lvl.grid(),
                lvl.rule(),
                mapped_row,
                lvl.position(),
            );
            if builder.level(new_lvl).is_err() {
                return (original.clone(), postsolve::Postsolve::identity());
            }
        }

        for ind in original.indicators().records() {
            let (Some(lit), Some(forced), Some(r)) = (
                kept_col_map.get(ind.literal().slot()).copied().flatten(),
                kept_col_map.get(ind.forced().slot()).copied().flatten(),
                kept_row_map.get(ind.row().slot()).copied().flatten(),
            ) else {
                continue;
            };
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
            } else if let Some(sub_idx) =
                working.columns.substituted.get(col_idx).copied().flatten()
            {
                let Ok(idx_u32) = u32::try_from(sub_idx) else {
                    return (original.clone(), postsolve::Postsolve::identity());
                };
                postsolve::Fate::Substituted(idx_u32)
            } else if let Some((mut into_slot, upper)) =
                working.journal.merged_into.get(col_idx).copied().flatten()
            {
                let mut hops = 0_usize;
                while let Some((next_slot, _)) = usize::try_from(into_slot)
                    .ok()
                    .and_then(|idx| working.journal.merged_into.get(idx))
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
            } else if let Some(into_slot) =
                working.journal.joined_rows.get(r_idx).copied().flatten()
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

        let mut runs = Vec::with_capacity(working.journal.runs.len());
        for (head_slot, members) in &working.journal.runs {
            let Ok(h_idx) = usize::try_from(*head_slot) else {
                return (original.clone(), postsolve::Postsolve::identity());
            };
            if let Some(red_head) = kept_col_map.get(h_idx).copied().flatten() {
                runs.push(map::Run::new(red_head, members.clone()));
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
        let post = postsolve::Postsolve::new(map, working.journal.records.clone());

        let mut reduced = builder.build();
        let remapped_keys = carry_keys(original.keys(), &kept_col_map, &kept_row_map);
        if let Ok(keyed) = reduced.clone().keyed(remapped_keys) {
            reduced = keyed;
        }

        (reduced, post)
    }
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
