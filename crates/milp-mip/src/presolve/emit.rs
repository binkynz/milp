//! Canonical reduced problem emission, metadata remapping, and structural extraction.
//!
//! Emits a validated reduced [`problem::Problem`], bidirectional
//! [`postsolve::Postsolve`] map, synchronized [`kernel::structure::Structure`], and
//! remapped probe observations without losing partial reductions on `WorkLimit`.
//!
//! # References
//!
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, and Dieter
//!   Weninger (2020). Presolve reductions in mixed integer programming. INFORMS
//!   Journal on Computing 32(2):473-506.

use std::collections::{BTreeMap, BTreeSet};

use milp_core::{clock, domain, problem};

use super::{math, postsolve, record, working};
use crate::kernel;

/// Output bundle returned by compiling a finalized [`working::Working`] state.
pub struct EmittedReduction {
    /// Validated reduced problem containing surviving linear, indicator, cardinality,
    /// and synchronized Big-M LP shadow rows.
    pub problem: problem::Problem,
    /// Bidirectional postsolve reconstruction map.
    pub postsolve: postsolve::Postsolve,
    /// Root clique, GUB, implication, VUB, and global lock structural tables.
    pub structure: kernel::structure::Structure,
    /// Probe observations remapped cleanly onto original/reduced context.
    pub probe_observations: Vec<record::ProbeObservation>,
}

/// Scans live linear rows in `ws` and returns the first contradiction whose variables are all
/// eliminated/fixed (`terms.is_empty()` after folding) while the constant violates `[lower, upper]`.
pub(crate) fn first_empty_row_contradiction(
    ws: &working::Working,
) -> Result<Option<record::Contradiction>, record::PresolveError> {
    let dummy_keep = vec![None; ws.num_orig_cols];
    for (r_idx, row) in ws.rows.iter().enumerate() {
        if !row.live {
            continue;
        }
        let (terms, constant_shift) = remap_and_fold_terms(&row.terms, &dummy_keep, ws)?;
        let empty = terms.is_empty()
            && row
                .terms
                .iter()
                .all(|&(slot, coeff)| coeff == 0 || ws.fixed_value(slot).is_some());
        if !empty {
            continue;
        }
        let rem_lo = match row.lower {
            Some(l) => Some(
                l.checked_sub(constant_shift)
                    .ok_or(record::PresolveError::ArithmeticOverflow)?,
            ),
            None => None,
        };
        let rem_hi = match row.upper {
            Some(u) => Some(
                u.checked_sub(constant_shift)
                    .ok_or(record::PresolveError::ArithmeticOverflow)?,
            ),
            None => None,
        };
        if rem_lo.is_some_and(|l| l > 0) || rem_hi.is_some_and(|u| u < 0) {
            let row_id = row
                .orig_id
                .unwrap_or_else(|| problem::constraint::Id::new(u32::try_from(r_idx).unwrap_or(0)));
            return Ok(Some(record::Contradiction::Row {
                row: row_id,
                least: constant_shift,
                most: constant_shift,
            }));
        }
    }

    Ok(None)
}

/// Emits a validated reduced [`problem::Problem`], [`postsolve::Postsolve`], and
/// [`kernel::structure::Structure`] from `ws`.
pub fn emit_reduced(
    ws: &working::Working,
    orig: &problem::Problem,
    clique_structure: Option<&super::clique::CliqueAnalysis>,
    clock: &mut clock::DetClock,
) -> Result<EmittedReduction, record::PresolveError> {
    let n = ws.num_orig_cols;

    // 1. Identify which original columns MUST survive in the reduced problem.
    // Any column referenced by a live row, indicator (trigger or payload), cardinality,
    // protected level row, or tie order CANNOT be dropped even if fixed on partial crush!
    let mut referenced = vec![false; n];
    let mut scan_ops = 0_u64;
    for row in &ws.rows {
        if row.live {
            scan_ops = scan_ops.saturating_add(u64::try_from(row.terms.len()).unwrap_or(0));
            for &(s, a) in &row.terms {
                if a != 0
                    && let Some(f) = referenced.get_mut(s as usize)
                {
                    *f = true;
                }
            }
        }
    }
    for ind in &ws.indicators {
        if ind.live {
            scan_ops = scan_ops
                .saturating_add(1)
                .saturating_add(u64::try_from(ind.terms.len()).unwrap_or(0));
            if let Some(f) = referenced.get_mut(ind.literal as usize) {
                *f = true;
            }
            for &(s, a) in &ind.terms {
                if a != 0
                    && let Some(f) = referenced.get_mut(s as usize)
                {
                    *f = true;
                }
            }
        }
    }
    for card in &ws.cardinalities {
        if card.live {
            scan_ops = scan_ops.saturating_add(u64::try_from(card.columns.len()).unwrap_or(0));
            for &s in &card.columns {
                if let Some(f) = referenced.get_mut(s as usize) {
                    *f = true;
                }
            }
        }
    }
    clock.record(
        clock::CounterFamily::Detection,
        scan_ops
            .saturating_add(u64::try_from(n).unwrap_or(0))
            .div_ceil(8)
            .max(1),
    );

    // First substitution formula eliminating each original slot.
    let mut subst_of: Vec<Option<u32>> = vec![None; n];
    for (idx, f) in ws.substitutions.iter().enumerate() {
        if let Some(first @ None) = subst_of.get_mut(f.column as usize) {
            *first =
                Some(u32::try_from(idx).map_err(|_| record::PresolveError::ArithmeticOverflow)?);
        }
    }
    let mut merged_info: Vec<Option<(u32, i64)>> = vec![None; n];
    for m in &ws.merges {
        if let Some(slot) = merged_info.get_mut(m.absorbed as usize) {
            *slot = Some((m.rep, m.absorbed_upper));
        }
    }

    let mut kept_orig_slots: Vec<usize> = Vec::new();
    let mut orig_to_red: Vec<Option<problem::column::Id>> = vec![None; n];

    for slot in 0..n {
        if subst_of.get(slot).copied().flatten().is_some()
            || merged_info.get(slot).copied().flatten().is_some()
        {
            continue;
        }
        let elim = ws.eliminated.get(slot).copied().unwrap_or(false);
        let is_fixed_open = ws
            .fixed_value(u32::try_from(slot).unwrap_or(u32::MAX))
            .is_some()
            && !referenced.get(slot).copied().unwrap_or(false)
            && ws.col_guards.get(slot).copied() == Some(working::Guard::Open)
            && !ws.level_cols.get(slot).copied().unwrap_or(false);

        if elim || is_fixed_open {
            continue;
        }
        let red_id = problem::column::Id::new(
            u32::try_from(kept_orig_slots.len())
                .map_err(|_| record::PresolveError::ArithmeticOverflow)?,
        );
        if let Some(m) = orig_to_red.get_mut(slot) {
            *m = Some(red_id);
        }
        kept_orig_slots.push(slot);
    }

    // Build reduced columns and objective offsets for fixed-eliminated columns.
    let mut red_columns = Vec::with_capacity(kept_orig_slots.len());
    let mut col_fates = vec![
        postsolve::Fate::Fixed {
            value: 0,
            fixing: record::Fixing::FixedInitially
        };
        n
    ];
    let mut obj_offsets: Vec<i128> = ws.objectives.iter().map(|o| o.constant).collect();

    for (red_idx, &orig_slot) in kept_orig_slots.iter().enumerate() {
        let (Some(&b), Some(&o), Some(&k)) = (
            ws.boxes.get(orig_slot),
            ws.opens.get(orig_slot),
            ws.kinds.get(orig_slot),
        ) else {
            continue;
        };
        let lo_side = if o.lower_open {
            problem::column::Side::Free
        } else {
            problem::column::Side::Finite(b.lower())
        };
        let hi_side = if o.upper_open {
            problem::column::Side::Free
        } else {
            problem::column::Side::Finite(b.upper())
        };
        let col = problem::column::Column::sided(lo_side, hi_side, k)
            .map_err(|_| record::PresolveError::ArithmeticOverflow)?;
        red_columns.push(col);
        let red_id = problem::column::Id::new(
            u32::try_from(red_idx).map_err(|_| record::PresolveError::ArithmeticOverflow)?,
        );
        if let Some(f) = col_fates.get_mut(orig_slot) {
            *f = postsolve::Fate::Kept(red_id);
        }
    }

    for slot in 0..n {
        if orig_to_red.get(slot).copied().flatten().is_some() {
            continue;
        }
        if let Some((orig_rep, upper)) = merged_info.get(slot).copied().flatten() {
            if let Some(f) = col_fates.get_mut(slot) {
                *f = if let Some(red_rep) = orig_to_red.get(orig_rep as usize).copied().flatten() {
                    postsolve::Fate::Merged {
                        into: red_rep,
                        upper,
                    }
                } else {
                    postsolve::Fate::MergedEliminated {
                        rep: problem::column::Id::new(orig_rep),
                        upper,
                    }
                };
            }
            continue;
        }
        if let Some(sub_idx) = subst_of.get(slot).copied().flatten() {
            if let Some(f) = col_fates.get_mut(slot) {
                *f = postsolve::Fate::Substituted(sub_idx);
            }
            continue;
        }
        let val = ws
            .fixed_value(u32::try_from(slot).unwrap_or(u32::MAX))
            .unwrap_or(0);
        let fixing = ws
            .col_fixings
            .get(slot)
            .and_then(|f| *f)
            .unwrap_or(record::Fixing::Dual);
        if let Some(f) = col_fates.get_mut(slot) {
            *f = postsolve::Fate::Fixed { value: val, fixing };
        }
        let slot_u32 = u32::try_from(slot).unwrap_or(u32::MAX);
        for (obj_i, obj) in ws.objectives.iter().enumerate() {
            if let Some(&c) = obj.terms.get(&slot_u32)
                && let Some(off) = obj_offsets.get_mut(obj_i)
            {
                let add = c
                    .checked_mul(i128::from(val))
                    .ok_or(record::PresolveError::ArithmeticOverflow)?;
                *off = (*off)
                    .checked_add(add)
                    .ok_or(record::PresolveError::ArithmeticOverflow)?;
            }
        }
    }

    // Build flattened transitive merged runs grouped by surviving root representative column.
    let mut direct_rep: Vec<Option<u32>> = vec![None; n];
    let mut children_lo_sum = vec![0_i128; n];
    let mut children_hi_sum = vec![0_i128; n];
    let mut merge_entries: Vec<(u32, i64, i64)> = Vec::with_capacity(ws.merges.len());
    let mut merge_bounds_valid = vec![true; n];
    for m in &ws.merges {
        let abs_idx = m.absorbed as usize;
        let rep_idx = m.rep as usize;
        if let Some(slot) = direct_rep.get_mut(abs_idx) {
            *slot = Some(m.rep);
        }
        let child_lo = children_lo_sum.get(abs_idx).copied().unwrap_or(0);
        let child_hi = children_hi_sum.get(abs_idx).copied().unwrap_or(0);
        let own_lo = i128::from(m.absorbed_lower).checked_sub(child_lo);
        let own_hi = i128::from(m.absorbed_upper).checked_sub(child_hi);
        if let (Some(lo_i), Some(hi_i)) = (own_lo, own_hi)
            && let (Ok(lo64), Ok(hi64)) = (i64::try_from(lo_i), i64::try_from(hi_i))
        {
            merge_entries.push((m.absorbed, lo64, hi64));
        } else if let Some(flag) = merge_bounds_valid.get_mut(rep_idx) {
            *flag = false;
        }
        if let (Some(dst_lo), Some(dst_hi)) = (
            children_lo_sum.get_mut(rep_idx),
            children_hi_sum.get_mut(rep_idx),
        ) {
            match (
                dst_lo.checked_add(i128::from(m.absorbed_lower)),
                dst_hi.checked_add(i128::from(m.absorbed_upper)),
            ) {
                (Some(nl), Some(nh)) => {
                    *dst_lo = nl;
                    *dst_hi = nh;
                }
                _ => {
                    if let Some(flag) = merge_bounds_valid.get_mut(rep_idx) {
                        *flag = false;
                    }
                }
            }
        }
    }

    let mut runs_map: BTreeMap<u32, Vec<(problem::column::Id, i64, i64)>> = BTreeMap::new();
    for (absorbed, own_lo, own_hi) in merge_entries {
        let mut root = absorbed;
        let mut hops = 0_usize;
        let mut chain_valid = merge_bounds_valid
            .get(root as usize)
            .copied()
            .unwrap_or(false);
        while let Some(next_rep) = direct_rep.get(root as usize).copied().flatten() {
            root = next_rep;
            chain_valid &= merge_bounds_valid
                .get(root as usize)
                .copied()
                .unwrap_or(false);
            hops = hops.saturating_add(1);
            if hops > n {
                chain_valid = false;
                break;
            }
        }
        if chain_valid {
            runs_map.entry(root).or_default().push((
                problem::column::Id::new(absorbed),
                own_lo,
                own_hi,
            ));
        }
    }
    let mut runs = Vec::new();
    for (rep_slot, mut members) in runs_map {
        let rep_idx = rep_slot as usize;
        if let Some(red_rep) = orig_to_red.get(rep_idx).copied().flatten()
            && ws
                .opens
                .get(rep_idx)
                .copied()
                .is_some_and(math::Open::both_bounded)
            && let Some(&rep_box) = ws.boxes.get(rep_idx)
            && let (Some(c_lo), Some(c_hi)) =
                (children_lo_sum.get(rep_idx), children_hi_sum.get(rep_idx))
            && let (Some(rep_own_lo), Some(rep_own_hi)) = (
                i128::from(rep_box.lower()).checked_sub(*c_lo),
                i128::from(rep_box.upper()).checked_sub(*c_hi),
            )
            && let (Ok(rep_lo64), Ok(rep_hi64)) =
                (i64::try_from(rep_own_lo), i64::try_from(rep_own_hi))
            && rep_lo64 <= rep_hi64
        {
            members.sort_unstable_by_key(|&(id, _, _)| id);
            runs.push(postsolve::RunSplit {
                reduced_rep: red_rep,
                orig_rep: problem::column::Id::new(rep_slot),
                orig_rep_lower: rep_lo64,
                orig_rep_upper: rep_hi64,
                members,
            });
        }
    }

    // 2. Emit live constraints: linear rows (including synchronized Big-M shadows),
    // surviving native indicators, and surviving native cardinalities.
    let mut red_constraints = Vec::new();
    let mut row_fates = vec![postsolve::RowFate::Removed; ws.num_orig_constraints];
    let mut orig_cid_to_red: BTreeMap<usize, problem::constraint::Id> = BTreeMap::new();

    for row in &ws.rows {
        if !row.live {
            continue;
        }
        let (terms, constant_shift) = remap_and_fold_terms(&row.terms, &orig_to_red, ws)?;
        let rem_lo = match row.lower {
            Some(l) => Some(
                l.checked_sub(constant_shift)
                    .ok_or(record::PresolveError::ArithmeticOverflow)?,
            ),
            None => None,
        };
        let rem_hi = match row.upper {
            Some(u) => Some(
                u.checked_sub(constant_shift)
                    .ok_or(record::PresolveError::ArithmeticOverflow)?,
            ),
            None => None,
        };
        let empty_infeasible =
            terms.is_empty() && (rem_lo.is_some_and(|l| l > 0) || rem_hi.is_some_and(|u| u < 0));
        if terms.is_empty() && !empty_infeasible {
            continue;
        }
        let range = range_from_opt_i128(rem_lo, rem_hi)?;
        let red_cid = problem::constraint::Id::new(
            u32::try_from(red_constraints.len())
                .map_err(|_| record::PresolveError::ArithmeticOverflow)?,
        );
        red_constraints.push(problem::constraint::Constraint::linear(
            problem::constraint::LinearConstraint::new(terms, range),
            row.origin,
        ));
        if let Some(orig_cid) = row.orig_id {
            orig_cid_to_red.insert(orig_cid.slot(), red_cid);
            if let Some(rf) = row_fates.get_mut(orig_cid.slot()) {
                *rf = postsolve::RowFate::Kept {
                    constraint: red_cid,
                    constant: constant_shift,
                };
            }
        }
    }

    for ind in &ws.indicators {
        if !ind.live {
            continue;
        }
        let Some(red_lit) = orig_to_red.get(ind.literal as usize).copied().flatten() else {
            continue;
        };
        let (terms, constant_shift) = remap_and_fold_terms(&ind.terms, &orig_to_red, ws)?;
        let rem_lo = match ind.lower {
            Some(l) => Some(
                l.checked_sub(constant_shift)
                    .ok_or(record::PresolveError::ArithmeticOverflow)?,
            ),
            None => None,
        };
        let rem_hi = match ind.upper {
            Some(u) => Some(
                u.checked_sub(constant_shift)
                    .ok_or(record::PresolveError::ArithmeticOverflow)?,
            ),
            None => None,
        };
        let range = range_from_opt_i128(rem_lo, rem_hi)?;
        let red_cid = problem::constraint::Id::new(
            u32::try_from(red_constraints.len())
                .map_err(|_| record::PresolveError::ArithmeticOverflow)?,
        );
        red_constraints.push(problem::constraint::Constraint::indicator(
            problem::constraint::IndicatorConstraint::with_mode(
                red_lit,
                ind.active_on,
                ind.mode,
                terms,
                range,
            ),
            ind.origin,
        ));
        if let Some(orig_cid) = ind.orig_id {
            orig_cid_to_red.insert(orig_cid.slot(), red_cid);
            if let Some(rf) = row_fates.get_mut(orig_cid.slot()) {
                *rf = postsolve::RowFate::Kept {
                    constraint: red_cid,
                    constant: constant_shift,
                };
            }
        }
    }

    for card in &ws.cardinalities {
        if !card.live {
            continue;
        }
        let mut red_cols = Vec::with_capacity(card.columns.len());
        let mut fixed_ones = 0_u32;
        for &orig_col in &card.columns {
            if let Some(rc) = orig_to_red.get(orig_col as usize).copied().flatten() {
                red_cols.push(rc);
            } else if ws.fixed_value(orig_col) == Some(1) {
                fixed_ones = fixed_ones.saturating_add(1);
            }
        }
        if red_cols.is_empty() {
            continue;
        }
        let rem_rhs = card.rhs.saturating_sub(fixed_ones);
        let red_cid = problem::constraint::Id::new(
            u32::try_from(red_constraints.len())
                .map_err(|_| record::PresolveError::ArithmeticOverflow)?,
        );
        red_constraints.push(problem::constraint::Constraint::cardinality(
            problem::constraint::CardinalityConstraint::new(red_cols, card.sense, rem_rhs),
            card.origin,
        ));
        if let Some(orig_cid) = card.orig_id {
            orig_cid_to_red.insert(orig_cid.slot(), red_cid);
            if let Some(rf) = row_fates.get_mut(orig_cid.slot()) {
                *rf = postsolve::RowFate::Kept {
                    constraint: red_cid,
                    constant: i128::from(fixed_ones),
                };
            }
        }
    }

    // Record RowMerged records cleanly in row_fates as Joined { into }.
    for rec in &ws.records {
        if let record::Record::RowMerged { into, absorbed } = rec
            && let (Some(&red_into), Some(rf)) = (
                orig_cid_to_red.get(&into.slot()),
                row_fates.get_mut(absorbed.slot()),
            )
        {
            *rf = postsolve::RowFate::Joined { into: red_into };
        }
    }

    // 3. Remap objectives, levels, tie order, priorities, annotations, and keys.
    let mut red_objs = Vec::with_capacity(ws.objectives.len());
    for obj in &ws.objectives {
        let mut terms = Vec::new();
        for (&orig_slot, &coeff_wide) in &obj.terms {
            if let Some(red_id) = orig_to_red.get(orig_slot as usize).copied().flatten()
                && coeff_wide != 0
            {
                let c64 = i64::try_from(coeff_wide)
                    .map_err(|_| record::PresolveError::ArithmeticOverflow)?;
                terms.push((red_id, c64));
            }
        }
        red_objs.push(problem::objective::Objective::new(terms));
    }

    let mut red_levels = Vec::with_capacity(orig.objectives().levels().count());
    for (_, lvl) in orig.objectives().levels() {
        let obj_idx = lvl.objective().slot();
        let shift = obj_offsets.get(obj_idx).copied().unwrap_or(0);
        let new_offset = lvl
            .offset()
            .checked_add(shift)
            .ok_or(record::PresolveError::ArithmeticOverflow)?;
        let new_row = lvl
            .row()
            .and_then(|cid| orig_cid_to_red.get(&cid.slot()).copied());
        red_levels.push(problem::objective::Level::new(
            lvl.objective(),
            new_offset,
            lvl.grid(),
            lvl.rule(),
            new_row,
            lvl.position(),
        ));
    }

    let red_tie = remap_tie(orig.tie(), &orig_to_red);
    let red_priorities = remap_priorities(orig.priorities(), &kept_orig_slots);
    let red_annotations = remap_annotations(
        orig.annotations(),
        &kept_orig_slots,
        red_constraints.len(),
        &orig_cid_to_red,
    );
    let red_keys = remap_keys(
        orig.keys(),
        &kept_orig_slots,
        red_constraints.len(),
        &orig_cid_to_red,
    );

    let mut red_problem = problem::Problem::new(
        problem::column::Columns::new(red_columns),
        problem::constraint::Constraints::new(red_constraints),
        problem::objective::Objectives::new(red_objs, red_levels),
        red_tie,
        red_priorities,
        red_annotations,
    );
    if !red_keys.is_empty() {
        red_problem = red_problem.keyed(red_keys)?;
    }

    // 4. Compile structural metadata for the reduced model + preserve clique/GUB/implication/probe hints.
    let km = kernel::model::Model::from_problem(&red_problem)
        .map_err(|_| record::PresolveError::ArithmeticOverflow)?;
    let mut structure = kernel::structure::Structure::extract_from_model(&km, clock);
    merge_preserved_structure(
        &mut structure,
        &MergeContext {
            km: &km,
            ws,
            clique_structure,
            orig_to_red: &orig_to_red,
            orig_cid_to_red: &orig_cid_to_red,
        },
        clock,
    );

    let reduced_to_orig: Vec<problem::column::Id> = kept_orig_slots
        .iter()
        .filter_map(|&s| u32::try_from(s).ok().map(problem::column::Id::new))
        .collect();

    let postsolve = postsolve::Postsolve::from_map(
        postsolve::PostsolveMap {
            orig_cols: n,
            reduced_cols: kept_orig_slots.len(),
            col_fates,
            row_fates,
            reduced_to_orig,
            substitutions: ws.substitutions.clone(),
            transforms: ws.transforms.clone(),
            obj_offsets,
            runs,
        },
        ws.records.clone(),
    );

    Ok(EmittedReduction {
        problem: red_problem,
        postsolve,
        structure,
        probe_observations: ws.probe_observations.clone(),
    })
}

fn remap_and_fold_terms(
    terms: &[(u32, i64)],
    orig_to_red: &[Option<problem::column::Id>],
    ws: &working::Working,
) -> Result<(Vec<(problem::column::Id, i64)>, i128), record::PresolveError> {
    let mut constant_shift = 0_i128;
    let mut remapped = Vec::with_capacity(terms.len());
    for &(orig_slot, coeff) in terms {
        if coeff == 0 {
            continue;
        }
        if let Some(red_id) = orig_to_red.get(orig_slot as usize).copied().flatten() {
            remapped.push((red_id, coeff));
        } else {
            let fixed_v = ws.fixed_value(orig_slot).unwrap_or(0);
            let add = i128::from(coeff)
                .checked_mul(i128::from(fixed_v))
                .ok_or(record::PresolveError::ArithmeticOverflow)?;
            constant_shift = constant_shift
                .checked_add(add)
                .ok_or(record::PresolveError::ArithmeticOverflow)?;
        }
    }

    Ok((remapped, constant_shift))
}

fn range_from_opt_i128(
    lower: Option<i128>,
    upper: Option<i128>,
) -> Result<domain::Range, record::PresolveError> {
    match (lower, upper) {
        (Some(lo), Some(hi)) => {
            if !math::side_fits(lo) || !math::side_fits(hi) {
                return Err(record::PresolveError::ArithmeticOverflow);
            }
            let l64 = i64::try_from(lo).map_err(|_| record::PresolveError::ArithmeticOverflow)?;
            let u64v = i64::try_from(hi).map_err(|_| record::PresolveError::ArithmeticOverflow)?;
            if l64 == u64v {
                Ok(domain::Range::Equal(l64))
            } else {
                Ok(domain::Range::between(l64, u64v)?)
            }
        }
        (Some(lo), None) => {
            if !math::side_fits(lo) {
                return Err(record::PresolveError::ArithmeticOverflow);
            }
            let l64 = i64::try_from(lo).map_err(|_| record::PresolveError::ArithmeticOverflow)?;
            Ok(domain::Range::AtLeast(l64))
        }
        (None, Some(hi)) => {
            if !math::side_fits(hi) {
                return Err(record::PresolveError::ArithmeticOverflow);
            }
            let u64v = i64::try_from(hi).map_err(|_| record::PresolveError::ArithmeticOverflow)?;
            Ok(domain::Range::AtMost(u64v))
        }
        (None, None) => Ok(domain::Range::AtLeast(0)),
    }
}

pub(super) fn remap_tie(
    orig: &problem::metadata::TieOrder,
    orig_to_red: &[Option<problem::column::Id>],
) -> problem::metadata::TieOrder {
    let entries: Vec<_> = orig
        .entries()
        .iter()
        .filter_map(|e| {
            let red_c = orig_to_red.get(e.column().slot()).copied().flatten()?;
            Some(problem::metadata::TieEntry::new(
                e.coordinate(),
                red_c,
                e.scale(),
            ))
        })
        .collect();

    problem::metadata::TieOrder::new(entries)
}

pub(super) fn remap_priorities(
    orig: &problem::metadata::PriorityOrder,
    kept_orig_slots: &[usize],
) -> problem::metadata::PriorityOrder {
    if orig.classes().is_empty() && orig.indicators().is_none() {
        return problem::metadata::PriorityOrder::default();
    }
    let classes: Vec<_> = kept_orig_slots
        .iter()
        .map(|&s| orig.classes().get(s).copied().flatten())
        .collect();

    problem::metadata::PriorityOrder::new(classes, orig.indicators())
}

pub(super) fn remap_annotations(
    orig: &problem::metadata::Annotations,
    kept_orig_slots: &[usize],
    num_red_cons: usize,
    orig_cid_to_red: &BTreeMap<usize, problem::constraint::Id>,
) -> problem::metadata::Annotations {
    let mut entries = Vec::with_capacity(orig.entries().len());
    for entry in orig.entries() {
        match entry.target() {
            problem::metadata::AnnotationTarget::Columns => {
                let vals: Vec<_> = kept_orig_slots
                    .iter()
                    .map(|&s| entry.values().get(s).copied().flatten())
                    .collect();
                entries.push(problem::metadata::AnnotationEntry::new(
                    entry.key(),
                    entry.target(),
                    vals,
                ));
            }
            problem::metadata::AnnotationTarget::Constraints => {
                let mut vals = vec![None; num_red_cons];
                for (&orig_slot, &red_cid) in orig_cid_to_red {
                    if let Some(dst) = vals.get_mut(red_cid.slot()) {
                        *dst = entry.values().get(orig_slot).copied().flatten();
                    }
                }
                entries.push(problem::metadata::AnnotationEntry::new(
                    entry.key(),
                    entry.target(),
                    vals,
                ));
            }
        }
    }

    problem::metadata::Annotations::new(entries)
}

pub(super) fn remap_keys(
    orig: &problem::metadata::Keys,
    kept_orig_slots: &[usize],
    num_red_cons: usize,
    orig_cid_to_red: &BTreeMap<usize, problem::constraint::Id>,
) -> problem::metadata::Keys {
    if orig.is_empty() {
        return problem::metadata::Keys::default();
    }
    let col_keys: Vec<_> = kept_orig_slots
        .iter()
        .map(|&s| orig.columns().get(s).copied().flatten())
        .collect();
    let mut con_keys = vec![None; num_red_cons];
    for (&orig_slot, &red_cid) in orig_cid_to_red {
        if let Some(dst) = con_keys.get_mut(red_cid.slot()) {
            *dst = orig.constraints().get(orig_slot).copied().flatten();
        }
    }

    problem::metadata::Keys::new(col_keys, con_keys)
}

type ImplicationKey = (
    problem::column::Id,
    domain::Side,
    i64,
    problem::column::Id,
    domain::Side,
    i64,
);

struct MergeContext<'a> {
    km: &'a kernel::model::Model,
    ws: &'a working::Working,
    clique_structure: Option<&'a super::clique::CliqueAnalysis>,
    orig_to_red: &'a [Option<problem::column::Id>],
    orig_cid_to_red: &'a BTreeMap<usize, problem::constraint::Id>,
}

fn merge_preserved_structure(
    structure: &mut kernel::structure::Structure,
    ctx: &MergeContext<'_>,
    clock: &mut clock::DetClock,
) {
    let ws = ctx.ws;
    let km = ctx.km;
    let orig_to_red = ctx.orig_to_red;
    let orig_cid_to_red = ctx.orig_cid_to_red;

    if (ctx.clique_structure.is_none() && ws.probe_observations.is_empty())
        || clock.is_frame_expired()
    {
        return;
    }

    let root_val = kernel::structure::global_validity();
    let cols = km.columns();

    let mut seen_cliques: BTreeMap<
        (
            Vec<kernel::structure::BinaryLiteral>,
            kernel::structure::CliqueSense,
        ),
        usize,
    > = BTreeMap::new();
    for (idx, rec) in structure.cliques.records().iter().enumerate() {
        seen_cliques.insert((rec.members.clone(), rec.sense), idx);
    }

    let mut seen_gubs: BTreeSet<(problem::column::Id, usize)> = structure
        .gubs
        .links()
        .iter()
        .map(|link| (link.target, link.clique_index))
        .collect();

    let mut seen_imps: BTreeSet<ImplicationKey> = structure
        .implications
        .edges()
        .iter()
        .map(|edge| {
            (
                edge.trigger.column,
                edge.trigger.side,
                edge.trigger.value,
                edge.implied.column,
                edge.implied.side,
                edge.implied.value,
            )
        })
        .collect();

    let seed_ops = structure
        .cliques
        .records()
        .len()
        .saturating_add(structure.gubs.links().len())
        .saturating_add(structure.implications.edges().len());
    if seed_ops > 0 {
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(seed_ops.div_ceil(8)).unwrap_or(1),
        );
    }

    if let Some(ca) = ctx.clique_structure {
        let mut ca_clique_to_red = vec![None; ca.cliques.records().len()];
        for (ca_idx, rec) in ca.cliques.records().iter().enumerate() {
            if clock.is_frame_expired() {
                return;
            }
            clock.record(
                clock::CounterFamily::Detection,
                u64::try_from(rec.members.len().div_ceil(8).max(1)).unwrap_or(1),
            );
            let mut mapped_members = Vec::with_capacity(rec.members.len());
            let mut all_dropped_falsified = true;
            for m in &rec.members {
                if let Some(red_c) = orig_to_red.get(m.column.slot()).copied().flatten()
                    && cols.get(red_c.slot()).is_some_and(|c| c.binary)
                {
                    mapped_members.push(kernel::structure::BinaryLiteral {
                        column: red_c,
                        polarity: m.polarity,
                    });
                } else {
                    let fixed = u32::try_from(m.column.slot())
                        .ok()
                        .and_then(|s| ws.fixed_value(s));
                    let is_falsified = fixed.is_some_and(|v| match m.polarity {
                        kernel::structure::BinaryPolarity::One => v == 0,
                        kernel::structure::BinaryPolarity::Zero => v == 1,
                    });
                    if !is_falsified {
                        all_dropped_falsified = false;
                    }
                }
            }
            mapped_members.sort();
            mapped_members.dedup();
            if mapped_members.len() < 2 {
                continue;
            }
            let sense = if matches!(rec.sense, kernel::structure::CliqueSense::ExactlyOne)
                && all_dropped_falsified
            {
                kernel::structure::CliqueSense::ExactlyOne
            } else {
                kernel::structure::CliqueSense::AtMostOne
            };
            let red_c_idx =
                if let Some(&existing) = seen_cliques.get(&(mapped_members.clone(), sense)) {
                    existing
                } else {
                    let inserted = structure.cliques.insert(kernel::structure::CliqueRecord {
                        members: mapped_members.clone(),
                        sense,
                        support: rec
                            .support
                            .and_then(|cid| orig_cid_to_red.get(&cid.slot()).copied()),
                        validity: root_val,
                    });
                    seen_cliques.insert((mapped_members, sense), inserted);
                    inserted
                };
            if let Some(slot) = ca_clique_to_red.get_mut(ca_idx) {
                *slot = Some(red_c_idx);
            }
        }

        for (l_idx, link) in ca.gubs.links().iter().enumerate() {
            if l_idx.is_multiple_of(8) {
                clock.record(clock::CounterFamily::Detection, 1);
                if clock.is_frame_expired() {
                    return;
                }
            }
            if let Some(red_target) = orig_to_red.get(link.target.slot()).copied().flatten()
                && let Some(red_clique_idx) =
                    ca_clique_to_red.get(link.clique_index).copied().flatten()
                && seen_gubs.insert((red_target, red_clique_idx))
            {
                structure.gubs.insert(kernel::structure::GubLink {
                    target: red_target,
                    clique_index: red_clique_idx,
                    support: link
                        .support
                        .and_then(|cid| orig_cid_to_red.get(&cid.slot()).copied()),
                    validity: root_val,
                });
            }
        }

        let clique_supports: BTreeSet<problem::constraint::Id> = structure
            .cliques
            .records()
            .iter()
            .filter_map(|rec| rec.support)
            .collect();
        let mut vub_pairs: BTreeSet<(problem::column::Id, problem::column::Id)> = BTreeSet::new();
        for col_slot in 0..km.num_cols() {
            if col_slot.is_multiple_of(16) {
                clock.record(clock::CounterFamily::Detection, 1);
                if clock.is_frame_expired() {
                    return;
                }
            }
            if let Ok(slot_u32) = u32::try_from(col_slot) {
                let col_id = problem::column::Id::new(slot_u32);
                for vub in structure.vubs.entries_of(col_id) {
                    vub_pairs.insert((vub.variable, vub.binary));
                }
            }
        }

        for (e_idx, edge) in ca.implications.edges().iter().enumerate() {
            if e_idx.is_multiple_of(8) {
                clock.record(clock::CounterFamily::Detection, 1);
                if clock.is_frame_expired() {
                    return;
                }
            }
            let Some(red_trig) = orig_to_red
                .get(edge.trigger.column.slot())
                .copied()
                .flatten()
            else {
                continue;
            };
            let Some(red_imp) = orig_to_red
                .get(edge.implied.column.slot())
                .copied()
                .flatten()
            else {
                continue;
            };
            if red_trig == red_imp || !cols.get(red_trig.slot()).is_some_and(|c| c.binary) {
                continue;
            }
            if !is_non_trivial_literal(cols, red_imp, edge.implied.side, edge.implied.value) {
                continue;
            }
            let red_support = edge
                .support
                .and_then(|cid| orig_cid_to_red.get(&cid.slot()).copied());
            if red_support.is_some_and(|rc| clique_supports.contains(&rc)) {
                continue;
            }
            let imp_is_bin = cols.get(red_imp.slot()).is_some_and(|c| c.binary);
            if !imp_is_bin
                && matches!(edge.implied.side, domain::Side::Upper)
                && vub_pairs.contains(&(red_imp, red_trig))
            {
                continue;
            }
            let key = (
                red_trig,
                edge.trigger.side,
                edge.trigger.value,
                red_imp,
                edge.implied.side,
                edge.implied.value,
            );
            if seen_imps.insert(key) {
                let _ = structure
                    .implications
                    .insert(kernel::structure::ImplicationEdge {
                        trigger: kernel::trail::Literal::new(
                            red_trig,
                            edge.trigger.side,
                            edge.trigger.value,
                        ),
                        implied: kernel::trail::Literal::new(
                            red_imp,
                            edge.implied.side,
                            edge.implied.value,
                        ),
                        support: red_support,
                        validity: root_val,
                    });
            }
        }
    }

    let mut imp_scan = 0_usize;
    for obs in &ws.probe_observations {
        if clock.is_frame_expired() {
            return;
        }
        if !matches!(obs.verdict, record::ProbeVerdict::Feasible) {
            continue;
        }
        let Some(red_trig) = orig_to_red.get(obs.column as usize).copied().flatten() else {
            continue;
        };
        if !cols.get(red_trig.slot()).is_some_and(|c| c.binary) {
            continue;
        }
        let trigger = if obs.value == 1 {
            kernel::trail::Literal::lower(red_trig, 1)
        } else if obs.value == 0 {
            kernel::trail::Literal::upper(red_trig, 0)
        } else {
            continue;
        };
        for &(imp_col, side, value) in &obs.implied {
            imp_scan = imp_scan.saturating_add(1);
            if imp_scan.is_multiple_of(8) {
                clock.record(clock::CounterFamily::Detection, 1);
                if clock.is_frame_expired() {
                    return;
                }
            }
            let Some(red_imp) = orig_to_red.get(imp_col as usize).copied().flatten() else {
                continue;
            };
            if red_imp == red_trig || !is_non_trivial_literal(cols, red_imp, side, value) {
                continue;
            }
            let key = (red_trig, trigger.side, trigger.value, red_imp, side, value);
            if seen_imps.insert(key) {
                let _ = structure
                    .implications
                    .insert(kernel::structure::ImplicationEdge {
                        trigger,
                        implied: kernel::trail::Literal::new(red_imp, side, value),
                        support: None,
                        validity: root_val,
                    });
            }
        }
    }
}

fn is_non_trivial_literal(
    cols: &[kernel::model::ColumnSpec],
    col: problem::column::Id,
    side: domain::Side,
    value: i64,
) -> bool {
    let Some(spec) = cols.get(col.slot()) else {
        return false;
    };
    match side {
        domain::Side::Lower => spec.lower.finite().is_none_or(|lo| value > lo),
        domain::Side::Upper => spec.upper.finite().is_none_or(|hi| value < hi),
    }
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem, space};

    use crate::kernel::{structure, trail};
    use crate::policy;
    use crate::presolve::{self, clique, emit, record, working};

    #[test]
    fn emitted_structure_populates_vubs_on_reduced_model() {
        let tag = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));
        let mut b = problem::builder::Builder::new();
        let y = b.add_binary().unwrap();
        let z = b.add_binary().unwrap();
        let x = b.add_continuous(0, 500).unwrap();
        let w = b.add_integer(0, 100).unwrap();
        // Force z = 1 so presolve runs and reduces z while keeping x - 300*y <= 0 intact.
        b.add_linear_domain(vec![(z, 1)], domain::Range::Equal(1), tag(0))
            .unwrap();
        b.add_linear_domain(vec![(x, 1), (y, -300)], domain::Range::AtMost(0), tag(1))
            .unwrap();
        b.add_linear_domain(vec![(x, 1), (w, 1)], domain::Range::AtLeast(50), tag(2))
            .unwrap();
        b.add_linear_domain(vec![(x, 1), (w, 2)], domain::Range::AtMost(400), tag(3))
            .unwrap();
        b.objective(vec![(x, 1), (y, 10), (w, 2), (z, 5)]).unwrap();
        let prob = b.build().unwrap();

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let out = presolve::Presolve::run(
            &prob,
            policy::PresolvePolicy::default(),
            space::Acceptance::Every,
            None,
            None,
            &mut clk,
        )
        .unwrap();
        let record::Outcome::Reduced(red) = out else {
            panic!("expected Reduced");
        };
        let red_x = match red.postsolve.column_fates().and_then(|f| f.get(x.slot())) {
            Some(crate::presolve::postsolve::Fate::Kept(id)) => *id,
            other => panic!("expected kept x, got {other:?}"),
        };
        let vubs = red.structure.vubs.entries_of(red_x);
        assert_eq!(vubs.len(), 1);
        assert_eq!(vubs.first().map(|v| (v.factor, v.offset)), Some((300, 0)));
    }

    #[test]
    fn emit_merges_clique_implications_gubs_and_probe_observations() {
        let tag = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));
        let mut b = problem::builder::Builder::new();
        let y0 = b.add_binary().unwrap();
        let y1 = b.add_binary().unwrap();
        let x = b.add_integer(0, 20).unwrap();
        b.add_linear_domain(vec![(y0, 1), (y1, 1)], domain::Range::Equal(1), tag(0))
            .unwrap();
        b.add_linear_domain(vec![(x, 1), (y0, -10)], domain::Range::AtMost(5), tag(1))
            .unwrap();
        b.objective(vec![(x, 1), (y0, 3), (y1, 2)]).unwrap();
        let prob = b.build().unwrap();

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();

        let mut ca = clique::CliqueAnalysis {
            cliques: structure::CliqueTable::new(),
            gubs: structure::GubTable::new(),
            implications: structure::ImplicationTable::new(),
            modified: false,
            cover: clique::CoverIndex::default(),
        };
        let root_val = structure::global_validity();
        let c_idx = ca.cliques.insert(structure::CliqueRecord {
            members: vec![
                structure::BinaryLiteral::new(y0, structure::BinaryPolarity::One),
                structure::BinaryLiteral::new(y1, structure::BinaryPolarity::One),
            ],
            sense: structure::CliqueSense::ExactlyOne,
            support: None,
            validity: root_val,
        });
        ca.gubs.insert(structure::GubLink {
            target: x,
            clique_index: c_idx,
            support: None,
            validity: root_val,
        });
        let _ = ca.implications.insert(structure::ImplicationEdge {
            trigger: trail::Literal::lower(y0, 1),
            implied: trail::Literal::lower(x, 4),
            support: None,
            validity: root_val,
        });
        ws.probe_observations.push(record::ProbeObservation {
            column: u32::try_from(y1.slot()).unwrap(),
            value: 1,
            verdict: record::ProbeVerdict::Feasible,
            implied: vec![(u32::try_from(x.slot()).unwrap(), domain::Side::Upper, 7)],
        });

        let emitted = emit::emit_reduced(&ws, &prob, Some(&ca), &mut clk).unwrap();
        assert!(emitted.structure.gubs.links().iter().any(|g| g.target == x));
        assert!(emitted.structure.implications.edges().iter().any(|e| {
            e.trigger == trail::Literal::lower(y0, 1) && e.implied == trail::Literal::lower(x, 4)
        }));
        assert!(emitted.structure.implications.edges().iter().any(|e| {
            e.trigger == trail::Literal::lower(y1, 1) && e.implied == trail::Literal::upper(x, 7)
        }));
    }
}
