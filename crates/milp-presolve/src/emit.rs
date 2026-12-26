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

pub(crate) mod fold;

use std::collections::BTreeMap;

use milp_core::space::coord;
use milp_core::{clock, invariant, problem};
use milp_model::kernel;

use super::emit_structure;
use super::{postsolve, record, working};

fn inv(site: &'static &'static str) -> record::PresolveError {
    record::PresolveError::Invariant(invariant::Error::new(site))
}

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

/// Emits a validated reduced [`problem::Problem`], [`postsolve::Postsolve`], and
/// [`kernel::structure::Structure`] from `ws`.
pub fn emit_reduced(
    ws: &working::Working,
    orig: &problem::Problem,
    clique_structure: Option<&super::clique::CliqueAnalysis>,
    clock: &mut clock::DetClock,
) -> Result<EmittedReduction, record::PresolveError> {
    let referenced = mark_referenced(ws, clock);
    let plan = ColumnPlan::build(ws, &referenced)?;
    let (red_columns, mut col_fates) = plan.reduced_columns(ws)?;
    let mut obj_offsets: Vec<i128> = ws.form.objectives.iter().map(|o| o.constant).collect();
    plan.settle_eliminated(ws, &mut col_fates, &mut obj_offsets)?;
    let runs = merged_runs(ws, orig, &plan.orig_to_red);

    let mut rows = RowEmitter::new(ws, &plan.orig_to_red);
    rows.emit_linear()?;
    rows.emit_indicators()?;
    rows.emit_cardinalities()?;
    rows.join_merged_rows();
    let RowEmitter {
        constraints,
        row_fates,
        orig_cid_to_red,
        ..
    } = rows;

    let objectives = problem::objective::Objectives::new(
        reduced_objectives(ws, &plan.orig_to_red)?,
        reduced_levels(orig, &obj_offsets, &orig_cid_to_red)?,
    );
    let col_map = emit_structure::ColumnMap {
        orig_to_red: &plan.orig_to_red,
        kept_orig_slots: &plan.kept_orig_slots,
    };
    let con_map = emit_structure::ConstraintMap {
        count: constraints.len(),
        orig_to_red: &orig_cid_to_red,
    };
    let red_keys = emit_structure::remap_keys(orig.keys(), col_map, con_map);
    let mut red_problem = problem::Problem::new(
        problem::column::Columns::new(red_columns),
        problem::constraint::Constraints::new(constraints),
        objectives,
        emit_structure::remap_tie(orig.tie(), col_map),
        emit_structure::remap_priorities(orig.priorities(), col_map),
        emit_structure::remap_annotations(orig.annotations(), col_map, con_map),
    );
    if !red_keys.is_empty() {
        red_problem = red_problem.keyed(red_keys)?;
    }

    // Compile structural metadata for the reduced model and preserve clique, GUB, implication, and
    // probe hints.
    let km = kernel::model::Model::from_problem(&red_problem)
        .map_err(|_| record::PresolveError::ArithmeticOverflow)?;
    let mut structure = kernel::structure::Structure::extract_from_model(&km, clock);
    emit_structure::merge_preserved_structure(
        &mut structure,
        &emit_structure::MergeContext {
            km: &km,
            ws,
            clique_structure,
            orig_to_red: &plan.orig_to_red,
            orig_cid_to_red: &orig_cid_to_red,
        },
        clock,
    );

    let reduced_to_orig: Vec<coord::OrigCol> = plan
        .kept_orig_slots
        .iter()
        .filter_map(|&s| u32::try_from(s).ok().map(coord::OrigCol::new))
        .collect();

    let postsolve = postsolve::Postsolve::from_map(
        postsolve::PostsolveMap {
            orig_cols: ws.cols.num_orig_cols,
            reduced_cols: plan.kept_orig_slots.len(),
            col_fates,
            row_fates,
            reduced_to_orig,
            substitutions: ws.xform.substitutions_vec(),
            transforms: ws.xform.transforms.clone(),
            obj_offsets,
            runs,
        },
        ws.log
            .records
            .iter()
            .filter(|rec| !rec.is_bookkeeping())
            .cloned()
            .collect(),
    )
    .with_reduced(&red_problem);

    Ok(EmittedReduction {
        problem: red_problem,
        postsolve,
        structure,
        probe_observations: ws.log.probe_observations.clone(),
    })
}

/// Flags original columns that must survive in the reduced problem.
///
/// A column referenced by a live row, indicator (trigger or payload), or cardinality cannot be
/// dropped even if fixed on a partial crush.
fn mark_referenced(ws: &working::Working, clock: &mut clock::DetClock) -> Vec<bool> {
    let n = ws.cols.num_orig_cols;
    let mut referenced = vec![false; n];
    let mut scan_ops = 0_u64;
    for row in &ws.form.rows {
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
    for ind in &ws.form.indicators {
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
    for card in &ws.form.cardinalities {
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
    referenced
}

/// Column survival decisions and the original-to-reduced column map.
struct ColumnPlan {
    /// First substitution formula eliminating each original slot.
    subst_of: Vec<Option<u32>>,
    /// Representative and absorbed upper bound of each merged original slot.
    merged_info: Vec<Option<(u32, i64)>>,
    kept_orig_slots: Vec<usize>,
    orig_to_red: Vec<Option<problem::column::Id>>,
}

impl ColumnPlan {
    fn build(ws: &working::Working, referenced: &[bool]) -> Result<Self, record::PresolveError> {
        let n = ws.cols.num_orig_cols;
        let mut subst_of: Vec<Option<u32>> = vec![None; n];
        for (idx, f) in ws.xform.substitutions().enumerate() {
            if let Some(first @ None) = subst_of.get_mut(f.column as usize) {
                *first = Some(
                    u32::try_from(idx).map_err(|_| record::PresolveError::ArithmeticOverflow)?,
                );
            }
        }
        let mut merged_info: Vec<Option<(u32, i64)>> = vec![None; n];
        for m in ws.xform.merges() {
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
            let elim = ws.cols.eliminated.get(slot).copied().unwrap_or(false);
            let is_referenced = referenced.get(slot).copied().unwrap_or(false);
            if elim && is_referenced {
                return Err(inv(&"emit::referenced_eliminated_col"));
            }
            let slot_u32 =
                u32::try_from(slot).map_err(|_| record::PresolveError::ArithmeticOverflow)?;
            let is_fixed_open = ws.fixed_value(slot_u32).is_some()
                && !is_referenced
                && ws.cols.col_guards.get(slot).copied() == Some(working::Guard::Open)
                && !ws.cols.is_level_col(slot);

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

        Ok(Self {
            subst_of,
            merged_info,
            kept_orig_slots,
            orig_to_red,
        })
    }

    /// Builds surviving reduced columns, with placeholder fates for every eliminated column.
    fn reduced_columns(
        &self,
        ws: &working::Working,
    ) -> Result<(Vec<problem::column::Column>, Vec<postsolve::Fate>), record::PresolveError> {
        let mut red_columns = Vec::with_capacity(self.kept_orig_slots.len());
        let mut col_fates = vec![
            postsolve::Fate::Fixed {
                value: 0,
                fixing: record::Fixing::FixedInitially
            };
            ws.cols.num_orig_cols
        ];
        for (red_idx, &orig_slot) in self.kept_orig_slots.iter().enumerate() {
            let (Some(&b), Some(&o), Some(&k)) = (
                ws.cols.boxes.get(orig_slot),
                ws.cols.opens.get(orig_slot),
                ws.cols.kinds.get(orig_slot),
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
                *f = postsolve::Fate::Kept(red_id.into());
            }
        }

        Ok((red_columns, col_fates))
    }

    /// Resolves the fate of every eliminated column and folds fixed ones into `obj_offsets`.
    fn settle_eliminated(
        &self,
        ws: &working::Working,
        col_fates: &mut [postsolve::Fate],
        obj_offsets: &mut [i128],
    ) -> Result<(), record::PresolveError> {
        for slot in 0..ws.cols.num_orig_cols {
            if self.orig_to_red.get(slot).copied().flatten().is_some() {
                continue;
            }
            if let Some((orig_rep, upper)) = self.merged_info.get(slot).copied().flatten() {
                if let Some(f) = col_fates.get_mut(slot) {
                    *f = if let Some(red_rep) =
                        self.orig_to_red.get(orig_rep as usize).copied().flatten()
                    {
                        postsolve::Fate::Merged {
                            into: red_rep.into(),
                            upper,
                        }
                    } else {
                        postsolve::Fate::MergedEliminated {
                            rep: coord::OrigCol::new(orig_rep),
                            upper,
                        }
                    };
                }
                continue;
            }
            if let Some(sub_idx) = self.subst_of.get(slot).copied().flatten() {
                if let Some(f) = col_fates.get_mut(slot) {
                    *f = postsolve::Fate::Substituted(sub_idx);
                }
                continue;
            }
            let slot_u32 =
                u32::try_from(slot).map_err(|_| record::PresolveError::ArithmeticOverflow)?;
            let val = ws
                .fixed_value(slot_u32)
                .ok_or_else(|| inv(&"emit::unfixed_eliminated_col"))?;
            let fixing = ws
                .xform
                .col_fixings
                .get(slot)
                .copied()
                .flatten()
                .ok_or_else(|| inv(&"emit::missing_eliminated_col_fixing"))?;
            if let Some(f) = col_fates.get_mut(slot) {
                *f = postsolve::Fate::Fixed { value: val, fixing };
            }
            for (obj_i, obj) in ws.form.objectives.iter().enumerate() {
                let c = obj.coeff(slot_u32);
                if c != 0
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

        Ok(())
    }
}

/// Returns the original finite box of `col`, or `None` when a side is open or the box is empty.
fn finite_orig_box(orig: &problem::Problem, col: problem::column::Id) -> Option<(i64, i64)> {
    let c = orig.columns().get(col)?;
    let (Some(lo), Some(hi)) = (c.lower().finite(), c.upper().finite()) else {
        return None;
    };
    (lo <= hi).then_some((lo, hi))
}

/// Builds flattened transitive merged runs grouped by surviving root representative column.
///
/// Bounds come directly from `orig.columns()` so post-merge tightening cannot invert or drop runs.
fn merged_runs(
    ws: &working::Working,
    orig: &problem::Problem,
    orig_to_red: &[Option<problem::column::Id>],
) -> Vec<postsolve::RunSplit> {
    let n = ws.cols.num_orig_cols;
    let mut direct_rep: Vec<Option<u32>> = vec![None; n];
    let mut absorbed_cols: Vec<u32> = Vec::with_capacity(ws.xform.merge_count());
    for m in ws.xform.merges() {
        if let Some(slot) = direct_rep.get_mut(m.absorbed as usize) {
            *slot = Some(m.rep);
        }
        absorbed_cols.push(m.absorbed);
    }

    let mut runs_map: BTreeMap<u32, Vec<(coord::OrigCol, i64, i64)>> = BTreeMap::new();
    let mut invalid_roots: BTreeMap<u32, bool> = BTreeMap::new();
    for absorbed in absorbed_cols {
        let mut root = absorbed;
        let mut hops = 0_usize;
        let mut chain_valid = true;
        while let Some(next_rep) = direct_rep.get(root as usize).copied().flatten() {
            root = next_rep;
            hops = hops.saturating_add(1);
            if hops > n {
                chain_valid = false;
                break;
            }
        }
        if !chain_valid {
            continue;
        }
        let abs_id = problem::column::Id::new(absorbed);
        let Some((lo, hi)) = finite_orig_box(orig, abs_id) else {
            invalid_roots.insert(root, true);
            continue;
        };
        runs_map
            .entry(root)
            .or_default()
            .push((abs_id.into(), lo, hi));
    }
    let mut runs = Vec::new();
    for (rep_slot, mut members) in runs_map {
        if invalid_roots.contains_key(&rep_slot) {
            continue;
        }
        let rep_id = problem::column::Id::new(rep_slot);
        if let Some(red_rep) = orig_to_red.get(rep_slot as usize).copied().flatten()
            && let Some((rep_lo64, rep_hi64)) = finite_orig_box(orig, rep_id)
        {
            members.sort_unstable_by_key(|&(id, _, _)| id);
            runs.push(postsolve::RunSplit {
                reduced_rep: red_rep.into(),
                orig_rep: rep_id.into(),
                orig_rep_lower: rep_lo64,
                orig_rep_upper: rep_hi64,
                members,
            });
        }
    }

    runs
}

/// Accumulates reduced constraints together with original row fates and the constraint map.
struct RowEmitter<'a> {
    ws: &'a working::Working,
    orig_to_red: &'a [Option<problem::column::Id>],
    constraints: Vec<problem::constraint::Constraint>,
    row_fates: Vec<postsolve::RowFate>,
    orig_cid_to_red: BTreeMap<usize, problem::constraint::Id>,
}

impl<'a> RowEmitter<'a> {
    fn new(ws: &'a working::Working, orig_to_red: &'a [Option<problem::column::Id>]) -> Self {
        Self {
            ws,
            orig_to_red,
            constraints: Vec::new(),
            row_fates: vec![postsolve::RowFate::Removed; ws.form.num_orig_constraints],
            orig_cid_to_red: BTreeMap::new(),
        }
    }

    /// Appends `constraint`, recording original row `orig_id` as kept with `constant` folded out.
    fn push(
        &mut self,
        constraint: problem::constraint::Constraint,
        orig_id: Option<problem::constraint::Id>,
        constant: i128,
    ) -> Result<(), record::PresolveError> {
        let red_cid = problem::constraint::Id::new(
            u32::try_from(self.constraints.len())
                .map_err(|_| record::PresolveError::ArithmeticOverflow)?,
        );
        self.constraints.push(constraint);
        if let Some(orig_cid) = orig_id {
            self.orig_cid_to_red.insert(orig_cid.slot(), red_cid);
            if let Some(rf) = self.row_fates.get_mut(orig_cid.slot()) {
                *rf = postsolve::RowFate::Kept {
                    constraint: red_cid.into(),
                    constant,
                };
            }
        }
        Ok(())
    }

    /// Emits live linear rows, including synchronized Big-M shadows.
    fn emit_linear(&mut self) -> Result<(), record::PresolveError> {
        let ws = self.ws;
        for row in &ws.form.rows {
            if !row.live {
                continue;
            }
            let (terms, constant_shift) =
                fold::remap_and_fold_terms(&row.terms, self.orig_to_red, ws)?;
            let rem_lo = fold::shift_bound(row.lower, constant_shift)?;
            let rem_hi = fold::shift_bound(row.upper, constant_shift)?;
            let empty_infeasible = terms.is_empty()
                && (rem_lo.is_some_and(|l| l > 0) || rem_hi.is_some_and(|u| u < 0));
            if (terms.is_empty() && !empty_infeasible) || (rem_lo.is_none() && rem_hi.is_none()) {
                continue;
            }
            let range = fold::range_from_opt_i128(rem_lo, rem_hi)?;
            let constraint = problem::constraint::Constraint::linear(
                problem::constraint::LinearConstraint::new(terms, range),
                row.origin,
            );
            self.push(constraint, row.orig_id, constant_shift)?;
        }
        Ok(())
    }

    /// Emits surviving native indicators.
    fn emit_indicators(&mut self) -> Result<(), record::PresolveError> {
        let ws = self.ws;
        for ind in &ws.form.indicators {
            if !ind.live {
                continue;
            }
            let red_lit = self
                .orig_to_red
                .get(ind.literal as usize)
                .copied()
                .flatten()
                .ok_or_else(|| inv(&"emit::indicator_unmapped_literal"))?;
            let (terms, constant_shift) =
                fold::remap_and_fold_terms(&ind.terms, self.orig_to_red, ws)?;
            let rem_lo = fold::shift_bound(ind.lower, constant_shift)?;
            let rem_hi = fold::shift_bound(ind.upper, constant_shift)?;
            if rem_lo.is_none() && rem_hi.is_none() && !ind.mode.includes_only_if() {
                continue;
            }
            let range = fold::range_from_opt_i128(rem_lo, rem_hi)?;
            let constraint = problem::constraint::Constraint::indicator(
                problem::constraint::IndicatorConstraint::with_mode(
                    red_lit,
                    ind.active_on,
                    ind.mode,
                    terms,
                    range,
                ),
                ind.origin,
            );
            self.push(constraint, ind.orig_id, constant_shift)?;
        }
        Ok(())
    }

    /// Emits surviving native cardinalities with fixed-one members folded into the right side.
    fn emit_cardinalities(&mut self) -> Result<(), record::PresolveError> {
        let ws = self.ws;
        for card in ws.form.cardinalities.iter().filter(|card| card.live) {
            let Some((red_cols, fixed_ones)) = self.fold_cardinality(card)? else {
                continue;
            };
            let rem_rhs = card
                .rhs
                .checked_sub(fixed_ones)
                .ok_or(record::PresolveError::ArithmeticOverflow)?;
            let constraint = problem::constraint::Constraint::cardinality(
                problem::constraint::CardinalityConstraint::new(red_cols, card.sense, rem_rhs),
                card.origin,
            );
            self.push(constraint, card.orig_id, i128::from(fixed_ones))?;
        }
        Ok(())
    }

    /// Maps the members of `card` to reduced columns and counts its dropped fixed-one members.
    /// Returns `None` when the constraint became redundant.
    fn fold_cardinality(
        &self,
        card: &working::WorkingCardinality,
    ) -> Result<Option<(Vec<problem::column::Id>, u32)>, record::PresolveError> {
        let mut red_cols = Vec::with_capacity(card.columns.len());
        let mut fixed_ones = 0_u32;
        let mut total_fixed_ones = 0_u32;
        let mut total_free = 0_u32;
        for &orig_col in &card.columns {
            let kept = self.orig_to_red.get(orig_col as usize).copied().flatten();
            if let Some(rc) = kept {
                red_cols.push(rc);
            }
            match self.ws.fixed_value(orig_col) {
                Some(1) => {
                    total_fixed_ones = total_fixed_ones
                        .checked_add(1)
                        .ok_or(record::PresolveError::ArithmeticOverflow)?;
                    if kept.is_none() {
                        fixed_ones = fixed_ones
                            .checked_add(1)
                            .ok_or(record::PresolveError::ArithmeticOverflow)?;
                    }
                }
                Some(0) => {}
                Some(_) => {
                    return Err(inv(&"emit::cardinality_non_binary_fixed"));
                }
                None => {
                    if kept.is_none() {
                        return Err(inv(&"emit::cardinality_unmapped_free_col"));
                    }
                    total_free = total_free
                        .checked_add(1)
                        .ok_or(record::PresolveError::ArithmeticOverflow)?;
                }
            }
        }
        let max_sum = total_fixed_ones
            .checked_add(total_free)
            .ok_or(record::PresolveError::ArithmeticOverflow)?;
        if card.is_violated(total_fixed_ones, max_sum) {
            return Err(inv(&"emit::cardinality_infeasible"));
        }
        if red_cols.is_empty()
            || (matches!(card.sense, problem::constraint::CardinalitySense::AtLeast)
                && fixed_ones >= card.rhs)
        {
            return Ok(None);
        }
        Ok(Some((red_cols, fixed_ones)))
    }

    /// Follows `RowMerged` chains (e.g. C -> B -> A) to the surviving root and joins row fates.
    fn join_merged_rows(&mut self) {
        let ws = self.ws;
        let mut row_merged_into: BTreeMap<usize, usize> = BTreeMap::new();
        for rec in &ws.log.records {
            if let record::Record::RowMerged { into, absorbed } = rec {
                row_merged_into.insert(absorbed.slot(), into.slot());
            }
        }
        let max_hops = ws.form.num_orig_constraints;
        for (&absorbed_slot, &direct_into) in &row_merged_into {
            let mut root = direct_into;
            let mut hops = 0_usize;
            let mut acyclic = true;
            while let Some(&next) = row_merged_into.get(&root) {
                hops = hops.saturating_add(1);
                if hops > max_hops {
                    acyclic = false;
                    break;
                }
                root = next;
            }
            if acyclic
                && let (Some(&red_into), Some(rf)) = (
                    self.orig_cid_to_red.get(&root),
                    self.row_fates.get_mut(absorbed_slot),
                )
            {
                *rf = postsolve::RowFate::Joined {
                    into: red_into.into(),
                };
            }
        }
    }
}

/// Remaps every objective onto surviving columns.
fn reduced_objectives(
    ws: &working::Working,
    orig_to_red: &[Option<problem::column::Id>],
) -> Result<Vec<problem::objective::Objective>, record::PresolveError> {
    let mut red_objs = Vec::with_capacity(ws.form.objectives.len());
    for obj in &ws.form.objectives {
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

    Ok(red_objs)
}

/// Remaps objective levels, folding eliminated-column contributions into their offsets.
fn reduced_levels(
    orig: &problem::Problem,
    obj_offsets: &[i128],
    orig_cid_to_red: &BTreeMap<usize, problem::constraint::Id>,
) -> Result<Vec<problem::objective::Level>, record::PresolveError> {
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

    Ok(red_levels)
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem, space};
    use milp_model::kernel::{structure, trail};
    use milp_model::policy;

    use crate::{self as presolve, clique, emit, record, working};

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
            Some(crate::postsolve::Fate::Kept(id)) => *id,
            other => panic!("expected kept x, got {other:?}"),
        };
        let vubs = red.structure.vubs.entries_of(red_x.id());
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
            cover: clique::cover_index::CoverIndex::default(),
            scc_settled: None,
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
            clique_index: structure::CliqueId::new(c_idx),
            support: None,
            validity: root_val,
        });
        let _ = ca.implications.insert(structure::ImplicationEdge {
            trigger: trail::Literal::lower(y0, 1),
            implied: trail::Literal::lower(x, 4),
            support: None,
            validity: root_val,
        });
        ws.log.probe_observations.push(record::ProbeObservation {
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

    #[test]
    fn emit_rejects_referenced_eliminated_col_and_unmapped_indicator_literal() {
        let tag = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));
        let mut b = problem::builder::Builder::new();
        let x = b.add_integer(0, 5).expect("x");
        let y = b.add_binary().expect("y");
        b.add_linear_domain(vec![(x, 1), (y, 1)], domain::Range::AtMost(5), tag(0))
            .expect("r0");
        b.objective(vec![(x, 1), (y, 1)]).expect("obj");
        let prob = b.build().expect("prob");

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        if let Some(flag) = ws.cols.eliminated.get_mut(x.slot()) {
            *flag = true;
        }
        assert!(matches!(
            emit::emit_reduced(&ws, &prob, None, &mut clk),
            Err(record::PresolveError::Invariant(_))
        ));

        let mut b2 = problem::builder::Builder::new();
        let lit = b2.add_binary().expect("lit");
        let z = b2.add_integer(0, 5).expect("z");
        b2.add_indicator(
            lit,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::If,
            vec![(z, 1)],
            problem::scalar::LinearRange::le(3),
            tag(1),
        )
        .expect("ind");
        b2.objective(vec![(lit, 1), (z, 1)]).expect("obj2");
        let prob2 = b2.build().expect("prob2");
        let mut ws2 = working::Working::from_problem(&prob2, None, &mut clk).expect("ws2");
        ws2.xform.push_substitute(working::Formula {
            column: u32::try_from(lit.slot()).expect("lit"),
            denom: 1,
            rhs: 0,
            terms: Vec::new(),
        });
        assert!(matches!(
            emit::emit_reduced(&ws2, &prob2, None, &mut clk),
            Err(record::PresolveError::Invariant(_))
        ));
    }

    #[test]
    fn emit_run_split_uses_orig_bounds_after_post_merge_tightening_and_chains_row_merged() {
        let tag = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_integer(0, 5).expect("x0");
        let x1 = b.add_integer(0, 5).expect("x1");
        let x2 = b.add_integer(0, 5).expect("x2");
        let r0 = b
            .add_linear_domain(
                vec![(x0, 1), (x1, 1), (x2, 1)],
                domain::Range::AtMost(8),
                tag(0),
            )
            .expect("r0");
        let r1 = b
            .add_linear_domain(
                vec![(x0, 1), (x1, 1), (x2, 1)],
                domain::Range::AtMost(10),
                tag(1),
            )
            .expect("r1");
        let r2 = b
            .add_linear_domain(
                vec![(x0, 1), (x1, 1), (x2, 1)],
                domain::Range::AtMost(12),
                tag(2),
            )
            .expect("r2");
        b.objective(vec![(x0, 1), (x1, 1), (x2, 1)]).expect("obj");
        let prob = b.build().expect("prob");

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        // Merge x1 -> x0, then tighten x0 below x1's upper bound before merging x0 -> x2,
        // and tighten x2 post-merge. RunSplit must still emit original non-inverted bounds.
        ws.xform.push_merge(working::ParallelMerge {
            absorbed: u32::try_from(x1.slot()).expect("x1"),
            rep: u32::try_from(x0.slot()).expect("x0"),
            absorbed_lower: 0,
            absorbed_upper: 5,
            rep_lower: 0,
        });
        ws.remove_column_from_rows(u32::try_from(x1.slot()).expect("x1"));
        if let Some(e) = ws.cols.eliminated.get_mut(x1.slot()) {
            *e = true;
        }
        if let Some(bx) = ws.cols.boxes.get_mut(x0.slot()) {
            *bx = domain::Bounds::new(0, 4).expect("tight x0");
        }
        ws.xform.push_merge(working::ParallelMerge {
            absorbed: u32::try_from(x0.slot()).expect("x0"),
            rep: u32::try_from(x2.slot()).expect("x2"),
            absorbed_lower: 0,
            absorbed_upper: 4,
            rep_lower: 0,
        });
        ws.remove_column_from_rows(u32::try_from(x0.slot()).expect("x0"));
        if let Some(e) = ws.cols.eliminated.get_mut(x0.slot()) {
            *e = true;
        }
        if let Some(bx) = ws.cols.boxes.get_mut(x2.slot()) {
            *bx = domain::Bounds::new(0, 3).expect("tight x2");
        }
        // Chained RowMerged: r2 -> r1 -> r0 (only r0 remains live).
        ws.retire_row(r2.slot());
        ws.retire_row(r1.slot());
        ws.log.records.push(record::Record::RowMerged {
            into: r1,
            absorbed: r2,
        });
        ws.log.records.push(record::Record::RowMerged {
            into: r0,
            absorbed: r1,
        });

        let emitted = emit::emit_reduced(&ws, &prob, None, &mut clk).expect("emit");
        assert_eq!(emitted.postsolve.runs().len(), 1);
        let run = emitted.postsolve.runs().first().expect("run");
        assert_eq!((run.orig_rep_lower, run.orig_rep_upper), (0, 5));
        assert_eq!(run.members, vec![(x0.into(), 0, 5), (x1.into(), 0, 5)]);

        let row_fates = emitted.postsolve.row_fates().expect("row_fates");
        let Some(crate::postsolve::RowFate::Kept {
            constraint: red_r0, ..
        }) = row_fates.get(r0.slot()).copied()
        else {
            panic!("expected r0 to be Kept");
        };
        assert_eq!(
            row_fates.get(r1.slot()).copied(),
            Some(crate::postsolve::RowFate::Joined { into: red_r0 })
        );
        assert_eq!(
            row_fates.get(r2.slot()).copied(),
            Some(crate::postsolve::RowFate::Joined { into: red_r0 })
        );
    }

    #[test]
    fn emit_rejects_unfixed_or_unrecorded_eliminated_column() {
        // 1. Unreferenced, un-substituted, un-merged, non-fixed column marked eliminated.
        let mut b = problem::builder::Builder::new();
        let x = b.add_integer(0, 5).expect("x");
        b.objective(vec![(x, 1)]).expect("obj");
        let prob = b.build().expect("prob");

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        if let Some(flag) = ws.cols.eliminated.get_mut(x.slot()) {
            *flag = true;
        }
        let err = emit::emit_reduced(&ws, &prob, None, &mut clk)
            .err()
            .expect("expected invariant error");
        assert!(
            matches!(&err, record::PresolveError::Invariant(inner) if inner.at() == "emit::unfixed_eliminated_col"),
            "unexpected error: {err:?}"
        );

        // 2. Fixed eliminated column missing a recorded fixing justification.
        let mut b2 = problem::builder::Builder::new();
        let y = b2.add_integer(2, 2).expect("y");
        b2.objective(vec![(y, 1)]).expect("obj2");
        let prob2 = b2.build().expect("prob2");
        let mut ws2 = working::Working::from_problem(&prob2, None, &mut clk).expect("ws2");
        if let Some(flag) = ws2.cols.eliminated.get_mut(y.slot()) {
            *flag = true;
        }
        if let Some(fixing) = ws2.xform.col_fixings.get_mut(y.slot()) {
            *fixing = None;
        }
        let err2 = emit::emit_reduced(&ws2, &prob2, None, &mut clk)
            .err()
            .expect("expected invariant error");
        assert!(
            matches!(&err2, record::PresolveError::Invariant(inner) if inner.at() == "emit::missing_eliminated_col_fixing"),
            "unexpected error: {err2:?}"
        );
    }
}
