use std::collections::BTreeMap;

use milp_core::domain;
use milp_core::model::{column, objective, problem};

use crate::working::{row, substitute};

/// Protection status of an objective row during substitution rewrites.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ObjectiveGuard {
    Mutable,
    Pinned,
}

/// Whether a column has zero cost (`Unset`), has an objective coefficient (`Named`/`Set`), or was
/// touched during objective substitution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Cost {
    Unset,
    Named,
    Fixed(i64),
}

impl Cost {
    pub(crate) fn is_zero(self) -> bool {
        matches!(self, Self::Unset | Self::Fixed(0))
    }

    pub(crate) fn is_nonpositive(self) -> bool {
        match self {
            Self::Unset => true,
            Self::Fixed(c) => c <= 0,
            Self::Named => false,
        }
    }

    pub(crate) fn is_nonnegative(self) -> bool {
        match self {
            Self::Unset => true,
            Self::Fixed(c) => c >= 0,
            Self::Named => false,
        }
    }
}

/// Prepared update to a working objective and its attached levels.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ObjectivePatch {
    pub(crate) next_terms: BTreeMap<u32, i64>,
    pub(crate) level_deltas: Vec<(usize, i128)>,
    pub(crate) constant_shift: i128,
    pub(crate) touched: Vec<u32>,
}

/// Working copy of one objective function with accumulated constant shift from substitutions/fixes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Objective {
    terms: BTreeMap<u32, i64>,
    guard: ObjectiveGuard,
    constant_shift: i128,
}

impl Objective {
    pub(crate) fn from_model(listed: &objective::Objective, guard: ObjectiveGuard) -> Self {
        let mut terms = BTreeMap::new();
        for &(col, coeff) in listed.terms() {
            if coeff != 0 {
                let entry = terms.entry(col.get()).or_insert(0_i64);
                *entry = entry.saturating_add(coeff);
            }
        }
        terms.retain(|_, coeff| *coeff != 0);

        Self {
            terms,
            guard,
            constant_shift: 0,
        }
    }

    pub(crate) fn terms(&self) -> impl Iterator<Item = (u32, i64)> + '_ {
        self.terms.iter().map(|(&col, &coeff)| (col, coeff))
    }

    pub(crate) fn len(&self) -> usize {
        self.terms.len()
    }

    pub(crate) fn contains(&self, col_slot: u32) -> bool {
        self.terms.contains_key(&col_slot)
    }

    pub(crate) fn coeff(&self, col_slot: u32) -> i64 {
        self.terms.get(&col_slot).copied().unwrap_or(0)
    }

    pub(crate) const fn guard(&self) -> ObjectiveGuard {
        self.guard
    }

    pub(crate) const fn constant_shift(&self) -> i128 {
        self.constant_shift
    }

    pub(crate) fn remove_col(&mut self, col_slot: u32) -> i64 {
        self.terms.remove(&col_slot).unwrap_or(0)
    }

    pub(crate) fn prepare_patch(
        &self,
        boxes: &[domain::Bounds],
        opens: &[row::Open],
        formula: &substitute::Formula,
        level_indices: &[usize],
        existing_offsets: &[i128],
    ) -> Option<ObjectivePatch> {
        let target_coeff = *self.terms.get(&formula.column)?;
        let c_target = i128::from(target_coeff);
        let shift = c_target.checked_mul(formula.rhs)?;
        let mut accum: BTreeMap<u32, i128> = self
            .terms
            .iter()
            .filter(|&(slot, _)| *slot != formula.column)
            .map(|(&slot, &coeff)| (slot, i128::from(coeff)))
            .collect();
        for &(slot, a_j) in &formula.terms {
            if a_j == 0 {
                continue;
            }
            let added = c_target.checked_mul(i128::from(a_j))?;
            let entry = accum.entry(slot).or_insert(0_i128);
            *entry = entry.checked_add(added)?;
        }
        let coeff_limit = domain::Coefficient::LIMIT.unsigned_abs();
        let mut next_terms = BTreeMap::new();
        let mut extra_fixed = 0_i128;
        let mut touched = Vec::with_capacity(formula.terms.len());
        for (slot, val) in accum {
            if val == 0 {
                continue;
            }
            let col_idx = usize::try_from(slot).ok()?;
            let bounds = *boxes.get(col_idx)?;
            let open = *opens.get(col_idx)?;
            if open.both_bounded() && bounds.is_fixed() {
                extra_fixed =
                    extra_fixed.checked_add(val.checked_mul(i128::from(bounds.lower()))?)?;
                continue;
            }
            let coeff = i64::try_from(val).ok()?;
            if coeff.unsigned_abs() > coeff_limit {
                return None;
            }
            next_terms.insert(slot, coeff);
            touched.push(slot);
        }
        let total_shift = shift.checked_add(extra_fixed)?;
        let mut level_deltas = Vec::with_capacity(level_indices.len());
        for &lvl_idx in level_indices {
            let cur_offset = *existing_offsets.get(lvl_idx)?;
            let _checked = cur_offset.checked_add(total_shift)?;
            level_deltas.push((lvl_idx, total_shift));
        }

        Some(ObjectivePatch {
            next_terms,
            level_deltas,
            constant_shift: total_shift,
            touched,
        })
    }

    pub(crate) fn apply_patch(&mut self, patch: ObjectivePatch) -> Vec<u32> {
        self.terms = patch.next_terms;
        self.constant_shift = self.constant_shift.saturating_add(patch.constant_shift);

        patch.touched
    }
}

/// Determines per-objective mutation guards and objective-to-level offset mappings.
pub(crate) fn objective_metadata(
    problem: &problem::MipProblem,
) -> (Vec<ObjectiveGuard>, Vec<Vec<usize>>, Vec<i128>) {
    let num_objs = problem.objectives().objectives().len();
    let mut guards = vec![ObjectiveGuard::Mutable; num_objs];
    let mut by_obj = vec![Vec::new(); num_objs];
    let mut offsets = Vec::new();
    for (lvl_slot, (_, listed)) in problem.objectives().levels().enumerate() {
        let obj_slot = listed.objective().slot();
        if let Some(bucket) = by_obj.get_mut(obj_slot) {
            bucket.push(lvl_slot);
        }
        offsets.push(listed.offset());
        if (listed.row().is_some() || listed.grid().is_some())
            && let Some(g) = guards.get_mut(obj_slot)
        {
            *g = ObjectiveGuard::Pinned;
        }
    }

    (guards, by_obj, offsets)
}

/// Recomputes `Cost` flags per column across all working objectives.
pub(crate) fn column_costs(num_cols: usize, objectives: &[Objective]) -> Vec<Cost> {
    let mut costs = vec![Cost::Unset; num_cols];
    for obj in objectives {
        for (slot, coeff) in obj.terms() {
            let Ok(idx) = usize::try_from(slot) else {
                continue;
            };
            let Some(entry) = costs.get_mut(idx) else {
                continue;
            };
            *entry = match *entry {
                Cost::Unset => {
                    if objectives.len() == 1 {
                        Cost::Fixed(coeff)
                    } else {
                        Cost::Named
                    }
                }
                Cost::Fixed(_) | Cost::Named => Cost::Named,
            };
        }
    }

    costs
}

/// Checks whether eliminating column `col` is disallowed because it appears in a pinned objective.
pub(crate) fn touches_pinned(objectives: &[Objective], col: column::Id) -> bool {
    objectives
        .iter()
        .any(|obj| obj.guard() == ObjectiveGuard::Pinned && obj.contains(col.get()))
}
