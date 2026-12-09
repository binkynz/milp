//! Working objective coefficients, level offsets, and substitution cost patches.

use std::collections::BTreeMap;

use milp_core::domain;
use milp_core::model::{column, level, objective, problem};

use crate::working::{row, substitute};

/// Protection status of an objective row during substitution rewrites.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ObjectiveGuard {
    Mutable,
    Pinned,
}

/// Priority-ordered level metadata referencing one working objective.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LevelOrder {
    pub(crate) obj_slot: usize,
    pub(crate) rule: level::Rule,
    pub(crate) position: level::Position,
}

/// Extracted objective guards, objective-to-level indices, initial offsets, and priority order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ObjectiveMetadata {
    pub(crate) guards: Vec<ObjectiveGuard>,
    pub(crate) objective_levels: Vec<Vec<usize>>,
    pub(crate) level_offsets: Vec<i128>,
    pub(crate) level_order: Vec<LevelOrder>,
}

/// Exact cost profile cached per column across all working objectives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LexCostProfile {
    ZeroAll,
    Single { obj_idx: usize, coeff: i64 },
    ParetoNonNegative,
    ParetoNonPositive,
    Mixed,
}

impl LexCostProfile {
    pub(crate) const fn is_zero(self) -> bool {
        matches!(self, Self::ZeroAll)
    }

    pub(crate) const fn is_nonpositive(self) -> bool {
        match self {
            Self::ZeroAll | Self::ParetoNonPositive => true,
            Self::Single { coeff, .. } => coeff <= 0,
            Self::ParetoNonNegative | Self::Mixed => false,
        }
    }

    pub(crate) const fn is_nonnegative(self) -> bool {
        match self {
            Self::ZeroAll | Self::ParetoNonNegative => true,
            Self::Single { coeff, .. } => coeff >= 0,
            Self::ParetoNonPositive | Self::Mixed => false,
        }
    }

    pub(crate) const fn single_coeff(self) -> Option<(usize, i64)> {
        match self {
            Self::Single { obj_idx, coeff } => Some((obj_idx, coeff)),
            Self::ZeroAll | Self::ParetoNonNegative | Self::ParetoNonPositive | Self::Mixed => None,
        }
    }

    pub(crate) fn merge_term(self, obj_idx: usize, coeff: i64) -> Self {
        if coeff == 0 {
            return self;
        }
        match self {
            Self::ZeroAll => Self::Single { obj_idx, coeff },
            Self::Single {
                obj_idx: prev_idx,
                coeff: prev_coeff,
            } => {
                if prev_idx == obj_idx {
                    Self::Single { obj_idx, coeff }
                } else if prev_coeff > 0 && coeff > 0 {
                    Self::ParetoNonNegative
                } else if prev_coeff < 0 && coeff < 0 {
                    Self::ParetoNonPositive
                } else {
                    Self::Mixed
                }
            }
            Self::ParetoNonNegative => {
                if coeff > 0 {
                    Self::ParetoNonNegative
                } else {
                    Self::Mixed
                }
            }
            Self::ParetoNonPositive => {
                if coeff < 0 {
                    Self::ParetoNonPositive
                } else {
                    Self::Mixed
                }
            }
            Self::Mixed => Self::Mixed,
        }
    }
}

/// Prepared update to a working objective and its attached levels.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ObjectivePatch {
    pub(crate) updates: Vec<(u32, Option<i64>)>,
    pub(crate) next_fixed_cursor: usize,
    pub(crate) level_deltas: Vec<(usize, i128)>,
    pub(crate) constant_shift: i128,
    pub(crate) touched: Vec<u32>,
    pub(crate) work_count: u64,
}

/// Working copy of one objective function.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Objective {
    terms: BTreeMap<u32, i64>,
    fixed_cursor: usize,
    guard: ObjectiveGuard,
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
            fixed_cursor: 0,
            guard,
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

    pub(crate) fn remove_col(&mut self, col_slot: u32) -> i64 {
        self.terms.remove(&col_slot).unwrap_or(0)
    }

    pub(crate) fn prepare_patch(
        &self,
        boxes: &[domain::Bounds],
        opens: &[row::Open],
        formula: &substitute::Formula,
        newly_fixed: &[u32],
        level_indices: &[usize],
        existing_offsets: &[i128],
    ) -> Option<ObjectivePatch> {
        if formula.denom <= 0 {
            return None;
        }
        let denom = i128::from(formula.denom);
        let target_coeff = *self.terms.get(&formula.column)?;
        let target_i128 = i128::from(target_coeff);
        if target_i128 % denom != 0 {
            return None;
        }
        let c_target = target_i128 / denom;
        let shift = c_target.checked_mul(formula.rhs)?;
        // Accumulate updates strictly over touched keys (`O(|formula.terms| + |newly_fixed|)`)
        // rather than cloning and rebuilding the full objective `BTreeMap`.
        let mut delta_accum: BTreeMap<u32, i128> = BTreeMap::new();
        for &(slot, a_j) in &formula.terms {
            if a_j == 0 || slot == formula.column {
                continue;
            }
            let added = c_target.checked_mul(i128::from(a_j))?;
            let entry = delta_accum
                .entry(slot)
                .or_insert_with(|| i128::from(self.terms.get(&slot).copied().unwrap_or(0)));
            *entry = entry.checked_add(added)?;
        }
        let next_fixed_cursor = self.fixed_cursor.max(newly_fixed.len());
        if let Some(pending) = newly_fixed.get(self.fixed_cursor..) {
            for &slot in pending {
                if slot == formula.column || delta_accum.contains_key(&slot) {
                    continue;
                }
                if let Some(&coeff) = self.terms.get(&slot) {
                    delta_accum.insert(slot, i128::from(coeff));
                }
            }
        }
        let coeff_limit = domain::Coefficient::LIMIT.unsigned_abs();
        let mut updates = Vec::with_capacity(delta_accum.len().saturating_add(1));
        updates.push((formula.column, None));
        let mut extra_fixed = 0_i128;
        let mut touched = Vec::with_capacity(delta_accum.len().saturating_add(1));
        touched.push(formula.column);
        let mut inserted_nonzero = 0_u64;
        for (slot, val) in delta_accum {
            let was_present = self.terms.contains_key(&slot);
            if val == 0 {
                if was_present {
                    updates.push((slot, None));
                    touched.push(slot);
                }
                continue;
            }
            let col_idx = usize::try_from(slot).ok()?;
            let bounds = *boxes.get(col_idx)?;
            let open = *opens.get(col_idx)?;
            if open.both_bounded() && bounds.is_fixed() {
                extra_fixed =
                    extra_fixed.checked_add(val.checked_mul(i128::from(bounds.lower()))?)?;
                if was_present {
                    updates.push((slot, None));
                    touched.push(slot);
                }
                continue;
            }
            let coeff = i64::try_from(val).ok()?;
            if coeff.unsigned_abs() > coeff_limit {
                return None;
            }
            if !was_present {
                inserted_nonzero = inserted_nonzero.saturating_add(1);
            }
            updates.push((slot, Some(coeff)));
            touched.push(slot);
        }
        let work_count = u64::try_from(self.terms.len())
            .unwrap_or(u64::MAX)
            .saturating_add(inserted_nonzero);
        let total_shift = shift.checked_add(extra_fixed)?;
        let mut level_deltas = Vec::with_capacity(level_indices.len());
        for &lvl_idx in level_indices {
            let cur_offset = *existing_offsets.get(lvl_idx)?;
            let _checked = cur_offset.checked_add(total_shift)?;
            level_deltas.push((lvl_idx, total_shift));
        }

        Some(ObjectivePatch {
            updates,
            next_fixed_cursor,
            level_deltas,
            constant_shift: total_shift,
            touched,
            work_count,
        })
    }

    pub(crate) fn apply_patch(&mut self, patch: ObjectivePatch) -> Vec<u32> {
        for (slot, coeff_opt) in patch.updates {
            match coeff_opt {
                Some(coeff) => {
                    self.terms.insert(slot, coeff);
                }
                None => {
                    self.terms.remove(&slot);
                }
            }
        }
        self.fixed_cursor = patch.next_fixed_cursor;

        patch.touched
    }
}

/// Determines per-objective mutation guards, objective-to-level offset mappings, and priority order.
pub(crate) fn objective_metadata(problem: &problem::MipProblem) -> ObjectiveMetadata {
    let num_objs = problem.objectives().objectives().len();
    let mut guards = vec![ObjectiveGuard::Mutable; num_objs];
    let mut by_obj = vec![Vec::new(); num_objs];
    let mut offsets = Vec::new();
    let mut level_order = Vec::new();
    for (lvl_slot, (_, listed)) in problem.objectives().levels().enumerate() {
        let obj_slot = listed.objective().slot();
        if let Some(bucket) = by_obj.get_mut(obj_slot) {
            bucket.push(lvl_slot);
        }
        offsets.push(listed.offset());
        level_order.push(LevelOrder {
            obj_slot,
            rule: listed.rule(),
            position: listed.position(),
        });
        if (listed.row().is_some() || listed.grid().is_some())
            && let Some(g) = guards.get_mut(obj_slot)
        {
            *g = ObjectiveGuard::Pinned;
        }
    }

    ObjectiveMetadata {
        guards,
        objective_levels: by_obj,
        level_offsets: offsets,
        level_order,
    }
}

/// Computes the exact [`LexCostProfile`] of one column across all working objectives.
pub(crate) fn column_profile(col_slot: u32, objectives: &[Objective]) -> LexCostProfile {
    let mut profile = LexCostProfile::ZeroAll;
    for (obj_idx, obj) in objectives.iter().enumerate() {
        let coeff = obj.coeff(col_slot);
        profile = profile.merge_term(obj_idx, coeff);
    }

    profile
}

/// Recomputes [`LexCostProfile`] flags per column across all working objectives.
pub(crate) fn column_costs(num_cols: usize, objectives: &[Objective]) -> Vec<LexCostProfile> {
    let mut costs = vec![LexCostProfile::ZeroAll; num_cols];
    for (obj_idx, obj) in objectives.iter().enumerate() {
        for (slot, coeff) in obj.terms() {
            let Ok(idx) = usize::try_from(slot) else {
                continue;
            };
            let Some(entry) = costs.get_mut(idx) else {
                continue;
            };
            *entry = entry.merge_term(obj_idx, coeff);
        }
    }

    costs
}

/// Returns `true` when `level_order` covers every working objective in `objectives`.
pub(crate) fn covers_all_objectives(objectives: &[Objective], level_order: &[LevelOrder]) -> bool {
    if objectives.is_empty() || level_order.is_empty() {
        return false;
    }
    let mut covered = vec![false; objectives.len()];
    for lvl in level_order {
        if let Some(slot) = covered.get_mut(lvl.obj_slot) {
            *slot = true;
        }
    }

    covered.into_iter().all(|flag| flag)
}

/// Returns `true` when multi-objective comparison must respect an earlier non-exact hold tolerance.
pub(crate) fn has_tolerance_before_last(
    objectives: &[Objective],
    level_order: &[LevelOrder],
) -> bool {
    if objectives.len() <= 1 {
        return false;
    }
    !covers_all_objectives(objectives, level_order)
        || level_order
            .iter()
            .any(|lvl| lvl.position == level::Position::Earlier && lvl.rule != level::Rule::Exact)
}

/// Returns `true` when `better_col`'s objective vector is at least as good as `worse_col`'s across
/// all working objectives under exact lexicographic priority and tolerance-safe componentwise rules.
pub(crate) fn dominates_cost_vector(
    objectives: &[Objective],
    level_order: &[LevelOrder],
    better_col: u32,
    worse_col: u32,
) -> bool {
    if objectives.len() <= 1 {
        return objectives
            .first()
            .is_none_or(|obj| obj.coeff(better_col) <= obj.coeff(worse_col));
    }
    if !covers_all_objectives(objectives, level_order) {
        return objectives
            .iter()
            .all(|obj| obj.coeff(better_col) <= obj.coeff(worse_col));
    }
    let mut saw_tolerance = false;
    for lvl in level_order {
        let Some(obj) = objectives.get(lvl.obj_slot) else {
            return false;
        };
        let c_better = obj.coeff(better_col);
        let c_worse = obj.coeff(worse_col);
        if c_better > c_worse {
            return false;
        }
        if c_better < c_worse
            && !saw_tolerance
            && (lvl.rule == level::Rule::Exact || lvl.position == level::Position::Last)
        {
            return true;
        }
        if lvl.position == level::Position::Earlier && lvl.rule != level::Rule::Exact {
            saw_tolerance = true;
        }
    }

    true
}

/// Checks whether eliminating column `col` is disallowed because it appears in a pinned objective.
pub(crate) fn touches_pinned(objectives: &[Objective], col: column::Id) -> bool {
    objectives
        .iter()
        .any(|obj| obj.guard() == ObjectiveGuard::Pinned && obj.contains(col.get()))
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_core::domain;
    use milp_core::model::{builder, column, row};
    use milp_core::space::acceptor;

    use crate::pass::dominated;
    use crate::primal;
    use crate::record;
    use crate::scheduler;
    use crate::settings;
    use crate::working;
    use crate::working::{objective, substitute};

    #[test]
    fn substitution_cancelling_objective_term_updates_cost_and_blocks_false_dominance() {
        let mut pb = builder::Builder::new();
        let x0 = pb
            .column_domain(
                domain::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let x1 = pb
            .sided(
                column::Column::sided(
                    column::Side::Finite(0),
                    column::Side::Free,
                    column::Integrality::Continuous,
                )
                .unwrap(),
            )
            .unwrap();
        let x2 = pb
            .column_domain(
                domain::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let tag = row::Tag::new(0);
        let eq_row = pb
            .row_domain(
                vec![(x0, 1), (x2, 1)],
                domain::Range::Equal(1),
                row::Origin::Model(tag),
            )
            .unwrap();
        pb.row_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtLeast(1),
            row::Origin::Model(tag),
        )
        .unwrap();
        pb.objective(vec![(x0, 5), (x1, 3), (x2, 5)]).unwrap();
        let mip = pb.build();

        let mut work = working::Working::from_problem(&mip, &primal::NoHold::new());
        assert_eq!(
            work.columns.costs.first(),
            Some(&objective::LexCostProfile::Single {
                obj_idx: 0,
                coeff: 5
            })
        );
        assert_eq!(
            work.columns.costs.get(1),
            Some(&objective::LexCostProfile::Single {
                obj_idx: 0,
                coeff: 3
            })
        );
        assert_eq!(
            work.columns.costs.get(2),
            Some(&objective::LexCostProfile::Single {
                obj_idx: 0,
                coeff: 5
            })
        );

        let formula = substitute::Formula {
            column: x2.get(),
            denom: 1,
            rhs: 1,
            terms: vec![(x0.get(), -1)],
        };
        assert!(work.commit_substitution(
            x2,
            Some(eq_row),
            formula,
            record::Record::Substituted {
                column: x2,
                row: eq_row,
            },
            16,
            12,
        ));
        assert_eq!(
            work.matrix.objectives.first().map(|o| o.coeff(x0.get())),
            Some(0)
        );
        assert_eq!(
            work.columns.costs.first(),
            Some(&objective::LexCostProfile::ZeroAll)
        );
        assert!(work.columns.costs.first().is_some_and(|c| c.is_zero()));
        assert_eq!(
            work.columns.costs.get(1),
            Some(&objective::LexCostProfile::Single {
                obj_idx: 0,
                coeff: 3
            })
        );
        assert_eq!(
            work.columns.costs.get(2),
            Some(&objective::LexCostProfile::ZeroAll)
        );

        let mut work_clock =
            clock::WorkClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
        let mut sched = scheduler::PresolveScheduler::new(&mut work_clock, None);
        assert!(
            dominated::run(
                &mut work,
                settings::ColumnStageMode::On(settings::ColumnReach::DEFAULT),
                acceptor::Acceptance::Every,
                &mut sched,
                None,
            )
            .is_ok()
        );
        assert_eq!(
            work.columns.boxes.get(x0.slot()).copied(),
            Some(domain::Bounds::new(0, 1).unwrap())
        );
    }

    #[test]
    fn scaled_substitution_updates_cost_on_zero_cancel_and_rejects_indivisible_cost() {
        let mut pb = builder::Builder::new();
        let x0 = pb
            .column_domain(
                domain::Bounds::new(0, 4).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let c = pb
            .column_domain(
                domain::Bounds::new(0, 10).unwrap(),
                column::Integrality::Continuous,
            )
            .unwrap();
        let tag = row::Tag::new(1);
        let eq_row = pb
            .row_domain(
                vec![(c, 2), (x0, 1)],
                domain::Range::Equal(4),
                row::Origin::Model(tag),
            )
            .unwrap();
        pb.objective(vec![(c, 2), (x0, 1)]).unwrap();
        let mip = pb.build();

        let mut work = working::Working::from_problem(&mip, &primal::NoHold::new());
        let formula = substitute::Formula {
            column: c.get(),
            denom: 2,
            rhs: 4,
            terms: vec![(x0.get(), -1)],
        };
        assert!(work.commit_substitution(
            c,
            Some(eq_row),
            formula.clone(),
            record::Record::ScaledSubstituted {
                column: c,
                row: eq_row,
                denom: 2,
            },
            8,
            8,
        ));
        assert_eq!(
            work.matrix.objectives.first().map(|o| o.coeff(x0.get())),
            Some(0)
        );
        assert_eq!(
            work.columns.costs.first(),
            Some(&objective::LexCostProfile::ZeroAll)
        );

        let mut pb_indiv = builder::Builder::new();
        let xi = pb_indiv
            .column_domain(
                domain::Bounds::new(0, 4).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let ci = pb_indiv
            .column_domain(
                domain::Bounds::new(0, 10).unwrap(),
                column::Integrality::Continuous,
            )
            .unwrap();
        let eq_indiv = pb_indiv
            .row_domain(
                vec![(ci, 2), (xi, 1)],
                domain::Range::Equal(4),
                row::Origin::Model(tag),
            )
            .unwrap();
        pb_indiv.objective(vec![(ci, 3), (xi, 1)]).unwrap();
        let mip_indiv = pb_indiv.build();
        let mut work_indiv = working::Working::from_problem(&mip_indiv, &primal::NoHold::new());
        assert!(!work_indiv.commit_substitution(
            ci,
            Some(eq_indiv),
            formula,
            record::Record::ScaledSubstituted {
                column: ci,
                row: eq_indiv,
                denom: 2,
            },
            8,
            8,
        ));
    }
}
