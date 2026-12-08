//! Working objective coefficients, level offsets, and substitution cost patches.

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

/// Cost status cached per column across working objectives (`Unset` when zero in every
/// objective, `Fixed(c)` when single-objective cost `c`, or `Named` in multi-objective models).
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

/// Working copy of one objective function.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Objective {
    terms: BTreeMap<u32, i64>,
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

        Self { terms, guard }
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
        let mut touched = Vec::with_capacity(formula.terms.len().saturating_add(1));
        touched.push(formula.column);
        for (slot, val) in accum {
            if val == 0 {
                if self.terms.contains_key(&slot) {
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
                if self.terms.contains_key(&slot) {
                    touched.push(slot);
                }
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
        assert_eq!(work.columns.costs.first(), Some(&objective::Cost::Fixed(5)));
        assert_eq!(work.columns.costs.get(1), Some(&objective::Cost::Fixed(3)));
        assert_eq!(work.columns.costs.get(2), Some(&objective::Cost::Fixed(5)));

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
        assert_eq!(work.columns.costs.first(), Some(&objective::Cost::Unset));
        assert!(work.columns.costs.first().is_some_and(|c| c.is_zero()));
        assert_eq!(work.columns.costs.get(1), Some(&objective::Cost::Fixed(3)));
        assert_eq!(work.columns.costs.get(2), Some(&objective::Cost::Unset));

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
        assert_eq!(work.columns.costs.first(), Some(&objective::Cost::Unset));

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
