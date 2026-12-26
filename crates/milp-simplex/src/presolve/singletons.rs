//! Free and inequality column singleton presolve reductions.
//!
//! # References
//!
//! - Erling D. Andersen, Knud D. Andersen (1995). Presolving in linear programming. Mathematical Programming 71(2):221-245.
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, Dieter Weninger (2020). Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

use std::collections::BTreeMap;

use crate::model::{column, row, term};
use crate::presolve::{self, working};
use crate::session;

/// Precomputed total activity bounds and side-freedom counts for a single linear row.
pub(super) struct RowActivitySummary {
    sum_min: i128,
    sum_max: i128,
    free_lo_count: u32,
    free_hi_count: u32,
}

impl RowActivitySummary {
    pub(super) fn of(
        entries: &[(u32, i64)],
        cols: &[working::ColState],
    ) -> Option<RowActivitySummary> {
        let mut sum_min = 0_i128;
        let mut sum_max = 0_i128;
        let mut free_lo_count = 0_u32;
        let mut free_hi_count = 0_u32;
        for &(k, a_k) in entries {
            let k_col = cols.get(k as usize)?;
            if !k_col.status.is_alive() || a_k == 0 {
                continue;
            }
            if a_k > 0 {
                if k_col.steering.lower.is_steering() {
                    free_lo_count = free_lo_count.saturating_add(1);
                } else {
                    let term = i128::from(a_k).checked_mul(i128::from(k_col.lower))?;
                    sum_min = sum_min.checked_add(term)?;
                }
                if k_col.steering.upper.is_steering() {
                    free_hi_count = free_hi_count.saturating_add(1);
                } else {
                    let term = i128::from(a_k).checked_mul(i128::from(k_col.upper))?;
                    sum_max = sum_max.checked_add(term)?;
                }
            } else {
                if k_col.steering.upper.is_steering() {
                    free_lo_count = free_lo_count.saturating_add(1);
                } else {
                    let term = i128::from(a_k).checked_mul(i128::from(k_col.upper))?;
                    sum_min = sum_min.checked_add(term)?;
                }
                if k_col.steering.lower.is_steering() {
                    free_hi_count = free_hi_count.saturating_add(1);
                } else {
                    let term = i128::from(a_k).checked_mul(i128::from(k_col.lower))?;
                    sum_max = sum_max.checked_add(term)?;
                }
            }
        }
        Some(RowActivitySummary {
            sum_min,
            sum_max,
            free_lo_count,
            free_hi_count,
        })
    }

    /// The activity of the row's other columns, `None` where it leaves `i128`.
    fn rest_for(&self, col: working::ColState, a_col: i64) -> Option<RowRest> {
        let (low_role, low, high_role, high) = if a_col > 0 {
            (col.steering.lower, col.lower, col.steering.upper, col.upper)
        } else {
            (col.steering.upper, col.upper, col.steering.lower, col.lower)
        };
        let own = |role: column::SideRole, end: i64| {
            if role.is_steering() {
                Some(0)
            } else {
                i128::from(a_col).checked_mul(i128::from(end))
            }
        };
        let (own_min, own_max) = (own(low_role, low)?, own(high_role, high)?);
        let holds_free = |role: column::SideRole| u32::from(a_col != 0 && role.is_steering());
        let freedom = |free: u32| match free {
            0 => working::SideFreedom::Bounded,
            _ => working::SideFreedom::Steered,
        };
        Some(RowRest {
            min: self.sum_min.checked_sub(own_min)?,
            max: self.sum_max.checked_sub(own_max)?,
            lower: freedom(self.free_lo_count.saturating_sub(holds_free(low_role))),
            upper: freedom(self.free_hi_count.saturating_sub(holds_free(high_role))),
        })
    }

    pub(super) fn is_col_implied_free_in_eq(
        &self,
        col: working::ColState,
        a_col: i64,
        rhs: i64,
    ) -> bool {
        (col.steering.lower.is_steering() && col.steering.upper.is_steering())
            || self
                .rest_for(col, a_col)
                .is_some_and(|rest| rest.implies_free(col, a_col, rhs))
    }
}

/// The range a row's other columns span beside one of its columns.
#[derive(Clone, Copy)]
struct RowRest {
    min: i128,
    max: i128,
    lower: working::SideFreedom,
    upper: working::SideFreedom,
}

impl RowRest {
    /// Whether `a_col · x + rest = rhs` alone keeps `col` within its bounds.
    fn implies_free(&self, col: working::ColState, a_col: i64, rhs: i64) -> bool {
        let scaled = |bound: i64| i128::from(a_col).checked_mul(i128::from(bound));
        // What the column's term is left with where the rest is highest, and where it is lowest.
        let at_least = |bound: i64| {
            self.upper.is_bounded()
                && i128::from(rhs)
                    .checked_sub(self.max)
                    .zip(scaled(bound))
                    .is_some_and(|(term, bound)| term >= bound)
        };
        let at_most = |bound: i64| {
            self.lower.is_bounded()
                && i128::from(rhs)
                    .checked_sub(self.min)
                    .zip(scaled(bound))
                    .is_some_and(|(term, bound)| term <= bound)
        };
        let (lower_implied, upper_implied) = if a_col > 0 {
            (at_least(col.lower), at_most(col.upper))
        } else {
            (at_most(col.lower), at_least(col.upper))
        };
        (col.steering.lower.is_steering() || lower_implied)
            && (col.steering.upper.is_steering() || upper_implied)
    }
}

/// The activity of each row a singleton column asked for, read once: a singleton pass moves no
/// bound, and the row it substitutes a column out of dies.
#[derive(Default)]
struct RowActivities(BTreeMap<u32, Option<RowActivitySummary>>);

impl RowActivities {
    fn of(
        &mut self,
        slot: u32,
        row: &working::RowState,
        cols: &[working::ColState],
        scanned: &mut u64,
    ) -> Option<&RowActivitySummary> {
        self.0
            .entry(slot)
            .or_insert_with(|| {
                let read = u64::try_from(row.entries.len()).unwrap_or(u64::MAX);
                *scanned = scanned.saturating_add(read);
                RowActivitySummary::of(&row.entries, cols)
            })
            .as_ref()
    }
}

impl working::Working {
    pub(super) fn eliminate_free_col_singletons(&mut self) -> Result<u64, session::InvariantError> {
        let mut scanned = 0_u64;
        let mut activities = RowActivities::default();
        for c_idx in 0..self.cols.len() {
            let Some((c_u32, col, r_u32, a_col)) = self.live_singleton(c_idx, &mut scanned) else {
                continue;
            };
            let Some(row) = self.rows.get(r_u32 as usize) else {
                continue;
            };
            let (Some(rhs), Some(rhs_hi)) = (row.lower, row.upper) else {
                continue;
            };
            if rhs != rhs_hi {
                continue;
            }
            let implied_free = (col.steering.lower.is_steering()
                && col.steering.upper.is_steering())
                || activities
                    .of(r_u32, row, &self.cols, &mut scanned)
                    .is_some_and(|summary| summary.is_col_implied_free_in_eq(col, a_col, rhs));
            let substitution = Substitution {
                col: c_u32,
                row: r_u32,
                row_side: presolve::RowRestSide::Lower,
                coeff: a_col,
                rhs,
            };
            if implied_free && self.substitute_col_singleton_across_objectives(substitution)? {
                self.stats.columns.free_col_singletons =
                    self.stats.columns.free_col_singletons.saturating_add(1);
            }
        }
        Ok(scanned)
    }

    pub(super) fn eliminate_inequality_col_singletons(
        &mut self,
    ) -> Result<u64, session::InvariantError> {
        if !self.is_single_objective() {
            return Ok(0);
        }
        let mut scanned = 0_u64;
        let mut activities = RowActivities::default();
        for c_idx in 0..self.cols.len() {
            let Some((c_u32, col, r_u32, a_col)) = self.live_singleton(c_idx, &mut scanned) else {
                continue;
            };
            let Some(row) = self.rows.get(r_u32 as usize) else {
                continue;
            };
            if row.lower == row.upper {
                continue;
            }
            // The column takes the side its cost pushes the row to, at a whole price per unit.
            let lower = (row.lower, presolve::RowRestSide::Lower);
            let upper = (row.upper, presolve::RowRestSide::Upper);
            let (cheap, dear) = if a_col > 0 {
                (lower, upper)
            } else {
                (upper, lower)
            };
            let sided = (col.cost >= 0 && cheap.0.is_some()) || (col.cost <= 0 && dear.0.is_some());
            if !sided || col.cost % i128::from(a_col) != 0 {
                continue;
            }
            let Some(rest) = activities
                .of(r_u32, row, &self.cols, &mut scanned)
                .and_then(|summary| summary.rest_for(col, a_col))
            else {
                continue;
            };
            for (pushed, (side, row_side)) in [(col.cost >= 0, cheap), (col.cost <= 0, dear)] {
                let Some(rhs) = side.filter(|&rhs| pushed && rest.implies_free(col, a_col, rhs))
                else {
                    continue;
                };
                let substitution = Substitution {
                    col: c_u32,
                    row: r_u32,
                    row_side,
                    coeff: a_col,
                    rhs,
                };
                if self.substitute_col_singleton_across_objectives(substitution)? {
                    self.stats.columns.dual_col_singletons =
                        self.stats.columns.dual_col_singletons.saturating_add(1);
                    break;
                }
            }
        }
        Ok(scanned)
    }

    /// Column `c_idx` with its state, only live row and coefficient there, where it has just one.
    fn live_singleton(
        &self,
        c_idx: usize,
        scanned: &mut u64,
    ) -> Option<(u32, working::ColState, u32, i64)> {
        *scanned = scanned.saturating_add(1);
        if self.col_deg.get(c_idx).copied().unwrap_or(0) != 1 {
            return None;
        }
        let col = self.cols.get(c_idx).copied()?;
        if !col.status.is_alive() {
            return None;
        }
        let c_u32 = u32::try_from(c_idx).ok()?;
        let (only_row, row_scan) = self.sole_live_row_for_col(c_idx, c_u32);
        *scanned = scanned.saturating_add(row_scan);
        let r_u32 = only_row?;
        let a_col = self.rows.get(r_u32 as usize)?.coefficient(c_u32)?;
        Some((c_u32, col, r_u32, a_col))
    }

    fn sole_live_row_for_col(&self, c_idx: usize, c_u32: u32) -> (Option<u32>, u64) {
        let Some(row_list) = self.col_rows.get(c_idx) else {
            return (None, 0);
        };
        let mut only_row = None;
        let mut scanned = 0_u64;
        for &r_u32 in row_list {
            scanned = scanned.saturating_add(1);
            let is_live_member = self.rows.get(r_u32 as usize).is_some_and(|row| {
                row.status.is_alive() && row.coefficient(c_u32).is_some_and(|coeff| coeff != 0)
            });
            if is_live_member {
                if only_row.is_some() {
                    return (None, scanned);
                }
                only_row = Some(r_u32);
            }
        }
        (only_row, scanned)
    }

    fn substitute_col_singleton_across_objectives(
        &mut self,
        substitution: Substitution,
    ) -> Result<bool, session::InvariantError> {
        let Some(row) = self.rows.get(substitution.row as usize) else {
            return Ok(false);
        };
        let mut terms = Vec::with_capacity(row.entries.len().saturating_sub(1));
        for &(k, a_k) in &row.entries {
            if k == substitution.col {
                continue;
            }
            let Some(k_col) = self.cols.get(k as usize) else {
                return Ok(false);
            };
            if !k_col.status.is_alive() {
                continue;
            }
            let Ok(coeff_k) = term::Coefficient::try_from(a_k) else {
                return Ok(false);
            };
            terms.push((k, coeff_k));
        }
        let Some(shift) = self.shift_objectives(substitution, &terms, &mut 0)? else {
            return Ok(false);
        };
        self.apply_substitution(substitution, shift, &terms);
        Ok(true)
    }

    /// What `substitution` over the row's other `terms` makes of every objective, `None` where a
    /// cost does not divide or leaves its range. `scanned` gains each cost read.
    pub(super) fn shift_objectives(
        &self,
        substitution: Substitution,
        terms: &[(u32, term::Coefficient)],
        scanned: &mut u64,
    ) -> Result<Option<ObjectiveShift>, session::InvariantError> {
        let coeff = i128::from(substitution.coeff);
        let num_objs = self.num_objectives();
        let mut scales = Vec::with_capacity(num_objs);
        let mut offsets = Vec::with_capacity(num_objs);
        for obj_idx in 0..num_objs {
            *scanned = scanned.saturating_add(1);
            let col_cost = self.col_cost(obj_idx, substitution.col as usize)?;
            if col_cost % coeff != 0 {
                return Ok(None);
            }
            let scale = col_cost / coeff;
            let cur_offset = self.obj_offset_at(obj_idx)?;
            let Some(new_offset) = scale
                .checked_mul(i128::from(substitution.rhs))
                .and_then(|term| cur_offset.checked_add(term))
            else {
                return Ok(None);
            };
            scales.push(scale);
            offsets.push(new_offset);
        }

        let mut costs = Vec::new();
        for &(k, coeff_k) in terms {
            for (obj_idx, &scale) in scales.iter().enumerate() {
                *scanned = scanned.saturating_add(1);
                let k_cost = self.col_cost(obj_idx, k as usize)?;
                let new_cost = scale
                    .checked_mul(i128::from(coeff_k.get()))
                    .and_then(|sub| k_cost.checked_sub(sub))
                    .filter(|cost| cost.abs() <= i128::from(term::Coefficient::LIMIT));
                let Some(new_cost) = new_cost else {
                    return Ok(None);
                };
                if new_cost != k_cost {
                    costs.push((obj_idx, k as usize, new_cost));
                }
            }
        }
        Ok(Some(ObjectiveShift { offsets, costs }))
    }

    /// Takes the column and its row out of the model, with the step that restores them.
    pub(super) fn apply_substitution(
        &mut self,
        substitution: Substitution,
        shift: ObjectiveShift,
        terms: &[(u32, term::Coefficient)],
    ) {
        let col = substitution.col as usize;
        for (obj_idx, k_idx, new_cost) in shift.costs {
            self.set_col_cost(obj_idx, k_idx, new_cost);
        }
        self.zero_col_all_costs(col);
        self.eliminate_row(substitution.row as usize);
        if let Some(slot) = self.cols.get_mut(col) {
            slot.status = working::EntityStatus::Eliminated;
        }
        if let Some(deg) = self.col_deg.get_mut(col) {
            *deg = 0;
        }
        let mut offsets = shift.offsets.into_iter();
        if let Some(offset) = offsets.next() {
            self.obj_offset = offset;
        }
        for (dst, offset) in self.extra_offsets.iter_mut().zip(offsets) {
            *dst = offset;
        }
        self.steps.push(substitution.reduction(terms));
    }
}

/// A column solved from one side of a row, `coeff · x_col = rhs − Σ terms`.
#[derive(Clone, Copy)]
pub(super) struct Substitution {
    pub(super) col: u32,
    pub(super) row: u32,
    pub(super) row_side: presolve::RowRestSide,
    pub(super) coeff: i64,
    pub(super) rhs: i64,
}

/// The offset of every objective and the changed costs by objective and column.
pub(super) struct ObjectiveShift {
    offsets: Vec<i128>,
    costs: Vec<(usize, usize, i128)>,
}

impl ObjectiveShift {
    /// The new cost of `col`, `None` where it stays as it is.
    pub(super) fn cost_of(&self, obj_idx: usize, col: usize) -> Option<i128> {
        self.costs
            .iter()
            .find(|&&(objective, idx, _)| objective == obj_idx && idx == col)
            .map(|&(_, _, cost)| cost)
    }
}

impl Substitution {
    fn reduction(self, terms: &[(u32, term::Coefficient)]) -> presolve::Reduction {
        let col = column::Id::new(self.col);
        let row = row::Id::new(self.row);
        let (row_side, rhs) = (self.row_side, self.rhs);
        let terms = terms
            .iter()
            .map(|&(k, coeff)| (column::Id::new(k), coeff))
            .collect();
        let unit = match self.coeff {
            1 => presolve::UnitSign::Plus,
            -1 => presolve::UnitSign::Minus,
            coeff => {
                return presolve::Reduction::SubstitutedScaledCol {
                    col,
                    row,
                    row_side,
                    coeff,
                    rhs,
                    terms,
                };
            }
        };
        presolve::Reduction::SubstitutedCol {
            col,
            row,
            row_side,
            coeff: unit,
            rhs,
            terms,
        }
    }
}
