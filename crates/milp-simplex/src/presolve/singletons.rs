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

    pub(super) fn rest_for(
        &self,
        col: working::ColState,
        a_col: i64,
    ) -> Option<(i128, i128, working::SideFreedom, working::SideFreedom)> {
        let (self_lo_free, self_min, self_hi_free, self_max) = if a_col > 0 {
            let min = if col.steering.lower.is_steering() {
                0
            } else {
                i128::from(a_col).checked_mul(i128::from(col.lower))?
            };
            let max = if col.steering.upper.is_steering() {
                0
            } else {
                i128::from(a_col).checked_mul(i128::from(col.upper))?
            };
            (
                col.steering.lower.is_steering(),
                min,
                col.steering.upper.is_steering(),
                max,
            )
        } else if a_col < 0 {
            let min = if col.steering.upper.is_steering() {
                0
            } else {
                i128::from(a_col).checked_mul(i128::from(col.upper))?
            };
            let max = if col.steering.lower.is_steering() {
                0
            } else {
                i128::from(a_col).checked_mul(i128::from(col.lower))?
            };
            (
                col.steering.upper.is_steering(),
                min,
                col.steering.lower.is_steering(),
                max,
            )
        } else {
            (false, 0, false, 0)
        };

        let rest_lo_free = self.free_lo_count.saturating_sub(u32::from(self_lo_free));
        let rest_hi_free = self.free_hi_count.saturating_sub(u32::from(self_hi_free));
        let rest_min = self.sum_min.checked_sub(self_min)?;
        let rest_max = self.sum_max.checked_sub(self_max)?;
        let rest_lo_freedom = if rest_lo_free == 0 {
            working::SideFreedom::Bounded
        } else {
            working::SideFreedom::Steered
        };
        let rest_hi_freedom = if rest_hi_free == 0 {
            working::SideFreedom::Bounded
        } else {
            working::SideFreedom::Steered
        };
        Some((rest_min, rest_max, rest_lo_freedom, rest_hi_freedom))
    }

    pub(super) fn is_col_implied_free_in_eq(
        &self,
        col: working::ColState,
        a_col: i64,
        rhs: i64,
    ) -> bool {
        if col.steering.lower.is_steering() && col.steering.upper.is_steering() {
            return true;
        }
        let Some((rest_min, rest_max, rest_lo_freedom, rest_hi_freedom)) =
            self.rest_for(col, a_col)
        else {
            return false;
        };
        let rhs_i128 = i128::from(rhs);
        let a_i128 = i128::from(a_col);
        let (implied_lo, implied_hi) = if a_col > 0 {
            (
                rest_hi_freedom.is_bounded()
                    && rhs_i128.checked_sub(rest_max).is_some_and(|lb| {
                        a_i128
                            .checked_mul(i128::from(col.lower))
                            .is_some_and(|bound| lb >= bound)
                    }),
                rest_lo_freedom.is_bounded()
                    && rhs_i128.checked_sub(rest_min).is_some_and(|ub| {
                        a_i128
                            .checked_mul(i128::from(col.upper))
                            .is_some_and(|bound| ub <= bound)
                    }),
            )
        } else {
            (
                rest_lo_freedom.is_bounded()
                    && rhs_i128.checked_sub(rest_min).is_some_and(|rem| {
                        a_i128
                            .checked_mul(i128::from(col.lower))
                            .is_some_and(|bound| rem <= bound)
                    }),
                rest_hi_freedom.is_bounded()
                    && rhs_i128.checked_sub(rest_max).is_some_and(|rem| {
                        a_i128
                            .checked_mul(i128::from(col.upper))
                            .is_some_and(|bound| rem >= bound)
                    }),
            )
        };
        (col.steering.lower.is_steering() || implied_lo)
            && (col.steering.upper.is_steering() || implied_hi)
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
        let coeff_limit = i128::from(term::Coefficient::LIMIT);
        for c_idx in 0..self.cols.len() {
            scanned = scanned.saturating_add(1);
            if self.col_deg.get(c_idx).copied().unwrap_or(0) != 1 {
                continue;
            }
            let Some(col) = self.cols.get(c_idx).copied() else {
                continue;
            };
            if !col.status.is_alive() {
                continue;
            }
            let Ok(c_u32) = u32::try_from(c_idx) else {
                continue;
            };
            let (only_row, row_scan) = self.sole_live_row_for_col(c_idx, c_u32);
            scanned = scanned.saturating_add(row_scan);
            let Some(r_u32) = only_row else {
                continue;
            };
            let (rhs, a_col, implied_free) = {
                let Some(row) = self.rows.get(r_u32 as usize) else {
                    continue;
                };
                let (Some(rhs), Some(rhs_hi)) = (row.lower, row.upper) else {
                    continue;
                };
                if !row.status.is_alive() || rhs != rhs_hi {
                    continue;
                }
                let Some(a_col) = row.coefficient(c_u32) else {
                    continue;
                };
                if a_col == 0 {
                    continue;
                }
                let implied_free = if col.steering.lower.is_steering()
                    && col.steering.upper.is_steering()
                {
                    true
                } else {
                    activities
                        .of(r_u32, row, &self.cols, &mut scanned)
                        .is_some_and(|summary| summary.is_col_implied_free_in_eq(col, a_col, rhs))
                };
                (rhs, a_col, implied_free)
            };
            if !implied_free {
                continue;
            }

            if !self.substitute_col_singleton_across_objectives(
                c_u32,
                r_u32,
                a_col,
                rhs,
                presolve::RowRestSide::Lower,
                coeff_limit,
            )? {
                continue;
            }
            self.stats.columns.free_col_singletons =
                self.stats.columns.free_col_singletons.saturating_add(1);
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
        let coeff_limit = i128::from(term::Coefficient::LIMIT);
        for c_idx in 0..self.cols.len() {
            scanned = scanned.saturating_add(1);
            if self.col_deg.get(c_idx).copied().unwrap_or(0) != 1 {
                continue;
            }
            let Some(col) = self.cols.get(c_idx).copied() else {
                continue;
            };
            if !col.status.is_alive() {
                continue;
            }
            let Ok(c_u32) = u32::try_from(c_idx) else {
                continue;
            };
            let (only_row, row_scan) = self.sole_live_row_for_col(c_idx, c_u32);
            scanned = scanned.saturating_add(row_scan);
            let Some(r_u32) = only_row else {
                continue;
            };
            let (row_lower, row_upper, a_col, rest_min, rest_max, rest_lo_freedom, rest_hi_freedom) = {
                let Some(row) = self.rows.get(r_u32 as usize) else {
                    continue;
                };
                if !row.status.is_alive() || row.lower == row.upper {
                    continue;
                }
                let Some(a_col) = row.coefficient(c_u32) else {
                    continue;
                };
                if a_col == 0 {
                    continue;
                }
                // The column takes the side its cost pushes the row to, at a whole price per unit.
                let (cheap, dear) = if a_col > 0 {
                    (row.lower, row.upper)
                } else {
                    (row.upper, row.lower)
                };
                let sided = (col.cost >= 0 && cheap.is_some()) || (col.cost <= 0 && dear.is_some());
                if !sided || col.cost % i128::from(a_col) != 0 {
                    continue;
                }
                let Some((rest_min, rest_max, rest_lo_freedom, rest_hi_freedom)) = activities
                    .of(r_u32, row, &self.cols, &mut scanned)
                    .and_then(|summary| summary.rest_for(col, a_col))
                else {
                    continue;
                };
                (
                    row.lower,
                    row.upper,
                    a_col,
                    rest_min,
                    rest_max,
                    rest_lo_freedom,
                    rest_hi_freedom,
                )
            };
            let a_i128 = i128::from(a_col);

            let mut applied = false;
            if col.cost >= 0 {
                let (target_rhs, row_side) = if a_col > 0 {
                    (
                        row_lower.filter(|&rhs| {
                            let lo_implied = col.steering.lower.is_steering()
                                || (rest_hi_freedom.is_bounded()
                                    && i128::from(rhs)
                                        .checked_sub(rest_max)
                                        .zip(a_i128.checked_mul(i128::from(col.lower)))
                                        .is_some_and(|(lb, b)| lb >= b));
                            let hi_implied = col.steering.upper.is_steering()
                                || (rest_lo_freedom.is_bounded()
                                    && i128::from(rhs)
                                        .checked_sub(rest_min)
                                        .zip(a_i128.checked_mul(i128::from(col.upper)))
                                        .is_some_and(|(ub, b)| ub <= b));
                            lo_implied && hi_implied
                        }),
                        presolve::RowRestSide::Lower,
                    )
                } else {
                    (
                        row_upper.filter(|&rhs| {
                            let lo_implied = col.steering.lower.is_steering()
                                || (rest_lo_freedom.is_bounded()
                                    && i128::from(rhs)
                                        .checked_sub(rest_min)
                                        .zip(a_i128.checked_mul(i128::from(col.lower)))
                                        .is_some_and(|(rem, b)| rem <= b));
                            let hi_implied = col.steering.upper.is_steering()
                                || (rest_hi_freedom.is_bounded()
                                    && i128::from(rhs)
                                        .checked_sub(rest_max)
                                        .zip(a_i128.checked_mul(i128::from(col.upper)))
                                        .is_some_and(|(rem, b)| rem >= b));
                            lo_implied && hi_implied
                        }),
                        presolve::RowRestSide::Upper,
                    )
                };
                if let Some(rhs) = target_rhs
                    && self.substitute_col_singleton_across_objectives(
                        c_u32,
                        r_u32,
                        a_col,
                        rhs,
                        row_side,
                        coeff_limit,
                    )?
                {
                    self.stats.columns.dual_col_singletons =
                        self.stats.columns.dual_col_singletons.saturating_add(1);
                    applied = true;
                }
            }
            if !applied && col.cost <= 0 {
                let (target_rhs, row_side) = if a_col > 0 {
                    (
                        row_upper.filter(|&rhs| {
                            let hi_implied = col.steering.upper.is_steering()
                                || (rest_lo_freedom.is_bounded()
                                    && i128::from(rhs)
                                        .checked_sub(rest_min)
                                        .zip(a_i128.checked_mul(i128::from(col.upper)))
                                        .is_some_and(|(ub, b)| ub <= b));
                            let lo_implied = col.steering.lower.is_steering()
                                || (rest_hi_freedom.is_bounded()
                                    && i128::from(rhs)
                                        .checked_sub(rest_max)
                                        .zip(a_i128.checked_mul(i128::from(col.lower)))
                                        .is_some_and(|(lb, b)| lb >= b));
                            hi_implied && lo_implied
                        }),
                        presolve::RowRestSide::Upper,
                    )
                } else {
                    (
                        row_lower.filter(|&rhs| {
                            let hi_implied = col.steering.upper.is_steering()
                                || (rest_hi_freedom.is_bounded()
                                    && i128::from(rhs)
                                        .checked_sub(rest_max)
                                        .zip(a_i128.checked_mul(i128::from(col.upper)))
                                        .is_some_and(|(rem, b)| rem >= b));
                            let lo_implied = col.steering.lower.is_steering()
                                || (rest_lo_freedom.is_bounded()
                                    && i128::from(rhs)
                                        .checked_sub(rest_min)
                                        .zip(a_i128.checked_mul(i128::from(col.lower)))
                                        .is_some_and(|(rem, b)| rem <= b));
                            hi_implied && lo_implied
                        }),
                        presolve::RowRestSide::Lower,
                    )
                };
                if let Some(rhs) = target_rhs
                    && self.substitute_col_singleton_across_objectives(
                        c_u32,
                        r_u32,
                        a_col,
                        rhs,
                        row_side,
                        coeff_limit,
                    )?
                {
                    self.stats.columns.dual_col_singletons =
                        self.stats.columns.dual_col_singletons.saturating_add(1);
                }
            }
        }
        Ok(scanned)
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
        c_u32: u32,
        r_u32: u32,
        a_col: i64,
        rhs: i64,
        row_side: presolve::RowRestSide,
        coeff_limit: i128,
    ) -> Result<bool, session::InvariantError> {
        let Some(row) = self.rows.get(r_u32 as usize).cloned() else {
            return Ok(false);
        };
        let a_i128 = i128::from(a_col);
        let num_objs = self.num_objectives();
        let mut obj_scales = Vec::with_capacity(num_objs);
        let mut obj_new_offsets = Vec::with_capacity(num_objs);
        for obj_idx in 0..num_objs {
            let col_cost = self.col_cost(obj_idx, c_u32 as usize)?;
            if col_cost % a_i128 != 0 {
                return Ok(false);
            }
            let scale = col_cost / a_i128;
            let cur_offset = self.obj_offset_at(obj_idx)?;
            let Some(new_offset) = scale
                .checked_mul(i128::from(rhs))
                .and_then(|term| cur_offset.checked_add(term))
            else {
                return Ok(false);
            };
            obj_scales.push(scale);
            obj_new_offsets.push(new_offset);
        }

        let mut cost_updates: Vec<(usize, usize, i128)> = Vec::new();
        let mut terms = Vec::with_capacity(row.entries.len().saturating_sub(1));
        for &(k, a_k) in &row.entries {
            if k == c_u32 {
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
            for (obj_idx, &scale) in obj_scales.iter().enumerate() {
                let k_cost = self.col_cost(obj_idx, k as usize)?;
                let Some(new_c) = scale
                    .checked_mul(i128::from(a_k))
                    .and_then(|sub| k_cost.checked_sub(sub))
                else {
                    return Ok(false);
                };
                if new_c.abs() > coeff_limit {
                    return Ok(false);
                }
                if new_c != k_cost {
                    cost_updates.push((obj_idx, k as usize, new_c));
                }
            }
            terms.push((column::Id::new(k), coeff_k));
        }

        for (obj_idx, k_idx, new_c) in cost_updates {
            self.set_col_cost(obj_idx, k_idx, new_c);
        }
        self.zero_col_all_costs(c_u32 as usize);
        self.eliminate_row(r_u32 as usize);
        if let Some(slot) = self.cols.get_mut(c_u32 as usize) {
            slot.status = working::EntityStatus::Eliminated;
        }
        if let Some(deg) = self.col_deg.get_mut(c_u32 as usize) {
            *deg = 0;
        }
        if let Some(&first_off) = obj_new_offsets.first() {
            self.obj_offset = first_off;
        }
        for (extra_idx, dst) in self.extra_offsets.iter_mut().enumerate() {
            if let Some(&off) = obj_new_offsets.get(extra_idx + 1) {
                *dst = off;
            }
        }
        self.steps.push(build_substitution_reduction(
            c_u32, r_u32, row_side, a_col, rhs, terms,
        ));
        Ok(true)
    }
}

pub(super) fn build_substitution_reduction(
    col_u32: u32,
    row_u32: u32,
    row_side: presolve::RowRestSide,
    coeff: i64,
    rhs: i64,
    terms: Vec<(column::Id, term::Coefficient)>,
) -> presolve::Reduction {
    let col = column::Id::new(col_u32);
    let row = row::Id::new(row_u32);
    match coeff {
        1 => presolve::Reduction::SubstitutedCol {
            col,
            row,
            row_side,
            coeff: presolve::UnitSign::Plus,
            rhs,
            terms,
        },
        -1 => presolve::Reduction::SubstitutedCol {
            col,
            row,
            row_side,
            coeff: presolve::UnitSign::Minus,
            rhs,
            terms,
        },
        other => presolve::Reduction::SubstitutedScaledCol {
            col,
            row,
            row_side,
            coeff: other,
            rhs,
            terms,
        },
    }
}
