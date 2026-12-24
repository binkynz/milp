//! Mutable presolve workspace, state records, and reduced model emission.
//!
//! # References
//!
//! - Erling D. Andersen, Knud D. Andersen (1995). Presolving in linear programming. Mathematical Programming 71(2):221-245.
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, Dieter Weninger (2020). Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

use std::cmp::Ordering;

use milp_core::clock;
use milp_exact::{value, wide};

use crate::model::column;
use crate::{presolve, session};

mod model;

/// Outcome of computing or checking an optional bound endpoint in exact integer arithmetic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BoundUpdate<T> {
    /// Endpoint is unbounded (`None`).
    Unbounded,
    /// Endpoint is a valid finite value.
    Finite(T),
    /// Endpoint failed exactness, divisibility, or domain-range checks.
    Rejected,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum EntityStatus {
    Alive,
    Eliminated,
}

impl EntityStatus {
    #[inline]
    pub(super) const fn is_alive(self) -> bool {
        matches!(self, EntityStatus::Alive)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum SideFreedom {
    Bounded,
    Steered,
}

impl SideFreedom {
    #[inline]
    pub(super) const fn join(self, role: column::SideRole) -> Self {
        if role.is_steering() {
            SideFreedom::Steered
        } else {
            self
        }
    }

    #[inline]
    pub(super) const fn is_bounded(self) -> bool {
        matches!(self, SideFreedom::Bounded)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum StrictBounds {
    Valid,
    Infeasible,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum WorkingStatus {
    Ready,
    Infeasible,
    Cancelled,
}

#[derive(Clone, Copy)]
pub(super) struct ColState {
    pub(super) lower: i64,
    pub(super) upper: i64,
    pub(super) steering: column::Steering,
    pub(super) cost: i128,
    pub(super) status: EntityStatus,
}

#[derive(Clone)]
pub(super) struct RowState {
    pub(super) lower: Option<i64>,
    pub(super) upper: Option<i64>,
    pub(super) status: EntityStatus,
    /// In ascending column order, one entry per column.
    pub(super) entries: Vec<(u32, i64)>,
}

impl RowState {
    /// The row's coefficient on `col`, `None` where it has no entry.
    #[inline]
    pub(super) fn coefficient(&self, col: u32) -> Option<i64> {
        let at = self.entries.binary_search_by_key(&col, |&(c, _)| c).ok()?;
        self.entries.get(at).map(|&(_, coeff)| coeff)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum PendingFixes {
    Needed,
    Clear,
}

pub(super) struct Working {
    pub(super) cols: Vec<ColState>,
    pub(super) rows: Vec<RowState>,
    pub(super) col_rows: Vec<Vec<u32>>,
    pub(super) col_deg: Vec<u32>,
    pub(super) steps: Vec<presolve::Reduction>,
    pub(super) obj_offset: i128,
    pub(super) obj_gcd: i128,
    pub(super) extra_costs: Vec<Vec<i128>>,
    pub(super) extra_offsets: Vec<i128>,
    pub(super) extra_gcds: Vec<i128>,
    pub(super) stats: presolve::Stats,
    pub(super) pending_fixes: PendingFixes,
}

impl Working {
    #[inline]
    pub(super) fn num_objectives(&self) -> usize {
        self.extra_costs.len().saturating_add(1)
    }

    #[inline]
    pub(super) fn is_single_objective(&self) -> bool {
        self.extra_costs.is_empty()
    }

    #[inline]
    pub(super) fn col_cost(
        &self,
        obj_idx: usize,
        col_idx: usize,
    ) -> Result<i128, session::InvariantError> {
        let missing = session::InvariantError {
            at: &"working::col_cost",
        };
        if obj_idx == 0 {
            self.cols.get(col_idx).map(|c| c.cost).ok_or(missing)
        } else {
            self.extra_costs
                .get(obj_idx - 1)
                .and_then(|row| row.get(col_idx))
                .copied()
                .ok_or(missing)
        }
    }

    #[inline]
    pub(super) fn obj_offset_at(&self, obj_idx: usize) -> Result<i128, session::InvariantError> {
        if obj_idx == 0 {
            return Ok(self.obj_offset);
        }
        self.extra_offsets
            .get(obj_idx - 1)
            .copied()
            .ok_or(session::InvariantError {
                at: &"working::obj_offset_at",
            })
    }

    #[inline]
    pub(super) fn set_col_cost(&mut self, obj_idx: usize, col_idx: usize, value: i128) {
        if obj_idx == 0 {
            if let Some(col) = self.cols.get_mut(col_idx) {
                col.cost = value;
            }
        } else if let Some(dst) = self
            .extra_costs
            .get_mut(obj_idx - 1)
            .and_then(|row| row.get_mut(col_idx))
        {
            *dst = value;
        }
    }

    #[inline]
    pub(super) fn zero_col_all_costs(&mut self, col_idx: usize) {
        if let Some(col) = self.cols.get_mut(col_idx) {
            col.cost = 0;
        }
        for row in &mut self.extra_costs {
            if let Some(dst) = row.get_mut(col_idx) {
                *dst = 0;
            }
        }
    }

    /// The column's cost in the first objective that has one, zero where none does.
    pub(super) fn first_nonzero_cost(
        &self,
        col_idx: usize,
    ) -> Result<i128, session::InvariantError> {
        let missing = session::InvariantError {
            at: &"working::first_nonzero_cost",
        };
        let mut cost = self.cols.get(col_idx).ok_or(missing)?.cost;
        for row in &self.extra_costs {
            if cost != 0 {
                break;
            }
            cost = *row.get(col_idx).ok_or(missing)?;
        }
        Ok(cost)
    }

    pub(super) fn eliminate_row(&mut self, r_idx: usize) {
        let Some(row) = self.rows.get_mut(r_idx) else {
            return;
        };
        if !row.status.is_alive() {
            return;
        }
        row.status = EntityStatus::Eliminated;
        for &(c_u32, a) in &row.entries {
            if a != 0
                && self
                    .cols
                    .get(c_u32 as usize)
                    .is_some_and(|c| c.status.is_alive())
                && let Some(deg) = self.col_deg.get_mut(c_u32 as usize)
            {
                *deg = deg.saturating_sub(1);
            }
        }
    }

    fn row_elimination_count(stats: &presolve::Stats) -> u64 {
        u64::from(stats.rows.empty_rows)
            .saturating_add(u64::from(stats.rows.singleton_rows))
            .saturating_add(u64::from(stats.rows.redundant_rows))
            .saturating_add(u64::from(stats.rows.forcing_rows))
            .saturating_add(u64::from(stats.rows.parallel_rows))
            .saturating_add(u64::from(stats.columns.free_col_singletons))
            .saturating_add(u64::from(stats.columns.dual_col_singletons))
            .saturating_add(u64::from(stats.columns.doubletons))
            .saturating_add(u64::from(stats.columns.aggregations))
    }

    pub(super) fn run(
        &mut self,
        config: presolve::PresolveConfig,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<WorkingStatus, session::InvariantError> {
        let gcd_scan = self.reduce_row_gcds();
        if gcd_scan > 0 {
            clock.record(clock::CounterFamily::Scan, gcd_scan);
        }
        if clock::CancelToken::any_cancelled(cancel) {
            return Ok(WorkingStatus::Cancelled);
        }
        if clock.is_frame_expired() {
            return Ok(WorkingStatus::Ready);
        }

        let mut last_row_elims = 0_u64;
        for round in 0..config.max_rounds {
            if clock.is_frame_expired() {
                break;
            }
            let before = self.stats;
            if self.pending_fixes == PendingFixes::Needed {
                self.pending_fixes = PendingFixes::Clear;
                let (fix_status, fix_scan) = self.fix_initially_fixed_vars()?;
                if fix_scan > 0 {
                    clock.record(clock::CounterFamily::Scan, fix_scan);
                }
                if fix_status == WorkingStatus::Infeasible {
                    return Ok(WorkingStatus::Infeasible);
                }
                if clock::CancelToken::any_cancelled(cancel) {
                    return Ok(WorkingStatus::Cancelled);
                }
                if clock.is_frame_expired() {
                    break;
                }
            }

            let (row_status, row_scan) = self.process_rows()?;
            if row_scan > 0 {
                clock.record(clock::CounterFamily::Scan, row_scan);
            }
            if row_status == WorkingStatus::Infeasible {
                return Ok(WorkingStatus::Infeasible);
            }
            if clock::CancelToken::any_cancelled(cancel) {
                return Ok(WorkingStatus::Cancelled);
            }
            if clock.is_frame_expired() {
                break;
            }

            let free_scan = self.eliminate_free_col_singletons()?;
            if free_scan > 0 {
                clock.record(clock::CounterFamily::Scan, free_scan);
            }
            if clock::CancelToken::any_cancelled(cancel) {
                return Ok(WorkingStatus::Cancelled);
            }
            if clock.is_frame_expired() {
                break;
            }

            if self.is_single_objective() {
                let ineq_scan = self.eliminate_inequality_col_singletons()?;
                if ineq_scan > 0 {
                    clock.record(clock::CounterFamily::Scan, ineq_scan);
                }
                if clock::CancelToken::any_cancelled(cancel) {
                    return Ok(WorkingStatus::Cancelled);
                }
                if clock.is_frame_expired() {
                    break;
                }
            }

            let prop_status =
                self.propagate_activity_bounds(config.activity_passes, cancel, clock)?;
            if prop_status == WorkingStatus::Infeasible {
                return Ok(WorkingStatus::Infeasible);
            }
            if prop_status == WorkingStatus::Cancelled || clock::CancelToken::any_cancelled(cancel)
            {
                return Ok(WorkingStatus::Cancelled);
            }
            if clock.is_frame_expired() {
                break;
            }

            let par_row_status = self.reduce_parallel_rows(cancel, clock);
            if par_row_status == WorkingStatus::Infeasible {
                return Ok(WorkingStatus::Infeasible);
            }
            if par_row_status == WorkingStatus::Cancelled
                || clock::CancelToken::any_cancelled(cancel)
            {
                return Ok(WorkingStatus::Cancelled);
            }
            if clock.is_frame_expired() {
                break;
            }

            let curr_row_elims = Working::row_elimination_count(&self.stats);
            if round == 0 || curr_row_elims > last_row_elims {
                let empty_scan = self.eliminate_empty_cols()?;
                if empty_scan > 0 {
                    clock.record(clock::CounterFamily::Scan, empty_scan);
                }
                if self.is_single_objective() && !clock.is_frame_expired() {
                    let dual_scan = self.dual_fix_cols()?;
                    if dual_scan > 0 {
                        clock.record(clock::CounterFamily::Scan, dual_scan);
                    }
                    if !clock.is_frame_expired() {
                        let par_scan = self.reduce_parallel_cols()?;
                        if par_scan > 0 {
                            clock.record(clock::CounterFamily::Scan, par_scan);
                        }
                    }
                }
                last_row_elims = Working::row_elimination_count(&self.stats);
            }
            if clock::CancelToken::any_cancelled(cancel) {
                return Ok(WorkingStatus::Cancelled);
            }
            if clock.is_frame_expired() {
                break;
            }

            let aggr_status = self.aggregate_equalities(config, cancel, clock)?;
            if aggr_status == WorkingStatus::Infeasible {
                return Ok(WorkingStatus::Infeasible);
            }
            if aggr_status == WorkingStatus::Cancelled || clock::CancelToken::any_cancelled(cancel)
            {
                return Ok(WorkingStatus::Cancelled);
            }

            if self.stats == before || clock.is_frame_expired() {
                break;
            }
        }

        if !clock.is_frame_expired() {
            let obj_scan = self.reduce_objective_gcd()?;
            if obj_scan > 0 {
                clock.record(clock::CounterFamily::Scan, obj_scan);
            }
        }
        Ok(WorkingStatus::Ready)
    }

    pub(super) fn row_activity(&self, entries: &[(u32, i64)]) -> Option<Activity> {
        let mut min = 0_i128;
        let mut max = 0_i128;
        let mut lower_freedom = SideFreedom::Bounded;
        let mut upper_freedom = SideFreedom::Bounded;
        for &(c_u32, a) in entries {
            let col = self.cols.get(c_u32 as usize)?;
            if a > 0 {
                lower_freedom = lower_freedom.join(col.steering.lower);
                upper_freedom = upper_freedom.join(col.steering.upper);
                min = min.checked_add(i128::from(a).checked_mul(i128::from(col.lower))?)?;
                max = max.checked_add(i128::from(a).checked_mul(i128::from(col.upper))?)?;
            } else if a < 0 {
                lower_freedom = lower_freedom.join(col.steering.upper);
                upper_freedom = upper_freedom.join(col.steering.lower);
                min = min.checked_add(i128::from(a).checked_mul(i128::from(col.upper))?)?;
                max = max.checked_add(i128::from(a).checked_mul(i128::from(col.lower))?)?;
            }
        }
        Some(Activity {
            min,
            max,
            lower_freedom,
            upper_freedom,
        })
    }

    pub(super) fn row_activity_with(
        &self,
        entries: &[(u32, i64)],
        override_col: (u32, ColState),
    ) -> Option<Activity> {
        let mut min = 0_i128;
        let mut max = 0_i128;
        let mut lower_freedom = SideFreedom::Bounded;
        let mut upper_freedom = SideFreedom::Bounded;
        for &(c_u32, a) in entries {
            let col = if c_u32 == override_col.0 {
                &override_col.1
            } else {
                self.cols.get(c_u32 as usize)?
            };
            if a > 0 {
                lower_freedom = lower_freedom.join(col.steering.lower);
                upper_freedom = upper_freedom.join(col.steering.upper);
                min = min.checked_add(i128::from(a).checked_mul(i128::from(col.lower))?)?;
                max = max.checked_add(i128::from(a).checked_mul(i128::from(col.upper))?)?;
            } else if a < 0 {
                lower_freedom = lower_freedom.join(col.steering.upper);
                upper_freedom = upper_freedom.join(col.steering.lower);
                min = min.checked_add(i128::from(a).checked_mul(i128::from(col.upper))?)?;
                max = max.checked_add(i128::from(a).checked_mul(i128::from(col.lower))?)?;
            }
        }
        Some(Activity {
            min,
            max,
            lower_freedom,
            upper_freedom,
        })
    }
}

#[derive(Clone, Copy)]
pub(super) struct Activity {
    pub(super) min: i128,
    pub(super) max: i128,
    pub(super) lower_freedom: SideFreedom,
    pub(super) upper_freedom: SideFreedom,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SingletonOutcome {
    Eliminated,
    Kept,
    Infeasible,
}

pub(super) fn div_exact_u64(val: value::Value, divisor: u64) -> Option<value::Value> {
    let abs_num = wide::Wide::from_limbs(val.magnitude());
    let num = match val.sign() {
        Ordering::Less => abs_num.checked_neg()?,
        Ordering::Equal => return Some(value::Value::ZERO),
        Ordering::Greater => abs_num,
    };
    let den = wide::Wide::from_limbs(val.denominator()).checked_mul_i128(i128::from(divisor))?;
    value::Value::fraction(num, u32::from(val.exponent()), den)
}
