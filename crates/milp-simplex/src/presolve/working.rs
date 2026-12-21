//! Mutable presolve workspace, state records, and reduced model emission.
//!
//! # References
//!
//! - Erling D. Andersen, Knud D. Andersen (1995). Presolving in linear programming. Mathematical Programming 71(2):221-245.
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, Dieter Weninger (2020). Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

use std::cmp::Ordering;

use milp_core::clock;
use milp_core::index::Key as _;
use milp_exact::{value, wide};

use crate::model::{self, builder, column, objective, row, term};
use crate::{presolve, slot};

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
pub(super) enum CancelState {
    Running,
    Cancelled,
}

#[inline]
pub(super) fn cancel_state(cancel: Option<&clock::CancelToken>) -> CancelState {
    if clock::CancelToken::any_cancelled(cancel) {
        CancelState::Cancelled
    } else {
        CancelState::Running
    }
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
    pub(super) entries: Vec<(u32, i64)>,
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
    pub(super) fn from_model(model: &model::Model) -> Working {
        let num_cols = model.columns() as usize;
        let num_rows = model.rows() as usize;
        let num_objs = usize::try_from(model.objectives()).unwrap_or(1).max(1);
        let mut cols = Vec::with_capacity(num_cols);
        for slot in 0..model.columns() {
            let var = slot::Var::from_slot(slot);
            let (lower, upper) = model
                .boxes()
                .get(var)
                .map_or((0, 0), |b| (b.lower(), b.upper()));
            let steering = model
                .column_steering()
                .get(var)
                .copied()
                .unwrap_or(column::Steering::NONE);
            cols.push(ColState {
                lower,
                upper,
                steering,
                cost: 0,
                status: EntityStatus::Alive,
            });
        }
        if let Some(obj) = model.objective(objective::Id::new(0)) {
            for &(var, cost) in obj {
                if let Some(col) = cols.get_mut(var.slot()) {
                    col.cost = i128::from(cost);
                }
            }
        }
        let mut extra_costs = vec![vec![0_i128; num_cols]; num_objs.saturating_sub(1)];
        for (extra_idx, row_costs) in extra_costs.iter_mut().enumerate() {
            let obj_slot = u32::try_from(extra_idx + 1).unwrap_or(u32::MAX);
            if let Some(obj) = model.objective(objective::Id::new(obj_slot)) {
                for &(var, cost) in obj {
                    if let Some(dst) = row_costs.get_mut(var.slot()) {
                        *dst = i128::from(cost);
                    }
                }
            }
        }
        let extra_len = num_objs.saturating_sub(1);

        let mut rows = Vec::with_capacity(num_rows);
        let mut col_rows = vec![Vec::new(); num_cols];
        let mut col_deg = vec![0_u32; num_cols];
        for r_slot in 0..model.rows() {
            let row_id = slot::Row::from_slot(r_slot);
            let clipped = model.ranges().get(row_id).copied();
            let (lower, upper) = match clipped {
                Some(c) => {
                    let st = c.steering();
                    let wr = c.written();
                    let lo = if st.lower.is_steering() {
                        wr.lower
                    } else {
                        Some(c.lower())
                    };
                    let hi = if st.upper.is_steering() {
                        wr.upper
                    } else {
                        Some(c.upper())
                    };
                    (lo, hi)
                }
                None => (Some(0), Some(0)),
            };
            let mut entries = Vec::new();
            if let Some(line) = model.by_row().line(r_slot) {
                for (var, coeff) in line {
                    let c_slot = u32::try_from(var.slot()).unwrap_or(u32::MAX);
                    entries.push((c_slot, coeff));
                }
            }
            if !entries.is_sorted_by(|a, b| a.0 < b.0) {
                entries.sort_unstable_by_key(|&(c, _)| c);
            }
            for &(c_slot, coeff) in &entries {
                if coeff != 0 {
                    if let Some(list) = col_rows.get_mut(c_slot as usize) {
                        list.push(r_slot);
                    }
                    if let Some(deg) = col_deg.get_mut(c_slot as usize) {
                        *deg = deg.saturating_add(1);
                    }
                }
            }
            rows.push(RowState {
                lower,
                upper,
                status: EntityStatus::Alive,
                entries,
            });
        }

        Working {
            cols,
            rows,
            col_rows,
            col_deg,
            steps: Vec::new(),
            obj_offset: 0,
            obj_gcd: 1,
            extra_costs,
            extra_offsets: vec![0_i128; extra_len],
            extra_gcds: vec![1_i128; extra_len],
            stats: presolve::Stats::default(),
            pending_fixes: PendingFixes::Needed,
        }
    }

    #[inline]
    pub(super) fn num_objectives(&self) -> usize {
        self.extra_costs.len().saturating_add(1)
    }

    #[inline]
    pub(super) fn is_single_objective(&self) -> bool {
        self.extra_costs.is_empty()
    }

    #[inline]
    pub(super) fn col_cost(&self, obj_idx: usize, col_idx: usize) -> i128 {
        if obj_idx == 0 {
            self.cols.get(col_idx).map_or(0, |c| c.cost)
        } else {
            self.extra_costs
                .get(obj_idx - 1)
                .and_then(|row| row.get(col_idx))
                .copied()
                .unwrap_or(0)
        }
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

    #[inline]
    pub(super) fn first_nonzero_cost(&self, col_idx: usize) -> i128 {
        let primary = self.col_cost(0, col_idx);
        if primary != 0 {
            return primary;
        }
        for row in &self.extra_costs {
            let val = row.get(col_idx).copied().unwrap_or(0);
            if val != 0 {
                return val;
            }
        }
        0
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
    ) -> WorkingStatus {
        let gcd_scan = self.reduce_row_gcds();
        if gcd_scan > 0 {
            clock.record(clock::CounterFamily::Scan, gcd_scan);
        }
        if cancel_state(cancel) == CancelState::Cancelled {
            return WorkingStatus::Cancelled;
        }
        if clock.is_frame_expired() {
            return WorkingStatus::Ready;
        }

        let mut last_row_elims = 0_u64;
        for round in 0..config.max_rounds {
            if clock.is_frame_expired() {
                break;
            }
            let before = self.stats;
            if self.pending_fixes == PendingFixes::Needed {
                self.pending_fixes = PendingFixes::Clear;
                let (fix_status, fix_scan) = self.fix_initially_fixed_vars();
                if fix_scan > 0 {
                    clock.record(clock::CounterFamily::Scan, fix_scan);
                }
                if fix_status == WorkingStatus::Infeasible {
                    return WorkingStatus::Infeasible;
                }
                if cancel_state(cancel) == CancelState::Cancelled {
                    return WorkingStatus::Cancelled;
                }
                if clock.is_frame_expired() {
                    break;
                }
            }

            let (row_status, row_scan) = self.process_rows();
            if row_scan > 0 {
                clock.record(clock::CounterFamily::Scan, row_scan);
            }
            if row_status == WorkingStatus::Infeasible {
                return WorkingStatus::Infeasible;
            }
            if cancel_state(cancel) == CancelState::Cancelled {
                return WorkingStatus::Cancelled;
            }
            if clock.is_frame_expired() {
                break;
            }

            let free_scan = self.eliminate_free_col_singletons();
            if free_scan > 0 {
                clock.record(clock::CounterFamily::Scan, free_scan);
            }
            if cancel_state(cancel) == CancelState::Cancelled {
                return WorkingStatus::Cancelled;
            }
            if clock.is_frame_expired() {
                break;
            }

            if self.is_single_objective() {
                let ineq_scan = self.eliminate_inequality_col_singletons();
                if ineq_scan > 0 {
                    clock.record(clock::CounterFamily::Scan, ineq_scan);
                }
                if cancel_state(cancel) == CancelState::Cancelled {
                    return WorkingStatus::Cancelled;
                }
                if clock.is_frame_expired() {
                    break;
                }
            }

            let prop_status = self.propagate_activity_bounds(config.activity_passes, cancel, clock);
            if prop_status == WorkingStatus::Infeasible {
                return WorkingStatus::Infeasible;
            }
            if prop_status == WorkingStatus::Cancelled
                || cancel_state(cancel) == CancelState::Cancelled
            {
                return WorkingStatus::Cancelled;
            }
            if clock.is_frame_expired() {
                break;
            }

            let par_row_status = self.reduce_parallel_rows(cancel, clock);
            if par_row_status == WorkingStatus::Infeasible {
                return WorkingStatus::Infeasible;
            }
            if par_row_status == WorkingStatus::Cancelled
                || cancel_state(cancel) == CancelState::Cancelled
            {
                return WorkingStatus::Cancelled;
            }
            if clock.is_frame_expired() {
                break;
            }

            let curr_row_elims = Working::row_elimination_count(&self.stats);
            if round == 0 || curr_row_elims > last_row_elims {
                let empty_scan = self.eliminate_empty_cols();
                if empty_scan > 0 {
                    clock.record(clock::CounterFamily::Scan, empty_scan);
                }
                if self.is_single_objective() && !clock.is_frame_expired() {
                    let dual_scan = self.dual_fix_cols();
                    if dual_scan > 0 {
                        clock.record(clock::CounterFamily::Scan, dual_scan);
                    }
                    if !clock.is_frame_expired() {
                        let par_scan = self.reduce_parallel_cols();
                        if par_scan > 0 {
                            clock.record(clock::CounterFamily::Scan, par_scan);
                        }
                    }
                }
                last_row_elims = Working::row_elimination_count(&self.stats);
            }
            if cancel_state(cancel) == CancelState::Cancelled {
                return WorkingStatus::Cancelled;
            }
            if clock.is_frame_expired() {
                break;
            }

            let aggr_status = self.aggregate_equalities(config, cancel, clock);
            if aggr_status == WorkingStatus::Infeasible {
                return WorkingStatus::Infeasible;
            }
            if aggr_status == WorkingStatus::Cancelled
                || cancel_state(cancel) == CancelState::Cancelled
            {
                return WorkingStatus::Cancelled;
            }

            if self.stats == before || clock.is_frame_expired() {
                break;
            }
        }

        if !clock.is_frame_expired() {
            let obj_scan = self.reduce_objective_gcd();
            if obj_scan > 0 {
                clock.record(clock::CounterFamily::Scan, obj_scan);
            }
        }
        WorkingStatus::Ready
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

    pub(super) fn into_presolved(self, orig_model: &model::Model) -> Option<presolve::Presolved> {
        let orig_columns = orig_model.columns();
        let orig_rows = orig_model.rows();
        let mut built = builder::Builder::new();
        let mut col_map = vec![None; self.cols.len()];
        let mut col_ids: Vec<Option<column::Id>> = vec![None; self.cols.len()];

        let mut reduced_columns = Vec::new();
        for (c_idx, col) in self.cols.iter().enumerate() {
            if !col.status.is_alive() {
                continue;
            }
            let bounds = column::Bounds::new(col.lower, col.upper).ok()?;
            let id = if col.steering.any() {
                built.steered(bounds, col.steering).ok()?
            } else {
                built.column(bounds).ok()?
            };
            let cost = i64::try_from(col.cost).ok()?;
            let checked_cost = match cost {
                0 => None,
                nz => Some(term::Coefficient::try_from(nz).ok()?),
            };
            *col_map.get_mut(c_idx)? = Some(id);
            *col_ids.get_mut(c_idx)? = Some(id);
            reduced_columns.push(presolve::ReducedColumn {
                id,
                bounds,
                steering: col.steering,
                cost: checked_cost,
            });
        }

        let mut row_map = vec![None; self.rows.len()];
        let mut reduced_rows = Vec::new();
        for (r_idx, row_state) in self.rows.iter().enumerate() {
            if !row_state.status.is_alive() {
                continue;
            }
            let mut pairs = Vec::with_capacity(row_state.entries.len());
            let mut red_terms = Vec::with_capacity(row_state.entries.len());
            for &(c_u32, coeff) in &row_state.entries {
                if let Some(id) = col_ids.get(c_u32 as usize).copied().flatten() {
                    let checked_coeff = term::Coefficient::try_from(coeff).ok()?;
                    pairs.push((id, coeff));
                    red_terms.push((id, checked_coeff));
                }
            }
            red_terms.sort_unstable_by_key(|&(id, _)| id);
            let terms = term::Terms::from_values(pairs).ok()?;
            let range = match (row_state.lower, row_state.upper) {
                (None, None) => continue,
                (None, Some(upper)) => row::Range::AtMost(upper),
                (Some(lower), None) => row::Range::AtLeast(lower),
                (Some(lower), Some(upper)) if lower == upper => row::Range::Equal(lower),
                (Some(lower), Some(upper)) => row::Range::between(lower, upper).ok()?,
            };
            let row_id = built.row(terms, range).ok()?;
            *row_map.get_mut(r_idx)? = Some(row_id);
            reduced_rows.push(presolve::ReducedRow {
                id: row_id,
                terms: red_terms,
                range,
            });
        }

        let num_objs = self.num_objectives();
        let build_obj_terms = |obj_idx: usize| -> Option<term::Terms> {
            let mut pairs = Vec::new();
            for (c_idx, col) in self.cols.iter().enumerate() {
                if !col.status.is_alive() {
                    continue;
                }
                let raw = self.col_cost(obj_idx, c_idx);
                if raw == 0 {
                    continue;
                }
                let id = col_ids.get(c_idx).copied().flatten()?;
                let cost = i64::try_from(raw).ok()?;
                pairs.push((id, cost));
            }
            term::Terms::from_values(pairs).ok()
        };

        let mut all_terms = Vec::with_capacity(num_objs);
        for obj_idx in 0..num_objs {
            all_terms.push(build_obj_terms(obj_idx)?);
        }
        let built = built.objectives(all_terms).ok()?.0;

        let mut objective_gcds = Vec::with_capacity(num_objs);
        objective_gcds.push(self.obj_gcd);
        objective_gcds.extend(self.extra_gcds);
        let mut objective_offsets = Vec::with_capacity(num_objs);
        objective_offsets.push(self.obj_offset);
        objective_offsets.extend(self.extra_offsets);

        Some(presolve::Presolved {
            model: built.build(),
            stack: presolve::PostsolveStack {
                orig_columns,
                orig_rows,
                col_map,
                row_map,
                objective_gcd: self.obj_gcd,
                objective_offset: self.obj_offset,
                objective_gcds,
                objective_offsets,
                steps: self.steps,
            },
            stats: self.stats,
            reduced_columns,
            reduced_rows,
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
