//! Pass 2: infeasibility, redundancy, forcing rows, and exact activity-based bound tightening
//! powered solely by the incremental `crate::presolve::activity::RowBoundsCache`.

mod tighten;

use std::cmp::Ordering;
use std::ops::ControlFlow;

use milp_core::clock::{CounterFamily, Ops};
use milp_core::domain::{BoundSide, Endpoint, Interval};
use milp_core::index::BitSet;
use milp_core::util::usize_to_u64;
use milp_exact::wide::Wide;

use self::tighten::tighten_row_vars;
use crate::presolve::activity::{RowActivity, cmp_wide_coeff};
use crate::presolve::ops::{ForcedVar, RecoveryOp};
use crate::presolve::state::PresolveState;
use crate::presolve::{PassStats, PresolvePass, PresolveTerminal};
use crate::types::{Coeff, Error, LpCol, LpRow, RunControl};

struct ShiftScratch {
    sums: Vec<i128>,
    present: BitSet<LpRow>,
    touched: Vec<LpRow>,
}

impl ShiftScratch {
    fn new(row_count: usize, row_u32: u32) -> Self {
        Self {
            sums: vec![0; row_count],
            present: BitSet::new(row_u32),
            touched: Vec::new(),
        }
    }

    fn clear(&mut self) {
        for r in self.touched.drain(..) {
            self.present.remove(r);
        }
    }

    fn add(&mut self, row: LpRow, delta: i128) -> Option<()> {
        let slot = self.sums.get_mut(row.index())?;
        if self.present.insert(row) {
            *slot = delta;
            self.touched.push(row);
        } else {
            *slot = slot.checked_add(delta)?;
        }
        Some(())
    }
}

/// Detects infeasible, redundant, and forcing rows plus exact bound tightenings.
#[derive(Clone, Copy, Debug, Default)]
pub(in crate::presolve) struct ForcingRow;

impl PresolvePass for ForcingRow {
    fn name(&self) -> &'static str {
        "forcing_row"
    }

    fn run(
        &self,
        state: &mut PresolveState,
        control: &mut RunControl<'_>,
    ) -> Result<ControlFlow<PresolveTerminal, PassStats>, Error> {
        let mut tallies = PassStats::default();
        let row_count = state.orig_row_count();
        let row_u32 = crate::types::checked_u32(row_count, milp_core::index::TableKind::Rows)?;
        let mut dirty = Vec::new();
        state.drain_dirty_rows(&mut dirty);
        dirty.sort_unstable();
        let mut row_buf = Vec::new();
        let mut col_buf = Vec::new();
        let mut shifts = ShiftScratch::new(row_count, row_u32);
        let mut scratch = ForcingScratch {
            shifts: &mut shifts,
            row_buf: &mut row_buf,
            col_buf: &mut col_buf,
        };
        for (pos, &row) in dirty.iter().enumerate() {
            match process_dirty_row(state, row, &mut scratch, &mut tallies, control) {
                Ok(None) => {}
                Ok(Some(term)) => return Ok(ControlFlow::Break(term)),
                Err(Error::LimitReached(stop)) => {
                    for &rem in dirty.iter().skip(pos) {
                        state.mark_row_dirty(rem);
                    }
                    return Ok(ControlFlow::Break(PresolveTerminal::Stopped(stop)));
                }
                Err(err) => return Err(err),
            }
        }
        Ok(ControlFlow::Continue(tallies))
    }
}

fn process_dirty_row(
    state: &mut PresolveState,
    row: LpRow,
    scratch: &mut ForcingScratch<'_>,
    tallies: &mut PassStats,
    control: &mut RunControl<'_>,
) -> Result<Option<PresolveTerminal>, Error> {
    if let Some(stop) = control.check_stop() {
        return Err(Error::LimitReached(stop));
    }
    if !state.is_row_active(row) {
        return Ok(None);
    }
    let Some(act) = state.activity(row) else {
        return Ok(None);
    };
    let deg = state.row_degree(row)?;
    control.charge_ops_or_stop(
        CounterFamily::Propagation,
        Ops::new(usize_to_u64(deg.max(1))),
    )?;
    let row_iv = state.row_bounds(row)?;
    if let Some(term) = check_infeasible(row, row_iv, act) {
        return Ok(Some(term));
    }
    if is_redundant(row_iv, act) {
        state.deactivate_row(row)?;
        state.record_op(RecoveryOp::DropRedundantRow { row });
        tallies.rows_removed = tallies.rows_removed.saturating_add(1);
        return Ok(None);
    }
    if let Some(binding_side) = detect_forcing(row_iv, act)
        && try_apply_forcing_row(state, row, binding_side, scratch, tallies, control)?
    {
        return Ok(None);
    }
    if deg >= 2 {
        return tighten_row_vars(state, row, row_iv, scratch, tallies, control);
    }
    Ok(None)
}

fn check_infeasible(
    row: LpRow,
    row_iv: Interval<Coeff>,
    act: RowActivity,
) -> Option<PresolveTerminal> {
    if act.lo_inf == 0
        && let Endpoint::Finite(hi) = *row_iv.upper()
        && cmp_wide_coeff(act.lo, hi) == Ordering::Greater
    {
        return Some(PresolveTerminal::Infeasible(vec![(row, -1)]));
    }
    if act.hi_inf == 0
        && let Endpoint::Finite(lo) = *row_iv.lower()
        && cmp_wide_coeff(act.hi, lo) == Ordering::Less
    {
        return Some(PresolveTerminal::Infeasible(vec![(row, 1)]));
    }
    None
}

fn is_redundant(row_iv: Interval<Coeff>, act: RowActivity) -> bool {
    let lo_ok = match *row_iv.lower() {
        Endpoint::Unbounded => true,
        Endpoint::Finite(lo) => act.lo_inf == 0 && cmp_wide_coeff(act.lo, lo) != Ordering::Less,
    };
    let hi_ok = match *row_iv.upper() {
        Endpoint::Unbounded => true,
        Endpoint::Finite(hi) => act.hi_inf == 0 && cmp_wide_coeff(act.hi, hi) != Ordering::Greater,
    };
    lo_ok && hi_ok
}

fn detect_forcing(row_iv: Interval<Coeff>, act: RowActivity) -> Option<BoundSide> {
    if act.lo_inf == 0
        && let Endpoint::Finite(hi) = *row_iv.upper()
        && cmp_wide_coeff(act.lo, hi) == Ordering::Equal
    {
        return Some(BoundSide::Upper);
    }
    if act.hi_inf == 0
        && let Endpoint::Finite(lo) = *row_iv.lower()
        && cmp_wide_coeff(act.hi, lo) == Ordering::Equal
    {
        return Some(BoundSide::Lower);
    }
    None
}

struct ForcingScratch<'a> {
    shifts: &'a mut ShiftScratch,
    row_buf: &'a mut Vec<(LpCol, Coeff)>,
    col_buf: &'a mut Vec<(LpRow, Coeff)>,
}

fn try_apply_forcing_row(
    state: &mut PresolveState,
    row: LpRow,
    binding_side: BoundSide,
    scratch: &mut ForcingScratch<'_>,
    tallies: &mut PassStats,
    control: &mut RunControl<'_>,
) -> Result<bool, Error> {
    let ForcingScratch {
        shifts,
        row_buf,
        col_buf,
    } = scratch;
    state.fill_row_entries(row, row_buf)?;
    let mut plan: Vec<(LpCol, Coeff, bool)> = Vec::with_capacity(row_buf.len());
    for &(col, coeff) in row_buf.iter() {
        let iv = state.var_bounds(col)?;
        let use_lower = matches!(
            (binding_side, coeff.get() > 0),
            (BoundSide::Upper, true) | (BoundSide::Lower, false)
        );
        let target = if use_lower {
            iv.lower().as_finite().copied()
        } else {
            iv.upper().as_finite().copied()
        };
        let Some(val) = target else {
            return Ok(false);
        };
        let was_free = iv.lower() != iv.upper();
        plan.push((col, val, was_free));
    }

    // Pre-validate all shifts on every other incident row using O(1) indexed accumulator.
    shifts.clear();
    let mut forced_vars = Vec::with_capacity(plan.len());
    let mut overflow = false;
    for &(col, val, was_free) in &plan {
        state.fill_col_entries(col, col_buf)?;
        control.charge_ops_or_stop(
            CounterFamily::Propagation,
            Ops::new(usize_to_u64(col_buf.len().max(1))),
        )?;
        let other_entries: Vec<(LpRow, Coeff)> =
            col_buf.iter().copied().filter(|&(r, _)| r != row).collect();
        for &(other_row, a) in &other_entries {
            let delta = i128::from(a.get()) * i128::from(val.get());
            if shifts.add(other_row, delta).is_none() {
                overflow = true;
                break;
            }
        }
        if overflow {
            shifts.clear();
            return Ok(false);
        }
        forced_vars.push(ForcedVar {
            col,
            value: val,
            min_obj: state.min_obj(col)?,
            was_free_to_move: was_free,
            other_entries,
        });
    }

    let mut validated_bounds = Vec::with_capacity(shifts.touched.len());
    for &other_row in &shifts.touched {
        let total_shift = shifts.sums.get(other_row.index()).copied().unwrap_or(0);
        let Some(next_iv) = state.can_shift_row(other_row, total_shift)? else {
            shifts.clear();
            return Ok(false);
        };
        validated_bounds.push((other_row, next_iv));
    }
    shifts.clear();

    // Check objective offset accumulation.
    let mut obj_shift = Wide::ZERO;
    for fv in &forced_vars {
        let term = Wide::from_i128(i128::from(fv.min_obj.get()) * i128::from(fv.value.get()));
        let Some(next) = obj_shift.checked_add(&term) else {
            return Ok(false);
        };
        obj_shift = next;
    }
    if !state.add_obj_offset(obj_shift) {
        return Ok(false);
    }

    // Commit atomically: drop forcing row, shift other row bounds in O(1), deactivate forced vars.
    let row_entries = row_buf.clone();
    state.deactivate_row(row)?;
    for (other_row, next_iv) in validated_bounds {
        state.set_row_bounds(other_row, next_iv)?;
    }
    for fv in &forced_vars {
        state.deactivate_col(fv.col)?;
        let fixed = Interval::new(Endpoint::Finite(fv.value), Endpoint::Finite(fv.value))
            .map_err(|_| Error::InvalidBound(crate::types::BoundError::Inverted))?;
        state.set_var_bounds(fv.col, fixed)?;
    }
    tallies.rows_removed = tallies.rows_removed.saturating_add(1);
    tallies.cols_removed = tallies.cols_removed.saturating_add(forced_vars.len());
    state.record_op(RecoveryOp::ForcingRow {
        row,
        binding_side,
        row_entries,
        forced_vars,
    });
    Ok(true)
}
