//! Outer column pricing across excluded columns `N_off` for primal and Phase I sifting.
//!
//! Performs cyclic sectioned reduced-cost scans against the current dual vector `y` (or Phase-I dual
//! vector `y^I`) using compensated inner products on wide-scaled models, admits the top steep
//! violating columns into `W_{k+1}`, and enforces an unbroken `0..n` zero-admission sweep before
//! optimality or Farkas infeasibility is confirmed.

use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

use milp_core::clock;
use milp_core::index::Key as _;

use crate::sifting::working_set;
use crate::state;
use crate::{scale, session, slot};

/// Deterministic column batch scanned between [`milp_core::clock::DetClock`] budget checks.
const PRICE_BATCH: u32 = 256;

/// Minimum batch size admitted per outer sectioned pricing step.
const MIN_ADMIT_BATCH: usize = 64;

/// Maximum batch size admitted in a single outer round to prevent abrupt LU fill shocks.
const MAX_ADMIT_BATCH: usize = 1_024;

/// Dual mode of the outer nonbasic column sweep.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OuterPriceMode {
    /// Phase II pricing using `d_j = c_j - y^T a_j`.
    PhaseII,
    /// Phase I pricing using `d_j^I = - (y^I)^T a_j` carrying the Farkas ray row position.
    PhaseI { farkas_pos: slot::Position },
}

impl OuterPriceMode {
    #[inline]
    pub(crate) const fn is_phase_i(self) -> bool {
        matches!(self, Self::PhaseI { .. })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct PricedCandidate {
    steepness: f64,
    var: slot::Var,
    reduced: f64,
}

impl Eq for PricedCandidate {}

impl Ord for PricedCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.steepness
            .total_cmp(&other.steepness)
            .then_with(|| other.var.cmp(&self.var))
    }
}

impl PartialOrd for PricedCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Admitted candidate descriptor passed back from outer pricing to [`super::Sifting`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct AdmittedColumn {
    pub(crate) var: slot::Var,
    pub(crate) reduced: f64,
    pub(crate) norm_sq: f64,
}

/// Outcome of one outer pricing chunk.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum OuterPriceOutcome {
    /// Frame budget expired mid-scan; state saved inside [`OuterPriceCursor`].
    Yielded,
    /// Cancellation was signalled mid-scan; state saved inside [`OuterPriceCursor`].
    Cancelled,
    /// Collected a batch of dual-improving columns to admit into `W_{k+1}`.
    Admit(Vec<AdmittedColumn>),
    /// Full unbroken `0..structurals` scan confirmed zero remaining improving columns.
    ConfirmedZero,
}

/// Chunk-resumable state for cyclic outer pricing over `N_off`.
#[derive(Clone, Debug)]
pub(crate) struct OuterPriceCursor {
    pub(crate) mode: OuterPriceMode,
    pub(crate) cursor: u32,
    pub(crate) scanned_unbroken: u32,
    pub(crate) batch_cap: usize,
    pub(crate) phase1_tol_scale: f64,
    heap: BinaryHeap<Reverse<PricedCandidate>>,
}

impl OuterPriceCursor {
    pub(crate) fn new(
        mode: OuterPriceMode,
        cursor: u32,
        structurals: u32,
        rows: u32,
    ) -> OuterPriceCursor {
        let n_usize = usize::try_from(structurals).unwrap_or(usize::MAX);
        let sqrt_two = usize::try_from(int_sqrt_u64(u64::from(structurals)).saturating_mul(2))
            .unwrap_or(usize::MAX);
        let batch_cap = (usize::try_from(rows).unwrap_or(0) / 2)
            .max(sqrt_two)
            .clamp(MIN_ADMIT_BATCH, MAX_ADMIT_BATCH)
            .min(n_usize.max(1));
        let safe_cursor = if structurals > 0 {
            cursor % structurals
        } else {
            0
        };
        OuterPriceCursor {
            mode,
            cursor: safe_cursor,
            scanned_unbroken: 0,
            batch_cap,
            phase1_tol_scale: 0.5,
            heap: BinaryHeap::with_capacity(batch_cap.saturating_add(1)),
        }
    }

    /// Scans cyclic batches of inactive columns in `N_off`, metering every read onto `scan_ops`
    /// and polling `cancel` and the budget between chunks.
    pub(crate) fn step(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
        working_set: &working_set::WorkingSet,
        dual_tol: f64,
        cancel: Option<&clock::CancelToken>,
        mut record_and_poll: impl FnMut(u64) -> bool,
    ) -> Result<OuterPriceOutcome, session::InvariantError> {
        let structurals = working_set.structurals();
        if structurals == 0 {
            return Ok(OuterPriceOutcome::ConfirmedZero);
        }
        let min_section_scan = (structurals / 8).max(64).min(structurals);

        loop {
            if clock::CancelToken::any_cancelled(cancel) {
                return Ok(OuterPriceOutcome::Cancelled);
            }
            let remaining_circle = structurals.saturating_sub(self.scanned_unbroken);
            if remaining_circle == 0 {
                match self.close_circle(working_set) {
                    Some(outcome) => return Ok(outcome),
                    None => continue,
                }
            }

            let batch = remaining_circle.min(PRICE_BATCH);
            let ops = self.price_batch(scaling, state, working_set, dual_tol, batch)?;
            if self.heap.len() >= self.batch_cap && self.scanned_unbroken >= min_section_scan {
                let _ = record_and_poll(ops);
                return Ok(OuterPriceOutcome::Admit(self.drain_admitted(working_set)));
            }
            if self.scanned_unbroken >= structurals {
                let _ = record_and_poll(ops);
                match self.close_circle(working_set) {
                    Some(outcome) => return Ok(outcome),
                    None => continue,
                }
            }
            if record_and_poll(ops) {
                return Ok(OuterPriceOutcome::Yielded);
            }
        }
    }

    // What a full circle found, or `None` when Phase I goes round again under a tighter tolerance.
    fn close_circle(&mut self, working_set: &working_set::WorkingSet) -> Option<OuterPriceOutcome> {
        if !self.heap.is_empty() {
            return Some(OuterPriceOutcome::Admit(self.drain_admitted(working_set)));
        }
        if self.mode.is_phase_i() && self.phase1_tol_scale > 1e-5 {
            self.phase1_tol_scale = (self.phase1_tol_scale * 0.01).max(1e-5);
            self.scanned_unbroken = 0;
            return None;
        }
        Some(OuterPriceOutcome::ConfirmedZero)
    }

    // Prices the next `batch` columns, keeping the steepest violators, and counts the reads.
    fn price_batch(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
        working_set: &working_set::WorkingSet,
        dual_tol: f64,
        batch: u32,
    ) -> Result<u64, session::InvariantError> {
        let missing = session::InvariantError {
            at: &"sifting_pricing::step",
        };
        let structurals = working_set.structurals();
        let sides = state.partition().side_slice();
        let primals = state.primal().values();
        let y_values = state.price().y().values();
        let working_costs = state.costs().working_values();
        let domain = state.domain();
        let (fixed, fixed_count) = domain.fixed_bitmap();
        let by_col = scaling.by_column();
        let acc_mode = if scaling.width() == scale::Width::Wide {
            AccumulationMode::Compensated
        } else {
            AccumulationMode::Plain
        };
        let tol = match self.mode {
            OuterPriceMode::PhaseII => dual_tol,
            OuterPriceMode::PhaseI { .. } => (dual_tol * self.phase1_tol_scale).max(1e-13),
        };

        let mut ops = 0_u64;
        for _ in 0..batch {
            let slot = self.cursor;
            self.cursor = if slot + 1 >= structurals { 0 } else { slot + 1 };
            self.scanned_unbroken = self.scanned_unbroken.saturating_add(1);
            ops = ops.saturating_add(1);

            let var = slot::Var::from_slot(slot);
            if working_set.is_active(var) {
                continue;
            }
            let side = *sides.get(slot as usize).ok_or(missing)?;
            if side == 0 || (fixed_count > 0 && fixed.contains(slot)) {
                continue;
            }

            let (col_rows, col_vals) = by_col.line_slices(slot).ok_or(missing)?;
            ops = ops.saturating_add(col_rows.len() as u64);
            let dot = dot_column(col_rows, col_vals, y_values, acc_mode, missing)?;
            let cost = match self.mode {
                OuterPriceMode::PhaseII => *working_costs.get(slot as usize).ok_or(missing)?,
                OuterPriceMode::PhaseI { .. } => 0.0,
            };
            let d = cost - dot;
            let x = *primals.get(slot as usize).ok_or(missing)?;
            let viol = if domain.is_free_interior(var, x) {
                d.abs()
            } else {
                -f64::from(side) * d
            };
            if viol > tol {
                let norm = working_set.norm_of(var).max(1.0);
                let col_scale = (col_rows.len().max(1) as f64).sqrt();
                self.offer(PricedCandidate {
                    steepness: viol / (norm * col_scale),
                    var,
                    reduced: d,
                });
            }
        }
        Ok(ops)
    }

    // Keeps the candidate if it is among the `batch_cap` steepest so far.
    #[inline]
    fn offer(&mut self, cand: PricedCandidate) {
        if !cand.steepness.is_finite() {
            return;
        }
        if self.heap.len() < self.batch_cap {
            self.heap.push(Reverse(cand));
        } else if let Some(Reverse(worst)) = self.heap.peek()
            && cand > *worst
        {
            let _ = self.heap.pop();
            self.heap.push(Reverse(cand));
        }
    }

    fn drain_admitted(&mut self, working_set: &working_set::WorkingSet) -> Vec<AdmittedColumn> {
        let mut items: Vec<PricedCandidate> = self.heap.drain().map(|Reverse(c)| c).collect();
        items.sort_by_key(|a| a.var);
        items
            .into_iter()
            .map(|cand| {
                let norm = working_set.norm_of(cand.var);
                AdmittedColumn {
                    var: cand.var,
                    reduced: cand.reduced,
                    norm_sq: norm * norm,
                }
            })
            .collect()
    }
}

fn int_sqrt_u64(x: u64) -> u64 {
    let mut lo = 0_u64;
    let mut hi = x.min(u64::from(u32::MAX));
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if mid.saturating_mul(mid) <= x {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AccumulationMode {
    Plain,
    Compensated,
}

#[inline]
fn dot_column(
    rows: &[slot::Row],
    vals: &[f64],
    y_values: &[f64],
    mode: AccumulationMode,
    missing: session::InvariantError,
) -> Result<f64, session::InvariantError> {
    if mode == AccumulationMode::Plain {
        let mut dot = 0.0_f64;
        for (&row, &val) in rows.iter().zip(vals) {
            let y = *y_values.get(row.slot()).ok_or(missing)?;
            dot += val * y;
        }
        return Ok(dot);
    }
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for (&row, &val) in rows.iter().zip(vals) {
        let y = *y_values.get(row.slot()).ok_or(missing)?;
        let prod = val * y;
        let t = sum + prod;
        comp += if sum.abs() >= prod.abs() {
            (sum - t) + prod
        } else {
            (prod - t) + sum
        };
        sum = t;
    }
    Ok(sum + comp)
}
