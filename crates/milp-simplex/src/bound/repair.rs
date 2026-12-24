//! Step rounded multipliers along their own dyadic grids so that no reduced cost picks a steering side.
//!
//! A basic column's reduced cost is zero up to the grid, so rounding leaves half of them on the wrong side by a few units; a floating-point elimination over those columns proposes whole steps, applied exactly here and accepted only once every sign holds, and the bound is then read by the ordinary exact evaluation. A column free on both sides needs an exact zero no grid holds and is left to the rational correction.
//!
//! # References
//!
//! - Daniel E. Steffy, Kati Wolter (2013). Valid linear programming bounds for exact mixed-integer programming. INFORMS Journal on Computing 25(2):271-284.

use std::cmp::Ordering;

use milp_core::index::{self, Key as _};
use milp_exact::wide;

use crate::bound::{effort, multiplier};
use crate::model::{self, column};
use crate::{counter, scale, slot, state};

// Whole steps on some rows' grids, each row once.
pub(crate) type Steps = Vec<(slot::Row, i64)>;

// What a repair reads: the reduced costs over 2^common of the multipliers, the column sides that
// steer in force, and the rows deactivated, whose multipliers stay at zero.
#[derive(Clone, Copy)]
pub(crate) struct Repair<'a> {
    pub(crate) model: &'a model::Model,
    pub(crate) multipliers: &'a multiplier::Multipliers,
    pub(crate) reduced: &'a index::Vec<slot::Var, wide::Wide>,
    pub(crate) common: u16,
    pub(crate) steering: &'a index::Vec<slot::Var, column::Steering>,
    pub(crate) rows: &'a state::domain::Rows,
}

// One listed column over the candidate rows: what a unit step on each row takes off its reduced
// cost, and what the steps should take off in all.
struct Equation {
    entries: Vec<f64>,
    target: f64,
}

// The rows that may move: each with its exponent, and its shift to the common denominator.
struct Candidate {
    row: slot::Row,
    rounded: i64,
    shift: u32,
}

impl Repair<'_> {
    // Each round lists the columns the last one's steps pushed over and doubles the margin.
    const ROUNDS: i32 = 8;
    // Past these a system is left to the rational correction, whose peeling keeps it sparse.
    const COLUMNS: usize = 64;
    const ENTRIES: usize = 1 << 16;
    // A pivot this far below its column's largest entry is a dependent column's rounding.
    const PIVOT: f64 = 1e-9;
    // Steps are a few units each; a long one comes from a system too close to singular.
    const LONGEST: f64 = (1_u64 << 40) as f64;

    // Steps after which no reduced cost and no multiplier picks a steering side, or none. `effort`
    // gains each entry read or updated.
    pub(crate) fn steps(
        &self,
        effort: &mut effort::Effort,
        budget: Option<effort::Budget>,
    ) -> Option<Steps> {
        effort.scanned(effort::Effort::count(self.reduced.values().len()));
        let mut listed = Vec::new();
        for (column, reduced) in self.reduced.iter() {
            let steering = self.steering.get(column)?;
            if steering.picked(reduced.signum()) {
                if steering.lower.is_steering() && steering.upper.is_steering() {
                    return None;
                }
                listed.push(column);
            }
        }

        let mut barred: Vec<slot::Row> = Vec::new();
        for round in 0..Repair::ROUNDS {
            if listed.len() > Repair::COLUMNS
                || budget.is_some_and(|budget| budget.exceeded(counter::Pass::NONE, effort))
            {
                return None;
            }
            let candidates = self.candidates(&listed, &barred, effort)?;
            if candidates.len().saturating_mul(listed.len()) > Repair::ENTRIES {
                return None;
            }
            let margin = scale::Scaling::power(round);
            let equations = self.equations(&listed, &candidates, margin, effort)?;
            let steps = Repair::solve(equations, candidates.len(), effort)?;

            let (mut held, mut taken) = (true, Steps::new());
            for (candidate, step) in candidates.iter().zip(steps) {
                if step == 0 {
                    continue;
                }
                let moved = candidate.rounded.checked_add(step)?;
                let range = self.model.ranges().get(candidate.row)?;
                if range.steering().picked(moved.cmp(&0)) {
                    barred.push(candidate.row);
                    held = false;
                }
                taken.push((candidate.row, step));
            }
            barred.sort_unstable();
            barred.dedup();
            let picked = self.picked(&taken, &candidates, effort)?;
            if held && picked.is_empty() {
                return Some(taken);
            }
            listed.extend(picked);
            listed.sort_unstable();
            listed.dedup();
        }
        None
    }

    // The rows of the listed columns whose multiplier is not zero, in row order: a zero one is a
    // basic logical's, and may have only one sign to move to.
    fn candidates(
        &self,
        listed: &[slot::Var],
        barred: &[slot::Row],
        effort: &mut effort::Effort,
    ) -> Option<Vec<Candidate>> {
        let columns = self.model.by_column();
        let mut rows = Vec::new();
        for &column in listed {
            let (entries, _) = columns.line_slices(u32::try_from(column.slot()).ok()?)?;
            rows.extend_from_slice(entries);
        }
        effort.scanned(effort::Effort::count(rows.len()));
        rows.sort_unstable();
        rows.dedup();

        let mut candidates = Vec::with_capacity(rows.len());
        for row in rows {
            let (rounded, exponent) = self.multipliers.term(row)?;
            if rounded != 0 && !self.rows.deactivated(row) && barred.binary_search(&row).is_err() {
                candidates.push(Candidate {
                    row,
                    rounded,
                    shift: u32::try_from(i32::from(self.common).checked_sub(exponent)?).ok()?,
                });
            }
        }
        Some(candidates)
    }

    // Each listed column brought past zero by `margin` times what rounding every step may cost it.
    fn equations(
        &self,
        listed: &[slot::Var],
        candidates: &[Candidate],
        margin: f64,
        effort: &mut effort::Effort,
    ) -> Option<Vec<Equation>> {
        let columns = self.model.by_column();
        effort.scanned(effort::Effort::count(
            candidates.len().saturating_mul(listed.len()),
        ));
        listed
            .iter()
            .map(|&column| {
                let mut entries = vec![0.0; candidates.len()];
                let mut slack = 0.0;
                let line = columns.line(u32::try_from(column.slot()).ok()?)?;
                for (row, value) in line {
                    let Ok(at) = candidates.binary_search_by_key(&row, |candidate| candidate.row)
                    else {
                        continue;
                    };
                    let shift = i32::try_from(candidates.get(at)?.shift).ok()?;
                    let entry = value as f64 * scale::Scaling::power(shift);
                    *entries.get_mut(at)? = entry;
                    slack += entry.abs();
                }
                let reduced = self.reduced.get(column)?.approximate();
                let wanted = margin * slack;
                let target = if self.steering.get(column)?.upper.is_steering() {
                    (reduced - wanted).min(0.0)
                } else {
                    (reduced + wanted).max(0.0)
                };
                Some(Equation { entries, target })
            })
            .collect()
    }

    // Elimination with each column's largest entry as its pivot, every other row left where it is,
    // and the solution rounded to whole steps.
    fn solve(
        mut equations: Vec<Equation>,
        width: usize,
        effort: &mut effort::Effort,
    ) -> Option<Vec<i64>> {
        let mut pivots: Vec<Option<usize>> = Vec::with_capacity(equations.len());
        for position in 0..equations.len() {
            let (done, rest) = equations.split_at_mut_checked(position)?;
            let (current, _) = rest.split_first_mut()?;
            let largest = |entries: &[f64]| {
                let mut best: Option<(usize, f64)> = None;
                for (at, entry) in entries.iter().map(|entry| entry.abs()).enumerate() {
                    if best.is_none_or(|(_, most)| entry.total_cmp(&most) == Ordering::Greater) {
                        best = Some((at, entry));
                    }
                }
                best
            };
            let (_, scale) = largest(&current.entries)?;
            for (earlier, pivot) in done.iter().zip(&pivots) {
                let Some(pivot) = *pivot else { continue };
                let factor = current.entries.get(pivot)? / earlier.entries.get(pivot)?;
                if factor == 0.0 {
                    continue;
                }
                effort.scanned(effort::Effort::count(width));
                for (entry, &other) in current.entries.iter_mut().zip(&earlier.entries) {
                    *entry -= factor * other;
                }
                *current.entries.get_mut(pivot)? = 0.0;
                current.target -= factor * earlier.target;
            }
            let (at, entry) = largest(&current.entries)?;
            pivots.push((entry > Repair::PIVOT * scale).then_some(at));
        }

        let mut steps = vec![0.0_f64; width];
        for (equation, pivot) in equations.iter().zip(&pivots).rev() {
            let Some(pivot) = *pivot else { continue };
            effort.scanned(effort::Effort::count(width));
            let known: f64 = equation
                .entries
                .iter()
                .zip(&steps)
                .map(|(entry, step)| entry * step)
                .sum();
            *steps.get_mut(pivot)? = (equation.target - known) / equation.entries.get(pivot)?;
        }
        steps
            .into_iter()
            .map(|step| (step.abs() <= Repair::LONGEST).then(|| step.round_ties_even() as i64))
            .collect()
    }

    // The columns that pick a steering side once the steps are taken, exactly; none where one of
    // them is free on both sides.
    fn picked(
        &self,
        steps: &[(slot::Row, i64)],
        candidates: &[Candidate],
        effort: &mut effort::Effort,
    ) -> Option<Vec<slot::Var>> {
        let mut reduced = self.reduced.clone();
        effort.scanned(effort::Effort::count(
            reduced.values().len().saturating_mul(2),
        ));
        for &(row, step) in steps {
            let at = candidates
                .binary_search_by_key(&row, |candidate| candidate.row)
                .ok()?;
            let step =
                i128::from(step).checked_mul(1_i128.checked_shl(candidates.get(at)?.shift)?)?;
            let line = self.model.by_row().line(u32::try_from(row.slot()).ok()?)?;
            for (var, value) in line {
                effort.scanned(1);
                let taken = wide::Wide::from_i128(step).checked_mul_i128(i128::from(value))?;
                let entry = reduced.get_mut(var)?;
                *entry = entry.checked_sub(taken)?;
            }
        }
        let mut picked = Vec::new();
        for (column, reduced) in reduced.iter() {
            let steering = self.steering.get(column)?;
            if steering.picked(reduced.signum()) {
                if steering.lower.is_steering() && steering.upper.is_steering() {
                    return None;
                }
                picked.push(column);
            }
        }
        Some(picked)
    }
}
