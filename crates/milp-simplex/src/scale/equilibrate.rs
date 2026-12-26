//! Bounded power-of-two alternating row/column matrix equilibration.

use milp_core::index::{self, Key as _};

use crate::sparse;
use crate::{model, policy, slot};
// Widens a range of exponents to hold one more.
#[inline]
fn widened(range: Option<(i32, i32)>, exponent: i32) -> (i32, i32) {
    range.map_or((exponent, exponent), |(lo, hi)| {
        (lo.min(exponent), hi.max(exponent))
    })
}

// The middle of a range of exponents, rounded up.
#[inline]
fn center((lo, hi): (i32, i32)) -> i32 {
    (lo + hi + 1).div_euclid(2)
}

#[inline]
fn exponent_in(exponents: &[i32]) -> impl Fn(slot::Var) -> i32 {
    |var| exponents.get(var.slot()).copied().unwrap_or(0)
}

// The exponents a row's coefficients span once its columns are scaled.
#[inline]
fn row_range(
    by_row: &sparse::Lines<slot::Var, i64>,
    row: u32,
    col_exponent: impl Fn(slot::Var) -> i32,
) -> Option<(i32, i32)> {
    let (vars, coeffs) = by_row.line_slices(row)?;
    let mut range = None;
    for (&var, &coeff) in vars.iter().zip(coeffs) {
        if coeff != 0 {
            let mag = super::Scaling::floor_log2(coeff.unsigned_abs()) + col_exponent(var);
            range = Some(widened(range, mag));
        }
    }
    range
}

// The exponents each column's coefficients span once the rows are scaled.
fn column_ranges(
    by_row: &sparse::Lines<slot::Var, i64>,
    row_exp: &[i32],
    ranges: &mut [Option<(i32, i32)>],
) {
    ranges.fill(None);
    for (r, &r_e) in (0_u32..).zip(row_exp) {
        let Some((vars, coeffs)) = by_row.line_slices(r) else {
            continue;
        };
        for (&var, &coeff) in vars.iter().zip(coeffs) {
            if coeff != 0
                && let Some(range) = ranges.get_mut(var.slot())
            {
                let mag = super::Scaling::floor_log2(coeff.unsigned_abs()) - r_e;
                *range = Some(widened(*range, mag));
            }
        }
    }
}

// The least exponent that keeps a column's box within its slack.
fn column_floor(
    model: &model::Model,
    var: slot::Var,
    box_k: i32,
    (config, limit): (policy::Equilibration, i32),
) -> i32 {
    let (finite_max, both_steered) =
        match (model.boxes().get(var), model.column_steering().get(var)) {
            (Some(bounds), Some(steering)) => {
                let lo = if steering.lower.is_steering() {
                    0
                } else {
                    bounds.lower().unsigned_abs()
                };
                let hi = if steering.upper.is_steering() {
                    0
                } else {
                    bounds.upper().unsigned_abs()
                };
                (
                    lo.max(hi),
                    steering.lower.is_steering() && steering.upper.is_steering(),
                )
            }
            _ => (0, false),
        };
    // Unbounded half-steered columns (`x >= 0`, `finite_max == 0`) do not carry an actual
    // wide upper box; keeping their equilibration floor at `0` avoids forcing unnecessary
    // upward column shifts, while doubly-steered free columns keep wide-box protection.
    let min_raw = if finite_max > 0 {
        super::Scaling::floor_log2(finite_max) - config.box_slack_bits
    } else {
        0
    };
    let mut floor = min_raw.max(-limit);
    if (finite_max > 0 || both_steered) && box_k > 0 {
        floor = floor.max(box_k.saturating_sub(config.wide_box_margin));
    }
    floor.min(limit)
}

impl super::Scaling {
    pub(crate) fn equilibrated_with(
        model: &model::Model,
        config: policy::Equilibration,
    ) -> super::Scaling {
        let initial_width = super::Width::of(model);
        let box_cols = super::Columns::new(model, initial_width);
        let col_count = model.columns();
        let row_count = model.rows();
        let by_row = model.by_row();

        let max_spread =
            super::Scaling::row_exponent_spread(row_count, by_row, |var| box_cols.exponent(var));
        if max_spread <= config.spread_threshold {
            return super::Scaling::assemble(model, initial_width, box_cols);
        }

        let limit = if model.steered() {
            policy::WIDE_COLUMN_SCALE_LIMIT
        } else {
            match initial_width {
                super::Width::Narrow | super::Width::Scaled => policy::COLUMN_SCALE_LIMIT,
                super::Width::Wide => policy::WIDE_COLUMN_SCALE_LIMIT,
            }
        };

        let cols = col_count as usize;
        let rows = row_count as usize;

        let mut min_k = Vec::with_capacity(cols);
        let mut col_exp = Vec::with_capacity(cols);
        for slot in 0..col_count {
            let var = slot::Var::from_slot(slot);
            let box_k = box_cols.exponent(var);
            let floor = column_floor(model, var, box_k, (config, limit));
            min_k.push(floor);
            col_exp.push(box_k.clamp(floor, limit));
        }

        let mut row_exp = vec![0_i32; rows];
        let mut col_bounds: Vec<Option<(i32, i32)>> = vec![None; cols];
        let max_passes = config.max_passes.max(config.min_passes);
        let mut prev_spread = max_spread;
        for pass in 0..max_passes {
            for (r, row_slot) in (0_u32..).zip(row_exp.iter_mut()) {
                if let Some(range) = row_range(by_row, r, exponent_in(&col_exp)) {
                    *row_slot = center(range);
                }
            }

            column_ranges(by_row, &row_exp, &mut col_bounds);
            let mut changed = false;
            for ((bound, &floor), slot) in
                col_bounds.iter().zip(min_k.iter()).zip(col_exp.iter_mut())
            {
                if let Some(range) = *bound {
                    let next = (-center(range)).clamp(floor, limit);
                    if next != *slot {
                        *slot = next;
                        changed = true;
                    }
                }
            }

            let spread =
                super::Scaling::row_exponent_spread(row_count, by_row, exponent_in(&col_exp));
            if pass + 1 >= config.min_passes
                && (!changed || spread <= config.target_spread || spread >= prev_spread)
            {
                break;
            }
            prev_spread = spread;
        }

        // Keep `max(row_exp) - least <= max_row_least_span` so exact bound shifts fit `i128` and
        // `Evaluation::LARGEST_SHIFT` even across lowered-exponent retries.
        let max_row_exp = (0..row_count)
            .map(|r| row_range(by_row, r, exponent_in(&col_exp)).map_or(0, center))
            .max()
            .unwrap_or(0);
        let safe_floor = (max_row_exp - config.max_row_least_span).min(0);
        for slot in &mut col_exp {
            *slot = (*slot).max(safe_floor);
        }

        let width = if col_exp.iter().any(|&k| k > policy::STRICT_COLUMN_LIMIT) {
            if model.steered() {
                super::Width::Wide
            } else {
                match initial_width {
                    super::Width::Narrow => super::Width::Scaled,
                    other => other,
                }
            }
        } else {
            initial_width
        };

        let mut exponents = index::Vec::with_capacity(col_exp.len());
        for exponent in col_exp {
            exponents.push(exponent);
        }

        super::Scaling::assemble(model, width, super::Columns { exponents })
    }

    pub(super) fn row_exponent_spread(
        row_count: u32,
        by_row: &sparse::Lines<slot::Var, i64>,
        col_exponent: impl Fn(slot::Var) -> i32,
    ) -> i32 {
        (0..row_count)
            .filter_map(|r| row_range(by_row, r, &col_exponent))
            .fold(0, |spread, (lo, hi)| spread.max(hi - lo))
    }
}
