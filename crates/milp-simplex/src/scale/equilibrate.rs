//! Bounded power-of-two alternating row/column matrix equilibration.

use milp_core::index::{self, Key as _};

use crate::sparse;
use crate::{model, policy, slot};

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
            let floor = floor.min(limit);
            min_k.push(floor);
            col_exp.push(box_k.clamp(floor, limit));
        }

        let mut row_exp = vec![0_i32; rows];
        let max_passes = config.max_passes.max(config.min_passes);
        let mut prev_spread = max_spread;
        for pass in 0..max_passes {
            for r in 0..row_count {
                let mut bounds: Option<(i32, i32)> = None;
                if let Some(entries) = by_row.line(r) {
                    for (var, coeff) in entries {
                        if coeff == 0 {
                            continue;
                        }
                        let col_k = col_exp.get(var.slot()).copied().unwrap_or(0);
                        let mag = super::Scaling::floor_log2(coeff.unsigned_abs()) + col_k;
                        bounds =
                            Some(bounds.map_or((mag, mag), |(lo, hi)| (lo.min(mag), hi.max(mag))));
                    }
                }
                if let (Some((lo, hi)), Some(slot)) = (bounds, row_exp.get_mut(r as usize)) {
                    *slot = (lo + hi + 1).div_euclid(2);
                }
            }

            let mut col_bounds: Vec<Option<(i32, i32)>> = vec![None; cols];
            for r in 0..row_count {
                let r_e = row_exp.get(r as usize).copied().unwrap_or(0);
                if let Some(entries) = by_row.line(r) {
                    for (var, coeff) in entries {
                        if coeff == 0 {
                            continue;
                        }
                        let mag = super::Scaling::floor_log2(coeff.unsigned_abs()) - r_e;
                        if let Some(slot) = col_bounds.get_mut(var.slot()) {
                            *slot = Some(
                                slot.map_or((mag, mag), |(lo, hi)| (lo.min(mag), hi.max(mag))),
                            );
                        }
                    }
                }
            }

            let mut changed = false;
            for c in 0..cols {
                if let (Some((lo, hi)), Some(floor), Some(slot)) = (
                    col_bounds.get(c).copied().flatten(),
                    min_k.get(c).copied(),
                    col_exp.get_mut(c),
                ) {
                    let next = (-(lo + hi + 1).div_euclid(2)).clamp(floor, limit);
                    if next != *slot {
                        *slot = next;
                        changed = true;
                    }
                }
            }

            let spread = super::Scaling::row_exponent_spread(row_count, by_row, |var| {
                col_exp.get(var.slot()).copied().unwrap_or(0)
            });
            if pass + 1 >= config.min_passes
                && (!changed || spread <= config.target_spread || spread >= prev_spread)
            {
                break;
            }
            prev_spread = spread;
        }

        // Keep `max(row_exp) - least <= max_row_least_span` so exact bound shifts fit `i128` and
        // `Evaluation::LARGEST_SHIFT` even across lowered-exponent retries.
        let tentative = super::Columns {
            exponents: col_exp
                .iter()
                .copied()
                .fold(index::Vec::new(), |mut all, exponent| {
                    all.push(exponent);
                    all
                }),
        };
        let max_row_exp = (0..row_count)
            .map(|row| {
                super::Scaling::row_exponents(&tentative, by_row.line(row).into_iter().flatten()).0
            })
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

        let exponents = col_exp
            .into_iter()
            .fold(index::Vec::new(), |mut all, exponent| {
                all.push(exponent);
                all
            });

        super::Scaling::assemble(model, width, super::Columns { exponents })
    }

    pub(super) fn row_exponent_spread(
        row_count: u32,
        by_row: &sparse::Lines<slot::Var, i64>,
        col_exponent: impl Fn(slot::Var) -> i32,
    ) -> i32 {
        let mut max_spread = 0_i32;
        for r in 0..row_count {
            let mut row_bounds: Option<(i32, i32)> = None;
            if let Some(entries) = by_row.line(r) {
                for (var, coeff) in entries {
                    if coeff == 0 {
                        continue;
                    }
                    let mag = super::Scaling::floor_log2(coeff.unsigned_abs()) + col_exponent(var);
                    row_bounds =
                        Some(row_bounds.map_or((mag, mag), |(lo, hi)| (lo.min(mag), hi.max(mag))));
                }
            }
            if let Some((lo, hi)) = row_bounds {
                max_spread = max_spread.max(hi - lo);
            }
        }
        max_spread
    }
}
