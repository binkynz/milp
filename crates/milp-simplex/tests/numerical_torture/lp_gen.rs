//! Deterministic multi-scale and ill-conditioned LP generators for differential testing.
//!
//! Generates raw `i64` LP specifications independent of `milp-simplex` so tests across
//! solver methods (`dual`, `primal`, `sifting`, `barrier`, `auto`) and presolve modes
//! share reproducible, nasty problem families without duplicating generator logic.

use std::collections::BTreeSet;

use milp_core::domain::{Endpoint, Interval, ObjSense};
use milp_core::rng::DeterministicRng;

/// Raw exact constraint row pairing unique `(var_index, coeff)` entries with activity bounds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct RawRow {
    /// Nonzero `(variable_slot, coefficient)` terms with unique ascending variable slots.
    pub(super) entries: Vec<(usize, i64)>,
    /// Allowed row activity interval.
    pub(super) bounds: Interval<i64>,
}

/// Raw exact `i64` linear program specification produced by [`MultiScaleLpGenerator`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct RawLpSpec {
    /// Optimization direction.
    pub(super) sense: ObjSense,
    /// Constant objective offset.
    pub(super) obj_offset: i64,
    /// Objective coefficients indexed by variable slot `0..var_bounds.len()`.
    pub(super) obj: Vec<i64>,
    /// Variable bound intervals indexed by variable slot.
    pub(super) var_bounds: Vec<Interval<i64>>,
    /// Constraint rows in generation order.
    pub(super) rows: Vec<RawRow>,
}

/// Problem family produced by [`MultiScaleLpGenerator`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LpFamily {
    /// Coefficients and bounds drawn log-uniformly across `1..=10^9`.
    MultiScale,
    /// Objective coefficients spanning 6+ orders of magnitude.
    ExtremeCostRatio,
    /// Coupled near-singular integer blocks differing by `±1` on the diagonal.
    NearSingularBlock,
    /// Mix of ranged rows, equality rows, free variables, and tight bounds.
    MixedBounds,
}

/// Deterministic generator producing multi-scale and ill-conditioned [`RawLpSpec`] values.
#[derive(Clone, Debug)]
pub(super) struct MultiScaleLpGenerator {
    rng: DeterministicRng,
}

impl MultiScaleLpGenerator {
    /// Creates a generator seeded deterministically from `seed`.
    #[must_use]
    pub(super) const fn new(seed: u64) -> MultiScaleLpGenerator {
        MultiScaleLpGenerator {
            rng: DeterministicRng::new(seed),
        }
    }

    /// Generates a [`RawLpSpec`] from `family` with `rows` constraints and `vars` variables.
    #[must_use]
    pub(super) fn generate(&mut self, family: LpFamily, rows: usize, vars: usize) -> RawLpSpec {
        let rows = rows.max(1);
        let vars = vars.max(2);
        match family {
            LpFamily::MultiScale => self.gen_multi_scale(rows, vars),
            LpFamily::ExtremeCostRatio => self.gen_extreme_costs(rows, vars),
            LpFamily::NearSingularBlock => self.gen_near_singular(rows, vars),
            LpFamily::MixedBounds => self.gen_mixed_bounds(rows, vars),
        }
    }

    fn gen_multi_scale(&mut self, rows: usize, vars: usize) -> RawLpSpec {
        let sense = self.pick_sense();
        let obj = (0..vars).map(|_| self.signed_log_coeff(0, 6)).collect();
        let var_bounds = (0..vars)
            .map(|_| self.bounded_nonneg_interval(1, 10_000))
            .collect();
        let matrix_rows = (0..rows)
            .map(|_| {
                let entries = self.sparse_row_entries(vars, 2, vars.min(5), 0, 9);
                let bounds = self.row_interval(1, 1_000_000_000);
                RawRow { entries, bounds }
            })
            .collect();
        RawLpSpec {
            sense,
            obj_offset: 0,
            obj,
            var_bounds,
            rows: matrix_rows,
        }
    }

    fn gen_extreme_costs(&mut self, rows: usize, vars: usize) -> RawLpSpec {
        let sense = self.pick_sense();
        let mut obj = Vec::with_capacity(vars);
        for idx in 0..vars {
            let max_exp = if idx % 2 == 0 { 8 } else { 1 };
            obj.push(self.signed_log_coeff(0, max_exp));
        }
        let var_bounds = (0..vars)
            .map(|_| self.bounded_nonneg_interval(1, 1_000))
            .collect();
        let matrix_rows = (0..rows)
            .map(|_| {
                let entries = self.sparse_row_entries(vars, 2, vars.min(4), 0, 3);
                let bounds = self.row_interval(1, 10_000);
                RawRow { entries, bounds }
            })
            .collect();
        RawLpSpec {
            sense,
            obj_offset: 0,
            obj,
            var_bounds,
            rows: matrix_rows,
        }
    }

    fn gen_near_singular(&mut self, rows: usize, vars: usize) -> RawLpSpec {
        let sense = self.pick_sense();
        let obj = (0..vars).map(|_| self.signed_log_coeff(0, 3)).collect();
        let var_bounds = (0..vars)
            .map(|_| self.bounded_nonneg_interval(1, 500))
            .collect();
        let mut matrix_rows = Vec::with_capacity(rows);
        let base_scale = self.log_mag(3, 6);
        for r in 0..rows {
            let mut entries = Vec::new();
            let c0 = r % vars;
            let c1 = (r + 1) % vars;
            let delta = if self.rng.next_bounded(2) == 0 {
                1_i64
            } else {
                -1_i64
            };
            entries.push((c0, base_scale));
            if c1 != c0 {
                entries.push((c1, base_scale.saturating_add(delta)));
            }
            if vars > 2 {
                let c2 = (r + 2) % vars;
                if c2 != c0 && c2 != c1 {
                    entries.push((c2, self.signed_log_coeff(0, 2)));
                }
            }
            entries.sort_by_key(|&(col, _)| col);
            let rhs = self.signed_log_coeff(1, 6);
            let bounds = match self.rng.next_bounded(3) {
                0 => Self::interval(Endpoint::Unbounded, Endpoint::Finite(rhs)),
                1 => Self::interval(Endpoint::Finite(rhs), Endpoint::Unbounded),
                _ => Self::interval(Endpoint::Finite(rhs), Endpoint::Finite(rhs)),
            };
            matrix_rows.push(RawRow { entries, bounds });
        }
        RawLpSpec {
            sense,
            obj_offset: 0,
            obj,
            var_bounds,
            rows: matrix_rows,
        }
    }

    fn gen_mixed_bounds(&mut self, rows: usize, vars: usize) -> RawLpSpec {
        let sense = self.pick_sense();
        let obj = (0..vars).map(|_| self.signed_log_coeff(0, 4)).collect();
        let var_bounds = (0..vars)
            .map(|_| match self.rng.next_bounded(5) {
                0 => Self::interval(Endpoint::Unbounded, Endpoint::Unbounded),
                1 => Self::interval(Endpoint::Finite(0), Endpoint::Unbounded),
                2 => {
                    let lo = -self.log_mag(0, 2);
                    let hi = lo.saturating_add(self.log_mag(0, 3));
                    Self::interval(Endpoint::Finite(lo), Endpoint::Finite(hi))
                }
                _ => self.bounded_nonneg_interval(1, 500),
            })
            .collect();
        let matrix_rows = (0..rows)
            .map(|_| {
                let entries = self.sparse_row_entries(vars, 1, vars.min(5), 0, 4);
                let lo = self.signed_log_coeff(0, 4);
                let bounds = match self.rng.next_bounded(4) {
                    0 => Self::interval(Endpoint::Finite(lo), Endpoint::Finite(lo)),
                    1 => {
                        let span = self.log_mag(0, 3);
                        Self::interval(
                            Endpoint::Finite(lo),
                            Endpoint::Finite(lo.saturating_add(span)),
                        )
                    }
                    2 => Self::interval(Endpoint::Finite(lo), Endpoint::Unbounded),
                    _ => Self::interval(Endpoint::Unbounded, Endpoint::Finite(lo)),
                };
                RawRow { entries, bounds }
            })
            .collect();
        RawLpSpec {
            sense,
            obj_offset: self.signed_log_coeff(0, 2),
            obj,
            var_bounds,
            rows: matrix_rows,
        }
    }

    fn pick_sense(&mut self) -> ObjSense {
        if self.rng.next_bounded(2) == 0 {
            ObjSense::Minimize
        } else {
            ObjSense::Maximize
        }
    }

    fn log_mag(&mut self, min_exp: u32, max_exp: u32) -> i64 {
        let span = max_exp.saturating_sub(min_exp);
        let exp = min_exp.saturating_add(self.rng.next_u32() % (span + 1));
        let base = 10_i64.saturating_pow(exp);
        let mult = 1_i64.saturating_add(i64::from(self.rng.next_u32() % 9));
        base.saturating_mul(mult).clamp(1, 1_000_000_000)
    }

    fn signed_log_coeff(&mut self, min_exp: u32, max_exp: u32) -> i64 {
        let mag = self.log_mag(min_exp, max_exp);
        if self.rng.next_bounded(2) == 0 {
            mag
        } else {
            -mag
        }
    }

    fn sparse_row_entries(
        &mut self,
        vars: usize,
        min_nnz: usize,
        max_nnz: usize,
        min_exp: u32,
        max_exp: u32,
    ) -> Vec<(usize, i64)> {
        let lo = min_nnz.min(vars);
        let hi = max_nnz.max(lo).min(vars);
        let target = lo + self.rng.next_index(hi - lo + 1);
        let mut chosen = BTreeSet::new();
        while chosen.len() < target {
            chosen.insert(self.rng.next_index(vars));
        }
        chosen
            .into_iter()
            .map(|col| (col, self.signed_log_coeff(min_exp, max_exp)))
            .collect()
    }

    fn bounded_nonneg_interval(&mut self, min_hi: i64, max_hi: i64) -> Interval<i64> {
        let hi = min_hi.saturating_add(self.bounded_offset(max_hi.saturating_sub(min_hi)));
        Self::interval(Endpoint::Finite(0), Endpoint::Finite(hi))
    }

    fn row_interval(&mut self, min_mag: i64, max_mag: i64) -> Interval<i64> {
        let mag = min_mag.saturating_add(self.bounded_offset(max_mag.saturating_sub(min_mag)));
        let rhs = if self.rng.next_bounded(2) == 0 {
            mag
        } else {
            -mag
        };
        match self.rng.next_bounded(3) {
            0 => Self::interval(Endpoint::Unbounded, Endpoint::Finite(rhs)),
            1 => Self::interval(Endpoint::Finite(rhs), Endpoint::Unbounded),
            _ => Self::interval(Endpoint::Finite(rhs), Endpoint::Finite(rhs)),
        }
    }

    fn bounded_offset(&mut self, span: i64) -> i64 {
        if span <= 1 {
            return 0;
        }
        let max_u64 = span.unsigned_abs();
        let raw = self.rng.next_bounded(max_u64);
        let [b0, b1, b2, b3, b4, b5, b6, b7] = raw.to_le_bytes();
        // `raw < span <= i64::MAX`, so the sign bit of `b7` is always clear.
        i64::from_le_bytes([b0, b1, b2, b3, b4, b5, b6, b7 & 0x7F])
    }

    fn interval(lower: Endpoint<i64>, upper: Endpoint<i64>) -> Interval<i64> {
        match Interval::new(lower, upper) {
            Ok(interval) => interval,
            Err(_) => Interval::point(0),
        }
    }
}
