//! Safe certified reduced-cost bound tightening table and global fixings.

use num_traits::{Signed as _, ToPrimitive as _};

use milp_core::domain;
use milp_core::model::{column, level, problem};
use milp_core::space::validity;
use milp_exact::number;
use milp_lp::node as lp_node;

use crate::node::state;

/// Globally valid bound fixing shared across workers and restart generations.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GlobalFixing {
    /// Target column identifier in working coordinates.
    pub column: column::Id,
    /// Tightened bound side.
    pub side: domain::Side,
    /// Exact integer bound value.
    pub value: i64,
    /// Validity scope justifying this fixing.
    pub validity: validity::Validity,
}

impl GlobalFixing {
    /// Creates a global bound fixing.
    #[must_use]
    pub const fn new(
        column: column::Id,
        side: domain::Side,
        value: i64,
        validity: validity::Validity,
    ) -> Self {
        Self {
            column,
            side,
            value,
            validity,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RootReducedCostEntry {
    column: column::Id,
    abs_rc: number::Rational,
    anchor_side: domain::Side,
    anchor_value: i64,
    opposite_bound: i64,
}

/// Exact rational root reduced-cost table for sound global variable fixing whenever an
/// incumbent improves.
///
/// Stores only integer variables anchored at a finite bound with a non-zero proven dyadic reduced
/// cost under unrounded `raw_lp_lb = safe_bound + objective_offset`.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct SafeReducedCostTable {
    raw_lp_lb: number::Rational,
    cutoff_config: state::LevelCutoffConfig,
    basis_validity: validity::Validity,
    entries: Vec<RootReducedCostEntry>,
}

impl SafeReducedCostTable {
    /// Captures exact anchored integer reduced costs from a root LP optimal outcome.
    #[must_use]
    pub fn from_root_outcome(
        active_level: level::Id,
        problem: &problem::MipProblem,
        cutoff_config: state::LevelCutoffConfig,
        basis_validity: validity::Validity,
        safe_bound: &number::Rational,
        reduced_costs: &[lp_node::SafeReducedCost],
        existing_fixings: &[GlobalFixing],
    ) -> Option<Self> {
        if reduced_costs.is_empty() {
            return None;
        }
        let n_cols = problem.columns().len();
        let mut cur_lo: Vec<i64> = problem
            .columns()
            .iter()
            .map(|(_, c)| c.bounds().lower())
            .collect();
        let mut cur_hi: Vec<i64> = problem
            .columns()
            .iter()
            .map(|(_, c)| c.bounds().upper())
            .collect();
        for fx in existing_fixings {
            if !fx.validity.reach().holds_at(active_level)
                || fx.validity.region() != validity::Region::Global
            {
                continue;
            }
            let idx = fx.column.slot();
            if idx < n_cols {
                match fx.side {
                    domain::Side::Lower => {
                        if let Some(slot) = cur_lo.get_mut(idx) {
                            *slot = (*slot).max(fx.value);
                        }
                    }
                    domain::Side::Upper => {
                        if let Some(slot) = cur_hi.get_mut(idx) {
                            *slot = (*slot).min(fx.value);
                        }
                    }
                }
            }
        }

        let mut entries = Vec::with_capacity(reduced_costs.len());
        for src in reduced_costs {
            let Some(col) = problem.columns().get(src.column) else {
                continue;
            };
            if col.integrality() != column::Integrality::Integer {
                continue;
            }
            let idx = src.column.slot();
            let lo = cur_lo.get(idx).copied().unwrap_or(col.bounds().lower());
            let hi = cur_hi.get(idx).copied().unwrap_or(col.bounds().upper());
            if lo >= hi {
                continue;
            }
            let rc_br = src.reduced_cost.to_big_rational();
            if rc_br.is_positive() {
                if col.lower().finite().is_some() {
                    entries.push(RootReducedCostEntry {
                        column: src.column,
                        abs_rc: src.reduced_cost.clone(),
                        anchor_side: domain::Side::Lower,
                        anchor_value: lo,
                        opposite_bound: hi,
                    });
                }
            } else if rc_br.is_negative() && col.upper().finite().is_some() {
                entries.push(RootReducedCostEntry {
                    column: src.column,
                    abs_rc: number::Rational::from_big(-rc_br),
                    anchor_side: domain::Side::Upper,
                    anchor_value: hi,
                    opposite_bound: lo,
                });
            }
        }

        if entries.is_empty() {
            return None;
        }
        let raw_lp_lb = safe_bound.clone() + number::Rational::from(cutoff_config.objective_offset);

        Some(Self {
            raw_lp_lb,
            cutoff_config,
            basis_validity,
            entries,
        })
    }

    /// Returns the unrounded exact root LP lower bound (including level objective offset).
    #[must_use]
    pub const fn raw_lp_lb(&self) -> &number::Rational {
        &self.raw_lp_lb
    }

    /// Returns exact `(column, side, value)` bound fixings valid across the optimal face whenever
    /// `incumbent <= raw_lp_lb` and the table's basis and cutoff validity scopes overlap.
    ///
    /// Independent of mutable `opposite_bound` tightening cursors mutated by [`Self::derive_fixings`].
    #[must_use]
    pub fn exact_zero_gap_fixings(
        &self,
        incumbent: &number::Rational,
    ) -> Vec<(column::Id, domain::Side, i64)> {
        if self
            .basis_validity
            .join(self.cutoff_config.at_cutoff_validity)
            .is_none()
            || incumbent > &self.raw_lp_lb
        {
            return Vec::new();
        }

        self.entries
            .iter()
            .map(|entry| (entry.column, entry.anchor_side.other(), entry.anchor_value))
            .collect()
    }

    /// Returns exact `(column, side, value)` bound tightenings valid across every optimal-face
    /// point with objective `<= incumbent` (`k_max = floor(max(0, incumbent - raw_lp_lb) / abs_rc)`),
    /// without subtracting 1 under [`level::Position::Earlier`] so optimal ties are preserved.
    ///
    /// When `abs_rc > max(0, incumbent - raw_lp_lb)` (`k_max == 0`), the opposite bound tightens
    /// all the way to `anchor_value`, fixing the variable across the entire optimal face.
    #[must_use]
    pub fn exact_optimal_face_fixings(
        &self,
        incumbent: &number::Rational,
    ) -> Vec<(column::Id, domain::Side, i64)> {
        if self
            .basis_validity
            .join(self.cutoff_config.at_cutoff_validity)
            .is_none()
        {
            return Vec::new();
        }

        let gap = incumbent.clone() - self.raw_lp_lb.clone();
        let gap_br = gap.to_big_rational();
        let non_pos_gap = !gap_br.is_positive();
        let max_span = i128::from(domain::Bounds::LIMIT).saturating_mul(2);
        let mut out = Vec::with_capacity(self.entries.len());

        for entry in &self.entries {
            let k_max = if non_pos_gap {
                0_i128
            } else {
                let ratio = &gap_br / entry.abs_rc.to_big_rational();
                let floored = ratio.floor().numer().clone();
                let Some(k) = floored.to_i128() else {
                    continue;
                };
                if k > max_span {
                    continue;
                }
                k.max(0)
            };

            let target = match entry.anchor_side {
                domain::Side::Lower => i128::from(entry.anchor_value).checked_add(k_max),
                domain::Side::Upper => i128::from(entry.anchor_value).checked_sub(k_max),
            };
            if let Some(bound_128) = target
                && domain::Bounds::admits(bound_128)
                && let Ok(bound_i64) = i64::try_from(bound_128)
            {
                out.push((entry.column, entry.anchor_side.other(), bound_i64));
            }
        }

        out
    }

    /// Derives exact sound [`GlobalFixing`]s against `incumbent`, monotonically tightening
    /// opposite bounds stored in `self` so repeated calls never emit duplicate fixings.
    pub fn derive_fixings(&mut self, incumbent: &number::Rational) -> Vec<GlobalFixing> {
        let Some(validity) = self
            .basis_validity
            .join(self.cutoff_config.at_cutoff_validity)
        else {
            return Vec::new();
        };

        let gap = incumbent.clone() - self.raw_lp_lb.clone();
        let gap_br = gap.to_big_rational();
        let non_pos_gap = !gap_br.is_positive();
        let mut derived = Vec::new();

        for entry in &mut self.entries {
            if entry.anchor_side == domain::Side::Lower
                && entry.opposite_bound <= entry.anchor_value
                || entry.anchor_side == domain::Side::Upper
                    && entry.opposite_bound >= entry.anchor_value
            {
                continue;
            }

            let Some(k_max) = (if non_pos_gap {
                Some(0_i128)
            } else {
                let ratio = &gap_br / entry.abs_rc.to_big_rational();
                let denom = ratio.denom();
                let eff_numer = match self.cutoff_config.position {
                    level::Position::Earlier => ratio.numer() - 1,
                    level::Position::Last => ratio.numer().clone(),
                };
                let (q, r) = (&eff_numer / denom, &eff_numer % denom);
                let floored = if r.is_negative() { q - 1 } else { q };
                floored.to_i128().map(|k| k.max(0))
            }) else {
                continue;
            };

            match entry.anchor_side {
                domain::Side::Lower => {
                    let Some(new_hi_128) = i128::from(entry.anchor_value).checked_add(k_max) else {
                        continue;
                    };
                    if new_hi_128 < i128::from(entry.opposite_bound)
                        && let Ok(new_hi) = i64::try_from(new_hi_128)
                        && new_hi >= entry.anchor_value
                    {
                        entry.opposite_bound = new_hi;
                        derived.push(GlobalFixing::new(
                            entry.column,
                            domain::Side::Upper,
                            new_hi,
                            validity,
                        ));
                    }
                }
                domain::Side::Upper => {
                    let Some(new_lo_128) = i128::from(entry.anchor_value).checked_sub(k_max) else {
                        continue;
                    };
                    if new_lo_128 > i128::from(entry.opposite_bound)
                        && let Ok(new_lo) = i64::try_from(new_lo_128)
                        && new_lo <= entry.anchor_value
                    {
                        entry.opposite_bound = new_lo;
                        derived.push(GlobalFixing::new(
                            entry.column,
                            domain::Side::Lower,
                            new_lo,
                            validity,
                        ));
                    }
                }
            }
        }

        derived
    }
}
