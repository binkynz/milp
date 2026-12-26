//! Exact `i128` row arithmetic, activity spans, implied bounds, GCD scaling, and coefficient tightening.
//!
//! # References
//!
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, and Dieter
//!   Weninger (2020). Presolve reductions in mixed integer programming. INFORMS
//!   Journal on Computing 32(2):473-506.
//! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed
//!   integer programming problems. ORSA Journal on Computing 6(4):445-454.

mod row;

use milp_core::{domain, util};
use milp_model::policy;

pub use self::row::{ColumnDomains, ImpliedBound, RowMath, ScaleResult, SideBound};

/// Side boundedness tracking open lower/upper infinity counts on columns and spans.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Open {
    /// Column lower bound is free (infinite `-oo`).
    pub lower_open: bool,
    /// Column upper bound is free (infinite `+oo`).
    pub upper_open: bool,
}

impl Open {
    /// Returns both lower and upper endpoints bounded finitely.
    #[must_use]
    pub const fn both_bounded(self) -> bool {
        !self.lower_open && !self.upper_open
    }

    /// Returns whether lower endpoint is open (`-oo`).
    #[must_use]
    pub const fn is_lower_open(self) -> bool {
        self.lower_open
    }

    /// Returns whether upper endpoint is open (`+oo`).
    #[must_use]
    pub const fn is_upper_open(self) -> bool {
        self.upper_open
    }
}

/// Exact row activity interval `[least, most]` together with open-infinity counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    /// Minimum reachable activity computed from finite bounded contributions.
    pub least: i128,
    /// Maximum reachable activity computed from finite bounded contributions.
    pub most: i128,
    /// Count of terms contributing `-oo` to `least`.
    pub open_least: usize,
    /// Count of terms contributing `+oo` to `most`.
    pub open_most: usize,
}

impl Span {
    /// Computes exact `(least, most)` and open-infinity counts over `terms`.
    #[must_use]
    pub fn over(terms: &[(u32, i64)], boxes: &[domain::Bounds], opens: &[Open]) -> Option<Self> {
        let mut least = 0_i128;
        let mut most = 0_i128;
        let mut open_least = 0_usize;
        let mut open_most = 0_usize;

        for &(slot, a) in terms {
            if a == 0 {
                continue;
            }
            let idx = usize::try_from(slot).ok()?;
            let bounds = *boxes.get(idx)?;
            let open = *opens.get(idx)?;
            let coeff = i128::from(a);

            if a > 0 {
                if open.lower_open {
                    open_least = open_least.saturating_add(1);
                } else {
                    least = least.checked_add(coeff.checked_mul(i128::from(bounds.lower()))?)?;
                }
                if open.upper_open {
                    open_most = open_most.saturating_add(1);
                } else {
                    most = most.checked_add(coeff.checked_mul(i128::from(bounds.upper()))?)?;
                }
            } else {
                if open.upper_open {
                    open_least = open_least.saturating_add(1);
                } else {
                    least = least.checked_add(coeff.checked_mul(i128::from(bounds.upper()))?)?;
                }
                if open.lower_open {
                    open_most = open_most.saturating_add(1);
                } else {
                    most = most.checked_add(coeff.checked_mul(i128::from(bounds.lower()))?)?;
                }
            }
        }

        Some(Self {
            least,
            most,
            open_least,
            open_most,
        })
    }

    /// Updates `self` in `O(1)` when a single term's coefficient changes from `old_a` to `new_a`.
    ///
    /// Supports half-open columns whenever `old_a` and `new_a` share the same non-zero sign
    /// (so open-infinity counts never change), updating only the closed endpoint(s). Returns
    /// `false` if open counts would change or `i128` overflows.
    #[must_use]
    pub fn adjust_term_coeff(
        &mut self,
        old_a: i64,
        new_a: i64,
        bounds: domain::Bounds,
        open: Open,
    ) -> bool {
        let same_nonzero_sign = (old_a > 0 && new_a > 0) || (old_a < 0 && new_a < 0);
        if !open.both_bounded() && !same_nonzero_sign {
            return false;
        }
        let lo = i128::from(bounds.lower());
        let hi = i128::from(bounds.upper());
        let old_c = i128::from(old_a);
        let new_c = i128::from(new_a);

        let (old_min_open, old_min_end, old_max_open, old_max_end) = if old_a >= 0 {
            (open.lower_open, lo, open.upper_open, hi)
        } else {
            (open.upper_open, hi, open.lower_open, lo)
        };
        let (new_min_open, new_min_end, new_max_open, new_max_end) = if new_a >= 0 {
            (open.lower_open, lo, open.upper_open, hi)
        } else {
            (open.upper_open, hi, open.lower_open, lo)
        };

        let next_least = if !old_min_open && !new_min_open {
            let (Some(old_min), Some(new_min)) = (
                old_c.checked_mul(old_min_end),
                new_c.checked_mul(new_min_end),
            ) else {
                return false;
            };
            let Some(v) = self
                .least
                .checked_sub(old_min)
                .and_then(|x| x.checked_add(new_min))
            else {
                return false;
            };
            v
        } else if old_min_open && new_min_open {
            self.least
        } else {
            return false;
        };

        let next_most = if !old_max_open && !new_max_open {
            let (Some(old_max), Some(new_max)) = (
                old_c.checked_mul(old_max_end),
                new_c.checked_mul(new_max_end),
            ) else {
                return false;
            };
            let Some(v) = self
                .most
                .checked_sub(old_max)
                .and_then(|x| x.checked_add(new_max))
            else {
                return false;
            };
            v
        } else if old_max_open && new_max_open {
            self.most
        } else {
            return false;
        };

        self.least = next_least;
        self.most = next_most;
        true
    }

    /// Removes one term's exact contribution (`coeff`, `bounds`, `open`) from `self` in `O(1)`.
    ///
    /// Returns `None` if removing the term would underflow open counts or overflow `i128`.
    #[must_use]
    pub fn without_term(&self, coeff: i64, bounds: domain::Bounds, open: Open) -> Option<Self> {
        if coeff == 0 {
            return Some(*self);
        }
        let c = i128::from(coeff);
        let (min_open, min_val, max_open, max_val) = if coeff > 0 {
            (
                open.lower_open,
                (!open.lower_open).then(|| c.checked_mul(i128::from(bounds.lower()))),
                open.upper_open,
                (!open.upper_open).then(|| c.checked_mul(i128::from(bounds.upper()))),
            )
        } else {
            (
                open.upper_open,
                (!open.upper_open).then(|| c.checked_mul(i128::from(bounds.upper()))),
                open.lower_open,
                (!open.lower_open).then(|| c.checked_mul(i128::from(bounds.lower()))),
            )
        };
        let open_least = if min_open {
            self.open_least.checked_sub(1)?
        } else {
            self.open_least
        };
        let open_most = if max_open {
            self.open_most.checked_sub(1)?
        } else {
            self.open_most
        };
        let least = if let Some(v_opt) = min_val {
            self.least.checked_sub(v_opt?)?
        } else {
            self.least
        };
        let most = if let Some(v_opt) = max_val {
            self.most.checked_sub(v_opt?)?
        } else {
            self.most
        };

        Some(Self {
            least,
            most,
            open_least,
            open_most,
        })
    }

    /// Adds the contributions of disjoint terms, or returns `None` on `i128` overflow.
    #[must_use]
    pub fn plus(self, other: Self) -> Option<Self> {
        Some(Self {
            least: self.least.checked_add(other.least)?,
            most: self.most.checked_add(other.most)?,
            open_least: self.open_least.checked_add(other.open_least)?,
            open_most: self.open_most.checked_add(other.open_most)?,
        })
    }

    /// Returns `(open_least, open_most)` pair.
    #[must_use]
    pub const fn open(self) -> (usize, usize) {
        (self.open_least, self.open_most)
    }

    /// Returns true if current domain bounds violate `[lower, upper]`.
    #[must_use]
    pub fn is_infeasible(self, lower: Option<i128>, upper: Option<i128>) -> bool {
        if let Some(lo) = lower
            && self.open_most == 0
            && self.most < lo
        {
            return true;
        }
        if let Some(hi) = upper
            && self.open_least == 0
            && self.least > hi
        {
            return true;
        }

        false
    }

    /// Returns true if EVERY assignment in the active column box satisfies `[lower, upper]`.
    #[must_use]
    pub fn always_satisfied(self, lower: Option<i128>, upper: Option<i128>) -> bool {
        let lower_ok = match lower {
            Some(lo) => self.open_least == 0 && self.least >= lo,
            None => true,
        };
        let upper_ok = match upper {
            Some(hi) => self.open_most == 0 && self.most <= hi,
            None => true,
        };

        lower_ok && upper_ok
    }
}

/// Checks whether `value` fits within solver row side bounds.
#[must_use]
pub fn side_fits(value: i128) -> bool {
    i64::try_from(value)
        .is_ok_and(|side| side.unsigned_abs() <= domain::Bounds::LIMIT.unsigned_abs())
}

/// Sublinear nonzeros work-scaling anchor shared between presolve rounds and probing budgets.
#[must_use]
pub(crate) fn effective_presolve_nnz(live_nnz: usize) -> u64 {
    const SATURATION_NNZ: u64 = 24_576;
    const SUBLINEAR_SLOPE: u64 = 64;

    let nnz = u64::try_from(live_nnz.max(1)).unwrap_or(1);
    if nnz <= SATURATION_NNZ {
        return nnz;
    }
    let tail = util::integer_sqrt(nnz).saturating_sub(util::integer_sqrt(SATURATION_NNZ));

    SATURATION_NNZ.saturating_add(tail.saturating_mul(SUBLINEAR_SLOPE))
}

/// Sublinear nonzeros work-scaling anchor shared between presolve rounds and pass budgets.
#[must_use]
pub(crate) fn presolve_work_base(live_nnz: usize) -> u64 {
    effective_presolve_nnz(live_nnz)
}

/// Work units granted to probing and cover passes on any model, however small.
pub(crate) const PROBING_ADDITIVE_FLOOR_WU: u64 = 4_096;

/// Additive-floor plus sublinear work-unit budget for probing and cover passes.
#[must_use]
pub(crate) fn probing_work_budget_wu(
    live_nnz: usize,
    unfixed_bins: usize,
    effort_factor: u64,
) -> u64 {
    const PROBING_WU_PER_NNZ: u64 = 1;
    const PROBING_WU_PER_BIN: u64 = 2;

    let eff = effort_factor.max(1);
    let nnz_term = effective_presolve_nnz(live_nnz).saturating_mul(PROBING_WU_PER_NNZ);
    let bin_term = if unfixed_bins == 0 {
        0
    } else {
        effective_presolve_nnz(unfixed_bins).saturating_mul(PROBING_WU_PER_BIN)
    };
    let scaled = nnz_term.saturating_add(bin_term).saturating_mul(eff) / 16;

    PROBING_ADDITIVE_FLOOR_WU.saturating_add(scaled)
}

/// Non-decaying cumulative plus recent-window ROI pacing check (`spent_wu <= base_wu + yield_credit_wu`).
///
/// Bypasses ROI throttling when `probing_roi` is [`policy::Switch::Off`]. When active, permits
/// spending up to `base_wu + yield_credit_wu` without decaying early gains as attempts grow, while
/// stopping extended fruitless tails once `spent_wu - last_yield_wu` exceeds the recent window.
#[must_use]
pub(crate) fn roi_budget_allows(
    spent_wu: u64,
    base_wu: u64,
    yield_credit_wu: u64,
    last_yield_wu: u64,
    probing_roi: policy::Switch,
) -> bool {
    if probing_roi.is_off() {
        return true;
    }

    let allowed_wu = base_wu.saturating_add(yield_credit_wu);
    if spent_wu > allowed_wu {
        return false;
    }

    let tail_cap_wu = if yield_credit_wu == 0 {
        base_wu
    } else {
        base_wu.saturating_mul(2)
    };
    spent_wu.saturating_sub(last_yield_wu) <= tail_cap_wu
}

#[cfg(test)]
mod tests {
    use milp_core::{domain, problem};
    use milp_model::policy;

    use crate::math;

    #[test]
    fn outer_vs_inner_rounding_respects_integrality_and_sign() {
        assert_eq!(
            math::RowMath::round_implied_div(
                5,
                2,
                problem::column::Integrality::Integer,
                domain::Side::Upper
            ),
            Some(2)
        );
        assert_eq!(
            math::RowMath::round_implied_div(
                5,
                2,
                problem::column::Integrality::Continuous,
                domain::Side::Upper
            ),
            Some(3)
        );
        assert_eq!(
            math::RowMath::round_implied_div(
                5,
                2,
                problem::column::Integrality::Integer,
                domain::Side::Lower
            ),
            Some(3)
        );
        assert_eq!(
            math::RowMath::round_implied_div(
                5,
                2,
                problem::column::Integrality::Continuous,
                domain::Side::Lower
            ),
            Some(2)
        );
        assert_eq!(
            math::RowMath::round_implied_div(
                -3,
                -2,
                problem::column::Integrality::Continuous,
                domain::Side::Lower
            ),
            Some(1)
        );
        assert_eq!(
            math::RowMath::round_implied_div(
                -3,
                -2,
                problem::column::Integrality::Continuous,
                domain::Side::Upper
            ),
            Some(2)
        );
    }

    #[test]
    fn collect_implied_bounds_tightens_continuous_outer_and_binary_vub() {
        let boxes = vec![
            domain::Bounds::new(0, 100).unwrap(),
            domain::Bounds::new(0, 10).unwrap(),
            domain::Bounds::new(0, 1).unwrap(),
        ];
        let opens = vec![math::Open::default(); 3];
        let kinds = vec![
            problem::column::Integrality::Continuous,
            problem::column::Integrality::Integer,
            problem::column::Integrality::Integer,
        ];
        let cols = math::ColumnDomains {
            boxes: &boxes,
            opens: &opens,
            kinds: &kinds,
        };
        let mut out = Vec::new();

        // 2*x0 + x1 >= 3 with x1 <= 1 => 2*x0 >= 2 (if x1=1) -> x0 >= 1;
        // 2*x0 <= 3 (if x1=0 and upper=3) -> x0 <= ceil(3/2) = 2 (preserves x0 = 1.5).
        let terms_a = vec![(0_u32, 2_i64), (1_u32, 1_i64)];
        let boxes_tight_x1 = vec![
            domain::Bounds::new(0, 100).unwrap(),
            domain::Bounds::new(0, 1).unwrap(),
            domain::Bounds::new(0, 1).unwrap(),
        ];
        let cols_a = math::ColumnDomains {
            boxes: &boxes_tight_x1,
            opens: &opens,
            kinds: &kinds,
        };
        let span_a = math::Span::over(&terms_a, &boxes_tight_x1, &opens).unwrap();
        math::RowMath::collect_implied_bounds(&terms_a, Some(3), Some(3), span_a, cols_a, &mut out);
        assert!(out.contains(&math::ImpliedBound {
            col: 0,
            side: domain::Side::Lower,
            value: 1,
        }));
        assert!(out.contains(&math::ImpliedBound {
            col: 0,
            side: domain::Side::Upper,
            value: 2,
        }));

        // Once continuous x0 has lower >= 1, VUB row `x0 - 3049*y <= 0` forces y >= 1.
        let boxes_vub = vec![
            domain::Bounds::new(1, 100).unwrap(),
            domain::Bounds::new(0, 10).unwrap(),
            domain::Bounds::new(0, 1).unwrap(),
        ];
        let cols_vub = math::ColumnDomains {
            boxes: &boxes_vub,
            opens: &opens,
            kinds: &kinds,
        };
        let vub_terms = vec![(0_u32, 1_i64), (2_u32, -3049_i64)];
        let span_vub = math::Span::over(&vub_terms, &boxes_vub, &opens).unwrap();
        math::RowMath::collect_implied_bounds(
            &vub_terms,
            None,
            Some(0),
            span_vub,
            cols_vub,
            &mut out,
        );
        assert!(out.contains(&math::ImpliedBound {
            col: 2,
            side: domain::Side::Lower,
            value: 1,
        }));
        let _ = cols;
    }

    #[test]
    fn sublinear_presolve_and_probing_budgets_scale_smoothly_without_cliffs() {
        let nnz_ladder = [100_usize, 1_000, 10_000, 24_576, 24_577, 100_000, 500_000];
        let mut prev_base = 0_u64;
        let mut prev_probe = 0_u64;
        for &nnz in &nnz_ladder {
            let base = math::presolve_work_base(nnz);
            let bins = (nnz / 10).max(1);
            let probe = math::probing_work_budget_wu(nnz, bins, 16);
            assert!(base >= prev_base, "monotone base at nnz={nnz}");
            assert!(probe >= prev_probe, "monotone probe at nnz={nnz}");
            assert!(probe >= 4_096, "additive floor at nnz={nnz}");
            prev_base = base;
            prev_probe = probe;
        }

        // Exact linearity up to the knee and smooth continuity right across the knee.
        assert_eq!(math::presolve_work_base(100), 100);
        assert_eq!(math::presolve_work_base(10_000), 10_000);
        assert_eq!(math::presolve_work_base(24_576), 24_576);
        assert_eq!(math::presolve_work_base(24_577), 24_576);

        // Sublinear taper at 500_000 nnz and 48k binary columns (orders of magnitude below linear).
        let big_base = math::presolve_work_base(500_000);
        assert!(
            big_base < 80_000 && big_base > 40_000,
            "expected smooth sublinear base at 500k nnz, got {big_base}"
        );
        let big_probe = math::probing_work_budget_wu(500_000, 48_417, 16);
        assert!(
            big_probe < 150_000 && big_probe > 60_000,
            "expected tapered probing budget at 500k nnz / 48k bins, got {big_probe}"
        );
        assert_eq!(math::probing_work_budget_wu(100, 0, 16), 4_096 + 100);
    }

    #[test]
    fn roi_budget_allows_non_decaying_and_off_bypass_ladder() {
        for &base_wu in &[1_024_u64, 4_096, 16_384] {
            // Switch::Off always bypasses ROI throttling without a 0.75x haircut.
            for &spent in &[0_u64, base_wu, base_wu * 2, base_wu * 10] {
                assert!(math::roi_budget_allows(
                    spent,
                    base_wu,
                    0,
                    0,
                    policy::Switch::Off
                ));
            }

            // Switch::On allows the full 1.0x base budget with zero yield, then stops smoothly.
            assert!(math::roi_budget_allows(
                base_wu,
                base_wu,
                0,
                0,
                policy::Switch::On
            ));
            assert!(!math::roi_budget_allows(
                base_wu + 1,
                base_wu,
                0,
                0,
                policy::Switch::On
            ));

            // Earned yield credit never decays retroactively, while extended fruitless tails
            // still stop cleanly once `spent - last_yield_wu > 2 * base_wu`.
            let credit = base_wu * 4;
            let last_yield = base_wu;
            assert!(math::roi_budget_allows(
                last_yield + base_wu * 2,
                base_wu,
                credit,
                last_yield,
                policy::Switch::On
            ));
            assert!(!math::roi_budget_allows(
                last_yield + base_wu * 2 + 1,
                base_wu,
                credit,
                last_yield,
                policy::Switch::On
            ));
        }
    }
}
