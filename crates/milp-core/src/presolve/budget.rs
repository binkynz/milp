//! Unified deterministic work-budget and yield controller for primal and column presolve passes.
//!
//! Each pass starts with an `O(nnz)` base budget floored at `min_floor` and scales smoothly
//! upward toward `hard_multiplier * nnz` whenever its deterministic reduction yield per unit of
//! work remains at or above `min_yield_milli`, halting immediately once `min_samples` items have
//! been inspected with insufficient yield. Budgets depend exclusively on problem structure and
//! deterministic work ticks, preserving strict prefix determinism across solve budgets.
//!
//! # References
//!
//! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer programming problems. ORSA Journal on Computing 6(4):445-454.
//! - T. Achterberg, R. E. Bixby, Z. Gu, E. Rothberg, D. Weninger (2020). Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

/// Presolve pass family governed by a [`YieldController`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum PassKind {
    PrimalFixpoint,
    CliqueExtract,
    ImplicationGraph,
    Scc,
    Probe,
    CoefficientStrengthen,
    DoubletonSubstitute,
    ColumnStage,
}

impl PassKind {
    /// Returns the default deterministic effort specification for this pass family.
    pub(crate) const fn default_spec(self) -> EffortSpec {
        match self {
            PassKind::PrimalFixpoint => EffortSpec {
                min_floor: 4_096,
                nnz_multiplier: 4,
                hard_multiplier: 12,
                min_samples: 4,
                min_yield_milli: 1,
            },
            PassKind::CliqueExtract => EffortSpec {
                min_floor: 4_096,
                nnz_multiplier: 1,
                hard_multiplier: 2,
                min_samples: 32,
                min_yield_milli: 2,
            },
            PassKind::ImplicationGraph => EffortSpec {
                min_floor: 4_096,
                nnz_multiplier: 1,
                hard_multiplier: 2,
                min_samples: 32,
                min_yield_milli: 2,
            },
            PassKind::Scc => EffortSpec {
                min_floor: 2_048,
                nnz_multiplier: 1,
                hard_multiplier: 2,
                min_samples: 8,
                min_yield_milli: 2,
            },
            PassKind::Probe => EffortSpec {
                min_floor: 4_096,
                nnz_multiplier: 1,
                hard_multiplier: 4,
                min_samples: 16,
                min_yield_milli: 2,
            },
            PassKind::CoefficientStrengthen => EffortSpec {
                min_floor: 4_096,
                nnz_multiplier: 1,
                hard_multiplier: 2,
                min_samples: 16,
                min_yield_milli: 3,
            },
            PassKind::DoubletonSubstitute => EffortSpec {
                min_floor: 4_096,
                nnz_multiplier: 1,
                hard_multiplier: 4,
                min_samples: 32,
                min_yield_milli: 3,
            },
            PassKind::ColumnStage => EffortSpec {
                min_floor: 4_096,
                nnz_multiplier: 2,
                hard_multiplier: 6,
                min_samples: 256,
                min_yield_milli: 1,
            },
        }
    }
}

/// Deterministic effort parameters scaling a pass budget from problem nonzeros.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct EffortSpec {
    pub(crate) min_floor: u64,
    pub(crate) nnz_multiplier: u64,
    pub(crate) hard_multiplier: u64,
    pub(crate) min_samples: u64,
    pub(crate) min_yield_milli: u64,
}

/// Current continuation state returned by [`YieldController::status`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GateStatus {
    Warmup,
    Productive,
    YieldExhausted,
    BudgetExhausted,
}

impl GateStatus {
    /// Returns whether the pass may inspect another item.
    pub(crate) const fn allows_more(self) -> bool {
        matches!(self, GateStatus::Warmup | GateStatus::Productive)
    }
}

/// Weighted deterministic reduction event recorded on a [`YieldController`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReductionYield {
    Fix,
    Bound,
    Coefficient,
    RowElim,
    EdgeOrClique,
}

impl ReductionYield {
    /// Deterministic integer yield weight for this reduction category.
    pub(crate) const fn weight(self) -> u64 {
        match self {
            ReductionYield::Fix => 8,
            ReductionYield::Bound => 4,
            ReductionYield::Coefficient => 2,
            ReductionYield::RowElim => 6,
            ReductionYield::EdgeOrClique => 1,
        }
    }
}

const SATURATION_NNZ: u64 = 24_576;
const SUBLINEAR_SLOPE: u64 = 64;

fn integer_sqrt(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let mut lo = 1_u64;
    let mut hi = n.min(1_u64 << 32);
    while lo < hi {
        let mid = lo.saturating_add(hi.saturating_sub(lo).saturating_add(1) / 2);
        if mid.saturating_mul(mid) <= n {
            lo = mid;
        } else {
            hi = mid.saturating_sub(1);
        }
    }
    lo
}

fn effective_nonzeros(nonzeros: u64) -> u64 {
    let nnz = nonzeros.max(1);
    if nnz <= SATURATION_NNZ {
        return nnz;
    }
    let tail = integer_sqrt(nnz).saturating_sub(integer_sqrt(SATURATION_NNZ));

    SATURATION_NNZ.saturating_add(tail.saturating_mul(SUBLINEAR_SLOPE))
}

/// Deterministic complexity-metered budget and marginal-yield gate for a presolve pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct YieldController {
    #[cfg(test)]
    pass: PassKind,
    spec: EffortSpec,
    #[cfg(test)]
    nonzeros: u64,
    base_budget: u64,
    hard_budget: u64,
    work_spent: u64,
    items_inspected: u64,
    weighted_yield: u64,
}

impl YieldController {
    /// Creates a yield controller for `pass` sized from `nonzeros` using `pass.default_spec()`.
    pub(crate) fn new(pass: PassKind, nonzeros: u64) -> YieldController {
        YieldController::with_spec(pass, nonzeros, pass.default_spec())
    }

    /// Creates a yield controller for `pass` with an explicit [`EffortSpec`].
    pub(crate) fn with_spec(pass: PassKind, nonzeros: u64, spec: EffortSpec) -> YieldController {
        let nnz = nonzeros.max(1);
        let scaled = effective_nonzeros(nnz);
        let base_budget = spec
            .min_floor
            .max(scaled.saturating_mul(spec.nnz_multiplier));
        let hard_budget = base_budget.max(scaled.saturating_mul(spec.hard_multiplier));

        #[cfg(not(test))]
        let _ = pass;
        YieldController {
            #[cfg(test)]
            pass,
            spec,
            #[cfg(test)]
            nonzeros: nnz,
            base_budget,
            hard_budget,
            work_spent: 0,
            items_inspected: 0,
            weighted_yield: 0,
        }
    }

    /// Returns the pass kind governed by this controller.
    #[cfg(test)]
    pub(crate) fn pass(&self) -> PassKind {
        self.pass
    }

    /// Returns the `O(nnz)` base budget floored by `min_floor`.
    #[cfg(test)]
    pub(crate) fn base_budget(&self) -> u64 {
        self.base_budget
    }

    /// Returns the maximum hard work budget `max(base_budget, nnz * hard_multiplier)`.
    #[cfg(test)]
    pub(crate) fn hard_budget(&self) -> u64 {
        self.hard_budget
    }

    /// Returns the deterministic remaining hard-budget headroom for single-step guards.
    pub(crate) fn remaining_hard_budget(&self) -> u64 {
        self.hard_budget.saturating_sub(self.work_spent)
    }

    /// Returns total complexity ticks charged so far.
    #[cfg(test)]
    pub(crate) fn work_spent(&self) -> u64 {
        self.work_spent
    }

    /// Returns total candidate items inspected so far.
    #[cfg(test)]
    pub(crate) fn items_inspected(&self) -> u64 {
        self.items_inspected
    }

    /// Returns cumulative integer weighted yield observed so far.
    #[cfg(test)]
    pub(crate) fn weighted_yield(&self) -> u64 {
        self.weighted_yield
    }

    /// Records one inspected candidate item and charges `ticks` complexity work units.
    pub(crate) fn record_item(&mut self, ticks: u64) {
        self.items_inspected = self.items_inspected.saturating_add(1);
        self.work_spent = self.work_spent.saturating_add(ticks);
    }

    /// Charges additional `ticks` complexity work units without advancing `items_inspected`.
    pub(crate) fn charge_work(&mut self, ticks: u64) {
        self.work_spent = self.work_spent.saturating_add(ticks);
    }

    /// Records `count` reductions of kind `kind` into `weighted_yield`.
    pub(crate) fn record_yield(&mut self, kind: ReductionYield, count: u64) {
        let delta = count.saturating_mul(kind.weight());
        self.weighted_yield = self.weighted_yield.saturating_add(delta);
    }

    /// Evaluates whether the pass is still in warmup, productive, yield-exhausted, or at hard budget.
    pub(crate) fn status(&self) -> GateStatus {
        if self.work_spent >= self.hard_budget {
            return GateStatus::BudgetExhausted;
        }
        if self.items_inspected < self.spec.min_samples && self.work_spent < self.base_budget {
            return GateStatus::Warmup;
        }
        let effective = self.effective_budget_u128();
        if effective == 0 || u128::from(self.work_spent) >= effective {
            GateStatus::YieldExhausted
        } else {
            GateStatus::Productive
        }
    }

    /// Returns the current effective budget in ticks (for diagnostics and testing).
    #[cfg(test)]
    pub(crate) fn effective_budget(&self) -> u64 {
        u64::try_from(self.effective_budget_u128()).unwrap_or(self.hard_budget)
    }

    fn effective_budget_u128(&self) -> u128 {
        if self.weighted_yield == 0 {
            return 0;
        }
        let denom = self.work_spent.max(1);
        let rate_milli = u128::from(self.weighted_yield).saturating_mul(1_000) / u128::from(denom);
        let min_milli = u128::from(self.spec.min_yield_milli);
        if rate_milli < min_milli {
            return 0;
        }

        u128::from(self.base_budget)
            .saturating_mul(rate_milli)
            .checked_div(min_milli)
            .unwrap_or(u128::from(self.hard_budget))
            .clamp(u128::from(self.base_budget), u128::from(self.hard_budget))
    }

    /// Returns the problem nonzero count recorded on creation.
    #[cfg(test)]
    pub(crate) fn nonzeros(&self) -> u64 {
        self.nonzeros
    }
}

#[cfg(test)]
mod tests {
    use super::{EffortSpec, GateStatus, PassKind, ReductionYield, YieldController};

    #[test]
    fn yield_controller_warmup_and_zero_yield_halt() {
        let spec = EffortSpec {
            min_floor: 1_000,
            nnz_multiplier: 2,
            hard_multiplier: 10,
            min_samples: 8,
            min_yield_milli: 5,
        };
        let mut ctrl = YieldController::with_spec(PassKind::Probe, 500, spec);
        assert_eq!(ctrl.pass(), PassKind::Probe);
        assert_eq!(ctrl.nonzeros(), 500);
        assert_eq!(ctrl.base_budget(), 1_000);
        assert_eq!(ctrl.hard_budget(), 5_000);

        for _ in 0..7 {
            ctrl.record_item(50);
            assert_eq!(ctrl.status(), GateStatus::Warmup);
            assert!(ctrl.status().allows_more());
        }
        ctrl.record_item(50);
        assert_eq!(ctrl.items_inspected(), 8);
        assert_eq!(ctrl.work_spent(), 400);
        assert_eq!(ctrl.weighted_yield(), 0);
        assert_eq!(ctrl.status(), GateStatus::YieldExhausted);
        assert!(!ctrl.status().allows_more());
        assert_eq!(ctrl.effective_budget(), 0);
    }

    #[test]
    fn yield_controller_scales_smoothly_and_caps_at_hard_budget() {
        let spec = EffortSpec {
            min_floor: 1_000,
            nnz_multiplier: 2,
            hard_multiplier: 8,
            min_samples: 4,
            min_yield_milli: 10,
        };
        let mut ctrl = YieldController::with_spec(PassKind::CliqueExtract, 1_000, spec);
        assert_eq!(ctrl.base_budget(), 2_000);
        assert_eq!(ctrl.hard_budget(), 8_000);

        // 4 items * 100 ticks = 400 ticks; 1 fixing (8) + 1 bound (4) = 12 yield -> 30 milli.
        for _ in 0..4 {
            ctrl.record_item(100);
        }
        ctrl.record_yield(ReductionYield::Fix, 1);
        ctrl.record_yield(ReductionYield::Bound, 1);
        assert_eq!(ctrl.weighted_yield(), 12);
        // rate = 12 * 1000 / 400 = 30 milli = 3 * min_yield_milli -> effective = 3 * 2000 = 6000.
        assert_eq!(ctrl.effective_budget(), 6_000);
        assert_eq!(ctrl.status(), GateStatus::Productive);

        // Adding another row elimination pushes yield to 18 -> 45 milli -> clamped to hard 8000.
        ctrl.record_yield(ReductionYield::RowElim, 1);
        assert_eq!(ctrl.effective_budget(), 8_000);

        // Once work hits hard_budget, status becomes BudgetExhausted.
        ctrl.charge_work(7_600);
        assert_eq!(ctrl.work_spent(), 8_000);
        assert_eq!(ctrl.status(), GateStatus::BudgetExhausted);
    }

    #[test]
    fn yield_controller_halts_when_rate_falls_below_threshold() {
        let spec = EffortSpec {
            min_floor: 1_000,
            nnz_multiplier: 2,
            hard_multiplier: 8,
            min_samples: 4,
            min_yield_milli: 10,
        };
        let mut ctrl = YieldController::with_spec(PassKind::DoubletonSubstitute, 1_000, spec);
        for _ in 0..4 {
            ctrl.record_item(500);
        }
        ctrl.record_yield(ReductionYield::Coefficient, 2); // yield = 4, rate = 4*1000/2000 = 2 < 10
        assert_eq!(ctrl.status(), GateStatus::YieldExhausted);
    }

    #[test]
    fn yield_controller_scales_smoothly_and_sublinearly_on_large_nonzeros() {
        let small = YieldController::new(PassKind::CliqueExtract, 4_096);
        let medium = YieldController::new(PassKind::CliqueExtract, 8_192);
        let large = YieldController::new(PassKind::CliqueExtract, 100_000);
        let huge = YieldController::new(PassKind::CliqueExtract, 1_000_000);

        assert_eq!(small.base_budget(), 4_096);
        assert_eq!(medium.base_budget(), 8_192);
        assert!(large.base_budget() > medium.base_budget());
        assert!(huge.base_budget() > large.base_budget());
        assert!(huge.hard_budget() < 300_000);
    }
}
