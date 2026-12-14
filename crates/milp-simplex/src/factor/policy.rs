//! Refactorisation frequency policy.
//!
//! Amortised trigger from factor sizes, compared in integers so every route agrees; limit halved after singularity; threshold reset per solve.
//!
//! # References
//!
//! - Vašek Chvátal (1983). Linear Programming. W. H. Freeman, New York.

use crate::policy as simplex_policy;

// When the factor should be rebuilt and how strictly it pivots: the LU threshold of the next
// factorisation and the one the solve's routine refactorisations return to, the update count
// against its limit, the nonzeros right after factorisation that fill is measured by, and the
// work the amortised trigger weighs: the latest factorisation's, and the solves' since.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Policy {
    thresholds: Thresholds,
    window: UpdateWindow,
    amortised: AmortisedWork,
    #[cfg(test)]
    overrides: TestOverrides,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Reason {
    UpdateLimit,
    FillGrowth,
    Amortised,
    PivotMismatch,
    SmallDiagonal,
    Load,
    Cut,
    Backtrack,
    SolveError,
    HiddenSlope,
    PossiblyOptimal,
    PossiblyInfeasible,
}

// The result of asking for a lower update limit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Limit {
    Halved,
    Minimum,
}

// The result of asking for a stricter LU threshold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Threshold {
    Raised,
    Strictest,
}

impl Policy {
    pub(crate) fn new(trigger: simplex_policy::RefactorTrigger, rows: u32) -> Policy {
        Policy {
            thresholds: Thresholds {
                current: simplex_policy::LU_THRESHOLDS[0],
                base: simplex_policy::LU_THRESHOLDS[0],
                solve_errors: 0,
                factorisations: 0,
            },
            window: UpdateWindow {
                updates: 0,
                limit: trigger.limit(rows),
                factorised: 0,
                trigger,
            },
            amortised: AmortisedWork {
                cost: 0,
                verify_cost: 0,
                solves: 0,
                previous: 0,
            },
            #[cfg(test)]
            overrides: TestOverrides::default(),
        }
    }

    pub(crate) fn threshold(&self) -> f64 {
        self.thresholds.current
    }

    pub(crate) fn updates(&self) -> u32 {
        self.window.updates
    }

    #[cfg(test)]
    pub(crate) fn limit(&self) -> u32 {
        self.window.limit
    }

    #[cfg(test)]
    pub(crate) fn factorised(&self) -> usize {
        self.window.factorised
    }

    // Each solve climbs the LU thresholds and halves the update limit from the start: the
    // trouble that raised them belonged to the solve that met it. The limit follows the rows the
    // basis has now, which a cut may have added to.
    pub(crate) fn begin(&mut self, rows: u32) {
        self.thresholds = Thresholds {
            current: simplex_policy::LU_THRESHOLDS[0],
            base: simplex_policy::LU_THRESHOLDS[0],
            solve_errors: 0,
            factorisations: 0,
        };
        self.window.limit = self.window.trigger.limit(rows);
        #[cfg(test)]
        if let Some(forced) = self.overrides.forced {
            self.window.limit = forced;
        }
    }

    #[cfg(test)]
    pub(crate) fn force_limit(&mut self, limit: u32) {
        self.overrides.forced = Some(limit);
        self.window.limit = limit;
    }

    #[cfg(test)]
    pub(crate) fn force_amortised(&mut self) {
        self.overrides.eager = true;
    }

    // An engine rebuilt on fewer rows goes on with the old one's thresholds and update limit,
    // and a test's forced limit and trigger. Its count of updates and its account start with
    // the factorisation it is loaded with.
    pub(crate) fn carry(&mut self, old: &Policy) {
        self.thresholds = old.thresholds;
        self.window.limit = old.window.limit;
        #[cfg(test)]
        {
            self.overrides = old.overrides;
        }
    }

    // A routine refactorisation goes back to the solve's base threshold, dropping a raise that
    // was meant for one factorisation only.
    pub(crate) fn settle(&mut self) {
        self.thresholds.current = self.thresholds.base;
    }

    // After a singular refactorisation the factor is rebuilt twice as often, down to the floor.
    pub(crate) fn halve(&mut self) -> Limit {
        if self.window.limit <= simplex_policy::UPDATE_LIMIT_MIN {
            return Limit::Minimum;
        }

        self.window.limit = (self.window.limit / 2).max(simplex_policy::UPDATE_LIMIT_MIN);
        Limit::Halved
    }

    // A factorisation begins, and its cost is summed over the attempts its repairs take.
    pub(crate) fn rebuilding(&mut self) {
        self.amortised.cost = 0;
        self.amortised.verify_cost = 0;
    }

    pub(crate) fn set_verify_cost(&mut self, verify_cost: u64) {
        self.amortised.verify_cost = verify_cost;
    }

    pub(crate) fn restart(&mut self, nonzeros: usize, work: u64) {
        self.restart_with_verify(nonzeros, work, 0);
    }

    pub(crate) fn restart_with_verify(&mut self, nonzeros: usize, lu_work: u64, verify_work: u64) {
        self.thresholds.factorisations = self.thresholds.factorisations.saturating_add(1);
        self.window.updates = 0;
        self.window.factorised = nonzeros;
        self.amortised.cost = self.amortised.cost.saturating_add(lu_work);
        self.amortised.verify_cost = verify_work;
        self.amortised.solves = 0;
        self.amortised.previous = 0;
    }

    // One of the pivots' solves ran with the factor at `nonzeros`, counted as `restart`'s were.
    // What the factor has grown by since is what an earlier factorisation would have saved it.
    pub(crate) fn solved(&mut self, nonzeros: usize) {
        let grown =
            u64::try_from(nonzeros.saturating_sub(self.window.factorised)).unwrap_or(u64::MAX);

        self.amortised.solves = self.amortised.solves.saturating_add(grown);
    }

    // `spike` is ‖ŝ‖∞, the scale the new diagonal is judged against.
    pub(crate) fn updated(&mut self, diagonal: f64, spike: f64, nonzeros: usize) -> Option<Reason> {
        self.window.updates = self.window.updates.saturating_add(1);
        let amortised = self.amortised();

        if diagonal.is_nan() || diagonal.abs() < simplex_policy::FT_DIAGONAL_MIN * spike {
            Some(Reason::SmallDiagonal)
        } else if self.window.updates >= self.window.limit {
            Some(Reason::UpdateLimit)
        } else if nonzeros as f64 > simplex_policy::FILL_GROWTH * self.window.factorised as f64 {
            Some(Reason::FillGrowth)
        } else if amortised {
            Some(Reason::Amortised)
        } else {
            None
        }
    }

    // Moves to the next of `LU_THRESHOLDS` for the rest of the solve: the pivots or the iterate
    // showed the factor was not stable enough.
    pub(crate) fn raise(&mut self) -> Threshold {
        let raised = self.raise_once();

        self.thresholds.base = self.thresholds.current;
        raised
    }

    pub(crate) fn record_cut_refactors(&mut self, count: u32) {
        self.thresholds.factorisations = self.thresholds.factorisations.saturating_add(count);
    }

    // Moves to the next of `LU_THRESHOLDS` until the next routine refactorisation: a fresh
    // factor's test solve missed, which says how conditioned this basis is, not that the solve's
    // later bases need stricter pivots. Kept for the solve, a raise taken on one bad basis made
    // every later factorisation pay for it.
    pub(crate) fn raise_once(&mut self) -> Threshold {
        self.thresholds.solve_errors = self.thresholds.solve_errors.saturating_add(1);
        let next = simplex_policy::LU_THRESHOLDS
            .iter()
            .copied()
            .find(|&threshold| threshold > self.thresholds.current);

        let result = match next {
            Some(threshold) => {
                self.thresholds.current = threshold;
                Threshold::Raised
            }
            None => Threshold::Strictest,
        };
        if self.thresholds.factorisations >= simplex_policy::SOLVE_ERROR_MIN_COUNT
            && self.thresholds.solve_errors >= simplex_policy::SOLVE_ERROR_MIN_COUNT
            && u64::from(self.thresholds.solve_errors)
                .saturating_mul(simplex_policy::SOLVE_ERROR_RATE_DEN)
                >= u64::from(self.thresholds.factorisations)
                    .saturating_mul(simplex_policy::SOLVE_ERROR_RATE_NUM)
        {
            self.thresholds.base = self.thresholds.current;
        }
        result
    }

    // Whether the work per update, the factorisation's and the solves' since over the updates,
    // has stopped falling: it rose with this update, so the factor is rebuilt where it was
    // lowest. In integers, (cost + solves) / k ≥ (cost + previous) / (k − 1).
    fn amortised(&mut self) -> bool {
        let (solves, previous) = (
            self.amortised.solves,
            std::mem::replace(&mut self.amortised.previous, self.amortised.solves),
        );

        if self.window.trigger != simplex_policy::RefactorTrigger::Amortised
            || self.window.updates < simplex_policy::UPDATE_LIMIT_MIN
        {
            return false;
        }
        #[cfg(test)]
        if self.overrides.eager {
            return true;
        }

        let updates = u128::from(self.window.updates);
        let cost = u128::from(self.amortised.cost)
            .saturating_mul(u128::from(simplex_policy::AMORTISED_COST))
            .saturating_add(u128::from(self.amortised.verify_cost));
        let (now, before) = (cost + u128::from(solves), cost + u128::from(previous));
        now * (updates - 1) >= before * updates
    }
}

// Current and solve-baseline LU pivot thresholds.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Thresholds {
    current: f64,
    base: f64,
    solve_errors: u32,
    factorisations: u32,
}

// Update count, limit, baseline fill, and trigger rule since the latest refactorisation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct UpdateWindow {
    updates: u32,
    limit: u32,
    factorised: usize,
    trigger: simplex_policy::RefactorTrigger,
}

// Factorisation, verification, and solve growth work tracked by the amortised refactorisation trigger.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AmortisedWork {
    // What the latest factorisation built and its pivot searches read, over every repair.
    cost: u64,
    // Deterministic from-scratch verification cost paid per routine refactor when `Check::Every`
    // is active (`0` under `Check::Guarded`).
    verify_cost: u64,
    // The factor's growth since it was factorised, summed over the pivots' solves since then,
    // and that sum at the latest update.
    solves: u64,
    previous: u64,
}

// Test-only overrides for forcing refactorisation limits or eager amortised triggers.
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct TestOverrides {
    forced: Option<u32>,
    eager: bool,
}
