//! Factorisation, Forrest-Tomlin updates, and FTRAN/BTRAN solves for [`super::Factor`].

use milp_core::clock;
use milp_core::index;

use crate::factor::route::{self as reach, queue};
use crate::factor::{elimination, policy};
use crate::sparse::{self, scattered};
use crate::{session, slot};

impl super::Factor {
    pub(crate) fn factorise_with_cancel(
        &mut self,
        basic: &mut index::Vec<slot::Position, slot::Var>,
        matrix: &sparse::Lines<slot::Row, f64>,
        cancel: Option<&clock::CancelToken>,
    ) -> Result<super::Factorised, session::InvariantError> {
        if !self.workspace.elimination.fits(basic, matrix) {
            return Err(session::InvariantError {
                at: &"factor::factorise",
            });
        }
        if clock::CancelToken::any_cancelled(cancel) {
            return Ok(super::Factorised::Cancelled);
        }

        self.factors.refactoring();
        self.schedule.policy.rebuilding();
        let mut replacements = Vec::new();
        for _ in 0..=self.workspace.elimination.rows() {
            if clock::CancelToken::any_cancelled(cancel) {
                super::Factor::rollback(basic, &replacements)?;
                self.factors.upper.reset(0);
                self.factors.lower.clear()?;
                return Ok(super::Factorised::Cancelled);
            }
            match self.attempt(basic, matrix, cancel)? {
                elimination::Completion::Complete => {
                    return Ok(if replacements.is_empty() {
                        super::Factorised::Complete
                    } else {
                        super::Factorised::Repaired { replacements }
                    });
                }
                elimination::Completion::Cancelled => {
                    super::Factor::rollback(basic, &replacements)?;
                    self.factors.upper.reset(0);
                    self.factors.lower.clear()?;
                    return Ok(super::Factorised::Cancelled);
                }
                elimination::Completion::Stuck => {}
            }

            self.workspace
                .elimination
                .repair(basic, &mut replacements)?;
        }

        Err(session::InvariantError {
            at: &"factor::factorise repeated repair",
        })
    }

    pub(super) fn rollback(
        basic: &mut index::Vec<slot::Position, slot::Var>,
        replacements: &[(slot::Position, slot::Var)],
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: &"factor::rollback",
        };
        for &(position, displaced) in replacements.iter().rev() {
            *basic.get_mut(position).ok_or(missing)? = displaced;
        }
        Ok(())
    }

    pub(crate) fn ftran(
        &mut self,
        rhs: &scattered::Scattered<slot::Row>,
        result: &mut scattered::Scattered<slot::Position>,
        purpose: reach::Purpose,
    ) -> Result<(), session::InvariantError> {
        let route = self.schedule.density.route(purpose);
        self.ftran_with_route(rhs, result, purpose, route)
    }

    pub(super) fn ftran_with_route(
        &mut self,
        rhs: &scattered::Scattered<slot::Row>,
        result: &mut scattered::Scattered<slot::Position>,
        purpose: reach::Purpose,
        route: reach::Route,
    ) -> Result<(), session::InvariantError> {
        self.workspace
            .scratch
            .rows()
            .load_for_mode(rhs, route.mode())?;
        self.ftran_with_loaded(result, purpose, route)
    }

    pub(crate) fn ftran_entering(
        &mut self,
        entering: super::EnteringColumn<'_>,
        result: &mut scattered::Scattered<slot::Position>,
    ) -> Result<(), session::InvariantError> {
        let route = self.schedule.density.route(reach::Purpose::Entering);
        self.ftran_entering_with_route(entering, result, route)
    }

    pub(super) fn ftran_entering_with_route(
        &mut self,
        entering: super::EnteringColumn<'_>,
        result: &mut scattered::Scattered<slot::Position>,
        route: reach::Route,
    ) -> Result<(), session::InvariantError> {
        let purpose = reach::Purpose::Entering;
        let column = match entering {
            super::EnteringColumn::Logical(row) => scattered::SortedColumn::Single(row, -1.0),
            super::EnteringColumn::Structural(rows, values) => {
                scattered::SortedColumn::Slice(rows, values)
            }
        };
        self.workspace
            .scratch
            .rows()
            .load_sorted_column_for_mode(column, route.mode())?;
        self.ftran_with_loaded(result, purpose, route)
    }

    fn ftran_with_loaded(
        &mut self,
        result: &mut scattered::Scattered<slot::Position>,
        purpose: reach::Purpose,
        route: reach::Route,
    ) -> Result<(), session::InvariantError> {
        let input_index = self.workspace.scratch.rows().tracking();
        let mut touched = self.factors.lower.ftran(
            self.workspace.scratch.rows(),
            route,
            &mut self.workspace.queue,
        )?;
        touched += self
            .factors
            .update
            .ftran_row(self.workspace.scratch.rows(), route.mode())?;

        if purpose == reach::Purpose::Entering {
            self.workspace.scratch.keep_spike_for(route)?;
        }

        result.clear();
        touched += self.factors.upper.ftran(
            self.workspace.scratch.rows(),
            result,
            route,
            &mut self.workspace.queue,
        )?;
        // `Purpose::Edge` (τ = B⁻¹ρ_r) only reads `value(pos)` and `count()`, which `upper.ftran`
        // leaves exact; all other callers read sorted keys without the membership bitmap.
        if purpose != reach::Purpose::Edge {
            if result.tracking() == scattered::Index::Lost {
                result.rebuild_listed_from_tidy_dense();
            } else {
                result.sort_listed();
            }
        }
        self.workspace.scratch.rows().clear();
        self.schedule
            .density
            .solved(purpose, result.count(), touched, input_index);
        self.solved(purpose);
        if purpose.steers() {
            self.stats.last_touched = touched;
        }
        self.stats.touched.linear.ftran = self.stats.touched.linear.ftran.saturating_add(touched);
        self.stats
            .touched
            .linear
            .by_purpose
            .charge(purpose, touched);
        Ok(())
    }

    pub(crate) fn btran(
        &mut self,
        rhs: &scattered::Scattered<slot::Position>,
        result: &mut scattered::Scattered<slot::Row>,
        purpose: reach::Purpose,
    ) -> Result<(), session::InvariantError> {
        let route = self.schedule.density.route(purpose);
        self.btran_with_route(rhs, result, purpose, route)
    }

    pub(super) fn btran_with_route(
        &mut self,
        rhs: &scattered::Scattered<slot::Position>,
        result: &mut scattered::Scattered<slot::Row>,
        purpose: reach::Purpose,
        route: reach::Route,
    ) -> Result<(), session::InvariantError> {
        let all = self.workspace.elimination.rows();
        let rows = self.schedule.extent.rows(all);

        self.workspace
            .scratch
            .positions()
            .load_for_mode(rhs, route.mode())?;
        let input_index = self.workspace.scratch.positions().tracking();
        let walked = route == reach::Route::Walk && input_index == scattered::Index::Exact;
        result.clear();
        let mut touched = self.factors.upper.btran(
            self.workspace.scratch.positions(),
            result,
            route,
            &mut self.workspace.queue,
            rows,
        )?;
        self.workspace.scratch.positions().clear();
        // Rows past the leading ones hold zero in every solve, so only a sweep (plus an
        // optional dense sparse-recovery scan) reads them, and a walk's queue has words for them.
        let padding = u64::from(all - rows);
        touched = touched.saturating_sub(match route {
            reach::Route::Reach => 0,
            reach::Route::Walk if walked => {
                queue::Queue::words(all).saturating_sub(queue::Queue::words(rows))
            }
            reach::Route::Sweep(scattered::Mode::Dense)
                if result.tracking() != scattered::Index::Lost =>
            {
                padding.saturating_mul(2)
            }
            reach::Route::Walk | reach::Route::Sweep(_) => padding,
        });
        touched += self.factors.update.btran_row(result, route.mode())?;
        touched += self
            .factors
            .lower
            .btran(result, route, &mut self.workspace.queue)?;
        if result.tracking() == scattered::Index::Lost {
            result.tidy_listed_from_dense();
        } else {
            result.tidy();
        }

        self.schedule
            .density
            .solved_on(purpose, result.count(), touched, rows, input_index);
        self.solved(purpose);
        if purpose.steers() {
            self.stats.last_touched = touched;
        }
        if purpose == reach::Purpose::Sample {
            self.stats.tally.sampled(touched);
        } else {
            self.stats.touched.linear.btran =
                self.stats.touched.linear.btran.saturating_add(touched);
            self.stats
                .touched
                .linear
                .by_purpose
                .charge(purpose, touched);
        }
        Ok(())
    }

    pub(crate) fn update(
        &mut self,
        position: slot::Position,
    ) -> Result<Option<policy::Reason>, session::InvariantError> {
        let spike = self.workspace.scratch.take_spike()?;
        self.factors.updating();
        let replaced = self.factors.upper.replace(
            position,
            spike.entries,
            spike.positions,
            &mut self.factors.update,
            &mut self.workspace.queue,
        )?;
        self.stats.tally.replaced(replaced.entries);

        let nonzeros = self
            .factors
            .upper
            .nonzeros()
            .saturating_add(self.factors.update.nonzeros());
        Ok(self
            .schedule
            .policy
            .updated(replaced.diagonal, replaced.spike, nonzeros))
    }

    fn attempt(
        &mut self,
        basic: &index::Vec<slot::Position, slot::Var>,
        matrix: &sparse::Lines<slot::Row, f64>,
        cancel: Option<&clock::CancelToken>,
    ) -> Result<elimination::Completion, session::InvariantError> {
        self.factors.update.clear();
        self.workspace.scratch.discard_spike();

        let (elimination, upper) = (&mut self.workspace.elimination, &mut self.factors.upper);
        let threshold = self.schedule.policy.threshold();
        let completion = self.factors.lower.rebuild(elimination.rows(), |etas| {
            let completion = elimination.run(basic, matrix, threshold, (upper, etas), cancel)?;
            if completion == elimination::Completion::Cancelled {
                etas.clear();
            }
            Ok(completion)
        })?;
        let scanned = self.workspace.elimination.take_scanned();
        self.stats.touched.linear.kernel = self.stats.touched.linear.kernel.saturating_add(scanned);
        // A cancelled elimination did this work too.
        self.stats
            .tally
            .eliminated(self.workspace.elimination.take_eliminated());
        if completion == elimination::Completion::Cancelled {
            return Ok(elimination::Completion::Cancelled);
        }

        let rows = self.workspace.elimination.rows() as usize;
        let built = u64::try_from(
            rows.saturating_add(self.factors.upper.nonzeros())
                .saturating_add(self.factors.lower.nonzeros()),
        )
        .unwrap_or(u64::MAX);
        self.schedule.density.seed_from_factor(
            usize::try_from(built).unwrap_or(usize::MAX),
            self.workspace.elimination.rows(),
        );
        let solve_nnz =
            u64::try_from(rows.saturating_add(self.factors.upper.nonzeros())).unwrap_or(u64::MAX);
        let rebuild_cost = built
            .saturating_add(scanned)
            .saturating_add(solve_nnz.saturating_mul(2));
        self.schedule.policy.restart(
            self.factors.upper.nonzeros().saturating_add(rows),
            rebuild_cost,
        );
        self.stats.tally.factorised(built);
        Ok(completion)
    }
}
