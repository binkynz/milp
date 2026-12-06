use std::sync::atomic::AtomicBool;

use milp_core::model::{column, row};
use milp_core::space::acceptor;

use crate::outcome;
use crate::protected;
use crate::record;
use crate::scheduler;
use crate::settings;
use crate::working;
use crate::working::{objective, rewrite};

/// Fixes variables whose objective and constraint locks are jointly monotonic on one bound.
pub(crate) struct DualFix;

impl DualFix {
    pub(crate) fn run(
        working: &mut working::Working,
        mode: settings::DualFixMode,
        acceptance: acceptor::Acceptance,
        scheduler: &mut scheduler::PresolveScheduler<'_>,
        cancel: Option<&AtomicBool>,
    ) -> Result<bool, outcome::Contradiction> {
        if mode == settings::DualFixMode::Off || acceptance == acceptor::Acceptance::Refusing {
            return Ok(true);
        }
        working.recompute_locks();
        let allow_nonzero_cost = mode == settings::DualFixMode::On;

        for col_idx in 0..working.columns.boxes.len() {
            if scheduler::PresolveScheduler::flag_cancelled(cancel)
                || !scheduler.record_work(1).is_running()
            {
                return Ok(false);
            }
            let Ok(col_slot) = u32::try_from(col_idx) else {
                break;
            };
            if working.is_eliminated(col_slot)
                || working.guards.protected.column(col_idx) != protected::Guard::Open
                || objective::touches_pinned(&working.matrix.objectives, column::Id::new(col_slot))
            {
                continue;
            }
            let (Some(&bounds), Some(&open), Some(&locks), Some(&cost)) = (
                working.columns.boxes.get(col_idx),
                working.columns.opens.get(col_idx),
                working.columns.locks.get(col_idx),
                working.columns.costs.get(col_idx),
            ) else {
                continue;
            };
            if open.both_bounded() && bounds.is_fixed() {
                continue;
            }
            if !allow_nonzero_cost && !cost.is_zero() {
                continue;
            }
            if matches!(cost, objective::Cost::Named) {
                continue;
            }
            // Decreasing `x` is valid when `down == 0` and objective coefficient is `>= 0`.
            // Increasing `x` is valid when `up == 0` and objective coefficient is `<= 0`.
            let fix_target = if locks.down() == 0 && cost.is_nonnegative() && !open.is_lower_open()
            {
                Some(bounds.lower())
            } else if locks.up() == 0 && cost.is_nonpositive() && !open.is_upper_open() {
                Some(bounds.upper())
            } else {
                None
            };
            if let Some(target) = fix_target {
                match working.fix_column(col_slot, target, record::Fixing::Dual, None) {
                    rewrite::BoundUpdate::Updated => {
                        scheduler.record_yield(scheduler::ReductionYield::Fix, 1);
                    }
                    rewrite::BoundUpdate::Infeasible => {
                        return Err(working.journal.contradiction.unwrap_or(
                            outcome::Contradiction::Column {
                                column: column::Id::new(col_slot),
                                row: row::Id::new(0),
                            },
                        ));
                    }
                    rewrite::BoundUpdate::Unchanged => {}
                }
            }
        }

        Ok(true)
    }
}
