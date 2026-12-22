//! Backjumping over accepted dive steps once a node has no feasible child.
//!
//! Consecutive dead ends jump twice as far back each time, and the column whose two sides both
//! failed is decided first afterwards, following Lecoutre, Sais, Tabary, and Vidal (2009),
//! *Reasoning from last conflict(s) in constraint programming*, Artificial Intelligence
//! 173(18):1592-1614.

use milp_core::clock;
use milp_model::kernel::{propagation, trail};
use milp_model::lp_bridge::session;
use milp_simplex::session::trail as simplex_trail;

use super::super::branch;
use crate as heur;

/// What a step still has to offer once the subtree below it failed.
#[derive(Clone, Copy, Debug)]
pub(super) enum Retry {
    /// Decide at most this many columns next time.
    Smaller(usize),
    /// Take the other side of a single decision.
    Flip(branch::BranchChoice),
    Exhausted,
}

/// Node state an accepted step started from.
pub(super) struct StepRecord {
    pub(super) lp_mark: simplex_trail::Mark,
    pub(super) trail_mark: trail::TrailMark,
    pub(super) prop_mark: propagation::Checkpoint,
    pub(super) synced_lp_len: usize,
    pub(super) primal: Vec<f64>,
    pub(super) obj: f64,
    /// Clock reading when the step began.
    pub(super) begun_sub_ticks: u64,
    pub(super) retry: Retry,
}

/// Dive state a backjump rewinds.
pub(super) struct DiveState<'a> {
    pub(super) lp: &'a mut session::LpSession,
    pub(super) trail: &'a mut trail::Trail,
    pub(super) prop: &'a mut propagation::Propagation,
    pub(super) synced_lp_len: &'a mut usize,
}

/// Accepted steps of the current dive path, oldest first.
#[derive(Default)]
pub(super) struct StepStack {
    steps: Vec<StepRecord>,
    dead_ends: u32,
    fewest_fractional: Option<usize>,
}

impl StepStack {
    pub(super) fn push(&mut self, step: StepRecord) {
        self.steps.push(step);
    }

    /// Notes the fractional count of a reached node; a new minimum resets the jump length.
    pub(super) fn observe(&mut self, fractional: usize) {
        if self.fewest_fractional.is_none_or(|best| fractional < best) {
            self.fewest_fractional = Some(fractional);
            self.dead_ends = 0;
        }
    }

    /// Rewinds to the nearest step at least `2^dead_ends` back that has a retry left, or to the
    /// oldest such step. Returns `None` once the path is exhausted.
    pub(super) fn backjump(
        &mut self,
        state: DiveState<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<Option<StepRecord>, heur::HeurError> {
        let jump = 1_usize.checked_shl(self.dead_ends).unwrap_or(usize::MAX);
        self.dead_ends = self.dead_ends.saturating_add(1);
        let landing = self.steps.len().saturating_sub(jump);
        let is_open = |s: &StepRecord| !matches!(s.retry, Retry::Exhausted);
        let upto = self
            .steps
            .get(..=landing)
            .and_then(|older| older.iter().rposition(is_open))
            .or_else(|| self.steps.iter().position(is_open));
        let Some(target) = upto else {
            return Ok(None);
        };
        self.steps.truncate(target.saturating_add(1));
        let Some(step) = self.steps.pop() else {
            return Ok(None);
        };
        state.trail.rollback_to(step.trail_mark);
        state.prop.rollback_to(step.prop_mark);
        state.prop.record_pending_work(clock);
        state.lp.undo(step.lp_mark)?;
        *state.synced_lp_len = step.synced_lp_len.min(state.trail.entries().len());

        Ok(Some(step))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::{clock, domain, problem};
    use milp_model::kernel::{model, propagation, trail};
    use milp_model::lp_bridge::session;
    use milp_model::policy;

    /// Fixes one column per step on the LP and the trail, then backjumps `jumps` times; returns
    /// the depth of each landing and the columns still fixed.
    fn walk(retries: &[super::Retry], jumps: usize) -> (Vec<Option<f64>>, usize) {
        let mut b = problem::builder::Builder::new();
        let cols: Vec<_> = retries
            .iter()
            .map(|_| b.add_binary().expect("col"))
            .collect();
        b.add_level(
            problem::objective::Sense::Minimize,
            cols.iter().map(|&c| (c, 1_i64)).collect::<Vec<_>>(),
            0_i64,
            problem::objective::HoldRule::exact(),
        )
        .expect("obj");
        let km = Arc::new(model::Model::from_problem(&b.build().expect("prob")).expect("km"));
        let mut lp = session::LpSession::from_kernel_model(&km, policy::LpBridgePolicy::default())
            .expect("lp");
        let mut tr = trail::Trail::from_model(&km);
        let mut prop = propagation::Propagation::new(Arc::clone(&km));
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut synced = 0_usize;
        let mut stack = super::StepStack::default();
        for (depth, (&col, &retry)) in cols.iter().zip(retries).enumerate() {
            stack.observe(retries.len() - depth);
            stack.push(super::StepRecord {
                lp_mark: lp.mark(),
                trail_mark: tr.mark(),
                prop_mark: prop.mark(),
                synced_lp_len: synced,
                primal: Vec::new(),
                obj: depth as f64,
                begun_sub_ticks: 0,
                retry,
            });
            let _ = tr
                .push_decision(trail::Literal::lower(col, 1))
                .expect("decision");
            let _ = lp
                .tighten_column(col, domain::Side::Lower, 1)
                .expect("tighten");
            synced = tr.entries().len();
        }
        let landings = (0..jumps)
            .map(|_| {
                let state = super::DiveState {
                    lp: &mut lp,
                    trail: &mut tr,
                    prop: &mut prop,
                    synced_lp_len: &mut synced,
                };
                stack
                    .backjump(state, &mut clk)
                    .expect("backjump")
                    .map(|s| s.obj)
            })
            .collect();
        let fixed = cols
            .iter()
            .filter(|&&c| lp.column_bounds(c).is_some_and(|bx| bx.lower() == 1))
            .count();
        assert_eq!(fixed, tr.entries().len());
        assert_eq!(fixed, synced);
        (landings, fixed)
    }

    #[test]
    fn consecutive_dead_ends_double_the_jump_and_rewind_lp_and_trail() {
        assert_eq!(
            walk(&[super::Retry::Smaller(1); 8], 1),
            (vec![Some(7.0)], 7)
        );
        assert_eq!(
            walk(&[super::Retry::Smaller(1); 8], 3),
            (vec![Some(7.0), Some(5.0), Some(1.0)], 1)
        );
    }

    #[test]
    fn exhausted_steps_are_skipped_and_an_exhausted_path_ends() {
        let open_root = [
            super::Retry::Smaller(1),
            super::Retry::Exhausted,
            super::Retry::Exhausted,
        ];
        assert_eq!(walk(&open_root, 2), (vec![Some(0.0), None], 0));
        assert_eq!(walk(&[super::Retry::Exhausted; 3], 1), (vec![None], 3));
    }

    #[test]
    fn a_new_fewest_fractional_count_resets_the_jump() {
        let mut stack = super::StepStack::default();
        stack.observe(10);
        stack.dead_ends = 3;
        stack.observe(10);
        assert_eq!(stack.dead_ends, 3);
        stack.observe(9);
        assert_eq!(stack.dead_ends, 0);
    }
}
