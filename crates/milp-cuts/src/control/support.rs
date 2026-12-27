//! Round- and depth-adaptive support cap for tableau cuts.

use milp_model::policy;

/// Mean-length model rows a tableau cut may span at tree nodes and in tailed-off root rounds.
const TAIL_ROW_SPAN: usize = 8;

impl super::CutLoopController {
    /// Largest support a tableau cut may reach this round, or `None` when `orig_nnz` is unknown.
    ///
    /// Every later re-solve and every descendant node pays for a long cut, so tree nodes and root
    /// rounds past tail-off admit `8 * (nnz / rows)` nonzeros. While the root bound still moves,
    /// the allowance is `8 * (nnz / rows)^2`, computed in `u128` without pre-rounding so sparse
    /// models transition smoothly without step cliffs.
    #[must_use]
    pub(super) fn tableau_support_cap(&self, orig_nnz: usize) -> Option<policy::PositiveCount> {
        if orig_nnz == 0 {
            return None;
        }
        let nnz = orig_nnz as u128;
        let rows = self.shape.row_count.max(1) as u128;
        let span = TAIL_ROW_SPAN as u128;
        let cap = if self.shape.mode == super::ContextMode::Root && !self.root_tailed_off() {
            let num = nnz.saturating_mul(nnz).saturating_mul(span);
            let den = rows.saturating_mul(rows).max(1);
            num.div_ceil(den)
        } else {
            nnz.saturating_mul(span).div_ceil(rows)
        };

        Some(policy::PositiveCount::const_new(
            u32::try_from(cap).unwrap_or(u32::MAX),
        ))
    }

    pub(super) const fn root_tailed_off(&self) -> bool {
        self.state.counters.stagnant_rounds > 0 || self.ledger.stagnant_lp_resolve_work > 0
    }
}

#[cfg(test)]
mod tests {
    use milp_exact::number;
    use milp_model::policy;

    use crate::control as scheduler;

    fn controller(mode: scheduler::ContextMode, rows: usize) -> scheduler::CutLoopController {
        scheduler::CutLoopController::new(
            policy::CutsPolicy::default(),
            mode,
            rows,
            1_000,
            1_000_000_000,
            Some(number::Rational::from(100_i64)),
        )
    }

    fn cap(ctrl: &scheduler::CutLoopController, nnz: usize) -> Option<usize> {
        ctrl.tableau_support_cap(nnz)
            .map(policy::PositiveCount::as_usize)
    }

    #[test]
    fn root_cap_tightens_once_the_bound_tails_off_and_reopens_on_progress() {
        let mut ctrl = controller(scheduler::ContextMode::Root, 100);
        assert_eq!(cap(&ctrl, 1_300), Some(8 * 13 * 13));

        // A flat round tails off.
        let flat = number::Rational::from(100_i64);
        let _ = ctrl.record_round(4, 40, 1_000, Some(&flat), None, false);
        assert_eq!(cap(&ctrl, 1_300), Some(8 * 13));

        let moved = number::Rational::from(150_i64);
        let _ = ctrl.record_round(4, 40, 1_000, Some(&moved), None, false);
        assert_eq!(cap(&ctrl, 1_300), Some(8 * 13 * 13));
    }

    #[test]
    fn tree_nodes_use_the_tail_cap_at_every_depth() {
        for depth in [0, 1, 40] {
            let ctrl = controller(scheduler::ContextMode::TreeNode { depth }, 100);
            assert_eq!(cap(&ctrl, 1_300), Some(8 * 13), "{depth}");
        }
    }

    #[test]
    fn unknown_footprint_leaves_support_uncapped_and_extremes_saturate() {
        let ctrl = controller(scheduler::ContextMode::Root, 1);
        assert_eq!(cap(&ctrl, 0), None);
        assert_eq!(
            ctrl.tableau_support_cap(usize::MAX),
            Some(policy::PositiveCount::const_new(u32::MAX))
        );
        let zero_rows = controller(scheduler::ContextMode::Root, 0);
        assert_eq!(cap(&zero_rows, 5), Some(8 * 5 * 5));
    }

    #[test]
    fn non_integer_density_scales_smoothly_without_step_cliff() {
        let ctrl = controller(scheduler::ContextMode::Root, 100);
        assert_eq!(cap(&ctrl, 100), Some(8));
        assert_eq!(cap(&ctrl, 101), Some(9));
        let tree = controller(scheduler::ContextMode::TreeNode { depth: 1 }, 100);
        assert_eq!(cap(&tree, 100), Some(8));
        assert_eq!(cap(&tree, 101), Some(9));
    }
}
