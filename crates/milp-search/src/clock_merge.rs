//! Merging of pending coordinator work into the global clock and phase metrics.

use milp_core::clock;
use milp_model::kernel::metrics;

/// Merges the unflushed work of `clk` into `global_clock` and returns the sub-ticks merged.
///
/// Unlike [`clock::GlobalClock::absorb`], the epoch does not advance when no work is pending.
pub(crate) fn merge_pending(
    clk: &mut clock::DetClock,
    global_clock: &mut clock::GlobalClock,
) -> u64 {
    let pending = clk.take_delta();
    let spent = pending.sub_ticks();
    if spent > 0 {
        global_clock.merge_deltas([pending]);
    }

    spent
}

/// Runs [`merge_pending`] and charges the merged work to `phase`.
pub(crate) fn charge_phase(
    clk: &mut clock::DetClock,
    global_clock: &mut clock::GlobalClock,
    delta: &mut metrics::MetricsDelta,
    phase: metrics::Phase,
) -> u64 {
    let spent = merge_pending(clk, global_clock);
    delta.add_phase_sub_ticks(phase, spent);

    spent
}

/// Runs [`merge_pending`] and charges the merged work as root LP work and node LP work.
pub(crate) fn charge_root_node_lp(
    clk: &mut clock::DetClock,
    global_clock: &mut clock::GlobalClock,
    delta: &mut metrics::MetricsDelta,
) {
    let spent = charge_phase(clk, global_clock, delta, metrics::Phase::RootLp);
    delta.node_lp_sub_ticks = delta.node_lp_sub_ticks.saturating_add(spent);
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_model::kernel::metrics;

    fn clocks() -> (clock::DetClock, clock::GlobalClock) {
        let weights = clock::FamilyWeights::default();
        (
            clock::DetClock::new(clock::WorkerId::MAIN, weights),
            clock::GlobalClock::new(weights),
        )
    }

    #[test]
    fn idle_clock_leaves_epoch_and_metrics_untouched() {
        let (mut clk, mut global) = clocks();
        let mut delta = metrics::MetricsDelta::new();

        assert_eq!(super::merge_pending(&mut clk, &mut global), 0);
        super::charge_root_node_lp(&mut clk, &mut global, &mut delta);

        assert_eq!(global.epoch(), 0);
        assert_eq!(global.cumulative_sub_ticks(), 0);
        assert_eq!(delta.total_phase_sub_ticks(), 0);
        assert_eq!(delta.node_lp_sub_ticks, 0);
    }

    #[test]
    fn pending_work_is_merged_once_and_charged_to_its_phase() {
        let (mut clk, mut global) = clocks();
        let mut delta = metrics::MetricsDelta::new();

        clk.record_scan(100);
        let heur = super::charge_phase(
            &mut clk,
            &mut global,
            &mut delta,
            metrics::Phase::RootHeuristics,
        );
        assert!(heur > 0);
        assert_eq!(global.epoch(), 1);
        assert_eq!(delta.node_lp_sub_ticks, 0);

        clk.record_scan(300);
        super::charge_root_node_lp(&mut clk, &mut global, &mut delta);
        let lp = delta.node_lp_sub_ticks;
        assert!(lp > 0);
        assert_eq!(global.epoch(), 2);
        assert_eq!(global.cumulative_sub_ticks(), heur + lp);
        assert_eq!(delta.total_phase_sub_ticks(), heur + lp);

        assert_eq!(super::merge_pending(&mut clk, &mut global), 0);
        assert_eq!(global.epoch(), 2);
    }
}
