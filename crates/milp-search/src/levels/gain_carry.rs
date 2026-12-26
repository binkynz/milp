//! Hands the branching gains one objective level learned to the next level as a branching order.

use milp_core::problem::column;
use milp_core::{clock, util};

use crate::branch::{self, pseudocost};

/// Mean carried gain per unit of the next objective's mean cost. Large enough that columns the
/// finished level branched on rank ahead of columns first observed at the next level.
const CARRIED_GAIN_LIFT: f64 = 100.0;
/// Most observations carried per side. Below the reliability threshold, so the next level may still
/// probe carried columns, and its own gains displace the carried ones sooner.
const CARRIED_OBSERVATION_CAP: u32 = 2;
const PPM_SCALE: f64 = 1_000_000.0;
const SCAN_OPS_PER_OBSERVATION: usize = 4;

/// Exports the gains `table` learned over columns `0..num_cols`, keeping their ratios and up to
/// [`CARRIED_OBSERVATION_CAP`] observations a side.
///
/// Gains measure the finished objective, so they are divided by their own mean and expressed in
/// the costs of `next_terms`: rescaling either objective leaves the next level's ranking unchanged.
/// Returns `None` when nothing was gained or the next level has no costs.
pub(super) fn export_gains(
    table: &branch::PseudocostTable,
    num_cols: usize,
    next_terms: &[(column::Id, i64)],
    clk: &mut clock::DetClock,
) -> Option<pseudocost::PendingPseudocostUpdates> {
    clk.record_scan(num_cols.saturating_add(next_terms.len()));
    let mut sides = Vec::new();
    let mut total_gain = 0.0_f64;
    let mut total_obs = 0_u32;
    for (raw, _) in (0_u32..).zip(0..num_cols) {
        let col = column::Id::new(raw);
        let Some(entry) = table.entry(col) else {
            continue;
        };
        for (dir, mean_ppm, obs) in [
            (
                branch::BranchDirection::Down,
                entry.down_ema_ppm,
                entry.down_obs,
            ),
            (branch::BranchDirection::Up, entry.up_ema_ppm, entry.up_obs),
        ] {
            if obs > 0 {
                let gain = mean_ppm as f64;
                total_gain += gain * f64::from(obs);
                total_obs = total_obs.saturating_add(obs);
                sides.push((col, dir, gain, obs));
            }
        }
    }
    let costs = next_terms.iter().filter(|&&(_, cost)| cost != 0);
    let (cost_sum, cost_count) = costs.fold((0.0_f64, 0.0_f64), |(sum, count), &(_, cost)| {
        (sum + cost.unsigned_abs() as f64, count + 1.0)
    });
    if total_gain <= 0.0 || cost_count <= 0.0 {
        return None;
    }
    let mean_gain = total_gain / f64::from(total_obs);
    let lift = CARRIED_GAIN_LIFT * PPM_SCALE * (cost_sum / cost_count);

    let mut out = pseudocost::PendingPseudocostUpdates::new();
    for (col, dir, gain, obs) in sides {
        let observation = pseudocost::PseudocostObservation {
            col,
            dir,
            unit_gain_ppm: util::f64_to_u64_clamped((gain / mean_gain * lift).round()),
            probe_work_sub_ticks: 0,
        };
        out.observations.extend(std::iter::repeat_n(
            observation,
            obs.min(CARRIED_OBSERVATION_CAP) as usize,
        ));
    }
    // Lifted here, then lowered and applied by the next level.
    clk.record_scan(
        out.observations
            .len()
            .saturating_mul(SCAN_OPS_PER_OBSERVATION),
    );
    Some(out)
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_core::problem::column;
    use milp_model::policy;

    use crate::branch::{self, pseudocost};

    fn learned(gain_unit: u64) -> branch::PseudocostTable {
        let mut table = branch::PseudocostTable::new();
        for (col, dir, gain, obs) in [
            (0, branch::BranchDirection::Down, 1, 2),
            (2, branch::BranchDirection::Up, 5, 1),
            (3, branch::BranchDirection::Down, 0, 1),
        ] {
            for _ in 0..obs {
                table.record_observation(column::Id::new(col), dir, gain * gain_unit, 9);
            }
        }
        table
    }

    fn export(
        table: &branch::PseudocostTable,
        costs: &[i64],
    ) -> Option<pseudocost::PendingPseudocostUpdates> {
        let weights = policy::MipPolicy::default().execution.family_weights();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, weights);
        let terms: Vec<_> = (0_u32..)
            .map(column::Id::new)
            .zip(costs.iter().copied())
            .collect();
        super::export_gains(table, 4, &terms, &mut clk)
    }

    #[test]
    fn exported_gains_ignore_the_old_unit_and_follow_the_new_one() {
        let base = export(&learned(1_000), &[1, -3]).expect("gains");
        let seen: Vec<_> = base
            .observations
            .iter()
            .map(|o| (o.col.get(), o.dir, o.unit_gain_ppm))
            .collect();
        // Mean gain 7/4 maps to 100 times the mean cost of 2.
        let unit = |gain: f64| milp_core::util::f64_to_u64_clamped((gain / 1.75 * 2e8).round());
        assert_eq!(
            seen,
            vec![
                (0, branch::BranchDirection::Down, unit(1.0)),
                (0, branch::BranchDirection::Down, unit(1.0)),
                (2, branch::BranchDirection::Up, unit(5.0)),
                (3, branch::BranchDirection::Down, 0),
            ]
        );

        assert_eq!(export(&learned(8_000), &[1, -3]), Some(base.clone()));
        let scaled = export(&learned(1_000), &[4, -12]).expect("gains");
        for (a, b) in base.observations.iter().zip(&scaled.observations) {
            assert!(b.unit_gain_ppm.abs_diff(a.unit_gain_ppm * 4) <= 2);
        }
    }

    #[test]
    fn carried_columns_stay_below_the_reliability_threshold() {
        let threshold = policy::BranchScoringPolicy::default()
            .reliability_threshold
            .get();
        let col = column::Id::new(0);
        let mut table = branch::PseudocostTable::new();
        for _ in 0..pseudocost::EFFECTIVE_SAMPLE_CAP {
            for dir in [branch::BranchDirection::Down, branch::BranchDirection::Up] {
                table.record_observation(col, dir, 1_000, 9);
            }
        }
        assert!(table.entry(col).expect("learned").is_reliable(threshold));

        let mut carried = branch::PseudocostTable::new();
        for o in export(&table, &[1]).expect("gains").observations {
            carried.record_observation(o.col, o.dir, o.unit_gain_ppm, o.probe_work_sub_ticks);
        }
        let entry = carried.entry(col).expect("carried");
        assert_eq!((entry.down_obs, entry.up_obs), (2, 2));
        assert!(!entry.is_reliable(threshold));
    }

    #[test]
    fn nothing_is_exported_without_a_gain_or_a_next_cost() {
        assert_eq!(export(&learned(0), &[1]), None);
        assert_eq!(export(&branch::PseudocostTable::new(), &[1]), None);
        assert_eq!(export(&learned(1_000), &[]), None);
        assert_eq!(export(&learned(1_000), &[0, 0]), None);
    }
}
