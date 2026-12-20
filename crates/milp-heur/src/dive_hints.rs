//! Pseudocost seeding helper for LP-guided diving.

use milp_core::clock;
use milp_model::kernel::{model, pseudocost};

pub(super) fn seed_dive_pseudocosts(
    km: &model::Model,
    table: Option<&dyn pseudocost::PseudocostView>,
    clock: &mut clock::DetClock,
) -> (Vec<f64>, Vec<f64>) {
    const PPM_SCALE: f64 = 1_000_000.0;
    let ncols = km.num_cols();
    let mut up_pc = vec![1.0_f64; ncols];
    let mut down_pc = vec![1.0_f64; ncols];
    // Two dense `ncols` prior fills.
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(ncols.saturating_mul(2).max(1)).unwrap_or(u64::MAX),
    );

    let Some(pc_table) = table else {
        return (up_pc, down_pc);
    };

    // Each column costs one ordered-table descent over at most `ncols` keys (a
    // comparison per level of the binary search depth) plus the two dense stores.
    let per_col_ops = 1_u64.saturating_add(u64::from(usize::BITS - ncols.leading_zeros()));
    let mut scan_ops = 0_u64;
    for (c, spec) in km.columns().iter().enumerate() {
        scan_ops = scan_ops.saturating_add(per_col_ops);
        if c.is_multiple_of(64) && c > 0 {
            clock.record(clock::CounterFamily::Scan, scan_ops);
            scan_ops = 0;
            if clock.is_frame_expired() {
                break;
            }
        }
        let Some(entry) = pc_table.entry_snapshot(spec.id) else {
            continue;
        };
        let up_v = if entry.up_obs > 0 {
            (entry.up_ema_ppm as f64) / PPM_SCALE
        } else if entry.down_obs > 0 {
            (entry.down_ema_ppm as f64) / PPM_SCALE
        } else {
            1.0
        };
        let dn_v = if entry.down_obs > 0 {
            (entry.down_ema_ppm as f64) / PPM_SCALE
        } else if entry.up_obs > 0 {
            (entry.up_ema_ppm as f64) / PPM_SCALE
        } else {
            1.0
        };
        if let Some(slot) = up_pc.get_mut(c) {
            *slot = up_v;
        }
        if let Some(slot) = down_pc.get_mut(c) {
            *slot = dn_v;
        }
    }
    if scan_ops > 0 {
        clock.record(clock::CounterFamily::Scan, scan_ops);
    }

    (up_pc, down_pc)
}
