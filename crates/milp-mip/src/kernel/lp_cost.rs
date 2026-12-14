//! Measured cost of the cold root LP solve, carried across slices and restarts.
//!
//! Heuristic LP work (completions, dives) is priced in multiples of one cold root LP solve. The
//! record keeps the measured cost of that solve with the model size it was measured on, so a
//! later epoch on a reduced model rescales it by the nonzero ratio instead of re-measuring only a
//! warm re-solve.

/// Measured cold root LP cost, un-starved full-matrix resolve anchor, and model nonzeros.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LpCostRecord {
    cold_root_sub_ticks: u64,
    effective_resolve_sub_ticks: u64,
    cold_root_nnz: u64,
}

impl LpCostRecord {
    /// A record of one cold root solve of `sub_ticks` on a model with `nnz` nonzeros.
    #[cfg(test)]
    pub(crate) fn measured(sub_ticks: u64, nnz: usize) -> Self {
        Self::measured_anchored(sub_ticks, sub_ticks, nnz)
    }

    /// A record separating actual cold root `sub_ticks` (which column sifting may accelerate)
    /// from the full-matrix resolve baseline `effective_resolve_sub_ticks` (`>= sub_ticks`) used by
    /// downstream root cut and heuristic completion controllers.
    pub(crate) fn measured_anchored(
        sub_ticks: u64,
        effective_resolve_sub_ticks: u64,
        nnz: usize,
    ) -> Self {
        Self {
            cold_root_sub_ticks: sub_ticks,
            effective_resolve_sub_ticks: effective_resolve_sub_ticks.max(sub_ticks),
            cold_root_nnz: u64::try_from(nnz.max(1)).unwrap_or(u64::MAX),
        }
    }

    /// The measured cold root cost scaled to a model of `nnz` nonzeros, or `None` before any
    /// measurement.
    pub(crate) fn cold_root_sub_ticks(self, nnz: usize) -> Option<u64> {
        self.rescale_field(self.cold_root_sub_ticks, nnz)
    }

    /// The effective full-matrix resolve cost baseline scaled to a model of `nnz` nonzeros, or
    /// `None` before any measurement.
    pub(crate) fn effective_resolve_sub_ticks(self, nnz: usize) -> Option<u64> {
        self.rescale_field(
            self.effective_resolve_sub_ticks
                .max(self.cold_root_sub_ticks),
            nnz,
        )
    }

    fn rescale_field(self, raw: u64, nnz: usize) -> Option<u64> {
        if raw == 0 {
            return None;
        }
        let nnz_u64 = u64::try_from(nnz.max(1)).unwrap_or(u64::MAX);
        let scaled = u128::from(raw)
            .saturating_mul(u128::from(nnz_u64))
            .checked_div(u128::from(self.cold_root_nnz.max(1)))
            .unwrap_or(0);

        Some(u64::try_from(scaled).unwrap_or(u64::MAX).max(1))
    }

    /// Keeps the larger of the two records, comparing both cold work and effective resolve baseline
    /// rescaled to this record's model.
    pub(crate) fn merge(&mut self, other: Self) {
        if other.cold_root_sub_ticks == 0 && other.effective_resolve_sub_ticks == 0 {
            return;
        }
        if self.cold_root_sub_ticks == 0 && self.effective_resolve_sub_ticks == 0 {
            *self = other;
            return;
        }
        let nnz = usize::try_from(self.cold_root_nnz).unwrap_or(usize::MAX);
        if let Some(rescaled) = other.cold_root_sub_ticks(nnz)
            && rescaled > self.cold_root_sub_ticks
        {
            self.cold_root_sub_ticks = rescaled;
        }
        if let Some(rescaled_eff) = other.effective_resolve_sub_ticks(nnz)
            && rescaled_eff > self.effective_resolve_sub_ticks
        {
            self.effective_resolve_sub_ticks = rescaled_eff;
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn merge_keeps_the_larger_cost_rescaled_by_nonzeros_across_a_ladder() {
        for &nnz in &[40_usize, 5_000, 50_000, 500_000] {
            // A restart on the same model keeps the prior cold cost over a cheap warm re-solve.
            let mut cur = super::LpCostRecord::measured(500, nnz);
            cur.merge(super::LpCostRecord::measured(9_000, nnz));
            assert_eq!(cur.cold_root_sub_ticks(nnz), Some(9_000));
            assert_eq!(cur.effective_resolve_sub_ticks(nnz), Some(9_000));

            // A prior record on twice the nonzeros counts half on the current model.
            let mut halved = super::LpCostRecord::measured(1_000, nnz);
            halved.merge(super::LpCostRecord::measured(9_000, nnz.saturating_mul(2)));
            assert_eq!(halved.cold_root_sub_ticks(nnz), Some(4_500));
            assert_eq!(halved.effective_resolve_sub_ticks(nnz), Some(4_500));

            let mut empty = super::LpCostRecord::default();
            assert_eq!(empty.cold_root_sub_ticks(nnz), None);
            assert_eq!(empty.effective_resolve_sub_ticks(nnz), None);
            empty.merge(super::LpCostRecord::measured(700, nnz));
            assert_eq!(empty.cold_root_sub_ticks(nnz), Some(700));
            assert_eq!(
                empty.cold_root_sub_ticks(nnz.saturating_mul(3)),
                Some(2_100)
            );
            assert_eq!(
                empty.effective_resolve_sub_ticks(nnz.saturating_mul(3)),
                Some(2_100)
            );

            // Fast sifted cold roots preserve the un-starved effective resolve anchor separately.
            let mut anchored = super::LpCostRecord::measured_anchored(400, 4_000, nnz);
            assert_eq!(anchored.cold_root_sub_ticks(nnz), Some(400));
            assert_eq!(anchored.effective_resolve_sub_ticks(nnz), Some(4_000));
            anchored.merge(super::LpCostRecord::measured(1_200, nnz));
            assert_eq!(anchored.cold_root_sub_ticks(nnz), Some(1_200));
            assert_eq!(anchored.effective_resolve_sub_ticks(nnz), Some(4_000));
        }
    }
}
