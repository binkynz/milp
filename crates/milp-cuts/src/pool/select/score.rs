//! Precomputed cut metrics, zero-drift scoring, and orthogonal cosine filtering.

use milp_core::problem::{self, column};
use milp_model::kernel::cut;

const DENSE_SCRATCH_MAX_COLS: usize = 262_144;
pub(super) const DENSE_SCRATCH_MIN_CHECKS: usize = 4;

/// Cached structural and Euclidean metadata for a canonical [`cut::Cut`].
#[derive(Clone, Copy, Debug)]
pub(super) struct CutHeader {
    pub(super) norm: f64,
    mask: u64,
    pub(super) digest: u64,
    pub(super) support: usize,
    first_col: u32,
    last_col: u32,
}

/// Borrowed active LP cut paired with its precomputed [`CutHeader`] and term slice.
#[derive(Clone, Copy)]
pub(super) struct ActiveCut<'a> {
    pub(super) terms: &'a [(column::Id, i64)],
    pub(super) header: CutHeader,
}

/// Single-pass dynamism, maximum coefficient, and [`CutHeader`] scan output.
#[derive(Clone, Copy, Debug)]
pub(super) struct TermStats {
    pub(super) max_abs: u64,
    pub(super) dynamism: Option<u128>,
    pub(super) header: CutHeader,
}

impl CutHeader {
    pub(super) fn from_terms(terms: &[(column::Id, i64)], hash: cut::CutHash, norm: f64) -> Self {
        let first_col = terms.first().map_or(u32::MAX, |&(c, _)| c.get());
        let last_col = terms.last().map_or(0, |&(c, _)| c.get());
        Self {
            norm,
            mask: hash.mask,
            digest: hash.digest,
            support: terms.len(),
            first_col,
            last_col,
        }
    }

    #[inline]
    const fn mask_disjoint(&self, other: &Self) -> bool {
        (self.mask & other.mask) == 0
    }

    #[inline]
    const fn range_disjoint(&self, other: &Self) -> bool {
        self.last_col < other.first_col || other.last_col < self.first_col
    }

    #[inline]
    const fn norms_valid(&self, other: &Self) -> bool {
        self.norm > 0.0 && other.norm > 0.0 && self.norm.is_finite() && other.norm.is_finite()
    }
}

/// Scans `cut.terms()` once to compute `max_abs`, `dynamism`, Euclidean norm, and column bounds.
/// Preserves the exact left-to-right IEEE 754 summation order of [`cut::Cut::norm`].
pub(super) fn scan_term_stats(c: &cut::Cut) -> TermStats {
    let terms = c.terms();
    let mut min_abs = u128::MAX;
    let mut max_abs_u128 = 0_u128;
    let mut max_abs = 0_u64;
    let mut sq_sum = 0.0_f64;
    for &(_, coeff) in terms {
        let abs_u64 = coeff.unsigned_abs();
        let abs_u128 = u128::from(abs_u64);
        if abs_u64 > max_abs {
            max_abs = abs_u64;
        }
        if abs_u128 < min_abs {
            min_abs = abs_u128;
        }
        if abs_u128 > max_abs_u128 {
            max_abs_u128 = abs_u128;
        }
        let v = coeff as f64;
        sq_sum += v * v;
    }
    let dynamism = (max_abs_u128 > 0 && min_abs > 0).then_some(max_abs_u128 / min_abs);
    let header = CutHeader::from_terms(terms, c.hash(), sq_sum.sqrt());
    TermStats {
        max_abs,
        dynamism,
        header,
    }
}

/// Evaluates signed normalized violation using a precomputed Euclidean norm.
pub(super) fn efficacy_with_norm(
    terms: &[(column::Id, i64)],
    upper: i64,
    norm: f64,
    point: &[f64],
) -> f64 {
    if !norm.is_finite() || norm <= 0.0 {
        return 0.0;
    }
    let activity: f64 = terms
        .iter()
        .map(|&(col, coeff)| (coeff as f64) * point.get(col.slot()).copied().unwrap_or(0.0))
        .sum();
    let viol = activity - (upper as f64);
    if viol.is_finite() { viol / norm } else { 0.0 }
}

/// Reusable stamped dense accumulator enabling exact ascending-column dot products without
/// merge-join branch mispredictions when comparing one candidate against many cuts.
pub(super) struct DotScratch {
    values: Vec<f64>,
    stamps: Vec<u32>,
    current_stamp: u32,
    loaded: bool,
}

impl DotScratch {
    pub(super) const fn new() -> Self {
        Self {
            values: Vec::new(),
            stamps: Vec::new(),
            current_stamp: 0,
            loaded: false,
        }
    }

    pub(super) fn clear_loaded(&mut self) {
        self.loaded = false;
    }

    pub(super) fn load(&mut self, terms: &[(column::Id, i64)], col_count: usize) -> bool {
        self.loaded = false;
        if col_count == 0 || col_count > DENSE_SCRATCH_MAX_COLS {
            return false;
        }
        if self.stamps.len() < col_count {
            self.values.resize(col_count, 0.0);
            self.stamps.resize(col_count, 0);
        }
        let next = self.current_stamp.wrapping_add(1);
        if next == 0 {
            self.stamps.fill(0);
            self.current_stamp = 1;
        } else {
            self.current_stamp = next;
        }
        let stamp = self.current_stamp;
        for &(col, coeff) in terms {
            let slot = col.slot();
            let (Some(s_ref), Some(v_ref)) = (self.stamps.get_mut(slot), self.values.get_mut(slot))
            else {
                return false;
            };
            *s_ref = stamp;
            *v_ref = coeff as f64;
        }
        self.loaded = true;
        true
    }

    #[inline]
    fn is_loaded(&self) -> bool {
        self.loaded
    }

    /// Computes exact dot product against sorted `other_terms` in strictly ascending column order.
    fn dot_with(&self, other_terms: &[(column::Id, i64)]) -> f64 {
        let stamp = self.current_stamp;
        let mut dot = 0.0_f64;
        for &(col, coeff) in other_terms {
            let slot = col.slot();
            if self.stamps.get(slot).copied() == Some(stamp)
                && let Some(&a_val) = self.values.get(slot)
            {
                dot += a_val * (coeff as f64);
            }
        }
        dot
    }
}

fn dot_merge(a_terms: &[(column::Id, i64)], b_terms: &[(column::Id, i64)]) -> f64 {
    let mut dot = 0.0_f64;
    let mut left = a_terms;
    let mut right = b_terms;
    while let (Some((&(c1, a1), l_rest)), Some((&(c2, a2), r_rest))) =
        (left.split_first(), right.split_first())
    {
        if c1 == c2 {
            dot += (a1 as f64) * (a2 as f64);
            left = l_rest;
            right = r_rest;
        } else if c1 < c2 {
            left = l_rest;
        } else {
            right = r_rest;
        }
    }
    dot
}

#[inline]
fn parallelism_with_scratch(
    cand_terms: &[(column::Id, i64)],
    cand_header: &CutHeader,
    prev_terms: &[(column::Id, i64)],
    prev_header: &CutHeader,
    scratch: &DotScratch,
) -> f64 {
    if cand_header.range_disjoint(prev_header) || !cand_header.norms_valid(prev_header) {
        return 0.0;
    }
    let dot = if scratch.is_loaded() {
        scratch.dot_with(prev_terms)
    } else {
        dot_merge(cand_terms, prev_terms)
    };
    (dot.abs() / (cand_header.norm * prev_header.norm)).clamp(0.0, 1.0)
}

pub(super) fn is_ortho(
    cand_terms: &[(column::Id, i64)],
    cand_header: &CutHeader,
    prev_terms: &[(column::Id, i64)],
    prev_header: &CutHeader,
    sim_limit: f64,
    scratch: &DotScratch,
    work_ops: &mut u64,
) -> bool {
    // Fast 64-bit hash-mask pre-check skips dot-product entirely when column masks are disjoint.
    if prev_header.mask_disjoint(cand_header) {
        return true;
    }
    *work_ops = work_ops.saturating_add(
        u64::try_from(
            prev_header
                .support
                .min(cand_header.support)
                .div_ceil(8)
                .max(1),
        )
        .unwrap_or(1),
    );
    parallelism_with_scratch(cand_terms, cand_header, prev_terms, prev_header, scratch) <= sim_limit
}

fn fold_max_cosine(max_cos: f64, sim: f64) -> f64 {
    if !sim.is_finite() || !max_cos.is_finite() {
        f64::NAN
    } else if sim > max_cos {
        sim
    } else {
        max_cos
    }
}

pub(super) fn max_cosine_against(
    cand_terms: &[(column::Id, i64)],
    cand_header: &CutHeader,
    cuts: &[ActiveCut<'_>],
    scratch: &mut DotScratch,
    col_count: usize,
    work_ops: &mut u64,
) -> f64 {
    scratch.clear_loaded();
    if cuts.len() >= DENSE_SCRATCH_MIN_CHECKS {
        let _ = scratch.load(cand_terms, col_count);
    }
    let mut max_cos = 0.0_f64;
    for prev in cuts {
        if prev.header.mask_disjoint(cand_header) {
            continue;
        }
        *work_ops = work_ops.saturating_add(
            u64::try_from(
                prev.header
                    .support
                    .min(cand_header.support)
                    .div_ceil(8)
                    .max(1),
            )
            .unwrap_or(1),
        );
        let sim =
            parallelism_with_scratch(cand_terms, cand_header, prev.terms, &prev.header, scratch);
        max_cos = fold_max_cosine(max_cos, sim);
    }
    scratch.clear_loaded();
    max_cos
}

pub(super) fn integer_support_ratio(
    terms: &[(column::Id, i64)],
    problem: &problem::Problem,
) -> f64 {
    let columns = problem.columns();
    let int_count = terms
        .iter()
        .filter(|&&(col, _)| {
            columns
                .get(col)
                .is_some_and(|c| c.integrality() == column::Integrality::Integer)
        })
        .count();

    (int_count as f64) / (terms.len().max(1) as f64)
}

pub(super) fn incumbent_clearance_factor(
    terms: &[(column::Id, i64)],
    upper: i64,
    norm: f64,
    incumbent: Option<&[f64]>,
    work_ops: &mut u64,
) -> f64 {
    let Some(inc) = incumbent else {
        return 1.0;
    };
    *work_ops = work_ops.saturating_add(u64::try_from(terms.len().div_ceil(8).max(1)).unwrap_or(1));
    if !norm.is_finite() || norm <= 0.0 {
        return 1.0;
    }
    let inc_act: f64 = terms
        .iter()
        .map(|&(col, coeff)| (coeff as f64) * inc.get(col.slot()).copied().unwrap_or(0.0))
        .sum();
    let inc_slack = (upper as f64) - inc_act;
    if !inc_slack.is_finite() {
        return 1.0;
    }
    let dist = (inc_slack / norm).max(0.0);

    1.0 - super::INCUMBENT_NEARNESS_PENALTY / (1.0 + dist)
}

#[cfg(test)]
mod tests {
    use milp_core::domain;
    use milp_core::problem::{column, constraint};
    use milp_core::space::{node, validity};
    use milp_model::kernel::{cut, cut_proof};

    #[test]
    fn fold_max_cosine_propagates_non_finite_values() {
        assert!(super::fold_max_cosine(0.25, f64::NAN).is_nan());
        assert!(super::fold_max_cosine(0.25, f64::INFINITY).is_nan());
        assert!(super::fold_max_cosine(0.25, f64::NEG_INFINITY).is_nan());
        assert!(super::fold_max_cosine(f64::NAN, 0.1).is_nan());
        let nan_within_limit = super::fold_max_cosine(0.25, f64::NAN) <= 0.99;
        assert!(!nan_within_limit);
        assert_eq!(super::fold_max_cosine(0.25, 0.6), 0.6);
        assert_eq!(super::fold_max_cosine(0.6, 0.25), 0.6);
    }

    #[test]
    fn scratch_dot_matches_merge_and_cut_parallelism() {
        let proof = cut_proof::CutProof::combined(
            validity::ValidityGuard::from_authorized(
                validity::Validity::below(node::NodeId::new(0, 0)),
                false,
            ),
            cut_proof::CombinedProof::new(
                vec![(
                    cut_proof::RowPremise::problem(
                        constraint::Id::new(0),
                        domain::Side::Upper,
                        1,
                        1,
                    ),
                    1,
                )],
                Vec::new(),
                1,
                cut_proof::RoundMode::Exact,
            ),
        );
        let a = cut::Cut::new(
            cut::SeparatorSlot::Mir,
            vec![
                (column::Id::new(0), 3),
                (column::Id::new(2), -7),
                (column::Id::new(5), 11),
                (column::Id::new(9), 13),
            ],
            4,
            proof.clone(),
        )
        .expect("a");
        let b = cut::Cut::new(
            cut::SeparatorSlot::Flow,
            vec![
                (column::Id::new(1), 5),
                (column::Id::new(2), 4),
                (column::Id::new(5), -2),
                (column::Id::new(12), 19),
            ],
            3,
            proof,
        )
        .expect("b");
        let ha = super::scan_term_stats(&a).header;
        let hb = super::scan_term_stats(&b).header;
        assert_eq!(ha.norm.to_bits(), a.norm().to_bits());
        assert_eq!(hb.norm.to_bits(), b.norm().to_bits());

        let expected = a.parallelism(&b);
        let mut scratch = super::DotScratch::new();
        let merge_val = super::parallelism_with_scratch(a.terms(), &ha, b.terms(), &hb, &scratch);
        assert!(scratch.load(a.terms(), 16));
        let dense_val = super::parallelism_with_scratch(a.terms(), &ha, b.terms(), &hb, &scratch);
        assert_eq!(merge_val.to_bits(), expected.to_bits());
        assert_eq!(dense_val.to_bits(), expected.to_bits());
    }

    #[test]
    fn scratch_handles_out_of_range_fallback_resize_and_stamp_wrap() {
        let proof = cut_proof::CutProof::combined(
            validity::ValidityGuard::from_authorized(
                validity::Validity::below(node::NodeId::new(0, 0)),
                false,
            ),
            cut_proof::CombinedProof::new(
                vec![(
                    cut_proof::RowPremise::problem(
                        constraint::Id::new(0),
                        domain::Side::Upper,
                        1,
                        1,
                    ),
                    1,
                )],
                Vec::new(),
                1,
                cut_proof::RoundMode::Exact,
            ),
        );
        let first = cut::Cut::new(
            cut::SeparatorSlot::Mir,
            vec![(column::Id::new(0), 5), (column::Id::new(3), 7)],
            2,
            proof.clone(),
        )
        .expect("first");
        let second = cut::Cut::new(
            cut::SeparatorSlot::Flow,
            vec![(column::Id::new(6), 11)],
            2,
            proof.clone(),
        )
        .expect("second");
        let probe = cut::Cut::new(
            cut::SeparatorSlot::Knapsack,
            vec![(column::Id::new(0), 1), (column::Id::new(3), 2)],
            1,
            proof,
        )
        .expect("probe");
        let h_first = super::scan_term_stats(&first).header;
        let h_second = super::scan_term_stats(&second).header;
        let h_probe = super::scan_term_stats(&probe).header;

        // 1. Out-of-range fallback when col.slot() >= col_count.
        let mut scratch = super::DotScratch::new();
        assert!(!scratch.load(first.terms(), 2));
        assert!(!scratch.is_loaded());
        let fallback_val = super::parallelism_with_scratch(
            first.terms(),
            &h_first,
            probe.terms(),
            &h_probe,
            &scratch,
        );
        assert_eq!(fallback_val.to_bits(), first.parallelism(&probe).to_bits());

        // 2. Load at smaller col_count (stamp == 1), then resize to larger col_count:
        //    previous slots must not collide with the new cut's stamp.
        assert!(scratch.load(first.terms(), 4));
        assert_eq!(
            super::parallelism_with_scratch(
                first.terms(),
                &h_first,
                probe.terms(),
                &h_probe,
                &scratch,
            )
            .to_bits(),
            first.parallelism(&probe).to_bits()
        );
        assert!(scratch.load(second.terms(), 8));
        assert_eq!(
            super::parallelism_with_scratch(
                second.terms(),
                &h_second,
                probe.terms(),
                &h_probe,
                &scratch,
            )
            .to_bits(),
            0.0_f64.to_bits()
        );

        // 3. Stamp wraparound from u32::MAX clears old stamps and avoids stale reads.
        scratch.current_stamp = u32::MAX;
        assert!(scratch.load(second.terms(), 8));
        assert_eq!(scratch.current_stamp, 1);
        assert_eq!(
            super::parallelism_with_scratch(
                second.terms(),
                &h_second,
                probe.terms(),
                &h_probe,
                &scratch,
            )
            .to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(
            super::parallelism_with_scratch(
                second.terms(),
                &h_second,
                second.terms(),
                &h_second,
                &scratch,
            )
            .to_bits(),
            1.0_f64.to_bits()
        );
    }
}
