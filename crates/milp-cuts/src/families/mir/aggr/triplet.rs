//! Three-row complementarity MIR triplet aggregation over shared fractional binaries.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use milp_core::problem::column;
use milp_core::space::validity;
use milp_core::util;

use super::seed;
use crate::env as separate;
use crate::exact;

const FRAC_BIN_TOL: f64 = 1e-5;

pub(super) fn collect_triplet_bases(
    env: &separate::SeparationEnv<'_>,
    bases: separate::BaseSlices<'_>,
    index: &BTreeMap<column::Id, super::PartnerBuckets>,
    seeds: &[super::SeedRow],
    work: &mut u64,
) -> Vec<separate::BaseInequality> {
    let budget = env.control.budget;
    let mut scan = TripletScan {
        env,
        bases,
        index,
        bins: vec![None; bases.len()],
        merge_buf: Vec::new(),
    };
    let mut found: Vec<(usize, super::ScoredBase)> = Vec::new();
    for (pos, row) in seeds.iter().enumerate() {
        if env.must_stop(*work) {
            break;
        }
        let Some(base) = bases.get(row.base_idx) else {
            continue;
        };
        let deadline = super::fair_deadline(*work, budget, seeds.len().saturating_sub(pos));
        *work = work.saturating_add(exact::sweep_ops(base.derivation.len()));
        let targets = seed::ranked_targets(env, base, index);
        if targets.len() < 2 || *work >= deadline {
            continue;
        }
        scan.load_bins(row.base_idx, base, work);
        if let Some(best) = scan.best_for_seed((row.base_idx, base), &targets, work, deadline) {
            found.push((row.base_idx, best));
        }
    }

    util::sort_by_score_desc(
        &mut found,
        |(_, scored)| scored.eff_sq,
        |(idx, scored)| (scored.bad_cont, scored.base.derivation.len(), *idx),
    );
    found.into_iter().map(|(_, scored)| scored.base).collect()
}

/// Base with its index in the shared list.
type IndexedBase<'a> = (usize, &'a separate::BaseInequality);

/// Seed and first partner, waiting for the row that cancels what remains of two columns.
struct PartialTriplet<'a> {
    seed: IndexedBase<'a>,
    first: IndexedBase<'a>,
    targets: [seed::Target; 2],
    /// Coefficients of the first partner in both target columns.
    first_coeffs: (i128, i128),
    validity: Option<validity::Validity>,
}

struct TripletScan<'a> {
    env: &'a separate::SeparationEnv<'a>,
    bases: separate::BaseSlices<'a>,
    index: &'a BTreeMap<column::Id, super::PartnerBuckets>,
    /// Fractional binary columns by base, filled on first use.
    bins: Vec<Option<Vec<column::Id>>>,
    merge_buf: Vec<(column::Id, i128)>,
}

impl<'a> TripletScan<'a> {
    fn load_bins(&mut self, idx: usize, base: &separate::BaseInequality, work: &mut u64) {
        if let Some(slot) = self.bins.get_mut(idx)
            && slot.is_none()
        {
            *work = work.saturating_add(exact::sweep_ops(base.derivation.len()));
            *slot = Some(fractional_binary_cols(self.env, base));
        }
    }

    fn bins(&self, idx: usize) -> &[column::Id] {
        self.bins.get(idx).and_then(Option::as_deref).unwrap_or(&[])
    }

    /// Best triplet over every pair of `targets`, sharing the seed's work evenly among the pairs.
    fn best_for_seed(
        &mut self,
        seed: IndexedBase<'a>,
        targets: &[seed::Target],
        work: &mut u64,
        deadline: u64,
    ) -> Option<super::ScoredBase> {
        let total_pairs = targets
            .len()
            .saturating_mul(targets.len().saturating_sub(1))
            / 2;
        let pairs = targets.iter().enumerate().flat_map(|(idx, &first)| {
            targets
                .iter()
                .skip(idx + 1)
                .map(move |&other| [first, other])
        });
        let mut best = None;
        for (pos, pair) in pairs.enumerate() {
            if *work >= deadline || self.env.is_cancelled() {
                break;
            }
            let pair_deadline =
                super::fair_deadline(*work, deadline, total_pairs.saturating_sub(pos));
            self.scan_pair(seed, pair, &mut best, work, pair_deadline);
        }

        best
    }

    fn scan_pair(
        &mut self,
        seed: IndexedBase<'a>,
        targets: [seed::Target; 2],
        best: &mut Option<super::ScoredBase>,
        work: &mut u64,
        deadline: u64,
    ) {
        let index = self.index;
        let [Some(first_partners), Some(second_partners)] = targets.map(|target| {
            index
                .get(&target.col)
                .map(|bucket| bucket.opposing(target.coeff))
        }) else {
            return;
        };
        let [v1, v2] = targets.map(|target| target.col);
        for (pos, partner) in first_partners.iter().enumerate() {
            if *work >= deadline || self.env.is_cancelled() {
                break;
            }
            let first_deadline =
                super::fair_deadline(*work, deadline, first_partners.len().saturating_sub(pos));
            let first_idx = partner.base_idx;
            let Some(first) = self.bases.get(first_idx).filter(|_| first_idx != seed.0) else {
                *work = work.saturating_add(1);
                continue;
            };
            self.load_bins(first_idx, first, work);
            let partial = PartialTriplet {
                seed,
                first: (first_idx, first),
                targets,
                first_coeffs: super::pair_coeffs(&first.derivation, v1, v2),
                validity: separate::join_validity(
                    seed.1.validity,
                    first.validity,
                    self.env.scope.lineage,
                ),
            };
            self.scan_second(&partial, second_partners, best, work, first_deadline);
        }
    }

    /// Completes `partial` with every partner that shares a fractional binary with the others.
    fn scan_second(
        &mut self,
        partial: &PartialTriplet<'a>,
        partners: &[super::Partner],
        best: &mut Option<super::ScoredBase>,
        work: &mut u64,
        deadline: u64,
    ) {
        let (seed_idx, first_idx) = (partial.seed.0, partial.first.0);
        let seed_bins = self.bins(seed_idx);
        let first_bins = self.bins(first_idx);
        let is_linked = has_common_col(seed_bins, first_bins);
        let link_ops = util::sat_u64(
            seed_bins
                .len()
                .saturating_add(first_bins.len())
                .div_ceil(8)
                .max(1),
        );
        for partner in partners {
            if *work >= deadline || self.env.is_cancelled() {
                break;
            }
            let idx = partner.base_idx;
            let is_new = idx != seed_idx && idx != first_idx;
            let Some(second) = self.bases.get(idx).filter(|_| is_new) else {
                *work = work.saturating_add(1);
                continue;
            };
            self.load_bins(idx, second, work);
            *work = work.saturating_add(link_ops);
            if !is_linked
                && !has_common_col(self.bins(seed_idx), self.bins(idx))
                && !has_common_col(self.bins(first_idx), self.bins(idx))
            {
                continue;
            }
            if let Some(found) = self.evaluate(partial, second, work, deadline)
                && found.eff_sq > 0.0
                && best
                    .as_ref()
                    .is_none_or(|known| found.cmp_rank(known).is_lt())
            {
                *best = Some(found);
            }
        }
    }

    fn evaluate(
        &mut self,
        partial: &PartialTriplet<'a>,
        second: &separate::BaseInequality,
        work: &mut u64,
        deadline: u64,
    ) -> Option<super::ScoredBase> {
        *work = work.saturating_add(1);
        let [t1, t2] = partial.targets;
        let (p1, q1) = partial.first_coeffs;
        let (p2, q2) = super::pair_coeffs(&second.derivation, t2.col, t1.col);
        let weights = super::solve_two_row_weights(t1.coeff, t2.coeff, p1, q1, p2, q2)?;
        let validity =
            separate::join_validity(partial.validity?, second.validity, self.env.scope.lineage)?;

        let (seed, first) = (partial.seed.1, partial.first.1);
        let combine_scan = seed
            .derivation
            .len()
            .saturating_add(first.derivation.len())
            .saturating_add(second.derivation.len());
        *work = work.saturating_add(util::sat_u64(combine_scan.div_ceil(8).max(1)));
        let derivation = super::combine_three_derivations(
            &seed.derivation,
            &first.derivation,
            &second.derivation,
            weights,
            (t1.col, t2.col),
            &mut self.merge_buf,
        )?;
        *work = work.saturating_add(util::sat_u64(derivation.len()));
        let mut rows = separate::scaled_rows(&seed.rows, weights.0)?;
        rows.extend(separate::scaled_rows(&first.rows, weights.1)?);
        rows.extend(separate::scaled_rows(&second.rows, weights.2)?);
        let combined = separate::BaseInequality {
            derivation,
            rows,
            validity,
        };

        Some(super::score_candidate(
            self.env, self.bases, combined, work, deadline,
        ))
    }
}

fn fractional_binary_cols(
    env: &separate::SeparationEnv<'_>,
    base: &separate::BaseInequality,
) -> Vec<column::Id> {
    base.derivation
        .terms()
        .map(|(col, _)| col)
        .filter(|&col| {
            let val = env.relaxation.value(col);
            env.is_binary(col) && val > FRAC_BIN_TOL && val < 1.0 - FRAC_BIN_TOL
        })
        .collect()
}

fn has_common_col(left: &[column::Id], right: &[column::Id]) -> bool {
    let mut i = 0_usize;
    let mut j = 0_usize;
    while let (Some(&l), Some(&r)) = (left.get(i), right.get(j)) {
        match l.cmp(&r) {
            Ordering::Less => i = i.saturating_add(1),
            Ordering::Greater => j = j.saturating_add(1),
            Ordering::Equal => return true,
        }
    }

    false
}
