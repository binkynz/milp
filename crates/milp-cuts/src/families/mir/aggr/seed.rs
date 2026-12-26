//! Seed row continuous-variable elimination and penalty scoring for MIR aggregation.

use std::collections::BTreeMap;

use milp_core::problem::column;
use milp_core::util;

use crate::env as separate;
use crate::exact;

/// Continuous column of a row that some tight row can cancel.
#[derive(Clone, Copy)]
pub(super) struct Target {
    pub(super) col: column::Id,
    pub(super) coeff: i128,
    /// Whether the column has no usable bound at all, with its distance from the nearer one.
    penalty: Option<(bool, f64)>,
}

/// Cancellable continuous columns of `base`, worst bounded first.
pub(super) fn ranked_targets(
    env: &separate::SeparationEnv<'_>,
    base: &separate::BaseInequality,
    index: &BTreeMap<column::Id, super::PartnerBuckets>,
) -> Vec<Target> {
    let mut targets: Vec<Target> = base
        .derivation
        .terms()
        .filter(|&(col, coeff)| {
            separate::is_continuous_column(env.model.problem, col)
                && index
                    .get(&col)
                    .is_some_and(|bucket| !bucket.opposing(coeff).is_empty())
        })
        .map(|(col, coeff)| Target {
            col,
            coeff,
            penalty: continuous_penalty(env, col, coeff, env.relaxation.value(col)),
        })
        .collect();
    targets.sort_by(|l, r| {
        let (l_unbounded, l_score) = l.penalty.unwrap_or((false, 0.0));
        let (r_unbounded, r_score) = r.penalty.unwrap_or((false, 0.0));
        r_unbounded
            .cmp(&l_unbounded)
            .then_with(|| r_score.total_cmp(&l_score))
            .then_with(|| r.coeff.unsigned_abs().cmp(&l.coeff.unsigned_abs()))
            .then_with(|| l.col.cmp(&r.col))
    });

    targets
}

/// Row under aggregation with the partners already added to it.
struct Elimination<'a> {
    env: &'a separate::SeparationEnv<'a>,
    bases: separate::BaseSlices<'a>,
    index: &'a BTreeMap<column::Id, super::PartnerBuckets>,
    current: separate::BaseInequality,
    used: Vec<usize>,
}

pub(super) fn aggregate_seed(
    env: &separate::SeparationEnv<'_>,
    seed: &separate::BaseInequality,
    bases: separate::BaseSlices<'_>,
    index: &BTreeMap<column::Id, super::PartnerBuckets>,
    work: &mut u64,
    seed_deadline: u64,
) -> Option<separate::BaseInequality> {
    let mut row = Elimination {
        env,
        bases,
        index,
        current: seed.clone(),
        used: Vec::new(),
    };
    let mut best: Option<(f64, separate::BaseInequality)> = None;
    for _step in 0..super::AGGR_CHAIN_DEPTH {
        if *work >= seed_deadline || env.is_cancelled() {
            break;
        }
        let Some((partner_idx, next)) = row.best_step(work, seed_deadline) else {
            break;
        };
        row.used.push(partner_idx);
        if next.eff_sq > 0.0
            && best
                .as_ref()
                .is_none_or(|&(eff_sq, _)| next.eff_sq > eff_sq)
        {
            best = Some((next.eff_sq, next.base.clone()));
        }
        row.current = next.base;
    }

    best.map(|(_, base)| base)
}

impl Elimination<'_> {
    /// Best row reached by cancelling one badly bounded column with one partner, which is
    /// returned by index.
    fn best_step(&self, work: &mut u64, deadline: u64) -> Option<(usize, super::ScoredBase)> {
        let env = self.env;
        *work = work.saturating_add(exact::sweep_ops(self.current.derivation.len()));
        let mut targets = ranked_targets(env, &self.current, self.index);
        targets.retain(|target| target.penalty.is_some());

        let mut best: Option<(usize, super::ScoredBase)> = None;
        for (pos, target) in targets.iter().enumerate() {
            if *work >= deadline || env.is_cancelled() {
                break;
            }
            let target_deadline =
                super::fair_deadline(*work, deadline, targets.len().saturating_sub(pos));
            let Some(bucket) = self.index.get(&target.col) else {
                continue;
            };
            for partner in bucket.opposing(target.coeff) {
                if *work >= target_deadline || env.is_cancelled() {
                    break;
                }
                *work = work.saturating_add(1);
                if self.used.contains(&partner.base_idx) {
                    continue;
                }
                let Some(combined) = self.combine(target.coeff, partner, work) else {
                    continue;
                };
                let found =
                    super::score_candidate(env, self.bases, combined, work, target_deadline);
                let is_better = best.as_ref().is_none_or(|(best_idx, known)| {
                    found
                        .cmp_rank(known)
                        .then_with(|| partner.base_idx.cmp(best_idx))
                        .is_lt()
                });
                if is_better {
                    best = Some((partner.base_idx, found));
                }
            }
        }

        best
    }

    /// Adds the multiple of `partner` that cancels a column of coefficient `coeff`.
    fn combine(
        &self,
        coeff: i128,
        partner: &super::Partner,
        work: &mut u64,
    ) -> Option<separate::BaseInequality> {
        let other = self.bases.get(partner.base_idx)?;
        let (own_mult, other_mult) = super::cancelling_multipliers(coeff, partner.coeff)?;
        let derivation = self
            .current
            .derivation
            .scale(own_mult)?
            .plus(&other.derivation, other_mult)?;
        if derivation.is_empty() {
            return None;
        }
        let validity = separate::join_validity(
            self.current.validity,
            other.validity,
            self.env.scope.lineage,
        )?;
        *work = work.saturating_add(util::sat_u64(derivation.len()));
        let mut rows = separate::scaled_rows(&self.current.rows, own_mult)?;
        rows.extend(separate::scaled_rows(&other.rows, other_mult)?);

        Some(separate::BaseInequality {
            derivation,
            rows,
            validity,
        })
    }
}

pub(super) fn continuous_penalty(
    env: &separate::SeparationEnv<'_>,
    col: column::Id,
    coeff: i128,
    val: f64,
) -> Option<(bool, f64)> {
    let sides = env.relaxation.col_sides.get(col.slot())?;
    let (lo, hi) = (sides.exact_lower(), sides.exact_upper());
    let has_vub =
        crate::vub::vub_of_col(env.vubs(), col, env.scope.level, env.scope.lineage).is_some();
    if lo.is_none() && hi.is_none() && !has_vub {
        return Some((true, 100.0 + (coeff.abs() as f64)));
    }
    let dist_lo = lo.map_or(f64::INFINITY, |l| (val - (l as f64)).max(0.0));
    let dist_hi = hi.map_or(f64::INFINITY, |u| ((u as f64) - val).max(0.0));
    let min_dist = dist_lo.min(dist_hi);

    (min_dist > super::BOUND_DIST_EPS).then_some((false, min_dist))
}
