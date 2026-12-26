//! Chain telescoping step and pure-integer conservation base recording.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use milp_core::domain;
use milp_core::problem::column;
use milp_core::space::validity;
use milp_model::kernel::cut_proof;

use super::chain;
use crate::{env as separate, exact};

/// Aggregated equality rows of a chain, with the linking columns still open.
struct ChainWalk {
    terms: BTreeMap<column::Id, i128>,
    /// Columns of `terms` that link conservation rows.
    links: BTreeSet<column::Id>,
    upper: i128,
    rows: Vec<(cut_proof::RowPremise, i128)>,
    validity: validity::Validity,
    visited: BTreeSet<usize>,
}

/// Next equality of a chain with the multipliers that cancel the link.
struct ChainLink<'a> {
    base: &'a separate::BaseInequality,
    own_mult: i128,
    base_mult: i128,
    validity: validity::Validity,
}

pub(super) fn telescope_from_start(
    env: &separate::SeparationEnv<'_>,
    idx: &chain::ChainIndex<'_>,
    seed: chain::StartSeed,
    work: &mut u64,
    budget: u64,
    candidates: &mut chain::ChainCandidateMap,
) {
    let Some(start) = idx.bases.get(seed.base_idx) else {
        return;
    };
    let mut walk = ChainWalk {
        terms: start.derivation.terms().collect(),
        links: start
            .derivation
            .terms()
            .map(|(col, _)| col)
            .filter(|&col| chain::is_linking_col(env, idx.nonzero_obj, col))
            .collect(),
        upper: start.derivation.upper(),
        rows: start.rows.clone(),
        validity: start.validity,
        visited: BTreeSet::from([seed.eq_idx]),
    };
    *work = work.saturating_add(exact::sweep_ops(walk.terms.len()));

    let mut link_col = seed.link_col;
    while *work < budget && !env.is_cancelled() {
        let Some(link) = walk.next_link(env, idx, link_col) else {
            break;
        };
        if walk.join(env, idx, &link, work).is_none() || walk.links.contains(&link_col) {
            break;
        }
        let Some(next_col) = walk.record(env, idx, seed.endpoint, work, candidates) else {
            break;
        };
        link_col = next_col;
    }
}

impl ChainWalk {
    /// Finds the unvisited tight equality that cancels `link_col`.
    fn next_link<'a>(
        &mut self,
        env: &separate::SeparationEnv<'_>,
        idx: &chain::ChainIndex<'a>,
        link_col: column::Id,
    ) -> Option<ChainLink<'a>> {
        let occurrences = idx.cont_occ.get(&link_col)?;
        let next = occurrences
            .iter()
            .find(|occ| !self.visited.contains(&occ.eq_idx))?;
        if idx.eq_tight.get(next.eq_idx) != Some(&chain::RowTightness::Tight) {
            return None;
        }
        self.visited.insert(next.eq_idx);

        let coeff = *self.terms.get(&link_col)?;
        let pair = idx.eq_pairs.get(next.eq_idx)?;
        let (base_idx, base_coeff) = if (coeff > 0) != (next.coeff_in_upper > 0) {
            (pair.upper_idx, next.coeff_in_upper)
        } else {
            (pair.lower_idx, next.coeff_in_upper.checked_neg()?)
        };
        let base = idx.bases.get(base_idx)?;
        let (own_mult, base_mult) = super::cancelling_multipliers(coeff, base_coeff)?;
        if own_mult > super::MAX_STEP_MULT || base_mult > super::MAX_STEP_MULT {
            return None;
        }

        Some(ChainLink {
            base,
            own_mult,
            base_mult,
            validity: separate::join_validity(self.validity, base.validity, env.scope.lineage)?,
        })
    }

    /// Adds `link` to the chain, leaving the walk unusable on overflow.
    fn join(
        &mut self,
        env: &separate::SeparationEnv<'_>,
        idx: &chain::ChainIndex<'_>,
        link: &ChainLink<'_>,
        work: &mut u64,
    ) -> Option<()> {
        if link.own_mult != 1 {
            *work = work.saturating_add(exact::sweep_ops(
                self.terms.len().saturating_add(self.rows.len()),
            ));
            self.upper = self.upper.checked_mul(link.own_mult)?;
            for coeff in self.terms.values_mut() {
                *coeff = capped(coeff.checked_mul(link.own_mult)?)?;
            }
            self.rows = separate::scaled_rows(&self.rows, link.own_mult)?;
        }

        let base = link.base;
        *work = work.saturating_add(exact::sweep_ops(
            base.derivation.len().saturating_add(base.rows.len()),
        ));
        self.upper = self
            .upper
            .checked_add(base.derivation.upper().checked_mul(link.base_mult)?)?;
        self.rows
            .extend(separate::scaled_rows(&base.rows, link.base_mult)?);
        for (col, coeff) in base.derivation.terms() {
            let known = self.terms.get(&col).copied().unwrap_or(0);
            let sum = capped(known.checked_add(coeff.checked_mul(link.base_mult)?)?)?;
            if sum == 0 {
                self.terms.remove(&col);
                self.links.remove(&col);
            } else {
                self.terms.insert(col, sum);
                if chain::is_linking_col(env, idx.nonzero_obj, col) {
                    self.links.insert(col);
                }
            }
        }
        self.validity = link.validity;
        Some(())
    }

    /// Records the chain once its open links sit at matching bounds, returning the column that
    /// continues it.
    fn record(
        &self,
        env: &separate::SeparationEnv<'_>,
        idx: &chain::ChainIndex<'_>,
        endpoint: Option<(column::Id, domain::Side, i64)>,
        work: &mut u64,
        candidates: &mut chain::ChainCandidateMap,
    ) -> Option<column::Id> {
        let mut start_sub: Option<chain::EndpointSub> = None;
        let mut open: Vec<(column::Id, i128)> = Vec::with_capacity(self.links.len());
        for &col in &self.links {
            let coeff = *self.terms.get(&col)?;
            let Some((_, side, bound)) = endpoint.filter(|&(start, _, _)| start == col) else {
                open.push((col, coeff));
                continue;
            };
            // The start endpoint may only return with the sign that its bound substitutes tightly.
            if (coeff > 0) != (side == domain::Side::Lower) {
                return None;
            }
            start_sub = Some(chain::EndpointSub {
                col,
                coeff,
                side,
                bound,
            });
        }

        match open.as_slice() {
            [] => {
                self.record_base(env, [start_sub, None], work, candidates);
                None
            }
            &[(col, coeff)] => {
                if let Some((side, bound)) = chain::matching_bound_for_coeff(env, col, coeff) {
                    let end_sub = chain::EndpointSub {
                        col,
                        coeff,
                        side,
                        bound,
                    };
                    let subs = [start_sub, Some(end_sub)];
                    if self.record_base(env, subs, work, candidates) {
                        return None;
                    }
                }
                idx.cont_occ
                    .get(&col)
                    .is_some_and(|occ| occ.len() == 2)
                    .then_some(col)
            }
            _ => None,
        }
    }

    /// Keeps the pure-integer row left by `subs` when it is tight and well scaled, returning
    /// whether it is.
    fn record_base(
        &self,
        env: &separate::SeparationEnv<'_>,
        subs: [Option<chain::EndpointSub>; 2],
        work: &mut u64,
        candidates: &mut chain::ChainCandidateMap,
    ) -> bool {
        let mut upper = self.upper;
        let mut validity = self.validity;
        for sub in subs.into_iter().flatten() {
            let Some(delta) = sub.coeff.checked_mul(i128::from(sub.bound)) else {
                return false;
            };
            let Some(next_upper) = upper.checked_sub(delta) else {
                return false;
            };
            upper = next_upper;
            if !separate::column_bound_is_global(env.model.problem, sub.col, sub.side, sub.bound) {
                let Some(joined) =
                    separate::join_validity(validity, env.scope.validity, env.scope.lineage)
                else {
                    return false;
                };
                validity = joined;
            }
        }

        if i64::try_from(upper).is_err() {
            return false;
        }

        let mut terms: Vec<(column::Id, i128)> = Vec::with_capacity(self.terms.len());
        let mut min_abs = u128::MAX;
        let mut max_abs = 0_u128;
        let mut act = 0.0_f64;

        for (&col, &coeff) in &self.terms {
            if subs.iter().flatten().any(|sub| sub.col == col) {
                continue;
            }
            if coeff == 0 || i64::try_from(coeff).is_err() {
                return false;
            }
            let mag = coeff.unsigned_abs();
            min_abs = min_abs.min(mag);
            max_abs = max_abs.max(mag);
            let val = env.relaxation.value(col);
            act += (coeff as f64) * val;
            terms.push((col, coeff));
        }
        *work = work.saturating_add(exact::sweep_ops(terms.len()));

        if terms.len() < 2 || min_abs == 0 || (max_abs / min_abs) > super::MAX_CONSERVATION_DYNAMISM
        {
            return false;
        }
        let slack = ((upper as f64) - act).max(0.0);
        if !slack.is_finite() || slack >= super::CONSERVATION_SLACK_CAP {
            return false;
        }
        let key = (terms.clone(), upper);
        let Some(deriv) = exact::Derivation::raw_exact(terms, upper) else {
            return false;
        };
        let row_len = self.rows.len();
        let cand = separate::BaseInequality::new(deriv, self.rows.clone(), validity);
        match candidates.get_mut(&key) {
            Some(existing) => {
                let new_global = matches!(validity.region(), validity::Region::Global);
                let old_global = matches!(existing.2.validity.region(), validity::Region::Global);
                let better = (new_global && !old_global)
                    || (new_global == old_global
                        && (slack.total_cmp(&existing.0) == Ordering::Less
                            || (slack.total_cmp(&existing.0) == Ordering::Equal
                                && row_len < existing.1)));
                if better {
                    *existing = (slack, row_len, cand);
                }
            }
            None => {
                candidates.insert(key, (slack, row_len, cand));
            }
        }

        true
    }
}

/// Rejects coefficients beyond the chain limit.
fn capped(coeff: i128) -> Option<i128> {
    (coeff.saturating_abs() <= super::MAX_CHAIN_COEFF).then_some(coeff)
}
