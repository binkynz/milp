//! Active-cut indexing, pool deduplication, and dynamism-bounded candidate tightening.

use std::collections::BTreeMap;

use milp_core::problem::column;
use milp_core::row_origin;
use milp_model::kernel::cut;

use super::score;
use crate::{env, exact, pool};

pub(super) enum PoolLookup {
    Dominated,
    Unique {
        superseded_dormant: Option<row_origin::RowRef>,
    },
}

/// Builds the active-cut digest index and pre-filters violated active cuts in a single pass.
pub(super) fn build_active_index<'a>(
    active_cuts: &'a [env::ActiveCutSnapshot<'a>],
    point: &[f64],
    work_ops: &mut u64,
) -> (BTreeMap<u64, Vec<&'a cut::Cut>>, Vec<score::ActiveCut<'a>>) {
    let mut existing_by_digest: BTreeMap<u64, Vec<&'a cut::Cut>> = BTreeMap::new();
    let mut violated_active_cuts: Vec<score::ActiveCut<'a>> = Vec::new();
    *work_ops = work_ops.saturating_add(u64::try_from(active_cuts.len()).unwrap_or(0).div_ceil(4));
    for active in active_cuts {
        let Some(c) = active.cut else {
            continue;
        };
        let hash = c.hash();
        existing_by_digest.entry(hash.digest).or_default().push(c);
        let terms = c.terms();
        let norm = c.norm();
        let eff = score::efficacy_with_norm(terms, c.upper(), norm, point);
        if eff.is_finite() && eff > super::ACTIVE_CUT_VIOL_TOL {
            violated_active_cuts.push(score::ActiveCut {
                terms,
                header: score::CutHeader::from_terms(terms, hash, norm),
            });
        }
    }
    (existing_by_digest, violated_active_cuts)
}

pub(super) fn match_existing_or_pool(
    existing_by_digest: &BTreeMap<u64, Vec<&cut::Cut>>,
    cut_pool: Option<&pool::CutPool>,
    dedup_scope: super::PoolDedupScope,
    cand: &cut::Cut,
    digest: u64,
    work_ops: &mut u64,
) -> PoolLookup {
    if existing_by_digest.get(&digest).is_some_and(|bucket| {
        bucket.iter().any(|existing| {
            *work_ops = work_ops.saturating_add(1);
            existing.terms() == cand.terms()
                && existing.upper() <= cand.upper()
                && existing.validity() == cand.validity()
        })
    }) {
        return PoolLookup::Dominated;
    }

    let mut superseded_dormant = None;
    if let Some(pool_ref) = cut_pool {
        for entry in pool_ref.entries_with_digest(digest) {
            if let Some(res) =
                inspect_pool_entry(entry, dedup_scope, cand, &mut superseded_dormant, work_ops)
            {
                return res;
            }
        }
    }

    PoolLookup::Unique { superseded_dormant }
}

fn inspect_pool_entry(
    entry: &pool::PoolEntry,
    dedup_scope: super::PoolDedupScope,
    cand: &cut::Cut,
    superseded_dormant: &mut Option<row_origin::RowRef>,
    work_ops: &mut u64,
) -> Option<PoolLookup> {
    *work_ops = work_ops.saturating_add(1);
    if entry.cut().terms() == cand.terms() && entry.cut().validity() == cand.validity() {
        if (entry.state() == pool::PoolEntryState::ActiveInLp
            || dedup_scope == super::PoolDedupScope::AllEntries)
            && entry.cut().upper() <= cand.upper()
        {
            return Some(PoolLookup::Dominated);
        }
        if cand.upper() < entry.cut().upper()
            && entry.state() == pool::PoolEntryState::Dormant
            && superseded_dormant.is_none()
        {
            *superseded_dormant = Some(entry.row_ref());
        }
    }
    None
}

/// Attempts dynamism-bounded exact tightening of `cand` without cloning its proof unless the
/// exact derivation succeeds.
pub(super) fn try_tighten_candidate(
    cand: &cut::Cut,
    req: &super::SelectionRequest<'_>,
    tighten_dyn_limit: u128,
) -> Option<cut::Cut> {
    let deriv_terms: Vec<(column::Id, i128)> = cand
        .terms()
        .iter()
        .map(|&(c, a)| (c, i128::from(a)))
        .collect();
    let deriv = exact::Derivation::raw_exact(deriv_terms, i128::from(cand.upper()))?;
    let proof = cand.proof().clone();
    deriv.build_cut_bounded_dynamism_with_fallback(
        cand.slot(),
        exact::FallbackContext {
            problem: req.relaxation.problem,
            bound_sides: req.relaxation.col_sides,
            lineage: req.relaxation.lineage,
            node_validity: req.relaxation.node_validity,
            certified: req.certified,
        },
        proof,
        tighten_dyn_limit,
        |_, _| None,
    )
}
