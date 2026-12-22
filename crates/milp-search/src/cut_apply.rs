//! Shared cut-round LP-application glue unifying active snapshots, tableau row mappings,
//! hard active-NNZ capping, batch row appending, dynamic cut reference binding, and pool
//! activation across root and tree-node cut loops.

use std::collections::BTreeMap;

use milp_core::problem::column;
use milp_core::{domain, row_origin};
use milp_cuts::env;
use milp_cuts::pool;
use milp_model::kernel::cut;
use milp_model::lp_bridge::{basis, session};

/// Single queued cut candidate prepared for batched insertion into an LP session.
pub(crate) struct QueuedCut {
    /// Generation-stamped pool reference when tracked in [`pool::CutPool`].
    pub(crate) stamped: Option<row_origin::StampedPoolRef>,
    /// Owned cut inequality pending insertion.
    pub(crate) cut: cut::Cut,
    /// `true` for newly separated cuts; `false` for re-activated pool hits.
    pub(crate) is_new: bool,
}

/// Outcome of committing one queued cut batch into an [`session::LpSession`].
pub(crate) struct AppliedCut {
    /// Dynamic row handle assigned by the LP session.
    pub(crate) row_id: basis::DynamicRowId,
    /// Generation-stamped pool reference from the queued cut, if present; bound in the LP only
    /// when its generation is still live at commit time.
    pub(crate) stamped: Option<row_origin::StampedPoolRef>,
    /// Underlying cut inequality that entered the LP.
    pub(crate) cut: cut::Cut,
    /// `true` when the cut originated from `accepted` rather than `pool_hits`.
    pub(crate) is_new: bool,
}

/// Builds borrowed [`env::ActiveCutSnapshot`] views for active [`pool::PoolEntry`] records.
pub(crate) fn active_snapshots(entries: &[pool::PoolEntry]) -> Vec<env::ActiveCutSnapshot<'_>> {
    entries
        .iter()
        .map(|entry| {
            env::ActiveCutSnapshot::new(
                entry.row_ref(),
                Some(entry.cut()),
                Some(entry.cut().proof()),
                entry.cut().validity(),
            )
        })
        .collect()
}

/// Builds borrowed [`env::ActiveCutSnapshot`] views directly from `(DynamicRowId, PoolEntry)`
/// pairs without cloning the entries into a second vector.
pub(crate) fn active_snapshots_from_pairs(
    entries: &[(basis::DynamicRowId, pool::PoolEntry)],
) -> Vec<env::ActiveCutSnapshot<'_>> {
    entries
        .iter()
        .map(|(_, entry)| {
            env::ActiveCutSnapshot::new(
                entry.row_ref(),
                Some(entry.cut()),
                Some(entry.cut().proof()),
                entry.cut().validity(),
            )
        })
        .collect()
}

/// Builds a [`milp_cuts::TableauRowMapping`] from explicit `(DynamicRowId, PoolEntry)` pairs.
pub(crate) fn tableau_mapping_from_pairs(
    entries: &[(basis::DynamicRowId, pool::PoolEntry)],
) -> milp_cuts::TableauRowMapping<'_> {
    let rows = entries
        .iter()
        .map(|(dyn_id, entry)| {
            (
                *dyn_id,
                env::ActiveCutSnapshot::new(
                    entry.row_ref(),
                    Some(entry.cut()),
                    Some(entry.cut().proof()),
                    entry.cut().validity(),
                ),
            )
        })
        .collect();
    milp_cuts::TableauRowMapping::new(rows)
}

/// Builds a [`milp_cuts::TableauRowMapping`] by matching live LP dynamic rows against active pool entries
/// by canonical `(terms, upper)` signature.
pub(crate) fn tableau_mapping_by_signature<'a>(
    active_entries: &'a [pool::PoolEntry],
    active_dyn_rows: Vec<session::ActiveDynamicCutRow<'_>>,
) -> milp_cuts::TableauRowMapping<'a> {
    if active_entries.is_empty() || active_dyn_rows.is_empty() {
        return milp_cuts::TableauRowMapping::new(Vec::new());
    }
    type CutSignature<'b> = (&'b [(column::Id, i64)], i64);

    let mut active_by_sig: BTreeMap<CutSignature<'_>, usize> = BTreeMap::new();
    for (idx, entry) in active_entries.iter().enumerate() {
        active_by_sig
            .entry((entry.cut().terms(), entry.cut().upper()))
            .or_insert(idx);
    }
    let mapping_rows = active_dyn_rows
        .into_iter()
        .filter_map(|row| {
            let domain::Range::AtMost(upper) = row.range else {
                return None;
            };
            let idx = *active_by_sig.get(&(row.terms, upper))?;
            let entry = active_entries.get(idx)?;
            Some((
                row.row_id,
                env::ActiveCutSnapshot::new(
                    entry.row_ref(),
                    Some(entry.cut()),
                    Some(entry.cut().proof()),
                    entry.cut().validity(),
                ),
            ))
        })
        .collect();
    milp_cuts::TableauRowMapping::new(mapping_rows)
}

/// Computes remaining active LP cut nonzero headroom under `active_cut_nnz_hard_cap(initial_nnz)`.
#[inline]
pub(crate) const fn hard_nnz_headroom(initial_nnz: usize, dyn_nnz_now: usize) -> usize {
    pool::select::active_cut_nnz_hard_cap(initial_nnz).saturating_sub(dyn_nnz_now)
}

/// Merges re-activated `pool_hits` and newly separated `accepted` cuts into one bounded batch
/// respecting `nnz_cap`, invoking `accept_ref` to enforce caller-side deduplication.
pub(crate) fn collect_bounded_batch(
    cut_pool: &mut pool::CutPool,
    pool_hits: &[row_origin::StampedPoolRef],
    accepted: &[cut::Cut],
    pool_refs: &[row_origin::StampedPoolRef],
    nnz_cap: usize,
    insert_missing: bool,
    mut accept_ref: impl FnMut(row_origin::RowRef) -> bool,
) -> Vec<QueuedCut> {
    let mut batch = Vec::with_capacity(pool_hits.len().saturating_add(accepted.len()));
    let mut nnz_added = 0_usize;

    for hit in pool_hits {
        let Some(hit_cut) = cut_pool
            .entry(hit.row_ref)
            .filter(|e| e.generation() == hit.generation)
            .map(|e| e.cut().clone())
        else {
            continue;
        };
        let nnz = hit_cut.support();
        if nnz_added.saturating_add(nnz) > nnz_cap || !accept_ref(hit.row_ref) {
            continue;
        }
        nnz_added = nnz_added.saturating_add(nnz);
        batch.push(QueuedCut {
            stamped: Some(*hit),
            cut: hit_cut,
            is_new: false,
        });
    }

    for (idx, cut_obj) in accepted.iter().enumerate() {
        let stamped = pool_refs.get(idx).copied().or_else(|| {
            if insert_missing {
                cut_pool.insert(cut_obj.clone())
            } else {
                None
            }
        });
        let nnz = cut_obj.support();
        if nnz_added.saturating_add(nnz) > nnz_cap {
            continue;
        }
        if let Some(stamped) = stamped
            && !accept_ref(stamped.row_ref)
        {
            continue;
        }
        nnz_added = nnz_added.saturating_add(nnz);
        batch.push(QueuedCut {
            stamped,
            cut: cut_obj.clone(),
            is_new: true,
        });
    }

    batch
}

/// Appends `batch` to `lp`, binds dynamic cut references, and marks accepted rows active in
/// `cut_pool` when their stamped generation is still live (stale stamps are returned unbound so
/// callers still track and age out the orphan LP row). Propagates hard [`session::SessionError`]
/// values other than [`session::SessionError::CutRejected`].
pub(crate) fn append_and_bind(
    lp: &mut session::LpSession,
    cut_pool: &mut pool::CutPool,
    batch: Vec<QueuedCut>,
) -> Result<Vec<AppliedCut>, session::SessionError> {
    if batch.is_empty() {
        return Ok(Vec::new());
    }
    let batch_rows: Vec<(&[(column::Id, i64)], domain::Range)> = batch
        .iter()
        .map(|item| (item.cut.terms(), domain::Range::AtMost(item.cut.upper())))
        .collect();
    let appended = match lp.append_integer_rows(&batch_rows) {
        Ok(ids) => ids,
        Err(session::SessionError::CutRejected) => vec![None; batch_rows.len()],
        Err(err) => return Err(err),
    };
    let mut applied = Vec::with_capacity(appended.len());
    for (maybe_id, item) in appended.into_iter().zip(batch) {
        let Some(row_id) = maybe_id else {
            continue;
        };
        if let Some(stamped) = item.stamped {
            let live = cut_pool
                .entry(stamped.row_ref)
                .is_some_and(|entry| entry.generation() == stamped.generation);
            if live {
                lp.set_dynamic_cut_ref(row_id, stamped.row_ref);
                cut_pool.mark_active(stamped.row_ref);
            }
        }
        applied.push(AppliedCut {
            row_id,
            stamped: item.stamped,
            cut: item.cut,
            is_new: item.is_new,
        });
    }

    Ok(applied)
}
