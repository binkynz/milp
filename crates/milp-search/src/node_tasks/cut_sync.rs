//! Synchronization of shared pool cuts into a worker's LP relaxation before node solves, and
//! per-node VIPR proof step recording (`record_node_step_vipr`).

use std::cmp::Reverse;
use std::sync::Arc;

#[cfg(feature = "vipr")]
use milp_cert::{self as cert, leaf as cert_leaf, stitch};
use milp_core::problem::column;
use milp_core::{clock, domain, invariant, row_origin, util};
use milp_cuts::pool;
use milp_model::kernel::metrics;
use milp_model::lp_bridge::{basis, session};
#[cfg(feature = "vipr")]
use milp_model::policy;

#[cfg(feature = "vipr")]
use crate::branch::state;
use crate::branch::store;
use crate::{self as search};

type CutCandidateKey = (
    bool,
    bool,
    u64,
    Reverse<u32>,
    u32,
    row_origin::StampedPoolRef,
);

/// Reusable scratch buffers for [`sync_worker_pool_cuts_for_node`], eliminating per-sync
/// `BTreeSet` and `Vec` heap allocations after warmup.
#[derive(Default)]
pub(super) struct CutSyncScratch {
    desired_sorted: Vec<row_origin::StampedPoolRef>,
    active_flags: Vec<bool>,
    chosen_flags: Vec<bool>,
    desired: Vec<row_origin::StampedPoolRef>,
    candidates: Vec<CutCandidateKey>,
}

/// Brings the worker's LP cut rows to the shared pool's revision, charging the delta to
/// [`metrics::Phase::RestartLexHandoff`].
pub(super) fn sync_worker_pool_cuts_for_node(
    slot: &mut super::WorkerSlot,
    view: &super::EpochSharedView,
    node_opt: Option<&store::StoredNode>,
) -> Result<(), search::SearchError> {
    if !view
        .mip_policy
        .search
        .epoch
        .delta_sync_cuts_and_clauses
        .is_on()
    {
        slot.cursors.cuts_rev = view.tables.pool.rev;
        return Ok(());
    }
    if slot.cursors.cuts_rev == view.tables.pool.rev {
        return Ok(());
    }

    let t0 = slot.state.runtime.clock.spent_sub_ticks();
    let Some(pool_ref) = view.tables.pool.table.as_deref() else {
        return Ok(());
    };
    let target_cut_cap = collect_shared_cuts(slot, view, pool_ref, node_opt)?;
    choose_desired_cuts(slot, pool_ref, target_cut_cap);
    apply_desired_cuts(slot, view, pool_ref, target_cut_cap)?;

    let sync_ticks = slot
        .state
        .runtime
        .clock
        .spent_sub_ticks()
        .saturating_sub(t0);
    slot.state
        .pending
        .metrics
        .add_phase_sub_ticks(metrics::Phase::RestartLexHandoff, sync_ticks);
    slot.cursors.cuts_rev = view.tables.pool.rev;

    Ok(())
}

/// The pool entry `stamped` names, unless its slot has been reused since.
fn live_entry<'p>(
    pool_ref: &'p pool::CutPool,
    stamped: &row_origin::StampedPoolRef,
) -> Option<&'p pool::PoolEntry> {
    pool_ref
        .entry(stamped.row_ref)
        .filter(|e| e.generation() == stamped.generation)
}

/// Fills the scratch with the pool cuts valid at the active level, sorted and distinct, and
/// returns how many of them the worker LP may hold.
fn collect_shared_cuts(
    slot: &mut super::WorkerSlot,
    view: &super::EpochSharedView,
    pool_ref: &pool::CutPool,
    node_opt: Option<&store::StoredNode>,
) -> Result<usize, search::SearchError> {
    let base_rows = slot
        .lowered
        .linear_row_map
        .len()
        .saturating_add(slot.lowered.card_row_map.len());
    let policy_pool_cap = view.mip_policy.cuts.pool_capacity.as_usize();
    let base_cut_cap = base_rows.div_ceil(2).max(32).min(policy_pool_cap);
    let scratch = &mut slot.cut_sync_scratch;
    pool_ref.valid_stamped_refs_into(
        view.ctx.objective.active_level,
        None,
        &mut scratch.desired_sorted,
    );
    slot.state
        .runtime
        .clock
        .record_scan(scratch.desired_sorted.len());
    let active_dual_cuts = scratch
        .desired_sorted
        .iter()
        .filter(|s| live_entry(pool_ref, s).is_some_and(pool::PoolEntry::is_reusable))
        .count();
    let has_sticky = scratch
        .desired_sorted
        .iter()
        .any(|s| live_entry(pool_ref, s).is_some_and(pool::PoolEntry::is_sticky));

    scratch.desired_sorted.sort_unstable();
    scratch.desired_sorted.dedup();

    let unseen_sticky = if has_sticky {
        count_unseen_sticky(scratch, &slot.worker_cuts, pool_ref)
    } else {
        0
    };
    let basis_cuts = current_cut_rows(slot, node_opt, base_rows)?;

    Ok(base_cut_cap
        .max(active_dual_cuts)
        .max(basis_cuts.saturating_add(unseen_sticky))
        .min(policy_pool_cap))
}

/// Sticky pool cuts that no active row of `worker_cuts` carries yet.
fn count_unseen_sticky(
    scratch: &mut CutSyncScratch,
    worker_cuts: &[pool::WorkerCutRecord],
    pool_ref: &pool::CutPool,
) -> usize {
    scratch.active_flags.clear();
    scratch
        .active_flags
        .resize(scratch.desired_sorted.len(), false);
    for rec in worker_cuts {
        if !rec.deactivated
            && let Ok(pos) = scratch.desired_sorted.binary_search(&rec.stamped)
            && let Some(flag) = scratch.active_flags.get_mut(pos)
        {
            *flag = true;
        }
    }
    scratch
        .desired_sorted
        .iter()
        .zip(scratch.active_flags.iter())
        .filter(|(s, is_active)| {
            !**is_active && live_entry(pool_ref, s).is_some_and(pool::PoolEntry::is_sticky)
        })
        .count()
}

/// Cut rows the next solve starts from: those of the root basis on a worker's first sync, else
/// the rows the LP holds.
fn current_cut_rows(
    slot: &super::WorkerSlot,
    node_opt: Option<&store::StoredNode>,
    base_rows: usize,
) -> Result<usize, search::SearchError> {
    if slot.cursors.cuts_rev == 0
        && let Some(node) = node_opt
        && node.tree.depth == 0
        && let Some(ref bas) = node.payload.basis
    {
        Ok(usize::try_from(bas.snapshot.rows())
            .map_err(|_| search::SearchError::Invariant {
                detail: invariant::Error::new(&"node_tasks::cut_sync::basis_rows_overflow"),
            })?
            .saturating_sub(base_rows))
    } else {
        Ok(slot.state.relaxation.lp.dynamic_cut_count())
    }
}

/// Fills the scratch's desired set: the worker's own live cuts first, then the best ranked pool
/// cuts up to `target_cut_cap`.
fn choose_desired_cuts(
    slot: &mut super::WorkerSlot,
    pool_ref: &pool::CutPool,
    target_cut_cap: usize,
) {
    let scratch = &mut slot.cut_sync_scratch;
    let sorted_len = scratch.desired_sorted.len();
    scratch.chosen_flags.clear();
    scratch.chosen_flags.resize(sorted_len, false);
    scratch.desired.clear();
    scratch.desired.reserve(sorted_len.min(target_cut_cap));
    for rec in &slot.worker_cuts {
        if scratch.desired.len() >= target_cut_cap {
            break;
        }
        if !rec.deactivated
            && let Ok(pos) = scratch.desired_sorted.binary_search(&rec.stamped)
            && let Some(chosen) = scratch.chosen_flags.get_mut(pos)
            && !*chosen
        {
            *chosen = true;
            scratch.desired.push(rec.stamped);
        }
    }
    if scratch.desired.len() < target_cut_cap {
        fill_from_pool(
            scratch,
            pool_ref,
            target_cut_cap,
            &mut slot.state.runtime.clock,
        );
    }
    scratch
        .desired
        .sort_by_key(|stamped| (stamped.generation, stamped.row_ref));
    slot.state
        .runtime
        .clock
        .record_scan(slot.worker_cuts.len().saturating_add(scratch.desired.len()));
}

/// Ranks the pool cuts not chosen yet and takes the best of them up to `target_cut_cap`.
fn fill_from_pool(
    scratch: &mut CutSyncScratch,
    pool_ref: &pool::CutPool,
    target_cut_cap: usize,
    clk: &mut clock::DetClock,
) {
    scratch.candidates.clear();
    for (&stamped, &is_chosen) in scratch
        .desired_sorted
        .iter()
        .zip(scratch.chosen_flags.iter())
    {
        if is_chosen {
            continue;
        }
        let Some(entry) = live_entry(pool_ref, &stamped) else {
            continue;
        };
        scratch.candidates.push((
            !entry.is_sticky(),
            entry.activations() <= 1,
            stamped.generation,
            Reverse(entry.activations()),
            entry.age(),
            stamped,
        ));
    }
    if !scratch.candidates.is_empty() {
        let log_n = usize::try_from(scratch.candidates.len().ilog2())
            .unwrap_or(0)
            .saturating_add(1);
        clk.record_scan(scratch.candidates.len().saturating_mul(log_n));
        scratch
            .candidates
            .sort_by_key(|item| (item.0, item.1, item.2, item.3, item.4, item.5));
    }
    let take_count = target_cut_cap.saturating_sub(scratch.desired.len());
    for &(_, _, _, _, _, stamped) in scratch.candidates.iter().take(take_count) {
        scratch.desired.push(stamped);
    }
}

/// Appends the desired cuts the worker LP lacks, or rebuilds the LP when stale rows pile up.
fn apply_desired_cuts(
    slot: &mut super::WorkerSlot,
    view: &super::EpochSharedView,
    pool_ref: &pool::CutPool,
    target_cut_cap: usize,
) -> Result<(), search::SearchError> {
    let delta = pool_ref.sync_worker_delta(&mut slot.worker_cuts, &slot.cut_sync_scratch.desired);

    let needs_rebuild = delta.generation_mismatch_detected
        || slot.state.relaxation.lp.dynamic_cut_count() >= target_cut_cap.saturating_mul(2);
    if needs_rebuild {
        let prev_basis = slot.state.relaxation.lp.primal_iterate().map(|_| {
            slot.state
                .relaxation
                .lp
                .capture_basis(basis::CaptureWeights::Include)
        });
        let mut fresh_lp =
            session::LpSession::from_lowered(Arc::clone(&slot.lowered), view.mip_policy.lp_bridge);
        fresh_lp.activate_objective(view.ctx.objective.active_slot)?;
        let items: Vec<_> = slot
            .worker_cuts
            .iter()
            .filter(|rec| !rec.deactivated)
            .filter_map(|rec| live_entry(pool_ref, &rec.stamped).map(|e| (rec.stamped, e)))
            .collect();
        append_global_pool_cuts(&mut fresh_lp, &mut slot.state.runtime.clock, items)?;
        if let Some(ref b_state) = prev_basis {
            let _ = crate::load_basis_or_cold(&mut fresh_lp, b_state)?;
        }
        slot.state.rebuild_lp(fresh_lp);
    } else if !delta.added.is_empty() {
        let items: Vec<_> = delta
            .added
            .iter()
            .filter_map(|s| live_entry(pool_ref, s).map(|e| (*s, e)))
            .collect();
        append_global_pool_cuts(
            &mut slot.state.relaxation.lp,
            &mut slot.state.runtime.clock,
            items,
        )?;
    }

    Ok(())
}

pub(super) fn append_global_pool_cuts(
    lp: &mut session::LpSession,
    clk: &mut clock::DetClock,
    items: Vec<(row_origin::StampedPoolRef, &pool::PoolEntry)>,
) -> Result<(), search::SearchError> {
    if items.is_empty() {
        return Ok(());
    }
    let nnz: usize = items.iter().map(|&(_, e)| e.cut().terms().len()).sum();
    clk.record(clock::CounterFamily::Cut, util::sat_u64(items.len()));
    clk.record_scan(nnz);
    let rows: Vec<(&[(column::Id, i64)], domain::Range)> = items
        .iter()
        .map(|&(_, e)| (e.cut().terms(), domain::Range::AtMost(e.cut().upper())))
        .collect();
    if let Some(appended) = search::SearchError::recoverable(lp.append_global_integer_rows(&rows))?
    {
        for (maybe_id, (stamped, _)) in appended.into_iter().zip(items) {
            if let Some(row_id) = maybe_id {
                lp.set_dynamic_cut_ref(row_id, stamped);
            }
        }
    }

    Ok(())
}

#[cfg(feature = "vipr")]
pub(super) fn record_node_step_vipr(
    frag: &mut stitch::FragmentBuilder,
    ctx: &state::LevelContext,
    mip_policy: &policy::MipPolicy,
    cached_leaf_model: Option<&cert_leaf::CachedLeafModel>,
    node: &store::StoredNode,
    spawned: &[store::StoredNode],
    clk: &mut clock::DetClock,
) -> Result<(), search::SearchError> {
    let scope = cert::dag::StepScope::Node(node.id);
    frag.set_scope(scope);

    if spawned.len() == 2
        && let (Some(c0), Some(c1)) = (spawned.first(), spawned.get(1))
        && let Some(delta) = c0.payload.deltas.last()
    {
        let floor = match delta.side {
            domain::Side::Upper => delta.value,
            domain::Side::Lower => delta.value.saturating_sub(1),
        };
        let (down_id, up_id) = match delta.side {
            domain::Side::Upper => (c0.id, c1.id),
            domain::Side::Lower => (c1.id, c0.id),
        };
        frag.open_branch(node.id, delta.column, floor, down_id, up_id)?;
        return Ok(());
    }

    if spawned.is_empty() {
        let req = cert_leaf::LeafDerivRequest {
            problem: &ctx.problems.problem,
            active_level: ctx.objective.active_level,
            lp_policy: &mip_policy.lp_bridge,
            hint: None,
            cached_model: cached_leaf_model,
        };
        let claim =
            cert_leaf::derive_exact_leaf_with_hint_cached_into_fragment(frag, node.id, &req, clk)?;
        frag.set_leaf_claim(node.id, claim)?;
    }

    Ok(())
}
