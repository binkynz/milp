//! Synchronization of shared pool cuts into a worker's LP relaxation before node solves, and
//! per-node VIPR proof step recording (`record_node_step_vipr`).

use std::cmp::Reverse;
use std::sync::Arc;

#[cfg(feature = "vipr")]
use milp_cert::{self as cert, leaf as cert_leaf, stitch};
use milp_core::problem::column;
use milp_core::{clock, domain, row_origin};
use milp_cuts::pool;
use milp_model::kernel::metrics;
use milp_model::lp_bridge::{basis, session};
#[cfg(feature = "vipr")]
use milp_model::policy;

#[cfg(feature = "vipr")]
use crate::branch::state;
use crate::branch::store;
use crate::{self as search};

type CutCandidateKey = (bool, bool, u64, Reverse<u32>, u32, pool::StampedRowRef);

/// Reusable scratch buffers for [`sync_worker_pool_cuts_for_node`], eliminating per-sync
/// `BTreeSet` and `Vec` heap allocations after warmup.
#[derive(Default)]
pub(super) struct CutSyncScratch {
    desired_sorted: Vec<pool::StampedRowRef>,
    active_flags: Vec<bool>,
    chosen_flags: Vec<bool>,
    desired: Vec<pool::StampedRowRef>,
    candidates: Vec<CutCandidateKey>,
}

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
    let base_rows = slot
        .lowered
        .linear_row_map
        .len()
        .saturating_add(slot.lowered.card_row_map.len());
    let policy_pool_cap = usize::try_from(view.mip_policy.cuts.pool_capacity.get())
        .unwrap_or(4_096)
        .max(1);
    let base_cut_cap = base_rows.div_ceil(2).max(32).min(policy_pool_cap);
    let Some(pool_ref) = view.tables.pool.table.as_deref() else {
        return Ok(());
    };
    let desired_all = pool_ref.valid_stamped_refs(view.ctx.objective.active_level, None);
    slot.state.runtime.clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(desired_all.len()).unwrap_or(u64::MAX),
    );
    let live_entry = |s: &pool::StampedRowRef| {
        pool_ref
            .entry(s.row_ref)
            .filter(|e| e.generation() == s.generation)
    };
    let active_dual_cuts = desired_all
        .iter()
        .filter(|s| live_entry(s).is_some_and(pool::PoolEntry::is_reusable))
        .count();
    let has_sticky = desired_all
        .iter()
        .any(|s| live_entry(s).is_some_and(pool::PoolEntry::is_sticky));

    let scratch = &mut slot.cut_sync_scratch;
    scratch.desired_sorted.clear();
    scratch.desired_sorted.extend_from_slice(&desired_all);
    scratch.desired_sorted.sort_unstable();
    scratch.desired_sorted.dedup();
    let sorted_len = scratch.desired_sorted.len();

    let unseen_sticky = if has_sticky {
        scratch.active_flags.clear();
        scratch.active_flags.resize(sorted_len, false);
        for rec in &slot.worker_cuts {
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
                !**is_active && live_entry(s).is_some_and(pool::PoolEntry::is_sticky)
            })
            .count()
    } else {
        0
    };
    let basis_cuts = if slot.cursors.cuts_rev == 0
        && let Some(node) = node_opt
        && node.tree.depth == 0
        && let Some(ref bas) = node.payload.basis
    {
        usize::try_from(bas.snapshot.rows())
            .unwrap_or(0)
            .saturating_sub(base_rows)
    } else {
        slot.state.relaxation.lp.dynamic_cut_count()
    };
    let target_cut_cap = base_cut_cap
        .max(active_dual_cuts)
        .max(basis_cuts.saturating_add(unseen_sticky))
        .min(policy_pool_cap);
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
        scratch.candidates.clear();
        for (&stamped, &is_chosen) in scratch
            .desired_sorted
            .iter()
            .zip(scratch.chosen_flags.iter())
        {
            if is_chosen {
                continue;
            }
            let Some(entry) = pool_ref.entry(stamped.row_ref) else {
                continue;
            };
            if entry.generation() == stamped.generation {
                scratch.candidates.push((
                    !entry.is_sticky(),
                    entry.activations() <= 1,
                    stamped.generation,
                    Reverse(entry.activations()),
                    entry.age(),
                    stamped,
                ));
            }
        }
        if !scratch.candidates.is_empty() {
            let log_n = usize::try_from(scratch.candidates.len().ilog2())
                .unwrap_or(0)
                .saturating_add(1);
            slot.state.runtime.clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(scratch.candidates.len().saturating_mul(log_n)).unwrap_or(u64::MAX),
            );
            scratch
                .candidates
                .sort_by_key(|item| (item.0, item.1, item.2, item.3, item.4, item.5));
        }
        let take_count = target_cut_cap.saturating_sub(scratch.desired.len());
        for &(_, _, _, _, _, stamped) in scratch.candidates.iter().take(take_count) {
            scratch.desired.push(stamped);
        }
    }
    scratch
        .desired
        .sort_by_key(|stamped| (stamped.generation, stamped.row_ref));
    slot.state.runtime.clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(slot.worker_cuts.len().saturating_add(scratch.desired.len()))
            .unwrap_or(u64::MAX),
    );
    let delta = pool_ref.sync_worker_delta(&mut slot.worker_cuts, &scratch.desired);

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
            .filter_map(|rec| live_entry(&rec.stamped).map(|e| (rec.stamped.row_ref, e)))
            .collect();
        append_global_pool_cuts(&mut fresh_lp, &mut slot.state.runtime.clock, items);
        if let Some(ref b_state) = prev_basis {
            let _ = crate::load_basis_or_cold(&mut fresh_lp, b_state)?;
        }
        slot.state.relaxation.lp = fresh_lp;
        slot.state.on_lp_rebuilt();
    } else if !delta.added.is_empty() {
        let items: Vec<_> = delta
            .added
            .iter()
            .filter_map(|s| live_entry(s).map(|e| (s.row_ref, e)))
            .collect();
        append_global_pool_cuts(
            &mut slot.state.relaxation.lp,
            &mut slot.state.runtime.clock,
            items,
        );
    }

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

pub(super) fn append_global_pool_cuts(
    lp: &mut session::LpSession,
    clk: &mut clock::DetClock,
    items: Vec<(row_origin::RowRef, &pool::PoolEntry)>,
) {
    if items.is_empty() {
        return;
    }
    let nnz: usize = items.iter().map(|&(_, e)| e.cut().terms().len()).sum();
    clk.record(
        clock::CounterFamily::Cut,
        u64::try_from(items.len()).unwrap_or(u64::MAX),
    );
    clk.record(
        clock::CounterFamily::Scan,
        u64::try_from(nnz).unwrap_or(u64::MAX),
    );
    let rows: Vec<(&[(column::Id, i64)], domain::Range)> = items
        .iter()
        .map(|&(_, e)| (e.cut().terms(), domain::Range::AtMost(e.cut().upper())))
        .collect();
    if let Ok(appended) = lp.append_global_integer_rows(&rows) {
        for (maybe_id, (rref, _)) in appended.into_iter().zip(items) {
            if let Some(row_id) = maybe_id {
                lp.set_dynamic_cut_ref(row_id, rref);
            }
        }
    }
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
        frag.open_branch(node.id, delta.column.slot(), floor, down_id, up_id)?;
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
