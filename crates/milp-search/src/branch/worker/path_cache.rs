//! Incremental active-path trail, propagator, and LP-mark cache with LCA rewinding.

use std::sync::Arc;

use milp_core::domain;
use milp_core::problem::{column, objective};
use milp_core::space::{node as space_node, validity};
use milp_model::kernel::model;

use crate::branch::{self, store, trail};

#[derive(Clone, Copy, Debug)]
pub(super) struct ActivePathFrame {
    pub(super) node_id: space_node::NodeId,
    pub(super) checkpoint: PathCheckpoint,
}

/// Relaxation state after `deltas_len` replayed deltas, with every trail entry synced to the LP.
#[derive(Clone, Copy, Debug)]
pub(super) struct PathCheckpoint {
    pub(super) deltas_len: usize,
    pub(super) mark: super::ScopedTrailMark,
}

#[derive(Clone, Debug)]
pub(super) struct ActivePathCache {
    pub(super) model: Arc<model::Model>,
    pub(super) root: super::ScopedTrailMark,
    pub(super) active_level: Option<objective::LevelId>,
    pub(super) global_fixings: Vec<(column::Id, domain::Side, i64)>,
    pub(super) deltas: Vec<(column::Id, domain::Side, i64, trail::BoxOrigin)>,
    pub(super) frames: Vec<ActivePathFrame>,
    pub(super) lp_trail_synced_len: usize,
}

impl ActivePathCache {
    pub(super) fn new(model: Arc<model::Model>, root: super::ScopedTrailMark) -> Self {
        Self {
            model,
            root,
            active_level: None,
            global_fixings: Vec::new(),
            deltas: Vec::new(),
            frames: Vec::new(),
            lp_trail_synced_len: 0,
        }
    }

    pub(super) fn rewind_to_lca(
        &mut self,
        relax: &mut super::WorkerRelaxation,
        spec: &super::NodeRunSpec<'_>,
        incoming_global: &[(column::Id, domain::Side, i64)],
        node: &store::StoredNode,
    ) -> Result<(), branch::BranchError> {
        let active_level = spec.ctx.objective.active_level;
        let same_context = Arc::ptr_eq(&self.model, &spec.ctx.problems.kernel_model)
            && self.active_level == Some(active_level)
            && self.global_fixings == incoming_global;

        let keep_len = if same_context {
            let mut matched = 0_usize;
            for idx in (0..self.frames.len()).rev() {
                let Some(frame) = self.frames.get(idx).copied() else {
                    continue;
                };
                let deltas_len = frame.checkpoint.deltas_len;
                if node.payload.deltas.len() >= deltas_len
                    && node.tree.lineage.holds(frame.node_id)
                    && deltas_match_prefix(&self.deltas, &node.payload.deltas, deltas_len)
                {
                    matched = idx.saturating_add(1);
                    break;
                }
            }
            matched
        } else {
            0
        };

        if keep_len == 0 {
            if !self.frames.is_empty() {
                relax.rollback_all(self.root)?;
                self.frames.clear();
            }
            self.deltas.clear();
            self.global_fixings.clear();
            self.active_level = None;
            self.lp_trail_synced_len = 0;
            self.model = Arc::clone(&spec.ctx.problems.kernel_model);
        } else if keep_len < self.frames.len()
            && let Some(lca) = self.frames.get(keep_len.saturating_sub(1)).copied()
        {
            relax.rollback_all(lca.checkpoint.mark)?;
            self.frames.truncate(keep_len);
            self.deltas.truncate(lca.checkpoint.deltas_len);
            self.lp_trail_synced_len = relax.trail.kernel().len();
        }

        Ok(())
    }

    pub(super) fn restore_active_tip(
        &mut self,
        relax: &mut super::WorkerRelaxation,
    ) -> Result<(), branch::BranchError> {
        let tip = self
            .frames
            .last()
            .map_or(self.root, |top| top.checkpoint.mark);
        relax.rollback_all(tip)?;
        self.lp_trail_synced_len = relax.trail.kernel().len();

        Ok(())
    }

    pub(super) fn on_lp_rebuilt(&mut self, relax: &mut super::WorkerRelaxation) {
        relax.rollback_domain(self.root);
        self.root.lp = relax.lp.mark();
        self.frames.clear();
        self.deltas.clear();
        self.global_fixings.clear();
        self.active_level = None;
        self.lp_trail_synced_len = 0;
    }

    pub(super) fn push_frame(
        &mut self,
        spec: &super::NodeRunSpec<'_>,
        incoming_global: &[(column::Id, domain::Side, i64)],
        node: &store::StoredNode,
        checkpoint: PathCheckpoint,
    ) {
        if self.frames.last().is_some_and(|top| {
            top.node_id == node.id && top.checkpoint.deltas_len == checkpoint.deltas_len
        }) {
            return;
        }
        if self.frames.is_empty() {
            self.model = Arc::clone(&spec.ctx.problems.kernel_model);
            self.active_level = Some(spec.ctx.objective.active_level);
            self.global_fixings.clear();
            self.global_fixings.extend_from_slice(incoming_global);
            self.deltas.clear();
        }
        if let Some(suffix) = node
            .payload
            .deltas
            .get(self.deltas.len()..checkpoint.deltas_len)
        {
            for d in suffix {
                self.deltas.push((d.column, d.side, d.value, d.origin));
            }
        }
        self.frames.push(ActivePathFrame {
            node_id: node.id,
            checkpoint,
        });
    }
}

pub(super) fn deltas_match_prefix(
    cached: &[(column::Id, domain::Side, i64, trail::BoxOrigin)],
    incoming: &[trail::PendingBoundDelta],
    len: usize,
) -> bool {
    let (Some(c_slice), Some(i_slice)) = (cached.get(..len), incoming.get(..len)) else {
        return false;
    };
    c_slice
        .iter()
        .zip(i_slice.iter())
        .all(|(&(cc, cs, cv, co), d)| {
            cc == d.column && cs == d.side && cv == d.value && co == d.origin
        })
}

pub(super) fn fill_valid_global_fixings(
    spec: &super::NodeRunSpec<'_>,
    out: &mut Vec<(column::Id, domain::Side, i64)>,
) {
    out.clear();
    out.extend(
        spec.global_fixings
            .iter()
            .filter(|fixing| {
                fixing
                    .validity
                    .reach()
                    .holds_at(spec.ctx.objective.active_level)
                    && fixing.validity.region() == validity::Region::Global
            })
            .map(|fixing| (fixing.column, fixing.side, fixing.value)),
    );
}
