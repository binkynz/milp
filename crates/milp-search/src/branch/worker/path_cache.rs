//! Incremental active-path trail, propagator, and LP-mark cache with LCA rewinding.

use std::sync::Arc;

use milp_core::domain;
use milp_core::problem::{column, objective};
use milp_core::space::{node as space_node, validity};
use milp_model::kernel::{model, propagation};
use milp_simplex::session as simplex_session;

use crate::branch::{self, store, trail};

#[derive(Clone, Copy, Debug)]
pub(super) struct ActivePathFrame {
    pub(super) deltas_len: usize,
    pub(super) node_id: space_node::NodeId,
    pub(super) trail_mark: trail::BranchTrailMark,
    pub(super) prop_mark: propagation::Checkpoint,
    pub(super) lp_mark: simplex_session::trail::Mark,
    pub(super) lp_trail_synced_len: usize,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct PathCheckpoint {
    pub(super) deltas_len: usize,
    pub(super) trail_mark: trail::BranchTrailMark,
    pub(super) prop_mark: propagation::Checkpoint,
    pub(super) lp_mark: simplex_session::trail::Mark,
    pub(super) lp_trail_synced_len: usize,
}

#[derive(Clone, Debug)]
pub(super) struct ActivePathCache {
    pub(super) model: Arc<model::Model>,
    pub(super) root_trail_mark: trail::BranchTrailMark,
    pub(super) root_lp_mark: simplex_session::trail::Mark,
    pub(super) active_level: Option<objective::LevelId>,
    pub(super) global_fixings: Vec<(column::Id, domain::Side, i64)>,
    pub(super) deltas: Vec<(column::Id, domain::Side, i64, trail::BoxOrigin)>,
    pub(super) frames: Vec<ActivePathFrame>,
    pub(super) lp_trail_synced_len: usize,
}

impl ActivePathCache {
    pub(super) fn new(
        model: Arc<model::Model>,
        root_trail_mark: trail::BranchTrailMark,
        root_lp_mark: simplex_session::trail::Mark,
    ) -> Self {
        Self {
            model,
            root_trail_mark,
            root_lp_mark,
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
                if node.payload.deltas.len() >= frame.deltas_len
                    && node.tree.lineage.holds(frame.node_id)
                    && deltas_match_prefix(&self.deltas, &node.payload.deltas, frame.deltas_len)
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
                relax.trail.rollback_to(self.root_trail_mark);
                relax
                    .propagator
                    .rollback_to(propagation::Checkpoint::ORIGIN);
                relax.lp.undo(self.root_lp_mark)?;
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
            relax.trail.rollback_to(lca.trail_mark);
            relax.propagator.rollback_to(lca.prop_mark);
            relax.lp.undo(lca.lp_mark)?;
            self.frames.truncate(keep_len);
            self.deltas.truncate(lca.deltas_len);
            self.lp_trail_synced_len = lca.lp_trail_synced_len;
        }

        Ok(())
    }

    pub(super) fn restore_active_tip(
        &mut self,
        relax: &mut super::WorkerRelaxation,
    ) -> Result<(), branch::BranchError> {
        match self.frames.last().copied() {
            Some(top) => {
                relax.trail.rollback_to(top.trail_mark);
                relax.propagator.rollback_to(top.prop_mark);
                relax.lp.undo(top.lp_mark)?;
                self.lp_trail_synced_len = top.lp_trail_synced_len;
            }
            None => {
                relax.trail.rollback_to(self.root_trail_mark);
                relax
                    .propagator
                    .rollback_to(propagation::Checkpoint::ORIGIN);
                relax.lp.undo(self.root_lp_mark)?;
                self.lp_trail_synced_len = 0;
            }
        }

        Ok(())
    }

    pub(super) fn on_lp_rebuilt(&mut self, relax: &mut super::WorkerRelaxation) {
        relax.trail.rollback_to(self.root_trail_mark);
        relax
            .propagator
            .rollback_to(propagation::Checkpoint::ORIGIN);
        self.root_lp_mark = relax.lp.mark();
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
        if self
            .frames
            .last()
            .is_some_and(|top| top.node_id == node.id && top.deltas_len == checkpoint.deltas_len)
        {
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
            deltas_len: checkpoint.deltas_len,
            node_id: node.id,
            trail_mark: checkpoint.trail_mark,
            prop_mark: checkpoint.prop_mark,
            lp_mark: checkpoint.lp_mark,
            lp_trail_synced_len: checkpoint.lp_trail_synced_len,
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
