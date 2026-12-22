//! Sparse binary implication and clique-membership graph builder for [`super`].

use milp_core::clock;
use milp_model::kernel::{model, structure};

use crate::verify;

#[derive(Clone, Copy, Debug)]
pub(super) struct OutEdge {
    pub(super) target_col: usize,
    pub(super) cond_val: i64,
}

pub(super) struct SparseGraph {
    pub(super) out_edges: Vec<Vec<OutEdge>>,
    pub(super) clique_refs: Vec<Vec<(usize, i64)>>,
    pub(super) clique_members: Vec<Vec<(usize, i64)>>,
    pub(super) out_degree: Vec<u32>,
    pub(super) obj_coeffs: Vec<i64>,
    pub(super) binary_cols: Vec<usize>,
}

impl SparseGraph {
    pub(super) fn build(
        km: &model::Model,
        st: &structure::Structure,
        active_slot: usize,
        frame: &mut clock::ClockFrame<'_>,
    ) -> Option<Self> {
        let ncols = km.num_cols();
        let cols = km.columns();
        let mut binary_cols = Vec::new();
        let mut out_edges = vec![Vec::new(); ncols];
        let mut clique_refs = vec![Vec::new(); ncols];
        let mut clique_members = Vec::new();
        let mut out_degree = vec![0_u32; ncols];
        let obj_coeffs = verify::objective_coeffs_i64_at(km, active_slot);
        frame.record(
            clock::CounterFamily::Scan,
            verify::objective_coeffs_ops(km, active_slot),
        );

        for (slot, spec) in cols.iter().enumerate() {
            if frame.is_expired() {
                return None;
            }
            frame.record(clock::CounterFamily::Detection, 1);
            if spec.binary {
                binary_cols.push(slot);
            }
        }

        let imp_edges = st.implications.edges();
        for edge in imp_edges {
            if frame.is_expired() {
                return None;
            }
            frame.record(clock::CounterFamily::Detection, 1);
            let src = edge.trigger.column.slot();
            let dst = edge.implied.column.slot();
            if src >= ncols || dst >= ncols {
                continue;
            }
            let cond_val = edge.trigger.value;
            if let Some(list) = out_edges.get_mut(src) {
                list.push(OutEdge {
                    target_col: dst,
                    cond_val,
                });
            }
            if let Some(deg) = out_degree.get_mut(src) {
                *deg = deg.saturating_add(1);
            }
        }

        for clq in st.cliques.records() {
            if frame.is_expired() {
                return None;
            }
            if clq.members.len() < 2 {
                continue;
            }
            let clq_id = clique_members.len();
            let mut members = Vec::with_capacity(clq.members.len());
            let deg_weight = u32::try_from(clq.members.len().saturating_sub(1)).unwrap_or(u32::MAX);

            for m in &clq.members {
                let c = m.column.slot();
                if c >= ncols {
                    continue;
                }
                let active_val = match m.polarity {
                    structure::BinaryPolarity::One => 1_i64,
                    structure::BinaryPolarity::Zero => 0_i64,
                };
                members.push((c, active_val));
                if let Some(refs) = clique_refs.get_mut(c) {
                    refs.push((clq_id, active_val));
                }
                if let Some(deg) = out_degree.get_mut(c) {
                    *deg = deg.saturating_add(deg_weight);
                }
            }
            frame.record(
                clock::CounterFamily::Detection,
                u64::try_from(members.len().max(1)).unwrap_or(1),
            );
            clique_members.push(members);
        }

        Some(Self {
            out_edges,
            clique_refs,
            clique_members,
            out_degree,
            obj_coeffs,
            binary_cols,
        })
    }
}
