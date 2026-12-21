//! Internal vertex signature assignment and CSR graph population helpers.

use std::collections::BTreeMap;

use milp_core::{clock, problem};

use crate::util;

/// Exact canonical signature assigning initial vertex partition cells.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum VertexSignature {
    Column {
        lower: Option<i64>,
        upper: Option<i64>,
        is_integer: bool,
        obj_profile: u32,
        frozen_id: Option<u32>,
    },
    LinearConstraint {
        lower: Option<i64>,
        upper: Option<i64>,
        frozen_id: Option<u32>,
    },
    IndicatorConstraint {
        active_on: u8,
        mode: u8,
        lower: Option<i64>,
        upper: Option<i64>,
        frozen_id: Option<u32>,
    },
    CardinalityConstraint {
        sense: u8,
        rhs: u32,
        frozen_id: Option<u32>,
    },
    TieCoordinate(u32),
}

pub(super) struct EdgeListBuilder {
    adj: Vec<Vec<(u32, super::EdgeColor)>>,
}

impl EdgeListBuilder {
    pub(super) fn with_vertices(num_verts: usize) -> Self {
        Self {
            adj: vec![Vec::new(); num_verts],
        }
    }

    pub(super) fn add_undirected(&mut self, u: usize, v: usize, color: super::EdgeColor) {
        let (Ok(u32_u), Ok(u32_v)) = (u32::try_from(u), u32::try_from(v)) else {
            return;
        };
        if let Some(list) = self.adj.get_mut(u) {
            list.push((u32_v, color));
        }
        if let Some(list) = self.adj.get_mut(v) {
            list.push((u32_u, color));
        }
    }

    pub(super) fn into_csr(
        mut self,
        clock: &mut clock::DetClock,
    ) -> (Vec<usize>, Vec<u32>, Vec<super::EdgeColor>) {
        let mut offsets = Vec::with_capacity(self.adj.len().saturating_add(1));
        let mut targets = Vec::new();
        let mut colors = Vec::new();
        let mut cursor = 0_usize;

        for list in &mut self.adj {
            offsets.push(cursor);
            list.sort_unstable();
            clock.record(
                clock::CounterFamily::Detection,
                u64::try_from(list.len()).unwrap_or(u64::MAX),
            );
            for &(nbr, ec) in list.iter() {
                targets.push(nbr);
                colors.push(ec);
                cursor = cursor.saturating_add(1);
            }
        }
        offsets.push(cursor);

        (offsets, targets, colors)
    }
}

pub(super) fn collect_freeze_masks(
    problem: &problem::Problem,
    ctx: super::DetectionContext<'_>,
) -> (Vec<bool>, Vec<bool>) {
    let num_cols = problem.columns().len();
    let num_cons = problem.constraints().len();
    let mut frozen_cols = vec![false; num_cols];
    let mut frozen_cons = vec![false; num_cons];

    for fam in problem.families().iter() {
        if !fam.is_equivariant() {
            for &col in fam.support() {
                if let Some(slot) = frozen_cols.get_mut(col.slot()) {
                    *slot = true;
                }
            }
            for &col in fam.owned() {
                if let Some(slot) = frozen_cols.get_mut(col.slot()) {
                    *slot = true;
                }
            }
        }
    }

    if let Some(hold) = ctx.hold_lowering
        && !hold.is_equivariant()
    {
        let level_ids: Vec<_> = problem.objectives().levels().map(|(id, _)| id).collect();
        let iter_ids = if level_ids.is_empty() {
            vec![problem::objective::LevelId::new(0)]
        } else {
            level_ids
        };
        for level_id in iter_ids {
            let (cols, cons) = hold.support(level_id);
            for col in cols {
                if let Some(slot) = frozen_cols.get_mut(col.slot()) {
                    *slot = true;
                }
            }
            for con in cons {
                if let Some(slot) = frozen_cons.get_mut(con.slot()) {
                    *slot = true;
                }
                if let Some(constraint) = problem.constraints().get(con) {
                    util::freeze_constraint_columns(constraint, &mut frozen_cols);
                }
            }
        }
    }

    if matches!(ctx.tie_action, super::TieAction::Fixing) {
        for entry in problem.tie().entries() {
            if let Some(slot) = frozen_cols.get_mut(entry.column().slot()) {
                *slot = true;
            }
        }
    }

    (frozen_cols, frozen_cons)
}

pub(super) fn collect_tie_coords(
    problem: &problem::Problem,
    tie_action: super::TieAction,
) -> Vec<u32> {
    if !matches!(tie_action, super::TieAction::Permuting) {
        return Vec::new();
    }
    let mut coords: Vec<u32> = problem
        .tie()
        .entries()
        .iter()
        .map(|entry| entry.coordinate().get())
        .collect();
    coords.sort_unstable();
    coords.dedup();

    coords
}

pub(super) fn canonical_objective_profiles(
    problem: &problem::Problem,
    clock: &mut clock::DetClock,
) -> Result<Vec<u32>, super::GraphError> {
    let num_cols = problem.columns().len();
    let mut per_col: Vec<Vec<(usize, i64)>> = vec![Vec::new(); num_cols];

    for (obj_idx, obj) in problem.objectives().objectives().iter().enumerate() {
        let mut by_col: BTreeMap<usize, i128> = BTreeMap::new();
        for &(col, coeff) in obj.terms() {
            let entry = by_col.entry(col.slot()).or_insert(0);
            *entry = (*entry)
                .checked_add(i128::from(coeff))
                .ok_or(super::GraphError::CoefficientOverflow)?;
        }
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(by_col.len()).unwrap_or(u64::MAX),
        );
        for (slot, coeff_wide) in by_col {
            if coeff_wide == 0 {
                continue;
            }
            let coeff =
                i64::try_from(coeff_wide).map_err(|_| super::GraphError::CoefficientOverflow)?;
            if let Some(list) = per_col.get_mut(slot) {
                list.push((obj_idx, coeff));
            }
        }
    }

    let mut interned: BTreeMap<Vec<(usize, i64)>, u32> = BTreeMap::new();
    let mut profile_ids = Vec::with_capacity(num_cols);
    for profile in per_col {
        let next_id = u32::try_from(interned.len()).unwrap_or(u32::MAX);
        let id = *interned.entry(profile).or_insert(next_id);
        profile_ids.push(id);
    }

    Ok(profile_ids)
}

pub(super) fn populate_column_vertices(
    problem: &problem::Problem,
    frozen_cols: &[bool],
    col_obj_profiles: &[u32],
    roles: &mut Vec<super::VertexRole>,
    sigs: &mut Vec<VertexSignature>,
    clock: &mut clock::DetClock,
) {
    for (col_id, col) in problem.columns().iter() {
        let slot = col_id.slot();
        let (lower, upper) = (col.lower().finite(), col.upper().finite());
        let is_integer = matches!(col.integrality(), problem::column::Integrality::Integer);
        let obj_profile = col_obj_profiles.get(slot).copied().unwrap_or(0);
        let frozen_id = if frozen_cols.get(slot).copied().unwrap_or(false) {
            u32::try_from(slot).ok()
        } else {
            None
        };
        roles.push(super::VertexRole::Column(slot));
        sigs.push(VertexSignature::Column {
            lower,
            upper,
            is_integer,
            obj_profile,
            frozen_id,
        });
    }
    clock.record(
        clock::CounterFamily::Detection,
        u64::try_from(problem.columns().len()).unwrap_or(u64::MAX),
    );
}

pub(super) struct GraphBuildOut<'a> {
    pub(super) v_cursor: &'a mut usize,
    pub(super) roles: &'a mut Vec<super::VertexRole>,
    pub(super) sigs: &'a mut Vec<VertexSignature>,
    pub(super) edges: &'a mut EdgeListBuilder,
}

pub(super) fn populate_linear_vertices(
    problem: &problem::Problem,
    linear_slots: &[usize],
    frozen_cons: &[bool],
    out: &mut GraphBuildOut<'_>,
    clock: &mut clock::DetClock,
) -> Result<(), super::GraphError> {
    for &c_slot in linear_slots {
        let Some(cid) = u32::try_from(c_slot).ok().map(problem::constraint::Id::new) else {
            continue;
        };
        let Some(con) = problem.constraints().get(cid) else {
            continue;
        };
        let Some(row) = con.as_linear() else {
            continue;
        };
        let v_idx = *out.v_cursor;
        *out.v_cursor = out.v_cursor.saturating_add(1);
        let (lower, upper) = row.range().bounds();
        let frozen_id = if frozen_cons.get(c_slot).copied().unwrap_or(false) {
            u32::try_from(c_slot).ok()
        } else {
            None
        };
        out.roles.push(super::VertexRole::LinearConstraint(c_slot));
        out.sigs.push(VertexSignature::LinearConstraint {
            lower,
            upper,
            frozen_id,
        });

        let summed = super::accumulate_terms(row.terms())?;
        for (col_slot, coeff) in summed {
            out.edges
                .add_undirected(v_idx, col_slot, super::EdgeColor::Linear(coeff));
        }
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(row.terms().len()).unwrap_or(u64::MAX),
        );
    }

    Ok(())
}

pub(super) fn populate_indicator_vertices(
    problem: &problem::Problem,
    ind_slots: &[usize],
    frozen_cons: &[bool],
    out: &mut GraphBuildOut<'_>,
    clock: &mut clock::DetClock,
) -> Result<(), super::GraphError> {
    for &c_slot in ind_slots {
        let Some(cid) = u32::try_from(c_slot).ok().map(problem::constraint::Id::new) else {
            continue;
        };
        let Some(con) = problem.constraints().get(cid) else {
            continue;
        };
        let Some(ind) = con.as_indicator() else {
            continue;
        };
        let v_idx = *out.v_cursor;
        *out.v_cursor = out.v_cursor.saturating_add(1);
        let (lower, upper) = ind.range().bounds();
        let frozen_id = if frozen_cons.get(c_slot).copied().unwrap_or(false) {
            u32::try_from(c_slot).ok()
        } else {
            None
        };
        out.roles
            .push(super::VertexRole::IndicatorConstraint(c_slot));
        out.sigs.push(VertexSignature::IndicatorConstraint {
            active_on: encode_active_on(ind.active_on()),
            mode: encode_indicator_mode(ind.mode()),
            lower,
            upper,
            frozen_id,
        });

        let lit_slot = ind.literal().slot();
        let mut by_col: BTreeMap<usize, i64> = super::accumulate_terms(ind.terms())?;
        let lit_coeff = by_col.remove(&lit_slot).unwrap_or(0);
        out.edges.add_undirected(
            v_idx,
            lit_slot,
            super::EdgeColor::Indicator {
                is_literal: true,
                coeff: lit_coeff,
            },
        );
        for (col_slot, coeff) in by_col {
            out.edges.add_undirected(
                v_idx,
                col_slot,
                super::EdgeColor::Indicator {
                    is_literal: false,
                    coeff,
                },
            );
        }
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(ind.terms().len().saturating_add(1)).unwrap_or(u64::MAX),
        );
    }

    Ok(())
}

pub(super) fn populate_cardinality_vertices(
    problem: &problem::Problem,
    card_slots: &[usize],
    frozen_cons: &[bool],
    out: &mut GraphBuildOut<'_>,
    clock: &mut clock::DetClock,
) {
    for &c_slot in card_slots {
        let Some(cid) = u32::try_from(c_slot).ok().map(problem::constraint::Id::new) else {
            continue;
        };
        let Some(con) = problem.constraints().get(cid) else {
            continue;
        };
        let Some(card) = con.as_cardinality() else {
            continue;
        };
        let v_idx = *out.v_cursor;
        *out.v_cursor = out.v_cursor.saturating_add(1);
        let frozen_id = if frozen_cons.get(c_slot).copied().unwrap_or(false) {
            u32::try_from(c_slot).ok()
        } else {
            None
        };
        out.roles
            .push(super::VertexRole::CardinalityConstraint(c_slot));
        out.sigs.push(VertexSignature::CardinalityConstraint {
            sense: encode_card_sense(card.sense()),
            rhs: card.rhs(),
            frozen_id,
        });

        let mut counts: BTreeMap<usize, u32> = BTreeMap::new();
        for &col in card.columns() {
            let entry = counts.entry(col.slot()).or_insert(0);
            *entry = entry.saturating_add(1);
        }
        for (col_slot, mult) in counts {
            out.edges
                .add_undirected(v_idx, col_slot, super::EdgeColor::Cardinality(mult));
        }
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(card.columns().len()).unwrap_or(u64::MAX),
        );
    }
}

pub(super) fn populate_tie_vertices(
    problem: &problem::Problem,
    tie_action: super::TieAction,
    tie_coords: &[u32],
    roles: &mut Vec<super::VertexRole>,
    sigs: &mut Vec<VertexSignature>,
    edges: &mut EdgeListBuilder,
    clock: &mut clock::DetClock,
) -> Result<(), super::GraphError> {
    if !matches!(tie_action, super::TieAction::Permuting) || tie_coords.is_empty() {
        return Ok(());
    }

    let mut coord_to_vertex: BTreeMap<u32, usize> = BTreeMap::new();
    for &coord in tie_coords {
        let v_idx = roles.len();
        coord_to_vertex.insert(coord, v_idx);
        roles.push(super::VertexRole::TieCoordinate(coord));
        sigs.push(VertexSignature::TieCoordinate(coord));
    }

    let mut acc: BTreeMap<(usize, usize), i128> = BTreeMap::new();
    for entry in problem.tie().entries() {
        let Some(&v_idx) = coord_to_vertex.get(&entry.coordinate().get()) else {
            continue;
        };
        let slot = entry.column().slot();
        let val = acc.entry((v_idx, slot)).or_insert(0);
        *val = (*val)
            .checked_add(i128::from(entry.scale()))
            .ok_or(super::GraphError::CoefficientOverflow)?;
    }

    for ((v_idx, col_slot), sum_wide) in acc {
        if sum_wide == 0 {
            continue;
        }
        let scale = i64::try_from(sum_wide).map_err(|_| super::GraphError::CoefficientOverflow)?;
        edges.add_undirected(v_idx, col_slot, super::EdgeColor::Tie(scale));
    }

    clock.record(
        clock::CounterFamily::Detection,
        u64::try_from(problem.tie().entries().len()).unwrap_or(u64::MAX),
    );

    Ok(())
}

pub(super) fn assign_canonical_colors(
    sigs: &[VertexSignature],
    num_cols: usize,
) -> (Vec<u32>, usize, bool) {
    let mut ordered_indices: Vec<usize> = (0..sigs.len()).collect();
    ordered_indices.sort_unstable_by(|&a, &b| {
        let sig_a = sigs.get(a);
        let sig_b = sigs.get(b);
        sig_a.cmp(&sig_b).then_with(|| a.cmp(&b))
    });

    let mut colors = vec![0_u32; sigs.len()];
    let mut color_count = 0_usize;
    let mut col_cell_sizes: BTreeMap<u32, usize> = BTreeMap::new();
    let mut prev_sig: Option<&VertexSignature> = None;

    for idx in ordered_indices {
        let Some(sig) = sigs.get(idx) else {
            continue;
        };
        if prev_sig != Some(sig) {
            color_count = color_count.saturating_add(1);
            prev_sig = Some(sig);
        }
        let color_id = u32::try_from(color_count.saturating_sub(1)).unwrap_or(u32::MAX);
        if let Some(cell) = colors.get_mut(idx) {
            *cell = color_id;
        }
        if idx < num_cols {
            let entry = col_cell_sizes.entry(color_id).or_insert(0);
            *entry = entry.saturating_add(1);
        }
    }

    let has_non_singleton_col_cell = col_cell_sizes.values().any(|&sz| sz >= 2);

    (colors, color_count, has_non_singleton_col_cell)
}

const fn encode_active_on(active: problem::constraint::ActiveOn) -> u8 {
    match active {
        problem::constraint::ActiveOn::Zero => 0,
        problem::constraint::ActiveOn::One => 1,
    }
}

const fn encode_indicator_mode(mode: problem::constraint::IndicatorMode) -> u8 {
    match mode {
        problem::constraint::IndicatorMode::If => 0,
        problem::constraint::IndicatorMode::OnlyIf => 1,
        problem::constraint::IndicatorMode::Iff => 2,
        _ => u8::MAX,
    }
}

const fn encode_card_sense(sense: problem::constraint::CardinalitySense) -> u8 {
    match sense {
        problem::constraint::CardinalitySense::AtMost => 0,
        problem::constraint::CardinalitySense::AtLeast => 1,
        problem::constraint::CardinalitySense::Equal => 2,
    }
}
