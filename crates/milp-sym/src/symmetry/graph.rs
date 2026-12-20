//! Colored bipartite symmetry graph over an exact [`problem::Problem`].
//!
//! Represents columns, linear constraints, native indicators, native
//! cardinalities, objective profiles, bounds, and optional lexicographic tie
//! coordinates as an exact vertex- and edge-colored graph without floating-point
//! approximations or tolerances.
//!
//! # References
//!
//! - Marc E. Pfetsch and Thomas Rehn (2019). A computational comparison of
//!   symmetry handling methods for mixed integer programs. Mathematical
//!   Programming Computation 11:37-93.

use std::collections::BTreeMap;
use std::fmt;

use milp_core::{clock, problem, space};

/// Policy for handling `Problem::tie()` entries during symmetry detection.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TieAction {
    /// Ignore tie coordinates when checking automorphisms.
    #[default]
    Ignore,
    /// Freeze every column appearing in a tie entry as a singleton vertex.
    Fixing,
    /// Include tie coordinate vertices with exact edge weights so accepted
    /// permutations preserve every tie coordinate value identically.
    Permuting,
}

/// Optional external context masking non-equivariant holds and lazy families.
#[derive(Clone, Copy, Default)]
pub struct DetectionContext<'a> {
    /// External hold lowering whose non-equivariant support must remain fixed.
    pub hold_lowering: Option<&'a dyn space::hold::HoldLowering>,
    /// Policy governing how tie-break coordinates constrain automorphisms.
    pub tie_action: TieAction,
}

impl fmt::Debug for DetectionContext<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DetectionContext")
            .field("has_hold_lowering", &self.hold_lowering.is_some())
            .field("tie_action", &self.tie_action)
            .finish()
    }
}

/// Exact edge label separating linear, indicator, cardinality, and tie roles.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EdgeColor {
    /// Linear row coefficient `a_ij`.
    Linear(i64),
    /// Native indicator incidence (`is_literal` marks the trigger column;
    /// `coeff` is the payload coefficient if the literal also appears in payload).
    Indicator {
        /// Whether this column is the indicator's trigger literal.
        is_literal: bool,
        /// Payload coefficient multiplying this column inside the implied row.
        coeff: i64,
    },
    /// Membership multiplicity in a cardinality constraint (`1` in standard form).
    Cardinality(u32),
    /// Scale coefficient inside a tie-break coordinate linear form.
    Tie(i64),
}

/// Deterministic role descriptor for one vertex in [`SymGraph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VertexRole {
    /// Model column at `problem::column::Id::slot()`.
    Column(usize),
    /// Linear constraint vertex indexed into `Problem::constraints()`.
    LinearConstraint(usize),
    /// Indicator constraint vertex indexed into `Problem::constraints()`.
    IndicatorConstraint(usize),
    /// Cardinality constraint vertex indexed into `Problem::constraints()`.
    CardinalityConstraint(usize),
    /// Lexicographic tie-break coordinate vertex.
    TieCoordinate(u32),
}

/// Exact canonical signature assigning initial vertex partition cells.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum VertexSignature {
    Column {
        lower: i64,
        upper: i64,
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

/// CSR adjacency slice plus initial color assignment for colored 1-WL search.
#[derive(Clone, Debug)]
pub struct SymGraph {
    num_cols: usize,
    num_verts: usize,
    num_colors: usize,
    roles: Vec<VertexRole>,
    init_colors: Vec<u32>,
    row_offsets: Vec<usize>,
    adj_targets: Vec<u32>,
    adj_colors: Vec<EdgeColor>,
    has_non_singleton_col_cell: bool,
}

struct EdgeListBuilder {
    adj: Vec<Vec<(u32, EdgeColor)>>,
}

impl EdgeListBuilder {
    fn with_vertices(num_verts: usize) -> Self {
        Self {
            adj: vec![Vec::new(); num_verts],
        }
    }

    fn add_undirected(&mut self, u: usize, v: usize, color: EdgeColor) {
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

    fn into_csr(mut self, clock: &mut clock::DetClock) -> (Vec<usize>, Vec<u32>, Vec<EdgeColor>) {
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

/// Exact bipartite colored graph construction error.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum GraphError {
    /// Model dimensions exceed `u32` indexing limits.
    #[error("symmetry graph vertex count {0} exceeds u32 capacity")]
    VertexOverflow(usize),
    /// Duplicate terms overflowed exact `i64` linear coefficient bounds.
    #[error("combined term coefficient overflowed exact i64 domain")]
    CoefficientOverflow,
}

impl SymGraph {
    /// Builds the exact colored bipartite graph from `problem` under `ctx`.
    pub fn from_problem(
        problem: &problem::Problem,
        ctx: DetectionContext<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<Self, GraphError> {
        let num_cols = problem.columns().len();
        let (frozen_cols, frozen_cons) = collect_freeze_masks(problem, ctx);

        let mut linear_slots = Vec::new();
        let mut ind_slots = Vec::new();
        let mut card_slots = Vec::new();
        for (cid, con) in problem.constraints().iter() {
            match con.kind() {
                problem::constraint::ConstraintKind::Linear(_) => linear_slots.push(cid.slot()),
                problem::constraint::ConstraintKind::Indicator(_) => ind_slots.push(cid.slot()),
                problem::constraint::ConstraintKind::Cardinality(_) => card_slots.push(cid.slot()),
                _ => {}
            }
        }

        let tie_coords = collect_tie_coords(problem, ctx.tie_action);
        let num_verts = num_cols
            .saturating_add(linear_slots.len())
            .saturating_add(ind_slots.len())
            .saturating_add(card_slots.len())
            .saturating_add(tie_coords.len());
        if u32::try_from(num_verts).is_err() {
            return Err(GraphError::VertexOverflow(num_verts));
        }

        let col_obj_profiles = canonical_objective_profiles(problem, clock);
        let mut roles = Vec::with_capacity(num_verts);
        let mut sigs = Vec::with_capacity(num_verts);
        let mut edges = EdgeListBuilder::with_vertices(num_verts);

        populate_column_vertices(
            problem,
            &frozen_cols,
            &col_obj_profiles,
            &mut roles,
            &mut sigs,
            clock,
        );

        let mut v_cursor = num_cols;
        let mut out = GraphBuildOut {
            v_cursor: &mut v_cursor,
            roles: &mut roles,
            sigs: &mut sigs,
            edges: &mut edges,
        };
        populate_linear_vertices(problem, &linear_slots, &frozen_cons, &mut out, clock)?;
        populate_indicator_vertices(problem, &ind_slots, &frozen_cons, &mut out, clock)?;
        populate_cardinality_vertices(problem, &card_slots, &frozen_cons, &mut out, clock);
        populate_tie_vertices(
            problem,
            ctx.tie_action,
            &tie_coords,
            &mut roles,
            &mut sigs,
            &mut edges,
            clock,
        )?;

        let (init_colors, num_colors, has_non_singleton_col_cell) =
            assign_canonical_colors(&sigs, num_cols);
        let (row_offsets, adj_targets, adj_colors) = edges.into_csr(clock);

        Ok(Self {
            num_cols,
            num_verts,
            num_colors,
            roles,
            init_colors,
            row_offsets,
            adj_targets,
            adj_colors,
            has_non_singleton_col_cell,
        })
    }

    /// Number of column vertices (`0..num_cols`).
    #[must_use]
    pub const fn num_cols(&self) -> usize {
        self.num_cols
    }

    /// Total number of graph vertices.
    #[must_use]
    pub const fn num_verts(&self) -> usize {
        self.num_verts
    }

    /// Distinct initial color class count.
    #[must_use]
    pub const fn num_colors(&self) -> usize {
        self.num_colors
    }

    /// Returns whether at least one initial color cell contains two or more columns.
    #[must_use]
    pub const fn has_symmetric_candidate_columns(&self) -> bool {
        self.has_non_singleton_col_cell
    }

    /// Initial vertex color indices in `0..num_colors`.
    #[must_use]
    pub fn init_colors(&self) -> &[u32] {
        &self.init_colors
    }

    /// Vertex roles indexed by vertex id.
    #[must_use]
    pub fn roles(&self) -> &[VertexRole] {
        &self.roles
    }

    /// Neighbor `(target_vertex, edge_color)` slices for vertex `v`.
    pub fn neighbors(&self, v: usize) -> Option<(&[u32], &[EdgeColor])> {
        let start = *self.row_offsets.get(v)?;
        let end = *self.row_offsets.get(v.checked_add(1)?)?;
        let targets = self.adj_targets.get(start..end)?;
        let colors = self.adj_colors.get(start..end)?;

        Some((targets, colors))
    }

    /// Returns the total edge count (counting undirected adjacency entries).
    #[must_use]
    pub fn num_adj_entries(&self) -> usize {
        self.adj_targets.len()
    }
}

fn collect_freeze_masks(
    problem: &problem::Problem,
    ctx: DetectionContext<'_>,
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
                    freeze_constraint_columns(constraint, &mut frozen_cols);
                }
            }
        }
    }

    if matches!(ctx.tie_action, TieAction::Fixing) {
        for entry in problem.tie().entries() {
            if let Some(slot) = frozen_cols.get_mut(entry.column().slot()) {
                *slot = true;
            }
        }
    }

    (frozen_cols, frozen_cons)
}

fn freeze_constraint_columns(con: &problem::constraint::Constraint, frozen_cols: &mut [bool]) {
    match con.kind() {
        problem::constraint::ConstraintKind::Linear(row) => {
            for &(col, _) in row.terms() {
                if let Some(flag) = frozen_cols.get_mut(col.slot()) {
                    *flag = true;
                }
            }
        }
        problem::constraint::ConstraintKind::Indicator(ind) => {
            if let Some(flag) = frozen_cols.get_mut(ind.literal().slot()) {
                *flag = true;
            }
            for &(col, _) in ind.terms() {
                if let Some(flag) = frozen_cols.get_mut(col.slot()) {
                    *flag = true;
                }
            }
        }
        problem::constraint::ConstraintKind::Cardinality(card) => {
            for &col in card.columns() {
                if let Some(flag) = frozen_cols.get_mut(col.slot()) {
                    *flag = true;
                }
            }
        }
        _ => {}
    }
}

fn collect_tie_coords(problem: &problem::Problem, tie_action: TieAction) -> Vec<u32> {
    if !matches!(tie_action, TieAction::Permuting) {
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

fn canonical_objective_profiles(
    problem: &problem::Problem,
    clock: &mut clock::DetClock,
) -> Vec<u32> {
    let num_cols = problem.columns().len();
    let mut per_col: Vec<Vec<(usize, i64)>> = vec![Vec::new(); num_cols];

    for (obj_idx, obj) in problem.objectives().objectives().iter().enumerate() {
        let mut by_col: BTreeMap<usize, i128> = BTreeMap::new();
        for &(col, coeff) in obj.terms() {
            let entry = by_col.entry(col.slot()).or_insert(0);
            *entry = entry.saturating_add(i128::from(coeff));
        }
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(by_col.len()).unwrap_or(u64::MAX),
        );
        for (slot, coeff_wide) in by_col {
            if coeff_wide == 0 {
                continue;
            }
            if let (Some(list), Ok(coeff)) = (per_col.get_mut(slot), i64::try_from(coeff_wide)) {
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

    profile_ids
}

fn populate_column_vertices(
    problem: &problem::Problem,
    frozen_cols: &[bool],
    col_obj_profiles: &[u32],
    roles: &mut Vec<VertexRole>,
    sigs: &mut Vec<VertexSignature>,
    clock: &mut clock::DetClock,
) {
    let bounds_vec = problem.steering_bounds();
    for (col_id, col) in problem.columns().iter() {
        let slot = col_id.slot();
        let (lower, upper) = match bounds_vec.get(slot) {
            Some(Ok(b)) => (b.lower(), b.upper()),
            _ => (col.bounds().lower(), col.bounds().upper()),
        };
        let is_integer = matches!(col.integrality(), problem::column::Integrality::Integer);
        let obj_profile = col_obj_profiles.get(slot).copied().unwrap_or(0);
        let frozen_id = if frozen_cols.get(slot).copied().unwrap_or(false) {
            u32::try_from(slot).ok()
        } else {
            None
        };
        roles.push(VertexRole::Column(slot));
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

struct GraphBuildOut<'a> {
    v_cursor: &'a mut usize,
    roles: &'a mut Vec<VertexRole>,
    sigs: &'a mut Vec<VertexSignature>,
    edges: &'a mut EdgeListBuilder,
}

fn populate_linear_vertices(
    problem: &problem::Problem,
    linear_slots: &[usize],
    frozen_cons: &[bool],
    out: &mut GraphBuildOut<'_>,
    clock: &mut clock::DetClock,
) -> Result<(), GraphError> {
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
        out.roles.push(VertexRole::LinearConstraint(c_slot));
        out.sigs.push(VertexSignature::LinearConstraint {
            lower,
            upper,
            frozen_id,
        });

        let summed = accumulate_terms(row.terms())?;
        for (col_slot, coeff) in summed {
            out.edges
                .add_undirected(v_idx, col_slot, EdgeColor::Linear(coeff));
        }
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(row.terms().len()).unwrap_or(u64::MAX),
        );
    }

    Ok(())
}

fn populate_indicator_vertices(
    problem: &problem::Problem,
    ind_slots: &[usize],
    frozen_cons: &[bool],
    out: &mut GraphBuildOut<'_>,
    clock: &mut clock::DetClock,
) -> Result<(), GraphError> {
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
        out.roles.push(VertexRole::IndicatorConstraint(c_slot));
        out.sigs.push(VertexSignature::IndicatorConstraint {
            active_on: encode_active_on(ind.active_on()),
            mode: encode_indicator_mode(ind.mode()),
            lower,
            upper,
            frozen_id,
        });

        let lit_slot = ind.literal().slot();
        let mut by_col: BTreeMap<usize, i64> = accumulate_terms(ind.terms())?;
        let lit_coeff = by_col.remove(&lit_slot).unwrap_or(0);
        out.edges.add_undirected(
            v_idx,
            lit_slot,
            EdgeColor::Indicator {
                is_literal: true,
                coeff: lit_coeff,
            },
        );
        for (col_slot, coeff) in by_col {
            out.edges.add_undirected(
                v_idx,
                col_slot,
                EdgeColor::Indicator {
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

fn populate_cardinality_vertices(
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
        out.roles.push(VertexRole::CardinalityConstraint(c_slot));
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
                .add_undirected(v_idx, col_slot, EdgeColor::Cardinality(mult));
        }
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(card.columns().len()).unwrap_or(u64::MAX),
        );
    }
}

fn populate_tie_vertices(
    problem: &problem::Problem,
    tie_action: TieAction,
    tie_coords: &[u32],
    roles: &mut Vec<VertexRole>,
    sigs: &mut Vec<VertexSignature>,
    edges: &mut EdgeListBuilder,
    clock: &mut clock::DetClock,
) -> Result<(), GraphError> {
    if !matches!(tie_action, TieAction::Permuting) || tie_coords.is_empty() {
        return Ok(());
    }

    let mut coord_to_vertex: BTreeMap<u32, usize> = BTreeMap::new();
    for &coord in tie_coords {
        let v_idx = roles.len();
        coord_to_vertex.insert(coord, v_idx);
        roles.push(VertexRole::TieCoordinate(coord));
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
            .ok_or(GraphError::CoefficientOverflow)?;
    }

    for ((v_idx, col_slot), sum_wide) in acc {
        if sum_wide == 0 {
            continue;
        }
        let scale = i64::try_from(sum_wide).map_err(|_| GraphError::CoefficientOverflow)?;
        edges.add_undirected(v_idx, col_slot, EdgeColor::Tie(scale));
    }

    clock.record(
        clock::CounterFamily::Detection,
        u64::try_from(problem.tie().entries().len()).unwrap_or(u64::MAX),
    );

    Ok(())
}

fn accumulate_terms(
    terms: &[(problem::column::Id, i64)],
) -> Result<BTreeMap<usize, i64>, GraphError> {
    let mut wide: BTreeMap<usize, i128> = BTreeMap::new();
    for &(col, coeff) in terms {
        let entry = wide.entry(col.slot()).or_insert(0);
        *entry = (*entry)
            .checked_add(i128::from(coeff))
            .ok_or(GraphError::CoefficientOverflow)?;
    }
    let mut out = BTreeMap::new();
    for (slot, val) in wide {
        if val == 0 {
            continue;
        }
        let exact = i64::try_from(val).map_err(|_| GraphError::CoefficientOverflow)?;
        out.insert(slot, exact);
    }

    Ok(out)
}

fn assign_canonical_colors(sigs: &[VertexSignature], num_cols: usize) -> (Vec<u32>, usize, bool) {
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
