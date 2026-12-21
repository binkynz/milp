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

mod build;

use std::collections::BTreeMap;
use std::fmt;

use milp_core::{clock, problem, space};

use self::build::{
    EdgeListBuilder, GraphBuildOut, assign_canonical_colors, canonical_objective_profiles,
    collect_freeze_masks, collect_tie_coords, populate_cardinality_vertices,
    populate_column_vertices, populate_indicator_vertices, populate_linear_vertices,
    populate_tie_vertices,
};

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

        let col_obj_profiles = canonical_objective_profiles(problem, clock)?;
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

pub(super) fn accumulate_terms(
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

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem};

    use super::{DetectionContext, GraphError, SymGraph, accumulate_terms};

    #[test]
    fn accumulate_terms_and_graph_reject_overflow_and_build_colors() {
        let x0 = problem::column::Id::new(0);
        assert_eq!(
            accumulate_terms(&[(x0, i64::MAX), (x0, 1)]).unwrap_err(),
            GraphError::CoefficientOverflow
        );
        let mut b = problem::builder::Builder::new();
        let a = b.add_binary().unwrap();
        let c = b.add_binary().unwrap();
        let tag = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
        b.add_linear_domain(vec![(a, 1), (c, 1)], domain::Range::Equal(1), tag)
            .unwrap();
        b.objective(vec![(a, 1), (c, 1)]).unwrap();
        let prob = b.build().unwrap();
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
        let g = SymGraph::from_problem(&prob, DetectionContext::default(), &mut clk).unwrap();
        assert_eq!(g.num_cols(), 2);
        assert_eq!(g.num_verts(), 3);
        assert!(g.has_symmetric_candidate_columns());
    }
}
