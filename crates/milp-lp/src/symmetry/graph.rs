//! Exact colored bipartite graph construction for MILP symmetry detection.
//!
//! Encodes structural columns, linear constraint rows (including level holds), lexicographic
//! objective profiles, verification domain boxes, indicators, tie-breaking coordinates, and
//! non-equivariant hold/lazy freeze markers using exact integer colors and edge weights without
//! floating-point tolerances.

use std::collections::BTreeMap;

use milp_core::clock;
use milp_core::model::{column, problem, row};
use milp_core::space::hold;

/// Exact integer bound box `(lower, upper)` supplied to symmetry detection and verification.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ColumnBox {
    /// Exact inclusive lower bound at detection time.
    pub lower: i64,
    /// Exact inclusive upper bound at detection time.
    pub upper: i64,
}

impl ColumnBox {
    /// Creates a [`ColumnBox`] from an inclusive integer interval `[lower, upper]`.
    #[must_use]
    pub const fn new(lower: i64, upper: i64) -> Self {
        Self { lower, upper }
    }
}

/// Tag classifying the role of an edge in [`SymmetryGraph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum EdgeKind {
    /// Matrix term `a_{r,j} * x_j` connecting column `j` and row `r`.
    Matrix,
    /// Tie-order term `scale * x_j` connecting column `j` and tie coordinate `c`.
    Tie,
    /// Indicator binary trigger column `literal` attached to its defining big-M row.
    IndicatorLiteral,
    /// Indicator forced column `forced <= 0` attached to its defining big-M row.
    IndicatorForced,
}

/// One incident half-edge stored in adjacency lists of [`SymmetryGraph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct Neighbor {
    pub(crate) target: u32,
    pub(crate) kind: EdgeKind,
    pub(crate) weight: i64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum SideKind {
    Free,
    Finite(i64),
}

impl From<column::Side> for SideKind {
    fn from(side: column::Side) -> Self {
        match side {
            column::Side::Free => Self::Free,
            column::Side::Finite(v) => Self::Finite(v),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum IntegralityTag {
    Integer,
    Continuous,
}

impl From<column::Integrality> for IntegralityTag {
    fn from(kind: column::Integrality) -> Self {
        match kind {
            column::Integrality::Integer => Self::Integer,
            column::Integrality::Continuous => Self::Continuous,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum VertexSignature {
    Column {
        integrality: IntegralityTag,
        model_lower: SideKind,
        model_upper: SideKind,
        box_lower: i64,
        box_upper: i64,
        freeze_col: Option<u32>,
        objectives: Vec<(u32, i64)>,
    },
    Row {
        origin_level: Option<u32>,
        lower: Option<i64>,
        upper: Option<i64>,
        freeze_row: Option<u32>,
    },
    TieCoordinate,
}

/// Exact colored undirected bipartite symmetry graph `G = (V_col U V_row U V_tie, E)`.
#[derive(Clone, Debug)]
pub(crate) struct SymmetryGraph {
    num_cols: usize,
    offsets: Vec<u32>,
    edges: Vec<Neighbor>,
    initial_colors: Vec<u32>,
    frozen_cols: Vec<bool>,
    all_cols_discrete: bool,
}

impl SymmetryGraph {
    /// Builds [`SymmetryGraph`] from `problem`, column boxes, and hold equivariance metadata.
    pub(crate) fn build(
        problem: &problem::MipProblem,
        boxes: &[ColumnBox],
        lowering: &impl hold::HoldLowering,
        work_clock: &mut clock::WorkClock,
    ) -> Self {
        let num_cols = problem.columns().len();
        let num_rows = problem.rows().len();

        let (frozen_cols, frozen_rows) = collect_freeze_masks(problem, lowering);
        let obj_profiles = collect_objective_profiles(problem, num_cols);
        let tie_coords = collect_tie_coordinates(problem);
        let num_ties = tie_coords.len();
        let num_vertices = num_cols.saturating_add(num_rows).saturating_add(num_ties);

        let tie_slot_by_coord: BTreeMap<u32, u32> = tie_coords
            .iter()
            .enumerate()
            .filter_map(|(idx, &coord)| {
                u32::try_from(num_cols.saturating_add(num_rows).saturating_add(idx))
                    .ok()
                    .map(|v| (coord, v))
            })
            .collect();

        let mut degrees = vec![0_u32; num_vertices];
        let mut raw_edges: Vec<(u32, Neighbor)> = Vec::new();
        accumulate_problem_edges(
            problem,
            num_cols,
            &tie_slot_by_coord,
            &mut degrees,
            &mut raw_edges,
        );

        let (offsets, edges) = build_csr(num_vertices, raw_edges);
        let mut signatures = Vec::with_capacity(num_vertices);
        append_column_signatures(problem, boxes, &frozen_cols, &obj_profiles, &mut signatures);
        append_row_signatures(problem, &frozen_rows, &mut signatures);
        for _ in 0..num_ties {
            signatures.push(VertexSignature::TieCoordinate);
        }

        let initial_colors = assign_degree_presplit_colors(&signatures, &degrees);
        let all_cols_discrete = check_all_cols_discrete(&initial_colors, num_cols);

        let work = u64::try_from(num_vertices.saturating_add(edges.len() / 2)).unwrap_or(u64::MAX);
        work_clock.record(clock::CounterFamily::Detection, work.max(1));

        Self {
            num_cols,
            offsets,
            edges,
            initial_colors,
            frozen_cols,
            all_cols_discrete,
        }
    }

    pub(crate) fn num_cols(&self) -> usize {
        self.num_cols
    }

    pub(crate) fn num_vertices(&self) -> usize {
        self.initial_colors.len()
    }

    pub(crate) fn initial_colors(&self) -> &[u32] {
        &self.initial_colors
    }

    pub(crate) fn frozen_cols(&self) -> &[bool] {
        &self.frozen_cols
    }

    pub(crate) fn all_cols_discrete(&self) -> bool {
        self.all_cols_discrete
    }

    pub(crate) fn neighbors(&self, vertex: u32) -> &[Neighbor] {
        let slot = usize::try_from(vertex).unwrap_or(usize::MAX);
        let Some(&start) = self.offsets.get(slot) else {
            return &[];
        };
        let Some(&end) = self.offsets.get(slot.saturating_add(1)) else {
            return &[];
        };
        let s = usize::try_from(start).unwrap_or(0);
        let e = usize::try_from(end).unwrap_or(s);

        self.edges.get(s..e).unwrap_or(&[])
    }
}

fn collect_freeze_masks(
    problem: &problem::MipProblem,
    lowering: &impl hold::HoldLowering,
) -> (Vec<bool>, Vec<bool>) {
    let mut frozen_cols = vec![false; problem.columns().len()];
    let mut frozen_rows = vec![false; problem.rows().len()];

    if !lowering.is_equivariant() {
        for (level_id, _) in problem.objectives().levels() {
            let (cols, rows) = lowering.support(level_id);
            for col in cols {
                if let Some(flag) = frozen_cols.get_mut(col.slot()) {
                    *flag = true;
                }
            }
            for row_id in rows {
                if let Some(flag) = frozen_rows.get_mut(row_id.slot()) {
                    *flag = true;
                }
            }
        }
    }

    for family in problem.families().iter() {
        if !family.is_equivariant() {
            for col in family.support().iter().chain(family.owned()) {
                if let Some(flag) = frozen_cols.get_mut(col.slot()) {
                    *flag = true;
                }
            }
        }
    }

    (frozen_cols, frozen_rows)
}

fn collect_objective_profiles(
    problem: &problem::MipProblem,
    num_cols: usize,
) -> Vec<Vec<(u32, i64)>> {
    let mut profiles = vec![Vec::new(); num_cols];
    for (level_id, level) in problem.objectives().levels() {
        if let Some(objective) = problem.objectives().objective(level.objective()) {
            let lvl_idx = level_id.get();
            for &(col, coeff) in objective.terms() {
                if coeff != 0
                    && let Some(entries) = profiles.get_mut(col.slot())
                {
                    entries.push((lvl_idx, coeff));
                }
            }
        }
    }

    profiles
}

fn collect_tie_coordinates(problem: &problem::MipProblem) -> Vec<u32> {
    let mut coords: Vec<u32> = problem
        .tie()
        .entries()
        .iter()
        .filter(|entry| entry.scale() != 0)
        .map(|entry| entry.coordinate().get())
        .collect();
    coords.sort_unstable();
    coords.dedup();

    coords
}

fn accumulate_problem_edges(
    problem: &problem::MipProblem,
    num_cols: usize,
    tie_slot_by_coord: &BTreeMap<u32, u32>,
    degrees: &mut [u32],
    raw_edges: &mut Vec<(u32, Neighbor)>,
) {
    let mut push_edge = |u: u32, v: u32, kind: EdgeKind, weight: i64| {
        raw_edges.push((
            u,
            Neighbor {
                target: v,
                kind,
                weight,
            },
        ));
        raw_edges.push((
            v,
            Neighbor {
                target: u,
                kind,
                weight,
            },
        ));
        if let Some(d) = degrees.get_mut(usize::try_from(u).unwrap_or(usize::MAX)) {
            *d = d.saturating_add(1);
        }
        if let Some(d) = degrees.get_mut(usize::try_from(v).unwrap_or(usize::MAX)) {
            *d = d.saturating_add(1);
        }
    };

    for (row_id, row) in problem.rows().iter() {
        let Some(row_v) = u32::try_from(num_cols.saturating_add(row_id.slot())).ok() else {
            continue;
        };
        for &(col_id, coeff) in row.terms() {
            if coeff == 0 {
                continue;
            }
            push_edge(col_id.get(), row_v, EdgeKind::Matrix, coeff);
        }
    }

    for entry in problem.tie().entries() {
        if entry.scale() == 0 {
            continue;
        }
        if let Some(&tie_v) = tie_slot_by_coord.get(&entry.coordinate().get()) {
            push_edge(entry.column().get(), tie_v, EdgeKind::Tie, entry.scale());
        }
    }

    for ind in problem.indicators().records() {
        let Some(row_v) = u32::try_from(num_cols.saturating_add(ind.row().slot())).ok() else {
            continue;
        };
        push_edge(ind.literal().get(), row_v, EdgeKind::IndicatorLiteral, 1);
        push_edge(ind.forced().get(), row_v, EdgeKind::IndicatorForced, 1);
    }
}

fn build_csr(
    num_vertices: usize,
    mut raw_edges: Vec<(u32, Neighbor)>,
) -> (Vec<u32>, Vec<Neighbor>) {
    raw_edges.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut counts = vec![0_u32; num_vertices];
    for &(u, _) in &raw_edges {
        if let Some(cnt) = counts.get_mut(usize::try_from(u).unwrap_or(usize::MAX)) {
            *cnt = cnt.saturating_add(1);
        }
    }

    let mut offsets = Vec::with_capacity(num_vertices.saturating_add(1));
    let mut running = 0_u32;
    offsets.push(0);
    for cnt in counts {
        running = running.saturating_add(cnt);
        offsets.push(running);
    }

    let edges = raw_edges.into_iter().map(|(_, n)| n).collect();

    (offsets, edges)
}

fn append_column_signatures(
    problem: &problem::MipProblem,
    boxes: &[ColumnBox],
    frozen_cols: &[bool],
    obj_profiles: &[Vec<(u32, i64)>],
    signatures: &mut Vec<VertexSignature>,
) {
    for (col_id, col) in problem.columns().iter() {
        let slot = col_id.slot();
        let fallback = col.domain_bounds();
        let col_box = boxes
            .get(slot)
            .copied()
            .unwrap_or_else(|| ColumnBox::new(fallback.lower(), fallback.upper()));
        let frozen = frozen_cols.get(slot).copied().unwrap_or(false);
        let objectives = obj_profiles.get(slot).cloned().unwrap_or_default();
        signatures.push(VertexSignature::Column {
            integrality: IntegralityTag::from(col.integrality()),
            model_lower: SideKind::from(col.lower()),
            model_upper: SideKind::from(col.upper()),
            box_lower: col_box.lower,
            box_upper: col_box.upper,
            freeze_col: frozen.then_some(col_id.get()),
            objectives,
        });
    }
}

fn append_row_signatures(
    problem: &problem::MipProblem,
    frozen_rows: &[bool],
    signatures: &mut Vec<VertexSignature>,
) {
    for (row_id, row) in problem.rows().iter() {
        let origin_level = match row.origin() {
            row::Origin::Model(_) => None,
            row::Origin::Level(level) => Some(level.get()),
        };
        let (lower, upper) = row.bounds();
        let frozen = frozen_rows.get(row_id.slot()).copied().unwrap_or(false);
        signatures.push(VertexSignature::Row {
            origin_level,
            lower,
            upper,
            freeze_row: frozen.then_some(row_id.get()),
        });
    }
}

fn assign_degree_presplit_colors(signatures: &[VertexSignature], degrees: &[u32]) -> Vec<u32> {
    let mut order: Vec<usize> = (0..signatures.len()).collect();
    order.sort_by(|&a, &b| {
        signatures
            .get(a)
            .cmp(&signatures.get(b))
            .then_with(|| a.cmp(&b))
    });

    // First assign exact base colors from sorted signatures, then sub-split non-singleton base
    // color cells by exact vertex degree before refinement starts.
    let mut base_colors = vec![0_u32; signatures.len()];
    let mut base_counts = Vec::<u32>::new();
    let mut current_sig: Option<&VertexSignature> = None;
    let mut current_color = 0_u32;

    for &idx in &order {
        let Some(sig) = signatures.get(idx) else {
            continue;
        };
        if current_sig != Some(sig) {
            if current_sig.is_some() {
                current_color = current_color.saturating_add(1);
            }
            current_sig = Some(sig);
            base_counts.push(0);
        }
        if let Some(cell) = base_colors.get_mut(idx) {
            *cell = current_color;
        }
        if let Some(cnt) = base_counts.get_mut(usize::try_from(current_color).unwrap_or(0)) {
            *cnt = cnt.saturating_add(1);
        }
    }

    order.sort_by(|&a, &b| {
        let ca = base_colors.get(a).copied().unwrap_or(0);
        let cb = base_colors.get(b).copied().unwrap_or(0);
        let count_a = base_counts
            .get(usize::try_from(ca).unwrap_or(0))
            .copied()
            .unwrap_or(0);
        ca.cmp(&cb)
            .then_with(|| {
                if count_a > 1 {
                    degrees.get(a).cmp(&degrees.get(b))
                } else {
                    std::cmp::Ordering::Equal
                }
            })
            .then_with(|| a.cmp(&b))
    });

    let mut colors = vec![0_u32; signatures.len()];
    let mut last_key: Option<(u32, u32)> = None;
    let mut color = 0_u32;

    for idx in order {
        let base = base_colors.get(idx).copied().unwrap_or(0);
        let deg = degrees.get(idx).copied().unwrap_or(0);
        let cnt = base_counts
            .get(usize::try_from(base).unwrap_or(0))
            .copied()
            .unwrap_or(0);
        let split_deg = if cnt > 1 { deg } else { 0 };
        let key = (base, split_deg);
        if last_key != Some(key) {
            if last_key.is_some() {
                color = color.saturating_add(1);
            }
            last_key = Some(key);
        }
        if let Some(out) = colors.get_mut(idx) {
            *out = color;
        }
    }

    colors
}

fn check_all_cols_discrete(colors: &[u32], num_cols: usize) -> bool {
    let mut col_colors: Vec<u32> = colors.iter().take(num_cols).copied().collect();
    col_colors.sort_unstable();

    col_colors.windows(2).all(|w| w.first() != w.get(1))
}
