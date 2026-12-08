//! Symmetry component decomposition, canonical `Omega` walk order, and per-component method
//! assignment (`Orbitopal`, `Lex`, or `Orbital`).
//!
//! Enforces strict component separation: moved columns partition into connected generator-support
//! components, and each component is assigned at most one symmetry-handling method.
//!
//! # References
//!
//! - Volker Kaibel, Marc E. Pfetsch (2008). Packing and partitioning orbitopes. Mathematical
//!   Programming 114(1):1-36.
//! - Volker Kaibel, Matthias Peinhardt, Marc E. Pfetsch (2011). Orbitopal fixing. Discrete
//!   Optimization 8(4):595-610.
//! - Christopher Hojny, Marc E. Pfetsch (2019). Polytopes associated with symmetry handling.
//!   Mathematical Programming 175(1):197-240.

use std::collections::BTreeMap;

use milp_core::clock;
use milp_core::domain;
use milp_core::model::{column, problem, row};

use crate::symmetry::{graph, verify};

/// Configuration flags governing symmetry component factorization.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FactorOptions {
    /// Detect walk-consistent block `S_k` symmetries for orbitopal fixing.
    pub orbitopal: bool,
    /// Use general `Omega`-lex propagation when orbitopal fixing does not apply.
    pub lex: bool,
    /// Use dynamic orbital fixing on `tie-fixing` components where static lex is inactive.
    pub orbital: bool,
}

impl Default for FactorOptions {
    fn default() -> Self {
        Self {
            orbitopal: true,
            lex: true,
            orbital: true,
        }
    }
}

/// Binary `m x k` matrix equipped with verified adjacent block transpositions `(B_i B_{i+1})`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct OrbitopalSpec {
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) matrix: Vec<Vec<column::Id>>,
    pub(crate) prefix_all_packing: Vec<bool>,
}

/// Directed generator permutation ordered along the component's canonical `Omega` walk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LexRule {
    pub(crate) pairs: Vec<LexPair>,
}

/// One ordered coordinate comparison `(tau_sign * x[col]) vs (tau_sign * x[image_col])`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LexPair {
    pub(crate) col: column::Id,
    pub(crate) image_col: column::Id,
    pub(crate) both_integer: bool,
    pub(crate) tau_sign: i8,
}

/// Sparse moved-column generator mapping for dynamic orbital stabilizer computation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct OrbitalGenerator {
    pub(crate) mapping: Vec<(column::Id, column::Id)>,
}

/// Exclusive symmetry-handling method assigned to a single [`SymmetryComponent`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ComponentMethod {
    /// Walk-consistent block `S_k` orbitopal fixing.
    Orbitopal(OrbitopalSpec),
    /// General `Omega`-lex propagation (covers both `gamma` and `gamma^{-1}`).
    Lex { rules: Vec<LexRule> },
    /// Dynamic orbital fixing along branching decisions (tie-fixing components only).
    Orbital { generators: Vec<OrbitalGenerator> },
}

/// One connected generator-support symmetry component with its exclusive handling method.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SymmetryComponent {
    pub(crate) columns: Vec<column::Id>,
    pub(crate) root_boxes: Vec<(column::Id, graph::ColumnBox)>,
    pub(crate) method: ComponentMethod,
}

/// Complete symmetry decomposition ready for root and search-node propagation.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SymmetryModel {
    num_cols: usize,
    tie_action: verify::TieAction,
    support_columns: Vec<column::Id>,
    omega_rank: Vec<u32>,
    tau_sign: Vec<i8>,
    components: Vec<SymmetryComponent>,
}

impl SymmetryModel {
    /// Creates an empty [`SymmetryModel`] with no symmetry components.
    #[must_use]
    pub fn empty(num_cols: usize) -> Self {
        Self {
            num_cols,
            tie_action: verify::TieAction::None,
            support_columns: Vec::new(),
            omega_rank: (0..num_cols)
                .filter_map(|i| u32::try_from(i).ok())
                .collect(),
            tau_sign: vec![1_i8; num_cols],
            components: Vec::new(),
        }
    }

    /// Number of structural columns at detection time.
    #[must_use]
    pub fn num_cols(&self) -> usize {
        self.num_cols
    }

    /// Aggregate action of verified symmetries on tie-breaking entries.
    #[must_use]
    pub fn tie_action(&self) -> verify::TieAction {
        self.tie_action
    }

    /// Returns `true` if no active symmetry components exist.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.components.is_empty()
    }

    /// Number of connected symmetry components handled by a propagator.
    #[must_use]
    pub fn component_count(&self) -> usize {
        self.components.len()
    }

    /// Total moved columns spanned by verified symmetry components.
    #[must_use]
    pub fn support_columns(&self) -> &[column::Id] {
        &self.support_columns
    }

    /// Number of orbitopal components assigned.
    #[must_use]
    pub fn orbitopal_count(&self) -> usize {
        self.components
            .iter()
            .filter(|c| matches!(c.method, ComponentMethod::Orbitopal(_)))
            .count()
    }

    /// Number of static `Omega`-lex components assigned.
    #[must_use]
    pub fn lex_count(&self) -> usize {
        self.components
            .iter()
            .filter(|c| matches!(c.method, ComponentMethod::Lex { .. }))
            .count()
    }

    /// Number of dynamic orbital components assigned.
    #[must_use]
    pub fn orbital_count(&self) -> usize {
        self.components
            .iter()
            .filter(|c| matches!(c.method, ComponentMethod::Orbital { .. }))
            .count()
    }

    pub(crate) fn components(&self) -> &[SymmetryComponent] {
        &self.components
    }
}

pub(crate) fn build_symmetry_model(
    problem: &problem::MipProblem,
    boxes: &[graph::ColumnBox],
    frozen_cols: &[bool],
    generators: &[verify::Generator],
    opts: FactorOptions,
    work_clock: &mut clock::WorkClock,
) -> SymmetryModel {
    let num_cols = problem.columns().len();
    if generators.is_empty() {
        return SymmetryModel::empty(num_cols);
    }

    let overall_tie_action = aggregate_tie_action(generators.iter());
    let (omega_rank, tau_sign) = build_omega_order(problem, generators);

    let (comp_cols_list, comp_gen_indices) = decompose_support_components(num_cols, generators);
    let verify_ctx = verify::VerificationContext::new(problem, boxes, frozen_cols);

    let mut support_columns = Vec::new();
    let mut components = Vec::new();

    for (cols, gen_idxs) in comp_cols_list.into_iter().zip(comp_gen_indices) {
        let comp_gens: Vec<&verify::Generator> = gen_idxs
            .iter()
            .filter_map(|&idx| generators.get(idx))
            .collect();
        let comp_tie = aggregate_tie_action(comp_gens.iter().copied());

        let method = assign_component_method(
            problem,
            boxes,
            &verify_ctx,
            &cols,
            &comp_gens,
            comp_tie,
            &omega_rank,
            &tau_sign,
            opts,
            work_clock,
        );
        let Some(method) = method else {
            continue;
        };

        support_columns.extend_from_slice(&cols);
        let root_boxes: Vec<(column::Id, graph::ColumnBox)> = cols
            .iter()
            .map(|&col| {
                let fb = problem
                    .columns()
                    .get(col)
                    .map_or(domain::Bounds::ZERO, column::Column::domain_bounds);
                let cb = boxes
                    .get(col.slot())
                    .copied()
                    .unwrap_or_else(|| graph::ColumnBox::new(fb.lower(), fb.upper()));
                (col, cb)
            })
            .collect();

        components.push(SymmetryComponent {
            columns: cols,
            root_boxes,
            method,
        });
    }

    support_columns.sort_unstable();
    support_columns.dedup();

    SymmetryModel {
        num_cols,
        tie_action: overall_tie_action,
        support_columns,
        omega_rank,
        tau_sign,
        components,
    }
}

fn aggregate_tie_action<'a>(
    gens: impl IntoIterator<Item = &'a verify::Generator>,
) -> verify::TieAction {
    let mut action = verify::TieAction::None;
    for generator in gens {
        match generator.tie_action() {
            verify::TieAction::Permuting => return verify::TieAction::Permuting,
            verify::TieAction::Fixing => action = verify::TieAction::Fixing,
            verify::TieAction::None => {}
        }
    }

    action
}

fn build_omega_order(
    problem: &problem::MipProblem,
    generators: &[verify::Generator],
) -> (Vec<u32>, Vec<i8>) {
    let num_cols = problem.columns().len();
    let mut entries: Vec<(u32, column::Id, i64)> = problem
        .tie()
        .entries()
        .iter()
        .filter(|e| e.scale() != 0)
        .map(|e| (e.coordinate().get(), e.column(), e.scale()))
        .collect();
    entries.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    // Precompute columns touched by a Permuting generator so `Fixing` columns retain `+1` sign.
    let mut in_permuting_tie = vec![false; num_cols];
    for generator in generators {
        if generator.tie_action() == verify::TieAction::Permuting {
            for &(from, to) in generator.mapping() {
                if let Some(f) = in_permuting_tie.get_mut(from.slot()) {
                    *f = true;
                }
                if let Some(t) = in_permuting_tie.get_mut(to.slot()) {
                    *t = true;
                }
            }
        }
    }

    let mut omega_rank = vec![0_u32; num_cols];
    let mut tau_sign = vec![1_i8; num_cols];
    let mut assigned = vec![false; num_cols];
    let mut next_rank = 0_u32;

    for &(_, col, scale) in &entries {
        let slot = col.slot();
        if let Some(flag) = assigned.get_mut(slot)
            && !*flag
        {
            *flag = true;
            if let Some(r) = omega_rank.get_mut(slot) {
                *r = next_rank;
            }
            next_rank = next_rank.saturating_add(1);
            if in_permuting_tie.get(slot).copied().unwrap_or(false)
                && let Some(s) = tau_sign.get_mut(slot)
            {
                *s = if scale > 0 { 1 } else { -1 };
            }
        }
    }

    for (col_id, _) in problem.columns().iter() {
        let slot = col_id.slot();
        if let Some(flag) = assigned.get_mut(slot)
            && !*flag
        {
            *flag = true;
            if let Some(r) = omega_rank.get_mut(slot) {
                *r = next_rank;
            }
            next_rank = next_rank.saturating_add(1);
        }
    }

    (omega_rank, tau_sign)
}

fn decompose_support_components(
    num_cols: usize,
    generators: &[verify::Generator],
) -> (Vec<Vec<column::Id>>, Vec<Vec<usize>>) {
    let mut parent: Vec<usize> = (0..num_cols).collect();
    let mut moved = vec![false; num_cols];

    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while let Some(&p) = parent.get(x) {
            if p == x {
                break;
            }
            x = p;
        }
        x
    }

    fn union(parent: &mut [usize], a: usize, b: usize) {
        let ra = find(parent, a);
        let rb = find(parent, b);
        if ra == rb {
            return;
        }
        let (keep, drop_root) = if ra < rb { (ra, rb) } else { (rb, ra) };
        if let Some(slot) = parent.get_mut(drop_root) {
            *slot = keep;
        }
    }

    for generator in generators {
        let mut anchor: Option<usize> = None;
        for &(from, to) in generator.mapping() {
            let fs = from.slot();
            let ts = to.slot();
            if let Some(m) = moved.get_mut(fs) {
                *m = true;
            }
            if let Some(m) = moved.get_mut(ts) {
                *m = true;
            }
            if let Some(a) = anchor {
                union(&mut parent, a, fs);
                union(&mut parent, a, ts);
            } else {
                union(&mut parent, fs, ts);
                anchor = Some(fs);
            }
        }
    }

    let mut comp_cols: BTreeMap<usize, Vec<column::Id>> = BTreeMap::new();
    for (slot, &is_moved) in moved.iter().enumerate() {
        if !is_moved {
            continue;
        }
        let root = find(&mut parent, slot);
        if let Ok(col_idx) = u32::try_from(slot) {
            comp_cols
                .entry(root)
                .or_default()
                .push(column::Id::new(col_idx));
        }
    }

    let mut comp_gens: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (gen_idx, generator) in generators.iter().enumerate() {
        if let Some(&(first_col, _)) = generator.mapping().first() {
            let root = find(&mut parent, first_col.slot());
            comp_gens.entry(root).or_default().push(gen_idx);
        }
    }

    let mut cols_out = Vec::new();
    let mut gens_out = Vec::new();
    for (root, cols) in comp_cols {
        if cols.len() >= 2
            && let Some(gidxs) = comp_gens.remove(&root)
        {
            cols_out.push(cols);
            gens_out.push(gidxs);
        }
    }

    (cols_out, gens_out)
}

#[allow(clippy::too_many_arguments)]
fn assign_component_method(
    problem: &problem::MipProblem,
    boxes: &[graph::ColumnBox],
    verify_ctx: &verify::VerificationContext,
    comp_cols: &[column::Id],
    comp_gens: &[&verify::Generator],
    comp_tie: verify::TieAction,
    omega_rank: &[u32],
    tau_sign: &[i8],
    opts: FactorOptions,
    work_clock: &mut clock::WorkClock,
) -> Option<ComponentMethod> {
    if opts.orbitopal
        && let Some(spec) = detect_orbitopal_spec(
            problem, boxes, verify_ctx, comp_cols, comp_gens, omega_rank, tau_sign, work_clock,
        )
    {
        return Some(ComponentMethod::Orbitopal(spec));
    }

    if opts.lex {
        let rules = build_lex_rules(problem, comp_gens, omega_rank, tau_sign);
        if !rules.is_empty() {
            return Some(ComponentMethod::Lex { rules });
        }
    }

    if opts.orbital && comp_tie != verify::TieAction::Permuting {
        let generators = comp_gens
            .iter()
            .map(|generator| OrbitalGenerator {
                mapping: generator.mapping().to_vec(),
            })
            .collect();
        return Some(ComponentMethod::Orbital { generators });
    }

    None
}

#[allow(clippy::too_many_arguments)]
fn detect_orbitopal_spec(
    problem: &problem::MipProblem,
    boxes: &[graph::ColumnBox],
    verify_ctx: &verify::VerificationContext,
    comp_cols: &[column::Id],
    comp_gens: &[&verify::Generator],
    omega_rank: &[u32],
    tau_sign: &[i8],
    work_clock: &mut clock::WorkClock,
) -> Option<OrbitopalSpec> {
    let all_binary_pos = comp_cols.iter().all(|&col| {
        let Some(c) = problem.columns().get(col) else {
            return false;
        };
        if c.integrality() != column::Integrality::Integer {
            return false;
        }
        let cb = boxes.get(col.slot()).copied().unwrap_or_else(|| {
            graph::ColumnBox::new(c.domain_bounds().lower(), c.domain_bounds().upper())
        });
        let sign = tau_sign.get(col.slot()).copied().unwrap_or(1);

        cb.lower == 0 && cb.upper == 1 && sign == 1
    });
    if !all_binary_pos {
        return None;
    }

    let n = comp_cols.len();
    let mut involutions: Vec<&verify::Generator> = comp_gens
        .iter()
        .copied()
        .filter(|g| g.is_involution())
        .collect();
    involutions.sort_unstable_by_key(|g| g.mapping().len());

    // Partition candidate block sizes `(rows, cols)` where `rows * cols == n` and `cols >= 2`.
    // Prefer largest `cols` (`k`) dividing `n` first for strongest S_k orbitopal propagation.
    let mut candidate_sizes = Vec::new();
    for cols in (2..=n).rev() {
        if n.is_multiple_of(cols) {
            candidate_sizes.push((n / cols, cols));
        }
    }

    for (rows, cols) in candidate_sizes {
        let Some(blocks) =
            build_block_matrix_from_involutions(comp_cols, &involutions, rows, cols, omega_rank)
        else {
            continue;
        };

        if !verify_adjacent_block_transpositions(problem, verify_ctx, &blocks, work_clock) {
            continue;
        }

        let Some(ordered) = orient_and_check_walk_consistency(&blocks, omega_rank) else {
            continue;
        };

        let prefix_all_packing = compute_packing_rows(problem, &ordered);
        return Some(OrbitopalSpec {
            rows,
            cols,
            matrix: ordered,
            prefix_all_packing,
        });
    }

    None
}

fn build_block_matrix_from_involutions(
    comp_cols: &[column::Id],
    involutions: &[&verify::Generator],
    rows: usize,
    cols: usize,
    omega_rank: &[u32],
) -> Option<Vec<Vec<column::Id>>> {
    let target_len = rows.checked_mul(2)?;
    let matching: Vec<&verify::Generator> = involutions
        .iter()
        .copied()
        .filter(|g| g.mapping().len() == target_len)
        .collect();
    if matching.is_empty() {
        return None;
    }

    // Build blocks by traversing verified `2 * rows` involutions iteratively from an anchor block.
    // Extract canonical ordered pair lists `(left, right)` where `left[r] < right[r]` by `omega_rank`
    // or `(left_sorted)` when taking the first block.
    let anchor_col = comp_cols
        .iter()
        .copied()
        .min_by_key(|&c| omega_rank.get(c.slot()).copied().unwrap_or(u32::MAX))?;

    let seed_gen = matching
        .iter()
        .copied()
        .find(|g| g.image(anchor_col) != anchor_col)?;

    let mut block0: Vec<column::Id> = Vec::with_capacity(rows);
    let mut block1: Vec<column::Id> = Vec::with_capacity(rows);
    for &(from, to) in seed_gen.mapping() {
        let rf = omega_rank.get(from.slot()).copied().unwrap_or(u32::MAX);
        let rt = omega_rank.get(to.slot()).copied().unwrap_or(u32::MAX);
        if rf < rt {
            block0.push(from);
            block1.push(to);
        }
    }
    if block0.len() != rows {
        return None;
    }
    // Sort block0 by ascending omega_rank so row indices follow `block0`'s walk order.
    let mut perm_rows: Vec<(u32, column::Id, column::Id)> = block0
        .iter()
        .copied()
        .zip(block1.iter().copied())
        .map(|(a, b)| {
            let ra = omega_rank.get(a.slot()).copied().unwrap_or(u32::MAX);
            (ra, a, b)
        })
        .collect();
    perm_rows.sort_unstable_by_key(|&(ra, _, _)| ra);
    block0 = perm_rows.iter().map(|&(_, a, _)| a).collect();
    block1 = perm_rows.iter().map(|&(_, _, b)| b).collect();

    let mut blocks = vec![block0, block1];
    let mut used: Vec<column::Id> = blocks.iter().flatten().copied().collect();
    used.sort_unstable();

    // Generate all remaining disjoint blocks by applying `matching` involutions to discovered blocks.
    let mut cursor = 0_usize;
    while cursor < blocks.len() && blocks.len() < cols {
        let Some(cur_block) = blocks.get(cursor).cloned() else {
            break;
        };
        for &generator in &matching {
            let mapped: Vec<column::Id> = cur_block.iter().map(|&c| generator.image(c)).collect();
            let disjoint_from_all = mapped.iter().all(|c| used.binary_search(c).is_err());
            let valid_bijection = mapped.iter().all(|&c| comp_cols.binary_search(&c).is_ok());
            if disjoint_from_all && valid_bijection && mapped != cur_block {
                let mut sorted_m = mapped.clone();
                sorted_m.sort_unstable();
                sorted_m.dedup();
                if sorted_m.len() == rows {
                    blocks.push(mapped);
                    used.extend(sorted_m);
                    used.sort_unstable();
                }
            }
        }
        cursor = cursor.saturating_add(1);
    }

    if blocks.len() != cols || used.as_slice() != comp_cols {
        return None;
    }

    // Order the `cols` column-blocks in ascending omega_rank of their first row entry.
    blocks.sort_by_key(|b| {
        b.first()
            .and_then(|c| omega_rank.get(c.slot()).copied())
            .unwrap_or(u32::MAX)
    });

    Some(blocks)
}

fn verify_adjacent_block_transpositions(
    problem: &problem::MipProblem,
    verify_ctx: &verify::VerificationContext,
    blocks: &[Vec<column::Id>],
    work_clock: &mut clock::WorkClock,
) -> bool {
    let num_cols = problem.columns().len();
    let mut dense: Vec<u32> = (0..num_cols)
        .filter_map(|i| u32::try_from(i).ok())
        .collect();

    for pair in blocks.windows(2) {
        let (Some(left), Some(right)) = (pair.first(), pair.get(1)) else {
            return false;
        };
        if left.len() != right.len() {
            return false;
        }
        for (&a, &b) in left.iter().zip(right.iter()) {
            if let Some(s) = dense.get_mut(a.slot()) {
                *s = b.get();
            }
            if let Some(s) = dense.get_mut(b.slot()) {
                *s = a.get();
            }
        }
        let ok = verify_ctx.verify(problem, &dense, work_clock).is_some();
        for (&a, &b) in left.iter().zip(right.iter()) {
            if let Some(s) = dense.get_mut(a.slot()) {
                *s = a.get();
            }
            if let Some(s) = dense.get_mut(b.slot()) {
                *s = b.get();
            }
        }
        if !ok {
            return false;
        }
    }

    true
}

fn orient_and_check_walk_consistency(
    blocks: &[Vec<column::Id>],
    omega_rank: &[u32],
) -> Option<Vec<Vec<column::Id>>> {
    let cols = blocks.len();
    let rows = blocks.first()?.len();
    if rows == 0 || cols < 2 {
        return None;
    }

    let rank_of = |c: column::Id| omega_rank.get(c.slot()).copied().unwrap_or(u32::MAX);

    // Every block's internal row order must strictly increase in omega_rank.
    for b in blocks {
        if b.len() != rows {
            return None;
        }
        for w in b.windows(2) {
            if let (Some(&r0), Some(&r1)) = (w.first(), w.get(1))
                && rank_of(r0) >= rank_of(r1)
            {
                return None;
            }
        }
    }

    // Build row-major matrix `matrix[r][c]`.
    let mut matrix = vec![vec![column::Id::new(0); cols]; rows];
    for (c, b) in blocks.iter().enumerate() {
        for (r, &col) in b.iter().enumerate() {
            if let Some(cell) = matrix.get_mut(r).and_then(|row_vec| row_vec.get_mut(c)) {
                *cell = col;
            }
        }
    }

    // Check either column-major walk (`B_0 < B_1 < ... < B_{k-1}` globally) or row-major walk
    // (`M[r][0] < M[r][1] < ...` and every entry of row `r0` precedes every entry of `r1 > r0`).
    let is_col_major = blocks.windows(2).all(|pair| {
        let (Some(b0), Some(b1)) = (pair.first(), pair.get(1)) else {
            return false;
        };
        let max_0 = b0.iter().copied().map(rank_of).max().unwrap_or(u32::MAX);
        let min_1 = b1.iter().copied().map(rank_of).min().unwrap_or(0);

        max_0 < min_1
    });

    let is_row_major = if is_col_major {
        true
    } else {
        let row_ordered = matrix.iter().all(|row_cols| {
            row_cols
                .windows(2)
                .all(|w| matches!((w.first(), w.get(1)), (Some(&a), Some(&b)) if rank_of(a) < rank_of(b)))
        });
        let inter_row_ordered = matrix.windows(2).all(|pair| {
            let (Some(r0), Some(r1)) = (pair.first(), pair.get(1)) else {
                return false;
            };
            let max_0 = r0.iter().copied().map(rank_of).max().unwrap_or(u32::MAX);
            let min_1 = r1.iter().copied().map(rank_of).min().unwrap_or(0);

            max_0 < min_1
        });
        row_ordered && inter_row_ordered
    };

    if is_col_major || is_row_major {
        Some(matrix)
    } else {
        None
    }
}

fn compute_packing_rows(problem: &problem::MipProblem, matrix: &[Vec<column::Id>]) -> Vec<bool> {
    let rows = matrix.len();
    let mut is_packing = vec![false; rows];

    // Index candidate single-sign `<= 1` rows over column sets of size >= 2.
    let mut packing_col_sets: Vec<Vec<column::Id>> = Vec::new();
    for (_, listed) in problem.rows().iter() {
        if !matches!(listed.origin(), row::Origin::Model(_)) {
            continue;
        }
        let terms = listed.terms();
        if terms.len() < 2 {
            continue;
        }
        let (lb, ub) = listed.bounds();
        let all_pos_one = terms.iter().all(|&(_, coeff)| coeff == 1) && ub == Some(1);
        let all_neg_one = terms.iter().all(|&(_, coeff)| coeff == -1) && lb == Some(-1);
        if all_pos_one || all_neg_one {
            let mut cols: Vec<column::Id> = terms.iter().map(|&(c, _)| c).collect();
            cols.sort_unstable();
            packing_col_sets.push(cols);
        }
    }
    packing_col_sets.sort_unstable();

    for (r_idx, row_cols) in matrix.iter().enumerate() {
        let mut target = row_cols.clone();
        target.sort_unstable();
        if packing_col_sets.binary_search(&target).is_ok()
            && let Some(slot) = is_packing.get_mut(r_idx)
        {
            *slot = true;
        }
    }

    let mut prefix_all_packing = Vec::with_capacity(rows);
    let mut running = true;
    for flag in is_packing {
        running = running && flag;
        prefix_all_packing.push(running);
    }

    prefix_all_packing
}

fn build_lex_rules(
    problem: &problem::MipProblem,
    comp_gens: &[&verify::Generator],
    omega_rank: &[u32],
    tau_sign: &[i8],
) -> Vec<LexRule> {
    let is_int = |col: column::Id| {
        problem
            .columns()
            .get(col)
            .is_some_and(|c| c.integrality() == column::Integrality::Integer)
    };
    let make_rule = |pairs_raw: Vec<(column::Id, column::Id)>| -> Option<LexRule> {
        let mut pairs: Vec<LexPair> = pairs_raw
            .into_iter()
            .filter(|&(col, image_col)| col != image_col)
            .map(|(col, image_col)| LexPair {
                col,
                image_col,
                both_integer: is_int(col) && is_int(image_col),
                tau_sign: tau_sign.get(col.slot()).copied().unwrap_or(1),
            })
            .collect();
        pairs.sort_unstable_by_key(|p| omega_rank.get(p.col.slot()).copied().unwrap_or(u32::MAX));
        (!pairs.is_empty()).then_some(LexRule { pairs })
    };

    let mut rules = Vec::new();
    for &generator in comp_gens {
        // `tau(x) >=_lex tau(gamma * x)` compares `x[j]` against `x[gamma^{-1}(j)]`.
        let forward_inv: Vec<(column::Id, column::Id)> = generator
            .mapping()
            .iter()
            .map(|&(from, to)| (to, from))
            .collect();
        if let Some(rule) = make_rule(forward_inv) {
            rules.push(rule);
        }
        if !generator.is_involution() {
            let backward: Vec<(column::Id, column::Id)> = generator.mapping().to_vec();
            if let Some(rule) = make_rule(backward) {
                rules.push(rule);
            }
        }
    }

    rules
}
