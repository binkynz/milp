//! Exact verification of candidate MIP column automorphisms.
//!
//! Independently checks every candidate column permutation against all bounds,
//! integralities, objectives, linear constraints, native indicators (including
//! `active_on` and `mode`), native cardinalities (`sense`, `rhs`), freeze
//! masks, and optional tie coordinates in exact integer arithmetic.
//!
//! # References
//!
//! - Marc E. Pfetsch and Thomas Rehn (2019). A computational comparison of
//!   symmetry handling methods for mixed integer programs. Mathematical
//!   Programming Computation 11:37-93.

mod build;
mod check;
mod index;

use std::collections::BTreeMap;

use milp_core::{clock, problem};

use super::graph;

/// Sparse or dense column permutation representation over `0..num_cols`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Permutation {
    /// Non-trivial support `[(col_j, image(col_j))]` sorted by column slot.
    pub support: Vec<(u32, u32)>,
}

impl Permutation {
    /// Constructs a canonical permutation from its dense mapping `col -> image(col)`.
    #[must_use]
    pub fn from_dense(mapping: &[u32]) -> Self {
        let mut support = Vec::new();
        for (idx, &img) in mapping.iter().enumerate() {
            if let Ok(c) = u32::try_from(idx)
                && c != img
            {
                support.push((c, img));
            }
        }

        Self { support }
    }

    /// Returns true if this permutation is the identity mapping.
    #[must_use]
    pub fn is_identity(&self) -> bool {
        self.support.is_empty()
    }

    /// Evaluates the image of `col` in `O(log |support|)`.
    #[must_use]
    pub fn image_of(&self, col: u32) -> u32 {
        match self.support.binary_search_by_key(&col, |&(c, _)| c) {
            Ok(pos) => self.support.get(pos).map_or(col, |&(_, img)| img),
            Err(_) => col,
        }
    }

    /// Expands this sparse permutation into a dense array over `0..num_cols`.
    #[must_use]
    pub fn to_dense(&self, num_cols: usize) -> Vec<u32> {
        let mut dense: Vec<u32> = (0..num_cols)
            .filter_map(|i| u32::try_from(i).ok())
            .collect();
        for &(col, img) in &self.support {
            if let Some(slot) = dense.get_mut(col as usize) {
                *slot = img;
            }
        }

        dense
    }

    /// Composes `self` after `other` (`x -> self(other(x))`).
    #[must_use]
    pub fn compose(&self, other: &Self, num_cols: usize) -> Self {
        let mut mapping: Vec<u32> = (0..num_cols)
            .filter_map(|i| u32::try_from(i).ok())
            .collect();
        for &(col, img) in &other.support {
            if let Some(slot) = mapping.get_mut(col as usize) {
                *slot = self.image_of(img);
            }
        }
        for &(col, img) in &self.support {
            if other.image_of(col) == col
                && let Some(slot) = mapping.get_mut(col as usize)
            {
                *slot = img;
            }
        }

        Self::from_dense(&mapping)
    }

    /// Computes the inverse permutation `p^-1`.
    #[must_use]
    pub fn inverse(&self) -> Self {
        let mut inv: Vec<(u32, u32)> = self.support.iter().map(|&(col, img)| (img, col)).collect();
        inv.sort_unstable();

        Self { support: inv }
    }

    /// Decomposes this permutation into disjoint cycles `(len >= 2)`.
    #[must_use]
    pub fn disjoint_cycles(&self) -> Vec<Vec<u32>> {
        let mut visited = BTreeMap::new();
        let mut cycles = Vec::new();
        for &(start, _) in &self.support {
            if visited.contains_key(&start) {
                continue;
            }
            let mut cycle = Vec::new();
            let mut cur = start;
            while !visited.contains_key(&cur) {
                visited.insert(cur, ());
                cycle.push(cur);
                cur = self.image_of(cur);
            }
            if cycle.len() >= 2 {
                cycles.push(cycle);
            }
        }

        cycles
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
struct CanonicalLinear {
    lower: Option<i64>,
    upper: Option<i64>,
    terms: Vec<(u32, i64)>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
struct CanonicalIndicator {
    active_on: u8,
    mode: u8,
    literal: u32,
    lower: Option<i64>,
    upper: Option<i64>,
    terms: Vec<(u32, i64)>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
struct CanonicalCardinality {
    sense: u8,
    rhs: u32,
    columns: Vec<u32>,
}

#[derive(Clone, Debug, Default)]
struct PermMapScratch {
    stamp: u32,
    col_stamp: Vec<u32>,
    img_stamp: Vec<u32>,
    dense_img: Vec<u32>,
}

impl PermMapScratch {
    fn begin(&mut self, num_cols: usize) -> u32 {
        if self.col_stamp.len() < num_cols {
            self.col_stamp.resize(num_cols, 0);
            self.img_stamp.resize(num_cols, 0);
            self.dense_img.resize(num_cols, 0);
        }
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.col_stamp.fill(0);
            self.img_stamp.fill(0);
            self.stamp = 1;
        }

        self.stamp
    }

    fn image_of(&self, col: u32) -> u32 {
        let idx = col as usize;
        if self.col_stamp.get(idx).copied() == Some(self.stamp) {
            self.dense_img.get(idx).copied().unwrap_or(col)
        } else {
            col
        }
    }
}

/// Reusable scratch buffers for [`AutomorphismVerifier::verify_with_scratch`].
#[derive(Clone, Debug, Default)]
pub(super) struct VerifyScratch {
    perm_map: PermMapScratch,
    touched: index::TouchedScratch,
    mapped_linear: CanonicalLinear,
    mapped_indicator: CanonicalIndicator,
    mapped_cardinality: CanonicalCardinality,
}

/// Pre-canonicalized problem structure enabling exact support-indexed verification
/// of candidate column permutations without approximation tolerances.
#[derive(Clone, Debug)]
pub struct AutomorphismVerifier {
    num_cols: usize,
    col_bounds: Vec<(Option<i64>, Option<i64>, bool)>,
    frozen_cols: Vec<bool>,
    obj_maps: Vec<BTreeMap<u32, i64>>,
    linear: index::IndexedRows<CanonicalLinear>,
    indicators: index::IndexedRows<CanonicalIndicator>,
    cardinalities: index::IndexedRows<CanonicalCardinality>,
    tie_coords: Vec<BTreeMap<u32, i64>>,
}

impl AutomorphismVerifier {
    /// Returns `true` if `perm` is a valid exact column automorphism, reusing `scratch`.
    #[must_use]
    pub(super) fn verify_with_scratch(
        &self,
        perm: &Permutation,
        scratch: &mut VerifyScratch,
        clock: &mut clock::DetClock,
    ) -> bool {
        if perm.is_identity() {
            return true;
        }
        if !self.validate_support(perm, &mut scratch.perm_map) {
            return false;
        }

        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(perm.support.len()).unwrap_or(u64::MAX),
        );

        for obj in &self.obj_maps {
            for &(col, img) in &perm.support {
                let c_a = obj.get(&col).copied().unwrap_or(0);
                let c_b = obj.get(&img).copied().unwrap_or(0);
                if c_a != c_b {
                    return false;
                }
            }
        }

        for coord in &self.tie_coords {
            for &(col, img) in &perm.support {
                let s_a = coord.get(&col).copied().unwrap_or(0);
                let s_b = coord.get(&img).copied().unwrap_or(0);
                if s_a != s_b {
                    return false;
                }
            }
        }

        if !self.verify_linear(perm, scratch, clock) {
            return false;
        }
        if !self.verify_indicators(perm, scratch, clock) {
            return false;
        }
        if !self.verify_cardinalities(perm, scratch, clock) {
            return false;
        }

        true
    }
}

pub(super) fn canonical_terms(
    terms: &[(problem::column::Id, i64)],
    num_cols: usize,
) -> Result<Vec<(u32, i64)>, graph::GraphError> {
    let mut acc: BTreeMap<u32, i128> = BTreeMap::new();
    for &(col, coeff) in terms {
        let slot =
            u32::try_from(col.slot()).map_err(|_| graph::GraphError::VertexOverflow(num_cols))?;
        let e = acc.entry(slot).or_insert(0);
        *e = (*e)
            .checked_add(i128::from(coeff))
            .ok_or(graph::GraphError::CoefficientOverflow)?;
    }
    let mut out = Vec::with_capacity(acc.len());
    for (c, v) in acc {
        if v == 0 {
            continue;
        }
        let exact = i64::try_from(v).map_err(|_| graph::GraphError::CoefficientOverflow)?;
        out.push((c, exact));
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem};

    use crate::{graph, verify};

    #[test]
    fn free_upper_column_and_finite_limit_column_are_not_symmetric() {
        let mut b = problem::builder::Builder::new();
        let free_col = b
            .add_column(
                problem::column::Column::sided(
                    problem::column::Side::Finite(0),
                    problem::column::Side::Free,
                    problem::column::Integrality::Continuous,
                )
                .expect("free col"),
            )
            .expect("free_col");
        let finite_col = b
            .add_column(
                problem::column::Column::sided(
                    problem::column::Side::Finite(0),
                    problem::column::Side::Finite(domain::BOUND_LIMIT),
                    problem::column::Integrality::Continuous,
                )
                .expect("finite col"),
            )
            .expect("finite_col");
        b.add_linear_domain(
            vec![(free_col, 1), (finite_col, 1)],
            domain::Range::between(0, 10).expect("range"),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("row");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(free_col, 1), (finite_col, 1)],
            0_i64,
            problem::objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let ctx = graph::DetectionContext {
            hold_lowering: None,
            tie_action: graph::TieAction::Ignore,
        };
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
        let sym_graph = graph::SymGraph::from_problem(&prob, ctx, &mut clk).expect("graph");
        let colors = sym_graph.init_colors();
        assert_ne!(
            colors.get(free_col.slot()),
            colors.get(finite_col.slot()),
            "unbounded upper side and finite BOUND_LIMIT upper side must get distinct colors"
        );

        let verifier =
            verify::AutomorphismVerifier::from_problem(&prob, ctx, &mut clk).expect("verifier");
        let swap = verify::Permutation::from_dense(&[
            u32::try_from(finite_col.slot()).expect("slot"),
            u32::try_from(free_col.slot()).expect("slot"),
        ]);
        assert!(
            !verifier.verify_with_scratch(&swap, &mut verify::VerifyScratch::default(), &mut clk),
            "swapping [0, +inf) with [0, BOUND_LIMIT] must be rejected"
        );
    }
}
