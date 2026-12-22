//! Connected symmetry support factorization, Omega-lex indexing, and orbital CSR structures.
//!
//! Decomposes generating automorphisms into independent connected column
//! factors, builds static `Omega`-lex rank vectors with tie directions, and
//! compiles CSR stabilizer indices + constraint bias directions for dynamic
//! orbital fixing without floating-point heuristics.
//!
//! # References
//!
//! - Francois Margot (2002). Pruning by isomorphism in branch-and-cut.
//!   Mathematical Programming 94:71-90.
//! - James Ostrowski, Jeff Linderoth, Fabrizio Rossi, and Stefano Smriglio (2011).
//!   Orbital branching. Mathematical Programming 126:147-178.
//! - Christopher Hojny and Marc E. Pfetsch (2019). Polytopes associated with symmetry
//!   handling. Mathematical Programming 175:197-240.

use std::collections::BTreeMap;

use milp_core::{clock, problem};

use super::{orbitope, util, verify};

/// Column value preference inferred when breaking orbital ties dynamically.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OrbitalDirection {
    /// Push lexicographic leaders toward upper bounds / `1` first.
    Upper,
    /// Push lexicographic leaders toward lower bounds / `0` first.
    Lower,
}

/// Static lexicographic constraint component extracted from one independent symmetry factor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LexFactor {
    /// Independent generator subset belonging to this connected factor.
    pub generators: Vec<verify::Permutation>,
    /// Ordered column slots forming `Omega` (`0..k`) in canonical branching order.
    pub omega: Vec<u32>,
    /// Rank lookup (`Some(pos)` if in `omega`, `None` otherwise).
    pub omega_rank: Vec<Option<u32>>,
    /// Value preference direction inferred from global row/objective signs.
    pub tau_sign: OrbitalDirection,
}

/// Dynamic orbital fixing CSR index allowing fast stabilizer orbit computation.
#[derive(Clone, Debug)]
pub struct OrbitalGroup {
    /// Column preference chosen from global row/objective signs.
    pub direction: OrbitalDirection,
    /// Binary columns eligible for orbital fixing (`num_cols` flags).
    pub binary_cols: Vec<bool>,
    /// Generator list (`0..num_gens`) indexed by CSR lists.
    pub generators: Vec<verify::Permutation>,
    /// CSR offsets into `gen_moved_cols` (`num_gens + 1`).
    gen_offsets: Vec<usize>,
    /// Columns moved by each generator `(col, image)`.
    gen_moved_cols: Vec<(u32, u32)>,
    /// Column-to-generators CSR offsets (`num_cols + 1`) listing generators moving `col`.
    col_gen_offsets: Vec<usize>,
    /// Flattened generator indices touching each column.
    col_gen_indices: Vec<usize>,
    /// Target image of `col` under the parallel generator in `col_gen_indices`.
    col_gen_images: Vec<u32>,
}

impl OrbitalGroup {
    /// Returns all `(col, image)` pairs across every generator in CSR order.
    #[must_use]
    pub fn gen_moved_cols(&self) -> &[(u32, u32)] {
        &self.gen_moved_cols
    }

    /// Returns the `(col, image)` slice moved by generator `gid`, if in range.
    #[must_use]
    pub fn moved_cols_for_gen(&self, gid: usize) -> Option<&[(u32, u32)]> {
        let start = *self.gen_offsets.get(gid)?;
        let end = *self.gen_offsets.get(gid.saturating_add(1))?;
        self.gen_moved_cols.get(start..end)
    }

    /// Returns the generator index slice touching column `col`, if in range.
    #[must_use]
    pub fn gen_indices_for_col(&self, col: usize) -> Option<&[usize]> {
        let start = *self.col_gen_offsets.get(col)?;
        let end = *self.col_gen_offsets.get(col.saturating_add(1))?;
        self.col_gen_indices.get(start..end)
    }

    /// Returns parallel slices of generator indices and image columns for `col`.
    pub(super) fn gen_edges_for_col(&self, col: usize) -> Option<(&[usize], &[u32])> {
        let start = *self.col_gen_offsets.get(col)?;
        let end = *self.col_gen_offsets.get(col.saturating_add(1))?;
        let gids = self.col_gen_indices.get(start..end)?;
        let imgs = self.col_gen_images.get(start..end)?;
        Some((gids, imgs))
    }
}

/// Verified canonical pairwise binary lexicographic ordering `follower <= leader`
/// (`y_{follower} - y_{leader} <= 0`) extracted from a non-orbitope `S_k` component.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BinaryLexPair {
    /// Canonical lower-index leader column (`leader.slot() < follower.slot()`).
    pub leader: problem::column::Id,
    /// Canonical higher-index follower column constrained by `follower - leader <= 0`.
    pub follower: problem::column::Id,
}

/// Extracted pairwise binary lexicographic cuts and generator coverage mask for non-orbitope factors.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StaticBinaryLexPlan {
    /// Canonical pairwise ordering inequalities `y_{follower} - y_{leader} <= 0`.
    pub pairs: Vec<BinaryLexPair>,
    /// Per-generator mask (`0..num_gens`) marking generators broken by `pairs`.
    pub covered_gens: Vec<bool>,
}

/// Complete compiled symmetry breaking plan derived from detected generators.
#[derive(Clone, Debug)]
pub struct SymmetryStructure {
    /// Independent generator support factors for static `Omega`-lex breaking.
    pub lex_factors: Vec<LexFactor>,
    /// Dynamic orbital stabilizer CSR index across all generators.
    pub orbital_group: Option<OrbitalGroup>,
}

/// Decomposes `generators` into connected factors and builds `Omega`-lex and CSR orbital data.
#[must_use]
pub fn compile_structure(
    problem: &problem::Problem,
    generators: &[verify::Permutation],
    clock: &mut clock::DetClock,
) -> SymmetryStructure {
    let non_identity: Vec<verify::Permutation> = generators
        .iter()
        .filter(|g| !g.is_identity())
        .cloned()
        .collect();
    if non_identity.is_empty() {
        return SymmetryStructure {
            lex_factors: Vec::new(),
            orbital_group: None,
        };
    }

    let num_cols = problem.columns().len();
    let binary_cols = util::binary_column_flags(problem);
    let direction = choose_orbital_direction(problem, &non_identity, &binary_cols, clock);
    let lex_factors = build_lex_factors(num_cols, &non_identity, direction, clock);
    let orbital_group = build_orbital_group(num_cols, non_identity, binary_cols, direction, clock);

    SymmetryStructure {
        lex_factors,
        orbital_group: Some(orbital_group),
    }
}

/// Determines whether symmetric binary columns tend to be upper-bounded (packing/indicator)
/// or lower-bounded (covering), returning exact `OrbitalDirection`.
#[must_use]
pub fn choose_orbital_direction(
    problem: &problem::Problem,
    generators: &[verify::Permutation],
    binary_cols: &[bool],
    clock: &mut clock::DetClock,
) -> OrbitalDirection {
    let num_cols = problem.columns().len();
    let mut in_sym = vec![false; num_cols];
    for perm in generators {
        for &(col, _) in &perm.support {
            if let Some(flag) = in_sym.get_mut(col as usize) {
                *flag = true;
            }
        }
    }

    let mut upper_bias = 0_i128;
    let mut lower_bias = 0_i128;

    for (_, con) in problem.constraints().iter() {
        match con.kind() {
            problem::constraint::ConstraintKind::Linear(row) => {
                let (lo, hi) = row.range().bounds();
                clock.record(
                    clock::CounterFamily::Detection,
                    u64::try_from(row.terms().len()).unwrap_or(u64::MAX),
                );
                for &(col, coeff) in row.terms() {
                    let s = col.slot();
                    if !in_sym.get(s).copied().unwrap_or(false)
                        || !binary_cols.get(s).copied().unwrap_or(false)
                    {
                        continue;
                    }
                    if hi.is_some() {
                        if coeff > 0 {
                            upper_bias = upper_bias.saturating_add(1);
                        } else if coeff < 0 {
                            lower_bias = lower_bias.saturating_add(1);
                        }
                    }
                    if lo.is_some() {
                        if coeff > 0 {
                            lower_bias = lower_bias.saturating_add(1);
                        } else if coeff < 0 {
                            upper_bias = upper_bias.saturating_add(1);
                        }
                    }
                }
            }
            problem::constraint::ConstraintKind::Indicator(ind) => {
                let lit_s = ind.literal().slot();
                if in_sym.get(lit_s).copied().unwrap_or(false)
                    && binary_cols.get(lit_s).copied().unwrap_or(false)
                {
                    match ind.active_on() {
                        problem::constraint::ActiveOn::One => {
                            upper_bias = upper_bias.saturating_add(1);
                        }
                        problem::constraint::ActiveOn::Zero => {
                            lower_bias = lower_bias.saturating_add(1);
                        }
                    }
                }
                let (lo, hi) = ind.range().bounds();
                clock.record(
                    clock::CounterFamily::Detection,
                    u64::try_from(ind.terms().len()).unwrap_or(u64::MAX),
                );
                for &(col, coeff) in ind.terms() {
                    let s = col.slot();
                    if !in_sym.get(s).copied().unwrap_or(false)
                        || !binary_cols.get(s).copied().unwrap_or(false)
                    {
                        continue;
                    }
                    if hi.is_some() {
                        if coeff > 0 {
                            upper_bias = upper_bias.saturating_add(1);
                        } else if coeff < 0 {
                            lower_bias = lower_bias.saturating_add(1);
                        }
                    }
                    if lo.is_some() {
                        if coeff > 0 {
                            lower_bias = lower_bias.saturating_add(1);
                        } else if coeff < 0 {
                            upper_bias = upper_bias.saturating_add(1);
                        }
                    }
                }
            }
            problem::constraint::ConstraintKind::Cardinality(card) => {
                clock.record(
                    clock::CounterFamily::Detection,
                    u64::try_from(card.columns().len()).unwrap_or(u64::MAX),
                );
                let sym_count = card
                    .columns()
                    .iter()
                    .filter(|c| {
                        let s = c.slot();
                        in_sym.get(s).copied().unwrap_or(false)
                            && binary_cols.get(s).copied().unwrap_or(false)
                    })
                    .count();
                let weight = i128::try_from(sym_count).unwrap_or(i128::MAX);
                match card.sense() {
                    problem::constraint::CardinalitySense::AtMost => {
                        upper_bias = upper_bias.saturating_add(weight);
                    }
                    problem::constraint::CardinalitySense::AtLeast => {
                        lower_bias = lower_bias.saturating_add(weight);
                    }
                    problem::constraint::CardinalitySense::Equal => {
                        upper_bias = upper_bias.saturating_add(weight);
                    }
                }
            }
            _ => {}
        }
    }

    if lower_bias > upper_bias {
        OrbitalDirection::Lower
    } else {
        OrbitalDirection::Upper
    }
}

fn build_lex_factors(
    num_cols: usize,
    generators: &[verify::Permutation],
    direction: OrbitalDirection,
    clock: &mut clock::DetClock,
) -> Vec<LexFactor> {
    let mut col_to_comp: BTreeMap<u32, usize> = BTreeMap::new();
    let mut parent: Vec<usize> = (0..generators.len()).collect();

    for (gid, perm) in generators.iter().enumerate() {
        for &(c, _) in &perm.support {
            if let Some(&prev) = col_to_comp.get(&c) {
                util::uf_union(&mut parent, gid, prev);
            } else {
                col_to_comp.insert(c, gid);
            }
        }
    }

    let mut comp_map: BTreeMap<usize, Vec<verify::Permutation>> = BTreeMap::new();
    for (gid, perm) in generators.iter().enumerate() {
        let root = util::uf_find(&mut parent, gid);
        comp_map.entry(root).or_default().push(perm.clone());
    }

    let mut factors = Vec::with_capacity(comp_map.len());
    for (_, comp_gens) in comp_map {
        let mut support_cols: Vec<u32> = comp_gens
            .iter()
            .flat_map(|g| g.support.iter().map(|&(c, _)| c))
            .collect();
        support_cols.sort_unstable();
        support_cols.dedup();

        let mut omega_rank = vec![None; num_cols];
        for (rank_pos, &col) in support_cols.iter().enumerate() {
            if let Some(slot) = omega_rank.get_mut(col as usize) {
                *slot = u32::try_from(rank_pos).ok();
            }
        }
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(support_cols.len()).unwrap_or(u64::MAX),
        );

        factors.push(LexFactor {
            generators: comp_gens,
            omega: support_cols,
            omega_rank,
            tau_sign: direction,
        });
    }

    factors
}

fn build_orbital_group(
    num_cols: usize,
    generators: Vec<verify::Permutation>,
    binary_cols: Vec<bool>,
    direction: OrbitalDirection,
    clock: &mut clock::DetClock,
) -> OrbitalGroup {
    let num_gens = generators.len();
    let mut gen_offsets = Vec::with_capacity(num_gens.saturating_add(1));
    let mut gen_moved_cols = Vec::new();
    let mut by_col: Vec<Vec<(usize, u32)>> = vec![Vec::new(); num_cols];

    let mut cursor = 0_usize;
    for (gid, perm) in generators.iter().enumerate() {
        gen_offsets.push(cursor);
        for &(col, img) in &perm.support {
            gen_moved_cols.push((col, img));
            if let Some(list) = by_col.get_mut(col as usize)
                && list.last().copied().map(|(g, _)| g) != Some(gid)
            {
                list.push((gid, img));
            }
            cursor = cursor.saturating_add(1);
        }
    }
    gen_offsets.push(cursor);

    let mut col_gen_offsets = Vec::with_capacity(num_cols.saturating_add(1));
    let mut col_gen_indices = Vec::new();
    let mut col_gen_images = Vec::new();
    let mut c_cursor = 0_usize;
    for list in by_col {
        col_gen_offsets.push(c_cursor);
        c_cursor = c_cursor.saturating_add(list.len());
        for (gid, img) in list {
            col_gen_indices.push(gid);
            col_gen_images.push(img);
        }
    }
    col_gen_offsets.push(c_cursor);

    clock.record(
        clock::CounterFamily::Detection,
        u64::try_from(gen_moved_cols.len()).unwrap_or(u64::MAX),
    );

    OrbitalGroup {
        direction,
        binary_cols,
        generators,
        gen_offsets,
        gen_moved_cols,
        col_gen_offsets,
        col_gen_indices,
        col_gen_images,
    }
}

/// Extracts canonical pairwise binary lexicographic ordering pairs (`y_{follower} - y_{leader} <= 0`)
/// from non-orbitope `S_2` / `S_k` symmetry components that have a single binary orbit
/// (with optional continuous/non-binary shadow orbits) while respecting `orbitope_gen_covered`.
#[must_use]
pub fn extract_non_orbitope_binary_lex_pairs(
    structure: &SymmetryStructure,
    orbitope_gen_covered: &[bool],
    has_uncovered_binary: bool,
    clock: &mut clock::DetClock,
) -> StaticBinaryLexPlan {
    let Some(group) = &structure.orbital_group else {
        return StaticBinaryLexPlan::default();
    };
    let num_gens = group.generators.len();
    if !has_uncovered_binary {
        return StaticBinaryLexPlan {
            pairs: Vec::new(),
            covered_gens: vec![false; num_gens],
        };
    }

    let mut uncovered: Vec<(usize, &verify::Permutation)> = Vec::new();
    let mut scan_ops = 0_u64;
    for (gid, perm) in group.generators.iter().enumerate() {
        if !orbitope_gen_covered.get(gid).copied().unwrap_or(false) && !perm.is_identity() {
            scan_ops = scan_ops
                .saturating_add(u64::try_from(perm.support.len()).unwrap_or(u64::MAX).max(1));
            uncovered.push((gid, perm));
        }
    }
    if scan_ops > 0 {
        clock.record(clock::CounterFamily::Detection, scan_ops);
    }
    if uncovered.is_empty() {
        return StaticBinaryLexPlan {
            pairs: Vec::new(),
            covered_gens: vec![false; num_gens],
        };
    }

    let mut col_to_comp: BTreeMap<u32, usize> = BTreeMap::new();
    let mut parent: Vec<usize> = (0..uncovered.len()).collect();
    for (pos, &(_, perm)) in uncovered.iter().enumerate() {
        for &(col, _) in &perm.support {
            if let Some(&prev) = col_to_comp.get(&col) {
                util::uf_union(&mut parent, pos, prev);
            } else {
                col_to_comp.insert(col, pos);
            }
        }
    }

    let mut components: BTreeMap<usize, Vec<(usize, verify::Permutation)>> = BTreeMap::new();
    for (pos, &(gid, perm)) in uncovered.iter().enumerate() {
        let root = util::uf_find(&mut parent, pos);
        components
            .entry(root)
            .or_default()
            .push((gid, perm.clone()));
    }

    let mut pairs = Vec::new();
    let mut covered_gens = vec![false; num_gens];

    for (_, comp_items) in components {
        let comp_perms: Vec<verify::Permutation> =
            comp_items.iter().map(|(_, p)| p.clone()).collect();
        let orbits = orbitope::collect_component_orbits(&comp_perms);
        let orbit_cols: usize = orbits.iter().map(Vec::len).sum();
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(orbit_cols.saturating_mul(comp_perms.len().max(1))).unwrap_or(u64::MAX),
        );

        let mut binary_orbits = orbits.iter().filter(|orbit| {
            orbit.len() >= 2
                && orbit
                    .iter()
                    .all(|&c| group.binary_cols.get(c as usize).copied().unwrap_or(false))
        });
        let Some(chain) = binary_orbits.next() else {
            continue;
        };
        if binary_orbits.next().is_some() {
            // Multi-row binary matrix components retain dynamic orbital fixing across rows.
            continue;
        }
        if !orbitope::verify_orbit_symmetric_action(&comp_perms, chain) {
            continue;
        }

        for w in chain.windows(2) {
            if let [leader_slot, follower_slot] = *w {
                pairs.push(BinaryLexPair {
                    leader: problem::column::Id::new(leader_slot),
                    follower: problem::column::Id::new(follower_slot),
                });
            }
        }

        for (gid, perm) in comp_items {
            if chain.iter().any(|&c| perm.image_of(c) != c)
                && let Some(flag) = covered_gens.get_mut(gid)
            {
                *flag = true;
            }
        }
    }

    StaticBinaryLexPlan {
        pairs,
        covered_gens,
    }
}
