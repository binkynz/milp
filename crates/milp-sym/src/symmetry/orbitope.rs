//! Exact `S_k` symmetric group orbitopal extraction and verification.
//!
//! Recognizes full `S_k` symmetric matrix actions `M in R^{m x k}` from exact
//! generating permutations, certifies generator completeness via exact column
//! transposition pairing and packing staircase row verification, and produces
//! [`OrbitopalSpec`] descriptors without floating-point tolerances.
//!
//! # References
//!
//! - Volker Kaibel and Marc E. Pfetsch (2008). Packing and partitioning orbitopes.
//!   Mathematical Programming 114:1-36.
//! - Volker Kaibel, Matthias Peinhardt, and Marc E. Pfetsch (2011). Orbitopal fixing.
//!   Discrete Optimization 8(4):595-610.

use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};

use milp_core::{clock, problem};

use super::verify;

/// Structural type of row coupling shared across the columns of an orbitope matrix.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OrbitopeKind {
    /// At-most-one / packing binary staircase: each row sums to `<= 1` (`packing_rows`).
    Packing,
    /// Equal-one / partitioning binary staircase: each row sums to `== 1`.
    Partitioning,
    /// General full column-symmetry matrix without row packing bounds.
    Full,
}

/// Verified `S_k` orbitope matrix `M` (`rows x cols`) where columns permute simultaneously.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OrbitopalSpec {
    /// Column indices sorted row-by-row (`matrix[r][c]` is `u32` column slot).
    pub matrix: Vec<Vec<u32>>,
    /// Number of rows `m` in the orbitope matrix.
    pub rows: usize,
    /// Number of columns `k >= 2` permuted by `S_k`.
    pub cols: usize,
    /// Number of leading rows in `matrix` forming a packing/partitioning staircase prefix (`<= rows`).
    pub staircase_rows: usize,
    /// Number of leading rows in `matrix` with exact partitioning (`== 1`) row sums (`<= staircase_rows`).
    pub partitioning_rows: usize,
    /// Orbitope constraint classification.
    pub kind: OrbitopeKind,
}

/// Extracts disjoint verified `S_k` orbitopes from `generators` and `problem`.
#[must_use]
pub fn extract_orbitopes(
    problem: &problem::Problem,
    generators: &[verify::Permutation],
    clock: &mut clock::DetClock,
) -> Vec<OrbitopalSpec> {
    if generators.is_empty() {
        return Vec::new();
    }

    let binary_flags = binary_column_flags(problem);
    let (packing_sets, partitioning_sets) = extract_row_packings(problem, &binary_flags, clock);

    let components = split_generator_components(generators);
    let mut specs = Vec::new();

    for comp_gens in components {
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(comp_gens.len()).unwrap_or(u64::MAX),
        );
        if let Some(spec) = try_extract_component_orbitope(
            &comp_gens,
            &binary_flags,
            &packing_sets,
            &partitioning_sets,
        ) {
            specs.push(spec);
        }
    }

    specs
}

fn binary_column_flags(problem: &problem::Problem) -> Vec<bool> {
    let bounds_vec = problem.steering_bounds();
    problem
        .columns()
        .iter()
        .map(|(cid, col)| {
            let is_int = matches!(col.integrality(), problem::column::Integrality::Integer);
            let (lo, hi) = match bounds_vec.get(cid.slot()) {
                Some(Ok(b)) => (b.lower(), b.upper()),
                _ => (col.bounds().lower(), col.bounds().upper()),
            };
            is_int && lo == 0 && hi == 1
        })
        .collect()
}

fn extract_row_packings(
    problem: &problem::Problem,
    binary_flags: &[bool],
    clock: &mut clock::DetClock,
) -> (BTreeSet<Vec<u32>>, BTreeSet<Vec<u32>>) {
    let mut packing = BTreeSet::new();
    let mut partitioning = BTreeSet::new();
    let mut scan_ops = 0_u64;

    for (_, con) in problem.constraints().iter() {
        scan_ops = scan_ops.saturating_add(1);
        match con.kind() {
            problem::constraint::ConstraintKind::Cardinality(card) => {
                if card.rhs() == 1 {
                    scan_ops =
                        scan_ops.saturating_add(u64::try_from(card.columns().len()).unwrap_or(0));
                    let cols: Vec<u32> = card
                        .columns()
                        .iter()
                        .filter_map(|c| u32::try_from(c.slot()).ok())
                        .filter(|&c| binary_flags.get(c as usize).copied().unwrap_or(false))
                        .collect();
                    if cols.len() == card.columns().len() && cols.len() >= 2 {
                        let mut sorted = cols;
                        sorted.sort_unstable();
                        match card.sense() {
                            problem::constraint::CardinalitySense::AtMost => {
                                packing.insert(sorted);
                            }
                            problem::constraint::CardinalitySense::Equal => {
                                partitioning.insert(sorted);
                            }
                            problem::constraint::CardinalitySense::AtLeast => {}
                        }
                    }
                }
            }
            problem::constraint::ConstraintKind::Linear(row) => {
                let (lo, hi) = row.range().bounds();
                scan_ops = scan_ops.saturating_add(u64::try_from(row.terms().len()).unwrap_or(0));
                let all_unit_pos = !row.terms().is_empty()
                    && row.terms().iter().all(|&(col, coeff)| {
                        coeff == 1 && binary_flags.get(col.slot()).copied().unwrap_or(false)
                    });
                let all_unit_neg = !all_unit_pos
                    && !row.terms().is_empty()
                    && row.terms().iter().all(|&(col, coeff)| {
                        coeff == -1 && binary_flags.get(col.slot()).copied().unwrap_or(false)
                    });
                if !all_unit_pos && !all_unit_neg {
                    continue;
                }
                let mut cols: Vec<u32> = row
                    .terms()
                    .iter()
                    .filter_map(|&(c, _)| u32::try_from(c.slot()).ok())
                    .collect();
                cols.sort_unstable();
                if cols.len() < 2 {
                    continue;
                }
                if all_unit_pos {
                    match (lo, hi) {
                        (Some(1), Some(1)) => {
                            partitioning.insert(cols);
                        }
                        (lo_b, Some(1)) if lo_b.is_none_or(|l| l <= 0) => {
                            packing.insert(cols);
                        }
                        _ => {}
                    }
                } else {
                    match (lo, hi) {
                        (Some(-1), Some(-1)) => {
                            partitioning.insert(cols);
                        }
                        (Some(-1), hi_b) if hi_b.is_none_or(|h| h >= 0) => {
                            packing.insert(cols);
                        }
                        _ => {}
                    }
                }
            }
            problem::constraint::ConstraintKind::Indicator(_) | _ => {}
        }
    }
    clock.record(clock::CounterFamily::Detection, scan_ops);

    (packing, partitioning)
}

fn split_generator_components(generators: &[verify::Permutation]) -> Vec<Vec<verify::Permutation>> {
    let mut col_to_comp: BTreeMap<u32, usize> = BTreeMap::new();
    let mut gen_comp: Vec<usize> = Vec::with_capacity(generators.len());
    let mut uf_parent: Vec<usize> = Vec::new();

    for perm in generators {
        if perm.is_identity() {
            continue;
        }
        let cid = uf_parent.len();
        uf_parent.push(cid);
        gen_comp.push(cid);
        for &(col, _) in &perm.support {
            if let Some(&prev_cid) = col_to_comp.get(&col) {
                uf_union(&mut uf_parent, cid, prev_cid);
            } else {
                col_to_comp.insert(col, cid);
            }
        }
    }

    let mut grouped: BTreeMap<usize, Vec<verify::Permutation>> = BTreeMap::new();
    let mut non_id = generators.iter().filter(|p| !p.is_identity());
    for cid in gen_comp {
        if let Some(perm) = non_id.next() {
            let root = uf_find(&mut uf_parent, cid);
            grouped.entry(root).or_default().push(perm.clone());
        }
    }

    grouped.into_values().collect()
}

fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
    let mut root = x;
    while let Some(&p) = parent.get(root) {
        if p == root {
            break;
        }
        root = p;
    }
    while x != root {
        let Some(&next) = parent.get(x) else {
            break;
        };
        if let Some(p) = parent.get_mut(x) {
            *p = root;
        }
        x = next;
    }

    root
}

fn uf_union(parent: &mut [usize], a: usize, b: usize) {
    let ra = uf_find(parent, a);
    let rb = uf_find(parent, b);
    if ra != rb {
        let lo = ra.min(rb);
        let hi = ra.max(rb);
        if let Some(p) = parent.get_mut(hi) {
            *p = lo;
        }
    }
}

pub(super) fn collect_component_orbits(comp_gens: &[verify::Permutation]) -> Vec<Vec<u32>> {
    let mut orbit_map: BTreeMap<u32, usize> = BTreeMap::new();
    let mut orbits: Vec<Vec<u32>> = Vec::new();
    let mut moved_cols: Vec<u32> = Vec::new();
    for perm in comp_gens {
        for &(c, _) in &perm.support {
            moved_cols.push(c);
        }
    }
    moved_cols.sort_unstable();
    moved_cols.dedup();

    for &start in &moved_cols {
        if orbit_map.contains_key(&start) {
            continue;
        }
        let oid = orbits.len();
        let mut queue = vec![start];
        orbit_map.insert(start, oid);
        let mut q_head = 0_usize;
        while let Some(&u) = queue.get(q_head) {
            q_head = q_head.saturating_add(1);
            for perm in comp_gens {
                let img = perm.image_of(u);
                if let Entry::Vacant(entry) = orbit_map.entry(img) {
                    entry.insert(oid);
                    queue.push(img);
                }
            }
        }
        queue.sort_unstable();
        orbits.push(queue);
    }

    orbits
}

fn try_extract_component_orbitope(
    comp_gens: &[verify::Permutation],
    binary_flags: &[bool],
    packing_sets: &BTreeSet<Vec<u32>>,
    partitioning_sets: &BTreeSet<Vec<u32>>,
) -> Option<OrbitopalSpec> {
    if comp_gens.is_empty() {
        return None;
    }

    // Collect all orbits of the component generators on moved columns.
    let orbits = collect_component_orbits(comp_gens);

    let k = orbits.first()?.len();
    if k < 2 || orbits.iter().any(|o| o.len() != k) {
        return None;
    }

    // Only pure binary orbitopes support standard orbitopal column-pair fixing.
    for orbit in &orbits {
        for &c in orbit {
            if !binary_flags.get(c as usize).copied().unwrap_or(false) {
                return None;
            }
        }
    }

    // Align rows `r = 0..m-1` onto the column ordering of row `0` via orbit action of generators:
    // verify an adjacent/pairwise transposition generator group induces consistent bijections on every row.
    let aligned = align_matrix_by_transpositions(comp_gens, &orbits)?;
    let reordered = classify_and_reorder_matrix(aligned, packing_sets, partitioning_sets);
    let rows = reordered.matrix.len();

    Some(OrbitopalSpec {
        matrix: reordered.matrix,
        rows,
        cols: k,
        staircase_rows: reordered.staircase_rows,
        partitioning_rows: reordered.partitioning_rows,
        kind: reordered.kind,
    })
}

fn align_matrix_by_transpositions(
    comp_gens: &[verify::Permutation],
    orbits: &[Vec<u32>],
) -> Option<Vec<Vec<u32>>> {
    let row0 = orbits.first()?;
    let k = row0.len();
    let anchor = *row0.first()?;
    let stab_gens = subgroup_stabilizing(comp_gens, anchor);
    let mut matrix = Vec::with_capacity(orbits.len());
    matrix.push(row0.clone());

    for row in orbits.iter().skip(1) {
        let mut aligned_row = vec![u32::MAX; k];
        let mut col0_to_row: BTreeMap<u32, u32> = BTreeMap::new();

        let mut candidates = Vec::new();
        for &cand in row {
            if stab_gens.iter().all(|g| g.image_of(cand) == cand) {
                candidates.push(cand);
            }
        }
        let allow_s2_pair = k == 2 && stab_gens.is_empty() && candidates.len() == 2;
        if candidates.len() != 1 && !allow_s2_pair {
            return None;
        }
        let anchor_r = *candidates.first()?;
        col0_to_row.insert(anchor, anchor_r);

        let mut queue = vec![anchor];
        let mut head = 0_usize;
        while let Some(&x0) = queue.get(head) {
            head = head.saturating_add(1);
            let Some(&xr) = col0_to_row.get(&x0) else {
                continue;
            };
            for perm in comp_gens {
                let nx0 = perm.image_of(x0);
                let nxr = perm.image_of(xr);
                if let Some(&existing) = col0_to_row.get(&nx0) {
                    if existing != nxr {
                        return None;
                    }
                } else {
                    col0_to_row.insert(nx0, nxr);
                    queue.push(nx0);
                }
            }
        }
        if col0_to_row.len() != k {
            return None;
        }
        for (c_idx, &x0) in row0.iter().enumerate() {
            let xr = *col0_to_row.get(&x0)?;
            if let Some(slot) = aligned_row.get_mut(c_idx) {
                *slot = xr;
            }
        }
        if aligned_row.contains(&u32::MAX) {
            return None;
        }
        let mut sorted_aligned = aligned_row.clone();
        sorted_aligned.sort_unstable();
        if sorted_aligned != *row {
            return None;
        }
        matrix.push(aligned_row);
    }

    if !verify_full_symmetric_action(comp_gens, row0) {
        return None;
    }

    Some(matrix)
}

fn subgroup_stabilizing(gens: &[verify::Permutation], fixed: u32) -> Vec<verify::Permutation> {
    let mut stab = Vec::new();
    for g in gens {
        if g.image_of(fixed) == fixed {
            stab.push(g.clone());
        }
    }
    // Also include small products g_i * g_j^-1 in case stabilizer elements aren't direct generators
    for g1 in gens {
        let img1 = g1.image_of(fixed);
        if img1 == fixed {
            continue;
        }
        for g2 in gens {
            if g2.image_of(fixed) == img1 {
                // g2^-1 * g1 fixes `fixed`
                let inv2 = g2.inverse();
                let mut prod_support = Vec::new();
                let mut keys: Vec<u32> = g1
                    .support
                    .iter()
                    .map(|&(c, _)| c)
                    .chain(g2.support.iter().map(|&(c, _)| c))
                    .collect();
                keys.sort_unstable();
                keys.dedup();
                for c in keys {
                    let v = inv2.image_of(g1.image_of(c));
                    if v != c {
                        prod_support.push((c, v));
                    }
                }
                if !prod_support.is_empty() {
                    stab.push(verify::Permutation {
                        support: prod_support,
                    });
                }
            }
        }
    }

    stab
}

fn verify_full_symmetric_action(gens: &[verify::Permutation], row0: &[u32]) -> bool {
    let k = row0.len();
    if k == 2 {
        return gens.iter().any(|g| {
            let (Some(&a), Some(&b)) = (row0.first(), row0.get(1)) else {
                return false;
            };
            g.image_of(a) == b && g.image_of(b) == a
        });
    }

    // Count how many adjacent / direct swaps or 2-transitivity tests pass:
    // For k >= 3, an action on `k` points is `S_k` if it is 2-transitive AND contains a transposition,
    // OR if direct BFS of stabilizer chains verifies every point in the point stabilizer's orbit!
    // Check point stabilizer of row0[0] has single transitive orbit of size `k - 1` on `row0[1..]`,
    // and double stabilizer has orbit of size `k - 2` etc., OR a generator induces a pure 2-cycle on `row0`!
    let mut has_pure_swap = false;
    for g in gens {
        let moved: Vec<u32> = row0
            .iter()
            .copied()
            .filter(|&x| g.image_of(x) != x)
            .collect();
        if moved.len() == 2 {
            has_pure_swap = true;
            break;
        }
    }
    if has_pure_swap {
        // A transitive group generated by elements that acts transitively AND has a transposition:
        // verify BFS reachability from every pair under point stabilizer of `row0[0]`.
        let anchor = match row0.first() {
            Some(&x) => x,
            None => return false,
        };
        let stab = subgroup_stabilizing(gens, anchor);
        if let Some(&second) = row0.get(1) {
            let mut visited = BTreeMap::new();
            let mut q = vec![second];
            visited.insert(second, ());
            let mut head = 0_usize;
            while let Some(&u) = q.get(head) {
                head = head.saturating_add(1);
                for s in &stab {
                    let v = s.image_of(u);
                    if let Entry::Vacant(entry) = visited.entry(v) {
                        entry.insert(());
                        q.push(v);
                    }
                }
            }
            return visited.len() == k.saturating_sub(1);
        }
    }

    let mut adj_swaps_seen = vec![false; k.saturating_sub(1)];
    for g in gens {
        let moved: Vec<usize> = row0
            .iter()
            .enumerate()
            .filter(|&(_, &c)| g.image_of(c) != c)
            .map(|(i, _)| i)
            .collect();
        if moved.len() == 2
            && let (Some(&i0), Some(&i1)) = (moved.first(), moved.get(1))
            && i0.saturating_add(1) == i1
            && let Some(flag) = adj_swaps_seen.get_mut(i0)
        {
            *flag = true;
        }
    }

    adj_swaps_seen.into_iter().all(|f| f)
}

/// Verifies that the restriction of `<gens>` to sorted orbit `orbit` generates the full
/// symmetric group `Sym(orbit)` by closing induced transpositions under generator conjugation.
pub(super) fn verify_orbit_symmetric_action(gens: &[verify::Permutation], orbit: &[u32]) -> bool {
    let k = orbit.len();
    if k < 2 {
        return false;
    }
    if k == 2 {
        return gens.iter().any(|g| {
            let (Some(&a), Some(&b)) = (orbit.first(), orbit.get(1)) else {
                return false;
            };
            g.image_of(a) == b && g.image_of(b) == a
        });
    }

    let mut queue: Vec<(usize, usize)> = Vec::new();
    for g in gens {
        let mut moved_indices: Vec<usize> = Vec::new();
        for (idx, &col) in orbit.iter().enumerate() {
            if g.image_of(col) != col {
                moved_indices.push(idx);
                if moved_indices.len() > 2 {
                    break;
                }
            }
        }
        if let [i0, i1] = moved_indices.as_slice() {
            queue.push((*i0, *i1));
        }
    }
    if queue.is_empty() {
        return false;
    }

    let mut parent: Vec<usize> = (0..k).collect();
    let mut merges = 0_usize;
    while let Some((a, b)) = queue.pop() {
        let ra = uf_find(&mut parent, a);
        let rb = uf_find(&mut parent, b);
        if ra == rb {
            continue;
        }
        uf_union(&mut parent, ra, rb);
        merges = merges.saturating_add(1);
        if merges == k.saturating_sub(1) {
            return true;
        }
        let (Some(&col_a), Some(&col_b)) = (orbit.get(a), orbit.get(b)) else {
            return false;
        };
        for g in gens {
            let Ok(ia) = orbit.binary_search(&g.image_of(col_a)) else {
                return false;
            };
            let Ok(ib) = orbit.binary_search(&g.image_of(col_b)) else {
                return false;
            };
            if ia != ib && uf_find(&mut parent, ia) != uf_find(&mut parent, ib) {
                queue.push((ia, ib));
            }
        }
    }

    false
}

struct ReorderedOrbitope {
    matrix: Vec<Vec<u32>>,
    kind: OrbitopeKind,
    staircase_rows: usize,
    partitioning_rows: usize,
}

fn classify_and_reorder_matrix(
    matrix: Vec<Vec<u32>>,
    packing_sets: &BTreeSet<Vec<u32>>,
    partitioning_sets: &BTreeSet<Vec<u32>>,
) -> ReorderedOrbitope {
    let mut part_rows = Vec::new();
    let mut pack_rows = Vec::new();
    let mut other_rows = Vec::new();

    for row in matrix {
        let mut sorted = row.clone();
        sorted.sort_unstable();
        if partitioning_sets.contains(&sorted) {
            part_rows.push(row);
        } else if packing_sets.contains(&sorted) {
            pack_rows.push(row);
        } else {
            other_rows.push(row);
        }
    }

    let partitioning_rows = part_rows.len();
    let staircase_rows = partitioning_rows.saturating_add(pack_rows.len());
    let kind = if pack_rows.is_empty() && other_rows.is_empty() && partitioning_rows > 0 {
        OrbitopeKind::Partitioning
    } else if other_rows.is_empty() && staircase_rows > 0 {
        OrbitopeKind::Packing
    } else {
        OrbitopeKind::Full
    };

    let mut reordered = Vec::with_capacity(staircase_rows.saturating_add(other_rows.len()));
    reordered.extend(part_rows);
    reordered.extend(pack_rows);
    reordered.extend(other_rows);

    ReorderedOrbitope {
        matrix: reordered,
        kind,
        staircase_rows,
        partitioning_rows,
    }
}
