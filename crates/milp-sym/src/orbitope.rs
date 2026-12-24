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

use super::{util, verify};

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

    let binary_flags = util::binary_column_flags(problem);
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
            clock,
        ) {
            specs.push(spec);
        }
    }

    specs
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
                util::uf_union(&mut uf_parent, cid, prev_cid);
            } else {
                col_to_comp.insert(col, cid);
            }
        }
    }

    let mut grouped: BTreeMap<usize, Vec<verify::Permutation>> = BTreeMap::new();
    let mut non_id = generators.iter().filter(|p| !p.is_identity());
    for cid in gen_comp {
        if let Some(perm) = non_id.next() {
            let root = util::uf_find(&mut uf_parent, cid);
            grouped.entry(root).or_default().push(perm.clone());
        }
    }

    grouped.into_values().collect()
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
    clock: &mut clock::DetClock,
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
    // the generators must induce all of `S_k` on row `0` and commute with one bijection per row.
    let aligned = align_symmetric_matrix(comp_gens, &orbits, clock)?;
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

/// Aligns every orbit onto the column order of row `0`, or returns `None` unless the generators act
/// as the full symmetric group on row `0` and equivalently on every other row.
fn align_symmetric_matrix(
    comp_gens: &[verify::Permutation],
    orbits: &[Vec<u32>],
    clock: &mut clock::DetClock,
) -> Option<Vec<Vec<u32>>> {
    let row0 = orbits.first()?;
    // The transposition scan reads each generator once per column; the closure conjugates at most
    // `k - 1` merged transpositions by each generator.
    let scan_ops = row0.len().saturating_mul(comp_gens.len()).saturating_mul(2);
    clock.record(
        clock::CounterFamily::Detection,
        u64::try_from(scan_ops).unwrap_or(u64::MAX),
    );
    if !verify_orbit_symmetric_action(comp_gens, row0) {
        return None;
    }

    let mut matrix = Vec::with_capacity(orbits.len());
    matrix.push(row0.clone());
    for row in orbits.iter().skip(1) {
        // The aligning bijection is unique for `k >= 3`; for `k = 2` both orders are valid.
        let aligned = row
            .iter()
            .find_map(|&image| equivariant_row(comp_gens, row0, image, clock))?;
        matrix.push(aligned);
    }

    Some(matrix)
}

/// Extends `row0[0] -> image` to the bijection commuting with every generator, listed in `row0`
/// order, or returns `None` when no such bijection exists.
fn equivariant_row(
    comp_gens: &[verify::Permutation],
    row0: &[u32],
    image: u32,
    clock: &mut clock::DetClock,
) -> Option<Vec<u32>> {
    let anchor = *row0.first()?;
    let mut map: BTreeMap<u32, u32> = BTreeMap::from([(anchor, image)]);
    let mut queue = vec![(anchor, image)];
    let mut head = 0_usize;
    while let Some(&(x0, xr)) = queue.get(head) {
        head = head.saturating_add(1);
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(comp_gens.len()).unwrap_or(u64::MAX),
        );
        for perm in comp_gens {
            let (nx0, nxr) = (perm.image_of(x0), perm.image_of(xr));
            match map.entry(nx0) {
                Entry::Occupied(known) if *known.get() != nxr => return None,
                Entry::Occupied(_) => {}
                Entry::Vacant(slot) => {
                    slot.insert(nxr);
                    queue.push((nx0, nxr));
                }
            }
        }
    }

    let aligned: Vec<u32> = row0
        .iter()
        .map(|x0| map.get(x0).copied())
        .collect::<Option<_>>()?;
    let distinct: BTreeSet<u32> = aligned.iter().copied().collect();

    (distinct.len() == row0.len()).then_some(aligned)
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
        let ra = util::uf_find(&mut parent, a);
        let rb = util::uf_find(&mut parent, b);
        if ra == rb {
            continue;
        }
        util::uf_union(&mut parent, ra, rb);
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
            if ia != ib && util::uf_find(&mut parent, ia) != util::uf_find(&mut parent, ib) {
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

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem};

    use crate::verify;

    /// Columns `row * k + c` of an `m x k` matrix permuted by `map` on `c` in every row.
    fn column_action(map: &[u32], rows: u32) -> verify::Permutation {
        let k = u32::try_from(map.len()).unwrap();
        let dense: Vec<u32> = (0..rows)
            .flat_map(|r| map.iter().map(move |&c| r * k + c))
            .collect();
        verify::Permutation::from_dense(&dense)
    }

    /// `rows` partitioning rows over `k` binaries each.
    fn partitioning_problem(rows: u32, k: u32) -> problem::Problem {
        let mut b = problem::builder::Builder::new();
        for r in 0..rows {
            let cols: Vec<_> = (0..k).map(|_| (b.add_binary().unwrap(), 1)).collect();
            b.add_linear_domain(
                cols,
                domain::Range::Equal(1),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(r)),
            )
            .unwrap();
        }
        b.build().unwrap()
    }

    fn extract(rows: u32, k: u32, maps: &[&[u32]]) -> Vec<super::OrbitopalSpec> {
        let gens: Vec<_> = maps.iter().map(|m| column_action(m, rows)).collect();
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
        super::extract_orbitopes(&partitioning_problem(rows, k), &gens, &mut clk)
    }

    #[test]
    fn cycle_with_any_swap_generating_the_symmetric_group_is_an_orbitope() {
        for rows in [1_u32, 2, 4] {
            // (cycle, swap) pairs whose swap is adjacent, wrapping, and strictly non-adjacent.
            for maps in [
                [&[1_u32, 2, 0][..], &[1, 0, 2][..]],
                [&[1, 2, 0], &[2, 1, 0]],
                [&[1, 2, 3, 0], &[3, 1, 2, 0]],
                [&[1, 2, 3, 4, 0], &[2, 1, 0, 3, 4]],
                [&[1, 2, 3, 4, 0], &[0, 4, 2, 3, 1]],
            ] {
                let k = u32::try_from(maps.first().unwrap().len()).unwrap();
                let specs = extract(rows, k, &maps);
                assert_eq!(specs.len(), 1, "rows {rows} gens {maps:?}");
                let spec = specs.first().unwrap();
                assert_eq!((spec.rows, spec.cols), (rows as usize, k as usize));
                assert_eq!(spec.partitioning_rows, rows as usize);
                // Every generator moves whole matrix columns.
                for map in maps {
                    let perm = column_action(map, rows);
                    let column = |c: usize| -> Vec<u32> {
                        spec.matrix.iter().map(|r| *r.get(c).unwrap()).collect()
                    };
                    let image = |c: usize| -> Vec<u32> {
                        column(c).into_iter().map(|x| perm.image_of(x)).collect()
                    };
                    for c in 0..spec.cols {
                        assert!((0..spec.cols).any(|d| image(c) == column(d)));
                    }
                }
            }
        }
    }

    #[test]
    fn proper_subgroups_of_the_symmetric_group_are_not_orbitopes() {
        for rows in [1_u32, 2, 4] {
            // C_3, C_4, C_5, and the dihedral group whose non-adjacent swap (0 2) is imprimitive.
            for maps in [
                vec![&[1_u32, 2, 0][..]],
                vec![&[1, 2, 3, 0]],
                vec![&[1, 2, 3, 4, 0]],
                vec![&[1, 2, 3, 0], &[2, 1, 0, 3]],
            ] {
                let k = u32::try_from(maps.first().unwrap().len()).unwrap();
                assert!(extract(rows, k, &maps).is_empty(), "rows {rows} {maps:?}");
            }
        }
    }

    #[test]
    fn rows_acting_inequivalently_are_not_aligned() {
        // Row 0 sees the full S_3; row 1 is moved by the cycle only, so no bijection commutes.
        let cycle = column_action(&[1, 2, 0], 2);
        let swap = verify::Permutation {
            support: vec![(0, 2), (2, 0)],
        };
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
        let prob = partitioning_problem(2, 3);
        assert!(super::extract_orbitopes(&prob, &[cycle, swap], &mut clk).is_empty());
    }
}
