//! Dense kernels shared by the panels of the factor and the substitutions through it.
//!
//! Every update is a pass of [`WIDTH`] source columns over one contiguous target, so a row of the
//! target is loaded and stored once per pass.

use super::kernel;
use crate::session;

const SITE: &&str = &"barrier::dense";

/// Source columns taken in one pass.
pub(super) const WIDTH: usize = 8;

/// A source column with its weight.
pub(super) type Weighted<'a> = (&'a [f64], f64);

// Rows a pass could have covered in the time it takes to begin.
const START: u64 = 40;

/// Steps of subtracting `columns` source columns from `targets` targets that cover `rows` rows in
/// all. Work is counted by pass, not by column in it.
pub(super) fn steps(columns: usize, targets: u64, rows: u64) -> u64 {
    let pass = rows.saturating_add(START.saturating_mul(targets));

    kernel::ops(columns.div_ceil(WIDTH)).saturating_mul(pass)
}

/// Charged operations of a factorization that makes `operations` multiply-adds, at the least.
pub(super) fn least_price(operations: u64) -> u64 {
    kernel::Step::Factor.price(operations / kernel::ops(WIDTH))
}

/// Steps of eliminating `width` columns that share `below` further rows, and of subtracting their
/// products from every column those rows name.
pub(super) fn elimination_steps(width: usize, below: usize) -> u64 {
    own_steps(width, below).saturating_add(update_steps(width, below, below))
}

/// Steps of eliminating `width` columns that share `below` further rows among themselves.
pub(super) fn own_steps(width: usize, below: usize) -> u64 {
    let (columns, rows) = (kernel::ops(width), kernel::ops(below));

    (0..width).fold(0_u64, |total, at| {
        let height = columns.saturating_add(rows).saturating_sub(kernel::ops(at));

        total
            .saturating_add(steps(at, 1, height))
            .saturating_add(height)
    })
}

/// Steps of subtracting the products of `columns` columns over `reach` shared rows from the
/// columns that the first `inside` of those rows name.
pub(super) fn update_steps(columns: usize, reach: usize, inside: usize) -> u64 {
    let (rows, targets) = (kernel::ops(reach), kernel::ops(inside));
    let above = targets.saturating_mul(targets.saturating_sub(1)) / 2;
    let covered = rows.saturating_mul(targets).saturating_sub(above);

    steps(columns, targets, covered)
}

/// Subtracts from `into` the weighted sum of `sources`, each read from its own entry `from` on.
///
/// The weight of a source is multiplied by that very entry when `leading` is set, which makes the
/// result one column of `L D Lᵀ`.
pub(super) fn subtract(
    into: &mut [f64],
    sources: &[Weighted<'_>],
    from: usize,
    leading: bool,
) -> Result<(), session::InvariantError> {
    let length = into.len();
    for group in sources.chunks(WIDTH) {
        if group.len() > WIDTH / 2 {
            let (left, right, weights) = split_eight(group, from, leading, length)?;
            pass_eight(into, left, right, weights)?;
        } else {
            let (cols, weights) = split_four(group, from, leading, length)?;
            pass_four(into, cols, weights)?;
        }
    }
    Ok(())
}

/// Subtracts the weighted `sources` (each of length `target.len()`) from the first `inside`
/// target columns in column-major `entries` with column stride `height`.
///
/// Precondition: `target` is strictly increasing (as produced by `Block::aim`); this order
/// is assumed rather than checked. On the contiguous-target path, `sources` lengths are
/// validated once per panel outside the target-column loop; on the scattered path, lengths
/// are validated per column by [`subtract`] via `tails`. Preserves the exact per-entry
/// IEEE 754 order of [`subtract`].
pub(super) fn subtract_block(
    entries: &mut [f64],
    height: usize,
    target: &[u32],
    inside: usize,
    sources: &[Weighted<'_>],
    product: &mut Vec<f64>,
) -> Result<(), session::InvariantError> {
    let refused = session::InvariantError { at: SITE };
    if inside == 0 {
        return Ok(());
    }
    let reach = target.len();
    if inside > reach {
        return Err(refused);
    }
    let first_all = *target.first().ok_or(refused)? as usize;
    let last_all = *target.last().ok_or(refused)? as usize;
    let all_contiguous = last_all
        .checked_sub(first_all)
        .and_then(|diff| diff.checked_add(1))
        == Some(reach);
    if all_contiguous {
        for &(values, _) in sources {
            if values.len() != reach {
                return Err(refused);
            }
        }
        let col_base = first_all.checked_mul(height).ok_or(refused)?;
        let cols_end = inside
            .checked_mul(height)
            .and_then(|span| col_base.checked_add(span))
            .ok_or(refused)?;
        let last_row = first_all.checked_add(reach).ok_or(refused)?;
        if last_row > height {
            return Err(refused);
        }
        let panel_entries = entries.get_mut(col_base..cols_end).ok_or(refused)?;
        let (full_groups, tail_group) = sources.as_chunks::<WIDTH>();
        let mut tiles = panel_entries.chunks_exact_mut(TILE * height);
        let mut at_base = 0;
        for tile in tiles.by_ref() {
            subtract_tile_four(
                tile,
                height,
                first_all,
                last_row,
                at_base,
                full_groups,
                tail_group,
            )?;
            at_base += TILE;
        }
        for (offset, column) in tiles.into_remainder().chunks_exact_mut(height).enumerate() {
            let at = at_base + offset;
            let row = first_all + at;
            let Some(into) = column.get_mut(row..last_row) else {
                return Err(refused);
            };
            for group in full_groups {
                let &[
                    (a, wa),
                    (b, wb),
                    (c, wc),
                    (d, wd),
                    (e, we),
                    (f, wf),
                    (g, wg),
                    (h, wh),
                ] = group;
                let (Some(a), Some(b), Some(c), Some(d)) =
                    (a.get(at..), b.get(at..), c.get(at..), d.get(at..))
                else {
                    return Err(refused);
                };
                let (Some(e), Some(f), Some(g), Some(h)) =
                    (e.get(at..), f.get(at..), g.get(at..), h.get(at..))
                else {
                    return Err(refused);
                };
                let (Some(&a0), Some(&b0), Some(&c0), Some(&d0)) =
                    (a.first(), b.first(), c.first(), d.first())
                else {
                    return Err(refused);
                };
                let (Some(&e0), Some(&f0), Some(&g0), Some(&h0)) =
                    (e.first(), f.first(), g.first(), h.first())
                else {
                    return Err(refused);
                };
                pass_eight(
                    into,
                    (a, b, c, d),
                    (e, f, g, h),
                    [
                        wa * a0,
                        wb * b0,
                        wc * c0,
                        wd * d0,
                        we * e0,
                        wf * f0,
                        wg * g0,
                        wh * h0,
                    ],
                )?;
            }
            if !tail_group.is_empty() {
                if tail_group.len() > WIDTH / 2 {
                    let (left, right, weights) = slice_eight_at(tail_group, at)?;
                    pass_eight(into, left, right, weights)?;
                } else {
                    let (cols, weights) = slice_four_at(tail_group, at)?;
                    pass_four(into, cols, weights)?;
                }
            }
        }
        return Ok(());
    }
    for at in 0..inside {
        let rest = target.get(at..).ok_or(refused)?;
        let first = *rest.first().ok_or(refused)? as usize;
        let last = *rest.last().ok_or(refused)? as usize;
        let col_start = first.checked_mul(height).ok_or(refused)?;
        let col_end = col_start.checked_add(height).ok_or(refused)?;
        let column = entries.get_mut(col_start..col_end).ok_or(refused)?;
        if last.checked_sub(first).and_then(|diff| diff.checked_add(1)) == Some(rest.len()) {
            let run = column.get_mut(first..=last).ok_or(refused)?;
            subtract(run, sources, at, true)?;
        } else {
            product.clear();
            product.resize(rest.len(), 0.0);
            subtract(product, sources, at, true)?;
            for (&row, value) in rest.iter().zip(product.iter()) {
                *column.get_mut(row as usize).ok_or(refused)? += value;
            }
        }
    }
    Ok(())
}

#[inline]
fn tails_leading<'a, const COUNT: usize>(
    group: &[Weighted<'a>],
    from: usize,
) -> Result<[Weighted<'a>; COUNT], session::InvariantError> {
    let refused = session::InvariantError { at: SITE };
    let first = group.first().ok_or(refused)?.0.get(from..).ok_or(refused)?;
    let mut taken = [(first, 0.0); COUNT];
    for (slot, &(values, weight)) in taken.iter_mut().zip(group) {
        let tail = values.get(from..).ok_or(refused)?;
        let own = *tail.first().ok_or(refused)?;
        *slot = (tail, weight * own);
    }
    Ok(taken)
}

#[inline]
fn slice_eight_at<'a>(
    group: &[Weighted<'a>],
    from: usize,
) -> Result<(Quad<'a>, Quad<'a>, [f64; WIDTH]), session::InvariantError> {
    let taken: [Weighted<'a>; WIDTH] = tails_leading(group, from)?;
    let [(a, by_a), (b, by_b), (c, by_c), (d, by_d), rest @ ..] = taken;
    let [(e, by_e), (f, by_f), (g, by_g), (h, by_h)] = rest;
    Ok((
        (a, b, c, d),
        (e, f, g, h),
        [by_a, by_b, by_c, by_d, by_e, by_f, by_g, by_h],
    ))
}

#[inline]
fn slice_four_at<'a>(
    group: &[Weighted<'a>],
    from: usize,
) -> Result<(Quad<'a>, [f64; WIDTH / 2]), session::InvariantError> {
    let taken: [Weighted<'a>; WIDTH / 2] = tails_leading(group, from)?;
    let [(a, by_a), (b, by_b), (c, by_c), (d, by_d)] = taken;
    Ok(((a, b, c, d), [by_a, by_b, by_c, by_d]))
}

type Quad<'a> = (&'a [f64], &'a [f64], &'a [f64], &'a [f64]);

#[inline]
fn split_eight<'a>(
    group: &[Weighted<'a>],
    from: usize,
    leading: bool,
    length: usize,
) -> Result<(Quad<'a>, Quad<'a>, [f64; WIDTH]), session::InvariantError> {
    let taken: [Weighted<'a>; WIDTH] = tails(group, from, leading, length)?;
    let [(a, by_a), (b, by_b), (c, by_c), (d, by_d), rest @ ..] = taken;
    let [(e, by_e), (f, by_f), (g, by_g), (h, by_h)] = rest;
    Ok((
        (a, b, c, d),
        (e, f, g, h),
        [by_a, by_b, by_c, by_d, by_e, by_f, by_g, by_h],
    ))
}

#[inline]
fn split_four<'a>(
    group: &[Weighted<'a>],
    from: usize,
    leading: bool,
    length: usize,
) -> Result<(Quad<'a>, [f64; WIDTH / 2]), session::InvariantError> {
    let taken: [Weighted<'a>; WIDTH / 2] = tails(group, from, leading, length)?;
    let [(a, by_a), (b, by_b), (c, by_c), (d, by_d)] = taken;
    Ok(((a, b, c, d), [by_a, by_b, by_c, by_d]))
}

// The sources of one pass from entry `from` on, each `length` long. Missing columns of a short
// group reuse its first one with weight zero. That is no more than zero unless the first column
// is not finite, and then its own term has spoilt the same entries already.
#[inline]
fn tails<'a, const COUNT: usize>(
    group: &[Weighted<'a>],
    from: usize,
    leading: bool,
    length: usize,
) -> Result<[Weighted<'a>; COUNT], session::InvariantError> {
    let refused = session::InvariantError { at: SITE };
    let mut taken = [(&[][..], 0.0); COUNT];
    let first = group.first().ok_or(refused)?.0.get(from..).ok_or(refused)?;
    if first.len() != length {
        return Err(refused);
    }
    let mut group = group.iter();
    for source in &mut taken {
        *source = match group.next() {
            Some(&(values, weight)) => {
                let values = values.get(from..).ok_or(refused)?;
                if values.len() != length {
                    return Err(refused);
                }
                match values.first() {
                    Some(own) if leading => (values, weight * own),
                    _ => (values, weight),
                }
            }
            None => (first, 0.0),
        };
    }
    Ok(taken)
}

// Keeping `into` as a direct slice parameter and passing sources as `Quad` tuples (rather than
// a by-value array of tuples) is intended to help the optimizer prove non-aliasing and avoid
// unnecessary runtime overlap checks. Callers validate that all source slice lengths equal
// `into.len()`; a mismatch returns an `InvariantError`.
#[inline]
fn pass_eight(
    into: &mut [f64],
    left: Quad<'_>,
    right: Quad<'_>,
    weights: [f64; WIDTH],
) -> Result<(), session::InvariantError> {
    let n = into.len();
    let (a, b, c, d) = left;
    let (e, f, g, h) = right;
    if a.len() != n
        || b.len() != n
        || c.len() != n
        || d.len() != n
        || e.len() != n
        || f.len() != n
        || g.len() != n
        || h.len() != n
    {
        return Err(session::InvariantError { at: SITE });
    }
    let [by_a, by_b, by_c, by_d, by_e, by_f, by_g, by_h] = weights;
    let left = a.iter().zip(b).zip(c.iter().zip(d));
    let right = e.iter().zip(f).zip(g.iter().zip(h));
    for (entry, (((a, b), (c, d)), ((e, f), (g, h)))) in into.iter_mut().zip(left.zip(right)) {
        *entry -= ((by_a * a + by_b * b) + (by_c * c + by_d * d))
            + ((by_e * e + by_f * f) + (by_g * g + by_h * h));
    }
    Ok(())
}

#[inline]
fn pass_four(
    into: &mut [f64],
    sources: Quad<'_>,
    weights: [f64; WIDTH / 2],
) -> Result<(), session::InvariantError> {
    let n = into.len();
    let (a, b, c, d) = sources;
    if a.len() != n || b.len() != n || c.len() != n || d.len() != n {
        return Err(session::InvariantError { at: SITE });
    }
    let [by_a, by_b, by_c, by_d] = weights;
    let sources = a.iter().zip(b).zip(c.iter().zip(d));
    for (entry, ((a, b), (c, d))) in into.iter_mut().zip(sources) {
        *entry -= (by_a * a + by_b * b) + (by_c * c + by_d * d);
    }
    Ok(())
}

/// Target columns register-blocked together on the contiguous fast path.
const TILE: usize = 4;

fn subtract_tile_four(
    tile: &mut [f64],
    height: usize,
    first_all: usize,
    last_row: usize,
    at_base: usize,
    full_groups: &[[Weighted<'_>; WIDTH]],
    tail_group: &[Weighted<'_>],
) -> Result<(), session::InvariantError> {
    let refused = session::InvariantError { at: SITE };
    let (c0, rest) = tile.split_at_mut_checked(height).ok_or(refused)?;
    let (c1, rest) = rest.split_at_mut_checked(height).ok_or(refused)?;
    let (c2, c3) = rest.split_at_mut_checked(height).ok_or(refused)?;
    let r0 = first_all + at_base;
    let cols = [
        c0.get_mut(r0..last_row).ok_or(refused)?,
        c1.get_mut(r0 + 1..last_row).ok_or(refused)?,
        c2.get_mut(r0 + 2..last_row).ok_or(refused)?,
        c3.get_mut(r0 + 3..last_row).ok_or(refused)?,
    ];
    let [c0, c1, c2, c3] = cols;
    for group in full_groups {
        let mut target_iter = [&mut *c0, &mut *c1, &mut *c2, &mut *c3].into_iter();
        for offset in 0..TILE {
            let into = target_iter.next().ok_or(refused)?;
            let (left, right, weights) = slice_eight_at(group, at_base + offset)?;
            pass_eight(into, left, right, weights)?;
        }
    }
    if !tail_group.is_empty() {
        let mut target_iter = [c0, c1, c2, c3].into_iter();
        if tail_group.len() > WIDTH / 2 {
            for offset in 0..TILE {
                let into = target_iter.next().ok_or(refused)?;
                let (left, right, weights) = slice_eight_at(tail_group, at_base + offset)?;
                pass_eight(into, left, right, weights)?;
            }
        } else {
            for offset in 0..TILE {
                let into = target_iter.next().ok_or(refused)?;
                let (src, weights) = slice_four_at(tail_group, at_base + offset)?;
                pass_four(into, src, weights)?;
            }
        }
    }
    Ok(())
}

/// Inner product summed in [`WIDTH`] interleaved lanes.
pub(super) fn dot(left: &[f64], right: &[f64]) -> f64 {
    debug_assert_eq!(left.len(), right.len());
    let (heads, tail) = left.as_chunks::<WIDTH>();
    let (others, rest) = right.as_chunks::<WIDTH>();
    let mut lanes = [0.0; WIDTH];
    for (left, right) in heads.iter().zip(others) {
        for (lane, (a, b)) in lanes.iter_mut().zip(left.iter().zip(right)) {
            *lane += a * b;
        }
    }
    lanes.iter().sum::<f64>() + kernel::dot(tail, rest)
}

#[cfg(test)]
mod tests {
    use crate::barrier::dense;

    fn columns(count: usize, height: usize) -> Vec<Vec<f64>> {
        (0..count)
            .map(|column| {
                (0..height)
                    .map(|row| f64::from(((7 * column + 3 * row) % 11) as u32) - 5.0)
                    .collect()
            })
            .collect()
    }

    // Small integers, so every order of summation gives the same value.
    #[test]
    fn a_pass_matches_one_column_at_a_time_for_every_count_and_length() {
        for count in 1..=2 * dense::WIDTH + 1 {
            for height in [1, 2, 7, 8, 9, 20] {
                let columns = columns(count, height);
                let sources: Vec<dense::Weighted<'_>> = (1_u32..)
                    .zip(&columns)
                    .map(|(by, column)| (column.as_slice(), f64::from(by)))
                    .collect();
                for from in [0, height - 1] {
                    for leading in [false, true] {
                        let mut expected = vec![100.0; height - from];
                        for &(column, by) in &sources {
                            let tail = column.get(from..).unwrap();
                            let scale = by * if leading { *tail.first().unwrap() } else { 1.0 };
                            for (entry, value) in expected.iter_mut().zip(tail) {
                                *entry -= scale * value;
                            }
                        }
                        let mut into = vec![100.0; height - from];
                        dense::subtract(&mut into, &sources, from, leading).unwrap();

                        assert_eq!(into, expected, "{count} columns from {from} of {height}");
                    }
                }
            }
        }
    }

    #[test]
    fn steps_grow_with_every_dimension_and_never_wrap() {
        for (width, below) in [(1, 0), (1, 5), (8, 40), (9, 40), (64, 3_000)] {
            let steps = dense::elimination_steps(width, below);

            assert!(steps < dense::elimination_steps(width + 1, below));
            assert!(steps < dense::elimination_steps(width, below + 1));
            // At best a pass does the work of all its columns at once.
            assert!(steps * dense::WIDTH as u64 >= (width * below * (below + 1) / 2) as u64);
        }
    }

    #[test]
    fn steps_too_many_to_count_saturate() {
        assert_eq!(dense::steps(usize::MAX, u64::MAX, u64::MAX), u64::MAX);
        assert_eq!(dense::elimination_steps(9, usize::MAX), u64::MAX);
    }

    // What fills up a short pass must neither hide such an entry nor spread it to other rows.
    #[test]
    fn an_entry_that_is_not_finite_spoils_its_own_row_and_no_other() {
        for bad in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            for count in 1..=dense::WIDTH {
                for at in 0..count {
                    let mut columns = columns(count, 3);
                    *columns.get_mut(at).unwrap().get_mut(1).unwrap() = bad;
                    let sources: Vec<dense::Weighted<'_>> = columns
                        .iter()
                        .map(|column| (column.as_slice(), 0.5))
                        .collect();
                    let mut into = [1.0; 3];
                    dense::subtract(&mut into, &sources, 0, false).unwrap();

                    assert_eq!(into.map(f64::is_finite), [true, false, true]);
                }
            }
        }
    }

    #[test]
    fn a_source_of_another_length_is_refused() {
        let column = [1.0, 2.0];

        assert!(dense::subtract(&mut [0.0; 3], &[(&column, 1.0)], 0, false).is_err());
        assert!(dense::subtract(&mut [0.0; 3], &[(&column, 1.0)], 3, false).is_err());
    }

    // Independent scalar grouped reference matching the exact IEEE 754 evaluation order:
    // subtracts in place for contiguous runs, and through a zeroed accumulator otherwise.
    fn reference_subtract_block(
        entries: &mut [f64],
        height: usize,
        target: &[u32],
        inside: usize,
        sources: &[dense::Weighted<'_>],
    ) {
        fn grouped_subtract(into: &mut [f64], sources: &[dense::Weighted<'_>], from: usize) {
            for group in sources.chunks(dense::WIDTH) {
                let first_tail = group.first().unwrap().0.get(from..).unwrap();
                let mut padded = [(first_tail, 0.0); dense::WIDTH];
                for (slot, &(vals, weight)) in padded.iter_mut().zip(group) {
                    let tail = vals.get(from..).unwrap();
                    *slot = (tail, weight * *tail.first().unwrap());
                }
                for (idx, dst) in into.iter_mut().enumerate() {
                    let mut term = [0.0; dense::WIDTH];
                    for (out, &(tail, by)) in term.iter_mut().zip(&padded) {
                        *out = by * *tail.get(idx).unwrap();
                    }
                    let [t0, t1, t2, t3, t4, t5, t6, t7] = term;
                    if group.len() > dense::WIDTH / 2 {
                        *dst -= ((t0 + t1) + (t2 + t3)) + ((t4 + t5) + (t6 + t7));
                    } else {
                        *dst -= (t0 + t1) + (t2 + t3);
                    }
                }
            }
        }

        for at in 0..inside {
            let rest = target.get(at..).unwrap();
            let first = *rest.first().unwrap() as usize;
            let last = *rest.last().unwrap() as usize;
            let col = entries
                .get_mut(first * height..(first + 1) * height)
                .unwrap();
            if last - first + 1 == rest.len() {
                let run = col.get_mut(first..=last).unwrap();
                grouped_subtract(run, sources, at);
            } else {
                let mut acc = vec![0.0; rest.len()];
                grouped_subtract(&mut acc, sources, at);
                for (&row, &val) in rest.iter().zip(&acc) {
                    *col.get_mut(row as usize).unwrap() += val;
                }
            }
        }
    }

    fn assert_same_values(got: &[f64], expected: &[f64], context: &str) {
        assert_eq!(got.len(), expected.len(), "{context}");
        for (idx, (&g, &e)) in got.iter().zip(expected).enumerate() {
            if e.is_nan() {
                assert!(g.is_nan(), "{context} idx={idx}: expected NaN, got {g}");
            } else {
                assert_eq!(
                    g.to_bits(),
                    e.to_bits(),
                    "{context} idx={idx}: got {g:?} ({:#x}), expected {e:?} ({:#x})",
                    g.to_bits(),
                    e.to_bits()
                );
            }
        }
    }

    #[test]
    fn subtract_block_matches_reference_contiguous_and_scattered() {
        let height = 16;
        let targets: [Vec<u32>; 3] = [
            vec![2, 3, 4, 5, 6, 7, 8, 9],
            vec![1, 3, 4, 5, 6, 7, 8, 9],
            vec![1, 3, 4, 6, 7, 8, 11, 13],
        ];
        for target in targets {
            let reach = target.len();
            for count in 0..=2 * dense::WIDTH + 1 {
                let cols = columns(count, reach);
                let sources: Vec<dense::Weighted<'_>> = (1_u32..)
                    .zip(&cols)
                    .map(|(by, col)| (col.as_slice(), f64::from(by) / 3.0))
                    .collect();
                for inside in [0, 1, 3, reach] {
                    let mut got = vec![100.0; height * height];
                    let mut expected = got.clone();
                    let mut product = Vec::new();
                    dense::subtract_block(
                        &mut got,
                        height,
                        &target,
                        inside,
                        &sources,
                        &mut product,
                    )
                    .unwrap();
                    reference_subtract_block(&mut expected, height, &target, inside, &sources);
                    let context = format!("target={target:?} count={count} inside={inside}");
                    assert_same_values(&got, &expected, &context);
                }
            }
        }
    }

    #[test]
    fn subtract_block_handles_signed_zero_non_finite_and_invalid_inputs() {
        let height = 16;
        let targets: [Vec<u32>; 2] = [vec![2, 3, 4, 5], vec![1, 3, 4, 5]];
        for target in targets {
            let reach = target.len();
            // Empty sources on -0.0 entries preserve the exact contiguous vs scattered behavior.
            let mut got = vec![-0.0; height * height];
            let mut expected = got.clone();
            let mut product = Vec::new();
            dense::subtract_block(&mut got, height, &target, 2, &[], &mut product).unwrap();
            reference_subtract_block(&mut expected, height, &target, 2, &[]);
            assert_same_values(&got, &expected, &format!("empty -0.0 target={target:?}"));

            // -0.0 and non-finite entries in a source column (both leading row 0 and interior row 2).
            for bad in [-0.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
                for bad_row in [0, 2] {
                    for count in [1, 5, 9] {
                        let mut cols = columns(count, reach);
                        *cols.get_mut(count - 1).unwrap().get_mut(bad_row).unwrap() = bad;
                        let sources: Vec<dense::Weighted<'_>> = (1_u32..)
                            .zip(&cols)
                            .map(|(by, col)| (col.as_slice(), f64::from(by) / 3.0))
                            .collect();
                        let mut got = vec![-0.0; height * height];
                        let mut expected = got.clone();
                        dense::subtract_block(
                            &mut got,
                            height,
                            &target,
                            reach,
                            &sources,
                            &mut product,
                        )
                        .unwrap();
                        reference_subtract_block(&mut expected, height, &target, reach, &sources);
                        let context =
                            format!("target={target:?} bad={bad} bad_row={bad_row} count={count}");
                        assert_same_values(&got, &expected, &context);
                    }
                }
            }
        }

        let mut entries = vec![0.0; height * height];
        let mut product = Vec::new();
        let short = [1.0, 2.0];
        let long = [1.0, 2.0, 3.0, 4.0];
        let right = [1.0, 2.0, 3.0];

        // Short and over-long sources on contiguous targets.
        assert!(
            dense::subtract_block(
                &mut entries,
                height,
                &[0, 1, 2],
                2,
                &[(&short, 1.0)],
                &mut product
            )
            .is_err()
        );
        assert!(
            dense::subtract_block(
                &mut entries,
                height,
                &[0, 1, 2],
                2,
                &[(&long, 1.0)],
                &mut product
            )
            .is_err()
        );
        // Short and over-long sources on scattered targets.
        assert!(
            dense::subtract_block(
                &mut entries,
                height,
                &[0, 2, 4],
                2,
                &[(&short, 1.0)],
                &mut product
            )
            .is_err()
        );
        assert!(
            dense::subtract_block(
                &mut entries,
                height,
                &[0, 2, 4],
                2,
                &[(&long, 1.0)],
                &mut product
            )
            .is_err()
        );
        // `inside > reach`.
        assert!(
            dense::subtract_block(
                &mut entries,
                height,
                &[0, 1],
                3,
                &[(&short, 1.0)],
                &mut product
            )
            .is_err()
        );
        // `last_row > height` (contiguous and scattered).
        assert!(
            dense::subtract_block(
                &mut entries,
                height,
                &[14, 15, 16],
                2,
                &[(&right, 1.0)],
                &mut product
            )
            .is_err()
        );
        assert!(
            dense::subtract_block(
                &mut entries,
                height,
                &[0, 2, 16],
                2,
                &[(&right, 1.0)],
                &mut product
            )
            .is_err()
        );
        // `entries` too short (contiguous and scattered).
        let mut tiny = vec![0.0; 2 * height - 1];
        assert!(
            dense::subtract_block(
                &mut tiny,
                height,
                &[0, 1, 2],
                2,
                &[(&right, 1.0)],
                &mut product
            )
            .is_err()
        );
        assert!(
            dense::subtract_block(
                &mut tiny,
                height,
                &[0, 2, 4],
                2,
                &[(&right, 1.0)],
                &mut product
            )
            .is_err()
        );
    }

    #[test]
    fn the_inner_product_counts_every_entry_once() {
        for length in 0..=3 * dense::WIDTH {
            let left: Vec<f64> = (0..length).map(|at| at as f64).collect();
            let right = vec![2.0; length];

            assert_eq!(
                dense::dot(&left, &right),
                (length * length.saturating_sub(1)) as f64
            );
        }
    }
}
