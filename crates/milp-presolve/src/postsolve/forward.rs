//! Validated original-to-reduced renaming of columns and constraints.

use milp_core::space::coord;
use milp_core::{index, invariant};

/// Original-to-reduced column and constraint renaming of one presolve pass or a chain of them.
///
/// Every reduced column has exactly one original. A reduced constraint has at most one: rows that
/// presolve synthesized have none.
///
/// The map renames identifiers, not contents. A surviving constraint may have been rescaled,
/// tightened, or substituted into, and a surviving column that represents a merged run holds the
/// sum of that run (see [`super::Postsolve::unmerged_original_column`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ForwardMap {
    cols: index::Vec<coord::OrigCol, Option<coord::PresolvedCol>>,
    rows: index::Vec<coord::OrigRow, Option<coord::PresolvedRow>>,
    reduced_cols: usize,
    reduced_rows: usize,
}

impl ForwardMap {
    /// Creates the map that sends each of `cols` columns and `rows` constraints to itself.
    pub fn identity(cols: usize, rows: usize) -> Result<Self, invariant::Error> {
        Ok(Self {
            cols: same_slots(cols)?,
            rows: same_slots(rows)?,
            reduced_cols: cols,
            reduced_rows: rows,
        })
    }

    /// Chains this map with `next`, whose original problem must be this map's reduced problem.
    pub fn compose(&self, next: &Self) -> Result<Self, invariant::Error> {
        if next.orig_cols() != self.reduced_cols || next.orig_rows() != self.reduced_rows {
            return Err(invariant::Error::new(&"postsolve::forward::compose_shape"));
        }
        Ok(Self {
            cols: chain(&self.cols, &next.cols)?,
            rows: chain(&self.rows, &next.rows)?,
            reduced_cols: next.reduced_cols,
            reduced_rows: next.reduced_rows,
        })
    }

    /// Returns the reduced column of `orig`, or `None` if presolve eliminated or merged it away.
    ///
    /// Fails when `orig` is not a column of the original problem.
    pub fn col(
        &self,
        orig: coord::OrigCol,
    ) -> Result<Option<coord::PresolvedCol>, invariant::Error> {
        image(&self.cols, orig)
    }

    /// Returns the reduced constraint of `orig`, or `None` if presolve removed or joined it.
    ///
    /// Fails when `orig` is not a constraint of the original problem.
    pub fn row(
        &self,
        orig: coord::OrigRow,
    ) -> Result<Option<coord::PresolvedRow>, invariant::Error> {
        image(&self.rows, orig)
    }

    /// Number of original columns.
    #[must_use]
    pub fn orig_cols(&self) -> usize {
        self.cols.len()
    }

    /// Number of original constraints.
    #[must_use]
    pub fn orig_rows(&self) -> usize {
        self.rows.len()
    }

    /// Number of reduced columns.
    #[must_use]
    pub const fn reduced_cols(&self) -> usize {
        self.reduced_cols
    }

    /// Number of reduced constraints, including synthesized ones.
    #[must_use]
    pub const fn reduced_rows(&self) -> usize {
        self.reduced_rows
    }

    /// Returns `true` when every column and constraint keeps its identifier and none were added.
    ///
    /// Bounds, coefficients, and sides may still differ.
    #[must_use]
    pub fn is_identity(&self) -> bool {
        self.reduced_cols == self.cols.len()
            && self.reduced_rows == self.rows.len()
            && keeps_slots(&self.cols)
            && keeps_slots(&self.rows)
    }

    /// Moves one value per original column onto the reduced ones, `fresh` where none arrives.
    pub(super) fn carry_cols<T: Copy>(
        &self,
        original: &[T],
        fresh: T,
    ) -> Result<Vec<T>, invariant::Error> {
        carry(&self.cols, self.reduced_cols, original, fresh)
    }

    /// Moves one value per original constraint onto the reduced ones, `fresh` where none arrives.
    pub(super) fn carry_rows<T: Copy>(
        &self,
        original: &[T],
        fresh: T,
    ) -> Result<Vec<T>, invariant::Error> {
        carry(&self.rows, self.reduced_rows, original, fresh)
    }
}

impl super::Postsolve {
    /// Builds the validated original-to-reduced map of this presolve pass.
    ///
    /// Fails when the fates contradict each other or the reduced problem, or when the reduced
    /// problem was never declared through [`Self::with_reduced`].
    pub fn forward(&self) -> Result<ForwardMap, invariant::Error> {
        let shape = self
            .reduced
            .ok_or_else(|| invariant::Error::new(&"postsolve::forward::undeclared_reduced"))?;
        let Some(map) = &self.map else {
            return ForwardMap::identity(shape.cols, shape.rows);
        };
        if map.col_fates.len() != map.orig_cols
            || map.reduced_cols != shape.cols
            || map.reduced_to_orig.len() != shape.cols
        {
            return Err(invariant::Error::new(&"postsolve::forward::column_count"));
        }

        let cols: index::Vec<coord::OrigCol, _> = map
            .col_fates
            .iter()
            .map(|fate| match *fate {
                super::Fate::Kept(red) => Some(red),
                super::Fate::Fixed { .. }
                | super::Fate::Merged { .. }
                | super::Fate::MergedEliminated { .. }
                | super::Fate::Substituted(_) => None,
            })
            .collect();
        let rows: index::Vec<coord::OrigRow, _> = map
            .row_fates
            .iter()
            .map(|fate| match *fate {
                super::RowFate::Kept { constraint, .. } => Some(constraint),
                super::RowFate::Removed | super::RowFate::Joined { .. } => None,
            })
            .collect();

        // Injective with a left inverse on every reduced column, hence a bijection.
        let col_hit = hit_slots(&cols, shape.cols)?;
        for (red, &orig) in map.reduced_to_orig.iter().enumerate() {
            let red = u32::try_from(red)
                .map_err(|_| invariant::Error::new(&"postsolve::forward::column_width"))?;
            if image(&cols, orig)? != Some(coord::PresolvedCol::new(red)) {
                return Err(invariant::Error::new(&"postsolve::forward::column_inverse"));
            }
        }
        let row_hit = hit_slots(&rows, shape.rows)?;

        let merged_into = map.col_fates.iter().filter_map(|fate| match *fate {
            super::Fate::Merged { into, .. } => Some(into),
            _ => None,
        });
        let joined_into = map.row_fates.iter().filter_map(|fate| match *fate {
            super::RowFate::Joined { into } => Some(into),
            _ => None,
        });
        if !all_hit(merged_into, &col_hit) || !all_hit(joined_into, &row_hit) {
            return Err(invariant::Error::new(
                &"postsolve::forward::absorbing_survivor",
            ));
        }

        Ok(ForwardMap {
            cols,
            rows,
            reduced_cols: shape.cols,
            reduced_rows: shape.rows,
        })
    }
}

fn same_slots<From, To: index::Key>(
    len: usize,
) -> Result<index::Vec<From, Option<To>>, invariant::Error> {
    let len = u32::try_from(len)
        .map_err(|_| invariant::Error::new(&"postsolve::forward::identity_width"))?;
    Ok((0..len).map(|slot| Some(To::from_slot(slot))).collect())
}

fn keeps_slots<From: index::Key, To: index::Key>(images: &index::Vec<From, Option<To>>) -> bool {
    images
        .iter()
        .all(|(orig, image)| image.is_some_and(|red| red.slot() == orig.slot()))
}

fn image<From: index::Key, To: Copy>(
    images: &index::Vec<From, Option<To>>,
    orig: From,
) -> Result<Option<To>, invariant::Error> {
    images
        .get(orig)
        .copied()
        .ok_or_else(|| invariant::Error::new(&"postsolve::forward::original_out_of_range"))
}

/// Follows `first` into `next`, whose original space is the reduced space of `first`.
fn chain<From: index::Key, To: index::Key>(
    first: &index::Vec<From, Option<To>>,
    next: &index::Vec<From, Option<To>>,
) -> Result<index::Vec<From, Option<To>>, invariant::Error> {
    let mut out = index::Vec::with_capacity(first.len());
    for (_, mid) in first.iter() {
        let onward = match *mid {
            Some(mid) => *next.values().get(mid.slot()).ok_or_else(|| {
                invariant::Error::new(&"postsolve::forward::original_out_of_range")
            })?,
            None => None,
        };
        out.push(onward);
    }
    Ok(out)
}

fn carry<From: index::Key, To: index::Key, T: Copy>(
    images: &index::Vec<From, Option<To>>,
    reduced: usize,
    original: &[T],
    fresh: T,
) -> Result<Vec<T>, invariant::Error> {
    if original.len() != images.len() {
        return Err(invariant::Error::new(&"postsolve::forward::carry_shape"));
    }
    let mut out = vec![fresh; reduced];
    for (image, &value) in images.values().iter().zip(original) {
        if let Some(red) = image {
            *out.get_mut(red.slot()).ok_or_else(|| {
                invariant::Error::new(&"postsolve::forward::reduced_out_of_range")
            })? = value;
        }
    }
    Ok(out)
}

/// Flags the reduced slots that `images` reaches, failing on an out-of-range or repeated one.
fn hit_slots<From: index::Key, To: index::Key>(
    images: &index::Vec<From, Option<To>>,
    reduced: usize,
) -> Result<Vec<bool>, invariant::Error> {
    let mut hit = vec![false; reduced];
    for red in images.values().iter().flatten() {
        let flag = hit
            .get_mut(red.slot())
            .ok_or_else(|| invariant::Error::new(&"postsolve::forward::reduced_out_of_range"))?;
        if std::mem::replace(flag, true) {
            return Err(invariant::Error::new(
                &"postsolve::forward::reduced_repeated",
            ));
        }
    }
    Ok(hit)
}

fn all_hit<To: index::Key>(mut into: impl Iterator<Item = To>, hit: &[bool]) -> bool {
    into.all(|red| hit.get(red.slot()).is_some_and(|&seen| seen))
}

#[cfg(test)]
mod tests {
    use milp_core::space::coord;
    use milp_core::{invariant, problem};

    use crate::{postsolve, record};

    fn orig(slot: u32) -> coord::OrigCol {
        coord::OrigCol::new(slot)
    }

    fn col(slot: u32) -> coord::PresolvedCol {
        coord::PresolvedCol::new(slot)
    }

    fn orig_row(slot: u32) -> coord::OrigRow {
        coord::OrigRow::new(slot)
    }

    fn row(slot: u32) -> coord::PresolvedRow {
        coord::PresolvedRow::new(slot)
    }

    fn kept_row(slot: u32) -> postsolve::RowFate {
        postsolve::RowFate::Kept {
            constraint: row(slot),
            constant: 0,
        }
    }

    const FIXED: postsolve::Fate = postsolve::Fate::Fixed {
        value: 0,
        fixing: record::Fixing::Activity,
    };

    /// Five columns onto two and four rows onto three, of which reduced row 1 is synthesized.
    fn sample() -> postsolve::PostsolveMap {
        postsolve::PostsolveMap {
            orig_cols: 5,
            reduced_cols: 2,
            col_fates: vec![
                FIXED,
                postsolve::Fate::Kept(col(0)),
                postsolve::Fate::Merged {
                    into: col(1),
                    upper: 1,
                },
                postsolve::Fate::Kept(col(1)),
                postsolve::Fate::Substituted(0),
            ],
            row_fates: vec![
                kept_row(2),
                postsolve::RowFate::Removed,
                kept_row(0),
                postsolve::RowFate::Joined { into: row(0) },
            ],
            reduced_to_orig: vec![orig(1), orig(3)],
            substitutions: Vec::new(),
            transforms: Vec::new(),
            obj_offsets: Vec::new(),
            runs: Vec::new(),
        }
    }

    fn problem_with(cols: usize, rows: usize) -> problem::Problem {
        let mut b = problem::builder::Builder::new();
        let ids: Vec<_> = (0..cols).map(|_| b.add_binary().expect("binary")).collect();
        for tag in 0..rows {
            b.add_linear_domain(
                ids.iter().map(|&id| (id, 1)).collect::<Vec<_>>(),
                milp_core::domain::Range::AtMost(1),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(
                    u32::try_from(tag).expect("tag"),
                )),
            )
            .expect("row");
        }
        b.build().expect("problem")
    }

    fn forward_of(
        map: postsolve::PostsolveMap,
        cols: usize,
        rows: usize,
    ) -> Result<postsolve::ForwardMap, invariant::Error> {
        postsolve::Postsolve::from_map(map, Vec::new())
            .with_reduced(&problem_with(cols, rows))
            .forward()
    }

    #[test]
    fn forward_reads_every_fate() {
        let fwd = forward_of(sample(), 2, 3).expect("forward");
        assert_eq!((fwd.orig_cols(), fwd.orig_rows()), (5, 4));
        assert_eq!((fwd.reduced_cols(), fwd.reduced_rows()), (2, 3));
        let cols: Vec<_> = (0..5).map(|c| fwd.col(orig(c)).expect("col")).collect();
        assert_eq!(cols, [None, Some(col(0)), None, Some(col(1)), None]);
        let rows: Vec<_> = (0..4).map(|r| fwd.row(orig_row(r)).expect("row")).collect();
        assert_eq!(rows, [Some(row(2)), None, Some(row(0)), None]);
        assert!(!fwd.is_identity());
    }

    #[test]
    fn identity_needs_a_declared_shape() {
        let bare = postsolve::Postsolve::identity();
        assert_eq!(
            bare.forward().expect_err("undeclared").at(),
            "postsolve::forward::undeclared_reduced"
        );
        let fwd = bare
            .with_reduced(&problem_with(3, 2))
            .forward()
            .expect("identity");
        assert_eq!(fwd, postsolve::ForwardMap::identity(3, 2).expect("3x2"));
        assert!(fwd.is_identity());
        assert!(
            postsolve::ForwardMap::identity(0, 0)
                .expect("empty")
                .is_identity()
        );
    }

    #[test]
    fn an_added_row_is_not_an_identity() {
        let mut map = sample();
        map.orig_cols = 1;
        map.reduced_cols = 1;
        map.col_fates = vec![postsolve::Fate::Kept(col(0))];
        map.reduced_to_orig = vec![orig(0)];
        map.row_fates = vec![kept_row(0)];
        assert!(
            forward_of(map.clone(), 1, 1)
                .expect("same rows")
                .is_identity()
        );
        assert!(!forward_of(map, 1, 2).expect("extra row").is_identity());
    }

    #[test]
    fn malformed_maps_fail_at_a_named_site() {
        type Break = fn(&mut postsolve::PostsolveMap);
        let cases: [(&str, Break); 14] = [
            ("column_count", |m| m.orig_cols = 6),
            ("column_count", |m| m.reduced_cols = 3),
            ("column_count", |m| {
                m.reduced_to_orig.pop();
            }),
            ("reduced_out_of_range", |m| {
                *m.col_fates.get_mut(0).expect("slot") = postsolve::Fate::Kept(col(2));
            }),
            ("reduced_out_of_range", |m| {
                *m.col_fates.get_mut(0).expect("slot") = postsolve::Fate::Kept(col(u32::MAX));
            }),
            ("reduced_repeated", |m| {
                *m.col_fates.get_mut(0).expect("slot") = postsolve::Fate::Kept(col(1));
            }),
            ("column_inverse", |m| {
                *m.col_fates.get_mut(3).expect("slot") = FIXED
            }),
            ("column_inverse", |m| m.reduced_to_orig.swap(0, 1)),
            ("original_out_of_range", |m| {
                *m.reduced_to_orig.get_mut(1).expect("slot") = orig(5)
            }),
            ("reduced_out_of_range", |m| {
                *m.row_fates.get_mut(1).expect("slot") = kept_row(3)
            }),
            ("reduced_repeated", |m| {
                *m.row_fates.get_mut(1).expect("slot") = kept_row(0)
            }),
            ("absorbing_survivor", |m| {
                *m.col_fates.get_mut(2).expect("slot") = postsolve::Fate::Merged {
                    into: col(2),
                    upper: 1,
                };
            }),
            ("absorbing_survivor", |m| {
                *m.row_fates.get_mut(3).expect("slot") =
                    postsolve::RowFate::Joined { into: row(3) };
            }),
            // Reduced row 1 exists but was synthesized, so no original row can have joined it.
            ("absorbing_survivor", |m| {
                *m.row_fates.get_mut(3).expect("slot") =
                    postsolve::RowFate::Joined { into: row(1) };
            }),
        ];
        for (idx, (site, damage)) in cases.into_iter().enumerate() {
            let mut map = sample();
            damage(&mut map);
            let err = forward_of(map, 2, 3).expect_err(site);
            assert_eq!(
                err.at(),
                format!("postsolve::forward::{site}"),
                "case {idx}"
            );
        }
        let err = forward_of(sample(), 3, 3).expect_err("wrong reduced problem");
        assert_eq!(err.at(), "postsolve::forward::column_count");
    }

    #[test]
    fn lookups_outside_the_original_problem_fail() {
        let fwd = forward_of(sample(), 2, 3).expect("forward");
        for slot in [5, u32::MAX] {
            let err = fwd.col(orig(slot)).expect_err("column");
            assert_eq!(err.at(), "postsolve::forward::original_out_of_range");
            let err = fwd.row(orig_row(slot)).expect_err("row");
            assert_eq!(err.at(), "postsolve::forward::original_out_of_range");
        }
    }

    #[test]
    fn compose_chains_and_rejects_a_shape_mismatch() {
        let first = forward_of(sample(), 2, 3).expect("first");
        // Drops reduced column 0 and reduced row 0, and renumbers the rest.
        let second = postsolve::PostsolveMap {
            orig_cols: 2,
            reduced_cols: 1,
            col_fates: vec![FIXED, postsolve::Fate::Kept(col(0))],
            row_fates: vec![postsolve::RowFate::Removed, kept_row(1), kept_row(0)],
            reduced_to_orig: vec![orig(1)],
            ..sample()
        };
        let second = forward_of(second, 1, 2).expect("second");
        let both = first.compose(&second).expect("compose");
        assert_eq!((both.orig_cols(), both.orig_rows()), (5, 4));
        assert_eq!((both.reduced_cols(), both.reduced_rows()), (1, 2));
        let cols: Vec<_> = (0..5).map(|c| both.col(orig(c)).expect("col")).collect();
        assert_eq!(cols, [None, None, None, Some(col(0)), None]);
        let rows: Vec<_> = (0..4)
            .map(|r| both.row(orig_row(r)).expect("row"))
            .collect();
        assert_eq!(rows, [Some(row(0)), None, None, None]);

        for (cols, rows) in [(3, 3), (2, 2)] {
            let next = postsolve::ForwardMap::identity(cols, rows).expect("identity");
            let err = first.compose(&next).expect_err("shape");
            assert_eq!(err.at(), "postsolve::forward::compose_shape");
        }
    }
}
