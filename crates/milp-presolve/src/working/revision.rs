//! Change tracking over the parts of [`super::Working`] that presolve rules read.
//!
//! Every tracked table counts its mutable borrows, so no write can reach one without moving its
//! revision, whichever method or field access made it. A borrow that writes nothing still counts:
//! that can only rerun a rule, never skip one.

use std::ops::{Deref, DerefMut};

/// Set of [`super::Working`] channels, declaring what a completed rule must be rerun for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InputMask(u8);

impl InputMask {
    /// Linear row sides, liveness, guards, and appended rows.
    pub const ROWS: Self = Self(1);
    /// Column integrality, elimination flags, guards, and level membership.
    pub const COLS: Self = Self(1 << 1);
    /// Column bounds and open sides.
    pub const BOUNDS: Self = Self(1 << 2);
    /// The live coefficient matrix: every change to [`Self::ROWS`] except side-only edits.
    pub const COEFFS: Self = Self(1 << 3);
    /// Native indicators.
    pub const INDICATORS: Self = Self(1 << 4);
    /// Native cardinalities.
    pub const CARDINALITIES: Self = Self(1 << 5);
    /// Rows weakened by or backing clique-justified side removals.
    pub const CLIQUES: Self = Self(1 << 6);
    /// Objective coefficients and constants.
    pub const OBJECTIVE: Self = Self(1 << 7);
    /// Every channel.
    pub const ALL: Self = Self(u8::MAX);
    /// The formulation itself: every channel but [`Self::CLIQUES`], which only clique passes read.
    pub const MODEL: Self = Self(u8::MAX ^ Self::CLIQUES.0);

    /// Channels in either set.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    const fn contains_bit(self, bit: usize) -> bool {
        (self.0 >> bit) & 1 == 1
    }
}

/// Revision of every [`InputMask`] channel at one moment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RevisionStamp {
    /// One count per channel, in [`InputMask`] bit order.
    counts: [u64; 8],
}

impl RevisionStamp {
    /// Whether any channel in `mask` moved between `prev` and `self`.
    #[must_use]
    pub fn changed_since(&self, prev: &Self, mask: InputMask) -> bool {
        self.counts
            .iter()
            .zip(&prev.counts)
            .enumerate()
            .any(|(bit, (now, then))| mask.contains_bit(bit) && now != then)
    }
}

/// Table whose revision moves on every mutable borrow.
///
/// Only the workspace builder can construct one, so no caller can swap in a table with a lower
/// revision.
#[derive(Clone, Debug)]
pub struct Tracked<T> {
    value: T,
    revision: u64,
}

impl<T> Tracked<T> {
    pub(super) const fn new(value: T) -> Self {
        Self { value, revision: 0 }
    }
}

impl<T> Deref for Tracked<T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.value
    }
}

impl<T> DerefMut for Tracked<T> {
    fn deref_mut(&mut self) -> &mut T {
        self.revision = self.revision.wrapping_add(1);
        &mut self.value
    }
}

impl<'a, T> IntoIterator for &'a Tracked<T>
where
    &'a T: IntoIterator,
{
    type Item = <&'a T as IntoIterator>::Item;
    type IntoIter = <&'a T as IntoIterator>::IntoIter;

    fn into_iter(self) -> Self::IntoIter {
        self.value.into_iter()
    }
}

impl<'a, T> IntoIterator for &'a mut Tracked<T>
where
    &'a mut T: IntoIterator,
{
    type Item = <&'a mut T as IntoIterator>::Item;
    type IntoIter = <&'a mut T as IntoIterator>::IntoIter;

    fn into_iter(self) -> Self::IntoIter {
        (&mut **self).into_iter()
    }
}

/// Mutable sides of one linear row, leaving its coefficients out of reach.
pub struct RowSides<'a> {
    /// Optional lower limit.
    pub lower: &'a mut Option<i128>,
    /// Optional upper limit.
    pub upper: &'a mut Option<i128>,
}

impl super::FormulationStore {
    /// Borrows the sides of row `r_idx`, moving [`InputMask::ROWS`] but not [`InputMask::COEFFS`].
    pub(crate) fn row_sides_mut(&mut self, r_idx: usize) -> Option<RowSides<'_>> {
        let row = self.rows.value.get_mut(r_idx)?;
        self.sides_revision = self.sides_revision.wrapping_add(1);
        Some(RowSides {
            lower: &mut row.lower,
            upper: &mut row.upper,
        })
    }
}

impl super::Working {
    /// Current revision of every channel.
    #[must_use]
    pub fn input_revisions(&self) -> RevisionStamp {
        let (cols, form) = (&self.cols, &self.form);
        // Each part only grows, so a sum stays equal only while all its parts do.
        let sum = |parts: &[u64]| parts.iter().fold(0_u64, |acc, &p| acc.wrapping_add(p));
        RevisionStamp {
            counts: [
                sum(&[form.rows.revision, form.sides_revision]),
                sum(&[
                    cols.kinds.revision,
                    cols.eliminated.revision,
                    cols.col_guards.revision,
                    cols.level_cols.revision,
                ]),
                sum(&[cols.boxes.revision, cols.opens.revision]),
                form.rows.revision,
                form.indicators.revision,
                form.cardinalities.revision,
                sum(&[
                    self.cliques.weakened_rows.revision,
                    self.cliques.backing_rows.revision,
                ]),
                form.objectives.revision,
            ],
        }
    }
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem};

    use crate::working;

    const CHANNELS: [working::InputMask; 8] = [
        working::InputMask::ROWS,
        working::InputMask::COLS,
        working::InputMask::BOUNDS,
        working::InputMask::COEFFS,
        working::InputMask::INDICATORS,
        working::InputMask::CARDINALITIES,
        working::InputMask::CLIQUES,
        working::InputMask::OBJECTIVE,
    ];

    fn workspace() -> working::Working {
        let origin = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));
        let mut b = problem::builder::Builder::new();
        let x = b.add_binary().unwrap();
        let y = b.add_binary().unwrap();
        let z = b.add_integer(0, 9).unwrap();
        b.add_linear_domain(
            vec![(x, 2), (y, 3), (z, 1)],
            domain::Range::AtMost(9),
            origin(0),
        )
        .unwrap();
        b.add_indicator_domain(
            x,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::If,
            vec![(z, 1)],
            domain::Range::AtMost(4),
            origin(1),
        )
        .unwrap();
        b.add_cardinality(
            vec![x, y],
            problem::constraint::CardinalitySense::AtMost,
            1,
            origin(2),
        )
        .unwrap();
        b.objective(vec![(x, 1), (z, -1)]).unwrap();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        working::Working::from_problem(&b.build().unwrap(), None, &mut clk).unwrap()
    }

    /// Every write path, by method or straight through a field, moves exactly its channels.
    #[test]
    fn every_write_path_moves_exactly_its_channels() {
        type Write = fn(&mut working::Working);
        type M = working::InputMask;
        let matrix = M::ROWS.union(M::COEFFS);
        let writes: [(&str, Write, M); 19] = [
            ("boxes_mut", |ws| _ = ws.boxes_mut().first_mut(), M::BOUNDS),
            ("opens", |ws| _ = ws.cols.opens.get_mut(0), M::BOUNDS),
            (
                "fix_column",
                |ws| _ = ws.fix_column(2, 3, crate::record::Fixing::Activity, None),
                M::BOUNDS,
            ),
            (
                "eliminated_mut",
                |ws| _ = ws.eliminated_mut().first_mut(),
                M::COLS,
            ),
            (
                "eliminated",
                |ws| _ = ws.cols.eliminated.get_mut(0),
                M::COLS,
            ),
            ("kinds", |ws| _ = ws.cols.kinds.get_mut(0), M::COLS),
            (
                "col_guards",
                |ws| _ = ws.cols.col_guards.get_mut(0),
                M::COLS,
            ),
            (
                "level_cols",
                |ws| _ = ws.cols.level_cols.get_mut(0),
                M::COLS,
            ),
            ("rows", |ws| _ = ws.form.rows.get_mut(0), matrix),
            ("row_sides_mut", |ws| _ = ws.form.row_sides_mut(0), M::ROWS),
            ("retire_row", |ws| assert!(ws.retire_row(0)), matrix),
            (
                "replace_row_terms",
                |ws| ws.replace_row_terms(0, vec![(0, 1)]),
                matrix,
            ),
            (
                "remove_column_from_rows",
                |ws| ws.remove_column_from_rows(1),
                matrix,
            ),
            (
                "indicators",
                |ws| ws.form.indicators.iter_mut().for_each(|i| i.upper = None),
                M::INDICATORS,
            ),
            (
                "retire_indicator",
                |ws| assert!(ws.retire_indicator(0)),
                M::INDICATORS,
            ),
            (
                "retire_cardinality",
                |ws| assert!(ws.retire_cardinality(0)),
                M::CARDINALITIES,
            ),
            (
                "weakened_rows",
                |ws| _ = ws.cliques.weakened_rows.insert(0),
                M::CLIQUES,
            ),
            (
                "backing_rows",
                |ws| ws.cliques.backing_rows.extend([0]),
                M::CLIQUES,
            ),
            (
                "objectives",
                |ws| {
                    for obj in &mut ws.form.objectives {
                        obj.constant = 1;
                    }
                },
                M::OBJECTIVE,
            ),
        ];
        for (name, write, moved) in writes {
            let mut ws = workspace();
            let before = ws.input_revisions();
            write(&mut ws);
            let after = ws.input_revisions();
            for channel in CHANNELS {
                assert_eq!(
                    after.changed_since(&before, channel),
                    channel.union(moved) == moved,
                    "{name}: {channel:?}"
                );
            }
        }
    }

    /// Reads and writes that change nothing leave every channel where it was.
    #[test]
    fn reads_and_refused_writes_move_no_channel() {
        let mut ws = workspace();
        assert!(ws.retire_row(0));
        assert!(ws.retire_indicator(0));
        assert!(ws.retire_cardinality(0));
        let before = ws.input_revisions();

        assert!(!ws.retire_row(0));
        assert!(!ws.retire_indicator(0));
        assert!(!ws.retire_cardinality(0));
        let unchanged = ws.tighten_bound(
            2,
            domain::Side::Upper,
            9,
            crate::record::Fixing::Activity,
            None,
        );
        assert_eq!(unchanged, working::BoundUpdate::Unchanged);
        assert!(ws.form.row_sides_mut(99).is_none());
        let live = ws.form.rows.iter().filter(|r| r.live).count()
            + (&ws.form.indicators).into_iter().count();
        assert_eq!(live, 1);

        assert!(
            !ws.input_revisions()
                .changed_since(&before, working::InputMask::ALL)
        );
    }

    #[test]
    fn a_stamp_ignores_channels_outside_the_mask() {
        let mut ws = workspace();
        let before = ws.input_revisions();
        ws.cliques.weakened_rows.insert(0);
        let after = ws.input_revisions();
        assert!(after.changed_since(&before, working::InputMask::ALL));
        assert!(!after.changed_since(&before, working::InputMask::MODEL));
    }
}
