//! Mutable working constraint rows, side openness state, and exact variable locks.
//!
//! # References
//!
//! - A. L. Brearley, G. Mitra, H. P. Williams (1975). Analysis of mathematical programming
//!   problems prior to applying the simplex algorithm. Mathematical Programming 8(1):54-83.
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, Dieter Weninger (2020).
//!   Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

use milp_core::domain;
use milp_core::model::{column, row};

/// Live/removed status of a row inside working presolve state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Liveness {
    Live,
    Removed,
}

/// Rewrite guard for a working matrix row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Guard {
    Open,
    Protected,
}

/// Up/down constraint lock counters on a column.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Locks {
    down: u32,
    up: u32,
}

impl Locks {
    pub(crate) const fn down(self) -> u32 {
        self.down
    }

    pub(crate) const fn up(self) -> u32 {
        self.up
    }

    pub(crate) fn add_term(&mut self, coeff: i64, lower_bound: SideBound, upper_bound: SideBound) {
        let has_lower = lower_bound == SideBound::Present;
        let has_upper = upper_bound == SideBound::Present;
        if coeff > 0 {
            if has_lower {
                self.down = self.down.saturating_add(1);
            }
            if has_upper {
                self.up = self.up.saturating_add(1);
            }
        } else if coeff < 0 {
            if has_upper {
                self.down = self.down.saturating_add(1);
            }
            if has_lower {
                self.up = self.up.saturating_add(1);
            }
        }
    }
}

/// Presence of a finite lower or upper constraint side when tallying column locks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SideBound {
    Absent,
    Present,
}

impl SideBound {
    pub(crate) const fn from_present(is_present: bool) -> Self {
        if is_present {
            Self::Present
        } else {
            Self::Absent
        }
    }
}

/// Bound openness of a single variable side inside presolve working state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum SideFreedom {
    #[default]
    Bounded,
    Free,
}

impl SideFreedom {
    pub(crate) const fn from_open(is_open: bool) -> Self {
        if is_open { Self::Free } else { Self::Bounded }
    }

    pub(crate) const fn is_free(self) -> bool {
        matches!(self, Self::Free)
    }
}

/// Tracks whether a column's original domain endpoints are free (`+/- infinity`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Open {
    lower: SideFreedom,
    upper: SideFreedom,
}

impl Open {
    pub(crate) const fn new(lower: SideFreedom, upper: SideFreedom) -> Self {
        Self { lower, upper }
    }

    pub(crate) fn from_column(col: &column::Column) -> Self {
        Self {
            lower: SideFreedom::from_open(col.lower().is_free()),
            upper: SideFreedom::from_open(col.upper().is_free()),
        }
    }

    pub(crate) const fn is_lower_open(self) -> bool {
        self.lower.is_free()
    }

    pub(crate) const fn is_upper_open(self) -> bool {
        self.upper.is_free()
    }

    pub(crate) const fn both_bounded(self) -> bool {
        !self.lower.is_free() && !self.upper.is_free()
    }

    pub(crate) fn close(&mut self, side: domain::Side) {
        match side {
            domain::Side::Lower => self.lower = SideFreedom::Bounded,
            domain::Side::Upper => self.upper = SideFreedom::Bounded,
        }
    }
}

/// Exact row activity range `[least, most]` alongside open-endpoint counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Span {
    least: i128,
    most: i128,
    open_least: u32,
    open_most: u32,
}

impl Span {
    pub(crate) fn over(
        terms: &[(u32, i64)],
        boxes: &[domain::Bounds],
        opens: &[Open],
    ) -> Option<Self> {
        let mut least = 0_i128;
        let mut most = 0_i128;
        let mut open_least = 0_u32;
        let mut open_most = 0_u32;
        for &(slot, coeff) in terms {
            let idx = usize::try_from(slot).ok()?;
            let bounds = *boxes.get(idx)?;
            let open = *opens.get(idx)?;
            let a = i128::from(coeff);
            let lo = i128::from(bounds.lower());
            let hi = i128::from(bounds.upper());
            if coeff > 0 {
                if open.is_lower_open() {
                    open_least = open_least.saturating_add(1);
                } else {
                    least = least.checked_add(a.checked_mul(lo)?)?;
                }
                if open.is_upper_open() {
                    open_most = open_most.saturating_add(1);
                } else {
                    most = most.checked_add(a.checked_mul(hi)?)?;
                }
            } else if coeff < 0 {
                if open.is_upper_open() {
                    open_least = open_least.saturating_add(1);
                } else {
                    least = least.checked_add(a.checked_mul(hi)?)?;
                }
                if open.is_lower_open() {
                    open_most = open_most.saturating_add(1);
                } else {
                    most = most.checked_add(a.checked_mul(lo)?)?;
                }
            }
        }

        Some(Self {
            least,
            most,
            open_least,
            open_most,
        })
    }

    pub(crate) const fn least(self) -> i128 {
        self.least
    }

    pub(crate) const fn most(self) -> i128 {
        self.most
    }

    pub(crate) const fn open(self) -> (u32, u32) {
        (self.open_least, self.open_most)
    }

    /// Incrementally updates `[least, most, open_least, open_most]` in O(1) when one term's column
    /// domain changes from `(old_bounds, old_open)` to `(new_bounds, new_open)`.
    ///
    /// Returns `None` if an intermediate `i128` addition/subtraction overflows.
    pub(crate) fn update_term(
        &mut self,
        coeff: i64,
        old_bounds: domain::Bounds,
        old_open: Open,
        new_bounds: domain::Bounds,
        new_open: Open,
    ) -> Option<()> {
        if coeff == 0 {
            return Some(());
        }
        let (old_least, old_most) = Self::reach(coeff, old_bounds, old_open);
        let (new_least, new_most) = Self::reach(coeff, new_bounds, new_open);
        match (old_least, new_least) {
            (Some(o), Some(n)) => {
                if o != n {
                    let delta = n.checked_sub(o);
                    self.least = match delta {
                        Some(d) => self.least.checked_add(d)?,
                        None => self.least.checked_sub(o)?.checked_add(n)?,
                    };
                }
            }
            (None, Some(n)) => {
                self.open_least = self.open_least.checked_sub(1)?;
                self.least = self.least.checked_add(n)?;
            }
            (Some(o), None) => {
                self.open_least = self.open_least.saturating_add(1);
                self.least = self.least.checked_sub(o)?;
            }
            (None, None) => {}
        }
        match (old_most, new_most) {
            (Some(o), Some(n)) => {
                if o != n {
                    let delta = n.checked_sub(o);
                    self.most = match delta {
                        Some(d) => self.most.checked_add(d)?,
                        None => self.most.checked_sub(o)?.checked_add(n)?,
                    };
                }
            }
            (None, Some(n)) => {
                self.open_most = self.open_most.checked_sub(1)?;
                self.most = self.most.checked_add(n)?;
            }
            (Some(o), None) => {
                self.open_most = self.open_most.saturating_add(1);
                self.most = self.most.checked_sub(o)?;
            }
            (None, None) => {}
        }

        Some(())
    }

    /// Returns `(min_contribution, max_contribution)` of one term, with `None` on open ends.
    pub(crate) fn reach(
        coeff: i64,
        bounds: domain::Bounds,
        open: Open,
    ) -> (Option<i128>, Option<i128>) {
        if coeff == 0 {
            return (Some(0), Some(0));
        }
        let a = i128::from(coeff);
        let lo = i128::from(bounds.lower());
        let hi = i128::from(bounds.upper());
        if coeff > 0 {
            let least = (!open.is_lower_open()).then(|| a.checked_mul(lo)).flatten();
            let most = (!open.is_upper_open()).then(|| a.checked_mul(hi)).flatten();

            (least, most)
        } else {
            let least = (!open.is_upper_open()).then(|| a.checked_mul(hi)).flatten();
            let most = (!open.is_lower_open()).then(|| a.checked_mul(lo)).flatten();

            (least, most)
        }
    }
}

/// Borrowed column slice bundle passed to exact row math helpers.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ColumnView<'a> {
    pub(crate) boxes: &'a [domain::Bounds],
    pub(crate) opens: &'a [Open],
    pub(crate) kinds: &'a [column::Integrality],
}

impl<'a> ColumnView<'a> {
    pub(crate) const fn new(
        boxes: &'a [domain::Bounds],
        opens: &'a [Open],
        kinds: &'a [column::Integrality],
    ) -> Self {
        Self {
            boxes,
            opens,
            kinds,
        }
    }
}

/// Mutable working representation of a linear constraint row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Row {
    terms: Vec<(u32, i64)>,
    lower: Option<i128>,
    upper: Option<i128>,
    origin: row::Origin,
    liveness: Liveness,
    guard: Guard,
}

impl Row {
    pub(crate) fn from_model(listed: &row::Row, guard: Guard) -> Self {
        let mut terms: Vec<(u32, i64)> = listed
            .terms()
            .iter()
            .map(|&(col, coeff)| (col.get(), coeff))
            .collect();
        terms.sort_unstable_by_key(|&(col, _)| col);
        let (lo, hi) = listed.domain_range().bounds();

        Self {
            terms,
            lower: lo.map(i128::from),
            upper: hi.map(i128::from),
            origin: listed.origin(),
            liveness: Liveness::Live,
            guard,
        }
    }

    pub(crate) fn terms(&self) -> &[(u32, i64)] {
        &self.terms
    }

    pub(crate) const fn lower(&self) -> Option<i128> {
        self.lower
    }

    pub(crate) const fn upper(&self) -> Option<i128> {
        self.upper
    }

    pub(crate) const fn origin(&self) -> row::Origin {
        self.origin
    }

    pub(crate) const fn liveness(&self) -> Liveness {
        self.liveness
    }

    pub(crate) const fn guard(&self) -> Guard {
        self.guard
    }

    pub(crate) fn entries(&self) -> u64 {
        u64::try_from(self.terms.len()).unwrap_or(u64::MAX)
    }

    pub(crate) fn remove(&mut self) {
        self.liveness = Liveness::Removed;
        self.terms.clear();
    }

    pub(crate) fn rewrite_sides(
        &mut self,
        terms: Vec<(u32, i64)>,
        lower: Option<i128>,
        upper: Option<i128>,
    ) {
        self.terms = terms;
        self.lower = lower;
        self.upper = upper;
    }

    pub(crate) fn remove_term_col(&mut self, col_slot: u32) -> bool {
        let before = self.terms.len();
        self.terms.retain(|&(slot, _)| slot != col_slot);

        self.terms.len() != before
    }

    pub(crate) fn set_coeff_at(&mut self, pos: usize, coeff: i64) -> bool {
        if let Some(entry) = self.terms.get_mut(pos) {
            entry.1 = coeff;
            return true;
        }

        false
    }

    pub(crate) fn set_sides(&mut self, lower: Option<i128>, upper: Option<i128>) {
        self.lower = lower;
        self.upper = upper;
    }
}
