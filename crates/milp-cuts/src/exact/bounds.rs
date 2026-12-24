//! Exact bound-side authority tracking and integer shift complementation.

use milp_core::domain;
use milp_core::problem::{self, column, constraint};
use milp_model::kernel::cut_proof as pf;
use milp_model::lp_bridge::session;

/// Origin authority distinguishing exact model/branch bounds from floating steering bounds.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SideAuthority {
    /// Bound side is an exact mathematical constraint valid in the current scope.
    Exact,
    /// Bound side is an artificial steering guard used only to keep LP bases bounded.
    Steering,
}

/// Finite LP bounds paired with independent lower/upper mathematical exactness flags.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BoundSides {
    /// Underlying finite box bounds.
    pub bounds: domain::Bounds,
    /// Authority of the lower bound side.
    pub lower_auth: SideAuthority,
    /// Authority of the upper bound side.
    pub upper_auth: SideAuthority,
}

impl BoundSides {
    /// Constructs [`BoundSides`] with explicit authorities for lower and upper bounds.
    #[must_use]
    pub const fn new(
        bounds: domain::Bounds,
        lower_auth: SideAuthority,
        upper_auth: SideAuthority,
    ) -> Self {
        Self {
            bounds,
            lower_auth,
            upper_auth,
        }
    }

    /// Constructs exact column [`BoundSides`] directly from a problem column definition.
    #[must_use]
    pub fn from_column(col: &column::Column) -> Self {
        let lo_auth = if col.lower().is_free() {
            SideAuthority::Steering
        } else {
            SideAuthority::Exact
        };
        let hi_auth = if col.upper().is_free() {
            SideAuthority::Steering
        } else {
            SideAuthority::Exact
        };
        let lo = col.lower().finite().unwrap_or(-domain::BOUND_LIMIT);
        let hi = col.upper().finite().unwrap_or(domain::BOUND_LIMIT);
        let bounds = domain::Bounds::new(lo.min(hi), lo.max(hi)).unwrap_or_else(|_| {
            domain::Bounds::new(-domain::BOUND_LIMIT, domain::BOUND_LIMIT)
                .unwrap_or(domain::Bounds::ZERO)
        });

        Self {
            bounds,
            lower_auth: lo_auth,
            upper_auth: hi_auth,
        }
    }

    /// Constructs exact row [`BoundSides`] from a canonical problem linear constraint.
    #[must_use]
    pub fn from_linear_constraint(lin: &constraint::LinearConstraint) -> Self {
        Self::from_range(lin.range())
    }

    /// Constructs exact row [`BoundSides`] from a canonical problem cardinality constraint.
    #[must_use]
    pub fn from_cardinality_constraint(card: &constraint::CardinalityConstraint) -> Self {
        Self::from_range(card.range())
    }

    fn from_range(range: domain::Range) -> Self {
        let (lo_opt, hi_opt) = range.bounds();
        let lo_auth = if lo_opt.is_some() {
            SideAuthority::Exact
        } else {
            SideAuthority::Steering
        };
        let hi_auth = if hi_opt.is_some() {
            SideAuthority::Exact
        } else {
            SideAuthority::Steering
        };
        let lo = lo_opt.unwrap_or(-domain::BOUND_LIMIT);
        let hi = hi_opt.unwrap_or(domain::BOUND_LIMIT);
        let bounds = domain::Bounds::new(lo.min(hi), lo.max(hi)).unwrap_or_else(|_| {
            domain::Bounds::new(-domain::BOUND_LIMIT, domain::BOUND_LIMIT)
                .unwrap_or(domain::Bounds::ZERO)
        });

        Self {
            bounds,
            lower_auth: lo_auth,
            upper_auth: hi_auth,
        }
    }

    /// Returns the finite exact lower bound when `lower_auth == SideAuthority::Exact`.
    #[must_use]
    pub const fn exact_lower(&self) -> Option<i64> {
        match self.lower_auth {
            SideAuthority::Exact => Some(self.bounds.lower()),
            SideAuthority::Steering => None,
        }
    }

    /// Returns the finite exact upper bound when `upper_auth == SideAuthority::Exact`.
    #[must_use]
    pub const fn exact_upper(&self) -> Option<i64> {
        match self.upper_auth {
            SideAuthority::Exact => Some(self.bounds.upper()),
            SideAuthority::Steering => None,
        }
    }
}

/// Reads exact column bound sides directly from canonical `problem` definitions.
#[must_use]
pub fn read_col_bound_sides(problem: &problem::Problem) -> Vec<BoundSides> {
    problem
        .columns()
        .iter()
        .map(|(_, col)| BoundSides::from_column(col))
        .collect()
}

/// Reads exact linear- and cardinality-row bound sides indexed by `constraint::Id::slot()` for all
/// problem constraints (indicator slots receive steering-only unbounded sides).
#[must_use]
pub fn read_row_bound_sides(problem: &problem::Problem) -> Vec<BoundSides> {
    let steer_bounds = domain::Bounds::new(-domain::BOUND_LIMIT, domain::BOUND_LIMIT)
        .unwrap_or(domain::Bounds::ZERO);
    let default_side = BoundSides::new(
        steer_bounds,
        SideAuthority::Steering,
        SideAuthority::Steering,
    );

    problem
        .constraints()
        .iter()
        .map(|(_, con)| match con.kind() {
            constraint::ConstraintKind::Linear(lin) => BoundSides::from_linear_constraint(lin),
            constraint::ConstraintKind::Cardinality(card) => {
                BoundSides::from_cardinality_constraint(card)
            }
            _ => default_side,
        })
        .collect()
}

fn tighten_bound_sides(base: BoundSides, live: domain::Bounds) -> BoundSides {
    let pick = |auth, tightened| {
        if auth == SideAuthority::Exact || tightened {
            SideAuthority::Exact
        } else {
            SideAuthority::Steering
        }
    };
    BoundSides::new(
        live,
        pick(base.lower_auth, live.lower() > -domain::BOUND_LIMIT),
        pick(base.upper_auth, live.upper() < domain::BOUND_LIMIT),
    )
}

/// Reads column bound sides from a live [`session::LpSession`], preserving original free-side
/// [`SideAuthority::Steering`] markers while incorporating exact local branching tightenings.
#[must_use]
pub fn read_session_col_bound_sides(
    problem: &problem::Problem,
    lp_session: &session::LpSession,
) -> Vec<BoundSides> {
    problem
        .columns()
        .iter()
        .map(|(col_id, col)| {
            let base = BoundSides::from_column(col);
            match lp_session.column_bounds(col_id) {
                Some(live) => tighten_bound_sides(base, live),
                None => base,
            }
        })
        .collect()
}

/// Reads live [`session::LpSession`] linear-row bounds alongside global [`problem::Problem`]
/// constraint authorities. Sessions never tighten cardinality rows, so those keep their own range.
#[must_use]
pub fn read_session_row_bound_sides(
    problem: &problem::Problem,
    lp_session: &session::LpSession,
) -> Vec<BoundSides> {
    let mut sides = read_row_bound_sides(problem);
    let mut linear_idx = 0_usize;
    for (cid, con) in problem.constraints().iter() {
        if let constraint::ConstraintKind::Linear(_) = con.kind() {
            if let Some(live) = lp_session.linear_row_bounds(linear_idx)
                && let Some(dst) = sides.get_mut(cid.slot())
            {
                *dst = tighten_bound_sides(*dst, live);
            }
            linear_idx = linear_idx.saturating_add(1);
        }
    }
    sides
}

/// Bound complementation direction rewriting `x` as `lo + s` (`Lower`) or `hi - s` (`Upper`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Shift {
    /// Non-negative slack above lower bound: `s = x - lo >= 0`.
    Lower(i64),
    /// Non-negative slack below upper bound: `s = hi - x >= 0`.
    Upper(i64),
}

impl Shift {
    /// Chooses whichever finite bound sits closer to LP point `val` (breaking ties by `Lower`).
    #[must_use]
    pub fn nearer(lower: i64, upper: i64, val: f64) -> Self {
        let d_lo = (val - (lower as f64)).abs();
        let d_hi = ((upper as f64) - val).abs();
        if d_hi + 1e-9 < d_lo {
            Self::Upper(upper)
        } else {
            Self::Lower(lower)
        }
    }

    /// Rewrites `coeff * x` into `(slack_coeff, constant_offset)` with `coeff * x = slack_coeff * s + constant_offset`.
    #[must_use]
    pub fn apply(self, coeff: i128) -> Option<(i128, i128)> {
        match self {
            Self::Lower(lo) => Some((coeff, coeff.checked_mul(i128::from(lo))?)),
            Self::Upper(hi) => Some((coeff.checked_neg()?, coeff.checked_mul(i128::from(hi))?)),
        }
    }

    /// Reverses shift on rounded coefficient `rounded * s` back to `(x_coeff, constant_offset)`.
    #[must_use]
    pub fn restore(self, rounded: i128) -> Option<(i128, i128)> {
        match self {
            Self::Lower(lo) => {
                let c = rounded.checked_mul(i128::from(lo))?.checked_neg()?;
                Some((rounded, c))
            }
            Self::Upper(hi) => {
                let c = rounded.checked_mul(i128::from(hi))?;
                Some((rounded.checked_neg()?, c))
            }
        }
    }

    /// Records the exact [`pf::ColumnPremise`] witness justifying `s >= 0`.
    #[must_use]
    pub const fn premise(self, column: column::Id) -> pf::ColumnPremise {
        match self {
            Self::Lower(lo) => pf::ColumnPremise::new(column, domain::Side::Lower, lo),
            Self::Upper(hi) => pf::ColumnPremise::new(column, domain::Side::Upper, hi),
        }
    }
}
