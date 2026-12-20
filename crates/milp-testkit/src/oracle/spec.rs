//! Solver-agnostic specifications for small MILP instances and LP bound checks.

use milp_core::domain;
use milp_core::problem::{self, builder, column, constraint, metadata, objective};

use super::brute_force::{advance_assignment, check_integer_assignment};

/// Column domain specification in [`SmallMilp`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColumnSpec {
    /// Lower integer bound.
    pub lower: i64,
    /// Upper integer bound.
    pub upper: i64,
    /// Variable integrality class.
    pub kind: column::Integrality,
}

/// Linear constraint specification in [`SmallMilp`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RowSpec {
    /// Sparse `(column_index, coefficient)` pairs.
    pub terms: Vec<(usize, i64)>,
    /// Allowed row activity interval.
    pub range: domain::Range,
}

/// Native indicator constraint specification in [`SmallMilp`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IndicatorSpec {
    /// Index of the binary literal column.
    pub literal: usize,
    /// Literal value activating the implication.
    pub active_on: constraint::ActiveOn,
    /// Implication direction (`If`, `OnlyIf`, or `Iff`).
    pub mode: constraint::IndicatorMode,
    /// Sparse `(column_index, coefficient)` payload terms.
    pub terms: Vec<(usize, i64)>,
    /// Allowed payload activity interval.
    pub range: domain::Range,
}

/// Native binary cardinality specification in [`SmallMilp`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CardinalitySpec {
    /// Indices of binary member columns.
    pub vars: Vec<usize>,
    /// Cardinality comparison sense.
    pub sense: constraint::CardinalitySense,
    /// Right-hand-side count.
    pub rhs: u32,
}

/// Lexicographic hold rule inside [`ObjectiveSpec`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HoldSpec {
    /// Preserve the exact optimal level objective.
    Exact,
    /// Allow degradation up to an absolute integer tolerance.
    Absolute(i64),
    /// Allow degradation up to a relative rational tolerance `num / den`.
    Relative(u32, u32),
}

/// Tie-breaking preference direction inside [`TieSpec`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TieDirection {
    /// Prefer smaller values of the column.
    Minimize,
    /// Prefer larger values of the column.
    Maximize,
}

/// Lexicographic objective level specification in [`SmallMilp`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObjectiveSpec {
    /// Optimization direction for this level.
    pub sense: objective::Sense,
    /// Sparse `(column_index, coefficient)` terms.
    pub terms: Vec<(usize, i64)>,
    /// Constant integer offset added to the level objective.
    pub offset: i64,
    /// Hold tolerance inherited by subsequent levels.
    pub hold: HoldSpec,
}

/// Deterministic tie-breaking entry in [`SmallMilp`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TieSpec {
    /// Column index participating in tie-breaking.
    pub var: usize,
    /// Preferred direction when earlier objectives tie.
    pub direction: TieDirection,
}

/// Canonical small MILP description suitable for brute-force enumeration and solver lowering.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SmallMilp {
    /// Human-readable model name.
    pub name: String,
    /// Column specifications in canonical order.
    pub columns: Vec<ColumnSpec>,
    /// Linear row specifications.
    pub rows: Vec<RowSpec>,
    /// Native indicator constraint specifications.
    pub indicators: Vec<IndicatorSpec>,
    /// Native cardinality constraint specifications.
    pub cardinalities: Vec<CardinalitySpec>,
    /// Lexicographic objective levels.
    pub objectives: Vec<ObjectiveSpec>,
    /// Deterministic tie-breaking rules.
    pub ties: Vec<TieSpec>,
}

/// Exact bound specification for independent LP solution, Farkas, and ray checking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LpBoundCheck {
    /// Finite lower and upper bounds `[lower, upper]`.
    Bounded {
        /// Lower bound.
        lower: i64,
        /// Upper bound.
        upper: i64,
    },
    /// Lower-bounded only `[lo, +inf)`.
    AtLeast(i64),
    /// Upper-bounded only `(-inf, hi]`.
    AtMost(i64),
    /// Unbounded free variable `(-inf, +inf)`.
    Free,
}

impl SmallMilp {
    /// Converts this specification directly into a `milp_core::problem::Problem`.
    #[must_use]
    pub fn to_problem(&self) -> Option<problem::Problem> {
        let mut pb = builder::Builder::new();
        let mut cols = Vec::with_capacity(self.columns.len());
        for spec in &self.columns {
            let cid = match spec.kind {
                column::Integrality::Integer => pb.add_integer(spec.lower, spec.upper).ok()?,
                column::Integrality::Continuous => {
                    pb.add_continuous(spec.lower, spec.upper).ok()?
                }
            };
            cols.push(cid);
        }

        for (idx, row) in self.rows.iter().enumerate() {
            let terms: Vec<(column::Id, i64)> = row
                .terms
                .iter()
                .filter_map(|&(c, coeff)| cols.get(c).copied().map(|id| (id, coeff)))
                .collect();
            let origin = constraint::Origin::Model(constraint::Tag::new(u32::try_from(idx).ok()?));
            pb.add_linear_domain(terms, row.range, origin).ok()?;
        }

        for (idx, ind) in self.indicators.iter().enumerate() {
            let lit = cols.get(ind.literal).copied()?;
            let terms: Vec<(column::Id, i64)> = ind
                .terms
                .iter()
                .filter_map(|&(c, coeff)| cols.get(c).copied().map(|id| (id, coeff)))
                .collect();
            let origin = constraint::Origin::Model(constraint::Tag::new(
                10_000_u32.saturating_add(u32::try_from(idx).ok()?),
            ));
            pb.add_indicator_domain(lit, ind.active_on, ind.mode, terms, ind.range, origin)
                .ok()?;
        }

        for (idx, card) in self.cardinalities.iter().enumerate() {
            let members: Vec<column::Id> = card
                .vars
                .iter()
                .filter_map(|&c| cols.get(c).copied())
                .collect();
            let origin = constraint::Origin::Model(constraint::Tag::new(
                20_000_u32.saturating_add(u32::try_from(idx).ok()?),
            ));
            pb.add_cardinality(members, card.sense, card.rhs, origin)
                .ok()?;
        }

        if self.objectives.is_empty() {
            pb.add_level(
                objective::Sense::Minimize,
                Vec::<(column::Id, i64)>::new(),
                0_i64,
                objective::HoldRule::exact(),
            )
            .ok()?;
        } else {
            for obj in &self.objectives {
                let terms: Vec<(column::Id, i64)> = obj
                    .terms
                    .iter()
                    .filter_map(|&(c, coeff)| cols.get(c).copied().map(|id| (id, coeff)))
                    .collect();
                let rule = match obj.hold {
                    HoldSpec::Exact => objective::HoldRule::exact(),
                    HoldSpec::Absolute(v) => {
                        objective::HoldRule::absolute_i128(i128::from(v)).ok()?
                    }
                    HoldSpec::Relative(n, d) => objective::HoldRule::relative(n, d).ok()?,
                };
                pb.add_level(obj.sense, terms, obj.offset, rule).ok()?;
            }
        }

        for (idx, tie) in self.ties.iter().enumerate() {
            let col = cols.get(tie.var).copied()?;
            let coord = metadata::TieCoordinate::new(u32::try_from(idx).ok()?);
            let dir = match tie.direction {
                TieDirection::Minimize => -1_i64,
                TieDirection::Maximize => 1_i64,
            };
            pb.tie(metadata::TieEntry::new(coord, col, dir)).ok()?;
        }

        pb.build().ok()
    }

    /// Returns the total number of integer assignments if it fits in `u64`.
    #[must_use]
    pub fn integer_cardinality(&self) -> Option<u64> {
        let mut total = 1_u64;
        for col in &self.columns {
            if col.kind != column::Integrality::Integer {
                continue;
            }
            if col.lower > col.upper {
                return Some(0);
            }
            let width = i128::from(col.upper) - i128::from(col.lower) + 1;
            let width_u64 = u64::try_from(width).ok()?;
            total = total.checked_mul(width_u64)?;
        }

        Some(total)
    }

    /// Enumerates all feasible integer assignments when every column is integer and the domain
    /// cardinality does not exceed `limit`.
    #[must_use]
    pub fn enumerate_feasible_integer_points(&self, limit: u64) -> Option<Vec<Vec<i64>>> {
        if self
            .columns
            .iter()
            .any(|c| c.kind != column::Integrality::Integer)
        {
            return None;
        }
        let card = self.integer_cardinality()?;
        if card > limit {
            return None;
        }
        if card == 0 {
            return Some(Vec::new());
        }

        let int_cols: Vec<usize> = (0..self.columns.len()).collect();
        let mut current: Vec<i64> = self.columns.iter().map(|c| c.lower).collect();
        let mut feasible = Vec::new();
        loop {
            if check_integer_assignment(self, &current) {
                feasible.push(current.clone());
            }
            if !advance_assignment(&mut current, &int_cols, &self.columns) {
                break;
            }
        }

        Some(feasible)
    }
}
