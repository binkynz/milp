//! Incremental [`Builder`] and lowering pipeline into immutable [`super::Model`] instances.

use std::collections::BTreeSet;
use std::fmt;
use std::sync::Arc;

use milp_core::invariant;
use milp_core::model::{builder as inner_builder, column, level, row as core_row, tie};
use milp_core::space::lazy as core_lazy;
use milp_exact::integer;
use milp_simplex::row;

use super::{
    ActiveOn, Bounds, BuildError, Constraint, HoldRule, LevelId, LinearLe, Model, Range, Sense,
    TieDirection, Var, VarKind,
};
use crate::engine::lazy as lazy_adapter;
use crate::{exact, lazy, solve};

struct PendingVar {
    bounds: Bounds,
    kind: VarKind,
    name: Option<String>,
}

#[derive(Clone, Copy)]
struct NativeIndicator {
    literal: column::Id,
    forced: column::Id,
}

struct PendingRow {
    terms: Vec<(column::Id, i64)>,
    range: row::Range,
    indicator: Option<NativeIndicator>,
}

struct PendingLevel {
    sense: Sense,
    terms: Vec<(column::Id, i64)>,
    offset: i64,
    hold: HoldRule,
}

struct PendingLazy {
    family: Arc<dyn lazy::LazyFamily>,
}

/// Incremental builder for an exact [`Model`].
#[derive(Default)]
pub struct Builder {
    vars: Vec<PendingVar>,
    used_names: BTreeSet<String>,
    rows: Vec<PendingRow>,
    levels: Vec<PendingLevel>,
    single_objective_set: bool,
    ties: Vec<tie::Entry>,
    next_tie_coord: u32,
    lazy_families: Vec<PendingLazy>,
}

impl fmt::Debug for Builder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Builder")
            .field("vars", &self.vars.len())
            .field("rows", &self.rows.len())
            .field("levels", &self.levels.len())
            .field("ties", &self.ties.len())
            .field("lazy_families", &self.lazy_families.len())
            .finish()
    }
}

impl Builder {
    /// Creates an empty model builder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a variable with validated [`Bounds`] and [`VarKind`].
    pub fn add_var(&mut self, bounds: Bounds, kind: VarKind) -> Result<Var, BuildError> {
        self.push_var(None, bounds, kind)
    }

    /// Adds a uniquely named variable (used in exported proof files).
    ///
    /// Rejects empty names, duplicate names, whitespace, and non-printable ASCII characters with
    /// [`BuildError::InvalidName`].
    pub fn add_named_var(
        &mut self,
        name: impl Into<String>,
        bounds: Bounds,
        kind: VarKind,
    ) -> Result<Var, BuildError> {
        let name = name.into();
        if name.is_empty() {
            return Err(BuildError::InvalidName {
                reason: "name must not be empty",
            });
        }
        if name.chars().any(char::is_whitespace) {
            return Err(BuildError::InvalidName {
                reason: "name must not contain whitespace",
            });
        }
        if name
            .chars()
            .any(|c| c.is_control() || !c.is_ascii_graphic())
        {
            return Err(BuildError::InvalidName {
                reason: "name must contain only printable ASCII characters",
            });
        }
        if !self.used_names.insert(name.clone()) {
            return Err(BuildError::InvalidName {
                reason: "variable name must be unique",
            });
        }

        self.push_var(Some(name), bounds, kind)
    }

    /// Adds a binary variable (`VarKind::Integer` on `[0, 1]`).
    pub fn add_binary(&mut self) -> Result<Var, BuildError> {
        self.add_var(Bounds::binary(), VarKind::Integer)
    }

    /// Adds an integer variable bounded on `[lower, upper]`.
    pub fn add_integer(&mut self, lower: i64, upper: i64) -> Result<Var, BuildError> {
        self.add_var(Bounds::between(lower, upper)?, VarKind::Integer)
    }

    /// Adds a non-negative integer variable on `[0, +infinity)`.
    pub fn add_nonnegative_integer(&mut self) -> Result<Var, BuildError> {
        self.add_var(Bounds::nonnegative(), VarKind::Integer)
    }

    /// Adds an unbounded free integer variable on `(-infinity, +infinity)`.
    pub fn add_free_integer(&mut self) -> Result<Var, BuildError> {
        self.add_var(Bounds::free(), VarKind::Integer)
    }

    /// Adds a continuous variable bounded on `[lower, upper]`.
    pub fn add_continuous(&mut self, lower: i64, upper: i64) -> Result<Var, BuildError> {
        self.add_var(Bounds::between(lower, upper)?, VarKind::Continuous)
    }

    /// Adds a non-negative continuous variable on `[0, +infinity)`.
    pub fn add_nonnegative_continuous(&mut self) -> Result<Var, BuildError> {
        self.add_var(Bounds::nonnegative(), VarKind::Continuous)
    }

    /// Adds an unbounded free continuous variable on `(-infinity, +infinity)`.
    pub fn add_free_continuous(&mut self) -> Result<Var, BuildError> {
        self.add_var(Bounds::free(), VarKind::Continuous)
    }

    /// Adds a ranged linear constraint `range.lower <= sum(a_i * x_i) <= range.upper`.
    pub fn add_row(
        &mut self,
        terms: impl IntoIterator<Item = (Var, i64)>,
        range: Range,
    ) -> Result<Constraint, BuildError> {
        let summed = self.sum_terms(terms)?;
        let engine_range = range.to_engine().ok_or_else(|| {
            BuildError::Invariant(solve::InvariantError::new(invariant::Error::new(
                &"milp::model::row_range",
            )))
        })?;

        self.push_row(summed, engine_range, None)
    }

    /// Adds a linear inequality `sum(a_i * x_i) <= rhs`.
    pub fn add_le(
        &mut self,
        terms: impl IntoIterator<Item = (Var, i64)>,
        rhs: i64,
    ) -> Result<Constraint, BuildError> {
        self.add_row(terms, Range::at_most(rhs))
    }

    /// Adds a linear inequality `sum(a_i * x_i) >= rhs`.
    pub fn add_ge(
        &mut self,
        terms: impl IntoIterator<Item = (Var, i64)>,
        rhs: i64,
    ) -> Result<Constraint, BuildError> {
        self.add_row(terms, Range::at_least(rhs))
    }

    /// Adds a linear equality `sum(a_i * x_i) == rhs`.
    pub fn add_eq(
        &mut self,
        terms: impl IntoIterator<Item = (Var, i64)>,
        rhs: i64,
    ) -> Result<Constraint, BuildError> {
        self.add_row(terms, Range::equal(rhs))
    }

    /// Adds a two-sided ranged linear constraint `lower <= sum(a_i * x_i) <= upper`.
    pub fn add_range(
        &mut self,
        terms: impl IntoIterator<Item = (Var, i64)>,
        lower: i64,
        upper: i64,
    ) -> Result<Constraint, BuildError> {
        self.add_row(terms, Range::between(lower, upper)?)
    }

    /// Adds a linear inequality `sum(a_i * x_i) <= rhs` over exact [`exact::Rational`] values by
    /// losslessly clearing denominators to minimal coprime `i64` integers.
    pub fn add_le_rational(
        &mut self,
        terms: impl IntoIterator<Item = (Var, exact::Rational)>,
        rhs: exact::Rational,
    ) -> Result<Constraint, BuildError> {
        self.add_scaled_rational_row(terms, None, Some(rhs))
    }

    /// Adds a linear inequality `sum(a_i * x_i) >= rhs` over exact [`exact::Rational`] values by
    /// losslessly clearing denominators to minimal coprime `i64` integers.
    pub fn add_ge_rational(
        &mut self,
        terms: impl IntoIterator<Item = (Var, exact::Rational)>,
        rhs: exact::Rational,
    ) -> Result<Constraint, BuildError> {
        self.add_scaled_rational_row(terms, Some(rhs), None)
    }

    /// Adds a linear equality `sum(a_i * x_i) == rhs` over exact [`exact::Rational`] values by
    /// losslessly clearing denominators to minimal coprime `i64` integers.
    pub fn add_eq_rational(
        &mut self,
        terms: impl IntoIterator<Item = (Var, exact::Rational)>,
        rhs: exact::Rational,
    ) -> Result<Constraint, BuildError> {
        self.add_scaled_rational_row(terms, Some(rhs.clone()), Some(rhs))
    }

    /// Adds a ranged constraint `lower <= sum(a_i * x_i) <= upper` over exact [`exact::Rational`]
    /// values by losslessly clearing denominators to minimal coprime `i64` integers.
    pub fn add_range_rational(
        &mut self,
        terms: impl IntoIterator<Item = (Var, exact::Rational)>,
        lower: exact::Rational,
        upper: exact::Rational,
    ) -> Result<Constraint, BuildError> {
        self.add_scaled_rational_row(terms, Some(lower), Some(upper))
    }

    /// Adds a linear inequality `sum(a_i * x_i) <= rhs` over exact [`exact::Decimal`] values by
    /// losslessly clearing denominators to minimal coprime `i64` integers.
    pub fn add_le_decimal(
        &mut self,
        terms: impl IntoIterator<Item = (Var, exact::Decimal)>,
        rhs: exact::Decimal,
    ) -> Result<Constraint, BuildError> {
        self.add_le_rational(
            terms.into_iter().map(|(v, d)| (v, d.to_rational())),
            rhs.to_rational(),
        )
    }

    /// Adds a linear inequality `sum(a_i * x_i) >= rhs` over exact [`exact::Decimal`] values by
    /// losslessly clearing denominators to minimal coprime `i64` integers.
    pub fn add_ge_decimal(
        &mut self,
        terms: impl IntoIterator<Item = (Var, exact::Decimal)>,
        rhs: exact::Decimal,
    ) -> Result<Constraint, BuildError> {
        self.add_ge_rational(
            terms.into_iter().map(|(v, d)| (v, d.to_rational())),
            rhs.to_rational(),
        )
    }

    /// Adds a linear equality `sum(a_i * x_i) == rhs` over exact [`exact::Decimal`] values by
    /// losslessly clearing denominators to minimal coprime `i64` integers.
    pub fn add_eq_decimal(
        &mut self,
        terms: impl IntoIterator<Item = (Var, exact::Decimal)>,
        rhs: exact::Decimal,
    ) -> Result<Constraint, BuildError> {
        let rat = rhs.to_rational();
        self.add_eq_rational(terms.into_iter().map(|(v, d)| (v, d.to_rational())), rat)
    }

    /// Adds a ranged constraint `lower <= sum(a_i * x_i) <= upper` over exact [`exact::Decimal`]
    /// values by losslessly clearing denominators to minimal coprime `i64` integers.
    pub fn add_range_decimal(
        &mut self,
        terms: impl IntoIterator<Item = (Var, exact::Decimal)>,
        lower: exact::Decimal,
        upper: exact::Decimal,
    ) -> Result<Constraint, BuildError> {
        self.add_range_rational(
            terms.into_iter().map(|(v, d)| (v, d.to_rational())),
            lower.to_rational(),
            upper.to_rational(),
        )
    }

    /// Adds a general indicator constraint: when `literal == active_on`, enforce `constraint`.
    ///
    /// Requires `literal` to be a binary integer variable (`[0, 1]`), not appearing in `constraint`,
    /// and every term in `constraint` to have finite bounds in the direction needed to compute an
    /// exact big-M linearization.
    pub fn add_indicator(
        &mut self,
        literal: Var,
        active_on: ActiveOn,
        constraint: LinearLe,
    ) -> Result<Constraint, BuildError> {
        let lit_var = self.var_info(literal)?;
        let is_binary = lit_var.kind == VarKind::Integer
            && lit_var.bounds.lower() == Some(0)
            && lit_var.bounds.upper() == Some(1);
        if !is_binary {
            return Err(BuildError::InvalidIndicator {
                reason: "indicator literal must be an integer variable on [0, 1]",
            });
        }
        if constraint.terms().iter().any(|&(v, _)| v == literal) {
            return Err(BuildError::InvalidIndicator {
                reason: "indicator literal must not appear in the implied constraint",
            });
        }

        let mut max_activity: i128 = 0;
        for &(var, coeff) in constraint.terms() {
            let info = self.var_info(var)?;
            Self::check_coefficient(coeff)?;
            let bound = match coeff > 0 {
                true => info.bounds.upper(),
                false => info.bounds.lower(),
            };
            let Some(bound) = bound else {
                return Err(BuildError::InvalidIndicator {
                    reason: "indicator implied constraint requires finite bounds on active side",
                });
            };
            let term = i128::from(coeff)
                .checked_mul(i128::from(bound))
                .ok_or(BuildError::Overflow)?;
            max_activity = max_activity.checked_add(term).ok_or(BuildError::Overflow)?;
        }

        let rhs = i128::from(constraint.rhs());
        let slack = max_activity.checked_sub(rhs).ok_or(BuildError::Overflow)?;
        if slack <= 0 {
            let terms: Vec<(column::Id, i64)> = constraint
                .terms()
                .iter()
                .map(|&(v, c)| (v.to_column(), c))
                .collect();
            return self.push_row(terms, row::Range::AtMost(constraint.rhs()), None);
        }

        let slack_i64 = i64::try_from(slack).map_err(|_| BuildError::Overflow)?;
        match active_on {
            ActiveOn::One => {
                let upper_i64 = i64::try_from(max_activity).map_err(|_| BuildError::Overflow)?;
                let mut terms: Vec<(Var, i64)> = constraint.terms().to_vec();
                terms.push((literal, slack_i64));
                let summed = self.sum_terms(terms)?;
                // Native indicator records in `milp-core` require both bounds on `forced` to be
                // finite; half-bounded variables still linearize exactly via the big-M row alone.
                let native = match constraint.terms() {
                    [(forced, 1)] if constraint.rhs() == 0 => {
                        let info = self.var_info(*forced)?;
                        info.bounds
                            .lower()
                            .and(info.bounds.upper())
                            .filter(|&u| u > 0 && u == upper_i64)
                            .map(|_| NativeIndicator {
                                literal: literal.to_column(),
                                forced: forced.to_column(),
                            })
                    }
                    _ => None,
                };
                self.push_row(summed, row::Range::AtMost(upper_i64), native)
            }
            ActiveOn::Zero => {
                let neg_slack = slack_i64.checked_neg().ok_or(BuildError::Overflow)?;
                let mut terms: Vec<(Var, i64)> = constraint.terms().to_vec();
                terms.push((literal, neg_slack));
                let summed = self.sum_terms(terms)?;
                self.push_row(summed, row::Range::AtMost(constraint.rhs()), None)
            }
        }
    }

    /// Sets a single objective with zero offset.
    ///
    /// Fails with [`BuildError::ObjectiveAlreadySet`] if called more than once or after
    /// `add_level` / `add_objective`.
    pub fn set_objective(
        &mut self,
        sense: Sense,
        terms: impl IntoIterator<Item = (Var, i64)>,
    ) -> Result<LevelId, BuildError> {
        self.set_objective_with_offset(sense, terms, 0)
    }

    /// Sets a single objective with an exact constant offset.
    ///
    /// Fails with [`BuildError::ObjectiveAlreadySet`] if called more than once or after
    /// `add_level` / `add_objective`.
    pub fn set_objective_with_offset(
        &mut self,
        sense: Sense,
        terms: impl IntoIterator<Item = (Var, i64)>,
        offset: i64,
    ) -> Result<LevelId, BuildError> {
        if self.single_objective_set || !self.levels.is_empty() {
            return Err(BuildError::ObjectiveAlreadySet);
        }
        let id = self.push_level(sense, terms, offset, HoldRule::Exact)?;
        self.single_objective_set = true;

        Ok(id)
    }

    /// Appends a lexicographic objective level with zero offset and exact hold rule
    /// ([`HoldRule::Exact`]).
    ///
    /// Shorthand for `add_level(sense, terms, 0, HoldRule::Exact)`. Fails with
    /// [`BuildError::ObjectiveAlreadySet`] if [`Builder::set_objective`] was already used.
    pub fn add_objective(
        &mut self,
        sense: Sense,
        terms: impl IntoIterator<Item = (Var, i64)>,
    ) -> Result<LevelId, BuildError> {
        self.add_level(sense, terms, 0, HoldRule::Exact)
    }

    /// Appends a lexicographic objective level in priority order.
    ///
    /// Fails with [`BuildError::ObjectiveAlreadySet`] if [`Builder::set_objective`] was already used.
    pub fn add_level(
        &mut self,
        sense: Sense,
        terms: impl IntoIterator<Item = (Var, i64)>,
        offset: i64,
        hold: HoldRule,
    ) -> Result<LevelId, BuildError> {
        if self.single_objective_set {
            return Err(BuildError::ObjectiveAlreadySet);
        }

        self.push_level(sense, terms, offset, hold)
    }

    /// Appends a single-variable deterministic tie-break coordinate.
    ///
    /// Requires `var` to be a bounded integer variable.
    pub fn add_tie_break(&mut self, var: Var, direction: TieDirection) -> Result<(), BuildError> {
        self.add_tie_coordinate([(var, 1)], direction)
    }

    /// Appends a linear deterministic tie-break coordinate over bounded integer variables.
    ///
    /// Fails with [`BuildError::InvalidTieBreak`] if any variable is continuous or has a free bound.
    pub fn add_tie_coordinate(
        &mut self,
        terms: impl IntoIterator<Item = (Var, i64)>,
        direction: TieDirection,
    ) -> Result<(), BuildError> {
        let summed = self.sum_terms(terms)?;
        if summed.is_empty() {
            return Err(BuildError::InvalidTieBreak {
                reason: "tie-break coordinate must contain at least one non-zero term",
            });
        }
        for &(col, _) in &summed {
            let info = self.var_info(Var::from_column(col))?;
            if info.kind != VarKind::Integer {
                return Err(BuildError::InvalidTieBreak {
                    reason: "tie-break coordinates may only reference integer variables",
                });
            }
            if info.bounds.lower().is_none() || info.bounds.upper().is_none() {
                return Err(BuildError::InvalidTieBreak {
                    reason: "tie-break coordinates require finite bounds on every variable",
                });
            }
        }

        let coord = tie::Coordinate::new(self.next_tie_coord);
        self.next_tie_coord =
            self.next_tie_coord
                .checked_add(1)
                .ok_or(BuildError::TooManyItems {
                    kind: "tie coordinates",
                })?;
        for (col, coeff) in summed {
            let scaled = match direction {
                TieDirection::Maximize => coeff,
                TieDirection::Minimize => coeff.checked_neg().ok_or(BuildError::Overflow)?,
            };
            self.ties.push(tie::Entry::new(coord, col, scaled));
        }

        Ok(())
    }

    /// Registers a deterministic lazy constraint family.
    ///
    /// Validated in full at [`Builder::build`]: all `support()` and `owned()` variables must be
    /// known integer variables and `support()` must be disjoint from `owned()`.
    pub fn add_lazy_family<F: lazy::LazyFamily + 'static>(
        &mut self,
        family: F,
    ) -> Result<(), BuildError> {
        self.lazy_families.push(PendingLazy {
            family: Arc::new(family),
        });

        Ok(())
    }

    /// Finalizes and validates the immutable [`Model`].
    pub fn build(self) -> Result<Model, BuildError> {
        if self.levels.is_empty() {
            return Err(BuildError::NoObjective);
        }

        let mut pb = inner_builder::Builder::new();
        let mut names = Vec::with_capacity(self.vars.len());
        for var in &self.vars {
            let lower = match var.bounds.lower() {
                Some(lo) => column::Side::Finite(lo),
                None => column::Side::Free,
            };
            let upper = match var.bounds.upper() {
                Some(hi) => column::Side::Finite(hi),
                None => column::Side::Free,
            };
            let kind = match var.kind {
                VarKind::Integer => column::Integrality::Integer,
                VarKind::Continuous => column::Integrality::Continuous,
            };
            let col = column::Column::sided(lower, upper, kind).map_err(|_| {
                BuildError::Invariant(solve::InvariantError::new(invariant::Error::new(
                    &"milp::model::column_bounds",
                )))
            })?;
            pb.sided(col)
                .map_err(|e| BuildError::Invariant(solve::InvariantError::new(e)))?;
            names.push(var.name.clone());
        }

        let user_row_count = self.rows.len();
        for (idx, row) in self.rows.iter().enumerate() {
            let row_tag = core_row::Tag::new(u32::try_from(idx).unwrap_or(u32::MAX));
            let row_id = pb
                .row(
                    row.terms.clone(),
                    row.range,
                    core_row::Origin::Model(row_tag),
                )
                .map_err(|err| match err {
                    inner_builder::Error::Unreachable => BuildError::UnreachableRow,
                    inner_builder::Error::Invariant(e) => {
                        BuildError::Invariant(solve::InvariantError::new(e))
                    }
                    _ => BuildError::UnreachableRow,
                })?;
            if let Some(native) = row.indicator {
                pb.indicator(native.literal, native.forced, row_id)
                    .map_err(|e| BuildError::Invariant(solve::InvariantError::new(e)))?;
            }
        }

        let mut senses = Vec::with_capacity(self.levels.len());
        let level_count = self.levels.len();
        for (idx, pending) in self.levels.iter().enumerate() {
            let is_last = idx + 1 == level_count;
            let pos = match is_last {
                true => level::Position::Last,
                false => level::Position::Earlier,
            };
            let min_terms: Vec<(column::Id, i64)> = match pending.sense {
                Sense::Minimize => pending.terms.clone(),
                Sense::Maximize => pending
                    .terms
                    .iter()
                    .map(|&(id, c)| Ok((id, c.checked_neg().ok_or(BuildError::Overflow)?)))
                    .collect::<Result<_, BuildError>>()?,
            };
            let min_offset: i128 = match pending.sense {
                Sense::Minimize => i128::from(pending.offset),
                Sense::Maximize => -i128::from(pending.offset),
            };
            let grid = self.derive_grid(&min_terms, min_offset);
            let obj_id = pb
                .objective(min_terms.clone())
                .map_err(|e| BuildError::Invariant(solve::InvariantError::new(e)))?;
            let level_slot = u32::try_from(idx).map_err(|_| BuildError::TooManyItems {
                kind: "objective levels",
            })?;
            let level_row = match (!is_last, min_terms.is_empty()) {
                (true, false) => {
                    self.maybe_add_level_row(&mut pb, level::Id::new(level_slot), &min_terms)?
                }
                _ => None,
            };
            let hold_rule = match pending.hold {
                HoldRule::Exact => level::Rule::Exact,
                HoldRule::AbsoluteTolerance(amount) => level::Rule::Absolute {
                    amount: i128::from(amount),
                },
                HoldRule::RelativeTolerance(ratio) => level::Rule::Tolerance {
                    numerator: ratio.numerator(),
                    denominator: ratio.denominator().get(),
                },
            };
            pb.level(level::Level::new(
                obj_id, min_offset, grid, hold_rule, level_row, pos,
            ))
            .map_err(|e| BuildError::Invariant(solve::InvariantError::new(e)))?;
            senses.push(pending.sense);
        }

        for entry in self.ties {
            pb.tie(entry)
                .map_err(|e| BuildError::Invariant(solve::InvariantError::new(e)))?;
        }

        let mut owned_global: BTreeSet<Var> = BTreeSet::new();
        let mut lazy_specs = Vec::with_capacity(self.lazy_families.len());
        let vars = &self.vars;
        for (idx, pending) in self.lazy_families.into_iter().enumerate() {
            let support = pending.family.support();
            let owned = pending.family.owned();
            let mut support_set = BTreeSet::new();
            for &v in support {
                let info = vars.get(v.index()).ok_or(BuildError::UnknownVar(v))?;
                if info.kind != VarKind::Integer {
                    return Err(BuildError::InvalidLazyFamily {
                        reason: "lazy family support() may only reference integer variables",
                    });
                }
                support_set.insert(v);
            }
            let mut local_owned = BTreeSet::new();
            for &v in owned {
                let info = vars.get(v.index()).ok_or(BuildError::UnknownVar(v))?;
                if info.kind != VarKind::Integer {
                    return Err(BuildError::InvalidLazyFamily {
                        reason: "lazy family owned() may only reference integer variables",
                    });
                }
                if support_set.contains(&v) {
                    return Err(BuildError::InvalidLazyFamily {
                        reason: "lazy family support() and owned() must be disjoint",
                    });
                }
                if !local_owned.insert(v) {
                    return Err(BuildError::InvalidLazyFamily {
                        reason: "lazy family owned() must not contain duplicate variables",
                    });
                }
                if !owned_global.insert(v) {
                    return Err(BuildError::InvalidLazyFamily {
                        reason: "variable is owned by more than one lazy family",
                    });
                }
            }
            let id_u32 = u32::try_from(idx).map_err(|_| BuildError::TooManyItems {
                kind: "lazy families",
            })?;
            lazy_specs.push(lazy_adapter::FamilySpec::new(
                core_lazy::Id::new(id_u32),
                pending.family,
            ));
        }

        let base_problem = Arc::new(pb.build());

        Ok(Model::from_parts(
            base_problem,
            user_row_count,
            senses,
            names,
            lazy_specs,
        ))
    }

    fn add_scaled_rational_row(
        &mut self,
        terms: impl IntoIterator<Item = (Var, exact::Rational)>,
        lower: Option<exact::Rational>,
        upper: Option<exact::Rational>,
    ) -> Result<Constraint, BuildError> {
        let mut checked = Vec::new();
        for (var, coeff) in terms {
            self.var_info(var)?;
            checked.push((var, coeff));
        }
        let scaled = exact::scale_rational_row(checked, lower, upper)?;
        let range = match (scaled.lower, scaled.upper) {
            (Some(lo), Some(hi)) => Range::between(lo, hi)?,
            (Some(lo), None) => Range::at_least(lo),
            (None, Some(hi)) => Range::at_most(hi),
            (None, None) => {
                return Err(BuildError::Invariant(solve::InvariantError::new(
                    invariant::Error::new(&"milp::model::scaled_row_range"),
                )));
            }
        };

        self.add_row(scaled.terms, range)
    }

    fn push_var(
        &mut self,
        name: Option<String>,
        bounds: Bounds,
        kind: VarKind,
    ) -> Result<Var, BuildError> {
        let slot = u32::try_from(self.vars.len())
            .map_err(|_| BuildError::TooManyItems { kind: "variables" })?;
        self.vars.push(PendingVar { bounds, kind, name });

        Ok(Var::from_slot(slot))
    }

    fn push_row(
        &mut self,
        terms: Vec<(column::Id, i64)>,
        range: row::Range,
        indicator: Option<NativeIndicator>,
    ) -> Result<Constraint, BuildError> {
        for &(_, coeff) in &terms {
            Self::check_coefficient(coeff)?;
        }
        let slot = u32::try_from(self.rows.len()).map_err(|_| BuildError::TooManyItems {
            kind: "constraints",
        })?;
        self.rows.push(PendingRow {
            terms,
            range,
            indicator,
        });

        Ok(Constraint::from_slot(slot))
    }

    fn push_level(
        &mut self,
        sense: Sense,
        terms: impl IntoIterator<Item = (Var, i64)>,
        offset: i64,
        hold: HoldRule,
    ) -> Result<LevelId, BuildError> {
        let summed = self.sum_terms(terms)?;
        for &(_, coeff) in &summed {
            Self::check_coefficient(coeff)?;
        }
        let slot = u32::try_from(self.levels.len()).map_err(|_| BuildError::TooManyItems {
            kind: "objective levels",
        })?;
        self.levels.push(PendingLevel {
            sense,
            terms: summed,
            offset,
            hold,
        });

        Ok(LevelId::from_slot(slot))
    }

    fn check_coefficient(coefficient: i64) -> Result<(), BuildError> {
        if coefficient.unsigned_abs() > core_row::Row::COEFFICIENT_LIMIT.unsigned_abs() {
            return Err(BuildError::CoefficientLimitExceeded { coefficient });
        }

        Ok(())
    }

    fn var_info(&self, var: Var) -> Result<&PendingVar, BuildError> {
        self.vars
            .get(var.index())
            .ok_or(BuildError::UnknownVar(var))
    }

    fn sum_terms(
        &self,
        terms: impl IntoIterator<Item = (Var, i64)>,
    ) -> Result<Vec<(column::Id, i64)>, BuildError> {
        let mut raw = Vec::new();
        for (var, coeff) in terms {
            self.var_info(var)?;
            raw.push((var.to_column(), i128::from(coeff)));
        }
        let summed = core_row::Sum::new(raw).ok_or(BuildError::Overflow)?;

        Ok(summed.into_terms())
    }

    // Objective grid GCD must divide both every non-zero integer term and the level's offset so
    // `Objective::bound` rounding up to multiples of `grid` never exceeds the true integer optimum.
    fn derive_grid(&self, terms: &[(column::Id, i64)], min_offset: i128) -> Option<i128> {
        let mut gcd: u128 = 0;
        for &(col, coeff) in terms {
            if coeff == 0 {
                continue;
            }
            let var = self.vars.get(col.slot())?;
            if var.kind != VarKind::Integer {
                return None;
            }
            gcd = integer::gcd_u128(gcd, i128::from(coeff).unsigned_abs());
        }
        gcd = integer::gcd_u128(gcd, min_offset.unsigned_abs());
        let step = if gcd == 0 { 1 } else { gcd };

        i128::try_from(step).ok()
    }

    fn maybe_add_level_row(
        &self,
        pb: &mut inner_builder::Builder,
        level_id: level::Id,
        terms: &[(column::Id, i64)],
    ) -> Result<Option<core_row::Id>, BuildError> {
        let mut max_act: i128 = 0;
        for &(col, coeff) in terms {
            let Some(var) = self.vars.get(col.slot()) else {
                return Ok(None);
            };
            let side = match coeff > 0 {
                true => var.bounds.upper(),
                false => var.bounds.lower(),
            };
            let Some(bound) = side else {
                return Ok(None);
            };
            let Some(prod) = i128::from(coeff).checked_mul(i128::from(bound)) else {
                return Ok(None);
            };
            let Some(next) = max_act.checked_add(prod) else {
                return Ok(None);
            };
            max_act = next;
        }
        let Ok(upper) = i64::try_from(max_act) else {
            return Ok(None);
        };
        if upper.unsigned_abs() > (Bounds::MAX as u64) {
            return Ok(None);
        }
        let row_id = pb
            .row(
                terms.to_vec(),
                row::Range::AtMost(upper),
                core_row::Origin::Level(level_id),
            )
            .map_err(|err| match err {
                inner_builder::Error::Unreachable => BuildError::UnreachableRow,
                inner_builder::Error::Invariant(e) => {
                    BuildError::Invariant(solve::InvariantError::new(e))
                }
                _ => BuildError::UnreachableRow,
            })?;

        Ok(Some(row_id))
    }
}

#[cfg(test)]
mod tests {
    use milp_core::model::row as core_row;

    use crate::{exact, model, options, solve};

    const LIMIT: i64 = core_row::Row::COEFFICIENT_LIMIT;

    #[test]
    fn row_coefficients_accept_boundary_and_reject_out_of_range() {
        for coeff in [LIMIT, -LIMIT] {
            let mut b = model::Builder::new();
            let x = b.add_binary().unwrap();
            b.add_le([(x, coeff)], coeff.abs()).unwrap();
            b.add_ge([(x, coeff)], -coeff.abs()).unwrap();
            b.add_eq([(x, coeff)], coeff).unwrap();
            b.set_objective(model::Sense::Minimize, [(x, 1)]).unwrap();
            let out = b
                .build()
                .unwrap()
                .solve(&options::Options::default())
                .unwrap();
            assert_eq!(out.status(), solve::Status::Optimal);
            assert_eq!(out.objective(), Some(&exact::Rational::from(1)));
        }

        // Duplicate terms that sum back into ±LIMIT are valid.
        let mut summed_ok = model::Builder::new();
        let x_ok = summed_ok.add_binary().unwrap();
        summed_ok
            .add_le([(x_ok, LIMIT + 1), (x_ok, -1)], LIMIT)
            .unwrap();
        summed_ok
            .set_objective(model::Sense::Minimize, [(x_ok, 1)])
            .unwrap();
        assert!(summed_ok.build().is_ok());

        for bad in [LIMIT + 1, -(LIMIT + 1), i64::MIN, i64::MAX] {
            let mut b = model::Builder::new();
            let x = b.add_binary().unwrap();
            assert_eq!(
                b.add_le([(x, bad)], 0),
                Err(model::BuildError::CoefficientLimitExceeded { coefficient: bad })
            );
            assert_eq!(
                b.add_ge([(x, bad)], 0),
                Err(model::BuildError::CoefficientLimitExceeded { coefficient: bad })
            );
            assert_eq!(
                b.add_eq([(x, bad)], 0),
                Err(model::BuildError::CoefficientLimitExceeded { coefficient: bad })
            );
        }
    }

    #[test]
    fn objective_coefficients_accept_boundary_and_reject_out_of_range() {
        for sense in [model::Sense::Minimize, model::Sense::Maximize] {
            for coeff in [LIMIT, -LIMIT] {
                let mut b = model::Builder::new();
                let x = b.add_binary().unwrap();
                b.set_objective(sense, [(x, coeff)]).unwrap();
                let out = b
                    .build()
                    .unwrap()
                    .solve(&options::Options::default())
                    .unwrap();
                assert_eq!(out.status(), solve::Status::Optimal);
            }

            for bad in [LIMIT + 1, -(LIMIT + 1)] {
                let mut b = model::Builder::new();
                let x = b.add_binary().unwrap();
                assert_eq!(
                    b.set_objective(sense, [(x, bad)]),
                    Err(model::BuildError::CoefficientLimitExceeded { coefficient: bad })
                );

                let mut b_lvl = model::Builder::new();
                let x_lvl = b_lvl.add_binary().unwrap();
                assert_eq!(
                    b_lvl.add_level(sense, [(x_lvl, bad)], 0, model::HoldRule::Exact),
                    Err(model::BuildError::CoefficientLimitExceeded { coefficient: bad })
                );
            }
        }
    }

    #[test]
    fn indicator_coefficients_accept_boundary_and_reject_out_of_range() {
        for active_on in [model::ActiveOn::One, model::ActiveOn::Zero] {
            for coeff in [LIMIT, -LIMIT] {
                let mut b = model::Builder::new();
                let lit = b.add_binary().unwrap();
                let x = b.add_binary().unwrap();
                let rhs = if coeff > 0 { 0 } else { -LIMIT };
                b.add_indicator(
                    lit,
                    active_on,
                    model::LinearLe::new([(x, coeff)], rhs).unwrap(),
                )
                .unwrap();
                b.set_objective(model::Sense::Minimize, [(lit, 1), (x, 1)])
                    .unwrap();
                let out = b
                    .build()
                    .unwrap()
                    .solve(&options::Options::default())
                    .unwrap();
                assert_eq!(out.status(), solve::Status::Optimal);
            }

            let mut b_bigm = model::Builder::new();
            let lit = b_bigm.add_binary().unwrap();
            let x = b_bigm.add_integer(0, LIMIT).unwrap();
            b_bigm
                .add_indicator(lit, active_on, model::LinearLe::new([(x, 1)], 0).unwrap())
                .unwrap();
            b_bigm
                .set_objective(model::Sense::Minimize, [(lit, 1)])
                .unwrap();
            assert!(b_bigm.build().is_ok());
        }

        for active_on in [model::ActiveOn::One, model::ActiveOn::Zero] {
            for bad in [LIMIT + 1, -(LIMIT + 1)] {
                let mut b = model::Builder::new();
                let lit = b.add_binary().unwrap();
                let x = b.add_binary().unwrap();
                let rhs = if bad > 0 { 0 } else { bad };
                assert_eq!(
                    b.add_indicator(
                        lit,
                        active_on,
                        model::LinearLe::new([(x, bad)], rhs).unwrap()
                    ),
                    Err(model::BuildError::CoefficientLimitExceeded { coefficient: bad })
                );

                let mut b_slack0 = model::Builder::new();
                let lit0 = b_slack0.add_binary().unwrap();
                let x0 = b_slack0.add_binary().unwrap();
                let rhs0 = if bad > 0 { bad } else { 0 };
                assert_eq!(
                    b_slack0.add_indicator(
                        lit0,
                        active_on,
                        model::LinearLe::new([(x0, bad)], rhs0).unwrap()
                    ),
                    Err(model::BuildError::CoefficientLimitExceeded { coefficient: bad })
                );
            }
        }

        let mut b_one = model::Builder::new();
        let lit_one = b_one.add_binary().unwrap();
        let x_one = b_one.add_integer(0, LIMIT + 1).unwrap();
        assert_eq!(
            b_one.add_indicator(
                lit_one,
                model::ActiveOn::One,
                model::LinearLe::new([(x_one, 1)], 0).unwrap(),
            ),
            Err(model::BuildError::CoefficientLimitExceeded {
                coefficient: LIMIT + 1,
            })
        );

        let mut b_zero = model::Builder::new();
        let lit_zero = b_zero.add_binary().unwrap();
        let x_zero = b_zero.add_integer(0, LIMIT + 1).unwrap();
        assert_eq!(
            b_zero.add_indicator(
                lit_zero,
                model::ActiveOn::Zero,
                model::LinearLe::new([(x_zero, 1)], 0).unwrap(),
            ),
            Err(model::BuildError::CoefficientLimitExceeded {
                coefficient: -(LIMIT + 1),
            })
        );

        let mut b_foreign = model::Builder::new();
        let _ = b_foreign.add_binary().unwrap();
        let foreign_var = b_foreign.add_binary().unwrap();
        let mut b_unknown = model::Builder::new();
        let lit_u = b_unknown.add_binary().unwrap();
        assert_eq!(
            b_unknown.add_indicator(
                lit_u,
                model::ActiveOn::One,
                model::LinearLe::new([(foreign_var, LIMIT + 1)], 0).unwrap(),
            ),
            Err(model::BuildError::UnknownVar(foreign_var))
        );
    }

    #[test]
    fn builder_implements_debug() {
        let b = model::Builder::new();
        let text = format!("{b:?}");
        assert!(text.contains("Builder"));
    }
}
