//! Canonical exact `i128`/CSR working model preserving linear, indicator,
//! and cardinality constraints alongside column incidence maps.
//!
//! A dense table indexed by [`constraint::Id`] maps every lowered constraint to
//! its kind-specific slot, so reason lookups resolve in `O(1)`.

use thiserror::Error;

use milp_core::domain;
use milp_core::problem::{self, column, constraint, objective};

use crate::policy;

/// Errors produced when lowering a [`problem::Problem`] into [`Model`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum ModelError {
    /// A constraint term or column reference pointed outside model bounds.
    #[error("constraint {constraint_id} referenced unknown column {column_id}")]
    InvalidColumnRef {
        /// Constraint index.
        constraint_id: u32,
        /// Referenced column index.
        column_id: u32,
    },
    /// CSR offset or length arithmetic overflowed `usize`.
    #[error("CSR buffer length exceeded platform addressing limit")]
    OffsetOverflow,
    /// Encountered a constraint kind unsupported by this lowering path.
    #[error("constraint {constraint_id} has an unsupported constraint kind")]
    UnsupportedConstraintKind {
        /// Constraint index.
        constraint_id: u32,
    },
}

/// Column domain summary lowered for search kernel consumers.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColumnSpec {
    /// Source column identifier.
    pub id: column::Id,
    /// Root lower endpoint.
    pub lower: domain::Endpoint,
    /// Root upper endpoint.
    pub upper: domain::Endpoint,
    /// Column integrality classification.
    pub integrality: column::Integrality,
    /// Whether this column has `[0, 1]` binary integer domain.
    pub binary: bool,
}

/// Sparse `(column, coefficient)` matrix entry in CSR arrays.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CsrTerm {
    /// Variable column identifier.
    pub column: column::Id,
    /// Exact integer coefficient.
    pub coeff: i64,
}

/// Column-incidence entry identifying a constraint slot and exact coefficient.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColRowEntry {
    /// Dense slot in the corresponding constraint array.
    pub row_slot: usize,
    /// Exact integer coefficient of the column in that constraint.
    pub coeff: i64,
}

/// Canonical linear constraint descriptor pointing into CSR `linear_terms`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinearRowSpec {
    /// Originating [`constraint::Id`].
    pub id: constraint::Id,
    /// Originating [`constraint::Origin`].
    pub origin: constraint::Origin,
    /// Exact constraint range.
    pub range: domain::Range,
    /// Inclusive start offset into `linear_terms`.
    pub start: usize,
    /// Number of nonzeros in this row.
    pub len: usize,
}

/// Native indicator constraint descriptor (`lit == active_on <=> a^T x in range`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndicatorSpec {
    /// Originating [`constraint::Id`].
    pub id: constraint::Id,
    /// Originating [`constraint::Origin`].
    pub origin: constraint::Origin,
    /// Binary control literal column.
    pub literal: column::Id,
    /// Polarity enabling the indicator constraint (`Zero` or `One`).
    pub active_on: constraint::ActiveOn,
    /// Logical implication direction (`If`, `OnlyIf`, or `Iff`).
    pub mode: constraint::IndicatorMode,
    /// Exact payload linear range.
    pub range: domain::Range,
    /// Inclusive start offset into `indicator_terms`.
    pub start: usize,
    /// Number of payload nonzeros.
    pub len: usize,
}

/// Native cardinality constraint descriptor (`sum(x_i) sense rhs`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CardinalitySpec {
    /// Originating [`constraint::Id`].
    pub id: constraint::Id,
    /// Originating [`constraint::Origin`].
    pub origin: constraint::Origin,
    /// Cardinality sense (`AtMost`, `AtLeast`, or `Equal`).
    pub sense: constraint::CardinalitySense,
    /// Right-hand cardinality limit.
    pub rhs: u32,
    /// Inclusive start offset into `card_columns`.
    pub start: usize,
    /// Number of member binary columns.
    pub len: usize,
}

/// Kind-tagged dense slot of a lowered constraint, resolved by [`Model::constraint_slot`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConstraintSlot {
    /// Slot in [`Model::linear_rows`].
    Linear(usize),
    /// Slot in [`Model::indicators`].
    Indicator(usize),
    /// Slot in [`Model::cardinalities`].
    Cardinality(usize),
}

impl ConstraintSlot {
    /// Lookup precedence: linear rows first, then indicators, then cardinalities.
    const fn precedence(self) -> u8 {
        match self {
            Self::Linear(_) => 0,
            Self::Indicator(_) => 1,
            Self::Cardinality(_) => 2,
        }
    }
}

/// Objective level descriptor lowered into CSR terms.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LevelSpec {
    /// Level identifier.
    pub id: objective::LevelId,
    /// Linear objective identifier.
    pub objective_id: objective::ObjectiveId,
    /// Constant objective offset.
    pub offset: i128,
    /// Objective value integrality lattice step, if exact integer grid holds.
    pub grid: Option<i128>,
    /// Lexicographic hold rule.
    pub rule: objective::HoldRule,
    /// Optional explicit hold constraint row.
    pub row: Option<constraint::Id>,
    /// Lexicographic level order position.
    pub position: objective::Position,
    /// Inclusive start offset into `objective_terms`.
    pub start: usize,
    /// Number of objective nonzeros.
    pub len: usize,
}

/// Exact validation outcome of an integer candidate vector against [`Model`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CandidateVerdict {
    /// All column bounds, integrality, linear rows, indicators, and cardinalities hold.
    Satisfied,
    /// Vector length did not match column count or a column violated its bounds.
    BoundViolated {
        /// Violating column slot, if applicable.
        column_slot: usize,
    },
    /// A linear constraint range was violated.
    LinearViolated {
        /// Linear constraint identifier.
        constraint_id: constraint::Id,
    },
    /// A native indicator implication failed.
    IndicatorViolated {
        /// Indicator constraint identifier.
        constraint_id: constraint::Id,
    },
    /// A native cardinality constraint failed.
    CardinalityViolated {
        /// Cardinality constraint identifier.
        constraint_id: constraint::Id,
    },
}

/// Exact canonical CSR working model compiled from [`problem::Problem`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Model {
    columns: Vec<ColumnSpec>,
    linear_rows: Vec<LinearRowSpec>,
    linear_terms: Vec<CsrTerm>,
    indicators: Vec<IndicatorSpec>,
    indicator_terms: Vec<CsrTerm>,
    cardinalities: Vec<CardinalitySpec>,
    card_columns: Vec<column::Id>,
    levels: Vec<LevelSpec>,
    objective_terms: Vec<CsrTerm>,
    col_linear_offsets: Vec<usize>,
    col_linear_entries: Vec<ColRowEntry>,
    lit_ind_offsets: Vec<usize>,
    lit_ind_slots: Vec<usize>,
    col_ind_payload_offsets: Vec<usize>,
    col_ind_payload_entries: Vec<ColRowEntry>,
    col_card_offsets: Vec<usize>,
    col_card_slots: Vec<usize>,
    constraint_slots: Vec<Option<ConstraintSlot>>,
    integer_density_per_mille: policy::PerMille,
    integer_cols: usize,
    has_continuous_columns: bool,
}

impl Model {
    /// Lowers a validated [`problem::Problem`] into canonical exact CSR tables
    /// preserving linear rows alongside native indicator and cardinality sets.
    pub fn from_problem(problem: &problem::Problem) -> Result<Self, ModelError> {
        let num_cols = problem.columns().len();
        let mut columns = Vec::with_capacity(num_cols);
        let mut int_cols = 0_usize;
        let mut has_continuous_columns = false;
        for (id, col) in problem.columns().iter() {
            let integrality = col.integrality();
            match integrality {
                column::Integrality::Integer => int_cols = int_cols.saturating_add(1),
                column::Integrality::Continuous => has_continuous_columns = true,
            }
            columns.push(ColumnSpec {
                id,
                lower: side_to_endpoint(col.lower()),
                upper: side_to_endpoint(col.upper()),
                integrality,
                binary: col.is_binary(),
            });
        }
        let integer_density_per_mille = int_cols
            .saturating_mul(1_000)
            .checked_div(num_cols)
            .map_or(policy::PerMille::ZERO, |ratio| {
                policy::PerMille::const_clamped(u32::try_from(ratio).unwrap_or(1_000))
            });

        let mut linear_rows = Vec::with_capacity(problem.constraints().linear_count());
        let mut linear_terms = Vec::new();
        let mut indicators = Vec::with_capacity(problem.constraints().indicator_count());
        let mut indicator_terms = Vec::new();
        let mut cardinalities = Vec::with_capacity(problem.constraints().cardinality_count());
        let mut card_columns = Vec::new();
        let mut constraint_slots: Vec<Option<ConstraintSlot>> =
            Vec::with_capacity(problem.constraints().len());

        let mut col_linear_buckets: Vec<Vec<ColRowEntry>> = vec![Vec::new(); num_cols];
        let mut lit_ind_buckets: Vec<Vec<usize>> = vec![Vec::new(); num_cols];
        let mut col_ind_payload_buckets: Vec<Vec<ColRowEntry>> = vec![Vec::new(); num_cols];
        let mut col_card_buckets: Vec<Vec<usize>> = vec![Vec::new(); num_cols];

        for (cid, con) in problem.constraints().iter() {
            let origin = con.origin();
            match con.kind() {
                constraint::ConstraintKind::Linear(lin) => {
                    let row_slot = linear_rows.len();
                    let start = linear_terms.len();
                    for &(col, coeff) in lin.terms() {
                        let slot = validate_col(cid, col, num_cols)?;
                        if let Some(bucket) = col_linear_buckets.get_mut(slot) {
                            bucket.push(ColRowEntry { row_slot, coeff });
                        }
                        linear_terms.push(CsrTerm { column: col, coeff });
                    }
                    let len = linear_terms.len().saturating_sub(start);
                    record_constraint_slot(
                        &mut constraint_slots,
                        cid,
                        ConstraintSlot::Linear(row_slot),
                    );
                    linear_rows.push(LinearRowSpec {
                        id: cid,
                        origin,
                        range: lin.range(),
                        start,
                        len,
                    });
                }
                constraint::ConstraintKind::Indicator(ind) => {
                    let ind_slot = indicators.len();
                    let lit_slot = validate_col(cid, ind.literal(), num_cols)?;
                    if let Some(bucket) = lit_ind_buckets.get_mut(lit_slot) {
                        bucket.push(ind_slot);
                    }
                    let start = indicator_terms.len();
                    for &(col, coeff) in ind.terms() {
                        let slot = validate_col(cid, col, num_cols)?;
                        if let Some(bucket) = col_ind_payload_buckets.get_mut(slot) {
                            bucket.push(ColRowEntry {
                                row_slot: ind_slot,
                                coeff,
                            });
                        }
                        indicator_terms.push(CsrTerm { column: col, coeff });
                    }
                    let len = indicator_terms.len().saturating_sub(start);
                    record_constraint_slot(
                        &mut constraint_slots,
                        cid,
                        ConstraintSlot::Indicator(ind_slot),
                    );
                    indicators.push(IndicatorSpec {
                        id: cid,
                        origin,
                        literal: ind.literal(),
                        active_on: ind.active_on(),
                        mode: ind.mode(),
                        range: ind.range(),
                        start,
                        len,
                    });
                }
                constraint::ConstraintKind::Cardinality(card) => {
                    let card_slot = cardinalities.len();
                    let start = card_columns.len();
                    for &col in card.columns() {
                        let slot = validate_col(cid, col, num_cols)?;
                        if let Some(bucket) = col_card_buckets.get_mut(slot) {
                            bucket.push(card_slot);
                        }
                        card_columns.push(col);
                    }
                    let len = card_columns.len().saturating_sub(start);
                    record_constraint_slot(
                        &mut constraint_slots,
                        cid,
                        ConstraintSlot::Cardinality(card_slot),
                    );
                    cardinalities.push(CardinalitySpec {
                        id: cid,
                        origin,
                        sense: card.sense(),
                        rhs: card.rhs(),
                        start,
                        len,
                    });
                }
                _ => {
                    return Err(ModelError::UnsupportedConstraintKind {
                        constraint_id: cid.get(),
                    });
                }
            }
        }

        let mut levels = Vec::new();
        let mut objective_terms = Vec::new();
        for (lid, level) in problem.objectives().levels() {
            let start = objective_terms.len();
            if let Some(obj) = problem.objectives().objective(level.objective()) {
                for &(col, coeff) in obj.terms() {
                    let _ = validate_col(constraint::Id::new(lid.get()), col, num_cols)?;
                    objective_terms.push(CsrTerm { column: col, coeff });
                }
            }
            let len = objective_terms.len().saturating_sub(start);
            levels.push(LevelSpec {
                id: lid,
                objective_id: level.objective(),
                offset: level.offset(),
                grid: level.grid(),
                rule: level.rule(),
                row: level.row(),
                position: level.position(),
                start,
                len,
            });
        }

        let (col_linear_offsets, col_linear_entries) = flatten_buckets(col_linear_buckets)?;
        let (lit_ind_offsets, lit_ind_slots) = flatten_buckets(lit_ind_buckets)?;
        let (col_ind_payload_offsets, col_ind_payload_entries) =
            flatten_buckets(col_ind_payload_buckets)?;
        let (col_card_offsets, col_card_slots) = flatten_buckets(col_card_buckets)?;

        Ok(Self {
            columns,
            linear_rows,
            linear_terms,
            indicators,
            indicator_terms,
            cardinalities,
            card_columns,
            levels,
            objective_terms,
            col_linear_offsets,
            col_linear_entries,
            lit_ind_offsets,
            lit_ind_slots,
            col_ind_payload_offsets,
            col_ind_payload_entries,
            col_card_offsets,
            col_card_slots,
            constraint_slots,
            integer_density_per_mille,
            integer_cols: int_cols,
            has_continuous_columns,
        })
    }

    /// Fraction of integer columns across all variables in per-mille units.
    #[must_use]
    pub const fn integer_density_per_mille(&self) -> policy::PerMille {
        self.integer_density_per_mille
    }

    /// Exact number of integer columns (including binaries).
    #[must_use]
    pub const fn num_integer_cols(&self) -> usize {
        self.integer_cols
    }

    /// Exact number of continuous columns (`num_cols - num_integer_cols`).
    #[must_use]
    pub const fn num_continuous_cols(&self) -> usize {
        self.columns.len().saturating_sub(self.integer_cols)
    }

    /// Returns `true` when this model contains at least one continuous column.
    #[must_use]
    pub const fn has_continuous_columns(&self) -> bool {
        self.has_continuous_columns
    }

    /// Number of problem columns.
    #[must_use]
    pub fn num_cols(&self) -> usize {
        self.columns.len()
    }

    /// Number of linear constraints.
    #[must_use]
    pub fn num_linear(&self) -> usize {
        self.linear_rows.len()
    }

    /// Number of native indicator constraints.
    #[must_use]
    pub fn num_indicators(&self) -> usize {
        self.indicators.len()
    }

    /// Number of native cardinality constraints.
    #[must_use]
    pub fn num_cardinalities(&self) -> usize {
        self.cardinalities.len()
    }

    /// Nonzeros stored in linear rows only.
    #[must_use]
    pub fn linear_nnz(&self) -> usize {
        self.linear_terms.len()
    }

    /// Total nonzeros across linear rows, indicator payloads, and cardinalities.
    #[must_use]
    pub fn total_nnz(&self) -> usize {
        self.linear_terms
            .len()
            .saturating_add(self.indicator_terms.len())
            .saturating_add(self.card_columns.len())
    }

    /// Column specifications in canonical column slot order.
    #[must_use]
    pub fn columns(&self) -> &[ColumnSpec] {
        &self.columns
    }

    /// Linear row descriptors in dense linear slot order.
    #[must_use]
    pub fn linear_rows(&self) -> &[LinearRowSpec] {
        &self.linear_rows
    }

    /// Indicator constraint descriptors in dense indicator slot order.
    #[must_use]
    pub fn indicators(&self) -> &[IndicatorSpec] {
        &self.indicators
    }

    /// Cardinality constraint descriptors in dense cardinality slot order.
    #[must_use]
    pub fn cardinalities(&self) -> &[CardinalitySpec] {
        &self.cardinalities
    }

    /// Kind-specific slot of constraint `id`, or `None` when `id` was not lowered.
    #[must_use]
    pub fn constraint_slot(&self, id: constraint::Id) -> Option<ConstraintSlot> {
        self.constraint_slots.get(id.slot()).copied().flatten()
    }

    /// Lowered lexicographic objective levels.
    #[must_use]
    pub fn levels(&self) -> &[LevelSpec] {
        &self.levels
    }

    /// Sparse terms for linear row `row_slot`.
    #[must_use]
    pub fn linear_terms(&self, row_slot: usize) -> &[CsrTerm] {
        let Some(spec) = self.linear_rows.get(row_slot) else {
            return &[];
        };

        slice_range(&self.linear_terms, spec.start, spec.len)
    }

    /// Sparse payload terms for indicator `ind_slot`.
    #[must_use]
    pub fn indicator_terms(&self, ind_slot: usize) -> &[CsrTerm] {
        let Some(spec) = self.indicators.get(ind_slot) else {
            return &[];
        };

        slice_range(&self.indicator_terms, spec.start, spec.len)
    }

    /// Binary member columns for cardinality `card_slot`.
    #[must_use]
    pub fn cardinality_columns(&self, card_slot: usize) -> &[column::Id] {
        let Some(spec) = self.cardinalities.get(card_slot) else {
            return &[];
        };

        slice_range(&self.card_columns, spec.start, spec.len)
    }

    /// Linear objective terms for level slot `level_slot`.
    #[must_use]
    pub fn level_terms(&self, level_slot: usize) -> &[CsrTerm] {
        let Some(spec) = self.levels.get(level_slot) else {
            return &[];
        };

        slice_range(&self.objective_terms, spec.start, spec.len)
    }

    /// Linear rows incident to `col`.
    #[must_use]
    pub fn col_linear_entries(&self, col: column::Id) -> &[ColRowEntry] {
        csr_col_slice(
            &self.col_linear_offsets,
            &self.col_linear_entries,
            col.slot(),
        )
    }

    /// Indicator constraints controlled by literal column `col`.
    #[must_use]
    pub fn literal_indicator_slots(&self, col: column::Id) -> &[usize] {
        csr_col_slice(&self.lit_ind_offsets, &self.lit_ind_slots, col.slot())
    }

    /// Indicator constraints whose payload contains `col`.
    #[must_use]
    pub fn col_indicator_payload_entries(&self, col: column::Id) -> &[ColRowEntry] {
        csr_col_slice(
            &self.col_ind_payload_offsets,
            &self.col_ind_payload_entries,
            col.slot(),
        )
    }

    /// Cardinality constraints mentioning binary column `col`.
    #[must_use]
    pub fn col_cardinality_slots(&self, col: column::Id) -> &[usize] {
        csr_col_slice(&self.col_card_offsets, &self.col_card_slots, col.slot())
    }

    /// Exact `i128` dot product over `terms`, returning `None` on overflow.
    #[must_use]
    pub fn evaluate_terms_exact(terms: &[CsrTerm], values: &[i128]) -> Option<i128> {
        let mut acc = 0_i128;
        for term in terms {
            let val = *values.get(term.column.slot())?;
            let prod = i128::from(term.coeff).checked_mul(val)?;
            acc = acc.checked_add(prod)?;
        }

        Some(acc)
    }

    /// Validates an integer assignment against every column bound and native
    /// linear, indicator, and cardinality constraint in canonical order.
    #[must_use]
    pub fn check_candidate(&self, values: &[i128]) -> CandidateVerdict {
        self.check_candidate_counted(values).0
    }

    /// Validates an integer assignment against bounds, linear rows, indicators, and cardinalities,
    /// returning `(verdict, nnz_touched)` and stopping on the first violation.
    #[must_use]
    pub fn check_candidate_counted(&self, values: &[i128]) -> (CandidateVerdict, u64) {
        let mut nnz_touched = 0_u64;
        if values.len() != self.columns.len() {
            return (
                CandidateVerdict::BoundViolated {
                    column_slot: values.len().min(self.columns.len()),
                },
                1,
            );
        }

        for (slot, (spec, &val)) in self.columns.iter().zip(values.iter()).enumerate() {
            nnz_touched = nnz_touched.saturating_add(1);
            if let domain::Endpoint::Finite(lo) = spec.lower
                && val < i128::from(lo)
            {
                return (
                    CandidateVerdict::BoundViolated { column_slot: slot },
                    nnz_touched,
                );
            }
            if let domain::Endpoint::Finite(hi) = spec.upper
                && val > i128::from(hi)
            {
                return (
                    CandidateVerdict::BoundViolated { column_slot: slot },
                    nnz_touched,
                );
            }
        }

        for (slot, row) in self.linear_rows.iter().enumerate() {
            let terms = self.linear_terms(slot);
            nnz_touched =
                nnz_touched.saturating_add(u64::try_from(terms.len()).unwrap_or(u64::MAX).max(1));
            let Some(act) = Self::evaluate_terms_exact(terms, values) else {
                return (
                    CandidateVerdict::LinearViolated {
                        constraint_id: row.id,
                    },
                    nnz_touched,
                );
            };
            if !row.range.contains(act) {
                return (
                    CandidateVerdict::LinearViolated {
                        constraint_id: row.id,
                    },
                    nnz_touched,
                );
            }
        }

        for (slot, ind) in self.indicators.iter().enumerate() {
            let terms = self.indicator_terms(slot);
            nnz_touched =
                nnz_touched.saturating_add(u64::try_from(terms.len()).unwrap_or(u64::MAX).max(1));
            let Some(&lit_val) = values.get(ind.literal.slot()) else {
                return (
                    CandidateVerdict::IndicatorViolated {
                        constraint_id: ind.id,
                    },
                    nnz_touched,
                );
            };
            let lit_active = lit_val == i128::from(ind.active_on.value());
            let Some(payload_act) = Self::evaluate_terms_exact(terms, values) else {
                return (
                    CandidateVerdict::IndicatorViolated {
                        constraint_id: ind.id,
                    },
                    nnz_touched,
                );
            };
            let payload_holds = ind.range.contains(payload_act);
            let ok = match ind.mode {
                constraint::IndicatorMode::If => !lit_active || payload_holds,
                constraint::IndicatorMode::OnlyIf => !payload_holds || lit_active,
                constraint::IndicatorMode::Iff => lit_active == payload_holds,
                _ => false,
            };
            if !ok {
                return (
                    CandidateVerdict::IndicatorViolated {
                        constraint_id: ind.id,
                    },
                    nnz_touched,
                );
            }
        }

        for (slot, card) in self.cardinalities.iter().enumerate() {
            let cols = self.cardinality_columns(slot);
            nnz_touched =
                nnz_touched.saturating_add(u64::try_from(cols.len()).unwrap_or(u64::MAX).max(1));
            let mut sum = 0_i128;
            for &col in cols {
                let Some(&v) = values.get(col.slot()) else {
                    return (
                        CandidateVerdict::CardinalityViolated {
                            constraint_id: card.id,
                        },
                        nnz_touched,
                    );
                };
                sum = match sum.checked_add(v) {
                    Some(next) => next,
                    None => {
                        return (
                            CandidateVerdict::CardinalityViolated {
                                constraint_id: card.id,
                            },
                            nnz_touched,
                        );
                    }
                };
            }
            if !card.sense.to_domain_range(card.rhs).contains(sum) {
                return (
                    CandidateVerdict::CardinalityViolated {
                        constraint_id: card.id,
                    },
                    nnz_touched,
                );
            }
        }

        (CandidateVerdict::Satisfied, nnz_touched)
    }
}

fn validate_col(
    cid: constraint::Id,
    col: column::Id,
    num_cols: usize,
) -> Result<usize, ModelError> {
    let slot = col.slot();
    if slot >= num_cols {
        return Err(ModelError::InvalidColumnRef {
            constraint_id: cid.get(),
            column_id: col.get(),
        });
    }

    Ok(slot)
}

fn side_to_endpoint(side: column::Side) -> domain::Endpoint {
    match side {
        column::Side::Finite(v) => domain::Endpoint::Finite(v),
        column::Side::Free => domain::Endpoint::Free,
    }
}

fn slice_range<T>(slice: &[T], start: usize, len: usize) -> &[T] {
    let end = start.saturating_add(len);
    slice.get(start..end).unwrap_or(&[])
}

fn csr_col_slice<'a, T>(offsets: &[usize], entries: &'a [T], col_slot: usize) -> &'a [T] {
    let Some(&start) = offsets.get(col_slot) else {
        return &[];
    };
    let Some(&end) = offsets.get(col_slot.saturating_add(1)) else {
        return &[];
    };
    entries.get(start..end).unwrap_or(&[])
}

fn flatten_buckets<T>(buckets: Vec<Vec<T>>) -> Result<(Vec<usize>, Vec<T>), ModelError> {
    let mut offsets = Vec::with_capacity(buckets.len().saturating_add(1));
    let total = buckets
        .iter()
        .try_fold(0_usize, |acc, b| acc.checked_add(b.len()))
        .ok_or(ModelError::OffsetOverflow)?;
    let mut entries = Vec::with_capacity(total);
    offsets.push(0);
    for bucket in buckets {
        entries.extend(bucket);
        offsets.push(entries.len());
    }

    Ok((offsets, entries))
}

fn record_constraint_slot(
    table: &mut Vec<Option<ConstraintSlot>>,
    cid: constraint::Id,
    slot: ConstraintSlot,
) {
    let idx = cid.slot();
    if idx >= table.len() {
        let Some(len) = idx.checked_add(1) else {
            return;
        };
        table.resize(len, None);
    }
    if let Some(cell) = table.get_mut(idx)
        && cell.is_none_or(|existing| existing.precedence() > slot.precedence())
    {
        *cell = Some(slot);
    }
}

#[cfg(test)]
mod tests {
    use milp_core::domain;
    use milp_core::problem::{builder, constraint};

    use crate::kernel::model;

    #[test]
    fn model_preserves_linear_indicator_and_cardinality_in_csr() {
        let mut mb = builder::Builder::new();
        let z0 = mb.add_binary().unwrap();
        let z1 = mb.add_binary().unwrap();
        let x = mb.add_integer(0, 10).unwrap();

        mb.add_linear_domain(
            vec![(x, 1)],
            domain::Range::AtLeast(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_indicator_domain(
            z0,
            constraint::ActiveOn::Zero,
            constraint::IndicatorMode::If,
            vec![(x, 1)],
            domain::Range::AtMost(3),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .unwrap();
        mb.add_cardinality(
            vec![z0, z1],
            constraint::CardinalitySense::Equal,
            1,
            constraint::Origin::Model(constraint::Tag::new(2)),
        )
        .unwrap();
        mb.add_level(
            milp_core::problem::objective::Sense::Minimize,
            vec![(x, 1)],
            0_i64,
            milp_core::problem::objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();

        let km = model::Model::from_problem(&prob).unwrap();
        assert_eq!(km.num_cols(), 3);
        assert_eq!(km.num_linear(), 1);
        assert_eq!(km.num_indicators(), 1);
        assert_eq!(km.num_cardinalities(), 1);
        assert_eq!(km.literal_indicator_slots(z0), &[0]);
        assert_eq!(km.col_cardinality_slots(z1), &[0]);
        for (slot, row) in km.linear_rows().iter().enumerate() {
            assert_eq!(
                km.constraint_slot(row.id),
                Some(model::ConstraintSlot::Linear(slot))
            );
        }
        for (slot, ind) in km.indicators().iter().enumerate() {
            assert_eq!(
                km.constraint_slot(ind.id),
                Some(model::ConstraintSlot::Indicator(slot))
            );
        }
        for (slot, card) in km.cardinalities().iter().enumerate() {
            assert_eq!(
                km.constraint_slot(card.id),
                Some(model::ConstraintSlot::Cardinality(slot))
            );
        }
        assert_eq!(km.constraint_slot(constraint::Id::new(3)), None);

        // z0=0 enables x <= 3: (0, 1, 2) satisfies all constraints.
        assert_eq!(
            km.check_candidate(&[0, 1, 2]),
            model::CandidateVerdict::Satisfied
        );
        // z0=0 enables x <= 3: (0, 1, 5) violates indicator.
        assert!(matches!(
            km.check_candidate(&[0, 1, 5]),
            model::CandidateVerdict::IndicatorViolated { .. }
        ));
        // z0=1 disables ActiveOn::Zero indicator: (1, 0, 5) holds!
        assert_eq!(
            km.check_candidate(&[1, 0, 5]),
            model::CandidateVerdict::Satisfied
        );
        // Cardinality z0 + z1 == 1 violated when (1, 1, 2).
        assert!(matches!(
            km.check_candidate(&[1, 1, 2]),
            model::CandidateVerdict::CardinalityViolated { .. }
        ));
    }
}
