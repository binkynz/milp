//! Lowering from validated [`problem::Problem`] into canonical CSR [`Model`].

use milp_core::domain;
use milp_core::problem::{self, column, constraint};

use super::store::{
    ColumnIncidence, ConstraintStore, ModelStats, flatten_buckets, record_constraint_slot,
};
use super::{
    CardinalitySpec, ColRowEntry, ColumnSpec, ConstraintSlot, CsrTerm, IndicatorSpec, LevelSpec,
    LinearRowSpec, Model, ModelError,
};
use crate::policy;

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
            levels,
            objective_terms,
            constraints: ConstraintStore {
                linear_rows,
                linear_terms,
                indicators,
                indicator_terms,
                cardinalities,
                card_columns,
                constraint_slots,
            },
            incidence: ColumnIncidence {
                col_linear_offsets,
                col_linear_entries,
                lit_ind_offsets,
                lit_ind_slots,
                col_ind_payload_offsets,
                col_ind_payload_entries,
                col_card_offsets,
                col_card_slots,
            },
            stats: ModelStats {
                integer_density_per_mille,
                integer_cols: int_cols,
                has_continuous_columns,
            },
        })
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
