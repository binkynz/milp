//! Lowering from validated [`problem::Problem`] into canonical CSR [`super::Model`].

use milp_core::domain;
use milp_core::problem::{self, column, constraint};
use milp_core::util;

use super::store;
use crate::policy;

impl super::Model {
    /// Lowers a validated [`problem::Problem`] into canonical exact CSR tables
    /// preserving linear rows alongside native indicator and cardinality sets.
    pub fn from_problem(problem: &problem::Problem) -> Result<Self, super::ModelError> {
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
            columns.push(super::ColumnSpec {
                id,
                lower: side_to_endpoint(col.lower()),
                upper: side_to_endpoint(col.upper()),
                integrality,
                binary: col.is_binary(),
            });
        }
        let integer_density_per_mille =
            policy::PerMille::const_clamped(util::ratio_per_mille(int_cols, num_cols));

        let mut lowering = Lowering::with_capacity(problem.constraints(), num_cols);
        for (cid, con) in problem.constraints().iter() {
            match con.kind() {
                constraint::ConstraintKind::Linear(lin) => {
                    lowering.add_linear(cid, con.origin(), lin)?;
                }
                constraint::ConstraintKind::Indicator(ind) => {
                    lowering.add_indicator(cid, con.origin(), ind)?;
                }
                constraint::ConstraintKind::Cardinality(card) => {
                    lowering.add_cardinality(cid, con.origin(), card)?;
                }
                _ => {
                    return Err(super::ModelError::UnsupportedConstraintKind {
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
                    objective_terms.push(super::CsrTerm { column: col, coeff });
                }
            }
            let len = objective_terms.len().saturating_sub(start);
            levels.push(super::LevelSpec {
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

        let (constraints, incidence) = lowering.finish()?;
        Ok(Self {
            columns,
            levels,
            objective_terms,
            constraints,
            incidence,
            stats: store::ModelStats {
                integer_density_per_mille,
                integer_cols: int_cols,
                has_continuous_columns,
            },
        })
    }
}

/// Constraint tables under construction with per-column incidence buckets.
struct Lowering {
    constraints: store::ConstraintStore,
    linear: Vec<Vec<super::ColRowEntry>>,
    literals: Vec<Vec<usize>>,
    payload: Vec<Vec<super::ColRowEntry>>,
    cardinality: Vec<Vec<usize>>,
}

impl Lowering {
    fn with_capacity(constraints: &constraint::Constraints, num_cols: usize) -> Self {
        Self {
            constraints: store::ConstraintStore {
                linear_rows: Vec::with_capacity(constraints.linear_count()),
                linear_terms: Vec::new(),
                indicators: Vec::with_capacity(constraints.indicator_count()),
                indicator_terms: Vec::new(),
                cardinalities: Vec::with_capacity(constraints.cardinality_count()),
                card_columns: Vec::new(),
                constraint_slots: Vec::with_capacity(constraints.len()),
            },
            linear: vec![Vec::new(); num_cols],
            literals: vec![Vec::new(); num_cols],
            payload: vec![Vec::new(); num_cols],
            cardinality: vec![Vec::new(); num_cols],
        }
    }

    fn add_linear(
        &mut self,
        cid: constraint::Id,
        origin: constraint::Origin,
        lin: &constraint::LinearConstraint,
    ) -> Result<(), super::ModelError> {
        let store = &mut self.constraints;
        let row_slot = store.linear_rows.len();
        let (start, len) = push_terms(
            cid,
            lin.terms(),
            row_slot,
            &mut store.linear_terms,
            &mut self.linear,
        )?;
        store::record_constraint_slot(
            &mut store.constraint_slots,
            cid,
            super::ConstraintSlot::Linear(row_slot),
        );
        store.linear_rows.push(super::LinearRowSpec {
            id: cid,
            origin,
            range: lin.range(),
            start,
            len,
        });
        Ok(())
    }

    fn add_indicator(
        &mut self,
        cid: constraint::Id,
        origin: constraint::Origin,
        ind: &constraint::IndicatorConstraint,
    ) -> Result<(), super::ModelError> {
        let store = &mut self.constraints;
        let ind_slot = store.indicators.len();
        bucket_of(&mut self.literals, cid, ind.literal())?.push(ind_slot);
        let (start, len) = push_terms(
            cid,
            ind.terms(),
            ind_slot,
            &mut store.indicator_terms,
            &mut self.payload,
        )?;
        store::record_constraint_slot(
            &mut store.constraint_slots,
            cid,
            super::ConstraintSlot::Indicator(ind_slot),
        );
        store.indicators.push(super::IndicatorSpec {
            id: cid,
            origin,
            literal: ind.literal(),
            active_on: ind.active_on(),
            mode: ind.mode(),
            range: ind.range(),
            start,
            len,
        });
        Ok(())
    }

    fn add_cardinality(
        &mut self,
        cid: constraint::Id,
        origin: constraint::Origin,
        card: &constraint::CardinalityConstraint,
    ) -> Result<(), super::ModelError> {
        let store = &mut self.constraints;
        let card_slot = store.cardinalities.len();
        let start = store.card_columns.len();
        for &col in card.columns() {
            bucket_of(&mut self.cardinality, cid, col)?.push(card_slot);
            store.card_columns.push(col);
        }
        store::record_constraint_slot(
            &mut store.constraint_slots,
            cid,
            super::ConstraintSlot::Cardinality(card_slot),
        );
        store.cardinalities.push(super::CardinalitySpec {
            id: cid,
            origin,
            sense: card.sense(),
            rhs: card.rhs(),
            start,
            len: store.card_columns.len().saturating_sub(start),
        });
        Ok(())
    }

    fn finish(self) -> Result<(store::ConstraintStore, store::ColumnIncidence), super::ModelError> {
        let (col_linear_offsets, col_linear_entries) = store::flatten_buckets(self.linear)?;
        let (lit_ind_offsets, lit_ind_slots) = store::flatten_buckets(self.literals)?;
        let (col_ind_payload_offsets, col_ind_payload_entries) =
            store::flatten_buckets(self.payload)?;
        let (col_card_offsets, col_card_slots) = store::flatten_buckets(self.cardinality)?;
        let incidence = store::ColumnIncidence {
            col_linear_offsets,
            col_linear_entries,
            lit_ind_offsets,
            lit_ind_slots,
            col_ind_payload_offsets,
            col_ind_payload_entries,
            col_card_offsets,
            col_card_slots,
        };
        Ok((self.constraints, incidence))
    }
}

/// Appends the terms of row `row_slot` to `out`, returning their `(start, len)` range.
fn push_terms(
    cid: constraint::Id,
    terms: &[(column::Id, i64)],
    row_slot: usize,
    out: &mut Vec<super::CsrTerm>,
    buckets: &mut [Vec<super::ColRowEntry>],
) -> Result<(usize, usize), super::ModelError> {
    let start = out.len();
    for &(column, coeff) in terms {
        bucket_of(buckets, cid, column)?.push(super::ColRowEntry { row_slot, coeff });
        out.push(super::CsrTerm { column, coeff });
    }
    Ok((start, out.len().saturating_sub(start)))
}

fn bucket_of<T>(
    buckets: &mut [Vec<T>],
    cid: constraint::Id,
    col: column::Id,
) -> Result<&mut Vec<T>, super::ModelError> {
    buckets
        .get_mut(col.slot())
        .ok_or(super::ModelError::InvalidColumnRef {
            constraint_id: cid.get(),
            column_id: col.get(),
        })
}

fn validate_col(
    cid: constraint::Id,
    col: column::Id,
    num_cols: usize,
) -> Result<usize, super::ModelError> {
    let slot = col.slot();
    if slot >= num_cols {
        return Err(super::ModelError::InvalidColumnRef {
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
