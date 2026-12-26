//! Construction of [`super::Working`] from a canonical [`problem::Problem`].

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use milp_core::{clock, index, invariant, problem, space};
use milp_model::kernel;

use super::super::{math, record};

impl super::Working {
    /// Initializes [`super::Working`] from `problem` and optional `hold_lowering` guard support.
    pub fn from_problem(
        problem: &problem::Problem,
        hold_lowering: Option<&dyn space::hold::HoldLowering>,
        clock: &mut clock::DetClock,
    ) -> Result<Self, record::PresolveError> {
        let num_cols = problem.columns().len();
        let num_cons = problem.constraints().len();
        let mut boxes = Vec::with_capacity(num_cols);
        let mut opens = Vec::with_capacity(num_cols);
        let mut kinds = Vec::with_capacity(num_cols);
        let mut col_fixings = vec![None; num_cols];

        for (cid, col) in problem.columns().iter() {
            let slot = cid.slot();
            // Never clamp free column endpoints to steering bounds during presolve:
            // keep open infinities explicit via `Open` so activity spans and emitted
            // columns never lose unbounded rays or true solution domains.
            let is_free_lo = matches!(col.lower(), problem::column::Side::Free);
            let is_free_hi = matches!(col.upper(), problem::column::Side::Free);
            let b = col.bounds();
            boxes.push(b);
            opens.push(math::Open {
                lower_open: is_free_lo,
                upper_open: is_free_hi,
            });
            kinds.push(col.integrality());
            if !is_free_lo
                && !is_free_hi
                && b.is_fixed()
                && let Some(slot_f) = col_fixings.get_mut(slot)
            {
                *slot_f = Some(record::Fixing::FixedInitially);
            }
        }

        let mut col_guards = vec![super::Guard::Open; num_cols];
        let mut protected_cons = vec![false; num_cons];

        for fam in problem.families().iter() {
            for &c in fam.support().iter().chain(fam.owned().iter()) {
                if let Some(g) = col_guards.get_mut(c.slot()) {
                    *g = super::Guard::Protected;
                }
            }
        }
        if let Some(hold) = hold_lowering {
            let level_ids: Vec<_> = problem.objectives().levels().map(|(id, _)| id).collect();
            let iter_ids = if level_ids.is_empty() {
                vec![problem::objective::LevelId::new(0)]
            } else {
                level_ids
            };
            for level_id in iter_ids {
                let (cols, cons) = hold.support(level_id);
                for c in cols {
                    if let Some(g) = col_guards.get_mut(c.slot()) {
                        *g = super::Guard::Protected;
                    }
                }
                for con in cons {
                    if let Some(flag) = protected_cons.get_mut(con.slot()) {
                        *flag = true;
                    }
                }
            }
        }

        let mut level_cols = vec![false; num_cols];
        for (_, lvl) in problem.objectives().levels() {
            if let Some(con_id) = lvl.row()
                && let Some(flag) = protected_cons.get_mut(con_id.slot())
            {
                *flag = true;
            }
        }
        for entry in problem.tie().entries() {
            if let Some(flag) = level_cols.get_mut(entry.column().slot()) {
                *flag = true;
            }
        }

        let mut rows = Vec::new();
        let mut indicators = Vec::new();
        let mut cardinalities = Vec::new();
        let mut orig_row_map = vec![None; num_cons];
        let mut row_inc = vec![Vec::new(); num_cols];
        let mut ind_lit_inc = vec![Vec::new(); num_cols];
        let mut ind_pay_inc = vec![Vec::new(); num_cols];
        let mut card_inc = vec![Vec::new(); num_cols];
        let mut terms_seen = 0_usize;

        for (cid, con) in problem.constraints().iter() {
            let c_slot = cid.slot();
            let guard = if protected_cons.get(c_slot).copied().unwrap_or(false) {
                super::Guard::Protected
            } else {
                super::Guard::Open
            };
            match con.kind() {
                problem::constraint::ConstraintKind::Linear(row) => {
                    terms_seen = terms_seen.saturating_add(row.terms().len());
                    let terms = super::canonicalize_terms(row.terms())?;
                    let (lo, hi) = row.range().bounds();
                    let r_idx = rows.len();
                    for &(slot, _) in &terms {
                        if let Some(list) = row_inc.get_mut(slot as usize) {
                            list.push(r_idx);
                        }
                    }
                    if let Some(m) = orig_row_map.get_mut(c_slot) {
                        *m = Some(r_idx);
                    }
                    rows.push(super::WorkingRow {
                        terms,
                        lower: lo.map(i128::from),
                        upper: hi.map(i128::from),
                        live: true,
                        guard,
                        origin: con.origin(),
                        orig_id: Some(cid),
                        shadow_of_indicator: None,
                    });
                }
                problem::constraint::ConstraintKind::Indicator(ind) => {
                    terms_seen = terms_seen.saturating_add(ind.terms().len().saturating_add(1));
                    let terms = super::canonicalize_terms(ind.terms())?;
                    let (lo, hi) = ind.range().bounds();
                    let lit_slot = u32::try_from(ind.literal().slot())
                        .map_err(|_| record::PresolveError::ArithmeticOverflow)?;
                    let i_idx = indicators.len();
                    if let Some(list) = ind_lit_inc.get_mut(lit_slot as usize) {
                        list.push(i_idx);
                    }
                    for &(slot, _) in &terms {
                        if let Some(list) = ind_pay_inc.get_mut(slot as usize) {
                            list.push(i_idx);
                        }
                    }
                    indicators.push(super::WorkingIndicator {
                        literal: lit_slot,
                        active_on: ind.active_on(),
                        mode: ind.mode(),
                        terms,
                        lower: lo.map(i128::from),
                        upper: hi.map(i128::from),
                        live: true,
                        guard,
                        origin: con.origin(),
                        orig_id: Some(cid),
                        shadow_row: None,
                    });
                }
                problem::constraint::ConstraintKind::Cardinality(card) => {
                    terms_seen = terms_seen.saturating_add(card.columns().len());
                    let mut cols = Vec::with_capacity(card.columns().len());
                    for c in card.columns() {
                        cols.push(
                            u32::try_from(c.slot())
                                .map_err(|_| record::PresolveError::ArithmeticOverflow)?,
                        );
                    }
                    cols.sort_unstable();
                    if cols.windows(2).any(|pair| matches!(pair, [a, b] if a == b)) {
                        return Err(record::PresolveError::Invariant(invariant::Error::new(
                            &"working::build::duplicate_cardinality_column",
                        )));
                    }
                    let k_idx = cardinalities.len();
                    for &slot in &cols {
                        if let Some(list) = card_inc.get_mut(slot as usize) {
                            list.push(k_idx);
                        }
                    }
                    cardinalities.push(super::WorkingCardinality {
                        columns: cols,
                        sense: card.sense(),
                        rhs: card.rhs(),
                        live: true,
                        guard,
                        origin: con.origin(),
                        orig_id: Some(cid),
                    });
                }
                _ => {
                    return Err(record::PresolveError::Invariant(invariant::Error::new(
                        &"working::build::unsupported_constraint_kind",
                    )));
                }
            }
        }

        let mut objectives = Vec::with_capacity(problem.objectives().objectives().len());
        for obj in problem.objectives().objectives() {
            terms_seen = terms_seen.saturating_add(obj.terms().len());
            let mut terms = BTreeMap::new();
            for &(col, coeff) in obj.terms() {
                if coeff == 0 {
                    continue;
                }
                let Ok(slot) = u32::try_from(col.slot()) else {
                    return Err(record::PresolveError::ArithmeticOverflow);
                };
                let e = terms.entry(slot).or_insert(0_i128);
                *e = (*e)
                    .checked_add(i128::from(coeff))
                    .ok_or(record::PresolveError::ArithmeticOverflow)?;
            }
            terms.retain(|_, v| *v != 0);
            objectives.push(super::WorkingObjective { terms, constant: 0 });
        }

        let dirty_rows: VecDeque<usize> = (0..rows.len()).collect();
        let row_in_queue = vec![true; rows.len()];
        let dirty_cols: Vec<usize> = (0..num_cols).collect();
        let col_in_queue = vec![true; num_cols];

        // One op per column, per constraint, and per source term (linear, indicator,
        // cardinality, and objective) swept while building the working tables.
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(
                num_cols
                    .saturating_add(num_cons)
                    .saturating_add(terms_seen)
                    .max(1),
            )
            .unwrap_or(u64::MAX),
        );

        let mut live_nnz = 0_usize;
        for r in &rows {
            if r.live {
                live_nnz = live_nnz.saturating_add(r.terms.len());
            }
        }
        for i in &indicators {
            if i.live {
                live_nnz = live_nnz.saturating_add(i.terms.len().saturating_add(1));
            }
        }
        for c in &cardinalities {
            if c.live {
                live_nnz = live_nnz.saturating_add(c.columns.len());
            }
        }

        let mut ws = Self {
            cols: super::ColumnStore {
                num_orig_cols: num_cols,
                boxes: super::Tracked::new(boxes),
                opens: super::Tracked::new(opens),
                kinds: super::Tracked::new(kinds),
                eliminated: super::Tracked::new(vec![false; num_cols]),
                col_guards: super::Tracked::new(col_guards),
                locks: vec![kernel::structure::LockCounts::default(); num_cols],
                level_cols: super::Tracked::new(level_cols),
            },
            inc: super::IncidenceIndex {
                row_inc,
                ind_lit_inc,
                ind_pay_inc,
                card_inc,
            },
            form: super::FormulationStore {
                num_orig_constraints: num_cons,
                rows: super::Tracked::new(rows),
                indicators: super::Tracked::new(indicators),
                cardinalities: super::Tracked::new(cardinalities),
                objectives: super::Tracked::new(objectives),
                orig_row_map,
                synthetic_row_map: index::Vec::new(),
                row_to_synthetic: BTreeMap::new(),
                live_nnz,
                sides_revision: 0,
            },
            xform: super::TransformLog::with_fixings(col_fixings),
            log: super::ReductionLog::default(),
            dirty: super::DirtyQueues {
                dirty_rows,
                row_in_queue,
                dirty_cols,
                col_in_queue,
                binary_dirty: true,
            },
            cliques: super::CliqueGuardSet {
                weakened_rows: super::Tracked::new(BTreeSet::new()),
                backing_rows: super::Tracked::new(BTreeSet::new()),
            },
        };
        ws.recompute_locks(problem, clock);
        Ok(ws)
    }
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem};

    use super::super::super::{record, working};

    #[test]
    fn from_problem_rejects_duplicate_cardinality_columns() {
        let tag = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
        let col = problem::column::Column::new(
            domain::Bounds::new(0, 1).expect("binary bounds"),
            problem::column::Integrality::Integer,
        );
        let c0 = problem::column::Id::new(0);
        let con = problem::constraint::Constraint::cardinality(
            problem::constraint::CardinalityConstraint::new(
                vec![c0, c0],
                problem::constraint::CardinalitySense::AtMost,
                1,
            ),
            tag,
        );
        let prob = problem::Problem::new(
            problem::column::Columns::new(vec![col]),
            problem::constraint::Constraints::new(vec![con]),
            problem::objective::Objectives::new(
                vec![problem::objective::Objective::new(vec![(c0, 1)])],
                Vec::new(),
            ),
            problem::metadata::TieOrder::new(Vec::new()),
            problem::metadata::PriorityOrder::new(vec![None], None),
            problem::metadata::Annotations::new(Vec::new()),
        );
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let err = working::Working::from_problem(&prob, None, &mut clk)
            .err()
            .expect("expected invariant error");
        assert!(
            matches!(&err, record::PresolveError::Invariant(inner) if inner.at() == "working::build::duplicate_cardinality_column"),
            "unexpected error: {err:?}"
        );
    }
}
