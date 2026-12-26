//! Construction of [`super::Working`] from a canonical [`problem::Problem`].

use std::collections::{BTreeMap, BTreeSet};

use milp_core::{clock, index, invariant, problem, space};
use milp_model::kernel;

use super::super::{math, record};

/// Column guards and the constraints reductions must leave alone.
struct Protection {
    col_guards: Vec<super::Guard>,
    protected_cons: Vec<bool>,
}

impl Protection {
    /// Protects lazy families, the hold's support, and the rows that pin objective levels.
    fn collect(
        problem: &problem::Problem,
        hold_lowering: Option<&dyn space::hold::HoldLowering>,
    ) -> Self {
        let mut protection = Self {
            col_guards: vec![super::Guard::Open; problem.columns().len()],
            protected_cons: vec![false; problem.constraints().len()],
        };
        for fam in problem.families().iter() {
            for &c in fam.support().iter().chain(fam.owned().iter()) {
                protection.protect_column(c);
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
                    protection.protect_column(c);
                }
                for con in cons {
                    protection.protect_constraint(con);
                }
            }
        }
        for (_, lvl) in problem.objectives().levels() {
            if let Some(con) = lvl.row() {
                protection.protect_constraint(con);
            }
        }
        protection
    }

    fn protect_column(&mut self, column: problem::column::Id) {
        if let Some(guard) = self.col_guards.get_mut(column.slot()) {
            *guard = super::Guard::Protected;
        }
    }

    fn protect_constraint(&mut self, constraint: problem::constraint::Id) {
        if let Some(flag) = self.protected_cons.get_mut(constraint.slot()) {
            *flag = true;
        }
    }

    fn constraint_guard(&self, constraint: problem::constraint::Id) -> super::Guard {
        if self
            .protected_cons
            .get(constraint.slot())
            .copied()
            .unwrap_or(false)
        {
            super::Guard::Protected
        } else {
            super::Guard::Open
        }
    }
}

/// Origin, id, and guard shared by every kind of constraint.
#[derive(Clone, Copy)]
struct Header {
    id: problem::constraint::Id,
    origin: problem::constraint::Origin,
    guard: super::Guard,
}

/// Working constraints and their column incidence, filled in constraint order.
struct ConstraintTables {
    rows: Vec<super::WorkingRow>,
    indicators: Vec<super::WorkingIndicator>,
    cardinalities: Vec<super::WorkingCardinality>,
    orig_row_map: Vec<Option<usize>>,
    inc: super::IncidenceIndex,
    /// Source terms swept, zero and duplicate ones included.
    terms_seen: usize,
}

/// Appends constraint `index` to the incidence list of every column in `slots`.
fn index_columns(inc: &mut [Vec<usize>], slots: impl IntoIterator<Item = u32>, index: usize) {
    for slot in slots {
        if let Some(list) = inc.get_mut(slot as usize) {
            list.push(index);
        }
    }
}

fn column_slot(column: problem::column::Id) -> Result<u32, record::PresolveError> {
    u32::try_from(column.slot()).map_err(|_| record::PresolveError::ArithmeticOverflow)
}

impl ConstraintTables {
    fn load(
        problem: &problem::Problem,
        protection: &Protection,
    ) -> Result<Self, record::PresolveError> {
        let empty = || vec![Vec::new(); problem.columns().len()];
        let mut tables = Self {
            rows: Vec::new(),
            indicators: Vec::new(),
            cardinalities: Vec::new(),
            orig_row_map: vec![None; problem.constraints().len()],
            inc: super::IncidenceIndex {
                row_inc: empty(),
                ind_lit_inc: empty(),
                ind_pay_inc: empty(),
                card_inc: empty(),
            },
            terms_seen: 0,
        };
        for (id, con) in problem.constraints().iter() {
            let header = Header {
                id,
                origin: con.origin(),
                guard: protection.constraint_guard(id),
            };
            match con.kind() {
                problem::constraint::ConstraintKind::Linear(row) => {
                    tables.push_row(row, header)?;
                }
                problem::constraint::ConstraintKind::Indicator(ind) => {
                    tables.push_indicator(ind, header)?;
                }
                problem::constraint::ConstraintKind::Cardinality(card) => {
                    tables.push_cardinality(card, header)?;
                }
                _ => {
                    return Err(record::PresolveError::Invariant(invariant::Error::new(
                        &"working::build::unsupported_constraint_kind",
                    )));
                }
            }
        }
        Ok(tables)
    }

    fn push_row(
        &mut self,
        row: &problem::constraint::LinearConstraint,
        header: Header,
    ) -> Result<(), record::PresolveError> {
        self.terms_seen = self.terms_seen.saturating_add(row.terms().len());
        let terms = super::canonicalize_terms(row.terms())?;
        let (lo, hi) = row.range().bounds();
        let r_idx = self.rows.len();
        index_columns(&mut self.inc.row_inc, terms.iter().map(|t| t.0), r_idx);
        if let Some(m) = self.orig_row_map.get_mut(header.id.slot()) {
            *m = Some(r_idx);
        }
        self.rows.push(super::WorkingRow {
            terms,
            lower: lo.map(i128::from),
            upper: hi.map(i128::from),
            live: true,
            guard: header.guard,
            origin: header.origin,
            orig_id: Some(header.id),
            shadow_of_indicator: None,
        });
        Ok(())
    }

    fn push_indicator(
        &mut self,
        ind: &problem::constraint::IndicatorConstraint,
        header: Header,
    ) -> Result<(), record::PresolveError> {
        self.terms_seen = self
            .terms_seen
            .saturating_add(ind.terms().len().saturating_add(1));
        let terms = super::canonicalize_terms(ind.terms())?;
        let (lo, hi) = ind.range().bounds();
        let literal = column_slot(ind.literal())?;
        let i_idx = self.indicators.len();
        index_columns(&mut self.inc.ind_lit_inc, [literal], i_idx);
        index_columns(&mut self.inc.ind_pay_inc, terms.iter().map(|t| t.0), i_idx);
        self.indicators.push(super::WorkingIndicator {
            literal,
            active_on: ind.active_on(),
            mode: ind.mode(),
            terms,
            lower: lo.map(i128::from),
            upper: hi.map(i128::from),
            live: true,
            guard: header.guard,
            origin: header.origin,
            orig_id: Some(header.id),
            shadow_row: None,
        });
        Ok(())
    }

    fn push_cardinality(
        &mut self,
        card: &problem::constraint::CardinalityConstraint,
        header: Header,
    ) -> Result<(), record::PresolveError> {
        self.terms_seen = self.terms_seen.saturating_add(card.columns().len());
        let mut columns = Vec::with_capacity(card.columns().len());
        for &c in card.columns() {
            columns.push(column_slot(c)?);
        }
        columns.sort_unstable();
        if columns
            .windows(2)
            .any(|pair| matches!(pair, [a, b] if a == b))
        {
            return Err(record::PresolveError::Invariant(invariant::Error::new(
                &"working::build::duplicate_cardinality_column",
            )));
        }
        let k_idx = self.cardinalities.len();
        index_columns(&mut self.inc.card_inc, columns.iter().copied(), k_idx);
        self.cardinalities.push(super::WorkingCardinality {
            columns,
            sense: card.sense(),
            rhs: card.rhs(),
            live: true,
            guard: header.guard,
            origin: header.origin,
            orig_id: Some(header.id),
        });
        Ok(())
    }
}

/// Collects objective terms per column, adding their source term count to `terms_seen`.
fn load_objectives(
    problem: &problem::Problem,
    terms_seen: &mut usize,
) -> Result<Vec<super::WorkingObjective>, record::PresolveError> {
    let mut objectives = Vec::with_capacity(problem.objectives().objectives().len());
    for obj in problem.objectives().objectives() {
        *terms_seen = terms_seen.saturating_add(obj.terms().len());
        let mut terms = BTreeMap::new();
        for &(col, coeff) in obj.terms() {
            if coeff == 0 {
                continue;
            }
            let e = terms.entry(column_slot(col)?).or_insert(0_i128);
            *e = (*e)
                .checked_add(i128::from(coeff))
                .ok_or(record::PresolveError::ArithmeticOverflow)?;
        }
        terms.retain(|_, v| *v != 0);
        objectives.push(super::WorkingObjective { terms, constant: 0 });
    }
    Ok(objectives)
}

/// Loads column domains and kinds, and the fixing reason of columns fixed from the start.
fn load_columns(
    problem: &problem::Problem,
    col_guards: Vec<super::Guard>,
) -> (super::ColumnStore, Vec<Option<record::Fixing>>) {
    let num_cols = problem.columns().len();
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
    let mut level_cols = vec![false; num_cols];
    for entry in problem.tie().entries() {
        if let Some(flag) = level_cols.get_mut(entry.column().slot()) {
            *flag = true;
        }
    }
    let cols = super::ColumnStore {
        num_orig_cols: num_cols,
        boxes: super::Tracked::new(boxes),
        opens: super::Tracked::new(opens),
        kinds: super::Tracked::new(kinds),
        eliminated: super::Tracked::new(vec![false; num_cols]),
        col_guards: super::Tracked::new(col_guards),
        locks: vec![kernel::structure::LockCounts::default(); num_cols],
        level_cols: super::Tracked::new(level_cols),
    };
    (cols, col_fixings)
}

impl super::Working {
    /// Initializes [`super::Working`] from `problem` and optional `hold_lowering` guard support.
    pub fn from_problem(
        problem: &problem::Problem,
        hold_lowering: Option<&dyn space::hold::HoldLowering>,
        clock: &mut clock::DetClock,
    ) -> Result<Self, record::PresolveError> {
        let protection = Protection::collect(problem, hold_lowering);
        let ConstraintTables {
            rows,
            indicators,
            cardinalities,
            orig_row_map,
            inc,
            mut terms_seen,
        } = ConstraintTables::load(problem, &protection)?;
        let objectives = load_objectives(problem, &mut terms_seen)?;
        let (cols, col_fixings) = load_columns(problem, protection.col_guards);
        let num_cols = cols.num_orig_cols;
        let num_cons = orig_row_map.len();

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

        let dirty = super::DirtyQueues {
            dirty_rows: (0..rows.len()).collect(),
            row_in_queue: vec![true; rows.len()],
            dirty_cols: (0..num_cols).collect(),
            col_in_queue: vec![true; num_cols],
            binary_dirty: true,
        };
        let mut ws = Self {
            cols,
            inc,
            form: super::FormulationStore {
                num_orig_constraints: num_cons,
                rows: super::Tracked::new(rows),
                indicators: super::Tracked::new(indicators),
                cardinalities: super::Tracked::new(cardinalities),
                objectives: super::Tracked::new(objectives),
                orig_row_map,
                synthetic_row_map: index::Vec::new(),
                row_to_synthetic: BTreeMap::new(),
                live_nnz: 0,
                sides_revision: 0,
            },
            xform: super::TransformLog::with_fixings(col_fixings),
            log: super::ReductionLog::default(),
            dirty,
            cliques: super::CliqueGuardSet {
                weakened_rows: super::Tracked::new(BTreeSet::new()),
                backing_rows: super::Tracked::new(BTreeSet::new()),
            },
        };
        ws.form.live_nnz = ws.compute_live_nnz();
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
