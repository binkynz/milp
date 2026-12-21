//! Construction of [`Working`] from a canonical [`problem::Problem`].

use std::collections::{BTreeMap, BTreeSet};

use milp_core::{clock, problem, space};
use milp_model::kernel;

use super::super::{math, record};
use super::{
    CliqueGuardSet, ColumnStore, DirtyQueues, FormulationStore, Guard, IncidenceIndex,
    ReductionLog, TransformLog, Working, WorkingCardinality, WorkingIndicator, WorkingObjective,
    WorkingRow, canonicalize_terms,
};

impl Working {
    /// Initializes [`Working`] from `problem` and optional `hold_lowering` guard support.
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

        let mut col_guards = vec![Guard::Open; num_cols];
        let mut protected_cons = vec![false; num_cons];

        for fam in problem.families().iter() {
            for &c in fam.support().iter().chain(fam.owned().iter()) {
                if let Some(g) = col_guards.get_mut(c.slot()) {
                    *g = Guard::Protected;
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
                        *g = Guard::Protected;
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
                Guard::Protected
            } else {
                Guard::Open
            };
            match con.kind() {
                problem::constraint::ConstraintKind::Linear(row) => {
                    terms_seen = terms_seen.saturating_add(row.terms().len());
                    let terms = canonicalize_terms(row.terms())?;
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
                    rows.push(WorkingRow {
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
                    let terms = canonicalize_terms(ind.terms())?;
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
                    indicators.push(WorkingIndicator {
                        literal: lit_slot,
                        active_on: ind.active_on(),
                        mode: ind.mode(),
                        terms,
                        lower: lo.map(i128::from),
                        upper: hi.map(i128::from),
                        live: true,
                        origin: con.origin(),
                        orig_id: Some(cid),
                        shadow_row: None,
                    });
                }
                problem::constraint::ConstraintKind::Cardinality(card) => {
                    terms_seen = terms_seen.saturating_add(card.columns().len());
                    let mut cols: Vec<u32> = card
                        .columns()
                        .iter()
                        .filter_map(|c| u32::try_from(c.slot()).ok())
                        .collect();
                    cols.sort_unstable();
                    cols.dedup();
                    let k_idx = cardinalities.len();
                    for &slot in &cols {
                        if let Some(list) = card_inc.get_mut(slot as usize) {
                            list.push(k_idx);
                        }
                    }
                    cardinalities.push(WorkingCardinality {
                        columns: cols,
                        sense: card.sense(),
                        rhs: card.rhs(),
                        live: true,
                        origin: con.origin(),
                        orig_id: Some(cid),
                    });
                }
                _ => {}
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
            objectives.push(WorkingObjective { terms, constant: 0 });
        }

        let dirty_rows: Vec<usize> = (0..rows.len()).collect();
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
            cols: ColumnStore {
                num_orig_cols: num_cols,
                boxes,
                opens,
                kinds,
                eliminated: vec![false; num_cols],
                col_guards,
                locks: vec![kernel::structure::LockCounts::default(); num_cols],
                level_cols,
            },
            inc: IncidenceIndex {
                row_inc,
                ind_lit_inc,
                ind_pay_inc,
                card_inc,
            },
            form: FormulationStore {
                num_orig_constraints: num_cons,
                rows,
                indicators,
                cardinalities,
                objectives,
                orig_row_map,
                synthetic_row_map: Vec::new(),
                row_to_synthetic: BTreeMap::new(),
                live_nnz,
            },
            xform: TransformLog::with_fixings(col_fixings),
            log: ReductionLog::default(),
            dirty: DirtyQueues {
                dirty_rows,
                row_in_queue,
                dirty_cols,
                col_in_queue,
                binary_dirty: true,
            },
            cliques: CliqueGuardSet {
                weakened_rows: BTreeSet::new(),
                backing_rows: BTreeSet::new(),
            },
        };
        ws.recompute_locks(problem, clock);
        Ok(ws)
    }
}
