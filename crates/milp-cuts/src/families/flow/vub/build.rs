//! Variable upper/lower bound index construction over implications, derived VLBs, and VUB tables.

use std::collections::BTreeMap;
use std::iter;

use milp_core::domain;
use milp_core::problem::column;
use milp_core::space::validity;
use milp_model::kernel::{cut_proof, structure};

use crate::{env as separate, vub};

type ColPremises = Vec<(cut_proof::ColumnPremise, i128)>;
type RawBoundMap = BTreeMap<(column::Id, structure::BinaryLiteral), super::VarBoundLink>;

impl super::VarBoundsIndex {
    pub(super) fn build_inner(
        env: &separate::SeparationEnv<'_>,
        bases: separate::BaseSlices<'_>,
        work: &mut u64,
    ) -> Option<Self> {
        let mut raw: RawBoundMap = BTreeMap::new();
        let build_budget = three_fifths(env.control.budget);

        // 1. Structure binary-to-bound implications first (reserving >= 50% of build budget)
        //    so probing-derived disaggregated VUBs/VLBs are never starved by large base scans.
        index_implications(env, bases, three_fifths(build_budget), work, &mut raw)?;

        let mut derived_slot = None;
        let env = &env.ensure_derived_vubs(
            bases,
            vub::ensure::ImplicationSeeding::Skip,
            build_budget,
            work,
            &mut derived_slot,
        )?;

        // 2. Read pre-indexed derived VLBs using borrowed premise slices.
        index_derived_vlbs(env, build_budget, work, &mut raw)?;

        // 3. Structure and derived VUB entries (`var <= factor * bin + offset`).
        index_vubs(env, build_budget, work, &mut raw)?;

        Some(build_flat_index(raw, env.model.problem.columns().len()))
    }
}

fn three_fifths(budget: u64) -> u64 {
    u64::try_from(u128::from(budget) * 3 / 5)
        .unwrap_or(u64::MAX)
        .max(1)
}

/// Indexes the implications of the structure, or returns `None` once cancelled.
fn index_implications(
    env: &separate::SeparationEnv<'_>,
    bases: separate::BaseSlices<'_>,
    budget: u64,
    work: &mut u64,
    raw: &mut RawBoundMap,
) -> Option<()> {
    // Initialize support lookup lazily only when an implication edge carries a support row.
    let mut base_lookup: Option<separate::SupportBaseLookup<'_>> = None;
    let mut cols_buf: ColPremises = Vec::new();
    for (idx, edge) in env.model.structure.implications.edges().iter().enumerate() {
        if env.is_cancelled() {
            return None;
        }
        if *work >= budget {
            break;
        }
        if idx.is_multiple_of(16) {
            *work = work.saturating_add(1);
        }
        let Some(rec) = read_implication(edge, env) else {
            continue;
        };
        let lookup = edge.support.is_some().then(|| {
            &*base_lookup.get_or_insert_with(|| {
                separate::SupportBaseLookup::new(env.model.problem.constraints().len(), bases)
            })
        });
        let Some((rows, scope)) =
            separate::implication_rows(env, lookup, edge.support, rec.lit, rec.scope)
        else {
            continue;
        };
        rec.push_premises(env, &mut cols_buf);
        let record = super::BoundRecord {
            col: edge.implied.column,
            lit: rec.lit,
            lo: i128::from(rec.lo),
            hi: i128::from(rec.hi),
            scope,
            rows: &rows,
            cols: &mut cols_buf,
        };
        super::record_bound(raw, env, record, edge.implied.side);
    }

    Some(())
}

/// Implication that tightens one bound of its implied column while a binary is on or off.
struct ImpliedBound {
    trigger: column::Id,
    trigger_one: bool,
    /// Literal that is on while the column keeps its plain bound (upper) or gains the implied one
    /// (lower).
    lit: structure::BinaryLiteral,
    lo: i64,
    hi: i64,
    /// Plain relaxation bound that holds when the implication does not fire.
    plain: cut_proof::ColumnPremise,
    scope: validity::Validity,
}

fn read_implication(
    edge: &structure::ImplicationEdge,
    env: &separate::SeparationEnv<'_>,
) -> Option<ImpliedBound> {
    let implied = edge.implied;
    if edge.trigger.column == implied.column
        || !env.is_active(edge.validity)
        || !env.is_binary(edge.trigger.column)
        || (edge.support.is_none() && env.is_certified_vipr())
    {
        return None;
    }
    let (trigger, trigger_one) = separate::edge_implied_binary_trigger(edge)?;
    let sides = env.relaxation.col_sides.get(implied.column.slot())?;
    let polarity = if trigger_one {
        structure::BinaryPolarity::One
    } else {
        structure::BinaryPolarity::Zero
    };
    let (polarity, bound, lo, hi) = match implied.side {
        domain::Side::Upper => {
            let hi = sides.exact_upper()?;
            (polarity.negated(), hi, implied.value, hi)
        }
        domain::Side::Lower => {
            let lo = sides.exact_lower()?;
            (polarity, lo, lo, implied.value)
        }
    };
    if lo >= hi {
        return None;
    }
    let mut scope = env.join_scope_unless_binary(edge.validity, iter::once(trigger))?;
    if !separate::column_bound_is_global(env.model.problem, implied.column, implied.side, bound) {
        scope = env.join_scope(scope)?;
    }

    Some(ImpliedBound {
        trigger,
        trigger_one,
        lit: structure::BinaryLiteral::new(trigger, polarity),
        lo,
        hi,
        plain: cut_proof::ColumnPremise::new(implied.column, implied.side, bound),
        scope,
    })
}

impl ImpliedBound {
    fn push_premises(&self, env: &separate::SeparationEnv<'_>, out: &mut ColPremises) {
        out.clear();
        separate::push_local_binary_premises(
            env.model.problem,
            self.trigger,
            self.trigger_one,
            1,
            out,
        );
        out.push((self.plain, 1));
    }
}

/// Indexes the derived variable lower bounds, or returns `None` once cancelled.
fn index_derived_vlbs(
    env: &separate::SeparationEnv<'_>,
    budget: u64,
    work: &mut u64,
    raw: &mut RawBoundMap,
) -> Option<()> {
    let (Some(table), Some(derived)) = (env.vlbs(), env.derived_vubs()) else {
        return Some(());
    };
    let mut cols_buf: ColPremises = Vec::new();
    let mut charged = 0_usize;
    for vlb in vub::iter_all_vubs(env.model.problem, table) {
        if env.is_cancelled() {
            return None;
        }
        if *work >= budget {
            break;
        }
        let Some((lit, lo, hi)) = usable_interval(env, vlb) else {
            continue;
        };
        let is_dominated = raw
            .get(&(vlb.variable, lit))
            .and_then(|link| link.vlb)
            .is_some_and(|(prev_0, prev_1)| prev_0 >= lo && prev_1 >= hi);
        if is_dominated {
            continue;
        }
        let Some((rows, row_val)) = derived
            .lookup_vlb(*vlb)
            .filter(|(rows, _)| !rows.is_empty())
        else {
            continue;
        };
        if charged.is_multiple_of(16) {
            *work = work.saturating_add(1);
        }
        charged = charged.saturating_add(1);
        let Some(scope) =
            prepare_entry_scope(env, vlb, Some(row_val), vlb.factor > 0, &mut cols_buf)
        else {
            continue;
        };
        super::record_vlb(
            raw,
            env,
            super::BoundRecord {
                col: vlb.variable,
                lit,
                lo,
                hi,
                scope,
                rows,
                cols: &mut cols_buf,
            },
        );
    }

    Some(())
}

/// Indexes the variable upper bounds, or returns `None` once cancelled.
fn index_vubs(
    env: &separate::SeparationEnv<'_>,
    budget: u64,
    work: &mut u64,
    raw: &mut RawBoundMap,
) -> Option<()> {
    let mut cols_buf: ColPremises = Vec::new();
    for (idx, vub) in vub::iter_all_vubs(env.model.problem, env.vubs()).enumerate() {
        if env.is_cancelled() {
            return None;
        }
        if *work >= budget {
            break;
        }
        if idx.is_multiple_of(8) {
            *work = work.saturating_add(1);
        }
        let Some((lit, lo, hi)) = usable_interval(env, vub) else {
            continue;
        };
        let is_dominated = raw
            .get(&(vub.variable, lit))
            .and_then(|link| link.vub)
            .is_some_and(|(prev_0, prev_1)| prev_0 <= lo && prev_1 <= hi);
        if is_dominated {
            continue;
        }
        let premise = env
            .derived_vubs()
            .and_then(|derived| derived.lookup(*vub))
            .filter(|(rows, _)| !rows.is_empty());
        if premise.is_none() && env.is_certified_vipr() {
            continue;
        }
        let row_val = premise.map(|(_, row_val)| row_val);
        let Some(scope) = prepare_entry_scope(env, vub, row_val, vub.factor < 0, &mut cols_buf)
        else {
            continue;
        };
        super::record_vub(
            raw,
            env,
            super::BoundRecord {
                col: vub.variable,
                lit,
                lo,
                hi,
                scope,
                rows: premise.map_or(&[], |(rows, _)| rows),
                cols: &mut cols_buf,
            },
        );
    }

    Some(())
}

/// Literal form of a table entry that is active here and controlled by another, binary column.
fn usable_interval(
    env: &separate::SeparationEnv<'_>,
    entry: &structure::VubEntry,
) -> Option<(structure::BinaryLiteral, i128, i128)> {
    if !env.is_active(entry.validity) || !env.is_binary(entry.binary) {
        return None;
    }
    vub::literal_interval(entry).filter(|(lit, _, _)| lit.column != entry.variable)
}

/// Replaces `cols_buf` with the premises of the controlling binary and returns the validity of the
/// bound, joined with `row_val` when rows prove it.
fn prepare_entry_scope(
    env: &separate::SeparationEnv<'_>,
    entry: &structure::VubEntry,
    row_val: Option<validity::Validity>,
    need_upper_one: bool,
    cols_buf: &mut ColPremises,
) -> Option<validity::Validity> {
    cols_buf.clear();
    let scope = env.join_scope_unless_binary(entry.validity, iter::once(entry.binary))?;
    separate::push_local_binary_premises(
        env.model.problem,
        entry.binary,
        need_upper_one,
        entry.factor.abs(),
        cols_buf,
    );
    match row_val {
        Some(row_val) => separate::join_validity(scope, row_val, env.scope.lineage),
        None => Some(scope),
    }
}

fn build_flat_index(raw: RawBoundMap, num_cols: usize) -> super::VarBoundsIndex {
    if raw.is_empty() {
        return super::VarBoundsIndex::default();
    }
    let mut links = Vec::with_capacity(raw.len());
    let mut sparse: Vec<(column::Id, usize, usize)> = Vec::new();
    for ((col, _), link) in raw {
        let pos = links.len();
        links.push(link);
        match sparse.last_mut() {
            Some((last_col, _, end)) if *last_col == col => {
                *end = pos.saturating_add(1);
            }
            _ => sparse.push((col, pos, pos.saturating_add(1))),
        }
    }
    let use_dense = num_cols <= sparse.len().saturating_mul(16).max(256)
        && sparse.iter().all(|&(c, _, _)| c.slot() < num_cols);
    let spans = if use_dense {
        let mut dense = vec![(0_usize, 0_usize); num_cols];
        for (col, start, end) in sparse {
            if let Some(slot) = dense.get_mut(col.slot()) {
                *slot = (start, end);
            }
        }
        super::SpanIndex::Dense(dense)
    } else {
        super::SpanIndex::Sparse(sparse)
    };
    super::VarBoundsIndex { links, spans }
}
