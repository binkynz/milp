//! Variable upper/lower bound index construction over implications, derived VLBs, and VUB tables.

use std::collections::BTreeMap;

use milp_core::domain;
use milp_core::problem::{column, constraint};
use milp_core::space::validity;
use milp_model::kernel::{cut_proof, structure};

use crate::env as separate;

type RawBoundMap = BTreeMap<(column::Id, structure::BinaryLiteral), super::VarBoundLink>;

impl super::VarBoundsIndex {
    pub(super) fn build_inner(
        env: &separate::SeparationEnv<'_>,
        bases: &[separate::BaseInequality],
        work: &mut u64,
    ) -> Option<Self> {
        let mut raw: RawBoundMap = BTreeMap::new();
        let build_budget = u64::try_from(u128::from(env.control.budget) * 3 / 5)
            .unwrap_or(u64::MAX)
            .max(1);
        let imp_edges = env.model.structure.implications.edges();
        let imp_budget = if !imp_edges.is_empty() {
            u64::try_from(u128::from(build_budget) * 3 / 5)
                .unwrap_or(u64::MAX)
                .max(1)
        } else {
            0
        };
        // Initialize support lookup lazily only when an implication edge carries a support row.
        let mut base_lookup: Option<separate::SupportBaseLookup<'_>> = None;
        let mut cols_buf: Vec<(cut_proof::ColumnPremise, i128)> = Vec::new();
        let is_vipr = env.is_certified_vipr();

        // 1. Structure binary-to-bound implications first (reserving >= 50% of build budget)
        //    so probing-derived disaggregated VUBs/VLBs are never starved by large base scans.
        for (idx, edge) in imp_edges.iter().enumerate() {
            if env.is_cancelled() {
                return None;
            }
            if *work >= imp_budget {
                break;
            }
            if idx.is_multiple_of(16) {
                *work = work.saturating_add(1);
            }
            index_implication_edge(
                edge,
                env,
                bases,
                is_vipr,
                &mut base_lookup,
                &mut cols_buf,
                &mut raw,
            );
        }

        let mut local_derived: Option<crate::vub::DerivedVubIndex> = None;
        if env.vlbs().is_none() {
            let mut built = crate::vub::DerivedVubIndex::from_bases_budgeted(
                env.model.problem,
                env.relaxation.col_sides,
                env.scope,
                bases,
                crate::vub::derive::DerivedWorkMeter::new(build_budget, work, env.control.cancel),
            )?;
            built.merge_vub_table_budgeted(
                env.model.problem,
                &env.model.structure.vubs,
                build_budget,
                work,
                env.control.cancel,
            )?;
            local_derived = Some(built);
        }
        let eff_env = match local_derived.as_ref() {
            Some(idx) => env.with_derived_vubs(idx),
            None => *env,
        };
        let env = &eff_env;

        // 2. Read pre-indexed derived VLBs using borrowed premise slices.
        if let (Some(vlb_table), Some(derived)) = (env.vlbs(), env.derived_vubs()) {
            let mut vlb_charged = 0_usize;
            for vlb in crate::vub::iter_all_vubs(env.model.problem, vlb_table) {
                if env.is_cancelled() {
                    return None;
                }
                if *work >= build_budget {
                    break;
                }
                if !structure::is_valid_at(vlb.validity, env.scope.level, env.scope.lineage)
                    || !separate::is_binary_column(
                        env.model.problem,
                        env.relaxation.col_sides,
                        vlb.binary,
                    )
                {
                    continue;
                }
                let Some((lit, lo, hi)) = vub_interval(vlb) else {
                    continue;
                };
                if hi <= lo || vlb.variable == lit.column {
                    continue;
                }
                if let Some(existing) = raw.get(&(vlb.variable, lit))
                    && let Some((prev_0, prev_1)) = existing.vlb
                    && prev_0 >= lo
                    && prev_1 >= hi
                {
                    continue;
                }
                let Some((rows, row_val)) = derived.lookup_vlb(*vlb) else {
                    continue;
                };
                if rows.is_empty() {
                    continue;
                }
                if vlb_charged.is_multiple_of(16) {
                    *work = work.saturating_add(1);
                }
                vlb_charged = vlb_charged.saturating_add(1);
                let Some(scope) =
                    prepare_vub_scope(env, vlb, row_val, vlb.factor > 0, &mut cols_buf)
                else {
                    continue;
                };
                super::record_vlb(
                    &mut raw,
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
        }

        // 3. Structure and derived VUB entries (`var <= factor * bin + offset`).
        for (idx, vub) in crate::vub::iter_all_vubs(env.model.problem, env.vubs()).enumerate() {
            if env.is_cancelled() {
                return None;
            }
            if *work >= build_budget {
                break;
            }
            if idx.is_multiple_of(8) {
                *work = work.saturating_add(1);
            }
            if !structure::is_valid_at(vub.validity, env.scope.level, env.scope.lineage)
                || !separate::is_binary_column(
                    env.model.problem,
                    env.relaxation.col_sides,
                    vub.binary,
                )
            {
                continue;
            }
            let Some((lit, lo, hi)) = vub_interval(vub) else {
                continue;
            };
            if hi <= lo || vub.variable == lit.column {
                continue;
            }
            if let Some(existing) = raw.get(&(vub.variable, lit))
                && let Some((prev_0, prev_1)) = existing.vub
                && prev_0 <= lo
                && prev_1 <= hi
            {
                continue;
            }
            cols_buf.clear();
            let mut scope = vub.validity;
            if !separate::is_global_binary_column(env.model.problem, vub.binary) {
                let Some(joined) =
                    separate::join_validity(scope, env.scope.validity, env.scope.lineage)
                else {
                    continue;
                };
                scope = joined;
                separate::push_local_binary_premises(
                    env.model.problem,
                    vub.binary,
                    vub.factor < 0,
                    vub.factor.abs(),
                    &mut cols_buf,
                );
            }
            let (rows, row_val): (&[(cut_proof::RowPremise, i128)], validity::Validity) =
                match env.derived_vubs().and_then(|d| d.lookup(*vub)) {
                    Some((rows, row_val)) if !rows.is_empty() => (rows, row_val),
                    _ if !is_vipr => (&[], scope),
                    _ => continue,
                };
            let Some(scope) = separate::join_validity(scope, row_val, env.scope.lineage) else {
                continue;
            };
            super::record_vub(
                &mut raw,
                env,
                super::BoundRecord {
                    col: vub.variable,
                    lit,
                    lo,
                    hi,
                    scope,
                    rows,
                    cols: &mut cols_buf,
                },
            );
        }

        Some(build_flat_index(raw, env.model.problem.columns().len()))
    }
}

fn index_implication_edge<'a>(
    edge: &structure::ImplicationEdge,
    env: &separate::SeparationEnv<'_>,
    bases: &'a [separate::BaseInequality],
    is_vipr: bool,
    base_lookup: &mut Option<separate::SupportBaseLookup<'a>>,
    cols_buf: &mut Vec<(cut_proof::ColumnPremise, i128)>,
    raw: &mut RawBoundMap,
) {
    if edge.trigger.column == edge.implied.column
        || !structure::is_valid_at(edge.validity, env.scope.level, env.scope.lineage)
        || !separate::is_binary_column(
            env.model.problem,
            env.relaxation.col_sides,
            edge.trigger.column,
        )
    {
        return;
    }
    let Some((trig_col, trigger_one)) = separate::edge_implied_binary_trigger(edge) else {
        return;
    };
    let Some(sides) = env.relaxation.col_sides.get(edge.implied.column.slot()) else {
        return;
    };
    if edge.support.is_none() && is_vipr {
        return;
    }
    let mut scope = edge.validity;
    let is_local_trig = !separate::is_global_binary_column(env.model.problem, trig_col);
    if is_local_trig {
        let Some(joined) = separate::join_validity(scope, env.scope.validity, env.scope.lineage)
        else {
            return;
        };
        scope = joined;
    }
    let imp_lit_pol = if trigger_one {
        structure::BinaryPolarity::Zero
    } else {
        structure::BinaryPolarity::One
    };
    let (is_upper, glob_bound, lit, lo, hi) = match edge.implied.side {
        domain::Side::Upper => {
            let Some(glob_u) = sides.exact_upper() else {
                return;
            };
            if edge.implied.value >= glob_u {
                return;
            }
            (
                true,
                glob_u,
                structure::BinaryLiteral::new(trig_col, imp_lit_pol),
                i128::from(edge.implied.value),
                i128::from(glob_u),
            )
        }
        domain::Side::Lower => {
            let Some(glob_l) = sides.exact_lower() else {
                return;
            };
            if edge.implied.value <= glob_l {
                return;
            }
            (
                false,
                glob_l,
                structure::BinaryLiteral::new(trig_col, imp_lit_pol.negated()),
                i128::from(glob_l),
                i128::from(edge.implied.value),
            )
        }
    };
    if !separate::column_bound_is_global(
        env.model.problem,
        edge.implied.column,
        edge.implied.side,
        glob_bound,
    ) {
        let Some(joined) = separate::join_validity(scope, env.scope.validity, env.scope.lineage)
        else {
            return;
        };
        scope = joined;
    }
    let lookup = edge.support.is_some().then(|| {
        &*base_lookup.get_or_insert_with(|| {
            separate::SupportBaseLookup::new(env.model.problem.constraints().len(), bases)
        })
    });
    let Some((rows, joined)) = resolve_implication_rows_opt(env, lookup, edge.support, lit, scope)
    else {
        return;
    };
    cols_buf.clear();
    if is_local_trig {
        separate::push_local_binary_premises(env.model.problem, trig_col, trigger_one, 1, cols_buf);
    }
    cols_buf.push((
        cut_proof::ColumnPremise::new(edge.implied.column, edge.implied.side, glob_bound),
        1,
    ));
    let rec = super::BoundRecord {
        col: edge.implied.column,
        lit,
        lo,
        hi,
        scope: joined,
        rows: &rows,
        cols: cols_buf,
    };
    if is_upper {
        super::record_vub(raw, env, rec);
    } else {
        super::record_vlb(raw, env, rec);
    }
}

fn vub_interval(entry: &structure::VubEntry) -> Option<(structure::BinaryLiteral, i128, i128)> {
    if entry.factor > 0
        && let Some(hi) = entry.offset.checked_add(entry.factor)
    {
        Some((
            structure::BinaryLiteral::new(entry.binary, structure::BinaryPolarity::One),
            entry.offset,
            hi,
        ))
    } else if entry.factor < 0
        && let Some(lo) = entry.offset.checked_add(entry.factor)
    {
        Some((
            structure::BinaryLiteral::new(entry.binary, structure::BinaryPolarity::Zero),
            lo,
            entry.offset,
        ))
    } else {
        None
    }
}

fn prepare_vub_scope(
    env: &separate::SeparationEnv<'_>,
    entry: &structure::VubEntry,
    row_val: validity::Validity,
    need_upper_one: bool,
    cols_buf: &mut Vec<(cut_proof::ColumnPremise, i128)>,
) -> Option<validity::Validity> {
    cols_buf.clear();
    let mut scope = entry.validity;
    if !separate::is_global_binary_column(env.model.problem, entry.binary) {
        scope = separate::join_validity(scope, env.scope.validity, env.scope.lineage)?;
        separate::push_local_binary_premises(
            env.model.problem,
            entry.binary,
            need_upper_one,
            entry.factor.abs(),
            cols_buf,
        );
    }
    separate::join_validity(scope, row_val, env.scope.lineage)
}

fn resolve_implication_rows_opt(
    env: &separate::SeparationEnv<'_>,
    base_lookup: Option<&separate::SupportBaseLookup<'_>>,
    support: Option<constraint::Id>,
    lit: structure::BinaryLiteral,
    scope: validity::Validity,
) -> Option<(Vec<(cut_proof::RowPremise, i128)>, validity::Validity)> {
    if let (Some(lookup), Some(support_id)) = (base_lookup, support)
        && let Some((rows, sr_val)) = lookup.row_premises_from_support(env, support_id, &[lit])
        && !rows.is_empty()
    {
        let joined = separate::join_validity(scope, sr_val, env.scope.lineage)?;
        return Some((rows, joined));
    }
    if !env.is_certified_vipr() {
        return Some((Vec::new(), scope));
    }

    None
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
