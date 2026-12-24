//! Implied variable-bound relation extraction from base rows, VUB tables, and implications.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use milp_core::domain;
use milp_core::problem::column;
use milp_core::space::validity;
use milp_model::kernel::{cut_proof as pf, structure};

use crate::env as separate;

#[derive(Clone)]
pub(super) struct VarBoundRelation {
    pub(super) lit: structure::BinaryLiteral,
    pub(super) lo_off: i128,
    pub(super) hi_off: i128,
    pub(super) rows: Vec<(pf::RowPremise, i128)>,
    pub(super) cols: Vec<(pf::ColumnPremise, i128)>,
    pub(super) validity: validity::Validity,
}

impl VarBoundRelation {
    pub(super) fn to_cut_proof(&self, validity: validity::Validity) -> pf::CutProof {
        if self.rows.is_empty() {
            pf::CutProof::uncertified(validity)
        } else {
            pf::CutProof::combined(
                validity,
                pf::CombinedProof::new(
                    self.rows.clone(),
                    self.cols.clone(),
                    1,
                    pf::RoundMode::Exact,
                ),
            )
        }
    }
}

pub(super) type RelationMap = BTreeMap<column::Id, Vec<VarBoundRelation>>;

pub(super) fn collect_relations(
    env: &separate::SeparationEnv<'_>,
    bases: separate::BaseSlices<'_>,
    lookup: &separate::SupportBaseLookup<'_>,
    build_budget: u64,
    work: &mut u64,
) -> (RelationMap, RelationMap) {
    let mut vubs: RelationMap = BTreeMap::new();
    let mut vlbs: RelationMap = BTreeMap::new();

    // 1. Scan structure implications first so `vubs_by_var` / `vlbs_by_var` are populated for
    //    both direct 2-var implied cuts (checked on emission) and clique-implied aggregation.
    for (idx, edge) in env.model.structure.implications.edges().iter().enumerate() {
        if env.is_cancelled() || *work >= build_budget {
            return (vubs, vlbs);
        }
        if idx.is_multiple_of(4) {
            *work = work.saturating_add(1);
        }
        if edge.trigger.column == edge.implied.column {
            continue;
        }
        if !structure::is_valid_at(edge.validity, env.scope.level, env.scope.lineage)
            || !separate::is_binary_column(
                env.model.problem,
                env.relaxation.col_sides,
                edge.trigger.column,
            )
        {
            continue;
        }
        let Some((trig_col, trig_is_one)) = separate::edge_implied_binary_trigger(edge) else {
            continue;
        };
        let pol = if trig_is_one {
            structure::BinaryPolarity::One
        } else {
            structure::BinaryPolarity::Zero
        };
        let lit = structure::BinaryLiteral::new(trig_col, pol);
        let Some(sides) = env.relaxation.col_sides.get(edge.implied.column.slot()) else {
            continue;
        };

        match edge.implied.side {
            domain::Side::Upper => {
                let Some(hi) = sides.exact_upper() else {
                    continue;
                };
                if edge.implied.value >= hi {
                    continue;
                }
                let neg_lit = lit.negated();
                *work = work.saturating_add(1);
                let (rows, val) = if let Some(support_id) = edge.support
                    && let Some((rows, row_val)) =
                        lookup.row_premises_from_support(env, support_id, &[lit])
                    && !rows.is_empty()
                {
                    let Some(val) =
                        separate::join_validity(edge.validity, row_val, env.scope.lineage)
                    else {
                        continue;
                    };
                    (rows, val)
                } else if !env.is_certified_vipr() {
                    (Vec::new(), edge.validity)
                } else {
                    continue;
                };
                let cols = vec![(
                    pf::ColumnPremise::new(edge.implied.column, domain::Side::Upper, hi),
                    1,
                )];
                insert_vub_relation(
                    &mut vubs,
                    env,
                    edge.implied.column,
                    VarBoundRelation {
                        lit: neg_lit,
                        lo_off: i128::from(edge.implied.value),
                        hi_off: i128::from(hi),
                        rows,
                        cols,
                        validity: val,
                    },
                );
            }
            domain::Side::Lower => {
                let Some(lo) = sides.exact_lower() else {
                    continue;
                };
                if edge.implied.value <= lo {
                    continue;
                }
                *work = work.saturating_add(1);
                let (rows, val) = if let Some(support_id) = edge.support
                    && let Some((rows, row_val)) =
                        lookup.row_premises_from_support(env, support_id, &[lit])
                    && !rows.is_empty()
                {
                    let Some(val) =
                        separate::join_validity(edge.validity, row_val, env.scope.lineage)
                    else {
                        continue;
                    };
                    (rows, val)
                } else if !env.is_certified_vipr() {
                    (Vec::new(), edge.validity)
                } else {
                    continue;
                };
                let cols = vec![(
                    pf::ColumnPremise::new(edge.implied.column, domain::Side::Lower, lo),
                    1,
                )];
                insert_vlb_relation(
                    &mut vlbs,
                    env,
                    edge.implied.column,
                    VarBoundRelation {
                        lit,
                        lo_off: i128::from(lo),
                        hi_off: i128::from(edge.implied.value),
                        rows,
                        cols,
                        validity: val,
                    },
                );
            }
        }
    }

    let mut local_derived: Option<crate::vub::DerivedVubIndex> = None;
    if env.vlbs().is_none() {
        let Some(mut built) = crate::vub::DerivedVubIndex::from_bases_budgeted(
            env.model.problem,
            env.relaxation.col_sides,
            env.scope,
            bases,
            crate::vub::derive::DerivedWorkMeter::new(build_budget, work, env.control.cancel),
        ) else {
            return (vubs, vlbs);
        };
        if built
            .merge_vub_table_budgeted(
                env.model.problem,
                &env.model.structure.vubs,
                build_budget,
                work,
                env.control.cancel,
            )
            .is_none()
        {
            return (vubs, vlbs);
        }
        local_derived = Some(built);
    }
    let eff_env = match local_derived.as_ref() {
        Some(idx) => env.with_derived_vubs(idx),
        None => *env,
    };
    let env = &eff_env;

    // 2. Registered static and derived VUB entries via `DerivedVubIndex`.
    for vub in crate::vub::iter_all_vubs(env.model.problem, env.vubs()) {
        if env.is_cancelled() || *work >= build_budget {
            return (vubs, vlbs);
        }
        *work = work.saturating_add(1);
        if vub.variable == vub.binary || vub.factor == 0 {
            continue;
        }
        if !structure::is_valid_at(vub.validity, env.scope.level, env.scope.lineage)
            || !separate::is_binary_column(env.model.problem, env.relaxation.col_sides, vub.binary)
        {
            continue;
        }
        let (rows, row_val) = match env.derived_vub_premise(*vub) {
            Some((rows, row_val)) => (rows, row_val),
            None if !env.is_certified_vipr() => (Vec::new(), vub.validity),
            None => continue,
        };
        let Some(val) = separate::join_validity(vub.validity, row_val, env.scope.lineage) else {
            continue;
        };
        let mut cols = Vec::new();
        separate::push_local_binary_premises(
            env.model.problem,
            vub.binary,
            vub.factor < 0,
            vub.factor.abs(),
            &mut cols,
        );
        let (lit, lo_off, hi_off) = if vub.factor > 0
            && let Some(u1) = vub.offset.checked_add(vub.factor)
        {
            (
                structure::BinaryLiteral::new(vub.binary, structure::BinaryPolarity::One),
                vub.offset,
                u1,
            )
        } else if vub.factor < 0
            && let Some(u0) = vub.offset.checked_add(vub.factor)
        {
            (
                structure::BinaryLiteral::new(vub.binary, structure::BinaryPolarity::Zero),
                u0,
                vub.offset,
            )
        } else {
            continue;
        };
        if hi_off > lo_off {
            insert_vub_relation(
                &mut vubs,
                env,
                vub.variable,
                VarBoundRelation {
                    lit,
                    lo_off,
                    hi_off,
                    rows,
                    cols,
                    validity: val,
                },
            );
        }
    }

    // 3. Read pre-indexed derived VLBs directly from `DerivedVubIndex`.
    if let Some(vlb_table) = env.vlbs() {
        for vlb in crate::vub::iter_all_vubs(env.model.problem, vlb_table) {
            if env.is_cancelled() || *work >= build_budget {
                return (vubs, vlbs);
            }
            *work = work.saturating_add(1);
            if vlb.variable == vlb.binary || vlb.factor == 0 {
                continue;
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
            let (rows, row_val) = match env.derived_vlb_premise(*vlb) {
                Some((rows, row_val)) => (rows, row_val),
                None if !env.is_certified_vipr() => (Vec::new(), vlb.validity),
                None => continue,
            };
            let Some(val) = separate::join_validity(vlb.validity, row_val, env.scope.lineage)
            else {
                continue;
            };
            let mut cols = Vec::new();
            separate::push_local_binary_premises(
                env.model.problem,
                vlb.binary,
                vlb.factor < 0,
                vlb.factor.abs(),
                &mut cols,
            );
            let (lit, lo_off, hi_off) = if vlb.factor > 0
                && let Some(l1) = vlb.offset.checked_add(vlb.factor)
            {
                (
                    structure::BinaryLiteral::new(vlb.binary, structure::BinaryPolarity::One),
                    vlb.offset,
                    l1,
                )
            } else if vlb.factor < 0
                && let Some(l0) = vlb.offset.checked_add(vlb.factor)
            {
                (
                    structure::BinaryLiteral::new(vlb.binary, structure::BinaryPolarity::Zero),
                    l0,
                    vlb.offset,
                )
            } else {
                continue;
            };
            if hi_off > lo_off {
                insert_vlb_relation(
                    &mut vlbs,
                    env,
                    vlb.variable,
                    VarBoundRelation {
                        lit,
                        lo_off,
                        hi_off,
                        rows,
                        cols,
                        validity: val,
                    },
                );
            }
        }
    }

    (vubs, vlbs)
}

fn insert_vub_relation(
    vubs: &mut RelationMap,
    env: &separate::SeparationEnv<'_>,
    col: column::Id,
    rel: VarBoundRelation,
) {
    let list = vubs.entry(col).or_default();
    let Some(prev) = list.iter_mut().find(|existing| existing.lit == rel.lit) else {
        list.push(rel);
        return;
    };
    let replace = if rel.lo_off <= prev.lo_off && rel.hi_off <= prev.hi_off {
        rel.lo_off < prev.lo_off
            || rel.hi_off < prev.hi_off
            || (prev.rows.is_empty() && !rel.rows.is_empty())
    } else if prev.lo_off <= rel.lo_off && prev.hi_off <= rel.hi_off {
        false
    } else {
        let y_val = separate::literal_value(rel.lit, env.relaxation.point);
        let new_rhs =
            (rel.lo_off as f64) + ((rel.hi_off.saturating_sub(rel.lo_off)) as f64) * y_val;
        let prev_rhs =
            (prev.lo_off as f64) + ((prev.hi_off.saturating_sub(prev.lo_off)) as f64) * y_val;
        match new_rhs.total_cmp(&prev_rhs) {
            Ordering::Less => true,
            Ordering::Greater => false,
            Ordering::Equal => prev.rows.is_empty() && !rel.rows.is_empty(),
        }
    };
    if replace {
        *prev = rel;
    }
}

fn insert_vlb_relation(
    vlbs: &mut RelationMap,
    env: &separate::SeparationEnv<'_>,
    col: column::Id,
    rel: VarBoundRelation,
) {
    let list = vlbs.entry(col).or_default();
    let Some(prev) = list.iter_mut().find(|existing| existing.lit == rel.lit) else {
        list.push(rel);
        return;
    };
    let replace = if rel.lo_off >= prev.lo_off && rel.hi_off >= prev.hi_off {
        rel.lo_off > prev.lo_off
            || rel.hi_off > prev.hi_off
            || (prev.rows.is_empty() && !rel.rows.is_empty())
    } else if prev.lo_off >= rel.lo_off && prev.hi_off >= rel.hi_off {
        false
    } else {
        let y_val = separate::literal_value(rel.lit, env.relaxation.point);
        let new_rhs =
            (rel.lo_off as f64) + ((rel.hi_off.saturating_sub(rel.lo_off)) as f64) * y_val;
        let prev_rhs =
            (prev.lo_off as f64) + ((prev.hi_off.saturating_sub(prev.lo_off)) as f64) * y_val;
        match new_rhs.total_cmp(&prev_rhs) {
            Ordering::Greater => true,
            Ordering::Less => false,
            Ordering::Equal => prev.rows.is_empty() && !rel.rows.is_empty(),
        }
    };
    if replace {
        *prev = rel;
    }
}

#[cfg(test)]
mod tests {
    use milp_core::problem::{builder, objective};
    use milp_model::kernel::structure;

    use crate::env as separate;
    use crate::exact;

    #[test]
    fn collect_relations_skips_overflowing_vub_and_vlb_offsets() {
        let mut b = builder::Builder::new();
        let y = b.add_binary().expect("y");
        let x = b.add_continuous(0, 100).expect("x");
        b.add_level(
            objective::Sense::Minimize,
            [(x, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let mut st = structure::Structure::new();
        st.vubs.insert(structure::VubEntry {
            variable: x,
            binary: y,
            factor: 10,
            offset: i128::MAX - 5,
            validity: prob.validity(),
        });
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = Vec::new();
        let point = [0.5_f64, 50.0_f64];
        let mut derived = crate::vub::DerivedVubIndex::from_bases(
            &prob,
            &col_sides,
            prob.validity(),
            None,
            separate::BaseSlices::default(),
        );
        derived.vlb_table.insert(structure::VubEntry {
            variable: x,
            binary: y,
            factor: -10,
            offset: i128::MIN + 5,
            validity: prob.validity(),
        });
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        )
        .with_derived_vubs(&derived);
        let lookup = separate::SupportBaseLookup::new(0, separate::BaseSlices::default());
        let mut work = 0_u64;
        let (vubs, vlbs) = super::collect_relations(
            &env,
            separate::BaseSlices::default(),
            &lookup,
            100,
            &mut work,
        );
        assert!(vubs.is_empty(), "overflowing VUB must be skipped");
        assert!(vlbs.is_empty(), "overflowing VLB must be skipped");
    }
}
