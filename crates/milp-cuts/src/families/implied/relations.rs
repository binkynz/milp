//! Implied variable-bound relation extraction from base rows, VUB tables, and implications.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use milp_core::domain;
use milp_core::problem::column;
use milp_core::space::validity;
use milp_model::kernel::{cut_proof as pf, structure};

use crate::{env as separate, vub};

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
    pub(super) fn to_cut_proof(&self, guard: validity::ValidityGuard) -> pf::CutProof {
        if self.rows.is_empty() {
            pf::CutProof::uncertified(guard)
        } else {
            pf::CutProof::combined(
                guard,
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
        let side = edge.implied.side;
        if let Some(rel) = implication_relation(env, lookup, edge, work) {
            let map = match side {
                domain::Side::Upper => &mut vubs,
                domain::Side::Lower => &mut vlbs,
            };
            insert_relation(map, env, (edge.implied.column, side), rel);
        }
    }

    let mut derived_slot = None;
    let Some(eff_env) = env.ensure_derived_vubs(
        bases,
        vub::ensure::ImplicationSeeding::Skip,
        build_budget,
        work,
        &mut derived_slot,
    ) else {
        return (vubs, vlbs);
    };
    let env = &eff_env;

    // 2. Registered static and derived VUB entries via `DerivedVubIndex`, then its VLBs.
    let upper = Some((domain::Side::Upper, env.vubs(), &mut vubs));
    let lower = env
        .vlbs()
        .map(|table| (domain::Side::Lower, table, &mut vlbs));
    'tables: for (side, table, map) in [upper, lower].into_iter().flatten() {
        for entry in vub::iter_all_vubs(env.model.problem, table) {
            if env.is_cancelled() || *work >= build_budget {
                break 'tables;
            }
            *work = work.saturating_add(1);
            if let Some(rel) = entry_relation(env, entry, side) {
                insert_relation(map, env, (entry.variable, side), rel);
            }
        }
    }

    (vubs, vlbs)
}

/// Reads an implication between a binary and a bound as a variable bound on its implied column.
fn implication_relation(
    env: &separate::SeparationEnv<'_>,
    lookup: &separate::SupportBaseLookup<'_>,
    edge: &structure::ImplicationEdge,
    work: &mut u64,
) -> Option<VarBoundRelation> {
    let implied = edge.implied;
    if edge.trigger.column == implied.column
        || !env.is_active(edge.validity)
        || !env.is_binary(edge.trigger.column)
    {
        return None;
    }
    let (trig_col, trig_is_one) = separate::edge_implied_binary_trigger(edge)?;
    let pol = if trig_is_one {
        structure::BinaryPolarity::One
    } else {
        structure::BinaryPolarity::Zero
    };
    let trigger = structure::BinaryLiteral::new(trig_col, pol);
    let sides = env.relaxation.col_sides.get(implied.column.slot())?;
    let (lit, bound, lo, hi) = match implied.side {
        domain::Side::Upper => {
            let hi = sides.exact_upper()?;
            (trigger.negated(), hi, implied.value, hi)
        }
        domain::Side::Lower => {
            let lo = sides.exact_lower()?;
            (trigger, lo, lo, implied.value)
        }
    };
    if lo >= hi {
        return None;
    }
    *work = work.saturating_add(1);
    let (rows, validity) =
        separate::implication_rows(env, Some(lookup), edge.support, trigger, edge.validity)?;

    Some(VarBoundRelation {
        lit,
        lo_off: i128::from(lo),
        hi_off: i128::from(hi),
        rows,
        cols: vec![(
            pf::ColumnPremise::new(implied.column, implied.side, bound),
            1,
        )],
        validity,
    })
}

/// Reads a variable-bound table entry on `side`, or `None` when it is unusable here.
fn entry_relation(
    env: &separate::SeparationEnv<'_>,
    entry: &structure::VubEntry,
    side: domain::Side,
) -> Option<VarBoundRelation> {
    if entry.variable == entry.binary
        || entry.factor == 0
        || !env.is_active(entry.validity)
        || !env.is_binary(entry.binary)
    {
        return None;
    }
    let premise = match side {
        domain::Side::Upper => env.derived_vub_premise(*entry),
        domain::Side::Lower => env.derived_vlb_premise(*entry),
    };
    let (rows, row_val) = match premise {
        Some(found) => found,
        None if !env.is_certified_vipr() => (Vec::new(), entry.validity),
        None => return None,
    };
    let validity = separate::join_validity(entry.validity, row_val, env.scope.lineage)?;
    let (lit, lo_off, hi_off) = vub::literal_interval(entry)?;
    let mut cols = Vec::new();
    separate::push_local_binary_premises(
        env.model.problem,
        entry.binary,
        entry.factor < 0,
        entry.factor.abs(),
        &mut cols,
    );

    Some(VarBoundRelation {
        lit,
        lo_off,
        hi_off,
        rows,
        cols,
        validity,
    })
}

/// Stores `rel` for `col`, keeping the tighter bound on `side` when its literal is already known.
///
/// Incomparable bounds are ranked at the relaxation point, and row evidence breaks ties.
fn insert_relation(
    map: &mut RelationMap,
    env: &separate::SeparationEnv<'_>,
    (col, side): (column::Id, domain::Side),
    rel: VarBoundRelation,
) {
    let list = map.entry(col).or_default();
    let Some(prev) = list.iter_mut().find(|existing| existing.lit == rel.lit) else {
        list.push(rel);
        return;
    };
    // `Greater` means the new value is the tighter one.
    let tightness = |ord: Ordering| match side {
        domain::Side::Upper => ord.reverse(),
        domain::Side::Lower => ord,
    };
    let lo = tightness(rel.lo_off.cmp(&prev.lo_off));
    let hi = tightness(rel.hi_off.cmp(&prev.hi_off));
    let overall = if lo.is_ge() && hi.is_ge() {
        lo.max(hi)
    } else if lo.is_le() && hi.is_le() {
        Ordering::Less
    } else {
        let y_val = separate::literal_value(rel.lit, env.relaxation.point);
        let rhs_at = |r: &VarBoundRelation| {
            (r.lo_off as f64) + ((r.hi_off.saturating_sub(r.lo_off)) as f64) * y_val
        };
        tightness(rhs_at(&rel).total_cmp(&rhs_at(prev)))
    };
    let replace = match overall {
        Ordering::Greater => true,
        Ordering::Equal => prev.rows.is_empty() && !rel.rows.is_empty(),
        Ordering::Less => false,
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
