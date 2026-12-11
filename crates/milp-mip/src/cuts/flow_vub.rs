//! Variable upper/lower bound indexing across structure VUBs, binary implications, and 2-row
//! bases for generalized flow cover separation.

use std::collections::BTreeMap;

use milp_core::domain;
use milp_core::problem::column;
use milp_core::space::validity;

use crate::cuts::{cut, separate};
use crate::kernel::structure;

#[derive(Clone, Debug)]
pub(super) struct VarBoundLink {
    pub(super) literal: structure::BinaryLiteral,
    pub(super) vub: Option<(i128, i128)>,
    pub(super) vlb: Option<(i128, i128)>,
    pub(super) vub_rows: Vec<(cut::RowPremise, i128)>,
    pub(super) vub_cols: Vec<(cut::ColumnPremise, i128)>,
    pub(super) vlb_rows: Vec<(cut::RowPremise, i128)>,
    pub(super) vlb_cols: Vec<(cut::ColumnPremise, i128)>,
    pub(super) validity: validity::Validity,
}

#[derive(Default)]
pub(super) struct VarBoundsIndex {
    by_col: BTreeMap<column::Id, Vec<VarBoundLink>>,
}

struct BoundRecord {
    col: column::Id,
    lit: structure::BinaryLiteral,
    lo: i128,
    hi: i128,
    scope: validity::Validity,
    rows: Vec<(cut::RowPremise, i128)>,
    cols: Vec<(cut::ColumnPremise, i128)>,
}

impl VarBoundsIndex {
    pub(super) fn build(
        env: &separate::SeparationEnv<'_>,
        bases: &[separate::BaseInequality],
        work: &mut u64,
    ) -> Option<Self> {
        let mut raw: BTreeMap<(column::Id, structure::BinaryLiteral), VarBoundLink> =
            BTreeMap::new();
        let build_budget = u64::try_from(u128::from(env.control.budget) * 3 / 5)
            .unwrap_or(u64::MAX)
            .max(1);
        let active_vubs = env.vubs();
        let has_struct_vubs = separate::iter_all_vubs(env.model.problem, active_vubs)
            .next()
            .is_some();
        let has_struct_imps = !env.model.structure.implications.edges().is_empty();
        let base_vub_budget = if !has_struct_vubs && !has_struct_imps {
            build_budget
        } else {
            u64::try_from(u128::from(build_budget) * 3 / 5)
                .unwrap_or(u64::MAX)
                .max(1)
        };
        let vub_budget = if !has_struct_imps {
            build_budget
        } else {
            u64::try_from(u128::from(build_budget) * 4 / 5)
                .unwrap_or(u64::MAX)
                .max(base_vub_budget)
        };
        let imp_budget = build_budget;
        let base_lookup =
            separate::SupportBaseLookup::new(env.model.problem.constraints().len(), bases);

        // 1. Prioritized two-variable base rows (`a_x * x + a_b * b <= rhs`) first so tight
        //    VUB/VLB premises are indexed even inside small tree-node separation budgets.
        let mut non_pair_skipped = 0_usize;
        let mut pair_seen = 0_usize;
        for base in bases {
            if env.is_cancelled() {
                return None;
            }
            if *work >= base_vub_budget {
                break;
            }
            if base.derivation.len() != 2 {
                non_pair_skipped = non_pair_skipped.saturating_add(1);
                if non_pair_skipped.is_multiple_of(32) {
                    *work = work.saturating_add(1);
                }
                continue;
            }
            pair_seen = pair_seen.saturating_add(1);
            if pair_seen % 8 == 1 {
                *work = work.saturating_add(1);
            }
            let mut it = base.derivation.terms();
            let (Some((c0, a0)), Some((c1, a1))) = (it.next(), it.next()) else {
                continue;
            };
            let b0 = separate::is_binary_column(env.model.problem, env.relaxation.col_sides, c0);
            let b1 = separate::is_binary_column(env.model.problem, env.relaxation.col_sides, c1);
            let pairs = match (b0, b1) {
                (true, false) => [(c0, a0, c1, a1)].into_iter().take(1).collect::<Vec<_>>(),
                (false, true) => [(c1, a1, c0, a0)].into_iter().take(1).collect::<Vec<_>>(),
                (true, true) => vec![(c0, a0, c1, a1), (c1, a1, c0, a0)],
                (false, false) => continue,
            };
            let rhs = base.derivation.upper();
            for (bin, a_bin, var, a_var) in pairs {
                if a_var == 0 || a_bin == 0 {
                    continue;
                }
                let Some(scale_i128) = a_var.checked_abs() else {
                    continue;
                };
                let Some(rows) = separate::scale_vub_rows(&base.rows, scale_i128) else {
                    continue;
                };
                let mut scope = base.validity;
                let mut cols = Vec::new();
                if !separate::is_global_binary_column(env.model.problem, bin) {
                    let Some(joined) =
                        separate::join_validity(scope, env.scope.validity, env.scope.lineage)
                    else {
                        continue;
                    };
                    scope = joined;
                    separate::push_local_binary_premises(
                        env.model.problem,
                        bin,
                        false,
                        1,
                        &mut cols,
                    );
                }
                if a_var > 0 && rhs % a_var == 0 && a_bin % a_var == 0 {
                    if let (Some(factor), Some(offset)) = (
                        a_bin.checked_neg().and_then(|n| n.checked_div(a_var)),
                        rhs.checked_div(a_var),
                    ) {
                        if factor > 0
                            && let Some(u1) = offset.checked_add(factor)
                        {
                            let lit =
                                structure::BinaryLiteral::new(bin, structure::BinaryPolarity::One);
                            record_vub(
                                &mut raw,
                                env,
                                BoundRecord {
                                    col: var,
                                    lit,
                                    lo: offset,
                                    hi: u1,
                                    scope,
                                    rows: rows.clone(),
                                    cols: cols.clone(),
                                },
                            );
                        } else if factor < 0
                            && let Some(u0) = offset.checked_add(factor)
                        {
                            let lit =
                                structure::BinaryLiteral::new(bin, structure::BinaryPolarity::Zero);
                            record_vub(
                                &mut raw,
                                env,
                                BoundRecord {
                                    col: var,
                                    lit,
                                    lo: u0,
                                    hi: offset,
                                    scope,
                                    rows: rows.clone(),
                                    cols: cols.clone(),
                                },
                            );
                        }
                    }
                } else if a_var < 0
                    && let Some(abs_var) = a_var.checked_neg()
                    && rhs % abs_var == 0
                    && a_bin % abs_var == 0
                    && let (Some(factor), Some(offset)) = (
                        a_bin.checked_div(abs_var),
                        rhs.checked_div(abs_var).and_then(i128::checked_neg),
                    )
                {
                    if factor > 0
                        && let Some(l1) = offset.checked_add(factor)
                    {
                        let lit =
                            structure::BinaryLiteral::new(bin, structure::BinaryPolarity::One);
                        record_vlb(
                            &mut raw,
                            env,
                            BoundRecord {
                                col: var,
                                lit,
                                lo: offset,
                                hi: l1,
                                scope,
                                rows,
                                cols,
                            },
                        );
                    } else if factor < 0
                        && let Some(l0) = offset.checked_add(factor)
                    {
                        let lit =
                            structure::BinaryLiteral::new(bin, structure::BinaryPolarity::Zero);
                        record_vlb(
                            &mut raw,
                            env,
                            BoundRecord {
                                col: var,
                                lit,
                                lo: l0,
                                hi: offset,
                                scope,
                                rows,
                                cols,
                            },
                        );
                    }
                }
            }
        }

        // 2. Structure VUB entries (`var <= factor * bin + offset`).
        for (idx, vub) in separate::iter_all_vubs(env.model.problem, active_vubs).enumerate() {
            if env.is_cancelled() {
                return None;
            }
            if *work >= vub_budget {
                break;
            }
            if idx % 4 == 0 {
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
            let mut cols = Vec::new();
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
                    false,
                    vub.factor.abs(),
                    &mut cols,
                );
            }
            let Some((rows, row_val)) = separate::find_vub_row_premise(env, bases, *vub) else {
                continue;
            };
            if rows.is_empty() {
                continue;
            }
            let Some(scope) = separate::join_validity(scope, row_val, env.scope.lineage) else {
                continue;
            };
            if vub.factor > 0
                && let Some(u1) = vub.offset.checked_add(vub.factor)
            {
                let lit = structure::BinaryLiteral::new(vub.binary, structure::BinaryPolarity::One);
                record_vub(
                    &mut raw,
                    env,
                    BoundRecord {
                        col: vub.variable,
                        lit,
                        lo: vub.offset,
                        hi: u1,
                        scope,
                        rows,
                        cols,
                    },
                );
            } else if vub.factor < 0
                && let Some(u0) = vub.offset.checked_add(vub.factor)
            {
                let lit =
                    structure::BinaryLiteral::new(vub.binary, structure::BinaryPolarity::Zero);
                record_vub(
                    &mut raw,
                    env,
                    BoundRecord {
                        col: vub.variable,
                        lit,
                        lo: u0,
                        hi: vub.offset,
                        scope,
                        rows,
                        cols,
                    },
                );
            }
        }

        // 3. Structure binary-to-bound implications.
        for (idx, edge) in env.model.structure.implications.edges().iter().enumerate() {
            if env.is_cancelled() {
                return None;
            }
            if *work >= imp_budget {
                break;
            }
            if idx % 4 == 0 {
                *work = work.saturating_add(1);
            }
            if edge.trigger.column == edge.implied.column
                || !structure::is_valid_at(edge.validity, env.scope.level, env.scope.lineage)
                || !separate::is_binary_column(
                    env.model.problem,
                    env.relaxation.col_sides,
                    edge.trigger.column,
                )
            {
                continue;
            }
            let Some((trig_col, trigger_one)) = separate::edge_implied_binary_trigger(edge) else {
                continue;
            };
            let Some(support_id) = edge.support else {
                continue;
            };
            let Some(sides) = env.relaxation.col_sides.get(edge.implied.column.slot()) else {
                continue;
            };
            let mut scope = edge.validity;
            let mut cols = Vec::new();
            let imp_lit_pol = if trigger_one {
                structure::BinaryPolarity::Zero
            } else {
                structure::BinaryPolarity::One
            };
            if !separate::is_global_binary_column(env.model.problem, trig_col) {
                let Some(joined) =
                    separate::join_validity(scope, env.scope.validity, env.scope.lineage)
                else {
                    continue;
                };
                scope = joined;
                separate::push_local_binary_premises(
                    env.model.problem,
                    trig_col,
                    false,
                    1,
                    &mut cols,
                );
            }
            match edge.implied.side {
                domain::Side::Upper => {
                    if let Some(glob_u) = sides.exact_upper()
                        && edge.implied.value < glob_u
                    {
                        if !separate::column_bound_is_global(
                            env.model.problem,
                            edge.implied.column,
                            domain::Side::Upper,
                            glob_u,
                        ) {
                            let Some(joined) = separate::join_validity(
                                scope,
                                env.scope.validity,
                                env.scope.lineage,
                            ) else {
                                continue;
                            };
                            scope = joined;
                        }
                        cols.push((
                            cut::ColumnPremise::new(
                                edge.implied.column,
                                domain::Side::Upper,
                                glob_u,
                            ),
                            1,
                        ));
                        let lit = structure::BinaryLiteral::new(trig_col, imp_lit_pol);
                        if let Some((rows, sr_val)) =
                            base_lookup.row_premises_from_support(env, support_id, &[lit])
                            && !rows.is_empty()
                            && let Some(joined) =
                                separate::join_validity(scope, sr_val, env.scope.lineage)
                        {
                            record_vub(
                                &mut raw,
                                env,
                                BoundRecord {
                                    col: edge.implied.column,
                                    lit,
                                    lo: i128::from(edge.implied.value),
                                    hi: i128::from(glob_u),
                                    scope: joined,
                                    rows,
                                    cols,
                                },
                            );
                        }
                    }
                }
                domain::Side::Lower => {
                    if let Some(glob_l) = sides.exact_lower()
                        && edge.implied.value > glob_l
                    {
                        if !separate::column_bound_is_global(
                            env.model.problem,
                            edge.implied.column,
                            domain::Side::Lower,
                            glob_l,
                        ) {
                            let Some(joined) = separate::join_validity(
                                scope,
                                env.scope.validity,
                                env.scope.lineage,
                            ) else {
                                continue;
                            };
                            scope = joined;
                        }
                        cols.push((
                            cut::ColumnPremise::new(
                                edge.implied.column,
                                domain::Side::Lower,
                                glob_l,
                            ),
                            1,
                        ));
                        let lit = structure::BinaryLiteral::new(trig_col, imp_lit_pol.negated());
                        if let Some((rows, sr_val)) =
                            base_lookup.row_premises_from_support(env, support_id, &[lit])
                            && !rows.is_empty()
                            && let Some(joined) =
                                separate::join_validity(scope, sr_val, env.scope.lineage)
                        {
                            record_vlb(
                                &mut raw,
                                env,
                                BoundRecord {
                                    col: edge.implied.column,
                                    lit,
                                    lo: i128::from(glob_l),
                                    hi: i128::from(edge.implied.value),
                                    scope: joined,
                                    rows,
                                    cols,
                                },
                            );
                        }
                    }
                }
            }
        }

        let mut by_col: BTreeMap<column::Id, Vec<VarBoundLink>> = BTreeMap::new();
        for ((col, _), link) in raw {
            by_col.entry(col).or_default().push(link);
        }

        Some(Self { by_col })
    }

    pub(super) fn links(&self, col: column::Id) -> &[VarBoundLink] {
        self.by_col.get(&col).map_or(&[], Vec::as_slice)
    }

    pub(super) fn is_empty(&self) -> bool {
        self.by_col.is_empty()
    }
}

fn record_vub(
    raw: &mut BTreeMap<(column::Id, structure::BinaryLiteral), VarBoundLink>,
    env: &separate::SeparationEnv<'_>,
    rec: BoundRecord,
) {
    if rec.hi <= rec.lo || rec.col == rec.lit.column {
        return;
    }
    let entry = raw.entry((rec.col, rec.lit)).or_insert(VarBoundLink {
        literal: rec.lit,
        vub: None,
        vlb: None,
        vub_rows: Vec::new(),
        vub_cols: Vec::new(),
        vlb_rows: Vec::new(),
        vlb_cols: Vec::new(),
        validity: rec.scope,
    });
    let Some(joined) = separate::join_validity(entry.validity, rec.scope, env.scope.lineage) else {
        return;
    };
    match entry.vub {
        Some((prev_0, prev_1)) if prev_0 <= rec.lo && prev_1 <= rec.hi => {}
        Some((prev_0, prev_1)) if rec.lo <= prev_0 && rec.hi <= prev_1 => {
            entry.validity = joined;
            entry.vub = Some((rec.lo, rec.hi));
            entry.vub_rows = rec.rows;
            entry.vub_cols = rec.cols;
        }
        Some((prev_0, prev_1)) => {
            entry.validity = joined;
            entry.vub = Some((prev_0.min(rec.lo), prev_1.min(rec.hi)));
            entry.vub_rows.extend(rec.rows);
            entry.vub_cols.extend(rec.cols);
        }
        None => {
            entry.validity = joined;
            entry.vub = Some((rec.lo, rec.hi));
            entry.vub_rows = rec.rows;
            entry.vub_cols = rec.cols;
        }
    }
}

fn record_vlb(
    raw: &mut BTreeMap<(column::Id, structure::BinaryLiteral), VarBoundLink>,
    env: &separate::SeparationEnv<'_>,
    rec: BoundRecord,
) {
    if rec.hi <= rec.lo || rec.col == rec.lit.column {
        return;
    }
    let entry = raw.entry((rec.col, rec.lit)).or_insert(VarBoundLink {
        literal: rec.lit,
        vub: None,
        vlb: None,
        vub_rows: Vec::new(),
        vub_cols: Vec::new(),
        vlb_rows: Vec::new(),
        vlb_cols: Vec::new(),
        validity: rec.scope,
    });
    let Some(joined) = separate::join_validity(entry.validity, rec.scope, env.scope.lineage) else {
        return;
    };
    match entry.vlb {
        Some((prev_0, prev_1)) if prev_0 >= rec.lo && prev_1 >= rec.hi => {}
        Some((prev_0, prev_1)) if rec.lo >= prev_0 && rec.hi >= prev_1 => {
            entry.validity = joined;
            entry.vlb = Some((rec.lo, rec.hi));
            entry.vlb_rows = rec.rows;
            entry.vlb_cols = rec.cols;
        }
        Some((prev_0, prev_1)) => {
            entry.validity = joined;
            entry.vlb = Some((prev_0.max(rec.lo), prev_1.max(rec.hi)));
            entry.vlb_rows.extend(rec.rows);
            entry.vlb_cols.extend(rec.cols);
        }
        None => {
            entry.validity = joined;
            entry.vlb = Some((rec.lo, rec.hi));
            entry.vlb_rows = rec.rows;
            entry.vlb_cols = rec.cols;
        }
    }
}

#[cfg(test)]
mod tests {
    use milp_core::problem::{builder, constraint, objective};
    use milp_core::{clock, domain};

    use crate::cuts::{exact, flow_vub, separate};
    use crate::kernel::{model, structure};

    #[test]
    fn flow_vub_index_sees_both_structure_vubs_and_derived_vubs_via_env() {
        let tag = |i| constraint::Origin::Model(constraint::Tag::new(i));
        let mut b = builder::Builder::new();
        let bin = b.add_binary().unwrap();
        let cont = b.add_continuous(0, 100).unwrap();
        b.add_linear_domain(
            vec![(cont, 1), (bin, -10)],
            domain::Range::AtMost(0),
            tag(0),
        )
        .unwrap();
        b.add_level(
            objective::Sense::Minimize,
            [(cont, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = b.build().unwrap();
        let km = model::Model::from_problem(&prob).unwrap();
        let mut det = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let st = structure::Structure::extract_from_model(&km, &mut det);
        let col_sides: Vec<_> = prob
            .columns()
            .iter()
            .map(|(_, c)| exact::BoundSides::from_column(c))
            .collect();
        let row_sides: Vec<_> = prob
            .constraints()
            .iter()
            .filter_map(|(_, c)| c.as_linear())
            .map(exact::BoundSides::from_linear_constraint)
            .collect();
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let point = vec![0.3_f64, 3.0_f64];

        // 1. Populated Structure::vubs visible without DerivedVubIndex.
        let env_struct = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        );
        assert_eq!(env_struct.vubs().entries_of(cont).len(), 1);
        let mut work_struct = 0_u64;
        let idx_struct =
            flow_vub::VarBoundsIndex::build(&env_struct, &bases, &mut work_struct).unwrap();
        assert_eq!(
            idx_struct.links(cont).first().and_then(|l| l.vub),
            Some((0, 10))
        );

        // 2. Empty Structure::vubs with DerivedVubIndex also visible via env.vubs().
        let empty_st = structure::Structure::new();
        let derived =
            separate::DerivedVubIndex::from_bases(&prob, &col_sides, prob.validity(), None, &bases);
        let env_derived = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &empty_st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        )
        .with_derived_vubs(&derived);
        let mut work_derived = 0_u64;
        let idx_derived =
            flow_vub::VarBoundsIndex::build(&env_derived, &bases, &mut work_derived).unwrap();
        assert_eq!(
            idx_derived.links(cont).first().and_then(|l| l.vub),
            Some((0, 10))
        );
    }
}
