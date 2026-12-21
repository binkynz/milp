//! Variable upper/lower bound indexing across structure VUBs, binary implications, and 2-row
//! bases for generalized flow cover separation.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use milp_core::domain;
use milp_core::problem::{column, constraint};
use milp_core::space::validity;
use milp_model::kernel::cut_proof;
use milp_model::kernel::structure;

use crate::env as separate;

#[derive(Clone, Debug)]
pub(super) struct VarBoundLink {
    pub(super) literal: structure::BinaryLiteral,
    pub(super) vub: Option<(i128, i128)>,
    pub(super) vlb: Option<(i128, i128)>,
    pub(super) vub_rows: Vec<(cut_proof::RowPremise, i128)>,
    pub(super) vub_cols: Vec<(cut_proof::ColumnPremise, i128)>,
    pub(super) vlb_rows: Vec<(cut_proof::RowPremise, i128)>,
    pub(super) vlb_cols: Vec<(cut_proof::ColumnPremise, i128)>,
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
    rows: Vec<(cut_proof::RowPremise, i128)>,
    cols: Vec<(cut_proof::ColumnPremise, i128)>,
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
        let has_struct_imps = !env.model.structure.implications.edges().is_empty();
        let base_vub_budget = build_budget;
        let vub_budget = build_budget;
        let imp_budget = if has_struct_imps {
            u64::try_from(u128::from(build_budget) * 3 / 5)
                .unwrap_or(u64::MAX)
                .max(1)
        } else {
            0
        };
        let base_lookup =
            separate::SupportBaseLookup::new(env.model.problem.constraints().len(), bases);

        // 1. Structure binary-to-bound implications first (reserving >= 50% of build budget)
        //    so probing-derived disaggregated VUBs/VLBs are never starved by large base scans.
        for (idx, edge) in env.model.structure.implications.edges().iter().enumerate() {
            if env.is_cancelled() {
                return None;
            }
            if *work >= imp_budget {
                break;
            }
            if idx.is_multiple_of(16) {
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
                    trigger_one,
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
                            cut_proof::ColumnPremise::new(
                                edge.implied.column,
                                domain::Side::Upper,
                                glob_u,
                            ),
                            1,
                        ));
                        let lit = structure::BinaryLiteral::new(trig_col, imp_lit_pol);
                        if let Some((rows, joined)) =
                            resolve_implication_rows(env, &base_lookup, edge.support, lit, scope)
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
                            cut_proof::ColumnPremise::new(
                                edge.implied.column,
                                domain::Side::Lower,
                                glob_l,
                            ),
                            1,
                        ));
                        let lit = structure::BinaryLiteral::new(trig_col, imp_lit_pol.negated());
                        if let Some((rows, joined)) =
                            resolve_implication_rows(env, &base_lookup, edge.support, lit, scope)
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

        let mut local_derived: Option<crate::vub::DerivedVubIndex> = None;
        if env.vlbs().is_none() {
            let mut built = crate::vub::DerivedVubIndex::from_bases_budgeted(
                env.model.problem,
                env.relaxation.col_sides,
                env.scope,
                bases,
                crate::vub::derive::DerivedWorkMeter::new(
                    base_vub_budget,
                    work,
                    env.control.cancel,
                ),
            )?;
            built.merge_vub_table_budgeted(
                env.model.problem,
                &env.model.structure.vubs,
                base_vub_budget,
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

        // 2. Read pre-indexed derived VLBs from `DerivedVubIndex`.
        if let Some(vlb_table) = env.vlbs() {
            let mut vlb_charged = 0_usize;
            for vlb in crate::vub::iter_all_vubs(env.model.problem, vlb_table) {
                if env.is_cancelled() {
                    return None;
                }
                if *work >= base_vub_budget {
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
                let (lit, lo, hi) = if vlb.factor > 0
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
                if let Some(existing) = raw.get(&(vlb.variable, lit))
                    && let Some((prev_0, prev_1)) = existing.vlb
                    && prev_0 >= lo
                    && prev_1 >= hi
                {
                    continue;
                }
                let Some((rows, row_val)) = env.derived_vlb_premise(*vlb) else {
                    continue;
                };
                if rows.is_empty() {
                    continue;
                }
                if vlb_charged.is_multiple_of(16) {
                    *work = work.saturating_add(1);
                }
                vlb_charged = vlb_charged.saturating_add(1);
                let mut cols = Vec::new();
                let mut scope = vlb.validity;
                if !separate::is_global_binary_column(env.model.problem, vlb.binary) {
                    let Some(joined) =
                        separate::join_validity(scope, env.scope.validity, env.scope.lineage)
                    else {
                        continue;
                    };
                    scope = joined;
                    separate::push_local_binary_premises(
                        env.model.problem,
                        vlb.binary,
                        vlb.factor > 0,
                        vlb.factor.abs(),
                        &mut cols,
                    );
                }
                let Some(scope) = separate::join_validity(scope, row_val, env.scope.lineage) else {
                    continue;
                };
                record_vlb(
                    &mut raw,
                    env,
                    BoundRecord {
                        col: vlb.variable,
                        lit,
                        lo,
                        hi,
                        scope,
                        rows,
                        cols,
                    },
                );
            }
        }

        // 3. Structure and derived VUB entries (`var <= factor * bin + offset`).
        for (idx, vub) in crate::vub::iter_all_vubs(env.model.problem, env.vubs()).enumerate() {
            if env.is_cancelled() {
                return None;
            }
            if *work >= vub_budget {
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
            let (lit, lo, hi) = if vub.factor > 0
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
            if let Some(existing) = raw.get(&(vub.variable, lit))
                && let Some((prev_0, prev_1)) = existing.vub
                && prev_0 <= lo
                && prev_1 <= hi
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
                    vub.factor < 0,
                    vub.factor.abs(),
                    &mut cols,
                );
            }
            let found = env.derived_vub_premise(*vub);
            let (rows, row_val) = match found {
                Some((rows, row_val)) if !rows.is_empty() => (rows, row_val),
                _ if !env.is_certified_vipr() => (Vec::new(), scope),
                _ => continue,
            };
            let Some(scope) = separate::join_validity(scope, row_val, env.scope.lineage) else {
                continue;
            };
            record_vub(
                &mut raw,
                env,
                BoundRecord {
                    col: vub.variable,
                    lit,
                    lo,
                    hi,
                    scope,
                    rows,
                    cols,
                },
            );
        }

        let mut grouped: Vec<(column::Id, Vec<VarBoundLink>)> = Vec::new();
        for ((col, _), link) in raw {
            match grouped.last_mut() {
                Some((last_col, links)) if *last_col == col => links.push(link),
                _ => grouped.push((col, vec![link])),
            }
        }

        Some(Self {
            by_col: grouped.into_iter().collect(),
        })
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
        Some((prev_0, prev_1)) if prev_0 <= rec.lo && prev_1 <= rec.hi => {
            if prev_0 == rec.lo
                && prev_1 == rec.hi
                && entry.vub_rows.is_empty()
                && !rec.rows.is_empty()
            {
                entry.validity = joined;
                entry.vub_rows = rec.rows;
                entry.vub_cols = rec.cols;
            }
        }
        Some((prev_0, prev_1)) if rec.lo <= prev_0 && rec.hi <= prev_1 => {
            entry.validity = joined;
            entry.vub = Some((rec.lo, rec.hi));
            entry.vub_rows = rec.rows;
            entry.vub_cols = rec.cols;
        }
        Some((prev_0, prev_1)) => {
            if prefers_incomparable(
                (prev_0, prev_1),
                !entry.vub_rows.is_empty(),
                (rec.lo, rec.hi),
                !rec.rows.is_empty(),
                rec.lit,
                env.relaxation.point,
                true,
            ) {
                entry.validity = joined;
                entry.vub = Some((rec.lo, rec.hi));
                entry.vub_rows = rec.rows;
                entry.vub_cols = rec.cols;
            }
        }
        None => {
            entry.validity = joined;
            entry.vub = Some((rec.lo, rec.hi));
            entry.vub_rows = rec.rows;
            entry.vub_cols = rec.cols;
        }
    }
}

fn eval_bound_at(b0: i128, b1: i128, y_star: f64) -> f64 {
    let y = if y_star.is_finite() {
        y_star.clamp(0.0, 1.0)
    } else {
        0.5
    };
    (b0 as f64) * (1.0 - y) + (b1 as f64) * y
}

fn prefers_incomparable(
    prev: (i128, i128),
    prev_has_rows: bool,
    cand: (i128, i128),
    cand_has_rows: bool,
    lit: structure::BinaryLiteral,
    point: &[f64],
    is_upper: bool,
) -> bool {
    let y_star = separate::literal_value(lit, point);
    let prev_val = eval_bound_at(prev.0, prev.1, y_star);
    let cand_val = eval_bound_at(cand.0, cand.1, y_star);
    match cand_val.total_cmp(&prev_val) {
        Ordering::Less => is_upper,
        Ordering::Greater => !is_upper,
        Ordering::Equal => {
            if cand_has_rows != prev_has_rows {
                return cand_has_rows;
            }
            let cand_span = cand.1.abs_diff(cand.0);
            let prev_span = prev.1.abs_diff(prev.0);
            match cand_span.cmp(&prev_span) {
                Ordering::Less => is_upper,
                Ordering::Greater => !is_upper,
                Ordering::Equal => {
                    if is_upper {
                        cand.0 < prev.0
                    } else {
                        cand.0 > prev.0
                    }
                }
            }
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
        Some((prev_0, prev_1)) if prev_0 >= rec.lo && prev_1 >= rec.hi => {
            if prev_0 == rec.lo
                && prev_1 == rec.hi
                && entry.vlb_rows.is_empty()
                && !rec.rows.is_empty()
            {
                entry.validity = joined;
                entry.vlb_rows = rec.rows;
                entry.vlb_cols = rec.cols;
            }
        }
        Some((prev_0, prev_1)) if rec.lo >= prev_0 && rec.hi >= prev_1 => {
            entry.validity = joined;
            entry.vlb = Some((rec.lo, rec.hi));
            entry.vlb_rows = rec.rows;
            entry.vlb_cols = rec.cols;
        }
        Some((prev_0, prev_1)) => {
            if prefers_incomparable(
                (prev_0, prev_1),
                !entry.vlb_rows.is_empty(),
                (rec.lo, rec.hi),
                !rec.rows.is_empty(),
                rec.lit,
                env.relaxation.point,
                false,
            ) {
                entry.validity = joined;
                entry.vlb = Some((rec.lo, rec.hi));
                entry.vlb_rows = rec.rows;
                entry.vlb_cols = rec.cols;
            }
        }
        None => {
            entry.validity = joined;
            entry.vlb = Some((rec.lo, rec.hi));
            entry.vlb_rows = rec.rows;
            entry.vlb_cols = rec.cols;
        }
    }
}

fn resolve_implication_rows(
    env: &separate::SeparationEnv<'_>,
    base_lookup: &separate::SupportBaseLookup<'_>,
    support: Option<constraint::Id>,
    lit: structure::BinaryLiteral,
    scope: validity::Validity,
) -> Option<(Vec<(cut_proof::RowPremise, i128)>, validity::Validity)> {
    if let Some(support_id) = support
        && let Some((rows, sr_val)) = base_lookup.row_premises_from_support(env, support_id, &[lit])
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

#[cfg(test)]
mod tests {
    use milp_core::problem::{builder, constraint, objective};
    use milp_core::{clock, domain};
    use milp_model::kernel::{model, structure, trail};
    use milp_model::policy;

    use crate::env as separate;
    use crate::exact;
    use crate::families::flow::vub as flow_vub;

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
        let derived = crate::vub::DerivedVubIndex::from_bases(
            &prob,
            &col_sides,
            prob.validity(),
            None,
            &bases,
        );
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

    #[test]
    fn flow_vub_setup_caps_work_to_three_fifths_budget_and_meters_vub_lookups() {
        let tag = |i| constraint::Origin::Model(constraint::Tag::new(i));
        let mut b = builder::Builder::new();
        let mut bins = Vec::new();
        let cont = b.add_continuous(0, 10_000).unwrap();
        for i in 0..40_usize {
            let bin = b.add_binary().unwrap();
            bins.push(bin);
            b.add_linear_domain(
                vec![(cont, 1), (bin, -100)],
                domain::Range::AtMost(0),
                tag(u32::try_from(i).unwrap_or(0)),
            )
            .unwrap();
        }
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
        let point = vec![0.5_f64; prob.columns().len()];

        // 1. With budget = 200 (3/5 cap = 120), the base scan (5), one map probe plus one premise
        // row per recorded pair (80) and step-2 (10) index all 40 pairs.
        let wide_env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        )
        .with_control(separate::PassControl::new(
            crate::settings::CutSettings::default(),
            200,
            None,
        ));
        let mut work = 0_u64;
        let idx = flow_vub::VarBoundsIndex::build(&wide_env, &bases, &mut work).unwrap();
        assert_eq!(idx.links(cont).len(), 40);
        assert_eq!(work, 95);
        assert!(
            work <= 120,
            "VarBoundsIndex setup work {work} exceeded 3/5 of Flow budget (120)"
        );

        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        )
        .with_control(separate::PassControl::new(
            crate::settings::CutSettings::default(),
            40,
            None,
        ));

        // 2. With tight budget = 20 (3/5 cap = 12), setup truncates smoothly within cap.
        let tight_env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        )
        .with_control(separate::PassControl::new(
            crate::settings::CutSettings::default(),
            20,
            None,
        ));
        let mut tight_work = 0_u64;
        let _tight_idx =
            flow_vub::VarBoundsIndex::build(&tight_env, &bases, &mut tight_work).unwrap();
        assert!(tight_work > 0, "VUB scan must meter work");
        assert!(
            tight_work <= 12,
            "VarBoundsIndex tight setup work {tight_work} exceeded 3/5 of Flow budget (12)"
        );

        // 3. With empty `bases`, uncached `find_vub_row_premise` lookups are metered up to 3/5 cap.
        let mut lookup_work = 0_u64;
        let lookup_idx = flow_vub::VarBoundsIndex::build(&env, &[], &mut lookup_work).unwrap();
        assert!(!lookup_idx.links(cont).is_empty());
        assert!(
            lookup_work > 10,
            "uncached VUB lookups should meter beyond scan-only work (10), got {lookup_work}"
        );
        assert!(
            lookup_work <= 24,
            "VarBoundsIndex lookup work {lookup_work} exceeded 3/5 of Flow budget (24)"
        );
    }

    #[test]
    fn flow_vub_accepts_probing_implications_without_support_outside_vipr_mode() {
        let mut b = builder::Builder::new();
        let bin = b.add_binary().unwrap();
        let cont = b.add_continuous(0, 100).unwrap();
        b.add_level(
            objective::Sense::Minimize,
            [(cont, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = b.build().unwrap();
        let mut st = structure::Structure::new();
        st.implications.insert(structure::ImplicationEdge {
            trigger: trail::Literal::new(bin, domain::Side::Upper, 0),
            implied: trail::Literal::new(cont, domain::Side::Upper, 10),
            support: None,
            validity: prob.validity(),
        });
        let col_sides: Vec<_> = prob
            .columns()
            .iter()
            .map(|(_, c)| exact::BoundSides::from_column(c))
            .collect();
        let row_sides = Vec::new();
        let point = vec![0.5_f64, 60.0_f64];

        let env_std = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        );
        let mut work_std = 0_u64;
        let idx_std = flow_vub::VarBoundsIndex::build(&env_std, &[], &mut work_std).unwrap();
        let links = idx_std.links(cont);
        assert_eq!(links.len(), 1);
        let link = links.first().expect("one VUB link");
        assert_eq!(link.vub, Some((10, 100)));
        assert!(link.vub_rows.is_empty());

        let env_vipr = env_std.with_certified(policy::CertifiedMode::Vipr);
        let mut work_vipr = 0_u64;
        let idx_vipr = flow_vub::VarBoundsIndex::build(&env_vipr, &[], &mut work_vipr).unwrap();
        assert!(idx_vipr.links(cont).is_empty());
    }

    #[test]
    fn flow_vub_skips_premiseless_vlbs_before_charging_and_thins_cached_vub_metering() {
        let tag = |i| constraint::Origin::Model(constraint::Tag::new(i));
        let mut b = builder::Builder::new();
        let mut bins = Vec::new();
        let cont = b.add_continuous(0, 10_000).unwrap();
        for i in 0..320_usize {
            let bin = b.add_binary().unwrap();
            bins.push(bin);
            b.add_linear_domain(
                vec![(cont, 1), (bin, -100)],
                domain::Range::AtMost(0),
                tag(u32::try_from(i).unwrap_or(0)),
            )
            .unwrap();
        }
        b.add_level(
            objective::Sense::Minimize,
            [(cont, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = b.build().unwrap();
        let st = structure::Structure::new();
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let point = vec![0.5_f64; prob.columns().len()];

        let mut derived = crate::vub::DerivedVubIndex::from_bases(
            &prob,
            &col_sides,
            prob.validity(),
            None,
            &bases,
        );
        // Add VLB entries lacking `derived_vlb_premise`: they must be skipped before charging work.
        for &bin in &bins {
            derived.vlb_table.insert(structure::VubEntry {
                variable: cont,
                binary: bin,
                factor: 5,
                offset: 0,
                validity: prob.validity(),
            });
        }
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        )
        .with_derived_vubs(&derived)
        .with_control(separate::PassControl::new(
            crate::settings::CutSettings::default(),
            200,
            None,
        ));
        let mut work = 0_u64;
        let idx = flow_vub::VarBoundsIndex::build(&env, &bases, &mut work).unwrap();
        assert_eq!(idx.links(cont).len(), 320);
        // 320 cached VUBs metered at 1/8 = 40 WU; 320 premiseless VLBs cost 0 WU.
        assert_eq!(work, 40);
    }

    #[test]
    fn flow_vub_links_hold_one_distinct_foreign_literal_each_across_ladder() {
        let tag = |i| constraint::Origin::Model(constraint::Tag::new(i));
        for k in 1..=3_usize {
            let mut b = builder::Builder::new();
            let cont = b.add_continuous(0, 1_000).unwrap();
            let mut bins = Vec::new();
            for i in 0..k {
                let bin = b.add_binary().unwrap();
                bins.push(bin);
                let factor = i64::try_from(i).unwrap_or(0).saturating_add(1) * 10;
                // Both a VUB and a VLB on the same (column, literal) pair must merge into one link.
                b.add_linear_domain(
                    vec![(cont, 1), (bin, -factor)],
                    domain::Range::AtMost(0),
                    tag(u32::try_from(2 * i).unwrap_or(0)),
                )
                .unwrap();
                b.add_linear_domain(
                    vec![(cont, 1), (bin, -1)],
                    domain::Range::AtLeast(0),
                    tag(u32::try_from(2 * i + 1).unwrap_or(0)),
                )
                .unwrap();
            }
            b.add_level(
                objective::Sense::Minimize,
                [(cont, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
            let prob = b.build().unwrap();
            let st = structure::Structure::new();
            let col_sides = exact::read_col_bound_sides(&prob);
            let row_sides = exact::read_row_bound_sides(&prob);
            let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
            let point = vec![0.5_f64; prob.columns().len()];
            let derived = crate::vub::DerivedVubIndex::from_bases(
                &prob,
                &col_sides,
                prob.validity(),
                None,
                &bases,
            );
            let env = separate::SeparationEnv::new(
                separate::ModelContext::new(&prob, &st),
                separate::RelaxationState::new(&col_sides, &row_sides, &point),
                separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
            )
            .with_derived_vubs(&derived);
            let mut work = 0_u64;
            let idx = flow_vub::VarBoundsIndex::build(&env, &bases, &mut work).unwrap();
            assert_eq!(idx.links(cont).len(), k);
            for col in std::iter::once(cont).chain(bins.iter().copied()) {
                let links = idx.links(col);
                assert!(links.iter().all(|l| l.literal.column != col));
                assert!(
                    links
                        .iter()
                        .zip(links.iter().skip(1))
                        .all(|(a, b)| a.literal < b.literal)
                );
            }
        }
    }

    #[test]
    fn flow_vub_local_binary_premises_record_correct_upper_bound_need() {
        use milp_core::space::node as space_node;
        use milp_core::space::validity;
        use milp_model::kernel::cut_proof;

        let tag = |i| constraint::Origin::Model(constraint::Tag::new(i));
        let mut b = builder::Builder::new();
        // Global domain [0, 5] so [0, 1] is strictly local.
        let y_imp_one = b.add_integer(0, 5).unwrap();
        let y_imp_zero = b.add_integer(0, 5).unwrap();
        let y_vlb_pos = b.add_integer(0, 5).unwrap();
        let y_vlb_neg = b.add_integer(0, 5).unwrap();
        let x = b.add_continuous(0, 100).unwrap();
        let r_pos = b
            .add_linear_domain(
                vec![(x, 1), (y_vlb_pos, -10)],
                domain::Range::AtLeast(0),
                tag(0),
            )
            .unwrap();
        let r_neg = b
            .add_linear_domain(
                vec![(x, 1), (y_vlb_neg, 10)],
                domain::Range::AtLeast(10),
                tag(1),
            )
            .unwrap();
        b.add_level(
            objective::Sense::Minimize,
            [(x, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = b.build().unwrap();
        let mut col_sides = exact::read_col_bound_sides(&prob);
        for &bin in &[y_imp_one, y_imp_zero, y_vlb_pos, y_vlb_neg] {
            if let Some(slot) = col_sides.get_mut(bin.slot()) {
                *slot = exact::BoundSides::new(
                    domain::Bounds::new(0, 1).unwrap(),
                    exact::SideAuthority::Exact,
                    exact::SideAuthority::Exact,
                );
            }
        }
        let row_sides = exact::read_row_bound_sides(&prob);
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let root_id = space_node::NodeId::new(0, 0);
        let child_id = space_node::NodeId::new(0, 1);
        let local_val = validity::Validity::below(child_id);
        let mut st = structure::Structure::new();
        st.implications.insert(structure::ImplicationEdge {
            trigger: trail::Literal::new(y_imp_one, domain::Side::Lower, 1),
            implied: trail::Literal::new(x, domain::Side::Upper, 10),
            support: None,
            validity: local_val,
        });
        st.implications.insert(structure::ImplicationEdge {
            trigger: trail::Literal::new(y_imp_zero, domain::Side::Upper, 0),
            implied: trail::Literal::new(x, domain::Side::Upper, 10),
            support: None,
            validity: local_val,
        });
        let _ = (r_pos, r_neg);
        let point = vec![0.5_f64; prob.columns().len()];
        let root_lin = space_node::Lineage::root(root_id);
        let lineage = space_node::Lineage::below(&root_lin, child_id);
        let scope = separate::SeparationScope::root(local_val, objective::LevelId::new(0))
            .with_lineage(Some(&lineage));
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            scope,
        );
        let mut work = 0_u64;
        let idx = flow_vub::VarBoundsIndex::build(&env, &bases, &mut work).unwrap();
        let links = idx.links(x);
        let has_upper_one = |cols: &[(cut_proof::ColumnPremise, i128)], col| {
            cols.iter()
                .any(|(cp, _)| cp.column == col && cp.side == domain::Side::Upper && cp.value == 1)
        };

        let link_imp_one = links
            .iter()
            .find(|l| l.literal.column == y_imp_one)
            .expect("imp_one link");
        assert!(has_upper_one(&link_imp_one.vub_cols, y_imp_one));

        let link_imp_zero = links
            .iter()
            .find(|l| l.literal.column == y_imp_zero)
            .expect("imp_zero link");
        assert!(!has_upper_one(&link_imp_zero.vub_cols, y_imp_zero));

        let link_vlb_pos = links
            .iter()
            .find(|l| l.literal.column == y_vlb_pos)
            .expect("vlb_pos link");
        assert!(has_upper_one(&link_vlb_pos.vlb_cols, y_vlb_pos));

        let link_vlb_neg = links
            .iter()
            .find(|l| l.literal.column == y_vlb_neg)
            .expect("vlb_neg link");
        assert!(!has_upper_one(&link_vlb_neg.vlb_cols, y_vlb_neg));
    }

    #[test]
    fn flow_vub_and_vlb_keep_single_origin_premise_when_incomparable() {
        use std::collections::BTreeMap;

        use milp_model::kernel::cut_proof;

        let tag = |i| constraint::Origin::Model(constraint::Tag::new(i));
        let mut b = builder::Builder::new();
        let y = b.add_binary().unwrap();
        let x = b.add_continuous(0, 100).unwrap();
        let row_a = b
            .add_linear_domain(vec![(x, 1), (y, -10)], domain::Range::AtMost(0), tag(0))
            .unwrap();
        let row_b = b
            .add_linear_domain(vec![(x, 1), (y, -4)], domain::Range::AtMost(2), tag(1))
            .unwrap();
        let row_c = b
            .add_linear_domain(vec![(x, 1), (y, -6)], domain::Range::AtLeast(0), tag(2))
            .unwrap();
        let row_d = b
            .add_linear_domain(vec![(x, 1), (y, -2)], domain::Range::AtLeast(2), tag(3))
            .unwrap();
        b.add_level(
            objective::Sense::Minimize,
            [(x, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = b.build().unwrap();
        let st = structure::Structure::new();
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let lit = structure::BinaryLiteral::new(y, structure::BinaryPolarity::One);
        let prem = |id| {
            vec![(
                cut_proof::RowPremise::problem(id, domain::Side::Upper, 1, 0),
                1_i128,
            )]
        };
        let row_id = |rows: &[(cut_proof::RowPremise, i128)]| match rows.first() {
            Some((cut_proof::RowPremise::Problem { constraint, .. }, _)) => Some(*constraint),
            _ => None,
        };

        // End-to-end check through VarBoundsIndex::build in VIPR mode.
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let derived = crate::vub::DerivedVubIndex::from_bases(
            &prob,
            &col_sides,
            prob.validity(),
            None,
            &bases,
        );
        for &(y_val, exp_vub, exp_vub_row, exp_vlb, exp_vlb_row) in &[
            (0.2_f64, (0, 10), row_a, (2, 4), row_d),
            (0.8_f64, (2, 6), row_b, (0, 6), row_c),
        ] {
            let point = vec![y_val, 3.0_f64];
            let env = separate::SeparationEnv::new(
                separate::ModelContext::new(&prob, &st),
                separate::RelaxationState::new(&col_sides, &row_sides, &point),
                separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
            )
            .with_derived_vubs(&derived)
            .with_certified(policy::CertifiedMode::Vipr);
            let mut work = 0_u64;
            let idx = flow_vub::VarBoundsIndex::build(&env, &bases, &mut work).unwrap();
            let link = idx
                .links(x)
                .iter()
                .find(|l| l.literal == lit)
                .expect("link for (x, y=1)");
            assert_eq!(link.vub, Some(exp_vub));
            assert_eq!(link.vub_rows.len(), 1);
            assert_eq!(row_id(&link.vub_rows), Some(exp_vub_row));
            assert_eq!(link.vlb, Some(exp_vlb));
            assert_eq!(link.vlb_rows.len(), 1);
            assert_eq!(row_id(&link.vlb_rows), Some(exp_vlb_row));
        }

        // Order-independence and tie-breaking check directly against record_vub / record_vlb.
        for &(y_val, exp_vub, exp_vub_row, exp_vlb, exp_vlb_row) in &[
            (0.2_f64, (0, 10), row_a, (2, 4), row_d),
            (0.8_f64, (2, 6), row_b, (0, 6), row_c),
        ] {
            let point = vec![y_val, 3.0_f64];
            let env = separate::SeparationEnv::new(
                separate::ModelContext::new(&prob, &st),
                separate::RelaxationState::new(&col_sides, &row_sides, &point),
                separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
            );
            for reversed in [false, true] {
                let mut raw = BTreeMap::new();
                let vubs = [(0, 10, row_a), (2, 6, row_b)];
                let vlbs = [(0, 6, row_c), (2, 4, row_d)];
                let vub_iter: Box<dyn Iterator<Item = &(i128, i128, constraint::Id)>> = if reversed
                {
                    Box::new(vubs.iter().rev())
                } else {
                    Box::new(vubs.iter())
                };
                for &(lo, hi, r) in vub_iter {
                    super::record_vub(
                        &mut raw,
                        &env,
                        super::BoundRecord {
                            col: x,
                            lit,
                            lo,
                            hi,
                            scope: prob.validity(),
                            rows: prem(r),
                            cols: Vec::new(),
                        },
                    );
                }
                let vlb_iter: Box<dyn Iterator<Item = &(i128, i128, constraint::Id)>> = if reversed
                {
                    Box::new(vlbs.iter().rev())
                } else {
                    Box::new(vlbs.iter())
                };
                for &(lo, hi, r) in vlb_iter {
                    super::record_vlb(
                        &mut raw,
                        &env,
                        super::BoundRecord {
                            col: x,
                            lit,
                            lo,
                            hi,
                            scope: prob.validity(),
                            rows: prem(r),
                            cols: Vec::new(),
                        },
                    );
                }
                let entry = raw.get(&(x, lit)).expect("entry");
                assert_eq!(entry.vub, Some(exp_vub));
                assert_eq!(entry.vub_rows, prem(exp_vub_row));
                assert_eq!(entry.vlb, Some(exp_vlb));
                assert_eq!(entry.vlb_rows, prem(exp_vlb_row));
            }
        }

        // Exact LP evaluation tie at y = 0.5: (0, 10) vs (2, 8) both evaluate to 5.0.
        // Order-independent span tie-break picks (2, 8) for VUB and (0, 10) for VLB.
        let tie_point = vec![0.5_f64, 5.0_f64];
        let tie_env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &tie_point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        );
        for reversed in [false, true] {
            let mut raw = BTreeMap::new();
            let pair = [(0, 10, row_a), (2, 8, row_b)];
            let iter: Box<dyn Iterator<Item = &(i128, i128, constraint::Id)>> = if reversed {
                Box::new(pair.iter().rev())
            } else {
                Box::new(pair.iter())
            };
            for &(lo, hi, r) in iter {
                super::record_vub(
                    &mut raw,
                    &tie_env,
                    super::BoundRecord {
                        col: x,
                        lit,
                        lo,
                        hi,
                        scope: prob.validity(),
                        rows: prem(r),
                        cols: Vec::new(),
                    },
                );
                super::record_vlb(
                    &mut raw,
                    &tie_env,
                    super::BoundRecord {
                        col: x,
                        lit,
                        lo,
                        hi,
                        scope: prob.validity(),
                        rows: prem(r),
                        cols: Vec::new(),
                    },
                );
            }
            let entry = raw.get(&(x, lit)).expect("tie entry");
            assert_eq!(entry.vub, Some((2, 8)));
            assert_eq!(entry.vub_rows, prem(row_b));
            assert_eq!(entry.vlb, Some((0, 10)));
            assert_eq!(entry.vlb_rows, prem(row_a));
        }

        // Exact LP evaluation tie prefers non-empty proof premises over empty premises.
        let mut raw_prem = BTreeMap::new();
        super::record_vub(
            &mut raw_prem,
            &tie_env,
            super::BoundRecord {
                col: x,
                lit,
                lo: 2,
                hi: 8,
                scope: prob.validity(),
                rows: Vec::new(),
                cols: Vec::new(),
            },
        );
        super::record_vub(
            &mut raw_prem,
            &tie_env,
            super::BoundRecord {
                col: x,
                lit,
                lo: 0,
                hi: 10,
                scope: prob.validity(),
                rows: prem(row_a),
                cols: Vec::new(),
            },
        );
        let entry_prem = raw_prem.get(&(x, lit)).expect("prem tie entry");
        assert_eq!(entry_prem.vub, Some((0, 10)));
        assert_eq!(entry_prem.vub_rows, prem(row_a));
    }
}
