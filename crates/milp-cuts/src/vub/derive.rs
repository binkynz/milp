//! Dynamic two-variable VUB/VLB index extraction from base inequalities and implications.

use std::collections::{BTreeMap, BTreeSet};

use milp_core::clock;
use milp_core::domain;
use milp_core::problem::{self, column, constraint, objective};
use milp_core::space::{node as space_node, validity};
use milp_core::util;
use milp_model::kernel::{cut_proof as cp, structure};

use crate::env;
use crate::exact;
type DerivedVubKey = (column::Id, column::Id, i128, i128);
type DerivedVubPremise = (Vec<(cp::RowPremise, i128)>, validity::Validity);
type DerivedVubMap = BTreeMap<DerivedVubKey, DerivedVubPremise>;
type DerivedImpPremiseMap = BTreeMap<DerivedVubKey, (cp::ColumnPremise, validity::Validity)>;

/// Work budget, mutable spend accumulator, and cancellation token for deriving VUB indices.
#[non_exhaustive]
pub(crate) struct DerivedWorkMeter<'a> {
    /// Maximum allowed cumulative work units.
    pub(crate) budget: u64,
    /// Shared cumulative work counter incremented by derivation scans.
    pub(crate) work: &'a mut u64,
    /// Optional cooperative cancellation token.
    pub(crate) cancel: Option<&'a clock::CancelToken>,
}

impl<'a> DerivedWorkMeter<'a> {
    /// Creates a [`DerivedWorkMeter`] from budget, shared counter, and optional cancel token.
    #[must_use]
    pub(crate) const fn new(
        budget: u64,
        work: &'a mut u64,
        cancel: Option<&'a clock::CancelToken>,
    ) -> Self {
        Self {
            budget,
            work,
            cancel,
        }
    }
}

/// Dynamically derived two-variable VUB/VLB tables paired with exact support row premises.
#[non_exhaustive]
#[derive(Clone, Debug, Default)]
pub struct DerivedVubIndex {
    /// Extracted VUB entries (`variable <= factor * binary + offset`) indexed by target column.
    pub table: structure::VubTable,
    /// Extracted VLB entries (`variable >= factor * binary + offset`) indexed by target column.
    pub vlb_table: structure::VubTable,
    premises: DerivedVubMap,
    vlb_premises: DerivedVubMap,
    imp_premises: DerivedImpPremiseMap,
}

impl DerivedVubIndex {
    /// Extracts valid `var <= factor * bin + offset` (VUB) and `var >= factor * bin + offset`
    /// (VLB) entries from two-variable base inequalities, including binary-binary and
    /// non-divisible rows.
    #[must_use]
    pub fn from_bases(
        problem: &problem::Problem,
        col_sides: &[exact::BoundSides],
        scope_validity: validity::Validity,
        lineage: Option<&space_node::Lineage>,
        bases: env::BaseSlices<'_>,
    ) -> Self {
        let mut work = 0_u64;
        Self::from_bases_budgeted(
            problem,
            col_sides,
            env::SeparationScope::root(scope_validity, objective::LevelId::new(0))
                .with_lineage(lineage),
            bases,
            DerivedWorkMeter::new(u64::MAX, &mut work, None),
        )
        .unwrap_or_default()
    }

    /// Extracts valid two-variable VUB and VLB entries from `bases` under `meter`.
    #[must_use]
    pub(crate) fn from_bases_budgeted(
        problem: &problem::Problem,
        col_sides: &[exact::BoundSides],
        scope: env::SeparationScope<'_>,
        bases: env::BaseSlices<'_>,
        meter: DerivedWorkMeter<'_>,
    ) -> Option<Self> {
        let mut table = structure::VubTable::new();
        let mut vlb_table = structure::VubTable::new();
        let mut premises: DerivedVubMap = BTreeMap::new();
        let mut vlb_premises: DerivedVubMap = BTreeMap::new();

        'bases: for (idx, base) in bases.iter().enumerate() {
            if clock::CancelToken::any_cancelled(meter.cancel) {
                return None;
            }
            if *meter.work >= meter.budget {
                break;
            }
            if idx.is_multiple_of(8) {
                *meter.work = meter.work.saturating_add(1);
            }
            if base.derivation.len() != 2 {
                continue;
            }
            let mut it = base.derivation.terms();
            let (Some((c0, a0)), Some((c1, a1)), None) = (it.next(), it.next(), it.next()) else {
                continue;
            };
            if a0 == 0 || a1 == 0 {
                continue;
            }
            let b0 = env::is_binary_column(problem, col_sides, c0);
            let b1 = env::is_binary_column(problem, col_sides, c1);
            let pairs: [(column::Id, i128, column::Id, i128); 2];
            let pair_count = match (b0, b1) {
                (true, false) => {
                    pairs = [(c0, a0, c1, a1), (c0, 0, c1, 0)];
                    1_usize
                }
                (false, true) => {
                    pairs = [(c1, a1, c0, a0), (c0, 0, c1, 0)];
                    1_usize
                }
                (true, true) => {
                    pairs = [(c0, a0, c1, a1), (c1, a1, c0, a0)];
                    2_usize
                }
                (false, false) => continue,
            };
            let upper = base.derivation.upper();

            for &(bin, a_bin, var, a_var) in pairs.iter().take(pair_count) {
                let Some(abs_var) = a_var.checked_abs() else {
                    continue;
                };
                if abs_var == 0 || a_bin == 0 {
                    continue;
                }
                let is_divisible = upper % abs_var == 0 && a_bin % abs_var == 0;
                if !is_divisible && !env::is_global_binary_column(problem, bin) {
                    continue;
                }
                let Some(scaled_rows) = super::scale_vub_rows_unscaled(&base.rows, abs_var) else {
                    continue;
                };
                // One ordered-map probe or insert plus the scaled premise rows copied into it;
                // a pair the remaining budget cannot pay for ends the build, keeping the pairs
                // already recorded, so the meter never passes its budget.
                let record_ops = util::sat_u64(scaled_rows.len()).saturating_add(1);
                if meter.work.saturating_add(record_ops) > meter.budget {
                    break 'bases;
                }
                *meter.work = meter.work.saturating_add(record_ops);
                let Some(validity) = (if env::is_global_binary_column(problem, bin) {
                    Some(base.validity)
                } else {
                    env::join_validity(base.validity, scope.validity, scope.lineage)
                }) else {
                    continue;
                };

                if a_var > 0 {
                    let Some(u0) = super::ceil_div_i128(upper, abs_var) else {
                        continue;
                    };
                    let Some(u1) = upper
                        .checked_sub(a_bin)
                        .and_then(|n| super::ceil_div_i128(n, abs_var))
                    else {
                        continue;
                    };
                    let Some(factor) = u1.checked_sub(u0) else {
                        continue;
                    };
                    if factor == 0 {
                        continue;
                    }
                    let key = (var, bin, factor, u0);
                    if premises.contains_key(&key) {
                        continue;
                    }
                    table.insert(structure::VubEntry {
                        variable: var,
                        binary: bin,
                        factor,
                        offset: u0,
                        validity,
                    });
                    premises.insert(key, (scaled_rows, base.validity));
                } else {
                    let Some(neg_upper) = upper.checked_neg() else {
                        continue;
                    };
                    let l0 = neg_upper.div_euclid(abs_var);
                    let Some(l1_num) = a_bin.checked_sub(upper) else {
                        continue;
                    };
                    let l1 = l1_num.div_euclid(abs_var);
                    let Some(factor) = l1.checked_sub(l0) else {
                        continue;
                    };
                    if factor == 0 {
                        continue;
                    }
                    let key = (var, bin, factor, l0);
                    if vlb_premises.contains_key(&key) {
                        continue;
                    }
                    vlb_table.insert(structure::VubEntry {
                        variable: var,
                        binary: bin,
                        factor,
                        offset: l0,
                        validity,
                    });
                    vlb_premises.insert(key, (scaled_rows, base.validity));
                }
            }
        }

        Some(Self {
            table,
            vlb_table,
            premises,
            vlb_premises,
            imp_premises: BTreeMap::new(),
        })
    }

    /// Metered merge of static formulation [`structure::VubTable`] entries into `self.table`
    /// without duplicating `(variable, binary, factor, offset)` records already extracted from
    /// base rows, indexing any missing static VUB row premises in a single linear pass over
    /// `problem`, bounded by `work_budget` and `cancel`.
    pub(crate) fn merge_vub_table_budgeted(
        &mut self,
        problem: &problem::Problem,
        vubs: &structure::VubTable,
        work_budget: u64,
        work: &mut u64,
        cancel: Option<&clock::CancelToken>,
    ) -> Option<()> {
        if clock::CancelToken::any_cancelled(cancel) {
            return None;
        }
        let mut missing_by_pair: BTreeMap<(column::Id, column::Id), Vec<structure::VubEntry>> =
            BTreeMap::new();
        // Existing table records keyed by `(variable, binary, factor, offset)`, seeded once per
        // variable on first touch so each duplicate test is one ordered lookup rather than a scan
        // over every record already held for that variable.
        let mut held: BTreeMap<DerivedVubKey, Vec<validity::Validity>> = BTreeMap::new();
        let mut seeded: BTreeSet<column::Id> = BTreeSet::new();
        for (idx, vub) in super::iter_all_vubs(problem, vubs).enumerate() {
            if clock::CancelToken::any_cancelled(cancel) {
                return None;
            }
            if *work >= work_budget {
                break;
            }
            if idx.is_multiple_of(8) {
                *work = work.saturating_add(1);
            }
            let key = (vub.variable, vub.binary, vub.factor, vub.offset);
            let already_present = self.premises.contains_key(&key) || {
                if seeded.insert(vub.variable) {
                    // Seeding copies each held record once, at the per-8-element rate this
                    // meter charges for its other passes; the lookup below rides on the
                    // per-record charge above, like the premise lookup beside it.
                    let existing_entries = self.table.entries_of(vub.variable);
                    *work = work.saturating_add(util::sat_u64(existing_entries.len().div_ceil(8)));
                    for existing in existing_entries {
                        held.entry((
                            existing.variable,
                            existing.binary,
                            existing.factor,
                            existing.offset,
                        ))
                        .or_default()
                        .push(existing.validity);
                    }
                }
                held.get(&key)
                    .is_some_and(|scopes| scopes.contains(&vub.validity))
            };
            if !already_present {
                self.table.insert(*vub);
                held.entry(key).or_default().push(vub.validity);
            }
            if !self.premises.contains_key(&key) {
                missing_by_pair
                    .entry((vub.variable, vub.binary))
                    .or_default()
                    .push(*vub);
            }
        }
        if missing_by_pair.is_empty() || *work >= work_budget {
            return Some(());
        }

        // Index missing static VUB row premises in a single pass over 2-variable linear constraints.
        let prob_val = problem.validity();
        for (idx, (cid, con)) in problem.constraints().iter().enumerate() {
            if clock::CancelToken::any_cancelled(cancel) {
                return None;
            }
            if *work >= work_budget {
                break;
            }
            if idx.is_multiple_of(8) {
                *work = work.saturating_add(1);
            }
            let constraint::ConstraintKind::Linear(lin) = con.kind() else {
                continue;
            };
            if lin.terms().len() != 2 {
                continue;
            }
            let (Some(&(c0, a0)), Some(&(c1, a1))) = (lin.terms().first(), lin.terms().get(1))
            else {
                continue;
            };
            let (lo_opt, hi_opt) = lin.range().bounds();
            for (var, ax_i64, bin, ab_i64) in [(c0, a0, c1, a1), (c1, a1, c0, a0)] {
                let Some(cands) = missing_by_pair.get(&(var, bin)) else {
                    continue;
                };
                let ax = i128::from(ax_i64);
                let ab = i128::from(ab_i64);
                for &vub in cands {
                    let key = (vub.variable, vub.binary, vub.factor, vub.offset);
                    if self.premises.contains_key(&key) {
                        continue;
                    }
                    if ax > 0
                        && let Some(hi) = hi_opt
                        && let Some(expected_ab) =
                            ax.checked_mul(vub.factor).and_then(i128::checked_neg)
                        && let Some(expected_hi) = ax.checked_mul(vub.offset)
                        && ab == expected_ab
                        && i128::from(hi) == expected_hi
                        && let Ok(div_i64) = i64::try_from(ax)
                    {
                        self.premises.insert(
                            key,
                            (
                                vec![(
                                    cp::RowPremise::problem(cid, domain::Side::Upper, div_i64, hi),
                                    1,
                                )],
                                prob_val,
                            ),
                        );
                    } else if ax < 0
                        && let Some(lo) = lo_opt
                        && let Some(neg_ax) = ax.checked_neg()
                        && let Some(expected_ab) = neg_ax.checked_mul(vub.factor)
                        && let Some(expected_lo) = ax.checked_mul(vub.offset)
                        && ab == expected_ab
                        && i128::from(lo) == expected_lo
                        && let Ok(div_i64) = i64::try_from(neg_ax)
                    {
                        self.premises.insert(
                            key,
                            (
                                vec![(
                                    cp::RowPremise::problem(cid, domain::Side::Lower, div_i64, lo),
                                    1,
                                )],
                                prob_val,
                            ),
                        );
                    }
                }
            }
        }

        Some(())
    }

    /// Seeds binary-to-bound VUB/VLB entries and column-premise metadata from
    /// [`structure::ImplicationTable`] under `meter`.
    pub(crate) fn seed_implications(
        &mut self,
        model: env::ModelContext<'_>,
        col_sides: &[exact::BoundSides],
        scope: env::SeparationScope<'_>,
        meter: DerivedWorkMeter<'_>,
    ) -> Option<u64> {
        let problem = model.problem;
        let st = model.structure;
        let mut ops = 0_u64;
        type ValidityOrdKey = (u8, u32, validity::Region);

        fn validity_ord_key(v: validity::Validity) -> ValidityOrdKey {
            let (kind, level) = match v.reach() {
                validity::Reach::AllLevels => (0, 0),
                validity::Reach::Level(id) => (1, id.get()),
                validity::Reach::After(id) => (2, id.get()),
            };

            (kind, level, v.region())
        }

        let mut seen_vub: BTreeSet<(DerivedVubKey, ValidityOrdKey)> =
            super::iter_all_vubs(problem, &self.table)
                .map(|e| {
                    (
                        (e.variable, e.binary, e.factor, e.offset),
                        validity_ord_key(e.validity),
                    )
                })
                .collect();
        let mut seen_vlb: BTreeSet<(DerivedVubKey, ValidityOrdKey)> =
            super::iter_all_vubs(problem, &self.vlb_table)
                .map(|e| {
                    (
                        (e.variable, e.binary, e.factor, e.offset),
                        validity_ord_key(e.validity),
                    )
                })
                .collect();

        for (idx, edge) in st.implications.edges().iter().enumerate() {
            if clock::CancelToken::any_cancelled(meter.cancel) {
                return None;
            }
            if *meter.work >= meter.budget {
                break;
            }
            ops = ops.saturating_add(1);
            if idx.is_multiple_of(4) {
                *meter.work = meter.work.saturating_add(1);
            }
            if !structure::is_valid_at(edge.validity, scope.level, scope.lineage) {
                continue;
            }
            let Some((trig_col, trig_on_one)) = env::edge_implied_binary_trigger(edge) else {
                continue;
            };
            if !env::is_binary_column(problem, col_sides, trig_col) {
                continue;
            }
            let var = edge.implied.column;
            if var == trig_col {
                continue;
            }
            let Some(sides) = col_sides.get(var.slot()) else {
                continue;
            };
            let Some(mut joined) = env::join_validity(edge.validity, scope.validity, scope.lineage)
            else {
                continue;
            };
            if !env::is_global_binary_column(problem, trig_col) {
                let Some(local_joined) = env::join_validity(joined, scope.validity, scope.lineage)
                else {
                    continue;
                };
                joined = local_joined;
            }
            match edge.implied.side {
                domain::Side::Upper => {
                    let Some(glob_u) = sides.exact_upper() else {
                        continue;
                    };
                    if edge.implied.value >= glob_u {
                        continue;
                    }
                    if !env::column_bound_is_global(problem, var, domain::Side::Upper, glob_u) {
                        let Some(local_joined) =
                            env::join_validity(joined, scope.validity, scope.lineage)
                        else {
                            continue;
                        };
                        joined = local_joined;
                    }
                    let u_imp = i128::from(edge.implied.value);
                    let u_glob = i128::from(glob_u);
                    let Some((factor, offset)) = (if trig_on_one {
                        u_imp.checked_sub(u_glob).map(|f| (f, u_glob))
                    } else {
                        u_glob.checked_sub(u_imp).map(|f| (f, u_imp))
                    }) else {
                        continue;
                    };
                    if factor == 0 {
                        continue;
                    }
                    let key = (var, trig_col, factor, offset);
                    if seen_vub.insert((key, validity_ord_key(joined))) {
                        self.table.insert(structure::VubEntry {
                            variable: var,
                            binary: trig_col,
                            factor,
                            offset,
                            validity: joined,
                        });
                    }
                    self.imp_premises.entry(key).or_insert((
                        cp::ColumnPremise::new(var, domain::Side::Upper, glob_u),
                        edge.validity,
                    ));
                }
                domain::Side::Lower => {
                    let Some(glob_l) = sides.exact_lower() else {
                        continue;
                    };
                    if edge.implied.value <= glob_l {
                        continue;
                    }
                    if !env::column_bound_is_global(problem, var, domain::Side::Lower, glob_l) {
                        let Some(local_joined) =
                            env::join_validity(joined, scope.validity, scope.lineage)
                        else {
                            continue;
                        };
                        joined = local_joined;
                    }
                    let l_imp = i128::from(edge.implied.value);
                    let l_glob = i128::from(glob_l);
                    let Some((factor, offset)) = (if trig_on_one {
                        l_imp.checked_sub(l_glob).map(|f| (f, l_glob))
                    } else {
                        l_glob.checked_sub(l_imp).map(|f| (f, l_imp))
                    }) else {
                        continue;
                    };
                    if factor == 0 {
                        continue;
                    }
                    let key = (var, trig_col, factor, offset);
                    if seen_vlb.insert((key, validity_ord_key(joined))) {
                        self.vlb_table.insert(structure::VubEntry {
                            variable: var,
                            binary: trig_col,
                            factor,
                            offset,
                            validity: joined,
                        });
                    }
                }
            }
        }

        Some(ops.div_ceil(4))
    }

    /// Returns `true` when either the VUB or VLB derived table contains at least one entry.
    #[must_use]
    pub(crate) fn has_any(&self, problem: &problem::Problem) -> bool {
        super::iter_all_vubs(problem, &self.table).next().is_some()
            || super::iter_all_vubs(problem, &self.vlb_table)
                .next()
                .is_some()
    }

    pub(crate) fn lookup(
        &self,
        vub: structure::VubEntry,
    ) -> Option<(&[(cp::RowPremise, i128)], validity::Validity)> {
        self.premises
            .get(&(vub.variable, vub.binary, vub.factor, vub.offset))
            .map(|(rows, val)| (rows.as_slice(), *val))
    }

    pub(crate) fn lookup_vlb(
        &self,
        vlb: structure::VubEntry,
    ) -> Option<(&[(cp::RowPremise, i128)], validity::Validity)> {
        self.vlb_premises
            .get(&(vlb.variable, vlb.binary, vlb.factor, vlb.offset))
            .map(|(rows, val)| (rows.as_slice(), *val))
    }

    pub(crate) fn lookup_implication(
        &self,
        vub: structure::VubEntry,
    ) -> Option<(cp::ColumnPremise, validity::Validity)> {
        self.imp_premises
            .get(&(vub.variable, vub.binary, vub.factor, vub.offset))
            .copied()
    }
}

#[cfg(test)]
mod tests {
    use milp_core::problem::{builder, constraint, objective};
    use milp_core::{clock, domain};
    use milp_model::kernel::{model, structure};

    use crate::{env, exact, vub};

    #[test]
    fn derived_vub_index_extracts_and_resolves_row_premises() {
        let mut b = builder::Builder::new();
        let bin = b.add_binary().expect("bin");
        let cont = b.add_continuous(0, 100).expect("cont");
        b.add_linear_domain(
            vec![(cont, 2), (bin, -10)],
            domain::Range::AtMost(20),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("vub_row");
        b.add_level(
            objective::Sense::Minimize,
            [(cont, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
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
        let bases = env::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let derived = vub::DerivedVubIndex::from_bases(
            &prob,
            &col_sides,
            prob.validity(),
            None,
            env::BaseSlices::new(&bases),
        );
        let point = vec![0.4_f64, 5.0_f64];
        let sep_env = env::SeparationEnv::new(
            env::ModelContext::new(&prob, &st),
            env::RelaxationState::new(&col_sides, &row_sides, &point),
            env::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        )
        .with_derived_vubs(&derived);

        let entries: Vec<_> = vub::iter_all_vubs(&prob, sep_env.vubs()).collect();
        assert_eq!(entries.len(), 1);
        let entry = *entries.first().expect("entry");
        assert_eq!(entry.variable, cont);
        assert_eq!(entry.binary, bin);
        assert_eq!(entry.factor, 5);
        assert_eq!(entry.offset, 10);

        let (premises, _) = vub::find_vub_row_premise(&sep_env, env::BaseSlices::default(), *entry)
            .expect("premise");
        assert_eq!(premises.len(), 1);
    }

    #[test]
    fn derived_vub_index_handles_binary_binary_non_divisible_vlb_and_structure_merge() {
        let mut b = builder::Builder::new();
        let y0 = b.add_binary().expect("y0");
        let y1 = b.add_binary().expect("y1");
        let x = b.add_continuous(0, 100).expect("x");
        b.add_linear_domain(
            vec![(y0, 1), (y1, -1)],
            domain::Range::AtMost(0),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("bin_bin");
        b.add_linear_domain(
            vec![(x, 2), (y0, -3)],
            domain::Range::AtMost(5),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .expect("non_div_vub");
        b.add_linear_domain(
            vec![(x, -2), (y1, 3)],
            domain::Range::AtMost(-1),
            constraint::Origin::Model(constraint::Tag::new(2)),
        )
        .expect("non_div_vlb");
        b.add_level(
            objective::Sense::Minimize,
            [(x, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let bases = env::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let mut derived = vub::DerivedVubIndex::from_bases(
            &prob,
            &col_sides,
            prob.validity(),
            None,
            env::BaseSlices::new(&bases),
        );

        let mut st = structure::Structure::new();
        st.vubs.insert(structure::VubEntry {
            variable: x,
            binary: y1,
            factor: 10,
            offset: 0,
            validity: prob.validity(),
        });
        st.vubs.insert(structure::VubEntry {
            variable: y0,
            binary: y1,
            factor: 1,
            offset: 0,
            validity: prob.validity(),
        });
        let mut merge_work = 0_u64;
        let _ = derived.merge_vub_table_budgeted(&prob, &st.vubs, u64::MAX, &mut merge_work, None);

        assert_eq!(derived.table.entries_of(y0).len(), 1);
        assert_eq!(derived.table.entries_of(x).len(), 2);
        assert!(
            derived
                .table
                .entries_of(x)
                .iter()
                .any(|e| e.binary == y0 && e.factor == 1 && e.offset == 3)
        );
        assert_eq!(derived.vlb_table.entries_of(y1).len(), 1);
        assert_eq!(derived.vlb_table.entries_of(x).len(), 1);
        assert!(
            derived
                .vlb_table
                .entries_of(x)
                .iter()
                .any(|e| e.binary == y1 && e.factor == 2 && e.offset == 0)
        );

        let point = [0.5_f64, 0.5_f64, 1.0_f64];
        let sep_env = env::SeparationEnv::new(
            env::ModelContext::new(&prob, &st),
            env::RelaxationState::new(&col_sides, &row_sides, &point),
            env::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        )
        .with_derived_vubs(&derived);
        let vub_x = derived
            .table
            .entries_of(x)
            .iter()
            .find(|e| e.binary == y0)
            .copied()
            .expect("vub_x");
        assert!(vub::find_vub_row_premise(&sep_env, env::BaseSlices::new(&bases), vub_x).is_some());
        let vlb_x = *derived.vlb_table.entries_of(x).first().expect("vlb_x");
        assert!(sep_env.derived_vlb_premise(vlb_x).is_some());
    }

    #[test]
    fn scale_vub_rows_unscaled_preserves_axiom_rhs_for_lower_and_upper() {
        use milp_model::kernel::cut_proof as cp;

        let mut b = builder::Builder::new();
        let y = b.add_binary().expect("y");
        let x = b.add_continuous(0, 10).expect("x");
        let r_lo = b
            .add_linear_domain(
                vec![(x, 2), (y, 3)],
                domain::Range::AtLeast(3),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("r_lo");
        let r_hi = b
            .add_linear_domain(
                vec![(x, 2), (y, -3)],
                domain::Range::AtMost(1),
                constraint::Origin::Model(constraint::Tag::new(1)),
            )
            .expect("r_hi");
        b.add_level(
            objective::Sense::Minimize,
            [(x, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let col_sides = exact::read_col_bound_sides(&prob);
        let bases = vec![
            env::BaseInequality {
                derivation: exact::Derivation::raw_exact(vec![(x, -2), (y, -3)], -3).expect("d_lo"),
                rows: vec![(cp::RowPremise::problem(r_lo, domain::Side::Lower, 1, 3), 1)],
                validity: prob.validity(),
            },
            env::BaseInequality {
                derivation: exact::Derivation::raw_exact(vec![(x, 2), (y, -3)], 1).expect("d_hi"),
                rows: vec![(cp::RowPremise::problem(r_hi, domain::Side::Upper, 1, 1), 1)],
                validity: prob.validity(),
            },
        ];
        let derived = vub::DerivedVubIndex::from_bases(
            &prob,
            &col_sides,
            prob.validity(),
            None,
            env::BaseSlices::new(&bases),
        );

        let vlb = *derived.vlb_table.entries_of(x).first().expect("vlb");
        let (vlb_rows, _) = derived.lookup_vlb(vlb).expect("vlb rows");
        assert_eq!(
            vlb_rows,
            &[(cp::RowPremise::problem(r_lo, domain::Side::Lower, 2, 3), 1)]
        );
        let vlb_comb =
            cp::CombinedProof::new(vlb_rows.to_vec(), Vec::new(), 1, cp::RoundMode::Exact);
        assert!(exact::coarsen::is_combined_proof_certifiable(
            &prob,
            &col_sides,
            prob.validity(),
            &[(x, -1), (y, -1)],
            -1,
            &vlb_comb,
        ));

        let vub_entry = *derived.table.entries_of(x).first().expect("vub");
        let (vub_rows, _) = derived.lookup(vub_entry).expect("vub rows");
        assert_eq!(
            vub_rows,
            &[(cp::RowPremise::problem(r_hi, domain::Side::Upper, 2, 1), 1)]
        );
        let vub_comb =
            cp::CombinedProof::new(vub_rows.to_vec(), Vec::new(), 1, cp::RoundMode::Exact);
        assert!(exact::coarsen::is_combined_proof_certifiable(
            &prob,
            &col_sides,
            prob.validity(),
            &[(x, 1), (y, -1)],
            1,
            &vub_comb,
        ));
    }

    #[test]
    fn merge_vub_table_budgeted_preserves_unscaled_axiom_rhs() {
        use milp_model::kernel::cut_proof as cp;

        let mut b = builder::Builder::new();
        let y = b.add_binary().expect("y");
        let x = b.add_continuous(0, 100).expect("x");
        let r_hi = b
            .add_linear_domain(
                vec![(x, 2), (y, -6)],
                domain::Range::AtMost(4),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("r_hi");
        let r_lo = b
            .add_linear_domain(
                vec![(x, -2), (y, 10)],
                domain::Range::AtLeast(-20),
                constraint::Origin::Model(constraint::Tag::new(1)),
            )
            .expect("r_lo");
        b.add_level(
            objective::Sense::Minimize,
            [(x, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let col_sides = exact::read_col_bound_sides(&prob);

        let vub_hi = structure::VubEntry {
            variable: x,
            binary: y,
            factor: 3,
            offset: 2,
            validity: prob.validity(),
        };
        let vub_lo = structure::VubEntry {
            variable: x,
            binary: y,
            factor: 5,
            offset: 10,
            validity: prob.validity(),
        };
        let mut st = structure::Structure::new();
        st.vubs.insert(vub_hi);
        st.vubs.insert(vub_lo);
        let mut derived = vub::DerivedVubIndex::default();
        let mut work = 0_u64;
        derived
            .merge_vub_table_budgeted(&prob, &st.vubs, u64::MAX, &mut work, None)
            .expect("merge");

        let (hi_rows, _) = derived.lookup(vub_hi).expect("hi_rows");
        assert_eq!(
            hi_rows,
            &[(cp::RowPremise::problem(r_hi, domain::Side::Upper, 2, 4), 1)]
        );
        assert!(exact::coarsen::is_combined_proof_certifiable(
            &prob,
            &col_sides,
            prob.validity(),
            &[(x, 1), (y, -3)],
            2,
            &cp::CombinedProof::new(hi_rows.to_vec(), Vec::new(), 1, cp::RoundMode::Exact),
        ));

        let (lo_rows, _) = derived.lookup(vub_lo).expect("lo_rows");
        assert_eq!(
            lo_rows,
            &[(
                cp::RowPremise::problem(r_lo, domain::Side::Lower, 2, -20),
                1
            )]
        );
        assert!(exact::coarsen::is_combined_proof_certifiable(
            &prob,
            &col_sides,
            prob.validity(),
            &[(x, 1), (y, -5)],
            10,
            &cp::CombinedProof::new(lo_rows.to_vec(), Vec::new(), 1, cp::RoundMode::Exact),
        ));
    }
}
