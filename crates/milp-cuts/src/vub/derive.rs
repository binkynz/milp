//! Dynamic two-variable VUB/VLB index extraction from base inequalities and implications.

use std::collections::{BTreeMap, BTreeSet, btree_map};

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
type EntriesByPair = BTreeMap<(column::Id, column::Id), Vec<structure::VubEntry>>;
type ScopedKey = (DerivedVubKey, (u8, u32, validity::Region));
type DerivedImpPremise = (cp::ColumnPremise, validity::Validity);
type DerivedImpPremiseMap = BTreeMap<DerivedVubKey, DerivedImpPremise>;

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

    /// Opens scan item `idx`, charging one unit per `stride` items. Returns `false` once the
    /// budget is spent and `None` once cancelled.
    fn tick(&mut self, idx: usize, stride: usize) -> Option<bool> {
        if clock::CancelToken::any_cancelled(self.cancel) {
            return None;
        }
        if *self.work >= self.budget {
            return Some(false);
        }
        if idx.is_multiple_of(stride) {
            *self.work = self.work.saturating_add(1);
        }

        Some(true)
    }
}

const fn key_of(entry: &structure::VubEntry) -> DerivedVubKey {
    (entry.variable, entry.binary, entry.factor, entry.offset)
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
        mut meter: DerivedWorkMeter<'_>,
    ) -> Option<Self> {
        let mut index = Self::default();
        for (idx, base) in bases.iter().enumerate() {
            if !meter.tick(idx, 8)? {
                break;
            }
            let Some([first, second]) = base.two_terms() else {
                continue;
            };
            if first.1 == 0 || second.1 == 0 {
                continue;
            }
            for ((binary, a_bin), (variable, a_var)) in [(first, second), (second, first)] {
                if !env::is_binary_column(problem, col_sides, binary) {
                    continue;
                }
                let is_global = env::is_global_binary_column(problem, binary);
                let Some(rows) = pair_rows(base, a_bin, a_var, is_global) else {
                    continue;
                };
                // One ordered-map probe or insert plus the scaled premise rows copied into it;
                // a pair the remaining budget cannot pay for ends the build, keeping the pairs
                // already recorded, so the meter never passes its budget.
                let record_ops = util::sat_u64(rows.len()).saturating_add(1);
                if meter.work.saturating_add(record_ops) > meter.budget {
                    return Some(index);
                }
                *meter.work = meter.work.saturating_add(record_ops);

                let validity = if is_global {
                    Some(base.validity)
                } else {
                    env::join_validity(base.validity, scope.validity, scope.lineage)
                };
                if let Some(validity) = validity
                    && let Some((side, factor, offset)) =
                        pair_bound(a_bin, a_var, base.derivation.upper())
                {
                    let entry = structure::VubEntry {
                        variable,
                        binary,
                        factor,
                        offset,
                        validity,
                    };
                    index.record(side, entry, (rows, base.validity));
                }
            }
        }

        Some(index)
    }

    /// Adds `entry` with its row premise unless one with the same coefficients is held.
    fn record(
        &mut self,
        side: domain::Side,
        entry: structure::VubEntry,
        premise: DerivedVubPremise,
    ) {
        let (table, premises) = match side {
            domain::Side::Upper => (&mut self.table, &mut self.premises),
            domain::Side::Lower => (&mut self.vlb_table, &mut self.vlb_premises),
        };
        if let btree_map::Entry::Vacant(slot) = premises.entry(key_of(&entry)) {
            table.insert(entry);
            slot.insert(premise);
        }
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
        let mut meter = DerivedWorkMeter::new(work_budget, work, cancel);
        let unproved = self.insert_static_entries(problem, vubs, &mut meter)?;
        if unproved.is_empty() || *meter.work >= meter.budget {
            return Some(());
        }

        self.index_row_premises(problem, &unproved, &mut meter)
    }

    /// Adds the entries of `vubs` not yet held and returns those without a row premise.
    fn insert_static_entries(
        &mut self,
        problem: &problem::Problem,
        vubs: &structure::VubTable,
        meter: &mut DerivedWorkMeter<'_>,
    ) -> Option<EntriesByPair> {
        let mut unproved = EntriesByPair::new();
        // Existing table records keyed by `(variable, binary, factor, offset)`, seeded once per
        // variable on first touch so each duplicate test is one ordered lookup rather than a scan
        // over every record already held for that variable.
        let mut held: BTreeMap<DerivedVubKey, Vec<validity::Validity>> = BTreeMap::new();
        let mut seeded: BTreeSet<column::Id> = BTreeSet::new();
        for (idx, vub) in super::iter_all_vubs(problem, vubs).enumerate() {
            if !meter.tick(idx, 8)? {
                break;
            }
            let key = key_of(vub);
            let is_proved = self.premises.contains_key(&key);
            if !is_proved && seeded.insert(vub.variable) {
                // Seeding copies each held record once, at the per-8-element rate this meter
                // charges for its other passes; the lookup below rides on the per-record charge
                // above, like the premise lookup beside it.
                let existing_entries = self.table.entries_of(vub.variable);
                *meter.work = meter
                    .work
                    .saturating_add(util::sat_u64(existing_entries.len().div_ceil(8)));
                for existing in existing_entries {
                    held.entry(key_of(existing))
                        .or_default()
                        .push(existing.validity);
                }
            }
            let is_held = is_proved
                || held
                    .get(&key)
                    .is_some_and(|scopes| scopes.contains(&vub.validity));
            if !is_held {
                self.table.insert(*vub);
                held.entry(key).or_default().push(vub.validity);
            }
            if !is_proved {
                unproved
                    .entry((vub.variable, vub.binary))
                    .or_default()
                    .push(*vub);
            }
        }

        Some(unproved)
    }

    /// Finds premises for `unproved` entries in one pass over the two-column problem rows.
    fn index_row_premises(
        &mut self,
        problem: &problem::Problem,
        unproved: &EntriesByPair,
        meter: &mut DerivedWorkMeter<'_>,
    ) -> Option<()> {
        for (idx, (cid, con)) in problem.constraints().iter().enumerate() {
            if !meter.tick(idx, 8)? {
                break;
            }
            let constraint::ConstraintKind::Linear(row) = con.kind() else {
                continue;
            };
            let &[(c0, _), (c1, _)] = row.terms() else {
                continue;
            };
            let entries = [(c0, c1), (c1, c0)]
                .into_iter()
                .filter_map(|pair| unproved.get(&pair))
                .flatten();
            for &vub in entries {
                if let btree_map::Entry::Vacant(slot) = self.premises.entry(key_of(&vub))
                    && let Some(premise) = super::linear_row_premise(cid, row, vub)
                {
                    slot.insert((vec![(premise, 1)], problem.validity()));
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
        mut meter: DerivedWorkMeter<'_>,
    ) -> Option<u64> {
        let problem = model.problem;
        let mut implied = Vec::new();
        let mut ops = 0_u64;
        for (idx, edge) in model.structure.implications.edges().iter().enumerate() {
            if !meter.tick(idx, 4)? {
                break;
            }
            ops = ops.saturating_add(1);
            let Some((entry, global)) = implied_bound(problem, col_sides, scope, edge) else {
                continue;
            };
            let premise = cp::ColumnPremise::new(entry.variable, edge.implied.side, global);
            implied.push((edge.implied.side, entry, (premise, edge.validity)));
        }
        self.insert_implied(problem, &implied);

        Some(ops.div_ceil(4))
    }

    /// Adds the first of every distinct entry not yet held to the table of its side, in order, and
    /// the first premise of every distinct upper bound.
    fn insert_implied(
        &mut self,
        problem: &problem::Problem,
        implied: &[(domain::Side, structure::VubEntry, DerivedImpPremise)],
    ) {
        for (side, table) in [
            (domain::Side::Upper, &mut self.table),
            (domain::Side::Lower, &mut self.vlb_table),
        ] {
            let mut keys: Vec<(ScopedKey, Option<usize>)> = super::iter_all_vubs(problem, table)
                .map(|entry| (scoped_key(entry), None))
                .collect();
            let own = implied.iter().enumerate().filter(|(_, own)| own.0 == side);
            keys.extend(own.map(|(idx, (_, entry, _))| (scoped_key(entry), Some(idx))));
            // An entry held already sorts before every implied one, then the earliest.
            keys.sort_unstable();
            keys.dedup_by(|next, kept| next.0 == kept.0);
            let mut fresh: Vec<usize> = keys.into_iter().filter_map(|(_, idx)| idx).collect();
            fresh.sort_unstable();
            for (_, entry, _) in fresh.into_iter().filter_map(|idx| implied.get(idx)) {
                table.insert(*entry);
            }
        }
        let uppers = implied.iter().filter(|own| own.0 == domain::Side::Upper);
        let mut premises: Vec<_> = uppers
            .map(|(_, entry, premise)| (key_of(entry), *premise))
            .collect();
        premises.sort_by_key(|&(key, _)| key);
        premises.dedup_by(|next, kept| next.0 == kept.0);
        if self.imp_premises.is_empty() {
            self.imp_premises = premises.into_iter().collect();
        } else {
            for (key, premise) in premises {
                self.imp_premises.entry(key).or_insert(premise);
            }
        }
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
            .get(&key_of(&vub))
            .map(|(rows, val)| (rows.as_slice(), *val))
    }

    pub(crate) fn lookup_vlb(
        &self,
        vlb: structure::VubEntry,
    ) -> Option<(&[(cp::RowPremise, i128)], validity::Validity)> {
        self.vlb_premises
            .get(&key_of(&vlb))
            .map(|(rows, val)| (rows.as_slice(), *val))
    }

    pub(crate) fn lookup_implication(
        &self,
        vub: structure::VubEntry,
    ) -> Option<(cp::ColumnPremise, validity::Validity)> {
        self.imp_premises.get(&key_of(&vub)).copied()
    }
}

/// Premises of `base` divided by the coefficient of its bounded variable, or `None` when dividing
/// would round over a binary whose bounds are only local.
fn pair_rows(
    base: &env::BaseInequality,
    a_bin: i128,
    a_var: i128,
    is_global_binary: bool,
) -> Option<Vec<(cp::RowPremise, i128)>> {
    let divisor = a_var.checked_abs()?;
    let is_divisible = base.derivation.upper() % divisor == 0 && a_bin % divisor == 0;
    if !is_divisible && !is_global_binary {
        return None;
    }

    super::divided_rows(&base.rows, divisor)
}

/// Side, factor, and offset of the bound that `a_bin * b + a_var * x <= upper` puts on integer `x`,
/// rounded separately at `b = 0` and `b = 1`.
fn pair_bound(a_bin: i128, a_var: i128, upper: i128) -> Option<(domain::Side, i128, i128)> {
    let divisor = a_var.checked_abs()?;
    let (side, at_zero, at_one) = if a_var > 0 {
        (
            domain::Side::Upper,
            util::ceil_div_i128(upper, divisor)?,
            util::ceil_div_i128(upper.checked_sub(a_bin)?, divisor)?,
        )
    } else {
        (
            domain::Side::Lower,
            upper.checked_neg()?.div_euclid(divisor),
            a_bin.checked_sub(upper)?.div_euclid(divisor),
        )
    };
    let factor = at_one.checked_sub(at_zero)?;

    (factor != 0).then_some((side, factor, at_zero))
}

/// Variable bound equivalent to a binary-to-bound implication, with the global bound it relaxes to
/// when the binary takes its other value.
fn implied_bound(
    problem: &problem::Problem,
    col_sides: &[exact::BoundSides],
    scope: env::SeparationScope<'_>,
    edge: &structure::ImplicationEdge,
) -> Option<(structure::VubEntry, i64)> {
    if !structure::is_valid_at(edge.validity, scope.level, scope.lineage) {
        return None;
    }
    let (binary, on_one) = env::edge_implied_binary_trigger(edge)?;
    let implied = edge.implied;
    if !env::is_binary_column(problem, col_sides, binary) || implied.column == binary {
        return None;
    }
    let sides = col_sides.get(implied.column.slot())?;
    let validity = env::join_validity(edge.validity, scope.validity, scope.lineage)?;
    let (global, is_tighter) = match implied.side {
        domain::Side::Upper => {
            let global = sides.exact_upper()?;
            (global, implied.value < global)
        }
        domain::Side::Lower => {
            let global = sides.exact_lower()?;
            (global, implied.value > global)
        }
    };
    if !is_tighter {
        return None;
    }
    let (at_zero, at_one) = if on_one {
        (global, implied.value)
    } else {
        (implied.value, global)
    };
    let offset = i128::from(at_zero);
    let entry = structure::VubEntry {
        variable: implied.column,
        binary,
        factor: i128::from(at_one).checked_sub(offset)?,
        offset,
        validity,
    };

    Some((entry, global))
}

/// Identity of an entry including where it holds.
fn scoped_key(entry: &structure::VubEntry) -> ScopedKey {
    let (kind, level) = match entry.validity.reach() {
        validity::Reach::AllLevels => (0, 0),
        validity::Reach::Level(id) => (1, id.get()),
        validity::Reach::After(id) => (2, id.get()),
    };

    (key_of(entry), (kind, level, entry.validity.region()))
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
