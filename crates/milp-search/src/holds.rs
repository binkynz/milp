//! Lexicographic level holds, persistent `LexWorkingClone`, and validity-aware cross-level carry-over.

use std::collections::BTreeMap;

use num_traits::ToPrimitive as _;

use milp_core::{clock, domain, problem, space};
use milp_cuts::pool;
use milp_cuts::settings;
use milp_exact::number;
use milp_model::kernel::conflict;
use milp_model::lp_bridge::basis;
use milp_model::policy;

use crate as search;
use crate::branch::{pseudocost, reduced_costs};
use crate::holds_apply;

/// Internal enforcement status recorded for one completed lexicographic level.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum HoldKind {
    #[default]
    None,
    Exact,
    Relative,
    Dropped,
}

/// Combination mode across decomposed independent problem blocks at a single objective level.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum Combination {
    #[default]
    Sum,
}

/// Exact hold entry recorded per lexicographic level slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct HoldEntry {
    pub(crate) level: problem::objective::LevelId,
    pub(crate) kind: HoldKind,
    pub(crate) limits: Vec<number::Rational>,
}

/// Table tracking holds installed across all objective levels and enforcing dropped-hold cascade.
#[derive(Clone, Debug)]
pub(crate) struct HoldTable {
    entries: Vec<HoldEntry>,
    num_components: usize,
    first_dropped_slot: Option<usize>,
}

impl HoldTable {
    /// Initializes an empty hold table for `num_levels` and `num_components`.
    pub(crate) fn new(num_levels: usize, num_components: usize) -> Self {
        let entries = (0..num_levels)
            .map(|idx| HoldEntry {
                level: problem::objective::LevelId::new(u32::try_from(idx).unwrap_or(u32::MAX)),
                kind: HoldKind::None,
                limits: vec![number::Rational::zero(); num_components],
            })
            .collect();

        Self {
            entries,
            num_components,
            first_dropped_slot: None,
        }
    }

    /// Installs a hold at `level_slot` from component `(value, is_settled_optimal)` pairs.
    pub(crate) fn install_level(
        &mut self,
        level_slot: usize,
        rule: problem::objective::HoldRule,
        combine: Combination,
        all_optimal: bool,
        readings: &[Option<number::Rational>],
        lex_policy: &policy::LexHoldPolicy,
    ) -> Result<HoldKind, search::SearchError> {
        if readings.len() != self.num_components || level_slot >= self.entries.len() {
            return Err(search::SearchError::Model {
                detail: "hold table component count mismatch".to_owned(),
            });
        }

        let all_values_present = readings.iter().all(Option::is_some);
        if !all_values_present {
            self.mark_dropped(level_slot, lex_policy);
            return Ok(HoldKind::Dropped);
        }

        let raw_values: Vec<number::Rational> = readings.iter().flatten().cloned().collect();
        let base_limits = match combine {
            Combination::Sum => raw_values,
        };

        let (kind, limits) = match rule {
            problem::objective::HoldRule::Exact => {
                if !all_optimal {
                    match lex_policy.unsettled_exact {
                        policy::UnsettledExactMode::DropHold => {
                            self.mark_dropped(level_slot, lex_policy);
                            return Ok(HoldKind::Dropped);
                        }
                        policy::UnsettledExactMode::Stop => {
                            return Err(search::SearchError::Verify {
                                detail: "exact hold cannot be lowered before proving optimality"
                                    .to_owned(),
                            });
                        }
                        _ => {
                            return Err(search::SearchError::Verify {
                                detail: "exact hold cannot be lowered before proving optimality"
                                    .to_owned(),
                            });
                        }
                    }
                }
                (HoldKind::Exact, base_limits)
            }
            problem::objective::HoldRule::Relative { .. }
            | problem::objective::HoldRule::Absolute { .. } => {
                if !all_optimal {
                    match lex_policy.unsettled_exact {
                        policy::UnsettledExactMode::DropHold => {
                            self.mark_dropped(level_slot, lex_policy);
                            return Ok(HoldKind::Dropped);
                        }
                        policy::UnsettledExactMode::Stop => {
                            return Err(search::SearchError::Verify {
                                detail: "hold cannot be lowered before proving optimality"
                                    .to_owned(),
                            });
                        }
                        _ => {
                            return Err(search::SearchError::Verify {
                                detail: "hold cannot be lowered before proving optimality"
                                    .to_owned(),
                            });
                        }
                    }
                }
                let mut loosened = Vec::with_capacity(base_limits.len());
                for val in &base_limits {
                    let core_val = rational_to_core_value(val)?;
                    let held = rule
                        .hold(core_val)
                        .map_err(|detail| search::SearchError::Invariant { detail })?;
                    let next_rat = core_value_to_rational(held);
                    if next_rat < *val {
                        return Err(search::SearchError::Verify {
                            detail: "loosened hold tightened below achieved level value".to_owned(),
                        });
                    }
                    loosened.push(next_rat);
                }
                (HoldKind::Relative, loosened)
            }
            _ => {
                return Err(search::SearchError::Model {
                    detail: "unsupported lexicographic hold rule".to_owned(),
                });
            }
        };

        let entry = self
            .entries
            .get_mut(level_slot)
            .ok_or_else(|| search::SearchError::Model {
                detail: "invalid hold slot".to_owned(),
            })?;
        entry.kind = kind;
        entry.limits = limits;

        Ok(kind)
    }

    /// Marks `level_slot` dropped and cascades invalidation across downstream holds when configured.
    pub(crate) fn mark_dropped(&mut self, level_slot: usize, lex_policy: &policy::LexHoldPolicy) {
        if let Some(entry) = self.entries.get_mut(level_slot) {
            entry.kind = HoldKind::Dropped;
        }
        if lex_policy.cascade_drop_invalidates_after.is_on() {
            for slot in level_slot..self.entries.len() {
                if let Some(entry) = self.entries.get_mut(slot)
                    && entry.kind != HoldKind::None
                {
                    entry.kind = HoldKind::Dropped;
                }
            }
        }
        self.first_dropped_slot = Some(match self.first_dropped_slot {
            Some(prev) => prev.min(level_slot),
            None => level_slot,
        });
    }

    /// Returns `true` if any lexicographic hold was dropped due to unsettled stop.
    #[must_use]
    pub(crate) const fn has_dropped(&self) -> bool {
        self.first_dropped_slot.is_some()
    }

    /// Returns whether a derivation tagged with `validity` remains valid at `active_level`
    /// without relying on any dropped hold.
    pub(crate) fn is_validity_active_at(
        &self,
        validity: space::validity::Validity,
        active_level: problem::objective::LevelId,
    ) -> bool {
        if validity.region() != space::validity::Region::Global {
            return false;
        }
        match validity.reach() {
            space::validity::Reach::AllLevels => true,
            space::validity::Reach::Level(lvl) => {
                lvl == active_level
                    && self
                        .first_dropped_slot
                        .is_none_or(|drop_idx| lvl.slot() < drop_idx)
            }
            space::validity::Reach::After(held_lvl) => {
                active_level > held_lvl
                    && self
                        .entries
                        .get(held_lvl.slot())
                        .is_some_and(|e| matches!(e.kind, HoldKind::Exact | HoldKind::Relative))
                    && self
                        .first_dropped_slot
                        .is_none_or(|drop_idx| held_lvl.slot() < drop_idx)
            }
        }
    }

    /// Collects exact rational hold pairs `(LevelId, Rational)` for `comp_idx`.
    pub(crate) fn exact_holds_for_component(
        &self,
        comp_idx: usize,
        up_to: usize,
    ) -> Vec<(problem::objective::LevelId, number::Rational)> {
        let mut out = Vec::new();
        for entry in self.entries.iter().take(up_to) {
            if matches!(entry.kind, HoldKind::Exact | HoldKind::Relative)
                && let Some(lim) = entry.limits.get(comp_idx)
            {
                out.push((entry.level, lim.clone()));
            }
        }

        out
    }

    /// Filters a cut pool so only globally valid, non-dropped-hold cuts survive into `next_level`.
    pub(crate) fn retain_valid_cuts(
        &self,
        cut_pool: &mut pool::CutPool,
        next_level: problem::objective::LevelId,
    ) {
        let dead_refs: Vec<_> = cut_pool
            .iter()
            .filter(|entry| !self.is_validity_active_at(entry.cut().validity(), next_level))
            .map(|entry| entry.row_ref())
            .collect();
        for rref in dead_refs {
            let _ = cut_pool.remove(rref);
        }
    }
}

/// Persistent single-component working formulation cloned once per solve and tightened in place
/// across lexicographic levels (`LexWorkingClone`), preserving valid warm-start artifacts.
#[derive(Clone)]
pub(crate) struct LexWorkingClone {
    pub(crate) base_problem: problem::Problem,
    pub(crate) current_problem: problem::Problem,
    pub(crate) carried_basis: Option<basis::BasisState>,
    pub(crate) carried_pseudocosts: Option<pseudocost::PendingPseudocostUpdates>,
    pub(crate) carried_fixings: Vec<reduced_costs::GlobalFixing>,
    pub(crate) carried_clauses: conflict::ConflictStore,
    pub(crate) carried_cuts: pool::CutPool,
    /// Whether `carried_cuts` use working-space columns, not those of a finished level's reduction.
    pub(crate) cuts_in_working_space: bool,
    /// Pool generation below which `carried_cuts` were remapped from an earlier level and await
    /// their root trial (`0` when none do).
    pub(crate) carried_below: u64,
    pub(crate) carried_incumbent: Option<search::IncumbentRecord>,
}

impl LexWorkingClone {
    /// Creates a persistent working formulation for `base_problem` with empty carry-over artifacts.
    pub(crate) fn new(base_problem: problem::Problem, mip_policy: &policy::MipPolicy) -> Self {
        let carried_clauses = conflict::ConflictStore::from_policy(&mip_policy.kernel);
        let cut_settings = settings::CutSettings::from_policy(mip_policy.cuts);
        let carried_cuts = pool::CutPool::from_settings(&cut_settings);

        Self {
            current_problem: base_problem.clone(),
            base_problem,
            carried_basis: None,
            carried_pseudocosts: None,
            carried_fixings: Vec::new(),
            carried_clauses,
            carried_cuts,
            cuts_in_working_space: false,
            carried_below: 0,
            carried_incumbent: None,
        }
    }

    /// Applies settled exact/relative `holds` and optional optimal-face `fixings` cleanly onto
    /// the persistent working formulation when `lex_policy.persistent_working_clone` is enabled,
    /// or rebuilds cleanly from `base_problem`.
    ///
    /// The working formulation changes only when the result is consistent.
    pub(crate) fn tighten_holds_with_fixings(
        &mut self,
        holds: &[(problem::objective::LevelId, number::Rational)],
        face_fixings: &[(problem::column::Id, domain::Side, i64)],
        active_level: problem::objective::LevelId,
        lex_policy: &policy::LexHoldPolicy,
        clock: &mut clock::DetClock,
    ) -> Result<holds_apply::HoldStatus, search::SearchError> {
        let source = if lex_policy.persistent_working_clone.is_on() {
            &self.current_problem
        } else {
            &self.base_problem
        };
        match holds_apply::apply_exact_holds_and_face_fixings(
            source,
            holds,
            face_fixings,
            active_level,
            clock,
        )? {
            holds_apply::HoldApplyOutcome::Applied(rebuilt) => {
                self.current_problem = *rebuilt;
                Ok(holds_apply::HoldStatus::Consistent)
            }
            holds_apply::HoldApplyOutcome::Infeasible => Ok(holds_apply::HoldStatus::Infeasible),
            holds_apply::HoldApplyOutcome::Unrepresentable => {
                Ok(holds_apply::HoldStatus::Unrepresentable)
            }
        }
    }

    /// Filters and carries valid basis, cuts, clauses, pseudocosts, fixings, and incumbent across a
    /// level transition according to `lex_policy` and `hold_table`.
    pub(crate) fn filter_for_next_level(
        &mut self,
        next_level: problem::objective::LevelId,
        hold_table: &HoldTable,
        lex_policy: &policy::LexHoldPolicy,
    ) {
        if !lex_policy.carry_warm_basis.is_on() {
            self.carried_basis = None;
        }
        if !lex_policy.carry_pseudocosts.is_on() {
            self.carried_pseudocosts = None;
        }
        if !lex_policy.carry_valid_cuts_and_clauses.is_on() {
            self.carried_clauses.clear();
            self.carried_cuts.clear();
            self.carried_fixings.clear();
        } else {
            hold_table.retain_valid_cuts(&mut self.carried_cuts, next_level);
            self.carried_clauses
                .retain_valid(|v| hold_table.is_validity_active_at(v, next_level));
            self.carried_fixings
                .retain(|fix| hold_table.is_validity_active_at(fix.validity, next_level));
        }
        if !lex_policy.carry_incumbents_and_starts.is_on() {
            self.carried_incumbent = None;
        }
    }
}

/// Level-coordination implementation backing [`crate::LevelCoordinator`].
#[derive(Clone, Debug)]
pub struct LexLevelCoordinator {
    active_level: problem::objective::LevelId,
    hold_states: BTreeMap<problem::objective::LevelId, search::HoldState>,
}

impl LexLevelCoordinator {
    /// Creates a new lexicographic level coordinator starting at `initial_level`.
    #[must_use]
    pub fn new(initial_level: problem::objective::LevelId) -> Self {
        Self {
            active_level: initial_level,
            hold_states: BTreeMap::new(),
        }
    }
}

impl search::LevelCoordinator for LexLevelCoordinator {
    fn active_level(&self) -> problem::objective::LevelId {
        self.active_level
    }

    fn hold_state(&self, level: problem::objective::LevelId) -> search::HoldState {
        self.hold_states
            .get(&level)
            .cloned()
            .unwrap_or(search::HoldState::None)
    }

    fn advance_level(
        &mut self,
        outcome: search::LevelOutcome,
        policy: &policy::LexHoldPolicy,
    ) -> Result<(), search::SearchError> {
        let lvl = outcome.level;
        match outcome.status {
            search::SolveStatus::Optimal => {
                self.hold_states.insert(lvl, outcome.hold_state);
            }
            search::SolveStatus::FeasibleStopped { .. }
            | search::SolveStatus::UnsettledStopped { .. } => match policy.unsettled_exact {
                policy::UnsettledExactMode::DropHold => {
                    self.hold_states
                        .insert(lvl, search::HoldState::DroppedUnsettled { level: lvl });
                }
                policy::UnsettledExactMode::Stop => {
                    return Err(search::SearchError::Verify {
                        detail: "exact hold advancement refused unsettled level".to_owned(),
                    });
                }
                _ => {
                    return Err(search::SearchError::Verify {
                        detail: "exact hold advancement refused unsettled level".to_owned(),
                    });
                }
            },
            search::SolveStatus::Infeasible
            | search::SolveStatus::Unbounded
            | search::SolveStatus::InfeasibleOrUnbounded => {
                self.hold_states.insert(lvl, search::HoldState::None);
            }
        }
        self.active_level = problem::objective::LevelId::new(lvl.slot() as u32 + 1);

        Ok(())
    }
}

/// Converts a core `value::Value` into `number::Rational`.
pub(crate) fn core_value_to_rational(v: problem::value::Value) -> number::Rational {
    if let Some(whole) = v.integral() {
        return number::Rational::from(whole);
    }
    let big = num_rational::BigRational::new(
        num_bigint::BigInt::from(v.numerator()),
        num_bigint::BigInt::from(v.denominator()),
    );

    number::Rational::from_big(big)
}

/// Converts `number::Rational` into exact `problem::value::Value` without lossy fallback.
pub(crate) fn rational_to_core_value(
    r: &number::Rational,
) -> Result<problem::value::Value, search::SearchError> {
    if let Some(whole) = r.as_i128() {
        return problem::value::Value::ratio(whole, 1).ok_or_else(|| search::SearchError::Model {
            detail: "exact integer value exceeds representable core value range".to_owned(),
        });
    }
    let big = r.to_big_rational();
    let (Some(num), Some(den)) = (big.numer().to_i128(), big.denom().to_i128()) else {
        return Err(search::SearchError::Model {
            detail: "exact rational numerator or denominator overflows i128".to_owned(),
        });
    };
    problem::value::Value::ratio(num, den).ok_or_else(|| search::SearchError::Model {
        detail: "exact rational cannot be represented as a core value".to_owned(),
    })
}

#[cfg(test)]
mod tests {
    use milp_core::space::validity;
    use milp_core::{clock, problem};
    use milp_exact::number;
    use milp_model::policy;

    use crate as search;
    use crate::LevelCoordinator as _;

    #[test]
    fn hold_table_cascades_drop_unsettled_to_downstream_validity() {
        let mut lex = policy::LexHoldPolicy::default();
        lex.unsettled_exact = policy::UnsettledExactMode::DropHold;
        lex.cascade_drop_invalidates_after = policy::Switch::On;
        let mut table = super::HoldTable::new(3, 1);

        let k0 = table
            .install_level(
                0,
                problem::objective::HoldRule::Exact,
                super::Combination::Sum,
                true,
                &[Some(number::Rational::from(10_i64))],
                &lex,
            )
            .expect("lvl0");
        assert_eq!(k0, super::HoldKind::Exact);

        let k1 = table
            .install_level(
                1,
                problem::objective::HoldRule::Exact,
                super::Combination::Sum,
                false,
                &[Some(number::Rational::from(5_i64))],
                &lex,
            )
            .expect("lvl1 dropped");
        assert_eq!(k1, super::HoldKind::Dropped);

        let l0 = problem::objective::LevelId::new(0);
        let l1 = problem::objective::LevelId::new(1);
        let l2 = problem::objective::LevelId::new(2);
        let after_l0 =
            problem::objective::View::new(l0, problem::objective::Position::Earlier).after();
        let after_l1 =
            problem::objective::View::new(l1, problem::objective::Position::Earlier).after();
        assert!(table.is_validity_active_at(after_l0, l2));
        assert!(!table.is_validity_active_at(after_l1, l2));
    }

    #[test]
    fn lex_coordinator_respects_stop_versus_drop_hold_on_stopped_level() {
        let l0 = problem::objective::LevelId::new(0);
        let mut coord_stop = super::LexLevelCoordinator::new(l0);
        let outcome = search::LevelOutcome {
            level: l0,
            status: search::SolveStatus::FeasibleStopped {
                reason: clock::StopReason::WorkLimit,
            },
            best_dual_bound: Some(number::Rational::from(4_i64)),
            best_incumbent: Some(number::Rational::from(8_i64)),
            hold_state: search::HoldState::None,
            nodes_explored: 5,
            work_spent_sub_ticks: 100,
            incumbent_trail: search::IncumbentTrail::default(),
        };
        let pol_stop = policy::LexHoldPolicy::default();
        assert!(
            coord_stop
                .advance_level(outcome.clone(), &pol_stop)
                .is_err()
        );

        let mut coord_drop = super::LexLevelCoordinator::new(l0);
        let mut pol_drop = policy::LexHoldPolicy::default();
        pol_drop.unsettled_exact = policy::UnsettledExactMode::DropHold;
        assert!(coord_drop.advance_level(outcome, &pol_drop).is_ok());
        assert_eq!(
            coord_drop.hold_state(l0),
            search::HoldState::DroppedUnsettled { level: l0 }
        );
    }

    #[test]
    fn rational_to_core_value_rejects_overflow_instead_of_clamping() {
        let exact = number::Rational::new(7, 3).unwrap();
        let conv = super::rational_to_core_value(&exact).unwrap();
        assert_eq!(conv.numerator(), 7);
        assert_eq!(conv.denominator(), 3);

        let huge_num = num_bigint::BigInt::from(1_u8) << 140;
        let overflow =
            number::Rational::from_big(num_rational::BigRational::from_integer(huge_num));
        assert!(super::rational_to_core_value(&overflow).is_err());
    }

    #[test]
    fn filter_for_next_level_evicts_dropped_hold_clauses_and_keeps_global() {
        use milp_core::{clock, domain};
        use milp_model::kernel::trail;

        let mut b = problem::builder::Builder::new();
        let x = b.add_binary().expect("x");
        let prob = b.build().expect("prob");
        let mut mip = policy::MipPolicy::default();
        mip.search.lex_hold.unsettled_exact = policy::UnsettledExactMode::DropHold;
        mip.search.lex_hold.cascade_drop_invalidates_after = policy::Switch::On;
        mip.search.lex_hold.carry_valid_cuts_and_clauses = policy::Switch::On;

        let mut table = super::HoldTable::new(3, 1);
        let _ = table
            .install_level(
                0,
                problem::objective::HoldRule::Exact,
                super::Combination::Sum,
                true,
                &[Some(number::Rational::from(10_i64))],
                &mip.search.lex_hold,
            )
            .expect("lvl0");
        let _ = table
            .install_level(
                1,
                problem::objective::HoldRule::Exact,
                super::Combination::Sum,
                false,
                &[Some(number::Rational::from(5_i64))],
                &mip.search.lex_hold,
            )
            .expect("lvl1 dropped");

        let l1 = problem::objective::LevelId::new(1);
        let l2 = problem::objective::LevelId::new(2);
        let dropped_val =
            problem::objective::View::new(l1, problem::objective::Position::Earlier).after();
        let global_val = prob.validity();

        let mut clone = super::LexWorkingClone::new(prob, &mip);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, mip.execution.family_weights());
        let dropped_lit = trail::Literal::new(x, domain::Side::Lower, 1);
        let y = problem::column::Id::new(1);
        let global_lit = trail::Literal::new(y, domain::Side::Upper, 0);
        let _ = clone
            .carried_clauses
            .insert_with_lbd(
                &[dropped_lit],
                validity::ValidityGuard::from_authorized(dropped_val, false),
                1,
                l1,
                None,
                &mut clk,
            )
            .expect("insert dropped");
        let _ = clone
            .carried_clauses
            .insert_with_lbd(
                &[global_lit],
                validity::ValidityGuard::from_authorized(global_val, false),
                1,
                l1,
                None,
                &mut clk,
            )
            .expect("insert global");
        assert_eq!(clone.carried_clauses.unit_count(), 2);

        clone.filter_for_next_level(l2, &table, &mip.search.lex_hold);
        assert_eq!(clone.carried_clauses.unit_count(), 1);
        assert_eq!(
            clone.carried_clauses.units().first().map(|u| u.literal),
            Some(global_lit)
        );
    }

    #[test]
    fn filter_for_next_level_carry_off_preserves_pool_capacities() {
        use milp_core::{clock, domain};
        use milp_model::kernel::trail;

        let mut b = problem::builder::Builder::new();
        let x = b.add_binary().expect("x");
        let prob = b.build().expect("prob");
        let mut mip = policy::MipPolicy::default();
        mip.kernel.max_clauses =
            policy::PositiveCount::new(128, "max_clauses").expect("max_clauses");
        mip.kernel.max_clause_width =
            policy::PositiveCount::new(16, "max_clause_width").expect("max_width");
        mip.cuts.pool_capacity = policy::PositiveCount::new(64, "pool_capacity").expect("pool_cap");
        mip.search.lex_hold.carry_valid_cuts_and_clauses = policy::Switch::Off;

        let global_val = prob.validity();
        let mut clone = super::LexWorkingClone::new(prob, &mip);
        let l0 = problem::objective::LevelId::new(0);
        let l1 = problem::objective::LevelId::new(1);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, mip.execution.family_weights());
        let _ = clone
            .carried_clauses
            .insert_with_lbd(
                &[trail::Literal::new(x, domain::Side::Lower, 1)],
                validity::ValidityGuard::from_authorized(global_val, false),
                1,
                l0,
                None,
                &mut clk,
            )
            .expect("insert clause");
        assert_eq!(clone.carried_clauses.unit_count(), 1);

        let table = super::HoldTable::new(2, 1);
        clone.filter_for_next_level(l1, &table, &mip.search.lex_hold);
        assert_eq!(clone.carried_clauses.unit_count(), 0);
        assert_eq!(clone.carried_clauses.max_clauses(), 128);
        assert_eq!(clone.carried_clauses.max_width(), 16);
        assert_eq!(clone.carried_cuts.len(), 0);
        assert_eq!(clone.carried_cuts.capacity(), 64);
    }

    #[test]
    fn hold_table_rejects_or_drops_unsettled_relative_and_absolute_holds() {
        let abs_rule =
            problem::objective::HoldRule::absolute(problem::value::Value::ratio(2, 1).unwrap())
                .expect("abs");
        let rel_rule = problem::objective::HoldRule::relative(1_u32, 4_u32).expect("rel");
        let reading = [Some(number::Rational::from(10_i64))];

        for rule in [abs_rule, rel_rule] {
            let mut drop_pol = policy::LexHoldPolicy::default();
            drop_pol.unsettled_exact = policy::UnsettledExactMode::DropHold;
            let mut drop_table = super::HoldTable::new(2, 1);
            let kind = drop_table
                .install_level(0, rule, super::Combination::Sum, false, &reading, &drop_pol)
                .expect("drop hold succeeds");
            assert_eq!(kind, super::HoldKind::Dropped);
            assert!(drop_table.has_dropped());
            assert!(drop_table.exact_holds_for_component(0, 1).is_empty());

            let stop_pol = policy::LexHoldPolicy::default();
            let mut stop_table = super::HoldTable::new(2, 1);
            let err = stop_table
                .install_level(0, rule, super::Combination::Sum, false, &reading, &stop_pol)
                .unwrap_err();
            assert!(matches!(err, search::SearchError::Verify { .. }));
        }
    }

    #[test]
    fn lex_coordinator_advance_level_preserves_outcome_hold_state_on_optimal() {
        let l0 = problem::objective::LevelId::new(0);
        let l1 = problem::objective::LevelId::new(1);
        let l2 = problem::objective::LevelId::new(2);
        let pol = policy::LexHoldPolicy::default();
        let mut coord = super::LexLevelCoordinator::new(l0);

        let loosened = search::LevelOutcome {
            level: l0,
            status: search::SolveStatus::Optimal,
            best_dual_bound: Some(number::Rational::from(10_i64)),
            best_incumbent: Some(number::Rational::from(10_i64)),
            hold_state: search::HoldState::Enforced {
                level: l0,
                bound: number::Rational::from(12_i64),
            },
            nodes_explored: 1,
            work_spent_sub_ticks: 10,
            incumbent_trail: search::IncumbentTrail::default(),
        };
        coord
            .advance_level(loosened, &pol)
            .expect("advance loosened hold");
        assert_eq!(
            coord.hold_state(l0),
            search::HoldState::Enforced {
                level: l0,
                bound: number::Rational::from(12_i64),
            }
        );

        let dropped = search::LevelOutcome {
            level: l1,
            status: search::SolveStatus::Optimal,
            best_dual_bound: Some(number::Rational::from(5_i64)),
            best_incumbent: Some(number::Rational::from(5_i64)),
            hold_state: search::HoldState::DroppedUnsettled { level: l1 },
            nodes_explored: 1,
            work_spent_sub_ticks: 10,
            incumbent_trail: search::IncumbentTrail::default(),
        };
        coord
            .advance_level(dropped, &pol)
            .expect("advance dropped hold");
        assert_eq!(
            coord.hold_state(l1),
            search::HoldState::DroppedUnsettled { level: l1 }
        );

        let final_lvl = search::LevelOutcome {
            level: l2,
            status: search::SolveStatus::Optimal,
            best_dual_bound: Some(number::Rational::from(7_i64)),
            best_incumbent: Some(number::Rational::from(7_i64)),
            hold_state: search::HoldState::None,
            nodes_explored: 1,
            work_spent_sub_ticks: 10,
            incumbent_trail: search::IncumbentTrail::default(),
        };
        coord
            .advance_level(final_lvl, &pol)
            .expect("advance final level");
        assert_eq!(coord.hold_state(l2), search::HoldState::None);
    }
}
