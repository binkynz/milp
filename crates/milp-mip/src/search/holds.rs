//! Lexicographic level holds, persistent `LexWorkingClone`, and validity-aware cross-level carry-over.

use std::collections::BTreeMap;

use milp_core::{domain, problem, space};
use milp_exact::number;

use crate::branch::{pseudocost, reduced_costs};
use crate::cuts::{pool, settings};
use crate::kernel::conflict;
use crate::lp_bridge::basis;
use crate::policy;
use crate::search;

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
                    }
                }
                (HoldKind::Exact, base_limits)
            }
            problem::objective::HoldRule::Relative { .. }
            | problem::objective::HoldRule::Absolute { .. } => {
                let mut loosened = Vec::with_capacity(base_limits.len());
                for val in &base_limits {
                    let core_val = rational_to_core_value(val);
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

    /// Collects all active `space::hold::Hold` caps for component `comp_idx` strictly before `up_to`.
    pub(crate) fn active_holds_for_component(
        &self,
        comp_idx: usize,
        up_to: usize,
    ) -> Vec<space::hold::Hold> {
        let mut out = Vec::new();
        for entry in self.entries.iter().take(up_to) {
            if matches!(entry.kind, HoldKind::Exact | HoldKind::Relative)
                && let Some(lim) = entry.limits.get(comp_idx)
            {
                out.push(space::hold::Hold::new(
                    entry.level,
                    rational_to_core_value(lim),
                ));
            }
        }

        out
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
            .filter(|entry| !self.is_validity_active_at(entry.cut.validity(), next_level))
            .map(|entry| entry.row_ref)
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
            carried_incumbent: None,
        }
    }

    /// Applies settled exact/relative `holds` cleanly onto the persistent working formulation
    /// when `lex_policy.persistent_working_clone` is enabled, or rebuilds cleanly from
    /// `base_problem`.
    pub(crate) fn tighten_holds(
        &mut self,
        holds: &[(problem::objective::LevelId, number::Rational)],
        lex_policy: &policy::LexHoldPolicy,
    ) -> Result<(), search::SearchError> {
        let source = if lex_policy.persistent_working_clone.is_on() {
            &self.current_problem
        } else {
            &self.base_problem
        };
        let mut rebuilt = rebuild_with_held_rows(source, holds)?;
        if lex_policy.persistent_working_clone.is_on() {
            let _ = &mut rebuilt;
        }
        self.current_problem = rebuilt;

        Ok(())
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
            let mut empty_clauses = conflict::ConflictStore::with_limits(1, 1);
            empty_clauses.retain_for_level(next_level, None);
            self.carried_clauses = empty_clauses;
            self.carried_cuts = pool::CutPool::with_capacity(0);
            self.carried_fixings.clear();
        } else {
            hold_table.retain_valid_cuts(&mut self.carried_cuts, next_level);
            self.carried_clauses.retain_for_level(next_level, None);
            self.carried_fixings
                .retain(|fix| hold_table.is_validity_active_at(fix.validity, next_level));
        }
        if !lex_policy.carry_incumbents_and_starts.is_on() {
            self.carried_incumbent = None;
        }
    }
}

/// Level-coordination implementation backing [`crate::search::LevelCoordinator`].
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
                let bound_val = outcome.best_incumbent.or(outcome.best_dual_bound);
                let next_hold = match bound_val {
                    Some(b) => search::HoldState::Enforced {
                        level: lvl,
                        bound: b,
                    },
                    None => search::HoldState::None,
                };
                self.hold_states.insert(lvl, next_hold);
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

/// Converts `number::Rational` into exact `problem::value::Value` (rounding ceiling to integer on overflow).
pub(crate) fn rational_to_core_value(r: &number::Rational) -> problem::value::Value {
    if let Some(whole) = r.as_i128()
        && let Some(val) = problem::value::Value::ratio(whole, 1)
    {
        return val;
    }
    let big = r.to_big_rational();
    let num = big.numer().to_string().parse::<i128>().ok();
    let den = big.denom().to_string().parse::<i128>().ok();
    if let (Some(n), Some(d)) = (num, den)
        && let Some(val) = problem::value::Value::ratio(n, d)
    {
        return val;
    }

    let ceil_i128 = ceil_rational_to_i128(r).unwrap_or(i128::MAX);
    problem::value::Value::ratio(ceil_i128, 1).unwrap_or(problem::value::Value::ZERO)
}

fn ceil_rational_to_i128(r: &number::Rational) -> Option<i128> {
    if let Some(w) = r.as_i128() {
        return Some(w);
    }
    r.ceil_bigint().to_string().parse::<i128>().ok()
}

fn rebuild_with_held_rows(
    source: &problem::Problem,
    holds: &[(problem::objective::LevelId, number::Rational)],
) -> Result<problem::Problem, search::SearchError> {
    if holds.is_empty() {
        return Ok(source.clone());
    }
    let cols = source.columns().iter().map(|(_, c)| *c).collect();
    let mut constraints: Vec<problem::constraint::Constraint> = source
        .constraints()
        .iter()
        .map(|(_, c)| c.clone())
        .collect();

    for &(lvl_id, ref limit) in holds {
        let Some(listed) = source.objectives().level(lvl_id) else {
            continue;
        };
        let Some(obj) = source.objectives().objective(listed.objective()) else {
            continue;
        };
        let ceil_val = ceil_rational_to_i128(limit).ok_or_else(|| search::SearchError::Model {
            detail: "held level limit exceeds i128 range".to_owned(),
        })?;
        let rhs =
            ceil_val
                .checked_sub(listed.offset())
                .ok_or_else(|| search::SearchError::Model {
                    detail: "held level offset overflow".to_owned(),
                })?;
        let rhs_i64 = i64::try_from(rhs).map_err(|_| search::SearchError::Model {
            detail: "held level RHS exceeds i64 range".to_owned(),
        })?;
        let terms = obj.terms().to_vec();
        if terms.is_empty() {
            if rhs_i64 < 0 {
                return Err(search::SearchError::Verify {
                    detail: "empty held objective violated".to_owned(),
                });
            }
            continue;
        }
        let lin = problem::constraint::LinearConstraint::new(terms, domain::Range::AtMost(rhs_i64));
        constraints.push(problem::constraint::Constraint::linear(
            lin,
            problem::constraint::Origin::Level(lvl_id),
        ));
    }

    let base = problem::Problem::new(
        problem::column::Columns::new(cols),
        problem::constraint::Constraints::new(constraints),
        source.objectives().clone(),
        source.tie().clone(),
        source.priorities().clone(),
        source.annotations().clone(),
    );
    let keyed = base
        .keyed(source.keys().clone())
        .map_err(|err| search::SearchError::Model {
            detail: err.to_string(),
        })?;
    let with_fam = keyed
        .with_families(source.families().clone())
        .map_err(|err| search::SearchError::Model {
            detail: err.to_string(),
        })?;
    let built = if let Some(rescale) = source.rescale() {
        with_fam.with_rescale(rescale.clone())
    } else {
        with_fam
    };

    Ok(built)
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, problem};
    use milp_exact::number;

    use crate::policy;
    use crate::search;
    use crate::search::LevelCoordinator as _;

    #[test]
    fn hold_table_cascades_drop_unsettled_to_downstream_validity() {
        let lex = policy::LexHoldPolicy {
            unsettled_exact: policy::UnsettledExactMode::DropHold,
            cascade_drop_invalidates_after: policy::Switch::On,
            ..policy::LexHoldPolicy::default()
        };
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
        };
        let pol_stop = policy::LexHoldPolicy::default();
        assert!(
            coord_stop
                .advance_level(outcome.clone(), &pol_stop)
                .is_err()
        );

        let mut coord_drop = super::LexLevelCoordinator::new(l0);
        let pol_drop = policy::LexHoldPolicy {
            unsettled_exact: policy::UnsettledExactMode::DropHold,
            ..policy::LexHoldPolicy::default()
        };
        assert!(coord_drop.advance_level(outcome, &pol_drop).is_ok());
        assert_eq!(
            coord_drop.hold_state(l0),
            search::HoldState::DroppedUnsettled { level: l0 }
        );
    }
}
