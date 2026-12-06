//! Exact lexicographic level holds (`Exact`, `Relative`, `Drop`), `Sum`/`Max` component
//! combination, and `Validity` lattice filtering matching `LexHoldAndValidity`.

use num_bigint::BigInt;
use num_traits::{Signed as _, ToPrimitive as _, Zero as _};

use milp_core::model::{column, level, problem, row, value};
use milp_core::space::{hold, node as space_node, validity};
use milp_exact::number;

use crate::lex;

/// Kind of hold installed for a completed lexicographic level.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum HoldKind {
    /// No hold installed yet (level still open or final level).
    #[default]
    None,
    /// Hold strictly at the settled optimal value (`rule == Exact`).
    Exact,
    /// Hold loosened by `Tolerance` or `Absolute` rule from a feasible or optimal value.
    Relative,
    /// Dropped hold (cascades to downstream levels and invalidates `After(h)` claims).
    Drop,
}

/// Rule combining objective values across independent components at one lexicographic level.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Combination {
    /// Each component holds its own loosened value independently.
    #[default]
    Sum,
    /// Every component holds the combined loosened maximum over participating components.
    Max,
}

/// Whether a component participates in a [`Combination::Max`] level value.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Participation {
    /// Component contributes to the level maximum.
    #[default]
    Taking,
    /// Component is ignored in `Max` unless all components are `Idle`.
    Idle,
}

/// Settled status of one lexicographic level across components.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LevelStatus {
    /// Level has not yet produced a feasible incumbent.
    #[default]
    Open,
    /// Level produced at least one feasible incumbent without proving optimality.
    Feasible,
    /// Level proved optimality across all active components.
    Optimal,
}

/// Exact hold record stored for one lexicographic level.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HoldRecord {
    /// Target lexicographic level identifier.
    pub level: level::Id,
    /// Hold enforcement state.
    pub kind: HoldKind,
    /// Per-component exact rational upper limits.
    pub limits: Vec<number::Rational>,
}

impl HoldRecord {
    /// Creates an empty [`HoldKind::None`] record for `level`.
    #[must_use]
    pub fn none(level: level::Id, num_components: usize) -> Self {
        Self {
            level,
            kind: HoldKind::None,
            limits: vec![number::Rational::zero(); num_components],
        }
    }
}

/// Tracks installed lexicographic holds across levels `0..N` and enforces `NoStaleCutLeakage`
/// and `HoldSoundness`.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HoldTable {
    records: Vec<HoldRecord>,
    num_components: usize,
}

impl HoldTable {
    /// Creates an empty [`HoldTable`] for `num_levels` and `num_components`.
    #[must_use]
    pub fn new(num_levels: usize, num_components: usize) -> Self {
        let records = (0..num_levels)
            .map(|idx| {
                HoldRecord::none(
                    level::Id::new(u32::try_from(idx).unwrap_or(u32::MAX)),
                    num_components,
                )
            })
            .collect();

        Self {
            records,
            num_components,
        }
    }

    /// Returns the hold record at level index `slot`, if present.
    #[must_use]
    pub fn get(&self, slot: usize) -> Option<&HoldRecord> {
        self.records.get(slot)
    }

    /// Computes and installs a hold for `level_idx` from component `(value, participation)` readings,
    /// enforcing `HoldSoundness` (`Exact` requires `Optimal`; `Relative` requires `Optimal`/`Feasible`
    /// and never tightens below the exact value).
    pub fn install_hold(
        &mut self,
        level_idx: usize,
        rule: level::Rule,
        status: LevelStatus,
        combine: Combination,
        readings: &[(Option<number::Rational>, Participation)],
    ) -> Result<&HoldRecord, lex::LexError> {
        if readings.len() != self.num_components || level_idx >= self.records.len() {
            return Err(lex::LexError::InvalidHoldState);
        }

        let has_taking = readings.iter().any(|(_, p)| *p == Participation::Taking);
        let all_values_present = readings.iter().all(|(v, _)| v.is_some());
        let all_taking_present = readings
            .iter()
            .filter(|(_, p)| *p == Participation::Taking)
            .all(|(v, _)| v.is_some());

        let exact_base = match combine {
            Combination::Sum => {
                if !all_values_present {
                    return Err(lex::LexError::MissingComponentValue);
                }
                readings
                    .iter()
                    .filter_map(|(v, _)| v.as_ref().cloned())
                    .collect::<Vec<_>>()
            }
            Combination::Max => {
                let valid = if has_taking {
                    all_taking_present
                } else {
                    all_values_present
                };
                if !valid {
                    return Err(lex::LexError::MissingComponentValue);
                }
                let max_val = if has_taking {
                    readings
                        .iter()
                        .filter(|(_, p)| *p == Participation::Taking)
                        .filter_map(|(v, _)| v.as_ref())
                        .max()
                        .cloned()
                } else {
                    readings
                        .iter()
                        .filter_map(|(v, _)| v.as_ref())
                        .max()
                        .cloned()
                };
                let m = max_val.ok_or(lex::LexError::MissingComponentValue)?;
                vec![m; self.num_components]
            }
        };

        let (kind, limits) = match rule {
            level::Rule::Exact => {
                if status != LevelStatus::Optimal {
                    return Err(lex::LexError::UnsettledExactHold);
                }
                (HoldKind::Exact, exact_base)
            }
            level::Rule::Tolerance { .. } | level::Rule::Absolute { .. } => {
                if status == LevelStatus::Open || !all_values_present {
                    return Err(lex::LexError::UnsettledRelativeHold);
                }
                let mut loosened = Vec::with_capacity(exact_base.len());
                for base in &exact_base {
                    let next = apply_rule_rational(rule, base)?;
                    if next < *base {
                        return Err(lex::LexError::InvalidHoldState);
                    }
                    loosened.push(next);
                }
                (HoldKind::Relative, loosened)
            }
        };

        let rec = self
            .records
            .get_mut(level_idx)
            .ok_or(lex::LexError::InvalidHoldState)?;
        rec.kind = kind;
        rec.limits = limits;

        Ok(rec)
    }

    /// Drops an earlier hold at `from_level` and cascades [`HoldKind::Drop`] across
    /// `from_level..current_level` matching `DropHold` in `LexHoldAndValidity`.
    pub fn drop_hold(&mut self, from_level: usize, current_level: usize) {
        for idx in from_level..current_level {
            if let Some(rec) = self.records.get_mut(idx)
                && rec.kind != HoldKind::None
            {
                rec.kind = HoldKind::Drop;
                for lim in &mut rec.limits {
                    *lim = number::Rational::zero();
                }
            }
        }
    }

    /// Marks `level_idx` as explicitly [`HoldKind::Drop`] when advancing past an unsettled level.
    pub fn mark_dropped(&mut self, level_idx: usize) {
        if let Some(rec) = self.records.get_mut(level_idx) {
            rec.kind = HoldKind::Drop;
            for lim in &mut rec.limits {
                *lim = number::Rational::zero();
            }
        }
    }

    /// Returns the base [`validity::Validity`] for entering `current_level` (`AllLevels` at level
    /// `0`, `After(prev)` when all earlier holds are `Exact`/`Relative`, or `Level(current_level)`
    /// if any earlier hold was `Drop` or `None`).
    #[must_use]
    pub fn level_entry_validity(&self, current_level: level::Id) -> validity::Validity {
        let slot = current_level.slot();
        if slot == 0 {
            return validity::Validity::below(space_node::NodeId::new(0, 0)).unscoped();
        }
        let all_held = (0..slot).all(|h| {
            self.records
                .get(h)
                .is_some_and(|r| matches!(r.kind, HoldKind::Exact | HoldKind::Relative))
        });
        if all_held && let Some(prev) = self.records.get(slot - 1) {
            level::View::new(prev.level, level::Position::Earlier).after()
        } else {
            level::View::new(current_level, level::Position::Earlier).at_cutoff()
        }
    }

    /// Returns active [`hold::Hold`] limits for `component_idx` up to `current_level` (strictly
    /// excluding `Drop` and `None` holds).
    #[must_use]
    pub fn active_holds_for_component(
        &self,
        component_idx: usize,
        current_level: usize,
    ) -> Vec<hold::Hold> {
        let mut out = Vec::new();
        for rec in self.records.iter().take(current_level) {
            if !matches!(rec.kind, HoldKind::Exact | HoldKind::Relative) {
                continue;
            }
            if let Some(limit) = rec.limits.get(component_idx) {
                let val = rational_to_core_value_ceil(limit);
                out.push(hold::Hold::new(rec.level, val));
            }
        }

        out
    }

    /// Returns `true` iff [`validity::Reach`] holds at `current_level` given active holds
    /// (`After(k)` requires `current_level > k` and zero dropped/none holds in `0..=k`).
    #[must_use]
    pub fn is_reach_active_at(&self, reach: validity::Reach, current_level: level::Id) -> bool {
        match reach {
            validity::Reach::AllLevels => true,
            validity::Reach::Level(k) => current_level == k,
            validity::Reach::After(k) => {
                if current_level <= k {
                    return false;
                }
                (0..=k.slot()).all(|h| {
                    self.records
                        .get(h)
                        .is_some_and(|r| matches!(r.kind, HoldKind::Exact | HoldKind::Relative))
                })
            }
        }
    }

    /// Returns `true` iff `v` holds at `(current_level, lineage)` under active holds
    /// (`NoStaleCutLeakage`).
    #[must_use]
    pub fn is_valid_at(
        &self,
        v: validity::Validity,
        current_level: level::Id,
        lineage: Option<&space_node::Lineage>,
    ) -> bool {
        if !self.is_reach_active_at(v.reach(), current_level) {
            return false;
        }
        match v.region() {
            validity::Region::Global => true,
            validity::Region::Below(_) => lineage.is_some_and(|lin| v.holds_along(lin)),
        }
    }
}

/// Lowers `held` earlier-level limits into exact rows on a cloned [`problem::MipProblem`] so
/// downstream LP relaxations and presolve enforce held objective limits directly.
pub fn apply_holds_to_problem(
    problem: &problem::MipProblem,
    held: &[hold::Hold],
) -> Result<problem::MipProblem, lex::LexError> {
    if held.is_empty() {
        return Ok(problem.clone());
    }

    let mut rows: Vec<row::Row> = problem.rows().iter().map(|(_, r)| r.clone()).collect();

    for h in held {
        let Some(listed) = problem.objectives().level(h.level()) else {
            continue;
        };
        let Some(obj) = problem.objectives().objective(listed.objective()) else {
            continue;
        };
        if obj.terms().is_empty() {
            continue;
        }
        if let Some(whole) = h.limit().integral() {
            let Some(rhs_i128) = whole.checked_sub(listed.offset()) else {
                return Err(lex::LexError::HoldOverflow);
            };
            let rhs_i64 = i64::try_from(rhs_i128).map_err(|_| lex::LexError::HoldOverflow)?;

            if let Some(row_id) = listed.row()
                && let Some(existing) = rows.get_mut(row_id.slot())
            {
                let (cur_lo, cur_hi) = existing.bounds();
                let new_hi = cur_hi.map_or(rhs_i64, |u| u.min(rhs_i64));
                let updated = match cur_lo {
                    Some(lo) => {
                        if lo > new_hi {
                            return Err(lex::LexError::HoldInfeasible);
                        }
                        row::Row::between(existing.terms().to_vec(), lo, new_hi, existing.origin())
                            .map_err(|_| lex::LexError::HoldOverflow)?
                    }
                    None => row::Row::at_most(existing.terms().to_vec(), new_hi, existing.origin()),
                };
                *existing = updated;
            } else {
                rows.push(row::Row::at_most(
                    obj.terms().to_vec(),
                    rhs_i64,
                    row::Origin::Level(h.level()),
                ));
            }
            continue;
        }

        // Exact fractional hold `c^T x + offset <= p / q` scales cleanly to `(q * c)^T x <= p - q * offset`
        // whenever all scaled terms and RHS fit in `i64`; otherwise fall back to `ceil` relaxation.
        let p = h.limit().numerator();
        let q = h.limit().denominator();
        let scaled_row = q
            .checked_mul(listed.offset())
            .and_then(|q_off| p.checked_sub(q_off))
            .and_then(|rhs_128| i64::try_from(rhs_128).ok())
            .and_then(|rhs_64| {
                let terms: Option<Vec<(column::Id, i64)>> = obj
                    .terms()
                    .iter()
                    .map(|&(col, coeff)| {
                        i128::from(coeff)
                            .checked_mul(q)
                            .and_then(|v| i64::try_from(v).ok())
                            .map(|c64| (col, c64))
                    })
                    .collect();
                terms.map(|t| (t, rhs_64))
            });
        if let Some((scaled_terms, scaled_rhs)) = scaled_row {
            rows.push(row::Row::at_most(
                scaled_terms,
                scaled_rhs,
                row::Origin::Level(h.level()),
            ));
            continue;
        }

        let limit_i128 = h.limit().ceil();
        let Some(rhs_i128) = limit_i128.checked_sub(listed.offset()) else {
            return Err(lex::LexError::HoldOverflow);
        };
        let rhs_i64 = i64::try_from(rhs_i128).map_err(|_| lex::LexError::HoldOverflow)?;

        if let Some(row_id) = listed.row()
            && let Some(existing) = rows.get_mut(row_id.slot())
        {
            let (cur_lo, cur_hi) = existing.bounds();
            let new_hi = cur_hi.map_or(rhs_i64, |u| u.min(rhs_i64));
            let updated = match cur_lo {
                Some(lo) => {
                    if lo > new_hi {
                        return Err(lex::LexError::HoldInfeasible);
                    }
                    row::Row::between(existing.terms().to_vec(), lo, new_hi, existing.origin())
                        .map_err(|_| lex::LexError::HoldOverflow)?
                }
                None => row::Row::at_most(existing.terms().to_vec(), new_hi, existing.origin()),
            };
            *existing = updated;
        } else {
            rows.push(row::Row::at_most(
                obj.terms().to_vec(),
                rhs_i64,
                row::Origin::Level(h.level()),
            ));
        }
    }

    let mut next = problem::MipProblem::new(
        problem.columns().clone(),
        row::Rows::new(rows),
        problem.indicators().clone(),
        problem.objectives().clone(),
        problem.tie().clone(),
        problem.priorities().clone(),
        problem.annotations().clone(),
    );
    if !problem.families().is_empty() {
        next = next
            .with_families(problem.families().clone())
            .map_err(|_| lex::LexError::InvalidHoldState)?;
    }

    Ok(next)
}

fn apply_rule_rational(
    rule: level::Rule,
    val: &number::Rational,
) -> Result<number::Rational, lex::LexError> {
    if let Some((num, den)) = val.as_ratio_i128()
        && let Some(core_val) = value::Value::ratio(num, den)
        && let Ok(held_val) = rule.hold(core_val)
    {
        return Ok(value_to_rational(held_val));
    }
    match rule {
        level::Rule::Exact => Ok(val.clone()),
        level::Rule::Absolute { amount } if amount >= 0 => {
            Ok(val.clone() + number::Rational::from(amount))
        }
        level::Rule::Tolerance {
            numerator,
            denominator,
        } if denominator > 0 => {
            let big = val.to_big_rational();
            let abs_big = if big.is_negative() {
                -big.clone()
            } else {
                big.clone()
            };
            let slack_big = (abs_big.numer() * BigInt::from(numerator))
                / (abs_big.denom() * BigInt::from(denominator));
            Ok(number::Rational::from_big(
                big + num_rational::BigRational::from_integer(slack_big),
            ))
        }
        _ => Err(lex::LexError::InvalidHoldState),
    }
}

fn rational_to_core_value_ceil(r: &number::Rational) -> value::Value {
    if let Some((n, d)) = r.as_ratio_i128()
        && let Some(v) = value::Value::ratio(n, d)
    {
        return v;
    }
    let big = r.to_big_rational();
    let (q, rem) = (big.numer() / big.denom(), big.numer() % big.denom());
    let ceil_big = if !rem.is_zero() && !big.is_negative() {
        q + 1
    } else {
        q
    };

    value::Value::from(ceil_big.to_i128().unwrap_or(i128::MAX))
}

fn value_to_rational(v: value::Value) -> number::Rational {
    if let Some(whole) = v.integral() {
        return number::Rational::from(whole);
    }
    let big =
        num_rational::BigRational::new(BigInt::from(v.numerator()), BigInt::from(v.denominator()));

    number::Rational::from_big(big)
}
