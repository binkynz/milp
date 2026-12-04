//! Dual-proof conflict rows learned from closed branch-and-bound nodes, storage caps, and
//! domain-propagation results.
//!
//! # References
//!
//! - J. Witzig, T. Berthold, S. Heinz (2017). Experiments with conflict analysis in mixed integer programming. In CPAIOR 2017, LNCS 10335, Springer, pp. 211-220.
//! - Sander Borst, Leon Eifler, Ambros Gleixner (2024). Certified constraint propagation and dual proof analysis in a numerically exact MIP solver. arXiv:2403.13567.

pub mod aggregation {
    //! Exact integer aggregation of LP dual-proof multipliers into learned conflict rows.
    //!
    //! # References
    //!
    //! - J. Witzig, T. Berthold, S. Heinz (2017). Experiments with conflict analysis in mixed integer programming. In CPAIOR 2017, LNCS 10335, Springer, pp. 211-220.
    //! - Sander Borst, Leon Eifler, Ambros Gleixner (2024). Certified constraint propagation and dual proof analysis in a numerically exact MIP solver. arXiv:2403.13567.

    use crate::cut::{conflict, pool};
    use crate::invariant;
    use crate::lp::analysis;
    use crate::lp::trail;
    use crate::model::level;
    use crate::space::validity;

    /// Objective cutoff bound combined into an aggregated conflict row.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Cutoff {
        /// Objective identifier in the node LP engine.
        pub objective: milp_simplex::objective::Id,
        /// Upper bound on the objective value enforced by the cutoff.
        pub bound: i64,
    }

    /// Aggregates exact dual-proof multipliers over a read-only node LP [`analysis::Analysis`].
    ///
    /// Scales dyadic multipliers `numerator · 2^-exponent` by a common power of two into `i128`
    /// integers and combines active engine row ranges (and optionally a cutoff objective) exactly.
    #[derive(Clone, Copy)]
    pub struct Aggregation<'a> {
        analysis: analysis::Analysis<'a>,
    }

    impl<'a> Aggregation<'a> {
        // Shifts past this would leave i128 for any row worth reading.
        const SHIFT: u32 = 120;

        /// Creates an aggregation helper over `analysis`.
        pub fn new(analysis: analysis::Analysis<'a>) -> Aggregation<'a> {
            Aggregation { analysis }
        }

        /// Counts the matrix nonzeros that [`Aggregation::row`] would scan for `listed`.
        ///
        /// Returns `None` if any nonzero multiplier names a row absent from the node LP.
        pub fn reads(&self, listed: &[conflict::Multiplier]) -> Option<u64> {
            listed
                .iter()
                .filter(|multiplier| multiplier.numerator() != 0)
                .try_fold(0_u64, |sum, multiplier| {
                    let line = self.analysis.line(multiplier.row())?;
                    Some(sum.saturating_add(line.terms().len() as u64))
                })
        }

        /// Forms the exact aggregated inequality `g·x ≥ beta` from `listed` multipliers and optional
        /// objective [`Cutoff`].
        ///
        /// Returns `None` if any multiplier depends on a free (steering-only) row side, any shift
        /// exceeds `i128` width, a row or column is missing, or arithmetic overflows.
        pub fn row(
            &self,
            listed: &[conflict::Multiplier],
            cutoff: Option<Cutoff>,
        ) -> Option<conflict::Aggregated> {
            let listed: Vec<&conflict::Multiplier> = listed
                .iter()
                .filter(|multiplier| multiplier.numerator() != 0)
                .collect();
            let top = listed
                .iter()
                .map(|multiplier| i32::from(multiplier.exponent()))
                .fold(0_i32, i32::max);
            let mut g = vec![0_i128; self.analysis.columns()];
            let mut beta = 0_i128;
            let mut read = 0_u64;

            for multiplier in listed {
                let shift = u32::try_from(top - i32::from(multiplier.exponent())).ok()?;
                if shift > Aggregation::SHIFT {
                    return None;
                }
                let y = i128::from(multiplier.numerator()).checked_mul(1_i128 << shift)?;
                let line = self.analysis.line(multiplier.row())?;
                // A positive multiplier weighs the row's lower side, a negative one its upper.
                let steering = line.steering();
                if (y > 0 && steering.lower) || (y < 0 && steering.upper) {
                    return None;
                }
                let low = y.checked_mul(i128::from(line.lower()))?;
                let high = y.checked_mul(i128::from(line.upper()))?;
                beta = beta.checked_add(low.min(high))?;
                read = read.saturating_add(line.terms().len() as u64);
                for (column, a) in line.terms() {
                    let slot = g.get_mut(column.slot())?;
                    *slot = slot.checked_add(y.checked_mul(i128::from(*a))?)?;
                }
            }

            if let Some(Cutoff { objective, bound }) = cutoff {
                let top = u32::try_from(top)
                    .ok()
                    .filter(|top| *top <= Aggregation::SHIFT)?;
                let scale = 1_i128 << top;
                let costs = self.analysis.costs(objective)?;
                read = read.saturating_add(costs.len() as u64);
                for (column, cost) in costs {
                    let slot = g.get_mut(column.slot())?;
                    *slot = slot.checked_sub(scale.checked_mul(i128::from(cost))?)?;
                }
                beta = beta.checked_sub(scale.checked_mul(i128::from(bound))?)?;
            }

            let terms = self
                .analysis
                .map()
                .columns()
                .zip(g)
                .filter(|(_, g)| *g != 0)
                .map(|((id, _), g)| (id, g))
                .collect();

            Some(conflict::Aggregated::new(terms, beta, read))
        }

        /// Computes the [`pool::Proof`] establishing where the aggregated row holds.
        ///
        /// Fails with [`invariant::Error`] if a nonzero multiplier names an unmapped row, reads a
        /// level-cap range from a different level, or combines rows with incompatible validities.
        pub fn proof(
            &self,
            listed: &[conflict::Multiplier],
            level: level::Id,
            at_cutoff: validity::Validity,
            cutoff: Option<i64>,
        ) -> Result<pool::Proof, invariant::Error> {
            let at = || invariant::Error::new(&"cut::conflict::proof");
            let lines = listed
                .iter()
                .filter(|multiplier| multiplier.numerator() != 0)
                .map(|multiplier| self.analysis.line(multiplier.row()))
                .collect::<Option<Vec<_>>>()
                .ok_or_else(at)?;
            let mut capped = false;
            for line in &lines {
                match line.source() {
                    trail::RangeSource::Model | trail::RangeSource::Held(_) => {}
                    trail::RangeSource::Cap(own) if own == level => capped = true,
                    trail::RangeSource::Cap(_) => return Err(at()),
                }
            }
            let held = lines
                .iter()
                .map(|line| line.validity())
                .collect::<Option<Vec<_>>>()
                .ok_or_else(at)?;
            let rows = validity::Validity::joined_along(
                self.analysis.problem(),
                held,
                self.analysis.lineage(),
            )
            .ok_or_else(at)?;
            let cap = capped.then_some(at_cutoff);

            Ok(match cutoff {
                Some(bound) => pool::Proof::Cutoff {
                    rows,
                    cap,
                    cutoff: at_cutoff,
                    level,
                    bound,
                },
                None => pool::Proof::Farkas { rows, cap },
            })
        }
    }
}
pub mod propagator {
    //! Activity-based exact domain propagation over stored learned conflict rows.
    //!
    //! # References
    //!
    //! - J. Witzig, T. Berthold, S. Heinz (2017). Experiments with conflict analysis in mixed integer programming. In CPAIOR 2017, LNCS 10335, Springer, pp. 211-220.
    //! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.

    use milp_simplex::bound;

    use crate::cut;
    use crate::cut::{conflict, pool};
    use crate::lp::{change, domain, map, propagation};
    use crate::model::level;

    /// Single-pass exact activity propagator over the conflict section of a [`pool::CutPool`].
    ///
    /// Scans learned rows valid at `level` in commit order up to `cap` nonzeros, updating row ages
    /// based on whether each row deduced a tightening or proved the domain empty.
    pub struct Propagator<'a> {
        pool: &'a mut pool::CutPool,
        map: &'a map::Map,
        level: level::Id,
        cap: u64,
    }

    impl<'a> Propagator<'a> {
        /// Creates a conflict-row propagator over `pool` for `level`, capped at `cap` nonzeros.
        pub fn new(
            pool: &'a mut pool::CutPool,
            map: &'a map::Map,
            level: level::Id,
            cap: u64,
        ) -> Propagator<'a> {
            Propagator {
                pool,
                map,
                level,
                cap,
            }
        }

        /// Sweeps valid conflict rows against `start` and returns the tightened domain or emptying row.
        pub fn run(self, start: &domain::Domain) -> conflict::Swept {
            let refs: Vec<cut::ConflictRef> = self
                .pool
                .conflicts()
                .iter()
                .filter(|(_, record)| record.validity().reach().holds_at(self.level))
                .map(|(at, _)| at)
                .collect();
            let mut domain = start.clone();
            let mut readings = Vec::new();
            let mut touched = 0_u64;

            for at in refs {
                if touched >= self.cap {
                    break;
                }
                let Some(record) = self.pool.conflicts().get(at) else {
                    continue;
                };
                touched = touched.saturating_add(record.row().support() as u64);
                let read = Propagator::read(record.row(), &domain, self.map);
                let deduced = match &read {
                    Read::Unread => continue,
                    Read::Empty => true,
                    Read::Tightened(changes) => !changes.is_empty(),
                };
                if let Some(record) = self.pool.conflicts_mut().get_mut(at) {
                    record.read(deduced);
                }
                match read {
                    Read::Unread => {}
                    Read::Empty => {
                        return conflict::Swept::Empty {
                            at,
                            readings,
                            touched,
                        };
                    }
                    Read::Tightened(changes) if changes.is_empty() => {}
                    Read::Tightened(changes) => {
                        domain = domain.with(&changes);
                        readings.push(conflict::Reading::new(at, changes));
                    }
                }
            }

            conflict::Swept::Tightened {
                domain,
                readings,
                touched,
            }
        }

        fn read(row: &conflict::Row, domain: &domain::Domain, map: &map::Map) -> Read {
            let Some(most) = row.terms().iter().try_fold(0_i128, |sum, (id, a)| {
                let interval = domain.of(*id)?;
                let a = i128::from(*a);
                let low = a.checked_mul(i128::from(interval.lower()))?;
                let high = a.checked_mul(i128::from(interval.upper()))?;
                sum.checked_add(low.max(high))
            }) else {
                return Read::Unread;
            };
            let lower = i128::from(row.lower());
            if most < lower {
                return Read::Empty;
            }

            let changes = row
                .terms()
                .iter()
                .filter_map(|(id, a)| {
                    let interval = domain.of(*id)?;
                    let kind = map.integrality(*id)?;
                    let a = i128::from(*a);
                    let low = a * i128::from(interval.lower());
                    let high = a * i128::from(interval.upper());
                    // a·x is at least the side less the most the other terms take.
                    let needed = lower - (most - low.max(high));
                    match a > 0 {
                        true => {
                            let from = propagation::Rounding::up(needed, a, kind);
                            let from = i64::try_from(from).ok()?;
                            (from > interval.lower())
                                .then(|| change::Change::new(*id, bound::Side::Lower, from))
                        }
                        false => {
                            let to = propagation::Rounding::down(needed, a, kind);
                            let to = i64::try_from(to).ok()?;
                            (to < interval.upper())
                                .then(|| change::Change::new(*id, bound::Side::Upper, to))
                        }
                    }
                })
                .collect::<Vec<_>>();

            Read::Tightened(changes)
        }
    }

    enum Read {
        Unread,
        Empty,
        Tightened(Vec<change::Change>),
    }
}

use milp_simplex::bound;

use crate::certificate::derivation;
use crate::cut;
use crate::cut::pool;
use crate::lp::analysis;
use crate::lp::{change, column, domain, trail};
use crate::model::column as core_column;
use crate::model::ratio;

/// Exact dual-proof row `g·x ≥ beta` in `i128` prior to normalization and storage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Aggregated {
    terms: Vec<(column::Id, i128)>,
    beta: i128,
    read: u64,
}

impl Aggregated {
    /// Creates an aggregated conflict row from nonzero `terms` (in column order), lower bound
    /// `beta`, and `read` nonzeros scanned.
    pub fn new(terms: Vec<(column::Id, i128)>, beta: i128, read: u64) -> Aggregated {
        Aggregated { terms, beta, read }
    }

    /// Returns the nonzero `(column, coefficient)` terms in canonical column order.
    pub fn terms(&self) -> &[(column::Id, i128)] {
        &self.terms
    }

    /// Returns the exact lower bound `beta` of `g·x ≥ beta`.
    pub fn beta(&self) -> i128 {
        self.beta
    }

    /// Returns the number of matrix nonzeros read while forming this row.
    pub fn read(&self) -> u64 {
        self.read
    }

    /// Consumes the row into its `(terms, beta)` components.
    pub fn into_parts(self) -> (Vec<(column::Id, i128)>, i128) {
        (self.terms, self.beta)
    }

    /// Computes `beta - max_{x in boxes} g·x`, positive when `boxes` violates the row.
    ///
    /// Returns `None` if a column box is missing or arithmetic overflows `i128`.
    pub fn margin(&self, boxes: &[(i64, i64)]) -> Option<i128> {
        self.margin_over(boxes, |_, _| milp_simplex::column::Steering::NONE)
    }

    /// Computes `beta - max g·x` over the active bounds held in `trail`.
    ///
    /// Returns `None` if the maximum depends on a free (steering-only) bound or overflows `i128`.
    pub fn trailed_margin(&self, trail: &trail::Trail) -> Option<i128> {
        self.margin_over(trail.boxes(), |id, held| trail.steered(id).steering(held))
    }

    /// Normalizes this row into a storable primitive [`Row`] with at most `support` continuous
    /// elimination excess.
    ///
    /// Eliminates continuous columns beyond `support` using root base bounds, divides by the GCD
    /// (rounding `beta` up when all remaining columns are integer), and rejects rows that depend
    /// on free sides or overflow `i64`.
    pub fn stored(&self, analysis: &analysis::Analysis<'_>, support: usize) -> Option<Row> {
        let trail = analysis.trail();
        let base = trail.base();
        let mut excess = self.terms.len().saturating_sub(support);
        let mut beta = self.beta;
        let mut terms: Vec<(column::Id, i128)> = Vec::with_capacity(self.terms.len());
        let mut whole = true;
        for (id, g) in &self.terms {
            let integer = analysis.integrality(*id) == Some(core_column::Integrality::Integer);
            if !integer && excess > 0 {
                let (lower, upper) = base.get(id.slot())?;
                // The maximum of g·x reads the upper side for g > 0 and lower for g < 0.
                let steering = trail.steered(*id).steering((*lower, *upper));
                if (*g > 0 && steering.upper) || (*g < 0 && steering.lower) {
                    return None;
                }
                let low = g.checked_mul(i128::from(*lower))?;
                let high = g.checked_mul(i128::from(*upper))?;
                beta = beta.checked_sub(low.max(high))?;
                excess -= 1;
                continue;
            }
            // A kept term is evaluated at every node the row reaches, so free sides are rejected.
            if trail.steered(*id).free() {
                return None;
            }
            whole = whole && integer;
            terms.push((*id, *g));
        }

        let sides = terms.iter().fold(0_u128, |divisor, (_, g)| {
            Aggregated::gcd(divisor, g.unsigned_abs())
        });
        let divisor = match whole {
            true => sides,
            false => Aggregated::gcd(sides, beta.unsigned_abs()),
        };
        let divisor = i128::try_from(divisor)
            .ok()
            .filter(|divisor| *divisor > 0)?;
        let lower = match whole {
            true => -(-beta).div_euclid(divisor),
            false => beta / divisor,
        };

        Some(Row::new(
            terms
                .into_iter()
                .map(|(id, g)| Some((id, i64::try_from(g / divisor).ok()?)))
                .collect::<Option<Vec<_>>>()?,
            i64::try_from(lower).ok()?,
        ))
    }

    fn margin_over(
        &self,
        boxes: &[(i64, i64)],
        steering: impl Fn(column::Id, (i64, i64)) -> milp_simplex::column::Steering,
    ) -> Option<i128> {
        let most = self.terms.iter().try_fold(0_i128, |sum, (id, g)| {
            let (lower, upper) = boxes.get(id.slot())?;
            let steering = steering(*id, (*lower, *upper));
            if (*g > 0 && steering.upper) || (*g < 0 && steering.lower) {
                return None;
            }
            let low = g.checked_mul(i128::from(*lower))?;
            let high = g.checked_mul(i128::from(*upper))?;
            sum.checked_add(low.max(high))
        })?;

        self.beta.checked_sub(most)
    }

    fn gcd(left: u128, right: u128) -> u128 {
        milp_exact::integer::gcd_u128(left, right)
    }
}

/// Capacity and density limits governing the cut pool's learned-conflict section.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Caps {
    /// Maximum stored conflict rows derived from infeasibility proofs.
    pub infeasible: u32,
    /// Maximum stored conflict rows derived from cutoff proofs.
    pub cutoff: u32,
    /// Maximum total nonzeros across all stored conflict rows.
    pub nonzeros: u64,
    /// Maximum mean conflict support as a multiple of the node LP's mean row support.
    pub rows_dense: u32,
    /// Maximum mean conflict support as a fraction of the node LP's column count.
    pub columns_dense: ratio::Ratio,
}

impl Default for Caps {
    fn default() -> Caps {
        Caps {
            infeasible: 128,
            cutoff: 128,
            nonzeros: 65_536,
            rows_dense: 8,
            columns_dense: ratio::Ratio::new(1, 8).unwrap_or(ratio::Ratio::ZERO),
        }
    }
}

/// Learned conflict [`Row`] paired with its [`pool::Proof`] and optional proof-writer derivation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Learned {
    row: Row,
    proof: pool::Proof,
    stated: Option<derivation::Derivation>,
}

impl Learned {
    /// Creates a learned conflict row with `proof` and no certificate-sink derivation.
    pub fn new(row: Row, proof: pool::Proof) -> Learned {
        Learned {
            row,
            proof,
            stated: None,
        }
    }

    /// Creates a learned conflict row carrying an explicit proof-writer `stated` derivation.
    pub fn stated(row: Row, proof: pool::Proof, stated: derivation::Derivation) -> Learned {
        Learned {
            row,
            proof,
            stated: Some(stated),
        }
    }

    /// Returns the learned primitive inequality.
    pub fn row(&self) -> &Row {
        &self.row
    }

    /// Returns the validity proof justifying this conflict row.
    pub fn proof(&self) -> &pool::Proof {
        &self.proof
    }

    pub(crate) fn into_parts(self) -> (Row, pool::Proof, Option<derivation::Derivation>) {
        (self.row, self.proof, self.stated)
    }
}

/// Single engine row weight `numerator · 2^-exponent` in a dual proof.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Multiplier {
    row: milp_simplex::row::Id,
    numerator: i64,
    exponent: i16,
}

impl Multiplier {
    /// Constructs a dyadic row multiplier for engine row `row`.
    pub fn new(row: milp_simplex::row::Id, numerator: i64, exponent: i16) -> Multiplier {
        Multiplier {
            row,
            numerator,
            exponent,
        }
    }

    /// Returns the simplex engine row identifier.
    pub fn row(&self) -> milp_simplex::row::Id {
        self.row
    }

    /// Returns the integer numerator of `numerator · 2^-exponent`.
    pub fn numerator(&self) -> i64 {
        self.numerator
    }

    /// Returns the binary exponent of `numerator · 2^-exponent`.
    pub fn exponent(&self) -> i16 {
        self.exponent
    }
}

impl From<&(milp_simplex::row::Id, bound::Multiplier)> for Multiplier {
    fn from((row, multiplier): &(milp_simplex::row::Id, bound::Multiplier)) -> Multiplier {
        Multiplier::new(*row, multiplier.numerator(), multiplier.exponent())
    }
}

/// Bound tightenings deduced by propagating one stored learned conflict row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Reading {
    at: cut::ConflictRef,
    changes: Vec<change::Change>,
}

impl Reading {
    /// Returns the pool conflict record that produced these tightenings.
    pub fn at(&self) -> cut::ConflictRef {
        self.at
    }

    /// Returns the strict bound tightenings deduced by this row.
    pub fn changes(&self) -> &[change::Change] {
        &self.changes
    }

    pub(crate) fn new(at: cut::ConflictRef, changes: Vec<change::Change>) -> Reading {
        Reading { at, changes }
    }
}

/// Primitive learned conflict inequality `Σ a·x ≥ lower` stored for domain propagation.
///
/// Conflict rows never enter the simplex LP; they are read solely by [`propagator::Propagator`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Row {
    terms: Vec<(column::Id, i64)>,
    lower: i64,
}

impl Row {
    /// Creates a primitive conflict row from nonzero `terms` (in column order) and `lower`.
    pub fn new(terms: Vec<(column::Id, i64)>, lower: i64) -> Row {
        Row { terms, lower }
    }

    /// Returns the nonzero `(column, coefficient)` terms in canonical column order.
    pub fn terms(&self) -> &[(column::Id, i64)] {
        &self.terms
    }

    /// Returns the integer lower bound `lower` of `Σ a·x ≥ lower`.
    pub fn lower(&self) -> i64 {
        self.lower
    }

    /// Returns the number of nonzero terms in the row.
    pub fn support(&self) -> usize {
        self.terms.len()
    }
}

/// Node LP dimensions used to evaluate the conflict section's mean-density admission rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    rows: u64,
    columns: u64,
    nonzeros: u64,
}

impl Shape {
    /// Constructs an LP shape from its row, column, and nonzero counts.
    pub fn new(rows: u64, columns: u64, nonzeros: u64) -> Shape {
        Shape {
            rows,
            columns,
            nonzeros,
        }
    }

    // Whether `count` kept rows of `nonzeros` in all are within the density rule.
    pub(crate) fn admits(&self, caps: &Caps, count: u64, nonzeros: u64) -> bool {
        let nonzeros = u128::from(nonzeros);
        let count = u128::from(count);
        let by_rows = nonzeros.saturating_mul(u128::from(self.rows.max(1)))
            <= count
                .saturating_mul(u128::from(caps.rows_dense))
                .saturating_mul(u128::from(self.nonzeros));
        let by_columns = nonzeros
            .saturating_mul(u128::from(caps.columns_dense.denominator().get()))
            <= count
                .saturating_mul(u128::from(caps.columns_dense.numerator()))
                .saturating_mul(u128::from(self.columns));

        by_rows || by_columns
    }
}

/// Outcome of sweeping the pool's learned conflict rows over a node [`domain::Domain`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Swept {
    /// Every scanned conflict row remained feasible, leaving the tightened `domain`.
    Tightened {
        /// Resulting tightened column domain after applying all `readings`.
        domain: domain::Domain,
        /// Per-row deductions in sweep order.
        readings: Vec<Reading>,
        /// Total conflict-row nonzeros read during the sweep.
        touched: u64,
    },
    /// Conflict row `at` proved the node domain empty.
    Empty {
        /// Conflict record violated by every point in the domain.
        at: cut::ConflictRef,
        /// Deductions applied before `at` emptied the domain.
        readings: Vec<Reading>,
        /// Total conflict-row nonzeros read up to and including `at`.
        touched: u64,
    },
}

#[cfg(test)]
mod tests {
    use milp_simplex::row;

    use crate::cut::conflict::{self, aggregation};
    use crate::cut::{fixture, pool};
    use crate::lp::{self, column};
    use crate::model::column as core_column;
    use crate::model::level;
    use crate::space::validity;

    // Two integer columns in [0, 3] and a continuous one in [0, 4]; x + y ≥ 4, 3x + 2z ≤ 6 and
    // y − z ≤ 1.
    pub(super) fn program() -> (lp::NodeLp, [column::Id; 3], [milp_simplex::row::Id; 3]) {
        let mixed = fixture::Mixed::new(
            vec![
                (0, 3, core_column::Integrality::Integer),
                (0, 3, core_column::Integrality::Integer),
                (0, 4, core_column::Integrality::Continuous),
            ],
            vec![
                (vec![1, 1, 0], row::Range::AtLeast(4)),
                (vec![3, 0, 2], row::Range::AtMost(6)),
                (vec![0, 1, -1], row::Range::AtMost(1)),
            ],
        );
        let lp = mixed.lp();
        let columns: Vec<column::Id> = lp.formulation().map().columns().map(|(id, _)| id).collect();
        let rows: Vec<milp_simplex::row::Id> =
            lp.formulation().rows().iter().map(|row| row.id()).collect();
        let (columns, rows) = (columns.try_into().unwrap(), rows.try_into().unwrap());

        (lp, columns, rows)
    }

    pub(super) fn at_cutoff(slot: u32) -> validity::Validity {
        level::View::new(level::Id::new(slot), level::Position::Earlier).at_cutoff()
    }

    pub(super) fn farkas(lp: &lp::NodeLp) -> pool::Proof {
        pool::Proof::Farkas {
            rows: lp.formulation().problem().validity(),
            cap: None,
        }
    }

    // Every point of the boxes that meets the rows, the continuous column at halves.
    fn points() -> Vec<[i64; 3]> {
        let mut points = Vec::new();
        for x in 0..=3_i64 {
            for y in 0..=3_i64 {
                for z in 0..=8_i64 {
                    if 2 * (x + y) >= 8 && 6 * x + 2 * z <= 12 && 2 * y - z <= 2 {
                        points.push([2 * x, 2 * y, z]);
                    }
                }
            }
        }

        points
    }

    // A hand-written combination of the rows is met, as a row, by every point that meets them, the
    // stored form with it, and a proof over the problem's own rows holds at every level.
    #[test]
    fn a_combination_of_rows_holds_at_every_point_of_them() {
        let (lp, columns, rows) = program();
        let aggregation = aggregation::Aggregation::new(lp.analysis());
        for (first, second, third) in [
            (1, -1, 0),
            (3, -1, -2),
            (1, 0, -1),
            (5, -3, -7),
            (0, -1, -1),
        ] {
            let listed = [
                conflict::Multiplier::new(rows[0], first, 0),
                conflict::Multiplier::new(rows[1], second, 1),
                conflict::Multiplier::new(rows[2], third, 2),
            ];
            let aggregated = aggregation.row(&listed, None).unwrap();
            let stored = aggregated.stored(&lp.analysis(), usize::MAX).unwrap();
            for point in points() {
                let value = |terms: &mut dyn Iterator<Item = (column::Id, i128)>| -> i128 {
                    terms
                        .map(|(id, a)| a * i128::from(*point.get(id.slot()).unwrap()))
                        .sum::<i128>()
                };
                let whole = value(&mut aggregated.terms().iter().copied());
                assert!(whole >= 2 * aggregated.beta(), "{listed:?} at {point:?}");
                let kept = value(&mut stored.terms().iter().map(|(id, a)| (*id, i128::from(*a))));
                assert!(
                    kept >= 2 * i128::from(stored.lower()),
                    "{listed:?} at {point:?}"
                );
            }
            let proved = aggregation
                .proof(&listed, level::Id::new(0), at_cutoff(0), None)
                .unwrap();
            assert_eq!(
                proved.validity().map(|validity| validity.reach()),
                Some(validity::Reach::AllLevels)
            );
            assert_eq!(aggregation.reads(&listed), Some(aggregated.read()));
        }
        assert_eq!(columns.len(), 3);
    }

    // A continuous column gives way to its bound once the row is wider than the support asked for,
    // and the row left still holds at every point.
    #[test]
    fn a_wide_row_gives_up_its_continuous_column_for_its_bound() {
        let (lp, columns, rows) = program();
        let listed = [
            conflict::Multiplier::new(rows[0], 3, 0),
            conflict::Multiplier::new(rows[1], -2, 0),
            conflict::Multiplier::new(rows[2], -1, 0),
        ];
        let aggregated = aggregation::Aggregation::new(lp.analysis())
            .row(&listed, None)
            .unwrap();
        let whole = aggregated.stored(&lp.analysis(), 3).unwrap();
        let narrowed = aggregated.stored(&lp.analysis(), 2).unwrap();

        assert_eq!(whole.support(), 3);
        assert_eq!(narrowed.support(), 2);
        assert!(narrowed.terms().iter().all(|(id, _)| *id != columns[2]));
        for point in points() {
            let kept: i64 = narrowed
                .terms()
                .iter()
                .map(|(id, a)| a * point.get(id.slot()).unwrap())
                .sum();
            assert!(kept >= 2 * narrowed.lower(), "{point:?}");
        }
    }

    // Multipliers whose scales are too far apart, or whose products leave i128, make no row:
    // nothing is learned.
    #[test]
    fn an_aggregation_that_leaves_i128_learns_nothing() {
        let (lp, _, rows) = program();
        let aggregation = aggregation::Aggregation::new(lp.analysis());
        let spread = [
            conflict::Multiplier::new(rows[0], 1, 0),
            conflict::Multiplier::new(rows[1], -1, 121),
        ];
        let heavy = [
            conflict::Multiplier::new(rows[0], i64::MAX, 0),
            conflict::Multiplier::new(rows[1], -i64::MAX, 100),
        ];

        assert_eq!(aggregation.row(&spread, None), None);
        assert_eq!(aggregation.row(&heavy, None), None);
    }

    // A row exact in i128 whose most over the boxes leaves i128 has no margin to read: the row is
    // made, and nothing says whether the boxes miss it.
    #[test]
    fn a_row_whose_activity_leaves_i128_has_no_margin() {
        let (lp, _, rows) = program();
        let aggregation = aggregation::Aggregation::new(lp.analysis());
        // A weight of 3 · 2^51 beside one at 2^-21 scales to 3 · 2^72: its row's sides still fit,
        // and two columns of that weight over boxes as wide as a bound may be do not.
        let listed = [
            conflict::Multiplier::new(rows[0], 3 << 51, 0),
            conflict::Multiplier::new(rows[2], -1, 21),
        ];
        let aggregated = aggregation.row(&listed, None).unwrap();
        let wide = [(0, 1 << 53), (0, 1 << 53), (0, 4)];

        assert_eq!(aggregated.margin(&wide), None);
        // Over the program's own boxes, or with the weights nearer each other, there is one to read.
        assert!(aggregated.margin(&[(0, 3), (0, 3), (0, 4)]).is_some());
        let near = [
            conflict::Multiplier::new(rows[0], 3 << 51, 0),
            conflict::Multiplier::new(rows[2], -1, 0),
        ];
        let aggregated = aggregation.row(&near, None).unwrap();
        assert!(aggregated.margin(&wide).is_some());
    }

    // A row exact in i128 whose terms leave i64 once divided by their common divisor is not stored.
    #[test]
    fn a_row_that_leaves_i64_after_the_divisor_is_not_stored() {
        let (lp, _, rows) = program();
        let aggregation = aggregation::Aggregation::new(lp.analysis());
        let listed = [
            conflict::Multiplier::new(rows[0], (1 << 62) + 1, 0),
            conflict::Multiplier::new(rows[1], -((1 << 62) + 3), 0),
        ];
        let aggregated = aggregation.row(&listed, None).unwrap();

        assert_eq!(aggregated.stored(&lp.analysis(), usize::MAX), None);
        // The same weights over a common factor are stored once it is divided out.
        let scaled = [
            conflict::Multiplier::new(rows[0], 1 << 62, 0),
            conflict::Multiplier::new(rows[1], -(1 << 62), 0),
        ];
        let stored = aggregation
            .row(&scaled, None)
            .unwrap()
            .stored(&lp.analysis(), usize::MAX)
            .unwrap();
        assert!(stored.terms().iter().all(|(_, a)| a.abs() <= 3));
    }

    mod free {
        use milp_simplex::{bound, row};

        use crate::cut::conflict::{self, aggregation};
        use crate::cut::fixture;
        use crate::lp::column;
        use crate::model::column as core_column;

        // The program of the other tests with z's upper side left free and stated by a row of its own:
        // y − z ≤ 1 then takes its lower side from that free side, and a proof may weigh only its upper.
        // A row that weighs the free side is refused; one that does not holds at every point; a stored
        // row whose continuous term would give way to the free side is refused, and so is a margin that
        // reads it.
        #[test]
        fn a_free_side_is_never_weighed_nor_given_way_to() {
            let mixed = fixture::Mixed::new(
                vec![
                    (0, 3, core_column::Integrality::Integer),
                    (0, 3, core_column::Integrality::Integer),
                    (0, 4, core_column::Integrality::Continuous),
                ],
                vec![
                    (vec![1, 1, 0], row::Range::AtLeast(4)),
                    (vec![3, 0, 2], row::Range::AtMost(6)),
                    (vec![0, 1, -1], row::Range::AtMost(1)),
                ],
            )
            .freed(vec![(2, bound::Side::Upper)]);
            let lp = mixed.lp();
            let rows: [milp_simplex::row::Id; 4] = lp
                .formulation()
                .rows()
                .iter()
                .map(|row| row.id())
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();
            let analysis = lp.analysis();
            let aggregation = aggregation::Aggregation::new(analysis);
            let line = analysis.line(rows[2]).unwrap();
            assert!(line.steering().lower && !line.steering().upper);

            let weighed = |row: usize, numerator: i64| {
                [conflict::Multiplier::new(
                    *rows.get(row).unwrap(),
                    numerator,
                    0,
                )]
            };
            assert_eq!(aggregation.row(&weighed(2, 1), None), None);

            let listed = [
                conflict::Multiplier::new(rows[0], 1, 0),
                conflict::Multiplier::new(rows[1], -1, 0),
                conflict::Multiplier::new(rows[2], -1, 0),
            ];
            let aggregated = aggregation.row(&listed, None).unwrap();
            for x in 0..=3_i128 {
                for y in 0..=3_i128 {
                    for z in 0..=8_i128 {
                        let point = [2 * x, 2 * y, z];
                        let meets =
                            2 * (x + y) >= 8 && 6 * x + 2 * z <= 12 && 2 * y - z <= 2 && z <= 8;
                        let value: i128 = aggregated
                            .terms()
                            .iter()
                            .map(|(id, g): &(column::Id, i128)| g * point.get(id.slot()).unwrap())
                            .sum();
                        assert!(!meets || value >= 2 * aggregated.beta(), "{point:?}");
                    }
                }
            }

            // 3x + 2z ≥ 0 from the second row's lower side, which z's finite lower side gave: z's term,
            // giving way, would read its free upper side.
            let lower = aggregation.row(&weighed(1, 1), None).unwrap();
            assert!(lower.terms().iter().any(|(_, g)| *g > 0));
            assert_eq!(lower.stored(&analysis, 0), None);
            assert_eq!(lower.trailed_margin(analysis.trail()), None);
            assert!(lower.margin(analysis.trail().boxes()).is_some());
        }

        // A stored row is read against the boxes of every node it reaches, where a free side may hold its
        // steering value again: x's upper side free (stated by x ≤ 3), x + y ≥ 4 keeps both integer terms
        // and is not stored, while −y + z ≥ −1, over columns with both sides bounds, is.
        #[test]
        fn a_stored_row_keeps_no_term_over_a_free_side() {
            let mixed = fixture::Mixed::new(
                vec![
                    (0, 3, core_column::Integrality::Integer),
                    (0, 3, core_column::Integrality::Integer),
                    (0, 4, core_column::Integrality::Continuous),
                ],
                vec![
                    (vec![1, 1, 0], row::Range::AtLeast(4)),
                    (vec![0, 1, -1], row::Range::AtMost(1)),
                ],
            )
            .freed(vec![(0, bound::Side::Upper)]);
            let lp = mixed.lp();
            let rows: Vec<milp_simplex::row::Id> =
                lp.formulation().rows().iter().map(|row| row.id()).collect();
            let analysis = lp.analysis();
            let aggregation = aggregation::Aggregation::new(analysis);
            let weighed = |row: usize, numerator: i64| {
                [conflict::Multiplier::new(
                    *rows.get(row).unwrap(),
                    numerator,
                    0,
                )]
            };

            let over_x = aggregation.row(&weighed(0, 1), None).unwrap();
            assert!(over_x.terms().iter().any(|(id, _)| id.slot() == 0));
            assert_eq!(over_x.stored(&analysis, 3), None);

            let bounded = aggregation.row(&weighed(1, -1), None).unwrap();
            assert!(bounded.terms().iter().all(|(id, _)| id.slot() != 0));
            assert!(bounded.stored(&analysis, 3).is_some());
        }
    }

    mod section {
        use milp_simplex::bound;

        use crate::cut;
        use crate::cut::conflict::tests as base;
        use crate::cut::conflict::{self, propagator};
        use crate::cut::pool;
        use crate::lp::{self, domain};
        use crate::model::level;

        fn farkas(lp: &lp::NodeLp) -> pool::Proof {
            base::farkas(lp)
        }

        fn program() -> (
            lp::NodeLp,
            [crate::lp::column::Id; 3],
            [milp_simplex::row::Id; 3],
        ) {
            base::program()
        }

        fn cut_off(lp: &lp::NodeLp, slot: u32) -> pool::Proof {
            pool::Proof::Cutoff {
                rows: lp.formulation().problem().validity(),
                cap: None,
                cutoff: base::at_cutoff(slot),
                level: level::Id::new(slot),
                bound: 0,
            }
        }

        fn wide() -> conflict::Shape {
            conflict::Shape::new(1, 1_000, 1_000)
        }

        // A row of one direction is turned away by one as tight that holds wherever it does, stands
        // beside a tighter row of one level, and replaces a looser one it covers; a level's rows go at
        // the next level's hold and the rows of every level stay.
        #[test]
        fn the_section_keeps_the_tightest_row_per_direction_and_reach() {
            let (lp, columns, _) = program();
            let terms = vec![(columns[0], 1), (columns[1], 2)];
            let learn = |store: &mut pool::CutPool, lower: i64, proof: pool::Proof| {
                store.learn(
                    vec![conflict::Learned::new(
                        conflict::Row::new(terms.clone(), lower),
                        proof,
                    )],
                    &conflict::Caps::default(),
                    wide(),
                    &[],
                )
            };
            let mut store = pool::CutPool::new();

            assert_eq!(learn(&mut store, 3, farkas(&lp)), 1);
            assert_eq!(learn(&mut store, 3, farkas(&lp)), 0);
            assert_eq!(learn(&mut store, 2, farkas(&lp)), 0);
            assert_eq!(learn(&mut store, 3, cut_off(&lp, 0)), 0);
            assert_eq!(learn(&mut store, 4, cut_off(&lp, 0)), 1);
            assert_eq!(store.learned(), 2);
            assert_eq!(learn(&mut store, 4, farkas(&lp)), 1);
            assert_eq!(store.learned(), 1, "the row of every level covers both");
            assert_eq!(learn(&mut store, 5, cut_off(&lp, 0)), 1);
            assert_eq!(store.learned(), 2);

            assert!(store.drop_level(level::Id::new(1)).is_empty());
            assert_eq!(store.learned(), 1);
            assert_eq!(learn(&mut store, 5, cut_off(&lp, 1)), 1);
            assert!(store.drop_level(level::Id::new(1)).is_empty());
            assert_eq!(store.learned(), 2, "a row of the level that begins stays");
        }

        // Past a cap the row longest read without a deduction goes, never one a bound in force names;
        // the caps count the two kinds apart, and a row denser than the rule allows is not taken.
        #[test]
        fn the_caps_evict_the_oldest_unread_row_and_spare_a_live_one() {
            let (lp, columns, _) = program();
            let caps = conflict::Caps {
                infeasible: 2,
                cutoff: 1,
                ..conflict::Caps::default()
            };
            let single = |lower: i64, column: usize, proof: pool::Proof| {
                vec![conflict::Learned::new(
                    conflict::Row::new(vec![(*columns.get(column).unwrap(), 1)], lower),
                    proof,
                )]
            };
            let map = lp.formulation().map();
            let boxes = domain::Domain::new(vec![domain::Interval::new(0, 3); 3]);
            let mut store = pool::CutPool::new();
            assert_eq!(
                store.learn(single(0, 0, farkas(&lp)), &caps, wide(), &[]),
                1
            );
            assert_eq!(
                store.learn(single(1, 1, farkas(&lp)), &caps, wide(), &[]),
                1
            );
            assert_eq!(
                store.learn(single(1, 2, cut_off(&lp, 0)), &caps, wide(), &[]),
                1
            );
            // One sweep: the first row deduces nothing and ages, the others tighten.
            let swept = propagator::Propagator::new(&mut store, map, level::Id::new(0), u64::MAX)
                .run(&boxes);
            let conflict::Swept::Tightened { readings, .. } = swept else {
                panic!("the rows leave points");
            };
            assert_eq!(readings.len(), 2);

            let live = [cut::ConflictRef::new(0)];
            assert_eq!(
                store.learn(single(2, 0, farkas(&lp)), &caps, wide(), &live),
                1
            );
            assert_eq!(
                store.learned(),
                3,
                "the looser row a bound names stays, the next oldest goes"
            );
            assert_eq!(
                store.learn(single(2, 2, cut_off(&lp, 0)), &caps, wide(), &[]),
                1
            );
            assert_eq!(store.learned(), 3);
            let all_live: Vec<_> = (0..8).map(cut::ConflictRef::new).collect();
            assert_eq!(
                store.learn(single(3, 1, farkas(&lp)), &caps, wide(), &all_live),
                0,
                "with every row named none can make room"
            );

            let dense = conflict::Shape::new(4, 16, 4);
            let wide_row = vec![conflict::Learned::new(
                conflict::Row::new(columns.iter().map(|id| (*id, 1)).collect(), 1),
                farkas(&lp),
            )];
            let mut fresh = pool::CutPool::new();
            assert_eq!(
                fresh.learn(
                    wide_row.clone(),
                    &conflict::Caps {
                        rows_dense: 2,
                        ..caps
                    },
                    dense,
                    &[]
                ),
                0
            );
            assert_eq!(
                fresh.learn(
                    wide_row,
                    &conflict::Caps {
                        rows_dense: 3,
                        ..caps
                    },
                    dense,
                    &[]
                ),
                1
            );
        }

        // A row the density rule turns away leaves the section as it was: the looser row of its
        // direction stays, and so do the rows that would have gone to make room under a cap.
        #[test]
        fn a_row_turned_away_takes_nothing_out_of_the_section() {
            let (lp, columns, _) = program();
            let single = |lower: i64, column: usize| {
                vec![conflict::Learned::new(
                    conflict::Row::new(vec![(*columns.get(column).unwrap(), 1)], lower),
                    farkas(&lp),
                )]
            };
            let pair = |lower: i64| {
                vec![conflict::Learned::new(
                    conflict::Row::new(vec![(columns[0], 1), (columns[1], 1)], lower),
                    farkas(&lp),
                )]
            };
            let kept = |store: &pool::CutPool| -> Vec<(usize, i64)> {
                store
                    .conflicts()
                    .iter()
                    .map(|(_, record)| (record.row().support(), record.row().lower()))
                    .collect()
            };
            // Mean row support one, sixteen columns: rows of two nonzeros pass by the columns alone.
            let roomy = conflict::Shape::new(4, 16, 4);
            let narrow = conflict::Shape::new(4, 8, 4);
            let caps = conflict::Caps {
                rows_dense: 1,
                ..conflict::Caps::default()
            };
            let mut store = pool::CutPool::new();
            assert_eq!(store.learn(pair(1), &caps, roomy, &[]), 1);
            assert_eq!(store.learn(single(1, 2), &caps, roomy, &[]), 1);
            let before = kept(&store);

            // Tighter in the same direction, but alone it would be denser than the narrower LP allows.
            assert_eq!(store.learn(pair(2), &caps, narrow, &[]), 0);
            assert_eq!(kept(&store), before, "the looser row is not replaced");

            // Under a cap of one row the newcomer would evict the oldest and then be turned away.
            let one = conflict::Caps {
                infeasible: 1,
                ..caps
            };
            let mut store = pool::CutPool::new();
            assert_eq!(store.learn(single(1, 2), &one, roomy, &[]), 1);
            let before = kept(&store);
            let wide_row = vec![conflict::Learned::new(
                conflict::Row::new(columns.iter().map(|id| (*id, 1)).collect(), 1),
                farkas(&lp),
            )];
            assert_eq!(store.learn(wide_row, &one, roomy, &[]), 0);
            assert_eq!(
                kept(&store),
                before,
                "nothing is evicted for a row not kept"
            );
            // A row the rule admits still takes the oldest row's place.
            assert_eq!(store.learn(single(2, 1), &one, roomy, &[]), 1);
            assert_eq!(kept(&store), vec![(1, 2)]);
        }

        // One reading of a row: an integer column's bound rounds inwards, a continuous one's outwards,
        // a later row reads the boxes an earlier one left, and a row no point meets empties the node.
        #[test]
        fn a_sweep_rounds_integers_inwards_and_continuous_columns_outwards() {
            let (lp, columns, _) = program();
            let map = lp.formulation().map();
            let boxes = domain::Domain::new(vec![
                domain::Interval::new(0, 3),
                domain::Interval::new(0, 3),
                domain::Interval::new(0, 4),
            ]);
            let mut store = pool::CutPool::new();
            let rows = vec![
                // 2x + 2z ≥ 11: x ≥ 3/2 rounds up to 2, z ≥ 5/2 rounds down to 2.
                conflict::Learned::new(
                    conflict::Row::new(vec![(columns[0], 2), (columns[2], 2)], 11),
                    farkas(&lp),
                ),
                // −2y − 3x ≥ −9 reads x ≥ 2 from the row before: y ≤ 3/2 rounds down to 1.
                conflict::Learned::new(
                    conflict::Row::new(vec![(columns[0], -3), (columns[1], -2)], -9),
                    farkas(&lp),
                ),
            ];
            assert_eq!(
                store.learn(rows, &conflict::Caps::default(), wide(), &[]),
                2
            );

            let swept = propagator::Propagator::new(&mut store, map, level::Id::new(0), u64::MAX)
                .run(&boxes);
            let conflict::Swept::Tightened {
                domain,
                readings,
                touched,
            } = swept
            else {
                panic!("the rows leave points");
            };
            assert_eq!(touched, 4);
            assert_eq!(domain.of(columns[0]), Some(domain::Interval::new(2, 3)));
            assert_eq!(domain.of(columns[1]), Some(domain::Interval::new(0, 1)));
            assert_eq!(domain.of(columns[2]), Some(domain::Interval::new(2, 4)));
            assert_eq!(readings.len(), 2);
            assert!(
                readings
                    .iter()
                    .flat_map(|reading| reading.changes())
                    .any(|change| change.column() == columns[1]
                        && change.side() == bound::Side::Upper
                        && change.value() == 1)
            );

            let none = vec![conflict::Learned::new(
                conflict::Row::new(vec![(columns[1], 1)], 2),
                farkas(&lp),
            )];
            assert_eq!(
                store.learn(none, &conflict::Caps::default(), wide(), &[]),
                1
            );
            let emptied = propagator::Propagator::new(&mut store, map, level::Id::new(0), u64::MAX)
                .run(&boxes);
            assert!(matches!(
                emptied,
                conflict::Swept::Empty { at, .. } if at == cut::ConflictRef::new(2)
            ));
            // Under a cap of no nonzeros nothing is read.
            let capped =
                propagator::Propagator::new(&mut store, map, level::Id::new(0), 0).run(&boxes);
            assert!(matches!(
                capped,
                conflict::Swept::Tightened { touched: 0, ref readings, .. } if readings.is_empty()
            ));
        }
    }
}
