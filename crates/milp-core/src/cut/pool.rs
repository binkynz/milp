//! Cross-level cut pool, lazy constraint entry, conflict-row storage, and cut validity proofs.
//!
//! # References
//!
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.
//! - F. Wesselmann, U. H. Suhl (2012). Implementing cutting plane management and selection techniques. Technical report, University of Paderborn. Optimization Online 2012/12/3714.

pub(crate) mod conflict {
    //! Keep the rows learned from proofs in a section of the cut pool of their own, with their own records, refs and caps, because they never enter the LP and nothing that counts or selects cut rows should see them.

    use std::collections::BTreeMap;

    use crate::certificate::derivation;
    use crate::cut;
    use crate::cut::{conflict, pool};
    use crate::lp::column;
    use crate::model::level;
    use crate::space::validity;

    #[derive(Clone, Debug, Default)]
    pub(crate) struct Conflicts {
        records: Vec<Option<Record>>,
        directions: BTreeMap<Vec<(column::Id, i64)>, Vec<cut::ConflictRef>>,
    }

    impl Conflicts {
        pub(crate) fn learn(
            &mut self,
            learned: Vec<conflict::Learned>,
            caps: &conflict::Caps,
            shape: conflict::Shape,
            live: &[cut::ConflictRef],
        ) -> Vec<(cut::ConflictRef, Option<derivation::Derivation>)> {
            learned
                .into_iter()
                .filter_map(|learned| {
                    let (row, proof, stated) = learned.into_parts();
                    self.commit(row, proof, (caps, shape), live)
                        .map(|at| (at, stated))
                })
                .collect()
        }

        pub(crate) fn drop_level(&mut self, level: level::Id) -> usize {
            let gone: Vec<cut::ConflictRef> = self
                .iter()
                .filter(|(_, record)| !record.validity().reach().holds_at(level))
                .map(|(at, _)| at)
                .collect();
            for at in &gone {
                self.remove(*at);
            }

            gone.len()
        }

        pub(crate) fn get(&self, at: cut::ConflictRef) -> Option<&Record> {
            self.records.get(at.slot())?.as_ref()
        }

        pub(crate) fn get_mut(&mut self, at: cut::ConflictRef) -> Option<&mut Record> {
            self.records.get_mut(at.slot())?.as_mut()
        }

        pub(crate) fn iter(&self) -> impl Iterator<Item = (cut::ConflictRef, &Record)> + '_ {
            (0_u32..)
                .zip(&self.records)
                .filter_map(|(slot, record)| Some((cut::ConflictRef::new(slot), record.as_ref()?)))
        }

        fn commit(
            &mut self,
            row: conflict::Row,
            proof: pool::Proof,
            (caps, shape): (&conflict::Caps, conflict::Shape),
            live: &[cut::ConflictRef],
        ) -> Option<cut::ConflictRef> {
            let validity = proof.validity()?;
            let kind = Kind::of(&proof);
            let standing = self
                .directions
                .get(row.terms())
                .cloned()
                .unwrap_or_default();
            let covered = standing.iter().any(|at| {
                self.get(*at).is_some_and(|record| {
                    record.row().lower() >= row.lower()
                        && record.validity().reach().covers(validity.reach())
                })
            });
            if covered {
                return None;
            }
            let gone = self.room(&row, validity, kind, (caps, shape), live)?;
            let slot = u32::try_from(self.records.len()).ok()?;
            for at in gone {
                self.remove(at);
            }

            #[cfg(feature = "testing")]
            crate::cut::record::Record::learned(&row, &proof, validity);
            self.directions
                .entry(row.terms().to_vec())
                .or_default()
                .push(cut::ConflictRef::new(slot));
            self.records.push(Some(Record::new(row, proof, validity)));
            Some(cut::ConflictRef::new(slot))
        }

        fn room(
            &self,
            row: &conflict::Row,
            validity: validity::Validity,
            kind: Kind,
            (caps, shape): (&conflict::Caps, conflict::Shape),
            live: &[cut::ConflictRef],
        ) -> Option<Vec<cut::ConflictRef>> {
            let support = row.support() as u64;
            if support > caps.nonzeros {
                return None;
            }
            let limit = u64::from(match kind {
                Kind::Cutoff => caps.cutoff,
                Kind::Infeasible => caps.infeasible,
            });
            let (mut gone, mut left): (Vec<_>, Vec<_>) = self.iter().partition(|(at, record)| {
                record.row().terms() == row.terms()
                    && record.row().lower() <= row.lower()
                    && validity.reach().covers(record.validity().reach())
                    && !live.contains(at)
            });
            let of_kind = |left: &[(cut::ConflictRef, &Record)]| {
                left.iter()
                    .filter(|(_, record)| Kind::of(record.proof()) == kind)
                    .count() as u64
            };
            let nonzeros = |left: &[(cut::ConflictRef, &Record)]| {
                left.iter()
                    .map(|(_, record)| record.row().support() as u64)
                    .sum::<u64>()
            };
            while of_kind(&left) >= limit || nonzeros(&left).saturating_add(support) > caps.nonzeros
            {
                let under = of_kind(&left) < limit;
                let oldest = left
                    .iter()
                    .enumerate()
                    .filter(|(_, (at, record))| {
                        !live.contains(at) && (under || Kind::of(record.proof()) == kind)
                    })
                    .max_by_key(|(_, (at, record))| (record.age(), std::cmp::Reverse(*at)))
                    .map(|(place, _)| place)?;
                gone.push(left.remove(oldest));
            }
            let kept = (left.len() as u64).saturating_add(1);
            if !shape.admits(caps, kept, nonzeros(&left).saturating_add(support)) {
                return None;
            }

            Some(gone.into_iter().map(|(at, _)| at).collect())
        }

        fn remove(&mut self, at: cut::ConflictRef) {
            let Some(record) = self
                .records
                .get_mut(at.slot())
                .and_then(|record| record.take())
            else {
                return;
            };
            let emptied = self
                .directions
                .get_mut(record.row().terms())
                .is_some_and(|standing| {
                    standing.retain(|listed| *listed != at);
                    standing.is_empty()
                });
            if emptied {
                self.directions.remove(record.row().terms());
            }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Kind {
        Infeasible,
        Cutoff,
    }

    impl Kind {
        pub(crate) fn of(proof: &pool::Proof) -> Kind {
            match proof {
                pool::Proof::Cutoff { .. } => Kind::Cutoff,
                _ => Kind::Infeasible,
            }
        }
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct Record {
        row: conflict::Row,
        proof: pool::Proof,
        validity: validity::Validity,
        age: u32,
    }

    impl Record {
        pub(crate) fn new(
            row: conflict::Row,
            proof: pool::Proof,
            validity: validity::Validity,
        ) -> Record {
            Record {
                row,
                proof,
                validity,
                age: 0,
            }
        }

        pub(crate) fn row(&self) -> &conflict::Row {
            &self.row
        }

        pub(crate) fn proof(&self) -> &pool::Proof {
            &self.proof
        }

        pub(crate) fn validity(&self) -> validity::Validity {
            self.validity
        }

        pub(crate) fn age(&self) -> u32 {
            self.age
        }

        pub(crate) fn read(&mut self, deduced: bool) {
            self.age = match deduced {
                true => 0,
                false => self.age.saturating_add(1),
            };
        }
    }
}
pub(crate) mod counters {
    //! Pool counters, per-round and total row/nonzero limits, and scan flags in one module, because selection and reporting read them together.

    use std::collections::BTreeMap;

    use crate::cut;
    use crate::cut::pool::{self, row};
    use crate::cut::scheduler;
    use crate::cut::settings::{self, purge, selection};
    use crate::lp::{formulation, row as lp_row};
    use crate::model::level;

    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub(crate) struct Counters {
        selected: BTreeMap<cut::Family, u64>,
        appended: u64,
        refused: u64,
        repeat: u64,
        equal: u64,
        weaker: u64,
        overflow: u64,
        parallel: u64,
        replaced: u64,
        beaten: u64,
        round: u64,
        nonzeros: u64,
        rows: u64,
        total: u64,
        sticky: u64,
        parked: u64,
        left: u64,
        retired: u64,
        offered: u64,
        reactivated: u64,
        turned: u64,
        unpersisted: u64,
    }

    impl Counters {
        pub(crate) fn seen(&mut self, seen: row::Seen) {
            match seen {
                row::Seen::Fresh => {}
                row::Seen::Repeat => self.repeat += 1,
                row::Seen::Equal => self.equal += 1,
                row::Seen::Weaker => self.weaker += 1,
                row::Seen::Overflow => self.overflow += 1,
            }
        }

        pub(crate) fn parallel(&mut self, count: u64) {
            self.parallel += count;
        }

        pub(crate) fn turned(&mut self, count: u64) {
            self.turned += count;
        }

        pub(crate) fn unpersisted(&mut self, count: u64) {
            self.unpersisted += count;
        }

        pub(crate) fn binds(&mut self, binds: Binds) {
            self.round += u64::from(binds.round());
            self.nonzeros += u64::from(binds.nonzeros());
            self.rows += u64::from(binds.rows());
            self.total += u64::from(binds.total());
        }

        pub(crate) fn selected(&mut self, family: cut::Family) {
            *self.selected.entry(family).or_default() += 1;
        }

        pub(crate) fn appended(&mut self) {
            self.appended += 1;
        }

        pub(crate) fn refused(&mut self) {
            self.refused += 1;
        }

        pub(crate) fn replaced(&mut self) {
            self.replaced += 1;
        }

        pub(crate) fn beaten(&mut self) {
            self.beaten += 1;
        }

        pub(crate) fn sticky(&mut self) {
            self.sticky += 1;
        }

        pub(crate) fn parked(&mut self) {
            self.parked += 1;
        }

        pub(crate) fn left(&mut self) {
            self.left += 1;
        }

        pub(crate) fn retired(&mut self) {
            self.retired += 1;
        }

        pub(crate) fn offered(&mut self) {
            self.offered += 1;
        }

        pub(crate) fn reactivated(&mut self) {
            self.reactivated += 1;
        }

        pub(crate) fn add(&mut self, other: &Counters) {
            for (family, count) in &other.selected {
                *self.selected.entry(*family).or_default() += count;
            }
            self.appended += other.appended;
            self.refused += other.refused;
            self.repeat += other.repeat;
            self.equal += other.equal;
            self.weaker += other.weaker;
            self.overflow += other.overflow;
            self.parallel += other.parallel;
            self.replaced += other.replaced;
            self.beaten += other.beaten;
            self.round += other.round;
            self.nonzeros += other.nonzeros;
            self.rows += other.rows;
            self.total += other.total;
            self.sticky += other.sticky;
            self.parked += other.parked;
            self.left += other.left;
            self.retired += other.retired;
            self.offered += other.offered;
            self.reactivated += other.reactivated;
            self.turned += other.turned;
            self.unpersisted += other.unpersisted;
        }

        pub(crate) fn show(
            &self,
            level: level::Id,
            volume: pool::Volume,
            (problem, entries): (usize, u64),
            settings: &settings::Settings,
        ) {
            let selected: Vec<(&str, u64)> = self
                .selected
                .iter()
                .map(|(family, count)| (family.name(), *count))
                .collect();
            tracing::debug!(
                level = level.get(),
                selected = ?selected,
                appended = self.appended,
                refused = self.refused,
                repeat = self.repeat,
                equal = self.equal,
                weaker = self.weaker,
                overflow = self.overflow,
                parallel = self.parallel,
                replaced = self.replaced,
                beaten = self.beaten,
                capped_round = self.round,
                capped_nonzeros = self.nonzeros,
                capped_rows = self.rows,
                capped_total = self.total,
                rows = volume.rows,
                nonzeros = volume.nonzeros,
                problem_rows = problem,
                problem_nonzeros = entries,
                "cut_pool"
            );
            if settings.purge != purge::Purge::default() {
                tracing::debug!(
                    level = level.get(),
                    sticky = self.sticky,
                    parked = self.parked,
                    left = self.left,
                    retired = self.retired,
                    offered = self.offered,
                    reactivated = self.reactivated,
                    "cut_pool_purge"
                );
            }
            if settings.selection != selection::Selection::default() {
                tracing::debug!(
                    level = level.get(),
                    turned = self.turned,
                    unpersisted = self.unpersisted,
                    "cut_pool_selection"
                );
            }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct Limit {
        engine: usize,
        problem: usize,
        rows: usize,
        nonzeros: u64,
    }

    impl Limit {
        const ROUND_NONZEROS: (u64, u64) = (1, 1);
        const TOTAL_ROWS: (usize, usize) = (1, 4);
        const TOTAL_FLOOR: usize = 64;
        const TOTAL_NONZEROS: (u64, u64) = (2, 1);

        pub(crate) fn new(formulation: &formulation::Formulation) -> Limit {
            let rows = formulation.rows().len();
            let problem = formulation
                .rows()
                .iter()
                .filter(|row| row.origin() != lp_row::Origin::Cut);
            let (problem_rows, nonzeros) =
                problem.fold((0_usize, 0_u64), |(rows, nonzeros), row| {
                    (
                        rows.saturating_add(1),
                        nonzeros.saturating_add(row.terms().len() as u64),
                    )
                });

            let engine_nonzeros: u64 = formulation
                .rows()
                .iter()
                .map(|row| row.terms().len() as u64)
                .fold(0, u64::saturating_add);

            Limit {
                engine: Limit::count(rows, engine_nonzeros),
                problem: Limit::count(problem_rows, nonzeros),
                rows: problem_rows,
                nonzeros,
            }
        }

        pub(crate) fn with_density(&self, density: scheduler::DensityControl) -> Limit {
            let scale_ratio = density.round_cap_scale();
            let scale = |count: usize| -> usize {
                let scaled = u128::from(count as u64)
                    .saturating_mul(u128::from(scale_ratio.numerator()))
                    / u128::from(scale_ratio.denominator().get());

                usize::try_from(scaled).unwrap_or(usize::MAX).max(8)
            };

            Limit {
                engine: scale(self.engine),
                problem: scale(self.problem),
                ..*self
            }
        }

        pub(crate) fn own(self, count: usize) -> Limit {
            Limit {
                engine: count,
                problem: count,
                ..self
            }
        }

        pub(crate) fn per_round(&self, caps: settings::Caps) -> usize {
            match caps {
                settings::Caps::Engine | settings::Caps::EngineNonzeros => self.engine,
                settings::Caps::Problem => self.problem,
            }
        }

        pub(crate) fn scan(&self) -> usize {
            self.engine.max(self.problem).saturating_add(1)
        }

        pub(crate) fn problem_rows(&self) -> usize {
            self.rows
        }

        pub(crate) fn problem_nonzeros(&self) -> u64 {
            self.nonzeros
        }

        pub(crate) fn take(
            &self,
            caps: settings::Caps,
            sizes: &[u64],
            held: pool::Volume,
        ) -> (usize, Binds) {
            let today = sizes.len().min(self.engine);
            let round = sizes.len().min(self.problem);
            let total_rows = Limit::share(self.rows, Limit::TOTAL_ROWS).max(Limit::TOTAL_FLOOR);
            let room = total_rows.saturating_sub(held.rows);
            let per_round = Limit::portion(self.nonzeros, Limit::ROUND_NONZEROS);
            let total =
                Limit::portion(self.nonzeros, Limit::TOTAL_NONZEROS).saturating_sub(held.nonzeros);
            let fits = |cap: u64| {
                sizes
                    .iter()
                    .scan(0_u64, |sum, size| {
                        *sum = sum.saturating_add(*size);
                        Some(*sum)
                    })
                    .take_while(|sum| *sum <= cap)
                    .count()
            };
            let (within, overall) = (fits(per_round), fits(total));
            let binds = Binds::new(round < today, within < today, room < today, overall < today);

            let taken = match caps {
                settings::Caps::Engine => today,
                settings::Caps::EngineNonzeros => today.min(within),
                settings::Caps::Problem => round.min(room).min(within).min(overall),
            };
            (taken, binds)
        }

        fn count(rows: usize, nonzeros: u64) -> usize {
            let avg_len = nonzeros.checked_div(rows.max(1) as u64).unwrap_or(1).max(1);
            let divisor = usize::try_from(avg_len.clamp(4, 16)).unwrap_or(8);

            (rows / 8).saturating_add(rows / divisor).saturating_add(20)
        }

        fn share(of: usize, (numerator, denominator): (usize, usize)) -> usize {
            of.saturating_mul(numerator) / denominator
        }

        fn portion(of: u64, (numerator, denominator): (u64, u64)) -> u64 {
            of.saturating_mul(numerator) / denominator
        }
    }

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(crate) struct Binds {
        round: bool,
        nonzeros: bool,
        rows: bool,
        total: bool,
    }

    impl Binds {
        pub(crate) fn new(round: bool, nonzeros: bool, rows: bool, total: bool) -> Binds {
            Binds {
                round,
                nonzeros,
                rows,
                total,
            }
        }

        pub(crate) fn round(&self) -> bool {
            self.round
        }

        pub(crate) fn nonzeros(&self) -> bool {
            self.nonzeros
        }

        pub(crate) fn rows(&self) -> bool {
            self.rows
        }

        pub(crate) fn total(&self) -> bool {
            self.total
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Found {
        New,
        Same,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Scan {
        Violated,
        Satisfied,
    }
}
pub(crate) mod lazy {
    //! Enter a lazy family's rows into the pool as rows the engine never lets go, because a family states a row once for the set it cuts and termination rests on that row staying for the rest of the solve.

    use milp_simplex::row as engine_row;

    use crate::cut::pool::{self, row as pool_row};
    use crate::lp;
    use crate::model::row;
    use crate::space::{lazy, validity};
    use crate::{cut, invariant};

    pub(crate) struct Lazy<'a> {
        pool: &'a mut pool::CutPool,
    }

    impl<'a> Lazy<'a> {
        pub(crate) fn new(pool: &'a mut pool::CutPool) -> Lazy<'a> {
            Lazy { pool }
        }

        pub(crate) fn enter(
            mut self,
            lp: &mut lp::NodeLp,
            family: lazy::Id,
            rows: &[row::Row],
        ) -> Result<pool::Entered, invariant::Error> {
            let at = || invariant::Error::new(&"cut::pool::lazy");
            let validity = lp.formulation().problem().validity();
            let mut sides: Vec<(Vec<(crate::lp::column::Id, i64)>, i64)> = Vec::new();
            for row in rows {
                let terms = row
                    .terms()
                    .iter()
                    .map(|(id, value)| Some((lp.formulation().map().column(*id)?, *value)))
                    .collect::<Option<Vec<_>>>()
                    .ok_or_else(at)?;
                let negated = || {
                    terms
                        .iter()
                        .map(|(id, value)| Some((*id, value.checked_neg()?)))
                        .collect::<Option<Vec<_>>>()
                };
                let (lower, upper) = match row.range() {
                    engine_row::Range::AtMost(upper) => (None, Some(upper)),
                    engine_row::Range::AtLeast(lower) => (Some(lower), None),
                    engine_row::Range::Between(between) => {
                        (Some(between.lower()), Some(between.upper()))
                    }
                    engine_row::Range::Equal(value) => (Some(value), Some(value)),
                };
                if let Some(upper) = upper {
                    sides.push((terms.clone(), upper));
                }
                if let Some(lower) = lower {
                    sides.push((
                        negated().ok_or_else(at)?,
                        lower.checked_neg().ok_or_else(at)?,
                    ));
                }
            }

            let mut entered = 0;
            let mut unreachable = false;
            for (terms, upper) in sides {
                let key = pool::ExactKey::new(terms.clone(), upper);
                let keyed = self.pool.exact.get(&key).copied();
                let life = keyed.and_then(|at| self.pool.life(at));
                if life.is_some_and(pool_row::Life::active) {
                    continue;
                }
                let refused = keyed.filter(|at| {
                    life == Some(pool_row::Life::Refused)
                        && self
                            .pool
                            .row(*at)
                            .is_some_and(|row| matches!(row.proof(), pool::Proof::Lazy { .. }))
                });
                let at = match refused {
                    Some(at) => at,
                    None => self.record(family, (&terms, upper), validity)?,
                };
                let answer = lp.append(&terms, upper, validity, Some(cut::RowRef::Pool(at)))?;
                unreachable |= answer == lp::Appended::Refused && lp.unreachable(&terms, upper);
                entered += self.settle(at, answer);
            }

            Ok(pool::Entered::new(entered, unreachable))
        }

        fn record(
            &mut self,
            family: lazy::Id,
            (terms, upper): (&[(crate::lp::column::Id, i64)], i64),
            validity: validity::Validity,
        ) -> Result<cut::PoolRef, invariant::Error> {
            let at = self.pool.next();
            let proof = pool::Proof::Lazy {
                family,
                rows: validity,
            };
            let Some(row) = pool_row::PoolRow::lazy(
                pool_row::Primitive::over(terms, upper),
                proof,
                self.pool.stamp,
            ) else {
                return Err(invariant::Error::new(&"cut::pool::lazy"));
            };
            self.pool
                .exact
                .insert(pool::ExactKey::new(terms.to_vec(), upper), at);
            self.pool.rows.push(row);
            Ok(at)
        }

        fn settle(&mut self, at: cut::PoolRef, answer: lp::Appended) -> usize {
            match answer {
                lp::Appended::Refused => {
                    self.pool.counters.refused();
                    self.pool.turn(at, pool_row::Life::Refused);
                    0
                }
                lp::Appended::Applied(_) => {
                    self.pool.counters.appended();
                    self.pool.enter(at, pool_row::Freeable::No);
                    1
                }
            }
        }
    }
}
pub(crate) mod purging {
    //! Pool purging, re-offering, and level-hold scope dropping in one module, because all three manage a pooled row's active life in the LP.

    use std::cmp::Ordering;
    use std::collections::BTreeSet;

    use milp_simplex::basis;

    use crate::cut;
    use crate::cut::pool::{self, counters, row};
    use crate::cut::settings::purge;
    use crate::lp::{self, vertex};
    use crate::model::level;
    use crate::space::validity;

    pub(crate) struct Purging<'a> {
        pool: &'a mut pool::CutPool,
    }

    impl<'a> Purging<'a> {
        pub(crate) fn new(pool: &'a mut pool::CutPool) -> Purging<'a> {
            Purging { pool }
        }

        pub(crate) fn aged(
            self,
            lp: &lp::NodeLp,
            settings: purge::Purge,
            fresh: &[cut::PoolRef],
            found: counters::Found,
        ) -> Vec<cut::PoolRef> {
            if !settings.reads() {
                return Vec::new();
            }
            let Some(iterate) = lp.engine().iterate() else {
                return Vec::new();
            };
            let read: Vec<(cut::PoolRef, bool)> = lp
                .records()
                .filter(|(at, _)| !lp.is_deactivated(*at))
                .filter_map(|(at, row)| {
                    let id = lp.current(row).ok()?;
                    Some((
                        at.pool()?,
                        iterate.row_status(id) == Some(basis::Status::Basic),
                    ))
                })
                .collect();

            let mut held = Vec::new();
            for (at, basic) in read {
                let Some(record) = self.pool.rows.get_mut(at.slot()) else {
                    continue;
                };
                let life = record.life();
                if !life.active() {
                    continue;
                }
                let lp_age = match basic {
                    true => record.lp_age().older(),
                    false => purge::Age::default(),
                };
                record.aged(lp_age, record.pool_age());
                if life == row::Life::Sticky {
                    continue;
                }
                let purged =
                    (basic && settings.cleanup == purge::Cleanup::New && fresh.contains(&at))
                        || (basic && settings.lp_age.is_some_and(|limit| lp_age >= limit))
                        || (basic
                            && found == counters::Found::New
                            && settings.incumbent == purge::Incumbent::Basic)
                        || (life == row::Life::Dominated
                            && settings.dominated == purge::Dominated::Deactivated);
                if purged {
                    held.push(at);
                }
            }

            held
        }

        pub(crate) fn basic(self, lp: &lp::NodeLp) -> Vec<cut::PoolRef> {
            let Some(iterate) = lp.engine().iterate() else {
                return Vec::new();
            };

            lp.records()
                .filter(|(at, _)| !lp.is_deactivated(*at))
                .filter_map(|(at, row)| Some((at.pool()?, row)))
                .filter(|(at, _)| {
                    self.pool
                        .life(*at)
                        .is_some_and(|life| life.active() && life != row::Life::Sticky)
                })
                .filter_map(|(at, row)| {
                    let id = lp.current(row).ok()?;
                    (iterate.row_status(id) == Some(basis::Status::Basic)).then_some(at)
                })
                .collect()
        }

        pub(crate) fn purgeable(self, lp: &lp::NodeLp, list: &[cut::PoolRef]) -> Vec<cut::PoolRef> {
            let mut list: Vec<cut::PoolRef> = list
                .iter()
                .copied()
                .filter(|at| {
                    let row = cut::RowRef::Pool(*at);
                    !lp.is_deactivated(row) && lp.row(row).is_some()
                })
                .filter(|at| {
                    self.pool
                        .life(*at)
                        .is_some_and(|life| life.active() && life != row::Life::Sticky)
                })
                .collect();
            list.sort();
            list.dedup();

            list
        }

        pub(crate) fn deactivated(self, refs: &[cut::PoolRef], start: purge::Age) {
            for at in refs {
                let Some(record) = self.pool.rows.get_mut(at.slot()) else {
                    continue;
                };
                if !record.life().active() {
                    continue;
                }
                let nonzeros = record.row().nonzeros() as u64;
                record.turn(row::Life::Parked);
                record.aged(purge::Age::default(), start);
                self.pool.engine = self.pool.engine.sub_row(nonzeros);
                self.pool.counters.parked();
            }
        }

        pub(crate) fn left(self, refs: &[cut::RowRef], settings: purge::Purge) {
            for at in refs.iter().filter_map(|at| at.pool()) {
                if self.pool.life(at) != Some(row::Life::Parked) {
                    continue;
                }
                let next = match settings.reoffer {
                    purge::Reoffer::On => row::Life::Pooled,
                    purge::Reoffer::Off => row::Life::Retired,
                };
                self.pool.turn(at, next);
                self.pool.counters.left();
            }
        }

        pub(crate) fn offered(self, point: &vertex::Vertex, settings: purge::Purge) -> Offered {
            if settings.reoffer != purge::Reoffer::On {
                return Offered::default();
            }
            let level = self.pool.stamp.level();
            let mut rows: Vec<(cut::PoolRef, cut::Cut)> = Vec::new();
            let mut scanned: Vec<(cut::PoolRef, counters::Scan)> = Vec::new();
            for (slot, record) in (0_u32..).zip(self.pool.rows.iter()) {
                if !record.life().out() {
                    continue;
                }
                let reaches = match record.validity().reach() {
                    validity::Reach::AllLevels => true,
                    validity::Reach::Level(at) => at == level,
                    validity::Reach::After(held) => level > held,
                };
                if !reaches {
                    continue;
                }
                let at = cut::PoolRef::new(slot);
                let eff = record.row().efficacy(point);
                if eff >= pool::CutPool::EFFICACY {
                    if let Some(cut) = record.cut() {
                        rows.push((at, cut));
                        scanned.push((at, counters::Scan::Violated));
                    }
                } else {
                    scanned.push((at, counters::Scan::Satisfied));
                }
            }

            Offered::new(rows, scanned)
        }

        pub(crate) fn again(
            self,
            again: &[cut::PoolRef],
            scanned: &[(cut::PoolRef, counters::Scan)],
            settings: purge::Purge,
        ) -> Vec<(cut::PoolRef, cut::Cut)> {
            for (at, scan) in scanned {
                let taken = again.contains(at);
                let Some(record) = self.pool.rows.get_mut(at.slot()) else {
                    continue;
                };
                let ages = match (taken, scan, settings.age_on) {
                    (true, _, _) => false,
                    (false, counters::Scan::Satisfied, _) => true,
                    (false, counters::Scan::Violated, purge::AgeOn::NotSelected) => true,
                    (false, counters::Scan::Violated, purge::AgeOn::NotViolated) => false,
                };
                let pool_age = match ages {
                    true => record.pool_age().older(),
                    false => purge::Age::default(),
                };
                record.aged(record.lp_age(), pool_age);
                if settings.pool_age.is_some_and(|limit| pool_age > limit) {
                    record.turn(row::Life::Retired);
                    self.pool.counters.retired();
                }
            }

            again
                .iter()
                .filter_map(|at| {
                    let record = self.pool.rows.get(at.slot())?;
                    if !record.life().out() {
                        return None;
                    }
                    let cut = record.cut()?;
                    if record.life() == row::Life::Pooled {
                        let nonzeros = record.row().nonzeros() as u64;
                        self.pool.selected = self.pool.selected.add_row(nonzeros);
                    }
                    self.pool.counters.offered();
                    Some((*at, cut))
                })
                .collect()
        }
    }

    pub(crate) struct Levels<'a> {
        pool: &'a mut pool::CutPool,
    }

    impl<'a> Levels<'a> {
        pub(crate) fn new(pool: &'a mut pool::CutPool) -> Levels<'a> {
            Levels { pool }
        }

        pub(crate) fn drop(self, level: level::Id) -> Vec<cut::PoolRef> {
            let mut dropped = Vec::new();
            for (slot, record) in (0_u32..).zip(self.pool.rows.iter_mut()) {
                if record.life() == row::Life::Dropped || record.validity().reach().holds_at(level)
                {
                    continue;
                }
                if record.life().active() {
                    let nonzeros = record.row().nonzeros() as u64;
                    self.pool.engine = self.pool.engine.sub_row(nonzeros);
                }
                record.turn(row::Life::Dropped);
                dropped.push(cut::PoolRef::new(slot));
            }
            #[cfg(any(test, feature = "testing"))]
            crate::cut::settings::Cutoff::dropped(dropped.len());
            if dropped.is_empty() {
                return dropped;
            }

            let gone: BTreeSet<cut::PoolRef> = dropped.iter().copied().collect();
            self.pool.exact.retain(|_, at| !gone.contains(at));
            let mut emptied = Vec::new();
            for (key, standing) in &mut self.pool.tightest {
                let before = standing.len();
                standing.retain(|at| !gone.contains(at));
                if standing.len() != before && standing.is_empty() {
                    emptied.push(key.clone());
                }
            }
            for key in emptied {
                let tightest = (0_u32..)
                    .zip(&self.pool.rows)
                    .filter(|(_, record)| {
                        record.life().active()
                            && record.validity().reach().holds_at(level)
                            && record.row().nonzeros() == key.nonzeros
                            && record.row().direction() == key.direction.as_slice()
                    })
                    .fold(
                        None,
                        |best: Option<(u32, &row::PoolRow)>, (slot, record)| match best {
                            Some((_, held))
                                if record.row().against(held.row()) != Some(Ordering::Less) =>
                            {
                                best
                            }
                            _ => Some((slot, record)),
                        },
                    )
                    .map(|(slot, _)| cut::PoolRef::new(slot));
                let Some(at) = tightest else {
                    self.pool.tightest.remove(&key);
                    continue;
                };
                if self.pool.life(at) == Some(row::Life::Dominated) {
                    self.pool.turn(at, row::Life::InLp);
                }
                self.pool.tightest.insert(key, vec![at]);
            }

            dropped
        }

        pub(crate) fn reset(self, start: purge::Age) {
            for record in &mut self.pool.rows {
                record.aged(purge::Age::default(), start);
            }
        }
    }

    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub(crate) struct Offered {
        rows: Vec<(cut::PoolRef, cut::Cut)>,
        scanned: Vec<(cut::PoolRef, counters::Scan)>,
    }

    impl Offered {
        pub(crate) fn new(
            rows: Vec<(cut::PoolRef, cut::Cut)>,
            scanned: Vec<(cut::PoolRef, counters::Scan)>,
        ) -> Offered {
            Offered { rows, scanned }
        }

        pub(crate) fn into_parts(
            self,
        ) -> (
            Vec<(cut::PoolRef, cut::Cut)>,
            Vec<(cut::PoolRef, counters::Scan)>,
        ) {
            (self.rows, self.scanned)
        }
    }
}
pub(crate) mod row {
    //! Stored pool row state, primitive integer direction, lifecycle transitions, and active-direction keying in one module, because every pool settlement updates them together.

    use std::cmp::Ordering;

    use crate::cut;
    use crate::cut::pool;
    use crate::cut::settings::purge;
    use crate::lp::{self, column, vertex};
    use crate::model::level;
    use crate::space::validity;

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct PoolRow {
        row: Primitive,
        family: Option<cut::Family>,
        kind: cut::CutKind,
        proof: pool::Proof,
        validity: validity::Validity,
        stamp: Stamp,
        round: u64,
        life: Life,
        lp_age: purge::Age,
        pool_age: purge::Age,
    }

    impl PoolRow {
        pub(crate) fn new(
            row: Primitive,
            family: Option<cut::Family>,
            proof: pool::Proof,
            stamp: Stamp,
            round: u64,
        ) -> Option<PoolRow> {
            Some(PoolRow {
                row,
                family,
                kind: proof.kind(),
                validity: proof.validity()?,
                proof,
                stamp,
                round,
                life: Life::Selected,
                lp_age: purge::Age::default(),
                pool_age: purge::Age::default(),
            })
        }

        pub(crate) fn lazy(row: Primitive, proof: pool::Proof, stamp: Stamp) -> Option<PoolRow> {
            PoolRow::new(row, None, proof, stamp, 0)
        }

        pub(crate) fn cut(&self) -> Option<cut::Cut> {
            let family = self.family?;
            let divisor = self.row.divisor();
            let terms = self
                .row
                .direction()
                .iter()
                .map(|(id, value)| Some((*id, value.checked_mul(divisor)?)))
                .collect::<Option<Vec<_>>>()?;

            Some(cut::Cut::new(
                terms,
                self.row.upper(),
                family,
                self.proof.clone(),
            ))
        }

        pub(crate) fn row(&self) -> &Primitive {
            &self.row
        }

        pub(crate) fn validity(&self) -> validity::Validity {
            self.validity
        }

        #[cfg(test)]
        pub(crate) fn kind(&self) -> cut::CutKind {
            self.kind
        }

        pub(crate) fn proof(&self) -> &pool::Proof {
            &self.proof
        }

        pub(crate) fn stamp(&self) -> Stamp {
            self.stamp
        }

        pub(crate) fn life(&self) -> Life {
            self.life
        }

        pub(crate) fn turn(&mut self, life: Life) {
            self.life = life;
        }

        pub(crate) fn lp_age(&self) -> purge::Age {
            self.lp_age
        }

        pub(crate) fn pool_age(&self) -> purge::Age {
            self.pool_age
        }

        pub(crate) fn aged(&mut self, lp_age: purge::Age, pool_age: purge::Age) {
            self.lp_age = lp_age;
            self.pool_age = pool_age;
        }
    }

    impl pool::CutPool {
        pub(crate) fn settle(
            &mut self,
            at: cut::PoolRef,
            appended: lp::Appended,
            freeable: Freeable,
        ) {
            let Some(row) = self.rows.get(at.slot()) else {
                return;
            };
            let nonzeros = row.row().nonzeros() as u64;
            self.selected = self.selected.sub_row(nonzeros);
            if appended == lp::Appended::Refused {
                self.counters.refused();
                self.turn(at, Life::Refused);
                return;
            }

            self.counters.appended();
            self.enter(at, freeable);
        }

        pub(crate) fn enter(&mut self, at: cut::PoolRef, freeable: Freeable) {
            let Some(row) = self.rows.get(at.slot()) else {
                return;
            };
            let nonzeros = row.row().nonzeros() as u64;
            self.engine = self.engine.add_row(nonzeros);
            let key = pool::DirectionKey::of(row.row());
            let reach = row.validity().reach();
            let standing: Vec<(cut::PoolRef, validity::Reach, Option<Ordering>)> = self
                .tightest
                .get(&key)
                .map_or(&[][..], Vec::as_slice)
                .iter()
                .filter(|old| **old != at)
                .filter_map(|old| {
                    let held = self.rows.get(old.slot())?;
                    held.life()
                        .keyed()
                        .then(|| (*old, held.validity().reach(), row.row().against(held.row())))
                })
                .collect();
            let entered = match freeable {
                Freeable::Yes => Life::InLp,
                Freeable::No => {
                    self.counters.sticky();
                    Life::Sticky
                }
            };
            let beaten = standing
                .iter()
                .any(|(_, held, against)| held.covers(reach) && *against != Some(Ordering::Less));
            if beaten {
                self.counters.beaten();
                let beaten = match entered {
                    Life::Sticky => Life::Sticky,
                    _ => Life::Dominated,
                };
                self.turn(at, beaten);
                return;
            }

            let (dominated, kept): (Vec<_>, Vec<_>) =
                standing.into_iter().partition(|(_, held, against)| {
                    reach.covers(*held) && *against == Some(Ordering::Less)
                });
            if !dominated.is_empty() {
                self.counters.replaced();
            }
            for (old, _, _) in dominated {
                if self.life(old) != Some(Life::Sticky) {
                    self.turn(old, Life::Dominated);
                }
            }
            let kept: Vec<cut::PoolRef> = kept
                .into_iter()
                .map(|(old, _, _)| old)
                .chain([at])
                .collect();
            self.tightest.insert(key, kept);
            self.turn(at, entered);
        }

        pub(crate) fn reactivated(&mut self, at: cut::PoolRef) {
            if self.life(at) != Some(Life::Parked) {
                return;
            }
            self.counters.reactivated();
            self.enter(at, Freeable::Yes);
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Life {
        Selected,
        InLp,
        Dominated,
        Sticky,
        Refused,
        Parked,
        Pooled,
        Retired,
        Dropped,
    }

    impl Life {
        pub(crate) fn active(self) -> bool {
            matches!(self, Life::InLp | Life::Dominated | Life::Sticky)
        }

        pub(crate) fn keyed(self) -> bool {
            matches!(self, Life::InLp | Life::Sticky)
        }

        pub(crate) fn out(self) -> bool {
            matches!(self, Life::Parked | Life::Pooled)
        }
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct Primitive {
        direction: Vec<(column::Id, i64)>,
        upper: i64,
        divisor: i64,
    }

    impl Primitive {
        pub(crate) fn of(cut: &cut::Cut) -> Primitive {
            Primitive::over(cut.terms(), cut.upper())
        }

        pub(crate) fn over(terms: &[(column::Id, i64)], upper: i64) -> Primitive {
            let divisor = terms.iter().fold(0, |divisor, (_, value)| {
                Primitive::gcd(divisor, value.unsigned_abs())
            });
            let divisor = i64::try_from(divisor)
                .ok()
                .filter(|divisor| *divisor > 0)
                .unwrap_or(1);

            Primitive {
                direction: terms
                    .iter()
                    .map(|(id, value)| (*id, value / divisor))
                    .collect(),
                upper,
                divisor,
            }
        }

        pub(crate) fn direction(&self) -> &[(column::Id, i64)] {
            &self.direction
        }

        pub(crate) fn upper(&self) -> i64 {
            self.upper
        }

        pub(crate) fn divisor(&self) -> i64 {
            self.divisor
        }

        pub(crate) fn nonzeros(&self) -> usize {
            self.direction.len()
        }

        pub(crate) fn against(&self, other: &Primitive) -> Option<Ordering> {
            let own = i128::from(self.upper).checked_mul(i128::from(other.divisor))?;
            let theirs = i128::from(other.upper).checked_mul(i128::from(self.divisor))?;

            Some(own.cmp(&theirs))
        }

        pub(crate) fn efficacy(&self, point: &vertex::Vertex) -> f64 {
            let dot: f64 = self
                .direction
                .iter()
                .map(|(id, value)| *value as f64 * point.value(*id))
                .sum();
            let norm = self
                .direction
                .iter()
                .map(|(_, value)| (*value as f64).powi(2))
                .sum::<f64>()
                .sqrt()
                .max(f64::MIN_POSITIVE);
            let div = self.divisor as f64;

            (div * dot - self.upper as f64) / (div * norm)
        }

        pub(crate) fn parallelism(&self, other: &cut::Cut) -> f64 {
            let mut theirs = other.terms().iter().peekable();
            let dot: f64 = self
                .direction
                .iter()
                .map(|(id, value)| {
                    while theirs.next_if(|(other, _)| other < id).is_some() {}
                    match theirs.next_if(|(other, _)| other == id) {
                        Some((_, other)) => *value as f64 * *other as f64,
                        None => 0.0,
                    }
                })
                .sum();
            let self_norm = self
                .direction
                .iter()
                .map(|(_, value)| (*value as f64).powi(2))
                .sum::<f64>()
                .sqrt()
                .max(f64::MIN_POSITIVE);
            let other_norm = other
                .terms()
                .iter()
                .map(|(_, value)| (*value as f64).powi(2))
                .sum::<f64>()
                .sqrt()
                .max(f64::MIN_POSITIVE);

            dot.abs() / (self_norm * other_norm)
        }

        pub(crate) fn same_direction_cut(&self, other: &cut::Cut) -> bool {
            let other_terms = other.terms();
            if self.direction.len() != other_terms.len() {
                return false;
            }
            let Some((first_col, first_self)) = self.direction.first() else {
                return other_terms.is_empty();
            };
            let Some((other_col, first_other)) = other_terms.first() else {
                return false;
            };
            if first_col != other_col || first_self.signum() != first_other.signum() {
                return false;
            }

            self.direction
                .iter()
                .zip(other_terms)
                .all(|((c1, v1), (c2, v2))| {
                    c1 == c2
                        && i128::from(*v1) * i128::from(*first_other)
                            == i128::from(*v2) * i128::from(*first_self)
                })
        }

        fn gcd(left: u64, right: u64) -> u64 {
            milp_exact::integer::gcd_u64(left, right)
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct Stamp {
        level: level::Id,
        sequence: u32,
    }

    impl Stamp {
        pub(crate) fn first() -> Stamp {
            Stamp {
                level: level::Id::new(0),
                sequence: 0,
            }
        }

        pub(crate) fn next(self, level: level::Id) -> Stamp {
            Stamp {
                level,
                sequence: self.sequence.saturating_add(1),
            }
        }

        pub(crate) fn level(self) -> level::Id {
            self.level
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Freeable {
        Yes,
        No,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Seen {
        Fresh,
        Repeat,
        Equal,
        Weaker,
        Overflow,
    }
}
pub(crate) mod selection {
    //! Cut selection by efficacy, integral support, parallelism, and persistence.
    //!
    //! # References
    //!
    //! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.
    //! - F. Wesselmann, U. H. Suhl (2012). Implementing cutting plane management and selection techniques. Technical report, University of Paderborn. Optimization Online 2012/12/3714.
    //! - Giuseppe Andreello, Alberto Caprara, Matteo Fischetti (2007). Embedding {0,½}-cuts in a branch-and-cut framework: a computational study. INFORMS Journal on Computing 19(2):229-238.

    use std::cmp::Ordering;
    use std::collections::BTreeSet;

    use crate::cut;
    use crate::cut::pool::{self, counters, purging, row};
    use crate::cut::scheduler;
    use crate::cut::settings::{self, selection};
    use crate::lp::{boxes, column, vertex};
    use crate::model::column as core_column;
    use crate::space::validity;

    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub(crate) struct Selection {
        cuts: Vec<cut::Cut>,
        again: Vec<cut::PoolRef>,
        scanned: Vec<(cut::PoolRef, counters::Scan)>,
        counters: counters::Counters,
    }

    impl Selection {
        pub(crate) fn new(
            cuts: Vec<cut::Cut>,
            again: Vec<cut::PoolRef>,
            scanned: Vec<(cut::PoolRef, counters::Scan)>,
            counters: counters::Counters,
        ) -> Selection {
            Selection {
                cuts,
                again,
                scanned,
                counters,
            }
        }

        pub(crate) fn cuts(&self) -> &[cut::Cut] {
            &self.cuts
        }

        pub(crate) fn into_parts(
            self,
        ) -> (
            Vec<cut::Cut>,
            Vec<cut::PoolRef>,
            Vec<(cut::PoolRef, counters::Scan)>,
            counters::Counters,
        ) {
            (self.cuts, self.again, self.scanned, self.counters)
        }
    }

    impl pool::CutPool {
        pub(crate) fn efficacious(&self, cut: &cut::Cut, point: &vertex::Vertex) -> bool {
            cut.efficacy(point) >= Self::EFFICACY
        }

        pub(crate) fn seen(&self, cut: &cut::Cut) -> row::Seen {
            let reach = cut
                .proof()
                .validity()
                .map_or(validity::Reach::AllLevels, |validity| validity.reach());
            let repeat = self
                .exact
                .get(&pool::ExactKey::of_cut(cut))
                .and_then(|at| self.rows.get(at.slot()))
                .is_some_and(|row| {
                    row.stamp() == self.stamp && row.validity().reach().covers(reach)
                });
            if repeat {
                return row::Seen::Repeat;
            }

            let primitive = row::Primitive::of(cut);
            let key = pool::DirectionKey::of(&primitive);
            let standing = self.tightest.get(&key).map_or(&[][..], Vec::as_slice);
            standing
                .iter()
                .filter_map(|at| self.rows.get(at.slot()))
                .filter(|row| row.life().keyed() && row.validity().reach().covers(reach))
                .find_map(|row| match primitive.against(row.row()) {
                    Some(Ordering::Less) => None,
                    Some(Ordering::Equal) => Some(row::Seen::Equal),
                    Some(Ordering::Greater) => Some(row::Seen::Weaker),
                    None => Some(row::Seen::Overflow),
                })
                .unwrap_or(row::Seen::Fresh)
        }

        pub(crate) fn select_with_density(
            &self,
            candidates: Vec<cut::Cut>,
            offered: purging::Offered,
            (point, boxes): (&vertex::Vertex, &boxes::Boxes),
            (limit, density): (&counters::Limit, scheduler::DensityControl),
            settings: &settings::Settings,
            persisted: &Persisted,
        ) -> Selection {
            let mut counters = counters::Counters::default();
            let count = candidates.len();
            let (offered, scanned) = offered.into_parts();
            let min_efficacy = density.min_efficacy();
            let scoring = Scoring::new(point, boxes, settings.selection.score);
            let ranked: Vec<(usize, f64, cut::Cut)> = candidates
                .into_iter()
                .enumerate()
                .map(|(at, cut)| (at, cut.efficacy(point), cut))
                .filter(|(_, efficacy, _)| *efficacy >= min_efficacy)
                .filter(|(_, _, cut)| {
                    let seen = self.seen(cut);
                    counters.seen(seen);
                    seen == row::Seen::Fresh
                })
                .map(|(at, efficacy, cut)| (at, scoring.of(&cut, efficacy), cut))
                .chain(
                    offered
                        .iter()
                        .enumerate()
                        .filter(|(_, (_, cut))| cut.efficacy(point) >= min_efficacy)
                        .map(|(at, (_, cut))| {
                            let score = scoring.of(cut, cut.efficacy(point));
                            (count.saturating_add(at), score, cut.clone())
                        }),
                )
                .collect();
            let (ranking, unpersisted) =
                Ranking::new(ranked).persisted(count, persisted, settings.selection.persistence);
            counters.unpersisted(unpersisted);
            let active_window = limit.scan().clamp(128, 512);
            let active: Vec<(&row::Primitive, f64)> = self
                .rows
                .iter()
                .rev()
                .filter(|row| {
                    row.life() == row::Life::InLp
                        && row.validity().reach().holds_at(self.stamp.level())
                })
                .take(active_window)
                .map(|row| (row.row(), row.row().efficacy(point)))
                .collect();
            let kept = ranking.kept(
                limit.scan(),
                settings.selection,
                (point, boxes),
                &active,
                density.max_cosine_scale(),
                &mut counters,
            );

            let sizes: Vec<u64> = kept
                .iter()
                .map(|(_, cut)| cut.terms().len() as u64)
                .collect();
            let held = self.engine.add(self.selected);
            let (taken, binds) = limit.take(settings.caps, &sizes, held);
            counters.binds(binds);
            let mut kept: Vec<(usize, cut::Cut)> = kept.into_iter().take(taken).collect();
            kept.sort_by_key(|(at, _)| *at);
            let (fresh, again): (Vec<(usize, cut::Cut)>, Vec<(usize, cut::Cut)>) =
                kept.into_iter().partition(|(at, _)| *at < count);
            let again: Vec<cut::PoolRef> = again
                .into_iter()
                .filter_map(|(at, _)| offered.get(at.checked_sub(count)?))
                .map(|(record, _)| *record)
                .collect();

            Selection::new(
                fresh.into_iter().map(|(_, cut)| cut).collect(),
                again,
                scanned,
                counters,
            )
        }
    }

    pub(crate) struct Ranking {
        ranked: Vec<(usize, f64, cut::Cut)>,
    }

    impl Ranking {
        pub(crate) fn new(mut ranked: Vec<(usize, f64, cut::Cut)>) -> Ranking {
            ranked.sort_by(|left, right| right.1.total_cmp(&left.1).then(left.0.cmp(&right.0)));

            Ranking { ranked }
        }

        pub(crate) fn persisted(
            self,
            derived: usize,
            persisted: &Persisted,
            persistence: selection::Persistence,
        ) -> (Ranking, u64) {
            if persistence == selection::Persistence::Off {
                return (self, 0);
            }
            let best = self.best();
            let before = self.ranked.len();

            let ranked: Vec<(usize, f64, cut::Cut)> = self
                .ranked
                .into_iter()
                .filter(|(at, score, cut)| {
                    *at >= derived
                        || *score >= selection::Parallel::NEAR_BEST * best
                        || persisted.holds(cut)
                })
                .collect();
            let dropped = before.saturating_sub(ranked.len()) as u64;
            (Ranking { ranked }, dropped)
        }

        pub(crate) fn kept(
            self,
            scan: usize,
            selection: selection::Selection,
            (point, boxes): (&vertex::Vertex, &boxes::Boxes),
            active: &[(&row::Primitive, f64)],
            max_cosine_scale: f64,
            counters: &mut counters::Counters,
        ) -> Vec<(usize, cut::Cut)> {
            match selection.per_column {
                selection::PerColumn::Off => {
                    self.greedy(scan, selection.parallel, active, max_cosine_scale, counters)
                }
                selection::PerColumn::On => self.per_column(scan, point, boxes),
            }
        }

        fn greedy(
            self,
            scan: usize,
            parallel: selection::Parallel,
            active: &[(&row::Primitive, f64)],
            max_cosine_scale: f64,
            counters: &mut counters::Counters,
        ) -> Vec<(usize, cut::Cut)> {
            let best = self.best();
            let (mut same, mut turned) = (0_u64, 0_u64);
            let mut kept: Vec<(usize, cut::Cut)> = Vec::with_capacity(scan.min(self.ranked.len()));
            for (at, score, cut) in self.ranked {
                let near_kept = kept.iter().find(|(_, other)| {
                    parallel.too_close_scaled(
                        other.parallelism(&cut),
                        score,
                        best,
                        max_cosine_scale,
                    )
                });
                let near_active = near_kept.is_none().then(|| {
                    active.iter().find(|(prim, active_eff)| {
                        if prim.same_direction_cut(&cut) || *active_eff <= 1e-6 {
                            return false;
                        }
                        let cos = prim.parallelism(&cut);
                        parallel.too_close_scaled(cos, score, best, max_cosine_scale)
                    })
                });
                let near_active = near_active.flatten();
                let distinct = near_kept.is_none() && near_active.is_none();
                if !distinct {
                    turned += 1;
                }
                if near_kept.is_some_and(|(_, other)| Ranking::same_direction(other, &cut)) {
                    same += 1;
                }
                if distinct && kept.len() < scan {
                    kept.push((at, cut));
                }
            }
            counters.parallel(same);
            counters.turned(turned);

            kept
        }

        fn per_column(
            self,
            scan: usize,
            point: &vertex::Vertex,
            boxes: &boxes::Boxes,
        ) -> Vec<(usize, cut::Cut)> {
            let fractional: BTreeSet<column::Id> = boxes
                .map()
                .columns()
                .filter(|(id, integrality)| {
                    *integrality == core_column::Integrality::Integer
                        && point.deviation(*id) > vertex::Vertex::INTEGRALITY
                })
                .map(|(id, _)| id)
                .collect();
            let mut claimed: BTreeSet<column::Id> = BTreeSet::new();

            self.ranked
                .into_iter()
                .filter(|(_, _, cut)| {
                    let unclaimed = cut
                        .terms()
                        .iter()
                        .map(|(id, _)| *id)
                        .filter(|id| fractional.contains(id))
                        .filter(|id| claimed.insert(*id))
                        .count();
                    unclaimed > 0
                })
                .take(scan)
                .map(|(at, _, cut)| (at, cut))
                .collect()
        }

        fn best(&self) -> f64 {
            self.ranked.first().map_or(0.0, |(_, score, _)| *score)
        }

        fn same_direction(left: &cut::Cut, right: &cut::Cut) -> bool {
            row::Primitive::of(left).direction() == row::Primitive::of(right).direction()
        }
    }

    pub(crate) struct Scoring<'a> {
        point: &'a vertex::Vertex,
        boxes: &'a boxes::Boxes,
        score: selection::Score,
    }

    impl<'a> Scoring<'a> {
        const INTEGRAL: f64 = 0.25;

        pub(crate) fn new(
            point: &'a vertex::Vertex,
            boxes: &'a boxes::Boxes,
            score: selection::Score,
        ) -> Scoring<'a> {
            Scoring {
                point,
                boxes,
                score,
            }
        }

        pub(crate) fn of(&self, cut: &cut::Cut, efficacy: f64) -> f64 {
            match self.score {
                selection::Score::Efficacy => efficacy,
                selection::Score::Movable => self.movable(cut).unwrap_or(efficacy),
                selection::Score::Integral => {
                    efficacy * (1.0 + Scoring::INTEGRAL * self.integral(cut))
                }
            }
        }

        fn movable(&self, cut: &cut::Cut) -> Option<f64> {
            let squares: f64 = cut
                .terms()
                .iter()
                .filter(|(id, value)| !self.minimising(*id, *value))
                .map(|(_, value)| (*value as f64).powi(2))
                .sum();

            (squares > 0.0)
                .then(|| (cut.activity(self.point) - cut.upper() as f64) / squares.sqrt())
        }

        fn minimising(&self, id: column::Id, value: i64) -> bool {
            let Some(interval) = self.boxes.column(id) else {
                return false;
            };
            let bound = match value > 0 {
                true => interval.lower(),
                false => interval.upper(),
            };

            (self.point.value(id) - bound as f64).abs() <= vertex::Vertex::INTEGRALITY
        }

        fn integral(&self, cut: &cut::Cut) -> f64 {
            let integer = cut
                .terms()
                .iter()
                .filter(|(id, _)| {
                    self.boxes.map().integrality(*id) == Some(core_column::Integrality::Integer)
                })
                .count();

            integer as f64 / cut.terms().len().max(1) as f64
        }
    }

    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub(crate) struct Persisted {
        rows: BTreeSet<pool::ExactKey>,
    }

    impl Persisted {
        pub(crate) fn of(
            pool: &pool::CutPool,
            candidates: &[cut::Cut],
            point: &vertex::Vertex,
            persistence: selection::Persistence,
        ) -> Persisted {
            match persistence {
                selection::Persistence::Off => Persisted::default(),
                selection::Persistence::On => Persisted {
                    rows: candidates
                        .iter()
                        .filter(|cut| pool.efficacious(cut, point))
                        .map(pool::ExactKey::of_cut)
                        .collect(),
                },
            }
        }

        pub(crate) fn holds(&self, cut: &cut::Cut) -> bool {
            self.rows.contains(&pool::ExactKey::of_cut(cut))
        }
    }
}

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::certificate::derivation;
use crate::cut::conflict as learned_conflict;
use crate::cut::gomory::trace;
use crate::cut::settings::purge;
use crate::cut::{cglp, local, settings};
#[cfg(debug_assertions)]
use crate::lp::domain;
use crate::lp::{boxes, column};
use crate::model::level;
use crate::model::row as model_row;
use crate::space::lazy as family_id;
use crate::space::{node, validity};
use crate::{cut, invariant};

/// Cross-level pool storing selected cuts, lazy rows, and learned conflict rows.
///
/// Keys active cuts by primitive direction so dominated or duplicate cuts are filtered out
/// deterministically across rounds and lexicographic levels, while respecting per-row validity
/// scopes.
#[derive(Clone, Debug)]
pub struct CutPool {
    rows: Vec<row::PoolRow>,
    tightest: BTreeMap<DirectionKey, Vec<cut::PoolRef>>,
    exact: BTreeMap<ExactKey, cut::PoolRef>,
    stamp: row::Stamp,
    engine: Volume,
    selected: Volume,
    counters: counters::Counters,
    conflicts: conflict::Conflicts,
    #[cfg(debug_assertions)]
    columns: Option<Vec<domain::Interval>>,
}

impl Default for CutPool {
    fn default() -> CutPool {
        CutPool::new()
    }
}

impl CutPool {
    const EFFICACY: f64 = 1e-4;

    /// Creates an empty cut pool.
    pub fn new() -> CutPool {
        CutPool {
            rows: Vec::new(),
            tightest: BTreeMap::new(),
            exact: BTreeMap::new(),
            stamp: row::Stamp::first(),
            engine: Volume::ZERO,
            selected: Volume::ZERO,
            counters: counters::Counters::default(),
            conflicts: conflict::Conflicts::default(),
            #[cfg(debug_assertions)]
            columns: None,
        }
    }

    /// Starts a new root cutting-plane loop at `level` over the initial level `boxes`.
    pub fn begin(&mut self, level: level::Id, boxes: &boxes::Boxes) {
        self.stamp = self.stamp.next(level);
        self.counters = counters::Counters::default();
        #[cfg(debug_assertions)]
        {
            self.columns = Some(boxes.columns().to_vec());
        }
        #[cfg(not(debug_assertions))]
        let _ = boxes;
    }

    /// Enters a lazy constraint family's `rows` into `lp` as sticky, permanently retained cuts.
    ///
    /// Fails with [`invariant::Error`] if a row names an unmapped column, overflows on negation,
    /// or triggers an LP engine invariant fault.
    pub fn lazy(
        &mut self,
        lp: &mut crate::lp::NodeLp,
        family: family_id::Id,
        rows: &[model_row::Row],
    ) -> Result<Entered, invariant::Error> {
        lazy::Lazy::new(self).enter(lp, family, rows)
    }

    /// Drops every pooled cut and learned conflict whose validity does not reach `level`.
    ///
    /// Returns the dropped cut pool references in record order (conflict rows never enter the LP).
    pub fn drop_level(&mut self, level: level::Id) -> Vec<cut::PoolRef> {
        self.conflicts.drop_level(level);
        #[cfg(feature = "testing")]
        crate::cut::record::Record::held(
            self.conflicts
                .iter()
                .map(|(_, record)| {
                    crate::cut::record::Conflict::new(
                        record.row().clone(),
                        record.proof().clone(),
                        record.validity(),
                    )
                })
                .collect(),
        );
        purging::Levels::new(self).drop(level)
    }

    /// Commits `learned` conflict rows under `caps` and `shape`, preserving any refs in `live`.
    ///
    /// Returns the number of newly committed rows.
    pub fn learn(
        &mut self,
        learned: Vec<learned_conflict::Learned>,
        caps: &learned_conflict::Caps,
        shape: learned_conflict::Shape,
        live: &[cut::ConflictRef],
    ) -> usize {
        self.stated_learn(learned, caps, shape, live).len()
    }

    /// Commits `learned` conflict rows and returns each committed record with its proof derivation.
    pub fn stated_learn(
        &mut self,
        learned: Vec<learned_conflict::Learned>,
        caps: &learned_conflict::Caps,
        shape: learned_conflict::Shape,
        live: &[cut::ConflictRef],
    ) -> Vec<(cut::ConflictRef, Option<derivation::Derivation>)> {
        self.conflicts.learn(learned, caps, shape, live)
    }

    /// Returns the number of currently stored learned conflict rows.
    pub fn learned(&self) -> usize {
        self.conflicts.iter().count()
    }

    /// Returns learned conflict row `at` and its validity, or `None` if evicted or dropped.
    pub fn conflict_row(
        &self,
        at: cut::ConflictRef,
    ) -> Option<(&learned_conflict::Row, validity::Validity)> {
        let record = self.conflicts.get(at)?;
        Some((record.row(), record.validity()))
    }

    /// Resets every pooled cut's LP age to zero and its pool age to `start`.
    pub fn reset_ages(&mut self, start: purge::Age) {
        purging::Levels::new(self).reset(start)
    }

    /// Returns the [`cut::PoolRef`] that will be assigned to the next appended pool record.
    pub fn next(&self) -> cut::PoolRef {
        cut::PoolRef::new(u32::try_from(self.rows.len()).unwrap_or(u32::MAX))
    }

    pub(crate) fn began_with(&self, boxes: &boxes::Boxes) -> bool {
        #[cfg(debug_assertions)]
        {
            let within = || {
                self.columns.as_deref().is_some_and(|began| {
                    began.len() == boxes.columns().len()
                        && began.iter().zip(boxes.columns()).all(|(began, node)| {
                            began.lower() <= node.lower() && node.upper() <= began.upper()
                        })
                })
            };
            let running = match boxes.validity().reach() {
                validity::Reach::Level(level) => level == self.stamp.level(),
                validity::Reach::After(held) => self.stamp.level() > held,
                validity::Reach::AllLevels => false,
            };
            match boxes.validity().region() {
                validity::Region::Global => {
                    self.columns.as_deref() == Some(boxes.columns()) || (running && within())
                }
                validity::Region::Below(_) => within(),
            }
        }
        #[cfg(not(debug_assertions))]
        {
            let _ = boxes;
            true
        }
    }

    pub(crate) fn in_engine(&self) -> usize {
        self.engine.rows
    }

    pub(crate) fn record(
        &mut self,
        selection: selection::Selection,
        round: u64,
        purge: purge::Purge,
        mut local: Option<(&mut local::Local, &node::Lineage)>,
    ) -> Vec<(cut::RowRef, cut::Cut)> {
        let (cuts, again, scanned, counters) = selection.into_parts();
        self.counters.add(&counters);
        let again = purging::Purging::new(self).again(&again, &scanned, purge);

        let mut fresh: Vec<(cut::RowRef, cut::Cut)> = Vec::with_capacity(cuts.len());
        for cut in cuts {
            let below = cut
                .proof()
                .validity()
                .is_some_and(|validity| validity.region() != validity::Region::Global);
            if below {
                if let Some(at) = self.store(&cut, local.as_mut()) {
                    #[cfg(feature = "testing")]
                    if let Some(validity) = cut.proof().validity() {
                        crate::cut::record::Record::committed(&cut, cut.proof(), validity);
                    }
                    fresh.push((cut::RowRef::Local(at), cut));
                }
                continue;
            }
            let at = cut::PoolRef::new(u32::try_from(self.rows.len()).unwrap_or(u32::MAX));
            let row = row::PoolRow::new(
                row::Primitive::of(&cut),
                Some(cut.family()),
                cut.proof().clone(),
                self.stamp,
                round,
            );
            debug_assert!(row.is_some(), "a cut's inputs hold at a common level");
            let Some(row) = row else {
                let _ = invariant::Error::new(&"pool::record");
                continue;
            };
            debug_assert!(
                row.validity().reach().holds_at(self.stamp.level()),
                "a pooled cut holds at the level that selected it"
            );
            #[cfg(feature = "testing")]
            crate::cut::record::Record::committed(&cut, row.proof(), row.validity());
            self.counters.selected(cut.family());
            self.selected = self.selected.add_row(cut.terms().len() as u64);
            self.exact.insert(ExactKey::of_cut(&cut), at);
            self.rows.push(row);
            fresh.push((cut::RowRef::Pool(at), cut));
        }

        let again = again
            .into_iter()
            .map(|(at, cut)| (cut::RowRef::Pool(at), cut));
        fresh.into_iter().chain(again).collect()
    }

    #[cfg(test)]
    pub(crate) fn rows(&self) -> &[row::PoolRow] {
        &self.rows
    }

    pub(crate) fn life(&self, at: cut::PoolRef) -> Option<row::Life> {
        self.rows.get(at.slot()).map(row::PoolRow::life)
    }

    pub(crate) fn row(&self, at: cut::PoolRef) -> Option<&row::PoolRow> {
        self.rows.get(at.slot())
    }

    pub(crate) fn conflicts(&self) -> &conflict::Conflicts {
        &self.conflicts
    }

    pub(crate) fn conflicts_mut(&mut self) -> &mut conflict::Conflicts {
        &mut self.conflicts
    }

    pub(crate) fn show(&self, limit: &counters::Limit, settings: &settings::Settings) {
        self.counters.show(
            self.stamp.level(),
            self.engine,
            (limit.problem_rows(), limit.problem_nonzeros()),
            settings,
        );
    }

    fn store(
        &mut self,
        cut: &cut::Cut,
        local: Option<&mut (&mut local::Local, &node::Lineage)>,
    ) -> Option<crate::cut::LocalRef> {
        let Some((store, lineage)) = local else {
            let _ = invariant::Error::new(&"pool::record::local");
            return None;
        };
        match store.store(cut.clone(), lineage) {
            local::Stored::New(at) | local::Stored::Again(at) => {
                self.counters.selected(cut.family());
                Some(at)
            }
            local::Stored::Beaten | local::Stored::Full | local::Stored::Overflow => None,
            local::Stored::Elsewhere => {
                let _ = invariant::Error::new(&"pool::record::local");
                None
            }
        }
    }

    fn turn(&mut self, at: cut::PoolRef, life: row::Life) {
        if let Some(row) = self.rows.get_mut(at.slot()) {
            row.turn(life);
        }
    }
}

/// Summary returned by [`CutPool::lazy`] after entering a lazy family's rows into the LP.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Entered {
    entered: usize,
    unreachable: bool,
}

impl Entered {
    /// Returns the number of row sides newly appended to the engine.
    pub fn entered(&self) -> usize {
        self.entered
    }

    /// Returns whether the engine refused a lazy row side that no point in the active boxes meets.
    pub fn unreachable(&self) -> bool {
        self.unreachable
    }

    pub(crate) fn new(entered: usize, unreachable: bool) -> Entered {
        Entered {
            entered,
            unreachable,
        }
    }
}

/// Derivation proof attached to every cut, lazy row, and learned conflict row.
///
/// Determines both the row's [`cut::CutKind`] and its joined [`validity::Validity`] across
/// lexicographic levels and tree subtrees.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Proof {
    /// Separator cut derived over problem rows and active column `boxes`.
    Legacy {
        /// Validity of the boxes and rows read during derivation.
        boxes: validity::Validity,
    },
    /// Replayable Gomory mixed-integer cut carrying its full [`trace::MirTrace`].
    Mir(Arc<trace::MirTrace>),
    /// Replayable lift-and-project split cut carrying its full [`cglp::SplitTrace`].
    Split(Arc<cglp::SplitTrace>),
    /// Non-negative dual combination proving infeasibility over active rows.
    Farkas {
        /// Joined validity of the weighed LP rows.
        rows: validity::Validity,
        /// Optional validity of the running level's cap if any weighed row read it.
        cap: Option<validity::Validity>,
    },
    /// Dual combination incorporating an objective cutoff at `level` and `bound`.
    Cutoff {
        /// Joined validity of the weighed LP rows.
        rows: validity::Validity,
        /// Optional validity of the running level's cap if any weighed row read it.
        cap: Option<validity::Validity>,
        /// Validity of the cutoff bound itself.
        cutoff: validity::Validity,
        /// Objective priority level whose cutoff was combined.
        level: level::Id,
        /// Integer engine cutoff bound used in the proof.
        bound: i64,
    },
    /// Synthetic level-cutoff objective row proposed only under test hooks.
    #[cfg(any(test, feature = "testing"))]
    #[cfg_attr(docsrs, doc(cfg(feature = "testing")))]
    LevelRow {
        /// Validity of the incumbent cutoff.
        cutoff: validity::Validity,
        /// Validity of the boxes read at the root.
        boxes: validity::Validity,
    },
    /// Sticky constraint stated by a lazy constraint callback `family`.
    Lazy {
        /// Lazy constraint family identifier.
        family: family_id::Id,
        /// Problem-row validity scope.
        rows: validity::Validity,
    },
}

impl Proof {
    /// Returns the [`cut::CutKind`] corresponding to this proof variant.
    pub fn kind(&self) -> cut::CutKind {
        match self {
            Proof::Legacy { .. } | Proof::Mir(_) | Proof::Split(_) => cut::CutKind::Cut,
            Proof::Farkas { .. } | Proof::Cutoff { .. } => cut::CutKind::Conflict,
            #[cfg(any(test, feature = "testing"))]
            Proof::LevelRow { .. } => cut::CutKind::Cut,
            Proof::Lazy { family, .. } => cut::CutKind::Lazy(*family),
        }
    }

    /// Computes the joined [`validity::Validity`] over every premise of this proof.
    ///
    /// Returns `None` if two premises hold at incompatible lexicographic levels.
    pub fn validity(&self) -> Option<validity::Validity> {
        match self {
            Proof::Legacy { boxes } => Some(*boxes),
            Proof::Mir(trace) => trace.validity(),
            Proof::Split(trace) => Some(trace.validity()),
            Proof::Farkas { rows, cap } => match cap {
                Some(cap) => rows.join(*cap),
                None => Some(*rows),
            },
            Proof::Cutoff {
                rows, cap, cutoff, ..
            } => validity::Validity::joined(*rows, cap.iter().copied().chain([*cutoff])),
            #[cfg(any(test, feature = "testing"))]
            Proof::LevelRow { cutoff, boxes } => cutoff.join(*boxes),
            Proof::Lazy { rows, .. } => Some(*rows),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Volume {
    pub(crate) rows: usize,
    pub(crate) nonzeros: u64,
}

impl Volume {
    pub(crate) const ZERO: Volume = Volume {
        rows: 0,
        nonzeros: 0,
    };

    pub(crate) fn add_row(self, nonzeros: u64) -> Volume {
        Volume {
            rows: self.rows.saturating_add(1),
            nonzeros: self.nonzeros.saturating_add(nonzeros),
        }
    }

    pub(crate) fn sub_row(self, nonzeros: u64) -> Volume {
        Volume {
            rows: self.rows.saturating_sub(1),
            nonzeros: self.nonzeros.saturating_sub(nonzeros),
        }
    }

    pub(crate) fn add(self, other: Volume) -> Volume {
        Volume {
            rows: self.rows.saturating_add(other.rows),
            nonzeros: self.nonzeros.saturating_add(other.nonzeros),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct DirectionKey {
    pub(crate) nonzeros: usize,
    pub(crate) direction: Vec<(column::Id, i64)>,
}

impl DirectionKey {
    pub(crate) fn of(primitive: &row::Primitive) -> DirectionKey {
        DirectionKey {
            nonzeros: primitive.nonzeros(),
            direction: primitive.direction().to_vec(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct ExactKey {
    pub(crate) terms: Vec<(column::Id, i64)>,
    pub(crate) upper: i64,
}

impl ExactKey {
    pub(crate) fn of_cut(cut: &cut::Cut) -> ExactKey {
        ExactKey {
            terms: cut.terms().to_vec(),
            upper: cut.upper(),
        }
    }

    pub(crate) fn new(terms: Vec<(column::Id, i64)>, upper: i64) -> ExactKey {
        ExactKey { terms, upper }
    }
}

#[cfg(test)]
mod tests {
    use milp_simplex::row;

    use crate::cut;
    use crate::cut::pool::{self, counters, purging, row as pool_row, selection};
    use crate::cut::settings::{self, purge};
    use crate::cut::{exact, fixture};
    use crate::lp::{self, boxes, column};
    use crate::model::column as core_column;
    use crate::model::level;
    use crate::space::validity;

    fn program() -> (fixture::Mixed, [column::Id; 2]) {
        let mixed = fixture::Mixed::new(
            vec![(0, 1, core_column::Integrality::Integer); 2],
            vec![(vec![1, 1], row::Range::AtMost(2))],
        );
        let lp = mixed.lp();
        let mut ids = lp.formulation().map().columns().map(|(id, _)| id);
        let ids = [ids.next().unwrap(), ids.next().unwrap()];

        (mixed, ids)
    }

    fn boxes(mixed: &fixture::Mixed) -> boxes::Boxes {
        fixture::Mixed::boxes(&mixed.lp())
    }

    // The row as given, unreduced, with the proof a separator's row over the program's boxes has.
    fn cut([first, second]: [column::Id; 2], (x, y): (i64, i64), upper: i64) -> cut::Cut {
        cut::Cut::new(
            vec![(first, x), (second, y)],
            upper,
            cut::Family::Knapsack,
            pool::Proof::Legacy {
                boxes: boxes(&program().0).validity(),
            },
        )
    }

    // The engine's answer for a row it took, read from a row the program's node LP takes.
    fn applied() -> lp::Appended {
        let (mixed, [first, _]) = program();

        let mut lp = mixed.lp();
        let every = lp.formulation().problem().validity();
        lp.append(&[(first, 1)], 1, every, None).unwrap()
    }

    fn settle(store: &mut pool::CutPool, cut: cut::Cut, answer: lp::Appended) {
        let selected = selection::Selection::new(
            vec![cut],
            Vec::new(),
            Vec::new(),
            counters::Counters::default(),
        );
        for (at, _) in store.record(selected, 0, purge::Purge::default(), None) {
            store.settle(at.pool().unwrap(), answer, pool_row::Freeable::Yes);
        }
    }

    // A row in the engine turns away, at its own level and every later one, the same inequality
    // however it is scaled and every weaker one of its direction; a tighter one is taken beside it,
    // and from then on turns away the old one too. The loop's own selection is a repeat.
    #[test]
    fn a_row_in_the_engine_keys_its_primitive_direction_across_levels() {
        let (mixed, ids) = program();
        let boxes = boxes(&mixed);
        let mut store = pool::CutPool::new();
        store.begin(level::Id::new(0), &boxes);
        settle(&mut store, cut(ids, (2, 4), 6), applied());

        assert_eq!(store.seen(&cut(ids, (2, 4), 6)), pool_row::Seen::Repeat);
        assert_eq!(store.seen(&cut(ids, (1, 2), 3)), pool_row::Seen::Equal);
        assert_eq!(store.seen(&cut(ids, (3, 6), 10)), pool_row::Seen::Weaker);
        assert_eq!(store.seen(&cut(ids, (1, 2), 2)), pool_row::Seen::Fresh);
        assert_eq!(store.seen(&cut(ids, (-1, -2), -4)), pool_row::Seen::Fresh);

        store.begin(level::Id::new(1), &boxes);
        assert_eq!(store.seen(&cut(ids, (2, 4), 6)), pool_row::Seen::Equal);
        settle(&mut store, cut(ids, (1, 2), 2), applied());
        assert_eq!(store.in_engine(), 2);
        assert_eq!(store.seen(&cut(ids, (2, 4), 5)), pool_row::Seen::Weaker);
        assert_eq!(store.seen(&cut(ids, (2, 4), 4)), pool_row::Seen::Equal);
        assert_eq!(store.seen(&cut(ids, (1, 2), 1)), pool_row::Seen::Fresh);
    }

    // A row the engine refused turns away only itself, exactly, and only in the loop that selected
    // it; a scaled copy competes, and so does the row itself at the next level.
    #[test]
    fn a_refused_row_is_a_repeat_only_in_its_own_loop() {
        let (mixed, ids) = program();
        let boxes = boxes(&mixed);
        let mut store = pool::CutPool::new();
        store.begin(level::Id::new(0), &boxes);
        settle(&mut store, cut(ids, (2, 4), 6), lp::Appended::Refused);

        assert_eq!(store.in_engine(), 0);
        assert_eq!(store.seen(&cut(ids, (2, 4), 6)), pool_row::Seen::Repeat);
        assert_eq!(store.seen(&cut(ids, (1, 2), 3)), pool_row::Seen::Fresh);

        store.begin(level::Id::new(1), &boxes);
        assert_eq!(store.seen(&cut(ids, (2, 4), 6)), pool_row::Seen::Fresh);
    }

    // A cut derived over boxes read as a level begins, with no change in force but the held
    // limits, holds where those boxes do, at every level; the pool tells those boxes from any other,
    // as debug builds check. Without debug assertions no copy of the boxes is kept.
    #[test]
    fn a_cut_holds_at_every_level_only_from_the_boxes_its_level_began_with() {
        let (mixed, ids) = program();
        let narrowed = fixture::Mixed::new(
            vec![(0, 0, core_column::Integrality::Integer); 2],
            vec![(vec![1, 1], row::Range::AtMost(2))],
        );
        let mut store = pool::CutPool::new();
        store.begin(level::Id::new(1), &boxes(&mixed));

        assert_eq!(boxes(&mixed).validity().reach(), validity::Reach::AllLevels);
        let derived = exact::Derivation::new(ids.map(|id| (id, 1)), 1)
            .unwrap()
            .cut(cut::Family::Knapsack, boxes(&mixed).map(), &boxes(&mixed))
            .unwrap();
        assert_eq!(derived.proof().validity(), Some(boxes(&mixed).validity()));
        assert!(store.began_with(&boxes(&mixed)));
        assert_eq!(store.began_with(&boxes(&narrowed)), !cfg!(debug_assertions));
    }

    // A cut derived over boxes read with a change of one level's cutoff in force holds at that level
    // alone, as its proof says; boxes read with changes of two different levels carry no claim.
    #[test]
    fn a_cut_over_boxes_a_level_narrowed_holds_at_that_level_alone() {
        let (mixed, ids) = program();
        let lp = mixed.lp();
        let at = |slot| level::View::new(level::Id::new(slot), level::Position::Earlier);
        let scoped = boxes::Boxes::read(&lp, &[at(1).at_cutoff()]).unwrap();

        assert_eq!(
            scoped.validity().reach(),
            validity::Reach::Level(level::Id::new(1))
        );
        let derived = exact::Derivation::new(ids.map(|id| (id, 1)), 1)
            .unwrap()
            .cut(cut::Family::Knapsack, scoped.map(), &scoped)
            .unwrap();
        assert_eq!(derived.proof().validity(), Some(at(1).at_cutoff()));
        assert_eq!(
            boxes::Boxes::read(&lp, &[at(1).at_cutoff(), at(2).at_cutoff()]),
            None
        );
    }

    // Today's count per round takes every distinct candidate up to it; the problem's caps also stop
    // at a round's nonzeros, here the problem's two, and say so, and today's count with the round's
    // nonzeros capped alone stops there too, at today's count per round.
    #[test]
    fn the_problem_caps_stop_at_a_rounds_nonzeros() {
        let (mixed, _) = program();
        let lp = mixed.lp();
        let limit = counters::Limit::new(lp.formulation());
        let sizes = [1, 1, 1];

        let (engine, _) = limit.take(settings::Caps::Engine, &sizes, pool::Volume::ZERO);
        let (problem, binds) = limit.take(settings::Caps::Problem, &sizes, pool::Volume::ZERO);
        let (nonzeros, alone) =
            limit.take(settings::Caps::EngineNonzeros, &sizes, pool::Volume::ZERO);

        assert_eq!((engine, problem, nonzeros), (3, 2, 2));
        assert_eq!(alone, binds);
        assert_eq!(
            limit.per_round(settings::Caps::EngineNonzeros),
            limit.per_round(settings::Caps::Engine)
        );
        assert_eq!(
            limit
                .take(
                    settings::Caps::EngineNonzeros,
                    &sizes,
                    pool::Volume {
                        rows: 0,
                        nonzeros: 4
                    },
                )
                .0,
            2
        );
        assert!(binds.nonzeros() && !binds.round() && !binds.rows() && !binds.total());
        assert_eq!(limit.per_round(settings::Caps::Problem), 20);
        assert_eq!(
            limit
                .take(
                    settings::Caps::Problem,
                    &sizes,
                    pool::Volume {
                        rows: 0,
                        nonzeros: 4
                    },
                )
                .0,
            0
        );
    }

    // A row deactivated in the engine keys its direction no more: an equal candidate derived again
    // is fresh, and once the engine takes it, it is the tightest of its direction, never beaten by
    // the row that left the LP, which would leave the LP no active row of the cut. A rebuild that
    // drops the parked row retires it, or pools it when it may be offered again.
    #[test]
    fn a_parked_row_does_not_beat_its_copy() {
        let (mixed, ids) = program();
        let boxes = boxes(&mixed);
        let mut store = pool::CutPool::new();
        store.begin(level::Id::new(0), &boxes);
        settle(&mut store, cut(ids, (1, 2), 2), applied());
        let first = cut::PoolRef::new(0);
        purging::Purging::new(&mut store).deactivated(&[first], purge::Age::new(0));

        assert_eq!(store.life(first), Some(pool_row::Life::Parked));
        assert_eq!(store.in_engine(), 0);
        store.begin(level::Id::new(1), &boxes);
        assert_eq!(store.seen(&cut(ids, (1, 2), 2)), pool_row::Seen::Fresh);
        settle(&mut store, cut(ids, (1, 2), 2), applied());
        let second = cut::PoolRef::new(1);
        assert_eq!(store.life(second), Some(pool_row::Life::InLp));
        assert_eq!(store.seen(&cut(ids, (2, 4), 4)), pool_row::Seen::Equal);

        let reoffer = purge::Purge {
            reoffer: purge::Reoffer::On,
            ..purge::Purge::default()
        };
        purging::Purging::new(&mut store).left(&[cut::RowRef::Pool(first)], reoffer);
        assert_eq!(store.life(first), Some(pool_row::Life::Pooled));
        purging::Purging::new(&mut store).deactivated(&[second], purge::Age::new(0));
        purging::Purging::new(&mut store)
            .left(&[cut::RowRef::Pool(second)], purge::Purge::default());
        assert_eq!(store.life(second), Some(pool_row::Life::Retired));
    }

    // A row the engine could never deactivate is sticky: it keys its direction as an active row
    // does, a tighter row taken beside it leaves it sticky, and no purge list keeps it.
    #[test]
    fn a_sticky_row_keys_its_direction_and_is_never_purged() {
        let (mixed, ids) = program();
        let boxes = boxes(&mixed);
        let mut store = pool::CutPool::new();
        store.begin(level::Id::new(0), &boxes);
        let selected = selection::Selection::new(
            vec![cut(ids, (1, 2), 3)],
            Vec::new(),
            Vec::new(),
            counters::Counters::default(),
        );
        for (at, _) in store.record(selected, 0, purge::Purge::default(), None) {
            store.settle(at.pool().unwrap(), applied(), pool_row::Freeable::No);
        }
        let sticky = cut::PoolRef::new(0);

        assert_eq!(store.life(sticky), Some(pool_row::Life::Sticky));
        assert_eq!(store.seen(&cut(ids, (2, 4), 6)), pool_row::Seen::Equal);
        settle(&mut store, cut(ids, (1, 2), 2), applied());
        assert_eq!(store.life(sticky), Some(pool_row::Life::Sticky));
        assert_eq!(store.in_engine(), 2);
        let lp = mixed.lp();
        assert!(
            purging::Purging::new(&mut store)
                .purgeable(&lp, &[sticky])
                .is_empty()
        );
    }

    mod lazy {
        use milp_simplex::row as engine_row;

        use crate::cut::fixture;
        use crate::cut::pool::{self, row as pool_row};
        use crate::model::{column, level, row};
        use crate::space::lazy;

        const WIDE: i64 = 1 << 20;

        const SCALE: i64 = 1 << 37;

        // A binary and a continuous column in [0, 2²⁰], whose activity in K·s − (5·K − 1)·x ≥ 0, with
        // K = 2³⁷, is past every engine row's magnitude, so the engine refuses both of its sides.
        fn program() -> fixture::Mixed {
            fixture::Mixed::new(
                vec![
                    (0, 1, column::Integrality::Integer),
                    (0, WIDE, column::Integrality::Continuous),
                ],
                vec![(vec![1, 1], engine_row::Range::AtMost(WIDE))],
            )
        }

        fn stated(terms: Vec<(u32, i64)>, range: engine_row::Range) -> row::Row {
            row::Row::new(
                terms
                    .into_iter()
                    .map(|(slot, value)| (column::Id::new(slot), value))
                    .collect(),
                range,
                row::Origin::Model(row::Tag::new(0)),
            )
        }

        // A side the engine refused is offered again on its own record each time a family states it, so
        // the pool keeps one record per side however often it is refused; a side the engine took is
        // taken as it stands and enters once.
        #[test]
        fn a_refused_side_is_offered_again_on_its_own_record_and_a_taken_one_enters_once() {
            let mixed = program();
            let mut lp = mixed.lp();
            let mut store = pool::CutPool::new();
            store.begin(level::Id::new(0), &fixture::Mixed::boxes(&lp));
            let family = lazy::Id::new(0);
            let refused = stated(
                vec![(0, 1 - 5 * SCALE), (1, SCALE)],
                engine_row::Range::AtLeast(0),
            );
            let taken = stated(vec![(0, 5), (1, -1)], engine_row::Range::AtMost(0));

            for _ in 0..3 {
                // Past the engine's magnitude, not out of the boxes' reach: x at zero meets it.
                assert_eq!(
                    store.lazy(&mut lp, family, std::slice::from_ref(&refused)),
                    Ok(pool::Entered::new(0, false))
                );
                assert_eq!(store.rows().len(), 1);
                assert_eq!(
                    store.rows().first().map(pool::row::PoolRow::life),
                    Some(pool_row::Life::Refused)
                );
            }
            assert_eq!(
                store.lazy(&mut lp, family, std::slice::from_ref(&taken)),
                Ok(pool::Entered::new(1, false))
            );
            assert_eq!(
                store.lazy(&mut lp, family, &[taken]),
                Ok(pool::Entered::new(0, false))
            );
            assert_eq!(store.rows().len(), 2);
            assert_eq!(
                store.rows().get(1).map(pool::row::PoolRow::life),
                Some(pool_row::Life::Sticky)
            );
            assert_eq!(store.in_engine(), 1);
        }
    }

    mod levels {
        use crate::cut;
        use crate::cut::pool::tests as base;
        use crate::cut::pool::{self, row as pool_row};
        use crate::lp::column;
        use crate::model::level;
        use crate::space::validity;

        // The row as given with the proof the test producer gives a row of level `slot`'s cutoff.
        fn scoped(ids: [column::Id; 2], (x, y): (i64, i64), upper: i64, slot: u32) -> cut::Cut {
            let [first, second] = ids;

            cut::Cut::new(
                vec![(first, x), (second, y)],
                upper,
                cut::Family::Mir,
                pool::Proof::LevelRow {
                    cutoff: at_cutoff(slot),
                    boxes: base::boxes(&base::program().0).validity(),
                },
            )
        }

        fn at_cutoff(slot: u32) -> validity::Validity {
            level::View::new(level::Id::new(slot), level::Position::Earlier).at_cutoff()
        }

        // A level's row tighter than a row of every level stands beside it and dominates nothing, since
        // it does not hold wherever the other does; each turns away what it holds wherever, and at the
        // next level's hold the level's row is dropped, leaving the rows of every level.
        #[test]
        fn a_level_row_stands_beside_a_row_of_every_level_until_the_hold() {
            let (mixed, ids) = base::program();
            let boxes = base::boxes(&mixed);
            let mut store = pool::CutPool::new();
            store.begin(level::Id::new(0), &boxes);
            base::settle(&mut store, base::cut(ids, (1, 2), 3), base::applied());
            let every = cut::PoolRef::new(0);

            assert_eq!(
                store.seen(&scoped(ids, (2, 4), 4, 0)),
                pool_row::Seen::Fresh
            );
            base::settle(&mut store, scoped(ids, (2, 4), 4, 0), base::applied());
            let tied = cut::PoolRef::new(1);
            assert_eq!(store.life(every), Some(pool_row::Life::InLp));
            assert_eq!(store.life(tied), Some(pool_row::Life::InLp));
            assert_eq!(store.in_engine(), 2);
            assert_eq!(
                store.seen(&scoped(ids, (1, 2), 2, 0)),
                pool_row::Seen::Equal
            );
            assert_eq!(
                store.seen(&scoped(ids, (1, 2), 3, 0)),
                pool_row::Seen::Repeat
            );
            assert_eq!(
                store.seen(&base::cut(ids, (2, 4), 4)),
                pool_row::Seen::Fresh
            );
            assert_eq!(
                store.seen(&base::cut(ids, (2, 4), 5)),
                pool_row::Seen::Fresh
            );
            assert_eq!(
                store.seen(&base::cut(ids, (1, 2), 3)),
                pool_row::Seen::Repeat
            );
            assert_eq!(
                store.seen(&base::cut(ids, (2, 4), 6)),
                pool_row::Seen::Equal
            );

            // A row of every level as tight as the level's row dominates the looser row of every level
            // only: a newcomer dominates a row strictly looser, and the level's row is not.
            base::settle(&mut store, base::cut(ids, (1, 2), 2), base::applied());
            let tightest = cut::PoolRef::new(2);
            assert_eq!(store.life(every), Some(pool_row::Life::Dominated));
            assert_eq!(store.life(tied), Some(pool_row::Life::InLp));
            assert_eq!(store.life(tightest), Some(pool_row::Life::InLp));
            assert_eq!(store.in_engine(), 3);

            let next = level::Id::new(1);
            assert_eq!(store.drop_level(next), vec![tied]);
            assert_eq!(store.life(tied), Some(pool_row::Life::Dropped));
            assert_eq!(store.in_engine(), 2);
            assert_eq!(store.drop_level(next), Vec::new());
            store.begin(next, &boxes);
            assert_eq!(
                store.seen(&base::cut(ids, (1, 2), 2)),
                pool_row::Seen::Equal
            );
            assert_eq!(
                store.seen(&scoped(ids, (1, 2), 1, 1)),
                pool_row::Seen::Fresh
            );
        }

        // Dropped at the hold, a level's row keys its direction no more, so the same row derived at the
        // next level is fresh, and a row of every level it had beaten is keyed again.
        #[test]
        fn a_dropped_row_keys_its_direction_no_more() {
            let (mixed, ids) = base::program();
            let boxes = base::boxes(&mixed);
            let mut store = pool::CutPool::new();
            store.begin(level::Id::new(0), &boxes);
            base::settle(&mut store, scoped(ids, (1, 2), 2, 0), base::applied());
            base::settle(&mut store, base::cut(ids, (1, 2), 3), base::applied());
            let (tied, every) = (cut::PoolRef::new(0), cut::PoolRef::new(1));
            assert_eq!(store.life(every), Some(pool_row::Life::InLp));
            assert_eq!(store.in_engine(), 2);

            let next = level::Id::new(1);
            assert_eq!(store.drop_level(next), vec![tied]);
            assert_eq!(store.in_engine(), 1);
            store.begin(next, &boxes);
            assert_eq!(
                store.seen(&base::cut(ids, (1, 2), 2)),
                pool_row::Seen::Fresh
            );
            assert_eq!(
                store.seen(&base::cut(ids, (1, 2), 3)),
                pool_row::Seen::Equal
            );
            assert_eq!(store.life(every), Some(pool_row::Life::InLp));
        }
    }

    #[test]
    fn balanced_settings_integral_score_and_primitive_efficacy_work() {
        let balanced = settings::Settings::balanced();
        assert_eq!(
            balanced.selection,
            settings::selection::Selection::orthogonal()
        );
        assert_eq!(balanced.purge, purge::Purge::standard());
        assert_eq!(balanced.node, settings::node::Node::tree_least());

        let (mixed, [x, y]) = program();
        let boxes_ref = boxes(&mixed);
        let point = crate::lp::vertex::Vertex::new(vec![0.8, 0.8]);
        let cut = cut::Cut::new(
            vec![(x, 2), (y, 2)],
            2,
            cut::Family::Mir,
            pool::Proof::Legacy {
                boxes: boxes_ref.validity(),
            },
        );
        let prim = pool_row::Primitive::of(&cut);
        let cut_eff = cut.efficacy(&point);
        let prim_eff = prim.efficacy(&point);
        assert!(
            (cut_eff - prim_eff).abs() < 1e-12,
            "cut_eff={cut_eff}, prim_eff={prim_eff}"
        );

        let all_integral = cut::Cut::new(
            vec![(x, 1), (y, 1)],
            1,
            cut::Family::Mir,
            pool::Proof::Legacy {
                boxes: boxes_ref.validity(),
            },
        );
        let integral_scoring =
            selection::Scoring::new(&point, &boxes_ref, settings::selection::Score::Integral);
        let weighted = integral_scoring.of(&all_integral, 0.4);
        assert!(
            (weighted - 0.5).abs() < 1e-12,
            "expected multiplicative 0.4 * 1.25 = 0.5, got {weighted}"
        );

        // Tight/orthogonal rejects cosine 0.6 at low relative score, keeping orthogonal candidates.
        assert!(settings::selection::Parallel::Tight.too_close(0.6, 0.1, 1.0));
        assert!(!settings::selection::Parallel::Tight.too_close(0.05, 0.1, 1.0));
    }
}
