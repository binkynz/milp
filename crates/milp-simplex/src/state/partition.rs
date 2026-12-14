//! Dual-feasible start by placing each boxed nonbasic at the bound its reduced-cost sign selects and XOR basis hash with one 64-bit key per variable.
//!
//! Applied on every box change of a nonbasic (load, activate, backtrack, prologue), exact because every variable is boxed by construction; `Fingerprint` XORs SplitMix64 keys per basic variable to detect simplex cycling over a window of bases.
//!
//! # References
//!
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.
//! - Achim Koberstein, Uwe H. Suhl (2007). Progress in the dual simplex method for large scale LP problems: practical dual phase I algorithms. Computational Optimization and Applications 37(1):49-65.
//! - Albert L. Zobrist (1970). A new hashing method with application for game playing. Technical Report 88, Computer Sciences Department, University of Wisconsin, Madison.

use crate::index::{self, Key as _};
use crate::model::column;
use crate::session::{self, snapshot};
use crate::sparse::{self, scattered};
use crate::state::domain::nonbasic;
use crate::state::{domain, price, primal};
use crate::{counter, factor, scale, slot};

pub(crate) struct SplitMix;

impl SplitMix {
    pub(crate) fn mix(value: u64) -> u64 {
        let mut z = value.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Status {
    Basic(slot::Position),
    Lower,
    Upper,
}

impl Status {
    // Compact one-byte side tag kept in lockstep with `status`: 0 basic, +1 lower, -1 upper.
    #[inline]
    pub(crate) const fn side_tag(self) -> i8 {
        match self {
            Status::Basic(_) => 0,
            Status::Lower => 1,
            Status::Upper => -1,
        }
    }
}

// The basic list, every variable's status, compact nonbasic structural list, and the basic set's
// fingerprint, kept in step: a basic status names the position that holds the variable.
#[derive(Debug)]
pub(crate) struct Partition {
    status: index::Vec<slot::Var, Status>,
    side: index::Vec<slot::Var, i8>,
    basic: index::Vec<slot::Position, slot::Var>,
    nonbasic_structurals: Vec<slot::Var>,
    nonbasic_pos: index::Vec<slot::Var, u32>,
    structurals: u32,
    upper_structurals: u32,
    fingerprint: Fingerprint,
}

impl PartialEq for Partition {
    fn eq(&self, other: &Partition) -> bool {
        self.status == other.status
            && self.side == other.side
            && self.basic == other.basic
            && self.structurals == other.structurals
            && self.upper_structurals == other.upper_structurals
            && self.fingerprint == other.fingerprint
    }
}

// A hash of the basic set: the XOR of a SplitMix64 key per basic variable, so a basis change
// updates it in O(1) and two bases with the same variables hash alike whatever their positions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Fingerprint(u64);

// Where each variable rests and the value that follows from it: a nonbasic sits on the bound
// its status names, and the basics move with every change to the nonbasics or to the basis.
pub(crate) struct Placement<'s> {
    domain: &'s mut domain::Domain,
    partition: &'s mut Partition,
    nonbasic: &'s mut nonbasic::Nonbasic,
    primal: &'s mut primal::Primal,
    price: &'s price::Price,
    moved: &'s mut primal::Moved,
}

impl Partition {
    const ABSENT: u32 = u32::MAX;

    // The entries a copy of the partition writes: each variable's status and side, each row's
    // basic, and the compact nonbasic structural tracking.
    pub(crate) fn footprint(&self) -> u64 {
        counter::copied([
            self.status.len(),
            self.side.len(),
            self.basic.len(),
            self.nonbasic_structurals.len(),
            self.nonbasic_pos.len(),
        ])
    }

    fn init_nonbasic_structurals(
        structurals: u32,
        status: &index::Vec<slot::Var, Status>,
    ) -> (Vec<slot::Var>, index::Vec<slot::Var, u32>) {
        let mut nonbasic_structurals = Vec::with_capacity(structurals as usize);
        let mut nonbasic_pos = index::Vec::new();
        nonbasic_pos.fill(structurals, Partition::ABSENT);
        for slot in 0..structurals {
            let var = slot::Var::from_slot(slot);
            if !matches!(status.get(var), Some(Status::Basic(_))) {
                let idx = u32::try_from(nonbasic_structurals.len()).unwrap_or(Partition::ABSENT);
                nonbasic_structurals.push(var);
                if let Some(pos) = nonbasic_pos.get_mut(var) {
                    *pos = idx;
                }
            }
        }
        (nonbasic_structurals, nonbasic_pos)
    }

    pub(crate) fn slack(structurals: u32, rows: u32) -> Partition {
        Partition::crash(structurals, rows, &[])
    }

    // Build an initial partition placing optional distinct valid structural variables from `placed`
    // in place of each row's logical, falling back to the logical column whenever empty or invalid.
    pub(crate) fn crash(structurals: u32, rows: u32, placed: &[Option<slot::Var>]) -> Partition {
        let total = structurals.saturating_add(rows);
        let mut status = index::Vec::new();
        status.fill(total, Status::Lower);
        let mut side = index::Vec::new();
        side.fill(total, 1_i8);
        let mut basic = index::Vec::new();

        for row in 0..rows {
            let logical = slot::Var::from_slot(structurals.saturating_add(row));
            let chosen = placed
                .get(row as usize)
                .copied()
                .flatten()
                .filter(|&var| {
                    var.slot() < structurals as usize
                        && status.get(var).copied() == Some(Status::Lower)
                })
                .unwrap_or(logical);
            let position = basic.push(chosen);
            if let Some(entry) = status.get_mut(chosen) {
                *entry = Status::Basic(position);
            }
            if let Some(tag) = side.get_mut(chosen) {
                *tag = 0;
            }
        }
        let fingerprint = Fingerprint::of(basic.values().iter().copied());
        let (nonbasic_structurals, nonbasic_pos) =
            Partition::init_nonbasic_structurals(structurals, &status);

        Partition {
            status,
            side,
            basic,
            nonbasic_structurals,
            nonbasic_pos,
            structurals,
            upper_structurals: 0,
            fingerprint,
        }
    }

    // The partition a snapshot describes, with its basics placed in variable order. Variables
    // beyond the snapshot are the logicals of rows appended after it, and are basic.
    pub(crate) fn restored(
        statuses: &snapshot::Packed,
        vars: u32,
        rows: u32,
    ) -> Result<Partition, session::InvariantError> {
        let missing = session::InvariantError {
            at: "partition::restored",
        };
        let mut status = index::Vec::new();
        let mut side = index::Vec::new();
        let mut basic = index::Vec::new();
        let appended = (statuses.count()..vars).map(|_| Some(snapshot::Status::Basic));

        let structurals = vars.saturating_sub(rows);
        let mut upper_structurals = 0_u32;
        for (slot, packed) in (0_u32..).zip(statuses.iter().chain(appended)) {
            let entry = match packed.ok_or(missing)? {
                snapshot::Status::Basic => Status::Basic(basic.push(slot::Var::from_slot(slot))),
                snapshot::Status::Lower => Status::Lower,
                snapshot::Status::Upper => {
                    upper_structurals =
                        upper_structurals.saturating_add(u32::from(slot < structurals));
                    Status::Upper
                }
            };
            side.push(entry.side_tag());
            status.push(entry);
        }

        if basic.count() != rows {
            return Err(missing);
        }
        let fingerprint = Fingerprint::of(basic.values().iter().copied());
        let (nonbasic_structurals, nonbasic_pos) =
            Partition::init_nonbasic_structurals(structurals, &status);
        Ok(Partition {
            status,
            side,
            basic,
            nonbasic_structurals,
            nonbasic_pos,
            structurals,
            upper_structurals,
            fingerprint,
        })
    }

    // A new row's logical, after every variable there is and basic in a new position after
    // every other.
    pub(crate) fn append(&mut self) {
        let var = slot::Var::from_slot(self.status.count());

        self.status.push(Status::Basic(self.basic.push(var)));
        self.side.push(0);
        self.fingerprint = self.fingerprint.toggled(var);
    }

    pub(crate) fn fingerprint(&self) -> Fingerprint {
        self.fingerprint
    }

    pub(crate) fn has_structurals(&self, structurals: u32) -> bool {
        self.basic
            .values()
            .iter()
            .any(|var| var.slot() < structurals as usize)
    }

    pub(crate) fn side_slice(&self) -> &[i8] {
        self.side.values()
    }

    pub(crate) fn nonbasic_structurals_slice(&self) -> &[slot::Var] {
        &self.nonbasic_structurals
    }

    pub(crate) fn structurals(&self) -> u32 {
        self.structurals
    }

    pub(crate) fn upper_structurals(&self) -> u32 {
        self.upper_structurals
    }

    pub(crate) fn status(&self, var: slot::Var) -> Result<Status, session::InvariantError> {
        self.status
            .get(var)
            .copied()
            .ok_or(session::InvariantError {
                at: "partition::status",
            })
    }

    pub(crate) fn is_basic(&self, var: slot::Var) -> Result<bool, session::InvariantError> {
        Ok(matches!(self.status(var)?, Status::Basic(_)))
    }

    pub(crate) fn basic_slice(&self) -> &[slot::Var] {
        self.basic.values()
    }

    pub(crate) fn basic_at(
        &self,
        position: slot::Position,
    ) -> Result<slot::Var, session::InvariantError> {
        self.basic
            .get(position)
            .copied()
            .ok_or(session::InvariantError {
                at: "partition::basic_at",
            })
    }

    pub(crate) fn vars(&self) -> u32 {
        self.status.count()
    }

    pub(crate) fn rows(&self) -> u32 {
        self.basic.count()
    }

    pub(crate) fn positions(&self) -> impl Iterator<Item = (slot::Position, slot::Var)> + '_ {
        self.basic.iter().map(|(position, &var)| (position, var))
    }

    pub(crate) fn statuses(&self) -> impl Iterator<Item = (slot::Var, Status)> + '_ {
        self.status.iter().map(|(var, &status)| (var, status))
    }

    // Moves a nonbasic to the other side; a basic variable changes only through `exchange`.
    pub(crate) fn rest(
        &mut self,
        var: slot::Var,
        side: Status,
    ) -> Result<(), session::InvariantError> {
        let status = self.status.get_mut(var).ok_or(session::InvariantError {
            at: "partition::rest",
        })?;

        match (*status, side) {
            (Status::Basic(_), _) | (_, Status::Basic(_)) => Err(session::InvariantError {
                at: "partition::rest on a basic",
            }),
            (old, new) => {
                *status = new;
                *self.side.get_mut(var).ok_or(session::InvariantError {
                    at: "partition::rest",
                })? = new.side_tag();
                self.adjust_upper(var, old, new);
                Ok(())
            }
        }
    }

    pub(crate) fn exchange(
        &mut self,
        position: slot::Position,
        entering: slot::Var,
        side: Status,
    ) -> Result<slot::Var, session::InvariantError> {
        let missing = session::InvariantError {
            at: "partition::exchange",
        };
        if matches!(side, Status::Basic(_)) || self.is_basic(entering)? {
            return Err(missing);
        }

        let slot = self.basic.get_mut(position).ok_or(missing)?;
        let leaving = std::mem::replace(slot, entering);
        let entering_old = *self.status.get(entering).ok_or(missing)?;
        *self.status.get_mut(leaving).ok_or(missing)? = side;
        *self.side.get_mut(leaving).ok_or(missing)? = side.side_tag();
        *self.status.get_mut(entering).ok_or(missing)? = Status::Basic(position);
        *self.side.get_mut(entering).ok_or(missing)? = 0;
        self.adjust_upper(leaving, Status::Basic(position), side);
        self.adjust_upper(entering, entering_old, Status::Basic(position));
        self.track_nonbasic(entering, false, true);
        self.track_nonbasic(leaving, true, false);
        self.fingerprint = self.fingerprint.toggled(leaving).toggled(entering);
        Ok(leaving)
    }

    // On a repaired factorisation the positions it lists already hold their logicals; their
    // statuses and the displaced variables' sides are the caller's to set through `displace`.
    pub(crate) fn factorise(
        &mut self,
        factor: &mut factor::Factor,
        matrix: &sparse::Lines<slot::Row, f64>,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<factor::Factorised, session::InvariantError> {
        factor.factorise_with_cancel(&mut self.basic, matrix, cancel)
    }

    pub(crate) fn displace(
        &mut self,
        position: slot::Position,
        displaced: slot::Var,
        side: Status,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: "partition::displace",
        };
        let logical = self.basic_at(position)?;
        let logical_old = *self.status.get(logical).ok_or(missing)?;
        let displaced_old = *self.status.get(displaced).ok_or(missing)?;

        *self.status.get_mut(logical).ok_or(missing)? = Status::Basic(position);
        *self.side.get_mut(logical).ok_or(missing)? = 0;
        *self.status.get_mut(displaced).ok_or(missing)? = side;
        *self.side.get_mut(displaced).ok_or(missing)? = side.side_tag();
        self.adjust_upper(logical, logical_old, Status::Basic(position));
        self.adjust_upper(displaced, displaced_old, side);
        self.track_nonbasic(logical, matches!(logical_old, Status::Basic(_)), true);
        self.track_nonbasic(displaced, matches!(displaced_old, Status::Basic(_)), false);
        self.fingerprint = self.fingerprint.toggled(displaced).toggled(logical);
        Ok(())
    }

    fn track_nonbasic(&mut self, var: slot::Var, was_basic: bool, is_basic: bool) {
        if var.slot() >= self.structurals as usize || was_basic == is_basic {
            return;
        }
        if !is_basic {
            if self.nonbasic_pos.get(var).copied() == Some(Partition::ABSENT) {
                let idx =
                    u32::try_from(self.nonbasic_structurals.len()).unwrap_or(Partition::ABSENT);
                self.nonbasic_structurals.push(var);
                if let Some(pos) = self.nonbasic_pos.get_mut(var) {
                    *pos = idx;
                }
            }
            return;
        }
        let Some(&pos) = self.nonbasic_pos.get(var) else {
            return;
        };
        if pos == Partition::ABSENT {
            return;
        }
        let Some(last) = self.nonbasic_structurals.pop() else {
            if let Some(slot) = self.nonbasic_pos.get_mut(var) {
                *slot = Partition::ABSENT;
            }
            return;
        };
        let pos_usize = pos as usize;
        if pos_usize < self.nonbasic_structurals.len()
            && let Some(dst) = self.nonbasic_structurals.get_mut(pos_usize)
        {
            *dst = last;
            if let Some(last_pos) = self.nonbasic_pos.get_mut(last) {
                *last_pos = pos;
            }
        }
        if let Some(slot) = self.nonbasic_pos.get_mut(var) {
            *slot = Partition::ABSENT;
        }
    }

    fn adjust_upper(&mut self, var: slot::Var, old: Status, new: Status) {
        if var.slot() < self.structurals as usize
            && (old == Status::Upper) != (new == Status::Upper)
        {
            self.upper_structurals = match new == Status::Upper {
                true => self.upper_structurals.saturating_add(1),
                false => self.upper_structurals.saturating_sub(1),
            };
        }
    }
}

// Field by field, so that copying into an existing value reuses its buffers.
impl Clone for Partition {
    fn clone(&self) -> Partition {
        Partition {
            status: self.status.clone(),
            side: self.side.clone(),
            basic: self.basic.clone(),
            nonbasic_structurals: self.nonbasic_structurals.clone(),
            nonbasic_pos: self.nonbasic_pos.clone(),
            structurals: self.structurals,
            upper_structurals: self.upper_structurals,
            fingerprint: self.fingerprint,
        }
    }

    fn clone_from(&mut self, source: &Partition) {
        self.status.clone_from(&source.status);
        self.side.clone_from(&source.side);
        self.basic.clone_from(&source.basic);
        self.nonbasic_structurals
            .clone_from(&source.nonbasic_structurals);
        self.nonbasic_pos.clone_from(&source.nonbasic_pos);
        self.structurals = source.structurals;
        self.upper_structurals = source.upper_structurals;
        self.fingerprint = source.fingerprint;
    }
}

impl Fingerprint {
    const SEED: u64 = 0xD1B5_4A32_D192_ED03;

    fn of(basics: impl Iterator<Item = slot::Var>) -> Fingerprint {
        basics.fold(Fingerprint::default(), Fingerprint::toggled)
    }

    // With the variable added to the basic set, or taken out of it.
    fn toggled(self, var: slot::Var) -> Fingerprint {
        Fingerprint(self.0 ^ Fingerprint::key(var))
    }

    fn key(var: slot::Var) -> u64 {
        SplitMix::mix(Fingerprint::SEED ^ var.slot() as u64)
    }
}

/// Target side and movement direction for one primal simplex basis exchange.
pub(crate) struct PrimalExchange {
    pub(crate) position: slot::Position,
    pub(crate) entering: slot::Var,
    pub(crate) side: Status,
    pub(crate) movement_sign: f64,
}

impl<'s> Placement<'s> {
    pub(super) fn new(
        domain: &'s mut domain::Domain,
        partition: &'s mut Partition,
        nonbasic: &'s mut nonbasic::Nonbasic,
        primal: &'s mut primal::Primal,
        price: &'s price::Price,
        moved: &'s mut primal::Moved,
    ) -> Placement<'s> {
        Placement {
            domain,
            partition,
            nonbasic,
            primal,
            price,
            moved,
        }
    }

    // A new box for one variable. A nonbasic whose box was or becomes fixed takes the side its
    // d_j selects: a fixed variable is dual feasible with either sign, so its side may be stale
    // the moment the box widens again. Its value follows the box; a basic keeps its value and,
    // if now outside, is left for the next solve to repair. Either way the change is recorded
    // for that solve.
    pub(crate) fn reshape(
        &mut self,
        var: slot::Var,
        bounds: column::Bounds,
        scaling: &scale::Scaling,
    ) -> Result<(), session::InvariantError> {
        let was_fixed = self.domain.fixed(var)?;
        self.domain.set(var, bounds, scaling.box_factor(var))?;

        let basic = self.partition.is_basic(var)?;
        if !basic && (was_fixed || bounds.is_fixed()) {
            let side = if self.price.reduced(var)? >= 0.0 {
                Status::Lower
            } else {
                Status::Upper
            };
            self.partition.rest(var, side)?;
        }

        if basic {
            self.moved.record_basic(var);
        } else {
            let (before, after) = self.settle_moving(var)?;
            self.moved.record_nonbasic(var, before, after);
        }
        Ok(())
    }

    // A whole new basis, as a snapshot describes it; the factor is the caller's to rebuild.
    pub(crate) fn restore(&mut self, partition: Partition) -> Result<(), session::InvariantError> {
        *self.partition = partition;
        self.nonbasic.refill(self.partition)?;
        self.moved.lose();
        self.settle_nonbasics()
    }

    pub(crate) fn settle_nonbasics(&mut self) -> Result<(), session::InvariantError> {
        for slot in 0..self.partition.vars() {
            self.settle(slot::Var::from_slot(slot))?;
        }
        Ok(())
    }

    /// Settles nonbasic variables onto `domain.rest(var, side)` while preserving interior values
    /// (such as `0.0`) already held on doubly-steered free variables.
    pub(crate) fn settle_nonbasics_preserving_free(
        &mut self,
    ) -> Result<(), session::InvariantError> {
        for slot in 0..self.partition.vars() {
            let var = slot::Var::from_slot(slot);
            if self.partition.is_basic(var)? {
                continue;
            }
            let current = self.primal.value(var)?;
            if self.domain.is_free_interior(var, current) {
                continue;
            }
            self.settle(var)?;
        }
        Ok(())
    }

    /// Updates `var`'s partition side (`Lower` or `Upper`) without overwriting its current primal
    /// value (used when moving an interior doubly-steered variable in its improving sign).
    pub(crate) fn set_side_preserving_value(
        &mut self,
        var: slot::Var,
        side: Status,
    ) -> Result<(), session::InvariantError> {
        self.partition.rest(var, side)
    }

    // Moves every non-fixed nonbasic whose d_j has the wrong sign beyond the tolerance to the
    // bound its sign selects; with every variable boxed this always restores dual feasibility.
    // x_B follows the recorded moves at the next update.
    pub(crate) fn flip_infeasible(
        &mut self,
        tolerance: f64,
    ) -> Result<u32, session::InvariantError> {
        let mut flipped: u32 = 0;

        for slot in 0..self.partition.vars() {
            if self.flip_if_infeasible(slot::Var::from_slot(slot), tolerance)? {
                flipped = flipped.saturating_add(1);
            }
        }
        Ok(flipped)
    }

    // Moves one non-fixed nonbasic to the bound its d_j selects if wrong-signed beyond the
    // tolerance; returns whether it flipped.
    pub(crate) fn flip_if_infeasible(
        &mut self,
        var: slot::Var,
        tolerance: f64,
    ) -> Result<bool, session::InvariantError> {
        if self.domain.fixed(var)? {
            return Ok(false);
        }

        let d = self.price.reduced(var)?;
        let side = match self.partition.status(var)? {
            Status::Lower if d < -tolerance => Status::Upper,
            Status::Upper if d > tolerance => Status::Lower,
            _ => return Ok(false),
        };
        self.partition.rest(var, side)?;
        let (before, after) = self.settle_moving(var)?;
        self.moved.record_nonbasic(var, before, after);
        Ok(true)
    }

    /// Flips nonbasic `var` to `side` using precomputed `column = B⁻¹ a_var`, preserving exact
    /// `Ax = b` without a second FTRAN.
    pub(crate) fn flip_primal(
        &mut self,
        var: slot::Var,
        column: &scattered::Scattered<slot::Position>,
        side: Status,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: "state::flip_primal",
        };
        let target = self.domain.rest(var, side)?.ok_or(missing)?;
        let step = target - self.primal.value(var)?;
        self.partition.rest(var, side)?;
        self.primal.set(var, target)?;
        if step != 0.0 {
            self.move_basics(column, step)?;
        }
        Ok(())
    }

    // Moves each nonbasic to its other bound, with `column` = B⁻¹ Σ a_j Δx_j over them solved
    // beforehand; returns how many moved.
    pub(crate) fn flip(
        &mut self,
        vars: &[slot::Var],
        column: &scattered::Scattered<slot::Position>,
    ) -> Result<u32, session::InvariantError> {
        for &var in vars {
            let side = match self.partition.status(var)? {
                Status::Lower => Status::Upper,
                Status::Upper => Status::Lower,
                Status::Basic(_) => {
                    return Err(session::InvariantError {
                        at: "state::flip on a basic",
                    });
                }
            };

            self.partition.rest(var, side)?;
            self.settle(var)?;
        }

        self.move_basics(column, 1.0)?;
        u32::try_from(vars.len()).map_err(|_| session::InvariantError { at: "state::flip" })
    }

    // The primal step of a basis change: with α_q = `column`, the basic at `position` moves
    // exactly onto `side`, the bound it violated, the other basics follow, and the entering
    // variable takes its place while the leaving one becomes nonbasic on that same side.
    pub(crate) fn pivot(
        &mut self,
        position: slot::Position,
        entering: slot::Var,
        column: &scattered::Scattered<slot::Position>,
        side: Status,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError { at: "state::pivot" };
        if self.partition.is_basic(entering)? {
            return Err(missing);
        }

        let leaving = self.partition.basic_at(position)?;
        let target = self.domain.rest(leaving, side)?.ok_or(missing)?;
        let alpha = column.value(position).ok_or(missing)?;
        let step = (self.primal.value(leaving)? - target) / alpha;

        self.move_basics(column, step)?;
        self.primal.add(entering, step)?;
        self.primal.set(leaving, target)?;
        self.partition.exchange(position, entering, side)?;
        self.nonbasic.exchange(entering, leaving)
    }

    /// Exchanges `exchange.entering` into `exchange.position` while clamping EXPAND overshoot
    /// against reversing `exchange.movement_sign`.
    pub(crate) fn pivot_primal(
        &mut self,
        exchange: PrimalExchange,
        column: &scattered::Scattered<slot::Position>,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: "state::pivot_primal",
        };
        if self.partition.is_basic(exchange.entering)? {
            return Err(missing);
        }

        let leaving = self.partition.basic_at(exchange.position)?;
        let target = self.domain.rest(leaving, exchange.side)?.ok_or(missing)?;
        let alpha = column.value(exchange.position).ok_or(missing)?;
        let raw_step = (self.primal.value(leaving)? - target) / alpha;
        let step = if raw_step * exchange.movement_sign >= 0.0 {
            raw_step
        } else {
            0.0
        };

        if step != 0.0 {
            self.move_basics(column, step)?;
            self.primal.add(exchange.entering, step)?;
        }
        self.primal.set(leaving, target)?;
        self.partition
            .exchange(exchange.position, exchange.entering, exchange.side)?;
        self.nonbasic.exchange(exchange.entering, leaving)
    }

    // x_B −= `column`, for B⁻¹ Σ a_j Δx_j over the moves just recorded.
    pub(crate) fn follow(
        &mut self,
        column: &scattered::Scattered<slot::Position>,
    ) -> Result<(), session::InvariantError> {
        self.move_basics(column, 1.0)
    }

    pub(crate) fn settle(&mut self, var: slot::Var) -> Result<(), session::InvariantError> {
        match self.domain.rest(var, self.partition.status(var)?)? {
            Some(value) => self.primal.set(var, value),
            None => Ok(()),
        }
    }

    pub(crate) fn rest(
        &mut self,
        var: slot::Var,
        side: Status,
    ) -> Result<(), session::InvariantError> {
        self.partition.rest(var, side)?;
        let (before, after) = self.settle_moving(var)?;
        self.moved.record_nonbasic(var, before, after);
        Ok(())
    }

    // x_B −= times · column, for a column indexed by basis position.
    fn move_basics(
        &mut self,
        column: &scattered::Scattered<slot::Position>,
        times: f64,
    ) -> Result<(), session::InvariantError> {
        for (position, value) in column.entries() {
            self.primal
                .add(self.partition.basic_at(position)?, -times * value)?;
        }
        Ok(())
    }

    // Settles the variable and returns its value before and after.
    fn settle_moving(&mut self, var: slot::Var) -> Result<(f64, f64), session::InvariantError> {
        let before = self.primal.value(var)?;

        self.settle(var)?;
        Ok((before, self.primal.value(var)?))
    }
}

/// Optional column restriction applied to pricing, nonbasic dual updates, and working-set sifting.
///
/// Selecting [`ColumnScope::WorkingSet`] provides both a `mask` (`O(1)` lookup by variable slot) and
/// the sorted active structural list `structurals`, allowing inner primal iterations, refactor dual
/// reloads, and weight resets to execute in `O(|W_k|)` time instead of scanning inactive columns.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum ColumnScope<'a> {
    /// Price, recompute, and update across every structural column and row logical variable.
    #[default]
    All,
    /// Restrict entering-candidate checks and nonbasic dual updates by variable bitmap `mask`
    /// (`slot >= structurals` logicals stay eligible if `mask.len() == structurals`).
    Mask(&'a [bool]),
    /// Restrict pricing and nonbasic dual updates to active structurals `structurals` (with
    /// membership mirrored in `mask`, and exact structural nonzero count `nonzeros`) plus all row
    /// logicals.
    WorkingSet {
        mask: &'a [bool],
        structurals: &'a [slot::Var],
        nonzeros: u64,
    },
}

impl<'a> ColumnScope<'a> {
    #[inline]
    pub(crate) fn from_mask(mask: Option<&'a [bool]>) -> ColumnScope<'a> {
        match mask {
            Some(slice) => ColumnScope::Mask(slice),
            None => ColumnScope::All,
        }
    }

    #[inline]
    pub(crate) fn is_restricted(self) -> bool {
        !matches!(self, ColumnScope::All)
    }

    #[inline]
    pub(crate) fn allows(self, var: slot::Var, structurals: u32) -> bool {
        match self {
            ColumnScope::All => true,
            ColumnScope::Mask(mask) | ColumnScope::WorkingSet { mask, .. } => {
                if var.slot() >= structurals as usize && mask.len() == structurals as usize {
                    return true;
                }
                mask.get(var.slot()).copied().unwrap_or(true)
            }
        }
    }

    #[inline]
    pub(crate) fn active_structurals(self) -> Option<&'a [slot::Var]> {
        match self {
            ColumnScope::WorkingSet { structurals, .. } => Some(structurals),
            ColumnScope::All | ColumnScope::Mask(_) => None,
        }
    }

    #[inline]
    pub(crate) fn candidate_len(self, total_vars: u32, structurals: u32) -> u32 {
        match self {
            ColumnScope::WorkingSet {
                structurals: active,
                ..
            } => {
                let logicals = total_vars.saturating_sub(structurals);
                u32::try_from(active.len())
                    .unwrap_or(u32::MAX)
                    .saturating_add(logicals)
            }
            ColumnScope::All | ColumnScope::Mask(_) => total_vars,
        }
    }

    #[inline]
    pub(crate) fn candidate_var(self, pos: u32, structurals: u32) -> Option<slot::Var> {
        match self {
            ColumnScope::WorkingSet {
                structurals: active,
                ..
            } => {
                let active_len = u32::try_from(active.len()).unwrap_or(u32::MAX);
                if pos < active_len {
                    active.get(pos as usize).copied()
                } else {
                    Some(slot::Var::from_slot(
                        structurals.saturating_add(pos.saturating_sub(active_len)),
                    ))
                }
            }
            ColumnScope::All | ColumnScope::Mask(_) => Some(slot::Var::from_slot(pos)),
        }
    }
}
