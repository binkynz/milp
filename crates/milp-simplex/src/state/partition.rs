//! Dual-feasible start by placing each boxed nonbasic at the bound its reduced-cost sign selects and XOR basis hash with one 64-bit key per variable.
//!
//! Applied on every box change of a nonbasic (load, activate, backtrack, prologue), exact because every variable is boxed by construction; `Fingerprint` XORs SplitMix64 keys per basic variable to detect simplex cycling over a window of bases.
//!
//! # References
//!
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.
//! - Achim Koberstein, Uwe H. Suhl (2007). Progress in the dual simplex method for large scale LP problems: practical dual phase I algorithms. Computational Optimization and Applications 37(1):49-65.
//! - Albert L. Zobrist (1970). A new hashing method with application for game playing. Technical Report 88, Computer Sciences Department, University of Wisconsin, Madison.

pub(crate) mod placement;
pub(crate) mod scope;

use std::hint::select_unpredictable;

use milp_core::index::{self, Key as _};

use crate::session::{self, snapshot};
use crate::sparse;
use crate::{counter, factor, slot};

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

#[derive(Clone, Copy)]
enum BasisChange {
    EnterBasic,
    LeaveBasic,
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
        // `slot` iterates `0..structurals` with `structurals: u32` and pushes at most once per
        // slot, so `next_idx <= slot < structurals <= u32::MAX == Partition::ABSENT`.
        const {
            assert!(Partition::ABSENT == u32::MAX);
        }
        // Which variables are basic follows no pattern a processor can predict, so every one is
        // written and only a nonbasic moves the end past it.
        let mut nonbasic_structurals = vec![slot::Var::from_slot(0); structurals as usize];
        let mut nonbasic_pos = index::Vec::with_capacity(structurals as usize);
        let mut next_idx = 0_u32;
        for slot in 0..structurals {
            let var = slot::Var::from_slot(slot);
            let nonbasic = !matches!(status.get(var), Some(Status::Basic(_)));
            if let Some(lane) = nonbasic_structurals.get_mut(next_idx as usize) {
                *lane = var;
            }
            nonbasic_pos.push(select_unpredictable(nonbasic, next_idx, Partition::ABSENT));
            next_idx = next_idx.saturating_add(u32::from(nonbasic));
        }
        nonbasic_structurals.truncate(next_idx as usize);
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
            at: &"partition::restored",
        };
        let mut status = index::Vec::with_capacity(vars as usize);
        let mut side = index::Vec::with_capacity(vars as usize);
        let mut basic = index::Vec::with_capacity(rows as usize);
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
                at: &"partition::status",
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
                at: &"partition::basic_at",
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
            at: &"partition::rest",
        })?;

        match (*status, side) {
            (Status::Basic(_), _) | (_, Status::Basic(_)) => Err(session::InvariantError {
                at: &"partition::rest on a basic",
            }),
            (old, new) => {
                *status = new;
                *self.side.get_mut(var).ok_or(session::InvariantError {
                    at: &"partition::rest",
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
            at: &"partition::exchange",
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
        self.update_nonbasic(entering, BasisChange::EnterBasic)?;
        self.update_nonbasic(leaving, BasisChange::LeaveBasic)?;
        self.fingerprint = self.fingerprint.toggled(leaving).toggled(entering);
        Ok(leaving)
    }

    // On a repaired factorisation the positions it lists already hold their logicals; their
    // statuses and the displaced variables' sides are the caller's to set through `displace`.
    pub(crate) fn factorise(
        &mut self,
        factor: &mut factor::Factor,
        matrix: &sparse::Lines<slot::Row, f64>,
        cancel: Option<&milp_core::clock::CancelToken>,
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
            at: &"partition::displace",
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
        if !matches!(logical_old, Status::Basic(_)) {
            self.update_nonbasic(logical, BasisChange::EnterBasic)?;
        }
        if matches!(displaced_old, Status::Basic(_)) {
            self.update_nonbasic(displaced, BasisChange::LeaveBasic)?;
        }
        self.fingerprint = self.fingerprint.toggled(displaced).toggled(logical);
        Ok(())
    }

    fn update_nonbasic(
        &mut self,
        var: slot::Var,
        change: BasisChange,
    ) -> Result<(), session::InvariantError> {
        if var.slot() >= self.structurals as usize {
            return Ok(());
        }
        match change {
            BasisChange::LeaveBasic => {
                if self.nonbasic_pos.get(var).copied() == Some(Partition::ABSENT) {
                    let idx = u32::try_from(self.nonbasic_structurals.len())
                        .ok()
                        .filter(|&i| i != Partition::ABSENT)
                        .ok_or(session::InvariantError {
                            at: &"partition::nonbasic_overflow",
                        })?;
                    self.nonbasic_structurals.push(var);
                    let pos = self
                        .nonbasic_pos
                        .get_mut(var)
                        .ok_or(session::InvariantError {
                            at: &"partition::nonbasic_pos",
                        })?;
                    *pos = idx;
                }
                Ok(())
            }
            BasisChange::EnterBasic => {
                let pos = *self.nonbasic_pos.get(var).ok_or(session::InvariantError {
                    at: &"partition::nonbasic_pos",
                })?;
                if pos == Partition::ABSENT {
                    return Ok(());
                }
                let pos_usize = pos as usize;
                if pos_usize >= self.nonbasic_structurals.len() {
                    return Err(session::InvariantError {
                        at: &"partition::nonbasic_pos",
                    });
                }
                let last = self
                    .nonbasic_structurals
                    .pop()
                    .ok_or(session::InvariantError {
                        at: &"partition::nonbasic_empty",
                    })?;
                if pos_usize < self.nonbasic_structurals.len() {
                    let dst = self.nonbasic_structurals.get_mut(pos_usize).ok_or(
                        session::InvariantError {
                            at: &"partition::nonbasic_swap",
                        },
                    )?;
                    *dst = last;
                    let last_pos =
                        self.nonbasic_pos
                            .get_mut(last)
                            .ok_or(session::InvariantError {
                                at: &"partition::nonbasic_last_pos",
                            })?;
                    *last_pos = pos;
                }
                let slot = self
                    .nonbasic_pos
                    .get_mut(var)
                    .ok_or(session::InvariantError {
                        at: &"partition::nonbasic_clear",
                    })?;
                *slot = Partition::ABSENT;
                Ok(())
            }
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
