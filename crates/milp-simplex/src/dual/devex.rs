//! Dual Devex reference weights, reference framework, and adaptive DSE/Devex switching.
//!
//! Exact DSE weights are reinterpreted as Devex weights over the logicals framework when switching;
//! a framework restart writes only variables that changed places (reset factor 16 by measurement).
//! Adaptive switching uses empirical `tau` FTRAN cost share (`tau_work >= 75% * work` with
//! `tau_nnz > rest_nnz` and `tau_work >= 2 * rows * pivots`) alongside dense-fill qualification
//! without matrix shape walls, and recalls exact DSE only when both Devex non-degenerate pivot
//! rate and progress per work unit collapse.
//!
//! # References
//!
//! - Paula M. J. Harris (1973). Pivot selection methods of the Devex LP code. Mathematical Programming 5(1):1-28.
//! - John J. Forrest, Donald Goldfarb (1992). Steepest-edge simplex algorithms for linear programming. Mathematical Programming 57(1-3):341-374.
//! - István Maros (2003). Computational Techniques of the Simplex Method. International Series in Operations Research & Management Science 61. Kluwer, Boston.
//! - Achim Koberstein (2008). Progress in the dual simplex algorithm for solving large scale LP problems. Computational Optimization and Applications 41(2):185-204.

use milp_core::index::{self, Key as _};

use crate::dual::devex_weight as weight;
use crate::dual::pricing;
use crate::sparse::scattered;
use crate::state::partition;
use crate::{session, slot};

// Which kind of weight pivots keep, and, for Devex weights, the framework they are measured in.
// Exact steepest-edge weights are Devex weights over the logicals; any others are measured in a
// framework started afresh at the next check.
#[derive(Debug, PartialEq)]
pub(crate) struct Devex {
    mode: pricing::Mode,
    framework: Framework,
    structurals: u32,
}

impl Devex {
    pub(crate) fn new(mode: pricing::Mode, structurals: u32) -> Devex {
        Devex {
            mode,
            framework: Framework::new(),
            structurals,
        }
    }

    pub(crate) fn mode(&self) -> pricing::Mode {
        self.mode
    }

    pub(crate) fn switch(
        &mut self,
        mode: pricing::Mode,
        provenance: weight::Provenance,
        rows: u32,
    ) {
        self.mode = mode;
        self.adopt(provenance, rows);
    }

    // Weights loaded or switched to: exact ones are measured in the logicals, any others in no
    // framework until the next check starts one.
    pub(crate) fn adopt(&mut self, provenance: weight::Provenance, rows: u32) {
        if self.mode != pricing::Mode::Devex {
            return;
        }
        match provenance {
            weight::Provenance::Exact => self.framework.logicals(self.structurals, rows),
            weight::Provenance::Unweighed | weight::Provenance::Reference => {
                self.framework.lose();
            }
        }
    }

    // The leaving row's weight against the value its framework gives it from the priced row.
    // One off by more than `factor` either way, or a stale framework, starts a framework from
    // the basis of the moment, in which every weight is 1.
    pub(crate) fn check(
        &mut self,
        (weight, leaving): (f64, slot::Var),
        partition: &partition::Partition,
        row: &scattered::Scattered<slot::Var>,
        (factor, rows): (f64, u32),
    ) -> Result<Check, session::InvariantError> {
        let read = if self.framework.is_stale() {
            0
        } else {
            let (reference, read) = self.framework.reference(leaving, row)?;
            let read = u64::try_from(read).unwrap_or(u64::MAX);
            if weight <= factor * reference && reference <= factor * weight {
                return Ok(Check::Fits { read });
            }
            read
        };
        let written = self
            .framework
            .start(partition, self.structurals.saturating_add(rows))?;
        Ok(Check::Restarted { read, written })
    }

    // `leaving` gave its place to `entering` at a pivot.
    pub(crate) fn exchanged(
        &mut self,
        leaving: slot::Var,
        entering: slot::Var,
    ) -> Result<(), session::InvariantError> {
        if self.mode != pricing::Mode::Devex {
            return Ok(());
        }
        self.framework.exchange(leaving, entering)
    }

    // The basis changed other than by a pivot.
    pub(crate) fn lose(&mut self) {
        self.framework.lose();
    }

    pub(crate) fn append(&mut self) {
        self.framework.append();
    }
}

// Field by field, so that copying into an existing value reuses its buffers.
impl Clone for Devex {
    fn clone(&self) -> Devex {
        Devex {
            mode: self.mode,
            framework: self.framework.clone(),
            structurals: self.structurals,
        }
    }

    fn clone_from(&mut self, source: &Devex) {
        self.mode = source.mode;
        self.framework.clone_from(&source.framework);
        self.structurals = source.structurals;
    }
}

// What checking the leaving row's weight against its framework found, and the entries read: a
// weight within the set factor, or a framework started afresh, which the weights follow by
// starting every weight at 1, with the entries that start wrote.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Check {
    Fits { read: u64 },
    Restarted { read: u64, written: u64 },
}

impl Check {
    pub(crate) fn read(self) -> u64 {
        match self {
            Check::Fits { read } | Check::Restarted { read, .. } => read,
        }
    }
}

// The reference framework Devex weights are measured in: a set of variables. The weight of a
// basic position estimates the squared norm of its tableau row over the framework's members, so
// a framework started from the basis of the moment makes every weight 1. Steepest-edge weights
// are the same estimate over the logicals, since ρ_i is the tableau row over the logical columns
// and a basic logical's entry in it is 0 or ±1; exact ones make that framework the right one.
// The members that may be nonbasic are listed, so that a check reads the shorter of that list
// and the pivot row, and so are the variables that entered the basis from outside, so that a new
// framework started after one started from a basis rewrites only those two lists. The set is
// kept only while Devex weights are in use, and a stale one is replaced at the next check by one
// written whole.
#[derive(Debug, PartialEq)]
struct Framework {
    members: index::Vec<slot::Var, Membership>,
    departed: Vec<slot::Var>,
    entered: Vec<slot::Var>,
    state: State,
}

impl Framework {
    fn new() -> Framework {
        Framework {
            members: index::Vec::new(),
            departed: Vec::new(),
            entered: Vec::new(),
            state: State::Stale,
        }
    }

    fn is_stale(&self) -> bool {
        self.state == State::Stale
    }

    // The weights no longer fit the set they were measured in, or the basis changed other than
    // by a pivot.
    fn lose(&mut self) {
        self.state = State::Stale;
    }

    // Every logical, the framework exact steepest-edge weights are measured in; each is listed,
    // basic or not. The basic structurals are outside it and unlisted, so the next start writes
    // the whole set.
    fn logicals(&mut self, structurals: u32, rows: u32) {
        let variables = structurals.saturating_add(rows);
        self.members.fill(variables, Membership::Outside);
        self.departed.clear();
        self.entered.clear();
        for (slot, member) in (0_u32..).zip(self.members.values_mut()) {
            if slot >= structurals {
                *member = Membership::Departed;
                self.departed.push(slot::Var::from_slot(slot));
            }
        }
        self.state = State::Logicals;
    }

    // The basic variables of the moment, in which every weight is 1. Returns the entries
    // written. Since a start from a basis only the listed variables can have changed places, so
    // a framework started that way rewrites those alone.
    fn start(
        &mut self,
        partition: &partition::Partition,
        variables: u32,
    ) -> Result<u64, session::InvariantError> {
        if self.state == State::Started && self.members.count() == variables {
            let written = self.restart(partition)?;
            #[cfg(debug_assertions)]
            for (var, &member) in self.members.iter() {
                let basic = partition.is_basic(var)?;
                if (member == Membership::Basic) != basic || (member == Membership::Departed) {
                    return Err(session::InvariantError {
                        at: &"framework::start restarted",
                    });
                }
            }
            return Ok(written);
        }
        self.members.fill(variables, Membership::Outside);
        self.departed.clear();
        self.entered.clear();
        let mut written = u64::from(variables);
        for (_, var) in partition.positions() {
            *self.members.get_mut(var).ok_or(session::InvariantError {
                at: &"framework::start",
            })? = Membership::Basic;
            written = written.saturating_add(1);
        }
        self.state = State::Started;
        Ok(written)
    }

    fn restart(
        &mut self,
        partition: &partition::Partition,
    ) -> Result<u64, session::InvariantError> {
        let missing = session::InvariantError {
            at: &"framework::restart",
        };
        let written = self.departed.len().saturating_add(self.entered.len());
        for var in self.departed.drain(..).chain(self.entered.drain(..)) {
            *self.members.get_mut(var).ok_or(missing)? = if partition.is_basic(var)? {
                Membership::Basic
            } else {
                Membership::Outside
            };
        }
        Ok(u64::try_from(written).unwrap_or(u64::MAX))
    }

    // `leaving` left the basis at a pivot and `entering` took its place.
    fn exchange(
        &mut self,
        leaving: slot::Var,
        entering: slot::Var,
    ) -> Result<(), session::InvariantError> {
        if self.state == State::Stale {
            return Ok(());
        }
        let missing = session::InvariantError {
            at: &"framework::exchange",
        };
        let member = self.members.get_mut(leaving).ok_or(missing)?;
        if *member == Membership::Basic {
            *member = Membership::Departed;
            self.departed.push(leaving);
        }
        if *self.members.get(entering).ok_or(missing)? == Membership::Outside {
            self.entered.push(entering);
        }
        Ok(())
    }

    // A new logical, basic in a new position: a member, as it would be in a framework started
    // now.
    fn append(&mut self) {
        if self.members.count() > 0 {
            let _ = self.members.push(Membership::Basic);
        }
    }

    // The leaving row's weight as the framework defines it, and the entries read: the squares
    // of the pivot row's entries at the members, and 1 if the leaving variable is a member. The
    // pivot row holds the nonbasics alone, each of which is outside or listed, so either the
    // list or the row is read, whichever is shorter; a listed variable that is basic again
    // reads as zero.
    fn reference(
        &self,
        leaving: slot::Var,
        row: &scattered::Scattered<slot::Var>,
    ) -> Result<(f64, usize), session::InvariantError> {
        let missing = session::InvariantError {
            at: &"framework::reference",
        };
        let outside = |var| -> Result<bool, session::InvariantError> {
            Ok(*self.members.get(var).ok_or(missing)? == Membership::Outside)
        };
        let mut reference = if outside(leaving)? { 0.0 } else { 1.0 };

        if self.departed.len() < row.count() {
            for &var in &self.departed {
                let alpha = row.value(var).ok_or(missing)?;
                reference += alpha * alpha;
            }
            return Ok((reference, self.departed.len()));
        }
        if row.tracking() == scattered::Index::Lost {
            for (slot, &alpha) in (0_u32..).zip(row.values()) {
                if alpha != 0.0 && !outside(slot::Var::from_slot(slot))? {
                    reference += alpha * alpha;
                }
            }
            return Ok((reference, row.count()));
        }
        for (var, alpha) in row.entries() {
            if !outside(var)? {
                reference += alpha * alpha;
            }
        }
        Ok((reference, row.count()))
    }
}

// Field by field, so that copying into an existing value reuses its buffers.
impl Clone for Framework {
    fn clone(&self) -> Framework {
        Framework {
            members: self.members.clone(),
            departed: self.departed.clone(),
            entered: self.entered.clone(),
            state: self.state,
        }
    }

    fn clone_from(&mut self, source: &Framework) {
        self.members.clone_from(&source.members);
        self.departed.clone_from(&source.departed);
        self.entered.clone_from(&source.entered);
        self.state = source.state;
    }
}

// A variable's place in a Devex framework: outside it, a member basic since the framework
// started, or a member that may have left the basis since, which the framework lists.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Membership {
    #[default]
    Outside,
    Basic,
    Departed,
}

// How a framework was last written, which decides how the next start writes it. A stale one no
// longer fits the weights. The logicals framework leaves the structurals basic at the time
// outside and unlisted, so a start after it writes the whole set. A framework started from a
// basis lists every variable that changed places since, so a start after it rewrites those
// alone.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum State {
    #[default]
    Stale,
    Logicals,
    Started,
}

#[cfg(test)]
mod tests {
    use milp_core::index::Key as _;

    use super as devex;
    use crate::slot;
    use crate::sparse::scattered;
    use crate::state::partition;

    // Two structurals and two logicals; ρ_r over the logicals is what exact weights measure.
    fn row(entries: &[(u32, f64)]) -> scattered::Scattered<slot::Var> {
        let mut row = scattered::Scattered::new(4);
        for &(slot, value) in entries {
            row.add(slot::Var::from_slot(slot), value, scattered::Mode::Sparse)
                .unwrap();
        }
        row
    }

    // Over the logicals the framework's value is ‖ρ_r‖²: the logicals' entries of the pivot row
    // squared, and 1 for a logical leaving. Read through the list of members or through the row,
    // whichever is shorter, it is the same.
    #[test]
    fn the_logicals_framework_gives_the_steepest_edge_norm_by_list_or_by_row() {
        let mut framework = devex::Framework::new();
        framework.logicals(2, 2);
        assert!(!framework.is_stale());

        let long = row(&[(0, 3.0), (1, 5.0), (2, 2.0)]);
        let (reference, read) = framework.reference(slot::Var::from_slot(1), &long).unwrap();
        assert_eq!((reference, read), (4.0, 2));

        let short = row(&[(3, 2.0)]);
        let (reference, read) = framework
            .reference(slot::Var::from_slot(2), &short)
            .unwrap();
        assert_eq!((reference, read), (5.0, 1));
    }

    #[test]
    fn a_lost_framework_is_stale_and_ignores_exchanges() {
        let mut framework = devex::Framework::new();
        assert!(framework.is_stale());
        framework
            .exchange(slot::Var::from_slot(0), slot::Var::from_slot(1))
            .unwrap();
        framework.logicals(2, 2);
        framework.lose();
        assert!(framework.is_stale());
    }

    // The logicals framework leaves a basic structural outside and unlisted, so the start after it
    // writes the whole set: every basic variable, the structural among them, is a member.
    #[test]
    fn a_start_after_the_logicals_framework_makes_every_basic_variable_a_member() {
        let mut partition = partition::Partition::slack(2, 2);
        partition
            .exchange(
                slot::Position::from_slot(0),
                slot::Var::from_slot(0),
                partition::Status::Lower,
            )
            .unwrap();
        let mut framework = devex::Framework::new();
        framework.logicals(2, 2);
        let written = framework.start(&partition, 4).unwrap();

        assert_eq!(written, 6);
        for (var, &member) in framework.members.iter() {
            let basic = partition.is_basic(var).unwrap();
            assert_eq!(member == devex::Membership::Basic, basic, "{var:?}");
        }
        let (reference, _) = framework
            .reference(slot::Var::from_slot(0), &row(&[(2, 3.0)]))
            .unwrap();
        assert_eq!(reference, 1.0);
    }
}
