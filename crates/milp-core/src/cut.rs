//! Validated integer cutting planes and steering geometry measures.
//!
//! # References
//!
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.
//! - F. Wesselmann, U. H. Suhl (2012). Implementing cutting plane management and selection techniques. Technical report, University of Paderborn. Optimization Online 2012/12/3714.

pub mod base;
pub mod cglp;
pub mod conflict;
pub mod context;
pub mod exact;
pub mod families;
pub mod gomory;
pub mod local;
pub mod node;
pub mod pool;
#[cfg(feature = "testing")]
#[cfg_attr(docsrs, doc(cfg(feature = "testing")))]
pub mod record;
pub mod round;
pub mod scheduler;
pub mod separation;
pub mod settings;
pub mod stating;

pub(crate) mod clique;
pub(crate) mod elimination;
#[cfg(test)]
pub(crate) mod fixture;
pub(crate) mod flow;
pub(crate) mod implied;
pub(crate) mod knapsack;
pub(crate) mod mir;
pub(crate) mod parity;
pub(crate) mod strong_cg;
pub(crate) mod unimodular;
pub(crate) mod zerohalf;

use std::fmt;

use milp_simplex::term;

use crate::lp::{column, vertex};
use crate::space::lazy;

/// A valid integer inequality `Σ a·x ≤ upper` over node LP columns within simplex engine limits.
///
/// Carries the [`Family`] that derived it and its internal [`pool::Proof`]; only this
/// crate's exact derivations construct instances.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cut {
    terms: Vec<(column::Id, i64)>,
    upper: i64,
    family: Family,
    proof: pool::Proof,
}

impl Cut {
    /// Returns the nonzero `(column, coefficient)` terms in canonical column order.
    pub fn terms(&self) -> &[(column::Id, i64)] {
        &self.terms
    }

    /// Returns the integer right-hand side `upper` of `Σ a·x ≤ upper`.
    pub fn upper(&self) -> i64 {
        self.upper
    }

    /// Returns the separator family that derived this cut.
    pub fn family(&self) -> Family {
        self.family
    }

    /// Converts the cut's terms into validated simplex engine [`term::Terms`].
    ///
    /// Fails with [`term::Error`] if any term violates engine term validation.
    pub fn engine_terms(&self) -> Result<term::Terms, term::Error> {
        term::Terms::from_values(self.terms.iter().map(|(id, value)| (id.column(), *value)))
    }

    /// Evaluates the floating-point activity `Σ a·x` at `point` for steering.
    pub fn activity(&self, point: &vertex::Vertex) -> f64 {
        self.terms
            .iter()
            .map(|(id, value)| *value as f64 * point.value(*id))
            .sum()
    }

    /// Computes the Euclidean efficacy `(activity(point) - upper) / ‖a‖₂` for steering.
    pub fn efficacy(&self, point: &vertex::Vertex) -> f64 {
        (self.activity(point) - self.upper as f64) / self.norm()
    }

    /// Computes the cosine `|a·b| / (‖a‖₂ · ‖b‖₂)` between this cut's normal and `other`'s.
    pub fn parallelism(&self, other: &Cut) -> f64 {
        let mut theirs = other.terms.iter().peekable();
        let dot: f64 = self
            .terms
            .iter()
            .map(|(id, value)| {
                while theirs.next_if(|(other, _)| other < id).is_some() {}
                match theirs.next_if(|(other, _)| other == id) {
                    Some((_, other)) => *value as f64 * *other as f64,
                    None => 0.0,
                }
            })
            .sum();

        dot.abs() / (self.norm() * other.norm())
    }

    // Terms in column order.
    pub(crate) fn new(
        terms: Vec<(column::Id, i64)>,
        upper: i64,
        family: Family,
        proof: pool::Proof,
    ) -> Cut {
        Cut {
            terms,
            upper,
            family,
            proof,
        }
    }

    // The same row with the whole derivation it came from as its proof.
    pub(crate) fn proven(self, proof: pool::Proof) -> Cut {
        Cut { proof, ..self }
    }

    pub(crate) fn proof(&self) -> &pool::Proof {
        &self.proof
    }

    fn norm(&self) -> f64 {
        self.terms
            .iter()
            .map(|(_, value)| (*value as f64).powi(2))
            .sum::<f64>()
            .sqrt()
            .max(f64::MIN_POSITIVE)
    }
}

/// Cut counts appended by family, plus total rounds and slack cuts dropped.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Cuts {
    knapsack: u64,
    mir: u64,
    clique: u64,
    zerohalf: u64,
    flow: u64,
    strong_cg: u64,
    gomory: u64,
    implied: u64,
    rounds: u64,
    slack: u64,
}

impl Cuts {
    /// Knapsack cover cuts appended.
    pub fn knapsack(&self) -> u64 {
        self.knapsack
    }

    /// Mixed-integer rounding cuts appended.
    pub fn mir(&self) -> u64 {
        self.mir
    }

    /// Clique cuts appended.
    pub fn clique(&self) -> u64 {
        self.clique
    }

    /// `{0, 1/2}` Chvatal-Gomory cuts appended.
    pub fn zerohalf(&self) -> u64 {
        self.zerohalf
    }

    /// Lifted simple generalized flow cover cuts appended.
    pub fn flow(&self) -> u64 {
        self.flow
    }

    /// Strong Chvatal-Gomory cuts appended.
    pub fn strong_cg(&self) -> u64 {
        self.strong_cg
    }

    /// Gomory mixed-integer tableau cuts appended.
    pub fn gomory(&self) -> u64 {
        self.gomory
    }

    /// Implied-bound cuts appended.
    pub fn implied(&self) -> u64 {
        self.implied
    }

    /// Cut-loop rounds executed.
    pub fn rounds(&self) -> u64 {
        self.rounds
    }

    /// Appended cuts that remained slack across their trailing rounds.
    pub fn slack(&self) -> u64 {
        self.slack
    }

    /// Returns the number of cuts appended from `family`.
    pub fn of(&self, family: Family) -> u64 {
        match family {
            Family::Knapsack => self.knapsack,
            Family::Mir => self.mir,
            Family::Clique => self.clique,
            Family::ZeroHalf => self.zerohalf,
            Family::Flow => self.flow,
            Family::StrongCg => self.strong_cg,
            Family::Gomory => self.gomory,
            Family::Implied => self.implied,
        }
    }

    /// Returns the saturating total of cuts appended across all families.
    pub fn total(&self) -> u64 {
        self.knapsack
            .saturating_add(self.mir)
            .saturating_add(self.clique)
            .saturating_add(self.zerohalf)
            .saturating_add(self.flow)
            .saturating_add(self.strong_cg)
            .saturating_add(self.gomory)
            .saturating_add(self.implied)
    }

    /// Returns a copy with `family`'s cut count incremented by one.
    pub fn appended(self, family: Family) -> Cuts {
        match family {
            Family::Knapsack => Cuts {
                knapsack: self.knapsack.saturating_add(1),
                ..self
            },
            Family::Mir => Cuts {
                mir: self.mir.saturating_add(1),
                ..self
            },
            Family::Clique => Cuts {
                clique: self.clique.saturating_add(1),
                ..self
            },
            Family::ZeroHalf => Cuts {
                zerohalf: self.zerohalf.saturating_add(1),
                ..self
            },
            Family::Flow => Cuts {
                flow: self.flow.saturating_add(1),
                ..self
            },
            Family::StrongCg => Cuts {
                strong_cg: self.strong_cg.saturating_add(1),
                ..self
            },
            Family::Gomory => Cuts {
                gomory: self.gomory.saturating_add(1),
                ..self
            },
            Family::Implied => Cuts {
                implied: self.implied.saturating_add(1),
                ..self
            },
        }
    }

    /// Returns a copy adding `rounds` and `slack` totals from a finished cut loop.
    pub fn ended(self, rounds: u64, slack: u64) -> Cuts {
        Cuts {
            rounds: self.rounds.saturating_add(rounds),
            slack: self.slack.saturating_add(slack),
            ..self
        }
    }

    /// Saturatingly sums two cut counter summaries.
    #[expect(
        clippy::should_implement_trait,
        reason = "it saturates, which an `Add` impl would hide"
    )]
    pub fn add(self, other: Cuts) -> Cuts {
        Cuts {
            knapsack: self.knapsack.saturating_add(other.knapsack),
            mir: self.mir.saturating_add(other.mir),
            clique: self.clique.saturating_add(other.clique),
            zerohalf: self.zerohalf.saturating_add(other.zerohalf),
            flow: self.flow.saturating_add(other.flow),
            strong_cg: self.strong_cg.saturating_add(other.strong_cg),
            gomory: self.gomory.saturating_add(other.gomory),
            implied: self.implied.saturating_add(other.implied),
            rounds: self.rounds.saturating_add(other.rounds),
            slack: self.slack.saturating_add(other.slack),
        }
    }
}

// The derived form, with `flow`, `gomory`, and `implied` shown only once that family appended a
// cut: a caller's text of a solve's counters, which it may compare across builds, stays as it was
// for every solve that does not run the family.
impl fmt::Debug for Cuts {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut shown = formatter.debug_struct("Cuts");
        shown
            .field("knapsack", &self.knapsack)
            .field("mir", &self.mir)
            .field("clique", &self.clique)
            .field("zerohalf", &self.zerohalf);
        if self.flow != 0 {
            shown.field("flow", &self.flow);
        }
        if self.strong_cg != 0 {
            shown.field("strong_cg", &self.strong_cg);
        }
        if self.gomory != 0 {
            shown.field("gomory", &self.gomory);
        }
        if self.implied != 0 {
            shown.field("implied", &self.implied);
        }

        shown
            .field("rounds", &self.rounds)
            .field("slack", &self.slack)
            .finish()
    }
}

/// Dense, monotonically assigned reference to a learned conflict row in the cut pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ConflictRef(u32);

impl ConflictRef {
    /// Creates a conflict reference from a commit sequence number.
    pub fn new(sequence: u32) -> ConflictRef {
        ConflictRef(sequence)
    }

    /// Returns the raw sequence number.
    pub fn get(self) -> u32 {
        self.0
    }

    /// Returns the slot index as `usize`.
    pub fn slot(self) -> usize {
        usize::try_from(self.0).unwrap_or(usize::MAX)
    }
}

/// Cutting-plane separator family in canonical root-loop execution order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Family {
    /// Lifted knapsack cover cuts.
    Knapsack,
    /// Mixed-integer rounding cuts.
    Mir,
    /// Conflict-graph clique cuts.
    Clique,
    /// `{0, 1/2}` Chvatal-Gomory cuts.
    ZeroHalf,
    /// Lifted simple generalized flow cover cuts.
    Flow,
    /// Strong Chvatal-Gomory cuts.
    StrongCg,
    /// Gomory mixed-integer tableau cuts.
    Gomory,
    /// Implied-bound cuts.
    Implied,
}

impl Family {
    /// All eight cut families in canonical order.
    pub const ALL: [Family; 8] = [
        Family::Knapsack,
        Family::Mir,
        Family::Clique,
        Family::ZeroHalf,
        Family::Flow,
        Family::StrongCg,
        Family::Gomory,
        Family::Implied,
    ];

    /// The four default-enabled standard cut families.
    pub const STANDARD: [Family; 4] = [
        Family::Knapsack,
        Family::Mir,
        Family::Clique,
        Family::ZeroHalf,
    ];

    /// First family run in a standard cut round.
    pub const FIRST: Family = Family::Knapsack;

    /// Returns the canonical lowercase name of this cut family.
    pub fn name(self) -> &'static str {
        match self {
            Family::Knapsack => "knapsack",
            Family::Mir => "mir",
            Family::Clique => "clique",
            Family::ZeroHalf => "zerohalf",
            Family::Flow => "flow",
            Family::StrongCg => "strong_cg",
            Family::Gomory => "gomory",
            Family::Implied => "implied",
        }
    }
}

/// Semantic origin of a row stored in the cut pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CutKind {
    /// Valid inequality implied by existing rows and integrality.
    Cut,
    /// Model constraint separated on demand by a lazy family.
    Lazy(lazy::Id),
    /// Learned conflict row derived from a closing proof.
    Conflict,
}

/// Dense, monotonically assigned reference to a node-local cut record.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LocalRef(u32);

impl LocalRef {
    /// Creates a local cut reference from a store sequence number.
    pub fn new(sequence: u32) -> LocalRef {
        LocalRef(sequence)
    }

    /// Returns the raw sequence number.
    pub fn get(self) -> u32 {
        self.0
    }

    /// Returns the slot index as `usize`.
    pub fn slot(self) -> usize {
        usize::try_from(self.0).unwrap_or(usize::MAX)
    }
}

/// Dense, monotonically assigned reference to a global or level-scoped cut-pool record.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PoolRef(u32);

impl PoolRef {
    /// Creates a pool reference from a commit sequence number.
    pub fn new(sequence: u32) -> PoolRef {
        PoolRef(sequence)
    }

    /// Returns the raw sequence number.
    pub fn get(self) -> u32 {
        self.0
    }

    /// Returns the slot index as `usize`.
    pub fn slot(self) -> usize {
        usize::try_from(self.0).unwrap_or(usize::MAX)
    }
}

/// Unified reference to a derived row record across the pool, local store, and conflict section.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RowRef {
    /// Global or level-scoped cut-pool row.
    Pool(PoolRef),
    /// Subtree-local cut row.
    Local(LocalRef),
    /// Conflict-learned row (propagated only, never loaded into the LP).
    Conflict(ConflictRef),
}

impl RowRef {
    /// Extracts the [`PoolRef`] if this is a pool row.
    pub fn pool(self) -> Option<PoolRef> {
        match self {
            RowRef::Pool(at) => Some(at),
            RowRef::Local(_) | RowRef::Conflict(_) => None,
        }
    }

    /// Extracts the [`LocalRef`] if this is a local row.
    pub fn local(self) -> Option<LocalRef> {
        match self {
            RowRef::Pool(_) | RowRef::Conflict(_) => None,
            RowRef::Local(at) => Some(at),
        }
    }

    /// Extracts the [`ConflictRef`] if this is a conflict row.
    pub fn conflict(self) -> Option<ConflictRef> {
        match self {
            RowRef::Pool(_) | RowRef::Local(_) => None,
            RowRef::Conflict(at) => Some(at),
        }
    }
}
