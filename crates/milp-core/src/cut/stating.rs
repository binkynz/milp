//! Translation of cut derivations and validity scopes for proof certificate sinks.

use milp_simplex::bound;

use crate::certificate;
use crate::certificate::derivation;
use crate::cut::{self, pool};
use crate::lp::{self, stating};
use crate::space::{node, validity};

/// Read-only adapter that states a node LP's cuts and validity scopes for a proof writer.
#[derive(Clone, Copy)]
pub struct Stating<'a> {
    lp: &'a lp::NodeLp,
}

impl<'a> Stating<'a> {
    /// Creates a stating view over `lp`.
    pub fn new(lp: &'a lp::NodeLp) -> Stating<'a> {
        Stating { lp }
    }

    /// Resolves the tree lineage and premise steps where a row holding in `validity` was derived.
    ///
    /// Returns `None` if `validity` names a node not on the LP's current lineage.
    pub fn place(&self, validity: validity::Validity) -> Option<Place> {
        let depth = match validity.region() {
            validity::Region::Global => None,
            validity::Region::Below(node) => Some(self.lp.lineage().depth(node)?),
        };
        let lineage: Vec<node::NodeId> = match depth {
            None => Vec::new(),
            Some(depth) => self
                .lp
                .lineage()
                .ids()
                .take(depth.saturating_add(1))
                .collect(),
        };
        let deepest = depth.map_or(0, |depth| u32::try_from(depth).unwrap_or(u32::MAX));
        let steps = stating::Stating::steps(self.lp)
            .into_iter()
            .filter(|step| step.depth() <= deepest)
            .collect();

        Some(Place { lineage, steps })
    }

    // A cut's derivation, where its proof states one: a tableau cut's split.
    pub(crate) fn cut(&self, cut: &cut::Cut) -> Option<derivation::Derivation> {
        let way = match cut.proof() {
            pool::Proof::Mir(trace) => derivation::Way::Split(trace.stated(self.lp.formulation())?),
            pool::Proof::Split(trace) => {
                derivation::Way::Split(trace.stated(self.lp.formulation())?)
            }
            _ => return None,
        };
        let place = self.place(cut.proof().validity()?)?;
        let entered = derivation::Entered::new(
            cut.terms()
                .iter()
                .map(|(id, value)| (id.problem(), *value))
                .collect(),
            bound::Side::Upper,
            cut.upper(),
        );

        Some(derivation::Derivation::new(
            Some(cut.family()),
            entered,
            place.lineage,
            place.steps,
            way,
        ))
    }
}

/// Tree lineage and active bound-assumption steps describing where a row was derived.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Place {
    /// Node lineage from the root to the validity region's node (empty for globally valid rows).
    pub lineage: Vec<node::NodeId>,
    /// Premise steps in force up to the derivation depth.
    pub steps: Vec<certificate::Step>,
}
