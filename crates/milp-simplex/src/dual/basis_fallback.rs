//! Keep the last clean refactorisation's basis and weights in a shared snapshot that updates in place when unshared, avoiding repeated allocations across refactorisations while remaining cheap to hold.

use std::sync::Arc;

use crate::dual::pivot;
use crate::dual::{pricing, pricing_weight as weight};
use crate::state::partition;
use crate::{invariant, state};

// The basis of the last refactorisation that needed no repair, and the first basis change made
// after it. A singular refactorisation goes back to it with that change forbidden: the
// iterations are deterministic, so without it the same pivots would replay into the same
// singular basis. Shared, so that a hold copies it for free: only a factorisation replaces it.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Fallback {
    Empty,
    // Saved, and not left yet: going back would rebuild the same singular basis.
    Saved(Arc<Saved>),
    Left(Arc<Saved>, pivot::Change),
}

impl Fallback {
    pub(super) fn save(&mut self, partition: &partition::Partition, weights: &weight::Weights) {
        let mut reused = match std::mem::replace(self, Fallback::Empty) {
            Fallback::Saved(arc) | Fallback::Left(arc, _) => Some(arc),
            Fallback::Empty => None,
        };
        if let Some(arc) = reused.as_mut()
            && let Some(saved) = Arc::get_mut(arc)
        {
            saved.update(partition, weights);
            if let Some(arc) = reused {
                *self = Fallback::Saved(arc);
            }
            return;
        }
        *self = Fallback::Saved(Arc::new(Saved::new(partition, weights)));
    }

    pub(super) fn changed(&mut self, change: pivot::Change) {
        *self = match std::mem::replace(self, Fallback::Empty) {
            Fallback::Saved(saved) => Fallback::Left(saved, change),
            kept @ (Fallback::Empty | Fallback::Left(..)) => kept,
        };
    }

    pub(super) fn take(&mut self) -> Option<(Saved, pivot::Change)> {
        match std::mem::replace(self, Fallback::Empty) {
            Fallback::Left(saved, change) => Some((Arc::unwrap_or_clone(saved), change)),
            Fallback::Empty | Fallback::Saved(_) => None,
        }
    }
}

// A basis that factorised without repair, with its weights and where they came from.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Saved {
    partition: partition::Partition,
    weights: Vec<f64>,
    provenance: weight::Provenance,
}

impl Saved {
    fn new(partition: &partition::Partition, weights: &weight::Weights) -> Saved {
        Saved {
            partition: partition.clone(),
            weights: weights.values().to_vec(),
            provenance: weights.provenance(),
        }
    }

    fn update(&mut self, partition: &partition::Partition, weights: &weight::Weights) {
        self.partition.clone_from(partition);
        self.weights.clear();
        self.weights.extend_from_slice(weights.values());
        self.provenance = weights.provenance();
    }

    // Puts the iterate back on this basis and its weights; the factor is the caller's to rebuild.
    pub(super) fn restore(
        self,
        state: &mut state::State,
        pricing: &mut pricing::Pricing,
    ) -> Result<(), invariant::Error> {
        state.placement().restore(self.partition)?;
        pricing.restore((&self.weights, self.provenance))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::dual::basis_fallback as fallback;
    use crate::dual::pivot;
    use crate::dual::{pricing, pricing_weight as weight};
    use crate::index::Key as _;
    use crate::slot;
    use crate::state::partition;

    #[test]
    fn save_reuses_unique_snapshot_and_isolates_shared_hold() {
        let mut p1 = partition::Partition::slack(3, 2);
        let mut p2 = p1.clone();
        p2.exchange(
            slot::Position::from_slot(0),
            slot::Var::from_slot(0),
            partition::Status::Lower,
        )
        .unwrap();
        let w1 = weight::Weights::new((2, 3), pricing::Mode::Dse);
        let mut w2 = weight::Weights::new((2, 3), pricing::Mode::Dse);
        w2.mark_unweighed();

        let mut fb = fallback::Fallback::Empty;
        fb.save(&p1, &w1);
        let ptr_before = match &fb {
            fallback::Fallback::Saved(arc) => Arc::as_ptr(arc),
            _ => panic!("expected saved"),
        };
        let change = pivot::Change::new(slot::Position::from_slot(0), slot::Var::from_slot(0));
        fb.changed(change);

        // Unshared: `save` reuses the same Arc allocation in place.
        fb.save(&p2, &w2);
        let ptr_reused = match &fb {
            fallback::Fallback::Saved(arc) => Arc::as_ptr(arc),
            _ => panic!("expected saved"),
        };
        assert_eq!(ptr_before, ptr_reused);

        // Shared (held): `save` allocates a fresh snapshot and leaves the held snapshot untouched.
        let held = fb.clone();
        p1.exchange(
            slot::Position::from_slot(1),
            slot::Var::from_slot(1),
            partition::Status::Upper,
        )
        .unwrap();
        fb.save(&p1, &w1);
        let ptr_fresh = match &fb {
            fallback::Fallback::Saved(arc) => Arc::as_ptr(arc),
            _ => panic!("expected saved"),
        };
        assert_ne!(ptr_reused, ptr_fresh);
        assert_ne!(fb, held);
    }
}
