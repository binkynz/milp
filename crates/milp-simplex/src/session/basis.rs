//! Basis snapshots, single-slot hot-start holds, empirical crossover selectors, and compacted basis rebuilds.
//!
//! Store 2-bit basis statuses with optional DSE weights, single-slot hot-start saves,
//! prefix-deterministic multi-arm empirical crossover selectors, and partial-pivot basis rebuilds.

use crate::dual::devex_weight as weight;
use crate::dual::pricing;
use crate::model::{self, column, row};
use crate::session;
use crate::state::partition;
use crate::{policy, slot};

/// Partition status of a structural column or a row's logical variable in a basis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    /// Variable is in the active basis.
    Basic,
    /// Variable is nonbasic at its lower bound.
    Lower,
    /// Variable is nonbasic at its upper bound.
    Upper,
}

impl From<partition::Status> for Status {
    fn from(status: partition::Status) -> Status {
        match status {
            partition::Status::Basic(_) => Status::Basic,
            partition::Status::Lower => Status::Lower,
            partition::Status::Upper => Status::Upper,
        }
    }
}

/// Errors returned when constructing or loading a [`Snapshot`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// The snapshot came from an unrelated model or a branch with different appended cuts.
    #[error("the snapshot was taken from another model, or from a copy that took other cuts")]
    Foreign,
    /// The snapshot contains more rows than the target engine currently has.
    #[error("the snapshot covers {snapshot} rows, more than the engine's {engine}")]
    Rows {
        /// Number of rows stored in the snapshot.
        snapshot: u32,
        /// Number of rows currently in the engine.
        engine: u32,
    },
    /// The supplied status slice length did not match `columns + rows`.
    #[error("{given} statuses given for a model of {model} columns and rows")]
    Statuses {
        /// Number of statuses provided.
        given: u64,
        /// Expected number of variables (`columns + rows`).
        model: u64,
    },
    /// The number of [`Status::Basic`] entries did not equal the model's row count.
    #[error("{basic} basic statuses given for a model of {rows} rows")]
    Basics {
        /// Number of basic statuses provided.
        basic: u64,
        /// Required number of basic variables (equal to the row count).
        rows: u32,
    },
    /// The supplied weight slice length did not equal the model's row count.
    #[error("{given} weights given for a model of {rows} rows")]
    Weights {
        /// Number of weights provided.
        given: u64,
        /// Expected number of basic weights (equal to the row count).
        rows: u32,
    },
    /// A supplied weight was non-finite or outside `[1e-4, 2^1000]`.
    #[error("weight {at} is outside the range from the steepest-edge floor to the ceiling")]
    Weight {
        /// Zero-based index of the invalid weight.
        at: u64,
    },
    /// An internal engine invariant failed while restoring the basis.
    #[error(transparent)]
    Invariant(#[from] session::InvariantError),
}

/// Selects whether dual steepest-edge pricing weights are carried alongside basis statuses.
///
/// Keeping weights uses 8 bytes per row and avoids recomputing norms after loading a snapshot
/// or rebuilding an engine; dropping them keeps snapshots compact and reweighs on load.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Weights {
    /// Carry pricing weights when they estimate steepest-edge norms.
    Keep,
    /// Store statuses only and discard pricing weights.
    Drop,
}

/// A compact 2-bit-per-variable basis snapshot, optionally carrying dual steepest-edge
/// weights.
///
/// Captured via [`crate::session::Session::basis`] or constructed via
/// [`Snapshot::from_statuses`] / [`Snapshot::from_statuses_and_weights`], and restored onto
/// the same model (or an extension with appended cuts) via [`crate::session::Session::load`].
#[must_use]
#[derive(Clone, Debug, PartialEq)]
pub struct Snapshot {
    lineage: model::Lineage,
    columns: u32,
    statuses: Packed,
    weights: Option<Carried>,
}

impl Snapshot {
    pub(crate) fn capture(
        model: &model::Model,
        partition: &partition::Partition,
        pricing: &pricing::Pricing,
        weights: Weights,
    ) -> Snapshot {
        let statuses = Packed::new(partition.statuses().map(|(_, status)| Status::from(status)));
        // Reference weights are no estimate of the norms; dropped, a reload starts from the
        // same unit weights or weighs exactly.
        let provenance = pricing.weights().provenance();
        let reference = provenance == weight::Provenance::Reference;
        let weights = match weights {
            Weights::Keep if reference => None,
            Weights::Keep => {
                // One pass in variable order reads each basic's weight at its position: O(m + n).
                let values = pricing.weights();
                let kept = partition
                    .statuses()
                    .filter_map(|(_, status)| match status {
                        partition::Status::Basic(position) => values.get(position).ok(),
                        partition::Status::Lower | partition::Status::Upper => None,
                    })
                    .collect();
                Some(Carried::new(kept, provenance))
            }
            Weights::Drop => None,
        };

        Snapshot {
            lineage: model.lineage().clone(),
            columns: model.columns(),
            statuses,
            weights,
        }
    }

    /// Builds a basis snapshot for `model` from a slice containing every column's status
    /// followed by every row logical's status, with no carried weights.
    ///
    /// Fails with [`Error::Statuses`] if `statuses.len() != columns + rows`, or
    /// [`Error::Basics`] if the number of [`Status::Basic`] entries does not equal `model.rows()`.
    pub fn from_statuses(model: &model::Model, statuses: &[Status]) -> Result<Snapshot, Error> {
        let vars = u64::from(model.columns()).saturating_add(u64::from(model.rows()));
        let given = u64::try_from(statuses.len()).unwrap_or(u64::MAX);
        if given != vars {
            return Err(Error::Statuses { given, model: vars });
        }
        let basic = statuses
            .iter()
            .filter(|&&status| status == Status::Basic)
            .count();
        let basic = u64::try_from(basic).unwrap_or(u64::MAX);
        if basic != u64::from(model.rows()) {
            return Err(Error::Basics {
                basic,
                rows: model.rows(),
            });
        }

        Ok(Snapshot {
            lineage: model.lineage().clone(),
            columns: model.columns(),
            statuses: Packed::new(statuses.iter().copied()),
            weights: None,
        })
    }

    /// Builds a basis snapshot from statuses plus one caller-supplied pricing weight per
    /// basic variable (in variable order, in scaled units).
    ///
    /// Weights only steer leaving-row selection and are treated as unweighed estimates upon
    /// load. Fails with [`Error::Statuses`], [`Error::Basics`], [`Error::Weights`], or
    /// [`Error::Weight`] if any weight is non-finite or lies outside `[1e-4, 2^1000]`.
    pub fn from_statuses_and_weights(
        model: &model::Model,
        statuses: &[Status],
        weights: &[f64],
    ) -> Result<Snapshot, Error> {
        let snapshot = Snapshot::from_statuses(model, statuses)?;
        let given = u64::try_from(weights.len()).unwrap_or(u64::MAX);
        if given != u64::from(model.rows()) {
            return Err(Error::Weights {
                given,
                rows: model.rows(),
            });
        }
        if let Some(at) = weights.iter().position(|&weight| {
            !(policy::DSE_WEIGHT_FLOOR..=policy::WEIGHT_CEILING).contains(&weight)
        }) {
            return Err(Error::Weight {
                at: u64::try_from(at).unwrap_or(u64::MAX),
            });
        }

        Ok(Snapshot {
            weights: Some(Carried::new(weights.into(), weight::Provenance::Unweighed)),
            ..snapshot
        })
    }

    /// Returns the stored [`Status`] of structural `column`, or `None` if out of range.
    pub fn status(&self, column: column::Id) -> Option<Status> {
        self.column_status_at(column.get())
    }

    /// Returns the stored [`Status`] at structural column slot `slot`, or `None` if out of range.
    pub fn column_status_at(&self, slot: u32) -> Option<Status> {
        if slot >= self.columns {
            return None;
        }

        self.statuses.get(slot)
    }

    /// Returns the stored [`Status`] of `row`'s logical variable, or `None` if `row`
    /// lies past the rows present when the snapshot was captured.
    pub fn row_status(&self, row: row::Id) -> Option<Status> {
        self.row_status_at(row.get())
    }

    /// Returns the stored [`Status`] at constraint row slot `slot`, or `None` if `slot`
    /// lies past the rows present when the snapshot was captured.
    pub fn row_status_at(&self, slot: u32) -> Option<Status> {
        self.statuses.get(self.columns.checked_add(slot)?)
    }

    // The basis this snapshot describes on `model`, which must be the model it was taken from
    // or that model with rows appended since; those rows' logicals are basic.
    pub(crate) fn partition(&self, model: &model::Model) -> Result<partition::Partition, Error> {
        match model.lineage().relation(&self.lineage) {
            model::Relation::Extends => {}
            model::Relation::Precedes => {
                return Err(Error::Rows {
                    snapshot: self.statuses.count().saturating_sub(self.columns),
                    engine: model.rows(),
                });
            }
            model::Relation::Unrelated => return Err(Error::Foreign),
        }

        let vars = model.columns().saturating_add(model.rows());
        Ok(partition::Partition::restored(
            &self.statuses,
            vars,
            model.rows(),
        )?)
    }

    /// Returns `(statuses_count, weights_count)` stored in this snapshot.
    ///
    /// `statuses_count` equals the number of columns plus rows at capture time;
    /// `weights_count` is `0` when no weights are carried (e.g., `Weights::Drop`,
    /// `from_statuses`, or Devex reference weights).
    pub fn footprint(&self) -> (u32, u32) {
        let weights = self.weights.as_ref().map_or(0, |carried| {
            u32::try_from(carried.weights().len()).unwrap_or(u32::MAX)
        });

        (self.statuses.count(), weights)
    }

    /// Returns the number of structural columns in the captured model.
    pub fn columns(&self) -> u32 {
        self.columns
    }

    /// Returns the total number of constraint rows (base rows plus appended cuts) in this
    /// snapshot.
    pub fn rows(&self) -> u32 {
        self.statuses.count().saturating_sub(self.columns)
    }

    /// Returns the number of initial base rows present when the snapshot's model was built,
    /// excluding rows appended afterward along its lineage.
    pub fn base_rows(&self) -> u32 {
        let cuts = u32::try_from(self.lineage.cuts.len()).unwrap_or(u32::MAX);

        self.rows().saturating_sub(cuts)
    }

    pub(crate) fn weights(&self) -> Option<&Carried> {
        self.weights.as_ref()
    }

    /// Returns the carried dual steepest-edge pricing weights in basic-variable order, if present.
    pub fn carried_weights(&self) -> Option<&[f64]> {
        self.weights.as_ref().map(Carried::weights)
    }
}

// The dual steepest-edge weights a snapshot carries, one per basic variable in variable order,
// which is the order a load places the basics in, and whether they estimate the norms. A snapshot
// builds one from the statuses beside it, one weight per basic; a rebuild that carries its basis
// builds one from the kept basics, one per row of the new engine, since every dropped row took its
// own basic logical with it or a basic out of the basis. `stale` lists the positions whose weight
// no longer estimates its norm, for the load to weigh afresh: those a rebuild's repair changed.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Carried {
    weights: Box<[f64]>,
    provenance: weight::Provenance,
    stale: Box<[slot::Position]>,
}

impl Carried {
    pub(crate) fn new(weights: Box<[f64]>, provenance: weight::Provenance) -> Carried {
        Carried::listed(weights, provenance, Box::default())
    }

    pub(crate) fn listed(
        weights: Box<[f64]>,
        provenance: weight::Provenance,
        stale: Box<[slot::Position]>,
    ) -> Carried {
        Carried {
            weights,
            provenance,
            stale,
        }
    }

    pub(crate) fn weights(&self) -> &[f64] {
        &self.weights
    }

    pub(crate) fn provenance(&self) -> weight::Provenance {
        self.provenance
    }

    pub(crate) fn stale(&self) -> &[slot::Position] {
        &self.stale
    }
}

// Two bits per variable, four variables to a byte, in variable order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Packed {
    bytes: Box<[u8]>,
    count: u32,
}

impl Packed {
    const PER_BYTE: u32 = 4;

    pub(crate) fn new(statuses: impl Iterator<Item = Status>) -> Packed {
        let mut bytes = Vec::new();
        let mut count: u32 = 0;

        for status in statuses {
            let shift = 2 * (count % Packed::PER_BYTE);
            if shift == 0 {
                bytes.push(0);
            }
            if let Some(byte) = bytes.last_mut() {
                *byte |= Packed::code(status) << shift;
            }
            count = count.saturating_add(1);
        }

        Packed {
            bytes: bytes.into_boxed_slice(),
            count,
        }
    }

    pub(crate) fn count(&self) -> u32 {
        self.count
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = Option<Status>> + '_ {
        (0..self.count).map(|slot| self.get(slot))
    }

    fn get(&self, slot: u32) -> Option<Status> {
        if slot >= self.count {
            return None;
        }

        let byte = self.bytes.get((slot / Packed::PER_BYTE) as usize)?;
        Packed::status((byte >> (2 * (slot % Packed::PER_BYTE))) & 0b11)
    }

    fn code(status: Status) -> u8 {
        match status {
            Status::Lower => 0,
            Status::Upper => 1,
            Status::Basic => 2,
        }
    }

    fn status(code: u8) -> Option<Status> {
        match code {
            0 => Some(Status::Lower),
            1 => Some(Status::Upper),
            2 => Some(Status::Basic),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::model::{fixture, generator};
    use crate::session::{self, basis};
    use crate::{policy, solve};

    #[test]
    fn statuses_round_trip_across_byte_boundaries() {
        let statuses = [
            basis::Status::Basic,
            basis::Status::Upper,
            basis::Status::Lower,
            basis::Status::Basic,
            basis::Status::Upper,
            basis::Status::Upper,
            basis::Status::Lower,
        ];

        let packed = basis::Packed::new(statuses.iter().copied());

        let read: Vec<_> = packed.iter().collect();
        assert_eq!(read, statuses.map(Some).to_vec());
        assert_eq!(packed.get(7), None);
    }

    // The single variable-order pass carries exactly the weights a sort of the basic positions by
    // variable would, one per row, across a ladder of model sizes.
    #[test]
    fn kept_weights_match_a_variable_sorted_gather_across_sizes() {
        let mut carried = 0;
        for (items, sources) in [(8_u32, 16_u32), (50, 100), (200, 400)] {
            let instance = generator::Job {
                items,
                sources,
                stocked_percent: 30,
            }
            .instance();
            let mut engine = session::Session::new(
                Arc::new(fixture::model(&instance)),
                policy::SimplexPolicy::default(),
            );
            let _ = engine
                .solve(solve::Request {
                    budget: solve::Budget::new(solve::Pivots::new(100_000)),
                    cutoff: None,
                    bound: solve::Bound::Each,
                })
                .unwrap();

            let snapshot = engine.basis(basis::Weights::Keep);
            let Some(kept) = snapshot.carried_weights() else {
                continue;
            };
            let values = engine.dual().pricing().weights().values();
            let mut reference: Vec<_> = engine
                .state()
                .partition()
                .positions()
                .map(|(_, var)| var)
                .zip(values.iter().copied())
                .collect();
            reference.sort_by_key(|&(var, _)| var);
            let reference: Vec<f64> = reference.into_iter().map(|(_, w)| w).collect();
            assert_eq!(kept, reference.as_slice(), "{items}x{sources}");
            assert_eq!(snapshot.footprint().1, snapshot.rows(), "{items}x{sources}");
            carried += 1;
        }
        assert!(carried > 0);
    }
}

/// Single-slot hot-start holds and resume errors.
pub mod hold {
    use crate::basis as shared_basis;
    use crate::session::{self, engine, trail};
    use crate::{dual, primal, state};

    /// Receipt for the single hot-start slot saved by [`crate::session::Session::hold`].
    ///
    /// Passed to [`crate::session::Session::resume`] to restore the saved basis, factorization, and
    /// pricing weights. Resuming requires the engine's trail to stand at the hold's exact mark;
    /// [`crate::session::Session::resume`] fails with [`Error::Stale`] if the slot was
    /// overwritten or cleared (by a newer hold, [`crate::session::Session::renew`], or a row-set
    /// change) or if the trail is not currently at the hold's mark.
    #[must_use]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Hold {
        mark: trail::Mark,
        sequence: Sequence,
    }

    impl Hold {
        pub(crate) fn new(mark: trail::Mark, sequence: Sequence) -> Hold {
            Hold { mark, sequence }
        }

        pub(crate) fn mark(self) -> trail::Mark {
            self.mark
        }

        pub(crate) fn sequence(self) -> Sequence {
            self.sequence
        }
    }

    /// Errors returned by [`crate::session::Session::resume`].
    #[non_exhaustive]
    #[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
    pub enum Error {
        /// The slot was overwritten or cleared (by a newer hold, renewal, or row-set change), or the
        /// trail is not currently at the hold's mark.
        #[error("the hold was overwritten, or the trail has moved since it was taken")]
        Stale,
        /// The hold receipt was created by a different [`crate::session::Session`].
        #[error("the hold was taken by another engine")]
        Foreign,
        /// An internal engine invariant failed while restoring the held state.
        #[error(transparent)]
        Invariant(#[from] session::InvariantError),
    }

    // The iterate and the factored basis with its weights, as they stood at a hold.
    #[derive(Clone, Debug, PartialEq)]
    pub(crate) struct Saved {
        state: state::HeldState,
        basis: shared_basis::HeldBasis,
        dual: dual::HeldDual,
        primal: Option<primal::HeldPrimal>,
        last_engine: session::ActiveEngine,
        optimum: shared_basis::Optimum,
    }

    impl Saved {
        fn capture(
            state: &state::State,
            basis: &shared_basis::Basis,
            engines: &engine::EngineBank,
            (last_engine, optimum): (session::ActiveEngine, shared_basis::Optimum),
        ) -> Saved {
            Saved {
                state: state.capture_hold(),
                basis: basis.capture_hold(),
                dual: engines.dual().capture_hold(),
                primal: engines.capture_primal_hold(),
                last_engine,
                optimum,
            }
        }

        fn overwrite_from(
            &mut self,
            state: &state::State,
            basis: &shared_basis::Basis,
            engines: &engine::EngineBank,
            (last_engine, optimum): (session::ActiveEngine, shared_basis::Optimum),
        ) {
            state.overwrite_hold(&mut self.state);
            basis.overwrite_hold(&mut self.basis);
            engines.dual().overwrite_hold(&mut self.dual);
            engines.overwrite_primal_hold(&mut self.primal);
            self.last_engine = last_engine;
            self.optimum = optimum;
        }

        pub(crate) fn state(&self) -> &state::HeldState {
            &self.state
        }

        pub(crate) fn basis(&self) -> &shared_basis::HeldBasis {
            &self.basis
        }

        pub(crate) fn dual(&self) -> &dual::HeldDual {
            &self.dual
        }

        pub(crate) fn primal(&self) -> Option<&primal::HeldPrimal> {
            self.primal.as_ref()
        }

        pub(crate) fn last_engine(&self) -> session::ActiveEngine {
            self.last_engine
        }

        pub(crate) fn optimum(&self) -> shared_basis::Optimum {
            self.optimum
        }
    }

    // Counts the fillings of a hot-start slot.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct Sequence(u64);

    impl Sequence {
        pub(crate) const NONE: Sequence = Sequence(0);

        pub(crate) fn following(self) -> Sequence {
            Sequence(self.0.saturating_add(1))
        }
    }

    // One hot start per engine. Resuming needs the trail exactly where it stood at the hold, which
    // also fixes the boxes and the objective, so the saved basis is the one that fits them.
    #[derive(Clone, Debug, PartialEq)]
    pub(crate) struct Slot {
        sequence: Sequence,
        saved: Option<Saved>,
    }

    impl Slot {
        pub(crate) fn new() -> Slot {
            Slot {
                sequence: Sequence::NONE,
                saved: None,
            }
        }

        pub(crate) fn hold(
            &mut self,
            mark: trail::Mark,
            state: &state::State,
            basis: &shared_basis::Basis,
            engines: &engine::EngineBank,
            (last_engine, optimum): (session::ActiveEngine, shared_basis::Optimum),
        ) -> Hold {
            self.sequence = self.sequence.following();
            match &mut self.saved {
                Some(saved) => saved.overwrite_from(state, basis, engines, (last_engine, optimum)),
                slot @ None => {
                    *slot = Some(Saved::capture(
                        state,
                        basis,
                        engines,
                        (last_engine, optimum),
                    ));
                }
            }

            Hold::new(mark, self.sequence)
        }

        // Once the model grows, no saved basis fits it.
        pub(crate) fn forget(&mut self) {
            self.sequence = self.sequence.following();
            self.saved = None;
        }

        pub(crate) fn resume(&self, hold: Hold, trail: &trail::Trail) -> Result<&Saved, Error> {
            if !trail.owns(hold.mark()) {
                return Err(Error::Foreign);
            }

            self.saved
                .as_ref()
                .filter(|_| hold.sequence() == self.sequence && trail.at(hold.mark()))
                .ok_or(Error::Stale)
        }
    }
}

/// Generic prefix-deterministic multi-arm empirical crossover selector.
pub mod crossover {
    use std::cmp::Ordering;
    use std::fmt;

    use crate::dual::pricing;
    use crate::factor::route;

    /// Opaque snapshot of an [`Session`](crate::session::Session)'s empirical crossover selectors.
    ///
    /// Captures the active arm, phase, hold backoff, and EWMA work statistics across all internal
    /// crossover controllers (factor solve traversal routes, DSE/Devex pricing mode, and CHUZR
    /// selection regime). Captured via
    /// [`Engine::crossover_snapshot`](crate::session::Session::crossover_snapshot) and restored via
    /// [`Engine::restore_crossover`](crate::session::Session::restore_crossover) to preserve learned
    /// selector state across lexicographic objective levels or engine rebuilds.
    #[non_exhaustive]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct CrossoverSnapshot {
        route: route::Snapshot,
        pricing: pricing::CrossoverSnapshot,
    }

    impl CrossoverSnapshot {
        pub(crate) fn new(
            route: route::Snapshot,
            pricing: pricing::CrossoverSnapshot,
        ) -> CrossoverSnapshot {
            CrossoverSnapshot { route, pricing }
        }

        pub(crate) fn route(&self) -> &route::Snapshot {
            &self.route
        }

        pub(crate) fn pricing(&self) -> &pricing::CrossoverSnapshot {
            &self.pricing
        }
    }

    /// Maximum number of candidate arms supported by a [`Crossover`] instance.
    pub(crate) const MAX_ARMS: usize = 4;

    // Fixed-point rate multiplier preserving sub-unit resolution in integer EWMA work per step.
    const RATE_SCALE: u64 = 256;

    /// Discrete algorithm arm selectable by a [`Crossover`] controller.
    pub(crate) trait Arm: Copy + Eq + Ord + fmt::Debug + 'static {
        /// All arms in canonical slot order (`arm.slot() == index`).
        const ALL: &'static [Self];

        /// Zero-based canonical slot index in `0..Self::ALL.len()`.
        fn slot(self) -> usize;
    }

    /// Static tuning specification for a [`Crossover`] selector.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct Spec {
        /// Number of steps collected when seeding the initial arm or probing a candidate arm.
        pub(crate) probe_steps: u32,
        /// Initial number of steps to hold the incumbent arm before probing an alternative.
        pub(crate) hold_steps: u32,
        /// Maximum backed-off hold duration in steps after unsuccessful probes.
        pub(crate) max_hold_steps: u32,
        /// Integer EWMA shift (`alpha = 1 / 2^ewma_shift`).
        pub(crate) ewma_shift: u8,
        /// Hysteresis numerator: candidate must satisfy `cand * margin_den < inc * margin_num`.
        pub(crate) margin_num: u64,
        /// Hysteresis denominator.
        pub(crate) margin_den: u64,
    }

    impl Spec {
        fn backed_off(self, shifts: u8) -> u32 {
            let mul = 1_u32
                .checked_shl(u32::from(shifts.min(30)))
                .unwrap_or(u32::MAX);
            self.hold_steps
                .saturating_mul(mul)
                .min(self.max_hold_steps.max(self.hold_steps))
        }
    }

    /// Current lifecycle phase of a [`Crossover`] controller.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Phase<A: Arm> {
        /// Collecting baseline work statistics for the seeded initial arm.
        Seed(A),
        /// Temporarily running `candidate` for `remaining` steps to refresh its EWMA work rate.
        Probe { candidate: A, remaining: u32 },
        /// Running the `active` incumbent for `countdown` steps before the next probe.
        Hold {
            active: A,
            shifts: u8,
            countdown: u32,
        },
    }

    /// Deterministic work observation recorded after executing one or more steps of an arm.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(crate) struct Observation {
        /// Deterministic work units spent (`touched + scanned_entries`).
        pub(crate) work: u64,
        /// Number of steps / decisions covered by `work` (clamped to at least `1`).
        pub(crate) steps: u32,
    }

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    struct ArmStats {
        ewma: u64,
        observations: u64,
    }

    impl ArmStats {
        fn record(&mut self, obs: Observation, ewma_shift: u8) {
            let steps = u64::from(obs.steps.max(1));
            let sample = obs.work.saturating_mul(RATE_SCALE) / steps;
            if self.observations == 0 {
                self.ewma = sample;
                self.observations = 1;
                return;
            }
            let shift = u32::from(ewma_shift.min(16));
            let den = 1_u128 << shift;
            let blended = (u128::from(self.ewma).saturating_mul(den - 1))
                .saturating_add(u128::from(sample))
                / den;
            self.ewma = u64::try_from(blended).unwrap_or(u64::MAX);
            self.observations = self.observations.saturating_add(1);
        }
    }

    /// Persistent arm statistics and incumbent state for a [`Crossover`] controller.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct State<A: Arm> {
        incumbent: A,
        hold_shifts: u8,
        probe_cursor: u8,
        arms: [ArmStats; MAX_ARMS],
    }

    impl<A: Arm> State<A> {
        fn new(initial: A) -> State<A> {
            State {
                incumbent: initial,
                hold_shifts: 0,
                probe_cursor: 0,
                arms: [ArmStats::default(); MAX_ARMS],
            }
        }

        #[cfg(test)]
        pub(crate) fn incumbent(&self) -> A {
            self.incumbent
        }

        pub(crate) fn ewma(&self, arm: A) -> u64 {
            self.arms.get(arm.slot()).map_or(0, |stats| stats.ewma)
        }

        pub(crate) fn observations(&self, arm: A) -> u64 {
            self.arms
                .get(arm.slot())
                .map_or(0, |stats| stats.observations)
        }

        fn record(&mut self, arm: A, obs: Observation, ewma_shift: u8) {
            if let Some(stats) = self.arms.get_mut(arm.slot()) {
                stats.record(obs, ewma_shift);
            }
        }

        fn next_candidate(&mut self, active: A) -> Option<A> {
            let all = A::ALL;
            let len = all.len();
            if len <= 1 {
                return None;
            }
            // Scan round-robin from `probe_cursor`, preferring zero-observation arms first while
            // always advancing `probe_cursor` so a deferred probe never starves the remaining arms.
            let start = usize::from(self.probe_cursor) % len;
            let unseen = (0..len).find_map(|offset| {
                let idx = (start + offset) % len;
                all.get(idx)
                    .copied()
                    .filter(|&arm| arm != active && self.observations(arm) == 0)
                    .map(|arm| (idx, arm))
            });
            let picked = unseen.or_else(|| {
                (0..len).find_map(|offset| {
                    let idx = (start + offset) % len;
                    all.get(idx)
                        .copied()
                        .filter(|&arm| arm != active)
                        .map(|arm| (idx, arm))
                })
            });
            if let Some((idx, cand)) = picked {
                self.probe_cursor = u8::try_from((idx + 1) % len).unwrap_or(0);
                Some(cand)
            } else {
                None
            }
        }
    }

    /// Prefix-deterministic empirical selector balancing exploration probes against steady-state holds.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct Crossover<A: Arm> {
        spec: Spec,
        phase: Phase<A>,
        state: State<A>,
    }

    impl<A: Arm> Crossover<A> {
        /// Creates a new selector seeded on `initial`.
        pub(crate) fn new(spec: Spec, initial: A) -> Crossover<A> {
            Crossover {
                spec,
                phase: Phase::Seed(initial),
                state: State::new(initial),
            }
        }

        /// Returns the arm currently selected for execution.
        pub(crate) fn active(&self) -> A {
            match self.phase {
                Phase::Seed(arm) => arm,
                Phase::Probe { candidate, .. } => candidate,
                Phase::Hold { active, .. } => active,
            }
        }

        /// Returns the current steady-state incumbent arm.
        #[cfg(test)]
        pub(crate) fn incumbent(&self) -> A {
            self.state.incumbent()
        }

        /// Returns the current phase.
        pub(crate) fn phase(&self) -> Phase<A> {
            self.phase
        }

        /// Reseeds the controller onto `arm` while keeping accumulated per-arm EWMA history.
        pub(crate) fn reseed(&mut self, arm: A) {
            self.state.incumbent = arm;
            self.state.hold_shifts = 0;
            self.phase = Phase::Seed(arm);
        }

        /// Recalls `incumbent` and backs off the hold countdown before the next candidate probe.
        pub(crate) fn recall_with_backoff(&mut self, incumbent: A) {
            self.state.incumbent = incumbent;
            let next_shifts = self.state.hold_shifts.saturating_add(1).min(16);
            self.state.hold_shifts = next_shifts;
            self.enter_hold_or_probe(incumbent, next_shifts);
        }

        /// Cancels a pending probe before execution and backs off the incumbent hold countdown.
        pub(crate) fn defer_probe(&mut self) {
            if matches!(self.phase, Phase::Probe { .. }) {
                let next_shifts = self.state.hold_shifts.saturating_add(1).min(16);
                self.state.hold_shifts = next_shifts;
                self.enter_hold_or_probe(self.state.incumbent, next_shifts);
            }
        }

        /// Records `obs` against the currently active arm and advances the phase machine.
        #[cfg(test)]
        pub(crate) fn observe(&mut self, obs: Observation) -> A {
            let active = self.active();
            self.observe_arm(active, obs)
        }

        /// Records `obs` against `executed`, advancing the phase machine.
        ///
        /// If `executed != self.active()` during a probe (for example, when an input precondition forces
        /// a fallback arm), the probe is aborted cleanly without corrupting the probed arm's EWMA.
        pub(crate) fn observe_arm(&mut self, executed: A, obs: Observation) -> A {
            self.state.record(executed, obs, self.spec.ewma_shift);
            match self.phase {
                Phase::Seed(arm) => {
                    if self.state.observations(arm) >= u64::from(self.spec.probe_steps.max(1)) {
                        self.state.incumbent = arm;
                        self.state.hold_shifts = 0;
                        self.enter_hold_or_probe(arm, 0);
                    }
                }
                Phase::Hold {
                    active,
                    shifts,
                    countdown,
                } => {
                    let remaining = countdown.saturating_sub(1);
                    if remaining > 0 {
                        self.phase = Phase::Hold {
                            active,
                            shifts,
                            countdown: remaining,
                        };
                    } else {
                        self.start_probe(active, shifts);
                    }
                }
                Phase::Probe {
                    candidate,
                    remaining,
                } => {
                    if executed != candidate {
                        self.enter_hold_or_probe(self.state.incumbent, self.state.hold_shifts);
                        return self.active();
                    }
                    let next_rem = remaining.saturating_sub(1);
                    if next_rem > 0 {
                        self.phase = Phase::Probe {
                            candidate,
                            remaining: next_rem,
                        };
                    } else {
                        self.finish_probe(candidate);
                    }
                }
            }
            self.active()
        }

        fn enter_hold_or_probe(&mut self, active: A, shifts: u8) {
            if self.spec.hold_steps == 0 {
                self.start_probe(active, shifts);
                return;
            }
            let countdown = self.spec.backed_off(shifts).max(1);
            self.phase = Phase::Hold {
                active,
                shifts,
                countdown,
            };
        }

        fn start_probe(&mut self, active: A, shifts: u8) {
            if let Some(candidate) = self.state.next_candidate(active) {
                self.phase = Phase::Probe {
                    candidate,
                    remaining: self.spec.probe_steps.max(1),
                };
            } else {
                let countdown = self.spec.backed_off(shifts).max(1);
                self.phase = Phase::Hold {
                    active,
                    shifts,
                    countdown,
                };
            }
        }

        fn finish_probe(&mut self, candidate: A) {
            let incumbent = self.state.incumbent;
            let cand_ewma = self.state.ewma(candidate);
            let inc_ewma = self.state.ewma(incumbent);
            if beats(
                cand_ewma,
                inc_ewma,
                candidate.slot(),
                incumbent.slot(),
                self.spec,
            ) {
                self.state.incumbent = candidate;
                self.state.hold_shifts = 0;
                self.enter_hold_or_probe(candidate, 0);
            } else {
                let next_shifts = self.state.hold_shifts.saturating_add(1).min(16);
                self.state.hold_shifts = next_shifts;
                self.enter_hold_or_probe(incumbent, next_shifts);
            }
        }
    }

    fn beats(cand_ewma: u64, inc_ewma: u64, cand_slot: usize, inc_slot: usize, spec: Spec) -> bool {
        let den = u128::from(spec.margin_den.max(1));
        let num = u128::from(spec.margin_num);
        let lhs = u128::from(cand_ewma).saturating_mul(den);
        let rhs = u128::from(inc_ewma).saturating_mul(num);
        match lhs.cmp(&rhs) {
            Ordering::Less => true,
            Ordering::Equal => spec.margin_num >= spec.margin_den.max(1) && cand_slot < inc_slot,
            Ordering::Greater => false,
        }
    }

    #[cfg(test)]
    mod tests {
        use super as crossover;

        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
        enum TestArm {
            Fast,
            Medium,
            Slow,
        }

        impl crossover::Arm for TestArm {
            const ALL: &'static [Self] = &[TestArm::Fast, TestArm::Medium, TestArm::Slow];

            fn slot(self) -> usize {
                match self {
                    TestArm::Fast => 0,
                    TestArm::Medium => 1,
                    TestArm::Slow => 2,
                }
            }
        }

        fn spec() -> crossover::Spec {
            crossover::Spec {
                probe_steps: 4,
                hold_steps: 8,
                max_hold_steps: 64,
                ewma_shift: 2,
                margin_num: 85,
                margin_den: 100,
            }
        }

        fn work_for(arm: TestArm) -> u64 {
            match arm {
                TestArm::Fast => 20,
                TestArm::Medium => 60,
                TestArm::Slow => 200,
            }
        }

        #[test]
        fn converges_to_cheapest_arm_and_backs_off_losing_probes() {
            let mut ctrl = crossover::Crossover::new(spec(), TestArm::Slow);
            assert_eq!(ctrl.phase(), crossover::Phase::Seed(TestArm::Slow));

            for _ in 0..4 {
                let active = ctrl.active();
                ctrl.observe(crossover::Observation {
                    work: work_for(active),
                    steps: 1,
                });
            }
            assert_eq!(
                ctrl.phase(),
                crossover::Phase::Hold {
                    active: TestArm::Slow,
                    shifts: 0,
                    countdown: 8,
                }
            );

            for _ in 0..8 {
                let active = ctrl.active();
                ctrl.observe(crossover::Observation {
                    work: work_for(active),
                    steps: 1,
                });
            }
            assert_eq!(
                ctrl.phase(),
                crossover::Phase::Probe {
                    candidate: TestArm::Fast,
                    remaining: 4,
                }
            );

            for _ in 0..4 {
                let active = ctrl.active();
                ctrl.observe(crossover::Observation {
                    work: work_for(active),
                    steps: 1,
                });
            }
            assert_eq!(ctrl.incumbent(), TestArm::Fast);
            assert_eq!(
                ctrl.phase(),
                crossover::Phase::Hold {
                    active: TestArm::Fast,
                    shifts: 0,
                    countdown: 8,
                }
            );

            // Hold expires and probes Medium (unseen); Medium loses and hold backs off (shifts = 1, 16).
            for _ in 0..12 {
                let active = ctrl.active();
                ctrl.observe(crossover::Observation {
                    work: work_for(active),
                    steps: 1,
                });
            }
            assert_eq!(ctrl.incumbent(), TestArm::Fast);
            assert_eq!(
                ctrl.phase(),
                crossover::Phase::Hold {
                    active: TestArm::Fast,
                    shifts: 1,
                    countdown: 16,
                }
            );
        }

        #[test]
        fn hysteresis_prevents_switching_within_margin_and_canonical_slot_breaks_zero_margin_ties()
        {
            let mut ctrl = crossover::Crossover::new(spec(), TestArm::Medium);
            // Seed Medium at work 100.
            for _ in 0..4 {
                ctrl.observe(crossover::Observation {
                    work: 100,
                    steps: 1,
                });
            }
            // Hold 8 steps at 100, then Probe Fast for 4 steps at 90 (only 10% better < 15% margin).
            for _ in 0..8 {
                ctrl.observe(crossover::Observation {
                    work: 100,
                    steps: 1,
                });
            }
            assert_eq!(
                ctrl.phase(),
                crossover::Phase::Probe {
                    candidate: TestArm::Fast,
                    remaining: 4,
                }
            );
            for _ in 0..4 {
                ctrl.observe(crossover::Observation { work: 90, steps: 1 });
            }
            assert_eq!(ctrl.incumbent(), TestArm::Medium);

            // With 1:1 margin, exact tie switches to lower canonical slot (Fast slot 0 < Medium slot 1).
            let zero_margin = crossover::Spec {
                margin_num: 1,
                margin_den: 1,
                ..spec()
            };
            let mut tie_ctrl = crossover::Crossover::new(zero_margin, TestArm::Medium);
            for _ in 0..12 {
                tie_ctrl.observe(crossover::Observation { work: 50, steps: 1 });
            }
            for _ in 0..4 {
                tie_ctrl.observe(crossover::Observation { work: 50, steps: 1 });
            }
            assert_eq!(tie_ctrl.incumbent(), TestArm::Fast);
        }

        #[test]
        fn strict_prefix_identical_across_horizons() {
            let run = |steps: usize| {
                let mut ctrl = crossover::Crossover::new(spec(), TestArm::Medium);
                let mut trace = Vec::with_capacity(steps);
                for step in 0..steps {
                    let active = ctrl.active();
                    let work = if step < 40 {
                        match active {
                            TestArm::Fast => 80,
                            TestArm::Medium => 30,
                            TestArm::Slow => 120,
                        }
                    } else {
                        match active {
                            TestArm::Fast => 15,
                            TestArm::Medium => 60,
                            TestArm::Slow => 120,
                        }
                    };
                    ctrl.observe(crossover::Observation { work, steps: 1 });
                    trace.push((active, ctrl.phase()));
                }
                trace
            };

            let short = run(32);
            let long = run(256);
            assert_eq!(Some(short.as_slice()), long.get(..32));
        }
    }
}

/// Compacted session result returned by [`crate::session::Session::rebuild`].
pub mod rebuilt {
    use std::sync::Arc;

    use crate::basis::{inverse, workspace};
    use crate::dual::devex_weight as weight;
    use crate::index::Key as _;
    use crate::model::row;
    use crate::session::{self, basis};
    use crate::state::partition;
    use crate::{counter, policy, slot};

    /// Result of [`session::Session::rebuild`], bundling the compacted engine, old-to-new row
    /// [`row::Renumbering`], and how the basis was initialized ([`Start`]).
    ///
    /// The rebuilt engine has a fresh identity and an empty trail. Unless [`Rebuilt::start`] is
    /// [`Start::Whole`], the rebuilt engine begins at the model's built boxes and first
    /// objective, so callers re-install any active node bounds and objective.
    #[must_use]
    #[derive(Debug)]
    pub struct Rebuilt {
        engine: session::Session,
        renumbering: row::Renumbering,
        start: Start,
    }

    impl Rebuilt {
        /// Reports how the rebuilt engine's starting basis was obtained.
        pub fn start(&self) -> Start {
            self.start
        }

        /// Borrows the rebuilt [`session::Session`] mutably.
        pub fn engine(&mut self) -> &mut session::Session {
            &mut self.engine
        }

        /// Borrows the [`row::Renumbering`] mapping source row ids to rebuilt row ids.
        pub fn renumbering(&self) -> &row::Renumbering {
            &self.renumbering
        }

        /// Consumes `self` and returns `(engine, renumbering)`.
        pub fn into_parts(self) -> (session::Session, row::Renumbering) {
            (self.engine, self.renumbering)
        }

        // The basis carries over when every dropped row's logical is basic: the rest of the basis
        // is then square on the kept rows and stays nonsingular, since a dropped logical's column is
        // the unit column of its own row. For each dropped row whose logical is nonbasic one basic
        // leaves, picked so that the rest stays nonsingular; where none can be picked the new engine
        // starts from the slack basis. An inconsistent old engine is an error, never a slack start.
        pub(in crate::session) fn of(
            old: &session::Session,
            drop: &[row::Id],
            weights: basis::Weights,
        ) -> Result<Rebuilt, session::RebuildError> {
            let model = old.spec.problem.model();
            let (structurals, rows) = (model.columns(), model.rows());
            let state = old.state();
            let mut kept: Vec<bool> = (0..rows)
                .map(|row| !state.rows().deactivated(slot::Row::from_slot(row)))
                .collect();
            for &row in drop {
                *kept
                    .get_mut(row.get() as usize)
                    .ok_or(session::RebuildError::UnknownRow(row))? = false;
            }
            let dropped = |var: slot::Var| {
                u32::try_from(var.slot())
                    .ok()
                    .and_then(|slot| slot.checked_sub(structurals))
                    .is_some_and(|row| !kept.get(row as usize).copied().unwrap_or(true))
            };
            let all_kept = kept.iter().all(|&kept| kept);
            let problem = if all_kept {
                session::Problem::with_scaling(
                    Arc::new(model.compacted(&kept)),
                    old.spec.problem.scaling().clone(),
                    old.spec.settings.scaling.mode,
                )
            } else {
                session::Problem::new(
                    Arc::new(model.compacted(&kept)),
                    old.spec.settings.scaling.mode,
                    old.spec.settings.scaling.equilibration,
                )
            };
            let renumbering = row::Renumbering::new(&kept);
            // Nothing to drop: the compacted model has the old rows in their order, and so the old
            // scaling, which the comparison makes sure of. The iterate, the factor with its updates,
            // its schedule and densities, the weights, the trust, the recorded moves, the last
            // solve's ending and a budget stop's continuation all fit it as they are, so the next
            // solve takes the pivots the old engine's would, a continued one included.
            if weights == basis::Weights::Keep
                && all_kept
                && problem.scaling() == old.spec.problem.scaling()
            {
                let mut engine = session::Session::assembled(
                    problem,
                    old.state.clone(),
                    old.basis.clone(),
                    (old.dual().clone(), old.engines.clone_primal()),
                    (old.spec.settings, old.last_engine),
                );
                engine.history.continuation = old.history.continuation;
                engine.history.optimum = old.history.optimum;
                return Ok(Rebuilt {
                    engine,
                    renumbering,
                    start: Start::Whole,
                });
            }
            let mut fresh = session::Session::from_slack(problem, old.spec.settings);

            let carries = state.partition().statuses().all(|(var, status)| {
                matches!(status, partition::Status::Basic(_)) || !dropped(var)
            });
            let repair = if carries {
                Some(Repair::none())
            } else {
                Repair::of(old, &dropped, &mut fresh.stats.counters)?
            };
            let start = match &repair {
                None => Start::Slack,
                Some(_) if carries => Start::Carried,
                Some(repair) => Start::Repaired {
                    removed: u32::try_from(repair.count()).unwrap_or(u32::MAX),
                },
            };
            if let Some(repair) = repair {
                let statuses = state
                    .partition()
                    .statuses()
                    .filter(|&(var, _)| !dropped(var))
                    .map(|(var, status)| repair.removed(var).unwrap_or(status));
                let packed = basis::Packed::new(statuses.map(basis::Status::from));
                let model = fresh.spec.problem.model();
                let partition = partition::Partition::restored(
                    &packed,
                    model.columns().saturating_add(model.rows()),
                    model.rows(),
                )?;
                let carried = match weights {
                    basis::Weights::Keep => {
                        if fresh
                            .spec
                            .problem
                            .scaling()
                            .same_for_kept(old.spec.problem.scaling(), &kept)
                        {
                            Rebuilt::carried(old, &dropped, &repair)
                        } else {
                            None
                        }
                    }
                    basis::Weights::Drop => None,
                };
                debug_assert!(
                    carried
                        .as_ref()
                        .is_none_or(|carried| carried.weights().len() == model.rows() as usize)
                );
                // The factor's schedule and densities and what the old engine owed go on; the factor
                // itself is new, since it cannot drop rows.
                if weights == basis::Weights::Keep {
                    fresh.basis.carry(&old.basis);
                    fresh.engines.carry_from(
                        &old.engines,
                        fresh.spec.problem.scaling(),
                        fresh.spec.settings,
                    );
                }
                fresh.state.placement().restore(partition)?;
                fresh.engines.dual_mut().load(
                    &mut fresh.basis,
                    &mut fresh.state,
                    fresh.spec.problem.scaling(),
                    &mut fresh.stats.counters,
                    carried.as_ref(),
                )?;
                fresh.tally();
            }

            Ok(Rebuilt {
                engine: fresh,
                renumbering,
                start,
            })
        }

        // The kept basics' weights in variable order, the order the restored partition places them
        // in, since renumbering keeps the variables' order. With the dropped logicals last and their
        // rows last, B is [[B', 0], [C, D]] with D diagonal, so each kept row of B⁻¹ is that of B'⁻¹
        // padded with zeros, and the scaling of the kept rows is unchanged: an exact weight stays
        // exactly what it was. Where basics were taken out, B' is that of the basis with the
        // dropped nonbasic logicals brought in for them, so the same holds for every row the repair
        // leaves unchanged, and the rows it changes are listed for the load to weigh afresh.
        // Reference weights, and weights waiting to be weighed afresh, still steer but are no norms,
        // so they carry as unweighed ones when the old factor's nonzeros exceed the initial reweigh
        // work budget; within budget none carry, and the load weighs every position exactly.
        fn carried(
            old: &session::Session,
            dropped: &impl Fn(slot::Var) -> bool,
            repair: &Repair,
        ) -> Option<basis::Carried> {
            let weights = old.dual().pricing().weights();
            let mut kept: Vec<(slot::Var, f64, bool)> = old
                .state()
                .partition()
                .positions()
                .zip(weights.values().iter().copied())
                .filter(|&((_, var), _)| !dropped(var) && repair.removed(var).is_none())
                .map(|((position, var), weight)| (var, weight, repair.changed(position)))
                .collect();
            kept.sort_by_key(|&(var, _, _)| var);
            let provenance = match (weights.provenance(), weights.pending()) {
                (weight::Provenance::Exact, weight::Pending::Nothing) => weight::Provenance::Exact,
                _ if policy::estimated_dse_init_work(
                    old.state().partition().rows(),
                    old.basis.inverse().factor_nonzeros(),
                ) <= policy::DSE_INIT_WORK_BUDGET =>
                {
                    return None;
                }
                _ => weight::Provenance::Unweighed,
            };
            let stale = match provenance {
                weight::Provenance::Exact => kept
                    .iter()
                    .enumerate()
                    .filter(|&(_, &(_, _, changed))| changed)
                    .filter_map(|(slot, _)| u32::try_from(slot).ok())
                    .map(slot::Position::from_slot)
                    .collect(),
                _ => Box::default(),
            };

            Some(basis::Carried::listed(
                kept.into_iter().map(|(_, weight, _)| weight).collect(),
                provenance,
                stale,
            ))
        }
    }

    /// Describes how [`crate::session::Session::rebuild`] initialized the new engine's basis.
    #[non_exhaustive]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Start {
        /// No rows were dropped under [`crate::session::basis::Weights::Keep`]; the entire iterate,
        /// factorization, active boxes, objective, and continuation were carried over unchanged.
        Whole,
        /// Every dropped row had a basic logical; the remaining basis carried directly.
        Carried,
        /// Some dropped rows had nonbasic logicals; `removed` basic variables were pivoted out to
        /// preserve a non-singular carried basis.
        Repaired {
            /// Number of basic variables removed during basis repair.
            removed: u32,
        },
        /// A dropped row had a nonbasic logical and no numerically valid repair was found; the
        /// rebuilt engine started from the slack basis.
        Slack,
    }

    // The basics a rebuild takes out of the basis, in variable order, each with the bound it rests
    // at from then on, and the old positions whose rows of B⁻¹ the rebuild changes.
    #[derive(Debug, Default)]
    struct Repair {
        removed: Vec<(slot::Var, partition::Status)>,
        changed: Vec<bool>,
    }

    impl Repair {
        // Every dropped logical basic: nothing leaves and no kept row of B⁻¹ changes.
        fn none() -> Repair {
            Repair::default()
        }

        // Let R′ be the kept rows, Q the positions of the dropped logicals that are basic, D the
        // dropped rows and P the basics taken out here. The kept basis B[R′, S \ (P ∪ Q)] is
        // nonsingular exactly when B⁻¹[P ∪ Q, D] is, by the complementary minors of B and B⁻¹. A
        // basic logical's row has e_q for its column of B⁻¹, q the logical's position, so that holds
        // exactly when B⁻¹[P, D_n] is nonsingular, D_n the dropped rows whose logicals are nonbasic.
        // Each such column of B⁻¹ is one FTRAN of the row's logical column, and partial pivoting
        // over them, each reduced by the pivots before it, picks P outside Q: the largest reduced
        // entry, ties to the basic nearer a bound and then the smaller position, and that basic
        // rests at its nearer bound. A row of B⁻¹ changes only where these columns have an entry:
        // exchanging the basics of P for the logicals of D_n changes a row of B⁻¹ by multiples of
        // the column of each logical brought in. The solves run on a copy of the old engine's factor
        // in a workspace of their own, so the old engine stays as it was, and their work is charged
        // to `counters`. None when the old basis is not factored or a column has no entry above the
        // factor's pivot tolerance: the rebuild then starts from the slack basis. A position without
        // a basic, a variable outside the domain or a failed solve on the factored copy is an
        // inconsistent engine, and its error passes on.
        fn of(
            old: &session::Session,
            dropped: &impl Fn(slot::Var) -> bool,
            counters: &mut counter::Counters,
        ) -> Result<Option<Repair>, session::InvariantError> {
            let source = old.basis.inverse();
            if source.status() != inverse::Status::Factored {
                return Ok(None);
            }
            let mut inverse = source.clone();
            let _ = inverse.take_touched();

            let repair = Repair::chosen(old, dropped, &mut inverse);
            counters.touched.absorb(inverse.take_touched());
            repair
        }

        fn chosen(
            old: &session::Session,
            dropped: &impl Fn(slot::Var) -> bool,
            inverse: &mut inverse::Inverse,
        ) -> Result<Option<Repair>, session::InvariantError> {
            let missing = session::InvariantError {
                at: "repair: a position outside the basis",
            };
            let (scaling, state) = (old.scaling(), old.state());
            let partition = state.partition();
            let rows = partition.rows() as usize;
            let mut blocked = vec![false; rows];
            let mut logicals = Vec::new();
            for (var, status) in partition.statuses() {
                if !dropped(var) {
                    continue;
                }
                match status {
                    partition::Status::Basic(position) => {
                        *blocked.get_mut(position.slot()).ok_or(missing)? = true;
                    }
                    partition::Status::Lower | partition::Status::Upper => logicals.push(var),
                }
            }

            let basic_at = |row: usize| {
                u32::try_from(row)
                    .map_err(|_| missing)
                    .and_then(|slot| partition.basic_at(slot::Position::from_slot(slot)))
            };
            let distance = |row: usize| -> Result<Option<f64>, session::InvariantError> {
                if blocked.get(row).copied().unwrap_or(true) {
                    return Ok(None);
                }
                let var = basic_at(row)?;
                let (lower, upper) = state.domain().get(var)?;
                let value = state.primal().value(var)?;
                Ok(Some((value - lower).abs().min((upper - value).abs())))
            };
            let tolerance = inverse.pivot_tolerance();
            let mut workspace = workspace::Workspace::new(scaling);
            let mut elimination = Elimination::new(rows);
            let mut changed = vec![false; rows];
            let mut removed = Vec::with_capacity(logicals.len());
            for logical in logicals {
                workspace.ftran_entering(inverse, scaling, logical)?;
                let column = workspace.column();
                for position in column.keys() {
                    *changed.get_mut(position.slot()).ok_or(missing)? = true;
                }
                let entries = column
                    .entries()
                    .map(|(position, value)| (position.slot(), value));
                let Some(row) = elimination.pivot(entries, tolerance, distance)? else {
                    return Ok(None);
                };
                let var = basic_at(row)?;
                let rest = state.domain().nearer(var, state.primal().value(var)?)?;
                removed.push((var, rest));
            }
            removed.sort_by_key(|&(var, _)| var);

            Ok(Some(Repair { removed, changed }))
        }

        // The bound a basic taken out rests at; None for every other variable.
        fn removed(&self, var: slot::Var) -> Option<partition::Status> {
            self.removed
                .binary_search_by_key(&var, |&(removed, _)| removed)
                .ok()
                .and_then(|at| self.removed.get(at))
                .map(|&(_, status)| status)
        }

        fn count(&self) -> usize {
            self.removed.len()
        }

        // Whether the old position's row of B⁻¹ changes once the basics are taken out.
        fn changed(&self, position: slot::Position) -> bool {
            self.changed.get(position.slot()).copied().unwrap_or(false)
        }
    }

    // A pivot chosen: its row, its entry, and its column as reduced when it was chosen, without the
    // pivot's own entry.
    type Pivot = (usize, f64, Vec<(usize, f64)>);

    // The column being reduced, dense over the rows with its nonzeros listed, and the pivots chosen so
    // far, in order.
    #[derive(Debug)]
    struct Elimination {
        dense: Vec<f64>,
        marked: Vec<bool>,
        listed: Vec<usize>,
        chosen: Vec<bool>,
        pivots: Vec<Pivot>,
    }

    impl Elimination {
        const MISSING: session::InvariantError = session::InvariantError {
            at: "elimination: a row outside the basis",
        };

        fn new(rows: usize) -> Elimination {
            Elimination {
                dense: vec![0.0; rows],
                marked: vec![false; rows],
                listed: Vec::new(),
                chosen: vec![false; rows],
                pivots: Vec::new(),
            }
        }

        // Reduces `column` by every pivot chosen before it, in order, and picks its pivot among the
        // rows `distance` admits and no pivot took: the largest entry in magnitude, ties to the
        // smaller distance and then the smaller row. None when that entry is not above `tolerance`.
        fn pivot(
            &mut self,
            column: impl Iterator<Item = (usize, f64)>,
            tolerance: f64,
            distance: impl Fn(usize) -> Result<Option<f64>, session::InvariantError>,
        ) -> Result<Option<usize>, session::InvariantError> {
            for (row, value) in column {
                self.add(row, value)?;
            }
            let pivots = std::mem::take(&mut self.pivots);
            for (row, pivot, reduced) in &pivots {
                let entry = self.entry(*row)?;
                if entry == 0.0 {
                    continue;
                }
                let factor = entry / pivot;
                for &(other, value) in reduced {
                    self.add(other, -factor * value)?;
                }
                *self.dense.get_mut(*row).ok_or(Elimination::MISSING)? = 0.0;
            }
            self.pivots = pivots;

            let mut best: Option<(usize, f64, f64)> = None;
            for &row in &self.listed {
                if self.chosen.get(row).copied().unwrap_or(true) {
                    continue;
                }
                let Some(distance) = distance(row)? else {
                    continue;
                };
                let magnitude = self.entry(row)?.abs();
                let better = best.is_none_or(|(at, largest, nearest)| {
                    magnitude
                        .total_cmp(&largest)
                        .then(nearest.total_cmp(&distance))
                        .then(at.cmp(&row))
                        .is_gt()
                });
                if better {
                    best = Some((row, magnitude, distance));
                }
            }
            let best = best
                .filter(|&(_, magnitude, _)| magnitude > tolerance)
                .map(|(row, _, _)| row);

            if let Some(row) = best {
                let pivot = self.entry(row)?;
                let mut reduced = Vec::new();
                for &other in &self.listed {
                    let value = self.entry(other)?;
                    if other != row && value != 0.0 {
                        reduced.push((other, value));
                    }
                }
                *self.chosen.get_mut(row).ok_or(Elimination::MISSING)? = true;
                self.pivots.push((row, pivot, reduced));
            }
            self.clear()?;
            Ok(best)
        }

        fn entry(&self, row: usize) -> Result<f64, session::InvariantError> {
            self.dense.get(row).copied().ok_or(Elimination::MISSING)
        }

        fn add(&mut self, row: usize, value: f64) -> Result<(), session::InvariantError> {
            let marked = self.marked.get_mut(row).ok_or(Elimination::MISSING)?;
            if !*marked {
                *marked = true;
                self.listed.push(row);
            }
            *self.dense.get_mut(row).ok_or(Elimination::MISSING)? += value;
            Ok(())
        }

        fn clear(&mut self) -> Result<(), session::InvariantError> {
            for row in self.listed.drain(..) {
                *self.dense.get_mut(row).ok_or(Elimination::MISSING)? = 0.0;
                *self.marked.get_mut(row).ok_or(Elimination::MISSING)? = false;
            }
            Ok(())
        }
    }

    #[cfg(test)]
    mod tests {
        use crate::session;

        fn everywhere(_: usize) -> Result<Option<f64>, session::InvariantError> {
            Ok(Some(0.0))
        }

        // The second column is the first plus a multiple of e_2: once reduced it has only row 2 left, so
        // that row is picked though row 0 holds the larger entry before the reduction.
        #[test]
        fn a_column_is_reduced_by_the_pivots_before_it() {
            let mut elimination = super::Elimination::new(4);
            let first = elimination
                .pivot([(0, 4.0), (1, 1.0)].into_iter(), 1e-9, everywhere)
                .unwrap();
            assert_eq!(first, Some(0));
            let second = elimination
                .pivot([(0, 8.0), (1, 2.0), (2, 0.5)].into_iter(), 1e-9, everywhere)
                .unwrap();
            assert_eq!(second, Some(2));
        }

        // A column that the pivots before it reduce to nothing has no pivot, and neither has one whose
        // entries are all at most the tolerance or on rows not admitted.
        #[test]
        fn a_dependent_or_tiny_column_has_no_pivot() {
            let mut elimination = super::Elimination::new(3);
            assert_eq!(
                elimination
                    .pivot([(1, 2.0)].into_iter(), 1e-9, everywhere)
                    .unwrap(),
                Some(1)
            );
            assert_eq!(
                elimination
                    .pivot([(1, -6.0)].into_iter(), 1e-9, everywhere)
                    .unwrap(),
                None
            );
            assert_eq!(
                elimination
                    .pivot([(0, 1e-12), (2, -1e-12)].into_iter(), 1e-9, everywhere)
                    .unwrap(),
                None
            );
            let only_two = |row: usize| Ok((row == 2).then_some(0.0));
            assert_eq!(
                elimination
                    .pivot([(0, 5.0)].into_iter(), 1e-9, only_two)
                    .unwrap(),
                None
            );
        }

        // The largest entry in magnitude is picked, however far its row is from a bound; between equal
        // entries the nearer row, and between equal distances the smaller row.
        #[test]
        fn the_largest_entry_is_picked_ties_to_the_nearest_row() {
            let distances = [3.0, 1.0, 1.0, 0.0];
            let distance = |row: usize| Ok(distances.get(row).copied());
            let pick = |column: [(usize, f64); 4]| {
                super::Elimination::new(4)
                    .pivot(column.into_iter(), 1e-9, distance)
                    .unwrap()
            };
            assert_eq!(pick([(0, 10.0), (1, -2.0), (2, 1.5), (3, 9.5)]), Some(0));
            assert_eq!(pick([(0, 2.0), (1, -2.0), (2, 2.0), (3, 0.5)]), Some(1));
            assert_eq!(pick([(0, 2.0), (2, -2.0), (1, 2.0), (3, 2.0)]), Some(3));
        }
    }
}
