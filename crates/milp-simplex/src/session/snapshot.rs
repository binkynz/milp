//! Basis snapshots, packed 2-bit variable statuses, and carried steepest-edge weights.

use milp_core::index::Key as _;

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
/// [`Snapshot::from_statuses`], [`Snapshot::from_statuses_and_weights`], or
/// [`Snapshot::from_statuses_and_adapted_weights`], and restored onto the same model (or an
/// extension with appended cuts) via [`crate::session::Session::load`].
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
        Snapshot::from_statuses_weights_carried(
            model,
            statuses,
            weights,
            weight::Provenance::Unweighed,
            Box::default(),
        )
    }

    /// Builds a basis snapshot from adapted `statuses`, `weights`, and zero-based basic-position
    /// indices `stale_positions` whose steepest-edge norms must be recomputed via BTRAN upon load.
    ///
    /// When `source` carries weights, the constructed snapshot preserves `source`'s weight
    /// provenance (such as exact steepest-edge norms on surviving basics) while marking only
    /// `stale_positions` for selective reweighing on load; otherwise weights are treated as
    /// unweighed estimates. Fails with [`Error::Statuses`], [`Error::Basics`], [`Error::Weights`],
    /// [`Error::Weight`], or [`Error::Invariant`] if any stale position is out of range
    /// (`>= model.rows()`).
    pub fn from_statuses_and_adapted_weights(
        model: &model::Model,
        statuses: &[Status],
        weights: &[f64],
        stale_positions: &[u32],
        source: Option<&Snapshot>,
    ) -> Result<Snapshot, Error> {
        let mut stale = Vec::with_capacity(stale_positions.len());
        for &pos in stale_positions {
            if pos >= model.rows() {
                return Err(Error::Invariant(session::InvariantError {
                    at: &"snapshot::stale_position",
                }));
            }
            stale.push(slot::Position::from_slot(pos));
        }
        let provenance = match source.and_then(Snapshot::weights).map(Carried::provenance) {
            Some(weight::Provenance::Exact) => weight::Provenance::Exact,
            _ => weight::Provenance::Unweighed,
        };

        Snapshot::from_statuses_weights_carried(
            model,
            statuses,
            weights,
            provenance,
            stale.into_boxed_slice(),
        )
    }

    fn from_statuses_weights_carried(
        model: &model::Model,
        statuses: &[Status],
        weights: &[f64],
        provenance: weight::Provenance,
        stale: Box<[slot::Position]>,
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
            weights: Some(Carried::listed(weights.into(), provenance, stale)),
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

    pub(crate) fn without_weights(&self) -> Snapshot {
        Snapshot {
            lineage: self.lineage.clone(),
            columns: self.columns,
            statuses: self.statuses.clone(),
            weights: None,
        }
    }

    pub(crate) fn statuses_match(&self, other: &Snapshot) -> bool {
        self.columns == other.columns
            && self.statuses == other.statuses
            && self.lineage == other.lineage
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
    use crate::session::{self, snapshot};
    use crate::{policy, solve};

    #[test]
    fn statuses_round_trip_across_byte_boundaries() {
        let statuses = [
            snapshot::Status::Basic,
            snapshot::Status::Upper,
            snapshot::Status::Lower,
            snapshot::Status::Basic,
            snapshot::Status::Upper,
            snapshot::Status::Upper,
            snapshot::Status::Lower,
        ];

        let packed = snapshot::Packed::new(statuses.iter().copied());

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

            let snap = engine.basis(snapshot::Weights::Keep);
            let Some(kept) = snap.carried_weights() else {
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
            assert_eq!(snap.footprint().1, snap.rows(), "{items}x{sources}");
            carried += 1;
        }
        assert!(carried > 0);
    }

    #[test]
    fn adapted_weights_reweigh_only_stale_positions_and_preserve_provenance() {
        use crate::dual::devex_weight as weight;
        use crate::model::{row, term};

        let instance = generator::Job {
            items: 8,
            sources: 16,
            stocked_percent: 30,
        }
        .instance();
        let base_model = Arc::new(fixture::model(&instance));
        let mut engine =
            session::Session::new(Arc::clone(&base_model), policy::SimplexPolicy::default());
        assert!(matches!(
            engine
                .solve(solve::Request {
                    budget: solve::Budget::new(solve::Pivots::new(100_000)),
                    cutoff: None,
                    bound: solve::Bound::Each,
                })
                .unwrap(),
            solve::Outcome::Optimal(_)
        ));
        let src_snap = engine.basis(snapshot::Weights::Keep);
        let src_weights = src_snap.carried_weights().unwrap();
        assert_eq!(
            engine.dual().pricing().weights().provenance(),
            weight::Provenance::Exact
        );

        let col0 = base_model.column_id(0).unwrap();
        let col1 = base_model.column_id(1).unwrap();
        for extra_cuts in [1_u32, 2, 4] {
            let mut target =
                session::Session::new(Arc::clone(&base_model), policy::SimplexPolicy::default());
            for k in 0..extra_cuts {
                let c0 = term::Coefficient::new(i64::from(k) + 2).unwrap();
                let c1 = term::Coefficient::new(1).unwrap();
                let terms = term::Terms::new([(col0, c0), (col1, c1)]).unwrap();
                let range = row::Range::between(0, 100).unwrap();
                let _ = target.append_row(terms, range).unwrap();
            }

            let ext_model = target.model().clone();
            let ext_rows = ext_model.rows();
            let mut statuses: Vec<snapshot::Status> = (0..ext_model.columns())
                .map(|c| src_snap.column_status_at(c).unwrap())
                .chain((0..base_model.rows()).map(|r| src_snap.row_status_at(r).unwrap()))
                .collect();
            statuses.resize(
                usize::try_from(ext_model.columns() + ext_rows).unwrap(),
                snapshot::Status::Basic,
            );

            let mut adapted_weights = src_weights.to_vec();
            let first_stale = u32::try_from(adapted_weights.len()).unwrap();
            let stale_positions: Vec<u32> = (0..extra_cuts).map(|k| first_stale + k).collect();
            adapted_weights.resize(usize::try_from(ext_rows).unwrap(), 1.0);

            assert!(matches!(
                snapshot::Snapshot::from_statuses_and_adapted_weights(
                    &ext_model,
                    &statuses,
                    &adapted_weights,
                    &[ext_rows],
                    Some(&src_snap),
                ),
                Err(snapshot::Error::Invariant(_))
            ));

            let adapted = snapshot::Snapshot::from_statuses_and_adapted_weights(
                &ext_model,
                &statuses,
                &adapted_weights,
                &stale_positions,
                Some(&src_snap),
            )
            .unwrap();
            target.load(&adapted).unwrap();

            assert_eq!(
                target.dual().pricing().weights().provenance(),
                weight::Provenance::Exact,
                "extra_cuts={extra_cuts}"
            );
            let mut expected_debt = crate::basis::work::Debt::default();
            expected_debt.owe(
                crate::basis::work::Work::refactor(ext_rows)
                    .plus(crate::basis::work::Work::reweigh(extra_cuts)),
            );
            assert_eq!(
                target.dual().debt(),
                expected_debt,
                "extra_cuts={extra_cuts}"
            );

            let mut reference = session::Session::new(
                Arc::new(ext_model.clone()),
                policy::SimplexPolicy::default(),
            );
            let no_weights = snapshot::Snapshot::from_statuses(&ext_model, &statuses).unwrap();
            reference.load(&no_weights).unwrap();
            for (slot, (&ours, &exact)) in target
                .dual()
                .pricing()
                .weights()
                .values()
                .iter()
                .zip(reference.dual().pricing().weights().values())
                .enumerate()
            {
                assert!(
                    (ours - exact).abs() <= 1e-9 * exact.abs().max(1.0),
                    "extra_cuts={extra_cuts} slot {slot}: {ours} vs {exact}"
                );
            }

            let unweighed_adapted = snapshot::Snapshot::from_statuses_and_adapted_weights(
                &ext_model,
                &statuses,
                &adapted_weights,
                &stale_positions,
                None,
            )
            .unwrap();
            target.load(&unweighed_adapted).unwrap();
            assert_eq!(
                target.dual().pricing().weights().provenance(),
                weight::Provenance::Unweighed
            );
            expected_debt.owe(
                crate::basis::work::Work::refactor(ext_rows)
                    .plus(crate::basis::work::Work::reweigh(extra_cuts)),
            );
            assert_eq!(target.dual().debt(), expected_debt);
        }
    }
}
