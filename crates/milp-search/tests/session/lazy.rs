// The budget prefix with a lazy family: the drawn programs with a veto on each of up to four pairs
// of their binaries, every set holding a drawn one refused, which no row states and the exact
// acceptor does not know. Under every pair of consecutive budgets the first level's events under
// the smaller begin the larger's, through the search's presolve too, so the family's checks and
// the rows it states read no budget left; and the family rejects points on these programs, so
// the check sees what it decides.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use milp_core::control::work;
use milp_core::model::{column, row};
use milp_core::space::{lazy, point};
use milp_core::testing::veto;

use crate::{arms, fixture, prefix};

// A family that counts its rejections and otherwise is the family it wraps.
struct Counting {
    inner: veto::Veto,
    rejected: Arc<AtomicU64>,
}

impl lazy::LazyFamily for Counting {
    fn id(&self) -> lazy::Id {
        self.inner.id()
    }

    fn capabilities(&self) -> lazy::Capabilities {
        self.inner.capabilities()
    }

    fn support(&self) -> &[column::Id] {
        self.inner.support()
    }

    fn owned(&self) -> &[column::Id] {
        self.inner.owned()
    }

    fn check(&self, point: &point::Point, meter: &mut work::Meter) -> lazy::Verdict {
        let checked = self.inner.check(point, meter);
        if checked != lazy::Verdict::Holds {
            self.rejected.fetch_add(1, Ordering::Relaxed);
        }
        checked
    }

    fn complete(&self, point: &point::Point, meter: &mut work::Meter) -> Option<point::Point> {
        self.inner.complete(point, meter)
    }

    fn separate(&self, point: &point::Relaxed, out: &mut Vec<row::Row>, meter: &mut work::Meter) {
        self.inner.separate(point, out, meter);
    }

    fn locks(&self, column: column::Id) -> Option<lazy::Locks> {
        self.inner.locks(column)
    }
}

// Each program with a veto on each of its first four pairs of binary columns.
fn vetoed(
    groups: Vec<Vec<fixture::Program>>,
    rejected: &Arc<AtomicU64>,
) -> Vec<Vec<fixture::Program>> {
    groups
        .into_iter()
        .map(|programs| {
            programs
                .into_iter()
                .enumerate()
                .map(|(at, program)| {
                    let binaries: Vec<column::Id> = program
                        .problem
                        .columns()
                        .iter()
                        .filter(|(_, listed)| {
                            listed.integrality() == column::Integrality::Integer
                                && listed.bounds().lower() == 0
                                && listed.bounds().upper() == 1
                        })
                        .map(|(id, _)| id)
                        .collect();
                    let listed: Vec<Arc<dyn lazy::LazyFamily + Send + Sync>> = binaries
                        .chunks_exact(2)
                        .take(4)
                        .enumerate()
                        .map(|(slot, pair)| {
                            let family: Arc<dyn lazy::LazyFamily + Send + Sync> =
                                Arc::new(Counting {
                                    inner: veto::Veto::draw(
                                        lazy::Id::new(slot as u32),
                                        pair.to_vec(),
                                        (at as u64 * 31 + slot as u64, veto::Reach::Superset),
                                    )
                                    .unwrap(),
                                    rejected: Arc::clone(rejected),
                                });
                            family
                        })
                        .collect();
                    assert!(!listed.is_empty(), "{}", program.name);
                    fixture::Program {
                        name: format!("{}-vetoed", program.name),
                        problem: Arc::new(
                            program
                                .problem
                                .as_ref()
                                .clone()
                                .with_families(lazy::Families::new(listed))
                                .unwrap(),
                        ),
                    }
                })
                .collect()
        })
        .collect()
}

#[test]
fn the_first_level_is_a_prefix_under_twice_the_budget_with_a_lazy_family() {
    let rejected = Arc::new(AtomicU64::new(0));
    prefix::checked(
        &vetoed(prefix::small(), &rejected),
        &arms::calibrated(),
        &prefix::doubling(),
        &[],
    );

    assert!(rejected.load(Ordering::Relaxed) > 0);
}

#[test]
fn the_first_level_is_a_prefix_under_twice_the_budget_with_a_lazy_family_through_presolve() {
    let rejected = Arc::new(AtomicU64::new(0));
    prefix::checked(
        &vetoed(prefix::small(), &rejected),
        &arms::presolved(),
        &prefix::doubling(),
        &[],
    );

    assert!(rejected.load(Ordering::Relaxed) > 0);
}
