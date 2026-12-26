//! Global cuts kept across a root restart of the same level.

use milp_core::clock;
use milp_core::problem::{self, column};
use milp_core::space::validity;
use milp_cuts::pool;
use milp_model::kernel::cert_policy;
use milp_model::policy;
use milp_presolve::record;

use crate::branch::state;
use crate::cut_carry;

/// Column renaming from a formulation to its restart, under which each globally valid cut of the
/// former holds at every point of the latter that beats the incumbent.
///
/// Both formulations reduce the same problem, whose committed fixings the restart enforces, and
/// the incumbent only improves within a level, so cutoff-based cuts stay valid too.
pub(super) struct RestartMap(cut_carry::Images);

impl RestartMap {
    /// Builds the map, or returns `None` when a cut of `old` may cut off a point of `new`.
    ///
    /// Cuts of `old` may rest on its symmetry breaking, which `new` need not repeat, and lose the
    /// proofs a certified solve needs. They may also rest on objective-based reductions, which are
    /// harmless only if `new` enforces the same ones.
    pub(super) fn between(
        old: &state::LevelContext,
        new: &state::LevelContext,
        cert_pol: cert_policy::CertificationPolicy,
        clk: &mut clock::DetClock,
    ) -> Option<Self> {
        if old.symmetry.is_some() || cert_pol.require_certified_cuts {
            return None;
        }
        let after = &new.problems.postsolve;
        let lowered = if after.is_identity() {
            unmoved(new.problems.problem.columns().len())
        } else {
            cut_carry::lowered_images(after, clk)
        };
        let records = old.problems.postsolve.records();
        clk.record_scan(records.len());
        let kept = |rec| {
            cut_carry::keeps_every_feasible_point(rec)
                || enforced(rec, &lowered, &new.problems.problem)
        };
        if !records.iter().all(kept) {
            return None;
        }
        let before = &old.problems.postsolve;
        let lifted = if before.is_identity() {
            unmoved(old.problems.problem.columns().len())
        } else {
            cut_carry::lifted_images(before, clk)
        };
        let images = lifted
            .into_iter()
            .map(|image| match image? {
                cut_carry::Target::Column(orig) => lowered.get(orig.slot()).copied().flatten(),
                fixed @ cut_carry::Target::Value(_) => Some(fixed),
            })
            .collect();

        Some(Self(images))
    }

    /// Renames the global cuts of `src` into a fresh pool, parked for the root rounds to re-offer.
    pub(super) fn cuts(
        &self,
        src: &pool::CutPool,
        capacity: usize,
        clk: &mut clock::DetClock,
    ) -> pool::CutPool {
        let global = src
            .iter()
            .map(pool::PoolEntry::cut)
            .filter(|cut| cut.validity().region() == validity::Region::Global);
        cut_carry::remap(global, &self.0, capacity, clk)
    }
}

/// Each of `width` columns as its own image.
fn unmoved(width: usize) -> cut_carry::Images {
    (0_u32..)
        .take(width)
        .map(|col| Some(cut_carry::Target::Column(column::Id::new(col))))
        .collect()
}

/// Renames the shared cuts of `old` onto `new`, or returns an empty pool when no map exists.
///
/// Also returns the generation below which cuts were carried, zero when none were.
pub(super) fn across(
    cuts: &pool::CutPool,
    old: &state::LevelContext,
    new: &state::LevelContext,
    mip_policy: &policy::MipPolicy,
    clk: &mut clock::DetClock,
) -> (pool::CutPool, u64) {
    let capacity = mip_policy.cuts.pool_capacity.as_usize();
    let cert_pol = cert_policy::CertificationPolicy::from_policy(mip_policy.cert);
    if !cuts.is_empty()
        && let Some(map) = RestartMap::between(old, new, cert_pol, clk)
    {
        let carried = map.cuts(cuts, capacity, clk);
        if !carried.is_empty() {
            let below = carried.current_generation();
            return (carried, below);
        }
    }

    (pool::CutPool::with_capacity(capacity), 0)
}

/// Whether every point of `reduced` satisfies the bounds `rec` imposed on its original column.
fn enforced(rec: &record::Record, lowered: &cut_carry::Images, reduced: &problem::Problem) -> bool {
    let (col, lower, upper) = match *rec {
        record::Record::ColumnFixed { column, value, .. }
        | record::Record::ColumnDominated { column, value } => (column, Some(value), Some(value)),
        record::Record::BoundTightened {
            column,
            lower,
            upper,
            ..
        } => (column, lower, upper),
        _ => return false,
    };
    let (at_least, at_most) = match lowered.get(col.slot()).copied().flatten() {
        Some(cut_carry::Target::Value(v)) => (Some(v), Some(v)),
        Some(cut_carry::Target::Column(to)) => {
            let Some(kept) = reduced.columns().get(to) else {
                return false;
            };
            (kept.lower().finite(), kept.upper().finite())
        }
        None => return false,
    };

    lower.is_none_or(|lo| at_least.is_some_and(|v| v >= lo))
        && upper.is_none_or(|hi| at_most.is_some_and(|v| v <= hi))
}
