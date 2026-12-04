use milp_core::control::work;
use milp_core::invariant;
use milp_core::model::level;
use milp_core::space::method as core_method;
use milp_search::ledger::kept;
use milp_search::portfolio::method;
use milp_search::{member, state};

use crate::recorder;

// A member that spends every slice it is given and never closes any gap or finishes. It answers
// for its bound alone at every level and reads nothing at a level's opening, so it takes no
// opening slice and, once a level stands tied, no slice at all: only the floor hands it work.
#[derive(Clone, Copy, Debug, Default)]
pub struct Idle;

impl member::Member<kept::Kept<recorder::Recorder>> for Idle {
    fn name(&self) -> method::Kind {
        method::Kind::BranchAndBound
    }

    fn setup(&self) -> member::Setup {
        member::Setup::Never
    }

    fn applicability(&self, _level: level::Id) -> core_method::Applicability {
        core_method::Applicability::BoundOnly
    }

    fn advance(
        &mut self,
        _state: &mut state::MipState<kept::Kept<recorder::Recorder>>,
        slice: work::Units,
    ) -> Result<core_method::Progress, invariant::Error> {
        Ok(core_method::Progress::Working {
            spent: slice,
            apart: work::Units::new(0),
            setup: work::Units::new(0),
        })
    }
}
