use milp_core::{clock, invariant};
use milp_heur as heur;
use milp_model::policy;
use milp_presolve::record as presolve_record;

use crate as search;
use crate::branch;

#[test]
fn fatal_search_error_isolates_invariants_and_invalid_policy() {
    let inv = invariant::Error::new(&"broken invariant");
    assert!(matches!(
        super::SearchSubSolveRunner::fatal_search_error(search::SearchError::Invariant {
            detail: inv
        }),
        Some(heur::HeurError::Invariant(_))
    ));
    assert!(matches!(
        super::SearchSubSolveRunner::fatal_search_error(search::SearchError::Presolve {
            error: presolve_record::PresolveError::Invariant(inv),
        }),
        Some(heur::HeurError::Invariant(_))
    ));
    assert!(matches!(
        super::SearchSubSolveRunner::fatal_search_error(search::SearchError::Branch {
            error: branch::BranchError::Invariant(inv),
        }),
        Some(heur::HeurError::Invariant(_))
    ));
    assert!(matches!(
        super::SearchSubSolveRunner::fatal_search_error(search::SearchError::Heur {
            error: heur::HeurError::Invariant(inv),
        }),
        Some(heur::HeurError::Invariant(_))
    ));

    let pol_err = policy::PolicyError::PerMilleOutOfRange { value: 1_001 };
    assert!(matches!(
        super::SearchSubSolveRunner::fatal_search_error(search::SearchError::InvalidPolicy {
            error: pol_err,
        }),
        Some(heur::HeurError::InvalidPolicy(_))
    ));
    assert!(matches!(
        super::SearchSubSolveRunner::fatal_search_error(search::SearchError::Branch {
            error: branch::BranchError::InvalidPolicy(pol_err),
        }),
        Some(heur::HeurError::InvalidPolicy(_))
    ));
    assert!(matches!(
        super::SearchSubSolveRunner::fatal_search_error(search::SearchError::Heur {
            error: heur::HeurError::InvalidPolicy(pol_err),
        }),
        Some(heur::HeurError::InvalidPolicy(_))
    ));
}

#[test]
fn fatal_search_error_skips_recoverable_sub_solve_errors() {
    assert!(
        super::SearchSubSolveRunner::fatal_search_error(search::SearchError::Lp {
            detail: "lp failure".to_owned(),
        })
        .is_none()
    );
    assert!(
        super::SearchSubSolveRunner::fatal_search_error(search::SearchError::Model {
            detail: "model failure".to_owned(),
        })
        .is_none()
    );
    assert!(
        super::SearchSubSolveRunner::fatal_search_error(search::SearchError::Verify {
            detail: "verify failure".to_owned(),
        })
        .is_none()
    );
    assert!(
        super::SearchSubSolveRunner::fatal_search_error(search::SearchError::Presolve {
            error: presolve_record::PresolveError::ArithmeticOverflow,
        })
        .is_none()
    );
    assert!(
        super::SearchSubSolveRunner::fatal_search_error(search::SearchError::Branch {
            error: branch::BranchError::Stopped {
                reason: clock::StopReason::WorkLimit,
            },
        })
        .is_none()
    );
    assert!(
        super::SearchSubSolveRunner::fatal_search_error(search::SearchError::Heur {
            error: heur::HeurError::Stopped {
                reason: clock::StopReason::Fault,
            },
        })
        .is_none()
    );
}
