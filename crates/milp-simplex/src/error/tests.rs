use milp_core::InvariantError;
use milp_core::invariant::Origin;

use super::{CertFailure, Error, PolicyField, Stage, TableKind};

#[test]
fn formats_structured_variants_without_allocating_strings() {
    let cases = [
        (Error::EmptyModel, "linear program model is empty"),
        (
            Error::DimensionMismatch,
            "dimension or index space mismatch",
        ),
        (Error::DuplicateEntry, "duplicate sparse entry"),
        (Error::InvalidBound, "invalid bound interval"),
        (Error::InvalidCoefficient, "invalid coefficient value"),
        (Error::ExactOverflow, "exact 384-bit arithmetic overflow"),
        (
            Error::CapacityExceeded {
                kind: TableKind::Nonzeros,
                count: 10,
                max: 9,
            },
            "capacity exceeded for nonzeros: 10 > 9",
        ),
        (
            Error::SingularBasis { rank: 3, dim: 5 },
            "singular basis: rank 3 of dimension 5",
        ),
        (
            Error::NumericalFailure {
                stage: Stage::FtranInput,
            },
            "numerical failure in stage ftran_input",
        ),
        (
            Error::InvalidCertificate {
                reason: CertFailure::PrimalInfeasible,
            },
            "invalid certificate: primal_infeasible",
        ),
        (
            Error::InvalidPolicy {
                field: PolicyField::PivotTol,
            },
            "invalid simplex policy field: pivot_tol",
        ),
    ];

    for (err, expected) in cases {
        assert_eq!(err.to_string(), expected);
    }
}

#[test]
fn converts_from_invariant_error() {
    let inner = InvariantError::new(Origin::Simplex, "impossible state");
    let wrapped = Error::from(inner);
    assert_eq!(wrapped, Error::Invariant(inner));
    assert!(wrapped.to_string().contains("impossible state"));
}

#[test]
fn converts_from_sparse_error() {
    let cap = milp_core::sparse::Error::Capacity(milp_core::index::CapacityError {
        kind: milp_core::index::TableKind::Lines,
        count: 99,
        max: u32::MAX,
    });
    assert_eq!(
        Error::from(cap),
        Error::CapacityExceeded {
            kind: TableKind::Lines,
            count: 99,
            max: u32::MAX,
        }
    );
    let oob = milp_core::sparse::Error::IndexOutOfRange { index: 5, limit: 3 };
    assert_eq!(Error::from(oob), Error::DimensionMismatch);
}

#[test]
fn error_is_copy_and_compact() {
    let err = Error::SingularBasis { rank: 2, dim: 4 };
    let copied = err;
    assert_eq!(err, copied);
    assert!(std::mem::size_of::<Error>() <= 48);
}
