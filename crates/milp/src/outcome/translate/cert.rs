//! Translation of `milp-search` VIPR proof records into [`crate::certificate::Certificate`].

#[cfg(feature = "vipr")]
use milp_cert as mip_cert;
#[cfg(feature = "vipr")]
use milp_core::problem;
use milp_search as mip_search;

use crate::certificate;

pub(super) fn build_certificate(
    raw: &mip_search::SolveOutcome,
    num_levels: usize,
    cap_bytes: Option<u64>,
) -> Option<certificate::Certificate> {
    let cap = cap_bytes?;

    #[cfg(feature = "vipr")]
    {
        Some(build_certificate_from_vipr_levels(
            &raw.witnesses.level_vipr_proofs,
            raw.witnesses.vipr_status,
            raw.witnesses.vipr_proof.as_ref(),
            num_levels,
            cap,
        ))
    }

    #[cfg(not(feature = "vipr"))]
    {
        let _ = (raw, cap);
        let level_data = (0..num_levels)
            .map(|_| certificate::CertifiedLevelData {
                status: Err(certificate::UncertifiedReason::FeatureDisabled),
            })
            .collect();

        Some(certificate::Certificate::new(level_data))
    }
}

#[cfg(feature = "vipr")]
fn build_certificate_from_vipr_levels(
    level_vipr_proofs: &[(
        problem::objective::LevelId,
        mip_search::ViprStatus,
        Option<mip_cert::EmittedProof>,
    )],
    fallback_status: mip_search::ViprStatus,
    fallback_proof: Option<&mip_cert::EmittedProof>,
    num_levels: usize,
    cap: u64,
) -> certificate::Certificate {
    let mut level_data = Vec::with_capacity(num_levels);
    for idx in 0..num_levels {
        let (lvl_status, emitted) =
            match level_vipr_proofs.iter().find(|(id, _, _)| id.slot() == idx) {
                Some((_, st, proof)) => (*st, proof.as_ref()),
                None if level_vipr_proofs.is_empty() && idx + 1 == num_levels => {
                    (fallback_status, fallback_proof)
                }
                None => (mip_search::ViprStatus::NotProven, None),
            };
        let level_bytes = emitted.map(|p| p.bytes.clone());
        let status = match lvl_status {
            mip_search::ViprStatus::Certified => {
                if let (Some(bytes), Some(proof)) = (&level_bytes, emitted) {
                    if !proof.proven {
                        Err(certificate::UncertifiedReason::NotProven)
                    } else if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > cap {
                        Err(certificate::UncertifiedReason::BudgetCapped)
                    } else {
                        Ok(())
                    }
                } else {
                    Err(certificate::UncertifiedReason::NotProven)
                }
            }
            mip_search::ViprStatus::BudgetCapped => {
                Err(certificate::UncertifiedReason::BudgetCapped)
            }
            mip_search::ViprStatus::NotProven => Err(certificate::UncertifiedReason::NotProven),
            mip_search::ViprStatus::NotRequested => {
                Err(certificate::UncertifiedReason::NotRequested)
            }
            _ => Err(certificate::UncertifiedReason::Internal),
        };
        level_data.push(certificate::CertifiedLevelData {
            status,
            vipr_bytes: level_bytes,
        });
    }

    certificate::Certificate::new(level_data, cap)
}

#[cfg(all(test, feature = "vipr"))]
mod tests {
    use milp_cert as mip_cert;
    use milp_core::domain;
    use milp_core::problem::{builder, objective};
    use milp_model::policy;
    use milp_search as mip_search;

    #[test]
    fn sparse_and_reordered_level_vipr_proofs_match_by_slot() {
        let mut b = builder::Builder::new();
        let x = b.add_binary().expect("x");
        let lvl0 = b
            .add_level(
                objective::Sense::Minimize,
                vec![(x, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .expect("lvl0");
        let _ = b.add_linear_domain(
            vec![(x, 1)],
            domain::Range::AtLeast(1),
            milp_core::problem::constraint::Origin::Model(
                milp_core::problem::constraint::Tag::new(0),
            ),
        );
        let prob = b.build().expect("prob");
        let mut pol = policy::MipPolicy::default();
        pol.cert.mode = policy::CertifiedMode::Vipr;
        pol.kernel.conflict_clauses = policy::Switch::Off;
        let mut rec = mip_cert::ViprRecorder::new(&prob, lvl0, &pol, 1 << 20).expect("rec");
        let root_bounds = rec
            .node_bounds(mip_cert::root_node_id())
            .cloned()
            .expect("root bounds");
        let fallback = mip_cert::leaf::derive_exact_leaf_with_hint_into_dag(
            rec.dag_mut(),
            &prob,
            &root_bounds,
            lvl0,
            &pol.lp_bridge,
            None,
            &mut milp_core::clock::DetClock::new(
                milp_core::clock::WorkerId::MAIN,
                pol.execution.family_weights(),
            ),
        )
        .expect("leaf");
        let emitted = rec
            .finish_and_emit(
                Some(&[milp_exact::number::Rational::from(1)]),
                Some(&milp_exact::number::Rational::from(1)),
                Some(&fallback),
            )
            .expect("emit");
        assert!(emitted.proven);

        // Deliberately sparse and reordered: level 2 first, level 0 absent, level 1 BudgetCapped.
        let level_vipr_proofs = vec![
            (
                objective::LevelId::new(2),
                mip_search::ViprStatus::Certified,
                Some(emitted),
            ),
            (
                objective::LevelId::new(1),
                mip_search::ViprStatus::BudgetCapped,
                None,
            ),
        ];

        let cert = super::build_certificate_from_vipr_levels(
            &level_vipr_proofs,
            mip_search::ViprStatus::NotProven,
            None,
            3,
            1 << 20,
        );
        assert_eq!(
            cert.level_status(crate::model::LevelId::from_slot(0)),
            crate::certificate::LevelCertification::Uncertified(
                crate::certificate::UncertifiedReason::NotProven
            )
        );
        assert_eq!(
            cert.level_status(crate::model::LevelId::from_slot(1)),
            crate::certificate::LevelCertification::Uncertified(
                crate::certificate::UncertifiedReason::BudgetCapped
            )
        );
        assert_eq!(
            cert.level_status(crate::model::LevelId::from_slot(2)),
            crate::certificate::LevelCertification::Certified
        );
    }
}
