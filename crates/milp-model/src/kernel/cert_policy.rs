//! Explicit certification capability flags derived from [`policy::CertPolicy`].
//!
//! Centralizes the behavioral constraints implied by proof-producing modes so
//! search, cuts, and symmetry subsystems query narrow capabilities instead of
//! scattering raw mode comparisons.

use crate::policy;

/// Immutable capability set summarizing what a search run requires for certification.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CertificationPolicy {
    /// Emit a complete VIPR proof certificate covering bounds and optimality.
    pub emit_vipr_certificate: bool,
    /// Restrict separated cutting planes to derivations backed by exact proof steps.
    pub require_certified_cuts: bool,
    /// Require exact dual/Farkas bound verification whenever closing a node.
    pub verify_closed_leaves: bool,
    /// Require exact unscaled original-model verification for every candidate.
    pub verify_incumbents: bool,
    /// Derive exact rational Farkas conflict proofs at dual infeasible/cutoff leaves.
    pub farkas_conflict_proofs: bool,
    /// Permit symmetry-breaking reductions that are not yet proof-emitting.
    pub allow_symmetry_pruning: bool,
    /// Permit uncertified fast paths that bypass per-closure checks and proof logging.
    pub allow_uncertified_fast_path: bool,
}

impl Default for CertificationPolicy {
    fn default() -> Self {
        Self::from_policy(policy::CertPolicy::default())
    }
}

impl CertificationPolicy {
    /// Derives explicit certification capabilities from [`policy::CertPolicy`].
    #[must_use]
    pub const fn from_policy(cert: policy::CertPolicy) -> Self {
        let is_vipr = matches!(cert.mode, policy::CertifiedMode::Vipr);
        Self {
            emit_vipr_certificate: is_vipr,
            require_certified_cuts: is_vipr,
            verify_closed_leaves: matches!(cert.verify_closed_leaves, policy::Switch::On)
                || is_vipr,
            verify_incumbents: matches!(cert.verify_incumbents, policy::Switch::On) || is_vipr,
            farkas_conflict_proofs: matches!(cert.farkas_conflict_proofs, policy::Switch::On)
                || is_vipr,
            allow_symmetry_pruning: !is_vipr,
            allow_uncertified_fast_path: matches!(cert.mode, policy::CertifiedMode::Off),
        }
    }

    /// Derives capabilities directly from [`policy::CertifiedMode`] with default switches.
    #[must_use]
    pub const fn from_mode(mode: policy::CertifiedMode) -> Self {
        let cert = policy::CertPolicy {
            mode,
            verify_closed_leaves: policy::Switch::Off,
            verify_incumbents: policy::Switch::Off,
            farkas_conflict_proofs: policy::Switch::Off,
        };
        Self::from_policy(cert)
    }

    /// Returns `true` when VIPR proof emission is active.
    #[must_use]
    pub const fn is_vipr(self) -> bool {
        self.emit_vipr_certificate
    }

    /// Returns `true` when symmetry pruning is permitted under this certification policy.
    #[must_use]
    pub const fn permits_symmetry(self, symmetry_switch: policy::Switch) -> bool {
        matches!(symmetry_switch, policy::Switch::On) && self.allow_symmetry_pruning
    }
}

#[cfg(test)]
mod tests {
    use super::CertificationPolicy;
    use crate::policy;

    #[test]
    fn vipr_mode_enables_proof_capabilities_and_disables_unverified_symmetry() {
        let vipr = CertificationPolicy::from_mode(policy::CertifiedMode::Vipr);
        assert!(vipr.is_vipr());
        assert!(vipr.emit_vipr_certificate);
        assert!(vipr.require_certified_cuts);
        assert!(vipr.verify_closed_leaves);
        assert!(vipr.verify_incumbents);
        assert!(vipr.farkas_conflict_proofs);
        assert!(!vipr.allow_symmetry_pruning);
        assert!(!vipr.allow_uncertified_fast_path);
        assert!(!vipr.permits_symmetry(policy::Switch::On));
    }

    #[test]
    fn standard_mode_preserves_explicit_switches_and_permits_symmetry() {
        let std_pol = CertificationPolicy::from_policy(policy::CertPolicy {
            mode: policy::CertifiedMode::Checked,
            verify_closed_leaves: policy::Switch::On,
            verify_incumbents: policy::Switch::Off,
            farkas_conflict_proofs: policy::Switch::Off,
        });
        assert!(!std_pol.is_vipr());
        assert!(!std_pol.require_certified_cuts);
        assert!(std_pol.verify_closed_leaves);
        assert!(!std_pol.verify_incumbents);
        assert!(!std_pol.farkas_conflict_proofs);
        assert!(std_pol.allow_symmetry_pruning);
        assert!(!std_pol.allow_uncertified_fast_path);
        assert!(std_pol.permits_symmetry(policy::Switch::On));
        assert!(!std_pol.permits_symmetry(policy::Switch::Off));
    }
}
