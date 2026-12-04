//! Immutable context passed into root and node cutting-plane loops.

use crate::control::{net, work};
use crate::cut::{families, gomory, settings};

/// Immutable configuration read by a cutting-plane loop throughout a level.
///
/// Combines active separator [`families::Families`], Gomory tableau thresholds, general loop
/// [`settings::Settings`], deterministic [`work::Weights`], action [`work::Grain`], and the
/// [`net::SafetyNet`].
#[derive(Clone, Copy, Debug)]
pub struct Context {
    families: families::Families,
    gomory: gomory::settings::Settings,
    settings: settings::Settings,
    weights: work::Weights,
    grain: work::Grain,
    net: net::SafetyNet,
}

impl Context {
    /// Constructs a cutting-plane loop context from its configuration components.
    pub fn new(
        families: families::Families,
        gomory: gomory::settings::Settings,
        settings: settings::Settings,
        weights: work::Weights,
        grain: work::Grain,
        net: net::SafetyNet,
    ) -> Context {
        Context {
            families,
            gomory,
            settings,
            weights,
            grain,
            net,
        }
    }

    /// Returns the active separator families.
    pub fn families(&self) -> families::Families {
        self.families
    }

    /// Returns the Gomory tableau separator settings.
    pub fn gomory(&self) -> gomory::settings::Settings {
        self.gomory
    }

    /// Returns the cutting-plane loop settings.
    pub fn settings(&self) -> settings::Settings {
        self.settings
    }

    /// Returns the deterministic work weights used to price separation and solves.
    pub fn weights(&self) -> work::Weights {
        self.weights
    }

    /// Returns the target work grain for splitting loop actions.
    pub fn grain(&self) -> work::Grain {
        self.grain
    }

    /// Returns the active safety net guard.
    pub fn net(&self) -> net::SafetyNet {
        self.net
    }

    /// Builds a test context with default Gomory thresholds, unbounded grain, and safety net off.
    #[cfg(test)]
    pub(crate) fn running(families: families::Families, settings: settings::Settings) -> Context {
        Context::new(
            families,
            gomory::settings::Settings::default(),
            settings,
            work::Weights::default(),
            work::Grain::new(
                work::Units::new(u64::MAX / 4),
                work::Units::new(u64::MAX / 4),
            ),
            net::SafetyNet::Off,
        )
    }
}
