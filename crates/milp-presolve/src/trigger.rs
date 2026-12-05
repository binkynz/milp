use crate::view;
use crate::working::row;

/// Structural presence flags telling presolve passes whether non-trivial work exists.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Trigger {
    pub(crate) has_live_rows: bool,
    pub(crate) has_binaries: bool,
    pub(crate) has_equalities: bool,
}

impl Trigger {
    pub(crate) fn scan(primal: &view::Primal<'_>) -> Self {
        let mut out = Self::default();
        for listed in primal.rows() {
            if listed.liveness() != row::Liveness::Live {
                continue;
            }
            out.has_live_rows = true;
            if listed.lower().is_some() && listed.lower() == listed.upper() {
                out.has_equalities = true;
            }
            if out.has_live_rows && out.has_equalities {
                break;
            }
        }
        for (idx, &b) in primal.boxes().iter().enumerate() {
            if primal.opens().get(idx).is_some_and(|o| o.both_bounded())
                && b.lower().checked_add(1) == Some(b.upper())
            {
                out.has_binaries = true;
                break;
            }
        }

        out
    }
}
