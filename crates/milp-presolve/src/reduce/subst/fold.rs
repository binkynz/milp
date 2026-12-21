//! Slack-fold direction and blocking predicates for continuous inequality folding.

use super::super::super::working;
use super::FoldDirection;

pub(crate) fn fold_direction(
    coeff: i64,
    lower: Option<i128>,
    upper: Option<i128>,
) -> Option<(i128, FoldDirection)> {
    match (lower, upper) {
        (None, Some(hi)) => Some((
            hi,
            if coeff > 0 {
                FoldDirection::Increase
            } else {
                FoldDirection::Decrease
            },
        )),
        (Some(lo), None) => Some((
            lo,
            if coeff > 0 {
                FoldDirection::Decrease
            } else {
                FoldDirection::Increase
            },
        )),
        _ => None,
    }
}

pub(crate) fn row_blocks_fold(
    other: &working::WorkingRow,
    other_coeff: i64,
    dir: FoldDirection,
) -> bool {
    if other.guard == working::Guard::Protected || other.shadow_of_indicator.is_some() {
        return true;
    }
    match dir {
        FoldDirection::Increase => {
            (other_coeff > 0 && other.upper.is_some()) || (other_coeff < 0 && other.lower.is_some())
        }
        FoldDirection::Decrease => {
            (other_coeff > 0 && other.lower.is_some()) || (other_coeff < 0 && other.upper.is_some())
        }
    }
}
