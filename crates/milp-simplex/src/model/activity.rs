//! Resolve terms against column boxes and clip row ranges to exact activity ranges with steering-side saturation, so every row logical is boxed.

use crate::model::{self, builder, column, row, term};
use crate::{index, slot};

// Terms resolved against a set of column boxes, with their activity range.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Line {
    entries: model::Entries,
    activity: Activity,
}

// The range a line's value spans over its columns' boxes, and how many terms on each side take
// their value from a steering side, which makes that side of the range steer only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Activity {
    lower: i128,
    upper: i128,
    steering_lower: u32,
    steering_upper: u32,
}

impl Line {
    // Ids minted by another builder are caught here, by their slot. One pass gathers the
    // entries and adds up their range in term order, so a row is copied once. `steering` holds
    // each column's steering sides beside its box.
    pub(crate) fn resolve(
        (boxes, steering): (
            &index::Vec<slot::Var, column::Bounds>,
            &index::Vec<slot::Var, column::Steering>,
        ),
        terms: &term::Terms,
    ) -> Result<Line, builder::Error> {
        let mut activity = Activity::empty();
        let entries = terms
            .iter()
            .map(|(column, coefficient)| {
                let var = slot::Var::from(column);
                let &bounds = boxes
                    .get(var)
                    .ok_or(builder::Error::UnknownColumn { column })?;
                let sides = steering.get(var).copied().unwrap_or(column::Steering::NONE);
                activity = activity.with(coefficient.get(), bounds, sides);

                Ok((var, coefficient.get()))
            })
            .collect::<Result<Vec<_>, builder::Error>>()?;

        Ok(Line {
            entries: model::Entries::new(entries),
            activity,
        })
    }

    pub(crate) fn entries(&self) -> &model::Entries {
        &self.entries
    }

    pub(crate) fn activity(&self) -> Activity {
        self.activity
    }

    pub(crate) fn into_entries(self) -> model::Entries {
        self.entries
    }
}

impl Activity {
    // Saturation cannot happen: a line has at most 2^24 terms of at most 2^99 each.
    pub(crate) fn of(
        terms: impl IntoIterator<Item = (i64, column::Bounds, column::Steering)>,
    ) -> Activity {
        terms
            .into_iter()
            .fold(Activity::empty(), |activity, (value, bounds, steering)| {
                activity.with(value, bounds, steering)
            })
    }

    // A steering side of the range is saturated at the limit, so only a side that a proof may
    // use must be within it.
    pub(crate) fn representable(self) -> bool {
        let steering = self.steering();

        (steering.lower.is_steering() || column::Bounds::admits(self.lower))
            && (steering.upper.is_steering() || column::Bounds::admits(self.upper))
    }

    // The whole range as a logical's box, each steering side saturated at the limit; None when a
    // side no steering side contributes to is beyond it.
    pub(crate) fn saturated(self) -> Option<row::Clipped> {
        let steering = self.steering();

        row::Clipped::new(
            Activity::saturate(self.lower, steering.lower.is_steering()),
            Activity::saturate(self.upper, steering.upper.is_steering()),
            steering,
        )
    }

    // A requested side within the activity range is the row's own. A side the range leaves open,
    // or one the activity range limits, is the activity's, and steers when a steering side
    // contributes to it. A requested side beyond a steering activity side is reachable by the
    // free column behind it, so that activity side is met at the requested one and steers,
    // instead of the row being refused as unreachable: only real sides prove a row unreachable.
    pub(crate) fn clip(self, range: row::Range) -> Result<row::Clipped, builder::Error> {
        let (requested_lower, requested_upper) = row::range_sides(range, self.lower, self.upper);
        let mut lower = requested_lower.max(self.lower);
        let mut upper = requested_upper.min(self.upper);

        if lower > upper && requested_lower > self.upper && self.steering_upper != 0 {
            upper = lower;
        } else if lower > upper && requested_upper < self.lower && self.steering_lower != 0 {
            lower = upper;
        }

        if lower > upper {
            return Err(builder::Error::UnreachableRange {
                range,
                activity_lower: self.lower,
                activity_upper: self.upper,
            });
        }

        let (own_lower, own_upper) = range.bounds();
        let steering = column::Steering::of(
            column::SideRole::from_steering(
                self.steering_lower != 0
                    && own_lower.is_none_or(|own| i128::from(own) < self.lower),
            ),
            column::SideRole::from_steering(
                self.steering_upper != 0
                    && own_upper.is_none_or(|own| i128::from(own) > self.upper),
            ),
        );
        let written = row::Written {
            lower: own_lower.filter(|_| steering.lower.is_steering()),
            upper: own_upper.filter(|_| steering.upper.is_steering()),
        };
        row::Clipped::with_written(
            Activity::saturate(lower, steering.lower.is_steering()),
            Activity::saturate(upper, steering.upper.is_steering()),
            steering,
            written,
        )
        .ok_or(builder::Error::RowNotRepresentable {
            range,
            activity_lower: self.lower,
            activity_upper: self.upper,
        })
    }

    // The range of no terms.
    fn empty() -> Activity {
        Activity {
            lower: 0,
            upper: 0,
            steering_lower: 0,
            steering_upper: 0,
        }
    }

    // The range once one more term is added, as `of` adds them. A positive coefficient takes the
    // range's lower side from the box's lower side, a negative one from its upper side.
    fn with(self, value: i64, bounds: column::Bounds, steering: column::Steering) -> Activity {
        let at_lower = i128::from(value) * i128::from(bounds.lower());
        let at_upper = i128::from(value) * i128::from(bounds.upper());
        let (from_lower, from_upper) = if value < 0 {
            (steering.upper.is_steering(), steering.lower.is_steering())
        } else {
            (steering.lower.is_steering(), steering.upper.is_steering())
        };

        Activity {
            lower: self.lower.saturating_add(at_lower.min(at_upper)),
            upper: self.upper.saturating_add(at_lower.max(at_upper)),
            steering_lower: self.steering_lower.saturating_add(u32::from(from_lower)),
            steering_upper: self.steering_upper.saturating_add(u32::from(from_upper)),
        }
    }

    // Which sides of the range a steering side contributes to.
    fn steering(self) -> column::Steering {
        column::Steering::of(
            column::SideRole::from_steering(self.steering_lower != 0),
            column::SideRole::from_steering(self.steering_upper != 0),
        )
    }

    fn saturate(side: i128, steering: bool) -> i128 {
        if steering {
            let limit = i128::from(column::Bounds::LIMIT);
            side.clamp(-limit, limit)
        } else {
            side
        }
    }
}
