use milp_core::control::work;
use milp_core::model::{column, row};
use milp_core::space::{lazy, point};
use milp_simplex::row as engine_row;

// A charge of five on the owned continuous column `s` when the binary `x` is at one, stated by
// the row K·s − (5·K − 1)·x ≥ 0 with K = 2³⁷, which every point the charge allows meets and which
// cuts off any point with `x` at one and `s` below five, but whose activity over the boxes no
// engine row can hold, or by no row at all where `stating` is off, as a reduction that could not
// read the row over its columns hands it on; its completion sets `s` to the charge.
#[derive(Clone, Debug)]
pub struct Unrepresentable {
    support: [column::Id; 1],
    owned: [column::Id; 1],
    stating: bool,
}

impl Unrepresentable {
    const CHARGE: i64 = 5;
    const SCALE: i64 = 1 << 37;

    pub fn new(x: column::Id, s: column::Id, stating: bool) -> Unrepresentable {
        Unrepresentable {
            support: [x],
            owned: [s],
            stating,
        }
    }
}

impl lazy::LazyFamily for Unrepresentable {
    fn id(&self) -> lazy::Id {
        lazy::Id::new(0)
    }

    fn capabilities(&self) -> lazy::Capabilities {
        lazy::Capabilities::IntegralOnly
    }

    fn support(&self) -> &[column::Id] {
        &self.support
    }

    fn owned(&self) -> &[column::Id] {
        &self.owned
    }

    fn check(&self, point: &point::Point, _meter: &mut work::Meter) -> lazy::Verdict {
        let charged = point.value(self.support[0]) == Some(1);
        let paid = point.value(self.owned[0]).unwrap_or(i64::MIN);
        if !charged || paid >= Unrepresentable::CHARGE {
            return lazy::Verdict::Holds;
        }

        if !self.stating {
            return lazy::Verdict::Violated { rows: Vec::new() };
        }
        lazy::Verdict::Violated {
            rows: vec![row::Row::new(
                vec![
                    (
                        self.support[0],
                        1 - Unrepresentable::CHARGE * Unrepresentable::SCALE,
                    ),
                    (self.owned[0], Unrepresentable::SCALE),
                ],
                engine_row::Range::AtLeast(0),
                row::Origin::Model(row::Tag::new(0)),
            )],
        }
    }

    fn complete(&self, point: &point::Point, _meter: &mut work::Meter) -> Option<point::Point> {
        let mut values = point.values().to_vec();
        if point.value(self.support[0]) == Some(1) {
            *values.get_mut(self.owned[0].slot())? = Unrepresentable::CHARGE;
        }

        Some(point::Point::new(values))
    }

    fn separate(&self, _: &point::Relaxed, _: &mut Vec<row::Row>, _: &mut work::Meter) {}

    fn locks(&self, column: column::Id) -> Option<lazy::Locks> {
        match column == self.owned[0] {
            true => Some(lazy::Locks::new(1, 0)),
            false => Some(lazy::Locks::new(1, 1)),
        }
    }
}
