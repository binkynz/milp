//! Exact column images between two coordinate spaces.

use milp_core::index;

/// Exact image of one source column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Image<Dst> {
    /// The source column takes the value of this one.
    Column(Dst),
    /// The source column is fixed at this value.
    Value(i64),
}

/// Exact image of every column of the space of `Src` in the space of `Dst`, where it has one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ColumnMap<Src, Dst>(index::Vec<Src, Option<Image<Dst>>>);

impl<Src: index::Key, Dst: index::Key> ColumnMap<Src, Dst> {
    /// Maps each of `width` columns to the same slot.
    pub(crate) fn identity(width: usize) -> Self {
        (0_u32..)
            .take(width)
            .map(|slot| Some(Image::Column(Dst::from_slot(slot))))
            .collect()
    }

    /// Returns the image of `col`, or `None` when it has none or is out of range.
    pub(crate) fn get(&self, col: Src) -> Option<Image<Dst>> {
        self.0.get(col).copied().flatten()
    }

    /// Number of source columns.
    pub(crate) fn width(&self) -> usize {
        self.0.len()
    }

    /// Chains this map with `next`, which reads the space this map writes.
    pub(crate) fn then<Next: index::Key>(
        &self,
        next: &ColumnMap<Dst, Next>,
    ) -> ColumnMap<Src, Next> {
        self.0
            .values()
            .iter()
            .map(|image| match (*image)? {
                Image::Column(mid) => next.get(mid),
                Image::Value(value) => Some(Image::Value(value)),
            })
            .collect()
    }
}

impl<Src, Dst> FromIterator<Option<Image<Dst>>> for ColumnMap<Src, Dst> {
    fn from_iter<I: IntoIterator<Item = Option<Image<Dst>>>>(images: I) -> Self {
        Self(images.into_iter().collect())
    }
}

#[cfg(test)]
mod tests {
    use milp_core::space::coord;

    use super::{ColumnMap, Image};

    type Lift = ColumnMap<coord::PresolvedCol, coord::OrigCol>;
    type Lower = ColumnMap<coord::OrigCol, coord::PresolvedCol>;

    #[test]
    fn chaining_follows_columns_and_keeps_values() {
        let column = |slot| Some(Image::Column(coord::OrigCol::new(slot)));
        let lift: Lift = [
            column(2),
            column(0),
            None,
            Some(Image::Value(7)),
            column(1),
            column(9),
        ]
        .into_iter()
        .collect();
        let kept = Image::Column(coord::PresolvedCol::new(0));
        let lower: Lower = [Some(Image::Value(-3)), None, Some(kept)]
            .into_iter()
            .collect();

        let both = lift.then(&lower);
        assert_eq!(both.width(), lift.width());
        let images: Vec<_> = (0..7)
            .map(|slot| both.get(coord::PresolvedCol::new(slot)))
            .collect();
        assert_eq!(
            images,
            [
                Some(kept),
                Some(Image::Value(-3)),
                None,
                Some(Image::Value(7)),
                None,
                None,
                None,
            ]
        );
        assert_eq!(
            lift.then(&ColumnMap::<_, coord::OrigCol>::identity(3))
                .width(),
            6
        );
        assert_eq!(
            Lower::identity(3).then(&lift),
            lift.0.values().iter().take(3).copied().collect()
        );
    }
}
