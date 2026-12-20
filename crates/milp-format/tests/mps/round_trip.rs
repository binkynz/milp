use proptest::prelude::*;

use milp_format::mps;

use crate::generate;

// The one model that cannot be written: a column has nothing to be declared on.
fn unwritable(model: &mps::Mps) -> Option<&str> {
    if !model.rows().is_empty() {
        return None;
    }
    model
        .columns()
        .iter()
        .find(|column| column.entries.is_empty())
        .map(|column| column.name.as_str())
}

proptest! {
    #![proptest_config(milp_testkit::proptest_config(256))]

    #[test]
    fn a_written_model_reads_back_as_the_same_model(model in generate::mps()) {
        match (model.text(), unwritable(&model)) {
            (Ok(text), None) => prop_assert_eq!(mps::Mps::parse(&text).unwrap(), model),
            (Err(mps::Error::Unwritable { column, .. }), Some(name)) => prop_assert_eq!(column, name),
            (written, refused) => prop_assert!(false, "{:?} for {:?}", written, refused),
        }
    }

    #[test]
    fn a_written_raw_model_reads_back_as_the_same_raw_model(raw in generate::raw_model()) {
        let model = mps::from_raw(&raw).unwrap();
        match (model.text(), unwritable(&model)) {
            (Ok(text), None) => {
                let read = mps::Mps::parse(&text).unwrap();
                prop_assert_eq!(&read, &model);
                prop_assert_eq!(mps::to_raw(&read).unwrap(), raw);
            }
            (Err(mps::Error::Unwritable { column, .. }), Some(name)) => {
                prop_assert!(raw.rows.is_empty() && raw.objectives.is_empty());
                prop_assert_eq!(column, name);
            }
            (written, refused) => prop_assert!(false, "{:?} for {:?}", written, refused),
        }
    }
}
