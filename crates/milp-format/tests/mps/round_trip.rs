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
    #![proptest_config(super::config())]

    #[test]
    fn a_written_model_reads_back_as_the_same_model(model in generate::mps()) {
        match (model.text(), unwritable(&model)) {
            (Ok(text), None) => prop_assert_eq!(mps::Mps::parse(&text).unwrap(), model),
            (Err(mps::Error::Unwritable { column, .. }), Some(name)) => prop_assert_eq!(column, name),
            (written, refused) => prop_assert!(false, "{:?} for {:?}", written, refused),
        }
    }

    #[test]
    fn a_written_instance_reads_back_as_the_same_instance(instance in generate::instance()) {
        let model = mps::Mps::from_instance(&instance);
        match (model.text(), unwritable(&model)) {
            (Ok(text), None) => {
                let read = mps::Mps::parse(&text).unwrap();
                prop_assert_eq!(&read, &model);
                prop_assert_eq!(read.instance().unwrap(), instance);
            }
            (Err(mps::Error::Unwritable { column, .. }), Some(name)) => {
                prop_assert!(instance.rows.is_empty() && instance.objectives.is_empty());
                prop_assert_eq!(column, name);
            }
            (written, refused) => prop_assert!(false, "{:?} for {:?}", written, refused),
        }
    }
}
