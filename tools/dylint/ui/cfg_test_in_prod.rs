#![allow(dead_code)]

#[cfg(test)]
mod allowed_tests {
    struct TestStruct {
        #[cfg(test)]
        field: u32,
    }

    enum TestEnum {
        #[cfg(test)]
        OnlyInTest,
    }

    fn helper_in_test_mod() {
        #[cfg(test)]
        let value = 1u32;
        let _ = value;
    }
}

#[cfg(test)]
fn allowed_test_fn() {
    #[cfg(test)]
    let value = 1u32;
    let _ = value;
}

#[test]
fn allowed_attr_test_fn() {
    #[cfg(test)]
    let value = 1u32;
    let _ = value;
}

struct AllowedNotTest {
    #[cfg(not(test))]
    field: u32,
}

fn allowed_nested_items() {
    #[cfg(test)]
    mod nested_mod {}

    #[cfg(test)]
    fn nested_fn() {}
}

struct BadStruct {
    #[cfg(test)]
    debug_tag: u32,
    #[cfg(all(test, unix))]
    unix_tag: u32,
    real: u32,
}

struct BadTupleStruct(#[cfg(test)] u32, u32);

enum BadEnum {
    Real,
    #[cfg(test)]
    TestVariant,
    WithField {
        #[cfg(test)]
        extra: u32,
        kept: u32,
    },
}

fn bad_in_prod_fn() {
    #[cfg(test)]
    let probe = 1u32;
    let _ = 0u32;
    #[cfg(test)]
    let _ = probe;
    #[cfg(test)]
    println!("test only");
    #[cfg(test)]
    {
        let _ = 42u32;
    }
}

macro_rules! cfg_test_items {
    ($name:ident, $func:ident) => {
        struct $name {
            #[cfg(test)]
            debug_tag: u32,
            real: u32,
        }

        fn $func() {
            #[cfg(test)]
            let _ = 1u32;
        }
    };
}

cfg_test_items!(FromMacro, from_macro);

fn main() {}
