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

#[cfg(test)]
struct AllowedTestStruct {
    #[cfg(test)]
    field: u32,
}

#[allow(clippy::too_many_arguments)]
fn allowed_clippy_too_many_arguments() {}

#[expect(clippy::too_many_arguments, reason = "ui test")]
fn allowed_clippy_expect_with_reason() {}

#[expect(clippy::too_many_lines)]
fn allowed_clippy_too_many_lines() {}

#[allow(clippy::cognitive_complexity)]
fn allowed_clippy_cognitive_complexity() {}

#[expect(clippy::struct_excessive_bools)]
struct AllowedClippyStructBools;

#[cfg_attr(dylint_lib = "other_dylint", allow(dead_code))]
fn allowed_other_dylint_lib() {}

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

struct BadCfgAttrStruct {
    #[cfg_attr(test, allow(dead_code))]
    tagged: u32,
    real: u32,
}

#[cfg_attr(not(test), expect(dead_code))]
fn bad_not_test_expect() {}

struct BadMethodCarrier;
impl BadMethodCarrier {
    #[cfg_attr(not(test), expect(dead_code))]
    fn helper(&self) {}
}

#[cfg_attr(dylint_lib = "sample_dylint", expect(dead_code))]
fn bad_dylint_expect() {}

#[cfg_attr(dylint_lib = "sample_dylint", allow(dead_code))]
fn bad_dylint_allow() {}

fn bad_cfg_attr_stmt() {
    #[cfg_attr(test, allow(unused_variables))]
    let probe = 1u32;
    let _ = 0u32;
}

union BadUnion {
    #[cfg(test)]
    debug_bits: u32,
    real: u32,
}

struct BadAsymmetricFields {
    #[cfg(not(test))]
    prod_only: u32,
    #[cfg(any(test, unix))]
    any_field: u32,
    real: u32,
}

#[cfg_attr(all(dylint_lib = "sample_dylint", unix), allow(dead_code))]
fn bad_dylint_all() {}

#[cfg_attr(any(dylint_lib = "sample_dylint", unix), expect(dead_code))]
fn bad_dylint_any() {}

#[cfg_attr(dylint_lib = "sample_dylint", cfg_attr(unix, allow(dead_code)))]
fn bad_dylint_nested_cfg_attr() {}

#[cfg_attr(not(any(test, unix)), allow(dead_code))]
fn bad_not_any_test_allow() {}

fn allowed_nested_items() {
    #[cfg(test)]
    mod nested_mod {}

    #[cfg(test)]
    fn nested_fn() {}
}

fn main() {}
