#![allow(dead_code)]

#[cfg(test)]
mod allowed_tests {
    #[allow(clippy::too_many_arguments)]
    fn ok_clippy_allow_in_test_mod() {}

    #[expect(clippy::too_many_lines)]
    fn ok_clippy_expect_in_test_mod() {}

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
#[allow(clippy::cognitive_complexity)]
fn allowed_test_fn() {
    #[cfg(test)]
    let value = 1u32;
    let _ = value;
}

#[test]
#[expect(clippy::struct_excessive_bools)]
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

#[cfg_attr(dylint_lib = "milp_dylint", expect(dead_code))]
fn bad_dylint_expect() {}

#[cfg_attr(dylint_lib = "milp_dylint", allow(dead_code))]
fn bad_dylint_allow() {}

fn bad_cfg_attr_stmt() {
    #[cfg_attr(test, allow(unused_variables))]
    let probe = 1u32;
    let _ = 0u32;
}

#[allow(clippy::too_many_arguments)]
fn bad_clippy_too_many_arguments() {}

#[expect(clippy::too_many_lines)]
fn bad_clippy_too_many_lines() {}

#[allow(clippy::cognitive_complexity)]
fn bad_clippy_cognitive_complexity() {}

#[expect(clippy::struct_excessive_bools)]
struct BadClippyStructBools;

#[cfg_attr(unix, allow(clippy::too_many_arguments))]
fn bad_cfg_attr_clippy_allow() {}

#[cfg_attr(all(), expect(clippy::cognitive_complexity))]
fn bad_cfg_attr_clippy_expect() {}

#[cfg_attr(unix, cfg_attr(any(unix, windows), allow(clippy::struct_excessive_bools)))]
struct BadNestedCfgAttrClippy;

fn main() {}
