#![allow(dead_code)]

type MutInt<'a> = &'a mut i32;

struct ThreeBorrows<'a> {
    first: &'a mut i32,
    second: &'a mut i32,
    third: &'a mut i32,
    shared_one: &'a i32,
    shared_two: &'a i32,
}

struct FourShared<'a> {
    first: &'a i32,
    second: &'a i32,
    third: &'a i32,
    fourth: &'a i32,
}

struct ThreeWrappedBorrows<'a> {
    first: Option<&'a mut i32>,
    second: Box<&'a mut i32>,
    third: &'a mut i32,
    shared: Option<&'a i32>,
    owned: Box<i32>,
}

struct FourBorrows<'a> {
    first: &'a mut i32,
    second: &'a mut i32,
    third: &'a mut i32,
    fourth: &'a mut i32,
}

struct FourBorrowsTuple<'a>(&'a mut i32, &'a mut i32, &'a mut i32, &'a mut i32);

struct FourBorrowsAlias<'a> {
    first: MutInt<'a>,
    second: MutInt<'a>,
    third: MutInt<'a>,
    fourth: MutInt<'a>,
}

struct FourBorrowsWrapped<'a> {
    first: Option<&'a mut i32>,
    second: Box<&'a mut i32>,
    third: Option<Box<&'a mut i32>>,
    fourth: Box<Option<&'a mut i32>>,
}

struct TupleFieldBorrows<'a> {
    pair: (&'a mut i32, &'a mut i32),
    other: (&'a mut i32, Option<&'a mut i32>),
}

struct ArrayFieldBorrows<'a> {
    items: [&'a mut i32; 4],
}

macro_rules! borrow_bag {
    ($name:ident) => {
        struct $name<'a> {
            first: &'a mut i32,
            second: &'a mut i32,
            third: &'a mut i32,
            fourth: &'a mut i32,
        }
    };
}

borrow_bag!(FromMacro);

fn main() {}
